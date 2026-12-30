// Forces and stress of periodic exchange from one contraction per density.
#pragma once
#include "detail/periodic_products.hpp"
#include "detail/periodic_chi_copy.hpp"
#include "detail/GPU_Backend.h"
#include <gdla/gdla_config.h>
#include <ddla/ddla_vector.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cmath>
#include <initializer_list>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdla::contractions {

// PeriodicEXX contracts one matrix per Cartesian component. This class contracts the
// derivatives of the energy E = sum_ij D_ij K_ij once and takes their inner products
// with every dC and dV tile on the host. Upper case letters are atoms with their cell,
// a, b are auxiliary functions on I, B, and i, j, k, l are orbitals on I, B, K, L:
//
//   X(I;L) = sum_K C(I;K) D(K,L)
//   Z(I,B;L) = D(I,B) C(B;L), and X(B;I) at L = B
//   Q(I;L) = sum_B V(I,B) Z(I,B;L)      P(I,B) = sum_L X(I;L) Z(I,B;L)
//   Y(I;K) = sum_L Q(I;L) D(L,K)        E = 2 sum C Y = 2 sum V P
//
// D, V must be symmetric and dV antisymmetric under the exchange of their two sites.
// dC and dV are derivatives with respect to the position of the first atom, as for
// PeriodicEXX::set_dCs and set_dVs. force and stress have the normalization and signs of
// PeriodicEXX. The stress uses dC * (R_K - R_I), so it needs no further input.
//
// Every rank holds C. X and Q are cut into blocks of orbitals i that fit the memory
// budget. dC, dV and the results stay on the host.
template<class T = double>
class PeriodicEXXGradient {
    static_assert(std::is_same_v<T, double>, "PeriodicEXXGradient needs real tensors");
    using Key = periodic_detail::Key;
    using Copy = periodic_detail::ChiCopy;
    using Verdict = periodic_detail::Verdict;
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    using Gradient = std::array<Native, 3>;

    PeriodicEXXGradient(Basis ao, Basis aux) : ao_(std::move(ao)), aux_(std::move(aux)) {}

    void use_gpu(bool enabled = true) {
        if (comm_) throw std::logic_error("Select the exchange gradient backend before set_parallel");
        gpu_ = enabled;
    }
    // Device bytes for one run, apart from C and D. Zero takes 85% of the free memory.
    void set_memory(std::size_t bytes) { memory_ = bytes; }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>& lattice, Cell period) {
        Verdict verdict(comm);
        auto next = periodic_detail::duplicate_comm(comm, verdict);
        verdict.run([&] {
            if (gpu_ && !GDLA_HAS_CHI0_KERNELS)
                throw std::invalid_argument("The exchange gradient needs the periodic device kernels");
            for (int n : period) if (n <= 0) throw std::invalid_argument("Invalid exchange period");
            atoms_.clear();
            first_.assign(1, 0);
            for (const auto& [a, n] : ao_) {
                atoms_.push_back({a, int(n), int(aux_.at(a)), positions.at(a)});
                first_.push_back(first_.back() + n);
            }
            release();
            queue_ = std::make_unique<Queue>(gpu_);
        });
        verdict.agree();
        comm_ = std::move(next);
        MPI_Comm_rank(comm_->value, &rank_);
        MPI_Comm_size(comm_->value, &ranks_);
        lattice_ = lattice;
        period_ = period;
        cells_ = std::size_t(period[0]) * period[1] * period[2];
        ready_ = false;
    }

    // Tiles are shared, not copied. The energy derivative is formed for every C or V tile
    // above the threshold and for every key where a tile of dC or dV is above it.
    void set_Cs(const Native& c, double threshold) { c_ = c; c_threshold_ = threshold; ready_ = false; }
    void set_Vs(const Native& v, double threshold) { v_ = v; v_threshold_ = threshold; ready_ = false; }
    void set_dCs(const Gradient& dc) { dc_ = dc; ready_ = false; }
    void set_dVs(const Gradient& dv) { dv_ = dv; ready_ = false; }

    // Drop the device copies. The next run loads them again.
    void release() {
        work_.reset();
        coeff_.clear();
        limit_ = 0;
        ready_ = false;
    }

    // Collective. Every density tile whose largest element is not above the threshold is dropped.
    void run(const Native& density, double threshold) {
        if (!comm_) throw std::logic_error("PeriodicEXXGradient requires set_parallel");
        prepare();
        load_density(density, threshold);
        plan();
        contract();
        trace();
    }

    T energy{};
    std::array<std::map<int, T>, 3> force;
    RI::Tensor<T> stress;
    // Largest device working set of the last run in bytes, without C and D.
    std::size_t working_bytes() const { return working_; }
    std::size_t units() const { return units_.size(); }
    // Orbitals per block, basis sizes and memory of the last plan
    const std::string& description() const { return description_; }

private:
    struct Queue {
        ddla::DdlaHandle_t value = nullptr;
        explicit Queue(bool gpu) {
            try {
                ddla::DDLA_CHECK(ddla::ddlaInit(value, gpu ? ddla::DdlaBackend::GPU : ddla::DdlaBackend::CPU));
                // The device BLAS needs a communicator. No device takes part in communication here.
                ddla::DDLA_CHECK(ddla::ddlaSetCommunication(value, ddla::DdlaCommunication::MPI));
                ddla::DDLA_CHECK(ddla::ddlaSet(value, MPI_COMM_SELF));
            } catch (...) {
                ddla::ddlaDestroy(value);
                throw;
            }
        }
        Queue(const Queue&) = delete;
        ~Queue() { ddla::ddlaDestroy(value); }
    };
    struct Atom { int id, no, na; Position tau; };
    struct Tile { int atom; int cell; int col; };       // Columns [col, col + size) of a row
    struct Row { std::vector<Tile> tiles; int cols = 0; };
    struct Unit { int atom, begin, width, owner; };     // Orbitals [begin, begin + width) of an atom
    // Elements of each kind of array in the working set, for blocks of up to width orbitals
    struct Sizes {
        std::size_t potential = 0, block = 0, x = 0, slab = 0, small = 0, row = 0, parts = 0, lists = 0;
        std::size_t total() const { return 2 * potential + block + 2 * x + 4 * slab + small + row + parts + lists; }
    };
    using Buffer = ddla::vector<T>;

    // Tile copies of one step. The host lists stay valid until the queue is drained.
    class Copies {
    public:
        explicit Copies(ddla::DdlaHandle_t q) : device_(q) {}
        void clear() { host_.clear(); largest_ = 0; }
        void add(const T* src, std::array<std::size_t, 3> from, T* dst, std::array<std::size_t, 3> to,
                 std::array<int, 3> n) {
            host_.push_back({src, dst, {from[0], from[1], from[2]}, {to[0], to[1], to[2]}, {n[0], n[1], n[2]}});
            largest_ = std::max(largest_, std::size_t(n[0]) * n[1] * n[2]);
        }
        void run(bool gpu) {
            if (host_.empty()) return;
            if (!gpu) {
                periodic_detail::parallel_tiles(host_.size(), [&](std::size_t n) {
                    const Copy& c = host_[n];
                    const T* src = static_cast<const T*>(c.source);
                    T* dst = static_cast<T*>(c.target);
                    for (int u = 0; u < c.extent[0]; ++u)
                        for (int j = 0; j < c.extent[1]; ++j)
                            for (int p = 0; p < c.extent[2]; ++p)
                                dst[u * c.target_stride[0] + j * c.target_stride[1] + p * c.target_stride[2]] =
                                    src ? src[u * c.source_stride[0] + j * c.source_stride[1] + p * c.source_stride[2]] : T{};
                });
                return;
            }
#if GDLA_HAS_CHI0_KERNELS
            const auto q = device_.handle();
            if (host_.size() > device_.capacity()) device_.reset();  // Never hold two copies
            device_.resize(host_.size());
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(q, device_.data(), host_.data(), host_.size() * sizeof(Copy)));
            periodic_detail::copy_chi_tiles(ddla::ddlaGetStream(q), device_.data(), host_.size(), largest_, sizeof(T));
#endif
        }
    private:
        std::vector<Copy> host_;
        ddla::vector<Copy> device_;
        std::size_t largest_ = 0;
    };

    // Pointer lists of the batched products, kept like the copy lists
    struct Pointers {
        std::vector<T*> host;
        ddla::vector<T*> device;
        explicit Pointers(ddla::DdlaHandle_t q) : device(q) {}
    };

    struct Work {
        Buffer d, v, x, q, y, p, g, z, xs, qs, xb, gb, pt, one;
        std::vector<Copies> copies;
        std::vector<Pointers> pointers;
        std::size_t next = 0;
        explicit Work(ddla::DdlaHandle_t h)
            : d(h), v(h), x(h), q(h), y(h), p(h), g(h), z(h), xs(h), qs(h), xb(h), gb(h), pt(h), one(h) {
            for (int i = 0; i < list_count; ++i) {
                copies.emplace_back(h);
                pointers.emplace_back(h);
            }
        }
    };

    // ---- cells -------------------------------------------------------------------------
    // The folded cell r has the index of r + period / 2.
    int cell_index(const Cell& r) const {
        std::array<int, 3> i{};
        for (int d = 0; d < 3; ++d) {
            const int n = period_[d];
            i[d] = ((r[d] + n / 2) % n + n) % n;
        }
        return (i[0] * period_[1] + i[1]) * period_[2] + i[2];
    }
    Cell cell_of(int index) const {
        const Cell i{index / (period_[1] * period_[2]), index / period_[2] % period_[1], index % period_[2]};
        return {i[0] - period_[0] / 2, i[1] - period_[1] / 2, i[2] - period_[2] / 2};
    }
    int shift(int cell, const Cell& by, int sign = 1) const {
        Cell r = cell_of(cell);
        for (int d = 0; d < 3; ++d) r[d] += sign * by[d];
        return cell_index(r);
    }

    // ---- density -----------------------------------------------------------------------
    std::size_t density_offset(int k, int l, int cell) const {
        const std::size_t nk = atoms_[k].no, nl = atoms_[l].no;
        return cells_ * (first_[k] * first_.back() + nk * first_[l]) + cell * nk * nl;
    }
    std::size_t pair_index(int k, int l, int cell) const { return (k * atoms_.size() + l) * cells_ + cell; }

    void sum(std::vector<T>& data) const {
        for (std::size_t i = 0; i < data.size();) {
            const int n = int(std::min<std::size_t>(data.size() - i, 1 << 27));
            MPI_Allreduce(MPI_IN_PLACE, data.data() + i, n, MPI_DOUBLE, MPI_SUM, comm_->value);
            i += n;
        }
    }

    int atom_index(int id) const {
        const auto it = std::lower_bound(atoms_.begin(), atoms_.end(), id,
                                         [](const Atom& a, int v) { return a.id < v; });
        if (it == atoms_.end() || it->id != id) throw std::invalid_argument("Unknown atom in the exchange gradient");
        return int(it - atoms_.begin());
    }

    void load_density(const Native& density, double threshold) {
        Verdict verdict(comm_->value);
        verdict.run([&] {
            density_.assign(cells_ * first_.back() * first_.back(), T{});
            for (const auto& [a, row] : density) for (const auto& [br, t] : row) {
                if (periodic_detail::is_absent_tile(t)) continue;
                const int k = atom_index(a), l = atom_index(br.first);
                const std::size_t n = std::size_t(atoms_[k].no) * atoms_[l].no;
                if (std::size_t(periodic_detail::count(t.shape)) != n)
                    throw std::invalid_argument("Density tile has a wrong shape");
                T* to = density_.data() + density_offset(k, l, cell_index(br.second));
                for (std::size_t i = 0; i < n; ++i) to[i] += t.ptr()[i];
            }
        });
        verdict.agree();
        sum(density_);
        verdict.run([&] {
            const int nat = int(atoms_.size());
            present_.assign(nat * nat * cells_, 0);
            periodic_detail::parallel_tiles(present_.size(), [&](std::size_t i) {
                const int cell = int(i % cells_), l = int(i / cells_ % nat), k = int(i / cells_ / nat);
                T* t = density_.data() + density_offset(k, l, cell);
                const std::size_t n = std::size_t(atoms_[k].no) * atoms_[l].no;
                double big = 0;
                for (std::size_t e = 0; e < n; ++e) big = std::max(big, std::abs(t[e]));
                present_[i] = big > threshold;
                if (!present_[i]) std::fill_n(t, n, T{});
            });
            Work& w = work();
            w.d.resize(density_.size());
            put(w.d.data(), density_.data(), density_.size());
            finish();
        });
        verdict.agree();
    }

    // ---- C and V -----------------------------------------------------------------------
    std::vector<Row> rows(const periodic_detail::Directory& keys, bool orbitals) const {
        std::vector<Row> out(atoms_.size());
        for (const auto& [k, owner] : keys) {
            Row& row = out[atom_index(k[0])];
            const int b = atom_index(k[1]);
            row.tiles.push_back({b, cell_index(periodic_detail::cell(k)), row.cols});
            row.cols += orbitals ? atoms_[b].no : atoms_[b].na;
        }
        return out;
    }

    // Collective. Folded keys of the derivative tiles above the threshold
    periodic_detail::Directory derivative_keys(const Gradient& fields, double threshold) const {
        using namespace periodic_detail;
        Verdict verdict(comm_->value);
        Directory keys;
        std::vector<Key> local;
        verdict.run([&] {
            std::set<Key> found;
            for (const auto& field : fields) for (const auto& [a, row] : field) for (const auto& [br, t] : row) {
                if (is_absent_tile(t)) continue;
                double big = 0;
                for (int i = 0, n = count(t.shape); i < n; ++i) big = std::max(big, std::abs(t.ptr()[i]));
                if (big > threshold) found.insert(key(a, br.first, displacement(br.second, {}, {}, period_)));
            }
            local.assign(found.begin(), found.end());
        });
        verdict.agree();
        visit_keys(comm_->value, rank_, ranks_, local, [&](const Key& k, int owner) {
            verdict.run([&] { keys.try_emplace(k, owner); });
        });
        verdict.agree();
        return keys;
    }

    void prepare() {
        using namespace periodic_detail;
        if (ready_) return;
        const auto comm = comm_->value;
        Verdict verdict(comm);
        Directory keep = derivative_keys(dc_, c_threshold_), v_keys = derivative_keys(dv_, v_threshold_);
        c_store_ = distribute_shaped(comm, rank_, ranks_, period_, [&](const Key& k) { return shape(C, k, ao_, aux_); },
                                     c_, c_threshold_, nullptr, &keep);
        const Store<T> v = distribute_shaped(comm, rank_, ranks_, period_,
                                             [&](const Key& k) { return shape(W, k, ao_, aux_); }, v_, v_threshold_);
        verdict.run([&] {
            keep.insert(c_store_.owner.begin(), c_store_.owner.end());
            v_keys.insert(v.owner.begin(), v.owner.end());
            c_rows_ = rows(keep, true);
            v_rows_ = rows(v_keys, false);
            coeff_.clear();
            potential_.assign(atoms_.size(), {});
        });
        verdict.agree();
        // [a, tile columns, own orbital] with a first in memory
        for (std::size_t n = 0; n < atoms_.size(); ++n) {
            const Atom& at = atoms_[n];
            std::vector<T> host;
            verdict.run([&] {
                host.assign(std::size_t(at.na) * c_rows_[n].cols * at.no, T{});
                for (const Tile& t : c_rows_[n].tiles) {
                    const auto it = c_store_.local.find(key(at.id, atoms_[t.atom].id, cell_of(t.cell)));
                    if (it == c_store_.local.end()) continue;
                    const T* src = it->second.ptr();
                    const int nl = atoms_[t.atom].no;
                    for (int a = 0; a < at.na; ++a) for (int i = 0; i < at.no; ++i) for (int l = 0; l < nl; ++l)
                        host[a + std::size_t(at.na) * (t.col + l + std::size_t(c_rows_[n].cols) * i)] = *src++;
                }
            });
            verdict.agree();
            sum(host);
            verdict.run([&] {
                coeff_.emplace_back(queue_->value);
                coeff_.back().resize(host.size());
                put(coeff_.back().data(), host.data(), host.size());
                finish();
            });
            verdict.agree();
        }
        for (std::size_t n = 0; n < atoms_.size(); ++n) {
            const Atom& at = atoms_[n];
            verdict.run([&] {
                potential_[n].assign(std::size_t(at.na) * v_rows_[n].cols, T{});
                for (const Tile& t : v_rows_[n].tiles) {
                    const auto it = v.local.find(key(at.id, atoms_[t.atom].id, cell_of(t.cell)));
                    if (it == v.local.end()) continue;
                    const T* src = it->second.ptr();
                    const int nb = atoms_[t.atom].na;
                    for (int a = 0; a < at.na; ++a) for (int b = 0; b < nb; ++b)
                        potential_[n][a + std::size_t(at.na) * (t.col + b)] = *src++;
                }
            });
            verdict.agree();
            sum(potential_[n]);
        }
        ready_ = true;
    }

    // ---- plan --------------------------------------------------------------------------
    // Columns of X(I;.) and Q(I;.): the partners of every C(B;.) that D(I,B) can reach
    // through V(I,B), and the atoms B themselves.
    void plan() {
        const auto comm = comm_->value;
        Verdict verdict(comm);
        const int nat = int(atoms_.size());
        double limit = 0;
        verdict.run([&] {
            x_rows_.assign(nat, {});
            x_col_.assign(nat, {});
            for (int n = 0; n < nat; ++n) {
                std::vector<int>& col = x_col_[n];
                col.assign(nat * cells_, -1);
                for (const Tile& b : v_rows_[n].tiles) {
                    col[b.atom * cells_ + b.cell] = 0;
                    if (!present_[pair_index(n, b.atom, b.cell)]) continue;
                    const Cell r = cell_of(b.cell);
                    for (const Tile& l : c_rows_[b.atom].tiles) col[l.atom * cells_ + shift(l.cell, r)] = 0;
                }
                Row& row = x_rows_[n];
                for (int l = 0; l < nat; ++l) for (std::size_t c = 0; c < cells_; ++c) {
                    int& at = col[l * cells_ + c];
                    if (at < 0) continue;
                    at = row.cols;
                    row.tiles.push_back({l, int(c), row.cols});
                    row.cols += atoms_[l].no;
                }
            }
            limit = double(memory_);
            if (!memory_ && !gpu_) limit = double(std::size_t(2) << 30);
            if (!memory_ && gpu_) {
                // Later runs keep the arrays and the limit of the first one. Memory that was
                // just freed returns to the device only after the queue is drained.
                if (!limit_) {
                    std::size_t free = 0, total = 0;
                    finish();
                    ddla::DDLA_CHECK(ddla::ddlaMemGetInfo(queue_->value, &free, &total));
                    limit_ = 0.85 * double(free);
                }
                limit = limit_;
            }
        });
        verdict.agree();
        MPI_Allreduce(MPI_IN_PLACE, &limit, 1, MPI_DOUBLE, MPI_MIN, comm);
        std::size_t tiles = 0, na = 0, no = 0, least = SIZE_MAX, cols = 0, widest_x = 0;
        for (const Row& r : c_rows_) {
            cols = std::max<std::size_t>(cols, r.cols);
            tiles = std::max(tiles, r.tiles.size());
        }
        for (const Row& r : x_rows_) widest_x = std::max<std::size_t>(widest_x, r.cols);
        for (const Atom& a : atoms_) {
            na = std::max<std::size_t>(na, a.na);
            no = std::max<std::size_t>(no, a.no);
            least = std::min<std::size_t>(least, a.no);
        }
        if (na * cols > INT_MAX || cols * max_width > INT_MAX)
            throw std::length_error("The exchange gradient has too many columns for BLAS");
        const auto sizes = [&](std::size_t width) {
            Sizes m;
            for (int n = 0; n < nat; ++n) {
                m.potential = std::max(m.potential, std::size_t(atoms_[n].na) * v_rows_[n].cols);
                m.x = std::max(m.x, std::size_t(atoms_[n].na) * x_rows_[n].cols * std::min<std::size_t>(width, atoms_[n].no));
            }
            m.block = cols * (block_cols + no);
            m.slab = na * cols * width;
            m.small = na * no * width;
            m.row = cols * width;
            m.parts = na * na * (2 * list_count) + 2 * list_count;
            m.lists = list_count * std::max(tiles * (block_cols / least + 1), 3 * tiles) * sizeof(Copy) / sizeof(T);
            return m;
        };
        int width = int(std::min<std::size_t>(no, max_width));
        while (width > 1 && double(sizes(width).total()) * sizeof(T) > limit) --width;
        sizes_ = sizes(width);
        working_ = sizes_.total() * sizeof(T);
        const auto gib = [](double bytes) { return std::to_string(bytes / double(1 << 30)) + " GiB"; };
        std::size_t held = 0;
        for (const Atom& a : atoms_) held += std::size_t(a.na) * c_rows_[&a - atoms_.data()].cols * a.no;
        description_ = "orbitals per block " + std::to_string(width) + ", largest atom " + std::to_string(no) + " AO " +
            std::to_string(na) + " aux, columns of C " + std::to_string(cols) + " and X " + std::to_string(widest_x) +
            ", working set " + gib(double(working_)) + " of " + gib(limit) + ", C " + gib(double(held) * sizeof(T)) +
            ", D " + gib(double(density_.size()) * sizeof(T));
        if (double(working_) > limit) throw std::invalid_argument("The exchange gradient does not fit: " + description_);
        std::vector<std::pair<double, Unit>> cost;
        for (int n = 0; n < nat; ++n) {
            const Atom& at = atoms_[n];
            if (!c_rows_[n].cols || !x_rows_[n].cols) continue;
            double work = 4. * at.na * double(c_rows_[n].cols) * x_rows_[n].cols;
            for (const Tile& b : v_rows_[n].tiles)
                work += 4. * at.na * atoms_[b.atom].na * double(c_rows_[b.atom].cols);
            const int parts = (at.no + width - 1) / width;
            for (int p = 0; p < parts; ++p) {
                const int begin = at.no * p / parts, end = at.no * (p + 1) / parts;
                cost.push_back({work * (end - begin), {n, begin, end - begin, 0}});
            }
        }
        // Largest block first to the rank with the least work
        std::stable_sort(cost.begin(), cost.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<double> load(ranks_, 0.);
        units_.clear();
        for (auto& [w, u] : cost) {
            u.owner = int(std::min_element(load.begin(), load.end()) - load.begin());
            load[u.owner] += w;
            units_.push_back(u);
        }
        std::sort(units_.begin(), units_.end(), [](const Unit& a, const Unit& b) {
            return std::tie(a.atom, a.begin) < std::tie(b.atom, b.begin);
        });
    }

    // ---- contraction -------------------------------------------------------------------
    Work& work() {
        if (!work_) work_ = std::make_unique<Work>(queue_->value);
        return *work_;
    }
    void put(T* to, const T* from, std::size_t n) {
        if (n) ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_->value, to, from, n * sizeof(T)));
    }
    void finish() { ddla::DDLA_CHECK(ddla::ddlaSynchronize(queue_->value)); }
    void zero(Buffer& b, std::size_t n) {
        b.resize(n);
        if (n) ddla::DDLA_CHECK(ddla::ddlaMemset(queue_->value, b.data(), 0, n * sizeof(T)));
    }
    void gemm(char tb, int m, int n, int k, const T* a, int lda, const T* b, int ldb, T beta, T* c, int ldc) {
        if (m && n && k) ddla::gemm<T>(queue_->value, 'N', tb, m, n, k, T(1), a, lda, b, ldb, beta, c, ldc);
    }
    // Both kinds of lists live until the queue has been drained.
    std::size_t next_list() {
        Work& w = work();
        if (w.next == w.copies.size()) {
            finish();
            w.next = 0;
        }
        return w.next++;
    }
    Copies& next_copies() {
        Copies& c = work().copies[next_list()];
        c.clear();
        return c;
    }
    // Equal products C[i] = A[i] op(B[i]) + beta C[i]. A single product with a small result
    // and a long inner dimension would keep only a few compute units busy.
    template<class F>
    void gemm_batch(char tb, int m, int n, int k, int lda, int ldb, T beta, int ldc, int count, F&& operands) {
        if (!m || !n || !k || !count) return;
        Pointers& p = work().pointers[next_list()];
        p.host.resize(3 * count);
        for (int i = 0; i < count; ++i) {
            const std::array<const T*, 3> x = operands(i);
            for (int j = 0; j < 3; ++j) p.host[j * count + i] = const_cast<T*>(x[j]);
        }
        T** list = p.host.data();
        if (gpu_) {
            p.device.resize(p.host.size());
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(queue_->value, p.device.data(), list, p.host.size() * sizeof(T*)));
            list = p.device.data();
        }
        ddla::gemmBatched<T>(queue_->value, 'N', tb, m, n, k, T(1), list, lda, list + count, ldb, beta,
                             list + 2 * count, ldc, count);
    }

    // D(K,L) for the partners K of I and the columns [first, last) of X(I;.), K first in memory
    void density_block(int n, std::size_t first, std::size_t last) {
        Work& w = work();
        const Row& ks = c_rows_[n];
        const Row& ls = x_rows_[n];
        Copies& copies = next_copies();
        const int start = ls.tiles[first].col;
        for (std::size_t t = first; t < last; ++t) {
            const Tile& l = ls.tiles[t];
            for (const Tile& k : ks.tiles) {
                const int cell = shift(l.cell, cell_of(k.cell), -1);
                const std::size_t nk = atoms_[k.atom].no, nl = atoms_[l.atom].no;
                const T* src = present_[pair_index(k.atom, l.atom, cell)]
                    ? w.d.data() + density_offset(k.atom, l.atom, cell) : nullptr;
                copies.add(src, {1, nl, 1}, w.g.data() + k.col + std::size_t(ks.cols) * (l.col - start),
                           {std::size_t(ks.cols), 1, 1}, {int(nl), int(nk), 1});
            }
        }
        copies.run(gpu_);
    }

    // Visit the columns of X(I;.) in blocks: f(first column, columns), with D in w.g
    template<class F>
    void for_blocks(int n, F&& f) {
        const Row& ls = x_rows_[n];
        for (std::size_t t = 0; t < ls.tiles.size();) {
            const std::size_t first = t;
            const int start = ls.tiles[t].col;
            int cols = 0;
            for (; t < ls.tiles.size(); ++t) {
                const int nl = atoms_[ls.tiles[t].atom].no;
                if (cols && cols + nl > block_cols) break;
                cols += nl;
            }
            density_block(n, first, t);
            f(start, cols);
        }
    }

    void contract() {
        Verdict verdict(comm_->value);
        results_.clear();
        potentials_.assign(atoms_.size(), {});
        verdict.run([&] {
            // Take the largest sizes now. An array that grows would hold two copies for a moment.
            Work& w = work();
            const Sizes& m = sizes_;
            for (auto [b, n] : std::initializer_list<std::pair<Buffer*, std::size_t>>{
                     {&w.v, m.potential}, {&w.p, m.potential}, {&w.g, m.block}, {&w.x, m.x}, {&w.q, m.x}, {&w.y, m.slab},
                     {&w.z, m.slab}, {&w.xs, m.slab}, {&w.qs, m.slab}, {&w.xb, m.small}, {&w.gb, m.row},
                     {&w.pt, m.parts}}) {
                if (n > b->capacity()) b->reset();
                b->resize(n);
            }
            const std::vector<T> ones(2 * list_count, T(1));
            w.one.resize(ones.size());
            put(w.one.data(), ones.data(), ones.size());
            finish();
            int current = -1;
            auto store = [&] {
                if (current < 0) return;
                std::vector<T>& p = potentials_[current];
                p.resize(std::size_t(atoms_[current].na) * v_rows_[current].cols);
                put(p.data(), w.p.data(), p.size());
                finish();
                w.next = 0;
            };
            for (const Unit& u : units_) {
                if (u.owner != rank_) continue;
                if (u.atom != current) {
                    store();
                    current = u.atom;
                    const std::vector<T>& v = potential_[current];
                    w.v.resize(v.size());
                    put(w.v.data(), v.data(), v.size());
                    zero(w.p, v.size());
                }
                run_unit(u);
                std::vector<T> y(std::size_t(atoms_[u.atom].na) * c_rows_[u.atom].cols * u.width);
                put(y.data(), w.y.data(), y.size());
                finish();
                w.next = 0;
                results_.push_back(std::move(y));
            }
            store();
        });
        verdict.agree();
    }

    void run_unit(const Unit& u) {
        Work& w = work();
        const int n = u.atom, ni = u.width, na = atoms_[n].na;
        const int nk = c_rows_[n].cols, nx = x_rows_[n].cols;
        const std::size_t plane = std::size_t(na) * nx, cplane = std::size_t(na) * nk;
        const T* c = coeff_[n].data() + cplane * u.begin;
        w.x.resize(plane * ni);
        zero(w.q, plane * ni);
        zero(w.y, cplane * ni);
        for_blocks(n, [&](int start, int cols) {
            for (int i = 0; i < ni; ++i)
                gemm('N', na, cols, nk, c + cplane * i, na, w.g.data(), nk, T(0), w.x.data() + plane * i + std::size_t(na) * start, na);
        });
        for (const Tile& b : v_rows_[n].tiles) {
            const Row& ls = c_rows_[b.atom];
            const int nb = atoms_[b.atom].na, nj = atoms_[b.atom].no, nl = ls.cols;
            if (!nl) continue;
            const Cell r = cell_of(b.cell);
            const bool direct = present_[pair_index(n, b.atom, b.cell)];
            const T* cb = coeff_[b.atom].data();
            const T* v = w.v.data() + std::size_t(na) * b.col;
            T* p = w.p.data() + std::size_t(na) * b.col;
            const std::size_t slab = std::size_t(na) * nl;
            Copies& gather = next_copies();
            // D(I,L) for the partners L of B, L first in memory
            w.gb.resize(std::size_t(nl) * ni);
            if (direct) {
                w.xs.resize(slab * ni);
                w.qs.resize(slab * ni);
            }
            std::vector<int>& col = shifted_;
            col.resize(ls.tiles.size());
            for (std::size_t t = 0; t < ls.tiles.size(); ++t) {
                const Tile& l = ls.tiles[t];
                const std::size_t m = atoms_[l.atom].no;
                const int cell = shift(l.cell, r);
                const T* src = present_[pair_index(n, l.atom, cell)]
                    ? w.d.data() + density_offset(n, l.atom, cell) + m * u.begin : nullptr;
                gather.add(src, {m, 1, 1}, w.gb.data() + l.col, {std::size_t(nl), 1, 1}, {ni, int(m), 1});
                if (!direct) continue;
                col[t] = x_col_[n][l.atom * cells_ + cell];
                const std::size_t from = std::size_t(na) * col[t], to = std::size_t(na) * l.col;
                gather.add(w.x.data() + from, {plane, std::size_t(na), 1}, w.xs.data() + to, {slab, std::size_t(na), 1}, {ni, int(m), na});
                gather.add(w.q.data() + from, {plane, std::size_t(na), 1}, w.qs.data() + to, {slab, std::size_t(na), 1}, {ni, int(m), na});
            }
            gather.run(gpu_);
            // Contributions to P(I,B) from pieces of the sum over L and i
            const int cuts = (list_count + ni - 1) / ni, piece = nl / cuts;
            int parts = 0;
            if (direct) {
                // Z = D(I,B) C(B;L)
                w.z.resize(std::size_t(nb) * nl * ni);
                const T* d = w.d.data() + density_offset(n, b.atom, b.cell) + std::size_t(nj) * u.begin;
                gemm('N', nb * nl, ni, nj, cb, nb * nl, d, nj, T(0), w.z.data(), nb * nl);
                gemm('N', na, nl * ni, nb, v, na, w.z.data(), nb, T(1), w.qs.data(), na);
                const auto pair = [&](int i, int cut) {
                    const std::size_t l = std::size_t(piece) * cut;
                    return std::array<const T*, 3>{w.xs.data() + slab * i + na * l, w.z.data() + std::size_t(nb) * (nl * std::size_t(i) + l),
                                                   w.pt.data() + std::size_t(na) * nb * (i + ni * cut)};
                };
                if (piece) {
                    parts = ni * cuts;
                    gemm_batch('T', na, nb, piece, na, nb, T(0), na, parts, [&](int e) { return pair(e % ni, e / ni); });
                }
                if (nl - piece * cuts) for (int i = 0; i < ni; ++i) {
                    const auto rest = pair(i, cuts);
                    gemm('T', na, nb, nl - piece * cuts, rest[0], na, rest[1], nb, T(1), p, na);
                }
                Copies& scatter = next_copies();
                for (std::size_t t = 0; t < ls.tiles.size(); ++t)
                    scatter.add(w.qs.data() + std::size_t(na) * ls.tiles[t].col, {slab, std::size_t(na), 1},
                                w.q.data() + std::size_t(na) * col[t], {plane, std::size_t(na), 1},
                                {ni, atoms_[ls.tiles[t].atom].no, na});
                scatter.run(gpu_);
            }
            // X(B;I) = C(B;L) D(L,I), stored as [b, j, i]
            w.xb.resize(std::size_t(nb) * nj * ni);
            gemm_batch('N', nb, ni, nl, nb, nl, T(0), nb * nj, nj, [&](int j) {
                return std::array<const T*, 3>{cb + std::size_t(nb) * nl * j, w.gb.data(), w.xb.data() + std::size_t(nb) * j};
            });
            const std::size_t at = std::size_t(na) * x_col_[n][b.atom * cells_ + b.cell];
            gemm_batch('N', na, nj, nb, na, nb, T(1), na, ni, [&](int i) {
                return std::array<const T*, 3>{v, w.xb.data() + std::size_t(nb) * nj * i, w.q.data() + plane * i + at};
            });
            gemm_batch('T', na, nb, nj, na, nb, T(parts ? 1 : 0), na, ni, [&](int i) {
                return std::array<const T*, 3>{w.x.data() + plane * i + at, w.xb.data() + std::size_t(nb) * nj * i,
                                               w.pt.data() + std::size_t(na) * nb * i};
            });
            gemm('N', na * nb, 1, std::max(parts, ni), w.pt.data(), na * nb, w.one.data(), std::max(parts, ni), T(1), p, na * nb);
        }
        for_blocks(n, [&](int start, int cols) {
            for (int i = 0; i < ni; ++i)
                gemm('T', na, nk, cols, w.q.data() + plane * i + std::size_t(na) * start, na, w.g.data(), nk, T(1), w.y.data() + cplane * i, na);
        });
    }

    // ---- inner products ----------------------------------------------------------------
    Position separation(int from, int to, const Cell& r) const {
        Position x{};
        for (int d = 0; d < 3; ++d) {
            x[d] = atoms_[to].tau[d] - atoms_[from].tau[d];
            for (int e = 0; e < 3; ++e) x[d] += r[e] * lattice_[e][d];
        }
        return x;
    }

    void trace() {
        using namespace periodic_detail;
        Verdict verdict(comm_->value);
        const int nat = int(atoms_.size());
        std::vector<T> total(1 + 9 + 3 * nat, T{});  // energy, stress, force
        auto add = [&](int x, int first, int second, const Position& r, T t, double weight) {
            for (int y = 0; y < 3; ++y) total[1 + 3 * x + y] += weight * t * r[y];
            total[10 + 3 * first + x] += 2 * t;
            if (weight == 2) total[10 + 3 * second + x] -= 2 * t;
        };
        std::size_t unit = 0, mine = 0;
        for (int n = 0; n < nat; ++n) {
            const Atom& at = atoms_[n];
            const Row& row = c_rows_[n];
            const std::size_t plane = std::size_t(at.na) * row.cols;
            std::vector<T> y;
            verdict.run([&] {
                y.assign(plane * at.no, T{});
                for (; unit < units_.size() && units_[unit].atom == n; ++unit) {
                    if (units_[unit].owner != rank_) continue;
                    std::copy(results_[mine].begin(), results_[mine].end(), y.begin() + plane * units_[unit].begin);
                    std::vector<T>().swap(results_[mine++]);
                }
                potentials_[n].resize(std::size_t(at.na) * v_rows_[n].cols, T{});
            });
            verdict.agree();
            sum(y);
            sum(potentials_[n]);
            verdict.run([&] {
                std::vector<int> col(nat * cells_, -1);
                for (const Tile& t : row.tiles) col[t.atom * cells_ + t.cell] = t.col;
                auto dot = [&](const T* c, int k, int start) {
                    const int nk = atoms_[k].no;
                    T s{};
                    for (int a = 0; a < at.na; ++a) for (int i = 0; i < at.no; ++i) {
                        const T* o = y.data() + a + std::size_t(at.na) * (start + std::size_t(row.cols) * i);
                        for (int m = 0; m < nk; ++m) s += *c++ * o[std::size_t(at.na) * m];
                    }
                    return s;
                };
                for (const Tile& t : row.tiles) {
                    const auto it = c_store_.local.find(key(at.id, atoms_[t.atom].id, cell_of(t.cell)));
                    if (it != c_store_.local.end()) total[0] += 2 * dot(it->second.ptr(), t.atom, t.col);
                }
                // Inner products of all tiles of one derivative field on atom I
                auto field = [&](const Gradient& fields, double weight, auto product) {
                    struct Item { int x, atom, start; const Cell* cell; const T* data; T value; };
                    std::vector<Item> items;
                    for (int x = 0; x < 3; ++x) {
                        const auto r = fields[x].find(at.id);
                        if (r != fields[x].end()) for (const auto& [kr, tile] : r->second) {
                            if (is_absent_tile(tile)) continue;
                            const int k = atom_index(kr.first), start = col[k * cells_ + cell_index(kr.second)];
                            if (start >= 0) items.push_back({x, k, start, &kr.second, tile.ptr(), T{}});
                        }
                    }
                    parallel_tiles(items.size(), [&](std::size_t i) {
                        items[i].value = product(items[i].data, items[i].atom, items[i].start);
                    });
                    for (const Item& i : items) add(i.x, n, i.atom, separation(n, i.atom, *i.cell), i.value, weight);
                };
                field(dc_, 2, dot);
                std::fill(col.begin(), col.end(), -1);
                for (const Tile& t : v_rows_[n].tiles) col[t.atom * cells_ + t.cell] = t.col;
                field(dv_, 1, [&](const T* e, int b, int start) {
                    T s{};
                    for (int a = 0; a < at.na; ++a) for (int m = 0; m < atoms_[b].na; ++m)
                        s += *e++ * potentials_[n][a + std::size_t(at.na) * (start + m)];
                    return s;
                });
                std::vector<T>().swap(potentials_[n]);
            });
            verdict.agree();
        }
        sum(total);
        energy = total[0];
        stress = RI::Tensor<T>({3, 3});
        for (int x = 0; x < 3; ++x) {
            force[x].clear();
            for (int y = 0; y < 3; ++y) stress(x, y) = total[1 + 3 * x + y];
            for (int n = 0; n < nat; ++n) force[x][atoms_[n].id] = total[10 + 3 * n + x];
        }
    }

    static constexpr int list_count = 16;    // Copy or product lists in flight, and pieces of a long sum
    static constexpr int max_width = 16;     // Orbitals i of one block
    static constexpr int block_cols = 2048;  // Columns of one D block

    Basis ao_, aux_;
    bool gpu_ = false, ready_ = false;
    std::size_t memory_ = 0, working_ = 0, cells_ = 0;
    double limit_ = 0;
    int rank_ = 0, ranks_ = 1;
    std::array<Position, 3> lattice_{};
    Cell period_{};
    std::unique_ptr<periodic_detail::Comm> comm_;
    std::vector<Atom> atoms_;
    std::vector<std::size_t> first_;                    // Orbitals before each atom
    Native c_, v_;
    Gradient dc_, dv_;
    double c_threshold_ = 0, v_threshold_ = 0;
    periodic_detail::Store<T> c_store_;
    std::vector<Row> c_rows_, v_rows_, x_rows_;
    std::vector<std::vector<int>> x_col_;               // First column of (atom, cell) in X(I;.)
    std::vector<std::vector<T>> potential_, potentials_, results_;
    std::vector<T> density_;
    std::vector<char> present_;
    std::vector<int> shifted_;
    std::vector<Unit> units_;
    Sizes sizes_;
    std::string description_;
    // Device arrays go before the queue.
    std::unique_ptr<Queue> queue_;
    std::vector<Buffer> coeff_;
    std::unique_ptr<Work> work_;
};

} // namespace gdla::contractions
