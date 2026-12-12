// Image-resolved, single-owner periodic Loop3 supporting all 18 RI::Label::ab_ab
// contractions across CPU and device-resident GPU (RCCL/NCCL/DDLA).
#pragma once
#include "detail/periodic_loop3_core.hpp"
#include <ddla/ddla_config.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if DDLA_HAS_GPU
#include "detail/periodic_loop3_gpu.hpp"
#endif
#include "detail/periodic_matrix_bridge.hpp"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>

namespace gdla::contractions {

template<class T = double>
class PeriodicLoop3 {
    using Key = periodic_detail::Key;
    using Store = periodic_detail::Store<T>;
    using Directory = periodic_detail::Directory;
    using Term = periodic_detail::Term;
    using Tile = RI::Tensor<T>;
    using Stage = periodic_detail::Loop3Stage;
    using Topology = periodic_detail::Loop3Topology;
    using Canonical = periodic_detail::CanonicalPattern;
    using RoleKey = std::pair<periodic_detail::Link, std::string>;

    struct RoleKeyView {
        periodic_detail::Link role;
        std::string_view name;
    };

    struct RoleKeyLess {
        using is_transparent = void;
        static RoleKeyView view(const RoleKey& k) noexcept { return {k.first, k.second}; }
        static RoleKeyView view(const RoleKeyView& k) noexcept { return k; }
        template<class A, class B>
        bool operator()(const A& a, const B& b) const noexcept {
            const auto va = view(a);
            const auto vb = view(b);
            if (va.role != vb.role) return int(va.role) < int(vb.role);
            return va.name < vb.name;
        }
    };

    struct OpShape {
        const std::function<RI::Shape_Vector(const Key&)>* fn = nullptr;
        bool swap01 = false;
        RI::Shape_Vector operator()(const Key& k) const {
            auto s = (*fn)(k);
            if (swap01 && s.size() == 3) std::swap(s[0], s[1]);
            return s;
        }
    };

    struct OutShape {
        const periodic_detail::Basis* row = nullptr;
        const periodic_detail::Basis* col = nullptr;
        RI::Shape_Vector operator()(const Key& k) const {
            return {row->at(k[0]), col->at(k[1])};
        }
    };

    struct Input {
        std::uint64_t id = 0;
        Store store;
        std::function<RI::Shape_Vector(const Key&)> shape_fn;
#if DDLA_HAS_GPU
        std::unique_ptr<periodic_detail::Loop3Arena<T>> device;
#endif
    };

public:
    using Pattern = periodic_detail::Pattern;
    using Link = periodic_detail::Link;
    using Basis = periodic_detail::Basis;
    using Dims = periodic_detail::Dims3;
    using Cell = periodic_detail::Cell;
    using Position = std::array<double, 3>;
    using Native = periodic_detail::Native<T>;
    using RoleNames = std::array<std::string_view, 11>;

    static constexpr std::size_t link_index(Link r) noexcept {
        switch (r) {
        case Link::a: return 0;
        case Link::b: return 1;
        case Link::a0b0: return 2;
        case Link::a0b1: return 3;
        case Link::a0b2: return 4;
        case Link::a1b0: return 5;
        case Link::a1b1: return 6;
        case Link::a1b2: return 7;
        case Link::a2b0: return 8;
        case Link::a2b1: return 9;
        case Link::a2b2: return 10;
        }
        return 0;
    }

    PeriodicLoop3(Dims left, Dims right)
        : PeriodicLoop3(std::move(left), std::move(right), 32) { default_panel_ = true; }
    PeriodicLoop3(Dims left, Dims right, std::size_t panel_terms)
        : left_(std::move(left)), right_(std::move(right)), limit_(panel_terms) {}
    PeriodicLoop3(Basis ao, Basis aux)
        : PeriodicLoop3(Dims{aux, ao, ao}, Dims{aux, ao, ao}) {}
    PeriodicLoop3(Basis ao, Basis aux, std::size_t panel_terms)
        : PeriodicLoop3(Dims{aux, ao, ao}, Dims{aux, ao, ao}, panel_terms) {}

    void use_gpu(bool enabled = true) {
        if (comm_) throw std::logic_error("Select the periodic Loop3 backend before set_parallel");
        gpu_requested_ = enabled;
        if (default_panel_) limit_ = enabled ? 256 : 32;
    }

    bool using_gpu() const noexcept { return gpu_requested_; }

    void use_device_residency(bool enabled = true) {
        if (comm_) throw std::logic_error("Select periodic Loop3 device residency before set_parallel");
        if (enabled) use_gpu(true);
        else if (gpu_requested_) throw std::invalid_argument("Periodic GPU Loop3 requires device residency");
    }

    void set_parallel(MPI_Comm comm, const std::map<int, Position>& positions,
                      const std::array<Position, 3>&, Cell period) {
        using namespace periodic_detail;
        int rank, ranks;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &ranks);
        bool ok = !positions.empty() && limit_ > 0 && limit_ <= INT_MAX / 8 && positions.size() <= INT_MAX / 8;
        for (int extent : period) ok = ok && extent > 0;
        for (const auto* dims : {&left_, &right_})
            for (const auto& b : *dims)
                ok = ok && b.size() == positions.size();
        Verdict verdict(comm);
        std::vector<int> spec, reference;
        verdict.run([&] {
            for (const auto& [atom, pos] : positions) {
                spec.push_back(atom);
                for (const auto* dims : {&left_, &right_}) {
                    for (const auto& b : *dims) {
                        const auto it = b.find(atom);
                        const std::size_t n = it == b.end() ? 0 : it->second;
                        ok = ok && n > 0 && n <= INT_MAX;
                        spec.push_back(int(n));
                    }
                }
            }
            reference = spec;
        });
        verdict.agree();
        require(comm, ok, "Invalid periodic Loop3 basis, period or panel size");
        int size = int(spec.size());
        MPI_Bcast(&size, 1, MPI_INT, 0, comm);
        require(comm, std::size_t(size) == spec.size(), "Inconsistent periodic Loop3 atom count");
        MPI_Bcast(reference.data(), size, MPI_INT, 0, comm);
        if (gpu_requested_) {
            const char* setting = std::getenv("LIBGDLA_PERIODIC_DEVICE_RESIDENCY");
            ok = !setting || std::string_view(setting) == "1";
        }
        require(comm, ok, "Periodic GPU Loop3 requires device residency; unset LIBGDLA_PERIODIC_DEVICE_RESIDENCY");
        auto panel_terms = limit_;
        if (gpu_requested_ && default_panel_) {
            std::size_t max_tile = 1;
            for (const auto& [atom, pos] : positions) {
                const std::size_t ml = left_[0].at(atom) * left_[1].at(atom);
                const std::size_t mr = right_[0].at(atom) * right_[1].at(atom);
                max_tile = std::max({max_tile, ml, mr});
            }
            std::size_t max_nbr = 1;
            for (const auto& [atom, pos] : positions)
                max_nbr = std::max({max_nbr, left_[2].at(atom), right_[2].at(atom)});
            const auto fitting = (64u << 20) / sizeof(T) / 2 / std::max<std::size_t>(1, max_tile * max_nbr);
            panel_terms = std::clamp<std::size_t>(fitting, limit_, 1024);
        }
        std::array<int, 5> config{period[0], period[1], period[2], int(panel_terms), int(gpu_requested_)}, root = config;
        MPI_Bcast(root.data(), int(root.size()), MPI_INT, 0, comm);
        require(comm, root == config && reference == spec, "Inconsistent periodic Loop3 setup across ranks");
        auto next = duplicate_comm(comm, verdict);
#if DDLA_HAS_GPU
        auto context = gpu_requested_ ? make_gpu_context(next->value, false) : nullptr;
        if (context) require(comm, ranks == 1 || ddla::ddlaGetCommunication(context->queue()) == ddla::DdlaCommunication::CCL,
                             "Multi-rank periodic GPU Loop3 requires a CCL-enabled LibDDLA");
        std::unique_ptr<PeriodicLoop3Device<T>> next_device;
        std::unique_ptr<PeriodicLoop3Transport<T>> next_transport;
        verdict.run([&] {
            if (context) {
                next_device = std::make_unique<PeriodicLoop3Device<T>>(context);
                next_transport = std::make_unique<PeriodicLoop3Transport<T>>(
                    next_device->queue(), next->value, rank, ranks);
            }
        });
        verdict.agree();
        if (next_transport) next_transport->initialize();
#else
        if (gpu_requested_) throw std::invalid_argument("Periodic GPU contractions require a GPU-enabled LibDDLA");
#endif
        fields_.clear();
#if DDLA_HAS_GPU
        clear_device_cache();
        device_ = std::move(next_device);
        transport_ = std::move(next_transport);
#endif
        comm_ = std::move(next);
        rank_ = rank;
        ranks_ = ranks;
        period_ = period;
        panel_terms_ = panel_terms;
        last_out_row_ = nullptr;
        last_out_col_ = nullptr;
    }

    void set_tensor(Link role, const Native& values, double threshold, const std::string& name = "") {
        auto shared = make_input(role, values, threshold);
        commit_fields({role}, name, std::move(shared));
    }
    void set_tensor(Link role, const Matrix<T>& matrix, double threshold = 0.0,
                    const std::string& name = "", Cell cell = {0, 0, 0}) {
        auto shared = make_input_from_matrix(role, matrix, threshold, cell);
        commit_fields({role}, name, std::move(shared));
    }
    // Share a single distributed store and device arena across multiple link roles
    // that have identical tensor shapes (e.g. GW Green's function across a1b1/a1b2/a2b1/a2b2).
    void set_tensors(std::initializer_list<Link> roles, const Native& values, double threshold,
                     const std::string& name = "") {
        if (roles.size() == 0) return;
        validate_shared_roles(roles, false);
        auto shared = make_input(*roles.begin(), values, threshold);
        commit_fields(roles, name, std::move(shared));
    }
    void set_tensors(std::initializer_list<Link> roles, const Matrix<T>& matrix, double threshold = 0.0,
                     const std::string& name = "", Cell cell = {0, 0, 0}) {
        if (roles.size() == 0) return;
        validate_shared_roles(roles, true);
        auto shared = make_input_from_matrix(*roles.begin(), matrix, threshold, cell);
        commit_fields(roles, name, std::move(shared));
    }
    void set_A(const Native& values, double threshold, const std::string& name = "") {
        set_tensor(Link::a, values, threshold, name);
    }
    void set_B(const Native& values, double threshold, const std::string& name = "") {
        set_tensor(Link::b, values, threshold, name);
    }
    // Share a single distributed store and device arena for both A and B when left == right.
    void set_AB(const Native& values, double threshold, const std::string& name = "") {
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        periodic_detail::require(comm_->value, left_ == right_,
                                 "set_AB requires identical left and right bases");
        auto shared = make_input(Link::a, values, threshold);
        commit_fields({Link::a, Link::b}, name, std::move(shared));
    }
    void free_tensor(Link role, const std::string& name = "") { erase_field(RoleKeyView{role, name}); }
    void free_tensors(std::initializer_list<Link> roles, const std::string& name = "") {
        for (Link r : roles) erase_field(RoleKeyView{r, name});
    }
    void free_A(const std::string& name = "") { erase_field(RoleKeyView{Link::a, name}); }
    void free_B(const std::string& name = "") { erase_field(RoleKeyView{Link::b, name}); }
    void free_AB(const std::string& name = "") {
        erase_field(RoleKeyView{Link::a, name});
        erase_field(RoleKeyView{Link::b, name});
    }

    std::size_t local_input_bytes() const {
        std::set<const Input*> seen;
        std::size_t n = 0;
        for (const auto& [rk, ptr] : fields_) {
            if (!ptr || !seen.insert(ptr.get()).second) continue;
            for (const auto& [k, owner] : ptr->store.owner)
                if (owner == rank_) n += sizeof(T) * std::size_t(periodic_detail::count(ptr->shape_fn(k)));
        }
        return n;
    }

    // Single-pattern contraction. Link order in names is {name_a, name_b, name_link0, name_link1},
    // where {link0, link1} = loop3_links(label).
    Native cal_loop3(Pattern label, const std::array<std::string, 4>& names = {"", "", "", ""}) {
        const auto e = periodic_detail::loop3_links(label);
        RoleNames rn{};
        rn[link_index(Link::a)] = names[0];
        rn[link_index(Link::b)] = names[1];
        rn[link_index(e[0])] = names[2];
        rn[link_index(e[1])] = names[3];
        Native result;
        execute(&label, 1, rn, 1.0, false, true, &result);
        return result;
    }

    // Multi-pattern contraction (LibRI-style): sums all patterns in labels multiplied by fac_add
    // into result, sharing intermediates and device halos across patterns.
    void cal_loop3(const std::vector<Pattern>& labels, Native& result, double fac_add = 1.0,
                   const std::map<Link, std::string>& names = {}) {
        execute(labels.data(), labels.size(), to_role_names(names), fac_add, !result.empty(), true, &result);
    }

    // Zero-allocation entry point that replaces result atomically on success.
    void cal_loop3_replace(const Pattern* labels, std::size_t nlabels, Native& result,
                           const RoleNames& names = {}) {
        execute(labels, nlabels, names, 1.0, false, true, &result);
    }

    // Device-resident output (matches PeriodicGW::cal_Sigmas_device).
    void cal_loop3_device(const Pattern* labels, std::size_t nlabels,
                          const RoleNames& names = {}) {
        if (!gpu_requested_ || !comm_)
            throw std::logic_error("Device output requires periodic Loop3 device residency");
        execute(labels, nlabels, names, 1.0, false, false, nullptr);
    }
    void cal_loop3_device(const std::vector<Pattern>& labels,
                          const std::map<Link, std::string>& names = {}) {
        cal_loop3_device(labels.data(), labels.size(), to_role_names(names));
    }
    void cal_loop3_device(Pattern label, const std::array<std::string, 4>& names = {"", "", "", ""}) {
        const auto e = periodic_detail::loop3_links(label);
        RoleNames rn{};
        rn[link_index(Link::a)] = names[0];
        rn[link_index(Link::b)] = names[1];
        rn[link_index(e[0])] = names[2];
        rn[link_index(e[1])] = names[3];
        cal_loop3_device(&label, 1, rn);
    }

    // Export the last device-resident result directly into a GPU gdla::Matrix<T>
    // (zero host round-trip, supports Dense/Tiled x Fixed/AtomPair).
    void export_result(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
#if DDLA_HAS_GPU
        if (device_) {
            if (!comm_ || !last_out_row_ || !last_out_col_)
                throw std::logic_error("Run periodic Loop3 before exporting device result to Matrix");
            periodic_detail::Verdict verdict(comm_->value);
            if (result_arena_) {
                periodic_detail::export_matrix_gpu(
                    comm_->value, rank_, ranks_, period_, cell,
                    *last_out_row_, *last_out_col_, gpu_plan_.out_owner, *result_arena_,
                    out, *device_, *transport_, verdict);
            } else {
                periodic_detail::Directory empty_dir;
                periodic_detail::Loop3Arena<T> empty_arena(device_->queue());
                periodic_detail::export_matrix_gpu(
                    comm_->value, rank_, ranks_, period_, cell,
                    *last_out_row_, *last_out_col_, empty_dir, empty_arena,
                    out, *device_, *transport_, verdict);
            }
            return;
        }
#endif
        throw std::logic_error("Device-to-Matrix export requires periodic Loop3 device residency");
    }

    // Export a CPU Native result directly into a CPU gdla::Matrix<T>
    // (supports Dense/Tiled x Fixed/AtomPair).
    void export_result(const Native& result, Matrix<T>& out, Cell cell = {0, 0, 0}) const {
        if (!comm_ || !last_out_row_ || !last_out_col_)
            throw std::logic_error("Run periodic Loop3 before exporting CPU result to Matrix");
        periodic_detail::Verdict verdict(comm_->value);
        periodic_detail::export_matrix_cpu(
            comm_->value, rank_, ranks_, period_, cell,
            *last_out_row_, *last_out_col_, result, out, verdict);
    }

    // Direct contraction into gdla::Matrix<T> (Device-to-Device on GPU, direct MPI on CPU).
    void cal_loop3(const std::vector<Pattern>& labels, Matrix<T>& out,
                   const std::map<Link, std::string>& names = {}, Cell cell = {0, 0, 0}) {
#if DDLA_HAS_GPU
        if (device_) {
            cal_loop3_device(labels, names);
            export_result(out, cell);
            return;
        }
#endif
        Native result;
        cal_loop3(labels, result, 1.0, names);
        export_result(result, out, cell);
    }
    void cal_loop3(Pattern label, Matrix<T>& out,
                   const std::array<std::string, 4>& names = {"", "", "", ""},
                   Cell cell = {0, 0, 0}) {
        const auto e = periodic_detail::loop3_links(label);
        RoleNames rn{};
        rn[link_index(Link::a)] = names[0];
        rn[link_index(Link::b)] = names[1];
        rn[link_index(e[0])] = names[2];
        rn[link_index(e[1])] = names[3];
#if DDLA_HAS_GPU
        if (device_) {
            cal_loop3_device(&label, 1, rn);
            export_result(out, cell);
            return;
        }
#endif
        Native result;
        execute(&label, 1, rn, 1.0, false, true, &result);
        export_result(result, out, cell);
    }

    Native download_result() const {
#if DDLA_HAS_GPU
        if (device_) {
            Native out;
            if (!result_arena_) return out;
            auto data = result_arena_->download();
            for (const auto& [k, b] : result_arena_->blocks) {
                Tile tile(b.dims);
                std::copy_n(data.data() + b.offset, b.size, tile.ptr());
                out[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), std::move(tile));
            }
            return out;
        }
#endif
        throw std::logic_error("Select periodic Loop3 device residency before downloading result");
    }

    template<class Visit>
    void for_each_device_result(Visit visit) const {
#if DDLA_HAS_GPU
        if (device_) {
            if (!result_arena_) return;
            for (const auto& [k, b] : result_arena_->blocks)
                visit(k[0], k[1], periodic_detail::cell(k), b.dims,
                      static_cast<const T*>(result_arena_->values.data() + b.offset));
            return;
        }
#endif
        throw std::logic_error("Device output requires periodic Loop3 device residency");
    }

private:
    struct ActivePattern {
        Canonical cp;
        const Input* a;
        const Input* b;
        const Input* w;
        const Input* g;
        int left_id = -1;
        int right_id = -1;
        int pair_id = -1;
    };

    struct IntermSpec {
        Stage stage;
        const Input* c_in;
        const Input* m_in;
        const Input* g_in; // only for Pair11
        int axis_c;
        std::function<RI::Shape_Vector(const Key&)> shape_fn;
        Directory dir;
        int last_use_order = -1;
    };

    static RoleNames to_role_names(const std::map<Link, std::string>& names) noexcept {
        RoleNames out{};
        for (const auto& [r, s] : names) out[link_index(r)] = s;
        return out;
    }

    std::shared_ptr<Input> make_input(Link role, const Native& values, double threshold) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        double root_threshold = threshold;
        MPI_Bcast(&root_threshold, 1, MPI_DOUBLE, 0, comm_->value);
        require(comm_->value, threshold == root_threshold, "Inconsistent or NaN periodic Loop3 threshold");
        auto shape_fn = [this, role](const Key& k) {
            return loop3_tensor_shape(role, k, left_, right_);
        };
        auto next_store = distribute_shaped(comm_->value, rank_, ranks_, period_, shape_fn, values, threshold);
        Verdict verdict(comm_->value);
        std::shared_ptr<Input> input;
        const std::uint64_t id = ++next_input_id_;
        verdict.run([&] {
            input = std::make_shared<Input>();
            input->id = id;
            input->store = std::move(next_store);
            input->shape_fn = std::move(shape_fn);
#if DDLA_HAS_GPU
            if (device_) {
                auto arena = std::make_unique<Loop3Arena<T>>(device_->queue());
                for (const auto& [k, tile] : input->store.local) arena->add(k, tile.shape);
                std::vector<T> host(arena->length);
                for (const auto& [k, b] : arena->blocks)
                    std::copy_n(input->store.local.at(k).ptr(), b.size, host.data() + b.offset);
                device_->upload(host, arena->values);
                gpu::sync(device_->queue());
                input->device = std::move(arena);
                input->store.local.clear();
            }
#endif
        });
        verdict.agree();
        return input;
    }

    std::shared_ptr<Input> make_input_from_matrix(Link role, const Matrix<T>& matrix,
                                                  double threshold, Cell cell) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        if (role == Link::a || role == Link::b)
            throw std::invalid_argument("Periodic Loop3 Matrix import only supports 2D link tensors");
        double root_threshold = threshold;
        MPI_Bcast(&root_threshold, 1, MPI_DOUBLE, 0, comm_->value);
        require(comm_->value, threshold == root_threshold, "Inconsistent or NaN periodic Loop3 threshold");
        const int x = RI::Label_Tools::get_a(role);
        const int y = RI::Label_Tools::get_b(role);
        const Basis& row_basis = left_[x];
        const Basis& col_basis = right_[y];
        auto shape_fn = [this, role](const Key& k) {
            return loop3_tensor_shape(role, k, left_, right_);
        };
        Verdict verdict(comm_->value);
        std::shared_ptr<Input> input;
        const std::uint64_t id = ++next_input_id_;
        verdict.run([&] {
            input = std::make_shared<Input>();
            input->id = id;
            input->shape_fn = std::move(shape_fn);
        });
        verdict.agree();
#if DDLA_HAS_GPU
        if (device_) {
            auto [owner, arena] = import_matrix_gpu(
                comm_->value, rank_, ranks_, period_, cell,
                row_basis, col_basis, matrix, threshold, *device_, *transport_, verdict);
            input->store.owner = std::move(owner);
            input->device = std::move(arena);
            return input;
        }
#endif
        input->store = import_matrix_cpu(
            comm_->value, rank_, ranks_, period_, cell,
            row_basis, col_basis, matrix, threshold, verdict);
        return input;
    }

    void validate_shared_roles(std::initializer_list<Link> roles, bool require_2d) const {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        bool ok = true;
        const Link first = *roles.begin();
        const bool first_3d = (first == Link::a || first == Link::b);
        if (require_2d && first_3d) ok = false;
        for (Link r : roles) {
            const bool is_3d = (r == Link::a || r == Link::b);
            if ((require_2d && is_3d) || is_3d != first_3d) { ok = false; break; }
            if (is_3d) {
                if (r != first && left_ != right_) { ok = false; break; }
            } else {
                const int x0 = RI::Label_Tools::get_a(first);
                const int y0 = RI::Label_Tools::get_b(first);
                const int xr = RI::Label_Tools::get_a(r);
                const int yr = RI::Label_Tools::get_b(r);
                if (left_[xr] != left_[x0] || right_[yr] != right_[y0]) { ok = false; break; }
            }
        }
        require(comm_->value, ok, "Shared periodic Loop3 roles must have identical tensor rank and bases");
    }

    // Prepare map nodes off to the side so a failed allocation on one rank
    // leaves the previous input and its cached device halo valid everywhere.
    void commit_fields(std::initializer_list<Link> roles, const std::string& name,
                       std::shared_ptr<Input> shared) {
        periodic_detail::Verdict verdict(comm_->value);
        decltype(fields_) staged;
        verdict.run([&] {
            for (Link r : roles) staged.try_emplace(RoleKey{r, name}, shared);
        });
        verdict.agree();
        for (Link r : roles) erase_field(RoleKeyView{r, name});
        fields_.merge(staged);
    }

    void erase_field(const RoleKeyView& key) {
        const auto it = fields_.find(key);
        if (it == fields_.end()) return;
#if DDLA_HAS_GPU
        if (it->second && it->second->device) invalidate_arena(it->second->device.get());
#endif
        fields_.erase(it);
    }

#if DDLA_HAS_GPU
    void invalidate_arena(const periodic_detail::Loop3Arena<T>* arena) {
        halo_cache_.erase(arena);
    }
    void clear_device_cache() {
        halo_cache_.clear();
        result_arena_.reset();
        gpu_plan_.valid = false;
        gpu_plan_.requested_roles.clear();
        gpu_plan_.slots.clear();
        gpu_plan_.input_routes.clear();
        gpu_plan_.patterns.clear();
        gpu_plan_.interms.clear();
        gpu_plan_.out_owner.clear();
    }
#endif

    const Input* find_input(Link role, const RoleNames& names) const noexcept {
        const auto fit = fields_.find(RoleKeyView{role, names[link_index(role)]});
        return fit == fields_.end() ? nullptr : fit->second.get();
    }

    void execute(const Pattern* labels, std::size_t nlabels_sz, const RoleNames& names,
                 double fac_add, bool accumulate_into_result, bool download, Native* out_host) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");

        // Local failures are agreed before every exchange and before return.
        Verdict verdict(comm_->value);

        // Collective agreement on labels and fac_add.
        int nlabels = int(nlabels_sz), root_nlabels = nlabels;
        MPI_Bcast(&root_nlabels, 1, MPI_INT, 0, comm_->value);
        require(comm_->value, nlabels == root_nlabels, "Ranks disagree on periodic Loop3 label count");
        std::vector<int> tags, root_tags;
        bool valid_tags = true;
        verdict.run([&] {
            tags.resize(nlabels_sz);
            root_tags.resize(nlabels_sz);
            for (std::size_t i = 0; i < nlabels_sz; ++i) {
                tags[i] = int(labels[i]);
                if (tags[i] < 0 || tags[i] >= int(RI::Label::array_ab_ab.size())) valid_tags = false;
            }
            root_tags = tags;
        });
        verdict.agree();
        if (!tags.empty())
            MPI_Bcast(root_tags.data(), int(root_tags.size()), MPI_INT, 0, comm_->value);
        double root_fac = fac_add;
        MPI_Bcast(&root_fac, 1, MPI_DOUBLE, 0, comm_->value);
        require(comm_->value, valid_tags && tags == root_tags && fac_add == root_fac,
                "Invalid or inconsistent periodic Loop3 labels or factor");

#if DDLA_HAS_GPU
        if (device_) result_arena_.reset();
#endif
        if (nlabels_sz == 0) {
            if (out_host && !accumulate_into_result) out_host->clear();
            return;
        }

        const Input* in_a = find_input(Link::a, names);
        const Input* in_b = find_input(Link::b, names);
        bool all_present = (in_a != nullptr && in_b != nullptr);
        std::vector<ActivePattern> patterns;
        const Basis* out_row = nullptr;
        const Basis* out_col = nullptr;
        bool basis_match = true;
        verdict.run([&] {
            patterns.reserve(nlabels_sz);
            for (std::size_t i = 0; i < nlabels_sz; ++i) {
                const Canonical cp = canonicalize(labels[i]);
                const Basis& rb = left_[cp.unused_a];
                const Basis& cb = right_[cp.unused_b];
                if (!out_row) {
                    out_row = &rb;
                    out_col = &cb;
                } else if (*out_row != rb || *out_col != cb) {
                    basis_match = false;
                }
                const Input* in_w = find_input(cp.link_w, names);
                const Input* in_g = find_input(cp.link_g, names);
                if (!in_a || !in_b || !in_w || !in_g) all_present = false;
                else if (!in_a->store.owner.empty() && !in_b->store.owner.empty() &&
                         !in_w->store.owner.empty() && !in_g->store.owner.empty()) {
                    patterns.push_back({cp, in_a, in_b, in_w, in_g, -1, -1, -1});
                }
            }
        });
        verdict.agree();
        require(comm_->value, basis_match, "Periodic Loop3 labels in one batch must share output bases");
        require(comm_->value, all_present, "Missing periodic Loop3 input field");
        last_out_row_ = out_row;
        last_out_col_ = out_col;
        if (patterns.empty()) {
            if (out_host && !accumulate_into_result) out_host->clear();
            return;
        }

        const OutShape out_shape{out_row, out_col};

#if DDLA_HAS_GPU
        if (device_) {
            std::vector<const Input*> current_inputs;
            bool matched = false;
            verdict.run([&] {
                matched = gpu_plan_matches(labels, nlabels_sz, names, current_inputs);
            });
            verdict.agree();
            if (matched) {
                run_gpu_plan(current_inputs, fac_add, accumulate_into_result, download, out_host, verdict);
                return;
            }
        }
#endif
        std::vector<IntermSpec> interms;
        Directory out_owner;
        std::set<Key> outputs;

        // Plan deduplicated intermediates and reachable outputs.
        verdict.run([&] {
            using LeftKey = std::tuple<const Input*, int, const Input*>;
            using RightKey = std::tuple<const Input*, int, const Input*>;
            using PairKey = std::tuple<const Input*, int, const Input*, const Input*, int>;
            std::map<LeftKey, int> left_map;
            std::map<RightKey, int> right_map;
            std::map<PairKey, int> pair_map;
            const Directory empty;

            auto get_left = [&](const Input* a, int axis_a, const Input* g, int col_axis_b) {
                const LeftKey lk{a, axis_a, g};
                auto [it, fresh] = left_map.try_emplace(lk, int(interms.size()));
                if (fresh) {
                    const Basis& b0 = left_[axis_a];
                    const Basis& b1 = left_[1 - axis_a];
                    const Basis& b2 = right_[col_axis_b];
                    IntermSpec spec;
                    spec.stage = Stage::LeftCG;
                    spec.c_in = a;
                    spec.m_in = g;
                    spec.g_in = nullptr;
                    spec.axis_c = axis_a;
                    spec.shape_fn = [&b0, &b1, &b2](const Key& k) -> RI::Shape_Vector {
                        return {b0.at(k[0]), b1.at(k[0]), b2.at(k[1])};
                    };
                    visit_loop3(Stage::LeftCG, a->store.owner, empty, empty, g->store.owner,
                                empty, empty, period_, [&](const Term& t) { spec.dir.try_emplace(t.out, -1); });
                    interms.push_back(std::move(spec));
                }
                return it->second;
            };

            auto get_right = [&](const Input* b, int axis_b, const Input* m, int col_axis_a) {
                const RightKey rk{b, axis_b, m};
                auto [it, fresh] = right_map.try_emplace(rk, int(interms.size()));
                if (fresh) {
                    const Basis& b0 = right_[axis_b];
                    const Basis& b1 = right_[1 - axis_b];
                    const Basis& b2 = left_[col_axis_a];
                    IntermSpec spec;
                    spec.stage = Stage::RightCG;
                    spec.c_in = b;
                    spec.m_in = m;
                    spec.g_in = nullptr;
                    spec.axis_c = axis_b;
                    spec.shape_fn = [&b0, &b1, &b2](const Key& k) -> RI::Shape_Vector {
                        return {b0.at(k[0]), b1.at(k[0]), b2.at(k[1])};
                    };
                    visit_loop3(Stage::RightCG, empty, b->store.owner, empty, m->store.owner,
                                empty, empty, period_, [&](const Term& t) { spec.dir.try_emplace(t.out, -1); });
                    interms.push_back(std::move(spec));
                }
                return it->second;
            };

            auto get_pair = [&](const Input* a, int axis_a, const Input* w, const Input* g, int axis_b) {
                const PairKey pk{a, axis_a, w, g, axis_b};
                auto [it, fresh] = pair_map.try_emplace(pk, int(interms.size()));
                if (fresh) {
                    const Basis& b0 = left_[2];
                    const Basis& b1 = right_[axis_b];
                    const Basis& b2 = right_[1 - axis_b];
                    IntermSpec spec;
                    spec.stage = Stage::Pair11;
                    spec.c_in = a;
                    spec.m_in = w;
                    spec.g_in = g;
                    spec.axis_c = axis_a;
                    spec.shape_fn = [&b0, &b1, &b2](const Key& k) -> RI::Shape_Vector {
                        return {b0.at(k[0]), b1.at(k[1]), b2.at(k[1])};
                    };
                    visit_loop3(Stage::Pair11, a->store.owner, empty, w->store.owner, g->store.owner,
                                empty, empty, period_, [&](const Term& t) { spec.dir.try_emplace(t.out, -1); });
                    interms.push_back(std::move(spec));
                }
                return it->second;
            };

            for (auto& p : patterns) {
                switch (p.cp.topology) {
                case Topology::Close22:
                    p.left_id = get_left(p.a, p.cp.axis_a, p.g, 2);
                    visit_loop3(Stage::Close22, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.left_id].dir, empty, period_,
                                [&](const Term& t) {
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    count({right_[p.cp.axis_b].at(t.input[2][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][0]),
                                           right_[2].at(t.input[0][1])});
                                });
                    break;
                case Topology::Close21:
                    p.left_id = get_left(p.a, p.cp.axis_a, p.g, 1 - p.cp.axis_b);
                    visit_loop3(Stage::Close21, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.left_id].dir, empty, period_,
                                [&](const Term& t) {
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    count({right_[p.cp.axis_b].at(t.input[2][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][0]),
                                           right_[1 - p.cp.axis_b].at(t.input[0][1])});
                                });
                    break;
                case Topology::Close12:
                    p.right_id = get_right(p.b, p.cp.axis_b, p.g, 1 - p.cp.axis_a);
                    visit_loop3(Stage::Close12, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.right_id].dir, empty, period_,
                                [&](const Term& t) {
                                    outputs.insert(t.out);
                                    interms[p.right_id].dir.at(t.input[0]) = 0;
                                    count({left_[p.cp.axis_a].at(t.input[2][0]),
                                           right_[1 - p.cp.axis_b].at(t.input[0][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][1])});
                                });
                    break;
                case Topology::Pair11:
                    p.pair_id = get_pair(p.a, p.cp.axis_a, p.w, p.g, p.cp.axis_b);
                    visit_loop3(Stage::Close11, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.pair_id].dir, empty, period_,
                                [&](const Term& t) {
                                    outputs.insert(t.out);
                                    interms[p.pair_id].dir.at(t.input[0]) = 0;
                                });
                    break;
                case Topology::Crossed:
                    p.left_id = get_left(p.a, p.cp.axis_a, p.g, 1 - p.cp.axis_b);
                    p.right_id = get_right(p.b, p.cp.axis_b, p.w, 1 - p.cp.axis_a);
                    visit_loop3(Stage::CloseCrossed, empty, empty, empty, empty,
                                interms[p.left_id].dir, interms[p.right_id].dir, period_,
                                [&](const Term& t) {
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    interms[p.right_id].dir.at(t.input[1]) = 0;
                                });
                    break;
                }
            }
            if (outputs.empty()) return;
            auto place_stage = [&](const auto& keys, auto bytes) {
#if DDLA_HAS_GPU
                if (device_) return place_3d(keys, ranks_, bytes);
#endif
                // The CPU balances bytes; interleaved batches keep every owner busy.
                return place(keys, ranks_, bytes);
            };
            for (auto& spec : interms) {
                std::vector<Key> needed;
                for (const auto& [k, used] : spec.dir)
                    if (used == 0) needed.push_back(k);
                spec.dir = place_stage(needed, [&](const Key& k) {
                    return sizeof(T) * std::size_t(count(spec.shape_fn(k)));
                });
                if (spec.stage == Stage::Pair11) {
                    visit_loop3(Stage::Pair11, spec.c_in->store.owner, empty, spec.m_in->store.owner,
                                spec.g_in->store.owner, empty, empty, period_, [&](const Term& t) {
                                    if (!spec.dir.count(t.out)) return;
                                    const auto cs = spec.c_in->shape_fn(t.input[0]);
                                    const auto ws = spec.m_in->shape_fn(t.input[1]);
                                    count({cs[1 - spec.axis_c], cs[2], ws[1]});
                                });
                }
            }
            out_owner = place_stage(outputs, [&](const Key& k) {
                return sizeof(T) * std::size_t(count(out_shape(k)));
            });
        });
        verdict.agree();
        if (outputs.empty()) {
            if (out_host && !accumulate_into_result) out_host->clear();
            return;
        }
        outputs.clear();

#if DDLA_HAS_GPU
        if (device_) {
            std::vector<const Input*> current_inputs;
            build_gpu_plan(labels, nlabels_sz, names, patterns, interms, out_owner, out_shape, current_inputs, verdict);
            run_gpu_plan(current_inputs, fac_add, accumulate_into_result, download, out_host, verdict);
            return;
        }
#endif
        execute_cpu(patterns, interms, out_owner, out_shape, fac_add, accumulate_into_result,
                    out_host, verdict);
    }

    static Stage closure_stage(Topology topo) {
        switch (topo) {
        case Topology::Pair11: return Stage::Close11;
        case Topology::Close12: return Stage::Close12;
        case Topology::Close21: return Stage::Close21;
        case Topology::Close22: return Stage::Close22;
        case Topology::Crossed: return Stage::CloseCrossed;
        }
        return Stage::Close11;
    }

    void write_output_host(Store& result_store, double fac_add, bool accumulate_into_result,
                           Native* out_host, periodic_detail::Verdict& verdict) const {
        if (!out_host) {
            verdict.agree();
            return;
        }
        // A failed call keeps the previous result on every rank: each rank swaps
        // in its new result only after all ranks have assembled theirs.
        if (!accumulate_into_result) {
            Native fresh;
            verdict.run([&] {
                const T scale = T(fac_add);
                for (auto& [k, tile] : result_store.local) {
                    if (fac_add != 1.0) {
                        const int n = periodic_detail::count(tile.shape);
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    fresh[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), std::move(tile));
                }
            });
            verdict.agree();
            out_host->swap(fresh);
            return;
        }
        verdict.run([&] {
            const T scale = T(fac_add);
            for (auto& [k, tile] : result_store.local) {
                const auto br = std::make_pair(k[1], periodic_detail::cell(k));
                auto& row = (*out_host)[k[0]];
                auto it = row.find(br);
                if (it == row.end() || it->second.empty()) {
                    if (fac_add != 1.0) {
                        const int n = periodic_detail::count(tile.shape);
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    row.insert_or_assign(br, std::move(tile));
                } else {
                    const int n = periodic_detail::count(tile.shape);
                    T* dst = it->second.ptr();
                    const T* src = tile.ptr();
                    for (int i = 0; i < n; ++i) dst[i] += scale * src[i];
                }
            }
        });
        verdict.agree();
    }

    void execute_cpu(const std::vector<ActivePattern>& patterns,
                     std::vector<IntermSpec>& interms,
                     Directory& out_owner,
                     const OutShape& out_shape,
                     double fac_add, bool accumulate_into_result,
                     Native* out_host, periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        const Directory empty;

        // Pre-transpose on-center axes (0 <-> 1) locally on CPU when axis == 1,
        // guarded by verdict so rank-local allocation failures propagate cleanly.
        std::map<const Input*, Store> swapped_cache;
        std::vector<std::unique_ptr<Store>> interm_stores;
        std::vector<int> remaining_uses;
        verdict.run([&] {
            auto pre_swap = [&](const Input* in, int axis) {
                if (axis == 1 && !swapped_cache.count(in))
                    swapped_cache.emplace(in, swap01_store(in->store));
            };
            for (const auto& spec : interms) pre_swap(spec.c_in, spec.axis_c);
            for (const auto& p : patterns) {
                const Stage stg = closure_stage(p.cp.topology);
                if (stg == Stage::Close11) pre_swap(p.b, p.cp.axis_b);
                else if (stg == Stage::Close12) pre_swap(p.a, p.cp.axis_a);
                else if (stg == Stage::Close21 || stg == Stage::Close22) pre_swap(p.b, p.cp.axis_b);
            }
            interm_stores.resize(interms.size());
            remaining_uses.assign(interms.size(), 0);
            for (const auto& p : patterns) {
                if (p.left_id >= 0) ++remaining_uses[p.left_id];
                if (p.right_id >= 0) ++remaining_uses[p.right_id];
                if (p.pair_id >= 0) ++remaining_uses[p.pair_id];
            }
        });
        verdict.agree();

        auto get_3d_store = [&](const Input* in, int axis) -> const Store& {
            return axis == 0 ? in->store : swapped_cache.at(in);
        };

        // Consecutive walk terms often share one output owner. Each batch takes an
        // equal slice of every owner's terms, so every owner with terms left
        // computes in each batch. Each owner's terms are normally dealt
        // round-robin over outputs, preserving per-output order. Close22 may
        // retain the original stream or use wider turns to save transfers.
        // Close21 and Close12 keep walk order because consecutive terms share
        // one packed W-X product.
        auto evaluate_stage_cpu = [&](Stage stg, int nop,
                                      const std::array<const Store*, 3>& ops,
                                      const std::array<OpShape, 3>& op_shapes,
                                      Store& target, const auto& target_shape,
                                      auto walk_fn) {
            if (target.owner.empty()) return;
            std::vector<std::vector<Term>> streams;
            std::vector<Term> batch;
            std::vector<EvenSplit> splits;
            std::size_t batches = 0;
            std::vector<int> chunks;
            int local_chunk = 1;
            verdict.run([&] {
                streams.resize(static_cast<std::size_t>(ranks_));
                auto it = target.owner.end();
                walk_fn([&](const Term& term) {
                    // Close22 emits all contributions to one W together.
                    if (stg != Stage::Close22 || it == target.owner.end() || it->first != term.out)
                        it = target.owner.find(term.out);
                    if (it != target.owner.end())
                        streams[static_cast<std::size_t>(it->second)].push_back(term);
                });
                for (const auto& s : streams)
                    batches = std::max(batches, (s.size() + panel_terms_ - 1) / panel_terms_);
                if (stg == Stage::Close22) {
                    chunks.resize(static_cast<std::size_t>(ranks_));
                    int team = 1;
#ifdef _OPENMP
                    team = omp_get_max_threads();
#endif
                    const auto& s = streams[static_cast<std::size_t>(rank_)];
                    local_chunk = static_cast<int>(close22_chunk_for(
                        s, OutputLanes(s), ops, op_shapes, rank_, batches, static_cast<std::size_t>(team)));
                } else if (stg != Stage::Close21 && stg != Stage::Close12) {
                    for (auto& s : streams) interleave_outputs(s);
                }
                std::size_t widest = 0;
                for (const auto& s : streams)
                    widest += batches ? (s.size() + batches - 1) / batches : 0;
                batch.reserve(widest);
                if (batches) {
                    splits.reserve(streams.size());
                    for (const auto& s : streams) splits.emplace_back(s.size(), batches);
                }
            });
            verdict.agree();
            if (stg == Stage::Close22) {
                // Each owner scores only its own terms. All senders follow the
                // same choices even if OpenMP team sizes differ across ranks.
                MPI_Allgather(&local_chunk, 1, MPI_INT, chunks.data(), 1, MPI_INT, comm_->value);
                verdict.run([&] {
                    for (int r = 0; r < ranks_; ++r) {
                        if (chunks[static_cast<std::size_t>(r)] == close22_walk_order) continue;
                        auto& sr = streams[static_cast<std::size_t>(r)];
                        OutputLanes(sr).apply(sr, static_cast<std::size_t>(chunks[static_cast<std::size_t>(r)]));
                    }
                });
                verdict.agree();
            }
            // Released with the stage, so it never holds another stage's tile shapes.
            ReceivePool<T> pool;
            for (std::size_t b = 0; b < batches; ++b) {
                for (std::size_t r = 0; r < streams.size(); ++r) {
                    const auto first = streams[r].begin();
                    const auto from = static_cast<std::ptrdiff_t>(splits[r].end());
                    const auto to = static_cast<std::ptrdiff_t>(splits[r].advance());
                    batch.insert(batch.end(), first + from, first + to);
                }
                run_batch_cpu(stg, nop, batch, ops, op_shapes, target, target_shape, pool, verdict);
                batch.clear();
            }
        };

        Store result_store{std::move(out_owner), {}};

        auto ensure_interm = [&](int id) {
            if (id < 0 || interm_stores[id]) return;
            auto& spec = interms[id];
            std::unique_ptr<Store> st;
            verdict.run([&] {
                st = std::make_unique<Store>();
                st->owner = std::move(spec.dir);
            });
            verdict.agree();
            if (!st->owner.empty()) {
                const Store& c_store = get_3d_store(spec.c_in, spec.axis_c);
                std::array<const Store*, 3> ops{};
                std::array<OpShape, 3> op_shapes{};
                int nop = 2;
                ops[0] = &c_store;
                op_shapes[0] = {&spec.c_in->shape_fn, spec.axis_c == 1};
                ops[1] = &spec.m_in->store;
                op_shapes[1] = {&spec.m_in->shape_fn, false};
                if (spec.stage == Stage::Pair11) {
                    nop = 3;
                    ops[2] = &spec.g_in->store;
                    op_shapes[2] = {&spec.g_in->shape_fn, false};
                }
                const OpShape out_sf{&spec.shape_fn, false};
                if (spec.stage == Stage::LeftCG) {
                    evaluate_stage_cpu(Stage::LeftCG, nop, ops, op_shapes, *st, out_sf, [&](auto emit) {
                        visit_loop3(Stage::LeftCG, spec.c_in->store.owner, empty, empty,
                                    spec.m_in->store.owner, empty, empty, period_, emit);
                    });
                } else if (spec.stage == Stage::RightCG) {
                    evaluate_stage_cpu(Stage::RightCG, nop, ops, op_shapes, *st, out_sf, [&](auto emit) {
                        visit_loop3(Stage::RightCG, empty, spec.c_in->store.owner, empty,
                                    spec.m_in->store.owner, empty, empty, period_, emit);
                    });
                } else {
                    evaluate_stage_cpu(Stage::Pair11, nop, ops, op_shapes, *st, out_sf, [&](auto emit) {
                        visit_loop3(Stage::Pair11, spec.c_in->store.owner, empty, spec.m_in->store.owner,
                                    spec.g_in->store.owner, empty, empty, period_, emit);
                    });
                }
            }
            interm_stores[id] = std::move(st);
        };

        auto release_interm = [&](int id) {
            if (id < 0) return;
            if (--remaining_uses[id] == 0) interm_stores[id].reset();
        };

        for (const auto& p : patterns) {
            ensure_interm(p.left_id);
            ensure_interm(p.right_id);
            ensure_interm(p.pair_id);
            const Stage stg = closure_stage(p.cp.topology);
            std::array<const Store*, 3> ops{};
            std::array<OpShape, 3> op_shapes{};
            int nop = 2;
            const Directory* tmp1 = &empty;
            const Directory* tmp2 = &empty;
            if (stg == Stage::CloseCrossed) {
                ops[0] = interm_stores[p.left_id].get();
                op_shapes[0] = {&interms[p.left_id].shape_fn, false};
                ops[1] = interm_stores[p.right_id].get();
                op_shapes[1] = {&interms[p.right_id].shape_fn, false};
                tmp1 = &ops[0]->owner;
                tmp2 = &ops[1]->owner;
            } else if (stg == Stage::Close11) {
                ops[0] = interm_stores[p.pair_id].get();
                op_shapes[0] = {&interms[p.pair_id].shape_fn, false};
                ops[1] = &get_3d_store(p.b, p.cp.axis_b);
                op_shapes[1] = {&p.b->shape_fn, p.cp.axis_b == 1};
                tmp1 = &ops[0]->owner;
            } else {
                nop = 3;
                const bool rev = (stg == Stage::Close12);
                const int id = rev ? p.right_id : p.left_id;
                ops[0] = interm_stores[id].get();
                op_shapes[0] = {&interms[id].shape_fn, false};
                ops[1] = &p.w->store;
                op_shapes[1] = {&p.w->shape_fn, false};
                const Input* c_in = rev ? p.a : p.b;
                const int ax = rev ? p.cp.axis_a : p.cp.axis_b;
                ops[2] = &get_3d_store(c_in, ax);
                op_shapes[2] = {&c_in->shape_fn, ax == 1};
                tmp1 = &ops[0]->owner;
            }
            evaluate_stage_cpu(stg, nop, ops, op_shapes, result_store, out_shape, [&](auto emit) {
                visit_loop3(stg, p.a->store.owner, p.b->store.owner, p.w->store.owner, p.g->store.owner,
                            *tmp1, *tmp2, period_, emit);
            });
            release_interm(p.left_id);
            release_interm(p.right_id);
            release_interm(p.pair_id);
        }
        write_output_host(result_store, fac_add, accumulate_into_result, out_host, verdict);
    }

    template<class TargetShape>
    void run_batch_cpu(Stage stage, int nop, const std::vector<Term>& batch,
                       const std::array<const Store*, 3>& ops,
                       const std::array<OpShape, 3>& op_shapes,
                       Store& result, const TargetShape& out_shape,
                       periodic_detail::ReceivePool<T>& pool,
                       periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        using Ref = std::pair<int, Key>;
        std::map<Ref, std::set<int>> targets;
        std::map<Ref, Tile> received;
        std::vector<MPI_Request> requests;

        // Every rank traverses identical refs and destinations. Tiles move from
        // the owner's tile straight into the receiver's tile, with no staging copy.
        verdict.run([&] {
            for (const Term& t : batch) {
                const int target = result.owner.at(t.out);
                for (int i = 0; i < nop; ++i) {
                    Ref ref{i, t.input[i]};
                    if (ops[i]->owner.at(ref.second) != target) targets[ref].insert(target);
                }
            }
            std::size_t messages = 0;
            for (const auto& [ref, destinations] : targets) {
                if (rank_ == ops[ref.first]->owner.at(ref.second)) {
                    messages += destinations.size();
                } else if (destinations.count(rank_)) {
                    const auto tile_shape = op_shapes[ref.first](ref.second);
                    const auto n = static_cast<std::size_t>(count(tile_shape));
                    // MPI overwrites the entire tile, including on a shape change.
                    received.try_emplace(ref, Tile(tile_shape, pool.acquire(n)));
                    ++messages;
                }
            }
            requests.reserve(messages);
        });
        verdict.agree();
        // MPI preserves message order for each peer pair on this solver's private communicator.
        for (const auto& [ref, destinations] : targets) {
            const auto [idx, k] = ref;
            const int from = ops[idx]->owner.at(k);
            if (rank_ == from) {
                const Tile& tile = ops[idx]->local.at(k);
                const int n = count(tile.shape);
                for (int to : destinations)
                    MPI_Isend(tile.ptr(), n, datatype<T>(), to, 3, comm_->value, &requests.emplace_back());
            } else if (destinations.count(rank_)) {
                Tile& tile = received.at(ref);
                MPI_Irecv(tile.ptr(), count(tile.shape), datatype<T>(), from, 3, comm_->value, &requests.emplace_back());
            }
        }
        // One MPI_Waitall takes at most INT_MAX requests.
        for (std::size_t i = 0; i < requests.size();) {
            const int n = static_cast<int>(std::min<std::size_t>(requests.size() - i, INT_MAX));
            MPI_Waitall(n, requests.data() + i, MPI_STATUSES_IGNORE);
            i += static_cast<std::size_t>(n);
        }
        verdict.run([&] {
            auto get = [&](int idx, const Key& k) -> const Tile& {
                return ops[idx]->owner.at(k) == rank_ ? ops[idx]->local.at(k) : received.at({idx, k});
            };
            std::map<Key, std::vector<const Term*>> groups;
            for (const Term& t : batch)
                if (result.owner.at(t.out) == rank_) groups[t.out].push_back(&t);
            std::vector<std::pair<Tile*, std::vector<const Term*>>> tasks;
            tasks.reserve(groups.size());
            for (auto& [k, terms] : groups) {
                auto& target = result.local.try_emplace(k, out_shape(k)).first->second;
                tasks.emplace_back(&target, std::move(terms));
            }
            // Threads split output tiles only when each thread gets one; fewer
            // tiles run in order and let the BLAS thread each product.
#ifdef _OPENMP
            const bool split = tasks.size() >= static_cast<std::size_t>(omp_get_max_threads());
#else
            const bool split = false;
#endif
            std::exception_ptr worker_error;
            #pragma omp parallel if(split)
            {
                ProductScratch<T> scratch;
                #pragma omp for schedule(dynamic)
                for (std::size_t ti = 0; ti < tasks.size(); ++ti) {
                    try {
                        auto& [target, terms] = tasks[ti];
                        for (const Term* t : terms) {
                            const Tile* third = nop == 3 ? &get(2, t->input[2]) : nullptr;
                            product_loop3(scratch, stage, t->input[1], get(0, t->input[0]),
                                          get(1, t->input[1]), third, *target);
                        }
                    } catch (...) {
                        #pragma omp critical(gdla_periodic_loop3_cpu_failure)
                        {
                            if (!worker_error) worker_error = std::current_exception();
                        }
                    }
                }
            }
            if (worker_error) std::rethrow_exception(worker_error);
            for (auto& [ref, tile] : received) pool.release(std::move(tile.data));
        });
    }

#if DDLA_HAS_GPU
    bool gpu_plan_matches(const Pattern* labels, std::size_t nlabels,
                          const RoleNames& names,
                          std::vector<const Input*>& current_inputs) {
        if (!gpu_plan_.valid || gpu_plan_.labels.size() != nlabels ||
            !std::equal(gpu_plan_.labels.begin(), gpu_plan_.labels.end(), labels))
            return false;
        std::vector<const Input*> req_inputs(gpu_plan_.requested_roles.size(), nullptr);
        for (std::size_t i = 0; i < gpu_plan_.requested_roles.size(); ++i) {
            const auto& rr = gpu_plan_.requested_roles[i];
            const Input* in = find_input(rr.role, names);
            if (!in) return false;
            if (in->id != rr.last_id && in->store.owner != rr.owner) return false;
            req_inputs[i] = in;
        }
        // Verify full role-aliasing equivalence classes (both merges and splits invalidate the plan).
        for (std::size_t i = 0; i < req_inputs.size(); ++i) {
            for (std::size_t j = i + 1; j < req_inputs.size(); ++j) {
                const bool now_shared = (req_inputs[i] == req_inputs[j]);
                const bool was_shared = (gpu_plan_.requested_roles[i].alias_group == gpu_plan_.requested_roles[j].alias_group);
                if (now_shared != was_shared) return false;
            }
        }
        current_inputs.resize(gpu_plan_.slots.size());
        for (std::size_t s = 0; s < gpu_plan_.slots.size(); ++s) {
            const auto& slot = gpu_plan_.slots[s];
            const Input* expected = nullptr;
            for (const Link role : slot.roles) {
                const Input* in = find_input(role, names);
                if (!in) return false;
                if (!expected) expected = in;
                else if (in != expected) return false;
            }
            if (!expected) return false;
            if (expected->id != slot.last_id && expected->store.owner != slot.owner) return false;
            current_inputs[s] = expected;
        }
        // Distinct plan slots must still map to distinct Input objects (prevents halo_cache_ key collisions).
        for (std::size_t i = 0; i < current_inputs.size(); ++i)
            for (std::size_t j = i + 1; j < current_inputs.size(); ++j)
                if (current_inputs[i] == current_inputs[j]) return false;
        for (std::size_t i = 0; i < gpu_plan_.requested_roles.size(); ++i)
            gpu_plan_.requested_roles[i].last_id = req_inputs[i]->id;
        for (std::size_t s = 0; s < gpu_plan_.slots.size(); ++s)
            gpu_plan_.slots[s].last_id = current_inputs[s]->id;
        return true;
    }

    void build_gpu_plan(const Pattern* labels, std::size_t nlabels,
                        const RoleNames& names,
                        const std::vector<ActivePattern>& patterns,
                        std::vector<IntermSpec>& interms,
                        Directory& out_owner,
                        const OutShape& out_shape,
                        std::vector<const Input*>& current_inputs,
                        periodic_detail::Verdict& verdict) {
        using namespace periodic_detail;
        constexpr std::size_t max_cached_stage_terms = 65536;
        const Directory empty;

        gpu_plan_.valid = false;
        verdict.run([&] {
            gpu_plan_.labels.assign(labels, labels + nlabels);
            gpu_plan_.requested_roles.clear();
            std::set<Link> seen_roles;
            std::map<const Input*, int> role_alias;
            auto record_role = [&](Link r) {
                if (!seen_roles.insert(r).second) return;
                const Input* in = find_input(r, names);
                if (in) {
                    const int group = role_alias.try_emplace(in, int(role_alias.size())).first->second;
                    gpu_plan_.requested_roles.push_back({r, in->id, group, in->store.owner});
                }
            };
            record_role(Link::a);
            record_role(Link::b);
            for (std::size_t i = 0; i < nlabels; ++i) {
                const Canonical cp = canonicalize(labels[i]);
                record_role(cp.link_w);
                record_role(cp.link_g);
            }
            gpu_plan_.slots.clear();
            gpu_plan_.input_routes.clear();
            gpu_plan_.patterns.clear();
            gpu_plan_.interms.clear();
            gpu_plan_.out_owner = std::move(out_owner);
            gpu_plan_.out_shape = out_shape;
            current_inputs.clear();

            // Assign deterministic slot indices by scan order across all ranks.
            std::map<const Input*, int> ptr_to_slot;
            auto get_slot = [&](const Input* in, Link role) -> int {
                auto [it, fresh] = ptr_to_slot.try_emplace(in, int(gpu_plan_.slots.size()));
                if (fresh) {
                    typename GpuPlan::Slot sl;
                    sl.owner = in->store.owner;
                    sl.owner_index.reserve(sl.owner.size());
                    for (const auto& [k, r] : sl.owner) sl.owner_index.emplace(k, r);
                    sl.last_id = in->id;
                    gpu_plan_.slots.push_back(std::move(sl));
                    current_inputs.push_back(in);
                }
                auto& roles = gpu_plan_.slots[it->second].roles;
                if (std::find(roles.begin(), roles.end(), role) == roles.end())
                    roles.push_back(role);
                return it->second;
            };

            gpu_plan_.patterns.reserve(patterns.size());
            for (const auto& p : patterns) {
                typename GpuPlan::PlanPattern pp;
                pp.cp = p.cp;
                pp.slot_a = get_slot(p.a, Link::a);
                pp.slot_b = get_slot(p.b, Link::b);
                pp.slot_w = get_slot(p.w, p.cp.link_w);
                pp.slot_g = get_slot(p.g, p.cp.link_g);
                pp.left_id = p.left_id;
                pp.right_id = p.right_id;
                pp.pair_id = p.pair_id;
                gpu_plan_.patterns.push_back(std::move(pp));
            }

            gpu_plan_.interms.reserve(interms.size());
            for (auto& spec : interms) {
                typename GpuPlan::PlanInterm pi;
                pi.stage = spec.stage;
                pi.slot_c = ptr_to_slot.at(spec.c_in);
                pi.slot_m = ptr_to_slot.at(spec.m_in);
                pi.slot_g = spec.g_in ? ptr_to_slot.at(spec.g_in) : -1;
                pi.axis_c = spec.axis_c;
                pi.shape_fn = std::move(spec.shape_fn);
                pi.dir = std::move(spec.dir);
                pi.dir_index.reserve(pi.dir.size());
                for (const auto& [k, r] : pi.dir) pi.dir_index.emplace(k, r);
                gpu_plan_.interms.push_back(std::move(pi));
            }

            gpu_plan_.input_routes.resize(gpu_plan_.slots.size());
            auto add_input_route = [&](int slot_id, const Key& k, int dest) {
                gpu_plan_.input_routes[slot_id].add(k, gpu_plan_.slots[slot_id].owner_index.at(k), dest, rank_);
            };
            auto record_work = [&](std::vector<Term>& work, bool& streaming, const Term& t, int dest) {
                if (dest != rank_ || streaming) return;
                if (work.size() == max_cached_stage_terms) {
                    std::vector<Term>().swap(work);
                    streaming = true;
                } else {
                    work.push_back(t);
                }
            };
            auto build_flat_panels = [&](std::vector<Term>& work, std::vector<FlatPanel>& panels, bool streaming) {
                panels.clear();
                if (streaming || work.empty()) return;
                std::vector<Term> ordered;
                ordered.reserve(work.size());
                for (std::size_t pos = 0; pos < work.size(); pos += panel_terms_) {
                    const std::size_t end_pos = std::min(work.size(), pos + panel_terms_);
                    std::map<Key, std::vector<const Term*>> grouped;
                    for (std::size_t i = pos; i < end_pos; ++i)
                        grouped[work[i].out].push_back(&work[i]);
                    FlatPanel fp;
                    fp.jobs = end_pos - pos;
                    fp.groups.reserve(grouped.size());
                    for (const auto& [k, terms] : grouped) {
                        const auto begin = static_cast<std::uint32_t>(ordered.size());
                        for (const Term* t : terms) ordered.push_back(*t);
                        const auto end = static_cast<std::uint32_t>(ordered.size());
                        fp.groups.push_back({k, begin, end});
                    }
                    panels.push_back(std::move(fp));
                }
                work.swap(ordered);
            };

            for (auto& pi : gpu_plan_.interms) {
                if (pi.stage == Stage::LeftCG) {
                    visit_loop3(Stage::LeftCG, gpu_plan_.slots[pi.slot_c].owner, empty, empty,
                                gpu_plan_.slots[pi.slot_m].owner, empty, empty, period_,
                                [&](const Term& t) {
                                    auto it = pi.dir.find(t.out);
                                    if (it == pi.dir.end()) return;
                                    add_input_route(pi.slot_c, t.input[0], it->second);
                                    add_input_route(pi.slot_m, t.input[1], it->second);
                                    record_work(pi.work, pi.streaming, t, it->second);
                                });
                } else if (pi.stage == Stage::RightCG) {
                    visit_loop3(Stage::RightCG, empty, gpu_plan_.slots[pi.slot_c].owner, empty,
                                gpu_plan_.slots[pi.slot_m].owner, empty, empty, period_,
                                [&](const Term& t) {
                                    auto it = pi.dir.find(t.out);
                                    if (it == pi.dir.end()) return;
                                    add_input_route(pi.slot_c, t.input[0], it->second);
                                    add_input_route(pi.slot_m, t.input[1], it->second);
                                    record_work(pi.work, pi.streaming, t, it->second);
                                });
                } else {
                    visit_loop3(Stage::Pair11, gpu_plan_.slots[pi.slot_c].owner, empty,
                                gpu_plan_.slots[pi.slot_m].owner, gpu_plan_.slots[pi.slot_g].owner,
                                empty, empty, period_,
                                [&](const Term& t) {
                                    auto it = pi.dir.find(t.out);
                                    if (it == pi.dir.end()) return;
                                    add_input_route(pi.slot_c, t.input[0], it->second);
                                    add_input_route(pi.slot_m, t.input[1], it->second);
                                    add_input_route(pi.slot_g, t.input[2], it->second);
                                    record_work(pi.work, pi.streaming, t, it->second);
                                });
                }
                build_flat_panels(pi.work, pi.panels, pi.streaming);
            }

            for (auto& pp : gpu_plan_.patterns) {
                const Stage stg = closure_stage(pp.cp.topology);
                const Directory* tmp1 = &empty;
                const Directory* tmp2 = &empty;
                int id1 = -1, id2 = -1;
                if (stg == Stage::CloseCrossed) {
                    id1 = pp.left_id; id2 = pp.right_id;
                    tmp1 = &gpu_plan_.interms[id1].dir; tmp2 = &gpu_plan_.interms[id2].dir;
                } else if (stg == Stage::Close11) {
                    id1 = pp.pair_id; tmp1 = &gpu_plan_.interms[id1].dir;
                } else {
                    id1 = (stg == Stage::Close12) ? pp.right_id : pp.left_id;
                    tmp1 = &gpu_plan_.interms[id1].dir;
                }
                visit_loop3(stg, gpu_plan_.slots[pp.slot_a].owner, gpu_plan_.slots[pp.slot_b].owner,
                            gpu_plan_.slots[pp.slot_w].owner, gpu_plan_.slots[pp.slot_g].owner,
                            *tmp1, *tmp2, period_,
                            [&](const Term& t) {
                                auto it = gpu_plan_.out_owner.find(t.out);
                                if (it == gpu_plan_.out_owner.end()) return;
                                const int dest = it->second;
                                if (id1 >= 0) gpu_plan_.interms[id1].route.add(t.input[0], gpu_plan_.interms[id1].dir_index.at(t.input[0]), dest, rank_);
                                if (stg == Stage::CloseCrossed) {
                                    gpu_plan_.interms[id2].route.add(t.input[1], gpu_plan_.interms[id2].dir_index.at(t.input[1]), dest, rank_);
                                } else if (stg == Stage::Close11) {
                                    add_input_route(pp.slot_b, t.input[1], dest);
                                } else {
                                    add_input_route(pp.slot_w, t.input[1], dest);
                                    const int c_slot = (stg == Stage::Close12) ? pp.slot_a : pp.slot_b;
                                    add_input_route(c_slot, t.input[2], dest);
                                }
                                record_work(pp.work, pp.streaming, t, dest);
                            });
                build_flat_panels(pp.work, pp.panels, pp.streaming);
            }
            ++gpu_plan_gen_;
            gpu_plan_.valid = true;
        });
        verdict.agree();
    }

    void run_gpu_plan(const std::vector<const Input*>& current_inputs,
                      double fac_add, bool accumulate_into_result, bool download,
                      Native* out_host, periodic_detail::Verdict& verdict) {
        using namespace periodic_detail;
        using Arena = Loop3Arena<T>;
        const Directory empty;

        auto zero_arena = [&](const Directory& owner, const std::function<RI::Shape_Vector(const Key&)>& sf) {
            auto arena = std::make_unique<Arena>(device_->queue());
            for (const auto& [k, r] : owner)
                if (r == rank_) arena->add(k, sf(k));
            arena->values.resize(arena->length);
            if (arena->length)
                ddla::DDLA_CHECK(ddla::ddlaMemset(device_->queue(), arena->values.data(),
                                                  0, gpu::bytes<T>(arena->length)));
            return arena;
        };

        try {
            // Exchange input halos once per distinct slot (O(1) cache hit when plan_gen matches).
            std::vector<Arena*> input_halos;
            verdict.run([&] { input_halos.assign(current_inputs.size(), nullptr); });
            verdict.agree();
            for (std::size_t s = 0; s < current_inputs.size(); ++s) {
                const Input* in = current_inputs[s];
                const auto& route = gpu_plan_.input_routes[s];
                const Arena* key_ptr = in->device.get();
                CachedHalo* entry_ptr = nullptr;
                verdict.run([&] { entry_ptr = &halo_cache_.try_emplace(key_ptr).first->second; });
                verdict.agree();
                auto& entry = *entry_ptr;
                int need_exchange = 1;
                if (entry.halo && (entry.plan_gen == gpu_plan_gen_ ||
                                   (entry.send == route.send && entry.recv == route.recv))) {
                    need_exchange = 0;
                    entry.plan_gen = gpu_plan_gen_;
                }
                MPI_Allreduce(MPI_IN_PLACE, &need_exchange, 1, MPI_INT, MPI_MAX, comm_->value);
                if (need_exchange) {
                    auto next_halo = transport_->exchange(route, *in->device, in->shape_fn, verdict);
                    verdict.run([&] {
                        entry.send = route.send;
                        entry.recv = route.recv;
                    });
                    verdict.agree();
                    entry.halo = std::move(next_halo);
                    entry.plan_gen = gpu_plan_gen_;
                }
                input_halos[s] = entry.halo.get();
            }

            std::unique_ptr<Arena> output_arena;
            const std::size_t n_interms = gpu_plan_.interms.size();
            std::vector<std::unique_ptr<Arena>> interm_local, interm_halo;
            // Declared after arenas so unwind syncs in-flight GPU work before freeing arena memory.
            struct SyncGuard {
                PeriodicLoop3Device<T>* dev;
                ~SyncGuard() { if (dev) dev->sync_nothrow(); }
            } sync_guard{device_.get()};

            std::vector<int> remaining_uses;
            verdict.run([&] {
                output_arena = zero_arena(gpu_plan_.out_owner, gpu_plan_.out_shape);
                interm_local.resize(n_interms);
                interm_halo.resize(n_interms);
                remaining_uses.assign(n_interms, 0);
                for (const auto& pp : gpu_plan_.patterns) {
                    if (pp.left_id >= 0) ++remaining_uses[pp.left_id];
                    if (pp.right_id >= 0) ++remaining_uses[pp.right_id];
                    if (pp.pair_id >= 0) ++remaining_uses[pp.pair_id];
                }
            });
            verdict.agree();

            auto run_stage_gpu = [&](Stage stg, const Directory& dest_owner, Arena& dest_arena,
                                     const std::vector<Term>& cached_work,
                                     const std::vector<FlatPanel>& cached_panels,
                                     bool streaming, auto walk_fn, auto view_fn) {
                auto target = [&](const Key& k) { return dest_arena.view(k); };
                if (!streaming) {
                    for (const auto& panel : cached_panels)
                        device_->products_flat(stg, cached_work, panel, view_fn, target);
                    return;
                }
                std::map<Key, std::vector<const Term*>> groups;
                std::size_t jobs = 0;
                auto flush = [&] {
                    if (jobs) device_->products(stg, groups, jobs, view_fn, target);
                    groups.clear();
                    jobs = 0;
                };
                std::vector<Term> panel;
                panel.reserve(panel_terms_);
                walk_fn([&](const Term& t) {
                    auto it = dest_owner.find(t.out);
                    if (it == dest_owner.end() || it->second != rank_) return;
                    panel.push_back(t);
                    groups[t.out].push_back(&panel.back());
                    if (++jobs == panel_terms_) {
                        flush();
                        panel.clear();
                    }
                });
                flush();
            };

            auto ensure_input_layout = [&](int slot_id, int layout_id) {
                if (layout_id == 0) return;
                current_inputs[slot_id]->device->ensure_layout(layout_id, device_->copy_buffer());
                if (input_halos[slot_id])
                    input_halos[slot_id]->ensure_layout(layout_id, device_->copy_buffer());
            };

            auto get_input_view = [&](int slot_id, const Key& k, int axis, int layout_id) {
                if (gpu_plan_.slots[slot_id].owner_index.at(k) == rank_)
                    return current_inputs[slot_id]->device->view(k, axis, layout_id);
                return input_halos[slot_id]->view(k, axis, layout_id);
            };

            auto ensure_interm_gpu = [&](int id) {
                if (id < 0 || interm_local[id]) return;
                const auto& pi = gpu_plan_.interms[id];
                const int layout_c = Arena::required_layout(pi.axis_c, pi.stage, true);
                verdict.run([&] {
                    interm_local[id] = zero_arena(pi.dir, pi.shape_fn);
                    ensure_input_layout(pi.slot_c, layout_c);
                    auto view_fn = [&](int op, const Key& k) {
                        if (op == 0) return get_input_view(pi.slot_c, k, pi.axis_c, layout_c);
                        if (op == 1) return get_input_view(pi.slot_m, k, 0, 0);
                        return get_input_view(pi.slot_g, k, 0, 0);
                    };
                    if (pi.stage == Stage::LeftCG) {
                        run_stage_gpu(Stage::LeftCG, pi.dir, *interm_local[id], pi.work, pi.panels, pi.streaming,
                                      [&](auto emit) {
                                          visit_loop3(Stage::LeftCG, gpu_plan_.slots[pi.slot_c].owner, empty, empty,
                                                      gpu_plan_.slots[pi.slot_m].owner, empty, empty, period_, emit);
                                      }, view_fn);
                    } else if (pi.stage == Stage::RightCG) {
                        run_stage_gpu(Stage::RightCG, pi.dir, *interm_local[id], pi.work, pi.panels, pi.streaming,
                                      [&](auto emit) {
                                          visit_loop3(Stage::RightCG, empty, gpu_plan_.slots[pi.slot_c].owner, empty,
                                                      gpu_plan_.slots[pi.slot_m].owner, empty, empty, period_, emit);
                                      }, view_fn);
                    } else {
                        run_stage_gpu(Stage::Pair11, pi.dir, *interm_local[id], pi.work, pi.panels, pi.streaming,
                                      [&](auto emit) {
                                          visit_loop3(Stage::Pair11, gpu_plan_.slots[pi.slot_c].owner, empty,
                                                      gpu_plan_.slots[pi.slot_m].owner, gpu_plan_.slots[pi.slot_g].owner,
                                                      empty, empty, period_, emit);
                                      }, view_fn);
                    }
                    device_->sync();
                });
                verdict.agree();
                interm_halo[id] = transport_->exchange(pi.route, *interm_local[id], pi.shape_fn, verdict);
            };

            auto release_interm_gpu = [&](int id) {
                if (id < 0) return;
                if (--remaining_uses[id] == 0) {
                    device_->sync();
                    interm_halo[id].reset();
                    interm_local[id].reset();
                }
            };

            for (const auto& pp : gpu_plan_.patterns) {
                ensure_interm_gpu(pp.left_id);
                ensure_interm_gpu(pp.right_id);
                ensure_interm_gpu(pp.pair_id);
                const Stage stg = closure_stage(pp.cp.topology);
                const bool rev = (stg == Stage::Close12);
                const int c_slot = rev ? pp.slot_a : pp.slot_b;
                const int ax_c = rev ? pp.cp.axis_a : pp.cp.axis_b;
                const int layout_c = (stg == Stage::CloseCrossed) ? 0 : Arena::required_layout(ax_c, stg, true);
                verdict.run([&] {
                    if (stg != Stage::CloseCrossed) ensure_input_layout(c_slot, layout_c);
                    auto get_interm = [&](int id, const Key& k) {
                        return gpu_plan_.interms[id].dir_index.at(k) == rank_
                            ? interm_local[id]->view(k) : interm_halo[id]->view(k);
                    };
                    if (stg == Stage::CloseCrossed) {
                        run_stage_gpu(stg, gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
                                      [&](auto emit) {
                                          visit_loop3(stg, empty, empty, empty, empty,
                                                      gpu_plan_.interms[pp.left_id].dir, gpu_plan_.interms[pp.right_id].dir, period_, emit);
                                      },
                                      [&](int op, const Key& k) {
                                          return op == 0 ? get_interm(pp.left_id, k) : get_interm(pp.right_id, k);
                                      });
                    } else if (stg == Stage::Close11) {
                        run_stage_gpu(stg, gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
                                      [&](auto emit) {
                                          visit_loop3(stg, gpu_plan_.slots[pp.slot_a].owner, gpu_plan_.slots[pp.slot_b].owner,
                                                      gpu_plan_.slots[pp.slot_w].owner, gpu_plan_.slots[pp.slot_g].owner,
                                                      gpu_plan_.interms[pp.pair_id].dir, empty, period_, emit);
                                      },
                                      [&](int op, const Key& k) {
                                          return op == 0 ? get_interm(pp.pair_id, k)
                                                         : get_input_view(pp.slot_b, k, pp.cp.axis_b, layout_c);
                                      });
                    } else {
                        const int id = rev ? pp.right_id : pp.left_id;
                        run_stage_gpu(stg, gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
                                      [&](auto emit) {
                                          visit_loop3(stg, gpu_plan_.slots[pp.slot_a].owner, gpu_plan_.slots[pp.slot_b].owner,
                                                      gpu_plan_.slots[pp.slot_w].owner, gpu_plan_.slots[pp.slot_g].owner,
                                                      gpu_plan_.interms[id].dir, empty, period_, emit);
                                      },
                                      [&](int op, const Key& k) {
                                          if (op == 0) return get_interm(id, k);
                                          if (op == 1) return get_input_view(pp.slot_w, k, 0, 0);
                                          return get_input_view(c_slot, k, ax_c, layout_c);
                                      });
                    }
                });
                release_interm_gpu(pp.left_id);
                release_interm_gpu(pp.right_id);
                release_interm_gpu(pp.pair_id);
            }
            verdict.run([&] { device_->sync(); });
            verdict.agree();
            sync_guard.dev = nullptr;
            result_arena_ = std::move(output_arena);
        } catch (...) {
            clear_device_cache();
            throw;
        }

        if (download && out_host) {
            if (!accumulate_into_result) {
                Native fresh;
                verdict.run([&] {
                    fresh = download_result();
                    if (fac_add != 1.0) {
                        const T scale = T(fac_add);
                        for (auto& [a, row] : fresh) {
                            for (auto& [br, tile] : row) {
                                const int n = count(tile.shape);
                                T* p = tile.ptr();
                                for (int i = 0; i < n; ++i) p[i] *= scale;
                            }
                        }
                    }
                });
                verdict.agree();
                out_host->swap(fresh);
            } else {
                verdict.run([&] {
                    Native downloaded = download_result();
                    const T scale = T(fac_add);
                    for (auto& [a, row] : downloaded) {
                        for (auto& [br, tile] : row) {
                            auto& dst_row = (*out_host)[a];
                            auto it = dst_row.find(br);
                            if (it == dst_row.end() || it->second.empty()) {
                                if (fac_add != 1.0) {
                                    const int n = count(tile.shape);
                                    T* p = tile.ptr();
                                    for (int i = 0; i < n; ++i) p[i] *= scale;
                                }
                                dst_row.insert_or_assign(br, std::move(tile));
                            } else {
                                const int n = count(tile.shape);
                                T* dst = it->second.ptr();
                                const T* src = tile.ptr();
                                for (int i = 0; i < n; ++i) dst[i] += scale * src[i];
                            }
                        }
                    }
                });
                verdict.agree();
            }
        }
    }
#endif

    Dims left_, right_;
    std::size_t limit_, panel_terms_ = 32;
    bool gpu_requested_ = false, default_panel_ = false;
    Cell period_{};
    int rank_ = 0, ranks_ = 0;
    std::uint64_t next_input_id_ = 0;
    const Basis* last_out_row_ = nullptr;
    const Basis* last_out_col_ = nullptr;
    std::unique_ptr<periodic_detail::Comm> comm_;
#if DDLA_HAS_GPU
    struct CachedHalo {
        std::map<int, std::set<Key>> send, recv;
        std::uint64_t plan_gen = 0;
        std::unique_ptr<periodic_detail::Loop3Arena<T>> halo;
    };
    struct GpuPlan {
        using Route = typename periodic_detail::PeriodicLoop3Transport<T>::Route;
        struct RequestedRole {
            Link role;
            std::uint64_t last_id = 0;
            int alias_group = -1;
            Directory owner;
        };
        struct Slot {
            std::vector<Link> roles;
            Directory owner;
            std::unordered_map<Key, int, periodic_detail::KeyHash> owner_index;
            std::uint64_t last_id = 0;
        };
        struct PlanPattern {
            Canonical cp;
            int slot_a = -1, slot_b = -1, slot_w = -1, slot_g = -1;
            int left_id = -1, right_id = -1, pair_id = -1;
            std::vector<Term> work;
            std::vector<periodic_detail::FlatPanel> panels;
            bool streaming = false;
        };
        struct PlanInterm {
            Stage stage;
            int slot_c = -1, slot_m = -1, slot_g = -1;
            int axis_c = 0;
            std::function<RI::Shape_Vector(const Key&)> shape_fn;
            Directory dir;
            std::unordered_map<Key, int, periodic_detail::KeyHash> dir_index;
            Route route;
            std::vector<Term> work;
            std::vector<periodic_detail::FlatPanel> panels;
            bool streaming = false;
        };
        bool valid = false;
        std::vector<Pattern> labels;
        std::vector<RequestedRole> requested_roles;
        std::vector<Slot> slots;
        std::vector<Route> input_routes;
        std::vector<PlanPattern> patterns;
        std::vector<PlanInterm> interms;
        Directory out_owner;
        std::function<RI::Shape_Vector(const Key&)> out_shape;
    };
    // Declared before fields_/halo_cache_/result_arena_ so GPU arenas are freed
    // while the DDLA queue context in device_ is still alive.
    std::unique_ptr<periodic_detail::PeriodicLoop3Device<T>> device_;
    std::unique_ptr<periodic_detail::PeriodicLoop3Transport<T>> transport_;
    std::map<const periodic_detail::Loop3Arena<T>*, CachedHalo> halo_cache_;
    std::unique_ptr<periodic_detail::Loop3Arena<T>> result_arena_;
    GpuPlan gpu_plan_;
    std::uint64_t gpu_plan_gen_ = 0;
#endif
    std::map<RoleKey, std::shared_ptr<Input>, RoleKeyLess> fields_;
};

} // namespace gdla::contractions
