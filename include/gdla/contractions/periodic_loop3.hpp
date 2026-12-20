// Image-resolved, single-owner periodic Loop3 supporting all 18 RI::Label::ab_ab
// contractions across CPU and device-resident GPU (RCCL/NCCL/DDLA).
#pragma once
#include "detail/periodic_loop3_core.hpp"
#include "detail/periodic_gw_stars.hpp"
#include "detail/periodic_gw_cost.hpp"
#include <ddla/ddla_config.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if DDLA_HAS_GPU
#include "detail/periodic_loop3_gpu.hpp"
#include "detail/periodic_resident.hpp"
#endif
#include "detail/periodic_matrix_bridge.hpp"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>

namespace gdla::contractions {

template<class T = double>
class PeriodicLoop3 {
    template<class> friend class PeriodicGW;
    using Key = periodic_detail::Key;
    using Store = periodic_detail::Store<T>;
    using Directory = periodic_detail::Directory;
    using Term = periodic_detail::Term;
    using Tile = RI::Tensor<T>;
    using Local = decltype(Store::local);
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
        bool padded = false;
        bool real=false,adjoint=false;  // Checked after folding and screening.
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
        setup(comm, positions, period, false, false);
    }

private:
    // Only PeriodicGW can select the compact executor. All solvers share
    // typed fields, distribution, scratch planning and Matrix import/export.
    void setup(MPI_Comm comm, const std::map<int, Position>& positions,
               Cell period, [[maybe_unused]] bool compact, [[maybe_unused]] bool paired) {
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
        const char* layout = compact ? std::getenv("LIBGDLA_PERIODIC_GW_LAYOUT") : nullptr;
        const std::string_view mode = layout ? layout : "auto";
        const auto gw_layout = mode == "row" ? GwLayout::Row :
                               mode == "3d" ? GwLayout::Grid : GwLayout::Auto;
        if (compact) require(comm, gw_layout != GwLayout::Auto || mode == "auto",
                "LIBGDLA_PERIODIC_GW_LAYOUT must be auto, 3d or row");
        std::array<int, 6> config{period[0], period[1], period[2], int(panel_terms),
                                  int(gpu_requested_), int(gw_layout)}, root = config;
        MPI_Bcast(root.data(), int(root.size()), MPI_INT, 0, comm);
        require(comm, root == config && reference == spec, "Inconsistent periodic Loop3 setup across ranks");
        auto next = duplicate_comm(comm, verdict);
#if DDLA_HAS_GPU
        auto context = gpu_requested_ ? make_gpu_context(next->value, false) : nullptr;
        if (context) require(comm, ranks == 1 || ddla::ddlaGetCommunication(context->queue()) == ddla::DdlaCommunication::CCL,
                             "Multi-rank periodic GPU Loop3 requires a CCL-enabled LibDDLA");
        std::unique_ptr<PeriodicLoop3Device<T>> next_device;
        std::unique_ptr<ResidentGW<T>> next_compact;
        std::unique_ptr<PeriodicLoop3Transport<T>> next_transport;
        verdict.run([&] {
            if (context) {
                next_device = std::make_unique<PeriodicLoop3Device<T>>(context);
                next_transport = std::make_unique<PeriodicLoop3Transport<T>>(
                    next_device->queue(), next->value, rank, ranks);
                if (compact)
                    next_compact = std::make_unique<ResidentGW<T>>(
                        next_device->queue(), *next_transport, next->value, rank, ranks,
                        period, left_[1], left_[0], panel_terms);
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
        compact_gw_ = std::move(next_compact);
        classify_gw_c_ = compact && paired;
        gw_layout_ = gw_layout;
        transport_.reset();
        device_ = std::move(next_device);
        transport_ = std::move(next_transport);
#endif
        comm_ = std::move(next);
        rank_ = rank;
        ranks_ = ranks;
        period_ = period;
        sectors_ = {};
        gw_stars_ = {};
        plan_stats_ = {};
        cache_gw_host_ = false;
        gw_model_pair_ = paired;
        gw_host_plan_.reset();
        gw_weights_.reset();
        gw_cost_.reset();
        restored_x_ = 0;
        panel_terms_ = panel_terms;
        last_out_row_ = nullptr;
        last_out_col_ = nullptr;
    }

public:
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
        // With retained screening the blocks of the input being replaced stay present, so a
        // directory that only grows lets the cached plan serve the next call.
        const Directory* keep = nullptr;
        if (retain_screened_) {
            const auto fit = fields_.find(RoleKeyView{*roles.begin(), name});
            if (fit != fields_.end()) keep = &fit->second->store.owner;
        }
        auto shared = make_input(*roles.begin(), values, threshold, keep);
        commit_fields(roles, name, std::move(shared));
    }
    // Keep every block of a replaced shared input (set_tensors) even when it is now below
    // the threshold. Off by default.
    void retain_screened(bool enabled) { retain_screened_ = enabled; }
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
        execute(labels.data(), labels.size(), to_role_names(names), fac_add, true, true, &result);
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

    // Export the last committed device-resident result directly into a GPU gdla::Matrix<T>
    // (zero host round-trip, supports Dense/Tiled x Fixed/AtomPair).
    // Failures before entering GPU execution (validation, planning, GPU plan rebuild)
    // preserve any previously committed device result intact across export_result(),
    // download_result(), and for_each_device_result(); failures inside GPU execution
    // or host download/commit collectively invalidate the device result.
    // Scaled (fac_add != 1.0) or accumulating host contractions leave no device-consistent
    // result because the device arena holds only the unscaled batch increment.
    void export_result(Matrix<T>& out, Cell cell = {0, 0, 0}) const {
#if DDLA_HAS_GPU
        if (device_) {
            if (!comm_)
                throw std::logic_error("Run periodic Loop3 with device-consistent output before exporting device result to Matrix");
            int ready = (device_result_.valid && device_result_.out_row && device_result_.out_col &&
                         (!device_result_.arena || device_result_.out_owner != nullptr)) ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_LAND, comm_->value);
            if (!ready)
                throw std::logic_error("Run periodic Loop3 with device-consistent output before exporting device result to Matrix");
            periodic_detail::Verdict verdict(comm_->value);
            if (device_result_.arena) {
                periodic_detail::export_matrix_gpu(
                    comm_->value, rank_, ranks_, period_, cell,
                    *device_result_.out_row, *device_result_.out_col,
                    *device_result_.out_owner, *device_result_.arena,
                    out, *device_, *transport_, verdict);
            } else {
                periodic_detail::Directory empty_dir;
                periodic_detail::Loop3Arena<T> empty_arena(device_->queue());
                periodic_detail::export_matrix_gpu(
                    comm_->value, rank_, ranks_, period_, cell,
                    *device_result_.out_row, *device_result_.out_col,
                    empty_dir, empty_arena,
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
        if (!comm_)
            throw std::logic_error("Run periodic Loop3 before exporting CPU result to Matrix");
        int ready = (last_out_row_ && last_out_col_) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_LAND, comm_->value);
        if (!ready)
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
            if (!device_result_.valid)
                throw std::logic_error("No device-consistent periodic Loop3 result is available to download");
            if (!device_result_.arena) return {};
            return download_arena(*device_result_.arena);
        }
#endif
        throw std::logic_error("Select periodic Loop3 device residency before downloading result");
    }

    template<class Visit>
    void for_each_device_result(Visit visit) const {
#if DDLA_HAS_GPU
        if (device_) {
            if (!device_result_.valid)
                throw std::logic_error("No device-consistent periodic Loop3 result is available");
            if (!device_result_.arena) return;
            for (const auto& [k, b] : device_result_.arena->blocks)
                visit(k[0], k[1], periodic_detail::cell(k), b.dims,
                      static_cast<const T*>(device_result_.arena->values.data() + b.offset));
            return;
        }
#endif
        throw std::logic_error("Device output requires periodic Loop3 device residency");
    }

private:
    MPI_Comm comm_handle() const noexcept { return comm_ ? comm_->value : MPI_COMM_NULL; }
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

    bool check_spinor_=false;
#if DDLA_HAS_GPU
    // Inspect the screened store, including periodic aliases. No result
    // depends on a spin label or on the values of a previous input.
    void check_mirror(Link role, Input& input, periodic_detail::Verdict& verdict) {
        using namespace periodic_detail;
        const auto& store=input.store;
        if (store.owner.empty() || input.padded || ranks_<2 ||
            gw_layout_==GwLayout::Grid || left_[1].size()<2) return;
        // Budgeted row waves also benefit from checked W and real C, as
        // does the sliced grid when a low-memory vote rejects the waves.
        if (left_[1].size()>std::size_t(ranks_) &&
            (gw_layout_!=GwLayout::Auto || ranks_<3)) return;
        if (role==Link::a) {
            int real=1;
            for (const auto& [k,t]:store.local)
                for (auto x:*t.data) if (std::imag(x)!=0 || !std::isfinite(std::real(x))) real=0;
            MPI_Allreduce(MPI_IN_PLACE,&real,1,MPI_INT,MPI_MIN,comm_->value);
            input.real=real!=0;
            return;
        }
        if (role!=Link::a0b0 && role!=Link::a1b1) return;
        for (const auto& [k,r]:store.owner)
            if (!store.owner.count(reversed_key(k,period_))) return;
        // Compare each reversed pair once, on the owner of its smaller
        // key. Both peers traverse the same directory in the same order.
        // Send directly from folded storage rather than folding W again.
        Local remote;
        std::vector<MPI_Request> requests;
        verdict.run([&] {
            for (const auto& [k,r]:store.owner) {
                const auto m=reversed_key(k,period_);
                if (!(k<m)) continue;
                const int peer=store.owner.at(m);
                if (r==peer || (rank_!=r && rank_!=peer)) continue;
                if (rank_==r) remote.try_emplace(m,input.shape_fn(m));
                count(input.shape_fn(m));  // Validate before posting any transfers.
                requests.emplace_back();
            }
        });
        verdict.agree();
        std::size_t next=0;
        for (const auto& [k,r]:store.owner) {
            const auto m=reversed_key(k,period_);
            if (!(k<m)) continue;
            const int peer=store.owner.at(m);
            if (r==peer) continue;
            if (rank_==r) {
                auto& t=remote.at(m);
                MPI_Irecv(t.ptr(),count(t.shape),datatype<T>(),peer,0,comm_->value,&requests[next++]);
            } else if (rank_==peer) {
                const auto& t=store.local.at(m);
                MPI_Isend(t.ptr(),count(t.shape),datatype<T>(),r,0,comm_->value,&requests[next++]);
            }
        }
        for (std::size_t i=0;i<next;) {
            const int n=int(std::min<std::size_t>(INT_MAX,next-i));
            MPI_Waitall(n,requests.data()+i,MPI_STATUSES_IGNORE);
            i+=n;
        }
        // W must be exactly Hermitian. Bound both the absolute and
        // relative residual of G independently for each time sign.
        const bool exact=role==Link::a0b0;
        std::array<double,2> residual{};
        verdict.run([&] {
            for (const auto& [k,t]:store.local) {
                const auto rev=reversed_key(k,period_);
                if (rev<k) continue;
                const auto& u=store.owner.at(rev)==rank_ ? store.local.at(rev) : remote.at(rev);
                const auto m=t.shape[0],n=t.shape[1];
                for (std::size_t i=0;i<m;++i) for (std::size_t j=0;j<n;++j) {
                    const std::complex<double> x=t.ptr()[i*n+j],y=u.ptr()[j*m+i];
                    if (exact) {
                        if (x!=std::conj(y) || !std::isfinite(x.real()) || !std::isfinite(x.imag())) {
                            residual[0]=1;return;
                        }
                    } else {
                        const auto error=std::abs(x-std::conj(y));
                        const auto scale=std::max(std::abs(x),std::abs(y));
                        if (!std::isfinite(error) || !std::isfinite(scale)) { residual[0]=1;return; }
                        residual[0]=std::max(residual[0],error);
                        residual[1]=std::max(residual[1],scale);
                    }
                }
            }
        });
        verdict.agree();
        MPI_Allreduce(MPI_IN_PLACE,residual.data(),2,MPI_DOUBLE,MPI_MAX,comm_->value);
        input.adjoint=residual[0]<=(exact ? 0. : std::min(1.e-11,1.e-8*residual[1]));
    }
#endif
    std::shared_ptr<Input> make_input(Link role, const Native& values, double threshold,
                                      const periodic_detail::Directory* keep = nullptr) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        double root_threshold = threshold;
        MPI_Bcast(&root_threshold, 1, MPI_DOUBLE, 0, comm_->value);
        require(comm_->value, threshold == root_threshold, "Inconsistent or NaN periodic Loop3 threshold");
        auto shape_fn = [this, role](const Key& k) {
            return loop3_tensor_shape(role, k, left_, right_);
        };
        bool direct_w=false;
#if DDLA_HAS_GPU
        direct_w=classify_gw_c_ && role==Link::a0b0;
#endif
        auto next_store = distribute_shaped(comm_->value, rank_, ranks_, period_, shape_fn, values,
                                            threshold, nullptr, keep, direct_w);
        return finish_input(role, std::move(next_store), false);
    }

    std::shared_ptr<Input> finish_input(Link role, Store next_store, bool padded) {
        using namespace periodic_detail;
        auto shape_fn = [this, role](const Key& k) {
            return loop3_tensor_shape(role, k, left_, right_);
        };
        Verdict verdict(comm_->value);
        std::shared_ptr<Input> input;
        const std::uint64_t id = ++next_input_id_;
        verdict.run([&] {
            input = std::make_shared<Input>();
            input->id = id;
            input->store = std::move(next_store);
            input->padded = padded;
            input->shape_fn = std::move(shape_fn);
#if DDLA_HAS_GPU
            if (device_) {
                auto arena = std::make_unique<Loop3Arena<T>>(device_->queue());
                for (const auto& [k, tile] : input->store.local) arena->add(k, tile.shape);
                std::vector<T> host(arena->length);
                std::vector<std::pair<const T*, const typename Loop3Arena<T>::Block*>> copies;
                copies.reserve(arena->blocks.size());
                for (const auto& [k, b] : arena->blocks) copies.emplace_back(input->store.local.at(k).ptr(), &b);
                parallel_tiles(copies.size(), [&](std::size_t i) {
                    std::copy_n(copies[i].first, copies[i].second->size, host.data() + copies[i].second->offset);
                });
                device_->upload(host, arena->values);
                gpu::sync(device_->queue());
                input->device = std::move(arena);
            }
#endif
        });
        verdict.agree();
#if DDLA_HAS_GPU
        if (device_) {
            if (classify_gw_c_ && check_spinor_ && !sectors_.active())
                check_mirror(role,*input,verdict);
            if (classify_gw_c_ && role == Link::a)
                compact_gw_->classify_coeff(*input->device, input->store, verdict);
            input->store.local.clear();
        }
#endif
        return input;
    }

    // Fold periodic aliases and threshold the two fields independently
    // before comparing their directories. Added tiles are exact zeros.
    void set_signed_g(const Native& plus, const Native& minus, double threshold,
                      const std::array<std::string,2>& names) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");
        const auto comm = comm_->value;
        const auto roles = {Link::a1b1, Link::a1b2, Link::a2b1, Link::a2b2};
        validate_shared_roles(roles, false);
        double root = threshold;
        MPI_Bcast(&root, 1, MPI_DOUBLE, 0, comm);
        require(comm, root == threshold && names[0] != names[1], "Invalid signed GW fields or threshold");
        auto dims = [this](const Key& k) { return loop3_tensor_shape(Link::a1b1, k, left_, right_); };
        Store a = distribute_shaped(comm, rank_, ranks_, period_, dims, plus, threshold);
        Store b = distribute_shaped(comm, rank_, ranks_, period_, dims, minus, threshold);
        Verdict verdict(comm);
        bool padded = false;
        if (!a.owner.empty() && !b.owner.empty() && a.owner != b.owner) {
            Directory both;
            Native moving;
            verdict.run([&] {
                both = a.owner;
                both.insert(b.owner.begin(), b.owner.end());
                // Limit added work both by tile count and by byte weight.
                // Each sign must cover at least 7/8 of the common layout.
                if (both.size() - std::min(a.owner.size(), b.owner.size()) > both.size()/8) return;
                std::uint64_t total=0, missing_a=0, missing_b=0;
                for (const auto& [k,r] : both) {
                    const auto n = count(dims(k));
                    total += n;
                    if (!a.owner.count(k)) missing_a += n;
                    if (!b.owner.count(k)) missing_b += n;
                }
                if (std::max(missing_a,missing_b) > total/8) return;
                padded = true;
                for (auto& [k,t] : b.local)
                    if (both.at(k) != rank_) moving[k[0]][{k[1],cell(k)}] = std::move(t);
            });
            verdict.agree();
            if (padded) {
                // Retain all first-sign owners. Only displaced second-sign
                // blocks travel. There is one contributor per folded block.
                auto arrived = distribute_shaped(comm, rank_, ranks_, period_, dims, moving, -1., &both);
                verdict.run([&] {
                    for (const auto& [k,r] : both) {
                        if (r != rank_) { b.local.erase(k); continue; }
                        if (!a.owner.count(k)) a.local.try_emplace(k, dims(k));
                        if (!b.owner.count(k)) b.local.try_emplace(k, dims(k));
                    }
                    b.local.merge(arrived.local);
                    a.owner = both;
                    b.owner = std::move(both);
                });
                verdict.agree();
            }
        }
        auto first = finish_input(Link::a1b1, std::move(a), padded);
        auto second = finish_input(Link::a1b1, std::move(b), padded);
        decltype(fields_) staged;
        verdict.run([&] {
            for (Link r : roles) {
                staged.try_emplace(RoleKey{r, names[0]}, first);
                staged.try_emplace(RoleKey{r, names[1]}, second);
            }
        });
        verdict.agree();
        for (Link r : roles) for (const auto& name : names) erase_field(RoleKeyView{r, name});
        fields_.merge(staged);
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
    // Complete the downloaded output on its original owners. The first
    // sign also remains available through the device-result interface.
    void restore_spinor(Native& result,const Directory& owners,
                        const OutShape& dims,periodic_detail::Verdict& verdict,
                        periodic_detail::Loop3Arena<T>* device_result) {
        using namespace periodic_detail;
        Native missing;
        verdict.run([&] {
            for (const auto& [a,row]:result) for (const auto& [br,t]:row) {
                const auto k=key(a,br.first,br.second),r=reversed_key(k,period_);
                if (!compact_gw_->skipped(r)) continue;
                Tile m(dims(r));
                const auto rows=t.shape[0],cols=t.shape[1];
                for (std::size_t i=0;i<rows;++i) for (std::size_t j=0;j<cols;++j) {
                    const auto x=t.ptr()[i*cols+j];
                    if constexpr (std::is_same_v<T,std::complex<double>>)
                        m.ptr()[j*rows+i]=std::conj(x);
                    else m.ptr()[j*rows+i]=x;
                }
                missing[r[0]].emplace(std::make_pair(r[1],cell(r)),std::move(m));
            }
        });
        verdict.agree();
        auto incoming=distribute_shaped(comm_->value,rank_,ranks_,period_,dims,missing,-1.,&owners);
        verdict.run([&] {
            if (incoming.owner.size()!=compact_gw_->profile().mirrored)
                throw std::logic_error("Incomplete periodic spinor output");
            for (auto& [k,t]:incoming.local) {
                if (!compact_gw_->skipped(k))
                    throw std::logic_error("Unexpected periodic spinor output");
                result.at(k[0]).at({k[1],cell(k)})=std::move(t);
            }
            if (!device_result) return;
            std::vector<T> host(device_result->length);
            for (const auto& [k,b]:device_result->blocks)
                std::copy_n(result.at(k[0]).at({k[1],cell(k)}).ptr(),b.size,host.data()+b.offset);
            device_->upload(host,device_result->values);
            gpu::sync(device_->queue());
        });
        verdict.agree();
    }
    Native download_arena(const periodic_detail::Loop3Arena<T>& arena) const {
        Native out;
        auto data = arena.download();
        for (const auto& [k, b] : arena.blocks) {
            Tile tile(b.dims);
            std::copy_n(data.data() + b.offset, b.size, tile.ptr());
            out[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), std::move(tile));
        }
        return out;
    }
    void invalidate_arena(const periodic_detail::Loop3Arena<T>* arena) {
        if (compact_gw_) compact_gw_->discard(arena);
        halo_cache_.erase(arena);
    }
    void clear_gpu_plan() noexcept {
        gpu_plan_.valid = false;
        gpu_plan_.labels.clear();
        gpu_plan_.requested_roles.clear();
        gpu_plan_.slots.clear();
        gpu_plan_.input_routes.clear();
        gpu_plan_.patterns.clear();
        gpu_plan_.interms.clear();
        gpu_plan_.out_owner.reset();
    }
    void clear_device_cache() {
        halo_cache_.clear();
        device_result_.clear();
        clear_gpu_plan();
    }
#endif

    const Input* find_input(Link role, const RoleNames& names) const noexcept {
        const auto fit = fields_.find(RoleKeyView{role, names[link_index(role)]});
        return fit == fields_.end() ? nullptr : fit->second.get();
    }

    void execute(const Pattern* labels, std::size_t nlabels_sz, const RoleNames& names,
                 double fac_add, bool may_accumulate, bool download, Native* out_host,
                 const Input* partner = nullptr, Native* other_out = nullptr) {
        using namespace periodic_detail;
        if (!comm_) throw std::logic_error("Periodic Loop3 needs set_parallel");

        // Local failures are agreed before every exchange and before return.
        Verdict verdict(comm_->value);

        restored_x_ = 0;
#if DDLA_HAS_GPU
        if (compact_gw_) compact_gw_->profile() = {};
#endif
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

        // Agree collectively on accumulation mode so ranks with zero local prior
        // blocks participate identically in ownership pinning and host commit.
        bool accumulate_into_result = false;
        if (may_accumulate && out_host) {
            int has_existing = 0;
            for (const auto& [a, row] : *out_host) {
                for (const auto& [br, tile] : row) {
                    if (!is_absent_tile(tile)) {
                        has_existing = 1;
                        break;
                    }
                }
                if (has_existing) break;
            }
            MPI_Allreduce(MPI_IN_PLACE, &has_existing, 1, MPI_INT, MPI_LOR, comm_->value);
            accumulate_into_result = (has_existing != 0);
        }

        if (nlabels_sz == 0) {
#if DDLA_HAS_GPU
            if (device_) device_result_.clear();
#endif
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

        // When accumulating into an existing distributed Native result, validate
        // existing tile bases/shapes and collect global single-owner assignments.
        Directory existing_owner;
        if (accumulate_into_result) {
            std::vector<Key> local_existing_keys;
            bool existing_valid = true;
            verdict.run([&] {
                for (const auto& [a, row] : *out_host) {
                    const auto ra = out_row->find(a);
                    for (const auto& [br, tile] : row) {
                        if (is_absent_tile(tile)) continue;
                        const auto cb = out_col->find(br.first);
                        if (ra == out_row->end() || cb == out_col->end() ||
                            br.second != displacement(br.second, {}, {}, period_) ||
                            !has_valid_shape_and_storage(tile, RI::Shape_Vector{ra->second, cb->second})) {
                            existing_valid = false;
                            break;
                        }
                        local_existing_keys.push_back(key(a, br.first, br.second));
                    }
                    if (!existing_valid) break;
                }
            });
            verdict.agree();
            require(comm_->value, existing_valid,
                    "Existing periodic Loop3 accumulation result has incompatible atom, cell, shape or backing storage");
            bool single_owner = true;
            visit_keys(comm_->value, rank_, ranks_, local_existing_keys, [&](const Key& k, int owner) {
                verdict.run([&] {
                    auto [it, inserted] = existing_owner.try_emplace(k, owner);
                    if (!inserted) single_owner = false;
                });
            });
            verdict.agree();
            require(comm_->value, single_owner,
                    "Existing periodic Loop3 accumulation result must have a single owner per block");
        }

        plan_stats_ = {};
        if (patterns.empty()) {
            gw_host_plan_.reset();
            gw_cost_.reset();
#if DDLA_HAS_GPU
            if (device_) {
                device_result_.clear();
                if (!accumulate_into_result && fac_add == 1.0) {
                    device_result_.out_row = out_row;
                    device_result_.out_col = out_col;
                    device_result_.valid = true;
                }
            }
#endif
            if (out_host && !accumulate_into_result) out_host->clear();
            last_out_row_ = out_row;
            last_out_col_ = out_col;
            return;
        }

        const OutShape out_shape{out_row, out_col};
        const double plan_start = MPI_Wtime();
        auto planned = [&](std::size_t size) {
            plan_stats_.outputs = size;
            plan_stats_.seconds = MPI_Wtime() - plan_start;
        };

#if DDLA_HAS_GPU
        // Compact GW keeps one C layout and streams X. Both signs reuse
        // the same Loop3 directories and the same GPU input allocations.
        const auto& gw = patterns.front();
        const std::array<const Store*, 5> stores{&gw.a->store, &gw.w->store, &gw.g->store};
        const bool mirrors=compact_gw_ && check_spinor_ && partner && download && other_out &&
            !sectors_.active() && gw.a==gw.b && gw.a->real && gw.w->adjoint &&
            gw.g->adjoint && partner->adjoint;
        auto run_compact = [&] {
            planned(compact_gw_->output_owners()->size());
            plan_stats_.reused = compact_gw_->profile().reused;
            compact_gw_->profile().plan = plan_stats_.seconds;
            device_result_.clear();
            // A numerically screened zero may break covariance of one
            // star. Contract its blocks directly even on a now full grid.
            const bool padded = gw.g->padded || (partner && partner->padded);
            compact_gw_->profile().padded = padded;
            auto other = compact_gw_->run({gw.a->device.get(), gw.w->device.get(), gw.g->device.get()},
                                          verdict, gw_stars_, restored_x_,
                                          partner ? partner->device.get() : nullptr,mirrors,
                                          partner && gw.a==gw.b && gw.a->real,
                                          partner && check_spinor_ && gw.w->adjoint);
            auto first = compact_gw_->take_result();
            if (download) {
                Native result;
                verdict.run([&] {
                    result = download_arena(*first);
                    if (other_out) *other_out = download_arena(*other);
                });
                verdict.agree();
                if (compact_gw_->profile().mirrored) {
                    const auto& owners=*compact_gw_->output_owners();
                    restore_spinor(result,owners,out_shape,verdict,first.get());
                    restore_spinor(*other_out,owners,out_shape,verdict,nullptr);
                }
                out_host->swap(result);
            }
            device_result_.out_row = last_out_row_ = out_row;
            device_result_.out_col = last_out_col_ = out_col;
            device_result_.out_owner = compact_gw_->output_owners();
            device_result_.arena = std::move(first);
            device_result_.valid = true;
        };
        if (compact_gw_) {
            if (compact_gw_->matches(stores, partner != nullptr)) {
                compact_gw_->profile().reused = true;
                run_compact();
                return;
            }
        } else if (device_) {
            std::vector<const Input*> current_inputs;
            std::vector<std::uint64_t> req_ids;
            int matched = 0;
            verdict.run([&] {
                matched = gpu_plan_matches(
                    labels, nlabels_sz, names,
                    accumulate_into_result ? &existing_owner : nullptr,
                    current_inputs, req_ids) ? 1 : 0;
            });
            verdict.agree();
            MPI_Allreduce(MPI_IN_PLACE, &matched, 1, MPI_INT, MPI_LAND, comm_->value);
            if (matched) {
                for (std::size_t i = 0; i < gpu_plan_.requested_roles.size(); ++i)
                    gpu_plan_.requested_roles[i].last_id = req_ids[i];
                for (std::size_t s = 0; s < gpu_plan_.slots.size(); ++s)
                    gpu_plan_.slots[s].last_id = current_inputs[s]->id;
                plan_stats_.reused = true;
                planned(gpu_plan_.out_owner->size());
                run_gpu_plan(current_inputs, out_row, out_col, fac_add, accumulate_into_result, download, out_host, verdict);
                last_out_row_ = out_row;
                last_out_col_ = out_col;
                return;
            }
        }
#endif
        std::vector<IntermSpec> interms;
        Directory out_owner;
        std::set<Key> outputs;

        auto policy = gpu_requested_ ? Placement::AtomGrid : Placement::ByBytes;
#if DDLA_HAS_GPU
        // Query once on a compact plan miss. Never enter a collective
        // inside the allocation/graph traversal guarded by verdict.run.
        bool shared_row = false;
        const bool budget_rows = compact_gw_ && partner && check_spinor_ &&
            !sectors_.active() && !accumulate_into_result && !gw_weights_ &&
            gw_layout_ == GwLayout::Auto && left_[1].size() >= 2 &&
            stores[G]->owner.size()/ranks_ >= 16;
        unsigned long long free_min = 0;
        if (budget_rows) {
            std::size_t available = 0, total = 0;
            auto queue = device_->queue();
            if (ddla::ddlaSetDevice(queue) == ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS &&
                ddla::ddlaMemGetInfo(queue,&available,&total) == ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS)
                free_min = gw_row_capacity(available,total,gw.w->device->values.size()*sizeof(T));
            MPI_Allreduce(MPI_IN_PLACE,&free_min,1,MPI_UNSIGNED_LONG_LONG,MPI_MIN,comm_->value);
        }
#endif
        // Plan deduplicated intermediates and reachable outputs.
        verdict.run([&] {
            const auto& first = patterns.front();
            const bool reuse = gw_host_plan_ &&
                gw_host_plan_->inputs.matches(first.a->store.owner, first.w->store.owner, first.g->store.owner);
            if (!reuse) {
                gw_cost_.reset();
                gw_host_plan_.reset();
            }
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
                    if (!reuse)
                        visit_cg_support(a->store.owner, g->store.owner, period_, false,
                                         [&](const Key& k) { spec.dir.try_emplace(k, -1); });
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
                    if (!reuse)
                        visit_cg_support(b->store.owner, m->store.owner, period_, true,
                                         [&](const Key& k) { spec.dir.try_emplace(k, -1); });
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
                    if (!reuse)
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
                    if (reuse) break;
                    visit_loop3(Stage::Close22, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.left_id].dir, empty, period_,
                                [&](const Term& t) {
                                    if (!sectors_.accepts(t.out)) return;
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    if (gpu_requested_ && partner)
                                        count({left_[0].at(t.input[0][0]), right_[1].at(t.out[1]),
                                               right_[2].at(t.input[0][1])});
                                    count({right_[p.cp.axis_b].at(t.input[2][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][0]),
                                           right_[2].at(t.input[0][1])});
                                });
                    break;
                case Topology::Close21:
                    p.left_id = get_left(p.a, p.cp.axis_a, p.g, 1 - p.cp.axis_b);
                    if (reuse) break;
                    visit_loop3(Stage::Close21, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.left_id].dir, empty, period_,
                                [&](const Term& t) {
                                    if (!sectors_.accepts(t.out)) return;
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    count({right_[p.cp.axis_b].at(t.input[2][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][0]),
                                           right_[1 - p.cp.axis_b].at(t.input[0][1])});
                                });
                    break;
                case Topology::Close12:
                    p.right_id = get_right(p.b, p.cp.axis_b, p.g, 1 - p.cp.axis_a);
                    if (reuse) break;
                    visit_loop3(Stage::Close12, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.right_id].dir, empty, period_,
                                [&](const Term& t) {
                                    if (!sectors_.accepts(t.out)) return;
                                    outputs.insert(t.out);
                                    interms[p.right_id].dir.at(t.input[0]) = 0;
                                    count({left_[p.cp.axis_a].at(t.input[2][0]),
                                           right_[1 - p.cp.axis_b].at(t.input[0][0]),
                                           left_[1 - p.cp.axis_a].at(t.input[0][1])});
                                });
                    break;
                case Topology::Pair11:
                    p.pair_id = get_pair(p.a, p.cp.axis_a, p.w, p.g, p.cp.axis_b);
                    if (reuse) break;
                    visit_loop3(Stage::Close11, p.a->store.owner, p.b->store.owner, p.w->store.owner,
                                p.g->store.owner, interms[p.pair_id].dir, empty, period_,
                                [&](const Term& t) {
                                    if (!sectors_.accepts(t.out)) return;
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
                                    if (!sectors_.accepts(t.out)) return;
                                    outputs.insert(t.out);
                                    interms[p.left_id].dir.at(t.input[0]) = 0;
                                    interms[p.right_id].dir.at(t.input[1]) = 0;
                                });
                    break;
                }
            }
            if (reuse) {
                plan_stats_.reused = true;
                out_owner = gw_host_plan_->out;
                for (std::size_t i = 0; i < interms.size(); ++i)
                    interms[i].dir = gw_host_plan_->intermediates.at(i);
                return;
            }
            if (outputs.empty()) return;
            auto output_bytes = [&](const Key& k) {
                return sizeof(T) * std::size_t(count(out_shape(k)));
            };
#if DDLA_HAS_GPU
            bool common_rows = false;
            if (compact_gw_ && !sectors_.active()) {
                if (gw_layout_ == GwLayout::Row) policy = Placement::GwRows;
                if (gw_layout_ == GwLayout::Auto && !accumulate_into_result) {
                    out_owner = place_3d(outputs, ranks_, output_bytes);
                    const GwRowBudget budget{std::size_t(free_min),panel_terms_,stores[C]->owner};
                    const bool full = budget_rows && std::all_of(interms.begin(),interms.end(),
                        [&](const auto& field) {
                            return field.dir.size()==outputs.size() &&
                                std::all_of(field.dir.begin(),field.dir.end(),[&](const auto& entry) {
                                    return entry.second==0 && outputs.count(entry.first);
                                });
                        });
                    if (select_gw_rows<T>(outputs, out_owner, ranks_, period_, left_[1], left_[0],
                                          stores[G]->owner.size(), stores[W]->owner.size(),
                                          full ? &budget : nullptr)) {
                        policy = Placement::GwRows;
                        common_rows = full;
                        shared_row = full && gw_wave_count(out_owner)>1;
                    }
                }
            }
#endif
            for (auto& spec : interms) {
#if DDLA_HAS_GPU
                // Keep every dense field on the owners priced above. A
                // second, independent 1.25 check could split just X or H.
                if (common_rows) spec.dir = out_owner;
                else
#endif
                {
                    std::vector<Key> needed;
                    for (const auto& [k, used] : spec.dir)
                        if (used == 0) needed.push_back(k);
                    spec.dir = place_periodic(needed, ranks_, policy, [&](const Key& k) {
                        return sizeof(T) * std::size_t(count(spec.shape_fn(k)));
                    });
                }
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
            if (out_owner.empty() && (!accumulate_into_result || existing_owner.empty())) {
                // Place all irreducible keys first so screened spin channels agree on owners.
                out_owner = place_periodic(sectors_.placement_keys(outputs), ranks_, policy, output_bytes);
                if (out_owner.size() != outputs.size()) {
                    for (auto it = out_owner.begin(); it != out_owner.end();) {
                        if (!outputs.count(it->first)) it = out_owner.erase(it);
                        else ++it;
                    }
                }
            } else if (out_owner.empty()) {
                std::vector<Key> new_outputs;
                new_outputs.reserve(outputs.size());
                for (const Key& k : outputs) {
                    const auto it = existing_owner.find(k);
                    if (it != existing_owner.end()) out_owner.emplace(k, it->second);
                    else new_outputs.push_back(k);
                }
                if (!new_outputs.empty()) {
                    Directory placed = place_periodic(new_outputs, ranks_, policy, output_bytes);
                    out_owner.merge(placed);
                }
            }
            // Only the GW facade can install weights. Sector ownership
            // and explicit compact layouts always take precedence.
            if (gw_weights_ && !sectors_.active() && !accumulate_into_result
#if DDLA_HAS_GPU
                && gw_layout_ == GwLayout::Auto
#endif
            ) {
                gw_cost_ = choose_gw_placement<T>(policy, ranks_, *gw_weights_, left_[1], left_[0],
                    period_, gw_model_pair_, first.a->store.owner, first.w->store.owner,
                    first.g->store.owner, interms, out_owner);
                policy = gw_cost_->placement;
            }
#if DDLA_HAS_GPU
            // Compact GPU GW: even out the work of the atom-grid columns.
            if (compact_gw_ && policy == Placement::AtomGrid && !gw_weights_ && !accumulate_into_result)
                balance_gw_placement<T>(ranks_, left_[1], left_[0], period_, partner != nullptr,
                    first.a->store.owner, first.w->store.owner, first.g->store.owner, interms, out_owner);
#endif
            if (cache_gw_host_ && !sectors_.active() && !accumulate_into_result) {
                auto plan = std::make_unique<GwHostPlan>();
                plan->inputs = {first.a->store.owner, first.w->store.owner, first.g->store.owner};
                plan->out = out_owner;
                for (const auto& spec : interms) plan->intermediates.push_back(spec.dir);
                gw_host_plan_ = std::move(plan);
            }
        });
        verdict.agree();
        if (out_owner.empty()) {
#if DDLA_HAS_GPU
            if (device_) {
                device_result_.clear();
                if (!accumulate_into_result && fac_add == 1.0) {
                    device_result_.out_row = out_row;
                    device_result_.out_col = out_col;
                    device_result_.valid = true;
                }
            }
#endif
            if (out_host && !accumulate_into_result) out_host->clear();
            last_out_row_ = out_row;
            last_out_col_ = out_col;
            return;
        }
        outputs.clear();

#if DDLA_HAS_GPU
        if (compact_gw_) {
            // A and B share C, and all four links share G. The two left
            // closures share one X, so there are exactly three intermediates.
            Directory left, right, h;
            for (auto& spec : interms) {
                if (spec.stage == Stage::LeftCG) left = std::move(spec.dir);
                if (spec.stage == Stage::RightCG) right = std::move(spec.dir);
                if (spec.stage == Stage::Pair11) h = std::move(spec.dir);
            }
            compact_gw_->plan(stores, std::move(left), std::move(right), std::move(h),
                              std::move(out_owner), partner != nullptr, policy == Placement::GwRows, verdict,check_spinor_,shared_row);
            run_compact();
            return;
        }
        if (device_) {
            std::vector<const Input*> current_inputs;
            build_gpu_plan(labels, nlabels_sz, names, patterns, interms, out_owner, out_shape, current_inputs, verdict);
            planned(gpu_plan_.out_owner->size());
            run_gpu_plan(current_inputs, out_row, out_col, fac_add, accumulate_into_result, download, out_host, verdict);
            last_out_row_ = out_row;
            last_out_col_ = out_col;
            return;
        }
#endif
        planned(out_owner.size());
        execute_cpu(patterns, interms, out_owner, out_shape, fac_add, accumulate_into_result,
                    out_host, verdict, partner, other_out);
        last_out_row_ = out_row;
        last_out_col_ = out_col;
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

    template<class ProduceFn>
    void commit_host_output(ProduceFn&& produce, double fac_add, bool accumulate_into_result,
                            Native* out_host, periodic_detail::Verdict& verdict) const {
        if (!out_host) {
            verdict.agree();
            return;
        }
        const T scale = T(fac_add);
        // A failed call keeps the previous result on every rank: each rank commits
        // only after all ranks have assembled and agreed.
        if (!accumulate_into_result) {
            Native fresh;
            verdict.run([&] {
                produce([&](const Key& k, Tile&& tile) {
                    if (fac_add != 1.0) {
                        const int n = periodic_detail::count(tile.shape);
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    fresh[k[0]].emplace(std::make_pair(k[1], periodic_detail::cell(k)), std::move(tile));
                });
            });
            verdict.agree();
            out_host->swap(fresh);
            return;
        }
        Native staged_new_rows;
        std::map<int, std::map<std::pair<int, Cell>, Tile>> staged_existing_rows;
        std::vector<std::pair<Tile*, Tile>> replacements;
        verdict.run([&] {
            produce([&](const Key& k, Tile&& tile) {
                const auto br = std::make_pair(k[1], periodic_detail::cell(k));
                const int n = periodic_detail::count(tile.shape);
                auto row_it = out_host->find(k[0]);
                if (row_it == out_host->end()) {
                    if (fac_add != 1.0) {
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    staged_new_rows[k[0]].emplace(br, std::move(tile));
                    return;
                }
                auto col_it = row_it->second.find(br);
                if (col_it == row_it->second.end()) {
                    if (fac_add != 1.0) {
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    staged_existing_rows[k[0]].emplace(br, std::move(tile));
                    return;
                }
                if (periodic_detail::is_absent_tile(col_it->second)) {
                    if (fac_add != 1.0) {
                        T* p = tile.ptr();
                        for (int i = 0; i < n; ++i) p[i] *= scale;
                    }
                    replacements.emplace_back(&col_it->second, std::move(tile));
                    return;
                }
                if (!periodic_detail::has_valid_shape_and_storage(col_it->second, tile.shape)) {
                    throw std::invalid_argument("Incompatible tile shape or backing storage during periodic Loop3 accumulation");
                }
                Tile updated(tile.shape);
                const T* old_p = col_it->second.ptr();
                const T* add_p = tile.ptr();
                T* dst_p = updated.ptr();
                for (int i = 0; i < n; ++i) dst_p[i] = old_p[i] + scale * add_p[i];
                replacements.emplace_back(&col_it->second, std::move(updated));
            });
        });
        verdict.agree();
        for (auto& [dst, next] : replacements) *dst = std::move(next);
        for (auto& [a, cols] : staged_existing_rows) out_host->at(a).merge(cols);
        out_host->merge(staged_new_rows);
    }

    void write_output_host(Store& result_store, double fac_add, bool accumulate_into_result,
                           Native* out_host, periodic_detail::Verdict& verdict) const {
        commit_host_output([&](auto&& emit) {
            for (auto& [k, tile] : result_store.local) emit(k, std::move(tile));
        }, fac_add, accumulate_into_result, out_host, verdict);
    }

    void execute_cpu(const std::vector<ActivePattern>& patterns,
                     std::vector<IntermSpec>& interms,
                     Directory& out_owner,
                     const OutShape& out_shape,
                     double fac_add, bool accumulate_into_result,
                     Native* out_host, periodic_detail::Verdict& verdict,
                     const Input* partner, Native* other_out) {
        using namespace periodic_detail;
        const Directory empty;

        // Pre-transpose on-center axes (0 <-> 1) locally on CPU when axis == 1,
        // guarded by verdict so rank-local allocation failures propagate cleanly.
        std::map<const Input*, Store> swapped_cache;
        std::vector<std::unique_ptr<Store>> interm_stores;
        // Both signs use the same directories, splits and request order.
        std::vector<Local> other_interms;
        Local other_result;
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
            if (partner) other_interms.resize(interms.size());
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
                                      const Local* other_input, Local* other_target,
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
                        s, OutputLanes(s), ops, op_shapes, rank_, batches, static_cast<std::size_t>(team),
                        other_input != nullptr));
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
                run_batch_cpu(stg, nop, batch, ops, op_shapes, target, target_shape,
                              other_input, other_target, pool, verdict);
                batch.clear();
            }
        };

        Store result_store{std::move(out_owner), {}};

        auto ensure_interm = [&](int id) {
            if (id < 0 || interm_stores[id]) return;
            auto& spec = interms[id];
            std::unique_ptr<Store> st;
            Directory images;
            verdict.run([&] {
                st = std::make_unique<Store>();
                st->owner = std::move(spec.dir);
                if (spec.stage == Stage::LeftCG || spec.stage == Stage::RightCG)
                    images = split_gw_images(gw_stars_, st->owner);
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
                const Local* other_g = partner ? &partner->store.local : nullptr;
                Local* other_tmp = partner ? &other_interms[id] : nullptr;
                if (spec.stage == Stage::LeftCG) {
                    evaluate_stage_cpu(Stage::LeftCG, nop, ops, op_shapes, *st, out_sf,
                                       other_g, other_tmp, [&](auto emit) {
                        visit_loop3(Stage::LeftCG, spec.c_in->store.owner, empty, empty,
                                    spec.m_in->store.owner, empty, empty, period_, emit);
                    });
                } else if (spec.stage == Stage::RightCG) {
                    evaluate_stage_cpu(Stage::RightCG, nop, ops, op_shapes, *st, out_sf,
                                       other_g, other_tmp, [&](auto emit) {
                        visit_loop3(Stage::RightCG, empty, spec.c_in->store.owner, empty,
                                    spec.m_in->store.owner, empty, empty, period_, emit);
                    });
                } else {
                    evaluate_stage_cpu(Stage::Pair11, nop, ops, op_shapes, *st, out_sf,
                                       other_g, other_tmp, [&](auto emit) {
                        visit_loop3(Stage::Pair11, spec.c_in->store.owner, empty, spec.m_in->store.owner,
                                    spec.g_in->store.owner, empty, empty, period_, emit);
                    });
                }
            }
            if (!images.empty()) {
                verdict.run([&] {
                    const auto before = st->local.size();
                    restore_gw_images<T>(gw_stars_, images, rank_, st->local);
                    if (partner) restore_gw_images<T>(gw_stars_, images, rank_, other_interms[id]);
                    restored_x_ += (st->local.size() - before) * (partner ? 2 : 1);
                    st->owner.merge(images);
                });
                verdict.agree();
            }
            interm_stores[id] = std::move(st);
        };

        auto release_interm = [&](int id) {
            if (id < 0) return;
            if (--remaining_uses[id] == 0) {
                interm_stores[id].reset();
                if (partner) other_interms[id].clear();
            }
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
            const int id = p.left_id >= 0 ? p.left_id : (p.right_id >= 0 ? p.right_id : p.pair_id);
            evaluate_stage_cpu(stg, nop, ops, op_shapes, result_store, out_shape,
                               partner ? &other_interms[id] : nullptr, partner ? &other_result : nullptr,
                               [&](auto emit) {
                visit_loop3(stg, p.a->store.owner, p.b->store.owner, p.w->store.owner, p.g->store.owner,
                            *tmp1, *tmp2, period_, emit);
            });
            release_interm(p.left_id);
            release_interm(p.right_id);
            release_interm(p.pair_id);
        }
        write_output_host(result_store, fac_add, accumulate_into_result, out_host, verdict);
        if (partner) {
            // Both Native objects are private to the caller until every rank succeeds.
            verdict.run([&] {
                for (auto& [k, tile] : other_result)
                    (*other_out)[k[0]].emplace(std::make_pair(k[1], cell(k)), std::move(tile));
            });
            verdict.agree();
        }
    }

    template<class TargetShape>
    void run_batch_cpu(Stage stage, int nop, const std::vector<Term>& batch,
                       const std::array<const Store*, 3>& ops,
                       const std::array<OpShape, 3>& op_shapes,
                       Store& result, const TargetShape& out_shape,
                       const Local* other_input, Local* other_target,
                       periodic_detail::ReceivePool<T>& pool,
                       periodic_detail::Verdict& verdict) const {
        using namespace periodic_detail;
        using Ref = std::pair<int, Key>;
        std::map<Ref, std::set<int>> targets;
        // Only G (CG, Pair11) or its intermediate (closure) varies with tau.
        const int varying = stage == Stage::Pair11 ? 2 :
                            (stage == Stage::LeftCG || stage == Stage::RightCG ? 1 : 0);
        auto copies = [&](int idx) { return 1 + int(other_input && idx == varying); };
        std::array<std::map<Ref, Tile>, 2> received;
        std::vector<MPI_Request> requests;

        // As in chi0, keep only transfers involving this rank. The ordered
        // refs preserve the same message sequence on both ends of each link.
        verdict.run([&] {
            for (const Term& t : batch) {
                const int target = result.owner.at(t.out);
                for (int i = 0; i < nop; ++i) {
                    Ref ref{i, t.input[i]};
                    const int source = ops[i]->owner.at(ref.second);
                    if (source != target && (source == rank_ || target == rank_))
                        targets[ref].insert(target);
                }
            }
            std::size_t messages = 0;
            for (const auto& [ref, destinations] : targets) {
                if (rank_ == ops[ref.first]->owner.at(ref.second)) {
                    messages += destinations.size() * copies(ref.first);
                } else if (destinations.count(rank_)) {
                    const auto tile_shape = op_shapes[ref.first](ref.second);
                    const auto n = static_cast<std::size_t>(count(tile_shape));
                    // MPI overwrites the entire tile, including on a shape change.
                    for (int i = 0; i < copies(ref.first); ++i)
                        received[i].try_emplace(ref, Tile(tile_shape, pool.acquire(n)));
                    messages += copies(ref.first);
                }
            }
            requests.reserve(messages);
        });
        verdict.agree();
        // MPI preserves message order for each peer pair on this solver's private communicator.
        for (const auto& [ref, destinations] : targets) {
            const auto [idx, k] = ref;
            const int from = ops[idx]->owner.at(k);
            for (int i = 0; i < copies(idx); ++i) {
                if (rank_ == from) {
                    const Tile& tile = i ? other_input->at(k) : ops[idx]->local.at(k);
                    const int n = count(tile.shape);
                    for (int to : destinations)
                        MPI_Isend(tile.ptr(), n, datatype<T>(), to, 3, comm_->value, &requests.emplace_back());
                } else if (destinations.count(rank_)) {
                    Tile& tile = received[i].at(ref);
                    MPI_Irecv(tile.ptr(), count(tile.shape), datatype<T>(), from, 3, comm_->value,
                              &requests.emplace_back());
                }
            }
        }
        // One MPI_Waitall takes at most INT_MAX requests.
        for (std::size_t i = 0; i < requests.size();) {
            const int n = static_cast<int>(std::min<std::size_t>(requests.size() - i, INT_MAX));
            MPI_Waitall(n, requests.data() + i, MPI_STATUSES_IGNORE);
            i += static_cast<std::size_t>(n);
        }
        verdict.run([&] {
            auto get = [&](int idx, const Key& k, bool other = false) -> const Tile& {
                const bool second = other && idx == varying;
                if (ops[idx]->owner.at(k) != rank_) return received[second].at({idx, k});
                return second ? other_input->at(k) : ops[idx]->local.at(k);
            };
            std::map<Key, std::vector<const Term*>> groups;
            for (const Term& t : batch)
                if (result.owner.at(t.out) == rank_) groups[t.out].push_back(&t);
            struct Task { Tile* first; Tile* second; std::vector<const Term*> terms; };
            std::vector<Task> tasks;
            tasks.reserve(groups.size());
            for (auto& [k, terms] : groups) {
                auto& target = result.local.try_emplace(k, out_shape(k)).first->second;
                Tile* second = other_target ? &other_target->try_emplace(k, target.shape).first->second : nullptr;
                tasks.push_back({&target, second, std::move(terms)});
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
                ProductScratch<T> scratch, other_scratch;
                #pragma omp for schedule(dynamic)
                for (std::size_t ti = 0; ti < tasks.size(); ++ti) {
                    try {
                        auto& [target, second, terms] = tasks[ti];
                        for (const Term* t : terms) {
                            const Tile* third = nop == 3 ? &get(2, t->input[2]) : nullptr;
                            if (second && stage == Stage::Pair11) {
                                // Reuse C*W and its reorder for both G tiles.
                                product(scratch, periodic_detail::Stage::Pair11, t->input[1],
                                        get(0, t->input[0]), get(1, t->input[1]), third, *target,
                                        &get(2, t->input[2], true), second);
                            } else {
                                product_loop3(scratch, stage, t->input[1], get(0, t->input[0]),
                                              get(1, t->input[1]), third, *target);
                                if (second)
                                    product_loop3(other_scratch, stage, t->input[1], get(0, t->input[0], true),
                                                  get(1, t->input[1], true), third, *second);
                            }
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
            for (auto& sign : received)
                for (auto& [ref, tile] : sign) pool.release(std::move(tile.data));
        });
    }

#if DDLA_HAS_GPU
    bool gpu_plan_matches(const Pattern* labels, std::size_t nlabels,
                          const RoleNames& names,
                          const Directory* existing_owner,
                          std::vector<const Input*>& current_inputs,
                          std::vector<std::uint64_t>& req_ids) const {
        if (!gpu_plan_.valid || !gpu_plan_.out_owner || gpu_plan_.labels.size() != nlabels ||
            !std::equal(gpu_plan_.labels.begin(), gpu_plan_.labels.end(), labels))
            return false;
        if (existing_owner) {
            for (const auto& [k, owner] : *gpu_plan_.out_owner) {
                const auto it = existing_owner->find(k);
                if (it != existing_owner->end() && it->second != owner) return false;
            }
        }
        std::vector<const Input*> req_inputs(gpu_plan_.requested_roles.size(), nullptr);
        req_ids.resize(gpu_plan_.requested_roles.size());
        for (std::size_t i = 0; i < gpu_plan_.requested_roles.size(); ++i) {
            const auto& rr = gpu_plan_.requested_roles[i];
            const Input* in = find_input(rr.role, names);
            if (!in) return false;
            if (in->id != rr.last_id && in->store.owner != rr.owner) return false;
            req_inputs[i] = in;
            req_ids[i] = in->id;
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

        clear_gpu_plan();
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
            gpu_plan_.out_owner = std::make_shared<Directory>(std::move(out_owner));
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
                                auto it = gpu_plan_.out_owner->find(t.out);
                                if (it == gpu_plan_.out_owner->end()) return;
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
        });
        try {
            verdict.agree();
        } catch (...) {
            clear_gpu_plan();
            throw;
        }
        ++gpu_plan_gen_;
        gpu_plan_.valid = true;
    }

    void run_gpu_plan(const std::vector<const Input*>& current_inputs,
                      const Basis* out_row, const Basis* out_col,
                      double fac_add, bool accumulate_into_result, bool download,
                      Native* out_host, periodic_detail::Verdict& verdict) {
        using namespace periodic_detail;
        using Arena = Loop3Arena<T>;
        const Directory empty;

        device_result_.clear();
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

        std::unique_ptr<Arena> output_arena;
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
            const std::size_t n_interms = gpu_plan_.interms.size();
            std::vector<std::unique_ptr<Arena>> interm_local, interm_halo;
            // Declared after arenas so unwind syncs in-flight GPU work before freeing arena memory.
            struct SyncGuard {
                PeriodicLoop3Device<T>* dev;
                ~SyncGuard() { if (dev) dev->sync_nothrow(); }
            } sync_guard{device_.get()};

            std::vector<int> remaining_uses;
            verdict.run([&] {
                output_arena = zero_arena(*gpu_plan_.out_owner, gpu_plan_.out_shape);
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

            auto release_interms_gpu = [&](std::initializer_list<int> ids) {
                std::array<int, 3> to_free{};
                std::size_t n_free = 0;
                for (int id : ids) {
                    if (id >= 0 && --remaining_uses[id] == 0)
                        to_free[n_free++] = id;
                }
                if (n_free == 0) return;
                verdict.run([&] { device_->sync(); });
                verdict.agree();
                for (std::size_t i = 0; i < n_free; ++i) {
                    interm_halo[to_free[i]].reset();
                    interm_local[to_free[i]].reset();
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
                        run_stage_gpu(stg, *gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
                                      [&](auto emit) {
                                          visit_loop3(stg, empty, empty, empty, empty,
                                                      gpu_plan_.interms[pp.left_id].dir, gpu_plan_.interms[pp.right_id].dir, period_, emit);
                                      },
                                      [&](int op, const Key& k) {
                                          return op == 0 ? get_interm(pp.left_id, k) : get_interm(pp.right_id, k);
                                      });
                    } else if (stg == Stage::Close11) {
                        run_stage_gpu(stg, *gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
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
                        run_stage_gpu(stg, *gpu_plan_.out_owner, *output_arena, pp.work, pp.panels, pp.streaming,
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
                release_interms_gpu({pp.left_id, pp.right_id, pp.pair_id});
            }
            verdict.run([&] { device_->sync(); });
            verdict.agree();
            sync_guard.dev = nullptr;
        } catch (...) {
            clear_device_cache();
            throw;
        }

        auto commit_device_result = [&]() noexcept {
            device_result_.out_row = out_row;
            device_result_.out_col = out_col;
            device_result_.out_owner = gpu_plan_.out_owner;
            device_result_.arena = std::move(output_arena);
            device_result_.valid = true;
        };
        if (download && out_host) {
            commit_host_output([&](auto&& emit) {
                auto data = output_arena->download();
                for (const auto& [k, b] : output_arena->blocks) {
                    Tile tile(b.dims);
                    std::copy_n(data.data() + b.offset, b.size, tile.ptr());
                    emit(k, std::move(tile));
                }
            }, fac_add, accumulate_into_result, out_host, verdict);
            if (!accumulate_into_result && fac_add == 1.0) {
                commit_device_result();
            }
        } else {
            commit_device_result();
        }
    }
#endif

    Dims left_, right_;
    std::size_t limit_, panel_terms_ = 32;
    bool gpu_requested_ = false, default_panel_ = false;
    Cell period_{};
    periodic_detail::OutputSectors sectors_;
    periodic_detail::ChiXStars gw_stars_;
    // Only the four-attachment CPU GW facade installs this plan.
    // Save ownership, never tensor addresses or data. Rebind the current
    // inputs and shape functions on each use. Devices cache their own plan.
    struct GwHostPlan {
        periodic_detail::PeriodicPlanKey inputs;
        Directory out;
        std::vector<Directory> intermediates;
    };
    periodic_detail::PeriodicPlanStats plan_stats_;
    std::unique_ptr<GwHostPlan> gw_host_plan_;
    bool retain_screened_ = false;
    bool cache_gw_host_ = false, gw_model_pair_ = false;
    std::optional<periodic_detail::GwCostWeights> gw_weights_;
    std::optional<periodic_detail::GwCost> gw_cost_;
    std::size_t restored_x_ = 0;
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
        std::shared_ptr<const Directory> out_owner;
        std::function<RI::Shape_Vector(const Key&)> out_shape;
    };
    struct DeviceResult {
        bool valid = false;
        const Basis* out_row = nullptr;
        const Basis* out_col = nullptr;
        std::shared_ptr<const Directory> out_owner;
        std::unique_ptr<periodic_detail::Loop3Arena<T>> arena;
        void clear() noexcept {
            valid = false;
            out_row = nullptr;
            out_col = nullptr;
            out_owner.reset();
            arena.reset();
        }
    };
    // Declared before fields_/halo_cache_/device_result_ so GPU arenas are freed
    // while the DDLA queue context in device_ is still alive.
    std::unique_ptr<periodic_detail::PeriodicLoop3Device<T>> device_;
    std::unique_ptr<periodic_detail::PeriodicLoop3Transport<T>> transport_;
    std::unique_ptr<periodic_detail::ResidentGW<T>> compact_gw_;
    bool classify_gw_c_ = false;
    periodic_detail::GwLayout gw_layout_ = periodic_detail::GwLayout::Auto;
    std::map<const periodic_detail::Loop3Arena<T>*, CachedHalo> halo_cache_;
    DeviceResult device_result_;
    GpuPlan gpu_plan_;
    std::uint64_t gpu_plan_gen_ = 0;
#endif
    std::map<RoleKey, std::shared_ptr<Input>, RoleKeyLess> fields_;
};

} // namespace gdla::contractions
