// Real Gamma atom-pair GPU polarizability for uniform basis sizes.
constexpr int dense_chi0_max_atoms = 256;
using Chi0Adjacency = std::vector<std::bitset<dense_chi0_max_atoms>>;

enum class Chi0DirectMode { Dense = 1, AtomPairMPI = 2, AtomPairDevice = 3 };
struct DenseChi0Plan {
    BasisPair basis;
    Chi0DirectMode direct;
    bool triangle, cache, reuse_y, pack_output;
    int group_width;
};

std::optional<DenseChi0Plan> dense_chi0_plan(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                            bool &triangle) {
    std::array<int, 6> options{0, 0, 0, 1, 0, 0};
    auto &mode = options[0];
    if (grid.rank() == 0) {
        if (const char *value = std::getenv("GDLA_DENSE_CHI0")) {
            if (std::string_view(value) == "1") mode = 1;
            if (std::string_view(value) == "2") mode = 2;
            if (std::string_view(value) == "3") mode = 3;
        }
        options[1] = experiment_flag("GDLA_CHI0_TRIANGLE");
        if (mode == static_cast<int>(Chi0DirectMode::AtomPairDevice)) {
            options[2] = experiment_flag("GDLA_CHI0_CACHE");
            options[4] = experiment_flag("GDLA_CHI0_REUSE_Y");
            options[5] = experiment_flag("GDLA_CHI0_PACK_OUTPUT");
            if (const char *value = std::getenv("GDLA_CHI0_J_GROUP")) {
                for (int width : {2, 4, 8})
                    if (std::to_string(width) == value) options[3] = width;
            }
        }
    }
    if (MPI_Bcast(options.data(), options.size(), MPI_INT, 0, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to select the dense chi0 path");
    triangle = options[1] != 0;
    const auto &atoms = grid.atoms();
    if (!mode || atoms.size() > dense_chi0_max_atoms ||
        atoms.size() < static_cast<size_t>(std::max(grid.nrows(), grid.ncols())))
        return {};
    const auto p = ao.at(atoms.front()), u = aux.at(atoms.front());
    if (p == 0 || u == 0 || p > dense22::ao || u > dense22::aux)
        return {};
    for (int atom : atoms)
        if (ao.at(atom) != p || aux.at(atom) != u)
            return {};
    return DenseChi0Plan{{static_cast<int>(p), static_cast<int>(u)}, static_cast<Chi0DirectMode>(mode),
                         mode == static_cast<int>(Chi0DirectMode::AtomPairDevice) && triangle, options[2] != 0, options[4] != 0, options[5] != 0, options[3]};
}

// Preserve the symbolic output keys of the sparse contraction independently
// of the numerical zeros in a dense product.
Chi0Adjacency chi0_adjacency(const Grid &grid, const Map &source) {
    const auto &atoms = grid.atoms();
    const auto n = atoms.size();
    std::map<int, size_t> ordinal;
    for (size_t i = 0; i < n; ++i)
        ordinal.emplace(atoms[i], i);
    std::vector<unsigned char> present(n * n, 0);
    for (const auto &[key, tile] : source)
        present[ordinal.at(key.first) * n + ordinal.at(key.second)] = 1;
    if (MPI_Allreduce(MPI_IN_PLACE, present.data(), static_cast<int>(present.size()),
                      MPI_UNSIGNED_CHAR, MPI_MAX, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to exchange chi0 block presence");
    Chi0Adjacency rows(n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            rows[i].set(j, present[i * n + j] != 0);
    return rows;
}

#include "chi0_triangle.inc"

Chi0Adjacency mark_chi0_blocks(const Grid &grid, const Chi0Adjacency &c, const Chi0Adjacency &gp,
                      const Chi0Adjacency &gn, Field &x, Field *y, Field *direct_sum) {
    Chi0Adjacency x_rows(c.size());
    for (size_t a = grid.myrow(); a < c.size(); a += grid.nrows())
        for (size_t j = 0; j < c.size(); ++j)
            if (c[a].test(j))
                x_rows[a] |= gn[j];
    cells(grid, [&](size_t id, size_t row, size_t col, int, int) {
        const auto a = grid.myrow() + row * grid.nrows();
        const auto b = grid.mycol() + col * grid.ncols();
        if (x_rows[a].test(b))
            x.output(id);
        if (y && (gp[a] & c[b]).any())
            y->output(id);
        if (direct_sum && gp[a].test(b) && (x_rows[a] & c[b]).any())
            direct_sum->output(id);
    });
    return x_rows;
}

// [J,center,aux,centerAO,J-AO] -> [center,aux,J,J-AO,centerAO].
// The tile is the same shape for C and X, with the native center on the
// column side for reversed C and the row side for X.
__global__ void pack_chi0_direct(const double *strip, double *packed,
                                 int centers, int count, int p, int u) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= centers * count * u * p * p)
        return;
    const int s = i % p, q = i / p % p, j = i / (p * p) % count;
    const int v = i / (count * p * p) % u, center = i / (count * u * p * p);
    packed[i] = strip[(((j * centers + center) * u + v) * p + s) * p + q];
}

__global__ void add_chi0_direct(const double *result, double *sum, int cols, int u) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols * u * u)
        return;
    const int b = i / (u * u), mu = i / u % u, nu = i % u;
    sum[i] += result[(mu * cols + b) * u + nu];
}

void chi0_dense_direct(const Grid &grid, int p, int u, const double *c, const double *g,
                       const double *x, double *sum, int width, Engine &engine) {
    const int rows = static_cast<int>(grid.row_atoms().size());
    const int cols = static_cast<int>(grid.col_atoms().size());
    const int atoms = static_cast<int>(grid.atoms().size());
    const int tile = u * p * p, columns = cols * u, output_words = columns * u;
    const double one = 1.0, zero = 0.0;
    MpiDenseStrip x_strip(engine.mpi_dense_payload), c_strip(engine.mpi_dense_payload);
    Buffer<double> packed_x, packed_c, weighted_c, result;
    packed_x.reserve(size_t(width) * rows * tile);
    packed_c.reserve(size_t(width) * cols * tile);
    weighted_c.reserve(size_t(width) * cols * tile);
    result.reserve(output_words);
    for (int begin = 0; begin < atoms; begin += width) {
        const int count = std::min(width, atoms - begin);
        const int k = count * p * p, weight_columns = count * p * u;
        const int x_size = count * rows * tile, c_size = count * cols * tile;
        const auto *xp = x_strip.get(grid, x, tile, true, begin, count);
        pack_chi0_direct<<<(x_size + 255) / 256, 256>>>(xp, packed_x.ptr(), rows, count, p, u);
        check(GPU_RUNTIME(GetLastError)());
        const auto *cp = c_strip.get(grid, c, tile, false, begin, count);
        pack_chi0_direct<<<(c_size + 255) / 256, 256>>>(cp, packed_c.ptr(), cols, count, p, u);
        check(GPU_RUNTIME(GetLastError)());
        for (int a = 0; a < rows; ++a) {
            // For each B, multiply G_AB[p,s] into C_B[nu,J,j,s].
            blas(GPU_BLAS(DgemmStridedBatched)(
                engine.handle, gpu::transpose, gpu::no_transpose, p, weight_columns, p, &one,
                g + size_t(a) * cols * p * p, p, p * p,
                packed_c.ptr(), p, count * tile, &zero, weighted_c.ptr(), p, count * tile, cols));
            // One GEMM returns all local B blocks for the fixed A.
            blas(GPU_BLAS(Dgemm)(
                engine.handle, gpu::transpose, gpu::no_transpose, columns, u, k, &one,
                weighted_c.ptr(), k, packed_x.ptr() + size_t(a) * count * tile, k,
                &zero, result.ptr(), columns));
            add_chi0_direct<<<(output_words + 255) / 256, 256>>>(
                result.ptr(), sum + size_t(a) * output_words, cols, u);
            check(GPU_RUNTIME(GetLastError)());
        }
    }
}

#include "chi0_coefficients.inc"
#include "chi0_grouped_direct.inc"

Map chi0_dense(const Grid &grid, const Sizes &ao, const Sizes &aux, DenseChi0Plan plan,
               const Map &c, const Map &plus, const Map &minus) {
    const int p = plan.basis.orbitals, u = plan.basis.auxiliaries;
    const int tile = u * p * p, width = mpi_dense_width(grid);
    const bool atom_pair_direct = plan.direct != Chi0DirectMode::Dense;
    const bool allow_device_broadcast = plan.direct == Chi0DirectMode::AtomPairDevice;
#ifdef GDLA_ENABLE_NCCL
    int nccl = grid.rank() == 0 && experiment_flag("GDLA_CHI0_NCCL");
    rccl_panels::check_mpi(MPI_Bcast(&nccl, 1, MPI_INT, 0, grid.comm()));
    rccl_panels::Communicators collectives(grid, nccl && allow_device_broadcast);
#elif defined(GDLA_ENABLE_RCCL)
    rccl_panels::Communicators collectives(grid);
#endif
    Engine engine;
    int device = -1;
    if (plan.cache) check(GPU_RUNTIME(GetDevice)(&device));
    auto *cached = plan.cache ? find_chi0_coefficients(grid, c, p, u, device, plan.group_width) : nullptr;
    std::unique_ptr<Chi0Coefficients> fresh;
    if (!cached) {
        fresh = std::make_unique<Chi0Coefficients>();
        if (plan.cache) {
            fresh->device = device;
            fresh->group_width = plan.group_width;
            fresh->ao = p;
            fresh->aux = u;
            for (const auto &[key, tile] : c)
                fresh->reference.emplace(key, tile.copy());
        }
        upload_fixed_owned(grid, c, tile, fresh->forward);
        fresh->reversed_c = reversed_coefficients(grid, plan.cache ? fresh->reference : c);
        upload_fixed_owned(grid, fresh->reversed_c, tile, fresh->reverse);
        if (!atom_pair_direct || plan.group_width > 1) fresh->reversed_c.clear();
        fresh->adjacency = chi0_adjacency(grid, c);
    }
    auto &coeff = cached ? *cached : *fresh;
    Buffer<double> g[2];
    upload_fixed_owned(grid, plus, p * p, g[0]);
    upload_fixed_owned(grid, minus, p * p, g[1]);
    const std::array<Chi0Adjacency, 2> g_pattern{
        chi0_adjacency(grid, plus), chi0_adjacency(grid, minus)};
    if (plan.triangle && !coeff.triangle_norm)
        coeff.triangle_norm = chi0_coefficient_norm(grid, ao, aux, c);
    long double mirror_bound = 0.;
    const bool upper_only = plan.triangle &&
        chi0_symmetric_g(grid, ao, plus, minus, *coeff.triangle_norm, &mirror_bound);
    // The crossed-term substitution contributes at most another quarter of
    // the existing reflection bound. Budget both perturbations together.
    const bool reuse_y = plan.reuse_y && grid.size() == 1 && upper_only && 1.25L*mirror_bound <= 1.e-10L;
    // In atom-ID order, each upper column needs a prefix of the local rows.
    const bool upper_y = upper_only && std::is_sorted(grid.atoms().begin(), grid.atoms().end());
    const Shape_Vector chi_shape{size_t(u), size_t(u)};
    const Shape_Vector half_shape{size_t(u), size_t(p), size_t(p)};
    Field sum(grid, [&](int, int) { return chi_shape; });
    Field x(grid, [&](int, int) { return half_shape; });
    Field y(grid, [&](int, int) { return half_shape; });
    const auto build_x = [&](int sign, Field &target, Field *crossed_y) {
        target.clear_live();
        auto rows = mark_chi0_blocks(grid, coeff.adjacency, g_pattern[sign], g_pattern[1 - sign],
                                     target, crossed_y, atom_pair_direct ? nullptr : &sum);
        mpi_dense_product(grid, coeff.forward.ptr(), g[1 - sign].ptr(), Product::X, target.data(), width, engine, p, u);
        return rows;
    };
    Chi0Adjacency second_rows;
    if (reuse_y) second_rows = build_x(1, y, nullptr);
    for (int sign = 0; sign < 2; ++sign) {
        if (!reuse_y) y.clear_live();
        auto &left = reuse_y && sign ? y : x;
        const auto x_rows = reuse_y && sign ? std::move(second_rows) : build_x(sign, left, reuse_y ? nullptr : &y);
        if (!reuse_y)
            mpi_dense_product(grid, g[sign].ptr(), coeff.reverse.ptr(), Product::Y, y.data(), width, engine, p, u, upper_y);
        chi0_cross(grid, ao, aux, left, reuse_y && sign ? x : y, sum, engine, upper_only, reuse_y);
        if (plan.group_width > 1) {
            chi0_grouped_direct(grid, p, u, plan.group_width, x_rows, coeff.adjacency, g_pattern[sign],
                                left.data(), coeff.reverse.ptr(), g[sign].ptr(), sum, engine, upper_only,
                                plan.cache ? &coeff.grouped_panels : nullptr);
        } else if (atom_pair_direct) {
            chi0_direct(grid, ao, aux, left, coeff.reversed_c, sign == 0 ? plus : minus, sum, engine,
                        allow_device_broadcast, upper_only, plan.cache ? &coeff.direct_panels : nullptr);
        } else {
            chi0_dense_direct(grid, p, u, coeff.reverse.ptr(), g[sign].ptr(), left.data(), sum.data(), width, engine);
        }
    }
    if (grid.rank() == 0 && experiment_flag("GDLA_DENSE_CHI0_AUDIT")) {
        if (plan.reuse_y) std::fprintf(stderr, "GDLA_CHI0_REUSE_Y active=%d\n", int(reuse_y));
        std::fprintf(stderr, "GDLA_CHI0_UPPER_Y active=%d\n", int(upper_y && !reuse_y));
        if (plan.cache)
            std::fprintf(stderr, "GDLA_CHI0_CACHE hit=%d direct_panels=%zu\n", int(cached != nullptr),
                         plan.group_width > 1 ? coeff.grouped_panels.size() : coeff.direct_panels.size());
        if (plan.group_width > 1)
            std::fprintf(stderr, "GDLA_CHI0_J_GROUP width=%d groups=%zu\n", plan.group_width,
                         (grid.atoms().size() + plan.group_width - 1) / plan.group_width);
        std::fprintf(stderr, "GDLA_DENSE_CHI0 atoms=%zu ao=%d aux=%d grid=%dx%d panel=%d mode=%d\n",
                     grid.atoms().size(), p, u, grid.nrows(), grid.ncols(), width, static_cast<int>(plan.direct));
        if (atom_pair_direct) {
            const char *transport = "mpi";
#ifdef GDLA_ENABLE_NCCL
            if (allow_device_broadcast && rccl_panels::Communicators::active()) transport = "nccl";
#elif defined(GDLA_ENABLE_RCCL)
            if (allow_device_broadcast && rccl_panels::Communicators::active()) transport = "rccl";
#endif
            std::fprintf(stderr, "GDLA_CHI0_DIRECT_TRANSPORT mode=%d transport=%s\n",
                         static_cast<int>(plan.direct), transport);
        }
    }
    bool pack_output = plan.pack_output && upper_only;
#if !defined(__HIP_PLATFORM_AMD__)
    pack_output = pack_output && grid.size() == 1;
#endif
    if (pack_output && !grid.rank() && experiment_flag("GDLA_DENSE_CHI0_AUDIT"))
        std::fprintf(stderr, "GDLA_CHI0_PACK_OUTPUT active=1\n");
    auto blocks = pack_output ? sum.download_upper() : sum.download();
    auto result = detail::release(grid, blocks);
    if (upper_only) complete_chi0_triangle(grid, result);
    if (plan.cache && fresh) {
        // The complete J sweep stored offsets even for an empty coefficient
        // panel. Subsequent calls consume only the resident permuted panels.
        fresh->reversed_c.clear();
        if (MPI_Comm_set_attr(grid.comm(), chi0_cache_key(), fresh.get()) != MPI_SUCCESS)
            throw std::runtime_error("Failed to retain the chi0 coefficients");
        fresh.release();
    }
    return result;
}
