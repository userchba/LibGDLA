// With two individually symmetric real G fields, each direct term is
// symmetric, while transposing a crossed term exchanges the two signs.
// Only the result after accumulating both signs may be mirrored.
double chi0_coefficient_norm(const Grid &grid, int p, int u, const Map &c) {
    std::map<int, size_t> offset;
    for (size_t i = 0; i < grid.atoms().size(); ++i) offset.emplace(grid.atoms()[i], i*u);
    std::vector<double> sums(grid.atoms().size()*u, 0.);
    const int words = p*p;
    for (const auto &[key, tile] : c) {
        const double *values = tile.ptr();
        double *rows = sums.data() + offset.at(key.first);
        for (int mu = 0; mu < u; ++mu) {
            double subtotal = 0.;
            for (int j = 0; j < words; ++j) subtotal += std::abs(*values++);
            rows[mu] += std::isfinite(subtotal) ? subtotal : std::numeric_limits<double>::infinity();
        }
    }
    if (MPI_Allreduce(MPI_IN_PLACE, sums.data(), static_cast<int>(sums.size()), MPI_DOUBLE, MPI_SUM,
                      grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to compute the Gamma coefficient norm");
    // Upper bound the exact one-norm despite rounding in the local positive
    // sums and MPI reduction. The dense path supports at most 256 atoms.
    const double additions = grid.atoms().size()*size_t(words) + grid.size() + 8;
    return *std::max_element(sums.begin(),sums.end()) *
           (1. + 4.*additions*std::numeric_limits<double>::epsilon());
}

bool chi0_symmetric_g(const Grid &grid, int p, const Map &plus, const Map &minus,
                      const std::array<Chi0Adjacency, 2> &pattern, double coefficient_norm) {
    bool symmetric_keys = true;
    for (const auto &mask : pattern)
        for (size_t i = 0; i < mask.size(); ++i)
            for (size_t j = i + 1; j < mask.size(); ++j)
                if (mask[i][j] != mask[j][i]) symmetric_keys = false;

    // These masks are already replicated by chi0_adjacency. All ranks enter
    // the same exchanges, including a rank with an empty local triangle.
    std::array<double, 6> stats{}; // largest difference, magnitude and block-relative difference per sign
    if (symmetric_keys) {
        const std::array<const Map *, 2> greens{&plus, &minus};
        for (size_t sign = 0; sign < greens.size(); ++sign) {
            const auto &g = *greens[sign];
            Map lower;
            for (const auto &[key, tile] : g)
                if (key.first > key.second) lower.emplace(std::make_pair(key.second, key.first), tile);
            const auto partner = grid.to_owners(lower);
            for (const auto &[key, tile] : g) {
                if (key.first > key.second) continue;
                const auto &other = key.first == key.second ? tile : partner.at(key);
                double difference = 0., scale = 0.;
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < p; ++j) {
                        const double a = tile.ptr()[i*p+j], b = other.ptr()[j*p+i];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            difference = std::numeric_limits<double>::infinity();
                            continue;
                        }
                        difference = std::max(difference, std::abs(a - b));
                        scale = std::max(scale, std::max(std::abs(a), std::abs(b)));
                    }
                // Normalize each pair before the rank-wide maximum. A large
                // diagonal elsewhere cannot hide an asymmetric weak block.
                const double relative = scale > 0. ? difference / scale : difference;
                stats[3*sign] = std::max(stats[3*sign], difference);
                stats[3*sign + 1] = std::max(stats[3*sign + 1], scale);
                stats[3*sign + 2] = std::max(stats[3*sign + 2], relative);
            }
        }
        if (MPI_Allreduce(MPI_IN_PLACE, stats.data(), stats.size(), MPI_DOUBLE, MPI_MAX, grid.comm()) != MPI_SUCCESS)
            throw std::runtime_error("MPI failed to verify Gamma chi0 Green symmetry");
    }
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double block_tolerance = 8.*p*grid.atoms().size()*eps;
    // Each of the four terms has two G factors. Transposing changes each
    // product by at most d_plus*M_minus + M_plus*d_minus. Each auxiliary
    // coefficient row has one-norm <= L, so L^2 bounds the sum of its weights.
    const long double l = coefficient_norm;
    const long double bound = 4.L*l*l * (static_cast<long double>(stats[0])*stats[4] +
                                          static_cast<long double>(stats[3])*stats[1]) * (1.L+16.L*eps);
    const bool symmetric = symmetric_keys && stats[0] <= 64.*eps*stats[1] && stats[3] <= 64.*eps*stats[4] &&
                           stats[2] <= block_tolerance && stats[5] <= block_tolerance &&
                           std::isfinite(bound) && bound <= 1.e-10L;
    if (grid.rank() == 0 && experiment_flag("GDLA_DENSE_CHI0_AUDIT"))
        std::fprintf(stderr, "GDLA_CHI0_TRIANGLE active=%d keys=%d plus_max_delta=%.17g minus_max_delta=%.17g "
                     "plus_scale=%.17g minus_scale=%.17g plus_block_relative=%.17g minus_block_relative=%.17g "
                     "C_one_norm=%.17g chi_max_bound=%.17Lg\n", int(symmetric), int(symmetric_keys),
                     stats[0], stats[3], stats[1], stats[4], stats[2], stats[5], coefficient_norm, bound);
    return symmetric;
}

void complete_chi0_triangle(const Grid &grid, Map &result) {
    Map lower;
    for (const auto &[key, tile] : result) {
        if (key.first == key.second) continue;
        lower.emplace(std::make_pair(key.second, key.first), tile.transpose());
    }
    auto owned = grid.to_owners(lower);
    result.merge(owned);
}
