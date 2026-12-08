// With two individually symmetric real G fields, each direct term is
// symmetric, while transposing a crossed term exchanges the two signs.
// Only the result after accumulating both signs may be mirrored.
double chi0_coefficient_norm(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c) {
    std::map<int, size_t> offset;
    size_t naux = 0, nao = 0, max_ao = 0;
    for (int atom : grid.atoms()) {
        offset.emplace(atom, naux);
        naux += aux.at(atom);
        nao += ao.at(atom);
        max_ao = std::max(max_ao, ao.at(atom));
    }
    std::vector<double> sums(naux, 0.);
    for (const auto &[key, tile] : c) {
        const double *values = tile.ptr();
        double *rows = sums.data() + offset.at(key.first);
        const size_t words = tile.shape[1] * tile.shape[2];
        for (size_t mu = 0; mu < tile.shape[0]; ++mu) {
            double subtotal = 0.;
            for (size_t j = 0; j < words; ++j) subtotal += std::abs(*values++);
            rows[mu] += std::isfinite(subtotal) ? subtotal : std::numeric_limits<double>::infinity();
        }
    }
    for (size_t first = 0; first < sums.size();) {
        const int count = static_cast<int>(std::min(sums.size() - first, size_t(INT_MAX)));
        if (MPI_Allreduce(MPI_IN_PLACE, sums.data() + first, count, MPI_DOUBLE, MPI_SUM, grid.comm()) != MPI_SUCCESS)
            throw std::runtime_error("MPI failed to compute the Gamma coefficient norm");
        first += count;
    }
    // Allow for roundoff in the local positive sums and the MPI reduction.
    const double additions = static_cast<double>(max_ao) * nao + grid.size() + 8.;
    return sums.empty() ? 0. : *std::max_element(sums.begin(), sums.end()) *
                               (1. + 4.*additions*std::numeric_limits<double>::epsilon());
}

bool chi0_symmetric_g(const Grid &grid, const Sizes &ao, const Map &plus, const Map &minus,
                      double coefficient_norm, long double *mirror_bound = nullptr) {
    // The seventh statistic flags an unmatched off-diagonal sparse key.
    std::array<double, 7> stats{};
    const std::array<const Map *, 2> greens{&plus, &minus};
    for (size_t sign = 0; sign < greens.size(); ++sign) {
        const auto &g = *greens[sign];
        Map lower;
        for (const auto &[key, tile] : g)
            if (key.first > key.second) lower.emplace(std::make_pair(key.second, key.first), tile);
        const auto partner = grid.to_owners(lower);
        size_t matched = 0;
        for (const auto &[key, tile] : g) {
            if (key.first > key.second) continue;
            const Tile *other = &tile;
            if (key.first != key.second) {
                auto it = partner.find(key);
                if (it == partner.end()) {
                    stats[6] = 1.;
                    continue;
                }
                ++matched;
                other = &it->second;
            }
            double difference = 0., scale = 0.;
            const size_t rows = tile.shape[0], cols = tile.shape[1];
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < cols; ++j) {
                    const double a = tile.ptr()[i*cols+j], b = other->ptr()[j*rows+i];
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
        if (matched != partner.size()) stats[6] = 1.;
    }
    if (MPI_Allreduce(MPI_IN_PLACE, stats.data(), stats.size(), MPI_DOUBLE, MPI_MAX, grid.comm()) != MPI_SUCCESS)
        throw std::runtime_error("MPI failed to verify Gamma chi0 Green symmetry");
    const bool symmetric_keys = stats[6] == 0.;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    size_t nao = 0;
    for (int atom : grid.atoms()) nao += ao.at(atom);
    const double block_tolerance = 8.*nao*eps;
    // Each of the four terms has two G factors. Transposing changes each
    // product by at most d_plus*M_minus + M_plus*d_minus. Each auxiliary
    // coefficient row has one-norm <= L, so L^2 bounds the sum of its weights.
    const long double l = coefficient_norm;
    const long double bound = 4.L*l*l * (static_cast<long double>(stats[0])*stats[4] +
                                          static_cast<long double>(stats[3])*stats[1]) * (1.L+16.L*eps);
    if (mirror_bound) *mirror_bound = bound;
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
