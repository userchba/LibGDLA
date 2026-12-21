// Real Gamma derivatives. The two exterior AO indices can belong to
// different atoms. Retain their force contributions separately until
// the final contraction with the second (possibly nonsymmetric) density.

namespace {
Map opposite(const Map &m) {
    Map negative;
    for (const auto &[ij, tile] : m) {
        Tile v(tile.shape);
        for (size_t k = 0; k < tile.shape.get_shape_all(); ++k)
            v.ptr()[k] = -tile.ptr()[k];
        negative.emplace(ij, std::move(v));
    }
    return negative;
}
void contract_endpoint(const Grid &grid, Field &matrix, const Map &external, int first, int second,
                       std::map<int, double> &forces) {
    auto tiles = matrix.download();
    cells(grid, [&](size_t k, size_t, size_t, int i, int j) {
        const auto *other = tensor(external, i, j);
        if (!other || tiles[k].empty()) return;
        double v = 0;
        for (size_t m = 0; m < tiles[k].shape.get_shape_all(); ++m)
            v += tiles[k].ptr()[m] * other->ptr()[m];
        if (first) forces[i] += first * v;
        if (second) forces[j] += second * v;
    });
}
} // namespace
void exchange_derivative_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                                const Map &dc, const Map &dw, const Map &g, const Map &external,
                                std::map<int, double> &forces) {
    detail::check_basis(grid, ao, aux);
    for (const Map *m : {&c, &dc})
        detail::check_field(grid, *m, ao, aux, 'C');
    for (const Map *m : {&w, &dw})
        detail::check_field(grid, *m, ao, aux, 'W');
    for (const Map *m : {&g, &external})
        detail::check_field(grid, *m, ao, aux, 'G');
    DevicePanelScope collectives(grid);
    run_sweep(grid, "Gamma exchange derivative", [&] {
        Engine engine;
        const auto rc = reversed_coefficients(grid, c);
        const auto rd = reversed_coefficients(grid, dc);
        const auto neg_rd = opposite(rd);
        const CoefficientPanels reverse{rc, nullptr, true, nullptr};
        const CoefficientPanels reverse_minus{neg_rd, nullptr, true, nullptr};
        const auto shape = [&](int a, int b) { return Shape_Vector{ao.at(a), ao.at(b)}; };
        const auto hshape = [&](int a, int b) { return Shape_Vector{ao.at(a), aux.at(b), ao.at(b)}; };
        const auto xshape = [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; };
        const auto yshape = [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; };
        Panel weight, deriv;
        weight.set(local_weights(grid, w));
        deriv.set(local_weights(grid, dw));
        Field left(grid, shape), right(grid, shape);
        // Left dC. X carries a2b*, H11 and CT carry a1b*.
        {
            Field h(grid, hshape);
            {
                Field x(grid, xshape);
                multiply(grid, ao, aux, dc, g, Product::X, x, engine);
                both_centers(grid, ao, aux, rc, weight, x, left, engine);
                weighted_right(grid, ao, aux, weight, x, h, engine);
            }
            add_h11(grid, ao, aux, reverse_minus, w, g, weight, h, engine);
            multiply(grid, ao, aux, h, c, Product::HC, left, engine);
        }
        // X(C) feeds both right dC and dV. The dV22 term acts with
        // opposite signs on the two exterior indices.
        {
            Field x(grid, xshape);
            multiply(grid, ao, aux, c, g, Product::X, x, engine);
            both_centers(grid, ao, aux, rd, weight, x, right, engine);
            {
                Field both(grid, shape);
                both_centers(grid, ao, aux, rc, deriv, x, both, engine);
                contract_endpoint(grid, both, external, 1, -1, forces);
            }
            {
                Field h(grid, hshape);
                weighted_right(grid, ao, aux, deriv, x, h, engine);
                multiply(grid, ao, aux, h, c, Product::HC, left, engine);
            }
            Field h(grid, hshape);
            weighted_right(grid, ao, aux, weight, x, h, engine);
            add_h11(grid, ao, aux, reverse, w, g, weight, h, engine);
            const auto neg_dc = opposite(dc);
            multiply(grid, ao, aux, h, neg_dc, Product::HC, right, engine);
        }
        {
            Field y(grid, yshape);
            multiply(grid, ao, aux, g, rc, Product::Y, y, engine);
            {
                Field t(grid, xshape);
                weighted_y(grid, ao, aux, weight, y, t, engine);
                multiply(grid, ao, aux, neg_rd, t, Product::CT, left, engine);
            }
            Field t(grid, xshape);
            weighted_y(grid, ao, aux, deriv, y, t, engine);
            Field rhs_v(grid, shape);
            multiply(grid, ao, aux, rc, t, Product::CT, rhs_v, engine);
            contract_endpoint(grid, rhs_v, external, 0, -1, forces);
        }
        {
            Field t(grid, xshape);
            {
                Field y(grid, yshape);
                multiply(grid, ao, aux, g, rd, Product::Y, y, engine);
                weighted_y(grid, ao, aux, weight, y, t, engine);
            }
            multiply(grid, ao, aux, rc, t, Product::CT, right, engine);
        }
        contract_endpoint(grid, left, external, 1, 0, forces);
        contract_endpoint(grid, right, external, 0, 1, forces);
    });
}

// Group the three components by common intermediate. Only the small AO
// endpoint matrices survive the three phases. Never assume G or E symmetric.
void exchange_gradient_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                              const std::array<const Map *, 3> &dc, const std::array<const Map *, 3> &dw,
                              const Map &g, const Map &external, std::array<std::map<int, double>, 3> &forces) {
    detail::check_basis(grid, ao, aux);
    detail::check_field(grid, c, ao, aux, 'C');
    detail::check_field(grid, w, ao, aux, 'W');
    detail::check_field(grid, g, ao, aux, 'G');
    detail::check_field(grid, external, ao, aux, 'G');
    for (int k = 0; k < 3; ++k) {
        detail::check_field(grid, *dc.at(k), ao, aux, 'C');
        detail::check_field(grid, *dw.at(k), ao, aux, 'W');
    }
    // The fused path needs three live auxiliary fields instead of two.
    // Use the low-memory single-component sweep collectively if space is tight.
    size_t free_bytes = 0, total = 0;
    check(GPU_RUNTIME(MemGetInfo)(&free_bytes, &total));
    long double working = 0;
    for (int a : grid.row_atoms()) for (int b : grid.col_atoms()) {
        const long double pq = static_cast<long double>(ao.at(a)) * ao.at(b);
        const long double u = aux.at(a), v = aux.at(b);
        working += sizeof(double) * (pq * (7 + 3 * std::max(u, v)) + 2 * u * v);
    }
    int fit = 2 * working + (size_t(1) << 30) < free_bytes;
    MPI_Allreduce(MPI_IN_PLACE, &fit, 1, MPI_INT, MPI_MIN, grid.comm());
    if (experiment_flag("GDLA_DENSE22_AUDIT") && !grid.rank())
        std::fprintf(stderr, "GDLA_GAMMA_GRADIENT fused=%d\n", fit);
    if (!fit) {
        for (int k = 0; k < 3; ++k)
            exchange_derivative_device(grid, ao, aux, c, w, *dc[k], *dw[k], g, external, forces[k]);
        return;
    }
    DevicePanelScope collectives(grid);
    run_sweep(grid, "Gamma exchange gradient", [&] {
        Engine engine;
        const auto rc = reversed_coefficients(grid, c);
        const CoefficientPanels reverse{rc, nullptr, true, nullptr};
        const auto shape = [&](int a, int b) { return Shape_Vector{ao.at(a), ao.at(b)}; };
        const auto hshape = [&](int a, int b) { return Shape_Vector{ao.at(a), aux.at(b), ao.at(b)}; };
        const auto xshape = [&](int a, int b) { return Shape_Vector{aux.at(a), ao.at(a), ao.at(b)}; };
        const auto yshape = [&](int a, int b) { return Shape_Vector{aux.at(b), ao.at(b), ao.at(a)}; };
        Panel weight, deriv;
        weight.set(local_weights(grid, w));
        std::array<Map, 3> rd;
        std::array<std::optional<Field>, 3> left, right;
        {
            Field x(grid, xshape);
            multiply(grid, ao, aux, c, g, Product::X, x, engine);
            for (int k = 0; k < 3; ++k) {
                rd[k] = reversed_coefficients(grid, *dc[k]);
                deriv.set(local_weights(grid, *dw[k]));
                left[k].emplace(grid, shape);
                right[k].emplace(grid, shape);
                both_centers(grid, ao, aux, rd[k], weight, x, *right[k], engine);
                Field both(grid, shape);
                both_centers(grid, ao, aux, rc, deriv, x, both, engine);
                contract_endpoint(grid, both, external, 1, -1, forces[k]);

                // H(dC,W) and H(C,dW) share the final HC product.
                Field h(grid, hshape);
                {
                    Field dx(grid, xshape);
                    multiply(grid, ao, aux, *dc[k], g, Product::X, dx, engine);
                    both_centers(grid, ao, aux, rc, weight, dx, *left[k], engine);
                    weighted_right(grid, ao, aux, weight, dx, h, engine);
                }
                weighted_right(grid, ao, aux, deriv, x, h, engine, 1);
                const auto negative = opposite(rd[k]);
                const CoefficientPanels minus{negative, nullptr, true, nullptr};
                add_h11(grid, ao, aux, minus, w, g, weight, h, engine);
                multiply(grid, ao, aux, h, c, Product::HC, *left[k], engine);
            }
            Field h(grid, hshape);
            weighted_right(grid, ao, aux, weight, x, h, engine);
            add_h11(grid, ao, aux, reverse, w, g, weight, h, engine);
            for (int k = 0; k < 3; ++k)
                multiply(grid, ao, aux, h, opposite(*dc[k]), Product::HC, *right[k], engine);
        }
        {
            Field y(grid, yshape);
            multiply(grid, ao, aux, g, rc, Product::Y, y, engine);
            {
                Field t(grid, xshape);
                weighted_y(grid, ao, aux, weight, y, t, engine);
                for (int k = 0; k < 3; ++k) {
                    multiply(grid, ao, aux, opposite(rd[k]), t, Product::CT, *left[k], engine);
                    contract_endpoint(grid, *left[k], external, 1, 0, forces[k]);
                    left[k].reset();
                }
            }
            for (int k = 0; k < 3; ++k) {
                Field t(grid, xshape);
                {
                    Field dy(grid, yshape);
                    multiply(grid, ao, aux, g, rd[k], Product::Y, dy, engine);
                    weighted_y(grid, ao, aux, weight, dy, t, engine);
                }
                // The right endpoint carries -dW. Fold it into T before CT.
                deriv.set(local_weights(grid, *dw[k]));
                weighted_y(grid, ao, aux, deriv, y, t, engine, -1);
                multiply(grid, ao, aux, rc, t, Product::CT, *right[k], engine);
                contract_endpoint(grid, *right[k], external, 0, 1, forces[k]);
            }
        }
    });
}
