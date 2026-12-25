// Repeated, real raw exchange on a single CPU or accelerator rank.
#pragma once

#include "detail/periodic_distribution.hpp"
#include <gdla/matrix.hpp>
#include <memory>

namespace gdla::contractions {

class PeriodicEXXPlan {
public:
    using Basis = periodic_detail::Basis;
    using Cell = periodic_detail::Cell;
    using Native = periodic_detail::Native<double>;

    struct Options {
        // Both orientations of resident CV blocks plus one shared streaming slot.
        std::size_t cv_bytes;
        bool transpose_symmetry = false;
        double symmetry_tolerance = 0; // absolute, checked on folded V and every D
    };
    struct Stats {
        std::size_t tiles = 0;
        std::size_t retained = 0;
        std::size_t cv_bytes = 0;
        std::size_t products = 0; // GEMM pairs in the last successful apply
        double setup_flops = 0;
        double update_flops = 0; // includes any streamed CV builds
    };

    // Borrow a configured one-rank grid for the lifetime of the plan. Snapshot
    // C and V by value. Rebuild after changing either input, basis or period.
    PeriodicEXXPlan(Grid grid, Basis ao, Basis aux, Cell period, const Native& c,
                    const Native& v, Options options);
    ~PeriodicEXXPlan();
    PeriodicEXXPlan(const PeriodicEXXPlan&) = delete;
    PeriodicEXXPlan& operator=(const PeriodicEXXPlan&) = delete;

    // D may change support. Missing blocks are zero. Returns an independent,
    // host-visible positive K, with no exchange sign or spin factor applied.
    Native apply(const Native& density);
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gdla::contractions
