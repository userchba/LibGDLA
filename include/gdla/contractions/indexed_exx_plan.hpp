// Stream real periodic exchange with explicit support on each C and V axis.
#pragma once
#include "periodic_exx_plan.hpp"

namespace gdla::contractions {

class IndexedEXXPlan {
public:
    using Basis = PeriodicEXXPlan::Basis;
    using Cell = PeriodicEXXPlan::Cell;
    using Native = PeriodicEXXPlan::Native;
    using Key = periodic_detail::Key; // {atom, partner, R1, R2, R3}
    struct Block {
        // Sorted, unique zero-based global indices within each atom.
        // C: [aux_i, ao_i, ao_k]. V: [aux_i, aux_j].
        std::vector<std::vector<int>> axes;
        RI::Tensor<double> values;
    };
    using Blocks = std::map<Key, Block>;

    struct Options {
        std::size_t cv_bytes; // one streamed tile in two orientations
        double symmetry_tolerance = 0; // absolute tolerance on V and on each D
    };
    struct Stats {
        std::size_t cv_bytes = 0, tiles_built = 0;
        std::size_t candidates = 0, products = 0;
        double update_flops = 0;
        double max_omitted_bound = 0; // largest discarded sum at a real-space output
    };

    // Borrow a configured one-rank grid. Snapshot C and V. Supply one
    // block per folded key and both orientations of each symmetric V.
    IndexedEXXPlan(Grid grid, Basis ao, Basis aux, Cell period,
                   const Blocks& c, const Blocks& v, Options options);
    ~IndexedEXXPlan();
    IndexedEXXPlan(const IndexedEXXPlan&) = delete;
    IndexedEXXPlan& operator=(const IndexedEXXPlan&) = delete;

    // Symmetric D, positive unscaled K. A nonzero budget limits the sum
    // of omitted bounds per output element for this apply in exact arithmetic.
    // Split the budget across partial plans before summing their results.
    Native apply(const Native& density, double omission_budget = 0);
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gdla::contractions
