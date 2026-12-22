#pragma once
#include "indexed_exx_plan.hpp"

namespace gdla::contractions {

// RowsAndColumns retains the Cartesian closure in each use of F.
// OrbitalPairs additionally removes holes inside those rectangles.
enum class EXXSelection { OrbitalPairs, RowsAndColumns };

// Distribute inverse task pairs across independent one-rank plans with
// identical inputs. The caller must sum the resulting matrices once.
struct EXXPartition {
    int rank = 0, size = 1;
};

// Local product tests on F = CV. Zero disables the respective test.
// These estimates are not an error budget on the sum. Use IndexedEXXPlan
// for its per-output omission guarantee.
struct EXXScreening {
    double block_threshold = 0;
    double orbital_threshold = 0;
    EXXSelection selection = EXXSelection::OrbitalPairs;
};

// Group the four attachments by inverse pairs of E = CD blocks.
// Real FP64, positive unscaled K, same folded inputs as IndexedEXXPlan.
class ScreenedEXXPlan {
public:
    using Basis = IndexedEXXPlan::Basis;
    using Cell = IndexedEXXPlan::Cell;
    using Blocks = IndexedEXXPlan::Blocks;
    using Native = IndexedEXXPlan::Native;
    struct Stats {
        std::size_t blocks = 0, blocks_skipped = 0, tiles_built = 0;
        std::size_t pairs = 0, pairs_tested = 0, pairs_kept = 0;
        std::size_t fe_pairs = 0, hc_pairs = 0;
        std::size_t cv_windows = 0, batched_tiles = 0;
        double cd_flops = 0, cv_flops = 0, mixed_flops = 0;
        double update_flops = 0, projection_flops = 0;
        double flops() const {
            return cd_flops + cv_flops + mixed_flops + update_flops + projection_flops;
        }
    };
    // Borrow a configured single-rank grid and snapshot the input blocks.
    ScreenedEXXPlan(Grid grid, Basis ao, Basis aux, Cell period, const Blocks& c,
                    const Blocks& v, double symmetry_tolerance = 0,
                    EXXPartition partition = {});
    ~ScreenedEXXPlan();
    ScreenedEXXPlan(const ScreenedEXXPlan&) = delete;
    ScreenedEXXPlan& operator=(const ScreenedEXXPlan&) = delete;

    // Recompute masks for each density. An enabled test retains scores > threshold.
    // A block rejected by the first test cannot be restored by the second.
    Native apply(const Native& density, EXXScreening screening = {});
    Stats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace gdla::contractions
