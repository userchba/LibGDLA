// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include <gdla/contractions/detail/AtomPair_Device.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gdla::contractions::detail::Pair2D {
// Each strip has a unique root in its process row or column. Exchange the
// exact sparse offsets for several upcoming strips in one collective.
class PanelOffsetWindow {
    std::vector<unsigned long long> offsets_;
    size_t next_ = 0, begin_ = 0, end_ = 0;

  public:
    template<class RootOffsets>
    void receive(const Grid &grid, bool row, int atom, std::vector<unsigned long long> &offsets,
                 RootOffsets root_offsets) {
        const auto &atoms = grid.atoms();
        const size_t width = offsets.size();
        if (next_ >= atoms.size() || atoms[next_] != atom)
            throw std::logic_error("nonsequential device panel sweep");
        const int coord = row ? grid.mycol() : grid.myrow();
        if (next_ == end_) {
            const size_t capacity = std::max<size_t>(1, (512 * 1024) / width);
            const size_t mpi_limit = static_cast<size_t>(std::numeric_limits<int>::max()) / width;
            if (!mpi_limit) throw std::length_error("panel offset count exceeds MPI limit");
            begin_ = next_;
            end_ = begin_ + std::min({atoms.size() - begin_, size_t(64), capacity, mpi_limit});
            offsets_.assign((end_ - begin_) * width, 0);
            for (size_t k = begin_; k < end_; ++k)
                if (grid.panel_root(atoms[k], row) == coord)
                    root_offsets(k, offsets_.data() + (k - begin_) * width);
            if (MPI_Allreduce(MPI_IN_PLACE, offsets_.data(), static_cast<int>(offsets_.size()),
                              MPI_UNSIGNED_LONG_LONG, MPI_MAX, grid.panel_group(row)) != MPI_SUCCESS)
                throw std::runtime_error("MPI failed while sharing device panel offsets");
        }
        if (grid.panel_root(atom, row) != coord)
            std::copy_n(offsets_.begin() + (next_ - begin_) * width, width, offsets.begin());
        ++next_;
    }
};
} // namespace gdla::contractions::detail::Pair2D
