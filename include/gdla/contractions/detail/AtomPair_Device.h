// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include "Pair2D_Contraction.h"
#include "chi0_dispatch.hpp"
#include <ddla/ddla.h>
#include <array>
#include <map>
#include <memory>

namespace gdla::contractions::detail::Pair2D {
void initialize_device_panels(const Grid &grid);
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative);
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative, Chi0Dispatch &dispatch);
void release_chi0_coefficients(const Grid &grid);
void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma);
struct GammaCoefficients;
using GammaCache = std::shared_ptr<GammaCoefficients>;
// The caller owns one cache for a fixed grid and C snapshot. Reset on
// replacement of either. W and the density are reread on every call.
void contract_cached_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c,
                            const Map &w, const Map &g, Map &sigma, GammaCache &cache);
// Add this rank's contribution for a single Cartesian component at Gamma.
// dc and dw differentiate the first center. Distribute every input on grid
// owners, then sum the returned endpoint contributions over the grid.
// Both input densities may be non-symmetric and may have different sparsity.
void exchange_derivative_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                const Map &c, const Map &w, const Map &dc, const Map &dw,
                                const Map &inner, const Map &outer, std::map<int, double> &contributions);
// As above, but share the density-dependent products across x, y and z.
// All six derivative pointers must be valid, including for empty local maps.
void exchange_gradient_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                              const Map &c, const Map &w, const std::array<const Map *, 3> &dc,
                              const std::array<const Map *, 3> &dw, const Map &inner, const Map &outer,
                              std::array<std::map<int, double>, 3> &contributions);
bool try_contract_mixed_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                    const Map &c, const Map &w, const Map &g0, const Map &g1,
                                    std::array<Map,2> &sigma);
struct DenseFixedCoefficients;
using DenseFixedCache = std::shared_ptr<DenseFixedCoefficients>;

// Returns false before touching sigma if the data require the native GPU atom-pair route.
bool try_contract_dense_fixed_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                     const Map &c, const Map &w, const Map &g, Map &sigma,
                                     ddla::DdlaHandle_t queue);
bool try_contract_dense_fixed_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                     const Map &c, const Map &w, const Map &g, Map &sigma,
                                     ddla::DdlaHandle_t queue, DenseFixedCache *cache);
bool try_contract_dense_fixed_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                          const Map &c, const Map &w, const Map &g0, const Map &g1,
                                          std::array<Map,2> &sigma, ddla::DdlaHandle_t queue,
                                          DenseFixedCache *cache);
// Distributed paired real-Gamma path. All ranks must call this entry together.
bool supports_mpi_dense_pair(const Grid &grid, const Sizes &ao, const Sizes &aux);
bool try_contract_mpi_dense_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                        const Map &c, const Map &w, const Map &g0, const Map &g1,
                                        std::array<Map,2> &sigma);
struct MpiDenseCoefficients;
using MpiDenseCache = std::shared_ptr<MpiDenseCoefficients>;
bool try_contract_mpi_dense_cached_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                               const Map &c, const Map &w, const Map &g0, const Map &g1,
                                               std::array<Map,2> &sigma, MpiDenseCache &coefficients);
// Select a common feasible panel width and use it for this contraction.
bool try_contract_mpi_dense_auto_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                             const Map &c, const Map &w, const Map &g0, const Map &g1,
                                             std::array<Map,2> &sigma, MpiDenseCache *coefficients);
struct SuperAtomCoefficients;
using SuperAtomCache = std::shared_ptr<SuperAtomCoefficients>;
Map chi0_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache);
std::vector<Map> chi0_superatom_batch_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                             const std::map<int, std::array<double, 3>> &positions,
                                             const Map &c,
                                             const std::vector<const Map *> &positives,
                                             const std::vector<const Map *> &negatives,
                                             int target_cluster_size, SuperAtomCache &cache);
void contract_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                               const std::map<int, std::array<double, 3>> &positions,
                               const Map &c, const Map &w, const Map &g, Map &sigma,
                               int target_cluster_size, SuperAtomCache &cache);
void contract_superatom_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                    const std::map<int, std::array<double, 3>> &positions,
                                    const Map &c, const Map &w, const Map &g0, const Map &g1,
                                    std::array<Map, 2> &sigma, int target_cluster_size,
                                    SuperAtomCache &cache);
} // namespace gdla::contractions::detail::Pair2D
