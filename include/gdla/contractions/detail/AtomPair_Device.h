// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include "Pair2D_Contraction.h"
#include "chi0_dispatch.hpp"
#include <ddla/ddla.h>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace gdla::contractions::detail::Pair2D {
void initialize_device_panels(const Grid &grid);
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative);
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative, Chi0Dispatch &dispatch);
void release_chi0_coefficients(const Grid &grid);
void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma);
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
SuperAtomCache build_superatom_cache(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                     const std::map<int, std::array<double, 3>> &positions,
                                     const Map &c, int target_cluster_size);
bool superatom_cache_matches(const Grid &grid, const Sizes &ao, const Sizes &aux,
                             int target_cluster_size, const SuperAtomCache &cache);
void release_superatom_d2h_scratch(SuperAtomCache &cache);
std::map<int, std::array<int, 2>> superatom_cache_w_axes(const Grid &grid,
                                                         const SuperAtomCache &cache);
bool superatom_cache_c_adjacency(const SuperAtomCache &cache, int natom,
                                 std::vector<std::uint8_t> &adj);
Map chi0_superatom_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                          const std::map<int, std::array<double, 3>> &positions,
                          const Map &c, const Map &positive, const Map &negative,
                          int target_cluster_size, SuperAtomCache &cache);
// The caller routes the upper atom blocks directly from their producer ranks.
Map chi0_superatom_upper_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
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
bool superatom_far_w_query(const Grid &grid, const SuperAtomCache &cache,
                           int &far_rank,
                           std::vector<std::pair<int, int>> &near_pairs,
                           std::map<int, std::vector<double>> &atom_Q);
void contract_superatom_pair_split_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                          const std::map<int, std::array<double, 3>> &positions,
                                          const Map &c, const Map &w_near, const Map &w_far_map,
                                          const Map &g0, const Map &g1,
                                          std::array<Map, 2> &sigma, int target_cluster_size,
                                          SuperAtomCache &cache);
} // namespace gdla::contractions::detail::Pair2D
