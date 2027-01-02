// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include "Pair2D_Contraction.h"
#include "chi0_dispatch.hpp"
#include <ddla/ddla.h>
#include <array>
#include <cstdint>
#include <functional>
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

enum class SparseUMode { Chi0Shrink = 0, WcUnfold = 1 };

// Local BLACS CSC descriptor of a sparse real projection matrix U (n_small x n_large)
// distributed on the same row-major 2D process grid as Pair2D_Grid.
struct SparseUInput {
    int n_small = 0;
    int n_large = 0;
    int mb = 0;
    int nb = 0;
    int m_loc = 0;
    int n_loc = 0;
    int nprows = 0;
    int npcols = 0;
    int myprow = 0;
    int mypcol = 0;
    std::map<int, std::pair<int, int>> atom_large_range;
    const std::size_t *col_ptr = nullptr;
    const int *row_idx = nullptr;
    const double *values = nullptr;
};

struct SparseUPlanImpl;
using SparseUPlanHandle = std::shared_ptr<SparseUPlanImpl>;

SparseUPlanHandle build_sparse_u_plan_device(const Grid &grid, const SuperAtomCache &cache,
                                             const SparseUInput &input, SparseUMode mode,
                                             double *out_density = nullptr);

void chi0_superatom_shrink_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                  const std::map<int, std::array<double, 3>> &positions,
                                  const Map &c, const Map &positive, const Map &negative,
                                  int target_cluster_size, SuperAtomCache &cache,
                                  const SparseUPlanHandle &plan, double factor,
                                  double *chi0_small_out, int lld_out);

void contract_superatom_pair_from_small_w_device(
    const Grid &grid, const Sizes &ao, const Sizes &aux,
    const std::map<int, std::array<double, 3>> &positions,
    const Map &c, const SparseUPlanHandle &plan,
    const double *w_small_ptr, int lld_s, bool w_small_on_device, bool symmetric_w,
    const Map *w_far_map, const Map &g0, const Map &g1,
    std::array<Map, 2> &sigma, int target_cluster_size, SuperAtomCache &cache,
    const std::function<void()> &on_w_small_consumed = {});

struct StreamedSplitWStats {
    int far_rank = 0;
    double near_pair_fraction = 1.0;
    double near_upper_gib = 0.0;
    double far_upper_gib = 0.0;
};

bool query_streamed_split_w_stats(const Grid &grid, const SuperAtomCache &cache,
                                  StreamedSplitWStats &stats);

struct StreamedSplitWImpl;
using StreamedSplitWHandle = std::shared_ptr<StreamedSplitWImpl>;

StreamedSplitWHandle create_streamed_split_w(const Grid &grid, const SuperAtomCache &cache,
                                             int n_freqs);

void streamed_split_w_push_freq_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                       const std::map<int, std::array<double, 3>> &positions,
                                       SuperAtomCache &cache,
                                       const SparseUPlanHandle &plan_near,
                                       const StreamedSplitWHandle &streamed,
                                       int ifreq,
                                       const double *w_small_ptr, int lld_s,
                                       bool w_small_on_device, bool symmetric_w);

void streamed_split_w_release_device(const StreamedSplitWHandle &streamed);

void streamed_split_w_transform_f2t(const StreamedSplitWHandle &streamed,
                                    int n_tau, int n_freqs, const double *weights_rm);

void contract_superatom_pair_from_streamed_split_w_device(
    const Grid &grid, const Sizes &ao, const Sizes &aux,
    const std::map<int, std::array<double, 3>> &positions,
    const Map &c, const StreamedSplitWHandle &streamed,
    int itau, bool consume_slot,
    const Map &g0, const Map &g1,
    std::array<Map, 2> &sigma, int target_cluster_size, SuperAtomCache &cache);
} // namespace gdla::contractions::detail::Pair2D
