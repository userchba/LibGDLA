// Adapted from LibRI. See licenses/LibRI-NOTICE.md.
#pragma once
#include "Pair2D_Contraction.h"
#include <ddla/ddla.h>
#include <array>
#include <memory>

namespace gdla::contractions::detail::Pair2D {
void initialize_device_panels(const Grid &grid);
Map chi0_atom_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &positive,
                     const Map &negative);
void release_chi0_coefficients(const Grid &grid);
void contract_device(const Grid &grid, const Sizes &ao, const Sizes &aux, const Map &c, const Map &w,
                     const Map &g, Map &sigma);
struct DenseFixedCoefficients;
using DenseFixedCache = std::shared_ptr<DenseFixedCoefficients>;

// Returns false before touching sigma if the data require the general block-cyclic route.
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
bool try_contract_mpi_dense_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                        const Map &c, const Map &w, const Map &g0, const Map &g1,
                                        std::array<Map,2> &sigma);
struct MpiDenseCoefficients;
using MpiDenseCache = std::shared_ptr<MpiDenseCoefficients>;
bool try_contract_mpi_dense_cached_pair_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                               const Map &c, const Map &w, const Map &g0, const Map &g1,
                                               std::array<Map,2> &sigma, MpiDenseCache &coefficients);
bool try_contract_mpi_term22_only_device(const Grid &grid, const Sizes &ao, const Sizes &aux,
                                         const Map &c, const Map &w, const Map &g0, const Map &g1,
                                         std::array<Map,2> &sigma, MpiDenseCache *coefficients = nullptr);
} // namespace gdla::contractions::detail::Pair2D
