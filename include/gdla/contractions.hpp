#pragma once

#include <gdla/options.hpp>
#include "contractions/detail/GW_Loop3_2D.h"
#include "contractions/detail/RPA_Loop3_2D.h"
#include "contractions/periodic_chi0.hpp"
#include "contractions/periodic_loop3.hpp"
#include "contractions/periodic_cwcg.hpp"
#include "contractions/periodic_exx.hpp"
#include "contractions/periodic_exx_plan.hpp"
#include "contractions/indexed_exx_plan.hpp"
#include "contractions/periodic_hartree.hpp"
#include "contractions/periodic_lr.hpp"

namespace gdla::contractions {

using Options = gdla::Options;
inline constexpr bool has_libri_backend = libri_detail::available;

// All MPI ranks call the setters and contraction in the same order.
// Tensor keys are (atom, (partner atom, relative cell)). Inputs are additive
// per rank and folded modulo the specified period before screening. GW accepts
// non-Gamma periods on atom pairs, on CPU or GPU. Use PeriodicPolarizability for image-resolved chi0. The scalar-tile layout requires Gamma.
using GW = detail::GW_BlockCyclic;
using Polarizability = detail::RPA_Loop3_2D;
using Native = GW::Native;
using Basis = GW::Basis;
using Cell = GW::Cell;

// Supply C, bare Coulomb V and density D with set_Cs, set_Ws and set_Gs.
// The raw exchange matrix has the GW contraction's sign. LibRPA applies
// its exchange-Hamiltonian sign after this call.
inline const Native& raw_exchange(GW& solver,
                                  const std::array<std::string, 3>& names = {"", "", ""}) {
    solver.cal_Sigmas(names);
    return solver.Sigmas;
}

} // namespace gdla::contractions
