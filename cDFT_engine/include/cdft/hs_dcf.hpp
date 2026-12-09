#pragma once
//  The HARD-SPHERE pair direct correlation function from FMT, in closed form.
//
//  ── why this is its own layer ─────────────────────────────────────────────
//  It already existed, as FMSA_YK_dp::get_HS_FMT, and using it from there was
//  the first thing tried.  It does not work as a dependency, for three reasons
//  that are about layering rather than about the formula:
//
//    * FMSA_YK_dp is a YUKAWA model.  Reaching its hard-sphere DCF means
//      constructing one -- eps, z, K, T*, an InputType, a diameter rule --
//      when the answer depends on nothing but {sigma}, {rho} and the FMT
//      flavour.  Everything else is ballast that still has to be CHOSEN, and
//      choosing it wrongly is silent: pick the diameter rule carelessly and
//      the reference's cores stop being the caller's cores.
//    * FMSA_model is OPTIONAL to this engine.  A closure whose reference came
//      from there would mean different things in two builds of the same code.
//    * A hard-sphere DCF is not FMSA's content.  It is FMT's.
//
//  So it lives here, in the core library, depending on nothing.
//
//  ── what it is checked against ────────────────────────────────────────────
//  Two independent handles, neither of them this file:
//    * kRosenfeld must equal `cdft::py_hs_c`, Wertheim's PY closed form --
//      an identity the FMSA header states and that gate Z-2 already validates
//      the solver against;
//    * all three flavours must equal FMSA_YK_dp::get_HS_FMT, which is where
//      this was extracted from and which has its own reference cases.

#include "cdft/fmt.hpp"

#include <vector>

namespace cdft {

/// c_HS,ij(r) for an additive hard-sphere mixture, from the FMT functional
/// named by `flavour`.  Zero for r >= (sigma_i + sigma_j)/2 -- outside the
/// cores FMT's hard-sphere DCF vanishes identically.
///
/// `sigma` and `rho` are per species and must be the same length; `i` and `j`
/// index them.  The bulk is uniform, so the vector weighted densities vanish
/// and only the scalar part of the Hessian survives.
double hs_dcf_fmt(FmtFlavour flavour, const std::vector<double>& sigma,
                  const std::vector<double>& rho, int i, int j, double r);

}  // namespace cdft
