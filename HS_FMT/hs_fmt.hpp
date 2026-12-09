#pragma once
//  hs_fmt -- the HARD-SPHERE pair direct correlation function from FMT.
//
//  ── why this is a project of its own ──────────────────────────────────────
//  It already existed inside FMSA_YK_dp, and both other projects here wanted
//  it.  Neither way of sharing it from there works:
//
//    * `cDFT_engine` reaching into `FMSA_model` for it means constructing a
//      whole YUKAWA model -- eps, z, K, T*, an InputType, a diameter rule --
//      to obtain something that depends on nothing but {sigma}, {rho} and the
//      FMT flavour.  The rest is ballast that still has to be CHOSEN, and
//      choosing it carelessly is silent: get the diameter rule wrong and the
//      reference's cores quietly stop being the caller's cores.  It also ties
//      a closure to an OPTIONAL library, so the same code would mean different
//      things in two builds.
//    * Putting it in `cDFT_engine` instead inverts an existing arrow --
//      cDFT_engine already depends on FMSA_model, optionally -- and closes a
//      cycle.
//
//  So it sits BELOW both, depends on nothing (not even Eigen), and both
//  depend on it.  A hard-sphere DCF is FMT's content, not any model's.
//
//  ── checked against, and neither handle is this code ──────────────────────
//    * kRosenfeld must equal Wertheim's PY closed form (`cdft::py_hs_c`),
//      an identity FMSA's own header states;
//    * FMSA_YK_dp::get_HS_FMT now delegates here, so its reference cases
//      cover this too.

#include "hsfmt_phi.hpp"   // Flavour, and the rest of the FMT functional

#include <vector>

namespace hsfmt {


/// c_HS,ij(r) for an additive hard-sphere mixture in a UNIFORM bulk.  Zero for
/// r >= (sigma_i + sigma_j)/2: outside the cores FMT's hard-sphere DCF
/// vanishes identically.
///
/// `sigma` and `rho` are per species and must be the same length.  The bulk is
/// uniform, so the vector weighted densities vanish and only the scalar part
/// of the Hessian survives.
double dcf(Flavour flavour, const std::vector<double>& sigma,
           const std::vector<double>& rho, int i, int j, double r);

}  // namespace hsfmt
