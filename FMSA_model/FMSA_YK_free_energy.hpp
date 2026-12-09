#pragma once
//  FMSA_YK_free_energy -- the energy route, as a separate translation unit.
//
//  Port of fmsa_free_energy.py.  The free energy is split by SPATIAL REGION
//  rather than by perturbation order:
//
//      beta*f = beta*f_HS + beta*f_incore + beta*f_outcore
//
//    f_HS       White Bear (BMCSL) FMT hard-sphere reference -- no pair
//               approximation needed.
//    f_incore   r < R_ij, with g0 and g1 evaluated AT CONTACT only: the LJ
//               potential integrated analytically over [sigma_ij, R_ij] and
//               weighted by the contact values.
//    f_outcore  r > R_ij, the Yukawa tail in Laplace space:
//               first order   -2 pi beta Sum rho_i rho_j k_bar G0red(z)
//               second order  -  pi beta Sum (rho_i rho_j/norm) k_bar G1L(z)
//
//  ── why this is concrete on FMSA_YK_dp and not a template ────────────────
//  Python reaches its model through duck typing, so one class serves every
//  FMSA variant.  This unit deliberately does not generalise: it serves the DP
//  model only.  A template would compile against any type with the right
//  member names and silently accept a model whose `radii` meant something
//  else -- and there is exactly one caller.
//
//  ── why the model is held BY VALUE ───────────────────────────────────────
//  get_pressure, the chemical potentials and the excess free energy all build
//  neighbouring states through make_at_rho and wrap them.  Python keeps those
//  temporaries alive through the reference; C++ would not, so a `const&`
//  member would dangle on the very first derivative.

#include "FMSA_YK_dp.hpp"

#include <vector>

// ── model-independent pieces, free functions ─────────────────────────────
//
// Both are pure formulas with no state, and both are wanted elsewhere in the
// project (energy_compress_core.py already factors the first one out as
// `_betaf_hs_raw`), so neither is hidden inside the class.

// White Bear FMT excess free energy density beta*F_HS/V from the partial
// densities and the pure-species contact diameters.
//
//   Phi_bulk = -n0 ln(1-n3) + n1 n2 A(n3) + n2^3 phi(n3)
//
// with A and phi taken from FMSA_YK_dp's `fmt_A_phi` -- the SAME routine the
// pair DCF `get_HS_FMT` uses.  One definition, so the free energy and the DCF
// cannot disagree about which White Bear they are.  (Before 2026-07-31 this was
// hard-wired to WB1 while get_HS_FMT already honoured hs_fmt; mixtures need WB2,
// and the two must agree.)
//
// One-component limits, all exact and NOT all the same:
//   kWB1, kWB2   Carnahan-Starling, rho(4 eta - 3 eta^2)/(1-eta)^2
//   kRosenfeld   Percus-Yevick compressibility,
//                rho[-ln(1-eta) + 3 eta/(1-eta) + (3/2) eta^2/(1-eta)^2]
// The two White Bears differ from each other only for MIXTURES; Rosenfeld
// differs from both already at one component, which is what makes it a
// genuinely different reference rather than a variant.
double betaf_hs_fmt(const Vector& rho, const Vector& diag_r, FmtVersion version);

// Backwards-compatible spelling; WB1 is still the project default.
inline double betaf_hs_wb1(const Vector& rho, const Vector& diag_r) {
    return betaf_hs_fmt(rho, diag_r, FmtVersion::kWB1);
}

// The LJ radial bracket  s^12/9 - s^6/3 + 2 s^3/9,  s = sigma_ij / R_ij.
double lj_bracket(double s);

class FMSAFreeEnergy {
public:
    explicit FMSAFreeEnergy(FMSA_YK_dp model) : f(std::move(model)) {}

    FMSA_YK_dp f;

    // ── hard-sphere reference ────────────────────────────────────────────
    double betaf_hs() const;

    // ── outcore, r > R_ij ────────────────────────────────────────────────
    // Public although Python marks them private: route_comparison_dp.py calls
    // both from outside, so private would be a fiction.
    double betaf1_outer() const;
    double betaf2_yk() const;
    double betaf_outcore() const;

    // ── incore, r < R_ij, LJ approximation ───────────────────────────────
    double betaf1_inner() const;
    double betaf2_lj() const;
    double betaf_incore_lj() const;

    // ── totals and thermodynamics ────────────────────────────────────────
    //
    // `delta` is a RELATIVE step throughout: the displacement is delta*rho*,
    // not delta.  An absolute step is correctly scaled at exactly one density
    // and wrong everywhere else -- at rho* = 0.01 a fixed 1e-4 is already 1% of
    // the state, and below rho* ~ 1e-4 it steps straight through zero into
    // negative density.  Scaling with rho* also lands near the optimum
    // h ~ rho*(3 eps_mach)^(1/3) ~ 1e-5 rho*, since beta f_ex varies on the
    // scale of rho* in every component direction.
    double step(double delta) const { return delta * f.rhostar; }

    double get_free_energy() const;
    double get_total_free_energy_density() const;
    double get_pressure(double delta = 1e-4) const;
    Vector get_chemical_potentials(double delta = 1e-4) const;
    Vector get_chemical_potentials_total(double delta = 1e-4) const;
    double get_excess_free_energy() const;
};
