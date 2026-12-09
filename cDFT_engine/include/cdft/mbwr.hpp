#pragma once
//  cdft::LjMbwr -- the Lennard-Jones equation of state of Johnson, Zollweg &
//  Gubbins (Mol. Phys. 78, 591, 1993): a 32-constant modified Benedict-Webb-
//  Rubin fit to LJ simulation data.
//
//  ── what it is for here ─────────────────────────────────────────────────
//  It is the prototype's `EOS = 1`, declared there and never implemented.  In
//  this engine an equation of state enters through `BulkModel::beta_f_tail`,
//  so what is needed is the TAIL part -- the excess free energy that is not
//  hard spheres -- and the hard-sphere half continues to come from FMT.  See
//  MbwrBulkModel for that subtraction, which is where the conventions have to
//  line up.
//
//  ── the form ────────────────────────────────────────────────────────────
//
//      beta A_ex / N = (1/T*) [ Sum_{i=1}^{8} a_i rho*^i/i + Sum_{i=1}^{6} b_i G_i ]
//
//  The 1/T* is not decoration: the bracket is A_ex/(N eps), and the prototype
//  carries it as a single `ba *= bex` at the end of the routine.
//
//  with rho* = rho sigma^3, F = exp(-gamma rho*^2), gamma = 3,
//
//      G_1 = (1 - F) / (2 gamma)
//      G_m = [ (m-1) G_{m-1} - F rho*^{2m-2} / 2 ] / gamma
//
//  and a_i, b_i polynomials in T* = kT/eps built from the 32 constants.
//
//  The published correlation carries a chain term (1-len) ln(y)/len for
//  chain molecules; len = 1 here, which makes it identically zero, so it is
//  omitted rather than carried as dead code.
//
//  ── WHICH Lennard-Jones ─────────────────────────────────────────────────
//  The FULL one.  JZG fitted simulation data for the untruncated potential, so
//  this correlation is not the equation of state of anything this engine solves
//  directly: `LjOutMsaTail` truncates at r_cut and, by default, shifts.
//
//  That mismatch went unrecorded for a while and was not harmless -- handing
//  MBWR straight across the seam gave the reservoir the full LJ's equation of
//  state while the confined fluid interacted through the truncated one, and the
//  residual rung silently absorbed a difference that has a known r-dependence
//  into a LOCAL term.  Measured: 8.2% in betaP.
//
//  `LjOutMsaTail::lrc_moment` is the correction that closes it, and it belongs
//  there rather than here: this class stays a faithful statement of the
//  published correlation, and the model that MOUNTS it is what knows which
//  potential it is being asked to describe.
//
//  ── it is a FIT, and that shows at the edges ────────────────────────────
//  Valid roughly over T* in [0.7, 6] and rho* up to ~1.25, which is where the
//  data it was fitted to lives.  Outside that it is an extrapolation of a
//  32-parameter polynomial and can do anything; `in_range()` reports whether a
//  state point is inside, and the model that uses it says so rather than
//  letting a caller read an extrapolation as a prediction.

#include <cmath>

namespace cdft {

class LjMbwr {
public:
    /// `tstar` = kT/eps.  The state point's temperature is fixed at
    /// construction because every a_i and b_i depends on it and on nothing
    /// else, so they are built once. Requires finite tstar > 0.
    explicit LjMbwr(double tstar);

    double tstar() const { return t_; }

    /// beta A_ex / N at reduced density rho* = rho sigma^3.
    /// All density-dependent methods require finite rho* >= 0. Negative and
    /// nonfinite densities throw, including the temperature derivative.
    double beta_a_ex(double rho_star) const;
    /// d(beta A_ex / N) / d(rho*).
    double d_beta_a_ex(double rho_star) const;
    /// d(beta A_ex / N) / d(T*), at fixed rho*.
    ///
    /// Needed because a MIXTURE maps onto a pure fluid whose T* depends on
    /// composition, so a derivative with respect to a partial density runs
    /// through T* as well as rho*.  Without it beta_f_tail can only be
    /// differenced, and the resulting ~1e-09 gradient noise is a floor the
    /// solver cannot get under.
    double dT_beta_a_ex(double rho_star) const;
    /// The compressibility factor Z = beta P / rho.
    double z(double rho_star) const { return 1.0 + rho_star * d_beta_a_ex(rho_star); }
    /// beta mu_ex = d(rho* beta A_ex/N)/d(rho*).
    double beta_mu_ex(double rho_star) const {
        return beta_a_ex(rho_star) + rho_star * d_beta_a_ex(rho_star);
    }

    /// The second virial coefficient this correlation implies, in sigma^3.
    ///
    /// Not a separate model: beta A_ex/N -> a_1 rho* as rho* -> 0, because the
    /// G-series starts at rho*^2.  So a_1 IS B_2, which makes it checkable
    /// against a quadrature over the LJ potential that shares no code with any
    /// of this -- and therefore the sharpest available test that the 32
    /// constants were transcribed correctly.
    double b2() const { return a_[0] / t_; }

    /// Whether a state point is inside the range the correlation was fitted
    /// over.  Outside, it is a 32-parameter extrapolation.
    static bool in_range(double tstar, double rho_star) {
        return tstar >= 0.7 && tstar <= 6.0 && rho_star >= 0.0 && rho_star <= 1.25;
    }

private:
    double t_;
    double a_[8], b_[6], da_[8], db_[6];
};

}  // namespace cdft
