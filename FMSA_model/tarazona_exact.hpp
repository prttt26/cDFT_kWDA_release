#pragma once
//  tarazona_exact -- the EXACT low-density coefficients of the self-consistent (Tarazona) WDA weight
//  for FMSA's non-mean-field residual, pure fluid.
//
//      w(r; rho) = w0(r) + w1(r) rho + w2(r) rho^2 + ...
//
//  The weight that makes  F_ex = Int rho psi(rhobar)  reproduce a DCF c(k; rho) at every bulk density
//  solves, per wavenumber (research branch `research-wda-weight-exact-tarazona`, EXACT_WEIGHT.md, E1),
//
//      -c(k; rho) = 2 q w + rho d/drho (q w^2),     q = psi',  (rho psi)'' = -c(0; rho)
//
//  and its Taylor coefficients follow order by order (E5), with c = Sum c_n rho^n, q = Sum a_n rho^n,
//  a_n = -c_n(0)/(n + 2) (the compressibility route):
//
//      w0 = -c0 / (2 a0)
//      w1 = -(c1 + a1 (2 w0 + w0^2)) / (2 a0 (1 + w0))
//      w2 = -(c2 + 2 a1 w1 + 2 a2 w0 + 2 a0 w1^2 + 4 a1 w0 w1 + 2 a2 w0^2) / (2 a0 (1 + 2 w0))
//
//  Target: the RESIDUAL  c + beta u  of FMSA -- the Percus-Yevick hard-sphere DCF plus the in-core
//  first-order c1 (FMSA's c is -beta u outside the core, so nothing else is left).  This is what the
//  mean-field-plus-residual rungs smooth; Tarazona's published weights are the hard-sphere half of it
//  (`include_c1 = false` reproduces them exactly at order 1 and their exact order-2 counterpart).
//  The full c (with the attractive tail) has no real weight below the Boyle temperature (E8).
//
//  Every c_n is closed form: the PY hard-sphere DCF's density series (piecewise polynomial in r on
//  (0, d)) plus the finite-rank keys of c1 (`fmsa_frk::FiniteRankC1`) with their scalars' first and
//  second density derivatives at rho = 0 from the jet.
//
//  ── real space ───────────────────────────────────────────────────────────
//  w1 and w2 are NOT piecewise polynomial: the denominators (1 + w0), (1 + 2 w0) give them an
//  exponential tail (complex poles; e^{-3.24 r/d} for hard spheres).  They are split exactly as
//
//      w_n = lead_n + rest_n,   lead_1 = -(c1 + 2 a1 w0)/(2 a0),   lead_2 = -(c2 + 2 a1 lead_1 + 2 a2 w0)/(2 a0)
//
//  where lead_n is a piecewise polynomial on (0, d) (closed-form stencils and spectra) and
//  rest_n = w_n - lead_n decays as k^-4 (a smooth function, cheap to integrate numerically).
//  w0 = lead_0 is the normalised sphere of radius d.
//
//  Conventions follow c1_finite_rank.hpp: pieces are C = 2 pi r f(r), transforms are
//  fhat(k) = (4 pi/k) Int r sin(kr) f(r) dr, with the sine series at small k.

#include "FMSA_YK_dp.hpp"
#include "c1_finite_rank.hpp"
#include "px_algebra.hpp"

#include <array>
#include <memory>
#include <vector>

namespace fmsa_taraz {

class ExactTarazona {
public:
    /// `pure` must have one species; its density is irrelevant.  `include_c1 = false` drops the
    /// first-order DCF and leaves the pure PY hard-sphere weight (the gate against Tarazona's).
    explicit ExactTarazona(const FMSA_YK_dp& pure, bool include_c1 = true);

    /// The hard core d (FMSA's R_00).
    double diameter() const { return d_; }

    /// Density Taylor coefficients of the residual c-hat at k: c_0, c_1, c_2 (sign +c).
    std::array<double, 3> chat_taylor(double k) const;
    /// q = psi' = a_0 + a_1 rho + a_2 rho^2 (compressibility route).
    const std::array<double, 3>& psi_taylor() const { return a_; }
    /// w_0, w_1, w_2 at k.  w_n(0) = (1, 0, 0).
    std::array<double, 3> weight_hat(double k) const;

    /// The piecewise-polynomial leading part of w_n as C = 2 pi r lead_n(r) on (0, d).
    const px::Pieces& lead_pieces(int n) const { return lead_[static_cast<std::size_t>(n)]; }
    /// rest_n(k) = w_n(k) - lead_n(k); zero for n = 0.
    double rest_hat(int n, double k) const;

    /// The residual c-hat at a FINITE density (PY closed form in eta, the exact key scalars) -- the
    /// reference the series is gated against.
    double chat_residual(double rho, double k) const;

private:
    std::unique_ptr<fmsa_frk::FiniteRankC1> frk_;
    bool with_c1_ = true;
    double d_ = 0.0;
    std::array<px::Pieces, 3> hs_;        ///< 2 pi r c_HS,n(r), rho-series coefficient n
    std::vector<double> gcoef_[3];        ///< Taylor coefficients of every key scalar at rho = 0
    std::array<double, 3> a_{};
    std::array<px::Pieces, 3> lead_;
};

/// A pure-species FMSA model for species `i` of a mixture, built from the same inputs, so its hard
/// core, tail rates and amplitudes are that species' own (checked against the mixture's d_i).
FMSA_YK_dp pure_species_model(const FMSA_YK_dp& mixture, int i);

}  // namespace fmsa_taraz
