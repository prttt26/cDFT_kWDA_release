#pragma once
// LadderRayWeights -- the ladder's own interpolant (ladder_cardinal: the blend of the reference kernel tables in the
// TOTAL density along the ray) as SeparableWeights, so that kCompressSmth_ModelAllRho_dSmthSet (the rho_b-free
// `kWDA`, wdaexact) can run on the hkWDA ladder's tables instead of the closed-form finite-rank ones (paper request
// #5, cDFT_paper / user 2026-11-24: the closed-form against the interpolated kernel of the rho_b-free functional).
//
//   lambda_q(rho) = w_q(N),  N = Sum_a rho_a,   w = ladder_cardinal(nodes, N, blend, spline_w)
//
// so d lambda_q / d rho_a = w'_q(N) for every a, and likewise for the second and third derivatives (the ray blend's
// fan-out, Functional::wda_weights).  Outside the node range the blend is clamped (weight 1 on the end node).
//
// The ray integrals are piecewise: the blend is a different cubic on every node interval, so a single Gauss rule
// over tau in [0, 1] crosses the knots tau_k = x_k / N and converges only algebraically (1.8e-4 against 48 nodes at
// IRMOF-1 point 8; the error Codex measured for a spline weight).  ray_breaks reports the knots, the generic Gauss
// rules split there, and each piece takes 4 points -- exact for the degree <= 4 integrands (cubic blend times
// (1 - tau) and powers of tau up to 2).
//
// Smoothness: lambda is C1 between the end nodes and constant outside, so C0 at x_0 and x_{M-1}.  The first ray
// derivatives (dLam, dF; the gradient) are exact regardless; the second (d2Lam, d2F; Newton's Hessian only) are
// the integrals of the pointwise lambda'' and miss the kink's term when the ray crosses an end node.  hkWDA's ladder
// starts at x_0 = 0, so the lower end is never crossed; the upper is crossed only by a ray past the top node.
#include "cdft/functional.hpp"

#include <vector>

namespace cdft {

class LadderRayWeights : public SeparableWeights {
public:
    /// nodes: the ladder's total densities (ascending, >= 2); blend as the Functional's wda_blend
    LadderRayWeights(std::vector<double> nodes, WdaBlend blend, int n_species);
    std::size_t size() const override { return x_.size(); }
    void eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const override;
    bool eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const override;
    void ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam = nullptr,
                       double* dF = nullptr, double* d2Lam = nullptr, double* d2F = nullptr) const override;
    void ray_breaks(const double* s, int n_species, std::vector<double>& tau) const override;
    void ray_third_impulses(const double* s, int n_species, double* d3F) const override;
    const std::vector<double>& nodes() const { return x_; }

private:
    std::vector<double> x_, spline_w_;
    WdaBlend blend_;
    int ns_;
    /// w, w', w'' at total density N (each size()); w3 too when non-null
    void scalar(double N, double* w, double* dw, double* ddw, double* w3 = nullptr) const;
};

}  // namespace cdft
