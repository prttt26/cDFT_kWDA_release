#pragma once
//  hessian_projection -- the least-squares projection of a symmetric matrix field onto HESSIANS.
//
//  kCompressSmth_ModelAllRho_dSmthSet's N0-minimised mixture bulk (research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md §4.B).  A
//  mixture K0(rho) = -c-hat(k = 0; rho) that violates N0 (d_c K0_ab != d_b K0_ac) is the Hessian of no free
//  energy, so every bulk f is a choice.  This one is the f whose Hessian is CLOSEST to K0:
//
//      f = argmin  Int_Omega || D^1/2 (grad grad f - K0) D^1/2 ||_F^2  d eta d x,
//      Omega = { rho >= 0 : eta(rho) = pi/6 Sum_a d_a^3 rho_a <= eta_max },
//
//  uniform in the total packing fraction eta and the mole fractions x.  D^1/2 E D^1/2 is the error in the
//  dimensionless Ornstein-Zernike matrix I - D^1/2 c D^1/2, which is what S(k = 0) inverts, so the norm
//  is the one the physical response sees -- and it discounts the dilute corner by itself.
//
//  No functional of any form has a smaller k = 0 error in this norm on this domain; the price is that
//  NOTHING is pointwise exact: not the dilation channel (the ray's), not the pure-fluid axes.  And the
//  answer depends on Omega and the weight -- a different eta_max is a different "optimum".
//
//  Representation: a polynomial of total degree <= P in u_a = pi/6 d_a^3 rho_a / eta_max, as products of
//  Legendre polynomials in X_a = 2 u_a - 1 (well conditioned on the simplex's bounding box), with the
//  affine part left out (grad grad cannot see it).  The gauge is f(0) = 0, grad f(0) = 0: the ideal gas.
//  Outside Omega the polynomial EXTRAPOLATES; callers report eta(rho) / eta_max.
//
//  ── ONE S(0) scalar held exact (binaries; MIXTURE_WDA_VERSIONS.md §4.C, §4.F) ───────────────────────────
//  The same least squares with one scalar of S(k = 0) held exact as a (heavily weighted) constraint.  With the
//  non-tail bulk Hessian B (hard spheres, from the caller) and a~ = I + D^1/2 (B + H) D^1/2 the dimensionless OZ
//  matrix (a~ = D^1/2 a D^1/2 with a = grad grad beta f including the ideal 1/rho), x^ = sqrt(rho / n), |x^| = 1:
//      S_cc(0) = x1 x2 x^.a~.x^ / det a~                          (kScc: concentration fluctuations)
//      S_NN(0) = x^.a~^-1.x^ = (tr a~ - x^.a~.x^) / det a~        (kSnn: density fluctuations, k -> 0 scattering)
//  so the chosen S of H = grad grad f equals that of H = K0 where, with N(a~) the numerator above,
//      kDivisionFree   r = ( N(a~_f) det a~_t - N(a~_t) det a~_f ) / (tr a~_t / 2)^3           = 0
//      kRelative       r = ( N(a~_f) det a~_t - N(a~_t) det a~_f ) / ( N(a~_t) det a~_t + 1e-3 (tr a~_t / 2)^3 )
//  The first divides by nothing: r stays finite through the demixing spinodal (det a~_t = 0 forces det a~_f = 0 --
//  the spinodal is KEPT) and the mechanical one (the numerator vanishing).  The second is S_f / S_t - 1, the
//  RELATIVE error that is what gets reported, with the guard keeping it finite at both; it weights every state by
//  what is measured there and reaches the same quality at a far smaller penalty, so the coefficients stay near the
//  plain projection.  Measured (pareto_probe, 81 test states, d ratio 1.3, T* = 1.5): for S_NN the relative form at
//  mu = 1e4 gives median 2.2e-4 / p90 1.7e-3 where the division-free one needs mu = 1e8 for median 9.7e-5 / p90
//  4.3e-3 and pushes the N0 error's p90 to 6.2e-1 (against 4.0e-1); for S_cc the division-free form goes deeper
//  (median 6.2e-7 / p90 1.4e-5 at mu = 1e8).  So kAuto takes the division-free form for S_cc and the relative one
//  for S_NN.  Linearised, either condition fixes the second
//  derivative of f in ONE direction per state (S_cc: along the iso-pressure direction u _|_ a rho), so it leaves f
//  non-unique and the N0 objective picks among the solutions.  ⚠ Only ONE such scalar can be held: two would fix
//  two of the three second derivatives of a binary's f pointwise, and the remaining one still has to satisfy the
//  two integrability conditions -- over-determined (§4.F).  Solved by Gauss-Newton on
//  || N0 rows ||^2 + mu || r ||^2  from the plain projection, mu raised x100 per stage from 1e4 to `weight`, each
//  step backtracked to descend, with a small ridge anchored at the plain projection (see `anchor_ridge`).  In a
//  finite basis the constraint is exact to the basis floor, not to rounding: pareto_probe measured the residual
//  still falling at mu = 1e8 (test-grid S_cc error median 6.9e-8 CO2/CH4-like, 6.2e-7 d ratio 1.3, T* = 1.5).
//  More than two species is refused: the composition block of S(0) is then ns(ns-1)/2 conditions on one scalar f,
//  over-determined like N0 itself.
//
//  ── kSpinodal: the LOCUS only (MIXTURE_WDA_VERSIONS.md §4.I) ────────────────────────────────────────────
//  A binary has ONE spinodal curve, det a~ = 0 (the compressibility route's det M = 0); its branches are what
//  the VLE and the LLE spinodal are.  Holding the curve is one condition per CURVE point -- a set of measure
//  zero in the 2-D density plane -- so it costs the N0 objective almost nothing, where holding S_cc or S_NN
//  costs a condition at every state.  The rows are r = det a~_f / (tr a~_t / 2)^2 AT the sampled curve points
//  (no division: det a~_t = 0 there is the point), and the curve is sampled from the TARGET: each
//  fixed-composition ray is scanned for sign changes of det a~_t and every crossing is bisected, so both
//  branches are held wherever they lie inside eta_max.  Nothing outside it: there the polynomial extrapolates
//  and the locus is not held at all (§6.3).
//
//  The fit: Gauss nodes in eta times a collapsed (Duffy) Gauss rule on the composition simplex, rows
//  accumulated by a chunked Householder QR (memory ~ basis^2, not rows x basis), column-scaled, and the
//  triangular factor solved by SVD.  Degree P = 18 (binary) is converged: the floor agrees to 3 digits
//  with P = 14 and 22 (research/wda_exact_mixture, pareto_probe).
#include <cstddef>
#include <functional>
#include <vector>

namespace cdft {

class HessianProjection {
public:
    struct Options {
        double eta_max = 0.6;   ///< the fit domain's total packing fraction
        int degree = 0;         ///< total degree P; 0 = by species count (2: 18, 3: 12, 4: 8)
        int eta_nodes = 0;      ///< Gauss nodes in eta; 0 = by species count (2: 32, 3: 20, 4: 12)
        int x_nodes = 0;        ///< Gauss nodes per collapsed composition axis; 0 = (2: 32, 3: 12, 4: 8)
    };
    /// The target: K0 at a density vector (length ns), written ns*ns row-major.  Must be symmetric.
    using Target = std::function<void(const double* rho, double* K0)>;
    /// What the constraint holds exact (see the header comment).  kScc / kSnn hold one S(0) scalar at EVERY
    /// fit point; kSpinodal holds only the SPINODAL LOCUS -- det a~ = 0, the compressibility route's det M = 0,
    /// which for a binary is one curve whose branches are the VLE and LLE spinodals.  That is one condition per
    /// point of a CURVE instead of one per state, so it leaves the N0 objective almost all of its freedom (the
    /// S(0) scalars imply it as a by-product; this asks for it and nothing else).  The rows sit ON the curve:
    /// the target's own locus is found by scanning each fixed-composition ray for sign changes of det a~_t and
    /// bisecting, ALL crossings per ray, so several branches are held at once.
    enum class S0Quantity { kScc, kSnn, kSpinodal };
    /// How the residual is scaled (see the header comment).  kAuto: division-free for kScc, relative for kSnn.
    enum class S0Residual { kAuto, kDivisionFree, kRelative };
    /// The S(0) constraint (binaries).  `background` is the NON-tail part of the bulk Hessian of beta f,
    /// ns*ns, without the ideal 1/rho (the constraint adds it through the identity in a~).
    struct S0Constraint {
        Target background;
        S0Quantity quantity = S0Quantity::kScc;
        S0Residual residual = S0Residual::kAuto;
        /// kSpinodal: compositions scanned for the locus (rays), and the eta steps per ray.  Every sign change
        /// of det a~_t along a ray becomes a constraint point, so a system with both a VLE and an LLE branch
        /// gets both -- provided they lie inside eta_max, beyond which the polynomial only extrapolates.
        /// 48 rays measured: the locus is then held to ~1e-10 in eta* BETWEEN the sampled rays too, against
        /// ~4e-6 at 24 and ~4e-5 at 12 -- the constraint is exact at its own points by construction, and this
        /// is how finely the curve has to be sampled for the fitted zero set to follow it everywhere.
        int locus_rays = 48;
        int locus_steps = 400;
        /// final penalty on the residual rows; 0 = by the residual form (division-free 1e8, relative 1e4)
        double weight = 0.0;
        int max_iterations = 30;  ///< Gauss-Newton steps per continuation stage (each backtracked to descend)
        /// tau / sigma_max(N0 rows) of the ridge tau^2 || z - z_N0 ||^2 on the column-scaled coefficients, anchored
        /// at the plain projection.  Without it the constraint drags the coefficients along directions the triangle
        /// barely sees and f is evaluated through 4 digits of cancellation.  Measured (WX-15 / WX-17 / WX-18):
        /// 1e-8 leaves H v differences at 8e-7; 1e-7 brings them to 1e-7 and stationarity to 4e-13 with the S_cc
        /// error unchanged (median 6.1e-7) and an exact Hessian field still exact (5e-13); 1e-5 starts to cost S_cc.
        double anchor_ridge = 1e-7;
    };
    /// What the constraint achieved, on the fit points.
    struct S0Report {
        bool on = false;
        double weight = 0.0;
        int iterations = 0;              ///< Gauss-Newton steps over all stages
        double last_step = 0.0;          ///< || dz || / || z || of the last accepted step (scaled coefficients)
        /// relative decrease of the stage objective || N0 ||^2 + mu || r ||^2 over the last accepted step; a stage
        /// stops below 1e-12, or when no backtracked step descends (then this is the last one that did)
        double last_decrease = 0.0;
        bool converged = false;          ///< the final stage stopped on the decrease test, not on max_iterations
        std::vector<double> objective;   ///< the final stage's objective after each accepted step
        double residual_max = 0.0;       ///< max |r| over the fit points
        std::size_t stable_points = 0;   ///< fit points where a~_t is positive definite
        /// kScc / kSnn: |S(f) / S(K0) - 1| over the stable fit points.  kSpinodal: |eta*(f) - eta*(K0)| over the
        /// sampled compositions, i.e. how far the spinodal MOVED, measured by bisecting the fitted det a~_f.
        double rel_median = 0.0, rel_max = 0.0;
        S0Quantity quantity = S0Quantity::kScc;
        bool relative = false;           ///< which residual form ran
        std::size_t locus_points = 0;    ///< kSpinodal: constraint points found on the target's locus
    };

    HessianProjection(std::vector<double> diameters, const Options& options, const Target& K0,
                      const S0Constraint* s0 = nullptr);

    int n_species() const { return ns_; }
    int degree() const { return P_; }
    double eta_max() const { return eta_max_; }
    std::size_t basis_size() const { return alpha_.size() / static_cast<std::size_t>(ns_); }
    std::size_t fit_points() const { return fit_points_; }
    /// || weighted residual || / || weighted target || over the fit rows (the N0 objective, at the final f).
    double fit_residual() const { return fit_residual_; }
    const S0Report& s0_report() const { return s0_rep_; }

    /// f, grad f (ns) and grad grad f (ns*ns, row-major) at rho, in the ideal-gas gauge.  Any may be null.
    /// `T3` (ns^3, index (a ns + b) ns + c), if given, receives the third derivatives -- what kCompressSmth_ModelAllRho_dSmthSet's
    /// stationary gauge needs in its Hessian (the gauge's G carries grad f, so its second derivative carries f''').
    void eval(const double* rho, double* f, double* grad, double* H, double* T3 = nullptr) const;
    /// The fourth derivatives contracted along d: Q (ns^3, index (a ns + b) ns + c) = Sum_e d_a d_b d_c d_e f * d_e.
    /// Exact (f is a polynomial; the gauge is affine and has none), and linear in d.  feWDA_S's Hessian-vector
    /// product needs it.
    void fourth_along(const double* rho, const double* d, double* Q) const;
    /// fourth_along by the general path for any species count (fourth_along takes a binary fast path, 2026-11-27;
    /// tests/test_hessian_projection_fast compares the two bit for bit)
    void fourth_along_general(const double* rho, const double* d, double* Q) const;
    /// eta(rho) = pi/6 Sum_a d_a^3 rho_a.
    double packing(const double* rho) const;
    /// The polynomial WITHOUT the ideal-gas gauge (eval subtracts f0 + g0.rho), by the general path for any species
    /// count.  The private eval_raw takes a binary fast path (perf_kwda; with the third partials since 2026-11-27);
    /// tests/test_hessian_projection_fast compares the two bit for bit.
    void eval_raw_general(const double* rho, double* f, double* grad, double* H, double* T3 = nullptr) const;
    /// eval_raw itself (the fast path where it applies), for that comparison
    void eval_raw_public(const double* rho, double* f, double* grad, double* H, double* T3 = nullptr) const {
        eval_raw(rho, f, grad, H, T3);
    }

private:
    void eval_raw(const double* rho, double* f, double* grad, double* H, double* T3 = nullptr) const;

    int ns_ = 0, P_ = 0;
    double eta_max_ = 0.0;
    std::vector<double> d3_;      ///< pi/6 d_a^3
    std::vector<double> scale_;   ///< d X_a / d rho_a = 2 pi/6 d_a^3 / eta_max
    std::vector<int> alpha_;      ///< multi-indices, basis_size() x ns, total degree 2..P
    std::vector<double> coef_;    ///< per basis function
    double f0_ = 0.0;             ///< raw f(0), removed by the gauge
    std::vector<double> g0_;      ///< raw grad f(0), removed by the gauge
    std::size_t fit_points_ = 0;
    double fit_residual_ = 0.0;
    S0Report s0_rep_;
};

}  // namespace cdft
