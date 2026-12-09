#pragma once
//  cdft::Functional -- the grand potential and its gradient.
//
//      beta*Omega[rho]/A = Sum_i Int rho_i (ln rho_i - 1) dz        ideal
//                        + Int Phi_FMT[n_alpha] dz                  hard spheres
//                        + 1/2 Sum_i Int rho_i psi_i dz             mean field
//                        + Sum_i Int rho_i (beta V_i - beta mu_i) dz
//
//      delta(beta Omega)/delta rho_i(z)
//              = ln rho_i + [W^T dPhi/dn]_i + psi_i + beta V_i - beta mu_i
//
//  (no 1/2 in the gradient: the mean-field term is a symmetric quadratic form).
//
//  ── value and gradient come from ONE routine ─────────────────────────────
//  Both public calls use `value_and_gradient_impl`; `value` discards its
//  gradient, while derivative calls first check admission. There is no second expression for a
//  different functional -- which is exactly how the prototype ended up with a
//  White Bear II gradient and a White Bear I free energy.
//
//  ── the reservoir is DERIVED, not imported ───────────────────────────────
//  beta_mu_i comes from this functional's own bulk limit,
//
//      beta mu_i = ln rho_i^b + Sum_alpha W_alpha^i (dPhi/dn_alpha)^b
//                             + Sum_j rho_j^b M_ij
//
//  with W_alpha^i = Int w_alpha^i d^3r = {1, R_i, 4 pi R_i^2, 4 pi R_i^3/3, 0, 0}
//  and M the mean-field moment.  That is what makes a uniform fluid an EXACT
//  stationary point.  Taking mu from an external equation of state whose bulk
//  limit differs from the functional's destroys that stationarity; the
//  prototype did exactly that (MBWR mu against an FMT+RPA functional) and its
//  own driver records the runs evaporating or condensing without bound.

#include "cdft/rda_amplitude.hpp"
#include "cdft/refree_mixture.hpp"
#include "cdft/separable_recovery.hpp"
#include "cdft/hessian_projection.hpp"
#include "cdft/fewda2.hpp"
#include "cdft/bulk_model.hpp"
#include "cdft/external.hpp"
#include "cdft/fmt.hpp"
#include "cdft/grid.hpp"
#include "cdft/backend.hpp"
#include "cdft/config.hpp"
#include "cdft/tail_convolution.hpp"
#include "cdft/weights.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cdft {

// ══════════════════════════════════════════════════════════════════════════
//  The kMfBulk_ModelWtd_dBulk reference ladder
//
//  The blend tabulates -c^(2)(r; rho) at a few reference densities and
//  interpolates by the local weighted density.  WHICH densities was, until
//  2026-08-14, the literal list {0, 0.5, 1, 1.5, 2.5} x rho_b written out
//  twice -- once in the 1D constructor, once in apps/mof -- and chosen with no
//  regard for where the model can actually answer.  That had two failure modes
//  pulling in opposite directions:
//
//    too SHORT.  rho_b is the wrong yardstick.  At the IRMOF-1 sample's
//      eta ~ 1e-05 the adsorbed film reaches ~18x the bulk, so a 2.5x ceiling
//      clamps across the whole pore -- the blend stops being local exactly
//      where the density is most unusual.
//
//    too LONG.  Lengthening it in units of rho_b breaks the other end: at a
//      dense or cold bulk, 2.5x rho_b is already past freezing or inside a
//      spinodal, where an iterative model has NO solution -- and the old
//      all-or-nothing Readiness then refused the entire run over one node the
//      profile might never reach.
//
//  Both come from measuring the ladder in the wrong unit.  The quantity that
//  says where a homogeneous fluid stops existing is the packing fraction, so
//  the ceiling is set in eta and the spacing in rho:
//
//      s_top = min(scale_max, eta_max / eta_b)        the ceiling
//      s_k   = s_top^(k/n_up),   k = 1..n_up          geometric above rho_b
//
//  which widens automatically where there is room (dilute bulk: eta_max never
//  binds, scale_max does) and tightens automatically where there is not (dense
//  bulk: s_top drops towards 1 and every node lands just above rho_b).
//
//  The ceiling is a GUESS, though -- 0.45 is near hard-sphere freezing, but
//  with attraction the binding limit is a spinodal that moves with T, and no
//  formula here knows where it is.  So the ceiling is only the request: the
//  model reports how far up it actually got (Readiness::served) and the ladder
//  is truncated there.  Refusal is reserved for a ladder too short to be a
//  ladder -- see `build_wda_ladder`.
// ══════════════════════════════════════════════════════════════════════════

// `WdaBlend` (how the reference tables are interpolated between nodes) lives in
// tail_convolution.hpp since 2026-10-06, so that config.hpp's TableSpec can name it.

// ── the ladder's interpolator (src/ladder_blend.cpp) ──────────────────────
//
// Free functions, not members, because they are a numerical-analysis object
// with their own gate: `test_ladder_order` measures the convergence rate of
// exactly these, and `Functional::wda_weights` calls them rather than holding a
// second copy.  Both were SECOND order until 2026-09-18 -- the spline through
// the false f'' = 0 of a natural end condition, the Hermite through one-sided
// two-point end slopes and three-point interior ones -- and both are fourth now.

/// Slope at node `k` as weights on a five-node window (fewer if the ladder is
/// shorter).  `*first` is the first node of the window and `*count` its size;
/// `w` must hold at least five doubles.  Fourth order, including at the ends,
/// where the window SHIFTS instead of shrinking.
void ladder_slope_weights(const std::vector<double>& x, int k, int* first,
                          double* w, int* count);

/// The NOT-A-KNOT cubic spline's second derivatives as a linear map on the node
/// values: sigma_k = Sum_q W[k*M + q] y_q.
void ladder_spline_weights(const std::vector<double>& x, std::vector<double>& W);

/// The blend in cardinal form: `w[q]` (and, when asked, its first two
/// derivatives) as weights on the node values.  `spline_w` is what
/// `ladder_spline_weights` built, and is read only by kSpline.  Clamped outside
/// the node range: weight 1 on the end node, zero derivatives.
void ladder_cardinal(const std::vector<double>& x, double q, WdaBlend blend,
                     const std::vector<double>& spline_w,
                     double* w, double* dw, double* ddw);

/// The THIRD derivative of the same blend, w3[q] = d^3 w_q / dq^3, on the same piece `ladder_cardinal` selects
/// (piecewise constant for the cubic blends, zero for the linear one and outside the node range).
void ladder_cardinal_third(const std::vector<double>& x, double q, WdaBlend blend,
                           const std::vector<double>& spline_w, double* w3);

/// What to ASK for.  Every field is a request, not a promise.
struct WdaLadderSpec {
    /// Packing-fraction ceiling on the reference ladder.
    ///
    /// ── it was 0.45, and the reason given for it was the wrong one ───────
    /// "0.45 sits just below hard-sphere freezing (0.494), which is the densest
    /// a one-phase reference can be asked for."  That treats rhobar as a
    /// thermodynamic STATE.  It is not: it is a weighted local density, a
    /// weighting device, and nothing requires it to name a phase that could
    /// exist.  The dense layer against a framework atom legitimately sits above
    /// freezing, and FMSA's c^(1) -- built on the Baxter/PY hard-sphere
    /// structure -- is an analytic function of it all the way to eta -> 1.
    ///
    /// Nor is the exact MSA an exception, which is the other half of what the
    /// old number got wrong.  Its Blum-Hoye branch folds near the SPINODAL,
    /// which is a temperature-dependent region and not a density ceiling:
    /// measured at 313.15 K on pure CO2, det F(0) = 11.45 and the branch solves
    /// cleanly at eta = 0.5702.
    ///
    /// ── what the real guard is ──────────────────────────────────────────
    /// Whether a model can serve a NODE is a question that model already
    /// answers, per node, with a reason -- `prepare_reference_densities`
    /// returns a Readiness and `MsaExactBulkModel` bridges or truncates from
    /// there.  A global packing cap pre-empts that with a number that knows
    /// nothing about which model is mounted, and its only observable effect
    /// here was to squeeze the ladder at high loading until the solve failed
    /// (measured: five consecutive state points, from rho_b = 3.1e-4 up).
    ///
    /// So this is now a guard against the FMT divergence at eta -> 1 and
    /// nothing more.  `scale_max` remains the ceiling that usually binds.
    /// For a bent path this sizes the total-density axis at the RESERVOIR's
    /// composition. The path changes directions after that axis is selected;
    /// its actual node packing can differ. Readiness belongs to the model.
    double eta_max = 0.70;
    /// And never more than this multiple of the bulk, whatever eta says.  A
    /// dilute bulk would otherwise put the top node thousands of times rho_b
    /// away, where nothing about this fluid is being described any more.
    double scale_max = 32.0;
    /// Nodes above the bulk, at a FIXED RATIO -- see `node_ratio`.  This is
    /// how many it takes to reach the DEFAULT ceiling of 32; a retuned ceiling
    /// appends nodes rather than stretching these.
    int n_up = 4;
    /// Ratio between neighbouring nodes above the bulk.
    ///
    /// 0 means "derive it from n_up against the default ceiling of 32", which
    /// reproduces the old ladder EXACTLY whenever the ceiling has not been
    /// retuned -- so this change is invisible until a widening happens.
    ///
    /// ── why a fixed ratio, not a fixed COUNT ────────────────────────────
    /// The nodes used to be `s_top^(k/n_up)`, which ties the resolution to the
    /// ceiling: widening the ladder moved every node outward and diluted the
    /// spacing.  That is backwards, because widening happens exactly where the
    /// profile is hardest, and the measured cost was severe -- under the old
    /// multilinear blend, widening a ladder from 32x to 71.8x took the residual
    /// floor from 1.48e-03 to 2.41e-02, sixteen times WORSE, because the C0
    /// gradient jump scales with node spacing.
    ///
    /// With a fixed ratio the two are independent: widening appends nodes at
    /// the top and leaves the existing ones alone, which also means a retune
    /// only has to build what it added.
    double node_ratio = 0.0;
    /// Nodes strictly BETWEEN 0 and the bulk, linearly spaced: k/(n_down+1) for
    /// k = 1..n_down.  1 reproduces the single 0.5 node this had when the
    /// ladder was a literal list.
    ///
    /// Separate from `n_up`, and NOT something the retune loop can set, because
    /// the profile's rhobar range does not constrain this end: at any wall the
    /// range runs down to ~0, so the low half is always [0, rho_b] whatever the
    /// profile does.  Only its RESOLUTION is a choice.
    ///
    /// ── and it is the end that carries the error ───────────────────────────
    /// Raising n_up alone does not move beta Omega; raising n_down does.
    /// Essentially all of the blend error lives in [0, rho_b], resolved by
    /// however many nodes are put there -- and that is the interval a wall
    /// profile spends most of its time in.
    ///
    /// ── how the number is chosen, and against WHAT ─────────────────────────
    /// Not by refining until it stops moving: it never stops, and each node is
    /// a whole kernel table.  The ladder's error is only worth reducing until
    /// it is well under the error it sits on top of -- the SINGLE-PATH error,
    /// measured against the N-dimensional table at 1.07e-04 (see the
    /// `tensor` field), which no amount of ladder refinement can touch.
    ///
    /// Measured with the cubic blend, beta Omega/A error against a converged
    /// ladder, at two state points:
    ///
    ///     n_down  tables   rho_b=0.20,0.08    0.30,0.12
    ///        2       8       3.86e-05          1.73e-04
    ///        4      10       9.94e-06          4.83e-05     <- default
    ///        8      14       2.43e-06          1.24e-05
    ///       16      22       5.30e-07          3.10e-06
    ///
    /// against a path error of 1.07e-04 and ~3.6e-04 respectively.  4 puts the
    /// ladder 11x and 7x below it at the two points; 2 would be only 2x below
    /// at the denser one, which is too close to a floor it cannot cross.
    ///
    /// It was 8 until 2026-08-17, chosen against LINEAR-blend convergence,
    /// where the same accuracy really did need twice the nodes.  The cubic
    /// blend made that stale -- a default outlives the evidence for it.
    ///
    /// ⚠ The contact theorem gives no guidance here: under the cubic blend it
    /// is saturated at 1.3e-06..5.4e-06 for EVERY n_down from 1 to 24, with no
    /// trend.  It discriminated when the blend was piecewise linear and the
    /// kink dominated; it does not now.
    int n_down = 4;

    /// A measured composition TRAJECTORY for the path to follow: `ray_totals`
    /// ascending, and `ray_comps` one density vector per sample, row-major.
    /// Empty means the reservoir's composition at every node, which is what
    /// this always did.
    ///
    /// ── the table is a PATH, and it was the wrong path ─────────────────────
    /// The table is one-dimensional -- indexed by TOTAL density -- so it traces
    /// a single path through composition space, and where species segregate
    /// the local composition leaves it.  Measured: total-variation drift 0.4963
    /// of a possible 2 on the IRMOF-1 sample (a local 31/69 mixture against a
    /// 50/50 reservoir), and 0.1374 in the slit.
    ///
    /// The path cannot be a different straight RAY.  A ray through the origin
    /// with any other composition misses rho_b, and the node at rho_b is what
    /// makes the uniform fluid an exact stationary point -- the functional
    /// derives mu from its own bulk limit, so that node has to BE the model's
    /// bulk kernel.  Bending only above rho_b is not enough either: measured on
    /// the slit the worst drift sits at rhobar = 0.049, i.e. 0.18 x rho_b, in
    /// the depleted layer against the wall.
    ///
    /// So the path follows the profile's own composition at EVERY node, pinned
    /// at two places: the origin (where composition is meaningless anyway) and
    /// rho_b (where it is not free).  Each sample is rescaled to its node's
    /// total, so only the DIRECTION is taken and the node list does not move.
    ///
    /// It is still one path through an N-dimensional space -- this does not
    /// make the table N-dimensional.  What it buys is a path that follows the
    /// profile instead of ignoring it, and, by running the same case both ways,
    /// an error bar on the approximation instead of a footnote saying it
    /// exists.
    std::vector<double> ray_totals;
    std::vector<double> ray_comps;

    /// Build a TENSOR-PRODUCT table over the full density vector instead of a
    /// path: one axis per species, the blend multilinear rather than linear.
    ///
    /// This is the thing the path was an approximation TO.  It is exponential
    /// -- M = (n_down + n_up + 2)^n_species tables -- which is why the path
    /// exists at all, and why this is validated on a 1D slit with two species
    /// (196 tables at the shipped resolution) rather than offered as a default.
    ///
    /// Its purpose is to MEASURE the path's error, not to replace it.
    bool tensor = false;

    /// Blend with a C1 cubic instead of the piecewise-linear default.
    ///
    /// The linear blend is only C0, so the kernel has a weak KINK wherever
    /// rhobar crosses a node.  That is invisible in betaOmega (an integral
    /// averages it out) and not invisible in the hard-wall contact value,
    /// which is a quadratic extrapolated through three cells to the wall
    /// face: measured, moving the nodes swings it by 1.2e-04 and flips its
    /// sign, while betaOmega moves 2e-06.
    ///
    /// Cubic Hermite with five-point node slopes.  Two properties are kept
    /// EXACTLY because everything else rests on them: it reproduces constants
    /// (so the weights still sum to one, and a rho-independent kernel still
    /// collapses the whole scheme onto kMfBulk_ModelBulk_dBulk -- the K-1 null test), and it is
    /// interpolatory (so the node at rho_b still hands back precisely the
    /// model's bulk kernel, and the uniform fluid stays stationary).
    ///
    /// Which interpolant the blend uses between reference nodes.
    ///
    /// kHermite (C1) since the second-derivative term was derived
    /// (2026-08-17): the cubics were opt-in only because they have a nonzero
    /// lambda'' and the analytic Hessian's three terms were derived for a
    /// piecewise-LINEAR blend.  The fourth,
    ///
    ///   N4_g = [w * (1/2 Sum_m lambda''_m u_v Q_m)]_g,  Q_m = Sum_i d_i A^m_i,
    ///
    /// closes that.  It involves lambda and lambda'' only -- no third
    /// derivative appears -- so it covers kSpline unchanged, and every
    /// interpolant here has an exact Hessian.
    ///
    /// WARNING: both cubics can OVERSHOOT.  Individual lambda_m may go slightly
    /// negative near a node, so the blended kernel can leave the convex hull of
    /// the tabulated ones.  Inherent to cubic interpolation, bounded by how
    /// much the kernel varies between neighbours.  kLinear stays available
    /// because it is the only one strictly inside the hull.
    WdaBlend blend = WdaBlend::kHermite;

    /// ── the cell RDA's local WINDOW: a small tensor grid around ONE global state ──
    ///
    /// Non-empty => build a tensor table whose axis for species s is
    /// `window_nodes` evenly spaced densities centred on `window_centre[s]`,
    /// instead of the ladder from 0 to the ceiling.  Every other field above
    /// is then ignored except `blend`.
    ///
    /// Why a window and not the ladder: kMfBulk_ModelWtd_dBulk's cells each carry their own
    /// (rhobar, composition), so its table has to span everything a profile
    /// visits.  The cell RDA reads the kernel at ONE state, sigma_s = rhohat N_s/N --
    /// a box average, which moves little between passes -- so the table only has
    /// to cover a neighbourhood of it, and the nodes that would have been spread
    /// from 0 to 32 rho_b can all sit where the state is.  And it has to be a
    /// TENSOR for a mixture: the box composition leaves the reservoir ray in a
    /// selective pore, and a ray table would hand the rung a kernel at the
    /// wrong composition (research/cDFT_WDA_weight/CELL_RDA.md, 混合物).
    ///
    /// Nodes are EVENLY spaced.  That USED to be load-bearing: with three-point
    /// interior slopes and a two-point one-sided slope at the ends, Hermite
    /// reproduced a kernel quadratic in each density only on the INTERIOR
    /// intervals of an even grid, and gate MW-14 (window-independence) leaned on
    /// exactly that.  The five-point Lagrange slopes are exact on degree 4 at
    /// arbitrary spacing, so the reproduction now holds on every interval,
    /// including the two at the ends, and even spacing is a convention rather
    /// than a requirement.
    std::vector<double> window_centre;
    /// Half-width per axis as a fraction of that axis's centre ...
    double window_halfwidth = 0.10;
    /// ... but never below this fraction of the species' bulk density, so a
    /// trace species still gets a window of finite width.
    double window_floor = 0.02;
    /// Nodes per axis.  At least 4 (a Hermite stencil is four nodes); odd puts
    /// a node exactly ON the centre, so a window centred on the bulk hands back
    /// the bulk kernel exactly there.
    int window_nodes = 5;
};

/// The ladder REQUEST as TableSpec holds it, as the spec the builder takes.  Only
/// the fields TableSpec owns are copied; the rest (path samples, retuned ceiling,
/// cRDA window) are set by the application's construction procedure.
inline WdaLadderSpec ladder_spec(const TableSpec::Ladder& t) {
    WdaLadderSpec s;
    s.eta_max = t.eta_max;
    s.n_up = t.n_up;
    s.n_down = t.n_down;
    s.blend = t.blend;
    s.tensor = t.tensor;
    return s;
}

/// Supplies a separable rung's weights: f_m(rhobar) and its derivatives.
///
/// ── why an interface and not the table itself ───────────────────────────────
/// The coefficient table needs the model that produced the basis, and that model lives
/// in an adapter -- `cdft` core must not depend on which closures happen to separate.
/// So the core holds this, and an adapter implements it.  A model that cannot separate
/// simply never produces one and the ladder rung runs as before; see
/// `BulkModel::separable_basis`, which declines by default.
///
/// The layout is FLAT over (pair, basis function) and must match the order of
/// `Backends::wda_tables` entry for entry -- the rung carries one weight per table and
/// pairs them by index. A mismatch there is silent and wrong, so whoever builds the
/// tables must build them from the same enumeration that fills these.
class SeparableWeights {
public:
    virtual ~SeparableWeights() = default;
    /// How many (pair, basis function) entries -- the length of `lam`.
    virtual std::size_t size() const = 0;
    /// f_m at `rhobar`, with the interpolant's OWN gradient and Hessian.
    ///
    /// `lam` is size() long; `dlam` that times ns; `d2lam` that times ns*ns.  Either
    /// derivative may be null. Analytic providers return the scalar's own
    /// derivatives. A legacy recovery adapter may return a raw boundary jet;
    /// it must override eval_scalar() for use by the Functional.
    virtual void eval(const double* rhobar, double* lam,
                      double* dlam, double* d2lam) const = 0;
    /// Jet of the scalar consumed by Functional. Bounded adapters may retain
    /// a legacy raw boundary jet in eval(), and override this composite query.
    virtual void eval_scalar(const double* rhobar, double* lam,
                             double* dlam, double* d2lam) const {
        eval(rhobar, lam, dlam, d2lam);
    }
    virtual bool has_scalar_faces() const { return false; }
    /// Conservative certified ordinary derivative order (0..2), without
    /// publishing query history. Returning 0 does not prove nonsmoothness.
    virtual int scalar_derivative_order(const double* rhobar) const {
        (void)rhobar;
        return 2;
    }
    /// Same certificate on a restricted coordinate subspace. A false entry
    /// means that coordinate is constant throughout the admitted neighborhood.
    virtual int scalar_derivative_order_on_axes(const double* rhobar, const bool* varying) const {
        (void)varying;
        return scalar_derivative_order(rhobar);
    }
    virtual SeparableBoxCoverage box_coverage() const { return {}; }
    /// ... and the THIRD derivatives, `d3lam` size() * ns^3 at ((t ns + a) ns + b) ns + c.  Returns false when this
    /// provider cannot give them (the default).  Needed only by kCompressSmth_ModelAllRho_dSmthSet's stationary gauge on a MIXTURE's ray bulk,
    /// whose Hessian carries f''' of the ray free energy; lam / dlam / d2lam must be the same as eval's.
    virtual bool eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const {
        (void)rhobar, (void)lam, (void)dlam, (void)d2lam, (void)d3lam;
        return false;
    }
    /// Largest successful-query distance outside the tabulated box, in axis
    /// units; 0 for a provider without a box. Recovery remains observable.
    virtual double excursion() const { return 0.0; }
    /// kCompressSmth_ModelAllRho_dSmthSet only: the two RAY integrals of every weight at the density vector `s`,
    ///     Lam[t] = Int_0^1 lambda_t(tau s) dtau,   F[t] = Int_0^1 (1 - tau) lambda_t(tau s) dtau
    /// -- what the rung's free energy f(s) and its linear coefficients are built from -- and their
    /// DERIVATIVES in s, which a mixture needs (see the ray mode in `Backends::wda_exact_ray`):
    ///     dLam[t ns + c]  = Int tau d_c lambda_t(tau s) dtau,  dF likewise with (1 - tau) tau
    ///     d2Lam[(t ns + c) ns + e] = Int tau^2 d_c d_e lambda_t dtau,  d2F likewise
    /// Any derivative pointer may be null.  The default is Gauss-Legendre through `eval`
    /// (`wda_exact_ray_integrals`, 24 nodes); a provider with closed-form antiderivatives may
    /// override it, and the Functional checks whichever is used against the derivative identities
    /// it must satisfy (WdaExactReport::ray_identity).
    virtual void ray_integrals(const double* s, int n_species, double* Lam, double* F,
                               double* dLam = nullptr, double* dF = nullptr,
                               double* d2Lam = nullptr, double* d2F = nullptr) const;
    /// The points tau in (0, 1) where lambda_t(tau s) is not smooth (a piecewise weight's knots), ascending; the
    /// Gauss rules below (`wda_exact_ray_integrals`, `wda_exact_ray_d3F`) integrate piece by piece between them,
    /// since one rule across a knot converges only algebraically.  Empty (the default) for an analytic weight.
    virtual void ray_breaks(const double* s, int n_species, std::vector<double>& tau) const {
        (void)s, (void)n_species;
        tau.clear();
    }
    /// What the piecewise rule for d3F (`wda_exact_ray_d3F`) cannot see: where a weight is only C1 at its knots,
    /// lambda'' JUMPS there and lambda''' carries an impulse.  Along the ray it adds, to every (a, b, c),
    ///   d3F_t += (1 - tau_k) tau_k^3 [lambda_t''](k) / |d(tau-coordinate)|, the ray crossing knot k at tau_k < 1.
    /// The default adds nothing (an analytic weight); LadderRayWeights (Hermite blend) adds its own (2026-11-28: without
    /// it, F''' of the ladder was wrong by O(1) beyond the second knot, which only the one-species hkWDAfe-N reads).
    virtual void ray_third_impulses(const double* s, int n_species, double* d3F) const {
        (void)s, (void)n_species, (void)d3F;
    }
    /// Whether `ray_integrals` is a CLOSED FORM for `n_species` (perf_kwda 2026-11-26: the FMSA channel weights of a
    /// mixture, fmsa_frk::FiniteRankC1::ray_integrals).  The Functional then calls `ray_integrals` for every mixture
    /// cell instead of its own Gauss bands, and validates it at construction (WdaExactReport X5c).  A provider that
    /// can integrate in closed form must still fall back to the Gauss rule where it declines (a cell beyond its range).
    virtual bool closed_form_ray(int n_species) const { (void)n_species; return false; }
    /// F[t] and its s-derivatives to the third (d3F, T*ns^3, index ((t ns + a) ns + b) ns + c) and, if d4F is given, the
    /// fourth (T*ns^4), in CLOSED form, in one evaluation (2026-11-27: the mixture kWDAfe on kWDA_ray reads f_K''' and
    /// f_K'''' from them).  F, dF, d2F, d4F may be null.  False (outputs untouched) where the provider has no closed
    /// form or declines the cell; the caller then integrates numerically (wda_exact_ray_d3F) as before.
    virtual bool ray_F_high(const double* s, int n_species, double* F, double* dF, double* d2F, double* d3F,
                            double* d4F) const {
        (void)s, (void)n_species, (void)F, (void)dF, (void)d2F, (void)d3F, (void)d4F;
        return false;
    }
    /// The RAY BULK f(s) = Sum_t F_t(s) s.m_t.s with the tables' moments `mom` (size() * ns^2) REDUCED once
    /// (2026-11-27; fmsa_frk::FiniteRankC1::make_ray_bulk): afterwards ray_bulk() evaluates f and its partials to the
    /// fourth without any per-table work.  False where the provider has no such closed form.
    virtual bool prepare_ray_bulk(int n_species, const double* mom) {
        (void)n_species, (void)mom;
        return false;
    }
    /// f, g (ns), H (ns^2), T3 (ns^3), Q4 (ns^4, the full fourth) of the prepared ray bulk; any may be null.  False
    /// (outputs untouched) when not prepared or where the closed form declines the cell.
    virtual bool ray_bulk(const double* s, int n_species, double* f, double* g, double* H, double* T3, double* Q4) const {
        (void)s, (void)n_species, (void)f, (void)g, (void)H, (void)T3, (void)Q4;
        return false;
    }
    /// Turns the closed form off (the provider then integrates by the 24-node rule, the rule before 2026-11-26, bit for
    /// bit): Backends::wda_exact_ray_closed, mof --ray-nodes-fixed, or a failed construction-time validation.
    void set_closed_form_ray(bool on) const { closed_ray_on_ = on; }

protected:
    mutable bool closed_ray_on_ = true;
};

/// Gauss-Legendre on tau in [0, 1] with `nodes` points (on every piece between `ray_breaks`): the default `ray_integrals`.  Exposed so a
/// test can measure the rule against a finer one.  Analytic integrands (closed-form weights,
/// singular only at packing 1) converge geometrically; 24 nodes reach machine precision for
/// packings well past 0.6.
void wda_exact_ray_integrals(const SeparableWeights& w, int n_species, const double* s, int nodes,
                             double* Lam, double* F, double* dLam = nullptr, double* dF = nullptr,
                             double* d2Lam = nullptr, double* d2F = nullptr);
/// d3F[((t ns + a) ns + b) ns + c] = Int_0^1 (1 - tau) tau^3 d_a d_b d_c lambda_t(tau s) dtau, by the same Gauss rule;
/// false if the weights have no eval3.  The ray bulk's stationary gauge needs it in the Hessian.
bool wda_exact_ray_d3F(const SeparableWeights& w, int n_species, const double* s, int nodes, double* d3F);

/// What was actually BUILT, so a run can report it rather than imply it.
struct WdaLadder {
    std::vector<double> scales;   ///< kept, ascending, in units of rho_b
    std::vector<double> nodes;    ///< kept, TOTAL density
    /// Per-species node lists when `tensor` was asked for; empty for a path.
    /// Node m has species-i index (m / stride_i) % axes[i].size() with species
    /// 0 varying FASTEST -- the order `wda_weights` indexes corners in.
    std::vector<std::vector<double>> axes;
    /// kept x n_species, row-major: the density vector each node was built at.
    /// Carried rather than recomputed by every caller, because the composition
    /// is no longer "scale times the bulk" once the path bends.
    std::vector<double> node_rho;
    bool bent = false;            ///< an upper_ray was supplied and used
    int    requested = 0;         ///< how many were asked for
    bool   truncated = false;     ///< node-count limit or a model-served prefix
    double eta_top = 0.0;         ///< packing fraction at the top kept node
    double eta_bulk = 0.0;
    bool   eta_bound = false;     ///< true if eta_max set the ceiling, not scale_max
    std::string why;              ///< the model's reason, when truncated
    /// Non-empty when the table is a cell-RDA window: its centre and half-width
    /// per species, as built -- what `cell_rda_state` measures the state against.
    std::vector<double> window_centre, window_halfwidth;
    int    kept() const { return static_cast<int>(nodes.size()); }
    /// Top node in units of the bulk.  1.0 means the blend cannot interpolate
    /// ABOVE the bulk at all -- every enhanced cell clamps.
    double top_scale() const { return scales.empty() ? 0.0 : scales.back(); }

    /// One line, for a run to print.  A member rather than a helper in each
    /// app, so the two geometries cannot describe the same ladder differently.
    std::string summary() const;
};

/// Build the ladder, ask the model, and truncate to what it can serve.
///
/// Throws when the survivors cannot carry the rung:
///   - fewer than two nodes: the blend interpolates between neighbours and
///     there are none;
///   - the top node below rho_b: the bulk itself is outside the table, so the
///     uniform limit -- the one thing this functional guarantees exactly --
///     would be extrapolated.  A run whose own reservoir is unreachable is not
///     a run with a coarse ladder, it is a run in the wrong phase diagram.
///
/// Everything between those two is allowed and REPORTED, because a ladder that
/// stops at a spinodal is telling the truth about the fluid.
WdaLadder build_wda_ladder(const BulkModel& model,
                           const WdaLadderSpec& spec = WdaLadderSpec{});

/// The choice a single-point rung makes -- see cdft/rda_amplitude.hpp for the rules themselves.
struct RdaKernelSpec {
    std::vector<double> reference;          ///< density the kernel's SHAPE is read at, per species; empty = reservoir
    RdaTarget rule = RdaTarget::kNone;      ///< which rule sets the k = 0 target (kNone: the kernel's own value)
    RdaForm form = RdaForm::kAdd;           ///< how the kernel is brought to it
    std::vector<double> span_lo, span_hi;   ///< kSpan only: the two ends, per species
    double scale = 1.0, add = 0.0;          ///< a UNIFORM factor / additive coefficient on top, for scans
    /// The additive coefficient PER PAIR (ns x ns, row-major, symmetric), for the long-range correction,
    /// whose size is not uniform across pairs.  Empty = use the uniform `add`; giving both is refused
    /// rather than composed, because "0.016 everywhere plus 0.002 on one pair" is not a request anyone
    /// means to make and silently summing them would read as either one.
    std::vector<double> add_pairs;
    bool is_default() const {
        return reference.empty() && rule == RdaTarget::kNone && scale == 1.0 && add == 0.0 && add_pairs.empty();
    }
};

/// The cubic numerator of the vector-form FMT Phi,
///
///     Phi = -n0 ln(1-n3) + (n1 n2 - nv1.nv2) A(n3) + N phi(n3).
///
/// kStandard is Rosenfeld's N = n2^3 - 3 n2 |nv2|^2 (what every flavour has always
/// used).  kRslt is Rosenfeld-Schmidt-Loewen-Tarazona's q = 3 form,
///
///     N = n2^3 (1 - xi^2)^3,   xi = |nv2| / n2,
///
/// with the ZERO EXTENSION outside the cone.  The real-valued extension defined by
/// N = (n2^2 - |nv2|^2)^3 / n2^3 for n2 > |nv2|, and N = 0 otherwise, is C^2, including
/// the apex: inside the cone its derivatives of orders j = 0, 1, 2 are O(n2^(3-j)), and
/// they match the zero jets at the boundary.  This is a property of the specified real
/// function, not a certification of floating-point evaluation; it is not C^3 (along
/// nv2 = 0 it is max(n2, 0)^3), and it says nothing about the smoothness of the whole
/// FMT (n3 pole, series switches) or of the program.  The flavour's
/// A(n3) and phi(n3) are kept, so the bulk (xi = 0) is the flavour's bulk exactly.
/// The literal RSLT FMT term is non-negative in exact arithmetic UNDER ALL OF: rho >= 0;
/// per species K0..K3 >= 0, |Kv1| <= K1 and |Kv2| <= K2 (FmtQuadrature::kCellIntegrated
/// gives these in exact arithmetic), hence n0..n3 >= 0 and n1 n2 >= nv1.nv2; 0 <= n3 < 1;
/// and the flavour's A(n3), phi(n3) >= 0 on [0, 1).  Then each of its three terms is
/// >= 0.  That is all it is claimed to do -- not a lower bound or a minimum of the full
/// Omega (research/positive_weight/, Codex scope reviews 2026-10-28).  In exact real
/// arithmetic the guard below evaluates precisely the C^2 function above; the
/// floating-point code is a numerical evaluation of it.  It is not optional: an FFT
/// convolution meets the cone only approximately, and far from the support leaves
/// n2 ~ 1e-33 beside |nv2| ~ 1e-16, where the unguarded n2^3 (1 - xi^2)^3 is an O(1)
/// negative number.  Truncating the cubic numerator does not make the other two terms
/// non-negative where the cone or the scalar signs are broken.
enum class FmtCubic { kStandard, kRslt };

/// "standard" / "rslt".
const char* name(FmtCubic c);

class Functional {
public:
    /// Replace every ladder convolution by its k = 0 moment -- the kernel enters
    /// through its integral only, so the non-local term collapses to a LOCAL
    /// quadratic form 1/2 K(rhobar) delta^2 whose coefficient still follows the
    /// weighted density.
    ///
    /// ⚠ This removes the tail's damping at large k.  `kMfDeltaW_NoKernel_NoQuad` -- the same
    /// substitution applied to the mean field -- has a uniform bulk that is a
    /// SADDLE for that reason, and its solve is expected to fail.  Whether the
    /// smoothed free-energy residual beside it is enough to restore a minimum is
    /// exactly the open question this switch exists to answer; it is not known in
    /// advance, and a failure here IS the result.
    /// Put the weight's sphere at radius `lambda * d` instead of at one of the
    /// two fixed radii.  lambda = 1/2 is TailWeight::kSphere and lambda = 1 is
    /// kSphereDiameter, reproduced to rounding (SA-5), so this is a continuous
    /// extension of the existing choice rather than a replacement for it.
    /// Negative (the default) leaves the fixed radii in charge.
    /// ⚠ RETURNS WHETHER THE RADIUS WILL ACTUALLY BE HONOURED, and the caller must
    /// print on THAT and not on the fact that it asked.  A weight without a radius
    /// builds rhobar through smooth_state(), which never reads tail_radius_scale_ --
    /// it is read in exactly two lines of functional.cpp, both inside smooth().  So
    /// setting a radius on one of those is a SILENT NO-OP.  Until 2026-09-22 both
    /// apps announced the override regardless, which is the one place a reader checks
    /// when they doubt a flag: the header did not omit information, it asserted
    /// something false.  Measured then, one build, radius 1.0 vs 2.0: the packing
    /// weights BIT-IDENTICAL, the sphere at d moving by 3.4 sigma.  A banner must
    /// report what was APPLIED.
    ///
    /// ⚠⚠ THIS ASKS `weight_has_radius`, AND THE COMPILER IS WHY.  It used to read
    /// `!weight_is_nonlinear()`, which was right only because every weight then
    /// existing that was linear in rho also had a radius.  kStretched is linear and
    /// has NO radius -- its width is (sigma, p) -- so on the old spelling this would
    /// have started returning `true` for it the moment it left the kTarazona slot,
    /// i.e. the banner would have begun announcing an override that does not happen.
    /// The very defect this return value was added to prevent, re-created by moving
    /// an unrelated enum value.  The build broke on the rename and that is the only
    /// reason it was noticed.
    bool set_tail_radius_scale(double lambda) {
        if (fewda2_ && lambda > 0.0 && lambda != 1.0)
            throw std::invalid_argument("cdft::Functional: kModelWtd2_Pot_dRho_ResMf's tail weight is the m channel's "
                                        "sphere of radius d_i; another radius would split the two");
        tail_radius_scale_ = lambda;
        return cdft::weight_has_radius(tail_weight_);
    }

    /// Build the sphere weight's kernel from cell integrals (FmtWeights3D::sphere_average_cell,
    /// research/cDFT_WDA_weight) instead of the analytic spectrum, at the radius smooth()
    /// would use anyway: tail_radius_scale_ when set, else 1/2 (kSphere) or 1 (kSphereDiameter).
    /// Off by default, and off means smooth() takes exactly the path it took before.
    /// RETURNS WHETHER IT WILL BE HONOURED, for the same reason as set_tail_radius_scale:
    /// only a weight with a radius reaches the sphere branch of smooth().
    bool set_tail_sphere_cell(bool on) {
        tail_sphere_cell_ = on;
        if (fewda2_) fewda2_->set_m_cell(on);   // the m channel stays on the tail weight's discretisation
        return cdft::weight_has_radius(tail_weight_);
    }
    bool tail_sphere_cell() const { return tail_sphere_cell_; }
    TailWeight tail_weight() const { return tail_weight_; }
    /// smooth() itself, for gates (test_fft3d TW3D-7): which kernel the switch reaches.
    void smooth_for_gate(const Field& x, const Boundary& b, Field& out) const { smooth(x, b, out); }

    void set_kernel_local(bool on) { kernel_local_ = on; }

    /// Which cubic numerator the VECTOR form's Phi uses -- see FmtCubic.  Throws for
    /// kRslt unless the weight backend is in the vector form (the scalar forms have no
    /// |nv2| to put in the cone).  The bulk and the reservoir are untouched by the
    /// switch: the two numerators differ by 3 q^2/n2 - q^3/n2^3 (q = |nv2|^2), so they
    /// have the same value, first and second derivatives at a positive uniform state
    /// (they differ from the fourth order on), and nothing the constructor derived from
    /// the bulk has to be redone.
    void set_fmt_cubic(FmtCubic cubic);
    FmtCubic fmt_cubic() const { return fmt_cubic_; }

    /// TA035's structure, as an OPT-IN (research/fmt_unified_barrier): every FMT prefactor is read at
    /// min(n3, cap) -- so its n3-derivatives vanish past the cap -- while the n3 wall reads the RAW n3
    /// and is continued past the cap by its fourth-order Taylor polynomial (C^4 at the join; the whole
    /// objective is in general only C^0 there).  For the rungs whose tail is a FIXED quadratic form the
    /// discrete Omega is then bounded below and coercive without the domain n3 < 1 (theory repository
    /// prttt26/cDFT_theoretical_verification d2ae674, CDFT.fmt_unified_bounded_below), and `in_domain`
    /// stops rejecting n3 >= 1 -- such a state is legal but not physical, and the apps report it.
    /// 0 = off: the default, under which every path evaluates exactly what it did before.
    /// Throws, naming the reason, for: cap outside (0, 1); the wall off (stiffness 0); a scalar FMT form;
    /// a rung whose tail is not a fixed quadratic form; a reservoir whose own n3 is already >= cap.
    /// Enabling also requires finite wall parameters and a representable positive
    /// exponential at the join. The uniform reservoir (without exclusion masks,
    /// with reservoir values on both exterior sides) must lie strictly below cap.
    /// The sampled n3 reservoir/exterior fields must preserve grid metadata and
    /// size and be finite. All frozen n3 column sums must be finite and positive;
    /// the fixed exterior total must be finite and nonnegative. These sampled
    /// checks do not establish a black-box backend's affine or adjoint laws.
    void set_fmt_n3_cap(double cap);
    double fmt_n3_cap() const { return fmt_n3_cap_; }
    /// The tail rungs `set_fmt_n3_cap` accepts: a fixed quadratic form in rho (or no tail).
    static bool fmt_n3_cap_allows(TailTreatment rung);

    /// The REGION the cell rungs (cRDA / scRDA) average over: chi(cell) in {0, 1}, one entry per grid cell.
    ///
    ///     V = Int chi ,   sigma_s = N_s / V ,   d_s = rho_s - sigma_s chi ,   Phi_m = Int d (K^m * d)
    ///
    /// Empty (the default) is chi = 1: the whole computational box, which is what a periodic crystal's cell IS.
    /// A slit's box also holds the wall slab that severs the periodic wrap, so without a region the "cell
    /// average" is an average over slab and pore together and moves with the slab's thickness (gate G1 / N2 of
    /// research/open_region_rda).  With chi = the pore the reference is the slit's own mean density.
    ///
    /// What changes: dPhi/drho_s(r) = 2 [A_s(r) - <chi, A_s>/V] (the constant vanishes for chi = 1, where
    /// Int K*d = M Int d = 0), and Phi's Hessian is 2 P^T K P with P v = v - chi <1, v>/V.  N_s stays the
    /// integral over the WHOLE box: density outside chi is fluid too, it is only not part of the reference.
    /// Throws on a rung that has no cell scalar, on a wrong size, on an entry that is not 0 or 1, or on an empty region.
    void set_cell_region(const std::vector<char>& chi);
    bool has_cell_region() const { return !cell_mask_.empty(); }

    /// `bc` selects periodic (a bulk box: every convolution is complete and a
    /// uniform fluid is EXACTLY stationary) or a fixed exterior (a wall: the
    /// exterior is pinned, and stationarity then holds only away from the
    /// edges -- see Boundary).
    /// `beta_v_cut` excludes cells where the external potential is so large
    /// that no representable density can sit there.  A soft wall diverges at
    /// contact, and exp(-beta V) underflows to EXACTLY zero around beta V ~ 745
    /// -- such a cell is not nearly empty, it is unrepresentable, and the
    /// solver's positivity requirement fails on it forever.  The default 200 is
    /// a Boltzmann factor of 1e-87: far below any density that could matter,
    /// and far above the underflow limit.
    ///
    /// One rule, in one place, and `n_cut_cells()` reports how many cells it
    /// removed.  The prototype had a wall potential capped at 4*eps*1e12 AND a
    /// separate `if (vext < 200)` in the gradient -- two magic numbers doing
    /// the job of one exclusion mask, neither of them reported.
    ///
    /// `ladder` is only read by the kMfBulk_ModelWtd_dBulk rungs, and it is a struct rather
    /// than three more doubles precisely because this list already ends in four
    /// defaulted parameters -- a typed trailing argument cannot be silently
    /// swapped with the one before it.
    Functional(const Grid1DPlanar& grid, const BulkModel& model,
               const ExternalPotential& vext, FmtFlavour flavour, double r_cut,
               Boundary::Kind bc = Boundary::Kind::kPeriodic,
               double beta_v_cut = 200.0,
               TailTreatment tail = TailTreatment::kMfPotW_NoKernel_NoQuad,
               TailWeight tail_weight = TailWeight::kSphere,
               WdaLadderSpec ladder = WdaLadderSpec{},
               double n3_wall_threshold = 0.7,
               double n3_wall_stiffness = 0.0,
               RdaKernelSpec rda = RdaKernelSpec{},
               double mf_scale = 1.0);
    /// `mf_scale`: s = T / T_mf, the mean-field temperature knob (slit `tstarmf`; research/cDFT_WDA_weight/
    /// data/h8_overads/MF_PREREG.md).  kModelWtd_Pot_dRho_ResMf only -- every other rung given s != 1 throws.
    /// That rung's tail is  1/2 rho K rho + Int [f(rhobar) - 1/2 rhobar M rhobar]  with K and M = Sum K both from
    /// tail_; s multiplies tail_, so it scales the non-local term AND its M subtraction together, i.e. the
    /// difference Q[rho] that vanishes on every uniform state.  f, the RDA kernel and the reservoir's
    /// thermodynamics (mu, P) are untouched in exact arithmetic.  s = 1 builds no wrapper at all, so the default
    /// is bit-identical to the functional without the knob.  Gate: test_mf_temperature.
    double mf_scale() const { return mf_scale_; }
    /// `rda`: how a SINGLE-POINT rung's kernel is chosen -- the one thing such a rung can choose
    /// (research/open_region_rda/SINGLE_POINT.md).  Default-constructed it is the model's kernel at the reservoir,
    /// which is every result before 2026-09-20.  Any number of species.  Read by the bulk-kernel rungs only
    /// (uses_bulk_kernel); any other rung given a non-default one throws, because there it would be accepted and ignored.
    /// The rung's own bulk limit does not move with it: at the uniform state drho = 0 and the quadratic form is
    /// silent, so mu and P are untouched and a scan of any field here changes one factor.
    const RdaAmplitude& rda_amplitude_report() const { return rda_report_; }

    /// The k = 0 value of the single-point kernel this functional ACTUALLY convolves with -- after the rule,
    /// the scale and the additive coefficient.  The report above says what the rule asked for; this says what
    /// the backend ended up holding, which is what a gate on the amplitude has to read.
    double rda_tail_moment(int i, int j) const { return rda_tail_ ? rda_tail_->moment(i, j) : 0.0; }
    /// ── the packing wall ────────────────────────────────────────────────
    ///
    ///     Phi -> Phi + exp( n3_wall_stiffness * (n3 - n3_wall_threshold) )
    ///
    /// OFF by default (stiffness 0).  It has to stay a CHOICE, because it is a
    /// term of the model and not a numerical guard: it enters the free energy
    /// and its n3 derivative together, so it moves betaOmega and the uptake,
    /// not merely the iteration count.  Anything using it must say so.
    ///
    /// It exists because the archived GPU code carries exactly this, at
    /// threshold 0.7 and stiffness 80, and its paper (Zhou & Wu, JCP 153,
    /// 074101) does not mention it -- Eq. (7) there is plain White-Bear I and
    /// stops.  Measured: removing it and recompiling makes the high-pressure
    /// half of that study's isotherm stop converging (cg_descent 0 -> 11 at 46
    /// bar, CO2 down 12.2%).  Reproducing that work therefore needs the term
    /// available; presenting it as this engine's own physics would not be
    /// honest, hence off by default.
    ///
    /// Parameters, not the two literals, because neither number is derived
    /// from anything: 0.7 sits between random close packing (0.64) and FCC
    /// (0.7405), and 80 sets how abruptly it bites.  Hardcoding them would
    /// repeat the prototype's mistake at a new address.
    ///
    /// NOT the input format's `N3_cutoff`.  That field is 0.99 -- the same
    /// number as the prototype's hardcoded n3 -> min(n3, 0.99) CLAMP, a
    /// different mechanism -- and the prototype's reader never reads it.
    ///
    /// It must be known at CONSTRUCTION: the bulk free energy is evaluated
    /// there, so a setter would leave f_bulk_ describing a different
    /// functional from the one the profile is solved with.


    /// Everything a Functional needs that depends on the geometry.
    ///
    /// A struct rather than five more constructor parameters: `kMfBulk_ModelWtd_dBulk`
    /// needs a whole TABLE of kernels plus the reference densities they were
    /// built at, and threading those through a positional argument list that
    /// already ends in three defaulted parameters is how a call site ends up
    /// silently passing the wrong thing.
    struct Backends {
        std::unique_ptr<WeightBackend> weights;   ///< required
        std::unique_ptr<TailBackend>   tail;      ///< required: the potential kernel
        std::unique_ptr<TailBackend>   rda_tail;  ///< kMfBulk_ModelBulk_dBulk only
        /// The density `rda_tail`'s kernel SHAPE was read at, per species; empty = the reservoir.  Only
        /// kModelBulk_ModelBulk_dBulk reads it: it expands the model's f about this density (RDA(rho_r)),
        /// and it cannot recover the point from a backend that has already been built.
        std::vector<double>            rda_reference;
        /// kMfBulk_ModelWtd_dBulk only: one kernel per reference density, and the TOTAL
        /// densities they were built at, ascending.  Both or neither.
        std::vector<std::unique_ptr<TailBackend>> wda_tables;
        /// ── the SEPARABLE path, when the model offers one ────────────────
        ///
        /// Present => `wda_tables` are single-pair BASIS functions rather than whole
        /// kernels at reference densities, and the weights come from here instead of
        /// from the ladder's blend.  Absent => the ladder, unchanged.  The engine core
        /// must not depend on which model can separate, so this is an interface the
        /// adapter implements; see `SeparableWeights`.
        std::unique_ptr<SeparableWeights> separable_weights;
        std::vector<double> wda_rho_nodes;
        /// How that ladder was arrived at, so the run can report it.  Optional:
        /// a caller that builds its own nodes may leave it empty.
        WdaLadder wda_ladder;
        WdaBlend  wda_blend = WdaBlend::kHermite;
        /// TailWeight::kTarazona only: the three DIAGONAL kernels w0, w1, w2 (in that order),
        /// built by the caller for its geometry (PolyKernel3D on a periodic 3D grid).
        std::vector<std::unique_ptr<TailBackend>> tarazona_weights;

        /// TailWeight::kTarazonaMatrix: one term per multi-index of the weight's density expansion
        /// W(rhobar) = Sum_alpha rhobar^alpha W^(alpha).  `alpha` holds the exponent of each species
        /// (nonnegative, length n_species, |alpha| <= 2 -- Tarazona's truncation), `w` the matrix kernel and `wT`
        /// its TRANSPOSE, which the adjoint needs and which is not the same backend unless the kernel
        /// matrix happens to be symmetric (the exact matrix weight's W_0 = V^-1 V-hat(k) is not).
        /// Leave `wT` null to declare the kernel symmetric. Construction tests a whole-field adjoint
        /// diagnostic; callers still owe the transpose law beyond those sampled fields.
        ///
        /// Required: exactly one alpha = 0 term with moment matrix I (a uniform fluid must come back
        /// unchanged), and moment ZERO for every higher term (otherwise rhobar != rho in the bulk and
        /// the reservoir stops being stationary). Both are checked at construction. Moments and
        /// diagnostic convolution fields must be finite, and fields must preserve the input size.
        struct MatrixWeightTerm {
            std::vector<int> alpha;
            std::unique_ptr<TailBackend> w, wT;
        };
        std::vector<MatrixWeightTerm> tarazona_matrix;

        /// TailTreatment::kRayWtd_NoKernel_NoQuad: an optional ANTISYMMETRIC gauge G (ns x ns, row-major) added to psi,
        ///     psi_l(s) -> psi_l(s) + Sum_b G_lb s_b.
        /// It leaves the bulk untouched -- Sum_l rho_l G_lb rho_b = 0 by antisymmetry -- so the reservoir,
        /// f_tail and every uniform limit are unchanged, and it changes the functional only where
        /// rhobar != rho.  It is the freedom the mixture weight is SOLVED WITH: the exact matrix weight's
        /// coefficients blow up at g = 0 for near-additive diameters (V is nearly rank one) and the study's
        /// `sat` rule, g = (lambda_max(V)/2) min(2|dsigma|/sigma-bar, 1/2), is what keeps them bounded.
        /// A weight built at one gauge and run at another is not that weight, so this is part of the
        /// weight's definition rather than a knob.  Empty means G = 0; antisymmetry is checked.
        std::vector<double> wda_ca_gauge;

        /// TailTreatment::kRayWtd_NoKernel_NoQuad: take psi from the RUNG'S OWN TABLES rather than from the model's
        /// beta_f_tail -- the COMPRESSIBILITY route of the tail kernel,
        ///     K0(rho) = Sum_t lambda_t(rho) m_t,   f(rho) = Int_0^1 (1-tau) rho.K0(tau rho).rho dtau,
        ///     psi_l(s) = Int_0^1 d_l f(t s) dt.
        /// The weight constructions solve their equations with exactly this psi (its Hessian is what
        /// -c-hat(0) has to be), so a weight built that way and a psi taken from the model's own
        /// (energy-route) f_tail are not the same functional -- for FMSA the two differ by the whole
        /// route gap.  Needs `wda_tables` and `separable_weights`, i.e. the same finite-rank tables the
        /// kernel rungs use; with them the reservoir is the tail's compressibility free energy.
        ///
        /// ⚠ For a MIXTURE whose K0 is not a Hessian field this f is the RAY choice (see
        /// Backends::wda_exact_ray): exact in the dilation channel, off by the X3 violation in the
        /// composition one, which is the floor the weight cannot reach past either.
        bool wda_ca_psi_from_tables = false;

        /// kCompressSmth_ModelAllRho_dSmthSet, MIXTURES: run the RAY approximation instead of refusing.  OFF by default.
        ///
        /// The rung's free energy is the ray integral f(rho) = Int_0^1 (1-tau) rho.K0(tau rho).rho dtau
        /// and its linear coefficients L_t = 1/2 Lambda_t s are the same integral of lambda_t.  That
        /// is a CHOICE of integration path, and it always exists -- so for a mixture whose K0 is not
        /// a Hessian field (X3, which FMSA's is not) the functional is still well defined:
        ///
        ///   exact    the bulk free energy, hence one reservoir, mu and betaP, Gibbs-Duhem consistent;
        ///            the DILATION channel d2/dtau2 f(tau rho) = rho.K0(tau rho).rho, i.e. the standard
        ///            mixture compressibility equation at fixed composition (measured <= 2e-15);
        ///            a pure fluid and a binary of IDENTICAL species (1e-14).
        ///   NOT      the composition channel: grad grad f != K0 by the X3 violation, and the response
        ///            at finite k carries it too.  Measured on S(k) (research/wda_exact_mixture,
        ///            `ray_probe`): CO2/CH4-like at T* = 1.5, S_cc(0) 2e-4..2e-2 and max_k |dS|/|S|
        ///            <= 2e-2; a diameter ratio of 1.3 up to 0.27, and up to 0.54 at T* = 1 near an
        ///            instability, where a small error in the inverse matrix is amplified.
        ///
        /// So this is an APPROXIMATION with a named error, opt-in and reported (WdaExactReport::
        /// ray_mode, compressibility, construction), not a second exact rung.  No path can do better:
        /// X3 failing means no functional of any form reproduces the model's c^(2) at every composition.
        bool wda_exact_ray = false;

        /// kCompressSmth_ModelAllRho_dSmthSet, MIXTURES: the N0-MINIMISED bulk instead of refusing.  OFF by default; excludes
        /// `wda_exact_ray` (research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md §4.B).
        ///
        /// The ray construction with ONE change: its bulk free energy F_t s.m_t.s is replaced by the
        /// least-squares Hessian projection of K0 (cdft::HessianProjection), fitted at construction on
        /// eta <= eta_max.  G and L_t stay the ray's (at finite k the choice G = grad f / 2 measured the same).
        ///
        ///   gained   the k = 0 error ||D^1/2 (grad grad f - K0) D^1/2|| is the smallest ANY functional has
        ///            in that norm on that domain: 1.3-2.2x below the ray's for the binaries measured, and
        ///            S_cc(0) 2-6x better in most of them;
        ///   lost     every pointwise exactness the ray has -- the dilation channel (0.5-3 %), the
        ///            pure-fluid axes -- and the optimum depends on eta_max.  Beyond eta_max the polynomial
        ///            extrapolates: `wda_exact_projection_excursion()` reports how far the solve went.
        ///
        /// Bulk gauge: f(0) = 0, grad f(0) = 0 (the ideal gas), so mu_tail vanishes at infinite dilution.
        struct WdaExactN0Min {
            bool on = false;
            HessianProjection::Options fit;
        };
        WdaExactN0Min wda_exact_n0min;

        /// kCompressSmth_ModelAllRho_dSmthSet, MIXTURES with an analytic weight provider: the ray integrals' Gauss node
        /// count chosen per cell from its packing band, each band validated at construction on the run's own weights
        /// against 48 nodes (WdaExactReport X5b).  ON by default; off = 24 nodes in every cell, the rule before
        /// 2026-11-25 (perf_kwda), bit for bit.  Agrees with it to rounding (validated <= 1e-13 per band).
        bool wda_exact_ray_bands = true;
        /// kCompressSmth_ModelAllRho_dSmthSet, MIXTURES: the weight provider's CLOSED-FORM ray integrals where it has
        /// them (SeparableWeights::closed_form_ray; the FMSA channel weights), validated at construction against 48
        /// nodes (WdaExactReport X5c).  ON by default; off = the provider's 24-node rule.  mof --ray-nodes-fixed turns
        /// this and `wda_exact_ray_bands` off, reproducing the rule before 2026-11-25 bit for bit.
        bool wda_exact_ray_closed = true;

        /// kCompressSmth_ModelAllRho_dSmthSet, BINARIES: one S(0) scalar held EXACT -- S_cc(0) or S_NN(0).  OFF by default; excludes
        /// `wda_exact_ray` and `wda_exact_n0min` (MIXTURE_WDA_VERSIONS.md §4.C for kScc, §4.F for kSnn).
        ///
        /// The N0-minimised projection with the chosen scalar held exact at every fit point (cdft::HessianProjection's
        /// constraint, Gauss-Newton to penalty `weight`).  S is read from THIS functional's own bulk: ideal +
        /// the chosen FMT flavour (+ the n3 wall) + the tail, so the target follows the hard-sphere functional.
        ///
        ///   gained   kSpinodal: the SPINODAL LOCUS itself, det a~ = 0 (the compressibility route's det M = 0):
        ///            both branches of it -- what the VLE and LLE spinodals are -- wherever they lie inside the
        ///            fit domain, at almost no cost to the N0 objective, since a curve is a measure-zero set of
        ///            conditions.  The S(0) scalars imply it; this asks for it alone.
        ///   gained   kScc: the concentration fluctuations S_cc(0) = x1 x2 / (d2 g/dx2)_P -- equivalently f's second
        ///            derivative along the iso-pressure direction -- and with them the demixing spinodal.
        ///            kSnn: the density fluctuations S_NN(0) = x^.a~^-1.x^, i.e. the k -> 0 scattering intensity and
        ///            the total compressibility INCLUDING the composition coupling (rho kT chi_T + delta^2 S_cc).
        ///            The remaining freedom (one condition leaves f non-unique) is spent on the N0 error.
        ///   lost     the dilation channel and the pure-fluid axes, as for the N0-minimised bulk; the OTHER S(0)
        ///            scalars are not held, and the N0 error sits above the plain projection's (1.6-2x at d 1.3)
        ///   refused  more than two species: the composition block of S(0) is then over-determined; and two
        ///            quantities at once (only one scalar per state is available -- §4.F)
        struct WdaExactS0 {
            bool on = false;
            HessianProjection::S0Quantity quantity = HessianProjection::S0Quantity::kScc;
            HessianProjection::S0Residual residual = HessianProjection::S0Residual::kAuto;
            /// kSpinodal only: how finely the target's locus is sampled (see HessianProjection::S0Constraint)
            int locus_rays = 48, locus_steps = 400;
            HessianProjection::Options fit;
            /// the constraint's final penalty; 0 = by the residual form (see HessianProjection::S0Constraint)
            double weight = 0.0;
        };
        WdaExactS0 wda_exact_s0;

        /// kCompressSmth_ModelAllRho_dSmthSet, MIXTURES with a projection bulk (wda_exact_n0min / wda_exact_s0): the STATIONARY gauge.
        ///
        ///   Phi = f(s) + G(s).u0 + Sum_t L_t(s).u_t + 1/2 Sum_t lambda_t u0.u_t,   G = grad f - 1/2 Sum_t Lambda_t m_t s
        ///
        /// instead of the ray's G = 1/2 Sum_t Lambda_t m_t s, so that dPhi/ds = grad f - G - Sum_t m_t L_t vanishes at
        /// every uniform state.  That is what a DENSITY-DEPENDENT weight needs (the only term it adds to the uniform
        /// second variation is dPhi/ds . D2S[v, v]), so with Tarazona's weights it is switched on by itself; this
        /// flag turns it on for a linear weight too, to compare.  The k = 0 response is unchanged (still grad grad f);
        /// finite k moves.  For one species the two gauges coincide identically.  On the RAY bulk the gauge's Hessian
        /// carries f''' of the ray free energy, so the weights must give third derivatives (SeparableWeights::eval3;
        /// the FMSA finite-rank weights do, through third-order jets) -- checked against their own d2lam.
        bool wda_exact_stationary_gauge = false;

        /// kModelSmth_ModelAllRho_dSmthSet (the completion with the model's bulk, short name kWDAfe since 2026-11-18):
        /// the route channel's SHAPE S, a fixed kernel diagonal in species with S(0) = 1 (moment 1 per species).
        /// Null means S = w * w (the tail weight applied twice; no table).  Read by no other rung.
        std::unique_ptr<TailBackend> refree_shape;
        /// kModelSmth_ModelAllRho_dSmthSet for a MIXTURE (user, 2026-11-27): the completion built ON kWDA, exactly as for
        /// one species -- kWDA (its wdaexact mixture bulk, `wda_exact_n0min` or `wda_exact_ray`; the per-species tail
        /// weight; the ray channels) plus Phi_R with df = f_E - f_kWDA, where f_kWDA is kWDA's OWN bulk (the same
        /// function wda_exact_bulk_kernel returns to kWDA), so kWDAfe = kWDA + Int Phi_R holds identically.  Needs
        /// `refree_shape`, ONE scalar shape S common to all species: Phi_R's uniform second variation is S(k) df'' only
        /// then (research/cDFT_WDA_weight/python/kwdafe_mix/phi_r_identity.py).  Off (the default) = the
        /// compatible-projection construction (common weight, projected channels), the mixture kWDAfe before 2026-11-27.
        bool refree_on_kwda = false;
        /// With refree_on_kwda, the EXPLICIT diagonal route shape (user 2026-11-29, NAMING.md §10 kWDAfe_n0min_Swwdiag /
        /// kWDAfe_ray_Swwdiag): S = diag(W_i * W_i), the per-species tail weight applied twice (refree_shape null), or a
        /// given shape that is diagonal with S_i(0) = 1 but may differ by species.  The common-shape check is skipped for
        /// this mode only; Phi_R's uniform second variation is then (S df'' + df'' S) / 2, symmetric but not positive by
        /// construction (Codex 20261129T0329Z), so its stability is checked on the paper's states, not assumed.
        bool refree_shape_diagonal = false;
        /// On kWDA_ray (refree_on_kwda + wda_exact_ray): read the ray f_K from the provider's REDUCED bulk
        /// (SeparableWeights::prepare_ray_bulk; 2026-11-27) where it has one; false = the table-by-table closed form
        /// (ray_F_high), kept for the comparison gate.  Same function, a different rounding.
        bool refree_ray_reduced = true;
        /// kModelWtd2_Pot_dRho_ResMf (feWDA2) only, and required there: the kappa shape, the projection options and
        /// the model's K0(rho).  Refused on every other rung (it would be accepted and ignored).
        std::shared_ptr<const FeWda2Setup> fewda2;
        /// kModelSmth_ModelAllRho_dSmthSet for a MIXTURE: the compatible projection's fit region (empty hi = the
        /// model's tail table box, Sum unbounded).  Read by no other rung.
        std::vector<double> refree_region_hi;
        double refree_region_total = 0.0;
        /// the refree mixture path on a 3D grid reads and builds spectral tables through this (refree_mixture.hpp)
        std::shared_ptr<const RefreeSpectral> refree_spectral;
    };

    /// Backends INJECTED rather than built from a grid.
    ///
    /// This is how a 3D calculation is assembled, and it has to be injection
    /// rather than a Grid3D overload: FmtWeights3D and TailConvolution3D live
    /// in the optional `cdft3d` target, and the core library must keep
    /// building and passing on a machine with no FFTW.  So the caller -- the
    /// translation unit that already knows about FFTW -- builds them.
    ///
    /// `rda_tail` may be null when the chosen rung does not need it; the rungs
    /// that do say so rather than dereferencing it.
    Functional(const Geometry& grid, const BulkModel& model,
               const ExternalPotential& vext, FmtFlavour flavour,
               Backends backends,
               Boundary::Kind bc = Boundary::Kind::kPeriodic,
               double beta_v_cut = 200.0,
               TailTreatment tail_treatment = TailTreatment::kMfPotW_NoKernel_NoQuad,
               TailWeight tail_weight = TailWeight::kSphere,
               double n3_wall_threshold = 0.7,
               double n3_wall_stiffness = 0.0);


    /// beta*Omega/A and its gradient. Uncertified separable faces throw
    /// domain_error before publishing the gradient or separable history.
    double value_and_gradient(const Field& rho, Field& grad) const;
    /// Same scalar implementation; also available at uncertified faces.
    double value(const Field& rho) const;

    /// The Euler-Lagrange map rho_i = exp(beta mu_i - beta V_i - c_i), whose
    /// fixed point is the solution.  Excluded cells come back exactly 0.
    void euler_lagrange_map(const Field& rho, Field& rho_new) const;

    /// max |delta(beta Omega)/delta rho| over the active cells -- the residual
    /// the solvers drive to zero. Active NaN dominates infinity; either signed
    /// infinity gives +infinity, and an empty active set gives zero. This
    /// gradient measurement does not certify that the objective is finite.
    double residual(const Field& rho) const;

    /// out = H v, where H is the Hessian d2(beta Omega)/d rho d rho at `rho`.
    ///
    ///     (H v)_i = v_i/rho_i                              ideal
    ///             + Sum_a w_a^i (*) [ Sum_b H^Phi_ab (w_b (*) v) ]   FMT
    ///             + Sum_j beta u_ij (*) v_j                mean field
    ///
    /// Computed matrix-free, and note what it reuses: the FMT part is the same
    /// forward weight convolution and the same adjoint the gradient already
    /// performs, and the mean-field part is the same kernel.  So a
    /// Hessian-vector product costs about one gradient evaluation -- which is
    /// what makes Newton affordable here.
    ///
    /// H is symmetric (it is a second derivative), so the inner solve can be CG
    /// rather than GMRES.  Pinned cells are excluded from both input and output.
    /// Direction projection precedes every convolution. Output may alias rho or v.
    void hessian_vector(const Field& rho, const Field& v, Field& out) const;

    /// Smallest eigenvalue of the DENSITY-SCALED Hessian D^(1/2) H D^(1/2),
    /// D = diag(rho), by Lanczos.
    ///
    /// Returns a Ritz estimate on the explored subspace. A positive estimate
    /// with a truncated budget does not exclude an unexplored negative mode.
    /// Early invariant-subspace breakdown restarts in an orthogonal direction;
    /// a budget at least the number of active variables spans the finite space,
    /// up to floating-point projection/conditioning errors. Exact positive
    /// definiteness of this finite Hessian implies a strict local minimum at a
    /// stationary point; a negative Rayleigh value rules out a local minimum.
    ///
    /// Requires a correctly sized field, finite positive active densities and
    /// a positive budget when any variable is active. Throws invalid_argument
    /// for shape/budget, domain_error for density/nonfinite action, and
    /// overflow_error for unrepresentable projection arithmetic. An empty
    /// active space returns zero (also for a nonpositive budget).
    ///
    /// ── which solvers that stops, and which it does NOT ────────────────
    /// Damped Picard has iteration-matrix eigenvalues 1 - alpha*lambda (the
    /// scaling below is what makes that exact), so lambda < 0 gives a
    /// multiplier > 1 for EVERY alpha > 0: Picard provably cannot converge
    /// there, and measured, it does not.
    ///
    /// Anderson and Newton can, and do.  Both are quasi-Newton methods on
    /// grad(Omega) = 0, and a saddle is a perfectly good root of that -- so
    /// they return one without complaint.  Measured at lambda_min = -1.4e-2:
    /// Picard fails outright, Anderson converges in 101 iterations.
    ///
    /// So "Anderson converged" is NOT evidence that the answer is a physical
    /// state.  That is precisely why this function exists, and why apps/slit
    /// prints it on every run.
    ///
    /// ── why the SCALED Hessian, and why that loses nothing ──────────────
    /// The raw Hessian carries the ideal term diag(1/rho), which beside a soft
    /// wall reaches ~1e40: Lanczos on an operator with that spread loses
    /// orthogonality completely and the tridiagonal it builds is noise (it
    /// returned -1e64 before this was scaled).  Scaling by D^(1/2) turns the
    /// ideal term into exactly the identity, so the operator is I + a bounded
    /// excess part.
    ///
    /// This is a congruence. D^(1/2) is nonsingular wherever rho > 0, so by
    /// Sylvester's law of inertia the SIGN of every eigenvalue is unchanged --
    /// the minimum-or-saddle verdict is identical.  And the scaled quantity is
    /// the more meaningful one anyway: in the bulk it is 1 - rho*chat(k), i.e.
    /// the inverse structure factor, whose vanishing IS the spinodal.
    ///
    /// ── what it CANNOT tell you ────────────────────────────────────────
    /// Whether the minimum is the GLOBAL one.  A metastable state (between
    /// binodal and spinodal) is locally convex and reports lambda_min > 0
    /// exactly like the stable phase.  Distinguishing them needs Omega compared
    /// between branches, not curvature at one of them.
    double min_hessian_eigenvalue(const Field& rho, int iterations = 60) const;

    /// A density-space estimate of the least-curvature direction and its Rayleigh quotient.
    ///
    /// A stationary point with lambda_min < 0 is a SADDLE, not an equilibrium
    /// state -- and a descent method that never asks will report it as one.
    /// Measured here: the archived recipe (packing wall + conjugate gradient +
    /// a cold start at every pressure) lands at lambda_min = -0.775 at 46.6 bar
    /// while Newton, which checks, refuses the same state.
    ///
    /// Given the direction, the escape is the standard one: step along +/-v,
    /// minimise again, keep whichever lowers Omega, and repeat until the
    /// curvature is non-negative.  What that terminates in is the answer worth
    /// having -- either a genuine minimum somewhere else, or a runaway, which
    /// says Omega has no minimiser at this reservoir and the state the archived
    /// code reports is bounded only by its own packing term.
    ///
    /// The shared restarted Lanczos projection estimates the smallest Ritz
    /// pair of A = D^(1/2) H D^(1/2). With v in A's space, out = D^(1/2) v,
    /// so sum_active(out[q]^2 / rho[q]) = 1; its Euclidean norm need not be one.
    /// The returned value is the Rayleigh curvature out^T H out in this metric.
    /// Blocked entries are exactly zero. For an empty active space both the
    /// direction and curvature are zero. A truncated budget may miss negative
    /// modes; a full active-dimension budget spans the finite operator up to
    /// projection and conditioning errors. Repeated minima may return any
    /// vector in their eigenspace; repeated calls at identical inputs agree.
    ///
    /// Domain/refusals match min_hessian_eigenvalue. Input and output may alias;
    /// on any exception the original output is unchanged. Storage is linear
    /// in field size times min(iterations, active dimension).
    double negative_curvature_direction(const Field& rho, Field& out,
                                        int iterations = 120) const;

    /// max n3 over the grid.  A profile with n3 >= 1 packs more than the
    /// available volume: Phi_FMT has a log(1-n3) and simply does not exist
    /// there.  A solver must be able to ASK before it commits to a trial step,
    /// rather than discovering it as a thrown exception halfway through an
    /// evaluation -- an Anderson extrapolation lands outside the domain
    /// routinely and that is not an error, just a step to reject.
    double max_packing(const Field& rho) const;
    /// How many cells have a raw packing fraction n3 >= x (a non-finite n3 counts).  For the report of
    /// `set_fmt_n3_cap`: past the cap the FMT is frozen, and a cell at raw n3 >= 1 is held only by the wall.
    std::size_t cells_with_packing_at_least(const Field& rho, double x) const;

    /// Is the functional DEFINED at `rho`?  What a solver must ask of a trial
    /// step before evaluating it.
    ///
    /// For every rung but the SC cell RDA this is exactly `max_packing(rho) < 1` -- the
    /// question all three solvers used to ask directly.  The SC cell RDA adds its own
    /// boundary: rhohat must exist below eta = 1 and the root must not have
    /// folded (dG/drhohat > 0), and a wild trial step can leave either.  That is
    /// a property of the functional, like n3 < 1, so it is answered here rather
    /// than by each solver catching an exception it would have to know about.
    bool in_domain(const Field& rho) const;

    // ── bulk quantities, all from this functional's own limit ────────────
    double bulk_mu(int i) const { return mu_[static_cast<std::size_t>(i)]; }
    /// `--mu-shift` (research/fewda_coreweight/PREREG_scvar.md): a constant per-species shift SUBTRACTED from beta mu_i
    /// in the solved equation -- the gradient, the Euler-Lagrange map and the -mu N term of the value the solver
    /// minimises.  The reservoir (bulk_mu, the bulk pressure) is untouched.  An empty vector switches it off, and off
    /// is the old arithmetic exactly (mu_solve returns mu_ itself, not mu_ - 0).  Throws on a wrong length or a
    /// non-finite entry.
    void set_mu_shift(const std::vector<double>& shift);
    const std::vector<double>& mu_shift() const { return mu_shift_; }
    /// kModelSmth_ModelAllRho_dSmthSet: out = S * f with the run's own route shape and boundary (diagnostic; the
    /// gates use it to check the add-on against m S v).  Throws on any other rung.
    void refree_shape_apply(const Field& f, Field& out) const;
    /// kModelSmth_ModelAllRho_dSmthSet for a mixture: the common basis and projection report (empty otherwise).
    std::string refree_mixture_report() const { return rmix_ ? rmix_->report().summary() : std::string(); }
    /// The mixture path's fit region and the solve.  A trial iterate may leave the region (the polynomial channels
    /// are then evaluated outside their fit, like the model's own table past its box); the excursion is recorded --
    /// peak_rhobar_seen() too, which drives an app's table-box retune, and the next construction refits on the wider
    /// box.  What must NOT leave it is the ANSWER: refree_region_excursion(rho) is the largest relative overshoot of
    /// the state rho (0 inside), and an app refuses a converged state with a positive one.
    double refree_region_excursion(const Field& rho) const;
    /// the largest excursion any evaluation has seen since construction (diagnostic)
    double refree_region_excursion_seen() const { return rmix_excursion_seen_; }
    double bulk_free_energy() const { return f_bulk_; }   ///< beta f (ideal+excess)
    double bulk_pressure() const { return p_bulk_; }      ///< beta P, by Euler

    /// True where rho is a free variable (beta V finite).
    bool active(int k, int i) const {
        return active_[grid_->index(k, i)] != 0;
    }
    Field bulk_profile() const;

    /// How far outside its tabulated box the separable rung's coefficient table has
    /// been queried; 0 on the ladder path or when nothing left the box.  Exposed so a
    /// run REPORTS an extrapolation -- the table itself has always known, and an
    /// instrument nobody reads is not an instrument.
    /// TailWeight::kTarazona: cells where the self-consistency quadratic had no real root (its
    /// discriminant was clamped), counted over every evaluation since construction.  Any
    /// non-zero value means rhobar there was not Tarazona's -- reported, never silent.
    long long tarazona_no_root_cells() const { return taraz_no_root_; }
    /// The separable weights in use, if any (read-only; for reports).  kCompressSmth_ModelAllRho_dSmthSet reads the same.
    const SeparableWeights* separable_weights_ptr() const { return sep_weights_.get(); }

    /// kCompressSmth_ModelAllRho_dSmthSet: the INTERFACE CHECKS run at construction, with what each measured.
    ///
    /// The rung is exact at second order only if what it was handed has the properties the
    /// construction rests on, and none of them can be seen in a converged profile -- a violated
    /// one still gives a smooth functional that solves, it is just not the model's.  So they are
    /// measured before the first evaluation, at densities around the reservoir (scaled 0.3, 1 and
    /// 1.7, and for a mixture every composition shifted +-20 %), and a failure THROWS with the
    /// number.  Budgets are relative.
    ///
    ///   X1 symmetry     every table's moment matrix is symmetric (the adjoint of T_t is T_t)  1e-12
    ///   X2 derivatives  eval's dlam / d2lam are central differences of its own lambda / dlam  1e-5
    ///   X3 compressibility (mixtures)  d_c K0_ab = d_b K0_ac, K0 = Sum lambda_t m_t.  NECESSARY for
    ///                   ANY functional: f'' = K0 has no solution f otherwise.  FMSA mixtures fail
    ///                   it by 4-51 % (research/wda_exact_mixture) -- a property of the model, so the
    ///                   refusal says no construction could do better                          1e-9
    ///   X4 construction (mixtures)  the linear coefficients L_t = 1/2 Lambda_t s are potentials of
    ///                   1/2 lambda_t I only if every lambda_t is density-independent.  A weight
    ///                   with a gradient makes the construction inexact for ns >= 2 -- refused
    ///                   (it also refuses a binary of IDENTICAL species, where a construction on the
    ///                   total density would do; not worth a code path)                        1e-12
    ///   X5 ray integrals  the rule in use against 48 Gauss nodes (every species)              1e-12
    ///                   and d/ds (s Lambda_t) = lambda_t, d2/ds2 f = K0 by five-point differences
    ///                   (one species)                                                         1e-6
    struct WdaExactReport {
        bool applies = false;
        /// The mixture RAY approximation is running (Backends::wda_exact_ray): X3 and X4 below are
        /// then REPORTED rather than refused, and they bound what the composition channel is worth.
        bool ray_mode = false;
        /// The mixture N0-MINIMISED bulk is running (Backends::wda_exact_n0min): X3 and X4 reported, and
        /// the fit below describes the projection.
        bool n0min_mode = false;
        /// A binary S(0)-EXACT bulk is running (Backends::wda_exact_s0): the projection below carries the
        /// constraint, `s0_snn` says which scalar it holds, and s0_* what it achieved on the fit points.
        bool s0_mode = false, s0_snn = false, s0_relative = false, s0_spinodal = false;
        std::size_t s0_locus_points = 0;   ///< the spinodal bulk: constraint points found on the target's locus
        double s0_weight = 0.0, s0_last_step = 0.0, s0_last_decrease = 0.0, s0_residual_max = 0.0,
               s0_rel_median = 0.0, s0_rel_max = 0.0;
        int s0_iterations = 0;
        bool s0_converged = false;
        std::size_t s0_stable_points = 0;
        int proj_degree = 0;
        std::size_t proj_basis = 0, proj_points = 0;
        double proj_eta_max = 0.0;
        double proj_fit_residual = 0.0;   ///< || weighted residual || / || weighted K0 || on the fit rows
        /// The k = 0 error term at the RESERVOIR (see wda_exact_defect): what the bulk response costs there.
        double reservoir_defect = 0.0, reservoir_dilation = 0.0, reservoir_composition = 0.0, reservoir_scale = 0.0;
        /// Binaries: the relative S_cc(0) and S_NN(0) errors at the reservoir (NaN otherwise, or if unstable).
        double reservoir_s_cc_rel = 0.0, reservoir_s_nn_rel = 0.0;
        /// The smoothing is density-dependent (Tarazona); the stationary gauge is on; and |dPhi/ds| / |grad f| at the
        /// reservoir in the RAY gauge -- the factor a density-dependent weight's curvature would carry without it.
        bool nonlinear_weight = false, stationary_gauge = false;
        double ray_gauge_stationarity = 0.0;
        std::size_t tables = 0;
        int samples = 0;
        double symmetry = 0.0;        ///< X1
        double derivative = 0.0;      ///< X2
        double derivative3 = 0.0;     ///< X2, third order (ray bulk with the stationary gauge only)
        double compressibility = 0.0; ///< X3 (0 for one species)
        double construction = 0.0;    ///< X4 (0 for one species)
        double ray_rule = 0.0;        ///< X5, quadrature
        double ray_identity = 0.0;    ///< X5, derivative identities (one species)
        /// X5b (mixture, analytic provider): the Gauss node count of the ray integrals chosen per cell from its packing
        /// band (perf_kwda), each band validated against 48 nodes at its upper edge; 0 nodes = the band keeps 24
        bool ray_bands = false;
        double ray_band_cut[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        int ray_band_nodes[5] = {0, 0, 0, 0, 0};
        double ray_band_error = 0.0;  ///< worst validated error over the bands kept, relative as X5 (incl. derivatives)
        /// X5c (mixture, provider with a closed form): the closed-form ray integrals in use, and their worst error
        /// against 48 Gauss nodes over the band edges and the composition simplex (same states and scale as X5b); a
        /// closed form missing 1e-13 is switched off (ray_closed_rejected) and the bands are used instead
        bool ray_closed = false, ray_closed_rejected = false;
        double ray_closed_error = 0.0;
        std::string summary() const;
    };
    const WdaExactReport& wda_exact_report() const { return wda_exact_; }

    /// kCompressSmth_ModelAllRho_dSmthSet: the k = 0 ERROR TERM of this functional's bulk at a uniform density vector `rho`,
    /// E0 = grad grad f - K0 (K0 = Sum_t lambda_t m_t, engine sign), for whichever bulk is running --
    /// exact (one species: 0), ray, or N0-minimised.  At k = 0 the second-order response of every
    /// variant is exactly grad grad f (MIXTURE_WDA_VERSIONS.md §2), so this IS the response error there.
    /// Dimensionless, in the Ornstein-Zernike matrix I - D^1/2 c D^1/2 that S(0) inverts, x^ = sqrt(rho/n):
    ///   full         || D^1/2 E0 D^1/2 ||_F
    ///   dilation     | x^.(D^1/2 E0 D^1/2).x^ | = | rho.E0.rho | / n       (0 for the ray)
    ///   composition  || P (D^1/2 E0 D^1/2) P ||_F,  P = I - x^ x^^T       (binary: | c^.(..).c^ |)
    ///   scale        || D^1/2 K0 D^1/2 ||_F, to read the others against
    ///   s_cc_rel, s_nn_rel   BINARIES: S(0) of this functional's whole bulk (ideal + FMT + wall + tail) over
    ///                        the same with the tail Hessian K0, minus 1 -- S_cc = rho.a.rho / (n^3 det a),
    ///                        S_NN = (a00 + a11 - 2 a01) / (n det a).  NaN for other species counts, or where
    ///                        the reference a is not positive definite (no finite S to be relative to).
    struct WdaExactDefect {
        std::vector<double> E0;   ///< ns*ns, row-major
        double full = 0.0, dilation = 0.0, composition = 0.0, scale = 0.0;
        double s_cc_rel = 0.0, s_nn_rel = 0.0;
    };
    WdaExactDefect wda_exact_defect(const double* rho) const;
    /// kCompressSmth_ModelAllRho_dSmthSet projection bulks (N0-minimised, S_cc(0)-exact): the largest eta(s) / eta_max - 1 any evaluation
    /// has met (0 while every smoothed density stayed inside the fit domain).  Beyond it the polynomial extrapolates.
    double wda_exact_projection_excursion() const { return proj_excursion_; }

    /// TailWeight::kTarazona: replace the three weight kernels w0, w1, w2.  The 1D constructor builds
    /// Tarazona's published hard-sphere stencils; an application with a model's own exact coefficients
    /// (Tail_average = 5) hands them in here.  Each must be DIAGONAL with moments 1, 0, 0 -- otherwise a
    /// uniform fluid would not keep rhobar = rho -- and that is checked.
    void set_tarazona_weights(std::vector<std::unique_ptr<TailBackend>> w);

    double separable_excursion() const {
        return sep_weights_ ? sep_weights_->excursion() : 0.0;
    }
    SeparableBoxCoverage separable_box_coverage() const {
        return sep_weights_ ? sep_weights_->box_coverage() : SeparableBoxCoverage{};
    }
    /// Certified derivative order with respect to the bounded separable
    /// scalar only. Other physical domain and differentiability rules still
    /// apply. Value remains available at an uncertified table face.
    int separable_derivative_order(const Field& rho) const;

    /// How many (cell, species) slots were excluded because beta V exceeded the
    /// cut -- as opposed to being infinite.  Zero for a hard wall.
    int n_cut_cells() const { return n_cut_; }

    /// How far a profile drives the WDA kernel's reference density past the top
    /// of its table -- where the blend CLAMPS.
    ///
    /// `wda_weights` pins lambda at the highest node once rhobar_tot passes it,
    /// which is a silent extrapolation: the kernel stops being local exactly
    /// where the density is most unusual.  This is the query that makes it
    /// visible, and it is a QUERY rather than a counter kept during the solve
    /// on purpose -- no hidden state, no cost in the hot path, and it can be
    /// asked of any profile rather than only the last one evaluated.
    ///
    /// Measured on the shipped cases (2026-08-14): the slit never clamps
    /// (peak rhobar 1.53x bulk against a 2.5x top node), while the IRMOF-1
    /// sample clamps across the whole adsorbed region (24.6x and 60.1x) and it
    /// costs nothing there, because at eta ~ 1e-05 the kernel has no density
    /// dependence left to lose.  Both conditions have to hold at once for the
    /// clamp to matter -- density far past the top node AND a bulk dense enough
    /// that the kernel really varies -- and no shipped case is both.
    struct WdaClampReport {
        bool   applies = false;   ///< false for rungs with no reference table
        double top_node = 0.0;    ///< the highest tabulated total density
        double max_rhobar = 0.0;  ///< the largest smoothed total density found
        int    clamped = 0;       ///< cells where rhobar exceeded top_node
        int    cells = 0;
        /// max_rhobar / top_node.  Above 1 the blend was extrapolating.
        double overshoot() const {
            return top_node > 0.0 ? max_rhobar / top_node : 0.0;
        }
    };
    WdaClampReport wda_clamp_report(const Field& rho) const;

    /// How far the LOCAL composition drifts from the reservoir ray the kernel
    /// table was built along.
    ///
    /// The tables are tabulated at rho_i = s * rho_b^i and indexed by TOTAL
    /// density, so the kernel a cell receives is that of a fluid with the
    /// RESERVOIR's composition at the cell's total density.  Where species
    /// segregate -- which at a wall is not an edge case but the phenomenon
    /// being computed -- the true local composition is a different ray, and no
    /// entry in the table corresponds to it.
    ///
    /// This is a known limitation stated in the header for kMfBulk_ModelWtd_dBulk; the
    /// report exists so it is a MEASURED limitation rather than a stated one.
    /// It is the same shape of question as `wda_clamp_report`: a query, from
    /// the same smoothed density the blend is driven by.
    ///
    /// Cells below `floor_fraction` of the peak rhobar are skipped -- x_i is
    /// ill-conditioned as rhobar goes to 0 (inside a wall it is 0/0), and a
    /// cell holding no fluid contributes nothing to the tail energy it would
    /// be reporting an error in.
    struct WdaCompositionReport {
        bool   applies = false;
        double max_drift = 0.0;    ///< max over cells of sum_i |x_i - x_i^b|
        double at_rhobar = 0.0;    ///< the smoothed total density where it peaked
        double drift_at_peak = 0.0;///< drift in the DENSEST cell, whatever it is
        int    cells = 0;          ///< cells above the floor
        /// Total variation is bounded by 2 (one species fully replaced by
        /// another), so this is the drift as a fraction of the worst possible.
        double saturation() const { return max_drift / 2.0; }

        /// The measured composition trajectory, ready to hand back to
        /// `WdaLadderSpec`: bins in total density, each holding the rhobar-
        /// WEIGHTED mean composition of the cells that fell in it.
        ///
        /// Weighted, and binned rather than taken from the single densest
        /// cell, because one cell is a sample of size one -- the peak of a
        /// layered profile sits in the first layer, whose composition is not
        /// the film's.  Empty bins are dropped rather than filled, so the
        /// trajectory only asserts composition where fluid was actually found.
        std::vector<double> ray_totals;
        std::vector<double> ray_comps;   ///< ray_totals.size() x n_species
    };
    WdaCompositionReport wda_composition_report(const Field& rho,
                                                double floor_fraction = 0.01) const;

    /// How far a profile drives the TAIL FREE ENERGY's interpolation table past
    /// its box -- where the spline stops interpolating and starts growing.
    ///
    /// The kMfBulk_ModelWtd_dBulk ladder has had `wda_clamp_report` since 2026-08-14; the
    /// free-energy table has had nothing, so a cell outside its box has been a
    /// silent cubic extrapolation.  Same question, same shape of answer, and
    /// asked of rhobar because that is what the residual rungs evaluate
    /// beta_f_tail at.
    struct TailTableReport {
        bool   applies = false;   ///< false when the model tabulates nothing
        int    outside = 0;       ///< cells with any species past the box
        /// The same cells split by SIDE: a species above hi, or below lo.  A cell past both sides
        /// (two species) counts in both.  The low side is not a rounding curiosity -- the d/2
        /// members of paper_6318eb2 put ~1.3e4 cells there with a peak still below the top
        /// (2026-10-27), and "peak x the box edge" alone cannot show it.
        int    outside_high = 0;
        int    outside_low = 0;
        /// A line for the run's output when the table WAS read outside its box inside the model's
        /// physical density domain, empty otherwise: past the box the spline's end cubic is continued,
        /// so f there is a spline extrapolation, not a directly validated model evaluation.  That is
        /// the top, and the bottom of a box whose bottom is not zero; below a zero bottom see
        /// `low_side_note`.
        std::string extrapolation_warning() const;
        /// A line for the run's output when some cells read the table below a box that starts at 0,
        /// empty otherwise.  rhobar < 0 there (the current discrete d/2-sphere convolution produces
        /// negative weighted component densities in ~1e4 cells of every w-n3 point; a continuous
        /// positive sphere average of a non-negative rho could not), outside the bulk model's physical
        /// density domain -- FMSA's closed form is not even finite in part of that region (total
        /// rhobar ~ 0, or the species of opposite sign).  The end cubic continued below 0 is the
        /// numerical extension this code version uses there, part of its discrete functional, and
        /// what a reader needs is a scale for what rides on it: `low_f_abs`.
        /// (2026-10-28, research/cDFT_WDA_weight/data/ftail_box/lowside: on kWDAfe_wn3's dense
        /// states the end cubic and FMSA's continued closed form differ by ~1e-3 kT in total.)
        std::string low_side_note() const;
        /// The box's bottom is 0 for every species -- what makes "below the box" mean rhobar < 0.
        bool   low_is_below_zero = false;
        /// Over the cells below the box: B = the sum of cell measure x |beta f_tail(rhobar)|, the
        /// table's value the rung reads there -- a frozen-profile contribution scale.  On a residual
        /// rung beta f_tail enters residual_delta with coefficient +1, so B bounds the change in beta
        /// Omega on the FROZEN profile from zeroing only that term (kernel, baseline, weights and
        /// every other term kept).  It does not bound the change after re-solving (a finite change
        /// re-optimised can exceed its first-order coefficient), nor the difference to another
        /// continuation.  In beta Omega's units: kT per cell (3D), per area (planar).
        double low_f_abs = 0.0;
        /// The lowest rhobar per species over every cell (the profile's floor through the smoothing).
        std::vector<double> trough;
        /// The largest TOTAL packing fraction sum_i (pi/6) d_i^3 x_i at which the final state queries
        /// the table: x = rhobar per cell on the residual rungs, the one reference state sigma on the
        /// cell-RDA rungs.  Compared with BulkModel::tail_table_eta_checked, which "peak x the box edge"
        /// per species cannot do: a box can cover a state its table is poor at.
        double peak_eta = 0.0;
        /// The model's tail_table_eta_checked() for the box this report saw; NaN = not measured
        /// (the model measures nothing, or the report was not asked to).
        double eta_checked = std::numeric_limits<double>::quiet_NaN();
        /// Wall-clock seconds this report spent obtaining eta_checked (0 when cached or not asked).
        double check_seconds = 0.0;
        /// A line for the run's output when `peak_eta` exceeds `eta_checked`, the screening level (the
        /// lowest labelled eta of a failing tested sample, or the box-corner eta by convention if none
        /// fails), empty otherwise -- and empty when nothing was measured.  A screening flag:
        /// the failing sample and the final state may differ in composition, and no flag is not a
        /// certificate.
        std::string accuracy_warning() const;
        int    cells = 0;
        double worst_over = 0.0;  ///< largest rhobar_i / hi_i seen, per species
        int    worst_species = -1;
        /// Peak rhobar per species -- what a retuned box would have to reach.
        /// Per species rather than one number because the box has one top per
        /// axis, and a profile that enriches one component and depletes another
        /// needs them to move differently.
        std::vector<double> peak;
        /// Above 1 the interpolant was extrapolating somewhere.
        double overshoot() const { return worst_over; }
    };
    /// `measure_accuracy`: also ask the model for its table's sampled slope check (BulkModel::
    /// tail_table_eta_checked) -- a check that can cost seconds the first time per table, so it is
    /// asked for by the FINAL report only, never on the retune path inside the pass loop.  Off,
    /// eta_checked stays NaN and accuracy_warning() is empty.
    TailTableReport tail_table_report(const Field& rho, bool measure_accuracy = false) const;

    /// How close the KERNEL's density argument comes to the hard-sphere pole.
    ///
    /// The closed-form kernel (`wdafinite`, the exact rung, the separable rung) is evaluated
    /// at whatever rhobar it is handed: no table, no clamp, and until 2026-10-11 no report.
    /// FMSA's c^(1) is analytic up to eta -> 1 (Percus-Yevick hard spheres), so a dense layer
    /// above freezing is legitimate; what is not is the far side of the POLE at eta = 1, and
    /// a weight with no smoothing gets there.  Measured: the delta weight at an attractive
    /// wall put the contact peak at local eta 1.1-2.6 and the functional had several
    /// stationary states (research/cDFT_WDA_weight/data/delta_kwda; WEIGHTSPEC.md section 8).
    ///
    /// A non-negative normalised sphere of radius >= d/2 cannot reach it (for d/2, rhobar IS
    /// n3/(pi/6 d^3), which FMT keeps below 1).  The ones that can: the delta weight, a sphere
    /// below d/2, weights with negative lobes (stretched p > 2, the mixture matrix weights)
    /// and Tarazona's root.  The report is not restricted to those: a sphere simply never
    /// trips it, and a member list would be the kind that goes stale.
    struct PackingReport {
        static constexpr double kWarnEta = 0.95;   ///< (1 - eta)^-n is already large here
        bool   applies = false;   ///< false unless the kernel is the closed form read at rhobar
        double peak_eta = 0.0;    ///< max over cells of Sum_i (pi/6) d_i^3 rhobar_i
        int    over = 0;          ///< cells with eta >= kWarnEta
        int    cells = 0;
        bool   warn() const { return over > 0; }
        std::string summary() const;
    };
    PackingReport packing_report(const Field& rho) const;

    /// Where the profile's own RHOBAR sits relative to the model's spinodal
    /// and its fold.
    ///
    /// The bulk state cannot answer this.  rhobar sweeps from ~0 at a hard wall
    /// up past rho_b, and it does not stay on the reservoir's composition ray
    /// either -- species deplete at different rates, so the trajectory wanders
    /// in the full N-dimensional density space.  A reservoir sitting comfortably
    /// outside a two-phase dome therefore says nothing about whether the CELLS
    /// do, and below the critical temperature a profile that spans 0 .. rho_b
    /// crosses the whole gap on its way out of the wall.
    ///
    /// One model solve per probed cell, so this is a post-convergence
    /// diagnostic, never an inner-loop quantity -- and it SAMPLES on large
    /// grids, reporting `probed` so the counts are never mistaken for the full
    /// grid.
    struct SpinodalReport {
        bool applies = false;   ///< model supplies an indicator and a rung reads rhobar
                                ///< -- the residual rungs AND kMfBulk_ModelWtd_dBulk, whose
                                ///< localised blend reads the model at rhobar too
        int cells = 0;          ///< cells the rung evaluates
        int probed = 0;         ///< of those, how many were asked
        int stable = 0;         ///< indicator > 0
        int unstable = 0;       ///< indicator <= 0: solves, but inside the spinodal
        int fold = 0;           ///< no solution at all
        double worst = 0.0;     ///< most negative indicator seen
        // ── the same cells, judged on THIS functional's route ────────────
        int func_stable = 0;    ///< bulk_stability > 0
        int func_unstable = 0;  ///< bulk_stability <= 0: a SADDLE of this functional
        int func_none = 0;      ///< no functional-route answer at this cell
        /// Cells the model calls stable and the functional calls a saddle.
        /// This is the number the report existed to make visible: the model's
        /// det F(0) admits them, and the functional is then minimised over a
        /// state it does not consider a minimum.
        int admitted_saddles = 0;
        double func_worst = 0.0;
        double eta_lo = 0.0, eta_hi = 0.0;   ///< rhobar packing fraction range
        double x_lo = 0.0, x_hi = 0.0;       ///< species-0 fraction range
        std::string summary() const;
    };
    SpinodalReport spinodal_report(const Field& rho, int max_probes = 4096) const;

    /// Local stability at `rho`, ON THIS FUNCTIONAL'S OWN ROUTE.
    ///
    /// `spinodal_indicator` is the MODEL's answer and it is a COMPRESSIBILITY
    /// statement -- det F(0), i.e. S(0).  This functional's free energy is
    /// built the energy way, and the two are not the same function: measured,
    /// they disagree in SIGN from beta eps ~ 0.97 (SPINODAL.md B.5).  So a
    /// state the model calls stable can be a SADDLE of the functional that is
    /// about to be minimised, and until now nothing computed that.
    ///
    /// Returns the smallest pivot of an LDL^T factorisation of
    /// d2(beta f)/drho_i drho_j -- ideal + FMT + the tail as THIS rung builds
    /// it.  Positive means positive definite means locally stable.  A pivot
    /// rather than an eigenvalue keeps this dependency-free and sign-correct,
    /// which is all the criterion needs; the magnitude is a scale, not a
    /// distance to the boundary.
    ///
    /// nullopt for nonpositive/non-finite species densities, an unavailable
    /// tail Hessian, non-finite assembled curvature or an unrepresentable
    /// factorization. Finite negative/zero pivots are stability results.
    ///
    /// ⚠ MEANINGLESS PAST CLOSE PACKING, and it will not say so.  Measured at
    /// eta = 0.791 -- beyond 0.74, where no fluid exists -- this returns a
    /// pivot of -1.09 while the model's det F(0) reads +50.6.  Both numbers are
    /// nonsense there and their DISAGREEMENT is nonsense too: the pivot turns
    /// negative because FMT itself breaks down, not because the routes differ.
    /// A caller comparing the two routes must bound eta first, or it will
    /// manufacture a disagreement out of an unphysical density.
    ///
    /// What was actually found by comparing them over the physical range: on
    /// MsaExactBulkModel they AGREE up to eta ~ 0.48, where the residual rung's
    /// tail Hessian runs out (beta_f_tail_hess goes false outside the table
    /// box).  So "det F(0) admits states this functional calls a saddle" is
    /// NOT reproduced here -- it remains a recorded concern, now with a
    /// measurement against it rather than no measurement at all.
    std::optional<double> bulk_stability(const double* rho) const;

    /// Cells where `beta_f_tail` HAS NO VALUE, and what the rung silently does
    /// there.
    ///
    /// `residual_delta` answers 0.0 for a nullopt, which means the rung falls
    /// back to its own baseline -- the mildest substitution available, and the
    /// reason it is 0.0 rather than something louder: any other placeholder
    /// would be a made-up free energy, and the real one is what the two-phase
    /// gap owes (see SPINODAL.md).  But it MUST NOT be silent: a converged
    /// profile with cells here is a minimum of a DIFFERENT functional, not of
    /// the one that was requested, and nothing said so.
    ///
    /// Distinct from `spinodal_report`, which asks `spinodal_indicator`.  That
    /// is a different question and a model may answer one and not the other;
    /// this asks the quantity the rung actually consumes.
    struct TailGapReport {
        bool applies = false;   ///< false when no rung reads f_model(rhobar)
        int cells = 0;
        int missing = 0;        ///< cells where beta_f_tail returned nullopt
        double worst_eta = 0.0; ///< packing fraction of the densest such cell
        std::string summary() const;
    };
    TailGapReport tail_gap_report(const Field& rho) const;

    /// How many times `beta_f_tail` has come back empty since the last reset,
    /// counting every evaluation -- including the finite-difference probes and
    /// the iterates a solver passed through on its way somewhere else.
    ///
    /// A converged profile can be clean while the path to it was not, and that
    /// is worth knowing separately: it means the solver was navigating a cliff
    /// (the substituted 0.0 is discontinuous against the branch-end value) and
    /// may have been steered by it.
    long tail_gap_hits() const { return gap_hits_ + (fewda2_ ? static_cast<long>(fewda2_->gap_hits()) : 0L); }
    void reset_tail_gap_hits() const { gap_hits_ = 0; if (fewda2_) fewda2_->reset_gap_hits(); }
    /// kModelWtd2_Pot_dRho_ResMf's two-channel evaluator (null on every other rung), for reports.
    const FeWda2* fewda2() const { return fewda2_.get(); }

    /// The largest rhobar each species has reached in ANY evaluation since the
    /// last reset -- along the solver's path, not only at its end.
    ///
    /// This is what a box retune has to be driven by.  Driving it from the
    /// CONVERGED profile has a chicken-and-egg failure that was measured: in
    /// the shape that needs the retune, the first solve stops before the
    /// profile grows, the report reads "outside 0 of 150", the retune never
    /// fires, and the second solve then drives rhobar seven times past a box
    /// nobody widened.  The path saw it; the endpoint did not.
    ///
    /// Empty until an evaluation has happened.
    const std::vector<double>& peak_rhobar_seen() const { return peak_rhobar_; }

    /// The SMALLEST per-species rhobar any evaluation saw, and the smallest per-cell total.
    ///
    /// ── why a minimum, when everything else here tracks the peak ────────────────
    /// Every weight the engine shipped until 2026-09 was non-negative, so rhobar could not go below
    /// the profile's own floor and there was nothing to watch.  The Curtin-Ashcroft weight solved in
    /// P6 is not: its real-space form has NEGATIVE LOBES from about one diameter outwards (the
    /// stretched exponential exp(-(k sigma)^p) has them for every p > 2, and every fitted p is > 2;
    /// 31-47 % of the full fluid's weight sits in them).  Convolved against a depleted region, such a
    /// weight can in principle drive rhobar below zero, and then f(rhobar) and the ladder are being
    /// asked for a density that does not exist.  `WdaCoverage` counts only cells ABOVE the top node,
    /// so that failure would be silent -- the ladder clamps at its low end and says nothing.
    /// research/cDFT_WDA_weight/README.md's P6 boundary section lists it as one of three things a
    /// bulk fit cannot see, because in bulk rhobar = rho exactly by normalisation.
    ///
    /// Empty / +inf until an evaluation has happened.
    const std::vector<double>& min_rhobar_seen() const { return min_rhobar_; }
    double min_rhobar_total_seen() const { return min_rhobar_total_; }
    /// How many cell-species entries any evaluation saw with rhobar < 0 (the worst single pass, not
    /// a running total): the SIZE of the region, which the minimum alone does not give.
    long negative_rhobar_cells() const { return neg_rhobar_cells_; }

    /// The largest TOTAL rhobar any evaluation saw, not the largest per
    /// species.
    ///
    /// The per-species peaks bound a BOX, which is what a tensor table needs.
    /// The WDA ladder is not a box: it is a ray scaled by total density, so
    /// what bounds it is the total -- and summing the per-species maxima is
    /// not that, since they can occur in different cells.  Summing would widen
    /// the ladder for a peak that never existed.
    double peak_rhobar_total_seen() const { return peak_rhobar_total_; }
    void reset_peak_rhobar() const { peak_rhobar_.clear(); }

    /// How the reference ladder was arrived at.  Empty (`requested == 0`) for
    /// rungs that have none, and for an injected-backend caller that built its
    /// own nodes without going through `build_wda_ladder`.
    const WdaLadder& wda_ladder() const { return wda_ladder_; }
    double beta_v_cut() const { return beta_v_cut_; }

    /// The cRDA rungs' reference density at `rho`, and what it rests on.
    ///
    /// A query, like the other reports: it re-solves for rhohat from `rho` rather
    /// than returning a value cached by the last evaluation, so it can be asked
    /// of any profile and cannot describe a different one.
    struct CellRdaState {
        bool   applies = false;   ///< false for every rung but the four cRDA ones
        /// true for the cell-RDA rungs: no root, rhohat IS rho_avg by definition.
        bool   strict = false;
        double rhohat = 0.0;      ///< the root, rhohat
        double rho_avg = 0.0;     ///< N / V, the box average it corrects
        double n_total = 0.0;     ///< N = Int rho
        double volume = 0.0;      ///< V
        /// SC: Phi(rhohat) / (2 psi' N) = rhohat - rho_avg. Zero for strict rungs.
        double correction = 0.0;
        /// D = dG/d rhohat at the root.  The implicit function theorem needs it
        /// POSITIVE; as it goes to zero the root folds and rhohat stops being a
        /// smooth function of rho, which no gradient can then describe.
        double slope = 0.0;
        double psi1 = 0.0;        ///< psi'(rhohat), the weight's denominator
        double top_node = 0.0;    ///< the ladder's highest total density
        int    iterations = 0;    ///< bracket + bisection + polish steps
        /// sigma_s = rhohat N_s/N: the state the kernel is actually read at.
        std::vector<double> sigma;
        /// Window tables only: max_s |sigma_s - centre_s| / halfwidth_s.  Above 1
        /// the state has left the window and the blend is CLAMPED; `recentre_cell_rda_window`
        /// acts well before that.
        double window_offset = 0.0;
        bool   windowed = false;
        std::string summary() const;
    };
    /// Throws domain_error when no admissible smooth implicit reference is available.
    /// Projected first limits decide SC tensor-join admission. A strict reference
    /// is the identity N/V and remains reportable when the functional is not C1.
    CellRdaState cell_rda_state(const Field& rho) const;

    /// The geometry, as the base -- callers need n() and index() and nothing
    /// dimension-specific.  (Verified: every use in the solvers, the tests and
    /// the apps is one of those two.)
    const Geometry& grid() const { return *grid_; }
    const BulkModel& model() const { return *model_; }
    const TailBackend& tail() const { return *tail_; }
    int n_species() const { return model_->n_species(); }

private:
    double value_and_gradient_impl(const Field& rho, Field& grad) const;
    void hessian_vector_impl(const Field& rho, const Field& v, Field& out) const;
    void require_separable_derivative(const Field& rho, int order) const;
    /// Shared Lanczos projection; optional density-space Ritz direction.
    double hessian_ritz(const Field& rho, int iterations, Field* direction) const;

    const Geometry* grid_;
    const BulkModel* model_;
    const ExternalPotential* vext_;
    FmtFlavour flavour_;
    double n3_wall_threshold_ = 0.7, n3_wall_stiffness_ = 0.0;
    void init(const BulkModel& model, Boundary::Kind bc, double beta_v_cut,
              TailTreatment tail_treatment);

    std::unique_ptr<WeightBackend> weights_;
    std::unique_ptr<TailBackend> tail_;      ///< the potential kernel (mean field, and the moment)
    double mf_scale_ = 1.0;                  ///< s = T / T_mf, already applied to tail_ (constructor)
    std::unique_ptr<TailBackend> rda_tail_;  ///< the RDA kernel, -c^(2)(r; rho_b)
    RdaAmplitude rda_report_;               ///< what the amplitude rule did (empty when none was asked)
    /// kMfBulk_ModelWtd_dBulk: the same kernel tabulated at a few reference densities along
    /// the reservoir's composition ray, blended by the local weighted density.
    std::vector<std::unique_ptr<TailBackend>> wda_tables_;
    /// wda_tables_[m]->moment(i, j) at [m ns^2 + i ns + j], filled on first use (constants).
    mutable std::vector<double> wda_mom_;
    /// Non-null when every table is entry m of this one family (TableBatch): the kernel rung's
    /// loops then share transforms across tables.
    const TableBatch* wda_batch_ = nullptr;
    /// Per-table, per-cell scratch of the kernel rung, kept between calls.  M x cells (x ns) --
    /// 350 MB for a 103-table binary on 52^3 in the gradient and 700 MB in the Hessian -- was
    /// being allocated, page-faulted and zeroed on EVERY evaluation.
    mutable std::vector<double> wk_L_, wk_dL_, hs_L_, hs_dLg_, hs_D2v_, hs_U_;
    /// Non-null on the separable path; see `Backends::separable_weights`.
    std::unique_ptr<SeparableWeights> sep_weights_;
    /// TailWeight::kTarazona: w0, w1, w2.
    std::vector<std::unique_ptr<TailBackend>> taraz_;
    /// TailWeight::kTarazonaMatrix: the expansion's terms, and their monomial exponents.
    std::vector<Backends::MatrixWeightTerm> taraz_mat_;
    /// Cells whose Newton fixed point did not converge, counted like taraz_no_root_.
    mutable long long taraz_no_root_ = 0;
    /// The monomial rhobar^alpha of term `t` and its first two derivatives, at a density vector.
    double tm_monomial(std::size_t t, const double* bar) const;
    double tm_dmonomial(std::size_t t, const double* bar, int b) const;
    double tm_d2monomial(std::size_t t, const double* bar, int b, int c) const;
    /// The three questions that used to share one predicate -- see tail_convolution.hpp for why
    /// they are three.  One name served until kStretched, for which they do not agree.
    bool weight_uses_smooth_state() const { return cdft::weight_uses_smooth_state(tail_weight_); }
    bool weight_is_density_dependent() const { return cdft::weight_is_density_dependent(tail_weight_); }
    std::vector<double> wda_rho_nodes_;   ///< total density at each table (ray)
    /// Per-species node lists for a TENSOR-PRODUCT table.  Empty means the
    /// table is a ray indexed by total density, which is the default and what
    /// every shipped case uses; non-empty switches the blend to multilinear in
    /// the full density vector.  The two are the same code path -- see
    /// wda_weights -- differing only in whether d lambda / d rhobar_i depends
    /// on i.
    std::vector<std::vector<double>> wda_axes_;
    WdaBlend wda_blend_ = WdaBlend::kLinear;
    /// kSpline only: M x M, sigma_k = Sum_q W[k*M+q] y_q -- the second
    /// derivatives at the nodes as a linear map on the node VALUES.  Built once
    /// (the node positions fix it), because a spline is NOT local: every weight
    /// depends on every node through a tridiagonal solve.
    std::vector<double> wda_spline_w_;
    void build_spline_weights();
    WdaLadder wda_ladder_;                ///< and how those densities were chosen
    std::vector<double> mu_tail_ref_;   ///< reference tail chemical potential
    double fd_rho_scale_ = 1e-8;        ///< density scale flooring the Delta f difference steps: Sum rho_b (K2)
    /// The reference tail free energy density at rho_b: the mean field's 1/2 rho_b M rho_b for the
    /// bulk-expanded rungs that take f from the moment, the MODEL's f_E(rho_b) for the ones that
    /// take it from the model (bulk_reference_from_model) -- and then mu_tail_ref_ is mu_E(rho_b)
    /// too.  Only the bulk-kernel rungs read it.
    double f_tail_ref_ = 0.0;
    /// The density the bulk kernel's shape is read at (empty = the reservoir): what RdaKernelSpec::reference
    /// or Backends::rda_reference said.  kModelBulk_ModelBulk_dBulk's expansion point.
    std::vector<double> rda_reference_;

    Boundary boundary_;                 ///< 0 inside a wall, bulk far away
    std::vector<double> mu_;
    std::vector<double> mu_shift_;      ///< --mu-shift; empty = off (see set_mu_shift)
    /// beta mu_i as the solved equation sees it: the reservoir's, minus --mu-shift if one is set.
    double mu_solve(int i) const {
        const std::size_t s = static_cast<std::size_t>(i);
        return mu_shift_.empty() ? mu_[s] : mu_[s] - mu_shift_[s];
    }
    std::vector<char> active_;
    Field bv_;                          ///< beta V on the grid (finite cells only)
    double f_bulk_ = 0.0, p_bulk_ = 0.0;
    double beta_v_cut_ = 200.0;
    int n_cut_ = 0;
    TailTreatment tail_kind_ = TailTreatment::kMfPotW_NoKernel_NoQuad;
    std::vector<double> diam_;          ///< cached hard-sphere diameters


    /// psi_i(z), the tail's contribution to the excess potential.  The ONE
    /// place TailTreatment is honoured, so the value, the gradient, the
    /// Euler-Lagrange map and the Hessian all get the same rung and cannot
    /// drift apart.  The boundary is a parameter because the Hessian applies
    /// this to a PERTURBATION, whose exterior is zero rather than the
    /// reservoir.
    /// `f_quad`, when given, also returns the kMfBulk_ModelWtd_dBulk rungs' quadratic energy
    /// 1/2 Sum_m Int lambda_m d.(K^m * d).
    ///
    /// It is an OUTPUT of the same sweep that builds psi -- both come out of one
    /// loop over the ladder -- and the two used to be obtained by calling
    /// `wda_kernel_terms` TWICE per evaluation, once discarding f_quad and once
    /// discarding psi.  Each call is 4*M*ns transforms, so the duplicate was half
    /// of this rung's whole FFT bill (160 of 208 at M = 10, ns = 2).
    void tail_potential(const Field& rho, const Boundary& b, Field& psi,
                        double* f_quad = nullptr) const;

    /// Apply ladder table `m` to `x`: the CONVOLUTION K^m (*) x normally, or the
    /// LOCAL product Sum_j M^m_ij x_j(r) when `kernel_local_` is set.
    ///
    /// One helper rather than the substitution written out at each of the six
    /// call sites, because the gradient and the Hessian have to make the same
    /// choice: a Newton step built from a local operator against a convolved
    /// second derivative is not a Newton step at all, and the failure looks like
    /// a bad line search rather than like a wrong Hessian.
    void apply_table(std::size_t m, const Field& x, const Boundary& b,
                     Field& out) const;





    /// The tail's contribution to a HESSIAN-vector product.  Separate from
    /// tail_potential because RDA's gradient carries a constant (the reference
    /// mu) and a shift (Delta rho) that a second derivative does not -- the two
    /// coincide only for the rungs that are linear in rho.
    void tail_hessian_apply(const Field& v, const Boundary& b, Field& out,
                            const Field* rho = nullptr) const;

    /// The linear operator common to both: convolve, or multiply locally.
    void tail_kernel_apply(const Field& x, const Boundary& b, Field& out) const;

    /// Smooth per species with the normalised sphere weight, rhobar = w (*) x.
    /// For TailWeight::kTarazona this is the NONLINEAR forward map, so it must not be applied to
    /// a direction or a gradient -- those go through smooth_tangent / smooth_adjoint below.
    void smooth(const Field& x, const Boundary& b, Field& out) const;

    /// The smoothing map rho -> rhobar at a state, with what its derivatives need.  For the
    /// linear weights only `bar` is filled; for kTarazona also n1, n2 (per species and cell), and per
    /// CELL the packing root etabar = Sum_i sigma_i^3 rhobar_i and D = sqrt(disc) = 1 - N1 - 2 N2 etabar,
    /// the Jacobian's denominator (see smooth_state).
    struct SmoothState {
        Field bar, n1, n2, D, eta;
        /// kTarazonaMatrix: n[t] = W^(alpha_t) (*) rho, and the per-cell inverse Jacobian
        /// (I - D)^-1 of the fixed point (ns x ns, row-major, cell-major) that every derivative uses.
        std::vector<Field> na;
        std::vector<double> Jinv;
    };
    void smooth_state(const Field& rho, const Boundary& b, SmoothState& s) const;
    /// J v (the direction's exterior is zero: adjoint_boundary()).
    void smooth_tangent(const SmoothState& s, const Field& v, Field& out) const;
    /// J^T S.
    void smooth_adjoint(const SmoothState& s, const Field& S, Field& out) const;
    /// ADDS (d/drho [J^T S])[v] at fixed S to `out` -- the second-derivative term of a
    /// nonlinear smoothing.  Zero for the linear weights.
    void smooth_curvature(const SmoothState& s, const Field& S, const Field& v, Field& out) const;
    /// The boundary the ADJOINT of `smooth` must use -- see the definition.
    Boundary adjoint_boundary() const;
    /// kModelWtd2_Pot_dRho_ResMf: validate Backends::fewda2 and build fewda2_ (src/functional_fewda2.cpp).
    void init_fewda2(const BulkModel& model);

    /// Interpolation weights over `wda_tables_` at a total weighted density,
    /// and their derivative.  Linear, clamped at the ends, and summing to ONE --
    /// which is what makes a rho-independent kernel collapse back onto kMfBulk_ModelBulk_dBulk.
    /// lambda_m(rhobar) and d lambda_m / d rhobar_i.  `bar` is the smoothed
    /// density VECTOR (n_species entries); `dlam` is M x n_species, row-major.
    /// See the definition for why the derivative is species-resolved.
    /// `d2lam`, when given, is the full second derivative block
    /// `d2 lambda_m / d rhobar_g d rhobar_h`, indexed `[(m*ns + g)*ns + h]`.
    ///
    /// A MATRIX and not a scalar, because the two table shapes differ in
    /// exactly this: on a ray lambda sees only the total, so every (g,h) entry
    /// is the same number; a tensor table is multilinear in the density
    /// VECTOR, so the pure squares vanish and the CROSS terms do not.  Filling
    /// the whole block in both cases is what lets `tail_hessian_apply` carry
    /// one formula instead of branching -- and it is the term whose absence
    /// made the tensor table refuse to report a Hessian at all.
    ///
    /// Null for callers that do not need it; identically zero for the
    /// piecewise-linear blend, which is why the Hessian once had no such term.
    void wda_weights(const double* bar, double* lam, double* dlam,
                     double* d2lam = nullptr) const;
    /// Number of reference tables, however they are indexed.
    int wda_table_count() const { return static_cast<int>(wda_tables_.size()); }
    /// WdaFluct's Hessian-vector product for the QUADRATIC term.
    ///
    ///   Hv|_quad = W^T D' + (I - W^T) C',   sigma = Wv,  u = v - Wv
    ///
    /// The f''(s).sigma piece is NOT here: the residual channel already supplies
    /// W^T (H_Delta sigma), and for this rung H_Delta is f''_model because its
    /// baseline is zero.  Adding it here would count it twice.
    ///
    /// A separate function rather than another condition inside
    /// `tail_hessian_apply`'s kernel branch: that branch serves ray and tensor
    /// ladders, Tarazona's nonlinear curvature and batched tables at once, and
    /// this rung varies the fluctuation by u instead of v -- a fourth rule
    /// through those paths is riskier than the repetition.  The price is scope,
    /// taken deliberately: one species, a linear weight and a ray ladder,
    /// refused at construction otherwise.
    ///
    /// research/cDFT_WDA_weight/open_region_wda/WDA_FLUCT.md has the derivation.
    void wda_fluct_hessian(const Field& rho, const Field& v, Field& out) const;
    /// kMfBulk_ModelWtd_dBulk's gradient term, and (optionally) its quadratic energy.
    void wda_kernel_terms(const Field& rho, const Boundary& b, Field& psi,
                          double* f_quad) const;
    /// f_model(rho) - f_meanfield(rho), the residual correction's integrand.
    /// True for the rungs carrying the model-free-energy add-on.
    mutable long gap_hits_ = 0;   ///< see tail_gap_hits()
    mutable std::vector<double> peak_rhobar_;   ///< see peak_rhobar_seen()
    mutable double peak_rhobar_total_ = 0.0;    ///< see peak_rhobar_total_seen()
    mutable std::vector<double> min_rhobar_;    ///< see min_rhobar_seen()
    mutable double min_rhobar_total_ = std::numeric_limits<double>::infinity();
    mutable long neg_rhobar_cells_ = 0;         ///< see negative_rhobar_cells()
    /// One pass over a rhobar field already in hand, updating both peaks.
    /// Shared because the two rungs that need it form rhobar in DIFFERENT
    /// places -- the residual path in value_and_gradient, the kernel path in
    /// wda_kernel_terms -- and only the first one was recording.
    void record_rhobar_peaks(const Field& bar) const;

    // ── the predicates are DERIVED from TailSpec, not maintained beside it ──
    //
    // Each was its own list of enum values, and a rung added to some of those
    // lists but not others is exactly the silent half-built rung this codebase
    // has shipped twice.  Deriving them means the lists cannot drift from the
    // table in `spec()`, and each predicate now states what it MEANS rather
    // than which members happen to be in it.  See NAMING.md.
    bool has_residual() const { return cdft::has_residual(tail_kind_); }
    /// The RDA whose reference density is the LOCAL smoothed density.  Marked
    /// separately for the same reason `uses_strict_cell_scalar()` is: it shares
    /// `uses_field_kernel()`'s machinery wholesale and differs at exactly three
    /// places -- the baseline of the fluctuation, the -W^T C term that baseline
    /// brings into the gradient, and the absence of the rho_b expansion in the
    /// value.  Each is marked with a call to this.
    bool quad_on_smoothed_fluctuation() const { return cdft::quad_on_smoothed_fluctuation(tail_kind_); }
    /// The weighted-kernel quadratic form's EXPANSION POINT.  Every formula on that
    /// path -- value, gradient, Hessian, the residual's baseline and its two
    /// derivatives -- holds for any expansion point, so the rung expanded about
    /// zero is the rung expanded about rho_b with these three substituted, and
    /// nothing else: no new algebra to get wrong.
    bool quad_about_zero() const { return field_kernel_quad_on_density(tail_kind_); }
    double quad_base(int i) const { return quad_about_zero() ? 0.0 : model_->bulk_density(i); }
    double quad_mu_ref(int i) const {
        return quad_about_zero() ? 0.0 : mu_tail_ref_[static_cast<std::size_t>(i)];
    }
    /// True for the rungs whose non-local term is the LOCALISED kernel blend,
    /// i.e. everything kMfBulk_ModelWtd_dBulk does.  One predicate rather than a repeated
    /// two-way test, because the blend appears at six separate branch points
    /// and a rung that reached five of them would be silently half-built.
    bool uses_field_kernel() const { return cdft::uses_field_kernel(tail_kind_); }
    /// True for the two Denton-Ashcroft rungs.  They read the reference ladder
    /// too, but at ONE global density rather than a field, so they share none
    /// of `uses_field_kernel`'s branch points -- the predicate is separate on
    /// purpose, and every site that tests one was checked against the other.
    ///
    /// The strict cRDA rungs are in it too: they are the same
    /// reduction with the root removed, so every site that branches on this
    /// serves them, and `uses_strict_cell_scalar()` marks the two places that differ -- where
    /// the reference point comes from, and what E is.
    bool uses_cell_scalar() const { return cdft::uses_cell_scalar(tail_kind_); }
    bool uses_strict_cell_scalar() const { return cdft::uses_strict_cell_scalar(tail_kind_); }
    /// True for the two members whose f is the MODEL's (EOS 0): they read its
    /// table and its bulk limit, where the mean-field members read the moment.
    bool cell_f_from_model() const { return cdft::cell_f_from_model(tail_kind_); }

    /// Everything one cell-RDA evaluation produces, so the value, the gradient and
    /// the Hessian read ONE solve for rhohat instead of three.
    ///
    /// The reduction that makes the rung tractable (CELL_RDA.md, M5): F depends on
    /// rho only through p = (N, Phi_1 .. Phi_M), so calF(p) = N psi(x(p)) and
    ///
    ///   mu    = calF_N + 2 Sum_m calF_m A^m,                  A^m = K^m * drho
    ///   H v   = 2 Sum_m calF_m (K^m * v - M_m <v>/V) + calF_NN <v>
    ///         + 2 Sum_m calF_Nm (A^m <v> + <A^m, v>) + 4 Sum_mn calF_mn A^m <A^n, v>
    ///
    /// with <a, b> = Int a b.
    ///
    /// For a MIXTURE the variables are p = (N_0..N_{ns-1}, Phi_1..Phi_M), every
    /// model input is a function of sigma_s = rhohat N_s/N, and calF's derivatives
    /// come from carrying G and E = N f(sigma)/rhohat as second-order jets in
    /// (rhohat, N_0..N_{ns-1}) -- theoretical_verification/sympy/cell_rda_mixture_gradient_hessian.py,
    /// which this transcribes.  `Fp` is (ns+M) long, `Fpp` (ns+M)^2; indices
    /// 0..ns-1 are N_s, ns+m is Phi_m.  `A[m]` is the ns-species field
    /// A^m_s = Sum_t K^m_st * drho_t, kept only for tables LIVE at the root
    /// (lambda, d lambda or d2 lambda nonzero): every calF derivative of a dead
    /// table is exactly zero.
    ///
    /// For the CELL-RDA rungs the same shapes hold with x = rho_avg (no root,
    /// iterations 0, psi1 unused) and E = V f(sigma) + 1/2 Sum_m lambda_m(sigma)
    /// Phi_m, sigma_s = N_s/V: G = rhohat - N/V keeps the implicit step exact
    /// and trivial, and E's Phi-dependence enters calF directly.
    struct CellRdaEval {
        double n_total = 0.0, volume = 0.0, rho_avg = 0.0;
        double x = 0.0, slope = 0.0, psi0 = 0.0, psi1 = 0.0;
        int iterations = 0;
        std::vector<double> Ns, sigma;
        std::vector<double> Phi;
        std::vector<char>   live;
        std::vector<Field>  A;
        /// <chi, A^m_s> / V, row-major (m, s).  All zero without a cell region -- analytically so, and kept
        /// EXACTLY so rather than computed, so an unmasked run takes the arithmetic it always took.
        std::vector<double> amean;
        std::vector<double> Fp, Fpp;
    };
    /// `second` also fills Fpp (and needs f''', a finite difference of f'').
    void cell_rda_evaluate(const Field& rho, CellRdaEval& e, bool second, bool state_only = false) const;
    /// The psi source's f at a density VECTOR sigma, and its derivatives up to
    /// `order`: g (ns), H (ns^2), T (ns^3), row-major.  Pointers for orders not
    /// asked for may be null.
    void cell_rda_f(const double* sigma, int order, double* f, double* g, double* H,
                double* T) const;

    bool kernel_exact_at_every_density() const { return cdft::kernel_exact_at_every_density(tail_kind_); }
    bool f_is_a_model_ray() const { return cdft::f_is_a_model_ray(tail_kind_); }
    /// kRayWtd_NoKernel_NoQuad: psi_l(s) = Int_0^1 d_l f_tail(t s) dt and its derivatives in s,
    ///   d_b psi_l = Int_0^1 t d_b d_l f dt,   d_c d_b psi_l = Int_0^1 t^2 d_c d_b d_l f dt
    /// by Gauss-Legendre on the ray (24 nodes, the same rule kCompressSmth_ModelAllRho_dSmthSet's ray integrals use).  The
    /// third derivative comes from central differences of the model's Hessian, so `d2psi` carries a
    /// macheps/h floor the others do not -- it enters the Hessian only.  Any pointer may be null.
    void wda_ca_psi(const double* s, double* psi, double* dpsi, double* d2psi) const;
    std::vector<double> ca_gauge_;   ///< see Backends::wda_ca_gauge
    bool ca_psi_tables_ = false;     ///< see Backends::wda_ca_psi_from_tables
    /// psi and its first derivative from the tables' own ray free energy (the collapsed double ray
    /// integral; see the definition).  The second derivative is a difference of the first.
    void wda_ca_psi_tables(const double* s, double* psi, double* dpsi) const;
    /// kRayWtd_NoKernel_NoQuad's gradient and (optionally) its free energy Int Phi.
    void wda_ca_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const;
    /// kRayWtd_NoKernel_NoQuad's Hessian-vector product.
    void wda_ca_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const;
    WdaExactReport wda_exact_;
    bool wda_exact_ray_ = false;   ///< see Backends::wda_exact_ray
    Backends::WdaExactN0Min n0min_opts_;              ///< see Backends::wda_exact_n0min
    Backends::WdaExactS0 s0_opts_;                  ///< see Backends::wda_exact_s0
    bool stationary_opt_ = false;                     ///< see Backends::wda_exact_stationary_gauge
    bool stationary_g_ = false;                       ///< the stationary gauge is in use (decided in check_wda_exact)
    /// perf_kwda: the mixture ray integrals' Gauss nodes per cell packing band (built and validated in check_wda_exact;
    /// off = every cell uses the provider's ray_integrals, 24 nodes, exactly as before)
    struct RayNodeBands {
        bool on = false;
        std::vector<double> v;                 ///< pi/6 d_a^3, the packing per unit density of species a
        static constexpr int kBands = 5;
        double cut[kBands] = {0.05, 0.1, 0.15, 0.2, 0.45};   ///< eta < cut[k] uses n[k] nodes; beyond (or s_a < 0): 24
        int n[kBands] = {6, 8, 10, 12, 16};
    };
    RayNodeBands ray_bands_;
    bool ray_bands_opt_ = true;                       ///< see Backends::wda_exact_ray_bands
    int ray_nodes_at(const double* s) const;
    void mixture_ray_integrals(const double* s, double* Lam, double* F, double* dLam, double* dF, double* d2Lam,
                               double* d2F) const;
    /// kModelSmth_ModelAllRho_dSmthSet: the route add-on Phi_R (ENGINE_REFREE_DESIGN.md) is on, and its shape S
    /// (null = w * w).  df = f_E - f_K with f_E the model's beta_f_tail and f_K the tables' ray free energy.
    bool refree_ = false;
    std::unique_ptr<TailBackend> refree_shape_;
    bool refree_on_kwda_ = false;                     ///< see Backends::refree_on_kwda
    bool refree_diag_ = false;                        ///< see Backends::refree_shape_diagonal
    bool refree_ray_reduced_ = true;                  ///< see Backends::refree_ray_reduced
    bool ray_bulk_ready_ = false;                     ///< the provider's reduced ray bulk is prepared
    /// Phi_R's per-cell derivatives at the last Hessian state (2026-11-27): g, H, T of df and its FULL fourth tensor,
    /// which depend on s alone, so the inner iterations of one Newton step reuse them instead of re-evaluating f_E
    /// and f_K for every H v.  Keyed on rho bit for bit; q4ok = 0 where the fourth had to be differenced (no closed
    /// form at that cell), which then stays per call.
    struct RefreeHessCache {
        Field rho;
        bool valid = false;
        std::vector<double> g, H, T, Q4;
        std::vector<char> q4ok;
    };
    mutable RefreeHessCache rhc_;
    std::shared_ptr<const FeWda2Setup> fewda2_setup_;   ///< Backends::fewda2, until init builds fewda2_
    std::unique_ptr<FeWda2> fewda2_;                     ///< kModelWtd2_Pot_dRho_ResMf's two channels
    /// the MIXTURE path (ENGINE_REFREE_DESIGN.md §5c): compatible core channels on a common scalar basis, the
    /// constant-weight tables (the exterior beta u) in wdaexact's form, and the route channel
    std::unique_ptr<RefreeMixture> rmix_;
    std::vector<std::unique_ptr<TailBackend>> rmix_V_;      ///< one diagonal stencil per core channel
    std::vector<std::size_t> rmix_const_;                    ///< tables with a constant weight
    std::vector<double> rmix_const_lam_;                     ///< their (constant) weights
    std::vector<double> refree_region_hi_;
    double refree_region_total_ = 0.0;
    std::shared_ptr<const RefreeSpectral> refree_spectral_;
    void setup_refree_mixture();
    /// the mixture path's ONE smoothing weight for every species: the normalised sphere of radius lambda * mean d
    /// (lambda = the tail radius scale), as the prototype's -- a species-dependent weight would break the identity
    /// "uniform second variation = K~ + m S for any w", which needs a common scalar w
    mutable std::unique_ptr<TailBackend> rmix_W_;
    mutable double rmix_W_R_ = -1.0;
    mutable double rmix_excursion_seen_ = 0.0;
    const TailBackend& rmix_weight() const;
    void refree_mix_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const;
    void refree_mix_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const;
    /// u = S * f (S applied per species; w * w when refree_shape_ is null).  `adjoint` uses the adjoint boundary.
    void refree_conv(const Field& f, const Boundary& b, Field& out) const;
    /// df = f_E - f_K and its derivatives at one composition s (any output may be null; H ns^2, T3 ns^3).
    /// `fk4` (ns^4, optional): also f_K's FULL fourth tensor from the same evaluation; returns whether it was filled
    /// (the N0-min polynomial or the ray closed form; false where f_K's fourth must be differenced)
    bool refree_delta(const double* s, double* f, double* g, double* H, double* T3, double* fk4 = nullptr) const;
    /// T3 -= the third partials of f_K (the ray free energy) at s, ns^3, in refree_delta's own arithmetic.
    void refree_k_third_subtract(const double* s, double* T3) const;
    /// The RAY f_K (kWDA_ray's bulk, f_K = Sum_t F_t s.m_t.s) and its partials to the third, plus the fourth contracted
    /// along d into Q (ns^3) when Q is given -- or, with d null, the FULL fourth tensor into Q (ns^4, index
    /// ((a ns + b) ns + c) ns + l) -- from ONE closed-form evaluation of the ray integrals
    /// (SeparableWeights::ray_F_high; 2026-11-27).  Any output may be null.  False, writing nothing, when there is an
    /// N0-min projection, no closed form, or the provider declines the cell -- the caller keeps its numerical path.
    bool refree_ray_fk(const double* s, double* f, double* g, double* H, double* T3, const double* d, double* Q) const;
    std::unique_ptr<HessianProjection> proj_;         ///< built by check_wda_exact for either projection bulk
    /// d2(beta f_HS)/drho_i drho_j of THIS functional's hard spheres (FMT flavour + the n3 wall), ns*ns, no ideal
    /// term -- the non-tail part of the bulk Hessian, shared by bulk_stability and the S_cc(0) bulk.
    void bulk_hessian_hard_spheres(const double* rho, double* H) const;
    mutable double proj_excursion_ = 0.0;
    /// kCompressSmth_ModelAllRho_dSmthSet projection bulks: record how far outside the fit domain `s` lies.
    void note_projection_excursion(const double* s) const;
    /// kCompressSmth_ModelAllRho_dSmthSet scratch, per table, kept between calls: T_t * rho, T_t * v, and the adjoint sources.
    mutable std::vector<Field> wx_n_, wx_dn_, wx_g_;
    /// The X1..X5 checks (see WdaExactReport); throws on a failure.
    void check_wda_exact();
    /// kCompressSmth_ModelAllRho_dSmthSet's gradient and (optionally) its free energy  Int Phi.
    void wda_exact_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const;
    /// kCompressSmth_ModelAllRho_dSmthSet's Hessian-vector product; `vb` is the direction's (zero-exterior) boundary.
    void wda_exact_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const;
    /// The bulk f, its gradient and its HESSIAN at a density vector, from the ray integrals.
    /// `H` is grad grad f, which equals K0 for one species and differs by the X3 violation for a
    /// mixture in ray mode -- the Hessian is what this functional's bulk actually has, so it is what
    /// `bulk_stability` must read.
    void wda_exact_bulk(const double* rho, double* f, double* grad, double* H) const;
    /// The tables' own ray free energy f_K and its derivatives (wda_exact_bulk without the route add-on).
    void wda_exact_bulk_kernel(const double* rho, double* f, double* grad, double* H) const;
    /// True for the rungs whose non-local kernel is the model's c^(2).
    bool uses_bulk_kernel() const { return cdft::uses_bulk_kernel(tail_kind_); }
    /// The weight `smooth()` applies.  Consulted ONLY there, so it is inert for
    /// kMfPotW_NoKernel_NoQuad, kMfDeltaW_NoKernel_NoQuad and kMfBulk_ModelBulk_dBulk, which never call it -- those rungs
    /// carry their weight in their own algebra.  kMfWtd_NoKernel_NoQuad does call it,
    /// and is refused a delta weight at construction, because that would not be
    /// a variant of it: it would BE kMfDeltaW_NoKernel_NoQuad under another name.
    TailWeight tail_weight_ = TailWeight::kSphere;
    /// The weight sphere's radius as a multiple of d, when a CONTINUOUS radius
    /// was asked for.  Negative means "not asked for", and that is the only
    /// state in which tail_weight_ decides -- so every run that does not set it
    /// takes exactly the path it took before.
    double tail_radius_scale_ = -1.0;
    /// set_tail_sphere_cell.  False = the analytic spectra, every run before 2026-10-28.
    bool tail_sphere_cell_ = false;
    bool kernel_local_ = false;
    FmtCubic fmt_cubic_ = FmtCubic::kStandard;
    double fmt_n3_cap_ = 0.0;   ///< set_fmt_n3_cap; 0 = off
    std::vector<double> cell_mask_;   ///< chi as 0.0 / 1.0 per cell; empty = the whole box

    /// Built only in the extended scalar form; its presence IS the branch, so
    /// there is one thing to test rather than a form enum read in five places.
    std::unique_ptr<FmtScalarCoeffs> scalar_coeffs_;

    /// K_ij(rhobar) = Sum_m lambda_m M_m,ij, and dK_ij/d rhobar_g as ns^3.
    /// Takes the density VECTOR for the same reason wda_weights does.
    /// ... and d2K_ij/d rhobar_a d rhobar_b as ns^4 ([(i ns + j) ns^2 + a ns + b]), when d2K is given.
    void wda_blend_moment(const double* rho, double* K, double* dK, double* d2K = nullptr) const;
    double residual_baseline(const double* rho) const;
    void   residual_baseline_grad(const double* rho, double* out) const;
    /// d^2 (residual_baseline) / drho_a drho_b -- constant, because every
    /// baseline is a quadratic form in rho.  Which quadratic form depends on
    /// the rung, and it MUST be read from here rather than restated: the
    /// Hessian once hardcoded the mean-field moment for both residual rungs,
    /// so kModelWtd_ModelBulk_dBulk_ResBulkQuad subtracted M where its own baseline used the model's
    /// c^(2), and the two differ by 30% at the test state.  Nothing caught it:
    /// the value and gradient were right, so the solver converged, and only
    /// min_hessian_eigenvalue -- the curvature diagnostic -- was reading a
    /// matrix that was not this functional's second derivative.
    double baseline_hessian(int a, int b, const double* rho) const;
    /// All ns^2 entries of the above from ONE blend -- what the per-cell Hessian loop uses.
    void baseline_hessian_matrix(const double* rho, double* H) const;
    /// The residual rungs' correction: its value, and its contribution to c^(1) in `out`.
    /// Both the gradient and `excess_potential` go through this -- they used to differ.
    double residual_correction(const Field& rho, Field& out) const;
    double residual_delta(const double* rho) const;
    /// Its gradient in rho, by central differences on a cheap scalar function.
    void residual_delta_grad(const double* rho, double* out) const;

    /// c_i(z) = [W^T dPhi/dn]_i + psi_i -- the excess part of the EL equation.
    void excess_potential(const Field& rho, Field& c) const;
};

// ══════════════════════════════════════════════════════════════════════════
//  Feeding the profile's OWN rhobar range back into the ladder
//
//  `build_wda_ladder` picks its ceiling from rho_b, which is all it can do:
//  it runs BEFORE the solve.  But the range that actually has to be covered is
//  the profile's rhobar range, and that is only known afterwards -- so the
//  32x default is a bet, and a profile that overshoots it still clamps.
//
//  Closing the loop is therefore: solve, measure, widen, re-solve.  The two
//  functions below are the judgement in that loop; the apps own the loop
//  itself because they own the solve.  Putting the DECISIONS here is the same
//  reason `build_wda_ladder` is shared -- two copies of "is this wide enough"
//  is how the two geometries end up answering it differently.
//
//  ── it does not always close, and that is a RESULT ────────────────────────
//  When the peak rhobar sits above the packing-fraction ceiling, no ladder can
//  cover it, because there is no homogeneous fluid there to tabulate.  The
//  clamp is then a statement about the FLUID, not about the table, and
//  widening would only manufacture a reference state that does not exist.
//  `widen_wda_ladder` stops and says so rather than climbing past eta_max.
// ══════════════════════════════════════════════════════════════════════════

/// Did the ladder cover the profile it was used on, and what would.
struct WdaCoverage {
    bool   applies = false;   ///< false for rungs with no reference table
    bool   covered = true;    ///< the peak rhobar was inside the ladder
    double max_rhobar = 0.0;
    double top_node = 0.0;
    int    clamped = 0, cells = 0;
    /// The largest TOTAL rhobar the solver's PATH visited, which is what the
    /// ladder had to cover -- not the converged profile's peak.
    double path_peak_rhobar = 0.0;
    /// The converged profile's peak, kept separately because `max_rhobar` is
    /// the larger of the two and a report that shows one twice says nothing.
    double endpoint_rhobar = 0.0;
    /// True when the path went higher than the endpoint, i.e. cells were
    /// clamped during the solve and the final profile does not show it.
    bool   path_exceeded_endpoint = false;
    /// The `scale_max` that would put the peak inside, with margin.
    double want_scale_max = 0.0;
    /// eta_max, not scale_max, is what stopped the ladder: raising scale_max
    /// changes nothing, and the clamp is about the fluid.
    bool   ceiling_is_eta = false;
    /// The MODEL stopped the ladder -- it could not solve that high.  Same
    /// conclusion, arrived at by measurement rather than by a guessed eta.
    bool   ceiling_is_model = false;
    std::string summary() const;
};

/// Measure one pass.  `margin` is headroom on the next ceiling, because the
/// next pass's profile is not this one's: a ladder sized to exactly the last
/// peak is likely to be exceeded again, and each retry costs a full rebuild.
WdaCoverage wda_coverage(const Functional& F, const Field& rho,
                         double margin = 1.25);

/// The cheapest ladder that can still LOCATE the profile's rhobar range.
///
/// The ceiling is a guess made before the solve, so the first build is the one
/// most likely to be at the wrong scale -- and it is also the most expensive
/// thing in the run (every node is a full radial quadrature per pair in 3D).
/// A scout pays for the coarsest legal ladder to find the range, and only then
/// builds the real one, once, at the right ceiling.
///
/// It is only worth it because the range is INSENSITIVE to the ladder that
/// measured it: peak rhobar 0.3065 on a 7-node ladder against 0.3064 on a
/// 14-node one.  A scout that had to be accurate about the answer would be no
/// cheaper than the answer.
///
/// Keeps `eta_max`, `scale_max` and any trajectory: those set WHERE it looks,
/// not how finely.
WdaLadderSpec scout_wda_spec(const WdaLadderSpec& full);

/// Adopt a measured composition trajectory into `spec`, or return false when
/// it is not worth another rebuild.
///
/// Refuses when the drift from the RESERVOIR is negligible (the straight path
/// is already right) and when the drift from the trajectory `spec` ALREADY
/// carries is negligible (the loop has converged).  Without the second test
/// the comparison is exact-float, every pass differs in the last bit, and the
/// loop runs to its cap rebuilding the whole table each time -- which is a
/// pass counter wearing a convergence test's clothes.
/// Both the total-density coordinates and the sampled density vectors must
/// agree within `tol` relative to their respective measured scales. Equal
/// vectors at different coordinates can interpolate different paths. This is
/// a convergence criterion on the sampled data, not a global path-error bound.
bool adopt_wda_ray(const Functional::WdaCompositionReport& cm,
                   WdaLadderSpec& spec, double tol = 1e-3);

/// Retune `spec` to the range the profile actually visited, in EITHER
/// direction, or return false when the ladder is already the right size.
///
/// Widening is the obvious half.  Tightening is the half that buys accuracy:
/// the blend is linear in rhobar between neighbours, so a ladder far wider
/// than the profile ever reaches spends its nodes on densities the fluid never
/// visits.  Growing into the physics cap is refused; tightening never is.
bool retune_wda_ladder(const WdaCoverage& cov, WdaLadderSpec& spec);

/// Move a cell-RDA window to the state a pass actually ended at, or return false
/// when the state is already well inside it.
///
/// The window is fixed for the length of a solve -- the functional has to be --
/// so following the state is a loop over passes, the same shape as
/// `retune_wda_ladder`.  `inner` is the fraction of the half-width the state may
/// wander before a rebuild is worth it: close to 1 rebuilds only on clamping,
/// close to 0 chases the last bit and never stops.
bool recentre_cell_rda_window(const Functional::CellRdaState& st, WdaLadderSpec& spec,
                          double inner = 0.5);

}  // namespace cdft
