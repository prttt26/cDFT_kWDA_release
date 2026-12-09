#pragma once
//  cdft::solve -- minimise the grand potential.
//
//  Both solvers drive the SAME residual, max |delta(beta Omega)/delta rho| over
//  the free cells, so their iteration counts and their answers are directly
//  comparable.  That residual has a convenient reading: since the
//  Euler-Lagrange map is rho_new = exp(mu - V - c) and the gradient is
//  ln rho + c + V - mu, the two are related by
//
//      grad = ln(rho / rho_new)
//
//  so the gradient residual is the log-ratio between a profile and its own EL
//  image -- scale-free, and meaningful for both a fixed-point iteration and a
//  minimiser.
//
//  ── the status is not ignorable ──────────────────────────────────────────
//  `SolveResult` is [[nodiscard]] and carries `converged`.  The prototype
//  discarded CG_DESCENT's return code and hard-set its own error flag to 0
//  (dft_LJ_FMSA_YK.cpp:6229), so a CG run could never report failure; several
//  of its documented "the run evaporated" outcomes would have been visible
//  immediately.

#include "cdft/functional.hpp"

#include <string>
#include <vector>

namespace cdft {

enum class SolverKind {
    kPicard,     ///< damped fixed-point iteration on the EL map
    kAnderson,   ///< the same map with Anderson acceleration
    /// Nonlinear conjugate gradient on xi = sqrt(rho).  A genuine MINIMISER
    /// rather than a fixed-point iteration, so it cross-checks the other two:
    /// they find a stationary point of Omega, this one descends to it, and the
    /// two answers agreeing is a much stronger statement than either alone.
    ///
    /// The square-root variable is not merely a positivity trick.  It removes
    /// the ideal term's singularity exactly: the gradient in xi is
    /// 2 xi (ln rho + ...), and 2 xi ln(xi^2) -> 0 as xi -> 0, so the objective
    /// is smooth all the way to an empty cell where the rho-gradient diverges.
    /// (The price is that xi = 0 becomes a spurious stationary point; starting
    /// from a positive profile avoids it, and the reported residual is still
    /// the rho-gradient, which would expose it.)
    kConjugateGradient,
    /// FIRE (Bitzek et al. 2006): damped molecular dynamics on xi = sqrt(rho).
    ///
    /// Also a minimiser, but GRADIENT-ONLY -- no line search, so it never
    /// evaluates Omega and the value-resolution question never arises.  It
    /// reaches the same tolerance as the fixed-point solvers while remaining a
    /// descent method.  The cost is more iterations on an easy problem, and no
    /// convergence proof.
    kFire,
    /// Newton-Krylov: Newton with a matrix-free Hessian and a CG inner solve.
    ///
    /// The fast one.  Picard and Anderson converge linearly; this converges
    /// QUADRATICALLY, so its outer iteration count is small and roughly
    /// independent of grid size.  It is affordable because a Hessian-vector
    /// product costs about one gradient evaluation -- the second derivative of
    /// Phi factorises through the SAME weight convolution the gradient uses.
    ///
    /// Like FIRE it never evaluates Omega: it backtracks on ||grad|| instead,
    /// so no line-search-on-values issue arises at all.
    kNewton,
};

/// Requests validate common controls and the actual algorithm's option group
/// before backend calls or profile changes, even for a zero outer budget.
/// Other algorithms' options are ignored. Direct entries also ignore kind.
/// Numeric domains below require finite values. Packing/model admissibility
/// and failures during evaluation remain the Functional's responsibility.
struct SolveOptions {
    SolverKind kind = SolverKind::kAnderson;
    int    max_iterations = 5000;   ///< nonnegative; zero permits no correction steps
    double tolerance      = 1e-10;  ///< strictly positive, on max |dOmega/drho|
    /// Use MINRES instead of CG for the Newton direction.
    ///
    /// ⚠ The two solve the SAME equation, H p = -g, and differ in what they can
    /// cope with.  CG needs H positive definite along its directions and is
    /// shifted to H + sigma I where it is not -- which restores a descent
    /// direction for OMEGA.  But the line search measures the merit ||g||,
    /// because g = 0 is a nonlinear SYSTEM, and near a fold those disagree:
    /// -g lowers Omega while raising ||g||.  MINRES minimises ||H p + g||, the
    /// first-order model of the merit itself, and is defined for a symmetric
    /// INDEFINITE operator, which P H P near a fold is.
    ///
    /// Off by default: on a positive-definite Hessian CG is cheaper per inner
    /// step and reaches the same answer.  Turn it on where a solve stalls with
    /// a small, representable step that the line search keeps rejecting.
    bool   minres         = false;
    /// Solve at fixed PARTICLE NUMBER instead of fixed chemical potential:
    /// one target per species, in molecules (not densities).  Empty = the
    /// grand-canonical problem this has always solved.
    ///
    /// ── why an ensemble is a solver option at all ───────────────────────
    /// Not for efficiency.  Below the critical temperature a pore's isotherm
    /// N(mu) is S-shaped, and its middle branch is a SADDLE of Omega -- stable
    /// against shape changes, unstable against particle exchange.  A
    /// grand-canonical solve cannot reach it, and worse, the outer branches
    /// END at the folds: measured on CH4 at 120 K, lambda_min falls 0.83 ->
    /// 0.44 over six points and the solution then ceases to exist, with max n3
    /// only 0.42, so it is not a domain problem and no amount of iterating
    /// helps.
    ///
    /// Constraining N removes the exchange direction, which is exactly the
    /// direction that was unstable: the middle branch becomes a MINIMUM of F
    /// at fixed N, and mu = dF/dN is read off rather than imposed.  N is
    /// monotone along the branch (4.7 -> 26.2 molecules over the measured
    /// range), so it is a good parameter and the loop unfolds without the
    /// machinery pseudo-arclength would need.
    ///
    /// The caveat is that same monotonicity: where N itself turns -- staged
    /// filling, more than one transition -- this is not enough and arclength
    /// is.  A run reports the mu it found so the assumption is checkable.
    ///
    /// ⭐ PER SPECIES.  An entry <= 0 marks that species FREE: its N is not
    /// imposed and the canonical projections leave it alone, so its mu is the
    /// reservoir's by construction.  Empty still means fully grand-canonical.
    ///
    /// That mode is what a MIXTURE's existence question wants.  With every
    /// species fixed you get n equations -- one mu per species -- along a path
    /// with one parameter, which is over-determined: the two nullclines cross
    /// the path at different places and a root off the path is invisible.  Fix
    /// one species and free the rest and it is one equation in one unknown, in
    /// which every grand-canonical solution appears as a root and none can be
    /// missed for lying off a ray.
    ///
    /// ⚠ `solve_arclength` REFUSES a partial mask rather than ignoring it: its
    /// continuation ray IS the N-vector, so a free species has no coordinate on
    /// it.  Newton, Picard and Anderson honour the mask. CG and FIRE reject
    /// a nonempty fixed_n request at the library seam.
    std::vector<double> fixed_n;
    double mixing         = 0.05;    ///< Picard damping alpha in (0,1]
    int    anderson_depth = 5;      ///< <= 0 disables history and ignores its parameters
    double anderson_beta  = 1.0;    ///< strictly positive; overrelaxation above 1 is allowed
    /// Oldest history columns are dropped until cond(DG) falls below this.  A
    /// converging Anderson iteration ALWAYS becomes ill conditioned -- the
    /// residual differences turn collinear -- and an unfiltered solve then
    /// returns a huge gamma that turns roundoff into the step.
    double anderson_max_cond = 1e8; ///< at least 1 when history is enabled
    /// Estimate the local curvature after convergence. A positive truncated
    /// Ritz value does not exclude an unexplored negative mode.
    ///
    /// Default OFF, and that is a cost decision rather than a judgement about
    /// how important it is: the check is a Lanczos on the Hessian, ~30 extra
    /// hessian_vector applications, which roughly doubles the cost of a Newton
    /// solve.  Turn it on for a production run or whenever the state point is
    /// anywhere near a spinodal; the trap it guards is described on
    /// SolveResult::min_eigenvalue.
    /// Honored by solve and the direct CG/FIRE/Newton/arclength entries.
    /// The diagnostic uses the full unconstrained density Hessian, even at fixed N;
    /// it is not a constrained-tangent or arclength stability classification.
    /// A positive budget is required when enabled on a nonempty active space,
    /// validated before objective evaluation or field changes. Disabled checks
    /// ignore this budget. An empty active space reports zero when checked.
    bool   check_minimum = false;
    int    minimum_check_iterations = 30;

    /// Roll back to the best iterate when the residual grows by more than this
    /// factor.  Anderson is deliberately non-monotone -- demanding descent
    /// every step would throw away most of its speed -- but unbounded growth is
    /// divergence, and without a safeguard the iteration walks away and never
    /// returns.
    double safeguard_factor = 1e3;  ///< at least 1; Picard and Anderson only

    // ── conjugate gradient ────────────────────────────────────────────────
    /// Strong-Wolfe constants.  c2 = 0.1 is the usual CG choice: a much tighter
    /// line search than gradient descent needs, because the conjugacy the
    /// method relies on is only meaningful if each step is close to exact.
    // Require 0 < cg_c1 < cg_c2 < 1.
    double cg_c1 = 1e-4;
    double cg_c2 = 0.1;
    int    cg_max_line_search = 40; ///< nonnegative; zero allows no search trials
    /// Hager-Zhang's approximate-Wolfe tolerance: every comparison of function
    /// VALUES in the line search is slackened by eps*|Omega|.
    ///
    /// This is the fix for CG's accuracy floor, and it targets the exact cause.
    /// The curvature condition compares derivatives and stays meaningful all
    /// the way down; the Armijo condition compares values, and near a quadratic
    /// minimum f(alpha) - f(0) is already at roundoff, so the test becomes a
    /// coin flip and the search reports failure while the iterate is still
    /// ~sqrt(eps) away.  Slackening the value comparisons by the size of that
    /// roundoff is what Hager & Zhang (2005) introduced approximate Wolfe
    /// conditions to do.
    ///
    /// Set to 0 to recover the strict strong-Wolfe search.
    double cg_eps = 1e-6;           ///< nonnegative
    /// Restart with steepest descent every this many iterations, in addition to
    /// the automatic restart when the direction stops being a descent one.
    /// A nonpositive value disables the periodic restart.
    int    cg_restart_every = 50;

    // ── FIRE ──────────────────────────────────────────────────────────────
    // The published constants (Bitzek et al. 2006); dt_start is in units of
    // the xi variable, so it is the one parameter that is problem-scaled.
    // Require 0 < dt_start <= dt_max, alpha_start and f_alpha in [0,1],
    // f_inc >= 1, 0 < f_dec < 1 and n_min >= 0.
    double fire_dt_start   = 0.02;
    double fire_dt_max     = 0.30;
    double fire_alpha_start = 0.10;
    double fire_f_inc      = 1.10;
    double fire_f_dec      = 0.50;
    double fire_f_alpha    = 0.99;
    int    fire_n_min      = 5;

    // ── Newton-Krylov ─────────────────────────────────────────────────────
    /// Cap on inner CG iterations per Newton step.  The Eisenstat-Walker
    /// forcing term normally stops it long before this. Nonnegative; zero
    /// permits no inner iterations. Arclength consumes this same budget.
    int    newton_max_inner = 200;

    /// Cap on the Eisenstat-Walker forcing term: eta = min(forcing, sqrt(merit)).
    ///
    /// ⚠ 0.5 is the textbook value and it DEADLOCKS on a stalling solve.  The
    /// forcing term is meant to loosen the inner solve while the outer one is
    /// far away and tighten as it closes in -- but it reads the merit to decide,
    /// so a merit that stops falling freezes eta too.  Measured on IRMOF-1's
    /// unstable branch at fixed N: merit stuck at 9.518e-03 gives eta = 0.098,
    /// the inner solve removes only 90 % of the linear residual, and the
    /// remaining 10 % is enough that the Newton direction is no longer a descent
    /// direction for ||g||, so all 40 backtracks are rejected and the solve
    /// reports "stalled" at residual 1.28e-04 with 1650 of its 2000 iterations
    /// unused.  The Hessian is not the problem there: it agrees with a central
    /// difference of the gradient to a relative 1e-09.
    double forcing = 0.5;          ///< in [0,1); zero requests the tightest inner solve

    bool   verbose        = false;
};

struct [[nodiscard]] SolveResult {
    bool   converged  = false;

    /// A Ritz estimate of the smallest eigenvalue of the SCALED Hessian
    /// D^{1/2} H D^{1/2} at the converged point, or NaN if it was not computed
    /// (`check_minimum` off, or the run did not converge). A positive estimate
    /// with a truncated budget does not certify positive definiteness; see
    /// Functional::min_hessian_eigenvalue for its domain and limitations.
    /// This remains unconstrained even when fixed_n is nonempty, so it need
    /// not classify a minimum on the fixed-number tangent space.
    ///
    /// This exists because "the solver converged" is NOT evidence of a
    /// physical solution and the failure is silent.  Picard cannot sit on a
    /// saddle -- it slides off -- but Newton and Anderson are quasi-Newton
    /// methods on grad(Omega) = 0, where a saddle is a perfectly good root.
    /// Measured on a uniform state with lambda_min = -1.168: Picard leaves for
    /// a different branch (rho_1 = 0.707) while Anderson converges back onto
    /// the saddle and reports success.  Two solvers, two answers, no warning
    /// from either.
    ///
    /// Scaled rather than raw by Sylvester's law of inertia: the signs are the
    /// same, but the raw Hessian carries diag(1/rho) ~ 1e40 beside a soft wall
    /// and the Lanczos returns garbage (measured -1e64).
    ///
    /// Local curvature cannot detect metastability: both measured
    /// capillary-condensation branches have positive local curvature. Their
    /// grand potentials must be compared separately.
    double min_eigenvalue = std::numeric_limits<double>::quiet_NaN();

    /// True exactly when the computed Ritz estimate is positive. This is a
    /// diagnostic flag, not a positive-definiteness or equilibrium certificate.
    /// False includes nonpositive curvature and an uncomputed estimate.
    bool   is_minimum = false;
    /// CG only: the line search could no longer reduce Omega, so the iteration
    /// stopped before reaching `tolerance`.
    ///
    /// With the default `cg_eps` this should be rare.  It is what a STRICT
    /// Wolfe search does near a quadratic minimum: an error d in rho costs only
    /// ~d^2 in Omega, so once d^2 is under the last bit of Omega the Armijo
    /// test is deciding on roundoff.  Measured with cg_eps = 0: CG stalls at
    /// |drho/rho| ~ 9e-8 with an Omega already BIT-IDENTICAL to the answer.
    ///
    /// That barrier is removable, and `cg_eps` removes it -- slackening the
    /// value comparisons by eps*|Omega| (Hager & Zhang's approximate Wolfe
    /// conditions) takes the same solver to 2e-14, four million times better.
    /// A stall with cg_eps > 0 therefore means something else: a bad search
    /// direction, or a point that is not a minimum.
    bool   stalled    = false;
    /// Set with `stalled`: the state at the moment the line search gave up on
    /// the steepest-descent direction.  Without these two numbers "stalled" is a
    /// black box, and "Omega is flat to the last bit" cannot be told apart from
    /// "the line search is too strict" or "the gradient is noisy" -- which have
    /// nothing in common as fixes.  |g|^2 and Omega at that iterate.
    /// Line searches that fell back to steepest descent because the computed direction
    /// was uphill for the MERIT.  Non-zero means the inner solve is returning directions
    /// the merit does not accept -- worth looking at even when the solve converged.
    int steepest_descent_steps = 0;
    double stall_gg    = 0.0;
    double stall_omega = 0.0;
    int    iterations = 0;
    double residual   = 0.0;
    double omega      = 0.0;
    /// How many Anderson steps were rejected and replaced by a damped Picard
    /// step.  Reported rather than silent: a large count means the
    /// acceleration is not helping and the profile is probably far from the
    /// basin, which is worth knowing.
    int    anderson_fallbacks = 0;
    /// The smallest Picard damping the run had to back off to in order to keep
    /// the trial inside the functional's domain.  Equal to `mixing` when no
    /// backtracking was needed.  Reported rather than silent: the prototype's
    /// answer to the same problem was a permanent `exp(80(n3-0.7))` barrier and
    /// an n3 clamp, which changed the functional being minimised without saying
    /// so.  Backtracking changes only the step length.
    double min_damping = 1.0;
    /// How many iterations needed any backtracking at all.
    int    damping_backoffs = 0;
    /// How many history columns the conditioning filter discarded.
    int    anderson_history_drops = 0;
    /// How many times the iteration was rolled back to its best point.
    int    rollbacks = 0;
    /// CG and FIRE: total functional evaluations, and steepest-descent restarts.
    int    evaluations = 0;
    int    cg_restarts = 0;
    /// FIRE only: how many times the velocity was reset, either because the
    /// system started climbing or because a step left the functional's domain.
    int    fire_freezes = 0;
    /// Newton only: total inner CG iterations, line-search backtracks, and how
    /// many Newton steps hit negative curvature (i.e. the local quadratic model
    /// had no minimum along the search direction -- a saddle-like region).
    int    newton_inner = 0;
    int    newton_backtracks = 0;
    int    newton_neg_curvature = 0;
    /// Newton with the CG inner solver only: how many Newton steps' inner CG ran out of
    /// `newton_max_inner` without reaching its forcing target.  That is the signature of an
    /// operator CG is not defined for (indefinite or near-singular); the direction it returns is
    /// then not a Newton direction, the line search refuses it, and the solve reports `stalled`
    /// with the budget mostly unused.  A caller seeing this should retry with MINRES from the
    /// same iterate before trying anything else -- measured on a test-particle state where
    /// three consecutive steps hit 100/200 with |Hp+g| 200x its target: MINRES converged.
    int    newton_inner_exhausted = 0;

    std::string summary() const;
};

/// Iterates `rho` in place.  Non-free cells are left exactly as given.
/// Dispatches on `opt.kind`; this is the one entry point callers need.
/// rho must match grid/species cardinality, with finite nonnegative entries
/// including excluded cells. Zero active entries are admitted; they do not
/// certify that a minimizer can escape a square-root zero. Constrained species
/// need positive finite active mass and representable initial normalization.
/// Malformed requests throw std::invalid_argument before backend evaluation or
/// field changes. A supplied dispatch kind must name a defined SolverKind.
/// Nonfinite objective or active gradient data at a current state throw
/// std::domain_error before convergence or iteration. Picard/Anderson check a
/// proposed state on the next evaluation, so that error can leave rho at the
/// proposal. CG/FIRE/Newton reject nonfinite trial evaluations and backtrack.
/// Model-thrown exceptions retain their own propagation; these checks do not
/// certify arbitrary Hessian data or global convergence.
SolveResult solve(const Functional& F, Field& rho, const SolveOptions& opt = {});

/// The conjugate-gradient minimiser, reachable directly as well as through
/// `solve`.  Separate because it is a different kind of algorithm, not a
/// variation on the fixed-point iteration. Direct entries honor check_minimum
/// with the same validation and report semantics as solve.
SolveResult solve_cg(const Functional& F, Field& rho, const SolveOptions& opt = {});

/// FIRE, likewise reachable directly.
SolveResult solve_fire(const Functional& F, Field& rho, const SolveOptions& opt = {});

/// Newton-Krylov, likewise.
SolveResult solve_newton(const Functional& F, Field& rho, const SolveOptions& opt = {});

/// ONE pseudo-arclength step along a fixed-N branch, with the parameter free.
///
/// ⭐ FOR CROSSING A FOLD, which no solver of H p = -g can do: there H is
/// singular and g has a component outside its range, so that equation is
/// INCONSISTENT and even MINRES returns a near-zero step with a large residual.
/// Making the parameter an unknown removes the singularity -- the extended
/// system stays nonsingular exactly where the original one is not.
///
/// The branch is parameterised as N_i(t) = A_i + t * d_i, so `t` is position
/// along the ray the fixed-N ladder was walking.  `rho` and `t` are in/out: on
/// entry the previous point, on exit the next one.  `t_dot` is the tangent's
/// parameter component from the previous step, used only for the predictor and
/// to keep the direction of travel.
///
/// With a usable secant, `ds` is the step in the mixed Euclidean metric of
/// active densities and t. The corrector satisfies the fixed unit-secant
/// hyperplane as well as the projected field equations. Two symmetric bordered
/// MINRES solves implement this generally nonsymmetric constraint.
///
/// ⭐ `rho_prev`/`t_prev` are the PREVIOUS converged point on the branch, and
/// supplying them is what lets the step turn a fold.  Without a tangent the
/// predictor can only rescale rho to the new N, so +ds and -ds start from
/// essentially the same profile and the corrector returns to the same branch --
/// measured on IRMOF-1 at the upper fold, ds = +0.02 and ds = -0.02 both landed
/// at t > t0 (83.8697 and 83.8890) when the branch continues at t < t0.  The
/// two branches meeting at a fold are separated in RHO, not in t, so only a
/// predictor that moves rho can pick one.  The secant through the last two
/// converged points is that tangent, and it stays well defined at the fold
/// where the true tangent's t-component vanishes.
///
/// Pass nullptr to fall back on the rescale-only predictor. A zero or
/// numerically unusable secant takes the same fallback: predict t + ds for
/// t_dot >= 0, or t - ds otherwise, and normalize rho to its ray numbers,
/// then correct the canonical field
/// at that fixed parameter. Here ds is a parameter step, not mixed arclength;
/// this bootstrap does not claim to turn a fold. A zero correction budget
/// returns the predictor without certifying convergence.
///
/// A and d must have one finite entry per species, with A_i + t*d_i > 0.
/// ds and tolerance must be finite and positive; max_iterations nonnegative.
/// rho must match the grid, be finite and nonnegative, and carry positive
/// active mass for every species. A supplied previous profile must match rho
/// and be finite and nonnegative, with finite t_prev. A nonempty fixed_n is
/// an all-positive mask; the ray determines the actual particle numbers.
/// Invalid inputs or predictors throw std::invalid_argument before changing
/// rho or t. Corrector trials outside the positive-N ray are backtracked.
/// check_minimum validates its budget before prediction and, after convergence,
/// reports the full unconstrained density-scaled Hessian at the returned field.
/// It neither classifies fixed-number tangent stability nor observes the
/// bordered continuation operator. Disabled or unconverged checks retain NaN
/// and a false is_minimum flag, including zero-budget predictors.
/// newton_max_inner must be nonnegative; other algorithms' controls, including
/// forcing and kind, are ignored. Current and predicted particle normalization
/// must have positive finite mass/integral/scale and finite normalized densities.
/// The normalized active mass and particle integral must also remain positive
/// and finite; a positive scale alone does not prevent underflow to an empty field.
/// Prediction and normalization are checked in temporary storage before either
/// output is committed.
/// Nonfinite objective or projected gradient at a current predictor/corrector
/// throws std::domain_error. Nonfinite candidate evaluations are backtracked.
/// Final objective/gradient data are checked before publishing a result.
SolveResult solve_arclength(const Functional& F, Field& rho, double& t,
                            const std::vector<double>& A,
                            const std::vector<double>& d,
                            double ds, double t_dot,
                            const SolveOptions& opt = {},
                            const Field* rho_prev = nullptr,
                            double t_prev = 0.0);

/// The residual norm the solvers compare against `tolerance`: max |g| over the free
/// entries. Requires grid/species cardinality; wrong shape throws
/// std::invalid_argument. NaN on any active entry dominates infinity, either
/// signed infinity yields +infinity, excluded entries are ignored, and an
/// empty active set has norm zero. This alone does not certify finite energy.
///
/// Exposed only so `test_newton` N-0 can gate the NaN rule directly.  It is worth a
/// public name because the alternative -- reaching it through a whole solve -- would
/// test the rule only where a solve happens to produce a NaN, and the rule has to hold
/// everywhere.
double residual_norm(const Functional& F, const Field& g);

}  // namespace cdft
