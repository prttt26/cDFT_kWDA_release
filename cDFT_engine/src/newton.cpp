//  Newton-Krylov: the fast solver.
//
//  Solves grad(Omega) = 0 by Newton's method with the Hessian applied
//  matrix-free and the linear system solved by CG.  CG rather than GMRES
//  because the Hessian is a second derivative and therefore symmetric -- half
//  the work and none of the restart machinery.
//
//  ── why this is the answer to "faster" ──────────────────────────────────
//  Picard and Anderson converge LINEARLY: the error shrinks by a fixed factor
//  per iteration, and that factor gets worse as the state approaches an
//  instability.  Newton converges QUADRATICALLY -- the number of correct digits
//  doubles each step -- so the outer iteration count is small and, unlike the
//  others, roughly independent of grid size.
//
//  The reason it is affordable here is that a Hessian-vector product costs
//  about one gradient evaluation: Phi depends on rho only through the weighted
//  densities, so the second derivative factorises into the SAME weight
//  convolution and the SAME adjoint the gradient already performs, with a 6x6
//  matrix in between (Functional::hessian_vector).  Nothing is assembled and
//  nothing is finite-differenced.
//
//  ── the merit function is the GRADIENT, not Omega ───────────────────────
//  Deliberate, and it is what keeps Newton out of CG's accuracy trap.  A line
//  search that compares Omega cannot resolve steps below sqrt(eps) in rho,
//  because Omega is quadratic at the minimum.  Backtracking on ||grad|| instead
//  -- standard practice for Newton-Krylov, where the problem is read as
//  F(rho) = 0 -- means the solver never evaluates Omega at all and runs to the
//  precision of the gradient, like the fixed-point solvers.
//
//  ── the forcing term ────────────────────────────────────────────────────
//  The inner CG is stopped early, at ||H p + g|| <= eta ||g|| with
//  eta = min(0.5, sqrt(||g||)) (Eisenstat-Walker).  Solving the linear system
//  accurately when the current point is far from the solution is wasted work:
//  the Newton direction is only as meaningful as the local quadratic model.
//  eta -> 0 as the iteration converges, which is what preserves the quadratic
//  rate at the end.

#include "solver_diagnostics.hpp"
#include "solver_request.hpp"
#include "solver_evaluation.hpp"
#include "cdft/solver.hpp"

#include "canonical.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace cdft {
namespace {

double dot_free(const Functional& F, const Field& a, const Field& b) {
    double s = 0.0;
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = F.grid().index(k, i);
            if (F.active(k, i)) s += a[q] * b[q];
        }
    return s;
}

double max_free(const Functional& F, const Field& a) { return residual_norm(F, a); }

}  // namespace

// ── the fixed-N projection ────────────────────────────────────────────────
//
// The canonical residual is the grand one with its MEAN removed, per species:
// mu enters Omega's gradient as a constant, so at fixed N that constant is no
// longer given -- it is whatever makes the constraint hold, and the equation to
// satisfy is only the part of the gradient that a constant cannot absorb.
//
// The same projection applied to the STEP keeps the iterate on the constraint
// surface, so N never has to be restored afterwards.
void project_out_mean(const Functional& F, Field& v,
                      const std::vector<double>& fixed_n) {
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i) {
        if (!n_is_fixed(fixed_n, i)) continue;   // free species: mu IS given
        double s = 0.0;
        int m = 0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) { s += v[F.grid().index(k, i)]; ++m; }
        if (m == 0) continue;
        const double avg = s / m;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) v[F.grid().index(k, i)] -= avg;
    }
}

/// Remove the constraint direction from a STEP or a preconditioned direction,
/// in the preconditioner's own metric: subtract a multiple of rho rather than a
/// constant.
///
/// Both keep the active-cell sum at zero, so either satisfies the constraint.
/// They are not interchangeable.  M^{-1} = diag(rho) exists to make the step
/// PROPORTIONAL to rho, because the ideal term's derivative is ln rho and a
/// cell at rho_b e^-50 tolerates a step of its own size and nothing larger.
/// Subtracting a constant from such a cell is a step astronomically bigger than
/// the density there -- measured, it drove the first trial's merit from 1.34 to
/// 5.4e+02 while |p| itself stayed at 1.3e-03.
void project_out_rho(const Functional& F, const Field& rho, Field& v,
                     const std::vector<double>& fixed_n) {
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i) {
        if (!n_is_fixed(fixed_n, i)) continue;   // free species: N may move
        double sv = 0.0, sr = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) {
                const std::size_t q = F.grid().index(k, i);
                sv += v[q];
                sr += rho[q];
            }
        if (!(sr > 0.0)) continue;
        const double c = sv / sr;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) {
                const std::size_t q = F.grid().index(k, i);
                v[q] -= c * rho[q];
            }
    }
}

/// The ADJOINT of project_out_rho: subtract the rho-WEIGHTED mean, a constant.
///
/// P = I - rho 1^T/(1^T rho) is oblique, so the operator CG must see is
/// P^T H P, and P^T v = v - (sum rho_j v_j)/(sum rho) is a constant shift, not
/// the plain mean.  Using the orthogonal projector on the output while using
/// the oblique one on the input makes the operator non-symmetric, and CG on a
/// non-symmetric operator does not converge -- measured, the branch stopped at
/// N = 32 while lambda_min was still 6e-02 and nothing physical had ended.
void project_out_weighted_mean(const Functional& F, const Field& rho, Field& v) {
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i) {
        double sv = 0.0, sr = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) {
                const std::size_t q = F.grid().index(k, i);
                sv += rho[q] * v[q];
                sr += rho[q];
            }
        if (!(sr > 0.0)) continue;
        const double c = sv / sr;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) v[F.grid().index(k, i)] -= c;
    }
}

/// Scale each species so its active cells hold exactly N_i molecules.
void impose_n(const Functional& F, Field& rho, const std::vector<double>& N) {
    const int nc = F.grid().n(), ns = F.n_species();
    const double dv = F.grid().cell_measure();
    for (int i = 0; i < ns; ++i) {
        if (!n_is_fixed(N, i)) continue;         // free species: leave it alone
        double s = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) s += rho[F.grid().index(k, i)];
        if (!(s > 0.0)) continue;
        const double f = N[static_cast<std::size_t>(i)] / (s * dv);
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) rho[F.grid().index(k, i)] *= f;
    }
}



namespace {

// ⚠ MERGE (2026-09-16): main added a second copy of this next to
// residual_norm while this branch grew one here.  Keeping both is a redefinition
// error, so there is one, and it adopts main's `in_domain` over this branch's
// `max_packing(rho) < 1.0`.  They are the SAME test for every rung this branch
// measured -- functional.hpp says so -- but in_domain also covers the SC cell
// RDA, whose domain has a second boundary that max_packing cannot see.
bool representable(const Functional& F, const Field& rho) {
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i) && !(rho[F.grid().index(k, i)] > 0.0)) return false;
    return F.in_domain(rho);
}

// ── pseudo-arclength: the bordered system ──────────────────────────────────
//
// ⭐ WHY MINRES CANNOT FINISH THE JOB ALONE, and this can.  At a fold H is
// singular AND g has a component outside its range, so H p = -g is
// INCONSISTENT -- MINRES then correctly returns a least-squares step, which is
// nearly zero while the residual stays large.  Measured on IRMOF-1: |p| =
// 2.0e-06 with residual 3.09e-04, bit-identical at inner caps of 200, 1000 and
// 3000, so it was converging and not running out of room.
//
// Making the PARAMETER an unknown removes the singularity.  Counting degrees of
// freedom, the system is square:
//
//   equations   P[dF/drho] = 0        (n-1)*ns   (the mean is projected out)
//               int rho_i = N_i(t)    ns         (restoring exactly those)
//               arclength             1
//   unknowns    rho (n*ns) + t (1)
//
// ⚠ The extended matrix [J a; b^T c] is NOT symmetric for a general border b,
// which would force GMRES.  Taking b = a makes it the symmetric saddle-point
// form [J a; a^T c], and MINRES applies -- while it stays NONSINGULAR where J
// alone is singular, provided a lies outside J's range, which at a fold is
// exactly the case: J's null direction is the one that changes N, and a is what
// changing N does to the gradient.
//
// The border a = P H e, where e is the constant field per species that carries
// dN/dt: one Hessian-vector product, computed once per step.
struct Bordered {
    Field x;
    double t = 0.0;
};

namespace {

double bdot(const Functional& F, const Bordered& a, const Bordered& b) {
    return dot_free(F, a.x, b.x) + a.t * b.t;
}

}  // namespace

/// Preconditioned MINRES on [J a; a^T c], with J = P H P.
///
/// Same recurrences as minres_direction; the only change is that every vector
/// carries one extra scalar and every inner product includes it.
int minres_bordered(const Functional& F, const Field& rho, const Bordered& rhs,
                    const Field& border, double corner, double eta,
                    int max_inner, Bordered& p) {
    const double corner_ = corner;

    const int nc = F.grid().n(), ns = F.n_species();
    const std::size_t n = rhs.x.size();
    p.x.assign(n, 0.0);
    p.t = 0.0;

    auto precondition = [&](const Bordered& in, Bordered& out) {
        out.x.assign(n, 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = F.grid().index(k, i);
                if (F.active(k, i)) out.x[q] = in.x[q] * rho[q];
            }
        project_out_rho(F, rho, out.x, {});
        // ⚠ The scalar block is preconditioned by IDENTITY, and that is only
        // correct because the CALLER has already scaled the border so that the
        // two blocks are commensurate in the M-metric.  See solve_arclength:
        // the field block is preconditioned by diag(rho), so the border has to
        // be normalised in THAT metric, ||a||_M = sqrt(<a, rho .* a>), not in
        // the Euclidean one.  Scaling by the Euclidean norm was tried and left
        // step.t at 4.7e-11 against the 4.2e-03 the constraint asked for.
        // Block-diagonal: diag(rho) on the field, 1/corner on the scalar.
        // The two blocks cannot be normalised by one factor -- c and ||a||_M^2
        // differ by nine orders here -- so each gets its own.
        out.t = corner_ > 0.0 ? in.t / corner_ : in.t;
    };
    auto apply = [&](const Bordered& in, Bordered& out) {
        F.hessian_vector(rho, in.x, out.x);
        project_out_mean(F, out.x, {});
        for (std::size_t q = 0; q < n; ++q) out.x[q] += in.t * border[q];
        out.t = dot_free(F, border, in.x) + corner * in.t;
    };

    Bordered r1, r2, y, v, w, w1, w2, Ay;
    r1 = rhs;
    r2 = r1;
    precondition(r1, y);
    double beta1 = bdot(F, r1, y);
    if (!(beta1 > 0.0)) return 0;
    beta1 = std::sqrt(beta1);

    w.x.assign(n, 0.0);  w.t = 0.0;
    w1 = w;  w2 = w;
    double oldb = 0.0, beta = beta1, dbar = 0.0, epsln = 0.0;
    double phibar = beta1, cs = -1.0, sn = 0.0;
    // ⚠ THE FORCING TERM IS MEASURED ON THE FIELD BLOCK ALONE.
    //
    // eta * ||rhs||_M is the natural choice and it is wrong here: the scalar
    // component of rhs is c * ds with c = <a, e> ~ 7e21, so ||rhs||_M came out
    // 4.2e9 while the field part was 5.98.  The stopping test was then
    // 0.5 * 4.2e9, which ANY step satisfies -- MINRES returned after one
    // iteration having solved the scalar row to a relative 1e-13 and left the
    // field rows at a relative 2.3, i.e. unsolved.  Measured exactly that:
    // "field 1.381e+01, scalar 4.240e+07 (rhs.t -3.579e+20)".
    //
    // The field rows are the equations being solved; the scalar row only says
    // how far along the branch to go.  So the target tracks the field.
    Bordered fonly;
    fonly.x = rhs.x;
    fonly.t = 0.0;
    Bordered Mf;
    precondition(fonly, Mf);
    const double field_norm = std::sqrt(std::max(0.0, bdot(F, fonly, Mf)));
    const double target = eta * (field_norm > 0.0 ? field_norm : beta1);

    int used = 0;
    for (int it = 0; it < max_inner; ++it) {
        const double sc = 1.0 / beta;
        v.x.assign(n, 0.0);
        for (std::size_t q = 0; q < n; ++q) v.x[q] = sc * y.x[q];
        v.t = sc * y.t;
        apply(v, Ay);
        if (it > 0) {
            const double c = beta / oldb;
            for (std::size_t q = 0; q < n; ++q) Ay.x[q] -= c * r1.x[q];
            Ay.t -= c * r1.t;
        }
        const double alfa = bdot(F, v, Ay);
        {
            const double c = alfa / beta;
            for (std::size_t q = 0; q < n; ++q) Ay.x[q] -= c * r2.x[q];
            Ay.t -= c * r2.t;
        }
        r1 = r2;
        r2 = Ay;
        precondition(r2, y);
        oldb = beta;
        const double bb = bdot(F, r2, y);
        beta = bb > 0.0 ? std::sqrt(bb) : 0.0;

        const double oldeps = epsln;
        const double delta = cs * dbar + sn * alfa;
        const double gbar  = sn * dbar - cs * alfa;
        epsln = sn * beta;
        dbar  = -cs * beta;
        double gamma = std::sqrt(gbar * gbar + beta * beta);
        if (!(gamma > 1e-300)) gamma = 1e-300;
        cs = gbar / gamma;
        sn = beta / gamma;
        const double phi = cs * phibar;
        phibar = std::fabs(sn) * phibar;

        w1 = w2;  w2 = w;
        for (std::size_t q = 0; q < n; ++q)
            w.x[q] = (v.x[q] - oldeps * w1.x[q] - delta * w2.x[q]) / gamma;
        w.t = (v.t - oldeps * w1.t - delta * w2.t) / gamma;
        for (std::size_t q = 0; q < n; ++q) p.x[q] += phi * w.x[q];
        p.t += phi * w.t;
        ++used;
        if (phibar <= target || !(beta > 0.0)) break;
    }
    return used;
}


/// Approximately solve H p = -g by preconditioned MINRES.
///
/// ⚠ WHY A SECOND INNER SOLVER EXISTS.  CG minimises the quadratic form and so
/// needs H positive definite along its search directions; where it is not, the
/// code above shifts to H + sigma I, which restores a descent direction FOR
/// OMEGA.  But Newton's line search here does not measure Omega -- it measures
/// the merit ||g||, because the equation being solved is g = 0, a nonlinear
/// SYSTEM and not a minimisation.  Near a fold those two disagree: the shifted
/// direction tends towards -g, and -g lowers Omega while raising ||g||.
///
/// Measured on IRMOF-1 at 170 K, one step past the low-N fold:
///   [ls] merit 5.79e-04, |p| 6.76e-03, 0 unrepresentable, 40 no-decrease,
///        first trial merit 1.43e-01 -- 247x the current one.
/// The step was small and representable; it simply went the wrong way for the
/// quantity being reduced.  Seven different ray directions all did the same,
/// and Anderson and Picard both stalled at the identical residual 4.63e-05 --
/// three independent algorithms agreeing is the signature of the PROBLEM, not
/// of one method.
///
/// MINRES minimises ||H p + g|| instead, which is exactly the first-order model
/// of the merit, and it is defined for a SYMMETRIC INDEFINITE operator -- which
/// P H P near a fold is.  So it needs no shift and returns a direction that
/// lowers the merit to first order whether or not H has negative eigenvalues.
///
/// The preconditioner is the same diag(rho), which is symmetric positive
/// definite on the active cells and therefore admissible for MINRES; as in CG
/// it is projected so the step stays in the constraint's null space.
///
/// Paige-Saunders recurrences, in the form that carries only what is needed.
int minres_direction(const std::vector<double>& fixed_n,
                     const Functional& F, const Field& rho,
                     const Field& g, double eta, int max_inner, Field& p) {
    const int nc = F.grid().n(), ns = F.n_species();
    const std::size_t n = g.size();
    p.assign(n, 0.0);

    auto precondition = [&](const Field& in, Field& out) {
        out.assign(in.size(), 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = F.grid().index(k, i);
                if (F.active(k, i)) out[q] = in[q] * rho[q];
            }
        if (!fixed_n.empty()) project_out_rho(F, rho, out, fixed_n);
    };
    auto apply = [&](const Field& in, Field& out) {          // out = P H P in
        F.hessian_vector(rho, in, out);
        if (!fixed_n.empty()) project_out_mean(F, out, fixed_n);
    };

    Field r1(n), r2(n), y(n), v(n), w(n, 0.0), w1(n, 0.0), w2(n, 0.0), Ay(n);
    for (std::size_t q = 0; q < n; ++q) r1[q] = -g[q];
    r2 = r1;
    precondition(r1, y);
    double beta1 = dot_free(F, r1, y);
    if (!(beta1 > 0.0)) return 0;                 // nothing to solve
    beta1 = std::sqrt(beta1);

    double oldb = 0.0, beta = beta1, dbar = 0.0, epsln = 0.0;
    double phibar = beta1, cs = -1.0, sn = 0.0;
    const double target = eta * std::sqrt(dot_free(F, g, g));

    int used = 0;
    for (int it = 0; it < max_inner; ++it) {
        if (it > 0 && it % 100 == 0)
            std::printf("            inner MINRES %4d/%d, |Hp+g| %.3e -> target "
                        "%.3e\n", it, max_inner, phibar, target);
        const double s = 1.0 / beta;
        for (std::size_t q = 0; q < n; ++q) v[q] = s * y[q];
        apply(v, Ay);
        if (it > 0) {
            const double c = beta / oldb;
            for (std::size_t q = 0; q < n; ++q) Ay[q] -= c * r1[q];
        }
        const double alfa = dot_free(F, v, Ay);
        {
            const double c = alfa / beta;
            for (std::size_t q = 0; q < n; ++q) Ay[q] -= c * r2[q];
        }
        r1 = r2;
        r2 = Ay;
        precondition(r2, y);
        oldb = beta;
        const double bb = dot_free(F, r2, y);
        beta = bb > 0.0 ? std::sqrt(bb) : 0.0;

        const double oldeps = epsln;
        const double delta = cs * dbar + sn * alfa;
        const double gbar  = sn * dbar - cs * alfa;
        epsln = sn * beta;
        dbar  = -cs * beta;

        double gamma = std::sqrt(gbar * gbar + beta * beta);
        if (!(gamma > 1e-300)) gamma = 1e-300;
        cs = gbar / gamma;
        sn = beta / gamma;
        const double phi = cs * phibar;
        phibar = std::fabs(sn) * phibar;

        w1 = w2; w2 = w;
        for (std::size_t q = 0; q < n; ++q)
            w[q] = (v[q] - oldeps * w1[q] - delta * w2[q]) / gamma;
        for (std::size_t q = 0; q < n; ++q) p[q] += phi * w[q];
        ++used;

        if (phibar <= target || !(beta > 0.0)) break;
    }
    return used;
}


/// Approximately solve H p = -g by preconditioned CG, stopping at the forcing
/// term or on negative curvature.
///
/// The preconditioner is the ideal-gas diagonal, M = diag(1/rho).  It costs
/// nothing, it is exactly the part of the Hessian that blows up as rho -> 0,
/// and it is what stops the nearly-empty cells next to a wall from dominating
/// the Krylov space.
int newton_direction(const std::vector<double>& fixed_n,
                     const Functional& F, const Field& rho, const Field& g,
                     double eta, int max_inner, Field& p, bool* neg_curv) {
    const int nc = F.grid().n(), ns = F.n_species();
    p.assign(g.size(), 0.0);
    Field r = g, z(g.size(), 0.0), d(g.size(), 0.0), Hd;
    for (std::size_t q = 0; q < r.size(); ++q) r[q] = -g[q];

    auto precondition = [&](const Field& in, Field& out) {
        out.assign(in.size(), 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = F.grid().index(k, i);
                if (F.active(k, i)) out[q] = in[q] * rho[q];   // M^{-1} = diag(rho)
            }
        // The preconditioner has to respect the constraint too.  diag(rho)
        // varies by orders of magnitude across the cell, so a residual with
        // zero mean does NOT have zero mean after it -- the search direction
        // then re-acquires the very component the projection removed, and CG
        // spends itself solving in the direction the constraint forbids.  This
        // is what made a well-scaled step (|p| = 5.5e-04, every trial point
        // representable) raise the residual from 1.3 to 2.5e+03.
        if (!fixed_n.empty()) project_out_rho(F, rho, out, fixed_n);
    };

    precondition(r, z);
    d = z;
    double rz = dot_free(F, r, z);
    const double target = eta * std::sqrt(dot_free(F, g, g));
    *neg_curv = false;

    int used = 0;
    for (int it = 0; it < max_inner; ++it) {
        // Progress, every 100 inner steps.  A Newton iteration at the WDA rung
        // is minutes of silence otherwise, and a run killed by a timeout then
        // leaves nothing to say whether it was converging or grinding.  Sparse
        // enough that a healthy solve (a few dozen inner steps) prints nothing.
        if (it > 0 && it % 100 == 0)
            std::printf("            inner CG %4d/%d, |Hp+g| %.3e -> target "
                        "%.3e\n", it, max_inner,
                        std::sqrt(std::fabs(dot_free(F, r, r))), target);
        F.hessian_vector(rho, d, Hd);
        // Inside the constraint's null space, not merely projected on the way
        // out.  H is nearly singular in the exchange direction near a fold, so
        // a CG that is allowed to explore it returns a step dominated by that
        // mode -- projecting afterwards leaves what remains contaminated, and
        // every trial point then fails representability.  P H P is the operator
        // the constrained problem actually has.
        // Plain mean, and it is not an oversight that this differs from the
        // preconditioner's projection.  In projected preconditioned CG the
        // residual and Hd live in the null space of 1^T -- an ORTHOGONAL
        // projection -- while the rho-weighted one belongs to the
        // preconditioner alone.  Making both rho-weighted "for symmetry" was
        // tried and breaks the method outright: N = 26, which converges in six
        // iterations here, stops converging at all.
        if (!fixed_n.empty()) project_out_mean(F, Hd, fixed_n);
        double dHd = dot_free(F, d, Hd);
        if (!(dHd > 0.0)) {
            // ── a soft mode, not a cliff ────────────────────────────────
            //
            // Bailing out here was right while non-positive curvature meant the
            // model had no minimum along d.  Approaching a FOLD it means
            // something else: H has an eigenvalue on its way through zero, and
            // the iteration stops with three inner steps taken and a direction
            // that goes nowhere.  Measured, that is the whole of what now
            // limits both temperatures -- 313 K stops at lambda_min = 4.5e-02
            // and 120 K at 9.4e-03, in each case with max n3 below 0.52, so
            // nothing has run out of domain and nothing physical has ended.
            //
            // Shifting to H + sigma I with sigma chosen to make this direction
            // positive is the standard trust-region answer.  It changes the
            // STEP, never the solution: sigma multiplies d, and at a stationary
            // point the step is zero whatever sigma is.  The shift is local to
            // the inner solve and is reported through neg_curv as before.
            const double dd = dot_free(F, d, d);
            if (dd > 0.0) {
                const double sigma = 1e-8 + 2.0 * std::fabs(dHd) / dd;
                for (std::size_t q = 0; q < Hd.size(); ++q) Hd[q] += sigma * d[q];
                dHd = dot_free(F, d, Hd);
            }
            *neg_curv = true;
            if (!(dHd > 0.0)) {          // shift did not rescue it: as before
                if (it == 0) p = z;
                break;
            }
        }
        const double alpha = rz / dHd;
        for (std::size_t q = 0; q < p.size(); ++q) {
            p[q] += alpha * d[q];
            r[q] -= alpha * Hd[q];
        }
        ++used;
        if (std::sqrt(dot_free(F, r, r)) <= target) break;
        precondition(r, z);
        const double rz_new = dot_free(F, r, z);
        const double beta = rz_new / rz;
        rz = rz_new;
        for (std::size_t q = 0; q < d.size(); ++q) d[q] = z[q] + beta * d[q];
    }
    return used;
}

}  // namespace

SolveResult solve_newton(const Functional& F, Field& rho, const SolveOptions& opt) {
    detail::validate_solver_request(F, rho, opt, SolverKind::kNewton);
    detail::validate_solver_diagnostics(F, opt);
    SolveResult res;
    Field g, p, trial, g_trial;

    const bool canonical = !opt.fixed_n.empty();
    if (canonical) impose_n(F, rho, opt.fixed_n);

    const double initial_value = F.value_and_gradient(rho, g);
    ++res.evaluations;
    if (canonical) project_out_mean(F, g, opt.fixed_n);
    detail::require_finite_solver_evaluation(F, initial_value, g);
    double merit = std::sqrt(dot_free(F, g, g));

    for (int it = 0; it <= opt.max_iterations; ++it) {
        res.iterations = it;
        res.residual = max_free(F, g);
        if (res.residual <= opt.tolerance) {
            res.converged = true;
            break;
        }
        if (it == opt.max_iterations) break;
        // Eisenstat-Walker forcing: solve the linear system only as accurately
        // as the current point deserves.  Computed BEFORE the report so the line
        // can carry it: a frozen eta is one of the two stalls named below.
        const double eta = std::min(opt.forcing, std::sqrt(merit));

        // One line per OUTER iteration.  These cost seconds to minutes each at
        // the WDA rung, so this is not chatter -- it is the only way to tell a
        // solve that is converging slowly from one that has stalled.
        //
        // ⚠ AND WHICH KIND OF STALL, which is why the counters are here and not
        // only in the end-of-solve report.  A residual frozen to four digits has
        // two causes that `residual` alone cannot separate:
        //
        //   * the forcing term locking up -- `eta` stops falling, so the inner
        //     solve stops being asked for a direction good enough to use; the
        //     knob is `--forcing`;
        //   * the line search refusing every step -- `bt` climbing by up to 40
        //     per iteration while the direction is computed and then thrown away;
        //     tightening `--forcing` there asks for a better inner solve when the
        //     OUTER step is what is being discarded, i.e. the wrong knob.
        //
        // `exh` is the third: CG running its whole budget without reaching the
        // forcing target is the signature of an operator CG is not defined for,
        // and the fix is MINRES rather than a bigger budget -- see the note on
        // `newton_inner_exhausted` in solver.hpp.
        //
        // These were all counted already; they were simply unreadable until the
        // solve ENDED, so a run that was killed took the diagnosis with it.  That
        // cost a real one: a stalled fixed-N solve at 208^3 was stopped to free
        // the machine, and the reason it stalled died with the process.  Stopping
        // a stalled run to save time should not cost the reason it stalled.
        std::printf("            newton %3d  residual %.3e  merit %.3e  eta %.2e"
                    "  inner %d  exh %d  bt %d\n",
                    it, res.residual, merit, eta,
                    res.newton_inner, res.newton_inner_exhausted,
                    res.newton_backtracks);

        // MINRES needs no negative-curvature flag: it is DEFINED for an
        // indefinite operator, so there is nothing to report as an exception.
        bool neg = false;
        const int inner_used = opt.minres
            ? minres_direction(opt.fixed_n, F, rho, g, eta,
                               opt.newton_max_inner, p)
            : newton_direction(opt.fixed_n, F, rho, g, eta,
                               opt.newton_max_inner, p, &neg);
        res.newton_inner += inner_used;
        if (neg) ++res.newton_neg_curvature;
        // CG ran the whole budget: it did not reach the forcing target (a CG that reaches it
        // breaks out early).  Counted so the caller can tell THIS stall from a line-search one.
        if (!opt.minres && inner_used >= opt.newton_max_inner) ++res.newton_inner_exhausted;
        if (canonical) project_out_rho(F, rho, p, opt.fixed_n);

        // Backtracking on ||grad||, never on Omega -- see the header note.
        double alpha = 1.0;
        bool ok = false;
        int n_unrep = 0, n_nodec = 0;
        double first_trial = -1.0;
        for (int t = 0; t < 40; ++t) {
            trial = rho;
            const int nc = F.grid().n(), ns = F.n_species();
            for (int i = 0; i < ns; ++i)
                for (int k = 0; k < nc; ++k) {
                    const std::size_t q = F.grid().index(k, i);
                    if (F.active(k, i)) trial[q] = rho[q] + alpha * p[q];
                }
            if (!representable(F, trial)) ++n_unrep;
            if (representable(F, trial)) {
                const double trial_value = F.value_and_gradient(trial, g_trial);
                ++res.evaluations;
                if (canonical) project_out_mean(F, g_trial, opt.fixed_n);
                const double m_trial = std::sqrt(dot_free(F, g_trial, g_trial));
                if (first_trial < 0.0) first_trial = m_trial;
                if (!(m_trial < (1.0 - 1e-4 * alpha) * merit)) ++n_nodec;
                // Armijo on the residual norm: any decrease at all, with a
                // small margin, is enough to guarantee progress.
                if (detail::finite_solver_evaluation(F, trial_value, g_trial) && m_trial < (1.0 - 1e-4 * alpha) * merit) {
                    rho = trial;
                    g = g_trial;
                    merit = m_trial;
                    ok = true;
                    break;
                }
            }
            alpha *= 0.5;
            ++res.newton_backtracks;
        }
        if (!ok) {
            if (std::getenv("CDFT_DEBUG_LS"))
                std::fprintf(stderr,
                    "  [ls] it=%d merit=%.6e |p|=%.6e rejected: %d unrepresentable,"
                    " %d no-decrease; first trial merit %.6e\n",
                    it, merit, max_free(F, p), n_unrep, n_nodec, first_trial);
            // ── STEEPEST DESCENT, before giving up ────────────────────────
            //
            // The direction above can be uphill FOR THE MERIT even where -g is not:
            // the merit is ||g||, so a direction needs p . H g < 0, which the inner
            // solve does not guarantee on an indefinite or badly scaled H.  Measured
            // on the delta-weight rung, at the point this used to stall: merit
            // 6.96e-05, |p| 6.57e-04, the first trial 110x WORSE, all 40 halvings
            // refused -- while -g lowers ||g||^2 by 15.6 % at alpha = 1 (g^T H g /
            // g^T g = +0.36 there, so it is a descent direction by a wide margin).
            // Anderson reached 1e-11 on the same problem, which is what said the
            // stall was the solver's and not the functional's.
            //
            // Trying -g costs one line search and is attempted ONLY here, where the
            // alternative is to stop.
            {
                double a2 = 1.0;
                for (int t = 0; t < 40 && !ok; ++t) {
                    trial = rho;
                    const int nc = F.grid().n(), ns = F.n_species();
                    for (int i = 0; i < ns; ++i)
                        for (int k = 0; k < nc; ++k) {
                            const std::size_t q = F.grid().index(k, i);
                            if (F.active(k, i)) trial[q] = rho[q] - a2 * g[q];
                        }
                    if (representable(F, trial)) {
                        const double trial_value = F.value_and_gradient(trial, g_trial);
                        ++res.evaluations;
                        if (canonical) project_out_mean(F, g_trial, opt.fixed_n);
                        const double m_trial = std::sqrt(dot_free(F, g_trial, g_trial));
                        if (detail::finite_solver_evaluation(F, trial_value, g_trial) && m_trial < (1.0 - 1e-4 * a2) * merit) {
                            rho = trial;
                            g = g_trial;
                            merit = m_trial;
                            ok = true;
                            ++res.steepest_descent_steps;
                            break;
                        }
                    }
                    a2 *= 0.5;
                    ++res.newton_backtracks;
                }
                if (ok) continue;   // the step was taken; go round again
            }
            // What the stall LOOKED like, for the summary: a tiny |g|^2 means Omega is
            // flat here and the iterate is as good as the arithmetic gets; a large one
            // means the line search refused a direction that still had slope.  These were
            // set on the CG path only, so every Newton stall reported "|g|^2 0.000e+00,
            // betaOmega/A 0.0000000000" -- a diagnostic that reads like a measurement and
            // was not one.
            res.stall_gg = dot_free(F, g, g);
            {   // the value at the stall, from the same call the gradient comes from
                Field gtmp;
                res.stall_omega = F.value_and_gradient(rho, gtmp);
            }
            res.stalled = true;
            break;
        }
        if (alpha < 1.0) res.min_damping = std::min(res.min_damping, alpha);
    }

    res.omega = detail::checked_solver_value(F, rho);
    detail::finish_solver_diagnostics(F, rho, opt, res);
    return res;
}


SolveResult solve_arclength(const Functional& F, Field& rho, double& t,
                            const std::vector<double>& A,
                            const std::vector<double>& d,
                            double ds, double t_dot,
                            const SolveOptions& opt,
                            const Field* rho_prev, double t_prev) {
    // Validate dimensions and the physical ray before indexing or changing outputs.
    const int nc = F.grid().n(), ns = F.n_species();
    auto refuse = [](const char* reason) {
        throw std::invalid_argument(std::string("solve_arclength: ") + reason);
    };
    if (A.size() != static_cast<std::size_t>(ns) || d.size() != A.size())
        refuse("ray shape: A and d need one entry per species");
    if (rho.size() != static_cast<std::size_t>(nc * ns)) refuse("profile shape: rho must match the grid and species count");
    if (!std::isfinite(t) || !std::isfinite(ds) || !(ds > 0.0)
        || !std::isfinite(t_dot) || opt.max_iterations < 0
        || !std::isfinite(opt.tolerance) || !(opt.tolerance > 0.0))
        refuse("controls: require finite t and direction, positive finite ds and tolerance, and nonnegative max_iterations");
    if (!opt.fixed_n.empty()) {
        if (opt.fixed_n.size() != A.size()) refuse("mask shape: fixed_n needs one entry per species");
        for (double x : opt.fixed_n)
            if (!std::isfinite(x) || !(x > 0.0)) refuse("partial mask: every species must be constrained; use Picard, Anderson or Newton for a partial mask");
    }
    auto positive_ray = [&](double parameter) {
        for (int i = 0; i < ns; ++i) {
            const double target = A[i] + parameter * d[i];
            if (!std::isfinite(target) || !(target > 0.0)) return false;
        }
        return true;
    };
    for (int i = 0; i < ns; ++i)
        if (!std::isfinite(A[i]) || !std::isfinite(d[i])) refuse("ray finite: A and d entries must be finite");
    if (!positive_ray(t)) refuse("target: A + t*d must be finite and strictly positive for every species");
    for (double x : rho)
        if (!std::isfinite(x) || x < 0.0) refuse("profile finite or nonnegative: rho entries must be finite and nonnegative");
    for (int i = 0; i < ns; ++i) {
        double number = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) number += rho[F.grid().index(k, i)];
        if (!std::isfinite(number) || !(number > 0.0)) refuse("capacity: each species needs positive finite density on active cells");
    }
    if (rho_prev) {
        if (rho_prev->size() != rho.size()) refuse("previous shape: the supplied previous profile must match rho");
        if (!std::isfinite(t_prev)) refuse("previous finite: the supplied previous profile and parameter must be finite and densities nonnegative");
        for (double x : *rho_prev)
            if (!std::isfinite(x) || x < 0.0) refuse("previous finite: the supplied previous profile and parameter must be finite and densities nonnegative");
    }
    detail::validate_solver_inner_budget(opt);
    detail::validate_solver_diagnostics(F, opt);
    std::vector<double> initial_numbers(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) initial_numbers[i] = A[i] + t * d[i];
    detail::validate_solver_normalization(F, rho, initial_numbers);
    SolveResult res;
    const double dv = F.grid().cell_measure();

    // e carries dN/dt as a density, normalised so that int e_i = d_i.  The
    // border is what the gradient does when N moves along the ray, a = P H e.
    //
    // ⚠ e IS PROPORTIONAL TO rho, NOT CONSTANT, and getting this wrong is what
    // made the whole extended system unusable.  impose_n rescales the profile,
    // so d rho / dN is proportional to rho by construction -- a uniform e says
    // instead that adding molecules fills every active cell equally, including
    // the ones at rho ~ 1e-28 deep inside the framework.  FMT's Hessian carries
    // a 1/rho diagonal there, so H e blew up: ||a|| measured 2.87e+24 and
    // ||a||_M 2.57e+15, MINRES spent its entire Krylov space on the scalar row,
    // and the profile did not move (|step.x| = 1.1e-25).
    //
    // With e proportional to rho, H e ~ e/rho = d_i/N_i is bounded, and the
    // border is the size the rest of the problem is.
    // The normalised secant, kept for the CORRECTOR as well as the predictor:
    // it is the row the arclength condition is measured in. Without a usable
    // secant, a zero field row and unit parameter row keep the corrector at
    // the rescale predictor's parameter.
    Field tangent;
    double tan_t = 0.0;

    Field e = F.grid().make_field(ns, 0.0);
    for (int i = 0; i < ns; ++i) {
        double sum = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) sum += rho[F.grid().index(k, i)];
        if (!(sum > 0.0)) continue;
        const double sc = d[static_cast<std::size_t>(i)] / (sum * dv);
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) {
                const std::size_t q = F.grid().index(k, i);
                e[q] = rho[q] * sc;
            }
    }

    // PREDICTOR.  ⭐ THE PREDICTOR IS WHAT TURNS THE FOLD, not the corrector.
    // Rescaling rho to the new N -- the fallback below -- moves the profile
    // only along e, so +ds and -ds begin from nearly the same point and the
    // corrector returns to the branch we came from: measured at IRMOF-1's upper
    // fold, both signs landed at t > t0 (83.8697 and 83.8890) although the
    // continuation lies at t < t0.  Two branches meeting at a fold are
    // separated in RHO at equal t, so the predictor has to move rho.
    //
    // The secant through the last two converged points is that direction.  It
    // needs no extra solve, it is correctly scaled (it IS a profile
    // displacement), and unlike the true tangent it stays well defined at the
    // fold, where the t-component goes to zero and the rho-component takes over.
    //
    // ⚠ The START point is kept, because the arclength condition is measured
    // FROM IT.  An earlier version wrote the scalar row as "pull t back to
    // t0 + ds", but the predictor has already set t to exactly that, so the row
    // had right-hand side zero, delta_t came out zero, and the whole thing
    // silently degenerated into the fixed-N solve it was meant to replace --
    // visible only as t coming out exactly t0 + ds to every digit.
    const double t0 = t;
    const Field rho0 = rho;
    const double sgn = (t_dot >= 0.0 ? 1.0 : -1.0);
    bool secant = false;
    Field predicted = rho;
    double predicted_t = t;
    if (rho_prev != nullptr && rho_prev->size() == rho.size()) {
        Field tang = rho0;
        for (std::size_t q = 0; q < tang.size(); ++q) tang[q] -= (*rho_prev)[q];
        const double dt_s = t0 - t_prev;
        // Mixed metric: the profile displacement and the parameter step are
        // added in quadrature, so `ds` is arclength in (rho, t) together.  Near
        // a fold the rho part dominates, which is the whole point.
        const double nn = std::sqrt(dot_free(F, tang, tang) + dt_s * dt_s);
        if (nn > 0.0 && std::isfinite(nn)) {
            const double sc = sgn * ds / nn;
            for (std::size_t q = 0; q < rho.size(); ++q)
                predicted[q] = rho0[q] + sc * tang[q];
            predicted_t = t0 + sc * dt_s;
            tangent = tang;
            for (std::size_t q = 0; q < tangent.size(); ++q) tangent[q] /= nn;
            tan_t = dt_s / nn;
            secant = true;
            if (std::getenv("CDFT_DEBUG_ARC"))
                std::fprintf(stderr,
                    "  [arc] secant tangent: |d rho| %.4e, dt %.4e, norm %.4e"
                    " -> predictor dt %.4e\n",
                    std::sqrt(dot_free(F, tang, tang)), dt_s, nn, sc * dt_s);
        }
    }
    if (!secant) {
        predicted_t = t0 + sgn * ds;
        // With no branch tangent, this is a parameter bootstrap, not a fold
        // step. Correct the canonical field at the predictor's fixed t.
        // A curvature row P H e can vanish even on an ideal one-cell system;
        // it then imposes the impossible equation 0 = ds and falsely stalls.
        tangent.assign(rho.size(), 0.0);
        tan_t = 1.0;
    }
    if (!std::isfinite(predicted_t) || !positive_ray(predicted_t))
        refuse("predictor target: the predicted A + t*d must be finite and strictly positive");
    for (double x : predicted)
        if (!std::isfinite(x) || x < 0.0) refuse("predictor profile: the predicted profile must be finite and nonnegative with positive active mass");
    for (int i = 0; i < ns; ++i) {
        double mass = 0.0;
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i)) mass += predicted[F.grid().index(k, i)];
        if (!std::isfinite(mass) || !(mass > 0.0)) refuse("predictor profile: the predicted profile must be finite and nonnegative with positive active mass");
    }
    {
        std::vector<double> N(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i)
            N[static_cast<std::size_t>(i)] = A[static_cast<std::size_t>(i)]
                                           + predicted_t * d[static_cast<std::size_t>(i)];
        detail::validate_solver_normalization(F, predicted, N);
        impose_n(F, predicted, N);
    }
    rho = std::move(predicted);
    t = predicted_t;

    Field g, a;
    double corner = 1.0, a_M = 1.0, c_e = 0.0;
    // The field preconditioner, needed here as well as inside MINRES, so the
    // border can be normalised in the metric MINRES actually works in.
    auto precond = [&](const Field& in, Field& out) {
        out.assign(in.size(), 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = F.grid().index(k, i);
                if (F.active(k, i)) out[q] = in[q] * rho[q];
            }
        project_out_rho(F, rho, out, {});
    };
    (void)precond;   // documents the metric the border is normalised in; MINRES applies its own copy (-Wall)
    Bordered rhs, step;
    double merit_prev = 0.0;
    for (int it = 0; it <= opt.max_iterations; ++it) {
        const double value = F.value_and_gradient(rho, g);
        ++res.evaluations;
        project_out_mean(F, g, {});
        detail::require_finite_solver_evaluation(F, value, g);
        res.iterations = it;
        res.residual = max_free(F, g);
        // A zero correction budget exposes the predictor without certification.
        if (opt.max_iterations == 0) break;

        // ⚠ The border is evaluated at the START point and held fixed.  Letting
        // it follow rho would make the arclength condition move with the
        // iterate, so the corrector would chase a constraint that is not the
        // one the step was defined by.
        if (it == 0) {
            F.hessian_vector(rho0, e, a);
            project_out_mean(F, a, {});
            // ⭐ NORMALISE THE BORDER IN THE PRECONDITIONED METRIC.  J is
            // ill-conditioned by construction -- FMT's Hessian carries a 1/rho
            // diagonal and rho reaches 1e-20 inside a framework -- which is
            // exactly why the field block is preconditioned by diag(rho).  The
            // border inherits the same 1/rho, so measuring it in the Euclidean
            // norm compares it against the WRONG thing: ||a|| came out 2.87e+24
            // and MINRES spent its whole Krylov space on one row.
            //
            // In the M-metric the two blocks are commensurate.  Taking
            // sigma = 1 / ||a||_M and c = ||a||_M^2 turns the scaled corner
            // into exactly 1, which is the scale the preconditioned field block
            // already has.
            // ⭐ THE CORNER IS <a, e>, the curvature along the parameter
            // direction, and it is the only scale that balances the two terms
            // of the constraint.  The predictor moves the profile by roughly
            // e * dt, so <a, d rho> ~ <a, e> dt; setting c to anything else
            // lets one term decide the condition by itself.  Measured here:
            // <a, d rho> = 3.6e20 against c (t - t0) = 3.3e29 when c was taken
            // as ||a||_M^2 -- nine orders apart, and the arclength condition
            // collapsed to t = t0 + ds.
            const double ae = dot_free(F, a, e);
            corner = std::fabs(ae) > 0.0 ? std::fabs(ae) : 1.0;
            a_M = 1.0;
        }

        // ⭐ THE ARCLENGTH ROW IS THE TANGENT, AND THE TANGENT IS NOT `a`.
        //
        // The symmetric border [J a; a^T c] is what makes MINRES applicable,
        // but it constrains the step in the direction of a = P H e, which is
        // not a distance along the branch.  Measured: with a secant predictor
        // that correctly aimed at t = 83.8190, past IRMOF-1's upper fold, the
        // corrector pulled the point back to t = 83.8697 -- onto the branch it
        // came from -- because nothing in the constraint forbade it.
        //
        // The row that DOES forbid it is the tangent, and [J a; tangent^T .]
        // is not symmetric.  The way out is that the solution of the symmetric
        // system is AFFINE in the scalar right-hand side, so two solves span
        // every step the field equations allow:
        //
        //     (dx, dt)(sigma) = s0 + sigma * s1,
        //     s0 solves (-g, 0),   s1 solves (0, 1)
        //
        // and the true arclength condition is then one scalar equation for
        // sigma.  This is exactly the unsymmetric bordered solve, carried out
        // with a symmetric solver, and both systems it needs are the
        // nonsingular one.
        //
        // ⚠ The profile moves by step.x + step.t * e, not step.x: step.x is
        // mean-free, and impose_n supplies the rest.  So the coefficient of the
        // scalar unknown in the arclength row is <row, e> + row_t, not row_t.
        const Field& row   = tangent;
        const double row_t = tan_t;
        if (it == 0) c_e = dot_free(F, row, e) + row_t;

        rhs.x.assign(g.size(), 0.0);
        for (std::size_t q = 0; q < g.size(); ++q) rhs.x[q] = -g[q];
        // The fixed constraint is measured from the START point:
        //     <row, rho - rho0> + row_t * (t - t0) = sgn * ds.
        // A normalized secant shares the step between density and parameter;
        // the no-secant row (0, 1) instead fixes the predictor's parameter.
        Field dx = rho;
        for (std::size_t q = 0; q < dx.size(); ++q) dx[q] -= rho0[q];
        const double arc = sgn * ds
                         - (dot_free(F, row, dx) + row_t * (t - t0));
        // Test both equations at the current point. A predictor can already
        // solve them exactly, and an old scalar residual can certify the wrong
        // iterate or force a zero-residual point through a failing line search.
        if (res.residual <= opt.tolerance && std::fabs(arc) <= 1e-3 * ds) {
            res.converged = true;
            break;
        }
        if (it == opt.max_iterations) break;

        // ⚠ NOT Eisenstat-Walker here, and the difference matters.  The usual
        // eta = min(0.5, sqrt(merit)) deadlocks on this problem: the merit
        // stalls at 0.125, so eta stalls at 0.354, so the inner solve only ever
        // removes 65 % of the linear residual, so the step is poor, so the
        // merit does not fall.  Measured: identical results at inner caps of
        // 400 and 2000 -- MINRES was converging to its own loose target, not
        // running out of room.
        //
        // Near a fold the extended system has to be solved WELL for the step to
        // be usable at all, so the forcing term is tightened and tightens
        // further as the merit falls.
        const double merit0 = std::sqrt(dot_free(F, g, g));
        const double eta = std::min(1e-2, 0.1 * merit0);
        // The merit the line search judges by MUST be the extended one: the
        // step solves the bordered system, so a step that trades a little field
        // residual for a lot of constraint is a good step.  Judging on the
        // field alone stalled this solve at 5.9e-04 after 48 iterations with
        // the line search out of descent; with the constraint in, it converged
        // to 4.3e-06 in 15.
        const double merit_ext = std::sqrt(merit0 * merit0 + arc * arc);

        Bordered r0, r1, s0, s1;
        r0.x = rhs.x;  r0.t = 0.0;
        r1.x.assign(g.size(), 0.0);  r1.t = 1.0;
        res.newton_inner += minres_bordered(F, rho, r0, a, corner, eta,
                                            opt.newton_max_inner, s0);
        res.newton_inner += minres_bordered(F, rho, r1, a, corner, eta,
                                            opt.newton_max_inner, s1);
        const double L0  = dot_free(F, row, s0.x) + c_e * s0.t;
        const double L1  = dot_free(F, row, s1.x) + c_e * s1.t;
        // Combine both right-hand sides before the mixed-metric trust bound
        // below. A cap proportional to the field-only solution s0 suppresses
        // the scalar correction as g vanishes, even when the fixed secant
        // hyperplane still has a nonzero defect. Real BH-LJ/FMT folds then
        // stall with a small field residual and an uncorrected scalar row.
        const double sigma = std::fabs(L1) > 0.0 ? (arc - L0) / L1 : 0.0;
        if (std::getenv("CDFT_DEBUG_ARC"))
            std::fprintf(stderr, "  [arc] L0 %.4e L1 %.4e arc %.4e -> sigma "
                         "%.4e\n", L0, L1, arc, sigma);
        step.x = s0.x;
        for (std::size_t q = 0; q < step.x.size(); ++q)
            step.x[q] += sigma * s1.x[q];
        step.t = s0.t + sigma * s1.t;

        // ⭐ TRUST REGION, in the same mixed metric ds is measured in.
        //
        // The arclength condition is a HYPERPLANE, and near a fold the branch
        // crosses it TWICE -- once on each side.  Newton has no preference
        // between them, so an unrestrained first step takes the far one:
        // measured here, step.t = +0.1996 at iteration 0 against ds = 0.02, and
        // the corrector landed at t = 84.021, back on the branch it started
        // from, having satisfied the constraint exactly (the rho and t terms
        // cancelled, -0.1429 + 0.1630 = 0.0201) while going nowhere useful.
        //
        // A step no longer than the arc it is taking keeps the corrector on the
        // near crossing.  This is not a damping parameter -- it is the
        // statement that a continuation step of size ds does not move further
        // than ds.
        {
            const double sn = std::sqrt(dot_free(F, step.x, step.x)
                                        + step.t * step.t);
            const double cap = 2.0 * ds;
            if (sn > cap && sn > 0.0) {
                const double f = cap / sn;
                for (std::size_t q = 0; q < step.x.size(); ++q) step.x[q] *= f;
                step.t *= f;
                if (std::getenv("CDFT_DEBUG_ARC"))
                    std::fprintf(stderr, "  [arc] trust region: |step| %.4e -> "
                                 "%.4e\n", sn, cap);
            }
        }
        rhs.t = arc;   // for the debug print below
        if (std::getenv("CDFT_DEBUG_ARC")) {
            // Does the step actually satisfy the extended equations?  Without
            // this the two failure modes -- a badly scaled system and a wrong
            // solve -- look identical from outside.
            Field Hx;
            F.hessian_vector(rho, step.x, Hx);
            project_out_mean(F, Hx, {});
            double r1 = 0.0;
            for (std::size_t q = 0; q < Hx.size(); ++q) {
                const double v = Hx[q] + step.t * a[q] - rhs.x[q];
                r1 += v * v;
            }
            const double r2 = dot_free(F, a, step.x) + corner * step.t - rhs.t;
            std::fprintf(stderr,
                "  [arc] residual of the extended solve: field %.3e, scalar "
                "%.3e (rhs.t %.3e)\n", std::sqrt(r1), r2, rhs.t);
        }
        if (std::getenv("CDFT_DEBUG_ARC"))
            std::fprintf(stderr,
                "  [arc] it=%d merit=%.4e rhs.t=%.4e -> step.t=%.4e "
                "|step.x|=%.4e a_M=%.4e dt=%.4e\n", it,
                std::sqrt(dot_free(F, g, g)), rhs.t, step.t,
                std::sqrt(dot_free(F, step.x, step.x)), a_M, step.t / a_M);

        // ⚠ THE MERIT MUST INCLUDE THE CONSTRAINT ROW, or the line search is
        // judging a different problem from the one the step solves.  Measured
        // with a field-only merit: the residual stalls at 5.9e-04 because steps
        // that improve the arclength condition while nudging the field up are
        // rejected, even though the extended residual falls.
        auto ext_merit = [&](const Field& r, double tv, const Field& gr) {
            Field dd2 = r;
            for (std::size_t q = 0; q < dd2.size(); ++q) dd2[q] -= rho0[q];
            const double con = dot_free(F, row, dd2) + row_t * (tv - t0)
                             - sgn * ds;
            return std::sqrt(dot_free(F, gr, gr) + con * con);
        };
        double alpha = 1.0;
        bool ok = false;
        Field trial;
        for (int b = 0; b < 40; ++b) {
            trial = rho;
            for (std::size_t q = 0; q < trial.size(); ++q)
                trial[q] += alpha * step.x[q];
            const double t_try = t + alpha * step.t;
            std::vector<double> N(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i)
                N[static_cast<std::size_t>(i)] =
                    A[static_cast<std::size_t>(i)]
                    + t_try * d[static_cast<std::size_t>(i)];
            bool finite = std::isfinite(t_try) && positive_ray(t_try);
            for (std::size_t q = 0; q < trial.size() && finite; ++q)
                if (!std::isfinite(trial[q])) finite = false;
            if (finite) {
                impose_n(F, trial, N);
                if (representable(F, trial)) {
                    Field gt;
                    const double trial_value = F.value_and_gradient(trial, gt);
                    ++res.evaluations;
                    project_out_mean(F, gt, {});
                    if (detail::finite_solver_evaluation(F, trial_value, gt) && ext_merit(trial, t_try, gt) < merit_ext) {
                        rho = trial;
                        t = t_try;
                        ok = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
            ++res.newton_backtracks;
        }
        if (!ok) {
            if (std::getenv("CDFT_DEBUG_ARC"))
                std::fprintf(stderr, "  [arc] line search found no decrease "
                             "after 40 halvings\n");
            res.stall_gg = dot_free(F, g, g);
            {   // the value at the stall, from the same call the gradient comes from
                Field gtmp;
                res.stall_omega = F.value_and_gradient(rho, gtmp);
            }
            res.stalled = true;
            break;
        }
        merit_prev = merit0;
    }
    (void)merit_prev;
    res.omega = detail::checked_solver_value(F, rho);
    detail::finish_solver_diagnostics(F, rho, opt, res);
    return res;
}

}  // namespace cdft
