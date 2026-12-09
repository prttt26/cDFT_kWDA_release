//  Nonlinear conjugate gradient on xi = sqrt(rho).
//
//  Kept in its own translation unit because it shares nothing with the
//  fixed-point solvers but the result type: it is a descent method on Omega,
//  they iterate the Euler-Lagrange map, and the only thing they have in common
//  is the residual they report.  That is the point -- when two methods with no
//  shared machinery land on the same profile, the profile is not an artefact of
//  either.
//
//  ── the domain is not all of R^n ────────────────────────────────────────
//  Omega does not exist where n3 >= 1, so a line search can and does propose
//  points where the objective cannot be evaluated at all.  Those are treated as
//  +infinity, which is what they are, and the bracketing phase shrinks past
//  them.  The prototype's answer to the same problem was a permanent
//  exp(80(n3-0.7)) barrier added to the functional -- which changes the
//  minimiser, silently, everywhere, to fix a problem that belongs to the line
//  search.

#include "sqrt_objective.hpp"
#include "solver_diagnostics.hpp"
#include "solver_request.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cdft {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

using detail::SqrtObjective;
using detail::dot;

/// Strong-Wolfe line search: bracket, then zoom (Nocedal & Wright Alg. 3.5-3.6).
///
/// Returns the accepted step, or 0 if none was found.  On success `x`, `f`,
/// `g` are left at the accepted point.
double line_search(const SqrtObjective& obj, const Functional& F,
                   Field& x, double& f, Field& g, Field& g_rho, const Field& d,
                   double alpha0, const SolveOptions& opt) {
    const double f0 = f;
    const double dg0 = dot(F, g, d);
    if (!(dg0 < 0.0)) return 0.0;          // not a descent direction

    // The slope of the VALUE along d.  f is an integral (it carries the cell
    // measure h) and g a density (it does not), so f changes at h g.d.  Using
    // g.d in the sufficient-decrease test ran it with c1/h instead of c1 --
    // 279 restarts at c1 = 0.05, h = 0.05 (test_solver S-12).  The curvature
    // test compares g.d with g.d and needs no factor.  research/grid_alias TA029.
    const double df0 = F.grid().cell_measure() * dg0;

    // Every comparison of function VALUES below is slackened by this.  Near the
    // minimum the true decrease is smaller than the roundoff in Omega, so a
    // strict test rejects perfectly good steps and the search stalls while the
    // iterate is still ~sqrt(eps) away -- measured at |drho/rho| ~ 9e-8.  The
    // curvature test is untouched: it compares derivatives, which stay
    // meaningful.  (Hager & Zhang 2005, approximate Wolfe conditions.)
    const double eps_k = opt.cg_eps * std::fabs(f0);

    Field xt(x.size()), gt, gt_rho;
    double a_lo = 0.0, f_lo = f0, dg_lo = dg0;
    double a_hi = 0.0, f_hi = 0.0;
    // dg_lo and f_hi are bookkeeping of the bracket that the bisection below does not read; kept so
    // the bracket stays fully described (and a cubic zoom could use them), read here for -Wall.
    (void)dg_lo;
    (void)f_hi;
    bool bracketed = false;

    auto accept = [&](double fa) { x = xt; f = fa; g = gt; g_rho = gt_rho; };

    auto probe = [&](double a, double& fa, double& dga) {
        for (std::size_t q = 0; q < x.size(); ++q) xt[q] = x[q] + a * d[q];
        if (!obj.eval(xt, fa, gt, gt_rho)) { dga = 0.0; return false; }
        dga = dot(F, gt, d);
        return true;
    };

    double a = alpha0, a_prev = 0.0, f_prev = f0, dg_prev = dg0;
    for (int i = 0; i < opt.cg_max_line_search; ++i) {
        double fa, dga;
        if (!probe(a, fa, dga)) {
            // Outside the domain: pull back toward the last good point.
            a = 0.5 * (a_prev + a);
            if (a - a_prev < 1e-18) return 0.0;
            continue;
        }
        if (fa > f0 + opt.cg_c1 * a * df0 + eps_k
            || (i > 0 && fa >= f_prev + eps_k)) {
            a_lo = a_prev; f_lo = f_prev; dg_lo = dg_prev;
            a_hi = a;      f_hi = fa;
            bracketed = true;
            break;
        }
        if (std::fabs(dga) <= -opt.cg_c2 * dg0) {   // strong Wolfe, accepted
            accept(fa);
            return a;
        }
        if (dga >= 0.0) {
            a_lo = a;      f_lo = fa;     dg_lo = dga;
            a_hi = a_prev; f_hi = f_prev;
            bracketed = true;
            break;
        }
        a_prev = a; f_prev = fa; dg_prev = dga;
        a *= 2.0;
    }
    if (!bracketed) return 0.0;

    for (int i = 0; i < opt.cg_max_line_search; ++i) {
        // Bisection rather than a cubic fit: the extra evaluations a cubic
        // saves are not worth the failure modes it adds when the bracket is
        // clipped by the domain boundary.
        const double a_mid = 0.5 * (a_lo + a_hi);
        if (std::fabs(a_hi - a_lo) < 1e-16 * std::max(1.0, std::fabs(a_lo)))
            break;
        double fa, dga;
        if (!probe(a_mid, fa, dga)) { a_hi = a_mid; f_hi = kInf; continue; }
        if (fa > f0 + opt.cg_c1 * a_mid * df0 + eps_k || fa >= f_lo + eps_k) {
            a_hi = a_mid; f_hi = fa;
        } else {
            if (std::fabs(dga) <= -opt.cg_c2 * dg0) {
                accept(fa);
                return a_mid;
            }
            if (dga * (a_hi - a_lo) >= 0.0) { a_hi = a_lo; f_hi = f_lo; }
            a_lo = a_mid; f_lo = fa; dg_lo = dga;
        }
    }

    // The bracket collapsed without meeting the curvature condition.  Accept
    // the best sufficient-decrease point if there is one; otherwise report
    // failure rather than taking a step that is not known to help.
    if (a_lo > 0.0 && f_lo < f0 + eps_k) {
        for (std::size_t q = 0; q < x.size(); ++q) xt[q] = x[q] + a_lo * d[q];
        double fa;
        if (obj.eval(xt, fa, gt, gt_rho)) { accept(fa); return a_lo; }
    }
    return 0.0;
}

}  // namespace

SolveResult solve_cg(const Functional& F, Field& rho, const SolveOptions& opt) {
    if (!opt.fixed_n.empty())
        throw std::invalid_argument("solve_cg: fixed_n is unsupported; use Picard, Anderson or Newton");
    detail::validate_solver_request(F, rho, opt, SolverKind::kConjugateGradient);
    detail::validate_solver_diagnostics(F, opt);
    SolveResult res;
    SqrtObjective obj(F, res);

    Field x(rho.size());
    for (std::size_t q = 0; q < rho.size(); ++q)
        x[q] = (rho[q] > 0.0) ? std::sqrt(rho[q]) : 0.0;

    double f = 0.0;
    Field g, g_rho, g_prev, d(x.size(), 0.0);
    if (!obj.eval_initial(x, f, g, g_rho)) {
        res.residual = kInf;
        return res;                       // the starting profile is not a fluid
    }

    for (std::size_t q = 0; q < d.size(); ++q) d[q] = -g[q];
    double gg = dot(F, g, g);
    double alpha = 1.0;

    for (int it = 0; it <= opt.max_iterations; ++it) {
        res.iterations = it;
        res.residual = obj.rho_residual(g_rho);
        if (res.residual <= opt.tolerance) {
            res.converged = true;
            break;
        }
        if (it == opt.max_iterations) break;
        // Every 100 iterations.  Nonlinear CG runs hundreds of cheap steps
        // where Newton runs tens of expensive ones, so the stride differs from
        // newton.cpp's per-iteration line for the same reason: enough to tell
        // slow convergence from a stall, not enough to be chatter.
        if (it > 0 && it % 100 == 0)
            std::printf("            cg %5d/%d  residual %.3e -> tol %.1e\n",
                        it, opt.max_iterations, res.residual, opt.tolerance);

        // First trial step.  Scaling by 1/||d|| for the very first iteration
        // keeps a large steepest-descent direction from proposing a step that
        // is outside the domain before the search has learned anything.
        const double dd = std::sqrt(dot(F, d, d));
        double a0 = (it == 0) ? std::min(1.0, 1.0 / std::max(dd, 1e-300))
                              : alpha;

        g_prev = g;
        const double taken = line_search(obj, F, x, f, g, g_rho, d, a0, opt);

        if (taken == 0.0) {
            // A failed search on a non-steepest direction usually means the
            // conjugate direction has gone stale; retry once from -g before
            // giving up, which is a restart, not a fudge.
            bool was_steepest = true;
            for (std::size_t q = 0; q < d.size() && was_steepest; ++q)
                if (d[q] != -g[q]) was_steepest = false;
            // No decrease available along the steepest descent direction: Omega
            // is flat to the last bit here.  Reported as a stall rather than a
            // failure -- see SolveResult::stalled.
            if (was_steepest) {
                res.stalled = true;
                res.stall_gg = dot(F, g, g);
                res.stall_omega = f;
                break;
            }
            for (std::size_t q = 0; q < d.size(); ++q) d[q] = -g[q];
            ++res.cg_restarts;
            gg = dot(F, g, g);
            alpha = 1.0;
            continue;
        }
        alpha = taken;

        // Polak-Ribiere+ : beta = max(0, g.(g - g_prev) / g_prev.g_prev).
        // The max(0,...) is itself a restart, and it is what makes PR
        // globally convergent under a strong-Wolfe search.
        const double gg_new = dot(F, g, g);
        double gy = 0.0;
        {
            Field y(g.size());
            for (std::size_t q = 0; q < g.size(); ++q) y[q] = g[q] - g_prev[q];
            gy = dot(F, g, y);
        }
        double beta = (gg > 0.0) ? gy / gg : 0.0;
        if (!(beta > 0.0) || (opt.cg_restart_every > 0
                              && it % opt.cg_restart_every == opt.cg_restart_every - 1)) {
            beta = 0.0;
            ++res.cg_restarts;
        }
        gg = gg_new;

        for (std::size_t q = 0; q < d.size(); ++q) d[q] = -g[q] + beta * d[q];

        // Guard conjugacy: if the update is not a descent direction the
        // curvature information is wrong, so drop it.
        if (!(dot(F, g, d) < 0.0)) {
            for (std::size_t q = 0; q < d.size(); ++q) d[q] = -g[q];
            ++res.cg_restarts;
        }
    }

    // Reconstruct rho from the ACCEPTED xi rather than from any cached copy:
    // the last point the objective evaluated is a line-search probe, not
    // necessarily the point the search settled on.
    // Excluded entries are pinned inputs: avoid a gratuitous sqrt/square
    // round trip there, even when their prescribed value is nonzero.
    for (int i = 0; i < F.n_species(); ++i)
        for (int k = 0; k < F.grid().n(); ++k)
            if (F.active(k, i)) {
                const auto q = F.grid().index(k, i);
                rho[q] = x[q] * x[q];
            }
    res.omega = f;
    detail::finish_solver_diagnostics(F, rho, opt, res);
    return res;
}

}  // namespace cdft
