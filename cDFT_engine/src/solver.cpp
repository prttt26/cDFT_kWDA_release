#include "cdft/solver.hpp"

#include "canonical.hpp"
#include "solver_diagnostics.hpp"
#include "solver_request.hpp"
#include "solver_evaluation.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>

namespace cdft {
namespace {

/// A damped fixed-point step, rho <- (1-a) rho + a EL(rho), applied only to the
/// free cells.  Also the fallback whenever an Anderson step is rejected.
void picard_step(const Functional& F, const Field& rho, const Field& mapped,
                 double alpha, Field& out) {
    out = rho;
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = F.grid().index(k, i);
            if (!F.active(k, i)) continue;
            out[q] = (1.0 - alpha) * rho[q] + alpha * mapped[q];
        }
}

/// Is this trial a fluid at all?  Two ways it can fail to be one, and neither
/// is an error -- an Anderson extrapolation lands outside the domain routinely:
///
///   * a non-positive density has no ln rho;
///   * n3 >= 1 packs more than the available volume, and Phi_FMT's log(1-n3)
///     does not exist there -- together with any boundary a rung adds to that
///     (the SC cell RDA's reference density must exist), which `in_domain` owns.
///
/// Both are asked BEFORE the step is committed, so the functional is never
/// evaluated outside its domain.
bool is_representable(const Functional& F, const Field& rho) {
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            if (F.active(k, i) && !(rho[F.grid().index(k, i)] > 0.0)) return false;
    return F.in_domain(rho);
}

}  // namespace

std::string SolveResult::summary() const {
    char b[256];
    std::snprintf(b, sizeof b,
                  "%s after %d iterations, residual %.3e, betaOmega/A %.10f",
                  converged ? "converged"
                            : (stalled ? "stalled (no decrease along -g)"
                                       : "DID NOT CONVERGE"),
                  iterations, residual, omega);
    std::string s(b);
    // What the stall actually looked like.  A tiny |g|^2 means Omega really is
    // flat and the iterate is as good as this arithmetic gets; a LARGE one means
    // the line search refused a direction that still had slope, which is a
    // different bug with a different fix.
    if (stalled) {
        char sb[128];
        std::snprintf(sb, sizeof sb, " (|g|^2 %.3e, betaOmega/A %.10f at the stall)",
                      stall_gg, stall_omega);
        s += sb;
    }
    if (anderson_fallbacks)
        s += " (" + std::to_string(anderson_fallbacks) + " Anderson steps rejected)";
    if (rollbacks)
        s += " (" + std::to_string(rollbacks) + " rollbacks)";
    if (damping_backoffs) {
        char d[96];
        std::snprintf(d, sizeof d, " (%d steps backed off, damping down to %.3g)",
                      damping_backoffs, min_damping);
        s += d;
    }
    return s;
}


SolveResult solve(const Functional& F, Field& rho, const SolveOptions& opt) {
    if (opt.kind == SolverKind::kConjugateGradient) {
        return solve_cg(F, rho, opt);
    }
    if (opt.kind == SolverKind::kFire) {
        return solve_fire(F, rho, opt);
    }
    if (opt.kind == SolverKind::kNewton) {
        return solve_newton(F, rho, opt);
    }

    detail::validate_solver_request(F, rho, opt, opt.kind);
    detail::validate_solver_diagnostics(F, opt);
    SolveResult res;
    res.min_damping = opt.mixing;

    Field mapped, trial, grad;
    // Anderson history of the fixed-point residual g = EL(rho) - rho and of the
    // iterate itself.  Stored as differences, which is the numerically stable
    // form of the least-squares problem.
    std::deque<Field> dx_hist, dg_hist;
    Field prev_x, prev_g;
    bool have_prev = false;

    // The best iterate seen, and the safeguard that returns to it.  Anderson is
    // deliberately non-monotone, so a residual that rises is normal; a residual
    // that rises by orders of magnitude is the iteration leaving the basin, and
    // once it has left it does not come back on its own -- that is exactly how
    // the dense hard-sphere mixture ran 4000 iterations out to a residual of
    // 2e+02.  Keeping the best point costs one field and makes divergence
    // recoverable instead of terminal.
    Field best_rho = rho;
    double best_res = std::numeric_limits<double>::infinity();
    int picard_only = 0;   ///< forced plain-Picard steps after a rollback

    // ── fixed N, without a Hessian ─────────────────────────────────────────
    //
    // Newton owned this mode until now, and near a fold it cannot hold it: at
    // a cavity's turning point the Hessian is nearly singular, CG returns a
    // direction of norm 5.5e+05 against densities of order 1, and forty
    // backtracks later the line search has still found no decrease.  Measured:
    // "stalled after 7 iterations, residual 2.7e-01", and every such point had
    // mu read off a profile that was never solved.
    //
    // The Euler-Lagrange map needs no Hessian.  Renormalising its image to N
    // after each step gives an iteration whose fixed point satisfies
    // rho ∝ exp(-beta V - c) with the integral equal to N -- which IS the
    // canonical solution -- and mu is then read off exactly as Newton reads it.
    // So Picard and Anderson can carry this mode too, and near a fold they are
    // the ones that can.
    const bool canonical = !opt.fixed_n.empty();
    if (canonical) impose_n(F, rho, opt.fixed_n);

    for (int it = 0; it <= opt.max_iterations; ++it) {
        const double value = F.value_and_gradient(rho, grad);
        // At fixed N a constant shift of the gradient is absorbed by mu, so the
        // equation to satisfy is only what a constant cannot absorb.  Without
        // this projection the residual can never fall below |mu_actual - mu_res|
        // and the solve would report failure at its own answer.
        if (canonical) project_out_mean(F, grad, opt.fixed_n);
        detail::require_finite_solver_evaluation(F, value, grad);
        const double worst = residual_norm(F, grad);
        const int nc = F.grid().n(), ns = F.n_species();

        res.iterations = it;
        res.residual = worst;
        if (worst <= opt.tolerance) {
            res.converged = true;
            break;
        }
        if (it == opt.max_iterations) break;

        const bool diverging = worst > opt.safeguard_factor * best_res;
        if (diverging) {
            rho = best_rho;
            dx_hist.clear();
            dg_hist.clear();
            have_prev = false;
            // Re-establish a history from scratch before accelerating again:
            // restarting Anderson on the same point that just diverged tends to
            // reproduce the same step.
            picard_only = opt.anderson_depth;
            if (picard_only < std::numeric_limits<int>::max()) ++picard_only;
            ++res.rollbacks;
        } else if (worst < best_res) {
            best_res = worst;
            best_rho = rho;
        }

        F.euler_lagrange_map(rho, mapped);
        // The map is written for fixed mu; at fixed N its image carries the
        // wrong normalisation, so put it back before it is mixed in.  Doing it
        // HERE rather than after the mix keeps the Anderson history consistent:
        // both x and g then live on the constraint surface.
        if (canonical) impose_n(F, mapped, opt.fixed_n);

        // Damped Picard, backtracking until the trial is a fluid.  The Euler-
        // Lagrange map exponentiates, so a first step from a discontinuous
        // guess can land at n3 > 1; halving the damping walks back toward the
        // current iterate, which is representable by construction.  The
        // smallest damping used is REPORTED -- a run that needed 1e-4 damping
        // is a run worth looking at.
        //
        // Backtracking is NOT guaranteed to succeed, and an earlier version of
        // this comment claimed it was.  40 halvings only reach a = 2^-40
        // mixing, so the walk-back argument holds only while `mapped` is within
        // that factor of the representable region.  It need not be: on a tail
        // treatment whose uniform bulk is a saddle (kMfDeltaW_NoKernel_NoQuad -- the local
        // term contributes -rho|M| at EVERY wavenumber, so no refinement damps
        // it), the map diverges geometrically and reaches ~1e23 in six
        // iterations, at which point even a = 1e-12 gives n3 ~ 3e9.
        //
        // When that happens the honest answer is that no representable step
        // exists, so this reports failure and the caller stops -- rather than
        // committing an unrepresentable field and letting the NEXT evaluation
        // throw out of the solver.  Newton already behaved this way (its line
        // search sets `stalled` and breaks); Picard and Anderson did not, and
        // were the only two entry points that could leak a packing-overflow
        // exception to the caller.
        auto safe_picard = [&](Field& out) -> bool {
            double a = opt.mixing;
            bool ok = false;
            for (int t = 0; t < 40; ++t) {
                picard_step(F, rho, mapped, a, out);
                if (is_representable(F, out)) { ok = true; break; }
                a *= 0.5;
            }
            if (a < opt.mixing) ++res.damping_backoffs;
            res.min_damping = std::min(res.min_damping, a);
            return ok;
        };

        if (opt.kind == SolverKind::kPicard || opt.anderson_depth <= 0
            || picard_only > 0) {
            if (picard_only > 0) --picard_only;
            if (!safe_picard(trial)) { res.stalled = true; break; }
            rho = trial;
            // Both mixes have weights summing to 1, so the constraint is
            // preserved in exact arithmetic; this removes the drift that is
            // not, and costs one pass over the field.
            if (canonical) impose_n(F, rho, opt.fixed_n);
            continue;
        }

        // ── Anderson ──────────────────────────────────────────────────────
        Field g = mapped;
        for (std::size_t q = 0; q < g.size(); ++q) g[q] -= rho[q];

        if (have_prev) {
            Field dx = rho, dg = g;
            for (std::size_t q = 0; q < dx.size(); ++q) {
                dx[q] -= prev_x[q];
                dg[q] -= prev_g[q];
            }
            dx_hist.push_back(std::move(dx));
            dg_hist.push_back(std::move(dg));
            while (static_cast<int>(dx_hist.size()) > opt.anderson_depth) {
                dx_hist.pop_front();
                dg_hist.pop_front();
            }
        }
        prev_x = rho;
        prev_g = g;
        have_prev = true;

        // ── keep the history well conditioned ─────────────────────────────
        //
        // As the iteration converges the residual differences become nearly
        // collinear, and the least-squares problem for gamma becomes singular.
        // That is a property of a CONVERGING Anderson iteration, not a
        // pathology, but a rank-deficient solve returns a gamma of enormous
        // norm and the resulting step is noise amplified by 1/eps.  Left alone
        // it shows up as an iteration that reaches ~1e-8 and then wanders
        // forever -- which is exactly how the dense hard-sphere mixture failed.
        //
        // The fix is Walker & Ni's filtering: drop the OLDEST columns until the
        // condition number is acceptable.  The newest differences carry the
        // local Jacobian information, so dropping from the front keeps what
        // matters.
        const int n = static_cast<int>(g.size());
        Eigen::MatrixXd DG, DX;
        Eigen::VectorXd gamma;
        bool have_gamma = false;
        while (!dx_hist.empty()) {
            const int m = static_cast<int>(dx_hist.size());
            DG.resize(n, m);
            DX.resize(n, m);
            for (int c = 0; c < m; ++c)
                for (int r = 0; r < n; ++r) {
                    DG(r, c) = dg_hist[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)];
                    DX(r, c) = dx_hist[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)];
                }
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(DG);

            // |R(0,0)| / |R(m-1,m-1)| from the pivoted QR estimates cond(DG);
            // pivoting orders the diagonal, so this needs no extra work.
            // R is n x m.  With more history columns than unknowns (m > n, only on
            // tiny grids) DG has rank <= n < m: rank-deficient by construction, so it
            // is filtered like any other; R(m-1, m-1) does not exist there.
            const Eigen::MatrixXd& R = qr.matrixR();
            const double r_hi = std::fabs(R(0, 0));
            const double r_lo = m <= n ? std::fabs(R(m - 1, m - 1)) : 0.0;
            if (m > 1 && !(r_lo > 0.0 && r_hi / r_lo < opt.anderson_max_cond)) {
                dx_hist.pop_front();
                dg_hist.pop_front();
                ++res.anderson_history_drops;
                continue;
            }
            Eigen::VectorXd gv(n);
            for (int r = 0; r < n; ++r) gv(r) = g[static_cast<std::size_t>(r)];
            gamma = qr.solve(gv);
            have_gamma = true;
            break;
        }

        bool accepted = false;
        if (have_gamma) {
            Eigen::VectorXd gv(n);
            for (int r = 0; r < n; ++r) gv(r) = g[static_cast<std::size_t>(r)];

            if (gamma.allFinite()) {
                Eigen::VectorXd step = gv * opt.anderson_beta
                                     - (DX + opt.anderson_beta * DG) * gamma;
                // Only the free cells move.  The least-squares step has a row
                // for every cell, and for a pinned cell that row is numerically
                // zero rather than exactly zero -- writing it would violate the
                // documented contract by an amount too small to notice and too
                // large to be nothing.
                trial = rho;
                for (int i = 0; i < ns; ++i)
                    for (int k = 0; k < nc; ++k) {
                        const std::size_t q = F.grid().index(k, i);
                        if (!F.active(k, i)) continue;
                        trial[q] += step(static_cast<int>(q));
                    }
                // Reject a step that leaves the physical domain: a negative
                // density is not a worse guess, it is a meaningless one.
                if (is_representable(F, trial)) {
                    rho = trial;
                    if (canonical) impose_n(F, rho, opt.fixed_n);
                    accepted = true;
                }
                else ++res.anderson_fallbacks;
            }
            else ++res.anderson_fallbacks;
        }

        // Not counted as a fallback when the history is still empty: the first
        // Anderson iteration has nothing to extrapolate from, so its Picard step
        // is a bootstrap, not a rejection.
        if (!accepted) {
            if (!safe_picard(trial)) { res.stalled = true; break; }
            rho = trial;
            // Both mixes have weights summing to 1, so the constraint is
            // preserved in exact arithmetic; this removes the drift that is
            // not, and costs one pass over the field.
            if (canonical) impose_n(F, rho, opt.fixed_n);
        }

        if (opt.verbose && (it % 50 == 0))
            std::printf("  it %5d  residual %.6e\n", it, worst);
    }

    // A run that ends without converging returns its BEST point, not its last.
    // Handing back whatever the iteration happened to be standing on when the
    // counter ran out would be actively misleading -- the caller has the
    // residual and can decide, but only if the profile and the residual are
    // describing the same thing.
    if (!res.converged && best_res < res.residual) {
        rho = best_rho;
        res.residual = best_res;
    }

    res.omega = detail::checked_solver_value(F, rho);
    detail::finish_solver_diagnostics(F, rho, opt, res);
    return res;
}

}  // namespace cdft
