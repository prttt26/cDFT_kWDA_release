//  FIRE -- Fast Inertial Relaxation Engine (Bitzek et al., PRL 97, 170201).
//
//  Damped molecular dynamics on xi = sqrt(rho): integrate
//
//      xi'' = -grad(Omega)
//
//  with velocity Verlet, and steer the velocity toward the force,
//
//      v <- (1 - a) v + a |v| Fhat
//
//  accelerating (dt up, a down) while the power F.v stays positive and cutting
//  the velocity to zero the moment it goes negative -- i.e. the moment the
//  system starts climbing.
//
//  ── why it earns a place next to CG, which is usually better ────────────
//  One property, and it is not the usual "robust on rugged landscapes" claim
//  (Omega here is smooth):
//
//      FIRE NEVER EVALUATES Omega.  It is gradient-only, because it has no
//      line search.
//
//  That matters because CG's accuracy floor is set by the resolution of the
//  VALUE: near the minimum Omega is quadratic, so an error d in rho costs ~d^2
//  in Omega, and once d^2 drops below the last bit of Omega the line search has
//  nothing left to compare.  Measured on this engine, CG stalls at
//  |drho/rho| ~ 9e-8 with an Omega bit-identical to the fixed-point answer.
//
//  FIRE is not subject to that argument at all -- it descends on the gradient,
//  whose relative accuracy does not degrade near the solution.  So it should
//  reach the same 1e-11 the fixed-point solvers do, while remaining a genuine
//  minimiser.  test_solver checks exactly that, and it is the reason FIRE is
//  here rather than a third flavour of line search.
//
//  The cost is that FIRE has no convergence proof and no conjugacy: it is
//  first-order with momentum, so it needs more iterations than CG on an
//  easy problem.  Both facts are measured rather than asserted.

#include "sqrt_objective.hpp"
#include "solver_diagnostics.hpp"
#include "solver_request.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cdft {

SolveResult solve_fire(const Functional& F, Field& rho, const SolveOptions& opt) {
    if (!opt.fixed_n.empty())
        throw std::invalid_argument("solve_fire: fixed_n is unsupported; use Picard, Anderson or Newton");
    detail::validate_solver_request(F, rho, opt, SolverKind::kFire);
    detail::validate_solver_diagnostics(F, opt);
    SolveResult res;
    detail::SqrtObjective obj(F, res);

    Field x(rho.size());
    for (std::size_t q = 0; q < rho.size(); ++q)
        x[q] = (rho[q] > 0.0) ? std::sqrt(rho[q]) : 0.0;

    double f = 0.0;
    Field g, g_rho;
    if (!obj.eval_initial(x, f, g, g_rho)) {
        res.residual = std::numeric_limits<double>::infinity();
        return res;                        // the starting profile is not a fluid
    }

    Field v(x.size(), 0.0), x_try(x.size());
    double dt = opt.fire_dt_start;
    double alpha = opt.fire_alpha_start;
    int n_positive = 0;

    for (int it = 0; it <= opt.max_iterations; ++it) {
        res.iterations = it;
        res.residual = obj.rho_residual(g_rho);
        if (res.residual <= opt.tolerance) {
            res.converged = true;
            break;
        }
        if (it == opt.max_iterations) break;

        // ── the FIRE steering ────────────────────────────────────────────
        const double power = -detail::dot(F, g, v);      // F.v, with F = -grad
        if (power > 0.0) {
            const double vn = std::sqrt(detail::dot(F, v, v));
            const double gn = std::sqrt(detail::dot(F, g, g));
            if (gn > 0.0) {
                const double c = alpha * vn / gn;
                for (std::size_t q = 0; q < v.size(); ++q)
                    v[q] = (1.0 - alpha) * v[q] - c * g[q];
            }
            if (++n_positive > opt.fire_n_min) {
                dt = std::min(dt * opt.fire_f_inc, opt.fire_dt_max);
                alpha *= opt.fire_f_alpha;
            }
        } else {
            // Climbing: throw the velocity away rather than damping it.  This
            // discontinuity IS the algorithm -- momentum is only ever allowed
            // to help.
            std::fill(v.begin(), v.end(), 0.0);
            n_positive = 0;
            dt *= opt.fire_f_dec;
            alpha = opt.fire_alpha_start;
            ++res.fire_freezes;
        }

        // ── velocity Verlet, with the domain as a hard constraint ────────
        //
        // An MD step can leave the domain (n3 >= 1) exactly as a line search
        // can.  The response is the same one FIRE already uses for climbing:
        // drop the velocity and shorten the timestep.  No barrier is added to
        // the functional to prevent it.
        bool moved = false;
        for (int attempt = 0; attempt < 40; ++attempt) {
            for (std::size_t q = 0; q < v.size(); ++q) {
                const double vq = v[q] - dt * g[q];       // half-kick + kick
                x_try[q] = x[q] + dt * vq;
            }
            double f_try = 0.0;
            Field g_try, g_rho_try;
            if (obj.eval(x_try, f_try, g_try, g_rho_try)) {
                for (std::size_t q = 0; q < v.size(); ++q) v[q] -= dt * g[q];
                x = x_try;
                f = f_try;
                g = std::move(g_try);
                g_rho = std::move(g_rho_try);
                moved = true;
                break;
            }
            std::fill(v.begin(), v.end(), 0.0);
            n_positive = 0;
            dt *= opt.fire_f_dec;
            alpha = opt.fire_alpha_start;
            ++res.fire_freezes;
        }
        if (!moved) break;      // could not take any representable step
    }

    // Preserve pinned inputs exactly, including nonzero excluded values.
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
