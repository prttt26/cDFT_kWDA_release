#pragma once
//  Internal to the solvers: Omega and its gradient in the xi = sqrt(rho)
//  variables, shared by cg.cpp and fire.cpp.
//
//  Not a public header -- it lives in src/ deliberately.  The substitution is
//  an implementation detail of the two descent solvers; callers see only
//  densities and `cdft::solve`.
//
//  ── why sqrt(rho) ────────────────────────────────────────────────────────
//  Positivity is the obvious reason and the least interesting one.  The real
//  gain is that it removes the ideal term's singularity EXACTLY: the gradient
//  in xi is 2 xi (ln rho + ...), and 2 xi ln(xi^2) -> 0 as xi -> 0, so the
//  objective stays smooth into an empty cell where the rho-gradient diverges.
//  (The price: xi = 0 is a spurious stationary point.  Starting from a positive
//  profile avoids it, and the reported residual is the rho-gradient, which
//  would expose it.)

#include "cdft/solver.hpp"
#include "solver_evaluation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cdft {
namespace detail {

/// Returns false when xi is outside the functional's domain; `f` is then
/// +infinity and the gradients are not touched. Nonfinite objective/active
/// gradient data also return false; trial outputs are then discarded by the
/// caller. Checking the packing domain BEFORE evaluation is
/// what keeps Phi_FMT from ever being called at n3 >= 1 -- a descent step lands
/// outside routinely, and that is a step to reject, not an error.
///
/// BOTH gradients are outputs so the rho-gradient travels with the point it
/// belongs to; caching it inside would tie the reported residual to whichever
/// trial point was evaluated LAST, which is not in general the one accepted.
class SqrtObjective {
public:
    SqrtObjective(const Functional& F, SolveResult& res) : F_(&F), res_(&res) {}

    bool eval(const Field& xi, double& f, Field& grad_xi, Field& grad_rho) const {
        nonfinite_ = false;
        scratch_.assign(xi.size(), 0.0);
        for (std::size_t q = 0; q < xi.size(); ++q) scratch_[q] = xi[q] * xi[q];
        if (!F_->in_domain(scratch_)) {
            f = std::numeric_limits<double>::infinity();
            return false;
        }

        ++res_->evaluations;
        f = F_->value_and_gradient(scratch_, grad_rho);
        if (!finite_solver_evaluation(*F_, f, grad_rho)) {
            nonfinite_ = true;
            f = std::numeric_limits<double>::infinity();
            return false;
        }

        grad_xi.assign(xi.size(), 0.0);
        const int nc = F_->grid().n(), ns = F_->n_species();
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = F_->grid().index(k, i);
                if (!F_->active(k, i)) continue;
                grad_xi[q] = 2.0 * xi[q] * grad_rho[q];
            }
        if (!std::isfinite(residual_norm(*F_, grad_xi))) {
            nonfinite_ = true;
            f = std::numeric_limits<double>::infinity();
            return false;
        }
        return true;
    }

    // An invalid initial numeric state cannot start a search. Invalid trials
    // instead return false from eval and leave the accepted solver state alone.
    bool eval_initial(const Field& xi, double& f, Field& grad_xi, Field& grad_rho) const {
        const bool valid = eval(xi, f, grad_xi, grad_rho);
        if (!valid && nonfinite_) throw std::domain_error("solver: nonfinite initial evaluation");
        return valid;
    }

    /// max |dOmega/drho| over the active cells -- the SAME residual the
    /// fixed-point solvers report, so all four solvers are comparable.
    double rho_residual(const Field& grad_rho) const {
        return residual_norm(*F_, grad_rho);
    }

private:
    const Functional* F_;
    SolveResult* res_;
    mutable Field scratch_;
    mutable bool nonfinite_ = false;
};

/// Inner product over the FREE cells only.  Pinned cells contribute exactly
/// zero by construction, but summing them anyway would make the norm depend on
/// how much wall the box happens to contain.
inline double dot(const Functional& F, const Field& a, const Field& b) {
    double s = 0.0;
    const int nc = F.grid().n(), ns = F.n_species();
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = F.grid().index(k, i);
            if (F.active(k, i)) s += a[q] * b[q];
        }
    return s;
}

}  // namespace detail
}  // namespace cdft
