#include "solver_request.hpp"
#include "canonical.hpp"

#include <cmath>
#include <stdexcept>

namespace cdft::detail {
namespace {
void require(bool condition, const char* reason) {
    if (!condition) throw std::invalid_argument(std::string("solver request: ") + reason);
}
bool finite(double x) { return std::isfinite(x); }
bool positive(double x) { return finite(x) && x > 0.; }
bool unit(double x) { return finite(x) && x >= 0. && x <= 1.; }
} // namespace

void validate_solver_inner_budget(const SolveOptions& opt) {
    require(opt.newton_max_inner >= 0, "newton_max_inner must be nonnegative");
}

void validate_solver_normalization(const Functional& f, const Field& rho,
                                   const std::vector<double>& targets) {
    const int n = f.grid().n();
    for (int i = 0; i < f.n_species(); ++i) {
        if (!(targets[static_cast<std::size_t>(i)] > 0.)) continue;
        double mass = 0.;
        for (int k = 0; k < n; ++k)
            if (f.active(k, i)) mass += rho[f.grid().index(k, i)];
        require(positive(mass), "a constrained species needs positive finite initial active mass");
        const double integral = mass * f.grid().cell_measure();
        require(positive(integral), "initial particle integral is not representable");
        const double factor = targets[static_cast<std::size_t>(i)] / integral;
        require(positive(factor), "particle normalization scale is not representable");
        double normalized_mass = 0.;
        for (int k = 0; k < n; ++k)
            if (f.active(k, i)) {
                const double value = rho[f.grid().index(k, i)] * factor;
                require(finite(value), "normalized density is not finite");
                normalized_mass += value;
            }
        require(positive(normalized_mass) && positive(normalized_mass * f.grid().cell_measure()),
                "normalized active particle mass is not representable");
    }
}

void validate_solver_request(const Functional& f, const Field& rho,
                             const SolveOptions& opt, SolverKind method) {
    require(rho.size() == static_cast<std::size_t>(f.grid().n()) * f.n_species(),
            "rho must have one entry per grid cell and species");
    for (double x : rho) require(finite(x) && x >= 0., "rho entries must be finite and nonnegative");
    require(opt.max_iterations >= 0, "max_iterations must be nonnegative");
    require(positive(opt.tolerance), "tolerance must be finite and positive");
    if (method == SolverKind::kPicard || method == SolverKind::kAnderson) {
        require(positive(opt.mixing) && opt.mixing <= 1., "mixing must be finite and in (0,1]");
        require(finite(opt.safeguard_factor) && opt.safeguard_factor >= 1.,
                "safeguard_factor must be finite and at least one");
        if (method == SolverKind::kAnderson && opt.anderson_depth > 0) {
            require(positive(opt.anderson_beta), "anderson_beta must be finite and positive");
            require(finite(opt.anderson_max_cond) && opt.anderson_max_cond >= 1.,
                    "anderson_max_cond must be finite and at least one");
        }
    } else if (method == SolverKind::kConjugateGradient) {
        require(finite(opt.cg_c1) && finite(opt.cg_c2) && 0. < opt.cg_c1 && opt.cg_c1 < opt.cg_c2 && opt.cg_c2 < 1.,
                "Wolfe constants must be finite with 0 < cg_c1 < cg_c2 < 1");
        require(finite(opt.cg_eps) && opt.cg_eps >= 0., "cg_eps must be finite and nonnegative");
        require(opt.cg_max_line_search >= 0, "cg_max_line_search must be nonnegative");
    } else if (method == SolverKind::kFire) {
        require(positive(opt.fire_dt_start) && positive(opt.fire_dt_max) && opt.fire_dt_start <= opt.fire_dt_max,
                "FIRE timesteps must be finite with 0 < start <= max");
        require(unit(opt.fire_alpha_start), "fire_alpha_start must be finite and in [0,1]");
        require(finite(opt.fire_f_inc) && opt.fire_f_inc >= 1., "fire_f_inc must be finite and at least one");
        require(positive(opt.fire_f_dec) && opt.fire_f_dec < 1., "fire_f_dec must be finite and in (0,1)");
        require(unit(opt.fire_f_alpha), "fire_f_alpha must be finite and in [0,1]");
        require(opt.fire_n_min >= 0, "fire_n_min must be nonnegative");
    } else if (method == SolverKind::kNewton) {
        validate_solver_inner_budget(opt);
        require(finite(opt.forcing) && opt.forcing >= 0. && opt.forcing < 1., "forcing must be finite and in [0,1)");
    } else {
        require(false, "unknown solver kind");
    }
    if (method != SolverKind::kConjugateGradient && method != SolverKind::kFire) {
        validate_fixed_n(f, opt.fixed_n);
        if (!opt.fixed_n.empty()) validate_solver_normalization(f, rho, opt.fixed_n);
    }
}
} // namespace cdft::detail
