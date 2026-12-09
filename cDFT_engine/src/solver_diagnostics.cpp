#include "solver_diagnostics.hpp"
#include <limits>
#include <stdexcept>

namespace cdft::detail {
// Conditional request validation precedes every solver's first field update or
// objective evaluation. Empty active spaces share the spectral API's zero rule.
void validate_solver_diagnostics(const Functional& f,const SolveOptions& opt) {
    if (!opt.check_minimum || opt.minimum_check_iterations > 0) return;
    for (int i=0;i<f.n_species();++i)
        for (int k=0;k<f.grid().n();++k)
            if (f.active(k,i))
                throw std::invalid_argument("minimum_check_iterations must be positive when check_minimum is requested on a nonempty space");
}

// Called once by the actual algorithm, after it has chosen its returned field.
// This is the full unconstrained density Hessian even for a fixed-N solve.
void finish_solver_diagnostics(const Functional& f,const Field& rho,
                                      const SolveOptions& opt,SolveResult& res) {
    res.min_eigenvalue=std::numeric_limits<double>::quiet_NaN();
    res.is_minimum=false;
    if (!opt.check_minimum || !res.converged) return;
    res.min_eigenvalue=f.min_hessian_eigenvalue(rho,opt.minimum_check_iterations);
    res.is_minimum=res.min_eigenvalue>0.0;
}
} // namespace cdft::detail
