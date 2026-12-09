#include "solver_evaluation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cdft {
double residual_norm(const Functional& f, const Field& gradient) {
    const int n = f.grid().n();
    if (gradient.size() != static_cast<std::size_t>(n) * f.n_species())
        throw std::invalid_argument("residual_norm: gradient must match grid and species count");
    double maximum = 0.;
    for (int i = 0; i < f.n_species(); ++i)
        for (int k = 0; k < n; ++k)
            if (f.active(k, i)) {
                const double x = std::fabs(gradient[f.grid().index(k, i)]);
                // NaN dominates infinity regardless of their traversal order.
                if (std::isnan(x)) return x;
                maximum = std::max(maximum, x);
            }
    return maximum;
}

namespace detail {
bool finite_solver_evaluation(const Functional& f, double value, const Field& gradient) {
    return std::isfinite(value) && std::isfinite(residual_norm(f, gradient));
}
void require_finite_solver_evaluation(const Functional& f, double value, const Field& gradient) {
    if (!finite_solver_evaluation(f, value, gradient))
        throw std::domain_error("solver: nonfinite objective or active gradient");
}
double checked_solver_value(const Functional& f, const Field& rho) {
    Field gradient;
    const double value = f.value_and_gradient(rho, gradient);
    require_finite_solver_evaluation(f, value, gradient);
    return value;
}
} // namespace detail
} // namespace cdft
