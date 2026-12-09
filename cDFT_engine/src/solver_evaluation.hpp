#pragma once
#include "cdft/solver.hpp"

namespace cdft::detail {
bool finite_solver_evaluation(const Functional& f, double value, const Field& gradient);
void require_finite_solver_evaluation(const Functional& f, double value, const Field& gradient);
double checked_solver_value(const Functional& f, const Field& rho);
} // namespace cdft::detail
