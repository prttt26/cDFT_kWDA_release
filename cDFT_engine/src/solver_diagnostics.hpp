#pragma once
#include "cdft/solver.hpp"

namespace cdft::detail {
void validate_solver_diagnostics(const Functional& f,const SolveOptions& opt);
void finish_solver_diagnostics(const Functional& f,const Field& rho,
                               const SolveOptions& opt,SolveResult& res);
} // namespace cdft::detail
