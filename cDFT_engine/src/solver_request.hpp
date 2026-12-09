#pragma once
#include "cdft/solver.hpp"

namespace cdft::detail {
// The actual entry selects the option group; a direct method ignores opt.kind.
void validate_solver_request(const Functional& f, const Field& rho,
                             const SolveOptions& opt, SolverKind method);
void validate_solver_inner_budget(const SolveOptions& opt);
// Inspect every held species before any caller begins an in-place rescaling.
void validate_solver_normalization(const Functional& f, const Field& rho,
                                   const std::vector<double>& targets);
} // namespace cdft::detail
