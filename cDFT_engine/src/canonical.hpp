// The two operations a FIXED-N solve needs, shared by every solver that offers
// one.
//
// ⚠ They live here rather than inside newton.cpp because a second solver now
// uses them, and a copy would be two implementations of one idea -- the exact
// shape that lets a fix land on one path and not the other.
#ifndef CDFT_SRC_CANONICAL_HPP
#define CDFT_SRC_CANONICAL_HPP

#include "cdft/functional.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace cdft {

/// Validate the public fixed-N request before any solver indexes it or returns
/// a successful status for a species with no free cell to hold its particles.
inline void validate_fixed_n(const Functional& F, const std::vector<double>& fixed_n) {
    if (fixed_n.empty()) return;
    if (fixed_n.size() != static_cast<std::size_t>(F.n_species()))
        throw std::invalid_argument("fixed_n needs one entry per species");
    bool any_fixed = false;
    for (int i = 0; i < F.n_species(); ++i) {
        const double target = fixed_n[static_cast<std::size_t>(i)];
        if (!std::isfinite(target))
            throw std::invalid_argument("fixed_n entries must be finite");
        if (target <= 0.0) continue;
        any_fixed = true;
        bool has_active = false;
        for (int k = 0; k < F.grid().n(); ++k)
            has_active = has_active || F.active(k, i);
        if (!has_active)
            throw std::invalid_argument("fixed_n constrains a species with no active cells");
    }
    if (!any_fixed)
        throw std::invalid_argument("fixed_n has no constrained species; use an empty vector");
}

/// Is species `i` held at a fixed N?
///
/// ⚠ A PARTIALLY constrained solve is the natural instrument for a mixture's
/// existence question: fix one species' N, let the other equilibrate, and the
/// free one's mu is the reservoir's by construction -- one equation in one
/// unknown, in which every grand-canonical solution appears and none can be
/// missed for lying off a ray.  With every species fixed you instead have n
/// equations along whatever path you chose, which is over-determined.
///
/// An entry <= 0 marks that species FREE.  An EMPTY vector means every species
/// is constrained: that is the arclength path, where the continuation ray lives
/// in N-space and a free component would not be a ray at all.
inline bool n_is_fixed(const std::vector<double>& fixed_n, int i) {
    return fixed_n.empty() || fixed_n[static_cast<std::size_t>(i)] > 0.0;
}

/// Remove each CONSTRAINED species' mean over its ACTIVE cells.
///
/// The canonical residual is the grand one with its mean removed: mu enters
/// Omega's gradient as a constant, so at fixed N that constant is no longer
/// given -- it is whatever makes the constraint hold, and the equation to
/// satisfy is only the part of the gradient a constant cannot absorb.
void project_out_mean(const Functional& F, Field& v,
                      const std::vector<double>& fixed_n);

/// Scale each CONSTRAINED species so its active cells hold exactly N_i
/// molecules.  Species marked free are left exactly as they are.
void impose_n(const Functional& F, Field& rho, const std::vector<double>& N);

}  // namespace cdft

#endif
