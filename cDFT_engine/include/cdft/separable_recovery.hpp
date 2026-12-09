#pragma once

#include <vector>

namespace cdft {

/// Bounds and extrema of successful queries, in physical density units.
struct SeparableBoxCoverage {
    bool observed = false;
    bool nonnegative = false;  ///< explicit zero-density extension; legacy is positive
    std::vector<double> lo, hi, minimum, maximum;
};

struct SeparableRecovery {
    enum class Action { kCovered, kRetry, kRefuse };
    enum class Reason { kNone, kPassLimit, kNonpositiveDensity, kUnrepresentableBox };
    Action action = Action::kCovered;
    Reason reason = Reason::kNone;
    std::vector<double> lo, hi;
};

/// Pure decision used after either a successful or a failed solve. A retry
/// covers the entire observed path with a 15% margin on each violated side.
/// A nonpositive minimum cannot be represented by a positive-density table.
/// Nonnegative tables admit zero (and may lower a positive floor to zero),
/// but refuse negative observations. A zero floor needs no negative margin.
SeparableRecovery separable_recovery(const SeparableBoxCoverage& coverage,
                                    int pass, int maximum_passes);

}  // namespace cdft
