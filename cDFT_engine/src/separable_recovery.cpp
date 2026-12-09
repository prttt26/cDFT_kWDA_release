#include "cdft/separable_recovery.hpp"

#include <cmath>
#include <stdexcept>

namespace cdft {

SeparableRecovery separable_recovery(const SeparableBoxCoverage& c, int pass,
                                    int maximum_passes) {
    if (pass < 0 || maximum_passes < 0 || c.lo.empty() || c.hi.size() != c.lo.size()
        || c.minimum.size() != c.lo.size() || c.maximum.size() != c.lo.size())
        throw std::invalid_argument("separable_recovery: invalid dimensions or pass budget");
    bool outside = false, nonpositive = false;
    for (std::size_t d = 0; d < c.lo.size(); ++d) {
        if (!std::isfinite(c.lo[d]) || !std::isfinite(c.hi[d])
            || (c.nonnegative ? c.lo[d] < 0.0 : !(c.lo[d] > 0.0)) || !(c.hi[d] > c.lo[d])
            || !std::isfinite(c.minimum[d]) || !std::isfinite(c.maximum[d])
            || c.minimum[d] > c.maximum[d])
            throw std::invalid_argument("separable_recovery: invalid bounds or observations");
        if (c.observed) {
            outside = outside || c.minimum[d] < c.lo[d] || c.maximum[d] > c.hi[d];
            nonpositive = nonpositive || (c.nonnegative ? c.minimum[d] < 0.0 : c.minimum[d] <= 0.0);
        }
    }
    SeparableRecovery result;
    result.lo = c.lo;
    result.hi = c.hi;
    if (!outside) return result;
    result.action = SeparableRecovery::Action::kRefuse;
    if (nonpositive) {
        result.reason = SeparableRecovery::Reason::kNonpositiveDensity;
        return result;
    }
    if (pass >= maximum_passes) {
        result.reason = SeparableRecovery::Reason::kPassLimit;
        return result;
    }
    for (std::size_t d = 0; d < c.lo.size(); ++d) {
        if (c.minimum[d] < c.lo[d]) result.lo[d] = c.minimum[d] / 1.15;
        if (c.maximum[d] > c.hi[d]) result.hi[d] = c.maximum[d] * 1.15;
        if ((c.nonnegative ? result.lo[d] < 0.0 : !(result.lo[d] > 0.0)) || !std::isfinite(result.hi[d])
            || (c.minimum[d] < c.lo[d] && !(result.lo[d] < c.minimum[d])
                && !(c.nonnegative && c.minimum[d] == 0.0 && result.lo[d] == 0.0))
            || (c.maximum[d] > c.hi[d] && !(result.hi[d] > c.maximum[d]))
            || !(result.hi[d] > result.lo[d])) {
            result.lo = c.lo;
            result.hi = c.hi;
            result.reason = SeparableRecovery::Reason::kUnrepresentableBox;
            return result;
        }
    }
    result.action = SeparableRecovery::Action::kRetry;
    return result;
}

}  // namespace cdft
