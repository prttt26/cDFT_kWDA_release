#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace cdft::detail {

// Append the already computed terms in side-major, then node order. The
// caller owns primitive construction and admissibility. Side is zero or one.
class ProjectedJoinAccumulator {
public:
    void add(std::size_t side, double term) noexcept {
        limits_[side] += term;
        magnitude_ += std::fabs(term);
    }

    bool differs() const noexcept {
        return std::fabs(limits_[0] - limits_[1]) >
               2048.0 * std::numeric_limits<double>::epsilon() * magnitude_;
    }

    double left() const noexcept { return limits_[0]; }
    double right() const noexcept { return limits_[1]; }
    double magnitude() const noexcept { return magnitude_; }

private:
    double limits_[2] = {0.0, 0.0};
    double magnitude_ = 0.0;
};

}  // namespace cdft::detail
