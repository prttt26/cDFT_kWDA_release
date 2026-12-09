// Run the extracted engine stencil on strict, narrow model boxes.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

#include "piece_difference.inc"
#include "box_difference.inc"

double third(double x) { return 1e6*x + 1e12*x*x; }

void run(double x, double lo, double hi, bool expect_empty, bool expect_overflow) {
    constexpr double eps = 1e-7;
    const auto exact = [](double s) { return 1e6 + 2e12*s; };
    std::vector<double> samples, result;
    const auto strict = [&](const double* s, double* value) {
        samples.push_back(*s);
        if (*s < lo || *s > hi) throw std::out_of_range("strict box");
        *value = third(*s);
    };
    bool overflow = false;
    try {
        box_difference(strict, &x, 1, 0, eps, true, &lo, &hi, {third(x)}, result);
    } catch (const std::out_of_range&) {
        overflow = true;
    } catch (const std::domain_error&) {
        assert(expect_empty);
    }
    assert(overflow == expect_overflow);
    if (expect_empty) assert(samples.empty());
    else if (expect_overflow) {
        assert(samples.size() == 2 && samples[0] >= lo && samples[0] <= hi);
        assert(samples[1] < lo || samples[1] > hi);
    } else {
        assert(result.size() == 1 && std::abs(result[0]-exact(x)) < 1e-6);
    }
    const double above = hi-x, below = x-lo;
    const double h = std::copysign(std::min(eps, .25*std::max(above, below)), above-below);
    double a, b;
    const double p = x+h, q = x+2*h;
    strict(&p, &a);
    strict(&q, &b);
    const double estimate = (4*(a-third(x))-(b-third(x)))/(2*h);
    assert(std::abs(estimate-exact(x)) < 1e-6);
    std::cout << 'x' << ' ' << x << " box [" << lo << ',' << hi << "] "
              << (overflow ? "second stock probe out of box " : expect_empty ? "stock rejected " : "stock passed ")
              << "inward " << p << ' ' << q << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view mode(argv[1]);
    if (mode != "witness" && mode != "fixed") return 2;
    const bool witness = mode == "witness";
    std::cout << std::setprecision(12);
    run(.5e-7, 0., 2e-7, false, witness);
    run(1.5e-7, 0., 2e-7, false, witness);
    run(.75e-7, 0., 1.5e-7, witness, false);
    run(.5e-7, 0., 4e-7, false, false);
    std::cout << "PASS: box-stencil " << mode << " and room-limited inward probes\n";
}
