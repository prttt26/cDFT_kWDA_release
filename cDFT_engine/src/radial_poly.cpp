#include "cdft/radial_poly.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Int_a^b t^n dt
double int_pow(int n, double a, double b) {
    return (std::pow(b, n + 1) - std::pow(a, n + 1)) / (n + 1);
}

// Int_a^b t^n sin(k t) dt, k > 0: Im of Int t^n e^{ikt} dt with the antiderivative
// e^{ikx} Sum_m (-1)^m n!/(n-m)! x^(n-m) / (ik)^(m+1)
double int_pow_sin(int n, double k, double a, double b) {
    const std::complex<double> z(0.0, k);
    const auto F = [&](double x) {
        std::complex<double> acc(0.0, 0.0), zp = z;
        double fall = 1.0;
        for (int m = 0; m <= n; ++m) {
            if (m > 0) fall *= static_cast<double>(n - m + 1);
            acc += ((m % 2) ? -1.0 : 1.0) * fall * std::pow(x, n - m) / zp;
            zp *= z;
        }
        return std::exp(z * x) * acc;
    };
    return (F(b) - F(a)).imag();
}

}  // namespace

double poly_pieces_range(const std::vector<PolyPiece>& C) {
    double r = 0.0;
    for (const PolyPiece& p : C) r = std::max(r, p.b);
    return r;
}

double poly_pieces_moment(const std::vector<PolyPiece>& C) {
    double out = 0.0;
    for (const PolyPiece& p : C)
        for (std::size_t n = 0; n < p.c.size(); ++n) out += 2.0 * p.c[n] * int_pow(static_cast<int>(n) + 1, p.a, p.b);
    return out;
}

double poly_pieces_hat(const std::vector<PolyPiece>& C, double k) {
    k = std::fabs(k);
    if (k == 0.0) return poly_pieces_moment(C);
    const double span = poly_pieces_range(C);
    double out = 0.0;
    for (const PolyPiece& p : C)
        for (std::size_t n = 0; n < p.c.size(); ++n) {
            if (p.c[n] == 0.0) continue;
            if (k * span >= 0.5) {
                out += p.c[n] * (2.0 / k) * int_pow_sin(static_cast<int>(n), k, p.a, p.b);
            } else {
                double acc = 0.0, fact = 1.0, kp = 1.0;
                for (int j = 0; j < 14; ++j) {
                    if (j > 0) {
                        fact *= static_cast<double>((2 * j) * (2 * j + 1));
                        kp *= k * k;
                    }
                    acc += ((j % 2) ? -1.0 : 1.0) * kp / fact * int_pow(static_cast<int>(n) + 2 * j + 1, p.a, p.b);
                }
                out += 2.0 * p.c[n] * acc;
            }
        }
    return out;
}

void poly_pieces_stencil_1d(const std::vector<PolyPiece>& C, double dz, int& half,
                            std::vector<double>& K, double& moment) {
    if (!(dz > 0.0)) throw std::invalid_argument("poly_pieces_stencil_1d: dz must be > 0");
    const double rmax = poly_pieces_range(C);
    half = static_cast<int>(std::floor(rmax / dz + 0.5)) + 1;   // as TailConvolution
    K.assign(static_cast<std::size_t>(2 * half + 1), 0.0);
    // Int_lo^hi t^s C(t) dt
    const auto tm = [&](double lo, double hi, int s) {
        double acc = 0.0;
        for (const PolyPiece& p : C) {
            const double a = std::max(p.a, lo), b = std::min(p.b, hi);
            if (!(b > a)) continue;
            for (std::size_t n = 0; n < p.c.size(); ++n) acc += p.c[n] * int_pow(static_cast<int>(n) + s, a, b);
        }
        return acc;
    };
    moment = 0.0;
    for (int d = half; d >= 0; --d) {
        const double lo = (d == 0) ? 0.0 : (d - 0.5) * dz;
        const double hi = std::min((d + 0.5) * dz, rmax);
        if (!(hi > lo)) continue;
        const double J = (tm(lo, hi, 1) - lo * tm(lo, hi, 0)) + (hi - lo) * tm(hi, rmax, 0);
        const double v = (d == 0) ? 2.0 * J : J;
        K[static_cast<std::size_t>(d + half)] = v;
        if (d > 0) K[static_cast<std::size_t>(half - d)] = v;
        moment += (d == 0) ? v : 2.0 * v;
    }
}

std::vector<PolyPiece> tarazona_weight_pieces(int m, double s, double* w1_shift) {
    if (!(s > 0.0)) throw std::invalid_argument("tarazona_weight_pieces: sigma must be > 0");
    const double tp = 2.0 * kPi;
    if (m == 0)
        return {PolyPiece{0.0, s, {0.0, 3.0 / (2.0 * s * s * s)}}};
    if (m == 2) {
        const double K = tp * 5.0 * kPi * s * s * s / 144.0;
        return {PolyPiece{0.0, s, {0.0, 6.0 * K, -12.0 * K / s, 5.0 * K / (s * s)}}};
    }
    if (m != 1) throw std::invalid_argument("tarazona_weight_pieces: order must be 0, 1 or 2");
    const auto build = [&](double a0) {
        return std::vector<PolyPiece>{
            PolyPiece{0.0, s, {0.0, tp * a0, tp * -0.648 / s, tp * 0.113 / (s * s)}},
            PolyPiece{s, 2.0 * s, {tp * 0.288 * s, tp * -0.924, tp * 0.764 / s, tp * -0.187 / (s * s)}}};
    };
    const double a0 = 0.475;
    const double I = poly_pieces_moment(build(a0));
    // a unit core constant contributes 4 pi sigma^3 / 3 to the integral
    const double shift = -I / (4.0 * kPi * s * s * s / 3.0);
    if (w1_shift) *w1_shift = shift;
    return build(a0 + shift);
}

}  // namespace cdft
