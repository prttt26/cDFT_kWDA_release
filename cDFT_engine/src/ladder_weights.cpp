#include "cdft/ladder_weights.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cdft {

LadderRayWeights::LadderRayWeights(std::vector<double> nodes, WdaBlend blend, int n_species)
    : x_(std::move(nodes)), blend_(blend), ns_(n_species) {
    if (x_.size() < 2) throw std::invalid_argument("LadderRayWeights: at least two ladder nodes");
    if (ns_ < 1) throw std::invalid_argument("LadderRayWeights: at least one species");
    for (std::size_t k = 1; k < x_.size(); ++k)
        if (!(x_[k] > x_[k - 1])) throw std::invalid_argument("LadderRayWeights: nodes must ascend strictly");
    if (blend_ == WdaBlend::kSpline) ladder_spline_weights(x_, spline_w_);
}

void LadderRayWeights::scalar(double N, double* w, double* dw, double* ddw, double* w3) const {
    ladder_cardinal(x_, N, blend_, spline_w_, w, dw, ddw);
    if (w3) ladder_cardinal_third(x_, N, blend_, spline_w_, w3);
}

void LadderRayWeights::eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const {
    eval3(rhobar, lam, dlam, d2lam, nullptr);
}

bool LadderRayWeights::eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const {
    const std::size_t M = x_.size(), ns = static_cast<std::size_t>(ns_);
    double N = 0.0;
    for (std::size_t a = 0; a < ns; ++a) N += rhobar[a];
    thread_local std::vector<double> w, dw, ddw, w3;
    w.resize(M), dw.resize(M), ddw.resize(M), w3.resize(M);
    scalar(N, w.data(), dw.data(), ddw.data(), d3lam ? w3.data() : nullptr);
    for (std::size_t q = 0; q < M; ++q) {
        lam[q] = w[q];
        if (dlam) for (std::size_t a = 0; a < ns; ++a) dlam[q * ns + a] = dw[q];
        if (d2lam) for (std::size_t g = 0; g < ns * ns; ++g) d2lam[q * ns * ns + g] = ddw[q];
        if (d3lam) for (std::size_t g = 0; g < ns * ns * ns; ++g) d3lam[q * ns * ns * ns + g] = w3[q];
    }
    return true;
}

void LadderRayWeights::ray_breaks(const double* s, int n_species, std::vector<double>& tau) const {
    tau.clear();
    double N = 0.0;
    for (int a = 0; a < n_species; ++a) N += s[a];
    if (!(N > 0.0)) return;
    for (double xk : x_) {   // x_ ascends, so tau does
        const double t = xk / N;
        if (t > 0.0 && t < 1.0) tau.push_back(t);
    }
}

void LadderRayWeights::ray_third_impulses(const double* s, int n_species, double* d3F) const {
    // lambda depends on the total density N alone, so d^3 lambda / ds_a ds_b ds_c = w'''(N) for every (a, b, c), and a
    // jump J_k of w'' at knot x_k is the impulse J_k delta(N - x_k).  Along the ray N(tau) = tau N_s:
    //   Int_0^1 (1 - tau) tau^3 J_k delta(tau N_s - x_k) dtau = (1 - tau_k) tau_k^3 J_k / N_s,  tau_k = x_k / N_s.
    // J_k from each side's w'' extrapolated linearly to the knot (w'' is linear on a Hermite interval, so exact there).
    const std::size_t M = x_.size(), ns = static_cast<std::size_t>(n_species), n3 = ns * ns * ns;
    double N = 0.0;
    for (std::size_t a = 0; a < ns; ++a) N += s[a];
    if (!(N > 0.0) || blend_ == WdaBlend::kLinear) return;   // linear: w'' = 0, its impulses sit in w' (not served)
    thread_local std::vector<double> w, dw, l1, l2, r1, r2;
    w.resize(M), dw.resize(M), l1.resize(M), l2.resize(M), r1.resize(M), r2.resize(M);
    // from k = 0: a ladder whose first node sits above zero has a break there too (ray_breaks lists it), and the blend's
    // continuation below x_0 meets the interior cubic at x_0 with its own w'' jump (checks 2026-11-29); at x_0 = 0 the
    // weight tau_k^3 is zero and the knot adds nothing
    for (std::size_t k = 0; k < M; ++k) {
        if (!(x_[k] > 0.0)) continue;
        const double tk = x_[k] / N;
        if (!(tk < 1.0)) break;
        const double gap = k == 0 ? x_[1] - x_[0]
                         : k + 1 < M ? std::min(x_[k] - x_[k - 1], x_[k + 1] - x_[k]) : x_[k] - x_[k - 1];
        const double h = 0.25 * gap;
        ladder_cardinal(x_, x_[k] - h, blend_, spline_w_, w.data(), dw.data(), l1.data());
        ladder_cardinal(x_, x_[k] - 2 * h, blend_, spline_w_, w.data(), dw.data(), l2.data());
        ladder_cardinal(x_, x_[k] + h, blend_, spline_w_, w.data(), dw.data(), r1.data());
        ladder_cardinal(x_, x_[k] + 2 * h, blend_, spline_w_, w.data(), dw.data(), r2.data());
        const double fac = (1.0 - tk) * tk * tk * tk / N;
        for (std::size_t q = 0; q < M; ++q) {
            const double J = (2.0 * r1[q] - r2[q]) - (2.0 * l1[q] - l2[q]);
            for (std::size_t g = 0; g < n3; ++g) d3F[q * n3 + g] += fac * J;
        }
    }
}

void LadderRayWeights::ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam,
                                     double* dF, double* d2Lam, double* d2F) const {
    if (n_species != ns_) throw std::invalid_argument("LadderRayWeights::ray_integrals: species count");
    // 4 Gauss points on every node interval (split by ray_breaks): exact there, the integrands being of degree <= 4
    wda_exact_ray_integrals(*this, n_species, s, 4, Lam, F, dLam, dF, d2Lam, d2F);
}

}  // namespace cdft
