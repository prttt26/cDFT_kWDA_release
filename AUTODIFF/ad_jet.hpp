#pragma once
//  ad::Jet<NV, K, C> -- a truncated multivariate Taylor polynomial for forward-mode automatic differentiation.
//
//  SHARED (cpp/AUTODIFF, beside HS_FMT): FMSA_model uses it now (FMSA_YK_energy_ad.hpp); MSA_exact and SCOZA_model
//  are to reuse it (cDFT_main / user, 2026-11-21), so it carries no model and no project namespace.
//
//  A Jet holds the Taylor coefficients of a function of NV variables about a point, each variable truncated at
//  degree K SEPARATELY (a tensor-product truncation, not a total-degree one):
//
//      f(x0 + h) = Sum_{k_1..k_NV <= K} c[k] h_1^k_1 ... h_NV^k_NV + (terms with some k_i > K)
//
//  so  d^{k_1+...+k_NV} f / dx_1^k_1 ... dx_NV^k_NV  (x0) = c[k] * k_1! ... k_NV!.
//
//  Why per-axis truncation: the first consumer is a tensor-product Hermite table (each axis degree 2K+1), which
//  needs at every node exactly the mixed partials with each order <= K -- (K+1)^NV numbers -- and nothing of higher
//  order on any one axis.
//
//  ── the coefficient type C (default double) ──────────────────────────────
//  C may itself be a Jet: Jet<NV, K, Jet<P, L>> differentiates in NV variables to order K with every coefficient a
//  jet in P other variables (e.g. densities outside, model parameters T*, eps, sigma inside -- what SCOZA's
//  parameter derivatives need).  Every operation is written for a generic C; comparisons and pivots read the
//  innermost double through value_of().
//
//  ── through an iterative solver ──────────────────────────────────────────
//  Forward mode through iterations is just arithmetic on Jets, and test_ad_jet (AJ-3) checks it on a Newton
//  solve.  Its accuracy is the converged iteration's: the derivatives converge with the value, not automatically
//  to the same digits.  For a solver whose root is known to converge, the implicit-function form
//  dX/drho = -J^-1 dF/drho at the root (J itself by a Jet) is the cleaner route (cDFT_main, for MSA).
//
//  Arithmetic: + - * and division (the reciprocal's geometric series in the nilpotent part).  FMSA's energy route
//  is RATIONAL in the densities once its sqrt(rho_i rho_j) normalisation is removed analytically, so nothing else
//  is provided yet: a transcendental function of a Jet (exp, log, sqrt -- MSA and SCOZA will need some) is to be
//  added WITH its own gate, not assumed.
//
//  The order-0 coefficient is the double evaluation of the expression, except that a / b is formed as a * (1/b):
//  the same number up to the last bits, not bit for bit.
#include <array>
#include <cstddef>
#include <type_traits>

namespace ad {

namespace jet_detail {
constexpr std::size_t ipow(std::size_t b, int e) { return e == 0 ? 1 : b * ipow(b, e - 1); }
}  // namespace jet_detail

template <int NV, int K, class C = double>
struct Jet;

template <class T> struct is_jet : std::false_type {};
template <int NV, int K, class C> struct is_jet<Jet<NV, K, C>> : std::true_type {};

/// the innermost double (order 0 all the way down): for pivoting, branching, printing
inline double value_of(double a) { return a; }
inline double value_of(long double a) { return static_cast<double>(a); }
template <int NV, int K, class C> double value_of(const Jet<NV, K, C>& a);
inline double reciprocal(double a) { return 1.0 / a; }
inline long double reciprocal(long double a) { return 1.0L / a; }
inline bool is_exact_zero(double a) { return a == 0.0; }
inline bool is_exact_zero(long double a) { return a == 0.0L; }
template <int NV, int K, class C> bool is_exact_zero(const Jet<NV, K, C>& a);

template <int NV, int K, class C>
struct Jet {
    static_assert(NV >= 1 && K >= 0, "Jet: NV >= 1 variables, K >= 0");
    using coeff_type = C;
    static constexpr std::size_t kSize = jet_detail::ipow(static_cast<std::size_t>(K + 1), NV);
    std::array<C, kSize> c{};

    Jet() { c.fill(C(0.0)); }
    Jet(double v) { c.fill(C(0.0)); c[0] = C(v); }                                   // NOLINT: a constant
    template <class D = C, class = std::enable_if_t<!std::is_same<D, double>::value>>
    Jet(const C& v) { c.fill(C(0.0)); c[0] = v; }                                     // NOLINT: a C constant

    /// x_var = x0 + h_var: the independent variable number `var` at value x0
    static Jet variable(const C& x0, int var) {
        Jet j;
        j.c[0] = x0;
        if (K >= 1) j.c[stride(var)] = C(1.0);
        return j;
    }
    static constexpr std::size_t stride(int var) { return jet_detail::ipow(static_cast<std::size_t>(K + 1), var); }
    /// multi-index of a flat index (axis 0 fastest)
    static std::array<int, NV> multi(std::size_t q) {
        std::array<int, NV> m{};
        for (int d = 0; d < NV; ++d) { m[static_cast<std::size_t>(d)] = static_cast<int>(q % (K + 1)); q /= (K + 1); }
        return m;
    }
    const C& value() const { return c[0]; }
    /// d^{k} f at the point: c[k] * prod k_i!
    C derivative(const std::array<int, NV>& k) const {
        std::size_t q = 0;
        double fact = 1.0;
        for (int d = NV - 1; d >= 0; --d) {
            const int kd = k[static_cast<std::size_t>(d)];
            if (kd < 0 || kd > K) return C(0.0);
            q = q * (K + 1) + static_cast<std::size_t>(kd);
            for (int t = 2; t <= kd; ++t) fact *= t;
        }
        return c[q] * fact;
    }

    Jet& operator+=(const Jet& o) { for (std::size_t q = 0; q < kSize; ++q) c[q] = c[q] + o.c[q]; return *this; }
    Jet& operator-=(const Jet& o) { for (std::size_t q = 0; q < kSize; ++q) c[q] = c[q] - o.c[q]; return *this; }
    Jet& operator*=(double s) { for (auto& v : c) v = v * s; return *this; }
    Jet operator-() const { Jet r(*this); for (auto& v : r.c) v = -v; return r; }
};

template <int NV, int K, class C> double value_of(const Jet<NV, K, C>& a) { return value_of(a.c[0]); }
template <int NV, int K, class C> bool is_exact_zero(const Jet<NV, K, C>& a) {
    for (const auto& v : a.c) if (!is_exact_zero(v)) return false;
    return true;
}

template <int NV, int K, class C> Jet<NV, K, C> operator+(Jet<NV, K, C> a, const Jet<NV, K, C>& b) { return a += b; }
template <int NV, int K, class C> Jet<NV, K, C> operator-(Jet<NV, K, C> a, const Jet<NV, K, C>& b) { return a -= b; }
template <int NV, int K, class C> Jet<NV, K, C> operator+(Jet<NV, K, C> a, double s) { a.c[0] = a.c[0] + s; return a; }
template <int NV, int K, class C> Jet<NV, K, C> operator+(double s, Jet<NV, K, C> a) { a.c[0] = a.c[0] + s; return a; }
template <int NV, int K, class C> Jet<NV, K, C> operator-(Jet<NV, K, C> a, double s) { a.c[0] = a.c[0] - s; return a; }
template <int NV, int K, class C> Jet<NV, K, C> operator-(double s, const Jet<NV, K, C>& a) { Jet<NV, K, C> r = -a; r.c[0] = r.c[0] + s; return r; }
template <int NV, int K, class C> Jet<NV, K, C> operator*(Jet<NV, K, C> a, double s) { return a *= s; }
template <int NV, int K, class C> Jet<NV, K, C> operator*(double s, Jet<NV, K, C> a) { return a *= s; }
// a coefficient-type scalar (only when C is not double: then these are distinct from the double overloads)
template <int NV, int K, class C, class = std::enable_if_t<!std::is_same<C, double>::value>>
Jet<NV, K, C> operator*(Jet<NV, K, C> a, const C& s) { for (auto& v : a.c) v = v * s; return a; }
template <int NV, int K, class C, class = std::enable_if_t<!std::is_same<C, double>::value>>
Jet<NV, K, C> operator*(const C& s, Jet<NV, K, C> a) { for (auto& v : a.c) v = s * v; return a; }
template <int NV, int K, class C, class = std::enable_if_t<!std::is_same<C, double>::value>>
Jet<NV, K, C> operator+(Jet<NV, K, C> a, const C& s) { a.c[0] = a.c[0] + s; return a; }
template <int NV, int K, class C, class = std::enable_if_t<!std::is_same<C, double>::value>>
Jet<NV, K, C> operator-(Jet<NV, K, C> a, const C& s) { a.c[0] = a.c[0] - s; return a; }

/// truncated product: c[k] = Sum_{a + b = k, every a_i, b_i <= K} a[a] b[b]
template <int NV, int K, class C>
Jet<NV, K, C> operator*(const Jet<NV, K, C>& a, const Jet<NV, K, C>& b) {
    using J = Jet<NV, K, C>;
    J r;
    for (std::size_t p = 0; p < J::kSize; ++p) {
        if (is_exact_zero(a.c[p])) continue;
        const auto mp = J::multi(p);
        for (std::size_t q = 0; q < J::kSize; ++q) {
            if (is_exact_zero(b.c[q])) continue;
            const auto mq = J::multi(q);
            std::size_t idx = 0, mul = 1;
            bool ok = true;
            for (int d = 0; d < NV; ++d) {
                const int s = mp[static_cast<std::size_t>(d)] + mq[static_cast<std::size_t>(d)];
                if (s > K) { ok = false; break; }
                idx += static_cast<std::size_t>(s) * mul;
                mul *= static_cast<std::size_t>(K + 1);
            }
            if (ok) r.c[idx] = r.c[idx] + a.c[p] * b.c[q];
        }
    }
    return r;
}

namespace jet_detail {
/// Test-only mutation hook (FMSA_model test_energy_ad's mutation gate): scales the reciprocal's FIRST-order series
/// term, leaving every value (order 0) untouched -- a derivative-only defect the derivative gates must catch.
inline double& reciprocal_mutation() { static double m = 1.0; return m; }
}  // namespace jet_detail

/// 1 / a = (1/a0) Sum_{n>=0} (-d/a0)^n with d = a - a0 nilpotent (d^{NV K + 1} = 0)
template <int NV, int K, class C>
Jet<NV, K, C> reciprocal(const Jet<NV, K, C>& a) {
    using J = Jet<NV, K, C>;
    const C inv0 = reciprocal(a.c[0]);
    J d = a;
    d.c[0] = C(0.0);
    for (auto& v : d.c) v = -(v * inv0);     // u = -d / a0
    J sum(1.0), term(1.0);
    for (int n = 1; n <= NV * K; ++n) {
        term = term * d;
        if (n == 1) sum += term * jet_detail::reciprocal_mutation();
        else sum += term;
    }
    for (auto& v : sum.c) v = v * inv0;
    return sum;
}
template <int NV, int K, class C> Jet<NV, K, C> operator/(const Jet<NV, K, C>& a, const Jet<NV, K, C>& b) { return a * reciprocal(b); }
template <int NV, int K, class C> Jet<NV, K, C> operator/(const Jet<NV, K, C>& a, double s) { return a * (1.0 / s); }
template <int NV, int K, class C> Jet<NV, K, C> operator/(double s, const Jet<NV, K, C>& b) { return reciprocal(b) * s; }

}  // namespace ad
