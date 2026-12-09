#pragma once
//  c1_finite_rank -- FMSA's in-core first-order DCF as an EXACT finite sum
//
//      c1_ij(r; rho) = Sum_p  g_p(rho) * H_p^{ij}(r)         0 < r < R_ij
//      c1_ij(r; rho) = -beta u_ij(r)                           r > R_ij
//
//  with every g_p a CLOSED FORM of the density vector and every H_p a fixed kernel.
//  C++ twin of `fmsa_kernel_finite_rank.py::FiniteRankKernel` (YK_tail_FMSA repo); the
//  derivation is `numerical_notes/theory/fmsa_kernel_finite_rank.md` there.
//
//  ── why, against c1_separable ────────────────────────────────────────────
//  `fmsa_sep` splits c1 into (piece, rate, power) basis functions whose coefficients are
//  only available NUMERICALLY -- one full model solve per density -- so a rung built on
//  it must tabulate and spline them over a density box.  Here the density enters only
//  through
//      X = 2 pi/(1 - eta),  Y = pi^2 xi_2/(1 - eta)^2       (shared by every pair)
//  and the contact amplitudes b~[AB](rho) at FIXED rates, so the coefficients are
//  evaluated directly at each cell's own rho-bar: no table, no spline, no box, and every
//  key carries an explicit rho, so nothing is divided by a density at rho -> 0.
//
//  Keys, with a, b in {X, Y}, E the exponential of rate z on [R_AB, inf), p^a the fixed
//  Baxter polynomials on [-R_im, -lambda_im]:
//      b~[AB,z] rho_B a       ->  -E^{AB} * p^a_{jB}          pair (A, j)    (T2)
//      b~[AB,z] rho_A a       ->  -p^a_{iA} * E^{AB}          pair (i, B)    (T3)
//      b~[AB,z] rho_A rho_B ab ->  p^a_{iA} * E^{AB} * p^b_{jB} pair (i, j)   (T4)
//  (T2 and T3 merge into T23 when A == B.)  Counts: pure fluid 5 n_tails.
//
//  ── the rank-law CHANNEL basis (Basis::kChannels) ────────────────────────
//  The same c1, on the analytic channels of the theory note's §5.2.  Group the pole slots by rate z and
//  split the group's amplitude matrix K~ = Sum_a kappa_a c_a c_a^T (sign-scaled, |c_a|^2 = |kappa_a|).  The
//  propagated amplitude closes on two scalars per direction, w = (I - M'D)^-1 c_a = c_a + s_B B + s_G G, from a
//  2x2 solve (B_i = d_i phi1_i/2 + phi2_i, G_i = phi1_i/2), and in u space
//      W~ = Sum_a sgn_a om_a * E_z * om_a^T,   om_a,i = c_a,i delta_i + s_B^a (B_i delta_i - hB_i) + s_G^a (G_i delta_i - hG_i)
//  with delta_i = delta(u - d_i/2), hB_i = u^2/2 - d_i^2/8 and hG_i = -u/2 - d_i/4 on [-d_i/2, d_i/2], E_z = e^{-zu}
//  on [0, inf).  (The Baxter kernel's phase cancels species by species: P~_im(u - d_m/2) lives on [-d_i/2, d_i/2]
//  and its rho-contraction is s_B hB_i + s_G hG_i.)  The bare delta * E * delta part never reaches the core, so
//      sgn_a s_B^a        ->  -(c_a,i hB_j * E_{d_i/2} + c_a,j hB_i * E_{d_j/2})                    (LinB, per a)
//      sgn_a s_G^a        ->  -(c_a,i hG_j * E_{d_i/2} + c_a,j hG_i * E_{d_j/2})                    (LinG, per a)
//      Sum_a sgn_a s_B^2  ->  hB_i * E * hB_j - B_i hB_j * E_{d_i/2} - B_j hB_i * E_{d_j/2}          (QuadBB)
//      Sum_a sgn_a s_B s_G, Sum_a sgn_a s_G^2 likewise                                              (QuadBG, QuadGG)
//  with E_s = e^{-z(u - s)} on [s, inf).  2 rank K~ + 3 per rate group, independent of the species count (5 per
//  shared-rate Berthelot tail), every channel matrix symmetric by itself (its own transpose partner).  Needs
//  additive diameters, R_ij = (d_i + d_j)/2.  It does NOT see the pure fluid's g-side identity or the equal-
//  diameter r-side ones (§5.1, §5.3): a pure 2YK stays at 10 channels against rank 7.
//
//  ── conventions ──────────────────────────────────────────────────────────
//  * A kernel is stored as C = 2 pi r H (the in-core ODD part, clipped to (0, R_ij)).
//  * `hat` is the engine's radial transform  chat(k) = (4 pi/k) Int r sin(kr) c(r) dr,
//    i.e. (2/k) Int sin(kt) C(t) dt, with the sine series below k = 0.5/span (the complex
//    antiderivative carries 1/k^{m+1} and has no digits there).  `moment` is its k = 0
//    value, 2 Int t C(t) dt, in closed form.  Sign: +c (the engine stores -c).
//  * The exterior -beta u is built from the POTENTIAL, never read off W~ (its px
//    coefficients reach 1e7 and cancel to O(1): 1e-10 of rounding).

#include "FMSA_YK_dp.hpp"
#include "px_algebra.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace fmsa_frk {

inline constexpr int kMaxSpecies = 4;

/// Value, gradient and Hessian in the density vector: a second-order forward jet over N = the
/// species count, fixed at compile time so every loop has a constant length and inlines (it was a
/// run-time n over kMaxSpecies-sized arrays, out of line: 11x the cost of the plain value).
/// Only + - * / are needed -- every density dependence of the keys is rational.
///
/// The mixed jet/double operators give the SAME bits as promoting the double to a constant jet
/// (x + 0 and 0 * finite are exact in IEEE), so they are a speed-up and not a change of numbers;
/// a jet divided by a constant is written as a product with 1/c for the same reason.
template <int N>
struct JetN {
    double v = 0.0;
    std::array<double, N> g{};
    std::array<double, N * N> h{};   ///< full storage, symmetric
    JetN() = default;
    JetN(double c) : v(c) {}  // NOLINT: implicit, so templates can write S(0.0)
    static JetN variable(double x, int idx) {
        JetN j(x);
        j.g[static_cast<std::size_t>(idx)] = 1.0;
        return j;
    }
};

/// The jet operators are forced inline: out of line they were 5 % of kWDA's instructions in call overhead alone
/// (perf_kwda); inlining changes no arithmetic (-ffp-contract=off), so every result keeps its bits.
#ifndef CDFT_JET_INLINE
#define CDFT_JET_INLINE inline __attribute__((always_inline))
#endif
template <int N>
CDFT_JET_INLINE JetN<N> operator+(const JetN<N>& a, const JetN<N>& b) {
    JetN<N> r(a.v + b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] + b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = a.h[q] + b.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator-(const JetN<N>& a, const JetN<N>& b) {
    JetN<N> r(a.v - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] - b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = a.h[q] - b.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator-(const JetN<N>& a) {
    JetN<N> r(0.0 - a.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - a.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = 0.0 - a.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator*(const JetN<N>& a, const JetN<N>& b) {
    JetN<N> r(a.v * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.v * b.g[i] + b.v * a.g[i];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const int q = i * N + j;
            r.h[q] = a.v * b.h[q] + b.v * a.h[q] + a.g[i] * b.g[j] + a.g[j] * b.g[i];
        }
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> inverse(const JetN<N>& b) {
    JetN<N> inv(1.0 / b.v);
    const double iv2 = inv.v * inv.v, iv3 = iv2 * inv.v;
    for (int i = 0; i < N; ++i) inv.g[i] = -b.g[i] * iv2;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const int q = i * N + j;
            inv.h[q] = -b.h[q] * iv2 + 2.0 * b.g[i] * b.g[j] * iv3;
        }
    return inv;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator/(const JetN<N>& a, const JetN<N>& b) { return a * inverse(b); }

template <int N>
CDFT_JET_INLINE JetN<N> operator*(const JetN<N>& a, double c) {
    JetN<N> r(a.v * c);
    for (int i = 0; i < N; ++i) r.g[i] = c * a.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = c * a.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator*(double c, const JetN<N>& b) {
    JetN<N> r(c * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = c * b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = c * b.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator+(const JetN<N>& a, double c) {
    JetN<N> r = a;
    r.v = a.v + c;
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator+(double c, const JetN<N>& b) {
    JetN<N> r = b;
    r.v = c + b.v;
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator-(const JetN<N>& a, double c) {
    JetN<N> r = a;
    r.v = a.v - c;
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator-(double c, const JetN<N>& b) {
    JetN<N> r(c - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = 0.0 - b.h[q];
    return r;
}
template <int N>
CDFT_JET_INLINE JetN<N> operator/(const JetN<N>& a, double c) { return a * (1.0 / c); }
template <int N>
CDFT_JET_INLINE JetN<N> operator/(double c, const JetN<N>& b) { return c * inverse(b); }

/// The first-order half of JetN: value and gradient only.  Its v and g are computed by the same
/// expressions as JetN's, so a gradient-only call gives the same bits at about half the cost.
template <int N>
struct DualN {
    double v = 0.0;
    std::array<double, N> g{};
    DualN() = default;
    DualN(double c) : v(c) {}  // NOLINT
    static DualN variable(double x, int idx) {
        DualN d(x);
        d.g[static_cast<std::size_t>(idx)] = 1.0;
        return d;
    }
};
template <int N>
CDFT_JET_INLINE DualN<N> operator+(const DualN<N>& a, const DualN<N>& b) {
    DualN<N> r(a.v + b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] + b.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator-(const DualN<N>& a, const DualN<N>& b) {
    DualN<N> r(a.v - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] - b.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator-(const DualN<N>& a) {
    DualN<N> r(0.0 - a.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - a.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator*(const DualN<N>& a, const DualN<N>& b) {
    DualN<N> r(a.v * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.v * b.g[i] + b.v * a.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> inverse(const DualN<N>& b) {
    DualN<N> inv(1.0 / b.v);
    const double iv2 = inv.v * inv.v;
    for (int i = 0; i < N; ++i) inv.g[i] = -b.g[i] * iv2;
    return inv;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator/(const DualN<N>& a, const DualN<N>& b) { return a * inverse(b); }
template <int N>
CDFT_JET_INLINE DualN<N> operator*(const DualN<N>& a, double c) {
    DualN<N> r(a.v * c);
    for (int i = 0; i < N; ++i) r.g[i] = c * a.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator*(double c, const DualN<N>& b) {
    DualN<N> r(c * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = c * b.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator+(const DualN<N>& a, double c) {
    DualN<N> r = a;
    r.v = a.v + c;
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator+(double c, const DualN<N>& b) {
    DualN<N> r = b;
    r.v = c + b.v;
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator-(const DualN<N>& a, double c) {
    DualN<N> r = a;
    r.v = a.v - c;
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator-(double c, const DualN<N>& b) {
    DualN<N> r(c - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - b.g[i];
    return r;
}
template <int N>
CDFT_JET_INLINE DualN<N> operator/(const DualN<N>& a, double c) { return a * (1.0 / c); }
template <int N>
CDFT_JET_INLINE DualN<N> operator/(double c, const DualN<N>& b) { return c * inverse(b); }

/// A THIRD-order forward jet: value, gradient, Hessian and the full third-derivative tensor over N variables.
/// What kCompressSmth_ModelAllRho_dSmthSet's stationary gauge needs on a mixture's ray bulk (its Hessian carries f''' of the ray free energy,
/// hence lambda''' of the key scalars).  v, g and h are formed by the SAME expressions, in the same order, as JetN's,
/// so the first three orders are bitwise JetN's; t is symmetric, full storage, index (i N + j) N + k.
template <int N>
struct Jet3N {
    double v = 0.0;
    std::array<double, N> g{};
    std::array<double, N * N> h{};
    std::array<double, N * N * N> t{};
    Jet3N() = default;
    Jet3N(double c) : v(c) {}  // NOLINT
    static Jet3N variable(double x, int idx) {
        Jet3N j(x);
        j.g[static_cast<std::size_t>(idx)] = 1.0;
        return j;
    }
};

template <int N>
inline Jet3N<N> operator+(const Jet3N<N>& a, const Jet3N<N>& b) {
    Jet3N<N> r(a.v + b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] + b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = a.h[q] + b.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = a.t[q] + b.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator-(const Jet3N<N>& a, const Jet3N<N>& b) {
    Jet3N<N> r(a.v - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] - b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = a.h[q] - b.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = a.t[q] - b.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator-(const Jet3N<N>& a) {
    Jet3N<N> r(0.0 - a.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - a.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = 0.0 - a.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = 0.0 - a.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator*(const Jet3N<N>& a, const Jet3N<N>& b) {
    Jet3N<N> r(a.v * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = a.v * b.g[i] + b.v * a.g[i];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const int q = i * N + j;
            r.h[q] = a.v * b.h[q] + b.v * a.h[q] + a.g[i] * b.g[j] + a.g[j] * b.g[i];
        }
    // (ab)_ijk = a b_ijk + b a_ijk + Sum over the three splittings of a_i b_jk and b_i a_jk
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k) {
                const int q = (i * N + j) * N + k;
                r.t[q] = a.v * b.t[q] + b.v * a.t[q]
                       + a.g[i] * b.h[j * N + k] + a.g[j] * b.h[i * N + k] + a.g[k] * b.h[i * N + j]
                       + b.g[i] * a.h[j * N + k] + b.g[j] * a.h[i * N + k] + b.g[k] * a.h[i * N + j];
            }
    return r;
}
template <int N>
inline Jet3N<N> inverse(const Jet3N<N>& b) {
    Jet3N<N> inv(1.0 / b.v);
    const double iv2 = inv.v * inv.v, iv3 = iv2 * inv.v, iv4 = iv2 * iv2;
    for (int i = 0; i < N; ++i) inv.g[i] = -b.g[i] * iv2;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const int q = i * N + j;
            inv.h[q] = -b.h[q] * iv2 + 2.0 * b.g[i] * b.g[j] * iv3;
        }
    // (1/b)''' = -b''' / b^2 + 2 (b' b'')_sym / b^3 - 6 b' b' b' / b^4
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k) {
                const int q = (i * N + j) * N + k;
                inv.t[q] = -b.t[q] * iv2
                         + 2.0 * (b.g[i] * b.h[j * N + k] + b.g[j] * b.h[i * N + k] + b.g[k] * b.h[i * N + j]) * iv3
                         - 6.0 * b.g[i] * b.g[j] * b.g[k] * iv4;
            }
    return inv;
}
template <int N>
inline Jet3N<N> operator/(const Jet3N<N>& a, const Jet3N<N>& b) { return a * inverse(b); }
template <int N>
inline Jet3N<N> operator*(const Jet3N<N>& a, double c) {
    Jet3N<N> r(a.v * c);
    for (int i = 0; i < N; ++i) r.g[i] = c * a.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = c * a.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = c * a.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator*(double c, const Jet3N<N>& b) {
    Jet3N<N> r(c * b.v);
    for (int i = 0; i < N; ++i) r.g[i] = c * b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = c * b.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = c * b.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator+(const Jet3N<N>& a, double c) {
    Jet3N<N> r = a;
    r.v = a.v + c;
    return r;
}
template <int N>
inline Jet3N<N> operator+(double c, const Jet3N<N>& b) {
    Jet3N<N> r = b;
    r.v = c + b.v;
    return r;
}

/// For each entry of a symmetric N^3 / N^4 tensor, the position of its sorted-index twin (built once per N)
template <int N>
struct Jet4Canon {
    std::array<int, N * N * N> c3{};
    std::array<int, N * N * N * N> c4{};
    Jet4Canon() {
        for (int x = 0; x < N * N * N; ++x) {
            int i[3] = {x / (N * N), (x / N) % N, x % N};
            std::sort(i, i + 3);
            c3[static_cast<std::size_t>(x)] = (i[0] * N + i[1]) * N + i[2];
        }
        for (int x = 0; x < N * N * N * N; ++x) {
            int i[4] = {x / (N * N * N), (x / (N * N)) % N, (x / N) % N, x % N};
            std::sort(i, i + 4);
            c4[static_cast<std::size_t>(x)] = ((i[0] * N + i[1]) * N + i[2]) * N + i[3];
        }
    }
    static const Jet4Canon& get() {
        static const Jet4Canon c;
        return c;
    }
};

/// A forward jet of order K = 3 or 4 (2026-11-27) over N variables -- value, gradient, Hessian, third and (K = 4)
/// fourth derivative tensors, full symmetric storage (t index (i N + j) N + k, q index ((i N + j) N + k) N + l) --
/// that KNOWS ITS POLYNOMIAL DEGREE `deg` (0 a constant, 1 linear in the variables, ..., K = general): every tensor
/// above deg is exactly zero, and the product skips those terms.  The ray closed form (FiniteRankC1::ray_F_high) is
/// built from linear and quadratic polynomials of s, so most of its products are linear x general or quadratic x
/// general.  Only what that closed form uses: sums, products, scalar multiples (no division).  The product forms the
/// independent tensor entries (sorted indices) and copies them to every permutation.
template <int N, int K>
struct JetK {
    static_assert(K == 3 || K == 4, "JetK: order 3 or 4");
    double v = 0.0;
    std::array<double, N> g{};
    std::array<double, N * N> h{};
    std::array<double, N * N * N> t{};
    std::array<double, K >= 4 ? N * N * N * N : 1> q{};
    int deg = 0;
    JetK() = default;
    JetK(double c) : v(c) {}  // NOLINT
    static JetK variable(double x, int idx) {
        JetK j(x);
        j.g[static_cast<std::size_t>(idx)] = 1.0;
        j.deg = 1;
        return j;
    }
};
template <int N> using Jet4N = JetK<N, 4>;
template <int N> using Jet3S = JetK<N, 3>;

template <int N, int K>
inline JetK<N, K> operator+(const JetK<N, K>& a, const JetK<N, K>& b) {
    JetK<N, K> r(a.v + b.v);
    r.deg = std::max(a.deg, b.deg);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] + b.g[i];
    if (r.deg >= 2) for (int x = 0; x < N * N; ++x) r.h[x] = a.h[x] + b.h[x];
    if (r.deg >= 3) for (int x = 0; x < N * N * N; ++x) r.t[x] = a.t[x] + b.t[x];
    if constexpr (K >= 4) if (r.deg >= 4) for (int x = 0; x < N * N * N * N; ++x) r.q[x] = a.q[x] + b.q[x];
    return r;
}
template <int N, int K>
inline JetK<N, K> operator-(const JetK<N, K>& a, const JetK<N, K>& b) {
    JetK<N, K> r(a.v - b.v);
    r.deg = std::max(a.deg, b.deg);
    for (int i = 0; i < N; ++i) r.g[i] = a.g[i] - b.g[i];
    if (r.deg >= 2) for (int x = 0; x < N * N; ++x) r.h[x] = a.h[x] - b.h[x];
    if (r.deg >= 3) for (int x = 0; x < N * N * N; ++x) r.t[x] = a.t[x] - b.t[x];
    if constexpr (K >= 4) if (r.deg >= 4) for (int x = 0; x < N * N * N * N; ++x) r.q[x] = a.q[x] - b.q[x];
    return r;
}
template <int N, int K>
inline JetK<N, K> operator*(double c, const JetK<N, K>& b) {
    JetK<N, K> r(c * b.v);
    r.deg = b.deg;
    for (int i = 0; i < N; ++i) r.g[i] = c * b.g[i];
    if (r.deg >= 2) for (int x = 0; x < N * N; ++x) r.h[x] = c * b.h[x];
    if (r.deg >= 3) for (int x = 0; x < N * N * N; ++x) r.t[x] = c * b.t[x];
    if constexpr (K >= 4) if (r.deg >= 4) for (int x = 0; x < N * N * N * N; ++x) r.q[x] = c * b.q[x];
    return r;
}
template <int N, int K>
inline JetK<N, K> operator*(const JetK<N, K>& a, double c) { return c * a; }
template <int N, int K>
inline JetK<N, K> operator*(const JetK<N, K>& a, const JetK<N, K>& b) {
    JetK<N, K> r(a.v * b.v);
    const int da = a.deg, db = b.deg;
    r.deg = std::min(K, da + db);
    const auto H = [](const JetK<N, K>& x, int i, int j) { return x.h[i * N + j]; };
    const auto T = [](const JetK<N, K>& x, int i, int j, int k) { return x.t[(i * N + j) * N + k]; };
    if (r.deg >= 1)
        for (int i = 0; i < N; ++i) r.g[i] = a.v * b.g[i] + b.v * a.g[i];
    if (r.deg >= 2)
        for (int i = 0; i < N; ++i)
            for (int j = i; j < N; ++j) {
                double v = a.g[i] * b.g[j] + a.g[j] * b.g[i];
                if (db >= 2) v += a.v * H(b, i, j);
                if (da >= 2) v += b.v * H(a, i, j);
                r.h[i * N + j] = v;
                r.h[j * N + i] = v;
            }
    if (r.deg >= 3) {
        for (int i = 0; i < N; ++i)
            for (int j = i; j < N; ++j)
                for (int k = j; k < N; ++k) {
                    double v = 0.0;
                    if (db >= 3) v += a.v * T(b, i, j, k);
                    if (da >= 3) v += b.v * T(a, i, j, k);
                    if (db >= 2) v += a.g[i] * H(b, j, k) + a.g[j] * H(b, i, k) + a.g[k] * H(b, i, j);
                    if (da >= 2) v += b.g[i] * H(a, j, k) + b.g[j] * H(a, i, k) + b.g[k] * H(a, i, j);
                    r.t[(i * N + j) * N + k] = v;
                }
        const Jet4Canon<N>& cn = Jet4Canon<N>::get();
        for (int x = 0; x < N * N * N; ++x) r.t[x] = r.t[cn.c3[static_cast<std::size_t>(x)]];
    }
    if constexpr (K >= 4) {
        if (r.deg >= 4) {
            for (int i = 0; i < N; ++i)
                for (int j = i; j < N; ++j)
                    for (int k = j; k < N; ++k)
                        for (int l = k; l < N; ++l) {
                            const int x = ((i * N + j) * N + k) * N + l;
                            double v = 0.0;
                            if (db >= 4) v += a.v * b.q[x];
                            if (da >= 4) v += b.v * a.q[x];
                            if (db >= 3)
                                v += a.g[i] * T(b, j, k, l) + a.g[j] * T(b, i, k, l) + a.g[k] * T(b, i, j, l)
                                   + a.g[l] * T(b, i, j, k);
                            if (da >= 3)
                                v += b.g[i] * T(a, j, k, l) + b.g[j] * T(a, i, k, l) + b.g[k] * T(a, i, j, l)
                                   + b.g[l] * T(a, i, j, k);
                            if (da >= 2 && db >= 2)
                                v += H(a, i, j) * H(b, k, l) + H(a, i, k) * H(b, j, l) + H(a, i, l) * H(b, j, k)
                                   + H(a, j, k) * H(b, i, l) + H(a, j, l) * H(b, i, k) + H(a, k, l) * H(b, i, j);
                            r.q[x] = v;
                        }
            const Jet4Canon<N>& cn = Jet4Canon<N>::get();
            for (int x = 0; x < N * N * N * N; ++x) r.q[x] = r.q[cn.c4[static_cast<std::size_t>(x)]];
        }
    }
    return r;
}
template <int N>
inline Jet3N<N> operator-(const Jet3N<N>& a, double c) {
    Jet3N<N> r = a;
    r.v = a.v - c;
    return r;
}
template <int N>
inline Jet3N<N> operator-(double c, const Jet3N<N>& b) {
    Jet3N<N> r(c - b.v);
    for (int i = 0; i < N; ++i) r.g[i] = 0.0 - b.g[i];
    for (int q = 0; q < N * N; ++q) r.h[q] = 0.0 - b.h[q];
    for (int q = 0; q < N * N * N; ++q) r.t[q] = 0.0 - b.t[q];
    return r;
}
template <int N>
inline Jet3N<N> operator/(const Jet3N<N>& a, double c) { return a * (1.0 / c); }
template <int N>
inline Jet3N<N> operator/(double c, const Jet3N<N>& b) { return c * inverse(b); }

inline double value_of(double x) { return x; }
template <int N>
inline double value_of(const Jet3N<N>& x) { return x.v; }
template <int N>
inline double value_of(const JetN<N>& x) { return x.v; }
template <int N>
inline double value_of(const DualN<N>& x) { return x.v; }

enum class KeyKind { kT2, kT3, kT23, kT4, kLinB, kLinG, kQuadBB, kQuadBG, kQuadGG };

/// Which fixed kernels carry the density dependence (see the header comment).
enum class Basis { kKeys, kChannels };

struct Key {
    KeyKind kind = KeyKind::kT2;
    int A = 0, B = 0;                   ///< channels: A = direction a within the rate group (-1 quadratic), B = -1
    double rate = 0.0;
    int nX = 0, nY = 0;                 ///< the monomial X^nX Y^nY
    std::vector<px::Pieces> core;       ///< ns*ns, C = 2 pi r H on (0, R_ij); empty if absent
    std::string label() const;
};

class FiniteRankC1 {
public:
    /// `ref` fixes species, diameters, temperature and tails; its density is irrelevant
    /// (the kernels contain none).
    explicit FiniteRankC1(const FMSA_YK_dp& ref, Basis basis = Basis::kKeys);

    Basis basis() const { return basis_; }
    int n_species() const { return ns_; }
    std::size_t size() const { return keys_.size(); }
    const Key& key(std::size_t p) const { return keys_[p]; }
    double radius(int i, int j) const { return R_(i, j); }

    /// All key scalars g_p at the density vector `rho` (length ns).
    void g(const double* rho, double* out) const;
    /// ... with gradient (P*ns, row p) and Hessian (P*ns*ns) -- either may be null.
    void g_jet(const double* rho, double* out, double* dg, double* d2g) const;
    /// Only the keys `which[0..count)`, row q of every output being key which[q] -- what a caller
    /// that tables transpose groups needs (one representative per group), with no copy.
    void g(const double* rho, double* out, const std::size_t* which, std::size_t count) const;
    void g_jet(const double* rho, double* out, double* dg, double* d2g, const std::size_t* which,
               std::size_t count) const;
    /// ... and the THIRD derivatives (P*ns^3, row p, index ((p ns + a) ns + b) ns + c) -- a third-order jet whose value,
    /// gradient and Hessian are bitwise g_jet's.  `which` as above (nullptr = all keys); any output may be null.
    void g_jet3(const double* rho, double* out, double* dg, double* d2g, double* d3g, const std::size_t* which,
                std::size_t count) const;

    /// Ray integrals of the channel scalars in CLOSED FORM (Basis::kChannels only; perf_kwda 2026-11-26):
    ///   Lam_q = Int_0^1 g_p(tau s) dtau,  F_q = Int_0^1 (1 - tau) g_p(tau s) dtau   (p = which[q], or q),
    /// with their gradient (count*ns, row q) and Hessian (count*ns*ns) in s; any derivative output may be null.
    /// Along a ray every rate group's linear channels are (quadratic in tau) / Q(tau) and its quadratic channels
    /// (quartic) / Q^2, with ONE quadratic Q = -36 + B tau + A tau^2 per group whose coefficients, like the numerators',
    /// are explicit polynomials of s (research/cDFT_WDA_weight/data/perf_kwda/RESULT.md section 8).  The integrals
    /// Int tau^k (Q / -36)^-m are summed as the series of P^-m, P = 1 - beta tau - alpha tau^2, in powers of the
    /// reciprocal roots p of P -- the ideal-gas expansion, |p| <= ~0.8 eta -- to an a-priori truncation bound 1e-18, and
    /// the s-derivatives follow from d_beta R_{k,m} = m R_{k+1,m+1}, d_alpha R_{k,m} = m R_{k+2,m+1}.  Returns false
    /// (outputs untouched) for the key basis or where max |p| > `max_p` (the caller integrates numerically there).
    bool ray_integrals(const double* s, double* Lam, double* F, double* dLam, double* dF, double* d2Lam, double* d2F,
                       const std::size_t* which, std::size_t count, double max_p = 0.3) const;
    /// F_q's derivatives to the third (d3F, count*ns^3) and, if `d4F` is given, the fourth (count*ns^4), with F, dF and
    /// d2F, by the same closed form at one higher (or two higher) jet order: the s-jet of R_{k,m}(alpha, beta) is the
    /// truncated Taylor sum Sum_{p+q<=order} D_pq / (p! q!) dalpha^p dbeta^q with D_pq = (m)_{p+q} R_{k+2p+q, m+p+q}
    /// (the d_beta / d_alpha rules above, iterated).  2026-11-27: the mixture kWDAfe on kWDA_ray needs f_K''' and f_K''''.
    /// Any output may be null except d3F.  Returns false as ray_integrals does.
    bool ray_F_high(const double* s, double* F, double* dF, double* d2F, double* d3F, double* d4F,
                    const std::size_t* which, std::size_t count, double max_p = 0.3) const;

    /// The RAY BULK f_K(s) = Sum_q F_{which[q]}(s) s.m_q.s + 1/2 s.m_ext.s (kWDA_ray's bulk, the f_K of kWDAfe_ray_S?)
    /// REDUCED once at construction (2026-11-27, user: "求出闭式解，调用只代入"): along a ray every channel's F is a linear
    /// combination of the seven R_{k,m} of its rate group (R11 R21 R31 R22 R32 R42 R52) with polynomial coefficients
    /// in s, so the whole sum over tables is, per rate group, Sum_(k,m) P_km(s) R_km(alpha(s), beta(s)) with P_km
    /// polynomials of degree <= 6 whose coefficients are computed here from the channel constants and the tables'
    /// moments m_q; alpha (degree 2) and beta (degree 1) likewise.  A call then evaluates those polynomials with their
    /// exact partials, one R table per group, and the composition R(alpha, beta) -- no per-table work.
    struct RayBulkPoly {
        std::vector<std::array<int, kMaxSpecies>> e;   ///< exponents per monomial
        std::vector<double> c;                         ///< coefficients
        int deg = 0;
        /// every partial up to the fourth, expanded once (pm_compile): for the k-th sorted index tuple (order 0, then
        /// the i, then i <= j, ..., i <= j <= k <= l), the terms [off[k], off[k+1]) of (de, dc), each
        /// dc * Prod_v s_v^de[v] -- evaluation is then multiply-adds on a table of powers, no branching
        std::vector<std::array<int, kMaxSpecies>> de;
        std::vector<double> dc;
        std::vector<int> off;
        int ntuple3 = 0;   ///< the tuples of order <= 3 (a third-order evaluation stops there)
    };
    struct RayBulk {
        struct Group {
            RayBulkPoly alpha, beta, P[7];   ///< P in the order R11 R21 R31 R22 R32 R42 R52
        };
        std::vector<Group> groups;
        RayBulkPoly ext;                     ///< the exterior table: 1/2 s.m_ext.s
        int ns = 0;
        bool ready = false;
    };
    /// `which` (count keys, as ray_integrals' which) names each table's key; `mom` holds the tables' moments
    /// (count * ns^2, row-major per table) and `mom_ext` the exterior table's.  Not ready for the key basis.
    RayBulk make_ray_bulk(const std::size_t* which, std::size_t count, const double* mom, const double* mom_ext) const;
    /// f_K and its partials at s from a reduced bulk: g (ns), H (ns^2), T3 (ns^3), Q4 (ns^4, the full fourth); any
    /// output may be null.  False (outputs untouched) where a group's series declines (max |p| > max_p).
    bool ray_bulk_eval(const RayBulk& rb, const double* s, double* f, double* g, double* H, double* T3, double* Q4,
                       double max_p = 0.3) const;

    /// H_p^{ij}(r) for 0 < r < R_ij (0 outside, and 0 when the key does not reach (i, j)).
    double core_eval(std::size_t p, int i, int j, double r) const;
    /// chat of H_p^{ij} (engine radial convention, +c), and its k = 0 moment.
    double core_hat(std::size_t p, int i, int j, double k) const;
    double core_moment(std::size_t p, int i, int j) const;

    /// C = 2 pi r c_ext on (R_ij, r_cut) from the potential (r_cut may be +inf).
    px::Pieces exterior(int i, int j, double r_cut) const;
    double exterior_hat(int i, int j, double k, double r_cut) const;
    double exterior_moment(int i, int j, double r_cut) const;

    /// c1_ij(r) at `rho`: the key sum inside R_ij, the potential outside.
    double c1(const double* rho, int i, int j, double r) const;

    /// The key whose kernel MATRIX is this key's transpose and whose scalar is the same function
    /// of the density: T2[AB] <-> T3[BA], T4[AB] <-> T4[BA] (same rate and monomial), T23[AA] and
    /// T4[AA] are their own.  The engine's kMfBulk_ModelWtd_dBulk adjoint needs every table symmetric, and a
    /// key plus its partner is.  Returns size() if there is none (which would be a bug upstream).
    /// Every channel is its own partner.
    std::size_t transpose_partner(std::size_t p) const;

private:
    /// Rows q of `out` are keys which[q]; which == nullptr means all keys in order.
    template <class S>
    void scalars_(const S* rho, S* out, const std::size_t* which, std::size_t count) const;
    template <class S>
    void channel_scalars_(const S* rho, S* out, const std::size_t* which, std::size_t count) const;
    void build_channels_();
    template <int N>
    void g_jet_n_(const double* rho, double* out, double* dg, double* d2g, const std::size_t* which,
                  std::size_t count) const;
    template <int N>
    void g_jet3_n_(const double* rho, double* out, double* dg, double* d2g, double* d3g, const std::size_t* which,
                   std::size_t count) const;
    template <int N>
    void g_dual_n_(const double* rho, double* out, double* dg, const std::size_t* which,
                   std::size_t count) const;
    template <int N, class J>
    bool ray_integrals_n_(const double* s, double* Lam, double* F, double* dLam, double* dF, double* d2Lam,
                          double* d2F, const std::size_t* which, std::size_t count, double max_p,
                          double* d3F = nullptr, double* d4F = nullptr) const;
    void precompute_();

    /// Everything in the scalars that does not depend on the density, computed once.  The
    /// expressions are the ones the per-call code used, so the doubles are the same.
    struct TailPair {
        int t = 0, m = 0, n = 0;
        std::array<double, kMaxSpecies> p1{}, p2{};                        ///< [i]
        std::array<double, kMaxSpecies * kMaxSpecies> eneg{}, epos{};      ///< exp(-+z lam_ij)
    };
    std::vector<TailPair> pairs_;                                          ///< (t, m, n) order, z > 0
    std::vector<std::array<int, kMaxSpecies * kMaxSpecies>> rix_;        ///< [t][i N + j], -1 if z <= 0
    std::vector<std::array<double, kMaxSpecies * kMaxSpecies>> kc_;      ///< [t][i N + j] 2 pi beta k_bare
    struct KeyEval {
        std::size_t slot = 0;
        int nX = 0, nY = 0, r0 = -1, r1 = -1;   ///< density factors rho[r0] rho[r1] (-1: none)
    };
    std::vector<KeyEval> key_eval_;

    /// One rate group of the channel basis: its kept directions and propagation vectors; its channels are
    /// keys_[first ..): LinB, LinG per direction, then QuadBB, QuadBG, QuadGG.
    struct ChannelGroup {
        double z = 0.0;
        std::vector<std::array<double, kMaxSpecies>> c;   ///< c_a, |c_a|^2 = |kappa_a|
        std::vector<double> sgn;                          ///< sign of kappa_a
        std::array<double, kMaxSpecies> Bv{}, Gv{};       ///< B_i, G_i
        std::size_t first = 0;
    };
    std::vector<ChannelGroup> chan_;

    Basis basis_ = Basis::kKeys;
    int ns_ = 0, nt_ = 0;
    double beta_ = 0.0;
    Eigen::MatrixXd R_, lam_;
    std::vector<double> sigma_;
    std::vector<Eigen::MatrixXd> z_, kbare_;   ///< per tail
    std::vector<double> rates_;                ///< distinct positive rates, ascending
    std::vector<Key> keys_;
};

/// Pieces helpers the key construction needs and px does not have.
px::Pieces clip(const px::Pieces& f, double lo, double hi);
px::Pieces reflect(const px::Pieces& f);
/// (2/k) Int sin(kt) C(t) dt over the pieces (sine series at small k); k = 0 gives the moment.
double pieces_hat(const px::Pieces& C, double k);
double pieces_moment(const px::Pieces& C);
/// Int_lo^hi t^s C(t) dt over the pieces, exactly (hi may be +inf where C decays).
double pieces_tmoment(const px::Pieces& C, double lo, double hi, int s);

}  // namespace fmsa_frk
