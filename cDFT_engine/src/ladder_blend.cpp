//  cdft::ladder_* -- the WDA ladder's interpolator, in CARDINAL form.
//
//  The ladder blends tabulated kernels with weights lambda_q(rhobar): one set of
//  weights on the node values, so that every consumer of lambda (the gradient's
//  self-consistency term, the Hessian, the reports) follows one definition.  This
//  file holds the interpolator itself, away from the functional, because it is a
//  numerical-analysis object with its own gate: `test_ladder_order` measures the
//  convergence rate of exactly these functions.
//
//  ── WHY IT LIVES HERE NOW (2026-09-18) ────────────────────────────────────
//
//  Both interpolators were SECOND order, where a cubic is fourth.  Measured with
//  cardinal_order.py (max error over the interval, rate per doubling of M):
//
//      scheme                 all of [a,b]    middle 30 %   what limited it
//      Hermite, 3-pt slopes        h^2             h^3       the ONE-SIDED end
//                                                            slopes, then the
//                                                            3-point interior ones
//      natural spline              h^2             h^4       ONLY the ends: f'' = 0
//                                                            is imposed and false
//
//  The middle-of-interval column is what separates the two causes: the natural
//  spline is already h^4 away from the ends and its middle values agree with
//  not-a-knot's to EVERY DIGIT, so all of its loss is the boundary condition.
//  The Hermite ladder loses at both ends and in the interior, so it needs both a
//  better end slope and a better interior slope.
//
//  So: the spline is not-a-knot, and the slopes come from a five-point stencil
//  (a shifted window at the ends, not a lower order).  End to end on the planar
//  exact-MSA test this is worth 12x-12000x, and it lifts every rung equally --
//  theta tables, closure scalars, whole kernels -- so it changes no ranking.
//
//  ⚠ The Python mirrors in `wda_planar_finite_rank.py` (`hermite_cardinal`,
//  `spline_cardinal`) exist to MIRROR this file.  They follow it, not the other
//  way round.

#include "cdft/functional.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cdft {

// ── the node slope, as weights on the node values ──────────────────────────
//
//  The slope at node k is the derivative of the degree-(P-1) polynomial through
//  a window of P nodes around it.  P = 5 gives O(h^4) slopes, which is what the
//  Hermite form needs to reach h^4 itself: a slope error eps enters the
//  interpolant multiplied by the interval width, so h^2 slopes (the old
//  three-point difference) capped the whole thing at h^3, and the old one-sided
//  two-point slope at the ends was O(h) and capped it at h^2.
//
//  At the ends the window SHIFTS rather than shrinking -- {x_0..x_4} with the
//  derivative taken at x_0 is still fourth order.  That is the whole end fix.
//
//  Lagrange derivative weights, valid for ARBITRARY spacing (ladder nodes are
//  not uniform -- they are laid out in the scaled density):
//      L'_j(x_k) = 1/(x_j - x_k) * prod_{i != j,k} (x_k - x_i)/(x_j - x_i)   j != k
//      L'_k(x_k) = sum_{i != k} 1/(x_k - x_i)
void ladder_slope_weights(const std::vector<double>& x, int k, int* first,
                          double* w, int* count) {
    const int M = static_cast<int>(x.size());
    const int P = M < 5 ? M : 5;               // 2, 3 and 4 nodes degrade in order
    int s = k - (P - 1) / 2;
    if (s < 0) s = 0;
    if (s > M - P) s = M - P;
    *first = s;
    *count = P;
    for (int a = 0; a < P; ++a) {
        const int j = s + a;
        double v = 0.0;
        if (j == k) {
            for (int b = 0; b < P; ++b) {
                const int i = s + b;
                if (i != k) v += 1.0 / (x[static_cast<std::size_t>(k)] - x[static_cast<std::size_t>(i)]);
            }
        } else {
            v = 1.0 / (x[static_cast<std::size_t>(j)] - x[static_cast<std::size_t>(k)]);
            for (int b = 0; b < P; ++b) {
                const int i = s + b;
                if (i == j || i == k) continue;
                v *= (x[static_cast<std::size_t>(k)] - x[static_cast<std::size_t>(i)])
                   / (x[static_cast<std::size_t>(j)] - x[static_cast<std::size_t>(i)]);
            }
        }
        w[a] = v;
    }
}

// ── the spline's second derivatives, as a linear map on the node values ────
//
//  sigma_k = Sum_q W[k][q] y_q, row-major M x M.  Built once because the node
//  positions fix it, and because a spline is NOT local -- the tridiagonal system
//  couples every node to every other, which is the property that buys C2 and the
//  reason a cardinal form has to be precomputed rather than assembled per call.
//
//  NOT-A-KNOT, not natural.  The interior equations are the usual
//      h_{k-1} s_{k-1} + 2 (h_{k-1} + h_k) s_k + h_k s_{k+1}
//          = 6 [ (y_{k+1} - y_k)/h_k - (y_k - y_{k-1})/h_{k-1} ]
//  and the boundary condition is that the third derivative does not jump at the
//  FIRST interior knot, i.e. (s_1 - s_0)/h_0 = (s_2 - s_1)/h_1, so
//      s_0     = s_1 (1 + h_0/h_1) - s_2 (h_0/h_1)
//      s_{M-1} = s_{M-2} (1 + h_{M-2}/h_{M-3}) - s_{M-3} (h_{M-2}/h_{M-3})
//  Substituted into the k = 1 and k = M-2 rows this stays TRIDIAGONAL in the
//  interior unknowns, so the solve is the same Thomas sweep as before.
//
//  The condition is exact for a cubic: a not-a-knot spline reproduces any cubic
//  through its nodes, which the natural one cannot (it forces f'' = 0 at the two
//  ends).  `test_ladder_order` checks that reproduction directly, rather than
//  only fitting a rate.
void ladder_spline_weights(const std::vector<double>& x, std::vector<double>& W) {
    const int M = static_cast<int>(x.size());
    W.assign(static_cast<std::size_t>(M) * static_cast<std::size_t>(M), 0.0);
    if (M < 3) return;                       // no interior node: sigma == 0
    if (M == 3) {
        // Both not-a-knot conditions fall on the same knot, and the spline is
        // the single parabola through the three points: sigma is the constant
        // 2 * f[x0,x1,x2] at every node.
        const double h0 = x[1] - x[0], h1 = x[2] - x[1];
        const double c0 =  2.0 / (h0 * (h0 + h1));
        const double c1 = -2.0 / (h0 * h1);
        const double c2 =  2.0 / (h1 * (h0 + h1));
        for (int k = 0; k < 3; ++k) {
            W[static_cast<std::size_t>(k) * 3 + 0] = c0;
            W[static_cast<std::size_t>(k) * 3 + 1] = c1;
            W[static_cast<std::size_t>(k) * 3 + 2] = c2;
        }
        return;
    }
    const int n = M - 2;                     // interior unknowns s_1 .. s_{M-2}
    std::vector<double> a(static_cast<std::size_t>(n)), b(static_cast<std::size_t>(n)),
                        c(static_cast<std::size_t>(n)),
                        rhs(static_cast<std::size_t>(n) * static_cast<std::size_t>(M), 0.0);
    for (int i = 0; i < n; ++i) {
        const int k = i + 1;
        const double hl = x[static_cast<std::size_t>(k)] - x[static_cast<std::size_t>(k - 1)];
        const double hr = x[static_cast<std::size_t>(k + 1)] - x[static_cast<std::size_t>(k)];
        a[static_cast<std::size_t>(i)] = hl;
        b[static_cast<std::size_t>(i)] = 2.0 * (hl + hr);
        c[static_cast<std::size_t>(i)] = hr;
        rhs[static_cast<std::size_t>(i) * M + static_cast<std::size_t>(k + 1)] += 6.0 / hr;
        rhs[static_cast<std::size_t>(i) * M + static_cast<std::size_t>(k)]     -= 6.0 / hr + 6.0 / hl;
        rhs[static_cast<std::size_t>(i) * M + static_cast<std::size_t>(k - 1)] += 6.0 / hl;
    }
    // Fold s_0 and s_{M-1} away with the not-a-knot relations.  a[0] and c[n-1]
    // multiply nodes that are no longer unknowns, so they go to zero.
    {
        const double h0 = x[1] - x[0], h1 = x[2] - x[1];
        b[0] += a[0] * (1.0 + h0 / h1);
        c[0] -= a[0] * (h0 / h1);
        a[0] = 0.0;
        const double hn1 = x[static_cast<std::size_t>(M - 1)] - x[static_cast<std::size_t>(M - 2)];
        const double hn2 = x[static_cast<std::size_t>(M - 2)] - x[static_cast<std::size_t>(M - 3)];
        b[static_cast<std::size_t>(n - 1)] += c[static_cast<std::size_t>(n - 1)] * (1.0 + hn1 / hn2);
        a[static_cast<std::size_t>(n - 1)] -= c[static_cast<std::size_t>(n - 1)] * (hn1 / hn2);
        c[static_cast<std::size_t>(n - 1)] = 0.0;
    }
    // Thomas, all M right-hand sides at once.
    for (int i = 1; i < n; ++i) {
        const double f = a[static_cast<std::size_t>(i)] / b[static_cast<std::size_t>(i - 1)];
        b[static_cast<std::size_t>(i)] -= f * c[static_cast<std::size_t>(i - 1)];
        for (int q = 0; q < M; ++q)
            rhs[static_cast<std::size_t>(i) * M + static_cast<std::size_t>(q)] -=
                f * rhs[static_cast<std::size_t>(i - 1) * M + static_cast<std::size_t>(q)];
    }
    for (int i = n - 1; i >= 0; --i)
        for (int q = 0; q < M; ++q) {
            double v = rhs[static_cast<std::size_t>(i) * M + static_cast<std::size_t>(q)];
            if (i + 1 < n)
                v -= c[static_cast<std::size_t>(i)]
                   * W[static_cast<std::size_t>(i + 2) * M + static_cast<std::size_t>(q)];
            W[static_cast<std::size_t>(i + 1) * M + static_cast<std::size_t>(q)] =
                v / b[static_cast<std::size_t>(i)];
        }
    // The two end rows are the not-a-knot combinations, not zeros.
    {
        const double h0 = x[1] - x[0], h1 = x[2] - x[1];
        for (int q = 0; q < M; ++q)
            W[static_cast<std::size_t>(0) * M + static_cast<std::size_t>(q)] =
                (1.0 + h0 / h1) * W[static_cast<std::size_t>(1) * M + static_cast<std::size_t>(q)]
                     - (h0 / h1) * W[static_cast<std::size_t>(2) * M + static_cast<std::size_t>(q)];
        const double hn1 = x[static_cast<std::size_t>(M - 1)] - x[static_cast<std::size_t>(M - 2)];
        const double hn2 = x[static_cast<std::size_t>(M - 2)] - x[static_cast<std::size_t>(M - 3)];
        for (int q = 0; q < M; ++q)
            W[static_cast<std::size_t>(M - 1) * M + static_cast<std::size_t>(q)] =
                (1.0 + hn1 / hn2) * W[static_cast<std::size_t>(M - 2) * M + static_cast<std::size_t>(q)]
                     - (hn1 / hn2) * W[static_cast<std::size_t>(M - 3) * M + static_cast<std::size_t>(q)];
    }
}

// ── the blend itself ──────────────────────────────────────────────────────
//
//  w[q], dw[q], ddw[q]: the value and the first two derivatives with respect to
//  the scalar the ladder rides on, as weights on the node values.  `dw` and
//  `ddw` may be null.  Outside the node range the blend is CLAMPED (weight 1 on
//  the end node, zero derivatives) -- that is a statement, not an extrapolation:
//  past the top node the ladder holds its densest kernel.
void ladder_cardinal(const std::vector<double>& x, double q, WdaBlend blend,
                     const std::vector<double>& spline_w,
                     double* w, double* dw, double* ddw) {
    const int M = static_cast<int>(x.size());
    for (int i = 0; i < M; ++i) {
        w[i] = 0.0;
        if (dw) dw[i] = 0.0;
        if (ddw) ddw[i] = 0.0;
    }
    if (M == 0) return;
    if (M == 1 || q <= x[0]) { w[0] = 1.0; return; }
    if (q >= x[static_cast<std::size_t>(M - 1)]) { w[M - 1] = 1.0; return; }

    int m = 0;
    while (m + 2 < M && x[static_cast<std::size_t>(m + 1)] < q) ++m;
    const double x0 = x[static_cast<std::size_t>(m)], x1 = x[static_cast<std::size_t>(m + 1)];
    const double dx = x1 - x0;

    if (blend == WdaBlend::kSpline && M >= 3
        && spline_w.size() == static_cast<std::size_t>(M) * static_cast<std::size_t>(M)) {
        // On [x_m, x_m+1] with A = (x_{m+1} - q)/h and B = 1 - A:
        //   y = A y_m + B y_{m+1} + (A^3-A) h^2/6 sigma_m + (B^3-B) h^2/6 sigma_{m+1}
        // and sigma is itself a linear map on y, so this is again cardinal.
        const double A = (x1 - q) / dx, B = 1.0 - A;
        const double cA = (A * A * A - A) * dx * dx / 6.0,
                     cB = (B * B * B - B) * dx * dx / 6.0;
        const double dA = (-3.0 * A * A + 1.0) * dx / 6.0,
                     dB = ( 3.0 * B * B - 1.0) * dx / 6.0;
        for (int i = 0; i < M; ++i) {
            const double sm = spline_w[static_cast<std::size_t>(m) * M + static_cast<std::size_t>(i)];
            const double sp = spline_w[static_cast<std::size_t>(m + 1) * M + static_cast<std::size_t>(i)];
            const double e_m = (i == m) ? 1.0 : 0.0, e_p = (i == m + 1) ? 1.0 : 0.0;
            w[i] = A * e_m + B * e_p + cA * sm + cB * sp;
            if (dw) dw[i] = (e_p - e_m) / dx + dA * sm + dB * sp;
            if (ddw) ddw[i] = A * sm + B * sp;
        }
        return;
    }

    if (blend == WdaBlend::kHermite && M >= 3) {
        const double t = (q - x0) / dx, t2 = t * t, t3 = t2 * t;
        const double h00 =  2*t3 - 3*t2 + 1, h10 = t3 - 2*t2 + t;
        const double h01 = -2*t3 + 3*t2,     h11 = t3 - t2;
        const double g00 =  6*t2 - 6*t,      g10 = 3*t2 - 4*t + 1;
        const double g01 = -6*t2 + 6*t,      g11 = 3*t2 - 2*t;
        // Second derivatives of the basis: what the analytic Hessian's fourth
        // term needs, and why the linear blend never had one -- there they are
        // all identically zero.
        const double f00 =  12*t - 6, f10 = 6*t - 4;
        const double f01 = -12*t + 6, f11 = 6*t - 2;
        w[m]     += h00;  w[m + 1]     += h01;
        if (dw)  { dw[m]  += g00 / dx;  dw[m + 1]  += g01 / dx; }
        if (ddw) { ddw[m] += f00 / (dx * dx); ddw[m + 1] += f01 / (dx * dx); }
        // The slope terms carry an explicit dx, so their derivatives lose one
        // power of it each: h*dx -> g -> f/dx.
        double sw[5];
        int first = 0, cnt = 0;
        const double cs[2]  = {h10 * dx, h11 * dx};
        const double dcs[2] = {g10, g11};
        const double dds[2] = {f10 / dx, f11 / dx};
        for (int e = 0; e < 2; ++e) {
            ladder_slope_weights(x, m + e, &first, sw, &cnt);
            for (int a = 0; a < cnt; ++a) {
                w[first + a] += cs[e] * sw[a];
                if (dw)  dw[first + a]  += dcs[e] * sw[a];
                if (ddw) ddw[first + a] += dds[e] * sw[a];
            }
        }
        return;
    }

    // linear (C0)
    const double t = (q - x0) / dx;
    w[m] = 1.0 - t;  w[m + 1] = t;
    if (dw) { dw[m] = -1.0 / dx; dw[m + 1] = 1.0 / dx; }
}

void ladder_cardinal_third(const std::vector<double>& x, double q, WdaBlend blend,
                           const std::vector<double>& spline_w, double* w3) {
    const int M = static_cast<int>(x.size());
    for (int i = 0; i < M; ++i) w3[i] = 0.0;
    if (M < 3 || q <= x[0] || q >= x[static_cast<std::size_t>(M - 1)]) return;   // clamped, or linear: zero
    int m = 0;
    while (m + 2 < M && x[static_cast<std::size_t>(m + 1)] < q) ++m;
    const double dx = x[static_cast<std::size_t>(m + 1)] - x[static_cast<std::size_t>(m)];
    if (blend == WdaBlend::kSpline
        && spline_w.size() == static_cast<std::size_t>(M) * static_cast<std::size_t>(M)) {
        // y''' on [x_m, x_{m+1}] is (sigma_{m+1} - sigma_m) / h, with sigma a linear map on the node values
        for (int i = 0; i < M; ++i)
            w3[i] = (spline_w[static_cast<std::size_t>(m + 1) * M + static_cast<std::size_t>(i)]
                     - spline_w[static_cast<std::size_t>(m) * M + static_cast<std::size_t>(i)]) / dx;
        return;
    }
    if (blend != WdaBlend::kHermite) return;   // linear: zero
    // d^3/dt^3 of h00, h01, h10, h11 = 12, -12, 6, 6; each d/dq brings 1/dx, and the slope terms carry one dx
    const double inv3 = 1.0 / (dx * dx * dx);
    w3[m] += 12.0 * inv3;
    w3[m + 1] += -12.0 * inv3;
    double sw[5];
    int first = 0, cnt = 0;
    for (int e = 0; e < 2; ++e) {
        ladder_slope_weights(x, m + e, &first, sw, &cnt);
        for (int a = 0; a < cnt; ++a) w3[first + a] += 6.0 * dx * inv3 * sw[a];
    }
}

}  // namespace cdft
