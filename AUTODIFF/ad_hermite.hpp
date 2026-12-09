#pragma once
//  ad::HermiteTable -- a tensor-product Hermite interpolant, degree 2K+1 = 7 per axis, C^3 across every knot.
//
//  ── why Hermite, why degree 7 (user, 2026-11-21) ──────────────────────────
//  A cubic spline (TensorCubicSpline) is C^2: its third partials JUMP at every knot.  A functional that reads
//  f''' -- kWDAfe's route channel, whose energy carries f'' and whose gradient f''' -- then has a KINK at every
//  knot, and Newton stalls at a residual floor set by the jump (IRMOF-1 regeneration C: floors 1e-5..1.3e-4 at 65
//  nodes, falling with the knot spacing: 129 / 257 nodes converged the same points).  Lower-order Hermite does not
//  help (cubic: C^1; quintic: C^2, f''' still jumps).  Degree 7 per axis with f and every mixed partial of order
//  <= 3 per axis at the nodes makes all those partials continuous: no kink, at any node count.  The node data are
//  EXACT derivatives (automatic differentiation, ad_jet.hpp) -- differences of a direct evaluation would put their
//  noise straight into the interpolant.
//
//  ── shared, and a drop-in for the cubic table ────────────────────────────
//  Model-free (cpp/AUTODIFF): FMSA uses it first; MSA_exact and SCOZA_model are to store their tables in the same
//  format (user via cDFT_main, 2026-11-21).  Its queries mirror TensorCubicSpline's (lo/hi/nodes, eval with
//  gradient / Hessian / third partials, excursion, has_third_join) so a bulk model can serve either behind the
//  same seam, with the same box semantics: inside the box the interpolant, outside it the edge cell's polynomial
//  continued, and the excursion recorded (in units of the axis span) for the caller to read.
//
//  ── layout ────────────────────────────────────────────────────────────────
//  Uniform nodes x_d,k = lo_d + k h_d, k = 0..m_d - 1.  Nodes in C order (axis 0 slowest -- TensorCubicSpline's).
//  Per node, (K+1)^d numbers: d^{j} f / dx^{j} for every multi-index j with each j_a <= K, j in ad::Jet's order
//  (axis 0 FASTEST within the node), as DERIVATIVES (not Taylor coefficients).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ad {

class HermiteTable {
public:
    static constexpr int K = 3;                 ///< derivative order per axis at the nodes
    static constexpr int kDeg = 2 * K + 1;      ///< polynomial degree per axis

    /// m: nodes per axis (>= 2); lo/hi: the box; data: per node (K+1)^d derivatives, layout above
    void build(const std::vector<int>& m, const std::vector<double>& lo, const std::vector<double>& hi,
               std::vector<double> data) {
        const std::size_t d = m.size();
        if (d == 0 || d > 4 || lo.size() != d || hi.size() != d)
            throw std::invalid_argument("ad::HermiteTable: 1 to 4 axes, one lo/hi per axis");
        std::size_t nn = 1;
        for (std::size_t a = 0; a < d; ++a) {
            if (m[a] < 2 || !(hi[a] > lo[a])) throw std::invalid_argument("ad::HermiteTable: m >= 2 and hi > lo per axis");
            nn *= static_cast<std::size_t>(m[a]);
        }
        per_node_ = 1;
        for (std::size_t a = 0; a < d; ++a) per_node_ *= static_cast<std::size_t>(K + 1);
        if (data.size() != nn * per_node_) throw std::invalid_argument("ad::HermiteTable: data size != nodes x (K+1)^d");
        for (double v : data)
            if (!std::isfinite(v)) throw std::invalid_argument("ad::HermiteTable: non-finite node data");
        m_ = m; lo_ = lo; hi_ = hi; data_ = std::move(data);
        h_.resize(d);
        for (std::size_t a = 0; a < d; ++a) h_[a] = (hi[a] - lo[a]) / (m[a] - 1);
        // h^(j-r) for every exponent eval uses (j - r in -3..K), by the SAME std::pow call eval made per evaluation
        // before 2026-11-25 (perf_kwda): eval's values are unchanged bit for bit, without 2^d (K+1) 4 pow calls each
        hpow_.assign(d, {});
        for (std::size_t a = 0; a < d; ++a)
            for (int e = -3; e <= K; ++e) hpow_[a][static_cast<std::size_t>(e + 3)] = std::pow(h_[a], e);
        static std::atomic<std::uint64_t> builds{0};
        generation_ = ++builds;
        excursion_ = 0.0;
    }
    /// a process-wide id of this build (0 before any): a cache keyed on it cannot outlive a rebuild
    std::uint64_t generation() const { return generation_; }

    int dim() const { return static_cast<int>(m_.size()); }
    bool ready() const { return !m_.empty(); }
    double lo(int a) const { return lo_[static_cast<std::size_t>(a)]; }
    double hi(int a) const { return hi_[static_cast<std::size_t>(a)]; }
    int nodes(int a) const { return m_[static_cast<std::size_t>(a)]; }
    /// how far outside the box any evaluation has gone, in units of the axis span (0 while inside)
    double excursion() const { return excursion_; }
    /// The stored node data (layout of build), for references that re-evaluate the same polynomial exactly.
    const std::vector<double>& data() const { return data_; }
    /// C^3: no partial of order <= 3 per axis jumps at a knot
    bool has_third_join(const double*) const { return false; }

    double value(const double* x) const { return eval(x, nullptr, nullptr, nullptr); }

    /// value; grad (d), hess (d x d row-major), third (d^3, [i][j][k]) when non-null
    double eval(const double* x, double* grad, double* hess, double* third) const {
        if (!ready()) throw std::logic_error("ad::HermiteTable: not built");
        const std::size_t d = m_.size();
        // per axis: the cell, local t, and the 1-D basis factors B[a][e][j][r] = h^{j-r} H^{(r)}_{e,j}(t)
        std::array<int, 4> cell{};
        std::array<std::array<std::array<std::array<double, 4>, K + 1>, 2>, 4> B{};
        for (std::size_t a = 0; a < d; ++a) {
            const double xa = x[a];
            if (!std::isfinite(xa)) throw std::domain_error("ad::HermiteTable: non-finite coordinate");
            const double span = hi_[a] - lo_[a];
            if (xa < lo_[a]) excursion_ = std::max(excursion_, (lo_[a] - xa) / span);
            if (xa > hi_[a]) excursion_ = std::max(excursion_, (xa - hi_[a]) / span);
            const double u = (xa - lo_[a]) / h_[a];
            int c = static_cast<int>(std::floor(u));
            c = std::max(0, std::min(c, m_[a] - 2));
            cell[a] = c;
            const double t = u - c;
            for (int e = 0; e < 2; ++e)
                for (int j = 0; j <= K; ++j)
                    for (int r = 0; r <= 3; ++r)
                        B[a][static_cast<std::size_t>(e)][static_cast<std::size_t>(j)][static_cast<std::size_t>(r)] =
                            hpow_[a][static_cast<std::size_t>(j - r + 3)] * basis(e, j, r, t);
        }
        // sum over the 2^d corners and the (K+1)^d derivative slots, for every requested derivative order r
        double val = 0.0;
        std::vector<double> g(d, 0.0), H(d * d, 0.0), T(d * d * d, 0.0);
        const bool want_g = grad, want_h = hess, want_t = third;
        const std::size_t corners = std::size_t{1} << d;
        for (std::size_t cr = 0; cr < corners; ++cr) {
            std::size_t node = 0;
            std::array<int, 4> e{};
            for (std::size_t a = 0; a < d; ++a) {
                e[a] = static_cast<int>((cr >> a) & 1u);
                node = node * static_cast<std::size_t>(m_[a]) + static_cast<std::size_t>(cell[a] + e[a]);
            }
            const double* D = &data_[node * per_node_];
            for (std::size_t q = 0; q < per_node_; ++q) {
                if (D[q] == 0.0) continue;
                std::array<int, 4> j{};
                std::size_t rem = q;
                for (std::size_t a = 0; a < d; ++a) { j[a] = static_cast<int>(rem % (K + 1)); rem /= (K + 1); }
                // the product over axes of B[a][e][j][r_a], for r = 0 and the requested derivative patterns
                auto fac = [&](std::size_t a, int r) {
                    return B[a][static_cast<std::size_t>(e[a])][static_cast<std::size_t>(j[a])][static_cast<std::size_t>(r)];
                };
                double p0 = D[q];
                for (std::size_t a = 0; a < d; ++a) p0 *= fac(a, 0);
                val += p0;
                if (!want_g && !want_h && !want_t) continue;
                // general derivative: counts r[a] of each axis among (i), (i,k), (i,k,l)
                auto deriv = [&](const std::array<int, 4>& r) {
                    double p = D[q];
                    for (std::size_t a = 0; a < d; ++a) p *= fac(a, r[a]);
                    return p;
                };
                if (want_g)
                    for (std::size_t i = 0; i < d; ++i) { std::array<int, 4> r{}; r[i] = 1; g[i] += deriv(r); }
                if (want_h)
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t k = i; k < d; ++k) { std::array<int, 4> r{}; ++r[i]; ++r[k]; H[i * d + k] += deriv(r); }
                if (want_t)
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t k = i; k < d; ++k)
                            for (std::size_t l = k; l < d; ++l) {
                                std::array<int, 4> r{}; ++r[i]; ++r[k]; ++r[l];
                                T[(i * d + k) * d + l] += deriv(r);
                            }
            }
        }
        if (grad) for (std::size_t i = 0; i < d; ++i) grad[i] = g[i];
        if (hess)
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t k = 0; k < d; ++k) hess[i * d + k] = H[std::min(i, k) * d + std::max(i, k)];
        if (third)
            for (std::size_t i = 0; i < d; ++i)
                for (std::size_t k = 0; k < d; ++k)
                    for (std::size_t l = 0; l < d; ++l) {
                        std::array<std::size_t, 3> s{i, k, l};
                        std::sort(s.begin(), s.end());
                        third[(i * d + k) * d + l] = T[(s[0] * d + s[1]) * d + s[2]];
                    }
        if (!std::isfinite(val)) throw std::runtime_error("ad::HermiteTable: non-finite result");
        return val;
    }

    /// All fourth partials (d^4, [i][j][k][l], symmetric) of the polynomial on the SAME cell eval selects (floor of
    /// the local coordinate, clamped to the boundary cells).  The table is C^3: at an interior face the pure normal
    /// fourth partial of the two neighbouring cells differs, and a difference of third partials straddling the face
    /// reads neither (Codex 2026-11-22, theoretical_verification reports/wda-hermite-derivative-remainder); this
    /// differentiates the selected cell's own polynomial.
    ///
    /// Arithmetic (Codex, theoretical repo b91e3e4): along an axis the derivative order exceeds or equals the data's,
    /// where the two ends' contributions nearly cancel and h^-r amplifies the rounding (0.035 against the stored
    /// polynomial on a 65-node FMSA table, by the expanded sum).  Exactly, a line's polynomial is its near end's
    /// cubic Taylor polynomial plus the Hermite interpolant of the far-end residuals r_j = D_far,j - (d^j Taylor)(far)
    /// (line_derivative); the tensor product is contracted one axis at a time, each axis's result being the next
    /// axis's line data.  eval's arithmetic is left as it was.
    void fourth(const double* x, double* out) const {
        if (!ready()) throw std::logic_error("ad::HermiteTable: not built");
        const std::size_t d = m_.size();
        std::array<int, 4> cell{};
        std::array<double, 4> t{};
        for (std::size_t a = 0; a < d; ++a) {
            if (!std::isfinite(x[a])) throw std::domain_error("ad::HermiteTable: non-finite coordinate");
            const double u = (x[a] - lo_[a]) / h_[a];
            int c = static_cast<int>(std::floor(u));
            c = std::max(0, std::min(c, m_[a] - 2));
            cell[a] = c;
            t[a] = u - c;
        }
        // the cell's corner data, blk[(corner bits, axis 0 lowest) * per_node + slot]
        const std::size_t corners = std::size_t{1} << d;
        std::vector<double> blk(corners * per_node_);
        for (std::size_t cr = 0; cr < corners; ++cr) {
            std::size_t node = 0;
            for (std::size_t a = 0; a < d; ++a)
                node = node * static_cast<std::size_t>(m_[a]) + static_cast<std::size_t>(cell[a] + ((cr >> a) & 1u));
            for (std::size_t q = 0; q < per_node_; ++q) blk[cr * per_node_ + q] = data_[node * per_node_ + q];
        }
        std::vector<double> F(d * d * d * d, 0.0);
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t k = i; k < d; ++k)
                for (std::size_t l = k; l < d; ++l)
                    for (std::size_t n = l; n < d; ++n) {
                        std::array<int, 4> r{};
                        ++r[i]; ++r[k]; ++r[l]; ++r[n];
                        // contraction order: the highest derivative order first, on the stored data themselves (its
                        // residuals are then formed from exact inputs); ties: the narrower axis first
                        std::array<std::size_t, 4> ord{0, 1, 2, 3};
                        // A plain insertion sort over d <= 4: std::sort here tripped GCC 13's -Warray-bounds under
                        // the sanitizer build (a false positive from inlining its 16-element insertion threshold on a
                        // 4-element array).  Below that threshold std::sort IS this stable insertion sort, so the
                        // order is unchanged.
                        const auto before = [&](std::size_t p, std::size_t q) {
                            return r[p] != r[q] ? r[p] > r[q] : h_[p] < h_[q];
                        };
                        for (std::size_t u = 1; u < d; ++u)
                            for (std::size_t v = u; v > 0 && before(ord[v], ord[v - 1]); --v)
                                std::swap(ord[v], ord[v - 1]);
                        // cur holds the remaining axes `alive` (in the original order): corner bit and slot digit of
                        // the k-th alive axis at position k
                        std::vector<std::size_t> alive(d);
                        for (std::size_t a = 0; a < d; ++a) alive[a] = a;
                        std::vector<double> cur = blk, nxt;
                        for (std::size_t step = 0; step < d; ++step) {
                            const std::size_t a = ord[step];
                            const std::size_t pos = static_cast<std::size_t>(std::find(alive.begin(), alive.end(), a) - alive.begin());
                            const std::size_t na = alive.size(), na2 = na - 1;
                            std::size_t nc2 = std::size_t{1} << na2, ps = 1, ps2 = 1, sstride = 1;
                            for (std::size_t b = 0; b < na; ++b) ps *= K + 1;
                            ps2 = ps / (K + 1);
                            for (std::size_t b = 0; b < pos; ++b) sstride *= K + 1;
                            nxt.assign(nc2 * ps2, 0.0);
                            for (std::size_t c2 = 0; c2 < nc2; ++c2)
                                for (std::size_t q2 = 0; q2 < ps2; ++q2) {
                                    // insert axis `pos` back into the reduced corner / slot indices
                                    const std::size_t clo = c2 & ((std::size_t{1} << pos) - 1), chi = c2 >> pos;
                                    const std::size_t qlo = q2 % sstride, qhi = q2 / sstride;
                                    double D[2][K + 1];
                                    for (int e = 0; e < 2; ++e)
                                        for (int j = 0; j <= K; ++j) {
                                            const std::size_t cc = clo | (static_cast<std::size_t>(e) << pos) | (chi << (pos + 1));
                                            const std::size_t qq = qlo + sstride * (static_cast<std::size_t>(j) + (K + 1) * qhi);
                                            D[e][j] = cur[cc * ps + qq];
                                        }
                                    nxt[c2 * ps2 + q2] = line_derivative(D, h_[a], t[a], r[a]);
                                }
                            cur.swap(nxt);
                            alive.erase(alive.begin() + static_cast<std::ptrdiff_t>(pos));
                        }
                        F[((i * d + k) * d + l) * d + n] = cur[0];
                    }
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t k = 0; k < d; ++k)
                for (std::size_t l = 0; l < d; ++l)
                    for (std::size_t n = 0; n < d; ++n) {
                        std::array<std::size_t, 4> s{i, k, l, n};
                        std::sort(s.begin(), s.end());
                        out[((i * d + k) * d + l) * d + n] = F[((s[0] * d + s[1]) * d + s[2]) * d + s[3]];
                    }
    }

    /// d^r/dx^r at local t of the 1-D degree-7 Hermite line with end data D[e][j] = d^j f/dx^j (cell width h), in the
    /// residual form: near end n (t < 1/2: left), far end f, signed step H = x_f - x_n,
    ///   p = Taylor_n + Sum_j h^j rho_j H_{f,j},   rho_j = D[f][j] - (d^j Taylor_n)(x_f),
    /// each rho_j formed from the difference of the end data first and the Taylor increments then removed with FMA.
    static double line_derivative(const double (&D)[2][K + 1], double h, double t, int r) {
        const int en = t < 0.5 ? 0 : 1, ef = 1 - en;
        const double H = (ef - en) * h;
        const double* n0 = D[en];
        const double* f0 = D[ef];
        // the linear increment first, with one rounding (FMA), then the smaller higher-order terms
        const double H2 = H * H;
        const double rho[4] = {
            std::fma(-H2, std::fma(H / 6.0, n0[3], 0.5 * n0[2]), std::fma(-H, n0[1], f0[0] - n0[0])),
            std::fma(-0.5 * H2, n0[3], std::fma(-H, n0[2], f0[1] - n0[1])),
            std::fma(-H, n0[3], f0[2] - n0[2]),
            f0[3] - n0[3]};
        // d^r of the near end's Taylor polynomial at x - x_n = delta
        const double delta = (t - en) * h;
        double taylor = 0.0;
        for (int j = K; j >= r; --j) {
            double c = n0[j];
            for (int q = 1; q <= j - r; ++q) c /= q;
            taylor = taylor * delta + c;
        }
        double res = 0.0;
        for (int j = 0; j <= K; ++j) res += rho[j] * std::pow(h, j - r) * basis(ef, j, r, t);
        return taylor + res;
    }

    /// d^r/dt^r of the degree-7 Hermite basis H_{e,j} on [0, 1] (e = 0 left, 1 right; H^{(i)}_{e,j}(e') = delta)
    static double basis(int e, int j, int r, double t) {
        const auto& C = coefficients()[static_cast<std::size_t>(e * (K + 1) + j)];
        double acc = 0.0;
        for (int p = kDeg; p >= r; --p) {   // Horner on the r-th derivative's coefficients
            double c = C[static_cast<std::size_t>(p)];
            for (int q = 0; q < r; ++q) c *= (p - q);
            acc = acc * t + c;
        }
        return acc;
    }

private:
    /// The 8 basis polynomials' monomial coefficients, in CLOSED form (exact: small integers over j!):
    ///     H_{0,j}(t) = t^j / j! (1 - t)^4 Sum_{k=0}^{3-j} binom(3+k, k) t^k,     H_{1,j}(t) = (-1)^j H_{0,j}(1 - t).
    /// (A numerical 8 x 8 solve left ~1e-16 where these are exactly zero; times h^-3 that is 1e-10 in a third
    /// partial at a node -- test_hermite_table HT-2 caught it.)
    static const std::array<std::array<double, kDeg + 1>, 2 * (K + 1)>& coefficients() {
        static const auto C = [] {
            constexpr int n = kDeg + 1;
            using Poly = std::array<double, n>;
            auto mul = [](const Poly& a, const Poly& b) {
                Poly r{};
                for (int p = 0; p < n; ++p)
                    for (int q = 0; p + q < n; ++q) r[static_cast<std::size_t>(p + q)] += a[static_cast<std::size_t>(p)] * b[static_cast<std::size_t>(q)];
                return r;
            };
            Poly one_minus_t4{};   // (1 - t)^4
            const double b4[] = {1, -4, 6, -4, 1};
            for (int p = 0; p <= 4; ++p) one_minus_t4[static_cast<std::size_t>(p)] = b4[p];
            std::array<Poly, 2 * (K + 1)> out{};
            for (int j = 0; j <= K; ++j) {
                Poly tj{};
                double fact = 1.0;
                for (int q = 2; q <= j; ++q) fact *= q;
                tj[static_cast<std::size_t>(j)] = 1.0 / fact;
                Poly sum{};
                for (int k = 0; k <= K - j; ++k) {
                    double bin = 1.0;   // binom(3 + k, k)
                    for (int q = 1; q <= k; ++q) bin = bin * (K + q) / q;
                    sum[static_cast<std::size_t>(k)] = bin;
                }
                const Poly left = mul(mul(tj, one_minus_t4), sum);
                out[static_cast<std::size_t>(j)] = left;
                // right: (-1)^j left(1 - t), expanded: (1 - t)^p = Sum_q binom(p, q) (-t)^q
                Poly right{};
                for (int p = 0; p < n; ++p) {
                    double bin = 1.0;
                    for (int q = 0; q <= p; ++q) {
                        right[static_cast<std::size_t>(q)] += left[static_cast<std::size_t>(p)] * bin * ((q % 2) ? -1.0 : 1.0);
                        bin = bin * (p - q) / (q + 1);
                    }
                }
                if (j % 2) for (double& v : right) v = -v;
                out[static_cast<std::size_t>(K + 1 + j)] = right;
            }
            return out;
        }();
        return C;
    }

    std::vector<int> m_;
    std::vector<double> lo_, hi_, h_, data_;
    std::vector<std::array<double, K + 4>> hpow_;   ///< hpow_[a][e + 3] = std::pow(h_[a], e), e = -3..K
    std::uint64_t generation_ = 0;
    std::size_t per_node_ = 0;
    mutable double excursion_ = 0.0;
};

}  // namespace ad
