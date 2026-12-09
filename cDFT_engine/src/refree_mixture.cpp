#include "cdft/refree_mixture.hpp"

#include "cdft/functional.hpp"   // SeparableWeights

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

namespace cdft {

namespace {
/// d^n/dx^n x^e = e!/(e-n)! x^(e-n)
double dpow(double x, int e, int n) {
    if (n > e) return 0.0;
    double c = 1.0;
    for (int q = 0; q < n; ++q) c *= static_cast<double>(e - q);
    double p = 1.0;
    for (int q = 0; q < e - n; ++q) p *= x;
    return c * p;
}

void all_terms(int ns, int deg, std::vector<std::vector<int>>& out) {
    out.clear();
    std::vector<int> e(static_cast<std::size_t>(ns), 0);
    std::function<void(int, int)> rec = [&](int a, int left) {
        if (a == ns - 1) {
            for (int v = 0; v <= left; ++v) {
                e[static_cast<std::size_t>(a)] = v;
                out.push_back(e);
            }
            return;
        }
        for (int v = 0; v <= left; ++v) {
            e[static_cast<std::size_t>(a)] = v;
            rec(a + 1, left - v);
        }
    };
    rec(0, deg);
    std::stable_sort(out.begin(), out.end(), [](const std::vector<int>& p, const std::vector<int>& q) {
        int sp = 0, sq = 0;
        for (int v : p) sp += v;
        for (int v : q) sq += v;
        return sp < sq;
    });
}

int total_degree(const std::vector<int>& e) {
    int s = 0;
    for (int v : e) s += v;
    return s;
}
}  // namespace

RefreePolyField::RefreePolyField(int ns, int deg, std::vector<double> hi) : ns_(ns), deg_(deg), hi_(std::move(hi)) {
    all_terms(ns, deg, terms_);
    coef_.assign(static_cast<std::size_t>(ns) * terms_.size(), 0.0);
}

void RefreePolyField::monomials(const double* s, bool d1, bool d2, bool d3, RefreeMonomials& M) const {
    // BIT-IDENTICAL to the original per-monomial evaluation (kept verbatim in tests/test_refree_poly_field.cpp as the
    // reference); perf_kwda: that evaluation was 76 % of kWDAfe_Sx's instructions.
    //   - dpow(x, e, n) = [Prod_{q<n} (e - q)] * x^(e-n) is read from tables built with the SAME successive products
    //     (c from 1.0 times (e - q) for q = 0, 1, ...; p from 1.0 times x, e - n times), so each value is the same double;
    //   - deriv() multiplies those factors into v in the same species order, divides by hi_ cnt times in the same order
    //     and stops at an exact zero, as before;
    //   - a mixed derivative is a function of the counts only, so (k, l) and (l, k) (and the permutations at third
    //     order) are computed once and copied -- the same computation would give the same bits;
    //   - the values do not depend on the coefficients, so every field on this basis can share them (rf_channels).
    d2 = d2 || d3;
    d1 = d1 || d2;
    const int n = ns_;
    const std::size_t nsz = static_cast<std::size_t>(n), T = terms_.size();
    const int P = deg_ + 1;
    thread_local std::vector<double> x, pw, dp;
    x.resize(nsz);
    pw.resize(nsz * static_cast<std::size_t>(P));
    for (std::size_t a = 0; a < nsz; ++a) {
        x[a] = s[a] / hi_[a];
        double p = 1.0;
        pw[a * static_cast<std::size_t>(P)] = p;
        for (int k = 1; k < P; ++k) { p *= x[a]; pw[a * static_cast<std::size_t>(P) + static_cast<std::size_t>(k)] = p; }
    }
    dp.assign(nsz * static_cast<std::size_t>(P) * 4, 0.0);   // dp[(a P + e) 4 + nd] = dpow(x_a, e, nd), nd <= 3
    for (std::size_t a = 0; a < nsz; ++a)
        for (int e = 0; e < P; ++e)
            for (int nd = 0; nd <= 3 && nd <= e; ++nd) {
                double c = 1.0;
                for (int q = 0; q < nd; ++q) c *= static_cast<double>(e - q);
                dp[(a * static_cast<std::size_t>(P) + static_cast<std::size_t>(e)) * 4 + static_cast<std::size_t>(nd)] =
                    c * pw[a * static_cast<std::size_t>(P) + static_cast<std::size_t>(e - nd)];
            }
    M.ns = n;
    M.terms = T;
    M.d1 = d1; M.d2 = d2; M.d3 = d3;
    M.m0.assign(T, 0.0);
    M.m1.assign(d1 ? T * nsz : 0, 0.0);
    M.m2.assign(d2 ? T * nsz * nsz : 0, 0.0);
    M.m3.assign(d3 ? T * nsz * nsz * nsz : 0, 0.0);
    int cnt[3] = {0, 0, 0};
    auto deriv = [&](const std::vector<int>& e) {   // the original deriv(), table-driven
        double v = 1.0;
        for (std::size_t a = 0; a < nsz; ++a) {
            const int ea = e[a], ca = cnt[a];
            v *= (ca > ea) ? 0.0 : dp[(a * static_cast<std::size_t>(P) + static_cast<std::size_t>(ea)) * 4 + static_cast<std::size_t>(ca)];
            for (int q = 0; q < ca; ++q) v /= hi_[a];
            if (v == 0.0) break;
        }
        return v;
    };
    for (std::size_t t = 0; t < T; ++t) {
        const auto& e = terms_[t];
        cnt[0] = cnt[1] = cnt[2] = 0;
        M.m0[t] = deriv(e);
        double* m1 = d1 ? &M.m1[t * nsz] : nullptr;
        double* m2 = d2 ? &M.m2[t * nsz * nsz] : nullptr;
        double* m3 = d3 ? &M.m3[t * nsz * nsz * nsz] : nullptr;
        for (int k = 0; k < n && d1; ++k) {
            cnt[0] = cnt[1] = cnt[2] = 0; ++cnt[k];
            m1[k] = deriv(e);
            for (int l = 0; l < n && d2; ++l) {
                if (l < k) {
                    m2[k * n + l] = m2[l * n + k];
                } else {
                    cnt[0] = cnt[1] = cnt[2] = 0; ++cnt[k]; ++cnt[l];
                    m2[k * n + l] = deriv(e);
                }
                for (int m = 0; m < n && d3; ++m) {
                    int i3 = k, j3 = l, h3 = m;   // the sorted representative of {k, l, m}, visited earlier in this loop
                    if (i3 > j3) std::swap(i3, j3);
                    if (j3 > h3) std::swap(j3, h3);
                    if (i3 > j3) std::swap(i3, j3);
                    if (i3 == k && j3 == l && h3 == m) {
                        cnt[0] = cnt[1] = cnt[2] = 0; ++cnt[k]; ++cnt[l]; ++cnt[m];
                        m3[(k * n + l) * n + m] = deriv(e);
                    } else {
                        m3[(k * n + l) * n + m] = m3[(i3 * n + j3) * n + h3];
                    }
                }
            }
        }
    }
}

namespace {
/// accumulate() for a compile-time species count and output set: the same loops, skips and per-output order over t as
/// the general version below, so every output is the same double (perf_kwda; tests/test_refree_poly_field RP-1..RP-3)
template <int N, bool WD1, bool WD2, bool WD3>
void accumulate_fixed(std::size_t T, const double* coef, const RefreeMonomials& M, double* L, double* dL, double* d2L,
                      double* d3L) {
    constexpr std::size_t n = static_cast<std::size_t>(N);
    if (L) std::fill(L, L + n, 0.0);
    if (WD1) std::fill(dL, dL + n * n, 0.0);
    if (WD2) std::fill(d2L, d2L + n * n * n, 0.0);
    if (WD3) std::fill(d3L, d3L + n * n * n * n, 0.0);
    for (std::size_t t = 0; t < T; ++t) {
        double any = 0.0;
        for (std::size_t j = 0; j < n; ++j) any = std::max(any, std::fabs(coef[j * T + t]));
        if (any == 0.0) continue;
        const double m0 = M.m0[t];
        const double* m1 = WD1 ? &M.m1[t * n] : nullptr;
        const double* m2 = WD2 ? &M.m2[t * n * n] : nullptr;
        const double* m3 = WD3 ? &M.m3[t * n * n * n] : nullptr;
        for (std::size_t j = 0; j < n; ++j) {
            const double c = coef[j * T + t];
            if (c == 0.0) continue;
            if (L) L[j] += c * m0;
            for (std::size_t k = 0; k < n; ++k) {
                if (WD1) dL[k * n + j] += c * m1[k];
                for (std::size_t l = 0; l < n; ++l) {
                    if (WD2) d2L[(k * n + l) * n + j] += c * m2[k * n + l];
                    if (WD3)
                        for (std::size_t m = 0; m < n; ++m) d3L[((k * n + l) * n + m) * n + j] += c * m3[(k * n + l) * n + m];
                }
            }
        }
    }
}

template <int N>
bool accumulate_dispatch(std::size_t T, const double* coef, const RefreeMonomials& M, double* L, double* dL, double* d2L,
                         double* d3L) {
    // the general loop updates d2L only inside k, l and d3L inside l: a pattern with d3L but not d2L (or d2L but not
    // dL) is covered there too, so only the nested patterns the callers use are specialised; the rest falls back
    if (dL && d2L && d3L) accumulate_fixed<N, true, true, true>(T, coef, M, L, dL, d2L, d3L);
    else if (dL && d2L && !d3L) accumulate_fixed<N, true, true, false>(T, coef, M, L, dL, d2L, nullptr);
    else if (dL && !d2L && !d3L) accumulate_fixed<N, true, false, false>(T, coef, M, L, dL, nullptr, nullptr);
    else if (!dL && !d2L && !d3L) accumulate_fixed<N, false, false, false>(T, coef, M, L, nullptr, nullptr, nullptr);
    else return false;
    return true;
}
}  // namespace

void RefreePolyField::accumulate(const RefreeMonomials& M, double* L, double* dL, double* d2L, double* d3L) const {
    const int n = ns_;
    const std::size_t nsz = static_cast<std::size_t>(n);
    if ((dL && !M.d1) || (d2L && !M.d2) || (d3L && !M.d3) || M.terms != terms_.size() || M.ns != n)
        throw std::logic_error("RefreePolyField::accumulate: the monomials were evaluated for another basis or order");
    if (n == 2 && accumulate_dispatch<2>(terms_.size(), coef_.data(), M, L, dL, d2L, d3L)) return;
    if (n == 3 && accumulate_dispatch<3>(terms_.size(), coef_.data(), M, L, dL, d2L, d3L)) return;
    if (L) std::fill(L, L + nsz, 0.0);
    if (dL) std::fill(dL, dL + nsz * nsz, 0.0);
    if (d2L) std::fill(d2L, d2L + nsz * nsz * nsz, 0.0);
    if (d3L) std::fill(d3L, d3L + nsz * nsz * nsz * nsz, 0.0);
    for (std::size_t t = 0; t < terms_.size(); ++t) {   // the original's accumulation, same order, same skips
        double any = 0.0;
        for (int j = 0; j < n; ++j) any = std::max(any, std::fabs(coef(j, t)));
        if (any == 0.0) continue;
        const double m0 = M.m0[t];
        const double* m1 = M.d1 ? &M.m1[t * nsz] : nullptr;
        const double* m2 = M.d2 ? &M.m2[t * nsz * nsz] : nullptr;
        const double* m3 = M.d3 ? &M.m3[t * nsz * nsz * nsz] : nullptr;
        for (int j = 0; j < n; ++j) {
            const double c = coef(j, t);
            if (c == 0.0) continue;
            if (L) L[j] += c * m0;
            for (int k = 0; k < n; ++k) {
                if (dL) dL[k * n + j] += c * m1[k];
                for (int l = 0; l < n; ++l) {
                    if (d2L) d2L[(k * n + l) * n + j] += c * m2[k * n + l];
                    for (int m = 0; m < n && d3L; ++m) d3L[((k * n + l) * n + m) * n + j] += c * m3[(k * n + l) * n + m];
                }
            }
        }
    }
}

void RefreePolyField::eval(const double* s, double* L, double* dL, double* d2L, double* d3L) const {
    thread_local RefreeMonomials M;
    monomials(s, dL != nullptr, d2L != nullptr, d3L != nullptr, M);
    accumulate(M, L, dL, d2L, d3L);
}

void RefreePolyField::monomial(std::size_t t, const double* s, double* value, double* grad) const {
    const auto& e = terms_[t];
    const std::size_t nsz = static_cast<std::size_t>(ns_);
    std::vector<double> x(nsz);
    for (std::size_t a = 0; a < nsz; ++a) x[a] = s[a] / hi_[a];
    double v = 1.0;
    for (std::size_t a = 0; a < nsz; ++a) v *= dpow(x[a], e[a], 0);
    if (value) *value = v;
    if (grad)
        for (std::size_t k = 0; k < nsz; ++k) {
            double g = 1.0;
            for (std::size_t a = 0; a < nsz; ++a) g *= dpow(x[a], e[a], a == k ? 1 : 0);
            grad[k] = g / hi_[k];
        }
}

std::string RefreeMixture::Report::summary() const {
    char b[256];
    std::snprintf(b, sizeof b, "%zu core tables -> common scalar basis rank %zu (reconstruction %.1e); compatible "
                  "projection degree %d on %zu samples, kernel-level residual %.1e",
                  core_tables, rank, reconstruction, degree.empty() ? 0 : degree[0], samples, projection);
    return b;
}

double RefreeMixture::excursion(const double* s) const {
    double ex = 0.0, tot = 0.0;
    for (int a = 0; a < ns_; ++a) {
        const double hi = region_.hi[static_cast<std::size_t>(a)];
        ex = std::max(ex, s[a] / hi - 1.0);
        ex = std::max(ex, -s[a] / hi);
        tot += s[a];
    }
    if (region_.total > 0.0) ex = std::max(ex, tot / region_.total - 1.0);
    return ex;
}

void RefreeMixture::check_region(const double* s) const {
    double tot = 0.0;
    for (int a = 0; a < ns_; ++a) {
        const double hi = region_.hi[static_cast<std::size_t>(a)];
        if (s[a] > hi * (1.0 + 1e-12) || s[a] < -1e-10)
            throw std::domain_error("cdft::RefreeMixture: s_" + std::to_string(a) + " = " + std::to_string(s[a])
                                    + " is outside the compatible projection's fit region [0, " + std::to_string(hi)
                                    + "]; refused rather than extrapolated");
        tot += s[a];
    }
    if (region_.total > 0.0 && tot > region_.total * (1.0 + 1e-12))
        throw std::domain_error("cdft::RefreeMixture: Sum s = " + std::to_string(tot) + " is outside the fit region's "
                                "total bound " + std::to_string(region_.total) + "; refused rather than extrapolated");
}

RefreeMixture::RefreeMixture(const std::vector<std::vector<double>>& stencils, int half,
                             const std::vector<std::size_t>& core, const SeparableWeights& weights, int ns,
                             RefreeRegion region, double rank_tol, double fit_tol, int max_degree,
                             int samples_per_axis)
    : ns_(ns), half_(half), region_(std::move(region)) {
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    build(stencils, w, std::vector<double>(w, 1.0), std::vector<double>(w, 1.0), core, weights, rank_tol, fit_tol,
          max_degree, samples_per_axis);
}

RefreeMixture::RefreeMixture(const std::vector<std::vector<double>>& rows, std::size_t M,
                             const std::vector<double>& col_weight, const std::vector<double>& h_vector,
                             const std::vector<std::size_t>& core, const SeparableWeights& weights, int ns,
                             RefreeRegion region, double rank_tol, double fit_tol, int max_degree,
                             int samples_per_axis)
    : ns_(ns), half_(-1), region_(std::move(region)) {
    build(rows, M, col_weight, h_vector, core, weights, rank_tol, fit_tol, max_degree, samples_per_axis);
}

void RefreeMixture::build(const std::vector<std::vector<double>>& stencils, std::size_t w,
                          const std::vector<double>& col_weight, const std::vector<double>& h_vector,
                          const std::vector<std::size_t>& core, const SeparableWeights& weights, double rank_tol,
                          double fit_tol, int max_degree, int samples_per_axis) {
    const int ns = ns_;
    const std::size_t nsz = static_cast<std::size_t>(ns);
    const std::size_t T = stencils.size();
    if (col_weight.size() != w || h_vector.size() != w)
        throw std::invalid_argument("cdft::RefreeMixture: one column weight and one h entry per value");
    if (T == 0 || core.size() != T) throw std::invalid_argument("cdft::RefreeMixture: one core index per stencil");
    if (ns < 2 || ns > 3) throw std::invalid_argument("cdft::RefreeMixture: two or three species (one species uses the add-on)");
    if (region_.hi.size() != nsz) throw std::invalid_argument("cdft::RefreeMixture: region needs one bound per species");
    for (double v : region_.hi)
        if (!(v > 0.0)) throw std::invalid_argument("cdft::RefreeMixture: region bounds must be positive");
    report_.core_tables = T;
    // ── 1. common scalar basis ───────────────────────────────────────────────
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < ns; ++i)
        for (int j = i; j < ns; ++j) pairs.emplace_back(i, j);
    const std::size_t P = pairs.size(), rows = T * P;
    Eigen::MatrixXd A(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(w));
    double amax = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
        if (stencils[t].size() != nsz * nsz * w) throw std::invalid_argument("cdft::RefreeMixture: stencil size");
        for (std::size_t p = 0; p < P; ++p)
            for (std::size_t d = 0; d < w; ++d) {
                const double v = stencils[t][(static_cast<std::size_t>(pairs[p].first) * nsz
                                              + static_cast<std::size_t>(pairs[p].second)) * w + d];
                A(static_cast<Eigen::Index>(t * P + p), static_cast<Eigen::Index>(d)) = v * std::sqrt(col_weight[d]);
                amax = std::max(amax, std::fabs(v) * std::sqrt(col_weight[d]));
            }
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto& sv = svd.singularValues();
    std::size_t r = 0;
    while (r < static_cast<std::size_t>(sv.size()) && sv(static_cast<Eigen::Index>(r)) > rank_tol * sv(0)) ++r;
    if (r == 0) throw std::invalid_argument("cdft::RefreeMixture: the core tables are zero");
    const Eigen::MatrixXd C = svd.matrixU().leftCols(static_cast<Eigen::Index>(r))
                            * sv.head(static_cast<Eigen::Index>(r)).asDiagonal();
    const Eigen::MatrixXd Vt = svd.matrixV().leftCols(static_cast<Eigen::Index>(r)).transpose();
    report_.reconstruction = (C * Vt - A).cwiseAbs().maxCoeff() / std::max(amax, 1e-300);
    report_.rank = r;
    V_.assign(r, std::vector<double>(w, 0.0));
    h_.assign(r, 0.0);
    for (std::size_t c = 0; c < r; ++c)
        for (std::size_t d = 0; d < w; ++d) {
            V_[c][d] = Vt(static_cast<Eigen::Index>(c), static_cast<Eigen::Index>(d)) / std::sqrt(col_weight[d]);
            h_[c] += h_vector[d] * V_[c][d];
        }
    // ── 2. G_c(rho) from the weights ─────────────────────────────────────────
    const std::size_t NT = weights.size();
    std::vector<double> lam(NT), dlam(NT * nsz);
    auto G_at = [&](const double* rho, std::vector<double>& G /* r * P */, std::vector<double>* dG0 /* r*P*ns */) {
        weights.eval(rho, lam.data(), dG0 ? dlam.data() : nullptr, nullptr);
        G.assign(r * P, 0.0);
        if (dG0) dG0->assign(r * P * nsz, 0.0);
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t p = 0; p < P; ++p)
                for (std::size_t c = 0; c < r; ++c) {
                    const double cc = C(static_cast<Eigen::Index>(t * P + p), static_cast<Eigen::Index>(c));
                    G[c * P + p] += lam[core[t]] * cc;
                    if (dG0)
                        for (std::size_t k = 0; k < nsz; ++k) (*dG0)[(c * P + p) * nsz + k] += dlam[core[t] * nsz + k] * cc;
                }
    };
    std::vector<double> zero(nsz, 0.0), G0, a0;
    G_at(zero.data(), G0, &a0);
    auto pidx = [&](int i, int j) {   // index of the unordered pair
        if (i > j) std::swap(i, j);
        for (std::size_t p = 0; p < P; ++p) if (pairs[p].first == i && pairs[p].second == j) return p;
        return P;
    };
    // ── samples on the region ────────────────────────────────────────────────
    std::vector<std::vector<double>> S;
    {
        std::vector<int> idx(nsz, 0);
        const int m = std::max(samples_per_axis, 3);
        std::function<void(std::size_t)> rec = [&](std::size_t a) {
            if (a == nsz) {
                std::vector<double> s(nsz);
                double tot = 0.0;
                for (std::size_t b = 0; b < nsz; ++b) {
                    s[b] = region_.hi[b] * idx[b] / (m - 1);
                    tot += s[b];
                }
                if (region_.total <= 0.0 || tot <= region_.total * (1.0 + 1e-12)) S.push_back(s);
                return;
            }
            for (int v = 0; v < m; ++v) { idx[a] = v; rec(a + 1); }
        };
        rec(0);
    }
    report_.samples = S.size();
    std::vector<std::vector<double>> Gs(S.size());
    double gmax = 0.0;
    for (std::size_t q = 0; q < S.size(); ++q) {
        G_at(S[q].data(), Gs[q], nullptr);
        for (std::size_t p = 0; p < P; ++p) {
            double n2 = 0.0;
            for (std::size_t c = 0; c < r; ++c) n2 += Gs[q][c * P + p] * Gs[q][c * P + p];
            gmax = std::max(gmax, std::sqrt(n2));
        }
    }
    // ── 3. per degree: exact part + fitted rest; lowest degree under fit_tol ──
    std::vector<RefreePolyField> best;
    double best_res = 0.0;
    int best_deg = 0;
    for (int D = 3; D <= max_degree; ++D) {
        std::vector<RefreePolyField> Ls(r, RefreePolyField(ns, D, region_.hi));
        std::vector<std::size_t> rest;
        for (std::size_t t = 0; t < Ls[0].n_terms(); ++t)
            if (total_degree(Ls[0].term(t)) >= 3) rest.push_back(t);
        for (std::size_t c = 0; c < r; ++c) {
            auto& L = Ls[c];
            // exact constant-G (linear L) and linear-G (quadratic L) parts, written on the x-monomials
            for (std::size_t t = 0; t < L.n_terms(); ++t) {
                const auto& e = L.term(t);
                const int deg = total_degree(e);
                if (deg == 1) {
                    int i = 0;
                    while (e[static_cast<std::size_t>(i)] == 0) ++i;
                    for (int j = 0; j < ns; ++j)   // L_j += 1/2 G0_ji s_i
                        L.coef(j, t) = 0.5 * G0[c * P + pidx(i, j)] * region_.hi[static_cast<std::size_t>(i)];
                } else if (deg == 2) {
                    int i = -1, k = -1;
                    for (int a = 0; a < ns; ++a)
                        for (int q = 0; q < e[static_cast<std::size_t>(a)]; ++q) (i < 0 ? i : k) = a;
                    for (int j = 0; j < ns; ++j) {
                        auto a_ = [&](int u, int v, int z) { return a0[(c * P + pidx(u, v)) * nsz + static_cast<std::size_t>(z)]; };
                        const double b = 0.5 * (a_(i, j, k) + a_(j, k, i) - a_(i, k, j));   // b_jik
                        const double scale = region_.hi[static_cast<std::size_t>(i)] * region_.hi[static_cast<std::size_t>(k)];
                        L.coef(j, t) = (i == k ? 0.5 * b : b) * scale;
                    }
                }
            }
            // least squares for the rest: dL + dL^T = G - G_exact at every sample and pair
            const std::size_t nu = static_cast<std::size_t>(ns) * rest.size();
            Eigen::MatrixXd M(static_cast<Eigen::Index>(S.size() * P), static_cast<Eigen::Index>(nu));
            Eigen::VectorXd y(static_cast<Eigen::Index>(S.size() * P));
            M.setZero();
            std::vector<double> dLx(nsz * nsz), grad(nsz);
            for (std::size_t q = 0; q < S.size(); ++q) {
                L.eval(S[q].data(), nullptr, dLx.data(), nullptr, nullptr);
                for (std::size_t p = 0; p < P; ++p) {
                    const int i = pairs[p].first, j = pairs[p].second;
                    const double Ge = dLx[static_cast<std::size_t>(i * ns + j)] + dLx[static_cast<std::size_t>(j * ns + i)];
                    const Eigen::Index row = static_cast<Eigen::Index>(q * P + p);
                    y(row) = Gs[q][c * P + p] - Ge;
                    for (std::size_t u = 0; u < rest.size(); ++u) {
                        L.monomial(rest[u], S[q].data(), nullptr, grad.data());
                        // d_i L_j + d_j L_i with L_m = Sum_u coef(m, u) mono_u
                        M(row, static_cast<Eigen::Index>(static_cast<std::size_t>(j) * rest.size() + u)) += grad[static_cast<std::size_t>(i)];
                        M(row, static_cast<Eigen::Index>(static_cast<std::size_t>(i) * rest.size() + u)) += grad[static_cast<std::size_t>(j)];
                    }
                }
            }
            const Eigen::VectorXd sol = M.colPivHouseholderQr().solve(y);
            for (int j = 0; j < ns; ++j)
                for (std::size_t u = 0; u < rest.size(); ++u)
                    L.coef(j, rest[u]) = sol(static_cast<Eigen::Index>(static_cast<std::size_t>(j) * rest.size() + u));
        }
        // kernel-level residual over all channels: max_{s, pair} |G~ - G|_2 / max |G|_2
        double res = 0.0;
        std::vector<double> dLx(nsz * nsz);
        for (std::size_t q = 0; q < S.size(); ++q)
            for (std::size_t p = 0; p < P; ++p) {
                const int i = pairs[p].first, j = pairs[p].second;
                double n2 = 0.0;
                for (std::size_t c = 0; c < r; ++c) {
                    Ls[c].eval(S[q].data(), nullptr, dLx.data(), nullptr, nullptr);
                    const double d = dLx[static_cast<std::size_t>(i * ns + j)] + dLx[static_cast<std::size_t>(j * ns + i)]
                                   - Gs[q][c * P + p];
                    n2 += d * d;
                }
                res = std::max(res, std::sqrt(n2) / std::max(gmax, 1e-300));
            }
        best = std::move(Ls);
        best_res = res;
        best_deg = D;
        if (res <= fit_tol) break;
    }
    if (best_res > fit_tol)
        throw std::invalid_argument("cdft::RefreeMixture: no degree up to " + std::to_string(max_degree)
                                    + " reaches the kernel-level projection tolerance " + std::to_string(fit_tol)
                                    + " on the region (best " + std::to_string(best_res) + "); refused");
    L_ = std::move(best);
    report_.projection = best_res;
    report_.degree.assign(r, best_deg);
}

}  // namespace cdft
