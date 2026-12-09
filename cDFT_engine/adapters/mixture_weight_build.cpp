#include "mixture_weight_build.hpp"

#include "c1_finite_rank.hpp"
#include "FMSA_YK_dp.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// ── multi-index algebra ──────────────────────────────────────────────────────
using MI = std::vector<int>;

/// Every multi-index of TOTAL degree n over ns species, ASCENDING lexicographically -- the order the
/// exported file's `term` blocks are in (`sorted(..., key=(sum, tuple))`), so a built weight and a
/// loaded one index their terms alike.
std::vector<MI> mis(int ns, int n) {
    std::vector<MI> out;
    MI cur(static_cast<std::size_t>(ns), 0);
    std::function<void(int, int)> rec = [&](int pos, int left) {
        if (pos == ns - 1) {
            cur[static_cast<std::size_t>(pos)] = left;
            out.push_back(cur);
            return;
        }
        for (int v = 0; v <= left; ++v) {
            cur[static_cast<std::size_t>(pos)] = v;
            rec(pos + 1, left - v);
        }
    };
    rec(0, n);
    return out;
}

MI madd(const MI& a, const MI& b) {
    MI c(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) c[i] = a[i] + b[i];
    return c;
}

int mideg(const MI& a) {
    int s = 0;
    for (int e : a) s += e;
    return s;
}

/// A density series whose coefficients are ns x ns blocks, one per k -- or ONE block shared by every k
/// (`nk_ == 1`), which is how the k-independent Psi and A enter.  Storage is row-major (k, a, j).
struct MatSeries {
    int ns = 0, nk = 0;
    std::map<MI, std::vector<double>> t;

    void init(int ns_, int nk_) { ns = ns_; nk = nk_; }
    std::vector<double>& at(const MI& a) {
        auto it = t.find(a);
        if (it != t.end()) return it->second;
        return t.emplace(a, std::vector<double>(static_cast<std::size_t>(nk) * ns * ns, 0.0)).first->second;
    }
    const double* block(const MI& a, int k) const {
        auto it = t.find(a);
        if (it == t.end()) return nullptr;
        const int kk = (it->second.size() == static_cast<std::size_t>(ns) * ns) ? 0 : k;
        return it->second.data() + static_cast<std::size_t>(kk) * ns * ns;
    }
};

/// The same, with ns-vectors (P).
struct VecSeries {
    int ns = 0, nk = 0;
    std::map<MI, std::vector<double>> t;

    void init(int ns_, int nk_) { ns = ns_; nk = nk_; }
    std::vector<double>& at(const MI& a) {
        auto it = t.find(a);
        if (it != t.end()) return it->second;
        return t.emplace(a, std::vector<double>(static_cast<std::size_t>(nk) * ns, 0.0)).first->second;
    }
    const double* block(const MI& a, int k) const {
        auto it = t.find(a);
        if (it == t.end()) return nullptr;
        const int kk = (it->second.size() == static_cast<std::size_t>(ns)) ? 0 : k;
        return it->second.data() + static_cast<std::size_t>(kk) * ns;
    }
};

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;

Mat mat_of(const MatSeries& S, const MI& a, int k) {
    const double* p = S.block(a, k);
    Mat m = Mat::Zero(S.ns, S.ns);
    if (!p) return m;
    for (int i = 0; i < S.ns; ++i)
        for (int j = 0; j < S.ns; ++j) m(i, j) = p[static_cast<std::size_t>(i) * S.ns + j];
    return m;
}

Vec vec_of(const VecSeries& S, const MI& a, int k) {
    const double* p = S.block(a, k);
    Vec v = Vec::Zero(S.ns);
    if (!p) return v;
    for (int i = 0; i < S.ns; ++i) v(i) = p[static_cast<std::size_t>(i)];
    return v;
}

// ── the target: K[alpha](k) from the keys' analytic jets at rho = 0 ──────────
//
// K(k; rho) = -c_tail = -( Sum_p g_p(rho) Khat_p(k) + exterior(k) ), and the Taylor coefficients of
// g_p at rho = 0 are its jets: c_(0,0) = g, c_(e_i) = d_i g, c_(2 e_i) = d_i^2 g / 2,
// c_(e_i + e_j) = (d_i d_j g + d_j d_i g) / 2 for i != j.
void target_series(const fmsa_frk::FiniteRankC1& frk, const std::vector<double>& ks, int degree,
                   MatSeries& H) {
    const int ns = frk.n_species(), nk = static_cast<int>(ks.size());
    const std::size_t P = frk.size();
    H.init(ns, nk);

    const std::vector<double> zero(static_cast<std::size_t>(ns), 0.0);
    std::vector<double> g(P), dg(P * static_cast<std::size_t>(ns)),
                        d2g(P * static_cast<std::size_t>(ns) * ns);
    frk.g_jet(zero.data(), g.data(), dg.data(), d2g.data());

    // coefficient of each multi-index, per key
    std::map<MI, std::vector<double>> coef;
    coef[MI(static_cast<std::size_t>(ns), 0)] = g;
    for (int i = 0; i < ns; ++i) {
        MI e(static_cast<std::size_t>(ns), 0);
        e[static_cast<std::size_t>(i)] = 1;
        std::vector<double> c(P);
        for (std::size_t p = 0; p < P; ++p) c[p] = dg[p * ns + i];
        coef[e] = c;
    }
    if (degree >= 2)
        for (int i = 0; i < ns; ++i)
            for (int j = i; j < ns; ++j) {
                MI a(static_cast<std::size_t>(ns), 0);
                a[static_cast<std::size_t>(i)] += 1;
                a[static_cast<std::size_t>(j)] += 1;
                // The Taylor coefficient of rho^alpha is (1/alpha!) d^alpha g, and alpha! is 2 for
                // alpha = 2 e_i but 1 for e_i + e_j -- so the diagonal entries carry a half that the
                // mixed ones do not.  (Getting this wrong leaves degrees 0 and 1 exact and degree 2
                // wrong by O(1), which is exactly how it showed up.)
                std::vector<double> c(P);
                for (std::size_t p = 0; p < P; ++p) {
                    const double* d2 = &d2g[p * static_cast<std::size_t>(ns) * ns];
                    const double sym = 0.5 * (d2[static_cast<std::size_t>(i) * ns + j]
                                            + d2[static_cast<std::size_t>(j) * ns + i]);
                    c[p] = (i == j) ? 0.5 * sym : sym;
                }
                coef[a] = c;
            }

    for (const auto& kv : coef) {
        if (mideg(kv.first) > degree) continue;
        std::vector<double>& blk = H.at(kv.first);
        const bool zeroth = mideg(kv.first) == 0;
        for (int q = 0; q < nk; ++q) {
            const double k = ks[static_cast<std::size_t>(q)];
            for (int a = 0; a < ns; ++a)
                for (int j = 0; j < ns; ++j) {
                    double acc = 0.0;
                    for (std::size_t p = 0; p < P; ++p) {
                        const double c = kv.second[p];
                        if (c == 0.0) continue;
                        acc += c * ((k == 0.0) ? frk.core_moment(p, a, j) : frk.core_hat(p, a, j, k));
                    }
                    if (zeroth)
                        acc += (k == 0.0) ? frk.exterior_moment(a, j, INFINITY)
                                          : frk.exterior_hat(a, j, k, INFINITY);
                    blk[(static_cast<std::size_t>(q) * ns + a) * ns + j] = -acc;
                }
        }
    }
}

// ── the ray free energy, and Psi / A / P from it ─────────────────────────────
//
//   f = Sum_alpha rho^alpha (rho.K0^alpha.rho) / ((n+1)(n+2)),  n = |alpha|
//   psi_l = Sum_gamma f_gamma gamma_l/|gamma| rho^(gamma - e_l)
//   Psi = grad psi,  A_ab = Sum_l rho_l d_a d_b psi_l,  P_a = Sum_l rho_l d_a psi_l
//
// f CHOSEN by the ray rather than solved for: FMSA mixtures have no f with grad grad f = K0, and that
// gap IS the floor (ERROR_SPLIT.md).
void ray_psi_series(const MatSeries& H, int ns, int degree, MatSeries& Psi, MatSeries& A, VecSeries& P) {
    // f[gamma], a scalar per multi-index, from the k = 0 slice of the target
    std::map<MI, double> f;
    for (const auto& kv : H.t) {
        const int n = mideg(kv.first);
        const double c = 1.0 / ((n + 1.0) * (n + 2.0));
        const double* K0 = kv.second.data();          // k = 0 is the first block
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                MI gm = kv.first;
                gm[static_cast<std::size_t>(i)] += 1;
                gm[static_cast<std::size_t>(j)] += 1;
                f[gm] += c * K0[static_cast<std::size_t>(i) * ns + j];
            }
    }
    // psi[l][alpha]
    std::vector<std::map<MI, double>> psi(static_cast<std::size_t>(ns));
    for (const auto& kv : f) {
        const int m = mideg(kv.first);
        if (m == 0) continue;
        for (int l = 0; l < ns; ++l)
            if (kv.first[static_cast<std::size_t>(l)] > 0) {
                MI c = kv.first;
                c[static_cast<std::size_t>(l)] -= 1;
                psi[static_cast<std::size_t>(l)][c] +=
                    kv.second * kv.first[static_cast<std::size_t>(l)] / m;
            }
    }
    // one derivative of a scalar series
    const auto deriv = [](const std::map<MI, double>& S, int b) {
        std::map<MI, double> out;
        for (const auto& kv : S)
            if (kv.first[static_cast<std::size_t>(b)] > 0) {
                MI c = kv.first;
                c[static_cast<std::size_t>(b)] -= 1;
                out[c] += kv.second * kv.first[static_cast<std::size_t>(b)];
            }
        return out;
    };

    Psi.init(ns, 1);
    A.init(ns, 1);
    P.init(ns, 1);
    for (int i = 0; i < ns; ++i)
        for (int a = 0; a < ns; ++a)
            for (const auto& kv : deriv(psi[static_cast<std::size_t>(i)], a)) {
                if (mideg(kv.first) > degree) continue;
                Psi.at(kv.first)[static_cast<std::size_t>(i) * ns + a] += kv.second;
            }
    for (int l = 0; l < ns; ++l) {
        MI e(static_cast<std::size_t>(ns), 0);
        e[static_cast<std::size_t>(l)] = 1;
        for (int a = 0; a < ns; ++a) {
            const auto da = deriv(psi[static_cast<std::size_t>(l)], a);
            for (const auto& kv : da) {
                const MI c = madd(kv.first, e);
                if (mideg(c) <= degree) P.at(c)[static_cast<std::size_t>(a)] += kv.second;
            }
            for (int b = 0; b < ns; ++b)
                for (const auto& kv : deriv(da, b)) {
                    const MI c = madd(kv.first, e);
                    if (mideg(c) <= degree) A.at(c)[static_cast<std::size_t>(a) * ns + b] += kv.second;
                }
        }
    }
}

/// psi_l += G_lb rho_b with G antisymmetric: Psi += G at degree 0, P += G_l at degree e_l.  f_ex, and
/// so the bulk and the floor, are untouched.
void apply_gauge(MatSeries& Psi, VecSeries& P, double g) {
    if (g == 0.0) return;
    const int ns = Psi.ns;
    if (ns != 2) throw std::invalid_argument("cdft::build_mixture_weight: the psi gauge is written for "
                                             "a BINARY (a ternary's gauge is a 3-entry antisymmetric "
                                             "matrix and has not been tried)");
    MI z(static_cast<std::size_t>(ns), 0);
    Psi.at(z)[0 * ns + 1] += g;
    Psi.at(z)[1 * ns + 0] -= g;
    for (int l = 0; l < ns; ++l) {
        MI e(static_cast<std::size_t>(ns), 0);
        e[static_cast<std::size_t>(l)] = 1;
        std::vector<double>& p = P.at(e);
        p[static_cast<std::size_t>(1 - l)] += (l == 0) ? g : -g;
    }
}

// ── the degree-n residual, at ONE k ──────────────────────────────────────────
//
//   R = Psi W + (Psi W)^T + W^T A W + T + T^T,  T = W^T M,  M_bj = Sum_a P_a d_b W_aj
//
// evaluated as a series and read at degree n.  `W` holds every degree already solved plus the trial
// degree-n block, so this is the map whose degree-n part the solve inverts.
Mat degree_rhs(const std::map<MI, Mat>& W, const MatSeries& Psi, const MatSeries& A, const VecSeries& P,
               const MI& target, int k, int ns) {
    Mat R = Mat::Zero(ns, ns);
    const int n = mideg(target);

    // Psi W + (Psi W)^T
    for (const auto& pw : Psi.t) {
        if (mideg(pw.first) > n) continue;
        for (const auto& w : W) {
            if (mideg(madd(pw.first, w.first)) != n) continue;
            if (madd(pw.first, w.first) != target) continue;
            const Mat m = mat_of(Psi, pw.first, k) * w.second;
            R += m + m.transpose();
        }
    }
    // W^T A W
    for (const auto& a : A.t) {
        if (mideg(a.first) > n) continue;
        for (const auto& w1 : W)
            for (const auto& w2 : W) {
                MI c = madd(madd(w1.first, a.first), w2.first);
                if (c != target) continue;
                R += w1.second.transpose() * mat_of(A, a.first, k) * w2.second;
            }
    }
    // T = W^T M with M_bj = Sum_a P_a d_b W_aj, then T + T^T
    std::map<MI, Mat> M;
    for (const auto& p : P.t) {
        if (mideg(p.first) > n) continue;
        const Vec pv = vec_of(P, p.first, k);
        for (const auto& w : W)
            for (int b = 0; b < ns; ++b) {
                if (w.first[static_cast<std::size_t>(b)] == 0) continue;
                MI dw = w.first;
                dw[static_cast<std::size_t>(b)] -= 1;
                const double fac = w.first[static_cast<std::size_t>(b)];
                MI c = madd(p.first, dw);
                if (mideg(c) > n) continue;
                auto it = M.find(c);
                if (it == M.end()) it = M.emplace(c, Mat::Zero(ns, ns)).first;
                for (int j = 0; j < ns; ++j) {
                    double acc = 0.0;
                    for (int a2 = 0; a2 < ns; ++a2) acc += pv(a2) * fac * w.second(a2, j);
                    it->second(b, j) += acc;
                }
            }
    }
    for (const auto& m : M)
        for (const auto& w : W) {
            if (madd(w.first, m.first) != target) continue;
            const Mat tt = w.second.transpose() * m.second;
            R += tt + tt.transpose();
        }
    return R;
}

}  // namespace

void build_mixture_weight(const FMSA_YK_dp& model, const MixtureWeightBuildSpec& spec,
                          MixtureWeightFile& out, MixtureWeightBuildReport* report) {
    const fmsa_frk::FiniteRankC1 frk(model);
    const int ns = frk.n_species();
    if (ns != 2)
        throw std::invalid_argument("cdft::build_mixture_weight: written for a BINARY; the gauge and "
                                    "the exported format are not defined for other species counts");
    if (spec.degree < 0 || spec.degree > 2)
        throw std::invalid_argument("cdft::build_mixture_weight: degree must be 0, 1 or 2 -- order 3 "
                                    "is asymptotic and its kernels reach 16 sigma (ORDER_AND_FORM.md)");
    const int nk = spec.nk;
    std::vector<double> ks(static_cast<std::size_t>(nk));
    for (int q = 0; q < nk; ++q) ks[static_cast<std::size_t>(q)] = spec.kmax * q / (nk - 1);

    MatSeries H;
    target_series(frk, ks, spec.degree, H);

    MatSeries Psi, A;
    VecSeries P;
    ray_psi_series(H, ns, spec.degree, Psi, A, P);

    // the gauge's scale: lambda_max of the degree-0 Psi (= K0^(0) / 2)
    const Mat B = mat_of(Psi, MI(static_cast<std::size_t>(ns), 0), 0);
    Eigen::EigenSolver<Mat> es(B);
    double lam = 0.0;
    for (int i = 0; i < B.rows(); ++i) lam = std::max(lam, std::abs(es.eigenvalues()(i)));

    double gauge_c = spec.gauge_c;
    if (spec.sweep_gauge)
        throw std::invalid_argument("cdft::build_mixture_weight: sweep_gauge is not implemented here -- "
                                    "the sweep prices a metric against states, which belongs to the "
                                    "research driver; pass the c it picked");
    apply_gauge(Psi, P, gauge_c * lam);

    // ── solve degree by degree ───────────────────────────────────────────────
    //
    // The matrix system is UNDERDETERMINED (only the symmetric part of BW is constrained), so the
    // solution is a family and which member is taken is part of the construction: the research route
    // takes the one NEAREST, per k in Frobenius norm, to the diagonal least-squares weight.  Taking
    // the minimum-norm member instead is a different weight -- same residual, different tables.
    // So the degree loop runs twice: the diagonal weight first, then the matrix one anchored on it.
    std::vector<double> res_deg, smin_deg, xmax_deg;
    const auto solve_all = [&](bool diagonal, const std::vector<std::map<MI, Mat>>* ref,
                               std::vector<std::map<MI, Mat>>& Wk, bool record) {
    res_deg.clear();
    smin_deg.clear();
    xmax_deg.clear();
    Wk.assign(static_cast<std::size_t>(nk), {});
    for (int n = 0; n <= spec.degree; ++n) {
        const std::vector<MI> idxs = mis(ns, n);
        // unknowns: (alpha, a, j) -- the diagonal route keeps a == j only
        std::vector<std::array<int, 3>> unk;
        for (std::size_t t = 0; t < idxs.size(); ++t)
            for (int a = 0; a < ns; ++a)
                for (int j = 0; j < ns; ++j)
                    if (!diagonal || a == j) unk.push_back({static_cast<int>(t), a, j});
        // equations: the upper triangle of each multi-index's symmetric block
        std::vector<std::array<int, 3>> eqs;
        for (std::size_t t = 0; t < idxs.size(); ++t)
            for (int a = 0; a < ns; ++a)
                for (int j = a; j < ns; ++j) eqs.push_back({static_cast<int>(t), a, j});

        double res_max = 0.0, smin_min = 1e300, xmax_max = 0.0;
        for (int q = 0; q < nk; ++q) {
            std::map<MI, Mat>& W = Wk[static_cast<std::size_t>(q)];
            for (const MI& a : idxs) W[a] = Mat::Zero(ns, ns);

            // b = the residual with the degree-n block zero
            Vec b(static_cast<Eigen::Index>(eqs.size()));
            std::vector<Mat> r0(idxs.size());
            for (std::size_t t = 0; t < idxs.size(); ++t)
                r0[t] = degree_rhs(W, Psi, A, P, idxs[t], q, ns);
            for (std::size_t e = 0; e < eqs.size(); ++e) {
                const auto& ee = eqs[e];
                const double Hv = mat_of(H, idxs[static_cast<std::size_t>(ee[0])], q)(ee[1], ee[2]);
                b(static_cast<Eigen::Index>(e)) = Hv - r0[static_cast<std::size_t>(ee[0])](ee[1], ee[2]);
            }
            // the operator, probed one unit entry at a time (the map is linear in the degree-n block)
            Mat Op(static_cast<Eigen::Index>(eqs.size()), static_cast<Eigen::Index>(unk.size()));
            std::vector<Mat> r1(idxs.size());
            for (std::size_t u = 0; u < unk.size(); ++u) {
                const auto& uu = unk[u];
                W[idxs[static_cast<std::size_t>(uu[0])]](uu[1], uu[2]) = 1.0;
                for (std::size_t t = 0; t < idxs.size(); ++t)     // once per multi-index, not per equation
                    r1[t] = degree_rhs(W, Psi, A, P, idxs[t], q, ns);
                for (std::size_t e = 0; e < eqs.size(); ++e) {
                    const auto& ee = eqs[e];
                    Op(static_cast<Eigen::Index>(e), static_cast<Eigen::Index>(u)) =
                        r1[static_cast<std::size_t>(ee[0])](ee[1], ee[2])
                      - r0[static_cast<std::size_t>(ee[0])](ee[1], ee[2]);
                }
                W[idxs[static_cast<std::size_t>(uu[0])]](uu[1], uu[2]) = 0.0;
            }
            Eigen::JacobiSVD<Mat> svd(Op, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Vec x;
            if (ref) {
                // the exact solution nearest to the reference: x = xr + Op^+ (b - Op xr)
                Vec xr = Vec::Zero(static_cast<Eigen::Index>(unk.size()));
                const std::map<MI, Mat>& R = (*ref)[static_cast<std::size_t>(q)];
                for (std::size_t u = 0; u < unk.size(); ++u) {
                    const auto& uu = unk[u];
                    auto it = R.find(idxs[static_cast<std::size_t>(uu[0])]);
                    if (it != R.end()) xr(static_cast<Eigen::Index>(u)) = it->second(uu[1], uu[2]);
                }
                x = xr + svd.solve(b - Op * xr);
            } else {
                x = svd.solve(b);
            }
            const double rn = (Op * x - b).norm();
            double hn = 0.0;
            for (std::size_t e = 0; e < eqs.size(); ++e) {
                const auto& ee = eqs[e];
                const double Hv = mat_of(H, idxs[static_cast<std::size_t>(ee[0])], q)(ee[1], ee[2]);
                hn += Hv * Hv;
            }
            hn = std::sqrt(hn);
            if (q > 0 && hn > 0.0) {
                res_max = std::max(res_max, rn / hn);
                smin_min = std::min(smin_min, svd.singularValues()(svd.singularValues().size() - 1));
            }
            for (std::size_t u = 0; u < unk.size(); ++u) {
                const auto& uu = unk[u];
                W[idxs[static_cast<std::size_t>(uu[0])]](uu[1], uu[2]) = x(static_cast<Eigen::Index>(u));
                xmax_max = std::max(xmax_max, std::abs(x(static_cast<Eigen::Index>(u))));
            }
        }
        if (record) {
            res_deg.push_back(res_max);
            smin_deg.push_back(smin_min == 1e300 ? 0.0 : smin_min);
            xmax_deg.push_back(xmax_max);
        }
    }
    };

    std::vector<std::map<MI, Mat>> Wdiag;
    solve_all(true, nullptr, Wdiag, spec.diagonal);
    std::vector<std::map<MI, Mat>> Wk;
    if (spec.diagonal) Wk.swap(Wdiag);
    else solve_all(false, &Wdiag, Wk, true);

    // ── the pin: k = 0 is NORMALISATION, not a fit ───────────────────────────
    //
    // The k = 0 row of the hierarchy has no solution -- that is the N0 floor -- and a free solve spends
    // W^alpha(0) on it, which breaks rhobar = rho in the bulk by up to 11 % at a diameter ratio of 1.3
    // (ORDER_AND_FORM.md).  The engine enforces the moments anyway, so pin first and let the residual
    // show where it belongs.
    if (spec.pin_k0)
        for (auto& w : Wk[0]) {
            w.second.setZero();
            if (mideg(w.first) == 0) w.second.setIdentity();
        }

    // ── k -> r, on the table's own radii ─────────────────────────────────────
    //
    //   w(r) = 1/(2 pi^2 r) Int_0^kmax k What(k) hann(k) sin(k r) dk        (trapezoid on the k grid)
    const int nr = static_cast<int>(std::floor(spec.rcut / spec.dr + 0.5));
    std::vector<double> win(static_cast<std::size_t>(nk));
    for (int q = 0; q < nk; ++q)
        win[static_cast<std::size_t>(q)] = 0.5 * (1.0 + std::cos(kPi * ks[static_cast<std::size_t>(q)] / spec.kmax));

    out = MixtureWeightFile{};
    out.ns = ns;
    out.rcut = spec.rcut;
    out.dr = spec.dr;
    out.nr = nr;
    out.tstar = model.tstar;
    out.sigma.assign(static_cast<std::size_t>(ns), 0.0);
    for (int i = 0; i < ns; ++i) out.sigma[static_cast<std::size_t>(i)] = model.sigma[static_cast<std::size_t>(i)];
    out.gauge.assign(static_cast<std::size_t>(ns) * ns, 0.0);
    out.gauge[0 * ns + 1] = gauge_c * lam;
    out.gauge[1 * ns + 0] = -gauge_c * lam;
    // the `model` line, so a weight built here says which tail it belongs to exactly as a loaded one
    out.siglj.assign(model.sig_pure.begin(), model.sig_pure.end());
    out.eps.assign(model.eps_pure.begin(), model.eps_pure.end());
    out.dfix = model.d_pure_input.empty() ? 0 : 1;

    for (int n = 0; n <= spec.degree; ++n)
        for (const MI& al : mis(ns, n)) {
            out.alpha.push_back(al);
            std::vector<double> tab(static_cast<std::size_t>(nr) * ns * ns, 0.0);
            for (int a = 0; a < ns; ++a)
                for (int j = 0; j < ns; ++j) {
                    // the k column of this pair
                    std::vector<double> col(static_cast<std::size_t>(nk));
                    double peak = 0.0;
                    for (int q = 0; q < nk; ++q) {
                        col[static_cast<std::size_t>(q)] = Wk[static_cast<std::size_t>(q)].at(al)(a, j);
                        peak = std::max(peak, std::abs(col[static_cast<std::size_t>(q)]));
                    }
                    if (peak < 1e-14) continue;
                    for (int i = 0; i < nr; ++i) {
                        const double r = (i + 1) * spec.dr;
                        double acc = 0.0;
                        for (int q = 0; q + 1 < nk; ++q) {
                            const double k0 = ks[static_cast<std::size_t>(q)], k1 = ks[static_cast<std::size_t>(q + 1)];
                            const double f0 = k0 * col[static_cast<std::size_t>(q)] * win[static_cast<std::size_t>(q)]
                                            * std::sin(k0 * r);
                            const double f1 = k1 * col[static_cast<std::size_t>(q + 1)] * win[static_cast<std::size_t>(q + 1)]
                                            * std::sin(k1 * r);
                            acc += 0.5 * (f0 + f1) * (k1 - k0);
                        }
                        tab[(static_cast<std::size_t>(i) * ns + a) * ns + j] = acc / (2.0 * kPi * kPi * r);
                    }
                }
            out.w.push_back(std::move(tab));
        }
    out.exp_terms.resize(out.alpha.size());

    if (report) {
        report->residual = res_deg;
        report->smin = smin_deg;
        report->xmax = xmax_deg;
        report->lambda_b = lam;
        report->gauge_c = gauge_c;
    }
}

}  // namespace cdft
