#include "cdft/hessian_projection.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Gauss-Legendre on (0, 1).
void gauss01(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(static_cast<std::size_t>(n));
    w.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = 0.0;
            for (int k = 0; k < n; ++k) {
                const double p2 = p1;
                p1 = p0;
                p0 = ((2.0 * k + 1.0) * z * p1 - k * p2) / (k + 1.0);
            }
            pp = n * (z * p0 - p1) / (z * z - 1.0);
            const double z1 = z;
            z = z1 - p0 / pp;
            if (std::fabs(z - z1) < 1e-16) break;
        }
        x[static_cast<std::size_t>(i)] = 0.5 * (1.0 - z);
        w[static_cast<std::size_t>(i)] = 1.0 / ((1.0 - z * z) * pp * pp);
    }
}

/// P_n, P_n', P_n'' (and P_n''' if d3p; the fourth derivative if d4p, which needs d3p) at X for n = 0..P (the
/// derivative recurrences are exact, no division by 1 - X^2).
void legendre(int P, double X, double* p, double* dp, double* d2p, double* d3p = nullptr, double* d4p = nullptr) {
    for (int n = 0; n <= P; ++n) {
        p[n] = dp[n] = d2p[n] = 0.0;
        if (d3p) d3p[n] = 0.0;
        if (d4p) d4p[n] = 0.0;
    }
    p[0] = 1.0;
    if (P >= 1) {
        p[1] = X;
        dp[1] = 1.0;
    }
    for (int n = 1; n < P; ++n) {
        p[n + 1] = ((2.0 * n + 1.0) * X * p[n] - n * p[n - 1]) / (n + 1.0);
        dp[n + 1] = dp[n - 1] + (2.0 * n + 1.0) * p[n];
        d2p[n + 1] = d2p[n - 1] + (2.0 * n + 1.0) * dp[n];
        if (d3p) d3p[n + 1] = d3p[n - 1] + (2.0 * n + 1.0) * d2p[n];
        if (d4p) d4p[n + 1] = d4p[n - 1] + (2.0 * n + 1.0) * d3p[n];
    }
}

/// The third derivatives d_a d_b d_c of one basis function (ns^3): each axis contributes its Legendre
/// derivative of the order it appears, times the chain factor to that power.
void basis_third(int ns, const int* alpha, const double* const* L, const double* const* dL, const double* const* d2L,
                 const double* const* d3L, const double* scale, double* T) {
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b)
            for (int c = 0; c < ns; ++c) {
                int k[4] = {0, 0, 0, 0};
                ++k[a];
                ++k[b];
                ++k[c];
                double v = 1.0;
                for (int x = 0; x < ns; ++x) {
                    const int n = alpha[x];
                    const double sc = scale[x];
                    switch (k[x]) {
                        case 0: v *= L[x][n]; break;
                        case 1: v *= sc * dL[x][n]; break;
                        case 2: v *= sc * sc * d2L[x][n]; break;
                        default: v *= sc * sc * sc * d3L[x][n]; break;
                    }
                }
                T[(a * ns + b) * ns + c] = v;
            }
}

/// The fourth derivatives contracted along d, Q_abc = Sum_e (d_a d_b d_c d_e phi) d_e (ns^3), of one basis
/// function: basis_third's per-axis rule with one more order.
void basis_fourth_along(int ns, const int* alpha, const double* const* L, const double* const* dL,
                        const double* const* d2L, const double* const* d3L, const double* const* d4L,
                        const double* scale, const double* d, double* Q) {
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b)
            for (int c = 0; c < ns; ++c) {
                double sum = 0.0;
                for (int e = 0; e < ns; ++e) {
                    int k[4] = {0, 0, 0, 0};
                    ++k[a];
                    ++k[b];
                    ++k[c];
                    ++k[e];
                    double v = 1.0;
                    for (int x = 0; x < ns; ++x) {
                        const int n = alpha[x];
                        const double sc = scale[x];
                        switch (k[x]) {
                            case 0: v *= L[x][n]; break;
                            case 1: v *= sc * dL[x][n]; break;
                            case 2: v *= sc * sc * d2L[x][n]; break;
                            case 3: v *= sc * sc * sc * d3L[x][n]; break;
                            default: v *= sc * sc * sc * sc * d4L[x][n]; break;
                        }
                    }
                    sum += v * d[e];
                }
                Q[(a * ns + b) * ns + c] = sum;
            }
}

void enumerate(int ns, int P, int a, int left, std::vector<int>& cur, std::vector<int>& out) {
    if (a == ns - 1) {
        cur[static_cast<std::size_t>(a)] = left;
        out.insert(out.end(), cur.begin(), cur.end());
        return;
    }
    for (int k = left; k >= 0; --k) {
        cur[static_cast<std::size_t>(a)] = k;
        enumerate(ns, P, a + 1, left - k, cur, out);
    }
}

/// One basis function's value, gradient and Hessian from the per-axis Legendre tables
/// (L[a], dL[a], d2L[a] each P+1 long), with the chain factors `scale`.
void basis_function(int ns, const int* alpha, const double* const* L, const double* const* dL,
                    const double* const* d2L, const double* scale, double& v, double* g, double* H) {
    double pv[4], pd[4], pdd[4];
    for (int a = 0; a < ns; ++a) {
        pv[a] = L[a][alpha[a]];
        pd[a] = scale[a] * dL[a][alpha[a]];
        pdd[a] = scale[a] * scale[a] * d2L[a][alpha[a]];
    }
    v = 1.0;
    for (int a = 0; a < ns; ++a) v *= pv[a];
    for (int b = 0; b < ns; ++b) {
        double gb = pd[b], hbb = pdd[b];
        for (int a = 0; a < ns; ++a)
            if (a != b) { gb *= pv[a]; hbb *= pv[a]; }
        g[b] = gb;
        H[b * ns + b] = hbb;
        for (int c = b + 1; c < ns; ++c) {
            double hbc = pd[b] * pd[c];
            for (int a = 0; a < ns; ++a)
                if (a != b && a != c) hbc *= pv[a];
            H[b * ns + c] = H[c * ns + b] = hbc;
        }
    }
}

}  // namespace

HessianProjection::HessianProjection(std::vector<double> diameters, const Options& options, const Target& K0,
                                     const S0Constraint* s0) {
    ns_ = static_cast<int>(diameters.size());
    if (ns_ < 2 || ns_ > 4)
        throw std::invalid_argument("cdft::HessianProjection: built for mixtures of 2 to 4 species (a pure fluid's "
                                    "K0 is always a Hessian -- there is nothing to project)");
    if (!(options.eta_max > 0.0 && options.eta_max < 1.0))
        throw std::invalid_argument("cdft::HessianProjection: eta_max must lie in (0, 1)");
    for (double d : diameters)
        if (!(d > 0.0)) throw std::invalid_argument("cdft::HessianProjection: diameters must be positive");
    P_ = options.degree > 0 ? options.degree : (ns_ == 2 ? 18 : ns_ == 3 ? 12 : 8);
    if (P_ < 2) throw std::invalid_argument("cdft::HessianProjection: degree must be >= 2");
    if (s0 && ns_ != 2)
        throw std::invalid_argument("cdft::HessianProjection: the S(0) constraint is for BINARIES -- with more species "
                                    "the composition block of S(0) is ns(ns-1)/2 conditions on one scalar f");
    if (s0 && (!s0->background || s0->weight < 0.0 || s0->max_iterations < 1))
        throw std::invalid_argument("cdft::HessianProjection: the S(0) constraint needs a background Hessian, a "
                                    "non-negative weight (0 = by the residual form) and at least one iteration");
    const int n_eta = options.eta_nodes > 0 ? options.eta_nodes : (ns_ == 2 ? 32 : ns_ == 3 ? 20 : 12);
    const int n_x = options.x_nodes > 0 ? options.x_nodes : (ns_ == 2 ? 32 : ns_ == 3 ? 12 : 8);
    eta_max_ = options.eta_max;
    const std::size_t nsz = static_cast<std::size_t>(ns_);
    d3_.resize(nsz);
    scale_.resize(nsz);
    for (std::size_t a = 0; a < nsz; ++a) {
        d3_[a] = kPi / 6.0 * diameters[a] * diameters[a] * diameters[a];
        scale_[a] = 2.0 * d3_[a] / eta_max_;
    }
    {
        std::vector<int> cur(nsz);
        for (int deg = 2; deg <= P_; ++deg) enumerate(ns_, P_, 0, deg, cur, alpha_);
    }
    const std::size_t NB = basis_size(), NC = NB + 1;
    const int npair = ns_ * (ns_ + 1) / 2;

    // ── the fit points: eta nodes x a collapsed Gauss rule on the composition simplex ──
    std::vector<double> te, we, tx, wx;
    gauss01(n_eta, te, we);
    gauss01(n_x, tx, wx);
    const int n_comp_axes = ns_ - 1;
    std::size_t n_comp = 1;
    for (int i = 0; i < n_comp_axes; ++i) n_comp *= static_cast<std::size_t>(n_x);
    std::vector<double> pts_rho, pts_w, pts_K, pts_B;   // cached target (and background)
    pts_rho.reserve(static_cast<std::size_t>(n_eta) * n_comp * nsz);
    std::vector<double> x(nsz), K(nsz * nsz);
    for (int ie = 0; ie < n_eta; ++ie) {
        const double eta = te[static_cast<std::size_t>(ie)] * eta_max_;
        for (std::size_t ic = 0; ic < n_comp; ++ic) {
            // collapsed coordinates: x_1 = t_1, x_2 = (1-t_1) t_2, ..., x_ns = Prod (1-t_i)
            double rest = 1.0, w = we[static_cast<std::size_t>(ie)];
            std::size_t code = ic;
            for (int i = 0; i < n_comp_axes; ++i) {
                const std::size_t k = code % static_cast<std::size_t>(n_x);
                code /= static_cast<std::size_t>(n_x);
                const double t = tx[k];
                x[static_cast<std::size_t>(i)] = rest * t;
                // Jacobian of the collapse: Prod_i (1 - t_i)^(ns - 2 - i)
                w *= wx[k] * std::pow(1.0 - t, static_cast<double>(n_comp_axes - 1 - i));
                rest *= 1.0 - t;
            }
            x[static_cast<std::size_t>(n_comp_axes)] = rest;
            double vol = 0.0;
            for (std::size_t a = 0; a < nsz; ++a) vol += x[a] * d3_[a];
            const double rt = eta / vol;
            for (std::size_t a = 0; a < nsz; ++a) pts_rho.push_back(x[a] * rt);
            pts_w.push_back(w);
            K0(&pts_rho[pts_rho.size() - nsz], K.data());
            pts_K.insert(pts_K.end(), K.begin(), K.end());
            if (s0) {
                s0->background(&pts_rho[pts_rho.size() - nsz], K.data());
                pts_B.insert(pts_B.end(), K.begin(), K.end());
            }
        }
    }
    fit_points_ = pts_w.size();

    // ── rows: the pair (a <= b) entries of D^1/2 (grad grad f - K0) D^1/2, times sqrt(weight) ──
    std::vector<double> L(nsz * static_cast<std::size_t>(P_ + 1)), dL(L.size()), d2L(L.size());
    std::vector<const double*> Lp(nsz), dLp(nsz), d2Lp(nsz);
    std::vector<double> g(nsz), H(nsz * nsz);
    const auto point_rows = [&](std::size_t q, Eigen::MatrixXd& rows) {
        const double* rho = &pts_rho[q * nsz];
        for (std::size_t a = 0; a < nsz; ++a) {
            const std::size_t off = a * static_cast<std::size_t>(P_ + 1);
            legendre(P_, scale_[a] * rho[a] - 1.0, &L[off], &dL[off], &d2L[off]);
            Lp[a] = &L[off];
            dLp[a] = &dL[off];
            d2Lp[a] = &d2L[off];
        }
        const double sw = std::sqrt(pts_w[q]);
        rows.setZero(npair, static_cast<Eigen::Index>(NC));
        double v = 0.0;
        for (std::size_t i = 0; i < NB; ++i) {
            basis_function(ns_, &alpha_[i * nsz], Lp.data(), dLp.data(), d2Lp.data(), scale_.data(), v, g.data(), H.data());
            int r = 0;
            for (int a = 0; a < ns_; ++a)
                for (int b = a; b < ns_; ++b, ++r)
                    rows(r, static_cast<Eigen::Index>(i)) =
                        sw * (a == b ? rho[a] : std::sqrt(2.0 * rho[a] * rho[b])) * H[static_cast<std::size_t>(a * ns_ + b)];
        }
        int r = 0;
        for (int a = 0; a < ns_; ++a)
            for (int b = a; b < ns_; ++b, ++r)
                rows(r, static_cast<Eigen::Index>(NB)) =
                    sw * (a == b ? rho[a] : std::sqrt(2.0 * rho[a] * rho[b])) * pts_K[q * nsz * nsz + static_cast<std::size_t>(a * ns_ + b)];
    };

    // pass 1: column scales (Householder QR without pivoting is not scaling-invariant)
    Eigen::VectorXd colsq = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(NC));
    Eigen::MatrixXd rows;
    for (std::size_t q = 0; q < fit_points_; ++q) {
        point_rows(q, rows);
        colsq += rows.colwise().squaredNorm().transpose();
    }
    const double target_norm = std::sqrt(colsq(static_cast<Eigen::Index>(NB)));
    Eigen::VectorXd cs(static_cast<Eigen::Index>(NB));
    for (std::size_t i = 0; i < NB; ++i) cs(static_cast<Eigen::Index>(i)) = std::max(std::sqrt(colsq(static_cast<Eigen::Index>(i))), 1e-300);

    // pass 2: chunked Householder QR of [A / cs | y]
    Eigen::MatrixXd R(0, static_cast<Eigen::Index>(NC));
    const Eigen::Index chunk_rows = static_cast<Eigen::Index>(4 * NC);
    Eigen::MatrixXd buf(chunk_rows + npair, static_cast<Eigen::Index>(NC));
    Eigen::Index nbuf = 0;
    const auto flush_into = [&](Eigen::MatrixXd& Rm) {
        if (nbuf == 0) return;
        Eigen::MatrixXd M(Rm.rows() + nbuf, static_cast<Eigen::Index>(NC));
        M << Rm, buf.topRows(nbuf);
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(M);
        const Eigen::Index k = std::min(M.rows(), static_cast<Eigen::Index>(NC));
        Rm = qr.matrixQR().topRows(k).triangularView<Eigen::Upper>();
        nbuf = 0;
    };
    const auto flush = [&]() { flush_into(R); };
    for (std::size_t q = 0; q < fit_points_; ++q) {
        point_rows(q, rows);
        for (std::size_t i = 0; i < NB; ++i) rows.col(static_cast<Eigen::Index>(i)) /= cs(static_cast<Eigen::Index>(i));
        buf.middleRows(nbuf, npair) = rows;
        nbuf += npair;
        if (nbuf >= chunk_rows) flush();
    }
    flush();
    if (R.rows() < static_cast<Eigen::Index>(NC))
        throw std::invalid_argument("cdft::HessianProjection: fewer fit rows than basis functions -- raise the node counts");
    const Eigen::MatrixXd R11 = R.topLeftCorner(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB));
    const Eigen::VectorXd z = R.col(static_cast<Eigen::Index>(NB)).head(static_cast<Eigen::Index>(NB));
    // JacobiSVD, not BDCSVD: Eigen 3.4.0's BDCSVD returns wrong singular values on a 264x600 finite-rank
    // compression matrix (sigma_9..11 2.71e-3/2.46e-3/5.8e-5 vs 3.60e-3/5.94e-4/1.81e-4 from LAPACK gesdd/gesvd and
    // JacobiSVD; deterministic, also at -O0).  Found 2026-11-11 (checks), confirmed 2026-11-19; evidence in
    // ops/formal-findings-2026-11-19/frmrda and svdcheck.
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(R11, Eigen::ComputeThinU | Eigen::ComputeThinV);
    svd.setThreshold(1e-13);
    Eigen::VectorXd cz = svd.solve(z);

    if (s0) {
        // ── the constraint: Gauss-Newton on || N0 ||^2 + mu || r ||^2, the N0 rows carried by their QR factor R ──
        const bool spinodal = s0->quantity == S0Quantity::kSpinodal;
        // the residual points.  A per-state scalar (kScc / kSnn) is asked for at every FIT point; the spinodal
        // locus is asked for only ON the curve, which is sampled here from the TARGET: scan each fixed-composition
        // ray for sign changes of det a~_t and bisect every one of them (a system with a VLE and an LLE branch
        // has two crossings on some rays, and both become constraint points).
        std::vector<double> res_rho, res_B, res_K, res_w;
        if (!spinodal) {
            res_rho = pts_rho;
            res_B = pts_B;
            res_K = pts_K;
            res_w = pts_w;
        } else {
            std::vector<double> rr(nsz), Kq(nsz * nsz), Bq(nsz * nsz);
            const auto det_at = [&](double x1, double eta, std::vector<double>* keep_rho,
                                    std::vector<double>* keep_K, std::vector<double>* keep_B) {
                const double vol = x1 * d3_[0] + (1.0 - x1) * d3_[1];
                const double rt = eta / vol;
                rr[0] = x1 * rt;
                rr[1] = (1.0 - x1) * rt;
                K0(rr.data(), Kq.data());
                s0->background(rr.data(), Bq.data());
                const double t00 = 1.0 + rr[0] * (Bq[0] + Kq[0]), t11 = 1.0 + rr[1] * (Bq[3] + Kq[3]),
                             t01 = std::sqrt(rr[0] * rr[1]) * (Bq[1] + Kq[1]);
                if (keep_rho) {
                    keep_rho->insert(keep_rho->end(), rr.begin(), rr.end());
                    keep_K->insert(keep_K->end(), Kq.begin(), Kq.end());
                    keep_B->insert(keep_B->end(), Bq.begin(), Bq.end());
                }
                return t00 * t11 - t01 * t01;
            };
            const int rays = std::max(1, s0->locus_rays), steps = std::max(8, s0->locus_steps);
            for (int ir = 1; ir <= rays; ++ir) {
                const double x1 = static_cast<double>(ir) / (rays + 1);
                double lo = eta_max_ / steps, flo = det_at(x1, lo, nullptr, nullptr, nullptr);
                for (int is = 2; is <= steps; ++is) {
                    const double eta = eta_max_ * is / steps;
                    const double fe = det_at(x1, eta, nullptr, nullptr, nullptr);
                    if (flo * fe < 0.0) {
                        double a = lo, b2 = eta;
                        for (int it = 0; it < 40; ++it) {
                            const double mid = 0.5 * (a + b2);
                            (det_at(x1, mid, nullptr, nullptr, nullptr) * flo > 0.0 ? a : b2) = mid;
                        }
                        det_at(x1, 0.5 * (a + b2), &res_rho, &res_K, &res_B);
                        res_w.push_back(1.0);
                    }
                    lo = eta;
                    flo = fe;
                }
            }
            s0_rep_.locus_points = res_w.size();
        }
        const std::size_t NQ = res_w.size();
        std::vector<double> Hb(NB * nsz * nsz);   // basis Hessians at one point
        const auto point_basis = [&](const double* rho) {
            for (std::size_t a = 0; a < nsz; ++a) {
                const std::size_t off = a * static_cast<std::size_t>(P_ + 1);
                legendre(P_, scale_[a] * rho[a] - 1.0, &L[off], &dL[off], &d2L[off]);
                Lp[a] = &L[off];
                dLp[a] = &dL[off];
                d2Lp[a] = &d2L[off];
            }
            double v = 0.0;
            for (std::size_t i = 0; i < NB; ++i)
                basis_function(ns_, &alpha_[i * nsz], Lp.data(), dLp.data(), d2Lp.data(), scale_.data(), v, g.data(),
                               &Hb[i * nsz * nsz]);
        };
        const bool snn = s0->quantity == S0Quantity::kSnn;
        // kAuto: the division-free residual for S_cc, the relative one for S_NN (see the header comment)
        const bool rel_form = s0->residual == S0Residual::kRelative
                           || (s0->residual == S0Residual::kAuto && snn);
        const double weight = s0->weight > 0.0 ? s0->weight : (rel_form ? 1e4 : 1e8);
        // one point's residual, its gradient in the SCALED coefficients, and the S(0) ratio; binary only.
        // N(a~) = x^.a~.x^ for S_cc and tr a~ - x^.a~.x^ = x^.adj(a~).x^ for S_NN (|x^| = 1), so both read
        // S = N / det a~ up to rho-only factors that cancel in the ratio.
        const auto point_s0 = [&](std::size_t q, const Eigen::VectorXd& zs, double& r, Eigen::RowVectorXd* J,
                                   double& ratio, bool& stable) {
            const double* rho = &res_rho[q * nsz];
            point_basis(rho);
            double h00 = 0.0, h01 = 0.0, h11 = 0.0;
            for (std::size_t i = 0; i < NB; ++i) {
                const double c = zs(static_cast<Eigen::Index>(i)) / cs(static_cast<Eigen::Index>(i));
                h00 += c * Hb[i * 4];
                h01 += c * Hb[i * 4 + 1];
                h11 += c * Hb[i * 4 + 3];
            }
            const double s0 = std::sqrt(rho[0]), s1 = std::sqrt(rho[1]), n = rho[0] + rho[1];
            const double x0 = s0 / std::sqrt(n), x1 = s1 / std::sqrt(n);
            const double* B = &res_B[q * 4];
            const double* Kq = &res_K[q * 4];
            const double t00 = 1.0 + rho[0] * (B[0] + Kq[0]), t11 = 1.0 + rho[1] * (B[3] + Kq[3]),
                         t01 = s0 * s1 * (B[1] + Kq[1]);
            const double f00 = 1.0 + rho[0] * (B[0] + h00), f11 = 1.0 + rho[1] * (B[3] + h11),
                         f01 = s0 * s1 * (B[1] + h01);
            const double qt = x0 * x0 * t00 + x1 * x1 * t11 + 2.0 * x0 * x1 * t01;
            const double qf = x0 * x0 * f00 + x1 * x1 * f11 + 2.0 * x0 * x1 * f01;
            const double nt = snn ? (t00 + t11) - qt : qt;
            const double nf = snn ? (f00 + f11) - qf : qf;
            const double dt = t00 * t11 - t01 * t01, df = f00 * f11 - f01 * f01;
            if (spinodal) {
                // ON the curve det a~_t = 0, so the whole condition is det a~_f = 0; scale by (tr a~_t/2)^2,
                // the natural size of a 2x2 determinant there (no division -- nothing is inverted)
                const double sq = std::pow(std::max(0.5 * (t00 + t11), 0.1), 2);
                r = df / sq;
                stable = t00 > 0.0;
                ratio = df;   // reported as the residual itself; eta* is measured after the solve
                if (J) {
                    J->resize(static_cast<Eigen::Index>(NB));
                    for (std::size_t i = 0; i < NB; ++i) {
                        const double b00 = rho[0] * Hb[i * 4], b11 = rho[1] * Hb[i * 4 + 3],
                                     b01 = s0 * s1 * Hb[i * 4 + 1];
                        (*J)(static_cast<Eigen::Index>(i)) =
                            (f11 * b00 + f00 * b11 - 2.0 * f01 * b01) / sq / cs(static_cast<Eigen::Index>(i));
                    }
                }
                return;
            }
            const double cube = std::pow(std::max(0.5 * (t00 + t11), 0.1), 3);
            // the relative form divides by the TARGET's own N det (a constant per point), guarded by 1e-3 cube so
            // that it stays finite where either target factor vanishes (the two spinodals)
            const double nrm = rel_form ? std::fabs(nt * dt) + 1e-3 * cube : cube;
            r = (nf * dt - nt * df) / nrm;
            stable = t00 > 0.0 && dt > 0.0;
            ratio = (nf * dt) / (nt * df);
            if (J) {
                J->resize(static_cast<Eigen::Index>(NB));
                for (std::size_t i = 0; i < NB; ++i) {
                    const double b00 = rho[0] * Hb[i * 4], b11 = rho[1] * Hb[i * 4 + 3], b01 = s0 * s1 * Hb[i * 4 + 1];
                    const double dq = x0 * x0 * b00 + x1 * x1 * b11 + 2.0 * x0 * x1 * b01;
                    const double dn = snn ? (b00 + b11) - dq : dq;
                    const double ddet = f11 * b00 + f00 * b11 - 2.0 * f01 * b01;
                    (*J)(static_cast<Eigen::Index>(i)) = (dn * dt - nt * ddet) / nrm / cs(static_cast<Eigen::Index>(i));
                }
            }
        };
        // The anchored ridge tau^2 || z - z_N0 ||^2, folded into the N0 factor.  Legendre products are orthogonal on
        // the BOUNDING SQUARE, the fit sees only the triangle eta <= eta_max, so polynomials large outside and small
        // inside cost the N0 rows almost nothing; the heavy S_cc rows then pull the coefficients along them (|z|
        // 3e4 -> 1e6, f evaluated through 4-digit cancellation: H v differences 1e-5, reservoir stationarity 1e-11).
        // Anchoring the ridge at the plain projection leaves an exactly representable Hessian field exactly where
        // it was (it already satisfies the constraint), which a plain ridge would bias.
        Eigen::MatrixXd R0 = R;
        if (s0->anchor_ridge > 0.0) {
            Eigen::JacobiSVD<Eigen::MatrixXd> sv(R.topLeftCorner(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB)));
            const double tau = s0->anchor_ridge * sv.singularValues()(0);
            nbuf = 0;
            for (std::size_t i = 0; i < NB; ++i) {
                buf.row(nbuf).setZero();
                buf(nbuf, static_cast<Eigen::Index>(i)) = tau;
                buf(nbuf, static_cast<Eigen::Index>(NB)) = tau * cz(static_cast<Eigen::Index>(i));
                ++nbuf;
                if (nbuf >= chunk_rows) flush_into(R0);
            }
            flush_into(R0);
        }
        const double corner0 = R0(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB));
        const Eigen::MatrixXd R0_11 = R0.topLeftCorner(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB));
        const Eigen::VectorXd R0_12 = R0.col(static_cast<Eigen::Index>(NB)).head(static_cast<Eigen::Index>(NB));
        // the stage objective || N0 ||^2 + mu Sum_q w_q r_q^2 (the N0 part exactly, from its QR factor)
        const auto objective = [&](const Eigen::VectorXd& zs, double mu_) {
            double c = 0.0;
            for (std::size_t q = 0; q < NQ; ++q) {
                double r = 0.0, ratio = 0.0;
                bool stable = false;
                point_s0(q, zs, r, nullptr, ratio, stable);
                c += res_w[q] * r * r;
            }
            return (R0_11 * zs - R0_12).squaredNorm() + corner0 * corner0 + mu_ * c;
        };
        Eigen::RowVectorXd Jrow;
        double mu = std::min(rel_form ? 1e2 : 1e4, weight);
        s0_rep_.on = true;
        s0_rep_.quantity = s0->quantity;
        s0_rep_.relative = rel_form;
        s0_rep_.weight = weight;
        for (;;) {
            const bool last_stage = mu >= weight;
            double Jc = objective(cz, mu);
            bool stage_converged = false;
            if (last_stage) s0_rep_.objective.assign(1, Jc);
            for (int it = 0; it < s0->max_iterations; ++it) {
                Eigen::MatrixXd Rg = R0;
                nbuf = 0;
                for (std::size_t q = 0; q < NQ; ++q) {
                    double r = 0.0, ratio = 0.0;
                    bool stable = false;
                    point_s0(q, cz, r, &Jrow, ratio, stable);
                    const double sw = std::sqrt(mu * res_w[q]);
                    buf.row(nbuf).head(static_cast<Eigen::Index>(NB)) = sw * Jrow;
                    buf(nbuf, static_cast<Eigen::Index>(NB)) = sw * (Jrow.dot(cz) - r);
                    ++nbuf;
                    if (nbuf >= chunk_rows) flush_into(Rg);
                }
                flush_into(Rg);
                // JacobiSVD, not BDCSVD: Eigen 3.4.0's BDCSVD returns wrong singular values on a 264x600 finite-rank
                // compression matrix (sigma_9..11 2.71e-3/2.46e-3/5.8e-5 vs 3.60e-3/5.94e-4/1.81e-4 from LAPACK gesdd/gesvd and
                // JacobiSVD; deterministic, also at -O0).  Found 2026-11-11 (checks), confirmed 2026-11-19; evidence in
                // ops/formal-findings-2026-11-19/frmrda and svdcheck.
                Eigen::JacobiSVD<Eigen::MatrixXd> gsvd(Rg.topLeftCorner(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB)),
                                                    Eigen::ComputeThinU | Eigen::ComputeThinV);
                gsvd.setThreshold(1e-13);
                // One step of iterative refinement: on these factors (column-scaled condition ~6e11) JacobiSVD's
                // solve leaves a relative residual ~1e-10, ten times BDCSVD's, and near the minimum the full
                // Gauss-Newton step then RAISES the objective (40 of 51 final-stage spinodal steps in test_wda_exact),
                // so the backtracking stalls and "no descent" stops the stage short of the minimiser.  One refinement
                // step brings the residual to ~2e-12 (as QR / complete orthogonal decomposition).  2026-11-19, checks.
                const Eigen::VectorXd rg = Rg.col(static_cast<Eigen::Index>(NB)).head(static_cast<Eigen::Index>(NB));
                Eigen::VectorXd zn = gsvd.solve(rg);
                zn += gsvd.solve(Eigen::VectorXd(rg - Rg.topLeftCorner(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB)) * zn));
                // backtrack the Gauss-Newton step until the objective descends
                double alpha = 1.0, Jt = Jc;
                Eigen::VectorXd trial = cz;
                bool descended = false;
                for (int ls = 0; ls < 40; ++ls, alpha *= 0.5) {
                    trial = cz + alpha * (zn - cz);
                    Jt = objective(trial, mu);
                    if (Jt < Jc) { descended = true; break; }
                }
                if (!descended) { stage_converged = true; break; }   // stationary to rounding
                const double decrease = (Jc - Jt) / std::max(Jc, 1e-300);
                s0_rep_.last_step = (trial - cz).norm() / std::max(cz.norm(), 1e-300);
                s0_rep_.last_decrease = decrease;
                cz = trial;
                Jc = Jt;
                ++s0_rep_.iterations;
                if (last_stage) s0_rep_.objective.push_back(Jc);
                if (decrease < 1e-12) { stage_converged = true; break; }
            }
            if (last_stage) {
                s0_rep_.converged = stage_converged;
                break;
            }
            mu = std::min(mu * 100.0, weight);
        }
        std::vector<double> rel;
        for (std::size_t q = 0; q < NQ; ++q) {
            double r = 0.0, ratio = 0.0;
            bool stable = false;
            point_s0(q, cz, r, nullptr, ratio, stable);
            s0_rep_.residual_max = std::max(s0_rep_.residual_max, std::fabs(r));
            if (stable && !spinodal) rel.push_back(std::fabs(ratio - 1.0));
        }
        if (spinodal) {
            // what the constraint is FOR: how far the fitted spinodal moved.  Bisect det a~_f = 0 along each
            // sampled ray, starting from the target's own eta* (which is where the constraint point sits).
            std::vector<double> rr(nsz), Bq(nsz * nsz);
            const auto det_f = [&](double x1, double eta) {
                const double vol = x1 * d3_[0] + (1.0 - x1) * d3_[1];
                const double rt = eta / vol;
                rr[0] = x1 * rt;
                rr[1] = (1.0 - x1) * rt;
                point_basis(rr.data());
                double h00 = 0.0, h01 = 0.0, h11 = 0.0;
                for (std::size_t i = 0; i < NB; ++i) {
                    const double c = cz(static_cast<Eigen::Index>(i)) / cs(static_cast<Eigen::Index>(i));
                    h00 += c * Hb[i * 4];
                    h01 += c * Hb[i * 4 + 1];
                    h11 += c * Hb[i * 4 + 3];
                }
                s0->background(rr.data(), Bq.data());
                const double f00 = 1.0 + rr[0] * (Bq[0] + h00), f11 = 1.0 + rr[1] * (Bq[3] + h11),
                             f01 = std::sqrt(rr[0] * rr[1]) * (Bq[1] + h01);
                return f00 * f11 - f01 * f01;
            };
            for (std::size_t q = 0; q < NQ; ++q) {
                const double r0 = res_rho[q * nsz], r1 = res_rho[q * nsz + 1];
                const double x1 = r0 / (r0 + r1);
                const double eta_t = d3_[0] * r0 + d3_[1] * r1;
                // walk out from eta_t until det_f changes sign, then bisect (the move is small by design)
                const double step = eta_max_ / 2000.0;
                double found = -1.0;
                const double f0 = det_f(x1, eta_t);
                for (int k = 1; k <= 400 && found < 0.0; ++k)
                    for (const int sgn : {+1, -1}) {
                        const double e1 = eta_t + sgn * k * step;
                        if (e1 <= step || e1 > eta_max_) continue;
                        if (f0 * det_f(x1, e1) <= 0.0) {
                            double a = eta_t, b2 = e1;
                            for (int it = 0; it < 40; ++it) {
                                const double mid = 0.5 * (a + b2);
                                (det_f(x1, mid) * f0 > 0.0 ? a : b2) = mid;
                            }
                            found = 0.5 * (a + b2);
                            break;
                        }
                    }
                rel.push_back(found < 0.0 ? eta_max_ : std::fabs(found - eta_t));   // lost = the worst case
            }
        }
        s0_rep_.stable_points = rel.size();
        if (!rel.empty()) {
            std::sort(rel.begin(), rel.end());
            s0_rep_.rel_median = rel[rel.size() / 2];
            s0_rep_.rel_max = rel.back();
        }
    }

    coef_.resize(NB);
    for (std::size_t i = 0; i < NB; ++i) coef_[i] = cz(static_cast<Eigen::Index>(i)) / cs(static_cast<Eigen::Index>(i));
    // the N0 objective at the final coefficients: || A z - y ||^2 = || R11 z - r12 ||^2 + (the augmented corner)^2
    const double corner = std::fabs(R(static_cast<Eigen::Index>(NB), static_cast<Eigen::Index>(NB)));
    const double inside = (R11 * cz - z).norm();
    fit_residual_ = std::sqrt(corner * corner + inside * inside) / std::max(target_norm, 1e-300);

    // gauge: the ideal gas
    g0_.assign(nsz, 0.0);
    const std::vector<double> zero(nsz, 0.0);
    eval_raw(zero.data(), &f0_, g0_.data(), nullptr);
}

double HessianProjection::packing(const double* rho) const {
    double eta = 0.0;
    for (int a = 0; a < ns_; ++a) eta += d3_[static_cast<std::size_t>(a)] * rho[a];
    return eta;
}

void HessianProjection::eval_raw(const double* rho, double* f, double* grad, double* H, double* T3) const {
    if (ns_ != 2) {
        eval_raw_general(rho, f, grad, H, T3);
        return;
    }
    // BINARY FAST PATH (perf_kwda: eval was 18 % of kWDA's instructions), bit-identical to eval_raw_general: the same
    // Legendre values; per basis function the same products basis_function forms for ns = 2,
    //   v = (1.0 * pv0) * pv1 = pv0 * pv1,  g0 = pd0 * pv1,  g1 = pd1 * pv0,
    //   H00 = pdd0 * pv1,  H01 = H10 = pd0 * pd1,  H11 = pdd1 * pv0,
    // with pd = scale * dL and pdd = (scale * scale) * d2L, read from per-axis tables of those same products; and the
    // same accumulation into each output in basis order.  Outputs not asked for are not formed.
    const std::size_t P1 = static_cast<std::size_t>(P_ + 1);
    // T3 (2026-11-27, the mixture kWDAfe on kWDA reads f_K's third partials): basis_third's products for ns = 2,
    //   T000 = pddd0 * pv1,  T001 = T010 = T100 = pdd0 * pd1,  T011 = T101 = T110 = pd0 * pdd1,  T111 = pv0 * pddd1,
    // with pddd = ((scale * scale) * scale) * d3L, accumulated per output in basis order as eval_raw_general does.
    thread_local std::vector<double> L, dL, d2L, d3L, pd, pdd, pddd;
    L.resize(2 * P1);
    dL.resize(L.size());
    d2L.resize(L.size());
    d3L.resize(L.size());
    pd.resize(L.size());
    pdd.resize(L.size());
    pddd.resize(L.size());
    for (std::size_t a = 0; a < 2; ++a) {
        legendre(P_, scale_[a] * rho[a] - 1.0, &L[a * P1], &dL[a * P1], &d2L[a * P1], T3 ? &d3L[a * P1] : nullptr);
        const double s1 = scale_[a], s2 = scale_[a] * scale_[a], s3 = scale_[a] * scale_[a] * scale_[a];
        for (std::size_t k = 0; k < P1; ++k) {
            pd[a * P1 + k] = s1 * dL[a * P1 + k];
            pdd[a * P1 + k] = s2 * d2L[a * P1 + k];
            if (T3) pddd[a * P1 + k] = s3 * d3L[a * P1 + k];
        }
    }
    double F = 0.0, G0 = 0.0, G1 = 0.0, H00 = 0.0, H01 = 0.0, H10 = 0.0, H11 = 0.0;
    double t[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::size_t NB = basis_size();
    const int* al = alpha_.data();
    for (std::size_t i = 0; i < NB; ++i) {
        const double c = coef_[i];
        const std::size_t a0 = static_cast<std::size_t>(al[2 * i]), a1 = P1 + static_cast<std::size_t>(al[2 * i + 1]);
        const double pv0 = L[a0], pv1 = L[a1];
        if (f) F += c * (pv0 * pv1);
        if (grad) {
            G0 += c * (pd[a0] * pv1);
            G1 += c * (pd[a1] * pv0);
        }
        if (H) {
            const double h01 = pd[a0] * pd[a1];
            H00 += c * (pdd[a0] * pv1);
            H01 += c * h01;
            H10 += c * h01;
            H11 += c * (pdd[a1] * pv0);
        }
        if (T3) {
            const double t000 = pddd[a0] * pv1, t001 = pdd[a0] * pd[a1], t011 = pd[a0] * pdd[a1], t111 = pv0 * pddd[a1];
            t[0] += c * t000;
            t[1] += c * t001;
            t[2] += c * t001;
            t[3] += c * t011;
            t[4] += c * t001;
            t[5] += c * t011;
            t[6] += c * t011;
            t[7] += c * t111;
        }
    }
    if (f) *f = F;
    if (grad) { grad[0] = G0; grad[1] = G1; }
    if (H) { H[0] = H00; H[1] = H01; H[2] = H10; H[3] = H11; }
    if (T3) for (int q = 0; q < 8; ++q) T3[q] = t[q];
}

void HessianProjection::eval_raw_general(const double* rho, double* f, double* grad, double* H, double* T3) const {
    const std::size_t nsz = static_cast<std::size_t>(ns_), P1 = static_cast<std::size_t>(P_ + 1), n3 = nsz * nsz * nsz;
    thread_local std::vector<double> L, dL, d2L, d3L, g, Hb, Tb;
    L.resize(nsz * P1);
    dL.resize(L.size());
    d2L.resize(L.size());
    d3L.resize(L.size());
    g.resize(nsz);
    Hb.resize(nsz * nsz);
    Tb.resize(n3);
    const double* Lp[4], *dLp[4], *d2Lp[4], *d3Lp[4];
    for (std::size_t a = 0; a < nsz; ++a) {
        legendre(P_, scale_[a] * rho[a] - 1.0, &L[a * P1], &dL[a * P1], &d2L[a * P1], T3 ? &d3L[a * P1] : nullptr);
        Lp[a] = &L[a * P1];
        dLp[a] = &dL[a * P1];
        d2Lp[a] = &d2L[a * P1];
        d3Lp[a] = &d3L[a * P1];
    }
    if (f) *f = 0.0;
    if (grad) std::fill(grad, grad + nsz, 0.0);
    if (H) std::fill(H, H + nsz * nsz, 0.0);
    if (T3) std::fill(T3, T3 + n3, 0.0);
    double v = 0.0;
    const std::size_t NB = basis_size();
    for (std::size_t i = 0; i < NB; ++i) {
        const double c = coef_[i];
        if (f || grad || H) {
            basis_function(ns_, &alpha_[i * nsz], Lp, dLp, d2Lp, scale_.data(), v, g.data(), Hb.data());
            if (f) *f += c * v;
            if (grad) for (std::size_t a = 0; a < nsz; ++a) grad[a] += c * g[a];
            if (H) for (std::size_t q = 0; q < nsz * nsz; ++q) H[q] += c * Hb[q];
        }
        if (T3) {
            basis_third(ns_, &alpha_[i * nsz], Lp, dLp, d2Lp, d3Lp, scale_.data(), Tb.data());
            for (std::size_t q = 0; q < n3; ++q) T3[q] += c * Tb[q];
        }
    }
}

void HessianProjection::fourth_along(const double* rho, const double* d, double* Q) const {
    if (ns_ == 2) {
        // BINARY FAST PATH (2026-11-27), basis_fourth_along's products for ns = 2 with p_k = (scale^k, multiplied left
        // to right) * d^kL: F0000 = p4_0 * pv1, F0001 = p3_0 * p1_1, F0011 = p2_0 * p2_1, F0111 = p1_0 * p3_1,
        // F1111 = pv0 * p4_1; Q_abc = (0 + F_abc0 d0) + F_abc1 d1, accumulated in basis order
        const std::size_t P1 = static_cast<std::size_t>(P_ + 1);
        thread_local std::vector<double> L, dL, d2L, d3L, d4L, p1, p2, p3, p4;
        for (auto* v : {&L, &dL, &d2L, &d3L, &d4L, &p1, &p2, &p3, &p4}) v->resize(2 * P1);
        for (std::size_t a = 0; a < 2; ++a) {
            legendre(P_, scale_[a] * rho[a] - 1.0, &L[a * P1], &dL[a * P1], &d2L[a * P1], &d3L[a * P1], &d4L[a * P1]);
            const double sc = scale_[a], s2 = sc * sc, s3 = sc * sc * sc, s4 = sc * sc * sc * sc;
            for (std::size_t k = 0; k < P1; ++k) {
                p1[a * P1 + k] = sc * dL[a * P1 + k];
                p2[a * P1 + k] = s2 * d2L[a * P1 + k];
                p3[a * P1 + k] = s3 * d3L[a * P1 + k];
                p4[a * P1 + k] = s4 * d4L[a * P1 + k];
            }
        }
        double q[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const std::size_t NB = basis_size();
        const int* al = alpha_.data();
        for (std::size_t i = 0; i < NB; ++i) {
            const std::size_t a0 = static_cast<std::size_t>(al[2 * i]), a1 = P1 + static_cast<std::size_t>(al[2 * i + 1]);
            const double pv0 = L[a0], pv1 = L[a1];
            const double F0000 = p4[a0] * pv1, F0001 = p3[a0] * p1[a1], F0011 = p2[a0] * p2[a1], F0111 = p1[a0] * p3[a1],
                         F1111 = pv0 * p4[a1];
            const double q000 = (0.0 + F0000 * d[0]) + F0001 * d[1], q001 = (0.0 + F0001 * d[0]) + F0011 * d[1],
                         q011 = (0.0 + F0011 * d[0]) + F0111 * d[1], q111 = (0.0 + F0111 * d[0]) + F1111 * d[1];
            const double c = coef_[i];
            q[0] += c * q000;
            q[1] += c * q001;
            q[2] += c * q001;
            q[3] += c * q011;
            q[4] += c * q001;
            q[5] += c * q011;
            q[6] += c * q011;
            q[7] += c * q111;
        }
        for (int k = 0; k < 8; ++k) Q[k] = q[k];
        return;
    }
    fourth_along_general(rho, d, Q);
}

void HessianProjection::fourth_along_general(const double* rho, const double* d, double* Q) const {
    const std::size_t nsz = static_cast<std::size_t>(ns_), P1 = static_cast<std::size_t>(P_ + 1), n3 = nsz * nsz * nsz;
    thread_local std::vector<double> L, dL, d2L, d3L, d4L, Qb;
    L.resize(nsz * P1);
    dL.resize(L.size());
    d2L.resize(L.size());
    d3L.resize(L.size());
    d4L.resize(L.size());
    Qb.resize(n3);
    const double* Lp[4], *dLp[4], *d2Lp[4], *d3Lp[4], *d4Lp[4];
    for (std::size_t a = 0; a < nsz; ++a) {
        legendre(P_, scale_[a] * rho[a] - 1.0, &L[a * P1], &dL[a * P1], &d2L[a * P1], &d3L[a * P1], &d4L[a * P1]);
        Lp[a] = &L[a * P1];
        dLp[a] = &dL[a * P1];
        d2Lp[a] = &d2L[a * P1];
        d3Lp[a] = &d3L[a * P1];
        d4Lp[a] = &d4L[a * P1];
    }
    std::fill(Q, Q + n3, 0.0);
    const std::size_t NB = basis_size();
    for (std::size_t i = 0; i < NB; ++i) {
        basis_fourth_along(ns_, &alpha_[i * nsz], Lp, dLp, d2Lp, d3Lp, d4Lp, scale_.data(), d, Qb.data());
        const double c = coef_[i];
        for (std::size_t q = 0; q < n3; ++q) Q[q] += c * Qb[q];
    }
}

void HessianProjection::eval(const double* rho, double* f, double* grad, double* H, double* T3) const {
    eval_raw(rho, f, grad, H, T3);
    if (f) {
        double lin = f0_;
        for (int a = 0; a < ns_; ++a) lin += g0_[static_cast<std::size_t>(a)] * rho[a];
        *f -= lin;
    }
    if (grad)
        for (int a = 0; a < ns_; ++a) grad[a] -= g0_[static_cast<std::size_t>(a)];
}

}  // namespace cdft
