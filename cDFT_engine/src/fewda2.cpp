#include "cdft/fewda2.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on P_n, Golub-Welsch not needed at these sizes).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(static_cast<std::size_t>(n), 0.0);
    w.assign(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), dp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= n; ++k) {
                const double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (z * p1 - p0) / (z * z - 1.0);
            const double dz = p1 / dp;
            z -= dz;
            if (std::fabs(dz) < 1e-16) break;
        }
        x[static_cast<std::size_t>(i)] = z;
        w[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - z * z) * dp * dp);
    }
}

/// Legendre series value and x-derivative.
void legendre_series(const std::vector<double>& c, double x, double& v, double& dv) {
    double p0 = 1.0, p1 = x, d0 = 0.0, d1 = 1.0;
    v = c[0];
    dv = 0.0;
    if (c.size() > 1) { v += c[1] * p1; dv += c[1] * d1; }
    for (std::size_t k = 2; k < c.size(); ++k) {
        const double kk = static_cast<double>(k);
        const double p2 = ((2 * kk - 1) * x * p1 - (kk - 1) * p0) / kk;
        const double d2 = d0 + (2 * kk - 1) * p1;   // P'_k = P'_{k-2} + (2k - 1) P_{k-1}
        v += c[k] * p2;
        dv += c[k] * d2;
        p0 = p1; p1 = p2; d0 = d1; d1 = d2;
    }
}

/// Legendre series value and first two x-derivatives (second derivative: P2_k = P2_{k-2} + (2k - 1) P1_{k-1},
/// with P1, P2 the first and second derivatives of P_k).
void legendre_series2(const std::vector<double>& c, double x, double& v, double& dv, double& d2v) {
    double p0 = 1.0, p1 = x, d0 = 0.0, d1 = 1.0, e0 = 0.0, e1 = 0.0;
    v = c[0];
    dv = d2v = 0.0;
    if (c.size() > 1) { v += c[1] * p1; dv += c[1] * d1; }
    for (std::size_t k = 2; k < c.size(); ++k) {
        const double kk = static_cast<double>(k);
        const double p2 = ((2 * kk - 1) * x * p1 - (kk - 1) * p0) / kk;
        const double d2 = d0 + (2 * kk - 1) * p1;
        const double e2 = e0 + (2 * kk - 1) * d1;
        v += c[k] * p2;
        dv += c[k] * d2;
        d2v += c[k] * e2;
        p0 = p1; p1 = p2; d0 = d1; d1 = d2; e0 = e1; e1 = e2;
    }
}

}  // namespace

FeWda2::FeWda2(const BulkModel& model, std::vector<double> diameters, std::vector<double> M,
               const HessianProjection::Target& K0, FeWda2Options options, SphereApply apply)
    : model_(&model), ns_(static_cast<int>(diameters.size())), diam_(std::move(diameters)), M_(std::move(M)),
      opt_(std::move(options)), apply_(std::move(apply)) {
    const std::size_t ns = static_cast<std::size_t>(ns_);
    if (ns_ < 1) throw std::invalid_argument("cdft::FeWda2: needs at least one species");
    if (M_.size() != ns * ns) throw std::invalid_argument("cdft::FeWda2: M must be ns*ns");
    if (opt_.kappa_radius.size() != ns || opt_.kappa_beta.size() != ns)
        throw std::invalid_argument("cdft::FeWda2: one kappa radius and one beta per species");
    if (opt_.m_radius.empty()) opt_.m_radius = diam_;
    if (opt_.m_radius.size() != ns) throw std::invalid_argument("cdft::FeWda2: one m radius per species");
    for (std::size_t i = 0; i < ns; ++i)
        if (!(opt_.kappa_radius[i] > 0.0) || !(opt_.m_radius[i] > 0.0) || !(diam_[i] > 0.0))
            throw std::invalid_argument("cdft::FeWda2: radii and diameters must be positive");
    if (!apply_) throw std::invalid_argument("cdft::FeWda2: no weight supplied");
    if (!opt_.s_kappa_radius.empty()) {
        if (!opt_.s_channel) throw std::invalid_argument("cdft::FeWda2: s_kappa_radius without options.s_channel");
        if (opt_.s_kappa_radius.size() != ns) throw std::invalid_argument("cdft::FeWda2: one S amplitude radius per species");
        for (double r : opt_.s_kappa_radius)
            if (!(r > 0.0)) throw std::invalid_argument("cdft::FeWda2: S amplitude radii must be positive");
    }
    if (ns_ >= 2) {
        proj_ = std::make_unique<HessianProjection>(diam_, opt_.projection, K0);
        return;
    }
    // One species: project K0 onto Legendre polynomials in x = 2 eta / eta_max - 1 (degree 18, 64 Gauss nodes),
    // the one-dimensional twin of the mixture's N0 projection (any K0(rho) is a Hessian in one dimension).
    const double eta_max = opt_.projection.eta_max;
    const int deg = opt_.projection.degree > 0 ? opt_.projection.degree : 18;
    if (!(eta_max > 0.0 && eta_max < 1.0)) throw std::invalid_argument("cdft::FeWda2: eta_max must lie in (0, 1)");
    pure_scale_ = eta_max / (kPi / 6.0 * diam_[0] * diam_[0] * diam_[0]);
    std::vector<double> x, w;
    gauss_legendre(64, x, w);
    pure_coef_.assign(static_cast<std::size_t>(deg + 1), 0.0);
    for (std::size_t q = 0; q < x.size(); ++q) {
        const double rho = pure_scale_ * 0.5 * (x[q] + 1.0);
        double k0 = 0.0;
        K0(&rho, &k0);
        double p0 = 1.0, p1 = x[q];
        for (int k = 0; k <= deg; ++k) {
            double pk;
            if (k == 0) pk = 1.0;
            else if (k == 1) pk = x[q];
            else {
                pk = ((2 * k - 1) * x[q] * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = pk;
            }
            pure_coef_[static_cast<std::size_t>(k)] += 0.5 * (2 * k + 1) * w[q] * k0 * pk;
        }
    }
}

double FeWda2::projection_residual() const { return proj_ ? proj_->fit_residual() : 0.0; }

void FeWda2::projection_eval(const double* s, double* f, double* grad, double* H, double* T3) const {
    if (proj_) {
        proj_->eval(s, f, grad, H, T3);
        return;
    }
    // P(rho) = Int_0^rho (rho - u) K0(u) du, P' = Int_0^rho K0, P'' = K0(rho), P''' = dK0/drho.  The integrand has
    // degree deg + 1 in u, so n Gauss nodes are exact for 2n - 1 >= deg + 1 (theory 80b94c2: a fixed 16 lost the
    // energy-gradient consistency from degree 31 on); the cache follows the node count.
    static thread_local std::vector<double> gx, gw;
    const int nq = std::max(16, static_cast<int>(pure_coef_.size() + 2) / 2);
    if (static_cast<int>(gx.size()) != nq) gauss_legendre(nq, gx, gw);
    const double rho = s[0], a = 2.0 / pure_scale_;
    double P = 0.0, dP = 0.0;
    for (std::size_t q = 0; q < gx.size(); ++q) {
        const double u = 0.5 * rho * (gx[q] + 1.0), wq = 0.5 * rho * gw[q];
        double k0, dk;
        legendre_series(pure_coef_, a * u - 1.0, k0, dk);
        P += wq * (rho - u) * k0;
        dP += wq * k0;
    }
    double k0, dk;
    legendre_series(pure_coef_, a * rho - 1.0, k0, dk);
    if (f) *f = P;
    if (grad) grad[0] = dP;
    if (H) H[0] = k0;
    if (T3) T3[0] = a * dk;
}

void FeWda2::kappa_fourth_along(const double* s, const double* d, double* Q) const {
    // f_k = P - 1/2 s.M.s: the quadratic part has no fourth derivative, so this is P's.
    if (proj_) {
        proj_->fourth_along(s, d, Q);
        return;
    }
    // pure fluid: P's fourth derivative = d^2 K0 / d rho^2 = a^2 K0_xx, x = a rho - 1
    const double a = 2.0 / pure_scale_;
    double k0, dk, d2k;
    legendre_series2(pure_coef_, a * s[0] - 1.0, k0, dk, d2k);
    Q[0] = a * a * d2k * d[0];
}

void FeWda2::kappa_local(const double* s, double* f, double* grad, double* H, double* T3) const {
    const int ns = ns_;
    projection_eval(s, f, grad, H, T3);
    double q = 0.0;
    for (int i = 0; i < ns; ++i) {
        double Ms = 0.0;
        for (int j = 0; j < ns; ++j) Ms += M_[static_cast<std::size_t>(i * ns + j)] * s[j];
        q += 0.5 * s[i] * Ms;
        if (grad) grad[i] -= Ms;
        if (H)
            for (int j = 0; j < ns; ++j) H[i * ns + j] -= M_[static_cast<std::size_t>(i * ns + j)];
    }
    if (f) *f -= q;
}

bool FeWda2::m_local(const double* s, double* f, double* grad, double* H) const {
    const int ns = ns_;
    const auto fe = model_->beta_f_tail(s);
    if (!fe) {
        ++gap_hits_;
        if (f) *f = 0.0;
        if (grad) std::fill(grad, grad + ns, 0.0);
        if (H) std::fill(H, H + ns * ns, 0.0);
        return false;
    }
    std::vector<double> gE(static_cast<std::size_t>(ns), 0.0), hE(static_cast<std::size_t>(ns * ns), 0.0);
    if (grad && !model_->beta_f_tail_grad(s, gE.data()))
        throw std::runtime_error("cdft::FeWda2: the model has no analytic gradient of beta_f_tail");
    if (H && !model_->beta_f_tail_hess(s, hE.data()))
        throw std::runtime_error("cdft::FeWda2: the model has no analytic Hessian of beta_f_tail");
    double fP = 0.0;
    std::vector<double> gP(static_cast<std::size_t>(ns), 0.0), hP(static_cast<std::size_t>(ns * ns), 0.0);
    projection_eval(s, &fP, grad ? gP.data() : nullptr, H ? hP.data() : nullptr, nullptr);
    if (f) *f = *fe - fP;
    if (grad)
        for (int i = 0; i < ns; ++i) grad[i] = gE[static_cast<std::size_t>(i)] - gP[static_cast<std::size_t>(i)];
    if (H)
        for (int q = 0; q < ns * ns; ++q) H[q] = hE[static_cast<std::size_t>(q)] - hP[static_cast<std::size_t>(q)];
    return true;
}

void FeWda2::enable_s_channel(std::vector<double> hat, std::size_t nk, SpectrumApply apply) {
    const std::size_t ns = static_cast<std::size_t>(ns_);
    if (!opt_.s_channel) throw std::invalid_argument("cdft::FeWda2: enable_s_channel without options.s_channel");
    if (nk == 0 || hat.size() != ns * ns * nk || !apply)
        throw std::invalid_argument("cdft::FeWda2: the S channel needs ns * ns spectra of length nk and an apply");
    s_hat_ = std::move(hat);
    s_nk_ = nk;
    s_apply_ = std::move(apply);
}

void FeWda2::s_convolve(const Geometry& g, const Field& x, std::vector<std::vector<double>>& u) const {
    const int ns = ns_, nc = g.n();
    u.assign(static_cast<std::size_t>(ns * ns), std::vector<double>(static_cast<std::size_t>(nc), 0.0));
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            s_apply_(s_hat(i, j), x.data() + g.index(0, j), u[static_cast<std::size_t>(i * ns + j)].data());
}

double FeWda2::value_gradient(const Geometry& g, const Field& rho, const Boundary& b, const Boundary& zb,
                              Field& grad) const {
    const int nc = g.n(), ns = ns_;
    const std::size_t nsz = static_cast<std::size_t>(ns);
    Field s, t, sm;
    apply_(opt_.kappa_radius, 0, opt_.kappa_cell, rho, b, s);
    apply_(opt_.kappa_radius, 1, opt_.kappa_cell, rho, b, t);
    apply_(opt_.m_radius, 0, opt_.m_cell, rho, b, sm);
    Field Gs = g.make_field(ns, 0.0), Gt = g.make_field(ns, 0.0), Gm = g.make_field(ns, 0.0);
    std::vector<double> sk(nsz), tk(nsz), mk(nsz), gk(nsz), Hk(nsz * nsz), gm(nsz), Tk(nsz * nsz * nsz);
    // S channel: u_ij = S_ij (*) rho_j; Ga_l = 1/2 Sum_j kappa_lj u_lj (direct); Bp_il = 1/2 rho_i kappa_il (convolved
    // with S_il afterwards); its s-derivative goes into Gs with the kappa channel's
    // With options.s_kappa_radius the amplitude kappa is taken at a = W(L) (*) rho instead of s, and the derivative
    // of kappa(a) goes into GL (convolved with W(L)) instead of Gs.
    const bool son = s_channel_on();
    const bool sep = son && !opt_.s_kappa_radius.empty();
    std::vector<std::vector<double>> u, Bp;
    Field Ga, sa, GL;
    std::vector<double> ak(nsz), Ha(nsz * nsz), Ta(nsz * nsz * nsz);
    if (son) {
        s_convolve(g, rho, u);
        Bp.assign(nsz * nsz, std::vector<double>(static_cast<std::size_t>(nc), 0.0));
        Ga = g.make_field(ns, 0.0);
    }
    if (sep) {
        apply_(opt_.s_kappa_radius, 0, opt_.kappa_cell, rho, b, sa);
        GL = g.make_field(ns, 0.0);
    }
    double e = 0.0;
    for (int k = 0; k < nc; ++k) {
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = g.index(k, i);
            sk[static_cast<std::size_t>(i)] = s[q];
            tk[static_cast<std::size_t>(i)] = t[q];
            mk[static_cast<std::size_t>(i)] = sm[q];
        }
        double fk = 0.0, fm = 0.0;
        kappa_local(sk.data(), &fk, gk.data(), Hk.data(), son && !sep ? Tk.data() : nullptr);
        e += fk;
        if (son) {
            const std::size_t kk = static_cast<std::size_t>(k);
            const double* HA = Hk.data();
            const double* TA = Tk.data();
            if (sep) {
                for (int i = 0; i < ns; ++i) ak[static_cast<std::size_t>(i)] = sa[g.index(k, i)];
                kappa_local(ak.data(), nullptr, nullptr, Ha.data(), Ta.data());
                HA = Ha.data();
                TA = Ta.data();
            }
            for (int i = 0; i < ns; ++i) {
                const double ri = rho[g.index(k, i)];
                for (int j = 0; j < ns; ++j) {
                    const std::size_t ij = static_cast<std::size_t>(i * ns + j);
                    e += 0.5 * (ri * HA[ij] * u[ij][kk] - sk[static_cast<std::size_t>(i)] * HA[ij] * sk[static_cast<std::size_t>(j)]);
                    Bp[ij][kk] = 0.5 * ri * HA[ij];
                }
            }
            for (int l = 0; l < ns; ++l) {
                double ga = 0.0, gs = 0.0, gl = 0.0;
                for (int j = 0; j < ns; ++j) {
                    const std::size_t lj = static_cast<std::size_t>(l * ns + j);
                    ga += 0.5 * HA[lj] * u[lj][kk];
                    gs -= HA[lj] * sk[static_cast<std::size_t>(j)];
                }
                double& tgt = sep ? gl : gs;   // feWDA_S keeps its original summation order
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j) {
                        const double T = TA[static_cast<std::size_t>((i * ns + j) * ns + l)];
                        tgt += 0.5 * T * (rho[g.index(k, i)] * u[static_cast<std::size_t>(i * ns + j)][kk]
                                          - sk[static_cast<std::size_t>(i)] * sk[static_cast<std::size_t>(j)]);
                    }
                Ga[g.index(k, l)] = ga;
                Gs[g.index(k, l)] += gs;
                if (sep) GL[g.index(k, l)] = gl;
            }
        }
        for (int i = 0; i < ns; ++i)
            e += opt_.kappa_beta[static_cast<std::size_t>(i)] * gk[static_cast<std::size_t>(i)] * tk[static_cast<std::size_t>(i)];
        for (int j = 0; j < ns; ++j) {
            double a = gk[static_cast<std::size_t>(j)];
            for (int i = 0; i < ns; ++i)
                a += opt_.kappa_beta[static_cast<std::size_t>(i)] * Hk[static_cast<std::size_t>(i * ns + j)]
                   * tk[static_cast<std::size_t>(i)];
            Gs[g.index(k, j)] += a;
            Gt[g.index(k, j)] = opt_.kappa_beta[static_cast<std::size_t>(j)] * gk[static_cast<std::size_t>(j)];
        }
        m_local(mk.data(), &fm, gm.data(), nullptr);
        e += fm;
        for (int j = 0; j < ns; ++j) Gm[g.index(k, j)] = gm[static_cast<std::size_t>(j)];
    }
    Field tmp;
    apply_(opt_.kappa_radius, 0, opt_.kappa_cell, Gs, zb, grad);
    apply_(opt_.kappa_radius, 1, opt_.kappa_cell, Gt, zb, tmp);
    for (std::size_t q = 0; q < grad.size(); ++q) grad[q] += tmp[q];
    apply_(opt_.m_radius, 0, opt_.m_cell, Gm, zb, tmp);
    for (std::size_t q = 0; q < grad.size(); ++q) grad[q] += tmp[q];
    if (sep) {
        apply_(opt_.s_kappa_radius, 0, opt_.kappa_cell, GL, zb, tmp);
        for (std::size_t q = 0; q < grad.size(); ++q) grad[q] += tmp[q];
    }
    if (son) {
        std::vector<double> c(static_cast<std::size_t>(nc));
        for (int l = 0; l < ns; ++l) {
            double* gl = grad.data() + g.index(0, l);
            const double* al = Ga.data() + g.index(0, l);
            for (int k = 0; k < nc; ++k) gl[k] += al[k];
            for (int i = 0; i < ns; ++i) {
                s_apply_(s_hat(i, l), Bp[static_cast<std::size_t>(i * ns + l)].data(), c.data());
                for (int k = 0; k < nc; ++k) gl[k] += c[static_cast<std::size_t>(k)];
            }
        }
    }
    return e;
}

void FeWda2::hessian_vector(const Geometry& g, const Field& rho, const Field& v, const Boundary& b,
                            const Boundary& zb, Field& out) const {
    const int nc = g.n(), ns = ns_;
    const std::size_t nsz = static_cast<std::size_t>(ns);
    Field s, t, sm, ds, dt, dsm;
    apply_(opt_.kappa_radius, 0, opt_.kappa_cell, rho, b, s);
    apply_(opt_.kappa_radius, 1, opt_.kappa_cell, rho, b, t);
    apply_(opt_.m_radius, 0, opt_.m_cell, rho, b, sm);
    // v is a perturbation: it vanishes outside the grid
    apply_(opt_.kappa_radius, 0, opt_.kappa_cell, v, zb, ds);
    apply_(opt_.kappa_radius, 1, opt_.kappa_cell, v, zb, dt);
    apply_(opt_.m_radius, 0, opt_.m_cell, v, zb, dsm);
    Field A = g.make_field(ns, 0.0), C = g.make_field(ns, 0.0), Am = g.make_field(ns, 0.0);
    std::vector<double> sk(nsz), tk(nsz), mk(nsz), dsk(nsz), dtk(nsz), dmk(nsz), gk(nsz), Hk(nsz * nsz),
        Tk(nsz * nsz * nsz), Hm(nsz * nsz);
    const auto& bb = opt_.kappa_beta;
    // S channel (see value_gradient): u = S (*) rho, du = S (*) v; A2 direct, Bq convolved with S afterwards, the
    // s-derivative into A.  The fourth derivatives of f_k enter only along ds, contracted analytically
    // (kappa_fourth_along), so the product is linear in v and symmetric to rounding.
    // With options.s_kappa_radius the amplitude is kappa(a), a = W(L) (*) rho, da = W(L) (*) v; the part of the
    // product that is a derivative with respect to a goes into AL (convolved with W(L)), the rest as before.
    const bool son = s_channel_on();
    const bool sep = son && !opt_.s_kappa_radius.empty();
    std::vector<std::vector<double>> u, du, Bq;
    Field A2, sa, dsa, AL;
    std::vector<double> Qd(nsz * nsz * nsz), ak(nsz), dak(nsz), Ha(nsz * nsz), Ta(nsz * nsz * nsz);
    if (son) {
        s_convolve(g, rho, u);
        s_convolve(g, v, du);
        Bq.assign(nsz * nsz, std::vector<double>(static_cast<std::size_t>(nc), 0.0));
        A2 = g.make_field(ns, 0.0);
    }
    if (sep) {
        apply_(opt_.s_kappa_radius, 0, opt_.kappa_cell, rho, b, sa);
        apply_(opt_.s_kappa_radius, 0, opt_.kappa_cell, v, zb, dsa);
        AL = g.make_field(ns, 0.0);
    }
    for (int k = 0; k < nc; ++k) {
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = g.index(k, i), ii = static_cast<std::size_t>(i);
            sk[ii] = s[q]; tk[ii] = t[q]; mk[ii] = sm[q];
            dsk[ii] = ds[q]; dtk[ii] = dt[q]; dmk[ii] = dsm[q];
        }
        kappa_local(sk.data(), nullptr, gk.data(), Hk.data(), Tk.data());
        if (son) {
            const std::size_t kk = static_cast<std::size_t>(k);
            // amplitude point and its variation: (s, ds) for feWDA_S, (a, da) with s_kappa_radius
            const double* HA = Hk.data();
            const double* TA = Tk.data();
            const double* dA = dsk.data();
            if (sep) {
                for (int i = 0; i < ns; ++i) {
                    ak[static_cast<std::size_t>(i)] = sa[g.index(k, i)];
                    dak[static_cast<std::size_t>(i)] = dsa[g.index(k, i)];
                }
                kappa_local(ak.data(), nullptr, nullptr, Ha.data(), Ta.data());
                kappa_fourth_along(ak.data(), dak.data(), Qd.data());
                HA = Ha.data();
                TA = Ta.data();
                dA = dak.data();
            } else {
                kappa_fourth_along(sk.data(), dsk.data(), Qd.data());
            }
            auto T3 = [&](int a, int b2, int c2) { return TA[static_cast<std::size_t>((a * ns + b2) * ns + c2)]; };
            auto Q3 = [&](int a, int b2, int c2) { return Qd[static_cast<std::size_t>((a * ns + b2) * ns + c2)]; };
            for (int i = 0; i < ns; ++i) {
                const double ri = rho[g.index(k, i)], vi = v[g.index(k, i)];
                for (int l = 0; l < ns; ++l) {
                    double Tda = 0.0;
                    for (int m = 0; m < ns; ++m) Tda += T3(i, l, m) * dA[m];
                    Bq[static_cast<std::size_t>(i * ns + l)][kk] = 0.5 * (vi * HA[static_cast<std::size_t>(i * ns + l)] + ri * Tda);
                }
            }
            for (int l = 0; !sep && l < ns; ++l) {   // feWDA_S: the original loop, unchanged summation order
                double a2 = 0.0, dg = 0.0;
                for (int j = 0; j < ns; ++j) {
                    const std::size_t lj = static_cast<std::size_t>(l * ns + j);
                    double Tds = 0.0;
                    for (int m = 0; m < ns; ++m) Tds += T3(l, j, m) * dsk[static_cast<std::size_t>(m)];
                    a2 += 0.5 * (Tds * u[lj][kk] + HA[lj] * du[lj][kk]);
                    dg -= HA[lj] * dsk[static_cast<std::size_t>(j)];
                    for (int n = 0; n < ns; ++n)
                        dg -= 2.0 * T3(l, j, n) * sk[static_cast<std::size_t>(j)] * dsk[static_cast<std::size_t>(n)];
                }
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j) {
                        const std::size_t ij = static_cast<std::size_t>(i * ns + j);
                        const double ri = rho[g.index(k, i)], vi = v[g.index(k, i)];
                        dg += 0.5 * (vi * T3(i, j, l) * u[ij][kk] + ri * T3(i, j, l) * du[ij][kk]
                                     + ri * u[ij][kk] * Q3(i, j, l)
                                     - sk[static_cast<std::size_t>(i)] * sk[static_cast<std::size_t>(j)] * Q3(i, j, l));
                    }
                A2[g.index(k, l)] = a2;
                A[g.index(k, l)] += dg;
            }
            for (int l = 0; sep && l < ns; ++l) {
                double a2 = 0.0, dg = 0.0, dl = 0.0;
                for (int j = 0; j < ns; ++j) {
                    const std::size_t lj = static_cast<std::size_t>(l * ns + j);
                    double Tda = 0.0;
                    for (int m = 0; m < ns; ++m) Tda += T3(l, j, m) * dA[m];
                    a2 += 0.5 * (Tda * u[lj][kk] + HA[lj] * du[lj][kk]);
                    // d/ds of -Sum_j kappa_lj s_j: through s directly and through kappa's argument
                    dg -= HA[lj] * dsk[static_cast<std::size_t>(j)] + Tda * sk[static_cast<std::size_t>(j)];
                }
                // d/d(argument) of 1/2 Sum_ij kappa_ij D_ij: D's variation and kappa's
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j) {
                        const std::size_t ij = static_cast<std::size_t>(i * ns + j);
                        const double ri = rho[g.index(k, i)], vi = v[g.index(k, i)];
                        dl += 0.5 * (vi * T3(i, j, l) * u[ij][kk] + ri * T3(i, j, l) * du[ij][kk]
                                     + ri * u[ij][kk] * Q3(i, j, l)
                                     - sk[static_cast<std::size_t>(i)] * sk[static_cast<std::size_t>(j)] * Q3(i, j, l))
                            - T3(i, j, l) * dsk[static_cast<std::size_t>(i)] * sk[static_cast<std::size_t>(j)];
                    }
                A2[g.index(k, l)] = a2;
                A[g.index(k, l)] += dg;
                AL[g.index(k, l)] = dl;
            }
        }
        for (int j = 0; j < ns; ++j) {
            double a = 0.0, c = 0.0;
            for (int l = 0; l < ns; ++l) {
                double hjl = Hk[static_cast<std::size_t>(j * ns + l)];
                c += hjl * dsk[static_cast<std::size_t>(l)];
                for (int i = 0; i < ns; ++i)
                    hjl += bb[static_cast<std::size_t>(i)] * tk[static_cast<std::size_t>(i)]
                         * Tk[static_cast<std::size_t>((i * ns + j) * ns + l)];
                a += hjl * dsk[static_cast<std::size_t>(l)];
            }
            for (int i = 0; i < ns; ++i)
                a += bb[static_cast<std::size_t>(i)] * Hk[static_cast<std::size_t>(i * ns + j)] * dtk[static_cast<std::size_t>(i)];
            A[g.index(k, j)] += a;
            C[g.index(k, j)] = bb[static_cast<std::size_t>(j)] * c;
        }
        m_local(mk.data(), nullptr, nullptr, Hm.data());
        for (int j = 0; j < ns; ++j) {
            double a = 0.0;
            for (int l = 0; l < ns; ++l) a += Hm[static_cast<std::size_t>(j * ns + l)] * dmk[static_cast<std::size_t>(l)];
            Am[g.index(k, j)] = a;
        }
    }
    Field tmp;
    apply_(opt_.kappa_radius, 0, opt_.kappa_cell, A, zb, out);
    apply_(opt_.kappa_radius, 1, opt_.kappa_cell, C, zb, tmp);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    apply_(opt_.m_radius, 0, opt_.m_cell, Am, zb, tmp);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    if (sep) {
        apply_(opt_.s_kappa_radius, 0, opt_.kappa_cell, AL, zb, tmp);
        for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    }
    if (son) {
        std::vector<double> c(static_cast<std::size_t>(nc));
        for (int l = 0; l < ns; ++l) {
            double* ol = out.data() + g.index(0, l);
            const double* al = A2.data() + g.index(0, l);
            for (int k = 0; k < nc; ++k) ol[k] += al[k];
            for (int i = 0; i < ns; ++i) {
                s_apply_(s_hat(i, l), Bq[static_cast<std::size_t>(i * ns + l)].data(), c.data());
                for (int k = 0; k < nc; ++k) ol[k] += c[static_cast<std::size_t>(k)];
            }
        }
    }
}

}  // namespace cdft
