#include "fmsa_one_fluid_bulk_model.hpp"

#include "FMSA_YK_free_energy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;
/// Nodes of the diameter spline.  delta(beta eps) is a closed form, so this axis is
/// free: fine enough that the spline is the rule to rounding, and its derivatives
/// are then the rule's.
constexpr int kDeltaNodes = 257;

/// The pure hard-sphere free energy per particle of an FMT flavour, with two
/// derivatives.  From the bulk limit Phi = -n0 ln(1-n3) + n1 n2 A(n3) + n2^3 phi(n3)
/// at one species: n1 n2 / N = 3 eta and n2^3 / N = 36 pi eta^2.
struct PureHs { double a, d1, d2; };
PureHs pure_hs(double eta, FmtFlavour flavour) {
    const AuxResult2 x = fmt_aux2(eta, flavour);
    const double v = 1.0 - eta;
    PureHs r;
    r.a  = -std::log1p(-eta) + 3.0 * eta * x.A + 36.0 * kPi * eta * eta * x.phi;
    r.d1 = 1.0 / v + 3.0 * x.A + 3.0 * eta * x.dA
         + 72.0 * kPi * eta * x.phi + 36.0 * kPi * eta * eta * x.dphi;
    r.d2 = 1.0 / (v * v) + 6.0 * x.dA + 3.0 * eta * x.ddA
         + 72.0 * kPi * x.phi + 144.0 * kPi * eta * x.dphi
         + 36.0 * kPi * eta * eta * x.ddphi;
    return r;
}

/// d_BH / sigma at beta eps, from the model's own rule and nothing else.
double delta_rule(double beta_eps) {
    Matrix one(1, 1);
    one(0, 0) = 1.0;
    return FMSA_YK_dp::bh_diameters(one, one, beta_eps)(0, 0);
}
}  // namespace

FmsaOneFluidBulkModel::FmsaOneFluidBulkModel(FMSA_YK_dp mixture, TailInside inside,
                                             HardSpheres hard_spheres)
    : mix_(std::move(mixture), inside, TailRoute::kEnergy), hs_(hard_spheres) {
    const FMSA_YK_dp& f = mix_.model();
    // The reduced form F(rho*, beta eps) exists because the model's diameter and
    // its Yukawa map both scale with sigma and eps alone.  Each of these inputs
    // breaks that, and a one fluid built anyway would be a different model from
    // the mixture it is compared with.
    if (f.input_type != InputType::kLJ)
        throw std::invalid_argument(
            "FmsaOneFluidBulkModel: the mixture was built on hard-core (kBH) input; the "
            "one-fluid rule is defined on LJ sigma and eps");
    if (!f.z_input.empty() || !f.k_input.empty())
        throw std::invalid_argument(
            "FmsaOneFluidBulkModel: the mixture carries a hand-given Yukawa set; the one "
            "fluid needs the model's own LJ map, which scales with sigma and eps");
    if (!f.d_pure_input.empty())
        throw std::invalid_argument(
            "FmsaOneFluidBulkModel: the mixture's diameters are pinned; the one fluid's "
            "diameter is the model's rule at the one-fluid temperature, and a pinned set "
            "has no value there");

    ns_ = f.n_species;
    a_.assign(static_cast<std::size_t>(ns_) * ns_, 0.0);
    c_ = a_;
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const double s = f.sig_mix(i, j);
            const std::size_t q = static_cast<std::size_t>(i) * ns_ + j;
            a_[q] = s * s * s;
            c_[q] = a_[q] * f.beta * f.eps_mix(i, j);
        }
}

void FmsaOneFluidBulkModel::set_table_nodes(int n_rho, int n_beta) {
    if (n_rho < 4 || n_beta < 4)
        throw std::invalid_argument(
            "FmsaOneFluidBulkModel: a cubic spline needs at least 4 nodes per axis");
    n_u_ = n_rho;
    n_b_ = n_beta;
    table_done_ = false;
}

void FmsaOneFluidBulkModel::set_table_eta(double eta) {
    if (!(eta > 0.0) || !(eta < 1.0))
        throw std::invalid_argument(
            "FmsaOneFluidBulkModel: the table's packing fraction must lie in (0, 1)");
    eta_table_ = eta;
    table_done_ = false;
}

double FmsaOneFluidBulkModel::reduced_tail_direct(double rho_star, double beta_eps) const {
    // F is O(rho*^2): the empty fluid is 0 exactly, and the model would be asked
    // to build propagators for a medium that is not there.
    if (!(rho_star > 1e-10)) return 0.0;
    const FMSA_YK_dp& f = mix_.model();
    const FMSA_YK_dp pure(Vector{1.0}, Vector{1.0}, Vector{1.0}, rho_star, 1.0 / beta_eps,
                          f.n_tails, Vector{}, Vector{}, InputType::kLJ, Vector{},
                          f.hs_fmt, false);
    const FMSAFreeEnergy fe(pure);
    return fe.betaf_outcore()
         + (core_ == TailCore::kPureYukawa ? 0.0 : fe.betaf_incore_lj());
}

void FmsaOneFluidBulkModel::build_table() const {
    if (table_done_) return;
    const FMSA_YK_dp& f = mix_.model();

    // beta eps_x is a positively weighted mean of the pair values, so a physical
    // composition stays between the smallest and the largest of them.  The
    // margin keeps that interval off the not-a-knot ends; a single species has
    // no interval at all and gets the margin alone.
    double b_min = std::numeric_limits<double>::infinity(), b_max = 0.0;
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const double b = f.beta * f.eps_mix(i, j);
            b_min = std::min(b_min, b);
            b_max = std::max(b_max, b);
        }
    const double pad = std::max(0.05 * (b_max - b_min), 0.02 * b_max);
    // A wide energy contrast must not extend the pure-fluid table into
    // negative beta*epsilon. Keep a positive margin below the smallest pair.
    const double next_lo = b_min - std::min(pad, 0.5 * b_min);
    const double next_hi = b_max + pad;
    TensorCubicSpline next_delta, next_table;

    {
        std::vector<double> v(static_cast<std::size_t>(kDeltaNodes));
        for (int q = 0; q < kDeltaNodes; ++q)
            v[static_cast<std::size_t>(q)] =
                delta_rule(next_lo + (next_hi - next_lo) * q / (kDeltaNodes - 1));
        next_delta.build({kDeltaNodes}, {next_lo}, {next_hi}, v);
    }

    // The diameter grows as the fluid cools, so the densest corner in eta is
    // (rho*_max, beta eps_hi); the table reaches eta_table_ there and a little
    // less everywhere else.
    const double d_hi = delta_rule(next_hi);
    const double next_max = eta_table_ / ((kPi / 6.0) * d_hi * d_hi * d_hi);

    std::vector<double> values(static_cast<std::size_t>(n_u_) * n_b_, 0.0);
    for (int q = 0; q < n_b_; ++q) {
        const double b = next_lo + (next_hi - next_lo) * q / (n_b_ - 1);
        for (int p = 1; p < n_u_; ++p) {      // p = 0 is the empty fluid: exactly 0
            const double v = reduced_tail_direct(next_max * p / (n_u_ - 1), b);
            if (!std::isfinite(v))
                throw std::runtime_error(
                    "FmsaOneFluidBulkModel: the pure fluid's tail free energy is not "
                    "finite at a table node -- a hole in the table would be a silent "
                    "error in every state that reads it");
            values[static_cast<std::size_t>(p) * n_b_ + q] = v;
        }
    }
    // Axis 0 (rho*) clamped to zero slope on its low face, at every temperature;
    // axis 1 keeps not-a-knot.
    next_table.build({n_u_, n_b_}, {0.0, next_lo}, {next_max, next_hi}, values,
                 {std::vector<double>(static_cast<std::size_t>(n_b_), 0.0), {}});
    // Publish only complete tables. A throwing allocation/solve leaves the
    // requested configuration dirty, so the next public query retries it.
    static_assert(std::is_nothrow_move_assignable<TensorCubicSpline>::value,
                  "one-fluid table publication must not throw");
    delta_ = std::move(next_delta);
    table_ = std::move(next_table);
    b_lo_ = next_lo;
    b_hi_ = next_hi;
    u_max_ = next_max;
    table_done_ = true;
}

FmsaOneFluidBulkModel::OneFluid FmsaOneFluidBulkModel::one_fluid(const double* rho) const {
    OneFluid o;
    double N = 0.0, S = 0.0, E = 0.0;
    for (int i = 0; i < ns_; ++i) {
        N += rho[i];
        for (int j = 0; j < ns_; ++j) {
            const std::size_t q = static_cast<std::size_t>(i) * ns_ + j;
            S += rho[i] * rho[j] * a_[q];
            E += rho[i] * rho[j] * c_[q];
        }
    }
    if (!(N > 0.0) || !(S > 0.0) || !(E > 0.0)) return o;
    o.sigma3 = S / (N * N);
    o.beta_eps = E / S;
    o.rho_star = S / N;
    const double d = delta_rule(o.beta_eps);
    o.eta = (kPi / 6.0) * o.rho_star * d * d * d;
    return o;
}

double FmsaOneFluidBulkModel::eval(const double* rho, double* grad, double* hess) const {
    build_table();
    const std::size_t n = static_cast<std::size_t>(ns_);
    if (grad) std::fill(grad, grad + n, 0.0);
    if (hess) std::fill(hess, hess + n * n, 0.0);

    // N = Sum rho_i,  S = SumSum rho_i rho_j sigma_ij^3,  E = the same weighted by
    // beta eps_ij;  P_k = dS/drho_k / 2,  Q_k = dE/drho_k / 2.
    double N = 0.0, S = 0.0, E = 0.0;
    std::vector<double> P(n, 0.0), Q(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        N += rho[i];
        for (std::size_t j = 0; j < n; ++j) {
            P[i] += a_[i * n + j] * rho[j];
            Q[i] += c_[i * n + j] * rho[j];
        }
        S += rho[i] * P[i];
        E += rho[i] * Q[i];
    }
    // In a cell the mask has emptied, rhobar is FFT round-off of either sign and
    // the "composition" maps to a one fluid that does not exist.  There is no
    // fluid there to have a free energy -- the same reading, and the same three
    // tests, as LjOutMsaTail::beta_f_tail.
    if (!(N > 0.0) || !(S > 0.0) || !(E > 0.0)) return 0.0;

    // The map: rho* = u = S/N, beta eps_x = b = E/S, and 1/sigma_x^3 = g = N^2/S,
    // so that the free energy density is g F(u, b).
    const double u = S / N, b = E / S, g = N * N / S;
    peak_u_ = std::max(peak_u_, u);

    const double x[2] = {u, b};
    double Fg[2] = {0.0, 0.0}, Fh[4] = {0.0, 0.0, 0.0, 0.0};
    double F;
    const double first_step = u_max_ / (n_u_ - 1);
    if (u < first_step) {
        // On the first density interval, F(0,b)=F_u(0,b)=0 exactly.
        // Thus F(t,b)=t^2(A(b)+t B(b)), t=u/h. Recover A and B
        // from the same cubic at h/2 and h, rather than subtracting
        // B-spline terms of O(h^2) to obtain an O(u^2) value. The latter's
        // constant rounding residue is amplified by O(1/N^2) in the
        // composition Hessian. This is the same ordinary cubic, including
        // its b derivatives, throughout the first interval.
        const double half[2] = {0.5 * first_step, b}, full[2] = {first_step, b};
        double gh[2], gf[2], hh[4], hf[4];
        const double fh = table_.eval(half, gh, hh), ff = table_.eval(full, gf, hf);
        const double a = 8.0 * fh - ff, bb = 2.0 * ff - 8.0 * fh;
        const double ab = 8.0 * gh[1] - gf[1], bbb = 2.0 * gf[1] - 8.0 * gh[1];
        const double abb = 8.0 * hh[3] - hf[3], bbbb = 2.0 * hf[3] - 8.0 * hh[3];
        const double t = u / first_step;
        F = t * t * (a + t * bb);
        Fg[0] = (t / first_step) * (2.0 * a + 3.0 * t * bb);
        Fg[1] = t * t * (ab + t * bbb);
        Fh[0] = (2.0 * a + 6.0 * t * bb) / (first_step * first_step);
        Fh[1] = Fh[2] = (t / first_step) * (2.0 * ab + 3.0 * t * bbb);
        Fh[3] = t * t * (abb + t * bbbb);
    } else {
        F = table_.eval(x, Fg, Fh);
    }

    if (hs_ == HardSpheres::kOneFluid) {
        // The pure hard spheres, H(u, b) = u a(eta), eta = (pi/6) u delta(b)^3.
        double d1 = 0.0, d2 = 0.0;
        const double d = delta_.eval(&b, &d1, &d2);
        const double c0 = kPi / 6.0;
        const double eta = c0 * u * d * d * d;
        const PureHs h = pure_hs(eta, *mix_.hs_reference());
        const double eu = c0 * d * d * d;
        const double eb = 3.0 * c0 * u * d * d * d1;
        const double eub = 3.0 * c0 * d * d * d1;
        const double ebb = c0 * u * (6.0 * d * d1 * d1 + 3.0 * d * d * d2);
        F     += u * h.a;
        Fg[0] += h.a + u * h.d1 * eu;
        Fg[1] += u * h.d1 * eb;
        Fh[0] += 2.0 * h.d1 * eu + u * h.d2 * eu * eu;
        const double hub = h.d1 * eb + u * (h.d2 * eu * eb + h.d1 * eub);
        Fh[1] += hub;
        Fh[2] += hub;
        Fh[3] += u * (h.d2 * eb * eb + h.d1 * ebb);
    }

    double value = g * F;
    if (grad || hess) {
        //   u_k = (2 P_k - u)/N      b_k = 2 (Q_k - b P_k)/S      g_k = 2 (N - g P_k)/S
        std::vector<double> uk(n), bk(n), gk(n), D(n);
        for (std::size_t k = 0; k < n; ++k) {
            uk[k] = (2.0 * P[k] - u) / N;
            bk[k] = 2.0 * (Q[k] - b * P[k]) / S;
            gk[k] = 2.0 * (N - g * P[k]) / S;
            D[k]  = Fg[0] * uk[k] + Fg[1] * bk[k];
            if (grad) grad[k] = gk[k] * F + g * D[k];
        }
        // Upper triangle, mirrored: the seam asks for an exactly symmetric Hessian,
        // and the two orders of the same sum differ in the last bit.
        if (hess)
            for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = k; l < n; ++l) {
                    //   u_kl = (2 a_kl - u_k - u_l)/N
                    //   b_kl = 2 (c_kl - b a_kl - b_l P_k - b_k P_l)/S
                    //   g_kl = 2 (1 - g a_kl - g_l P_k - g_k P_l)/S
                    const double akl = a_[k * n + l], ckl = c_[k * n + l];
                    const double ukl = (2.0 * akl - uk[k] - uk[l]) / N;
                    const double bkl = 2.0 * (ckl - b * akl - bk[l] * P[k] - bk[k] * P[l]) / S;
                    const double gkl = 2.0 * (1.0 - g * akl - gk[l] * P[k] - gk[k] * P[l]) / S;
                    hess[k * n + l] = hess[l * n + k] =
                        gkl * F + gk[k] * D[l] + gk[l] * D[k]
                        + g * (Fh[0] * uk[k] * uk[l]
                               + Fh[1] * (uk[k] * bk[l] + uk[l] * bk[k])
                               + Fh[3] * bk[k] * bk[l]
                               + Fg[0] * ukl + Fg[1] * bkl);
                }
    }

    if (hs_ == HardSpheres::kOneFluid) {
        // ...minus the mixture's hard spheres, which the functional supplies
        // itself through FMT -- the bulk weight moments {1, R, 4 pi R^2, 4 pi R^3/3}.
        NAlpha nb;
        std::vector<double> w(4 * n);
        for (std::size_t i = 0; i < n; ++i) {
            const double R = 0.5 * mix_.hs_diameter(static_cast<int>(i));
            w[4 * i + 0] = 1.0;
            w[4 * i + 1] = R;
            w[4 * i + 2] = 4.0 * kPi * R * R;
            w[4 * i + 3] = (4.0 * kPi / 3.0) * R * R * R;
            nb.n0 += rho[i] * w[4 * i + 0];
            nb.n1 += rho[i] * w[4 * i + 1];
            nb.n2 += rho[i] * w[4 * i + 2];
            nb.n3 += rho[i] * w[4 * i + 3];
        }
        const FmtFlavour flavour = *mix_.hs_reference();
        const PhiResult ph = phi_fmt(nb, flavour);
        value -= ph.phi;
        if (grad)
            for (std::size_t k = 0; k < n; ++k)
                for (int al = 0; al < 4; ++al)
                    grad[k] -= ph.d[static_cast<std::size_t>(al)] * w[4 * k + al];
        if (hess) {
            const PhiHessian H = phi_fmt_hessian(nb, flavour);
            for (std::size_t k = 0; k < n; ++k)
                for (std::size_t l = k; l < n; ++l) {
                    double acc = 0.0;
                    for (int al = 0; al < 4; ++al)
                        for (int be = 0; be < 4; ++be)
                            acc += w[4 * k + al] * H.h[al][be] * w[4 * l + be];
                    hess[k * n + l] -= acc;
                    if (l != k) hess[l * n + k] = hess[k * n + l];
                }
        }
    }
    return value;
}

std::optional<double> FmsaOneFluidBulkModel::beta_f_tail(const double* rho) const {
    return eval(rho, nullptr, nullptr);
}

bool FmsaOneFluidBulkModel::beta_f_tail_grad(const double* rho, double* grad) const {
    eval(rho, grad, nullptr);
    return true;
}

bool FmsaOneFluidBulkModel::beta_f_tail_hess(const double* rho, double* hess) const {
    eval(rho, nullptr, hess);
    return true;
}

double FmsaOneFluidBulkModel::tail_free_energy_direct(const double* rho) const {
    const OneFluid o = one_fluid(rho);
    if (!(o.sigma3 > 0.0)) return 0.0;
    double N = 0.0;
    for (int i = 0; i < ns_; ++i) N += rho[i];
    double value = reduced_tail_direct(o.rho_star, o.beta_eps) / o.sigma3;
    if (hs_ == HardSpheres::kOneFluid) {
        const FmtFlavour flavour = *mix_.hs_reference();
        value += N * pure_hs(o.eta, flavour).a;
        NAlpha nb;
        for (int i = 0; i < ns_; ++i) {
            const double R = 0.5 * mix_.hs_diameter(i);
            nb.n0 += rho[i];
            nb.n1 += rho[i] * R;
            nb.n2 += rho[i] * 4.0 * kPi * R * R;
            nb.n3 += rho[i] * (4.0 * kPi / 3.0) * R * R * R;
        }
        value -= phi_fmt(nb, flavour).phi;
    }
    return value;
}

double FmsaOneFluidBulkModel::measure_table_error() const {
    build_table();
    double worst = 0.0, scale = 0.0;
    for (int p = 0; p + 1 < n_u_; ++p)
        for (int q = 0; q + 1 < n_b_; ++q) {
            const double x[2] = {u_max_ * (p + 0.5) / (n_u_ - 1),
                                 b_lo_ + (b_hi_ - b_lo_) * (q + 0.5) / (n_b_ - 1)};
            const double exact = reduced_tail_direct(x[0], x[1]);
            worst = std::max(worst, std::fabs(table_.value(x) - exact));
            scale = std::max(scale, std::fabs(exact));
        }
    return scale > 0.0 ? worst / scale : worst;
}

}  // namespace cdft
