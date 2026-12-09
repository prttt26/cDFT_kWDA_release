#include "cdft/lj_outmsa.hpp"

#include "cdft/fmt.hpp"

#include <cmath>
#include <stdexcept>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Gauss-Legendre on [a,b].  Newton on P_n with the Abramowitz-Stegun guess; an
// n-point rule is exact for degree < 2n, so on the smooth Boltzmann integrand
// below a few dozen nodes reach machine precision.
template <typename F>
double integrate(F&& f, double a, double b, int n) {
    if (!(b > a)) return 0.0;
    double s = 0.0;
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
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
        const double w = 2.0 / ((1.0 - z * z) * pp * pp);
        s += w * f(c - h * z);
    }
    return h * s;
}

}  // namespace

LjOutMsaTail::LjOutMsaTail(std::vector<double> sigma,
                     std::vector<double> eps_over_kT,
                     std::vector<double> rho_bulk,
                     Split split, double r_cut, TailTruncation truncation,
                     std::optional<FmtFlavour> mbwr_reference)
    : sigma_(std::move(sigma)),
      eps_(std::move(eps_over_kT)),
      rho_(std::move(rho_bulk)),
      split_(split), r_cut_(r_cut), trunc_(truncation),
      mbwr_ref_(mbwr_reference) {
    if (sigma_.size() != eps_.size() || sigma_.size() != rho_.size())
        throw std::invalid_argument(
            "LjOutMsaTail: sigma, eps_over_kT and rho_bulk must have equal length");
    if (sigma_.empty())
        throw std::invalid_argument("LjOutMsaTail: at least one species is required");

    d_.resize(sigma_.size());
    for (std::size_t i = 0; i < sigma_.size(); ++i)
        d_[i] = bh_diameter_quadrature(static_cast<int>(i));
}

double LjOutMsaTail::sigma_ij(int i, int j) const {
    return 0.5 * (sigma_[static_cast<std::size_t>(i)] + sigma_[static_cast<std::size_t>(j)]);
}

double LjOutMsaTail::eps_ij(int i, int j) const {
    return std::sqrt(eps_[static_cast<std::size_t>(i)] * eps_[static_cast<std::size_t>(j)]);
}

double LjOutMsaTail::r_split(int i, int j) const {
    const double s = sigma_ij(i, j);
    return (split_ == Split::kWCA) ? std::pow(2.0, 1.0 / 6.0) * s : s;
}

double LjOutMsaTail::beta_u_lj(int i, int j, double r) const {
    const double s = sigma_ij(i, j) / r;
    const double s6 = s * s * s * s * s * s;
    return 4.0 * eps_ij(i, j) * (s6 * s6 - s6);
}

double LjOutMsaTail::beta_u_tail(int i, int j, double r) const {
    if (r >= r_cut_) return 0.0;
    const double rs = r_split(i, j);
    if (r > rs) {
        const double u = beta_u_lj(i, j, r);
        // Truncated and shifted: subtracting u(r_cut) makes the potential
        // continuous at the cutoff instead of stepping to zero.
        return (trunc_ == TailTruncation::kShifted)
             ? u - beta_u_lj(i, j, r_cut_) : u;
    }
    // Inside the split radius the perturbation is the constant well depth for
    // WCA, and identically zero for BH (there u_LJ belongs wholly to the
    // reference).  This is the whole content of the split convention -- a
    // convention, not a potential, so the shift does NOT reach it.
    return (split_ == Split::kWCA) ? -eps_ij(i, j) : 0.0;
}

std::pair<double, double> LjOutMsaTail::lrc_split(int i, int j) const {
    // BOTH pieces are lifted from beta_u_tail_integral, where they appear with
    // the opposite sign.  Written once and read from there so the correction
    // cannot drift from the potential it is correcting -- if the truncation
    // convention changes, this follows it or the build stops compiling.
    const double e = eps_ij(i, j), s = sigma_ij(i, j);
    const double c = r_cut_, c3 = c * c * c, c9 = c3 * c3 * c3;
    const double s3 = s * s * s, s6 = s3 * s3, s12 = s6 * s6;
    const double a = r_split(i, j), a3 = a * a * a;
    if (c <= a) {
        // The missing unshifted tail starts in the constant split core,
        // rather than in the LJ annulus. There is no shifted shell here.
        const double a9 = a3 * a3 * a3;
        double outside = 16.0 * kPi * e * (s12 / (9.0 * a9) - s6 / (3.0 * a3));
        if (split_ == Split::kWCA) outside -= (4.0 * kPi * e / 3.0) * (a3 - c3);
        return {outside, 0.0};
    }
    const double beyond = 16.0 * kPi * e * (s12 / (9.0 * c9) - s6 / (3.0 * c3));
    const double shift = (trunc_ == TailTruncation::kShifted)
                       ? beta_u_lj(i, j, c) * (4.0 * kPi / 3.0) * (c3 - a3)
                       : 0.0;
    return {beyond, shift};
}

double LjOutMsaTail::lrc_moment(int i, int j) const {
    const auto p = lrc_split(i, j);
    return p.first + p.second;
}

double LjOutMsaTail::beta_u_tail_integral(int i, int j) const {
    // 4 pi Int_0^inf r^2 beta_u_tail dr, in closed form.
    //
    // Outer part, for any split radius a:
    //   4 pi Int_a^inf r^2 * 4 eps (sigma^12 r^-12 - sigma^6 r^-6) dr
    //     = 16 pi eps [ sigma^12/(9 a^9) - sigma^6/(3 a^3) ]
    // Inner part (WCA only): 4 pi Int_0^a r^2 (-eps) dr = -4 pi eps a^3/3.
    const double e = eps_ij(i, j);
    const double s = sigma_ij(i, j);
    const double a = r_split(i, j);
    if (r_cut_ <= a) {
        // beta_u_tail truncates before (or at) the split. Integrating an LJ
        // annulus with reversed limits would disagree with that potential.
        return split_ == Split::kWCA ? -4.0 * kPi * e * r_cut_ * r_cut_ * r_cut_ / 3.0 : 0.0;
    }
    const double s3 = s * s * s, a3 = a * a * a;
    const double s6 = s3 * s3, s12 = s6 * s6;
    const double a9 = a3 * a3 * a3;

    // Outer part now runs only to r_cut, so subtract the beyond-cutoff tail.
    const double c = r_cut_, c3 = c * c * c, c9 = c3 * c3 * c3;
    double out = 16.0 * kPi * e * (s12 / (9.0 * a9) - s6 / (3.0 * a3))
               - 16.0 * kPi * e * (s12 / (9.0 * c9) - s6 / (3.0 * c3));
    if (split_ == Split::kWCA) out += -4.0 * kPi * e * a3 / 3.0;

    // The shift, over the shell [r_split, r_cut] where it is applied.
    if (trunc_ == TailTruncation::kShifted)
        out -= beta_u_lj(i, j, c) * (4.0 * kPi / 3.0) * (c3 - a3);
    return out;
}

double LjOutMsaTail::bh_diameter_quadrature(int i) const {
    // d = Int_0^{r_split} [1 - exp(-beta u_0(r))] dr, with u_0 the reference
    // (repulsive) part of the split:
    //   WCA: u_0 = u_LJ + eps  on r < r_min
    //   BH : u_0 = u_LJ        on r < sigma
    //
    // Computed here rather than taken from a fitted correlation, so that the
    // engine's FMT weights and anything else that asks for a diameter get the
    // same number by construction.  The integrand rises from 0 to 1 over a
    // narrow region; it is smooth, so a high-order rule on a few panels is
    // ample, and the test compares against a much finer independent rule.
    const double a = r_split(i, i);
    const double e = eps_[static_cast<std::size_t>(i)];

    auto integrand = [&](double r) {
        if (r <= 0.0) return 1.0;
        const double u = beta_u_lj(i, i, r) + (split_ == Split::kWCA ? e : 0.0);
        if (u > 700.0) return 1.0;          // exp underflows; the answer is 1
        return 1.0 - std::exp(-u);
    };

    // Panelled: the integrand is ~1 until r approaches the split radius and
    // then turns over quickly, so uniform panels beat one high-order rule.
    const int panels = 64, order = 32;
    double tot = 0.0;
    for (int p = 0; p < panels; ++p)
        tot += integrate(integrand, a * p / panels, a * (p + 1) / panels, order);
    return tot;
}



// ══════════════════════════════════════════════════════════════════════════
//  The MBWR equation of state
// ══════════════════════════════════════════════════════════════════════════

void LjOutMsaTail::one_fluid(const double* rho, double* sigma3_x,
                             double* eps_x) const {
    // van der Waals one fluid, exactly the prototype's LJ::baex:
    //   sigma_x^3 = Sum_ij x_i x_j sigma_ij^3
    //   eps_x     = Sum_ij x_i x_j sigma_ij^3 eps_ij / sigma_x^3
    const int ns = n_species();
    double tot = 0.0;
    for (int i = 0; i < ns; ++i) tot += rho[i];
    if (!(tot > 0.0)) { *sigma3_x = 0.0; *eps_x = 0.0; return; }

    double s3 = 0.0, se = 0.0;
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            const double sij = sigma_ij(i, j);
            // Normalize before forming quadratic products: rho_i*rho_j can
            // underflow even though both one-fluid parameters are order one.
            const double v = (rho[i] / tot) * (rho[j] / tot) * sij * sij * sij;
            s3 += v;
            se += v * eps_ij(i, j);
        }
    *sigma3_x = s3;
    *eps_x = (s3 > 0.0) ? se / s3 : 0.0;
}

std::optional<double> LjOutMsaTail::beta_f_tail(const double* rho) const {
    if (!mbwr_ref_) return std::nullopt;
    const int ns = n_species();
    double tot = 0.0;
    for (int i = 0; i < ns; ++i) tot += rho[i];
    if (!(tot > 0.0)) return 0.0;

    double s3x = 0.0, ex = 0.0;
    one_fluid(rho, &s3x, &ex);
    // In a cell the mask has emptied, rhobar is FFT round-off of EITHER sign,
    // and a composition like (+3e-25, -2e-25) has a positive total while the
    // one-fluid eps_x comes out negative -- which the correlation cannot be
    // asked about.  There is no fluid there to have a free energy, so this is 0
    // rather than an error: being stricter than the rest of the engine about
    // arithmetic noise is a bug, not a safety net.  (Same lesson as
    // FmtScalarCoeffs, which refused n3 ~ -1e-20 and broke the wall problem.)
    if (!(s3x > 0.0) || !(ex > 0.0)) return 0.0;
    // eps_ here is already beta*eps, so eps_x IS beta*eps_x and T*_x = 1/eps_x.
    const LjMbwr eos(1.0 / ex);
    // beta A_ex/N -> per volume, then take off the hard-sphere half, which FMT
    // supplies.  The reference must be the flavour the functional will use --
    // hs_reference() makes the Functional refuse any other.
    const double f_total = tot * eos.beta_a_ex(tot * s3x);

    NAlpha nb;
    for (int i = 0; i < ns; ++i) {
        const double R = 0.5 * d_[static_cast<std::size_t>(i)];
        const double r = rho[i];
        nb.n0 += r;
        nb.n1 += r * R;
        nb.n2 += r * 4.0 * kPi * R * R;
        nb.n3 += r * (4.0 * kPi / 3.0) * R * R * R;
    }
    const double f_hs = phi_fmt(nb, *mbwr_ref_).phi;

    // MBWR describes the FULL LJ; this functional solves the truncated (and by
    // default shifted) one.  Take the difference back off, so that what crosses
    // the seam is the equation of state OF THE POTENTIAL THE FUNCTIONAL USES.
    // Without this the reservoir and the confined fluid were interacting
    // through different potentials -- the defect this project flags everywhere
    // else -- and the residual rung was absorbing an r-dependent difference
    // into a local term.
    double lrc = 0.0;
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            lrc += 0.5 * rho[i] * rho[j] * lrc_moment(i, j);
    return f_total - f_hs - lrc;
}

bool LjOutMsaTail::beta_f_tail_grad(const double* rho, double* grad) const {
    if (!mbwr_ref_) return false;
    const int ns = n_species();
    for (int k = 0; k < ns; ++k) grad[k] = 0.0;

    double tot = 0.0;
    for (int i = 0; i < ns; ++i) tot += rho[i];
    if (!(tot > 0.0)) return true;

    // Composition-normalized moments, with x_i = rho_i/tot:
    // S3 = Sum x_i x_j sigma_ij^3, SE = Sum x_i x_j sigma_ij^3 eps_ij,
    // P_k = Sum x_j sigma_kj^3, Q_k = Sum x_j sigma_kj^3 eps_kj.
    // Then rho* = tot*S3, T* = S3/SE, and
    //   d(rho*)/drho_k = 2 P_k - S3,
    //   tot*dT*/drho_k = 2 (P_k SE - S3 Q_k)/SE^2.
    // Absorbing tot into the last derivative avoids underflowing rho^4 in
    // its denominator, or constructing a huge derivative only to rescale it.
    double S3 = 0.0, SE = 0.0;
    std::vector<double> P(static_cast<std::size_t>(ns), 0.0), Q(P);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            const double sij = sigma_ij(i, j);
            const double s3 = sij * sij * sij;
            const double e = eps_ij(i, j);
            const double xi = rho[i] / tot, xj = rho[j] / tot;
            S3 += xi * xj * s3;
            SE += xi * xj * s3 * e;
            P[static_cast<std::size_t>(i)] += xj * s3;
            Q[static_cast<std::size_t>(i)] += xj * s3 * e;
        }
    if (!(S3 > 0.0) || !(SE > 0.0)) return true;

    const double rstar = tot * S3, T = S3 / SE;
    const LjMbwr eos(T);
    const double A  = eos.beta_a_ex(rstar);
    const double dA = eos.d_beta_a_ex(rstar);
    const double dAT = eos.dT_beta_a_ex(rstar);

    // f = tot * A(rho*, T*)  ->  df/drho_k = A + tot [ dA drho*/drho_k
    //                                              + dA/dT* dT*/drho_k ]
    for (int k = 0; k < ns; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        const double drs = 2.0 * P[kk] - S3;
        const double scaled_dT = 2.0 * (P[kk] * SE - S3 * Q[kk]) / (SE * SE);
        grad[k] = A + tot * dA * drs + dAT * scaled_dT;
    }

    // ...minus the hard-sphere half, whose derivative runs through the bulk
    // weight moments {1, R, 4 pi R^2, 4 pi R^3/3} -- the same ones the
    // reservoir is built from.
    NAlpha nb;
    for (int i = 0; i < ns; ++i) {
        const double R = 0.5 * d_[static_cast<std::size_t>(i)];
        nb.n0 += rho[i];
        nb.n1 += rho[i] * R;
        nb.n2 += rho[i] * 4.0 * kPi * R * R;
        nb.n3 += rho[i] * (4.0 * kPi / 3.0) * R * R * R;
    }
    const PhiResult ph = phi_fmt(nb, *mbwr_ref_);
    for (int k = 0; k < ns; ++k) {
        const double R = 0.5 * d_[static_cast<std::size_t>(k)];
        grad[k] -= ph.d[0] + ph.d[1] * R + ph.d[2] * 4.0 * kPi * R * R
                 + ph.d[3] * (4.0 * kPi / 3.0) * R * R * R;
    }
    // d/drho_k of the long-range correction above.  Exactly quadratic, so this
    // is exact rather than a difference -- and it must be here, or the gradient
    // would stop being the derivative of the value the solver is minimising.
    for (int k = 0; k < ns; ++k)
        for (int j = 0; j < ns; ++j)
            grad[k] -= rho[j] * lrc_moment(k, j);
    return true;
}

}  // namespace cdft
