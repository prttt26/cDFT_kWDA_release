#include "c1_separable.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace fmsa_sep {
namespace {
constexpr double kPi = 3.14159265358979323846;

const px::Pieces& pieces_of(const FMSA_YK_dp& f, int i, int j) {
    const std::size_t si = static_cast<std::size_t>(i), sj = static_cast<std::size_t>(j);
    if (si >= f.w_pieces.size() || sj >= f.w_pieces[si].size())
        throw std::out_of_range("fmsa_sep: species index out of range");
    return f.w_pieces[si][sj];
}
}  // namespace

std::vector<BasisFn> basis(const FMSA_YK_dp& f, int i, int j) {
    std::vector<BasisFn> out;
    for (const px::Piece& p : pieces_of(f, i, j))
        for (const px::Term& t : p.terms)
            for (std::size_t n = 0; n < t.poly.size(); ++n)
                out.push_back({p.a, p.b, t.alpha, static_cast<int>(n)});
    return out;
}

std::vector<double> coefficients(const FMSA_YK_dp& f, int i, int j) {
    std::vector<double> out;
    for (const px::Piece& p : pieces_of(f, i, j))
        for (const px::Term& t : p.terms)
            // px stores exp(-alpha t); the basis carries exp(-alpha (t-a)), so
            // the constant exp(-alpha a) moves into the coefficient here.  See
            // BasisFn for why that factor is the difference between a splinable
            // coefficient and an unusable one.
            for (const double c : t.poly)
                out.push_back(c * std::exp(-t.alpha * p.a));
    return out;
}

std::vector<double> coefficients_on(const FMSA_YK_dp& f, int i, int j,
                                    const std::vector<BasisFn>& ref) {
    const std::vector<BasisFn> mine = basis(f, i, j);
    const std::vector<double>  c    = coefficients(f, i, j);
    std::vector<double> out(ref.size(), 0.0);
    for (std::size_t m = 0; m < mine.size(); ++m) {
        std::size_t hit = ref.size();
        for (std::size_t q = 0; q < ref.size(); ++q)
            if (ref[q].a == mine[m].a && ref[q].b == mine[m].b
                && ref[q].alpha == mine[m].alpha && ref[q].power == mine[m].power) {
                hit = q;
                break;
            }
        if (hit == ref.size())
            throw std::invalid_argument(
                "fmsa_sep::coefficients_on: this density produces a basis "
                "function the reference does not have, so the reference is not "
                "a superset and the alignment would be wrong");
        out[hit] += c[m];
    }
    return out;
}

double eval_odd(const BasisFn& fn, double r) {
    // Both branches, each gated on its own piece: for r > 0 the forward term
    // needs r in [a, b) and the reflected one needs -r in [a, b), and on the
    // pieces this decomposition produces exactly one of them is usually live.
    const auto one = [&](double t) {
        if (!(t >= fn.a && t < fn.b)) return 0.0;
        return std::pow(t, fn.power) * std::exp(-fn.alpha * (t - fn.a));
    };
    return one(r) - one(-r);
}

double eval_c1(const std::vector<BasisFn>& b, const std::vector<double>& c,
               double r, double rho_i, double rho_j) {
    if (b.size() != c.size())
        throw std::invalid_argument("fmsa_sep::eval_c1: basis and coefficients differ in size");
    if (r <= 0.0) r = 1e-12;
    double s = 0.0;
    for (std::size_t m = 0; m < b.size(); ++m)
        if (c[m] != 0.0) s += c[m] * eval_odd(b[m], r);
    const double rr = std::sqrt(rho_i * rho_j);
    // The de-normalised form IS the limit when a component is empty, which is
    // the branch `get_c1_inner` takes for the same reason.
    return (rr > 0.0) ? s / (2.0 * kPi * rr * r) : s / (2.0 * kPi * r);
}

double sin_moment(double p, double q, int n, double beta, double k) {
    if (!(k != 0.0)) return 0.0;                 // sin(0 r) is identically zero
    const std::complex<double> z(beta, k);
    if (z == std::complex<double>(0.0, 0.0)) return 0.0;
    const bool open_top = !std::isfinite(q);
    if (open_top && !(beta < 0.0))
        throw std::invalid_argument(
            "fmsa_sep::sin_moment: an unbounded piece needs a decaying "
            "exponential; beta >= 0 there does not converge");
    // On short intervals the two endpoint primitives can each be O(k^-n)
    // while their difference is O(k). Integrate the midpoint Taylor series
    // instead: |z*h| <= 1/2 makes the 64-term remainder negligible in double.
    // Keeping the polynomial in (mid + h*u) also avoids subtracting powers
    // of nearly equal endpoints on the very thin physical FMSA pieces.
    const double half = 0.5 * (q - p);
    if (std::isfinite(p) && std::isfinite(q) && std::abs(z * half) <= 0.5) {
        const double mid = p + half;
        std::vector<double> poly(static_cast<std::size_t>(n + 1));
        for (int degree = 0; degree <= n; ++degree)
            poly[static_cast<std::size_t>(degree)] = px::binom(n, degree)
                * std::pow(mid, n - degree) * std::pow(half, degree);
        std::complex<double> term(1.0, 0.0), total(0.0, 0.0);
        for (int order = 0; order < 64; ++order) {
            double integral = 0.0;
            for (int degree = 0; degree <= n; ++degree)
                if ((order + degree) % 2 == 0)
                    integral += 2.0 * poly[static_cast<std::size_t>(degree)]
                              / static_cast<double>(order + degree + 1);
            total += integral * term;
            term *= z * half / static_cast<double>(order + 1);
        }
        return (std::exp(z * mid) * (half * total)).imag();
    }
    // F(r) = exp(z r) Sum_{j=0..n} (-1)^j (n!/(n-j)!) r^(n-j) / z^(j+1),
    // whose derivative is r^n exp(z r).
    const auto F = [&](double r) {
        std::complex<double> acc(0.0, 0.0), zp = z;   // zp = z^(j+1)
        double fall = 1.0;                            // n!/(n-j)!
        for (int j = 0; j <= n; ++j) {
            if (j > 0) fall *= static_cast<double>(n - j + 1);
            const double sgn = (j % 2) ? -1.0 : 1.0;
            acc += sgn * fall * std::pow(r, n - j) / zp;
            zp *= z;
        }
        return std::exp(z * r) * acc;
    };
    const std::complex<double> top = open_top ? std::complex<double>(0.0, 0.0) : F(q);
    return (top - F(p)).imag();
}

namespace {
// Int_p^q r^n exp(beta r) dr  (q may be +inf, which needs beta < 0)
double exp_moment(double p, double q, int n, double beta) {
    if (beta == 0.0) {
        if (!std::isfinite(q))
            throw std::invalid_argument("fmsa_sep::basis_moment: a polynomial on an unbounded piece");
        return (std::pow(q, n + 1) - std::pow(p, n + 1)) / (n + 1);
    }
    if (!std::isfinite(q) && !(beta < 0.0))
        throw std::invalid_argument("fmsa_sep::basis_moment: an unbounded piece needs a decaying exponential");
    // F(r) = exp(beta r) Sum_j (-1)^j n!/(n-j)! r^(n-j) / beta^(j+1), whose derivative is r^n exp(beta r)
    const auto F = [&](double r) {
        double acc = 0.0, bp = beta, fall = 1.0;
        for (int j = 0; j <= n; ++j) {
            if (j > 0) fall *= static_cast<double>(n - j + 1);
            acc += ((j % 2) ? -1.0 : 1.0) * fall * std::pow(r, n - j) / bp;
            bp *= beta;
        }
        return std::exp(beta * r) * acc;
    };
    return (std::isfinite(q) ? F(q) : 0.0) - F(p);
}
}  // namespace

double basis_moment(const BasisFn& fn) {
    return basis_moment(fn, std::numeric_limits<double>::infinity());
}

double basis_moment(const BasisFn& fn, double r_cut) {
    if (!(r_cut > 0.0))
        throw std::invalid_argument("fmsa_sep::basis_moment: r_cut must be positive");
    // the same two halves as basis_transform, with r^(n+1) in place of r^n sin(kr)
    double out = 0.0;
    const double shift = std::exp(fn.alpha * fn.a);
    const double p1 = std::max(fn.a, 0.0), q1 = std::min(fn.b, r_cut);
    if (q1 > p1) out += shift * exp_moment(p1, q1, fn.power + 1, -fn.alpha);
    const double p2 = std::max(-fn.b, 0.0), q2 = std::min(-fn.a, r_cut);
    if (q2 > p2) {
        const double sgn = (fn.power % 2) ? -1.0 : 1.0;
        out -= sgn * shift * exp_moment(p2, q2, fn.power + 1, fn.alpha);
    }
    return 2.0 * out;
}

double basis_transform(const BasisFn& fn, double k) {
    return basis_transform(fn, k, std::numeric_limits<double>::infinity());
}

double basis_transform(const BasisFn& fn, double k, double r_cut) {
    if (!(r_cut > 0.0))
        throw std::invalid_argument("fmsa_sep::basis_transform: r_cut must be positive");
    double out = 0.0;
    // forward half: r in [max(a,0), b)
    // The shift is a constant factor exp(+alpha a) on the moment of
    // exp(-alpha t); pulled out rather than folded into sin_moment so that
    // routine stays the plain textbook integral it is gated as.
    const double shift = std::exp(fn.alpha * fn.a);
    const double p1 = std::max(fn.a, 0.0), q1 = std::min(fn.b, r_cut);
    if (q1 > p1) out += shift * sin_moment(p1, q1, fn.power, -fn.alpha, k);
    // reflected half: -r in [a, b) with r > 0, i.e. r in (max(-b,0), -a]
    const double p2 = std::max(-fn.b, 0.0), q2 = std::min(-fn.a, r_cut);
    if (q2 > p2) {
        // B(-r) = (-r)^n exp(alpha r), so the sign is (-1)^n and the rate flips
        const double sgn = (fn.power % 2) ? -1.0 : 1.0;
        out -= sgn * shift * sin_moment(p2, q2, fn.power, fn.alpha, k);
    }
    return out;
}

double chat(const std::vector<BasisFn>& b, const std::vector<double>& c,
            double k, double rho_i, double rho_j) {
    if (b.size() != c.size())
        throw std::invalid_argument("fmsa_sep::chat: basis and coefficients differ in size");
    if (!(k > 0.0)) throw std::invalid_argument("fmsa_sep::chat: k must be > 0");
    double s = 0.0;
    for (std::size_t m = 0; m < b.size(); ++m)
        if (c[m] != 0.0) s += c[m] * basis_transform(b[m], k);
    const double rr = std::sqrt(rho_i * rho_j);
    return (rr > 0.0) ? 2.0 * s / (k * rr) : 2.0 * s / k;
}

}  // namespace fmsa_sep
