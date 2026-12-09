#include "hsfmt_phi.hpp"

#include <cmath>
#include <stdexcept>

namespace hsfmt {
namespace {

constexpr double kPi = 3.14159265358979323846;

// A first-order jet: value and d/dx.  Used so that A' and phi' are the EXACT
// derivatives of the very expressions used for A and phi, rather than
// separately hand-differentiated formulas that could drift from them -- the
// same principle that makes phi_fmt return value and gradient together.
struct J1 {
    double v = 0.0, d = 0.0;
    J1() = default;
    J1(double value) : v(value), d(0.0) {}            // NOLINT: implicit
    J1(double value, double deriv) : v(value), d(deriv) {}
};

inline J1 operator+(const J1& a, const J1& b) { return {a.v + b.v, a.d + b.d}; }
inline J1 operator-(const J1& a, const J1& b) { return {a.v - b.v, a.d - b.d}; }
inline J1 operator-(const J1& a) { return {-a.v, -a.d}; }
inline J1 operator*(const J1& a, const J1& b) {
    return {a.v * b.v, a.v * b.d + a.d * b.v};
}
inline J1 operator/(const J1& a, const J1& b) {
    const double q = a.v / b.v;
    return {q, (a.d - q * b.d) / b.v};
}
inline J1 log1p_neg(const J1& x) {           // log(1 - x)
    return {std::log1p(-x.v), -x.d / (1.0 - x.v)};
}

// T3(x) = Sum_{m>=3} x^(m-2) / (m(m-1)) = x/6 + x^2/12 + x^3/20 + ...
//
// This -- not S3 = x^2 T3 -- is the object everything is rebuilt from, because
// it is finite AT x = 0 and so no expression below ever divides by x:
//
//      p2       = 2 x T3
//      p3       = x + 2(1-x) T3
//      phi_WB1  = [1 + (1-x)(1/2 + T3)] / (36 pi (1-x)^2)
//
// All three are then regular at x = 0, where the textbook forms are 0/0.  That
// matters because n3 -> 0 far from any wall, and the MOF sample state has bulk
// eta ~ 6e-6 throughout.
//
// Every series term has the same sign, so there is no cancellation either.
// Above x = 0.4 the series would need too many terms and the closed form
//      T3 = [x + (1-x)log(1-x) - x^2/2] / x^2
// is well conditioned instead (there x^2/2 is no longer nearly the whole of it).
J1 series_T3(const J1& x) {
    if (std::fabs(x.v) < 0.4) {
        J1 term = x;                          // m = 3 gives x^1
        J1 sum(0.0, 0.0);
        for (int m = 3; m < 200; ++m) {
            const double c = 1.0 / (static_cast<double>(m) * (m - 1));
            const J1 contrib = {term.v * c, term.d * c};
            sum = sum + contrib;
            if (std::fabs(contrib.v) <= 1e-18 * std::fabs(sum.v) && m > 6) break;
            term = term * x;
        }
        return sum;
    }
    return (x + (J1(1.0) - x) * log1p_neg(x) - x * x * J1(0.5)) / (x * x);
}

}  // namespace

AuxResult fmt_aux(double x, Flavour flavour) {
    if (!(x < 1.0))
        throw std::domain_error("hsfmt::fmt_aux: n3 must be < 1 (packing overflow)");
    const J1 xj(x, 1.0);
    const J1 v = J1(1.0) - xj;
    const J1 T3 = series_T3(xj);

    J1 A, phi;
    if (flavour == Flavour::kRosenfeld) {
        // The original FMT, and the p2 = p3 = 0 case of the WB2 branch below.
        // Alone among the three it needs no series: A and phi are already
        // regular at x = 0, so T3 is simply not used here.
        A = J1(1.0) / v;
        phi = J1(1.0) / (J1(24.0 * kPi) * v * v);
    } else if (flavour == Flavour::kWB1) {
        A = J1(1.0) / v;
        // phi = N/(36 pi x^2 (1-x)^2) with N = x^2 + (1-x)(x^2/2 + S3); dividing
        // through by x^2 leaves T3 and removes the 0/0 entirely.
        phi = (J1(1.0) + v * (J1(0.5) + T3)) / (J1(36.0 * kPi) * v * v);
    } else {
        const J1 p2 = J1(2.0) * xj * T3;
        const J1 p3 = xj + J1(2.0) * v * T3;
        A = (J1(1.0) + p2 / J1(3.0)) / v;
        phi = (J1(1.0) - p3 / J1(3.0)) / (J1(24.0 * kPi) * v * v);
    }
    return {A.v, A.d, phi.v, phi.d};
}

// ── second-order jet, for the Hessian ────────────────────────────────────
//
// Same principle as J1: A'' and phi'' are the EXACT second derivatives of the
// very expressions used for A and phi, so they cannot drift from them.
namespace {

struct J2 {
    double v = 0.0, d = 0.0, dd = 0.0;
    J2() = default;
    J2(double value) : v(value), d(0.0), dd(0.0) {}          // NOLINT: implicit
    J2(double value, double d1, double d2) : v(value), d(d1), dd(d2) {}
};

inline J2 operator+(const J2& a, const J2& b) {
    return {a.v + b.v, a.d + b.d, a.dd + b.dd};
}
inline J2 operator-(const J2& a, const J2& b) {
    return {a.v - b.v, a.d - b.d, a.dd - b.dd};
}
inline J2 operator*(const J2& a, const J2& b) {
    return {a.v * b.v,
            a.d * b.v + a.v * b.d,
            a.dd * b.v + 2.0 * a.d * b.d + a.v * b.dd};
}
inline J2 operator/(const J2& a, const J2& b) {
    const double q = a.v / b.v;
    const double d = (a.d - q * b.d) / b.v;
    return {q, d, (a.dd - 2.0 * d * b.d - q * b.dd) / b.v};
}

// T3 again, but carried to second order.  Identical structure to series_T3;
// kept separate rather than templated so each stays readable.
J2 series_T3_2(const J2& x) {
    if (std::fabs(x.v) < 0.4) {
        J2 term = x;
        J2 sum(0.0, 0.0, 0.0);
        for (int m = 3; m < 200; ++m) {
            const double c = 1.0 / (static_cast<double>(m) * (m - 1));
            const J2 contrib = {term.v * c, term.d * c, term.dd * c};
            sum = sum + contrib;
            if (std::fabs(contrib.v) <= 1e-18 * std::fabs(sum.v) && m > 6) break;
            term = term * x;
        }
        return sum;
    }
    // log(1-x) to second order: f = ln u, u = 1-x.
    const double u = 1.0 - x.v;
    const J2 L{std::log1p(-x.v), -x.d / u, (-x.dd * u - x.d * x.d) / (u * u)};
    return (x + (J2(1.0) - x) * L - x * x * J2(0.5)) / (x * x);
}

}  // namespace

AuxResult2 fmt_aux2(double x, Flavour flavour) {
    if (!(x < 1.0))
        throw std::domain_error("hsfmt::fmt_aux2: n3 must be < 1 (packing overflow)");
    const J2 xj(x, 1.0, 0.0);
    const J2 v = J2(1.0) - xj;
    const J2 T3 = series_T3_2(xj);

    J2 A, phi;
    if (flavour == Flavour::kRosenfeld) {
        A = J2(1.0) / v;
        phi = J2(1.0) / (J2(24.0 * kPi) * v * v);
    } else if (flavour == Flavour::kWB1) {
        A = J2(1.0) / v;
        phi = (J2(1.0) + v * (J2(0.5) + T3)) / (J2(36.0 * kPi) * v * v);
    } else {
        const J2 p2 = J2(2.0) * xj * T3;
        const J2 p3 = xj + J2(2.0) * v * T3;
        A = (J2(1.0) + p2 / J2(3.0)) / v;
        phi = (J2(1.0) - p3 / J2(3.0)) / (J2(24.0 * kPi) * v * v);
    }
    return {A.v, A.d, A.dd, phi.v, phi.d, phi.dd};
}

PhiHessian phi_fmt_hessian(const NAlpha& n, Flavour flavour) {
    const AuxResult2 a = fmt_aux2(n.n3, flavour);
    const double vv = 1.0 - n.n3;

    // Planar geometry: the vector densities have only a z-component.
    const double s12 = n.n1 * n.n2 - n.nv1 * n.nv2;
    const double s2  = n.n2 * n.n2 * n.n2 - 3.0 * n.n2 * n.nv2 * n.nv2;

    PhiHessian H;
    // Phi = -n0 ln(1-n3) + s12 A(n3) + s2 phi(n3).  Only n3 appears in A and
    // phi, so the n3 row is the only one carrying A' / phi'.
    H.h[0][3] = 1.0 / vv;                                   // d2/dn0 dn3
    H.h[1][2] = a.A;                                        // d2/dn1 dn2
    H.h[1][3] = n.n2 * a.dA;
    H.h[2][2] = 6.0 * n.n2 * a.phi;
    H.h[2][3] = n.n1 * a.dA
              + 3.0 * (n.n2 * n.n2 - n.nv2 * n.nv2) * a.dphi;
    H.h[2][5] = -6.0 * n.nv2 * a.phi;
    H.h[3][3] = n.n0 / (vv * vv) + s12 * a.ddA + s2 * a.ddphi;
    H.h[3][4] = -n.nv2 * a.dA;
    H.h[3][5] = -n.nv1 * a.dA - 6.0 * n.n2 * n.nv2 * a.dphi;
    H.h[4][5] = -a.A;
    H.h[5][5] = -6.0 * n.n2 * a.phi;

    for (int p = 0; p < 6; ++p)
        for (int q = p + 1; q < 6; ++q) H.h[q][p] = H.h[p][q];
    return H;
}

const char* name(Flavour flavour) {
    switch (flavour) {
        case Flavour::kRosenfeld: return "Rosenfeld";
        case Flavour::kWB1:       return "WB1";
        case Flavour::kWB2:       return "WB2";
    }
    return "?";
}

PhiResult phi_fmt(const NAlpha& n, Flavour flavour) {
    const AuxResult aux = fmt_aux(n.n3, flavour);
    const double v = 1.0 - n.n3;

    // In planar geometry the vector densities have only a z-component, so
    // nv1 . nv2 -> nv1*nv2 and nv2 . nv2 -> nv2^2.
    const double s12 = n.n1 * n.n2 - n.nv1 * n.nv2;
    const double s2  = n.n2 * n.n2 * n.n2 - 3.0 * n.n2 * n.nv2 * n.nv2;

    // log1p, NOT log(1-n3): at n3 = 5e-7 the naive form loses ten significant
    // digits, and it showed up directly as the bulk limit missing
    // Carnahan-Starling by 1.9e-11 where it should be exact.
    const double log_v = std::log1p(-n.n3);

    PhiResult out;
    out.phi = -n.n0 * log_v + s12 * aux.A + s2 * aux.phi;

    out.d[0] = -log_v;                                              // dPhi/dn0
    out.d[1] = n.n2 * aux.A;                                        // dPhi/dn1
    out.d[2] = n.n1 * aux.A
             + (3.0 * n.n2 * n.n2 - 3.0 * n.nv2 * n.nv2) * aux.phi; // dPhi/dn2
    out.d[3] = n.n0 / v + s12 * aux.dA + s2 * aux.dphi;             // dPhi/dn3
    out.d[4] = -n.nv2 * aux.A;                                      // dPhi/dnv1
    // Every component of dPhi/dnv1 and dPhi/dnv2 is kept.  The prototype zeroed
    // the x and z components of dPhi/dnv1 while keeping y, breaking isotropy,
    // in three separate copy-pasted places.
    out.d[5] = -n.nv1 * aux.A - 6.0 * n.n2 * n.nv2 * aux.phi;       // dPhi/dnv2
    return out;
}

double betaf_hs_bulk(const double* rho, const double* diameters, int n_species,
                     Flavour flavour) {
    NAlpha n;
    for (int i = 0; i < n_species; ++i) {
        const double R = 0.5 * diameters[i];
        n.n0 += rho[i];
        n.n1 += rho[i] * R;
        n.n2 += rho[i] * 4.0 * kPi * R * R;
        n.n3 += rho[i] * (4.0 * kPi / 3.0) * R * R * R;
    }
    // Vector densities vanish in a uniform fluid; phi_fmt then collapses to
    // -n0 ln(1-n3) + n1 n2 A + n2^3 phi.
    return phi_fmt(n, flavour).phi;
}



// ══════════════════════════════════════════════════════════════════════════
//  The extended scalar form: coefficients and Phi
// ══════════════════════════════════════════════════════════════════════════
namespace {

/// Nodes in s = -ln(1 - n3), out to n3 = 1 - e^{-kSMax}.
constexpr double kSMax = 8.0;      // n3 up to 0.99966
constexpr int    kSNodes = 20000;

}  // namespace

FmtScalarCoeffs::FmtScalarCoeffs(Flavour flavour) : flavour_(flavour) {
    h_ = kSMax / kSNodes;
    const std::size_t n = static_cast<std::size_t>(kSNodes) + 1;
    ai_.resize(n); bi_.resize(n); ci_.resize(n);
    dai_.resize(n); dbi_.resize(n); dci_.resize(n);

    // Per node: the integrands and their s-derivatives.  d/ds = v d/dx with
    // v = 1 - n3, so for g = A v:      dg/ds = v (A' v - A)
    //                    g = 3 phi v:  dg/ds = v (3 phi' v - 3 phi)
    //                    g = -b v:     dg/ds = v (b - 3 phi v)
    std::vector<double> gA(n), gB(n), dgA(n), dgB(n), Av(n), phiv(n), dphiv(n);
    for (std::size_t k = 0; k < n; ++k) {
        const double s = h_ * static_cast<double>(k);
        const double x = -std::expm1(-s);          // 1 - e^{-s}, accurate at small s
        const double v = std::exp(-s);             // 1 - x, without cancellation
        const AuxResult a = fmt_aux(x, flavour_);
        Av[k] = a.A; phiv[k] = a.phi; dphiv[k] = a.dphi;
        gA[k]  = a.A * v;
        dgA[k] = v * (a.dA * v - a.A);
        gB[k]  = 3.0 * a.phi * v;
        dgB[k] = v * (3.0 * a.dphi * v - 3.0 * a.phi);
    }

    // Corrected trapezoid -- exact for the cubic Hermite the lookup uses:
    //   Int_k^{k+1} g ds = h (g_k + g_{k+1})/2 + h^2 (g'_k - g'_{k+1})/12
    // Accumulated in long double.  20000 steps of plain double summation drift
    // by ~sqrt(N) eps |A_int| ~ 1e-13, which was visible against Rosenfeld's
    // closed form; the quadrature itself is far better than that, so the error
    // would have been the ADDITION rather than the method.
    ai_[0] = bi_[0] = ci_[0] = 0.0;
    long double accA = 0.0L, accB = 0.0L;
    for (std::size_t k = 0; k + 1 < n; ++k) {
        accA += 0.5L * h_ * (static_cast<long double>(gA[k]) + gA[k + 1])
              + static_cast<long double>(h_) * h_ * (dgA[k] - dgA[k + 1]) / 12.0L;
        accB += 0.5L * h_ * (static_cast<long double>(gB[k]) + gB[k + 1])
              + static_cast<long double>(h_) * h_ * (dgB[k] - dgB[k + 1]) / 12.0L;
        ai_[k + 1] = static_cast<double>(accA);
        bi_[k + 1] = static_cast<double>(accB);
    }
    // c needs b, so it comes second; its integrand is -b v.
    for (std::size_t k = 0; k < n; ++k) {
        const double s = h_ * static_cast<double>(k);
        const double v = std::exp(-s);
        dai_[k] = gA[k];
        dbi_[k] = gB[k];
        dci_[k] = -bi_[k] * v;
    }
    long double accC = 0.0L;
    for (std::size_t k = 0; k + 1 < n; ++k) {
        const double vk = std::exp(-h_ * static_cast<double>(k));
        const double vk1 = std::exp(-h_ * static_cast<double>(k + 1));
        // d/ds of (-b v) = v (b - 3 phi v)
        const double dg0 = vk * (bi_[k] - 3.0 * phiv[k] * vk);
        const double dg1 = vk1 * (bi_[k + 1] - 3.0 * phiv[k + 1] * vk1);
        accC += 0.5L * h_ * (static_cast<long double>(dci_[k]) + dci_[k + 1])
              + static_cast<long double>(h_) * h_ * (dg0 - dg1) / 12.0L;
        ci_[k + 1] = static_cast<double>(accC);
    }
}

double FmtScalarCoeffs::n3_max() const { return -std::expm1(-kSMax); }

FmtScalarCoeffs::Value FmtScalarCoeffs::at(double n3) const {
    // Only n3 < 1 is required -- the same condition fmt_aux imposes, and no
    // stronger.  An FFT convolution returns n3 ~ -1e-20 in a cell that is truly
    // empty, and refusing that would make the scalar form fail on wall
    // calculations the vector form handles: a stricter domain than the rest of
    // the engine is a bug, not a safety net.  s < 0 then just means the cubic
    // Hermite extrapolates a little below the first node, where all three
    // functions are linear to round-off.
    if (!(n3 < 1.0))
        throw std::domain_error("hsfmt::FmtScalarCoeffs: n3 must be < 1");
    const double s = -std::log1p(-n3);
    if (s >= kSMax)
        throw std::domain_error(
            "hsfmt::FmtScalarCoeffs: n3 is past the tabulated range (n3_max = "
            + std::to_string(n3_max()) + ")");
    const double idx = std::floor(s / h_);
    std::size_t k = (idx <= 0.0) ? 0 : static_cast<std::size_t>(idx);
    if (k + 1 > static_cast<std::size_t>(kSNodes)) k = static_cast<std::size_t>(kSNodes) - 1;
    const double t = (s - h_ * static_cast<double>(k)) / h_;
    const double t2 = t * t, t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;
    auto herm = [&](const std::vector<double>& y, const std::vector<double>& d) {
        return h00 * y[k] + h10 * h_ * d[k] + h01 * y[k + 1] + h11 * h_ * d[k + 1];
    };
    return {herm(ai_, dai_), herm(bi_, dbi_), herm(ci_, dci_)};
}

PhiScalarResult phi_fmt_scalar(double n0, double n1, double n2, double n3,
                               double M, double m3, double m2,
                               Flavour flavour, const FmtScalarCoeffs& co) {
    const AuxResult a = fmt_aux(n3, flavour);
    const FmtScalarCoeffs::Value cv = co.at(n3);
    const double v = 1.0 - n3;

    PhiScalarResult r;
    r.phi = -n0 * std::log(v) + a.A * n1 * n2 + a.phi * n2 * n2 * n2
          + cv.A_int * M + cv.b * n2 * m3 + cv.c * m2;
    r.d[0] = -std::log(v);
    r.d[1] = a.A * n2;
    r.d[2] = a.A * n1 + 3.0 * a.phi * n2 * n2 + cv.b * m3;
    // A_int' = A, b' = 3 phi and c' = -b are exactly the three ODEs the table
    // was built on, so this line and the table cannot drift apart.
    r.d[3] = n0 / v + a.dA * n1 * n2 + a.dphi * n2 * n2 * n2
           + a.A * M + 3.0 * a.phi * n2 * m3 - cv.b * m2;
    r.d[4] = cv.A_int;
    r.d[5] = cv.b * n2;
    r.d[6] = cv.c;
    return r;
}

// ══════════════════════════════════════════════════════════════════════════
//  Closed forms, as a check on the tabulation above
// ══════════════════════════════════════════════════════════════════════════
namespace {

/// Sum_{k>=1} x^k / k^2, used only for |x| <= 1/2 where it converges
/// geometrically: the 50th term at x = 1/2 is 2^-50/2500 ~ 3e-19, already under
/// double precision.
double li2_series(double x) {
    double t = x, s = x;
    for (int k = 2; k < 80; ++k) {
        t *= x;
        const double d = t / (static_cast<double>(k) * k);
        s += d;
        if (std::fabs(d) <= 1e-18 * std::fabs(s)) break;
    }
    return s;
}
constexpr double kPi2Over6 = 1.6449340668482264365;

}  // namespace

double fmt_dilog_of_s(double s) {
    if (!(s >= 0.0)) throw std::domain_error("hsfmt::fmt_dilog_of_s: s must be >= 0");
    const double y = std::exp(-s);                 // = 1 - n3, no subtraction
    // s <= ln2  <=>  n3 <= 1/2: the series applies directly.
    // s >  ln2: reflect with Li2(x) + Li2(1-x) = pi^2/6 - ln(x) ln(1-x).  The
    // series then runs on the SMALL argument y, where it converges fastest, and
    // ln(1-n3) is -s exactly, so the reflection needs no subtraction either.
    if (s <= 0.6931471805599453) return li2_series(-std::expm1(-s));
    return kPi2Over6 + s * std::log1p(-y) - li2_series(y);
}

FmtScalarCoeffs::Value fmt_scalar_closed_form(double s, Flavour flavour) {
    if (!(s >= 0.0)) throw std::domain_error("hsfmt::fmt_scalar_closed_form: s must be >= 0");
    const double v = std::exp(-s);          // 1 - n3
    const double x = -std::expm1(-s);       // n3, without cancelling against 1
    const double L2 = fmt_dilog_of_s(s);
    switch (flavour) {
        case Flavour::kRosenfeld:
            // A = 1/(1-n3), phi = 1/(24 pi (1-n3)^2): elementary throughout, and
            // the only flavour for which that is true.
            return {s, x / (8.0 * kPi * v), (x - s) / (8.0 * kPi)};
        case Flavour::kWB1:
            if (s == 0.0) return {0.0, 0.0, 0.0};
            // A is Rosenfeld's, so A_int is still exactly s; only phi differs,
            // and its second integral is where Li2 enters.
            return {s, (x - 2.0 * x * v + v * s) / (12.0 * kPi * x * v),
                    (2.0 * x - s - L2) / (12.0 * kPi)};
        case Flavour::kWB2:
            if (s == 0.0) return {0.0, 0.0, 0.0};
            // Here even A carries the log, so Li2 reaches A_int as well.
            return {x / 3.0 + 4.0 * s / 3.0 - 2.0 * L2 / 3.0,
                    (x - v * v * s) / (12.0 * kPi * x * v),
                    (-x * s - x + L2) / (12.0 * kPi)};
    }
    throw std::invalid_argument("hsfmt::fmt_scalar_closed_form: unknown flavour");
}

}  // namespace hsfmt
