#include "cdft/mbwr.hpp"

#include <limits>
#include <stdexcept>

namespace cdft {
namespace {

constexpr double kGamma = 3.0;

void require_density(double r) {
    if (!std::isfinite(r) || r < 0.0)
        throw std::domain_error("cdft::LjMbwr: rho* must be finite and >= 0");
}

// G_m = integral_0^r s^(2m-1) exp(-gamma*s*s) ds. Upward recurrence
// subtracts nearly equal terms near vacuum, amplifying error through G_6.
// In the fitted range seed G_6 with the positive lower-gamma series:
// G_m = exp(-x) r^(2m)/(2m) [1 + x/(m+1) + x^2/((m+1)(m+2)) + ...].
// The remaining moments follow by addition-only downward recurrence.
// Above x=6 the upward recurrence is well conditioned for all six moments.
void gaussian_moments(double r, double (&g)[6]) {
    const double r2 = r * r, x = kGamma * r2, F = std::exp(-x);
    if (x <= 6.0) {
        double powers[6] = {r2};
        for (int m = 1; m < 6; ++m) powers[m] = powers[m - 1] * r2;
        double term = 1.0, sum = 1.0;
        for (int k = 1; ; ++k) {
            term *= x / static_cast<double>(6 + k);
            sum += term;
            if (term <= std::numeric_limits<double>::epsilon() * sum) break;
        }
        g[5] = F * powers[5] * sum / 12.0;
        for (int m = 5; m >= 1; --m)
            g[m - 1] = (kGamma * g[m] + 0.5 * F * powers[m - 1]) / static_cast<double>(m);
    } else {
        g[0] = -std::expm1(-x) / (2.0 * kGamma);
        double power = r2;
        for (int m = 1; m < 6; ++m) {
            g[m] = (static_cast<double>(m) * g[m - 1] - 0.5 * F * power) / kGamma;
            power *= r2;
        }
    }
}

/// The 32 constants of Johnson, Zollweg & Gubbins (1993), x1..x32 in the
/// paper's numbering (so x[0] is x1).
constexpr double kX[32] = {
     0.8623085097507421,
     2.976218765822098,
    -8.402230115796038,
     0.1054136629203555,
    -0.8564583828174598,
     1.582759470107601,
     0.7639421948305453,
     1.753173414312048,
     2.798291772190376e+03,
    -4.8394220260857657e-02,
     0.9963265197721935,
    -3.698000291272493e+01,
     2.084012299434647e+01,
     8.305402124717285e+01,
    -9.574799715203068e+02,
    -1.477746229234994e+02,
     6.398607852471505e+01,
     1.603993673294834e+01,
     6.805916615864377e+01,
    -2.791293578795945e+03,
    -6.245128304568454,
    -8.116836104958410e+03,
     1.488735559561229e+01,
    -1.059346754655084e+04,
    -1.131607632802822e+02,
    -8.867771540418822e+03,
    -3.986982844450543e+01,
    -4.689270299917261e+03,
     2.593535277438717e+02,
    -2.694523589434903e+03,
    -7.218487631550215e+02,
     1.721802063863269e+02,
};

}  // namespace

LjMbwr::LjMbwr(double tstar) : t_(tstar) {
    if (!std::isfinite(tstar) || !(tstar > 0.0))
        throw std::invalid_argument("cdft::LjMbwr: T* must be finite and > 0");
    const double T = tstar;
    const double sT = std::sqrt(T);
    const double i1 = 1.0 / T, i2 = i1 * i1, i3 = i2 * i1, i4 = i2 * i2;

    a_[0] = kX[0] * T + kX[1] * sT + kX[2] + kX[3] * i1 + kX[4] * i2;
    a_[1] = kX[5] * T + kX[6] + kX[7] * i1 + kX[8] * i2;
    a_[2] = kX[9] * T + kX[10] + kX[11] * i1;
    a_[3] = kX[12];
    a_[4] = kX[13] * i1 + kX[14] * i2;
    a_[5] = kX[15] * i1;
    a_[6] = kX[16] * i1 + kX[17] * i2;
    a_[7] = kX[18] * i2;

    b_[0] = kX[19] * i2 + kX[20] * i3;
    b_[1] = kX[21] * i2 + kX[22] * i4;
    b_[2] = kX[23] * i2 + kX[24] * i3;
    b_[3] = kX[25] * i2 + kX[26] * i4;
    b_[4] = kX[27] * i2 + kX[28] * i3;
    b_[5] = kX[29] * i2 + kX[30] * i3 + kX[31] * i4;

    // dT of each, term by term from the same expressions above.
    const double i5 = i4 * i1;
    da_[0] = kX[0] + 0.5 * kX[1] / sT - kX[3] * i2 - 2.0 * kX[4] * i3;
    da_[1] = kX[5] - kX[7] * i2 - 2.0 * kX[8] * i3;
    da_[2] = kX[9] - kX[11] * i2;
    da_[3] = 0.0;
    da_[4] = -kX[13] * i2 - 2.0 * kX[14] * i3;
    da_[5] = -kX[15] * i2;
    da_[6] = -kX[16] * i2 - 2.0 * kX[17] * i3;
    da_[7] = -2.0 * kX[18] * i3;
    db_[0] = -2.0 * kX[19] * i3 - 3.0 * kX[20] * i4;
    db_[1] = -2.0 * kX[21] * i3 - 4.0 * kX[22] * i5;
    db_[2] = -2.0 * kX[23] * i3 - 3.0 * kX[24] * i4;
    db_[3] = -2.0 * kX[25] * i3 - 4.0 * kX[26] * i5;
    db_[4] = -2.0 * kX[27] * i3 - 3.0 * kX[28] * i4;
    db_[5] = -2.0 * kX[29] * i3 - 3.0 * kX[30] * i4 - 4.0 * kX[31] * i5;
}

double LjMbwr::dT_beta_a_ex(double r) const {
    require_density(r);
    if (r == 0.0) return 0.0;
    double G[6];
    gaussian_moments(r, G);
    double br = 0.0, dbr = 0.0, rp = r;
    for (int i = 0; i < 8; ++i) {
        br  += a_[i]  * rp / static_cast<double>(i + 1);
        dbr += da_[i] * rp / static_cast<double>(i + 1);
        rp *= r;
    }
    for (int i = 0; i < 6; ++i) { br += b_[i] * G[i]; dbr += db_[i] * G[i]; }
    // beta A = bracket / T*, so dT carries both the 1/T* and the bracket.
    return (dbr - br / t_) / t_;
}

double LjMbwr::beta_a_ex(double r) const {
    require_density(r);
    if (r == 0.0) return 0.0;

    double G[6];
    gaussian_moments(r, G);

    double acc = 0.0, rp = r;                 // rho*^{i+1}
    for (int i = 0; i < 8; ++i) {
        acc += a_[i] * rp / static_cast<double>(i + 1);
        rp *= r;
    }
    for (int i = 0; i < 6; ++i) acc += b_[i] * G[i];
    // The bracket is A_ex/(N eps); multiplying by beta eps = 1/T* gives
    // beta A_ex/N.  Easy to miss -- it is one line at the end of the
    // correlation -- and B_2 is what catches it: without it the second virial
    // is off by exactly a factor T*, which agrees at T* = 1 and nowhere else.
    return acc / t_;
}

double LjMbwr::d_beta_a_ex(double r) const {
    require_density(r);

    // dG_1/drho* = rho* F, and differentiating the recursion gives
    //   dG_m/drho* = [ (m-1) dG_{m-1}/drho* + rho*^{2m-3}(gamma rho*^2 - (m-1)) F ] / gamma
    // -- but it is shorter and less error-prone to note that every G_m obeys
    // dG_m/drho* = rho*^{2m-1} F, which follows directly from the definition
    // G_m = Int_0^rho* s^{2m-1} exp(-gamma s^2) ds.  That identity is what the
    // recursion encodes, and using it here keeps the derivative exact rather
    // than a re-derivation that could drift from the value.
    const double F = std::exp(-kGamma * r * r);
    double acc = 0.0, rp = 1.0;               // rho*^i
    for (int i = 0; i < 8; ++i) {
        acc += a_[i] * rp;
        rp *= r;
    }
    double r2m1 = r;                          // rho*^{2m-1} at m = 1
    for (int i = 0; i < 6; ++i) {
        acc += b_[i] * r2m1 * F;
        r2m1 *= r * r;
    }
    return acc / t_;
}

}  // namespace cdft
