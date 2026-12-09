#include "hs_fmt.hpp"

#include <cmath>
#include <stdexcept>

namespace hsfmt {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline double ipow(double x, int n) {
    double v = 1.0;
    for (int k = 0; k < n; ++k) v *= x;
    return v;
}

/// The overlap geometry of two FMT weight pairs at separation r.
void fmt_weights(double Ri, double Rj, double r, double& w22, double& Bij,
                 double& Bji, double& V, double& lapV) {
    const double lam = std::fabs(Ri - Rj);
    const double S = Ri + Rj;
    if (r >= S) { w22 = Bij = Bji = V = lapV = 0.0; return; }
    if (r < lam) {
        // The smaller sphere lies entirely inside the larger one: the shells
        // no longer intersect, and the ball-ball overlap saturates.
        w22  = 0.0;
        Bij  = (Ri < Rj) ? 4.0 * kPi * ipow(Ri, 2) : 0.0;
        Bji  = (Rj < Ri) ? 4.0 * kPi * ipow(Rj, 2) : 0.0;
        V    = (4.0 * kPi / 3.0) * ipow(std::min(Ri, Rj), 3);
        lapV = 0.0;
        return;
    }
    const double Dm = ipow(Ri - Rj, 2);
    w22  = 2.0 * kPi * Ri * Rj / r;
    Bij  = kPi * Ri * (ipow(Rj, 2) - ipow(r - Ri, 2)) / r;
    Bji  = kPi * Rj * (ipow(Ri, 2) - ipow(r - Rj, 2)) / r;
    V    = kPi * ipow(S - r, 2) * (ipow(r, 2) + 2.0 * r * S - 3.0 * Dm) / (12.0 * r);
    // lap V = (1/r) d^2(rV)/dr^2, with rV = (pi/12) p(r) and
    // p'' = 12 r^2 - 6 (S^2 + Dm).
    lapV = (kPi / 12.0) * (12.0 * ipow(r, 2) - 6.0 * (ipow(S, 2) + Dm)) / r;
}

}  // namespace

double dcf(Flavour flavour, const std::vector<double>& sigma,
                  const std::vector<double>& rho, int i, int j, double r) {
    if (sigma.size() != rho.size())
        throw std::invalid_argument("hsfmt::dcf: sigma and rho differ in length");
    const int ns = static_cast<int>(sigma.size());
    if (i < 0 || j < 0 || i >= ns || j >= ns)
        throw std::out_of_range("hsfmt::dcf: species index out of range");

    const double Ri = sigma[static_cast<std::size_t>(i)] / 2.0;
    const double Rj = sigma[static_cast<std::size_t>(j)] / 2.0;
    if (r >= Ri + Rj) return 0.0;

    double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0;
    for (int m = 0; m < ns; ++m) {
        const double R = sigma[static_cast<std::size_t>(m)] / 2.0;
        const double p = rho[static_cast<std::size_t>(m)];
        n0 += p;
        n1 += p * R;
        n2 += p * 4.0 * kPi * ipow(R, 2);
        n3 += p * (4.0 * kPi / 3.0) * ipow(R, 3);        // n3 = eta
    }
    const double v = 1.0 - n3;

    // ⚠ Delegated, not copied.  The extraction brought a second fmt_A_phi into
    // this file, and `hsfmt_phi` already had one -- two in one library.  Its
    // version also carries the SERIES expansion at the removable singularity,
    // which the copy did not, so this is a de-duplication and a numerical
    // improvement at small n3 at the same time.
    const AuxResult2 aux = fmt_aux2(n3, flavour);

    // Hessian of Phi at the bulk; the vector densities vanish in a uniform
    // fluid, so only these survive.
    const double Phi03 = 1.0 / v;
    const double Phi12 = aux.A;
    const double Phi13 = n2 * aux.dA;
    const double Phi23 = n1 * aux.dA + 3.0 * ipow(n2, 2) * aux.dphi;
    const double Phi22 = 6.0 * n2 * aux.phi;
    const double Phi33 = n0 / ipow(v, 2) + n1 * n2 * aux.ddA + ipow(n2, 3) * aux.ddphi;
    const double Phi_v1v2 = -aux.A;
    const double Phi_v2v2 = -6.0 * n2 * aux.phi;

    double w22, Bij, Bji, V, lapV;
    fmt_weights(Ri, Rj, r, w22, Bij, Bji, V, lapV);

    const double scal =
          Phi03 * (Bij / (4.0 * kPi * ipow(Ri, 2)) + Bji / (4.0 * kPi * ipow(Rj, 2)))
        + Phi12 * (w22 / (4.0 * kPi * Ri) + w22 / (4.0 * kPi * Rj))
        + Phi13 * (Bij / (4.0 * kPi * Ri) + Bji / (4.0 * kPi * Rj))
        + Phi23 * (Bij + Bji) + Phi22 * w22 + Phi33 * V;
    const double vec = lapV * (Phi_v1v2 * (1.0 / (4.0 * kPi * Ri)
                                         + 1.0 / (4.0 * kPi * Rj))
                               + Phi_v2v2);
    return -scal + vec;
}

}  // namespace hsfmt
