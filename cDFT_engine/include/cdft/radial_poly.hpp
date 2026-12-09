#pragma once
//  cdft::radial_poly -- radially symmetric weights that are piecewise POLYNOMIAL in 2 pi r w(r),
//  in closed form: the moment, the 3D radial transform, and the 1D planar stencil.
//
//  Written for Tarazona's density-dependent weight (w0, w1, w2 on [0, sigma) and [sigma, 2 sigma)),
//  whose w1 carries a sigma/r term -- which is exactly why the object is C(t) = 2 pi t w(t): that is
//  a polynomial on every piece, and every integral below is elementary.
//
//  Conventions (the engine's):
//    moment      Int w d^3r = 2 Int t C(t) dt
//    hat(k)      (4 pi/k) Int r sin(kr) w dr = (2/k) Int sin(kt) C(t) dt   (sine series at small k)
//    stencil_1d  K(d) = Int over cell d of ubar(s) ds,  ubar(s) = 2 pi Int_s^inf r w(r) dr,
//                the convention of TailConvolution (central cell twice its positive half).

#include <cstddef>
#include <vector>

namespace cdft {

/// C(t) = Sum_n c[n] t^n on [a, b).
struct PolyPiece {
    double a = 0.0, b = 0.0;
    std::vector<double> c;
};

double poly_pieces_moment(const std::vector<PolyPiece>& C);
double poly_pieces_hat(const std::vector<PolyPiece>& C, double k);
/// The stencil for cell width `dz`; `half` as TailConvolution sets it for a range max(b).
void poly_pieces_stencil_1d(const std::vector<PolyPiece>& C, double dz, int& half,
                            std::vector<double>& K, double& moment);
/// max b over the pieces.
double poly_pieces_range(const std::vector<PolyPiece>& C);

/// Tarazona's hard-sphere weights w_m (m = 0, 1, 2) for diameter `sigma`, as C = 2 pi r w:
///   w0 = 3/(4 pi sigma^3)                                       r < sigma
///   w1 = 0.475 - 0.648 x + 0.113 x^2                            r < sigma      (x = r/sigma)
///        0.288/x - 0.924 + 0.764 x - 0.187 x^2                  sigma < r < 2 sigma
///   w2 = 5 pi sigma^3/144 (6 - 12 x + 5 x^2)                    r < sigma
/// (P. Tarazona, Phys. Rev. A 31, 2672 (1985); the numbers as quoted throughout the WDA
/// literature).  w0 integrates to 1 and w2 to 0 exactly; the three-digit w1 integrates to
/// 5.33e-4 x 4 pi sigma^3 instead of 0, which would put the uniform fluid's rhobar off rho
/// and break the residual rungs' bulk stationarity -- so its core constant is shifted to make
/// the integral vanish exactly.  `w1_shift` returns that shift (-1.60e-3 on 0.475).
std::vector<PolyPiece> tarazona_weight_pieces(int m, double sigma, double* w1_shift = nullptr);

}  // namespace cdft
