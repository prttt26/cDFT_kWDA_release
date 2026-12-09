#pragma once
//  fmsa::energy_route_free_energy<T> -- FMSA's energy-route free energy density (the tail part FMSAFreeEnergy
//  calls betaf_outcore + betaf_incore_lj) as a template on the scalar, for automatic differentiation in the
//  densities with ad::Jet (cpp/AUTODIFF/ad_jet.hpp).
//
//  ── an INDEPENDENT implementation, not a templated copy ───────────────────
//  FMSA_YK_dp and FMSAFreeEnergy are left exactly as they were: every number they produce is bit-identical, and
//  this file is a second path to the same function, checked against them (test_energy_ad, AD-1).  It is written in
//  the de-normalised ("reduced") form throughout, for two reasons:
//    * FMSA_YK_dp builds its propagators with sqrt(rho_i rho_j) and cancels it against 1/sqrt(rho_i rho_j) later.
//      The root is not differentiable at rho_i = 0 -- a table's edge nodes sit exactly there -- so a jet through
//      the direct form would be wrong (infinite) on the edges, not merely inaccurate.
//    * Removed analytically, the free energy is RATIONAL in the densities (every exponential has a
//      density-independent argument: s, sigma, R_ij, lambda_ij are fixed), so a Jet needs only + - * /.
//
//  ── the identities used (FMSA_YK_dp.hpp, "the de-normalised twin") ───────
//  With D = diag(rho), M(s)_ij = e^{-s lambda_ij} [p1_i(s) Q0_ij + p2_i(s) Qpp_j] and Qhat0(s) = I - D^1/2 M D^1/2:
//      det Qhat0 = det(I - M D)                                   (Sylvester)
//      Qhat0^-1  = I + D^1/2 Ntilde D^1/2,   Ntilde = (I - M D)^-1 M
//  so the bare propagator at a pole is A = D^1/2 (Ntilde o e^{z lambda}) D^1/2 = D^1/2 Ared D^1/2, the b-table is
//  b_ij(s) = sqrt(rho_i rho_j) btilde_ij(s), and the energy-route kernel H = Qhat0^-T B Qhat0^-1 is
//      H = D^1/2 Hr D^1/2,   Hr = (I + Ntilde^T D) Btilde (I + D Ntilde),   Btilde_kl = e^{-s R_kl} btilde_kl(s)
//  Then, term by term against FMSA_YK_free_energy.cpp:
//      betaf1_outer = -2 pi beta Sum rho_i rho_j k_t,ij num_ij(z) / (vac det(I - M D)(z)),   z = z_t,ij
//      betaf2_yk    = -(beta/2) Sum rho_i rho_j k_t,ij e^{z R_ij} Hr_ij(z)     (param_ij H_ij = rho_i rho_j Hr_ij/2pi)
//      betaf1_inner = -8 pi beta Sum rho_i rho_j eps_ij R_ij^3 LJ(sig_ij/R_ij) g0_ij
//      betaf2_lj    = -4 pi beta Sum rho_i rho_j eps_ij R_ij^3 LJ(sig_ij/R_ij) g1_ij,  g1_ij = Sum btilde residues/(2pi R)
//  The mean field (FmsaBulkModel's subtraction) and the hard spheres are not here: the caller's business.
//
//  Scope: the ENERGY route only.  FmsaBulkModel's compressibility route (TailRoute::kCompressibility) integrates
//  table moments and is not covered -- a consumer must refuse it, not fall back.
#include "FMSA_YK_dp.hpp"
#include "ad_jet.hpp"   // cpp/AUTODIFF, shared with MSA_exact / SCOZA_model

#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace fmsa {

namespace energy_ad_detail {

using ad::reciprocal;
using ad::value_of;

constexpr double kPi = 3.14159265358979323846;

template <class T>
using Mat = std::vector<std::vector<T>>;

/// X = A^-1 B and det A for small N, Gaussian elimination with partial pivoting on the order-0 value
template <class T>
T solve_det(Mat<T> A, Mat<T>* B) {
    const std::size_t n = A.size();
    T det(1.0);
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t r = k + 1; r < n; ++r)
            if (std::fabs(value_of(A[r][k])) > std::fabs(value_of(A[p][k]))) p = r;
        if (value_of(A[p][k]) == 0.0) throw std::domain_error("fmsa::energy_route_free_energy: singular I - M D");
        if (p != k) {
            std::swap(A[p], A[k]);
            if (B) std::swap((*B)[p], (*B)[k]);
            det = -det;
        }
        det = det * A[k][k];
        const T inv = reciprocal(A[k][k]);
        for (std::size_t r = k + 1; r < n; ++r) {
            const T f = A[r][k] * inv;
            for (std::size_t c = k; c < n; ++c) A[r][c] = A[r][c] - f * A[k][c];
            if (B) for (std::size_t c = 0; c < (*B)[r].size(); ++c) (*B)[r][c] = (*B)[r][c] - f * (*B)[k][c];
        }
    }
    if (B)
        for (std::size_t kk = n; kk-- > 0;) {
            for (std::size_t c = 0; c < (*B)[kk].size(); ++c) {
                T acc = (*B)[kk][c];
                for (std::size_t j = kk + 1; j < n; ++j) acc = acc - A[kk][j] * (*B)[j][c];
                (*B)[kk][c] = acc * reciprocal(A[kk][kk]);
            }
        }
    return det;
}

inline double lj_bracket(double s) {
    return std::pow(s, 12) / 9.0 - std::pow(s, 6) / 3.0 + 2.0 * std::pow(s, 3) / 9.0;
}

}  // namespace energy_ad_detail

/// Which parts of the tail free energy to return.
struct EnergyRouteParts {
    bool outcore = true;   ///< betaf1_outer + betaf2_yk
    bool incore = true;    ///< betaf1_inner + betaf2_lj (FmsaBulkModel's TailCore::kPureYukawa drops it)
};

/// beta f_tail(rho) = betaf_outcore (+ betaf_incore_lj) at species densities `rho`, with every density-independent
/// constant (diameters, mixing, Yukawa ranges and amplitudes, beta) taken from `model` -- any state of it.
template <class T>
T energy_route_free_energy(const FMSA_YK_dp& model, const std::vector<T>& rho, EnergyRouteParts parts = {}) {
    using namespace energy_ad_detail;
    const int N = model.n_species, nt = model.n_tails;
    if (static_cast<int>(rho.size()) != N) throw std::invalid_argument("fmsa::energy_route_free_energy: one density per species");
    const std::size_t n = static_cast<std::size_t>(N);
    const Vector& sg = model.sigma;
    const double beta = model.beta;

    // xi_n, vac, the Baxter Q-factors
    T xi[4] = {T(0.0), T(0.0), T(0.0), T(0.0)};
    for (int k = 0; k < 4; ++k)
        for (std::size_t i = 0; i < n; ++i) xi[k] = xi[k] + rho[i] * std::pow(sg[i], k);
    const T vac = 1.0 - (kPi / 6.0) * xi[3];
    const T ivac = reciprocal(vac);
    Mat<T> Q0(n, std::vector<T>(n, T(0.0)));
    std::vector<T> Qpp(n, T(0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            Q0[i][j] = (2.0 * kPi) * ivac * (model.radii(static_cast<int>(i), static_cast<int>(j))
                                             + (kPi / 4.0) * xi[2] * ivac * (sg[i] * sg[j]));
        Qpp[i] = (2.0 * kPi) * ivac * (1.0 + (kPi / 2.0) * xi[2] * ivac * sg[i]);
    }

    // M(s), Ntilde(s) = (I - M D)^-1 M and det(I - M D), cached per s
    struct AtS { Mat<T> Ntil; T det; };
    std::map<double, AtS> cache;
    auto at = [&](double s) -> const AtS& {
        auto it = cache.find(s);
        if (it != cache.end()) return it->second;
        Mat<T> M(n, std::vector<T>(n, T(0.0))), IMD(n, std::vector<T>(n, T(0.0)));
        for (std::size_t i = 0; i < n; ++i) {
            const double zs = s * sg[i];
            const double p1 = (1.0 - zs - std::exp(-zs)) / (s * s);
            const double p2 = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (s * s * s);
            for (std::size_t j = 0; j < n; ++j)
                M[i][j] = std::exp(-s * model.lambdas(static_cast<int>(i), static_cast<int>(j)))
                        * (p1 * Q0[i][j] + p2 * Qpp[j]);
        }
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) IMD[i][j] = (i == j ? T(1.0) : T(0.0)) - M[i][j] * rho[j];
        Mat<T> X = M;
        const T d = solve_det(IMD, &X);
        return cache.emplace(s, AtS{std::move(X), d}).first->second;
    };

    // Ared at every active pole slot (t, m, n): Ntilde(z) o e^{z lambda}
    std::vector<std::vector<std::vector<Mat<T>>>> ared(static_cast<std::size_t>(nt),
        std::vector<std::vector<Mat<T>>>(n, std::vector<Mat<T>>(n)));
    for (int t = 0; t < nt; ++t)
        for (std::size_t m = 0; m < n; ++m)
            for (std::size_t q = 0; q < n; ++q) {
                const double zv = model.z_matrices[static_cast<std::size_t>(t)](static_cast<int>(m), static_cast<int>(q));
                if (!(zv > 0.0)) continue;
                const Mat<T>& Nt = at(zv).Ntil;
                Mat<T> A(n, std::vector<T>(n, T(0.0)));
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j)
                        A[i][j] = Nt[i][j] * std::exp(zv * model.lambdas(static_cast<int>(i), static_cast<int>(j)));
                ared[static_cast<std::size_t>(t)][m][q] = std::move(A);
            }
    auto Kr = [&](int t, std::size_t i, std::size_t j) {
        return 2.0 * kPi * beta * model.k_bare_matrices[static_cast<std::size_t>(t)](static_cast<int>(i), static_cast<int>(j));
    };
    auto zz = [&](int t, std::size_t i, std::size_t j) {
        return model.z_matrices[static_cast<std::size_t>(t)](static_cast<int>(i), static_cast<int>(j));
    };
    // btilde_kl(s) (residue = true: the sum of its residues, s -> infinity of s btilde)
    auto btilde = [&](std::size_t k, std::size_t l, double s, bool residue) {
        T b(0.0);
        auto w = [&](double zv) { return residue ? 1.0 : 1.0 / (s + zv); };
        for (int t = 0; t < nt; ++t) {
            if (zz(t, k, l) > 0.0) b = b + Kr(t, k, l) * w(zz(t, k, l));
            for (std::size_t q = 0; q < n; ++q)
                if (zz(t, k, q) > 0.0)
                    b = b + (Kr(t, k, q) * w(zz(t, k, q))) * (rho[q] * ared[static_cast<std::size_t>(t)][k][q][l][q]);
            for (std::size_t m = 0; m < n; ++m)
                if (zz(t, m, l) > 0.0)
                    b = b + (Kr(t, m, l) * w(zz(t, m, l))) * (rho[m] * ared[static_cast<std::size_t>(t)][m][l][k][m]);
            for (std::size_t m = 0; m < n; ++m)
                for (std::size_t q = 0; q < n; ++q)
                    if (zz(t, m, q) > 0.0) {
                        const Mat<T>& A = ared[static_cast<std::size_t>(t)][m][q];
                        b = b + (Kr(t, m, q) * w(zz(t, m, q))) * (rho[m] * rho[q] * A[k][m] * A[l][q]);
                    }
        }
        return b;
    };

    T out(0.0);
    if (parts.outcore) {
        const T Acoef = 1.0 + (kPi / 2.0) * xi[3] * ivac;
        T f1(0.0), f2(0.0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const T rr = rho[i] * rho[j];
                const double R = model.radii(static_cast<int>(i), static_cast<int>(j));
                for (int t = 0; t < nt; ++t) {
                    const double s = zz(t, i, j);
                    const double kb = model.k_bare_matrices[static_cast<std::size_t>(t)](static_cast<int>(i), static_cast<int>(j));
                    const AtS& a = at(s);
                    // betaf1_outer: G0red_ij(s) = num_ij(s) / (vac det(I - M D)(s))
                    T mix(0.0);
                    for (std::size_t m = 0; m < n; ++m) {
                        const double zs = s * sg[m];
                        const double phi1 = (1.0 - zs - std::exp(-zs)) / (s * s);
                        mix = mix + rho[m] * (phi1 * (sg[m] - sg[i]) * (sg[m] - sg[j]));
                    }
                    const T num = Acoef * (1.0 / (s * s)) + (R + (kPi / 4.0) * xi[2] * ivac * (sg[i] * sg[j])) * (1.0 / s)
                                + (kPi / 2.0) * ivac * mix * (1.0 / s);
                    f1 = f1 + rr * kb * (num * reciprocal(vac * a.det));
                    // betaf2_yk: Hr_ij(s) = [(I + Ntilde^T D) Btilde (I + D Ntilde)]_ij
                    std::vector<T> left(n, T(0.0)), right(n, T(0.0));   // row i of (I + N^T D), column j of (I + D N)
                    for (std::size_t k = 0; k < n; ++k) {
                        left[k] = (k == i ? T(1.0) : T(0.0)) + a.Ntil[k][i] * rho[k];
                        right[k] = (k == j ? T(1.0) : T(0.0)) + rho[k] * a.Ntil[k][j];
                    }
                    T Hr(0.0);
                    for (std::size_t k = 0; k < n; ++k)
                        for (std::size_t l = 0; l < n; ++l) {
                            const double Rkl = model.radii(static_cast<int>(k), static_cast<int>(l));
                            Hr = Hr + left[k] * (std::exp(-s * Rkl) * btilde(k, l, s, false)) * right[l];
                        }
                    f2 = f2 + rr * (kb * std::exp(s * R)) * Hr;
                }
            }
        out = out + (-2.0 * kPi * beta) * f1 + (-0.5 * beta) * f2;
    }
    if (parts.incore) {
        const T z2 = (kPi / 6.0) * xi[2];
        T c1(0.0), c2(0.0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const double R = model.radii(static_cast<int>(i), static_cast<int>(j));
                const double red = sg[i] * sg[j] / (sg[i] + sg[j]);
                const T g0 = ivac + 3.0 * red * z2 * ivac * ivac + 2.0 * red * red * z2 * z2 * ivac * ivac * ivac;
                const T g1 = btilde(i, j, 0.0, true) * (1.0 / (2.0 * kPi * R));
                const double w = model.eps_mix(static_cast<int>(i), static_cast<int>(j)) * std::pow(R, 3)
                               * lj_bracket(model.sig_mix(static_cast<int>(i), static_cast<int>(j)) / R);
                const T rr = rho[i] * rho[j];
                c1 = c1 + rr * (w * g0);
                c2 = c2 + rr * (w * g1);
            }
        out = out + (-8.0 * kPi * beta) * c1 + (-4.0 * kPi * beta) * c2;
    }
    return out;
}

}  // namespace fmsa
