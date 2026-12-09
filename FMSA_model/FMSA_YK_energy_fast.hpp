#pragma once
//  fmsa::EnergyRouteFast<N> -- FMSA's energy-route tail free energy density, the SAME function as
//  fmsa::energy_route_free_energy (FMSA_YK_energy_ad.hpp), restructured for evaluation at every cell of a profile
//  (FmsaBulkModel::set_tail_direct; user, 2026-11-27, feWDA line).
//
//  What changes against the reference template, and nothing else:
//    * every density-independent constant (the exponentials of s lambda, z lambda, s R; p1, p2, phi1 at each pole;
//      the 2 pi beta k_bare factors and their 1/(s + z) weights; the LJ weights of the in-core part) is computed once,
//      in the constructor, instead of at every call;
//    * the arrays are fixed-size (N species, known at compile time): no heap allocation per call;
//    * btilde_kl(s) is formed once per (pole, k, l) -- the reference recomputes it inside the k, l loop of every
//      (i, j, tail) term -- and its residue form once per (k, l).  Its four sums are one rank-one product per pole
//      slot, w(s) (delta_mk + rho_m A_km)(delta_ql + rho_q A_lq), whose factors do not depend on s: they are formed
//      once per slot.  This changes the order of the additions, so the result agrees with the reference to
//      rounding, not bit for bit;
//    * fmsa::Jet2<N> is a dedicated second-order forward jet (value, gradient, Hessian, closed-form product and
//      reciprocal) for the value + gradient + Hessian an engine evaluation asks for; the tensor jet ad::Jet<N, K>
//      still serves the third and fourth partials through the reference template.
//  Everything else is the reference's arithmetic term by term (test_fmsa_direct FD-7 gates the two against each other
//  on double, long double and ad::Jet<N, 2>).
#include "FMSA_YK_dp.hpp"
#include "FMSA_YK_energy_ad.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fmsa {

/// value, gradient and Hessian of a function of N variables, propagated in closed form; the Hessian is symmetric and
/// stored as its upper triangle, row by row (hess(i, j) reads either order)
template <int N>
struct Jet2 {
    static constexpr int kH = N * (N + 1) / 2;
    static constexpr int idx(int i, int j) { return i <= j ? i * N - i * (i - 1) / 2 + (j - i) : idx(j, i); }
    double v;
    std::array<double, N> g;
    std::array<double, kH> h;
    double hess(int i, int j) const { return h[static_cast<std::size_t>(idx(i, j))]; }
    /// uninitialised on purpose: the evaluator's fixed-size arrays are assigned entry by entry before any read, and
    /// zero-filling them at every call was measurable; every constant goes through Jet2(double)
    Jet2() {}   // NOLINT
    Jet2(double x) : v(x) { g.fill(0.0); h.fill(0.0); }   // NOLINT: a constant
    static Jet2 variable(double x, int i) { Jet2 r(x); r.g[static_cast<std::size_t>(i)] = 1.0; return r; }
    Jet2& operator+=(const Jet2& o) {
        v += o.v;
        for (int i = 0; i < N; ++i) g[i] += o.g[i];
        for (int i = 0; i < kH; ++i) h[i] += o.h[i];
        return *this;
    }
    Jet2& operator-=(const Jet2& o) {
        v -= o.v;
        for (int i = 0; i < N; ++i) g[i] -= o.g[i];
        for (int i = 0; i < kH; ++i) h[i] -= o.h[i];
        return *this;
    }
    Jet2& operator*=(double s) {
        v *= s;
        for (auto& x : g) x *= s;
        for (auto& x : h) x *= s;
        return *this;
    }
    Jet2 operator-() const { Jet2 r(*this); r *= -1.0; return r; }
};
template <int N> Jet2<N> operator+(Jet2<N> a, const Jet2<N>& b) { return a += b; }
template <int N> Jet2<N> operator-(Jet2<N> a, const Jet2<N>& b) { return a -= b; }
template <int N> Jet2<N> operator+(Jet2<N> a, double s) { a.v += s; return a; }
template <int N> Jet2<N> operator+(double s, Jet2<N> a) { a.v += s; return a; }
template <int N> Jet2<N> operator-(Jet2<N> a, double s) { a.v -= s; return a; }
template <int N> Jet2<N> operator-(double s, const Jet2<N>& a) { Jet2<N> r = -a; r.v += s; return r; }
template <int N> Jet2<N> operator*(Jet2<N> a, double s) { return a *= s; }
template <int N> Jet2<N> operator*(double s, Jet2<N> a) { return a *= s; }
template <int N> Jet2<N> operator*(const Jet2<N>& a, const Jet2<N>& b) {
    Jet2<N> r;
    r.v = a.v * b.v;
    for (int i = 0; i < N; ++i) r.g[i] = a.v * b.g[i] + b.v * a.g[i];
    int k = 0;
    for (int i = 0; i < N; ++i)
        for (int j = i; j < N; ++j, ++k)
            r.h[k] = a.v * b.h[k] + b.v * a.h[k] + a.g[i] * b.g[j] + b.g[i] * a.g[j];
    return r;
}
/// 1/a: value 1/v, gradient -g/v^2, Hessian -h/v^2 + 2 g g^T / v^3
template <int N> Jet2<N> reciprocal(const Jet2<N>& a) {
    Jet2<N> r;
    const double iv = 1.0 / a.v, iv2 = iv * iv, iv3 = iv2 * iv;
    r.v = iv;
    for (int i = 0; i < N; ++i) r.g[i] = -a.g[i] * iv2;
    int k = 0;
    for (int i = 0; i < N; ++i)
        for (int j = i; j < N; ++j, ++k) r.h[k] = -a.h[k] * iv2 + 2.0 * a.g[i] * a.g[j] * iv3;
    return r;
}
template <int N> double value_of(const Jet2<N>& a) { return a.v; }

namespace energy_fast_detail {
using ad::reciprocal;     // double, long double, ad::Jet
using fmsa::reciprocal;   // Jet2
using ad::value_of;
using fmsa::value_of;
}  // namespace energy_fast_detail

namespace energy_fast_detail {
/// X = A^-1 X and det A, the reference's energy_ad_detail::solve_det step for step on fixed-size arrays
template <int N, class T>
T solve_det_fixed(std::array<std::array<T, N>, N>& A, std::array<std::array<T, N>, N>& B) {
    T det(1.0);
    for (int k = 0; k < N; ++k) {
        int p = k;
        for (int r = k + 1; r < N; ++r)
            if (std::fabs(value_of(A[r][k])) > std::fabs(value_of(A[p][k]))) p = r;
        if (value_of(A[p][k]) == 0.0) throw std::domain_error("fmsa::EnergyRouteFast: singular I - M D");
        if (p != k) {
            std::swap(A[p], A[k]);
            std::swap(B[p], B[k]);
            det = -det;
        }
        det = det * A[k][k];
        const T inv = reciprocal(A[k][k]);
        for (int r = k + 1; r < N; ++r) {
            const T f = A[r][k] * inv;
            for (int c = k; c < N; ++c) A[r][c] = A[r][c] - f * A[k][c];
            for (int c = 0; c < N; ++c) B[r][c] = B[r][c] - f * B[k][c];
        }
    }
    for (int kk = N; kk-- > 0;)
        for (int c = 0; c < N; ++c) {
            T acc = B[kk][c];
            for (int j = kk + 1; j < N; ++j) acc = acc - A[kk][j] * B[j][c];
            B[kk][c] = acc * reciprocal(A[kk][kk]);
        }
    return det;
}
}  // namespace energy_fast_detail

template <int N>
class EnergyRouteFast {
public:
    static constexpr int kMaxPoles = 24, kMaxSlots = 24;
    EnergyRouteFast(const FMSA_YK_dp& model, EnergyRouteParts parts = {}) : parts_(parts) {
        using energy_ad_detail::kPi;
        if (model.n_species != N) throw std::invalid_argument("fmsa::EnergyRouteFast: species count mismatch");
        nt_ = model.n_tails;
        beta_ = model.beta;
        for (int i = 0; i < N; ++i) {
            sg_[i] = model.sigma[static_cast<std::size_t>(i)];
            for (int k = 0; k < 4; ++k) pw_[k][i] = std::pow(sg_[i], k);
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                R_[i][j] = model.radii(i, j);
                ss_[i][j] = sg_[i] * sg_[j];
            }
        auto zz = [&](int t, int i, int j) { return model.z_matrices[static_cast<std::size_t>(t)](i, j); };
        auto kb = [&](int t, int i, int j) { return model.k_bare_matrices[static_cast<std::size_t>(t)](i, j); };
        // the distinct pole values the reference's cache would be keyed on (exact doubles)
        auto index_of = [&](double s) {
            for (std::size_t a = 0; a < poles_.size(); ++a)
                if (poles_[a].s == s) return static_cast<int>(a);
            Pole p;
            p.s = s;
            for (int i = 0; i < N; ++i) {
                const double zs = s * sg_[i];
                p.p1[i] = (1.0 - zs - std::exp(-zs)) / (s * s);
                p.p2[i] = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (s * s * s);
                p.phi1[i] = p.p1[i];
                for (int j = 0; j < N; ++j) {
                    p.elam[i][j] = std::exp(-s * model.lambdas(i, j));
                    p.eR[i][j] = std::exp(-s * R_[i][j]);
                }
            }
            poles_.push_back(p);
            return static_cast<int>(poles_.size() - 1);
        };
        // pole slots (t, m, q) with z > 0: Ared = Ntilde(z) o e^{z lambda}
        slot_.assign(static_cast<std::size_t>(nt_ * N * N), -1);
        for (int t = 0; t < nt_; ++t)
            for (int m = 0; m < N; ++m)
                for (int q = 0; q < N; ++q) {
                    const double zv = zz(t, m, q);
                    if (!(zv > 0.0)) continue;
                    Slot sl;
                    sl.t = t; sl.m = m; sl.q = q; sl.z = zv;
                    sl.pole = index_of(zv);
                    sl.kr = 2.0 * kPi * beta_ * kb(t, m, q);
                    for (int i = 0; i < N; ++i)
                        for (int j = 0; j < N; ++j) sl.ezl[i][j] = std::exp(zv * model.lambdas(i, j));
                    slot_[static_cast<std::size_t>((t * N + m) * N + q)] = static_cast<int>(slots_.size());
                    slots_.push_back(sl);
                }
        // the out-core terms (i, j, t): the reference evaluates at s = z_t,ij whatever its sign
        if (parts_.outcore)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    for (int t = 0; t < nt_; ++t) {
                        Term tm;
                        tm.i = i; tm.j = j; tm.t = t;
                        tm.s = zz(t, i, j);
                        tm.pole = index_of(tm.s);
                        tm.kb = kb(t, i, j);
                        tm.esR = std::exp(tm.s * R_[i][j]);
                        terms_.push_back(tm);
                    }
        if (parts_.incore)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    red_[i][j] = sg_[i] * sg_[j] / (sg_[i] + sg_[j]);
                    lj_w_[i][j] = model.eps_mix(i, j) * std::pow(R_[i][j], 3)
                                * energy_ad_detail::lj_bracket(model.sig_mix(i, j) / R_[i][j]);
                }
        // btilde's weights: for each pole a and slot, Kr * 1/(s_a + z_slot); the residue form's weight is Kr * 1
        if (static_cast<int>(poles_.size()) > kMaxPoles || static_cast<int>(slots_.size()) > kMaxSlots)
            throw std::invalid_argument("fmsa::EnergyRouteFast: more poles or pole slots than its fixed capacity");
        wts_.assign(poles_.size() * slots_.size(), 0.0);
        for (std::size_t a = 0; a < poles_.size(); ++a)
            for (std::size_t k = 0; k < slots_.size(); ++k)
                wts_[a * slots_.size() + k] = slots_[k].kr * (1.0 / (poles_[a].s + slots_[k].z));
    }

    /// beta f_tail at species densities rho -- T = double, long double, Jet2<N>, ad::Jet<N, K>
    template <class T>
    T operator()(const T* rho) const {
        using namespace energy_fast_detail;
        using energy_ad_detail::kPi;
        const std::size_t np = poles_.size(), ns = slots_.size();
        T xi[4] = {T(0.0), T(0.0), T(0.0), T(0.0)};
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < N; ++i) xi[k] = xi[k] + rho[i] * pw_[k][i];
        const T vac = 1.0 - (kPi / 6.0) * xi[3];
        const T ivac = reciprocal(vac);
        T Q0[N][N], Qpp[N];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) Q0[i][j] = (2.0 * kPi) * ivac * (R_[i][j] + (kPi / 4.0) * xi[2] * ivac * ss_[i][j]);
            Qpp[i] = (2.0 * kPi) * ivac * (1.0 + (kPi / 2.0) * xi[2] * ivac * sg_[i]);
        }
        // Ntilde(s) = (I - M D)^-1 M and det(I - M D) at every pole
        using Sq = std::array<std::array<T, N>, N>;
        std::array<Sq, kMaxPoles> Ntil;
        std::array<T, kMaxPoles> det;
        for (std::size_t a = 0; a < np; ++a) {
            const Pole& p = poles_[a];
            Sq IMD;
            Sq& X = Ntil[a];
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    const T M = p.elam[i][j] * (p.p1[i] * Q0[i][j] + p.p2[i] * Qpp[j]);
                    X[i][j] = M;
                    IMD[i][j] = (i == j ? T(1.0) : T(0.0)) - M * rho[j];
                }
            det[a] = solve_det_fixed<N, T>(IMD, X);
        }
        // Ared at every slot
        std::array<Sq, kMaxSlots> A;
        for (std::size_t k = 0; k < ns; ++k)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) A[k][i][j] = Ntil[static_cast<std::size_t>(slots_[k].pole)][i][j] * slots_[k].ezl[i][j];
        // btilde_kl(s) = Sum_slots w_slot(s) (delta_mk + rho_m A_km)(delta_ql + rho_q A_lq): the reference's four sums
        // (the slot's own pair, its row, its column, and the double sum) are this rank-one product expanded, and the
        // product does not depend on s -- so it is formed once per slot and every pole's btilde is a weighted sum
        std::array<Sq, kMaxSlots> UV;
        for (std::size_t k = 0; k < ns; ++k) {
            const int m = slots_[k].m, q = slots_[k].q;
            T u[N], v[N];
            for (int i = 0; i < N; ++i) {
                u[i] = (i == m ? T(1.0) : T(0.0)) + rho[m] * A[k][i][m];
                v[i] = (i == q ? T(1.0) : T(0.0)) + rho[q] * A[k][i][q];
            }
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) UV[k][i][j] = u[i] * v[j];
        }
        auto btilde_all = [&](const double* w, Sq& B) {
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) B[i][j] = T(0.0);
            for (std::size_t k = 0; k < ns; ++k)
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < N; ++j) B[i][j] += w[k] * UV[k][i][j];
        };
        T out(0.0);
        if (parts_.outcore) {
            // Btilde_kl(s_a) = e^{-s R_kl} btilde_kl(s_a), once per pole
            std::array<Sq, kMaxPoles> Bt;
            for (std::size_t a = 0; a < np; ++a) {
                btilde_all(&wts_[a * ns], Bt[a]);
                for (int k = 0; k < N; ++k)
                    for (int l = 0; l < N; ++l) Bt[a][k][l] = poles_[a].eR[k][l] * Bt[a][k][l];
            }
            const T Acoef = 1.0 + (kPi / 2.0) * xi[3] * ivac;
            std::array<T, kMaxPoles> ivd;   // 1/(vac det(I - M D)) per pole: one reciprocal, not one per term
            for (std::size_t a = 0; a < np; ++a) ivd[a] = reciprocal(vac * det[a]);
            T f1(0.0), f2(0.0);
            for (const Term& tm : terms_) {
                const int i = tm.i, j = tm.j;
                const std::size_t a = static_cast<std::size_t>(tm.pole);
                const double s = tm.s;
                const T rr = rho[i] * rho[j];
                T mix(0.0);
                for (int m = 0; m < N; ++m)
                    mix = mix + rho[m] * (poles_[a].phi1[m] * (sg_[m] - sg_[i]) * (sg_[m] - sg_[j]));
                const T num = Acoef * (1.0 / (s * s)) + (R_[i][j] + (kPi / 4.0) * xi[2] * ivac * ss_[i][j]) * (1.0 / s)
                            + (kPi / 2.0) * ivac * mix * (1.0 / s);
                f1 = f1 + rr * tm.kb * (num * ivd[a]);
                T left[N], right[N];
                for (int k = 0; k < N; ++k) {
                    left[k] = (k == i ? T(1.0) : T(0.0)) + Ntil[a][k][i] * rho[k];
                    right[k] = (k == j ? T(1.0) : T(0.0)) + rho[k] * Ntil[a][k][j];
                }
                T Hr(0.0);
                for (int k = 0; k < N; ++k)
                    for (int l = 0; l < N; ++l) Hr = Hr + left[k] * Bt[a][k][l] * right[l];
                f2 = f2 + rr * (tm.kb * tm.esR) * Hr;
            }
            out = out + (-2.0 * kPi * beta_) * f1 + (-0.5 * beta_) * f2;
        }
        if (parts_.incore) {
            std::array<double, kMaxSlots> wres{};
            for (std::size_t k = 0; k < ns; ++k) wres[k] = slots_[k].kr * 1.0;
            Sq Bres;
            btilde_all(wres.data(), Bres);
            const T z2 = (kPi / 6.0) * xi[2];
            T c1(0.0), c2(0.0);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    const double red = red_[i][j];
                    const T g0 = ivac + 3.0 * red * z2 * ivac * ivac + 2.0 * red * red * z2 * z2 * ivac * ivac * ivac;
                    const T g1 = Bres[i][j] * (1.0 / (2.0 * kPi * R_[i][j]));
                    const T rr = rho[i] * rho[j];
                    c1 = c1 + rr * (lj_w_[i][j] * g0);
                    c2 = c2 + rr * (lj_w_[i][j] * g1);
                }
            out = out + (-8.0 * kPi * beta_) * c1 + (-4.0 * kPi * beta_) * c2;
        }
        return out;
    }

private:
    struct Pole {
        double s = 0.0;
        double p1[N] = {}, p2[N] = {}, phi1[N] = {};
        double elam[N][N] = {}, eR[N][N] = {};
    };
    struct Slot {
        int t = 0, m = 0, q = 0, pole = 0;
        double z = 0.0, kr = 0.0;
        double ezl[N][N] = {};
    };
    struct Term {
        int i = 0, j = 0, t = 0, pole = 0;
        double s = 0.0, kb = 0.0, esR = 0.0;
    };
    EnergyRouteParts parts_;
    int nt_ = 0;
    double beta_ = 0.0;
    double sg_[N] = {}, pw_[4][N] = {}, R_[N][N] = {}, ss_[N][N] = {}, red_[N][N] = {}, lj_w_[N][N] = {};
    std::vector<Pole> poles_;
    std::vector<Slot> slots_;
    std::vector<int> slot_;
    std::vector<Term> terms_;
    std::vector<double> wts_;
};

}  // namespace fmsa
