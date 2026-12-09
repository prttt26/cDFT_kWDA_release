#include "FMSA_YK_free_energy.hpp"

#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double ipow(double base, int e) { return std::pow(base, static_cast<double>(e)); }

double sum_seq(const Vector& v) {
    double s = 0.0;
    for (const double t : v) s += t;
    return s;
}

}  // namespace

// ═══════════════════════════════════════════════════════════════════════════
// Model-independent pieces
// ═══════════════════════════════════════════════════════════════════════════

double betaf_hs_fmt(const Vector& rho, const Vector& diag_r, FmtVersion version) {
    // Rosenfeld normalisation n2 = 4 pi Sum rho_k R_k^2, R_k = diag_r[k]/2.
    // In the bulk the vector densities vanish, so
    //
    //   beta F_HS/V = -n0 ln(1-n3) + n1 n2 A(n3) + n2^3 phi(n3)
    //
    // For WB1 this is term-for-term the historical closed form
    //   -n0 ln(1-n3) + n1 n2/(1-n3) + (n2^3/36pi)[ln(1-n3)/n3^2 + 1/(n3(1-n3)^2)]
    // since A = 1/(1-n3) and n2^3 phi_WB1 expands to exactly that bracket.
    // Verified to 0-1 ulp; routed through fmt_A_phi anyway so that this and
    // get_HS_FMT share one definition of A and phi.
    const std::size_t N = rho.size();
    Vector t0(N), t1(N), t2(N), t3(N);
    for (std::size_t k = 0; k < N; ++k) {
        const double R = diag_r[k] / 2.0;
        t0[k] = rho[k];
        t1[k] = rho[k] * R;
        t2[k] = rho[k] * ipow(R, 2);
        t3[k] = rho[k] * ipow(R, 3);
    }
    const double n0 = sum_seq(t0);
    const double n1 = sum_seq(t1);
    const double n2 = 4.0 * kPi * sum_seq(t2);
    const double n3 = (4.0 / 3.0) * kPi * sum_seq(t3);

    J2 A, phi;
    fmt_A_phi(n3, version, A, phi);
    return -n0 * std::log(1.0 - n3) + n1 * n2 * A.a + ipow(n2, 3) * phi.a;
}

double lj_bracket(double s) {
    return ipow(s, 12) / 9.0 - ipow(s, 6) / 3.0 + 2.0 * ipow(s, 3) / 9.0;
}

// ═══════════════════════════════════════════════════════════════════════════
// Hard-sphere reference
// ═══════════════════════════════════════════════════════════════════════════

double FMSAFreeEnergy::betaf_hs() const {
    // Honours the model's hs_fmt, so the free energy and get_HS_FMT are the
    // same functional.  They were not before 2026-07-31.
    return betaf_hs_fmt(f.rho, f.diag_r, f.hs_fmt);
}

// ═══════════════════════════════════════════════════════════════════════════
// Outcore region  r > R_ij
// ═══════════════════════════════════════════════════════════════════════════

double FMSAFreeEnergy::betaf1_outer() const {
    // -2 pi beta Sum_ij rho_i rho_j Sum_t k_bar_tij G0red_ij(z_tij)
    const int N = f.n_species, nt = f.n_tails;
    double tot = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double rho_ij = f.rho[static_cast<std::size_t>(i)]
                                * f.rho[static_cast<std::size_t>(j)];
            for (int t = 0; t < nt; ++t) {
                const std::size_t ts = static_cast<std::size_t>(t);
                tot += rho_ij * f.k_bare_matrices[ts](i, j)
                     * f.G0red_laplace_ij(i, j, f.z_matrices[ts](i, j));
            }
        }
    return -2.0 * kPi * f.beta * tot;
}

double FMSAFreeEnergy::betaf2_yk() const {
    // -pi beta Sum (rho_i rho_j/norm) k_bar G1L_shift(z), with
    // norm_ij = 2 pi sqrt(rho_i rho_j).  The 1/(2 pi sqrt(rho_i rho_j)) cancels
    // the same prefactor baked into G1L_shift, so this scales as rho^2.
    const int N = f.n_species, nt = f.n_tails;
    double term = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            // rho_i rho_j / (2 pi sqrt(rho_i rho_j)) = sqrt(rho_i rho_j)/(2 pi).
            // Written as the product, never the quotient: at a zero-density
            // component the quotient is 0/0, and that point is exactly where
            // get_excess_free_energy evaluates.
            const double param_ij = std::sqrt(f.rho[static_cast<std::size_t>(i)]
                                            * f.rho[static_cast<std::size_t>(j)])
                                  / (2.0 * kPi);
            for (int t = 0; t < nt; ++t) {
                const std::size_t ts = static_cast<std::size_t>(t);
                term += param_ij * f.k_bare_matrices[ts](i, j)
                      * f.get_G1L_ij_shift(f.z_matrices[ts](i, j), i, j);
            }
        }
    return -kPi * f.beta * term;
}

double FMSAFreeEnergy::betaf_outcore() const { return betaf1_outer() + betaf2_yk(); }

// ═══════════════════════════════════════════════════════════════════════════
// Incore region  r < R_ij -- LJ approximation
// ═══════════════════════════════════════════════════════════════════════════

double FMSAFreeEnergy::betaf1_inner() const {
    // -8 pi beta Sum rho_i rho_j eps_ij R_ij^3 LJ_ij * g0_ij(R_ij).
    //
    // Lecture notes Eqs. (160)/(168)/(181)/(186).  ⚠ THIS TERM IS A CANCELLATION,
    // NOT A REPLACEMENT, and the older wording here ("the TY mapping is undefined
    // there, so the full LJ form is used") invited the wrong reading twice in one
    // day on 2026-09-20.  What actually happens:
    //
    //   (166) DEFINES a1 with the integral running from SIGMA outward.
    //   (168) rewrites it with the outer integral running from R, justified by
    //         "g0 = 0 below R_ij, so the limit may be replaced" -- an argument
    //         that only holds for R >= sigma.  With the BH diameter R < sigma it
    //         LOWERS the limit instead, so the outer term over-extends into
    //         (R, sigma), where g0 is not zero.
    //   this term subtracts that over-extension back off:
    //
    //   a1_inner = 2 pi beta Sum rho_i rho_j g0(R) Int_sigma^R u_LJ r^2 dr
    //            = 2 pi beta Sum rho_i rho_j g0(R) * (-4 eps R^3 LJ)
    //
    // The minus sign is the INTEGRATION DIRECTION (Int_sigma^R = -Int_R^sigma for
    // R < sigma), NOT attraction: on that shell the LJ is repulsive, u > 0, and
    // Int_R^sigma u_LJ r^2 dr = +1.82e-02 at T* = 1.5.  The weight is g0 MULTIPLIED.
    //
    // ⚠ So the size of this term is the size of the WHOLE shell, not of a fit
    // error.  Measured: the two-Yukawa form reproduces the LJ shell integral to
    // 0.04-0.17 % over T* = 0.9..3.0 (I_2YK/I_LJ = 0.9996/0.9994/0.9993/0.9983,
    // cpp/research/cDFT_WDA_weight/data/shell_integrals_2yk_vs_lj.txt), so what
    // dropping this term (TailCore::kPureYukawa) actually changes is that
    // residual plus the over-extension -- which is why it is worth ~23 % in a
    // wall Gamma and NOT worth the 1409x its bare magnitude suggests.
    //
    // Consistency check that pins it: a2 carries pi where a1 carries 2 pi, and
    // g1 where a1 carries g0, over the SAME integral -- so betaf2_lj's
    // -4 pi beta Sum(...) g1 and this -8 pi beta Sum(...) g0 must, and now do,
    // have the same structure.
    const int N = f.n_species;
    const double param = 8.0 * kPi * f.beta;
    double contact = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double R_ij = f.radii(i, j);
            const double g0R = f.get_g0ij_contact(i, j);
            const double param_ij = f.rho[static_cast<std::size_t>(i)]
                                  * f.rho[static_cast<std::size_t>(j)]
                                  * f.eps_mix(i, j) * ipow(R_ij, 3);
            const double lj = lj_bracket(f.sig_mix(i, j) / R_ij);
            contact += param_ij * lj * g0R;
        }
    return -param * contact;
}

double FMSAFreeEnergy::betaf2_lj() const {
    // -4 pi beta Sum rho_i rho_j eps_ij g1_ij(R_ij) R_ij^3 LJ_ij
    const int N = f.n_species;
    double term = 0.0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double R_ij = f.radii(i, j);
            const double s = f.sig_mix(i, j) / R_ij;
            const double param_ij = f.rho[static_cast<std::size_t>(i)]
                                  * f.rho[static_cast<std::size_t>(j)]
                                  * f.eps_mix(i, j);
            const double lj_sum = ipow(R_ij, 3) * lj_bracket(s);
            term += 4.0 * param_ij * f.get_g1ij_contact(i, j) * lj_sum;
        }
    return -kPi * f.beta * term;
}

double FMSAFreeEnergy::betaf_incore_lj() const { return betaf1_inner() + betaf2_lj(); }

// ═══════════════════════════════════════════════════════════════════════════
// Totals and thermodynamics
// ═══════════════════════════════════════════════════════════════════════════

double FMSAFreeEnergy::get_free_energy() const {
    return betaf_hs() + betaf_incore_lj() + betaf_outcore();
}

double FMSAFreeEnergy::get_total_free_energy_density() const {
    // beta Phi = Sum rho_i (ln rho_i - 1) + beta f_ex.
    // rho ln rho -> 0 as rho -> 0, but the expression as written is 0*(-inf);
    // the limit is taken here so the pure reference states of
    // get_excess_free_energy stay finite.
    double betaf_id = 0.0;
    for (const double r : f.rho)
        betaf_id += (r > 0.0) ? r * (std::log(r) - 1.0) : 0.0;
    return betaf_id + get_free_energy();
}

double FMSAFreeEnergy::get_pressure(double delta) const {
    // beta P = rho* d(beta Phi)/d rho* - beta Phi, by central difference.
    // `delta` is RELATIVE: the displacement is delta*rho* (see step()).
    const double h = step(delta);
    Vector rho_p(f.x.size()), rho_m(f.x.size());
    for (std::size_t i = 0; i < f.x.size(); ++i) {
        rho_p[i] = f.x[i] * (f.rhostar + h);
        rho_m[i] = f.x[i] * (f.rhostar - h);
    }
    const double up = FMSAFreeEnergy(f.make_at_rho(rho_p)).get_total_free_energy_density();
    const double dn = FMSAFreeEnergy(f.make_at_rho(rho_m)).get_total_free_energy_density();
    const double dbetaf = (up - dn) / (2.0 * h);
    return f.rhostar * dbetaf - get_total_free_energy_density();
}

Vector FMSAFreeEnergy::get_chemical_potentials(double delta) const {
    // beta mu_i = d(beta f_ex)/d rho_i, excess part only.
    //
    // Central where it can be, one-sided at the boundary.  A central
    // difference on a component with rho_i < delta steps to a NEGATIVE
    // density, which the model cannot represent -- P_kernel takes
    // sqrt(rho_i rho_m), so C++ would return a silent NaN where Python raises.
    // rho_i = 0 is where get_excess_free_energy evaluates, so this is the
    // normal path, not a corner case.  The second-order forward formula
    // (-3f0 + 4f1 - f2)/(2 delta) keeps the boundary points as accurate as the
    // interior ones.
    const std::size_t N = f.rho.size();
    const double h = step(delta);
    Vector mu(N, 0.0);

    auto fe_at = [&](const Vector& rv) {
        return FMSAFreeEnergy(f.make_at_rho(rv)).get_free_energy();
    };

    for (std::size_t i = 0; i < N; ++i) {
        if (f.rho[i] - h >= 0.0) {
            Vector rp = f.rho, rm = f.rho;
            rp[i] += h;
            rm[i] -= h;
            mu[i] = (fe_at(rp) - fe_at(rm)) / (2.0 * h);
        } else {
            Vector r1 = f.rho, r2 = f.rho;
            r1[i] += h;
            r2[i] += 2.0 * h;
            mu[i] = (-3.0 * fe_at(f.rho) + 4.0 * fe_at(r1) - fe_at(r2)) / (2.0 * h);
        }
    }
    return mu;
}

Vector FMSAFreeEnergy::get_chemical_potentials_total(double delta) const {
    // beta mu_i = d(beta Phi)/d rho_i = ln rho_i + d(beta f_ex)/d rho_i.
    //
    // The ideal part is differentiated ANALYTICALLY: d/d rho_i Sum_j
    // rho_j (ln rho_j - 1) = ln rho_i.  Differencing it numerically adds ~1e-7
    // of truncation error to a term known in closed form, and cannot give the
    // right answer at rho_i = 0, where beta mu_i is genuinely -infinity.
    Vector mu = get_chemical_potentials(delta);
    for (std::size_t i = 0; i < mu.size(); ++i)
        mu[i] += std::log(f.rho[i]);          // rho_i = 0 -> -inf, as it should
    return mu;
}

double FMSAFreeEnergy::get_excess_free_energy() const {
    // beta a_ex = (beta f_mix - Sum_i beta f_{i,pure}(rho_i)) / rho*,
    // each pure reference state at the SAME partial density rho_i, so the
    // ideal contribution cancels exactly in the difference.
    //
    // Every one of those reference states has N-1 empty components, which is
    // what the de-normalised tables in FMSA_YK_dp exist for: without them each
    // term here is 0/0.
    const std::size_t N = f.rho.size();
    const double betaf_mix = get_free_energy();
    double betaf_pure = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!(f.rho[i] > 0.0)) continue;
        Vector rv(N, 0.0);
        rv[i] = f.rho[i];
        betaf_pure += FMSAFreeEnergy(f.make_at_rho(rv)).get_free_energy();
    }
    return (betaf_mix - betaf_pure) / f.rhostar;
}
