#include "FMSA_YK_dp.hpp"

#include "hs_fmt.hpp"
#include "hsfmt_phi.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

constexpr double kPi  = 3.14159265358979323846;
constexpr double kInf = std::numeric_limits<double>::infinity();

// numpy's `arr ** n` for a scalar n is np.power, i.e. libm pow -- NOT repeated
// multiplication.  Measured on 20000 samples: t**4 agrees with pow(t,4) in
// every case, and disagrees with (t*t)*(t*t) in 52% of them.  So every integer
// power here goes through pow, deliberately.
inline double ipow(double base, int e) { return std::pow(base, static_cast<double>(e)); }

// Sequential accumulation from 0.0, matching numpy's np.sum for n < 8 (below
// that size it does not switch to pairwise summation).
double sum_seq(const Vector& v) {
    double s = 0.0;
    for (const double t : v) s += t;
    return s;
}

// Broadcast an optional override to length n, matching Python's `_to_arr`:
// a single value is repeated, anything else is taken as-is.
Vector to_arr(const Vector& v, int n) {
    if (v.empty()) return {};
    if (v.size() == 1) return Vector(static_cast<std::size_t>(n), v[0]);
    return v;
}

}  // namespace

// ═══════════════════════════════════════════════════════════════════════════
// Second-order jet
// ═══════════════════════════════════════════════════════════════════════════

J2 operator+(const J2& x, const J2& y) { return {x.a + y.a, x.b + y.b, x.c + y.c}; }
J2 operator-(const J2& x) { return {-x.a, -x.b, -x.c}; }

// Python computes a − b as a + (−b); in IEEE that is bit-identical to a − b.
J2 operator-(const J2& x, const J2& y) { return x + (-y); }

J2 operator*(const J2& x, const J2& y) {
    return {x.a * y.a,
            x.a * y.b + x.b * y.a,
            x.a * y.c + 2.0 * x.b * y.b + x.c * y.a};
}

J2 operator/(const J2& x, const J2& y) {
    const double q  = x.a / y.a;
    const double q1 = (x.b - q * y.b) / y.a;
    const double q2 = (x.c - 2.0 * q1 * y.b - q * y.c) / y.a;
    return {q, q1, q2};
}

J2 log(const J2& x) {
    return {std::log(x.a), x.b / x.a, x.c / x.a - (x.b / x.a) * (x.b / x.a)};
}

// FMT auxiliary functions of n₃ = eta, with exact derivatives, for
//
//   Φ = −n₀·ln(1−n₃) + (n₁n₂ − n_v1·n_v2)·A(n₃) + (n₂³ − 3n₂ n_v2·n_v2)·φ(n₃)
//
// wb1 -- White Bear I:  A = 1/(1−n₃),
//        φ = [n₃ + (1−n₃)²ln(1−n₃)] / (36π n₃²(1−n₃)²)
// wb2 -- White Bear II: A = (1 + φ₂/3)/(1−n₃),  φ = (1 − φ₃/3)/(24π(1−n₃)²)
// Both reduce to Rosenfeld as n₃ → 0 and reproduce Carnahan-Starling exactly
// for the pure fluid.
void fmt_A_phi(double xv, FmtVersion version, J2& A_out, J2& phi_out) {
    // Delegated to `hs_fmt`, the layer below this project and cDFT_engine.
    // Two reasons beyond removing a duplicate: that version carries the SERIES
    // expansion at the removable singularity, which this one never had, and it
    // is the same object the engine's Phi uses -- so "the FMT functional" now
    // means one implementation across the whole build rather than three.
    hsfmt::Flavour f = hsfmt::Flavour::kWB2;
    switch (version) {
        case FmtVersion::kRosenfeld: f = hsfmt::Flavour::kRosenfeld; break;
        case FmtVersion::kWB1:       f = hsfmt::Flavour::kWB1;       break;
        case FmtVersion::kWB2:       f = hsfmt::Flavour::kWB2;       break;
    }
    const hsfmt::AuxResult2 a = hsfmt::fmt_aux2(xv, f);
    A_out   = J2(a.A,   a.dA,   a.ddA);
    phi_out = J2(a.phi, a.dphi, a.ddphi);
}

// ═══════════════════════════════════════════════════════════════════════════
// Construction
// ═══════════════════════════════════════════════════════════════════════════

Matrix FMSA_YK_dp::bh_diameters(const Matrix& sig_mix_, const Matrix& eps_mix_,
                                double beta_) {
    const Eigen::Index n = sig_mix_.rows();
    Matrix d(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j) {
            const double t = 1.0 / (beta_ * eps_mix_(i, j));   // T* of THIS pair
            d(i, j) = sig_mix_(i, j) * (1.0 + 0.2977 * t)
                    / (1.0 + 0.33163 * t + 0.0010477 * ipow(t, 2));
        }
    return d;
}

FMSA_YK_dp::FMSA_YK_dp(const Vector& sig_pure_, const Vector& eps_pure_,
                       const Vector& x_, double rhostar_, double tstar_,
                       int n_tails_, const Vector& z_, const Vector& k_,
                       InputType input_type_, const Vector& d_pure_,
                       FmtVersion hs_fmt_, bool verbose)
    : n_species(static_cast<int>(sig_pure_.size())),
      n_tails(n_tails_),
      sig_pure(sig_pure_), eps_pure(eps_pure_), x(x_),
      rhostar(rhostar_), tstar(tstar_), beta(1.0 / tstar_),
      hs_fmt(hs_fmt_),
      z_input(z_), k_input(k_), d_pure_input(d_pure_),
      input_type(input_type_) {
    const int N = n_species;
    if (static_cast<int>(eps_pure_.size()) != N || static_cast<int>(x_.size()) != N)
        throw std::invalid_argument("FMSA_YK_dp: sig_pure, eps_pure and x must "
                                    "have the same length");

    // Lorentz-Berthelot mixing
    sig_mix.resize(N, N);
    eps_mix.resize(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            sig_mix(i, j) = 0.5 * (sig_pure[i] + sig_pure[j]);
            eps_mix(i, j) = std::sqrt(eps_pure[i] * eps_pure[j]);
        }

    // Hard cores.  d_pure lets the caller pin the cores while sig_pure/eps_pure
    // stay LJ, so the TAIL is still parameterised off sigma_LJ; input_type=kBH
    // cannot express that (there sig_mix IS the diameter matrix, which reads
    // z 3.4% high and k_bare 12.2% low for an LJ fluid).
    if (!d_pure_.empty()) {
        d_bh.resize(N, N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) d_bh(i, j) = 0.5 * (d_pure_[i] + d_pure_[j]);
    } else if (input_type_ == InputType::kLJ) {
        d_bh = bh_diameters(sig_mix, eps_mix, beta);
    } else {
        d_bh = sig_mix;
    }

    sigma.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) sigma[static_cast<std::size_t>(i)] = d_bh(i, i);
    diag_r = sigma;

    radii.resize(N, N);
    lambdas.resize(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            radii(i, j) = 0.5 * (sigma[static_cast<std::size_t>(i)]
                               + sigma[static_cast<std::size_t>(j)]);
            // ANTISYMMETRIC and index-REVERSED: Python writes
            // 0.5*(sigma[None,:] - sigma[:,None]), whose [i][j] entry is
            // (sigma_j - sigma_i)/2.  Writing it the other way round flips the
            // sign of every q-kernel support and is invisible at sigma_i=sigma_j.
            lambdas(i, j) = 0.5 * (sigma[static_cast<std::size_t>(j)]
                                 - sigma[static_cast<std::size_t>(i)]);
        }

    rho.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) rho[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] * rhostar;

    xi.assign(4, 0.0);
    for (int n = 0; n < 4; ++n) {
        Vector terms(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i)
            terms[static_cast<std::size_t>(i)] =
                rho[static_cast<std::size_t>(i)] * ipow(sigma[static_cast<std::size_t>(i)], n);
        xi[static_cast<std::size_t>(n)] = sum_seq(terms);
    }
    eta = (kPi / 6.0) * xi[3];
    vac = 1.0 - eta;

    // HS Baxter Q-factors
    Q0.resize(N, N);
    Qpp.assign(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j)
            Q0(i, j) = (2.0 * kPi / vac)
                     * (radii(i, j) + (kPi * xi[2] / (4.0 * vac))
                        * sigma[static_cast<std::size_t>(i)] * sigma[static_cast<std::size_t>(j)]);
        Qpp[static_cast<std::size_t>(i)] =
            (2.0 * kPi / vac) * (1.0 + (kPi * xi[2] / (2.0 * vac))
                                 * sigma[static_cast<std::size_t>(i)]);
    }

    // Yukawa ranges and amplitudes (identical conventions to FMSA_GA_matrix_mix)
    z_matrices.assign(static_cast<std::size_t>(n_tails), Matrix::Zero(N, N));
    k_bare_matrices.assign(static_cast<std::size_t>(n_tails), Matrix::Zero(N, N));
    K_matrices.assign(static_cast<std::size_t>(n_tails), Matrix::Zero(N, N));

    const Vector z_arr = z_.empty()
        ? (n_tails == 1 ? Vector{1.791} : Vector{2.9637, 14.0167})
        : to_arr(z_, n_tails == 1 ? 1 : n_tails);
    const Vector k_arr = to_arr(k_, n_tails);
    const double k0_fac = 2.1714;

    if (n_tails == 1) {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                z_matrices[0](i, j) = z_arr[0] / radii(i, j);
        const double k_amp = k_arr.empty() ? 1.0 : k_arr[0];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                k_bare_matrices[0](i, j) = k_amp * eps_mix(i, j) * radii(i, j);
    } else {
        for (int t = 0; t < n_tails; ++t)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    z_matrices[static_cast<std::size_t>(t)](i, j) =
                        z_arr[static_cast<std::size_t>(t)] / sig_mix(i, j);
        for (int t = 0; t < n_tails; ++t) {
            const std::size_t ts = static_cast<std::size_t>(t);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    const double shift =
                        std::exp(z_matrices[ts](i, j) * (sig_mix(i, j) - radii(i, j)));
                    if (!k_arr.empty())
                        k_bare_matrices[ts](i, j) =
                            k_arr[ts] * sig_mix(i, j) * eps_mix(i, j) * shift;
                    else {
                        const double sign = (t == 0) ? 1.0 : -1.0;
                        k_bare_matrices[ts](i, j) =
                            sign * k0_fac * sig_mix(i, j) * eps_mix(i, j) * shift;
                    }
                }
        }
    }

    for (int t = 0; t < n_tails; ++t) {
        const std::size_t ts = static_cast<std::size_t>(t);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                const double rho_sq = std::sqrt(rho[static_cast<std::size_t>(i)]
                                              * rho[static_cast<std::size_t>(j)]);
                K_matrices[ts](i, j) = 2.0 * kPi * beta * rho_sq * k_bare_matrices[ts](i, j);
            }
    }

    for (const double rv : rho)
        if (!(rv > 0.0)) has_empty_component = true;

    build_b_tables();
    build_closed_form();
    if (has_empty_component) build_closed_form_red();

    if (verbose) {
        std::size_t npc = 0;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) npc += w_pieces[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)].size();
        std::printf("FMSA_YK_dp: N=%d, n_tails=%d, eta=%.4f, closed form: %zu "
                    "poly-exp pieces\n", N, n_tails, eta, npc);
    }
}

FMSA_YK_dp FMSA_YK_dp::make_at_rho(const Vector& rho_vec) const {
    if (rho_vec.size() != static_cast<std::size_t>(n_species)
        || !std::all_of(rho_vec.begin(), rho_vec.end(), [](double v) { return std::isfinite(v) && v >= 0.0; }))
        throw std::invalid_argument("FMSA_YK_dp::make_at_rho: finite nonnegative species densities required");
    const double rt = sum_seq(rho_vec);
    if (!std::isfinite(rt))
        throw std::invalid_argument("FMSA_YK_dp::make_at_rho: total density must be finite");
    Vector x_new(rho_vec.size());
    // Composition is immaterial at vacuum, but 0/0 would poison every
    // density before the analytic reduced expressions could be used.
    if (rt == 0.0) x_new = x;
    else for (std::size_t i = 0; i < rho_vec.size(); ++i) x_new[i] = rho_vec[i] / rt;
    return FMSA_YK_dp(sig_pure, eps_pure, x_new, rt, tstar, n_tails,
                      z_input, k_input, input_type, d_pure_input, hs_fmt, false);
}

// ═══════════════════════════════════════════════════════════════════════════
// Baxter factor
// ═══════════════════════════════════════════════════════════════════════════

Matrix FMSA_YK_dp::build_Qhat_real(double s) const {
    const int N = n_species;
    Vector p1(static_cast<std::size_t>(N)), p2(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const std::size_t is = static_cast<std::size_t>(i);
        const double zs = s * sigma[is];
        p1[is] = (1.0 - zs - std::exp(-zs)) / (s * s);
        p2[is] = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (s * s * s);
    }
    Matrix Qhat(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double sqrt_rr = std::sqrt(rho[static_cast<std::size_t>(i)]
                                           * rho[static_cast<std::size_t>(j)]);
            const double inner = p1[static_cast<std::size_t>(i)] * Q0(i, j)
                               + p2[static_cast<std::size_t>(i)] * Qpp[static_cast<std::size_t>(j)];
            Qhat(i, j) = -sqrt_rr * std::exp(-s * lambdas(i, j)) * inner;
            if (i == j) Qhat(i, j) += 1.0;
        }
    return Qhat;
}

Matrix FMSA_YK_dp::build_M(double s) const {
    const int N = n_species;
    Vector p1(static_cast<std::size_t>(N)), p2(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const std::size_t is = static_cast<std::size_t>(i);
        const double zs = s * sigma[is];
        p1[is] = (1.0 - zs - std::exp(-zs)) / (s * s);
        p2[is] = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (s * s * s);
    }
    Matrix M(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double inner = p1[static_cast<std::size_t>(i)] * Q0(i, j)
                               + p2[static_cast<std::size_t>(i)] * Qpp[static_cast<std::size_t>(j)];
            M(i, j) = std::exp(-s * lambdas(i, j)) * inner;
        }
    return M;
}

CMatrix FMSA_YK_dp::build_Qhat(Complex s) const {
    const int N = n_species;
    std::vector<Complex> p1(static_cast<std::size_t>(N)), p2(static_cast<std::size_t>(N));

    for (int i = 0; i < N; ++i) {
        const std::size_t is = static_cast<std::size_t>(i);
        const Complex zs = s * sigma[is];
        if (std::abs(zs) < 1e-3) {
            // Removable s -> 0 singularity: phi1 -> -sigma^2/2, phi2 -> sigma^3/6.
            const double sg = sigma[is];
            p1[is] = -sg * sg / 2.0 + s * ipow(sg, 3) / 6.0
                     - s * s * ipow(sg, 4) / 24.0 + s * s * s * ipow(sg, 5) / 120.0;
            p2[is] = ipow(sg, 3) / 6.0 - s * ipow(sg, 4) / 24.0
                     + s * s * ipow(sg, 5) / 120.0 - s * s * s * ipow(sg, 6) / 720.0;
        } else {
            p1[is] = (1.0 - zs - std::exp(-zs)) / (s * s);
            p2[is] = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (s * s * s);
        }
    }

    CMatrix Qhat(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double sqrt_rr = std::sqrt(rho[static_cast<std::size_t>(i)]
                                           * rho[static_cast<std::size_t>(j)]);
            // Qpp is indexed by the SECOND index -- Python broadcasts
            // Qpp[None, :] across rows.  Using Qpp[i] here is a silent error at
            // any state with unequal diameters and invisible at sigma_i = sigma_j.
            const Complex inner = p1[static_cast<std::size_t>(i)] * Q0(i, j)
                                + p2[static_cast<std::size_t>(i)] * Qpp[static_cast<std::size_t>(j)];
            Qhat(i, j) = -sqrt_rr * std::exp(-s * lambdas(i, j)) * inner;
            if (i == j) Qhat(i, j) += 1.0;
        }
    return Qhat;
}

// ═══════════════════════════════════════════════════════════════════════════
// Doubly-propagated pole/residue tables
// ═══════════════════════════════════════════════════════════════════════════

void FMSA_YK_dp::build_b_tables() {
    const int N = n_species, nt = n_tails;

    // A = the bare hard-sphere propagator at each Yukawa pole slot:
    //   a_prop[t][m][n](i,j) = (Q̂₀(z_tmn)^-1)_ij·e^{+z lambda_ij}  off-diagonal,
    //                          (Q̂₀^-1)_ii − 1                       on it.
    a_prop.assign(static_cast<std::size_t>(nt),
                  MatrixGrid(static_cast<std::size_t>(N),
                             std::vector<Matrix>(static_cast<std::size_t>(N),
                                                 Matrix::Zero(N, N))));
    for (int t = 0; t < nt; ++t)
        for (int m = 0; m < N; ++m)
            for (int n = 0; n < N; ++n) {
                const double zv = z_matrices[static_cast<std::size_t>(t)](m, n);
                if (zv <= 0.0) continue;      // inactive tail slot
                const Matrix Qinv = build_Qhat_real(zv).inverse();
                Matrix& A = a_prop[static_cast<std::size_t>(t)]
                                  [static_cast<std::size_t>(m)]
                                  [static_cast<std::size_t>(n)];
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < N; ++j)
                        A(i, j) = (i == j)
                            ? Qinv(i, i) - 1.0
                            : Qinv(i, j) * std::exp(zv * lambdas(i, j));
            }

    // Four term classes per tail ([LN] eq:bij; Lean bMulti).
    b_tab.assign(static_cast<std::size_t>(N),
                 std::vector<BTable>(static_cast<std::size_t>(N)));
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            // Insertion-ordered accumulation with an EXACT key match, mirroring
            // Python's `pole_map[zv] = pole_map.get(zv, 0.0) + c` on a dict.
            Vector poles, coeffs;
            auto add = [&](double zv, double c) {
                if (!(zv > 0.0)) return;
                for (std::size_t q = 0; q < poles.size(); ++q)
                    if (poles[q] == zv) { coeffs[q] += c; return; }
                poles.push_back(zv);
                coeffs.push_back(c);
            };

            for (int t = 0; t < nt; ++t) {
                const std::size_t ts = static_cast<std::size_t>(t);
                const Matrix& zp = z_matrices[ts];
                const Matrix& Km = K_matrices[ts];
                const MatrixGrid& Ap = a_prop[ts];

                add(zp(i, j), Km(i, j));                                    // direct
                for (int nn = 0; nn < N; ++nn)                              // second
                    add(zp(i, nn), Km(i, nn) * Ap[static_cast<std::size_t>(i)]
                                                 [static_cast<std::size_t>(nn)](j, nn));
                for (int mm = 0; mm < N; ++mm)                              // third
                    add(zp(mm, j), Km(mm, j) * Ap[static_cast<std::size_t>(mm)]
                                                  [static_cast<std::size_t>(j)](i, mm));
                for (int mm = 0; mm < N; ++mm)                              // fourth
                    for (int nn = 0; nn < N; ++nn)
                        add(zp(mm, nn),
                            Km(mm, nn) * Ap[static_cast<std::size_t>(mm)]
                                           [static_cast<std::size_t>(nn)](i, mm)
                                       * Ap[static_cast<std::size_t>(mm)]
                                           [static_cast<std::size_t>(nn)](j, nn));
            }
            b_tab[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                BTable{std::move(poles), std::move(coeffs)};
        }

    reduced_contact_sums();
}

void FMSA_YK_dp::reduced_contact_sums() {
    // The same four term classes, with sqrt(rho_i rho_j) removed analytically
    // rather than divided out.  See the commentary on b_coeffs_red in the
    // header: A_ij = sqrt(rho_i rho_j)*Ntilde_ij*e^{z lam_ij}, so each class
    // keeps an explicit rho on its internal index and nothing under a root.
    const int N = n_species, nt = n_tails;

    // K with sqrt(rho_i rho_j) removed
    parameter_matrix Kr(static_cast<std::size_t>(nt), Matrix::Zero(N, N));
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                Kr[static_cast<std::size_t>(t)](i, j) =
                    2.0 * kPi * beta * k_bare_matrices[static_cast<std::size_t>(t)](i, j);

    std::vector<MatrixGrid> a_red(
        static_cast<std::size_t>(nt),
        MatrixGrid(static_cast<std::size_t>(N),
                   std::vector<Matrix>(static_cast<std::size_t>(N), Matrix::Zero(N, N))));
    const Matrix eye = Matrix::Identity(N, N);
    for (int t = 0; t < nt; ++t)
        for (int m = 0; m < N; ++m)
            for (int n = 0; n < N; ++n) {
                const double zv = z_matrices[static_cast<std::size_t>(t)](m, n);
                if (zv <= 0.0) continue;
                const Matrix M = build_M(zv);
                // Ntilde = (I - M*D)^-1 M, with D = diag(rho): scale COLUMN n
                // of M by rho[n], matching numpy's M * rho[None, :].
                Matrix MD = M;
                for (int c = 0; c < N; ++c)
                    MD.col(c) *= rho[static_cast<std::size_t>(c)];
                const Matrix Ntil = (eye - MD).partialPivLu().solve(M);
                Matrix& A = a_red[static_cast<std::size_t>(t)]
                                 [static_cast<std::size_t>(m)]
                                 [static_cast<std::size_t>(n)];
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < N; ++j)
                        A(i, j) = Ntil(i, j) * std::exp(zv * lambdas(i, j));
            }

    b_coeffs_red.assign(static_cast<std::size_t>(N),
                        std::vector<Vector>(static_cast<std::size_t>(N)));
    b_csum_red = Matrix::Zero(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            Vector poles, coeffs;
            auto add = [&](double zv, double c) {
                if (!(zv > 0.0)) return;
                for (std::size_t q = 0; q < poles.size(); ++q)
                    if (poles[q] == zv) { coeffs[q] += c; return; }
                poles.push_back(zv);
                coeffs.push_back(c);
            };

            for (int t = 0; t < nt; ++t) {
                const std::size_t ts = static_cast<std::size_t>(t);
                const Matrix& zp = z_matrices[ts];
                const Matrix& Km = Kr[ts];
                const MatrixGrid& Ap = a_red[ts];

                add(zp(i, j), Km(i, j));
                for (int nn = 0; nn < N; ++nn)
                    add(zp(i, nn), Km(i, nn) * Ap[static_cast<std::size_t>(i)]
                                                 [static_cast<std::size_t>(nn)](j, nn)
                                             * rho[static_cast<std::size_t>(nn)]);
                for (int mm = 0; mm < N; ++mm)
                    add(zp(mm, j), Km(mm, j) * Ap[static_cast<std::size_t>(mm)]
                                                  [static_cast<std::size_t>(j)](i, mm)
                                              * rho[static_cast<std::size_t>(mm)]);
                for (int mm = 0; mm < N; ++mm)
                    for (int nn = 0; nn < N; ++nn)
                        add(zp(mm, nn),
                            Km(mm, nn) * Ap[static_cast<std::size_t>(mm)]
                                           [static_cast<std::size_t>(nn)](i, mm)
                                       * Ap[static_cast<std::size_t>(mm)]
                                           [static_cast<std::size_t>(nn)](j, nn)
                                       * rho[static_cast<std::size_t>(mm)]
                                       * rho[static_cast<std::size_t>(nn)]);
            }

            // Re-index onto the UNREDUCED pole order, so B_kernel_red pairs
            // rate for rate with B_kernel.  Exact key match, as in Python.
            const Vector& want = b_tab[static_cast<std::size_t>(i)]
                                      [static_cast<std::size_t>(j)].poles;
            Vector out(want.size(), 0.0);
            for (std::size_t q = 0; q < want.size(); ++q)
                for (std::size_t p = 0; p < poles.size(); ++p)
                    if (poles[p] == want[q]) { out[q] = coeffs[p]; break; }
            b_coeffs_red[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                std::move(out);
            // Summed in the map's OWN order, matching Python's sum(pmap.values()),
            // not in the re-indexed order -- addition is not associative.
            b_csum_red(i, j) = sum_seq(coeffs);
        }
}

// ═══════════════════════════════════════════════════════════════════════════
// Explicit closed form for c^(1)
// ═══════════════════════════════════════════════════════════════════════════

px::Pieces FMSA_YK_dp::P_kernel(int i, int m) const {
    // P_im(u) = 2*pi*sqrt(rho_i rho_m)*q_im(-u) on u in [-R_im, -lambda_im].
    const Vector c = q_coeffs(i, m);
    const double pref = 2.0 * kPi * std::sqrt(rho[static_cast<std::size_t>(i)]
                                            * rho[static_cast<std::size_t>(m)]);
    px::Poly poly = {pref * c[0], pref * -c[1], pref * c[2]};   // q(-u) = c0 - c1 u + c2 u^2
    return {{-radii(i, m), -lambdas(i, m), {{0.0, std::move(poly)}}}};
}

px::Pieces FMSA_YK_dp::B_kernel(int m, int n) const {
    // B_mn(v) = sum_q c_q e^{-z_q (v - R_mn)} on v in [R_mn, inf).
    const double R = radii(m, n);
    const BTable& bt = b_tab[static_cast<std::size_t>(m)][static_cast<std::size_t>(n)];
    std::vector<px::Term> terms;
    terms.reserve(bt.poles.size());
    for (std::size_t q = 0; q < bt.poles.size(); ++q)
        terms.push_back(px::Term{bt.poles[q], {bt.coeffs[q] * std::exp(bt.poles[q] * R)}});
    return {{R, kInf, std::move(terms)}};
}

px::Pieces FMSA_YK_dp::P_kernel_red(int i, int m) const {
    // P_im with the sqrt(rho_i rho_m) prefactor removed.
    const Vector c = q_coeffs(i, m);
    px::Poly poly = {2.0 * kPi * c[0], 2.0 * kPi * -c[1], 2.0 * kPi * c[2]};
    return {{-radii(i, m), -lambdas(i, m), {{0.0, std::move(poly)}}}};
}

px::Pieces FMSA_YK_dp::B_kernel_red(int m, int n) const {
    // B_mn with the sqrt(rho_m rho_n) its coefficients carried removed.
    const double R = radii(m, n);
    const BTable& bt = b_tab[static_cast<std::size_t>(m)][static_cast<std::size_t>(n)];
    const Vector& cr = b_coeffs_red[static_cast<std::size_t>(m)][static_cast<std::size_t>(n)];
    std::vector<px::Term> terms;
    terms.reserve(bt.poles.size());
    for (std::size_t q = 0; q < bt.poles.size(); ++q)
        terms.push_back(px::Term{bt.poles[q], {cr[q] * std::exp(bt.poles[q] * R)}});
    return {{R, kInf, std::move(terms)}};
}

void FMSA_YK_dp::build_closed_form_red() {
    // W/sqrt(rho_i rho_j) -- the same four terms, with every sqrt(rho) that
    // cancelled against the 1/sqrt(rho_i rho_j) of the definition gone and an
    // explicit rho left on each internal index in its place.
    //
    // Built only when a component is actually empty (it costs as much as the
    // ordinary closed form).  Python builds it lazily on first use; doing it
    // eagerly here under the same condition keeps every method const and
    // avoids mutable cache state in a class that gets copied by value.
    const int N = n_species;
    w_red.assign(static_cast<std::size_t>(N),
                 std::vector<px::Pieces>(static_cast<std::size_t>(N)));
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            px::Pieces W = B_kernel_red(i, j);
            for (int n = 0; n < N; ++n)
                W = px::scale_add(W, px::convolve(B_kernel_red(i, n), P_kernel_red(j, n)),
                                  -rho[static_cast<std::size_t>(n)]);
            for (int m = 0; m < N; ++m)
                W = px::scale_add(W, px::convolve(P_kernel_red(i, m), B_kernel_red(m, j)),
                                  -rho[static_cast<std::size_t>(m)]);
            for (int m = 0; m < N; ++m)
                for (int n = 0; n < N; ++n)
                    W = px::scale_add(
                        W, px::convolve(px::convolve(P_kernel_red(i, m), B_kernel_red(m, n)),
                                        P_kernel_red(j, n)),
                        rho[static_cast<std::size_t>(m)] * rho[static_cast<std::size_t>(n)]);
            w_red[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = std::move(W);
        }
}

void FMSA_YK_dp::build_closed_form() {
    // W_ij = B_ij − Σ_n [B_in ⋆ P_jn] − Σ_m [P_im ⋆ B_mj]
    //             + Σ_{m,n} [P_im ⋆ B_mn ⋆ P_jn]
    const int N = n_species;
    w_pieces.assign(static_cast<std::size_t>(N),
                    std::vector<px::Pieces>(static_cast<std::size_t>(N)));
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            px::Pieces W = B_kernel(i, j);                                    // T1
            for (int n = 0; n < N; ++n)                                       // T2
                W = px::scale_add(W, px::convolve(B_kernel(i, n), P_kernel(j, n)), -1.0);
            for (int m = 0; m < N; ++m)                                       // T3
                W = px::scale_add(W, px::convolve(P_kernel(i, m), B_kernel(m, j)), -1.0);
            for (int m = 0; m < N; ++m)                                       // T4
                for (int n = 0; n < N; ++n)
                    W = px::scale_add(
                        W, px::convolve(px::convolve(P_kernel(i, m), B_kernel(m, n)),
                                        P_kernel(j, n)), +1.0);
            w_pieces[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = std::move(W);
        }
}

const px::Pieces& FMSA_YK_dp::closed_form_pieces(int i, int j) const {
    return w_pieces[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
}

double FMSA_YK_dp::get_c1_inner(double r, int i, int j) const {
    if (r <= 0.0) r = 1e-12;
    // The k-space identity pins only the ODD part of W, so c^(1) is the
    // reflection W(r) - W(-r).  Dropping the second term leaves a c(r) that
    // looks plausible and breaks real/k-space consistency by 107%.
    const double rr = std::sqrt(rho[static_cast<std::size_t>(i)]
                              * rho[static_cast<std::size_t>(j)]);
    if (rr > 0.0) {
        const px::Pieces& W = w_pieces[static_cast<std::size_t>(i)]
                                      [static_cast<std::size_t>(j)];
        return (px::eval(W, r) - px::eval(W, -r)) / (2.0 * kPi * rr * r);
    }
    // An empty component makes this 0/0; the de-normalised form IS the limit.
    const px::Pieces& W = w_red[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    return (px::eval(W, r) - px::eval(W, -r)) / (2.0 * kPi * r);
}

// ═══════════════════════════════════════════════════════════════════════════
// Closed-form PY (Baxter/Lebowitz) hard-sphere mixture DCF
// ═══════════════════════════════════════════════════════════════════════════

Vector FMSA_YK_dp::q_coeffs(int i, int j) const {
    // q_ij(t) = (1/2pi)[Q0_ij(t − R_ij) + Qpp_j(t − R_ij)^2/2] on [lambda, R].
    const double A = Q0(i, j);
    const double B = Qpp[static_cast<std::size_t>(j)];
    const double R = radii(i, j);
    const double tp = 1.0 / (2.0 * kPi);
    return {tp * (-A * R + 0.5 * B * ipow(R, 2)),
            tp * (A - B * R),
            tp * 0.5 * B};
}

Vector FMSA_YK_dp::qprime_coeffs(int i, int j) const {
    const Vector c = q_coeffs(i, j);
    return {c[1], 2.0 * c[2]};
}

double FMSA_YK_dp::q_eval(int i, int j, double t) const {
    if (t < lambdas(i, j) || t > radii(i, j)) return 0.0;
    const Vector c = q_coeffs(i, j);
    return c[0] + c[1] * t + c[2] * ipow(t, 2);
}

double FMSA_YK_dp::q_jump(int i, int j) const {
    // q_ij(lambda_ij^+) = −sigma_i sigma_j / (2*vac).  The xi2-dependent parts
    // cancel exactly, and the resulting SYMMETRY is what makes the deltas of
    // −q'_ij(r) and +q'_ji(−r) cancel each other in Baxter's relation -- while
    // the delta inside the convolution term survives and must be kept.
    return -(sigma[static_cast<std::size_t>(i)] * sigma[static_cast<std::size_t>(j)])
           / (2.0 * vac);
}

double FMSA_YK_dp::qprime_eval(int i, int j, double t) const {
    if (t < lambdas(i, j) || t > radii(i, j)) return 0.0;
    const Vector d = qprime_coeffs(i, j);
    return d[0] + d[1] * t;
}

double FMSA_YK_dp::conv_int(int i, int j, int m, double r) const {
    double val = 0.0;

    const double lo = std::max(lambdas(i, m), r + lambdas(j, m));
    const double hi = std::min(radii(i, m),   r + radii(j, m));
    if (hi > lo) {
        const Vector c = q_coeffs(i, m);         // q_im(t)  = c0 + c1 t + c2 t^2
        const Vector e = qprime_coeffs(j, m);    // q'_jm(u) = e0 + e1 u,  u = t − r
        const double f0 = e[0] - e[1] * r;
        const double f1 = e[1];
        const double p[4] = {c[0] * f0,
                             c[0] * f1 + c[1] * f0,
                             c[1] * f1 + c[2] * f0,
                             c[2] * f1};
        for (int n = 0; n < 4; ++n)
            val += p[n] * (ipow(hi, n + 1) - ipow(lo, n + 1)) / (n + 1);
    }

    // The delta of q'_jm at its inner edge picks out q_im(r + lambda_jm).
    val += q_jump(j, m) * q_eval(i, m, r + lambdas(j, m));
    return val;
}

double FMSA_YK_dp::get_HS_PY(double r, int i, int j) const {
    // r·c_ij(r) = −q'_ij(r) + q'_ji(−r) − 2pi Σ_m rho_m ∫ q_im(t)q'_jm(t−r) dt
    //
    // The two direct terms TILE the core -- -q'_ij lives on r >= lambda_ij and
    // q'_ji(-r) on r <= lambda_ij (lambda_ji = -lambda_ij) -- so they are
    // written as one half-open split in r, not as a sum of two closed supports.
    // Written as a sum, both terms were counted at r = lambda_ij exactly
    // whenever the row is the smaller species: c_01(|lambda|) = -13.0025 against
    // -7.7589 on either side (binary sigma = [1, 2]).  c is C0 at the knot, so
    // its value there is the one-sided limit, and the knot is given to the
    // r >= lambda_ij side.  Measure zero: nothing integrated ever moved; a grid
    // that samples |lambda_ij| exactly does.  qprime_eval keeps its closed
    // support, which the convolution relies on.  (Found in the Python code by
    // FMSA_paper_write, 2026-10-02.)
    if (r <= 0.0) r = 1e-12;
    double val = (r >= lambdas(i, j)) ? -qprime_eval(i, j, r)
                                      :  qprime_eval(j, i, -r);
    for (int m = 0; m < n_species; ++m)
        val -= 2.0 * kPi * rho[static_cast<std::size_t>(m)] * conv_int(i, j, m, r);
    return val / r;
}

void FMSA_YK_dp::fmt_weights(double r, int i, int j, double& w22, double& Bij,
                             double& Bji, double& V, double& lapV) const {
    const double Ri = sigma[static_cast<std::size_t>(i)] / 2.0;
    const double Rj = sigma[static_cast<std::size_t>(j)] / 2.0;
    const double lam = std::fabs(Ri - Rj);
    const double S = Ri + Rj;

    if (r >= S) {
        w22 = Bij = Bji = V = lapV = 0.0;
        return;
    }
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
    // lap V = (1/r) d^2(rV)/dr^2, with rV = (pi/12)p(r) and
    // p'' = 12r^2 - 6(S^2 + Dm).
    lapV = (kPi / 12.0) * (12.0 * ipow(r, 2) - 6.0 * (ipow(S, 2) + Dm)) / r;
}

double FMSA_YK_dp::get_HS_FMT(double r, int i, int j) const {
    // Delegated.  The closed form now lives in `hs_fmt`, a project below this
    // one and below cDFT_engine, because both wanted it and neither could
    // share it from the other without inverting a dependency -- see
    // hs_fmt.hpp.  This is a diameter and flavour mapping, nothing else.
    //
    // ⚠ The diameters are `sigma`, this object's HARD-SPHERE diameters, which
    // for InputType::kLJ are the Barker-Henderson ones and not the LJ sigma.
    // That was always what this function used; naming it here so the delegation
    // cannot be read as a change of reference.
    hsfmt::Flavour f = hsfmt::Flavour::kWB2;
    switch (hs_fmt) {
        case FmtVersion::kRosenfeld: f = hsfmt::Flavour::kRosenfeld; break;
        case FmtVersion::kWB1:       f = hsfmt::Flavour::kWB1;       break;
        case FmtVersion::kWB2:       f = hsfmt::Flavour::kWB2;       break;
    }
    const std::vector<double> sg(sigma.data(), sigma.data() + n_species);
    const std::vector<double> rh(rho.data(), rho.data() + n_species);
    return hsfmt::dcf(f, sg, rh, i, j, r);
}

double FMSA_YK_dp::get_c_total(double r, int i, int j, HsRef hs_ref) const {
    if (r <= 0.0) return 0.0;
    const double R = radii(i, j);
    const double rho_ij = std::sqrt(rho[static_cast<std::size_t>(i)]
                                  * rho[static_cast<std::size_t>(j)]);
    if (r < R) {
        const double c_hs = (hs_ref == HsRef::kFmt) ? get_HS_FMT(r, i, j)
                                                    : get_HS_PY(r, i, j);
        return c_hs + get_c1_inner(r, i, j);
    }
    // With an empty component both K and the divisor carry the same
    // sqrt(rho_i rho_j); replacing K by K/sqrt(rho_i rho_j) drops it from the
    // divisor too, and the ratio is the limit.
    double tail = 0.0;
    for (int t = 0; t < n_tails; ++t) {
        const std::size_t ts = static_cast<std::size_t>(t);
        const double zv = z_matrices[ts](i, j);
        if (zv <= 0.0) continue;
        const double amp = (rho_ij > 0.0)
            ? K_matrices[ts](i, j)
            : 2.0 * kPi * beta * k_bare_matrices[ts](i, j);
        tail += amp * std::exp(-zv * (r - R));
    }
    return tail / (2.0 * kPi * (rho_ij > 0.0 ? rho_ij : 1.0) * r);
}

// ═══════════════════════════════════════════════════════════════════════════
// k-space
// ═══════════════════════════════════════════════════════════════════════════

Matrix FMSA_YK_dp::h1_sine_transform(double k) const {
    const int N = n_species;
    const Complex s(0.0, k);

    CMatrix B1(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const BTable& bt = b_tab[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            Complex b(0.0, 0.0);
            for (std::size_t q = 0; q < bt.poles.size(); ++q)
                b += bt.coeffs[q] / (s + bt.poles[q]);
            B1(i, j) = std::exp(Complex(0.0, -1.0) * k * radii(i, j)) * b;
        }

    const CMatrix Q = build_Qhat(s);
    const CMatrix H1hat = Q.transpose().inverse() * B1 * Q.inverse();

    Matrix H1t(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) H1t(i, j) = -2.0 * H1hat(i, j).imag() / k;
    return H1t;
}

void FMSA_YK_dp::kspace_C1t_F(double k, Matrix& C1t, Matrix& F) const {
    // ── the k -> 0 branch ────────────────────────────────────────────────
    //
    // H1t = -2 Im(H1hat(ik)) / k is a 0/0 at k = 0: H1hat(0) is real (the
    // pole sum, the exponential and Qhat are all real at s = 0), so the
    // numerator vanishes with the denominator.  The limit exists, but the
    // expression as written returns NaN -- and an FFT grid ALWAYS contains
    // k = 0, which is moreover the compressibility point, so the NaN would
    // propagate into every cell through the DC component.
    //
    // The fix is simply to evaluate at a small k instead, and the reason that
    // works -- rather than needing an extrapolation -- is measured, not assumed:
    //
    //     k      L(k) = -2 Im(H1hat)/k, component (0,0)
    //     1e-2   0.042231578536
    //     1e-3   0.042231942029      <-- NOISIEST, not the smallest k
    //     1e-4   0.042230123186
    //     1e-6   0.042230123040
    //     1e-8   0.042230123040      <-- flat to 1e-16 from here down to 1e-9
    //
    // There is NO roundoff cliff as k -> 0: Im(H1hat) shrinks proportionally,
    // so the quotient stays well conditioned, and the sequence is bit-stable
    // over three decades before the sampling point.  The noisy region is
    // k ~ 1e-3, where build_Qhat crosses into its small-|s sigma| Taylor
    // branch.  A Richardson step off h = 1e-3 therefore extrapolates from the
    // WORST samples available and lands at ~1e-5 relative -- measured, and the
    // reason this is not that.  Plain evaluation at kKZeroSample is ~1e-16.
    //
    // The threshold is far below the smallest k any reference case uses (1e-6),
    // so every gated value keeps the original code path bit-for-bit; this
    // branch exists for k == 0 alone, which is what an FFT grid's DC component
    // is and what the compressibility is read off.
    //
    // F itself has no singularity -- it is Q(0)Q(0)^H -- so only H1t needs it.
    const CMatrix Q = build_Qhat(Complex(0.0, k));
    F = (Q * Q.adjoint()).real();   // F = I - C0-tilde, real by construction
    const Matrix H1t = h1_sine_transform(k > kKZeroThreshold ? k : kKZeroSample);

    C1t = F * H1t * F;
}

Matrix FMSA_YK_dp::get_c1hat_k(double k) const {
    Matrix C1t, F;
    kspace_C1t_F(k, C1t, F);
    Matrix out(n_species, n_species);
    for (int i = 0; i < n_species; ++i)
        for (int j = 0; j < n_species; ++j)
            out(i, j) = C1t(i, j) / std::sqrt(rho[static_cast<std::size_t>(i)]
                                            * rho[static_cast<std::size_t>(j)]);
    return out;
}

Matrix FMSA_YK_dp::get_chat_k(double k) const {
    Matrix C1t, F;
    kspace_C1t_F(k, C1t, F);
    Matrix out(n_species, n_species);
    for (int i = 0; i < n_species; ++i)
        for (int j = 0; j < n_species; ++j) {
            const double eye = (i == j) ? 1.0 : 0.0;
            out(i, j) = (eye - F(i, j) + C1t(i, j))
                      / std::sqrt(rho[static_cast<std::size_t>(i)]
                                * rho[static_cast<std::size_t>(j)]);
        }
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════
// Energy-route kernels
// ═══════════════════════════════════════════════════════════════════════════

CMatrix FMSA_YK_dp::b_of_s(Complex s) const {
    const int N = n_species;
    CMatrix B1(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const BTable& bt = b_tab[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            Complex b(0.0, 0.0);
            for (std::size_t q = 0; q < bt.poles.size(); ++q)
                b += bt.coeffs[q] / (s + bt.poles[q]);
            B1(i, j) = std::exp(-s * radii(i, j)) * b;
        }
    return B1;
}

CMatrix FMSA_YK_dp::H_of_s(Complex s) const {
    const CMatrix Q = build_Qhat(s);
    return Q.transpose().inverse() * b_of_s(s) * Q.inverse();
}

CMatrix FMSA_YK_dp::get_g0L_laplace(Complex s) const {
    // L[r g0_ij](s) = e^{-sR_ij}/(vac detQ0(s)) x
    //     [ A/s^2 + (R_ij + pi xi2 sigma_i sigma_j/(4 vac))/s
    //       + (pi/(2 vac)) Sum_m rho_m phi1(sigma_m,s)(sigma_m-sigma_i)(sigma_m-sigma_j)/s ]
    const int N = n_species;

    std::vector<Complex> phi1(static_cast<std::size_t>(N));
    for (int m = 0; m < N; ++m) {
        const std::size_t ms = static_cast<std::size_t>(m);
        const Complex zs = s * sigma[ms];
        if (std::abs(zs) < 1e-3) {
            // NOTE: Python truncates this series at TWO terms here while
            // `_build_Qhat_vec` uses four, so the two disagree by ~8e-8
            // relative right at the switch.  Reproduced deliberately -- no live
            // call site reaches |s*sigma| < 1e-3, so unifying them would be an
            // unverifiable change.  See cpp/README.md.
            phi1[ms] = -ipow(sigma[ms], 2) / 2.0 + s * ipow(sigma[ms], 3) / 6.0;
        } else {
            phi1[ms] = (1.0 - zs - std::exp(-zs)) / (s * s);
        }
    }

    const Complex detQ = build_Qhat(s).determinant();
    const double A = 1.0 + kPi * xi[3] / (2.0 * vac);

    CMatrix out(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double quad = (kPi * xi[2] / (4.0 * vac))
                              * sigma[static_cast<std::size_t>(i)]
                              * sigma[static_cast<std::size_t>(j)];
            Complex mix(0.0, 0.0);
            for (int m = 0; m < N; ++m) {
                const std::size_t ms = static_cast<std::size_t>(m);
                mix += rho[ms] * phi1[ms]
                     * (sigma[ms] - sigma[static_cast<std::size_t>(i)])
                     * (sigma[ms] - sigma[static_cast<std::size_t>(j)]);
            }
            const Complex num = A / (s * s)
                              + (radii(i, j) + quad) / s
                              + (kPi / (2.0 * vac)) * mix / s;
            out(i, j) = std::exp(-s * radii(i, j)) * num / (vac * detQ);
        }
    return out;
}

double FMSA_YK_dp::get_g_contact(int i, int j, bool first_order) const {
    // Zeroth order is BMCSL for additive hard spheres, which reduces to
    // Carnahan-Starling (1 − eta/2)/(1 − eta)^3 for one component.
    const double z2 = (kPi / 6.0) * xi[2];
    const double di = sigma[static_cast<std::size_t>(i)];
    const double dj = sigma[static_cast<std::size_t>(j)];
    const double red = di * dj / (di + dj);
    const double g0 = 1.0 / vac + 3.0 * z2 * red / ipow(vac, 2)
                    + 2.0 * ipow(z2, 2) * ipow(red, 2) / ipow(vac, 3);
    if (!first_order) return g0;

    // s -> infinity in (dagger): Q̂₀ -> I and b_ij(s) -> (Sum_q c_q)/s, so the
    // initial-value theorem closes algebraically -- no limit is taken numerically.
    const double R = radii(i, j);
    // (Sum_q coeffs)/sqrt(rho_i rho_j), formed without ever dividing by a root
    // that can be zero.  Identical to the direct quotient wherever that is
    // defined, and the only form that survives an empty component.
    const double g1 = b_csum_red(i, j) / (2.0 * kPi * R);
    return g0 + g1;
}

double FMSA_YK_dp::G0red_laplace_ij(int i, int j, double s) const {
    const double g0L = get_g0L_laplace(Complex(s, 0.0))(i, j).real();
    return g0L * std::exp(s * radii(i, j));
}

double FMSA_YK_dp::get_g0ij_contact(int i, int j) const {
    return get_g_contact(i, j, /*first_order=*/false);
}

double FMSA_YK_dp::get_g1ij_contact(int i, int j) const {
    return get_g_contact(i, j, true) - get_g_contact(i, j, false);
}

double FMSA_YK_dp::get_G1L_ij_shift(double s, int i, int j) const {
    const double H = H_of_s(Complex(s, 0.0))(i, j).real();
    return H * std::exp(s * radii(i, j));
}
