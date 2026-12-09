#pragma once
//  FMSA_YK_dp -- multi-species Yukawa DCF from the doubly-propagated
//  first-order MSA assembly.  C++17 port of `FMSA_double_prop`
//  (fmsa_double_prop.py), which is the project's validated first-order mixture
//  method: fully analytic, no OZ iteration, no radial grid, no quadrature.
//
//      b_ij(s)    = Σ_{t,m,n} [δ+A]_im(z_tmn)·K[t,m,n]·[δ+A]_jn(z_tmn)/(s+z_tmn)
//      {B₁(k)}_ij = exp(−ik·R_ij)·b_ij(ik)
//      Ĉ₁(k)      = Q̂₀(−k)·B₁(k)·Q̂₀ᵀ(−k)                  ← no Q̂₀ inverses
//
//  Because that identity carries no inverses, Q̂₀'s zeros never enter and c⁽¹⁾
//  is a FINITE closed form: in real space a triple convolution of elementary
//  kernels, which px_algebra evaluates exactly.
//
//      𝒲 = 𝒬⁻ ⋆ ℬ ⋆ (𝒬⁻)ᵀ,   𝒬⁻_ij(t) = δ_ijδ(t) − 2π√(ρᵢρⱼ)·q_ij(−t)
//      c⁽¹⁾_ij(r) = [𝒲_ij(r) − 𝒲_ij(−r)] / (2π√(ρᵢρⱼ)·r),   r > 0
//
//  ── scope ─────────────────────────────────────────────────────────────────
//  Ported:     the DCF core -- c_ij(r), ĉ_ij(k), both hard-sphere references
//              (White Bear FMT and Baxter/PY) -- and the energy-route kernels
//              the free-energy unit needs.
//  Not ported: the RDF g(r) (both the FFTW/DST Fourier route and the de Hoog
//              Laplace route), `get_c1_exact` (a QUADPACK cross-check the
//              closed form supersedes), and the Stehfest failure demo.
//              See cpp/README.md.
//
//  ── conventions ───────────────────────────────────────────────────────────
//  Follows the house C++ style of old/FMSA_generalized_io.hpp: public data
//  members, const methods, no inheritance and no virtuals.  That file is a
//  RETIRED port of a different (superseded) model and now lives in old/; the
//  aliases below are redeclared rather than included from it, both because its
//  only translation unit carries main() and because nothing here should depend
//  on a retired file.
//
//  Python -> C++ name map (the rest are unchanged):
//      N            -> n_species          R_ij     -> radii
//      lambda_ij    -> lambdas            sigma    -> sigma (also diag_r)
//      z_poles      -> z_matrices         k_bare   -> k_bare_matrices
//      K            -> K_matrices         A_prop   -> a_prop
//      _b_poles/_b_coeffs -> b_tab[i][j].{poles,coeffs}
//      _W           -> w_pieces
//  The energy-route names (radii, diag_r, z_matrices, k_bare_matrices) are
//  chosen to match what FMSAFreeEnergy expects, so the free-energy unit needs
//  no aliasing glue.
//
//  Dropped from the Python class: `epsilon`, `sigma_min`, `_n_k`, `_rmaxf` --
//  all written by the constructor and never read.

#include "px_algebra.hpp"

#include <Eigen/Dense>
#include <complex>
#include <vector>

using Vector  = std::vector<double>;
using Matrix  = Eigen::MatrixXd;
using CMatrix = Eigen::MatrixXcd;
using Complex = std::complex<double>;
using parameter_matrix = std::vector<Matrix>;
using MatrixGrid       = std::vector<std::vector<Matrix>>;

// Which pure-species quantity the caller is supplying.
enum class InputType {
    kLJ,   // sig_pure/eps_pure are LJ parameters; BH diameters are derived
    kBH,   // sig_pure already holds BH diameters
};

// Which FMT functional get_HS_FMT and betaf_hs_fmt evaluate.  Lineage order.
//
// kRosenfeld is the original (1989) functional and the p2 = p3 = 0 case of WB2;
// it also shares WB1's A(n3).  Two exact identities come with it and neither
// holds for the White Bears:
//
//   * for one component its free energy is the Percus-Yevick COMPRESSIBILITY
//     result, beta P = rho(1+eta+eta^2)/(1-eta)^3, where WB1/WB2 both give
//     Carnahan-Starling;
//   * its DCF is the PY/Lebowitz DCF, which this class ALREADY computes by
//     entirely different machinery in get_HS_PY (Baxter q-polynomials).  So
//     get_HS_FMT with kRosenfeld and get_HS_PY must agree -- a cross-check
//     between two independent code paths, gated in test_invariants.
//
// It is thermodynamically the weakest of the three (PY-c overestimates the
// pressure -- that is what the White Bears fix), so it is not the default.  It
// is the right choice when the DCF is built on HsRef::kPy and consistency
// between the reference and the functional matters more than accuracy.
enum class FmtVersion {
    kRosenfeld,  // Rosenfeld (1989) -- the PY-consistent FMT
    kWB1,        // White Bear I (Roth, Evans, Lang & Kahl 2002) -- project standard
    kWB2,        // White Bear II (Hansen-Goos & Roth 2006)
};

// Which hard-sphere reference the total DCF is built on.
enum class HsRef {
    kFmt,  // White Bear FMT -- better HS thermodynamics
    kPy,   // Baxter/PY -- the reference c⁽¹⁾ formally perturbs around, so the
           // total reproduces converged OZ+MSA to first-order accuracy
};

// b_ij(s) = Σ_q coeffs[q] / (s + poles[q]).
//
// Insertion-ordered, NOT sorted.  Python builds these from a dict, and the
// order is load-bearing twice over: it fixes the summation order of the
// residue sums, and `_b_poles[0][1]` and `_b_poles[1][0]` were measured to
// hold the same poles in DIFFERENT orders.  Sorting would change both the
// order and, through the tolerant merge, potentially the count.
struct BTable {
    Vector poles;
    Vector coeffs;
};

// ── second-order jet: (f, f', f'') under + − × ÷ and log ──────────────────
//
// Gives the FMT auxiliary functions' first and second derivatives exactly,
// with no hand algebra and no finite differences.  The one-argument
// constructor is deliberately implicit so that `2.0*X` and `1.0 - X` work
// without Python's __rmul__/__rsub__.
struct J2 {
    double a = 0.0, b = 0.0, c = 0.0;
    J2() = default;
    J2(double v) : a(v), b(0.0), c(0.0) {}                 // NOLINT: implicit
    J2(double v, double d1, double d2) : a(v), b(d1), c(d2) {}
};

J2 operator+(const J2& x, const J2& y);
J2 operator-(const J2& x);
J2 operator-(const J2& x, const J2& y);
J2 operator*(const J2& x, const J2& y);
J2 operator/(const J2& x, const J2& y);
J2 log(const J2& x);

// The FMT auxiliary functions of n3 = eta, with exact first and second
// derivatives, for
//
//   Phi = -n0 ln(1-n3) + (n1 n2 - nv1.nv2) A(n3) + (n2^3 - 3 n2 nv2.nv2) phi(n3)
//
//   WB1  A = 1/(1-n3),  phi = [n3 + (1-n3)^2 ln(1-n3)] / (36 pi n3^2 (1-n3)^2)
//   WB2  A = (1 + p2/3)/(1-n3),  phi = (1 - p3/3)/(24 pi (1-n3)^2)
//
// EXPOSED DELIBERATELY.  Both the pair DCF (get_HS_FMT) and the bulk free
// energy (betaf_hs_fmt) are built from these same A and phi, so the two cannot
// drift apart or disagree about which White Bear they mean.  In the bulk the
// vector densities vanish and Phi collapses to
//
//   Phi_bulk = -n0 ln(1-n3) + n1 n2 A(n3) + n2^3 phi(n3)
//
// which for WB1 reproduces the historical closed form
// (n2^3/36pi)[1/(n3(1-n3)^2) + ln(1-n3)/n3^2] exactly -- verified to 0-1 ulp.
void fmt_A_phi(double n3, FmtVersion version, J2& A_out, J2& phi_out);

class FMSA_YK_dp {
public:
    // ───────── public data ─────────
    int n_species = 0;
    int n_tails   = 2;

    Vector sig_pure, eps_pure, x, rho;
    double rhostar = 0.0, tstar = 0.0, beta = 0.0;

    Matrix sig_mix, eps_mix, d_bh;
    Vector sigma;        // pure-species contact diameters, diag(d_bh)
    Vector diag_r;       // same values; the name FMSAFreeEnergy expects
    Matrix radii;        // contact-distance matrix R_ij
    Matrix lambdas;      // lambda_ij = (sigma_j - sigma_i)/2, ANTISYMMETRIC

    Vector xi;           // xi[n] = Σ rho_k sigma_k^n, n = 0..3
    double eta = 0.0, vac = 0.0;

    Matrix Q0;           // Baxter Q-factor, (N,N)
    Vector Qpp;          // Baxter Q-factor, (N,)

    parameter_matrix z_matrices;       // [tail](i,j)
    parameter_matrix k_bare_matrices;  // [tail](i,j)
    parameter_matrix K_matrices;       // [tail](i,j)

    std::vector<MatrixGrid> a_prop;    // a_prop[t][m][n](i,j)
    std::vector<std::vector<BTable>>   b_tab;      // b_tab[i][j]
    std::vector<std::vector<px::Pieces>> w_pieces; // w_pieces[i][j]

    // ── the de-normalised ("reduced") twin of the tables above ───────────
    //
    // Everything here is the same quantity divided by sqrt(rho_i rho_j), formed
    // WITHOUT ever performing that division.  The root is only the symmetric
    // normalisation H = D^(1/2) h D^(1/2), not physics, and it cancels against
    // the 1/sqrt(rho_i rho_j) in the definitions -- but evaluated as written
    // the cancellation is 0/0 the moment a component has zero density, which
    // is exactly where FMSAFreeEnergy::excess_free_energy puts it (each pure
    // reference state has every OTHER component empty).
    //
    // The factor comes out analytically.  With Qhat0 = I - D^(1/2) M D^(1/2),
    //
    //     Qhat0^-1 - I = D^(1/2) Ntilde D^(1/2),   Ntilde = (I - M D)^-1 M
    //
    // so the bare propagator is A_ij = sqrt(rho_i rho_j)*Ntilde_ij*e^{z lam_ij}
    // for every i,j including i == j.  Substituting that into the four term
    // classes leaves an explicit rho on each internal summation index and
    // nothing under a root.
    //
    // These run ALONGSIDE the tables above, never replacing them: where the
    // direct quotient is defined the two agree, and the direct one stays in
    // use so no number the class already produced can move.
    std::vector<std::vector<Vector>> b_coeffs_red;  // in b_tab[i][j].poles order
    Matrix b_csum_red;                              // sum of them, per pair
    std::vector<std::vector<px::Pieces>> w_red;     // built only if some rho == 0
    bool has_empty_component = false;

    FmtVersion hs_fmt = FmtVersion::kWB1;

    // Constructor inputs kept so make_at_rho can rebuild identically.
    Vector    z_input, k_input, d_pure_input;
    InputType input_type = InputType::kLJ;

    // ───────── construction ─────────
    FMSA_YK_dp(const Vector& sig_pure_, const Vector& eps_pure_, const Vector& x_,
               double rhostar_, double tstar_,
               int n_tails_ = 2,
               const Vector& z_ = {}, const Vector& k_ = {},
               InputType input_type_ = InputType::kLJ,
               const Vector& d_pure_ = {},
               FmtVersion hs_fmt_ = FmtVersion::kWB1,
               bool verbose = false);

    /// The LJ core -> hard core conversion:
    ///
    ///     d/sigma = (1 + 0.2977 T*) / (1 + 0.33163 T* + 0.0010477 T*^2)
    ///
    /// Cotterman, Schwarz & Prausnitz, AIChE J 32, 1787 (1986).  Within +-0.12%
    /// of the integral it stands in for over T* in [0.5, 10] -- see
    /// test_invariants INV-14, which checks it against that integral directly
    /// because no reference file can.
    static Matrix bh_diameters(const Matrix& sig_mix_, const Matrix& eps_mix_,
                               double beta_);

    FMSA_YK_dp make_at_rho(const Vector& rho_vec) const;

    // ───────── Baxter factor ─────────
    //
    // Q̂₀_ij(s) = δ_ij − √(ρᵢρⱼ)·e^{−sλ_ij}·[Q₀_ij·φ₁(σ_i,s) + Qpp_j·φ₂(σ_i,s)]
    //
    // Two routines, exactly as Python has two, and they are NOT interchangeable:
    //
    //   build_Qhat_real  (Python `_build_Qhat`)      real arithmetic, no series.
    //       Used only at the real Yukawa poles z > 0, where s is never small.
    //       Kept real because the whole b-table path is real in Python; routing
    //       it through a complex LU would add drift for nothing.
    //   build_Qhat       (Python `_build_Qhat_vec`)  complex, with the Taylor
    //       series of φ₁/φ₂ for |s·σ| < 1e-3, where the exact forms are 0/0.
    //
    // They disagree in that small-|sσ| corner by construction; that is the
    // point of the split, not an inconsistency to paper over.
    Matrix  build_Qhat_real(double s) const;
    CMatrix build_Qhat(Complex s) const;

    // The density-free kernel of Qhat0: Qhat0 = I - D^(1/2) M(s) D^(1/2).
    // Same expression as build_Qhat_real with the sqrt(rho_i rho_j) stripped,
    // so the propagator can be de-normalised without dividing by a root that
    // may be zero.
    Matrix build_M(double s) const;

    // ───────── DCF ─────────
    double get_c1_inner(double r, int i, int j) const;
    double get_HS_PY(double r, int i, int j) const;
    double get_HS_FMT(double r, int i, int j) const;

    // The FMT weight convolutions at r, for the (i,j) pair:
    //   w22  = omega2^i (*) omega2^j       Bij = omega2^i (*) omega3^j
    //   Bji  = omega3^i (*) omega2^j       V   = omega3^i (*) omega3^j
    //   lapV = laplacian of V, which supplies the vector-weight pair via
    //          w_v2(k) = -i k w_3(k)  (so no separate geometry is needed).
    // Exposed because each has an EXACT zeroth moment -- 4*pi*Int r^2 w dr is
    // the product of the two weights' own zeroth moments -- which pins the
    // r < |Ri-Rj| branch and the piecewise algebra with no reference data at
    // all.  get_HS_FMT calls this, so the test exercises the real code path.
    void fmt_weights(double r, int i, int j, double& w22, double& Bij,
                     double& Bji, double& V, double& lapV) const;
    double get_c_total(double r, int i, int j, HsRef hs_ref = HsRef::kFmt) const;

    // Baxter real-space q_ij(t) on [lambda_ij, R_ij]; increasing-order coeffs.
    Vector q_coeffs(int i, int j) const;
    Vector qprime_coeffs(int i, int j) const;
    double q_eval(int i, int j, double t) const;
    double qprime_eval(int i, int j, double t) const;
    // q_ij is DISCONTINUOUS at t = lambda_ij, so q'_ij carries a Dirac delta of
    // this weight.  Dropping it leaves c(r) looking plausible while breaking
    // the PY compressibility identity by 39% -- see test_invariants.
    double q_jump(int i, int j) const;
    double conv_int(int i, int j, int m, double r) const;

    // ───────── k-space ─────────
    /// At or below this |k|, the h1 sine transform is evaluated at
    /// `kKZeroSample` instead, because 1/k is a literal 0/0 at k = 0.
    ///
    /// Deliberately FAR below the smallest k any reference case uses (1e-6):
    /// this branch is for k == 0 alone -- an FFT grid's DC component, and the
    /// point the compressibility is read off -- and every gated value must
    /// keep the original code path bit-for-bit.
    static constexpr double kKZeroThreshold = 1e-9;
    /// Where the limit is sampled.  L(k) is flat to 1e-16 across 1e-6..1e-9,
    /// so this is the converged plateau, not an extrapolation.
    static constexpr double kKZeroSample    = 1e-8;

    /// -2 Im(H1hat(ik))/k, evaluated literally.  Singular at k = 0; callers
    /// go through kspace_C1t_F, which supplies the limit there.
    Matrix h1_sine_transform(double k) const;

    void   kspace_C1t_F(double k, Matrix& C1t, Matrix& F) const;
    Matrix get_c1hat_k(double k) const;
    Matrix get_chat_k(double k) const;

    // ───────── energy-route kernels ─────────
    CMatrix b_of_s(Complex s) const;        // B₁(s)_ij = e^{−sR_ij}·b_ij(s)
    CMatrix H_of_s(Complex s) const;        // Q̂₀ᵀ(s)⁻¹·B₁(s)·Q̂₀(s)⁻¹
    CMatrix get_g0L_laplace(Complex s) const;
    double  get_g_contact(int i, int j, bool first_order) const;

    // The four wrappers FMSAFreeEnergy calls.  The argument order really is
    // inconsistent between them -- (i,j,s) here, (s,i,j) there -- and that is
    // the Python contract, shared with FMSASystem_YK.  Changing it would make
    // the two ports disagree silently at the call site.
    double G0red_laplace_ij(int i, int j, double s) const;
    double get_g0ij_contact(int i, int j) const;
    double get_g1ij_contact(int i, int j) const;
    double get_G1L_ij_shift(double s, int i, int j) const;

    // ───────── closed form, exposed for the tests ─────────
    const px::Pieces& closed_form_pieces(int i, int j) const;
    px::Pieces P_kernel(int i, int m) const;
    px::Pieces B_kernel(int m, int n) const;
    px::Pieces P_kernel_red(int i, int m) const;
    px::Pieces B_kernel_red(int m, int n) const;

private:
    void build_b_tables();
    void reduced_contact_sums();
    void build_closed_form();
    void build_closed_form_red();
};
