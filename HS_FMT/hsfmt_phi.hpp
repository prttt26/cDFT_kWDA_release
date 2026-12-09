#pragma once
#include <vector>
//  hsfmt::phi_fmt -- the FMT excess free-energy density and its derivatives.
//
//      Phi = -n0 ln(1-n3) + (n1 n2 - nv1 nv2) A(n3)
//                         + (n2^3 - 3 n2 nv2^2) phi(n3)
//
//  with, for the two White Bear flavours,
//
//      WB1  A = 1/(1-x),  phi = [x + (1-x)^2 ln(1-x)] / (36 pi x^2 (1-x)^2)
//      WB2  A = (1 + p2/3)/(1-x),  phi = (1 - p3/3) / (24 pi (1-x)^2)
//           p2 = [2x - x^2 + 2(1-x)ln(1-x)] / x
//           p3 = [2x - 3x^2 + 2x^3 + 2(1-x)^2 ln(1-x)] / x^2
//
//  Both reduce to Rosenfeld as x -> 0 and to Carnahan-Starling for a
//  one-component fluid.
//
//  ── ONE routine returns value AND derivatives ────────────────────────────
//  This is the design constraint, not a convenience.  The prototype computed
//  its free energy and its gradient in separate 300-430 line copy-pasted
//  routines, and they drifted: with deos==1 the gradient was White Bear II
//  while the free energy accumulated right after it was still White Bear I
//  (dft_LJ_FMSA_YK.cpp:3206-3219).  A CG line search assumes value and gradient
//  describe the same function, so that is not a small error.
//
//  Here there is exactly one expression per flavour and it emits both, so no
//  code path can pair one flavour's Phi with the other's dPhi/dn.
//
//  ── conditioning at small n3, which is the OPERATING regime ──────────────
//  A(x) and phi(x) both have removable 0/0 points at x = 0, and the obvious
//  expressions lose precision long before that.  This is not a corner case:
//  the MOF sample state (old/MOF_ads_cDFT_old/input.dat) has bulk eta ~ 6e-6, and
//  any profile has n3 -> 0 far from a wall.
//
//  Every one of those forms is built from the single series
//
//      S3(x) = Sum_{m>=3} x^m / (m(m-1))
//
//  whose terms are all one sign, and the identities
//
//      p2   = 2 S3 / x
//      p3   = [x^3 + 2(1-x) S3] / x^2
//      N(x) = x + (1-x)^2 ln(1-x) = x^2 + (1-x)(x^2/2 + S3)
//
//  so no expression here ever subtracts two nearly equal quantities.  Compare
//  the direct form of N: at x = 1e-8 it is a difference of O(1e-8) terms giving
//  O(1e-16), i.e. eight digits gone.

#include <array>

namespace hsfmt {

/// In lineage order.  All three are the SAME functional form with different
/// A(n3) and phi(n3); see the table above.
/// How the hard-sphere functional is WRITTEN -- which weights carry it -- as
/// opposed to WHICH functional it is (that is Flavour).
///
/// kScalarKR exists because the vector sector is not irreducible.  For Rosenfeld
/// it can be removed outright: Kierlik-Rosinberg (1990) give four scalar
/// weights whose Phi is the SAME function with nv1 = nv2 = 0, which works
/// because Rosenfeld satisfies the closure condition phi = A'/(24 pi).  Both
/// White Bears violate that condition, so for them a purely scalar rewrite
/// needs two extra Laplacian densities -- a different construction, derived and
/// verified in cpp/research/cDFT_WB_scalarized/ and not yet here.
///
/// ── the cost, which is intrinsic and not a defect ───────────────────────
/// Removing the vector sector is not free.  KR's weights are more SINGULAR in
/// real space (delta'-type shells), so in Fourier they do not decay --
/// w0hat = cos x + (x/2) sin x actually grows, where Rosenfeld's n0 weight
/// falls off.  On a grid that means aliasing, and the honest response is a
/// resolution requirement rather than a search for a bug.
///
/// Measured (test_fft3d G-8, worst |grad_KR - grad_vector| / scale):
///
///     R/dz     0.64     0.80     0.96     1.12     1.28     1.92
///     gap      3.5e-08  1.0e-09  6.6e-12  1.1e-13  1.0e-15  1.3e-15
///
/// It falls super-exponentially -- about 100x per 0.16 in R/dz -- and reaches
/// round-off at R/dz ~ 1.3, i.e. a sphere about 2.6 cells across.  That is a
/// spectral-convergence signature, which is what aliasing of a smooth but
/// non-decaying spectrum looks like, and it is cheap to satisfy.
///
/// OMEGA is bit-identical throughout, coarse grids included, because the KR
/// identity is a statement about the INTEGRAL: KR's n0 and n1 are different
/// FIELDS from Rosenfeld's, and only their integrals against Phi coincide.  So
/// the aliasing shows up in the pointwise gradient, not in the free energy.
///
/// kScalarKR pairs ONLY with kRosenfeld; `Functional` enforces that rather than
/// letting a White-Bear Phi be evaluated on KR weights, which would be silently
/// wrong -- every weighted density finite and plausible, the solver converging,
/// and the answer a functional nobody chose.
///
/// kScalarLaplacian is the extended form and works for all three flavours: it
/// keeps the standard n0..n3 and adds three Laplacian densities
///
///     m3 = grad^2 n3,   m2 = grad^2 n2,   M = grad^2 (Sum_i n3^i / (4 pi R_i))
///
/// so that
///
///     Phi = Phi|_{nv=0} + A_int(n3) M + b(n3) n2 m3 + c(n3) m2
///
/// with A_int' = A, b' = 3 phi, c' = -b.  M is a per-species-weighted sum, and
/// the count of extra densities is INDEPENDENT of the number of species (all
/// the per-species coefficients are proportional to the same A_int).  Derived
/// and verified in cpp/research/cDFT_WB_scalarized/.
enum class FmtForm {
    kVector,           ///< Rosenfeld's original: four scalars and two vectors
    kScalarKR,         ///< Kierlik-Rosinberg: four scalars (ROSENFELD only)
    kScalarLaplacian,  ///< four scalars + {M, m3, m2}; all three flavours
};

enum class Flavour {
    /// Rosenfeld (1989), the original FMT: A = 1/(1-x), phi = 1/(24 pi (1-x)^2).
    ///
    /// Equivalently WB2 with p2 = p3 = 0, and it shares WB1's A -- so it is not
    /// a separate code path, just the simplest member of the family.
    ///
    /// Two properties make it worth having rather than merely historical:
    ///
    ///   * its one-component bulk limit is the Percus-Yevick COMPRESSIBILITY
    ///     equation of state exactly, beta P = rho(1+eta+eta^2)/(1-eta)^3 --
    ///     an exact identity to gate on, and a different one from the
    ///     Carnahan-Starling that both White Bears reduce to;
    ///   * its direct correlation function IS the PY (Lebowitz) DCF for hard
    ///     sphere mixtures.  That is what Rosenfeld constructed the weights to
    ///     reproduce, and it lets an FMT-route DCF be checked against a
    ///     Baxter/PY one computed by completely different machinery.
    ///
    /// Thermodynamically it is the weakest of the three -- PY-compressibility
    /// overestimates the pressure, which is exactly what the White Bears were
    /// built to fix -- so it is not the default.  It is the right choice when
    /// the rest of the calculation is PY-based and consistency matters more
    /// than accuracy.
    kRosenfeld,
    kWB1,  ///< White Bear I (Roth, Evans, Lang & Kahl 2002)
    kWB2,  ///< White Bear II (Hansen-Goos & Roth 2006) -- for asymmetric mixtures
};

/// "Rosenfeld" / "WB1" / "WB2" -- one spelling, so diagnostics and tests cannot
/// drift from the enum as flavours are added.
const char* name(Flavour flavour);

/// The six weighted densities at one point, in the order used throughout:
/// n0, n1, n2, n3, nv1, nv2.
struct NAlpha {
    double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0, nv1 = 0.0, nv2 = 0.0;
};

/// Phi and dPhi/dn_alpha, from one expression.
struct PhiResult {
    double phi = 0.0;
    std::array<double, 6> d{};   ///< d[0..5] = dPhi/d{n0,n1,n2,n3,nv1,nv2}
};

PhiResult phi_fmt(const NAlpha& n, Flavour flavour);

/// A(x) and phi(x) with their first derivatives -- exposed for testing that
/// the bulk limit and the small-x series behave.
struct AuxResult { double A, dA, phi, dphi; };
AuxResult fmt_aux(double x, Flavour flavour);

/// The same, carrying second derivatives -- what the Hessian needs.
struct AuxResult2 { double A, dA, ddA, phi, dphi, ddphi; };
AuxResult2 fmt_aux2(double x, Flavour flavour);

/// d2(Phi)/dn_a dn_b, symmetric, indexed {n0,n1,n2,n3,nv1,nv2} as everywhere.
///
/// Needed for a Hessian-vector product, and therefore for Newton.  Phi depends
/// on rho only through the weighted densities, so the full second functional
/// derivative factorises as
///
///     d2/drho_i drho_j Int Phi = Sum_ab w_a^i (*) H_ab (*) w_b^j
///
/// -- the SAME forward weight convolution and the SAME adjoint the gradient
/// already uses, with this 6x6 matrix in between.  That is why Newton costs
/// barely more per iteration here than Picard does.
struct PhiHessian { double h[6][6]{}; };
PhiHessian phi_fmt_hessian(const NAlpha& n, Flavour flavour);

// ══════════════════════════════════════════════════════════════════════════
//  The extended scalar form
// ══════════════════════════════════════════════════════════════════════════

/// A_int, b and c -- the three coefficient functions of the extended scalar
/// form, defined by A_int' = A, b' = 3 phi, c' = -b with all three vanishing at
/// n3 = 0.  (That constant is a gauge choice: any constant drops out of the
/// integral, because Int m3 = Int m2 = 0 on a periodic cell.)
///
/// ── why a table, and why in s = -ln(1-n3) ──────────────────────────────
/// Only Rosenfeld has ELEMENTARY closed forms.  WB1 and WB2 do not, and a
/// hand-derived expression for them is precisely the kind of thing that would
/// be wrong in a way every gate below still passes.  So all three come from one
/// tabulation, and closed forms are used to GATE that machinery rather than to
/// special-case it.
///
/// "Elementary" is the operative word, and it was worth pinning down: WB1 and
/// WB2 DO have closed forms, in terms of the dilogarithm Li2.  All three
/// coefficients reduce to
///
///     Int_0^x ln(1-t) / (t(t-1)) dt = (1/2) ln^2(1-x) + Li2(x)
///
/// and -- the part that is not obvious until it is written out -- every
/// ln^2(1-n3) then CANCELS, leaving only s, n3 and Li2.  See
/// `fmt_scalar_closed_form`.  That is a stronger statement than the table
/// needed, so the table stays and the closed form gates it; the two agree to
/// 1e-16..5e-14 over the whole range, which is what makes each a check on the
/// other rather than a restatement.
///
/// The grid is uniform in s = -ln(1 - n3) rather than in n3, because every one
/// of these functions is driven by 1/(1-n3) powers: in s they are tame, the
/// nodes cluster where they must, and for Rosenfeld and WB1 A_int(s) = s
/// exactly.
///
/// Node values come from a corrected trapezoid, which is EXACT for the cubic
/// Hermite the lookup then uses, and node derivatives are exact by
/// construction (they are A, 3 phi and -b themselves).  So the interpolant and
/// its defining ODE agree at every node by construction.
class FmtScalarCoeffs {
public:
    explicit FmtScalarCoeffs(Flavour flavour);

    struct Value { double A_int, b, c; };
    /// Throws if n3 is outside [0, 1); a caller that has let the packing run
    /// away should hear about it here rather than read an extrapolation.
    Value at(double n3) const;

    Flavour flavour() const { return flavour_; }
    double n3_max() const;

private:
    Flavour flavour_;
    double h_ = 0.0;                       ///< node spacing in s
    std::vector<double> ai_, bi_, ci_;     ///< values at the nodes
    std::vector<double> dai_, dbi_, dci_;  ///< d/ds at the nodes
};

/// The dilogarithm Li2(x) for x in [0, 1), taken in s = -ln(1-x).
///
/// In s rather than x because that is the only way to keep the n3 -> 1 end --
/// the end FMT actually needs -- at full precision.  Given x, one must form
/// 1 - x and then ln(1 - x), and each is a subtraction from 1 that throws away
/// digits: measured, the coefficient integral loses accuracy from 1.9e-17 to
/// 1.7e-11 between s = 4 and s = 16 purely from being handed x instead of s.
/// That is also why no general-purpose library helps here -- GSL 2.7.1 has
/// `gsl_sf_dilog`, and it agrees with this to 5e-16 on Li2 itself, but its
/// scalar API can only accept x, so it inherits the cancellation it did not
/// cause.  The shipped table is already parameterised by s, so nothing had to
/// be redesigned to get this.
double fmt_dilog_of_s(double s);

/// A_int, b and c in closed form, as an independent check on FmtScalarCoeffs.
///
/// Argument is s = -ln(1-n3), matching `fmt_dilog_of_s` and the table's own
/// grid variable. At s = 0 all three coefficients are exactly zero.
/// Small s is where these lose the most: the numerators are
/// differences of O(s) terms whose leading parts cancel, so the worst measured
/// disagreement with the table (1.6e-13) sits at s = 0.02, not at the dense
/// end.  Accurate enough to gate a table, not a reason to replace one.
FmtScalarCoeffs::Value fmt_scalar_closed_form(double s, Flavour flavour);

/// Phi and its seven partials for the extended scalar form.
struct PhiScalarResult {
    double phi;
    /// d/d{n0, n1, n2, n3, M, m3, m2}
    double d[7];
};
PhiScalarResult phi_fmt_scalar(double n0, double n1, double n2, double n3,
                               double M, double m3, double m2,
                               Flavour flavour, const FmtScalarCoeffs& co);

/// beta*F_HS/V of a UNIFORM fluid, from the same Phi: the functional's own
/// bulk limit.  This -- not an external equation of state -- is what the
/// engine's reservoir is derived from, so that a uniform fluid is an exact
/// stationary point of Omega.
double betaf_hs_bulk(const double* rho, const double* diameters, int n_species,
                     Flavour flavour);

}  // namespace hsfmt
