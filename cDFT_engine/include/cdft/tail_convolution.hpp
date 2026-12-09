#pragma once
#include <string>
//  cdft::TailConvolution -- the mean-field (MSA/RPA) attractive term in 1D planar
//  geometry.
//
//      F_mf[rho]/A = 1/2 Sum_ij Int Int rho_i(z) rho_j(z') ubar_ij(z-z') dz dz'
//
//  where ubar is the PLANAR PROJECTION of the pair potential,
//
//      ubar(s) = Int dx dy beta_u(sqrt(x^2+y^2+s^2))
//              = 2 pi Int_{|s|}^{inf} r beta_u(r) dr
//
//  which for an LJ tail is elementary -- no FFT, no radial grid.
//
//  ── truncation: the POTENTIAL is truncated, not the kernel ───────────────
//  A tail cannot be carried to infinity on a finite grid, and the choice of
//  what to truncate decides whether the bulk limit is exact or merely close.
//
//  Truncating the potential at r_cut, u_trunc(r) = u(r) Theta(r_cut - r), gives
//
//      ubar_trunc(s) = 2 pi Int_{|s|}^{r_cut} r beta_u(r) dr   for |s| < r_cut
//
//  and then, EXACTLY,
//
//      Int ubar_trunc(s) ds = 4 pi Int_0^{r_cut} r^2 beta_u(r) dr
//
//  (swap the order of integration).  So the discrete sum of the cell weights
//  equals the truncated second moment identically, the uniform fluid is an
//  exact stationary point, and the model being solved is "LJ truncated at
//  r_cut" -- the same well-defined model a simulation would use.
//
//  Truncating the KERNEL instead would leave the bulk limit off by the
//  neglected tail, which decays only as (sigma/r_cut)^3: reaching 1e-14 that
//  way would need r_cut ~ 5e4 sigma.
//
//  ── cell-integrated, as everywhere else ──────────────────────────────────
//  The stored weight is K(d) = Int_{cell d} ubar(s) ds, so the convolution is
//  exact for piecewise-constant rho and the kink at |s| = r_split costs nothing.

#include "cdft/backend.hpp"
#include "cdft/bulk_model.hpp"
#include "cdft/grid.hpp"

#include <memory>
#include <vector>

namespace cdft {

/// How the attractive tail is treated.  A LADDER of approximations to the same
/// physics, with ONE thing held fixed throughout: the hard-sphere reference is
/// always FMT.  FMT's weights are analytic and non-local already, so the core
/// never needs a density approximation -- every rung below is a statement about
/// the TAIL and nothing else.  That is what makes the rungs comparable.
///
///   kMfPotW_NoKernel_NoQuad     1/2 SumSum Int Int rho_i(r) rho_j(r') beta u_ij(|r-r'|)
///                  Non-local.  The default.
///   kMfDeltaW_NoKernel_NoQuad  Int dr [ 1/2 SumSum rho_i(r) rho_j(r) M_ij ]
///                  The same integrand at the LOCAL density: the second moment
///                  M_ij survives, the range does not.
///
/// The two share a bulk limit EXACTLY -- both collapse to 1/2 SumSum rho rho M
/// -- so beta P, beta mu and the exact stationarity of a uniform fluid are
/// untouched, and any difference between them is purely a statement about
/// inhomogeneity.  That is the point: it isolates what the tail's RANGE
/// contributes, with the equation of state held fixed.
///
/// LDA is the cruder rung and is expected to LOSE structure, not gain it: a
/// local term cannot correlate neighbouring cells, so the tail stops
/// contributing any layering of its own.  It is here to be compared against,
/// and later against RDA/WDA on the same footing.
///   kMfBulk_ModelBulk_dBulk           betaF[rho_b] + Sum_i Int mu_i^b (rho_i - rho_b_i)
///                  + 1/2 SumSum Int Int K_ij(|r-r'|) drho_i(r) drho_j(r')
///                  with K = -c^(2)(r; rho_b) from BulkModel::rda_kernel.
///                  A second-order expansion about the BULK reservoir.
///   kMfWtd_NoKernel_NoQuad Int f_tail(rhobar(r)) dr,  rhobar_j = w_j (*) rho_j
///                  The local rung with the density SMOOTHED first.
///
/// ── "WDA" names several DIFFERENT schemes; this is one of them ──────────
/// MOF_ads_cDFT_old separates five, and the distinction is real -- they weight
/// different objects.  Restricted to the tail (the core is always FMT here):
///
///   kMfWtd_NoKernel_NoQuad   the FREE ENERGY at the weighted density.  Implemented.
///                    ~ the prototype's MODE_WDA_FREE_ENERGY (Curtin-Ashcroft),
///                    except that CA writes Int rho psi(rhobar) while this
///                    writes Int f(rhobar) -- the symmetric form, see below.
///   [WdaTar1]        DELIBERATELY NOT BUILT.  Tarazona's weight is linear in
///                    density, w = w0 + rhobar w1, and that first-order
///                    truncation was found to fail badly at high density --
///                    which is the regime adsorption lives in, so the scheme is
///                    not usable here.  Its absence is a decision, not a gap.
///                    (MODE_WDA_TAR1 in the prototype.)
///   [WdaKernel]      RDA with the reference density made LOCAL:
///                    c^(2)(r; rhobar(r)) instead of c^(2)(r; rho_b).  Needs
///                    c^(2) tabulated in rho and interpolated.  MODE_WDA_KERNEL.
///   [WdaResidual]    the non-local functional PLUS a local correction
///                    Int [psi_model(rhobar) - psi_thisfunctional(rhobar)].
///                    MODE_WDA_RESIDUAL / MODE_WDA_FE_RESIDUAL.
///
/// Only the first is built.  The names in brackets are not placeholders for
/// "more of the same" -- each weights a different object and can disagree with
/// the others, which is why the prototype kept them apart and why lumping them
/// under one enumerator would be a mis-statement.
///
/// One note on the symmetric form.  CA's Int rho psi(rhobar) is NOT symmetric
/// under i<->j when the weight is per species (as it is here, radius R_j), and
/// its gradient then stops being the derivative of its value -- measured 147%
/// off before this was fixed.  Int f(rhobar) gives the operator W M W, which is
/// symmetric because W and M are.  Whether the prototype's scheme A carries
/// that defect is worth checking when it is next opened.
///
/// Three of these are one form with different weights, which is the clearest
/// way to see the ladder:
///
///     psi_i(r) = Sum_j M_ij rhobar_j(r),   F = 1/2 Int rho psi
///
///     kMfDeltaW_NoKernel_NoQuad   w = delta          no smoothing at all
///     kWda            w = normalised sphere of radius R_j
///     kMfPotW_NoKernel_NoQuad      w = beta u_ij / M_ij   -- smoothing by the potential
///                     itself, which reproduces the exact double integral
///
/// So mean field is not outside the family: it is the member whose weight is
/// the interaction it came from.  LDA is the member with no weight.
enum class TailTreatment {
    kMfPotW_NoKernel_NoQuad,
    kMfDeltaW_NoKernel_NoQuad,
    kMfBulk_ModelBulk_dBulk,
    kMfWtd_NoKernel_NoQuad,
    /// The non-local functional PLUS a local correction at the weighted
    /// density: Int [f_model(rhobar) - f_meanfield(rhobar)] dr.  Unlike every
    /// other entry this is an ADD-ON rather than a replacement -- the
    /// mean-field tail stays, and the correction supplies whatever equation of
    /// state the model has that mean field does not.  MODE_WDA_RESIDUAL.
    kModelWtd_Pot_dRho_ResMf,

    /// RDA's non-local term (the MODEL's kernel) PLUS the residual add-on
    /// (the MODEL's free energy).  The only rung where both come from the
    /// model, which is what makes it the one that can ask whether the model's
    /// c^(1) and its f are consistent with each other.
    ///
    /// The residual is measured against the RDA's OWN bulk value, not the mean
    /// field's -- otherwise the uniform fluid stops being stationary and the
    /// contact theorem would be reading that error instead of the model.
    kModelWtd_ModelBulk_dBulk_ResBulkQuad,
    /// RDA with the reference density made LOCAL: c^(2)(r; rhobar(r)) instead
    /// of c^(2)(r; rho_b).  The kernel is tabulated at a few densities and
    /// blended by the local weighted density.  MODE_WDA_KERNEL.
    kMfBulk_ModelWtd_dBulk,

    /// kMfBulk_ModelWtd_dBulk's non-local term (the model's c^(2), with the reference
    /// density LOCALISED) PLUS the residual add-on (the model's free energy).
    /// The (EOS = FMSA, DCF_model = 2) cell.
    ///
    /// Well posed for the same reason kModelWtd_ModelBulk_dBulk_ResBulkQuad is -- one model, one
    /// potential, both halves -- but its baseline is NOT kModelWtd_ModelBulk_dBulk_ResBulkQuad's.  The
    /// non-local term blends the tabulated kernels by lambda_m(rho_tot), so
    /// what it already supplies at a uniform density carries that blend:
    ///
    ///   base(rho) = 1/2 rho_b rho_b M + Sum mu_ref . drho
    ///             + 1/2 Sum_ij drho_i drho_j K_ij(rho_tot),
    ///   K_ij(t)   = Sum_m lambda_m(t) M_m,ij
    ///
    /// so it is not a quadratic form and its Hessian depends on rho.  Getting
    /// that wrong is invisible in the value and the gradient -- see the note on
    /// `baseline_hessian`, which is where the last one hid.
    kModelWtd_ModelWtd_dBulk_ResWtdQuad,

    /// ── the CELL-AVERAGE RDA: one reference density for the whole periodic cell ──
    ///
    /// Named for where the reference density comes from, as kMfBulk_ModelBulk_dBulk is: kMfBulk_ModelBulk_dBulk expands
    /// about the reservoir rho_b, these about the average of the periodic cell
    /// they are solved in.  Two members, self-consistent and strict; with an open
    /// system (V -> inf) both collapse onto kMfBulk_ModelBulk_dBulk as 1/V (CELL_RDA.md, M6).
    ///
    /// ── the SELF-CONSISTENT cRDA (SC cell RDA) ──────────────────
    /// Denton-Ashcroft's "modified weighted-density approximation", MWDA -- a
    /// name that describes no weighted-density field, since there is none:
    ///
    ///   beta F_tail = N psi(rhohat),
    ///   rhohat = rho_avg + Int drho (K(rhohat) * drho) / (2 psi'(rhohat) N)
    ///
    /// with N = Int rho, rho_avg = N/V, drho = rho - rho_avg, and K(x) the same
    /// reference ladder kMfBulk_ModelWtd_dBulk blends.  That is exactly DA's double average
    /// with w_hat(k != 0) = -c_hat/(2 psi') and w_hat(0) = 1, rearranged so the
    /// k = 0 part is visible (research/cDFT_WDA_weight/CELL_RDA.md, M1).
    ///
    /// Not a weight choice for an existing rung: the free energy FORM changes,
    /// from a local density of free energy to one global scalar.  What makes it
    /// buildable where a self-consistent rhobar FIELD is not: F depends on rho
    /// only through N and the M quadratic forms Int drho (K^m * drho), so the
    /// gradient is an ordinary convolution and the Hessian the kernel plus a
    /// low-rank correction -- `smooth()` is never called.
    ///
    /// To first order in the fluctuation it IS the strict member below
    /// (theoretical_verification/sympy/cell_rda_strict_vs_self_consistent.py, C2): F_SC - F_strict = O(J^2/N).
    ///
    /// Two members, told apart by where psi comes from, because the (EOS,
    /// DCF_model) cell has to decide it and the input file must not do so
    /// silently:
    ///
    ///   kMfScCell_ModelScCell_dCell  psi = this functional's own mean-field bulk, 1/2 M rho.
    ///                      Then beta F_tail = V f_MF(rho_avg)
    ///                                     + 1/2 Int drho (K(rhohat) * drho):
    ///                      an RDA expanded about the BOX AVERAGE with its kernel
    ///                      at the self-consistent rhohat.  With a density-
    ///                      independent kernel it IS kMfPotW_NoKernel_NoQuad (M4).
    ///   kModelScCell_ModelScCell_dCell      psi = the model's beta_f_tail / rho.
    ///
    /// PERIODIC boxes only, refused otherwise at construction: with a fixed
    /// exterior the box is attached to an infinite reservoir and N, V have no
    /// meaning.  A mixture needs a tensor or separable table -- one scalar
    /// rhohat is enough, but the kernel is read at the BOX composition
    /// (CELL_RDA.md, MX1-MX3).
    kMfScCell_ModelScCell_dCell,
    kModelScCell_ModelScCell_dCell,

    /// ── the STRICT cRDA: the SC cell RDA with its root removed ──────
    ///
    ///   beta F_tail = V f(sigma) + 1/2 Sum_st Int drho_s (K_st(sigma) * drho_t),
    ///   sigma_s = N_s / V,   drho_s = rho_s - sigma_s
    ///
    /// kMfBulk_ModelBulk_dBulk expanded about the BOX AVERAGE instead of the reservoir, and cut at
    /// second order: f and K are both read at sigma, the linear term vanishes
    /// because Int drho = 0, and nothing is solved for.  It is the control for
    /// the SC cell RDA -- the same reduction (F through N_s and Phi_m only), the same
    /// window, the same f source, so a difference between the two is the
    /// self-consistent shift rhohat - rho_avg and the higher orders N psi(rhohat)
    /// carries past the quadratic, and nothing else.  With sigma = rho_b it IS
    /// kMfBulk_ModelBulk_dBulk's value, and its gradient differs from kMfBulk_ModelBulk_dBulk's by a constant.
    ///
    ///   kMfCell_ModelCell_dCell  f = this functional's own mean-field bulk (EOS 2)
    ///   kModelCell_ModelCell_dCell      f = the model's beta_f_tail (EOS 0)
    ///
    /// Periodic boxes only, and a mixture needs a tensor or separable table, for
    /// the SC cell RDA's reasons.
    kMfCell_ModelCell_dCell,
    kModelCell_ModelCell_dCell,

    /// ── a WDA with an explicit FLUCTUATION correction ───────────────────
    ///
    ///   beta F_tail = Int f_model(s) dr
    ///               + 1/2 Sum_m Int lambda_m(s) drho (M_m * drho) dr,
    ///   s = w * rho,   drho = rho - s
    ///
    /// The first term IS a WDA -- the free energy evaluated at a weighted
    /// density -- and the rung is named for what the second one adds.  It was
    /// first written as an RDA whose reference density had been localised, and
    /// that framing was wrong: `s` is a weighted density, so calling it a
    /// reference density hid which family it belongs to.
    ///
    /// ── what separates it from a classical WDA ──────────────────────────
    ///
    /// Not the presence of a weighted density, which every WDA has.  It is what
    /// the WEIGHT is asked to do.  In Curtin-Ashcroft, Tarazona and
    /// Denton-Ashcroft the weight carries the whole non-locality and is
    /// therefore pinned by "reproduce c^(2) in the uniform limit" -- which makes
    /// it density-dependent and implicit (rhobar has to be solved for).  Here
    /// the weight only COARSE-GRAINS: it is a fixed normalised sphere, free to
    /// choose, and reproducing c^(2) is the second term's job.  The quantity no
    /// WDA forms, and the one this rung turns on, is drho = rho - s.
    ///
    /// Against the neighbours it changes one thing each time: kModelWtd_Pot_dRho_ResMf is
    /// mean field + Int[f_model(rhobar) - f_MF(rhobar)]; this replaces that
    /// residual's baseline with ZERO and its mean-field quadratic form with one
    /// built on drho and on the kernel read at s.  kMfBulk_ModelWtd_dBulk localises only the
    /// KERNEL and keeps rho - rho_b as its fluctuation, which in a
    /// liquid-vapour interface is O(rho_l - rho_v) on one side; drho = rho - s
    /// is small everywhere.
    ///
    /// Two consequences that are not accuracy claims but identities:
    ///
    ///  - Its residual BASELINE is zero.  drho vanishes at every uniform state,
    ///    so the non-local term supplies nothing there and the bulk free energy
    ///    is f_model(rho) at EVERY density -- not just at rho_b, which is the
    ///    most kMfBulk_ModelBulk_dBulk can manage.
    ///  - rho_b does not appear in the functional at all.  With N fixed and mu
    ///    an output the physical problem does not contain a reservoir density,
    ///    and this is the only rung on the reference-density axis that can say
    ///    so (research/cDFT_WDA_weight/open_region_wda/GATES_AND_WDA_RUNGS.md, gate G4).
    ///
    /// Second-order response at a uniform rho, with w normalised:
    ///
    ///   -chat(k) = f''(rho) what(k)^2 + Khat(k; rho) (1 - what(k))^2
    ///
    /// exact at k = 0 (the compressibility of its own f) and as k -> infinity
    /// (the model's c^(2)).  So what_hat is a CROSSOVER SWITCH: small k uses the
    /// free energy, large k uses the direct correlation function, and the
    /// weight's range decides where the seam falls.  That is why `wdaradius=` is
    /// a physical knob here and not a numerical one -- too short leaves what ~ 1
    /// out to large k, so the kernel is switched off everywhere and only f''
    /// remains, which is NEGATIVE inside a two-phase region and leaves the
    /// interface Hessian indefinite; too long over-smooths s towards the box
    /// average, i.e. towards the cell rungs.  It is NOT second-order exact at every density -- kCompressSmth_ModelAllRho_dSmthSet
    /// is, and that is the price of being able to use the model's own f on
    /// whichever route it was built for.
    ///
    /// Derivation and the gradient's closed form:
    /// theoretical_verification/sympy/wda_fluct_gradient.py (L0/L1/L2/L2b),
    /// research/cDFT_WDA_weight/open_region_wda/WDA_FLUCT.md.
    kModelSmth_ModelSmth_dSmth,

    /// ── the weighted-kernel + fe-WDA rung with its expansion point at ZERO ──
    ///
    ///   beta F_tail = 1/2 Sum_m Int lambda_m(rhobar) rho (M_m * rho)
    ///               + Int [ f_model(rhobar) - 1/2 Khat(0; rhobar) rhobar^2 ]
    ///
    /// kModelWtd_ModelWtd_dBulk_ResWtdQuad's formulas hold for ANY expansion point,
    /// zero included; this is that rung at rho_b = 0.  It is also
    /// kModelSmth_ModelSmth_dSmth with the two terms it dropped PUT BACK
    /// (theoretical_verification/sympy/fluct_is_a_truncation.py):
    ///
    ///   this - fluct = u.K.rhobar + 1/2 rhobar.(K - K0).rhobar,   u = rho - rhobar
    ///
    /// the second of which is the response of the SMOOTHED density's own
    /// non-uniformity through the kernel's finite range -- what P3 showed the
    /// fluctuation rung could not do without.  Neither term contains rho_b, so
    /// putting them back costs nothing on gate G4: rho_b still does not appear in
    /// the functional at all, the vacuum is zero by construction, and the uniform
    /// limit is f_model at every density (the baseline cancels the quadratic form
    /// exactly there).
    kModelWtd_ModelWtd_dRho_ResWtdQuad,
    /// The finite-FFT WDA that is EXACT at second order at every uniform density
    /// (research/cDFT_WDA_weight/FINITE_FFT_EXACT_WDA.md, the "quadratic completion"):
    ///
    ///   Phi = f(s) + 1/2 grad f(s).u0 + Sum_t 1/2 Lambda_t(s) s.u_t + 1/2 Sum_t lambda_t(s) u0.u_t
    ///   s = w * rho,  u0 = rho - s,  u_t = T_t * rho - m_t s,  K(k; rho) = Sum_t lambda_t(rho) T_t(k)
    ///   f(s) = Int_0^1 (1 - tau) s.K0(tau s).s dtau,  Lambda_t(s) = Int_0^1 lambda_t(tau s) dtau
    ///
    /// Its second functional derivative at ANY uniform rho is K(k; rho) exactly, whatever the
    /// (linear, normalised) weight w, and its bulk free energy is the compressibility route of K.  A normalised
    /// DENSITY-DEPENDENT weight (Tarazona's, scalar or matrix) keeps that too: it adds only dPhi/ds . D2S[v, v],
    /// and dPhi/ds vanishes at uniform states -- identically for one species, through the stationary gauge for a
    /// mixture (Backends::wda_exact_stationary_gauge; research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md §9).
    /// No reference density, no ladder: the tables are the model's fixed spectra T_t and the
    /// weights lambda_t its closed forms (Backends::wda_tables + separable_weights).  Checked at
    /// construction (Functional::WdaExactReport) -- including the integrability conditions a
    /// MIXTURE needs.  FMSA's mixture c^(2)(k = 0) is not the Hessian of any free energy, so no
    /// functional is exact for it at every composition; a mixture is refused rather than approximated.
    kCompressSmth_ModelAllRho_dSmthSet,

    /// Curtin-Ashcroft, with the MODEL's own tail free energy:
    ///
    ///   F_tail = Int Sum_l rho_l(r) psi_l(rhobar(r)) dr,   psi_l(s) = Int_0^1 d_l f_tail(t s) dt
    ///
    /// so that a uniform fluid gives back f_tail(rho) exactly (Euler's identity along the ray) and the
    /// reservoir is the model's own.  This is the form the mixture WEIGHT was derived for
    /// (research/mixture_wda_weight): its second functional derivative at a uniform state is
    ///
    ///   -c-hat = Psi W + (Psi W)^T + W^T A W + T + T^T,  T = W^T M,  M_bj = Sum_a P_a d_b W_aj
    ///
    /// -- the equation the density-dependent weight is chosen to satisfy order by order, which is why
    /// "which weight is better" is a question only this rung can ask.  Any weight may drive it: the
    /// linear ones, Tarazona's scalar form, or the matrix form (kTarazonaMatrix).
    ///
    /// NOT kMfWtd_NoKernel_NoQuad, which is Int f_tail(rhobar) with the mean-field moment and a symmetric
    /// W M W operator.  Here psi is per species and the weight sits inside it, so the operator is
    /// J^T (.) rather than W (.) W and the rung needs the model's f_tail, its gradient and its Hessian.
    kRayWtd_NoKernel_NoQuad,

    /// ── the STRICT bulk RDA: the definition, taken literally ────────────────
    ///
    ///   beta F_tail = V f_E(rho_b) + Sum_i mu_E,i(rho_b) (N_i - rho_b,i V)
    ///               - 1/2 Sum_ij Int Int drho_i c_ij(|r - r'|; rho_b) drho_j,   drho = rho - rho_b
    ///
    /// kMfBulk_ModelBulk_dBulk with its zeroth- and first-order coefficients taken from the MODEL's
    /// tail free energy (f_E and mu_E = grad f_E, on whichever route the model was built for -- the
    /// energy route is the definition's) instead of from the mean-field moment.  The kernel, the
    /// expansion point and the fluctuation are the same, and nothing else is added: this rung has no
    /// weighted density and no residual, which is why it is not kModelWtd_ModelBulk_dBulk_ResBulkQuad
    /// (that one evaluates the model's f at rhobar(r) and subtracts the RDA's own baseline there).
    ///
    /// ── what it changes, and what it cannot ────────────────────────────────
    /// With the reference fixed, beta F_tail = A V + Sum_i b_i N_i + 1/2 Int Int rho K rho: A is a
    /// constant and b_i shifts mu_i, and a reservoir taken from this rung's OWN bulk limit shifts by
    /// the same b_i.  So the profile, the adsorption and every excess amount are those of
    /// kMfBulk_ModelBulk_dBulk to rounding; only beta Omega, beta P and beta mu -- the ABSOLUTE
    /// readings -- move, to the model's own values at rho_b.  Its bulk pressure is
    /// P_HS + (Sum_i rho_i mu_E,i - f_E), not P_HS + 1/2 M rho_b^2.
    ///
    /// It is the only rung on which the model's tail free energy reaches a bulk-expanded functional
    /// without a weighted density, which is what lets the arithmetic of the definition be tested:
    /// e.g. that a change in f_E (the shell patch `incore`) moves A and b and leaves the profile
    /// alone.  Uniform states other than rho_b are NOT f_model(rho): it is a second-order
    /// expansion, exact at rho_b only.
    ///
    /// Needs a model that returns a tail free energy at the reservoir (refused otherwise).
    kModelBulk_ModelBulk_dBulk,
    /// The SAME completion with the MODEL's bulk (research/cDFT_WDA_weight/ENGINE_REFREE_DESIGN.md; short name
    /// kWDAfe since 2026-11-18, cDFT_engine/NAMING.md §10).  kCompressSmth_ModelAllRho_dSmthSet plus one local
    /// add-on carrying the route mismatch m = f_E'' - K(0) with a fixed shape S (S(0) = 1):
    ///
    ///   Phi_R = df(s) + 1/2 grad df.u0 + 1/2 grad df.u_S + 1/2 u0.(grad grad df).u_S,
    ///   df = f_E - f_K  (f_E: beta_f_tail; f_K: the kernel's compressibility route),  u_S = S * rho - s
    ///
    /// so a uniform fluid is f_E and c^(2) = -[K + m S] at EVERY density (the uniform second variation of Phi_R
    /// is S df'' for any weight w).  No reference density anywhere.  S: Backends::refree_shape (null = w * w).
    kModelSmth_ModelAllRho_dSmthSet,
    /// feWDA2 (short name `feWDA2`, NAMING.md §10; research/fewda_coreweight, RESULT_mix1/2/3.md): the
    /// kModelWtd_Pot_dRho_ResMf add-on split into TWO local channels at two weighted densities,
    ///
    ///   Delta F = Sum_cells [ f_k(s) + Sum_i b_i (d_i f_k)(s) t_i ] + Sum_cells [ f_E(s^m) - P(s^m) ],
    ///   s_i = W(R_i) * rho_i, t_i = dW/dR(R_i) * rho_i, s^m_i = W(d_i) * rho_i, f_k = P - 1/2 s.M.s,
    ///
    /// P the N0-minimising Hessian projection of the model's k = 0 kernel K0 (mean field included; ideal gauge).
    /// The mean field 1/2 rho u rho stays the non-local term, as on kModelWtd_Pot_dRho_ResMf, and a uniform state
    /// gives f_E - 1/2 rho M rho exactly (t = 0), so the reservoir is that rung's.  The tail weight IS the m channel's
    /// (TailWeight::kSphereDiameter), so every report that reads f_E at rhobar reads it where this rung does.
    /// Needs Backends::fewda2 (cdft/fewda2.hpp).
    kModelWtd2_Pot_dRho_ResMf,
};

/// The rung's own name, for reports.  One spelling, so two applications naming
/// the same rung cannot disagree about what it is called -- which `mof` and
/// `slit` had already started to do with the FMT flavour.
const char* name(TailTreatment rung);

/// How the reference tables are interpolated between nodes.
///
/// The blend's smoothness is not cosmetic: it is only C0 for kLinear, so the
/// kernel KINKS at every node.  That is invisible in an integral like
/// beta Omega and very visible in the hard-wall contact value, which is a
/// quadratic extrapolated through three cells to the wall face.
enum class WdaBlend {
    kLinear,    ///< piecewise linear, C0.  Strictly inside the convex hull of
                ///< the tabulated kernels -- the only one that is.
    kHermite,   ///< cubic Hermite with five-point node slopes, C1.  Default.
    kSpline,    ///< not-a-knot cubic spline, C2.
};
/// "linear" / "hermite" / "spline" -- the spelling mof's --wda-blend takes.
const char* name(WdaBlend b);

/// The weight `w` in `rhobar_j = w_j (*) rho_j`, for the rungs where it is a
/// CHOICE rather than part of the rung's definition.
///
/// ── why only two values ─────────────────────────────────────────────────
/// The weight family has three members -- delta, the sphere of radius R_j, and
/// the potential itself, `beta u_ij / M_ij`.  The third one is NOT missing
/// here: it is indexed by the PAIR (i,j), so it never produces a single
/// `rhobar_j` per species.  It works for kMfPotW_NoKernel_NoQuad only because that rung
/// never forms `rhobar` at all; writing the mean field as `Sum_j M_ij rhobar_j`
/// is a way of SEEING the family, not a way of computing it.  Every consumer of
/// this enum -- `f_model(rhobar)`, `rda_kernel_at(i,j,r,rhobar)` -- needs one
/// density per species, so the pair-indexed member cannot be offered to them.
///
/// Leaving it out of the enum rather than rejecting it at run time is
/// deliberate: an illegal state that cannot be written down cannot be reached
/// by a caller that forgot to check.
///
/// Applies to kMfBulk_ModelWtd_dBulk, kModelWtd_Pot_dRho_ResMf and kModelWtd_ModelBulk_dBulk_ResBulkQuad.  For kMfPotW_NoKernel_NoQuad,
/// kMfDeltaW_NoKernel_NoQuad and kMfWtd_NoKernel_NoQuad the weight IS the rung (they are the three
/// family members), and for kMfBulk_ModelBulk_dBulk there is no `rhobar` to weight at all -- its
/// reference density is the bulk.
enum class TailWeight {
    kDelta,    ///< no range at all: rhobar = rho, evaluated cell by cell
    /// The normalised FMT w3, radius R_j = d_j / 2.  It is still the default ARGUMENT of
    /// Functional's constructors, which the tests build on, but it is NOT what a run gets:
    /// since main 6318eb2 (2026-10-06) Config's default is WeightSpec::sphere_radius_scale
    /// = 1.0, which narrows to kSphereDiameter.  Two defaults, deliberately: moving the
    /// constructor's would move every gate number built on it.
    kSphere,
    /// The normalised sphere of radius d_j, the DIAMETER -- eight times the
    /// volume kSphere averages over.
    ///
    /// This is not a variant for its own sake: it is the weight the archived
    /// prototype uses (`w_cor` in `wda_cg.cu`, 3(sin kd - kd cos kd)/(kd)^3),
    /// and it is the usual choice in the WDA literature, where the point of the
    /// coarse-graining is to sample the first coordination SHELL rather than
    /// the molecule's own volume.  kSphere exists because it reuses the FMT
    /// spectrum already in hand, which is a reason of convenience and was never
    /// a claim about which radius the average should have.
    ///
    /// The difference is not small: at 313 K in IRMOF-1 the residual rungs
    /// over-adsorb by 50-100% against the prototype's WDA isotherm at kSphere.
    /// So any comparison against an archived WDA line has to say which of the
    /// two radii it means, and a line labelled only "(WDA)" does not.
    kSphereDiameter,
    /// Tarazona's DENSITY-DEPENDENT weight, w(r; rhobar) = w0 + w1 rhobar + w2 rhobar^2 with his
    /// hard-sphere w_m (radial_poly.hpp), sigma the species' hard-sphere diameter, and rhobar
    /// the self-consistent root of rhobar = n0 + n1 rhobar + n2 rhobar^2, n_m = w_m (*) rho, in closed
    /// form.  In a MIXTURE species i's coefficients are evaluated at the packing seen at its size,
    /// rhobar_i = n0_i + n1_i t_i + n2_i t_i^2 with t_i = etabar / sigma_i^3 and ONE root per cell for
    /// etabar = Sum_j sigma_j^3 rhobar_j -- exact for identical species, where a per-species root is
    /// not.  The kernels must be built with the model's hs_diameter(i).  The map is NONLINEAR, so its Jacobian
    /// depends on the state and the Hessian carries a curvature term the linear weights do not
    /// (Functional::smooth_state / smooth_tangent / smooth_adjoint / smooth_curvature).
    /// w0 is the kSphereDiameter weight: the zeroth order IS that rung.
    kTarazona,

    /// The STRETCHED EXPONENTIAL, w_hat(k) = exp(-(k sigma)^p): a FIXED two-parameter shape,
    /// fitted to the Curtin-Ashcroft target in research/cDFT_WDA_weight.
    ///
    /// ⚠ IT USED TO REPORT kTarazona, AND THAT WAS A FALSE STATEMENT TO THE USER.  It borrowed
    /// that slot because the application hands its shape in through set_tarazona_weights() as
    /// (w0 = the shape, w1 = 0, w2 = 0), and with n1 = n2 = 0 the packing quadratic collapses so
    /// that rhobar = w0 (*) rho.  Sharing an implementation is not being the same weight: the
    /// banner said "weight kTarazona" for a run whose weight is density INDEPENDENT, and any rule
    /// written in terms of the slot classified it wrongly.  NAMING.md section 9 item 1 names this
    /// as the thing to fix first.
    ///
    /// ⚠ IT STILL USES THE SAME EVALUATOR, and that is now SAID rather than implied by the name.
    /// `Functional::weight_uses_smooth_state()` is true for it -- the general nonlinear map with
    /// its quadratic terms zero -- while `weight_is_density_dependent()` is FALSE, which is the
    /// truth the old single predicate could not express.  The two questions had the same answer
    /// for every weight that existed when the predicate was written, which is why one name served.
    kStretched,

    /// The MIXTURE generalisation of the above: the weight is a MATRIX and its density dependence is
    /// on the whole rhobar VECTOR,
    ///
    ///   rhobar_a = Sum_j W_aj(rhobar) (*) rho_j,   W(rhobar) = Sum_alpha rhobar^alpha W^(alpha),
    ///
    /// one term per multi-index |alpha| <= 2 (Functional::Backends::tarazona_matrix).  Two constructions
    /// fit it, and they differ only in the kernels handed in (research/mixture_wda_weight):
    ///   * the k-by-k least-squares DIAGONAL weight -- W^(alpha) diagonal, the best a scalar weight can
    ///     do, which for unequal diameters is not exact at any order (the off-diagonal condition
    ///     sphere(R_ij) = mean of the two spheres is false);
    ///   * the exact MATRIX weight, which solves every order -- only the symmetric part of B W is
    ///     constrained, so a matrix always exists -- given an antisymmetric psi gauge to keep its
    ///     coefficients bounded.
    /// kTarazona is the special case: diagonal kernels whose density argument is the packing seen at
    /// each species' own size.  The fixed point is a VECTOR quadratic here, so it is solved by Newton
    /// per cell rather than in closed form, and the Jacobian (I - D)^-1 is what the tangent, the
    /// adjoint and the curvature are all built from.
    kTarazonaMatrix,
};

// ══════════════════════════════════════════════════════════════════════════════════════════
//  THREE QUESTIONS THAT USED TO SHARE ONE PREDICATE
//
//  `weight_is_nonlinear(w)` was asked in three different places meaning three different
//  things, and for every weight that existed when it was written the three had the SAME
//  ANSWER, so one name served:
//
//     1. which machinery builds rhobar   -- smooth() or smooth_state()
//     2. is rhobar NONLINEAR in rho      -- the ray / stationary-gauge strategy
//     3. does the weight have a RADIUS   -- whether `wdaradius` can be applied
//
//  kStretched separates them.  Its rhobar is built by the smooth_state() machinery (1: yes),
//  it is LINEAR in rho (2: no -- the shape is fixed, w1 = w2 = 0), and it has no radius at
//  all (3: no -- its width comes from sigma and p).  Answering any of the three with one of
//  the others is wrong for it in one direction or the other, and the direction matters: ask
//  (2) where (3) is meant and a radius stops being refused on a weight that cannot take one.
//
//  This is the same defect as the `avg` integer that encoded shape, density dependence and
//  coefficient source at once -- one level down, in a predicate rather than a flag.
// ══════════════════════════════════════════════════════════════════════════════════════════

/// (1) True when rhobar is built through Functional::smooth_state() rather than smooth().
///
/// A statement about the EVALUATOR, not about the weight's mathematics.  kStretched is here
/// because the application hands its fixed shape in as (w0, 0, 0) and the general quadratic
/// map then collapses to rhobar = w0 (*) rho -- sharing an evaluator, not a nature.
inline bool weight_uses_smooth_state(TailWeight w) {
    return w == TailWeight::kTarazona || w == TailWeight::kTarazonaMatrix
        || w == TailWeight::kStretched;
}

/// (1a) True when rhobar is built by the SCALAR packing evaluator -- the three kernels
/// (w0, w1, w2) and the per-cell quadratic root -- as opposed to the matrix one.  This is what
/// the scalar branches of smooth_state / smooth_tangent / smooth_adjoint / smooth_curvature and
/// set_tarazona_weights() ask.  They used to ask `tail_weight_ == kTarazona`, which was right only
/// while the stretched exponential BORROWED that value.  The moment it got its own (kStretched),
/// smooth() sent it to smooth_state() (it does use that evaluator) and smooth_state() sent it
/// straight back to smooth() (it is not "kTarazona") -- unbounded mutual recursion, measured
/// 2026-09-24 as a mof run that printed its reservoir mu and never took a Newton step.  The
/// fifth name for one question, and the one whose absence hangs rather than misreports.
inline bool weight_uses_scalar_packing(TailWeight w) {
    return w == TailWeight::kTarazona || w == TailWeight::kStretched;
}

/// (2) True when rhobar is a NONLINEAR function of rho.
///
/// This is the one that decides whether a construction needs the density-dependent treatment
/// (third derivatives of the weights, the stationary gauge on a mixture's ray bulk).  FALSE
/// for kStretched: a fixed shape convolved with rho is linear in rho, whatever evaluator
/// computes it.
inline bool weight_is_density_dependent(TailWeight w) {
    return w == TailWeight::kTarazona || w == TailWeight::kTarazonaMatrix;
}

/// (3) True when `lambda * d` is a parameter this weight actually has.
///
/// Only the spheres.  kDelta has no sphere to scale, kStretched's width is set by (sigma, p),
/// and the Tarazona forms' by the density.  Asked as the NEGATIVE of (2) until 2026-09-24,
/// which was right only because no weight yet existed that was linear AND radius-free.
inline bool weight_has_radius(TailWeight w) {
    return w == TailWeight::kSphere || w == TailWeight::kSphereDiameter;
}

// (`tail_radius_refusal()` lived here.  It was main's parse-time radius refusal and had NO callers
//  after f94be96 took the WeightSpec side, whose parser refuses a radius beside any shape that has
//  none.  Removed 2026-09-24 rather than carried as corrected dead code: "does this weight have a
//  radius" is answered by weight_has_radius() above, gated against WeightSpec::has_radius().)

/// The weight's name, for the line a run prints about itself.
///
/// This exists because the log could not tell two of them apart: the print site
/// asked `weight == kDelta ? "delta" : "sphere"`, so kSphere and kSphereDiameter
/// -- the two whose COMPARISON is the whole question in the weight campaign --
/// both read "sphere".  A scan cannot be checked against its own log if the log
/// cannot say which of the two ran, and that is exactly how a null test was once
/// run on the wrong rung for a day.
///
/// The enum identifier, as `name(TailTreatment)` returns, plus the campaign's
/// own label where there is one, so either spelling greps.
const char* name(TailWeight w);

/// Which radial kernel a TailConvolution convolves.
enum class KernelSource {
    kPotential,   ///< beta_u_tail -- the mean-field term
    kRdaKernel,   ///< rda_kernel  -- minus the reference DCF
    /// No kernel at all.  Not a TailConvolution option -- nothing constructs
    /// one with it -- but a legal value of `TailSpec::c2_from`, for the rungs
    /// whose non-locality is in where f is evaluated rather than in a quadratic
    /// form (kMfPotW_NoKernel_NoQuad, kMfDeltaW_NoKernel_NoQuad, kMfWtd_NoKernel_NoQuad, kRayWtd_NoKernel_NoQuad).
    kNone,
};

// ═══════════════════════════════════════════════════════════════════════════
//  TailSpec -- what a rung IS, as data
//
//  Five orthogonal axes.  Every rung is a point in this space, and `spec()`
//  below is the single place that says which point.  Names, reports, the
//  construction-time refusals and the documentation tables are all meant to be
//  generated from it, so that they cannot drift apart -- which is what this
//  whole renaming exists to fix (NAMING.md).
//
//  ⚠ The axes are not decoration: a rung added without filling one in is a rung
//  half-built, and this codebase has shipped that failure twice (a rung left out
//  of a ladder whitelist gets M = 0, which deletes its quadratic form in
//  silence).  Filling the struct is a compile-time obligation; the gates in
//  tests/test_tail_spec.cpp then check each axis against a MEASURABLE quantity
//  rather than against a reading of the code.
// ═══════════════════════════════════════════════════════════════════════════

/// Where a rung's LOCAL term takes its free energy from.
enum class FreeEnergySource {
    kNone,                   ///< no local term at all
    kMeanFieldMoment,        ///< 1/2 M x^2, M = the bare potential's zeroth moment
    kModel,                  ///< the model's beta_f_tail
    kKernelCompressibility,  ///< the kernel integrated along a ray -- kCompressSmth_ModelAllRho_dSmthSet's, and it is LOCKED
    kModelRay,               ///< psi_l(s) = Int_0^1 d_l f_tail(t s) dt -- Curtin-Ashcroft
};

/// The kernel source is the EXISTING `KernelSource` above, with kNone added
/// there for the rungs that have no explicit quadratic form at all.  Reused
/// rather than duplicated: it already names exactly this distinction, and two
/// enums for one concept is the defect this renaming is meant to remove.

/// The density a source is evaluated at.
///
/// ⚠ The first three are NOT interchangeable with kWeighted.  For kMfPotW_NoKernel_NoQuad,
/// kMfDeltaW_NoKernel_NoQuad and kMfWtd_NoKernel_NoQuad the weight IS the rung -- 1/2 Int rho u rho
/// is 1/2 Sum_ij M_ij Int rho_i rhobar_j with rhobar = (u/M) * rho, so those
/// three are ONE free energy (the moment) evaluated at three different weighted
/// densities.  kWeighted means the weight is a run-time choice (TailWeight).
enum class EvalPoint {
    kNone,
    kPotentialWeighted,     ///< rhobar = (u/M) * rho, fixed by the rung
    kDeltaWeighted,         ///< rhobar = rho, fixed by the rung
    kWeighted,              ///< rhobar = w * rho, w chosen at run time
    kBulk,                  ///< rho_b
    kCellAverage,           ///< sigma = N/V
    kSelfConsistentCell,    ///< rhohat, the root of the DA double average
    kSmoothed,              ///< s = w * rho, used as the EXPANSION point
    kEveryDensity,          ///< exact at every uniform rho, not a single point
    kWeightedTwoChannel,    ///< two channels at two weighted densities: s = W(R) * rho with dW/dR, and s^m = W(d) * rho
};

/// What the quadratic form is built on.  The axis no current name carries, and
/// the only difference between kModelWtd_ModelWtd_dBulk_ResWtdQuad and kModelSmth_ModelSmth_dSmth.
enum class FluctuationBase {
    kNone,
    kDensity,           ///< rho itself
    kMinusBulk,         ///< rho - rho_b
    kMinusCellAverage,  ///< rho - sigma, or rho - rho_avg
    kMinusSmoothed,     ///< rho - s
    kSmoothedSet,       ///< u0 = rho - s AND a set u_p = H_p * rho - h_p s (kCompressSmth_ModelAllRho_dSmthSet)
};

/// What a residual add-on is measured against.  It is forced to follow the
/// rung's own non-local term: against anything else the uniform fluid stops
/// being a stationary point, and the contact theorem reports that instead of
/// the model.
enum class ResidualBase {
    kNone,                ///< not a residual rung
    kMeanFieldMoment,     ///< 1/2 rhobar rhobar M
    kBulkQuadUniformValue,  ///< what the bulk-kernel quadratic form gives at a uniform density
    kWtdQuadUniformValue,  ///< kMfBulk_ModelWtd_dBulk's, which carries the ladder blend
    kZero,                ///< the fluctuation vanishes at every uniform state, so there is nothing to subtract
};

struct TailSpec {
    FreeEnergySource f_from  = FreeEnergySource::kNone;
    EvalPoint        f_at    = EvalPoint::kNone;
    KernelSource     c2_from = KernelSource::kNone;
    EvalPoint        c2_at   = EvalPoint::kNone;
    FluctuationBase  quad_on = FluctuationBase::kNone;
    ResidualBase     res_vs  = ResidualBase::kNone;
};

/// The single source of truth for what each rung is.  See NAMING.md.
TailSpec spec(TailTreatment rung);

/// EVERY rung, in enumerator order.  What a gate that says "on every rung" iterates.
///
/// It exists because such gates kept being written as hand-copied arrays, and a hand-copied
/// array goes stale on the next merge with no conflict and no failure: on 2026-09-20 a gate
/// added on one branch "over every rung" and a rung added on another merged cleanly TWICE in
/// one day, each time leaving the new rung ungated.  Skip rungs a given test cannot build by
/// CLASS (`kernel_exact_at_every_density(t)`, ...), never by name.
/// Completeness is itself gated: test_tail_spec TS-5.
const std::vector<TailTreatment>& all_tail_treatments();

/// The rung's CANONICAL name, generated from its spec and from nothing else:
///
///     k<f source><f point>_<kernel source><kernel point>_<fluctuation base>[_Res<baseline>]
///
/// The enum identifiers are meant to BE these strings (NAMING.md, step 3), and a
/// gate asserts it -- so a name cannot drift from what the rung does, because the
/// name is computed from what the rung does.  The `_Res...` segment appears only
/// when a NON-ZERO baseline is subtracted: that is the only case in which
/// something is being corrected, and the segment says against what.
std::string canonical_name(const TailSpec& s);

// ── classifications, DERIVED from the table ─────────────────────────────────
//
// Free functions rather than Functional members: what family a rung belongs to
// is a property of the rung, and keeping them here lets a test check them
// without constructing a functional.  `Functional`'s private predicates of the
// same names delegate to these.
//
// Each states what the class MEANS.  They used to be lists of enum values, and
// a rung added to some of those lists but not others is the silent half-built
// rung this codebase has shipped twice.

/// True when a source's evaluation point is a FIELD rather than a scalar.
inline bool point_is_a_field(EvalPoint p) {
    return p == EvalPoint::kWeighted || p == EvalPoint::kSmoothed || p == EvalPoint::kWeightedTwoChannel;
}
/// A residual add-on is present (its baseline is whatever res_vs names).
inline bool has_residual(TailTreatment r) { return spec(r).res_vs != ResidualBase::kNone; }
/// The model's kernel, read at a FIELD -- i.e. blended cell by cell.
inline bool uses_field_kernel(TailTreatment r) {
    const TailSpec t = spec(r);
    return t.c2_from == KernelSource::kRdaKernel && point_is_a_field(t.c2_at);
}
/// The model's kernel, read at the reservoir.
inline bool uses_bulk_kernel(TailTreatment r) {
    const TailSpec t = spec(r);
    return t.c2_from == KernelSource::kRdaKernel && t.c2_at == EvalPoint::kBulk;
}
/// The zeroth- and first-order coefficients of a bulk-expanded functional come from the MODEL's
/// tail free energy at the reservoir, not from the mean-field moment.
inline bool bulk_reference_from_model(TailTreatment r) {
    const TailSpec t = spec(r);
    return t.f_from == FreeEnergySource::kModel && t.f_at == EvalPoint::kBulk;
}
/// One GLOBAL scalar stands in for the whole cell (strict or self-consistent).
inline bool uses_cell_scalar(TailTreatment r) {
    const EvalPoint p = spec(r).c2_at;
    return p == EvalPoint::kCellAverage || p == EvalPoint::kSelfConsistentCell;
}
/// ...and that scalar is the plain box average, with no root to solve.
inline bool uses_strict_cell_scalar(TailTreatment r) {
    return spec(r).c2_at == EvalPoint::kCellAverage;
}
/// A cell-scalar rung whose f is the MODEL's (EOS 0): it reads the model's table and bulk
/// limit, where the mean-field members read the moment.
inline bool cell_f_from_model(TailTreatment r) {
    return uses_cell_scalar(r) && spec(r).f_from == FreeEnergySource::kModel;
}
/// The quadratic form is built on rho - s.
inline bool quad_on_smoothed_fluctuation(TailTreatment r) {
    return spec(r).quad_on == FluctuationBase::kMinusSmoothed;
}
/// The residual's baseline is the weighted-kernel quadratic form's own uniform value --
/// whichever density that form is expanded about.
inline bool residual_vs_wtd_quad(TailTreatment r) {
    return spec(r).res_vs == ResidualBase::kWtdQuadUniformValue;
}
/// The weighted-kernel quadratic form is built on rho ITSELF, i.e. expanded about zero
/// rather than about the reservoir.
inline bool field_kernel_quad_on_density(TailTreatment r) {
    return uses_field_kernel(r) && spec(r).quad_on == FluctuationBase::kDensity;
}
inline bool kernel_exact_at_every_density(TailTreatment r) {
    return spec(r).c2_at == EvalPoint::kEveryDensity;
}
inline bool f_is_a_model_ray(TailTreatment r) {
    return spec(r).f_from == FreeEnergySource::kModelRay;
}


class TailConvolution : public TailBackend {
public:
    /// `r_cut` truncates the PAIR POTENTIAL.  It must not exceed the box, or a
    /// particle would interact with more than one image of its neighbour.
    /// `rho_ref` pins the density the RDA kernel is evaluated at; empty means
    /// the model's own bulk.  This is what lets kMfBulk_ModelWtd_dBulk tabulate.
    TailConvolution(const Grid1DPlanar& grid, const BulkModel& model, double r_cut,
                    KernelSource source = KernelSource::kPotential,
                    std::vector<double> rho_ref = {});

    /// A stencil computed elsewhere -- a closed form, say -- in THIS class's convention:
    /// K[(i ns + j)(2 half + 1) + d + half] = Int over cell d of ubar_ij(s) ds, even in d,
    /// and `moment` its sum per pair.  There is no model behind it, so `ubar` throws.
    TailConvolution(const Grid1DPlanar& grid, int n_species, double r_cut, int half,
                    std::vector<double> K, std::vector<double> moment);

    double r_cut() const override { return r_cut_; }
    int half_width() const { return half_; }

    /// K_ij(d) = Int_{cell at offset d} ubar_ij(s) ds.  Zero outside the stencil.
    double kernel(int i, int j, int d) const;

    /// Sum_d K_ij(d) -- the truncated second moment, and what the bulk limit of
    /// this term uses.  Exactly 4 pi Int_0^{r_cut} r^2 beta_u dr.
    double moment(int i, int j) const override {
        return moment_[static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_)
                     + static_cast<std::size_t>(j)];
    }

    /// The planar projection itself, ubar_ij(s).  Exposed for testing against a
    /// direct 3D quadrature.
    double ubar(int i, int j, double s) const;

    /// psi_i(z) = Sum_j Int rho_j(z') ubar_ij(z-z') dz'  -- the mean field.
    /// This is both the functional derivative of F_mf and, halved and
    /// contracted with rho, its value.
    void convolve(const Field& rho, const Boundary& outside, Field& psi) const override;

private:
    const Grid1DPlanar* grid_;
    const BulkModel* model_;
    double r_cut_;
    KernelSource source_ = KernelSource::kPotential;
    std::vector<double> rho_ref_;
    int    ns_, half_;
    std::vector<double> K_;        // ns*ns*(2*half+1)
    std::vector<double> moment_;   // ns*ns
    /// Per pair (i, j): the first and last offset d with K != 0 (lo > hi when the pair is empty).
    /// FMSA's in-core finite-rank tables reach R_ij, not r_cut, and are zero-padded to one width.
    std::vector<int> nz_lo_, nz_hi_;

    std::size_t slot(int i, int j, int d) const;
    void compute_extent_();
};

/// Tarazona's w0, w1, w2 (radial_poly.hpp) as three 1D planar TailConvolution stencils, diagonal in
/// species (species i uses diameters[i]), closed form -- what TailWeight::kTarazona convolves.  The
/// 1D Functional constructor builds these itself; an injected 1D Functional passes them in
/// Backends::tarazona_weights.
std::vector<std::unique_ptr<TailBackend>> tarazona_weight_stencils_1d(
    const Grid1DPlanar& grid, const std::vector<double>& diameters);

}  // namespace cdft
