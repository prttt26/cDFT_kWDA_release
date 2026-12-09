#pragma once
//  cdft::FmsaBulkModel -- cpp/FMSA_model's doubly-propagated Yukawa fluid,
//  presented through the engine's BulkModel seam.
//
//  THIS IS THE ONLY FILE IN THE ENGINE THAT NAMES FMSA.  Everything under
//  include/, src/ and tests/ builds and passes with no FMSA model present
//  anywhere on the machine; this header is compiled into a separate optional
//  target.  That is what makes a failing gate mean "the engine is wrong"
//  rather than "one of two coupled codebases is wrong".
//
//  ── what actually crosses the seam ───────────────────────────────────────
//  Strikingly little, and deliberately so:
//
//      hs_diameter(i)          <- diag_r[i], the BH diameter the model uses
//      beta_u_tail(i,j,r)      <- the n-Yukawa sum, from k_bare_matrices,
//                                 z_matrices and radii
//      beta_u_tail_integral    <- closed form, not quadrature
//
//  Not crossed: beta*mu and beta*P.  The engine derives the reservoir from its
//  OWN functional's bulk limit, which is what makes a uniform fluid an exact
//  stationary point.  FMSA's chemical potential comes from a different
//  functional (its own energy-route free energy), and importing it would break
//  that stationarity -- the prototype did exactly this, MBWR mu against an
//  FMT+RPA functional, and its driver records the runs evaporating.
//  `fmsa_bulk_pressure()` below exposes FMSA's own number for COMPARISON, and
//  is never consulted by the functional.
//
//  ── the tail, and the one convention this adapter must choose ────────────
//  FMSA's tail outside contact is
//
//      beta u_ij(r) = -beta Sum_t k_bare[t](i,j) exp(-z[t](i,j) (r - R_ij)) / r
//
//  read straight off the model's own energy route: betaf1_outer sums
//  -2 pi beta rho_i rho_j k_bare * G0red(z), and G0red(z) is
//  Int_R^inf r g0(r) exp(-z(r-R)) dr, which is that potential and no other.
//
//  Inside contact the Yukawa form diverges like 1/r and FMSA does not use it
//  there at all -- the model's c^(1) has a separate polynomial branch, and its
//  free energy treats r < R_ij by an entirely different (LJ contact) route.
//  A mean-field DFT tail must still be defined on 0 <= r < R_ij, so the
//  adapter has to pick, and it picks ZERO.  That matches the Barker-Henderson
//  convention the model itself uses (u_1 = 0 inside the core), and it is the
//  same convention as LjOutMsaTail with Split::kBH, so the two are comparable
//  term by term.  `TailInside::kConstant` continues u(R_ij) inward instead,
//  the WCA-style choice; it changes the second moment and therefore the
//  pressure, so it is a switch and not a detail.
//
//  ── what will NOT reproduce FMSA's own numbers, and why ──────────────────
//  The engine's functional is FMT + mean field; FMSA's free energy is FMT plus
//  a first- and second-order perturbation.  They share the hard-sphere term and
//  the pair potential, and differ in exactly two places:
//
//    * outside contact FMSA carries the pair correlation through g0 and g1,
//      where the mean-field term is the same integral with g -> 1;
//    * inside contact FMSA adds an incore term (the LJ potential integrated
//      over [sigma_ij, R_ij] against contact values of g), which the engine has
//      no counterpart for -- with kZero its tail is simply zero there.
//
//  Measured on the test state (rho* = 0.3, T* = 2.5, two components): the
//  engine's betaP is 19% above FMSA's.  That is the comparison, not an error to
//  be tuned away, and it is why the reservoir is NOT imported across this seam.

#include <stdexcept>
#include "cdft/bulk_model.hpp"
#include "tensor_spline.hpp"
#include "ad_hermite.hpp"   // cpp/AUTODIFF

#include "FMSA_YK_dp.hpp"

#include "cdft/mixture_weight_file.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace cdft {

/// How the Yukawa tail is continued inside the contact distance R_ij, where
/// the Yukawa form itself is not defined (it diverges as 1/r).
enum class TailInside {
    kZero,      ///< u = 0 for r < R_ij -- the Barker-Henderson convention FMSA uses
    kConstant,  ///< u = u(R_ij) for r < R_ij -- the WCA-style flat continuation
};

/// Which thermodynamic route supplies `beta_f_tail`.
///
/// These are two DIFFERENT free energies for the SAME model, and the gap
/// between them is not small -- this project has measured FMSA's own f'' against
/// its own -chat(0) at +12% to +69%.  That gap is intrinsic to a first-order
/// closure, not a defect in either evaluation, so which one the functional uses
/// is a modelling choice that belongs in the input file rather than in the
/// adapter's private opinion.
///
///   kEnergy          FMSA's own tail free energy, f_incore + f_outcore, from
///                    the energy route.  Needs the FMSA machinery itself: the
///                    Laplace propagators G0red / G1L_shift and the contact
///                    values g0(R) / g1(R).
///
///   kCompressibility Integrated from the model's OWN kernel, using the
///                    definition of the compressibility route,
///
///                        M_ij(rho) = -chat_tail,ij(0; rho)
///
///                    with M given by `rda_kernel`'s physical k = 0 moment.  Along the ray rho(lambda) = lambda rho this
///                    integrates to a single quadrature,
///
///                        beta f_tail = Int_0^1 (1-lambda) Sum_ij rho_i rho_j
///                                                 M_ij(lambda rho) dlambda
///
///                    Two things make this cheap.  The kernel's OUTER branch is
///                    density-independent (outside contact it is the potential,
///                    whose Yukawa amplitudes and rates are fit parameters), so
///                    only the inner branch is re-evaluated. In vacuum the
///                    tail DCF is zero inside the hard core, so M_ij(0) is the
///                    outer potential moment. An artificial constant potential
///                    continuation affects the mean-field split but cancels in
///                    the full ray integral. Each crossed tensor-spline knot
///                    splits the density ray into polynomial integration panels.
///
/// For ONE component the route reproduces its own defining identity exactly:
/// substituting u = lambda rho gives f(rho) = Int_0^rho (rho - u) M(u) du, hence
/// f''(rho) = M(rho) with no assumption.  For a MIXTURE that is no longer
/// automatic -- it needs dM_ij/drho_k symmetric in j and k, which an approximate
/// closure does not have to satisfy -- so the same comparison becomes a
/// MEASUREMENT of the inconsistency rather than an identity.  Gated both ways.
/// What the ENERGY route's free energy carries on the shell R < r < sigma.
///
///   kLjShell     betaf_outcore() + betaf_incore_lj() -- the shipped default.
///                On that shell the two-Yukawa mapping is undefined, so
///                `betaf1_inner`/`betaf2_lj` put the FULL LJ back, weighted by g
///                at CONTACT.  It is a patch, and a defensible one.
///   kPureYukawa  betaf_outcore() alone: the free energy is then the 2YK
///                potential and nothing else.
///
/// ⚠ "undefined on that shell" is wrong, and it cost a withdrawn claim and a
/// suspended one on 2026-09-20 before the notes were read (pp. 33, 36).  betaf1_outer goes through G0red_laplace_ij = g0L*exp(s*radii)
/// (FMSA_YK_dp.cpp:976), a Laplace transform anchored at the HARD CORE, so the 2YK
/// tail is integrated from R outward and ALREADY covers R < r < sigma.  The shell
/// term is therefore ADDITIVE on top of it, not a replacement: kLjShell is "2YK
/// everywhere plus a first-order LJ shell correction", NOT "LJ in the core".
/// The sign is consistent with a correction toward LJ -- at T* = 1.5 the 2YK form is
/// MORE repulsive than LJ at contact (u/eps +1.202 against +1.164) and betaf1_inner
/// is negative there (lj_bracket(sigma/R) = lj_bracket(1.0368) = +0.00506) -- but
/// ⭐ RESOLVED 2026-09-20.  The inner term is a CANCELLATION, not a correction:
/// (166) defines a1 from SIGMA, (168) re-runs the outer integral from R on the
/// argument "g0 = 0 below R" -- true only for R >= sigma -- so with R = d_BH it
/// over-extends into (R, sigma), and this term subtracts that back off.  Hence its
/// magnitude is the whole shell's, not a fit error's.  Measured: the two-Yukawa
/// form reproduces the LJ shell integral to 0.04-0.17 % over T* = 0.9..3.0
/// (I_2YK/I_LJ = 0.9996/0.9994/0.9993/0.9983, research/cDFT_WDA_weight/data/
/// shell_integrals_2yk_vs_lj.txt), so kLjShell computes (166) plus that residual
/// while kPureYukawa leaves the over-extension in.  ⇒ lj is the convention matched
/// to an LJ truth and 2yk to a 2YK-from-R truth, as the setting-follows-the-truth
/// rule says; the choice is worth 0.04-0.17 % in the potential, not the 1409x the
/// bare term suggests.
///
/// ⚠ The shell is R < r < sigma because d_BH < sigma for every T* > 0 (Cotterman:
/// d/sigma = 0.9967 / 0.9738 / 0.9645 / 0.8996 at T* = 0.1 / 1 / 1.5 / 10).  Eight
/// comment sites here had the inequality the other way round until 2026-09-20.
/// A caller that PINS the cores with d_pure_ may of course put R above sigma.
///
/// ── why this is a switch and not a preference ──────────────────────────────
/// The patch makes the energy route's free energy a HYBRID -- the 2YK tail PLUS
/// an ADDED LJ term on the shell -- and three things here are pure 2YK and are compared
/// against it as though they matched:
///
///   * the mean-field channel, `beta_u_tail`, which is zero inside R;
///   * the compressibility route, which integrates chat_tail(0) and never sees
///     the shell, so route 0 against route 1 currently differs by the patch AS
///     WELL AS by the route;
///   * `MsaExactBulkModel`, whose tail is zero inside sigma_ij with no shell
///     term.  The gate that the two models share a potential compares
///     `beta_u_tail_integral`, which the patch does not enter -- so it passes at
///     1.8e-16 while the FREE ENERGIES still differ by the shell.
///
/// So this is not a variant to prefer; it is the knob that removes a confound
/// from three comparisons at once.  The default stays kLjShell so that no
/// existing number moves.
enum class TailCore { kLjShell, kPureYukawa };

enum class TailRoute {
    kEnergy,           ///< FMSA's own f_incore + f_outcore
    kCompressibility,  ///< integrated from -chat(0) along the density ray
};

class FmsaBulkModel : public BulkModel {
public:
    /// Holds the model BY VALUE, exactly as FMSAFreeEnergy does and for the
    /// same reason: callers build neighbouring states with `make_at_rho` and a
    /// reference member would dangle on the first one.
    explicit FmsaBulkModel(FMSA_YK_dp model, TailInside inside = TailInside::kZero,
                           TailRoute route = TailRoute::kEnergy);

    TailRoute route() const { return route_; }

    /// The RDA kernel's k = 0 moment at an ARBITRARY density, i.e.
    /// -chat_tail,ij(0; rho).  `rda_kernel_integral` is this at the model's own
    /// reference density, and the two share the outer term verbatim so they
    /// cannot disagree about it.
    ///
    /// Public because it is what the compressibility route is DEFINED by: a
    /// gate that could only compare the route against itself would not be
    /// checking anything. For one species the direct ray primitive has this
    /// second derivative; a mixture may violate the integrability condition.
    /// The final energy spline introduces an additional interpolation error.
    double rda_kernel_moment_at(int i, int j, const double* rho) const;

    void set_tail_core(TailCore c) { core_ = c; table_done_ = false; }

    /// Nodes per species in the tail free-energy table.  Default 17 -- see
    /// kTableNodesDefault for the accuracy table and for why this is settable.
    /// Cost is nodes^N exact evaluations (17^2 = 289 ~ 0.23 s at N = 2).
    /// Size the tail table's box by an EXPLICIT packing fraction.  0 (default)
    /// now means "corner eta = kTableEtaMax", which is the same rule without a
    /// target of the caller's choosing -- not the historical rho_b clamps.
    /// See the measurement in the .cpp for why 170 K needed this.
    void set_table_box_eta(double eta) {
        if (!(eta > 0.0))
            throw std::invalid_argument(
                "FmsaBulkModel: the table box eta must be positive");
        table_box_eta_ = eta;
        table_done_ = false;
    }

    /// Restore the pre-2026-09-15 default: the corner eta clamped to
    /// [kTableScaleMin, kTableScaleMax] x rho_b.  It exists so that an ARCHIVED
    /// command reproduces its archived number; nothing in the library sets it,
    /// and the clamp is exactly what truncated the box at 313 K and 170 K.
    void set_legacy_rho_b_box(bool on) {
        legacy_rho_b_box_ = on;
        table_done_ = false;
    }

    void set_table_nodes(int n) {
        if (n < 4)
            throw std::invalid_argument(
                "FmsaBulkModel: a cubic spline needs at least 4 nodes per species");
        table_nodes_ = n;
        table_done_ = false;
    }

    /// Whether the tail table's spline is clamped on every face rho_i = 0 to the
    /// model's own slope d(Delta f)/d rho_i there (the default since 2026-09-30).
    ///
    /// ⚠ WHY.  Delta f is O(rho^2), so its gradient at the origin is zero and
    /// beta mu_ex must vanish with the density.  A not-a-knot spline pins no
    /// slope at a face, and its end-point slope error is a CONSTANT in the first
    /// cell: measured beta mu_ex(rho -> 0) = -8.3e-3 at T* = 0.9 with 17 nodes,
    /// -2.7e-3 at T* = 1.5, shrinking ~8x per doubling of the nodes (O(h^3)).
    /// It cancels in P (a linear term in f drops out of rho mu - f) and in every
    /// coexistence, and it shifts everything that pins an absolute mu from the
    /// model -- a GCMC truth run at the model's mu, a dilute second-order
    /// coefficient read off the table.  With the clamp the origin's gradient is
    /// zero to rounding for any number of species, and on each face the slope
    /// is the model's to ~1e-10 (a one-sided difference with Richardson
    /// extrapolation, see build_tail_table).  `set_face_clamp(false)` restores
    /// the not-a-knot face so an ARCHIVED command reproduces its archived
    /// number; nothing in the library turns it off.
    void set_face_clamp(bool on) {
        face_clamp_ = on;
        table_done_ = false;
    }
    bool face_clamp() const { return face_clamp_; }

    /// The tail table as a C^3 tensor-product HERMITE interpolant, degree 7 per axis (ad::HermiteTable,
    /// cpp/AUTODIFF/ad_hermite.hpp), its node data the exact value and every mixed partial of order <= 3 per axis
    /// from the automatic-differentiation energy route (FMSA_model/FMSA_YK_energy_ad.hpp), instead of the C^2
    /// cubic spline.  User, 2026-11-21: a cubic spline's third partials jump at every knot, so a functional that
    /// reads them (kModelSmth_ModelAllRho_dSmthSet's route channel) has a kink there and Newton stalls at a
    /// residual floor; Hermite removes the kink.  Box, retune and out-of-box semantics are the cubic table's
    /// (the cubic spline is still built on the same nodes from the same values, for the box queries).  Off by
    /// default: every archived number is unchanged.  The ENERGY route only -- refused on the compressibility
    /// route, whose table integrates kernel moments the automatic differentiation does not cover.
    void set_tail_hermite(bool on) {
        if (on && route_ == TailRoute::kCompressibility)
            throw std::invalid_argument("FmsaBulkModel: the Hermite tail table is the ENERGY route's (automatic "
                                        "differentiation of FMSA's free energy); the compressibility route is refused");
        hermite_ = on;
        table_done_ = false;
    }
    bool tail_hermite() const { return hermite_; }
    /// f_tail by the CLOSED FORM at every evaluation, no interpolation, by forward automatic differentiation of the
    /// energy route: value, gradient and Hessian of Delta f = f_model - 1/2 rho^T M rho through fmsa::EnergyRouteFast
    /// on a second-order jet, in double (FMSA_model/FMSA_YK_energy_fast.hpp, the restructured form of
    /// FMSA_YK_energy_ad.hpp, the call that supplies the Hermite table's node data); third and fourth partials
    /// through that reference template.  User, 2026-11-27 (feWDA line): a closed-form check on the table.  The table is still built, for the box queries and the retune bookkeeping only; no
    /// evaluation reads it, so its node count and kind (cubic or Hermite) do not change any number.  The ENERGY
    /// route only, as the Hermite table.  Off by default: every archived number is unchanged.
    void set_tail_direct(bool on) {
        if (on && route_ == TailRoute::kCompressibility)
            throw std::invalid_argument("FmsaBulkModel: closed-form f_tail evaluation is the ENERGY route's (automatic "
                                        "differentiation of FMSA's free energy); the compressibility route is refused");
        direct_ = on;
        table_done_ = false;
    }
    bool tail_direct() const { return direct_; }
    /// What the table is built with NOW -- for the run header's TableSpec line, which
    /// must print realised values rather than "default".  A later path-driven retune
    /// can move the box eta; it reports that itself.
    int table_nodes() const { return table_nodes_; }
    double table_box_eta() const { return table_box_eta_ > 0.0 ? table_box_eta_ : kTableEtaMax; }
    bool legacy_rho_b_box() const { return legacy_rho_b_box_; }
    TailCore tail_core() const { return core_; }

    int    n_species() const override { return f_.n_species; }

    /// FMSA's DCF and its free energy are both built on `hs_fmt`, so an engine
    /// functional driven by this model must use the same flavour.  Declaring it
    /// makes `Functional` refuse the mismatch rather than quietly running two
    /// different hard-sphere theories against each other.
    std::optional<FmtFlavour> hs_reference() const override {
        switch (f_.hs_fmt) {
            case FmtVersion::kRosenfeld: return FmtFlavour::kRosenfeld;
            case FmtVersion::kWB1:       return FmtFlavour::kWB1;
            case FmtVersion::kWB2:       return FmtFlavour::kWB2;
        }
        return std::nullopt;
    }

    double beta() const override { return f_.beta; }
    double hs_diameter(int i) const override {
        return f_.diag_r[static_cast<std::size_t>(i)];
    }
    double bulk_density(int i) const override {
        return f_.rho[static_cast<std::size_t>(i)];
    }

    double beta_u_tail(int i, int j, double r) const override;
    double beta_u_tail_integral(int i, int j) const override;

    /// The RDA kernel, -c^(2)_attr(r; rho_b), from the model's own first-order
    /// DCF.  Outside contact this is IDENTICAL to beta_u_tail -- MSA's
    /// c = -beta u holds there term for term, and `get_c_total`'s outer branch
    /// is exactly minus this adapter's tail.  So the entire difference from the
    /// mean-field default is the INNER branch, `get_c1_inner`, which is the
    /// r-dependent polynomial the potential has no counterpart for.
    ///
    /// That is what makes RDA non-trivial here: c^(2) now depends on rho_b
    /// (through Q0-hat and the propagators), so the reference density finally
    /// has something to attach to.
    double rda_kernel(int i, int j, double r) const override;
    double rda_kernel_integral(int i, int j) const override;

    /// The kernel at an ARBITRARY reference density -- what makes kMfBulk_ModelWtd_dBulk
    /// non-trivial, since FMSA's c^(1) really does depend on rho (through
    /// Qhat0 and the propagators).
    ///
    /// EXACT, not tabulated, and affordable for a reason worth stating:
    /// TailConvolution precomputes its whole stencil in its CONSTRUCTOR and
    /// then only reads it back, so this is called once per table (five of
    /// them), not once per cell per iteration.  A one-entry memo therefore hits
    /// on every call after the first of each table, and the cost is five
    /// `make_at_rho` rebuilds at Functional construction.
    double rda_kernel_at(int i, int j, double r, const double* rho) const override;

    /// FMSA's own TAIL excess free energy at an arbitrary composition --
    /// `betaf_outcore() + betaf_incore_lj()`, i.e. everything except the
    /// hard-sphere term.  This is what unlocks kModelWtd_Pot_dRho_ResMf and kModelWtd_ModelBulk_dBulk_ResBulkQuad.
    ///
    /// ── exact evaluation, cached in an interpolant that owns its own
    ///    derivatives ────────────────────────────────────────────────────
    /// Unlike rda_kernel_at, this is called once per cell per iteration, and
    /// one exact FMSA evaluation is ~0.8 ms, so it has to be tabulated.  What
    /// is tabulated is Delta f = f_FMSA - f_meanfield, on a uniform box in the
    /// partial densities, interpolated by a C2 tensor-product cubic spline
    /// (`tensor_spline.hpp`) that states its own gradient and Hessian.
    ///
    /// ── why not the polynomial surrogate this replaces ─────────────────
    /// The first version least-squares-fitted a polynomial to
    /// Delta f / (Sum rho)^2, and its accuracy stalled at ~1.1e-02 no matter
    /// how many degrees were added (measured: degree 5 -> 1.111e-02,
    /// 7 -> 6.140e-03, 9 -> 4.934e-03, plateauing).  The reason is structural,
    /// not a matter of resolution: that normalised target has NO value at the
    /// origin.  Its limit depends on the direction of approach -- measured
    /// -0.6015 along x1 = 0.05 against -0.3324 along x1 = 0.95, a factor 1.8 --
    /// because Delta f's leading rho^2 coefficient is pair-dependent.  A
    /// polynomial in rho has one value there and cannot represent that, so the
    /// error was built into the ansatz.
    ///
    /// Interpolating Delta f ITSELF has no such defect: Delta f is analytic at
    /// the origin, vanishes there quadratically, and a cubic spline reproduces
    /// cubics exactly -- so the dilute corner, where the old fit was worst, is
    /// now where the interpolant is essentially exact.
    ///
    /// ── why multi-dimensional and not along the composition ray ────────
    /// Measured: at fixed total density rho = 0.30, Delta f varies from
    /// -0.0829 to -0.0476 as x1 goes 0.2 -> 0.8, i.e. 74%.  Species segregate
    /// at a wall, so a ray table would be badly wrong exactly where the
    /// correction is supposed to matter.  The table is therefore N-dimensional
    /// in the species: kTableNodes^N exact evaluations, which is 0.1 s at N = 2
    /// and 2 s at N = 3, and would need rethinking above that.
    std::optional<double> beta_f_tail(const double* rho) const override;

    /// The interpolant differentiated in closed form -- the same 4^N
    /// coefficient sweep as the value with one basis factor replaced -- plus
    /// the mean-field part, which is exactly quadratic and so exactly
    /// differentiated.
    ///
    /// This is what removes kModelWtd_Pot_dRho_ResMf's Hessian floor.  By finite
    /// differences the second derivative of a scalar bottoms out at
    /// macheps/h^2 -- measured 1e-04, against 1e-08 for every other rung --
    /// which is enough for a Newton direction and not enough to call verified.
    /// ── the separable form; FMSA has one, exactly ────────────────────────
    ///
    /// The triple convolution W = Q- * B * (Q-)^T never leaves px_algebra's piecewise
    /// poly-exponential class, so c1 IS a finite sum of (power x exponential) on
    /// finitely many pieces -- with the pieces, the rates and the degrees all
    /// independent of density (gated by formal_fmsa_separable_*_diff).
    ///
    /// Answering here rather than declining is what lets a rung skip the WDA ladder.
    /// See `cdft::SeparableKernel3D` for the consumer and for the three conventions --
    /// sign, cell form factor, cutoff -- that have to line up.
    bool separable_zero_density() const override { return true; }
    bool separable_basis(const double* rho_lo, const double* rho_hi, int i, int j,
                         std::vector<SeparableBasisFn>& out) const override;
    bool separable_coefficients(const double* rho_lo, const double* rho_hi,
                                int i, int j, const double* rho,
                                double* out) const override;

    bool beta_f_tail_grad(const double* rho, double* grad) const override;
    bool beta_f_tail_hess(const double* rho, double* hess) const override;
    bool beta_f_tail_third_piece(const double* rho, double* third) const override;
    /// The Hermite tail table itself (built on first use), or null on the cubic spline: for gates that re-evaluate
    /// the stored polynomial independently.
    const ad::HermiteTable* tail_hermite_table() const {
        if (!hermite_) return nullptr;
        build_tail_table();
        return &hermite_table_;
    }
    /// The Hermite table's selected cell, differentiated four times (false on the cubic-spline table).
    bool beta_f_tail_fourth_piece(const double* rho, double* fourth) const override;
    bool beta_f_tail_third_join(const double* rho) const override;

    /// The interpolation box; past it the spline extrapolates cubically.
    bool tail_table_box(double* lo, double* hi) const override;

    /// The knots of `tail_table_` that the ray rho = tau * s crosses for 0 < tau < 1, and the ray's
    /// degree between them: 3 per species, the table being a tensor CUBIC.  Read from the live
    /// table, so a retuned box or a changed `set_table_nodes` is followed without being told.
    /// Smooth not-a-knot nodes are conservatively reported too. A clamped low face retains
    /// a genuine first internal knot; the high not-a-knot node is C3. Extra reported nodes
    /// cost only short quadrature pieces. Past the box the end cell's cubic continues.
    int tail_ray_breaks(const double* s, std::vector<double>& taus) const override;

    /// Rebuild the table on a box reaching at least `hi`, per species.
    ///
    /// ── this was MISSING, and that was the "box bug" ─────────────────────
    /// The seam has declared `retune_tail_table` since the box was first found
    /// to be exceeded, and only the exact MSA implemented it.  This model
    /// inherited the base's `return false`, so every caller that asked --
    /// slit's retune loop, and now mof's self-consistent cell RDA -- was told "cannot" and went on
    /// EXTRAPOLATING: measured on IRMOF-1 at 313 K, the self-consistent cell RDA's state sat 1.3 to
    /// 2.4 x past the default 6 rho_b edge in four of five states.
    ///
    /// The cap is on the box CORNER, at kTableEtaRetuneMax, and it is a cap on
    /// accuracy rather than on where the model is defined: the spline's
    /// coefficients come from a global solve per axis, so a corner past eta
    /// ~0.65 spoils the whole table (see kTableEtaMax).  A request that would
    /// put the corner past it is scaled down uniformly and says so through the
    /// granted box, which the caller reads back.
    ///
    /// ⚠ Since 2026-10-27, when that rule leaves the request UNCOVERED (and only then, so
    /// every box it granted before is granted unchanged), the box becomes asymmetric: each
    /// axis takes the request (it may shrink, never below 1.25 x the bulk density, and a shrunk
    /// axis gets the corner's slack back up to its old top), capped per axis at
    /// kTableEtaAxisMax, the corner at kTableEtaCornerMax, with kTableNodesDense
    /// nodes once an axis passes kTableEtaDenseAxis.  The case: one component dense (CO2 at
    /// eta 0.69 in IRMOF-1), the other trace -- the corner rule could not reach it.
    ///
    /// Returns false when the built box already covers the request, and when the caps hand
    /// back a box no larger than the built one (a re-solve on the same table changes nothing).
    bool retune_tail_table(const double* hi) override;

    /// Force the table to be built now (otherwise it is built on first use).
    void build_tail_table() const;

    /// Worst |interpolated - exact| over the CELL CENTRES, i.e. the points
    /// furthest from any node, divided by the largest |Delta f| on the table.
    /// Costs (kTableNodes-1)^N exact evaluations, so it is measured on demand
    /// and not during the build.
    ///
    /// Scale-relative and not pointwise-relative on purpose: Delta f passes
    /// through zero at the origin, and a pointwise ratio there reports a large
    /// number for an error that contributes nothing to the free energy.
    double measure_table_error() const;

    /// A finite-sample diagnostic of THIS table on the box it has now: the lowest labelled total
    /// packing fraction among the tested half-node samples whose finite-difference slope discrepancy
    /// exceeds kTableMuTol kT per molecule, or is non-finite.  The tested samples: the half-node grid
    /// (cell centres and edge midpoints) without the rho_i = 0 faces, where a central difference
    /// steps below zero and FMSA is undefined, and without the original grid nodes; on the top faces
    /// the stencil is shifted inward so no query leaves the box.  At each, each axis's difference of
    /// the table is compared with the reference's by the same central difference.  When no tested
    /// sample fails, the box corner's eta is returned by convention -- that certifies neither the
    /// unsampled states nor a continuous accuracy range, and nothing says the discrepancy is
    /// monotone in eta.  Computed on first call per built table and cached (~1e4 model
    /// evaluations, ~14 s at 33 nodes; ~5 s at 17); NaN for three or more species, where the
    /// (2m-1)^N grid was not worth it.  The reference is what the table tabulates, tail_excess_at:
    /// FMSA's closed form on the energy route (the default), the M-table quadrature on the
    /// compressibility route.
    ///
    /// It is a post-solve diagnostic: only the final report asks for it, and its result is not fed
    /// back into the solver (by the call structure).  That its queries leave the table's excursion
    /// diagnostic and f untouched is a separate property, tested in the tested cases by A-RT3
    /// (negative control: the central stencil at the top face fails it).
    ///
    /// Why it is computed rather than a constant: inside the box is not accurate.  The 33-node
    /// box that step 3 grants up to eta 0.80 per axis: on the prototype's tested samples, the slope
    /// discrepancies remain within 2e-2 kT up to eta 0.70 and reach 0.2 kT at 0.70-0.75, 30 kT at
    /// 0.80-0.85, 2e3 kT near the 0.95 corner, while 17-node boxes
    /// miss from 0.55-0.64 depending on their shape -- and all of that is for one mixture at one
    /// temperature (IRMOF-1 CH4/CO2, 313 K).  The prototype, research/cDFT_WDA_weight/python/
    /// ftail_box_eta_bands.py, finds this half-node check within one 0.05 band of a dense random
    /// sample on seven boxes (data/ftail_box/eta_bands/eta_bands.txt).
    double tail_table_eta_checked() const override;

    /// `beta_f_tail` with the table BYPASSED -- the quantity the table
    /// interpolates, evaluated at this state.  Public so a gate can hold the
    /// spline against its own source OUTSIDE the box, where `measure_table_error`
    /// (which probes interior points) says nothing.
    double tail_free_energy_direct(const double* rho) const;

    /// How far outside the table any query has gone, in units of the axis
    /// span; 0 while every query has stayed inside.  Worth reading after a wall
    /// calculation: outside the box the interpolant continues the end cell's
    /// cubic, which is smooth but no longer fitted to anything.
    double tail_table_excursion() const {
        if (direct_) return 0.0;   // no evaluation reads the table: nothing is extrapolated
        return hermite_ ? hermite_table_.excursion() : tail_table_.excursion();
    }

    /// The upper corner of the table box for species i, in density units.
    double tail_table_hi(int i) const { build_tail_table(); return tail_table_.hi(i); }

    /// R_ij is a jump in the tail (kZero) or a kink (kConstant); either way the
    /// cell quadratures must not straddle it.  Inside the core an UNEQUAL-diameter
    /// pair has more: c1_inner = [W(r) - W(-r)] / (2 pi sqrt(rho_i rho_j) r) with W
    /// piecewise on edges built from R_im and lambda_im (the Baxter convolutions),
    /// so every |edge| in (0, R_ij) is a kink.  Missing them cost the kRdaKernel
    /// reference 4e-7 on a d-ratio 1.3 binary; they depend on geometry only, so the
    /// ones read off this state hold at every density.
    std::vector<double> tail_breakpoints(int i, int j) const override;

    // ── FMSA's own bulk thermodynamics, for COMPARISON only ──────────────
    //
    // Never used by the functional -- see the header note.  Provided so an
    // application can print, next to each other, the pressure the engine's
    // functional implies and the pressure FMSA's energy route gives for the
    // same state.  They are different theories and will differ; the size of
    // the gap is the result, not a bug.
    double fmsa_bulk_pressure() const;
    double fmsa_bulk_free_energy() const;

    const FMSA_YK_dp& model() const { return f_; }
    TailInside inside() const { return inside_; }

private:
    /// The outer/inner split, applied to whichever model instance is asked.
    /// Shared by rda_kernel and rda_kernel_at so the two cannot disagree about
    /// where contact is or which branch applies.
    double kernel_of(const FMSA_YK_dp& m, int i, int j, double r) const;

    FMSA_YK_dp f_;
    TailInside inside_;

    /// One-entry memo for rda_kernel_at.  Mutable because the accessor is const
    /// and the memo is not part of the model's value.
    mutable std::vector<double> memo_rho_;
    mutable std::unique_ptr<FMSA_YK_dp> memo_;

    /// Delta f at the table nodes, for one axis index `t` per species.
    /// Dispatches on `route_`; both forms return f_model - f_meanfield so the
    /// table, the mean-field add-back and every gate stay route-agnostic.
    double tail_excess_at(const double* rho) const;
    /// Fill `mf_moment_` if it is empty.  Callers that bypass the table need it
    /// too, which is why it is not inside build_tail_table.
    void ensure_moments() const;

    /// Delta f by the compressibility route: the ray quadrature described on
    /// TailRoute, evaluated on `m_tables_` rather than on the model, which is
    /// what keeps the table build affordable (one `make_at_rho` per NODE, not
    /// per node per quadrature point).
    double tail_excess_compr_at(const double* rho) const;

    TailRoute route_;
    /// M_ij(rho) - M^MF_ij on the same box as `tail_table_`, upper triangle
    /// packed by (i <= j).  Built only for kCompressibility.
    mutable std::vector<TensorCubicSpline> m_tables_;

    /// The table: `kTableNodes` nodes per species, over a box whose far CORNER
    /// sits at packing fraction `kTableEtaMax`.
    ///
    /// ── why the extent is set by eta and not by a multiple of rho_b ──────
    /// Measured, along the box diagonal: Delta f is -0.25 at eta = 0.43, -0.95
    /// at 0.65, -6.0e+00 at 0.76, -1.7e+04 at 0.98, and at eta > 1 the model
    /// returns a finite number of the wrong sign.  A box that reaches into that
    /// does not merely lose accuracy near its corner -- a spline's coefficients
    /// come from a GLOBAL solve per axis, so a corner value of 1e+04 propagates
    /// back across the whole table, damped only by (2-sqrt 3) ~ 0.27 per node.
    /// Measured on a box reaching eta = 1.08: the relative error at eta < 0.35,
    /// nowhere near the corner, was 1.5e+00.  On boxes stopping at eta <= 0.65
    /// it is 1e-05 or better and converges as h^4.
    ///
    /// So the cap is a statement about where the MODEL is defined, and the
    /// interpolant only has to be told to stay inside it.
    ///
    /// Extent and resolution measured together (relative error at eta < 0.35 /
    /// at eta < 0.45), which is how kTableNodes was chosen:
    ///
    ///     corner eta    m = 9        m = 13       m = 17       m = 21
    ///       0.43     4.6e-05/1.1e-04  8.6e-06/2.8e-05  2.9e-06/1.0e-05  1.2e-06/4.6e-06
    ///       0.50     7.4e-05/2.9e-04  1.5e-05/7.5e-05  4.8e-06/2.4e-05  2.0e-06/8.8e-06
    ///       0.65     1.7e-04/6.2e-04  3.1e-05/1.5e-04  1.0e-05/4.1e-05  4.4e-06/2.0e-05
    ///
    /// m = 17 at eta = 0.50 costs 289 evaluations (~0.23 s) and leaves the
    /// table error two to three orders below every effect it is used to
    /// measure -- ⚠ FOR f.  BOTH columns above are the value's relative error
    /// (at eta < 0.35 / at eta < 0.45).  THE DERIVATIVE IS A DIFFERENT AND MUCH
    /// WORSE NUMBER, and beta mu IS the derivative:
    ///
    ///     max |beta mu error| over 11 densities, against an independent
    ///     second-order charging integral in Python:
    ///        m = 17   2.26e-04 kT        m = 33   2.20e-05        m = 65   6.40e-06
    ///
    /// It is a SAWTOOTH of period exactly 1/32 in eta with zeros between nodes,
    /// so a one-density check can land on a zero and report 4e-06 -- which is
    /// what happened on 2026-09-20 and made a two-path gate look 50x better than
    /// it is.  ⇒ ANY GATE ON A DERIVATIVE OF THIS TABLE MUST SCAN DENSITIES AND
    /// REPORT THE MAX.  A single point measures the sawtooth's phase, not the
    /// table.
    ///
    /// The default STAYS 17: 2.26e-04 kT is ~2 % of the smallest quantity it is
    /// currently used to measure (the first-order truncation in beta mu_ex,
    /// -1.06e-02 kT) and ~1e-04 in a wall Gamma, and it is largely common mode
    /// between rungs, which share this table.  Raising it is not free at N > 1:
    /// 17 -> 33 costs +0.013 s at N = 1, +0.64 s at N = 2 and +25 s at N = 3.
    /// ⇒ Use tablenodes = 33 for single-component work that reads beta mu or
    /// gates on a derivative -- there it is free -- and leave the default alone
    /// so no archived number moves.  The scaling is kTableNodes^N, so N = 3 costs ~4 s and N >= 4
    /// needs a different structure -- see the note on beta_f_tail.
    /// ⚠ This was `static constexpr int kTableNodes = 17` until 2026-09-11.
    /// It is now a member with the SAME default, so every existing result is
    /// byte-identical unless a caller raises it.
    ///
    /// Why it had to become settable: the table's error is RELATIVE (the figures
    /// above), so the absolute error in f grows with |f|, and `Newton` tests an
    /// ABSOLUTE residual (`max_free`).  At 313 K that never mattered.  At 170 K,
    /// where the pore fills to ~180 CO2 per cell, the residual floor tracks the
    /// loading -- measured 6.0e-05, 1.27e-04, 4.62e-04, 1.56e-03 as the branch
    /// climbs -- so no fixed --tol can follow it.  Raising the resolution
    /// attacks the floor at its source; h^4 says 17 -> 33 should divide it by
    /// about 14.  If it does not, the attribution to interpolation error is
    /// WRONG and the floor is something else; that is the point of changing
    /// only this.
    static constexpr int kTableNodesDefault = 17;
    static constexpr double kTableEtaMax = 0.50;
    /// The corner cap for a RETUNED box: the measured accuracy table above stays
    /// at 1e-05 or better up to 0.65.  `set_table_box_eta` past it raises it --
    /// an explicit request is not overruled by a default.
    static constexpr double kTableEtaRetuneMax = 0.65;
    /// The ASYMMETRIC retune (only when the corner rule above cannot cover a request; see
    /// retune_tail_table): each axis alone may reach this packing fraction ...
    static constexpr double kTableEtaAxisMax = 0.80;
    /// ... the corner keeps this safety cap short of the pole at eta = 1 ...
    static constexpr double kTableEtaCornerMax = 0.95;
    /// ... and an axis stretched past this gets kTableNodesDense nodes per species (N <= 3):
    /// past eta ~0.6 FMSA's d f / d rho turns sharply, and 17 nodes miss it by 0.3-3 kT where
    /// 33 stay within 0.013 kT (python/ftail_box_proto.py in research/cDFT_WDA_weight).
    static constexpr double kTableEtaDenseAxis = 0.50;
    static constexpr int kTableNodesDense = 33;
    /// The threshold tail_table_eta_checked applies to the sampled slope discrepancy, kT per molecule:
    /// what the 33-node dense box achieves at eta 0.65-0.70 (1.7e-2), where kWDAfe_wn3's dense
    /// branch reads it (peak 0.69).
    static constexpr double kTableMuTol = 2e-2;
    mutable bool eta_checked_done_ = false;
    mutable double eta_checked_ = 0.0;
    /// Non-empty once retune_tail_table has granted a box: build_tail_table then
    /// uses this top instead of the default scaling.
    mutable std::vector<double> box_hi_request_;
    int table_nodes_ = kTableNodesDefault;
    double table_box_eta_ = 0.0;   ///< 0 = corner eta kTableEtaMax, NOT clamped
    bool legacy_rho_b_box_ = false;  ///< true = the historical rho_b clamps
    bool face_clamp_ = true;         ///< clamp the tail table's low faces to the model's slope
    /// ...but never less than this multiple of the bulk density (a dense bulk
    /// would otherwise get a box that barely contains its own state point), nor
    /// more (a dilute one would get a needlessly coarse grid).  When the lower
    /// clamp binds, the corner exceeds kTableEtaMax and `measure_table_error()`
    /// is the honest report of what that cost.
    static constexpr double kTableScaleMin = 1.5;
    static constexpr double kTableScaleMax = 6.0;
    TailCore core_ = TailCore::kLjShell;
    mutable bool table_done_ = false;
    mutable TensorCubicSpline tail_table_;
    bool hermite_ = false;
    mutable ad::HermiteTable hermite_table_;
    void build_hermite_table(const std::vector<int>& m, const std::vector<double>& lo,
                             const std::vector<double>& hi) const;
    /// what every evaluation reads: the closed form when set_tail_direct, else the Hermite table when set, else the
    /// cubic spline
    double table_eval(const double* x, double* g, double* h, double* t) const {
        if (direct_) return direct_eval_cached(x, g, h, t);
        return hermite_ ? hermite_eval_cached(x, g, h, t) : tail_table_.eval(x, g, h, t);
    }
    bool direct_ = false;
    /// fmsa::EnergyRouteFast<n_species> for this model's constants and tail core, built with the table when direct_
    /// (type-erased so this header need not include the automatic-differentiation headers)
    mutable std::shared_ptr<const void> direct_fast_;
    /// a process-wide number drawn at every build_tail_table (next_direct_generation), so neither a parameter change
    /// nor a new model at a destroyed one's address can be served direct_eval_cached's old slot
    mutable std::uint64_t direct_generation_ = 0;
    static std::uint64_t next_direct_generation();
    /// Delta f and its partials by the closed form at x, through a one-entry per-thread cache keyed on the model,
    /// its generation and the exact bits of x (the engine asks value, gradient and Hessian of one cell in turn)
    double direct_eval_cached(const double* x, double* g, double* h, double* t) const;
    /// (re)build direct_fast_ for the current constants and tail core (called with every table build)
    void build_direct_fast() const;
    /// the closed form's fourth partials of Delta f at x (d^4, [i][j][k][l])
    void direct_fourth(const double* x, double* out) const;
    /// The Hermite table at x through a one-entry per-thread cache keyed on the exact bits of x and the table's build:
    /// a miss evaluates value, gradient and Hessian (and the third partials if asked) in one call, so the engine's
    /// value / gradient / Hessian calls at one cell cost one evaluation (perf_kwda).  Bit-identical: eval accumulates
    /// every output on its own, whatever else is asked for.
    double hermite_eval_cached(const double* x, double* g, double* h, double* t) const;
    /// 4 pi Int r^2 beta u dr per pair, cached: the mean field that the table
    /// carries the difference FROM, needed by the value and both derivatives.
    mutable std::vector<double> mf_moment_;
};

/// Match an explicit binary LJ export identity to a model's resolved cores, temperature,
/// LJ parameters and standard two-Yukawa rate/amplitude signature. Missing/incomplete or
/// nonfinite identity data and a different actual tail are refused. Core-construction history,
/// density and FMT flavour are not identity fields. A matching point may use frozen BH cores.
/// `why`, if given, is cleared on success and receives a one-line reason on failure.
/// This checks the legacy model record, not physical accuracy or a Functional's other settings.
bool mixture_weight_matches_model(const MixtureWeightFile& K, const FMSA_YK_dp& f, std::string* why = nullptr);

}  // namespace cdft
