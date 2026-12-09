#pragma once
//  The configuration layer, as four independent specifications.
//
//  The engine's OBJECTS were decoupled from the start: `Functional` sees a
//  `BulkModel&` and an `ExternalPotential&` and knows nothing about either's
//  identity, and `MofAtomSum` implements `beta_v(species, Vec3)` and nothing
//  else.  The CONFIGURATION was not.  Four unrelated subjects lived in one
//  `MofInput` in a file named after the external potential, so a slit-pore run
//  -- which has no framework, no unit cell and no atom list -- could not name a
//  tail rung without dragging all three in.  It therefore grew its OWN parser,
//  with its own spelling (`fmt=wb1` against `HS_functional 1`), and the two
//  front-ends drifted: nothing in `slit` can reach six of the eight rungs.
//
//  So the split is not tidiness.  It is what makes ONE reading of the selectors
//  serve every entry point.
//
//  ── the four subjects, and the test that separates them ──────────────────
//
//    GridSpec       where the numbers live.  Belongs to neither the fluid nor
//                   the framework: refine the grid and both are unchanged.
//    FluidSpec      what is adsorbed.  Meaningful with no framework at all --
//                   this is the whole content of a bulk or slit-pore run.
//    ModelSpec      which theory is solved.  Contains no lengths, no species
//                   and no atoms; it is the one layer that is pure selection,
//                   and the only one `slit` and `mof` genuinely share.
//    FrameworkSpec  what does the adsorbing.  Reusable across state points:
//                   nothing in it depends on temperature, density or grid.
//
//  The test each field had to pass: change something in ANOTHER layer, and ask
//  whether this field changes.  `beta_v_cut` is the one that looks like it
//  belongs elsewhere and does not -- see ModelSpec.

#include "cdft/fmt.hpp"
#include "cdft/grid.hpp"
#include "cdft/tail_convolution.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace cdft {

// ══════════════════════════════════════════════════════════════════════════
//  GridSpec -- where the numbers live
// ══════════════════════════════════════════════════════════════════════════

struct GridSpec {
    Vec3   cell{0.0, 0.0, 0.0};      ///< Lxa, Lyb, Lzc
    Vec3   angles{90.0, 90.0, 90.0}; ///< alpha, beta, gamma, in degrees
    double spacing = 0.0;            ///< dL, the REQUESTED spacing
    int    nmax[3] = {0, 0, 0};      ///< per-axis cap on the cell count

    /// The cell count the prototype derives: int(L/dL) + 1, capped at nmax.
    ///
    /// Two things to know before handing this to a Grid3D.  It is a COUNT, so
    /// the spacing that comes back is L/n and not `spacing`.  And it is odd as
    /// often as not, while the r2c backend needs an even count along z -- so an
    /// application should round, and then the spacing changes again.
    int suggested_n(int axis) const;
};

// ══════════════════════════════════════════════════════════════════════════
//  FluidSpec -- what is adsorbed
// ══════════════════════════════════════════════════════════════════════════

/// A Special_case line: an explicit GAS-GAS pair interaction that overrides the
/// mixing rule.  It plays no part in the framework potential -- which mixes
/// framework against gas -- and is carried here for whoever builds the
/// BulkModel.  (It was called MofGasPairOverride while it lived in the MOF
/// header, which named the file it was in rather than what it describes.)
///
/// ── epsilon and sigma are not equally overridable ────────────────────────
/// The line may be written with three fields (`Id1 Id2 Epsilon`) or four
/// (`... Sigma`), and the difference is not cosmetic:
///
///   * EPSILON is a free per-pair number.  In FMSA it enters only as the tail
///     amplitude (`k_bare_matrices(i,j) = k_amp * eps_mix(i,j) * radii(i,j)`),
///     so a cross-pair value is a parameter like any other.
///
///   * SIGMA is NOT.  FMSA's analytic solution is built on ADDITIVE hard
///     cores: `radii(i,j) = 0.5*(sigma_i + sigma_j)`, and the whole Baxter
///     factorisation, the Wiener-Hopf step and the closed-form propagators
///     assume it.  A non-additive core is a different problem, not a different
///     parameter -- there is no coefficient to put it in.  `LjOutMsaTail` mixes
///     the same way.
///
/// So the sigma column may be omitted, and when it is present it is REQUIRED to
/// equal the additive mean.  A file that asks for a non-additive core is
/// refused rather than silently solved with the additive one.
///
/// (The prototype accepted both and applied them at `dft_LJ_FMSA_YK.cpp:1396`
/// -- with a bug: `sigmix[j][i] = sigmix[j][i];` is a self-assignment, so the
/// symmetric partner of a SIGMA override was never written, while the epsilon
/// one on the line above it was.  Its cross-pair sigma was therefore applied to
/// one of the two entries only.)
struct GasPairOverride {
    int i = 0, j = 0;
    double epsilon_K = 0.0;
    double sigma = 0.0;      ///< the additive mean; meaningful only if has_sigma
    bool   has_sigma = false;
};

struct FluidSpec {
    double temperature = 0.0;            ///< K
    std::vector<double> sigma;           ///< A, per species
    std::vector<double> epsilon_K;       ///< K, per species
    std::vector<double> rho_bulk;        ///< molec / A^3, per species
    std::vector<GasPairOverride> pair_override;

    /// Fluid-fluid tail range, in length units.  A DIFFERENT interaction from
    /// the framework cutoff: it enters the tail convolution, not the external
    /// field.  0 means "unspecified" -- an application should then choose, and
    /// half the box is the usual choice.
    ///
    /// ⚠ 0 MEANS THE OPPOSITE THING ON THE OTHER CUTOFF.  Here it is
    /// "unspecified, you decide"; on `FrameworkSpec::cutoff` it is a VALUE --
    /// it switches the cutoff off in favour of a tolerance.  Two adjacent
    /// fields, the same spelling, opposite readings, and no way to tell from
    /// the number.  Neither can move: the framework's 0 is what the shipped
    /// sample uses to ask for the cutoff-free evaluation, and the fluid's 0 is
    /// what lets an application supply half the box.  So it is written down at
    /// both ends instead.
    double cutoff = 0.0;

    int n_species() const { return static_cast<int>(sigma.size()); }
};

// ══════════════════════════════════════════════════════════════════════════
//  ModelSpec -- which theory is solved
// ══════════════════════════════════════════════════════════════════════════

/// The selectors, and nothing else.
///
/// ── how "unspecified" works, in one rule and two tiers ──────────────────
///
/// AT THE FILE LEVEL there is one rule: a control name that appears is read, a
/// name that does not leaves the field at its default.  Every one of the seven
/// is optional and optional in the same way.  (A misspelled name is still an
/// error -- that check is what catches the realistic mistake, and requiring
/// four of the seven never did.)
///
/// WHAT THE DEFAULT IS comes in two tiers, and the difference is not a style
/// choice:
///
///   a FIXED VALUE, for a field whose "unspecified" answer does not depend on
///   anything else -- `eos`, `hs_functional`, `hs_form`, `dcf_model`.  There is
///   nothing to derive, so a sentinel would only add a state that resolves to
///   the value below it anyway.
///
///   a -1 SENTINEL, for a field whose "unspecified" answer DEPENDS on the other
///   selectors and therefore is not any of its legal values:
///     `bulk_model`    derived from EOS and DCF_model
///     `weight.specified`  whether a weight was ASKED for at all -- the tier
///                         survives the WeightSpec split, but as a separate
///                         bool rather than a -1 in the value.  Several rungs
///                         refuse a weight they cannot honour, and the refusal
///                         is about the caller having asked, not about which
///                         weight; the VALUE cannot carry that, at any value.
///     `eos_route`     the energy route, and refused outright elsewhere
///
/// The test for which tier a new field belongs in: can you write down its
/// default without looking at another field?  If yes it is a value; if no it
/// needs the sentinel, because "unset" is then a distinct state and a field
/// whose unset value is also a legal value cannot tell the two apart.  This
/// engine has been bitten by that -- see `beta_v_cut`.
///
/// This is the layer with no lengths, no species and no atoms in it, which is
/// what lets every entry point share one reading of them.  `slit` maps its
/// key=value words onto these fields and then asks the SAME accessors the
/// input-file reader asks, so a rung means one thing in the engine rather than
/// one thing per application.
///
/// ── why there are four axes and not one ──────────────────────────────────
///
/// The prototype has two fields here and used only one of them.  Their fates
/// decide what honouring each means:
///
///   `deos` IS live there -- six uses, White-Bear I against White-Bear II
///   wherever the hard-sphere derivatives are formed.  It is renamed
///   HS_functional, because "Diff_EOS" names neither what it selects (a
///   hard-sphere FMT functional) nor how (not by differentiating anything).
///
///   `eos` is NOT.  Declared with its intent -- "0 = FMSA, 1 = MBWR" -- read
///   at dft_LJ_FMSA_YK.cpp:1405, and used nowhere else.  It KEEPS that intent
///   here rather than being repurposed.
///
/// Two more are needed because this engine separates what the prototype did
/// not.  EOS says where the bulk FREE ENERGY comes from; DCF_model says where
/// the KERNEL comes from.  They are independent, and their product is a
/// faithful sub-table over six of the engine's eight tail rungs:
///
///                     DCF_model = 0        1               2                    3                     4
///                     (mean field)   (FMSA c1)   (FMSA c1, local ref)  (FMSA c1, ONE global ref)  (FMSA c1 at the box average)
///     EOS = 2  (none)       kMfPotW_NoKernel_NoQuad    kMfBulk_ModelBulk_dBulk        kMfBulk_ModelWtd_dBulk          kMfScCell_ModelScCell_dCell     kMfCell_ModelCell_dCell
///     EOS = 0  (FMSA)     kModelWtd_Pot_dRho_ResMf  kModelWtd_ModelBulk_dBulk_ResBulkQuad  kModelWtd_ModelWtd_dBulk_ResWtdQuad  kModelScCell_ModelScCell_dCell         kModelCell_ModelCell_dCell
///
/// Column 3 is the scRDA (Denton-Ashcroft's MWDA; periodic boxes): EOS picks where
/// psi = f/rho comes from, and Tail_average is refused there -- there is no
/// local weighted density for it to average.  Column 4 is the same reduction
/// with the self-consistent root removed: f and K at rho_avg, cut at second
/// order -- kMfBulk_ModelBulk_dBulk about the box average, and column 3's control.
/// Column 7 (EOS = 0 only) is kModelBulk_ModelBulk_dBulk, the bulk RDA as DEFINED: kMfBulk_ModelBulk_dBulk's
/// kernel and expansion point with the model's f_E and mu_E in place of the mean field's -- column 1 of the
/// EOS = 0 row is the residual rung, which reads the model's f at rhobar(r) instead.
/// and `tail_treatment()` is that table.  These two are NOT a bijection onto
/// the rungs: kMfDeltaW_NoKernel_NoQuad and kMfWtd_NoKernel_NoQuad share kMfPotW_NoKernel_NoQuad's KERNEL (the
/// mean-field moment M) and its FREE ENERGY, so neither field distinguishes
/// them; the cell (EOS = 2, DCF_model = 0) is threefold degenerate.
/// Tail_average is the third axis that resolves it.
// ══════════════════════════════════════════════════════════════════════════
//  WeightSpec -- which weight averages the density entering the tail
// ══════════════════════════════════════════════════════════════════════════

/// The weight, on the five axes that are actually independent.
///
/// ── why this is not one integer ─────────────────────────────────────────
/// It used to be: `Tail_average`, 0..6.  One integer encoded the SHAPE, the
/// DENSITY DEPENDENCE and the COEFFICIENT SOURCE at once, while the remaining
/// two axes lived elsewhere -- the radius as a global flag on the Functional,
/// the species coupling as `matrixweight=`.  That is the same overload `eos`
/// carried before it was split into kind and route, and it produced two defects
/// that were MEASURED rather than argued:
///
///   1. Tail_average = 6, the stretched exponential, is a FIXED shape with no
///      density dependence at all -- and it was registered as kTarazona, because
///      it borrowed that slot's (w0, w1, w2) hand-off.  Any rule written in terms
///      of "is this weight density-dependent" therefore classified it wrongly.
///      Measured (mof, in_p3_w3_eta0.24 at dL = 0.5, --eos 2 --dcf 2, sigma
///      0.7885, p 5.18): betaOmega = -280.5936225165 at BOTH --wda-radius 1.0 and
///      2.0, bit-identical, while the positive control --avg 3 on the same input
///      moves -280.8004093504 -> -280.8062315490.  A density-independent weight
///      behaving exactly like the density-dependent ones is the proof that the
///      dividing line was never density dependence.
///
///   2. The radius was a GLOBAL flag, so "radius + Tarazona" could be written --
///      and the engine had two different answers for it.  Functional::smooth()
///      tested the radius BEFORE weight_is_nonlinear() and returned, so that path
///      silently replaced Tarazona with a plain scaled sphere; every other path
///      built rhobar through smooth_state(), which never reads the radius at all,
///      and ignored it.  Which answer you got depended on the rung's entry point.
///
/// Both disappear here for the same structural reason: a parameter belongs to the
/// SHAPE that has it.  The radius is a field of the sphere, so a radius on a
/// packing weight is not refused -- it cannot be written down.
struct WeightSpec {
    /// AXIS 1 -- the shape.  What function of separation the weight is.
    enum class Shape {
        /// The potential's own weight: the full non-local convolution.  Indexed
        /// by the PAIR (i,j), so it never yields one weighted density per
        /// species, which is why only the mean-field rung can take it.
        kPotential,
        /// Zero range: rhobar = rho, cell by cell.
        kDelta,
        /// The normalised sphere.  Its radius is a PARAMETER (axis 2), not a
        /// separate shape: the two historical values were 0.5 (FMT's own w3,
        /// which reuses a spectrum already in hand) and 1.0 (the archived
        /// prototype's w_cor, and the usual WDA choice, which samples the first
        /// coordination shell rather than the molecule's own volume).
        kSphere,
        /// w_hat(k) = exp(-(k sigma)^p): a FIXED two-parameter shape, fitted to
        /// the Curtin-Ashcroft target in research/cDFT_WDA_weight.  Density
        /// INDEPENDENT -- see defect 1 above, which is why it is its own shape.
        kStretchedExp,
        /// Tarazona's packing expansion, rhobar = n0 + n1 t + n2 t^2.  The only
        /// shape on this list whose weight depends on the density it is
        /// averaging, which is what makes `density_dependent()` derivable.
        kPacking,
    };
    Shape shape = Shape::kSphere;

    /// AXIS 2 -- parameters.  Each belongs to exactly one shape, and is read
    /// only there.  That scoping IS the fix for defect 2: there is no global
    /// radius to apply to a shape that has no radius.

    /// kSphere only.  R_i = sphere_radius_scale * d_i, PER SPECIES (weights.cpp
    /// takes Rs = 2 * lambda * radius_[i] with radius_[i] = d_i / 2), so a
    /// mixture gets one radius per component rather than a single global one.
    ///
    /// ⚠ DEFAULT CHANGED 2026-10-06 (the user's decision): 1.0 d, the archived
    /// prototype's w_cor ("w-d"), not 0.5 d, FMT's own w3 ("w-n3").  Evidence,
    /// merged in 7e3aa16 (research/cDFT_WDA_weight): on the 313 K IRMOF-1
    /// CH4+CO2 isotherm BOTH residual rungs with w-n3 jump to another branch
    /// from ~42 bar (rms 23-42 %) while w-d gives rms 2.5-2.7 and is
    /// grid-stable; on the P3 fine-grid table w-d beats w-n3 at 4 of 9 states
    /// and loses at none.  Every number archived before this change without an
    /// explicit weight was made with 0.5 d: pass `wdaradius=0.5` /
    /// `--wda-radius 0.5` / `Weight_radius 0.5` to reproduce it.  The run
    /// header says which default was in force.  Rungs that refuse a weight
    /// (no weighted density) are unaffected: they never read this.
    double sphere_radius_scale = 1.0;

    /// kStretchedExp only.
    double stretch_sigma = 0.0;
    double stretch_p     = 0.0;

    /// AXIS 4 -- where the coefficients come from, for the shapes that have any.
    /// kPacking only.
    enum class Coefficients {
        kPublished,   ///< Tarazona's own published coefficients
        kFmsaExact,   ///< FMSA's exact coefficients (fmsa_tarazona.hpp)
    };
    Coefficients coefficients = Coefficients::kPublished;

    /// AXIS 5 -- species coupling.  How the weight is indexed across components.
    enum class Coupling {
        kPerSpecies,  ///< one weight per species; what every shape but kPotential uses
        kPair,        ///< indexed by (i,j); kPotential's coupling, and the reason it
                      ///< fits only the rung that wants a pair-indexed object
        kMatrix,      ///< the mixture matrix weight read from a file
    };
    Coupling coupling = Coupling::kPerSpecies;

    /// kMatrix only: where the matrix weight was read from.  Carried so the
    /// banner can report the provenance of a weight it did not compute.
    std::string matrix_file;

    /// AXIS 3 -- density dependence.  DERIVED, never set.
    ///
    /// This is the axis the old encoding got wrong, and it is deliberately not a
    /// field: it is a PROPERTY of the shape, and making it settable would let a
    /// caller assert something the shape contradicts -- which is precisely how
    /// Tail_average = 6 came to be classified as density-dependent.
    bool density_dependent() const { return shape == Shape::kPacking; }

    /// True when the radius is a parameter this shape actually has.  A caller
    /// that wants to report what a run is doing asks THIS, not whether a radius
    /// was supplied.
    bool has_radius() const { return shape == Shape::kSphere; }

    /// Did the caller actually ASK for a weight, or is this the default?
    ///
    /// ⚠ This is not a sentinel on the value, and the difference matters.  The
    /// first draft of this struct carried a note saying WeightSpec "needs no
    /// sentinel, because its unspecified answer is a real value" -- and that was
    /// WRONG, which the compiler proved immediately: several rungs refuse a
    /// weight they cannot honour, and the refusals are written as "the caller
    /// asked for one", not "the value is such-and-such".  kMfBulk_ModelBulk_dBulk
    /// and the cRDA cells have no weighted density AT ALL, so asking for any
    /// weight there is an error -- while a file that simply never mentioned the
    /// weight must keep working.  Those two cases are indistinguishable from the
    /// VALUE alone, whatever the value is.
    ///
    /// So provenance is recorded separately from content: the apps set this when
    /// a weight flag is actually parsed.  A sentinel VALUE would have been the
    /// wrong repair -- it makes "unset" one of the legal answers again, which is
    /// the trap `beta_v_cut` and `eos_route` already document.
    bool specified = false;
};

// ══════════════════════════════════════════════════════════════════════════
//  TableSpec -- HOW the kernel and the bulk free energy are evaluated
// ══════════════════════════════════════════════════════════════════════════

/// The fourth axis, after (EOS, DCF_model) -> rung and WeightSpec: the numerical
/// device that evaluates what the rung and the weight define.
///
/// ── why it is not in the rung name, and why it must be in the report ─────
/// `..._ModelWtd_...` says "the model's kernel at the weighted density" and not
/// HOW: a ladder of tabulated kernels blended between nodes, or FMSA's
/// closed-form finite-rank tables that are exact at every rhobar.  Either
/// drives the same rung, so the rung name cannot carry it (NAMING.md §8, user
/// decision 2026-09-13/19) -- but two runs that differ only here can differ in
/// their numbers, so a result header that omits it does not say what was
/// solved.  Before this struct the interpolation family was printed nowhere,
/// and every option below was parsed twice, once per application, into
/// application-local variables with different spellings and in places
/// different defaults.
///
/// ── what is NOT here ─────────────────────────────────────────────────────
/// The ladder's construction PROCEDURE (scout pass, retune passes, n_down
/// doubling, the cRDA window): those choose where the nodes go, and the ladder
/// reports what it ended up with (`WdaLadder::summary`).  `--klocal` and the
/// one-fluid bulk change the functional, not how it is evaluated.
///
/// Like WeightSpec, a parameter belongs to the mode that has it, and provenance
/// (`*_specified`) is recorded apart from value: a refusal is "the caller asked
/// for X where X cannot apply", which no default value can express.
struct TableSpec {
    /// How the model's kernel is evaluated at a weighted / cell density.  Read
    /// only by the rungs whose kernel is the model's at a field or cell point.
    enum class Kernel {
        /// Tabulated kernels at a ladder of reference densities, blended
        /// between nodes (`WdaLadderSpec`).  The default, and the only mode
        /// every model can serve.
        kLadder,
        /// FMSA's closed-form finite-rank tables: the kernel is EXACT at every
        /// rhobar, no ladder (slit `wdafinite=1`, mof `--wdafinite`).
        kFiniteRank,
        /// The separable rung's spline coefficient grid (mof `--separable`).
        kSeparable,
        /// The cRDA rungs' exact finite-rank kernel (mof `--cell-exact`).
        kCellExact,
    };
    Kernel kernel = Kernel::kLadder;
    /// The caller named a kernel MODE (anything but the default ladder).
    bool kernel_specified = false;
    /// The caller set a ladder PARAMETER.  Separate from the mode: a script that
    /// passes the same ladder options to every rung is not asking for a mode.
    bool ladder_specified = false;

    /// kLadder.  Defaults MUST equal WdaLadderSpec's (gated: test_tail_spec TS-7).
    struct Ladder {
        double eta_max = 0.70;                 ///< slit wdaeta,    mof --wda-eta
        int n_up = 4;                          ///< slit wdanodes,  mof --wda-nodes
        int n_down = 4;                        ///< slit wdalow,    mof --wda-low
        WdaBlend blend = WdaBlend::kHermite;   ///< slit wdasmooth, mof --wda-blend
        bool tensor = false;                   ///< slit wdatensor, mof --wda-tensor
        /// Follow the profile's own composition (slit wdaray, mof --wda-ray).
        bool follow_path = true;
    } ladder;

    /// kFiniteRank.
    struct FiniteRank {
        /// SVD compression tolerance; 0 = the exact tables.
        double eps = 0.0;
        enum class Basis { kChannels, kKeys };
        Basis basis = Basis::kChannels;
        /// Exact-MSA finite tables with a per-cell root (slit only).
        bool per_cell = false;
        /// Nodes of the exact-MSA finite rung's theta ladder (slit only).
        /// ⚠ slit reads it from `wdanodes` -- the SAME key as Ladder::n_up, with a
        /// different default (33, floor 5).  Recorded as its own field so the
        /// overload is visible; the spelling is kept so no archived command moves.
        int msa_theta_nodes = 33;
    } finite;

    /// kSeparable.
    struct Separable {
        int nodes = 24;      ///< coefficient grid per species
        double top = 0.0;    ///< table top / rho_b; 0 = derived from the ladder's ceiling
    } separable;

    /// FMSA's tail free-energy table (`FmsaBulkModel`).  0 = the model's default.
    struct FmsaTable {
        int nodes = 0;              ///< slit tablenodes,  mof --fmsa-nodes
        bool face_clamp = true;     ///< slit tableclamp,  mof --fmsa-clamp
        double box_eta = 0.0;       ///<                   mof --fmsa-box-eta
        bool legacy_box = false;    ///< slit boxlegacy,   mof --fmsa-box-legacy
        bool specified = false;
    } fmsa;

    /// The exact MSA's bulk table (`MsaExactBulkModel`).  0 = the model's default.
    ///
    /// ⚠ The two applications do NOT share its resolution: mof sets 33 nodes
    /// and a top of 32 x rho_b, slit leaves the model's 9 and 4.0.  Kept as it
    /// is (moving either would move archived numbers) and printed instead.
    struct MsaTable {
        int nodes = 0;
        double scale_max = 0.0;
        bool face_clamp = true;     ///< slit tableclamp,  mof --msa-clamp
        double box_eta = 0.0;       ///<                   mof --msa-box-eta
        std::string cache_dir;      ///<                   mof --msa-table-cache
        bool specified = false;
    } msa;

    /// One line: the kernel mode and its parameters.
    std::string describe_kernel() const;
    /// One line each for the two bulk tables.  Prints the values HELD, so an
    /// application should first write back what the mounted model realised
    /// (0 = "model default" would otherwise be printed as such).
    std::string describe_fmsa() const;
    std::string describe_msa() const;
};

const char* name(TableSpec::Kernel k);

struct ModelSpec;

/// Can THIS table evaluate THIS rung on THIS mount?  One function, read by slit and mof
/// alike, in place of the case-by-case refusals each application used to carry -- which
/// had drifted: a finite-rank request on a rung without a field kernel was refused by mof
/// and silently ignored by slit; an FMSA table option on an exact-MSA mount was ignored by
/// both.  (rung, weight) is decided where the rung is: ModelSpec::tail_treatment() and
/// tail_weight().  This adds the table's two axes, (rung, table) and (mount, table).
///
/// Throws std::runtime_error naming the option and why it cannot apply.  Returns NOTES:
/// inert-but-harmless requests (ladder parameters on a rung with no ladder), which an
/// application prints rather than refuses, because drivers pass the same ladder options
/// to every rung of a sweep.
///
/// `fmsa_onefluid`: the FMSA mount is the one-fluid model, which reads no mixture table.
std::vector<std::string> check_table(const ModelSpec& spec, TailTreatment rung, bool fmsa_onefluid);

struct ModelSpec {
    /// Where the bulk free energy comes from.
    ///   0 = the mounted model's own tail free energy (FMSA), through a
    ///       residual rung; `eos_route` then picks energy or compressibility
    ///   1 = MBWR -- the Lennard-Jones equation of state of Johnson, Zollweg &
    ///       Gubbins, which the prototype declared and never implemented
    ///   2 = none: the functional's own mean field (this engine's default)
    int eos = 2;

    /// 0 = energy route, 1 = compressibility.  -1 = unspecified.  Optional, and
    /// legal ONLY when `eos` names a microscopically supported equation of
    /// state -- see EosKind.
    int eos_route = -1;

    /// Hard-sphere FMT functional.  0 = White-Bear I, 1 = White-Bear II (the
    /// prototype's meaning for `deos`), 2 = Rosenfeld (this engine's addition).
    int hs_functional = 0;

    /// How the hard-sphere functional is WRITTEN, as opposed to which one it
    /// is.  0 = the standard vector form; 1 = a scalar form, with the vector
    /// densities eliminated.  WHICH scalar form follows from `hs_functional`,
    /// because they are different constructions: Rosenfeld gets
    /// KIERLIK-ROSINBERG (an exact four-weight rewrite, available because
    /// Rosenfeld satisfies phi = A'/(24 pi)), White Bear gets the EXTENDED form
    /// (two Laplacian terms, since it violates that condition).  Both are
    /// implemented and gated against the vector path in test_fft3d G-8 / G-9.
    int hs_form = 0;

    /// Where the direct correlation function -- the tail kernel -- comes from.
    ///   0 = mean field, c = -beta u
    ///   1 = FMSA's c^(1) at the bulk reference density
    ///   2 = FMSA's c^(1) with the reference density localised
    ///   3 = FMSA's c^(1) at the self-consistent cell reference density (Denton-Ashcroft's MWDA)
    ///   4 = f and FMSA's c^(1) at the BOX AVERAGE, second order (cRDA)
    ///
    /// ── "mean field" of WHICH potential ─────────────────────────────────
    /// beta_u_tail belongs to the BULK MODEL, and the two models here do not
    /// carry the same one: LjOutMsaTail has the true Lennard-Jones 12-6,
    /// FmsaBulkModel has the n-Yukawa FIT read off FMSA's energy route.  Since
    /// `eos` also selects the model, dcf_model = 0 means a DIFFERENT potential
    /// in the two rows of the table -- and not slightly:
    ///
    ///     M_ij   true LJ     2YK fit    (rho* = 0.30, T* = 2.50, same r_cut)
    ///     (0,0)  -4.437015   -3.897650   -12.2%
    ///     (0,1)  -6.382152   -5.541738   -13.2%
    ///     (1,1)  -8.418687   -7.260058   -13.8%
    ///
    /// (Re-measured after the hard-core rule changed -- FMSA_model's diameter
    /// fit was biased low and now uses Cotterman.  Only the 2YK column moved;
    /// the true-LJ column is a property of the potential and is unchanged to
    /// every digit.  The gap was -14.1/-15.7/-16.7% before.)
    ///
    /// The two agree at the well (0.04% at r = 1.2 sigma) and part company in
    /// the tail (65% at r = 3 sigma), which a moment weighted by r^2 amplifies.
    /// So "mean field" is never by itself a complete statement of what was
    /// solved -- test_adapter D-20 measures and reports it.
    int dcf_model = 0;

    /// The weight that averages the density entering the tail -- the third
    /// axis, and the one `eos` and `dcf_model` cannot express.
    ///
    /// ⚠⚠ API CHANGE.  This replaces `int tail_average`, which is GONE.  There is
    /// no compatibility layer: `avg=` / `--avg` / the input file's `Tail_average`
    /// are no longer accepted, and are refused with a message naming the new form
    /// rather than silently reinterpreted.  The old-to-new table, and the evidence
    /// that each old selector's numbers are unchanged, is in WEIGHTSPEC.md and in
    /// research/cDFT_WDA_weight/data/weightspec_migration/.
    ///
    /// The default is the sphere at scale 1.0 since main 6318eb2 (2026-10-06);
    /// it was 0.5 before, which is what an omitted `Tail_average` line had always
    /// meant.  See WeightSpec::sphere_radius_scale.
    WeightSpec weight;

    /// How the rung's kernel and the bulk free energy are evaluated.  See TableSpec.
    TableSpec table;

    /// The value of beta V above which a cell is excluded from the variable
    /// set.  0 means "unspecified" -- and it has to be distinguishable from a
    /// stated 200, because an application that has measured a better default
    /// must not have it silently overridden by a struct initialiser.
    ///
    /// ── why this is a MODEL field and not an external-potential one ─────
    /// It reads like a property of the field being cut, and it is not: it is a
    /// statement about what the FUNCTIONAL can represent.  A cell where
    /// exp(-beta V) underflows carries no information the discretisation can
    /// hold, whatever put it there -- a hard wall, an atom sum, or nothing at
    /// all.  It travels with the theory being solved, which is why `slit` and
    /// `mof` can share one meaning for it.
    double beta_v_cut = 0.0;

    // ── the accessors: one reading of the selectors, for every caller ────

    /// `hs_functional` as the engine's enum.  Throws on an undefined value
    /// rather than falling back: a file asking for a functional that does not
    /// exist should not quietly get a different one.
    FmtFlavour fmt_flavour() const;

    /// `hs_form` and `hs_functional` together, as the engine's enum.
    FmtForm fmt_form() const;

    /// The rung implied by (eos, dcf_model, weight.shape) -- the table above.
    /// Throws on a combination the engine has no rung for.
    TailTreatment tail_treatment() const;

    /// What KIND of equation of state `eos` names.  The distinction is not
    /// cosmetic: it is what decides which (EOS, DCF_model) cells exist.
    ///
    ///   kNone       the functional's own bulk limit.  Not an EOS added on --
    ///               the residual term is identically zero.
    ///   kBulkOnly   a correlation with NO microscopic content: no c(r), no
    ///               g(r), no functional.  It can only cross the seam as a
    ///               scalar, so it CANNOT supply a kernel, and that single fact
    ///               is why the whole `dcf_model >= 1` row is empty for it.
    ///   kMicro      derived from the mounted model's own microscopic content,
    ///               so it comes WITH a kernel and can pair with it.
    ///
    /// The route (energy against compressibility) exists only for kMicro, which
    /// is why it is a separate optional field rather than more `eos` values: a
    /// bulk correlation has no route to choose.  `eos` used to encode all three
    /// questions at once -- is there an EOS, of what kind, by which route --
    /// which is the same overload `tail_average` carried until WeightSpec split it
    /// into its five axes -- shape, parameters, density dependence, coefficient
    /// source, species coupling.
    enum class EosKind { kNone, kBulkOnly, kMicro };
    EosKind eos_kind() const;

    /// Which thermodynamic route, for a kMicro equation of state.  Meaningless
    /// -- and refused -- for the other two kinds.  Unspecified is the energy
    /// route, which is what EOS = 0 has always meant.
    ///
    /// A bool rather than cdft::TailRoute because that type lives in the FMSA
    /// adapter, which is optional: the core must keep compiling with no FMSA
    /// anywhere, so the caller that already knows about the adapter maps it.
    bool compressibility_route() const { return eos_route == 1; }

    /// WHICH bulk model is mounted.
    ///
    ///   -1  unspecified: derive it from the other selectors, which is exactly
    ///       what this engine did before the field existed
    ///    0  the engine's own LJ/MSA fluid (`LjOutMsaTail`)
    ///    1  FMSA's doubly-propagated Yukawa fluid, through the adapter
    ///    2  Ornstein-Zernike with a closure, solved -- `Closure` picks which
    ///
    /// 2 is never DERIVED, only named.  The -1 rule stays exactly the two-model
    /// question it always was, because deriving a third would change what
    /// existing files compute -- and an iterative model is not something to
    /// mount by inference.
    ///
    /// ── why this is a FIELD and not more `DCF_model` values ─────────────
    /// It answers a different question.  `DCF_model` asks which part of the
    /// mounted model's content to use; this asks what is mounted.  With two
    /// models the second question could be DERIVED from the first -- that is
    /// what `needs_fmsa()` used to be, `eos_kind() == kMicro || dcf_model >= 1`
    /// -- and the derivation is exact as long as "not the LJ fluid" implies
    /// "FMSA".  A third model makes it meaningless, and the name says so.
    ///
    /// The derivation was also already LOSSY, which is the concrete argument
    /// rather than the anticipatory one: it cannot express FMSA's model with a
    /// mean-field kernel.  That combination is legitimate and different -- it is
    /// the mean field of the 2YK FIT rather than of the true LJ, and the two
    /// differ by 14-17% in the second moment -- and `slit` had to grow its own
    /// `model=` word to reach it while `mof` still cannot.  One reading of the
    /// selectors was the whole point of the config split; this is the field
    /// that finishes it.
    ///
    /// Only the two models that exist have values.  A slot is not reserved for
    /// one that does not: an OZ solver or an exact-MSA mixture becomes a VALUE
    /// here when it arrives, which is the property this field is for.
    int bulk_model = -1;

    /// Which model the selectors actually mount, with -1 resolved.
    ///
    /// Throws when the named model cannot supply what the other selectors ask
    /// of it.  One BulkModel carries beta_u_tail, rda_kernel AND beta_f_tail
    /// together, so those pairings are not free: asking for FMSA's kernel while
    /// mounting the LJ fluid would mean taking the two halves from different
    /// models, which nothing here does.
    enum class BulkKind { kLjMsa, kFmsa, kOz, kMsaExact,
                          kScozaFmsa, kScozaMsaExact };
    BulkKind bulk_kind() const;

    /// Which closure OZ solves with.  0 = PY, 1 = HNC, 2 = MSA.
    ///
    /// -1 is unspecified and gives HNC.  A sentinel rather than a plain default
    /// for the same reason `eos_route` carries one: the field is meaningless
    /// away from its own model and is REFUSED there, so "unset" has to be
    /// distinguishable from every legal value.
    ///
    /// ── why this is not more `Bulk_model` values ────────────────────────
    /// It answers a different question.  "Which model" and "solved with which
    /// closure" are independent, and folding them into one field -- 2 = OZ-PY,
    /// 3 = OZ-HNC -- is exactly the overload `EOS` used to carry when one value
    /// meant a kind AND a route.  Splitting that was the point of `EOS_route`;
    /// re-creating it here would be the same mistake with a new name.
    int oz_closure = -1;

    /// `oz_closure` as an integer in 0..3, with -1 resolved.  An int rather
    /// than cdft::Closure because that type lives in the optional OZ target and
    /// the core must keep compiling without it -- the same reason
    /// `compressibility_route()` returns a bool rather than a TailRoute.
    int oz_closure_index() const;

    /// True when the mounted model is FMSA's.  Kept as a predicate because
    /// several callers only need the yes/no, but it is now a question about the
    /// RESOLVED mount rather than a derivation from the other axes.
    bool needs_fmsa() const { return bulk_kind() == BulkKind::kFmsa; }

    /// `weight` as the Functional's own vocabulary, for the rungs where the
    /// weight is a choice.
    ///
    /// This is a NARROWING, and deliberately one-way: TailWeight records how the
    /// convolution is performed, WeightSpec records what was asked for.  The two
    /// are not in bijection -- kSphere and kSphereDiameter are one shape at two
    /// radii, and the continuous radius scale has no enum value at all -- which is why
    /// every question about intent (is there a radius, is it density dependent,
    /// where did the coefficients come from) must be put to `weight`, never to
    /// the value returned here.  Reading intent off this enum is exactly how the
    /// stretched exponential came to be reported as density-dependent.
    ///
    /// `tail_treatment()` has already refused Shape::kPotential anywhere it would
    /// reach a rung that cannot take it.  For kMfPotW_NoKernel_NoQuad,
    /// kMfDeltaW_NoKernel_NoQuad, kMfWtd_NoKernel_NoQuad and
    /// kMfBulk_ModelBulk_dBulk the weight is inert: the first three ARE the
    /// weight and the fourth has no rhobar, so `Functional` never consults it.
    TailWeight tail_weight() const {
        switch (weight.shape) {
            case WeightSpec::Shape::kDelta:
                return TailWeight::kDelta;
            case WeightSpec::Shape::kStretchedExp:
                // ⭐ OUT OF THE kTarazona SLOT (2026-09-24).  It used to return kTarazona here,
                // which made the run banner print "weight kTarazona" for a weight that is a
                // FIXED, density-INDEPENDENT shape -- a false statement to the reader, and the
                // thing NAMING.md section 9 item 1 names as the one to fix first.
                // It still shares kTarazona's EVALUATOR (the app hands its shape in as
                // (w0, 0, 0) and the quadratic map collapses), and that is now said out loud by
                // weight_uses_smooth_state() rather than implied by wearing the other's name.
                return TailWeight::kStretched;
            case WeightSpec::Shape::kPacking:
                return weight.coupling == WeightSpec::Coupling::kMatrix
                         ? TailWeight::kTarazonaMatrix
                         : TailWeight::kTarazona;
            case WeightSpec::Shape::kSphere:
            case WeightSpec::Shape::kPotential:
            default:
                // Two enum values for two radii is the conflation this split
                // removes; they survive as a FAST PATH, chosen from the radius
                // rather than chosen by the user.  Picking the wrong one would not
                // change an answer: test_sphere_average_1d SA-5 measures
                // scaled(0.5) against sphere_average and scaled(1.0) against
                // sphere_average_diameter at max diff 0.000e+00 -- exactly zero,
                // not merely inside its 1e-14 tolerance.
                return weight.sphere_radius_scale == 1.0 ? TailWeight::kSphereDiameter
                                                         : TailWeight::kSphere;
        }
    }
    /// Tarazona's form with FMSA's own exact coefficients (fmsa_tarazona.hpp),
    /// which the application builds and hands to the Functional.
    bool tarazona_fmsa() const {
        return weight.shape == WeightSpec::Shape::kPacking
            && weight.coefficients == WeightSpec::Coefficients::kFmsaExact;
    }
    /// The STRETCHED EXPONENTIAL w_hat(k) = exp(-(k sigma)^p).
    ///
    /// It is its own Shape AND, since 2026-09-24, its own TailWeight (kStretched):
    /// `tail_weight()` above no longer files it under kTarazona, so no banner or
    /// rule reading the TailWeight can mistake it for a density-dependent weight.
    /// What it still SHARES with kTarazona is the evaluator -- the application
    /// hands in (w0 = the shape, w1 = w2 = 0), the packing quadratic collapses,
    /// and rhobar = w0 (*) rho -- and that is stated by
    /// cdft::weight_uses_smooth_state() rather than implied by a borrowed name.
    bool stretched_weight() const { return weight.shape == WeightSpec::Shape::kStretchedExp; }
};

// ══════════════════════════════════════════════════════════════════════════
//  FrameworkSpec -- what does the adsorbing
// ══════════════════════════════════════════════════════════════════════════

/// One framework atom type.
///
/// NOTE ON `sigma`.  The file column is headed `diameter(A)`, but the prototype
/// mixes it as `(diameter + sigma_gas)/2` against the gas SIGMA -- so it is an
/// LJ sigma and the header is a misnomer.  The values in the shipped IRMOF-1
/// input confirm it: 2.462 / 3.118 / 3.431 / 2.571 are the UFF sigmas of
/// Zn / O / C / H, not their diameters.  Reading that column as a diameter
/// would put every framework atom at half its proper size.
struct MofAtomType {
    int    id = 0;
    double sigma = 0.0;      ///< LJ sigma, in the file's length unit
    double beta_eps = 0.0;   ///< beta * epsilon, dimensionless
};

/// The adsorbent: types, positions, and how far the sum reaches.
///
/// ── the one field that is NOT reusable across state points ───────────────
/// `types[].beta_eps` carries a 1/T, so a framework read at one temperature
/// cannot be reused at another.  That is a property of the FILE FORMAT (the
/// column is an epsilon in K and the division happens at read time), not of
/// this struct, and it is why `read_framework` takes the temperature: the
/// coupling is named in a signature rather than left implicit in a struct that
/// otherwise looks temperature-free.
struct FrameworkSpec {
    /// Default tolerance for the cutoff-free mode, in units of beta V.
    ///
    /// It is a bound on the NEGLECTED MEAN FIELD, and the delivered accuracy is
    /// much better than the bound because that mean field is not neglected --
    /// it is added back.  Measured on IRMOF-1 (26^3 grid, CH4): the Henry
    /// constant at this tolerance agrees with the converged value to about
    /// 1e-04 relative, i.e. ~100x inside the bound.  Cost goes as 1/tolerance,
    /// so this is chosen to sit at one image shell.
    static constexpr double kDefaultTolerance = 1e-2;

    std::vector<MofAtomType> types;     ///< beta_eps already divided by T
    std::vector<int>  atom_type_id;
    std::vector<Vec3> atom_position;

    /// The per-atom serial numbers, when the file carries them (the 5-column
    /// `ID TypeID x y z` form).  Empty for the prototype's 4-column form, whose
    /// single `ID` column is the TYPE reference and not a serial.
    std::vector<int>  atom_serial;

    /// Framework-fluid, in length units.  From the legacy `Cutoff` field.
    /// 0 means NO CUTOFF -- see MofAtomSum, and `tolerance` then decides.
    ///
    /// ⚠ That 0 is a VALUE, not a sentinel: it selects the cutoff-free
    /// evaluation.  `FluidSpec::cutoff` spells its 0 the same way and means
    /// "unspecified" -- see the note there.
    double cutoff = 0.0;
    /// Bound on the neglected framework mean field, in beta V.  Consulted only
    /// when `cutoff` == 0.
    double tolerance = kDefaultTolerance;

    /// The prototype's Read_Vext flag: 1 asks for the external field to be kept
    /// on disk and reused instead of recomputed.
    ///
    /// Honoured -- see include/cdft/vext_file.hpp for the format.  The first run
    /// writes the file, later runs load it, and a file that does not belong to
    /// this grid AND this potential is REFUSED rather than recomputed over: a
    /// stale field converges and reports a plausible answer for a system nobody
    /// is simulating, so it has to be caught before anything downstream is told
    /// anything.
    ///
    /// 0 and 1 are the only defined values.  Anything else is an error rather
    /// than "true", because the prototype's field was an int and a 2 there would
    /// have meant something this engine does not implement.
    int read_vext = 0;

    int n_atoms() const { return static_cast<int>(atom_position.size()); }
    int n_types() const { return static_cast<int>(types.size()); }
};

}  // namespace cdft
