//  The configuration layer's validation -- the one reading of the selectors.
//
//  Every entry point routes through these: the input-file reader, `mof`, and
//  `slit`.  That is the point of the split.  A rung, a flavour and a form mean
//  the same thing whichever application asked, and a combination the engine has
//  no implementation for is refused in ONE place rather than approximated in
//  whichever one forgot to check.

#include "cdft/config.hpp"

#include <cstdio>

namespace cdft {

int GridSpec::suggested_n(int axis) const {
    const double L = axis == 0 ? cell.x : (axis == 1 ? cell.y : cell.z);
    if (!(spacing > 0.0)) return 0;
    int n = static_cast<int>(L / spacing) + 1;
    const int cap = nmax[axis];
    if (cap > 0 && n > cap) n = cap;
    return n;
}

FmtFlavour ModelSpec::fmt_flavour() const {
    if (hs_form != 0 && hs_form != 1)
        throw std::runtime_error(
            "ModelSpec: HS_form = " + std::to_string(hs_form)
            + " selects no form (0 = standard/vector, 1 = scalar).");
    switch (hs_functional) {
        case 0: return FmtFlavour::kWB1;
        case 1: return FmtFlavour::kWB2;
        case 2: return FmtFlavour::kRosenfeld;
        default: break;
    }
    throw std::runtime_error(
        "ModelSpec: HS_functional = " + std::to_string(hs_functional)
        + " selects no hard-sphere functional (0 = White-Bear I, 1 = White-Bear II, "
          "2 = Rosenfeld).");
}

FmtForm ModelSpec::fmt_form() const {
    if (hs_form == 0) return FmtForm::kVector;
    fmt_flavour();   // validates hs_form and hs_functional together
    // WHICH scalar form follows from the flavour, because they are different
    // constructions: Kierlik-Rosinberg is an exact four-weight rewrite and
    // exists only for Rosenfeld, which satisfies phi = A'/(24 pi); White Bear
    // violates that and needs the two extra Laplacian densities instead.
    return hs_functional == 2 ? FmtForm::kScalarKR : FmtForm::kScalarLaplacian;
}

ModelSpec::EosKind ModelSpec::eos_kind() const {
    switch (eos) {
        case 0: return EosKind::kMicro;
        case 1: return EosKind::kBulkOnly;
        case 2: return EosKind::kNone;
        default: break;
    }
    throw std::runtime_error(
        "ModelSpec: EOS = " + std::to_string(eos)
        + " names no kind of equation of state (0 = the mounted model's own, "
          "1 = a bulk-only correlation, 2 = none, i.e. the functional's own bulk "
          "limit)."
        + (eos == 3 ? std::string(
               " EOS = 3 used to mean FMSA's compressibility route; the route is "
               "now its own field, so write EOS = 0 with EOS_route = 1.")
                    : std::string()));
}

ModelSpec::BulkKind ModelSpec::bulk_kind() const {
    if (bulk_model < -1 || bulk_model > 5)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = " + std::to_string(bulk_model)
            + " names no bulk model (0 = the engine's own LJ/MSA fluid, 1 = FMSA, "
              "2 = Ornstein-Zernike with a closure, 3 = the exact MSA mixture, "
              "4 = FMSA-SCOZA, 5 = exact-MSA-SCOZA; omit "
              "the field to let the other selectors decide). Only the models that "
              "exist have values -- no slot is reserved for one that does not.");

    // The derivation this field replaces, kept as the -1 behaviour so that
    // every file written before the field existed still mounts what it always
    // mounted.  "Not the LJ fluid" implied "FMSA" while there were two models;
    // stating it instead of inferring it is what lets there be a third.
    const bool derived = eos_kind() == EosKind::kMicro || dcf_model >= 1;
    // 2 is never derived: the -1 rule stays the two-model question it always
    // was, so no existing file starts mounting an iterative solver by inference.
    const BulkKind want = (bulk_model < 0)
        ? (derived ? BulkKind::kFmsa : BulkKind::kLjMsa)
        : (bulk_model == 0 ? BulkKind::kLjMsa
        :  bulk_model == 1 ? BulkKind::kFmsa
        :  bulk_model == 2 ? BulkKind::kOz
        :  bulk_model == 3 ? BulkKind::kMsaExact
        :  bulk_model == 4 ? BulkKind::kScozaFmsa : BulkKind::kScozaMsaExact);

    // ── what the named model must be able to supply ─────────────────────
    //
    // These are refusals rather than silent re-derivations precisely because
    // the field is explicit: a file that NAMES a model and gets a different one
    // is worse off than a file that named nothing.
    if (want == BulkKind::kLjMsa && dcf_model >= 1)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 0 (the engine's own LJ/MSA fluid) with "
            "DCF_model = " + std::to_string(dcf_model)
            + ". That kernel is FMSA's c^(1), and this fluid has none -- its DCF "
              "is the MSA closure c = -beta u and nothing else. One BulkModel "
              "supplies the free energy AND the kernel, so this pairing would mean "
              "taking them from two different models.");
    if (want == BulkKind::kLjMsa && eos_kind() == EosKind::kMicro)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 0 (the engine's own LJ/MSA fluid) with "
            "EOS = 0, which asks for the mounted model's OWN tail free energy. "
            "This fluid has no tail equation of state of its own; EOS = 1 (MBWR) "
            "is the bulk-only correlation that rides it.");
    if (want == BulkKind::kOz && eos_kind() == EosKind::kMicro)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 2 (OZ) with EOS = 0, which asks for the "
            "mounted model's OWN tail free energy. OZ produces c and h; turning "
            "those into a free energy needs a thermodynamic route integrated over "
            "them, and none is implemented. That is a limit of what is written, "
            "not of the seam -- the reachable rungs are the mean field, kMfBulk_ModelBulk_dBulk and "
            "kMfBulk_ModelWtd_dBulk.");
    if (want == BulkKind::kOz && eos_kind() == EosKind::kBulkOnly)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 2 (OZ) with EOS = 1 (MBWR). MBWR is a "
            "correlation for the true Lennard-Jones fluid and rides the engine's "
            "own LJ tail; it has no business correcting a mean field built on "
            "whatever potential OZ was handed.");
    // ── the exact MSA (3) ────────────────────────────────────────────────
    //
    // It is the FIRST model here whose distinctive content is an equation of
    // state rather than a kernel, so its refusals run the other way from OZ's.
    // This USED to refuse DCF_model >= 1, on the grounds that outside the core
    // the tail DCF IS -beta u and so the model has no rho-dependent kernel to
    // give.  The premise was false, and only because it never looked inside the
    // core: there c_tail = c_MSA - c_HS is nonzero, rho-dependent, and worth
    // 5-21% of the kernel moment over eta 0.05-0.21.  The refusal is gone; the
    // kernel is MsaExactBulkModel::rda_kernel.
    if (want == BulkKind::kMsaExact && eos_kind() == EosKind::kBulkOnly)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 3 (exact MSA) with EOS = 1 (MBWR). MBWR is a "
            "correlation for the true Lennard-Jones fluid; this model is a "
            "hard-core Yukawa mixture solved exactly, and has its own closed-form "
            "tail free energy. Use EOS = 0 to take it.");
    if ((want == BulkKind::kScozaFmsa || want == BulkKind::kScozaMsaExact)
        && eos_kind() == EosKind::kBulkOnly)
        throw std::runtime_error(
            "ModelSpec: SCOZA has its own tail free energy; EOS = 1 (LJ MBWR) "
            "would combine different pair potentials. Use EOS = 0 or 2.");
    if (want != BulkKind::kOz && oz_closure >= 0)
        throw std::runtime_error(
            "ModelSpec: Closure = " + std::to_string(oz_closure)
            + " with Bulk_model = " + std::to_string(bulk_model)
            + ". A closure is a choice only for the model that SOLVES one "
              "(Bulk_model = 2). The other models state their correlation in "
              "closed form -- there is nothing for a closure to select.");
    if (oz_closure < -1 || oz_closure > 3)
        throw std::runtime_error(
            "ModelSpec: Closure = " + std::to_string(oz_closure)
            + " names none (0 = PY, 1 = HNC, 2 = MSA, 3 = HNCB; omit it for "
              "HNC). HNCB is reference-HNC: HNC corrected by the bridge of a "
              "hard-sphere reference at the same packing, taken here from a PY "
              "solve of the same system with the tail off.");
    if (want == BulkKind::kFmsa && eos_kind() == EosKind::kBulkOnly)
        throw std::runtime_error(
            "ModelSpec: Bulk_model = 1 (FMSA) with EOS = 1 (MBWR). MBWR is a "
            "correlation for the TRUE Lennard-Jones fluid and rides the engine's "
            "own LJ tail; pairing it with FMSA's 2YK fit would correct one "
            "potential's mean field with another potential's equation of state. "
            "The two tails differ by 14-17% in their second moment.");
    return want;
}

int ModelSpec::oz_closure_index() const {
    bulk_kind();                       // validates the pairing and the range
    return oz_closure < 0 ? 1 : oz_closure;   // unspecified -> HNC
}

TailTreatment ModelSpec::tail_treatment() const {
    // The MOUNT first.  A rung is a statement about which parts of the mounted
    // model get used, so if the mount itself is illegal there is nothing for a
    // rung to be a statement about -- and a message naming the weight when the
    // real problem is the model sends the reader to the wrong line.  Ordering
    // the refusals is part of what "one reading of the selectors" has to mean.
    bulk_kind();
    if (eos_route < -1)
        throw std::runtime_error(
            "ModelSpec: EOS_route = " + std::to_string(eos_route)
            + " names no route (-1 = unspecified, 0 = energy, 1 = compressibility).");

    // ── Tail_average means the SAME thing in every cell ─────────────────
    //
    // 0 = the potential's own weight, 1 = delta, 2 = the sphere of radius R_j,
    // 3 = the sphere of radius d_j (the archived prototype's w_cor).
    // Which of the four a given cell can honour differs, but the VALUE does
    // not change meaning, and -1 (unspecified) is what preserves every existing
    // file: it selects each cell's previous default.
    //
    // Two rules, and both are refusals rather than fallbacks:
    // (The old "Tail_average selects no weight" range check lived here.  WeightSpec::Shape is an
    //  enum, so there is no out-of-range value left to catch at this layer.  The refusal did not
    //  vanish -- it MOVED to the place that turns a string into the enum, which is each app's
    //  parser: an unknown `wdashape=` / `--wda-shape` name is an error there, and it can name the
    //  legal spellings, which an integer range check never could.)
    if (tarazona_fmsa() && bulk_kind() != BulkKind::kFmsa)
        throw std::runtime_error(
            "ModelSpec: the packing weight with FMSA's exact coefficients needs the FMSA bulk "
            "model: the coefficients are FMSA's residual c + beta u.  Use the published "
            "hard-sphere coefficients instead, which any model can supply.");
    // (1) kMfBulk_ModelBulk_dBulk has no weighted density AT ALL -- it expands about the bulk
    //     reference -- so there is nothing for a weight to act on.  This is not
    //     an unimplemented combination; there is no object to weight.
    // (1b) The cRDA cells have no local weight either: their weight IS c^(2)
    //      divided by 2 psi', fixed by the uniform limit, and there is no
    //      rhobar field for Tail_average to average -- in either EOS row.
    // ⚠ These two refusals are about the caller HAVING ASKED, not about which weight was named,
    //   which is why they read `weight.specified` and not the shape.  A file that never mentions
    //   the weight must keep working here; one that asks for any weight at all must be refused.
    //   No value of the weight itself can tell those two apart -- that is what the bool is for.
    if (weight.specified && (dcf_model == 3 || dcf_model == 4 || dcf_model == 7))
        throw std::runtime_error(
            "ModelSpec: a weight was asked for with DCF_model = " + std::to_string(dcf_model)
            + (dcf_model == 7 ? " (the strict bulk RDA). That rung expands about the RESERVOIR density and forms "
                                "no weighted density at all, so there is no weight to choose. Omit the weight "
                                "flags."
                              : " (cRDA). That rung has ONE reference "
                                "density and no local weighted density; its weight is -c^(2)/(2 psi'), "
                                "fixed by the uniform limit, so there is nothing to choose. Omit the weight "
                                "flags -- and note that the weight selector has silently decided the rung "
                                "before, which is why this is an error."));
    if (weight.specified && eos_kind() == EosKind::kNone && dcf_model == 1)
        throw std::runtime_error(
            "ModelSpec: a weight was asked for with EOS = 2, DCF_model = 1 "
            "(kMfBulk_ModelBulk_dBulk). That rung expands about the BULK reference density, so it "
            "has no weighted density for a weight to act on -- this is not a missing feature but "
            "a missing object. Omit the weight flags.");
    // (2) The potential's weight is indexed by the PAIR (i,j), so it never
    //     yields one rhobar per species.  Every rung outside the (2,0) cell
    //     feeds rhobar to something scalar -- f_model(rhobar), or
    //     rda_kernel_at(i,j,r,rhobar) -- and cannot take it.
    //
    //     This is the one case where a file that used to be accepted is now
    //     refused, and deliberately so: before, Tail_average = 0 outside (2,0)
    //     meant "not applicable" and silently got the SPHERE.  Under one
    //     consistent reading it asks for the potential weight, which these rungs
    //     cannot supply, so it has to be said out loud rather than honoured as
    //     something else.
    if (weight.shape == WeightSpec::Shape::kPotential
        && !(eos_kind() == EosKind::kNone && dcf_model == 0))
        throw std::runtime_error(
            "ModelSpec: the potential's own weight with EOS = "
            + std::to_string(eos) + ", DCF_model = " + std::to_string(dcf_model)
            + ". That weight is indexed by the PAIR (i,j) and so never gives one "
              "weighted density per species, which is what this rung needs -- it is "
              "the one shape whose species coupling is kPair. It is available only "
              "for EOS = 2, DCF_model = 0, where it IS the mean field. Ask for the "
              "sphere instead, or omit the weight flags, which means the same thing "
              "everywhere except the mean-field cell.");
    // ── one model supplies BOTH halves, and that constrains the pairs ────
    //
    // A BulkModel carries beta_u_tail, rda_kernel AND beta_f_tail together, so
    // EOS and DCF_model do not choose two independent SOURCES -- they choose
    // which parts of ONE mounted model get used.  MBWR lives on the engine's LJ
    // fluid and FMSA's c^(1) lives on the FMSA adapter, and no single model has
    // both.  Asking for the pair silently mounted the FMSA model and used
    // FMSA's free energy while the file said MBWR, which is why this is an
    // error and not a fallback.
    if (eos_route >= 0) {
        if (eos_route > 1)
            throw std::runtime_error(
                "ModelSpec: EOS_route = " + std::to_string(eos_route)
                + " names no route (0 = energy, 1 = compressibility).");
        if (eos_kind() != EosKind::kMicro)
            throw std::runtime_error(
                "ModelSpec: EOS_route = " + std::to_string(eos_route) + " with EOS = "
                + std::to_string(eos) + ". A route is a choice only for an equation of "
                  "state derived from the mounted model's own microscopic content "
                  "(EOS = 0): it selects whether that model's free energy comes from "
                  "the energy route or from integrating its OWN kernel. A bulk-only "
                  "correlation is a fit with no kernel behind it, and the functional's "
                  "own bulk limit is not an added equation of state at all -- neither "
                  "has a route to pick.");
    }
    if (eos_kind() == EosKind::kBulkOnly && dcf_model != 0)
        throw std::runtime_error(
            "ModelSpec: EOS = 1 (MBWR) with DCF_model = " + std::to_string(dcf_model)
            + " has no model behind it. MBWR rides the engine's own LJ fluid, FMSA's "
              "c^(1) rides the FMSA adapter, and one BulkModel supplies the free "
              "energy AND the kernel -- so this pair would mean taking them from two "
              "different models, which nothing here does. Use DCF_model = 0 with "
              "EOS = 1, or EOS = 0 to get FMSA's own free energy alongside its "
              "kernel.");
    if (eos_kind() == EosKind::kNone) {
        switch (dcf_model) {
            case 0:
                // The three family members, told apart by nothing else.
                // ⚠ AN UNASKED-FOR WEIGHT IS THE POTENTIAL HERE, NOT THE SPHERE.  Every other
                //   cell's historical default is the sphere, and WeightSpec's own default value
                //   is the sphere -- but this cell has always defaulted to the potential weight,
                //   and reading the default VALUE here would silently move the mean-field rung
                //   from kMfPotW to kMfWtd.  `specified` is what keeps "the caller said nothing"
                //   distinguishable from "the caller asked for a sphere", which the value cannot.
                if (!weight.specified) return TailTreatment::kMfPotW_NoKernel_NoQuad;
                switch (weight.shape) {
                    case WeightSpec::Shape::kPotential:
                        return TailTreatment::kMfPotW_NoKernel_NoQuad;
                    case WeightSpec::Shape::kDelta:
                        return TailTreatment::kMfDeltaW_NoKernel_NoQuad;
                    default:
                        return TailTreatment::kMfWtd_NoKernel_NoQuad;
                }
            case 1: return TailTreatment::kMfBulk_ModelBulk_dBulk;
            case 2: return TailTreatment::kMfBulk_ModelWtd_dBulk;
            // psi from this functional's own mean-field bulk.
            case 3: return TailTreatment::kMfScCell_ModelScCell_dCell;
            // f and K both at the box average, no root: the strict cell RDA.
            case 4: return TailTreatment::kMfCell_ModelCell_dCell;
            default: break;
        }
    } else {
        // The bulk free energy enters the same way whatever supplies it --
        // through beta_f_tail, hence a residual rung -- so the kMicro and
        // kBulkOnly rows share this branch and differ only in which model is
        // mounted underneath.  For kMicro the route then decides whether that
        // free energy comes from the energy integral or from the model's OWN
        // kernel; the gap between them is the route gap, a property of the
        // closure rather than of the discretisation.
        switch (dcf_model) {
            case 0: return TailTreatment::kModelWtd_Pot_dRho_ResMf;
            case 1: return TailTreatment::kModelWtd_ModelBulk_dBulk_ResBulkQuad;
            // Well posed for the same reason case 1 is: one model, one
            // potential, both halves.  What it needed was not a new source but a
            // baseline that follows the LOCALISED kernel's own blend -- see
            // kModelWtd_ModelWtd_dBulk_ResWtdQuad.
            case 2: return TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad;
            // psi from the mounted model's own free energy.  Not a residual
            // add-on: the self-consistent cell RDA's free energy is N psi(rhohat) as a whole.
            case 3: return TailTreatment::kModelScCell_ModelScCell_dCell;
            case 4: return TailTreatment::kModelCell_ModelCell_dCell;
            // The cRDA's box average replaced by the LOCAL smoothed density --
            // the only place on the reference-density axis that survives an open
            // geometry.  Model f only: the whole point is to keep the model's own
            // route, so there is no mean-field twin in the branch above.
            case 5: return TailTreatment::kModelSmth_ModelSmth_dSmth;
            // case 2 with its quadratic form expanded about ZERO instead of rho_b:
            // equivalently case 5 with the two terms it dropped put back.  rho_b-free.
            case 6: return TailTreatment::kModelWtd_ModelWtd_dRho_ResWtdQuad;
            // the bulk RDA as DEFINED: f and mu from the model at rho_b, no weighted density, no
            // residual.  Not column 1 -- that cell is taken by the residual rung, which evaluates
            // the model's f at rhobar(r).  Model f only, like 5 and 6: the mean-field twin is
            // (EOS 2, DCF 1) already.
            case 7: return TailTreatment::kModelBulk_ModelBulk_dBulk;
            default: break;
        }
    }
    throw std::runtime_error(
        "ModelSpec: DCF_model = " + std::to_string(dcf_model)
        + " selects no kernel (0 = mean field, 1 = FMSA c^(1), 2 = FMSA c^(1) with a "
          "localised reference, 3 = FMSA c^(1) at the self-consistent cell reference density, 4 = f and FMSA c^(1) at "
          "the box average, the strict cRDA; 5 = f and FMSA c^(1) at the LOCAL smoothed density, WdaFluct; 6 = 2 with its quadratic form expanded about zero instead of rho_b; "
          "7 = f, mu and FMSA c^(1) all at the reservoir, the strict bulk RDA).");
}

// ── TableSpec ─────────────────────────────────────────────────────────────

const char* name(TableSpec::Kernel k) {
    switch (k) {
        case TableSpec::Kernel::kLadder:     return "ladder";
        case TableSpec::Kernel::kFiniteRank: return "finite-rank";
        case TableSpec::Kernel::kSeparable:  return "separable";
        case TableSpec::Kernel::kCellExact:  return "cell-exact";
    }
    return "?";
}

namespace {
std::string nodes_or_default(int n) { return n > 0 ? std::to_string(n) : std::string("model-default"); }
std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}
}  // namespace

std::string TableSpec::describe_kernel() const {
    std::string s = name(kernel);
    switch (kernel) {
        case Kernel::kLadder:
            s += std::string(" ") + name(ladder.blend) + ", n_down " + std::to_string(ladder.n_down)
               + ", n_up " + std::to_string(ladder.n_up) + ", eta_max " + fmt("%.4g", ladder.eta_max)
               + (ladder.tensor ? ", TENSOR" : (ladder.follow_path ? ", path follows the profile"
                                                                   : ", path at the reservoir ray"));
            break;
        case Kernel::kFiniteRank:
            s += finite.basis == FiniteRank::Basis::kKeys ? " keys" : " channels";
            s += finite.eps > 0.0 ? ", SVD eps " + fmt("%.1e", finite.eps) : std::string(", exact tables");
            if (finite.per_cell) s += ", per-cell root";
            break;
        case Kernel::kSeparable:
            s += ", " + std::to_string(separable.nodes) + " nodes, top "
               + (separable.top > 0.0 ? fmt("%.4g", separable.top) + " x rho_b"
                                      : std::string("from the ladder's ceiling"));
            break;
        case Kernel::kCellExact:
            break;
    }
    return s;
}

std::vector<std::string> check_table(const ModelSpec& spec, TailTreatment rung, bool fmsa_onefluid) {
    const TableSpec& t = spec.table;
    const ModelSpec::BulkKind mount = spec.bulk_kind();
    const bool fmsa = mount == ModelSpec::BulkKind::kFmsa && !fmsa_onefluid;
    const bool msa = mount == ModelSpec::BulkKind::kMsaExact;
    const bool field = uses_field_kernel(rung);
    const bool cell = uses_cell_scalar(rung);
    const std::string on = std::string(" (this run: rung ") + name(rung) + ", "
                         + (fmsa_onefluid ? "FMSA one-fluid" : fmsa ? "FMSA" : msa ? "exact MSA" : "a model with no "
                            "finite-rank kernel") + " mount)";
    auto refuse = [&](const std::string& why) { throw std::runtime_error("table: " + why + on + "."); };

    // ── (rung, table) and (mount, table): the kernel MODE ──────────────────────────────
    switch (t.kernel) {
        case TableSpec::Kernel::kLadder:
            break;
        case TableSpec::Kernel::kFiniteRank:
            // Replaces the ladder of a rung whose kernel is read at a FIELD.  FMSA's closed form
            // serves every such rung; the exact MSA's (a theta ladder, slit) only the two below.
            if (!field)
                refuse("the finite-rank kernel replaces the ladder of a rung whose kernel is read at "
                       "a weighted density, and this rung has none to replace");
            if (msa && rung != TailTreatment::kMfBulk_ModelWtd_dBulk
                    && rung != TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad)
                refuse("the exact MSA's finite-rank rung exists for kMfBulk_ModelWtd_dBulk and "
                       "kModelWtd_ModelWtd_dBulk_ResWtdQuad only");
            if (!fmsa && !msa)
                refuse("the finite-rank kernel is FMSA's closed form (or the exact MSA's theta "
                       "tables); the mounted model has neither");
            break;
        case TableSpec::Kernel::kSeparable:
            if (!field && !cell)
                refuse("the separable kernel replaces a ladder, and this rung reads none");
            if (!fmsa) refuse("the separable basis is FMSA's");
            break;
        case TableSpec::Kernel::kCellExact:
            if (!cell) refuse("the exact cell kernel is a cRDA rung's (DCF_model 3 or 4)");
            if (!fmsa) refuse("the exact cell kernel is FMSA's finite-rank one");
            break;
    }
    if (t.finite.per_cell && !(t.kernel == TableSpec::Kernel::kFiniteRank && msa))
        refuse("a per-cell root is an option of the exact MSA's finite-rank rung");

    // ── (mount, table): the bulk tables ─────────────────────────────────────────────────
    if (t.fmsa.specified && !fmsa)
        refuse(fmsa_onefluid
                   ? "the FMSA table options shape the MIXTURE free-energy table, which the one-fluid "
                     "model does not read (its own is F(rho*, beta eps), 129 x 17 nodes, clamped at rho* = 0)"
                   : "an FMSA table option was given, and FMSA's table is not mounted");
    if (t.msa.specified && !msa)
        refuse("an exact-MSA table option was given, and the exact MSA's table is not mounted");

    // ── what is inert rather than wrong ─────────────────────────────────────────────────
    std::vector<std::string> notes;
    const bool reads_ladder = (field || cell) && t.kernel == TableSpec::Kernel::kLadder;
    if (t.ladder_specified && !reads_ladder)
        notes.push_back(std::string("ladder options are inert here: ")
                        + (t.kernel != TableSpec::Kernel::kLadder ? "the kernel is not a ladder"
                                                                  : "this rung reads no kernel table"));
    return notes;
}

std::string TableSpec::describe_fmsa() const {
    return "fmsa " + (nodes_or_default(fmsa.nodes)) + " nodes/species, faces "
         + (fmsa.face_clamp ? "clamped" : "NOT clamped (pre-2026-09-30)") + ", box "
         + (fmsa.legacy_box ? std::string("LEGACY [1.5, 6] x rho_b")
                            : "corner eta " + (fmsa.box_eta > 0.0 ? fmt("%.3f", fmsa.box_eta)
                                                                  : std::string("model default")));
}

std::string TableSpec::describe_msa() const {
    return "msa " + nodes_or_default(msa.nodes) + " nodes/axis, top "
         + (msa.scale_max > 0.0 ? fmt("%.4g", msa.scale_max) + " x rho_b" : std::string("model default"))
         + ", faces " + (msa.face_clamp ? "clamped" : "NOT clamped (pre-2026-09-30)") + ", box "
         + (msa.box_eta > 0.0 ? "eta " + fmt("%.3f", msa.box_eta) : std::string("by rho_b x top"))
         + (msa.cache_dir.empty() ? std::string() : ", cache " + msa.cache_dir);
}

}  // namespace cdft
