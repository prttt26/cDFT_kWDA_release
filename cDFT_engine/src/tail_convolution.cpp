#include "cdft/tail_convolution.hpp"
#include <string>
#include "cdft/radial_poly.hpp"

#include "quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cdft {

// ── TailSpec: what each rung IS, as data (NAMING.md) ───────────────────────
//
// ⚠ No `default:` in the switch.  A new rung then fails to COMPILE here rather
// than silently getting a zero-initialised spec, which is the whole point.
TailSpec spec(TailTreatment rung) {
    using F = FreeEnergySource;
    using K = KernelSource;
    using P = EvalPoint;
    using Q = FluctuationBase;
    using R = ResidualBase;
    switch (rung) {
        // ── one free energy (the moment), three weighted densities ─────────
        // 1/2 Int rho u rho == 1/2 Sum_ij M_ij Int rho_i rhobar_j with
        // rhobar = (u/M) * rho, so kMfPotW_NoKernel_NoQuad is the moment at the POTENTIAL's
        // own weighted density -- not a separate kind of object from the two
        // below it.  There is no explicit quadratic form in any of the three:
        // their non-locality lives in where f is evaluated.
        case TailTreatment::kMfPotW_NoKernel_NoQuad:
            return {F::kMeanFieldMoment, P::kPotentialWeighted, K::kNone, P::kNone, Q::kNone, R::kNone};
        case TailTreatment::kMfDeltaW_NoKernel_NoQuad:
            return {F::kMeanFieldMoment, P::kDeltaWeighted, K::kNone, P::kNone, Q::kNone, R::kNone};
        case TailTreatment::kMfWtd_NoKernel_NoQuad:
            return {F::kMeanFieldMoment, P::kWeighted, K::kNone, P::kNone, Q::kNone, R::kNone};

        // ── the residual family: X + Int[f_model(rhobar) - baseline(rhobar)] ─
        case TailTreatment::kModelWtd_Pot_dRho_ResMf:
            return {F::kModel, P::kWeighted, K::kPotential, P::kNone, Q::kDensity, R::kMeanFieldMoment};
        case TailTreatment::kModelWtd_ModelBulk_dBulk_ResBulkQuad:
            return {F::kModel, P::kWeighted, K::kRdaKernel, P::kBulk, Q::kMinusBulk, R::kBulkQuadUniformValue};
        case TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad:
            return {F::kModel, P::kWeighted, K::kRdaKernel, P::kWeighted, Q::kMinusBulk, R::kWtdQuadUniformValue};
        // The fluctuation vanishes at every uniform state, so the baseline is
        // ZERO -- computed, not chosen -- and the bulk free energy is f_model at
        // EVERY density.  Its quad_on is what separates it from the line above.
        case TailTreatment::kModelSmth_ModelSmth_dSmth:
            return {F::kModel, P::kSmoothed, K::kRdaKernel, P::kSmoothed, Q::kMinusSmoothed, R::kZero};
        // The same rung as two lines up with its expansion point moved from rho_b
        // to ZERO -- equivalently, the fluctuation rung with its two dropped terms
        // restored.  quad_on is the whole difference, and it is in the name.
        case TailTreatment::kModelWtd_ModelWtd_dRho_ResWtdQuad:
            return {F::kModel, P::kWeighted, K::kRdaKernel, P::kWeighted, Q::kDensity, R::kWtdQuadUniformValue};

        // ── f from the MOMENT, kernel from the MODEL: the mismatched pair ───
        // This mismatch is why kMfBulk_ModelBulk_dBulk puts a spurious free energy in vacuum
        // and misses the contact theorem by 30%.  No current name shows it.
        case TailTreatment::kMfBulk_ModelBulk_dBulk:
            return {F::kMeanFieldMoment, P::kBulk, K::kRdaKernel, P::kBulk, Q::kMinusBulk, R::kNone};
        case TailTreatment::kMfBulk_ModelWtd_dBulk:
            return {F::kMeanFieldMoment, P::kBulk, K::kRdaKernel, P::kWeighted, Q::kMinusBulk, R::kNone};

        // ── the cell rungs: f and kernel at the SAME global scalar ──────────
        case TailTreatment::kMfCell_ModelCell_dCell:
            return {F::kMeanFieldMoment, P::kCellAverage, K::kRdaKernel, P::kCellAverage,
                    Q::kMinusCellAverage, R::kNone};
        case TailTreatment::kModelCell_ModelCell_dCell:
            return {F::kModel, P::kCellAverage, K::kRdaKernel, P::kCellAverage,
                    Q::kMinusCellAverage, R::kNone};
        case TailTreatment::kMfScCell_ModelScCell_dCell:
            return {F::kMeanFieldMoment, P::kSelfConsistentCell, K::kRdaKernel, P::kSelfConsistentCell,
                    Q::kMinusCellAverage, R::kNone};
        case TailTreatment::kModelScCell_ModelScCell_dCell:
            return {F::kModel, P::kSelfConsistentCell, K::kRdaKernel, P::kSelfConsistentCell,
                    Q::kMinusCellAverage, R::kNone};

        // ── the two that are not a single-rhobar form at all ────────────────
        // kCompressSmth_ModelAllRho_dSmthSet's f is the kernel's compressibility route and is LOCKED to
        // it; its quadratic part is built on u0 = rho - s AND a set u_p, not on
        // one fluctuation, and its kernel is exact at every uniform density
        // rather than read at one point.
        case TailTreatment::kCompressSmth_ModelAllRho_dSmthSet:
            return {F::kKernelCompressibility, P::kSmoothed, K::kRdaKernel, P::kEveryDensity,
                    Q::kSmoothedSet, R::kNone};
        // the same completion with the model's f at the smoothed density: the route add-on puts
        // m = f_E'' - K(0) into a fixed shape S, so c^(2) stays exact at every uniform density
        case TailTreatment::kModelSmth_ModelAllRho_dSmthSet:
            return {F::kModel, P::kSmoothed, K::kRdaKernel, P::kEveryDensity,
                    Q::kSmoothedSet, R::kNone};
        // Curtin-Ashcroft: Int Sum_l rho_l psi_l(rhobar).  No explicit quadratic
        // form -- the whole non-locality is in the weight, which is why this is
        // the rung where "which weight is better" is even a question.
        case TailTreatment::kRayWtd_NoKernel_NoQuad:
            return {F::kModelRay, P::kWeighted, K::kNone, P::kNone, Q::kNone, R::kNone};

        // ── the definition of the bulk RDA, taken literally ─────────────────
        // f and mu from the MODEL at rho_b, the kernel the model's at rho_b, expanded
        // about rho_b, and nothing weighted: kMfBulk_ModelBulk_dBulk with its mean-field
        // coefficients replaced.  No residual -- there is no rhobar to correct at.
        case TailTreatment::kModelBulk_ModelBulk_dBulk:
            return {F::kModel, P::kBulk, K::kRdaKernel, P::kBulk, Q::kMinusBulk, R::kNone};

        // feWDA2: kModelWtd_Pot_dRho_ResMf with its add-on split into a kappa channel at W(R) (with the radius
        // derivative) and an m channel at W(d) -- the f point is the only axis that changes
        case TailTreatment::kModelWtd2_Pot_dRho_ResMf:
            return {F::kModel, P::kWeightedTwoChannel, K::kPotential, P::kNone, Q::kDensity, R::kMeanFieldMoment};
    }
    return {};   // unreachable; the switch above is exhaustive by design
}

// ⚠ A new enumerator stops the build in spec() just above (its switch has no default).
// Add it HERE in the same edit, in enumerator order -- TS-5 fails otherwise.
const std::vector<TailTreatment>& all_tail_treatments() {
    using T = TailTreatment;
    static const std::vector<T> all = {
        T::kMfPotW_NoKernel_NoQuad,
        T::kMfDeltaW_NoKernel_NoQuad,
        T::kMfBulk_ModelBulk_dBulk,
        T::kMfWtd_NoKernel_NoQuad,
        T::kModelWtd_Pot_dRho_ResMf,
        T::kModelWtd_ModelBulk_dBulk_ResBulkQuad,
        T::kMfBulk_ModelWtd_dBulk,
        T::kModelWtd_ModelWtd_dBulk_ResWtdQuad,
        T::kMfScCell_ModelScCell_dCell,
        T::kModelScCell_ModelScCell_dCell,
        T::kMfCell_ModelCell_dCell,
        T::kModelCell_ModelCell_dCell,
        T::kModelSmth_ModelSmth_dSmth,
        T::kModelWtd_ModelWtd_dRho_ResWtdQuad,
        T::kCompressSmth_ModelAllRho_dSmthSet,
        T::kRayWtd_NoKernel_NoQuad,
        T::kModelBulk_ModelBulk_dBulk,
        T::kModelSmth_ModelAllRho_dSmthSet,
        T::kModelWtd2_Pot_dRho_ResMf};
    return all;
}

std::string canonical_name(const TailSpec& s) {
    auto point = [](EvalPoint p) -> const char* {
        switch (p) {
            case EvalPoint::kNone:               return "";
            case EvalPoint::kPotentialWeighted:  return "PotW";
            case EvalPoint::kDeltaWeighted:      return "DeltaW";
            case EvalPoint::kWeighted:           return "Wtd";
            case EvalPoint::kBulk:               return "Bulk";
            case EvalPoint::kCellAverage:        return "Cell";
            case EvalPoint::kSelfConsistentCell: return "ScCell";
            case EvalPoint::kSmoothed:           return "Smth";
            case EvalPoint::kEveryDensity:       return "AllRho";
            case EvalPoint::kWeightedTwoChannel: return "Wtd2";
        }
        return "?";
    };
    std::string n = "k";
    switch (s.f_from) {
        case FreeEnergySource::kNone:                  n += "NoF"; break;
        case FreeEnergySource::kMeanFieldMoment:       n += "Mf"; break;
        case FreeEnergySource::kModel:                 n += "Model"; break;
        case FreeEnergySource::kKernelCompressibility: n += "Compress"; break;
        case FreeEnergySource::kModelRay:              n += "Ray"; break;
    }
    n += point(s.f_at);
    n += "_";
    switch (s.c2_from) {
        case KernelSource::kNone:      n += "NoKernel"; break;
        case KernelSource::kPotential: n += "Pot"; break;
        case KernelSource::kRdaKernel: n += "Model"; break;
    }
    n += point(s.c2_at);
    n += "_";
    switch (s.quad_on) {
        case FluctuationBase::kNone:             n += "NoQuad"; break;
        case FluctuationBase::kDensity:          n += "dRho"; break;
        case FluctuationBase::kMinusBulk:        n += "dBulk"; break;
        case FluctuationBase::kMinusCellAverage: n += "dCell"; break;
        case FluctuationBase::kMinusSmoothed:    n += "dSmth"; break;
        case FluctuationBase::kSmoothedSet:      n += "dSmthSet"; break;
    }
    switch (s.res_vs) {
        case ResidualBase::kNone:
        case ResidualBase::kZero:               break;   // nothing is being corrected
        case ResidualBase::kMeanFieldMoment:    n += "_ResMf"; break;
        case ResidualBase::kBulkQuadUniformValue:   n += "_ResBulkQuad"; break;
        case ResidualBase::kWtdQuadUniformValue: n += "_ResWtdQuad"; break;
    }
    return n;
}

const char* name(WdaBlend b) {
    switch (b) {
        case WdaBlend::kLinear:  return "linear";
        case WdaBlend::kHermite: return "hermite";
        case WdaBlend::kSpline:  return "spline";
    }
    return "?";
}

const char* name(TailTreatment rung) {
    switch (rung) {
        case TailTreatment::kMfPotW_NoKernel_NoQuad:         return "kMfPotW_NoKernel_NoQuad";
        case TailTreatment::kMfDeltaW_NoKernel_NoQuad:      return "kMfDeltaW_NoKernel_NoQuad";
        case TailTreatment::kMfBulk_ModelBulk_dBulk:               return "kMfBulk_ModelBulk_dBulk";
        case TailTreatment::kMfWtd_NoKernel_NoQuad:     return "kMfWtd_NoKernel_NoQuad";
        case TailTreatment::kModelWtd_Pot_dRho_ResMf:       return "kModelWtd_Pot_dRho_ResMf";
        case TailTreatment::kModelWtd_ModelBulk_dBulk_ResBulkQuad:       return "kModelWtd_ModelBulk_dBulk_ResBulkQuad";
        case TailTreatment::kMfBulk_ModelWtd_dBulk:         return "kMfBulk_ModelWtd_dBulk";
        case TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad: return "kModelWtd_ModelWtd_dBulk_ResWtdQuad";
        case TailTreatment::kMfScCell_ModelScCell_dCell:  return "kMfScCell_ModelScCell_dCell";
        case TailTreatment::kModelScCell_ModelScCell_dCell:      return "kModelScCell_ModelScCell_dCell";
        case TailTreatment::kMfCell_ModelCell_dCell: return "kMfCell_ModelCell_dCell";
        case TailTreatment::kModelCell_ModelCell_dCell:     return "kModelCell_ModelCell_dCell";
        case TailTreatment::kModelSmth_ModelSmth_dSmth:         return "kModelSmth_ModelSmth_dSmth";
        case TailTreatment::kModelWtd_ModelWtd_dRho_ResWtdQuad: return "kModelWtd_ModelWtd_dRho_ResWtdQuad";
        case TailTreatment::kCompressSmth_ModelAllRho_dSmthSet:          return "kCompressSmth_ModelAllRho_dSmthSet";
        case TailTreatment::kModelSmth_ModelAllRho_dSmthSet:             return "kModelSmth_ModelAllRho_dSmthSet";
        case TailTreatment::kRayWtd_NoKernel_NoQuad:             return "kRayWtd_NoKernel_NoQuad";
        case TailTreatment::kModelBulk_ModelBulk_dBulk:          return "kModelBulk_ModelBulk_dBulk";
        case TailTreatment::kModelWtd2_Pot_dRho_ResMf:           return "kModelWtd2_Pot_dRho_ResMf";
    }
    return "?";
}

const char* name(TailWeight w) {
    switch (w) {
        case TailWeight::kDelta:          return "kDelta";
        case TailWeight::kSphere:         return "kSphere (w-n3)";
        case TailWeight::kSphereDiameter: return "kSphereDiameter (w-d)";
        case TailWeight::kTarazona:       return "kTarazona";
        case TailWeight::kStretched:      return "kStretched (exp(-(k sigma)^p))";
        case TailWeight::kTarazonaMatrix: return "kTarazonaMatrix";
    }
    return "?";
}

namespace {
/// The one place the kernel choice is read.  Everything else -- the cell
/// integrals, the breakpoints, the moment -- is identical for both.
inline double kernel_of(const BulkModel& m, KernelSource src, int i, int j, double r,
                        const std::vector<double>& rho_ref) {
    return src == KernelSource::kPotential ? m.beta_u_tail(i, j, r)
                                           : m.rda_kernel_at(i, j, r, rho_ref.data());
}
}  // namespace
namespace {

constexpr double kPi = 3.14159265358979323846;


}  // namespace

TailConvolution::TailConvolution(const Grid1DPlanar& grid, const BulkModel& model,
                             double r_cut, KernelSource source,
                             std::vector<double> rho_ref)
    : grid_(&grid), model_(&model), r_cut_(r_cut),
      source_(source), rho_ref_(std::move(rho_ref)), ns_(model.n_species()) {
    if (rho_ref_.empty()) {
        rho_ref_.assign(static_cast<std::size_t>(ns_), 0.0);
        for (int i = 0; i < ns_; ++i) rho_ref_[static_cast<std::size_t>(i)] =
            model.bulk_density(i);
    }
    if (!(r_cut > 0.0))
        throw std::invalid_argument("TailConvolution: r_cut must be > 0");

    const double h = grid.dz();
    half_ = static_cast<int>(std::floor(r_cut / h + 0.5)) + 1;

    K_.assign(static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_)
                  * static_cast<std::size_t>(2 * half_ + 1), 0.0);
    moment_.assign(static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_), 0.0);

    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            std::vector<double> cuts = source == KernelSource::kRdaKernel
                ? model.rda_breakpoints(i, j) : model.tail_breakpoints(i, j);
            cuts.push_back(r_cut_);

            // Int_lo^hi ubar(s) ds, for 0 <= lo < hi.  Swapping the order of
            // integration collapses the double integral to a single one:
            //
            //   Int_lo^hi ds 2pi Int_{s}^{rc} r u(r) dr
            //     = 2pi Int_lo^rc r u(r) * |{s in [lo,hi] : s < r}| dr
            //     = 2pi [ Int_lo^hi r u(r)(r - lo) dr
            //             + (hi - lo) Int_hi^rc r u(r) dr ]
            //
            // One quadrature level instead of two, and no cancellation.
            // Sweep from the far end inward, accumulating the outer integral
            // Q(x) = Int_x^rc r u dr as a running total.  Every quadrature is
            // then over ONE cell width; evaluating Q(hi) from scratch per cell
            // would mean a single panel spanning up to 40 sigma, which is
            // hopeless for an r^-5 integrand (it cost 2.6e-3 on the moment).
            double m = 0.0;
            double Q = 0.0;                       // Int_{hi_{d+1}}^{rc} r u dr
            double x_hi = r_cut_;                 // lower limit already covered
            for (int d = half_; d >= 0; --d) {
                const double lo = (d == 0) ? 0.0 : (d - 0.5) * h;
                const double hi = std::min((d + 0.5) * h, r_cut_);
                if (!(hi > lo)) continue;

                // extend Q down to `hi`
                if (x_hi > hi) {
                    Q += quad::gl_cut([&](double r) { return r * kernel_of(model, source, i, j, r, rho_ref_); },
                                hi, x_hi, cuts, 20);
                    x_hi = hi;
                }
                const double inner = quad::gl_cut(
                    [&](double r) { return r * kernel_of(model, source, i, j, r, rho_ref_) * (r - lo); },
                    lo, hi, cuts, 20);
                const double Jd = 2.0 * kPi * (inner + (hi - lo) * Q);

                // ubar is EVEN, so the cell at -d mirrors the one at +d, and the
                // central cell is twice its positive half.
                const double v = (d == 0) ? 2.0 * Jd : Jd;
                K_[slot(i, j, d)] = v;
                if (d > 0) K_[slot(i, j, -d)] = v;
                m += (d == 0) ? v : 2.0 * v;
            }
            moment_[static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_)
                  + static_cast<std::size_t>(j)] = m;
        }
    compute_extent_();
}

void TailConvolution::compute_extent_() {
    nz_lo_.assign(static_cast<std::size_t>(ns_) * ns_, 1);
    nz_hi_.assign(static_cast<std::size_t>(ns_) * ns_, 0);
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            int lo = half_ + 1, hi = -half_ - 1;
            for (int d = -half_; d <= half_; ++d)
                if (K_[slot(i, j, d)] != 0.0) {
                    lo = std::min(lo, d);
                    hi = std::max(hi, d);
                }
            nz_lo_[static_cast<std::size_t>(i) * ns_ + j] = lo;
            nz_hi_[static_cast<std::size_t>(i) * ns_ + j] = hi;
        }
}

TailConvolution::TailConvolution(const Grid1DPlanar& grid, int n_species, double r_cut, int half,
                                 std::vector<double> K, std::vector<double> moment)
    : grid_(&grid), model_(nullptr), r_cut_(r_cut), ns_(n_species), half_(half),
      K_(std::move(K)), moment_(std::move(moment)) {
    const std::size_t want = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_)
                           * static_cast<std::size_t>(2 * half_ + 1);
    if (K_.size() != want || moment_.size() != static_cast<std::size_t>(ns_ * ns_))
        throw std::invalid_argument("TailConvolution: stencil or moment has the wrong size");
    compute_extent_();
}

std::size_t TailConvolution::slot(int i, int j, int d) const {
    return (static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_)
          + static_cast<std::size_t>(j))
             * static_cast<std::size_t>(2 * half_ + 1)
         + static_cast<std::size_t>(d + half_);
}

double TailConvolution::kernel(int i, int j, int d) const {
    if (d < -half_ || d > half_) return 0.0;
    return K_[slot(i, j, d)];
}

double TailConvolution::ubar(int i, int j, double s) const {
    if (!model_)
        throw std::logic_error("TailConvolution::ubar: this stencil was supplied, not built from a model");
    const double a = std::fabs(s);
    if (a >= r_cut_) return 0.0;
    std::vector<double> cuts = source_ == KernelSource::kRdaKernel
        ? model_->rda_breakpoints(i, j) : model_->tail_breakpoints(i, j);
    cuts.push_back(r_cut_);
    // Panelled: a single rule over a range spanning tens of sigma cannot
    // resolve an r^-5 integrand.
    const int panels = std::max(1, static_cast<int>((r_cut_ - a) / 0.25) + 1);
    double tot = 0.0;
    for (int p = 0; p < panels; ++p)
        tot += quad::gl_cut([&](double r) { return r * kernel_of(*model_, source_, i, j, r, rho_ref_); },
                      a + (r_cut_ - a) * p / panels,
                      a + (r_cut_ - a) * (p + 1) / panels, cuts, 24);
    return 2.0 * kPi * tot;
}

void TailConvolution::convolve(const Field& rho, const Boundary& outside,
                               Field& psi) const {
    const int nc = grid_->n();
    if (outside.kind == Boundary::Kind::kFixedExterior
        && (static_cast<int>(outside.lo.size()) != ns_
            || static_cast<int>(outside.hi.size()) != ns_))
        throw std::invalid_argument("TailConvolution: Boundary must have n_species entries");
    const bool periodic = outside.kind == Boundary::Kind::kPeriodic;

    // Size the output rather than requiring the caller to have done it.  This
    // used to write straight into `psi`, so passing a default-constructed Field
    // -- the natural thing, and what TailConvolution3D::convolve accepts --
    // was a SEGFAULT rather than an error.  Two backends with the same
    // operator must not differ on whether the output is an out-parameter or an
    // in-out one.
    if (psi.size() != rho.size()) psi.assign(rho.size(), 0.0);

    std::fill(psi.begin(), psi.end(), 0.0);
    // Only the non-zero span of each pair's stencil is visited, and a cell whose whole span lies
    // inside the box reads the density directly with no exterior or wrap test.  The terms are the
    // same and are added in the same order (the skipped entries are exact zeros), so the result is
    // the same number; the finite-rank in-core tables, which reach R_ij of an r_cut-wide stencil,
    // cost a fraction of what they did.
    for (int i = 0; i < ns_; ++i)
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            for (int j = 0; j < ns_; ++j) {
                const int lo = nz_lo_[static_cast<std::size_t>(i) * ns_ + j];
                const int hi = nz_hi_[static_cast<std::size_t>(i) * ns_ + j];
                if (lo > hi) continue;
                const double* Kc = K_.data() + slot(i, j, 0);   // Kc[d], d in [-half, half]
                if (k - hi >= 0 && k - lo < nc) {
                    const double* rj = rho.data() + grid_->index(0, j);
                    for (int d = lo; d <= hi; ++d) {
                        const double kk = Kc[d];
                        if (kk == 0.0) continue;
                        acc += kk * rj[k - d];
                    }
                    continue;
                }
                const double out_lo = periodic ? 0.0 : outside.lo[static_cast<std::size_t>(j)];
                const double out_hi = periodic ? 0.0 : outside.hi[static_cast<std::size_t>(j)];
                for (int d = lo; d <= hi; ++d) {
                    const double kk = Kc[d];
                    if (kk == 0.0) continue;
                    const int m0 = k - d;
                    const int m = periodic ? wrap_index(m0, nc) : m0;
                    const double r = (m < 0) ? out_lo
                                   : (m >= nc) ? out_hi
                                               : rho[grid_->index(m, j)];
                    acc += kk * r;
                }
            }
            psi[grid_->index(k, i)] = acc;
        }
}

std::vector<std::unique_ptr<TailBackend>> tarazona_weight_stencils_1d(
    const Grid1DPlanar& grid, const std::vector<double>& diameters) {
    const int nsp = static_cast<int>(diameters.size());
    std::vector<std::unique_ptr<TailBackend>> out;
    for (int mo = 0; mo < 3; ++mo) {
        std::vector<std::vector<double>> Ks(static_cast<std::size_t>(nsp));
        std::vector<int> halves(static_cast<std::size_t>(nsp));
        std::vector<double> moms(static_cast<std::size_t>(nsp));
        int hmax = 0;
        double rmax = 0.0;
        for (int i = 0; i < nsp; ++i) {
            const auto P = tarazona_weight_pieces(mo, diameters[static_cast<std::size_t>(i)]);
            poly_pieces_stencil_1d(P, grid.dz(), halves[static_cast<std::size_t>(i)],
                                   Ks[static_cast<std::size_t>(i)], moms[static_cast<std::size_t>(i)]);
            hmax = std::max(hmax, halves[static_cast<std::size_t>(i)]);
            rmax = std::max(rmax, poly_pieces_range(P));
        }
        // padded to one half-width so a single TailConvolution carries every species
        const std::size_t w = static_cast<std::size_t>(2 * hmax + 1);
        std::vector<double> K(static_cast<std::size_t>(nsp * nsp) * w, 0.0),
                            mom(static_cast<std::size_t>(nsp * nsp), 0.0);
        for (int i = 0; i < nsp; ++i) {
            const std::size_t base = (static_cast<std::size_t>(i) * nsp + i) * w;
            const int h = halves[static_cast<std::size_t>(i)];
            for (int d = -h; d <= h; ++d)
                K[base + static_cast<std::size_t>(d + hmax)] =
                    Ks[static_cast<std::size_t>(i)][static_cast<std::size_t>(d + h)];
            mom[static_cast<std::size_t>(i) * nsp + i] = moms[static_cast<std::size_t>(i)];
        }
        out.push_back(std::make_unique<TailConvolution>(grid, nsp, rmax, hmax, std::move(K), std::move(mom)));
    }
    return out;
}

}  // namespace cdft
