#pragma once
//  cdft::SeparableCoeffTable -- f_m(rho) for every basis function, splined.
//
//  The separable form puts ALL the density dependence of the first-order DCF into 212
//  scalars (for a binary two-Yukawa mixture), against the 784 whole kernel spectra the
//  WDA ladder tabulates.  That is what makes a fine grid affordable: one FMSA solve
//  yields every coefficient at once and costs 0.7 ms, so a 40x40 composition grid is
//  1.1 s and a 200x200 one is 28 s -- built ONCE per temperature, against the ladder's
//  12-45 s at EVERY state point.
//
//  ── the interpolant has to state its own derivatives ────────────────────────
//  `TensorCubicSpline` is used and not something simpler for the reason its own header
//  gives: a rung needs lambda, dlambda and d2lambda, and they must be the derivatives
//  of the thing actually being evaluated, not derivatives of the true function that the
//  interpolant only approximates.  This project has already paid for getting that wrong
//  twice in one day -- the n3 wall's missing second derivative, and the tensor blend's
//  C0 kink putting a ~1e-3 floor under the residual that no solver could go below.
//
//  ── what is NOT solved here ─────────────────────────────────────────────────
//  The composition dimension.  f_m depends on the density VECTOR, so this is a
//  d-dimensional table and its size grows as m^d.  For two species that is nothing; for
//  three it is m^3, and the honest answer at that point is a coarser grid, not a
//  pretence that the problem went away.  What the separable form buys is that the thing
//  being tabulated is a scalar rather than a kernel spectrum -- four orders of magnitude
//  smaller per node -- so the same memory buys a far finer grid.

#include "c1_separable.hpp"
#include "cdft/bulk_model.hpp"
#include "cdft/functional.hpp"
#include "tensor_spline.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace cdft {

/// Positive is the legacy policy. Nonnegative requires the model's explicit
/// zero-density capability; no numerical density floor approximates the node.
enum class SeparableDensityDomain { kPositive, kNonnegative };

class SeparableCoeffTable {
public:
    /// Build over the box [lo, hi] per species with `m` nodes per axis.
    /// Positive policy requires lo > 0; nonnegative policy accepts lo == 0.
    ///
    /// Refuses a model that does not offer the separable form rather than silently
    /// producing an empty table: a caller that got one would build a rung out of
    /// nothing and see a kernel of zero, which looks like a converged empty pore.
    SeparableCoeffTable(const BulkModel& model, const std::vector<int>& m,
                        const std::vector<double>& lo, const std::vector<double>& hi,
                        SeparableDensityDomain domain = SeparableDensityDomain::kPositive);

    int n_species() const { return ns_; }
    std::size_t n_basis(int i, int j) const {
        return basis_[checked_pair(i, j)].size();
    }
    const std::vector<SeparableBasisFn>& basis(int i, int j) const {
        return basis_[checked_pair(i, j)];
    }

    /// f_m at `rho`, with its gradient and Hessian -- the SPLINE's own, in closed form.
    /// `grad` is ns long and `hess` ns*ns, either may be null.
    double eval(int i, int j, std::size_t m, const double* rho,
                double* grad, double* hess) const;

    /// ── ALL coefficients at one point, with one basis evaluation ────────
    ///
    /// This is the form a rung wants: it needs every f_m at the cell's rho-bar, and
    /// they share knots, so the B-spline basis is computed ONCE and each coefficient is
    /// a dot product against it.  Evaluating them one at a time costs 7.77 s per
    /// functional evaluation on a 52^3 grid -- more than the convolutions -- because
    /// the basis is recomputed 212 times for the same point.
    ///
    /// `lam` is n_basis(i,j) long; `dlam` and `d2lam`, if given, are that times ns and
    /// ns*ns.  They are the SPLINE's own derivatives, which is the property a Newton
    /// rung depends on and the one this project has twice paid for losing.
    void eval_all(int i, int j, const double* rho,
                  double* lam, double* dlam, double* d2lam) const;

    /// ── every coefficient of every pair, ONE stencil for the lot ────────
    ///
    /// The four pairs are evaluated at the SAME rho-bar, so computing the B-spline
    /// basis once per pair does it four times over.  The flat layout -- offset(i,j) + m
    /// -- is also exactly what a rung wants, since it carries one weight per table and
    /// each table here is one (pair, basis function).
    ///
    /// `lam` is `size()` long, `dlam` that times ns, `d2lam` that times ns*ns.
    ///
    /// Flat calls clamp the coordinate to the box and return the spline's jet
    /// at that boundary point. Outside, this is not the derivative of the
    /// clamped composite scalar. Queries require finite densities; failures
    /// preserve all caller outputs and the public excursion. Arrays must be
    /// valid, adequately sized and nonoverlapping.
    void eval_flat(const double* rho, double* lam, double* dlam, double* d2lam) const;

    /// The clipped composite scalar and its derivatives on each smooth
    /// region. Strictly clipped axes have zero first and mixed second
    /// derivatives. At a face this returns the inside branch; callers must
    /// check scalar_derivative_order before treating it as an ordinary jet.
    void eval_scalar(const double* rho, double* lam, double* dlam, double* d2lam) const;
    int scalar_derivative_order(const double* rho, const bool* varying = nullptr) const;
    SeparableBoxCoverage box_coverage() const;

    /// Total coefficients over every pair -- the flat length.
    std::size_t size() const { return spline_.size(); }
    /// Where pair (i, j) starts in the flat layout.
    std::size_t offset(int i, int j) const {
        return offset_[checked_pair(i, j)];
    }

    /// Largest normalized excursion of a successful query of any entry kind.
    /// Single/pair calls extrapolate; flat/weight calls return the boundary jet.
    double excursion() const;
    std::size_t bytes() const;

private:
    std::size_t checked_pair(int i, int j) const;
    double query_peak(const double* rho) const;
    void commit_query(const double* rho, double next) const;
    void apply_family(const TensorCubicSpline::Stencil& stencil, std::size_t first,
                      std::size_t count, double* lam, double* dlam, double* d2lam) const;
    int ns_ = 0;
    SeparableDensityDomain domain_ = SeparableDensityDomain::kPositive;
    std::vector<std::vector<SeparableBasisFn>> basis_;   ///< ns*ns lists
    std::vector<TensorCubicSpline> spline_;              ///< ns*ns*M, pair-major
    std::vector<std::size_t> offset_;                    ///< ns*ns, into spline_
    std::vector<bool> independent_axis_;
    mutable std::vector<double> minimum_, maximum_;
    mutable bool observed_ = false;
    /// Worst |query - box| / box-width seen, in axis units.  Mutable because a query
    /// is logically const and this is a diagnostic, not state the answer depends on.
    mutable double clamp_excursion_ = 0.0;
};

}  // namespace cdft

namespace cdft {

/// `SeparableWeights` backed by a `SeparableCoeffTable`.
///
/// The flat order is the table's own -- offset(i, j) + m -- and the tables handed to
/// `Backends::wda_tables` MUST be built from the same enumeration, because the rung
/// pairs weight m with table m by index and nothing else checks it.  The helper below
/// builds both from one loop for exactly that reason.
class SeparableTableWeights : public SeparableWeights {
public:
    explicit SeparableTableWeights(std::shared_ptr<const SeparableCoeffTable> t)
        : tab_(std::move(t)) {}
    std::size_t size() const override { return tab_->size(); }
    void eval(const double* rhobar, double* lam,
              double* dlam, double* d2lam) const override {
        tab_->eval_flat(rhobar, lam, dlam, d2lam);
    }
    double excursion() const override { return tab_->excursion(); }
    void eval_scalar(const double* rho, double* lam, double* dl, double* d2l) const override {
        tab_->eval_scalar(rho, lam, dl, d2l);
    }
    bool has_scalar_faces() const override { return true; }
    int scalar_derivative_order(const double* rho) const override {
        return tab_->scalar_derivative_order(rho);
    }
    int scalar_derivative_order_on_axes(const double* rho, const bool* varying) const override {
        return tab_->scalar_derivative_order(rho, varying);
    }
    SeparableBoxCoverage box_coverage() const override { return tab_->box_coverage(); }

private:
    std::shared_ptr<const SeparableCoeffTable> tab_;
};

/// Build a separable rung's TABLES and WEIGHTS from one enumeration.
///
/// The rung pairs weight m with table m by index and nothing verifies it, so the two
/// must not be built by separate loops that happen to agree today.  This is the only
/// supported way to make them.
///
/// Returns false if the model declines to separate -- which is a legitimate answer and
/// means the caller should build the ladder rung instead, not that anything failed.
bool make_separable_rung(const Grid3D& grid, const FMSA_YK_dp& f,
                         const BulkModel& model, double r_cut,
                         const std::vector<int>& m,
                         const std::vector<double>& lo,
                         const std::vector<double>& hi,
                         std::vector<std::unique_ptr<TailBackend>>& tables,
                         std::unique_ptr<SeparableWeights>& weights,
                         SeparableDensityDomain domain = SeparableDensityDomain::kPositive);

}  // namespace cdft
