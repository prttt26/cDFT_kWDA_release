#pragma once
// ProjectedBulkModel -- a mounted BulkModel whose TAIL FREE ENERGY is replaced by a HessianProjection's polynomial f,
// everything else forwarded unchanged (diameters, potential, kernels, tables, box, reservoir densities).
//
// Why: paper request #6 (a), user 2026-11-24.  kWDA (kCompressSmth_ModelAllRho_dSmthSet + wdaexact_n0min) and kWDAfe_Sx
// (kModelSmth_ModelAllRho_dSmthSet, S_*) differ in a mixture by TWO factors: the bulk (kWDA's N0-min Hessian projection
// of K0 against the model's energy-route f_E) and the core channels (kWDA's ray/N0-min construction against kWDAfe's
// compatible projection).  Mounting kWDAfe_Sx on this model keeps its core channels and route-channel shape and makes its
// bulk kWDA's N0-min f -- the control `kWDAfe_SxN0` (NAMING.md §10), which differs from kWDAfe_Sx by the bulk only and
// from kWDA by the core channels only.  A control, not a method.
//
// The projection's f is evaluated wherever asked (it is a polynomial); the box the rung refuses outside of stays the
// inner model's tail-table box, so the control runs on exactly kWDAfe_Sx's domain.  The fourth partials are exact:
// HessianProjection::fourth_along is linear in its direction, and the unit directions give the full tensor.
#include "cdft/bulk_model.hpp"
#include "cdft/hessian_projection.hpp"

#include <memory>

namespace cdft {

class ProjectedBulkModel : public BulkModel {
public:
    /// `inner` must outlive this object; `proj` is owned.  Refuses a projection whose species count differs.
    ProjectedBulkModel(const BulkModel& inner, std::unique_ptr<HessianProjection> proj);
    const HessianProjection& projection() const { return *proj_; }

    // ── the replaced family: the tail free energy and its partials ──
    std::optional<double> beta_f_tail(const double* rho) const override;
    bool beta_f_tail_grad(const double* rho, double* grad) const override;
    bool beta_f_tail_hess(const double* rho, double* hess) const override;
    bool beta_f_tail_third_piece(const double* rho, double* third) const override;
    bool beta_f_tail_fourth_piece(const double* rho, double* fourth) const override;
    bool beta_f_tail_third_join(const double*) const override { return false; }   // one polynomial: no joins
    int tail_ray_breaks(const double*, std::vector<double>& taus) const override { taus.clear(); return 0; }

    // ── forwarded unchanged ──
    int n_species() const override { return in_.n_species(); }
    std::optional<FmtFlavour> hs_reference() const override { return in_.hs_reference(); }
    bool tail_table_box(double* lo, double* hi) const override { return in_.tail_table_box(lo, hi); }
    /// mof widens the box on the inner model itself (it holds that model non-const); the Functional never asks this
    /// object, so it does not forward and the box below always reads the inner model's current one
    bool retune_tail_table(const double*) override { return false; }
    double tail_table_eta_checked() const override { return in_.tail_table_eta_checked(); }
    double rda_kernel(int i, int j, double r) const override { return in_.rda_kernel(i, j, r); }
    double rda_kernel_integral(int i, int j) const override { return in_.rda_kernel_integral(i, j); }
    Readiness prepare_reference_densities(const double* nodes, int n_nodes) const override {
        return in_.prepare_reference_densities(nodes, n_nodes);
    }
    std::optional<double> spinodal_indicator(const double* rho) const override { return in_.spinodal_indicator(rho); }
    bool separable_zero_density() const override { return in_.separable_zero_density(); }
    bool separable_basis(const double* lo, const double* hi, int i, int j,
                         std::vector<SeparableBasisFn>& out) const override {
        return in_.separable_basis(lo, hi, i, j, out);
    }
    bool separable_coefficients(const double* lo, const double* hi, int i, int j, const double* rho,
                                double* out) const override {
        return in_.separable_coefficients(lo, hi, i, j, rho, out);
    }
    double rda_kernel_at(int i, int j, double r, const double* rho) const override {
        return in_.rda_kernel_at(i, j, r, rho);
    }
    std::optional<double> tail_range() const override { return in_.tail_range(); }
    double beta() const override { return in_.beta(); }
    double hs_diameter(int i) const override { return in_.hs_diameter(i); }
    double bulk_density(int i) const override { return in_.bulk_density(i); }
    double beta_u_tail(int i, int j, double r) const override { return in_.beta_u_tail(i, j, r); }
    double beta_u_tail_integral(int i, int j) const override { return in_.beta_u_tail_integral(i, j); }
    std::vector<double> tail_breakpoints(int i, int j) const override { return in_.tail_breakpoints(i, j); }
    std::vector<double> rda_breakpoints(int i, int j) const override { return in_.rda_breakpoints(i, j); }

private:
    const BulkModel& in_;
    std::unique_ptr<HessianProjection> proj_;
};

}  // namespace cdft
