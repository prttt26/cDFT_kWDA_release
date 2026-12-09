#pragma once
//  cdft::FmsaOneFluidBulkModel -- FMSA's PURE-fluid equation of state, reached by
//  a mixture through the van der Waals one-fluid rule.
//
//  ── what it is for ───────────────────────────────────────────────────────
//  The archived fe-WDA route (`LjOutMsaTail` with MBWR) and the current one
//  (`FmsaBulkModel`) differ in two things at once: the equation-of-state family
//  and the mixture treatment -- MBWR is a pure-fluid correlation reached through
//  a one-fluid rule, FMSA carries a true mixture free energy.  This model is the
//  missing arm: FMSA's equation of state under MBWR's mixture treatment.  Against
//  `FmsaBulkModel` it differs by the mixing rule alone; against the MBWR route it
//  shares the mixing rule and differs by everything that comes with the family.
//
//  ── the rule, and it is `LjOutMsaTail::one_fluid` on purpose ─────────────
//
//      sigma_x^3 = Sum_ij x_i x_j sigma_ij^3
//      eps_x     = Sum_ij x_i x_j sigma_ij^3 eps_ij / sigma_x^3
//
//  with sigma_ij and eps_ij READ OFF the mounted FMSA mixture (`sig_mix`,
//  `eps_mix`: Lorentz-Berthelot), so the one fluid is built from the same cross
//  parameters the true mixture uses and the two cannot differ by a combining
//  rule.  The mixture at partial densities rho is then the pure fluid at
//
//      rho* = N sigma_x^3,   beta eps_x,   N = Sum rho_i
//
//  ── what "equivalent pure fluid" covers: the WHOLE excess ────────────────
//  HardSpheres::kOneFluid (the default) mirrors the MBWR route exactly: the one
//  fluid supplies the hard-sphere part too, at ITS OWN Barker-Henderson diameter
//  d_x = sigma_x * delta(beta eps_x) -- not at a mixture of the d_i -- and the
//  mixture's FMT bulk free energy, which the functional supplies itself, is taken
//  back off:
//
//      beta_f_tail = N [ a_HS(eta_x) + a_tail(rho*, beta eps_x) ] - Phi_FMT(rho; {d_i})
//
//  so the functional's bulk limit IS the pure fluid's equation of state.
//  HardSpheres::kMixture replaces only the tail (beta_f_tail = N a_tail) and
//  leaves the hard spheres the mixture's; the pair of them splits the one-fluid
//  step into its hard-sphere half and its tail half.
//
//  ── everything else is the mixture model's, unchanged ────────────────────
//  hs_diameter(i), beta_u_tail(i,j,r) and its moment are delegated to an
//  `FmsaBulkModel` built on the same FMSA object.  The FMT weights and the
//  mean-field kernel of a functional driven by this model are therefore those of
//  one driven by `FmsaBulkModel`, and a difference between the two runs is a
//  difference in beta_f_tail and in nothing else.
//
//  NOT delegated: the RDA kernel.  A one-fluid free energy next to a true-mixture
//  c^(2) would be two mixture treatments in one functional, so this model keeps
//  the seam's default (the kernel is the potential) and the apps mount it on the
//  fe-WDA rung only.
//
//  ── the table: two-dimensional whatever the number of species ────────────
//  In reduced units the pure fluid's tail free energy density is one function,
//
//      beta f_tail sigma^3 = F(rho*, beta eps),
//
//  tabulated once on a (rho*, beta eps) box by the same `TensorCubicSpline` the
//  mixture table uses.  Composition enters only through (rho*, beta eps_x), so the
//  gradient and the Hessian with respect to the partial densities are the
//  spline's own derivatives carried through that map by the chain rule -- exact
//  derivatives of the value served, with no differencing in temperature.  (FMSA
//  has no analytic d/dT; differencing it per call is the ~1e-9 gradient floor
//  `LjMbwr::dT_beta_a_ex` exists to avoid.)
//
//  The second axis is beta eps and not T*: F is close to a quadratic in beta eps
//  at fixed density (first- plus second-order perturbation, with a slowly moving
//  diameter), where in T* it is a hyperbola.  A physical composition can only
//  reach beta eps_x between the smallest and the largest pair value, so the
//  axis is that interval plus a margin and is never left by a real mixture.
//
//  The face rho* = 0 is clamped to zero slope: F is O(rho*^2) for every
//  temperature, and a not-a-knot face would leave beta mu_ex(rho -> 0) at a
//  temperature-dependent constant (see FmsaBulkModel::set_face_clamp).  Unlike
//  the mixture table's faces this one needs no measured slope data -- the whole
//  face is the empty fluid.
//
//  No box is reported through `tail_table_box`.  That interface is a box in the
//  PARTIAL densities, and this table's edge is a total reduced density: a
//  CO2-rich cell and a CH4-rich cell at the same rho* sit at the same place in
//  it.  `peak_rho_star()` and `table_rho_star_max()` are the report instead, and
//  the apps print them.

#include "fmsa_bulk_model.hpp"
#include "tensor_spline.hpp"

#include <optional>
#include <vector>

namespace cdft {

class FmsaOneFluidBulkModel : public BulkModel {
public:
    /// Which hard spheres the one fluid's free energy is built on.
    enum class HardSpheres {
        kOneFluid,  ///< the pure fluid's own, at d_x: the whole excess is one-fluid (MBWR's convention)
        kMixture,   ///< the mixture's: only the tail is one-fluid
    };

    /// `mixture` is the FMSA object a `FmsaBulkModel` would be built on.  It must
    /// be LJ-parameterised with the model's own two-Yukawa map and its own
    /// Barker-Henderson diameters: a pinned diameter or a hand-given Yukawa set
    /// has no reduced form F(rho*, beta eps) to tabulate, and is refused.
    explicit FmsaOneFluidBulkModel(FMSA_YK_dp mixture,
                                   TailInside inside = TailInside::kZero,
                                   HardSpheres hard_spheres = HardSpheres::kOneFluid);

    HardSpheres hard_spheres() const { return hs_; }

    /// The same switch as `FmsaBulkModel::set_tail_core`, applied to the pure
    /// fluid: whether the energy route keeps the LJ shell patch.
    void set_tail_core(TailCore c) { core_ = c; table_done_ = false; }
    TailCore tail_core() const { return core_; }

    /// Nodes along rho* and along beta eps.  Default 129 x 17.
    ///
    /// The pure fluid is one cheap solve per node whatever the number of species
    /// (the default table builds in 0.06 s), so the density axis is simply made
    /// fine enough not to matter.  Measured on CH4/CO2 at 313 K, served against
    /// direct, worst over eta < 0.45 and three compositions (the error is in the
    /// density axis alone: 9, 17 and 33 nodes in beta eps give the same figures):
    ///
    ///     nodes in rho*      49        97        129       193
    ///     f / N,   kT      9.6e-06   1.2e-06   4.4e-07   1.5e-07
    ///     mu_tail, kT      1.4e-05   1.7e-06   7.5e-07   2.4e-07
    ///
    /// against 2.3e-04 kT in mu for the mixture table at its default 17 nodes per
    /// species (fmsa_bulk_model.hpp).  So in a comparison of the two models the
    /// MIXTURE table is the larger numerical term by two orders, and that is the
    /// one to refine when a difference between them is small.
    void set_table_nodes(int n_rho, int n_beta);

    /// The packing fraction the table reaches at its densest corner (largest
    /// rho*, lowest temperature).  Default 0.60.
    void set_table_eta(double eta);

    // ── the seam: the mixture's, except the free energy ──────────────────
    int n_species() const override { return mix_.n_species(); }
    std::optional<FmtFlavour> hs_reference() const override { return mix_.hs_reference(); }
    double beta() const override { return mix_.beta(); }
    double hs_diameter(int i) const override { return mix_.hs_diameter(i); }
    double bulk_density(int i) const override { return mix_.bulk_density(i); }
    double beta_u_tail(int i, int j, double r) const override { return mix_.beta_u_tail(i, j, r); }
    double beta_u_tail_integral(int i, int j) const override {
        return mix_.beta_u_tail_integral(i, j);
    }
    std::vector<double> tail_breakpoints(int i, int j) const override {
        return mix_.tail_breakpoints(i, j);
    }

    std::optional<double> beta_f_tail(const double* rho) const override;
    bool beta_f_tail_grad(const double* rho, double* grad) const override;
    bool beta_f_tail_hess(const double* rho, double* hess) const override;

    // ── exposed so a test checks the rule and not a restatement of it ────
    struct OneFluid {
        double sigma3 = 0.0;    ///< sigma_x^3
        double beta_eps = 0.0;  ///< beta eps_x = 1 / T*_x
        double rho_star = 0.0;  ///< N sigma_x^3
        double eta = 0.0;       ///< (pi/6) rho* (d_x / sigma_x)^3
    };
    OneFluid one_fluid(const double* rho) const;

    /// `beta_f_tail` with the table BYPASSED: the pure FMSA fluid solved at this
    /// composition's own (rho*, beta eps_x), and the diameter taken from the
    /// model's rule rather than from its spline.
    double tail_free_energy_direct(const double* rho) const;

    /// Worst |table - direct| of the reduced tail free energy over the cell
    /// centres, divided by the largest |F| on the table (scale-relative, as
    /// FmsaBulkModel::measure_table_error).
    double measure_table_error() const;

    /// The table's extent, and the largest rho* a served value/derivative query
    /// has asked for. Direct-energy and one-fluid-map diagnostics leave the
    /// lifetime peak unchanged, as do configuration changes and failed builds. A
    /// peak past the top means the end cell's cubic was continued.
    double table_rho_star_max() const { build_table(); return u_max_; }
    double table_beta_eps_lo() const { build_table(); return b_lo_; }
    double table_beta_eps_hi() const { build_table(); return b_hi_; }
    double peak_rho_star() const { return peak_u_; }

    /// The mixture model this one shares its diameters and potential with.
    const FmsaBulkModel& mixture() const { return mix_; }

    /// Build the current requested configuration. Publish the two splines and
    /// their bounds only on success; after an exception a later call retries.
    void build_table() const;

private:
    /// Value, and when the pointers are non-null the gradient and the Hessian
    /// (row-major, symmetric) with respect to the partial densities.
    double eval(const double* rho, double* grad, double* hess) const;

    /// The pure fluid's reduced tail free energy density at (rho*, beta eps), direct.
    double reduced_tail_direct(double rho_star, double beta_eps) const;

    FmsaBulkModel mix_;
    HardSpheres hs_;
    TailCore core_ = TailCore::kLjShell;

    int ns_ = 0;
    std::vector<double> a_;   ///< sigma_ij^3, row-major
    std::vector<double> c_;   ///< sigma_ij^3 * beta eps_ij

    int n_u_ = 129, n_b_ = 17;
    double eta_table_ = 0.60;

    mutable bool table_done_ = false;
    mutable double u_max_ = 0.0, b_lo_ = 0.0, b_hi_ = 0.0;
    mutable TensorCubicSpline table_;   ///< F(rho*, beta eps)
    mutable TensorCubicSpline delta_;   ///< d_BH / sigma as a function of beta eps
    mutable double peak_u_ = 0.0;
};

}  // namespace cdft
