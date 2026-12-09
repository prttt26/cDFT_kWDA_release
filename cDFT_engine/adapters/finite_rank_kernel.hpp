#pragma once
//  cdft::FiniteRank* -- the kMfBulk_ModelWtd_dBulk rung with FMSA's density dependence in CLOSED FORM.
//
//      K_ij(r; rhobar) = -c1_ij(r; rhobar) = Sum_p g_p(rhobar) (-H_p^{ij}(r))  +  beta u_ij(r)
//
//  (`fmsa_frk::FiniteRankC1`).  Each key p is one TailBackend holding the fixed spectrum
//  -Hhat_p (an ns x ns matrix, compact support R_ij, so no r_cut truncation), plus one
//  exterior table beta u on (R_ij, r_cut) with weight 1.  The weights are g_p evaluated at
//  each cell's own rhobar, with the jet's gradient and Hessian -- so the rung is exact in
//  both r and rho: no ladder, no spline, no box, no clamp.
//
//  ── against the rungs it replaces ────────────────────────────────────────
//  * the ladder tabulates whole kernels at a few reference densities and blends them
//    (Hermite / spline in total density, or a tensor per species);
//  * the `--separable` rung (separable_kernel.hpp / separable_coeffs.hpp) splines numerical
//    per-pair basis coefficients over a density box.
//  Here the tables are fewer (pure 2YK: 10 keys + exterior) and the coefficients need no
//  table at all.  Conventions follow TailConvolution3D exactly: SIGN (stores minus the DCF),
//  the cell FORM FACTOR sinc(k dx/2) sinc(k dy/2) sinc(k dz/2), storage by |k| CLASS, and
//  the moment is the k = 0 closed form.
//
//  ── mixtures: one table per TRANSPOSE GROUP (Basis::kKeys) ──────────────
//  The rung's adjoint needs every table's kernel matrix symmetric.  A single key is not (T2[AB]
//  fills row A, T3[BA] column A), but every key has a partner whose matrix is its transpose and
//  whose scalar is the same function of the density (fmsa_frk::FiniteRankC1::transpose_partner,
//  gated as FR-H to 1e-15), so key + partner IS symmetric.  Tables are therefore groups: the sum
//  of a key and its partner (or a self-partnered key alone), weighted by their common g.  A pure
//  fluid's keys are all self-partnered, so nothing changes there.
//
//  ── the rank-law channels (fmsa_frk::Basis::kChannels) ──────────────────
//  The same kernel on the analytic channels of the rank law: per rate group of the Yukawa poles,
//  2 rank K~ + 3 tables (a linear s_B and s_G channel per eigen-direction of the group's amplitude
//  matrix, three quadratic channels shared by the directions), every one symmetric by itself.  Exact,
//  not an epsilon: the weights are closed forms of a 2x2 solve.  Tables (with the exterior)
//  Sum_groups (2 rank K~ + 3) + 1 against the keys' transpose groups -- a shared-rate Berthelot
//  mixture has 5 N_tail + 1 at every species count (binary 2YK: 35 -> 11; ternary 73 -> 11;
//  CO2/CH4-like pair-specific rates 103 -> 35).  research/wda_exact_mixture/channel_table_probe.
//  ⭐ This is what the builders make by DEFAULT (2026-09-17); the keys are still built on request
//  (`slit wdafinite_keys=1`, `mof --wdafinite-keys`), and the two are one functional -- switching
//  moves nothing but rounding (test_wda_exact WX-22, test_finite_rank_mixture M-6).

#include "c1_finite_rank.hpp"
#include "cdft/backend.hpp"
#include "cdft/fft.hpp"
#include "cdft/functional.hpp"
#include "cdft/grid.hpp"
#include "cdft/spectrum_tables3d.hpp"
#include "cdft/tail_convolution.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cdft {

// ── optional compression (an epsilon, not exact) ─────────────────────────────
//
// The tables' kernels over a density range span far fewer directions than there are tables (FMSA's
// eps-rank).  With `eps > 0` the builders sample the kernel K(rho) = Sum_t lambda_t(rho) T_t at densities
// with total packing <= eta_max (every composition), take the SVD of the samples, and keep the fewest
// right singular vectors B_r for which EVERY sample is reproduced to relative error eps.  The weights
// stay closed form: c_r(rho) = Sum_t lambda_t(rho) C_tr with C fixed, so gradient and Hessian carry over
// linearly.  The basis is a combination of symmetric kernels, so it is symmetric.  3D norms weight each
// |k| class by its multiplicity (the k-point Frobenius norm); 1D compares stencils directly.
// Outside eta_max nothing was sampled: `CompressedFiniteRankWeights::max_eta_seen` says how far a run went.
struct FiniteRankCompression {
    double eps = 0.0;        ///< 0: exact, no compression
    double eta_max = 0.55;   ///< sampled total packing fraction
    // ── reported ──
    std::size_t tables_before = 0, tables_after = 0;
    double max_sample_error = 0.0;   ///< achieved, relative, over the samples
};

/// Keys grouped with their transpose partners (see the header comment); every group's summed
/// kernel matrix is symmetric and its keys share one scalar, g of group[0].
std::vector<std::vector<std::size_t>> finite_rank_groups(const fmsa_frk::FiniteRankC1& frk);

/// The fixed spectra of every GROUP and of the exterior, by |k| class, on one grid.
///
/// Only the FILLING is FMSA's; the storage, the class map, the shared transform and the
/// per-table backend are `cdft::SpectrumStore3D` and friends, which the exact-MSA rung uses
/// too.  What is here is the part that knows what a key is.
class FiniteRankStore3D : public SpectrumStore3D {
public:
    FiniteRankStore3D(const Grid3D& grid, std::shared_ptr<const fmsa_frk::FiniteRankC1> frk,
                      const std::vector<std::vector<std::size_t>>& groups, double r_cut);
    /// A store on the same grid and classes whose tables are the rows of `basis`
    /// (tables x [(i ns + j) ncls + class], engine sign, no form factor) -- the compressed rung.
    FiniteRankStore3D(const FiniteRankStore3D& like, const std::vector<std::vector<double>>& basis);
    const fmsa_frk::FiniteRankC1& model() const { return *frk_; }

private:
    std::shared_ptr<const fmsa_frk::FiniteRankC1> frk_;
};

/// The batch and the per-table backend are the generic ones: nothing about applying a fixed
/// spectrum is FMSA's.
using FiniteRankBatch3D = SpectrumBatch3D;
using FiniteRankTable3D = SpectrumTable3D;

/// g of each group's representative key at rhobar, with its derivatives from the jet; the
/// exterior table's weight is 1.
class FiniteRankWeights : public SeparableWeights {
public:
    FiniteRankWeights(std::shared_ptr<const fmsa_frk::FiniteRankC1> frk,
                      std::vector<std::vector<std::size_t>> groups);
    std::size_t size() const override { return groups_.size() + 1; }
    void eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const override;
    /// Third-order jets of the same closed forms (fmsa_frk::FiniteRankC1::g_jet3).
    bool eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const override;
    /// No box, so nothing to extrapolate: the closed form holds for every eta < 1.
    double excursion() const override { return 0.0; }
    /// Mixtures: the ray integrals in closed form (fmsa_frk::FiniteRankC1::ray_integrals, channel basis); the
    /// 24-node rule where that declines (beyond its packing range), for one species, or when switched off.
    bool closed_form_ray(int n_species) const override;
    /// F's derivatives to the third / fourth in closed form (FiniteRankC1::ray_F_high); false where closed_form_ray is
    bool ray_F_high(const double* s, int n_species, double* F, double* dF, double* d2F, double* d3F,
                    double* d4F) const override;
    /// The reduced ray bulk (FiniteRankC1::make_ray_bulk) over these tables (rows 0..G-1 the groups' representatives,
    /// row G the exterior)
    bool prepare_ray_bulk(int n_species, const double* mom) override;
    bool ray_bulk(const double* s, int n_species, double* f, double* g, double* H, double* T3, double* Q4) const override;
    void ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam = nullptr,
                       double* dF = nullptr, double* d2Lam = nullptr, double* d2F = nullptr) const override;
    /// The largest packing fraction of rhobar seen by `eval` (diagnostic; eta -> 1 is the
    /// closed form's only singularity).
    double max_eta_seen() const { return max_eta_; }
    int n_species() const { return frk_->n_species(); }
    const std::vector<double>& sigma3() const { return sigma3_; }

private:
    std::shared_ptr<const fmsa_frk::FiniteRankC1> frk_;
    std::vector<std::vector<std::size_t>> groups_;
    std::vector<std::size_t> reps_;   ///< groups_[t][0]
    fmsa_frk::FiniteRankC1::RayBulk ray_bulk_;   ///< prepare_ray_bulk's reduction (empty until then)
    std::vector<double> sigma3_;
    mutable double max_eta_ = 0.0;
};

/// The exact weights mapped onto a compressed basis: c_r = Sum_t lambda_t C_tr.
class CompressedFiniteRankWeights : public SeparableWeights {
public:
    CompressedFiniteRankWeights(std::unique_ptr<FiniteRankWeights> exact, std::vector<std::vector<double>> C);
    std::size_t size() const override { return rank_; }
    void eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const override;
    bool eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const override;
    double excursion() const override { return 0.0; }
    double max_eta_seen() const { return exact_->max_eta_seen(); }
    /// The exact provider's closed form mapped through C (linear), when it has one.
    bool closed_form_ray(int n_species) const override;
    void ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam = nullptr,
                       double* dF = nullptr, double* d2Lam = nullptr, double* d2F = nullptr) const override;

private:
    std::unique_ptr<FiniteRankWeights> exact_;
    std::vector<std::vector<double>> C_;   ///< [t][r]
    std::size_t rank_ = 0;
};

/// The sampling-and-SVD step shared by 3D and 1D.  `features[t]` is table t as a vector, `weight[f]`
/// the norm weight of feature f.  Returns the basis (rank x F, weights undone) and fills C (tables x rank)
/// and the report.
std::vector<std::vector<double>> compress_finite_rank(const FiniteRankWeights& exact, int n_species,
                                                     const std::vector<double>& sigma3,
                                                     const std::vector<std::vector<double>>& features,
                                                     const std::vector<double>& weight, FiniteRankCompression& comp,
                                                     std::vector<std::vector<double>>& C);

/// Build the rung: `tables` gets keys + exterior, `weights` the matching closed form, and
/// `nodes` (the Backends' wda_rho_nodes, unused by a separable rung) a placeholder of the
/// right length.  Returns false for a mixture whose key tables are not symmetric.  With
/// `comp` and comp->eps > 0 the tables are compressed (see FiniteRankCompression).  `basis` picks
/// the rank-law channels (the default) or the keys' transpose groups (see the header comment).
bool make_finite_rank_rung(const Grid3D& grid, const FMSA_YK_dp& f, double r_cut,
                           std::vector<std::unique_ptr<TailBackend>>& tables,
                           std::unique_ptr<SeparableWeights>& weights,
                           std::vector<double>& nodes, FiniteRankCompression* comp = nullptr,
                           fmsa_frk::Basis basis = fmsa_frk::Basis::kChannels);

/// The same tables for the cRDA rungs, with every key SYMMETRISED, (K_ij + K_ji)/2.
///
/// A mixture's keys are not symmetric one by one, which `make_finite_rank_rung` refuses
/// because kMfBulk_ModelWtd_dBulk's per-cell adjoint needs each table symmetric.  The cell RDA reads every
/// table only through the quadratic form <drho, K drho> -- which sees only the symmetric
/// part -- and its gradient and Hessian contain only that part too; and the model's own
/// kernel is symmetric, so Sum_p g_p antisym(H_p) vanishes (measured at 1e-15, EFR-8).
/// So for the cell RDA the symmetrised keys are the exact kernel, and nothing is refused.
/// NOT for kMfBulk_ModelWtd_dBulk: there the per-cell weights differ and the antisymmetric parts do
/// not cancel pointwise.
void make_finite_rank_cell_rda(const Grid3D& grid, const FMSA_YK_dp& f, double r_cut,
                           std::vector<std::unique_ptr<TailBackend>>& tables,
                           std::unique_ptr<SeparableWeights>& weights,
                           std::vector<double>& nodes);

// ── 1D planar ────────────────────────────────────────────────────────────────
//
// The same keys as TailConvolution stencils, in that class's convention:
//     K(d) = Int over cell d of ubar(s) ds,   ubar(s) = 2 pi Int_s^{r_cut} r K(r) dr,
// and r K(r) = -C(r)/(2 pi) for every key and for the exterior, so
//     J(lo, hi) = -[ Int_lo^hi C(t)(t - lo) dt + (hi - lo) Int_hi^{r_cut} C(t) dt ]
// exactly -- no quadrature (TailConvolution integrates the same expression with a
// 20-point rule per cell).

/// The stencil (ns*ns*(2 half+1)) and moments (ns*ns) of the summed keys `group`, or of the
/// exterior when `group` is empty.
void finite_rank_stencil_1d(const fmsa_frk::FiniteRankC1& frk, const std::vector<std::size_t>& group,
                            double dz, double r_cut, int& half, std::vector<double>& K,
                            std::vector<double>& moment);

/// FMSA's k = 0 kernel K0(rho) = Sum_t lambda_t(rho) m_t (row-major ns*ns, mean field included), exactly the target
/// kCompressSmth_ModelAllRho_dSmthSet's N0 projection fits: the finite-rank tables' k = 0 moments (closed forms, so
/// independent of any grid -- built here on a small planar grid and not kept) times their closed-form weights.
/// For kModelWtd2_Pot_dRho_ResMf (FeWda2Setup::k0) in slit and mof alike.  Returns an empty function if the tables
/// cannot be built for this model.
std::function<void(const double*, double*)> finite_rank_k0_target(const FMSA_YK_dp& f, double r_cut);

/// The model's core SHAPE S_ij(k) = K_core,ij(k; rho0) / K_core,ij(0; rho0), K_core = Sum_p g_p(rho0) (-Hhat_p^{ij}), in
/// the vacuum limit (rho0 = 1e-8 per species: the shape is density-independent to 1e-2 over IRMOF-1's range and its
/// limit is reached to 1e-6 by 1e-6; at rho = 0 every g_p vanishes).  The feWDA2 S channel's fixed kernel
/// (cdft/fewda2.hpp, research/fewda_coreweight RESULT_fixS.md).  Empty when the tables are not available.
std::function<double(int, int, double)> finite_rank_core_shape(const FMSA_YK_dp& f);

/// A diagnostic variant (mof --fewda-S-template / --fewda-S-band): the same normalised core shape taken at a finite
/// template density rho0 (ns values, A^-3) instead of the vacuum limit.  If band_hi > band_lo the template replaces
/// the vacuum shape only for band_lo <= k <= band_hi (A^-1), and the vacuum shape is kept elsewhere.  Every pair's
/// K_core(0; rho0) must have the vacuum limit's sign (no pole on the way from vacuum); otherwise *why is set and the
/// result is empty.
std::function<double(int, int, double)> finite_rank_core_shape_template(const FMSA_YK_dp& f,
                                                                        const std::vector<double>& rho0,
                                                                        double band_lo, double band_hi,
                                                                        std::string* why = nullptr);

bool make_finite_rank_rung_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, double r_cut,
                              std::vector<std::unique_ptr<TailBackend>>& tables,
                              std::unique_ptr<SeparableWeights>& weights,
                              std::vector<double>& nodes, FiniteRankCompression* comp = nullptr,
                              fmsa_frk::Basis basis = fmsa_frk::Basis::kChannels);

/// kModelSmth_ModelAllRho_dSmthSet's route shape S on the 1D planar grid: the EXACT Mayer correction
/// q(r) = 1 - beta u - exp(-beta u) of pair (pi, pj) on (R_pipj, r_cut) (R from the finite-rank tables, beta u the
/// model's beta_u_tail), projected on the plane, ubar(z) = 2 pi Int_{max(|z|, R)}^{r_cut} r q(r) dr, integrated over
/// each cell and normalised to moment 1 -- one common shape on the DIAGONAL of every species, zero off it
/// (research/cDFT_WDA_weight/python/refree_completion.py mayer_shape; ENGINE_REFREE_DESIGN.md §2).
std::unique_ptr<TailBackend> make_mayer_shape_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, int pi, int pj);

/// kModelSmth_ModelAllRho_dSmthSet's route shape S_* (Codex, theory c9b281c, reports/refree-route-shape-criterion): one
/// common shape, the Frobenius projection of the pairs' zero-density route residuals,
///   S_* = Sum_ij w_ij s_ij,  w_ij proportional to (2 - delta_ij) M_ij(0) R_ij(0),  Sum w = 1,
/// with s_ij the normalised Mayer-correction shape of pair ij, R_ij(0) its k = 0 integral and M(0) = Hess f_E(0) -
/// K(k = 0; rho = 0) from the model and the finite-rank tables at zero density.  A METHOD criterion with a declared
/// metric, not an exact limit: it keeps FMSA's B2 closure error, and a different EOS changes it.  `report` gets
/// (M_ij(0), R_ij(0)) per pair i <= j, then the weights.  One species: w = 1, the same shape as make_mayer_shape_1d.
/// `fk_hess0` (ns*ns, optional): the Hessian of f_K at zero density, the kernel bulk the route channel is measured
/// against.  Null = K(k = 0; rho = 0) from the tables (the ray bulk's own Hessian there, and the compatible
/// projection's).  The mixture kWDAfe on kWDA (2026-11-27) passes its N0-min bulk's Hessian, so that S_* is built from
/// the same f_K that Phi_R carries (user: whichever f_K, it must be the same one).
std::unique_ptr<TailBackend> make_sstar_shape_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, const std::vector<std::unique_ptr<TailBackend>>& tables,
                                                 const SeparableWeights& weights, std::vector<double>* report = nullptr,
                                                 const double* fk_hess0 = nullptr);

/// The 3D twins of make_mayer_shape_1d / make_sstar_shape_1d: the same radial Mayer correction q(r) on (R_ij, r_cut),
/// its spectrum S(k) = 4 pi Int r^2 q(r) sin(kr)/(kr) dr by composite Simpson on 40000 panels per |k| class (q is
/// smooth on the open interval; no jump is interior), normalised to S(0) = 1, on the diagonal of every species.
/// R_ij(0) is the k = 0 integral itself, so S_*'s weights use the continuum value here and the cell sum in 1D.
std::unique_ptr<TailBackend> make_mayer_shape_3d(const Grid3D& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, int pi, int pj);
std::unique_ptr<TailBackend> make_sstar_shape_3d(const Grid3D& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, const std::vector<std::unique_ptr<TailBackend>>& tables,
                                                 const SeparableWeights& weights, std::vector<double>* report = nullptr,
                                                 const double* fk_hess0 = nullptr);

/// 1D twin of make_finite_rank_cell_rda: symmetrised stencils, for the cell-RDA rungs only.
void make_finite_rank_cell_rda_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, double r_cut,
                              std::vector<std::unique_ptr<TailBackend>>& tables,
                              std::unique_ptr<SeparableWeights>& weights,
                              std::vector<double>& nodes);

}  // namespace cdft
