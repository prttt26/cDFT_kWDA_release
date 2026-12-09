#pragma once
//  feWDA2 -- the free-energy WDA with a separate kappa channel (user name `feWDA2`, NAMING.md §10).
//
//  The tail free energy beyond the mean field is split into two local channels, each evaluated at its own
//  weighted density (research/fewda_coreweight, RESULT_mix1/2/3.md; the Python prototype is mix2.py):
//
//      E = Sum_cells [ f_k(s) + Sum_i b_i (d f_k / d s_i)(s) t_i ]  +  Sum_cells [ f_E(s^m) - P(s^m) ]
//
//      s_i   = W(R_i)    (*) rho_i      normalised sphere of radius R_i       (kappa channel)
//      t_i   = W'(R_i)   (*) rho_i      its radius derivative d/dR W           (the `dR` shape)
//      s^m_i = W(r^m_i)  (*) rho_i      normalised sphere of radius r^m_i     (m channel; default d_BH,i)
//      f_k   = P - 1/2 s.M.s,           P the N0-minimising Hessian projection of the model's K0 (k = 0 kernel,
//                                       mean field included), ideal gauge; M the mean-field moment matrix
//      f_E   = the model's beta_f_tail  (mean field included), read only through the BulkModel seam
//
//  Optional S channel (feWDA_S, 2026-11-24; research/fewda_coreweight RESULT_fixS.md): with options.s_channel the
//  sum gains
//      E_S = Sum_cells [ 1/2 Sum_ij rho_i kappa_ij(s) (S_ij (*) rho_j) - 1/2 Sum_ij s_i kappa_ij(s) s_j ],
//  kappa = D2 f_k, S_ij the model's fixed core shape K_core,ij(k) / K_core,ij(0) in the vacuum limit (times the cell
//  form factor), s the kappa channel's weighted density.  It vanishes at every uniform state.  With kappa radius d_i
//  and b = 0 the rung is fe-WDA, and E_S swaps kappa's shape from w w to S at the local amplitude kappa(s).
//  With options.s_kappa_radius (feWDA_S[L], research/fewda_coreweight RESULT_kL.md) the amplitude is taken at a
//  separate, wider weighted density a_i = W(L_i) (*) rho_i: E_S = Sum [1/2 Sum_ij kappa_ij(a) D_ij],
//  D_ij = rho_i (S_ij (*) rho_j) - s_i s_j.  D still vanishes at every uniform state; the wide sphere suppresses the
//  coupling of kappa's density derivative to D (the 401 bar CO2 push of RESULT_upot43.md).
//
//  The mean field 1/2 rho u rho stays the Functional's own non-local term.  At a uniform state t = 0, so the
//  two channels give f_E - 1/2 rho M rho and the bulk is exactly the model's: the reservoir chemical potential
//  is the fe-WDA rung's.  This class owns only the local algebra and the chain rule through the weights; the
//  weights themselves come from the WeightBackend (sphere_average_radii) through `SphereApply`.
#include "cdft/bulk_model.hpp"
#include "cdft/grid.hpp"
#include "cdft/hessian_projection.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace cdft {

struct FeWda2Options {
    std::vector<double> kappa_radius;   ///< R_i, absolute
    std::vector<double> kappa_beta;     ///< b_i
    std::vector<double> m_radius;       ///< r^m_i, absolute (empty = the model's hard-sphere diameters)
    bool kappa_cell = false;            ///< cell-integrated kappa weights where the backend has both (3D)
    bool m_cell = false;                ///< the same for the m channel
    bool s_channel = false;             ///< add the S channel E_S (needs FeWda2Setup::core_shape)
    std::vector<double> s_kappa_radius; ///< the S channel's amplitude radii L_i, absolute (empty = kappa(s))
    HessianProjection::Options projection;
};

/// What a Functional needs to build the kModelWtd2_Pot_dRho_ResMf rung (Functional::Backends::fewda2): the shape
/// and projection options, and the model's k = 0 kernel K0(rho) (row-major ns*ns, symmetric, mean field included)
/// that the projection fits.  The diameters, M and the weights come from the Functional itself.
struct FeWda2Setup {
    FeWda2Options options;
    HessianProjection::Target k0;
    /// The S channel's continuum pair shape S_ij(|k|) (S_ij(0) = 1), required with options.s_channel.
    std::function<double(int, int, double)> core_shape;
};

class FeWda2 {
public:
    /// The weight: per-species radii, deriv 0 or 1, cell flag, x, boundary, out (WeightBackend::sphere_average_radii).
    using SphereApply = std::function<void(const std::vector<double>&, int, bool, const Field&, const Boundary&, Field&)>;

    /// `diameters` are the projection's packing diameters (the model's d_BH), `M` the ns*ns mean-field moment
    /// matrix, `K0` the model's k = 0 kernel at a uniform density (row-major ns*ns, symmetric, mean field included).
    FeWda2(const BulkModel& model, std::vector<double> diameters, std::vector<double> M,
           const HessianProjection::Target& K0, FeWda2Options options, SphereApply apply);

    int n_species() const { return ns_; }
    const FeWda2Options& options() const { return opt_; }
    /// The projection's N0 objective at its final coefficients (binaries and beyond); 0 for one species.
    double projection_residual() const;

    /// Sum over cells of the two channels, and its gradient with respect to the cell densities (per cell, without
    /// the cell volume -- the same convention as Functional::residual_correction).  `b` is the boundary of rho, `zb`
    /// the adjoint (zero) boundary.
    double value_gradient(const Geometry& g, const Field& rho, const Boundary& b, const Boundary& zb, Field& grad) const;

    /// The Hessian of the same sum applied to v (per cell, same convention).
    void hessian_vector(const Geometry& g, const Field& rho, const Field& v, const Boundary& b, const Boundary& zb,
                        Field& out) const;

    /// The local channel functions at one weighted-density vector (each pointer optional).
    /// f_k = P - 1/2 s.M.s with grad, Hessian and third derivatives (T3 index (a ns + b) ns + c).
    void kappa_local(const double* s, double* f, double* grad, double* H, double* T3) const;
    /// Its fourth derivatives contracted along d: Q (ns^3) = Sum_e d_a d_b d_c d_e f_k * d_e, exact and linear in d.
    void kappa_fourth_along(const double* s, const double* d, double* Q) const;
    /// f_E - P with grad and Hessian.  False if the model has no free energy at s (the two-phase gap); then the
    /// outputs are zero, as Functional::residual_delta falls back to its baseline.
    bool m_local(const double* s, double* f, double* grad, double* H) const;

    /// The S channel: `hat` = ns * ns pair spectra on the backend's grid (WeightBackend::pair_spectrum), `apply` one
    /// component's periodic convolution with one of them (WeightBackend::spectrum_apply).  Only with
    /// options().s_channel; called once by the Functional.
    using SpectrumApply = std::function<void(const double*, const double*, double*)>;
    void enable_s_channel(std::vector<double> hat, std::size_t nk, SpectrumApply apply);
    bool s_channel_on() const { return !s_hat_.empty(); }

    /// Number of m-channel evaluations that hit the model's gap since construction.
    std::size_t gap_hits() const { return gap_hits_; }
    void reset_gap_hits() const { gap_hits_ = 0; }
    /// The m channel's discretisation follows the Functional's tail weight (Functional::set_tail_sphere_cell).
    void set_m_cell(bool on) { opt_.m_cell = on; }

private:
    void projection_eval(const double* s, double* f, double* grad, double* H, double* T3) const;
    /// u[i ns + j] = S_ij (*) x_j, one cell array each.
    void s_convolve(const Geometry& g, const Field& x, std::vector<std::vector<double>>& u) const;
    const double* s_hat(int i, int j) const {
        return s_hat_.data() + (static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)) * s_nk_;
    }

    const BulkModel* model_;
    int ns_ = 0;
    std::vector<double> diam_, M_;
    FeWda2Options opt_;
    SphereApply apply_;
    std::unique_ptr<HessianProjection> proj_;   ///< ns >= 2
    // one species: P'' = K0 - nothing else; K0 is projected onto Legendre polynomials in x = 2 eta / eta_max - 1
    // and P, P', P'' and P''' follow from it with P(0) = P'(0) = 0 (the ideal gauge)
    std::vector<double> pure_coef_;
    double pure_scale_ = 0.0;                   ///< rho at x = 1
    mutable std::size_t gap_hits_ = 0;
    std::vector<double> s_hat_;                 ///< empty = no S channel
    std::size_t s_nk_ = 0;
    SpectrumApply s_apply_;
};

}  // namespace cdft
