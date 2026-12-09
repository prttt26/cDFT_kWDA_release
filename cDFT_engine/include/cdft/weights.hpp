#pragma once
//  cdft::FmtWeights -- the FMT weighted densities in 1D planar geometry.
//
//  ── the weights ──────────────────────────────────────────────────────────
//  For a profile that varies only along z, the 3D radial FMT weights project
//  onto windows of half-width R = d/2 with polynomial kernels.  Writing
//  W(s) = Int dx dy w(x,y,s) and s = z - z':
//
//      W3(s)  = pi (R^2 - s^2)      W2(s)  = 2 pi R
//      W1(s)  = W2/(4 pi R) = 1/2   W0(s)  = W2/(4 pi R^2) = 1/(2R)
//      Wv2(s) = 2 pi s              Wv1(s) = Wv2/(4 pi R) = s/(2R)
//
//  all on |s| <= R.  Two consequences worth stating:
//
//   * No FFT, no k-space weight table.  The prototype tabulated its weights on
//     a fixed nw=5000, dw=0.01 k-grid and silently ZEROED anything beyond
//     |k| = 50 -- a hard cutoff nobody chose.
//   * Only the z-component of the vector weights exists.  The prototype's
//     worst FMT bug (zeroing dPhi/dnv1 for x and z while keeping y, breaking
//     isotropy, in three copy-pasted places) is unrepresentable here.
//
//  ── cell-integrated, not point-sampled ───────────────────────────────────
//  Density is piecewise constant on cells, so the exact weighted density is
//
//      n_a(z_k) = Sum_m rho_m * Int_{cell m} W_a(z_k - z') dz'
//
//  and the bracket is elementary.  Storing those CELL INTEGRALS rather than
//  W_a sampled at cell centres matters because every W_a has a kink at
//  |s| = R: point sampling turns that kink into an O(dz) error that lands
//  straight on the hard-wall contact theorem.  Here the stencil is exact, so
//  a uniform fluid reproduces n3 = eta to machine precision at ANY dz.
//
//  Since cells are uniform, the integral depends only on the offset d = k - m,
//  giving a short stencil A_a(d) per species.

#include "cdft/backend.hpp"
#include "cdft/grid.hpp"

#include <array>
#include <vector>

namespace cdft {

/// The six scalar/vector weighted densities, one value per cell.
/// In planar geometry the vector densities have only a z-component.

class FmtWeights : public WeightBackend {
public:
    /// `diameters` are hard-sphere DIAMETERS d_i; the weights use R_i = d_i/2.
    FmtWeights(const Grid1DPlanar& grid, const std::vector<double>& diameters);

    int n_species() const override { return static_cast<int>(radius_.size()); }
    double radius(int i) const override { return radius_[static_cast<std::size_t>(i)]; }
    /// Stencil half-width in cells for species i.
    int half_width(int i) const { return half_[static_cast<std::size_t>(i)]; }

    /// Cell-integrated weight A_alpha(d) for species i at offset d cells.
    /// Returns 0 outside the stencil.  Exposed so tests can sum the moments.
    double a0(int i, int d) const;
    double a1(int i, int d) const;
    double a2(int i, int d) const;
    double a3(int i, int d) const;
    double av1(int i, int d) const;
    double av2(int i, int d) const;

    /// n_alpha from rho.  `outside[i]` is the density assumed for cells beyond
    /// the box -- rho_bulk for a single wall, 0 for a closed slit.  Getting this
    /// wrong shows up immediately as a uniform fluid failing to stay uniform.
    void weighted_densities(const Field& rho, const Boundary& outside,
                            WeightedDensities& n) const override;

    /// The adjoint (transpose) of the above:
    ///     dF/drho_i(z) = Sum_alpha Int (dPhi/dn_alpha)(z') W_alpha^i(z'-z) dz'
    /// Accumulates INTO `drho`; the caller zeroes it.  Sharing the same stencil
    /// as the forward pass is what makes the analytic gradient match a finite
    /// difference of the value -- they cannot disagree about the weights.
    /// `periodic` must match the forward pass, or the two stop being a
    /// transpose pair and the analytic gradient silently stops being the
    /// derivative of the value.
    void accumulate_adjoint(const WeightedDensities& dphi,
                            const Boundary& outside, Field& drho) const override;

    /// Normalised sphere average, w3 divided by its own sum on the grid --
    /// what the WDA rungs smooth the density with.
    ///
    /// Lifted out of `Functional::smooth`, which used to reach into a3() and
    /// half_width() directly.  That was the one place the functional knew how
    /// a weight was STORED rather than what it does, and it is exactly what a
    /// k-space backend cannot answer: FmtWeights3D has no per-cell stencil to
    /// hand back.  Both backends can answer "average this over the sphere".
    ///
    /// The normalisation is by the discrete sum, not by 4 pi R^3 / 3, so a
    /// uniform field comes back unchanged EXACTLY on the grid rather than to
    /// within the cell quadrature.  Every WDA rung's bulk limit rests on that.
    void sphere_average(const Field& x, const Boundary& outside,
                        Field& out) const override;

    /// The same normalised average over the sphere of radius d_i, the DIAMETER
    /// (TailWeight::kSphereDiameter, the archived prototype's w_cor).  The FMT
    /// weights only need R_i, so this carries its own stencil, built from the
    /// same clipped cell integrals and normalised by its discrete sum for the
    /// same reason: a uniform field comes back unchanged exactly on the grid.
    void sphere_average_diameter(const Field& x, const Boundary& outside,
                                 Field& out) const override;

    /// The same, over the sphere of radius lambda*d -- the continuous radius.
    /// Its stencil is built on demand and cached, by the same clipped-cell
    /// construction and the same discrete-sum normalisation as the two above.
    void sphere_average_scaled(double lambda, const Field& x,
                               const Boundary& outside, Field& out) const override;

    /// Per-species radii (absolute), deriv 0 or 1 (d/dR of the normalised weight).  The
    /// stencil is the clipped-cell integral of the sphere's planar profile normalised by its
    /// discrete sum, as above, so a uniform field comes back unchanged; the deriv-1 stencil
    /// is the exact R-derivative of that normalised stencil and sums to zero.  `cell` is
    /// ignored (1D stencils are cell-integrated already).  Stencils are cached by radius.
    void sphere_average_radii(const std::vector<double>& radii, int deriv, bool cell,
                              const Field& x, const Boundary& outside, Field& out) const override;

    /// The feWDA2 S channel's pair kernel in planar geometry (2026-11-25, feWDA_S[L] slit port).  A laterally
    /// uniform 3D field has Fourier weight only at kx = ky = 0, where FmtWeights3D::pair_spectrum is
    /// sinc(kz h/2) S(|kz|); this is that spectrum on the 1D periodic grid, returned as its circular real-space
    /// kernel, n cells per pair: t[d] = (1/n) Sum_q sinc(k_q h/2) S(|k_q|) cos(k_q d h), k_q = 2 pi q'/(n h) with q'
    /// the signed DFT index.  So for a laterally uniform field the 1D convolution equals mof's to rounding.
    std::vector<double> pair_spectrum(const PairShape& shape) const override;
    /// out = t (*) x, periodic (the slit's boundary), for ONE component.  Kernel entries below 1e-15 of the
    /// kernel's largest magnitude at the tail end are not visited (their total weight is below n * 1e-15 of it).
    void spectrum_apply(const double* hat, const double* x, double* out) const override;

private:
    const Grid1DPlanar* grid_;
    std::vector<double> radius_;
    std::vector<int>    half_;
    // Stencils, flat: stride_[i] + (d + half_[i]).
    std::vector<double> A0_, A1_, A2_, A3_, Av1_, Av2_;
    std::vector<std::size_t> offset_;
    // The radius-d sphere for sphere_average_diameter: its own half widths and stencil.
    std::vector<int>    half_d_;
    std::vector<std::size_t> offset_d_;
    std::vector<double> D3_;
    // The lambda*d sphere, built on demand.  Mutable for the same reason as the
    // 3D backend's spectrum: a cache fill behind a const interface.
    mutable double scaled_lambda_ = -1.0;
    mutable std::vector<int>    half_s_;
    mutable std::vector<std::size_t> offset_s_;
    mutable std::vector<double> S3_;
    void build_scaled(double lambda) const;
    // Per-radius stencils for sphere_average_radii: key (radius, deriv) -> normalised stencil,
    // centre at index half.  Few distinct radii are ever asked for, so a linear search is enough.
    struct RadiusStencil {
        double radius = 0.0;
        int deriv = 0;
        int half = 0;
        std::vector<double> w;
    };
    mutable std::vector<RadiusStencil> radius_stencils_;
    const RadiusStencil& radius_stencil(double radius, int deriv) const;

    std::size_t slot(int i, int d) const;
    bool in_stencil(int i, int d) const;
};

}  // namespace cdft
