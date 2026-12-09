#pragma once
//  cdft::FmtWeights3D -- the FMT weighted densities on a 3D box, by FFT.
//
//  ── the weights are analytic in k space ──────────────────────────────────
//  For a sphere of radius R,
//
//      w3(r) = Theta(R - r)           w3hat(k)  = 4pi (sin kR - kR cos kR)/k^3
//      w2(r) = delta(R - r)           w2hat(k)  = 4pi R sin(kR)/k
//      wv2(r) = (r/|r|) delta(R-|r|)  wv2hat(k) = -i k w3hat(k)
//
//  and the rest are rescalings: w1 = w2/(4 pi R), w0 = w2/(4 pi R^2),
//  wv1 = wv2/(4 pi R).  Nothing to tabulate, nothing to quadrature -- the case
//  where fft.hpp's binding rule (kernels in k space, never a sampled real-space
//  kernel) costs nothing at all.
//
//  The identity wv2hat = -i k w3hat is worth naming because getting its SIGN
//  wrong is nearly invisible: nv2 flips with k, so |nv2| is unchanged, and the
//  error surfaces only through nv1.nv2 inside Phi -- a wrong free energy under
//  a right-looking profile.  W3D-4 below is what catches it.
//  On an even grid the component along an axis has zero Nyquist multiplier:
//  +N/2 and -N/2 name the same mode, which cannot carry an imaginary odd
//  coefficient in a real field.  The direct-DFT formal gate checks this.
//
//  ── why this does NOT reuse WeightedDensities ────────────────────────────
//  That struct carries SCALAR nv1, nv2, which is exact in planar geometry
//  (both vectors lie along z) and wrong in general.  Phi needs the vectors
//  only through two bilinear invariants, nv1.nv2 and |nv2|^2, so this backend
//  carries the three components and forms the invariants.
//
//  Feeding those invariants back through phi_fmt's scalar slots is possible
//  (take nv2_s = |nv2|, nv1_s = nv1.nv2/|nv2|) and is what `invariants()` does
//  for the VALUE.  It is not usable for the GRADIENT: the map back to
//  components carries 1/|nv2|, and |nv2| is exactly zero in a uniform fluid --
//  i.e. at the reference state every bulk gate uses.  The vector adjoint is
//  therefore taken directly from fmt_aux's A and phi:
//
//      dPhi/dnv1_a = -nv2_a A
//      dPhi/dnv2_a = -nv1_a A - 6 n2 nv2_a phi
//
//  which is regular everywhere.
//
//  ── cell form factor ─────────────────────────────────────────────────────
//  Each weight is multiplied by sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2), the
//  transform of one cell.  The density is piecewise constant on cells and the
//  1D backend integrates the weight over each cell rather than sampling it
//  (grid.hpp), so this is what makes the two backends comparable rather than
//  merely similar.  Dropping it is the usual reason an FFT cDFT disagrees with
//  a real-space one at O(dx^2) with no stated cause.
//
//  ── k = 0 ────────────────────────────────────────────────────────────────
//  Every weight has a removable singularity there and every limit is a volume
//  or an area the uniform-fluid limit depends on: w3hat(0) = 4 pi R^3/3,
//  w2hat(0) = 4 pi R^2, wv2hat(0) = 0.  k = 0 is the compressibility and the
//  FFT grid always contains it -- the same trap fixed in FMSA_YK_dp this week.
//
//  ── the opt-in alternative: cell-integrated real-space weights ───────────
//  The analytic spectrum times the form factor, truncated at Nyquist, need not
//  give a non-negative discrete kernel: w2hat decays only like 1/k, and the
//  truncation rings.  On the reported IRMOF-1 52^3 / 104^3 grids (both species;
//  research/positive_weight/README.md, measured): Sum_D max(-K2(D), 0) / Sum_D K2(D)
//  is 24-26 %, K2(0) < 0, and |Kv2| <= K2 fails on ~99 % of the single-impulse
//  stencil's offsets (offsets of the stencil, not cells of a production profile).
//  That is a candidate mechanism for the discrete FMT's negative packing poles
//  (the main README's "No global lower bound"), not a proof that it is the path
//  or the dominant term.
//
//  FmtQuadrature::kCellIntegrated targets the 3D analogue of the 1D slit stencil
//  instead.  The ideal stencil consists of integrals of the periodized weight over
//  grid cells,
//
//      K3(D)  = |ball_R  /\ cell(D)|,   K2(D) = |sphere_R /\ cell(D)|,
//      Kv2(D) = Int_{sphere_R /\ cell(D)} r/|r| dS     (periodic images summed).
//
//  Its circular convolution is exactly the convolution of the periodic
//  piecewise-constant density at cell centres, in exact arithmetic.  Numerical
//  quadrature and floating-point FFTs approximate this operator.  This differs from
//  point-sampling a real-space kernel (what fft.hpp's rule is about) and from
//  retaining only the principal analytic spectrum times the cell form factor.
//
//  The ideal geometric stencil has K3, K2 >= 0, |Kv2| <= K2 and the exact zero modes
//  4 pi R^3/3, 4 pi R^2, 0; K3 <= cell volume needs, in addition, periodic ball images
//  that do not overlap, for which 2R <= min(Lx, Ly, Lz) suffices.  The implementation
//  uses numerical quadrature (tanh-sinh for K3, K2; Kv2 in closed form) and
//  floating-point transforms; on the reported test cases the cone discrepancy
//  max(|Kv2| - K2) / max K2 is about 1.5e-15, and the zero-mode checks use a 1e-13
//  tolerance (test_fft3d W3D-C1, C2).  These tests are not universal error bounds.
//  The price is that the spectrum carries the folded high-frequency content the
//  principal-spectrum scheme drops.  On smooth densities, the reported tests are
//  consistent with approximately second-order convergence for both schemes over the
//  tested meshes; no general convergence-order claim.
//
//  Only the FMT weighted densities and their adjoint use it.  sphere_average*,
//  the w2hat()/w3hat() getters and every tail weight keep the analytic spectra
//  (the tail's own opt-in is sphere_average_cell, below), and kFourier (the
//  default) runs exactly the code it ran before.
//
//  ── cell-integrated tail sphere (sphere_average_cell, opt-in) ────────────
//  The tail's normalised sphere averages (sphere_average, _diameter, _scaled) are
//  3 (sin y - y cos y)/y^3 times the form factor, truncated at Nyquist; such discrete
//  kernels may have negative lobes, and on the reported grids they do: the negative
//  mass Sum_D max(-Kf_s(D), 0) / Sum_D Kf_s(D), measured on the IRMOF-1 52^3 and 104^3
//  grids for the listed species and radii (CH4 / CO2), is 3.3 % / 3.2 % (52^3) and
//  2.2 % / 2.2 % (104^3) at lambda = 1/2, 2.2 % / 2.1 % and 1.2 % / 1.1 % at
//  lambda = 1 (research/cDFT_WDA_weight/python/tail_weight_negativity.py).  Where a
//  kernel coefficient is negative, some non-negative profile gives rhobar < 0 (a single
//  impulse does); the BELOW THE BOX cells reported on w-n3 states are such cases.
//  sphere_average_cell uses instead, for species s with R_s = lambda d_s,
//
//      Kc_s(D) = Sum_images |ball_{R_s} /\ cell(D)| / (4 pi R_s^3 / 3),
//
//  built with the same cell_scalar quadrature as K3.  For each species separately, the
//  ideal kernel is the normalized integral of the fully periodized ball weight over
//  each cell.  For finite R_s = lambda d_s > 0 it has Kc_s >= 0 and Sum_D Kc_s = 1, with
//  or without overlapping periodic images, so its real-arithmetic circular average is a
//  convex combination of that species' cell values (not a joint convex combination of
//  the composition vector: the radii differ, so it does not by itself keep the total
//  packing in range).  The stronger bound Kc_s(D) <= DeltaV / (4 pi R_s^3 / 3) is
//  guaranteed when the periodic balls do not overlap; 2 R_s <= min(Lx, Ly, Lz) is
//  sufficient.  Numerical quadrature and floating-point transforms approximate this
//  operator; the reported deviations (TW3D tests in test_fft3d) are case-specific
//  measurements, not universal positivity or error guarantees.
//  Opt-in only (mof --wda-weights cell); with it off smooth() runs the analytic path
//  (TW3D-7a checks that).

#include "cdft/fft.hpp"
#include "cdft/backend.hpp"
#include "cdft/fmt.hpp"
#include "cdft/grid.hpp"

#include <array>
#include <vector>

namespace cdft {

/// How the FMT weights are discretised -- see the header comment.
enum class FmtQuadrature {
    kFourier,          ///< analytic spectrum x cell form factor (the default)
    kCellIntegrated,   ///< targets the ideal periodized cell integrals (computed by quadrature); kVector only
};

/// "fourier" / "cell" -- one spelling for headers and diagnostics.
const char* name(FmtQuadrature q);

class FmtWeights3D : public WeightBackend {
public:
    /// kCellIntegrated is defined for the vector form only (the scalar forms have
    /// no cell-integrated counterpart here) and throws otherwise.
    FmtWeights3D(const Grid3D& grid, const std::vector<double>& diameters,
                 FmtForm form = FmtForm::kVector,
                 FmtQuadrature quadrature = FmtQuadrature::kFourier);

    FmtForm form() const override { return form_; }
    FmtQuadrature quadrature() const { return quad_; }

    int n_species() const override { return static_cast<int>(radius_.size()); }
    double radius(int i) const override { return radius_[static_cast<std::size_t>(i)]; }

    /// `outside` must be periodic -- an FFT convolution is circular.
    void weighted_densities(const Field& rho, const Boundary& outside,
                            WeightedDensities& n) const override;

    /// Given dPhi/dn_alpha, accumulate dPhi/drho.
    ///
    /// The adjoint of a convolution by w is one by w(-r), i.e. the complex
    /// CONJUGATE in k space.  A no-op for the scalar weights (real and even);
    /// a sign flip for the vector ones, and omitting it leaves the gradient
    /// wrong by exactly the vector part -- small on a flat profile, large at a
    /// wall, which is where it would be mistaken for physics.
    void accumulate_adjoint(const WeightedDensities& dphi,
                            const Boundary& outside, Field& drho) const override;

    /// Normalised sphere average w3/(4 pi R^3/3) -- what the WDA rungs need.
    void sphere_average(const Field& x, const Boundary& outside,
                        Field& out) const override;

    /// The same, over the sphere of radius d = 2R.  Its spectrum is built in
    /// the constructor alongside the FMT ones rather than on demand: it is one
    /// more ns x nk array (1.2 MB on the 52^3 cell here) and the alternative is
    /// a mutable cache on an object every solve calls into.
    void sphere_average_diameter(const Field& x, const Boundary& outside,
                                 Field& out) const override;

    /// The same, over the sphere of radius lambda*d.  Built ON DEMAND and
    /// cached, unlike the two fixed spectra: a radius scan visits a handful of
    /// lambdas in a run, so holding one extra ns x nk array is the whole cost,
    /// where building them all up front would cost an array per lambda for
    /// radii the run may never ask for.
    void sphere_average_scaled(double lambda, const Field& x,
                               const Boundary& outside, Field& out) const override;

    /// The same radius-lambda*d average with the cell-integrated kernel (header comment,
    /// "cell-integrated tail sphere").  Built on demand and cached per lambda, as
    /// sphere_average_scaled is.
    void sphere_average_cell(double lambda, const Field& x,
                             const Boundary& outside, Field& out) const override;

    /// feWDA2's per-species-radius normalised sphere (deriv 0) or its exact radius derivative (deriv 1), absolute
    /// radii.  cell = false: the analytic spectrum times the cell form factor -- deriv 0 is exactly the spectrum
    /// sphere_average_scaled builds -- and dW/dR = D(kR)/R, D(q) = q W'(q), from its even series below |q| = 1
    /// (the closed form cancels there).  cell = true: the periodized cell integrals of cell_scalar, V_c (ball) and
    /// A_c (sphere), W_c = V_c / Sum V, D_c = A_c / Sum V - (Sum A / Sum V) W_c, so Sum W = 1 and Sum D = 0 exactly.
    /// Cached per (radii, deriv, cell).
    void sphere_average_radii(const std::vector<double>& radii, int deriv, bool cell, const Field& x,
                              const Boundary& outside, Field& out) const override;

    /// feWDA2's S channel: ns * ns spectra of the continuum pair shape times the cell form factor (as the cell =
    /// false branch of sphere_average_radii), each nk long; and one component's periodic convolution with one.
    std::vector<double> pair_spectrum(const PairShape& shape) const override;
    void spectrum_apply(const double* hat, const double* x, double* out) const override;

    /// The stored spectra, for gates.
    double w2hat(int i, std::size_t q) const { return w2hat_[slot(i, q)]; }
    double w3hat(int i, std::size_t q) const { return w3hat_[slot(i, q)]; }
    std::size_t spectrum_size() const { return nk_; }

private:
    const Grid3D* grid_;
    Fft3D fft_;
    std::vector<double> radius_;
    std::vector<double> w2hat_, w3hat_;
    /// The normalised radius-d sphere, cell form factor included -- w_cor.
    std::vector<double> wcorhat_;
    /// The lambda*d sphere, built on demand.  Mutable because the build is a
    /// cache fill behind a const interface: what it computes depends on lambda
    /// alone, so filling it changes nothing an observer of this object can see.
    mutable double scaled_lambda_ = -1.0;
    mutable std::vector<double> wscaledhat_;
    void build_scaled(double lambda) const;
    /// sphere_average_cell's spectrum, cached the same way.
    mutable double cell_lambda_ = -1.0;
    mutable std::vector<double> wcellhat_;
    void build_cell_sphere(double lambda) const;
    /// sphere_average_radii's spectra, one entry per (radii, deriv, cell) asked for.
    struct RadiiSpectrum {
        std::vector<double> radii;
        int deriv = 0;
        bool cell = false;
        std::vector<double> hat;   ///< ns * nk, real (the kernels are even)
    };
    mutable std::vector<RadiiSpectrum> radii_cache_;
    const std::vector<double>& radii_spectrum(const std::vector<double>& radii, int deriv, bool cell) const;
    /// Kierlik-Rosinberg's independent n0 and n1 weights.  Empty in kVector,
    /// where n0 and n1 ride on w2 with 1/(4 pi R^2) and 1/(4 pi R).
    std::vector<double> w0hat_, w1hat_;
    /// The extended scalar form's Laplacian weights, -k^2 w3hat and -k^2 w2hat.
    /// M rides the first with an extra 1/(4 pi R), exactly as n1 rides w2.
    std::vector<double> w3lap_, w2lap_;
    /// kCellIntegrated only: the transforms of the cell-integrated kernels.  The
    /// scalar ones are real (the kernels are even); the vector one is i*cv_hat_[a]
    /// (the kernel is odd), stored as that imaginary coefficient.
    std::vector<double> c3hat_, c2hat_;
    std::array<std::vector<double>, 3> cvhat_;
    void build_cell_integrated();
    FmtForm form_ = FmtForm::kVector;
    FmtQuadrature quad_ = FmtQuadrature::kFourier;
    std::size_t nk_ = 0;

    std::size_t slot(int i, std::size_t q) const {
        return static_cast<std::size_t>(i) * nk_ + q;
    }
};

}  // namespace cdft
