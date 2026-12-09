#pragma once
//  cdft::TailConvolution3D -- the pair tail convolution on a 3D box.
//
//  Same operator as the 1D TailConvolution: psi_i = Sum_j K_ij (*) x_j.  What
//  changes is only how K is applied -- a k-space multiply instead of a
//  real-space stencil.
//
//  ── the kernel comes from a RADIAL quadrature, never from an FFT ──────────
//  This is fft.hpp's binding rule, and here is where it bites.  The kernel is
//
//      uhat_ij(k) = (4 pi / k) Int_0^rc r u_ij(r) sin(kr) dr        (k > 0)
//      uhat_ij(0) = 4 pi       Int_0^rc r^2 u_ij(r) dr              (k = 0)
//
//  built by the SAME breakpoint-aware Gauss-Legendre the 1D stencil uses
//  (src/quadrature.hpp), so a kink at r_split or R_ij is never interior to a
//  panel in either backend.
//
//  MOF_ads_cDFT_old does this correctly in cal_ck_LJ_dk_FMT and incorrectly in
//  cal_ck_LJ_r2k_FMT, which samples u on the 3D box and transforms it -- with
//  the box reaching only r <= L sqrt(3)/2 = 22.4 A against an LJ cutoff of
//  48 A, so the kernel is truncated by the box.  Its driver calls the second
//  one.  This class is the first one.
//
//  ── k = 0 is an IDENTITY, not a limit to be sampled ──────────────────────
//  uhat(0) is exactly the second moment, i.e. `BulkModel::beta_u_tail_integral`
//  -- the same quantity `TailConvolution::moment()` reproduces and that T-2/T-3
//  pin to 1e-10/1e-11.  So the 3D kernel's DC component is checked against a
//  closed form that two other routes already agree on, and the uniform-fluid
//  limit follows from it rather than being hoped for.
//
//  This is the easy side of the k = 0 problem.  FMSA's chat(k) had no such
//  closed form and its limit had to be sampled (FMSA_YK_dp::kKZeroSample); the
//  LJ tail hands its DC value over analytically.
//
//  ── cell form factor ─────────────────────────────────────────────────────
//  As in weights3d.hpp: the density is piecewise constant on cells and the 1D
//  backend integrates the kernel over each cell rather than sampling it, so
//  uhat is multiplied by sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2).  Without it
//  the two backends differ at O(dx^2) and the comparison below would be
//  measuring the discretisation rather than the kernel.
//
//  Note the form factor does NOT disturb k = 0: sinc(0) = 1, so the moment
//  identity survives it exactly.

#include "cdft/bulk_model.hpp"
#include "cdft/fft.hpp"
#include "cdft/grid.hpp"
#include "cdft/tail_convolution.hpp"

#include <functional>
#include <string>
#include <vector>

namespace cdft {

class TailConvolution3D : public TailBackend {
public:
    /// `kernel_override`, when set, REPLACES the radial kernel: u_ij(r) = kernel_override(i, j, r), in the same units as
    /// `beta_u_tail` (kT per particle pair, r in the grid's length unit).  `source` and `rho_ref` are then ignored, and the
    /// on-disk spectrum cache is disabled -- a function cannot be part of the key, and a silent hit on the wrong table is
    /// the failure that key exists to prevent. Without an override, RDA kernels use rda_breakpoints(i, j).
    /// Overrides retain the MODEL's tail_breakpoints(i, j), so the
    /// override's discontinuities must be at those radii (mayer_correction.hpp puts its one jump at the hard-core diameter,
    /// which is where the model's tail starts).  `override_cuts(i, j)`, when given with an override, ADDS panel edges for pairs whose
    /// override has a jump or kink the model's own breakpoints do not know about (mayer_correction_cuts).
    TailConvolution3D(const Grid3D& grid, const BulkModel& model, double r_cut,
                      KernelSource source = KernelSource::kPotential,
                      std::vector<double> rho_ref = {},
                      std::string cache_dir = {}, std::string cache_key = {},
                      std::function<double(int, int, double)> kernel_override = {},
                      std::function<std::vector<double>(int, int)> override_cuts = {});

    /// ── the radial-spectrum cache ────────────────────────────────────────
    ///
    /// uhat depends on the wavevector only through |k|, and a 52^3 box carries
    /// 1243 distinct |k| against 73008 points -- so the expensive part of this
    /// class is 4972 oscillatory quadratures whose result is 39 KB, not the
    /// 2.2 MB spectrum they get expanded into.  That is small enough to keep on
    /// disk, and the expansion is a table lookup per k-point.
    ///
    /// What it is FOR is reruns of the same isotherm.  The kernel depends on
    /// the temperature, the model and the species parameters, so changing any
    /// of those invalidates every entry -- there is no cross-system reuse to be
    /// had.  What there is, is development: of the six reasons this project
    /// re-ran its 313 K isotherm on 2026-09-01, five left the kernel untouched.
    ///
    /// ⚠ The key is supplied by the CALLER, not derived here, because the
    /// caller is what knows the whole model specification. A key that omits
    /// something the kernel depends on is the dangerous failure -- a silent hit
    /// on the wrong table -- so the full key STRING is stored in the file and
    /// compared on load; the hash only picks the filename. An empty dir or key
    /// disables caching entirely, which is the default.
    /// The versioned local record checks exact dimensions/key/length, finite
    /// values and a payload digest. Invalid/old records rebuild. A failed
    /// best-effort write preserves the old target; no error is imposed on the
    /// numerical calculation. Reference densities enter RDA keys only;
    /// potential callers must identify every model parameter in their tag.
    bool cache_hit() const { return cache_hit_; }

    double r_cut() const override { return r_cut_; }
    int n_species() const { return ns_; }
    /// See classes_.  Divide by n_species()^2 for the per-pair count.
    long long kclasses() const { return classes_; }
    /// k-points per pair, the count the reduction is measured against.
    std::size_t kpoints() const { return nk_; }
    /// One entry of the assembled spectrum, INCLUDING the cell form factor.
    ///
    /// Exposed so a gate can hold this kernel against an independent construction of
    /// the same thing -- see tests/test_separable_kernel.cpp.  The form factor is part
    /// of what is stored, so anything comparing against a continuum expression has to
    /// divide it out rather than wonder about an O(1) discrepancy.
    double khat(int i, int j, std::size_t q) const { return khat_[slot(i, j, q)]; }

    /// The second moment of pair (i,j) -- uhat_ij(0), which for a truncated
    /// kernel is the model's closed form exactly.
    double moment(int i, int j) const override {
        return moment_[static_cast<std::size_t>(i) * ns_ + j];
    }

    /// psi_i = Sum_j K_ij (*) x_j, circular (the box is periodic).
    /// The box is periodic by construction, so `outside` is accepted for the
    /// interface and must BE periodic; anything else is a caller error rather
    /// than something to silently ignore.
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;

private:
    const Grid3D* grid_;
    Fft3D fft_;
    double r_cut_;
    int ns_;
    std::size_t nk_;
    bool cache_hit_ = false;       ///< the radial spectrum came off disk
    std::vector<double> khat_;     ///< ns*ns*nk, the kernel spectrum
    /// Distinct |k| classes actually quadratured, summed over species pairs.
    /// Reported so the reduction is a measured number in the log rather than a
    /// claim in a comment: on a 52^3 cell this is 1243 per pair against 73008
    /// k-points, and if a future grid makes it worse that shows up here.
    long long classes_ = 0;
    std::vector<double> moment_;

    std::size_t slot(int i, int j, std::size_t q) const {
        return (static_cast<std::size_t>(i) * ns_ + j) * nk_ + q;
    }
};

}  // namespace cdft
