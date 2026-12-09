#pragma once
//  cdft::SeparableKernel3D -- FMSA's first-order DCF as a FIXED basis on a 3D grid.
//
//      chat_ij(k; rho) = Sum_m  f_m(rho) * ghat_m(k)
//
//  The basis is density-independent (gated by formal_fmsa_separable_*_diff), so
//  the spectra here are built ONCE per temperature and reused at every state point --
//  against the kMfBulk_ModelWtd_dBulk ladder, which rebuilds whole kernel spectra at a handful of
//  reference densities for every point of an isotherm.
//
//  ── what this replaces, and what it does not ────────────────────────────────
//  It replaces the TABLE.  It does not remove the composition dimension: f_m depends on
//  the density VECTOR, so a mixture still needs an interpolant over rho-bar.  What
//  changes is the size of the thing being interpolated -- 212 scalars against 784 kernel
//  spectra for a binary two-Yukawa mixture -- which is what makes a FINE composition
//  grid affordable where the ladder could only afford a coarse one.  The C0 kink that
//  put a ~1e-3 floor under the residual (see functional.cpp's tensor blend) is a
//  symptom of that coarseness, not of interpolation as such.
//
//  ── storage: by |k| CLASS, not by k-point ──────────────────────────────────
//  ghat_m depends on the wavevector only through its length, and a periodic box has far
//  fewer lengths than points: 1243 against 73008 on this project's 52^3 cell.  Stored by
//  class the whole basis is 2.1 MB; stored per point it would be 124 MB, and the
//  ladder it replaces is 458 MB.  Expansion at use is one lookup per k-point, which is
//  nothing next to the transform it feeds.
//
//  ── the conventions that have already cost time ────────────────────────────
//  * SIGN.  `KernelSource::kRdaKernel` stores MINUS the reference DCF.  This class
//    follows that convention, so `spectrum()` is -chat and not +chat.  Getting it wrong
//    shows up as a relative discrepancy of exactly 2.000.
//  * FORM FACTOR.  The engine's kernels carry sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2)
//    because the density is piecewise constant on cells and the kernel is integrated
//    over each cell rather than sampled.  This class carries it too, so its output is
//    directly comparable with TailConvolution3D's.
//  * CUTOFF.  The basis integrates to infinity; the engine truncates at r_cut.  At
//    r_cut = 6 that is a 4.4e-04 relative difference and at 12 it is 1.3e-05.  The
//    truncation is applied HERE, to the basis, so the two agree by construction.

#include "c1_separable.hpp"
#include "cdft/backend.hpp"
#include "cdft/fft.hpp"
#include "cdft/grid.hpp"

#include <cstddef>
#include <vector>

namespace cdft {

class SeparableKernel3D {
public:
    /// Build the fixed spectra for every species pair of `f`, on `grid`.
    ///
    /// `r_cut` truncates the basis exactly as TailConvolution3D truncates the kernel;
    /// pass the value that backend would use, which is the model's own `tail_range()`
    /// when it has one.
    SeparableKernel3D(const Grid3D& grid, const FMSA_YK_dp& f, double r_cut);

    /// Build on an EXPLICIT basis, one list per pair in (i, j) row-major order.
    ///
    /// The other constructor takes the basis at the model's own density, which is not
    /// the same thing as the union over a density box -- entries appear and disappear
    /// with density.  A rung whose coefficient table is keyed on the union and whose
    /// spectra are keyed on one density pairs them by index and gets it wrong; the
    /// mismatch is caught by an assertion in `make_separable_rung`, which is how this
    /// overload came to exist.
    SeparableKernel3D(const Grid3D& grid, int ns, double r_cut,
                      const std::vector<std::vector<fmsa_sep::BasisFn>>& basis);

    int n_species() const { return ns_; }
    /// Same enumeration as the supplied basis, with positive upper edges clipped.
    /// Left endpoints remain exponential origins; reflected support is cut by
    /// integration bounds rather than by changing that origin.
    const std::vector<fmsa_sep::BasisFn>& basis(int i, int j) const {
        return basis_[static_cast<std::size_t>(i) * ns_ + j];
    }
    /// ghat_m at k-point q: the radial transform of h_m = [B(r) - B(-r)]/(2 pi r), i.e.
    /// (2/k) basis_transform (the moment at k = 0), with the cell form factor, in the
    /// engine's sign convention.  Sum_m coefficient_m ghat_m is the kernel, with the
    /// coefficients of BulkModel::separable_coefficients (which carry 1/sqrt(rho_i rho_j)).
    double spectrum(int i, int j, std::size_t m, std::size_t q) const;
    /// k-points, and the distinct |k| classes actually stored.
    std::size_t kpoints() const { return nk_; }
    std::size_t kclasses() const { return ncls_; }
    /// Bytes held, so a caller can see what it is buying.
    std::size_t bytes() const;

private:
    int ns_ = 0;
    std::size_t nk_ = 0, ncls_ = 0;
    std::vector<int> point_class_;        ///< nk, k-point -> class
    std::vector<double> point_form_;      ///< nk, the cell form factor
    std::vector<std::vector<fmsa_sep::BasisFn>> basis_;      ///< ns*ns lists
    std::vector<std::vector<double>> spec_;                  ///< ns*ns, each M*ncls
};

/// One basis function of the separable form, as a `TailBackend`.
///
/// Each basis function belongs to ONE species pair, so its kernel matrix is zero
/// everywhere except at (i, j).  That is exactly what the kMfBulk_ModelWtd_dBulk rung wants: it
/// carries one weight per table, and here that weight is f_m for that pair -- the other
/// entries being zero makes a per-table weight and a per-pair coefficient the same
/// thing.  So the rung's machinery is reused unchanged; only the tables and the weights
/// are different objects.
///
/// ⚠ Each backend runs its OWN forward transforms, as `TailConvolution3D` does, so a
/// 212-table rung pays 212 x ns forward FFTs where ns would do.  The ladder it replaces
/// has the same shape (196 tables), so this is not a regression -- but it IS the obvious
/// next optimisation, and sharing the forward transforms across tables would help both.
class SeparableBasisBackend : public TailBackend {
public:
    SeparableBasisBackend(const Grid3D& grid, const SeparableKernel3D& store,
                          int i, int j, std::size_t m, double r_cut);
    double r_cut() const override { return r_cut_; }
    /// The k = 0 value, which the rung uses as the uniform-fluid limit.
    double moment(int i, int j) const override {
        return (i == i_ && j == j_) ? moment_ : 0.0;
    }
    /// Consumes the source before publishing psi; exact Field aliasing is supported.
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;

private:
    const Grid3D* grid_;
    Fft3D fft_;
    int i_ = 0, j_ = 0, ns_ = 0;
    std::size_t m_ = 0, nk_ = 0;
    double r_cut_ = 0.0, moment_ = 0.0;
    std::vector<double> khat_;      ///< nk, this basis function only
};

}  // namespace cdft
