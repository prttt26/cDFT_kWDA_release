#pragma once
//  cdft::PolyKernel3D -- a DIAGONAL radial kernel, piecewise polynomial in 2 pi r w(r), on a periodic
//  3D grid: psi_i = w_i (*) x_i.  Closed-form spectra by |k| class, the cell form factor, and the
//  exact k = 0 moment, in TailConvolution3D's conventions (no sign flip: the kernel IS w).
//
//  Used for Tarazona's density-dependent weight (radial_poly.hpp), whose three pieces w0, w1, w2
//  are convolved separately and combined per cell.

#include "cdft/backend.hpp"
#include "cdft/fft.hpp"
#include "cdft/grid.hpp"
#include "cdft/radial_poly.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace cdft {

class PolyKernel3D : public TailBackend {
public:
    /// `pieces[i]` is species i's weight.
    PolyKernel3D(const Grid3D& grid, const std::vector<std::vector<PolyPiece>>& pieces);
    /// The same, given species i's radial transform what[i](|k|) directly (moment = what[i](0));
    /// `range` is what r_cut() reports.  For weights with no finite piecewise form (FMSA's exact
    /// Tarazona coefficients).
    PolyKernel3D(const Grid3D& grid, const std::vector<std::function<double(double)>>& what, double range);
    double r_cut() const override { return r_cut_; }
    double moment(int i, int j) const override { return (i == j) ? moment_[static_cast<std::size_t>(i)] : 0.0; }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;

private:
    const Grid3D* grid_;
    Fft3D fft_;
    int ns_ = 0;
    std::size_t nk_ = 0;
    double r_cut_ = 0.0;
    std::vector<double> khat_;      ///< [i nk + q], form factor included
    std::vector<double> moment_;

    void build_(const Grid3D& grid, const std::function<double(int, double)>& spectrum);
};

/// Tarazona's w0, w1, w2 (in that order) as PolyKernel3D, species i with diameters[i] -- what
/// Backends::tarazona_weights needs for TailWeight::kTarazona in 3D.  The 3D twin of
/// tarazona_weight_stencils_1d; pass the model's hs_diameter(i), which the functional's packing
/// root uses too.
std::vector<std::unique_ptr<TailBackend>> tarazona_weight_kernels_3d(const Grid3D& grid,
                                                                    const std::vector<double>& diameters);

/// The STRETCHED EXPONENTIAL weight w_hat(k) = exp(-(k sigma_i)^p_i), returned in the same
/// (w0, w1, w2) shape so it drops into Backends::tarazona_weights -- with w1 and w2 identically
/// ZERO, which makes the density-dependent map degenerate to the linear one, rhobar = w0 (*) rho.
///
/// WHY IT USES THE TARAZONA COEFFICIENT SLOT. The weight has its own TailWeight::kStretched;
/// a fixed shape needs no new packing evaluator:
/// set_tarazona_weights' moment check wants 1 on w0's diagonal and 0 elsewhere, exp(0) = 1 gives
/// the first and a zero spectrum the second, and with n1 = n2 = 0 the packing quadratic collapses
/// exactly (N1 = N2 = 0 -> disc = 1 -> eta = N0, and rhobar = n0 + n1 t + n2 t^2 loses its last
/// two terms to multiplication by zero).  So rhobar = w0 (*) rho BIT-EXACTLY, not approximately.
/// Widths and powers must be finite and positive, with one of each per species.
///
/// This is the two-parameter family P6 fitted to the Curtin-Ashcroft target (research/
/// cDFT_WDA_weight, P6): p = 2 is a Gaussian and every fitted p exceeds it, so the real-space
/// weight HAS NEGATIVE LOBES at about one diameter.  That is the object under test, and it costs
/// nothing here because the kernel is specified on the side the engine reads -- in k.
///
/// ⚠ `range` is REPORTED as r_cut() and is not enforced anywhere.  It does not bound the kernel:
/// the convolution is a circular FFT over the whole cell, so a kernel that has not decayed by the
/// half-box wraps round and adds to itself, quietly and with no error.  Nothing in the engine
/// checks this -- the caller must.  For exp(-(k sigma)^p) the decay radius grows steeply with p
/// (measured, 1e-6 of peak: ~19 sigma at p = 4.1, ~25 sigma at p = 5.2, past 40 sigma at p = 11.9).
std::vector<std::unique_ptr<TailBackend>> stretched_weight_kernels_3d(const Grid3D& grid,
                                                                     const std::vector<double>& sigma,
                                                                     const std::vector<double>& p,
                                                                     double range);

}  // namespace cdft
