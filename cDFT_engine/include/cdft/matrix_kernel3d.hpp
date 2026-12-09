#pragma once
//  cdft::MatrixKernel3D -- a MATRIX radial kernel on a periodic 3D grid: psi_i = Sum_j W_ij (*) x_j,
//  each W_ij a radial function given by its transform What_ij(|k|).
//
//  The 3D twin of a matrix TailConvolution stencil.  PolyKernel3D convolves one species with one
//  kernel (diagonal); TailConvolution3D is matrix-valued but builds its spectrum from a BulkModel's
//  pair potential.  This one takes the spectrum as a callable, which is what a weight solved
//  elsewhere (research/mixture_wda_weight, research/fmsa_mixture_weight -- the mixture Tarazona
//  weight, whose W mixes species) hands over.
//
//  Conventions, all shared with the other two backends (so the three agree point by point):
//    * What_ij(k) = 4 pi Int r^2 W_ij(r) sinc(kr) dr, and What_ij(0) IS the moment;
//    * the cell form factor sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2), which is 1 at k = 0;
//    * one spectrum per |k| CLASS (cdft::k_classes_3d), expanded by lookup.
//
//  The kernel matrix need NOT be symmetric -- the mixture weight's is not -- so a caller that needs
//  the adjoint builds a second instance with `transpose` set (Backends::MatrixWeightTerm::wT).

#include "cdft/backend.hpp"
#include "cdft/fft.hpp"
#include "cdft/grid.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace cdft {

class MatrixKernel3D : public TailBackend {
public:
    /// `spectrum(i, j, k)` is What_ij(k) with What_ij(0) the moment; `range` is what r_cut() reports
    /// (diagnostic only -- an FFT convolution has no stencil to truncate).  With `transpose` the
    /// instance convolves W^T, i.e. it calls spectrum(j, i, k).
    MatrixKernel3D(const Grid3D& grid, int n_species,
                   const std::function<double(int, int, double)>& spectrum, double range,
                   bool transpose = false);

    double r_cut() const override { return r_cut_; }
    double moment(int i, int j) const override {
        return moment_[static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)];
    }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;

    /// What_ij at one k-point of the r2c half-spectrum, form factor included (for gates).
    double khat(int i, int j, std::size_t q) const {
        return khat_[(static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)) * nk_ + q];
    }
    std::size_t kpoints() const { return nk_; }

private:
    const Grid3D* grid_;
    Fft3D fft_;
    int ns_ = 0;
    std::size_t nk_ = 0;
    double r_cut_ = 0.0;
    std::vector<double> khat_;     ///< [(i ns + j) nk + q], form factor included
    std::vector<double> moment_;   ///< [i ns + j]
};

}  // namespace cdft
