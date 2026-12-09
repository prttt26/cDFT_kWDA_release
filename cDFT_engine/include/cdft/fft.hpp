#pragma once
//  cdft::Fft3D -- a real-to-complex FFTW wrapper for the 3D backend.
//
//  ── the one design rule this file exists to enforce ───────────────────────
//  Kernels are supplied in K SPACE, evaluated analytically or by a 1D radial
//  quadrature at each |k|.  A real-space kernel is NEVER sampled onto the box
//  and transformed.
//
//  That is not a style preference.  MOF_ads_cDFT_old does exactly that in
//  cal_ck_LJ_r2k_FMT -- and its box reaches only r <= L*sqrt(3)/2 = 22.4 A
//  while the LJ cutoff is 48 A, so the sampled kernel is truncated by the box
//  and its transform is aliased.  Its driver calls that route.  The other
//  route it ships, cal_ck_LJ_dk_FMT, builds u-hat(k) by radial quadrature and
//  is correct; this backend follows that one.
//
//  ── what the transform pair means here ───────────────────────────────────
//  FFTW's transforms are unnormalised: c2r(r2c(a)) == N*a.  A convolution is
//
//      n = (1/N) * c2r( r2c(rho) .* Khat )
//
//  and `Khat` is the DISCRETE kernel spectrum.  In the default (fourier) scheme it
//  is DEFINED as
//
//      Khat(k) = what(k) * sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2)
//
//  on the principal Brillouin zone.  That is not the DFT of the exact cell-integrated
//  stencil, which also carries the high-frequency content that sampling folds in;
//  the two are different discrete operators.  An explicit periodic cell-integrated
//  FMT stencil (FmtQuadrature::kCellIntegrated, weights3d.hpp) is the other allowed
//  route: it integrates a compact weight over cells with its periodic images summed,
//  which is not the box-truncated point sampling of a long-range kernel forbidden
//  above.
//
//  The fourier scheme uses the analytic transform times the cell form factor because the density
//  is piecewise constant on cells and the 1D backend integrates the weight
//  over each cell rather than sampling it (see grid.hpp).  Dropping the form
//  factor is the usual way an FFT cDFT code ends up disagreeing with a
//  real-space one at O(dx^2) for no stated reason.

#include "cdft/grid.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

namespace cdft {

using Complex = std::complex<double>;

/// Owns one r2c plan and one c2r plan for a fixed box, plus the scratch the
/// transforms need.  Plans are expensive to create and cheap to reuse, and a
/// solve does two transforms per weight per iteration.
class Fft3D {
public:
    explicit Fft3D(const Grid3D& grid);
    ~Fft3D();

    Fft3D(const Fft3D&) = delete;
    Fft3D& operator=(const Fft3D&) = delete;

    /// Number of complex entries in the half-spectrum: nx*ny*(nz/2+1).
    std::size_t spectrum_size() const { return nk_; }

    /// Real-space cell count.
    std::size_t real_size() const { return nr_; }

    /// Forward, unnormalised.  `in` has real_size() entries, `out` nk_.
    void forward(const double* in, Complex* out) const;

    /// Backward, and DIVIDED BY N so that backward(forward(a)) == a.  Doing
    /// the normalisation here rather than at the call sites is deliberate:
    /// every caller wants it, and a missing 1/N is invisible in a gradient
    /// check (it scales value and gradient alike) but wrong in Omega.
    void backward(const Complex* in, double* out) const;

    /// backward() for a caller whose `in` is scratch: FFTW's c2r overwrites its input, so
    /// this may transform in place of it and skip the copy.  Same numbers.
    void backward_destroy(Complex* in, double* out) const;

private:
    std::size_t nr_, nk_;
    void* fwd_;                 ///< fftw_plan, type-erased to keep FFTW out of this header
    void* bwd_;
    /// fftw_alignment_of the planning buffers: a caller's arrays with the same alignment can be
    /// transformed directly (new-array execute), otherwise through the buffers.
    int align_r_ = -1, align_k_ = -1;
    mutable std::vector<double>  rbuf_;
    mutable std::vector<Complex> kbuf_;
};

/// sinc(x) = sin(x)/x with the removable singularity handled.  Used for the
/// cell form factor, where the k = 0 entry is exactly 1 and getting it wrong
/// corrupts the compressibility.
inline double sinc(double x) {
    if (std::abs(x) < 1e-8) return 1.0 - x * x / 6.0;
    return std::sin(x) / x;
}

}  // namespace cdft
