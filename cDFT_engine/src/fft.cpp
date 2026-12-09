#include "cdft/fft.hpp"

#include <fftw3.h>

#include <algorithm>
#include <stdexcept>

namespace cdft {

Fft3D::Fft3D(const Grid3D& g) {
    const int nx = g.nx(), ny = g.ny(), nz = g.nz();
    nr_ = static_cast<std::size_t>(nx) * ny * nz;
    nk_ = static_cast<std::size_t>(nx) * ny * (nz / 2 + 1);

    rbuf_.assign(nr_, 0.0);
    kbuf_.assign(nk_, Complex(0.0, 0.0));

    // FFTW_MEASURE would overwrite the buffers while timing candidate plans;
    // that is fine here because the plans are built before any data exists,
    // but it also costs seconds on a large box and the transforms below are
    // not the bottleneck (the FMT and tail evaluations are).  FFTW_ESTIMATE
    // keeps construction predictable, which matters more for a library whose
    // constructor a test calls dozens of times.
    // PRESERVE_INPUT is FFTW's default for r2c already; it is spelled out because forward()
    // now hands the CALLER'S array to the plan, and that array is const.
    fwd_ = fftw_plan_dft_r2c_3d(nx, ny, nz, rbuf_.data(),
                                reinterpret_cast<fftw_complex*>(kbuf_.data()),
                                FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
    bwd_ = fftw_plan_dft_c2r_3d(nx, ny, nz,
                                reinterpret_cast<fftw_complex*>(kbuf_.data()),
                                rbuf_.data(), FFTW_ESTIMATE);
    if (!fwd_ || !bwd_) throw std::runtime_error("cdft::Fft3D: FFTW could not plan");
    align_r_ = fftw_alignment_of(rbuf_.data());
    align_k_ = fftw_alignment_of(reinterpret_cast<double*>(kbuf_.data()));
}

Fft3D::~Fft3D() {
    if (fwd_) fftw_destroy_plan(static_cast<fftw_plan>(fwd_));
    if (bwd_) fftw_destroy_plan(static_cast<fftw_plan>(bwd_));
}

// ── the copies were 18% of a transform at 52^3 ───────────────────────────
//
// FFTW's new-array execute runs a plan on other arrays of the SAME alignment, in-place-ness and
// size.  Every caller's arrays are out of place, and their alignment is checked per call: a match
// transforms directly, a mismatch takes the old path through the planning buffers.  Either way
// it is the same plan, so the numbers are the same.
void Fft3D::forward(const double* in, Complex* out) const {
    const auto kout = reinterpret_cast<fftw_complex*>(out);
    if (fftw_alignment_of(const_cast<double*>(in)) == align_r_
        && fftw_alignment_of(reinterpret_cast<double*>(out)) == align_k_) {
        fftw_execute_dft_r2c(static_cast<fftw_plan>(fwd_), const_cast<double*>(in), kout);
        return;
    }
    std::copy(in, in + nr_, rbuf_.begin());
    fftw_execute(static_cast<fftw_plan>(fwd_));
    std::copy(kbuf_.begin(), kbuf_.end(), out);
}

void Fft3D::backward(const Complex* in, double* out) const {
    std::copy(in, in + nk_, kbuf_.begin());   // c2r destroys its input, and `in` is const
    const double inv = 1.0 / static_cast<double>(nr_);
    if (fftw_alignment_of(out) == align_r_) {
        fftw_execute_dft_c2r(static_cast<fftw_plan>(bwd_), reinterpret_cast<fftw_complex*>(kbuf_.data()), out);
        for (std::size_t q = 0; q < nr_; ++q) out[q] *= inv;
        return;
    }
    fftw_execute(static_cast<fftw_plan>(bwd_));
    for (std::size_t q = 0; q < nr_; ++q) out[q] = rbuf_[q] * inv;
}

void Fft3D::backward_destroy(Complex* in, double* out) const {
    if (fftw_alignment_of(reinterpret_cast<double*>(in)) != align_k_) {
        backward(in, out);
        return;
    }
    const double inv = 1.0 / static_cast<double>(nr_);
    if (fftw_alignment_of(out) == align_r_) {
        fftw_execute_dft_c2r(static_cast<fftw_plan>(bwd_), reinterpret_cast<fftw_complex*>(in), out);
        for (std::size_t q = 0; q < nr_; ++q) out[q] *= inv;
        return;
    }
    fftw_execute_dft_c2r(static_cast<fftw_plan>(bwd_), reinterpret_cast<fftw_complex*>(in), rbuf_.data());
    for (std::size_t q = 0; q < nr_; ++q) out[q] = rbuf_[q] * inv;
}

}  // namespace cdft
