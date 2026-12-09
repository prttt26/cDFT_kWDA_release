#include "cdft/matrix_kernel3d.hpp"

#include "cdft/kclass3d.hpp"

#include <stdexcept>

namespace cdft {

MatrixKernel3D::MatrixKernel3D(const Grid3D& grid, int n_species,
                               const std::function<double(int, int, double)>& spectrum, double range,
                               bool transpose)
    : grid_(&grid), fft_(grid), ns_(n_species), r_cut_(range) {
    if (ns_ < 1) throw std::invalid_argument("cdft::MatrixKernel3D: needs at least one species");
    if (!spectrum) throw std::invalid_argument("cdft::MatrixKernel3D: no spectrum given");
    const auto kc = k_classes_3d(grid);
    nk_ = kc.points;
    const std::size_t np = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_);
    khat_.assign(np * nk_, 0.0);
    moment_.assign(np, 0.0);
    std::vector<double> cls(kc.class_k.size());
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const int a = transpose ? j : i, b = transpose ? i : j;
            const std::size_t pair = static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_)
                                   + static_cast<std::size_t>(j);
            moment_[pair] = spectrum(a, b, 0.0);
            for (std::size_t c = 0; c < kc.class_k.size(); ++c) cls[c] = spectrum(a, b, kc.class_k[c]);
            for (std::size_t q = 0; q < nk_; ++q)
                khat_[pair * nk_ + q] = cls[static_cast<std::size_t>(kc.point_class[q])] * kc.point_form[q];
        }
}

void MatrixKernel3D::convolve(const Field& x, const Boundary& outside, Field& psi) const {
    if (outside.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument("cdft::MatrixKernel3D: an FFT convolution is circular, so the only "
                                    "boundary it can honour is periodic");
    const std::size_t nr = fft_.real_size();
    psi.assign(x.size(), 0.0);
    // one forward transform per species, the matrix multiply in k space, one backward per output species
    std::vector<Complex> xh(static_cast<std::size_t>(ns_) * nk_), acc(nk_);
    std::vector<double> tmp(nr);
    for (int j = 0; j < ns_; ++j) fft_.forward(x.data() + grid_->index(0, j), xh.data() + static_cast<std::size_t>(j) * nk_);
    for (int i = 0; i < ns_; ++i) {
        for (std::size_t q = 0; q < nk_; ++q) acc[q] = Complex(0.0, 0.0);
        for (int j = 0; j < ns_; ++j) {
            const double* row = khat_.data()
                              + (static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_)
                                 + static_cast<std::size_t>(j)) * nk_;
            const Complex* xj = xh.data() + static_cast<std::size_t>(j) * nk_;
            for (std::size_t q = 0; q < nk_; ++q) acc[q] += row[q] * xj[q];
        }
        fft_.backward(acc.data(), tmp.data());
        double* o = psi.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

}  // namespace cdft
