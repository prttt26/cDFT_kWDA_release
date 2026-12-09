#include "cdft/poly_kernel3d.hpp"

#include "cdft/kclass3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cdft {
PolyKernel3D::PolyKernel3D(const Grid3D& grid, const std::vector<std::vector<PolyPiece>>& pieces)
    : grid_(&grid), fft_(grid), ns_(static_cast<int>(pieces.size())) {
    for (const auto& p : pieces) r_cut_ = std::max(r_cut_, poly_pieces_range(p));
    build_(grid, [&](int i, double k) {
        const auto& P = pieces[static_cast<std::size_t>(i)];
        return k == 0.0 ? poly_pieces_moment(P) : poly_pieces_hat(P, k);
    });
}

PolyKernel3D::PolyKernel3D(const Grid3D& grid, const std::vector<std::function<double(double)>>& what, double range)
    : grid_(&grid), fft_(grid), ns_(static_cast<int>(what.size())), r_cut_(range) {
    build_(grid, [&](int i, double k) { return what[static_cast<std::size_t>(i)](k); });
}

void PolyKernel3D::build_(const Grid3D& grid, const std::function<double(int, double)>& spectrum) {
    const auto kc = k_classes_3d(grid);   // the grouping TailConvolution3D and MatrixKernel3D use
    nk_ = kc.points;
    khat_.assign(static_cast<std::size_t>(ns_) * nk_, 0.0);
    moment_.assign(static_cast<std::size_t>(ns_), 0.0);
    for (int i = 0; i < ns_; ++i) {
        moment_[static_cast<std::size_t>(i)] = spectrum(i, 0.0);
        std::vector<double> cls(kc.class_k.size());
        for (std::size_t c = 0; c < kc.class_k.size(); ++c) cls[c] = spectrum(i, kc.class_k[c]);
        for (std::size_t q = 0; q < nk_; ++q)
            khat_[static_cast<std::size_t>(i) * nk_ + q] =
                cls[static_cast<std::size_t>(kc.point_class[q])] * kc.point_form[q];
    }
}

void PolyKernel3D::convolve(const Field& x, const Boundary& outside, Field& psi) const {
    if (outside.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument("PolyKernel3D: an FFT convolution is circular, so the only "
                                    "boundary it can honour is periodic");
    const std::size_t nr = fft_.real_size();
    psi.assign(x.size(), 0.0);
    std::vector<Complex> xh(nk_);
    std::vector<double> tmp(nr);
    for (int i = 0; i < ns_; ++i) {
        fft_.forward(x.data() + grid_->index(0, i), xh.data());
        for (std::size_t q = 0; q < nk_; ++q) xh[q] *= khat_[static_cast<std::size_t>(i) * nk_ + q];
        fft_.backward(xh.data(), tmp.data());
        double* o = psi.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

std::vector<std::unique_ptr<TailBackend>> stretched_weight_kernels_3d(const Grid3D& grid,
                                                                     const std::vector<double>& sigma,
                                                                     const std::vector<double>& p,
                                                                     double range) {
    if (sigma.size() != p.size() || sigma.empty())
        throw std::invalid_argument("stretched_weight_kernels_3d: one sigma and one p per species");
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        if (!(std::isfinite(sigma[i]) && sigma[i] > 0.0))
            throw std::invalid_argument("stretched_weight_kernels_3d: sigma must be finite and positive");
        // p <= 0 would not decay at all; p is allowed below 2 (those members are non-negative in
        // real space) but not at or below zero, where exp(-(k sigma)^p) does not tend to 0.
        if (!(std::isfinite(p[i]) && p[i] > 0.0))
            throw std::invalid_argument("stretched_weight_kernels_3d: p must be finite and positive");
    }
    std::vector<std::unique_ptr<TailBackend>> out;
    // w0 carries the shape; w1 and w2 are identically zero, which is what makes the
    // density-dependent map collapse to rhobar = w0 (*) rho exactly (see the header).
    std::vector<std::function<double(double)>> shape, zero;
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        const double s = sigma[i], q = p[i];
        shape.push_back([s, q](double k) {
            // at k = 0 this is exp(-0) = 1, the moment set_tarazona_weights checks for; pow(0, q)
            // is 0 for every q > 0 so no special case is needed
            return std::exp(-std::pow(k * s, q));
        });
        zero.push_back([](double) { return 0.0; });
    }
    out.push_back(std::make_unique<PolyKernel3D>(grid, shape, range));
    out.push_back(std::make_unique<PolyKernel3D>(grid, zero, range));
    out.push_back(std::make_unique<PolyKernel3D>(grid, zero, range));
    return out;
}

std::vector<std::unique_ptr<TailBackend>> tarazona_weight_kernels_3d(const Grid3D& grid,
                                                                    const std::vector<double>& diameters) {
    std::vector<std::unique_ptr<TailBackend>> out;
    for (int m = 0; m < 3; ++m) {
        std::vector<std::vector<PolyPiece>> P;
        for (const double d : diameters) P.push_back(tarazona_weight_pieces(m, d));
        out.push_back(std::make_unique<PolyKernel3D>(grid, P));
    }
    return out;
}

}  // namespace cdft
