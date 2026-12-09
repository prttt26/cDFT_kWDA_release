// The 3D half of fmsa_tarazona.hpp, in its own translation unit so a 1D-only application links
// without FFTW (as finite_rank_kernel3d.cpp).
#include "fmsa_tarazona.hpp"

#include "cdft/poly_kernel3d.hpp"

#include <functional>

namespace cdft {

std::vector<std::unique_ptr<TailBackend>> fmsa_tarazona_weight_kernels_3d(const Grid3D& grid,
                                                                         const FmsaTarazonaCoefficients& coeffs) {
    std::vector<std::unique_ptr<TailBackend>> out;
    for (int n = 0; n < 3; ++n) {
        std::vector<std::function<double(double)>> what;
        double range = 0.0;
        for (const auto& c : coeffs) {
            const fmsa_taraz::ExactTarazona* ex = c.get();
            what.push_back([ex, n](double k) { return ex->weight_hat(k)[static_cast<std::size_t>(n)]; });
            range = std::max(range, 14.0 * ex->diameter());
        }
        out.push_back(std::make_unique<PolyKernel3D>(grid, what, range));
    }
    return out;
}

}  // namespace cdft
