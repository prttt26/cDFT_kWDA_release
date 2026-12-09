#include "cdft/mixture_weight_kernels3d.hpp"

#include "cdft/matrix_kernel3d.hpp"

#include <memory>

namespace cdft {

std::vector<Functional::Backends::MatrixWeightTerm> matrix_weight_terms_3d(const Grid3D& grid,
                                                                          const MixtureWeightFile& K) {
    const int ns = K.ns;
    std::vector<Functional::Backends::MatrixWeightTerm> out;
    for (std::size_t t = 0; t < K.w.size(); ++t) {
        // pin every pair's column ONCE (the moment rule of mixture_weight_file.hpp), then the spectrum
        // is a lookup plus, where the export has them, the analytic tails
        const std::size_t np = static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns);
        auto cols = std::make_shared<std::vector<std::vector<double>>>(np);
        for (int a = 0; a < ns; ++a)
            for (int j = 0; j < ns; ++j) {
                const double target = mixture_weight_target_moment(K, t, a, j);
                (*cols)[static_cast<std::size_t>(a) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)] =
                    mixture_weight_pinned_column(K, t, a, j, target);
            }
        const std::vector<ExpTail1D::ExpTerm> ex =
            t < K.exp_terms.size() ? K.exp_terms[t] : std::vector<ExpTail1D::ExpTerm>{};
        const double dr = K.dr;
        const int nr = K.nr;
        const auto spectrum = [cols, ex, dr, nr, ns](int a, int j, double k) {
            const std::vector<double>& col =
                (*cols)[static_cast<std::size_t>(a) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)];
            return mixture_weight_column_hat(col, dr, nr, k) + mixture_weight_exp_hat(ex, a, j, k);
        };
        // r_cut() is diagnostic for an FFT backend (only the pair tail's range is ever checked against
        // it), and the tails have no range at all in k space, so report the table's cut
        const double range = K.rcut;
        Functional::Backends::MatrixWeightTerm term;
        term.alpha = K.alpha[t];
        term.w = std::make_unique<MatrixKernel3D>(grid, ns, spectrum, range, false);
        term.wT = std::make_unique<MatrixKernel3D>(grid, ns, spectrum, range, true);
        out.push_back(std::move(term));
    }
    return out;
}

}  // namespace cdft
