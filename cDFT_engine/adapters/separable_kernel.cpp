#include "separable_kernel.hpp"

#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cdft {
namespace {
double cell_sinc(double x) { return (std::fabs(x) < 1e-12) ? 1.0 : std::sin(x) / x; }
}  // namespace

SeparableKernel3D::SeparableKernel3D(const Grid3D& grid, const FMSA_YK_dp& f,
                                     double r_cut)
    : SeparableKernel3D(grid, f.n_species, r_cut, [&] {
          std::vector<std::vector<fmsa_sep::BasisFn>> b;
          for (int i = 0; i < f.n_species; ++i)
              for (int j = 0; j < f.n_species; ++j) b.push_back(fmsa_sep::basis(f, i, j));
          return b;
      }()) {}

SeparableKernel3D::SeparableKernel3D(const Grid3D& grid, int ns, double r_cut,
                                     const std::vector<std::vector<fmsa_sep::BasisFn>>& bas)
    : ns_(ns) {
    if (!(r_cut > 0.0)) throw std::invalid_argument("SeparableKernel3D: r_cut must be > 0");
    const int nx = grid.nx(), ny = grid.ny(), nzc = grid.nz() / 2 + 1;
    nk_ = static_cast<std::size_t>(nx) * ny * nzc;

    // ── the |k| classes ──────────────────────────────────────────────────
    //
    // Same canonical key as TailConvolution3D: the integer sum of squares on an
    // isotropic box (exact, and 2.94x more reduction than a sorted triple), the sorted
    // triple otherwise -- an anisotropic box does not collapse to one integer.
    const double L[3] = {grid.lx(), grid.ly(), grid.lz()};
    const bool iso = (L[0] == L[1] && L[1] == L[2]);
    const auto wrap = [](int m, int n) { return (m <= n / 2) ? m : m - n; };
    std::map<std::array<int, 3>, int> id;
    std::vector<double> class_k;
    point_class_.assign(nk_, 0);
    point_form_.assign(nk_, 0.0);
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q =
                    (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                int am[3] = {std::abs(wrap(kx, nx)), std::abs(wrap(ky, ny)),
                             std::abs(wrap(kz, grid.nz()))};
                for (int p = 0; p < 3; ++p)
                    for (int a = 0; a + 1 < 3; ++a)
                        if (L[a] == L[a + 1] && am[a] > am[a + 1]) std::swap(am[a], am[a + 1]);
                const std::array<int, 3> key =
                    iso ? std::array<int, 3>{am[0]*am[0] + am[1]*am[1] + am[2]*am[2], -1, -1}
                        : std::array<int, 3>{am[0], am[1], am[2]};
                constexpr double kTwoPi = 6.283185307179586476925286766559;
                double k2 = 0.0;
                for (int a = 0; a < 3; ++a) {
                    const double t = kTwoPi * am[a] / L[a];
                    k2 += t * t;
                }
                const double k = std::sqrt(k2);
                const auto it = id.find(key);
                if (it == id.end()) {
                    point_class_[q] = static_cast<int>(class_k.size());
                    id.emplace(key, point_class_[q]);
                    class_k.push_back(k);
                } else {
                    point_class_[q] = it->second;
                    const double own = std::sqrt(k2);
                    if (std::fabs(own - class_k[static_cast<std::size_t>(it->second)])
                        > 1e-12 * (own + class_k[static_cast<std::size_t>(it->second)]))
                        throw std::logic_error(
                            "SeparableKernel3D: |k| class collision -- the canonical key "
                            "is wrong for this box shape");
                }
                const Vec3 kv = grid.wavevector(kx, ky, kz);
                point_form_[q] = cell_sinc(0.5 * kv.x * grid.dx())
                               * cell_sinc(0.5 * kv.y * grid.dy())
                               * cell_sinc(0.5 * kv.z * grid.dz());
            }
    ncls_ = class_k.size();

    // ── the spectra, in CLOSED FORM, one per (pair, basis function, class) ──
    basis_.resize(static_cast<std::size_t>(ns_) * ns_);
    spec_.resize(basis_.size());
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const std::size_t p = static_cast<std::size_t>(i) * ns_ + j;
            basis_[p] = bas[p];
            // The engine truncates at r_cut; the basis does not.  Applied here so the
            // two agree by construction rather than by a large enough cutoff.
            for (fmsa_sep::BasisFn& b : basis_[p])
                if (!(b.b < r_cut)) b.b = r_cut;
            spec_[p].assign(basis_[p].size() * ncls_, 0.0);
            for (std::size_t m = 0; m < basis_[p].size(); ++m)
                for (std::size_t c = 0; c < ncls_; ++c) {
                    const double k = class_k[c];
                    // The RADIAL TRANSFORM of h_m = [B(r) - B(-r)]/(2 pi r): the engine's
                    // (4 pi/k) Int r sin(kr) h dr = (2/k) basis_transform.  The 2/k belongs
                    // to the basis function's transform (it depends on k, so no coefficient
                    // can carry it); 1/sqrt(rho_i rho_j) depends on density and lives in the
                    // coefficient (BulkModel::separable_coefficients).  k = 0 is the moment,
                    // in closed form.
                    //
                    // ⚠ Both factors used to be missing and k = 0 was stored as 0, so the
                    // rung convolved a kernel 84% away from FMSA's with a zero moment --
                    // measured against a pointwise reference (test_finite_rank_kernel EFR-2).
                    // SK-2/SK-6 multiplied the factor in by hand, which is why they passed.
                    spec_[p][m * ncls_ + c] =
                        (k > 1e-8) ? (2.0 / k) * fmsa_sep::basis_transform(basis_[p][m], k, r_cut)
                                   : fmsa_sep::basis_moment(basis_[p][m], r_cut);
                }
        }
}

double SeparableKernel3D::spectrum(int i, int j, std::size_t m, std::size_t q) const {
    const std::size_t p = static_cast<std::size_t>(i) * ns_ + j;
    const double k2 = 0.0;
    (void)k2;
    // MINUS: `KernelSource::kRdaKernel` stores minus the reference DCF, and this class
    // follows the engine so its output drops in where that one is used.
    return -spec_[p][m * ncls_ + static_cast<std::size_t>(point_class_[q])]
           * point_form_[q];
}

std::size_t SeparableKernel3D::bytes() const {
    std::size_t n = point_class_.size() * sizeof(int) + point_form_.size() * sizeof(double);
    for (const auto& v : spec_) n += v.size() * sizeof(double);
    return n;
}

}  // namespace cdft

namespace cdft {

SeparableBasisBackend::SeparableBasisBackend(const Grid3D& grid,
                                             const SeparableKernel3D& store,
                                             int i, int j, std::size_t m, double r_cut)
    : grid_(&grid), fft_(grid), i_(i), j_(j), ns_(store.n_species()), m_(m),
      nk_(store.kpoints()), r_cut_(r_cut) {
    khat_.assign(nk_, 0.0);
    for (std::size_t q = 0; q < nk_; ++q) khat_[q] = store.spectrum(i, j, m, q);
    // The k = 0 entry IS the moment: the store fills it from the closed-form
    // basis_moment, not from a sin(kr)/k form that has no digits left there.
    moment_ = khat_.empty() ? 0.0 : khat_[0];
}

void SeparableBasisBackend::convolve(const Field& x, const Boundary& outside,
                                     Field& psi) const {
    if (outside.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument(
            "SeparableBasisBackend: an FFT convolution is circular, so the only "
            "boundary it can honour is periodic");
    const std::size_t nr = fft_.real_size();
    // Only the (i, j) entry is non-zero, so one forward and one backward transform --
    // not ns of each.  That is the one place a single-pair kernel is cheaper than the
    // full matrix the ladder's tables carry.
    std::vector<Complex> xh(nk_), acc(nk_);
    std::vector<double> tmp(nr);
    fft_.forward(x.data() + grid_->index(0, j_), xh.data());
    for (std::size_t q = 0; q < nk_; ++q) acc[q] = xh[q] * khat_[q];
    fft_.backward(acc.data(), tmp.data());
    // All reads of x finish before publishing psi, including when both
    // references denote the same Field.
    psi.assign(x.size(), 0.0);
    double* o = psi.data() + grid_->index(0, i_);
    for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
}

}  // namespace cdft
