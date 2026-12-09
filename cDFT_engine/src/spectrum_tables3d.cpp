#include "cdft/spectrum_tables3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cdft {

namespace {
constexpr double kPi = 3.14159265358979323846;
double cell_sinc(double x) { return (std::fabs(x) < 1e-12) ? 1.0 : std::sin(x) / x; }
}  // namespace

KClasses3D::KClasses3D(const Grid3D& grid) {
    const int nx = grid.nx(), ny = grid.ny(), nzc = grid.nz() / 2 + 1;
    const std::size_t nk = static_cast<std::size_t>(nx) * ny * nzc;
    const double L[3] = {grid.lx(), grid.ly(), grid.lz()};
    const bool iso = (L[0] == L[1] && L[1] == L[2]);
    const auto wrap = [](int m, int n) { return (m <= n / 2) ? m : m - n; };
    std::map<std::array<int, 3>, int> id;
    point_class_.assign(nk, 0);
    point_form_.assign(nk, 0.0);
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q = (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                // The key is the multiset of |wrapped index| per axis, with axes of equal
                // length interchangeable: exact and reproducible, where comparing |k| as a
                // float would merge or split classes at the last bit.
                int am[3] = {std::abs(wrap(kx, nx)), std::abs(wrap(ky, ny)),
                             std::abs(wrap(kz, grid.nz()))};
                for (int p = 0; p < 3; ++p)
                    for (int a = 0; a + 1 < 3; ++a)
                        if (L[a] == L[a + 1] && am[a] > am[a + 1]) std::swap(am[a], am[a + 1]);
                const std::array<int, 3> key =
                    iso ? std::array<int, 3>{am[0] * am[0] + am[1] * am[1] + am[2] * am[2], -1, -1}
                        : std::array<int, 3>{am[0], am[1], am[2]};
                double k2 = 0.0;
                for (int a = 0; a < 3; ++a) {
                    const double t = 2.0 * kPi * am[a] / L[a];
                    k2 += t * t;
                }
                const auto it = id.find(key);
                if (it == id.end()) {
                    point_class_[q] = static_cast<int>(class_k_.size());
                    id.emplace(key, point_class_[q]);
                    class_k_.push_back(std::sqrt(k2));
                } else {
                    point_class_[q] = it->second;
                }
                const Vec3 kv = grid.wavevector(kx, ky, kz);
                point_form_[q] = cell_sinc(0.5 * kv.x * grid.dx())
                               * cell_sinc(0.5 * kv.y * grid.dy())
                               * cell_sinc(0.5 * kv.z * grid.dz());
            }
}

std::vector<std::size_t> KClasses3D::counts() const {
    std::vector<std::size_t> n(class_k_.size(), 0);
    for (int c : point_class_) ++n[static_cast<std::size_t>(c)];
    return n;
}

SpectrumStore3D::SpectrumStore3D(const Grid3D& grid, int n_species, std::size_t n_tables)
    : kc_(grid), ns_(n_species), ntab_(n_tables), ncls_(kc_.size()) {
    const std::size_t npair = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_);
    spec_.assign(ntab_ * npair * ncls_, 0.0);
    moment_.assign(ntab_ * npair, 0.0);
    active_.assign(ntab_ * npair, 0);
}

SpectrumStore3D::SpectrumStore3D(const SpectrumStore3D& like, std::size_t n_tables)
    : kc_(like.kc_), ns_(like.ns_), ntab_(n_tables), ncls_(like.ncls_) {
    const std::size_t npair = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_);
    spec_.assign(ntab_ * npair * ncls_, 0.0);
    moment_.assign(ntab_ * npair, 0.0);
    active_.assign(ntab_ * npair, 0);
}

void SpectrumStore3D::finalise() {
    const std::size_t npair = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_);
    for (std::size_t p = 0; p < ntab_ * npair; ++p) {
        active_[p] = 0;
        for (std::size_t c = 0; c < ncls_; ++c)
            if (spec_[p * ncls_ + c] != 0.0) { active_[p] = 1; break; }
        if (!active_[p] && moment_[p] != 0.0) active_[p] = 1;
    }
}

double SpectrumStore3D::spectrum(std::size_t t, int i, int j, std::size_t q) const {
    const std::size_t pr = (t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                               * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j);
    return spec_[pr * ncls_ + static_cast<std::size_t>(kc_.point_class()[q])]
         * kc_.point_form()[q];
}

double SpectrumStore3D::moment(std::size_t t, int i, int j) const {
    return moment_[(t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                       * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)];
}

bool SpectrumStore3D::active(std::size_t t, int i, int j) const {
    return active_[(t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                       * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)] != 0;
}

// ── the shared transform ─────────────────────────────────────────────────────

SpectrumBatch3D::SpectrumBatch3D(const Grid3D& grid, std::shared_ptr<const SpectrumStore3D> store)
    : grid_(&grid), store_(std::move(store)), fft_(grid), ns_(store_->n_species()),
      nk_(store_->kpoints()), nr_(fft_.real_size()) {
    for (auto& s : slot_) s.assign(static_cast<std::size_t>(ns_) * nk_, Complex(0.0, 0.0));
    scratch_.assign(static_cast<std::size_t>(ns_) * nk_, Complex(0.0, 0.0));
    sum_.assign(static_cast<std::size_t>(ns_) * nk_, Complex(0.0, 0.0));
    acc_.assign(nk_, Complex(0.0, 0.0));
    sum_touched_.assign(static_cast<std::size_t>(ns_), 0);
}

void SpectrumBatch3D::forward_(const Field& x, std::vector<Complex>& xh) const {
    const double* form = store_->point_form();
    for (int j = 0; j < ns_; ++j) {
        Complex* o = xh.data() + static_cast<std::size_t>(j) * nk_;
        fft_.forward(x.data() + grid_->index(0, j), o);
        for (std::size_t q = 0; q < nk_; ++q) o[q] *= form[q];
    }
}

bool SpectrumBatch3D::combine_(std::size_t t, int i, const std::vector<Complex>& xh, Complex* acc,
                               bool sym) const {
    const int* cls = store_->point_class();
    bool any = false;
    for (int j = 0; j < ns_; ++j) {
        // symmetrised, a pair is live if EITHER orientation is: (K_ij + K_ji)/2 is non-zero
        // then.  spec_ is dense, so reading the inactive orientation's row is reading zeros.
        if (!store_->active(t, i, j) && !(sym && store_->active(t, j, i))) continue;
        any = true;
        const double* row = store_->spec_row(t, i, j);
        const Complex* xj = xh.data() + static_cast<std::size_t>(j) * nk_;
        if (sym) {
            const double* rowT = store_->spec_row(t, j, i);
            for (std::size_t q = 0; q < nk_; ++q)
                acc[q] += xj[q] * (0.5 * (row[cls[q]] + rowT[cls[q]]));
        } else {
            for (std::size_t q = 0; q < nk_; ++q) acc[q] += xj[q] * row[cls[q]];
        }
    }
    return any;
}

void SpectrumBatch3D::load(int slot, const Field& x) const { forward_(x, slot_[slot]); }

void SpectrumBatch3D::apply(int slot, std::size_t m, Field& out) const {
    out.assign(static_cast<std::size_t>(ns_) * nr_, 0.0);
    for (int i = 0; i < ns_; ++i) {
        std::fill(acc_.begin(), acc_.end(), Complex(0.0, 0.0));
        if (combine_(m, i, slot_[slot], acc_.data()))
            fft_.backward_destroy(acc_.data(), out.data() + grid_->index(0, i));
    }
}

void SpectrumBatch3D::sum_begin() const {
    std::fill(sum_.begin(), sum_.end(), Complex(0.0, 0.0));
    std::fill(sum_touched_.begin(), sum_touched_.end(), 0);
}

void SpectrumBatch3D::sum_add(std::size_t m, const Field& y) const {
    forward_(y, scratch_);
    for (int i = 0; i < ns_; ++i)
        if (combine_(m, i, scratch_, sum_.data() + static_cast<std::size_t>(i) * nk_))
            sum_touched_[static_cast<std::size_t>(i)] = 1;
}

void SpectrumBatch3D::sum_end(Field& out) const {
    out.assign(static_cast<std::size_t>(ns_) * nr_, 0.0);
    for (int i = 0; i < ns_; ++i)
        if (sum_touched_[static_cast<std::size_t>(i)])
            fft_.backward_destroy(sum_.data() + static_cast<std::size_t>(i) * nk_,
                                  out.data() + grid_->index(0, i));
}

void SpectrumBatch3D::convolve(std::size_t t, const Field& x, Field& psi, bool sym) const {
    forward_(x, scratch_);
    psi.assign(static_cast<std::size_t>(ns_) * nr_, 0.0);
    for (int i = 0; i < ns_; ++i) {
        std::fill(acc_.begin(), acc_.end(), Complex(0.0, 0.0));
        if (combine_(t, i, scratch_, acc_.data(), sym))
            fft_.backward_destroy(acc_.data(), psi.data() + grid_->index(0, i));
    }
}

SpectrumTable3D::SpectrumTable3D(std::shared_ptr<const SpectrumBatch3D> batch, std::size_t t,
                                 double r_cut, bool symmetrise)
    : batch_(std::move(batch)), t_(t), r_cut_(r_cut), sym_(symmetrise) {}

void SpectrumTable3D::convolve(const Field& x, const Boundary& outside, Field& psi) const {
    if (outside.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument("SpectrumTable3D: an FFT convolution is circular, so the "
                                    "only boundary it can honour is periodic");
    batch_->convolve(t_, x, psi, sym_);
}

std::vector<std::unique_ptr<TailBackend>> make_diagonal_spectrum_tables(const Grid3D& grid, int n_species,
                                                                        const std::vector<std::vector<double>>& spectra,
                                                                        double r_cut) {
    auto store = std::make_shared<SpectrumStore3D>(grid, n_species, spectra.size());
    const std::size_t ncls = store->kclasses(), c0 = static_cast<std::size_t>(store->point_class()[0]);
    for (std::size_t t = 0; t < spectra.size(); ++t) {
        if (spectra[t].size() != ncls)
            throw std::invalid_argument("make_diagonal_spectrum_tables: one value per |k| class");
        for (int i = 0; i < n_species; ++i) {
            for (std::size_t c = 0; c < ncls; ++c) store->set_class_spectrum(t, i, i, c, spectra[t][c]);
            store->set_moment(t, i, i, spectra[t][c0]);
        }
    }
    store->finalise();
    auto batch = std::make_shared<const SpectrumBatch3D>(grid, std::shared_ptr<const SpectrumStore3D>(store));
    std::vector<std::unique_ptr<TailBackend>> out;
    for (std::size_t t = 0; t < spectra.size(); ++t) out.push_back(std::make_unique<SpectrumTable3D>(batch, t, r_cut));
    return out;
}

std::shared_ptr<const RefreeSpectral> make_refree_spectral(const Grid3D& grid) {
    auto rs = std::make_shared<RefreeSpectral>();
    const KClasses3D kc(grid);
    rs->classes = kc.size();
    rs->k0_class = static_cast<std::size_t>(kc.point_class()[0]);
    for (std::size_t n : kc.counts()) rs->counts.push_back(static_cast<double>(n));
    for (std::size_t c = 0; c < kc.size(); ++c) rs->class_k.push_back(kc.class_k(c));
    const std::size_t M = rs->classes;
    rs->rows = [M](const TailBackend& tb, std::vector<double>& row) {
        std::size_t t = 0;
        const auto* b = dynamic_cast<const SpectrumBatch3D*>(tb.batch(&t));
        if (!b || b->store().kclasses() != M) return false;
        const SpectrumStore3D& st = b->store();
        const int ns = st.n_species();
        row.assign(static_cast<std::size_t>(ns * ns) * M, 0.0);
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                for (std::size_t c = 0; c < M; ++c)
                    row[static_cast<std::size_t>(i * ns + j) * M + c] = st.class_spectrum(t, i, j, c);
        return true;
    };
    const Grid3D* g = &grid;
    rs->diagonal = [g](int ns, const std::vector<std::vector<double>>& sp, double rc) {
        return make_diagonal_spectrum_tables(*g, ns, sp, rc);
    };
    return rs;
}

}  // namespace cdft
