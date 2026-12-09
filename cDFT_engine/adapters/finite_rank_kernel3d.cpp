// The 3D half of finite_rank_kernel.hpp, in its own translation unit: it needs Fft3D (FFTW),
// and a static library pulls an object file whole, so keeping it apart lets a 1D-only
// application (apps/slit) link the 1D half without FFTW.
#include "finite_rank_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cdft {
namespace {
[[maybe_unused]] double cell_sinc(double x) { return (std::fabs(x) < 1e-12) ? 1.0 : std::sin(x) / x; }
constexpr double kPi = 3.14159265358979323846;
}  // namespace

FiniteRankStore3D::FiniteRankStore3D(const Grid3D& grid,
                                     std::shared_ptr<const fmsa_frk::FiniteRankC1> frk,
                                     const std::vector<std::vector<std::size_t>>& groups, double r_cut)
    : SpectrumStore3D(grid, frk->n_species(), groups.size() + 1), frk_(std::move(frk)) {
    if (!(r_cut > 0.0)) throw std::invalid_argument("FiniteRankStore3D: r_cut must be > 0");
    // ── spectra in closed form; k = 0 is the moment (pieces_hat returns it there) ──
    const int ns = n_species();
    for (std::size_t t = 0; t < size(); ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                px::Pieces C;
                if (t + 1 < size()) {
                    for (std::size_t p : groups[t])
                        C = px::scale_add(C, frk_->key(p).core[static_cast<std::size_t>(i) * ns + j], 1.0);
                } else {
                    C = frk_->exterior(i, j, r_cut);
                }
                if (C.empty()) continue;
                // MINUS: the engine's kernels are minus the DCF (KernelSource::kRdaKernel).
                set_moment(t, i, j, -fmsa_frk::pieces_moment(C));
                for (std::size_t c = 0; c < kclasses(); ++c)
                    set_class_spectrum(t, i, j, c, -fmsa_frk::pieces_hat(C, classes().class_k(c)));
            }
    finalise();
}

FiniteRankStore3D::FiniteRankStore3D(const FiniteRankStore3D& like,
                                     const std::vector<std::vector<double>>& basis)
    : SpectrumStore3D(like, basis.size()), frk_(like.frk_) {
    const int ns = n_species();
    // the class holding k = 0 (its moment)
    const std::size_t c0 = static_cast<std::size_t>(point_class()[0]);
    for (std::size_t t = 0; t < size(); ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                for (std::size_t c = 0; c < kclasses(); ++c) {
                    // symmetric to rounding by construction; make it exact
                    const double v =
                        0.5 * (basis[t][(static_cast<std::size_t>(i) * ns + j) * kclasses() + c]
                             + basis[t][(static_cast<std::size_t>(j) * ns + i) * kclasses() + c]);
                    set_class_spectrum(t, i, j, c, v);
                }
                set_moment(t, i, j, class_spectrum(t, i, j, c0));
            }
    finalise();
}

bool make_finite_rank_rung(const Grid3D& grid, const FMSA_YK_dp& f, double r_cut,
                           std::vector<std::unique_ptr<TailBackend>>& tables,
                           std::unique_ptr<SeparableWeights>& weights,
                           std::vector<double>& nodes, FiniteRankCompression* comp, fmsa_frk::Basis basis) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f, basis);
    auto groups = finite_rank_groups(*frk);
    auto store = std::make_shared<const FiniteRankStore3D>(grid, frk, groups, r_cut);
    const int ns = store->n_species();
    // the rung's adjoint needs symmetric kernel matrices (see the header)
    for (std::size_t t = 0; t < store->size(); ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = i + 1; j < ns; ++j)
                for (std::size_t q = 0; q < store->kpoints(); ++q) {
                    const double a = store->spectrum(t, i, j, q), b = store->spectrum(t, j, i, q);
                    if (std::fabs(a - b) > 1e-10 * std::max(1.0, std::fabs(a))) return false;
                }
    tables.clear();
    nodes.clear();
    if (comp && comp->eps > 0.0) {
        auto exact = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
        const std::size_t npair = static_cast<std::size_t>(ns) * ns, ncls = store->kclasses();
        std::vector<std::vector<double>> feat(store->size(), std::vector<double>(npair * ncls));
        for (std::size_t t = 0; t < store->size(); ++t)
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < ns; ++j)
                    for (std::size_t c = 0; c < ncls; ++c)
                        feat[t][(static_cast<std::size_t>(i) * ns + j) * ncls + c] = store->class_spectrum(t, i, j, c);
        const auto counts = store->class_counts();
        std::vector<double> weight(npair * ncls);
        for (std::size_t p = 0; p < npair; ++p)
            for (std::size_t c = 0; c < ncls; ++c) weight[p * ncls + c] = std::sqrt(static_cast<double>(counts[c]));
        std::vector<std::vector<double>> C;
        const auto basis = compress_finite_rank(*exact, ns, exact->sigma3(), feat, weight, *comp, C);
        const auto cstore = std::make_shared<const FiniteRankStore3D>(*store, basis);
        const auto cbatch = std::make_shared<const FiniteRankBatch3D>(grid, cstore);
        for (std::size_t t = 0; t < cstore->size(); ++t) {
            tables.push_back(std::make_unique<FiniteRankTable3D>(cbatch, t, r_cut));
            nodes.push_back(static_cast<double>(t));
        }
        weights = std::make_unique<CompressedFiniteRankWeights>(std::move(exact), std::move(C));
        return true;
    }
    const auto batch = std::make_shared<const FiniteRankBatch3D>(grid, store);
    for (std::size_t t = 0; t < store->size(); ++t) {
        tables.push_back(std::make_unique<FiniteRankTable3D>(batch, t, r_cut));
        nodes.push_back(static_cast<double>(t));
    }
    weights = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
    return true;
}

void make_finite_rank_cell_rda(const Grid3D& grid, const FMSA_YK_dp& f, double r_cut,
                           std::vector<std::unique_ptr<TailBackend>>& tables,
                           std::unique_ptr<SeparableWeights>& weights,
                           std::vector<double>& nodes) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f);
    // The same transpose groups the ordinary rung tables: a group's two keys share one scalar
    // lambda, so symmetrising the group's summed kernel is symmetrising each key separately.
    auto groups = finite_rank_groups(*frk);
    auto store = std::make_shared<const FiniteRankStore3D>(grid, frk, groups, r_cut);
    const auto batch = std::make_shared<const FiniteRankBatch3D>(grid, store);
    tables.clear();
    nodes.clear();
    for (std::size_t t = 0; t < store->size(); ++t) {
        tables.push_back(std::make_unique<FiniteRankTable3D>(batch, t, r_cut, true));
        nodes.push_back(static_cast<double>(t));
    }
    weights = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
}

namespace {
/// The UNNORMALISED radial Mayer-correction spectrum of pair (pi, pj) on the classes of `grid`; `moment` = its k = 0
/// value, R_pipj(0) = 4 pi Int r^2 q dr.
std::vector<double> mayer_spectrum_3d(const KClasses3D& kc, const fmsa_frk::FiniteRankC1& frk, const BulkModel& model,
                                      double r_cut, int pi, int pj, double& moment) {
    const double R = frk.radius(pi, pj);
    if (!(r_cut > R)) throw std::invalid_argument("mayer_spectrum_3d: need r_cut > R");
    const int n = 40000;   // even
    const double h = (r_cut - R) / n;
    std::vector<double> r(static_cast<std::size_t>(n) + 1), wq(static_cast<std::size_t>(n) + 1);
    for (int k = 0; k <= n; ++k) {
        const double rr = R + k * h, bu = model.beta_u_tail(pi, pj, rr);
        const double simpson = (k == 0 || k == n) ? 1.0 : (k % 2 ? 4.0 : 2.0);
        r[static_cast<std::size_t>(k)] = rr;
        wq[static_cast<std::size_t>(k)] = 4.0 * kPi * simpson * h / 3.0 * rr * rr * (1.0 - bu - std::exp(-bu));
    }
    std::vector<double> out(kc.size(), 0.0);
    for (std::size_t c = 0; c < kc.size(); ++c) {
        const double kk = kc.class_k(c);
        double acc = 0.0;
        if (kk == 0.0)
            for (std::size_t q = 0; q < r.size(); ++q) acc += wq[q];
        else
            for (std::size_t q = 0; q < r.size(); ++q) acc += wq[q] * std::sin(kk * r[q]) / (kk * r[q]);
        out[c] = acc;
    }
    moment = 0.0;
    for (double w : wq) moment += w;
    if (!(std::fabs(moment) > 0.0)) throw std::logic_error("mayer_spectrum_3d: zero moment");
    return out;
}
}  // namespace

std::unique_ptr<TailBackend> make_mayer_shape_3d(const Grid3D& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, int pi, int pj) {
    const fmsa_frk::FiniteRankC1 frk(f, fmsa_frk::Basis::kChannels);
    const int ns = model.n_species();
    if (pi < 0 || pj < 0 || pi >= ns || pj >= ns) throw std::invalid_argument("make_mayer_shape_3d: bad pair");
    const KClasses3D kc(grid);
    double m = 0.0;
    std::vector<double> sp = mayer_spectrum_3d(kc, frk, model, r_cut, pi, pj, m);
    for (double& v : sp) v /= m;
    auto t = make_diagonal_spectrum_tables(grid, ns, {sp}, r_cut);
    return std::move(t[0]);
}

std::unique_ptr<TailBackend> make_sstar_shape_3d(const Grid3D& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, const std::vector<std::unique_ptr<TailBackend>>& tables,
                                                 const SeparableWeights& weights, std::vector<double>* report,
                                                 const double* fk_hess0) {
    const fmsa_frk::FiniteRankC1 frk(f, fmsa_frk::Basis::kChannels);
    const int ns = model.n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns);
    std::vector<double> zero(nsz, 0.0), HE(nsz * nsz, 0.0), lam(weights.size(), 0.0);
    if (!model.beta_f_tail_hess(zero.data(), HE.data()))
        throw std::invalid_argument("make_sstar_shape_3d: S_* needs the model's analytic beta_f_tail_hess at zero density");
    weights.eval(zero.data(), lam.data(), nullptr, nullptr);
    if (lam.size() != tables.size()) throw std::invalid_argument("make_sstar_shape_3d: one weight per table");
    const KClasses3D kc(grid);
    std::vector<std::vector<double>> shapes;
    std::vector<double> raw;
    if (report) report->clear();
    for (int i = 0; i < ns; ++i)
        for (int j = i; j < ns; ++j) {
            double K0 = 0.0;
            if (fk_hess0) K0 = fk_hess0[static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)];
            else
                for (std::size_t t = 0; t < tables.size(); ++t) K0 += lam[t] * tables[t]->moment(i, j);
            const double M0 = HE[static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)] - K0;
            double R0 = 0.0;
            std::vector<double> sp = mayer_spectrum_3d(kc, frk, model, r_cut, i, j, R0);
            for (double& v : sp) v /= R0;
            shapes.push_back(std::move(sp));
            raw.push_back((i == j ? 1.0 : 2.0) * M0 * R0);
            if (report) { report->push_back(M0); report->push_back(R0); }
        }
    double tot = 0.0;
    for (double x : raw) tot += x;
    if (!(std::fabs(tot) > 0.0)) throw std::logic_error("make_sstar_shape_3d: zero normalisation");
    std::vector<double> S(shapes[0].size(), 0.0);
    for (std::size_t p = 0; p < shapes.size(); ++p) {
        const double wgt = raw[p] / tot;
        if (report) report->push_back(wgt);
        for (std::size_t q = 0; q < S.size(); ++q) S[q] += wgt * shapes[p][q];
    }
    auto t = make_diagonal_spectrum_tables(grid, ns, {S}, r_cut);
    return std::move(t[0]);
}

}  // namespace cdft
