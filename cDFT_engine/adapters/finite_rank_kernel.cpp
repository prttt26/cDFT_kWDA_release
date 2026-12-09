#include "finite_rank_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <map>
#include <stdexcept>

#include <Eigen/Dense>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

std::vector<std::vector<std::size_t>> finite_rank_groups(const fmsa_frk::FiniteRankC1& frk) {
    std::vector<std::vector<std::size_t>> groups;
    std::vector<char> taken(frk.size(), 0);
    for (std::size_t p = 0; p < frk.size(); ++p) {
        if (taken[p]) continue;
        const std::size_t q = frk.transpose_partner(p);
        if (q >= frk.size() || frk.transpose_partner(q) != p)
            throw std::logic_error("finite_rank_groups: a key without a reciprocal transpose partner; "
                                   "the tables could not be made symmetric");
        taken[p] = 1;
        if (q == p) {
            groups.push_back({p});
        } else {
            taken[q] = 1;
            groups.push_back({p, q});
        }
    }
    return groups;
}

FiniteRankWeights::FiniteRankWeights(std::shared_ptr<const fmsa_frk::FiniteRankC1> frk,
                                     std::vector<std::vector<std::size_t>> groups)
    : frk_(std::move(frk)), groups_(std::move(groups)) {
    for (int i = 0; i < frk_->n_species(); ++i) {
        const double s = frk_->radius(i, i);
        sigma3_.push_back(s * s * s);
    }
    for (const auto& grp : groups_) reps_.push_back(grp.at(0));
}

void FiniteRankWeights::eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const {
    const int ns = frk_->n_species();
    double eta = 0.0;
    for (int i = 0; i < ns; ++i) eta += kPi / 6.0 * rhobar[i] * sigma3_[static_cast<std::size_t>(i)];
    max_eta_ = std::max(max_eta_, eta);
    // one representative per transpose group, written straight into rows 0..G-1 (the scalar is the
    // same for every member); row G is the exterior with weight 1
    const std::size_t G = groups_.size();
    if (dlam || d2lam)
        frk_->g_jet(rhobar, lam, dlam, d2lam, reps_.data(), G);
    else
        frk_->g(rhobar, lam, reps_.data(), G);
    lam[G] = 1.0;
    if (dlam)
        for (int a = 0; a < ns; ++a) dlam[G * ns + a] = 0.0;
    if (d2lam)
        for (int q = 0; q < ns * ns; ++q) d2lam[G * ns * ns + q] = 0.0;
}

bool FiniteRankWeights::eval3(const double* rhobar, double* lam, double* dlam, double* d2lam, double* d3lam) const {
    const int ns = frk_->n_species();
    double eta = 0.0;
    for (int i = 0; i < ns; ++i) eta += kPi / 6.0 * rhobar[i] * sigma3_[static_cast<std::size_t>(i)];
    max_eta_ = std::max(max_eta_, eta);
    const std::size_t G = groups_.size(), n3 = static_cast<std::size_t>(ns) * ns * ns;
    frk_->g_jet3(rhobar, lam, dlam, d2lam, d3lam, reps_.data(), G);
    lam[G] = 1.0;
    if (dlam)
        for (int a = 0; a < ns; ++a) dlam[G * ns + a] = 0.0;
    if (d2lam)
        for (int q = 0; q < ns * ns; ++q) d2lam[G * ns * ns + q] = 0.0;
    if (d3lam)
        for (std::size_t q = 0; q < n3; ++q) d3lam[G * n3 + q] = 0.0;
    return true;
}

bool FiniteRankWeights::closed_form_ray(int n_species) const {
    return closed_ray_on_ && n_species >= 2 && frk_->basis() == fmsa_frk::Basis::kChannels;
}

void FiniteRankWeights::ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam,
                                      double* dF, double* d2Lam, double* d2F) const {
    if (closed_form_ray(n_species)) {
        const std::size_t G = groups_.size(), nsz = static_cast<std::size_t>(n_species);
        // rows 0..G-1: one representative per transpose group (as eval); row G: the exterior, lambda = 1
        if (frk_->ray_integrals(s, Lam, F, dLam, dF, d2Lam, d2F, reps_.data(), G)) {
            Lam[G] = 1.0;
            F[G] = 0.5;
            for (std::size_t a = 0; a < nsz; ++a) {
                if (dLam) dLam[G * nsz + a] = 0.0;
                if (dF) dF[G * nsz + a] = 0.0;
            }
            for (std::size_t q = 0; q < nsz * nsz; ++q) {
                if (d2Lam) d2Lam[G * nsz * nsz + q] = 0.0;
                if (d2F) d2F[G * nsz * nsz + q] = 0.0;
            }
            return;
        }
    }
    SeparableWeights::ray_integrals(s, n_species, Lam, F, dLam, dF, d2Lam, d2F);
}

bool FiniteRankWeights::ray_F_high(const double* s, int n_species, double* F, double* dF, double* d2F, double* d3F,
                                   double* d4F) const {
    if (!closed_form_ray(n_species)) return false;
    const std::size_t G = groups_.size(), nsz = static_cast<std::size_t>(n_species);
    if (!frk_->ray_F_high(s, F, dF, d2F, d3F, d4F, reps_.data(), G)) return false;
    // row G, the exterior: lambda = 1, so F = 1/2 and every derivative 0
    if (F) F[G] = 0.5;
    std::size_t len = nsz;
    for (double* d : {dF, d2F, d3F, d4F}) {
        if (d) std::fill(d + G * len, d + (G + 1) * len, 0.0);
        len *= nsz;
    }
    return true;
}

bool FiniteRankWeights::prepare_ray_bulk(int n_species, const double* mom) {
    if (!closed_form_ray(n_species)) return false;
    const std::size_t G = groups_.size(), n2 = static_cast<std::size_t>(n_species) * static_cast<std::size_t>(n_species);
    ray_bulk_ = frk_->make_ray_bulk(reps_.data(), G, mom, mom + G * n2);
    return ray_bulk_.ready;
}

bool FiniteRankWeights::ray_bulk(const double* s, int n_species, double* f, double* g, double* H, double* T3,
                                 double* Q4) const {
    if (!closed_form_ray(n_species) || !ray_bulk_.ready) return false;
    return frk_->ray_bulk_eval(ray_bulk_, s, f, g, H, T3, Q4);
}

bool CompressedFiniteRankWeights::closed_form_ray(int n_species) const {
    return closed_ray_on_ && exact_->closed_form_ray(n_species);
}

void CompressedFiniteRankWeights::ray_integrals(const double* s, int n_species, double* Lam, double* F, double* dLam,
                                                double* dF, double* d2Lam, double* d2F) const {
    if (!closed_form_ray(n_species)) {
        SeparableWeights::ray_integrals(s, n_species, Lam, F, dLam, dF, d2Lam, d2F);
        return;
    }
    // the ray integral is linear in the weights: map the exact provider's integrals through C, as eval maps lambda
    const std::size_t M = exact_->size(), nsp = static_cast<std::size_t>(n_species);
    thread_local std::vector<double> l, f, dl, df, d2l, d2f;
    l.resize(M);
    f.resize(M);
    if (dLam) dl.resize(M * nsp);
    if (dF) df.resize(M * nsp);
    if (d2Lam) d2l.resize(M * nsp * nsp);
    if (d2F) d2f.resize(M * nsp * nsp);
    exact_->ray_integrals(s, n_species, l.data(), f.data(), dLam ? dl.data() : nullptr, dF ? df.data() : nullptr,
                          d2Lam ? d2l.data() : nullptr, d2F ? d2f.data() : nullptr);
    const auto map = [&](const std::vector<double>& src, double* dst, std::size_t width) {
        for (std::size_t r = 0; r < rank_; ++r)
            for (std::size_t q = 0; q < width; ++q) {
                double acc = 0.0;
                for (std::size_t t = 0; t < M; ++t) acc += src[t * width + q] * C_[t][r];
                dst[r * width + q] = acc;
            }
    };
    map(l, Lam, 1);
    map(f, F, 1);
    if (dLam) map(dl, dLam, nsp);
    if (dF) map(df, dF, nsp);
    if (d2Lam) map(d2l, d2Lam, nsp * nsp);
    if (d2F) map(d2f, d2F, nsp * nsp);
}

CompressedFiniteRankWeights::CompressedFiniteRankWeights(std::unique_ptr<FiniteRankWeights> exact,
                                                         std::vector<std::vector<double>> C)
    : exact_(std::move(exact)), C_(std::move(C)), rank_(C_.empty() ? 0 : C_[0].size()) {}

void CompressedFiniteRankWeights::eval(const double* rhobar, double* lam, double* dlam, double* d2lam) const {
    const std::size_t M = exact_->size();
    thread_local std::vector<double> l, dl, d2l;
    l.resize(M);
    const std::size_t nsp = static_cast<std::size_t>(exact_->n_species());
    if (dlam) dl.resize(M * nsp);
    if (d2lam) d2l.resize(M * nsp * nsp);
    exact_->eval(rhobar, l.data(), dlam ? dl.data() : nullptr, d2lam ? d2l.data() : nullptr);
    for (std::size_t r = 0; r < rank_; ++r) {
        double acc = 0.0;
        for (std::size_t t = 0; t < M; ++t) acc += l[t] * C_[t][r];
        lam[r] = acc;
        if (dlam)
            for (std::size_t a = 0; a < nsp; ++a) {
                double da = 0.0;
                for (std::size_t t = 0; t < M; ++t) da += dl[t * nsp + a] * C_[t][r];
                dlam[r * nsp + a] = da;
            }
        if (d2lam)
            for (std::size_t q = 0; q < nsp * nsp; ++q) {
                double dq = 0.0;
                for (std::size_t t = 0; t < M; ++t) dq += d2l[t * nsp * nsp + q] * C_[t][r];
                d2lam[r * nsp * nsp + q] = dq;
            }
    }
}

bool CompressedFiniteRankWeights::eval3(const double* rhobar, double* lam, double* dlam, double* d2lam,
                                        double* d3lam) const {
    const std::size_t M = exact_->size();
    const std::size_t nsp = static_cast<std::size_t>(exact_->n_species()), n3 = nsp * nsp * nsp;
    thread_local std::vector<double> l, dl, d2l, d3l;
    l.resize(M);
    dl.resize(M * nsp);
    d2l.resize(M * nsp * nsp);
    d3l.resize(M * n3);
    exact_->eval3(rhobar, l.data(), dl.data(), d2l.data(), d3l.data());
    for (std::size_t r = 0; r < rank_; ++r) {
        double acc = 0.0;
        for (std::size_t t = 0; t < M; ++t) acc += l[t] * C_[t][r];
        if (lam) lam[r] = acc;
        if (dlam)
            for (std::size_t a = 0; a < nsp; ++a) {
                double da = 0.0;
                for (std::size_t t = 0; t < M; ++t) da += dl[t * nsp + a] * C_[t][r];
                dlam[r * nsp + a] = da;
            }
        if (d2lam)
            for (std::size_t q = 0; q < nsp * nsp; ++q) {
                double dq = 0.0;
                for (std::size_t t = 0; t < M; ++t) dq += d2l[t * nsp * nsp + q] * C_[t][r];
                d2lam[r * nsp * nsp + q] = dq;
            }
        if (d3lam)
            for (std::size_t q = 0; q < n3; ++q) {
                double dq = 0.0;
                for (std::size_t t = 0; t < M; ++t) dq += d3l[t * n3 + q] * C_[t][r];
                d3lam[r * n3 + q] = dq;
            }
    }
    return true;
}

std::vector<std::vector<double>> compress_finite_rank(const FiniteRankWeights& exact, int n_species,
                                                     const std::vector<double>& sigma3,
                                                     const std::vector<std::vector<double>>& features,
                                                     const std::vector<double>& weight, FiniteRankCompression& comp,
                                                     std::vector<std::vector<double>>& C) {
    const std::size_t M = features.size(), F = weight.size();
    constexpr double kPi6 = 3.14159265358979323846 / 6.0;
    // ── samples of lambda over total packing <= eta_max, every composition ──
    std::vector<std::vector<double>> rhos;
    const auto add = [&](double eta, const std::vector<double>& phi) {   // phi: volume fractions
        std::vector<double> r(static_cast<std::size_t>(n_species));
        for (int i = 0; i < n_species; ++i)
            r[static_cast<std::size_t>(i)] = eta * phi[static_cast<std::size_t>(i)] / (kPi6 * sigma3[static_cast<std::size_t>(i)]);
        rhos.push_back(r);
    };
    if (n_species == 1) {
        for (int s = 1; s <= 48; ++s) add(comp.eta_max * s / 48.0, {1.0});
    } else if (n_species == 2) {
        for (int s = 1; s <= 24; ++s)
            for (int c = 0; c <= 10; ++c) add(comp.eta_max * s / 24.0, {1.0 - c / 10.0, c / 10.0});
    } else {
        const double g = 0.6180339887498949;
        for (int s = 1; s <= 800; ++s) {
            std::vector<double> phi(static_cast<std::size_t>(n_species));
            double tot = 0.0;
            for (int i = 0; i < n_species; ++i) {
                double x = std::fmod((s + 1) * std::sqrt(2.0 + 3.0 * i) + i * g, 1.0);
                phi[static_cast<std::size_t>(i)] = x;
                tot += x;
            }
            for (double& x : phi) x /= tot;
            add(comp.eta_max * std::fmod(s * g, 1.0), phi);
        }
    }
    const std::size_t S = rhos.size();
    Eigen::MatrixXd L(static_cast<Eigen::Index>(S), static_cast<Eigen::Index>(M));
    std::vector<double> lam(M);
    for (std::size_t s = 0; s < S; ++s) {
        exact.eval(rhos[s].data(), lam.data(), nullptr, nullptr);
        for (std::size_t t = 0; t < M; ++t) L(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(t)) = lam[t];
    }
    Eigen::MatrixXd T(static_cast<Eigen::Index>(M), static_cast<Eigen::Index>(F));
    for (std::size_t t = 0; t < M; ++t)
        for (std::size_t f = 0; f < F; ++f)
            T(static_cast<Eigen::Index>(t), static_cast<Eigen::Index>(f)) = features[t][f] * weight[f];
    const Eigen::MatrixXd Smat = L * T;                           // S x F, the sampled kernels
    // JacobiSVD, not BDCSVD: Eigen 3.4.0's BDCSVD returns wrong singular values on a 264x600 finite-rank
    // compression matrix (sigma_9..11 2.71e-3/2.46e-3/5.8e-5 vs 3.60e-3/5.94e-4/1.81e-4 from LAPACK gesdd/gesvd and
    // JacobiSVD; deterministic, also at -O0).  Found 2026-11-11 (checks), confirmed 2026-11-19; evidence in
    // ops/formal-findings-2026-11-19/frmrda and svdcheck.
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Smat, Eigen::ComputeThinV);
    const Eigen::MatrixXd& V = svd.matrixV();                     // F x min(S, F)
    const Eigen::VectorXd rown = Smat.rowwise().norm();
    const Eigen::Index rmax = std::min<Eigen::Index>(V.cols(), static_cast<Eigen::Index>(M));
    const auto err_at = [&](Eigen::Index r) {
        const Eigen::MatrixXd R = Smat - (Smat * V.leftCols(r)) * V.leftCols(r).transpose();
        double e = 0.0;
        for (Eigen::Index s = 0; s < R.rows(); ++s)
            if (rown(s) > 0.0) e = std::max(e, R.row(s).norm() / rown(s));
        return e;
    };
    // bisection on the rank: the error is monotone in r
    Eigen::Index lo = 1, hi = rmax;
    if (err_at(hi) > comp.eps) lo = hi;
    while (lo < hi) {
        const Eigen::Index mid = (lo + hi) / 2;
        if (err_at(mid) <= comp.eps) hi = mid; else lo = mid + 1;
    }
    const Eigen::Index r = lo;
    comp.tables_before = M;
    comp.tables_after = static_cast<std::size_t>(r);
    comp.max_sample_error = err_at(r);
    const Eigen::MatrixXd Cm = T * V.leftCols(r);                 // M x r
    C.assign(M, std::vector<double>(static_cast<std::size_t>(r)));
    for (std::size_t t = 0; t < M; ++t)
        for (Eigen::Index j = 0; j < r; ++j) C[t][static_cast<std::size_t>(j)] = Cm(static_cast<Eigen::Index>(t), j);
    std::vector<std::vector<double>> basis(static_cast<std::size_t>(r), std::vector<double>(F));
    for (Eigen::Index j = 0; j < r; ++j)
        for (std::size_t f = 0; f < F; ++f)
            basis[static_cast<std::size_t>(j)][f] = weight[f] > 0.0 ? V(static_cast<Eigen::Index>(f), j) / weight[f] : 0.0;
    return basis;
}

void finite_rank_stencil_1d(const fmsa_frk::FiniteRankC1& frk, const std::vector<std::size_t>& group,
                            double dz, double r_cut, int& half, std::vector<double>& K,
                            std::vector<double>& moment) {
    if (!(r_cut > 0.0) || !(dz > 0.0)) throw std::invalid_argument("finite_rank_stencil_1d: bad r_cut or dz");
    const int ns = frk.n_species();
    half = static_cast<int>(std::floor(r_cut / dz + 0.5)) + 1;   // as TailConvolution
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    K.assign(static_cast<std::size_t>(ns * ns) * w, 0.0);
    moment.assign(static_cast<std::size_t>(ns * ns), 0.0);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            px::Pieces C;
            if (group.empty()) {
                C = frk.exterior(i, j, r_cut);
            } else {
                for (std::size_t p : group)
                    C = px::scale_add(C, fmsa_frk::clip(frk.key(p).core[static_cast<std::size_t>(i) * ns + j], 0.0, r_cut), 1.0);
            }
            if (C.empty()) continue;
            double m = 0.0;
            for (int d = half; d >= 0; --d) {
                const double lo = (d == 0) ? 0.0 : (d - 0.5) * dz;
                const double hi = std::min((d + 0.5) * dz, r_cut);
                if (!(hi > lo)) continue;
                const double inner = fmsa_frk::pieces_tmoment(C, lo, hi, 1) - lo * fmsa_frk::pieces_tmoment(C, lo, hi, 0);
                const double outer = fmsa_frk::pieces_tmoment(C, hi, r_cut, 0);
                const double Jd = -(inner + (hi - lo) * outer);
                const double v = (d == 0) ? 2.0 * Jd : Jd;
                const std::size_t base = (static_cast<std::size_t>(i) * ns + j) * w;
                K[base + static_cast<std::size_t>(d + half)] = v;
                if (d > 0) K[base + static_cast<std::size_t>(half - d)] = v;
                m += (d == 0) ? v : 2.0 * v;
            }
            moment[static_cast<std::size_t>(i) * ns + j] = m;
        }
}

namespace {
/// The UNNORMALISED planar Mayer-correction stencil of pair (pi, pj): q(r) = 1 - beta u - exp(-beta u) on
/// (R_pipj, r_cut), ubar(z) = 2 pi Int_{max(|z|, R)}^{r_cut} r q dr, integrated over each cell.  Its sum is
/// R_pipj(k = 0) = 4 pi Int r^2 q dr, the pair's zero-density Mayer residual (Codex c9b281c's R_ij(0)).
std::vector<double> mayer_stencil_1d(const Grid1DPlanar& grid, const fmsa_frk::FiniteRankC1& frk, const BulkModel& model,
                                     double r_cut, int pi, int pj, int& half, double& moment) {
    const double R = frk.radius(pi, pj), dz = grid.dz();
    if (!(r_cut > R) || !(dz > 0.0)) throw std::invalid_argument("mayer_stencil_1d: need r_cut > R and dz > 0");
    const int nr = 400000;
    const double hr = (r_cut - R) / nr;
    std::vector<double> tail(static_cast<std::size_t>(nr) + 1, 0.0);
    auto rq = [&](double r) {
        const double bu = model.beta_u_tail(pi, pj, r);
        return r * (1.0 - bu - std::exp(-bu));
    };
    double prev = rq(r_cut);
    for (int k = nr - 1; k >= 0; --k) {
        const double cur = rq(R + k * hr);
        tail[static_cast<std::size_t>(k)] = tail[static_cast<std::size_t>(k) + 1] + 2.0 * M_PI * 0.5 * (cur + prev) * hr;
        prev = cur;
    }
    auto ubar = [&](double z) {
        const double a = std::fabs(z);
        if (a >= r_cut) return 0.0;
        const double x = (std::max(a, R) - R) / hr;
        const std::size_t k = std::min(static_cast<std::size_t>(x), static_cast<std::size_t>(nr) - 1);
        const double t = x - static_cast<double>(k);
        return (1.0 - t) * tail[k] + t * tail[k + 1];
    };
    half = static_cast<int>(std::floor(r_cut / dz + 0.5)) + 1;   // as TailConvolution
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    std::vector<double> stencil(w, 0.0);
    moment = 0.0;
    const int nsub = 400;   // Simpson per cell
    for (int d = 0; d <= half; ++d) {
        const double lo = (d == 0) ? 0.0 : (d - 0.5) * dz, hi = (d + 0.5) * dz;
        const double h = (hi - lo) / nsub;
        double acc = ubar(lo) + ubar(hi);
        for (int k = 1; k < nsub; ++k) acc += (k % 2 ? 4.0 : 2.0) * ubar(lo + k * h);
        double v = acc * h / 3.0;
        if (d == 0) v *= 2.0;
        stencil[static_cast<std::size_t>(d + half)] = v;
        stencil[static_cast<std::size_t>(half - d)] = v;
        moment += (d == 0) ? v : 2.0 * v;
    }
    if (!(std::fabs(moment) > 0.0)) throw std::logic_error("mayer_stencil_1d: zero moment");
    return stencil;
}

/// One common shape, normalised to 1, on the diagonal of every species.
std::unique_ptr<TailBackend> diagonal_shape_1d(const Grid1DPlanar& grid, int ns, double r_cut, int half,
                                               const std::vector<double>& shape) {
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    std::vector<double> K(static_cast<std::size_t>(ns * ns) * w, 0.0), moment(static_cast<std::size_t>(ns * ns), 0.0);
    for (int i = 0; i < ns; ++i) {
        const std::size_t base = (static_cast<std::size_t>(i) * ns + i) * w;
        for (std::size_t q = 0; q < w; ++q) K[base + q] = shape[q];
        moment[static_cast<std::size_t>(i) * ns + i] = 1.0;
    }
    return std::make_unique<TailConvolution>(grid, ns, r_cut, half, std::move(K), std::move(moment));
}
}  // namespace

std::unique_ptr<TailBackend> make_mayer_shape_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, int pi, int pj) {
    const fmsa_frk::FiniteRankC1 frk(f, fmsa_frk::Basis::kChannels);
    const int ns = model.n_species();
    if (pi < 0 || pj < 0 || pi >= ns || pj >= ns) throw std::invalid_argument("make_mayer_shape_1d: bad pair");
    int half = 0;
    double m = 0.0;
    std::vector<double> st = mayer_stencil_1d(grid, frk, model, r_cut, pi, pj, half, m);
    for (double& v : st) v /= m;
    return diagonal_shape_1d(grid, ns, r_cut, half, st);
}

std::unique_ptr<TailBackend> make_sstar_shape_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, const BulkModel& model,
                                                 double r_cut, const std::vector<std::unique_ptr<TailBackend>>& tables,
                                                 const SeparableWeights& weights, std::vector<double>* report,
                                                 const double* fk_hess0) {
    const fmsa_frk::FiniteRankC1 frk(f, fmsa_frk::Basis::kChannels);
    const int ns = model.n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns);
    // M(0) = Hess f_E(0) - K(k = 0; rho = 0), the zero-density route matrix
    std::vector<double> zero(nsz, 0.0), HE(nsz * nsz, 0.0), lam(weights.size(), 0.0);
    if (!model.beta_f_tail_hess(zero.data(), HE.data()))
        throw std::invalid_argument("make_sstar_shape_1d: S_* needs the model's analytic beta_f_tail_hess at zero density");
    weights.eval(zero.data(), lam.data(), nullptr, nullptr);
    if (lam.size() != tables.size()) throw std::invalid_argument("make_sstar_shape_1d: one weight per table");
    int half = 0;
    std::vector<double> S;
    std::vector<double> raw;
    std::vector<std::vector<double>> shapes;
    if (report) report->clear();
    for (int i = 0; i < ns; ++i)
        for (int j = i; j < ns; ++j) {
            double K0 = 0.0;
            if (fk_hess0) K0 = fk_hess0[static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)];
            else
                for (std::size_t t = 0; t < tables.size(); ++t) K0 += lam[t] * tables[t]->moment(i, j);
            const double M0 = HE[static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)] - K0;
            double R0 = 0.0;
            int h = 0;
            std::vector<double> st = mayer_stencil_1d(grid, frk, model, r_cut, i, j, h, R0);
            if (shapes.empty()) half = h;
            for (double& v : st) v /= R0;   // the normalised pair shape
            shapes.push_back(std::move(st));
            raw.push_back((i == j ? 1.0 : 2.0) * M0 * R0);   // Frobenius: the cross pair counts twice
            if (report) { report->push_back(M0); report->push_back(R0); }
        }
    double tot = 0.0;
    for (double x : raw) tot += x;
    if (!(std::fabs(tot) > 0.0)) throw std::logic_error("make_sstar_shape_1d: zero normalisation");
    S.assign(shapes[0].size(), 0.0);
    for (std::size_t p = 0; p < shapes.size(); ++p) {
        const double wgt = raw[p] / tot;
        if (report) report->push_back(wgt);
        for (std::size_t q = 0; q < S.size(); ++q) S[q] += wgt * shapes[p][q];
    }
    return diagonal_shape_1d(grid, ns, r_cut, half, S);
}

std::function<void(const double*, double*)> finite_rank_k0_target(const FMSA_YK_dp& f, double r_cut) {
    // a planar grid wide enough for every stencil (half-width r_cut); the moments do not depend on it
    const double dz = 0.02;
    const Grid1DPlanar grid(static_cast<int>(std::ceil(4.0 * (r_cut + 2.0) / dz)), dz);
    std::vector<std::unique_ptr<TailBackend>> tabs;
    std::unique_ptr<SeparableWeights> sw;
    std::vector<double> nodes;
    if (!make_finite_rank_rung_1d(grid, f, r_cut, tabs, sw, nodes) || !sw) return {};
    const int ns = fmsa_frk::FiniteRankC1(f, fmsa_frk::Basis::kChannels).n_species();
    const std::size_t T = tabs.size(), ns2 = static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns);
    auto mom = std::make_shared<std::vector<double>>(T * ns2);
    for (std::size_t t = 0; t < T; ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                (*mom)[t * ns2 + static_cast<std::size_t>(i * ns + j)] = tabs[t]->moment(i, j);
    std::shared_ptr<const SeparableWeights> sws(std::move(sw));
    return [sws, mom, T, ns2](const double* rho, double* K0) {
        std::vector<double> lam(T);
        sws->eval(rho, lam.data(), nullptr, nullptr);
        std::fill(K0, K0 + ns2, 0.0);
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam[t] * (*mom)[t * ns2 + q];
    };
}

std::function<double(int, int, double)> finite_rank_core_shape(const FMSA_YK_dp& f) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f, fmsa_frk::Basis::kKeys);
    const int ns = frk->n_species();
    const std::size_t P = frk->size();
    auto gp = std::make_shared<std::vector<double>>(P, 0.0);
    std::vector<double> rho0(static_cast<std::size_t>(ns), 1e-8);
    frk->g(rho0.data(), gp->data());
    auto norm = std::make_shared<std::vector<double>>(static_cast<std::size_t>(ns * ns), 0.0);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            double m = 0.0;
            for (std::size_t p = 0; p < P; ++p) m += (*gp)[p] * frk->core_moment(p, i, j);
            if (!(std::fabs(m) > 0.0) || !std::isfinite(m)) return {};
            (*norm)[static_cast<std::size_t>(i * ns + j)] = m;
        }
    return [frk, gp, norm, ns, P](int i, int j, double k) {
        double h = 0.0;
        for (std::size_t p = 0; p < P; ++p) h += (*gp)[p] * frk->core_hat(p, i, j, k);
        return h / (*norm)[static_cast<std::size_t>(i * ns + j)];
    };
}

std::function<double(int, int, double)> finite_rank_core_shape_template(const FMSA_YK_dp& f,
                                                                        const std::vector<double>& rho0,
                                                                        double band_lo, double band_hi,
                                                                        std::string* why) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f, fmsa_frk::Basis::kKeys);
    const int ns = frk->n_species();
    const std::size_t P = frk->size();
    if (rho0.size() != static_cast<std::size_t>(ns)) {
        if (why) *why = "the template density needs one value per species";
        return {};
    }
    auto gv = std::make_shared<std::vector<double>>(P, 0.0);
    auto gt = std::make_shared<std::vector<double>>(P, 0.0);
    std::vector<double> rv(static_cast<std::size_t>(ns), 1e-8);
    frk->g(rv.data(), gv->data());
    frk->g(rho0.data(), gt->data());
    const std::size_t ns2 = static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns);
    auto nv = std::make_shared<std::vector<double>>(ns2, 0.0);
    auto nt = std::make_shared<std::vector<double>>(ns2, 0.0);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            double a = 0.0, b = 0.0;
            for (std::size_t p = 0; p < P; ++p) {
                a += (*gv)[p] * frk->core_moment(p, i, j);
                b += (*gt)[p] * frk->core_moment(p, i, j);
            }
            if (!(std::fabs(a) > 0.0) || !std::isfinite(a) || !std::isfinite(b) || !(a * b > 0.0)) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "pair %d%d: K_core(0) vacuum %.6g, template %.6g (sign differs)",
                                  i, j, a, b);
                    *why = buf;
                }
                return {};
            }
            (*nv)[static_cast<std::size_t>(i * ns + j)] = a;
            (*nt)[static_cast<std::size_t>(i * ns + j)] = b;
        }
    const bool band = band_hi > band_lo;
    return [frk, gv, gt, nv, nt, ns, P, band, band_lo, band_hi](int i, int j, double k) {
        const std::size_t q = static_cast<std::size_t>(i * ns + j);
        double hv = 0.0, ht = 0.0;
        for (std::size_t p = 0; p < P; ++p) {
            const double c = frk->core_hat(p, i, j, k);
            hv += (*gv)[p] * c;
            ht += (*gt)[p] * c;
        }
        const double sv = hv / (*nv)[q], st = ht / (*nt)[q];
        if (!band) return st;
        return (k >= band_lo && k <= band_hi) ? st : sv;
    };
}

bool make_finite_rank_rung_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, double r_cut,
                              std::vector<std::unique_ptr<TailBackend>>& tables,
                              std::unique_ptr<SeparableWeights>& weights,
                              std::vector<double>& nodes, FiniteRankCompression* comp, fmsa_frk::Basis basis) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f, basis);
    const int ns = frk->n_species();
    auto groups = finite_rank_groups(*frk);
    std::vector<std::vector<double>> Ks, Ms;
    std::vector<int> halves;
    for (std::size_t t = 0; t <= groups.size(); ++t) {
        int half = 0;
        std::vector<double> K, M;
        finite_rank_stencil_1d(*frk, t < groups.size() ? groups[t] : std::vector<std::size_t>{}, grid.dz(),
                               r_cut, half, K, M);
        const std::size_t w = static_cast<std::size_t>(2 * half + 1);
        for (int i = 0; i < ns; ++i)
            for (int j = i + 1; j < ns; ++j)
                for (std::size_t q = 0; q < w; ++q) {
                    const double a = K[(static_cast<std::size_t>(i) * ns + j) * w + q];
                    const double b = K[(static_cast<std::size_t>(j) * ns + i) * w + q];
                    if (std::fabs(a - b) > 1e-10 * std::max(1.0, std::fabs(a))) return false;
                }
        Ks.push_back(std::move(K));
        Ms.push_back(std::move(M));
        halves.push_back(half);
    }
    tables.clear();
    nodes.clear();
    if (comp && comp->eps > 0.0) {
        for (int h : halves)
            if (h != halves[0]) throw std::logic_error("make_finite_rank_rung_1d: stencils of unequal width");
        auto exact = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
        const std::vector<double> weight(Ks[0].size(), 1.0);
        std::vector<std::vector<double>> C;
        const auto basis = compress_finite_rank(*exact, ns, exact->sigma3(), Ks, weight, *comp, C);
        const std::size_t w = static_cast<std::size_t>(2 * halves[0] + 1);
        for (const auto& b : basis) {
            std::vector<double> K = b, mom(static_cast<std::size_t>(ns * ns), 0.0);
            for (int i = 0; i < ns; ++i)
                for (int j = i + 1; j < ns; ++j)   // symmetric to rounding by construction; make it exact
                    for (std::size_t q = 0; q < w; ++q) {
                        const double avg = 0.5 * (K[(static_cast<std::size_t>(i) * ns + j) * w + q]
                                                  + K[(static_cast<std::size_t>(j) * ns + i) * w + q]);
                        K[(static_cast<std::size_t>(i) * ns + j) * w + q] = avg;
                        K[(static_cast<std::size_t>(j) * ns + i) * w + q] = avg;
                    }
            for (int p = 0; p < ns * ns; ++p)
                for (std::size_t q = 0; q < w; ++q) mom[static_cast<std::size_t>(p)] += K[static_cast<std::size_t>(p) * w + q];
            tables.push_back(std::make_unique<TailConvolution>(grid, ns, r_cut, halves[0], std::move(K), std::move(mom)));
            nodes.push_back(static_cast<double>(nodes.size()));
        }
        weights = std::make_unique<CompressedFiniteRankWeights>(std::move(exact), std::move(C));
        return true;
    }
    for (std::size_t t = 0; t < Ks.size(); ++t) {
        tables.push_back(std::make_unique<TailConvolution>(grid, ns, r_cut, halves[t], std::move(Ks[t]),
                                                           std::move(Ms[t])));
        nodes.push_back(static_cast<double>(t));
    }
    weights = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
    return true;
}

void make_finite_rank_cell_rda_1d(const Grid1DPlanar& grid, const FMSA_YK_dp& f, double r_cut,
                              std::vector<std::unique_ptr<TailBackend>>& tables,
                              std::unique_ptr<SeparableWeights>& weights,
                              std::vector<double>& nodes) {
    auto frk = std::make_shared<const fmsa_frk::FiniteRankC1>(f);
    const int ns = frk->n_species();
    // As in 3D: the transpose groups, whose two keys share one lambda, so symmetrising the group is
    // symmetrising each key.  The exterior is the last table, as `FiniteRankWeights::size()` expects.
    auto groups = finite_rank_groups(*frk);
    tables.clear();
    nodes.clear();
    for (std::size_t t = 0; t <= groups.size(); ++t) {
        int half = 0;
        std::vector<double> K, M;
        const std::vector<std::size_t> exterior;
        finite_rank_stencil_1d(*frk, t < groups.size() ? groups[t] : exterior, grid.dz(), r_cut, half, K, M);
        const std::size_t w = static_cast<std::size_t>(2 * half + 1), n1 = static_cast<std::size_t>(ns);
        std::vector<double> Ks(K.size()), Ms(M.size());
        for (std::size_t i = 0; i < n1; ++i)
            for (std::size_t j = 0; j < n1; ++j) {
                Ms[i * n1 + j] = 0.5 * (M[i * n1 + j] + M[j * n1 + i]);
                for (std::size_t q = 0; q < w; ++q)
                    Ks[(i * n1 + j) * w + q] = 0.5 * (K[(i * n1 + j) * w + q] + K[(j * n1 + i) * w + q]);
            }
        tables.push_back(std::make_unique<TailConvolution>(grid, ns, r_cut, half, std::move(Ks), std::move(Ms)));
        nodes.push_back(static_cast<double>(t));
    }
    weights = std::make_unique<FiniteRankWeights>(frk, std::move(groups));
}

}  // namespace cdft
