#include "cdft/weights.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

void WeightedDensities::resize(int n_cells) {
    n = n_cells;
    const std::size_t s = static_cast<std::size_t>(n_cells);
    n0.assign(s, 0.0);
    n1.assign(s, 0.0);
    n2.assign(s, 0.0);
    n3.assign(s, 0.0);
    for (auto& v : nv1) v.assign(s, 0.0);
    for (auto& v : nv2) v.assign(s, 0.0);
    // Sized unconditionally, so the adjoint can read dphi.m3 etc. without every
    // caller having to know which form filled them.  They stay zero in the
    // vector and Kierlik-Rosinberg forms, where zero is the right answer.
    m3.assign(s, 0.0);
    m2.assign(s, 0.0);
    mM.assign(s, 0.0);
}

void WeightedDensities::zero() {
    std::fill(n0.begin(), n0.end(), 0.0);
    std::fill(n1.begin(), n1.end(), 0.0);
    std::fill(n2.begin(), n2.end(), 0.0);
    std::fill(n3.begin(), n3.end(), 0.0);
    for (auto& v : nv1) std::fill(v.begin(), v.end(), 0.0);
    for (auto& v : nv2) std::fill(v.begin(), v.end(), 0.0);
    std::fill(m3.begin(), m3.end(), 0.0);
    std::fill(m2.begin(), m2.end(), 0.0);
    std::fill(mM.begin(), mM.end(), 0.0);
}

FmtWeights::FmtWeights(const Grid1DPlanar& grid, const std::vector<double>& diameters)
    : grid_(&grid) {
    if (diameters.empty())
        throw std::invalid_argument("FmtWeights: at least one species is required");

    const double h = grid.dz();
    radius_.resize(diameters.size());
    half_.resize(diameters.size());
    offset_.resize(diameters.size());

    std::size_t total = 0;
    for (std::size_t i = 0; i < diameters.size(); ++i) {
        if (!(diameters[i] > 0.0))
            throw std::invalid_argument("FmtWeights: diameters must be > 0");
        radius_[i] = 0.5 * diameters[i];
        // A cell at offset d spans s in [(d-1/2)h, (d+1/2)h]; it overlaps
        // [-R, R] only while (|d| - 1/2) h < R.
        half_[i] = static_cast<int>(std::floor(radius_[i] / h + 0.5)) + 1;
        offset_[i] = total;
        total += static_cast<std::size_t>(2 * half_[i] + 1);
    }

    A0_.assign(total, 0.0);
    A1_.assign(total, 0.0);
    A2_.assign(total, 0.0);
    A3_.assign(total, 0.0);
    Av1_.assign(total, 0.0);
    Av2_.assign(total, 0.0);

    for (std::size_t i = 0; i < diameters.size(); ++i) {
        const double R = radius_[i];
        for (int d = -half_[static_cast<std::size_t>(i)];
             d <= half_[static_cast<std::size_t>(i)]; ++d) {
            // Clip the cell's s-range to the sphere's support.
            const double lo = (d - 0.5) * h, hi = (d + 0.5) * h;
            const double a = std::max(lo, -R), b = std::min(hi, R);
            if (!(b > a)) continue;

            const double L  = b - a;
            const double sq = b * b - a * a;                    // Int 2s ds / 1
            const double cb = (b * b * b - a * a * a) / 3.0;

            const std::size_t q = slot(static_cast<int>(i), d);
            A0_[q]  = L / (2.0 * R);
            A1_[q]  = L / 2.0;
            A2_[q]  = 2.0 * kPi * R * L;
            A3_[q]  = kPi * (R * R * L - cb);
            Av2_[q] = kPi * sq;
            Av1_[q] = sq / (4.0 * R);
        }
    }

    // ── the radius-d (DIAMETER) sphere, for TailWeight::kSphereDiameter ─────
    // Same construction as A3 with R -> d_i: each cell's s-range clipped to the
    // support, then pi (d^2 L - (b^3 - a^3)/3) in closed form.
    half_d_.resize(diameters.size());
    offset_d_.resize(diameters.size());
    std::size_t total_d = 0;
    for (std::size_t i = 0; i < diameters.size(); ++i) {
        half_d_[i] = static_cast<int>(std::floor(diameters[i] / h + 0.5)) + 1;
        offset_d_[i] = total_d;
        total_d += static_cast<std::size_t>(2 * half_d_[i] + 1);
    }
    D3_.assign(total_d, 0.0);
    for (std::size_t i = 0; i < diameters.size(); ++i) {
        const double Rd = diameters[i];
        for (int d = -half_d_[i]; d <= half_d_[i]; ++d) {
            const double lo = (d - 0.5) * h, hi = (d + 0.5) * h;
            const double a = std::max(lo, -Rd), b = std::min(hi, Rd);
            if (!(b > a)) continue;
            D3_[offset_d_[i] + static_cast<std::size_t>(d + half_d_[i])] =
                kPi * (Rd * Rd * (b - a) - (b * b * b - a * a * a) / 3.0);
        }
    }
}

std::size_t FmtWeights::slot(int i, int d) const {
    return offset_[static_cast<std::size_t>(i)]
         + static_cast<std::size_t>(d + half_[static_cast<std::size_t>(i)]);
}

bool FmtWeights::in_stencil(int i, int d) const {
    const int H = half_[static_cast<std::size_t>(i)];
    return d >= -H && d <= H;
}

double FmtWeights::a0(int i, int d) const { return in_stencil(i, d) ? A0_[slot(i, d)] : 0.0; }
double FmtWeights::a1(int i, int d) const { return in_stencil(i, d) ? A1_[slot(i, d)] : 0.0; }
double FmtWeights::a2(int i, int d) const { return in_stencil(i, d) ? A2_[slot(i, d)] : 0.0; }
double FmtWeights::a3(int i, int d) const { return in_stencil(i, d) ? A3_[slot(i, d)] : 0.0; }
double FmtWeights::av1(int i, int d) const { return in_stencil(i, d) ? Av1_[slot(i, d)] : 0.0; }
double FmtWeights::av2(int i, int d) const { return in_stencil(i, d) ? Av2_[slot(i, d)] : 0.0; }

void FmtWeights::weighted_densities(const Field& rho, const Boundary& outside,
                                    WeightedDensities& n) const {
    const int nc = grid_->n();
    const int ns = n_species();
    if (outside.kind == Boundary::Kind::kFixedExterior
        && (static_cast<int>(outside.lo.size()) != ns
            || static_cast<int>(outside.hi.size()) != ns))
        throw std::invalid_argument("FmtWeights: Boundary must have n_species entries");

    n.resize(nc);
    n.zero();

    const bool periodic = outside.kind == Boundary::Kind::kPeriodic;
    for (int i = 0; i < ns; ++i) {
        const int H = half_[static_cast<std::size_t>(i)];
        const double out_lo = periodic ? 0.0 : outside.lo[static_cast<std::size_t>(i)];
        const double out_hi = periodic ? 0.0 : outside.hi[static_cast<std::size_t>(i)];
        for (int k = 0; k < nc; ++k) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sv1 = 0.0, sv2 = 0.0;
            for (int d = -H; d <= H; ++d) {
                const int mm0 = k - d;
                const int m = periodic ? wrap_index(mm0, nc) : mm0;
                // Beyond the box: wrap if periodic, else the fixed exterior.
                const double r = (m < 0) ? out_lo
                               : (m >= nc) ? out_hi
                                           : rho[grid_->index(m, i)];
                if (r == 0.0) continue;
                const std::size_t q = slot(i, d);
                s0  += r * A0_[q];
                s1  += r * A1_[q];
                s2  += r * A2_[q];
                s3  += r * A3_[q];
                sv1 += r * Av1_[q];
                sv2 += r * Av2_[q];
            }
            const std::size_t kk = static_cast<std::size_t>(k);
            n.n0[kk]  += s0;
            n.n1[kk]  += s1;
            n.n2[kk]  += s2;
            n.n3[kk]  += s3;
            n.nv1[2][kk] += sv1;   // planar: only the z component exists
            n.nv2[2][kk] += sv2;
        }
    }
}

void FmtWeights::accumulate_adjoint(const WeightedDensities& dphi,
                                    const Boundary& outside, Field& drho) const {
    const bool periodic = outside.kind == Boundary::Kind::kPeriodic;
    const int nc = grid_->n();
    const int ns = n_species();

    for (int i = 0; i < ns; ++i) {
        const int H = half_[static_cast<std::size_t>(i)];
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            // n_alpha(m) took rho_i(k) with weight A_alpha(m - k), so the
            // transpose sums that same stencil over the OUTPUT index m.
            for (int d = -H; d <= H; ++d) {
                int m = k + d;
                if (periodic) m = wrap_index(m, nc);
                else if (m < 0 || m >= nc) continue;   // no variable outside
                const std::size_t q = slot(i, d);
                const std::size_t mm = static_cast<std::size_t>(m);
                acc += dphi.n0[mm]  * A0_[q]
                     + dphi.n1[mm]  * A1_[q]
                     + dphi.n2[mm]  * A2_[q]
                     + dphi.n3[mm]  * A3_[q]
                     + dphi.nv1[2][mm] * Av1_[q]
                     + dphi.nv2[2][mm] * Av2_[q];
            }
            drho[grid_->index(k, i)] += acc;
        }
    }
}

void FmtWeights::sphere_average(const Field& x, const Boundary& b, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    out.assign(x.size(), 0.0);
    for (int j = 0; j < ns; ++j) {
        const int hw = half_width(j);
        double vol = 0.0;
        for (int d = -hw; d <= hw; ++d) vol += a3(j, d);
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            for (int d = -hw; d <= hw; ++d) {
                const int kk = k + d;
                double val;
                if (kk >= 0 && kk < nc) val = x[grid_->index(kk, j)];
                else if (b.kind == Boundary::Kind::kPeriodic)
                    val = x[grid_->index(wrap_index(kk, nc), j)];
                else val = (kk < 0) ? b.lo[static_cast<std::size_t>(j)]
                                    : b.hi[static_cast<std::size_t>(j)];
                acc += a3(j, d) * val;
            }
            // The cell integrals sum to the sphere volume, so this
            // normalisation is exact ON THE GRID: a uniform density comes back
            // unchanged.
            out[grid_->index(k, j)] = acc / vol;
        }
    }
}

void FmtWeights::sphere_average_diameter(const Field& x, const Boundary& b, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    out.assign(x.size(), 0.0);
    for (int j = 0; j < ns; ++j) {
        const int hw = half_d_[static_cast<std::size_t>(j)];
        const double* st = D3_.data() + offset_d_[static_cast<std::size_t>(j)] + hw;  // st[d], d in [-hw, hw]
        double vol = 0.0;
        for (int d = -hw; d <= hw; ++d) vol += st[d];
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            for (int d = -hw; d <= hw; ++d) {
                const int kk = k + d;
                double val;
                if (kk >= 0 && kk < nc) val = x[grid_->index(kk, j)];
                else if (b.kind == Boundary::Kind::kPeriodic)
                    val = x[grid_->index(wrap_index(kk, nc), j)];
                else val = (kk < 0) ? b.lo[static_cast<std::size_t>(j)]
                                    : b.hi[static_cast<std::size_t>(j)];
                acc += st[d] * val;
            }
            // Normalised by the discrete sum, as sphere_average is: exact on the grid.
            out[grid_->index(k, j)] = acc / vol;
        }
    }
}

void FmtWeights::build_scaled(double lambda) const {
    if (scaled_lambda_ == lambda) return;
    if (!(lambda > 0.0))
        throw std::invalid_argument("FmtWeights: the weight radius scale must be > 0");
    const double h = grid_->dz();
    const std::size_t ns = radius_.size();
    half_s_.resize(ns);
    offset_s_.resize(ns);
    std::size_t total = 0;
    for (std::size_t i = 0; i < ns; ++i) {
        // radius_ is d_i/2, so the radius asked for is 2*lambda*radius_.
        const double Rs = 2.0 * lambda * radius_[i];
        half_s_[i] = static_cast<int>(std::floor(Rs / h + 0.5)) + 1;
        offset_s_[i] = total;
        total += static_cast<std::size_t>(2 * half_s_[i] + 1);
    }
    S3_.assign(total, 0.0);
    for (std::size_t i = 0; i < ns; ++i) {
        const double Rs = 2.0 * lambda * radius_[i];
        for (int d = -half_s_[i]; d <= half_s_[i]; ++d) {
            const double lo = (d - 0.5) * h, hi = (d + 0.5) * h;
            const double a = std::max(lo, -Rs), b = std::min(hi, Rs);
            if (!(b > a)) continue;
            S3_[offset_s_[i] + static_cast<std::size_t>(d + half_s_[i])] =
                kPi * (Rs * Rs * (b - a) - (b * b * b - a * a * a) / 3.0);
        }
    }
    scaled_lambda_ = lambda;
}

void FmtWeights::sphere_average_scaled(double lambda, const Field& x,
                                       const Boundary& b, Field& out) const {
    build_scaled(lambda);
    const int nc = grid_->n(), ns = n_species();
    out.assign(x.size(), 0.0);
    for (int j = 0; j < ns; ++j) {
        const int hw = half_s_[static_cast<std::size_t>(j)];
        const double* st = S3_.data() + offset_s_[static_cast<std::size_t>(j)] + hw;
        double vol = 0.0;
        for (int d = -hw; d <= hw; ++d) vol += st[d];
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            for (int d = -hw; d <= hw; ++d) {
                const int kk = k + d;
                double val;
                if (kk >= 0 && kk < nc) val = x[grid_->index(kk, j)];
                else if (b.kind == Boundary::Kind::kPeriodic)
                    val = x[grid_->index(wrap_index(kk, nc), j)];
                else val = (kk < 0) ? b.lo[static_cast<std::size_t>(j)]
                                    : b.hi[static_cast<std::size_t>(j)];
                acc += st[d] * val;
            }
            out[grid_->index(k, j)] = acc / vol;
        }
    }
}

const FmtWeights::RadiusStencil& FmtWeights::radius_stencil(double R, int deriv) const {
    for (const auto& st : radius_stencils_)
        if (st.radius == R && st.deriv == deriv) return st;
    if (!(R > 0.0)) throw std::invalid_argument("FmtWeights: a sphere radius must be > 0");
    if (deriv != 0 && deriv != 1) throw std::invalid_argument("FmtWeights: deriv must be 0 or 1");
    const double h = grid_->dz();
    RadiusStencil st;
    st.radius = R;
    st.deriv = deriv;
    st.half = static_cast<int>(std::floor(R / h + 0.5)) + 1;
    const std::size_t n = static_cast<std::size_t>(2 * st.half + 1);
    // S(d) = pi Int_cell (R^2 - z^2) dz over the clipped cell, and dS/dR = 2 pi R (b - a), where
    // the moving clip points contribute nothing because the profile vanishes there.
    std::vector<double> S(n, 0.0), dS(n, 0.0);
    double sum = 0.0, dsum = 0.0;
    for (int d = -st.half; d <= st.half; ++d) {
        const double lo = (d - 0.5) * h, hi = (d + 0.5) * h;
        const double a = std::max(lo, -R), b = std::min(hi, R);
        if (!(b > a)) continue;
        const std::size_t q = static_cast<std::size_t>(d + st.half);
        S[q] = kPi * (R * R * (b - a) - (b * b * b - a * a * a) / 3.0);
        dS[q] = 2.0 * kPi * R * (b - a);
    }
    for (std::size_t q = 0; q < n; ++q) { sum += S[q]; dsum += dS[q]; }
    st.w.assign(n, 0.0);
    for (std::size_t q = 0; q < n; ++q)
        st.w[q] = deriv == 0 ? S[q] / sum : (dS[q] * sum - S[q] * dsum) / (sum * sum);
    radius_stencils_.push_back(std::move(st));
    return radius_stencils_.back();
}

std::vector<double> FmtWeights::pair_spectrum(const PairShape& shape) const {
    const int nc = grid_->n(), ns = n_species();
    const double h = grid_->dz();
    const std::size_t n = static_cast<std::size_t>(nc);
    // cos(2 pi m / n) for m = 0..n-1: the kernel's DFT phases by index, so t[d] needs no trigonometric calls
    std::vector<double> ctab(n);
    for (std::size_t m = 0; m < n; ++m) ctab[m] = std::cos(2.0 * kPi * static_cast<double>(m) / static_cast<double>(n));
    std::vector<double> hat(static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns) * n, 0.0), sp(n);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            for (std::size_t q = 0; q < n; ++q) {
                const long qs = q <= n / 2 ? static_cast<long>(q) : static_cast<long>(q) - static_cast<long>(n);
                const double k = 2.0 * kPi * static_cast<double>(qs) / (static_cast<double>(n) * h);
                const double x = 0.5 * k * h;
                const double form = x == 0.0 ? 1.0 : std::sin(x) / x;
                sp[q] = form * shape(i, j, std::fabs(k));
            }
            double* t = hat.data() + (static_cast<std::size_t>(i) * static_cast<std::size_t>(ns)
                                      + static_cast<std::size_t>(j)) * n;
            for (std::size_t d = 0; d < n; ++d) {
                double acc = 0.0;
                for (std::size_t q = 0; q < n; ++q) acc += sp[q] * ctab[(q * d) % n];
                t[d] = acc / static_cast<double>(n);
            }
        }
    return hat;
}

void FmtWeights::spectrum_apply(const double* hat, const double* x, double* out) const {
    const int nc = grid_->n();
    // the kernel is even (t[d] = t[n-d]); find its half width from the tail end
    double tmax = 0.0;
    for (int d = 0; d < nc; ++d) tmax = std::max(tmax, std::fabs(hat[d]));
    int hw = nc / 2;
    while (hw > 0 && std::fabs(hat[hw]) <= 1e-15 * tmax) --hw;
    const bool full = 2 * hw + 1 >= nc;
    for (int k = 0; k < nc; ++k) {
        double acc = 0.0;
        if (full) {
            for (int d = 0; d < nc; ++d) acc += hat[d] * x[wrap_index(k - d, nc)];
        } else {
            for (int d = -hw; d <= hw; ++d) acc += hat[wrap_index(d, nc)] * x[wrap_index(k - d, nc)];
        }
        out[k] = acc;
    }
}

void FmtWeights::sphere_average_radii(const std::vector<double>& radii, int deriv, bool /*cell*/,
                                      const Field& x, const Boundary& b, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    if (static_cast<int>(radii.size()) != ns)
        throw std::invalid_argument("FmtWeights::sphere_average_radii: one radius per species");
    out.assign(x.size(), 0.0);
    for (int j = 0; j < ns; ++j) {
        // copy: a later radius_stencil() call may grow the cache and move its elements
        const RadiusStencil st = radius_stencil(radii[static_cast<std::size_t>(j)], deriv);
        const int hw = st.half;
        const double* w = st.w.data() + hw;
        for (int k = 0; k < nc; ++k) {
            double acc = 0.0;
            for (int d = -hw; d <= hw; ++d) {
                const int kk = k + d;
                double val;
                if (kk >= 0 && kk < nc) val = x[grid_->index(kk, j)];
                else if (b.kind == Boundary::Kind::kPeriodic)
                    val = x[grid_->index(wrap_index(kk, nc), j)];
                else val = (kk < 0) ? b.lo[static_cast<std::size_t>(j)]
                                    : b.hi[static_cast<std::size_t>(j)];
                acc += w[d] * val;
            }
            out[grid_->index(k, j)] = acc;
        }
    }
}

}  // namespace cdft
