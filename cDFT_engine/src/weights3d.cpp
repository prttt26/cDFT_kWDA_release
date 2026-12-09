#include "cdft/weights3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kFourPi = 4.0 * kPi;

/// An FFT convolution is circular; there is no other boundary it can honour,
/// and silently ignoring the caller's request would make a wall calculation
/// wrong in a way no gate here would see.
void require_periodic(const Boundary& b) {
    if (b.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument(
            "FmtWeights3D: an FFT convolution is circular, so the only boundary "
            "it can honour is periodic");
}

/// An odd real periodic kernel has zero coefficient at its own axis's
/// Nyquist mode: on an even lattice, +N/2 and -N/2 are the same mode.
/// Keeping -i*k there breaks Hermitian symmetry and creates a spurious
/// real vector density when FFTW performs c2r.
double vector_wave(const Grid3D& grid, int axis, int kx, int ky, int kz) {
    const int mode = axis == 0 ? kx : axis == 1 ? ky : kz;
    const int extent = axis == 0 ? grid.nx() : axis == 1 ? grid.ny() : grid.nz();
    if (extent % 2 == 0 && mode == extent / 2) return 0.0;
    const Vec3 wave = grid.wavevector(kx, ky, kz);
    return axis == 0 ? wave.x : axis == 1 ? wave.y : wave.z;
}

// ── cell-integrated kernels (FmtQuadrature::kCellIntegrated) ──────────────
//
// Ported from research/positive_weight/cell_kernels.py, which gates them (sums, signs,
// cone, two independent routes to Kv2, dK3/dR = K2).  Archimedes: on the sphere
// dS = R dphi dz, so for each z the slice is a disk / circle of radius
// sqrt(R^2 - z^2) against the cell's (x, y) rectangle, and both the disk-rectangle
// area and the arc-rectangle angle are closed-form.  Only the z integral is numerical.

/// Int_0^u sqrt(r^2 - s^2) ds for 0 <= u <= r.
double half_chord_area(double u, double r) {
    const double c = std::clamp(u / r, -1.0, 1.0);
    return 0.5 * (u * std::sqrt(std::max(r * r - u * u, 0.0)) + r * r * std::asin(c));
}

/// sign(x) sign(y), with 0 for either zero -- an orientation, so a zero-width side
/// contributes nothing.
double orient(double x, double y) {
    const double sx = (x > 0.0) - (x < 0.0), sy = (y > 0.0) - (y < 0.0);
    return sx * sy;
}

/// Signed area of the disk |p| <= r inside [0,x] x [0,y]; inclusion-exclusion over
/// the four corners then gives any rectangle.
double quadrant_area(double x, double y, double r) {
    if (!(r > 0.0)) return 0.0;
    const double s = orient(x, y);
    x = std::fabs(x); y = std::fabs(y);
    const double ustar = std::sqrt(std::max(r * r - y * y, 0.0));   // 0 when y >= r
    const double a = std::min(x, r), b = std::min(a, ustar);
    return s * (y * b + half_chord_area(a, r) - half_chord_area(b, r));
}

double disk_rect_area(double x0, double x1, double y0, double y1, double r) {
    return quadrant_area(x1, y1, r) - quadrant_area(x0, y1, r)
         - quadrant_area(x1, y0, r) + quadrant_area(x0, y0, r);
}

/// Signed angle of the circle |p| = r inside [0,x] x [0,y].
double quadrant_arc(double x, double y, double r) {
    if (!(r > 0.0)) return 0.0;
    const double s = orient(x, y);
    x = std::fabs(x); y = std::fabs(y);
    const double lo = std::acos(std::min(x / r, 1.0));
    const double hi = std::asin(std::min(y / r, 1.0));
    return hi > lo ? s * (hi - lo) : 0.0;
}

double circle_rect_arc(double x0, double x1, double y0, double y1, double r) {
    return quadrant_arc(x1, y1, r) - quadrant_arc(x0, y1, r)
         - quadrant_arc(x1, y0, r) + quadrant_arc(x0, y0, r);
}

/// Tanh-sinh on (-1, 1), step 1/16, |t| <= 3.6: the integrands are analytic between
/// breakpoints with at most sqrt-type endpoint behaviour, which this rule integrates to
/// round-off (step 1/8 vs 1/16 differ by <= 4.4e-16 in the prototype).  `comp` is
/// 1 - |x| formed without cancellation, so nodes next to an endpoint stay inside it.
struct TanhSinh {
    std::vector<double> x, comp, w;
    TanhSinh() {
        constexpr double step = 1.0 / 16.0;
        const int m = static_cast<int>(3.6 / step);
        for (int k = -m; k <= m; ++k) {
            const double t = k * step;
            const double u = 0.5 * kPi * std::sinh(t);
            const double wk = step * 0.5 * kPi * std::cosh(t) / (std::cosh(u) * std::cosh(u));
            const double ck = 2.0 / (std::exp(2.0 * std::fabs(u)) + 1.0);
            if (!(ck > 0.0) || !(wk > 1e-300)) continue;
            x.push_back(std::tanh(u)); comp.push_back(ck); w.push_back(wk);
        }
    }
};

const TanhSinh& tanh_sinh() {
    static const TanhSinh rule;
    return rule;
}

struct CellBox { double lo[3], hi[3]; };

/// K3 and K2 of one cell: the z integral, split wherever the slice radius crosses an
/// edge coordinate or a corner radius of the (x, y) rectangle.
void cell_scalar(const CellBox& c, double R, double& k3, double& k2) {
    k3 = k2 = 0.0;
    // A cell whose closest point only touches the ball has zero volume and
    // sphere area.  Round-off in (D - 1/2)*h can otherwise leave an artificial
    // sliver that the endpoint quadrature amplifies near exact tangency.
    double nearest2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double nearest = std::max({c.lo[a], -c.hi[a], 0.0});
        nearest2 += nearest * nearest;
    }
    if (std::sqrt(nearest2) >= R - 8.0 * std::numeric_limits<double>::epsilon() * R)
        return;
    const double za = std::max(c.lo[2], -R), zb = std::min(c.hi[2], R);
    if (!(zb > za)) return;
    std::vector<double> br{za, zb};
    const double xs[2] = {c.lo[0], c.hi[0]}, ys[2] = {c.lo[1], c.hi[1]};
    std::vector<double> cs{std::fabs(xs[0]), std::fabs(xs[1]), std::fabs(ys[0]), std::fabs(ys[1])};
    for (double xv : xs)
        for (double yv : ys) cs.push_back(std::hypot(xv, yv));
    for (double cv : cs)
        if (cv < R) {
            const double zc = std::sqrt(R * R - cv * cv);
            for (double v : {-zc, zc})
                if (v > za && v < zb) br.push_back(v);
        }
    std::sort(br.begin(), br.end());
    const TanhSinh& ts = tanh_sinh();
    for (std::size_t p = 0; p + 1 < br.size(); ++p) {
        const double a = br[p], b = br[p + 1];
        if (!(b > a)) continue;
        const double half = 0.5 * (b - a);
        for (std::size_t q = 0; q < ts.x.size(); ++q) {
            const double z = ts.x[q] < 0.0 ? a + half * ts.comp[q] : b - half * ts.comp[q];
            const double wq = ts.w[q] * half;
            const double rho = std::sqrt(std::max(R * R - z * z, 0.0));
            k3 += wq * disk_rect_area(xs[0], xs[1], ys[0], ys[1], rho);
            k2 += wq * R * circle_rect_arc(xs[0], xs[1], ys[0], ys[1], rho);
        }
    }
}

/// Kv2 of one cell by the divergence theorem, closed form: Int_cell -grad Theta(R-r)
/// = (area of the ball in the low face) - (area in the high face), per axis.
void cell_vector(const CellBox& c, double R, double v[3]) {
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, d = (a + 2) % 3;
        auto face = [&](double coord) {
            const double r2 = R * R - coord * coord;
            return r2 > 0.0 ? disk_rect_area(c.lo[b], c.hi[b], c.lo[d], c.hi[d], std::sqrt(r2)) : 0.0;
        };
        v[a] = face(c.lo[a]) - face(c.hi[a]);
    }
}

}  // namespace

const char* name(FmtQuadrature q) {
    switch (q) {
        case FmtQuadrature::kFourier:         return "fourier";
        case FmtQuadrature::kCellIntegrated:  return "cell";
    }
    return "?";
}

FmtWeights3D::FmtWeights3D(const Grid3D& grid, const std::vector<double>& diameters,
                           FmtForm form, FmtQuadrature quadrature)
    : grid_(&grid), fft_(grid), form_(form), quad_(quadrature) {
    if (quad_ == FmtQuadrature::kCellIntegrated && form_ != FmtForm::kVector)
        throw std::invalid_argument(
            "FmtWeights3D: cell-integrated weights are defined for the vector form only");
    for (double d : diameters) {
        if (!(d > 0.0)) throw std::invalid_argument("FmtWeights3D: diameter must be > 0");
        radius_.push_back(0.5 * d);
    }
    const int ns = n_species();
    nk_ = fft_.spectrum_size();
    w2hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    w3hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    wcorhat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    if (form_ == FmtForm::kScalarKR) {
        w0hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
        w1hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    }
    if (form_ == FmtForm::kScalarLaplacian) {
        w3lap_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
        w2lap_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    }

    const int nx = grid.nx(), ny = grid.ny(), nzc = grid.nz() / 2 + 1;
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q =
                    (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                const Vec3 kv = grid.wavevector(kx, ky, kz);
                const double k = std::sqrt(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z);
                const double form = sinc(0.5 * kv.x * grid.dx())
                                  * sinc(0.5 * kv.y * grid.dy())
                                  * sinc(0.5 * kv.z * grid.dz());

                for (int i = 0; i < ns; ++i) {
                    const double R = radius_[static_cast<std::size_t>(i)];
                    const double x = k * R;
                    double w2, w3;
                    if (x < 1e-4) {
                        // Series, not the closed forms.  w3hat is
                        // (tiny difference)/(tiny cube): at x = 1e-4 the closed
                        // form has already lost ~8 digits to cancellation, and
                        // at x = 0 it is 0/0.  k = 0 is the compressibility.
                        w3 = (kFourPi * R * R * R / 3.0) * (1.0 - 0.1 * x * x);
                        w2 = (kFourPi * R * R) * (1.0 - x * x / 6.0);
                    } else {
                        w3 = kFourPi * (std::sin(x) - x * std::cos(x)) / (k * k * k);
                        w2 = kFourPi * R * std::sin(x) / k;
                    }
                    w2hat_[slot(i, q)] = w2 * form;
                    w3hat_[slot(i, q)] = w3 * form;

                    // The NORMALISED sphere of radius d = 2R, which is w3hat at
                    // twice the radius divided by that sphere's volume:
                    //   3 (sin y - y cos y) / y^3,   y = k d = 2x.
                    // Written from y rather than reusing w3 because w3 was
                    // evaluated at R; the two differ by more than a constant.
                    // Same cancellation as w3hat, so the same series threshold.
                    const double y = 2.0 * x;
                    wcorhat_[slot(i, q)] =
                        form * ((y < 1e-4) ? (1.0 - y * y / 10.0)
                                           : 3.0 * (std::sin(y) - y * std::cos(y))
                                                 / (y * y * y));

                    if (form_ == FmtForm::kScalarLaplacian) {
                        // -k^2 times the SAME w3/w2, so no new small-k series
                        // is needed: whatever cancellation w3hat had was dealt
                        // with above, and multiplying by -k^2 introduces none.
                        // Both vanish at k = 0, which is why all three
                        // Laplacian densities are zero in a uniform fluid.
                        const double k2 = k * k;
                        w3lap_[slot(i, q)] = -k2 * w3 * form;
                        w2lap_[slot(i, q)] = -k2 * w2 * form;
                        continue;
                    }
                    if (form_ != FmtForm::kScalarKR) continue;
                    // ── Kierlik-Rosinberg's n0 and n1 weights ─────────────
                    //
                    //   w0hat = cos x + (x/2) sin x
                    //   w1hat = (sin x + x cos x) / (2k)
                    //
                    // with x = kR.  w2 and w3 are unchanged -- KR differs from
                    // Rosenfeld only in which weights carry n0 and n1, which is
                    // the whole reason the vector sector can go.
                    //
                    // Both reduce to Rosenfeld's bulk values: w0hat(0) = 1 and
                    // w1hat(0) = R.
                    double w0, w1;
                    if (x < 1e-4) {
                        // w0hat's two terms each carry an x^2/2 that CANCELS --
                        // the true leading correction is -x^4/24 -- so the
                        // closed form loses it entirely at small x.  Same
                        // reason w3hat needs a series here.
                        w0 = 1.0 - x * x * x * x / 24.0;
                        w1 = R * (1.0 - x * x / 3.0 + x * x * x * x / 40.0);
                    } else {
                        w0 = std::cos(x) + 0.5 * x * std::sin(x);
                        w1 = (std::sin(x) + x * std::cos(x)) / (2.0 * k);
                    }
                    w0hat_[slot(i, q)] = w0 * form;
                    w1hat_[slot(i, q)] = w1 * form;
                }
            }
    if (quad_ == FmtQuadrature::kCellIntegrated) build_cell_integrated();
}

void FmtWeights3D::build_cell_integrated() {
    const Grid3D& g = *grid_;
    const int n[3] = {g.nx(), g.ny(), g.nz()};
    const double h[3] = {g.dx(), g.dy(), g.dz()};
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    c3hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    c2hat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    for (auto& v : cvhat_) v.assign(static_cast<std::size_t>(ns) * nk_, 0.0);

    std::vector<double> k3(nr), k2(nr);
    std::array<std::vector<double>, 3> kv;
    std::vector<Complex> spec(nk_);
    for (int i = 0; i < ns; ++i) {
        const double R = radius_[static_cast<std::size_t>(i)];
        std::fill(k3.begin(), k3.end(), 0.0);
        std::fill(k2.begin(), k2.end(), 0.0);
        for (auto& v : kv) v.assign(nr, 0.0);
        int m[3];
        for (int a = 0; a < 3; ++a) m[a] = static_cast<int>(std::floor(R / h[a] + 0.5)) + 1;
        // Offsets D >= 0 only; the reflections reuse the SAME numbers (scalars) or flip
        // the matching vector component, so the kernels are exactly even / odd and their
        // transforms exactly real / imaginary up to the FFT's own round-off.  Images are
        // summed (+=) so a kernel wider than half the box is still the periodic sum.
        for (int dx = 0; dx <= m[0]; ++dx)
            for (int dy = 0; dy <= m[1]; ++dy)
                for (int dz = 0; dz <= m[2]; ++dz) {
                    const int d[3] = {dx, dy, dz};
                    CellBox c;
                    for (int a = 0; a < 3; ++a) {
                        c.lo[a] = (d[a] - 0.5) * h[a];
                        c.hi[a] = (d[a] + 0.5) * h[a];
                    }
                    double s3, s2, v[3];
                    cell_scalar(c, R, s3, s2);
                    if (s3 == 0.0 && s2 == 0.0) continue;
                    cell_vector(c, R, v);
                    for (int sx = (dx ? -1 : 1); sx <= 1; sx += 2)
                        for (int sy = (dy ? -1 : 1); sy <= 1; sy += 2)
                            for (int sz = (dz ? -1 : 1); sz <= 1; sz += 2) {
                                const auto q = static_cast<std::size_t>(
                                    g.cell(wrap_index(sx * dx, n[0]), wrap_index(sy * dy, n[1]),
                                           wrap_index(sz * dz, n[2])));
                                k3[q] += s3;
                                k2[q] += s2;
                                kv[0][q] += sx * v[0];
                                kv[1][q] += sy * v[1];
                                kv[2][q] += sz * v[2];
                            }
                }
        fft_.forward(k3.data(), spec.data());
        for (std::size_t q = 0; q < nk_; ++q) c3hat_[slot(i, q)] = spec[q].real();
        fft_.forward(k2.data(), spec.data());
        for (std::size_t q = 0; q < nk_; ++q) c2hat_[slot(i, q)] = spec[q].real();
        for (int a = 0; a < 3; ++a) {
            fft_.forward(kv[static_cast<std::size_t>(a)].data(), spec.data());
            for (std::size_t q = 0; q < nk_; ++q)
                cvhat_[static_cast<std::size_t>(a)][slot(i, q)] = spec[q].imag();
        }
    }
}

void FmtWeights3D::weighted_densities(const Field& rho, const Boundary& outside,
                                      WeightedDensities& n) const {
    require_periodic(outside);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    n.resize(static_cast<int>(nr));
    n.zero();

    std::vector<Complex> rhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);
    const int nx = grid_->nx(), ny = grid_->ny(), nzc = grid_->nz() / 2 + 1;

    const bool cell = quad_ == FmtQuadrature::kCellIntegrated;
    const std::vector<double>& W3 = cell ? c3hat_ : w3hat_;
    const std::vector<double>& W2 = cell ? c2hat_ : w2hat_;
    for (int i = 0; i < ns; ++i) {
        const double R = radius_[static_cast<std::size_t>(i)];
        fft_.forward(rho.data() + grid_->index(0, i), rhat.data());

        for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * W3[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        for (std::size_t q = 0; q < nr; ++q) n.n3[q] += tmp[q];

        for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * W2[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        for (std::size_t q = 0; q < nr; ++q) n.n2[q] += tmp[q];

        if (form_ == FmtForm::kScalarLaplacian) {
            // n0 and n1 ride w2 as usual, and the three Laplacian densities
            // come from two more transforms: M rides the w3 one with an extra
            // 1/(4 pi R), exactly as n1 rides w2.
            for (std::size_t q = 0; q < nr; ++q) {
                n.n1[q] += tmp[q] / (kFourPi * R);
                n.n0[q] += tmp[q] / (kFourPi * R * R);
            }
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * w3lap_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) {
                n.m3[q] += tmp[q];
                n.mM[q] += tmp[q] / (kFourPi * R);
            }
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * w2lap_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) n.m2[q] += tmp[q];
            continue;
        }
        if (form_ == FmtForm::kScalarKR) {
            // n0 and n1 have weights of their own, and there is no vector
            // sector at all -- nv1 and nv2 stay at the zero `n.zero()` left.
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * w0hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) n.n0[q] += tmp[q];

            for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * w1hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) n.n1[q] += tmp[q];
            continue;
        }
        for (std::size_t q = 0; q < nr; ++q) {
            n.n1[q] += tmp[q] / (kFourPi * R);
            n.n0[q] += tmp[q] / (kFourPi * R * R);
        }

        for (int axis = 0; axis < 3; ++axis) {
            if (cell) {
                const std::vector<double>& cv = cvhat_[static_cast<std::size_t>(axis)];
                for (std::size_t q = 0; q < nk_; ++q) acc[q] = rhat[q] * Complex(0.0, cv[slot(i, q)]);
            } else
            for (int kx = 0; kx < nx; ++kx)
                for (int ky = 0; ky < ny; ++ky)
                    for (int kz = 0; kz < nzc; ++kz) {
                        const std::size_t q =
                            (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                        const double ka = vector_wave(*grid_, axis, kx, ky, kz);
                        acc[q] = rhat[q] * Complex(0.0, -ka) * w3hat_[slot(i, q)];
                    }
            fft_.backward(acc.data(), tmp.data());
            const auto a = static_cast<std::size_t>(axis);
            for (std::size_t q = 0; q < nr; ++q) {
                n.nv2[a][q] += tmp[q];
                n.nv1[a][q] += tmp[q] / (kFourPi * R);
            }
        }
    }
}

void FmtWeights3D::accumulate_adjoint(const WeightedDensities& dphi,
                                      const Boundary& outside, Field& drho) const {
    require_periodic(outside);
    const std::vector<double>& d0 = dphi.n0;
    const std::vector<double>& d1 = dphi.n1;
    const std::vector<double>& d2 = dphi.n2;
    const std::vector<double>& d3 = dphi.n3;
    const std::array<std::vector<double>, 3>& dv1 = dphi.nv1;
    const std::array<std::vector<double>, 3>& dv2 = dphi.nv2;
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    std::vector<Complex> shat(nk_), acc(nk_);
    std::vector<double> tmp(nr), work(nr);
    const int nx = grid_->nx(), ny = grid_->ny(), nzc = grid_->nz() / 2 + 1;
    const bool cell = quad_ == FmtQuadrature::kCellIntegrated;
    const std::vector<double>& W3 = cell ? c3hat_ : w3hat_;
    const std::vector<double>& W2 = cell ? c2hat_ : w2hat_;

    for (int i = 0; i < ns; ++i) {
        const double R = radius_[static_cast<std::size_t>(i)];
        double* out = drho.data() + grid_->index(0, i);

        // ── n3 ────────────────────────────────────────────────────────────
        fft_.forward(d3.data(), shat.data());
        for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * W3[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

        // ── n2, and (in the vector form) n1 and n0 riding on w2 ───────────
        //
        // Every weight here is REAL and EVEN, so each operator is its own
        // adjoint: the same weight, no conjugate and no sign flip.  That is
        // exactly what the vector sector below does not enjoy, and it is the
        // bookkeeping the scalar form removes.
        if (form_ == FmtForm::kScalarLaplacian) {
            for (std::size_t q = 0; q < nr; ++q)
                work[q] = d2[q] + d1[q] / (kFourPi * R) + d0[q] / (kFourPi * R * R);
            fft_.forward(work.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w2hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

            // NOT n3 again: the n3 adjoint is done above, before this branch.
            for (std::size_t q = 0; q < nr; ++q)
                work[q] = dphi.m3[q] + dphi.mM[q] / (kFourPi * R);
            fft_.forward(work.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w3lap_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

            fft_.forward(dphi.m2.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w2lap_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];
            continue;
        }
        if (form_ == FmtForm::kScalarKR) {
            fft_.forward(d2.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w2hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

            fft_.forward(d0.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w0hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

            fft_.forward(d1.data(), shat.data());
            for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * w1hat_[slot(i, q)];
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];
            continue;
        }
        for (std::size_t q = 0; q < nr; ++q)
            work[q] = d2[q] + d1[q] / (kFourPi * R) + d0[q] / (kFourPi * R * R);
        fft_.forward(work.data(), shat.data());
        for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * W2[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];

        // ── the vector weights, with the conjugate ────────────────────────
        //
        // Forward used -i k w3hat; the adjoint is its conjugate, +i k w3hat.
        // Both nv2 and nv1 ride the same weight up to 1/(4 pi R).
        for (int axis = 0; axis < 3; ++axis) {
            const auto a = static_cast<std::size_t>(axis);
            for (std::size_t q = 0; q < nr; ++q)
                work[q] = dv2[a][q] + dv1[a][q] / (kFourPi * R);
            fft_.forward(work.data(), shat.data());
            if (cell) {
                // the kernel is odd: its adjoint is the conjugate, -i*cvhat
                const std::vector<double>& cv = cvhat_[a];
                for (std::size_t q = 0; q < nk_; ++q) acc[q] = shat[q] * Complex(0.0, -cv[slot(i, q)]);
            } else
            for (int kx = 0; kx < nx; ++kx)
                for (int ky = 0; ky < ny; ++ky)
                    for (int kz = 0; kz < nzc; ++kz) {
                        const std::size_t q =
                            (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                        const double ka = vector_wave(*grid_, axis, kx, ky, kz);
                        acc[q] = shat[q] * Complex(0.0, ka) * w3hat_[slot(i, q)];
                    }
            fft_.backward(acc.data(), tmp.data());
            for (std::size_t q = 0; q < nr; ++q) out[q] += tmp[q];
        }
    }
}

void FmtWeights3D::sphere_average(const Field& x, const Boundary& outside,
                                  Field& out) const {
    require_periodic(outside);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    out.assign(x.size(), 0.0);
    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);

    for (int i = 0; i < ns; ++i) {
        const double R = radius_[static_cast<std::size_t>(i)];
        const double vol = kFourPi * R * R * R / 3.0;
        fft_.forward(x.data() + grid_->index(0, i), xhat.data());
        for (std::size_t q = 0; q < nk_; ++q)
            acc[q] = xhat[q] * (w3hat_[slot(i, q)] / vol);
        fft_.backward(acc.data(), tmp.data());
        double* o = out.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

void FmtWeights3D::sphere_average_diameter(const Field& x, const Boundary& outside,
                                           Field& out) const {
    // The radius-d twin of sphere_average.  wcorhat_ is ALREADY normalised --
    // it is 1 at k = 0 -- so there is no volume divide here, and that asymmetry
    // with the line above is deliberate: w3hat_ is shared with FMT and cannot
    // carry a normalisation, this spectrum is not shared and can.
    require_periodic(outside);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    out.assign(x.size(), 0.0);
    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);

    for (int i = 0; i < ns; ++i) {
        fft_.forward(x.data() + grid_->index(0, i), xhat.data());
        for (std::size_t q = 0; q < nk_; ++q)
            acc[q] = xhat[q] * wcorhat_[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        double* o = out.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

void FmtWeights3D::build_scaled(double lambda) const {
    if (scaled_lambda_ == lambda) return;
    if (!(lambda > 0.0))
        throw std::invalid_argument("FmtWeights3D: the weight radius scale must be > 0");
    const int ns = n_species();
    const int nx = grid_->nx(), ny = grid_->ny(), nzc = grid_->nz() / 2 + 1;
    wscaledhat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q =
                    (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                const Vec3 kv = grid_->wavevector(kx, ky, kz);
                const double k = std::sqrt(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z);
                const double form = sinc(0.5 * kv.x * grid_->dx())
                                  * sinc(0.5 * kv.y * grid_->dy())
                                  * sinc(0.5 * kv.z * grid_->dz());
                for (int i = 0; i < ns; ++i) {
                    // radius_ is R_i = d_i/2, so the radius asked for, lambda*d_i,
                    // is 2*lambda*R_i.  Written as the NORMALISED sphere directly --
                    // 3(sin y - y cos y)/y^3 at y = k*(lambda*d) -- which is the same
                    // expression wcorhat_ carries at lambda = 1, and equals
                    // w3hat_/vol at lambda = 1/2.  Same cancellation, so the same
                    // series threshold: by y = 1e-4 the closed form has already lost
                    // ~8 digits, and at y = 0 it is 0/0.
                    const double y =
                        k * (2.0 * lambda * radius_[static_cast<std::size_t>(i)]);
                    wscaledhat_[slot(i, q)] =
                        form * ((y < 1e-4) ? (1.0 - y * y / 10.0)
                                           : 3.0 * (std::sin(y) - y * std::cos(y))
                                                 / (y * y * y));
                }
            }
    scaled_lambda_ = lambda;
}

void FmtWeights3D::sphere_average_scaled(double lambda, const Field& x,
                                         const Boundary& outside, Field& out) const {
    require_periodic(outside);
    build_scaled(lambda);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    out.assign(x.size(), 0.0);
    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);

    for (int i = 0; i < ns; ++i) {
        fft_.forward(x.data() + grid_->index(0, i), xhat.data());
        for (std::size_t q = 0; q < nk_; ++q)
            acc[q] = xhat[q] * wscaledhat_[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        double* o = out.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

void FmtWeights3D::build_cell_sphere(double lambda) const {
    if (cell_lambda_ == lambda) return;
    if (!(lambda > 0.0))
        throw std::invalid_argument("FmtWeights3D: the weight radius scale must be > 0");
    const Grid3D& g = *grid_;
    const int n[3] = {g.nx(), g.ny(), g.nz()};
    const double h[3] = {g.dx(), g.dy(), g.dz()};
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    wcellhat_.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    std::vector<double> kc(nr);
    std::vector<Complex> spec(nk_);
    for (int i = 0; i < ns; ++i) {
        // The tail's radius lambda*d_i = 2 lambda R_i, NOT the FMT radius R_i: the support m
        // and the quadrature both take it.  The same loop as build_cell_integrated (offsets
        // D >= 0, reflected, images summed), K3 only, divided by the ball's volume.
        const double Rt = 2.0 * lambda * radius_[static_cast<std::size_t>(i)];
        std::fill(kc.begin(), kc.end(), 0.0);
        int m[3];
        for (int a = 0; a < 3; ++a) m[a] = static_cast<int>(std::floor(Rt / h[a] + 0.5)) + 1;
        for (int dx = 0; dx <= m[0]; ++dx)
            for (int dy = 0; dy <= m[1]; ++dy)
                for (int dz = 0; dz <= m[2]; ++dz) {
                    const int d[3] = {dx, dy, dz};
                    CellBox c;
                    for (int a = 0; a < 3; ++a) {
                        c.lo[a] = (d[a] - 0.5) * h[a];
                        c.hi[a] = (d[a] + 0.5) * h[a];
                    }
                    double s3, s2;
                    cell_scalar(c, Rt, s3, s2);
                    if (s3 == 0.0) continue;
                    for (int sx = (dx ? -1 : 1); sx <= 1; sx += 2)
                        for (int sy = (dy ? -1 : 1); sy <= 1; sy += 2)
                            for (int sz = (dz ? -1 : 1); sz <= 1; sz += 2)
                                kc[static_cast<std::size_t>(
                                    g.cell(wrap_index(sx * dx, n[0]), wrap_index(sy * dy, n[1]),
                                           wrap_index(sz * dz, n[2])))] += s3;
                }
        const double vol = kFourPi * Rt * Rt * Rt / 3.0;
        fft_.forward(kc.data(), spec.data());
        for (std::size_t q = 0; q < nk_; ++q) wcellhat_[slot(i, q)] = spec[q].real() / vol;
    }
    cell_lambda_ = lambda;
}

void FmtWeights3D::sphere_average_cell(double lambda, const Field& x,
                                       const Boundary& outside, Field& out) const {
    require_periodic(outside);
    build_cell_sphere(lambda);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    out.assign(x.size(), 0.0);
    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);

    for (int i = 0; i < ns; ++i) {
        fft_.forward(x.data() + grid_->index(0, i), xhat.data());
        for (std::size_t q = 0; q < nk_; ++q)
            acc[q] = xhat[q] * wcellhat_[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        double* o = out.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}


namespace {
/// W(q) = 3 (sin q - q cos q)/q^3 = Sum_m c_m q^(2m) and D(q) = q W'(q) = Sum_m 2m c_m q^(2m),
/// c_m = 3 (-1)^m / ((2m+1)! (2m+3)), by Horner in q^2 for |q| <= 1 (m <= 8; the next term is below 2e-18).
double sphere_log_derivative(double q) {
    if (q <= 1.0) {
        double c[9];
        double fact = 1.0;   // (2m+1)!
        for (int m = 0; m <= 8; ++m) {
            if (m > 0) fact *= (2.0 * m) * (2.0 * m + 1.0);
            c[m] = 3.0 * ((m % 2) ? -1.0 : 1.0) / (fact * (2.0 * m + 3.0));
        }
        const double q2 = q * q;
        double acc = 0.0;
        for (int m = 8; m >= 1; --m) acc = acc * q2 + 2.0 * m * c[m];
        return acc * q2;
    }
    return 3.0 * ((q * q - 3.0) * std::sin(q) + 3.0 * q * std::cos(q)) / (q * q * q);
}
}  // namespace

const std::vector<double>& FmtWeights3D::radii_spectrum(const std::vector<double>& radii, int deriv,
                                                        bool cell) const {
    for (const auto& e : radii_cache_)
        if (e.deriv == deriv && e.cell == cell && e.radii == radii) return e.hat;
    const int ns = n_species();
    if (static_cast<int>(radii.size()) != ns)
        throw std::invalid_argument("FmtWeights3D::sphere_average_radii: one radius per species");
    if (deriv != 0 && deriv != 1)
        throw std::invalid_argument("FmtWeights3D::sphere_average_radii: deriv is 0 or 1");
    for (double R : radii)
        if (!(R > 0.0) || !std::isfinite(R))
            throw std::invalid_argument("FmtWeights3D::sphere_average_radii: radii must be finite and > 0");
    RadiiSpectrum e;
    e.radii = radii;
    e.deriv = deriv;
    e.cell = cell;
    e.hat.assign(static_cast<std::size_t>(ns) * nk_, 0.0);
    if (!cell) {
        const int nx = grid_->nx(), ny = grid_->ny(), nzc = grid_->nz() / 2 + 1;
        for (int kx = 0; kx < nx; ++kx)
            for (int ky = 0; ky < ny; ++ky)
                for (int kz = 0; kz < nzc; ++kz) {
                    const std::size_t q = (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                    const Vec3 kv = grid_->wavevector(kx, ky, kz);
                    const double k = std::sqrt(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z);
                    const double form = sinc(0.5 * kv.x * grid_->dx()) * sinc(0.5 * kv.y * grid_->dy())
                                      * sinc(0.5 * kv.z * grid_->dz());
                    for (int i = 0; i < ns; ++i) {
                        const double R = radii[static_cast<std::size_t>(i)];
                        const double y = k * R;
                        // deriv 0: build_scaled's expression and threshold, so W(d_i) is that spectrum bit for bit
                        e.hat[slot(i, q)] = deriv == 0
                            ? form * ((y < 1e-4) ? (1.0 - y * y / 10.0)
                                                 : 3.0 * (std::sin(y) - y * std::cos(y)) / (y * y * y))
                            : form * sphere_log_derivative(y) / R;
                    }
                }
    } else {
        const Grid3D& g = *grid_;
        const int n[3] = {g.nx(), g.ny(), g.nz()};
        const double h[3] = {g.dx(), g.dy(), g.dz()};
        const std::size_t nr = fft_.real_size();
        std::vector<double> kv(nr), ka(nr);
        std::vector<Complex> sv(nk_), sa(nk_);
        for (int i = 0; i < ns; ++i) {
            const double R = radii[static_cast<std::size_t>(i)];
            std::fill(kv.begin(), kv.end(), 0.0);
            std::fill(ka.begin(), ka.end(), 0.0);
            int m[3];
            for (int a = 0; a < 3; ++a) m[a] = static_cast<int>(std::floor(R / h[a] + 0.5)) + 1;
            // build_cell_sphere's loop (offsets D >= 0, reflected, periodic images folded onto one cell)
            for (int dx = 0; dx <= m[0]; ++dx)
                for (int dy = 0; dy <= m[1]; ++dy)
                    for (int dz = 0; dz <= m[2]; ++dz) {
                        const int d[3] = {dx, dy, dz};
                        CellBox c;
                        for (int a = 0; a < 3; ++a) {
                            c.lo[a] = (d[a] - 0.5) * h[a];
                            c.hi[a] = (d[a] + 0.5) * h[a];
                        }
                        double s3, s2;
                        cell_scalar(c, R, s3, s2);
                        if (s3 == 0.0 && s2 == 0.0) continue;
                        for (int sx = (dx ? -1 : 1); sx <= 1; sx += 2)
                            for (int sy = (dy ? -1 : 1); sy <= 1; sy += 2)
                                for (int sz = (dz ? -1 : 1); sz <= 1; sz += 2) {
                                    const std::size_t cc = static_cast<std::size_t>(
                                        g.cell(wrap_index(sx * dx, n[0]), wrap_index(sy * dy, n[1]),
                                               wrap_index(sz * dz, n[2])));
                                    kv[cc] += s3;
                                    ka[cc] += s2;
                                }
                    }
            double vsum = 0.0, asum = 0.0;
            for (std::size_t q = 0; q < nr; ++q) { vsum += kv[q]; asum += ka[q]; }
            fft_.forward(kv.data(), sv.data());
            fft_.forward(ka.data(), sa.data());
            for (std::size_t q = 0; q < nk_; ++q) {
                const double w = sv[q].real() / vsum;
                e.hat[slot(i, q)] = deriv == 0 ? w : sa[q].real() / vsum - (asum / vsum) * w;
            }
        }
    }
    radii_cache_.push_back(std::move(e));
    return radii_cache_.back().hat;
}

std::vector<double> FmtWeights3D::pair_spectrum(const PairShape& shape) const {
    const int ns = n_species();
    std::vector<double> hat(static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns) * nk_, 0.0);
    const int nx = grid_->nx(), ny = grid_->ny(), nzc = grid_->nz() / 2 + 1;
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q = (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                const Vec3 kv = grid_->wavevector(kx, ky, kz);
                const double k = std::sqrt(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z);
                const double form = sinc(0.5 * kv.x * grid_->dx()) * sinc(0.5 * kv.y * grid_->dy())
                                  * sinc(0.5 * kv.z * grid_->dz());
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j)
                        hat[(static_cast<std::size_t>(i) * ns + j) * nk_ + q] = form * shape(i, j, k);
            }
    return hat;
}

void FmtWeights3D::spectrum_apply(const double* hat, const double* x, double* out) const {
    std::vector<Complex> xhat(nk_);
    fft_.forward(x, xhat.data());
    for (std::size_t q = 0; q < nk_; ++q) xhat[q] *= hat[q];
    fft_.backward_destroy(xhat.data(), out);
}

void FmtWeights3D::sphere_average_radii(const std::vector<double>& radii, int deriv, bool cell, const Field& x,
                                        const Boundary& outside, Field& out) const {
    require_periodic(outside);
    const std::vector<double>& hat = radii_spectrum(radii, deriv, cell);
    const int ns = n_species();
    const std::size_t nr = fft_.real_size();
    out.assign(x.size(), 0.0);
    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);
    for (int i = 0; i < ns; ++i) {
        fft_.forward(x.data() + grid_->index(0, i), xhat.data());
        for (std::size_t q = 0; q < nk_; ++q) acc[q] = xhat[q] * hat[slot(i, q)];
        fft_.backward(acc.data(), tmp.data());
        double* o = out.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

}  // namespace cdft
