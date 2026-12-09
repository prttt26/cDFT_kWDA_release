#pragma once
//  cdft::k_classes_3d -- the |k| CLASSES of a periodic 3D grid, with the cell form factor.
//
//  A radial kernel depends on the wavevector only through |k|, so a 52^3 box carries ~1243 distinct
//  |k| against 73008 points: the expensive part (an oscillatory radial quadrature, or a sum over a
//  radial table) is done once per class and expanded by a table lookup.  This is the grouping
//  TailConvolution3D and PolyKernel3D both do; MatrixKernel3D reads it from here so that the three
//  backends cannot drift apart in which points share a spectrum.
//
//  The key is the canonical |index| triple, sorted over the axes whose LENGTHS agree (so a cubic box
//  merges permutations, a slab does not), and for a fully isotropic box the squared index sum -- the
//  same rule in all three backends.  The form factor sinc(kx dx/2) sinc(ky dy/2) sinc(kz dz/2) is
//  per POINT, not per class: the density is piecewise constant on cells (weights3d.hpp), and it is 1
//  at k = 0, so the moment identity survives it exactly.

#include "cdft/grid.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <vector>

namespace cdft {

// Distinct from the owning KClasses3D in spectrum_tables3d.hpp.
struct RadialKClassMap3D {
    std::vector<double> class_k;    ///< |k| of each class
    std::vector<int> point_class;   ///< [q] -> class, over the r2c half-spectrum
    std::vector<double> point_form; ///< [q] cell form factor
    std::size_t points = 0;
};

inline RadialKClassMap3D k_classes_3d(const Grid3D& grid) {
    constexpr double kPi = 3.14159265358979323846;
    const auto sinc = [](double x) { return (std::fabs(x) < 1e-12) ? 1.0 : std::sin(x) / x; };
    const int nx = grid.nx(), ny = grid.ny(), nzc = grid.nz() / 2 + 1;
    RadialKClassMap3D out;
    out.points = static_cast<std::size_t>(nx) * ny * nzc;
    out.point_class.assign(out.points, 0);
    out.point_form.assign(out.points, 0.0);
    const double L[3] = {grid.lx(), grid.ly(), grid.lz()};
    const bool iso = (L[0] == L[1] && L[1] == L[2]);
    const auto wrap = [](int m, int n) { return (m <= n / 2) ? m : m - n; };
    std::map<std::array<int, 3>, int> id;
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q = (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                int am[3] = {std::abs(wrap(kx, nx)), std::abs(wrap(ky, ny)), std::abs(wrap(kz, grid.nz()))};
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
                    out.point_class[q] = static_cast<int>(out.class_k.size());
                    id.emplace(key, out.point_class[q]);
                    out.class_k.push_back(std::sqrt(k2));
                } else {
                    out.point_class[q] = it->second;
                }
                const Vec3 kv = grid.wavevector(kx, ky, kz);
                out.point_form[q] = sinc(0.5 * kv.x * grid.dx()) * sinc(0.5 * kv.y * grid.dy())
                                  * sinc(0.5 * kv.z * grid.dz());
            }
    return out;
}

}  // namespace cdft
