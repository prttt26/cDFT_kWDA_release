#include "cdft/grid.hpp"

#include <cmath>
#include <stdexcept>

namespace cdft {

Geometry::Geometry(int n_cells, double cell_measure)
    : n_cells_(n_cells), cell_measure_(cell_measure) {
    if (n_cells <= 0) throw std::invalid_argument("Geometry: n_cells must be > 0");
    if (!(cell_measure > 0.0))
        throw std::invalid_argument("Geometry: cell_measure must be > 0");
}

Grid1DPlanar::Grid1DPlanar(int n_cells, double dz) : Geometry(n_cells, dz) {}

Grid3D::Grid3D(int nx, int ny, int nz, double dx, double dy, double dz)
    : Geometry(nx * ny * nz, dx * dy * dz),
      nx_(nx), ny_(ny), nz_(nz), dx_(dx), dy_(dy), dz_(dz) {
    if (nx <= 0 || ny <= 0 || nz <= 0)
        throw std::invalid_argument("Grid3D: every extent must be > 0");
    if (!(dx > 0.0) || !(dy > 0.0) || !(dz > 0.0))
        throw std::invalid_argument("Grid3D: every spacing must be > 0");
    // ODD extents are legal on every axis, z included.  This used to refuse an
    // odd nz on the grounds that the r2c half-spectrum's Nyquist entry would be
    // ambiguous -- but an odd count HAS no Nyquist entry: FFTW's half-spectrum
    // is nz/2 + 1 = (nz+1)/2 planes, every one of them a +-k pair, and c2r
    // round-trips (test_fft3d O-1).  Every k-space loop here runs to
    // nz/2 + 1 with integer division and none weights a plane by multiplicity,
    // so nothing downstream assumed evenness either (O-2..O-4).  It matters
    // because the GPU prototype grid is n = int(L/dL) + 1, odd as often as not,
    // and `mof --keep-odd-n` reproduces it.
}

double Geometry::integrate(const Field& f, int species) const {
    // Rectangle rule -- exact for the piecewise-constant representation the
    // cell-integrated weights assume -- with NEUMAIER COMPENSATED summation.
    //
    // Not a refinement: naive left-to-right summation drifts as n*eps, so a
    // 10^6-cell grid loses ~1e-10 relative.  These integrals are the grand
    // potential and the adsorption, and the hard-wall contact theorem is
    // checked at 1e-10 -- summation error alone would eat the gate.  Neumaier
    // costs one extra add and one branch per term and makes the error
    // independent of n.
    double sum = 0.0, comp = 0.0;
    for (int k = 0; k < n_cells_; ++k) {
        const double v = f[index(k, species)];
        const double t = sum + v;
        comp += (std::fabs(sum) >= std::fabs(v)) ? (sum - t) + v : (v - t) + sum;
        sum = t;
    }
    return (sum + comp) * cell_measure_;
}

}  // namespace cdft
