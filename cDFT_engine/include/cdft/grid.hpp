#pragma once
//  cdft::Grid1DPlanar -- a uniform, cell-centred 1D grid for planar geometry.
//
//  Density varies only along z; every field is stored as one value per cell per
//  species, flat, species-major:  index(k, i) = i*n + k.  Flat storage rather
//  than the prototype's five-deep pointer arrays (`double*****`), where every
//  inner-loop access was five dependent loads.
//
//  ── the design decision that matters here: CELL-INTEGRATED weights ────────
//  Every convolution in the functional has the form Int w(z-z') rho(z') dz'.
//  With rho piecewise constant on cells the exact answer is
//
//      Sum_m rho_m * Int_{cell m} w(z - z') dz'
//
//  i.e. the weight is INTEGRATED over each cell, not sampled at its centre.
//  That matters because the 1D planar FMT weights have kinks at |z| = R and
//  the mean-field kernel has one at |z| = R_ij: a point-sampled kernel makes
//  those kinks a source of O(dz) error that shows up directly in the hard-wall
//  contact theorem, while the cell integrals are exact for every kernel used
//  here (they are polynomials, or elementary in the Yukawa/LJ case).
//
//  ── 3D later ─────────────────────────────────────────────────────────────
//  Nothing above is specific to one dimension.  A 3D backend supplies the same
//  three things -- a cell count, a cell measure, and a convolution -- and the
//  functional, the FMT term and the solvers are written against those alone.

#include <cstddef>
#include <vector>

namespace cdft {

/// A field on the grid: n_cells * n_species doubles, species-major.
using Field = std::vector<double>;

/// A point in the box.  The 1D planar grid puts everything on the z axis.
struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

/// What every grid supplies, and all the functional and the solvers need.
///
/// ── why this base carries data instead of virtuals ───────────────────────
/// `index()` is called 35 times in `Functional` alone, inside loops that run
/// over every cell of every species on every iteration; in 3D that is millions
/// of calls.  It must not be a virtual dispatch -- and it does not need to be,
/// because the flat species-major layout `i*n_cells + k` is IDENTICAL in 1D and
/// 3D once `k` is a flat cell index.  So the base stores the cell count and the
/// cell measure and resolves those accessors statically.
///
/// Only `position()` is virtual, and it is called once per cell at setup (to
/// evaluate the external potential), never in the solver loop.
class Geometry {
public:
    virtual ~Geometry() = default;

    /// Number of CELLS, not of field entries.
    int n() const { return n_cells_; }

    /// Volume (1D: length) of one cell.  What every integral multiplies by.
    double cell_measure() const { return cell_measure_; }

    std::size_t index(int k, int i) const {
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cells_)
             + static_cast<std::size_t>(k);
    }

    Field make_field(int n_species, double fill = 0.0) const {
        return Field(static_cast<std::size_t>(n_cells_)
                   * static_cast<std::size_t>(n_species), fill);
    }

    /// Centre of cell `k`.
    virtual Vec3 position(int k) const = 0;

    /// Rectangle rule with Neumaier compensated summation -- see grid.cpp for
    /// why the compensation is load-bearing rather than decorative.
    double integrate(const Field& f, int species) const;

protected:
    Geometry(int n_cells, double cell_measure);

    int    n_cells_;
    double cell_measure_;
};

/// What lies beyond each end of the box.
///
/// PERIODIC wraps: there is no exterior, so every convolution is complete and a
/// uniform fluid is an EXACT stationary point of Omega.  This is the right
/// setting for a bulk calculation, and it is what the uniform-fluid gates use.
///
/// FIXED_EXTERIOR holds the given densities beyond each end.  The two ends
/// genuinely differ -- at a single wall the region below z = 0 is solid
/// (density 0) while far above the box the fluid is at its reservoir density --
/// so they are separate fields.
///
/// Note what a fixed exterior costs: Omega integrates Phi only over the box,
/// but an edge cell's density also changes Phi OUTSIDE it, and that part is not
/// counted.  So with a fixed exterior the bulk profile is stationary in the
/// interior but not within a stencil width of either edge (measured: exactly 0
/// at the middle, -1.92 at the first cell).  A wall calculation therefore has
/// to pin a buffer region near the far edge, not merely make the box large.
struct Boundary {
    enum class Kind { kPeriodic, kFixedExterior };

    Kind kind = Kind::kFixedExterior;
    std::vector<double> lo, hi;

    static Boundary periodic() { return {Kind::kPeriodic, {}, {}}; }
    static Boundary uniform(const std::vector<double>& rho) {
        return {Kind::kFixedExterior, rho, rho};
    }
    static Boundary wall_below(const std::vector<double>& rho) {
        return {Kind::kFixedExterior, std::vector<double>(rho.size(), 0.0), rho};
    }

};

/// Wrap an index into [0, n) for a periodic box.
inline int wrap_index(int m, int n) {
    int r = m % n;
    return (r < 0) ? r + n : r;
}

class Grid1DPlanar : public Geometry {
public:
    Grid1DPlanar(int n_cells, double dz);

    double dz() const { return cell_measure_; }
    double length() const { return n_cells_ * cell_measure_; }

    /// Centre of cell k.  Cells are centred, so the wall at z = 0 sits on a
    /// cell FACE and no grid point ever lands exactly on a discontinuity.
    double z(int k) const { return (k + 0.5) * cell_measure_; }

    Vec3 position(int k) const override { return Vec3{0.0, 0.0, z(k)}; }
};

/// A uniform, cell-centred 3D box.  ALWAYS periodic: an FFT convolution is
/// circular, so there is no other option, and the buffer that a wall
/// calculation needs is part of the box rather than a boundary condition.
///
/// Cell order is z-fastest -- index(ix,iy,iz) = (ix*ny + iy)*nz + iz -- which
/// is FFTW's own row-major layout for a 3D real transform, so the field array
/// can be handed to FFTW without a copy or a stride.
class Grid3D : public Geometry {
public:
    Grid3D(int nx, int ny, int nz, double dx, double dy, double dz);

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    double dx() const { return dx_; }
    double dy() const { return dy_; }
    double dz() const { return dz_; }

    double lx() const { return nx_ * dx_; }
    double ly() const { return ny_ * dy_; }
    double lz() const { return nz_ * dz_; }

    int cell(int ix, int iy, int iz) const { return (ix * ny_ + iy) * nz_ + iz; }

    Vec3 position(int k) const override {
        const int iz = k % nz_, iy = (k / nz_) % ny_, ix = k / (nz_ * ny_);
        return Vec3{(ix + 0.5) * dx_, (iy + 0.5) * dy_, (iz + 0.5) * dz_};
    }

    /// Signed wavenumber along each axis for the r2c half-spectrum entry
    /// (kx, ky, kz), with kz running only over 0..nz/2.  The negative branch
    /// matters: a real transform's x and y indices above N/2 are the NEGATIVE
    /// frequencies, and using them as positive ones silently mirrors the
    /// kernel.
    Vec3 wavevector(int kx, int ky, int kz) const {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const auto sgn = [](int m, int n) { return (m <= n / 2) ? m : m - n; };
        return Vec3{kTwoPi * sgn(kx, nx_) / lx(),
                    kTwoPi * sgn(ky, ny_) / ly(),
                    kTwoPi * kz / lz()};
    }

private:
    int nx_, ny_, nz_;
    double dx_, dy_, dz_;
};

}  // namespace cdft
