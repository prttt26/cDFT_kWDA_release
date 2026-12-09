#pragma once
//  The two operator interfaces the functional is written against.
//
//  `Functional` contains the physics -- Phi, the six tail rungs, the
//  Euler-Lagrange map, the reservoir, the Hessian -- and none of it depends on
//  the dimension.  What does depend on the dimension is exactly two things:
//  how a density is convolved with the FMT weights, and how it is convolved
//  with a pair kernel.  Those are these two interfaces.
//
//  ── why interfaces and not a template ────────────────────────────────────
//  Every method here is a WHOLE-FIELD operation, called a handful of times per
//  iteration, so a virtual call costs nothing measurable.  Contrast Geometry
//  (grid.hpp), whose index() is called millions of times per iteration and is
//  therefore deliberately non-virtual.  The dividing line is how often, not
//  how tidy.
//
//  ── what is NOT here ─────────────────────────────────────────────────────
//  No Phi, no rungs, no reservoir.  If a backend could influence those, then
//  "the 1D and 3D answers differ" would stop being a statement about
//  discretisation and become a statement about two different theories.  The
//  whole point of test_fft3d's convergence gate is that the two backends
//  compute the SAME functional, so the difference has to vanish with the grid.

#include <memory>
#include "cdft/fmt.hpp"
#include "cdft/grid.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <vector>

namespace cdft {

struct WeightedDensities {
    int n = 0;
    std::vector<double> n0, n1, n2, n3;

    /// The vector weighted densities, THREE COMPONENTS even in planar
    /// geometry, where only index 2 is ever nonzero.
    ///
    /// Carrying the components a planar grid cannot use is deliberate: Phi
    /// depends on the vectors through nv1.nv2 and |nv2|^2, which are the same
    /// two invariants in any dimension, so this is the one container both
    /// backends can fill and `Functional` can consume without asking which
    /// geometry it is in.  A scalar nv is exact in 1D only because the two
    /// vectors are collinear along z there -- a fact about the geometry, not
    /// about FMT, and it stops being true the moment the box is 3D.
    std::array<std::vector<double>, 3> nv1, nv2;

    /// The extended scalar form's three Laplacian densities: m3 = grad^2 n3,
    /// m2 = grad^2 n2, and M = grad^2 (Sum_i n3^i / (4 pi R_i)).  All three are
    /// identically zero in a uniform fluid, and are left empty by a backend in
    /// the vector or Kierlik-Rosinberg form.
    std::vector<double> m3, m2, mM;

    void resize(int n_cells);
    void zero();
};

/// Convolution with the FMT weights, and with the normalised sphere.
class WeightBackend {
public:
    virtual ~WeightBackend() = default;

    virtual int n_species() const = 0;
    virtual double radius(int i) const = 0;

    /// Which set of weights this backend builds.  Default kVector, so a
    /// backend that has not thought about it cannot accidentally claim to be
    /// scalar; `Functional` reads this to enforce the form/flavour pairing.
    virtual FmtForm form() const { return FmtForm::kVector; }

    /// rho -> the six weighted densities (four scalars, two 3-vectors).
    virtual void weighted_densities(const Field& rho, const Boundary& outside,
                                    WeightedDensities& n) const = 0;

    /// Given dPhi/dn_alpha, accumulate dPhi/drho.  The adjoint of the above,
    /// which is what makes the gradient the derivative of the value.
    virtual void accumulate_adjoint(const WeightedDensities& dphi,
                                    const Boundary& outside, Field& drho) const = 0;

    /// Average over the sphere of radius R_i, normalised so a uniform field
    /// is returned unchanged.
    virtual void sphere_average(const Field& x, const Boundary& outside,
                                Field& out) const = 0;

    /// The same average over the sphere of radius d_i, the DIAMETER -- eight
    /// times the volume, and the radius the archived prototype's `w_cor` uses.
    ///
    /// Pure-virtual would force every backend to grow a second stencil for a
    /// weight most of them are never asked for; a default that silently fell
    /// back on `sphere_average` would answer the wrong question with no sign
    /// that it had.  So the default REFUSES, and a backend that has the weight
    /// overrides it.
    virtual void sphere_average_diameter(const Field&, const Boundary&,
                                         Field&) const {
        throw std::runtime_error(
            "FmtBackend: Tail_average = 3 asks for the average over the sphere "
            "of radius d (the archived prototype's w_cor), and this weights "
            "backend only carries the radius-R FMT spectrum. Use Tail_average = "
            "2 for that radius, or run this case through the 3D backend.");
    }

    /// The same normalised average, over the sphere of radius `lambda * d_i`.
    ///
    /// The weight's radius is a CONTINUOUS parameter, and the two fixed entry
    /// points above are two samples of it: lambda = 1/2 is the radius-R sphere,
    /// lambda = 1 the radius-d one.  Only a continuous radius can turn "which
    /// of these two" into "where is the optimum", and a simulation reference
    /// that resolves the difference between them is what makes that question
    /// worth asking.
    ///
    /// Those two entry points are untouched, and lambda = 1/2 and lambda = 1
    /// must reproduce them to rounding -- SA-5 gates exactly that.  So this
    /// ADDS a degree of freedom without moving any number already recorded.
    /// The default REFUSES, for the same reason as the radius-d twin: silently
    /// falling back on the radius-R sphere would answer a different question
    /// with no sign that it had.
    virtual void sphere_average_scaled(double, const Field&, const Boundary&,
                                       Field&) const {
        throw std::runtime_error(
            "FmtBackend: a scaled sphere average (--wda-radius lambda) was "
            "asked for, and this weights backend does not build one.");
    }

    /// The same normalised average over the sphere of radius `lambda * d_i`, with the
    /// kernel built from cell integrals instead of the analytic spectrum (FmtWeights3D's
    /// header comment, "cell-integrated tail sphere").  The default REFUSES, for the same
    /// reason as the two above: a silent fallback onto the analytic spectrum would be the
    /// other discretisation, with no sign that it was.
    virtual void sphere_average_cell(double, const Field&, const Boundary&,
                                     Field&) const {
        throw std::runtime_error(
            "FmtBackend: a cell-integrated tail sphere average (--wda-weights cell) was "
            "asked for, and this weights backend does not build one (3D only).");
    }

    /// The normalised average over a sphere whose radius is given PER SPECIES, `radii[i]`
    /// (absolute lengths, not multiples of d_i), or with `deriv` = 1 its derivative with
    /// respect to that radius, d/dR of the same normalised weight.  The feWDA2 rung needs
    /// several radii at once (its kappa channel at R_i together with the radius derivative,
    /// its m channel at d_BH,i), which the single-slot lambda caches above cannot serve.
    /// `cell` selects the cell-integrated discretisation where a backend has both; a 1D
    /// backend's stencils are cell-integrated already and ignore it.  The weight is
    /// symmetric, so its adjoint is the same call with the adjoint boundary.  The default
    /// REFUSES, for the same reason as the entry points above.
    virtual void sphere_average_radii(const std::vector<double>& /*radii*/, int /*deriv*/, bool /*cell*/,
                                      const Field&, const Boundary&, Field&) const {
        throw std::runtime_error(
            "FmtBackend: a per-species-radius sphere average (feWDA2) was asked for, and this "
            "weights backend does not build one.");
    }

    /// A continuum pair shape S_ij(|k|) (even, S_ij = S_ji), in the grid's length unit.
    using PairShape = std::function<double(int, int, double)>;
    /// The feWDA2 S channel's fixed pair kernel on this backend's grid: ns * ns spectra (row-major pair, then the
    /// backend's own spectrum index), the continuum shape times the cell form factor -- the convention of
    /// sphere_average_radii.  Its length per pair is what spectrum_apply takes.  The default REFUSES: only a
    /// periodic 3D backend builds it (2026-11-24, feWDA_S).
    virtual std::vector<double> pair_spectrum(const PairShape& /*shape*/) const {
        throw std::runtime_error(
            "FmtBackend: the feWDA2 S channel's pair kernel was asked for, and this weights backend does not "
            "build one (periodic 3D only).");
    }
    /// out = S (*) x for ONE component: `hat` is one pair's spectrum from pair_spectrum, `x` and `out` one
    /// species' cell array (Grid::index(0, i) onwards).  Periodic.  The default REFUSES, as above.
    virtual void spectrum_apply(const double* /*hat*/, const double* /*x*/, double* /*out*/) const {
        throw std::runtime_error(
            "FmtBackend: a pair-kernel convolution (feWDA2 S channel) was asked for, and this weights backend "
            "does not build one (periodic 3D only).");
    }
};

class TableBatch;

/// Convolution with a pair kernel: psi_i = Sum_j K_ij (*) x_j.
class TailBackend {
public:
    virtual ~TailBackend() = default;

    virtual double r_cut() const = 0;
    virtual double moment(int i, int j) const = 0;
    virtual void convolve(const Field& x, const Boundary& outside,
                          Field& psi) const = 0;
    /// If this table is entry `*index` of a family that shares one periodic transform, that
    /// family (see TableBatch); nullptr otherwise, which is every backend but the ones that opt in.
    virtual const TableBatch* batch(std::size_t* index) const {
        (void)index;
        return nullptr;
    }
};

/// A tail backend with its kernel multiplied by a constant.
///
/// Exact, not an approximation: `convolve` is linear in the kernel (the boundary's outside
/// value enters through the same kernel), so scaling the output IS scaling the kernel.
/// For the single-point rungs, whose whole content is one kernel: the reference point can
/// only move K0 inside the range of K0(rho), and the amplitude is how to reach a k = 0 value
/// outside it (research/open_region_rda/SINGLE_POINT_LOG.md section 4).  No batching: a scaled
/// table is not the table the batch was built for.
class ScaledTailBackend final : public TailBackend {
public:
    ScaledTailBackend(std::unique_ptr<TailBackend> inner, double scale)
        : inner_(std::move(inner)), scale_(scale) {}
    double r_cut() const override { return inner_->r_cut(); }
    double moment(int i, int j) const override { return scale_ * inner_->moment(i, j); }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override {
        inner_->convolve(x, outside, psi);
        for (auto& v : psi) v *= scale_;
    }
private:
    std::unique_ptr<TailBackend> inner_;
    double scale_;
};

/// The sum of two tail backends: psi = A * x + B * x.
///
/// What the ADDITIVE amplitude rule is made of.  Multiplying a kernel so that its k = 0 value becomes a
/// target divides by that k = 0 value -- and a dense fluid's K0 is a small difference of a large positive
/// in-core part and a large negative outer part, passing through zero (FMSA, T* = 2.5: -4.05 at rho = 0,
/// -0.89 at 0.66, -0.16 at 0.86).  The factor was 1.07-1.21 on every system this thread had looked at and
/// 11.5 on the first dense one.  Adding the missing weight with the BARE TAIL'S shape,
///     C = K(.; rho_ref) + beta u_tail,   beta = (target - K0) / M,
/// has no such pole, and spreads a thermodynamic-route discrepancy over the long-ranged part it belongs to.
class SumTailBackend final : public TailBackend {
public:
    SumTailBackend(std::unique_ptr<TailBackend> a, std::unique_ptr<TailBackend> b)
        : a_(std::move(a)), b_(std::move(b)) {}
    double r_cut() const override { return std::max(a_->r_cut(), b_->r_cut()); }
    double moment(int i, int j) const override { return a_->moment(i, j) + b_->moment(i, j); }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override {
        Field pb;
        a_->convolve(x, outside, psi);
        b_->convolve(x, outside, pb);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += pb[q];
    }
private:
    std::unique_ptr<TailBackend> a_, b_;
};

/// The same, with one factor PER SPECIES PAIR: psi_i = Sum_j lambda_ij (K_ij * x_j).
///
/// A backend sums over j before it returns, so the pair factors cannot be applied afterwards;
/// this convolves one species at a time (n_species calls, each with every other species -- and the
/// boundary's outside values for them -- zeroed) and recombines.  Exact, by the kernel's linearity.
/// `lambda` is row-major n x n and MUST be symmetric: an asymmetric one would make the quadratic
/// form's gradient differ from what this returns, silently.  Fields are species-major (Geometry::index).
class PairScaledTailBackend final : public TailBackend {
public:
    PairScaledTailBackend(std::unique_ptr<TailBackend> inner, int n_species, std::vector<double> lambda)
        : inner_(std::move(inner)), ns_(n_species), lam_(std::move(lambda)) {
        if (static_cast<int>(lam_.size()) != ns_ * ns_)
            throw std::invalid_argument("PairScaledTailBackend: lambda must be n_species^2");
        for (int i = 0; i < ns_; ++i)
            for (int j = 0; j < i; ++j)
                if (lam_[static_cast<std::size_t>(i * ns_ + j)] != lam_[static_cast<std::size_t>(j * ns_ + i)])
                    throw std::invalid_argument("PairScaledTailBackend: lambda must be symmetric");
    }
    double r_cut() const override { return inner_->r_cut(); }
    double moment(int i, int j) const override {
        return lam_[static_cast<std::size_t>(i * ns_ + j)] * inner_->moment(i, j);
    }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override {
        const std::size_t n = x.size() / static_cast<std::size_t>(ns_);
        psi.assign(x.size(), 0.0);
        Field xj(x.size()), pj;
        for (int j = 0; j < ns_; ++j) {
            std::fill(xj.begin(), xj.end(), 0.0);
            std::copy(x.begin() + static_cast<std::ptrdiff_t>(j * n),
                      x.begin() + static_cast<std::ptrdiff_t>((j + 1) * n),
                      xj.begin() + static_cast<std::ptrdiff_t>(j * n));
            Boundary bj = outside;
            for (std::size_t s = 0; s < bj.lo.size(); ++s) if (static_cast<int>(s) != j) bj.lo[s] = 0.0;
            for (std::size_t s = 0; s < bj.hi.size(); ++s) if (static_cast<int>(s) != j) bj.hi[s] = 0.0;
            inner_->convolve(xj, bj, pj);
            for (int i = 0; i < ns_; ++i) {
                const double l = lam_[static_cast<std::size_t>(i * ns_ + j)];
                for (std::size_t k = 0; k < n; ++k) psi[static_cast<std::size_t>(i) * n + k] += l * pj[static_cast<std::size_t>(i) * n + k];
            }
        }
    }
private:
    std::unique_ptr<TailBackend> inner_;
    int ns_;
    std::vector<double> lam_;
};

/// An optional fast path for a FAMILY of kMfBulk_ModelWtd_dBulk tables on one periodic grid.
///
/// The rung's loops convolve the SAME field with every table (K^m * d, and in the Hessian
/// K^m * v) and then add up K^m * y_m over the tables.  Through `convolve` each of those pays a
/// forward and an inverse transform per species per table.  A family can instead transform a
/// field ONCE (`load`) and hand out K^m * x for any m at one inverse transform per species
/// (`apply`), and accumulate Sum_m K^m * y_m in k space at one forward per term and ONE inverse
/// transform at the end (`sum_*`).  Only the order of floating-point sums changes.
///
/// Const with internal scratch, like the transforms themselves: not reentrant, and the engine is
/// single-threaded.  The Functional uses it only when every table reports the same batch at its
/// own position, the boundary is periodic, and the kernel is not localised.
class TableBatch {
public:
    virtual ~TableBatch() = default;
    virtual std::size_t size() const = 0;
    /// Transform every species of `x` into `slot` (0 or 1).
    virtual void load(int slot, const Field& x) const = 0;
    /// out = K^m * (the field loaded into `slot`).  `out` is resized.
    virtual void apply(int slot, std::size_t m, Field& out) const = 0;
    virtual void sum_begin() const = 0;
    /// sum += K^m * y, in k space.
    virtual void sum_add(std::size_t m, const Field& y) const = 0;
    /// out = the sum, one inverse transform per species.  `out` is resized.
    virtual void sum_end(Field& out) const = 0;
};

}  // namespace cdft
