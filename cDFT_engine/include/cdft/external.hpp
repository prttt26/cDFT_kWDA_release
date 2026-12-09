#pragma once
//  cdft::ExternalPotential -- beta*V_ext for each species as a function of z.
//
//  Returning +infinity is legitimate and is how a hard wall is expressed; the
//  functional treats those cells as identically empty and removes them from the
//  variable set rather than assigning them a huge finite energy.  The prototype
//  instead capped its wall potential at 4*eps*1e12 and then guarded with
//  `if (vext < 200)` in the gradient -- two magic numbers doing the job of one
//  exclusion mask.

#include "cdft/grid.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cdft {

/// One admission predicate for external fields and prevalidated initial states.
inline bool external_value_active(double value, double cutoff) {
    return std::isfinite(value) && value <= cutoff;
}

class ExternalPotential {
public:
    virtual ~ExternalPotential() = default;
    /// The potential at a POINT, not at a height.  The planar walls below
    /// ignore r.x and r.y -- they are functions of z alone and say so by
    /// naming only that component -- but an atom-sum potential for a MOF
    /// cannot, and neither can any 3D geometry.  Passing the point keeps that
    /// door open without a second interface.
    virtual double beta_v(int species, Vec3 r) const = 0;
};

/// No wall: a bulk fluid.  The reference case for the uniform-fluid gate.
class NoExternal : public ExternalPotential {
public:
    double beta_v(int, Vec3) const override { return 0.0; }
};

/// Hard wall(s).  The wall FACES are at z_left and z_right, so a sphere of
/// species i has its centre excluded below z_left + R_i and above z_right - R_i.
/// Pass z_right <= z_left for a single wall with fluid everywhere above it.
///
/// Both faces are free parameters rather than a width measured from z = 0
/// because the contact theorem is checked in a PERIODIC box: the excluded slab
/// then wraps into one contiguous region, and it has to be thicker than the
/// interaction range or the two fluid faces still see each other through it.
class HardWall : public ExternalPotential {
public:
    explicit HardWall(std::vector<double> diameters,
                      double z_left = 0.0, double z_right = -1.0)
        : radius_(std::move(diameters)), left_(z_left), right_(z_right) {
        for (double& r : radius_) r *= 0.5;
    }

    double beta_v(int species, Vec3 r) const override {
        const double z = r.z;
        const double R = radius_[static_cast<std::size_t>(species)];
        const bool blocked = (z < left_ + R)
                          || (right_ > left_ && z > right_ - R);
        return blocked ? std::numeric_limits<double>::infinity() : 0.0;
    }

    /// Where species i can first place its centre -- the point the contact
    /// theorem extrapolates to.
    double contact(int species) const {
        return left_ + radius_[static_cast<std::size_t>(species)];
    }

private:
    std::vector<double> radius_;
    double left_, right_;
};

/// A hard wall PLUS a purely attractive tail -- no soft repulsive hump.
///
/// Requested 2026-10-07 (cDFT_RDA_research's spec, the user's go): lj93 and
/// Steele bundle a repulsive core with the attraction in one functional form,
/// so near-wall packing and attractive enrichment cannot be separated on them.
/// Here the exclusion is EXACTLY HardWall's (centre of species i blocked within
/// d_i/2 of a face, the same left/right, the same infinity), and outside it
///
///     beta v_i(z) = -A_i g(s),   s = (distance to the face) - d_i/2 >= 0
///       kPow3:  g = (d_i/2 / (s + d_i/2))^3      the -z^-3 tail of the 9-3 wall,
///               anchored at contact; its range is tied to d_i
///       kExp:   g = exp(-s / lambda_i)          lambda_i = range * d_i, independent of A
///
/// so A_i = -beta v_i at contact.  Truncation, when `cut` > 0: g = 0 for
/// s > cut * d_i, with NO shift by default.  With `shift` (needs cut > 0) the tail is
///     g(s) - g(cut * d_i)  for s <= cut * d_i,   0 beyond,
/// i.e. continuous at the cut.  That is exactly what the GCMC truth's plane of frozen atoms
/// with an inverted pair table sums to (cDFT_data_gen, 2026-10-15): the plane sum of a pair
/// table truncated at the cut is the SHIFTED wall, and an unshifted step would need a delta
/// function in the table.  So: unshifted matches the truth only with the cut far out (slit's
/// default 15 d_i); shifted matches it at any cut.  A_i stays the coefficient in front of g,
/// so with a shift the contact value is A_i (1 - g(cut d_i)).  Both faces add, as in Lj93Wall.
///
/// ⭐ A_i = 0 for every species is BIT-IDENTICAL to HardWall: the tail is not
/// evaluated at all (no -0.0 is ever added).  That is the gate, and the reference
/// every increment in A is taken from.  Note that lj93 has no such limit: at zero
/// depth it is no wall at all, since its only repulsion is the soft 9 term.
class AttractiveHardWall : public ExternalPotential {
public:
    enum class Form { kPow3, kExp };

    AttractiveHardWall(std::vector<double> diameters, std::vector<double> depth,
                       Form form, double range, double cut,
                       double z_left = 0.0, double z_right = -1.0, bool shift = false)
        : radius_(std::move(diameters)), depth_(std::move(depth)), form_(form),
          range_(range), cut_(cut), left_(z_left), right_(z_right), shift_(shift) {
        for (double& r : radius_) r *= 0.5;
        if (depth_.size() != radius_.size())
            throw std::invalid_argument("AttractiveHardWall: one depth per species");
        if (form_ == Form::kExp && !(range_ > 0.0))
            throw std::invalid_argument("AttractiveHardWall: the exponential form needs a range > 0");
        if (shift_ && !(cut_ > 0.0))
            throw std::invalid_argument("AttractiveHardWall: a shift needs a cut > 0");
    }

    double beta_v(int species, Vec3 r) const override {
        const double z = r.z;
        const std::size_t s = static_cast<std::size_t>(species);
        const double R = radius_[s];
        const bool blocked = (z < left_ + R)
                          || (right_ > left_ && z > right_ - R);
        if (blocked) return std::numeric_limits<double>::infinity();
        const double A = depth_[s];
        if (A == 0.0) return 0.0;
        double v = -A * g(z - left_ - R, R);
        if (right_ > left_) v += -A * g(right_ - z - R, R);
        return v;
    }

    double contact(int species) const {
        return left_ + radius_[static_cast<std::size_t>(species)];
    }

private:
    double g(double s, double R) const {
        // range_ and cut_ are multiples of d_i = 2R
        const double sc = cut_ * 2.0 * R;
        if (cut_ > 0.0 && s > sc) return 0.0;
        const double v = g_raw(s, R);
        return shift_ ? v - g_raw(sc, R) : v;   // unshifted: exactly the old expression
    }
    double g_raw(double s, double R) const {
        if (form_ == Form::kExp) return std::exp(-s / (range_ * 2.0 * R));
        const double x = R / (s + R);
        return x * x * x;
    }
    std::vector<double> radius_, depth_;
    Form form_;
    double range_, cut_, left_, right_;
    bool shift_;
};

// ══════════════════════════════════════════════════════════════════════════
//  Soft walls
//
//  A hard wall is the only geometry for which the contact theorem holds, which
//  is why every gate in test_wall uses one.  Real adsorbents are soft, and a
//  soft wall needs a different exact check -- the Gibbs adsorption sum rule,
//  which is what test_adsorption exists for.
//
//  ── these diverge at z = 0, and that has a numerical consequence ─────────
//  beta V grows without bound as z -> 0, so exp(-beta V) underflows to exactly
//  zero well before the potential itself becomes infinite.  A cell in that
//  state is not "nearly empty", it is unrepresentable: the solver's positivity
//  requirement fails and the Euler-Lagrange map has no finite fixed point
//  there.  `Functional` therefore excludes cells above an explicit beta_v cut
//  (default 200, i.e. a Boltzmann factor of 1e-87) and REPORTS how many it
//  excluded.  That is a statement about double precision, not a fudge factor
//  -- and unlike the prototype's `if (vext < 200)` guard sitting next to a
//  potential capped at 4*eps*1e12, it is one rule in one place, and visible.
// ══════════════════════════════════════════════════════════════════════════

/// Lorentz-Berthelot mixing between a fluid species and a wall species.
inline std::vector<double> lb_sigma(const std::vector<double>& sigma_fluid,
                                    double sigma_wall) {
    std::vector<double> s(sigma_fluid.size());
    for (std::size_t i = 0; i < s.size(); ++i)
        s[i] = 0.5 * (sigma_fluid[i] + sigma_wall);
    return s;
}
inline std::vector<double> lb_epsilon(const std::vector<double>& eps_fluid,
                                      double eps_wall) {
    std::vector<double> e(eps_fluid.size());
    for (std::size_t i = 0; i < e.size(); ++i)
        e[i] = std::sqrt(eps_fluid[i] * eps_wall);
    return e;
}

namespace external_detail {
// Scale each power of two once, after the bounded mantissa product. This
// avoids overflowing/underflowing a ratio power that a finite coefficient
// would bring back into binary64 range. Used only outside the ordinary path.
inline double scaled_ratio_power(double coefficient, double sigma, double distance,
                                 int power, double factor = 1.0, int extra_exponent = 0) {
    if (coefficient == 0.0) return 0.0;
    int ec = 0, es = 0, ed = 0;
    const double mc = std::frexp(coefficient, &ec);
    const double ms = std::frexp(sigma, &es);
    const double md = std::frexp(distance, &ed);
    const double ratio = ms / md;
    double product = mc * factor;
    for (int k = 0; k < power; ++k) product *= ratio;
    return std::ldexp(product, ec + power * (es - ed) + extra_exponent);
}
}  // namespace external_detail

/// The 9-3 wall: LJ 12-6 integrated over a semi-infinite uniform solid.
///
///     beta V(z) = A [ (2/15)(s/z)^9 - (s/z)^3 ],   A = (2 pi/3) rho_w beta_eps s^3
///
/// Two exact properties, both gated:
///   * the minimum sits at z_min = (2/5)^(1/6) s, independent of every
///     amplitude -- so it tests the exponents alone;
///   * the well depth is exactly -(2/3) sqrt(5/2) A.
class Lj93Wall : public ExternalPotential {
public:
    /// `sigma_wf` and `beta_eps_wf` are the wall-fluid mixed parameters (see
    /// lb_sigma / lb_epsilon); `rho_wall` is the solid's number density.
    Lj93Wall(std::vector<double> sigma_wf, std::vector<double> beta_eps_wf,
             double rho_wall, double z_left = 0.0, double z_right = -1.0)
        : s_(std::move(sigma_wf)), left_(z_left), right_(z_right) {
        a_.resize(s_.size());
        for (std::size_t i = 0; i < s_.size(); ++i)
            a_[i] = (2.0 * kPiExt / 3.0) * rho_wall * beta_eps_wf[i]
                  * s_[i] * s_[i] * s_[i];
        cut_.assign(s_.size(), std::numeric_limits<double>::infinity());
        shift_.assign(s_.size(), 0.0);
    }

    /// Amplitude such that the well depth is exactly `beta_depth` (> 0).
    static Lj93Wall from_well_depth(std::vector<double> sigma_wf,
                                    const std::vector<double>& beta_depth,
                                    double z_left = 0.0, double z_right = -1.0) {
        Lj93Wall w(sigma_wf, std::vector<double>(sigma_wf.size(), 0.0), 0.0,
                   z_left, z_right);
        for (std::size_t i = 0; i < w.a_.size(); ++i)
            w.a_[i] = beta_depth[i] / ((2.0 / 3.0) * std::sqrt(2.5));
        return w;
    }

    /// PURELY REPULSIVE (WCA): the same wall truncated at its own minimum and
    /// lifted so it vanishes there.  The repulsive branch is left BIT-IDENTICAL
    /// to the parent's, so `wca93` and `lj93` at the same depth differ by the
    /// ATTRACTION AND NOTHING ELSE -- which is the whole point of having it.
    ///
    /// It fills the cell a hard wall and an LJ-93 wall leave empty:
    ///
    ///                  no attraction        attraction
    ///     sharp        HardWall             --
    ///     soft core    THIS                 Lj93Wall
    ///
    /// so "is the weight radius about the wall's SHARPNESS or about its
    /// ATTRACTION" becomes a measurement rather than an argument.  ⚠ The cut is
    /// PER SPECIES because z_min scales with sigma_i; ONE GLOBAL CUTOFF WOULD
    /// leave the larger species a sliver of attraction and clip the smaller one
    /// above its minimum -- a third potential, not a control.
    static Lj93Wall purely_repulsive(std::vector<double> sigma_wf,
                                     const std::vector<double>& beta_depth,
                                     double z_left = 0.0, double z_right = -1.0) {
        Lj93Wall w = from_well_depth(std::move(sigma_wf), beta_depth, z_left, z_right);
        for (std::size_t i = 0; i < w.a_.size(); ++i) {
            w.cut_[i]   = w.z_min(static_cast<int>(i));
            w.shift_[i] = -w.well_depth(static_cast<int>(i));   // > 0: lifts the minimum to 0
        }
        return w;
    }

    /// Where this face is truncated; infinite for the full 9-3.
    double cut(int species) const { return cut_[static_cast<std::size_t>(species)]; }

    double beta_v(int species, Vec3 r) const override {
        const double z = r.z;
        const std::size_t i = static_cast<std::size_t>(species);
        double v = one_face(i, z - left_);
        if (right_ > left_) v += one_face(i, right_ - z);
        return v;
    }

    /// z_min = (2/5)^(1/6) sigma -- amplitude-free, so it isolates the exponents.
    double z_min(int species) const {
        return std::pow(0.4, 1.0 / 6.0) * s_[static_cast<std::size_t>(species)];
    }
    /// -(2/3) sqrt(5/2) A, the value at that minimum.
    double well_depth(int species) const {
        return -(2.0 / 3.0) * std::sqrt(2.5) * a_[static_cast<std::size_t>(species)];
    }
    double amplitude(int species) const { return a_[static_cast<std::size_t>(species)]; }

private:
    static constexpr double kPiExt = 3.14159265358979323846;

    double one_face(std::size_t i, double d) const {
        if (!(d > 0.0)) return std::numeric_limits<double>::infinity();
        if (d >= cut_[i]) return 0.0;          // infinite cut_ => never taken
        if (a_[i] == 0.0) return 0.0;
        const double u = s_[i] / d, u3 = u * u * u;
        const double value = a_[i] * ((2.0 / 15.0) * u3 * u3 * u3 - u3) + shift_[i];
        if (std::isfinite(value) && std::isnormal(u3)) return value;
        const double repulsive = external_detail::scaled_ratio_power(a_[i], s_[i], d, 9, 2.0 / 15.0);
        if (std::isinf(repulsive)) return repulsive;
        return repulsive - external_detail::scaled_ratio_power(a_[i], s_[i], d, 3) + shift_[i];
    }

    std::vector<double> s_, a_, cut_, shift_;
    double left_, right_;
};

/// HARD CORE + PURE ATTRACTION: an infinite step at each species' own
/// z_min = (2/5)^(1/6) sigma_i, and the full 9-3 beyond it -- which on that
/// domain is MONOTONE ATTRACTIVE (V <= 0 everywhere, dV/dz > 0, force toward
/// the wall).  No soft repulsive region is ever sampled.
///
/// This is the OTHER missing cell, and the better-controlled one:
///
///                  no attraction           attraction
///     hard core    hard93 walldepth = 0    hard93 walldepth > 0
///     soft core    wca93                   lj93
///
/// ⭐ WHY THE TOP ROW IS THE ONE THAT ISOLATES ATTRACTION. The hard core PINS
/// THE EXCLUSION PLANE, and z_min is amplitude-free, so changing `walldepth`
/// moves the attraction WITHOUT MOVING THE WALL: the two runs have IDENTICAL
/// accessible width and differ by the attractive tail and nothing else. The
/// wca93/lj93 pair shares its repulsive branch bit for bit but NOT its
/// accessible width -- at H = 2 the soft core excludes far more than the hard
/// plane does (measured: N0 = 8.01 against 14.01) -- so that pair changes two
/// things at once and cannot carry the causal claim on its own.
///
/// ⚠ `walldepth = 0` is not a degenerate case to be special-cased away: it IS
/// the matched control, and it must be the SAME wall class with one parameter
/// zeroed rather than a separately-constructed hard wall, or the plane can
/// drift between the two arms without anything noticing.
class Hard93Wall : public ExternalPotential {
public:
    /// `sigma_wf` per species; `beta_depth` the 9-3 well depth (>= 0, 0 = the
    /// bare hard wall at the same plane).
    static Hard93Wall from_well_depth(std::vector<double> sigma_wf,
                                      const std::vector<double>& beta_depth,
                                      double z_left = 0.0, double z_right = -1.0) {
        Hard93Wall w;
        w.tail_ = Lj93Wall::from_well_depth(sigma_wf, beta_depth, z_left, z_right);
        w.core_.resize(sigma_wf.size());
        for (std::size_t i = 0; i < sigma_wf.size(); ++i)
            w.core_[i] = std::pow(0.4, 1.0 / 6.0) * sigma_wf[i];
        w.left_ = z_left; w.right_ = z_right;
        return w;
    }

    double beta_v(int species, Vec3 r) const override {
        const std::size_t i = static_cast<std::size_t>(species);
        const double z = r.z;
        // Compare the advertised planes directly. Subtracting a face again
        // can round a reported contact back inside the excluded region.
        const bool blocked = z < left_ + core_[i]
                          || (right_ > left_ && z > right_ - core_[i]);
        if (blocked) return std::numeric_limits<double>::infinity();
        return tail_.beta_v(species, r);
    }

    /// Where species i can first place its centre -- pinned, and INDEPENDENT of
    /// the depth, which is what makes the depth sweep a controlled one.
    double contact(int species) const {
        return left_ + core_[static_cast<std::size_t>(species)];
    }
    double well_depth(int species) const { return tail_.well_depth(species); }

private:
    Hard93Wall() = default;
    Lj93Wall tail_{std::vector<double>{}, std::vector<double>{}, 0.0};
    std::vector<double> core_;
    double left_ = 0.0, right_ = -1.0;
};

/// A CLOSED SPHERICAL CAVITY of radius R in a uniform solid: the fluid lives at
/// r < R and the wall medium fills everything outside.
///
/// This is the single-cage control.  A slit confines in ONE direction and a
/// cavity in THREE, so nothing about a slit of width H carries over to a cavity
/// of diameter H by assertion -- it has to be computed, which is what this is.
///
/// Integrating LJ 12-6 over the exterior region r' > R is elementary.  For a
/// single power n > 4 and a source point at r < R,
///
///   I_n(r) = (2 pi rho_w)/((n-2) r)
///            * { [(R-r)^(4-n) - (R+r)^(4-n)]/(n-4)
///              + r[(R-r)^(3-n) + (R+r)^(3-n)]/(n-3) }
///
/// and beta V(r) = 4 beta_eps [ s^12 I_12(r) - s^6 I_6(r) ].
///
/// ⭐ THE GATE, and it costs nothing: as R -> infinity at fixed s = R - r this
/// reduces EXACTLY to Lj93Wall's
///     beta V = (2 pi/3) rho_w beta_eps s^3 [ (2/15)(s/z)^9 - (s/z)^3 ],
/// with no fitted constant anywhere -- the flat-wall amplitude 2 pi/3 and the
/// 2/15 both fall out of the same two integrals.  A curvature expression that
/// does not flatten to the flat answer is wrong, and `cavity --gate` checks it.
///
/// The r -> 0 limit is finite and is taken explicitly (both the 1/r prefactor
/// and the brace vanish linearly): I_n(0) = 4 pi rho_w R^(3-n)/(n-3), which is
/// just the exterior integral of 1/r'^n about the centre.
class Lj93Cavity : public ExternalPotential {
public:
    /// `sigma_wf` and `beta_eps_wf` are wall-fluid mixed parameters, one per
    /// species; `R` is the radius of the medium's inner surface, so 2R is the
    /// free diameter in the same sense as a slit's H and as the largest sphere
    /// that fits a MOF cage.  `centre` is where the cavity sits in the box.
    Lj93Cavity(std::vector<double> sigma_wf, std::vector<double> beta_eps_wf,
               double rho_wall, double R, Vec3 centre)
        : s_(std::move(sigma_wf)), R_(R), c_(centre) {
        a_.resize(s_.size());
        for (std::size_t i = 0; i < s_.size(); ++i)
            a_[i] = 4.0 * rho_wall * beta_eps_wf[i];
    }

    /// Amplitude scaled so the well bottom is exactly `beta_depth` (> 0) deep.
    /// The whole potential is linear in rho_w * beta_eps, so this is one
    /// evaluation of the shape followed by one division -- the same trick
    /// Lj93Wall::from_well_depth uses, except that here the shape depends on R
    /// and has no closed-form minimum, so the minimum is FOUND rather than
    /// quoted.  That is the honest version: a curved wall's well is not
    /// -(2/3)sqrt(5/2) A.
    static Lj93Cavity from_well_depth(std::vector<double> sigma_wf,
                                      const std::vector<double>& beta_depth,
                                      double R, Vec3 centre) {
        Lj93Cavity w(sigma_wf, std::vector<double>(sigma_wf.size(), 1.0),
                     1.0, R, centre);
        for (std::size_t i = 0; i < w.a_.size(); ++i) {
            const double shape = w.shape_min(i);          // < 0
            w.a_[i] = (shape < 0.0) ? -beta_depth[i] / shape * w.a_[i] : 0.0;
        }
        return w;
    }

    double beta_v(int species, Vec3 r) const override {
        const double dx = r.x - c_.x, dy = r.y - c_.y, dz = r.z - c_.z;
        return radial(static_cast<std::size_t>(species),
                      std::sqrt(dx * dx + dy * dy + dz * dz));
    }

    /// beta V at distance `rr` from the centre.  Public because the gate and
    /// the run header both want the profile without going through a Vec3.
    double radial(std::size_t i, double rr) const {
        if (!(rr < R_)) return std::numeric_limits<double>::infinity();
        if (a_[i] == 0.0) return 0.0;
        const double s3 = s_[i] * s_[i] * s_[i], s6 = s3 * s3;
        return a_[i] * (s6 * s6 * integral(12, rr) - s6 * integral(6, rr));
    }

    double radius() const { return R_; }
    Vec3 centre() const { return c_; }

    /// The well bottom and where it sits, found by a scan then a golden
    /// section -- there is no closed form once the wall is curved.
    void well(std::size_t i, double* depth, double* at) const {
        double best = 0.0, arg = -1.0;
        const int M = 20000;
        int best_k = -1;
        const auto record = [&](double rr) {
            const double v = radial(i, rr);
            if (std::isfinite(v) && v < best) { best = v; arg = rr; }
            return v;
        };
        for (int k = 1; k <= M; ++k) {
            const double rr = R_ * (1.0 - static_cast<double>(k) / M);
            const double previous = best;
            record(rr);
            if (best < previous) best_k = k;
        }
        if (best_k >= 0) {
            double lo = R_ * std::max(0.0, 1.0 - static_cast<double>(best_k + 1) / M);
            double hi = R_ * (1.0 - static_cast<double>(best_k - 1) / M);
            const double gr = (std::sqrt(5.0) - 1.0) / 2.0;
            for (int it = 0; it < 100; ++it) {
                const double a = hi - gr * (hi - lo), b = lo + gr * (hi - lo);
                if (record(a) < record(b)) hi = b; else lo = a;
            }
            record(0.5 * (lo + hi));
        }
        if (depth) *depth = best;
        if (at) *at = arg;
    }

private:
    static constexpr double kPiCav = 3.14159265358979323846;

    /// The exterior integral of 1/|r - r'|^n, without the amplitude.
    double integral(int n, double rr) const {
        // Factor the even-power differences before evaluation.  This is the
        // same exterior integral, with no cancellation or 1/r at the centre.
        // (R-r)(1+r/R) also retains the near-wall gap without R^2-r^2.
        const double x = rr / R_, x2 = x * x;
        const double u = 1.0 / ((R_ - rr) * (1.0 + x));
        const double u3 = u * u * u;
        if (n == 6) return (4.0 * kPiCav / 3.0) * u3;
        const double polynomial = ((15.0 * x2 + 63.0) * x2 + 45.0) * x2 + 5.0;
        return (4.0 * kPiCav / 45.0) * polynomial * u3 * u3 * u3;
    }

    /// beta V at the minimum with a_ = 4 (i.e. rho_w * beta_eps = 1).
    double shape_min(std::size_t i) const {
        double d = 0.0;
        well(i, &d, nullptr);
        return d;
    }

    std::vector<double> s_, a_;
    double R_;
    Vec3 c_;
};

/// TWO cavities sharing a window: the step between one cage and a framework.
///
/// The fluid lives in S1 ∪ S2 -- two spheres whose centres are a distance L
/// apart -- and the wall medium fills everything else.  One parameter, L,
/// controls the connection: at L = R1 + R2 the spheres touch and the window is
/// a point; smaller L opens it.
///
/// ⚠ WHY A PARAMETER AND NOT IRMOF-1'S OWN SPACING.  Measured from the
/// framework, IRMOF-1's adjacent cages sit L = 3.4627 sigma apart with free
/// radii 2.0166 and 1.5912, so the FREE spheres do overlap (window radius
/// 0.5025 sigma).  But a fluid sphere's CENTRE is confined to radius R - d/2,
/// and 1.5281 + 1.1027 = 2.6308 < 3.4627 -- the accessible regions do not touch
/// at all.  A union of two spheres is simply the wrong shape for a real MOF
/// window, which is an opening between framework atoms and not a lens.  So this
/// is not an attempt to reproduce IRMOF-1: it is the model that asks HOW WIDE A
/// WINDOW has to be before two cages' transitions stop being independent, and L
/// is the axis of that question.
///
/// ── the integral ───────────────────────────────────────────────────────────
///
/// At a point inside the union, integrate the material directly along each
/// source-centred ray. Each ball contributes a fluid interval; their union is
/// removed from [0,infinity). Every remaining material interval starts at a
/// positive radius. Its radial measure is
///
///   integral s^(2-n) ds = (s_lo^(3-n) - s_hi^(3-n))/(n-3).
///
/// This avoids subtracting two separately divergent cavity contributions at
/// the window. The final unbounded interval is included explicitly.
///
/// ⚠ The angular rule is the MIDPOINT rule on a uniform (cos θ, φ) grid, not
/// Gauss-Legendre.  The integrand is piecewise smooth in angle -- the ray's
/// intersection with a sphere appears and disappears across a cone of
/// directions -- so a high-order rule buys nothing and refinement is the only
/// honest error control.  `n_theta`/`n_phi` are exposed so convergence can be
/// shown rather than asserted.
class DumbbellCavity : public ExternalPotential {
public:
    DumbbellCavity(std::vector<double> sigma_wf, std::vector<double> beta_eps_wf,
                   double rho_wall, double R1, double R2, Vec3 c1, Vec3 c2,
                   int n_theta = 48, int n_phi = 96)
        : s_(std::move(sigma_wf)), R1_(R1), R2_(R2), c1_(c1), c2_(c2),
          nt_(n_theta), np_(n_phi) {
        if (nt_ <= 0 || np_ <= 0)
            throw std::invalid_argument("DumbbellCavity: angular counts must be positive");
        a_.resize(s_.size());
        for (std::size_t i = 0; i < s_.size(); ++i)
            a_[i] = 4.0 * rho_wall * beta_eps_wf[i];
    }

    /// Scale the sampled half-plane minimum to `beta_depth` below zero.
    /// This scan does not certify a global minimum of the finite angular rule.
    static DumbbellCavity from_well_depth(std::vector<double> sigma_wf,
                                          const std::vector<double>& beta_depth,
                                          double R1, double R2, Vec3 c1, Vec3 c2,
                                          int n_theta = 48, int n_phi = 96) {
        DumbbellCavity w(sigma_wf, std::vector<double>(sigma_wf.size(), 1.0),
                         1.0, R1, R2, c1, c2, n_theta, n_phi);
        for (std::size_t i = 0; i < w.a_.size(); ++i) {
            const double shape = w.scan_min(i);            // < 0
            w.a_[i] = (shape < 0.0) ? -beta_depth[i] / shape * w.a_[i] : 0.0;
        }
        return w;
    }

    double beta_v(int species, Vec3 r) const override {
        const std::size_t i = static_cast<std::size_t>(species);
        if (!inside(r, c1_, R1_) && !inside(r, c2_, R2_))
            return std::numeric_limits<double>::infinity();
        if (a_[i] == 0.0) return 0.0;
        const double s3 = s_[i] * s_[i] * s_[i], s6 = s3 * s3;
        const double i12 = wall_integral(12, r), i6 = wall_integral(6, r);
        if (!std::isfinite(i12) || !std::isfinite(i6))
            return std::numeric_limits<double>::infinity();
        return a_[i] * (s6 * s6 * i12 - s6 * i6);
    }

    /// Deepest sampled beta*V on the selected half-plane, and its sample point.
    ///
    /// The continuum potential is axisymmetric, which motivates this 2D scan.
    /// The finite world-axis angular rule is not exactly rotation invariant;
    /// neither the scan nor its depth factory certifies a global 3D well.
    void well(std::size_t i, double* depth, Vec3* at) const {
        const double L = dist();
        double ex[3], ez[3];
        if (L > 1e-12) {
            ez[0] = (c2_.x - c1_.x) / L; ez[1] = (c2_.y - c1_.y) / L;
            ez[2] = (c2_.z - c1_.z) / L;
        } else { ez[0] = 0; ez[1] = 0; ez[2] = 1; }
        const double h[3] = {(std::fabs(ez[0]) < 0.9) ? 1.0 : 0.0,
                             (std::fabs(ez[0]) < 0.9) ? 0.0 : 1.0, 0.0};
        const double d = h[0]*ez[0] + h[1]*ez[1] + h[2]*ez[2];
        ex[0] = h[0] - d*ez[0]; ex[1] = h[1] - d*ez[1]; ex[2] = h[2] - d*ez[2];
        const double ln = std::sqrt(ex[0]*ex[0] + ex[1]*ex[1] + ex[2]*ex[2]);
        ex[0] /= ln; ex[1] /= ln; ex[2] /= ln;

        double best = 0.0;
        Vec3 arg{0, 0, 0};
        const int M = 120;
        const double zlo = -R1_ - 0.05, zhi = L + R2_ + 0.05;
        const double rmax = std::max(R1_, R2_);
        for (int iz = 0; iz <= M; ++iz) {
            const double z = zlo + (zhi - zlo) * iz / M;
            for (int ir = 0; ir <= M / 2; ++ir) {
                const double rad = rmax * (2.0 * ir / M);
                const Vec3 p{c1_.x + z * ez[0] + rad * ex[0],
                             c1_.y + z * ez[1] + rad * ex[1],
                             c1_.z + z * ez[2] + rad * ex[2]};
                const double v = beta_v(static_cast<int>(i), p);
                if (std::isfinite(v) && v < best) { best = v; arg = p; }
            }
        }
        if (depth) *depth = best;
        if (at) *at = arg;
    }

    double dist() const {
        const double dx = c2_.x - c1_.x, dy = c2_.y - c1_.y, dz = c2_.z - c1_.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    /// Radius of the circle where the two spheres meet; 0 when they only touch.
    double window_radius() const {
        const double L = dist();
        if (!(L < R1_ + R2_) || !(L > std::fabs(R1_ - R2_))) return 0.0;
        const double x = (L * L + R1_ * R1_ - R2_ * R2_) / (2.0 * L);
        const double q = R1_ * R1_ - x * x;
        return q > 0.0 ? std::sqrt(q) : 0.0;
    }

    /// ∫ over the wall of 1/|r-r'|^n, without the amplitude.  +inf if r is in
    /// the wall (there is no fluid there).
    ///
    /// ⚠ ALONG EACH RAY, DIRECTLY -- and the first version did not, which is
    /// the whole story of this function.  Writing it as
    /// ∫_{complement of a} - ∫_{b\a} looks like it avoids a cancellation, and
    /// it does everywhere except AT THE WINDOW: there b\a hugs a's surface, so
    /// as r approaches that surface both terms diverge and their difference is
    /// two enormous numbers subtracted.  Measured: well depths of -7e20, -9e28,
    /// -4e13 where the answer is about -14, and with the wrong SIGN too -- a
    /// point pressed against a wall must be repelled.
    ///
    /// The ray form has no cancellation anywhere.  A ray from r meets each
    /// sphere in one interval; the cavity along the ray is their union, the
    /// wall is what is left of [0, inf), and every piece of it starts at a
    /// strictly positive s because r is inside the cavity.  Each piece is
    /// closed form, ∫ s^(2-n) ds = (s_lo^(3-n) - s_hi^(3-n))/(n-3), the last
    /// piece's upper limit being infinity and contributing nothing.
    ///
    /// It is CONTINUOUS in direction, which the previous version was only after
    /// being told where its cone was: a ray going tangent to the second sphere
    /// has its interval shrink to a point and contribute zero, so nothing
    /// jumps.  What is left is a C0 kink where the two intervals meet.
    double wall_integral(int n, Vec3 r) const {
        // The infinite exterior has a divergent radial tail for n <= 3.
        if (n <= 3) return std::numeric_limits<double>::infinity();
        const bool in1 = inside(r, c1_, R1_), in2 = inside(r, c2_, R2_);
        if (!in1 && !in2) return std::numeric_limits<double>::infinity();
        const double p = static_cast<double>(n);
        const double v1[3] = {r.x - c1_.x, r.y - c1_.y, r.z - c1_.z};
        const double v2[3] = {r.x - c2_.x, r.y - c2_.y, r.z - c2_.z};
        const double norm1 = std::hypot(v1[0], v1[1], v1[2]);
        const double norm2 = std::hypot(v2[0], v2[1], v2[2]);
        const double q1 = (norm1 - R1_) * (norm1 + R1_);
        const double q2 = (norm2 - R2_) * (norm2 + R2_);
        const double wmu = 2.0 / nt_, wph = 2.0 * kPiDb / np_;
        double acc = 0.0;
        for (int i = 0; i < nt_; ++i) {
            const double mu = -1.0 + (i + 0.5) * wmu;
            const double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
            for (int j = 0; j < np_; ++j) {
                const double ph = (j + 0.5) * wph;
                const double nx = st * std::cos(ph), ny = st * std::sin(ph), nz = mu;
                double lo[2], hi[2];
                int m = 0;
                const auto interval = [&](const double* v, double q) {
                    const double b = v[0]*nx + v[1]*ny + v[2]*nz;
                    const double disc = b*b - q;
                    if (!(disc > 0.0)) return;
                    // One root is a same-sign sum; recover the other from
                    // their product q. This retains a representable exit gap.
                    const double root = -b - std::copysign(std::sqrt(disc), b);
                    const double other = q / root;
                    const double t1 = std::min(root, other), t2 = std::max(root, other);
                    if (t2 > 0.0) { lo[m] = std::max(t1, 0.0); hi[m] = t2; ++m; }
                };
                interval(v1, q1); interval(v2, q2);
                if (m == 2 && lo[1] < lo[0]) {
                    std::swap(lo[0], lo[1]); std::swap(hi[0], hi[1]);
                }
                double cur = 0.0, sub = 0.0;
                for (int k = 0; k < m; ++k) {
                    // cur > 0 whenever this fires: r is inside the cavity, so
                    // the first interval starts at 0 and cur only advances.
                    if (lo[k] > cur)
                        sub += std::pow(cur, 3.0 - p) - std::pow(lo[k], 3.0 - p);
                    cur = std::max(cur, hi[k]);
                }
                sub += std::pow(cur, 3.0 - p);      // the tail out to infinity
                acc += wmu * wph * sub / (p - 3.0);
            }
        }
        return acc;
    }

private:
    static constexpr double kPiDb = 3.14159265358979323846;

    static bool inside(Vec3 r, Vec3 c, double R) {
        const double dx = r.x - c.x, dy = r.y - c.y, dz = r.z - c.z;
        return std::hypot(dx, dy, dz) < R;
    }

    double scan_min(std::size_t i) const {
        double d = 0.0;
        well(i, &d, nullptr);
        return d;
    }

    std::vector<double> s_, a_;
    double R1_, R2_;
    Vec3 c1_, c2_;
    int nt_, np_;
};

/// The same cavity with no attraction: a hard sphere of radius R containing the
/// fluid.  The no-attraction baseline, exactly as HardWall is for the slit.
class HardCavity : public ExternalPotential {
public:
    HardCavity(std::vector<double> d_hs, double R, Vec3 centre)
        : d_(std::move(d_hs)), R_(R), c_(centre) {}

    double beta_v(int species, Vec3 r) const override {
        const double dx = r.x - c_.x, dy = r.y - c_.y, dz = r.z - c_.z;
        const double rr = std::sqrt(dx * dx + dy * dy + dz * dz);
        // A sphere of species i has its CENTRE excluded beyond R - d_i/2, the
        // same convention HardWall uses at a flat face.
        return (rr < R_ - 0.5 * d_[static_cast<std::size_t>(species)])
            ? 0.0 : std::numeric_limits<double>::infinity();
    }

    double radius() const { return R_; }

private:
    std::vector<double> d_;
    double R_;
    Vec3 c_;
};

/// Steele's 10-4-3 potential for a layered solid (graphite and the like):
///
///     beta V(z) = 2 pi rho_w beta_eps s^2 D
///                 [ (2/5)(s/z)^10 - (s/z)^4 - s^4 / (3 D (z + 0.61 D)^3) ]
///
/// D is the interlayer spacing (3.35 A for graphite).  The first two terms are
/// the exact 10-4 potential of the surface layer; the third is the continuum
/// approximation to every layer beneath it.
///
/// The gate that ties this to Lj93Wall is exact and worth stating: as z -> inf
/// BOTH reduce to the same continuum dispersion tail,
///
///     beta V -> -(2 pi/3) rho_w beta_eps s^6 / z^3
///
/// -- the 10 and 4 powers die faster than the 3.  So two independently written
/// potentials must agree asymptotically to whatever precision the neglected
/// powers allow, with no fitted constant anywhere.
class SteeleWall : public ExternalPotential {
public:
    SteeleWall(std::vector<double> sigma_wf, std::vector<double> beta_eps_wf,
               double rho_wall, double delta = 3.35,
               double z_left = 0.0, double z_right = -1.0)
        : s_(std::move(sigma_wf)), delta_(delta), left_(z_left), right_(z_right) {
        pre_.resize(s_.size());
        for (std::size_t i = 0; i < s_.size(); ++i)
            pre_[i] = 2.0 * kPiExt * rho_wall * beta_eps_wf[i] * s_[i] * s_[i] * delta_;
    }

    double beta_v(int species, Vec3 r) const override {
        const double z = r.z;
        const std::size_t i = static_cast<std::size_t>(species);
        double v = one_face(i, z - left_);
        if (right_ > left_) v += one_face(i, right_ - z);
        return v;
    }

    double delta() const { return delta_; }

private:
    static constexpr double kPiExt = 3.14159265358979323846;

    double one_face(std::size_t i, double d) const {
        if (!(d > 0.0)) return std::numeric_limits<double>::infinity();
        if (pre_[i] == 0.0) return 0.0;
        const double u = s_[i] / d;
        const double u2 = u * u, u4 = u2 * u2;
        const double s4 = s_[i] * s_[i] * s_[i] * s_[i];
        const double layered = s4 / (3.0 * delta_ * std::pow(d + 0.61 * delta_, 3));
        const double value = pre_[i] * ((2.0 / 5.0) * u4 * u4 * u2 - u4 - layered);
        if (std::isfinite(value) && std::isnormal(u4)) return value;
        const double repulsive = external_detail::scaled_ratio_power(pre_[i], s_[i], d, 10, 2.0 / 5.0);
        if (std::isinf(repulsive)) return repulsive;
        const double surface = external_detail::scaled_ratio_power(pre_[i], s_[i], d, 4);
        int es = 0, ed = 0;
        const double ms = std::frexp(s_[i], &es), md = std::frexp(delta_, &ed);
        const double continuum = external_detail::scaled_ratio_power(
            pre_[i], s_[i], d + 0.61 * delta_, 3, ms / (3.0 * md), es - ed);
        return repulsive - surface - continuum;
    }

    std::vector<double> s_, pre_;
    double delta_, left_, right_;
};

}  // namespace cdft
