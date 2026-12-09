#pragma once
//  cdft::TensorCubicSpline -- a tensor-product cubic B-spline interpolant on a
//  uniform box, carrying its own value, gradient and Hessian in closed form.
//
//  ── why this exists ──────────────────────────────────────────────────────
//  `FmsaBulkModel::beta_f_tail` is called once per cell per iteration, and one
//  exact FMSA evaluation is ~0.8 ms, so the model's tail free energy has to be
//  tabulated.  What a table has to survive is not the value gate but the
//  DERIVATIVE gates: the engine's Newton step wants a Hessian, and
//  kModelWtd_Pot_dRho_ResMf's gradient is checked against a finite difference of the value.
//  So the interpolant must be C2, and it must be able to state its own
//  derivatives rather than have them differenced out of it.
//
//  Cubic B-splines on uniform knots are the smallest thing with both
//  properties.  The interpolant is C2 across every node by construction (a
//  cubic B-spline is C2 wherever its knots are simple), and its derivatives are
//  the same 4^d sum with one basis factor replaced -- no extra tables, no
//  one-sided differences, no h to choose.
//
//  ── the end condition, and why not-a-knot ────────────────────────────────
//  m data points determine only m of the m+2 coefficients; two more conditions
//  are needed per axis.  NOT-A-KNOT (continuous third derivative across the
//  second and second-to-last knot) is used, not the natural condition, for one
//  reason that matters here: the natural condition forces f'' = 0 at the box
//  face, and the face rho_i = 0 is not a place where the tail free energy has
//  zero curvature -- it is exactly where the leading rho^2 behaviour lives.
//  Imposing it would put an O(h^2) error on the boundary, i.e. on the wall.
//
//  Not-a-knot also makes the interpolant reproduce cubics EXACTLY (a global
//  cubic has a continuous third derivative, so it satisfies the end conditions
//  and lies in the spline space).  That is the sharpest available test of the
//  whole construction, and it is what `test_adapter` gates on.
//
//  ── the low face: optionally CLAMPED to the model's own slope ────────────
//  Not-a-knot pins nothing about the slope at a face, and its end-point slope
//  error is O(h^3) f''''.  For a tail free energy that is the whole story at
//  the origin: f is O(rho^2) there, so f'(0) = 0, but the interpolant's slope in
//  the first cell is some constant -- measured -8.3e-3 kT per particle at
//  T* = 0.9 with 17 nodes, falling ~8x per doubling of the nodes -- and that
//  constant is exactly beta mu_ex(rho -> 0), which should vanish.  Subtracting
//  the quadratic part first cannot help: not-a-knot reproduces cubics, so the
//  error lives entirely in the quartic-and-up remainder (2026-09-30).
//
//  `build` therefore takes, per axis, an optional array of the slope d f / d x_d
//  on the face x_d = lo[d].  On such an axis the low-end row becomes the
//  Hermite condition (-c_{-1} + c_1) / (2h) = slope; the high end stays
//  not-a-knot.  The slope data are carried through the passes along the OTHER
//  axes with not-a-knot, so the face slope is interpolated along the face and
//  matches the data exactly at the face's nodes -- and no corner mixed
//  derivative is ever needed.  With every axis clamped to zero at the origin the
//  gradient there is zero to rounding, for any number of species.
//
//  ── outside the box ──────────────────────────────────────────────────────
//  Queries outside [lo, hi] are NOT clamped: the cell index is clamped and the
//  local parameter is allowed past [0,1], which continues the end cell's cubic
//  analytically.  That keeps the interpolant C2 across the face -- a clamp
//  would put a kink there, and a kink in beta_f_tail is exactly what the
//  gradient gate would then report as an engine bug.  A cubic does grow outside
//  its cell, so `excursion()` records how far any query has gone, in units of
//  the axis span, and the caller is expected to look at it.

#include <cstddef>
#include <vector>

namespace cdft {

class TensorCubicSpline {
public:
    /// `m[d]` nodes per axis, uniformly covering [lo[d], hi[d]]; `values` in C
    /// order (axis 0 slowest).  Each axis needs m >= 4 for the two not-a-knot
    /// conditions to be distinct. A failed build preserves the previous spline,
    /// including readiness, coefficients, geometry, low-face flags and excursion.
    /// A successful build publishes the completed replacement and resets excursion.
    /// Endpoints/data/slopes must be finite, the rounded spacing finite and positive,
    /// and padded tensor/dense-axis storage representable. Invalid inputs throw
    /// invalid_argument; non-finite solved coefficients throw runtime_error.
    /// Finite coefficients do not imply finite derivatives at extreme scales.
    void build(const std::vector<int>& m, const std::vector<double>& lo,
               const std::vector<double>& hi, const std::vector<double>& values);

    /// As above, with the low face of axis d clamped to `low_slope[d]` when that
    /// entry is non-empty: d f / d x_d at the nodes of the face x_d = lo[d], in C
    /// order over the other axes (axis d collapsed).  An empty entry keeps
    /// not-a-knot on that axis.  `low_slope.size()` must be 0 or the dimension.
    void build(const std::vector<int>& m, const std::vector<double>& lo,
               const std::vector<double>& hi, const std::vector<double>& values,
               const std::vector<std::vector<double>>& low_slope);

    /// Validate grid geometry and representable node/padded/dense storage before
    /// a caller allocates samples or invokes a provider. Returns the node count.
    static std::size_t validate_grid(const std::vector<int>& m,
                                     const std::vector<double>& lo,
                                     const std::vector<double>& hi);

    /// True on an axis whose low face was clamped.
    bool low_clamped(int d) const { return clamped_[static_cast<std::size_t>(d)]; }

    int dim() const { return static_cast<int>(m_.size()); }
    bool ready() const { return !m_.empty(); }
    double lo(int d) const { return lo_[static_cast<std::size_t>(d)]; }
    double hi(int d) const { return hi_[static_cast<std::size_t>(d)]; }
    int nodes(int d) const { return m_[static_cast<std::size_t>(d)]; }

    /// Value, and -- when the pointers are non-null -- the gradient (length d)
    /// and the Hessian (d x d, row-major, exactly symmetric).  One pass: the
    /// three share the same 4^d coefficient sweep. Optional `third` has d^3
    /// entries [i][j][k] on the selected cell; at a join it is one side's
    /// polynomial derivative, not an ordinary third derivative. Coordinates must
    /// be finite and normalize to finite grid coordinates. A rejected evaluation
    /// preserves requested output arrays and excursion; non-finite computed
    /// requested results throw runtime_error. Output arrays must not overlap.
    double eval(const double* x, double* grad, double* hess, double* third = nullptr) const;

    /// Whether the scalar's pure third partials jump at an internal knot.
    /// Uses a relative 2048-epsilon node band and a 2048-epsilon weighted sum
    /// allowance. End-cell extrapolation creates no join at the box faces.
    bool has_third_join(const double* x) const;

    /// Left minus right pure third partial at internal node `node` on `axis`,
    /// multiplied by that axis's spacing cubed. Other coordinates use x.
    /// The coordinate on `axis` is unused; in one dimension x may be null.
    /// Optional magnitude is the absolute coefficient-term sum in the same
    /// units, for combining jumps with additional C2 energy contributions.
    double third_jump_at_node(const double* x, int axis, int node,
                              double* magnitude = nullptr) const;

    /// ── the SHARED part of an evaluation ────────────────────────────────
    ///
    /// `base` and the basis factors depend on the POINT only, not on the coefficients,
    /// so a family of splines on the same knots can compute them once and then do one
    /// dot product each.  Measured on the separable rung: evaluating 212 splines the
    /// ordinary way costs 7.77 s per functional evaluation over a 52^3 grid -- more
    /// than the convolutions it feeds -- because the basis is recomputed 212 times for
    /// the same point.
    ///
    /// `off` holds the 4^d coefficient offsets and `w`, `wg`, `wh` the value, gradient
    /// and Hessian weights of each.  A caller applies them to its own coefficient array
    /// with `apply`.
    struct Stencil {
        int nd = 0, ncombo = 0;
        std::vector<std::size_t> off;
        std::vector<double> w;     ///< ncombo
        std::vector<double> wg;    ///< ncombo * nd
        std::vector<double> wh;    ///< ncombo * nd * nd
    };
    /// A refusal or allocation failure preserves out's logical contents and
    /// excursion. Successful weights must be finite before publication.
    void stencil(const double* x, Stencil& out) const;

    /// value = sum_q coef[off[q]] * w[q], and likewise for the derivatives.
    static double apply(const Stencil& s, const double* coef,
                        double* grad, double* hess);

    /// The coefficient array, so a family sharing knots can gather them.
    const std::vector<double>& coefficients() const { return coef_; }

    double value(const double* x) const { return eval(x, nullptr, nullptr); }

    /// The largest distance any query has gone outside the box, in units of
    /// that axis's span; 0 while every query has stayed inside.  Mutable state,
    /// deliberately: it is a diagnostic about the CALLER, not about the spline.
    double excursion() const { return excursion_; }
    void reset_excursion() const { excursion_ = 0.0; }

private:
    // Called only on a private candidate; the public builder commits by no-throw move.
    void build_in_place(const std::vector<int>& m, const std::vector<double>& lo,
                        const std::vector<double>& hi, const std::vector<double>& values,
                        const std::vector<std::vector<double>>& low_slope);
    void validate_query(const double* x, int skip_axis = -1) const;
    double query_coordinates(const double* x, double* u, int* base,
                             int skip_axis = -1) const;
    std::vector<int> m_;
    std::vector<double> lo_, hi_, h_;
    std::vector<std::size_t> stride_;   ///< over the coefficient array
    std::vector<double> coef_;
    std::vector<bool> clamped_;
    mutable double excursion_ = 0.0;
};

}  // namespace cdft
