#include "tensor_spline.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cdft {
namespace {

/// The (m+2) x (m+2) system for one axis: m interpolation rows, plus the two
/// end rows.
///
/// A uniform cubic B-spline takes the value (c_{t-1} + 4 c_t + c_{t+1})/6 at
/// node t, and its third derivative on cell s is
/// (-c_{s-1} + 3 c_s - 3 c_{s+1} + c_{s+2})/h^3.  Equating that across the
/// knot t = 1 gives -c_{-1} + 4 c_0 - 6 c_1 + 4 c_2 - c_3 = 0, and likewise at
/// the far end.  Storage index j holds c_{j-1}.
///
/// With `clamped_low` the first row is instead the slope at node 0, which for
/// a uniform cubic B-spline is (c_1 - c_{-1}) / (2h): the row reads
/// -c_{-1} + c_1 and its right-hand side is 2 h f'(x_0).  The far end stays
/// not-a-knot.
Eigen::MatrixXd collocation(int m, bool clamped_low) {
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m + 2, m + 2);
    const double w[5] = {-1.0, 4.0, -6.0, 4.0, -1.0};
    for (int q = 0; q < 5; ++q) {
        A(0, q) = w[q];
        A(m + 1, m - 3 + q) = w[q];
    }
    if (clamped_low) {
        A.row(0).setZero();
        A(0, 0) = -1.0;
        A(0, 2) = 1.0;
    }
    for (int t = 0; t < m; ++t) {
        A(t + 1, t)     = 1.0 / 6.0;
        A(t + 1, t + 1) = 4.0 / 6.0;
        A(t + 1, t + 2) = 1.0 / 6.0;
    }
    return A;
}

/// One interpolation pass along axis `d` of the C-ordered array `arr` with
/// extents `shape`: every line along d (length m) becomes a line of B-spline
/// coefficients (length m+2).  `slope`, when given, holds the low-end slope of
/// each line, indexed like the line itself with axis d collapsed, and `lu` must
/// then be the clamped system; its right-hand side is 2 h slope.
void pass(std::vector<double>& arr, std::vector<int>& shape, std::size_t d,
          const Eigen::PartialPivLU<Eigen::MatrixXd>& lu,
          const std::vector<double>* slope, double h) {
    const std::size_t nd = shape.size();
    const int md = shape[d];
    std::size_t outer = 1, inner = 1;
    for (std::size_t e = 0; e < d; ++e) outer *= static_cast<std::size_t>(shape[e]);
    for (std::size_t e = d + 1; e < nd; ++e) inner *= static_cast<std::size_t>(shape[e]);

    std::vector<double> out(outer * static_cast<std::size_t>(md + 2) * inner);
    Eigen::VectorXd rhs(md + 2);
    for (std::size_t o = 0; o < outer; ++o)
        for (std::size_t in = 0; in < inner; ++in) {
            rhs.setZero();
            if (slope) rhs(0) = 2.0 * h * (*slope)[o * inner + in];
            for (int t = 0; t < md; ++t)
                rhs(t + 1) = arr[(o * static_cast<std::size_t>(md)
                                  + static_cast<std::size_t>(t)) * inner + in];
            const Eigen::VectorXd c = lu.solve(rhs);
            for (int j = 0; j < md + 2; ++j)
                out[(o * static_cast<std::size_t>(md + 2)
                     + static_cast<std::size_t>(j)) * inner + in] = c(j);
        }
    arr.swap(out);
    shape[d] = md + 2;
}

/// The four uniform cubic B-spline basis functions on one cell, and their
/// first two derivatives with respect to the LOCAL parameter t.  Each set sums
/// to 6/6, 0 and 0 respectively -- the partition of unity and its derivatives,
/// which is what makes a constant field reproduce exactly.
void basis(double t, double* b, double* db, double* d2b) {
    const double u = 1.0 - t, t2 = t * t;
    b[0] = u * u * u / 6.0;
    b[1] = (3.0 * t2 * t - 6.0 * t2 + 4.0) / 6.0;
    b[2] = (-3.0 * t2 * t + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    b[3] = t2 * t / 6.0;

    db[0] = -0.5 * u * u;
    db[1] = 0.5 * (3.0 * t2 - 4.0 * t);
    db[2] = 0.5 * (-3.0 * t2 + 2.0 * t + 1.0);
    db[3] = 0.5 * t2;

    d2b[0] = u;
    d2b[1] = 3.0 * t - 2.0;
    d2b[2] = -3.0 * t + 1.0;
    d2b[3] = t;
}

}  // namespace

void TensorCubicSpline::build(const std::vector<int>& m, const std::vector<double>& lo,
                              const std::vector<double>& hi,
                              const std::vector<double>& values) {
    build(m, lo, hi, values, {});
}

void TensorCubicSpline::build(const std::vector<int>& m, const std::vector<double>& lo,
                              const std::vector<double>& hi,
                              const std::vector<double>& values,
                              const std::vector<std::vector<double>>& low_slope) {
    TensorCubicSpline next;
    next.build_in_place(m, lo, hi, values, low_slope);
    static_assert(std::is_nothrow_move_assignable<TensorCubicSpline>::value,
                  "publishing a completed spline must not throw");
    *this = std::move(next);
}

std::size_t TensorCubicSpline::validate_grid(const std::vector<int>& m,
                                             const std::vector<double>& lo,
                                             const std::vector<double>& hi) {
    const std::size_t nd = m.size();
    if (nd == 0 || nd > 8)
        throw std::invalid_argument("TensorCubicSpline: dimension must be 1..8");
    if (lo.size() != nd || hi.size() != nd)
        throw std::invalid_argument("TensorCubicSpline: lo/hi must match the dimension");
    const std::size_t max_count = std::vector<double>().max_size();
    const std::size_t size_max = std::numeric_limits<std::size_t>::max();
    std::size_t want = 1, padded = 1;
    for (std::size_t d = 0; d < nd; ++d) {
        if (m[d] < 4)
            throw std::invalid_argument(
                "TensorCubicSpline: each axis needs at least 4 nodes for not-a-knot");
        if (!std::isfinite(lo[d]) || !std::isfinite(hi[d]))
            throw std::invalid_argument("TensorCubicSpline: box endpoints must be finite");
        if (!(hi[d] > lo[d]))
            throw std::invalid_argument("TensorCubicSpline: hi must exceed lo");
        if (m[d] > std::numeric_limits<int>::max() - 2)
            throw std::invalid_argument("TensorCubicSpline: axis size exceeds padded integer range");
        const double step = (hi[d] - lo[d]) / (m[d] - 1);
        if (!(step > 0.0) || !std::isfinite(step))
            throw std::invalid_argument("TensorCubicSpline: grid spacing must be finite and positive");
        const std::size_t nodes = static_cast<std::size_t>(m[d]), width = nodes + 2;
        if (width > max_count / width)
            throw std::invalid_argument("TensorCubicSpline: collocation storage overflow");
        if (want > size_max / nodes)
            throw std::invalid_argument("TensorCubicSpline: node count overflow");
        if (padded > size_max / width)
            throw std::invalid_argument("TensorCubicSpline: coefficient count overflow");
        want *= nodes;
        padded *= width;
    }
    if (want > max_count)
        throw std::invalid_argument("TensorCubicSpline: node storage overflow");
    if (padded > max_count)
        throw std::invalid_argument("TensorCubicSpline: coefficient storage overflow");
    return want;
}

void TensorCubicSpline::build_in_place(const std::vector<int>& m,
                                      const std::vector<double>& lo,
                                      const std::vector<double>& hi,
                                      const std::vector<double>& values,
                                      const std::vector<std::vector<double>>& low_slope) {
    const std::size_t nd = m.size();
    if (nd == 0 || nd > 8)
        throw std::invalid_argument("TensorCubicSpline: dimension must be 1..8");
    if (lo.size() != nd || hi.size() != nd)
        throw std::invalid_argument("TensorCubicSpline: lo/hi must match the dimension");
    if (!low_slope.empty() && low_slope.size() != nd)
        throw std::invalid_argument("TensorCubicSpline: low_slope must be empty or one entry per axis");

    const std::size_t want = validate_grid(m, lo, hi);
    if (values.size() != want)
        throw std::invalid_argument("TensorCubicSpline: values has the wrong length");
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::all_of(values.begin(), values.end(), finite))
        throw std::invalid_argument("TensorCubicSpline: values must be finite");
    for (std::size_t d = 0; d < nd && !low_slope.empty(); ++d) {
        if (low_slope[d].empty()) continue;
        if (low_slope[d].size() != want / static_cast<std::size_t>(m[d]))
            throw std::invalid_argument(
                "TensorCubicSpline: low_slope[d] must hold one slope per node of the face x_d = lo[d]");
        if (!std::all_of(low_slope[d].begin(), low_slope[d].end(), finite))
            throw std::invalid_argument("TensorCubicSpline: low_slope[d] must be finite");
    }

    // The slope arrays, one per clamped axis, as nd-arrays with that axis
    // collapsed to length 1 -- so they can be run through the same passes as
    // the values along every OTHER axis, and indexed like a line's (o, in).
    std::vector<std::vector<double>> slope(nd);
    std::vector<std::vector<int>> sshape(nd, std::vector<int>(m));
    clamped_.assign(nd, false);
    for (std::size_t d = 0; d < nd && !low_slope.empty(); ++d) {
        if (low_slope[d].empty()) continue;
        slope[d] = low_slope[d];
        sshape[d][d] = 1;
        clamped_[d] = true;
    }

    m_ = m;
    lo_ = lo;
    hi_ = hi;
    h_.resize(nd);
    for (std::size_t d = 0; d < nd; ++d)
        h_[d] = (hi[d] - lo[d]) / (m[d] - 1);

    // Solve axis by axis.  Each pass turns one axis of length m into one of
    // length m+2; the axes are independent because the interpolation operator
    // is a tensor product, and doing them in sequence is the standard way to
    // avoid ever forming the (prod m) x (prod m) matrix.  A clamped axis reads
    // its slope array in the pass along itself; the slope arrays of the axes
    // still to come are carried along axis d here with not-a-knot, which is
    // what makes the face slope an interpolant of its data along the face.
    coef_ = values;
    std::vector<int> shape(m);
    for (std::size_t d = 0; d < nd; ++d) {
        const int md = shape[d];
        const Eigen::PartialPivLU<Eigen::MatrixXd> nak(collocation(md, false));
        if (clamped_[d]) {
            const Eigen::PartialPivLU<Eigen::MatrixXd> cl(collocation(md, true));
            pass(coef_, shape, d, cl, &slope[d], h_[d]);
        } else {
            pass(coef_, shape, d, nak, nullptr, h_[d]);
        }
        for (std::size_t c = d + 1; c < nd; ++c)
            if (clamped_[c]) pass(slope[c], sshape[c], d, nak, nullptr, h_[d]);
    }

    if (!std::all_of(coef_.begin(), coef_.end(), finite))
        throw std::runtime_error("TensorCubicSpline: non-finite coefficients");
    stride_.assign(nd, 1);
    for (std::size_t d = nd - 1; d-- > 0;)
        stride_[d] = stride_[d + 1] * static_cast<std::size_t>(shape[d + 1]);

    excursion_ = 0.0;
}

void TensorCubicSpline::validate_query(const double* x, int skip_axis) const {
    if (!x && !(dim() == 1 && skip_axis == 0))
        throw std::invalid_argument("TensorCubicSpline: query pointer is null");
    for (int d = 0; d < dim(); ++d)
        if (d != skip_axis && !std::isfinite(x[d]))
            throw std::invalid_argument("TensorCubicSpline: query coordinates must be finite");
}

double TensorCubicSpline::query_coordinates(const double* x, double* u, int* base,
                                            int skip_axis) const {
    validate_query(x, skip_axis);
    double peak = excursion_;
    for (int d = 0; d < dim(); ++d) {
        if (d == skip_axis) {u[d] = 0.0; base[d] = 0; continue;}
        const auto ds = static_cast<std::size_t>(d);
        u[d] = (x[d] - lo_[ds]) / h_[ds];
        if (!std::isfinite(u[d]))
            throw std::runtime_error("TensorCubicSpline: non-finite normalized query");
        const int last = m_[ds] - 2;
        // Conversion occurs only for coordinates already inside the small
        // integer cell range; finite extrapolation never passes through int.
        base[d] = u[d] < 0.0 ? 0 : u[d] >= last ? last
                      : static_cast<int>(std::floor(u[d]));
        if (u[d] < 0.0) peak = std::max(peak, -u[d] / (m_[ds] - 1));
        else if (u[d] >= m_[ds] - 1.0)
            peak = std::max(peak, (u[d] - (m_[ds] - 1.0)) / (m_[ds] - 1));
    }
    return peak;
}

double TensorCubicSpline::eval(const double* x, double* grad_out, double* hess_out,
                              double* third_out) const {
    if (!ready()) throw std::logic_error("TensorCubicSpline: not built");
    const int nd = dim();

    double b[8][4], db[8][4], d2b[8][4], u[8];
    int base[8];
    const double next_peak = query_coordinates(x, u, base);
    for (int d = 0; d < nd; ++d) basis(u[d] - base[d], b[d], db[d], d2b[d]);
    double gradient[8], hessian[64], thirds[512];
    double* grad = grad_out ? gradient : nullptr;
    double* hess = hess_out ? hessian : nullptr;
    double* third = third_out ? thirds : nullptr;

    double v = 0.0;
    if (grad) std::fill(grad, grad + nd, 0.0);
    if (hess) std::fill(hess, hess + static_cast<std::size_t>(nd) * nd, 0.0);

    if (third) std::fill(third, third + static_cast<std::size_t>(nd) * nd * nd, 0.0);
    int a[8];
    const long ncombo = 1L << (2 * nd);
    for (long q = 0; q < ncombo; ++q) {
        long r = q;
        std::size_t off = 0;
        for (int d = 0; d < nd; ++d) {
            a[d] = static_cast<int>(r & 3);
            r >>= 2;
            off += static_cast<std::size_t>(base[d] + a[d]) * stride_[static_cast<std::size_t>(d)];
        }
        const double c = coef_[off];
        if (c == 0.0) continue;

        // pick(d, order): the order-th t-derivative of this combo's basis
        // factor on axis d.  Value, gradient and Hessian are the same product
        // with the order raised on one axis (or two).
        auto pick = [&](int d, int order) {
            constexpr double d3[4] = {-1.0, 3.0, -3.0, 1.0};
            return order == 0 ? b[d][a[d]] : order == 1 ? db[d][a[d]]
                 : order == 2 ? d2b[d][a[d]] : d3[a[d]];
        };

        double p = c;
        for (int d = 0; d < nd; ++d) p *= b[d][a[d]];
        v += p;

        if (grad)
            for (int k = 0; k < nd; ++k) {
                double g = c;
                for (int d = 0; d < nd; ++d) g *= pick(d, d == k ? 1 : 0);
                grad[k] += g;
            }
        if (hess)
            for (int k = 0; k < nd; ++k)
                for (int l = k; l < nd; ++l) {
                    double u2 = c;
                    for (int d = 0; d < nd; ++d) u2 *= pick(d, (d == k) + (d == l));
                    hess[static_cast<std::size_t>(k) * nd + l] += u2;
                }
        if (third)
            for (int i = 0; i < nd; ++i)
                for (int j = 0; j < nd; ++j)
                    for (int k = 0; k < nd; ++k) {
                        double term = c;
                        for (int d = 0; d < nd; ++d) term *= pick(d, (d == i) + (d == j) + (d == k));
                        third[(static_cast<std::size_t>(i) * nd + j) * nd + k] += term;
                    }
    }

    // d/dt -> d/dx.  Done once at the end rather than inside the sweep, so the
    // Hessian's two halves are filled from the SAME accumulator and symmetry is
    // exact rather than approximate.
    if (grad)
        for (int k = 0; k < nd; ++k) grad[k] /= h_[static_cast<std::size_t>(k)];
    if (hess)
        for (int k = 0; k < nd; ++k)
            for (int l = k; l < nd; ++l) {
                const double w = hess[static_cast<std::size_t>(k) * nd + l]
                               / (h_[static_cast<std::size_t>(k)] * h_[static_cast<std::size_t>(l)]);
                hess[static_cast<std::size_t>(k) * nd + l] = w;
                hess[static_cast<std::size_t>(l) * nd + k] = w;
            }
    if (third)
        for (int i = 0; i < nd; ++i)
            for (int j = 0; j < nd; ++j)
                for (int k = 0; k < nd; ++k)
                    third[(static_cast<std::size_t>(i) * nd + j) * nd + k] /=
                        h_[static_cast<std::size_t>(i)] * h_[static_cast<std::size_t>(j)] * h_[static_cast<std::size_t>(k)];
    const auto finite = [](double z) {return std::isfinite(z);};
    if (!finite(v) || (grad && !std::all_of(grad, grad + nd, finite))
        || (hess && !std::all_of(hess, hess + nd * nd, finite))
        || (third && !std::all_of(third, third + nd * nd * nd, finite)))
        throw std::runtime_error("TensorCubicSpline: non-finite evaluation");
    if (grad) std::copy(grad, grad + nd, grad_out);
    if (hess) std::copy(hess, hess + nd * nd, hess_out);
    if (third) std::copy(third, third + nd * nd * nd, third_out);
    excursion_ = next_peak;
    return v;
}

bool TensorCubicSpline::has_third_join(const double* x) const {
    if (!ready()) throw std::logic_error("TensorCubicSpline: not built");
    validate_query(x);
    const int nd = dim();
    for (int axis = 0; axis < nd; ++axis) {
        const auto aa = static_cast<std::size_t>(axis);
        for (int k = 1; k + 1 < m_[aa]; ++k) {
            const double knot = lo_[aa] + k * h_[aa];
            if (std::fabs(x[axis] - knot) > 2048.0 * std::numeric_limits<double>::epsilon()
                    * std::max(std::fabs(x[axis]), std::fabs(knot))) continue;
            double magnitude;
            const double jump = third_jump_at_node(x, axis, k, &magnitude);
            if (std::fabs(jump) > 2048.0 * std::numeric_limits<double>::epsilon() * magnitude) return true;
        }
    }
    return false;
}

double TensorCubicSpline::third_jump_at_node(const double* x, int axis, int node,
                                             double* magnitude) const {
    if (!ready()) throw std::logic_error("TensorCubicSpline: not built");
    if (axis < 0 || axis >= dim() || node < 1 || node >= nodes(axis) - 1)
        throw std::invalid_argument("TensorCubicSpline: third jump needs an internal node");
    const int nd = dim();
    double b[8][4], db[4], d2b[4], u[8];int base[8];
    query_coordinates(x, u, base, axis);
    for (int d = 0; d < nd; ++d)
        if (d != axis) basis(u[d] - base[d], b[d], db, d2b);
    constexpr double weights[5] = {-1.0, 4.0, -6.0, 4.0, -1.0};
    double jump = 0.0, scale = 0.0;
    const auto aa = static_cast<std::size_t>(axis);
    const long combinations = 1L << (2 * (nd - 1));
    for (long q = 0; q < combinations; ++q) {
        long r = q;std::size_t off = 0;double factor = 1.0;
        for (int d = 0; d < nd; ++d) {
            if (d == axis) continue;
            const int a = static_cast<int>(r & 3);r >>= 2;
            off += static_cast<std::size_t>(base[d] + a) * stride_[static_cast<std::size_t>(d)];
            factor *= b[d][a];
        }
        for (int j = 0; j < 5; ++j) {
            const double term = factor * weights[j]
                * coef_[off + static_cast<std::size_t>(node - 1 + j) * stride_[aa]];
            jump += term;scale += std::fabs(term);
        }
    }
    if (!std::isfinite(jump) || !std::isfinite(scale))
        throw std::runtime_error("TensorCubicSpline: non-finite third jump");
    if (magnitude) *magnitude = scale;
    return jump;
}

}  // namespace cdft

namespace cdft {

void TensorCubicSpline::stencil(const double* x, Stencil& out) const {
    if (!ready()) throw std::logic_error("TensorCubicSpline: not built");
    const int nd = dim();
    double b[8][4], db[8][4], d2b[8][4], u[8];
    int base[8];
    const double next_peak = query_coordinates(x, u, base);
    for (int d = 0; d < nd; ++d) basis(u[d] - base[d], b[d], db[d], d2b[d]);
    Stencil next;
    const int ncombo = 1 << (2 * nd);
    next.nd = nd;
    next.ncombo = ncombo;
    next.off.assign(static_cast<std::size_t>(ncombo), 0);
    next.w.assign(static_cast<std::size_t>(ncombo), 0.0);
    next.wg.assign(static_cast<std::size_t>(ncombo) * nd, 0.0);
    next.wh.assign(static_cast<std::size_t>(ncombo) * nd * nd, 0.0);
    int a[8];
    for (int q = 0; q < ncombo; ++q) {
        int r = q;
        std::size_t off = 0;
        for (int d = 0; d < nd; ++d) {
            a[d] = r & 3;
            r >>= 2;
            off += static_cast<std::size_t>(base[d] + a[d]) * stride_[static_cast<std::size_t>(d)];
        }
        next.off[static_cast<std::size_t>(q)] = off;
        const auto pick = [&](int d, int order) {
            return order == 0 ? b[d][a[d]] : (order == 1 ? db[d][a[d]] : d2b[d][a[d]]);
        };
        double v = 1.0;
        for (int d = 0; d < nd; ++d) v *= pick(d, 0);
        next.w[static_cast<std::size_t>(q)] = v;
        for (int g = 0; g < nd; ++g) {
            double p = 1.0;
            for (int d = 0; d < nd; ++d) p *= pick(d, d == g ? 1 : 0);
            next.wg[static_cast<std::size_t>(q) * nd + g] = p / h_[static_cast<std::size_t>(g)];
        }
        for (int g = 0; g < nd; ++g)
            for (int hh = 0; hh < nd; ++hh) {
                double p = 1.0;
                for (int d = 0; d < nd; ++d) {
                    int order = 0;
                    if (d == g) ++order;
                    if (d == hh) ++order;
                    p *= pick(d, order);
                }
                next.wh[(static_cast<std::size_t>(q) * nd + g) * nd + hh] =
                    p / (h_[static_cast<std::size_t>(g)] * h_[static_cast<std::size_t>(hh)]);
            }
    }
    const auto finite = [](double z) {return std::isfinite(z);};
    if (!std::all_of(next.w.begin(), next.w.end(), finite)
        || !std::all_of(next.wg.begin(), next.wg.end(), finite)
        || !std::all_of(next.wh.begin(), next.wh.end(), finite))
        throw std::runtime_error("TensorCubicSpline: non-finite stencil");
    static_assert(std::is_nothrow_move_assignable<Stencil>::value,
                  "publishing a completed stencil must not throw");
    out = std::move(next);
    excursion_ = next_peak;
}

double TensorCubicSpline::apply(const Stencil& s, const double* coef,
                                double* grad, double* hess) {
    const int nd = s.nd;
    double v = 0.0;
    if (grad) std::fill(grad, grad + nd, 0.0);
    if (hess) std::fill(hess, hess + static_cast<std::size_t>(nd) * nd, 0.0);
    for (int q = 0; q < s.ncombo; ++q) {
        const double c = coef[s.off[static_cast<std::size_t>(q)]];
        if (c == 0.0) continue;
        v += c * s.w[static_cast<std::size_t>(q)];
        if (grad)
            for (int g = 0; g < nd; ++g)
                grad[g] += c * s.wg[static_cast<std::size_t>(q) * nd + g];
        if (hess)
            for (int g = 0; g < nd * nd; ++g)
                hess[g] += c * s.wh[static_cast<std::size_t>(q) * nd * nd + g];
    }
    return v;
}

}  // namespace cdft
