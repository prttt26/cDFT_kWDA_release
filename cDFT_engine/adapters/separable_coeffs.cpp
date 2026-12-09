#include "separable_coeffs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace cdft {

SeparableCoeffTable::SeparableCoeffTable(const BulkModel& model,
                                         const std::vector<int>& m,
                                         const std::vector<double>& lo,
                                         const std::vector<double>& hi,
                                         SeparableDensityDomain domain)
    : ns_(model.n_species()), domain_(domain) {
    if (ns_ < 1 || ns_ > 8)
        throw std::invalid_argument("SeparableCoeffTable: species count must be 1..8");
    const std::size_t np = static_cast<std::size_t>(ns_) * ns_;
    if (static_cast<int>(m.size()) != ns_ || lo.size() != m.size() || hi.size() != m.size())
        throw std::invalid_argument(
            "SeparableCoeffTable: the grid, lo and hi must each have one entry per species");
    if (domain_ != SeparableDensityDomain::kPositive && domain_ != SeparableDensityDomain::kNonnegative)
        throw std::invalid_argument("SeparableCoeffTable: invalid density domain");
    if (domain_ == SeparableDensityDomain::kNonnegative && !model.separable_zero_density())
        throw std::invalid_argument("SeparableCoeffTable: model has no certified zero-density coefficients");
    for (int d = 0; d < ns_; ++d)
        if (!std::isfinite(lo[static_cast<std::size_t>(d)])
            || (domain_ == SeparableDensityDomain::kPositive ? !(lo[static_cast<std::size_t>(d)] > 0.0)
                                                           : lo[static_cast<std::size_t>(d)] < 0.0))
            throw std::invalid_argument(domain_ == SeparableDensityDomain::kNonnegative
                ? "SeparableCoeffTable: the box floor must be finite and nonnegative"
                : "SeparableCoeffTable: the positive policy requires a strictly positive box floor; "
                  "zero-density nodes require an explicit nonnegative policy and model capability");
    const std::size_t nodes = TensorCubicSpline::validate_grid(m, lo, hi);
    basis_.resize(np);
    offset_.assign(np, 0);
    std::size_t total = 0;
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const std::size_t p = static_cast<std::size_t>(i) * ns_ + j;
            if (!model.separable_basis(lo.data(), hi.data(), i, j, basis_[p]) || basis_[p].empty())
                throw std::invalid_argument(
                    "SeparableCoeffTable: this model does not offer a separable basis. "
                    "That is a legitimate answer -- the exact MSA's core has no finite "
                    "poly-exponential basis -- so the caller has to fall back to the "
                    "ladder rung rather than build a table of nothing.");
            const std::size_t capacity = std::min(spline_.max_size(),
                std::vector<std::vector<double>>().max_size());
            if (basis_[p].size() > capacity - total)
                throw std::invalid_argument("SeparableCoeffTable: family storage overflow");
            offset_[p] = total;
            total += basis_[p].size();
        }
    spline_.resize(total);

    // Node sweep.  ONE model evaluation yields every coefficient of every pair at that
    // density, so the cost is the number of NODES and not the number of coefficients --
    // which is the whole reason a fine grid is affordable here.
    std::vector<std::vector<double>> samples(total);
    for (auto& v : samples) v.resize(nodes);
    std::vector<double> rho(static_cast<std::size_t>(ns_), 0.0);
    std::vector<double> buf;
    for (std::size_t q = 0; q < nodes; ++q) {
        // LAST axis fastest.  `TensorCubicSpline` builds its strides as
        // stride[d] = stride[d+1] * shape[d+1], i.e. C order, and filling in the other
        // order interpolates the TRANSPOSED function -- which is smooth, so refinement
        // does not fix it and the error simply sits there.  Measured before this line
        // was right: 7.85e-01 at 12x12, 24x24 AND 48x48, flat to three digits.
        std::size_t r = q;
        for (int d = ns_ - 1; d >= 0; --d) {
            const int md = m[static_cast<std::size_t>(d)];
            const int idx = static_cast<int>(r % static_cast<std::size_t>(md));
            r /= static_cast<std::size_t>(md);
            const double a = lo[static_cast<std::size_t>(d)], b = hi[static_cast<std::size_t>(d)];
            rho[static_cast<std::size_t>(d)] =
                (md > 1) ? a + (b - a) * idx / (md - 1) : a;
        }
        for (int i = 0; i < ns_; ++i)
            for (int j = 0; j < ns_; ++j) {
                const std::size_t p = static_cast<std::size_t>(i) * ns_ + j;
                buf.assign(basis_[p].size(), 0.0);
                if (!model.separable_coefficients(lo.data(), hi.data(), i, j, rho.data(), buf.data()))
                    throw std::runtime_error(
                        "SeparableCoeffTable: the model offered a basis but declined "
                        "its coefficients; those two answers have to agree");
                for (std::size_t c = 0; c < buf.size(); ++c) {
                    if (!std::isfinite(buf[c]))
                        throw std::runtime_error("SeparableCoeffTable: non-finite coefficient data");
                    samples[offset_[p] + c][q] = buf[c];
                }
            }
    }
    // Exact nodal equality certifies independence of a whole axis in the
    // mathematical tensor interpolant, including constant/zero families.
    independent_axis_.assign(static_cast<std::size_t>(ns_), true);
    std::size_t stride = 1;
    for (int d = ns_ - 1; d >= 0; --d) {
        const std::size_t width = static_cast<std::size_t>(m[static_cast<std::size_t>(d)]);
        for (const auto& values : samples)
            for (std::size_t q = 0; q < nodes; ++q)
                if ((q / stride) % width != 0 && values[q] != values[q - stride])
                    independent_axis_[static_cast<std::size_t>(d)] = false;
        stride *= width;
    }
    for (std::size_t c = 0; c < total; ++c) spline_[c].build(m, lo, hi, samples[c]);
    minimum_ = lo;
    maximum_ = hi;
}

std::size_t SeparableCoeffTable::checked_pair(int i, int j) const {
    if (i < 0 || j < 0 || i >= ns_ || j >= ns_)
        throw std::invalid_argument("SeparableCoeffTable: pair index out of range");
    return static_cast<std::size_t>(i) * ns_ + j;
}

double SeparableCoeffTable::query_peak(const double* rho) const {
    if (!rho) throw std::invalid_argument("SeparableCoeffTable: density pointer is null");
    for (int d = 0; d < ns_; ++d)
        if (!std::isfinite(rho[d]))
            throw std::invalid_argument("SeparableCoeffTable: densities must be finite");
    double next = clamp_excursion_;
    for (int d = 0; d < ns_; ++d) {
        const double a = spline_.front().lo(d), b = spline_.front().hi(d);
        const double ex = rho[d] < a ? (a - rho[d]) / (b - a)
                        : rho[d] > b ? (rho[d] - b) / (b - a) : 0.0;
        if (!std::isfinite(ex))
            throw std::runtime_error("SeparableCoeffTable: non-finite query excursion");
        next = std::max(next, ex);
    }
    return next;
}

void SeparableCoeffTable::commit_query(const double* rho, double next) const {
    for (int d = 0; d < ns_; ++d) {
        const auto a = static_cast<std::size_t>(d);
        minimum_[a] = observed_ ? std::min(minimum_[a], rho[d]) : rho[d];
        maximum_[a] = observed_ ? std::max(maximum_[a], rho[d]) : rho[d];
    }
    observed_ = true;
    clamp_excursion_ = next;
}

double SeparableCoeffTable::eval(int i, int j, std::size_t m, const double* rho,
                                 double* grad, double* hess) const {
    const std::size_t p = checked_pair(i, j);
    if (m >= basis_[p].size())
        throw std::invalid_argument("SeparableCoeffTable: coefficient index out of range");
    const double next = query_peak(rho);
    const double value = spline_[offset_[p] + m].eval(rho, grad, hess);
    commit_query(rho, next);
    return value;
}

void SeparableCoeffTable::apply_family(const TensorCubicSpline::Stencil& stencil,
                                      std::size_t first, std::size_t count,
                                      double* lam, double* dlam, double* d2lam) const {
    const std::size_t ns = static_cast<std::size_t>(ns_), nsq = ns * ns;
    if (count > std::vector<double>().max_size() / nsq)
        throw std::invalid_argument("SeparableCoeffTable: query storage overflow");
    std::vector<double> values(count), gradient(dlam ? count * ns : 0),
                        hessian(d2lam ? count * nsq : 0);
    for (std::size_t c = 0; c < count; ++c)
        values[c] = TensorCubicSpline::apply(stencil, spline_[first + c].coefficients().data(),
            dlam ? gradient.data() + c * ns : nullptr,
            d2lam ? hessian.data() + c * nsq : nullptr);
    const auto finite = [](double x) {return std::isfinite(x);};
    if (!std::all_of(values.begin(), values.end(), finite)
        || !std::all_of(gradient.begin(), gradient.end(), finite)
        || !std::all_of(hessian.begin(), hessian.end(), finite))
        throw std::runtime_error("SeparableCoeffTable: non-finite family result");
    std::copy(values.begin(), values.end(), lam);
    if (dlam) std::copy(gradient.begin(), gradient.end(), dlam);
    if (d2lam) std::copy(hessian.begin(), hessian.end(), d2lam);
}

void SeparableCoeffTable::eval_all(int i, int j, const double* rho,
                                   double* lam, double* dlam, double* d2lam) const {
    const std::size_t p = checked_pair(i, j);
    if (!lam) throw std::invalid_argument("SeparableCoeffTable: coefficient output is null");
    const double next = query_peak(rho);
    TensorCubicSpline::Stencil st;
    spline_[offset_[p]].stencil(rho, st);
    apply_family(st, offset_[p], basis_[p].size(), lam, dlam, d2lam);
    commit_query(rho, next);
}

void SeparableCoeffTable::eval_flat(const double* rho, double* lam,
                                    double* dlam, double* d2lam) const {
    if (!lam) throw std::invalid_argument("SeparableCoeffTable: coefficient output is null");
    const double next = query_peak(rho);
    // Recovery policy: serve the boundary jet and let the caller grow the box.
    // Single/pair calls instead continue their end-cell polynomial.
    std::vector<double> q(static_cast<std::size_t>(ns_));
    for (int d = 0; d < ns_; ++d)
        q[static_cast<std::size_t>(d)] = std::min(std::max(rho[d], spline_.front().lo(d)), spline_.front().hi(d));
    TensorCubicSpline::Stencil st;
    spline_.front().stencil(q.data(), st);
    apply_family(st, 0, spline_.size(), lam, dlam, d2lam);
    commit_query(rho, next);
}

void SeparableCoeffTable::eval_scalar(const double* rho, double* lam,
                                     double* dlam, double* d2lam) const {
    if (!lam) throw std::invalid_argument("SeparableCoeffTable: coefficient output is null");
    const double next = query_peak(rho);
    std::vector<double> q(static_cast<std::size_t>(ns_));
    std::vector<bool> frozen(static_cast<std::size_t>(ns_));
    for (int d = 0; d < ns_; ++d) {
        const double a = spline_.front().lo(d), b = spline_.front().hi(d);
        q[static_cast<std::size_t>(d)] = std::min(std::max(rho[d], a), b);
        frozen[static_cast<std::size_t>(d)] = rho[d] < a || rho[d] > b
                                           || independent_axis_[static_cast<std::size_t>(d)];
    }
    TensorCubicSpline::Stencil st;
    spline_.front().stencil(q.data(), st);
    for (int k = 0; k < st.ncombo; ++k)
        for (int d = 0; d < ns_; ++d) {
            if (frozen[static_cast<std::size_t>(d)])
                st.wg[static_cast<std::size_t>(k * ns_ + d)] = 0.0;
            for (int e = 0; e < ns_; ++e)
                if (frozen[static_cast<std::size_t>(d)] || frozen[static_cast<std::size_t>(e)])
                    st.wh[static_cast<std::size_t>((k * ns_ + d) * ns_ + e)] = 0.0;
        }
    apply_family(st, 0, spline_.size(), lam, dlam, d2lam);
    commit_query(rho, next);
}

int SeparableCoeffTable::scalar_derivative_order(const double* rho, const bool* varying) const {
    (void)query_peak(rho);  // validation only; no history publication
    for (int d = 0; d < ns_; ++d)
        if ((!varying || varying[d]) && !independent_axis_[static_cast<std::size_t>(d)]
            && (rho[d] == spline_.front().lo(d) || rho[d] == spline_.front().hi(d)))
            return 0;
    return 2;
}

SeparableBoxCoverage SeparableCoeffTable::box_coverage() const {
    SeparableBoxCoverage c;
    c.observed = observed_;
    c.nonnegative = domain_ == SeparableDensityDomain::kNonnegative;
    c.minimum = minimum_;
    c.maximum = maximum_;
    for (int d = 0; d < ns_; ++d) {
        c.lo.push_back(spline_.front().lo(d));
        c.hi.push_back(spline_.front().hi(d));
    }
    return c;
}

double SeparableCoeffTable::excursion() const { return clamp_excursion_; }

std::size_t SeparableCoeffTable::bytes() const {
    return spline_.size() * sizeof(TensorCubicSpline);
}

}  // namespace cdft
