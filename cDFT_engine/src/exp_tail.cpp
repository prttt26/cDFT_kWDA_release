#include "cdft/exp_tail.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace cdft {

ExpTail1D::ExpTail1D(const Grid1DPlanar& grid, int n_species, double r_cut, int half,
                     std::vector<double> compact, std::vector<double> compact_moment,
                     std::vector<ExpTerm> terms)
    : grid_(&grid), ns_(n_species), half_(half), r_cut_(r_cut),
      compact_(std::move(compact)), moment_(std::move(compact_moment)), terms_(std::move(terms)) {
    const std::size_t ns2 = static_cast<std::size_t>(ns_) * static_cast<std::size_t>(ns_);
    if (compact_.size() != ns2 * static_cast<std::size_t>(2 * half_ + 1))
        throw std::invalid_argument("cdft::ExpTail1D: the compact stencil is ns*ns*(2 half + 1) long");
    if (moment_.size() != ns2)
        throw std::invalid_argument("cdft::ExpTail1D: the compact moment matrix is ns*ns");
    for (const ExpTerm& t : terms_) {
        if (t.i < 0 || t.i >= ns_ || t.j < 0 || t.j >= ns_)
            throw std::invalid_argument("cdft::ExpTail1D: an exponential term names a species out of range");
        if (!(t.rate > 0.0))
            throw std::invalid_argument("cdft::ExpTail1D: an exponential term needs a positive rate -- a "
                                        "non-decaying term has no moment and no adjoint here");
        // the projection's own moment: Int Re[c e^{-zeta |s|}] ds = 2 Re[c / zeta]
        const std::complex<double> c(t.c, t.c_im), zeta(t.rate, t.omega);
        moment_[static_cast<std::size_t>(t.i) * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(t.j)]
            += 2.0 * (c / zeta).real();
    }
}

ExpTail1D ExpTail1D::transposed() const {
    const int n = grid_->n();
    (void)n;
    const std::size_t w = static_cast<std::size_t>(2 * half_ + 1);
    const std::size_t nsz = static_cast<std::size_t>(ns_);
    std::vector<double> ct(compact_.size(), 0.0), mt(nsz * nsz, 0.0);
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            for (std::size_t d = 0; d < w; ++d)
                ct[(static_cast<std::size_t>(j) * nsz + static_cast<std::size_t>(i)) * w + d] =
                    compact_[(static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)) * w + d];
            // the exponentials' contribution is added back by the constructor, so the compact moment
            // handed on must be the compact one alone
            double m = moment_[static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)];
            for (const ExpTerm& t : terms_)
                if (t.i == i && t.j == j)
                    m -= 2.0 * (std::complex<double>(t.c, t.c_im)
                                / std::complex<double>(t.rate, t.omega)).real();
            mt[static_cast<std::size_t>(j) * nsz + static_cast<std::size_t>(i)] = m;
        }
    std::vector<ExpTerm> tt(terms_);
    for (ExpTerm& t : tt) std::swap(t.i, t.j);
    return ExpTail1D(*grid_, ns_, r_cut_, half_, std::move(ct), std::move(mt), std::move(tt));
}

void ExpTail1D::convolve(const Field& x, const Boundary& outside, Field& psi) const {
    const int n = grid_->n(), ns = ns_;
    const std::size_t nsz = static_cast<std::size_t>(ns), w = static_cast<std::size_t>(2 * half_ + 1);
    psi.assign(x.size(), 0.0);
    const bool periodic = outside.kind == Boundary::Kind::kPeriodic;

    // ── the compact part: the same loop TailConvolution runs ─────────────
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            const double* K = compact_.data() + (static_cast<std::size_t>(i) * nsz + static_cast<std::size_t>(j)) * w;
            for (int k = 0; k < n; ++k) {
                double acc = 0.0;
                for (int d = -half_; d <= half_; ++d) {
                    const double kv = K[static_cast<std::size_t>(d + half_)];
                    if (kv == 0.0) continue;
                    int m = k - d;
                    double xv;
                    if (periodic) {
                        xv = x[grid_->index(wrap_index(m, n), j)];
                    } else if (m < 0) {
                        xv = outside.lo.empty() ? 0.0 : outside.lo[static_cast<std::size_t>(j)];
                    } else if (m >= n) {
                        xv = outside.hi.empty() ? 0.0 : outside.hi[static_cast<std::size_t>(j)];
                    } else {
                        xv = x[grid_->index(m, j)];
                    }
                    acc += kv * xv;
                }
                psi[grid_->index(k, i)] += acc;
            }
        }

    // ── the exponentials: two recursions, the tail in closed form ────────
    //
    // K(0) = (2c/z)(1 - e^{-z dz/2}),  K(d) = G r^{|d|} (|d| >= 1),  r = e^{-z dz},
    // G = (2c/z) sinh(z dz / 2), and
    //   S+_k = Sum_{d>=1} r^d x_{k-d},  S+_k = r (x_{k-1} + S+_{k-1});  S- mirrors it.
    // Outside the box the sum is geometric and exact: a fixed exterior gives x_out r/(1-r), and a
    // periodic box closes on itself, S+ picking up the factor 1/(1 - r^n) on one lap.
    if (terms_.empty()) return;
    using Z = std::complex<double>;
    const double dz = grid_->dz();
    std::vector<Z> sp(static_cast<std::size_t>(n)), sm(static_cast<std::size_t>(n));
    for (const ExpTerm& t : terms_) {
        // Re[c e^{-zeta |s|}] cell-integrated: K(0) = 2 Re[(c/zeta)(1 - e^{-zeta dz/2})],
        // K(d) = Re[G r^{|d|}] with r = e^{-zeta dz}, G = (2c/zeta) sinh(zeta dz / 2).  Complex r, one
        // recursion; the real part is taken once, at the end.
        const Z c(t.c, t.c_im), zeta(t.rate, t.omega);
        const Z r = std::exp(-zeta * dz);
        const Z k0 = 2.0 * (c / zeta) * (1.0 - std::exp(-0.5 * zeta * dz));
        const Z g = 2.0 * (c / zeta) * std::sinh(0.5 * zeta * dz);
        const int j = t.j, i = t.i;
        // |r| < 1 whenever rate > 0, so the wrap factor and the exterior's geometric tail both converge
        const Z rn = std::pow(r, n);

        Z head(0.0, 0.0);   // S+ just before cell 0 -- ONE lap only: running the recursion round twice
                            // would count the wrap again (the 1/(1 - r^n) already carries every lap)
        if (periodic) {
            Z lap(0.0, 0.0);
            for (int d = 1; d <= n; ++d) lap += std::pow(r, d) * x[grid_->index(wrap_index(-d, n), j)];
            head = lap / (1.0 - rn);
        } else {
            const double xo = outside.lo.empty() ? 0.0 : outside.lo[static_cast<std::size_t>(j)];
            head = xo * r / (1.0 - r);
        }
        for (int k = 0; k < n; ++k) {
            const double xprev = (k == 0) ? 0.0 : x[grid_->index(k - 1, j)];
            head = (k == 0) ? head : r * (xprev + head);
            sp[static_cast<std::size_t>(k)] = head;
        }
        Z tail(0.0, 0.0);
        if (periodic) {
            Z lap(0.0, 0.0);
            for (int d = 1; d <= n; ++d) lap += std::pow(r, d) * x[grid_->index(wrap_index(n - 1 + d, n), j)];
            tail = lap / (1.0 - rn);
        } else {
            const double xo = outside.hi.empty() ? 0.0 : outside.hi[static_cast<std::size_t>(j)];
            tail = xo * r / (1.0 - r);
        }
        for (int k = n - 1; k >= 0; --k) {
            const double xnext = (k == n - 1) ? 0.0 : x[grid_->index(k + 1, j)];
            tail = (k == n - 1) ? tail : r * (xnext + tail);
            sm[static_cast<std::size_t>(k)] = tail;
        }
        for (int k = 0; k < n; ++k)
            psi[grid_->index(k, i)] +=
                (k0 * x[grid_->index(k, j)]
                 + g * (sp[static_cast<std::size_t>(k)] + sm[static_cast<std::size_t>(k)])).real();
    }
}

}  // namespace cdft
