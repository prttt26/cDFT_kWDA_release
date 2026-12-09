// Shared restarted Lanczos subspace for Hessian values and density directions.
#include "cdft/functional.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cdft {

double Functional::negative_curvature_direction(const Field& rho, Field& out,
                                                int iterations) const {
    // Publish only after all validation and arithmetic succeed. In particular,
    // rho and out may alias, and a refused request preserves the old output.
    Field direction;
    const double value = hessian_ritz(rho, iterations, &direction);
    out = std::move(direction);
    return value;
}

double Functional::min_hessian_eigenvalue(const Field& rho, int iterations) const {
    return hessian_ritz(rho, iterations, nullptr);
}

double Functional::hessian_ritz(const Field& rho, int iterations, Field* direction) const {
    const int nc = grid_->n(), ns = n_species();
    if (rho.size() != static_cast<std::size_t>(nc) * ns)
        throw std::invalid_argument("cdft::Functional::hessian_ritz: wrong density field size");
    std::vector<std::size_t> free_idx;
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            if (active_[grid_->index(k, i)]) free_idx.push_back(grid_->index(k, i));
    const int m = static_cast<int>(free_idx.size());
    if (m == 0) {
        if (direction) direction->assign(rho.size(), 0.0);
        return 0.0;
    }
    if (iterations <= 0)
        throw std::invalid_argument("cdft::Functional::hessian_ritz: positive iteration budget required");
    const int steps = std::min(iterations, m);
    auto finite = [](double x) {
        if (!std::isfinite(x))
            throw std::overflow_error("cdft::Functional::hessian_ritz: unrepresentable projection");
        return x;
    };
    auto dot = [&](const Field& a, const Field& b) {
        long double sum = 0.0L;
        for (std::size_t idx : free_idx) sum += static_cast<long double>(a[idx]) * b[idx];
        return finite(static_cast<double>(sum));
    };
    auto norm = [&](const Field& a) {
        double result = 0.0;
        for (std::size_t idx : free_idx) result = std::hypot(result, a[idx]);
        return finite(result);
    };

    // Congruence D^(1/2) H D^(1/2): identical inertia, different eigenvalues.
    Field sqrt_rho(rho.size(), 0.0), tmp;
    for (std::size_t idx : free_idx) {
        if (!(rho[idx] > 0.0) || !std::isfinite(rho[idx]))
            throw std::domain_error("cdft::Functional::hessian_ritz: finite positive active density required");
        sqrt_rho[idx] = std::sqrt(rho[idx]);
    }
    auto apply = [&](const Field& in, Field& out) {
        tmp.assign(in.size(), 0.0);
        for (std::size_t idx : free_idx) tmp[idx] = finite(sqrt_rho[idx] * in[idx]);
        hessian_vector(rho, tmp, out);
        if (out.size() != rho.size())
            throw std::invalid_argument("cdft::Functional::hessian_ritz: wrong Hessian field size");
        for (std::size_t idx : free_idx) {
            out[idx] *= sqrt_rho[idx];
            if (!std::isfinite(out[idx]))
                throw std::domain_error("cdft::Functional::hessian_ritz: nonfinite Hessian action");
        }
    };

    std::vector<Field> basis;
    auto reorthogonalise = [&](Field& v) {
        for (int pass = 0; pass < 2; ++pass)
            for (const Field& b : basis) {
                const double projection = dot(v, b);
                for (std::size_t idx : free_idx) v[idx] -= projection * b[idx];
            }
    };
    Field q = grid_->make_field(ns, 0.0);
    for (int t = 0; t < m; ++t)
        q[free_idx[static_cast<std::size_t>(t)]] =
            std::sin(0.7 * t + 1.0) + 0.3 * std::cos(0.11 * t);
    const double initial_norm = norm(q);
    for (std::size_t idx : free_idx) q[idx] /= initial_norm;
    std::vector<double> alpha, beta;
    Field w, q_prev = grid_->make_field(ns, 0.0);
    double b_prev = 0.0;
    for (int j = 0; j < steps; ++j) {
        apply(q, w);
        const double action_norm = norm(w), a = dot(q, w);
        alpha.push_back(a);
        for (std::size_t idx : free_idx) w[idx] -= a * q[idx] + b_prev * q_prev[idx];
        basis.push_back(q);
        if (j + 1 == steps) break;
        reorthogonalise(w);
        const double bn = norm(w);
        const double tolerance = 32.0 * std::numeric_limits<double>::epsilon()
                               * std::max(action_norm, std::max(std::fabs(a), b_prev));
        if (bn > tolerance) {
            beta.push_back(bn);
            q_prev = q;
            for (std::size_t idx : free_idx) q[idx] = w[idx] / bn;
            b_prev = bn;
        } else {
            // An invariant Krylov block can omit an orthogonal negative mode.
            // Pick the coordinate with most remaining orthogonal projection.
            std::size_t pivot = free_idx.front();
            double largest = -1.0;
            for (std::size_t idx : free_idx) {
                double remaining = 1.0;
                for (const Field& v : basis) remaining -= v[idx] * v[idx];
                if (remaining > largest) { largest = remaining; pivot = idx; }
            }
            q.assign(rho.size(), 0.0);
            q[pivot] = 1.0;
            reorthogonalise(q);
            const double restart_norm = norm(q);
            if (!(restart_norm > 0.0))
                throw std::overflow_error("cdft::Functional::hessian_ritz: exhausted restart basis");
            for (std::size_t idx : free_idx) q[idx] /= restart_norm;
            beta.push_back(0.0); // Independent block in the projected operator.
            q_prev.assign(rho.size(), 0.0);
            b_prev = 0.0;
        }
    }

    // Normalize before Sturm bisection: beta^2 must not overflow merely
    // because a finite, well-conditioned operator has a large common scale.
    double scale = 0.0;
    for (double a : alpha) scale = std::max(scale, std::fabs(a));
    for (double b : beta) scale = std::max(scale, std::fabs(b));
    if (scale == 0.0 && !direction) return 0.0;
    if (scale > 0.0) {
        for (double& a : alpha) a /= scale;
        for (double& b : beta) b /= scale;
    }
    const int t = static_cast<int>(alpha.size());
    if (direction) {
        Eigen::VectorXd coefficients = Eigen::VectorXd::Zero(t);
        coefficients(0) = 1.0;
        if (scale > 0.0 && t > 1) {
            Eigen::VectorXd diagonal(t), off_diagonal(t - 1);
            for (int j = 0; j < t; ++j) diagonal(j) = alpha[static_cast<std::size_t>(j)];
            for (int j = 0; j + 1 < t; ++j) off_diagonal(j) = beta[static_cast<std::size_t>(j)];
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen;
            eigen.computeFromTridiagonal(diagonal, off_diagonal, Eigen::ComputeEigenvectors);
            if (eigen.info() != Eigen::Success)
                throw std::overflow_error("cdft::Functional::hessian_ritz: projected eigensolver failed");
            coefficients = eigen.eigenvectors().col(0);
        }
        Field v(rho.size(), 0.0);
        for (int j = 0; j < t; ++j)
            for (std::size_t idx : free_idx)
                v[idx] += coefficients(j) * basis[static_cast<std::size_t>(j)][idx];
        const double length = norm(v);
        if (!(length > 0.0))
            throw std::overflow_error("cdft::Functional::hessian_ritz: zero Ritz direction");
        std::size_t pivot = free_idx.front();
        for (std::size_t idx : free_idx)
            if (std::fabs(v[idx]) > std::fabs(v[pivot])) pivot = idx;
        const double signed_length = v[pivot] < 0.0 ? -length : length;
        for (std::size_t idx : free_idx) v[idx] /= signed_length;
        apply(v, w);
        const double rayleigh = dot(v, w);
        Field result(rho.size(), 0.0);
        for (std::size_t idx : free_idx) result[idx] = finite(sqrt_rho[idx] * v[idx]);
        *direction = std::move(result);
        return rayleigh;
    }
    double lo = 0.0, hi = 0.0;
    for (int j = 0; j < t; ++j) {
        const double radius = (j > 0 ? beta[static_cast<std::size_t>(j) - 1] : 0.0)
                            + (j + 1 < t ? beta[static_cast<std::size_t>(j)] : 0.0);
        lo = std::min(lo, alpha[static_cast<std::size_t>(j)] - radius);
        hi = std::max(hi, alpha[static_cast<std::size_t>(j)] + radius);
    }
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        int count = 0;
        double d = 1.0;
        for (int j = 0; j < t; ++j) {
            const double b = j > 0 ? beta[static_cast<std::size_t>(j) - 1] : 0.0;
            d = alpha[static_cast<std::size_t>(j)] - mid - b * b / d;
            if (std::fabs(d) < 1e-300) d = -1e-300;
            if (d < 0.0) ++count;
        }
        if (count >= 1) hi = mid; else lo = mid;
    }
    return finite(0.5 * (lo + hi) * scale);
}

} // namespace cdft
