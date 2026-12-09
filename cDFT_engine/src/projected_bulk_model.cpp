#include "cdft/projected_bulk_model.hpp"

#include <stdexcept>
#include <vector>

namespace cdft {

ProjectedBulkModel::ProjectedBulkModel(const BulkModel& inner, std::unique_ptr<HessianProjection> proj)
    : in_(inner), proj_(std::move(proj)) {
    if (!proj_) throw std::invalid_argument("ProjectedBulkModel: no projection");
    if (proj_->n_species() != in_.n_species())
        throw std::invalid_argument("ProjectedBulkModel: the projection and the model disagree in species count");
}

std::optional<double> ProjectedBulkModel::beta_f_tail(const double* rho) const {
    double f = 0.0;
    proj_->eval(rho, &f, nullptr, nullptr);
    return f;
}

bool ProjectedBulkModel::beta_f_tail_grad(const double* rho, double* grad) const {
    proj_->eval(rho, nullptr, grad, nullptr);
    return true;
}

bool ProjectedBulkModel::beta_f_tail_hess(const double* rho, double* hess) const {
    proj_->eval(rho, nullptr, nullptr, hess);
    return true;
}

bool ProjectedBulkModel::beta_f_tail_third_piece(const double* rho, double* third) const {
    const int ns = n_species();
    std::vector<double> H(static_cast<std::size_t>(ns * ns));
    proj_->eval(rho, nullptr, nullptr, H.data(), third);
    return true;
}

bool ProjectedBulkModel::beta_f_tail_fourth_piece(const double* rho, double* fourth) const {
    // fourth_along(rho, d) = Sum_e f_abce d_e, linear in d: the unit directions give the slices f_abc l
    const std::size_t ns = static_cast<std::size_t>(n_species()), n3 = ns * ns * ns;
    std::vector<double> d(ns, 0.0), Q(n3);
    for (std::size_t l = 0; l < ns; ++l) {
        d[l] = 1.0;
        proj_->fourth_along(rho, d.data(), Q.data());
        d[l] = 0.0;
        for (std::size_t q = 0; q < n3; ++q) fourth[q * ns + l] = Q[q];
    }
    return true;
}

}  // namespace cdft
