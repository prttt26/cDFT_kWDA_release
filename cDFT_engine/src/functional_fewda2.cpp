// The kModelWtd2_Pot_dRho_ResMf (feWDA2) set-up, kept out of functional.cpp: functional.cpp only dispatches to
// cdft::FeWda2 (residual_correction, the Hessian's residual block) and calls init_fewda2 from init().
#include "cdft/functional.hpp"

#include <stdexcept>
#include <string>

namespace cdft {

void Functional::init_fewda2(const BulkModel& model) {
    const int ns = model.n_species();
    const std::string who = "cdft::Functional: kModelWtd2_Pot_dRho_ResMf (feWDA2) ";
    if (!fewda2_setup_ || !fewda2_setup_->k0)
        throw std::invalid_argument(who + "needs Backends::fewda2 with the model's K0 target (cdft/fewda2.hpp)");
    // The tail weight IS the m channel's sphere of radius d_i, so every report that reads f_E at rhobar
    // (tail_table_report, tail_gap_report, spinodal_report, the rhobar peaks) reads it where this rung does.
    if (tail_weight_ != TailWeight::kSphereDiameter)
        throw std::invalid_argument(who + "needs the tail weight TailWeight::kSphereDiameter (the m channel's sphere "
                                          "of radius d_i); with any other the rhobar reports would read f_E elsewhere");
    std::vector<double> diam(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model.hs_diameter(i);
    // The m channel and the kappa channel's Hessian need f_E's analytic gradient and Hessian (cdft::FeWda2 does not
    // difference them); refused here rather than thrown from the middle of a solve.
    {
        std::vector<double> rb(static_cast<std::size_t>(ns)), g(static_cast<std::size_t>(ns)),
                            h(static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
        if (!model.beta_f_tail(rb.data()) || !model.beta_f_tail_grad(rb.data(), g.data())
            || !model.beta_f_tail_hess(rb.data(), h.data()))
            throw std::invalid_argument(who + "needs the model's beta_f_tail with its analytic gradient and Hessian");
    }
    FeWda2Options opt = fewda2_setup_->options;
    if (!opt.m_radius.empty() && opt.m_radius != diam)
        throw std::invalid_argument(who + "an m radius other than d_i would leave the tail weight (W(d_i)) and the m "
                                          "channel on different spheres");
    // M is the mean-field moment this Functional's own non-local term and residual baseline use (scaled with it)
    std::vector<double> M(static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            M[static_cast<std::size_t>(i) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)] =
                tail_->moment(i, j);
    const WeightBackend* w = weights_.get();
    FeWda2::SphereApply apply = [w](const std::vector<double>& radii, int deriv, bool cell, const Field& x,
                                    const Boundary& b, Field& out) {
        w->sphere_average_radii(radii, deriv, cell, x, b, out);
    };
    fewda2_ = std::make_unique<FeWda2>(model, diam, M, fewda2_setup_->k0, opt, std::move(apply));
    if (opt.s_channel) {
        if (!fewda2_setup_->core_shape)
            throw std::invalid_argument(who + "the S channel needs FeWda2Setup::core_shape (the model's core shape)");
        std::vector<double> hat = w->pair_spectrum(fewda2_setup_->core_shape);
        const std::size_t nk = hat.size() / (static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns));
        FeWda2::SpectrumApply sapply = [w](const double* h, const double* x, double* out) {
            w->spectrum_apply(h, x, out);
        };
        fewda2_->enable_s_channel(std::move(hat), nk, std::move(sapply));
    }
}

}  // namespace cdft
