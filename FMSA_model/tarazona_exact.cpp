#include "tarazona_exact.hpp"

#include <cmath>
#include <stdexcept>

namespace fmsa_taraz {
namespace {

constexpr double kPi = 3.14159265358979323846;

// 2 pi t * (u0 + u1 x + u3 x^3), x = t/d, on (0, d), times `scale`
px::Pieces hs_piece(double d, double u0, double u1, double u3, double scale) {
    px::Piece p;
    p.a = 0.0;
    p.b = d;
    const double tp = 2.0 * kPi * scale;
    p.terms.push_back(px::Term{0.0, {0.0, tp * u0, tp * u1 / d, 0.0, tp * u3 / (d * d * d)}});
    return px::Pieces{p};
}

}  // namespace

ExactTarazona::ExactTarazona(const FMSA_YK_dp& pure, bool include_c1) : with_c1_(include_c1) {
    if (pure.n_species != 1) throw std::invalid_argument("fmsa_taraz::ExactTarazona: a pure fluid is needed");
    d_ = pure.radii(0, 0);
    const double v = kPi * d_ * d_ * d_ / 6.0;   // eta = v rho

    // PY hard spheres, c(x; eta) = -l1 - 6 eta l2 x - (eta/2) l1 x^3 on x = r/d < 1, with
    // l1 = (1 + 2 eta)^2/(1 - eta)^4 = 1 + 8 eta + 30 eta^2 + ...
    // l2 = -(1 + eta/2)^2/(1 - eta)^4 = -(1 + 5 eta + 14.25 eta^2 + ...)
    //   eta^0:  -1        eta^1: -8 + 6x - x^3/2        eta^2: -30 + 30x - 4x^3
    hs_[0] = hs_piece(d_, -1.0, 0.0, 0.0, 1.0);
    hs_[1] = hs_piece(d_, -8.0, 6.0, -0.5, v);
    hs_[2] = hs_piece(d_, -30.0, 30.0, -4.0, v * v);

    if (with_c1_) {
        frk_ = std::make_unique<fmsa_frk::FiniteRankC1>(pure);
        const std::size_t P = frk_->size();
        std::vector<double> g(P), dg(P), d2g(P);
        const double zero = 0.0;
        frk_->g_jet(&zero, g.data(), dg.data(), d2g.data());
        gcoef_[0] = g;
        gcoef_[1] = dg;
        gcoef_[2].resize(P);
        for (std::size_t p = 0; p < P; ++p) gcoef_[2][p] = 0.5 * d2g[p];
    }

    for (int n = 0; n < 3; ++n) {
        double c0 = fmsa_frk::pieces_moment(hs_[static_cast<std::size_t>(n)]);
        if (with_c1_)
            for (std::size_t p = 0; p < frk_->size(); ++p)
                c0 += gcoef_[static_cast<std::size_t>(n)][p] * frk_->core_moment(p, 0, 0);
        a_[static_cast<std::size_t>(n)] = -c0 / (n + 2.0);
    }

    // leading parts, piecewise polynomial on (0, d)
    const auto c_pieces = [&](int n) {
        px::Pieces C = hs_[static_cast<std::size_t>(n)];
        if (with_c1_)
            for (std::size_t p = 0; p < frk_->size(); ++p)
                if (gcoef_[static_cast<std::size_t>(n)][p] != 0.0)
                    C = px::scale_add(C, frk_->key(p).core[0], gcoef_[static_cast<std::size_t>(n)][p]);
        return C;
    };
    const double inv2a0 = 1.0 / (2.0 * a_[0]);
    lead_[0] = px::scale_add(px::Pieces{}, c_pieces(0), -inv2a0);
    lead_[1] = px::scale_add(px::scale_add(px::Pieces{}, c_pieces(1), -inv2a0), lead_[0], -2.0 * a_[1] * inv2a0);
    lead_[2] = px::scale_add(px::scale_add(px::scale_add(px::Pieces{}, c_pieces(2), -inv2a0), lead_[1],
                                           -2.0 * a_[1] * inv2a0),
                             lead_[0], -2.0 * a_[2] * inv2a0);
}

std::array<double, 3> ExactTarazona::chat_taylor(double k) const {
    std::array<double, 3> c{};
    for (int n = 0; n < 3; ++n) {
        double acc = fmsa_frk::pieces_hat(hs_[static_cast<std::size_t>(n)], k);
        if (with_c1_)
            for (std::size_t p = 0; p < frk_->size(); ++p) {
                const double gc = gcoef_[static_cast<std::size_t>(n)][p];
                if (gc != 0.0) acc += gc * frk_->core_hat(p, 0, 0, k);
            }
        c[static_cast<std::size_t>(n)] = acc;
    }
    return c;
}

std::array<double, 3> ExactTarazona::weight_hat(double k) const {
    const auto c = chat_taylor(k);
    const double a0 = a_[0], a1 = a_[1], a2 = a_[2];
    const double w0 = -c[0] / (2.0 * a0);
    const double w1 = -(c[1] + a1 * (2.0 * w0 + w0 * w0)) / (2.0 * a0 * (1.0 + w0));
    const double w2 = -(c[2] + 2.0 * a1 * w1 + 2.0 * a2 * w0 + 2.0 * a0 * w1 * w1 + 4.0 * a1 * w0 * w1
                        + 2.0 * a2 * w0 * w0)
                    / (2.0 * a0 * (1.0 + 2.0 * w0));
    return {w0, w1, w2};
}

double ExactTarazona::rest_hat(int n, double k) const {
    if (n == 0) return 0.0;
    const auto w = weight_hat(k);
    return w[static_cast<std::size_t>(n)] - fmsa_frk::pieces_hat(lead_[static_cast<std::size_t>(n)], k);
}

double ExactTarazona::chat_residual(double rho, double k) const {
    const double eta = kPi * d_ * d_ * d_ / 6.0 * rho;
    const double om4 = std::pow(1.0 - eta, -4.0);
    const double l1 = (1.0 + 2.0 * eta) * (1.0 + 2.0 * eta) * om4;
    const double l2 = -(1.0 + 0.5 * eta) * (1.0 + 0.5 * eta) * om4;
    double acc = fmsa_frk::pieces_hat(hs_piece(d_, -l1, -6.0 * eta * l2, -0.5 * eta * l1, 1.0), k);
    if (with_c1_) {
        std::vector<double> g(frk_->size());
        frk_->g(&rho, g.data());
        for (std::size_t p = 0; p < frk_->size(); ++p)
            if (g[p] != 0.0) acc += g[p] * frk_->core_hat(p, 0, 0, k);
    }
    return acc;
}

FMSA_YK_dp pure_species_model(const FMSA_YK_dp& mixture, int i) {
    const std::size_t is = static_cast<std::size_t>(i);
    Vector dp;
    if (!mixture.d_pure_input.empty()) dp = Vector{mixture.d_pure_input[is]};
    const double rho = mixture.rho[is] > 0.0 ? mixture.rho[is] : mixture.rhostar;
    FMSA_YK_dp pure(Vector{mixture.sig_pure[is]}, Vector{mixture.eps_pure[is]}, Vector{1.0}, rho, mixture.tstar,
                    mixture.n_tails, mixture.z_input, mixture.k_input, mixture.input_type, dp, mixture.hs_fmt,
                    false);
    if (std::fabs(pure.radii(0, 0) - mixture.radii(i, i)) > 1e-12 * mixture.radii(i, i))
        throw std::logic_error("fmsa_taraz::pure_species_model: species " + std::to_string(i)
                               + "'s own hard core differs from the mixture's");
    return pure;
}

}  // namespace fmsa_taraz
