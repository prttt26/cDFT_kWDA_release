#include "fmsa_tarazona.hpp"

#include "cdft/tail_convolution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;

/// Range the 1D stencils are computed over, in hard-core diameters.  rest_n falls as e^{-kappa r} with
/// kappa ~ 3.2/d (the zeros of 1 + w0) for n = 1 and slower for n = 2; 14 d is past 1e-15 of the peak
/// for both, and the trim below removes what is not needed.
constexpr double kRangeD = 14.0;
}  // namespace

FmsaTarazonaCoefficients fmsa_tarazona_coefficients(const FMSA_YK_dp& model) {
    FmsaTarazonaCoefficients out;
    for (int i = 0; i < model.n_species; ++i) {
        if (model.n_species == 1)
            out.push_back(std::make_shared<const fmsa_taraz::ExactTarazona>(model, true));
        else
            out.push_back(std::make_shared<const fmsa_taraz::ExactTarazona>(fmsa_taraz::pure_species_model(model, i),
                                                                            true));
    }
    return out;
}

std::vector<std::unique_ptr<TailBackend>> fmsa_tarazona_weight_stencils_1d(const Grid1DPlanar& grid,
                                                                          const FmsaTarazonaCoefficients& coeffs,
                                                                          double* moment_fix) {
    const int ns = static_cast<int>(coeffs.size());
    const double dz = grid.dz();
    if (moment_fix) *moment_fix = 0.0;
    // per species, per order: stencil K[d + half] and half
    std::vector<std::vector<std::vector<double>>> Ks(3, std::vector<std::vector<double>>(static_cast<std::size_t>(ns)));
    std::vector<std::vector<int>> halves(3, std::vector<int>(static_cast<std::size_t>(ns), 0));

    for (int i = 0; i < ns; ++i) {
        const fmsa_taraz::ExactTarazona& ex = *coeffs[static_cast<std::size_t>(i)];
        const double d = ex.diameter();
        const double zmax = kRangeD * d;
        const int h0 = static_cast<int>(std::floor(zmax / dz + 0.5)) + 1;

        // k nodes for the rest: panels short enough that sin(k z) turns by <= 2 rad over one at zmax, and
        // ten times finer below k = 40/zmax, where the far cells' sin(k z)/k is a Dirichlet peak of width
        // ~1/zmax that carries the moment
        const double kmax = 400.0 / d, dk = 2.0 / zmax, ksplit = 40.0 / zmax, dks = 0.2 / zmax;
        std::vector<std::pair<double, double>> panels;
        for (double k0 = 0.0; k0 < ksplit - 1e-12; k0 += dks) panels.push_back({k0, std::min(k0 + dks, ksplit)});
        for (double k0 = ksplit; k0 < kmax - 1e-12; k0 += dk) panels.push_back({k0, std::min(k0 + dk, kmax)});
        static const double gx[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
                                     -0.1834346424956498, 0.1834346424956498,  0.5255324099163290,
                                     0.7966664774136267,  0.9602898564975363};
        static const double gw[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
                                     0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
                                     0.2223810344533745, 0.1012285362903763};
        // rest_n = w_n - lead_n for n = 0 too: lead_n's pieces carry px's 10-decimal breakpoints (d is one of
        // them), so even the sphere differs from w0 by ~1e-10 -- enough to show in its moment
        std::vector<double> kq, wq, R0, R1, R2;
        kq.reserve(panels.size() * 8);
        for (const auto& pn : panels)
            for (int g = 0; g < 8; ++g) {
                const double h = pn.second - pn.first;
                const double k = pn.first + 0.5 * h * (1.0 + gx[g]);
                kq.push_back(k);
                wq.push_back(0.5 * h * gw[g]);
                const auto w = ex.weight_hat(k);
                R0.push_back(w[0] - fmsa_frk::pieces_hat(ex.lead_pieces(0), k));
                R1.push_back(w[1] - fmsa_frk::pieces_hat(ex.lead_pieces(1), k));
                R2.push_back(w[2] - fmsa_frk::pieces_hat(ex.lead_pieces(2), k));
            }

        for (int n = 0; n < 3; ++n) {
            const px::Pieces& C = ex.lead_pieces(n);
            double rl = 0.0;
            for (const px::Piece& pc : C) rl = std::max(rl, pc.b);
            const std::vector<double>* R = (n == 0) ? &R0 : (n == 1) ? &R1 : &R2;
            std::vector<double> half_side(static_cast<std::size_t>(h0) + 1, 0.0);   // d = 0..h0
            for (int dd = 0; dd <= h0; ++dd) {
                const double lo = (dd == 0) ? 0.0 : (dd - 0.5) * dz;
                const double hi = (dd + 0.5) * dz;
                double J = 0.0;
                if (lo < rl) {   // lead: Int_lo^hi C (t - lo) dt + (hi - lo) Int_hi^rl C dt
                    const double hc = std::min(hi, rl);
                    J = fmsa_frk::pieces_tmoment(C, lo, hc, 1) - lo * fmsa_frk::pieces_tmoment(C, lo, hc, 0);
                    if (hi < rl) J += (hi - lo) * fmsa_frk::pieces_tmoment(C, hi, rl, 0);
                }
                double v = (dd == 0) ? 2.0 * J : J;
                {
                    double acc = 0.0;
                    for (std::size_t q = 0; q < kq.size(); ++q) {
                        const double k = kq[q];
                        const double s = (dd == 0) ? 2.0 * std::sin(k * 0.5 * dz) : std::sin(k * hi) - std::sin(k * lo);
                        acc += wq[q] * (*R)[q] * s / k;
                    }
                    v += acc / kPi;
                }
                half_side[static_cast<std::size_t>(dd)] = v;
            }
            // trim
            double peak = 0.0;
            for (double v : half_side) peak = std::max(peak, std::fabs(v));
            int half = 0;
            for (int dd = 0; dd <= h0; ++dd)
                if (std::fabs(half_side[static_cast<std::size_t>(dd)]) > 1e-15 * peak) half = dd;
            // exact moment on the central cell
            double sum = half_side[0];
            for (int dd = 1; dd <= half; ++dd) sum += 2.0 * half_side[static_cast<std::size_t>(dd)];
            const double fix = ((n == 0) ? 1.0 : 0.0) - sum;
            if (std::fabs(fix) > 1e-8 * peak)
                throw std::runtime_error("fmsa_tarazona_weight_stencils_1d: species " + std::to_string(i) + " w"
                                         + std::to_string(n) + " misses its moment by " + std::to_string(fix)
                                         + " -- the rest's k quadrature is not converged");
            if (moment_fix) *moment_fix = std::max(*moment_fix, std::fabs(fix) / peak);
            half_side[0] += fix;
            std::vector<double>& K = Ks[static_cast<std::size_t>(n)][static_cast<std::size_t>(i)];
            K.assign(static_cast<std::size_t>(2 * half + 1), 0.0);
            for (int dd = 0; dd <= half; ++dd) {
                K[static_cast<std::size_t>(half + dd)] = half_side[static_cast<std::size_t>(dd)];
                K[static_cast<std::size_t>(half - dd)] = half_side[static_cast<std::size_t>(dd)];
            }
            halves[static_cast<std::size_t>(n)][static_cast<std::size_t>(i)] = half;
        }
    }

    std::vector<std::unique_ptr<TailBackend>> out;
    for (int n = 0; n < 3; ++n) {
        int hmax = 0;
        for (int i = 0; i < ns; ++i) hmax = std::max(hmax, halves[static_cast<std::size_t>(n)][static_cast<std::size_t>(i)]);
        const std::size_t w = static_cast<std::size_t>(2 * hmax + 1);
        std::vector<double> K(static_cast<std::size_t>(ns * ns) * w, 0.0), mom(static_cast<std::size_t>(ns * ns), 0.0);
        double rmax = 0.0;
        for (int i = 0; i < ns; ++i) {
            const int h = halves[static_cast<std::size_t>(n)][static_cast<std::size_t>(i)];
            const auto& Ki = Ks[static_cast<std::size_t>(n)][static_cast<std::size_t>(i)];
            const std::size_t base = (static_cast<std::size_t>(i) * ns + i) * w;
            for (int dd = -h; dd <= h; ++dd)
                K[base + static_cast<std::size_t>(dd + hmax)] = Ki[static_cast<std::size_t>(dd + h)];
            mom[static_cast<std::size_t>(i) * ns + i] = (n == 0) ? 1.0 : 0.0;
            rmax = std::max(rmax, (h + 0.5) * dz);
        }
        out.push_back(std::make_unique<TailConvolution>(grid, ns, rmax, hmax, std::move(K), std::move(mom)));
    }
    return out;
}

}  // namespace cdft
