#pragma once
//  cdft::mayer_correction_kernel -- the second-virial-EXACT correction to the tail kernel.
//
//  ── what it is ────────────────────────────────────────────────────────────
//  At low density the pair correlation of an inhomogeneous fluid depends on the fluid-fluid interaction only through the
//  Mayer function f(r) = exp(-beta u(r)) - 1:
//
//      g(r1) = exp(-beta V(r1)) [ 1 + rho_b Int d^3r2 f(|r1 - r2|) (exp(-beta V(r2)) - 1) ] + O(rho_b^2).
//
//  The model builds its second-virial level from two pieces: the FMT hard sphere at the model's BH diameter d_ij (f_HS = -1
//  for r < d_ij, 0 outside) and the tail kernel K_ij(r) = beta u_tail,ij(r) (the first-order MSA closure, i.e. f_tail =
//  -beta u_tail).  What is missing is
//
//      Delta K_ij(r) = -f_true,ij(r) + f_HS,ij(r) - K_ij(r),           K_ij = the model's beta_u_tail,
//
//  which makes K_ij + Delta K_ij = -(f_true - f_HS): the tail kernel that reproduces the TRUE Mayer function through the
//  functional's quadratic form.  f_true is the potential the reference simulation used: Lennard-Jones, Lorentz-Berthelot
//  mixed, truncated AND SHIFTED at r_cut.  It is a function of NOTHING fitted.
//
//  ── what the correction is NOT ────────────────────────────────────────────
//  * It is a low-density statement.  The kernel it corrects is the model's u_tail, not the density-dependent DCF that the
//    x1 kernel carries at the reservoir, so at finite density it is a definition, not an identity.
//  * Its k = 0 value is 2 (B2_model - B2_true), which is small (the bulk excess mu(rho) agrees at rho* <= 0.42; see
//    research/tc_quad_kernel/T_DEPENDENCE_PREREG.md section 10).  The correction is mostly a SHAPE: the first attractive
//    shell (sigma < r < 1.5 sigma) carries the exp(-beta u) nonlinearity the first-order closure linearises away, and the
//    core between d_BH and sigma the softness of the LJ repulsion against a hard step.
//  * A pair (i, j) is corrected with its own sigma_ij, eps_ij and d_ij; the correction of a species split into two identical
//    species is therefore the same kernel on every pair (the splitting invariance the gates check).
//
//  ── the range switch ─────────────────────────────────────────────────────
//  `region` = 1 keeps only r < sigma_ij, 2 only r >= sigma_ij.  Their k = 0 moments split the correction: at T* = 2.5 / 1.326 the core
//  part is -9.3 / -7.3 A^3 (almost temperature-independent) and the shell part -26.9 / -98.3 A^3 (strongly temperature-dependent).
//
//  ── the self-test switch ──────────────────────────────────────────────────
//  `self_test` replaces f_true by f_HS - K, which makes Delta K identically zero: a run with it must reproduce the run
//  without the flag digit for digit, because it adds an exact zero.  It exists so the plumbing (override -> quadrature ->
//  FFT -> SumTailBackend) can be gated apart from the physics.
#include "cdft/bulk_model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace cdft {

inline std::function<double(int, int, double)> mayer_correction_kernel(
        const BulkModel& model, const std::vector<double>& sigma, const std::vector<double>& epsilon_K,
        double temperature, double r_cut, bool self_test = false, int region = 0) {
    const int ns = model.n_species();
    if (static_cast<int>(sigma.size()) != ns || static_cast<int>(epsilon_K.size()) != ns)
        throw std::invalid_argument("mayer_correction_kernel: one sigma and one epsilon per species");
    if (!(temperature > 0.0) || !(r_cut > 0.0))
        throw std::invalid_argument("mayer_correction_kernel: temperature and r_cut must be > 0");
    const BulkModel* m = &model;
    if (region < 0 || region > 2) throw std::invalid_argument("mayer_correction_kernel: region is 0 (all), 1 (r < sigma_ij) or 2 (r >= sigma_ij)");
    return [m, sigma, epsilon_K, temperature, r_cut, self_test, region](int i, int j, double r) -> double {
        const double sij = 0.5 * (sigma[static_cast<std::size_t>(i)] + sigma[static_cast<std::size_t>(j)]);
        const double eij = std::sqrt(epsilon_K[static_cast<std::size_t>(i)] * epsilon_K[static_cast<std::size_t>(j)]);
        const double dij = 0.5 * (m->hs_diameter(i) + m->hs_diameter(j));
        const double f_hs = r < dij ? -1.0 : 0.0;
        const double k_model = m->beta_u_tail(i, j, r);
        double f_true;
        if (self_test) {
            f_true = f_hs - k_model;                       // Delta K == 0 exactly
        } else if (r >= r_cut) {
            f_true = 0.0;                                  // truncated: no interaction beyond r_cut
        } else {
            const auto bu_lj = [&](double x) {
                const double q = sij / std::max(x, 1e-3);
                const double q6 = q * q * q * q * q * q;
                return 4.0 * eij / temperature * (q6 * q6 - q6);
            };
            const double bu = bu_lj(r) - bu_lj(r_cut);     // truncated and SHIFTED, as the simulation
            f_true = bu > 700.0 ? -1.0 : std::expm1(-bu);  // exp(-bu) - 1 without cancellation near bu = 0
        }
        // region 1: only the core, r < sigma_ij (the softness of the LJ repulsion against the hard step); region 2: only the shell,
        // r >= sigma_ij (the exp(-beta u) nonlinearity the first-order tail linearises).  sigma_ij is where the LJ potential and
        // the model's 2YK tail both vanish, so the cut is continuous.
        if (region == 1 && !(r < sij)) return 0.0;
        if (region == 2 && r < sij) return 0.0;
        return -f_true + f_hs - k_model;
    };
}

/// Extra quadrature panel edges for the correction: sigma_ij, where the core-only and shell-only variants jump (by the tiny shift
/// u(r_cut)) and the whole correction has a slope change, and the model's own breakpoints are not there.
inline std::function<std::vector<double>(int, int)> mayer_correction_cuts(const std::vector<double>& sigma) {
    return [sigma](int i, int j) { return std::vector<double>{0.5 * (sigma[static_cast<std::size_t>(i)] + sigma[static_cast<std::size_t>(j)])}; };
}

}  // namespace cdft
