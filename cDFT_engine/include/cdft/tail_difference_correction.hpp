#pragma once
//  cdft::tail_difference_kernel -- replace the model's own analytic tail, OUTSIDE the hard core, by the ACTUAL simulated potential.
//
//  ── what it is ────────────────────────────────────────────────────────────
//  The tail convolution backend builds its mean-field / RDA term from the model's own analytic tail kernel beta_u_tail,ij(r) (for
//  FMSA, a double-Yukawa FIT to the Lennard-Jones potential).  That fit is a model choice, not the potential the reference
//  simulation ran: the simulation used Lennard-Jones, Lorentz-Berthelot mixed, TRUNCATED AND SHIFTED at r_cut -- a different
//  function, with a different (finite) range.  research/tc_quad_kernel/TC_QUAD.md section 7 item 4 ("k=0 之外"): the long-range
//  correction work on the binary slit matched only the k = 0 moment of this mismatch and left a shape residual (~0.9 points,
//  10-33% of the gap); this kernel instead supplies the FULL real-space shape,
//
//      Delta K_ij(r) = beta u_true,ij(r) - beta u_tail,ij(r)     for r >= d_ij        (the hard core is the FMT functional's job)
//                     = 0                                        for r <  d_ij
//
//  so that K_ij(r) + Delta K_ij(r) = beta u_true,ij(r) for r >= d_ij: the kernel the tail convolution sees is then LITERALLY the
//  truncated-and-shifted LJ potential the simulation ran, not a fit to it -- zero free parameters, by construction exact in
//  shape AND range (it is zero for r >= r_cut because u_true is).  This is a different correction from mayer_correction.hpp: that
//  one is a Mayer-function (second-virial-exact) statement; this one is a raw potential difference, with no claim about what
//  order in density it is exact to.
//
//  ── the self-test switch ──────────────────────────────────────────────────
//  `self_test` replaces beta_u_true by beta_u_tail itself, which makes Delta K identically zero everywhere (not just outside the
//  core): a run with it must reproduce the run without the flag digit for digit.  Same purpose as mayer_correction.hpp's.
//
//  ── d_ij as a panel edge ──────────────────────────────────────────────────
//  The correction switches on at r = d_ij with a JUMP (beta_u_true and beta_u_tail do not in general agree there), so d_ij must
//  be a quadrature panel edge of the backend it is handed to (tail_difference_cuts supplies it) -- the lesson of the Mayer
//  correction's sigma_ij edge (MAYER_PREREG.md, "give the Mayer-correction quadrature an extra panel edge at sigma_ij").
#include "cdft/bulk_model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace cdft {

inline std::function<double(int, int, double)> tail_difference_kernel(
        const BulkModel& model, const std::vector<double>& sigma, const std::vector<double>& epsilon_K,
        double temperature, double r_cut, bool self_test = false) {
    const int ns = model.n_species();
    if (static_cast<int>(sigma.size()) != ns || static_cast<int>(epsilon_K.size()) != ns)
        throw std::invalid_argument("tail_difference_kernel: one sigma and one epsilon per species");
    if (!(temperature > 0.0) || !(r_cut > 0.0))
        throw std::invalid_argument("tail_difference_kernel: temperature and r_cut must be > 0");
    const BulkModel* m = &model;
    return [m, sigma, epsilon_K, temperature, r_cut, self_test](int i, int j, double r) -> double {
        const double dij = 0.5 * (m->hs_diameter(i) + m->hs_diameter(j));
        if (r < dij) return 0.0;                            // the hard core is the FMT functional's job, not this kernel's
        const double k_model = m->beta_u_tail(i, j, r);
        if (self_test) return 0.0;                          // beta_u_true := k_model exactly -> Delta K == 0
        if (r >= r_cut) return -k_model;                     // truncated: the true potential is zero here, the model's fit is not
        const double sij = 0.5 * (sigma[static_cast<std::size_t>(i)] + sigma[static_cast<std::size_t>(j)]);
        const double eij = std::sqrt(epsilon_K[static_cast<std::size_t>(i)] * epsilon_K[static_cast<std::size_t>(j)]);
        const auto bu_lj = [&](double x) {
            const double q = sij / std::max(x, 1e-3);
            const double q6 = q * q * q * q * q * q;
            return 4.0 * eij / temperature * (q6 * q6 - q6);
        };
        const double bu_true = bu_lj(r) - bu_lj(r_cut);      // truncated and SHIFTED, as the simulation
        return bu_true - k_model;
    };
}

/// Extra quadrature panel edge: d_ij, where the correction switches on with a jump.
inline std::function<std::vector<double>(int, int)> tail_difference_cuts(const BulkModel& model) {
    const BulkModel* m = &model;
    return [m](int i, int j) { return std::vector<double>{0.5 * (m->hs_diameter(i) + m->hs_diameter(j))}; };
}

}  // namespace cdft
