#pragma once
//  cdft::build_mixture_weight -- the FMSA mixture Tarazona MATRIX weight, SOLVED in C++.
//
//  Until now this construction lived only in research/fmsa_mixture_weight/*.py and reached the engine
//  as exported .dat tables, so the gates covered the two diameter sets that happened to be exported
//  (ratio 1.3 and a CO2/CH4-like pair) and nothing else.  This builds the same object from an
//  FMSA_YK_dp directly, for any diameters and temperature, and fills the very structure
//  `load_mixture_weight_file` fills -- so every consumer downstream (the moment rule, the 1D and 3D
//  backends, `Backends::tarazona_matrix`) is shared and cannot drift from the file path.
//
//  What it solves, degree by degree about rho = 0 (the only expansion point that is unconditionally
//  solvable -- A and P carry an explicit factor rho, so the hierarchy is triangular and each degree is
//  LINEAR in its own unknowns):
//
//      -c_tail(k; rho) = Psi W + (Psi W)^T + W^T A W + T + T^T,   T = W^T M,  M_bj = Sum_a P_a d_b W_aj
//
//  with Psi, A, P from the RAY free energy of the target (FMSA mixtures have no compressibility-route
//  f; that mismatch is the N0 floor, ERROR_SPLIT.md) and the target itself the finite-rank keys'
//  analytic density jets at rho = 0:
//
//      K[alpha](k) = -( Sum_p c_alpha(p) Khat_p(k) + [alpha = 0] exterior(k) )
//
//  ⚠ The keys' jets here are `FiniteRankC1::g_jet` -- ANALYTIC.  The research dumper's first seven
//  jet entries are the same call, so a degree <= 2 weight built here reproduces the exported one to
//  the solver's own floor rather than to a finite-difference one (`test_mixture_weight_build`).
//
//  The psi GAUGE (psi_l += G_lb rho_b with G antisymmetric, which leaves f_ex and therefore the bulk
//  untouched) is still the empirical rule of FMSA_TARAZONA_EXACT.md: g = c lambda_max|B| with B the
//  degree-0 Psi, c chosen by a sweep.  `gauge_c` passes c; `sweep_gauge` runs the sweep instead.

#include "cdft/mixture_weight_file.hpp"

#include <cstddef>
#include <vector>

class FMSA_YK_dp;

namespace cdft {

struct MixtureWeightBuildSpec {
    int nk = 6001;              ///< k grid 0 .. kmax, uniform (the research default)
    double kmax = 600.0;
    int degree = 2;             ///< Tarazona's truncation, and what the engine carries
    double rcut = 8.0;          ///< the radial table's cut
    double dr = 0.02;           ///< and its step; the table is r = dr .. nr dr
    double gauge_c = 1.0;       ///< g = gauge_c * lambda_max|B|
    bool sweep_gauge = false;   ///< pick gauge_c by the sweep instead of taking it
    bool pin_k0 = true;         ///< W^0(0) = I and W^(alpha != 0)(0) = 0, rather than fitted
    bool diagonal = false;      ///< the least-squares DIAGONAL weight instead of the matrix one
};

/// Diagnostics worth reporting rather than hiding: per degree, the relative residual of the solve and
/// the smallest singular value of its operator (the matrix route is near-singular by construction --
/// additive diameters make V nearly rank one).
struct MixtureWeightBuildReport {
    std::vector<double> residual;    ///< per degree, max over k > 0 of |res| / |rhs|
    std::vector<double> smin;        ///< per degree, min over k > 0 of sigma_min(operator)
    std::vector<double> xmax;        ///< per degree, max |W^alpha| over k
    double lambda_b = 0.0;           ///< lambda_max|B|, the gauge's scale
    double gauge_c = 0.0;            ///< the c actually used
    std::vector<double> sweep_c, sweep_metric;   ///< non-empty when the sweep ran
};

/// Solve the weight and fill `out` (ns, sigma, tstar, the model line, gauge, alpha, w).  `report` may
/// be null.  Throws if the model is not a mixture the construction covers.
void build_mixture_weight(const FMSA_YK_dp& model, const MixtureWeightBuildSpec& spec,
                          MixtureWeightFile& out, MixtureWeightBuildReport* report = nullptr);

}  // namespace cdft
