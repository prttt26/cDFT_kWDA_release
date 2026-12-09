// mof -- adsorption in a crystalline framework, driven by an input.dat.
//
//   ./mof <input.dat> [options]
//   ./mof <fluid.dat> <framework.dat> [options]
//
//   Every option is documented in OPTIONS.md, which tools/check_options.py
//   audits against this file -- read-but-undocumented and documented-but-unread
//   both fail the build.
//
//   ⚠ The list that used to sit here was already stale: it named neither
//   --msa-table-cache nor --fmsa-nodes nor --dump-ftail, all of which are read
//   below.  A second copy of a list is a copy that drifts, so there is now one.
//
// The last six override the file's EOS / EOS_route / HS_functional /
// DCF_model / Tail_average / Bulk_model.
//
// --bulk names WHICH model is mounted (0 = the engine's LJ/MSA fluid, 1 = FMSA, 2 = OZ with --closure, bRDA only)
// rather than leaving it to be derived from the others.  Omitted, it is derived
// exactly as before -- but the derivation cannot express FMSA's model with a
// mean-field kernel, which `slit` has been able to reach and this has not.
//
// ── one file or two ──────────────────────────────────────────────────────
// The two-file form cuts at the seam the format already has: the fluid file
// stops after the optional cutoff block, the framework file starts at
// Read_Vext.  Both forms read the same fields into the same four specs, and
// test_mof M-15 gates that they agree field for field on the shipped sample.
//
// A second path is recognised by not starting with "--", so no flag is needed
// and neither form is the special case.
//
// Reads the prototype's input format, builds the atom-sum external potential,
// and solves the 3D Euler-Lagrange problem on the cell the file describes.
//
// ── on --framework-cut / --framework-tol ─────────────────────────────────
// The framework cutoff defaults to the file's own Cutoff field, so an unedited
// input.dat reproduces the prototype.  A Cutoff of 0 in the file -- or
// --framework-cut 0, or any --framework-tol -- switches the cutoff off in
// favour of a tolerance plus an analytic tail correction.
//
// This is not a refinement of last resort.  Measured on IRMOF-1: the file's
// 12.9 A, which is exactly L/2 and so the most a minimum-image code can use,
// puts the Henry constant 11.8% BELOW its converged value.  At the default
// tolerance the same quantity is within 1e-04 relative.
//
// ── on Read_Vext / --vext: caching the external field ────────────────────
// The atom sum costs O(cells * atoms) -- 1.60 s for IRMOF-1 at 52^3 -- and does
// not depend on the state point, so an isotherm over one cell pays it at every
// point for a field that never changes.  `Read_Vext = 1` in the file, or
// `--vext PATH` on the command line, turns that into a file:
//
//     first run   compute, then write it
//     later runs  load it, if and only if it belongs to this grid AND this
//                 potential -- otherwise REFUSE, naming which digest differed
//
// The default path carries the cell counts (`<input>.<nx>x<ny>x<nz>.vext`), so
// runs at different resolutions do not collide in the first place.  `--vext`
// implies Read_Vext = 1: an option that was read and ignored would be the very
// thing this is here to remove.  See include/cdft/vext_file.hpp for the format
// and for why a stale field is the dangerous case rather than a loud one.
//
// ── on --wdafinite ───────────────────────────────────────────────────────
// The kMfBulk_ModelWtd_dBulk rungs (DCF_model = 2) with FMSA's density dependence in CLOSED
// FORM: c1(r; rhobar) = Sum_p g_p(rhobar) H_p(r) exactly (finite_rank_kernel.hpp),
// so the tables are the fixed kernels H_p -- grouped with their transpose
// partners, which is what makes a mixture's tables symmetric -- and the weights
// are closed-form scalars of the local rhobar VECTOR.  No ladder, no ceiling, no
// scout, no retune, no clamping, no composition path, no spline box: the kernel is
// the model's at every rhobar and every composition, so the pass loop runs once.
// Measured against a pointwise reference in test_finite_rank_kernel /
// test_finite_rank_mixture: 1e-13 (pure, binary with shared rates) and 3e-11
// (pair-specific rates), where the 9-node ray ladder is 5e-5 ... 1.2e-3.
//
// --wdafinite-eps E (implies --wdafinite) compresses the tables by SVD of the kernel sampled over total
// packing <= 0.55, keeping the fewest directions that reproduce every sample to relative error E; the
// weights stay closed form (a fixed linear map of the exact ones).  Measured (test_finite_rank_mixture,
// CO2/CH4-like binary): 103 tables -> 8 at E = 1e-6 (pointwise error 6e-10), -> 12 at E = 1e-9 (2.9e-11,
// the keys' own floor).  It is an epsilon, so it is opt-in and printed; a run whose rhobar packs beyond
// the sampled range says so.
//
// The tables are the rank law's analytic channels by DEFAULT: 2 rank K~ + 3 per rate group, every table
// symmetric, exact (not an epsilon) -- 5 N_tail + 1 for a shared-rate Berthelot mixture at any species count,
// 35 for the CO2/CH4-like pair-specific binary against 103 keys (finite_rank_kernel.hpp;
// research/wda_exact_mixture/channel_table_probe).  --wdafinite-keys (implies --wdafinite) asks for the keys'
// transpose groups instead; the two are one functional, so it moves nothing but rounding, and the IRMOF-1
// sample below runs 3x faster on the channels.
//
// Exact MSA uses the same fixed-FFT-table seam with a density ladder of theta roots,
// or a per-cell root as a reference.  A missing real root is refused by default.
// It is REFUSED, not downgraded, on other rungs or bulk models.
//
// ── on --wdaexact ────────────────────────────────────────────────────────
// The SAME tables and weights under TailTreatment::kCompressSmth_ModelAllRho_dSmthSet, the quadratic completion
// (research/cDFT_WDA_weight/FINITE_FFT_EXACT_WDA.md): exact at second order at EVERY uniform
// density and composition-free of any reference, where kMfBulk_ModelWtd_dBulk is exact at second order only
// at the reservoir (measured in test_wda_exact: 1e-15 against kMfBulk_ModelWtd_dBulk's 32 % at rho = 0.2 and
// 0.8 around a reservoir of 0.5).  Its bulk free energy is the compressibility route of c1, so the
// reservoir mu is its own, not mean field's.  Needs DCF_model = 2 with EOS = 2 (kMfBulk_ModelWtd_dBulk): the
// residual rung's FMSA energy-route add-on would undo the k -> 0 exactness.  ONE species only --
// the interface checks refuse a mixture (FMSA's weights depend on the whole composition, and the
// construction's linear coefficients are then not potentials) and say why.  Implies --wdafinite;
// --wdafinite-eps compresses its tables the same way.
//
// --wdaexact-ray (implies --wdaexact) allows a MIXTURE through the RAY approximation: the free energy is
// integrated along the constant-composition ray, which exists for any kernel.  The reservoir and the
// DILATION channel (total density at fixed composition -- the standard mixture compressibility equation)
// are then exact; the COMPOSITION channel is wrong by the model's own X3 violation, which for FMSA
// binaries moves S(k) by 1e-3..2e-2 and by tens of percent near an instability
// (research/wda_exact_mixture/MIXTURE_EXACT_WDA.md).  OFF by default, and printed as an approximation.
//
// --wdaexact-n0min (implies --wdaexact; excludes --wdaexact-ray) takes the N0-MINIMISED mixture bulk instead:
// --wdaexact-scc (binaries; excludes the other two) is the same projection with S_cc(0) held exact, read from this
// run's own hard spheres -- concentration fluctuations and the demixing spinodal kept, the dilation channel not
// (MIXTURE_WDA_VERSIONS.md §4.C); --wdaexact-snn holds S_NN(0), the density fluctuations / k -> 0 scattering,
// instead (§4.F; only one S(0) scalar can be held, so the two exclude each other);
// --wdaexact-n0min-eta sets their fit domain too.
// --ray-nodes-fixed: 24 ray Gauss nodes in every cell (the rule before 2026-11-25).  By default a mixture's ray
// integrals are the FMSA channel weights' closed form (X5c) where available, otherwise Gauss with the node count from
// the cell's packing band (X5b); both are validated at construction (OPTIONS.md).
// f is the least-squares Hessian projection of K0 on eta <= --wdaexact-n0min-eta (default 0.6), the smallest
// k = 0 error any functional has there, with nothing pointwise exact -- not the dilation channel, not the
// pure-fluid axes (research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md §4.B).  How far rhobar went past
// eta_max is printed after the solve; beyond it the polynomial extrapolates.
//
// ── on --refree ──────────────────────────────────────────────────────────
// --refree sstar|mayer01|ww: kModelSmth_ModelAllRho_dSmthSet (kWDAfe since 2026-11-18, NAMING.md §10), the
// completion with the MODEL's bulk on the finite-rank tables -- no reference density.  It replaces
// kModelWtd_ModelWtd_dBulk_ResWtdQuad (EOS = 0, DCF_model = 2, the archived kWDAfe_b) and refuses any other rung and
// every --wdaexact option.  A MIXTURE is built ON kWDA since 2026-11-27 (user), as one species always was: kWDA's ray
// channels, its per-species sphere weights (radius --wda-radius x d_i) and its N0-min bulk f_kWDA (--wdaexact-n0min-eta
// sets its fit domain), plus Phi_R carrying df = f_E - f_kWDA with the common route shape S, so kWDAfe = kWDA + Int Phi_R
// identically.  --refree-projection restores the construction before 2026-11-27 (compatible projection of the core
// channels on a common scalar basis, one common sphere of radius --wda-radius x mean d, route channel; refused outside
// its fit region) to reproduce archived runs; --refree-bulk-n0min (the control, now kWDAfe_cp_SmayerN0) needs it.  S
// (renamed 2026-11-29 by the kernel family, NAMING.md §10): mayer = the Mayer family's common Frobenius projection S_mayer
// (Codex's S_*; `sstar`, the archived spelling, is an alias), mayer01 = the CH4-CO2 cross pair's Mayer shape alone,
// ww = w * w (one species: the control kWDAfe_Sww; a mixture on kWDA: the EXPLICIT diagonal shape S = diag(W_i * W_i),
// kWDAfe_n0min_Swwdiag, whose uniform response is (S df'' + df'' S) / 2).  Names: one species kWDAfe_Smayer / _Smayer01 /
// _Sww; a mixture kWDAfe_n0min_Smayer / _Smayer01 / _Swwdiag; --refree-projection kWDAfe_cp_Smayer / _Smayer01 / _Sww.
// Archived names (before 2026-11-29): Smayer = Sx, Smayer01 = SM (tools/refree_shape_names.py).
//
// ── on --fewda2 ──────────────────────────────────────────────────────────
// --fewda2-R R1[,R2..] --fewda2-b b1[,b2..]: kModelWtd2_Pot_dRho_ResMf (short name feWDA2, NAMING.md §10;
// cdft/fewda2.hpp), the fe-WDA rung (EOS = 0, DCF_model = 0) with its add-on split into a kappa channel at the
// spheres W(R_i) with their radius derivatives and an m channel at W(d_i).  Both lists are REQUIRED together (no
// default: each shape is a different functional), absolute, one value per species.  model = FMSA only (the N0
// projection fits FMSA's K0 from its finite-rank closed forms).  The tail weight is the m channel's sphere W(d_i)
// (the default --wda-shape sphere with radius 1); --wda-weights cell puts the m channel on cell integrals and
// --fewda2-kappa-cell the kappa channel (Sum W = 1, Sum dW/dR = 0 exactly).  The cell kappa kernel is a different
// discretisation of the same shape, not a converted one.
//
// ── on --fewda-S ─────────────────────────────────────────────────────────
// --fewda-S: the feWDA2 rung's S channel (cdft/fewda2.hpp; research/fewda_coreweight RESULT_fixS.md):
// E_S = Sum [1/2 rho^T kappa(s) (S (*) rho) - 1/2 s^T kappa(s) s], S the model's fixed core shape in the vacuum
// limit.  Without --fewda2-R/-b it takes kappa R = d_i and b = 0, where the rung is fe-WDA plus E_S (feWDA_S):
// fe-WDA with kappa carried in the core's shape S instead of w w, at the local amplitude kappa(s).  The bulk is the
// fe-WDA rung's exactly (E_S vanishes at every uniform state).  Periodic 3D only (the weights backend builds S).
//
// ── on --vext-cut ────────────────────────────────────────────────────────
// The default here is 50, not the engine's 200.  Measured in test_mof3d: a
// soft atom-sum field makes the converged profile span exp(beta_v_cut) in
// density, and Newton's iteration count is LINEAR in that exponent -- 42
// iterations at 50 against 169 at 200 -- while betaOmega and the surface
// excess are bit-identical between the two, because the cells being added hold
// rho_b*exp(-50).  A larger cut costs time and buys nothing; a much smaller one
// starts to move the answer (1e-7 at a cut of 10).

#include "cdft/rda_amplitude.hpp"
#include "cdft/functional.hpp"
#include "cdft/ladder_weights.hpp"
#include "cdft/projected_bulk_model.hpp"
#include "cdft/lj_outmsa.hpp"
#include "cdft/mof.hpp"
#include "cdft/poly_kernel3d.hpp"
#include "cdft/command_line.hpp"
#include "cdft/solver.hpp"
#include "cdft/mayer_correction.hpp"
#include "cdft/tail_difference_correction.hpp"
#include "cdft/tail_convolution3d.hpp"
#include "cdft/weights3d.hpp"
#include "cdft/mixture_weight_file.hpp"
#include "cdft/mixture_weight_kernels3d.hpp"
#ifdef CDFT_HAVE_FMSA
#include "finite_rank_kernel.hpp"
#include "fmsa_tarazona.hpp"
#include "fmsa_bulk_model.hpp"
#include "fmsa_one_fluid_bulk_model.hpp"
#include "separable_coeffs.hpp"
#endif
#ifdef CDFT_HAVE_MSA_EXACT
#include "exact_msa_rung.hpp"
#include "msa_exact_bulk_model.hpp"
#endif
#ifdef CDFT_HAVE_OZ
#include "oz_bulk_model.hpp"
#endif
#ifdef CDFT_HAVE_SCOZA
#include "scoza_bulk_model.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int model_cli_integer(const char* text, const char* option) {
    try {
        std::size_t used = 0;
        const int value = std::stoi(text, &used, 10);
        if (text[used] == '\0' && value >= -1) return value;
    } catch (const std::exception&) {}
    throw std::runtime_error(std::string("mof: ") + option
        + " needs a whole integer >= -1 (where -1 leaves the input file unchanged)");
}

double model_cli_radius(const char* text) {
    try {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (text[used] == '\0' && std::isfinite(value) && value > 0.0) return value;
    } catch (const std::exception&) {}
    throw std::runtime_error("mof: --wda-radius needs a finite positive number");
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Read a saved profile into `out`, refusing a grid or species mismatch rather
/// than starting from a different system.
///
/// ⚠ ONE reader for both --load-rho and --arclength-prev.  Two copies of a
/// check drift apart, and a profile silently read onto the wrong grid is
/// unfalsifiable downstream -- the solve just converges to something else.
void read_profile(const std::string& path, const int n[3], int ns,
                  cdft::Field& out, const char* flag) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error(std::string("cannot read ") + flag + " " + path);
    int fn[3] = {0, 0, 0}, fns = 0;
    if (std::fscanf(f, "%d %d %d %d", &fn[0], &fn[1], &fn[2], &fns) != 4
        || fn[0] != n[0] || fn[1] != n[1] || fn[2] != n[2] || fns != ns) {
        std::fclose(f);
        throw std::runtime_error(
            std::string(flag) + " " + path + " was written on a "
            + std::to_string(fn[0]) + "x" + std::to_string(fn[1]) + "x"
            + std::to_string(fn[2]) + " grid with "
            + std::to_string(fns) + " species; this run is "
            + std::to_string(n[0]) + "x" + std::to_string(n[1]) + "x"
            + std::to_string(n[2]) + " with " + std::to_string(ns)
            + ". Refusing rather than starting from a different system.");
    }
    for (std::size_t q = 0; q < out.size(); ++q)
        if (std::fscanf(f, "%lf", &out[q]) != 1) {
            std::fclose(f);
            throw std::runtime_error(std::string(flag) + " " + path + " ended early");
        }
    std::fclose(f);
}

/// Zero a loaded profile on the excluded cells (active == false) and report what was cleared.
///
/// The solver never updates an excluded cell, so whatever a loaded profile holds there stays frozen
/// for the whole solve and still enters every convolution.  A profile saved by this engine on the
/// same grid and mask is already zero there, but a profile prolonged from a coarser grid (52^3 ->
/// 104^3) is not: cDFT_feWDA measured up to 1.2e-4 A^-3 left in pore-edge cells, a beta Omega shift
/// of 2.3e-4 and a field-wide profile shift of 7e-6 on IRMOF-1, neither removed by a tighter tol
/// (2026-11-27).  The excluded set is the functional's own, so the result no longer depends on what
/// the seed held there.
template <class Functional>
void zero_excluded_cells(const Functional& F, const cdft::Grid3D& g, int ns, cdft::Field& rho,
                         const char* flag) {
    long cleared = 0;
    double max_cleared = 0.0, sum_cleared = 0.0;
    for (int k = 0; k < g.n(); ++k)
        for (int i = 0; i < ns; ++i) {
            if (F.active(k, i)) continue;
            double& v = rho[g.index(k, i)];
            if (v != 0.0) {
                ++cleared;
                max_cleared = std::max(max_cleared, std::fabs(v));
                sum_cleared += v;
                v = 0.0;
            }
        }
    std::printf("  %s excluded cells: %ld nonzero value(s) cleared (max |rho| %.3e, sum %.3e)\n",
                flag, cleared, max_cleared, sum_cleared);
}


/// The test-particle route (research/cDFT_WDA_weight, P2).  One particle of species `tp` is
/// pinned at `centre` and acts on species i through the MODEL's own pair potential: a hard core
/// out to the contact distance (d_i + d_tp)/2, then beta_u_tail(i, tp, r), truncated at the SAME
/// r_cut as the fluid-fluid tail, so the field and the functional describe one potential.  By
/// Percus, rho_i(r) / rho_b,i is then the functional's own g_{i,tp}(r).  Distances are minimum
/// image in the orthorhombic periodic box.
class ModelParticleField : public cdft::ExternalPotential {
public:
    ModelParticleField(const cdft::BulkModel& m, int tp, cdft::Vec3 centre, cdft::Vec3 box,
                       double r_cut)
        : m_(m), tp_(tp), c_(centre), box_(box), r_cut_(r_cut) {}
    double beta_v(int i, cdft::Vec3 r) const override {
        double dx = r.x - c_.x, dy = r.y - c_.y, dz = r.z - c_.z;
        dx -= box_.x * std::round(dx / box_.x);
        dy -= box_.y * std::round(dy / box_.y);
        dz -= box_.z * std::round(dz / box_.z);
        const double s = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double contact = 0.5 * (m_.hs_diameter(i) + m_.hs_diameter(tp_));
        if (s < contact) return std::numeric_limits<double>::infinity();
        if (s >= r_cut_) return 0.0;
        return m_.beta_u_tail(i, tp_, s);
    }

private:
    const cdft::BulkModel& m_;
    int tp_;
    cdft::Vec3 c_, box_;
    double r_cut_;
};

/// Hess f_K(0) for the mixture kWDAfe on kWDA: kWDA's N0-min bulk, fitted exactly as the Functional fits it (target
/// K0 = Sum_t lambda_t m_t from these tables and weights, the model's d_BH, `fit`), at zero density -- what S_*'s
/// zero-density route residual is measured against (make_sstar_shape_3d's fk_hess0; user 2026-11-27: one f_K)
std::vector<double> n0min_hessian_at_zero(const cdft::BulkModel& model,
                                          const std::vector<std::unique_ptr<cdft::TailBackend>>& tables,
                                          const cdft::SeparableWeights& sw, const cdft::HessianProjection::Options& fit) {
    const int ns = model.n_species();
    const std::size_t T = tables.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    std::vector<double> mom(T * ns2), lam_fit(T), diam(nsz), zero(nsz, 0.0), fk0(ns2, 0.0);
    for (std::size_t t = 0; t < T; ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                mom[t * ns2 + static_cast<std::size_t>(i * ns + j)] = tables[t]->moment(i, j);
    const cdft::HessianProjection::Target K0_of = [&](const double* rho, double* K0) {
        sw.eval(rho, lam_fit.data(), nullptr, nullptr);
        std::fill(K0, K0 + ns2, 0.0);
        for (std::size_t t = 0; t < T; ++t)
            for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam_fit[t] * mom[t * ns2 + q];
    };
    for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model.hs_diameter(i);
    const cdft::HessianProjection fk(diam, fit, K0_of);
    fk.eval(zero.data(), nullptr, nullptr, fk0.data());
    return fk0;
}
}  // namespace

// ⚠ NOT `main` -- see the wrapper at the bottom of this file.  mof's try/catch starts ~500
// lines below, after the whole argv loop, so every refusal RAISED WHILE PARSING escaped it
// and hit std::terminate: rc 134, "terminate called after throwing an instance of
// 'std::runtime_error'", message printed by the terminate handler.  Measured 2026-09-24 on
// `--avg 2`, which is the one people actually meet, because it is the migration notice for a
// flag that every pre-2026-09-22 command line carries.
static int mof_main(int argc, char** argv) {
    // UNBUFFERED, always.  A tensor ladder spends minutes building tables
    // before it prints anything, and with the default block buffering that is
    // indistinguishable from a hang -- and a run killed by a timeout leaves an
    // EMPTY log, so the one thing worth having is the thing that is lost.  The
    // cost is a syscall per line on a program that prints a few dozen.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // FIRST, before the usage check and before parsing -- a run that dies in its own
    // argument handling still says what it was handed.  cdft/command_line.hpp says why.
    cdft::echo_command_line(argc, argv, "mof");
    if (argc < 2) {
        std::cerr << "usage: mof <input.dat> [options]\n"
                     "       mof <fluid.dat> <framework.dat> [options]\n"
                     "options: [--n N] [--cut C] [--vext-cut V] [--vext PATH] "
                     "[--framework-cut C | --framework-tol T]\n"
                     "         [--eos E] [--route R] [--hs H] [--dcf D] "
                     "[--wda-shape S] [--wda-radius R] [--wda-coeff C] "
                     "[--gapbridge none|linear|cubic|quintic] [--gapalpha X] "
                     "[--msa-table-cache DIR] [--msa-box-eta ETA] [--msa-clamp 0|1] "
                     "[--wdafinite] [--msa-theta-nodes N] [--wdafinite-percell] "
                     "[--scoza-table PATH] "
                     "[--fmsa-nodes N] [--fmsa-clamp 0|1] "
                     "[--fmsa-box-eta ETA] [--fmsa-onefluid total|tail] "
                     "[--dump-ftail N] [--check-selectors] "
                     "[--incore lj|2yk] [--klocal] "
                     "[--bulk B] [--closure C] [--oz-rc R] [--oz-grid N] [--oz-box L] [--oz-method picard|newton]\n";
        return 2;
    }
    std::string path = argv[1];
    // A second positional argument is the FRAMEWORK half.  Recognised by not
    // starting with "--", so neither form needs a flag and neither is the
    // special case.
    std::string framework_path;
    int first_option = 2;
    if (argc > 2 && std::strncmp(argv[2], "--", 2) != 0) {
        framework_path = argv[2];
        first_option = 3;
    }
    int n_override = 0;
    double r_cut = 0.0, vext_cut = -1.0;
    // --bulk 2: the closure (0 PY, 1 HNC, 2 MSA, 3 HNCB), the cut of the LJ the fluid carries, and the OZ radial grid.
    int oz_closure = -1;
    [[maybe_unused]] int oz_grid = 2048;
    [[maybe_unused]] double oz_rc = 0.0, oz_box = 40.0;
    std::string oz_method = "picard";   // --oz-method: OZ iteration (OzMethod)
    double fw_cut = -1.0, fw_tol = -1.0;
    int eos = -1, hs = -1, dcf = -1, route = -1, bulk = -1;
    bool check_selectors = false;
    // ⚠⚠ API CHANGE: `--avg` is GONE (cDFT_engine/WEIGHTSPEC.md).  The weight is now given on the
    //    axes that are actually independent, and each parameter belongs to the shape that has it.
    std::string wda_shape, wda_coeff;
    // Exact MSA only.  How a table node inside the model's own two-phase gap is
    // filled.  Default "none": the model REFUSES, which is what it has always
    // done and what keeps a run from quietly depending on a construction.  The
    // bridges are meant to be run BOTH ways with the spread reported as the
    // uncertainty -- nothing inside a gap can be checked against a truth.
    std::string gap_bridge = "none";
    // FMSA only.  "lj" keeps the LJ shell patch on R < r < sigma (the default and
    // what every existing number was computed with); "2yk" drops it, making the
    // free energy pure two-Yukawa and therefore on the SAME potential as the
    // mean-field channel, the compressibility route and exact MSA.
    std::string incore = "lj";
    // msa_table_cache, msa_box_eta, msa_clamp, fmsa_nodes, fmsa_clamp, fmsa_box_eta and
    // fmsa_box_legacy live in `table` (cdft::TableSpec) since 2026-10-06; read-only aliases
    // with these names are made after the argv loop.
    /// Reproduce an ARCHIVED number: put the tail table's box back on the
    /// historical [1.5, 6] x rho_b clamps instead of the corner packing
    /// fraction that is now the default.  See CELL_RDA.md.
    // (fmsa_box_legacy: table.fmsa.legacy_box)
    /// FMSA only, fe-WDA rung only.  Empty = FMSA's true mixture free energy (the
    /// default).  "total" = the van der Waals one-fluid rule: the equivalent PURE
    /// FMSA fluid at (sigma_x, eps_x) supplies the whole excess free energy, hard
    /// spheres included -- the mixture treatment of the MBWR route (EOS = 1), on
    /// FMSA's equation of state.  "tail" = only the tail is one-fluid; the hard
    /// spheres stay the mixture's.  See FmsaOneFluidBulkModel.
    std::string fmsa_onefluid;
    int dump_ftail = 0;   ///< >0: print beta_f_tail along the equimolar ray and exit
    // Collapse the ladder's convolutions to their k = 0 moments: the kernel
    // channel becomes LOCAL while the free-energy residual still uses rhobar.
    // Removes the tail's damping at large k -- see set_kernel_local.
    bool kernel_local = false;
    // The FMT weight discretisation and cubic numerator (research/positive_weight).  Strings
    // here, enums once parsed; the defaults are what every run did before they existed.
    std::string fmt_weights_opt = "fourier", fmt_cubic_opt = "standard";
    // The tail sphere weight's kernel (research/cDFT_WDA_weight): "fourier" = the analytic
    // spectrum, every run before it existed; "cell" = FmtWeights3D::sphere_average_cell.
    std::string wda_weights_opt = "fourier";
    // --weights: the global default for both kernels above (user 2026-11-21); an explicit
    // --fmt-weights / --wda-weights wins over it.
    std::string weights_opt;
    bool fmt_weights_given = false, wda_weights_given = false;
    [[maybe_unused]] double gap_alpha = 0.0;
    std::string vext_path;
    /// --keep-odd-n: take n = int(L/dL) + 1 (or --n) as it is, instead of
    /// rounding an odd count up -- the GPU prototype's grid, which is odd as
    /// often as not.  Off by default, so every existing grid is unchanged.
    bool keep_odd_n = false;
    /// --vext-sub S: solve in the cell Boltzmann average of the atom-sum field,
    /// S^3 sub-points per cell (cdft::CellBoltzmannAverage).  1 = off.
    int vext_sub = 1;
    /// The TableSpec this run asks for: every flag that says HOW the kernel and the bulk table
    /// are evaluated is parsed into it (and copied into in.model.table once the deck is read).
    cdft::TableSpec table;
    /// The reference ladder as the BUILD PROCEDURE carries it -- initialised from table.ladder
    /// after the argv loop, then widened/retuned/re-pathed between passes.
    cdft::WdaLadderSpec lad;
    int wda_passes = 2;        ///< retune passes allowed; 0 pins it to rho_b
    int wda_scout = 1;         ///< cheap first pass to locate the rhobar range
    /// The weight sphere's radius as a multiple of d.  Negative = not asked
    /// for, which leaves Tail_average's two fixed radii in charge, so every
    /// existing command line keeps its meaning.  0.5 IS Tail_average 2 and 1.0
    /// IS Tail_average 3, to rounding (test_sphere_average_1d SA-5); the point
    /// of the flag is the radii BETWEEN and BEYOND them, which no Tail_average
    /// value can name.
    double wda_radius = -1.0;
    // The SINGLE-POINT rung's kernel (research/open_region_rda/SINGLE_POINT.md; any number of species) -- the same three
    // choices as slit's rda* options, through the same function (cdft/rda_amplitude.hpp):
    //   shape   --rda-ref x | --rda-ref-vec a,b,..        target  --rda-rule E|half|span  (--rda-span-lo / --rda-span-hi,
    //   form    --rda-form add|mul (default add)                    or --rda-pore a,b,.. = span from the reservoir)
    //   scans   --rda-scale lambda, --rda-add beta  (uniform over the pairs, on top of any rule)
    std::vector<double> rda_pore, rda_ref_vec, rda_span_lo, rda_span_hi;
    // --mu-shift a,b,..: subtract a constant from each species' beta mu in the solved equation only; the reservoir is
    // unshifted (research/fewda_coreweight/PREREG_scvar.md, the variational self-consistent reference).
    std::vector<double> mu_shift;
    std::string rda_rule, rda_form = "add";
    double rda_scale = 1.0, rda_add = 0.0, rda_ref = -1.0;
    std::string rda_add_vec;                 // "b00,b01,b11": the additive coefficient PER PAIR
    bool rda_mayer = false, rda_mayer_selftest = false, rda_mayer_first = false;
    int rda_mayer_region = 0;                // 0 whole correction, 1 core only (r < sigma_ij), 2 shell only  // --rda-mayer: second-virial-exact kernel correction (mayer_correctio
    bool rda_tdiff = false, rda_tdiff_selftest = false, rda_tdiff_first = false;   // --rda-tdiff: full-shape correction (tail_difference_correction.hpp, TC_QUAD.md section 7 item 4)n.hpp)
    /// Tail_average = 6: the stretched exponential w_hat(k) = exp(-(k sigma)^p).  Both must be
    /// given -- there is no default shape to fall back on, and a silent one would be a weight
    /// nobody asked for.  sigma is in ANGSTROM and the exponent carries NO factor of 1/2, unlike
    /// the Gaussian convention exp(-0.5 (k s)^2) used elsewhere in the weight campaign: at p = 2
    /// the two agree only when sigma = s / sqrt(2).
    double wda_stretched_sigma = -1.0;
    double wda_stretched_p = -1.0;
    double wda_conv = 0.0;     ///< double n_down until betaOmega moves < this
    // ── the kernel table's PATH through composition space ────────────────
    //
    // On by default since 2026-08-31, and the reservoir ray is no longer
    // offered as an answer for a mixture -- only as the bootstrap that the
    // first pass has to start from before any profile exists to measure.
    //
    // The table is one-dimensional, indexed by TOTAL density, so it traces a
    // single path through composition space.  Holding that path at the
    // RESERVOIR's composition is not a neutral default: in adsorption the
    // species segregate, and the local composition leaves the path by
    // construction.  Measured on this system, the profile runs at 31/69 where
    // the reservoir is 50/50 -- and the kernel's core, which is the only part
    // that depends on density at all, moves 8-16% between the two.  It is
    // invisible in the MOMENT (0.1-1.4%), so no integrated check catches it.
    //
    // What cannot be done is to point the ray somewhere else: a straight ray
    // through the origin at any other composition MISSES rho_b, and the node
    // at rho_b has to be the model's own bulk kernel or the uniform fluid
    // stops being a stationary point.  So the path follows the profile at
    // every node and stays pinned at the origin and at rho_b.
    // (wda_ray: table.ladder.follow_path)
    /// Build the FULL tensor-product table instead of a path: one axis per
    /// species, blend multilinear.  Exponential in the species count -- its
    /// purpose is to MEASURE the path's error at a state point, not to run
    /// isotherms.  See WdaLadderSpec::tensor.
    // (wda_tensor: table.ladder.tensor)
    // ── the cRDA's window ────────────────────────────────────
    //
    // A MIXTURE on a cRDA rung (--dcf 3 self-consistent, --dcf 4
    // strict) reads its kernel at the box composition, so it needs a tensor
    // table; the window is that table, placed around the global state and moved
    // between passes.  On by default for a mixture (the engine refuses anything
    // else), off for one species unless a half-width is given, so the hMWDA-8
    // runs already recorded keep their ray.
    double cell_window = -1.0;   ///< relative half-width; <= 0 means the default rule above
    int cell_window_nodes = 5;
    double cell_inner = 0.5;     ///< recentre once the state is past this fraction of the half-width
    int cell_passes = 4;         ///< recentring passes allowed
    /// The cRDA on FMSA's finite-rank kernel: exact in r AND in the state, no window.
    /// The reference the window is measured against (CELL_RDA.md, 第 3 步).
    // (cell_exact: table.kernel == kCellExact)
    /// Widen FMSA's free-energy table along the SOLVE PATH, for every rung that
    /// reads it.  ⚠ DEFAULT SINCE 2026-09-15 (the user's decision), where it was
    /// opt-in before and applied only to the cRDA rungs -- `slit` had
    /// already defaulted it on (`boxretune`), so this also removes an
    /// inconsistency between the two apps.  It changes what an archived command
    /// reproduces: the residual rungs had always extrapolated past the box, and
    /// measured at 313 K, rho_b = 4.27e-4, fe-WDA had 125888 of 140608 cells
    /// outside it (peak rhobar 4.21 x the edge).  `--no-tail-retune` restores the
    /// old behaviour.  See CELL_RDA.md, 第 3 步 psi_model.
    bool tail_retune = true;
    /// --no-table-check: skip the free-energy table's sampled slope check in the final report
    /// (FmsaBulkModel::tail_table_eta_checked, ~5 s at 17 nodes, ~14 s at 33, once per run,
    /// after the solve and outside its timer).  For timing runs that want the wall clock without
    /// it; the "tail eta" line then says the check was off and the TABLE PAST flag cannot print.
    bool table_check = true;
    // Newton is the default because it is the fast one and it converges from
    // the bulk profile at the state points this app was built on.  It is not
    // the robust one: it backtracks on ||grad|| and can stall on a hard start,
    // and along an isotherm the SAME system stops converging past some
    // loading.  The prototype minimised with cg_descent throughout, so the
    // conjugate-gradient path here is not a fallback of last resort but the
    // reference method -- a genuine descent, which is what makes it survive a
    // start the Newton path stalls from.
    std::string solver_name = "newton";
    // MINRES for the Newton direction: defined for the indefinite P H P
    // near a fold, where CG must be shifted and the shifted direction
    // lowers Omega while raising the merit the line search measures.
    bool want_minres = false;
    // Inner Krylov cap.  ⚠ The 200 default is sized for CG on a positive
    // definite Hessian; MINRES on an indefinite one needs far more, and when
    // it runs out it returns a NEARLY ZERO direction with the residual still
    // large -- measured |p| = 2.0e-06 with residual 3.09e-04, which the line
    // search then rejects 40 times because the merit does not move.
    int inner_override = 0;
    // ── pseudo-arclength ───────────────────────────────────────────────────
    //   --arclength ds        take ONE arclength step of this size, then report
    //   --arclength-ref a0,a1 the ray's reference point, N_i(t) = A_i + t d_i
    //   --arclength-dir d0,d1 the ray's direction
    //   --arclength-t t       the parameter value the seed sits at
    //   --arclength-prev f    the PREVIOUS converged profile on the branch
    //   --arclength-t-prev t  its parameter value -- together these give the
    //                         secant tangent, which is what turns a fold
    //
    // ⚠ FOR CROSSING A FOLD.  There H is singular and g has a component outside
    // its range, so H p = -g is INCONSISTENT and no solver of that equation can
    // pass -- MINRES returns a near-zero step with a large residual, identically
    // at inner caps of 200, 1000 and 3000.  Making t an unknown keeps the
    // extended system nonsingular exactly where the original one is not.
    double check_hessian = 0.0, check_gradient = 0.0, forcing = 0.5;
    unsigned long check_seed = 0;   // --check-seed N: also a random direction in the two checks above
    // --curv-dir FILE / --curv-lanczos K [--curv-steps M] [--curv-free] [--curv-save PREFIX]: the full Hessian's
    // Rayleigh quotients in the ideal metric (research/fewda_coreweight/PREREG_curv41.md)
    std::string curv_dir, curv_save;
    int curv_lanczos = 0, curv_steps = 80;
    bool curv_free = false;
    double arclength_ds = 0.0, arclen_t = 0.0, arclen_t_prev = 0.0;
    std::string arclen_prev;
    std::string arclen_A, arclen_d;
    /// Where to write the flattened system for a non-C++ consumer, and stop.
    std::string dump_model;
    /// Start the solve from a FILLED pore at this density (A^-3) instead of
    /// from the bulk profile.
    ///
    /// Below the critical temperature a pore can hold more than one solution at
    /// the same reservoir -- capillary condensation is a first-order transition
    /// INSIDE the solid, and it happens well below bulk saturation, which is
    /// why a purely gaseous reservoir does not settle the question.  A solver
    /// started from the bulk profile then finds whichever branch that start is
    /// in the basin of, and reports it as "the" answer.
    ///
    /// So the test is: run the same state from a dilute start and from a dense
    /// one and see whether they agree.  If they do, the isotherm is single
    /// valued and none of the two-branch apparatus is needed.
    double init_dense = 0.0;
    /// Continuation: read the starting profile from here, write the converged
    /// one to there.
    ///
    /// The point is not to save iterations for their own sake.  Below the
    /// critical temperature a pore can hold more than one solution at the same
    /// reservoir, and which one a cold start finds is a property of the start.
    /// A hysteresis loop is traced by CONTINUATION -- sweep the reservoir up
    /// carrying the profile, then sweep it back down -- and the two sweeps
    /// disagreeing over some interval IS the loop.  One start per point cannot
    /// produce that, however many starts are tried.
    ///
    /// Plain text, one density per line after a header naming the grid and the
    /// species count, because a profile that silently loads onto the wrong grid
    /// would be far worse than one that fails to load.
    std::string load_rho, save_rho;
    int test_particle = -1;   // --test-particle S: one model particle of species S at the centre
    std::string tp_rdf;       // --tp-rdf FILE: the radial g(r) around it, after the solve
    /// The packing wall.  See WdaLadderSpec's neighbour in functional.hpp for
    /// what it is and why it is off unless asked for: it is a term of the
    /// model, carried by the archived GPU code and absent from its paper, and
    /// it is what makes that study's high-pressure branch exist at all.
    double n3_wall_t = 0.7, n3_wall_k = 0.0;
    double fmt_n3_cap = 0.0;   // --fmt-n3-cap (research/fmt_unified_barrier); 0 = off
    /// Escape saddles: after converging, if lambda_min < 0, step along the
    /// negative-curvature direction and re-minimise, keeping whichever sign
    /// lowers betaOmega.  Repeats up to this many times.
    ///
    /// A converged solve is not the same as an equilibrium state, and a descent
    /// method never notices the difference.  0 = report what was found and say
    /// what its curvature is, which is what this did before.
    int escape = 0;
    /// Walk betaOmega along the negative-curvature direction WITHOUT re-solving.
    /// At a stationary point with lambda_min < 0, betaOmega must fall on BOTH
    /// sides for small steps.  If it rises, lambda_min < 0 is spurious and the
    /// point is a minimum -- a claim the escape test cannot make on its own,
    /// because a mis-scaled step also comes back unchanged.
    /// ── the tuned ladder, carried between state points ──────────────────
    ///
    /// The ceiling and the composition path are found by SOLVING: a scout pass
    /// plus up to two retunes, each rebuilding the whole kernel table.  Measured
    /// on this isotherm, that is 45 s of a 100 s point at low loading -- and the
    /// answer barely moves from one state point to the next, because the
    /// profile does not.  Saving it lets the next point start from a ceiling
    /// that is already about right instead of rediscovering it.
    ///
    /// This is a STARTING GUESS, not a result: the retune still runs and still
    /// has the last word, so a stale file costs time, never correctness.  What
    /// it must not do is cross a species count, and that is checked.
    ///
    /// ⚠ The payoff is where the table dominates, i.e. the CHEAP points.  At
    /// point 14 of this isotherm the table is 42 s against a 750 s solve, so
    /// expect ~5% there and ~40% at low loading -- not a uniform speedup.
    std::string load_ladder, save_ladder;
    /// Directory for the radial-spectrum kernel cache; empty disables it.
    ///
    /// The KEY is composed here rather than inside TailConvolution3D, because
    /// this is what has read the whole model specification.  Everything the
    /// kernel depends on has to go in: temperature, every sigma and epsilon,
    /// and the model/route/DCF selectors -- the grid, r_cut, kernel source and
    /// reference density are appended by the backend itself.  An omission is
    /// the dangerous failure, so err on the side of putting things in: a key
    /// that is too specific only misses, a key that is too loose is WRONG.
    std::string kernel_cache;
    std::string scoza_table_path;
    /// Use the separable rung when the model offers one; see the note at the build
    /// site for why this is opt-in and what it costs.
    // (want_separable: table.kernel == kSeparable)
    /// The closed-form finite-rank kMfBulk_ModelWtd_dBulk rung (FMSA only); see the note at the top.
    // (want_finite: table.kernel == kFiniteRank)
    // (finite_eps: table.finite.eps -- 0 = exact tables)
    // (finite_keys: table.finite.basis == kKeys)
    /// --wdaca: the CURTIN-ASHCROFT rung, F = Int Sum_l rho_l psi_l(rhobar) with psi the ray integral of the
    /// model's own tail free energy.  This is the form the MIXTURE WEIGHT was derived for
    /// (research/mixture_wda_weight), so it is the rung that can ask which weight is better.  It overrides
    /// the rung the selectors chose.
    bool want_ca = false;
    /// --wdaca-tables: psi from the finite-rank TABLES (the compressibility route of that kernel) instead.
    [[maybe_unused]] bool want_ca_tables = false;
    /// --matrix-weight PATH: an exported mixture MATRIX weight (cdft::MixtureWeightFile), with its
    /// antisymmetric CA gauge.  Implies --wdaca, and is refused unless the export matches the mounted model.
    std::string matrix_weight;
    /// --wdaexact: the same tables under kCompressSmth_ModelAllRho_dSmthSet (quadratic completion); see the note at the top.
    bool want_exact = false;
    /// --wdaexact-ray: allow it for a MIXTURE as the ray approximation (implies --wdaexact).
    [[maybe_unused]] bool want_exact_ray = false;
    [[maybe_unused]] bool ray_nodes_fixed = false;   // --ray-nodes-fixed: 24 ray nodes in every cell (the pre-2026-11-25 rule)
    /// --wdaexact-n0min [--wdaexact-n0min-eta E]: the N0-minimised mixture bulk (implies --wdaexact).
    [[maybe_unused]] bool want_exact_n0min = false;
    [[maybe_unused]] double n0min_eta = 0.6;
    /// --wdaexact-scc / --wdaexact-snn: the S_cc(0)- or S_NN(0)-exact binary bulk (implies --wdaexact).
    [[maybe_unused]] bool want_exact_scc = false, want_exact_snn = false, want_exact_spin = false;
    /// --wdaexact-gauge: the stationary gauge on a mixture's projection bulk with a LINEAR weight (automatic with Tarazona's).
    [[maybe_unused]] bool want_exact_gauge = false;
    /// --wdaexact-ladder: kCompressSmth_ModelAllRho_dSmthSet (the rho_b-free kWDA) on the LADDER's tables, its own
    /// total-density blend as the separable weights (cdft::LadderRayWeights), the N0-minimised bulk for a mixture:
    /// the interpolated-kernel counterpart of --wdaexact-n0min's closed-form tables (paper request #5, 2026-11-24).
    bool want_exact_ladder = false;
    /// --refree-bulk-n0min: kWDAfe's construction (--refree, a mixture) with its bulk replaced by kWDA's N0-min Hessian
    /// projection of K0 (cdft::ProjectedBulkModel) -- the CONTROL kWDAfe_SxN0 of paper request #6 (a), user 2026-11-24:
    /// one factor from kWDAfe_Sx (the bulk), one from kWDA (the core channels).  Not a method (NAMING.md §10).
    bool refree_bulk_n0min = false;
    /// --refree-projection: a mixture kWDAfe by the compatible-projection construction (before 2026-11-27), not on kWDA
    bool refree_projection = false;
    [[maybe_unused]] bool n0min_eta_given = false;   ///< --wdaexact-n0min-eta alone means the N0-minimised bulk
    /// --refree SHAPE: kModelSmth_ModelAllRho_dSmthSet with route shape sstar | mayer01 | ww (see the note at the top).
    std::string refree_shape;
    /// --fmsa-hermite: the C^3 Hermite FMSA tail table (implied by --refree)
    bool fmsa_hermite = false;
    /// --fmsa-direct: f_tail by the closed form at every evaluation (FmsaBulkModel::set_tail_direct); no table is read
    bool fmsa_direct = false;
    /// --fewda2-R / --fewda2-b / --fewda2-kappa-cell: kModelWtd2_Pot_dRho_ResMf (see the note at the top).
    std::vector<double> fewda2_R, fewda2_b;
    bool fewda2_kcell = false;
    bool fewda_S = false;               ///< --fewda-S: the S channel (see the note at the top)
    /// --fewda-S-template ETA,x_1,...,x_ns / --fewda-S-band KLO,KHI (A^-1): a diagnostic S taken at a finite
    /// template density (packing fraction ETA in the model's hs diameters, mole fractions x_i), optionally only in a band
    std::vector<double> fewda_S_template, fewda_S_band;
    std::vector<double> fewda_S_rho0;   ///< the template density in A^-3 (derived; printed in the banner)
    /// --fewda-S-kappa-R L_1,...,L_ns (A): the S channel's amplitude kappa at a = W(L_i) (*) rho_i (feWDA_S[L])
    std::vector<double> fewda_S_kappaR;
    /// Solver tolerance override.  The separable rung has a residual FLOOR that the
    /// ladder does not: its coefficients come from a spline, and the kernel is a sum of
    /// ~140 terms of size 1e+04 that comes out O(70), so a relative error e on the
    /// coefficients reaches the kernel as ~100e.  Measured: the table is good to 5e-07
    /// (and refining it past 24x24 makes it WORSE -- that is the spline's own rounding),
    /// so the residual stalls near 2e-06 and 1e-11 is unreachable by construction.
    ///
    /// Exposed rather than hard-wired per rung so the number is visible in the command
    /// line that produced a result, and so the floor can be MEASURED against a looser
    /// tolerance instead of asserted.
    double tol_override = 0.0;
    // (sep_nodes: table.separable.nodes)
    /// Table top, in units of rho_b.  0 = derive it the way the ladder derives its
    /// ceiling, which is the only defensible default: the profile's rhobar reaches tens
    /// of times rho_b in a MOF pore (measured here: the ladder's own coverage report
    /// puts the peak at 1.84x a top node set at 32x rho_b, so ~59x), and the coefficient scalar
    /// clamps outside its box. Recovery must grow the violated sides before the
    /// result is admitted as tabulated. A hand-picked 1.2 gave loadings 48% low.
    // (sep_top: table.separable.top)
    bool curv_scan = false;
    /// Measure lambda_min at the converged point.  Off by default: see the note
    /// at the print site -- it is 62% of a WDA-rung run and nothing consumes it.
    bool want_curvature = false;
    // --impulse-response FILE (2026-11-29, Codex's stability gate for kWDAfe_n0min_Swwdiag): at a UNIFORM state (the
    // reservoir, or --uniform-rho), H applied to a unit impulse in each species, written to FILE; no solve.  A uniform
    // state's Hessian is a convolution, so one impulse per species gives H(k) at every grid wavevector up to Nyquist
    // (tools/uniform_spectrum.py takes the FFT and the 2 x 2 eigenvalues).  Needs every cell active (--vext-cut 1e300 with
    // a framework; the external potential is linear and adds nothing to H).
    std::string impulse_file;
    std::vector<double> uniform_rho;
    /// Solve at fixed particle number instead of fixed reservoir: one value per
    /// species, in ABSOLUTE molecules per cell -- NOT the excess this app
    /// prints under `uptake`, which is N minus what the same volume of bulk
    /// would hold.  The two differ by rho_b * V, which is small at a dilute
    /// reservoir and is exactly the kind of small difference that makes a
    /// constrained solve look broken: feed the excess and every point stalls
    /// at once, having been handed a target 0.07% away from its own solution.
    /// See SolveOptions::fixed_n for why an
    /// ensemble is a solver choice here -- below T_c the grand-canonical branch
    /// ENDS at a fold and no solver reaches past it, while at fixed N the same
    /// states are ordinary minima.
    std::vector<double> fixed_n;
    // One kernel MODE per run.  Each of --wdafinite (and the --wdaexact family that implies
    // it), --separable and --cell-exact names one; asking for two used to be caught by a
    // pairwise check far downstream (only --wdafinite against --separable), and is now
    // refused where it is written.
    auto set_kernel_mode = [&](cdft::TableSpec::Kernel m, const std::string& flag) {
        if (table.kernel_specified && table.kernel != m)
            throw std::runtime_error("mof: " + flag + " asks for the " + cdft::name(m) + " kernel, but "
                                     + cdft::name(table.kernel) + " was already asked for; they are two "
                                     "different evaluations of the same term -- pick one.");
        table.kernel = m;
        table.kernel_specified = true;
    };
    // slit refuses both bases at once; mof let the last one win.  Same meaning now.
    bool finite_keys_asked = false, finite_channels_asked = false;
    bool msa_theta_nodes_asked = false;
    for (int a = first_option; a < argc; ++a) {
        const std::string k = argv[a];
        const bool has = a + 1 < argc;
        if (k == "--n" && has)              n_override = std::atoi(argv[++a]);
        else if (k == "--cut" && has)       r_cut = std::atof(argv[++a]);
        else if (k == "--eos" && has)       eos = model_cli_integer(argv[++a], "--eos");
        else if (k == "--route" && has)     route = model_cli_integer(argv[++a], "--route");
        else if (k == "--gapbridge" && has) gap_bridge = argv[++a];
        else if (k == "--gapalpha" && has)  gap_alpha = std::atof(argv[++a]);
        else if (k == "--incore" && has)    incore = argv[++a];
        else if (k == "--msa-table-cache" && has) { table.msa.cache_dir = argv[++a]; table.msa.specified = true; }
        else if (k == "--msa-box-eta" && has) { table.msa.box_eta = std::atof(argv[++a]); table.msa.specified = true; }
        else if (k == "--msa-clamp" && has) { table.msa.face_clamp = std::atoi(argv[++a]) != 0; table.msa.specified = true; }
        else if (k == "--scoza-table" && has) scoza_table_path = argv[++a];
        else if (k == "--fmsa-nodes" && has) { table.fmsa.nodes = std::atoi(argv[++a]); table.fmsa.specified = true; }
        else if (k == "--fmsa-hermite") fmsa_hermite = true;
        else if (k == "--fmsa-direct") fmsa_direct = true;
        else if (k == "--fmsa-clamp" && has) { table.fmsa.face_clamp = std::atoi(argv[++a]) != 0; table.fmsa.specified = true; }
        else if (k == "--fmsa-box-eta" && has) { table.fmsa.box_eta = std::atof(argv[++a]); table.fmsa.specified = true; }
        else if (k == "--fmsa-box-legacy") { table.fmsa.legacy_box = true; table.fmsa.specified = true; }
        else if (k == "--fmsa-onefluid" && has) fmsa_onefluid = argv[++a];
        else if (k == "--dump-ftail" && has) dump_ftail = std::atoi(argv[++a]);
        else if (k == "--klocal")           kernel_local = true;
        else if (k == "--fmt-weights" && has) { fmt_weights_opt = argv[++a]; fmt_weights_given = true; }
        else if (k == "--weights" && has) weights_opt = argv[++a];
        else if (k == "--fmt-cubic" && has)   fmt_cubic_opt = argv[++a];
        else if (k == "--wda-weights" && has) { wda_weights_opt = argv[++a]; wda_weights_given = true; }
        else if (k == "--hs" && has)        hs  = model_cli_integer(argv[++a], "--hs");
        else if (k == "--dcf" && has)       dcf = model_cli_integer(argv[++a], "--dcf");
        else if (k == "--wda-shape" && has) {
            wda_shape = argv[++a];
            if (wda_shape != "potential" && wda_shape != "delta"
                && wda_shape != "sphere" && wda_shape != "stretched"
                && wda_shape != "packing")
                throw std::runtime_error("mof: --wda-shape needs potential, delta, sphere, stretched or packing");
        }
        else if (k == "--wda-coeff" && has) {
            wda_coeff = argv[++a];
            if (wda_coeff != "published" && wda_coeff != "fmsa")
                throw std::runtime_error("mof: --wda-coeff needs published or fmsa");
        }
        else if (k == "--check-selectors") check_selectors = true;
        else if (k == "--avg")
            throw std::runtime_error(
                "mof: `--avg` no longer exists; one integer cannot carry three axes. Write "
                "instead: --avg 0 -> --wda-shape potential; 1 -> --wda-shape delta; 2 or omitted "
                "-> --wda-shape sphere --wda-radius 0.5 (written out: omitting both gives 1.0 d since 2026-10-06); 3 -> --wda-shape sphere "
                "--wda-radius 1.0; 4 -> --wda-shape packing; 5 -> --wda-shape packing --wda-coeff "
                "fmsa; 6 -> --wda-shape stretched --wda-stretched-sigma S --wda-stretched-p P. "
                "Every one produces the numbers it produced before -- see WEIGHTSPEC.md.");
        else if (k == "--bulk" && has)      bulk = model_cli_integer(argv[++a], "--bulk");
        else if (k == "--closure" && has)   oz_closure = model_cli_integer(argv[++a], "--closure");
        else if (k == "--oz-rc" && has)     oz_rc = std::atof(argv[++a]);
        else if (k == "--oz-grid" && has)   oz_grid = std::atoi(argv[++a]);
        else if (k == "--oz-box" && has)    oz_box = std::atof(argv[++a]);
        else if (k == "--oz-method" && has) {
            oz_method = argv[++a];
            if (oz_method != "picard" && oz_method != "newton")
                throw std::runtime_error("mof: --oz-method takes picard or newton, not '" + oz_method + "'");
        }
        else if (k == "--wda-radius" && has) wda_radius = model_cli_radius(argv[++a]);
        else if (k == "--rda-ref" && has)    rda_ref = std::atof(argv[++a]);
        else if (k == "--rda-scale" && has)  rda_scale = std::atof(argv[++a]);
        else if (k == "--rda-add" && has)    rda_add = std::atof(argv[++a]);
        else if (k == "--rda-add-vec" && has) rda_add_vec = argv[++a];
        else if (k == "--rda-mayer") rda_mayer = true;
        else if (k == "--rda-mayer-selftest") { rda_mayer = true; rda_mayer_selftest = true; }
        else if (k == "--rda-mayer-first") { rda_mayer = true; rda_mayer_first = true; }
        else if (k == "--rda-mayer-core") { rda_mayer = true; rda_mayer_region = 1; }
        else if (k == "--rda-mayer-shell") { rda_mayer = true; rda_mayer_region = 2; }
        else if (k == "--rda-tdiff") rda_tdiff = true;
        else if (k == "--rda-tdiff-selftest") { rda_tdiff = true; rda_tdiff_selftest = true; }
        else if (k == "--rda-tdiff-first") { rda_tdiff = true; rda_tdiff_first = true; }
        else if (k == "--rda-rule" && has)   rda_rule = argv[++a];
        else if (k == "--rda-form" && has)   rda_form = argv[++a];
        else if (k == "--rda-sumrule")       rda_rule = "E";            // the first spelling of --rda-rule E
        else if ((k == "--rda-pore" || k == "--rda-ref-vec" || k == "--rda-span-lo" || k == "--rda-span-hi"
                  || k == "--mu-shift") && has) {
            std::vector<double>& dst = k == "--rda-pore" ? rda_pore : k == "--rda-ref-vec" ? rda_ref_vec
                                     : k == "--mu-shift" ? mu_shift
                                     : k == "--rda-span-lo" ? rda_span_lo : rda_span_hi;
            std::string t = argv[++a]; std::size_t p0 = 0;
            const bool strict = (k == "--mu-shift");
            while (p0 <= t.size()) {
                const std::size_t p1 = t.find(',', p0);
                const std::string item = t.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0);
                if (strict) {
                    // --mu-shift moves the solved equation itself, so a mistyped component must not silently
                    // become 0 (std::atof): the whole component must parse to a finite number (cDFT_checks 2026-11-30).
                    char* end = nullptr;
                    const double v = item.empty() ? 0.0 : std::strtod(item.c_str(), &end);
                    if (item.empty() || end != item.c_str() + item.size() || !std::isfinite(v))
                        throw std::invalid_argument("mof: --mu-shift component '" + item + "' in '" + t
                                                    + "' is not a finite number");
                    dst.push_back(v);
                } else {
                    dst.push_back(std::atof(item.c_str()));
                }
                if (p1 == std::string::npos) break;
                p0 = p1 + 1;
            }
        }
        else if (k == "--rda-secant")
            throw std::invalid_argument("mof: --rda-secant lo hi was the single-species spelling and is gone; write "
                                        "--rda-rule span --rda-span-lo <..> --rda-span-hi <..> (one density per species)");
        else if (k == "--wda-stretched-sigma" && has) wda_stretched_sigma = std::atof(argv[++a]);
        else if (k == "--wda-stretched-p" && has)     wda_stretched_p = std::atof(argv[++a]);
        else if (k == "--wda-eta" && has)   { table.ladder.eta_max = std::atof(argv[++a]); table.ladder_specified = true; }
        else if (k == "--wda-nodes" && has) { table.ladder.n_up = std::atoi(argv[++a]); table.ladder_specified = true; }
        else if (k == "--wda-blend" && has) {
            // How the ladder's kernels are blended in rhobar.  The default (Hermite)
            // is C1, so the kernel's SECOND density derivative jumps at every node --
            // which the hkWDA-8 response at a density far from rho_b reads directly.
            // Spline is C2.  Offered, not defaulted: every existing number was computed
            // with Hermite.
            // ⚠ P1b measured that second derivative "wrong by ~2x on an 8-node ladder"
            // with the THREE-point slopes this ladder had until 2026-09-18.  The slopes
            // are five-point now and the interpolant went from h^2 to h^4, so that
            // factor is stale -- it has not been re-measured, and it is quoted here only
            // as the reason the choice exists.
            const std::string s = argv[++a];
            if (s == "linear")       table.ladder.blend = cdft::WdaBlend::kLinear;
            else if (s == "hermite") table.ladder.blend = cdft::WdaBlend::kHermite;
            else if (s == "spline")  table.ladder.blend = cdft::WdaBlend::kSpline;
            else throw std::runtime_error(
                "mof: --wda-blend must be linear, hermite or spline (got \"" + s + "\").");
            table.ladder_specified = true;
        }
        else if (k == "--wda-low" && has)   { table.ladder.n_down = std::atoi(argv[++a]); table.ladder_specified = true; }
        else if (k == "--wda-passes" && has) wda_passes = std::atoi(argv[++a]);
        else if (k == "--wda-scout" && has) wda_scout = std::atoi(argv[++a]);
        else if (k == "--wda-ray" && has)   { table.ladder.follow_path = std::atoi(argv[++a]) != 0; table.ladder_specified = true; }
        else if (k == "--wda-tensor" && has) { table.ladder.tensor = std::atoi(argv[++a]) != 0; table.ladder_specified = true; }
        // --mwda-* is the spelling before the rungs were renamed to the cell-average
        // RDA (2026-09-15); archived drivers use it, so it stays readable.
        else if ((k == "--cell-window" || k == "--mwda-window") && has) cell_window = std::atof(argv[++a]);
        else if ((k == "--cell-window-nodes" || k == "--mwda-window-nodes") && has)
            cell_window_nodes = std::atoi(argv[++a]);
        else if ((k == "--cell-inner" || k == "--mwda-inner") && has) cell_inner = std::atof(argv[++a]);
        else if ((k == "--cell-passes" || k == "--mwda-passes") && has) cell_passes = std::atoi(argv[++a]);
        else if (k == "--cell-exact" || k == "--mwda-exact") set_kernel_mode(cdft::TableSpec::Kernel::kCellExact, k);
        // --tail-retune is the DEFAULT since 2026-09-15; the flag is still accepted
        // so that archived command lines keep parsing, and --no-tail-retune is the
        // way back to the old behaviour.
        else if (k == "--tail-retune") tail_retune = true;
        else if (k == "--no-tail-retune") tail_retune = false;
        else if (k == "--table-check") table_check = true;
        else if (k == "--no-table-check") table_check = false;
        else if (k == "--wda-conv" && has)  wda_conv = std::atof(argv[++a]);
        else if (k == "--solver" && has)    solver_name = argv[++a];
        else if (k == "--minres")           want_minres = true;
        else if (k == "--inner" && has)     inner_override = std::atoi(argv[++a]);
        else if (k == "--arclength" && has)   arclength_ds = std::atof(argv[++a]);
        else if (k == "--arclength-ref" && has) arclen_A = argv[++a];
        else if (k == "--arclength-dir" && has) arclen_d = argv[++a];
        else if (k == "--arclength-t" && has) arclen_t = std::atof(argv[++a]);
        else if (k == "--forcing" && has) forcing = std::atof(argv[++a]);
        else if (k == "--check-hessian") {
            check_hessian = (has && argv[a + 1][0] != '-') ? std::atof(argv[++a]) : 1e-5;
        }
        else if (k == "--check-gradient") {
            check_gradient = (has && argv[a + 1][0] != '-') ? std::atof(argv[++a]) : 1e-4;
        }
        else if (k == "--check-seed" && has) check_seed = std::strtoul(argv[++a], nullptr, 10);
        else if (k == "--curv-dir" && has) curv_dir = argv[++a];
        else if (k == "--curv-lanczos" && has) curv_lanczos = std::atoi(argv[++a]);
        else if (k == "--curv-steps" && has) curv_steps = std::atoi(argv[++a]);
        else if (k == "--curv-free") curv_free = true;
        else if (k == "--curv-save" && has) curv_save = argv[++a];
        else if (k == "--arclength-prev" && has) arclen_prev = argv[++a];
        else if (k == "--arclength-t-prev" && has)
            arclen_t_prev = std::atof(argv[++a]);
        else if (k == "--dump-model" && has) dump_model = argv[++a];
        else if (k == "--init-dense" && has) init_dense = std::atof(argv[++a]);
        else if (k == "--separable") set_kernel_mode(cdft::TableSpec::Kernel::kSeparable, k);
        else if (k == "--wdafinite")  set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k);
        else if (k == "--wdafinite-eps" && has) { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); table.finite.eps = std::atof(argv[++a]); }
        else if (k == "--wdafinite-percell") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); table.finite.per_cell = true; }
        else if (k == "--msa-theta-nodes" && has) { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); table.finite.msa_theta_nodes = std::atoi(argv[++a]); msa_theta_nodes_asked = true; }
        else if (k == "--wdaca") want_ca = true;
        else if (k == "--wdaca-tables") { want_ca = true; want_ca_tables = true; }
        else if (k == "--matrix-weight") {
            if (!has || std::strlen(argv[a + 1]) == 0 || std::strncmp(argv[a + 1], "--", 2) == 0)
                throw std::runtime_error("mof: --matrix-weight needs a non-empty path");
            want_ca = true;
            matrix_weight = argv[++a];
        }
        else if (k == "--wdafinite-channels") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); table.finite.basis = cdft::TableSpec::FiniteRank::Basis::kChannels; finite_channels_asked = true; }   // the default, named
        else if (k == "--wdafinite-keys") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); table.finite.basis = cdft::TableSpec::FiniteRank::Basis::kKeys; finite_keys_asked = true; }
        else if (k == "--wdaexact") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; }
        else if (k == "--wdaexact-ray") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_ray = true; }
        else if (k == "--ray-nodes-fixed") ray_nodes_fixed = true;
        else if (k == "--wdaexact-n0min") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_n0min = true; }
        else if (k == "--wdaexact-scc") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_scc = true; }
        else if (k == "--wdaexact-snn") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_snn = true; }
        else if (k == "--wdaexact-spinodal") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_spin = true; }
        else if (k == "--refree" && has) {
            // the kernel mode is set after the loop: finite rank, or the ladder with --wdaexact-ladder (hkWDAfe-N)
            refree_shape = argv[++a];
            // user 2026-11-29 (NAMING.md §10): the Mayer-family common projection is `mayer` (kWDAfe_*_Smayer); `sstar`,
            // its spelling before that date, stays an alias so archived command lines still run; internally it is "sstar"
            if (refree_shape == "mayer") refree_shape = "sstar";
            if (refree_shape != "sstar" && refree_shape != "mayer01" && refree_shape != "ww")
                throw std::runtime_error("mof: --refree takes mayer|mayer01|ww (S_mayer / the 0-1 Mayer pair / w * w; sstar "
                                         "= mayer, the archived spelling; names in NAMING.md §10), not '" + refree_shape + "'");
        }
        else if ((k == "--fewda2-R" || k == "--fewda2-b") && has) {
            std::vector<double>& v = k == "--fewda2-R" ? fewda2_R : fewda2_b;
            v.clear();
            std::stringstream ss(argv[++a]);
            for (std::string item; std::getline(ss, item, ',');) v.push_back(std::stod(item));
        }
        else if (k == "--fewda2-kappa-cell") fewda2_kcell = true;
        else if (k == "--refree-bulk-n0min") refree_bulk_n0min = true;
        else if (k == "--refree-projection") refree_projection = true;
        else if (k == "--wdaexact-ladder") { want_exact = true; want_exact_ladder = true; want_exact_n0min = true; }
        else if (k == "--fewda-S") fewda_S = true;
        else if ((k == "--fewda-S-template" || k == "--fewda-S-band" || k == "--fewda-S-kappa-R") && has) {
            std::vector<double>& v = k == "--fewda-S-template" ? fewda_S_template
                                   : k == "--fewda-S-band"     ? fewda_S_band : fewda_S_kappaR;
            v.clear();
            std::stringstream ss(argv[++a]);
            for (std::string item; std::getline(ss, item, ',');) v.push_back(std::stod(item));
        }
        else if (k == "--wdaexact-gauge") { set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; want_exact_gauge = true; }
        else if (k == "--wdaexact-n0min-eta" && has) {
            // the fit domain of whichever projection bulk is asked for (N0-min unless --wdaexact-scc)
            set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, k); want_exact = true; n0min_eta_given = true; n0min_eta = std::atof(argv[++a]);
        }
        else if (k == "--tol" && has) tol_override = std::atof(argv[++a]);
        else if (k == "--sep-nodes" && has) table.separable.nodes = std::atoi(argv[++a]);
        else if (k == "--sep-top" && has)   table.separable.top = std::atof(argv[++a]);
        else if (k == "--kernel-cache" && has) kernel_cache = argv[++a];
        else if (k == "--load-ladder" && has) load_ladder = argv[++a];
        else if (k == "--save-ladder" && has) save_ladder = argv[++a];
        else if (k == "--load-rho" && has)  load_rho = argv[++a];
        else if (k == "--save-rho" && has)  save_rho = argv[++a];
        else if (k == "--test-particle" && has) test_particle = std::atoi(argv[++a]);
        else if (k == "--tp-rdf" && has)    tp_rdf = argv[++a];
        else if (k == "--fixed-n" && has) {
            fixed_n.clear();
            // One value per species, comma separated.  A value of `free` or `-`
            // leaves that species grand-canonical; see SolveOptions::fixed_n for
            // why a mixture's existence question wants exactly that.
            //
            // ⚠ Parsed EXPLICITLY rather than through atof, which returns 0.0 for
            // anything it cannot read -- so `8O` for `80` would have become a
            // silently FREE species rather than an error.  A sentinel that a typo
            // can land on by accident is not a sentinel.
            std::string v = argv[++a];
            std::size_t p0 = 0;
            while (p0 <= v.size()) {
                const std::size_t c = v.find(',', p0);
                const std::string tok = v.substr(p0, c - p0);
                if (tok == "free" || tok == "-") {
                    fixed_n.push_back(-1.0);
                } else {
                    const char* b = tok.c_str();
                    char* end = nullptr;
                    const double val = std::strtod(b, &end);
                    if (end == b || *end != '\0')
                        throw std::runtime_error(
                            "mof: --fixed-n: \"" + tok + "\" is neither a number nor `free`/`-`.");
                    fixed_n.push_back(val);
                }
                if (c == std::string::npos) break;
                p0 = c + 1;
            }
        }
        else if (k == "--escape" && has) escape = std::atoi(argv[++a]);
        else if (k == "--curv-scan") { curv_scan = true; want_curvature = true; }
        else if (k == "--curvature") want_curvature = true;
        else if (k == "--n3-wall" && a + 2 < argc) {
            n3_wall_t = std::atof(argv[++a]);
            n3_wall_k = std::atof(argv[++a]);
        }
        else if (k == "--fmt-n3-cap" && has) {
            // strict: a value that is not a number, or is negative, must not read as "off"
            char* end = nullptr;
            const char* v = argv[++a];
            fmt_n3_cap = std::strtod(v, &end);
            if (end == v || *end != '\0' || !(fmt_n3_cap == 0.0 || (fmt_n3_cap > 0.0 && fmt_n3_cap < 1.0)))
                throw std::runtime_error(std::string("mof: --fmt-n3-cap takes 0 (off) or a number in (0, 1), not '")
                                         + v + "'");
        }
        else if (k == "--vext-cut" && has)  vext_cut = std::atof(argv[++a]);
        else if (k == "--impulse-response" && has) impulse_file = argv[++a];
        else if (k == "--uniform-rho" && has) {
            std::stringstream ss(argv[++a]);
            for (std::string item; std::getline(ss, item, ',');) uniform_rho.push_back(std::stod(item));
        }
        else if (k == "--vext" && has)      vext_path = argv[++a];
        else if (k == "--keep-odd-n")       keep_odd_n = true;
        else if (k == "--vext-sub" && has)  vext_sub = std::atoi(argv[++a]);
        else if (k == "--framework-cut" && has) fw_cut = std::atof(argv[++a]);
        else if (k == "--framework-tol" && has) { fw_tol = std::atof(argv[++a]);
                                                  if (fw_cut < 0.0) fw_cut = 0.0; }
        else { std::cerr << "unrecognised argument: " << k << "\n"; return 2; }
    }
    // Named, not numbered: the numbering is SolverKind's internal order and a
    // run that asked for "3" would silently follow it if a kind were inserted.
    if (finite_keys_asked && finite_channels_asked) {
        std::cerr << "mof: --wdafinite-keys and --wdafinite-channels ask for two different bases\n";
        return 2;
    }
    // --refree's kernel: the closed-form finite-rank tables, or with --wdaexact-ladder the ladder's (hkWDAfe-N, NAMING.md
    // section 10; set here, after every flag is read, so the order on the command line does not matter)
    if (!refree_shape.empty() && !want_exact_ladder) set_kernel_mode(cdft::TableSpec::Kernel::kFiniteRank, "--refree");
    // ── read-only views of `table`, under the names the code below has always used ──
    // `const` on purpose: TableSpec is the one place these are SET, and an assignment
    // further down would now be a compile error rather than a second source of truth.
    lad = cdft::ladder_spec(table.ladder);
    const int wda_ray = table.ladder.follow_path ? 1 : 0;
    const bool want_finite = table.kernel == cdft::TableSpec::Kernel::kFiniteRank;
    const bool want_separable = table.kernel == cdft::TableSpec::Kernel::kSeparable;
    const bool cell_exact = table.kernel == cdft::TableSpec::Kernel::kCellExact;
    const double finite_eps = table.finite.eps;
    [[maybe_unused]] const bool finite_keys = table.finite.basis == cdft::TableSpec::FiniteRank::Basis::kKeys;
    [[maybe_unused]] const int sep_nodes = table.separable.nodes;
    // NOT const: the requested top (0 = derive) is the start of the build procedure, which
    // sets it from the ladder and grows it between passes.  The request stays in table.
    double sep_top = table.separable.top;
    const std::string msa_table_cache = table.msa.cache_dir;
    [[maybe_unused]] const double msa_box_eta = table.msa.box_eta;
    [[maybe_unused]] const int msa_clamp = table.msa.face_clamp ? 1 : 0;
    [[maybe_unused]] const int fmsa_nodes = table.fmsa.nodes;
    [[maybe_unused]] const int fmsa_clamp = table.fmsa.face_clamp ? 1 : 0;
    [[maybe_unused]] const double fmsa_box_eta = table.fmsa.box_eta;
    [[maybe_unused]] const bool fmsa_box_legacy = table.fmsa.legacy_box;
    cdft::SolverKind solver_kind = cdft::SolverKind::kNewton;
    if      (solver_name == "newton")   solver_kind = cdft::SolverKind::kNewton;
    else if (solver_name == "cg")       solver_kind = cdft::SolverKind::kConjugateGradient;
    else if (solver_name == "fire")     solver_kind = cdft::SolverKind::kFire;
    else if (solver_name == "anderson") solver_kind = cdft::SolverKind::kAnderson;
    else if (solver_name == "picard")   solver_kind = cdft::SolverKind::kPicard;
    else {
        std::cerr << "--solver must be newton, cg, fire, anderson or picard "
                     "(got \"" << solver_name << "\").\n";
        return 2;
    }

    try {
        cdft::MofInput in = framework_path.empty()
                          ? cdft::read_mof_input(path)
                          : cdft::read_mof_input(path, framework_path);
        // The command line overrides the file; the file overrides the defaults.
        // The deck has no table keys, so the TableSpec is entirely the command line's.
        in.model.table = table;
        if (fw_cut >= 0.0)   in.framework.cutoff = fw_cut;
        if (fw_tol > 0.0)    in.framework.tolerance = fw_tol;
        if (r_cut > 0.0)     in.fluid.cutoff = r_cut;
        if (vext_cut > 0.0)  in.model.beta_v_cut = vext_cut;
        if (eos >= 0)        in.model.eos = eos;
        if (route >= 0)      in.model.eos_route = route;
        if (hs >= 0)         in.model.hs_functional = hs;
        if (dcf >= 0)        in.model.dcf_model = dcf;
        // ⭐ AXIS 5 (species coupling), wired here for the same reason as in slit: `--matrix-weight`
        //    used to set only the app's local TailWeight, leaving the spec saying "sphere" -- and a
        //    sphere has a radius, so the radius-from-spec line below would hand one to a weight that
        //    cannot honour it.  It goes FIRST so a `--wda-radius` given alongside is refused by the
        //    shape check rather than silently landing somewhere.
        if (!matrix_weight.empty()) {
            in.model.weight.shape       = cdft::WeightSpec::Shape::kPacking;
            in.model.weight.coupling    = cdft::WeightSpec::Coupling::kMatrix;
            in.model.weight.matrix_file = matrix_weight;
            in.model.weight.specified   = true;
        }
        if (!wda_shape.empty()) {
            if      (wda_shape == "potential") in.model.weight.shape = cdft::WeightSpec::Shape::kPotential;
            else if (wda_shape == "delta")     in.model.weight.shape = cdft::WeightSpec::Shape::kDelta;
            else if (wda_shape == "sphere")    in.model.weight.shape = cdft::WeightSpec::Shape::kSphere;
            else if (wda_shape == "stretched") in.model.weight.shape = cdft::WeightSpec::Shape::kStretchedExp;
            else if (wda_shape == "packing")   in.model.weight.shape = cdft::WeightSpec::Shape::kPacking;
            else
                throw std::runtime_error(
                    "mof: --wda-shape " + wda_shape + " names no shape (potential, delta, sphere, "
                    "stretched, packing).");
            in.model.weight.specified = true;
        }
        if (wda_radius > 0.0) {
            // ⭐ The radius is a parameter of the SPHERE.  Asking for one on another shape is an
            //    error here rather than a no-op discovered afterwards: until 2026-09-22 it was
            //    accepted, silently ignored, and announced as an override, so a radius sweep could
            //    be run and logged without having happened.  Measured on the pre-change baseline:
            //    the packing weight is bit-identical across radii on every state and rung tested.
            if (in.model.weight.shape != cdft::WeightSpec::Shape::kSphere)
                throw std::runtime_error(
                    "mof: --wda-radius with --wda-shape " + wda_shape + ". The radius is a "
                    "parameter of the SPHERE and that shape has none -- its width comes from its "
                    "own parameters (the density, for packing; sigma and p, for stretched).");
            in.model.weight.sphere_radius_scale = wda_radius;
            in.model.weight.specified = true;
        }
        if (!wda_coeff.empty()) {
            if (in.model.weight.shape != cdft::WeightSpec::Shape::kPacking)
                throw std::runtime_error(
                    "mof: --wda-coeff with --wda-shape " + wda_shape + ". Only the packing weight "
                    "has a coefficient source to choose.");
            if      (wda_coeff == "published") in.model.weight.coefficients = cdft::WeightSpec::Coefficients::kPublished;
            else if (wda_coeff == "fmsa")      in.model.weight.coefficients = cdft::WeightSpec::Coefficients::kFmsaExact;
            else
                throw std::runtime_error(
                    "mof: --wda-coeff " + wda_coeff + " names no source (published, fmsa).");
            in.model.weight.specified = true;
        }
        // The stretched shape's two parameters live on the spec as well, so that everything which
        // asks "what weight is this run using" gets one answer from one place.
        in.model.weight.stretch_sigma = wda_stretched_sigma;
        in.model.weight.stretch_p     = wda_stretched_p;
        // ⚠⚠ THE SPEC IS THE AUTHORITY FOR THE RADIUS, NOT THE COMMAND LINE.
        //    Without this the radius reached the Functional only when --wda-radius was typed, so a
        //    radius that came from the INPUT FILE was silently dropped -- and the run used 0.5
        //    whatever the file said.  Measured before the fix: a file carrying `Weight_radius 0.75`
        //    produced betaOmega -280.4688152950, which is the 0.5 answer; the 0.75 answer is
        //    -280.7142152938.  That is a NEW silent no-op, introduced by adding the file field, and
        //    it is exactly the class of defect this whole split exists to remove -- a flag that is
        //    accepted, reported, and does nothing.
        //    Applying it for the default 0.5 as well costs nothing: smooth() dispatches the two
        //    fixed radii to the entry points they always used, so every pre-existing run keeps its
        //    code path (verified across the 3D baseline).
        if (!(wda_radius > 0.0) && in.model.weight.has_radius())
            wda_radius = in.model.weight.sphere_radius_scale;
        if (bulk >= 0)       in.model.bulk_model = bulk;
        if (oz_closure >= 0) in.model.oz_closure = oz_closure;
        if (check_selectors) {
            // Audit the effective file + command-line selection before building
            // a model or allocating a 3D grid. This checks selector consistency;
            // optional adapter availability remains a construction question.
            in.model.fmt_flavour();
            const auto form = in.model.fmt_form();
            const auto mounted = in.model.bulk_kind();
            const auto rung = in.model.tail_treatment();
            std::printf("SELECTORS eos=%d route=%d hs=%d hsform=%d dcf=%d "
                        "bulk=%d closure=%d weight_specified=%d shape=%d coeff=%d "
                        "radius=%.17g beta_v_cut=%.17g mount=%d fmt_form=%d rung=%s\n",
                        in.model.eos, in.model.eos_route, in.model.hs_functional,
                        in.model.hs_form, in.model.dcf_model, in.model.bulk_model,
                        in.model.oz_closure, int(in.model.weight.specified),
                        int(in.model.weight.shape), int(in.model.weight.coefficients),
                        in.model.weight.sphere_radius_scale, in.model.beta_v_cut,
                        int(mounted), int(form), cdft::name(rung));
            return 0;
        }
        const cdft::MofAtomSum V = cdft::make_mof_potential(in, in.framework.tolerance);
        if (!dump_model.empty()) {
            // ── the system, flattened, for a NON-C++ consumer ─────────────
            //
            // Written so that LAMMPS_GCMC does not need a second reader for
            // this format.  A Python parser of its own would be a second
            // opinion about what the file says, and the two would drift
            // silently -- the failure being that the simulation and the DFT
            // describe DIFFERENT solids while both look fine.  The reference
            // is only worth having if it is provably the same system, so it
            // comes from the same reader the solve uses.
            //
            // Epsilons go out in KELVIN, as the input file has them, because
            // FrameworkSpec stores beta*eps and multiplying it back by T here
            // keeps the temperature in exactly one place.
            std::FILE* f = std::fopen(dump_model.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + dump_model);
            const double T = in.fluid.temperature;
            std::fprintf(f, "# cDFT_engine model dump -- `mof --dump-model`\n"
                            "# read by cpp/LAMMPS_GCMC; do not hand-edit\n"
                            "format 2\nsource %s\n", path.c_str());
            std::fprintf(f, "cell %.17g %.17g %.17g\n",
                         in.grid.cell.x, in.grid.cell.y, in.grid.cell.z);
            std::fprintf(f, "angles %.17g %.17g %.17g\n",
                         in.grid.angles.x, in.grid.angles.y, in.grid.angles.z);
            std::fprintf(f, "temperature %.17g\n", T);
            std::fprintf(f, "framework_cutoff %.17g\n", in.framework.cutoff);
            std::fprintf(f, "fluid_cutoff %.17g\n", in.fluid.cutoff);
            for (int i = 0; i < in.fluid.n_species(); ++i)
                std::fprintf(f, "species %d %.17g %.17g %.17g\n", i,
                             in.fluid.sigma[static_cast<std::size_t>(i)],
                             in.fluid.epsilon_K[static_cast<std::size_t>(i)],
                             in.fluid.rho_bulk[static_cast<std::size_t>(i)]);
            // ...and the DISTINCT types those indices point into.  The file's
            // count is not the type count: 424 declarations collapse to 4.
            for (std::size_t t = 0; t < V.types().size(); ++t)
                std::fprintf(f, "type %zu %.17g %.17g\n", t,
                             V.types()[t].sigma, V.types()[t].beta_eps * T);
            // The resolved dump must retain gas-gas overrides as well as the
            // framework parameters. Otherwise a downstream simulator silently
            // falls back to mixing even though the input requests a different pair.
            for (const auto& pair : in.fluid.pair_override) {
                const double sigma = pair.has_sigma ? pair.sigma :
                    0.5 * (in.fluid.sigma[static_cast<std::size_t>(pair.i)] +
                           in.fluid.sigma[static_cast<std::size_t>(pair.j)]);
                std::fprintf(f, "pair %d %d %.17g %.17g\n",
                             pair.i, pair.j, pair.epsilon_K, sigma);
            }
            // The RESOLVED type index, taken from the potential itself.
            //
            // FrameworkSpec::atom_type_id holds the file's own `ID` column,
            // which is a type REFERENCE despite its name, and which the
            // prototype's format lets repeat (the archived input.dat declares
            // 424 types for 424 atoms, all of them one of four).  Resolving it
            // a second time outside MofAtomSum is exactly the trap this dump
            // exists to remove, so the indices come from `V.type_of`, which is
            // the mapping the solve itself uses.
            for (int a = 0; a < in.framework.n_atoms(); ++a) {
                const std::size_t sa = static_cast<std::size_t>(a);
                std::fprintf(f, "atom %d %.17g %.17g %.17g\n", V.type_of(a),
                             in.framework.atom_position[sa].x,
                             in.framework.atom_position[sa].y,
                             in.framework.atom_position[sa].z);
            }
            std::fclose(f);
            std::printf("%s -> %s (%d atoms, %d types, %d species)\n",
                        path.c_str(), dump_model.c_str(), in.framework.n_atoms(),
                        static_cast<int>(V.types().size()), in.fluid.n_species());
            return 0;
        }
        const int ns = in.fluid.n_species();

        // Diff_EOS is live in the prototype, so hardcoding a flavour here would
        // silently contradict a file that asks for the other one.
        const cdft::FmtFlavour flavour = in.model.fmt_flavour();
        if (!weights_opt.empty()) {
            if (weights_opt != "fourier" && weights_opt != "cell")
                throw std::runtime_error("mof: --weights takes fourier or cell, not '" + weights_opt + "'");
            if (!fmt_weights_given) fmt_weights_opt = weights_opt;
            if (!wda_weights_given) wda_weights_opt = weights_opt;
        }
        if (!weights_opt.empty())
            std::printf("  weights   --weights %s -> FMT %s%s, tail sphere %s%s\n", weights_opt.c_str(),
                        fmt_weights_opt.c_str(), fmt_weights_given ? " (--fmt-weights wins)" : "",
                        wda_weights_opt.c_str(), wda_weights_given ? " (--wda-weights wins)" : "");
        if (fmt_weights_opt != "fourier" && fmt_weights_opt != "cell")
            throw std::runtime_error("mof: --fmt-weights takes fourier or cell, not '" + fmt_weights_opt + "'");
        if (wda_weights_opt != "fourier" && wda_weights_opt != "cell")
            throw std::runtime_error("mof: --wda-weights takes fourier or cell, not '" + wda_weights_opt + "'");
        if (fmt_cubic_opt != "standard" && fmt_cubic_opt != "rslt")
            throw std::runtime_error("mof: --fmt-cubic takes standard or rslt, not '" + fmt_cubic_opt + "'");
        const cdft::FmtQuadrature fmt_quad = fmt_weights_opt == "cell" ? cdft::FmtQuadrature::kCellIntegrated
                                                                       : cdft::FmtQuadrature::kFourier;
        const cdft::FmtCubic fmt_cubic = fmt_cubic_opt == "rslt" ? cdft::FmtCubic::kRslt
                                                                 : cdft::FmtCubic::kStandard;
        const char* flavour_name = flavour == cdft::FmtFlavour::kWB1 ? "White-Bear I"
                                 : flavour == cdft::FmtFlavour::kWB2 ? "White-Bear II"
                                                                     : "Rosenfeld";
        const cdft::TailTreatment rung_pre = in.model.tail_treatment();
        // the header names the rung that will RUN, not the one the selectors chose: --wdaca and --wdaexact
        // both override it, and a header that said otherwise would describe a different calculation
        const bool want_fewda2 = !fewda2_R.empty() || !fewda2_b.empty() || fewda2_kcell || fewda_S;
        const char* rung_name = want_fewda2 ? cdft::name(cdft::TailTreatment::kModelWtd2_Pot_dRho_ResMf)
                              : want_ca ? cdft::name(cdft::TailTreatment::kRayWtd_NoKernel_NoQuad)
                              : !refree_shape.empty() ? cdft::name(cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet)
                              : want_exact ? cdft::name(cdft::TailTreatment::kCompressSmth_ModelAllRho_dSmthSet)
                                           : cdft::name(rung_pre);

        // The file's own count, unless overridden.  Rounded UP to even unless
        // --keep-odd-n.  The rounding used to be a requirement (Grid3D refused an
        // odd nz); it no longer is -- an odd count has no Nyquist plane at all,
        // see src/grid.cpp -- but it stays the default so that no existing grid
        // moves.  The spacing follows from the count, so it is no longer dL.
        int n[3];
        for (int d = 0; d < 3; ++d) {
            n[d] = n_override > 0 ? n_override : in.grid.suggested_n(d);
            if (n[d] % 2 && !keep_odd_n) ++n[d];
        }
        const cdft::Grid3D g(n[0], n[1], n[2],
                             in.grid.cell.x / n[0], in.grid.cell.y / n[1], in.grid.cell.z / n[2]);

        std::vector<double> beta_eps(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i)
            beta_eps[static_cast<std::size_t>(i)] =
                in.fluid.epsilon_K[static_cast<std::size_t>(i)] / in.fluid.temperature;
        // The FLUID-FLUID cutoff is a different quantity from the FRAMEWORK
        // one, and conflating them is easy: with the framework cutoff switched
        // off (0), taking the fluid cutoff from the same field makes it 0 too,
        // which is not "no cutoff" but "no interaction".
        //
        // Default it to half the box.  That is not a circularity requirement --
        // test_fft3d G-7 shows the FFT convolution is the correct periodic image
        // sum at ANY r_cut -- but past L/2 the fluid starts interacting with its
        // own images, which is a modelling choice and not one to make silently.
        const double half_box = 0.5 * std::min({in.grid.cell.x, in.grid.cell.y, in.grid.cell.z});
        r_cut = (in.fluid.cutoff > 0.0) ? in.fluid.cutoff : half_box;
        // 50 rather than the engine's 200 -- measured in test_mof3d H-5 to give
        // a bit-identical answer in a quarter of the Newton iterations.
        vext_cut = (in.model.beta_v_cut > 0.0) ? in.model.beta_v_cut : 50.0;

        // LjOutMsaTail mixes by Lorentz-Berthelot with no per-pair override, so
        // a file that asks for one would be solved as a DIFFERENT system with
        // nothing said.  Epsilon overrides are perfectly meaningful physics --
        // they are just not wired through this model yet -- so this is a gap,
        // named, rather than a silent substitution.
        // Read_Vext asks for a previously written external field to be reused.
        // 1 is the only nonzero value with a meaning; anything else is refused
        // rather than treated as "true", because the prototype's field was an
        // int and a 2 there would have meant something we do not implement.
        if (in.framework.read_vext != 0 && in.framework.read_vext != 1)
            throw std::runtime_error(
                "this file sets Read_Vext = " + std::to_string(in.framework.read_vext)
                + "; only 0 (compute the field) and 1 (cache it on disk) are defined.");
        const bool cache_vext = (in.framework.read_vext == 1) || !vext_path.empty();
        // ── Bulk_model selects the bulk model ───────────────────────────
        //
        // It used to be derived from EOS and DCF_model, which was exact while
        // there were two models and lossy even then -- see ModelSpec.
        // FMSA_YK_dp works directly in the file's units -- sigma in A, epsilon
        // and T in K, rhostar a total number density in A^-3 -- so nothing is
        // reduced on the way in.
        std::unique_ptr<cdft::LjOutMsaTail> lj;
        const cdft::BulkModel* model_p = nullptr;
#ifdef CDFT_HAVE_FMSA
        std::unique_ptr<cdft::FmsaBulkModel> fmsa;
        std::unique_ptr<cdft::FmsaOneFluidBulkModel> fmsa1f;
        std::unique_ptr<FMSA_YK_dp> fmsa_raw;
#endif
#ifdef CDFT_HAVE_MSA_EXACT
        std::unique_ptr<cdft::MsaExactBulkModel> msa_exact;
#endif
#ifdef CDFT_HAVE_OZ
        std::unique_ptr<cdft::OzBulkModel> oz;
#endif
#ifdef CDFT_HAVE_SCOZA
        std::unique_ptr<cdft::ScozaBulkModel> scoza_model;
#endif
        const cdft::TailTreatment rung = in.model.tail_treatment();
        if (rung == cdft::TailTreatment::kMfDeltaW_NoKernel_NoQuad)
            std::printf("  NOTE      Tail_average = 1 (kMfDeltaW_NoKernel_NoQuad): the purely "
                        "local tail is not damped at large k,\n"
                        "            so its uniform bulk is a SADDLE at typical "
                        "state points and the solve is\n"
                        "            expected to fail.  That failure is the "
                        "result -- it is what makes this a null test.\n");
        // ── the mount chain is NOT exhaustive over bulk_kind(), and says so ──
        //
        // `slit` had exactly this hole and closed it: kMsaExact was added to the
        // enum and to the config validator without a branch, and the fall-through
        // quietly resolved it to the LJ fluid, so a run asking for Bulk_model = 3
        // printed "named by Bulk_model" and solved something else.  The fix landed
        // in slit.cpp and NOT here -- verified 2026-09-01 by running
        // `mof --bulk 3`, which reported "mounted the engine's LJ/MSA fluid (named
        // by Bulk_model)" and gave the LJ answer to six digits.
        //
        // A silent wrong mount is the worst failure this app can have, so the
        // combinations it cannot serve are refused BY NAME rather than absorbed by
        // the else-branch.  kMsaExact and kOz are MOUNTED (below), kOz on bRDA only.
        const bool want_oz = in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kOz;
        const bool want_msa_exact =
            in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact;
        const bool want_scoza_fmsa =
            in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kScozaFmsa;
        const bool want_scoza_exact =
            in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kScozaMsaExact;
        if (!in.fluid.pair_override.empty() && !want_scoza_fmsa && !want_scoza_exact)
            throw std::runtime_error(
                "this file overrides gas-gas pair interactions (Special_case), but the "
                "selected bulk model has no per-pair slot.");
        if (!scoza_table_path.empty() && !want_scoza_fmsa && !want_scoza_exact)
            throw std::runtime_error("mof: --scoza-table needs --bulk 4 or --bulk 5");
        // A modifier of the FMSA mount, so on any other mount it would be read and
        // dropped -- and the run would then be the default one under a one-fluid name.
        if (!fmsa_onefluid.empty()
            && in.model.bulk_kind() != cdft::ModelSpec::BulkKind::kFmsa)
            throw std::runtime_error(
                "mof: --fmsa-onefluid needs the FMSA bulk model (Bulk_model = 1, or EOS = 0 with "
                "Bulk_model omitted). The MBWR route (EOS = 1) is one-fluid already, and the "
                "exact MSA has no pure-fluid table here.");
        if (want_scoza_fmsa || want_scoza_exact) {
#ifdef CDFT_HAVE_SCOZA
            if (scoza_table_path.empty())
                throw std::runtime_error("mof: --bulk 4/5 needs --scoza-table PATH");
            scoza_model = std::make_unique<cdft::ScozaBulkModel>(
                scoza_table_path, in.fluid.rho_bulk);
            if (scoza_model->is_fmsa() != want_scoza_fmsa)
                throw std::runtime_error("mof: SCOZA table's leg differs from --bulk");
            scoza_model->validate_fluid(in.fluid.sigma, in.fluid.epsilon_K,
                                        in.fluid.temperature);
            double eps12 = ns == 2
                ? std::sqrt(in.fluid.epsilon_K[0] * in.fluid.epsilon_K[1]) : 0.0;
            for (const auto& pair : in.fluid.pair_override) {
                if (ns != 2 || !((pair.i == 0 && pair.j == 1)
                                || (pair.i == 1 && pair.j == 0)))
                    throw std::runtime_error("mof: SCOZA supports only the binary 0-1 pair override");
                eps12 = pair.epsilon_K;
            }
            if (ns == 2)
                scoza_model->validate_cross_amplitude(eps12);
            std::printf("  model     %s from %s\n", scoza_model->leg_name(),
                        scoza_table_path.c_str());
            model_p = scoza_model.get();
#else
            throw std::runtime_error("mof: this build has no SCOZA_model adapter");
#endif
        } else if (want_oz) {
#if defined(CDFT_HAVE_OZ) && defined(CDFT_HAVE_FMSA)
            // Only bRDA at the reservoir: the kernel of one bulk solve.  Every other rung needs a
            // free energy or a kernel at another density, which this mount has not been tested on.
            if (rung != cdft::TailTreatment::kMfBulk_ModelBulk_dBulk)
                throw std::runtime_error(
                    std::string("mof: --bulk 2 serves only bRDA (--eos 2 --dcf 1), and this run's rung is ")
                    + cdft::name(rung) + ".");
            if (!rda_rule.empty() || rda_ref >= 0.0 || !rda_ref_vec.empty() || !rda_pore.empty()
                || !rda_span_lo.empty() || !rda_span_hi.empty() || rda_scale != 1.0 || rda_add != 0.0
                || !rda_add_vec.empty() || rda_mayer || rda_tdiff)
                throw std::runtime_error(
                    "mof: --bulk 2 serves only bRDA at the reservoir; an --rda-* kernel change is "
                    "not available on this mount.");
            // The cut is the Hamiltonian's and has no default: it has to be the truth's, and r_cut,
            // which holds the convolution, is a different number on the shipped deck.
            if (!(oz_rc > 0.0))
                throw std::runtime_error(
                    "mof: --bulk 2 needs --oz-rc, the cut of the truncated and shifted LJ the fluid carries.");
            if (oz_rc > r_cut)
                throw std::runtime_error(
                    "mof: --oz-rc is past the tail convolution's r_cut, which would truncate the potential a "
                    "second time.");
            // The hard spheres are FMSA's Barker-Henderson diameters, so that this mount and FMSA's
            // differ by the closure and by the potential, and not by the spheres.
            double rho_tot = 0.0;
            for (int i = 0; i < ns; ++i) rho_tot += in.fluid.rho_bulk[static_cast<std::size_t>(i)];
            Vector xfrac(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i)
                xfrac[static_cast<std::size_t>(i)] = in.fluid.rho_bulk[static_cast<std::size_t>(i)] / rho_tot;
            const FMSA_YK_dp bh(Vector(in.fluid.sigma.begin(), in.fluid.sigma.end()),
                                Vector(in.fluid.epsilon_K.begin(), in.fluid.epsilon_K.end()),
                                xfrac, rho_tot, in.fluid.temperature, 2, Vector{}, Vector{},
                                InputType::kLJ, Vector{}, FmtVersion::kWB1, false);
            ozs::OzSystem sys;
            sys.n_species = ns;
            sys.sigma.resize(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i)
                sys.sigma[static_cast<std::size_t>(i)] = bh.diag_r[static_cast<std::size_t>(i)];
            sys.rho = in.fluid.rho_bulk;
            const std::vector<double> sg_c = in.fluid.sigma, ek_c = in.fluid.epsilon_K;
            const double t_c = in.fluid.temperature, rc_c = oz_rc;
            // LJ, Lorentz-Berthelot, truncated and shifted: LAMMPS's `lj/cut` with `mix arithmetic shift yes`.
            sys.beta_u = [sg_c, ek_c, t_c, rc_c](int i, int j, double r) {
                if (r >= rc_c) return 0.0;
                const double s = 0.5 * (sg_c[static_cast<std::size_t>(i)] + sg_c[static_cast<std::size_t>(j)]);
                const double e = std::sqrt(ek_c[static_cast<std::size_t>(i)] * ek_c[static_cast<std::size_t>(j)]) / t_c;
                const auto lj = [s, e](double x) {
                    const double q = s / x, q6 = q * q * q * q * q * q;
                    return 4.0 * e * (q6 * q6 - q6);
                };
                return lj(r) - lj(rc_c);
            };
            if (in.model.oz_closure_index() == 3) sys.hs_flavour = flavour;
            ozs::OzOptions oo;
            // mixing and the iteration cap as slit's defaults, so one physical system gives one solve
            oo.n_r = oz_grid;
            oo.r_max = oz_box;
            oo.mixing = 0.6;
            oo.max_iterations = 40000;
            if (oz_method == "newton") oo.method = ozs::OzMethod::kNewtonKrylov;
            const int ci = in.model.oz_closure_index();
            const ozs::Closure cl = ci == 0 ? ozs::Closure::kPY
                                   : ci == 2 ? ozs::Closure::kMSA
                                   : ci == 3 ? ozs::Closure::kHNCB
                                             : ozs::Closure::kHNC;
            oz = std::make_unique<cdft::OzBulkModel>(sys, cl, 1.0, oo);
            const ozs::OzResult ozr = oz->solve_bulk();
            std::printf("  oz        %s (%s) -- %d iterations, residual %.2e, min g %+.2e%s; LJ cut and shifted at %.6g A, "
                        "grid %d to %.6g A\n", ozs::name(cl), ozs::name(oo.method), ozr.iterations, ozr.residual, ozr.min_g,
                        ozr.rejected.empty() ? "" : ("  " + ozr.rejected).c_str(), oz_rc, oz_grid, oz_box);
            if (!ozr.converged || !ozr.rejected.empty())
                throw std::runtime_error("mof: the OZ bulk solve did not produce a usable kernel.");
            for (int i = 0; i < ns; ++i)
                for (int j = i; j < ns; ++j)
                    std::printf("  oz        kernel integral [%d%d] = %.10g\n", i, j, oz->rda_kernel_integral(i, j));
            model_p = oz.get();
#else
            throw std::runtime_error(
                "mof: Bulk_model = 2 needs the OZ solver (FFTW) and the FMSA adapter for its diameters, "
                "and this binary was built without them.");
#endif
        } else if (in.model.needs_fmsa() || want_msa_exact) {
#ifdef CDFT_HAVE_FMSA
            double rho_tot = 0.0;
            for (int i = 0; i < ns; ++i) rho_tot += in.fluid.rho_bulk[static_cast<std::size_t>(i)];
            Vector xfrac(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i)
                xfrac[static_cast<std::size_t>(i)] =
                    in.fluid.rho_bulk[static_cast<std::size_t>(i)] / rho_tot;
            const FmtVersion fv = flavour == cdft::FmtFlavour::kWB1 ? FmtVersion::kWB1
                                : flavour == cdft::FmtFlavour::kWB2 ? FmtVersion::kWB2
                                                                    : FmtVersion::kRosenfeld;
            fmsa_raw = std::make_unique<FMSA_YK_dp>(
                Vector(in.fluid.sigma.begin(), in.fluid.sigma.end()),
                Vector(in.fluid.epsilon_K.begin(), in.fluid.epsilon_K.end()),
                xfrac, rho_tot, in.fluid.temperature, 2, Vector{}, Vector{},
                InputType::kLJ, Vector{}, fv, false);
            if (want_msa_exact) {
#ifdef CDFT_HAVE_MSA_EXACT
                // ── exact MSA on the SAME potential FMSA carries ──────────
                //
                // The point of putting both on one axis is that they differ by
                // THEORY -- Blum-Hoye's closed solution against FMSA's first
                // order -- and by nothing else.  So the tail is not rebuilt from
                // the 2YK constants; it is read off the FMSA object that was
                // just constructed, which makes the two identical by
                // construction rather than by a matching pair of literals.
                //
                // Two conventions have to be reconciled, and both are exact:
                //
                //   CONTACT.  FMSA's tail is measured from R_ij, and
                //   `FMSA_YK_dp::radii(i,j) = (d_i + d_j)/2` with d the BH
                //   diameters.  MsaExactBulkModel measures from
                //   (sigma_i + sigma_j)/2 and returns sigma_i as its own
                //   hs_diameter.  So passing the BH DIAMETERS as its `sigma`
                //   makes the two contact distances the same number, and makes
                //   the hard spheres the same spheres.  Passing the LJ sigma
                //   would silently move both.
                //
                //   RATE.  FMSA's z is PAIR-dependent (z_t / R_ij); Blum-Hoye's
                //   solution wants one z shared by every pair.  Both hold at once
                //   if the model carries one tail per (PAIR, t), each with a K
                //   matrix supported on that pair alone -- 3 x 2 = 6 tails for a
                //   binary.  The sum then reproduces the potential exactly rather
                //   than fitting it.  This is the same device slit.cpp uses for
                //   its single-Yukawa mount, for the same reason.
                //
                // beta is folded into K (and 1.0 passed) because FMSA's k_bare is
                // in energy units while the exact model's K is already beta*K.
                const double bta = fmsa_raw->beta;
                std::vector<double> dsig(static_cast<std::size_t>(ns));
                for (int i = 0; i < ns; ++i)
                    dsig[static_cast<std::size_t>(i)] = fmsa_raw->diag_r[static_cast<std::size_t>(i)];
                std::vector<double> zr;
                std::vector<std::vector<double>> Km;
                for (int a = 0; a < ns; ++a)
                    for (int b = a; b < ns; ++b)
                        for (int t = 0; t < fmsa_raw->n_tails; ++t) {
                            zr.push_back(fmsa_raw->z_matrices[static_cast<std::size_t>(t)](a, b));
                            std::vector<double> km(
                                static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns), 0.0);
                            const double kv =
                                bta * fmsa_raw->k_bare_matrices[static_cast<std::size_t>(t)](a, b);
                            km[static_cast<std::size_t>(a * ns + b)] = kv;
                            km[static_cast<std::size_t>(b * ns + a)] = kv;
                            Km.push_back(km);
                        }
                msa_exact = std::make_unique<cdft::MsaExactBulkModel>(
                    dsig, in.fluid.rho_bulk, zr, Km, 1.0);
                // A PORE, not a slit.  The shipped table is 9 nodes over a box
                // topping at 4 rho_b, sized against a slit's ~1.4x overshoot;
                // this profile overshoots by 6x, and outside the box the model
                // answers directly at ~2.4 ms per cell.  Measured at 9.9 bar:
                // 131584 of 140608 cells outside, 31 minutes per state point.
                // At (33, 32.0) nothing falls outside and the point takes 1.39 s,
                // with the loading reproduced to 7 digits -- so this is a speed
                // setting, not a physics one.  See set_table_resolution.
                msa_exact->set_table_resolution(33, 32.0);
                // ── the LJ shell, so BOTH models answer to --incore ──────────
                //
                // Where d_BH != sigma_LJ there is a shell R_ij < r < sigma_LJ on
                // which fluid exists but the Yukawa fit does not apply.  FMSA
                // patches it (betaf1_inner + betaf2_lj); a multi-Yukawa model has
                // no representation of it at all.  `set_lj_shell` supplies the
                // analogue -- FMSA's betaf1_inner with the expansion's g0 replaced
                // by THIS model's exact contact value.
                //
                // ⚠ The two are NOT the same construction and cannot be: FMSA's is
                // a high-temperature expansion carrying a1 (2 pi g0) AND a2
                // (pi g1, the half from Int_0^1 lambda d lambda), while exact MSA
                // has no order split and contributes the a1 form with its full
                // contact value.  Each model gives the shell at the order its own
                // theory provides.  What --incore buys is that the SWITCH exists on
                // both sides, so any comparison can be made on either convention
                // rather than silently on a mixture of the two.
                if (incore == "lj") {
                    std::vector<double> em(static_cast<std::size_t>(ns) * ns),
                                        sm(static_cast<std::size_t>(ns) * ns);
                    for (int a2 = 0; a2 < ns; ++a2)
                        for (int b2 = 0; b2 < ns; ++b2) {
                            const std::size_t q = static_cast<std::size_t>(a2) * ns + b2;
                            em[q] = bta * fmsa_raw->eps_mix(a2, b2);
                            sm[q] = fmsa_raw->sig_mix(a2, b2);
                        }
                    msa_exact->set_lj_shell(em, sm);
                } else if (incore != "2yk") {
                    throw std::runtime_error(
                        "mof: --incore must be lj or 2yk (got \"" + incore + "\").");
                }
                std::printf("  incore    exact MSA %s the LJ shell term on "
                            "R_ij < r < sigma_ij\n",
                            incore == "lj" ? "carries" : "DROPS");
                {
                    using GB = cdft::MsaExactBulkModel::GapBridge;
                    GB gb;
                    if      (gap_bridge == "none")    gb = GB::kNone;
                    else if (gap_bridge == "linear")  gb = GB::kLinear;
                    else if (gap_bridge == "cubic")   gb = GB::kCubic;
                    else if (gap_bridge == "quintic") gb = GB::kQuintic;
                    else
                        throw std::runtime_error(
                            "mof: --gapbridge must be none, linear, cubic or quintic (got \""
                            + gap_bridge + "\").");
                    msa_exact->set_gap_alpha_shift(gap_alpha);
                    msa_exact->set_gap_bridge(gb);
                }
                // ── the table cache ──────────────────────────────────────
                //
                // ⚠ --msa-box-eta is deliberately NOT in the tag.  The tag is for
                // what the model CANNOT hash; the box eta is a model member and
                // it acts only by setting hi[], which the key already carries.
                // Putting it in the tag forced a 40-minute rebuild of a table
                // already on disk -- caught only because the tag is printed.
                //
                // The model hashes its own numbers.  What it CANNOT hash is
                // the injected shape reference, so everything on this command
                // line that selects or shapes that reference goes into the
                // tag by hand.  Miss one and a sweep silently reuses a table
                // built from a different reference -- so this is deliberately
                // written out flag by flag rather than derived.
                if (msa_box_eta > 0.0) {
                    msa_exact->set_table_box_eta(msa_box_eta);
                    std::printf("  msa table box sized by eta = %.3f (not by "
                                "rho_b x scale_max)\n", msa_box_eta);
                }
                if (!msa_table_cache.empty()) {
                    char tag[512];
                    std::snprintf(tag, sizeof tag,
                                  "mof-v1|bridge=%s|alpha=%.17g|incore=%s|"
                                  "eos=%d|route=%d|dcf=%d|wshape=%d|wr=%.17g|wcoef=%d|"
                                  "wsig=%.17g|wp=%.17g|bulk=%d",
                                  gap_bridge.c_str(), gap_alpha, incore.c_str(),
                                  in.model.eos, in.model.eos_route,
                                  in.model.dcf_model,
                                  static_cast<int>(in.model.weight.shape),
                                  in.model.weight.sphere_radius_scale,
                                  static_cast<int>(in.model.weight.coefficients),
                                  in.model.weight.stretch_sigma, in.model.weight.stretch_p,
                                  in.model.bulk_model);
                    msa_exact->set_table_cache(msa_table_cache, tag);
                    std::printf("  msa table cache %s (tag %s)\n",
                                msa_table_cache.c_str(), tag);
                }
                if (msa_clamp == 0) {
                    // The pre-2026-09-30 table; see --fmsa-clamp for the reason.
                    msa_exact->set_face_clamp(false);
                    std::printf("  msa       table faces NOT clamped (pre-2026-09-30 table; "
                                "beta mu_ex does not vanish at rho -> 0)\n");
                }
                model_p = msa_exact.get();
                // The gate that the reconciliation above is right: the two models
                // must agree on the tail's SECOND MOMENT, pair by pair, because
                // that is the one number every rung reads and the one a contact
                // or rate slip would move.  A mismatch here is a wrong potential,
                // not a wrong theory, and the run would then compare nothing.
                {
                    cdft::FmsaBulkModel probe(*fmsa_raw, cdft::TailInside::kZero);
                    double worst = 0.0;
                    for (int i = 0; i < ns; ++i)
                        for (int j = 0; j < ns; ++j) {
                            const double a = probe.beta_u_tail_integral(i, j);
                            const double b = msa_exact->beta_u_tail_integral(i, j);
                            const double s = std::max(std::fabs(a), 1e-300);
                            worst = std::max(worst, std::fabs(b - a) / s);
                        }
                    if (!(worst < 1e-12))
                        throw std::runtime_error(
                            "mof: exact MSA was built from FMSA's own z and k_bare, but "
                            "their tail second moments differ by " + std::to_string(worst)
                            + " relative. The two would then differ by POTENTIAL as well "
                              "as by theory, and neither could check the other.");
                    std::printf("  msa exact tail read off FMSA; second moments agree to "
                                "%.2e relative on all %d pairs\n", worst, ns * ns);
                }
#else
                throw std::runtime_error(
                    "mof: Bulk_model = 3 (exact MSA) needs both the exact-MSA adapter and "
                    "the FMSA adapter -- the tail is read off the FMSA object so the two "
                    "models differ by theory alone -- and this binary has at least one of "
                    "them missing.");
#endif
            } else if (!fmsa_onefluid.empty()) {
            // ── FMSA's PURE-fluid equation of state through the one-fluid rule ──
            //
            // The mixture treatment of the MBWR route on FMSA's equation of state.
            // Diameters, potential and mean-field moments are FmsaBulkModel's on
            // the same FMSA object, so against the default mount this run differs
            // in beta_f_tail and in nothing else.  Everything it cannot honour is
            // refused here rather than ignored: the model has no mixture kernel
            // (so only the fe-WDA rung), no compressibility route, and its own
            // table (so none of the mixture table's switches).
            if (fmsa_onefluid != "total" && fmsa_onefluid != "tail")
                throw std::runtime_error(
                    "mof: --fmsa-onefluid must be total or tail (got \"" + fmsa_onefluid + "\").");
            if (rung != cdft::TailTreatment::kModelWtd_Pot_dRho_ResMf)
                throw std::runtime_error(
                    std::string("mof: --fmsa-onefluid replaces the free energy of the fe-WDA rung "
                                "(EOS = 0, DCF_model = 0), but this run's rung is ") + cdft::name(rung)
                    + ". The one fluid has no mixture kernel, and pairing its free energy with "
                      "FMSA's true-mixture c^(1) would put two mixture treatments in one functional.");
            if (in.model.compressibility_route())
                throw std::runtime_error(
                    "mof: --fmsa-onefluid is the ENERGY route's pure-fluid free energy; the "
                    "compressibility route (EOS_route = 1) is not tabulated for it.");
            // (the FMSA table flags under --fmsa-onefluid: refused by cdft::check_table below)
            if (incore != "lj" && incore != "2yk")
                throw std::runtime_error(
                    "mof: --incore must be lj or 2yk (got \"" + incore + "\").");
            fmsa1f = std::make_unique<cdft::FmsaOneFluidBulkModel>(
                *fmsa_raw, cdft::TailInside::kZero,
                fmsa_onefluid == "total" ? cdft::FmsaOneFluidBulkModel::HardSpheres::kOneFluid
                                         : cdft::FmsaOneFluidBulkModel::HardSpheres::kMixture);
            if (incore == "2yk") fmsa1f->set_tail_core(cdft::TailCore::kPureYukawa);
            std::printf("  incore    the energy route's free energy %s the LJ shell "
                        "patch on R < r < sigma\n",
                        incore == "2yk" ? "DROPS" : "keeps");
            {
                const cdft::FmsaOneFluidBulkModel::OneFluid o =
                    fmsa1f->one_fluid(in.fluid.rho_bulk.data());
                std::printf("  one fluid %s: the pure FMSA fluid at (sigma_x, eps_x) supplies %s\n"
                            "            reservoir maps to sigma_x = %.6f, T*_x = %.6f, rho* = %.6e, "
                            "eta_x = %.6e\n"
                            "            table F(rho*, beta eps): rho* in [0, %.4f], beta eps in "
                            "[%.4f, %.4f]\n",
                            fmsa_onefluid.c_str(),
                            fmsa_onefluid == "total"
                                ? "the WHOLE excess free energy (hard spheres at d_x included)"
                                : "the TAIL only (hard spheres stay the mixture's)",
                            std::cbrt(o.sigma3), 1.0 / o.beta_eps, o.rho_star, o.eta,
                            fmsa1f->table_rho_star_max(), fmsa1f->table_beta_eps_lo(),
                            fmsa1f->table_beta_eps_hi());
            }
            model_p = fmsa1f.get();
            } else {
            // The SAME model read by the other thermodynamic route -- EOS_route, not
            // a second EOS: a route is a property of a microscopic EOS.
            fmsa = std::make_unique<cdft::FmsaBulkModel>(
                *fmsa_raw, cdft::TailInside::kZero,
                in.model.compressibility_route() ? cdft::TailRoute::kCompressibility
                                           : cdft::TailRoute::kEnergy);
            if (incore == "2yk")
                fmsa->set_tail_core(cdft::TailCore::kPureYukawa);
            else if (incore != "lj")
                throw std::runtime_error(
                    "mof: --incore must be lj or 2yk (got \"" + incore + "\").");
            std::printf("  incore    the energy route's free energy %s the LJ shell "
                        "patch on R < r < sigma\n",
                        incore == "2yk" ? "DROPS" : "keeps");
            // ⚠ The run header says WHICH box rule was used, because the default
            // changed on 2026-09-15 and an archived log has to stay tellable
            // apart from a new one at a glance.
            if (fmsa_box_legacy) {
                fmsa->set_legacy_rho_b_box(true);
                std::printf("  fmsa      tail table box on the LEGACY clamps "
                            "[1.5, 6] x rho_b (the pre-2026-09-15 default)\n");
            }
            if (fmsa_box_eta > 0.0) {
                fmsa->set_table_box_eta(fmsa_box_eta);
                std::printf("  fmsa      tail table box sized by an explicit corner "
                            "eta = %.3f\n", fmsa_box_eta);
            } else if (!fmsa_box_legacy) {
                std::printf("  fmsa      tail table box sized by corner eta "
                            "(the default; no rho_b clamp)\n");
            }
            if (fmsa_nodes > 0) {
                // ⚠ Raising this changes every FMSA number, so it is opt-in and
                // the run header has to say so -- the table's error is what sets
                // the ABSOLUTE residual floor, and that floor is what a fixed
                // --tol runs into once the loading is large (170 K).
                fmsa->set_table_nodes(fmsa_nodes);
                std::printf("  fmsa      tail table %d nodes per species "
                            "(default 17)\n", fmsa_nodes);
            }
            // --fmsa-hermite: the C^3 Hermite tail table (FmsaBulkModel::set_tail_hermite), degree 7 per axis with
            // exact node derivatives by automatic differentiation.  --refree (kWDAfe) IMPLIES it: its route channel
            // reads the table's third partials, which jump at every knot of the cubic spline (a kink, and a Newton
            // floor -- IRMOF-1 regeneration C, 2026-11-20).  Default off otherwise.
            if (fmsa_hermite || !refree_shape.empty()) {
                fmsa->set_tail_hermite(true);
                std::printf("  fmsa      tail table C^3 HERMITE (degree 7 per axis, exact node derivatives by "
                            "automatic differentiation)%s\n", refree_shape.empty() ? "" : " -- implied by --refree");
            }
            // --fmsa-direct: every evaluation of f_tail and its partials is the closed form by automatic
            // differentiation (FmsaBulkModel::set_tail_direct); the table above is still built for the box queries,
            // and no number reads it.  User, 2026-11-27.
            if (fmsa_direct) {
                fmsa->set_tail_direct(true);
                std::printf("  fmsa      f_tail by the CLOSED FORM at every evaluation (automatic differentiation of the "
                            "energy route); the tail table is built for box queries only and is not read\n");
            }
            if (fmsa_clamp == 0) {
                // ⚠ The pre-2026-09-30 table: not-a-knot on the rho_i = 0 faces,
                // which leaves beta mu_ex(rho -> 0) at a T-dependent constant
                // (-8.3e-3 at T* = 0.9).  Only for reproducing an archived number;
                // the header says so because the number it reproduces is wrong
                // at the dilute end.
                fmsa->set_face_clamp(false);
                std::printf("  fmsa      tail table faces NOT clamped (pre-2026-09-30 table; "
                            "beta mu_ex does not vanish at rho -> 0)\n");
            }
            model_p = fmsa.get();
            }
#else
            throw std::runtime_error(
                "EOS = " + std::to_string(in.model.eos) + " with DCF_model = "
                + std::to_string(in.model.dcf_model) + " needs the FMSA bulk model, but this "
                  "binary was built without the adapter (no cpp/FMSA_model found at "
                  "configure time). Use EOS = 2 and DCF_model = 0 for the engine's own "
                  "LJ/MSA fluid, or reconfigure with -DFMSA_MODEL_DIR=<dir containing "
                  "FMSA_YK_dp.hpp>.");
#endif
        } else {
            // EOS = 1 turns on the MBWR equation of state on this same fluid;
            // the flavour goes with it because beta_f_tail has to subtract the
            // hard-sphere half the functional will supply.
            lj = std::make_unique<cdft::LjOutMsaTail>(
                in.fluid.sigma, beta_eps, in.fluid.rho_bulk, cdft::Split::kBH, r_cut,
                cdft::TailTruncation::kShifted,
                in.model.eos == 1 ? std::optional<cdft::FmtFlavour>(flavour)
                            : std::nullopt);
            model_p = lj.get();
        }
        if (fmsa_direct && !fmsa)
            throw std::runtime_error("mof: --fmsa-direct evaluates FMSA's energy-route f_tail by its closed form; this "
                                     "run's bulk model is not the FMSA mixture model (--bulk 1 without "
                                     "--fmsa-onefluid), so there is nothing for it to replace");
        const cdft::BulkModel& model = *model_p;
        // (rung, table) and (mount, table): one function, the same one slit calls.  It replaces
        // "--wdafinite and --separable, pick one" (now refused at parse, for every pair of
        // modes), "--wdafinite replaces the ladder but this rung is ...", "--cell-exact asks for
        // a cRDA rung", "--cell-exact needs FMSA", and the one-fluid refusal of the FMSA table
        // flags -- and refuses what used to be IGNORED: an FMSA table flag on another mount, an
        // exact-MSA table flag off one, --separable where there is no ladder or no FMSA.
        for (const std::string& note : cdft::check_table(in.model, rung, !fmsa_onefluid.empty()))
            std::printf("  note      %s\n", note.c_str());
        if (want_fewda2) {
            const char* why = nullptr;
            if (fewda_S && fewda2_R.empty() && fewda2_b.empty()) {
                // feWDA_S: the kappa channel on the m channel's spheres, no radius derivative -- fe-WDA plus E_S
                for (int i = 0; i < ns; ++i) {
                    fewda2_R.push_back(model.hs_diameter(i));
                    fewda2_b.push_back(0.0);
                }
            }
            if (static_cast<int>(fewda2_R.size()) != ns || static_cast<int>(fewda2_b.size()) != ns)
                why = "--fewda2-R and --fewda2-b each need one value per species (no default)";
            else if (rung != cdft::TailTreatment::kModelWtd_Pot_dRho_ResMf)
                why = "it splits the fe-WDA rung's add-on (EOS = 0, DCF_model = 0)";
            else if (want_finite || want_exact || want_ca || !refree_shape.empty())
                why = "--wdafinite/--wdaexact/--wdaca/--refree select other rungs";
            else if (!fmsa_onefluid.empty())
                why = "--fmsa-onefluid replaces f_E but not FMSA's K0, which the projection fits";
            else if (in.model.tail_weight() != cdft::TailWeight::kSphereDiameter)
                why = "its tail weight is the m channel's sphere W(d_i) (--wda-shape sphere, radius 1)";
            if (why) throw std::runtime_error(std::string("mof: --fewda2 is refused: ") + why);
        }
        // kWDAfe_ray_S? (NAMING.md section 10, 2026-11-27): --wdaexact-ray with --refree on a mixture selects kWDA_ray's ray
        // bulk as f_K instead of the N0-min one.  It is the only --wdaexact option --refree takes; it then names f_K,
        // not the rung, so `want_exact` is cleared (the rung is kModelSmth_ModelAllRho_dSmthSet)
        if (!refree_shape.empty() && want_exact_ray && !want_exact_n0min && !want_exact_scc && !want_exact_snn &&
            !want_exact_spin && !want_exact_gauge && !want_exact_ladder) {
            if (ns < 2 || refree_projection)
                throw std::runtime_error("mof: --wdaexact-ray with --refree selects the f_K of a mixture kWDAfe on kWDA "
                                         "(kWDAfe_ray_S?): it needs two or more species and no --refree-projection");
            want_exact = false;
        }
        // hkWDAfe-N (NAMING.md section 10, 2026-11-27): --wdaexact-ladder with --refree is kWDAfe on the LADDER kWDA
        // (hkWDA-N): the ladder's tables and blended weights; f_K = its N0-min bulk for a mixture, its own ray integral
        // for one species (user 2026-11-28, option A).  It names the kernel and f_K, not the rung, so `want_exact` is
        // cleared like --wdaexact-ray's above.
        if (!refree_shape.empty() && want_exact_ladder && !want_exact_ray && !want_exact_scc && !want_exact_snn &&
            !want_exact_spin && !want_exact_gauge) {
            if (refree_projection)
                throw std::runtime_error("mof: --wdaexact-ladder with --refree is hkWDAfe-N, kWDAfe on the ladder kWDA; "
                                         "--refree-projection is the archived compatible-projection construction");
            want_exact = false;
        }
        if (want_finite) {
            if (!refree_shape.empty() && want_exact)
                throw std::runtime_error("mof: --refree takes none of the --wdaexact options (kWDAfe is a different "
                                         "functional from kWDA)");
            if (!refree_shape.empty() && rung != cdft::TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad)
                throw std::runtime_error(std::string("mof: --refree replaces kModelWtd_ModelWtd_dBulk_ResWtdQuad (EOS = 0, "
                                         "DCF_model = 2), but this run's rung is ") + cdft::name(rung));
            if (want_exact && rung != cdft::TailTreatment::kMfBulk_ModelWtd_dBulk)
                throw std::runtime_error(
                    std::string("mof: --wdaexact replaces kMfBulk_ModelWtd_dBulk (EOS = 2, DCF_model = 2), but this run's "
                                "rung is ") + cdft::name(rung) + ": a residual add-on at FMSA's energy-route "
                    "free energy would undo the rung's exactness at k -> 0.");
            // (Tarazona's density-dependent weight is accepted since 2026-09-16: dPhi/ds vanishes at uniform states --
            //  identically for one species, through the stationary gauge for every mixture bulk; the engine refuses
            //  what cannot be made exact, e.g. weights without third derivatives on the ray bulk -- §9)
            bool supported = false;
#ifdef CDFT_HAVE_FMSA
            supported = dynamic_cast<const cdft::FmsaBulkModel*>(model_p) != nullptr;
#endif
#ifdef CDFT_HAVE_MSA_EXACT
            supported = supported || dynamic_cast<const cdft::MsaExactBulkModel*>(model_p) != nullptr;
#endif
            if (!supported)
                throw std::runtime_error(
                    "mof: --wdafinite needs FMSA (Bulk_model = 1) or exact MSA "
                    "(Bulk_model = 3); this model has no finite-rank kernel.");
            if (in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact
                && (want_exact || finite_keys_asked || finite_channels_asked))
                throw std::runtime_error(
                    "mof: --wdaexact and --wdafinite-keys/channels are FMSA-only; "
                    "exact MSA uses compressed theta tables.");
            if (msa_theta_nodes_asked
                && in.model.bulk_kind() != cdft::ModelSpec::BulkKind::kMsaExact)
                throw std::runtime_error("mof: --msa-theta-nodes needs exact MSA (Bulk_model = 3).");
            if (table.finite.msa_theta_nodes < 5)
                throw std::runtime_error("mof: --msa-theta-nodes needs at least 5 nodes.");
        }
        std::vector<double> dd(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i) dd[static_cast<std::size_t>(i)] = model.hs_diameter(i);

        // ── diagnostic: what does the mounted model's tail free energy LOOK
        // like across the table box? ────────────────────────────────────────
        //
        // Added because a spline over this function got WORSE with refinement
        // at 170 K (residual floor 1.27e-04 -> 3.98e-03 from 17 to 33 nodes,
        // same converged seed) while at 313 K it improved (2.41e-10 ->
        // 8.32e-11). A spline degrading under refinement means the sampled
        // function is not smooth; this prints it so that can be seen rather
        // than inferred. Equimolar ray, eta from 0 to the FMSA box corner.
        if (dump_ftail > 0) {
            const double kPi6 = 3.14159265358979323846 / 6.0;
            double vol = 0.0;                 // (pi/6) sum_i x_i d_i^3, equimolar
            for (int i = 0; i < ns; ++i)
                vol += kPi6 * (1.0 / ns) * dd[i] * dd[i] * dd[i];
            std::printf("# eta  rho_total  beta_f_tail  (equimolar ray, %d species)\n", ns);
            std::vector<double> r(static_cast<std::size_t>(ns));
            for (int k2 = 1; k2 <= dump_ftail; ++k2) {
                const double eta = 0.50 * k2 / dump_ftail;
                const double rt = eta / vol;
                for (int i = 0; i < ns; ++i) r[i] = rt / ns;
                const auto f = model.beta_f_tail(r.data());
                if (f) std::printf("%8.5f %14.7e %+18.10e\n", eta, rt, *f);
                else   std::printf("%8.5f %14.7e   NO VALUE\n", eta, rt);
            }
            return 0;
        }

        std::printf("%s\n", path.c_str());
        std::printf("  cell      %.4f x %.4f x %.4f A, angles %.1f %.1f %.1f\n",
                    in.grid.cell.x, in.grid.cell.y, in.grid.cell.z,
                    in.grid.angles.x, in.grid.angles.y, in.grid.angles.z);
        if (V.cutoff_disabled())
            std::printf("  framework %d atoms, %d declared types; NO CUTOFF -- "
                        "tolerance %.1e -> R = %.3f A, %d image shells, "
                        "tail correction %+.6f (species 0)\n",
                        V.n_atoms(), V.n_types(), in.framework.tolerance, V.cutoff(),
                        V.image_shells(0), V.tail_correction(0));
        else
            std::printf("  framework %d atoms, %d declared types, cutoff %.3f A "
                        "(truncated + shifted, as the prototype)\n",
                        V.n_atoms(), V.n_types(), V.cutoff());
        std::printf("  grid      %d x %d x %d = %d cells, spacing %.5f A "
                    "(file dL = %.3f)%s\n",
                    n[0], n[1], n[2], g.n(), g.dx(), in.grid.spacing,
                    keep_odd_n ? "; --keep-odd-n: counts NOT rounded to even" : "");
        if (vext_sub > 1)
            std::printf("  Vext      --vext-sub %d: the CELL BOLTZMANN AVERAGE of the atom sum, "
                        "%d sub-points per cell, beta V = -ln<exp(-beta V)> "
                        "(cdft::CellBoltzmannAverage)\n",
                        vext_sub, vext_sub * vext_sub * vext_sub);
        std::printf("  fluid     T = %.1f K, %d species, r_cut %.3f A, rung %s, "
                    "weight %s, beta_v_cut %.0f\n",
                    in.fluid.temperature, ns, r_cut, rung_name,
                    // The cRDA forms no rhobar field, so no local weight runs; naming
                    // the default sphere there would describe a run that did not happen.
                    in.model.dcf_model == 3 ? "none (self-consistent cell RDA: w = -c^(2)/(2 psi'))"
                    : in.model.dcf_model == 4 ? "none (cRDA: expanded about rho_avg)"
                    : in.model.dcf_model == 7 ? "none (strict bulk RDA: f, mu and c^(2) at the reservoir)"
                                              : cdft::name(in.model.tail_weight()),
                    vext_cut);
        std::printf("  model     mounted %s (%s); EOS = %d (%s), DCF_model = %d (%s)"
                    " -> rung %s; HS_functional = %d (%s), HS_form = %d (%s)\n",
                    // Exhaustive over what the mount chain above can produce.
                    // A two-way ternary was what made `--bulk 3` report the LJ
                    // fluid while claiming Bulk_model named it.
                    in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact
                        ? "exact MSA (Blum-Hoye) on FMSA's own 2YK tail"
                    : in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kScozaFmsa
                        ? "FMSA-SCOZA on a fixed hard-core Yukawa tail"
                    : in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kScozaMsaExact
                        ? "exact-MSA-SCOZA on a fixed hard-core Yukawa tail"
                    : in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kOz
                        ? "Ornstein-Zernike with a closure, FMT hard spheres"
                    : in.model.needs_fmsa() ? "FMSA" : "the engine's LJ/MSA fluid",
                    in.model.bulk_model < 0 ? "derived" : "named by Bulk_model",
                    in.model.eos,
                    in.model.eos == 1 ? "bulk-only: MBWR (Johnson-Zollweg-Gubbins)"
                    : in.model.eos == 2 ? "none -- the functional's own bulk limit"
                    : in.model.compressibility_route()
                          ? "the model's own, compressibility route"
                          : "the model's own, energy route",
                    in.model.dcf_model,
                    // Name the POTENTIAL, not just "mean field": the tail
                    // belongs to the model, and the true LJ and the 2YK fit
                    // differ by 14-17% in the second moment.
                    in.model.dcf_model == 0
                        ? (want_scoza_fmsa || want_scoza_exact
                               ? "mean field of the true hard-core Yukawa tail"
                         : in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact
                               ? "mean field of the 2YK tail (SAME as FMSA's)"
                         : in.model.needs_fmsa() ? "mean field of the 2YK fit"
                                           : "mean field of the true LJ")
                    : want_scoza_exact
                        ? "SCOZA-controlled exact MSA c"
                    : want_scoza_fmsa
                        ? "SCOZA-controlled FMSA c1"
                    : in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact
                        ? (in.model.dcf_model == 1 ? "Blum-Hoye exact c"
                         : in.model.dcf_model == 3 ? "Blum-Hoye exact c at the self-consistent cell reference"
                         : in.model.dcf_model == 4 ? "Blum-Hoye exact c at the box average (cell RDA)"
                         : in.model.dcf_model == 7 ? "Blum-Hoye exact c at the reservoir, f and mu from the model (strict bulk RDA)"
                                                   : "Blum-Hoye exact c, local ref")
                    : in.model.dcf_model == 1 ? "FMSA c1"
                    : in.model.dcf_model == 3 ? "FMSA c1 at the self-consistent cell reference"
                    : in.model.dcf_model == 4 ? "FMSA c1 at the box average (cell RDA)"
                    : in.model.dcf_model == 7 ? "FMSA c1 at the reservoir, f and mu from the model (strict bulk RDA)"
                                              : "FMSA c1, local ref",
                    rung_name, in.model.hs_functional, flavour_name, in.model.hs_form,
                    in.model.hs_form == 0 ? "vector" :
                    (in.model.hs_functional == 2 ? "scalar, Kierlik-Rosinberg"
                                           : "scalar, extended"));
        for (int i = 0; i < ns; ++i)
            std::printf("            [%d] sigma %.3f A, eps %.1f K (beta eps %.4f), "
                        "%s %.4f A, rho_b %.6e /A^3\n",
                        i, in.fluid.sigma[static_cast<std::size_t>(i)],
                        in.fluid.epsilon_K[static_cast<std::size_t>(i)],
                        beta_eps[static_cast<std::size_t>(i)],
                        want_scoza_fmsa || want_scoza_exact ? "d_HC" : "d_BH",
                        dd[static_cast<std::size_t>(i)],
                        in.fluid.rho_bulk[static_cast<std::size_t>(i)]);
        {   // ── TableSpec: HOW the kernel and the bulk table are evaluated.  The bulk line is
            //    written back from the MOUNTED model, so it prints what was realised, not "default".
            cdft::TableSpec& tb = in.model.table;
            const bool reads_kernel = cdft::uses_field_kernel(rung) || cdft::uses_cell_scalar(rung);
            if (want_finite && in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact)
                std::printf("  table     kernel exact-MSA theta, SVD tolerance %.1e, %d ray nodes%s (requested)\n",
                            finite_eps > 0.0 ? finite_eps : 1e-12,
                            table.finite.msa_theta_nodes,
                            table.finite.per_cell ? ", per-cell roots" : ", spline weights");
            else
                std::printf("  table     kernel %s%s\n", tb.describe_kernel().c_str(),
                            reads_kernel ? " (requested)" : "  -- not read by this rung");
#ifdef CDFT_HAVE_FMSA
            if (const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(&model)) {
                tb.fmsa.nodes = fm->table_nodes();
                tb.fmsa.box_eta = fm->table_box_eta();
                tb.fmsa.legacy_box = fm->legacy_rho_b_box();
                tb.fmsa.face_clamp = fm->face_clamp();
                std::printf("  table     bulk %s\n", tb.describe_fmsa().c_str());
            }
#endif
#ifdef CDFT_HAVE_MSA_EXACT
            if (const auto* mx = dynamic_cast<const cdft::MsaExactBulkModel*>(&model)) {
                tb.msa.nodes = mx->table_nodes();
                tb.msa.scale_max = mx->table_scale_max();
                tb.msa.box_eta = mx->table_box_eta();
                tb.msa.face_clamp = mx->face_clamp();
                std::printf("  table     bulk %s\n", tb.describe_msa().c_str());
            }
#endif
        }

        // Tabulate the field once.  The atom sum costs O(cells * atoms) and
        // does not depend on the state point, so an isotherm over this cell
        // pays it once rather than at every point -- and with Read_Vext = 1,
        // once per CELL rather than once per run.
        //
        // The digest is taken from the potential that would have been
        // evaluated, so "does this file belong here" is answered by the object
        // itself rather than by re-listing its inputs at the call site.
        if (vext_sub < 1)
            throw std::runtime_error("mof: --vext-sub must be >= 1 (1 = the point field), got "
                                     + std::to_string(vext_sub));
        const cdft::CellBoltzmannAverage V_avg(V, cdft::Vec3{g.dx(), g.dy(), g.dz()}, vext_sub);
        // S = 1 keeps the atom sum's own key, so an existing cache still loads.
        const std::uint64_t vext_key = V_avg.digest(V.digest());
        if (cache_vext && vext_path.empty()) {
            // Per grid, because the field IS per grid: two resolutions that
            // shared a path would spend every run refusing each other's file.
            char b[64];
            std::snprintf(b, sizeof b, ".%dx%dx%d.vext", n[0], n[1], n[2]);
            vext_path = path + b;
        }
        std::unique_ptr<cdft::TabulatedExternal> Vt_owned;
        std::unique_ptr<ModelParticleField> tp_field;
        if (test_particle >= 0) {
            // P2: the framework is IGNORED and replaced by one model particle at the
            // centre.  Source digest 0: an unidentified table, which refuses to be cached.
            if (test_particle >= ns)
                throw std::runtime_error("mof: --test-particle names species "
                                         + std::to_string(test_particle) + " but the fluid has "
                                         + std::to_string(ns));
            const cdft::Vec3 box{in.grid.cell.x, in.grid.cell.y, in.grid.cell.z};
            tp_field = std::make_unique<ModelParticleField>(
                model, test_particle, cdft::Vec3{0.5 * box.x, 0.5 * box.y, 0.5 * box.z}, box, r_cut);
            Vt_owned = std::make_unique<cdft::TabulatedExternal>(g, *tp_field, ns);
            std::printf("  Vext      TEST PARTICLE of species %d at the box centre: the model's "
                        "own pair potential (hard core to (d_i+d_tp)/2, beta_u_tail to r_cut "
                        "%.3f A); the framework is ignored\n", test_particle, r_cut);
        } else if (cache_vext && cdft::vext_file_exists(vext_path)) {
            // Any mismatch throws out of here with the reason named.  Not
            // caught and retried: silently recomputing over a file the user
            // asked to reuse is how a cache stops being checkable.
            Vt_owned = std::make_unique<cdft::TabulatedExternal>(
                g, vext_path, ns, vext_key);
            std::printf("  Vext      loaded %s in %.2f s (saving %.2f s of atom sum)\n",
                        vext_path.c_str(), Vt_owned->load_seconds(),
                        Vt_owned->build_seconds());
        } else {
            Vt_owned = std::make_unique<cdft::TabulatedExternal>(g, V_avg, ns, vext_key);
            if (cache_vext) {
                Vt_owned->write(vext_path);
                std::printf("  Vext      atom sum %.2f s, written to %s "
                            "(%.1f MB); later runs on this grid will load it\n",
                            Vt_owned->build_seconds(), vext_path.c_str(),
                            1e-6 * static_cast<double>(g.n()) * ns * sizeof(double));
            }
        }
        const cdft::TabulatedExternal& Vt = *Vt_owned;

        auto t0 = std::chrono::steady_clock::now();
        (void)t0;   // the build and the solve are timed by the inner t0 of each pass (-Wall)
        // The whole build+solve is a LOOP, because the reference ladder's
        // ceiling comes from rho_b -- `build_wda_ladder` runs before the solve
        // -- while what has to be covered is the profile's own rhobar range,
        // known only afterwards.  So: solve, measure, retune, re-solve.  The
        // judgement lives in `wda_coverage` / `retune_wda_ladder` so this loop
        // and slit's cannot answer "is this wide enough" differently.
        //
        // Rungs with no reference table break after one pass, at the same cost
        // as before.
        cdft::Field rho;
        cdft::SolveResult s;
        // Which solver produced `s`.  Not always the one asked for: --fixed-n forces Newton, and a stalled
        // Newton hands over to cg.  The solve banner prints THIS, never a literal.
        cdft::SolverKind ran = solver_kind;
        const auto kind_label = [](cdft::SolverKind k) {
            switch (k) {
                case cdft::SolverKind::kPicard:            return "Picard";
                case cdft::SolverKind::kAnderson:          return "Anderson";
                case cdft::SolverKind::kConjugateGradient: return "cg";
                case cdft::SolverKind::kFire:              return "FIRE";
                case cdft::SolverKind::kNewton:            return "Newton";
            }
            return "?";
        };
        std::unique_ptr<cdft::Functional> Fp;
        std::unique_ptr<cdft::ProjectedBulkModel> bulk_n0min;   // --refree-bulk-n0min: outlives the Functional built on it
        // The cache key: temperature, species, and every selector that can
        // change what kernel_of() returns.  Composed once.
        std::string kcache_key;
        if (!kernel_cache.empty()) {
            char kb[512];
            std::snprintf(kb, sizeof kb,
                          "T %.17g|eos %d|route %d|hs %d|hsform %d|dcf %d|"
                          "wshape %d|wr %.17g|wcoef %d|wsig %.17g|wp %.17g|bulk %d|",
                          in.fluid.temperature, in.model.eos, in.model.eos_route,
                          in.model.hs_functional, in.model.hs_form,
                          in.model.dcf_model,
                          static_cast<int>(in.model.weight.shape),
                          in.model.weight.sphere_radius_scale,
                          static_cast<int>(in.model.weight.coefficients),
                          in.model.weight.stretch_sigma, in.model.weight.stretch_p,
                          in.model.bulk_model);
            kcache_key = kb;
            for (int i = 0; i < ns; ++i) {
                std::snprintf(kb, sizeof kb, "s%d %.17g %.17g|", i,
                              in.fluid.sigma[static_cast<std::size_t>(i)],
                              in.fluid.epsilon_K[static_cast<std::size_t>(i)]);
                kcache_key += kb;
            }
        }
        double t_build = 0.0, t_solve = 0.0;
        // What the solve banner cannot carry: the inner-solver work of EVERY solve this state ran
        // (ladder passes and rescues included) and the time of the rescues, which `t_solve` stops
        // short of.  The per-iteration `inner` field is a running total printed BEFORE the step's
        // own inner iterations are added, so no Newton line holds the state's count, and a table
        // built by summing that field over lines (paper_6318eb2/timing.txt, 2026-10-07) printed a
        // triangular sum.  SolveResult::newton_inner is complete when a solve returns; add those.
        double t_rescue = 0.0;
        long long inner_all = 0;
        int n_solves = 0;
        int ladder_passes = 0;
        /// Set on the first pass if the model offered a separable basis; persists
        /// across passes because the box-growth loop below is keyed on it.
        bool sep_ok = false;
        std::vector<double> sep_lo, sep_hi;
        // Pass 0 is a SCOUT on the coarsest legal ladder.  This is where it
        // pays: in 3D every node is a full per-wavevector quadrature, so the
        // first build -- the one made at a ceiling guessed before the solve --
        // is both the most expensive and the most likely to be wrong.
        // ── load a tuned ladder, if one was handed over ──────────────────
        if (!load_ladder.empty()) {
            std::FILE* f = std::fopen(load_ladder.c_str(), "r");
            if (!f) throw std::runtime_error("cannot read --load-ladder " + load_ladder);
            int fns = 0, fnu = 0, fnd = 0, ften = 0, fbl = 0, nray = 0;
            double fem = 0.0, fsm = 0.0;
            if (std::fscanf(f, "%d %lf %lf %d %d %d %d %d",
                            &fns, &fem, &fsm, &fnu, &fnd, &ften, &fbl, &nray) != 8) {
                std::fclose(f);
                throw std::runtime_error("--load-ladder " + load_ladder
                                         + " is not a ladder file");
            }
            if (fns != ns) {
                std::fclose(f);
                throw std::runtime_error(
                    "--load-ladder " + load_ladder + " was written for "
                    + std::to_string(fns) + " species; this run has "
                    + std::to_string(ns) + ". A ceiling is a multiple of rho_b "
                    "per species, so it does not carry across.");
            }
            // Only the TUNED quantities are taken.  n_up/n_down/tensor/blend
            // stay under the command line's control -- reading them back would
            // make a cached file silently override a flag the user just typed.
            lad.eta_max   = fem;
            lad.scale_max = fsm;
            lad.ray_totals.clear();
            lad.ray_comps.clear();
            for (int q = 0; q < nray; ++q) {
                double t = 0.0;
                if (std::fscanf(f, "%lf", &t) != 1) break;
                lad.ray_totals.push_back(t);
                for (int i = 0; i < ns; ++i) {
                    double c = 0.0;
                    if (std::fscanf(f, "%lf", &c) != 1) break;
                    lad.ray_comps.push_back(c);
                }
            }
            std::fclose(f);
            std::printf("  ladder    resumed from %s: scale_max %.4g, %zu "
                        "composition sample(s) -- a starting guess, the retune "
                        "still has the last word\n",
                        load_ladder.c_str(), lad.scale_max, lad.ray_totals.size());
        }
        // By CLASS (it was a hand-copied list of the same four members); --cell-exact on any other
        // rung is refused by cdft::check_table.
        const bool cell_rda_rung_selected = cdft::uses_cell_scalar(rung);
        if (cell_rda_rung_selected && !cell_exact && (ns > 1 || cell_window > 0.0)) {
            lad.window_centre.assign(static_cast<std::size_t>(ns), 0.0);
            for (int i = 0; i < ns; ++i)
                lad.window_centre[static_cast<std::size_t>(i)] = model.bulk_density(i);
            if (cell_window > 0.0) lad.window_halfwidth = cell_window;
            lad.window_nodes = cell_window_nodes;
            std::printf("  window    cell RDA reads a %d^%d tensor window, half-width %.3g, first "
                        "centred on the reservoir; recentred when the state passes %.2f of "
                        "the half-width (at most %d times)\n",
                        lad.window_nodes, ns, lad.window_halfwidth, cell_inner, cell_passes);
        }
        // A scout coarsens the LADDER; a window has no ceiling to scout for, and neither has an
        // exact kernel -- cell-RDA's (--cell-exact) or the finite-rank rung's (--wdafinite).
        // MERGED, and BOTH guards are kept: this branch added !want_finite (the finite-rank rung
        // has no ceiling to scout for either) and the incoming side added the arclength one.
        // Dropping either would silently re-enable scouting exactly where the side that added the
        // guard had measured that scouting is wrong.  No scout under --arclength: the scout solves
        // on the coarsest legal ladder, which at a fold does not converge, and a non-converged
        // arclength step is not a point on the branch -- it is where the corrector stopped.
        bool scouting = wda_scout && wda_passes > 0 && load_ladder.empty()
                     && lad.window_centre.empty() && !cell_exact && !want_finite
                     && arclength_ds == 0.0;
#ifdef CDFT_HAVE_FMSA
        // Tail_average = 5: FMSA's exact Tarazona coefficients, once for every pass
        cdft::FmsaTarazonaCoefficients taraz_fmsa;
        if (in.model.tarazona_fmsa()) {
            const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
            if (!fm)
                throw std::runtime_error("mof: Tail_average = 5 needs the FMSA bulk model (Bulk_model = 1)");
            taraz_fmsa = cdft::fmsa_tarazona_coefficients(fm->model());
            std::printf("  avg 5     Tarazona's form with FMSA's exact coefficients of c + beta u\n");
        }
#endif
        // ── the CA rung's weight, if one was given ───────────────────────────────────────────
        cdft::MixtureWeightFile mw;
        [[maybe_unused]] bool mw_loaded = false;
        if (!matrix_weight.empty()) {
#ifdef CDFT_HAVE_FMSA
            if (!cdft::load_mixture_weight_file(matrix_weight, mw))
                throw std::runtime_error("mof: cannot read the matrix weight " + matrix_weight);
            const auto* fmw = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
            if (!fmw)
                throw std::runtime_error("mof: --matrix-weight needs the FMSA bulk model (Bulk_model = 1): the "
                                         "weight is solved for an FMSA tail");
            std::string why;
            if (!cdft::mixture_weight_matches_model(mw, fmw->model(), &why))
                throw std::runtime_error("mof: " + matrix_weight + " was built for another model (" + why
                                         + ").  A weight is solved for ONE model, so this is refused.");
            mw_loaded = true;
            if (in.model.tail_weight() != cdft::TailWeight::kTarazonaMatrix)
                throw std::logic_error(
                    "mof: --matrix-weight was loaded but the spec did not resolve to the "
                    "matrix weight. The parser sets the coupling axis, so this is an engine "
                    "inconsistency, not a user error.");
            std::printf("  matrixweight %s -- %zu terms, cut %.2f, %s tails, gauge %.4g\n",
                        matrix_weight.c_str(), mw.w.size(), mw.rcut,
                        mw.has_exp() ? "with exponential" : "no", mw.gauge.empty() ? 0.0 : mw.gauge[1]);
#else
            throw std::runtime_error("mof: --matrix-weight needs the FMSA adapter");
#endif
        }
        bool finite_ok = false;
        double msa_theta_top = 0.0, msa_theta_rho_bulk = 0.0;
        double omega_prev = 0.0, ladder_err = -1.0;
        bool have_prev = false;
        for (int pass = 0; ; ++pass) {
        finite_ok = false;  // backends are rebuilt on every retune pass
        const cdft::WdaLadderSpec use = scouting ? cdft::scout_wda_spec(lad) : lad;
        auto t0 = std::chrono::steady_clock::now();
        cdft::Functional::Backends b;
        b.weights = std::make_unique<cdft::FmtWeights3D>(g, dd, in.model.fmt_form(), fmt_quad);
        b.tail    = std::make_unique<cdft::TailConvolution3D>(g, model, r_cut);
        // Tarazona's density-dependent weight is three kernels the injected
        // constructor cannot build for itself; without them `--avg 4` threw here.
        // ⭐ BOTH weights that arrive as (w0, w1, w2) need their kernels here, and they are two
        //   DIFFERENT weights now: kStretched left the kTarazona slot on 2026-09-24.  Listing
        //   both is the point -- the gate used to read "kTarazona" and silently also mean the
        //   stretched exponential, which is how the banner came to print the wrong weight name.
        if (in.model.tail_weight() == cdft::TailWeight::kTarazona
            || in.model.tail_weight() == cdft::TailWeight::kStretched) {
            if (in.model.stretched_weight()) {
                // Tail_average = 6 rides the Tarazona slot with w1 = w2 = 0, which makes the
                // packing quadratic collapse so that rhobar = w0 (*) rho bit-exactly.
                if (!(wda_stretched_sigma > 0.0) || !(wda_stretched_p > 0.0))
                    throw std::runtime_error("mof: --wda-shape stretched needs both "
                                             "--wda-stretched-sigma and --wda-stretched-p");
                const std::vector<double> sg(dd.size(), wda_stretched_sigma);
                const std::vector<double> pw(dd.size(), wda_stretched_p);
                b.tarazona_weights = cdft::stretched_weight_kernels_3d(
                    g, sg, pw, 40.0 * wda_stretched_sigma);
                std::printf("  weight    stretched exponential, sigma %.4f A, p %.4f "
                            "(p = 2 is a Gaussian; p > 2 has real-space negative lobes)\n",
                            wda_stretched_sigma, wda_stretched_p);
                // ⚠ The convolution is a circular FFT over the cell and NOTHING in the engine
                // checks that the kernel fits it: a weight that has not decayed by the half-box
                // wraps round and adds to itself, silently.  The decay radius of this family
                // climbs steeply with p (measured at 1e-6 of peak: ~19 sigma at p = 4.1, ~25 at
                // p = 5.2, past 40 at p = 11.9), so the run prints the box it has to fit in.
                std::printf("            cell %.3f A, half-box %.3f A -- the FFT convolution is "
                            "circular and unchecked; verify the kernel decays inside the half-box\n",
                            g.lx(), 0.5 * g.lx());
            } else {
#ifdef CDFT_HAVE_FMSA
                if (in.model.tarazona_fmsa())
                    b.tarazona_weights = cdft::fmsa_tarazona_weight_kernels_3d(g, taraz_fmsa);
                else
#endif
                    b.tarazona_weights = cdft::tarazona_weight_kernels_3d(g, dd);
            }
        }

#ifdef CDFT_HAVE_FMSA
        if (want_ca) {
            if (mw_loaded) {
                b.tarazona_matrix = cdft::matrix_weight_terms_3d(g, mw);
                b.wda_ca_gauge = mw.gauge;
            }
            if (want_ca_tables) {
                const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
                if (!fm)
                    throw std::runtime_error("mof: --wdaca-tables takes psi from the FINITE-RANK tables, so it "
                                             "needs the FMSA bulk model (Bulk_model = 1)");
                cdft::make_finite_rank_rung(g, fm->model(), r_cut, b.wda_tables, b.separable_weights,
                                            b.wda_rho_nodes);
                b.wda_ca_psi_from_tables = true;
            }
            if (pass == 0)
                std::printf("  wdaca     Curtin-Ashcroft, psi from %s, %s weight%s\n",
                            want_ca_tables ? "the finite-rank tables (compressibility route)"
                                               : "the model's f_tail",
                            mw_loaded ? "MATRIX" : "the selectors'",
                            b.wda_ca_gauge.empty() ? "" : ", with the file's antisymmetric gauge");
        }
#endif

        // DCF_model >= 1 needs the model's own kernel as a second backend, and
        // = 2 needs one per reference density.  Building them only when the
        // chosen rung uses them keeps the mean-field path at its old cost --
        // each is a full per-wavevector quadrature.
        // By CLASS (this was a two-member list).  The single-point rung's kernel: shape, target, form -- see the
        // declarations above and cdft/rda_amplitude.hpp.  None of it moves the rung's mu or P (drho = 0 at the uniform
        // state), so a scan changes one factor; all of it is REFUSED by a rung with no bulk kernel.
        {
            const int nsp = model.n_species();
            const bool any = rda_ref >= 0.0 || !rda_ref_vec.empty() || !rda_rule.empty() || !rda_pore.empty()
                          || !rda_span_lo.empty() || !rda_span_hi.empty() || rda_scale != 1.0 || rda_add != 0.0
                          || !rda_add_vec.empty() || rda_mayer || rda_tdiff;
            if (any && !cdft::uses_bulk_kernel(rung))
                throw std::invalid_argument(std::string("mof: the --rda-* options choose a BULK kernel, and ")
                                            + cdft::name(rung) + " has none (--dcf 1 is the bulk-kernel selector)");
            if (cdft::uses_bulk_kernel(rung)) {
                std::vector<double> rda_reference, rb(static_cast<std::size_t>(nsp));
                for (int i = 0; i < nsp; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
                if (rda_ref >= 0.0 && !rda_ref_vec.empty())
                    throw std::invalid_argument("mof: --rda-ref and --rda-ref-vec both place the kernel's reference; give one");
                if (!rda_ref_vec.empty()) {
                    if (static_cast<int>(rda_ref_vec.size()) != nsp)
                        throw std::invalid_argument("mof: --rda-ref-vec takes one density per species");
                    rda_reference = rda_ref_vec;
                } else if (rda_ref >= 0.0) {
                    for (int i = 0; i < nsp; ++i) rda_reference.push_back(rda_ref * rb[static_cast<std::size_t>(i)]);
                }
                if (!rda_reference.empty()) {
                    std::printf("      rda shape: the single-point kernel is read at (");
                    for (double v : rda_reference) std::printf(" %.8g", v);
                    std::printf(" ), NOT at the reservoir\n");
                }
                // The strict bulk RDA expands the model's f about rho_r, and cannot recover rho_r from a built backend.
                b.rda_reference = rda_reference;
                b.rda_tail = std::make_unique<cdft::TailConvolution3D>(
                    g, model, r_cut, cdft::KernelSource::kRdaKernel, std::move(rda_reference));
                // ALWAYS printed for this class: K0 is the number a single-point rung's far field turns on, and a scan
                // that does not log it cannot be checked against its own plan.
                for (int i = 0; i < nsp; ++i)
                    for (int j = i; j < nsp; ++j)
                        std::printf("      rda kernel: K0[%d%d] = %.10f A^3 at its reference\n", i, j, b.rda_tail->moment(i, j));
                const auto apply_mayer = [&]() {
                    // The second-virial-exact correction (cdft/mayer_correction.hpp).  Pair overrides are refused: the LJ
                    // pair potential it needs is Lorentz-Berthelot, and an overridden epsilon would be a different truth.
                    if (!in.fluid.pair_override.empty())
                        throw std::invalid_argument("mof: --rda-mayer builds the Lorentz-Berthelot LJ pair potential; a Special_case override is not supported");
                    auto dk = cdft::mayer_correction_kernel(model, in.fluid.sigma, in.fluid.epsilon_K, in.fluid.temperature,
                                                            r_cut, rda_mayer_selftest, rda_mayer_region);
                    auto corr = std::make_unique<cdft::TailConvolution3D>(
                        g, model, r_cut, cdft::KernelSource::kPotential, std::vector<double>{}, std::string{}, std::string{}, dk,
                        cdft::mayer_correction_cuts(in.fluid.sigma));
                    // GATE (printed, and fatal): the k = 0 moment the backend assembled against an independent Simpson
                    // integral of the same function.  Simpson knows nothing of panels, so the two agree only if the hard-core
                    // jump sits on a panel edge of the backend (it does: the model's tail starts at d_ij).
                    for (int i = 0; i < nsp; ++i)
                        for (int j = i; j < nsp; ++j) {
                            const int N = 400000;
                            double sm = 0.0;
                            const double h = r_cut / N;
                            for (int q = 0; q <= N; ++q) {
                                const double r = q * h;
                                const double w = (q == 0 || q == N) ? 1.0 : (q % 2 ? 4.0 : 2.0);
                                sm += w * r * r * dk(i, j, r);
                            }
                            sm *= 4.0 * 3.14159265358979323846 * h / 3.0;
                            const double m_be = corr->moment(i, j);
                            std::printf("      rda-mayer [%d%d]: Delta K moment (k = 0) = %.10f A^3   (Simpson on the same function %.10f A^3)%s\n",
                                        i, j, m_be, sm, rda_mayer_selftest ? "   [SELF-TEST: must be 0]" : "");
                            if (!rda_mayer_selftest && std::fabs(m_be - sm) > 5e-3 * std::max(1.0, std::fabs(m_be)))
                                throw std::runtime_error("mof: --rda-mayer gate failed: the assembled k = 0 moment disagrees with an independent quadrature");
                            if (rda_mayer_selftest && std::fabs(m_be) > 1e-9)
                                throw std::runtime_error("mof: --rda-mayer-selftest gate failed: the identically-zero correction has a nonzero moment");
                        }
                    b.rda_tail = std::make_unique<cdft::SumTailBackend>(std::move(b.rda_tail), std::move(corr));
                };
                const auto apply_tdiff = [&]() {
                    // The full-shape correction (cdft/tail_difference_correction.hpp).  Same pair-override restriction as Mayer,
                    // same reason: the LJ pair potential it needs is Lorentz-Berthelot.
                    if (!in.fluid.pair_override.empty())
                        throw std::invalid_argument("mof: --rda-tdiff builds the Lorentz-Berthelot LJ pair potential; a Special_case override is not supported");
                    auto dk = cdft::tail_difference_kernel(model, in.fluid.sigma, in.fluid.epsilon_K, in.fluid.temperature,
                                                           r_cut, rda_tdiff_selftest);
                    auto corr = std::make_unique<cdft::TailConvolution3D>(
                        g, model, r_cut, cdft::KernelSource::kPotential, std::vector<double>{}, std::string{}, std::string{}, dk,
                        cdft::tail_difference_cuts(model));
                    // GATE (printed, and fatal): same independent-Simpson check as --rda-mayer's.
                    for (int i = 0; i < nsp; ++i)
                        for (int j = i; j < nsp; ++j) {
                            const int N = 400000;
                            double sm = 0.0;
                            const double h = r_cut / N;
                            for (int q = 0; q <= N; ++q) {
                                const double r = q * h;
                                const double w = (q == 0 || q == N) ? 1.0 : (q % 2 ? 4.0 : 2.0);
                                sm += w * r * r * dk(i, j, r);
                            }
                            sm *= 4.0 * 3.14159265358979323846 * h / 3.0;
                            const double m_be = corr->moment(i, j);
                            std::printf("      rda-tdiff [%d%d]: Delta K moment (k = 0) = %.10f A^3   (Simpson on the same function %.10f A^3)%s\n",
                                        i, j, m_be, sm, rda_tdiff_selftest ? "   [SELF-TEST: must be 0]" : "");
                            if (!rda_tdiff_selftest && std::fabs(m_be - sm) > 5e-3 * std::max(1.0, std::fabs(m_be)))
                                throw std::runtime_error("mof: --rda-tdiff gate failed: the assembled k = 0 moment disagrees with an independent quadrature");
                            if (rda_tdiff_selftest && std::fabs(m_be) > 1e-9)
                                throw std::runtime_error("mof: --rda-tdiff-selftest gate failed: the identically-zero correction has a nonzero moment");
                        }
                    b.rda_tail = std::make_unique<cdft::SumTailBackend>(std::move(b.rda_tail), std::move(corr));
                };
                // --rda-mayer-first / --rda-tdiff-first: the correction goes in BEFORE the amplitude rule, which then reads K0 of the
                // corrected kernel and moves only the k = 0 value back to its thermodynamic target -- so the correction contributes
                // its SHAPE, not its k = 0.
                if (rda_mayer && rda_mayer_first) apply_mayer();
                if (rda_tdiff && rda_tdiff_first) apply_tdiff();
                if (!rda_pore.empty()) {
                    if (!rda_span_lo.empty() || !rda_span_hi.empty() || (!rda_rule.empty() && rda_rule != "span"))
                        throw std::invalid_argument("mof: --rda-pore IS --rda-rule span from the reservoir to it; do not give another");
                    rda_rule = "span"; rda_span_lo = rb; rda_span_hi = rda_pore;
                }
                const cdft::RdaTarget target = cdft::rda_target_from_string(rda_rule);
                // The strict bulk RDA is the definition: the model's DCF at rho_r, rho_r the only free thing.  An
                // amplitude (a target rule, a scale, an added tail) makes it another functional -- see the 1D constructor.
                if (cdft::bulk_reference_from_model(rung)
                    && (target != cdft::RdaTarget::kNone || rda_scale != 1.0 || rda_add != 0.0 || !rda_add_vec.empty()))
                    throw std::invalid_argument(
                        std::string("mof: ") + cdft::name(rung) + " is the bulk RDA as DEFINED (the model's DCF at rho_r, "
                        "rho_r the only free thing); --rda-rule/--rda-pore/--rda-scale/--rda-add/--rda-add-vec set an amplitude, which "
                        "makes it a different functional (the TC-quad-kernel class) -- use --eos 2 --dcf 1 with them");
                if (rda_form != "add" && rda_form != "mul") throw std::invalid_argument("mof: --rda-form is add or mul");
                const cdft::RdaForm form = rda_form == "add" ? cdft::RdaForm::kAdd : cdft::RdaForm::kMul;
                if (target != cdft::RdaTarget::kNone) {
                    std::unique_ptr<cdft::TailBackend> bare = std::make_unique<cdft::TailConvolution3D>(g, model, r_cut);
                    const cdft::RdaAmplitude amp = cdft::rda_amplitude(model, *b.rda_tail, *bare, target, form,
                                                                       rda_span_lo, rda_span_hi);
                    cdft::print_rda_amplitude(amp, nsp, rda_rule.c_str(), form, "A^3");
                    b.rda_tail = cdft::apply_rda_amplitude(std::move(b.rda_tail), std::move(bare), amp, nsp);
                }
                if (rda_scale != 1.0) {
                    b.rda_tail = std::make_unique<cdft::ScaledTailBackend>(std::move(b.rda_tail), rda_scale);
                    std::printf("      rda-scale: uniform amplitude x %.10f\n", rda_scale);
                }
                if (rda_add != 0.0 && !rda_add_vec.empty())
                    throw std::invalid_argument("mof: --rda-add and --rda-add-vec are alternatives: give one");
                if (!rda_add_vec.empty()) {
                    const std::vector<double> bpair = cdft::rda_pair_upper(rda_add_vec, nsp, "--rda-add-vec");
                    b.rda_tail = std::make_unique<cdft::SumTailBackend>(
                        std::move(b.rda_tail), std::make_unique<cdft::PairScaledTailBackend>(
                            std::make_unique<cdft::TailConvolution3D>(g, model, r_cut), nsp, bpair));
                    for (int i = 0; i < nsp; ++i)
                        for (int j = i; j < nsp; ++j)
                            std::printf("      rda-add-vec [%d%d]: + %.10f x u_tail (k = 0 moves by that times M)\n",
                                        i, j, bpair[static_cast<std::size_t>(i * nsp + j)]);
                } else if (rda_add != 0.0) {
                    b.rda_tail = std::make_unique<cdft::SumTailBackend>(
                        std::move(b.rda_tail), std::make_unique<cdft::ScaledTailBackend>(
                            std::make_unique<cdft::TailConvolution3D>(g, model, r_cut), rda_add));
                    std::printf("      rda-add: uniform + %.10f x u_tail\n", rda_add);
                }
                if (rda_mayer && !rda_mayer_first) apply_mayer();
                if (rda_tdiff && !rda_tdiff_first) apply_tdiff();
            }
        }
        // By CLASS, not by member.  A rung left off a member list here gets M = 0, which
        // deletes its quadratic form silently -- this branch hit that on the 1D side.
        // The cRDA reads the same ladder, at one global density.
        if (cdft::uses_field_kernel(rung) || cell_rda_rung_selected) {
            // The 3D path injects its own backends, so it also owns the
            // readiness question -- but it asks it through the SAME builder the
            // 1D constructor uses, rather than a second copy of the node list.
            // Two call sites, one contract; the alternative is a rung whose
            // ladder is chosen one way on one geometry and another way on the
            // other, which is what this used to be.
            // ── the SEPARABLE rung, when the model offers one ────────────
            //
            // FMSA's c1 is a finite sum of (power x exponential) on finitely many
            // pieces, with the pieces and rates independent of density, so the kernel
            // can be written on a FIXED basis: no ladder, no ceiling, no clamping and
            // no interpolation in r.  A model that cannot do that -- the exact MSA's
            // core has no such basis, and a mean-field tail has no density dependence
            // to separate -- declines, and the ladder below runs unchanged.
            //
            // ⚠ It is SLOWER per functional evaluation, not faster: measured on a 52^3
            // grid, 2.9 s against the ladder's 1.3 s, because the coefficients are
            // dense (every one of the 212 contributes at every cell) while the ladder's
            // blend is local (2^ns corners).  What it buys is the removal of an entire
            // class of failure -- the C0 kink's residual floor, the ceiling, the
            // coverage question, the clamping -- each of which cost a day's debugging.
            // So it is opt-in, and the flag says what the trade is.
            // ── the cRDA on the EXACT kernel ──────────────────
            //
            // FMSA's c1 as a finite sum of closed-form scalars times fixed kernels:
            // the weights g_p(sigma) come with an exact jet, so the rung reads its
            // kernel at the global state with no window and no ladder.  Keys are
            // symmetrised, which is exact for these rungs (they see the kernel only
            // through the quadratic forms Phi_m) and only for them -- see
            // make_finite_rank_cell_rda.
            bool frk_ok = false;
            if (cell_exact) {
#ifdef CDFT_HAVE_FMSA
                const auto* fmx = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
                if (!fmx)
                    throw std::runtime_error("mof: --cell-exact needs the FMSA bulk model "
                                             "(--bulk 1): the finite-rank form is FMSA's");
                cdft::make_finite_rank_cell_rda(g, fmx->model(), r_cut, b.wda_tables,
                                            b.separable_weights, b.wda_rho_nodes);
                std::printf("  exact     cell RDA on FMSA's finite-rank kernel: %zu symmetrised "
                            "tables (keys + exterior), no window, no ladder\n",
                            b.wda_tables.size());
                frk_ok = true;
#else
                throw std::runtime_error("mof: --cell-exact needs the FMSA adapter in this build");
#endif
            }
            sep_ok = false;
#ifdef CDFT_HAVE_FMSA
            if (const auto* fm = want_finite ? dynamic_cast<const cdft::FmsaBulkModel*>(&model)
                                             : nullptr) {
                cdft::FiniteRankCompression comp;
                comp.eps = finite_eps;
                b.wda_exact_ray = want_exact_ray;
                b.wda_exact_ray_bands = !ray_nodes_fixed;
                b.wda_exact_ray_closed = !ray_nodes_fixed;
                if (static_cast<int>(want_exact_scc) + want_exact_snn + want_exact_spin > 1)
                    throw std::runtime_error("mof: --wdaexact-scc, --wdaexact-snn and --wdaexact-spinodal are three "
                                             "different constraints; only one can be held "
                                             "(MIXTURE_WDA_VERSIONS.md §4.F, §4.I)");
                b.wda_exact_n0min.on = want_exact_n0min
                                    || (n0min_eta_given && !want_exact_scc && !want_exact_snn && !want_exact_spin);
                b.wda_exact_n0min.fit.eta_max = n0min_eta;
                b.wda_exact_s0.on = want_exact_scc || want_exact_snn || want_exact_spin;
                b.wda_exact_s0.quantity = want_exact_spin ? cdft::HessianProjection::S0Quantity::kSpinodal
                                        : want_exact_snn  ? cdft::HessianProjection::S0Quantity::kSnn
                                                          : cdft::HessianProjection::S0Quantity::kScc;
                b.wda_exact_s0.fit.eta_max = n0min_eta;
                b.wda_exact_stationary_gauge = want_exact_gauge;
                // kWDAfe on kWDA (a mixture, the default since 2026-11-27): kWDA's N0-min bulk is f_K
                const bool refree_on_kwda = !refree_shape.empty() && ns > 1 && !refree_projection;
                if (refree_on_kwda) {
                    b.wda_exact_n0min.on = !want_exact_ray;   // kWDAfe_ray_S?: kWDA_ray's ray bulk instead
                    b.refree_on_kwda = true;
                    // ww on a mixture: the EXPLICIT diagonal shape S = diag(W_i * W_i) (kWDAfe_n0min_Swwdiag, user 2026-11-29)
                    b.refree_shape_diagonal = refree_shape == "ww";
                }
                if (refree_projection && (refree_shape.empty() || ns < 2))
                    throw std::runtime_error("mof: --refree-projection selects the mixture kWDAfe's compatible-projection "
                                             "construction: it needs --refree and two or more species");
                finite_ok = cdft::make_finite_rank_rung(g, fm->model(), r_cut, b.wda_tables,
                                                        b.separable_weights, b.wda_rho_nodes, &comp,
                                                        finite_keys ? fmsa_frk::Basis::kKeys
                                                                    : fmsa_frk::Basis::kChannels);
                if (!finite_ok)
                    throw std::runtime_error(
                        "mof: --wdafinite: the finite-rank key tables are not symmetric for this "
                        "model, so the kMfBulk_ModelWtd_dBulk adjoint would be wrong; refusing.");
                if (!refree_shape.empty()) {
                    if (!refree_on_kwda) b.refree_spectral = cdft::make_refree_spectral(g);
                    if (refree_shape == "mayer01") {
                        // the common Mayer shape: the CH4-CO2 cross pair (0, 1) for a mixture, the fluid's own for one species
                        b.refree_shape = cdft::make_mayer_shape_3d(g, fm->model(), model, r_cut, 0, ns > 1 ? 1 : 0);
                    } else if (refree_shape == "sstar") {
                        std::vector<double> rep;
                        // kWDAfe on kWDA: S_*'s zero-density route residual is measured against kWDA's N0-min bulk --
                        // the same f_K Phi_R carries (user 2026-11-27: whichever f_K, the same one) -- from the same fit
                        // the Functional makes (target Sum_t lambda_t m_t, the model's d_BH, --wdaexact-n0min-eta)
                        std::vector<double> fk0;
                        if (refree_on_kwda && b.wda_exact_n0min.on)   // the ray bulk's zero-density Hessian is K(0; 0)
                            fk0 = n0min_hessian_at_zero(model, b.wda_tables, *b.separable_weights, b.wda_exact_n0min.fit);
                        b.refree_shape = cdft::make_sstar_shape_3d(g, fm->model(), model, r_cut, b.wda_tables,
                                                                   *b.separable_weights, &rep,
                                                                   refree_on_kwda ? fk0.data() : nullptr);
                        if (pass == 0 && refree_on_kwda && b.wda_exact_n0min.on)
                            std::printf("  refree S_*: M(0) = Hess f_E(0) - Hess f_K(0) with f_K = kWDA's N0-min bulk (on kWDA)\n");
                        const int np = ns * (ns + 1) / 2;
                        if (pass == 0) {
                            std::printf("  refree S_* (Codex c9b281c, Frobenius projection; keeps FMSA's B2 closure error):");
                            for (int q = 0; q < np; ++q)
                                std::printf(" pair%d M(0) %+.6e R(0) %+.6e w %.5f", q, rep[static_cast<std::size_t>(2 * q)],
                                            rep[static_cast<std::size_t>(2 * q + 1)], rep[static_cast<std::size_t>(2 * np + q)]);
                            std::printf("\n");
                        }
                    }
                }
                if (finite_eps > 0.0)
                    std::printf("  wdafinite %zu -> %zu tables (%s) by SVD at eps %.1e (every sample of the kernel "
                                "with packing <= %.2f to %.2e) -- COMPRESSED, not exact\n",
                                comp.tables_before, comp.tables_after,
                                finite_keys ? "keys" : "rank-law channels", comp.eps, comp.eta_max,
                                comp.max_sample_error);
                else
                    std::printf("  wdafinite %zu closed-form tables (%s + exterior), "
                                "weights exact at every rhobar -- no ladder\n",
                                b.wda_tables.size(),
                                finite_keys ? "transpose groups" : "rank-law channels");
            }
#endif
            if (want_finite && !finite_ok) {
#ifdef CDFT_HAVE_MSA_EXACT
                const auto* mx = dynamic_cast<const cdft::MsaExactBulkModel*>(&model);
                if (mx) {
                    std::vector<Eigen::MatrixXd> kmat(mx->z_all().size(), Eigen::MatrixXd(ns, ns));
                    for (std::size_t t = 0; t < kmat.size(); ++t)
                        for (int i = 0; i < ns; ++i)
                            for (int j = 0; j < ns; ++j)
                                kmat[t](i, j) = mx->k_all()[t][static_cast<std::size_t>(i * ns + j)];
                    double rho_bulk = 0.0;
                    for (int i = 0; i < ns; ++i) rho_bulk += model.bulk_density(i);
                    if (!(rho_bulk > 0.0))
                        throw std::runtime_error("mof: exact MSA theta ladder needs positive bulk density");
                    std::vector<double> xcomp(static_cast<std::size_t>(ns));
                    for (int i = 0; i < ns; ++i)
                        xcomp[static_cast<std::size_t>(i)] = model.bulk_density(i) / rho_bulk;
                    const double top = cdft::build_wda_ladder(model, lad).top_scale() * rho_bulk;
                    msa_theta_top = top;
                    msa_theta_rho_bulk = rho_bulk;
                    const cdft::LadderBridge bridge = gap_bridge == "none" ? cdft::LadderBridge::kRefuse
                        : gap_bridge == "linear" ? cdft::LadderBridge::kLinear
                                                  : cdft::LadderBridge::kCubic;
                    if (gap_bridge == "quintic" && pass == 0)
                        std::printf("  wdafinite gapbridge=quintic bridges the bulk table; "
                                    "the theta ladder uses cubic\n");
                    cdft::ExactMsaRung er = cdft::make_exact_msa_rung_3d(
                        g, mx->sigma_all(), mx->z_all(), kmat, r_cut, xcomp, top,
                        table.finite.msa_theta_nodes, 0.0,
                        finite_eps > 0.0 ? finite_eps : 1e-12, bridge);
                    if (!er.weights)
                        throw std::runtime_error(
                            "mof: --wdafinite: exact MSA has no root on part of the theta ladder "
                            "and --gapbridge none; choose linear|cubic or use the kernel ladder.");
                    const auto& report = er.weights->report();
                    std::printf("  wdafinite exact MSA: %zu keys -> %d FFT tables, theta ladder %d nodes "
                                "(%d solved, %d descended, %d bridged); %s\n",
                                er.keys, er.rank, report.nodes, report.solved, report.descended,
                                report.bridged, table.finite.per_cell ? "per-cell roots" : "spline weights");
                    if (ns > 1) {
                        std::printf("  wdafinite theta ray composition");
                        for (double xi : xcomp) std::printf(" %.6f", xi);
                        std::printf("; local composition changes are approximated by this ray%s\n",
                                    table.finite.per_cell ? " only in the SVD table compression"
                                                          : " in theta and SVD table compression");
                    }
                    b.wda_tables = std::move(er.tables);
                    if (table.finite.per_cell) b.separable_weights = er.make_per_cell();
                    else                       b.separable_weights = std::move(er.weights);
                    b.wda_rho_nodes.assign(b.wda_tables.size(), 0.0);
                    finite_ok = true;
                }
#endif
            }
            // --cell-exact and --wdafinite each already built the tables; separable is the fallback.
            if (want_separable && !frk_ok && !finite_ok) {
#ifdef CDFT_HAVE_FMSA
                const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
                if (fm) {
                    // The same ceiling the ladder would use: min(scale_max, eta
                    // budget), so the table covers what the profile actually visits.
                    // `lad`, not `use`: `use` is the SCOUT's coarse spec, and its
                    // ceiling is not the tuned one.  With --load-ladder this is the
                    // ceiling a previous point already measured.
                    double top = sep_top;
                    if (!(top > 0.0))
                        top = cdft::build_wda_ladder(model, lad).top_scale();
                    // FMSA's analytic reduced coefficients extend to zero.
                    // Keep the excluded-cell background in the quadratic form;
                    // a zero table floor now represents its actual state.
                    std::vector<double> slo(ns), shi(ns);
                    for (int i = 0; i < ns; ++i) {
                        slo[i] = sep_lo.empty() ? 0.0 : sep_lo[static_cast<std::size_t>(i)];
                        shi[i] = sep_hi.empty() ? top * model.bulk_density(i) : sep_hi[static_cast<std::size_t>(i)];
                    }
                    sep_top = top;
                    sep_lo = slo;
                    sep_hi = shi;
                    // One grid axis PER SPECIES.  This was the literal {sep_nodes, sep_nodes}
                    // since c31ae5b56, i.e. two axes whatever ns was, so every one-species run
                    // died in SeparableCoeffTable ("one entry per species") -- found 2026-10-11
                    // by the TableSpec A/B on the single-species P3 deck.
                    sep_ok = cdft::make_separable_rung(
                        g, fm->model(), model, r_cut, std::vector<int>(static_cast<std::size_t>(ns), sep_nodes),
                        slo, shi, b.wda_tables, b.separable_weights, cdft::SeparableDensityDomain::kNonnegative);
                    if (sep_ok) {
                        b.wda_rho_nodes.assign(b.wda_tables.size(), 0.0);
                        std::printf("  separable %zu basis tables, %d^%d coefficient "
                                    "grid over a nonnegative box, maximum top %.4g x rho_b -- no ladder\n",
                                    b.wda_tables.size(), sep_nodes, ns, sep_top);
                        std::printf("            coefficient box");
                        for (int i = 0; i < ns; ++i) std::printf(" [%.8g, %.8g]", slo[i], shi[i]);
                        std::printf(" in density units\n");
                    }
                }
#endif
                // It used to print "using the ladder" and run on: a result labelled separable that
                // was solved on the ladder.  cdft::check_table already confines --separable to the
                // FMSA mount, so getting here means the model declined after all -- refuse.
                if (!sep_ok)
                    throw std::runtime_error(
                        "mof: --separable was asked for, but the mounted model offers no separable "
                        "basis here; refusing rather than solving the ladder under a separable header");
            }
            if (!sep_ok && !frk_ok && !finite_ok) {
            b.wda_ladder = cdft::build_wda_ladder(model, use);
            for (int m = 0; m < b.wda_ladder.kept(); ++m) {
                const std::vector<double> rr(
                    b.wda_ladder.node_rho.begin() + static_cast<std::ptrdiff_t>(m) * ns,
                    b.wda_ladder.node_rho.begin() + static_cast<std::ptrdiff_t>(m + 1) * ns);
                b.wda_tables.push_back(std::make_unique<cdft::TailConvolution3D>(
                    g, model, r_cut, cdft::KernelSource::kRdaKernel, rr,
                    kernel_cache, kcache_key));
            }
            b.wda_rho_nodes = b.wda_ladder.nodes;
            if (want_exact_ladder) {
                if (table.ladder.tensor)
                    throw std::runtime_error("mof: --wdaexact-ladder runs on the ray ladder (one total-density axis); "
                                             "--wda-tensor builds a per-species grid it does not cover");
                b.separable_weights = std::make_unique<cdft::LadderRayWeights>(b.wda_ladder.nodes, b.wda_blend, ns);
                std::printf("  wdaexact  ladder weights (cdft::LadderRayWeights, %s blend in the total density), %zu nodes:",
                            b.wda_blend == cdft::WdaBlend::kHermite ? "hermite"
                            : b.wda_blend == cdft::WdaBlend::kSpline ? "spline" : "linear", b.wda_ladder.nodes.size());
                for (double v : b.wda_ladder.nodes) std::printf(" %.6e", v);
                std::printf("\n");
                b.wda_exact_n0min.on = ns > 1;
                b.wda_exact_n0min.fit.eta_max = n0min_eta;
#ifdef CDFT_HAVE_FMSA
                if (!refree_shape.empty()) {
                    // hkWDAfe-N: kWDAfe on this ladder kWDA, its route shape built as on the closed form, with S_*'s
                    // zero-density residual against THIS f_K: the ladder kernel's N0-min bulk for a mixture, its own
                    // ray integral for one species (whose Hessian at zero density is K(0; 0) of the ladder: the default)
                    const auto* fmb = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
                    if (!fmb) throw std::runtime_error("mof: hkWDAfe-N (--refree with --wdaexact-ladder) needs model = FMSA");
                    b.refree_on_kwda = ns > 1;
                    b.refree_shape_diagonal = ns > 1 && refree_shape == "ww";
                    if (refree_shape == "mayer01") {
                        b.refree_shape = cdft::make_mayer_shape_3d(g, fmb->model(), model, r_cut, 0, 1);
                    } else if (refree_shape == "sstar") {
                        std::vector<double> rep;
                        const std::vector<double> fk0 = ns > 1
                            ? n0min_hessian_at_zero(model, b.wda_tables, *b.separable_weights, b.wda_exact_n0min.fit)
                            : std::vector<double>{};
                        b.refree_shape = cdft::make_sstar_shape_3d(g, fmb->model(), model, r_cut, b.wda_tables,
                                                                   *b.separable_weights, &rep,
                                                                   fk0.empty() ? nullptr : fk0.data());
                        if (pass == 0) {
                            const int np = ns * (ns + 1) / 2;
                            std::printf("  refree S_* on the ladder kernel (M(0) against %s):",
                                        ns > 1 ? "its N0-min f_K" : "its own K(0; 0), the ray f_K");
                            for (int q = 0; q < np; ++q)
                                std::printf(" pair%d M(0) %+.6e R(0) %+.6e w %.5f", q, rep[static_cast<std::size_t>(2 * q)],
                                            rep[static_cast<std::size_t>(2 * q + 1)], rep[static_cast<std::size_t>(2 * np + q)]);
                            std::printf("\n");
                        }
                    }
                }
#endif
            }
            }
        }
        if (want_exact_ladder && (table.kernel != cdft::TableSpec::Kernel::kLadder || !b.separable_weights))
            throw std::runtime_error("mof: --wdaexact-ladder runs on the ladder's tables, but another kernel mode was asked "
                                     "for (--wdafinite / --wdaexact* / --separable / --cell-exact): pick one");
#ifdef CDFT_HAVE_FMSA
        if (want_fewda2) {
            const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(&model);
            if (!fm) throw std::runtime_error("mof: --fewda2 needs model = FMSA");
            auto setup = std::make_shared<cdft::FeWda2Setup>();
            setup->options.kappa_radius = fewda2_R;
            setup->options.kappa_beta = fewda2_b;
            setup->options.kappa_cell = fewda2_kcell;
            setup->options.s_channel = fewda_S;
            if (!fewda_S_kappaR.empty()) {
                if (!fewda_S) throw std::runtime_error("mof: --fewda-S-kappa-R needs --fewda-S");
                if (static_cast<int>(fewda_S_kappaR.size()) != ns)
                    throw std::runtime_error("mof: --fewda-S-kappa-R takes one radius per species (A)");
                for (double r : fewda_S_kappaR)
                    if (!(r > 0.0)) throw std::runtime_error("mof: --fewda-S-kappa-R radii must be positive");
                setup->options.s_kappa_radius = fewda_S_kappaR;
            }
            setup->k0 = cdft::finite_rank_k0_target(fm->model(), r_cut);
            if (!setup->k0) throw std::runtime_error("mof: --fewda2: the finite-rank tables are not available here");
            if (fewda_S && fewda_S_template.empty()) {
                if (!fewda_S_band.empty()) throw std::runtime_error("mof: --fewda-S-band needs --fewda-S-template");
                setup->core_shape = cdft::finite_rank_core_shape(fm->model());
                if (!setup->core_shape) throw std::runtime_error("mof: --fewda-S: the model's core shape is not available");
            } else if (!fewda_S_template.empty()) {
                if (!fewda_S) throw std::runtime_error("mof: --fewda-S-template needs --fewda-S");
                if (static_cast<int>(fewda_S_template.size()) != ns + 1)
                    throw std::runtime_error("mof: --fewda-S-template takes ETA and one mole fraction per species");
                if (!fewda_S_band.empty() && (fewda_S_band.size() != 2 || !(fewda_S_band[1] > fewda_S_band[0])))
                    throw std::runtime_error("mof: --fewda-S-band takes KLO,KHI with KHI > KLO (A^-1)");
                double xs = 0.0, vol = 0.0;
                for (int i = 0; i < ns; ++i) {
                    const double x = fewda_S_template[static_cast<std::size_t>(i + 1)], d = model.hs_diameter(i);
                    xs += x;
                    vol += x * (M_PI / 6.0) * d * d * d;
                }
                fewda_S_rho0.assign(static_cast<std::size_t>(ns), 0.0);
                for (int i = 0; i < ns; ++i)
                    fewda_S_rho0[static_cast<std::size_t>(i)] =
                        fewda_S_template[0] * (fewda_S_template[static_cast<std::size_t>(i + 1)] / xs) / (vol / xs);
                std::string why;
                setup->core_shape = cdft::finite_rank_core_shape_template(
                    fm->model(), fewda_S_rho0, fewda_S_band.empty() ? 0.0 : fewda_S_band[0],
                    fewda_S_band.empty() ? 0.0 : fewda_S_band[1], &why);
                if (!setup->core_shape) throw std::runtime_error("mof: --fewda-S-template: " + why);
            }
            b.fewda2 = setup;
        }
#else
        if (want_fewda2) throw std::runtime_error("mof: --fewda2 needs the FMSA adapter (CDFT_HAVE_FMSA)");
#endif
        const cdft::BulkModel* model_for_F = &model;
        if (refree_bulk_n0min) {
            if (refree_shape.empty() || ns < 2)
                throw std::runtime_error("mof: --refree-bulk-n0min is the mixture control kWDAfe_SxN0: it needs --refree "
                                         "and two or more species");
            if (!refree_projection)
                throw std::runtime_error("mof: --refree-bulk-n0min is a control of the compatible-projection construction "
                                         "(--refree-projection); on kWDA (the default) the same bulk gives df = 0, i.e. "
                                         "kWDA itself");
            if (!b.separable_weights || b.wda_tables.empty())
                throw std::runtime_error("mof: --refree-bulk-n0min: no finite-rank tables to project");
            // the SAME target and options as kWDA's N0-min bulk (Functional, wdaexact_n0min): K0 = Sum_t lambda_t m_t
            // from these finite-rank tables, fitted on eta <= --wdaexact-n0min-eta with the default options
            const std::size_t T = b.wda_tables.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
            if (b.separable_weights->size() != T)
                throw std::runtime_error("mof: --refree-bulk-n0min: weights and tables disagree in count");
            std::vector<double> mom(T * ns2);
            for (std::size_t t = 0; t < T; ++t)
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j)
                        mom[t * ns2 + static_cast<std::size_t>(i * ns + j)] = b.wda_tables[t]->moment(i, j);
            const cdft::SeparableWeights* sw = b.separable_weights.get();
            std::vector<double> lam_fit(T);
            const cdft::HessianProjection::Target K0_of = [&](const double* rho, double* K0) {
                sw->eval(rho, lam_fit.data(), nullptr, nullptr);
                std::fill(K0, K0 + ns2, 0.0);
                for (std::size_t t = 0; t < T; ++t)
                    for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam_fit[t] * mom[t * ns2 + q];
            };
            std::vector<double> diam(nsz);
            for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model.hs_diameter(i);
            cdft::HessianProjection::Options po;
            po.eta_max = n0min_eta;
            auto proj = std::make_unique<cdft::HessianProjection>(diam, po, K0_of);
            Fp.reset();   // the previous pass's Functional refers to the previous wrapper
            bulk_n0min = std::make_unique<cdft::ProjectedBulkModel>(model, std::move(proj));
            model_for_F = bulk_n0min.get();
            if (pass == 0) {
                const cdft::HessianProjection& P = bulk_n0min->projection();
                std::vector<double> rb(nsz), mu(nsz);
                for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
                bulk_n0min->beta_f_tail_grad(rb.data(), mu.data());
                std::printf("  refree    bulk = kWDA's N0-min Hessian projection (control kWDAfe_SxN0, --refree-bulk-n0min): "
                            "degree %d, %zu fit points on eta <= %.3g, fit residual %.3e; tail beta mu at the reservoir",
                            P.degree(), P.fit_points(), P.eta_max(), P.fit_residual());
                for (double v : mu) std::printf(" %+.12e", v);
                std::printf("\n");
            }
        }
        Fp = std::make_unique<cdft::Functional>(
            g, *model_for_F, Vt, flavour, std::move(b),
            cdft::Boundary::Kind::kPeriodic, vext_cut,
            want_fewda2 ? cdft::TailTreatment::kModelWtd2_Pot_dRho_ResMf
            : want_ca ? cdft::TailTreatment::kRayWtd_NoKernel_NoQuad
                        : !refree_shape.empty() ? cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet
                        : want_exact ? cdft::TailTreatment::kCompressSmth_ModelAllRho_dSmthSet : rung,
            // The ternary is gone for the same reason as in slit: `--matrix-weight` sets the
            // coupling axis when it is parsed, so tail_weight() already answers
            // kTarazonaMatrix.  One source of truth, checked rather than second-guessed.
            in.model.tail_weight(), n3_wall_t, n3_wall_k);
        Fp->set_fmt_cubic(fmt_cubic);
        if (!impulse_file.empty()) {
            const cdft::Functional& Fi = *Fp;
            if (!uniform_rho.empty() && static_cast<int>(uniform_rho.size()) != ns)
                throw std::runtime_error("mof: --uniform-rho takes one density per species");
            for (int c = 0; c < g.n(); ++c)
                for (int i = 0; i < ns; ++i)
                    if (!Fi.active(c, i))
                        throw std::runtime_error("mof: --impulse-response needs every cell active (cell " + std::to_string(c)
                                                 + " is not): give --vext-cut 1e300");
            cdft::Field u = g.make_field(ns, 0.0);
            for (int c = 0; c < g.n(); ++c)
                for (int i = 0; i < ns; ++i)
                    u[g.index(c, i)] = uniform_rho.empty() ? model.bulk_density(i) : uniform_rho[static_cast<std::size_t>(i)];
#ifdef CDFT_HAVE_FMSA
            // the f_E table box was sized from the reservoir; a denser uniform state would be refused, so widen it to
            // 1.25 x that state first (the Functional reads the box at every evaluation)
            if (!uniform_rho.empty() && fmsa) {
                std::vector<double> lo(static_cast<std::size_t>(ns)), hi(static_cast<std::size_t>(ns)),
                    want(static_cast<std::size_t>(ns));
                if (fmsa->tail_table_box(lo.data(), hi.data())) {
                    bool widen = false;
                    for (int i = 0; i < ns; ++i) {
                        const std::size_t ii = static_cast<std::size_t>(i);
                        want[ii] = std::max(hi[ii], 1.25 * uniform_rho[ii]);
                        widen = widen || want[ii] > hi[ii];
                    }
                    if (widen && !fmsa->retune_tail_table(want.data()))
                        throw std::runtime_error("mof: --uniform-rho lies outside the f_E table and the model could not widen it");
                    if (widen) {
                        fmsa->tail_table_box(lo.data(), hi.data());
                        std::printf("  impulse   f_E table box widened for the uniform state: top");
                        for (double h : hi) std::printf(" %.4g", h);
                        std::printf("\n");
                    }
                }
            }
#endif
            std::FILE* fo = std::fopen(impulse_file.c_str(), "w");
            if (!fo) throw std::runtime_error("mof: cannot write " + impulse_file);
            std::fprintf(fo, "# H applied to a unit impulse at cell 0 of species c, uniform state");
            for (int i = 0; i < ns; ++i) std::fprintf(fo, " %.12e", u[g.index(0, i)]);
            std::fprintf(fo, "; cell measure %.12e\n%d %d %d %d\n", g.cell_measure(), g.nx(), g.ny(), g.nz(), ns);
            for (int c = 0; c < ns; ++c) {
                cdft::Field v = g.make_field(ns, 0.0), Hv;
                v[g.index(0, c)] = 1.0;
                Fi.hessian_vector(u, v, Hv);
                for (int a = 0; a < ns; ++a)
                    for (int k = 0; k < g.n(); ++k) std::fprintf(fo, "%.17e\n", Hv[g.index(k, a)]);
            }
            std::fclose(fo);
            std::printf("  impulse   H(impulse) at the uniform state written to %s (column c, then species a, then cell)\n",
                        impulse_file.c_str());
            return 0;
        }
        if (fmt_n3_cap > 0.0) Fp->set_fmt_n3_cap(fmt_n3_cap);   // refuses, by name, every rung it is not certified on
        if (want_exact || (!refree_shape.empty() && ns > 1 && !refree_projection))
            std::printf("  wdaexact  %s\n", Fp->wda_exact_report().summary().c_str());
        if (want_fewda2 && pass == 0) {
            std::printf("  fewda2    kModelWtd2_Pot_dRho_ResMf (feWDA2): kappa R =");
            for (double v : fewda2_R) std::printf(" %.10g", v);
            std::printf(", b =");
            for (double v : fewda2_b) std::printf(" %.10g", v);
            std::printf(" (%s kernels); m channel W(d_i) (%s); N0 residual %.6e\n", fewda2_kcell ? "cell" : "Fourier",
                        wda_weights_opt == "cell" ? "cell" : "Fourier", Fp->fewda2()->projection_residual());
            if (fewda_S)
                std::printf("  fewda S   S channel ON: E_S = Sum [1/2 rho kappa(s) (S * rho) - 1/2 s kappa(s) s], S = the model's "
                            "core shape K_core(k)/K_core(0) in the vacuum limit (rho0 = 1e-8 per species)\n");
            if (fewda_S && !fewda_S_kappaR.empty()) {
                std::printf("  fewda S   AMPLITUDE SPHERE (feWDA_S[L]): kappa(a), a_i = W(L_i) (*) rho_i, L =");
                for (double v : fewda_S_kappaR) std::printf(" %.10g", v);
                std::printf(" A; E_S = Sum [1/2 Sum_ij kappa_ij(a) (rho_i (S_ij * rho_j) - s_i s_j)]\n");
            }
            if (fewda_S && !fewda_S_template.empty()) {
                std::printf("  fewda S   DIAGNOSTIC TEMPLATE: S = K_core(k; rho0)/K_core(0; rho0) at eta %.10g, rho0 =",
                            fewda_S_template[0]);
                for (double v : fewda_S_rho0) std::printf(" %.10e", v);
                std::printf(" A^-3");
                if (!fewda_S_band.empty())
                    std::printf(", only for %.10g <= k <= %.10g A^-1 (vacuum shape elsewhere)", fewda_S_band[0], fewda_S_band[1]);
                std::printf("; the vacuum-limit line above does not apply\n");
            }
        }
        // the short name (NAMING.md section 10): one species kWDAfe_S?, a mixture on kWDA kWDAfe_n0min_S?, the archived
        // compatible-projection construction kWDAfe_cp_S? (2026-11-27)
        // 2026-11-29: the Mayer family renamed (Sx -> Smayer, SM -> Smayer01); the archived name is printed beside it
        const std::string fk_q = ns < 2 ? "" : refree_projection ? "cp_" : want_exact_ray ? "ray_" : "n0min_";
        const std::string old_s = refree_shape == "sstar" ? "Sx" : refree_shape == "mayer01" ? "SM" : "";
        const std::string refree_name =
            std::string(refree_shape == "sstar" ? "S_mayer (S_*)" : refree_shape == "mayer01" ? "Mayer pair 0-1" : "w * w")
            + " (" + (refree_shape == "ww" && (ns < 2 || refree_projection) ? "control " : "")
            + (want_exact_ladder ? "hkWDAfe-N on the ladder kernel: " : "") + "kWDAfe_" + fk_q +
            (refree_shape == "sstar" ? "Smayer" : refree_shape == "mayer01" ? "Smayer01"
             : ns > 1 && !refree_projection ? "Swwdiag" : "Sww") +
            (refree_bulk_n0min ? "N0" : "") +
            (old_s.empty() ? std::string() : "; archived name kWDAfe_" + fk_q + old_s + (refree_bulk_n0min ? "N0" : "")) + ")";
        if (!refree_shape.empty() && pass == 0)
            std::printf("  refree    kModelSmth_ModelAllRho_dSmthSet (%s): bulk = %s, route shape "
                        "S = %s, no reference density%s%s\n",
                        refree_bulk_n0min ? "CONTROL kWDAfe_SxN0, not a method" : "kWDAfe",
                        refree_bulk_n0min ? "kWDA's N0-min Hessian projection (cdft::ProjectedBulkModel), NOT the model's "
                                            "beta_f_tail"
                                          : "the model's beta_f_tail",
                        refree_name.c_str(),
                        ns > 1 ? "; mixture: " : "",
                        ns > 1 ? (refree_projection ? Fp->refree_mixture_report().c_str()
                                                    : want_exact_ray
                                                          ? "ON kWDA (2026-11-27): kWDA's ray channels and per-species "
                                                            "sphere weights, f_K = kWDA_ray's ray bulk (wdaexact line "
                                                            "above), Phi_R carries f_E - f_K"
                                                          : "ON kWDA (2026-11-27): kWDA's ray channels and per-species "
                                                            "sphere weights, f_K = kWDA's N0-min bulk (wdaexact line "
                                                            "above), Phi_R carries f_E - f_K") : "");
        t_build += seconds_since(t0);
        if (wda_radius > 0.0) {
            // Print what was APPLIED, never what was asked for -- see slit.cpp and
            // set_tail_radius_scale.  The setter knows; this reads its answer.
            // ⭐ No "REQUESTED but NOT APPLIED" branch: the parser refused every shape that has
            //    no radius, so a radius reaching here is a radius that applies.
            const bool radius_applied = Fp->set_tail_radius_scale(wda_radius);
            if (!radius_applied)
                throw std::logic_error(
                    "mof: the radius reached a weight that cannot honour it. The parser refuses "
                    "that combination, so this is an engine inconsistency, not a user error.");
            std::printf("  radius    the weight averages over the sphere of radius %.4f x d"
                        "  (0.5 is FMT's own w3, 1.0 the archived prototype's w_cor)%s\n",
                        wda_radius,
                        in.model.weight.specified ? "" : "  [default, not asked for; 1.0 d since 2026-10-06, was 0.5 d]");
        }
        if (wda_weights_opt == "cell" && !Fp->set_tail_sphere_cell(true)) {
            // An explicit --wda-weights cell that cannot be honoured is an error.  The global
            // --weights cell applies to every kernel that HAS a cell form and says which did not.
            if (wda_weights_given)
                throw std::runtime_error(
                    "mof: --wda-weights cell builds the SPHERE weight's kernel from cell integrals, "
                    "and this --wda-shape has no sphere (only `sphere` does).");
            static bool said = false;   // this block runs once per functional built; say it once
            if (!said)
                std::printf("  weights   --weights cell: NOT applied to the tail -- it has no sphere kernel "
                            "(only --wda-shape sphere does) and keeps its single discretisation\n");
            said = true;
        }
        if (kernel_local) {
            Fp->set_kernel_local(true);
            std::printf("  klocal    the ladder's convolutions are replaced by their "
                        "k = 0 moments; the kernel channel is LOCAL\n");
        }
        if (!mu_shift.empty()) {
            if (static_cast<int>(mu_shift.size()) != ns)
                throw std::invalid_argument("mof: --mu-shift takes one value per species");
            if (!fixed_n.empty())
                throw std::invalid_argument("mof: --mu-shift with --fixed-n is not defined: the fixed-N report reads the "
                                            "chemical potential back against the unshifted reservoir");
            Fp->set_mu_shift(mu_shift);
            std::printf("  mu shift  ON: the solved equation and betaOmega use beta mu_i -");
            for (int i = 0; i < ns; ++i) std::printf("%s %+.12e", i ? "," : "", mu_shift[static_cast<std::size_t>(i)]);
            std::printf("  (PREREG_scvar); the reservoir printed below is unshifted\n");
        }
        const cdft::Functional& F = *Fp;

        // ⭐ THE RESERVOIR, every run.
        //
        // beta mu is what DEFINES the ensemble -- every grand-canonical solution is
        // a root of mu_i(N) = mu_res,i -- and until 2026-09-23 `mof` never printed
        // it at all, while `slit` printed it only in its bulk-only mode, which
        // solves no profile.  A peer auditing whether a converged fixed-N state was
        // the grand-canonical one therefore had to BUILD a two-run calibration to
        // recover a number the functional had held all along.  It is also the
        // number a partially constrained solve owes the reader, since a FREE
        // species' mu is exactly this by construction.
        for (int i = 0; i < ns; ++i)
            std::printf("            [%d] reservoir beta mu = %+.12f\n", i, F.bulk_mu(i));

        // ── kModelScCell_ModelScCell_dCell reads FMSA's free-energy TABLE at one state ─────────
        //
        // The table's box USED to top out at 6 rho_b per species, and in a MOF
        // cell the global state sigma = rhohat N_s/N runs well past that -- where
        // the spline EXTRAPOLATES cubically.  mof only ever REPORTED that (the
        // "tail table ... outside" line) and never widened the box; slit widened
        // it, driven by the solver's PATH.  Since 2026-09-15 both apps do both
        // things: the box is sized by its corner packing fraction with no rho_b
        // clamp, and this rule -- after a pass, if sigma was outside the box
        // anywhere along the path, rebuild to reach 1.25 x the path's peak and
        // solve again -- runs for EVERY rung that reads the table, not just the
        // cell-average ones.  `--no-tail-retune` and `--fmsa-box-legacy` go back.
        // See CELL_RDA.md.
        auto cell_box_retune = [&](const char* when) -> bool {
            cdft::BulkModel* table_model = nullptr;
#ifdef CDFT_HAVE_FMSA
            if (fmsa) table_model = fmsa.get();
#endif
#ifdef CDFT_HAVE_MSA_EXACT
            if (msa_exact) table_model = msa_exact.get();
#endif
            if (!table_model || pass >= cell_passes) return false;
            // ⚠ This is an opt-OUT gate since 2026-09-15.  It used to carry a rung
            // whitelist (the cRDA rungs only); now every rung that
            // reads the table gets the same path-driven widening `slit` has always
            // done, and `--no-tail-retune` is the way back.
            if (!tail_retune) return false;
            const cdft::Functional::TailTableReport tt = F.tail_table_report(rho);
            if (!tt.applies) return false;
            const std::vector<double>& seen = F.peak_rhobar_seen();
            std::vector<double> lo0(static_cast<std::size_t>(ns)), hi0(static_cast<std::size_t>(ns));
            table_model->tail_table_box(lo0.data(), hi0.data());
            // The HIGH side only: below the box (rhobar < 0, the d/2 weights) a wider top changes
            // nothing there, and a request of 1.25 x a peak that is still inside would grow the box
            // -- and move the answer -- for a state that never left it at the top.
            bool outside = tt.outside_high > 0;
            for (std::size_t i = 0; i < seen.size() && i < hi0.size(); ++i)
                if (seen[i] > hi0[i]) outside = true;
            if (!outside) return false;
            std::vector<double> want(static_cast<std::size_t>(ns));
            for (std::size_t i = 0; i < want.size(); ++i)
                want[i] = 1.25 * std::max(tt.peak[i], i < seen.size() ? seen[i] : 0.0);
            if (!table_model->retune_tail_table(want.data())) {
                std::printf("  tail box  %s: the state left the free-energy table (%.2f x its "
                            "edge) and the model could NOT widen it -- the answer extrapolates\n",
                            when, tt.overshoot());
                return false;
            }
            std::vector<double> lo1(static_cast<std::size_t>(ns)), hi1(static_cast<std::size_t>(ns));
            table_model->tail_table_box(lo1.data(), hi1.data());
            // tt is read at the profile the pass ended on, which after a refused trial step is NOT the point that
            // left the box; the path's peak (peak_rhobar_seen) is printed beside it (checks 2026-11-28)
            std::printf("  tail box  %s: the final profile reads the table at %.2f x its edge; the path's peak s",
                        when, tt.overshoot());
            for (std::size_t i = 0; i < seen.size(); ++i) std::printf(" %.4g", seen[i]);
            std::printf(" against box top");
            for (double h : hi0) std::printf(" %.4g", h);
            std::printf(" -> box top");
            for (double h : hi1) std::printf(" %.4g", h);
            std::printf(" (%d nodes per species), re-solving\n",
                        in.model.bulk_kind() == cdft::ModelSpec::BulkKind::kMsaExact
                            ? in.model.table.msa.nodes : in.model.table.fmsa.nodes);
            ++ladder_passes;
            return true;
        };
        auto theta_ladder_retune = [&](const char* when) -> bool {
            if (!want_finite || !want_msa_exact || table.finite.per_cell || pass >= wda_passes)
                return false;
            const double excursion = F.separable_excursion();
            if (!(excursion > 0.0)) return false;
            const double old_scale = lad.scale_max;
            lad.scale_max = std::max(old_scale * 1.25,
                                     1.15 * (msa_theta_top + excursion) / msa_theta_rho_bulk);
            const double new_top = cdft::build_wda_ladder(model, lad).top_scale() * msa_theta_rho_bulk;
            if (!(new_top > msa_theta_top * (1.0 + 1e-10))) {
                lad.scale_max = old_scale;
                std::printf("  theta     %s: the ladder was exceeded, but its packing cap "
                            "prevents a wider table\n", when);
                return false;
            }
            std::printf("  theta     %s: ladder exceeded by %.3g in density; "
                        "scale_max %.4g -> %.4g, re-solving\n",
                        when, excursion, old_scale, lad.scale_max);
            ++ladder_passes;
            return true;
        };

        t0 = std::chrono::steady_clock::now();
        // rho carries ACROSS passes on purpose: the previous solution is a much
        // better start than the bulk profile, and grid, mask and reservoir are
        // identical from one pass to the next.
        if (pass == 0) {
            rho = F.bulk_profile();
            if (!load_rho.empty()) {
                read_profile(load_rho, n, ns, rho, "--load-rho");
                std::printf("  start     continued from %s\n", load_rho.c_str());
                zero_excluded_cells(F, g, ns, rho, "--load-rho");
            } else if (init_dense > 0.0) {
                // rho_liq * exp(-beta V), NOT a flat fill.
                //
                // A flat fill was the first version and it converged from
                // nowhere.  `active` admits cells with beta V up to the
                // exclusion cut (50 by default), where the equilibrium density
                // is rho_b e^-50; setting those to a LIQUID density starts the
                // solve more than twenty orders of magnitude away from its own
                // answer, in the cells where the functional is stiffest.
                //
                // The ideal-gas profile at liquid density has none of that: it
                // is bounded by rho_liq, it is exact wherever the fluid is
                // dilute, and it puts the density where the field actually
                // allows it -- which is what "a filled pore" means.
                for (int k2 = 0; k2 < g.n(); ++k2)
                    for (int i = 0; i < ns; ++i) {
                        if (!F.active(k2, i)) continue;
                        const double bv = Vt.beta_v(i, g.position(k2));
                        rho[g.index(k2, i)] =
                            init_dense * std::exp(-std::max(0.0, bv));
                    }
            }
        }
        cdft::SolveOptions o;
        o.kind = solver_kind;
        o.minres = want_minres;
        o.forcing = forcing;
        if (inner_override > 0) o.newton_max_inner = inner_override;
        if (!fixed_n.empty()) {
            if (static_cast<int>(fixed_n.size()) != ns)
                throw std::runtime_error(
                    "--fixed-n has " + std::to_string(fixed_n.size())
                    + " values for " + std::to_string(ns) + " species.");
            int n_fixed = 0;
            for (double x : fixed_n) if (x > 0.0) ++n_fixed;
            if (n_fixed == 0)
                throw std::runtime_error(
                    "--fixed-n marks EVERY species free, which is the grand-canonical"
                    " run you get by omitting the flag -- but it would set the canonical"
                    " machinery running with nothing to constrain.  Drop the flag.");
            // Say WHICH, every run.  A partial mask changes the ensemble per species,
            // and a reader who sees only "fixed N" cannot tell which ones were held.
            std::printf("  fixed N   holding %d of %d species:", n_fixed, ns);
            for (int i = 0; i < ns; ++i)
                if (fixed_n[static_cast<std::size_t>(i)] > 0.0)
                    std::printf(" [%d] N = %.6f", i, fixed_n[static_cast<std::size_t>(i)]);
                else
                    std::printf(" [%d] FREE (mu = reservoir)", i);
            std::printf("\n");
            o.fixed_n = fixed_n;
            // Say it.  This used to replace the solver the user named with no message at all, so a
            // log headed `--solver anderson --fixed-n ...` recorded a run Anderson never made.
            if (solver_kind != cdft::SolverKind::kNewton)
                std::printf("  solver    --fixed-n uses NEWTON in mof; --solver %s is IGNORED "
                            "for this run\n", solver_name.c_str());
            // ⚠ NOT because it is the only path that projects -- Picard and
            // Anderson also honour the constraint (src/solver.cpp); CG and
            // FIRE explicitly refuse it. SolveOptions::fixed_n says the
            // fixed-point solvers can work near a
            // fold.  This app forces Newton anyway; the comment that used to claim
            // exclusivity was simply false.
            o.kind = cdft::SolverKind::kNewton;
        }
        ran = o.kind;
        o.tolerance = (tol_override > 0.0) ? tol_override : 1e-11;
        o.max_iterations = 2000;
        // The SCOUT is meant to be cheap.  Measured: a scout that is going to
        // fail runs the full 2000-iteration budget and burns 423 s -- longer
        // than the real solve it exists to make cheaper.  Its answer is a
        // rhobar RANGE, which a partially converged profile already gives, so
        // cap it and let the fallback build the real table sooner.
        if (scouting) o.max_iterations = 60;
        // ── PRE-SOLVE coverage, printed UNCONDITIONALLY ──────────────────
        // The post-solve report below speaks only when coverage has FAILED and a
        // retune is still allowed.  So a point that stalls leaves no ladder or
        // table evidence at all, and -- worse -- a point whose coverage is FINE
        // is equally silent.  Silence then means either "checked, fine" or
        // "never got that far", which are not distinguishable from outside.
        //
        // That cost a wrong diagnosis on 2026-09-15: pt19 of the rerun stalled,
        // lost five kinds of output (ladder, tail, omega, uptake, saved), and the
        // missing `ladder` lines were read as "the ladder was never built" -- the
        // causality backwards.  Printed here, before the solve, it describes the
        // state the solver STARTS from and survives any failure that follows.
        {
            const cdft::WdaCoverage pre = cdft::wda_coverage(F, rho);
            if (pre.applies)
                std::printf("  pre-solve pass %d: %s\n", pass, pre.summary().c_str());
        }
        // ⚠ EVERY LADDER PASS MUST RESTART THE ARCLENGTH STEP FROM THE SAME
        // POINT.  Ordinary solves warm-start each pass from the last profile,
        // which is right for them and wrong here: the arclength condition is
        // measured from (rho0, t0), and --arclength-t still names the seed's t.
        // Measured on IRMOF-1's upper fold -- the scout pass moved rho to the
        // t = 84.017 solution, the real pass then computed its secant against
        // THAT, and |d rho| jumped 1.05e-02 -> 8.75e-01, 83x, silently.
        if (pass > 0 && arclength_ds != 0.0 && !load_rho.empty()) {
            read_profile(load_rho, n, ns, rho, "--load-rho");
            zero_excluded_cells(F, g, ns, rho, "--load-rho");
        }
        if (arclength_ds != 0.0) {
            auto parse2 = [](const std::string& v) {
                std::vector<double> out;
                std::size_t p0 = 0;
                while (p0 <= v.size()) {
                    const std::size_t c = v.find(',', p0);
                    const std::size_t e = (c == std::string::npos) ? v.size() : c;
                    out.push_back(std::atof(v.substr(p0, e - p0).c_str()));
                    if (c == std::string::npos) break;
                    p0 = c + 1;
                }
                return out;
            };
            const std::vector<double> AA = parse2(arclen_A);
            const std::vector<double> dd = parse2(arclen_d);
            if (static_cast<int>(AA.size()) != ns
                || static_cast<int>(dd.size()) != ns)
                throw std::runtime_error(
                    "--arclength needs --arclength-ref and --arclength-dir with one "
                    "value per species");
            double tt = arclen_t;
            // ⚠ Both halves of the secant or neither.  A previous profile with
            // no t is a tangent with an unknown parameter component, and it
            // would silently be taken as t_prev = 0 -- an enormous dt that
            // swamps the rho part and turns the predictor back into a pure
            // parameter step, which is the failure this exists to fix.
            if (arclen_prev.empty() != (arclen_t_prev == 0.0))
                throw std::runtime_error(
                    "--arclength-prev and --arclength-t-prev go together");
            cdft::Field prev;
            if (!arclen_prev.empty()) {
                prev = rho;
                read_profile(arclen_prev, n, ns, prev, "--arclength-prev");
                zero_excluded_cells(F, g, ns, prev, "--arclength-prev");
                std::printf("  arclen    secant from %s at t = %.8f\n",
                            arclen_prev.c_str(), arclen_t_prev);
            }
            // ⚠ The SIGN of --arclength is the direction of travel.  Walking
            // the wrong way from a fold just returns to the branch you came
            // from, which looks like an easy solve and proves nothing.
            s = cdft::solve_arclength(F, rho, tt, AA, dd,
                                      std::fabs(arclength_ds),
                                      arclength_ds >= 0.0 ? 1.0 : -1.0, o,
                                      arclen_prev.empty() ? nullptr : &prev,
                                      arclen_t_prev);
            std::printf("  arclen    t %.8f -> %.8f  (ds %+.4g)\n",
                        arclen_t, tt, arclength_ds);
            for (int i = 0; i < ns; ++i)
                std::printf("            N[%d] = %.8f\n", i,
                            AA[static_cast<std::size_t>(i)]
                            + tt * dd[static_cast<std::size_t>(i)]);
        } else {
            try {
                s = cdft::solve(F, rho, o);
            } catch (const std::domain_error& e) {
                // kWDAfe reads f_E at the smoothed density, and an iterate past the free-energy table's box is
                // REFUSED by the Functional, not clamped.  On kWDA (2026-11-27) the per-species spheres of radius d_i
                // reach higher s than the old common sphere (CO2 0.0108 against a box top of 0.0103 at 59.62 bar), so
                // a trial step can leave the box.  That is a failed pass, not the end of the run: the peak the path
                // reached is already in peak_rhobar_seen, and the box retune below widens the table to 1.25 x it and
                // solves again (and still refuses an answer it cannot cover).
                if (refree_shape.empty() || std::string(e.what()).find("outside the model's table box") == std::string::npos)
                    throw;
                std::printf("  tail box  the solve left the free-energy table: %s -- a failed pass\n", e.what());
                s = cdft::SolveResult{};
                s.residual = std::numeric_limits<double>::infinity();
            }
        }
        t_solve += seconds_since(t0);
        inner_all += s.newton_inner;
        ++n_solves;
        // Clipping supplies a temporary recovery objective. Both successful
        // and failed solves must cover the observed path before publication.
        const auto retune_separable = [&]() {
            if (!sep_ok) return false;
            const auto plan = cdft::separable_recovery(F.separable_box_coverage(), pass, wda_passes);
            if (plan.action == cdft::SeparableRecovery::Action::kCovered) return false;
            if (plan.action == cdft::SeparableRecovery::Action::kRefuse) {
                const char* reason = plan.reason == cdft::SeparableRecovery::Reason::kPassLimit
                    ? "retry budget exhausted" : plan.reason == cdft::SeparableRecovery::Reason::kNonpositiveDensity
                    ? "a nonpositive query cannot be covered by a positive-density table"
                    : "the expanded box is not representable";
                throw std::runtime_error(std::string("mof: refusing an uncovered separable result: ") + reason);
            }
            sep_lo = plan.lo;
            sep_hi = plan.hi;
            for (int i = 0; i < ns; ++i)
                sep_top = std::max(sep_top, sep_hi[static_cast<std::size_t>(i)] / model.bulk_density(i));
            std::printf("  separable pass %d: %s solve queried outside the coefficient box; "
                        "expanding the violated sides and retrying\n", pass,
                        s.converged ? "converged" : "failed");
            ++ladder_passes;
            return true;
        };
        if (retune_separable()) continue;
        if (!s.converged) {
            // ── the rescues, as ONE thing that every exit of this branch runs ─────────────────
            //
            // They used to sit at the bottom of this branch, after the ladder retries, and two of
            // the exits above them were `break`s: the exact-kernel rungs (`finite_ok`, nothing to
            // widen) and the cell-RDA window path.  So the rungs whose Hessian is hardest were the
            // ones a stall could never be rescued on.  Measured: exN3 at w3/eta 0.24 stalled at
            // 1.33e-04 after 4395 s, inner CG at 100/200 with |Hp+g| 236x its target on three
            // consecutive steps, and the run simply ended -- while MINRES from scratch converges the
            // same state in 1134 s and Anderson in 5978 s, both to betaOmega -181.5540362485.
            const auto rescue_stall = [&]() {
                if (!(s.stalled && o.kind == cdft::SolverKind::kNewton)) return;
                // ── tier 1: the inner solver, not the outer one ─────────────────────────────
                //
                // CG is not defined for an indefinite operator; when it runs out its whole budget
                // step after step, the "Newton direction" it hands back is not one, the line search
                // rightly refuses it, and the stall is CG's.  MINRES is defined there and costs the
                // same per iteration, so it goes first, from the same iterate.  A --forcing change
                // does NOT fix this -- tried at 0.05 on the state above: stalled at 4.86e-04.
                if (!o.minres && s.newton_inner_exhausted > 0) {
                    cdft::SolveOptions om = o;
                    om.minres = true;
                    std::printf("  rescue    newton stalled (residual %.2e) with the inner CG out of budget on %d "
                                "step(s): an operator CG is not defined for.  MINRES from the same iterate\n",
                                s.residual, s.newton_inner_exhausted);
                    const int before = s.iterations;
                    const auto t_sm = std::chrono::steady_clock::now();
                    const cdft::SolveResult sm = cdft::solve(F, rho, om);
                    t_rescue += seconds_since(t_sm);
                    inner_all += sm.newton_inner;
                    ++n_solves;
                    std::printf("  rescue    minres: %s, %d iterations, residual %.2e\n",
                                sm.converged ? "CONVERGED" : "did not converge", sm.iterations, sm.residual);
                    if (sm.converged) {
                        s = sm;
                        s.iterations += before;   // the banner counts both legs
                        return;
                    }
                }
                // ── tier 2: a different outer solver -- the original last resort ────
                //
                // A stall says the current direction has no decrease left in it --
                // a statement about how we are walking, not about where the
                // solution is.  Measured on pt19 of the 313 K isotherm with
                // CDFT_DEBUG_LS: 0 unrepresentable and 40 no-decrease rejections on
                // a Newton step of ordinary size whose FULL length raises the merit
                // from 1.82e-02 to 2.95e-02.  The frozen-lambda quasi-Newton
                // direction (solver.hpp:188) had turned uphill there; cg, which
                // does not use that Hessian, converged the same point in 13 steps.
                //
                // ⚠ Rescuing with a second solver is only legitimate if the answer
                // belongs to the FUNCTIONAL and not to the path that found it --
                // and that is an ASSUMPTION until something tests it.  So Newton
                // goes back in afterwards, starting from cg's profile.  If the two
                // solvers mean the same thing by "a solution", Newton cannot walk
                // away from one.  If it does, the point is NOT converged, and
                // saying so is the entire reason this check exists rather than
                // just taking cg's answer and moving on.
                {
                    cdft::SolveOptions ocg = o;
                    ocg.kind = cdft::SolverKind::kConjugateGradient;
                    const auto t_cg = std::chrono::steady_clock::now();
                    const cdft::SolveResult scg = cdft::solve(F, rho, ocg);
                    t_rescue += seconds_since(t_cg);
                    inner_all += scg.newton_inner;
                    ++n_solves;
                    std::printf("  rescue    newton stalled (residual %.2e); cg from the same "
                                "iterate: %s, residual %.2e\n",
                                s.residual, scg.converged ? "converged" : "failed",
                                scg.residual);
                    if (scg.converged) {
                        // A short leash: this is a verification, not a second solve.
                        cdft::SolveOptions onw = o;
                        onw.max_iterations = 20;
                        const auto t_nw = std::chrono::steady_clock::now();
                        const cdft::SolveResult snw = cdft::solve(F, rho, onw);
                        t_rescue += seconds_since(t_nw);
                        inner_all += snw.newton_inner;
                        ++n_solves;
                        // One decade of slack: Newton re-entering at a solution may
                        // wobble by its own step tolerance without disagreeing about
                        // WHERE the solution is.  Orders beyond that is not wobble.
                        const bool held = snw.residual <= scg.residual * 10.0;
                        std::printf("  rescue    newton re-verify from cg's profile: "
                                    "residual %.2e -> %.2e -- %s\n",
                                    scg.residual, snw.residual,
                                    held ? "HELD (the answer is the functional's, not the path's)"
                                         : "WALKED AWAY: the two solvers disagree, refusing the point");
                        if (held) {
                            s = scg;
                            ran = cdft::SolverKind::kConjugateGradient;   // the iteration count below is cg's now
                            s.residual = std::min(scg.residual, snw.residual);
                        }
                    }
                }
            };
            // ── a failed solve is when the ladder matters MOST ────────────
            //
            // This used to break out of the loop, so the ceiling could only
            // ever be corrected after a solve that had already succeeded --
            // and the case where the table does not reach far enough is
            // precisely the case where the solve does NOT succeed.  The two
            // conditions selected against each other and the retune never
            // fired where it was needed.
            //
            // The last iterate is still in `rho` and the functional has kept
            // the peak the PATH reached, so the coverage question is
            // answerable here.  If the profile ran past the top node, widen
            // and try again; `retune_wda_ladder` returns false once it cannot
            // widen further, which is what ends the loop.
            // The SCOUT is an optimisation, and a failed one must not decide
            // the run.  Its ladder is fixed at n_down = 1, n_up = 2 -- five
            // scales, 16 nodes for two species -- whatever --wda-nodes says, so
            // a solve that stalls on it has said nothing about the real table.
            // Measured: point 14 of the 313 K isotherm returns residual
            // 2.29e-03 at n_up = 8, 14 and 20, bit for bit, because all three
            // were failing on the SAME scout ladder and the real one was never
            // built.  Fall back to it instead of giving up.
            // The closed-form kernel has no table to widen, but a residual rung on it still reads
            // the FREE-ENERGY table, so that box is retuned as for every other rung before the
            // stall is rescued.  (Until 2026-10-27 this broke first, and kWDAfe_wn3's dense branch
            // read the f table at 2.7 x its edge on every archived point.)
            if (finite_ok) {
                if (cell_box_retune("pass did not converge")) continue;
                if (theta_ladder_retune("pass did not converge")) continue;
                rescue_stall();
                if (retune_separable()) continue;
                break;
            }
            if (scouting) {
                std::printf("  ladder    the SCOUT solve did not converge "
                            "(residual %.2e); its ladder is the coarsest legal "
                            "one and says nothing about the real table -- "
                            "building that instead\n", s.residual);
                scouting = false;
                ++ladder_passes;
                continue;
            }
            if (cell_box_retune("pass did not converge")) continue;
            if (!lad.window_centre.empty()) {
                // The last iterate is in rho; if its state has left the window the
                // clamped kernel is a plausible cause, and moving the window is the
                // one retry that changes anything.  A state with no reference
                // density at all (in_domain false) has nothing to recentre on.
                if (pass < cell_passes && F.in_domain(rho)) {
                    const cdft::Functional::CellRdaState st = F.cell_rda_state(rho);
                    if (cdft::recentre_cell_rda_window(st, lad, cell_inner)) {
                        std::printf("  window    solve did not converge (residual %.2e) with "
                                    "the state %.3f half-widths out -> recentring and "
                                    "retrying\n", s.residual, st.window_offset);
                        ++ladder_passes;
                        continue;
                    }
                }
                rescue_stall();
                if (retune_separable()) continue;
                break;
            }
            const cdft::WdaCoverage cov = cdft::wda_coverage(F, rho);
            if (cov.applies && !cov.covered && pass < wda_passes) {
                const double was = lad.scale_max;
                if (cdft::retune_wda_ladder(cov, lad)) {
                    std::printf("  ladder    solve did not converge (residual "
                                "%.2e); %s\n            -> widening scale_max "
                                "%.4g -> %.4g and retrying\n",
                                s.residual, cov.summary().c_str(), was,
                                lad.scale_max);
                    scouting = false;
                    ++ladder_passes;
                    continue;
                }
            }
            rescue_stall();
            if (retune_separable()) continue;
            break;
        }
        // Kernel coverage and residual free-energy coverage are separate.
        // Exact-MSA finite weights also retain their independent theta ladder.
        if (finite_ok) {
            if (cell_box_retune("pass converged")) continue;
            if (theta_ladder_retune("pass converged")) continue;
            break;
        }
        if (sep_ok) {
            if (cell_box_retune("pass converged")) continue;
            break;
        }
        if (cell_box_retune("pass converged")) continue;
        if (!lad.window_centre.empty()) {
            const cdft::Functional::CellRdaState st = F.cell_rda_state(rho);
            if (pass < cell_passes && cdft::recentre_cell_rda_window(st, lad, cell_inner)) {
                std::printf("  window    pass %d: the state sits %.3f half-widths from the "
                            "centre -> recentring on it\n            %s\n",
                            pass, st.window_offset, st.summary().c_str());
                ++ladder_passes;
                continue;
            }
            break;
        }
        const cdft::WdaCoverage cov = cdft::wda_coverage(F, rho);
        if (!cov.applies) break;
        ++ladder_passes;

        if (scouting) {
            cdft::retune_wda_ladder(cov, lad);
            if (wda_ray) cdft::adopt_wda_ray(F.wda_composition_report(rho), lad);
            std::printf("  ladder    scout (%d nodes): %s\n            -> "
                        "building the real ladder at scale_max %.4g\n",
                        F.wda_ladder().kept(), cov.summary().c_str(),
                        lad.scale_max);
            scouting = false;
            continue;
        }
        if (pass >= wda_passes && wda_conv <= 0.0) break;

        const double was = lad.scale_max;
        const bool moved = pass < wda_passes && cdft::retune_wda_ladder(cov, lad);
        // The composition bend is retuned in the SAME pass as the ceiling:
        // both are the profile telling the ladder where it actually went.
        const bool bent = wda_ray && pass < wda_passes
            && cdft::adopt_wda_ray(F.wda_composition_report(rho), lad);
        if (moved || bent) {
            std::printf("  ladder    pass %d: %s\n", pass, cov.summary().c_str());
            if (moved)
                std::printf("            -> %s scale_max %.4g -> %.4g\n",
                            lad.scale_max > was ? "widening" : "tightening",
                            was, lad.scale_max);
            if (bent)
                std::printf("            -> bending the path onto the profile's "
                            "own composition (%zu samples)\n",
                            lad.ray_totals.size());
            continue;
        }

        // n_down self-convergence: the shape has settled, so measure whether
        // the RESOLUTION is enough.  betaOmega here is an extensive total, not
        // a density -- the tolerance is on the number this run prints.
        if (wda_conv <= 0.0) break;
        const double om = F.value(rho);
        if (have_prev) {
            ladder_err = std::fabs(om - omega_prev);
            std::printf("  ladder    n_down %d -> %d: betaOmega moved %.3e\n",
                        lad.n_down / 2, lad.n_down, ladder_err);
            if (ladder_err <= wda_conv) break;
        }
        if (lad.n_down * 2 > 64) {
            std::printf("  ladder    n_down capped at %d without reaching %.1e "
                        "-- the last step still moved %.3e\n",
                        lad.n_down, wda_conv, ladder_err);
            break;
        }
        omega_prev = om;
        have_prev = true;
        lad.n_down *= 2;
        }
        const cdft::Functional& F = *Fp;
        if (sep_ok && cdft::separable_recovery(F.separable_box_coverage(), wda_passes, wda_passes).action
                          != cdft::SeparableRecovery::Action::kCovered)
            throw std::runtime_error("mof: refusing an uncovered separable result after recovery");

        int blocked = 0;
        for (int k = 0; k < g.n(); ++k)
            for (int i = 0; i < ns; ++i) if (!F.active(k, i)) ++blocked;
        std::printf("  Vext      %s %.2f s, Functional %.2f s over %d ladder "
                    "pass(es); %d of %d cell-species blocked (%.1f%%)\n",
                    Vt.loaded() ? "loaded in" : "atom sum",
                    Vt.loaded() ? Vt.load_seconds() : Vt.build_seconds(),
                    t_build, ladder_passes, blocked, ns * g.n(),
                    100.0 * blocked / (ns * g.n()));
        // ── the ladder ceiling has to come from somewhere ────────────────
        //
        // `--wda-top` is GONE (2026-09-01).  It set `scale_max` -- a multiple of
        // rho_b -- by hand, and a multiple of rho_b means a different physical
        // ceiling at every state point: 38.56 was pinned at one point of this
        // isotherm and then carried across the whole of it, together with
        // --wda-scout 0 --wda-passes 0 so nothing could correct it.
        //
        // The ceiling is still min(scale_max, eta_max/eta_bulk), and both halves
        // earn their place: eta binds at the dense end (s_eta = 2.49 at point 47,
        // against scale_max 32) and scale binds at the dilute end, where letting
        // eta alone set the top would put 8 geometric nodes across 6 decades and
        // land only ~2 of them where the fluid actually is.  What changed is
        // that scale_max is now the SCOUT's variable and nobody else's.
        if (wda_passes == 0 && wda_scout == 0
            && in.model.weight.shape != cdft::WeightSpec::Shape::kPotential && !finite_ok)
            std::printf("  ladder    WARNING: --wda-scout 0 --wda-passes 0, so "
                        "the ceiling is the unrefined default scale_max = %.4g "
                        "and NOTHING sizes it to this state point\n",
                        lad.scale_max);

        // ── hand the tuned ladder on ─────────────────────────────────────
        if (!save_ladder.empty() && finite_ok) {
            std::printf("  saved     nothing: --wdafinite %s; --save-ladder does not "
                        "serialize its fixed FFT tables or theta nodes\n",
                        want_msa_exact ? "uses a separate theta ladder"
                                       : "builds no kernel ladder");
        } else if (!save_ladder.empty()) {
            const cdft::WdaLadderSpec& L = lad;
            std::FILE* f = std::fopen(save_ladder.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write --save-ladder " + save_ladder);
            std::fprintf(f, "%d %.17g %.17g %d %d %d %d %zu\n", ns, L.eta_max,
                         L.scale_max, L.n_up, L.n_down, L.tensor ? 1 : 0,
                         static_cast<int>(L.blend), L.ray_totals.size());
            for (std::size_t q = 0; q < L.ray_totals.size(); ++q) {
                std::fprintf(f, "%.17g", L.ray_totals[q]);
                for (int i = 0; i < ns; ++i)
                    std::fprintf(f, " %.17g",
                                 L.ray_comps[q * static_cast<std::size_t>(ns)
                                           + static_cast<std::size_t>(i)]);
                std::fprintf(f, "\n");
            }
            std::fclose(f);
            std::printf("  saved     ladder -> %s (scale_max %.4g)\n",
                        save_ladder.c_str(), L.scale_max);
        }

        // Say it, every run, read back from what was built: both change the functional.
        std::printf("  fmt       weights %s, cubic %s%s\n", cdft::name(fmt_quad), cdft::name(F.fmt_cubic()),
                    (fmt_quad == cdft::FmtQuadrature::kFourier && F.fmt_cubic() == cdft::FmtCubic::kStandard)
                        ? "  [default]" : "  [NOT the default: research/positive_weight]");
        // The tail sphere's kernel, read back from the Functional, whenever the weight has one.
        if (cdft::weight_has_radius(F.tail_weight()))
            std::printf("  wda wts   tail sphere kernel %s%s\n", F.tail_sphere_cell() ? "cell" : "fourier",
                        F.tail_sphere_cell()
                            ? "  [NOT the default: cell-integrated, research/cDFT_WDA_weight]"
                            : "  [default]");
        // Say it, every run.  A term of the model that changes betaOmega and
        // the uptake must never be inferable only from the command line.
        if (n3_wall_k > 0.0)
            std::printf("  n3 wall   ON: Phi += exp(%.4g (n3 - %.4g)) -- a MODEL "
                        "term, not a guard; it moves betaOmega and the uptake\n",
                        n3_wall_k, n3_wall_t);
        if (F.fmt_n3_cap() > 0.0) {
            // read back from the Functional; and where the raw n3 went, because past the cap the FMT is frozen
            // and only the wall holds the density -- a cell at raw n3 >= 1 is no physical fluid
            const double mp = F.max_packing(rho);
            const std::size_t over_cap = F.cells_with_packing_at_least(rho, F.fmt_n3_cap());
            const std::size_t over_one = F.cells_with_packing_at_least(rho, 1.0);
            std::printf("  n3 cap    ON at %.4g: the FMT reads min(n3, cap), the wall reads the raw n3 and is continued "
                        "by its quartic Taylor past the cap  [NOT the default: research/fmt_unified_barrier]\n"
                        "  n3 cap    max raw n3 %.6f; %zu cell(s) at or past the cap, %zu at raw n3 >= 1%s\n",
                        F.fmt_n3_cap(), mp, over_cap, over_one,
                        over_one > 0 ? "  ⚠ NOT a physical fluid there" : "");
        }
        // kWDAfe's mixture path: trial iterates may leave the compatible projection's fit region (recorded, and the
        // table-box retune above refits on a wider box); the ANSWER may not -- refused, never reported as extrapolated.
        if (!refree_shape.empty() && ns > 1 && refree_projection) {
            const double ex = F.refree_region_excursion(rho);
            std::printf("  refree    fit region: final state %s (largest relative overshoot %.3e; any evaluation %.3e)\n",
                        ex > 0.0 ? "OUTSIDE" : "inside", ex, F.refree_region_excursion_seen());
            if (ex > 0.0)
                throw std::runtime_error("mof: --refree: the final state leaves the compatible projection's fit region "
                                         "(the table box could not be widened to cover it); refused rather than "
                                         "extrapolated");
        }
        // The noun is the solver that PRODUCED `s`, not a literal.  It was the literal "Newton" for all
        // five kinds, so an Anderson run's log read "CONVERGED in 506 Newton iterations" -- and the
        // conclusion that log existed to support was precisely "Newton stalls here, Anderson does
        // not".  Read at face value it says the opposite.
        std::printf("  solve     %s in %d %s iterations, %.2f s, "
                    "residual %.2e\n",
                    s.converged ? "CONVERGED" : "DID NOT CONVERGE",
                    s.iterations, kind_label(ran), t_solve, s.residual);
        // A line of its own, so nothing that parses the banner above changes.
        std::printf("  effort    %lld Newton inner (CG/MINRES) iterations over %d solve(s); "
                    "%.2f s in solves including rescues (%.2f s of it in rescues)\n",
                    inner_all, n_solves, t_solve + t_rescue, t_rescue);
        // ⚠ THE TABLE DIAGNOSTICS MUST RUN ON A FAILED SOLVE TOO.  They used to
        // sit after an early `return 1`, so the only runs that reported the
        // state of their interpolation tables were the ones that had already
        // converged -- a check that can only run when it is not needed.  It cost
        // a diagnosis here: a fixed-N point stalled dead at residual 1.276e-04
        // (four digits unchanged over the last four iterations, stalled = 1,
        // 350 of 2000 iterations used) and the run said nothing about the tables
        // that set that floor.
        //
        // ONE function, called from both paths, so the two cannot drift.
        auto report_tables = [&]() {
        // Same question for the FREE-ENERGY table, which until now had no answer:
            // past its box the spline extrapolates cubically and says nothing.  Printed
            // including "0 cells" for the same reason as above.
            {
                const cdft::Functional::TailTableReport tt = F.tail_table_report(rho, table_check);
                if (tt.applies)
                std::printf("  tail table %d of %d cells outside the interpolation "
                                "box; peak rhobar reaches %.2f x the box edge "
                                "(species %d)\n", tt.outside, tt.cells,
                                tt.overshoot(), tt.worst_species);
                // the line above is kept verbatim (archive parsers read it); the warning is printed
                // once, next to the closing betaOmega
                if (tt.applies) {   // every member that reads the table, not only the kernel rungs
                    // the FINAL state's rhobar (not the path's peak), and the box it was solved on
                    std::printf("  tail eta   the final state queries the table up to eta %.4f", tt.peak_eta);
                    if (!table_check)
                        std::printf(" (slope check off: --no-table-check)\n");
                    else if (std::isfinite(tt.eta_checked))
                        std::printf(" (sampled slope check on this table: lowest failing eta %.4f, the box corner "
                                    "by convention when no sample fails; check %.1f s, after the solve)\n",
                                    tt.eta_checked, tt.check_seconds);
                    else
                        std::printf(" (no slope check is defined for this model's table)\n");
                }
            }
            {   // the closed-form kernel's argument against the hard-sphere pole (WEIGHTSPEC.md §8)
                const cdft::Functional::PackingReport pr = F.packing_report(rho);
                if (pr.applies) std::printf("  %s\n", pr.summary().c_str());
            }
            // Tarazona's root (and the matrix weight's fixed point): slit has printed this since the
            // weight existed; mof never did, so a clamped rhobar in a pore went unreported.
            if (in.model.tail_weight() == cdft::TailWeight::kTarazona
                || in.model.tail_weight() == cdft::TailWeight::kTarazonaMatrix)
                std::printf("  tarazona %lld cell evaluations with no self-consistent rhobar (clamped)%s\n",
                            F.tarazona_no_root_cells(),
                            F.tarazona_no_root_cells() ? "  <-- rhobar there is NOT the weight's" : "");
#ifdef CDFT_HAVE_FMSA
            // The one-fluid table's edge is a TOTAL reduced density, so it has no
            // per-species box for the report above; this is its own.  The peak is
            // over every query of the run, the solver's path included.
            if (fmsa1f)
                std::printf("  one-fluid table  peak rho* asked for %.4f, table top %.4f (%.2f x)%s\n",
                            fmsa1f->peak_rho_star(), fmsa1f->table_rho_star_max(),
                            fmsa1f->peak_rho_star() / fmsa1f->table_rho_star_max(),
                            fmsa1f->peak_rho_star() > fmsa1f->table_rho_star_max()
                                ? "  -- PAST THE TOP: the end cell's cubic was continued" : "");
#endif

            // How much of the free-energy table came from the BRIDGE rather than from
            // the model.  Zero nodes is the report that matters most -- it says the
            // gap was never reached, so nothing here rests on a construction.  When
            // it is not zero, the run is quoting an interpolation across a region
            // where the branch does not exist, and the honest form of that is to run
            // both bridges and report the spread (SPINODAL.md, A.4.1).
#ifdef CDFT_HAVE_MSA_EXACT
            if (msa_exact) {
                std::printf("  gap       %s\n",
                            msa_exact->gap_bridge_report().summary().c_str());
                // A cache hit that is not reported is a cache hit nobody can audit.
                using TO = cdft::MsaExactBulkModel::TableOrigin;
                if (msa_exact->table_origin() == TO::kCacheHit)
                    std::printf("  msa table FROM CACHE (not rebuilt)\n");
            }
#endif

            {
                const cdft::Functional::SpinodalReport sp = F.spinodal_report(rho);
                if (sp.applies) std::printf("  %s\n", sp.summary().c_str());
            }

            {
                const cdft::Functional::TailGapReport tg = F.tail_gap_report(rho);
                if (tg.applies) {
                    std::printf("  %s\n", tg.summary().c_str());
                    if (tg.missing > 0)
                        std::fprintf(stderr, "mof: %d cells have no model free "
                                     "energy; the rung used its baseline there "
                                     "(cDFT_engine/SPINODAL.md).\n", tg.missing);
                }
            }
        };

        // ── is hessian_vector the derivative of the gradient it is used with? ──
        //
        // Newton's direction p = -H^-1 g makes d||g||^2/dalpha = 2 g.Hp = -2 g.g
        // < 0, so a CONSISTENT Hessian always gives a descent direction for the
        // merit at small enough step.  A line search that fails after 40
        // halvings is therefore evidence about the OPERATOR, not the step.
        //
        // tests/test_newton.cpp N-1c is this gate, and it runs on
        // LjOutMsaTail + kMfPotW_NoKernel_NoQuad.  The FMSA adapter at kModelWtd_Pot_dRho_ResMf -- with
        // --incore and the packing wall -- is not covered there, and the wall's
        // own second derivative was missing from hessian_vector for months
        // before N-1c was written.  This flag asks the question on the
        // configuration that actually failed.
        if (check_hessian > 0.0) {
            const double d = check_hessian;
            cdft::Field v = rho;          // v ~ rho, so rho +- h v stays positive
            // --check-seed: v = rho u, u uniform on (-1, 1) from mt19937_64(seed), instead of the fixed sine
            std::mt19937_64 hgen(check_seed);
            std::uniform_real_distribution<double> hu(-1.0, 1.0);
            for (int kk = 0; kk < g.n(); ++kk)
                for (int i = 0; i < ns; ++i) {
                    const std::size_t q = g.index(kk, i);
                    v[q] = rho[q] * (check_seed ? hu(hgen) : std::sin(0.41 * kk + 0.7 * i + 0.3));
                }
            cdft::Field Hv;
            F.hessian_vector(rho, v, Hv);
            cdft::Field rp = rho, rm = rho, gp, gm;
            for (std::size_t q = 0; q < rho.size(); ++q) {
                rp[q] += d * v[q];
                rm[q] -= d * v[q];
            }
            F.value_and_gradient(rp, gp);
            F.value_and_gradient(rm, gm);
            double worst = 0.0, scale = 0.0, at_rho = 0.0;
            int wk = -1, wi = -1;
            for (int kk = 0; kk < g.n(); ++kk)
                for (int i = 0; i < ns; ++i) {
                    if (!F.active(kk, i)) continue;
                    const std::size_t q = g.index(kk, i);
                    const double fd = (gp[q] - gm[q]) / (2.0 * d);
                    scale = std::max(scale, std::fabs(fd));
                    const double e = std::fabs(Hv[q] - fd);
                    if (e > worst) { worst = e; wk = kk; wi = i; at_rho = rho[q]; }
                }
            std::printf("  hessian   |H v - dg/dt| max %.3e against |dg/dt| max "
                        "%.3e (relative %.3e) at cell %d species %d, rho %.4e; "
                        "step %.1e; direction %s\n", worst, scale,
                        scale > 0.0 ? worst / scale : 0.0, wk, wi, at_rho, d, check_seed ? "random" : "sin");
        }

        // ── is the gradient the derivative of the value it is paired with? ──
        //
        // research/grid_alias TA029: the GPU prototype zeroes its gradient on cells
        // below 1e-5 rho_b while its value still depends on them.  Here a cell is
        // either a variable (active) or not, and the question is whether the
        // directional derivative of value() along v equals g.v on the variables.
        // value() is an integral and g a density, so the pair agrees up to the
        // cell measure: D / (g.v h) -> 1.  Masks split the active cells at the
        // prototype's 1e-5 rho_b; directions are v = rho (scale) and v = rho sin(.).
        // Two states: the solution (g ~ 0, so read D itself: it must vanish too) and
        // the solution times 1 + 0.3 sin(.) on the active cells, where g is O(1).
        if (check_gradient > 0.0) {
            const double hcell = g.cell_measure();
            long n_off_nonzero = 0;
            for (int kk = 0; kk < g.n(); ++kk)
                for (int i = 0; i < ns; ++i)
                    if (!F.active(kk, i) && rho[g.index(kk, i)] != 0.0) ++n_off_nonzero;
            std::printf("  gradient  check of value() against g.v, cell measure %.10g; "
                        "excluded cells holding rho != 0: %ld\n", hcell, n_off_nonzero);
            const char* mname[3] = {"active", "low", "high"};
            const char* dname[3] = {"scale", "sin", "rand"};
            const int ndir = check_seed ? 3 : 2;   // rand: v = r0 u, u uniform on (-1, 1), mt19937_64(seed)
            for (int st = 0; st < 2; ++st) {
                cdft::Field r0 = rho;
                if (st == 1)
                    for (int kk = 0; kk < g.n(); ++kk)
                        for (int i = 0; i < ns; ++i)
                            if (F.active(kk, i))
                                r0[g.index(kk, i)] *= 1.0 + 0.3 * std::sin(0.23 * kk + 1.1 * i + 0.5);
                cdft::Field gr;
                F.value_and_gradient(r0, gr);
                for (int m = 0; m < 3; ++m)
                    for (int di = 0; di < ndir; ++di) {
                        cdft::Field v = g.make_field(ns, 0.0);
                        std::mt19937_64 ggen(check_seed);
                        std::uniform_real_distribution<double> gu(-1.0, 1.0);
                        long cnt = 0;
                        long double gv = 0.0L;
                        for (int kk = 0; kk < g.n(); ++kk)
                            for (int i = 0; i < ns; ++i) {
                                if (!F.active(kk, i)) continue;
                                const std::size_t q = g.index(kk, i);
                                const double thr = 1e-5 * in.fluid.rho_bulk[static_cast<std::size_t>(i)];
                                if ((m == 1 && r0[q] > thr) || (m == 2 && r0[q] <= thr)) continue;
                                v[q] = r0[q] * (di == 0 ? 1.0 : di == 1 ? std::sin(0.41 * kk + 0.7 * i + 0.3) : gu(ggen));
                                gv += static_cast<long double>(gr[q]) * v[q];
                                ++cnt;
                            }
                        for (const double t : {100.0 * check_gradient, check_gradient, 0.01 * check_gradient}) {
                            cdft::Field rp = r0, rm = r0;
                            for (std::size_t q = 0; q < r0.size(); ++q) {
                                rp[q] += t * v[q];
                                rm[q] -= t * v[q];
                            }
                            const double D = (F.value(rp) - F.value(rm)) / (2.0 * t);
                            std::printf("  gradient  %-9s %-6s %-5s %8ld cells  step %.0e  D %+.10e  g.v h %+.10e  "
                                        "D/(g.v h) %.12f\n", st == 0 ? "solution" : "perturbed", mname[m], dname[di],
                                        cnt, t, D, static_cast<double>(gv) * hcell,
                                        D / (static_cast<double>(gv) * hcell));
                        }
                    }
            }
        }

        // ── the full Hessian's Rayleigh quotients in the ideal metric (PREREG_curv41) ──
        //
        // Q(v) = v.H v / v.M v on the active cells, M = diag(1/rho) (the ideal term's Hessian in the gradient's
        // density convention, so the ideal term alone gives Q = 1; the cell measure cancels).  --curv-dir reads a
        // direction (the profile format); --curv-lanczos runs Lanczos with full reorthogonalisation on
        // A = P rho^1/2 H rho^1/2 P, P projecting out the species masses (the constraint rows rho^1/2 per species)
        // unless --curv-free.  Every reported direction gets: Q from hessian_vector; Q from central differences of
        // the gradient at relative steps 1e-5 and 1e-6 (v scaled to |v| <= rho, so rho +- eps v stays positive);
        // linearity and symmetry of hessian_vector against a second, random direction.  A Ritz value is the
        // Rayleigh quotient of an explicit vector, so it bounds the lowest curvature in the searched space from above.
        if (!curv_dir.empty() || curv_lanczos > 0) {
            std::vector<std::size_t> act;
            std::vector<int> spec;
            for (int kk = 0; kk < g.n(); ++kk)
                for (int i = 0; i < ns; ++i) {
                    const std::size_t q = g.index(kk, i);
                    if (F.active(kk, i) && rho[q] > 0.0) { act.push_back(q); spec.push_back(i); }
                }
            const std::size_t na = act.size();
            std::vector<double> sr(na);
            for (std::size_t a = 0; a < na; ++a) sr[a] = std::sqrt(rho[act[a]]);
            // the mass-constraint unit vectors in z (one per species): u_i = rho^1/2 on species i, normalised
            std::vector<double> unrm(static_cast<std::size_t>(ns), 0.0);
            for (std::size_t a = 0; a < na; ++a) unrm[static_cast<std::size_t>(spec[a])] += rho[act[a]];
            auto project = [&](std::vector<double>& z) {
                if (curv_free) return;
                std::vector<double> dot(static_cast<std::size_t>(ns), 0.0);
                for (std::size_t a = 0; a < na; ++a) dot[static_cast<std::size_t>(spec[a])] += sr[a] * z[a];
                for (std::size_t a = 0; a < na; ++a) {
                    const std::size_t i = static_cast<std::size_t>(spec[a]);
                    z[a] -= dot[i] / unrm[i] * sr[a];
                }
            };
            auto to_field = [&](const std::vector<double>& va) {   // active-cell vector -> field
                cdft::Field f = g.make_field(ns, 0.0);
                for (std::size_t a = 0; a < na; ++a) f[act[a]] = va[a];
                return f;
            };
            auto hv = [&](const std::vector<double>& va) {          // H v on the active cells
                cdft::Field out;
                F.hessian_vector(rho, to_field(va), out);
                std::vector<double> r(na);
                for (std::size_t a = 0; a < na; ++a) r[a] = out[act[a]];
                return r;
            };
            auto opA = [&](std::vector<double> z) {                  // A z = P rho^1/2 H rho^1/2 P z
                project(z);
                for (std::size_t a = 0; a < na; ++a) z[a] *= sr[a];
                std::vector<double> r = hv(z);
                for (std::size_t a = 0; a < na; ++a) r[a] *= sr[a];
                project(r);
                return r;
            };
            auto dotv = [](const std::vector<double>& x, const std::vector<double>& y) {
                long double t = 0.0L;
                for (std::size_t a = 0; a < x.size(); ++a) t += static_cast<long double>(x[a]) * y[a];
                return static_cast<double>(t);
            };
            std::mt19937_64 cgen(check_seed ? check_seed : 20261124UL);
            std::normal_distribution<double> cnd;
            // a random comparison direction w (mass-projected unless --curv-free), as a density direction
            std::vector<double> wz(na);
            for (auto& x : wz) x = cnd(cgen);
            project(wz);
            std::vector<double> wv(na);
            for (std::size_t a = 0; a < na; ++a) wv[a] = sr[a] * wz[a];
            const std::vector<double> Hw = hv(wv);
            auto report = [&](const char* label, std::vector<double> v) {
                double vmax = 0.0;
                for (std::size_t a = 0; a < na; ++a) vmax = std::max(vmax, std::fabs(v[a]) / rho[act[a]]);
                if (vmax == 0.0) { std::printf("  curv      %s: zero direction\n", label); return; }
                for (auto& x : v) x /= vmax;                         // |v| <= rho
                double mass[4] = {0, 0, 0, 0};
                for (std::size_t a = 0; a < na; ++a) mass[spec[a]] += v[a] * g.cell_measure();
                std::vector<double> vm(na);
                for (std::size_t a = 0; a < na; ++a) vm[a] = v[a] / rho[act[a]];
                const double vMv = dotv(v, vm);
                const std::vector<double> Hv = hv(v);
                const double QH = dotv(v, Hv) / vMv;
                std::printf("  curv      %s: Q = v.Hv / v.Mv = %+.10e  (v.Mv %.6e; species masses of v", label, QH, vMv);
                for (int i = 0; i < ns; ++i) std::printf(" %+.3e", mass[i]);
                std::printf(")\n");
                for (const double eps : {1e-5, 1e-6}) {
                    cdft::Field rp = rho, rm = rho, gp, gm;
                    for (std::size_t a = 0; a < na; ++a) { rp[act[a]] += eps * v[a]; rm[act[a]] -= eps * v[a]; }
                    F.value_and_gradient(rp, gp);
                    F.value_and_gradient(rm, gm);
                    long double t = 0.0L;
                    double num = 0.0, den = 0.0;
                    for (std::size_t a = 0; a < na; ++a) {
                        const double fd = (gp[act[a]] - gm[act[a]]) / (2.0 * eps);
                        t += static_cast<long double>(v[a]) * fd;
                        num = std::max(num, std::fabs(fd - Hv[a]));
                        den = std::max(den, std::fabs(Hv[a]));
                    }
                    std::printf("  curv      %s: Q from gradient differences, eps %.0e: %+.10e  (|Q_H - Q_g| %.3e; "
                                "pointwise max|Hv - dg| / max|Hv| %.3e)\n", label, eps,
                                static_cast<double>(t) / vMv, std::fabs(QH - static_cast<double>(t) / vMv), num / den);
                }
                std::vector<double> vw(na);
                for (std::size_t a = 0; a < na; ++a) vw[a] = v[a] + 2.0 * wv[a];
                const std::vector<double> Hvw = hv(vw);
                double lin = 0.0, lsc = 0.0;
                for (std::size_t a = 0; a < na; ++a) {
                    lin = std::max(lin, std::fabs(Hvw[a] - Hv[a] - 2.0 * Hw[a]));
                    lsc = std::max(lsc, std::fabs(Hvw[a]));
                }
                long double wHv = 0.0L, vHw = 0.0L, a1 = 0.0L, a2 = 0.0L;
                for (std::size_t a = 0; a < na; ++a) {
                    wHv += static_cast<long double>(wv[a]) * Hv[a]; vHw += static_cast<long double>(v[a]) * Hw[a];
                    a1 += std::fabs(static_cast<long double>(wv[a]) * Hv[a]); a2 += std::fabs(static_cast<long double>(v[a]) * Hw[a]);
                }
                std::printf("  curv      %s: linearity %.3e, symmetry %.3e (relative)\n", label, lin / lsc,
                            static_cast<double>(std::fabs(wHv - vHw) / std::max(a1, a2)));
                std::fflush(stdout);
            };
            std::printf("  curv      ideal metric M = diag(1/rho) on %zu active cell-species; %s\n", na,
                        curv_free ? "no mass constraint" : "species masses held fixed");
            if (!curv_dir.empty()) {
                cdft::Field d = g.make_field(ns, 0.0);
                read_profile(curv_dir, n, ns, d, "--curv-dir");
                std::vector<double> v(na);
                for (std::size_t a = 0; a < na; ++a) v[a] = d[act[a]];
                report("direction", v);
            }
            if (curv_lanczos > 0) {
                const int m = std::max(curv_steps, curv_lanczos + 2);
                std::vector<std::vector<double>> V;
                std::vector<double> alpha, beta;
                std::vector<double> z(na);
                for (auto& x : z) x = cnd(cgen);
                project(z);
                double nz = std::sqrt(dotv(z, z));
                for (auto& x : z) x /= nz;
                const auto t0 = std::chrono::steady_clock::now();
                for (int j = 0; j < m; ++j) {
                    V.push_back(z);
                    std::vector<double> r = opA(z);
                    const double al = dotv(z, r);
                    alpha.push_back(al);
                    for (int pass = 0; pass < 2; ++pass)              // full reorthogonalisation, twice
                        for (const auto& u : V) {
                            const double c = dotv(u, r);
                            for (std::size_t a = 0; a < na; ++a) r[a] -= c * u[a];
                        }
                    project(r);
                    const double be = std::sqrt(dotv(r, r));
                    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(j + 1, j + 1);
                    for (int i2 = 0; i2 <= j; ++i2) {
                        T(i2, i2) = alpha[static_cast<std::size_t>(i2)];
                        if (i2 > 0) T(i2, i2 - 1) = T(i2 - 1, i2) = beta[static_cast<std::size_t>(i2 - 1)];
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(T);
                    if ((j + 1) % 10 == 0 || j + 1 == m)
                        std::printf("  curv      lanczos step %d (%.0f s): lowest Ritz values %+.6e %+.6e %+.6e; "
                                    "beta %.3e\n", j + 1,
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                                    es.eigenvalues()(0), j >= 1 ? es.eigenvalues()(1) : 0.0,
                                    j >= 2 ? es.eigenvalues()(2) : 0.0, be);
                    std::fflush(stdout);
                    if (be < 1e-12 || j + 1 == m) {
                        const int kk = std::min(curv_lanczos, j + 1);
                        for (int r2 = 0; r2 < kk; ++r2) {
                            std::vector<double> y(na, 0.0);
                            for (int i2 = 0; i2 <= j; ++i2) {
                                const double c = es.eigenvectors()(i2, r2);
                                for (std::size_t a = 0; a < na; ++a) y[a] += c * V[static_cast<std::size_t>(i2)][a];
                            }
                            const std::vector<double> Ay = opA(y);
                            const double th = es.eigenvalues()(r2), ny = std::sqrt(dotv(y, y));
                            double res = 0.0;
                            for (std::size_t a = 0; a < na; ++a) res += (Ay[a] - th * y[a]) * (Ay[a] - th * y[a]);
                            std::printf("  curv      ritz %d: theta %+.10e, true residual |A y - theta y| / |y| %.3e "
                                        "(Lanczos estimate %.3e)\n", r2 + 1, th, std::sqrt(res) / ny,
                                        std::fabs(be * es.eigenvectors()(j, r2)));
                            std::vector<double> v(na);
                            for (std::size_t a = 0; a < na; ++a) v[a] = sr[a] * y[a];
                            const std::string lab = "ritz " + std::to_string(r2 + 1);
                            report(lab.c_str(), v);
                            if (!curv_save.empty()) {
                                const std::string path = curv_save + "_" + std::to_string(r2 + 1) + ".rho";
                                cdft::Field f = to_field(v);
                                std::FILE* fo = std::fopen(path.c_str(), "w");
                                if (!fo) throw std::runtime_error("cannot write --curv-save " + path);
                                std::fprintf(fo, "%d %d %d %d\n", n[0], n[1], n[2], ns);
                                for (std::size_t q = 0; q < f.size(); ++q) std::fprintf(fo, "%.17g\n", f[q]);
                                std::fclose(fo);
                                std::printf("  curv      saved ritz %d direction -> %s\n", r2 + 1, path.c_str());
                            }
                        }
                        break;
                    }
                    z = r;
                    for (auto& x : z) x /= be;
                    beta.push_back(be);
                }
            }
        }

        if (!s.converged) {
            std::printf("            (stalled = %d, damping backoffs = %d)\n",
                        static_cast<int>(s.stalled), s.damping_backoffs);
            report_tables();
            return 1;
        }

        const double vol = g.n() * g.cell_measure();
        std::printf("  uptake    (excess over an empty cell of the same volume)\n");
        for (int i = 0; i < ns; ++i) {
            double acc = 0.0, peak = 0.0;
            for (int k = 0; k < g.n(); ++k) {
                const double v = F.active(k, i) ? rho[g.index(k, i)] : 0.0;
                acc += (v - in.fluid.rho_bulk[static_cast<std::size_t>(i)]) * g.cell_measure();
                peak = std::max(peak, v);
            }
            std::printf("            [%d] %+.6f molecules per cell "
                        "(bulk would hold %.6f); peak rho %.4e = %.1f x bulk\n",
                        i, acc,
                        in.fluid.rho_bulk[static_cast<std::size_t>(i)] * vol, peak,
                        peak / in.fluid.rho_bulk[static_cast<std::size_t>(i)]);
        }
        // The ACCESSIBLE fraction, per species: the cells the external potential leaves open (beta V below
        // the cut).  A mean density the fluid actually holds is N / (phi V), not N / V -- and in an open
        // geometry N / V is not even well defined (it counts the wall's volume), so a reference built on a
        // mean density has to say which volume it means.  SINGLE_POINT_LOG.md section 10.
        for (int i = 0; i < ns; ++i) {
            long open_cells = 0;
            for (int k = 0; k < g.n(); ++k) open_cells += F.active(k, i) ? 1 : 0;
            std::printf("            [%d] accessible fraction %.6f of the cell\n", i,
                        static_cast<double>(open_cells) / g.n());
        }
        // The ABSOLUTE amount at full precision.  The excess line above has six
        // decimals, which is ~1e-6 relative here and too coarse for a study of
        // 1e-8 effects (research/grid_alias).  Compensated sum, as Geometry::integrate.
        for (int i = 0; i < ns; ++i) {
            cdft::Field only = g.make_field(ns, 0.0);
            for (int k = 0; k < g.n(); ++k)
                if (F.active(k, i)) only[g.index(k, i)] = rho[g.index(k, i)];
            const double N = g.integrate(only, i);
            std::printf("            [%d] absolute N = %.16e per cell, <rho> = %.16e A^-3\n",
                        i, N, N / vol);
        }
        if (F.wda_exact_report().n0min_mode || F.wda_exact_report().s0_mode)
            std::printf("  wdaexact %s bulk: largest eta(rhobar) / eta_max - 1 = %.3e%s\n",
                        F.wda_exact_report().s0_mode ? "S_cc(0)-exact" : "N0-min",
                        F.wda_exact_projection_excursion(),
                        F.wda_exact_projection_excursion() > 0.0 ? "  <-- the projection EXTRAPOLATED there"
                                                            : " (inside the fit domain)");
        {
            const cdft::Functional::WdaClampReport wc = F.wda_clamp_report(rho);
            if (wc.applies) {
                std::printf("  %s\n", F.wda_ladder().summary().c_str());
                // WHICH path the table was built on, always -- a mixture that
                // finished on the reservoir ray is a result computed with a
                // known-wrong composition, and it must not be silent.
                // A TENSOR table has no path at all -- composition is one of its
                // axes -- so neither message below describes it.  It used to fall
                // into the first branch, which told a tensor run (kMfBulk_ModelWtd_dBulk
                // --wda-tensor, and every cRDA mixture) that its table sat on the
                // reservoir ray and warned on stderr about a defect it did not have.
                if (!F.wda_ladder().axes.empty()) {
                    if (!F.wda_ladder().window_centre.empty()) {
                        const cdft::Functional::CellRdaState st = F.cell_rda_state(rho);
                        std::printf("  WDA path  none -- a cell-RDA WINDOW around the box state; "
                                    "the state sits %.3f half-widths from its centre%s\n",
                                    st.window_offset,
                                    st.window_offset > 1.0 ? " (⚠ OUTSIDE: the kernel was CLAMPED)" : "");
                    } else {
                        std::printf("  WDA path  none -- a TENSOR table, composition is an axis\n");
                    }
                } else if (lad.ray_totals.empty()) {
                    std::printf("  WDA path  RESERVOIR RAY -- composition held "
                                "at the bulk's at every node\n");
                    if (ns > 1)
                        std::fprintf(stderr, "mof: this mixture's kernel table "
                                     "was built on the reservoir ray. The species "
                                     "segregate, so that is not the path the "
                                     "profile takes.\n");
                } else {
                    std::printf("  WDA path  measured trajectory, %zu samples, "
                                "pinned at the origin and at rho_b\n",
                                lad.ray_totals.size());
                }
                std::printf("  WDA blend %d of %d cells past the top reference "
                            "node (%.4g); peak rhobar %.4g = %.1f x it\n",
                            wc.clamped, wc.cells, wc.top_node, wc.max_rhobar,
                            wc.overshoot());
                if (wc.clamped > 0 && F.wda_ladder().truncated)
                    std::printf("            ...and that top node is where the "
                                "model RAN OUT of solutions.\n");
                std::printf("  %s\n", cdft::wda_coverage(F, rho).summary().c_str());
                const cdft::Functional::WdaCompositionReport wcm =
                    F.wda_composition_report(rho);
                if (wcm.applies)
                    std::printf("  WDA ray   composition drifts %.4f from the "
                                "reservoir ray (%.1f%% of the worst possible) "
                                "at rhobar %.4g; %.4f in the densest cell, %d "
                                "cells counted\n", wcm.max_drift,
                                100.0 * wcm.saturation(), wcm.at_rhobar,
                                wcm.drift_at_peak, wcm.cells);
            }
        }

        report_tables();

        // ⚠ A PROFILE IS ONLY WRITTEN IF THE SOLVE CONVERGED.  cavity carried
        // the same defect and it cost five diagnostics: a rolling continuation
        // seeded itself from a stalled profile, so every "which direction
        // escapes the fold" answer downstream was read off a point that is not
        // on the branch.  The driver's own CONVERGED test is a second line of
        // defence, not the first one.
        const double want_tol = (tol_override > 0.0) ? tol_override : 1e-11;
        const bool solved_ok = s.converged
                            || s.residual <= std::max(want_tol, 1e-8);
        if (!save_rho.empty() && !solved_ok)
            std::printf("  saved     NOTHING -- residual %.2e did not meet the "
                        "tolerance %.2e, and a profile that is not a solution "
                        "must not seed the next point\n", s.residual,
                        want_tol);
        if (!save_rho.empty() && solved_ok) {
            std::FILE* f = std::fopen(save_rho.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write --save-rho " + save_rho);
            std::fprintf(f, "%d %d %d %d\n", n[0], n[1], n[2], ns);
            for (std::size_t q = 0; q < rho.size(); ++q)
                std::fprintf(f, "%.17g\n", rho[q]);
            std::fclose(f);
            std::printf("  saved     profile -> %s\n", save_rho.c_str());
        }
        if (!tp_rdf.empty()) {
            // P2: shell averages of rho_i around the pinned particle, divided by rho_b,i.
            // Cells are binned by their CENTRE; shells are half the finest spacing wide.
            // Also useful WITHOUT --test-particle: P3's site is an ordinary framework of one
            // atom at the box centre, and the comparison against GCMC wants the same shells
            // either way.  The centre is the binning origin in both cases.
            const double dr = 0.5 * std::min(g.dx(), std::min(g.dy(), g.dz()));
            const double rmax = 0.5 * std::min(in.grid.cell.x, std::min(in.grid.cell.y, in.grid.cell.z));
            const int nb = static_cast<int>(rmax / dr);
            std::vector<double> acc(static_cast<std::size_t>(nb) * static_cast<std::size_t>(ns), 0.0);
            std::vector<long> cnt(static_cast<std::size_t>(nb), 0);
            const double bx = in.grid.cell.x, by = in.grid.cell.y, bz = in.grid.cell.z;
            for (int k = 0; k < g.n(); ++k) {
                const cdft::Vec3 p = g.position(k);
                double dx = p.x - 0.5 * bx, dy = p.y - 0.5 * by, dz = p.z - 0.5 * bz;
                dx -= bx * std::round(dx / bx);
                dy -= by * std::round(dy / by);
                dz -= bz * std::round(dz / bz);
                const int b = static_cast<int>(std::sqrt(dx * dx + dy * dy + dz * dz) / dr);
                if (b >= nb) continue;
                ++cnt[static_cast<std::size_t>(b)];
                for (int i = 0; i < ns; ++i)
                    acc[static_cast<std::size_t>(b) * ns + i] += rho[g.index(k, i)];
            }
            std::FILE* f = std::fopen(tp_rdf.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write --tp-rdf " + tp_rdf);
            std::fprintf(f, "# mof radial profile about the BOX CENTRE: g_i(r) = <rho_i>_shell / "
                            "rho_b,i; shells %.5f A wide, cells binned by their centre. "
                            "--test-particle species %d (-1 = none: the field is then the "
                            "framework, which for P3 is one atom at that same centre)\n",
                         dr, test_particle);
            std::fprintf(f, "# r_mid[A]  cells");
            for (int i = 0; i < ns; ++i) std::fprintf(f, "  g_%d", i);
            std::fprintf(f, "\n");
            for (int b = 0; b < nb; ++b) {
                if (cnt[static_cast<std::size_t>(b)] == 0) continue;
                std::fprintf(f, "%.5f %ld", (b + 0.5) * dr, cnt[static_cast<std::size_t>(b)]);
                for (int i = 0; i < ns; ++i)
                    std::fprintf(f, " %.10g", acc[static_cast<std::size_t>(b) * ns + i]
                                              / cnt[static_cast<std::size_t>(b)]
                                              / in.fluid.rho_bulk[static_cast<std::size_t>(i)]);
                std::fprintf(f, "\n");
            }
            std::fclose(f);
            std::printf("  tp-rdf    %d shells of %.4f A -> %s\n", nb, dr, tp_rdf.c_str());
        }
        // ── which KIND of hard is this? ─────────────────────────────────
        //
        // Near a first-order transition three different failures wear the same
        // clothes, and they want different answers:
        //
        //   the branch ENDED       lambda_min -> 0 at a fold.  No solver finds
        //                          a solution that is not there; the fix is to
        //                          reparameterise (pseudo-arclength, or fixed
        //                          N) rather than to iterate harder.
        //   ill CONDITIONED        lambda_min small but nonzero.  A solution
        //                          exists and better numerics reach it.
        //   out of DOMAIN          max n3 near 1, where Phi_FMT's log(1-n3)
        //                          does not exist -- this functional's own
        //                          high-loading pathology, and what the
        //                          archived code's packing term papers over.
        //
        // Reported at every converged point so a sweep says which wall it hit
        // instead of leaving it to be inferred from an iteration count.
        // ── curvature line scan (no solver involved) ────────────────────
        if (curv_scan) {
            cdft::Field v;
            const double lam_r = F.negative_curvature_direction(rho, v);
            const double lam_p = F.min_hessian_eigenvalue(rho);
            std::printf("  curv-scan smallest curvature estimate %.6e, "
                        "direction Rayleigh curvature %.6e\n", lam_p, lam_r);
            double vmax = 0.0;
            for (int k2 = 0; k2 < g.n(); ++k2)
                for (int i = 0; i < ns; ++i)
                    if (F.active(k2, i)) {
                        const std::size_t q = g.index(k2, i);
                        if (rho[q] > 0.0) vmax = std::max(vmax, std::fabs(v[q]) / rho[q]);
                    }
            if (!(vmax > 0.0)) {
                std::printf("  curv-scan direction is zero -- nothing to scan\n");
            } else {
                const double om0 = F.value(rho);
                std::printf("  curv-scan betaOmega(0) = %.10f;  "
                            "s = max|drho/rho|\n", om0);
                std::printf("  curv-scan %-10s %-16s %-16s\n",
                            "s", "dOmega(+v)", "dOmega(-v)");
                const double ss[] = {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3,
                                     1e-2, 3e-2, 1e-1, 3e-1};
                for (const double sc : ss) {
                    double d[2];
                    for (int t = 0; t < 2; ++t) {
                        const double sgn = t == 0 ? 1.0 : -1.0;
                        cdft::Field trial = rho;
                        for (int k2 = 0; k2 < g.n(); ++k2)
                            for (int i = 0; i < ns; ++i)
                                if (F.active(k2, i)) {
                                    const std::size_t q = g.index(k2, i);
                                    trial[q] = std::max(1e-300,
                                        rho[q] + sgn * sc * v[q] / vmax);
                                }
                        d[t] = F.value(trial) - om0;
                    }
                    std::printf("  curv-scan %-10.1e %+16.8e %+16.8e\n",
                                sc, d[0], d[1]);
                }
            }
        }

        // ── saddle escape ───────────────────────────────────────────────
        for (int e = 0; e < escape; ++e) {
            want_curvature = true;
            const double lam0 = F.min_hessian_eigenvalue(rho);
            if (lam0 >= 0.0) {
                std::printf("  escape    lambda_min %.6e >= 0 after %d step(s): "
                            "no negative curvature detected\n", lam0, e);
                break;
            }
            cdft::Field v;
            F.negative_curvature_direction(rho, v);
            const double om0 = F.value(rho);
            int n_failed = 0;
            // Both signs: the curvature direction says WHERE it goes down, not
            // which way.  Scaled to the local density so the kick is a fraction
            // of rho rather than an absolute amount -- an absolute step is
            // astronomically large in the depleted cells.
            double best_om = om0;
            cdft::Field best = rho;
            // v is ALREADY the direction in rho space (the extractor maps its
            // eigenvector back through D^(1/2) before returning).  Scale it by
            // the largest RELATIVE change it would make, so the step is a known
            // fraction of the local density and every cell stays positive.
            double vmax = 0.0;
            for (int k2 = 0; k2 < g.n(); ++k2)
                for (int i = 0; i < ns; ++i)
                    if (F.active(k2, i)) {
                        const std::size_t q = g.index(k2, i);
                        if (rho[q] > 0.0) vmax = std::max(vmax, std::fabs(v[q]) / rho[q]);
                    }
            if (!(vmax > 0.0)) {
                std::printf("  escape    step %d: lambda_min %.3e but the curvature "
                            "direction came back IDENTICALLY ZERO -- the extractor "
                            "failed, nothing was tried\n", e, lam0);
                break;
            }
            // Per-direction outcome, reported separately.  "Neither lowered
            // betaOmega" and "neither re-solve converged" mean opposite things
            // and must never be collapsed into one message.
            for (const double sgn : {1.0, -1.0}) {
                cdft::Field trial = rho;
                for (int k2 = 0; k2 < g.n(); ++k2)
                    for (int i = 0; i < ns; ++i)
                        if (F.active(k2, i)) {
                            const std::size_t q = g.index(k2, i);
                            trial[q] = std::max(1e-300,
                                rho[q] + sgn * 0.2 * v[q] / vmax);
                        }
                // Rebuilt rather than copied: `o` lives inside the ladder loop
                // and the escape runs after it.
                cdft::SolveOptions oe;
                oe.kind = solver_kind;
                oe.tolerance = 1e-11;
                oe.max_iterations = 2000;
                if (!fixed_n.empty()) {
                    oe.fixed_n = fixed_n;
                    oe.kind = cdft::SolverKind::kNewton;
                }
                const cdft::SolveResult se = cdft::solve(F, trial, oe);
                if (!se.converged) {
                    std::printf("  escape    step %d, %s: re-solve DID NOT CONVERGE "
                                "in %d iterations (residual %.2e) -- this direction "
                                "was not actually tested\n",
                                e, sgn > 0 ? "+v" : "-v", se.iterations, se.residual);
                    ++n_failed;
                    continue;
                }
                const double om = F.value(trial);
                std::printf("  escape    step %d, %s: converged, betaOmega %.8f "
                            "(start %.8f, delta %+.3e)\n",
                            e, sgn > 0 ? "+v" : "-v", om, om0, om - om0);
                if (om < best_om) { best_om = om; best = trial; }
            }
            if (best_om >= om0) {
                if (n_failed == 2)
                    std::printf("  escape    step %d: lambda_min %.3e, BOTH re-solves "
                                "failed -- the escape was never tested, this says "
                                "nothing about the saddle\n", e, lam0);
                else
                    std::printf("  escape    step %d: lambda_min %.3e, %d of 2 "
                                "directions tested and none lowered betaOmega -- "
                                "stopping\n", e, lam0, 2 - n_failed);
                break;
            }
            std::printf("  escape    step %d: lambda_min %.3e, betaOmega "
                        "%.6f -> %.6f\n", e, lam0, om0, best_om);
            rho = best;
        }

        if (!fixed_n.empty()) {
            // mu is now an OUTPUT.  Reported per species as the active-cell
            // mean of dF/drho, which is what the projection left undetermined
            // -- and it is the quantity a Maxwell construction needs.
            // ⚠ N is MEASURED from the converged profile, not echoed from the
            // flag.  For a FREE species there is no request to echo -- the line
            // would print the sentinel as though it were a loading, reporting what
            // was asked in place of what happened.  For a HELD one, echoing
            // asserted the constraint where measuring CHECKS it: an N that differs
            // from the request is `impose_n` having failed, which the old line
            // could not have shown.
            cdft::Field gg;
            F.value_and_gradient(rho, gg);
            const double dv_n = g.cell_measure();
            for (int i = 0; i < ns; ++i) {
                double acc = 0.0, n_act = 0.0; int m = 0;
                for (int k2 = 0; k2 < g.n(); ++k2)
                    if (F.active(k2, i)) {
                        const std::size_t q = g.index(k2, i);
                        acc += gg[q]; ++m;
                        n_act += rho[q];
                    }
                n_act *= dv_n;
                const double req = fixed_n[static_cast<std::size_t>(i)];
                std::printf("  fixed N   [%d] N = %.6f molecules %s, beta mu = "
                            "%.10f (bulk limit %.10f)\n", i, n_act,
                            req > 0.0 ? "HELD" : "FREE -- mu is the reservoir's",
                            (m ? acc / m : 0.0) + F.bulk_mu(i), F.bulk_mu(i));
            }
        }
        // Printed at EVERY converged point: comparing two branches at one mu
        // is a comparison of betaOmega and nothing else, and it has to be
        // available without turning on a diagnostic flag.
        const auto t_om0 = std::chrono::steady_clock::now();
        const double om_val = F.value(rho);
        const double t_om = seconds_since(t_om0);
        std::printf("  omega     betaOmega %.10f  (%.2f s)\n", om_val, t_om);
#ifdef CDFT_HAVE_FMSA
        if (finite_eps > 0.0)
            if (const auto* cw = dynamic_cast<const cdft::CompressedFiniteRankWeights*>(F.separable_weights_ptr()))
                if (cw->max_eta_seen() > cdft::FiniteRankCompression{}.eta_max)
                    std::printf("  wdafinite ⚠ rhobar reached packing %.3f, past the compression's sampled %.2f: "
                                "the eps holds only inside it\n",
                                cw->max_eta_seen(), cdft::FiniteRankCompression{}.eta_max);
#endif
        if (F.separable_excursion() > 0.0) {
            if (want_finite && want_msa_exact && !table.finite.per_cell)
                std::printf("  theta     the sampled path exceeded the theta ladder by "
                            "%.3g in total density; theta was extrapolated there\n",
                            F.separable_excursion());
            else
                std::printf("  separable ⚠ the profile went %.3g axis-widths OUTSIDE the "
                            "coefficient table; the clipped scalar is a temporary "
                            "recovery objective, so this answer is not tabulated\n",
                            F.separable_excursion());
        }
        // ── the curvature diagnostic is OPT-IN ───────────────────────────
        //
        // Measured on IRMOF-1 at the WDA-kernel rung: 51.5 s against a 26.2 s
        // solve and a 4.2 s table -- 62% of the run, for a number that is
        // reported and not used.  60 power iterations, each a full
        // hessian_vector, and at this rung that operator carries the whole
        // species-resolved tail.  On the mean-field rung it is a rounding
        // error, which is why it went unnoticed.
        //
        // It stays available because it is what tells a minimum from a saddle,
        // and that question has already been worth asking here -- but an
        // isotherm sweep should not pay for it at every point.
        if (!want_curvature) {
            std::printf("  curvature not computed (--curvature to measure "
                        "lambda_min; it costs more than the solve at this rung)"
                        "; max n3 %.6f\n", F.max_packing(rho));
        } else {
        std::printf("  curvature lambda_min %.6e, max n3 %.6f\n",
                    F.min_hessian_eigenvalue(rho), F.max_packing(rho));
        }
        // ── the rhobar FLOOR, printed whenever it is not the trivial one ─────────────────
        //
        // Only says something for a weight with negative lobes (P6's Curtin-Ashcroft shape, avg=6),
        // where rhobar can be pushed below the profile's own floor and in principle below zero.  For
        // every non-negative weight it is bounded below by min rho and this line is a no-op, so it
        // prints only when the floor is negative or when the weight can produce one.
        {
            const double mn = F.min_rhobar_total_seen();
            const std::vector<double>& lo = F.min_rhobar_seen();
            if (std::isfinite(mn)) {
                std::printf("  rhobar    FLOOR over every evaluation: total %.6e", mn);
                for (std::size_t i = 0; i < lo.size(); ++i) std::printf(", [%zu] %.6e", i, lo[i]);
                if (mn < 0.0)
                    std::printf("\n            ⚠ NEGATIVE in %ld of %d cell-species entries: f(rhobar) and the "
                                "ladder were asked for a density that does not exist\n",
                                F.negative_rhobar_cells(), F.grid().n() * ns);
                else
                    std::printf("\n");
            }
        }
        {
            const cdft::Functional::CellRdaState ms = F.cell_rda_state(rho);
            if (ms.applies) std::printf("  %s\n", ms.summary().c_str());
        }
        // The free-energy table's report above is one line among many, and the paper's
        // kWDAfe_wn3 dense branch sat at 2.7 x the box edge on every point without anyone
        // reading it: the --wdafinite rungs never reached the box retune.  Past the edge the
        // spline continues its end cell's cubic, which at 2.7 x is not the model (FMSA's
        // d f / d rho off by ~8 kT per molecule there).  So the final state says so next to
        // the number it affects.  Below a box that starts at 0 (the d/2 members put rhobar < 0)
        // there is no model value to miss, so that side gets its own line with what rides on it.
        {
            const cdft::Functional::TailTableReport tt = F.tail_table_report(rho, table_check);  // cached
            const std::string w = tt.extrapolation_warning(), lw = tt.low_side_note(),
                              aw = tt.accuracy_warning();
            if (!w.empty()) std::printf("  %s\n", w.c_str());
            if (!aw.empty()) std::printf("  %s\n", aw.c_str());
            if (!lw.empty()) std::printf("  %s\n", lw.c_str());
        }
        std::printf("  betaOmega %.10f\n", s.omega);
    } catch (const std::exception& e) {
        std::cerr << "mof: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

// ⚠ A REFUSAL THAT ABORTS IS WORSE THAN NONE -- the same lesson `slit` learned in `94b52c7`,
// whose commit message asserted that "mof reports the same conditions cleanly because it
// happens to wrap its whole body".  IT DOES NOT.  mof's try opens after the argv loop, so the
// three refusals raised during parsing -- `--avg`'s migration notice, an unknown
// `--wda-blend`, a malformed `--fixed-n` token -- all core-dumped.  The claim was made by
// reading where the try/catch was in `slit` and assuming the other app; measuring it costs one
// command and gives 134.
//
// Split rather than moving the try up, because every variable the run needs (eos, dcf, lad,
// spec, solver_kind, ...) is declared inside the parse region and used after it: an enclosing
// try would put them all out of scope.  A thin wrapper leaves the body untouched -- no
// re-indentation, no scope change, and the inner catch at the end of mof_main keeps its own
// rc 1 for failures during the SOLVE, which stay distinguishable from refusals at rc 2.
int main(int argc, char** argv) {
    try {
        return mof_main(argc, argv);
    } catch (const std::exception& e) {
        // These messages carry their own "mof: " prefix (the convention slit uses too).
        std::cerr << e.what() << "\n";
        return 2;
    }
}
