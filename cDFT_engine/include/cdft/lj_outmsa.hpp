#pragma once
//  cdft::LjOutMsaTail -- a Lennard-Jones fluid in the mean-spherical / mean-field
//  approximation, implemented entirely inside the engine.
//
//  ── why this needs no FMSA, and no Yukawa fit ─────────────────────────────
//  The MSA closure outside the core is c(r) = -beta u(r), and the mean-field
//  (RPA) excess functional (1/2) SumSum Int Int rho_i rho_j beta u_ij is the
//  same statement.  So the tail kernel IS the potential: given LJ parameters
//  and a hard-sphere diameter, nothing else is required.
//
//  That makes the engine a complete, physically meaningful program on its own,
//  and makes FMSA a comparison rather than a dependency.  It is also the path
//  the old prototype actually ran (`cal_ck_LJ_r2k_FMT`), as opposed to the
//  frozen-FMSA variants its driver had disabled.
//
//  ── the split, stated rather than buried ──────────────────────────────────
//  Perturbation theory needs a reference/perturbation split, and the choice
//  changes BOTH the hard-sphere diameter and the tail:
//
//    WCA  split at r_min = 2^(1/6) sigma.  u_0 = u_LJ + eps inside r_min, 0
//         outside; u_1 = -eps inside r_min, u_LJ outside.  The attractive part
//         is CONSTANT in the core, which is what makes mean-field behave.
//         Selected explicitly; the public default is BH.
//    BH   split at sigma.  u_0 = u_LJ inside sigma, 0 outside; u_1 = 0 inside,
//         u_LJ outside.  This is the convention cpp/FMSA_model uses, so a
//         like-for-like comparison against FMSA must select BH.
//
//  In both cases the diameter is the Barker-Henderson integral of the reference
//  part, d_i = Int_0^{r_split} [1 - exp(-beta u_0(r))] dr, evaluated by
//  quadrature here rather than by a fitted correlation -- the fit is what let
//  the old prototype's DFT and bulk EOS disagree about d.
//
//  Units: sigma in whatever length unit the grid uses; eps_over_kT is already
//  reduced (eps/k_B T), so beta() == 1 and every returned energy is in k_B T.

#include "cdft/bulk_model.hpp"
#include "cdft/mbwr.hpp"

#include <optional>
#include <vector>

namespace cdft {

/// How the tail is cut off at r_cut.
///
///     kShifted   u_tail(r) - u_tail(r_cut)   for r_split <= r < r_cut
///     kPlain     u_tail(r)                   for r_split <= r < r_cut
///
/// kShifted is the DEFAULT and matches MOF_ads_cDFT_old's `cal_ck_LJ_r2k_FMT`,
/// which assembles the tail as `4 eps (rho^-12 - rho^-6) - urc`.  It is also
/// the ordinary simulation convention ("truncated and shifted"): subtracting
/// u(r_cut) removes the step at a cutoff beyond r_split, so the potential is
/// CONTINUOUS there. A cutoff inside the unshifted split core still has a step.
///
/// The shift is applied ONLY on r_split <= r < r_cut.  Inside r_split the tail
/// is a split CONVENTION (0 for BH, -eps for WCA), not a physical potential, so
/// there is no discontinuity there for the shift to remove -- and the prototype
/// zeroes that region outright rather than shifting it.  Getting this wrong is
/// worth ~0.2% in the second moment, which is the sort of thing that makes a
/// reproduction check ambiguous.
///
/// It is NOT a small correction.  Measured second moment at sigma = eps/kT = 1,
/// BH split: -9.9% at r_cut = 2.5 sigma, -5.7% at 3 sigma, -1.2% at 5 sigma.
enum class TailTruncation {
    kShifted,
    kPlain,
};

/// Where the pair potential is cut into "core" and "tail", and what the tail is
/// taken to be inside that point.
///
/// kBH IS THE DEFAULT, because it is what MOF_ads_cDFT_old does.  Both of the
/// prototype's LJ routes split at sigma with nothing inside:
///
///     dft_LJ_FMSA_YK.cpp:2163  (cal_ck_LJ_r2k_FMT, the one the driver calls)
///         rho = dis_tri_r(x,y,z) / sigmix[ig][jg];
///         if (rho < 1.0) { wa = 0.0; }
///     dft_LJ_FMSA_YK.cpp:2295  (cal_ck_LJ_dk_FMT)
///         double r_min = sig_ij;   // inner edge (hard-core contact)
///
/// The first of those carried a comment reading "//rho<sig*2^(1/6)", i.e. WCA,
/// which contradicted the code beside it; the code is what runs and the comment
/// has since been corrected in the prototype.  Do not let that comment talk you
/// back into kWCA.
///
/// The choice is NOT a detail.  Measured at eps = 0.40, r_cut = 3 sigma,
/// shifted, the second moments differ by 1.47x (0,0), 1.51x (0,1), 1.59x (1,1)
/// -- an order of magnitude more than the truncation convention's 5.7-9.9% --
/// and betaP by 7.7% (0.524001 WCA vs 0.564614 BH).
///
/// kBH also lines up with the rest of the codebase: cpp/FMSA_model uses the
/// Barker-Henderson convention throughout, and FmsaBulkModel's default
/// TailInside::kZero is the same choice on the adapter side.  So the default is
/// now consistent in all three places.
enum class Split {
    kWCA,  ///< split at r_min = 2^(1/6) sigma; attractive part flat in the core
    kBH,   ///< split at sigma, tail zero inside; the prototype's and FMSA's convention
};

class LjOutMsaTail : public BulkModel {
public:
    /// sigma_i, (eps/kT)_i and the reservoir densities, one entry per species.
    /// Cross terms are Lorentz-Berthelot: sigma_ij = (sigma_i+sigma_j)/2,
    /// eps_ij = sqrt(eps_i eps_j).
    ///
    /// `r_cut` truncates the tail and belongs to the MODEL, not to the
    /// convolution: with kShifted the cutoff value enters the potential itself,
    /// and only the model knows where its own core region ends.  The
    /// Functional's r_cut is then a stencil width, which must cover this.
    LjOutMsaTail(std::vector<double> sigma,
              std::vector<double> eps_over_kT,
              std::vector<double> rho_bulk,
              Split split = Split::kBH,
              double r_cut = 3.0,
              TailTruncation truncation = TailTruncation::kShifted,
              std::optional<FmtFlavour> mbwr_reference = std::nullopt);

    double r_cut() const { return r_cut_; }
    std::optional<double> tail_range() const override { return r_cut_; }
    TailTruncation truncation() const { return trunc_; }

    int    n_species() const override { return static_cast<int>(sigma_.size()); }
    double beta() const override { return 1.0; }   // eps is already reduced
    double hs_diameter(int i) const override { return d_[static_cast<std::size_t>(i)]; }
    double bulk_density(int i) const override { return rho_[static_cast<std::size_t>(i)]; }

    double beta_u_tail(int i, int j, double r) const override;
    /// Moment of the actual retained tail, including positive core-only cutoffs.
    double beta_u_tail_integral(int i, int j) const override;
    std::vector<double> tail_breakpoints(int i, int j) const override {
        // The split, and the cutoff. kShifted makes a cutoff beyond the split
        // continuous; cutting inside the core retains its step. Either way
        // the cell quadratures must not straddle it.
        return {r_split(i, j), r_cut_};
    }

    // ── exposed so tests can check the mixing and the split directly ──────
    double sigma_ij(int i, int j) const;
    double eps_ij(int i, int j) const;
    double r_split(int i, int j) const;   ///< r_min for WCA, sigma for BH
    Split  split() const { return split_; }

    /// beta * u_LJ(r) for the pair, unsplit.  4 eps [(s/r)^12 - (s/r)^6].
    double beta_u_lj(int i, int j, double r) const;

    // ── the MBWR equation of state, when one was asked for ────────────────
    //
    // This is the prototype's `EOS = 1`.  Supplying it turns on beta_f_tail,
    // which is what unlocks the residual rungs -- so the same fluid can be run
    // with its own mean-field free energy (the default) or with the
    // Lennard-Jones equation of state of Johnson, Zollweg & Gubbins.
    //
    // ── what "tail" means here, and why the flavour is needed ──────────
    // beta_f_tail must be the excess free energy that is NOT hard spheres,
    // because FMT supplies that half.  MBWR gives the whole thing, so the
    // hard-sphere reference is subtracted -- and it has to be the SAME one the
    // functional will use, or the two halves would come from different
    // theories and the subtraction would leave a spurious remainder.  That is
    // what `mbwr_reference` names, and `hs_reference()` then makes the
    // Functional refuse any other flavour.
    //
    // ── mixtures: van der Waals one fluid ──────────────────────────────
    // The correlation is for a pure fluid, so a mixture is mapped onto one:
    //
    //     sigma_x^3 = Sum_ij x_i x_j sigma_ij^3
    //     eps_x     = Sum_ij x_i x_j sigma_ij^3 eps_ij / sigma_x^3
    //
    // with Lorentz-Berthelot sigma_ij and eps_ij -- the prototype's mixing,
    // read off `LJ::baex`.
    std::optional<FmtFlavour> hs_reference() const override { return mbwr_ref_; }
    std::optional<double> beta_f_tail(const double* rho) const override;
    /// Analytic, through the one-fluid mapping.  Without it the engine
    /// differences beta_f_tail, and the ~1e-09 of noise that leaves is a floor
    /// the solver cannot get under -- measured as a stall at 9.9e-11 against a
    /// 1e-11 tolerance on the IRMOF-1 case.
    bool beta_f_tail_grad(const double* rho, double* grad) const override;

    /// What this model's tail LEAVES OUT relative to the full, unshifted LJ --
    /// i.e. 4 pi Int r^2 [beta u_LJ - beta u_tail] dr, per pair.
    ///
    /// MBWR was fitted to the FULL Lennard-Jones fluid; this functional solves
    /// LJ truncated at r_cut and (by default) shifted.  Handing MBWR's free
    /// energy straight across the seam therefore gave the bulk equation of state
    /// of a DIFFERENT potential from the one the confined fluid feels, and left
    /// the residual rung quietly carrying the difference as a LOCAL term --
    /// even though that difference has a known r-dependence.  This is the
    /// correction that removes it, so the residual is left carrying only what
    /// mean field actually misses.
    ///
    /// ── the two pieces do NOT rest on equally good ground ────────────────
    /// Both are evaluated at g(r) = 1, which is what makes them closed form.
    ///
    ///   beyond r_cut   g ~ 1 there really does hold -- this is the standard
    ///                  long-range correction every simulation applies, and it
    ///                  is the well-justified half.
    ///   the shift      lives on [r_split, r_cut], INSIDE the correlated
    ///                  region, where g is not 1.  Its mean-field value is
    ///                  exact as an integral over the potential difference, but
    ///                  it is not the true energy difference.
    ///
    /// So a run that wants MBWR to mean what it says is better off with
    /// `TailTruncation::kPlain`.  `lrc_split()` reports the two separately, so
    /// how much weight rests on the second is visible rather than assumed.
    double lrc_moment(int i, int j) const;
    /// The same correction, split into (beyond r_cut, the shift shell).
    /// A core-only cutoff has no shift shell; beyond includes the lost core.
    std::pair<double, double> lrc_split(int i, int j) const;

    /// The one-fluid parameters a composition maps to, exposed so a test can
    /// check the mixing rule rather than a restatement of it.
    void one_fluid(const double* rho, double* sigma3_x, double* eps_x) const;

private:
    std::vector<double> sigma_, eps_, rho_, d_;
    Split split_;
    double r_cut_;
    TailTruncation trunc_;
    std::optional<FmtFlavour> mbwr_ref_;

    /// Barker-Henderson diameter of the reference part, by quadrature.
    double bh_diameter_quadrature(int i) const;
};

}  // namespace cdft
