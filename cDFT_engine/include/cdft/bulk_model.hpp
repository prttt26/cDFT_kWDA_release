#pragma once
//  cdft::BulkModel -- the seam between the inhomogeneous engine and whatever
//  bulk fluid model supplies its inputs.
//
//  DESIGN RULE: this header knows nothing about FMSA, nothing about Eigen, and
//  nothing about geometry.  The engine reaches every bulk model through it, and
//  the only file in the project that names FMSA is adapters/fmsa_bulk_model.
//
//  ── why the surface is this small ─────────────────────────────────────────
//  For an FMT + mean-field functional the engine needs exactly two physical
//  things from the bulk: the hard-sphere diameters that set the FMT weights,
//  and the tail potential that the mean-field term convolves.  Everything else
//  it derives itself.
//
//  The prototype this replaces (MOF_ads_cDFT_old) had a ~20-method surface, but
//  almost all of it existed to feed WDA/LDA machinery -- psi(n) tables, batched
//  c-hat grids, six-term chemical-potential breakdowns.  When WDA is added
//  those come back as ADDITIONAL virtuals; they are not needed to get here.
//
//  ── what is deliberately NOT here: beta*mu and beta*P ─────────────────────
//  The engine derives the reservoir from its OWN functional's bulk limit, and
//  that is what makes a uniform fluid an exact stationary point of Omega.
//  Importing mu from an external equation of state whose bulk limit differs
//  from the functional's breaks that stationarity -- the old prototype paired
//  an MBWR chemical potential with an FMT+RPA functional, and its own driver
//  documents the resulting runs evaporating or condensing without bound
//  (mof_mixture.cpp:96-114).
//
//  An external reservoir remains available as an explicit, reported override.
//  It is not a silent default.
//
//  ── the one thing a model MAY declare about the functional ───────────────
//  `hs_reference()`.  Most models have no opinion -- LjOutMsaTail supplies LJ
//  parameters and a diameter, and the hard-sphere physics is entirely the
//  engine's -- so the default is "none".
//
//  But a model that carries its OWN hard-sphere reference does have one, and
//  then the pairing matters: FMSA's DCF and its free energy are built on a
//  specific FMT flavour, and driving an engine functional of a DIFFERENT
//  flavour with it means the two halves of the calculation disagree about what
//  a hard sphere is.  That is the same class of defect as the prototype's WB2
//  gradient against a WB1 free energy, one level up.  Declaring the reference
//  lets the Functional refuse the mismatch instead of silently averaging two
//  theories.

#include "cdft/fmt.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cdft {

/// One basis function of a separable first-order DCF; see `BulkModel::separable_basis`.
///
/// Deliberately a plain struct in the engine's own namespace rather than the model's
/// type: the engine must not have to include FMSA_model to ask the question, and a
/// second model answering it must not have to match FMSA's headers.
struct SeparableBasisFn {
    double a = 0.0;      ///< inclusive; also the exponential's origin
    double b = 0.0;      ///< exclusive; may be +infinity
    double alpha = 0.0;  ///< decay rate
    int    power = 0;    ///< polynomial power within the piece
};

class BulkModel {
public:
    virtual ~BulkModel() = default;

    virtual int n_species() const = 0;

    /// The FMT flavour this model's own hard-sphere thermodynamics is built on,
    /// if it has one.  Empty (the default) means the model has no opinion and
    /// any flavour is a legitimate pairing.
    ///
    /// When it is set, `Functional` requires it to match its own flavour and
    /// throws otherwise -- see the header note.  Returning a value is therefore
    /// a constraint the model imposes on the engine, so implement it only when
    /// the model really does have a hard-sphere reference of its own.
    virtual std::optional<FmtFlavour> hs_reference() const { return std::nullopt; }


    /// The model's own TAIL excess free energy density at an arbitrary
    /// composition, hard-sphere part excluded.  Empty (the default) means the
    /// model has no tail equation of state of its own.
    ///
    /// Used only by TailTreatment::kModelWtd_Pot_dRho_ResMf, which adds
    ///     Int [ f_model(rhobar) - f_this-functional's-bulk(rhobar) ] dr
    /// on top of the non-local functional.  The subtraction is what prevents
    /// double counting, and it makes the correction vanish IDENTICALLY when the
    /// model is the mean field -- the null test.
    ///
    /// COST: called once per cell per iteration.  A model whose evaluation
    /// means rebuilding itself (FMSA_YK_dp assembles pole tables) is far too
    /// expensive to wire in directly; it has to be tabulated in rho first.
    virtual std::optional<double> beta_f_tail(const double* /*rho*/) const {
        return std::nullopt;
    }

    /// The BOX a tabulated `beta_f_tail` is valid on, per species.
    ///
    /// A model that answers by interpolation has an outer edge, and past it the
    /// interpolant EXTRAPOLATES -- a cubic spline grows cubically out there, so
    /// the failure is silent and unbounded rather than loud.  The kMfBulk_ModelWtd_dBulk
    /// ladder already reports its own clamping (`wda_clamp_report`); this is the
    /// same question for the free-energy table, which had no equivalent.
    ///
    /// false -- the default -- means the model answers in closed form and has no
    /// box to leave.
    virtual bool tail_table_box(double* /*lo*/, double* /*hi*/) const {
        return false;
    }

    /// Rebuild the tabulated `beta_f_tail` on a box that reaches at least
    /// `hi`, and report what was actually granted through `tail_table_box`.
    ///
    /// The box top is a guess made BEFORE the solve -- it is some multiple of
    /// rho_b -- while the density that matters is the profile's own rhobar,
    /// which is only known afterwards.  Same problem the kMfBulk_ModelWtd_dBulk ladder has,
    /// and `retune_wda_ladder` is the same answer: measure the range, then
    /// rebuild once at the right size.  Measured on an attractive slit at
    /// eta_b = 0.02, rhobar peaked at 6.83x the box top, so the guess is not
    /// approximately right.
    ///
    /// Granting can FAIL for a reason that is not a budget: widening the box
    /// walks its nodes into the model's own two-phase gap, where there is no
    /// solution to tabulate.  Implementations must then grant the largest box
    /// they can serve and leave the rest to `tail_table_report` -- refusing
    /// loudly beats extrapolating quietly.
    ///
    /// false -- the default -- means the model tabulates nothing.
    virtual bool retune_tail_table(const double* /*hi*/) { return false; }

    /// The lowest total packing fraction eta = sum_i (pi/6) d_i^3 rho_i at which a sampled check of the
    /// tabulated `beta_f_tail` against the model, on the box it has NOW, failed (each model defines its
    /// samples and criterion; see FmsaBulkModel's), or by convention the box corner when none did.  A
    /// finite-sample screening level, not a certified accuracy range.
    ///
    /// Inside the box is not the same as accurate: a box granted up to the hard-sphere pole is uniform in
    /// rho while the model steepens without bound, and FMSA's 33-node table, within 2e-2 kT per
    /// molecule in d f / d rho up to eta 0.70 on the prototype's samples, is off by 0.2 kT at 0.70-0.75 and by ~2e3 kT near 0.95
    /// (2026-10-28, research/cDFT_WDA_weight/python/ftail_box_eta_bands.py).  A state reading it there
    /// is "covered", so `tail_table_report` used to say nothing.
    ///
    /// NaN -- the default -- means nobody measured it: the report prints the peak and asserts nothing.
    virtual double tail_table_eta_checked() const { return std::numeric_limits<double>::quiet_NaN(); }

    /// ANALYTIC derivatives of `beta_f_tail`, both optional.  Return false --
    /// the default -- and the engine takes finite differences instead.
    ///
    /// Worth supplying, and the reason is a floor rather than a preference.
    /// kModelWtd_Pot_dRho_ResMf needs the second derivative of this scalar, and by finite
    /// differences that costs a second difference of a first difference: the
    /// accuracy floor is macheps/h^2, measured at 1e-04 against 1e-08 for every
    /// other rung's Hessian.  That is enough for a Newton DIRECTION and not
    /// enough to call the Hessian verified.  An analytic derivative removes the
    /// floor entirely, and a model that computes beta_f_tail from a closed form
    /// -- a polynomial surrogate, say -- can usually differentiate it for
    /// almost nothing.
    ///
    /// `grad` has n_species entries; `hess` has n_species^2, row-major, and
    /// must be symmetric.
    virtual bool beta_f_tail_grad(const double* /*rho*/, double* /*grad*/) const {
        return false;
    }
    virtual bool beta_f_tail_hess(const double* /*rho*/, double* /*hess*/) const {
        return false;
    }

    /// Optional third partials on the selected smooth piece, n_species^3
    /// entries indexed [i][j][k]. False requests the existing numerical fallback.
    /// At a piece boundary these are one side's partials; an ordinary functional
    /// Hessian must also account for a declared third-order join below.
    virtual bool beta_f_tail_third_piece(const double* /*rho*/, double* /*third*/) const {
        return false;
    }
    /// Optional fourth partials on the SAME selected piece as beta_f_tail_third_piece, n_species^4 entries
    /// [i][j][k][l].  kModelSmth_ModelAllRho_dSmthSet's Hessian action reads the s-derivative of the third
    /// partials; false makes the engine difference the third partials instead (which at a piece boundary reads
    /// a mixture of the two pieces, and near the table box steps outside it).
    virtual bool beta_f_tail_fourth_piece(const double* /*rho*/, double* /*fourth*/) const {
        return false;
    }
    /// Report a known jump in the radial contraction sum_i rho_i f_ijk.
    /// Purely tangential third-order joins do not enter the cell reference. The default
    /// declares no joins; it is not a differentiability certificate for models
    /// without boundary metadata. A C2 table can expose its actual scalar jumps.
    virtual bool beta_f_tail_third_join(const double* /*rho*/) const { return false; }

    /// Where `beta_f_tail` stops being ONE polynomial along the ray rho = tau * s, 0 < tau < 1.
    ///
    /// Fills `taus` with the breaks (any order, duplicates allowed) and returns the DEGREE of
    /// beta_f_tail in tau between them.  0 -- the default -- means "not piecewise polynomial":
    /// the model answers in closed form and a caller integrating along the ray keeps its own rule.
    ///
    /// Why a caller needs this.  kRayWtd_NoKernel_NoQuad builds psi_l(s) = Int_0^1 d_l f(tau s) dtau
    /// by quadrature, and its uniform-state residual is EXACTLY the quadrature error of
    /// d/dtau[tau d_l f(tau s)] (same nodes for psi and d psi; see `Functional::wda_ca_psi`).
    /// Gauss-Legendre is exact for polynomials and not for piecewise ones: on a tabulated model a
    /// 48-point rule leaves 1e-5..1e-7, erratic in the node count AND in the table's size, because
    /// the error depends on where the knots fall between the nodes.  That erratic behaviour was
    /// first read as a singularity (it is not -- a log converges monotonically) and then as the
    /// table's interpolation error (it is not that either -- the residual compares the table with
    /// itself).  Splitting at the breaks with ceil(degree/2) points per piece is exact, measured
    /// at 1e-15 for every table size, and is cheaper than the rule it replaces.
    virtual int tail_ray_breaks(const double* /*s*/, std::vector<double>& taus) const {
        taus.clear();
        return 0;
    }

    /// The RDA kernel: MINUS the tail's direct correlation function at this
    /// model's own bulk density, -c^(2)_ij(r; rho_b).
    ///
    /// The DEFAULT is beta_u_tail, i.e. the MSA closure c_tail = -beta u.  That
    /// default is not a placeholder -- it is exact for MSA, and because it makes
    /// the kernel DENSITY-INDEPENDENT it collapses RDA back onto mean field
    /// (the reference density has nothing to attach to).  So a model that does
    /// not override this gets RDA == MFA, which is the null test.
    ///
    /// RDA is non-trivial exactly when c^(2) depends on the reference density.
    /// That is what an FMSA-style model supplies and a bare potential cannot.
    virtual double rda_kernel(int i, int j, double r) const {
        return beta_u_tail(i, j, r);
    }
    virtual double rda_kernel_integral(int i, int j) const {
        return beta_u_tail_integral(i, j);
    }

    // ══════════════════════════════════════════════════════════════════
    //  Failure, and why it needs its own channel
    //
    //  Every model here answers in closed form, so nothing below can fail:
    //  `rda_kernel_at` returns a double and always has one.  A model that
    //  SOLVES for its answer -- an OZ iteration, say -- has two ways not to,
    //  and neither is expressible today:
    //
    //    * it does not converge;
    //    * it converges to the WRONG BRANCH, which is worse, because the
    //      functional then converges, the contact theorem holds, and the
    //      uptake is plausible for a fluid nobody asked for.
    //
    //  The obvious channel is the one already here -- return nullopt like
    //  `beta_f_tail` -- and it is the wrong one.  `beta_f_tail`'s nullopt is a
    //  CAPABILITY statement: "this model never has a tail equation of state",
    //  and the engine's documented response is to collapse the residual to its
    //  null test.  A convergence failure is a LIVENESS statement: "this model
    //  has it, and could not compute it here".  Routing the second through the
    //  first would make a failed solve silently select the mean field, which is
    //  precisely the silent degradation this seam already has one instance of
    //  (see the note on beta_f_tail).  The two must not share a channel.
    //
    //  So failure is reported ONCE, UP FRONT, before any table is built --
    //  never from inside the quadrature that consumes the answers.
    // ══════════════════════════════════════════════════════════════════

    /// Why a model could not make itself ready.  Empty `what` means it could.
    ///
    /// A struct rather than a bool because "which node, and what went wrong" is
    /// the whole value of the report: a run that stops saying only "the model
    /// failed" has told the user to go and reproduce it by hand.
    struct Readiness {
        bool ok = true;
        std::string what;    ///< meaningful only when !ok

        /// How many LEADING nodes the model did serve.  -1 means "all of them",
        /// which is what a model that never fails returns by default.
        ///
        /// ── why a count, and why a PREFIX ───────────────────────────────
        /// The first version of this was a bare bool, and it made the ladder's
        /// top a cliff: one node the solver could not do refused the WHOLE run,
        /// even when the real profile reached that density in a handful of
        /// cells.  That is the wrong trade, because the densities a solver
        /// cannot do are not an accident -- past freezing, or inside a
        /// spinodal, there IS no homogeneous fluid, and a ladder that stops
        /// there is reporting physics rather than giving up.
        ///
        /// A prefix rather than an arbitrary subset because the walk is what
        /// makes the answers trustworthy: node m+1 is seeded from node m, so
        /// once one node fails the walk cannot reach any node above it anyway.
        /// A model that could somehow serve node 5 but not node 4 would have
        /// got node 5 by a cold start -- the branch risk this contract exists
        /// to remove.  So the honest report is "I got this far".
        ///
        /// `ok` still means "I served everything you asked".  Partial service
        /// is `ok == false` with `served >= 1`: the caller reads the count and
        /// applies its own policy, because how short a ladder is too short is
        /// the ENGINE's question (it knows the blend needs two nodes and that
        /// the bulk must be bracketed), not the model's.
        int served = -1;

        /// WHY it stopped -- and this is not the same question as "how far".
        ///
        /// ⚠ The two failures below need OPPOSITE responses, and conflating
        /// them cost this project a wrong conclusion once already: "OZ cannot
        /// reach the 2.5 rho_b node" was reported, and was false -- the node
        /// solved fine, the default iteration budget was simply too small
        /// (12970 iterations at mixing 0.35, 7535 at 0.6).  A numerical limit
        /// was read as a physical one, and nothing in this struct could have
        /// caught it.
        ///
        /// Near a spinodal the two COEXIST, and that is the generic case
        /// rather than an exception: critical slowing down makes the Jacobian
        /// approach singular, so the numerical failure is CAUSED by the
        /// physics.  Classification therefore keys on the INDICATOR (see
        /// `BulkModel::spinodal_indicator`), with non-convergence as secondary
        /// evidence:
        ///
        ///     indicator not small + failed  ->  kNumerical
        ///     indicator -> 0      + failed  ->  kPhysical
        ///     indicator -> 0      + solved  ->  valid but ill-conditioned,
        ///                                       which deserves a warning and
        ///                                       currently gets silence
        enum class Kind {
            kUnknown,     ///< the model did not classify -- the safe default
            kNumerical,   ///< no convergence in the budget; the state may exist
            kPhysical,    ///< no homogeneous solution there
        };
        Kind kind = Kind::kUnknown;

        /// The indicator's value at the last node that DID solve, when the
        /// model supplies one.  Reported so a caller can see how close the
        /// boundary was rather than only that it was crossed.
        double indicator = 0.0;

        /// `served` resolved against a request of `n` nodes.
        ///
        /// The unset case reads OFF `ok`, and that asymmetry is the point: a
        /// model written before this field existed returns `{false, "..."}`,
        /// and reading its -1 as "all of them" would turn every old refusal
        /// into a silent full pass -- the exact failure this channel was built
        /// to avoid.  Unset means "all" only when the model said it was ready.
        int served_count(int n) const {
            if (served < 0) return ok ? n : 0;
            return served < n ? served : n;
        }
    };

    /// Make this model ready to answer `rda_kernel_at` at these reference
    /// densities, and say so if it cannot.
    ///
    /// `nodes` is `n_nodes * n_species` doubles, row-major: node m's density
    /// for species i is `nodes[m * n_species + i]`.
    ///
    /// ── the ORDER is a contract, not an accident ────────────────────────
    /// The engine calls this with the nodes ASCENDING in total density, and the
    /// first one may be ZERO.  That has always been true of how the tables get
    /// built -- {0, 0.5, 1, 1.5, 2.5} times the bulk -- but nothing said it, so
    /// a reordering would have silently broken any model that needs to walk
    /// from a solved state to the next one.  It is stated here because that
    /// walk is the only known way to keep an iterative solver on the physical
    /// branch: started cold at each node, a polynomial initial guess picks the
    /// wrong root and the failure is invisible downstream.
    ///
    /// A model that ignores its argument and returns ready -- the default --
    /// keeps the old behaviour exactly: `served = -1` reads as "all of them".
    ///
    /// A model that can only get PART way up must serve the leading nodes it
    /// managed and report the count, rather than throwing the lot away.  See
    /// `Readiness::served`; the engine decides whether the short ladder is
    /// usable, and `build_wda_ladder` is where that policy lives.
    ///
    /// Called ONCE per Functional, before the first table is built.  It is not
    /// called for rungs that never form a per-density table.
    virtual Readiness prepare_reference_densities(const double* /*nodes*/,
                                                  int /*n_nodes*/) const {
        return Readiness{};
    }

    /// How far this state is from losing its homogeneous solution.
    ///
    /// The Baxter factor's determinant at k = 0 -- det[I - sqrt(rho) chat(0)
    /// sqrt(rho)] -- which goes to ZERO at a spinodal.  Exact MSA calls it
    /// det F(0) and an OZ solver reaches it through chat(0); they are the same
    /// object, which is why one name serves both.
    ///
    /// Measured on the exact-MSA mixture, scaling the coupling at fixed
    /// potential: 0.0667 at the last solvable point, no solution one step
    /// later.  So it is a CONTINUOUS early warning available from the solvable
    /// side, not a flag that only appears once the solve has already failed.
    ///
    /// nullopt -- the default -- means the model does not compute it, and the
    /// engine then cannot tell a numerical failure from a physical one.  That
    /// is a real loss of information, not a neutral default.
    virtual std::optional<double> spinodal_indicator(const double* /*rho*/) const {
        return std::nullopt;
    }

    /// The same kernel at an ARBITRARY reference density, -c^(2)_ij(r; rho).
    ///
    /// The default IGNORES rho and returns rda_kernel, i.e. the kernel this
    /// model happens to have at its own bulk state.  That default is the null
    /// test for kMfBulk_ModelWtd_dBulk: a rho-independent kernel makes every table
    /// identical, and since the interpolation weights sum to one the whole
    /// scheme collapses back onto kMfBulk_ModelBulk_dBulk exactly.
    /// ── the separable form of the first-order DCF, IF this model has one ──
    ///
    ///     c1_ij(r; rho) = Sum_m  f_m(rho) * h_m(r),
    ///     h_m(r) = [B(r) - B(-r)] / (2 pi r),
    ///     B(t) = t^power * exp(-alpha (t - a))  on [a, b)
    ///
    /// A model that has this lets a rung transform the basis ONCE per temperature and
    /// interpolate 212 scalars in density, where the WDA ladder has to tabulate whole
    /// kernel spectra at a few reference densities and interpolate between them.
    ///
    /// ⚠ DECLINING IS NORMAL, and it is why this is a query rather than a requirement.
    /// FMSA's c1 comes out of a triple convolution that never leaves the piecewise
    /// poly-exponential class, so it separates exactly.  Nothing guarantees that of
    /// another closure: the exact MSA's core is a degree-22 eliminant with no finite
    /// basis of this shape, and a mean-field tail has no density dependence to
    /// separate in the first place.  A caller must therefore be able to run without
    /// it, and the engine's ladder rung remains the general path.
    ///
    /// The default declines.  Returning true means: `out` holds the basis for pair
    /// (i, j), it is the SAME basis at every density (that is the whole point), and
    /// `separable_coefficients` will fill a vector of the same length and order.
    /// ⚠ The BOX is an argument, and it has to be.  A model may produce a different
    /// number of basis entries at different densities -- FMSA's px algebra trims
    /// coefficients that are numerically zero, so the count moves (208..212 over a scan
    /// of 201 densities) and no single density's basis is a superset of the others'.
    /// A basis reported at one density and used at another therefore overflows the
    /// caller's buffer, which is not a hypothetical: it corrupted the heap the first
    /// time this interface was written without the box.
    ///
    /// So the contract is: report the UNION over [rho_lo, rho_hi], and
    /// `separable_coefficients` fills that layout with zeros where a given density does
    /// not produce an entry.
    /// Explicit capability: within the model's physical domain, normalized
    /// separable coefficients have analytic nonnegative-density face limits,
    /// including the all-zero state. Numerical failures may still be refused.
    virtual bool separable_zero_density() const { return false; }
    virtual bool separable_basis(const double* /*rho_lo*/, const double* /*rho_hi*/,
                                 int /*i*/, int /*j*/,
                                 std::vector<SeparableBasisFn>& /*out*/) const {
        return false;
    }

    /// The coefficients at `rho`, in `separable_basis` order.  Only called when that
    /// returned true; a model that declines the basis need not implement this.
    /// Normalisation: c_ij(r; rho) = Sum_m out[m] h_m(r) with
    /// h_m(r) = [B_m(r) - B_m(-r)] / (2 pi r), B_m(t) = t^power exp(-alpha (t - a)) on [a, b)
    /// -- so every density dependence, including any 1/sqrt(rho_i rho_j), is in `out`.
    /// `out` is indexed by the basis `separable_basis` reported for the SAME box, and
    /// entries this density does not produce are zero.  The box is passed again so the
    /// model can reproduce that layout without the caller having to hand back the list.
    virtual bool separable_coefficients(const double* /*rho_lo*/, const double* /*rho_hi*/,
                                        int /*i*/, int /*j*/, const double* /*rho*/,
                                        double* /*out*/) const {
        return false;
    }

    virtual double rda_kernel_at(int i, int j, double r, const double* /*rho*/) const {
        return rda_kernel(i, j, r);
    }

    /// The range beyond which beta_u_tail is identically zero, if the model
    /// truncates it itself.  Empty means the model supplies an untruncated
    /// potential and the convolution's r_cut does the truncating.
    ///
    /// A model that owns its cutoff must say so, because the convolution would
    /// otherwise truncate a SECOND time and silently solve a different model --
    /// and with a shifted tail the cutoff is part of the potential, so this is
    /// not a stencil detail.
    virtual std::optional<double> tail_range() const { return std::nullopt; }

    /// 1/(k_B T), in whatever energy unit beta_u_tail is expressed in.
    virtual double beta() const = 0;

    /// Hard-sphere DIAMETER d_i(T) of species i -- the FMT weights are built
    /// from R_i = d_i/2.  This is the single source of truth for the diameters:
    /// the old prototype let its FMT weights and its bulk equation of state use
    /// two different Barker-Henderson correlations without ever saying so.
    virtual double hs_diameter(int i) const = 0;

    /// Reservoir partial density of species i.
    virtual double bulk_density(int i) const = 0;

    /// beta * u_tail_ij(r), the perturbation the mean-field term convolves.
    /// Defined for ALL r > 0: what it does inside the core is part of the
    /// model's split convention, not something the engine may assume.
    virtual double beta_u_tail(int i, int j, double r) const = 0;

    /// 4*pi * Int_0^inf r^2 beta_u_tail_ij(r) dr.
    ///
    /// Supplied rather than quadratured because it is closed form for both an
    /// LJ tail and a Yukawa sum, and because it is EXACTLY what the functional's
    /// own bulk limit reduces to -- the mean-field excess free energy density of
    /// a uniform fluid is (1/2) Sum_ij rho_i rho_j * this.  Getting it from a
    /// quadrature would make the bulk limit only approximately self-consistent,
    /// and the uniform-fluid fixed-point gate would degrade from exact to
    /// merely tight.
    virtual double beta_u_tail_integral(int i, int j) const = 0;

    /// Radii where beta_u_tail_ij is non-smooth (a reference/perturbation split
    /// point, a Yukawa contact radius, a cutoff).  The engine puts quadrature
    /// panel boundaries there, so a derivative kink never sits inside a panel.
    ///
    /// A property of the POTENTIAL, not of the geometry, so it belongs on the
    /// seam.  The default of "none" is correct for a smooth tail; getting it
    /// wrong costs accuracy, never correctness.
    virtual std::vector<double> tail_breakpoints(int i, int j) const {
        (void)i; (void)j;
        return {};
    }

    /// Radial RDA-kernel jumps and derivative kinks used by quadrature.
    /// Tabulated correlations can have knots absent from the bare potential.
    /// The default preserves the potential breakpoints for analytic models.
    virtual std::vector<double> rda_breakpoints(int i, int j) const {
        return tail_breakpoints(i, j);
    }
};

}  // namespace cdft
