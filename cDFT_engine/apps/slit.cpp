//  slit -- density profiles of a mixture in a hard slit pore.
//
// Every option is documented in OPTIONS.md, which tools/check_options.py
// audits against this file.
//
//  The engine's reference application.  It solves one well-posed problem
//  completely and reports the exact identities alongside the answer, so a run
//  carries its own evidence: the hard-wall contact theorem, the grand potential
//  against -betaP*V far from the walls, and the adsorption per unit area.
//
//  Usage:
//      slit [key=value ...]
//
//      model=auto|lj|fmsa|oz|msaexact   which bulk model drives the functional.
//                      The friendly spelling of `bulk=` below: auto is -1,
//                      lj is 0, fmsa is 1.  auto derives it from the other
//                      selectors, which is what the engine did before the field
//                      existed.  fmsa needs a build that found cpp/FMSA_model.
//      dfreeze=off|sigma|<T*>|<d0,d1,...>  freeze the Barker-Henderson diameter (fmsa
//                      only, default off).  d_BH moves with T, and that is the
//                      SOLE source of T-inconsistency here: frozen, beta*F is
//                      exactly quadratic in beta and U = d(betaF)/dbeta is
//                      exact.  Irrelevant at fixed T -- everything the engine
//                      computes is a rho-derivative -- and needed for a SERIES
//                      in T: isosteric heat, heat capacity, thermodynamic
//                      integration.  `sigma` pins at sigma_LJ, which also
//                      empties the LJ shell.  README 2.2b.
//      fmt=rosenfeld|wb1|wb2      FMT flavour (default wb2 -- mixtures want it).
//                      rosenfeld is the PY-consistent one: its N=1 EOS is the
//                      PY compressibility result, not Carnahan-Starling.
//
//      ── the tail selectors, spelled as the input file spells them ──────
//      eos=0|1|2       where the bulk free energy comes from (default 2)
//      route=0|1       energy or compressibility, for eos=0 only
//      dcf=0|1|2|3|4|5|6 where the tail kernel comes from (default 0); 3 = the model's
//                      c^(2) at the self-consistent cell reference density (periodic;
//                      eos picks psi: 2 = mean field, 0 = the model's); 4 = f and
//                      c^(2) at the box average, no root (cRDA); 5 = f and c^(2) at the
//                      LOCAL smoothed density w*rho, fluctuation rho - w*rho (WdaFluct;
//                      eos=0 only).  Unlike 1..4 it contains no rho_b at all; 6 = dcf=2 with
//                      its quadratic form expanded about ZERO instead of rho_b -- i.e. 5 with
//                      the two terms it dropped put back (eos=0 only; also rho_b-free)
//      avg=0|1|2|3|4|5 which weight averages the density entering the tail
//                      (3 = sphere of radius d, 3D only; 4 = Tarazona's density-dependent
//                      weight, self-consistent rhobar in closed form per cell; 5 = the same
//                      form with FMSA's own EXACT coefficients of c + beta u, model=fmsa only)
//      hs=0|1|2        HS_functional, the integer spelling of fmt=
//      gapbridge=none|linear|cubic|quintic|shapedelta|shapequintic
//                      shapequintic is the RECOMMENDED form for this model: the
//                      reference (FMSA) is the same theory linearised, analytic,
//                      and always constructible here, so it cannot be missing.
//                      how a table node inside
//                      two-phase gap is filled (bulk=3 only, default none =
//                      refuse).  Run both and report the spread: see
//                      cDFT_engine/SPINODAL.md.
//      bulk=0|1|2|3    Bulk_model, the integer spelling of model=.  3 is the
//                      exact MSA, mounted on the SAME Yukawa tail bulk=2 solves
//                      numerically -- so 3 against 2 with closure=2 is analytic
//                      against numerical on one identical system.
//      closure=0|1|2|3 PY / HNC / MSA / HNCB, for bulk=2 only (default HNC)
//      ozgrid=<n>      OZ radial points                (default 1024)
//      ozbox=<x>       OZ box, the first excluded r    (default 16)
//      ozmix=<x>       OZ Picard fraction              (default 0.6)
//      ozmaxit=<n>     OZ iterations per ramp step     (default 40000)
//      ozmethod=picard|newton  OZ iteration per ramp step (default picard); newton = Newton-Krylov with the
//                      exact Jacobian (OzMethod::kNewtonKrylov, research/oz_newton): same equations and root
//      ozu=<f[,f...]>  OZ pair tail from LAMMPS table files instead of the single Yukawa: one file per
//                      pair, (0,0),(0,1),...,(1,1); needs ozubeta.  The core stays sigma_ij = (d_i + d_j)/2.
//      ozubeta=<x>     beta for the table's energies (no default: the table does not know its temperature)
//      spinprobes=<n>  cells the closing spinodal report may probe (default 4096); 0 skips the report
//
//      wdaeta=<x>      kMfBulk_ModelWtd_dBulk ladder: eta ceiling  (default 0.70, TableSpec::Ladder)
//      (wdatop was removed 2026-09-01: the ladder ceiling in rho_b is the
//       scout's variable, not an input -- see the note at the read site)
//      wdanodes=<n>    nodes above the bulk            (default 4; ALSO the exact-MSA finite rung's theta-ladder nodes, default 33)
//      wdalow=<n>      nodes between 0 and the bulk    (default 4)
//      wdapasses=<n>   ladder retune passes allowed    (default 2)
//      wdafinite=0|1   kMfBulk_ModelWtd_dBulk with FMSA's density dependence in CLOSED FORM
//                      (model=fmsa): the kernel is Sum_p g_p(rhobar) H_p exactly,
//                      so there is no ladder, no scout, no retune and no blend.
//                      Mixtures included: the rank-law channel tables (the default)
//                      are each symmetric on their own, and the keys are paired into
//                      transpose groups -- M-1/M-2/M-6 in test_finite_rank_mixture
//                      gate two of them, shared-rate and pair-specific, pointwise
//                      against a reference at 1e-9 with w-d.  Declines to the ladder,
//                      and says so, only if the tables still cannot be made
//                      symmetric.  finite_rank_kernel.hpp.
//      wdafinite_eps=<e> compress those tables by SVD to relative error e over total
//                      packing <= 0.55 (implies wdafinite=1; 0 = exact, the default)
//      wdafinite_keys=0|1  build those tables on the KEYS (transpose groups) instead of the RANK-LAW
//                      CHANNELS, which are the default: the channels are 2 rank K~ + 3 per rate group,
//                      exact -- 5 N_tail + 1 tables for a shared-rate Berthelot mixture at any species
//                      count, against N_rate N_species(7N_species+3)/2 + 1 keys (finite_rank_kernel.hpp).
//                      The two are one functional, so this moves nothing but rounding.
//                      (wdafinite_channels=1 still names the default explicitly.)
//      wdaexact=0|1    the same tables under kCompressSmth_ModelAllRho_dSmthSet (the quadratic completion): exact at
//                      second order at EVERY uniform density, bulk = compressibility route of
//                      c1.  Needs EOS=2, DCF_model=2 (kMfBulk_ModelWtd_dBulk), one species, a linear weight;
//                      refused otherwise (implies wdafinite=1)
//      refree=0|1      kModelSmth_ModelAllRho_dSmthSet (short name kWDAfe since 2026-11-18): the wdaexact tables with
//                      the MODEL's bulk, through a route add-on of shape S (research/cDFT_WDA_weight/
//                      ENGINE_REFREE_DESIGN.md).  Implies wdaexact=1's tables.  A MIXTURE is built on kWDA since
//                      2026-11-27 (Backends::refree_on_kwda; NAMING.md §10): kWDA's N0-min bulk is f_K
//                      (kWDAfe_n0min_S?), or kWDA_ray's ray bulk with wdaexact_ray=1 (kWDAfe_ray_S?).
//      refree_shape=mayer|mayer01|ww  S, REQUIRED with refree=1 (NAMING.md §10, renamed 2026-11-29 by kernel family):
//                      mayer = the Mayer family's common Frobenius projection S_mayer, Codex's S_* (kWDAfe_Smayer;
//                      archived name kWDAfe_Sx; `sstar` is an alias), mayer01 = the Mayer correction of pair 0-1
//                      alone (kWDAfe_Smayer01, archived kWDAfe_SM; one species: its own pair),
//                      ww = w * w (one species: the control kWDAfe_Sww; a mixture on kWDA: the EXPLICIT diagonal shape
//                      S = diag(W_i * W_i), kWDAfe_n0min_Swwdiag / kWDAfe_ray_Swwdiag, user 2026-11-29)
//      refree_projection=0|1  a mixture kWDAfe by the compatible-projection construction before 2026-11-27
//                      (kWDAfe_cp_S?; common sphere of radius lambda x mean d), to reproduce archived runs
//      fewda2=0|1      kModelWtd2_Pot_dRho_ResMf (short name feWDA2, NAMING.md §10; cdft/fewda2.hpp): the fe-WDA
//                      add-on (eos=0 dcf=0) split into a kappa channel f_k(s) + Sum_i b_i d_i f_k(s) t_i at
//                      s_i = W(R_i) * rho_i, t_i = dW/dR * rho_i, and an m channel f_E(s^m) - P(s^m) at s^m_i =
//                      W(d_i) * rho_i; f_k = P - 1/2 s.M.s, P the N0 Hessian projection of FMSA's K0 (finite-rank
//                      tables, as wdaexact_n0min).  model=fmsa only; the tail weight is W(d_i) (kSphereDiameter).
//      fewda2_R=<R1[,R2..]>  the kappa radii R_i, absolute; REQUIRED with fewda2=1 (no default: each shape is a
//                      different functional)
//      fewda2_b=<b1[,b2..]>  the radius-derivative coefficients b_i, absolute; REQUIRED with fewda2=1
//      evaluate=0|1    with in=: print beta Omega / A of the functional at the seed profile and stop (no solve;
//                      no ladder widening).  A diagnostic, for comparing two functionals on one profile
//      fewdaS=0|1      the feWDA2 rung's S channel E_S = Sum [1/2 rho.kappa (S * rho) - 1/2 s.kappa s] (mof --fewda-S),
//                      S the model's vacuum core shape on the kz axis of mof's spectrum.  Implies fewda2=1; without
//                      fewda2_R/fewda2_b the kappa channel takes R = d_i, b = 0 (feWDA_S).  Periodic box (as slit's)
//      fewdaS_kappaR=<L1[,L2..]>  the S channel's amplitude radii, absolute: kappa at W(L_i) * rho (feWDA_S[L];
//                      mof --fewda-S-kappa-R); needs fewdaS=1
//      fewda2_eta=<e>  the projection's fit domain, total packing fraction (default 0.6)
//      fewda2_degree=<P>  the projection's total degree (default 0 = by species count; one species: 18)
//      tailhermite=0|1   the C^3 Hermite FMSA tail table (degree 7 per axis, exact node derivatives by automatic
//                      differentiation; FmsaBulkModel::set_tail_hermite).  Implied by refree=1, where 0 is refused.
//      taildirect=0|1    f_tail by the closed form at every evaluation, no table read (FmsaBulkModel::set_tail_direct;
//                      mof --fmsa-direct).  FMSA mixture model only
//      wdaexact_ray=0|1  allow kCompressSmth_ModelAllRho_dSmthSet for a MIXTURE through the RAY approximation (implies
//                      wdaexact=1; OFF by default).  The free energy is integrated along the
//                      constant-composition ray, which always exists: the reservoir and the
//                      DILATION channel are then exact and the COMPOSITION channel is wrong by the
//                      model's X3 violation (FMSA: S(k) 1e-3..2e-2, more near an instability --
//                      research/wda_exact_mixture).  Printed as an approximation, never silent.
//      wdaexact_n0min=0|1  allow kCompressSmth_ModelAllRho_dSmthSet for a MIXTURE with the N0-MINIMISED bulk instead (implies
//                      wdaexact=1; excludes wdaexact_ray).  The bulk f is the least-squares Hessian
//                      projection of K0 on eta <= wdaexact_n0min_eta: the smallest k = 0 error any
//                      functional has there, and nothing pointwise exact (not the dilation channel, not
//                      the pure-fluid axes) -- research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md §4.B.
//                      How far rhobar went past eta_max is printed after the solve.
//      wdaexact_ladder=0|1  the same rung on the LADDER's tables instead of the closed-form finite-rank ones (hkWDA-N,
//                      NAMING.md §10; mof --wdaexact-ladder): the separable weights are the ladder's own blend in the
//                      total density (cdft::LadderRayWeights), the ray integrals split at the node knots; a mixture
//                      takes the N0-min bulk.  With refree=1 it is hkWDAfe-N, kWDAfe on that kernel: f_K = the ladder
//                      kernel's own ray integral for one species (user 2026-11-28), its N0-min bulk for a mixture.  Set
//                      the ladder by wdanodes/wdaeta/wdascout/wdaray; no retune passes (as mof).  Excludes wdaexact_ray
//                      and the S(0) variants.
//      wdaexact_n0min_eta=<e>     the fit domain's total packing fraction (default 0.6)
//      wdaexact_n0min_degree=<P>  the projection's total degree (default 0 = by species count)
//      wdaexact_scc=0|1  allow kCompressSmth_ModelAllRho_dSmthSet for a BINARY with the S_cc(0)-EXACT bulk instead (implies wdaexact=1;
//                      excludes wdaexact_ray and wdaexact_n0min).  The N0-minimised projection with S_cc(0)
//                      held exact on eta <= wdaexact_n0min_eta, read from this run's own hard spheres (fmt=):
//                      concentration fluctuations and the demixing spinodal kept, the dilation channel not
//                      (MIXTURE_WDA_VERSIONS.md §4.C).  The report prints the S_cc error it reached.
//      wdaexact_snn=0|1  the same for S_NN(0) instead of S_cc(0) (implies wdaexact=1; excludes wdaexact_scc,
//                      wdaexact_ray and wdaexact_n0min): the DENSITY fluctuations x^.a~^-1.x^ -- the k -> 0
//                      scattering intensity, the total compressibility including the composition coupling --
//                      held exact on the same domain (MIXTURE_WDA_VERSIONS.md §4.F).  Only one S(0) scalar can
//                      be held at a time; the report prints the S_NN error it reached.
//      wdaexact_spinodal=0|1  hold only the SPINODAL LOCUS det M = 0 (implies wdaexact=1; excludes the others):
//                      both branches of it -- the VLE and LLE spinodals -- wherever they lie inside
//                      wdaexact_n0min_eta.  One condition per CURVE point instead of one per state, so the N0
//                      error stays at the plain projection's (MIXTURE_WDA_VERSIONS.md §4.I).  The report prints
//                      how many locus points were found and how far the spinodal moved.
//      wdaexact_scc_weight=<w>    the constraint's final penalty of either (default 0 = by the residual form:
//                      1e8 for S_cc's division-free residual, 1e4 for S_NN's relative one)
//      wdaexact_gauge=0|1  the STATIONARY gauge G = grad f - 1/2 Sum Lambda m s on a mixture's bulk (ray,
//                      N0-min or S_cc) with a linear weight (automatic with avg=4/5, whose density-dependent
//                      weight needs it; MIXTURE_WDA_VERSIONS.md §9).  avg=4/5 with wdaexact works for one species
//                      and for every mixture bulk (the ray one through third-order jets of the weights).
//      wdaca=0|1       the CURTIN-ASHCROFT rung (TailTreatment::kRayWtd_NoKernel_NoQuad): F = Int Sum_l rho_l psi_l(rhobar),
//                      psi the ray integral of the model's own tail free energy.  This is the form the
//                      MIXTURE WEIGHT was derived for (research/mixture_wda_weight), so it is the rung that
//                      can ask "which weight is better".  Needs a model with beta_f_tail and its analytic
//                      gradient and Hessian (model=fmsa has them); it overrides the rung the selectors chose.
//      wdaca_tables=0|1  take psi from the finite-rank TABLES instead of the model's f_tail -- the
//                      compressibility route of that kernel, which is what a density-dependent weight is
//                      solved against (implies wdafinite=1).
//      matrixweight=<path>  load an exported MIXTURE MATRIX weight (cdft::MixtureWeightFile) and use it:
//                      rhobar_a = Sum_j W_aj(rhobar) * rho_j with the file's antisymmetric CA gauge.  Sets
//                      the weight to kTarazonaMatrix and requires wdaca=1 (the weight was solved for that
//                      rung).  An export carrying a `model` line is CHECKED against the mounted model --
//                      sigma_LJ, eps and the diameters -- and a mismatch is refused, because a weight
//                      belongs to ONE model (research/fmsa_mixture_weight).
//      wdasmooth=0|1|2 blend interpolant: 0 linear (C0), 1 cubic Hermite
//                      (C1, default), 2 not-a-knot spline (C2)
//      wdatensor=0|1   build the full N-dimensional table instead of a path
//                      (default 0; exponential, and no exact Hessian -- use
//                      solver=anderson)
//      wdascout=0|1    cheap first pass to locate the range  (default 1)
//      wdaconv=<x>     double n_down until betaOmega/A moves less than x
//                      (default 0 = off; prints a ladder error bound)
//      wdaradius=<x>   the weight sphere's radius as a multiple of d, which
//                      OVERRIDES avg=: 0.5 reproduces avg=2 (w-n3) and 1.0
//                      reproduces avg=3 (w-d), and anything else is a radius
//                      neither selector can spell.  Off (<= 0) by default.
//                      `mof` has had this as --wda-radius; without it here the
//                      radius scan could not be run in 1D at all, which is the
//                      geometry where it is cheap enough to scan.
//      wdaray=0|1      make the reference path follow the profile's own
//                      composition, pinned at rho_b      (default 0 --
//                      it BREAKS the contact theorem, see below)
//
//      The last two are not decoration.  The densest reference node kMfBulk_ModelWtd_dBulk
//      asks for is 2.5x the bulk, and at the library default (mixing 0.35,
//      5000 iterations) that node stalls at 6.9e-08 -- not diverging, just short
//      of the 1e-10 tolerance, which prepare_reference_densities correctly
//      refuses.  Measured: mixing 0.6 converges it in 7535 iterations, and 0.35
//      gets there too given 12970.  Mixing 0.9 diverges, so more is not better.
//
//  ── why these are the input file's spellings, and integers ───────────────
//  They are read into a cdft::ModelSpec and validated by ITS accessors, which
//  is the same object `read_mof_input` fills.  Before that, `slit` had its own
//  parser and its own words for one of the selectors and no way at all to say
//  the other three: six of the engine's eight tail rungs were unreachable from
//  here, and `fmt=wb1` against `HS_functional 1` was two spellings that had
//  already begun to drift.
//
//  The FLUID layer is deliberately NOT shared.  A FluidSpec carries sigma in A,
//  epsilon in K and a temperature; `slit` works in reduced units where `eps=` is
//  already beta*epsilon and sigma is a ratio.  Forcing one onto the other would
//  invent a temperature that means nothing here.  The MODEL layer has no units
//  in it at all, which is exactly why it is the one that travels.
//      split=bh|wca    reference/perturbation split for model=lj (default bh).
//                      bh cuts at sigma with a zero tail inside, which is what
//                      MOF_ads_cDFT_old does; wca cuts at 2^(1/6) sigma.  The
//                      second moments differ by ~1.5x, so this is not a detail.
//      solver=anderson|picard|cg|fire|newton          (default anderson)
//                      newton is fastest and its iteration count does not grow
//                      with the grid.  All five reach the same accuracy.
//      rho=<a,b>       bulk densities, one per species (default 0.20,0.08)
//      eps=<a,b>       eps/kT per species              (default 0.40,0.28)
//      sigma=<a,b>     LJ sigma per species            (default 1.0,1.4)
//      H=<x>           slit width                      (default 12)
//      wall=grav       hard walls at 0 and H PLUS a linear field beta v = grav*(z - H/2), the sealed-cell
//                      gravity problem.  `grav=<slope>` (1/sigma, required) and `gravmass=<m1/m0,..>` for a
//                      mixture.  rho= is then the density at the MIDPLANE, unless `gravz0=<z>` pins the field's
//                      zero -- which only matters at fixed mu, where leaving it at H/2 would move beta v at the
//                      bottom whenever H changes and so confound a box-height test with a change of field.  Two uses: a density gradient that
//                      sweeps a wide range continuously (the hardest case for one reference density), and,
//                      below T_c, an interface whose height is SELECTED by the field rather than by a film
//                      fraction -- it sits where beta v = beta mu_res - beta mu_coex, so it reads out the
//                      rung's own coexistence mu.  The dilute limit is the barometric law, which validates it.
//      cellregion=W|acc|<zlo>,<zhi>   the REGION the cell rungs (dcf=3 scRDA, dcf=4 cRDA) average over: W = wall face to
//                      wall face [0, H]; acc = what the smallest species' centres can reach [d/2, H - d/2]; or explicit.
//                      Default: none = the whole box, wall slab included -- which is what a periodic cell wants and
//                      NOT what a slit wants (the reference then moves with wallslab=).  Refused for wall=none|sites.
//      wallslab=<x>    wall slab thickness (default rcut + 1).  It severs the periodic wrap for the
//                      PAIR POTENTIAL; a density-dependent weight has its own, longer range, so a wall
//                      number taken with one (Gamma, contact value) needs a slab thicker than THAT.
//      dz=<x>          grid spacing                    (default 0.02)
//      rcut=<x>        pair-potential cutoff           (default 3.0)
//      tstar=<x>       T* for model=fmsa               (default 2.5)
//      tailinside=<s>  tail inside the hard core: zero | constant (default zero)
//      tablenodes=<n>  nodes per species of the FMSA tail free-energy spline (default 17, the
//                      model's).  beta mu is that spline's DERIVATIVE and carries a sawtooth of
//                      ~2e-04 kT at 17; same switch as mof's --fmsa-nodes
//      onefluid=total|tail  model=fmsa on the fe-WDA rung (eos=0 dcf=0) only: take the free
//                      energy from the equivalent PURE FMSA fluid at the van der Waals
//                      one-fluid (sigma_x, eps_x) instead of FMSA's true mixture -- the
//                      mixture treatment of the MBWR route on FMSA's equation of state.
//                      total = the whole excess (hard spheres at the one fluid's own BH
//                      diameter included); tail = the tail only.  Same switch as mof
//                      --fmsa-onefluid.  Diameters, potential and mean-field kernel stay
//                      the mixture's, so against the default the run differs in f alone.
//      fbump=<c,...>   model=fmsa, eos=0: add Delta f = 1/2 n (rho - ref)^T C (rho - ref) to the
//                      tail free energy (adapters/f_tail_bump.hpp).  C is symmetric, given as
//                      its upper triangle row by row (one species: one number).  At ref it
//                      leaves beta P, beta mu and the diameters unchanged and moves only
//                      d beta P / d rho, by rho_ref^2 C for one species.  A research knob,
//                      not a model.  fbumpref=<rho,...> sets ref (default: rho=)
//      tstarmf=<T>     eos=0 dcf=0 (kModelWtd_Pot_dRho_ResMf) only: the mean-field temperature.
//                      The non-local term 1/2 rho K rho and its subtraction 1/2 rhobar M rhobar
//                      are multiplied by s = tstar/tstarmf; f, the diameters and the bulk (mu, P)
//                      are not.  A research knob (research/cDFT_WDA_weight/data/h8_overads/
//                      MF_PREREG.md), default tstarmf = tstar.
//      incore=lj|2yk   what the ENERGY route's free energy carries on the shell
//                      R < r < sigma (default lj).  lj keeps the shell patch --
//                      the 2YK tail already covers that shell, and the patch ADDS
//                      a first-order LJ term on top of it, weighted by g at
//                      contact -- which makes the free
//                      energy a HYBRID.  2yk drops it, so the Hamiltonian is the
//                      2YK potential and nothing else.  ⚠ Needed whenever this
//                      model is compared with anything PURE 2YK (the mean-field
//                      channel, the compressibility route, model=msaexact): the
//                      "same potential" gate reads beta_u_tail_integral, which
//                      the patch does not enter, so it passes while the free
//                      energies differ by the shell.  Same switch as mof --incore.
//      out=<path>      write the profile to this file  (default none)
//      in=<path>       SEED from a profile written by out= (default none).
//                      Without this every point is a cold solve, so there are
//                      no ascending/descending BRANCHES to speak of -- and below
//                      T_c the branches are the result. Added 2026-09-14 for the
//                      staged-filling control; the IRMOF-1 findings it mirrors
//                      all rest on continuation.
//
//  ── the geometry, and why the box is bigger than the slit ────────────────
//  The box is PERIODIC and the fluid is confined to 0 < z < H, so the excluded
//  region wraps into one contiguous slab.  That slab is made thicker than rcut,
//  which severs the wrap-around interaction exactly rather than approximately:
//  with a thin wall the two fluid faces would still interact through it and
//  every identity below would pick up a spurious term.
//
//  ── output paths are per-run ─────────────────────────────────────────────
//  The prototype truncated a fixed `density.dat` on every call to final(), so
//  only the last run of a sweep survived.  Here the path is an argument and
//  nothing is written unless one is given.

#include "cdft/config.hpp"
#include "cdft/hs_dcf.hpp"
#include "cdft/lj_outmsa.hpp"
#include "cdft/command_line.hpp"
#include "cdft/solver.hpp"
#include "cdft/mixture_weight_file.hpp"
#include "cdft/tail_convolution.hpp"
#include "cdft/weights.hpp"
#include "cdft/ladder_weights.hpp"
#include "cdft/hessian_projection.hpp"

#ifdef CDFT_HAVE_FMSA
#include "finite_rank_kernel.hpp"
#include "fmsa_tarazona.hpp"
#include "fmsa_bulk_model.hpp"
#include "fmsa_one_fluid_bulk_model.hpp"
#include "f_tail_bump.hpp"
#endif
#ifdef CDFT_HAVE_OZ
#include "oz_bulk_model.hpp"
#endif
#ifdef CDFT_HAVE_MSA_EXACT
#include "exact_msa_rung.hpp"
#include "msa_exact_bulk_model.hpp"
#include "msa_pair_yukawa.hpp"
#ifdef CDFT_HAVE_FMSA
#include "msa_fmsa_reference.hpp"
#endif
#endif
#ifdef CDFT_HAVE_SCOZA
#include "scoza_bulk_model.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/// A LAMMPS `pair_style table` section's (r, e), linear in r^2 between nodes as LAMMPS reads an RSQ table
/// that matches its internal grid, and zero beyond the last node (the table's cut, unshifted).
class PairTable {
public:
    explicit PairTable(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("slit: cannot read ozu table '" + path + "'");
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            long index;
            double r, e, f;
            if (ss >> index >> r >> e >> f) {
                if (!r2_.empty() && r * r <= r2_.back())
                    throw std::runtime_error("slit: ozu table '" + path + "' is not increasing in r at node "
                                             + std::to_string(index));
                r2_.push_back(r * r);
                e_.push_back(e);
            }
        }
        if (r2_.size() < 2) throw std::runtime_error("slit: ozu table '" + path + "' has no data rows");
    }
    double operator()(double r) const {
        const double x = r * r;
        if (x >= r2_.back()) return 0.0;
        if (x <= r2_.front()) return e_.front();
        const std::size_t hi = static_cast<std::size_t>(std::upper_bound(r2_.begin(), r2_.end(), x) - r2_.begin());
        const double t = (x - r2_[hi - 1]) / (r2_[hi] - r2_[hi - 1]);
        return (1.0 - t) * e_[hi - 1] + t * e_[hi];
    }
    double cut() const { return std::sqrt(r2_.back()); }
private:
    std::vector<double> r2_, e_;
};

std::map<std::string, std::string> parse(int argc, char** argv) {
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (eq == std::string::npos) {
            std::cerr << "slit: expected key=value, got '" << a << "'\n";
            std::exit(2);
        }
        kv[a.substr(0, eq)] = a.substr(eq + 1);
    }
    return kv;
}

#ifdef CDFT_HAVE_FMSA
// The Barker-Henderson diameter MOVES with temperature, and that is the sole
// source of T-inconsistency in this model: with it frozen, beta*F is exactly
// quadratic in beta (third differences at machine zero, ~1e-13) so
// U = d(betaF)/dbeta is exact; with it moving they are 3e-03..3e-01.  Nothing
// at FIXED T is affected either way -- every quantity the engine computes is a
// rho-derivative -- so this matters only for a series in T: isosteric heat,
// heat capacity, thermodynamic integration.  README section 2.2b.
//
// Returns an empty vector for "let it move", which is the default and what the
// model has always done.
Vector frozen_diameters(const std::string& how, const Vector& sigma,
                        const std::vector<double>& eps, double tstar) {
    if (how.empty() || how == "0" || how == "off") return Vector{};
    if (how == "sigma") return sigma;          // pin at sigma_LJ; also empties
                                               // the LJ shell, since R = sigma
    if (how.find(',') != std::string::npos) {  // an explicit list, one diameter per species: what an
        Vector d;                              // exported weight with dfix = 1 has to be matched against
        std::size_t at = 0;
        while (at <= how.size()) {
            const std::size_t c = how.find(',', at);
            d.push_back(std::stod(how.substr(at, c == std::string::npos ? std::string::npos : c - at)));
            if (c == std::string::npos) break;
            at = c + 1;
        }
        if (d.size() != sigma.size())
            throw std::invalid_argument("dfreeze: " + std::to_string(d.size()) + " diameters for "
                                        + std::to_string(sigma.size()) + " species");
        return d;
    }
    const double tf = std::stod(how);
    if (!(tf > 0.0))
        throw std::invalid_argument("dfreeze must be off, sigma, or a positive T*");
    Vector x(sigma.size());
    for (std::size_t i = 0; i < sigma.size(); ++i) x[i] = 1.0 / sigma.size();
    // A throwaway model at the freezing temperature, read for its diameters.
    const FMSA_YK_dp probe(sigma, Vector(eps.begin(), eps.end()), x, 0.1, tf, 2,
                           Vector{}, Vector{}, InputType::kLJ, Vector{},
                           FmtVersion::kWB2, false);
    Vector d(sigma.size());
    for (std::size_t i = 0; i < sigma.size(); ++i)
        d[i] = probe.radii(static_cast<int>(i), static_cast<int>(i));
    return d;
}
#endif

// ⚠ EVERY OPTION slit ACTUALLY READS PASSES THROUGH THESE FOUR, so marking here
// covers all 86 call sites without a hand-maintained key list -- the kind of list
// that has gone stale twice in this repo already.  What it buys: `slit ... zzz=1`
// used to run normally and say nothing, so an option that is MISSPELLED, or that
// exists on another branch but not this build, was indistinguishable from one that
// worked.  That cost a set of runs labelled `tablenodes=65` on 2026-09-21 which
// had all run at the default 17, because slit on main has no such option at all
// (only mof does) and said so by staying silent.
static std::set<std::string> g_read_keys;
static void mark_read(const std::string& k) { g_read_keys.insert(k); }

/// True if `k` was given, and MARKS it read.  For the few sites that test
/// presence directly instead of taking a default.
static bool has_key(const std::map<std::string, std::string>& kv,
                    const std::string& k) {
    mark_read(k);
    return kv.count(k) != 0;
}


/// ⚠ OPTIONS THAT WERE GIVEN AND NEVER READ, reported on EVERY exit path.
///
/// An RAII guard rather than a block at the end of main, because slit returns
/// early in several places (`bulkonly=1` is one) and a block at the end reaches
/// none of them -- which this check itself demonstrated on its first version.
///
/// Why it exists: slit's key=value parser ignores anything it does not know, so
/// `zzz=1` ran normally and said nothing.  A MISSPELLED option, or one that
/// exists on another branch but not in this build, was indistinguishable from
/// one that took effect.  Measured cost, 2026-09-21: a set of runs labelled
/// `tablenodes=65` had all run at the default 17, because slit on main has no
/// such option (only mof does) -- and nothing said so.
///
/// A WARNING and not an error: a hard failure would break archived command
/// lines carrying a key that was always inert, and that tells nobody anything
/// they can act on.  This does.
struct UnreadKeyWarner {
    const std::map<std::string, std::string>& kv;
    ~UnreadKeyWarner() {
        std::vector<std::string> unread;
        for (const auto& e : kv)
            if (!g_read_keys.count(e.first)) unread.push_back(e.first);
        if (unread.empty()) return;
        std::fprintf(stderr,
            "\n\u26a0 slit: %zu option%s given but NEVER READ by this run:\n",
            unread.size(), unread.size() == 1 ? "" : "s");
        for (const auto& k : unread)
            std::fprintf(stderr, "    %s=%s\n", k.c_str(), kv.at(k).c_str());
        std::fprintf(stderr,
            "  They had NO EFFECT.  Either misspelled, or valid for a different\n"
            "  model/backend than the one this run used, or not present in this\n"
            "  build at all.  See OPTIONS.md.\n");
    }
};

std::string get(const std::map<std::string, std::string>& kv,
                const std::string& k, const std::string& fallback) {
    mark_read(k);
    const auto it = kv.find(k);
    return it == kv.end() ? fallback : it->second;
}

double getd(const std::map<std::string, std::string>& kv,
            const std::string& k, double fallback) {
    mark_read(k);
    const auto it = kv.find(k);
    return it == kv.end() ? fallback : std::stod(it->second);
}

int geti(const std::map<std::string, std::string>& kv,
         const std::string& k, int fallback) {
    mark_read(k);
    const auto it = kv.find(k);
    if (it == kv.end()) return fallback;
    try {
        std::size_t used = 0;
        const int value = std::stoi(it->second, &used, 10);
        if (used == it->second.size()) return value;
    } catch (const std::exception&) {}
    throw std::invalid_argument(k + " needs a whole decimal integer in int range");
}

// strtod retains representable subnormal radii; underflow to zero is refused.
// The whole token must name a positive finite binary64 value.
double positive_radius(const std::string& text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || end != text.c_str() + text.size()
        || !std::isfinite(value) || !(value > 0.0))
        throw std::invalid_argument("slit: wdaradius needs a whole positive finite real value");
    return value;
}

std::vector<double> getv(const std::map<std::string, std::string>& kv,
                         const std::string& k, std::vector<double> fallback) {
    mark_read(k);
    const auto it = kv.find(k);
    if (it == kv.end()) return fallback;
    std::vector<double> v;
    std::stringstream ss(it->second);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
    return v;
}

/// Quadratic through the first three cell averages, evaluated at the first
/// active cell's left face -- which IS the effective wall, because the
/// exclusion mask is the only thing the functional knows about the geometry.
/// A periodic lattice of Gaussian wells -- the 1D stand-in for a MOF cell.
class SiteLattice : public cdft::ExternalPotential {
public:
    SiteLattice(double depth, double lattice, double width)
        : depth_(depth), lat_(lattice), w_(width) {}
    double beta_v(int, cdft::Vec3 r) const override {
        // distance to the nearest site, sites at 0, lat, 2*lat, ...
        double t = std::fmod(r.z, lat_);
        if (t < 0.0) t += lat_;
        const double d = std::min(t, lat_ - t);
        return -depth_ * std::exp(-0.5 * d * d / (w_ * w_));
    }
private:
    double depth_, lat_, w_;
};

/// Hard walls at 0 and H PLUS a linear potential -- the standard model of a fluid settling under
/// gravity in a sealed cell, and the cheapest system whose density sweeps a wide range CONTINUOUSLY.
///
/// beta v_i(z) = grav_i * (z - z0) on top of the hard exclusion, with grav_i per species so a mixture
/// settles by mass.  Two things make it worth having beside the walls (research/open_region_rda):
///   * a single reference density has to cover the whole gradient, which is the hardest case for any
///     single-point rung, and nothing else in the benchmark set does it without a wall potential;
///   * below T_c the interface position is SELECTED by the field rather than by a film fraction --
///     at reservoir mu the interface sits where beta v = beta mu_res - beta mu_coex, so its height is
///     a direct readout of the rung's OWN coexistence chemical potential.
/// The dilute limit is the barometric law rho(z) = rho(z0) exp(-beta v), which is what validates it.
class LinearField : public cdft::ExternalPotential {
public:
    LinearField(std::vector<double> diameters, double zl, double zr, std::vector<double> grav, double z0)
        : wall_(std::move(diameters), zl, zr), g_(std::move(grav)), z0_(z0) {}
    double beta_v(int species, cdft::Vec3 r) const override {
        const double w = wall_.beta_v(species, r);
        if (!std::isfinite(w)) return w;
        return w + g_[static_cast<std::size_t>(species)] * (r.z - z0_);
    }
private:
    cdft::HardWall wall_;
    std::vector<double> g_;
    double z0_;
};

double contact_density(const cdft::Functional& F, const cdft::Field& rho, int i) {
    const cdft::Geometry& g = F.grid();
    int k0 = -1;
    for (int k = 0; k < g.n(); ++k)
        if (F.active(k, i)) { k0 = k; break; }
    if (k0 < 0 || k0 + 2 >= g.n()) return 0.0;
    return (11.0 * rho[g.index(k0,     i)]
          -  7.0 * rho[g.index(k0 + 1, i)]
          +  2.0 * rho[g.index(k0 + 2, i)]) / 6.0;
}

}  // namespace

int main(int argc, char** argv) {
    // FIRST, before parsing -- a run that dies in its own argument handling still
    // says what it was handed.  See cdft/command_line.hpp for why this is here.
    cdft::echo_command_line(argc, argv, "slit");
    const auto kv = parse(argc, argv);
    const UnreadKeyWarner unread_guard{kv};   // fires on EVERY exit path

    const std::string which  = get(kv, "model",  "auto");
    const std::string fmtstr = get(kv, "fmt",    "");
    const std::string splits = get(kv, "split",  "bh");
    const std::string solvs  = get(kv, "solver", "anderson");
    const std::string outp   = get(kv, "out",    "");
    const std::string inp    = get(kv, "in",     "");
    const bool evaluate_only = getd(kv, "evaluate", 0.0) != 0.0;
    if (evaluate_only && inp.empty()) {
        std::cerr << "slit: evaluate=1 needs in=<profile>\n";
        return 2;
    }

    const std::vector<double> sigma = getv(kv, "sigma", {1.0, 1.4});
    const std::vector<double> eps   = getv(kv, "eps",   {0.40, 0.28});
    const std::vector<double> rho_b = getv(kv, "rho",   {0.20, 0.08});
    const double H     = getd(kv, "H",     12.0);
    const double dz    = getd(kv, "dz",    0.02);
    const double r_cut = getd(kv, "rcut",  3.0);
    const double tstar = getd(kv, "tstar", 2.5);

    // `weights=` is the slit spelling of mof's --weights (user 2026-11-21: one global choice
    // of how weight kernels are discretised, each kernel overridable).  slit is planar: its
    // FMT weights and the tail sphere weight are cell integrals of the 1D profile
    // (weights.hpp), the only discretisation 1D has.  So `cell` is accepted and changes
    // nothing, and `fourier` -- mof's spectrum-sampled 3D kernels -- is refused rather than
    // read as a request this program cannot honour.
    {
        const std::string w = get(kv, "weights", "cell");
        if (w == "fourier") {
            std::cerr << "slit: weights=fourier has no 1D counterpart: slit's FMT and sphere weights "
                         "are cell integrals, the only discretisation it has (the Fourier-sampled "
                         "kernels are mof's 3D grid).  Use weights=cell or omit it.\n";
            return 2;
        }
        if (w != "cell") {
            std::cerr << "slit: weights takes cell (fourier exists only in mof), not '" << w << "'\n";
            return 2;
        }
    }

    if (sigma.size() != eps.size() || sigma.size() != rho_b.size()) {
        std::cerr << "slit: sigma, eps and rho must have the same length\n";
        return 2;
    }

    // ── the selectors, in the engine's one representation ────────────────
    //
    // `fmt=` is the friendly spelling of `hs=` and nothing more: it sets the
    // same field, so there is one reading of it and not two.  Giving both is an
    // error rather than a precedence rule -- a precedence rule is how two
    // spellings quietly disagree.
    cdft::ModelSpec spec;
    spec.hs_functional = 1;          // slit's default: White-Bear II
    try {
    if (!fmtstr.empty()) {
        if (has_key(kv, "hs")) {
            std::cerr << "slit: fmt= and hs= name the same selector "
                         "(HS_functional). Give one.\n";
            return 2;
        }
        if      (fmtstr == "wb1")       spec.hs_functional = 0;
        else if (fmtstr == "wb2")       spec.hs_functional = 1;
        else if (fmtstr == "rosenfeld") spec.hs_functional = 2;
        else {
            std::cerr << "slit: fmt must be 'rosenfeld', 'wb1' or 'wb2', got '"
                      << fmtstr << "'\n";
            return 2;
        }
    } else {
        spec.hs_functional = geti(kv, "hs", 1);
    }
    spec.eos          = geti(kv, "eos",   2);
    spec.eos_route    = geti(kv, "route", -1);
    spec.dcf_model    = geti(kv, "dcf",   0);
    } catch (const std::exception& e) {
        std::cerr << "slit: " << e.what() << "\n";
        return 2;
    }
    // How the tail is continued INSIDE the hard core.  Both mount points used
    // to hardcode kZero while OzBulkModel clamps at the contact value, so the
    // one convention the engine has two of was not comparable.  It is a real
    // modelling choice (Barker-Henderson vs a WCA-style flat continuation), and
    // it changes the mean-field moment by 4 pi eps R^3 / 3 per pair.
    const std::string tail_inside_s = get(kv, "tailinside", "zero");
    if (tail_inside_s != "zero" && tail_inside_s != "constant") {
        std::cerr << "slit: tailinside must be zero or constant\n"; return 2;
    }
#ifdef CDFT_HAVE_FMSA
    const cdft::TailInside tail_inside = tail_inside_s == "constant"
                                       ? cdft::TailInside::kConstant
                                       : cdft::TailInside::kZero;
#endif
    // ⚠ Read EARLY, because the gap-bridge donors below capture it BY VALUE: the run's
    // choice has to reach THEM too, or an `incore=2yk` run would bridge with a donor that
    // still carries the shell patch.  Both donors take it even though only the free-energy
    // one changes a number today (core_ is read in one place, fmsa_bulk_model.cpp:247,
    // reached via tail_free_energy_direct, while rda_kernel_at never touches it); the kernel
    // donor takes it so the two bridges keep sharing ONE reference -- the invariant the
    // set_gap_kernel comment below protects, after the two once gave OPPOSITE answers about
    // the curvature inside one gap (SPINODAL.md A.5.1).
    const std::string incore_s = get(kv, "incore", "lj");
    if (incore_s != "lj" && incore_s != "2yk") {
        std::cerr << "slit: incore must be lj or 2yk (got \"" << incore_s << "\")\n";
        return 2;
    }
    [[maybe_unused]] const bool pure_2yk = incore_s == "2yk";
    // Read here so that it is refused on every mount that would drop it, not only
    // looked at on the one that honours it.
    const std::string onefluid_s = get(kv, "onefluid", "");
    if (!onefluid_s.empty() && onefluid_s != "total" && onefluid_s != "tail") {
        std::cerr << "slit: onefluid must be total or tail (got \"" << onefluid_s << "\")\n";
        return 2;
    }
    // `fbump=`: the bulk-only stiffness knob (adapters/f_tail_bump.hpp).  Read here for
    // the same reason as onefluid=: refused on every mount that would drop it.
    const std::vector<double> fbump_tri = getv(kv, "fbump", {});
    const std::vector<double> fbump_ref = getv(kv, "fbumpref", rho_b);
    // `tstarmf=`: the mean-field temperature T_mf (Functional's mf_scale = tstar / tstarmf).  Checked against
    // the rung once every override of it is known, below; tstarmf = tstar is s = 1 exactly, i.e. no knob.
    const bool has_tstarmf = has_key(kv, "tstarmf");
    const double tstarmf = getd(kv, "tstarmf", tstar);
    const double mf_scale = tstar / tstarmf;
    // ⚠⚠ API CHANGE -- `avg=` is GONE.  See cDFT_engine/WEIGHTSPEC.md.
    //    One integer used to encode the weight's SHAPE, its DENSITY DEPENDENCE and its
    //    COEFFICIENT SOURCE at once.  Those are separate flags now, and the radius is a
    //    parameter OF the sphere rather than a global override -- which is what makes
    //    "a radius on a packing weight" impossible to write rather than merely refused.
    // ⚠ WRAPPED so that a refusal EXITS rather than ABORTS.
    //
    // Every check in this block throws, and `slit` has no try/catch around main -- so each
    // of them reached std::terminate and dumped core, printing its (good) message through
    // the terminate handler instead of through the app.  Measured 2026-09-23:
    // `wdashape=delta wdaradius=0.7` gave rc 134 and "terminate called after throwing".
    // A refusal that crashes is worse than none: a core dump is indistinguishable from a
    // bug at the call site, and a driver that checks exit codes cannot tell "you asked for
    // something impossible" from "the engine broke".  `mof` reports the same conditions
    // cleanly only because it happens to wrap its whole body; this is the same convention,
    // and the one slit already uses twenty lines below for `bulk_kind` and `dfreeze`.
    //
    // The body is deliberately NOT re-indented: a 70-line whitespace change would bury the
    // one line that matters in a diff two sessions are both editing.
    try {
    if (kv.count("avg"))
        throw std::runtime_error(
            "slit: `avg=` no longer exists; one integer cannot carry three axes. Write instead: "
            "avg=0 -> wdashape=potential; avg=1 -> wdashape=delta; avg=2 or an omitted avg -> "
            "wdashape=sphere wdaradius=0.5 (written out: omitting both gives 1.0 d since 2026-10-06); avg=3 -> wdashape=sphere "
            "wdaradius=1.0; avg=4 -> wdashape=packing; avg=5 -> wdashape=packing wdacoeff=fmsa; "
            "avg=6 is 3D only. Every one of those produces the numbers it produced before -- the "
            "measurements are in cDFT_engine/WEIGHTSPEC.md.");
    {
        // ⭐ AXIS 5 (species coupling) IS WIRED HERE, and it has to be.  `matrixweight=` used to set
        //    only the app's own local TailWeight, leaving `spec.weight` still saying "sphere" -- and
        //    a sphere HAS a radius, so the app went on to set one on a weight that cannot honour it.
        //    Two sources of truth for one question is precisely what this split exists to remove, and
        //    the regression that surfaced it was the new consistency assertion firing on every
        //    matrixweight run.  It goes FIRST so that a `wdaradius=` given alongside is refused by the
        //    shape check below rather than silently landing on a weight that has no radius.
        const std::string mwf = get(kv, "matrixweight", "");
        if (!mwf.empty()) {
            spec.weight.shape       = cdft::WeightSpec::Shape::kPacking;
            spec.weight.coupling    = cdft::WeightSpec::Coupling::kMatrix;
            spec.weight.matrix_file = mwf;
            spec.weight.specified   = true;
        }
        const std::string shape_s = get(kv, "wdashape", "");
        if (!shape_s.empty()) {
            if      (shape_s == "potential") spec.weight.shape = cdft::WeightSpec::Shape::kPotential;
            else if (shape_s == "delta")     spec.weight.shape = cdft::WeightSpec::Shape::kDelta;
            else if (shape_s == "sphere")    spec.weight.shape = cdft::WeightSpec::Shape::kSphere;
            else if (shape_s == "stretched") spec.weight.shape = cdft::WeightSpec::Shape::kStretchedExp;
            else if (shape_s == "packing")   spec.weight.shape = cdft::WeightSpec::Shape::kPacking;
            else
                // This is where the old Tail_average range check went.  It can name the legal
                // spellings, which an integer range check never could.
                throw std::runtime_error(
                    "slit: wdashape=" + shape_s + " names no shape (potential, delta, sphere, "
                    "stretched, packing).");
            spec.weight.specified = true;
        }
        if (kv.count("wdaradius")) {
            // ⭐ THE RADIUS BELONGS TO THE SPHERE, so asking for one on any other shape is an
            //    error HERE rather than a no-op discovered later.  Until 2026-09-22 this
            //    combination was accepted, silently ignored, and announced as an override --
            //    a whole radius sweep could be run, logged and read as a result without ever
            //    having happened.  Measured then: avg=4 and avg=5 bit-identical across radii on
            //    every state and rung of the pre-change baseline (20/20 on gamma AND profile).
            if (spec.weight.shape != cdft::WeightSpec::Shape::kSphere)
                throw std::runtime_error(
                    "slit: wdaradius= with wdashape=" + shape_s + ". The radius is a parameter of "
                    "the SPHERE and that shape has none -- its width is set by its own parameters "
                    "(the density, for packing; sigma and p, for stretched). This used to be "
                    "accepted and silently ignored while the banner claimed an override.");
            spec.weight.sphere_radius_scale = positive_radius(get(kv, "wdaradius", "1.0"));
            spec.weight.specified = true;
        }
        const std::string coeff_s = get(kv, "wdacoeff", "");
        if (!coeff_s.empty()) {
            if (spec.weight.shape != cdft::WeightSpec::Shape::kPacking)
                throw std::runtime_error(
                    "slit: wdacoeff= with wdashape=" + shape_s + ". Only the packing weight has a "
                    "coefficient source to choose.");
            if      (coeff_s == "published") spec.weight.coefficients = cdft::WeightSpec::Coefficients::kPublished;
            else if (coeff_s == "fmsa")      spec.weight.coefficients = cdft::WeightSpec::Coefficients::kFmsaExact;
            else
                throw std::runtime_error(
                    "slit: wdacoeff=" + coeff_s + " names no source (published, fmsa).");
            spec.weight.specified = true;
        }
    }
    } catch (const std::exception& e) {
        // The messages above already carry the "slit: " prefix.
        std::cerr << e.what() << "\n";
        return 2;
    }

    // ── TableSpec: HOW the kernel and the bulk tables are evaluated ─────────────────────
    // Every table option is read HERE, into spec.table, and read back from there -- the
    // same struct mof fills from its flags, so the two applications cannot drift apart in
    // what a spelling means.  (The --wdaexact family also implies the finite-rank mode; that
    // is applied where those keys are read, below.)
    try {
        cdft::TableSpec& tb = spec.table;
        cdft::TableSpec::Ladder& L = tb.ladder;
        if (has_key(kv, "wdaeta"))    { L.eta_max = getd(kv, "wdaeta", L.eta_max);                        tb.ladder_specified = true; }
        if (has_key(kv, "wdanodes"))  { L.n_up    = static_cast<int>(getd(kv, "wdanodes", L.n_up));      tb.ladder_specified = true; }
        if (has_key(kv, "wdalow"))    { L.n_down  = static_cast<int>(getd(kv, "wdalow", L.n_down));      tb.ladder_specified = true; }
        if (has_key(kv, "wdatensor")) { L.tensor  = getd(kv, "wdatensor", 0.0) != 0.0;                    tb.ladder_specified = true; }
        if (has_key(kv, "wdaray"))    { L.follow_path = geti(kv, "wdaray", 1) != 0;                       tb.ladder_specified = true; }
        if (has_key(kv, "wdasmooth")) {   // 0 linear (C0), 1 Hermite (C1, default), 2 not-a-knot spline (C2)
            const int b = geti(kv, "wdasmooth", 1);
            // It used to CLAMP (<= 0 linear, >= 2 spline) while mof's --wda-blend refused
            // anything it could not name; one meaning, so refuse here too.
            if (b < 0 || b > 2)
                throw std::runtime_error("slit: wdasmooth=" + std::to_string(b)
                                         + " names no interpolant (0 linear, 1 hermite, 2 spline)");
            L.blend = b == 0 ? cdft::WdaBlend::kLinear : b == 1 ? cdft::WdaBlend::kHermite
                                                                : cdft::WdaBlend::kSpline;
            tb.ladder_specified = true;
        }
        const bool keys = geti(kv, "wdafinite_keys", 0) != 0;
        const bool chans = geti(kv, "wdafinite_channels", 0) != 0;
        if (keys && chans)
            throw std::runtime_error("slit: wdafinite_keys=1 and wdafinite_channels=1 ask for two different bases");
        tb.finite.eps = getd(kv, "wdafinite_eps", 0.0);
        tb.finite.basis = keys ? cdft::TableSpec::FiniteRank::Basis::kKeys
                               : cdft::TableSpec::FiniteRank::Basis::kChannels;
        tb.finite.per_cell = geti(kv, "wdafinite_percell", 0) != 0;
        // ⚠ the SAME key as L.n_up, with its own default -- see FiniteRank::msa_theta_nodes
        tb.finite.msa_theta_nodes = static_cast<int>(getd(kv, "wdanodes", tb.finite.msa_theta_nodes));
        if (getd(kv, "wdafinite", 0.0) != 0.0 || tb.finite.eps > 0.0 || keys || chans) {
            tb.kernel = cdft::TableSpec::Kernel::kFiniteRank;
            tb.kernel_specified = true;
        }
        // FMSA's tail table.  `tableclamp` is ONE key for both bulk tables (mof spells them
        // --fmsa-clamp and --msa-clamp); only one model is mounted, so it lands in both.
        if (has_key(kv, "tablenodes")) { tb.fmsa.nodes = static_cast<int>(getd(kv, "tablenodes", 0.0)); tb.fmsa.specified = true; }
        if (has_key(kv, "boxlegacy"))  { tb.fmsa.legacy_box = getd(kv, "boxlegacy", 0.0) != 0.0;     tb.fmsa.specified = true; }
        if (has_key(kv, "tableclamp")) { tb.fmsa.face_clamp = tb.msa.face_clamp = geti(kv, "tableclamp", 1) != 0; }
        spec.oz_closure = geti(kv, "closure", -1);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }

    // The 1D Functional takes a flavour and builds the VECTOR form; there is no
    // parameter to hand it a scalar one.  Refusing beats accepting and ignoring:
    // `hsform=1` would otherwise run and report the other functional's answer.
    if (has_key(kv, "hsform")) {
        std::cerr << "slit: hsform= is not available here -- the 1D Functional "
                     "builds the vector form and has no parameter for a scalar "
                     "one. It is gated in test_fft3d G-8 / G-9 on the 3D path.\n";
        return 2;
    }

    // `model=` and `bulk=` are the same field, so slit no longer decides the
    // mount itself: it fills ModelSpec::bulk_model and asks bulk_kind(), which
    // is the same call `mof` makes and the same refusals.  This used to be a
    // private if-chain here, and it is exactly the kind of second opinion the
    // config split exists to remove.
    cdft::ModelSpec::BulkKind bulk = cdft::ModelSpec::BulkKind::kLjMsa;
    try {
    if (which != "auto") {
        if (has_key(kv, "bulk")) {
            std::cerr << "slit: model= and bulk= name the same selector "
                         "(Bulk_model). Give one.\n";
            return 2;
        }
        if      (which == "lj")   spec.bulk_model = 0;
        else if (which == "fmsa") spec.bulk_model = 1;
        else if (which == "oz")   spec.bulk_model = 2;
        else if (which == "msaexact") spec.bulk_model = 3;
        else if (which == "scozafmsa") spec.bulk_model = 4;
        else if (which == "scozaexact") spec.bulk_model = 5;
        else {
            // 'msaexact' is accepted three lines up; leaving it out of this
            // message sent `model=msa` away believing the exact MSA had no
            // spelling here at all.  The list and the parser are the same set.
            std::cerr << "slit: model must be auto, lj, fmsa, oz, msaexact, "
                         "scozafmsa or scozaexact; got '" << which << "'\n";
            return 2;
        }
    } else {
        spec.bulk_model = geti(kv, "bulk", -1);
    }
    bulk = spec.bulk_kind();
    }
    catch (const std::exception& e) { std::cerr << "slit: " << e.what() << "\n"; return 2; }
    const std::string mount = bulk == cdft::ModelSpec::BulkKind::kFmsa ? "fmsa"
                            : bulk == cdft::ModelSpec::BulkKind::kOz   ? "oz"
                            : bulk == cdft::ModelSpec::BulkKind::kMsaExact ? "msaexact"
                            : bulk == cdft::ModelSpec::BulkKind::kScozaFmsa ? "scozafmsa"
                            : bulk == cdft::ModelSpec::BulkKind::kScozaMsaExact ? "scozaexact"
                                                                          : "lj";
    if (has_key(kv, "scozatable") && mount != "scozafmsa" && mount != "scozaexact") {
        std::cerr << "slit: scozatable= needs model=scozafmsa or model=scozaexact\n";
        return 2;
    }

    // The mount is resolved BEFORE the rung, and that order is not cosmetic:
    // `tail_treatment()` validates the mount first (an illegal one leaves
    // nothing for a rung to be a statement about), so a spec that is still
    // half-filled reports the wrong field.  My first version parsed `model=`
    // after this block and `closure=9 model=oz` came back complaining about
    // "Bulk_model = -1".
    cdft::FmtFlavour flavour;
    cdft::TailTreatment rung;
    cdft::TailWeight weight;
    try {
        flavour = spec.fmt_flavour();     // the SAME validation the file gets
        rung    = spec.tail_treatment();
        weight  = spec.tail_weight();
    } catch (const std::exception& e) {
        std::cerr << "slit: " << e.what() << "\n";
        return 2;
    }
    // Report the shared selector relation before constructing a model or grid.
    // Later application-specific overrides (for example wdaca) are not resolved here.
    try {
        const int check_selectors = geti(kv, "checkselectors", 0);
        if (check_selectors < 0 || check_selectors > 1)
            throw std::invalid_argument("checkselectors needs 0 or 1");
        if (check_selectors) {
            std::printf("SELECTORS eos=%d route=%d hs=%d dcf=%d bulk=%d closure=%d "
                        "weight_specified=%d shape=%d coeff=%d radius=%.17g "
                        "mount=%d flavour=%d fmt_form=%d base_rung=%s\n",
                        spec.eos, spec.eos_route, spec.hs_functional, spec.dcf_model,
                        spec.bulk_model, spec.oz_closure, int(spec.weight.specified),
                        int(spec.weight.shape), int(spec.weight.coefficients),
                        spec.weight.sphere_radius_scale, int(bulk), int(flavour),
                        int(spec.fmt_form()), cdft::name(rung));
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << "slit: " << e.what() << "\n";
        return 2;
    }
    const char* fmt_name = flavour == cdft::FmtFlavour::kWB1 ? "wb1"
                         : flavour == cdft::FmtFlavour::kWB2 ? "wb2" : "rosenfeld";

    // `onefluid=` modifies the FMSA mount's free energy and nothing else, so it is
    // legal exactly where that free energy is the only thing the model is asked
    // for beyond its potential: the fe-WDA rung, on the energy route.  The one
    // fluid has no mixture kernel; beside FMSA's true-mixture c^(1) it would put
    // two mixture treatments in one functional.
    if (!onefluid_s.empty()) {
        const char* why = nullptr;
        if (mount != "fmsa")
            why = "it needs model=fmsa (the MBWR route is one-fluid already, and the other "
                  "models have no pure-fluid table here)";
        else if (rung != cdft::TailTreatment::kModelWtd_Pot_dRho_ResMf)
            why = "it replaces the free energy of the fe-WDA rung only (eos=0 dcf=0)";
        else if (spec.compressibility_route())
            why = "it is the energy route's pure-fluid free energy; route=1 is not tabulated for it";
        else if (geti(kv, "wdaca", 0) != 0)
            why = "wdaca=1 replaces the rung it applies to";
        else if (!spec.table.fmsa.face_clamp)
            // tablenodes / boxlegacy are refused by cdft::check_table below; tableclamp is ONE
            // key for both bulk tables there (no provenance bit), so it is caught here.
            why = "tableclamp shapes the MIXTURE free-energy table, which it does not read (its "
                  "own is F(rho*, beta eps), 129 x 17 nodes, clamped at rho* = 0)";
        if (why) {
            std::cerr << "slit: onefluid=" << onefluid_s << " is refused: " << why << ".\n";
            return 2;
        }
    }
    // `fbump=` changes beta_f_tail and nothing else, so a rung that never reads the
    // model's free energy would run unchanged while the header said otherwise.
    if (!fbump_tri.empty()) {
        const std::size_t nsp = rho_b.size();
        const char* why = nullptr;
        if (mount != "fmsa")
            why = "it is mounted on the FMSA bulk model only";
        else if (spec.eos_kind() != cdft::ModelSpec::EosKind::kMicro)
            why = "it changes the model's own free energy, which only eos=0 reads";
        else if (!onefluid_s.empty())
            why = "onefluid= mounts a different free energy";
        else if (fbump_tri.size() != nsp * (nsp + 1) / 2)
            why = "it needs the upper triangle of C, n_species (n_species + 1) / 2 numbers";
        else if (fbump_ref.size() != nsp)
            why = "fbumpref= needs one density per species";
        if (why) {
            std::cerr << "slit: fbump= is refused: " << why << ".\n";
            return 2;
        }
    }
    // (rung, table) and (mount, table): one function, the same one mof calls.
    if (has_key(kv, "tableclamp") && mount != "fmsa" && mount != "msaexact") {
        std::cerr << "slit: tableclamp= shapes the FMSA or exact-MSA bulk table, and model=" << mount
                  << " mounts neither.\n";
        return 2;
    }
    // `taildirect=1`: f_tail by the closed form at every evaluation (FmsaBulkModel::set_tail_direct, as mof's
    // --fmsa-direct).  Only the FMSA mixture model has that closed form to read.
    const bool tail_direct = getd(kv, "taildirect", 0.0) != 0.0;
    if (tail_direct && (mount != "fmsa" || !onefluid_s.empty())) {
        std::cerr << "slit: taildirect=1 evaluates FMSA's energy-route f_tail by its closed form; model=" << mount
                  << (onefluid_s.empty() ? "" : " with onefluid=") << onefluid_s
                  << " is not the FMSA mixture model, so there is nothing for it to replace.\n";
        return 2;
    }
    try {
        for (const std::string& note : cdft::check_table(spec, rung, !onefluid_s.empty()))
            std::printf("  note: %s\n", note.c_str());
    } catch (const std::exception& e) {
        std::cerr << "slit: " << e.what() << "\n";
        return 2;
    }

    const cdft::Split split =
        (splits == "wca") ? cdft::Split::kWCA : cdft::Split::kBH;
    cdft::SolverKind kind = cdft::SolverKind::kAnderson;
    if      (solvs == "picard") kind = cdft::SolverKind::kPicard;
    else if (solvs == "cg")     kind = cdft::SolverKind::kConjugateGradient;
    else if (solvs == "fire")   kind = cdft::SolverKind::kFire;
    else if (solvs == "newton") kind = cdft::SolverKind::kNewton;
    else if (solvs != "anderson") {
        std::cerr << "slit: solver must be one of picard|anderson|cg|fire|newton,"
                     " got '" << solvs << "'\n";
        return 2;
    }

    // ── the bulk model, behind the seam ──────────────────────────────────
    //
    // WHICH model is a consequence of the selectors, not a fifth free choice:
    // one BulkModel supplies beta_u_tail, rda_kernel AND beta_f_tail together,
    // so asking for FMSA's kernel and mounting the LJ fluid would take the two
    // halves from different models.  `needs_fmsa()` is the same predicate the
    // input-file path uses.
    //
    // Naming a model explicitly is still allowed, and CHECKED.  `model=fmsa`
    // with the default selectors is legitimate and not reachable from an
    // input.dat: it is the mean field of the 2YK FIT rather than of the true
    // LJ, and those differ by 14-17% in the second moment.


    std::unique_ptr<cdft::BulkModel> model;
#ifdef CDFT_HAVE_MSA_EXACT
    const cdft::MsaExactBulkModel* msa_exact = nullptr;   // for its own reports
#endif
    if (mount == "scozafmsa" || mount == "scozaexact") {
#ifdef CDFT_HAVE_SCOZA
        if (!has_key(kv, "scozatable")) {
            std::cerr << "slit: SCOZA needs scozatable=<exported-table-path>\n";
            return 2;
        }
        try {
            auto sc = std::make_unique<cdft::ScozaBulkModel>(kv.at("scozatable"), rho_b);
            if (sc->is_fmsa() != (mount == "scozafmsa")) {
                std::cerr << "slit: the SCOZA table's leg does not match model=" << mount << "\n";
                return 2;
            }
            sc->validate_fluid(sigma, eps, getd(kv, "tstar", 2.5));
            std::printf("slit: mounted %s from %s\n", sc->leg_name(), kv.at("scozatable").c_str());
            model = std::move(sc);
        } catch (const std::exception& e) {
            std::cerr << "slit: " << e.what() << '\n';
            return 2;
        }
#else
        std::cerr << "slit: this build has no SCOZA_model adapter\n";
        return 2;
#endif
    } else if (mount == "lj") {
        model = std::make_unique<cdft::LjOutMsaTail>(sigma, eps, rho_b, split);
    } else if (mount == "oz") {
#ifdef CDFT_HAVE_OZ
        // The OZ system is the same Yukawa tail `slit` gives every model, cut
        // at the same r_cut -- so a comparison against model=lj differs by the
        // CLOSURE and by nothing else.
        ozs::OzSystem sys;
        sys.n_species = static_cast<int>(sigma.size());
        sys.sigma = sigma;
        sys.rho = rho_b;
        const std::vector<double> eps_c = eps;
        const std::vector<double> sig_c = sigma;
        sys.beta_u = [eps_c, sig_c](int i, int j, double r) {
            const double e = std::sqrt(eps_c[static_cast<std::size_t>(i)]
                                     * eps_c[static_cast<std::size_t>(j)]);
            const double s = 0.5 * (sig_c[static_cast<std::size_t>(i)]
                                  + sig_c[static_cast<std::size_t>(j)]);
            return -e * std::exp(-1.8 * (r - s) / s) * s / r;
        };
        // The pair tail from table files, so that a closure can be run on the
        // Hamiltonian a simulation truth used, and not only on this Yukawa.
        if (has_key(kv, "ozu")) {
            if (!has_key(kv, "ozubeta")) {
                std::cerr << "slit: ozu= needs ozubeta=: the table holds energies and does not know "
                             "the temperature they are to be read at.\n";
                return 2;
            }
            const double ub = getd(kv, "ozubeta", 0.0);
            std::vector<std::string> files;
            {
                std::stringstream ss(kv.at("ozu"));
                std::string one;
                while (std::getline(ss, one, ',')) files.push_back(one);
            }
            const int nsp = static_cast<int>(sigma.size());
            if (static_cast<int>(files.size()) != nsp * (nsp + 1) / 2) {
                std::cerr << "slit: ozu= needs one table per pair, " << nsp * (nsp + 1) / 2 << " for "
                          << nsp << " species, got " << files.size() << ".\n";
                return 2;
            }
            std::vector<std::shared_ptr<const PairTable>> tables;
            try {
                for (const auto& f : files) tables.push_back(std::make_shared<const PairTable>(f));
            } catch (const std::exception& e) {
                std::cerr << e.what() << "\n";
                return 2;
            }
            sys.beta_u = [tables, nsp, ub](int i, int j, double r) {
                const int a = std::min(i, j), b = std::max(i, j);
                return ub * (*tables[static_cast<std::size_t>(a * nsp - a * (a - 1) / 2 + b - a)])(r);
            };
            std::printf("slit: OZ pair tail from %d table(s), beta = %.10g, first cut r = %.6f (%s)\n",
                        static_cast<int>(files.size()), ub, tables[0]->cut(), kv.at("ozu").c_str());
        }
        // ── the HNCB bridge's hard-sphere reference ──────────────────────
        //
        // The SAME hard-sphere functional the rest of the run declares.  Taking
        // a different one is the mixed-reference problem already recorded for
        // this adapter, one step further in; measured, the choice is worth 0.4%
        // on c(r) and 2.2% on chat(0).
        //
        // Injected, not reached for: `ozs::OzSolver` takes a beta_u callback
        // and knows nothing of a functional.  The first version of this built a
        // whole FMSA_YK_dp just to call its get_HS_FMT -- which meant choosing
        // eps, z, K, T* and a diameter rule as ballast, and tied the closure to
        // an OPTIONAL library so it meant different things in two builds.  The
        // formula now lives in `hs_fmt`, below everything, and this is one call.
        if (spec.oz_closure_index() == 3) {
            // The flavour, NOT an hs_dcf override: an override can only capture
            // one density, and it held rho_b at every ladder node, so dcf=2 built
            // each node's bridge from the bulk's c_HS.  The solver's own default
            // reads hsfmt::dcf at the density being solved.
            sys.hs_flavour = flavour;
            std::printf("slit: HNCB bridge reference = FMT (%s), the same hard "
                        "spheres the functional declares\n", cdft::name(flavour));
        }
        ozs::OzOptions oo;
        oo.n_r = static_cast<int>(getd(kv, "ozgrid", 1024));
        oo.r_max = getd(kv, "ozbox", 16.0);
        oo.mixing = getd(kv, "ozmix", 0.6);
        oo.max_iterations = static_cast<int>(getd(kv, "ozmaxit", 40000));
        if (has_key(kv, "ozmethod")) {
            const std::string m = kv.at("ozmethod");
            if (m == "newton") oo.method = ozs::OzMethod::kNewtonKrylov;
            else if (m != "picard") {
                std::cerr << "slit: ozmethod takes picard or newton, not '" << m << "'\n";
                return 1;
            }
        }
        const int ci = spec.oz_closure_index();
        const ozs::Closure cl = ci == 0 ? ozs::Closure::kPY
                               : ci == 2 ? ozs::Closure::kMSA
                               : ci == 3 ? ozs::Closure::kHNCB
                                         : ozs::Closure::kHNC;
        auto oz = std::make_unique<cdft::OzBulkModel>(sys, cl, 1.0, oo);
        const ozs::OzResult ozr = oz->solve_bulk();
        std::printf("slit: OZ %s (%s) -- %d iterations, residual %.2e, min g %+.2e%s\n",
                    ozs::name(cl), ozs::name(oo.method), ozr.iterations, ozr.residual, ozr.min_g,
                    ozr.rejected.empty() ? "" : ("  " + ozr.rejected).c_str());
        if (!ozr.converged || !ozr.rejected.empty()) {
            // The failure the whole readiness channel exists for, surfaced at
            // the top rather than buried: a kernel from a solve that did not
            // land is a functional that converges on the wrong fluid.
            std::cerr << "slit: the OZ bulk solve did not produce a usable "
                         "kernel. Refusing rather than mounting it.\n";
            return 1;
        }
        for (int i = 0; i < static_cast<int>(sigma.size()); ++i)
            for (int j = i; j < static_cast<int>(sigma.size()); ++j)
                std::printf("slit: OZ kernel integral [%d%d] = %.10g\n", i, j, oz->rda_kernel_integral(i, j));
        model = std::move(oz);
#else
        std::cerr << "slit: this build has no OZ solver (it needs FFTW).\n";
        return 2;
#endif
    } else if (mount == "msaexact") {
#ifdef CDFT_HAVE_MSA_EXACT
        // The SAME tail the `oz` mount builds, so bulk=3 and bulk=2 closure=2
        // are the analytic and the numerical answer to one identical problem --
        // the reference pair README section 2.4 promises.  Anything else here
        // would make the two differ by the potential as well as the method, and
        // then neither can check the other.
        //
        // The rate 1.8/sigma_ij is PAIR-DEPENDENT while Blum & Hoye's solution
        // wants one z shared by every pair.  Both are satisfied at once by
        // carrying one tail PER PAIR, each with a K matrix supported on that
        // pair alone: the sum over tails then reproduces the potential exactly
        // rather than fitting it.
        const auto tail = cdft::msa_pair_yukawa(sigma, eps);
        auto me = std::make_unique<cdft::MsaExactBulkModel>(
            sigma, rho_b, tail.rates, tail.strengths, 1.0);
        // `tableclamp=0`: the pre-2026-09-30 table (not-a-knot on the rho_i = 0 faces,
        // beta mu_ex not vanishing at rho -> 0), only to reproduce an archived number.
        // The same key serves model=fmsa below; mof spells it --msa-clamp here.
        if (!spec.table.msa.face_clamp) {
            me->set_face_clamp(false);
            std::printf("  msa table: faces NOT clamped (pre-2026-09-30 table; beta mu_ex does "
                        "not vanish at rho -> 0)\n");
        }
        // How a table node inside the model's own two-phase gap is filled.
        // Default none: the table refuses, which is what it has always done and
        // what keeps a run from quietly depending on a construction.  The two
        // bridges are meant to be run BOTH ways and the spread reported as the
        // uncertainty -- nothing inside a gap can be checked against a truth.
        {
            // The kernel bridge's alpha inside the transition band, for the
            // error bar: run -0.2 / 0 / +0.2 and report the spread in Gamma.
            me->set_gap_alpha_shift(getd(kv, "gapalpha", 0.0));
            const std::string gb = get(kv, "gapbridge", "none");
            using GB = cdft::MsaExactBulkModel::GapBridge;
            if      (gb == "none")      me->set_gap_bridge(GB::kNone);
            else if (gb == "linear")    me->set_gap_bridge(GB::kLinear);
            else if (gb == "cubic")     me->set_gap_bridge(GB::kCubic);
            else if (gb == "quintic")   me->set_gap_bridge(GB::kQuintic);

#ifdef CDFT_HAVE_FMSA
            else if (gb == "shapequintic") me->set_gap_bridge(GB::kShapeQuintic);
            else if (gb == "shapedelta")   me->set_gap_bridge(GB::kShapeDelta);
#endif
            else {
                std::cerr << "slit: gapbridge must be none, linear, cubic, "
                             "quintic, shapedelta or shapequintic "
                             "(got \"" << gb << "\").\n";
                return 2;
            }
        }
#ifdef CDFT_HAVE_FMSA
        // The reference form is installed WHENEVER this build has FMSA, not
        // only when a shape bridge was asked for.
        //
        // For an MSA-closure model the reference is not something that might be
        // missing: FMSA is the same theory linearised in the coupling, it is
        // analytic, and it is constructible from the very parameters this model
        // was built with.  So the argument that made the zero-base form the
        // universal one -- "the reference may be unavailable" -- does not apply
        // here.  What remains conditional is the POTENTIAL: a tail with both
        // attractive and repulsive parts can make f_ref vanish at finite
        // density (SPINODAL.md 12.13), and the ratio guard falls back to the
        // zero-base quintic there.
        {
            const std::vector<double> sg_c = sigma, eps_c = eps;
            me->set_gap_shape([sg_c, eps_c, tail_inside, pure_2yk](const double* r)
                              -> std::optional<double> {
                double tot = 0.0;
                for (std::size_t i = 0; i < sg_c.size(); ++i) tot += r[i];
                if (!(tot > 0.0)) return 0.0;
                auto reference = cdft::msa_fmsa_reference(sg_c, eps_c, r, tail_inside,
                    pure_2yk ? cdft::TailCore::kPureYukawa : cdft::TailCore::kLjShell);
                const double v = reference->tail_free_energy_direct(r);
                return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
            });

            // ── and the KERNEL bridge's reference: the SAME FMSA ─────────
            //
            // Same object, same parameters, deliberately.  Until now the free
            // energy borrowed FMSA's shape across a gap while the kernel was a
            // plain chord -- so on one gap the two bridges gave OPPOSITE
            // answers about how much curvature is inside it (SPINODAL.md
            // A.5.1).  One reference for both removes that, and it is the same
            // reference the measurements were made against.
            me->set_gap_kernel_shape(
                [sg_c, eps_c, tail_inside, pure_2yk](int i, int j, double r,
                                                 const double* rr)
                -> std::optional<double> {
                    double tot = 0.0;
                    for (std::size_t q = 0; q < sg_c.size(); ++q) tot += rr[q];
                    if (!(tot > 0.0)) return std::nullopt;
                    auto reference = cdft::msa_fmsa_reference(sg_c, eps_c, rr, tail_inside,
                        pure_2yk ? cdft::TailCore::kPureYukawa : cdft::TailCore::kLjShell);
                    const double v = reference->rda_kernel_at(i, j, r, rr);
                    return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
                });
        }
#endif
        msa_exact = me.get();
        model = std::move(me);
#else
        std::cerr << "slit: this build has no exact-MSA adapter. Reconfigure "
                     "with\n  -DMSA_EXACT_DIR=<repo>/cpp/MSA_exact\n";
        return 2;
#endif
    } else if (mount == "fmsa") {
#ifdef CDFT_HAVE_FMSA
        double total = 0.0;
        for (double r : rho_b) total += r;
        Vector x(rho_b.size());
        for (std::size_t i = 0; i < rho_b.size(); ++i) x[i] = rho_b[i] / total;
        // The model is built on the SAME flavour the functional will use.  The
        // Functional constructor enforces this anyway; setting it here means
        // `fmt=` selects one consistent theory rather than being refused.
        FmtVersion version = FmtVersion::kWB2;
        if      (flavour == cdft::FmtFlavour::kWB1)       version = FmtVersion::kWB1;
        else if (flavour == cdft::FmtFlavour::kRosenfeld) version = FmtVersion::kRosenfeld;
        // The route is a property of a MICROSCOPIC equation of state, so it
        // rides the same spec that selected one.  Passing it here rather than
        // defaulting is the difference between `route=1` meaning something and
        // being read and dropped.
        Vector dfix;
        try { dfix = frozen_diameters(get(kv, "dfreeze", ""), sigma, eps, tstar); }
        catch (const std::exception& e) {
            std::cerr << "slit: " << e.what() << "\n"; return 2; }
        if (!onefluid_s.empty()) {
            // The equivalent pure fluid.  Built on the SAME FMSA object the default
            // mount takes, so the diameters and the potential cannot differ.
            using OneFluid = cdft::FmsaOneFluidBulkModel;
            try {
                model = std::make_unique<OneFluid>(
                    FMSA_YK_dp(sigma, Vector(eps.begin(), eps.end()), x, total, tstar,
                               2, Vector{}, Vector{}, InputType::kLJ, dfix, version, false),
                    tail_inside,
                    onefluid_s == "total" ? OneFluid::HardSpheres::kOneFluid
                                          : OneFluid::HardSpheres::kMixture);
            } catch (const std::exception& e) {
                // e.g. dfreeze: a pinned diameter has no value at the one-fluid temperature
                std::cerr << "slit: " << e.what() << "\n"; return 2;
            }
            auto* of = static_cast<OneFluid*>(model.get());
            if (pure_2yk) of->set_tail_core(cdft::TailCore::kPureYukawa);
            const OneFluid::OneFluid o = of->one_fluid(rho_b.data());
            std::printf("  one fluid %s: the pure FMSA fluid at (sigma_x, eps_x) supplies %s\n"
                        "            reservoir maps to sigma_x = %.6f, T*_x = %.6f, rho* = %.6e, "
                        "eta_x = %.6e\n"
                        "            table F(rho*, beta eps): rho* in [0, %.4f], beta eps in "
                        "[%.4f, %.4f]\n",
                        onefluid_s.c_str(),
                        onefluid_s == "total"
                            ? "the WHOLE excess free energy (hard spheres at d_x included)"
                            : "the TAIL only (hard spheres stay the mixture's)",
                        std::cbrt(o.sigma3), 1.0 / o.beta_eps, o.rho_star, o.eta,
                        of->table_rho_star_max(), of->table_beta_eps_lo(), of->table_beta_eps_hi());
        } else if (!fbump_tri.empty()) {
            const int nsp = static_cast<int>(rho_b.size());
            std::vector<double> C(nsp * nsp);
            for (int i = 0, k = 0; i < nsp; ++i)
                for (int j = i; j < nsp; ++j, ++k) C[i * nsp + j] = C[j * nsp + i] = fbump_tri[k];
            model = std::make_unique<cdft::FTailBump<cdft::FmsaBulkModel>>(
                fbump_ref, C,
                FMSA_YK_dp(sigma, Vector(eps.begin(), eps.end()), x, total, tstar,
                           2, Vector{}, Vector{}, InputType::kLJ, dfix, version, false),
                tail_inside,
                spec.compressibility_route() ? cdft::TailRoute::kCompressibility
                                             : cdft::TailRoute::kEnergy);
            std::printf("  fbump: tail free energy + 1/2 n (rho - ref)^T C (rho - ref), "
                        "a research knob (adapters/f_tail_bump.hpp)\n         C upper triangle =");
            for (double c : fbump_tri) std::printf(" %.10g", c);
            std::printf(";  ref =");
            for (double r : fbump_ref) std::printf(" %.10g", r);
            std::printf("\n");
        } else {
        model = std::make_unique<cdft::FmsaBulkModel>(
            FMSA_YK_dp(sigma, Vector(eps.begin(), eps.end()), x, total, tstar,
                       2, Vector{}, Vector{}, InputType::kLJ, dfix, version, false),
            tail_inside,
            spec.compressibility_route() ? cdft::TailRoute::kCompressibility
                                         : cdft::TailRoute::kEnergy);
        }
        if (onefluid_s.empty()) {   // an FmsaBulkModel (default or fbump): its table controls
        // ⚠ The tail table's box is sized by its corner packing fraction since
        // 2026-09-15; `boxlegacy=1` puts it back on the historical [1.5, 6] x
        // rho_b clamps so an ARCHIVED slit run reproduces its archived number.
        // It is the same switch as mof's --fmsa-box-legacy.
        if (spec.table.fmsa.legacy_box)
            static_cast<cdft::FmsaBulkModel*>(model.get())->set_legacy_rho_b_box(true);

        // ⚠ The tail free energy is a CUBIC SPLINE with 17 nodes per species over eta in [0, 0.5],
        // so beta mu is the DERIVATIVE of an interpolant: the header's accuracy table (4.8e-06
        // relative, m = 17) is for f, and the node spacing 1/32 in eta puts a sawtooth of that
        // period on mu about 2 pi / h times larger -- measured 2e-04 kT at T* = 1.5, rho ~ 0.5-0.6
        // against an independent evaluation (research/cDFT_WDA_weight, table_derivative_error.txt).
        // `tablenodes=<n>` raises the resolution; it is the same switch as mof's --fmsa-nodes.
        // The default stays 17 so that no archived number moves.
        const int table_nodes = spec.table.fmsa.nodes;
        if (table_nodes > 0) {
            static_cast<cdft::FmsaBulkModel*>(model.get())->set_table_nodes(table_nodes);
            std::printf("  fmsa tail table: %d nodes per species (default 17)\n", table_nodes);
        }
        // ⚠ `tableclamp=0` is the pre-2026-09-30 table: not-a-knot on the rho_i = 0
        // faces, which leaves beta mu_ex(rho -> 0) at a T-dependent constant (-8.3e-3
        // at T* = 0.9, 17 nodes).  Only for reproducing an archived number; the same
        // switch as mof's --fmsa-clamp.  See FmsaBulkModel::set_face_clamp.
        if (!spec.table.fmsa.face_clamp) {
            static_cast<cdft::FmsaBulkModel*>(model.get())->set_face_clamp(false);
            std::printf("  fmsa tail table: faces NOT clamped (pre-2026-09-30 table; "
                        "beta mu_ex does not vanish at rho -> 0)\n");
        }
        // `tailhermite=1`: the C^3 Hermite tail table (FmsaBulkModel::set_tail_hermite) -- degree 7 per axis, its
        // node data the exact derivatives of FMSA's energy route by automatic differentiation.  refree=1 (kWDAfe)
        // IMPLIES it: its route channel reads the table's third partials, which jump at every knot of the cubic
        // spline (a kink, and a Newton floor); `tailhermite=0` with refree=1 is refused.  Default off otherwise.
        {
            const bool want_refree = getd(kv, "refree", 0.0) != 0.0;
            if (want_refree && has_key(kv, "tailhermite") && getd(kv, "tailhermite", 1.0) == 0.0)
                throw std::runtime_error("slit: refree=1 (kWDAfe) needs the C^3 Hermite tail table; tailhermite=0 is "
                                         "refused (the cubic spline's third partials jump at every knot)");
            if (want_refree || getd(kv, "tailhermite", 0.0) != 0.0) {
                static_cast<cdft::FmsaBulkModel*>(model.get())->set_tail_hermite(true);
                std::printf("  fmsa tail table: C^3 HERMITE (degree 7 per axis, exact node derivatives by automatic "
                            "differentiation)%s\n", want_refree ? " -- implied by refree=1" : "");
            }
            if (tail_direct) {
                static_cast<cdft::FmsaBulkModel*>(model.get())->set_tail_direct(true);
                std::printf("  fmsa f_tail: the CLOSED FORM at every evaluation (automatic differentiation of the "
                            "energy route); the tail table is built for box queries only and is not read\n");
            }
        }

        // ⚠ The ENERGY route's free energy carries an LJ-SHELL PATCH on R < r < sigma by
        // default (fmsa_bulk_model.hpp:126).  â  That header calls the 2YK mapping "undefined"
        // on the shell, but betaf1_outer integrates from the HARD CORE outward
        // (G0red_laplace_ij = g0L * exp(s * radii), FMSA_YK_dp.cpp:976), so the tail already
        // covers it -- the emitted pair potential is repulsive all the way out to sigma.
        // betaf1_inner/betaf2_lj therefore ADD a first-order LJ term, weighted by g at
        // CONTACT, rather than filling a gap.  That makes
        // the free energy a HYBRID, and three things here are pure 2YK yet are compared
        // against it as though they matched -- the mean-field channel, the compressibility
        // route, and MsaExactBulkModel.  The gate that certifies "same potential" compares
        // beta_u_tail_integral, which the patch does NOT enter, so it passes at 1.8e-16 while
        // the free energies still differ by the shell.  `incore=2yk` drops the patch; it is
        // the same switch as mof's --incore, spelled the same way on purpose.  The default
        // stays lj so that no archived number moves.
        if (pure_2yk)
            static_cast<cdft::FmsaBulkModel*>(model.get())->set_tail_core(cdft::TailCore::kPureYukawa);
        }   // the FmsaBulkModel mount (default or fbump); not re-indented, as above
        std::printf("  incore: the energy route's free energy %s the LJ shell patch on "
                    "R < r < sigma\n", pure_2yk ? "DROPS" : "keeps");
#else
        std::cerr << "slit: this build has no FMSA adapter. Reconfigure with\n"
                     "  -DFMSA_MODEL_DIR=<repo>/cpp/FMSA_model\n";
        return 2;
#endif
    }
    // Exhaustive over bulk_kind() -- and now CHECKED to be, because it was not:
    // kMsaExact was added to the enum and to the config validator without a
    // branch here, and the ternary above quietly resolved it to "lj".  A run
    // asking for Bulk_model = 3 then reported "Bulk_model 3" in its selector
    // line and solved the LJ fluid.  A silent wrong mount is the worst failure
    // this app can have, so the fall-through is now a refusal.
    if (!model) {
        std::cerr << "slit: no mount for Bulk_model = " << spec.bulk_model
                  << " (resolved to \"" << mount << "\"). This is a gap in the "
                     "mount chain, not a bad input.\n";
        return 2;
    }

#ifdef CDFT_HAVE_FMSA
    if (mount == "fmsa") {
        const std::string how = get(kv, "dfreeze", "");
        // Naming the freezing temperature rather than saying "another T":
        // dfreeze at the run's OWN tstar reproduces the default to the last
        // digit, and a message that cannot say so hides the check.
        // ⚠ THE BANNER USED TO PRINT `tstar` HERE AND THAT WAS A LIE.  For
        // model=fmsa BOTH `eps` and `tstar` reach FMSA_YK_dp, so the reduced
        // temperature the diameter is actually built at is T*_eff = tstar/eps,
        // per species.  `eps=0.40` with the default tstar=2.5 is a T* = 6.25
        // fluid: d = 0.91874769, which is Cotterman's value at 6.25, while the
        // banner announced 2.5 (where it would be 0.95022228).  Reported by
        // RDA_ref_select_problem 2026-09-21 with three independent witnesses
        // (the diameter, the tail moment, and p5's own MD pressures); verified
        // here before changing anything.  `eps` IS beta*eps for model=lj, where
        // tstar is not read at all -- that is the case OPTIONS.md described.
        if (how.empty() || how == "0" || how == "off")
            std::printf("slit: hard-sphere diameter Barker-Henderson (MOVES with T);");
        else if (how == "sigma")
            std::printf("slit: hard-sphere diameter pinned at sigma_LJ;");
        else
            std::printf("slit: hard-sphere diameter FROZEN at the BH value for "
                        "T* = %s;", how.c_str());
        for (int i = 0; i < model->n_species(); ++i) {
            const std::size_t ei = static_cast<std::size_t>(i);
            const double te = (ei < eps.size() && eps[ei] > 0.0)
                            ? tstar / eps[ei] : 0.0;
            std::printf(" d[%d] = %.8f", i, model->hs_diameter(i));
            if (te > 0.0) std::printf(" (T*_eff = tstar/eps = %.4g)", te);
        }
        std::printf("\n");
    }
#endif

    const int ns = model->n_species();

    // ── geometry: wall slab thicker than r_cut severs the periodic wrap ──
    //
    // ⚠ "thicker than r_cut" severs it for the PAIR POTENTIAL.  A density-dependent WEIGHT has its own
    // range, and the exported mixture matrix weight reaches far past it (its slowest exponential tail decays
    // at Re zeta ~ 0.63, i.e. e^-2.5 = 0.08 still left at 4 sigma), so with the default slab the fluid on one
    // side of the wall is weighted together with the fluid on the other.  `wallslab=` is how that is made
    // thick enough to test -- or to trust a wall number taken with such a weight.
    // Read here rather than at the wall's own block below: `wall=none` is a free
    // INTERFACE, which has no excluded slab, so the box size depends on it.
    const std::string wall_kind = has_key(kv, "wall") ? kv.at("wall") : "hard";
    // Both are PERIODIC geometries with no excluded slab: `none` is the free
    // interface, `sites` a periodic lattice of attractive wells -- the 1D
    // stand-in for a MOF cell, which is the geometry the cell rungs were built
    // for and the one an "applies everywhere" claim has to survive.
    const bool free_interface = (wall_kind == "none" || wall_kind == "sites");
    const double wall_th = free_interface ? 0.0 : getd(kv, "wallslab", r_cut + 1.0);
    if (!free_interface && wall_th < r_cut) {
        std::cerr << "slit: wallslab=" << wall_th << " is thinner than rcut=" << r_cut
                  << ", which leaves the pair potential wrapping around the box\n";
        return 2;
    }
    const int n = static_cast<int>(std::llround((H + wall_th) / dz));
    const cdft::Grid1DPlanar grid(n, dz);
    // cellregion=W|acc|<zlo>,<zhi>: the region the cell rungs (dcf=3 scRDA, dcf=4 cRDA) average over.  Without it
    // they average over the BOX, wall slab included, and move with wallslab= (research/open_region_rda, gate G1).
    std::string cell_region_kind = kv.count("cellregion") ? kv.at("cellregion") : "";
    if (!cell_region_kind.empty() && cell_region_kind != "W" && cell_region_kind != "acc") cell_region_kind = "explicit";
    if (!cell_region_kind.empty() && free_interface)
        throw std::invalid_argument("slit: cellregion= with wall=none|sites -- a periodic box IS its own region, and a free "
                                    "interface has no region at all (its N/V is the lever rule's, set by the box)");

    std::vector<double> d(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) d[static_cast<std::size_t>(i)] = model->hs_diameter(i);
    // ── the wall: hard by default, LJ-93 when asked ──────────────────────
    //
    // Added 2026-09-14 as a CONTROL for the 170 K IRMOF-1 result, where the
    // fixed-N sweep found mu(N) breaking into three disconnected segments --
    // the signature of STAGED filling, with density redistributing between site
    // populations rather than thinning uniformly (measured: within a segment the
    // retention ratio is 0.99 with spread 0.2; across a break, cells lose 83 %
    // while others GAIN 63 %).
    //
    // A MOF has two cage types and a slit has none, so the slit separates two
    // explanations that IRMOF-1 confounds: if mu(N) breaks up HERE too, staging
    // is LAYERING and generic; if it stays single-valued, the breaks come from
    // the framework's alternating cages. One axis changed.
    //
    // ⚠ A HARD wall may not stage at all -- layering needs attraction to bind a
    // first layer. That is why the attractive wall is the more informative half
    // of this control, not an afterthought: `wall=lj93 walldepth=<beta*eps>`.
    std::unique_ptr<cdft::ExternalPotential> wall_p;
    if (wall_kind == "sites") {
        // beta v(z) = -depth * exp(-(dist to nearest site)^2 / (2 width^2)), sites
        // spaced `lattice` apart.  Smooth and periodic, so the box IS the physical
        // cell and N/V has a meaning -- which is exactly the condition under which
        // cRDA and scRDA are well posed.  A MOF cavity is not a Gaussian, but what
        // is under test is the GEOMETRY (a periodic cell enriched far above the
        // reservoir), not the framework's chemistry.
        const double dep = getd(kv, "sitedepth", 4.0);
        const double lat = getd(kv, "lattice", H);
        const double wid = getd(kv, "sitewidth", 0.5);
        wall_p = std::make_unique<SiteLattice>(dep, lat, wid);
        std::printf("  wall      site lattice: %.2f kT wells, spacing %.3f, width %.3f, "
                    "periodic box %.3f\n", dep, lat, wid, H);
    } else if (wall_kind == "none") {
        // No external field at all: a periodic box holding a liquid slab and its
        // vapour, i.e. two free interfaces.  The wall gates below do not apply and
        // are replaced by the plateau/tension report -- see the end of main().
        wall_p = std::make_unique<cdft::NoExternal>();
        std::printf("  wall      none -- free interface in a periodic box of %.3f\n", H);
    } else if (wall_kind == "hard") {
        wall_p = std::make_unique<cdft::HardWall>(d, 0.0, H);
    } else if (wall_kind == "grav") {
        // grav=<g> is beta * (the potential's slope) for species 0, in 1/sigma; the others scale by
        // gravmass=<m1/m0,...> (default: all equal, i.e. every species feels the same slope).
        const double g0 = getd(kv, "grav", 0.0);
        const std::vector<double> mw = getv(kv, "gravmass", {});
        if (!(g0 > 0.0)) {
            std::cerr << "slit: wall=grav needs grav=<slope> > 0 (beta dv/dz, in 1/sigma)\n";
            return 2;
        }
        if (!mw.empty() && static_cast<int>(mw.size()) != ns) {
            std::cerr << "slit: gravmass= needs one weight per species\n";
            return 2;
        }
        std::vector<double> gv(static_cast<std::size_t>(ns), g0);
        for (std::size_t i = 0; i < mw.size(); ++i) gv[i] = g0 * mw[i];
        // WHERE the field's zero sits matters only at fixed mu, and then it matters a lot.  At fixed N a
        // constant added to beta v is absorbed by the multiplier, so z0 is irrelevant there.  At fixed mu it
        // is not: with z0 = H/2 (the default, which makes rho= the MIDPLANE density) raising H shifts beta v
        // at the bottom by g dH/2, so a box-height test would change the field AND the box together.
        // `gravz0=` pins it instead -- gravz0=0 puts the zero at the bottom wall, so a taller box adds space
        // at the TOP and changes nothing below, which is what a well-posedness test needs.
        const double z0 = kv.count("gravz0") ? getd(kv, "gravz0", 0.0) : 0.5 * H;
        wall_p = std::make_unique<LinearField>(d, 0.0, H, gv, z0);
        std::printf("  wall      hard at 0 and %.3f, PLUS a linear field beta v = g (z - %.3f)%s, g =",
                    H, z0, kv.count("gravz0") ? " [gravz0 pinned]" : " [midplane]");
        for (double v : gv) std::printf(" %.5f", v);
        std::printf("   (rho= is the density at the midplane)\n");
    } else if (wall_kind == "lj93") {
        // Depth in beta*eps, per species; one value applies to all.
        const double dep = getd(kv, "walldepth", 2.0);
        std::vector<double> sw(static_cast<std::size_t>(ns)),
                            bd(static_cast<std::size_t>(ns), dep);
        for (int i = 0; i < ns; ++i) sw[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i)];
        wall_p = std::make_unique<cdft::Lj93Wall>(
            cdft::Lj93Wall::from_well_depth(sw, bd, 0.0, H));
        std::printf("  wall      LJ-93, well depth beta*eps = %.3f on both walls\n", dep);
    } else if (wall_kind == "attr") {
        // A hard wall plus a PURELY attractive tail, no soft repulsive hump (cDFT_RDA_research's
        // spec, 2026-10-07).  attrdepth = beta|v| AT CONTACT (not at a minimum: there is none), one
        // value for all species or one per species; attrform=exp (the default: range attrrange x d_i,
        // independent of the depth) or pow3 (the 9-3 wall's -z^-3 tail anchored at contact, range
        // tied to d, takes no attrrange); attrcut = truncation distance from contact in units of d_i,
        // no shift (LAMMPS fix wall/table's convention), 0 = none.  attrdepth=0 is wall=hard bit for bit.
        const std::vector<double> dv = getv(kv, "attrdepth", {1.0});
        if (dv.size() != 1 && static_cast<int>(dv.size()) != ns) {
            std::cerr << "slit: attrdepth= takes one value or one per species\n";
            return 2;
        }
        std::vector<double> dep(static_cast<std::size_t>(ns), dv[0]);
        if (dv.size() > 1) dep = dv;
        const std::string form_s = get(kv, "attrform", "exp");
        if (form_s != "pow3" && form_s != "exp") {
            std::cerr << "slit: attrform= is pow3 or exp\n";
            return 2;
        }
        const bool is_exp = form_s == "exp";
        if (!is_exp && has_key(kv, "attrrange")) {
            std::cerr << "slit: attrrange= is the exponential form's range; pow3's range is set by d and takes none\n";
            return 2;
        }
        const double lam = is_exp ? getd(kv, "attrrange", 1.0) : 0.0;
        // Default 15: the GCMC truth builds this wall from a plane of frozen atoms with an inverted pair table
        // (cDFT_data_gen, 2026-10-07), which reproduces the target exactly only once the cut is far enough out:
        // at 5 lambda the plane wall is uniformly shallower by A e^-5 (0.67 %) with 1.8e-4 lateral corrugation;
        // at 15 lambda both are below 1e-6.  So the default puts the cut where the truth can match it.
        const double cut = getd(kv, "attrcut", 15.0);
        if (cut < 0.0 || (is_exp && !(lam > 0.0))) {
            std::cerr << "slit: attrcut= must be >= 0 and attrrange= > 0\n";
            return 2;
        }
        // attrshift=1: the tail minus its value at the cut, continuous there (2026-10-15).  That is what
        // the GCMC truth's frozen-atom plane sums to at ANY cut, so with it a short cut needs no far-out
        // default to match.  Off by default: every existing run is the unshifted wall, bit for bit.
        const int shift_i = geti(kv, "attrshift", 0);
        if (shift_i != 0 && shift_i != 1) {
            std::cerr << "slit: attrshift= is 0 or 1\n";
            return 2;
        }
        const bool shift = shift_i == 1;
        if (shift && !(cut > 0.0)) {
            std::cerr << "slit: attrshift=1 needs attrcut= > 0 (there is nothing to shift to)\n";
            return 2;
        }
        wall_p = std::make_unique<cdft::AttractiveHardWall>(
            d, dep, is_exp ? cdft::AttractiveHardWall::Form::kExp : cdft::AttractiveHardWall::Form::kPow3,
            lam, cut, 0.0, H, shift);
        std::printf("  wall      hard at 0 and %.3f PLUS a purely attractive tail beta v = -A g(s), "
                    "s = distance from contact: g = %s%s; A =", H,
                    is_exp ? "exp(-s/lambda_i)" : "(d_i/2 / (s + d_i/2))^3", "");
        for (double a : dep) std::printf(" %.6f", a);
        if (is_exp) std::printf(", lambda_i = %.4f x d_i =", lam);
        if (is_exp) for (double di : d) std::printf(" %.6f", lam * di);
        if (cut > 0.0) { std::printf(", truncated (%s) at s = %.4f x d_i =", shift ? "SHIFTED to 0 there" : "no shift", cut); for (double di : d) std::printf(" %.6f", cut * di); }
        else std::printf(", not truncated");
        std::printf("; exclusion plane d_i/2 ="); for (double di : d) std::printf(" %.6f", 0.5 * di);
        std::printf("\n");
    } else if (wall_kind == "wca93") {
        // The LJ-93 wall truncated at its own minimum and lifted to zero there:
        // a SOFT REPULSIVE CORE and no attraction at all.  Same `walldepth=`
        // as lj93, and deliberately so -- at equal depth the two share their
        // repulsive branch bit for bit, so wca93 vs lj93 isolates the WALL'S
        // ATTRACTION and hard vs wca93 isolates the WALL'S SHARPNESS.  Without
        // this cell the two are confounded: `hard` is sharp AND unattractive
        // while `lj93` is soft AND attractive, so no pair of them separates.
        const double dep = getd(kv, "walldepth", 2.0);
        std::vector<double> sw(static_cast<std::size_t>(ns)),
                            bd(static_cast<std::size_t>(ns), dep);
        for (int i = 0; i < ns; ++i) sw[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i)];
        auto w = cdft::Lj93Wall::purely_repulsive(sw, bd, 0.0, H);
        std::printf("  wall      LJ-93 PURELY REPULSIVE (WCA): cut at each species' own "
                    "z_min and lifted by its own depth %.3f kT;\n"
                    "            cut =", dep);
        for (int i = 0; i < ns; ++i) std::printf(" %.6f", w.cut(i));
        std::printf(" (per species: z_min = (2/5)^(1/6) d_i)\n");
        wall_p = std::make_unique<cdft::Lj93Wall>(std::move(w));
    } else if (wall_kind == "hard93") {
        // HARD CORE + PURE ATTRACTION.  Infinite step at each species' own
        // z_min, full 9-3 beyond it -- monotone attractive there.  ⭐ Sweeping
        // `walldepth` moves the attraction WITHOUT MOVING THE WALL (z_min is
        // amplitude-free), so walldepth=0 is the MATCHED no-attraction control
        // at identical accessible width.  That is the pair `hard` vs `wca93`
        // cannot give: the soft core excludes far more than the hard plane.
        const double dep = getd(kv, "walldepth", 2.0);
        std::vector<double> sw(static_cast<std::size_t>(ns)),
                            bd(static_cast<std::size_t>(ns), dep);
        for (int i = 0; i < ns; ++i) sw[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i)];
        auto w = cdft::Hard93Wall::from_well_depth(sw, bd, 0.0, H);
        std::printf("  wall      HARD CORE + PURE 9-3 ATTRACTION, well depth beta*eps = %.3f;\n"
                    "            core plane (= z_min, depth-INDEPENDENT) =", dep);
        for (int i = 0; i < ns; ++i) std::printf(" %.6f", w.contact(i));
        std::printf("   [walldepth=0 is the matched no-attraction control]\n");
        wall_p = std::make_unique<cdft::Hard93Wall>(std::move(w));
    } else if (wall_kind == "steele") {
        // Steele 10-4-3, the literature standard for a layered solid. Chosen as
        // the PRIMARY attractive wall for the staged-filling question because
        // the discrete surface-layer terms bind a sharper first layer than the
        // 9-3 continuum does, and layering is the phenomenon under test.
        //
        // ⭐ Running BOTH is worth more than choosing: as z -> inf the two reduce
        // to the SAME continuum tail, -(2 pi/3) rho_w beta_eps s^6 / z^3, with no
        // fitted constant. Two independently written potentials agreeing there is
        // a correctness gate neither provides alone.
        const double rw  = getd(kv, "rhowall", 0.114);   // graphite, 1/A^3
        const double del = getd(kv, "delta",   3.35);    // graphite interlayer
        const double ew  = getd(kv, "epswf",   1.0);     // beta*eps_wf
        std::vector<double> sw(static_cast<std::size_t>(ns)),
                            be(static_cast<std::size_t>(ns), ew);
        for (int i = 0; i < ns; ++i) sw[static_cast<std::size_t>(i)] = d[static_cast<std::size_t>(i)];
        wall_p = std::make_unique<cdft::SteeleWall>(sw, be, rw, del, 0.0, H);
        std::printf("  wall      Steele 10-4-3, rho_w %.4f, Delta %.2f, "
                    "beta*eps_wf %.3f\n", rw, del, ew);
    } else {
        std::fprintf(stderr, "slit: wall= must be none, sites, hard, grav, attr, wca93, hard93, lj93 or steele "
                     "(got \"%s\")\n", wall_kind.c_str());
        std::exit(2);
    }
    const cdft::ExternalPotential& wall = *wall_p;
    // MEASURE the well rather than trusting the parameters that were meant to
    // set it.  Two of the three walls take their depth indirectly, and the
    // Steele defaults (rho_w 0.114, Delta 3.35) are graphite's values IN
    // ANGSTROM while this app runs reduced (sigma = 1) -- feeding them changes
    // the depth by 3.2x in silence.  Scanning the potential that was actually
    // built is the only statement of depth that cannot be wrong, and it is what
    // makes "matched depth" across walls a fact instead of an intention.
    for (int i = 0; i < ns; ++i) {
        double vmin = 0.0, zmin = -1.0;
        const double z0 = 0.5 * d[static_cast<std::size_t>(i)];
        for (int k = 0; k <= 20000; ++k) {
            const double z = z0 + (0.5 * H - z0) * k / 20000.0;
            const double v = wall.beta_v(i, cdft::Vec3{0.0, 0.0, z});
            if (std::isfinite(v) && v < vmin) { vmin = v; zmin = z; }
        }
        if (zmin >= 0.0)
            std::printf("      species %d: wall well beta*V = %.4f at z = %.4f\n",
                        i, vmin, zmin);
        else
            std::printf("      species %d: wall is purely repulsive\n", i);
    }
    // The kMfBulk_ModelWtd_dBulk reference ladder.  Exposed because the defaults are a
    // GUESS at where a one-phase reference stops existing -- 0.45 is near
    // hard-sphere freezing, but with attraction the binding limit is a spinodal
    // that moves with T, and nothing here knows where it is.  A run that wants
    // the old literal {0, 0.5, 1, 1.5, 2.5} asks for scale_max=2.5, wdanodes=2
    // wdaeta=1e9, which is how the change to this ladder was measured.
    // Every field TableSpec owns (wdaeta, wdanodes, wdalow, wdatensor, wdasmooth) was
    // parsed into spec.table above; the builder takes it from there.
    cdft::WdaLadderSpec lad = cdft::ladder_spec(spec.table.ladder);
    // `wdatop` is GONE (2026-09-01): scale_max is the scout's variable now.
    // Setting it by hand pins a multiple of rho_b, which is a different physical
    // ceiling at every state point -- see apps/mof.cpp for the case that made
    // this a rule rather than a preference.
    // Extra passes allowed for feeding the profile's own rhobar range back into
    // the ladder.  0 pins the ladder to the rho_b guess, which is how a run
    // reproduces the pre-backfill numbers.
    const int wda_passes = static_cast<int>(getd(kv, "wdapasses", 2));
    // Make the reference path follow the profile's own composition instead of
    // the reservoir ray.  DEFAULT OFF, and that is a measured verdict rather
    // than caution: at the shipped ladder the followed path improves the
    // hard-wall sum rule 5.6x, but REFINING the ladder reverses it --
    //
    //     (n_down,n_up)   straight      followed
    //        (8, 4)       -7.827e-05    -1.398e-05
    //       (16, 8)       -4.740e-05    -2.819e-04
    //       (48,32)       -6.893e-06    -4.614e-04
    //
    // -- the straight path drives the deviation to zero, the followed one
    // drives it away.  The apparent win was the ray error cancelling against
    // the node-resolution error.  Left in because running BOTH is what turns
    // the single-path approximation from a footnote into a number: the
    // converged gap, 1.66e-04 in betaOmega/A here, bounds how much the path
    // choice can be worth.  See README section 4.
    // Default ON since 2026-08-31.  Holding the table's path at the RESERVOIR's
    // composition is not a neutral default for a mixture: the species segregate
    // and the local composition leaves the path by construction.  See
    // WdaLadderSpec::ray_totals and apps/mof.cpp.
    const int wda_ray = spec.table.ladder.follow_path ? 1 : 0;   // slit wdaray, parsed into TableSpec
    // A cheap first pass to locate the rhobar range before paying for the real
    // ladder.  On by default: it is strictly cheaper whenever the ceiling
    // guess was wrong, and the range it measures is insensitive to the coarse
    // ladder measuring it (peak rhobar 0.3065 vs 0.3064).
    const int wda_scout = static_cast<int>(getd(kv, "wdascout", 1));
    // Doubling n_down until betaOmega/A stops moving by more than this.  Off by
    // default because it costs a build and a solve per doubling -- but it is
    // the only thing that makes n_down a CHECKED number rather than a chosen
    // one, and the value it prints is a bound on the ladder's own error.
    const double wda_conv = getd(kv, "wdaconv", 0.0);
    // A continuous radius for the tail weight, in units of d.  Negative = off,
    // which leaves `avg=` in sole charge; see the usage note above.
    // The spec is the authority now: the radius was parsed into it, and refused there if the
    // shape has none.  A negative value means "this shape has no radius", which is what the
    // Functional's setter already reads as "leave the fixed radii in charge".
    const double wda_radius = spec.weight.has_radius() ? spec.weight.sphere_radius_scale : -1.0;
    // ── the SINGLE-POINT rung's kernel (research/open_region_rda/SINGLE_POINT.md; any number of species) ──────────
    // Three independent choices.  Every one of them is REFUSED by a rung with no bulk kernel (dcf=1 has one): accepted
    // and ignored is the failure mode.  None moves the rung's mu or P (drho = 0 at the uniform state).
    //   SHAPE     rdaref=<x>          the kernel is read at x * rho_b, along the reservoir's composition
    //             rdarefvec=<a,b,..>  ... or at this density, per species
    //   TARGET    rdarule=E|half|span the k = 0 matrix the kernel is brought to (cdft/rda_amplitude.hpp):
    //                                   E     H_tail(rho_b), the Hessian of the model's tail free energy
    //                                   half  1/2 [K0 + H_tail(rho_b)]
    //                                   span  the mean Hessian over [rdaspanlo, rdaspanhi] (one density per species each);
    //                                         rdapore=<a,b,..> is the common case lo = the reservoir, hi = a,b,..
    //   FORM      rdaform=add|mul     add: C = K + beta u_tail (default, no pole);  mul: C = lambda K
    //   and for scans, on top of any rule:  rdascale=<lambda>, rdaadd=<beta>  (uniform over the pairs)
    cdft::RdaKernelSpec rda;
    {
        const double rda_ref = getd(kv, "rdaref", -1.0);
        const std::vector<double> refvec = getv(kv, "rdarefvec", {});
        if (rda_ref >= 0.0 && !refvec.empty())
            throw std::invalid_argument("slit: rdaref= and rdarefvec= both place the kernel's reference; give one");
        if (!refvec.empty() && static_cast<int>(refvec.size()) != ns)
            throw std::invalid_argument("slit: rdarefvec= takes one density per species");
        if (rda_ref >= 0.0) for (int i = 0; i < ns; ++i) rda.reference.push_back(rda_ref * rho_b[static_cast<std::size_t>(i)]);
        if (!refvec.empty()) rda.reference = refvec;

        std::string rule = get(kv, "rdarule", "");
        const int legacy = geti(kv, "rdasumrule", 0);       // the first spelling: 1 = E, 3 = half
        if (legacy != 0) {
            if (!rule.empty()) throw std::invalid_argument("slit: rdarule= and rdasumrule= are one choice; give one");
            if (legacy == 2) throw std::invalid_argument("slit: rdasumrule=2 (the pressure rule) was removed -- it was "
                "refuted against GCMC and is not defined for a mixture (SINGLE_POINT.md, \"removed\")");
            if (legacy != 1 && legacy != 3) throw std::invalid_argument("slit: rdasumrule= is 1 (E) or 3 (half)");
            rule = legacy == 1 ? "E" : "half";
        }
        const std::vector<double> pore = getv(kv, "rdapore", {});
        rda.span_lo = getv(kv, "rdaspanlo", {});
        rda.span_hi = getv(kv, "rdaspanhi", {});
        if (!pore.empty()) {
            if (!rda.span_lo.empty() || !rda.span_hi.empty() || (!rule.empty() && rule != "span"))
                throw std::invalid_argument("slit: rdapore= IS rdarule=span from the reservoir to it; do not give another");
            rule = "span"; rda.span_lo = rho_b; rda.span_hi = pore;
        }
        if (kv.count("rdasecant"))
            throw std::invalid_argument("slit: rdasecant=lo,hi was the single-species spelling and is gone; write "
                                        "rdarule=span rdaspanlo=<lo> rdaspanhi=<hi> (one density per species)");
        rda.rule = cdft::rda_target_from_string(rule);
        const std::string form = get(kv, "rdaform", "add");
        if (form != "add" && form != "mul") throw std::invalid_argument("slit: rdaform= is add or mul");
        rda.form = form == "add" ? cdft::RdaForm::kAdd : cdft::RdaForm::kMul;
        rda.scale = getd(kv, "rdascale", 1.0);
        rda.add = getd(kv, "rdaadd", 0.0);
        {   // rdaaddvec=b00,b01,b11 -- the additive coefficient PER PAIR, upper triangle row-major.
            const std::string v = get(kv, "rdaaddvec", "");
            if (!v.empty()) rda.add_pairs = cdft::rda_pair_upper(v, ns, "rdaaddvec");
        }
        if (!rda.is_default() && !cdft::uses_bulk_kernel(rung))
            throw std::invalid_argument(std::string("slit: the rda* options choose a BULK kernel, and ")
                                        + cdft::name(rung) + " has none (dcf=1 is the bulk-kernel selector)");
    }
    // Report the functional's OWN bulk limit and stop, without solving a profile.
    // Coexistence is a property of the rung's bulk free energy, and two rungs that
    // differ only in their route (kCompressSmth_ModelAllRho_dSmthSet is locked to the compressibility one)
    // have different domes -- so "is there an interface to compute at all" has to be
    // answerable without first computing one.
    const bool bulk_only = getd(kv, "bulkonly", 0.0) != 0.0;
    [[maybe_unused]] const double wda_finite_eps = spec.table.finite.eps;
    const int wda_exact_ray = static_cast<int>(getd(kv, "wdaexact_ray", 0.0));
    const int wda_exact_n0min = static_cast<int>(getd(kv, "wdaexact_n0min", 0.0));
    // wdaexact_ladder=1: hkWDA-N (with refree=1, hkWDAfe-N) -- the reservoir-free rung on the ladder's tables
    const int wda_exact_ladder = static_cast<int>(getd(kv, "wdaexact_ladder", 0.0));
    [[maybe_unused]] const double wda_n0min_eta = getd(kv, "wdaexact_n0min_eta", 0.6);
    [[maybe_unused]] const int wda_n0min_degree = static_cast<int>(getd(kv, "wdaexact_n0min_degree", 0.0));
    const int wda_exact_scc = static_cast<int>(getd(kv, "wdaexact_scc", 0.0));
    const int wda_exact_snn = static_cast<int>(getd(kv, "wdaexact_snn", 0.0));
    const int wda_exact_spin = static_cast<int>(getd(kv, "wdaexact_spinodal", 0.0));
    if (wda_exact_scc + wda_exact_snn + wda_exact_spin > 1)
        throw std::runtime_error("slit: wdaexact_scc, wdaexact_snn and wdaexact_spinodal are three different "
                                 "constraints; only one can be held (MIXTURE_WDA_VERSIONS.md §4.F, §4.I)");
    const int wda_exact_s0 = wda_exact_scc || wda_exact_snn || wda_exact_spin;
    [[maybe_unused]] const double wda_scc_weight = getd(kv, "wdaexact_scc_weight", 0.0);
    [[maybe_unused]] const int wda_exact_gauge = static_cast<int>(getd(kv, "wdaexact_gauge", 0.0));
    // refree=1: kModelSmth_ModelAllRho_dSmthSet, the completion with the MODEL's bulk (short name kWDAfe since
    // 2026-11-18, NAMING.md §10; ENGINE_REFREE_DESIGN.md).  The same tables as wdaexact plus the route add-on.
    const int refree = static_cast<int>(getd(kv, "refree", 0.0));
    // No default: kWDAfe_Smayer (mayer), kWDAfe_Smayer01 (mayer01) and kWDAfe_Sww (ww) are different functionals
    // (NAMING.md §10), and a default would let one name stand for two again.
    std::string refree_shape = get(kv, "refree_shape", "");
    // user 2026-11-29 (NAMING.md §10): `mayer` = the Mayer-family common projection (kWDAfe_*_Smayer); `sstar`, its
    // spelling before that date, stays an alias for archived command lines; internally it is "sstar"
    if (refree_shape == "mayer") refree_shape = "sstar";
    if (refree && refree_shape != "sstar" && refree_shape != "mayer01" && refree_shape != "ww")
        throw std::runtime_error("slit: refree=1 needs refree_shape=mayer|mayer01|ww (kWDAfe_Smayer / kWDAfe_Smayer01 / "
                                 "kWDAfe_Sww or, on a mixture, _Swwdiag; sstar = mayer, the archived spelling; NAMING.md §10); "
                                 "got '" + refree_shape + "'");
    const int refree_projection = static_cast<int>(getd(kv, "refree_projection", 0.0));
    if (refree_projection && !refree) throw std::runtime_error("slit: refree_projection=1 needs refree=1");
    const int wda_exact = static_cast<int>(getd(kv, "wdaexact", 0.0)) || wda_exact_ray || wda_exact_n0min
                       || wda_exact_s0 || refree || wda_exact_ladder;
    if (wda_exact_ladder && (wda_exact_ray || wda_exact_s0))
        throw std::runtime_error("slit: wdaexact_ladder=1 runs the ladder's own bulk (the ray integral for one species, "
                                 "the N0-min projection for a mixture); wdaexact_ray and the S(0) variants select others");
    if (wda_exact_ladder && refree_projection)
        throw std::runtime_error("slit: wdaexact_ladder=1 with refree=1 is hkWDAfe-N, kWDAfe on the ladder kWDA; "
                                 "refree_projection=1 is the archived compatible-projection construction");
    // fewda2=1: kModelWtd2_Pot_dRho_ResMf (feWDA2).  Validated against the fe-WDA rung it splits, then the rung and
    // the tail weight are replaced, so everything after this line sees the rung that is actually solved.
    // fewdaS=1: the S channel (feWDA_S; mof --fewda-S).  It implies fewda2=1; without fewda2_R/fewda2_b the kappa
    // channel takes R = d_i and b = 0, filled in where the diameters are known (feWDA_S = fe-WDA + E_S).
    const int fewda_S = static_cast<int>(getd(kv, "fewdaS", 0.0));
    const std::string fewda_S_kappaR_s = get(kv, "fewdaS_kappaR", "");
    const int fewda2 = static_cast<int>(getd(kv, "fewda2", 0.0)) || fewda_S;
    const bool fewda_S_default_R = fewda_S && get(kv, "fewda2_R", "").empty() && get(kv, "fewda2_b", "").empty();
    std::vector<double> fewda2_R, fewda2_b, fewda_S_kappaR;
    if (!fewda_S_kappaR_s.empty() && !fewda_S)
        throw std::runtime_error("slit: fewdaS_kappaR= needs fewdaS=1");
    if (fewda2) {
        // the keys are read at the call site with string literals, the only form tools/check_options recognises
        auto list = [&](const std::string& text, const char* key) {
            std::vector<double> v;
            std::stringstream ss(text);
            for (std::string item; std::getline(ss, item, ',');) v.push_back(std::stod(item));
            if (static_cast<int>(v.size()) != ns)
                throw std::runtime_error(std::string("slit: fewda2=1 needs ") + key + "= with one value per species ("
                                         + std::to_string(ns) + "); no default, each shape is a different functional");
            return v;
        };
        if (!fewda_S_default_R) {
            fewda2_R = list(get(kv, "fewda2_R", ""), "fewda2_R");
            fewda2_b = list(get(kv, "fewda2_b", ""), "fewda2_b");
        }
        if (!fewda_S_kappaR_s.empty()) {
            fewda_S_kappaR = list(fewda_S_kappaR_s, "fewdaS_kappaR");
            for (double r : fewda_S_kappaR)
                if (!(r > 0.0)) throw std::runtime_error("slit: fewdaS_kappaR radii must be positive");
        }
        const char* why = nullptr;
        if (rung != cdft::TailTreatment::kModelWtd_Pot_dRho_ResMf)
            why = "it splits the fe-WDA rung's add-on (eos=0 dcf=0)";
        else if (mount != "fmsa")
            why = "its projection target K0 comes from FMSA's finite-rank tables (model=fmsa)";
        else if (!onefluid_s.empty())
            why = "onefluid= replaces f_E but not FMSA's K0, which the projection fits";
        else if (has_tstarmf)
            why = "tstarmf= scales the mean field of the fe-WDA rung only";
        else if (wda_exact || geti(kv, "wdaca", 0) != 0 || spec.table.kernel == cdft::TableSpec::Kernel::kFiniteRank)
            why = "wdaexact/refree/wdaca/wdafinite select other rungs";
        else if (spec.weight.specified)
            why = "its tail weight is fixed to the m channel's sphere W(d_i); give no weight keys";
        if (why) throw std::runtime_error(std::string("slit: fewda2=1 is refused: ") + why);
        rung = cdft::TailTreatment::kModelWtd2_Pot_dRho_ResMf;
        weight = cdft::TailWeight::kSphereDiameter;
    }
    const int wda_ca = static_cast<int>(getd(kv, "wdaca", 0.0));
    const int wda_ca_tables = static_cast<int>(getd(kv, "wdaca_tables", 0.0));
    const std::string matrix_weight_file = get(kv, "matrixweight", "");
    // The finite-rank options were parsed into spec.table above; the --wdaexact family
    // implies that mode, and this is where those keys are known.
    if (wda_exact && !wda_exact_ladder) {
        spec.table.kernel = cdft::TableSpec::Kernel::kFiniteRank;
        spec.table.kernel_specified = true;
    }
    if (wda_exact_ladder && spec.table.kernel == cdft::TableSpec::Kernel::kFiniteRank)
        throw std::runtime_error("slit: wdaexact_ladder=1 runs on the ladder's tables; wdafinite asks for the closed-form "
                                 "ones (that is wdaexact=1 without the ladder)");
    [[maybe_unused]] const bool wda_finite_keys = spec.table.finite.basis == cdft::TableSpec::FiniteRank::Basis::kKeys;
    const int wda_finite = spec.table.kernel == cdft::TableSpec::Kernel::kFiniteRank;
    // kRayWtd_NoKernel_NoQuad is a rung the selectors cannot name (as kCompressSmth_ModelAllRho_dSmthSet is): the flag overrides what they chose.
    cdft::MixtureWeightFile mw;
    if (wda_ca) {
        rung = cdft::TailTreatment::kRayWtd_NoKernel_NoQuad;
        // ⭐ NOT an assignment any more: the spec already knows.  `matrixweight=` sets the
        //    coupling axis when it is parsed, so spec.tail_weight() above ALREADY returned
        //    kTarazonaMatrix.  Overwriting here would restore the second source of truth this
        //    split removed -- and it was that second source which let the spec go on believing
        //    the weight was a sphere, and hand it a radius it cannot honour.  Check instead.
        if (!matrix_weight_file.empty() && weight != cdft::TailWeight::kTarazonaMatrix)
            throw std::logic_error(
                "slit: matrixweight= was given but the spec did not resolve to the matrix "
                "weight. The parser sets the coupling axis, so this is an engine "
                "inconsistency, not a user error.");
    } else if (!matrix_weight_file.empty()) {
        std::cerr << "slit: matrixweight=" << matrix_weight_file
                  << " is the weight the Curtin-Ashcroft rung was solved for -- add wdaca=1\n";
        return 2;
    }
    if (!matrix_weight_file.empty()) {
        if (!cdft::load_mixture_weight_file(matrix_weight_file, mw)) {
            std::cerr << "slit: cannot read the matrix weight " << matrix_weight_file << "\n";
            return 2;
        }
#ifdef CDFT_HAVE_FMSA
        // one function decides whether a weight belongs to this model; mof reads the same one
        const auto* fmw = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
        if (!fmw) {
            std::cerr << "slit: matrixweight= needs model=fmsa (the weight is solved for an FMSA tail)\n";
            return 2;
        }
        std::string why;
        if (!cdft::mixture_weight_matches_model(mw, fmw->model(), &why)) {
            std::cerr << "slit: " << matrix_weight_file << " was built for another model (" << why
                      << ").  A weight is solved for ONE model, so this is refused rather than used.\n";
            return 2;
        }
#else
        std::cerr << "slit: matrixweight= needs the FMSA adapter\n";
        return 2;
#endif
        std::printf("  matrixweight: %s -- %zu terms, cut %.2f, %s tails, gauge %.4g\n",
                    matrix_weight_file.c_str(), mw.w.size(), mw.rcut, mw.has_exp() ? "with exponential" : "no",
                    mw.gauge.empty() ? 0.0 : mw.gauge[1]);
    }

    // refree=1 is the completion with the MODEL's bulk: it replaces kModelWtd_ModelWtd_dBulk_ResWtdQuad (EOS = 0,
    // DCF_model = 2), the rho_b-expanded rung it supersedes (kWDAfe_b, NAMING.md §10)
    if (refree && rung != cdft::TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad)
        throw std::runtime_error(std::string("slit: refree=1 replaces kModelWtd_ModelWtd_dBulk_ResWtdQuad (EOS = 0, DCF_model = 2); "
                                             "this command selects ") + cdft::name(rung));
    if (wda_exact && !refree && rung != cdft::TailTreatment::kMfBulk_ModelWtd_dBulk)
        throw std::runtime_error(std::string("slit: wdaexact=1 replaces kMfBulk_ModelWtd_dBulk (EOS = 2, DCF_model = 2), but the "
                                             "rung is ") + cdft::name(rung)
                                 + ": a residual add-on at FMSA's energy-route free energy would undo its k -> 0 exactness");
    // `tstarmf=` is defined on one rung, and only the grid constructor carries it: the finite-rank and
    // Curtin-Ashcroft mounts build their own tail backends and would drop it while the header said otherwise.
    if (has_tstarmf) {
        const char* why = nullptr;
        if (rung != cdft::TailTreatment::kModelWtd_Pot_dRho_ResMf)
            why = "it is defined on kModelWtd_Pot_dRho_ResMf (eos=0 dcf=0) only";
        else if (wda_finite || wda_exact || wda_ca)
            why = "the finite-rank and Curtin-Ashcroft mounts build their own tail and would drop it";
        else if (!(tstarmf > 0.0) || !std::isfinite(tstarmf))
            why = "it must be a finite positive temperature";
        if (why) {
            std::cerr << "slit: tstarmf= is refused: " << why << ".\n";
            return 2;
        }
    }

    std::printf("slit: %s / %s / %s, %d species, H = %.3f, dz = %.4f, "
                "rcut = %.2f\n", mount.c_str(), fmt_name, solvs.c_str(),
                ns, H, dz, r_cut);
    const char* shape_name =
        spec.weight.shape == cdft::WeightSpec::Shape::kPotential    ? "potential"
      : spec.weight.shape == cdft::WeightSpec::Shape::kDelta        ? "delta"
      : spec.weight.shape == cdft::WeightSpec::Shape::kStretchedExp ? "stretched"
      : spec.weight.shape == cdft::WeightSpec::Shape::kPacking      ? "packing"
      :                                                               "sphere";
    char weight_desc[160];
    // Report the SHAPE together with the parameter that shape actually has, and say when the
    // weight was never asked for -- "unasked" and "asked for the default" pick different rungs
    // in the mean-field cell, and a banner that cannot tell them apart hides which one ran.
    if (spec.weight.shape == cdft::WeightSpec::Shape::kSphere)
        std::snprintf(weight_desc, sizeof weight_desc, "sphere r = %.4f x d%s",
                      spec.weight.sphere_radius_scale,
                      spec.weight.specified ? "" : " (default, not asked for; 1.0 d since 2026-10-06, was 0.5 d)");
    else if (spec.weight.shape == cdft::WeightSpec::Shape::kPacking
             && spec.weight.coupling == cdft::WeightSpec::Coupling::kMatrix)
        // Report the COUPLING when it is the thing that was chosen: saying "packing, published
        // coefficients" for a weight read wholesale from a file names an axis the file overrides.
        std::snprintf(weight_desc, sizeof weight_desc, "packing, matrix coupling from %s",
                      spec.weight.matrix_file.c_str());
    else if (spec.weight.shape == cdft::WeightSpec::Shape::kPacking)
        std::snprintf(weight_desc, sizeof weight_desc, "packing, %s coefficients",
                      spec.weight.coefficients == cdft::WeightSpec::Coefficients::kFmsaExact
                        ? "FMSA exact" : "published");
    else
        std::snprintf(weight_desc, sizeof weight_desc, "%s%s", shape_name,
                      spec.weight.specified ? "" : " (default, not asked for)");
    std::printf("      selectors: EOS %d, EOS_route %d, DCF_model %d, "
                "weight %s, Bulk_model %d -> rung %s, weight %s%s\n",
                spec.eos, spec.eos_route, spec.dcf_model, weight_desc,
                spec.bulk_model, cdft::name(rung),
                spec.dcf_model == 3 ? "none (self-consistent cell RDA: w = -c^(2)/(2 psi'))"
                : spec.dcf_model == 4 ? "none (cRDA: expanded about rho_avg)"
                : spec.dcf_model == 7 ? "none (strict bulk RDA: f, mu and c^(2) at the reservoir)"
                : weight == cdft::TailWeight::kDelta ? "delta"
                : weight == cdft::TailWeight::kSphereDiameter ? "sphere d"
                : weight == cdft::TailWeight::kTarazona
                      ? (spec.tarazona_fmsa() ? "Tarazona form, FMSA's exact coefficients of c + beta u"
                                              : "Tarazona (w0 + w1 rhobar + w2 rhobar^2)")
                : weight == cdft::TailWeight::kTarazonaMatrix ? "MIXTURE MATRIX (from matrixweight=)"
                      : "sphere R",
                spec.bulk_model < 0 ? "   (mount derived)" : "   (mount named)");
    std::printf("      box %.3f (%d cells), wall slab %.3f > rcut\n",
                grid.length(), n, wall_th);
    {   // ── TableSpec: HOW the kernel and the bulk table are evaluated.  The bulk line is
        //    written back from the MOUNTED model, so it prints what was realised, not "default".
        cdft::TableSpec& tb = spec.table;
        const bool reads_kernel = cdft::uses_field_kernel(rung) || cdft::uses_cell_scalar(rung);
        std::printf("      table: kernel %s%s\n", tb.describe_kernel().c_str(),
                    reads_kernel ? " (requested)" : "  -- not read by this rung");
#ifdef CDFT_HAVE_FMSA
        if (const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get())) {
            tb.fmsa.nodes = fm->table_nodes();
            tb.fmsa.box_eta = fm->table_box_eta();
            tb.fmsa.legacy_box = fm->legacy_rho_b_box();
            tb.fmsa.face_clamp = fm->face_clamp();
            std::printf("      table: bulk %s\n", tb.describe_fmsa().c_str());
        }
#endif
#ifdef CDFT_HAVE_MSA_EXACT
        if (const auto* mx = dynamic_cast<const cdft::MsaExactBulkModel*>(model.get())) {
            tb.msa.nodes = mx->table_nodes();
            tb.msa.scale_max = mx->table_scale_max();
            tb.msa.box_eta = mx->table_box_eta();
            tb.msa.face_clamp = mx->face_clamp();
            std::printf("      table: bulk %s\n", tb.describe_msa().c_str());
        }
#endif
    }
    for (int i = 0; i < ns; ++i)
        std::printf("      species %d: d_HS = %.8f, rho_b = %.8f\n",
                    i, d[static_cast<std::size_t>(i)], model->bulk_density(i));

    // ── solve, widening the reference ladder to the profile it finds ─────
    //
    // The ladder's ceiling comes from rho_b because `build_wda_ladder` runs
    // before the solve; what has to be covered is the profile's rhobar range,
    // known only after.  So: solve, measure, widen, re-solve.  The judgement is
    // in `wda_coverage` / `widen_wda_ladder` so this loop and mof's agree.
    //
    // A pointer rather than a const object because each pass rebuilds the
    // kernel tables.  `rho` is deliberately carried ACROSS passes -- the
    // previous solution is a far better start than the bulk profile, and the
    // grid, mask and reservoir are identical from one pass to the next.
    std::unique_ptr<cdft::Functional> Fp;
    cdft::Field rho;
    // ── seed from a saved profile, when asked ────────────────────────────
    //
    // Same format out= writes: two comment lines, then z and one column per
    // species. Only the DENSITIES are read -- the grid comes from this run's own
    // H/dz, so a mismatch is a hard error rather than a silent interpolation.
    if (!inp.empty()) {
        std::ifstream f(inp);
        if (!f) { std::cerr << "slit: cannot read '" << inp << "'\n"; return 1; }
        std::vector<std::vector<double>> col(static_cast<std::size_t>(ns));
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            double z; if (!(is >> z)) continue;
            for (int i = 0; i < ns; ++i) {
                double v; if (!(is >> v)) { v = 0.0; }
                col[static_cast<std::size_t>(i)].push_back(v);
            }
        }
        if (static_cast<int>(col[0].size()) != grid.n()) {
            std::cerr << "slit: seed '" << inp << "' has " << col[0].size()
                      << " rows, this grid has " << grid.n()
                      << " -- H and dz must match the run that wrote it\n";
            return 2;
        }
        rho = grid.make_field(ns, 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < grid.n(); ++k)
                rho[grid.index(k, i)] = col[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
        std::printf("  seed      from %s\n", inp.c_str());
    }
    // ── seed a LIQUID SLAB, for the free-interface geometry ──────────────
    //
    // A uniform start cannot find an interface: the uniform fluid is a stationary
    // point of this functional at every density (that is gate G2), so the solver
    // stays there.  The slab has to be put in by hand, and then held by fixedn=,
    // because at fixed mu the two-phase profile is a saddle of Omega, not a minimum.
    const bool film = has_key(kv, "filmrho") != 0;
    if (film) {
        const std::string v = kv.at("filmrho");
        const std::size_t c = v.find(',');
        if (c == std::string::npos) {
            std::cerr << "slit: filmrho=<rho_liquid>,<rho_vapour>\n";
            return 2;
        }
        const double rl = std::atof(v.substr(0, c).c_str());
        const double rv = std::atof(v.substr(c + 1).c_str());
        const double frac = getd(kv, "filmfrac", 0.5);      // liquid share of the box
        const double wid  = getd(kv, "filmwidth", 1.0);     // tanh width, in sigma
        const double L = grid.n() * dz;
        const double z0 = 0.5 * L * (1.0 - frac), z1 = 0.5 * L * (1.0 + frac);
        rho = grid.make_field(ns, 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < grid.n(); ++k) {
                const double z = (k + 0.5) * dz;
                const double sh = 0.5 * (std::tanh((z - z0) / wid) - std::tanh((z - z1) / wid));
                rho[grid.index(k, i)] = rv + (rl - rv) * sh;
            }
        std::printf("  seed      liquid slab rho %.4f -> %.4f, %.2f of the box, "
                    "tanh width %.2f\n", rl, rv, frac, wid);
    }
    cdft::SolveOptions o;
    o.kind = kind;
    // CG cannot be asked for 1e-12: near the minimum Omega is quadratic in the
    // profile error, so it runs out of resolution in the VALUE at a residual
    // around 1e-7.  See SolveResult::stalled.
    o.tolerance = (kind == cdft::SolverKind::kConjugateGradient) ? 1e-6 : 1e-12;
    // fixedn=<n0,n1,...>: solve at fixed PARTICLE NUMBER per species instead of
    // fixed mu.  See SolveOptions::fixed_n -- below T_c the grand-canonical
    // branch ENDS at a fold and no solver reaches past it, while at fixed N the
    // same states are ordinary minima.  Needed here because that is exactly how
    // the IRMOF-1 breaks were found, and the control has to use the same tool.
    // A value of `free` or `-` leaves that species grand-canonical: its N is not
    // imposed, its mu is the reservoir's by construction, and the canonical
    // projections leave it alone.  That is the mode a MIXTURE's existence question
    // wants -- fixing every species gives n equations along a one-parameter path,
    // which is over-determined.
    if (has_key(kv, "fixedn")) {
        const std::string v = kv.at("fixedn");
        std::size_t p0 = 0;
        while (p0 <= v.size()) {
            const std::size_t c = v.find(',', p0);
            const std::size_t e = (c == std::string::npos) ? v.size() : c;
            const std::string tok = v.substr(p0, e - p0);
            if (tok == "free" || tok == "-") {
                o.fixed_n.push_back(-1.0);
            } else {
                // ⚠ Not atof, which returns 0.0 for anything it cannot read -- so a
                // typo would have become a silently FREE species.  A sentinel a typo
                // can land on by accident is not a sentinel.
                const char* b = tok.c_str();
                char* end = nullptr;
                const double val = std::strtod(b, &end);
                if (end == b || *end != '\0') {
                    std::fprintf(stderr, "slit: fixedn= \"%s\" is neither a number nor "
                                 "`free`/`-`\n", tok.c_str());
                    std::exit(2);
                }
                o.fixed_n.push_back(val);
            }
            if (c == std::string::npos) break;
            p0 = c + 1;
        }
        if (static_cast<int>(o.fixed_n.size()) != ns) {
            std::fprintf(stderr, "slit: fixedn= has %zu values, need %d\n",
                         o.fixed_n.size(), ns);
            std::exit(2);
        }
        int n_fixed = 0;
        for (double x : o.fixed_n) if (x > 0.0) ++n_fixed;
        if (n_fixed == 0) {
            std::fprintf(stderr, "slit: fixedn= marks EVERY species free, which is the "
                         "grand-canonical run you get by omitting it -- but it would set "
                         "the canonical machinery running with nothing to constrain\n");
            std::exit(2);
        }
        // Say WHICH, every run: a partial mask changes the ensemble per species and a
        // reader who sees only "fixed N" cannot tell which ones were held.
        std::printf("slit: fixed N, holding %d of %d species:", n_fixed, ns);
        for (int i = 0; i < ns; ++i) {
            const double x = o.fixed_n[static_cast<std::size_t>(i)];
            if (x > 0.0) std::printf(" [%d] N = %.6f", i, x);
            else         std::printf(" [%d] FREE (mu = reservoir)", i);
        }
        std::printf("\n");
        // Picard, Anderson and Newton honour fixed_n; the library rejects it
        // for CG and FIRE. Refuse the unsupported pairing at this CLI too.
        if (kind == cdft::SolverKind::kConjugateGradient
            || kind == cdft::SolverKind::kFire) {
            std::fprintf(stderr, "%s: fixedn= is unsupported by the '%s' solver "
                         "(use picard, anderson or newton)\n",
                         "slit", solvs.c_str());
            std::exit(2);
        }
    }
    // ⚠ Same equation as CG, different capability: MINRES is defined for a
    // symmetric INDEFINITE Hessian, which P H P is near a fold, and it
    // minimises ||Hp+g||, the first-order model of the merit the line search
    // actually measures.  See SolveOptions::minres.
    o.minres = getd(kv, "minres", 0.0) != 0.0;
    // ⚠ MINRES on an indefinite Hessian needs many more inner steps than
    // CG; out of them it returns a near-zero direction with a large residual.
    o.newton_max_inner = static_cast<int>(getd(kv, "inner", o.newton_max_inner));
    o.max_iterations = 20000;
    cdft::SolveResult s;
    // The FIRST build is both the most likely to be at the wrong ceiling (it is
    // a guess made before the solve) and the most expensive thing in the run.
    // So pass 0 is a SCOUT on the coarsest legal ladder, just to locate the
    // range; the real ladder is then built once, at the measured ceiling.
    // wdaexact_ladder runs one ladder with no retune (below), so a scout's coarse ladder would BE the answer: no scout
    bool scouting = wda_scout && wda_passes > 0 && !wda_finite && !wda_exact_ladder;
#ifdef CDFT_HAVE_FMSA
    // ⚠ Tail_average = 6 (the stretched exponential) resolves to TailWeight::kTarazona, and this
    // app's injection site below reads only `tarazona_fmsa()` -- so without this refusal avg = 6
    // would silently build the PUBLISHED hard-sphere Tarazona weight instead, print it under the
    // wrong name, and answer.  There is no 1D stretched builder yet (the 3D one is a closure over
    // w_hat(k); 1D needs the k-panel quadrature and the stencil trim), so the honest move is to
    // refuse rather than substitute a different weight.
    if (spec.stretched_weight())
        throw std::runtime_error("slit: Tail_average = 6 (stretched exponential) is implemented in "
                                 "3D only -- `mof --wda-stretched-sigma S --wda-stretched-p P`.  "
                                 "Refusing rather than silently running the published Tarazona "
                                 "weight, which is what this app's injection would otherwise build");
    // Tail_average = 5: FMSA's exact Tarazona coefficients, built once for every pass
    cdft::FmsaTarazonaCoefficients taraz_fmsa;
    if (spec.tarazona_fmsa()) {
        const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
        if (!fm) throw std::runtime_error("slit: avg=5 needs model=fmsa");
        taraz_fmsa = cdft::fmsa_tarazona_coefficients(fm->model());
        double fix = 0.0;
        cdft::fmsa_tarazona_weight_stencils_1d(grid, taraz_fmsa, &fix);
        std::printf("  avg=5: FMSA exact Tarazona coefficients, 1D stencils (moment fix %.1e of peak)\n", fix);
    }
#endif
    double omega_prev = 0.0, ladder_err = -1.0;
    bool have_prev = false;
    for (int pass = 0; ; ++pass) {
        const cdft::WdaLadderSpec use = scouting ? cdft::scout_wda_spec(lad) : lad;
        bool finite_used = false;
#ifdef CDFT_HAVE_FMSA
        // By CLASS: every rung whose kernel is read at a FIELD blends these tables, so the
        // closed-form weights -- a property of the MODEL -- apply to all of them.  This was a
        // list of members, and a rung missing from such a list is a rung silently half-built.
        if (wda_finite && cdft::uses_field_kernel(rung)) {
            const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
            if (fm) {
                cdft::Functional::Backends b;
                std::vector<double> diam(static_cast<std::size_t>(ns));
                for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model->hs_diameter(i);
                b.weights = std::make_unique<cdft::FmtWeights>(grid, diam);
                b.tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut);
                b.rda_tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut,
                                                                     cdft::KernelSource::kRdaKernel);
                if (weight == cdft::TailWeight::kTarazona)
                    b.tarazona_weights = spec.tarazona_fmsa()
                                             ? cdft::fmsa_tarazona_weight_stencils_1d(grid, taraz_fmsa)
                                             : cdft::tarazona_weight_stencils_1d(grid, diam);
                b.wda_exact_ray = wda_exact_ray != 0;
                b.wda_exact_n0min.on = wda_exact_n0min != 0;
                b.wda_exact_n0min.fit.eta_max = wda_n0min_eta;
                b.wda_exact_n0min.fit.degree = wda_n0min_degree;
                b.wda_exact_s0.on = wda_exact_s0 != 0;
                b.wda_exact_s0.quantity = wda_exact_spin ? cdft::HessianProjection::S0Quantity::kSpinodal
                                        : wda_exact_snn  ? cdft::HessianProjection::S0Quantity::kSnn
                                                         : cdft::HessianProjection::S0Quantity::kScc;
                b.wda_exact_s0.fit = b.wda_exact_n0min.fit;
                b.wda_exact_s0.weight = wda_scc_weight;
                b.wda_exact_stationary_gauge = wda_exact_gauge != 0;
                // kWDAfe on kWDA (a mixture, the default since 2026-11-27): kWDA's mixture bulk is f_K -- N0-min unless
                // wdaexact_ray=1 asks for kWDA_ray's
                const bool refree_on_kwda = refree && ns > 1 && !refree_projection;
                if (refree_on_kwda) {
                    b.refree_on_kwda = true;
                    // ww on a mixture: the EXPLICIT diagonal shape S = diag(W_i * W_i) (kWDAfe_n0min_Swwdiag, user 2026-11-29)
                    b.refree_shape_diagonal = refree_shape == "ww";
                    if (!b.wda_exact_ray) b.wda_exact_n0min.on = true;
                } else if (refree && refree_projection && ns < 2) {
                    throw std::runtime_error("slit: refree_projection=1 is the mixture kWDAfe's compatible-projection "
                                             "construction: it needs two or more species");
                }
                cdft::FiniteRankCompression comp;
                comp.eps = wda_finite_eps;
                const auto basis = wda_finite_keys ? fmsa_frk::Basis::kKeys : fmsa_frk::Basis::kChannels;
                const char* bname = wda_finite_keys ? "keys" : "rank-law channels";
                if (cdft::make_finite_rank_rung_1d(grid, fm->model(), r_cut, b.wda_tables,
                                                   b.separable_weights, b.wda_rho_nodes, &comp, basis)) {
                    if (refree && refree_shape == "mayer01") {
                        // the common Mayer shape: the CH4-CO2 cross pair (0, 1) for a mixture, the fluid's own for one species
                        const int pj = model->n_species() > 1 ? 1 : 0;
                        b.refree_shape = cdft::make_mayer_shape_1d(grid, fm->model(), *model, r_cut, 0, pj);
                    } else if (refree && refree_shape == "sstar") {
                        std::vector<double> rep;
                        // on kWDA with the N0-min bulk: S_*'s zero-density residual against THAT f_K (the same fit the
                        // Functional makes); the ray bulk's Hessian at zero density is K(0; 0), the default
                        std::vector<double> fk0;
                        if (refree_on_kwda && b.wda_exact_n0min.on) {
                            const std::size_t T = b.wda_tables.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
                            std::vector<double> mom(T * ns2), lam_fit(T), zero(nsz, 0.0);
                            for (std::size_t t = 0; t < T; ++t)
                                for (int i = 0; i < ns; ++i)
                                    for (int j = 0; j < ns; ++j)
                                        mom[t * ns2 + static_cast<std::size_t>(i * ns + j)] = b.wda_tables[t]->moment(i, j);
                            const cdft::SeparableWeights* sw = b.separable_weights.get();
                            const cdft::HessianProjection::Target K0_of = [&](const double* rho, double* K0) {
                                sw->eval(rho, lam_fit.data(), nullptr, nullptr);
                                std::fill(K0, K0 + ns2, 0.0);
                                for (std::size_t t = 0; t < T; ++t)
                                    for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam_fit[t] * mom[t * ns2 + q];
                            };
                            const cdft::HessianProjection fk(diam, b.wda_exact_n0min.fit, K0_of);
                            fk0.assign(ns2, 0.0);
                            fk.eval(zero.data(), nullptr, nullptr, fk0.data());
                            std::printf("  refree S_*: M(0) = Hess f_E(0) - Hess f_K(0) with f_K = kWDA's N0-min bulk\n");
                        }
                        b.refree_shape = cdft::make_sstar_shape_1d(grid, fm->model(), *model, r_cut, b.wda_tables,
                                                                   *b.separable_weights, &rep,
                                                                   fk0.empty() ? nullptr : fk0.data());
                        const int np = ns * (ns + 1) / 2;
                        std::printf("  refree S_* (Codex c9b281c, Frobenius projection; keeps FMSA's B2 closure error):");
                        for (int q = 0; q < np; ++q)
                            std::printf(" pair%d M(0) %+.6f R(0) %+.6f w %.5f", q, rep[static_cast<std::size_t>(2 * q)],
                                        rep[static_cast<std::size_t>(2 * q + 1)], rep[static_cast<std::size_t>(2 * np + q)]);
                        std::printf("\n");
                    }
                    if (wda_finite_eps > 0.0)
                        std::printf("  wdafinite: %zu -> %zu tables (%s) by SVD at eps %.1e (samples to %.2e) -- "
                                    "COMPRESSED, not exact\n", comp.tables_before, comp.tables_after, bname, comp.eps,
                                    comp.max_sample_error);
                    else
                        std::printf("  wdafinite: %zu closed-form tables (%s + exterior), no ladder\n",
                                    b.wda_tables.size(), bname);
                    Fp = std::make_unique<cdft::Functional>(grid, *model, wall, flavour, std::move(b),
                                                            cdft::Boundary::Kind::kPeriodic, 200.0,
                                                            refree ? cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet
                                                            : wda_exact ? cdft::TailTreatment::kCompressSmth_ModelAllRho_dSmthSet : rung, weight);
                    if (wda_exact) std::printf("  wdaexact: %s\n", Fp->wda_exact_report().summary().c_str());
                    if (refree) {
                        // the short name (NAMING.md section 10, 2026-11-27)
                        // 2026-11-29: Sx -> Smayer, SM -> Smayer01 (NAMING.md §10); the archived name beside it
                        const std::string fq = ns < 2 ? "" : refree_projection ? "cp_" : wda_exact_ray ? "ray_" : "n0min_";
                        const std::string old_s = refree_shape == "sstar" ? "Sx" : refree_shape == "mayer01" ? "SM" : "";
                        const std::string nm = "kWDAfe_" + fq +
                            (refree_shape == "sstar" ? "Smayer" : refree_shape == "mayer01" ? "Smayer01"
                             : ns > 1 && !refree_projection ? "Swwdiag" : "Sww") +
                            (old_s.empty() ? std::string() : "; archived name kWDAfe_" + fq + old_s);
                        std::printf("  refree    kModelSmth_ModelAllRho_dSmthSet (%s): bulk = the model's beta_f_tail, "
                                    "route shape S = %s, no reference density%s\n", nm.c_str(),
                                    refree_shape == "sstar" ? "S_mayer (S_*)" : refree_shape == "mayer01" ? "Mayer pair 0-1"
                                    : ns > 1 && !refree_projection ? "diag(W_i * W_i) (explicit diagonal)" : "w * w (control)",
                                    refree_on_kwda ? "; mixture ON kWDA: f_K = kWDA's bulk (wdaexact line above), "
                                                     "per-species sphere weights, Phi_R carries f_E - f_K" : "");
                    }
                    finite_used = true;
                } else {
                    // It used to fall back to the ladder and run on -- a result whose header said
                    // finite-rank while the kernel was a ladder.  mof refused here; so does slit now.
                    throw std::runtime_error(
                        "slit: wdafinite: the finite-rank key tables are not symmetric for this model, "
                        "so the adjoint would be wrong; refusing rather than solving the ladder under "
                        "a finite-rank header (drop wdafinite to run the ladder)");
                }
            }
            // (not an FMSA mount: cdft::check_table has already confined this mode to FMSA and,
            //  on two rungs, the exact MSA, which the next block serves)
        }
#endif
#ifdef CDFT_HAVE_MSA_EXACT
        // ── the same flag, for the EXACT MSA ──────────────────────────────────
        //
        // `wdafinite` means "use the finite-rank form of the mounted model's kernel",
        // and the exact MSA has one too: Qhat is linear in theta = (q', A, W, C) with
        // fixed k-functions, so chat is linear + quadratic in them and the tail kernel
        // is a fixed set of tables times per-state scalars.  What differs from FMSA is
        // the DENSITY side -- theta(rho) is a ROOT, not a closed form -- so this rung
        // carries a ladder in theta (dense: the FFT count is P', not the node count)
        // rather than evaluating a jet per cell.
        //
        // `wdanodes` sets the ladder's density, `gapbridge` decides what happens where
        // the exact MSA has no physically acceptable root, and the ladder REFUSES by default, so a run
        // below the fold cannot quietly become an interpolation.
        if (!finite_used && wda_finite && (rung == cdft::TailTreatment::kMfBulk_ModelWtd_dBulk
                                           || rung == cdft::TailTreatment::kModelWtd_ModelWtd_dBulk_ResWtdQuad)) {
            const auto* mx = dynamic_cast<const cdft::MsaExactBulkModel*>(model.get());
            if (mx) {
                std::vector<Eigen::MatrixXd> Kmat(mx->z_all().size());
                for (std::size_t t = 0; t < Kmat.size(); ++t) {
                    Kmat[t] = Eigen::MatrixXd(ns, ns);
                    for (int i = 0; i < ns; ++i)
                        for (int j = 0; j < ns; ++j)
                            Kmat[t](i, j) = mx->k_all()[t][static_cast<std::size_t>(i * ns + j)];
                }
                double tot_b = 0.0;
                for (int i = 0; i < ns; ++i) tot_b += model->bulk_density(i);
                std::vector<double> xcomp(static_cast<std::size_t>(ns));
                for (int i = 0; i < ns; ++i) xcomp[static_cast<std::size_t>(i)] = model->bulk_density(i) / tot_b;
                // the ladder's ceiling is the one the kernel ladder would have used
                const double top = cdft::build_wda_ladder(*model, lad).top_scale() * tot_b;
                const std::string gb = get(kv, "gapbridge", "none");
                const cdft::LadderBridge br = gb == "linear" ? cdft::LadderBridge::kLinear
                                            : gb == "none"   ? cdft::LadderBridge::kRefuse
                                                             : cdft::LadderBridge::kCubic;
                // The theta ladder has three bridges, the model's table six: quintic, shapequintic
                // and shapedelta bridge the TABLE as asked but the theta ladder as cubic.  Said,
                // because it used to happen without a word.
                if (gb != "none" && gb != "linear" && gb != "cubic" && pass == 0)
                    std::printf("  wdafinite: gapbridge=%s bridges the bulk table; the theta ladder has no "
                                "such bridge and is bridged CUBIC\n", gb.c_str());
                const int mnodes = std::max(5, spec.table.finite.msa_theta_nodes);
                cdft::ExactMsaRung er = cdft::make_exact_msa_rung_1d(
                    grid, mx->sigma_all(), mx->z_all(), Kmat, r_cut, xcomp, top, mnodes,
                    0.0, wda_finite_eps > 0.0 ? wda_finite_eps : 1e-12, br);
                if (er.weights) {
                    const cdft::ExactMsaLadderReport& rp = er.weights->report();
                    // `wdafinite_percell=1` swaps the LADDER for a root at every cell: the
                    // reference path.  Same tables, same compression -- only where theta comes
                    // from differs, which is what makes the two comparable.  It costs ~25x and
                    // its derivatives are differenced rather than exact, so it is the thing to
                    // check the ladder AGAINST, not the thing to run an isotherm with.
                    const bool percell = spec.table.finite.per_cell;
                    std::printf("  wdafinite: exact MSA, %zu keys -> %d tables; %s %d nodes"
                                " (%d solved, %d descended, %d BRIDGED%s)\n",
                                er.keys, er.rank, percell ? "ladder (built, then replaced by the"
                                                            " per-cell root)" : "ladder",
                                rp.nodes, rp.solved, rp.descended, rp.bridged,
                                rp.bridged ? (" over eta " + std::to_string(rp.gap_lo)).c_str() : "");
                    cdft::Functional::Backends b;
                    std::vector<double> diam(static_cast<std::size_t>(ns));
                    for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model->hs_diameter(i);
                    b.weights = std::make_unique<cdft::FmtWeights>(grid, diam);
                    b.tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut);
                    b.rda_tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut,
                                                                         cdft::KernelSource::kRdaKernel);
                    b.wda_tables = std::move(er.tables);
                    if (percell) b.separable_weights = er.make_per_cell();
                    else         b.separable_weights = std::move(er.weights);
                    // one per table, and the rung counts TABLES -- the exterior is one of
                    // them, so this cannot be the compression's rank
                    b.wda_rho_nodes.assign(b.wda_tables.size(), 0.0);
                    Fp = std::make_unique<cdft::Functional>(grid, *model, wall, flavour, std::move(b),
                                                            cdft::Boundary::Kind::kPeriodic, 200.0,
                                                            rung, weight);
                    finite_used = true;
                } else {
                    // Was a fallback to the kernel ladder under a finite-rank request; refused now,
                    // for the same reason as the FMSA branch above.
                    throw std::runtime_error(
                        "slit: wdafinite: the exact MSA has no root on part of the theta ladder and "
                        "gapbridge=none; give gapbridge=linear|cubic, or drop wdafinite to run the "
                        "kernel ladder");
                }
            }
        }
#endif
#ifdef CDFT_HAVE_FMSA
        // ── hkWDA-N / hkWDAfe-N: the reservoir-free rung on the LADDER's tables (as mof --wdaexact-ladder) ──
        if (!finite_used && wda_exact_ladder) {
            const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
            if (!fm) throw std::runtime_error("slit: wdaexact_ladder=1 needs model=fmsa");
            if (spec.table.ladder.tensor)
                throw std::runtime_error("slit: wdaexact_ladder=1 runs on the ray ladder (one total-density axis); "
                                         "wdatensor builds a per-species grid it does not cover");
            cdft::Functional::Backends b;
            std::vector<double> diam(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model->hs_diameter(i);
            b.weights = std::make_unique<cdft::FmtWeights>(grid, diam);
            b.tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut);
            b.rda_tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut, cdft::KernelSource::kRdaKernel);
            if (weight == cdft::TailWeight::kTarazona)
                b.tarazona_weights = spec.tarazona_fmsa() ? cdft::fmsa_tarazona_weight_stencils_1d(grid, taraz_fmsa)
                                                          : cdft::tarazona_weight_stencils_1d(grid, diam);
            b.wda_ladder = cdft::build_wda_ladder(*model, use);
            // every node from the model's RDA kernel, as mof's --wdaexact-ladder (TailConvolution3D, kRdaKernel)
            for (int m = 0; m < b.wda_ladder.kept(); ++m) {
                const std::vector<double> rr(b.wda_ladder.node_rho.begin() + static_cast<std::ptrdiff_t>(m) * ns,
                                             b.wda_ladder.node_rho.begin() + static_cast<std::ptrdiff_t>(m + 1) * ns);
                b.wda_tables.push_back(std::make_unique<cdft::TailConvolution>(grid, *model, r_cut,
                                                                               cdft::KernelSource::kRdaKernel, rr));
            }
            b.wda_rho_nodes = b.wda_ladder.nodes;
            b.wda_blend = use.blend;
            b.separable_weights = std::make_unique<cdft::LadderRayWeights>(b.wda_ladder.nodes, b.wda_blend, ns);
            std::printf("  wdaexact  ladder weights (cdft::LadderRayWeights, %s blend in the total density), %zu nodes:",
                        b.wda_blend == cdft::WdaBlend::kHermite ? "hermite"
                        : b.wda_blend == cdft::WdaBlend::kSpline ? "spline" : "linear", b.wda_ladder.nodes.size());
            for (double v : b.wda_ladder.nodes) std::printf(" %.6e", v);
            std::printf("\n");
            b.wda_exact_n0min.on = ns > 1;
            b.wda_exact_n0min.fit.eta_max = wda_n0min_eta;
            b.wda_exact_n0min.fit.degree = wda_n0min_degree;
            if (refree) {
                // hkWDAfe-N.  One species: f_K is the ladder kernel's own ray integral (f_K'' = K0 of the ladder,
                // user 2026-11-28, option A), so S_*'s zero-density residual is against K(0; 0) of the ladder -- the
                // default.  A mixture: kWDAfe on the ladder kWDA, f_K its N0-min bulk, M(0) against that fit.
                b.refree_on_kwda = ns > 1;
                b.refree_shape_diagonal = ns > 1 && refree_shape == "ww";   // the explicit diagonal shape (Swwdiag)
                if (refree_shape == "mayer01") {
                    b.refree_shape = cdft::make_mayer_shape_1d(grid, fm->model(), *model, r_cut, 0, ns > 1 ? 1 : 0);
                } else if (refree_shape == "sstar") {
                    std::vector<double> rep, fk0;
                    if (ns > 1) {
                        const std::size_t T = b.wda_tables.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
                        std::vector<double> mom(T * ns2), lam_fit(T), zero(nsz, 0.0);
                        for (std::size_t t = 0; t < T; ++t)
                            for (int i = 0; i < ns; ++i)
                                for (int j = 0; j < ns; ++j)
                                    mom[t * ns2 + static_cast<std::size_t>(i * ns + j)] = b.wda_tables[t]->moment(i, j);
                        const cdft::SeparableWeights* sw = b.separable_weights.get();
                        const cdft::HessianProjection::Target K0_of = [&](const double* rho, double* K0) {
                            sw->eval(rho, lam_fit.data(), nullptr, nullptr);
                            std::fill(K0, K0 + ns2, 0.0);
                            for (std::size_t t = 0; t < T; ++t)
                                for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam_fit[t] * mom[t * ns2 + q];
                        };
                        const cdft::HessianProjection fk(diam, b.wda_exact_n0min.fit, K0_of);
                        fk0.assign(ns2, 0.0);
                        fk.eval(zero.data(), nullptr, nullptr, fk0.data());
                    }
                    b.refree_shape = cdft::make_sstar_shape_1d(grid, fm->model(), *model, r_cut, b.wda_tables,
                                                               *b.separable_weights, &rep,
                                                               fk0.empty() ? nullptr : fk0.data());
                    const int np = ns * (ns + 1) / 2;
                    std::printf("  refree S_* on the ladder kernel (M(0) against %s):",
                                ns > 1 ? "its N0-min f_K" : "its own K(0; 0), the ray f_K");
                    for (int q = 0; q < np; ++q)
                        std::printf(" pair%d M(0) %+.6e R(0) %+.6e w %.5f", q, rep[static_cast<std::size_t>(2 * q)],
                                    rep[static_cast<std::size_t>(2 * q + 1)], rep[static_cast<std::size_t>(2 * np + q)]);
                    std::printf("\n");
                }
            }
            Fp = std::make_unique<cdft::Functional>(grid, *model, wall, flavour, std::move(b),
                                                    cdft::Boundary::Kind::kPeriodic, 200.0,
                                                    refree ? cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet
                                                           : cdft::TailTreatment::kCompressSmth_ModelAllRho_dSmthSet,
                                                    weight);
            std::printf("  wdaexact: %s\n", Fp->wda_exact_report().summary().c_str());
            if (refree)
                std::printf("  refree    kModelSmth_ModelAllRho_dSmthSet (hkWDAfe-N on the ladder kernel: kWDAfe_%s%s): "
                            "bulk = the model's beta_f_tail, f_K = the ladder kernel's %s, no reference density\n",
                            ns > 1 ? "n0min_" : "",
                            refree_shape == "sstar" ? "Smayer" : refree_shape == "mayer01" ? "Smayer01" : ns > 1 ? "Swwdiag" : "Sww",
                            ns > 1 ? "N0-min bulk" : "ray integral");
            else
                std::printf("  wdaexact  hkWDA-N: kCompressSmth_ModelAllRho_dSmthSet on the ladder kernel, f = its %s\n",
                            ns > 1 ? "N0-min bulk" : "ray integral");
            finite_used = true;   // the separable ladder reports no clamping: no retune passes (as mof)
        }
#endif
        if (!finite_used && wda_exact)
            throw std::runtime_error("slit: wdaexact=1 needs model=fmsa and symmetric finite-rank tables; "
                                     "refusing rather than solving the ladder under its name");
        bool ca_used = false;
        if (!finite_used && rung == cdft::TailTreatment::kRayWtd_NoKernel_NoQuad) {
            // the CA rung takes injected backends: its weight may be a MATRIX (one term per multi-index,
            // each with its transpose) and its psi may come from the tail tables
            cdft::Functional::Backends b;
            std::vector<double> diam(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model->hs_diameter(i);
            b.weights = std::make_unique<cdft::FmtWeights>(grid, diam);
            b.tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut);
            if (weight == cdft::TailWeight::kTarazona)
#ifdef CDFT_HAVE_FMSA
                b.tarazona_weights = spec.tarazona_fmsa()
                                         ? cdft::fmsa_tarazona_weight_stencils_1d(grid, taraz_fmsa)
                                         : cdft::tarazona_weight_stencils_1d(grid, diam);
#else
                b.tarazona_weights = cdft::tarazona_weight_stencils_1d(grid, diam);
#endif
            if (weight == cdft::TailWeight::kTarazonaMatrix) {
                b.tarazona_matrix = cdft::matrix_weight_terms_1d(grid, mw, r_cut, mw.has_exp());
                b.wda_ca_gauge = mw.gauge;
            }
#ifdef CDFT_HAVE_FMSA
            if (wda_ca_tables) {
                const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
                if (!fm)
                    throw std::runtime_error("slit: wdaca_tables=1 takes psi from the FINITE-RANK tables, so it "
                                             "needs model=fmsa");
                cdft::make_finite_rank_rung_1d(grid, fm->model(), r_cut, b.wda_tables, b.separable_weights,
                                               b.wda_rho_nodes);
                b.wda_ca_psi_from_tables = true;
            }
#endif
            std::printf("  wdaca: Curtin-Ashcroft, psi from %s, %s weight%s\n",
                        wda_ca_tables ? "the finite-rank tables (compressibility route)" : "the model's f_tail",
                        weight == cdft::TailWeight::kTarazonaMatrix ? "MATRIX"
                        : weight == cdft::TailWeight::kTarazona ? "Tarazona scalar" : "linear",
                        b.wda_ca_gauge.empty() ? "" : ", with the file's antisymmetric gauge");
            Fp = std::make_unique<cdft::Functional>(grid, *model, wall, flavour, std::move(b),
                                                    cdft::Boundary::Kind::kPeriodic, 200.0, rung, weight);
            ca_used = true;
        }
#ifdef CDFT_HAVE_FMSA
        if (fewda2) {
            const auto* fm = dynamic_cast<const cdft::FmsaBulkModel*>(model.get());
            if (!fm) throw std::runtime_error("slit: fewda2=1 needs model=fmsa");
            cdft::Functional::Backends b;
            std::vector<double> diam(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model->hs_diameter(i);
            b.weights = std::make_unique<cdft::FmtWeights>(grid, diam);
            b.tail = std::make_unique<cdft::TailConvolution>(grid, *model, r_cut);
            // K0(rho) = Sum_t lambda_t(rho) m_t, the target wdaexact_n0min's projection fits (closed-form moments)
            auto k0 = cdft::finite_rank_k0_target(fm->model(), r_cut);
            if (!k0) throw std::runtime_error("slit: fewda2=1: the finite-rank tables are not available for this model");
            if (fewda_S_default_R) {
                fewda2_R = diam;
                fewda2_b.assign(static_cast<std::size_t>(ns), 0.0);
            }
            auto setup = std::make_shared<cdft::FeWda2Setup>();
            setup->options.kappa_radius = fewda2_R;
            setup->options.kappa_beta = fewda2_b;
            setup->options.projection.eta_max = getd(kv, "fewda2_eta", 0.6);
            setup->options.projection.degree = static_cast<int>(getd(kv, "fewda2_degree", 0.0));
            setup->options.s_channel = fewda_S != 0;
            setup->options.s_kappa_radius = fewda_S_kappaR;
            setup->k0 = std::move(k0);
            if (fewda_S) {
                setup->core_shape = cdft::finite_rank_core_shape(fm->model());
                if (!setup->core_shape) throw std::runtime_error("slit: fewdaS=1: the model's core shape is not available");
            }
            b.fewda2 = setup;
            Fp = std::make_unique<cdft::Functional>(grid, *model, wall, flavour, std::move(b),
                                                    cdft::Boundary::Kind::kPeriodic, 200.0, rung, weight);
            if (pass == 0) {
                std::printf("  fewda2    kModelWtd2_Pot_dRho_ResMf (feWDA2): kappa R =");
                for (double v : fewda2_R) std::printf(" %.10g", v);
                std::printf(", b =");
                for (double v : fewda2_b) std::printf(" %.10g", v);
                std::printf("; m channel W(d_i); projection eta_max %.3g degree %d, N0 residual %.6e\n",
                            setup->options.projection.eta_max, setup->options.projection.degree,
                            Fp->fewda2()->projection_residual());
                if (fewda_S) {
                    std::printf("  fewdaS    S channel E_S, S = the model's vacuum core shape (planar: the kz axis of mof's "
                                "spectrum), amplitude ");
                    if (fewda_S_kappaR.empty()) std::printf("kappa(s) at the kappa radii (feWDA_S)\n");
                    else {
                        std::printf("kappa(W(L) * rho), L =");
                        for (double v : fewda_S_kappaR) std::printf(" %.10g", v);
                        std::printf(" (feWDA_S[L])\n");
                    }
                }
            }
            finite_used = true;
        }
#endif
        if (!finite_used && !ca_used) {
            Fp = std::make_unique<cdft::Functional>(
                grid, *model, wall, flavour, r_cut,
                cdft::Boundary::Kind::kPeriodic, 200.0, rung, weight, use, 0.7, 0.0, rda, mf_scale);
            if (pass == 0 && has_tstarmf)
                std::printf("  tstarmf: mean-field temperature T_mf = %.10g (tstar %.10g): the non-local term and its "
                            "M subtraction x s = T/T_mf = %.12f%s\n", tstarmf, tstar, mf_scale,
                            mf_scale == 1.0 ? " (s = 1: no knob)" : "");
            if (pass == 0 && !rda.is_default()) {
                if (!rda.reference.empty()) {
                    std::printf("      rda shape: the single-point kernel is read at (");
                    for (double v : rda.reference) std::printf(" %.8g", v);
                    std::printf(" ), NOT at the reservoir\n");
                }
                if (rda.rule != cdft::RdaTarget::kNone)
                    cdft::print_rda_amplitude(Fp->rda_amplitude_report(), ns,
                                              rda.rule == cdft::RdaTarget::kE ? "E" : rda.rule == cdft::RdaTarget::kHalf ? "half" : "span",
                                              rda.form, "");
                if (rda.scale != 1.0) std::printf("      rdascale: uniform amplitude x %.10f\n", rda.scale);
                if (rda.add != 0.0)   std::printf("      rdaadd: uniform + %.10f x u_tail\n", rda.add);
                for (int i = 0; i < ns && !rda.add_pairs.empty(); ++i)
                    for (int j = i; j < ns; ++j)
                        std::printf("      rdaaddvec [%d%d]: + %.10f x u_tail (k = 0 moves by that times M)\n",
                                    i, j, rda.add_pairs[static_cast<std::size_t>(i * ns + j)]);
            }
#ifdef CDFT_HAVE_FMSA
            if (spec.tarazona_fmsa()) Fp->set_tarazona_weights(cdft::fmsa_tarazona_weight_stencils_1d(grid, taraz_fmsa));
#endif
        }
        // INSIDE the loop, unlike `mof`, which builds its functional once.
        // Here every ladder pass REBUILDS `Fp`, so a scale applied once outside
        // would be silently dropped from pass 1 on -- and the run would still
        // print the radius it had stopped using, which is the failure mode this
        // app was just fixed for on the weight's name.
        if (wda_radius > 0.0) {
            // ⭐ THERE IS NO LONGER A "REQUESTED BUT NOT APPLIED" BRANCH HERE, and that is the
            //    point of the split rather than an omission.  wda_radius is positive only for
            //    WeightSpec::Shape::kSphere -- every other shape was refused when the flag was
            //    parsed -- so a radius that reaches this line is a radius that applies.  The old
            //    code had to ask the setter whether its own flag had had any effect, because the
            //    radius was a global override that some weights silently ignored.
            const bool radius_applied = Fp->set_tail_radius_scale(wda_radius);
            if (!radius_applied)
                throw std::logic_error(
                    "slit: the radius reached a weight that cannot honour it. The parser refuses "
                    "that combination, so this is an engine inconsistency, not a user error.");
            if (pass == 0)
                std::printf("      radius: the weight averages over the sphere of "
                            "radius %.4f x d  (0.5 is FMT's own w3, 1.0 the archived "
                            "prototype's w_cor)\n", wda_radius);
        }
        // The cell rungs' REGION (Functional::set_cell_region) -- inside the loop for the same reason.
        if (!cell_region_kind.empty()) {
            double zlo = 0.0, zhi = H;
            if (cell_region_kind == "acc") {                  // what the SMALLEST species can reach
                const double dmin = *std::min_element(d.begin(), d.end());
                zlo = 0.5 * dmin; zhi = H - 0.5 * dmin;
            } else if (cell_region_kind != "W") {
                const std::vector<double> ab = getv(kv, "cellregion", {});
                if (ab.size() != 2 || !(ab[1] > ab[0]))
                    throw std::invalid_argument("slit: cellregion= is W, acc or <zlo>,<zhi>");
                zlo = ab[0]; zhi = ab[1];
            }
            std::vector<char> chi(static_cast<std::size_t>(grid.n()), 0);
            int inside = 0;
            for (int k = 0; k < grid.n(); ++k)
                if (grid.z(k) > zlo && grid.z(k) < zhi) { chi[static_cast<std::size_t>(k)] = 1; ++inside; }
            Fp->set_cell_region(chi);
            if (pass == 0)
                std::printf("      cell region: %s = [%.4f, %.4f], %d cells, V/A = %.6f of the box's %.6f -- the cell "
                            "rung's reference is N over THIS, not over the box\n",
                            cell_region_kind.c_str(), zlo, zhi, inside, inside * dz, grid.length());
        }
        // ⚠ MERGED: main added the finite-rank rung and the radius override
        // above; this branch fixed the SEED.  A seed from in= is the whole point
        // of a continuation run, so only fall back to the bulk profile when
        // there is nothing to continue FROM -- measured before the guard, a
        // seeded run and a cold one both took 2610 iterations because
        // bulk_profile() had overwritten the seed; with it, 22 against 2610.
        // ⭐ THE RESERVOIR, on EVERY run and not only the bulk-only one.
        //
        // beta mu is what DEFINES the ensemble -- every grand-canonical solution
        // is a root of mu_i(N) = mu_res,i -- and until 2026-09-23 no app printed
        // it on an ordinary run: mof never, slit only inside `bulk_only` below,
        // which solves no profile.  A peer auditing whether a converged fixed-N
        // state was the grand-canonical one had to BUILD a calibration to recover
        // a number the functional had held the whole time.  Derived quantities
        // must print their actual values (see the d_BH/T*_eff line above); the
        // reservoir is the one that says which problem was being solved at all.
        for (int i = 0; i < ns; ++i)
            std::printf("      species %d: reservoir beta mu = %+.12f\n", i, Fp->bulk_mu(i));
        if (bulk_only) {
            std::printf("\n  BULK ONLY (no profile solved)\n");
            std::printf("  beta P = %.12f\n", Fp->bulk_pressure());
            // The two k = 0 moments a single-point rung is made of, from the MODEL and at this
            // density -- so a scan of rho gives K0(rho) without solving a profile, which is what
            // lets SINGLE_POINT.md's prediction be written before its data.
            for (int i = 0; i < ns; ++i)
                for (int j = i; j < ns; ++j)
                    std::printf("  tail moment M[%d%d] = %.12f   rda kernel integral K0[%d%d] = %.12f\n",
                                i, j, model->beta_u_tail_integral(i, j), i, j,
                                model->rda_kernel_integral(i, j));
            return 0;
        }
        if (pass == 0 && inp.empty() && !film) rho = Fp->bulk_profile();
        if (evaluate_only) {
            // evaluate=1: the functional at the seed, no solve (the slit counterpart of mof's --tol 1e10 read-back)
            std::printf("\n  EVALUATE ONLY (in=%s, no solve)\n  beta Omega / A = %.12f\n", inp.c_str(), Fp->value(rho));
            return 0;
        }
        s = cdft::solve(*Fp, rho, o);
        if (!s.converged && !s.stalled) break;
        if (finite_used || ca_used) break;   // nothing to retune: no ladder in either
        const cdft::WdaCoverage cov = cdft::wda_coverage(*Fp, rho);
        if (!cov.applies) break;

        if (scouting) {
            // Retune off the SCOUT's profile, then drop the scout ladder: the
            // whole point is that the next build is the only full-cost one.
            cdft::retune_wda_ladder(cov, lad);
            if (wda_ray) cdft::adopt_wda_ray(Fp->wda_composition_report(rho), lad);
            std::printf("  ladder scout (%d nodes): %s\n     -> building the "
                        "real ladder at scale_max %.4g\n",
                        Fp->wda_ladder().kept(), cov.summary().c_str(),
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
            && cdft::adopt_wda_ray(Fp->wda_composition_report(rho), lad);
        if (moved || bent) {
            std::printf("  ladder pass %d: %s\n", pass, cov.summary().c_str());
            if (moved)
                std::printf("     -> %s scale_max %.4g -> %.4g\n",
                            lad.scale_max > was ? "widening" : "tightening",
                            was, lad.scale_max);
            if (bent)
                std::printf("     -> bending the reference PATH onto the "
                            "composition measured at each density\n");
            continue;
        }

        // ── n_down self-convergence ───────────────────────────────────────
        // The ladder's shape has settled; now find out whether its RESOLUTION
        // is enough, by doubling the half that carries the error and watching
        // beta Omega.  This is the only way that number stops being a magic
        // one: it is not derivable from the profile, so it has to be measured.
        if (wda_conv <= 0.0) break;
        // NOT divided by the box length.  `value` already returns beta Omega
        // per unit AREA, which is the number this run reports -- dividing made
        // the tolerance apply to a quantity 16x smaller than the one on screen,
        // so a run asked for 1e-06 stopped at a real step of 1.07e-05.
        const double om = Fp->value(rho);
        if (have_prev) {
            ladder_err = std::fabs(om - omega_prev);
            std::printf("  ladder n_down %d -> %d: betaOmega/A moved %.3e\n",
                        lad.n_down / 2, lad.n_down, ladder_err);
            if (ladder_err <= wda_conv) break;
        }
        if (lad.n_down * 2 > 64) {
            std::printf("  ladder n_down capped at %d without reaching %.1e -- "
                        "the last step still moved %.3e\n",
                        lad.n_down, wda_conv, ladder_err);
            break;
        }
        omega_prev = om;
        have_prev = true;
        lad.n_down *= 2;
    }
    const cdft::Functional& F = *Fp;
    std::printf("\n  solver: %s\n", s.summary().c_str());
    if (!s.converged && !s.stalled) {
        // The one diagnostic that is still worth printing for a failed solve: a delta-weight kernel
        // run that never converges is exactly the case whose argument has walked past the pole
        // (WEIGHTSPEC.md section 8), and it used to exit with nothing said.
        const cdft::Functional::PackingReport pr = F.packing_report(rho);
        if (pr.applies) std::printf("  %s\n", pr.summary().c_str());
        std::cerr << "slit: the solve did not converge -- the numbers below are "
                     "not a solution.\n";
        return 1;
    }

    // ── the identities, reported with the answer ─────────────────────────
    //
    // The free interface has none of the wall's: rho(0+) is not a contact value,
    // there is no reservoir to compare a "mid-slit" against (fixed N sets the
    // state), and Gamma is an excess over a wall that is not there.  Printing
    // them anyway would put three numbers on screen that look like gates and are
    // not -- the LJ-93 runs already show what that costs (`contact = -1.0` is the
    // quantity being inapplicable, not a failure).  So: a different report.
    if (free_interface) {
        const double L = grid.n() * dz;
        std::printf("\n  %s (periodic box %.4f):\n",
                    wall_kind == "sites" ? "periodic site lattice" : "free interface, no external field", L);
        for (int i = 0; i < ns; ++i) {
            double lo = 1e300, hi = -1e300, n_tot = 0.0;
            for (int k = 0; k < grid.n(); ++k) {
                const double r = rho[grid.index(k, i)];
                lo = std::min(lo, r); hi = std::max(hi, r); n_tot += r;
            }
            // The plateaux, not the extrema: read at the box centre (liquid, where
            // the film seed put it) and at the edge (vapour), so a profile that
            // never flattened shows up as centre != max or edge != min.
            const double mid = rho[grid.index(grid.n() / 2, i)];
            const double edge = rho[grid.index(0, i)];
            std::printf("      species %d: centre %.10f (max %.10f), edge %.10f (min %.10f), "
                        "N/A = %.10f, rho_avg/rho_b = %.4f\n", i, mid, hi, edge, lo, n_tot * dz,
                        model->bulk_density(i) > 0.0 ? (n_tot * dz / L) / model->bulk_density(i) : 0.0);
        }
        // Omega alone cannot be compared across runs that differ in rho_b: `s.omega`
        // is F - mu_input.N with mu_input = bulk_mu(rho_b), so changing the expansion
        // point moves it by (Delta mu).N even when the PROFILE does not move at all.
        // beta F / A carries no mu convention, so the surface tension can be assembled
        // outside against the rung's OWN coexisting mu and P:
        //     beta gamma = (beta F/A - mu_coex . N/A + beta P_coex . L) / 2
        double f_over_a = s.omega;
        for (int i = 0; i < ns; ++i) {
            double n_i = 0.0;
            for (int k = 0; k < grid.n(); ++k) n_i += rho[grid.index(k, i)];
            f_over_a += Fp->bulk_mu(i) * n_i * dz;
        }
        std::printf("      beta Omega / A = %.12f  (against the INPUT bulk mu)\n", s.omega);
        std::printf("      beta F / A     = %.12f  (no mu convention)\n", f_over_a);
    } else {
    double contact_sum = 0.0;
    for (int i = 0; i < ns; ++i) contact_sum += contact_density(F, rho, i);
    std::printf("\n  hard-wall contact theorem   sum rho_i(0+) = %.10f\n"
                "                              beta P        = %.10f"
                "   (%+.3e relative)\n",
                contact_sum, F.bulk_pressure(),
                contact_sum / F.bulk_pressure() - 1.0);

    const int k_mid = static_cast<int>(0.5 * H / dz);
    std::printf("\n  mid-slit vs reservoir:\n");
    for (int i = 0; i < ns; ++i)
        std::printf("      species %d: %.10f vs %.10f   (%+.3e relative)\n", i,
                    rho[grid.index(k_mid, i)], model->bulk_density(i),
                    rho[grid.index(k_mid, i)] / model->bulk_density(i) - 1.0);

    // Gibbs adsorption per unit wall area: the excess over a reservoir filling
    // the same accessible volume.
    std::printf("\n  adsorption (excess per unit area):\n");
    for (int i = 0; i < ns; ++i) {
        double n_tot = 0.0;
        int cells = 0;
        for (int k = 0; k < grid.n(); ++k)
            if (F.active(k, i)) { n_tot += rho[grid.index(k, i)]; ++cells; }
        const double accessible = cells * dz;
        std::printf("      species %d: Gamma = %+.10f  (accessible width %.4f)\n",
                    i, n_tot * dz - model->bulk_density(i) * accessible, accessible);
    }

    }

    // Where the WDA blend stopped being local.  Printed whenever the rung has a
    // reference table, including when nothing was clamped -- "0 cells" is the
    // useful report, and a diagnostic that only appears on trouble is one
    // nobody learns to read.
    {
        const cdft::Functional::WdaClampReport wc = F.wda_clamp_report(rho);
        if (wc.applies) {
            std::printf("\n  %s\n", F.wda_ladder().summary().c_str());
            std::printf("  WDA blend  %d of %d cells past the top reference "
                        "node (%.4g); peak rhobar %.4g = %.2f x that node\n",
                        wc.clamped, wc.cells, wc.top_node, wc.max_rhobar,
                        wc.overshoot());
            // WHY the clamp is where it is decides what it means -- and after
            // the backfill loop above, a clamp that SURVIVES is the interesting
            // case: it means no ladder could have covered the peak.
            std::printf("  %s\n", cdft::wda_coverage(F, rho).summary().c_str());
            const cdft::Functional::WdaCompositionReport wcm =
                F.wda_composition_report(rho);
            if (wcm.applies)
                std::printf("  WDA ray    composition drifts %.4f from the "
                            "reservoir ray (%.1f%% of the worst possible) at "
                            "rhobar %.4g; %.4f in the densest cell, %d cells "
                            "counted\n", wcm.max_drift, 100.0 * wcm.saturation(),
                            wcm.at_rhobar, wcm.drift_at_peak, wcm.cells);
        }
        // The cell RDA reads that ladder at one density; say which, and what it rests on.
        const cdft::Functional::CellRdaState ms = F.cell_rda_state(rho);
        if (ms.applies) std::printf("  %s\n", ms.summary().c_str());
    }

    // The box top is a guess made before the solve -- some multiple of rho_b --
    // while what matters is the rhobar the profile actually reaches.  Measure,
    // rebuild once at the right size, re-solve.  Exactly what
    // `retune_wda_ladder` does for the kernel ladder, and for the same reason.
    //
    // Kept OFF the default path only in that it costs a second solve; the
    // report below then tells the truth either way, and a retune that could not
    // be granted says WHY rather than quietly extrapolating.
    const int box_passes = static_cast<int>(getd(kv, "boxpasses", 2));
    for (int bp = 0; bp < (getd(kv, "boxretune", 1.0) != 0.0 ? box_passes : 0); ++bp) {
        const cdft::Functional::TailTableReport t0 = F.tail_table_report(rho);
        // ⚠ Driven by the PATH, not the endpoint.  A retune keyed on the
        // converged profile has a chicken-and-egg failure that was measured:
        // where the retune is needed the first solve stops before the profile
        // grows, the endpoint report reads "outside 0", and the next solve then
        // runs seven times past a box nobody widened.  peak_rhobar_seen() is
        // the maximum over every evaluation the solver made.
        const std::vector<double>& seen = F.peak_rhobar_seen();
        bool path_outside = false;
        if (t0.applies && !seen.empty()) {
            double lo0[8], hi0[8];
            model->tail_table_box(lo0, hi0);
            for (std::size_t i = 0; i < seen.size(); ++i)
                if (seen[i] > hi0[i]) path_outside = true;
        }
        if (!t0.applies || (t0.outside == 0 && !path_outside)) break;
        {
            const double margin = getd(kv, "boxmargin", 1.25);
            std::vector<double> want(t0.peak.size());
            for (std::size_t i = 0; i < want.size(); ++i)
                want[i] = std::max(t0.peak[i],
                                   i < seen.size() ? seen[i] : 0.0) * margin;
            if (model->retune_tail_table(want.data())) {
                double lo2[8], hi2[8];
                model->tail_table_box(lo2, hi2);
                std::printf("\n  tail table RETUNED: %d of %d cells outside at "
                            "the endpoint (peak %.2f x)%s; box top now",
                            t0.outside, t0.cells, t0.overshoot(),
                            path_outside && t0.outside == 0
                                ? ", and the PATH went outside though the "
                                  "endpoint did not" : "");
                for (std::size_t i = 0; i < want.size(); ++i)
                    std::printf(" %.4g", hi2[i]);
                std::printf(", asked for");
                for (double w : want) std::printf(" %.4g", w);
                std::printf("\n");
                rho = F.bulk_profile();
                s = cdft::solve(F, rho, o);
                std::printf("  re-solved: %s after %d iterations, residual "
                            "%.3e, betaOmega/A %.10f\n",
                            s.converged ? "converged" : "DID NOT CONVERGE",
                            s.iterations, s.residual, s.omega);
            } else {
                // Not granted, and the note says which of the three reasons --
                // already covered, cut by the model's own gap, or nothing
                // servable at all.  Never silently.
                std::printf("\n  tail table NOT retuned (%d of %d cells outside, "
                            "peak %.2f x)\n", t0.outside, t0.cells, t0.overshoot());
                break;
            }
        }
    }

    // Same question for the FREE-ENERGY table, which until now had no answer:
    // past its box the spline extrapolates cubically and says nothing.  Printed
    // including "0 cells" for the same reason as above.
    {
        // tablecheck=0: skip the table's accuracy self-check (mof --no-table-check)
        const bool table_check = getd(kv, "tablecheck", 1.0) != 0.0;
        const cdft::Functional::TailTableReport tt = F.tail_table_report(rho, table_check);
        if (tt.applies)
            std::printf("  tail table %d of %d cells outside the interpolation "
                        "box; peak rhobar reaches %.2f x the box edge "
                        "(species %d)\n", tt.outside, tt.cells,
                        tt.overshoot(), tt.worst_species);
        // the line above is kept verbatim (archive parsers read it); the warning is extra
        if (tt.applies) {
            std::printf("  tail eta   the final state queries the table up to eta %.4f", tt.peak_eta);
            if (!table_check)
                std::printf(" (slope check off: tablecheck=0)\n");
            else if (std::isfinite(tt.eta_checked))
                std::printf(" (sampled slope check on this table: lowest failing eta %.4f, the box corner "
                            "by convention when no sample fails; check %.1f s, after the solve)\n",
                            tt.eta_checked, tt.check_seconds);
            else
                std::printf(" (no slope check is defined for this model's table)\n");
        }
        {
            const std::string w = tt.extrapolation_warning(), lw = tt.low_side_note(),
                              aw = tt.accuracy_warning();
            if (!w.empty()) std::printf("  %s\n", w.c_str());
            if (!aw.empty()) std::printf("  %s\n", aw.c_str());
            if (!lw.empty()) std::printf("  %s\n", lw.c_str());
        }
    }
#ifdef CDFT_HAVE_FMSA
    // The one-fluid table's edge is a TOTAL reduced density, so it has no
    // per-species box for the report above; this is its own, over every query
    // of the run.
    if (const auto* of = dynamic_cast<const cdft::FmsaOneFluidBulkModel*>(model.get()))
        std::printf("  one-fluid table  peak rho* asked for %.4f, table top %.4f (%.2f x)%s\n",
                    of->peak_rho_star(), of->table_rho_star_max(),
                    of->peak_rho_star() / of->table_rho_star_max(),
                    of->peak_rho_star() > of->table_rho_star_max()
                        ? "  -- PAST THE TOP: the end cell's cubic was continued" : "");
#endif

#ifdef CDFT_HAVE_MSA_EXACT
    // Report an energy table only if the selected route actually used one.
    // A completed table with "0 nodes" says the box never met the gap; an
    // unused table must not be constructed just to print its report.
    if (msa_exact) {
        const auto report = msa_exact->cached_gap_bridge_report();
        if (report) std::printf("  %s\n", report->summary().c_str());
    }
#endif

    // Cells where the model has NO free energy, and the cliff the rung
    // substitutes there.  Printed including "0 cells" -- and when it is not
    // zero, the converged profile minimises a DIFFERENT functional, so the
    // numbers below are labelled rather than merely accompanied.
    {
        const cdft::Functional::TailGapReport tg = F.tail_gap_report(rho);
        if (tg.applies) {
            std::printf("  %s\n", tg.summary().c_str());
            if (F.tail_gap_hits() > 0)
                std::printf("            (%ld evaluations hit the gap on the way "
                            "here, so the solver was navigating that cliff even "
                            "where the answer is clean)\n", F.tail_gap_hits());
            if (tg.missing > 0)
                std::fprintf(stderr,
                             "slit: %d cells have no model free energy. The "
                             "profile below is a minimum of the rung's BASELINE "
                             "in those cells, not of the requested functional -- "
                             "see cDFT_engine/SPINODAL.md.\n", tg.missing);
        }
    }

    // ...and where those cells sit relative to the model's own two-phase dome.
    // The reservoir cannot answer this: rhobar sweeps from ~0 at a wall up past
    // rho_b and drifts OFF the reservoir's composition ray as it goes, so a
    // stable bulk state says nothing about the cells.
    {
        // An iterative model answers each probe with a solve (model=oz: over 20 min at 1648 cells, against under a
        // minute for the profile itself), so a batch of production runs can turn this report off.
        const int spin_probes = geti(kv, "spinprobes", 4096);
        if (spin_probes > 0) {
            const cdft::Functional::SpinodalReport sp = F.spinodal_report(rho, spin_probes);
            if (sp.applies) std::printf("  %s\n", sp.summary().c_str());
        }
    }

    if (!o.fixed_n.empty()) {
        // mu is now an OUTPUT, not an input.  Reported per species as the
        // active-cell mean of dF/drho -- exactly what project_out_mean left
        // undetermined, and the quantity mu(N) segmentation is read from.
        cdft::Field gg;
        Fp->value_and_gradient(rho, gg);
        // ⚠ N is MEASURED from the converged profile, not echoed from `fixed_n`.
        //
        // Echoing the request was wrong twice over.  For a FREE species there is
        // no request -- the line printed the -1 sentinel as though it were a
        // loading, which is a report of what was asked in place of what happened,
        // the exact defect this app's banners exist to avoid.  And for a HELD one
        // it asserted the constraint instead of checking it: a measured N that
        // differs from the request is `impose_n` having failed, which the old line
        // could not have shown.
        std::printf("\n  fixed N (per unit area):\n");
        const double dv_n = grid.cell_measure();
        for (int i = 0; i < ns; ++i) {
            double acc = 0.0, n_act = 0.0; int m = 0;
            for (int k2 = 0; k2 < grid.n(); ++k2)
                if (Fp->active(k2, i)) {
                    const std::size_t q = grid.index(k2, i);
                    acc += gg[q]; ++m;
                    n_act += rho[q];
                }
            n_act *= dv_n;
            const double req = o.fixed_n[static_cast<std::size_t>(i)];
            std::printf("      species %d: N = %.10f %s, beta mu = %+.10f "
                        "(bulk limit %+.10f)\n", i, n_act,
                        req > 0.0 ? "HELD" : "FREE -- mu is the reservoir's",
                        (m ? acc / m : 0.0) + Fp->bulk_mu(i), Fp->bulk_mu(i));
        }
    }
    std::printf("\n  beta Omega / A = %.12f\n", s.omega);

    // Is this a genuine minimum?  lambda_min > 0 says the converged profile is
    // locally convex -- the assumption behind every convergence statement about
    // these solvers.  lambda_min < 0 means a saddle or a mechanically unstable
    // reservoir, and is the honest explanation for a run that will not settle.
    // An N-dimensional table has no exact Hessian yet (multilinear lambda has
    // cross second derivatives the path's does not), and the engine refuses to
    // give an approximate one.  Saying that beats printing a number that is
    // not this functional's curvature -- which is the accident this codebase
    // already has one recorded instance of.
    // the MATRIX weight counts the same thing (a singular per-cell Jacobian rather than a complex root),
    // and it was not being printed -- a rhobar that is not the weight's is exactly what a wall number
    // would be wrong by
    if (weight == cdft::TailWeight::kTarazona || weight == cdft::TailWeight::kTarazonaMatrix)
        std::printf("  %s weight: %lld cell evaluations with no self-consistent rhobar (clamped)%s\n",
                    weight == cdft::TailWeight::kTarazona ? "Tarazona" : "matrix",
                    F.tarazona_no_root_cells(),
                    F.tarazona_no_root_cells() ? "  <-- rhobar there is NOT the weight's" : "");
    {   // the closed-form kernel's argument against the hard-sphere pole (WEIGHTSPEC.md section 8)
        const cdft::Functional::PackingReport pr = F.packing_report(rho);
        if (pr.applies) std::printf("  %s\n", pr.summary().c_str());
    }
    if (F.wda_exact_report().n0min_mode || F.wda_exact_report().s0_mode)
        std::printf("  wdaexact %s bulk: largest eta(rhobar) / eta_max - 1 = %.3e%s\n",
                    F.wda_exact_report().s0_mode ? "S_cc(0)-exact" : "N0-min", F.wda_exact_projection_excursion(),
                    F.wda_exact_projection_excursion() > 0.0 ? "  <-- the projection EXTRAPOLATED there" : " (inside the fit domain)");
    if (lad.tensor) {
        std::printf("  smallest Hessian eigenvalue = not available for a %s "
                    "blend (see functional.cpp)\n",
                    "tensor");
    } else {
    const double lam = F.min_hessian_eigenvalue(rho);
    std::printf("  smallest Hessian eigenvalue = %+.6e   (%s)\n", lam,
                lam > 0.0 ? "a genuine local minimum"
                          : "NOT a minimum -- saddle or unstable state point");

    // ⚠ The two stability statements are made on DIFFERENT ROUTES, so their
    // disagreement is named rather than left for a reader to spot.
    //
    //   spinodal_indicator = det F(0), from chat(0)  ->  COMPRESSIBILITY
    //   this lambda_min, from FMT + f_tail           ->  ENERGY
    //
    // Measured on the exact-MSA mount at rho_b = 0.20, 0.08: the functional
    // loses stability near eps0 = 0.97 while the indicator still calls every
    // cell stable at 1.10.  Same origin as the 7.4% gap between the two routes'
    // critical temperatures; here they differ in SIGN.  SPINODAL.md 12.17-12.18.
    {
        const cdft::Functional::SpinodalReport sp0 = F.spinodal_report(rho);
        if (sp0.applies && sp0.fold == 0 && sp0.unstable == 0 && lam < 0.0)
            std::fprintf(stderr,
                         "slit: ROUTE DISAGREEMENT -- det F(0) calls all %d "
                         "probed cells stable (compressibility route) while the "
                         "functional's smallest Hessian eigenvalue is %+.6e "
                         "(energy route), so the profile above is not a "
                         "minimum. The indicator is guarding a functional it "
                         "does not share a route with.\n", sp0.probed, lam);
    }
    }

    // ── optional profile dump ────────────────────────────────────────────
    if (!outp.empty()) {
        std::ofstream f(outp);
        if (!f) {
            std::cerr << "slit: cannot write '" << outp << "'\n";
            return 1;
        }
        f << "# slit profile: model=" << mount << " fmt=" << fmt_name
          << " eos=" << spec.eos << " dcf=" << spec.dcf_model
          << " weight=" << shape_name
          << (spec.weight.has_radius() ? " r=" : "")
          << (spec.weight.has_radius() ? std::to_string(spec.weight.sphere_radius_scale) : "")
          << " H=" << H << " dz=" << dz << " rcut=" << r_cut << "\n";
        f << "# z";
        for (int i = 0; i < ns; ++i) f << "  rho_" << i;
        f << "\n";
        f.precision(17);
        for (int k = 0; k < grid.n(); ++k) {
            f << grid.z(k);
            for (int i = 0; i < ns; ++i) f << " " << rho[grid.index(k, i)];
            f << "\n";
        }
        std::printf("\n  profile written to %s\n", outp.c_str());
    }

    return 0;
}
