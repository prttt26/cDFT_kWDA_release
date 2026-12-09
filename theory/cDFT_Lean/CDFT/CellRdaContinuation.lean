import CDFT.CellRdaImplicit

/-! Sufficient continuation and selection in a fixed cell-RDA root bracket.
The parameter region is open. Strict bracket signs and a positive scalar
Jacobian prevent folds and keep the selected C² root within that interval.
No unconditional global root or free-energy-minimum claim is made.
SymPy: sympy/cell_rda_continuation.py. -/

open Filter Set
open scoped Topology
noncomputable section
namespace CDFT

/-- An increasing continuous residual with strict endpoint signs has exactly
one root in the open bracket. SymPy: cell_rda_continuation.py (cubic family). -/
theorem cellRda_unique_bracket_root (g : ℝ → ℝ) (a b : ℝ) (hab : a < b)
    (hc : ContinuousOn g (Icc a b)) (ha : g a < 0) (hb : 0 < g b)
    (hd : ∀ x ∈ Ioo a b, 0 < deriv g x) :
    ∃! x : ℝ, x ∈ Ioo a b ∧ g x = 0 := by
  have hm : StrictMonoOn g (Icc a b) := strictMonoOn_of_deriv_pos (convex_Icc a b) hc
    (by simpa only [interior_Icc] using hd)
  obtain ⟨x, hx, hz⟩ := intermediate_value_Icc hab.le hc ⟨ha.le, hb.le⟩
  have hax : a < x := by
    by_contra h
    have he : x = a := le_antisymm (le_of_not_gt h) hx.1
    rw [he] at hz
    linarith
  have hxb : x < b := by
    by_contra h
    have he : x = b := le_antisymm hx.2 (le_of_not_gt h)
    rw [he] at hz
    linarith
  refine ⟨x, ⟨⟨hax, hxb⟩, hz⟩, ?_⟩
  intro y hy
  exact hm.injOn ⟨hy.1.1.le, hy.1.2.le⟩ hx (hy.2.trans hz.symm)

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The actual scalar root partial equals the derivative of the root slice.
SymPy: cell_rda_continuation.py (residual partial). -/
theorem cellRda_root_partial (G : E × ℝ → ℝ) (p : E) (x : ℝ)
    (hG : DifferentiableAt ℝ G (p, x)) :
    deriv (fun t : ℝ => G (p, t)) x = fderiv ℝ G (p, x) (0, 1) := by
  have hl : HasDerivAt (fun t : ℝ => (p, t)) (0, 1) x :=
    (hasDerivAt_const x p).prodMk (hasDerivAt_id x)
  exact (hG.hasFDerivAt.comp_hasDerivAt x hl).deriv

/-- Local C² roots glue to one branch over an entire open parameter region
when a fixed bracket and positive Jacobian hold throughout. Uniqueness is
within the bracket, not across all real roots.
SymPy: cell_rda_continuation.py (monotone family, fold and escape probes). -/
theorem cellRda_global_c2_branch [CompleteSpace E] (G : E × ℝ → ℝ)
    (U : Set E) (hU : IsOpen U) (a b : ℝ) (hab : a < b)
    (hc : ∀ p ∈ U, ContinuousOn (fun x => G (p, x)) (Icc a b))
    (ha : ∀ p ∈ U, G (p, a) < 0) (hb : ∀ p ∈ U, 0 < G (p, b))
    (hG : ∀ p ∈ U, ∀ x ∈ Ioo a b, ContDiffAt ℝ 2 G (p, x))
    (hg : ∀ p ∈ U, ∀ x ∈ Ioo a b, 0 < fderiv ℝ G (p, x) (0, 1)) :
    ∃ r : E → ℝ,
      (∀ p ∈ U, r p ∈ Ioo a b ∧ G (p, r p) = 0) ∧
      (∀ p ∈ U, ContDiffAt ℝ 2 r p) ∧
      (∀ p ∈ U, ∀ x ∈ Ioo a b, G (p, x) = 0 → x = r p) := by
  classical
  have he (p : E) (hp : p ∈ U) : ∃! x : ℝ, x ∈ Ioo a b ∧ G (p, x) = 0 := by
    apply cellRda_unique_bracket_root _ a b hab (hc p hp) (ha p hp) (hb p hp)
    intro x hx
    rw [cellRda_root_partial G p x ((hG p hp x hx).differentiableAt (by norm_num))]
    exact hg p hp x hx
  choose f hf using fun p : U => he p p.property
  let r : E → ℝ := fun p => if hp : p ∈ U then f ⟨p, hp⟩ else a
  have hr (p : E) (hp : p ∈ U) : r p ∈ Ioo a b ∧ G (p, r p) = 0 := by
    simpa only [r, dif_pos hp] using (hf ⟨p, hp⟩).1
  have hu (p : E) (hp : p ∈ U) (x : ℝ) (hx : x ∈ Ioo a b) (hz : G (p, x) = 0) : x = r p := by
    simpa only [r, dif_pos hp] using (hf ⟨p, hp⟩).2 x ⟨hx, hz⟩
  refine ⟨r, hr, ?_, hu⟩
  intro p hp
  obtain ⟨l, hlp, hl, heq, _⟩ := cellRda_local_c2_root G p (r p)
    (hG p hp (r p) (hr p hp).1) (hr p hp).2 (ne_of_gt (hg p hp (r p) (hr p hp).1))
  have hli : ∀ᶠ q in 𝓝 p, l q ∈ Ioo a b := by
    apply hl.continuousAt.tendsto.eventually
    rw [hlp]
    exact Ioo_mem_nhds (hr p hp).1.1 (hr p hp).1.2
  apply hl.congr_of_eventuallyEq
  filter_upwards [hU.mem_nhds hp, hli, heq] with q hq hi hz
  exact (hu q hq (l q) hi hz).symm

/-- Actual root sensitivity follows from differentiating the neighborhood
root identity. SymPy: cell_rda_continuation.py (implicit sensitivity). -/
theorem cellRda_branch_sensitivity (G : E × ℝ → ℝ) (r : E → ℝ) (U : Set E)
    (hU : IsOpen U) (p v : E) (hp : p ∈ U)
    (hG : DifferentiableAt ℝ G (p, r p)) (hr : DifferentiableAt ℝ r p)
    (hz : ∀ q ∈ U, G (q, r q) = 0) (hg : fderiv ℝ G (p, r p) (0, 1) ≠ 0) :
    fderiv ℝ r p v = -fderiv ℝ G (p, r p) (v, 0) / fderiv ℝ G (p, r p) (0, 1) := by
  have he : (fun q => G (q, r q)) =ᶠ[𝓝 p] (fun _ => 0) := by
    filter_upwards [hU.mem_nhds hp] with q hq
    exact hz q hq
  have hh := cellRda_local_root_first_equation G r p v hG hr he
  have hs : (v, fderiv ℝ r p v) = (v, (0 : ℝ)) + (fderiv ℝ r p v) • ((0 : E), (1 : ℝ)) := by
    ext <;> simp
  rw [hs, map_add, map_smul] at hh
  apply (eq_div_iff hg).mpr
  simpa only [smul_eq_mul] using (eq_neg_of_add_eq_zero_right hh)

/-- Actual derivative along a differentiable parameter path on the selected
branch. SymPy: cell_rda_continuation.py (implicit sensitivity). -/
theorem cellRda_branch_path_derivative (G : E × ℝ → ℝ) (r : E → ℝ)
    (U : Set E) (hU : IsOpen U) (p : ℝ → E) (t : ℝ) (v : E)
    (hpt : p t ∈ U) (hp : HasDerivAt p v t)
    (hG : DifferentiableAt ℝ G (p t, r (p t))) (hr : DifferentiableAt ℝ r (p t))
    (hz : ∀ q ∈ U, G (q, r q) = 0)
    (hg : fderiv ℝ G (p t, r (p t)) (0, 1) ≠ 0) :
    HasDerivAt (r ∘ p)
      (-fderiv ℝ G (p t, r (p t)) (v, 0) / fderiv ℝ G (p t, r (p t)) (0, 1)) t := by
  apply (hr.hasFDerivAt.comp_hasDerivAt t hp).congr_deriv
  exact cellRda_branch_sensitivity G r U hU (p t) v hpt hG hr hz hg

/-- Any exact root track staying in the certified bracket converges to the
selected branch at an interior parameter endpoint, even without assuming
continuity of that track. SymPy: cell_rda_continuation.py (regular branch). -/
theorem cellRda_branch_path_limit {T : Type*} (l : Filter T)
    (G : E × ℝ → ℝ) (r : E → ℝ) (U : Set E) (hU : IsOpen U)
    (a b : ℝ) (p : T → E) (s : T → ℝ) (p0 : E) (hp0 : p0 ∈ U)
    (hp : Tendsto p l (𝓝 p0)) (hr : ContDiffAt ℝ 2 r p0)
    (hu : ∀ q ∈ U, ∀ x ∈ Ioo a b, G (q, x) = 0 → x = r q)
    (hs : ∀ᶠ t in l, s t ∈ Ioo a b ∧ G (p t, s t) = 0) :
    Tendsto s l (𝓝 (r p0)) := by
  have he : (fun t => r (p t)) =ᶠ[l] s := by
    filter_upwards [hp.eventually (hU.mem_nhds hp0), hs] with t ht hz
    exact (hu (p t) ht (s t) hz.1 hz.2).symm
  exact Filter.Tendsto.congr' he (hr.continuousAt.tendsto.comp hp)

/-- A positive Jacobian lower bound controls sensitivity; no such bound
follows merely from pointwise nonzero Jacobians.
SymPy: cell_rda_continuation.py (implicit sensitivity and escape). -/
theorem cellRda_sensitivity_bound (d gp gx eta : ℝ) (he : d * gx = -gp)
    (heta : 0 < eta) (hg : eta ≤ gx) : |d| ≤ |gp| / eta := by
  have hx : 0 < gx := lt_of_lt_of_le heta hg
  have hh := congrArg abs he
  rw [abs_mul, abs_of_pos hx, abs_neg] at hh
  apply (le_div_iff₀ heta).mpr
  nlinarith [abs_nonneg d]

/-- Certified monotonicity converts a residual bound into a root error bound.
Both test point and exact root must lie within the same certified bracket.
SymPy: cell_rda_continuation.py (exact cubic residual factor). -/
theorem cellRda_root_residual_error (g : ℝ → ℝ) (a b eta x r : ℝ)
    (heta : 0 < eta) (hc : ContinuousOn g (Icc a b))
    (hd : DifferentiableOn ℝ g (Ioo a b)) (hg : ∀ y ∈ Ioo a b, eta ≤ deriv g y)
    (hx : x ∈ Icc a b) (hr : r ∈ Icc a b) (hz : g r = 0) :
    |x - r| ≤ |g x| / eta := by
  have hm := (convex_Icc a b).mul_sub_le_image_sub_of_le_deriv hc
    (by simpa only [interior_Icc] using hd) (by simpa only [interior_Icc] using hg)
  apply (le_div_iff₀ heta).mpr
  rcases le_total r x with h | h
  · have he := hm r hr x hx h
    rw [hz] at he
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    nlinarith [le_abs_self (g x)]
  · have he := hm x hx r hr h
    rw [hz] at he
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    nlinarith [neg_le_abs (g x)]

/-- Actual derivative of the finite-table scalar residual. The algebraic
identity holds for all N; physical use also requires N!=0.
SymPy: cell_rda_continuation.py (residual partial). -/
theorem cellRda_residual_hasDerivAt {μ : Type*} [Fintype μ]
    (V N : ℝ) (q : μ → ℝ → ℝ) (P : μ → ℝ) (x : ℝ)
    (hq : ∀ m, DifferentiableAt ℝ (q m) x) :
    HasDerivAt (fun t => cellRdaRootResidual V q ((N, P), t))
      (1 - (∑ m, deriv (q m) x * P m) / N) x := by
  exact ((hasDerivAt_id x).sub_const (N / V)).sub
    ((HasDerivAt.fun_sum (fun m _ => (hq m).hasDerivAt.mul_const (P m))).div_const N)

/-- Relate the computable scalar residual derivative to the actual root
partial used by the implicit function theorem.
SymPy: cell_rda_continuation.py (residual partial). -/
theorem cellRda_residual_root_partial {μ : Type*} [Fintype μ]
    (V : ℝ) (q : μ → ℝ → ℝ) (p : ℝ × (μ → ℝ)) (x : ℝ)
    (hq : ∀ m, ContDiffAt ℝ 2 (q m) x) (hn : p.1 ≠ 0) :
    fderiv ℝ (cellRdaRootResidual V q) (p, x) (0, 1) =
      1 - (∑ m, deriv (q m) x * p.2 m) / p.1 := by
  rw [← cellRda_root_partial _ p x ((cellRda_residual_contDiffAt V q p x hq hn).differentiableAt (by norm_num))]
  exact (cellRda_residual_hasDerivAt V p.1 q p.2 x
    (fun m => (hq m).differentiableAt (by norm_num))).deriv

/-- Concrete cell-RDA continuation criterion: blends are C² on the bracket,
mass never vanishes, endpoint signs hold, and sum(q'_m Phi_m)/N<1.
The selected root is unique only in that bracket; physical stability is separate.
SymPy: cell_rda_continuation.py (finite residual and bracket). -/
theorem cellRda_global_regular_branch {μ : Type*} [Fintype μ]
    (V : ℝ) (q : μ → ℝ → ℝ) (U : Set (ℝ × (μ → ℝ))) (hU : IsOpen U)
    (a b : ℝ) (hab : a < b) (hn : ∀ p ∈ U, p.1 ≠ 0)
    (hq : ∀ m, ∀ x ∈ Icc a b, ContDiffAt ℝ 2 (q m) x)
    (ha : ∀ p ∈ U, cellRdaRootResidual V q (p, a) < 0)
    (hb : ∀ p ∈ U, 0 < cellRdaRootResidual V q (p, b))
    (hg : ∀ p ∈ U, ∀ x ∈ Ioo a b, (∑ m, deriv (q m) x * p.2 m) / p.1 < 1) :
    ∃ r : (ℝ × (μ → ℝ)) → ℝ,
      (∀ p ∈ U, r p ∈ Ioo a b ∧ cellRdaRootResidual V q (p, r p) = 0) ∧
      (∀ p ∈ U, ContDiffAt ℝ 2 r p) ∧
      (∀ p ∈ U, ∀ x ∈ Ioo a b, cellRdaRootResidual V q (p, x) = 0 → x = r p) := by
  apply cellRda_global_c2_branch (cellRdaRootResidual V q) U hU a b hab
  · intro p hp x hx
    have hG := cellRda_residual_contDiffAt V q p x (fun m => hq m x hx) (hn p hp)
    exact (hG.continuousAt.comp (continuous_const.prodMk continuous_id).continuousAt).continuousWithinAt
  · exact ha
  · exact hb
  · intro p hp x hx
    exact cellRda_residual_contDiffAt V q p x (fun m => hq m x ⟨hx.1.le, hx.2.le⟩) (hn p hp)
  · intro p hp x hx
    rw [cellRda_residual_root_partial V q p x (fun m => hq m x ⟨hx.1.le, hx.2.le⟩) (hn p hp)]
    linarith [hg p hp x hx]

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
/-- A nonnegative lower bracket selects a positive density; it does not
assert free-energy stability. SymPy: cell_rda_continuation.py (positive cubic root). -/
theorem cellRda_positive_bracket_selection (a b x : ℝ) (ha : 0 ≤ a) (hx : x ∈ Ioo a b) :
    0 < x := lt_of_le_of_lt ha hx.1

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
/-- At a fold there can be two roots on one side and no real root on the
other. SymPy: cell_rda_continuation.py (fold). -/
theorem cellRda_fold_counterexample :
    ((1 : ℝ) ^ 2 - 1 = 0 ∧ (-1 : ℝ) ^ 2 - 1 = 0) ∧ ¬ ∃ x : ℝ, x ^ 2 + 1 = 0 := by
  constructor
  · norm_num
  · rintro ⟨x, hx⟩
    nlinarith [sq_nonneg x]

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
/-- Every compact root bound can fail for p*x-1 despite a positive scalar
Jacobian at every p>0. SymPy: cell_rda_continuation.py (escape). -/
theorem cellRda_escape_counterexample (B : ℝ) (hB : 0 ≤ B) :
    ∃ p x : ℝ, 0 < p ∧ p ≤ 1 ∧ B < x ∧ p * x - 1 = 0 ∧
      HasDerivAt (fun y : ℝ => p * y - 1) p x := by
  have hb : 0 < B + 1 := by linarith
  refine ⟨1 / (B + 1), B + 1, by positivity, (div_le_one hb).mpr (by linarith), by linarith, ?_, ?_⟩
  · field_simp
    norm_num
  · simpa using ((hasDerivAt_id (B + 1)).const_mul (1 / (B + 1))).sub_const 1

end CDFT
