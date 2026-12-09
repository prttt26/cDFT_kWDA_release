import CDFT.WdaWallAdsorptionCubic
import Mathlib.Analysis.Convex.Function
import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts

/-! Overlap of two planar walls in fixed-reservoir cubic adsorption. -/

namespace CDFT

open Filter MeasureTheory Set
open scoped Interval Topology

/-- The available translation length of a labelled triangle in a slit.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_translation_length (a b c x y z H : ℝ) :
    volume.real (Ioo (a - x) (H - a - x) ∩
      (Ioo (b - y) (H - b - y) ∩ Ioo (c - z) (H - c - z))) =
      max (H - (max (a + x) (max (b + y) (c + z)) +
        max (a - x) (max (b - y) (c - z)))) 0 := by
  have h : (Ioo (a - x) (H - a - x) ∩
      (Ioo (b - y) (H - b - y) ∩ Ioo (c - z) (H - c - z))) =
      Ioo (max (a - x) (max (b - y) (c - z)))
        (H - max (a + x) (max (b + y) (c + z))) := by
    ext t
    simp only [mem_inter_iff, mem_Ioo, lt_sub_iff_add_lt, add_max, max_lt_iff,
      add_comm, add_left_comm]
    tauto
  rw [h, measureReal_def, Real.volume_Ioo, ENNReal.toReal_ofReal']
  congr 1
  ring

/-- Subtracting the mean single-site width separates clipping from the
sum of the two isolated-wall lengths. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_clipping (H clearance twiceMean : ℝ) :
    max (H - clearance) 0 - (H - twiceMean) =
      twiceMean - clearance + max (clearance - H) 0 := by
  rcases le_total clearance H with h | h
  · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h)]
    ring
  · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]
    ring

/-- Clipping can fall by at most the change in width, and only if the
triangle was initially clipped. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_clipping_drop {D l u : ℝ} (h : l ≤ u) :
    max (D - l) 0 - max (D - u) 0 ≤ if l < D then u - l else 0 := by
  by_cases hd : l < D
  · rw [if_pos hd, max_eq_left (sub_nonneg.mpr hd.le)]
    linarith only [le_max_left (D - u) (0 : ℝ)]
  · have hdl : D ≤ l := le_of_not_gt hd
    rw [if_neg hd, max_eq_right (sub_nonpos.mpr hdl),
      max_eq_right (sub_nonpos.mpr (hdl.trans h))]
    norm_num

/-- A common support radius on the three bonds bounds the clearance
needed by the translated triangle. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_triangle_clearance {a b c x y z A R : ℝ}
    (ha : a ≤ A) (hb : b ≤ A) (hc : c ≤ A) (hR : 0 ≤ R)
    (hxy : |x - y| ≤ R) (hxz : |x - z| ≤ R) (hyz : |y - z| ≤ R) :
    max (a + x) (max (b + y) (c + z)) + max (a - x) (max (b - y) (c - z)) ≤
      2 * A + R := by
  have h := abs_le.mp hxy
  have h' := abs_le.mp hxz
  have h'' := abs_le.mp hyz
  simp only [sub_eq_add_neg, add_max, ← max_add_add_right, max_le_iff]
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;>
    linarith only [ha, hb, hc, hR, h.1, h.2, h'.1, h'.2, h''.1, h''.2]

/-- Every nonzero triangle clipping defect is accounted for by at least
one side's clipping length. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_triangle_clip_bound {a b c x y z H : ℝ}
    (ha : 2 * a ≤ H) (hb : 2 * b ≤ H) (hc : 2 * c ≤ H) :
    max (max (a + x) (max (b + y) (c + z)) +
      max (a - x) (max (b - y) (c - z)) - H) 0 ≤
      max (a + b + |x - y| - H) 0 + max (a + c + |x - z| - H) 0 +
        max (b + c + |y - z| - H) 0 := by
  let p := max (a + b + |x - y| - H) 0
  let q := max (a + c + |x - z| - H) 0
  let r := max (b + c + |y - z| - H) 0
  have hp : a + b + |x - y| - H ≤ p := le_max_left _ _
  have hq : a + c + |x - z| - H ≤ q := le_max_left _ _
  have hr : b + c + |y - z| - H ≤ r := le_max_left _ _
  have hp0 : 0 ≤ p := le_max_right _ _
  have hq0 : 0 ≤ q := le_max_right _ _
  have hr0 : 0 ≤ r := le_max_right _ _
  change _ ≤ p + q + r
  apply max_le _ (by positivity)
  rw [sub_le_iff_le_add]
  simp only [sub_eq_add_neg, add_max, ← max_add_add_right, max_le_iff]
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;>
    linarith only [ha, hb, hc, hp, hq, hr, hp0, hq0, hr0,
      le_abs_self (x-y), neg_le_abs (x-y), le_abs_self (x-z), neg_le_abs (x-z),
      le_abs_self (y-z), neg_le_abs (y-z)]

/-- The two radial Jacobians cancel the radius in the pair clipping
average after normalization and the direct triangle factor of one half.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_triangle_radial_clip_factor {r q s d : ℝ} (hr : 0 < r) :
    (4 * Real.pi * r^2) * ((r - d)^2 / (2 * r)) *
      (2 * Real.pi * q * s / r) / (2 * Real.pi^2) = 2 * (r - d)^2 * q * s := by
  field_simp [hr.ne', Real.pi_ne_zero]
  ring

/-- Only the mutual chain product is left when the isolated-wall terms
fit inside the slit. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_chain_cross (l r u : ℝ) :
    (3 * (l + r) ^ 2 / 2 - u * (l + r)) -
      (3 * l ^ 2 / 2 - u * l) - (3 * r ^ 2 / 2 - u * r) = 3 * l * r := by
  ring

/-- Truncating a nonpositive isolated-wall chain density cannot lower
the finite-slit correction. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_truncated_chain {m u : ℝ} (hm : 0 ≤ m) (hu : 3 * m / 2 ≤ u) :
    3 * m ^ 2 / 2 - u * m ≤ 0 := by
  have h := mul_nonpos_of_nonneg_of_nonpos hm (sub_nonpos.mpr hu)
  linarith only [h, show m * (3 * m / 2 - u) = 3 * m ^ 2 / 2 - u * m by ring]

/-- Combining the moving chain endpoint with the two discarded tails
gives a nonpositive boundary term. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_chain_boundary_nonpos {mₐ mᵦ u : ℝ}
    (hmᵦ : 0 ≤ mᵦ) (h : 3 * (mₐ + mᵦ) ≤ 2 * u) :
    3 * mₐ * mᵦ + 2 * (3 * mᵦ ^ 2 / 2 - u * mᵦ) ≤ 0 := by
  calc
    _ = mᵦ * (3 * (mₐ + mᵦ) - 2 * u) := by ring
    _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hmᵦ (sub_nonpos.mpr h)

/-- The field at a pure-component wall is half the bulk field.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_pure_chain_boundary_nonpos {mₐ mᵦ : ℝ}
    (hmᵦ : 0 ≤ mᵦ) (h : 3 * mᵦ ≤ mₐ) :
    3 * mₐ * mᵦ + 2 * (3 * mᵦ ^ 2 / 2 - (2 * mₐ) * mᵦ) ≤ 0 :=
  wdaWallSlit_chain_boundary_nonpos hmᵦ (by linarith)

/-- The decreasing negative term of a factored two-exponential shell
cannot reverse a positive sign as distance increases. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_shell_sign {a b k x y : ℝ} (hb : b ≤ 0) (hk : 0 ≤ k)
    (hxy : x ≤ y) (h : 0 < a + b * Real.exp (-k * x)) :
    0 < a + b * Real.exp (-k * y) := by
  have he := Real.exp_le_exp.mpr (mul_le_mul_of_nonpos_left hxy (neg_nonpos.mpr hk))
  exact h.trans_le (add_le_add_right (mul_le_mul_of_nonpos_left he hb) a)

/-- A positive shell exponent yields a Mayer function bounded by the
exponent times its exponential. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_exp_envelope (x : ℝ) : Real.exp x - 1 ≤ x * Real.exp x := by
  have h := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-x)) (Real.exp_nonneg x)
  rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h
  linarith only [h, show (-x + 1) * Real.exp x = Real.exp x - x * Real.exp x by ring]

/-- An exponential decay rate of the positive Yukawa numerator also
bounds the logarithmic slope of its Mayer radial weight.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_radial_decay {Y : ℝ → ℝ} {r Y' k : ℝ}
    (hr : 0 < r) (hk : 0 ≤ k) (hY : HasDerivAt Y Y' r)
    (hdec : Y' ≤ -k * Y r) :
    ∃ w', HasDerivAt (fun z ↦ z * (Real.exp (Y z / z) - 1)) w' r ∧
      w' ≤ -k * (r * (Real.exp (Y r / r) - 1)) := by
  have hx : HasDerivAt (fun z : ℝ ↦ z) 1 r := hasDerivAt_id r
  have hd := hx.mul ((hY.div hx hr.ne').exp.sub_const 1)
  let E := Real.exp (Y r / r)
  have hE : 0 ≤ E := (Real.exp_pos _).le
  have hweight : r * (E - 1) ≤ Y r * E := by
    calc
      _ ≤ r * (Y r / r * E) :=
        mul_le_mul_of_nonneg_left (wdaWallSlit_exp_envelope _) hr.le
      _ = _ := by rw [← mul_assoc, mul_div_cancel₀ _ hr.ne']
  refine ⟨(E - 1) + E * (Y' - Y r / r), ?_, ?_⟩
  · have hcoef : 1 * (E - 1) + r * (E * ((Y' * r - Y r * 1) / r ^ 2)) =
        (E - 1) + E * (Y' - Y r / r) := by
      field_simp
    rw [← hcoef]
    exact hd
  calc
    _ ≤ E * Y' := by
      linarith only [wdaWallSlit_exp_envelope (Y r / r),
        show E * (Y' - Y r / r) = E * Y' - Y r / r * E by ring]
    _ ≤ -k * (Y r * E) := by
      rw [← mul_assoc, mul_comm E]
      exact mul_le_mul_of_nonneg_right hdec hE
    _ ≤ _ := mul_le_mul_of_nonpos_left hweight (neg_nonpos.mpr hk)

/-- Integrating the negative radial slope against the distance from the
wall bounds the first moment by the tail mass. The boundary uses the
one-sided value of the radial weight at cutoff. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_integrated_radial_decay {w w' : ℝ → ℝ} {t R k : ℝ} (ht : t ≤ R)
    (hw : ContinuousOn w [[t, R]]) (hw' : ContinuousOn w' [[t, R]])
    (hder : ∀ r ∈ Ioo t R, HasDerivAt w (w' r) r)
    (hslope : ∀ r ∈ Ioo t R, w' r ≤ -k * w r) (hR : 0 ≤ w R) :
    k * (∫ r in t..R, (r - t) * w r) ≤ ∫ r in t..R, w r := by
  have hcont : Continuous (fun r : ℝ ↦ r - t) := continuous_id.sub continuous_const
  have hparts := intervalIntegral.integral_mul_deriv_eq_deriv_mul_of_hasDerivAt
    (a := t) (b := R) (u := fun r ↦ r - t) (u' := fun _ ↦ 1) (v := w) (v' := w')
    hcont.continuousOn hw (fun r _ ↦ (hasDerivAt_id r).sub_const t)
    (by simpa only [min_eq_left ht, max_eq_right ht] using hder)
    continuous_const.continuousOn.intervalIntegrable hw'.intervalIntegrable
  simp only [sub_self, zero_mul, sub_zero, one_mul] at hparts
  have hl : ContinuousOn (fun r ↦ (r - t) * w' r) [[t, R]] := hcont.continuousOn.mul hw'
  have hu : ContinuousOn (fun r ↦ -k * ((r - t) * w r)) [[t, R]] :=
    continuous_const.continuousOn.mul (hcont.continuousOn.mul hw)
  have hlI : IntervalIntegrable (fun r ↦ (r - t) * w' r) volume t R := hl.intervalIntegrable
  have huI : IntervalIntegrable (fun r ↦ -k * ((r - t) * w r)) volume t R := hu.intervalIntegrable
  have hm := intervalIntegral.integral_mono_on_of_le_Ioo ht hlI huI
    (fun r hr ↦ calc
      (r - t) * w' r ≤ (r - t) * (-k * w r) :=
        mul_le_mul_of_nonneg_left (hslope r hr) (sub_nonneg.mpr hr.1.le)
      _ = _ := by ring)
  rw [intervalIntegral.integral_const_mul] at hm
  linarith only [hparts, hm, mul_nonneg (sub_nonneg.mpr ht) hR]

/-- The concave part of the missing pair field stays positive between
positive endpoints. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_positive_concave {f : ℝ → ℝ} {c x : ℝ} (hc : 0 < c)
    (hx : x ∈ Icc 0 c) (hconc : ConcaveOn ℝ (Icc 0 c) f)
    (h0 : 0 < f 0) (h1 : 0 < f c) : 0 < f x := by
  let t := x / c
  have ht : 0 ≤ t := div_nonneg hx.1 hc.le
  have ht' : t ≤ 1 := (div_le_one hc).mpr hx.2
  have h := hconc.2 (show (0 : ℝ) ∈ Icc 0 c from ⟨le_rfl, hc.le⟩)
    (show c ∈ Icc 0 c from ⟨hc.le, le_rfl⟩) (sub_nonneg.mpr ht') ht
    (show 1 - t + t = 1 by ring)
  have htc : t * c = x := div_mul_cancel₀ _ hc.ne'
  simp only [smul_eq_mul, mul_zero, zero_add, htc] at h
  have hm₀ := mul_nonneg (sub_nonneg.mpr ht') h0.le
  have hm₁ := mul_nonneg ht h1.le
  rcases eq_or_lt_of_le ht with hzero | hpos
  · rw [← hzero] at h
    simpa using h0.trans_le (by simpa using h : f 0 ≤ f x)
  · exact (add_pos_of_nonneg_of_pos hm₀ (mul_pos hpos h1)).trans_le h

/-- A surviving overlap of two positive missing fields has strictly
positive integral. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_positive_overlap {f g : ℝ → ℝ} {R d : ℝ}
    (hd : R ≤ d) (hwidth : d < 2 * R)
    (hf : ∀ x ∈ Ioo 0 R, 0 < f x) (hg : ∀ x ∈ Ioo 0 R, 0 < g x)
    (hI : IntegrableOn (fun s ↦ f s * g (d - s)) (Ioo (d - R) R)) :
    0 < ∫ s in Ioo (d - R) R, f s * g (d - s) := by
  have hp : ∀ x ∈ Ioo (d - R) R, 0 < f x * g (d - x) := by
    intro x hx
    exact mul_pos (hf x ⟨by linarith [hx.1], hx.2⟩)
      (hg (d - x) ⟨by linarith [hx.2], by linarith [hx.1]⟩)
  have hn : 0 ≤ᵐ[volume.restrict (Ioo (d - R) R)] fun s ↦ f s * g (d - s) := by
    change ∀ᵐ s : ℝ ∂volume.restrict (Ioo (d - R) R), 0 ≤ f s * g (d - s)
    rw [ae_restrict_iff' measurableSet_Ioo]
    exact Filter.Eventually.of_forall fun x hx ↦ (hp x hx).le
  rw [integral_pos_iff_support_of_nonneg_ae hn hI]
  have hsub : Ioo (d - R) R ⊆ Function.support (fun s ↦ f s * g (d - s)) :=
    fun x hx ↦ (hp x hx).ne'
  refine lt_of_lt_of_le ?_ (measure_mono hsub)
  rw [Measure.restrict_apply measurableSet_Ioo, inter_self, Real.volume_Ioo, ENNReal.ofReal_pos]
  linarith

/-- A wider separation decreases the overlap once all its arguments lie
on the decreasing part of the missing fields. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_overlap_antitone {f g : ℝ → ℝ} {R c d e : ℝ}
    (hd : R + c ≤ d) (hde : d ≤ e) (hf : ∀ z ∈ Ioo c R, 0 ≤ f z)
    (hg : AntitoneOn g (Ici c))
    (hI₁ : IntegrableOn (fun s ↦ f s * g (d - s)) (Ioo c R))
    (hI₂ : IntegrableOn (fun s ↦ f s * g (e - s)) (Ioo c R)) :
    (∫ s in Ioo c R, f s * g (e - s)) ≤ ∫ s in Ioo c R, f s * g (d - s) := by
  refine setIntegral_mono_on hI₂ hI₁ measurableSet_Ioo fun s hs ↦ ?_
  have hd' : d - s ∈ Ici c := by
    change c ≤ d - s
    linarith [hs.2]
  have he' : e - s ∈ Ici c := le_trans hd' (sub_le_sub_right hde s)
  exact mul_le_mul_of_nonneg_left (hg hd' he' (sub_le_sub_right hde s)) (hf s hs)

/-- Pairing radial points reflected about the middle of a decreasing tail
bounds its first moment by the midpoint times its mass.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_reflected_tail_moment {t R x w₁ w₂ : ℝ}
    (hx : x ≤ (t + R) / 2) (hw : w₂ ≤ w₁) :
    (x - t) * w₁ + (R - x) * w₂ ≤ (R - t) * (w₁ + w₂) / 2 := by
  have h := mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hw)
  nlinarith only [h]

/-- A logarithmic drop on the far tail dominates growth near the wall.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_overlap_slope {f g f' g' a b : ℝ}
    (hf : 0 < f) (hg : 0 < g) (hd : a < b)
    (ha : f' ≤ a * f) (hb : g' ≤ -b * g) : f' * g + f * g' < 0 := by
  calc
    _ ≤ (a * f) * g + f * (-b * g) :=
      add_le_add (mul_le_mul_of_nonneg_right ha hg.le) (mul_le_mul_of_nonneg_left hb hf.le)
    _ = (a - b) * (f * g) := by ring
    _ < 0 := mul_neg_of_neg_of_pos (sub_neg.mpr hd) (mul_pos hf hg)

/-- Raising a decreasing coefficient at an old zero moves the new zero
to the right. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_zero_order {g : ℝ → ℝ} {x y : ℝ} (hx : 0 ≤ x)
    (hy : 0 ≤ y) (hanti : StrictAntiOn g (Ici 0)) (hzero : g y = 0) :
    (x ≤ y ↔ 0 ≤ g x) ∧ (x < y ↔ 0 < g x) := by
  have hx' : x ∈ Ici (0 : ℝ) := hx
  have hy' : y ∈ Ici (0 : ℝ) := hy
  constructor
  · constructor
    · intro h
      rw [← hzero]
      exact hanti.antitoneOn hx' hy' h
    · intro h
      by_contra! hn
      have hneg := hanti hy' hx' hn
      rw [hzero] at hneg
      exact (not_lt_of_ge h) hneg
  · constructor
    · intro h
      rw [← hzero]
      exact hanti hx' hy' h
    · intro h
      by_contra! hn
      have hle := hanti.antitoneOn hy' hx' hn
      rw [hzero] at hle
      exact (not_lt_of_ge hle) h

/-- Uniform coefficient brackets keep the wide-slit cubic crossover
inside the isolated-wall composition bracket. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_certified_odds {c₀ c₁ c₂ c₃ : ℝ}
    (h₀ : c₀ ∈ Icc (94267 / 10 ^ 6) (95169 / 10 ^ 6))
    (h₁ : c₁ ∈ Icc (-312939 / 10 ^ 6) (-309284 / 10 ^ 6))
    (h₂ : c₂ ∈ Icc (-1437314 / 10 ^ 6) (-1432397 / 10 ^ 6))
    (h₃ : c₃ ∈ Icc (-1152783 / 10 ^ 6) (-1150656 / 10 ^ 6)) :
    ∃! t, t ∈ Ioo (7 / 43 : ℝ) (71 / 429) ∧
      wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ t = 0 := by
  have hl : 0 < wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ (7 / 43) := by
    unfold wdaWallAdsorption_oddsPolynomial
    linarith only [h₀.1, h₁.1, h₂.1, h₃.1]
  have hu : wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ (71 / 429) < 0 := by
    unfold wdaWallAdsorption_oddsPolynomial
    linarith only [h₀.2, h₁.2, h₂.2, h₃.2]
  obtain ⟨t, ht, hz, hsign⟩ := wdaWallAdsorption_unique_cubic_zero
    (by linarith only [h₁.2]) (by linarith only [h₂.2]) (by linarith only [h₃.2])
    (by norm_num : (0 : ℝ) ≤ 7 / 43) (by norm_num) hl hu
  refine ⟨t, ⟨ht, hz⟩, fun s hs ↦ ?_⟩
  have hs0 : (0 : ℝ) ≤ s := (by norm_num : (0 : ℝ) ≤ 7 / 43).trans hs.1.1.le
  exact ((hsign s hs0).1).mp hs.2

/-- Dividing the cubic by the positive composition odds makes the constant
coefficient in the quotient irrelevant to monotonicity. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_narrow_odds_strictAnti {c₀ c₁ c₂ c₃ : ℝ}
    (h₀ : 0 < c₀) (h₂ : c₂ ≤ 0) (h₃ : c₃ ≤ 0) :
    StrictAntiOn (fun t ↦ wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ t / t) (Ioi 0) := by
  have hquot (t : ℝ) (ht : t ≠ 0) :
      wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ t / t =
        c₀ / t + c₁ + c₂ * t + c₃ * t ^ 2 := by
    unfold wdaWallAdsorption_oddsPolynomial
    field_simp
  intro s hs t ht hst
  have hs0 : 0 < s := hs
  have ht0 : 0 < t := ht
  change wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ t / t <
    wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ s / s
  rw [hquot t ht0.ne', hquot s hs0.ne']
  exact add_lt_add_of_lt_of_le
    (add_lt_add_of_lt_of_le (add_lt_add_of_lt_of_le (div_lt_div_of_pos_left h₀ hs0 hst) le_rfl)
      (mul_le_mul_of_nonpos_left hst.le h₂))
    (mul_le_mul_of_nonpos_left (pow_le_pow_left₀ hs0.le hst.le 2) h₃)

/-- The narrow-slit sign bounds ensure a unique positive composition odds
between the supplied endpoints. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_narrow_crossover {c₀ c₁ c₂ c₃ l u : ℝ}
    (h₀ : 0 < c₀) (h₂ : c₂ ≤ 0) (h₃ : c₃ ≤ 0) (hl : 0 < l) (hlu : l < u)
    (hlo : 0 < wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ l)
    (hhi : wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ u < 0) :
    let p := wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃
    ∃ r ∈ Ioo l u, p r = 0 ∧ ∀ s > 0, p s = 0 → s = r := by
  let p := wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃
  have hc : ContinuousOn p (Icc l u) := by
    dsimp [p]
    unfold wdaWallAdsorption_oddsPolynomial
    fun_prop
  obtain ⟨r, hr, hz⟩ := intermediate_value_Icc' hlu.le hc ⟨hhi.le, hlo.le⟩
  have hr' : r ∈ Ioo l u := by
    constructor
    · exact lt_of_le_of_ne hr.1 (fun e ↦ (ne_of_gt hlo) (e ▸ hz))
    · exact lt_of_le_of_ne hr.2 (fun e ↦ (ne_of_lt hhi) (e ▸ hz))
  have hr0 : r ∈ Ioi (0 : ℝ) := hl.trans hr'.1
  refine ⟨r, hr', hz, fun s hs hzs ↦ ?_⟩
  have hzs' : p s = 0 := hzs
  have hz' : p r = 0 := hz
  exact (wdaWallSlit_narrow_odds_strictAnti (c₁ := c₁) h₀ h₂ h₃).injOn hs hr0 (by
    change p s / s = p r / r
    rw [hzs', hz', zero_div, zero_div])

/-- A continuous strictly decreasing slit coefficient with bracketed
endpoint signs has a unique width zero. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_width_zero {g : ℝ → ℝ} {l u : ℝ}
    (hlu : l < u) (hcont : ContinuousOn g (Icc l u)) (hanti : StrictAntiOn g (Icc l u))
    (hl : 0 < g l) (hu : g u < 0) :
    ∃! H, H ∈ Ioo l u ∧ g H = 0 := by
  obtain ⟨H, hH, hz⟩ := intermediate_value_Icc' hlu.le hcont ⟨hu.le, hl.le⟩
  have hHi : H ∈ Ioo l u := by
    constructor
    · exact lt_of_le_of_ne hH.1 (fun e ↦ (ne_of_gt hl) (e ▸ hz))
    · exact lt_of_le_of_ne hH.2 (fun e ↦ (ne_of_lt hu) (e ▸ hz))
  exact ⟨H, ⟨hHi, hz⟩, fun x hx ↦ hanti.injOn (Ioo_subset_Icc_self hx.1) hH (hx.2.trans hz.symm)⟩

/-- A variable-length part of a width cell can only lower the integral
by its full length times the negative part of the integrand bound.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_remainder_floor {h w q : ℝ} (hw : 0 ≤ w) (hh : w ≤ h) :
    h * min 0 q ≤ w * q := by
  rcases le_total q 0 with hq | hq
  · rw [min_eq_right hq]
    exact mul_le_mul_of_nonpos_right hh hq
  · rw [min_eq_left hq, mul_zero]
    exact mul_nonneg hw hq

/-- The physical cubic coefficient in the CO₂ mole fraction.
SymPy: wall_slit_overlap.py. -/
def wdaWallSlit_compositionCubic (c₀ c₁ c₂ c₃ x : ℝ) : ℝ :=
  c₀ * (1 - x)^3 + c₁ * x * (1 - x)^2 + c₂ * x^2 * (1 - x) + c₃ * x^3

/-- A positive methane coefficient and nonnegative remaining coefficients
keep the cubic positive below the pure-CO₂ endpoint. SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_composition_pos_below_one {c₀ c₁ c₂ c₃ x : ℝ}
    (h₀ : 0 < c₀) (h₁ : 0 ≤ c₁) (h₂ : 0 ≤ c₂) (h₃ : 0 ≤ c₃)
    (hx : x ∈ Ico 0 1) : 0 < wdaWallSlit_compositionCubic c₀ c₁ c₂ c₃ x := by
  have hleft : 0 < 1 - x := sub_pos.mpr hx.2
  unfold wdaWallSlit_compositionCubic
  exact add_pos_of_pos_of_nonneg
    (add_pos_of_pos_of_nonneg
      (add_pos_of_pos_of_nonneg (mul_pos h₀ (pow_pos hleft 3))
        (mul_nonneg (mul_nonneg h₁ hx.1) (sq_nonneg _)))
      (mul_nonneg (mul_nonneg h₂ (sq_nonneg _)) hleft.le))
    (mul_nonneg h₃ (pow_nonneg hx.1 3))

/-- Before the linear odds coefficient changes sign, reverse the odds
and use the normalized polynomial to get one interior composition zero.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_mixed_onset_unique {c₀ c₁ c₂ c₃ : ℝ}
    (h₀ : 0 < c₀) (h₁ : 0 ≤ c₁) (h₃ : c₃ < 0) :
    ∃! x, x ∈ Ioo (0 : ℝ) 1 ∧ wdaWallSlit_compositionCubic c₀ c₁ c₂ c₃ x = 0 := by
  let p := wdaWallSlit_compositionCubic c₀ c₁ c₂ c₃
  have hc : ContinuousOn p (Icc 0 1) := by
    dsimp [p]
    unfold wdaWallSlit_compositionCubic
    fun_prop
  have hl : 0 < p 0 := by simpa [p, wdaWallSlit_compositionCubic] using h₀
  have hu : p 1 < 0 := by simpa [p, wdaWallSlit_compositionCubic] using h₃
  obtain ⟨r, hr, hz⟩ := intermediate_value_Icc' (by norm_num) hc ⟨hu.le, hl.le⟩
  have hr' : r ∈ Ioo (0 : ℝ) 1 :=
    ⟨lt_of_le_of_ne hr.1 (fun e ↦ (ne_of_gt hl) (e ▸ hz)),
      lt_of_le_of_ne hr.2 (fun e ↦ (ne_of_lt hu) (e ▸ hz))⟩
  let odds (x : ℝ) := (1 - x) / x
  let q (s : ℝ) := wdaWallAdsorption_oddsPolynomial (-c₃) (-c₂) (-c₁) (-c₀) s / s
  have hanti : StrictAntiOn q (Ioi 0) :=
    wdaWallSlit_narrow_odds_strictAnti (neg_pos.mpr h₃)
      (neg_nonpos.mpr h₁) (neg_nonpos.mpr h₀.le)
  have hzero {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hp : p x = 0) :
      odds x ∈ Ioi (0 : ℝ) ∧ q (odds x) = 0 := by
    have hx0 := hx.1.ne'
    have hfactor : x^3 * wdaWallAdsorption_oddsPolynomial (-c₃) (-c₂) (-c₁) (-c₀) (odds x) =
        -p x := by
      dsimp [p, odds, wdaWallSlit_compositionCubic, wdaWallAdsorption_oddsPolynomial]
      field_simp
      ring
    rw [hp, neg_zero] at hfactor
    have hpoly := (mul_eq_zero.mp hfactor).resolve_left (pow_ne_zero _ hx0)
    exact ⟨div_pos (sub_pos.mpr hx.2) hx.1, by simp [q, hpoly]⟩
  refine ⟨r, ⟨hr', hz⟩, fun x hx ↦ ?_⟩
  have hxr := hzero hx.1 hx.2
  have hrr := hzero hr' hz
  have heq := hanti.injOn hxr.1 hrr.1 (hxr.2.trans hrr.2.symm)
  have hcross := (div_eq_div_iff hx.1.1.ne' hr'.1.ne').mp heq
  nlinarith only [hcross]

/-- The tangent of a differentiable composition branch at the pure-CO₂
endpoint follows from differentiating its reverse odds polynomial.
SymPy: wall_slit_overlap.py. -/
theorem wdaWallSlit_mixed_onset_tangent {c₀ c₁ c₂ c₃ s : ℝ → ℝ}
    {H d₀ d₁ d₂ d₃ ds : ℝ} (h₀ : HasDerivAt c₀ d₀ H) (h₁ : HasDerivAt c₁ d₁ H)
    (h₂ : HasDerivAt c₂ d₂ H) (h₃ : HasDerivAt c₃ d₃ H) (hs : HasDerivAt s ds H)
    (hstart : s H = 0) (h₂nz : c₂ H ≠ 0)
    (hroot : ∀ᶠ h in 𝓝 H, c₃ h + c₂ h * s h + c₁ h * s h ^ 2 + c₀ h * s h ^ 3 = 0) :
    ds = -d₃ / c₂ H := by
  have hcalc : HasDerivAt
      (fun h ↦ c₃ h + c₂ h * s h + c₁ h * s h ^ 2 + c₀ h * s h ^ 3) (d₃ + c₂ H * ds) H := by
    have hlinear := h₂.fun_mul hs
    have hquadratic := h₁.fun_mul (hs.fun_pow 2)
    have hcubic := h₀.fun_mul (hs.fun_pow 3)
    simpa [hstart] using (((h₃.fun_add hlinear).fun_add hquadratic).fun_add hcubic)
  have hzero := (hasDerivAt_const H (0 : ℝ)).congr_of_eventuallyEq hroot
  apply (eq_div_iff h₂nz).mpr
  linarith only [hzero.unique hcalc, mul_comm ds (c₂ H)]

end CDFT
