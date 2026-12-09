import CDFT.WdaWallSlitOverlap
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Integral.DominatedConvergence

/-! Width information beyond the pair contraction of a cubic kernel. -/

namespace CDFT

open Filter MeasureTheory Set
open scoped Interval InnerProductSpace Topology

/-- For a triangle with one vertex at zero, the sum of the absolute edge
projections is twice the largest projection. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_edge_span (x y : ℝ) :
    |x| + |y| + |y - x| = 2 * max |x| (max |y| |y - x|) := by
  simp only [abs_eq_max_neg, max_def]
  split_ifs <;> linarith

/-- If the largest absolute projection is the sum of the others, the
pair clipping sum lies between one and two triangle clipping lengths.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_pair_budget {a b H : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hH : 0 ≤ H) :
    max (a + b - H) 0 ≤ max (a - H) 0 + max (b - H) 0 + max (a + b - H) 0 ∧
      max (a - H) 0 + max (b - H) 0 + max (a + b - H) 0 ≤ 2 * max (a + b - H) 0 := by
  constructor
  · linarith only [le_max_right (a - H) (0 : ℝ), le_max_right (b - H) (0 : ℝ)]
  · simp only [max_def]
    split_ifs <;> linarith

/-- Nonnegative kernels with the same pair budget have direct corrections
at most half that budget apart. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_equal_budget_difference {U v w : ℝ}
    (hv : v ∈ Icc (U / 2) U) (hw : w ∈ Icc (U / 2) U) :
    |v - w| ≤ U / 2 := by
  have ⟨hvl, hvu⟩ := hv
  have ⟨hwl, hwu⟩ := hw
  rw [abs_le]
  constructor <;> linarith only [hvl, hvu, hwl, hwu]

/-- The direct overlap can be integrated against the pushforward
measure of the triangle span. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_span_pushforward {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) {span : Ω → ℝ} (hs : Measurable span) (H : ℝ) :
    (∫ d, max (d - H) 0 ∂Measure.map span μ) = ∫ x, max (span x - H) 0 ∂μ := by
  have hc : Continuous (fun d : ℝ ↦ max (d - H) 0) :=
    (continuous_id.sub continuous_const).max continuous_const
  exact integral_map_of_stronglyMeasurable hs hc.stronglyMeasurable

/-- The forward difference of the clipping length is bounded by two
tail indicators. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_hinge_secant {D H h : ℝ} (hh : 0 < h) :
    (if H + h < D then (1 : ℝ) else 0) ≤ (max (D - H) 0 - max (D - (H + h)) 0) / h ∧
      (max (D - H) 0 - max (D - (H + h)) 0) / h ≤ (if H < D then 1 else 0) := by
  constructor
  · by_cases hd : H + h < D
    · rw [if_pos hd, max_eq_left (by linarith : 0 ≤ D - H),
        max_eq_left (by linarith : 0 ≤ D - (H + h))]
      apply (le_div_iff₀ hh).mpr
      linarith
    · rw [if_neg hd]
      exact div_nonneg (sub_nonneg.mpr (max_le_max (by linarith) le_rfl)) hh.le
  · have hd := wdaWallSlit_clipping_drop (D := D) (l := H) (u := H + h) (by linarith)
    apply (div_le_iff₀ hh).mpr
    by_cases hp : H < D
    · rw [if_pos hp, one_mul]
      rw [if_pos hp] at hd
      linarith only [hd]
    · rw [if_neg hp, zero_mul]
      simpa only [if_neg hp] using hd

/-- The width transform before the direct factor of one half.
SymPy: wall_slit_kernel_identifiability.py. -/
noncomputable def wdaWallSlit_spanTransform (μ : Measure ℝ) (H : ℝ) : ℝ :=
  ∫ d, max (d - H) 0 ∂μ

/-- The right difference quotient of the span transform recovers the
mass of the strict upper tail. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_span_tail_limit (μ : Measure ℝ) [IsFiniteMeasure μ]
    (hi : ∀ H, Integrable (fun d : ℝ ↦ max (d - H) 0) μ) (H : ℝ) :
    Tendsto (fun h ↦ (wdaWallSlit_spanTransform μ H -
      wdaWallSlit_spanTransform μ (H + h)) / h) (𝓝[ Ioi 0 ] 0) (𝓝 (μ.real (Ioi H))) := by
  let F (h d : ℝ) := (max (d - H) 0 - max (d - (H + h)) 0) / h
  let tail := (Ioi H).indicator (fun _ : ℝ ↦ (1 : ℝ))
  have hp : ∀ᶠ h : ℝ in 𝓝[ Ioi 0 ] 0, 0 < h := self_mem_nhdsWithin
  have hlim : Tendsto (fun h ↦ ∫ d, F h d ∂μ) (𝓝[ Ioi 0 ] 0) (𝓝 (∫ d, tail d ∂μ)) := by
    apply tendsto_integral_filter_of_dominated_convergence (bound := fun _ ↦ 1)
    · exact Eventually.of_forall fun h ↦
        (((hi H).sub (hi (H + h))).div_const h).aestronglyMeasurable
    · filter_upwards [hp] with h hh
      exact Eventually.of_forall fun d ↦ by
        change ‖(max (d - H) 0 - max (d - (H + h)) 0) / h‖ ≤ (1 : ℝ)
        have hs := wdaWallSlit_hinge_secant (D := d) (H := H) hh
        have hn := le_trans (by split_ifs <;> norm_num : 0 ≤ if H + h < d then (1 : ℝ) else 0)
          hs.1
        rw [Real.norm_eq_abs, abs_of_nonneg hn]
        exact hs.2.trans (by split_ifs <;> norm_num)
    · exact integrable_const _
    · refine Eventually.of_forall fun d ↦ tendsto_const_nhds.congr' ?_
      by_cases hd : H < d
      · filter_upwards [hp, nhdsWithin_le_nhds (Iio_mem_nhds (sub_pos.mpr hd))] with h hh hs
        change h < d - H at hs
        rw [show tail d = 1 from indicator_of_mem hd _]
        dsimp [F]
        rw [max_eq_left (sub_nonneg.mpr hd.le), max_eq_left (by linarith : 0 ≤ d - (H + h))]
        exact ((div_eq_iff hh.ne').mpr (by ring)).symm
      · filter_upwards [hp] with h hh
        rw [show tail d = 0 from indicator_of_notMem hd _]
        dsimp [F]
        rw [max_eq_right (sub_nonpos.mpr (le_of_not_gt hd)),
          max_eq_right (by linarith [le_of_not_gt hd] : d - (H + h) ≤ 0), sub_self, zero_div]
  have htail : (∫ d, tail d ∂μ) = μ.real (Ioi H) := by
    simp [tail, integral_indicator measurableSet_Ioi]
  rw [htail] at hlim
  simpa only [F, div_eq_mul_inv, integral_mul_const, integral_sub (hi H) (hi _),
    wdaWallSlit_spanTransform] using hlim

/-- Finite span measures with no mass on nonpositive widths agree once
their slit transforms agree at all nonnegative widths.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_span_measure_unique (μ ν : Measure ℝ)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] (hμ₀ : μ (Iic 0) = 0) (hν₀ : ν (Iic 0) = 0)
    (hμ : ∀ H, Integrable (fun d : ℝ ↦ max (d - H) 0) μ)
    (hν : ∀ H, Integrable (fun d : ℝ ↦ max (d - H) 0) ν)
    (heq : ∀ H ≥ 0, wdaWallSlit_spanTransform μ H = wdaWallSlit_spanTransform ν H) :
    μ = ν := by
  have ht (H : ℝ) (hH : 0 ≤ H) : μ (Ioi H) = ν (Ioi H) := by
    have ha := wdaWallSlit_span_tail_limit μ hμ H
    have hb := wdaWallSlit_span_tail_limit ν hν H
    have hlim := ha.congr' (by
      filter_upwards [self_mem_nhdsWithin (a := (0 : ℝ)) (s := Ioi 0)] with h hh
      rw [heq H hH, heq (H + h) (add_nonneg hH hh.le)])
    have hr := tendsto_nhds_unique hlim hb
    exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top μ _) (measure_ne_top ν _)).mp hr
  have hmass₁ : μ (Ioi 0) = μ univ := by
    simpa [hμ₀] using measure_add_measure_compl (μ := μ) (s := Iic (0 : ℝ)) measurableSet_Iic
  have hmass₂ : ν (Ioi 0) = ν univ := by
    simpa [hν₀] using measure_add_measure_compl (μ := ν) (s := Iic (0 : ℝ)) measurableSet_Iic
  have htotal := hmass₁.symm.trans ((ht 0 le_rfl).trans hmass₂)
  apply μ.ext_of_Iic ν
  intro H
  by_cases hH : 0 ≤ H
  · rw [← compl_Ioi, measure_compl measurableSet_Ioi (measure_ne_top μ _),
      measure_compl measurableSet_Ioi (measure_ne_top ν _), ht H hH, htotal]
  · have hsub : Iic H ⊆ Iic 0 := Iic_subset_Iic.mpr (le_of_not_ge hH)
    exact (measure_mono_null hsub hμ₀).trans (measure_mono_null hsub hν₀).symm

/-- On a Cartesian support the radial pair contraction factors through
the vanishing signed first radial moment. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_radial_contraction_zero {f : ℝ → ℝ} {a b r : ℝ}
    (hf : (∫ s in a..b, s * f s) = 0) :
    (2 * Real.pi / r) * f r * (∫ q in a..b, ∫ s in a..b, (q * f q) * (s * f s)) = 0 := by
  simp [intervalIntegral.integral_const_mul, hf]

/-- Both radial bands lie within an interval whose Cartesian cube is
strictly inside the triangle inequalities. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_band_triangle {r q s : ℝ}
    (hr : r ∈ Icc (5 / 8 : ℝ) 1) (hq : q ∈ Icc (5 / 8 : ℝ) 1)
    (hs : s ∈ Icc (5 / 8 : ℝ) 1) :
    |q - s| < r ∧ r < q + s := by
  constructor
  · rw [abs_lt]
    constructor <;> linarith [hr.1, hq.1, hq.2, hs.1, hs.2]
  · linarith [hr.2, hq.1, hs.1]

/-- The law of cosines bounds all the angles in an all-long triangle.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_pair_cos_upper {r q s : ℝ}
    (hr : r ∈ Icc (99 / 100 : ℝ) 1) (hq : q ∈ Icc (99 / 100 : ℝ) 1)
    (hs : s ∈ Icc (99 / 100 : ℝ) 1) :
    |(r ^ 2 + q ^ 2 - s ^ 2) / (2 * r * q)| ≤ 10199 / 19602 := by
  have hr0 : 0 < r := (by norm_num : (0 : ℝ) < 99 / 100).trans_le hr.1
  have hq0 : 0 < q := (by norm_num : (0 : ℝ) < 99 / 100).trans_le hq.1
  have hs0 : 0 ≤ s := (by norm_num : (0 : ℝ) ≤ 99 / 100).trans hs.1
  have hnum : 0 ≤ r ^ 2 + q ^ 2 - s ^ 2 := by
    nlinarith only [pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 99 / 100) hr.1 2,
      pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 99 / 100) hq.1 2, pow_le_pow_left₀ hs0 hs.2 2]
  have hden : 0 < 2 * r * q := by positivity
  rw [abs_of_nonneg (div_nonneg hnum hden.le)]
  apply (div_le_iff₀ hden).mpr
  nlinarith only [pow_le_pow_left₀ hr0.le hr.2 2, pow_le_pow_left₀ hq0.le hq.2 2,
    pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 99 / 100) hs.1 2,
    mul_le_mul hr.1 hq.1 (by norm_num : (0 : ℝ) ≤ 99 / 100) hr0.le]

/-- The angle between the two long sides of a two-long triangle is
small enough for their projection caps to overlap.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_pair_cos_lower {r q s : ℝ}
    (hr : r ∈ Icc (99 / 100 : ℝ) 1) (hq : q ∈ Icc (99 / 100 : ℝ) 1)
    (hs : s ∈ Icc (5 / 8 : ℝ) (13 / 20)) :
    15377 / 20000 ≤ (r ^ 2 + q ^ 2 - s ^ 2) / (2 * r * q) := by
  have hr0 : 0 < r := (by norm_num : (0 : ℝ) < 99 / 100).trans_le hr.1
  have hq0 : 0 < q := (by norm_num : (0 : ℝ) < 99 / 100).trans_le hq.1
  have hs0 : 0 ≤ s := (by norm_num : (0 : ℝ) ≤ 5 / 8).trans hs.1
  apply (le_div_iff₀ (by positivity : 0 < 2 * r * q)).mpr
  nlinarith only [mul_le_mul hr.2 hq.2 hq0.le zero_le_one,
    pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 99 / 100) hr.1 2,
    pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 99 / 100) hq.1 2,
    pow_le_pow_left₀ hs0 hs.2 2]

/-- The squared bisector projection gives a uniform margin for both
long sides. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_bisector_floor {r cosine : ℝ}
    (hr : 99 / 100 ≤ r) (hc : 15377 / 20000 ≤ cosine) :
    93 / 100 ≤ r * Real.sqrt ((1 + cosine) / 2) := by
  have ht : 0 ≤ (1 + cosine) / 2 := by linarith
  have hsmall : 93 / 99 ≤ Real.sqrt ((1 + cosine) / 2) := by
    apply le_of_not_gt
    intro h
    have hs := pow_lt_pow_left₀ h (Real.sqrt_nonneg _) (by decide : (2 : ℕ) ≠ 0)
    rw [Real.sq_sqrt ht] at hs
    linarith only [hs, hc]
  calc
    (93 / 100 : ℝ) = (99 / 100) * (93 / 99) := by norm_num
    _ ≤ _ := mul_le_mul hr hsmall (by norm_num) (by linarith)

/-- A normal whose two transverse coordinates lie in the rectangle
has a uniform axial component. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_rectangle_axis {axial inPlane outOfPlane : ℝ}
    (ha : 0 ≤ axial) (hb : |inPlane| ≤ 3 / 100) (hc : |outOfPlane| ≤ 3 / 20)
    (hn : axial ^ 2 + inPlane ^ 2 + outOfPlane ^ 2 = 1) :
    247 / 250 ≤ axial := by
  have hb' := pow_le_pow_left₀ (abs_nonneg _) hb 2
  have hc' := pow_le_pow_left₀ (abs_nonneg _) hc 2
  rw [sq_abs] at hb' hc'
  by_contra! hd
  have hd' := pow_lt_pow_left₀ hd ha (by decide : (2 : ℕ) ≠ 0)
  nlinarith only [hn, hb', hc', hd']

/-- Both long projections exceed the slit width by at least nine
thousandths on the transverse rectangle.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_rectangle_projection {r axial transverse cosine sine H : ℝ}
    (hr : 99 / 100 ≤ r) (ha : 247 / 250 ≤ axial) (ht : |transverse| ≤ 3 / 100)
    (hc : 47 / 50 ≤ cosine) (hs : 0 ≤ sine) (hS : sine ≤ 17 / 50)
    (hH : H ≤ 9 / 10) :
    9 / 1000 ≤ r * (axial * cosine - |transverse| * sine) - H := by
  have hplus : (247 / 250 : ℝ) * (47 / 50) ≤ axial * cosine :=
    mul_le_mul ha hc (by norm_num) (by linarith)
  have hminus : |transverse| * sine ≤ (3 / 100 : ℝ) * (17 / 50) :=
    mul_le_mul ht hS hs (by norm_num)
  have hcore : (247 / 250 : ℝ) * (47 / 50) - (3 / 100) * (17 / 50) ≤
      axial * cosine - |transverse| * sine := sub_le_sub hplus hminus
  have hprod := mul_le_mul hr hcore (by norm_num :
    0 ≤ (247 / 250 : ℝ) * (47 / 50) - (3 / 100) * (17 / 50)) (by linarith : 0 ≤ r)
  linarith only [hprod, hH]

/-- Two positive clipping lengths exceed their maximum by their minimum.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_two_clips {a b k : ℝ} (ha : k ≤ a) (hb : k ≤ b) :
    k ≤ a + b - max a b := by
  rw [max_def]
  split_ifs <;> linarith

section Projection

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The law of cosines for the unit directions of the two sides
emanating from one vertex. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_edge_cosine {u v : E} (hu : ‖u‖ ≠ 0) (hv : ‖v‖ ≠ 0) :
    ⟪‖u‖⁻¹ • u, ‖v‖⁻¹ • v⟫_ℝ =
      (‖u‖ ^ 2 + ‖v‖ ^ 2 - ‖u - v‖ ^ 2) / (2 * ‖u‖ * ‖v‖) := by
  rw [real_inner_smul_left, real_inner_smul_right, norm_sub_sq_real]
  field_simp [hu, hv]
  ring

/-- The unit bisector realizes the square-root half-angle formula
for both unit sides. SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_normalized_bisector {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hc : -1 < ⟪u, v⟫_ℝ) :
    ∃ n : E, ‖n‖ = 1 ∧ ⟪n, u⟫_ℝ = Real.sqrt ((1 + ⟪u, v⟫_ℝ) / 2) ∧
      ⟪n, v⟫_ℝ = Real.sqrt ((1 + ⟪u, v⟫_ℝ) / 2) := by
  have hs : ‖u + v‖ ^ 2 = 2 * (1 + ⟪u, v⟫_ℝ) := by
    rw [norm_add_sq_real, hu, hv]
    ring
  have hm : 0 < ‖u + v‖ := by
    apply lt_of_le_of_ne (norm_nonneg _)
    intro h
    rw [← h] at hs
    nlinarith only [hc, hs]
  have hp : ‖u + v‖ / 2 = Real.sqrt ((1 + ⟪u, v⟫_ℝ) / 2) := by
    apply (sq_eq_sq₀ (by positivity) (Real.sqrt_nonneg _)).mp
    rw [Real.sq_sqrt (by linarith : 0 ≤ (1 + ⟪u, v⟫_ℝ) / 2)]
    nlinarith only [hs]
  refine ⟨‖u + v‖⁻¹ • (u + v), ?_, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm), inv_mul_cancel₀ hm.ne']
  · rw [← hp, real_inner_smul_left, inner_add_left, real_inner_self_eq_norm_sq, hu, real_inner_comm u v]
    field_simp [hm.ne']
    nlinarith only [hs]
  · rw [← hp, real_inner_smul_left, inner_add_left, real_inner_self_eq_norm_sq, hv]
    field_simp [hm.ne']
    nlinarith only [hs]

/-- Two nearly equilateral unit edges cannot both clip at the chosen
width: apply Cauchy–Schwarz to their sum and their difference.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_projection_exclusion {n u v : E}
    (hn : ‖n‖ = 1) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hc : |⟪u, v⟫_ℝ| ≤ 10199 / 19602) :
    ¬ (22 / 25 < |⟪n, u⟫_ℝ| ∧ 22 / 25 < |⟪n, v⟫_ℝ|) := by
  intro h
  have hplus := abs_real_inner_le_norm n (u + v)
  have hminus := abs_real_inner_le_norm n (u - v)
  rw [hn, one_mul] at hplus hminus
  have hplus_sq := pow_le_pow_left₀ (abs_nonneg _) hplus 2
  have hminus_sq := pow_le_pow_left₀ (abs_nonneg _) hminus 2
  rw [sq_abs, inner_add_right, norm_add_sq_real, hu, hv] at hplus_sq
  rw [sq_abs, inner_sub_right, norm_sub_sq_real, hu, hv] at hminus_sq
  have hlarge : (44 / 25 : ℝ) < |⟪n, u⟫_ℝ| + |⟪n, v⟫_ℝ| := by
    linarith only [h.1, h.2]
  have hs := pow_lt_pow_left₀ hlarge (by norm_num) (by decide : (2 : ℕ) ≠ 0)
  have hangle := abs_le.mp hc
  simp only [abs_eq_max_neg, max_def] at hs
  split_ifs at hs <;> nlinarith only [hs, hplus_sq, hminus_sq, hangle.1, hangle.2]

/-- Moving a unit normal within the certified chordal cap preserves
enough of the bisector projection to keep an edge clipped.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_cap_lower {n n₀ e : E} {H : ℝ}
    (hcap : ‖n - n₀‖ ≤ 1 / 50) (he : ‖e‖ ≤ 1) (hp : 93 / 100 ≤ ⟪n₀, e⟫_ℝ)
    (hH : H ≤ 9 / 10) : 1 / 100 ≤ max (|⟪n, e⟫_ℝ| - H) 0 := by
  have hchange : |⟪n - n₀, e⟫_ℝ| ≤ 1 / 50 := by
    calc
      _ ≤ ‖n - n₀‖ * ‖e‖ := abs_real_inner_le_norm _ _
      _ ≤ (1 / 50 : ℝ) * 1 := mul_le_mul hcap he (norm_nonneg _) (by norm_num)
      _ = _ := by ring
  rw [inner_sub_left] at hchange
  have hdrop := (abs_le.mp hchange).1
  have hbound : (1 / 100 : ℝ) ≤ |⟪n, e⟫_ℝ| - H := by
    linarith only [hdrop, hp, hH, le_abs_self ⟪n, e⟫_ℝ]
  exact hbound.trans (le_max_left _ _)

end Projection

/-- A nonnegative angular defect bounded below on a measurable region
retains that region's contribution to the full integral.
SymPy: wall_slit_kernel_identifiability.py. -/
theorem wdaWallSlit_radial_clip_lower {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsFiniteMeasure μ] {region : Set Ω} {f : Ω → ℝ} {p depth : ℝ}
    (hregion : MeasurableSet region) (hf : Integrable f μ) (hn : ∀ x, 0 ≤ f x)
    (hp : p ≤ μ.real region) (hdepth : 0 ≤ depth) (hlocal : ∀ x ∈ region, depth ≤ f x) :
    depth * p ≤ ∫ x, f x ∂μ := by
  have hconst : IntegrableOn (fun _ : Ω ↦ depth) region μ := integrable_const _
  calc
    _ ≤ depth * μ.real region := mul_le_mul_of_nonneg_left hp hdepth
    _ = ∫ _ in region, depth ∂μ := by rw [setIntegral_const, smul_eq_mul, mul_comm]
    _ ≤ ∫ x in region, f x ∂μ := setIntegral_mono_on hconst hf.integrableOn hregion hlocal
    _ ≤ _ := setIntegral_le_integral hf (Filter.Eventually.of_forall hn)

end CDFT
