import CDFT.WdaWallThirdVirialFull

/-! Finite-offset residual and composition crossing of the full wall ratio.
SymPy: wall_third_virial_crossing.py. -/

namespace CDFT

open MeasureTheory Set
open scoped Interval

/-- After subtracting the linear slope of the reflected derivative, integrate
its residual with the triangular weight. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_integrated_residual {p : ℝ → ℝ} {d β γ : ℝ}
    (hd : 0 ≤ d) (hp : ContinuousOn p (Icc 0 d))
    (h : ∀ t ∈ Icc 0 d, |p t| ≤ β * t ^ 2 + γ * t ^ 3) :
    |(∫ t in 0..d, (d - t) * p t) / 4| ≤ β * d ^ 4 / 48 + γ * d ^ 5 / 80 := by
  let b : ℝ → ℝ := fun t ↦ (d - t) * (β * t ^ 2 + γ * t ^ 3)
  have hb : Continuous b := by dsimp [b]; fun_prop
  have hc : Continuous (fun t : ℝ ↦ d - t) := continuous_const.sub continuous_id
  have hu := (hc.continuousOn.mul hp).intervalIntegrable_of_Icc (μ := volume) hd
  have hpoint (t : ℝ) (ht : t ∈ Icc 0 d) : |(d - t) * p t| ≤ b t := by
    rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr ht.2)]
    exact mul_le_mul_of_nonneg_left (h t ht) (sub_nonneg.mpr ht.2)
  have hm : (∫ t in 0..d, |(d - t) * p t|) ≤ ∫ t in 0..d, b t :=
    intervalIntegral.integral_mono_on hd hu.abs (hb.intervalIntegrable _ _) hpoint
  have hn := intervalIntegral.norm_integral_le_integral_norm
    (f := fun t : ℝ ↦ (d - t) * p t) (μ := volume) hd
  simp only [Real.norm_eq_abs] at hn
  have he : (∫ t in 0..d, b t) = β * d ^ 4 / 12 + γ * d ^ 5 / 20 := by
    have hpoly : b = fun t ↦ (d * β) * t ^ 2 + (d * γ - β) * t ^ 3 - γ * t ^ 4 := by
      funext t
      dsimp [b]
      ring
    have hi (c : ℝ) (n : ℕ) : IntervalIntegrable (fun t : ℝ ↦ c * t ^ n) volume 0 d :=
      (continuous_const.mul (continuous_id.pow n)).intervalIntegrable _ _
    rw [hpoly, intervalIntegral.integral_sub ((hi _ _).add (hi _ _)) (hi _ _),
      intervalIntegral.integral_add (hi _ _) (hi _ _)]
    simp only [intervalIntegral.integral_const_mul, integral_pow]
    ring
  rw [he] at hm
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
  linarith only [hn, hm]

/-- Positive CH₄,CH₄,CO₂ and negative CH₄,CO₂,CO₂ shifts force a
unique interior crossing. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_unique {a d₁ d₂ x : ℝ} (ha : a < 0) (h₁ : 0 < d₁) (h₂ : d₂ < 0)
    (hx : 0 < x) (hx' : x < 1) :
    let x₀ := d₁ / (d₁ - d₂)
    let r := (3 / 4 : ℝ) +
      (3 * (1 - x) ^ 2 * x * d₁ + 3 * (1 - x) * x ^ 2 * d₂) / (-a)
    x₀ ∈ Ioo (0 : ℝ) 1 ∧
      (3 / 4 < r ↔ x < x₀) ∧ (r = 3 / 4 ↔ x = x₀) ∧ (r < 3 / 4 ↔ x₀ < x) := by
  dsimp only
  let x₀ := d₁ / (d₁ - d₂)
  let scale := (3 * x * (1 - x) * (d₁ - d₂)) / (-a)
  have hdiff : 0 < d₁ - d₂ := sub_pos.mpr (h₂.trans h₁)
  have hscale : 0 < scale := by
    dsimp [scale]
    exact div_pos (mul_pos (mul_pos (mul_pos (by norm_num) hx) (sub_pos.mpr hx')) hdiff)
      (neg_pos.mpr ha)
  have hzero : (d₁ - d₂) * x₀ = d₁ := by
    dsimp [x₀]
    field_simp
  have hlin : (1 - x) * d₁ + x * d₂ = (d₁ - d₂) * (x₀ - x) := by
    rw [mul_sub, hzero]
    ring
  have hshift :
      (3 * (1 - x) ^ 2 * x * d₁ + 3 * (1 - x) * x ^ 2 * d₂) / (-a) =
        scale * (x₀ - x) := by
    rw [wdaWallFull_mixed_factor, hlin]
    dsimp [scale]
    ring
  change x₀ ∈ Ioo (0 : ℝ) 1 ∧ _ ∧ _ ∧ _
  rw [hshift]
  refine ⟨⟨div_pos h₁ hdiff, (div_lt_one hdiff).2 (by linarith only [h₂])⟩, ?_, ?_, ?_⟩
  · rw [lt_add_iff_pos_right, mul_pos_iff_of_pos_left hscale, sub_pos]
  · rw [add_eq_left, mul_eq_zero, or_iff_right (ne_of_gt hscale), sub_eq_zero, eq_comm]
  · rw [add_lt_iff_neg_left]
    have ht : scale * (x₀ - x) < scale * 0 ↔ x₀ - x < 0 := mul_lt_mul_iff_right₀ hscale
    simpa only [mul_zero, sub_neg] using ht

/-- The outward-rounded triplet intervals locate the crossing between
0.0421 and 0.1660. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_certified_fraction {d₁ d₂ : ℝ}
    (h₁l : 1495 / 10 ^ 10 ≤ d₁) (h₁u : d₁ ≤ 5560 / 10 ^ 10)
    (h₂l : -3400 / 10 ^ 9 ≤ d₂) (h₂u : d₂ ≤ -2794 / 10 ^ 9) :
    421 / 10000 < d₁ / (d₁ - d₂) ∧ d₁ / (d₁ - d₂) < 1660 / 10000 := by
  have hd : 0 < d₁ - d₂ := by linarith only [h₁l, h₂u]
  constructor
  · apply (lt_div_iff₀ hd).2
    linarith only [h₁l, h₂l]
  · apply (div_lt_iff₀ hd).2
    linarith only [h₁u, h₂u]

section TurningPoints

/-- Negative booking in composition odds. SymPy: wall_third_virial_crossing.py. -/
def wdaWallCrossing_booking (m₀ m₁ m₂ m₃ t : ℝ) : ℝ :=
  m₀ + 3 * m₁ * t + 3 * m₂ * t ^ 2 + m₃ * t ^ 3

/-- Derivative numerator of the ratio shift. SymPy: wall_third_virial_crossing.py. -/
def wdaWallCrossing_derivativeNumerator (p n m₀ m₁ m₂ m₃ t : ℝ) : ℝ :=
  p * m₀ - 2 * n * m₀ * t - 3 * (p * m₂ + n * m₁) * t ^ 2 -
    2 * p * m₃ * t ^ 3 + n * m₃ * t ^ 4

/-- The odds derivative has the sign of the quartic numerator when the
booking is positive. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_odds_deriv {p n m₀ m₁ m₂ m₃ t : ℝ}
    (hm : wdaWallCrossing_booking m₀ m₁ m₂ m₃ t ≠ 0) :
    HasDerivAt (fun u ↦ 3 * (u * (p - n * u)) / wdaWallCrossing_booking m₀ m₁ m₂ m₃ u)
      (3 * wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃ t /
        (wdaWallCrossing_booking m₀ m₁ m₂ m₃ t) ^ 2) t := by
  have hM : HasDerivAt (wdaWallCrossing_booking m₀ m₁ m₂ m₃)
      (3 * m₁ + 6 * m₂ * t + 3 * m₃ * t ^ 2) t := by
    convert (((hasDerivAt_const t m₀).add ((hasDerivAt_id t).const_mul (3 * m₁))).add
      ((hasDerivAt_pow 2 t).const_mul (3 * m₂))).add ((hasDerivAt_pow 3 t).const_mul m₃)
      using 1 <;> (first | rfl | (simp; ring))
  have htop : HasDerivAt (fun u ↦ 3 * (u * (p - n * u))) (3 * (p - 2 * n * t)) t := by
    convert ((hasDerivAt_id t).mul ((hasDerivAt_const t p).sub
      ((hasDerivAt_id t).const_mul n))).const_mul 3 using 1 <;>
      (first | rfl | (simp; ring))
  have heq :
      3 * wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃ t =
        3 * (p - 2 * n * t) * wdaWallCrossing_booking m₀ m₁ m₂ m₃ t -
        3 * (t * (p - n * t)) * (3 * m₁ + 6 * m₂ * t + 3 * m₃ * t ^ 2) := by
    unfold wdaWallCrossing_derivativeNumerator wdaWallCrossing_booking
    ring
  rw [heq]
  exact htop.div hM hm

/-- For positive booking coefficients the quartic is strictly decreasing
from zero odds to the crossing. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_numerator_strictAnti {p n m₀ m₁ m₂ m₃ : ℝ}
    (hp : 0 < p) (hn : 0 < n) (hm₀ : 0 < m₀)
    (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) (hm₃ : 0 ≤ m₃) :
    StrictAntiOn (wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃) (Icc 0 (p / n)) := by
  apply strictAntiOn_of_deriv_neg (convex_Icc _ _)
  · unfold wdaWallCrossing_derivativeNumerator
    fun_prop
  · intro t ht
    rw [interior_Icc] at ht
    have hderiv : HasDerivAt (wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃)
        (-2 * n * m₀ - 6 * (p * m₂ + n * m₁) * t - 6 * p * m₃ * t ^ 2 +
          4 * n * m₃ * t ^ 3) t := by
      convert ((((hasDerivAt_const t (p * m₀)).sub
        ((hasDerivAt_id t).const_mul (2 * n * m₀))).sub
        ((hasDerivAt_pow 2 t).const_mul (3 * (p * m₂ + n * m₁)))).sub
        ((hasDerivAt_pow 3 t).const_mul (2 * p * m₃))).add
        ((hasDerivAt_pow 4 t).const_mul (n * m₃))
        using 1 <;> (first | rfl | (simp; ring))
    rw [hderiv.deriv]
    have ht' : 0 < t := ht.1
    have hbound : n * t ≤ p := by
      simpa only [mul_comm] using (lt_div_iff₀ hn).mp ht.2 |>.le
    have hterm := mul_le_mul_of_nonneg_right hbound
      (show 0 ≤ 4 * m₃ * t ^ 2 by positivity)
    have h₀ : 0 < n * m₀ := mul_pos hn hm₀
    have h₁ : 0 ≤ (p * m₂ + n * m₁) * t := by positivity
    have h₂ : 0 ≤ p * m₃ * t ^ 2 := by positivity
    nlinarith only [hterm, h₀, h₁, h₂]

/-- The ratio shift has exactly one stationary point in its positive
odds interval. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_unique_numerator_root {p n m₀ m₁ m₂ m₃ : ℝ}
    (hp : 0 < p) (hn : 0 < n) (hm₀ : 0 < m₀)
    (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) (hm₃ : 0 ≤ m₃) :
    ∃! t, t ∈ Ioo 0 (p / n) ∧ wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃ t = 0 := by
  let f := wdaWallCrossing_derivativeNumerator p n m₀ m₁ m₂ m₃
  have hr := div_pos hp hn
  have hleft : 0 < f 0 := by simpa [f, wdaWallCrossing_derivativeNumerator] using mul_pos hp hm₀
  have heq : f (p / n) = -p * wdaWallCrossing_booking m₀ m₁ m₂ m₃ (p / n) := by
    dsimp [f, wdaWallCrossing_derivativeNumerator, wdaWallCrossing_booking]
    field_simp
    ring
  have hbook : 0 < wdaWallCrossing_booking m₀ m₁ m₂ m₃ (p / n) := by
    unfold wdaWallCrossing_booking
    positivity
  have hright : f (p / n) < 0 := by
    rw [heq]
    exact mul_neg_of_neg_of_pos (neg_neg_of_pos hp) hbook
  have hc : ContinuousOn f (Icc 0 (p / n)) := by
    dsimp [f]
    unfold wdaWallCrossing_derivativeNumerator
    fun_prop
  obtain ⟨t, ht, hzero⟩ := intermediate_value_Icc' hr.le hc ⟨hright.le, hleft.le⟩
  have htin : t ∈ Ioo 0 (p / n) := by
    constructor
    · exact lt_of_le_of_ne ht.1 (fun hz ↦ (ne_of_gt hleft) (hz ▸ hzero))
    · exact lt_of_le_of_ne ht.2 (fun hz ↦ (ne_of_lt hright) (hz ▸ hzero))
  refine ⟨t, ⟨htin, hzero⟩, fun u hu ↦ ?_⟩
  have hanti := wdaWallCrossing_numerator_strictAnti hp hn hm₀ hm₁ hm₂ hm₃
  exact hanti.injOn ⟨hu.1.1.le, hu.1.2.le⟩ ht (hu.2.trans hzero.symm)

/-- Reciprocal odds and reversed booking coefficients exchange the
positive and negative lobes. SymPy: wall_third_virial_crossing.py. -/
theorem wdaWallCrossing_reciprocal_odds {p n m₀ m₁ m₂ m₃ t : ℝ}
    (ht : t ≠ 0) (hM : wdaWallCrossing_booking m₀ m₁ m₂ m₃ t ≠ 0)
    (hrev : wdaWallCrossing_booking m₃ m₂ m₁ m₀ (1 / t) ≠ 0) :
    3 * (t * (p - n * t)) / wdaWallCrossing_booking m₀ m₁ m₂ m₃ t =
      -(3 * ((1 / t) * (n - p * (1 / t))) /
        wdaWallCrossing_booking m₃ m₂ m₁ m₀ (1 / t)) := by
  rw [← neg_div, div_eq_div_iff hM hrev]
  unfold wdaWallCrossing_booking
  field_simp
  ring

end TurningPoints

end CDFT
