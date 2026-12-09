import CDFT.WdaWallThirdVirialHardSpheres

/-! Reflection bounds and the finite-offset remainder of a signed Mayer
triangle. SymPy: wall_third_virial_tail.py. -/

namespace CDFT

open MeasureTheory Set

/-- The imbalance of a ball cut at a nonnegative height is bounded by
the equatorial area times twice the shift.
SymPy: wall_third_virial_tail.py (reflection layer). -/
theorem wdaWallTail_layer_cap {r s : ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s) :
    2 * Real.pi * (r ^ 2 * min r s - (min r s) ^ 3 / 3) ≤
      2 * Real.pi * r ^ 2 * s := by
  have hz : 0 ≤ min r s := le_min hr hs
  have hpow : 0 ≤ (min r s) ^ 3 := pow_nonneg hz _
  have hdiff := mul_le_mul_of_nonneg_left (min_le_right r s) (sq_nonneg r)
  have hrhs : r ^ 2 * min r s - (min r s) ^ 3 / 3 ≤ r ^ 2 * s := by
    linarith only [hpow, hdiff]
  simpa only [mul_assoc] using
    mul_le_mul_of_nonneg_left hrhs (by positivity : 0 ≤ 2 * Real.pi)

/-- In a reflection difference only the reflected leg changes. Splitting
full Mayer into core and tail gives three separate variation bounds.
SymPy: wall_third_virial_tail.py (signed tail difference). -/
theorem wdaWallTail_triangle_difference (f g h a b c p q : ℝ) :
    f * (g - h) * p - a * (b - c) * q =
      (f - a) * (g - h) * p + a * ((g - b) - (h - c)) * p +
        a * (b - c) * (p - q) := by
  ring

/-- The hard-sphere one-sided comparison applies to a signed median mass
after subtracting a matching quadratic.
SymPy: wall_third_virial_tail.py (quadratic median bound). -/
theorem wdaWallTail_median_deviation {p q : ℝ → ℝ} {L d : ℝ}
    (hd : 0 ≤ d) (hp : ContinuousOn p (Icc 0 d))
    (hderiv : ∀ x ∈ Ioo 0 d, HasDerivAt p (q x) x)
    (hslope : ∀ x ∈ Ioo 0 d, |q x| ≤ L * x)
    {x : ℝ} (hx : x ∈ Icc 0 d) : |p x - p 0| ≤ L / 2 * x ^ 2 := by
  let f : ℝ → ℝ := fun z ↦ p z - L / 2 * z ^ 2
  have hf : ContinuousOn f (Icc 0 d) :=
    hp.sub ((continuous_const.mul (continuous_id.pow 2)).continuousOn)
  have hf' (z : ℝ) (hz : z ∈ Ioo 0 d) : HasDerivAt f (q z - L * z) z := by
    have hpoly : HasDerivAt (fun t : ℝ ↦ L / 2 * t ^ 2) (L / 2 * (2 * z)) z := by
      simpa using (hasDerivAt_pow 2 z).const_mul (L / 2)
    rw [← mul_assoc, div_mul_cancel₀ _ (by norm_num : (2 : ℝ) ≠ 0)] at hpoly
    exact (hderiv z hz).sub hpoly
  have hs (z : ℝ) (hz : z ∈ Ioo 0 d) : -((2 * L) * z) ≤ q z - L * z ∧ q z - L * z ≤ 0 := by
    obtain ⟨hlo, hhi⟩ := abs_le.mp (hslope z hz)
    constructor <;> nlinarith only [hlo, hhi]
  have h := wdaHsPlane_median_deficit hd hf hf' hs hx
  change 0 ≤ (p 0 - L / 2 * 0 ^ 2) - (p x - L / 2 * x ^ 2) ∧
    (p 0 - L / 2 * 0 ^ 2) - (p x - L / 2 * x ^ 2) ≤ (2 * L) / 2 * x ^ 2 at h
  exact abs_le.mpr ⟨by nlinarith only [h.2], by nlinarith only [h.1]⟩

/-- Integrating the quadratic variation of an even median mass gives a
cubic error at either signed offset.
SymPy: wall_third_virial_tail.py (integrated remainder). -/
theorem wdaWallTail_offset_remainder {p : ℝ → ℝ} {L δ : ℝ}
    (hp : ContinuousOn p (Icc 0 |δ|)) (heven : ∀ x, p (-x) = p x)
    (h : ∀ x ∈ Icc 0 |δ|, |p x - p 0| ≤ L / 2 * x ^ 2) :
    |(∫ x in 0..δ, p x - p 0) / 4| ≤ L * |δ| ^ 3 / 24 := by
  let g : ℝ → ℝ := fun t ↦ p t - p 0
  have hd : 0 ≤ |δ| := abs_nonneg _
  have hi : IntervalIntegrable (fun t ↦ |g t|) volume 0 |δ| :=
    ((hp.sub continuousOn_const).abs).intervalIntegrable_of_Icc hd
  have hb : IntervalIntegrable (fun t : ℝ ↦ L / 2 * t ^ 2) volume 0 |δ| :=
    (continuous_const.mul (continuous_id.pow 2)).intervalIntegrable _ _
  have hem : (∫ t in 0..|δ|, L / 2 * t ^ 2) = L * |δ| ^ 3 / 6 := by
    rw [intervalIntegral.integral_const_mul, integral_pow]
    ring
  have hmain : |∫ t in 0..|δ|, g t| ≤ L * |δ| ^ 3 / 6 := by
    have ht := intervalIntegral.norm_integral_le_integral_norm (f := g) (μ := volume) hd
    simp only [Real.norm_eq_abs] at ht
    exact ht.trans ((intervalIntegral.integral_mono_on hd hi hb h).trans_eq hem)
  change |(∫ t in 0..δ, g t) / 4| ≤ L * |δ| ^ 3 / 24
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
  rcases le_total 0 δ with hpos | hneg
  · rw [abs_of_nonneg hpos] at hmain ⊢
    linarith only [hmain]
  · have hflip : (∫ t in 0..(-δ), g t) = ∫ t in δ..0, g t := by
      simpa [g, heven] using
        (intervalIntegral.integral_comp_neg (f := g) (a := 0) (b := -δ))
    have hswap : (∫ t in 0..(-δ), g t) = -(∫ t in 0..δ, g t) :=
      hflip.trans (intervalIntegral.integral_symm 0 δ)
    rw [abs_of_nonpos hneg, hswap, abs_neg] at hmain
    rw [abs_of_nonpos hneg]
    linarith only [hmain]

/-- After division by the square of the composition odds, the derivative
of the downward ratio shift has a strictly decreasing sign function.
The constant middle coefficient may have either sign.
SymPy: wall_third_virial_tail.py (composition maximum). -/
theorem wdaWallTail_composition_signal_strict {m0 m3 w1 w2 C x y : ℝ}
    (hm0 : 0 < m0) (hm3 : 0 < m3) (hw1 : 0 < w1) (hw2 : 0 < w2)
    (hx : 0 < x) (hxy : x < y) :
    w1 * m0 / y ^ 2 + 2 * w2 * m0 / y + C - 2 * w1 * m3 * y - w2 * m3 * y ^ 2 <
      w1 * m0 / x ^ 2 + 2 * w2 * m0 / x + C - 2 * w1 * m3 * x - w2 * m3 * x ^ 2 := by
  have hy := hx.trans hxy
  have hsq : x ^ 2 ≤ y ^ 2 := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hxy.le) (add_nonneg hx.le hy.le)]
  have h1 := one_div_le_one_div_of_le hx hxy.le
  have h2 := one_div_le_one_div_of_le (by positivity : 0 < x ^ 2) hsq
  have h3 := mul_lt_mul_of_pos_left hxy (by positivity : 0 < 2 * w1 * m3)
  have h4 := mul_le_mul_of_nonneg_left hsq (by positivity : 0 ≤ w2 * m3)
  have h5 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * w2 * m0)
  have h6 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ w1 * m0)
  simp only [div_eq_mul_inv, one_mul] at h5 h6 ⊢
  linarith only [h3, h4, h5, h6]

end CDFT
