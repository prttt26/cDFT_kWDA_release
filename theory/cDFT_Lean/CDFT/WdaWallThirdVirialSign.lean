import CDFT.WdaWallThirdVirialTail

/-! Weighted midpoint cancellation for the staggered-wall sign certificate.
SymPy: wall_third_virial_sign.py. -/

namespace CDFT

open MeasureTheory Set
open scoped Interval

private theorem midpoint_abs_integral {a b : ℝ} (hab : a ≤ b) :
    (∫ x in a..b, |x - (a + b) / 2|) = (b - a) ^ 2 / 4 := by
  let m := (a + b) / 2
  have ham : a ≤ m := by dsimp [m]; linarith
  have hmb : m ≤ b := by dsimp [m]; linarith
  have hc : Continuous (fun x : ℝ ↦ |x - m|) := (continuous_id.sub continuous_const).abs
  have hleft : (∫ x in a..m, |x - m|) = ∫ x in a..m, m - x := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le ham] at hx
    change |x - m| = m - x
    rw [abs_of_nonpos (sub_nonpos.mpr hx.2)]
    ring
  have hright : (∫ x in m..b, |x - m|) = ∫ x in m..b, x - m := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [uIcc_of_le hmb] at hx
    change |x - m| = x - m
    rw [abs_of_nonneg (sub_nonneg.mpr hx.1)]
  have hid (u v : ℝ) : IntervalIntegrable (fun x : ℝ ↦ x) volume u v :=
    (continuous_id : Continuous (fun x : ℝ ↦ x)).intervalIntegrable u v
  change (∫ x in a..b, |x - m|) = _
  rw [← intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable a m)
    (hc.intervalIntegrable m b), hleft, hright,
    intervalIntegral.integral_sub intervalIntegrable_const (hid a m),
    intervalIntegral.integral_sub (hid m b) intervalIntegrable_const,
    integral_id, integral_id]
  simp only [intervalIntegral.integral_const, smul_eq_mul]
  dsimp [m]
  ring

/-- Midpoint cancellation with an exactly integrated signed radial weight.
The unweighted error bound applies to the second factor, and the weight
can vary by V around its midpoint. SymPy: wall_third_virial_sign.py. -/
theorem wdaWallSign_weighted_midpoint {f g : ℝ → ℝ} {a b E V L : ℝ}
    (hab : a ≤ b) (hf : ContinuousOn f (Icc a b)) (hg : ContinuousOn g (Icc a b))
    (hV : 0 ≤ V)
    (hb : |(∫ x in a..b, g x) - (b - a) * g ((a + b) / 2)| ≤ E)
    (hfv : ∀ x ∈ Icc a b, |f x - f ((a + b) / 2)| ≤ V)
    (hgl : ∀ x ∈ Icc a b, |g x - g ((a + b) / 2)| ≤ L * |x - (a + b) / 2|) :
    |(∫ x in a..b, f x * g x) - g ((a + b) / 2) * (∫ x in a..b, f x)|
      ≤ |f ((a + b) / 2)| * E + V * L * (b - a) ^ 2 / 4 := by
  let m := (a + b) / 2
  let d : ℝ → ℝ := fun x ↦ g x - g m
  let r : ℝ → ℝ := fun x ↦ (f x - f m) * d x
  have hd : ContinuousOn d (Icc a b) := hg.sub continuousOn_const
  have hr : ContinuousOn r (Icc a b) := (hf.sub continuousOn_const).mul hd
  have fi := hf.intervalIntegrable_of_Icc (μ := volume) hab
  have gi := hg.intervalIntegrable_of_Icc (μ := volume) hab
  have di := hd.intervalIntegrable_of_Icc (μ := volume) hab
  have ri := hr.intervalIntegrable_of_Icc (μ := volume) hab
  have hi : (∫ x in a..b, f x * g x) - g m * (∫ x in a..b, f x) =
      ∫ x in a..b, f x * d x := by
    have hprod : IntervalIntegrable (fun x ↦ f x * g x) volume a b :=
      (hf.mul hg).intervalIntegrable_of_Icc hab
    rw [← intervalIntegral.integral_const_mul (g m) f,
      ← intervalIntegral.integral_sub hprod (fi.const_mul (g m))]
    apply intervalIntegral.integral_congr
    intro x _
    dsimp [d]
    ring
  have he : (∫ x in a..b, f x * d x) = (∫ x in a..b, r x) + f m * (∫ x in a..b, d x) := by
    rw [← intervalIntegral.integral_const_mul (f m) d,
      ← intervalIntegral.integral_add ri (di.const_mul _)]
    apply intervalIntegral.integral_congr
    intro x _
    dsimp [r]
    ring
  have hbd : |∫ x in a..b, d x| ≤ E := by
    dsimp [d]
    rw [intervalIntegral.integral_sub gi intervalIntegrable_const, intervalIntegral.integral_const,
      smul_eq_mul]
    exact hb
  have hbound (x : ℝ) (hx : x ∈ Icc a b) : |r x| ≤ (V * L) * |x - m| := by
    dsimp [r, d]
    rw [abs_mul, mul_assoc]
    exact mul_le_mul (hfv x hx) (hgl x hx) (abs_nonneg _) hV
  have hupper : IntervalIntegrable (fun x : ℝ ↦ (V * L) * |x - m|) volume a b :=
    (continuous_const.mul (continuous_id.sub continuous_const).abs).intervalIntegrable _ _
  have hri : |∫ x in a..b, r x| ≤ V * L * (b - a) ^ 2 / 4 := by
    have hx := intervalIntegral.norm_integral_le_integral_norm (f := r) (μ := volume) hab
    simp only [Real.norm_eq_abs] at hx
    have hy := intervalIntegral.integral_mono_on hab (hr.abs.intervalIntegrable_of_Icc hab)
      hupper hbound
    rw [intervalIntegral.integral_const_mul, midpoint_abs_integral hab] at hy
    linarith only [hx, hy]
  change |(∫ x in a..b, f x * g x) - g m * (∫ x in a..b, f x)| ≤ _
  rw [hi, he]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul]
  have hh := mul_le_mul_of_nonneg_left hbd (abs_nonneg (f m))
  linarith only [hh, hri]

end CDFT
