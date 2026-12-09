import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic

/-! Reflection and integral bounds for the additive hard-sphere benchmark.
SymPy: wall_third_virial_hard_spheres.py. -/

namespace CDFT

open Set MeasureTheory

/-- Below a plane at nonnegative height, membership of the reflected
point in the centered ball implies membership of the original point.
SymPy: wall_third_virial_hard_spheres.py (reflected squared distance). -/
theorem wdaHsPlane_reflectedBall {s z r2 b : ℝ} (hs : 0 ≤ s) (hz : z ≤ s)
    (hb : r2 + (2 * s - z) ^ 2 ≤ b ^ 2) : r2 + z ^ 2 ≤ b ^ 2 := by
  nlinarith only [hb, mul_nonneg hs (sub_nonneg.mpr hz)]

/-- A nonpositive median-volume slope with linear debit implies a
quadratic deficit from its value at zero.
SymPy: wall_third_virial_hard_spheres.py (quadratic volume bound). -/
theorem wdaHsPlane_median_deficit {p q : ℝ → ℝ} {L d : ℝ}
    (hd : 0 ≤ d) (hp : ContinuousOn p (Icc 0 d))
    (hderiv : ∀ x ∈ Ioo 0 d, HasDerivAt p (q x) x)
    (hslope : ∀ x ∈ Ioo 0 d, -(L * x) ≤ q x ∧ q x ≤ 0)
    {x : ℝ} (hx : x ∈ Icc 0 d) : 0 ≤ p 0 - p x ∧ p 0 - p x ≤ L / 2 * x ^ 2 := by
  have hz : (0 : ℝ) ∈ Icc 0 d := ⟨le_rfl, hd⟩
  have hp' : ∀ t ∈ interior (Icc (0 : ℝ) d), HasDerivAt p (q t) t := by
    simpa only [interior_Icc] using hderiv
  have hq' : ∀ t ∈ interior (Icc (0 : ℝ) d), -(L * t) ≤ q t ∧ q t ≤ 0 := by
    simpa only [interior_Icc] using hslope
  have hanti := antitoneOn_of_deriv_nonpos (convex_Icc 0 d) hp
    (fun t ht ↦ (hp' t ht).differentiableAt.differentiableWithinAt)
    (fun t ht ↦ by rw [(hp' t ht).deriv]; exact (hq' t ht).2)
  let f : ℝ → ℝ := fun t ↦ p t + L / 2 * t ^ 2
  have hf (t : ℝ) (ht : t ∈ interior (Icc (0 : ℝ) d)) :
      HasDerivAt f (q t + L * t) t := by
    have hpoly : HasDerivAt (fun t : ℝ ↦ L / 2 * t ^ 2) (L / 2 * (2 * t)) t := by
      simpa using (hasDerivAt_pow 2 t).const_mul (L / 2)
    rw [← mul_assoc, div_mul_cancel₀ _ (by norm_num : (2 : ℝ) ≠ 0)] at hpoly
    exact (hp' t ht).add hpoly
  have hfc : ContinuousOn f (Icc 0 d) :=
    hp.add ((continuous_const.mul (continuous_id.pow 2)).continuousOn)
  have hmono := monotoneOn_of_deriv_nonneg (convex_Icc 0 d) hfc
    (fun t ht ↦ (hf t ht).differentiableAt.differentiableWithinAt)
    (fun t ht ↦ by rw [(hf t ht).deriv]; linarith only [(hq' t ht).1])
  have h := hmono hz hx hx.1
  change p 0 + L / 2 * 0 ^ 2 ≤ p x + L / 2 * x ^ 2 at h
  exact ⟨sub_nonneg.mpr (hanti hz hx hx.1), by nlinarith only [h]⟩

/-- Integrating the pointwise median-volume deficit gives a cubic
finite-offset bound. SymPy: wall_third_virial_hard_spheres.py. -/
theorem wdaHsPlane_integrated_deficit {p : ℝ → ℝ} {L d : ℝ}
    (hd : 0 ≤ d) (hp : ContinuousOn p (Icc 0 d))
    (h : ∀ x ∈ Icc 0 d, 0 ≤ p 0 - p x ∧ p 0 - p x ≤ L / 2 * x ^ 2) :
    0 ≤ (∫ x in 0..d, p 0 - p x) ∧ (∫ x in 0..d, p 0 - p x) ≤ L * d ^ 3 / 6 := by
  have hi : IntervalIntegrable (fun x ↦ p 0 - p x) volume 0 d :=
    (continuousOn_const.sub hp).intervalIntegrable_of_Icc hd
  have hb : IntervalIntegrable (fun x : ℝ ↦ L / 2 * x ^ 2) volume 0 d :=
    (continuous_const.mul (continuous_id.pow 2)).intervalIntegrable _ _
  have hl := intervalIntegral.integral_mono_on hd intervalIntegrable_const hi
    (fun x hx ↦ (h x hx).1)
  have hu := intervalIntegral.integral_mono_on hd hi hb (fun x hx ↦ (h x hx).2)
  have heq : (∫ x in 0..d, L / 2 * x ^ 2) = L * d ^ 3 / 6 := by
    rw [intervalIntegral.integral_const_mul, integral_pow]
    ring
  exact ⟨by simpa using hl, hu.trans_eq heq⟩

/-- The median contribution is odd in the signed offset. The cubic
error raises the correction for a positive offset and lowers it for
a negative offset. SymPy: wall_third_virial_hard_spheres.py. -/
theorem wdaHsPlane_signed_correction {p : ℝ → ℝ} {L d c : ℝ}
    (hd : 0 ≤ d) (hp : ContinuousOn p (Icc 0 d)) (heven : ∀ x, p (-x) = p x)
    (h : ∀ x ∈ Icc 0 d, 0 ≤ p 0 - p x ∧ p 0 - p x ≤ L / 2 * x ^ 2) :
    ∃ e : ℝ, 0 ≤ e ∧ e ≤ L * d ^ 3 / 24 ∧
      -(∫ x in 0..d, p x - c) / 4 = -d * (p 0 - c) / 4 + e ∧
      -(∫ x in 0..(-d), p x - c) / 4 = d * (p 0 - c) / 4 - e := by
  have hh := wdaHsPlane_integrated_deficit hd hp h
  have hi : IntervalIntegrable p volume 0 d := hp.intervalIntegrable_of_Icc hd
  let g : ℝ → ℝ := fun x ↦ p x - c
  have hflip : (∫ x in 0..d, g x) = ∫ x in -d..0, g x := by
    simpa [g, heven] using (intervalIntegral.integral_comp_neg (f := g) (a := 0) (b := d))
  have hneg : (∫ x in 0..(-d), g x) = -(∫ x in 0..d, g x) := by
    rw [intervalIntegral.integral_symm (-d) 0, ← hflip]
  refine ⟨(∫ x in 0..d, p 0 - p x) / 4,
    by linarith only [hh.1], by linarith only [hh.2], ?_, ?_⟩
  · rw [intervalIntegral.integral_sub hi intervalIntegrable_const,
      intervalIntegral.integral_sub intervalIntegrable_const hi]
    simp only [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    ring
  · change -(∫ x in 0..(-d), g x) / 4 =
      d * (p 0 - c) / 4 - (∫ x in 0..d, p 0 - p x) / 4
    rw [hneg]
    dsimp [g]
    rw [intervalIntegral.integral_sub hi intervalIntegrable_const,
      intervalIntegral.integral_sub intervalIntegrable_const hi]
    simp only [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    ring

end CDFT
