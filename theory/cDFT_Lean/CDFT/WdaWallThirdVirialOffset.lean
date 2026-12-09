import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic

/-! The three-particle translation lengths for a planar wall with
species-dependent exclusion planes. SymPy: wall_third_virial_offset.py. -/

namespace CDFT

open MeasureTheory

/-- Median of the three axial thresholds for shifting a triangle through a wall. -/
def wdaWallThirdMedian (x y z : ℝ) : ℝ :=
  max (min x y) (max (min y z) (min z x))

/-- Half of the two-wall-site length minus one quarter of the one-wall-site
length, after averaging the six permutations of a labelled triangle. -/
noncomputable def wdaWallThirdOffset (x y z : ℝ) : ℝ :=
  (max (min y z - x) 0 + max (min z x - y) 0 + max (min x y - z) 0) / 6
    - (|x - y| + |y - z| + |z - x|) / 24

private theorem positive_pair (x y : ℝ) :
    max (y - x) 0 + max (x - y) 0 = |x - y| := by
  rcases le_total x y with h | h
  · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h),
      abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h),
      abs_of_nonneg (sub_nonneg.mpr h)]
    ring

/-- Summing the six labelled bookings and dividing by six gives
the symmetric one-wall and two-wall contributions to the correction.
SymPy: wall_third_virial_offset.py (six exact bookings). -/
theorem wdaWallThirdOffset_booking_sum (x y z : ℝ) :
    wdaWallThirdOffset x y z =
      (2 * (2 * (max (min y z - x) 0 + max (min z x - y) 0 + max (min x y - z) 0)) -
        ((max (y - x) 0 + max (x - y) 0) + (max (z - y) 0 + max (y - z) 0) +
        (max (x - z) 0 + max (z - x) 0))) / 24 := by
  rw [positive_pair x y, positive_pair y z, positive_pair z x]
  unfold wdaWallThirdOffset
  ring

private theorem median_sorted {x y z : ℝ} (hxy : x ≤ y) (hyz : y ≤ z) :
    wdaWallThirdMedian x y z = y := by
  have hxz := hxy.trans hyz
  simp [wdaWallThirdMedian, min_eq_left hxy, min_eq_left hyz, min_eq_right hxz,
    max_eq_left (show x ≤ y from hxy), max_eq_right hxy]

private theorem offset_sorted {x y z : ℝ} (hxy : x ≤ y) (hyz : y ≤ z) :
    wdaWallThirdOffset x y z = (2 * y - x - z) / 12 := by
  have hxz := hxy.trans hyz
  rw [wdaWallThirdOffset, min_eq_left hyz, min_eq_right hxz, min_eq_left hxy,
    max_eq_left (sub_nonneg.mpr hxy), max_eq_right (sub_nonpos.mpr hxy),
    max_eq_right (sub_nonpos.mpr hxz), abs_of_nonpos (sub_nonpos.mpr hxy),
    abs_of_nonpos (sub_nonpos.mpr hyz), abs_of_nonneg (sub_nonneg.mpr hxz)]
  ring

private theorem med_extrema_sorted {x y z : ℝ} (hxy : x ≤ y) (hyz : y ≤ z) :
    wdaWallThirdMedian x y z + min x (min y z) + max x (max y z) = x + y + z := by
  rw [median_sorted hxy hyz, min_eq_left hyz, min_eq_left hxy,
    max_eq_right hyz, max_eq_right (hxy.trans hyz)]
  ring

private theorem median_offset_identities (x y z : ℝ) :
    wdaWallThirdOffset x y z = (3 * wdaWallThirdMedian x y z - (x + y + z)) / 12 ∧
    wdaWallThirdMedian x y z + min x (min y z) + max x (max y z) = x + y + z := by
  have sorted (a b c : ℝ) (hab : a ≤ b) (hbc : b ≤ c) :
      wdaWallThirdOffset a b c = (3 * wdaWallThirdMedian a b c - (a + b + c)) / 12 ∧
      wdaWallThirdMedian a b c + min a (min b c) + max a (max b c) = a + b + c := by
    refine ⟨?_, med_extrema_sorted hab hbc⟩
    rw [offset_sorted hab hbc, median_sorted hab hbc]
    ring
  rcases le_total x y with hxy | hyx
  · rcases le_total y z with hyz | hzy
    · exact sorted x y z hxy hyz
    · rcases le_total x z with hxz | hzx
      · simpa [wdaWallThirdOffset, wdaWallThirdMedian, min_comm, max_comm, max_left_comm,
          min_left_comm, min_assoc, max_assoc, add_comm, add_left_comm, add_assoc,
          abs_sub_comm] using sorted x z y hxz hzy
      · simpa [wdaWallThirdOffset, wdaWallThirdMedian, min_comm, max_comm, max_left_comm,
          min_left_comm, min_assoc, max_assoc, add_comm, add_left_comm, add_assoc,
          abs_sub_comm] using sorted z x y hzx hxy
  · rcases le_total x z with hxz | hzx
    · simpa [wdaWallThirdOffset, wdaWallThirdMedian, min_comm, max_comm, max_left_comm,
        min_left_comm, min_assoc, max_assoc, add_comm, add_left_comm, add_assoc,
        abs_sub_comm] using sorted y x z hyx hxz
    · rcases le_total y z with hyz | hzy
      · simpa [wdaWallThirdOffset, wdaWallThirdMedian, min_comm, max_comm, max_left_comm,
          min_left_comm, min_assoc, max_assoc, add_comm, add_left_comm, add_assoc,
          abs_sub_comm] using sorted y z x hyz hzx
      · simpa [wdaWallThirdOffset, wdaWallThirdMedian, min_comm, max_comm, max_left_comm,
          min_left_comm, min_assoc, max_assoc, add_comm, add_left_comm, add_assoc,
          abs_sub_comm] using sorted z y x hzy hyx

/-- The exact difference from the common-plane three-quarter rule is the
median minus the mean of the translated triangle's thresholds, divided by four.
SymPy: wall_third_virial_offset.py (permutation-averaged lengths). -/
theorem wdaWallThirdOffset_median (x y z : ℝ) :
    wdaWallThirdOffset x y z = (3 * wdaWallThirdMedian x y z - (x + y + z)) / 12 :=
  (median_offset_identities x y z).1

/-- Reflection reverses the signed correction. A reflection-invariant
triangle distribution therefore has zero correction at a common plane.
SymPy: wall_third_virial_offset.py (oddness under reflection). -/
theorem wdaWallThirdOffset_neg (x y z : ℝ) :
    wdaWallThirdOffset (-x) (-y) (-z) = -wdaWallThirdOffset x y z := by
  have h := (median_offset_identities (-x) (-y) (-z)).2
  simp only [min_neg_neg, max_neg_neg] at h
  rw [wdaWallThirdOffset_median, wdaWallThirdOffset_median]
  linarith only [h, (median_offset_identities x y z).2]

private theorem median_mono {x y z x' y' z' : ℝ}
    (hx : x ≤ x') (hy : y ≤ y') (hz : z ≤ z') :
    wdaWallThirdMedian x y z ≤ wdaWallThirdMedian x' y' z' :=
  max_le_max (min_le_min hx hy) (max_le_max (min_le_min hy hz) (min_le_min hz hx))

private theorem median_shift (x y z d : ℝ) :
    wdaWallThirdMedian (x + d) (y + d) (z + d) = wdaWallThirdMedian x y z + d := by
  simp [wdaWallThirdMedian, min_add_add_right, max_add_add_right]

/-- The correction changes by at most one sixth of the spread of the
three offsets. Equal offsets are immaterial.
SymPy: wall_third_virial_offset.py (offset bound and sharp example). -/
theorem wdaWallThirdOffset_shift_bound (x y z a b c : ℝ) :
    |wdaWallThirdOffset (x + a) (y + b) (z + c) - wdaWallThirdOffset x y z|
      ≤ (max a (max b c) - min a (min b c)) / 6 := by
  let l := min a (min b c)
  let u := max a (max b c)
  have la : l ≤ a := min_le_left _ _
  have lb : l ≤ b := (min_le_right _ _).trans (min_le_left _ _)
  have lc : l ≤ c := (min_le_right _ _).trans (min_le_right _ _)
  have au : a ≤ u := le_max_left _ _
  have bu : b ≤ u := (le_max_left _ _).trans (le_max_right _ _)
  have cu : c ≤ u := (le_max_right _ _).trans (le_max_right _ _)
  have low := median_mono (add_le_add_right la x) (add_le_add_right lb y) (add_le_add_right lc z)
  have high := median_mono (add_le_add_right au x) (add_le_add_right bu y) (add_le_add_right cu z)
  rw [median_shift] at low high
  have lowerSum : u + 2 * l ≤ a + b + c := by
    have hj : u ≤ a + b + c - 2 * l :=
      max_le (by linarith only [lb, lc])
        (max_le (by linarith only [la, lc]) (by linarith only [la, lb]))
    linarith only [hj]
  have upperSum : a + b + c ≤ l + 2 * u := by
    have hj : a + b + c - 2 * u ≤ l :=
      le_min (by linarith only [bu, cu])
        (le_min (by linarith only [au, cu]) (by linarith only [au, bu]))
    linarith only [hj]
  rw [wdaWallThirdOffset_median, wdaWallThirdOffset_median]
  change |(3 * wdaWallThirdMedian (x + a) (y + b) (z + c) -
    (x + a + (y + b) + (z + c))) / 12 - (3 * wdaWallThirdMedian x y z - (x + y + z)) / 12|
      ≤ (u - l) / 6
  exact abs_le.mpr ⟨by linarith only [low, upperSum], by linarith only [high, lowerSum]⟩

/-- With unchanged ordering the response is exactly linear in the
offsets, with weight 2 for the middle particle and -1 for each other
particle. SymPy: wall_third_virial_offset.py (fixed ordering). -/
theorem wdaWallThirdOffset_fixed_order {x y z a b c : ℝ}
    (hxy : x ≤ y) (hyz : y ≤ z) (hxy' : x + a ≤ y + b) (hyz' : y + b ≤ z + c) :
    wdaWallThirdOffset (x + a) (y + b) (z + c) - wdaWallThirdOffset x y z
      = (2 * b - a - c) / 12 := by
  rw [offset_sorted hxy' hyz', offset_sorted hxy hyz]
  ring

/-- The aligned-plane correction integrates to zero for an even weight and
the odd thresholds of a measure-preserving reflection.
SymPy: wall_third_virial_offset.py (paired triangles). -/
theorem wdaWallThirdOffset_integral_aligned {X : Type*} [MeasurableSpace X]
    {μ : Measure X} (e : X ≃ᵐ X) (he : MeasurePreserving e μ μ) (w x y z : X → ℝ)
    (hw : ∀ p, w (e p) = w p) (hx : ∀ p, x (e p) = -x p)
    (hy : ∀ p, y (e p) = -y p) (hz : ∀ p, z (e p) = -z p) :
    (∫ p, w p * wdaWallThirdOffset (x p) (y p) (z p) ∂μ) = 0 := by
  let f : X → ℝ := fun p ↦ w p * wdaWallThirdOffset (x p) (y p) (z p)
  have hodd (p : X) : f (e p) = -f p := by
    simp [f, hw, hx, hy, hz, wdaWallThirdOffset_neg]
  have hp : (∫ p, f p ∂μ) = -(∫ p, f p ∂μ) := by
    calc
      (∫ p, f p ∂μ) = ∫ p, f (e p) ∂μ := (he.integral_comp' f).symm
      _ = ∫ p, -f p ∂μ := integral_congr_ae (Filter.Eventually.of_forall hodd)
      _ = -(∫ p, f p ∂μ) := integral_neg _
  change (∫ p, f p ∂μ) = 0
  linarith only [hp]

/-- Integrating over triangle geometries transfers the spread bound with
the absolute integral of the signed triangle weight.
SymPy: wall_third_virial_offset.py (weighted offset bound). -/
theorem wdaWallThirdOffset_integral_bound {X : Type*} [MeasurableSpace X]
    {μ : Measure X} (w x y z a b c : X → ℝ) (D : ℝ)
    (hD : ∀ p, max (a p) (max (b p) (c p)) - min (a p) (min (b p) (c p)) ≤ D)
    (hw : Integrable w μ)
    (hint : Integrable (fun p ↦ w p * (wdaWallThirdOffset (x p + a p)
        (y p + b p) (z p + c p) - wdaWallThirdOffset (x p) (y p) (z p))) μ) :
    |∫ p, w p * (wdaWallThirdOffset (x p + a p) (y p + b p) (z p + c p) -
        wdaWallThirdOffset (x p) (y p) (z p)) ∂μ| ≤ (D / 6) * ∫ p, |w p| ∂μ := by
  let f : X → ℝ := fun p ↦ w p * (wdaWallThirdOffset (x p + a p) (y p + b p) (z p + c p)
    - wdaWallThirdOffset (x p) (y p) (z p))
  have hwabs : Integrable (fun p ↦ |w p|) μ := by simpa only [Real.norm_eq_abs] using hw.norm
  have hp (p : X) : |f p| ≤ (D / 6) * |w p| := by
    dsimp [f]
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right
      ((wdaWallThirdOffset_shift_bound (x p) (y p) (z p) (a p) (b p) (c p)).trans
        (div_le_div_of_nonneg_right (hD p) (by norm_num))) (abs_nonneg _)
  calc
    |∫ p, f p ∂μ| ≤ ∫ p, |f p| ∂μ := by
      simpa only [Real.norm_eq_abs] using norm_integral_le_integral_norm (μ := μ) f
    _ ≤ ∫ p, (D / 6) * |w p| ∂μ := integral_mono hint.abs (hwabs.const_mul _) hp
    _ = (D / 6) * ∫ p, |w p| ∂μ := integral_const_mul _ _

end CDFT
