import CDFT.WdaWallThirdVirialSign

/-! Composition inequalities for the full Mayer triangle at staggered wall planes.
SymPy: wall_third_virial_full.py. -/

namespace CDFT

/-- At pure composition the offset is zero. The remaining ordered-triplet
sum factors into a positive interior weight and an affine expression in
the CO₂ fraction. SymPy: wall_third_virial_full.py. -/
theorem wdaWallFull_mixed_factor (x d₁ d₂ : ℝ) :
    3 * (1 - x) ^ 2 * x * d₁ + 3 * (1 - x) * x ^ 2 * d₂ =
      3 * x * (1 - x) * ((1 - x) * d₁ + x * d₂) := by
  ring

/-- A decreasing affine upper envelope certifies a downward shift of the
full cubic ratio above its nonpositive reference fraction.
SymPy: wall_third_virial_full.py. -/
theorem wdaWallFull_ratio_lt_of_mixed_bounds
    {x x₀ d₁ d₂ u v a : ℝ} (hx : 0 < x) (hx' : x < 1) (hxx : x₀ < x)
    (h₁ : d₁ ≤ u) (h₂ : d₂ ≤ v) (hs : v < u)
    (h₀ : (1 - x₀) * u + x₀ * v ≤ 0) (ha : a < 0) :
    (3 / 4 : ℝ) + (3 * (1 - x) ^ 2 * x * d₁ + 3 * (1 - x) * x ^ 2 * d₂) / (-a) <
      3 / 4 := by
  have h₁' := mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr hx'.le)
  have h₂' := mul_le_mul_of_nonneg_left h₂ hx.le
  have hs' : (x - x₀) * (v - u) < 0 :=
    mul_neg_of_pos_of_neg (sub_pos.mpr hxx) (sub_neg.mpr hs)
  have hfactor : (1 - x) * d₁ + x * d₂ < 0 := by
    calc
      (1 - x) * d₁ + x * d₂ ≤ (1 - x) * u + x * v := add_le_add h₁' h₂'
      _ = ((1 - x₀) * u + x₀ * v) + (x - x₀) * (v - u) := by ring
      _ < 0 := add_neg_of_nonpos_of_neg h₀ hs'
  rw [wdaWallFull_mixed_factor]
  have hweight : 0 < 3 * x * (1 - x) := by positivity
  have hshift := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hweight hfactor) (neg_pos.mpr ha)
  linarith only [hshift]

/-- The rounded directed triplet bounds suffice at every CO₂ fraction
from 0.442 up to the pure endpoint. SymPy: wall_third_virial_full.py. -/
theorem wdaWallFull_ratio_lt_on_certified_range
    {x d₁ d₂ a : ℝ} (hx : 221 / 500 ≤ x) (hx' : x < 1)
    (h₁ : d₁ ≤ 1403 / 10 ^ 9) (h₂ : d₂ ≤ -1772 / 10 ^ 9) (ha : a < 0) :
    (3 / 4 : ℝ) + (3 * (1 - x) ^ 2 * x * d₁ + 3 * (1 - x) * x ^ 2 * d₂) / (-a) <
      3 / 4 := by
  refine wdaWallFull_ratio_lt_of_mixed_bounds (x₀ := 4419 / 10000)
    ?_ hx' ?_ h₁ h₂ ?_ ?_ ha
  · linarith only [hx]
  · linarith only [hx]
  · norm_num
  · norm_num

end CDFT
