import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Abel

/-!
# Remainder transfer for tensor Hermite interpolation

The numerical inputs are derivative remainder bounds and the absolute
weights of the derivative evaluation functional.

SymPy: `check_hermite_remainder.py`.
-/

namespace CDFT

/-- Polynomial reproduction allows the nodal Taylor remainders to be
passed directly through the interpolation weights. The same estimate
transfers error in the stored nodal jets. -/
theorem hermiteWeightedRemainder
    {ι : Type*} (s : Finset ι) (w remainder bound : ι → ℝ)
    (hbound : ∀ i ∈ s, |remainder i| ≤ bound i) :
    |∑ i ∈ s, w i * remainder i| ≤ ∑ i ∈ s, |w i| * bound i := by
  calc
    _ ≤ ∑ i ∈ s, |w i * remainder i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ _ := Finset.sum_le_sum fun i hi => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hbound i hi) (abs_nonneg _)

/-- The interpolation error can be split in either order of coordinate
interpolation. Each split gives an upper bound. -/
theorem hermiteTensorRemainder_min
    (exact interp throughX throughY bx bxy bY byx : ℝ)
    (hx : |exact - throughX| ≤ bx) (hxy : |throughX - interp| ≤ bxy)
    (hy : |exact - throughY| ≤ bY) (hyx : |throughY - interp| ≤ byx) :
    |exact - interp| ≤ min (bx + bxy) (bY + byx) := by
  refine le_min ?_ ?_
  · have hs : exact - interp = (exact - throughX) + (throughX - interp) := by
      rw [sub_add_sub_cancel]
    rw [hs]
    exact (abs_add_le _ _).trans (add_le_add hx hxy)
  · have hs : exact - interp = (exact - throughY) + (throughY - interp) := by
      rw [sub_add_sub_cancel]
    rw [hs]
    exact (abs_add_le _ _).trans (add_le_add hy hyx)

/-- Split subtraction and storage from coordinate rounding. The
quadratic has zero contribution with the nominal node coordinates for a
third derivative. Its exact jet at the realized coordinates can be
restored before attributing rounding to the stored tail data.

Exact check: `check_hermite_arithmetic.py`. -/
theorem hermiteQuadraticStorageSplit
    {ι : Type*} (s : Finset ι) (weight stored raw nominal realized : ι → ℝ)
    (hquad : ∑ i ∈ s, weight i * nominal i = 0) :
    (∑ i ∈ s, weight i * stored i) - (∑ i ∈ s, weight i * raw i) =
      (∑ i ∈ s, weight i * (stored i + realized i - raw i)) -
      (∑ i ∈ s, weight i * (realized i - nominal i)) := by
  simp only [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib, hquad]
  abel

end CDFT
