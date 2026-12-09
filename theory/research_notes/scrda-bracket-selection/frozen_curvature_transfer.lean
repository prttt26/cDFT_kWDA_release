import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact scalar steps in the frozen scRDA certificates. The archive
enclosures and operator decomposition supply the hypotheses below. -/

open scoped BigOperators

namespace ScRDAFrozenCurvature

/-- An orthogonal decomposition transports a common Rayleigh floor by
addition. SymPy: `check_reduced_hessian_rank.py`. -/
theorem sectorSumLowerBound {ι : Type*} [Fintype ι]
    (floor : ℝ) (normSq value : ι → ℝ)
    (sectorBound : ∀ i, floor * normSq i ≤ value i) :
    floor * (∑ i, normSq i) ≤ ∑ i, value i := by
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => sectorBound i

/-- Compare the original ideal metric with the symmetric comparison
metric and deduct the operator discrepancy. SymPy:
`check_reduced_hessian_rank.py`. -/
theorem originalMetricLowerBound {a beta error metricError normSq symNormSq value symValue : ℝ}
    (ha : 0 ≤ a) (hnorm : 0 ≤ symNormSq)
    (hmetric : normSq ≤ (1 + metricError) * symNormSq)
    (hbeta : beta * symNormSq ≤ symValue)
    (hoperator : symValue - error * symNormSq ≤ value)
    (hbudget : a * (1 + metricError) ≤ beta - error) :
    a * normSq ≤ value := by
  calc
    a * normSq ≤ a * ((1 + metricError) * symNormSq) :=
      mul_le_mul_of_nonneg_left hmetric ha
    _ = (a * (1 + metricError)) * symNormSq := by ring
    _ ≤ (beta - error) * symNormSq := mul_le_mul_of_nonneg_right hbudget hnorm
    _ ≤ value := by rw [sub_mul]; linarith

/-- Finish the mass relaxation estimate by completing a square in the
size of the shape displacement. SymPy: `check_reduced_hessian_rank.py`. -/
theorem relaxedMassLowerBound {a s residualSq mass residual shape trial value : ℝ}
    (ha : 0 < a)
    (htrial : s * mass ^ 2 ≤ trial)
    (hres : residual ^ 2 ≤ residualSq * mass ^ 2)
    (hshape : trial + a * shape ^ 2 - 2 * residual * shape ≤ value) :
    (s - residualSq / a) * mass ^ 2 ≤ value := by
  have hcomplete : -(residual ^ 2) / a ≤ a * shape ^ 2 - 2 * residual * shape := by
    apply (div_le_iff₀ ha).2
    nlinarith [sq_nonneg (a * shape - residual)]
  have hdivide := div_le_div_of_nonneg_right hres ha.le
  calc
    (s - residualSq / a) * mass ^ 2 = s * mass ^ 2 - (residualSq * mass ^ 2) / a := by ring
    _ ≤ trial - residual ^ 2 / a := sub_le_sub htrial hdivide
    _ ≤ trial + a * shape ^ 2 - 2 * residual * shape := by
      rw [neg_div] at hcomplete
      linarith
    _ ≤ value := hshape

/-- The mixed entry of a positive semidefinite two-by-two correction is
bounded by half its trace. The two form tests are at `(1, ±1)`.
SymPy: `check_reduced_hessian_rank.py`. -/
theorem mixedCorrectionLeHalfTrace {a b c budget : ℝ}
    (hplus : 0 ≤ a + 2 * b + c) (hminus : 0 ≤ a - 2 * b + c)
    (htrace : a + c ≤ budget) :
    |b| ≤ budget / 2 :=
  abs_le.mpr ⟨by linarith, by linarith⟩

/-- Once a positive mixed stiffness and the determinant have been
enclosed, their quotient encloses the magnitude of the inverse's
mixed entry. SymPy: `check_reduced_hessian_rank.py`. -/
theorem mixedInverseMagnitudeBounds {b bLo bHi det detLo detHi : ℝ}
    (hbLo : 0 ≤ bLo) (hb : bLo ≤ b) (hbHi : b ≤ bHi)
    (hdetLo : 0 < detLo) (hdet : detLo ≤ det) (hdetHi : det ≤ detHi) :
    bLo / detHi ≤ b / det ∧ b / det ≤ bHi / detLo := by
  have hd : 0 < det := lt_of_lt_of_le hdetLo hdet
  have hdHi : 0 < detHi := lt_of_lt_of_le hd hdetHi
  have hbNonneg : 0 ≤ b := le_trans hbLo hb
  constructor
  · calc
      bLo / detHi ≤ b / detHi := div_le_div_of_nonneg_right hb hdHi.le
      _ ≤ b / det := (div_le_div_iff₀ hdHi hd).mpr
        (mul_le_mul_of_nonneg_left hdetHi hbNonneg)
  · calc
      b / det ≤ b / detLo := (div_le_div_iff₀ hd hdetLo).mpr
        (mul_le_mul_of_nonneg_left hdet hbNonneg)
      _ ≤ bHi / detLo := div_le_div_of_nonneg_right hbHi hdetLo.le

/-- Removing part of a positive wall consumes at most its operator
upper bound times the removed amplitude. SymPy: `check_reduced_hessian_rank.py`. -/
theorem wallScaledFloor {base wall normSq lower upper alpha : ℝ}
    (hfull : lower * normSq ≤ base + wall)
    (hwall : wall ≤ upper * normSq) (halpha : alpha ≤ 1) :
    (lower - (1 - alpha) * upper) * normSq ≤ base + alpha * wall := by
  have hbudget := mul_le_mul_of_nonneg_left hwall (sub_nonneg.mpr halpha)
  nlinarith [hfull, hbudget]

/-- A negative trial form remains negative at smaller wall amplitudes.
SymPy: `check_reduced_hessian_rank.py`. -/
theorem wallNegativeBelow {base wall tested alpha : ℝ}
    (hwall : 0 ≤ wall) (halpha : alpha ≤ tested) (htrial : base + tested * wall < 0) :
    base + alpha * wall < 0 := by
  linarith [mul_le_mul_of_nonneg_right halpha hwall]

/-- The same wall comparison scales with every nonnegative amplitude.
The additive error controls the part independent of the wall.
SymPy: `check_reduced_hessian_rank.py`. -/
theorem wallLowerUnderScaling {base wall cmpBase cmpWall error alpha : ℝ}
    (hbase : cmpBase - error ≤ base) (hwall : cmpWall ≤ wall) (halpha : 0 ≤ alpha) :
    cmpBase + alpha * cmpWall - error ≤ base + alpha * wall := by
  linarith [mul_le_mul_of_nonneg_left hwall halpha]

/-- The common comparison floor for the weakened-wall cases still
leaves a positive floor in the original ideal metric.
SymPy: `check_reduced_hessian_rank.py`. -/
theorem weakenedWallMetricBudget :
    (46 / 10000 : ℝ) * (1 + 35 / 100000) < 1 / 200 - 35 / 100000 := by
  norm_num

/-- Each audited trial residual budget leaves strictly positive
relaxed mass curvature at the weakened-wall tangent floor.
SymPy: `check_reduced_hessian_rank.py`. -/
theorem weakenedWallRelaxedBudgets :
    (899 / 1000 : ℝ) < 9 / 10 - (1381 / 10^9) / (46 / 10000) ∧
    (865 / 1000 : ℝ) < 9 / 10 - (160350 / 10^9) / (46 / 10000) := by
  norm_num

/-- A comparison floor of 0.05 with the audited transfer budgets
implies the original floor of 0.049. SymPy: `check_reduced_hessian_rank.py`. -/
theorem frozenMetricBudget :
    (49 / 1000 : ℝ) * (1 + 35 / 100000) < 1 / 20 - 35 / 100000 := by
  norm_num

/-- The audited residual allowance for `asc_30` leaves a relaxed floor
above 0.899. SymPy: `check_reduced_hessian_rank.py`. -/
theorem asc30RelaxedBudget :
    (899 / 1000 : ℝ) < 9 / 10 - (365 / 10^9) / (49 / 1000) := by
  norm_num

/-- The audited residual allowance for `desc_50` leaves a relaxed floor
above 0.898. SymPy: `check_reduced_hessian_rank.py`. -/
theorem desc50RelaxedBudget :
    (449 / 500 : ℝ) < 9 / 10 - (969 / 10^7) / (49 / 1000) := by
  norm_num

end ScRDAFrozenCurvature
