import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Fin.Tuple.Reflection

/-! Algebra and integration certificates for planar invisibility of cubic kernels. -/

namespace CDFT

open MeasureTheory
open scoped BigOperators

/-- The symbol of a mixed second derivative minor.
SymPy: wda_planar_null.py. -/
noncomputable def wdaPlanarNull_minor (x y : Fin 3 → ℝ) (i j : Fin 3) : ℝ :=
  x i * y j - x j * y i

/-- The squared-minor symbol is the Gram determinant.
SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_gram (x y : Fin 3 → ℝ) :
    wdaPlanarNull_minor x y 0 1 ^ 2 + wdaPlanarNull_minor x y 0 2 ^ 2 +
      wdaPlanarNull_minor x y 1 2 ^ 2 =
    (∑ i, x i ^ 2) * (∑ i, y i ^ 2) - (∑ i, x i * y i) ^ 2 := by
  simp only [wdaPlanarNull_minor, Fin.sum_univ_three]
  ring

/-- A change of relative-coordinate columns multiplies each minor by
the determinant, including every vertex reanchoring.
SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_column_change (x y : Fin 3 → ℝ) (a b c d : ℝ) (i j : Fin 3) :
    wdaPlanarNull_minor (fun k ↦ a * x k + b * y k) (fun k ↦ c * x k + d * y k) i j =
      (a * d - b * c) * wdaPlanarNull_minor x y i j := by
  unfold wdaPlanarNull_minor
  ring

/-- The symbol vanishes for every pair of wave vectors along one
normal. SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_collinear (n : Fin 3 → ℝ) (p q : ℝ) (i j : Fin 3) :
    wdaPlanarNull_minor (fun k ↦ p * n k) (fun k ↦ q * n k) i j = 0 := by
  unfold wdaPlanarNull_minor
  ring

/-- For two orthogonal coordinate waves the symbol is the product
of the squared wave numbers. SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_orthogonal_pair (p q : ℝ) :
    wdaPlanarNull_minor ![p, 0, 0] ![0, q, 0] 0 1 ^ 2 +
      wdaPlanarNull_minor ![p, 0, 0] ![0, q, 0] 0 2 ^ 2 +
      wdaPlanarNull_minor ![p, 0, 0] ![0, q, 0] 1 2 ^ 2 = p ^ 2 * q ^ 2 := by
  simp [wdaPlanarNull_minor, mul_pow]

/-- An integrable line derivative of a compactly supported profile
has zero integral. SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_compact_line {f D : ℝ → ℝ} (hderiv : ∀ t, HasDerivAt f (D t) t)
    (hint : Integrable D) (hsupp : HasCompactSupport f) :
    (∫ t, D t) = 0 := by
  have hdiff : Differentiable ℝ f := fun t ↦ (hderiv t).differentiableAt
  exact integral_eq_zero_of_hasDerivAt_of_integrable hderiv hint
    (hdiff.continuous.integrable_of_hasCompactSupport hsupp)

/-- A transverse derivative also annihilates a weighted projection
when the weight is constant on the transverse line.
SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_weighted_projection {A : Type*} [MeasurableSpace A]
    {μ : Measure A} [SigmaFinite μ]
    (weight : A → ℝ) (f D : A → ℝ → ℝ)
    (hderiv : ∀ x t, HasDerivAt (f x) (D x t) t)
    (hint : ∀ x, Integrable (D x))
    (hsupp : ∀ x, HasCompactSupport (f x))
    (hprod : Integrable (fun z : A × ℝ ↦ weight z.1 * D z.1 z.2) (μ.prod volume)) :
    (∫ z : A × ℝ, weight z.1 * D z.1 z.2 ∂μ.prod volume) = 0 := by
  rw [integral_prod _ hprod]
  have hzero (x : A) : (∫ t, weight x * D x t) = 0 := by
    rw [integral_const_mul, wdaPlanarNull_compact_line (hderiv x) (hint x) (hsupp x), mul_zero]
  simp_rw [hzero, integral_zero]

/-- A bounded phase on the support of the bump gives a positive real
Fourier projection. SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_cosine_bound {x : ℝ} (hx : |x| ≤ Real.pi / 3) :
    1 / 2 ≤ Real.cos x := by
  have hpi : Real.pi / 3 ≤ Real.pi := by linarith [Real.pi_pos]
  have hc := Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg x) hpi hx
  simpa only [Real.cos_abs, Real.cos_pi_div_three] using hc

/-- The six nonconstant modes in the explicit two-dimensional profile.
SymPy: wda_planar_null.py. -/
def wdaPlanarNull_wave (i : Fin 6) : ℤ × ℤ :=
  ![(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)] i

/-- The mode set has twelve ordered closing triads.
SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_triad_count :
    ((Finset.univ : Finset (Fin 6 × Fin 6 × Fin 6)).filter
      (fun t ↦ (wdaPlanarNull_wave t.1).1 + (wdaPlanarNull_wave t.2.1).1 +
          (wdaPlanarNull_wave t.2.2).1 = 0 ∧
        (wdaPlanarNull_wave t.1).2 + (wdaPlanarNull_wave t.2.1).2 +
          (wdaPlanarNull_wave t.2.2).2 = 0)).card = 12 := by
  decide

/-- In every closing triad of the chosen six modes, the first two
wave vectors enclose a unit signed area in grid units.
SymPy: wda_planar_null.py. -/
theorem wdaPlanarNull_triad_noncollinear :
    ∀ i j k : Fin 6,
      ((wdaPlanarNull_wave i).1 + (wdaPlanarNull_wave j).1 + (wdaPlanarNull_wave k).1 = 0 ∧
        (wdaPlanarNull_wave i).2 + (wdaPlanarNull_wave j).2 + (wdaPlanarNull_wave k).2 = 0) →
        |(wdaPlanarNull_wave i).1 * (wdaPlanarNull_wave j).2 -
          (wdaPlanarNull_wave i).2 * (wdaPlanarNull_wave j).1| = 1 := by
  decide

end CDFT
