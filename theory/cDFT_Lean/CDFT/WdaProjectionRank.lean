import CDFT.WdaPlanarNull
import Mathlib.LinearAlgebra.Matrix.Rank

/-! Algebraic certificates for the dimension needed to identify an isotropic kernel. -/

namespace CDFT

open scoped BigOperators

/-- A sum of squared minors vanishes exactly when every minor vanishes.
SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_sum_squares_zero {I : Type*} [Fintype I] (f : I → ℝ) :
    (∑ i, f i ^ 2) = 0 ↔ ∀ i, f i = 0 := by
  constructor
  · intro h i
    have hz := (Finset.sum_eq_zero_iff_of_nonneg
      (fun (j : I) (_ : j ∈ Finset.univ) ↦ sq_nonneg (f j))).mp h i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp hz
  · intro h
    simp [h]

/-- Restricting both sides of a matrix of rank at most p gives zero
determinant in any square of size p + 1.
SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_rank_minor_zero {d n p : ℕ}
    (K : Matrix (Fin d) (Fin n) ℝ) (hrank : K.rank ≤ p)
    (rows : Fin (p + 1) → Fin d) (cols : Fin (p + 1) → Fin n) :
    (K.submatrix rows cols).det = 0 := by
  by_contra h
  have hmin := Matrix.rank_submatrix_le K rows cols
  rw [Matrix.rank_of_det_ne_zero h, Fintype.card_fin] at hmin
  omega

/-- Multiplication by the soft-leg product makes the symbol vanish
when any vertex frequency is zero. SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_soft_product_zero {I : Type*} [Fintype I] (s : I → ℝ)
    (i : I) (hi : s i = 0) :
    (∏ j, s j) = 0 :=
  Finset.prod_eq_zero (Finset.mem_univ i) hi

/-- A vertex reanchoring acts on relative columns by a determinant
of magnitude one and preserves the squared full determinant.
SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_reanchor_square (K B : Matrix (Fin 3) (Fin 3) ℝ)
    (hB : B.det ^ 2 = 1) :
    (K * B).det ^ 2 = K.det ^ 2 := by
  rw [Matrix.det_mul, mul_pow, hB, mul_one]

/-- Three directions belonging to a coordinate plane cannot contribute
to the quartic determinant. SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_coplanar_det (K : Matrix (Fin 3) (Fin 3) ℝ)
    (h : ∀ j, K 2 j = 0) : K.det = 0 :=
  Matrix.det_eq_zero_of_row_eq_zero 2 h

/-- The eight nonconstant modes for the explicit quartic comparison.
SymPy: wda_projection_rank.py. -/
def wdaProjectionRank_wave (i : Fin 8) : Fin 3 → ℤ :=
  ![![1, 0, 0], ![-1, 0, 0], ![0, 1, 0], ![0, -1, 0],
    ![0, 0, 1], ![0, 0, -1], ![1, 1, 1], ![-1, -1, -1]] i

set_option maxRecDepth 10000 in
/-- Each choice of three modes determines the fourth. There are
forty-eight ordered closing quartets with nonzero volume.
SymPy: wda_projection_rank.py. -/
theorem wdaProjectionRank_quadruple_count :
    ((Finset.univ : Finset (Fin 8 × Fin 8 × Fin 8)).filter
      (fun t ↦
        (∃ l : Fin 8, ∀ j : Fin 3, wdaProjectionRank_wave t.1 j +
          wdaProjectionRank_wave t.2.1 j + wdaProjectionRank_wave t.2.2 j +
          wdaProjectionRank_wave l j = 0) ∧
        (Matrix.of ![wdaProjectionRank_wave t.1, wdaProjectionRank_wave t.2.1,
          wdaProjectionRank_wave t.2.2]).det ≠ 0)).card = 48 := by
  simp only [Matrix.det_fin_three]
  decide +kernel

end CDFT
