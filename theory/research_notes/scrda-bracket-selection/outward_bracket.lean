import CDFT.CellRdaContinuation

open Set

namespace CDFT.RdaOutwardBracket

noncomputable section

def finalResidual (x : ℝ) : ℝ :=
  (64/9)*((x-5/4)*(x-11/8)*(x-7/4))

def residual (a x : ℝ) : ℝ :=
  (1-a)*(x-1)+a*finalResidual x

private theorem finalResidual_hasDerivAt (x : ℝ) :
    HasDerivAt finalResidual ((64/9)*
      ((x-11/8)*(x-7/4)+(x-5/4)*(x-7/4)+(x-5/4)*(x-11/8))) x := by
  have h₁ : HasDerivAt (fun y : ℝ => y-5/4) 1 x := (hasDerivAt_id x).sub_const _
  have h₂ : HasDerivAt (fun y : ℝ => y-11/8) 1 x := (hasDerivAt_id x).sub_const _
  have h₃ : HasDerivAt (fun y : ℝ => y-7/4) 1 x := (hasDerivAt_id x).sub_const _
  have h := ((h₁.mul h₂).mul h₃).const_mul (64/9 : ℝ)
  change HasDerivAt finalResidual ((64/9)*
    ((1*(x-11/8)+(x-5/4)*1)*(x-7/4)+(x-5/4)*(x-11/8)*1)) x at h
  convert h using 1
  ring

/-- The continued branch has a uniformly positive residual derivative on its
whole bracket. Arithmetic checker: check_outward_bracket.py. -/
theorem near_branch_slope (a x : ℝ) (ha : a ∈ Icc 0 1) (hx : x ≤ 5/4) :
    4/9 ≤ deriv (residual a) x := by
  have hg₁ : (1/8 : ℝ) ≤ 11/8-x := by linarith
  have hg₂ : (1/2 : ℝ) ≤ 7/4-x := by linarith
  have hg₀ : 0 ≤ 5/4-x := by linarith
  have hs : (1/8 : ℝ)*(1/2) ≤ (11/8-x)*(7/4-x) :=
    mul_le_mul hg₁ hg₂ (by norm_num) (by linarith)
  have hder : 4/9 ≤ deriv finalResidual x := by
    rw [(finalResidual_hasDerivAt x).deriv]
    nlinarith only [hs, mul_nonneg hg₀ (show 0 ≤ 7/4-x by linarith),
      mul_nonneg hg₀ (show 0 ≤ 11/8-x by linarith)]
  have h := (((hasDerivAt_id x).sub_const (1 : ℝ)).const_mul (1-a)).add
    ((finalResidual_hasDerivAt x).const_mul a)
  change HasDerivAt (residual a) _ x at h
  have heq : deriv (residual a) x = (1-a)*1+a*deriv finalResidual x := by
    simpa only [(finalResidual_hasDerivAt x).deriv] using h.deriv
  rw [heq]
  nlinarith only [mul_le_mul_of_nonneg_left hder ha.1, ha.2]

/-- The unique root stays in the same closed bracket throughout the ramp.
Arithmetic checker: check_outward_bracket.py. -/
theorem near_branch_unique (a : ℝ) (ha : a ∈ Icc 0 1) :
    ∃! x : ℝ, x ∈ Icc 1 (5/4) ∧ residual a x = 0 := by
  have hcont : Continuous (residual a) := by unfold residual finalResidual; fun_prop
  have hlow : residual a 1 ≤ 0 := by
    have hs : residual a 1 = -a/2 := by unfold residual finalResidual; ring
    linarith [ha.1]
  have hhigh : 0 ≤ residual a (5/4) := by
    have hs : residual a (5/4) = (1-a)/4 := by unfold residual finalResidual; ring
    linarith [ha.2]
  have hmono : StrictMonoOn (residual a) (Icc 1 (5/4)) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc _ _) hcont.continuousOn
    rw [interior_Icc]
    intro x hx
    have hs := near_branch_slope a x ha hx.2.le
    linarith
  obtain ⟨x, hx, hz⟩ := intermediate_value_Icc (by norm_num : (1 : ℝ) ≤ 5/4)
    hcont.continuousOn ⟨hlow, hhigh⟩
  exact ⟨x, ⟨hx, hz⟩, fun _ hy => hmono.injOn hy.1 hx (hy.2.trans hz.symm)⟩

/-- The doubling samples have the first sign change beyond the continued
root, and the root in that sampled bracket still has a positive derivative.
Arithmetic checker: check_outward_bracket.py. -/
theorem outward_bracket_skips_near_branch :
    residual 0 1 = 0 ∧ residual 1 (5/4) = 0 ∧
    residual 1 1 = -1/2 ∧ residual 1 (3/2) < 0 ∧ 0 < residual 1 2 ∧
    residual 1 (7/4) = 0 ∧ deriv (residual 1) (7/4) = 4/3 := by
  have heq : residual 1 = finalResidual := by ext x; simp [residual]
  rw [heq, (finalResidual_hasDerivAt (7/4)).deriv]
  norm_num [residual, finalResidual]

end

end CDFT.RdaOutwardBracket
