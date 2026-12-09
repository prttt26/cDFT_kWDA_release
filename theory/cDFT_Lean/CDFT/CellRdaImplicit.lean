import Mathlib
import Mathlib.Analysis.Calculus.ImplicitContDiff

/-! Local C² implicit roots and actual second derivatives for CELL_RDA.md M5.
The residual is C² near a regular root. Global existence/uniqueness is not claimed.
SymPy: sympy/cell_rda_local_root_derivatives.py. -/

open Filter
open scoped Topology
noncomputable section
namespace CDFT

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A nonzero scalar root partial is an invertible continuous linear map.
SymPy: cell_rda_local_root_derivatives.py (regular-root Jacobian). -/
theorem cellRda_scalar_partial_isInvertible (L : E × ℝ →L[ℝ] ℝ)
    (hg : L (0, 1) ≠ 0) : (L.comp (ContinuousLinearMap.inr ℝ E ℝ)).IsInvertible := by
  let A := L.comp (ContinuousLinearMap.inr ℝ E ℝ)
  have hA (x : ℝ) : A x = x * L (0, 1) := by
    have he := L.map_smul x ((0 : E), (1 : ℝ))
    simpa [A] using he
  apply ContinuousLinearMap.IsInvertible.of_inverse
    (g := (L (0, 1))⁻¹ • ContinuousLinearMap.id ℝ ℝ)
  · apply ContinuousLinearMap.ext
    intro x
    change A ((L (0, 1))⁻¹ * x) = x
    rw [hA]
    field_simp
  · apply ContinuousLinearMap.ext
    intro x
    change (L (0, 1))⁻¹ * A x = x
    rw [hA]
    field_simp

/-- A C² residual at a regular zero has a genuine C² local root, locally unique.
SymPy: cell_rda_local_root_derivatives.py (smooth branch, two global roots). -/
theorem cellRda_local_c2_root [CompleteSpace E] (G : E × ℝ → ℝ) (p : E) (x : ℝ)
    (hG : ContDiffAt ℝ 2 G (p, x)) (hz : G (p, x) = 0)
    (hg : fderiv ℝ G (p, x) (0, 1) ≠ 0) :
    ∃ r : E → ℝ, r p = x ∧ ContDiffAt ℝ 2 r p ∧
      (∀ᶠ q in 𝓝 p, G (q, r q) = 0) ∧
      (∀ᶠ z in 𝓝 (p, x), G z = 0 ↔ r z.1 = z.2) := by
  have hi := cellRda_scalar_partial_isInvertible (fderiv ℝ G (p, x)) hg
  let r := hG.implicitFunction (by norm_num) hi
  refine ⟨r, hG.implicitFunction_apply_self (by norm_num) hi,
    hG.contDiffAt_implicitFunction (by norm_num) hi, ?_, ?_⟩
  · simpa only [hz] using hG.eventually_apply_implicitFunction (by norm_num) hi
  · simpa only [hz] using hG.eventually_apply_eq_iff_implicitFunction (by norm_num) hi

/-- First derivative of a genuine local root equation, in every parameter direction.
SymPy: cell_rda_local_root_derivatives.py (first root equation). -/
theorem cellRda_local_root_first_equation (G : E × ℝ → ℝ) (r : E → ℝ) (p v : E)
    (hG : DifferentiableAt ℝ G (p, r p)) (hr : DifferentiableAt ℝ r p)
    (hz : (fun q => G (q, r q)) =ᶠ[𝓝 p] (fun _ => 0)) :
    fderiv ℝ G (p, r p) (v, fderiv ℝ r p v) = 0 := by
  have hd := hG.hasFDerivAt.comp p ((hasFDerivAt_id p).prodMk hr.hasFDerivAt)
  have he := (hd.congr_of_eventuallyEq hz.symm).unique (hasFDerivAt_const (0 : ℝ) p)
  exact congrArg (fun L : E →L[ℝ] ℝ => L v) he

/-- Differentiate the root equation twice; the second root equation is a conclusion.
Both parameters and directions may have arbitrary Banach-space dimension.
SymPy: cell_rda_local_root_derivatives.py (mixed root equation). -/
theorem cellRda_local_root_second_equation (G : E × ℝ → ℝ) (r : E → ℝ) (p v w : E)
    (hG : ContDiffAt ℝ 2 G (p, r p)) (hr : ContDiffAt ℝ 2 r p)
    (hz : (fun q => G (q, r q)) =ᶠ[𝓝 p] (fun _ => 0)) :
    fderiv ℝ (fderiv ℝ G) (p, r p)
        (w, fderiv ℝ r p w) (v, fderiv ℝ r p v) +
      fderiv ℝ G (p, r p) (0, 1) * fderiv ℝ (fderiv ℝ r) p w v = 0 := by
  have hrd := (hr.differentiableAt (by norm_num)).hasFDerivAt
  have hgraph := (hasFDerivAt_id p).prodMk hrd
  have hGd := ((hG.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)).hasFDerivAt
  have hrr := ((hr.fderiv_right (m := 1) (by norm_num)).differentiableAt (by norm_num)).hasFDerivAt
  have hv := hrr.clm_apply (hasFDerivAt_const v p)
  have ht := (hGd.comp p hgraph).clm_apply ((hasFDerivAt_const v p).prodMk hv)
  have hze : (fun q => fderiv ℝ G (q, r q) (v, fderiv ℝ r q v)) =ᶠ[𝓝 p]
      (fun _ => 0) := by
    filter_upwards [hgraph.continuousAt.tendsto.eventually (hG.eventually (by norm_num)),
      hr.eventually (by norm_num), eventually_eventually_nhds.mpr hz] with q hGq hrq hzq
    exact cellRda_local_root_first_equation G r q v
      (hGq.differentiableAt (by norm_num)) (hrq.differentiableAt (by norm_num)) hzq
  have he := (ht.congr_of_eventuallyEq hze.symm).unique (hasFDerivAt_const (0 : ℝ) p)
  have hew := congrArg (fun L : E →L[ℝ] ℝ => L w) he
  have hs (a : ℝ) : fderiv ℝ G (p, r p) (0, a) =
      a * fderiv ℝ G (p, r p) (0, 1) := by
    simpa using (fderiv ℝ G (p, r p)).map_smul a ((0 : E), (1 : ℝ))
  simp only [ContinuousLinearMap.comp_zero, zero_add] at hew
  change fderiv ℝ G (p, r p) (0, fderiv ℝ (fderiv ℝ r) p w v) +
    fderiv ℝ (fderiv ℝ G) (p, r p) (w, fderiv ℝ r p w) (v, fderiv ℝ r p v) = 0 at hew
  rw [hs] at hew
  nlinarith [hew]

/-- Actual mixed second derivative of a regular local root, in bilinear form.
SymPy: cell_rda_local_root_derivatives.py (second root formula). -/
theorem cellRda_local_root_second_formula (G : E × ℝ → ℝ) (r : E → ℝ) (p v w : E)
    (hG : ContDiffAt ℝ 2 G (p, r p)) (hr : ContDiffAt ℝ 2 r p)
    (hz : (fun q => G (q, r q)) =ᶠ[𝓝 p] (fun _ => 0))
    (hg : fderiv ℝ G (p, r p) (0, 1) ≠ 0) :
    fderiv ℝ (fderiv ℝ r) p w v =
      -(fderiv ℝ (fderiv ℝ G) (p, r p)
        (w, fderiv ℝ r p w) (v, fderiv ℝ r p v)) /
        fderiv ℝ G (p, r p) (0, 1) := by
  apply (eq_div_iff hg).mpr
  have he := cellRda_local_root_second_equation G r p v w hG hr hz
  linarith

/-- Expanding the bilinear second formula gives the four familiar implicit terms.
SymPy: cell_rda_local_root_derivatives.py (mixed partial formula). -/
theorem cellRda_local_root_mixed_formula (G : E × ℝ → ℝ) (r : E → ℝ) (p v w : E)
    (hG : ContDiffAt ℝ 2 G (p, r p)) (hr : ContDiffAt ℝ 2 r p)
    (hz : (fun q => G (q, r q)) =ᶠ[𝓝 p] (fun _ => 0))
    (hg : fderiv ℝ G (p, r p) (0, 1) ≠ 0) :
    fderiv ℝ (fderiv ℝ r) p w v =
      -(fderiv ℝ (fderiv ℝ G) (p, r p) (w, 0) (v, 0) +
        fderiv ℝ r p v * fderiv ℝ (fderiv ℝ G) (p, r p) (w, 0) (0, 1) +
        fderiv ℝ r p w * fderiv ℝ (fderiv ℝ G) (p, r p) (0, 1) (v, 0) +
        fderiv ℝ r p w * fderiv ℝ r p v *
          fderiv ℝ (fderiv ℝ G) (p, r p) (0, 1) (0, 1)) /
        fderiv ℝ G (p, r p) (0, 1) := by
  rw [cellRda_local_root_second_formula G r p v w hG hr hz hg]
  have hv : (v, fderiv ℝ r p v) = (v, (0 : ℝ)) +
      (fderiv ℝ r p v) • ((0 : E), (1 : ℝ)) := by ext <;> simp
  have hw : (w, fderiv ℝ r p w) = (w, (0 : ℝ)) +
      (fderiv ℝ r p w) • ((0 : E), (1 : ℝ)) := by ext <;> simp
  rw [hv, hw]
  simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
  ring

/-- Smooth physical blending q=lambda/(2 psi') at a regular density.
C³ of psi supplies the C² derivative needed by the residual.
SymPy: cell_rda_local_root_derivatives.py (blend derivatives). -/
theorem cellRda_blend_contDiffAt (lam psi : ℝ → ℝ) (x : ℝ)
    (hl : ContDiffAt ℝ 2 lam x) (hp : ContDiffAt ℝ 3 psi x)
    (hn : deriv psi x ≠ 0) :
    ContDiffAt ℝ 2 (fun t => lam t / (2 * deriv psi t)) x := by
  exact hl.div ((contDiffAt_const).mul (hp.derivWithin (by norm_num))) (mul_ne_zero (by norm_num) hn)

/-- The cell-RDA scalar root residual in reduced coordinates p=(N,Phi). -/
def cellRdaRootResidual {μ : Type*} [Fintype μ] (V : ℝ) (q : μ → ℝ → ℝ)
    (z : (ℝ × (μ → ℝ)) × ℝ) : ℝ :=
  z.2 - z.1.1 / V - (∑ m, q m z.2 * z.1.2 m) / z.1.1

/-- C² blends and nonzero mass make the actual cell-RDA residual C².
SymPy: cell_rda_local_root_derivatives.py (residual jets). -/
theorem cellRda_residual_contDiffAt {μ : Type*} [Fintype μ]
    (V : ℝ) (q : μ → ℝ → ℝ) (p : ℝ × (μ → ℝ)) (x : ℝ)
    (hq : ∀ m, ContDiffAt ℝ 2 (q m) x) (hn : p.1 ≠ 0) :
    ContDiffAt ℝ 2 (cellRdaRootResidual V q) (p, x) := by
  have hterm (m : μ) : ContDiffAt ℝ 2
      (fun z : (ℝ × (μ → ℝ)) × ℝ => q m z.2 * z.1.2 m) (p, x) := by
    apply ((hq m).comp (p, x) contDiffAt_snd).mul
    fun_prop
  exact (contDiffAt_snd.sub ((contDiffAt_fst.fst).div_const V)).sub
    ((ContDiffAt.sum (fun m (_ : m ∈ Finset.univ) => hterm m)).div (by fun_prop) hn)

/-- A regular cell-RDA root has a C² locally unique branch with the actual
mixed second derivative formula in every pair of reduced-coordinate directions.
SymPy: cell_rda_local_root_derivatives.py (residual and root jets). -/
theorem cellRda_regular_root {μ : Type*} [Fintype μ]
    (V : ℝ) (q : μ → ℝ → ℝ) (p : ℝ × (μ → ℝ)) (x : ℝ)
    (hq : ∀ m, ContDiffAt ℝ 2 (q m) x) (hn : p.1 ≠ 0)
    (hz : cellRdaRootResidual V q (p, x) = 0)
    (hg : fderiv ℝ (cellRdaRootResidual V q) (p, x) (0, 1) ≠ 0) :
    ∃ r : (ℝ × (μ → ℝ)) → ℝ, r p = x ∧ ContDiffAt ℝ 2 r p ∧
      (∀ᶠ z in 𝓝 p, cellRdaRootResidual V q (z, r z) = 0) ∧
      (∀ᶠ z in 𝓝 (p, x), cellRdaRootResidual V q z = 0 ↔ r z.1 = z.2) ∧
      ∀ v w, fderiv ℝ (fderiv ℝ r) p w v =
        -(fderiv ℝ (fderiv ℝ (cellRdaRootResidual V q)) (p, x)
          (w, fderiv ℝ r p w) (v, fderiv ℝ r p v)) /
          fderiv ℝ (cellRdaRootResidual V q) (p, x) (0, 1) := by
  have hc := cellRda_residual_contDiffAt V q p x hq hn
  obtain ⟨r, hrp, hr, heq, huniq⟩ := cellRda_local_c2_root _ p x hc hz hg
  refine ⟨r, hrp, hr, heq, huniq, ?_⟩
  intro v w
  simpa only [hrp] using cellRda_local_root_second_formula (cellRdaRootResidual V q)
    r p v w (by simpa only [hrp] using hc) hr heq (by simpa only [hrp] using hg)

/-- The actual reduced free energy N psi(r(p)) inherits local C² regularity.
SymPy: cell_rda_local_root_derivatives.py (reduced-energy derivatives). -/
theorem cellRda_reduced_energy_contDiffAt {μ : Type*} [Fintype μ]
    (psi : ℝ → ℝ) (r : (ℝ × (μ → ℝ)) → ℝ) (p : ℝ × (μ → ℝ))
    (hp : ContDiffAt ℝ 2 psi (r p)) (hr : ContDiffAt ℝ 2 r p) :
    ContDiffAt ℝ 2 (fun z => z.1 * psi (r z)) p := by
  exact contDiffAt_fst.mul (hp.comp p hr)

end CDFT
