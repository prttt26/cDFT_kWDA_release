import CDFT.WdaWallThirdVirialCrossing
import Mathlib.MeasureTheory.Integral.Prod

/-! Fixed-reservoir cubic adsorption, including the quadratic-response chains.
SymPy: wall_adsorption_cubic.py. -/

namespace CDFT

open MeasureTheory Set

/-- Moving the second-order response outside the target integral exposes
the accessible integral of the pair kernel. SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_pair_interchange
    {a v m missing : ℝ → ℝ} {k : ℝ → ℝ → ℝ} {b : ℝ}
    (hi : Integrable (fun z : ℝ × ℝ ↦ a z.1 * k z.1 z.2 * (v z.2 * m z.2))
      ((volume : Measure ℝ).prod volume))
    (hs : ∀ y, (∫ x, a x * k x y) = b - missing y) :
    (∫ x, ∫ y, a x * k x y * (v y * m y)) =
      ∫ y, (b - missing y) * (v y * m y) := by
  have h : Integrable (Function.uncurry (fun x y ↦ a x * k x y * (v y * m y)))
      ((volume : Measure ℝ).prod volume) := hi
  rw [integral_integral_swap h]
  refine integral_congr_ae (Filter.Eventually.of_forall fun y ↦ ?_)
  change (∫ x, (a x * k x y) * (v y * m y)) = (b - missing y) * (v y * m y)
  rw [integral_mul_const (v y * m y) (fun x ↦ a x * k x y), hs]

/-- The exchanged pair response and the square from the Euler exponential
combine into the chain coefficient. SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_chain_bookkeeping (v b m : ℝ) :
    -((b - m) * (v * m)) + v * m ^ 2 / 2 = v * (3 * m ^ 2 / 2 - b * m) := by
  ring

/-- Cubic composition polynomial in the nonnegative odds variable.
SymPy: wall_adsorption_cubic.py. -/
def wdaWallAdsorption_oddsPolynomial (c₀ c₁ c₂ c₃ t : ℝ) : ℝ :=
  c₀ + c₁ * t + c₂ * t ^ 2 + c₃ * t ^ 3

/-- Composition and odds have the same coefficient sign on \(x<1\).
SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_odds_factor {x : ℝ} (hx : x ≠ 1) (c₀ c₁ c₂ c₃ : ℝ) :
    c₀ * (1 - x) ^ 3 + c₁ * x * (1 - x) ^ 2 + c₂ * x ^ 2 * (1 - x) + c₃ * x ^ 3 =
      (1 - x) ^ 3 * wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ (x / (1 - x)) := by
  unfold wdaWallAdsorption_oddsPolynomial
  have h : 1 - x ≠ 0 := sub_ne_zero.mpr (Ne.symm hx)
  field_simp

/-- A negative linear coefficient and nonpositive other nonconstant
coefficients give strict decrease on nonnegative odds.
SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_odds_strictAnti {c₀ c₁ c₂ c₃ : ℝ}
    (h₁ : c₁ < 0) (h₂ : c₂ ≤ 0) (h₃ : c₃ ≤ 0) :
    StrictAntiOn (wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃) (Ici 0) := by
  intro s hs t _ hst
  have ht₁ := mul_lt_mul_of_neg_left hst h₁
  have ht₂ := mul_le_mul_of_nonpos_left (pow_le_pow_left₀ hs hst.le 2) h₂
  have ht₃ := mul_le_mul_of_nonpos_left (pow_le_pow_left₀ hs hst.le 3) h₃
  unfold wdaWallAdsorption_oddsPolynomial
  linarith only [ht₁, ht₂, ht₃]

/-- Opposite signs at two nonnegative odds locate the unique zero, with
positive and negative coefficients on the two sides.
SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_unique_cubic_zero {c₀ c₁ c₂ c₃ l u : ℝ}
    (h₁ : c₁ < 0) (h₂ : c₂ ≤ 0) (h₃ : c₃ ≤ 0) (hl : 0 ≤ l) (hlu : l < u)
    (hlow : 0 < wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ l)
    (hhigh : wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ u < 0) :
    let p := wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃
    ∃ r ∈ Ioo l u, p r = 0 ∧
      ∀ t ∈ Ici 0, (p t = 0 ↔ t = r) ∧ (0 < p t ↔ t < r) ∧ (p t < 0 ↔ r < t) := by
  let p := wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃
  have hc : ContinuousOn p (Icc l u) := by
    dsimp [p]
    unfold wdaWallAdsorption_oddsPolynomial
    fun_prop
  obtain ⟨r, hr, hz⟩ := intermediate_value_Icc' hlu.le hc ⟨hhigh.le, hlow.le⟩
  have hr' : r ∈ Ioo l u := by
    constructor
    · exact lt_of_le_of_ne hr.1 (fun e ↦ (ne_of_gt hlow) (e ▸ hz))
    · exact lt_of_le_of_ne hr.2 (fun e ↦ (ne_of_lt hhigh) (e ▸ hz))
  have hr0 : r ∈ Ici (0 : ℝ) := hl.trans hr.1
  have ha : StrictAntiOn p (Ici 0) := wdaWallAdsorption_odds_strictAnti h₁ h₂ h₃
  have hcompare {s t : ℝ} (hs : s ∈ Ici (0 : ℝ)) (ht : t ∈ Ici (0 : ℝ)) :
      p t < p s ↔ s < t := by
    constructor
    · intro h
      by_contra! h'
      exact (not_lt_of_ge (ha.antitoneOn ht hs h')) h
    · exact ha hs ht
  refine ⟨r, hr', hz, fun t ht ↦ ?_⟩
  have hlt := hcompare ht hr0
  have hgt := hcompare hr0 ht
  rw [hz] at hlt hgt
  exact ⟨⟨fun h ↦ ha.injOn ht hr0 (h.trans hz.symm), fun h ↦ h ▸ hz⟩, hlt, hgt⟩

/-- The outward-rounded coefficient intervals give odds between
7/43 and 71/429, corresponding to CO₂ fractions 0.140 and 0.142.
SymPy: wall_adsorption_cubic.py. -/
theorem wdaWallAdsorption_certified_odds {c₀ c₁ c₂ c₃ : ℝ}
    (h₀ : c₀ ∈ Icc (47133 / 10 ^ 6) (47467 / 10 ^ 6))
    (h₁ : c₁ ∈ Icc (-156470 / 10 ^ 6) (-155131 / 10 ^ 6))
    (h₂ : c₂ ∈ Icc (-718657 / 10 ^ 6) (-716875 / 10 ^ 6))
    (h₃ : c₃ ∈ Icc (-576392 / 10 ^ 6) (-575639 / 10 ^ 6)) :
    ∃! t, t ∈ Ioo (7 / 43 : ℝ) (71 / 429) ∧
      wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ t = 0 := by
  have hl : 0 < wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ (7 / 43) := by
    unfold wdaWallAdsorption_oddsPolynomial
    linarith only [h₀.1, h₁.1, h₂.1, h₃.1]
  have hu : wdaWallAdsorption_oddsPolynomial c₀ c₁ c₂ c₃ (71 / 429) < 0 := by
    unfold wdaWallAdsorption_oddsPolynomial
    linarith only [h₀.2, h₁.2, h₂.2, h₃.2]
  obtain ⟨t, ht, hz, hsign⟩ := wdaWallAdsorption_unique_cubic_zero
    (by linarith only [h₁.2]) (by linarith only [h₂.2]) (by linarith only [h₃.2])
    (by norm_num) (by norm_num) hl hu
  refine ⟨t, ⟨ht, hz⟩, fun s hs ↦ ?_⟩
  have hs0 : (0 : ℝ) ≤ s := (by norm_num : (0 : ℝ) ≤ 7 / 43).trans hs.1.1.le
  exact ((hsign s hs0).1).mp hs.2

end CDFT
