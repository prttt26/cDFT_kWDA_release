# The wall third-virial limit and the kernel WDA

## Question

This is step 2 of the wall-edge-weight study, after the contact theorem
([kwda-mask-contact-theorem.md](kwda-mask-contact-theorem.md)). At low density, which wall-edge
weight reproduces the exact coefficient of ρ_b³ in the hard-wall adsorption Γ?

Any comparison has to keep the model's bulk errors (its B₂ and B₃) out of the answer. So both sides
share the exact bulk amplitude and differ only in how the three-body term acts at the wall.

## Setting

The Hamiltonian is hard spheres of the BH diameter d plus the 2YK tail
u(r) = −Σ_i k_i e^{−z_i(r−d)}/r on d < r < 5. The parameters are the FMSA reference's at T\* = 1.5
(u(1) = 0, u(1.122) = −0.998). The exact cubic excess free energy is

  βF₃ = −(1/6) ∫ρρρ T,  T = f₁₂ f₁₃ f₂₃.

Write T = T_HS + T_t, where T_HS is the pure hard-sphere triangle (the FMT's job) and T_t is the
remainder. The tail's bulk amplitude is c₁ᵗ(r₁₂) = ∫T_t d3, the O(ρ) part of c beyond hard spheres.

At a hard wall (step profile, χ = 1 in the wall), split the cubic term's share of Γ₃ by how many
partners of particle 1 sit in the wall:

  Γ₃ᵗ = −G_A + ½ G_B,  G_A = ∫₀^∞dz₁ ∫d2 χ₂ c₁ᵗ(r₁₂),  G_B = ∫₀^∞dz₁ ∫d2 d3 χ₂χ₃ T_t.

G_A needs only the bulk amplitude; G_B carries the three-body shape. The kernel WDA with the same
amplitude (γQ = −c₁ᵗ) reproduces G_A by construction. Its G_B is
∫₀^∞[(w⋆χ)(c⋆χ) + c⋆(χ·w⋆χ) + w⋆(χ·c⋆χ)] dz₁, which also equals what a direct first variation on
the step gives. On these terms the bulk RDA has G_B = 0 and mean field has no cubic term at all.

## The three-quarter limit

**Statement.** Let T depend only on the mutual distances. Then the pairs that straddle a planar
wall satisfy G_B = ½ G_A. The map (r₁, r₂, r₃) → (Pr₂, Pr₁, Pr₃), with P the reflection of the wall
normal, sends straddling pairs to straddling pairs, swaps the two half-spaces of particle 3, and
leaves T unchanged. Hence:

  **every reference-free cubic functional with a symmetric kernel gives Γ₃ᵗ = −¾ G_A, three
  quarters of the bulk RDA's value, whatever the kernel's shape.**

This holds in particular for the exact functional. The limit is fixed by the bulk amplitude alone:
G_A = π∫r³c₁ᵗ(r) dr.

## Checks

- [`sympy/wall_third_virial_reflection.py`](../sympy/wall_third_virial_reflection.py): the identity
  holds exactly, in rational arithmetic, for random symmetric kernels on a 1D lattice. It fails for
  a kernel that hangs the third site on one end only.
- [`tools/wall_third_virial_shape.py`](../tools/wall_third_virial_shape.py):
  - Monte Carlo with the exact 2YK T_t (2·10⁸ samples, z₁ integrated analytically, T_HS subtracted
    on the same samples, two independent estimators): G_B / G_A = 0.503 ± 0.005. G_A agrees with the
    bipolar quadrature of c₁ᵗ (−0.325 ± 0.002 against −0.328).
  - A planar reference-free functional ½∫ρ̄ρ(Q⋆ρ) gives Γ₃ = −¾∫A to 10⁻⁶ for a delta weight and for
    sphere weights of radius d and 3d.

## Results (exact amplitude; units with ρ_b = 1, so the contribution to Γ is ρ_b³ times these)

f₃ is the cubic tail term's share of Γ₃ relative to the bulk RDA's (MF: 0, bRDA: 1).

| rule | G_B | Γ₃ᵗ | f₃ |
|---|---|---|---|
| exact (Monte Carlo) | −0.163 ± 0.001 | +0.246 ± 0.001 | 0.751 (theorem: ¾) |
| bulk RDA | 0 | +0.328 | 1 |
| kernel WDA, delta weight | −0.328 | +0.164 | 0.500 |
| kernel WDA, sphere 0.5 d | −0.382 | +0.137 | 0.418 |
| kernel WDA, sphere d | −0.444 | +0.106 | 0.322 |
| kernel WDA, sphere 2 d | −0.576 | +0.040 | 0.122 |
| kernel WDA, sphere 3 d | −0.728 | −0.036 | −0.110 |

1. **The exact low-density target is f₃ = ¾**: not 1 (the bRDA), and not the 1.3–1.6 that the truth
   shows at finite density, where the EOS and higher orders enter.
2. **No weight radius gets the kernel WDA there.** Its G_B grows more negative with the radius. The
   delta weight comes closest and gives exactly ½ for any amplitude, because on the fluid side its
   B equals A pointwise. This is the same "half of every cross-wall pair is lost" found at finite
   density ([wda-wall-deficit-linear-response.md](wda-wall-deficit-linear-response.md)).
3. **The defect is the reference construction, not the shape of w.** By the theorem, any
   reference-free cubic term with the right contraction gets ¾ automatically. The kernel WDA and
   the bulk RDA are expanded about ρ_b, so their cubic terms contain pieces like ρ_b ρ ρ that the
   exact functional does not have. Step 1 found the same root: the bRDA's vacuum energy.

**What this asks of a wall-edge rule.** Steps 1 and 2 together point to one construction: write the
tail as a functional of ρ alone (no ρ_b, no mask) with a finite-width weight and the right O(ρ)
contraction. Such a functional satisfies the contact theorem and the ¾ limit by construction. What
is still open is how to keep the RDA's bulk property, that c⁽²⁾ at every uniform ρ equals the
model's K(ρ), without the δρ expansion. That is a design problem for the next step, not settled
here.

## Against the self-consistent low-density solution

The cDFT_kWDA session ran its nonlinear solver (the same one, with the same gates, as bd48f1751) at
ρ_b = 0.0025–0.04 and extrapolated f to ρ_b → 0 (engine repo branch
`worktree-cdft-wda-weight-research`, commit 5eeac04bf, `research/cDFT_WDA_weight/data/bn_nonlinear/lowdensity.txt`).
That solver uses the engine's FMSA amplitude, so the script repeats the kernel-WDA calculation
with the same amplitude (c = −Σ_p g_p′(0) Q_p).

| rule | f₃, this report (FMSA amplitude) | f(0), cDFT_kWDA extrapolation |
|---|---|---|
| kernel WDA, delta | 0.5000 | 0.5000 |
| kernel WDA, d | 0.1782 | 0.178 |
| kernel WDA, 3d | −0.7140 | −0.713 |
| A, B (delta); An, Bn (d, 3d) | — | 1.0000 |

- The bRDA's cubic term, −G_A per wall, also matches the extrapolation: (Γ_bRDA − Γ_MF)/ρ_b³ → −2.0591
  for the slit's two walls.
- All four bookings land exactly on the bRDA at this order. At low density the fluid at a hard wall
  is flat, so ρ̄_fluid = ρ_b and their fluid-end kernel is g_b. They therefore miss the ¾ limit too,
  on the other side.
- The FMSA amplitude gives G_A = +1.030 per wall; the exact 2YK tail amplitude gives −0.328. The
  sign is opposite. This is a bulk-model property (the O(ρ) part of the model's c) and does not
  affect the ½ and ¾ results. It is not analysed here.

## Mixtures: the total, not each species

With several species, species i's cubic share is δΓ_i = −ρ_i Σ_jk ρ_jρ_k [A_ijk − ½B_ijk], where
A_ijk and B_ijk are the integrals above with the kernel T_ijk. The reflection swaps the species of
particles 1 (fluid) and 2 (wall). It therefore gives only B_ijk + B_jik = A_ijk, not
B_ijk = ½A_ijk term by term. Summed over i and j, the terms pair:

  **Σ_i δΓ_i = ¾ × the bulk RDA's Σ_i δΓ_i.**

The ¾ limit thus holds for the total adsorption, provided every species sees the same wall plane.
Each species alone can deviate. The lattice check in `sympy/wall_third_virial_reflection.py` confirms
this with species-labelled symmetric kernels: the total ratio is exactly ½, while the per-species
ratios are not.

The cDFT_kWDA session's binary completion prototype at x_CO2 = 0.5 (engine repo 297cfff79) gives
per-species low-density ratios of 0.744 (CH4) and 0.754 (CO2), one on each side of ¾. This is
consistent with the statement. The total ratio R = Σ_i(Γ_i − Γ_i^MF) / Σ_i(Γ_i^bRDA − Γ_i^MF) is
0.7568 / 0.7637 / 0.7777 / 0.8084 at ρ = 0.005 / 0.01 / 0.02 / 0.04. It extrapolates to 0.7502
(quadratic) or 0.7499 (linear through the lowest two), i.e. ¾ (engine repo a68920026).

In that slit both species' first accessible cell is at z = 0.49: (d₁ − d₀)/2 = 0.0088 is below
dz/2 = 0.01, so the two wall planes round to the same cell. On a finer grid they would separate,
and the total \(3/4\) rule acquires a signed correction.
[Separated-plane formula](wall-third-virial-offset.md)

## Scale

These are low-density coefficients. With the exact amplitude, the kernel WDA at d differs from
the exact Γ₃ᵗ by 0.14 ρ_b³. That is 0.007 at ρ_b = 0.362 and 0.018 at 0.501, compared with
kWDA–truth gaps of 0.06–0.18 in Γ_loc at those states. The limit is a structural constraint; it
does not by itself close the finite-density gap.

## Scope

- Exact 2YK Mayer functions at T\* = 1.5, cut at r = 5, one planar hard wall, cubic order.
- The ¾ statement covers the cubic term only. Chain terms from the second order are the same for
  any rules that share the exact second order.
- With the FMSA amplitude in place of the exact one, the ½ (delta) and ¾ (reference-free) results
  still hold, but the sphere-weight values of f₃ change.
- The original checks are exact on a lattice and numerical in 3D. Lean now proves the common-plane
  cancellation for a measure-preserving reflection and the correction bound for distinct planes.
  [Formal comparison](wall-third-virial-offset.md)
