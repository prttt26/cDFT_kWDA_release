# Composition-aware local scRDA derivative certificates

The ordered batch's third item certifies the smooth local branch and reduced
tail energy, with knot cases recorded separately. Of the existing 100 frozen
profiles, **81 have certified knot-free local C² root/energy gradients and
Hessians in all 27 reduced coordinates**. Nineteen are explicitly excluded
because the direct-Phi root enclosure intersects a knot. This is not a
100-point Hessian certificate and not a floating engine-derivative error bound.

## Definition and derivatives

Coordinates are p=(N0,N1,Phi_0,...,Phi_24). Hold the volume V, the five nodes
on each axis, the 25 kernel tables, and the bulk spline fixed. Set
N=N0+N1, u_s=N_s/N, sigma_s=u_s t. Unlike a fixed-composition ray derivative,
all derivatives below include changes in u. In the selected open tensor cells,
f(sigma) is the frozen bulk tail polynomial including its MF term, and
lambda_m(sigma) is the actual tensor Hermite cardinal polynomial. Define

psi(u,t)=f(u t)/t,
psi1(u,t)=[t Σ_s u_s f_s(u t)-f(u t)]/t²,
q_m(p,t)=lambda_m(u t)/(2 N psi1(u,t)),
G(p,t)=t-N/V-Σ_m q_m(p,t) Phi_m,
E(p,t)=N f(u t)/t.

These are rational functions on a fixed open piece. Positive masses/t and
nonzero psi1 give a smooth residual; G_t>0 supplies the local implicit theorem.
For the selected root r(p), every first and second partial is enclosed using

r_i=-G_i/G_t,
r_ij=-(G_ij+G_it r_j+G_jt r_i+G_tt r_i r_j)/G_t,
F_i=E_i+E_t r_i,
F_ij=E_ij+E_it r_j+E_jt r_i+E_tt r_i r_j+E_t r_ij,

where F(p)=E(p,r(p)). In particular G_Phi_m=-q_m,
G_{a,Phi_m}=-(q_m)_a for a=N0,N1,t, and G_{Phi_m,Phi_n}=0.
The q derivatives include both species fractions, lambda derivatives and all
denominator derivatives. No composition derivative is suppressed.

For a density direction v, the final coordinate pullback also matters:
D²(F∘P)[v,w]=D²F[DP v,DP w]+DF[D²P[v,w]]. Species masses in P are linear.
Each Phi is a fixed symmetric kernel quadratic, including the linear projection
that removes species means; therefore its Hessian is twice its symmetric
bilinear kernel form. The last term cannot be dropped. This is the exact
density-chain formula, not a stored interval for each enormous spatial Hessian.
Ideal, FMT and external terms remain separate contributions to full Omega.

## Executable and formal evidence

`tools/certify_scrda_derivatives.py` reads the committed direct-Phi/root
certificate, binds every point JSON and raw export by SHA256, and independently
reconstructs the selected bivariate bulk and window polynomials from raw table
coefficients/nodes. It imports the earlier independent reconstruction and
interval primitives, not the engine's jet or certificate generator. Frozen
exact Ns/V values were already checked against raw profiles by the direct
certificate. Their point hashes are checked again here.

For each regular point, t is enclosed by the earlier rigorously certified
x_engine ± root_error. Every spline and window breakpoint is proved strictly
outside that interval. An interval automatic differentiator carries values,
three actual first partials and a 3×3 Hessian in (N0,N1,t); exact Phi linearity
then supplies the complete 27×27 derivatives. Each arithmetic operation rounds
outward to a rational dyadic interval with 192 fractional bits, so denominators
remain manageable. Every reciprocal rejects an interval containing zero.
The certificate stores every reduced root/energy gradient and Hessian entry.
At the 81 regular points G_t>0.98, checked rationally; no global bound over
other states is asserted. Strict knot separation and nonzero denominators
give an open neighbourhood and the genuine local C² implicit branch.

`CellRdaImplicit.cellRda_local_c2_root` and its mixed-derivative theorem already
prove actual implicit derivatives. New
`CellRdaEnergyChain.cellRda_energy_pullback_second` proves the genuine second
Fréchet chain rule, including the coordinate-map curvature term, for arbitrary
normed parameter spaces. `sympy/scrda_reduced_derivative_jets.py` independently
compares the interval automatic differentiator with exact symbolic first and
second derivatives of the varying-composition rational residual and energy;
it also checks an explicit-root implicit formula, the quadratic-coordinate
Hessian term and a nonuniform Hermite second-derivative jump.

The numerical table-to-interval computations and their local-piece analytic
premise transfer are executable/analytic certificates, not a complete Lean
reflection proof of the 100 JSON files. No unproved computational premise is
added to the Lean chain-rule theorem.

Run:

```
python3 tools/certify_scrda_derivatives.py --output /tmp/scrda_jets.json.gz
```

The deterministic gzip artifact `tools/data/scrda_derivative_100.json.gz` uses
mtime=0, contains ordinary JSON, binds its source certificate and script hashes,
and records all classifications. It uses the original package read-only, without
FFTW/libm assumptions or another expensive direct Fourier pass.

## Knot cases and remaining boundary

Excluded: asc_11 through asc_19; desc_11 through desc_19; desc_21. For each,
the artifact stores the root enclosure, intersecting knot locations and exact
left/right cardinal second-derivative jumps. Values and first derivatives agree.
Eighteen have at least one nonzero cardinal second jump in the intersecting
window axes. Frozen rounded node spacing can break the exact C² seam of a
uniform quartic-based Hermite grid. This obstructs assuming a C² parameterised
residual across that seam, but does **not** prove that the true root lies there,
that a particular fixed-Phi contraction has a nonzero jump, or that the root
energy itself lacks a Hessian. At desc_15 both audited window axes match through
second order; a piecewise C² extension could cover it, but the present
certificate intentionally applies the same strict single-piece criterion.

Resolving these nineteen requires tighter direct-Phi root isolation or a
separate across-knot/one-sided analysis. These are concrete remaining cases,
not failed regular-point certificates. This work establishes local derivatives
of the specified exact discrete reduced energy. It does not compare engine
gradient/Hessian rounding errors, certify continuum FMSA/table error, ensure
global root uniqueness, select a thermodynamic branch, or prove optimization
convergence. Profiles, nodes, tables, kernels or masks that change require new
certificates. No engine or paper file was edited.

## An outward bracket can skip the uniform branch

The scRDA root search in `cpp@c840ad1f2` (`cDFT_engine/src/functional.cpp`, 4512–4574) begins at the mean density and doubles
the sampling distance until it sees a sign change. The following exact
two-cell model separates that sampling rule from continuation of the
uniform root.

Take cell volumes \(1\), \(\rho=(1+u,1-u)\) with \(0\le u\le1/2\), and
\(f(t)=t^2\). The total mass is \(2\), the mean is \(1\), and the derivative
of the specific bulk energy \(f(t)/t\) is \(1\) for \(t>0\). Write \(P\)
for the projection on the constant mode and set
\[
g(t)=\frac{64}{9}(t-5/4)(t-11/8)(t-7/4),\qquad
K(t)=2P+8\bigl[(t-1)-g(t)\bigr](I-P).
\]
The kernel is symmetric with row sum \(2=f''(t)\). Contracting the contrast
\((u,-u)\) gives exactly \(G_a(t)=(1-a)(t-1)+a\,g(t)\), where \(a=4u^2\).
At the ends of \([1,5/4]\) this residual equals \(-a/2\) and \((1-a)/4\).
Its density derivative is at least \(4/9\) throughout that interval for
\(0\le a\le1\). The unique root in this bracket is regular and continues
from \(1\) at zero contrast to \(5/4\) at the end of the ramp.

At \(a=1\) the residual at the mean is \(-1/2\), so the first distance is
\(1/2\). With a density ceiling at least \(2\), the outward samples are
\(3/2\) and \(2\). Their signs are negative and positive. The first step
has already crossed the roots at \(5/4\) and \(11/8\), and bisection
selects \(7/4\). Its derivative is \(4/3\), so a positive slope at the
selected root also allows this branch switch. An interval known to contain
the continued root, with opposite signs and a positive derivative
throughout, supplies the distinct selection guarantee proved in
`CDFT.CellRdaContinuation`.

This is an exact finite-grid counterexample to the sign-search inference.
It uses a synthetic bulk energy and kernel. Selection on production tables
requires their own branch evidence.

- [Exact SymPy replay](../research_notes/scrda-bracket-selection/check_outward_bracket.py)
- [Lean bracket and slope proofs](../research_notes/scrda-bracket-selection/outward_bracket.lean)

## Uniform continuation on the 100-point archive

For a fixed frozen density \(\rho\), let \(\bar\rho\) be the vector of
species means. The path \(\bar\rho+\sqrt{\alpha}(\rho-\bar\rho)\) for
\(0\le\alpha\le1\) preserves each mass. It scales all 25 fixed-kernel
quadratic forms \(\Phi_m\) by \(\alpha\). With \(c=N/V\), the exact
discrete residual on this path is
\[
G_\alpha(t)=(1-\alpha)(t-c)+\alpha G_1(t).
\]
Take one interval containing both \(c\) and the prior root enclosure in
its interior. Strict bracket signs for \(G_1\) imply the same signs for
every \(G_\alpha\). A lower bound \(\eta>0\) on \(G_1'\) over the whole
interval gives \(G_\alpha'\ge\min(1,\eta)\). The existing Lean bracket
theorem gives a unique root at each \(\alpha\). The derivative bound
and the bounded continuous function \(G_1-(t-c)\) imply Lipschitz
continuity of the root in \(\alpha\) by the mean value theorem.
At \(\alpha=0\) the root is \(c\), and at \(\alpha=1\) uniqueness
identifies it with the root in the prior enclosure.

The replay binds all 100 raw exports to the original checksum manifest
and checks the logged root against each export. Thirty-four point JSON
files match the direct certificate byte for byte. For the 66 regenerated
point files it recomputes the direct integer-interval \(\Phi_m\) bounds
and local root certificate from the same archived profiles and kernel
tables. Every field of the previous direct certificate agrees except
the regenerated point-file digest.

The replay splits the larger bracket at every exact bulk spline or
window knot. It checks the nonzero denominator, exact adjacent jets,
endpoint signs and positive slope throughout. All 100 frozen profiles
pass with a common homotopy slope bound greater than 0.08245. The
weakest enclosure occurs at desc_05. For each profile, the certified
exact root near the logged engine value is on the uniform continuation.
The result concerns the archived discrete model with its fixed data.

- [Uniform-continuation replay](../tools/certify_scrda_continuation.py)

## The remaining window knots

The direct residual interval contains zero at each candidate window knot
of the 19 remaining cases. The entire root enclosures are within interior
window cells and each stays in one open bulk spline cell. Thus the residual
is locally \(C^1\), and the positive root Jacobian gives a \(C^1\) branch.
For desc_15 both axes have exactly matching second derivatives across the
knots, so its local root and energy are \(C^2\).

The cubic Hermite window agrees with a quartic Lagrange cardinal and its
first derivative at both ends of a cell. If the leading quartic coefficient
is \(a\), their difference is \(a(x-x_0)^2(x-x_1)^2\).
At a knot with neighboring widths \(h_-\) and \(h_+\), the right-minus-left
second derivative jump is \(2a(h_-^2-h_+^2)\). This accounts for the
binary64 spacing asymmetry in the archived window.

Let \(J_i\) be the contraction of the jumps on window axis \(i\) against
the other axis's cardinal values and the 25 certified \(\Phi_m\). If the
root lies on that face, only the pure \(\sigma_i\) second derivative of
the window jumps. The residual's Hessian jump in \((p,t)\) is
\(-J_i\,d\sigma_i\otimes d\sigma_i/(2N\psi_1)\). The implicit root
Hessian contributes its negative pullback divided by \(G_t\).
Multiplying by \(E_t=N\psi_1\) leaves the energy Hessian jump
\[
  [D^2 F]=\frac{J_i}{2G_t}
    D(\sigma_i\circ(p,r))\otimes D(\sigma_i\circ(p,r)).
\]
At a coincident pair of faces, the contributions add. For any direction
whose induced \(|D\sigma_i[v]|\) is at most \(\sigma_i\) on the active axes,
the absolute directional curvature jump is at most
\(\sum_i |J_i|\sigma_i^2/(2\eta)\), with the previously certified local
slope bound \(\eta\). The rational replay bounds this sum by
\(2\times10^{-17}\,kT\) per cell on all 19 archived cases, with the
largest enclosure at desc_21. These are conditional jumps at the
archived states. The side of each unresolved root remains undetermined.
The 81 previously reported full Hessian interval matrices are unchanged.

- [Window-knot curvature replay](../tools/certify_scrda_knot_jumps.py)

## Rank and inertia of the reduced Hessian

On a smooth self-consistent branch with \(s\) species, write
\(\xi=(\mathbf N,t)\), \(N=\sum_iN_i\), \(c=N/V\) and
\(\sigma=t\mathbf N/N\). Let \(\Lambda(\sigma)\) be the vector of window
weights. Then \(E_t=N\psi_1\), \(C=(2E_t)^{-1}\) and
\(G=t-c-C\Lambda\cdot\Phi\). Assume \(t,N>0\), \(E_t\ne0\) and \(G_t>0\).

For a variation of the reduced inputs \((\mathbf N,\Phi)\), define
\(z=(\delta\mathbf N,\delta r)\) using the first implicit derivative, and
\(\ell_i=\partial_{\sigma_i}\Lambda\cdot\delta\Phi\).
The implicit equation gives \(\Lambda\cdot\delta\Phi=b^\mathsf T z\),
where \(b=(G_{\mathbf N},G_t)^\mathsf T/C\). Put
\(J=D_\xi\sigma\) and
\[
A'=E_{\xi\xi}-\frac{E_t}{G_t}G_{\xi\xi}
   +\frac{E_t}{G_t}\bigl(\nabla_\xi C\,b^\mathsf T+
                              b\,\nabla_\xi C^\mathsf T\bigr).
\]
The implicit second derivative and \(E_tC=1/2\) give
\[
D^2F[v,w]
=z_v^\mathsf T A' z_w+
  \frac{(Jz_v)\cdot\ell_w+(Jz_w)\cdot\ell_v}{2G_t}.
\]
This represents the Hessian on \(2s+1\) linear features. With masses
fixed, \(z\) has only its scalar root entry, so the \(\Phi\)-block has
rank at most two.

The interior tensor Hermite window reproduces constants and the
coordinate-linear functions. Contracting the rows
\((\Lambda,\partial_{\sigma_1}\Lambda,\ldots,\partial_{\sigma_s}\Lambda)\)
against the all-ones vector and each node-coordinate vector proves
their independence. Hence the feature map \((\delta \mathbf N,\delta\Phi)
\mapsto(z,\ell)\) has full row rank.

The Jacobian \(J\) has rank \(s\) and kernel spanned by \(z_0=(\mathbf N,0)\).
The Hessian's remaining scalar along this kernel is explicit. At fixed
\(t\), vary \(\mathbf N\) to \((1+a)\mathbf N\) and choose a linear
\(\Phi\) variation with \(C(\Lambda\cdot\delta\Phi)=t-2c\). The resulting
residual on this line is \(-c a^2/(1+a)\), while \(E\) is affine in
\(a\). Thus \(z_0^\mathsf T A'z_0=2cE_t/G_t\). In coordinates given by
\(z_0\) and \(Jz\), a linear shift of \(\ell\) removes every quadratic
term involving \(Jz\) from the \(A'\) part. What remains is this scalar
and \(s\) independent mixed pairs, each with one positive and one
negative eigenvalue. Therefore the reduced rank is exactly \(2s+1\).
For the 81 archived smooth binary points the certified signs are
\(\psi_1<0\) and \(G_t>0\), giving inertia **2 positive, 3 negative,
22 zero** in the 27 reduced coordinates.

In the density Hessian, the pullback of this block contributes rank at
most five for the binary case. The separate chain-rule term from
\(\Phi_m=\langle T\rho,K_m T\rho\rangle\), with \(T\) the fixed linear
mean-removal map and \(K_m\) symmetric, can be written as the single
weighted operator \(T^*(\sum_m\Lambda_m K_m)T/G_t\), since
\(F_{\Phi_m}=\Lambda_m/(2G_t)\). This gives a matrix-vector formula
for that tail Hessian. The inertia above refers to the reduced
coordinates.

- [Exact SymPy factorization, inertia and archived-sign check](../research_notes/scrda-bracket-selection/check_reduced_hessian_rank.py)

## Rank on the archived density grids

For an unmasked periodic profile, take the three fields
\[
B_j=2T^*\left(\sum_m W_{jm} K_m^{\mathrm{sym}}\right)T\rho,\qquad
W=(\Lambda,\partial_{\sigma_0}\Lambda,\partial_{\sigma_1}\Lambda).
\]
Their inner products with a density direction are the three \(\Phi\)
projections used in the reduced factorization. The fields have zero
species means. The two mass gradients are independent constant fields.
Consequently independence of the three \(B_j\) implies that all five
reduced features are reachable by density variations.

For every one of the 81 smooth binary profiles, take the real CO₂
Fourier coefficients of the three fields at \((2,0,0),(4,0,0),(6,0,0)\).
These form three rows of a square witness. At each mode the cell
averaging sinc and Fourier normalization give common nonzero row
factors, which can be removed for this rank test. The replay encloses the
real profile coefficients by rational cosine intervals and truncated
integer plane sums. It reads the kernel tables by their certified hashes
and combines the weight polynomials before applying the root interval,
preserving their cancellation. With each column divided by a positive
upper bound on its largest entry in absolute value, the determinant
enclosure stays away from zero with absolute lower bound above 0.007
at every point.

Thus the pullback correction has **rank five, with two positive and
three negative eigenvalues**, in the full density-variation space on
these periodic grids. At fixed species masses, the three zero-mean
features are still reachable. There \(z=(0,0,\delta r)\) and
\(Jz=(\mathbf N/N)\delta r\) in the preceding formula, giving a rank-two
correction with one positive direction and one negative direction.
These inertias are for the correction. The complete density Hessian
also contains the weighted kernel operator.

- [Rational Fourier rank certificates](../tools/certify_scrda_density_hessian_rank.py)

## Fixed-mass curvature criterion

Use the open smooth piece and hold every species mass fixed. Let
\(x_i=N_i/N\), \(C=(2E_t)^{-1}\), and
\(\Lambda_t=\sum_i x_i\,\partial_{\sigma_i}\Lambda\).
The two fields \(g_0\) and \(g_1\), dual to density variations in the
cell-volume inner product, give the projections
\[
\langle g_0,v\rangle=\Lambda\cdot D\Phi[v],
\qquad
\langle g_1,v\rangle=\Lambda_t\cdot D\Phi[v].
\]
They are each twice the convolution of the density fluctuation with
the corresponding linear combination of symmetric kernels. With
\(U=(g_0,g_1)\), the rank-two correction is \(U M U^*\), where
\[
M=\begin{pmatrix}a&b\\ b&0\end{pmatrix},\qquad
a=\mathbf1^\mathsf T F_{\Phi\Phi}\mathbf1,\qquad
b=\frac{C}{2G_t^2}.
\]
Indeed, \(\delta r=C\langle g_0,v\rangle/G_t\) and
\(Jz=x\,\delta r\) in the previous decomposition. The formula for
\(a\) follows from \(\Lambda\cdot\mathbf1=1\) and
\(\Lambda_t\cdot\mathbf1=0\). An equivalent expression is
\(a=-(C/G_t)^2(E_{tt}+E_t G_{tt}/G_t)\). The kernel contribution
weighted by \(\Lambda/G_t\) belongs to the background Hessian.

Suppose a background Hessian \(B\) is positive definite on the
mass-tangent space. Define its two-dimensional Gram matrix
\(Q=U^*B^{-1}U\), using the inverse restricted to that space.
The nonzero eigenvalues of the correction relative to \(B\) are
those of \(Q^{1/2} M Q^{1/2}\). At most one is negative because
\(\det M=-b^2\). Consequently \(B+UMU^*\) is positive definite
exactly when
\[
1+aQ_{00}+2bQ_{01}-b^2\det Q>0.
\]
Equality gives a null direction. When invertible, the exact update
to \(B^{-1}\) is \(-B^{-1}U(M^{-1}+Q)^{-1}U^*B^{-1}\).
Thus two background inverse actions suffice for this test and
inverse correction.

Taking \(B=B_{\rm id}\) measures the adverse direction against
ideal curvature. Freeze cells with zero density and take
\(B_{\rm id}[v,v]=\sum_{i,p} h\,v_{ip}^2/\rho_{ip}\) on the
positive-density cells of each species, with cell volume \(h\).
The inverse on its zero-mass tangent pairs the fields through the
weighted covariance
\[
Q_{ab}=h\sum_{i,p}\rho_{ip}(g_{a,ip}-\bar g_{a,i})(g_{b,ip}-\bar g_{b,i}),
\qquad
\bar g_{a,i}=\frac{h}{N_i}\sum_p\rho_{ip}g_{a,ip}.
\]
This follows by subtracting one mass multiplier per species in the
ideal inverse. In particular, if \(m\) is the magnitude of the
negative eigenvalue in this ideal metric, any actual background
satisfying \(B[v,v]\ge\gamma B_{\rm id}[v,v]\) with \(\gamma>m\)
gives positive total curvature on the same tangent space.

For the 81 smooth archive points, the rational reconstruction of
\(M\) and the window weights gives intervals overlapping every entry
of the prior fixed-mass \(\Phi\)-Hessian certificate. The spectral
estimate uses midpoint coefficients, the archived cell form factor,
and a numerical FFT. The largest adverse eigenvalue magnitude is
0.01914 at asc_30, about **1.91% of ideal curvature**. The median is
0.01688. The largest positive eigenvalue is 0.01126 at desc_24.
These estimates give a numerical scale for the rank-two term. The
background curvature of the full \(\Omega\) still requires its own
bound, including the weighted kernels and FMT.

- [Exact Gram identity and 81-point numerical replay](../tools/audit_scrda_mass_tangent_curvature.py)

## Negative ideal-plus-tail directions

Consider a sector \(A\) consisting of coordinate indices 13 through 38
along one axis of the periodic 52³ cell. Let \(p=N_{\mathrm{CO_2},A}/
N_{\mathrm{CO_2}}\). Transfer CO₂ between the two halves with
\(v_{\mathrm{CO_2}}=\rho_{\mathrm{CO_2}}(\mathbf1_A-p)\) and
\(v_{\mathrm{CH_4}}=0\). This preserves each mass, is zero on
zero-density cells, and has exact ideal curvature
\(I=N_{\mathrm{CO_2}}p(1-p)>0\).

For the archived discrete scRDA energy, the tail curvature is
\[
D^2 F_{\rm tail}[v,v]
 = \frac{1}{G_t}\sum_m \Lambda_m \langle v,K_m v\rangle
 + D\Phi[v]^\mathsf T F_{\Phi\Phi}D\Phi[v].
\]
The real-space sector mass is summed as exact binary rationals. The
integer interval DFT encloses both the sector direction and the
reference perturbed by \(\pm v\). Polarization of the two latter
quadratics yields \(D\Phi[v]\). The weighted-kernel term combines the
window polynomials before enclosing the root. This uses the pinned
profile and core-plus-exterior kernel tables with their cell form
factor. If the reference density is invariant under the half-cell
translation along the chosen axis, the sector direction is odd and
each kernel image of the reference is even. Then \(D\Phi[v]=0\)
exactly. The archived interval calculation directly bounds the
implicit correction without assuming translation symmetry.

The following curvatures are divided by \(I\). The ideal-plus-tail
column is a rational interval rounded outwards for display. At each
of the four loaded points the interval is strictly negative, and the
implicit correction has magnitude less than \(10^{-5}\) on that
direction. The attraction creating the negative curvature comes from
the weighted kernel.

| Archived point | Axis | Ideal + tail | WB1, numerical | Packing wall, numerical | Full directional curvature, approximate |
| --- | --- | ---: | ---: | ---: | ---: |
| asc_01 | x | [0.99999928, 0.99999930] | 0.000001 | negligible | 1.000 |
| desc_05 | x | [0.99286, 0.99288] | 0.00738 | negligible | 1.00025 |
| asc_20 | y | [−0.70701, −0.70666] | 2.878 | 0.000001 | 2.172 |
| asc_25 | y | [−1.21352, −1.21277] | 4.579 | 2.546 | 5.912 |
| asc_30 | z | [−1.37209, −1.37114] | 5.807 | 6.138 | 10.574 |
| desc_50 | y | [−1.24074, −1.24036] | 8.665 | 4.628 | 12.053 |

The hard-sphere replay uses the archived vector White Bear I choice,
the pinned MOF52 sphere spectra, and the logged packing wall
\(\exp[80(n_3-0.7)]\). It reproduces the archived maximum \(n_3\)
within \(6\times10^{-7}\) at all six states. Direct centered
energy differences check the analytic directional second derivatives
of both terms. The external potential and fixed chemical potentials are
linear in the densities. WB1 alone supplies more than the deficit on
each of the four loaded directions, and the wall contributes another
6.138 ideal units on asc_30. The full curvatures in the last column
use numerical FMT and wall evaluations and cover only these six
directions.

- [Rational sector certificate](../tools/certify_scrda_sector_curvature.py)
- [Numerical WB1 and wall replay](../tools/audit_scrda_sector_wb1.py)

## Matrix-free soft-mode estimates

On the same frozen support, write \(v_i=\sqrt{\rho_i}\,y_i\) and
restrict \(y_i\) to the orthogonal complement of
\(\sqrt{\rho_i}\) on each species' positive-density cells. A
Householder transformation gives Euclidean coordinates on that
space. The constant voxel volume cancels in the Rayleigh quotient,
and the ideal contribution becomes the identity.

The nonideal action uses the scRDA weighted kernel, the two-field
implicit correction and the vector WB1 term \(W^*L_{\rm WB1}W\),
where \(W\) is the archived weighted-density map and \(L_{\rm WB1}\)
is the local Hessian of the scalar free energy in its ten channels.
The packing wall adds a positive semidefinite action with local
coefficient \(80^2\exp[80(n_3-0.7)]\) in the \(n_3\) channel.
The wall-on and wall-omitted calculations use the same density,
support, tail tables and background weighted fields.

The replay checks the species-mass constraints, ideal norm,
adjoint symmetry and the directional WB1 quadratic form. It also
reproduces the interval-certified kernel and implicit contributions
on the earlier half-cell transfer directions before searching for
soft modes. A Lanczos iteration targets the two smallest algebraic
Ritz values. A directly recomputed residual tests each returned
eigenpair of the numerical operator.

All four wall-on calculations have dimension 162,334 after imposing
the two mass constraints. The smallest returned candidates are
listed below. Every curvature uses ideal units. The implicit
contribution is negligible at the displayed precision.

| Archived point | Lowest Ritz estimate | Weighted tail kernel | WB1 | Packing wall |
| --- | ---: | ---: | ---: | ---: |
| asc_20 | +0.3803 | −0.1204 | −0.4993 | less than 0.0001 |
| asc_25 | +0.2661 | −0.1145 | −0.7672 | +0.1479 |
| asc_30 | +0.3207 | −0.0977 | −0.6737 | +0.0921 |
| desc_50 | +0.2109 | −0.0525 | −0.8914 | +0.1549 |

WB1 contributes negative curvature on all four soft directions.
The CO₂ component accounts for about 70% to 82% of their squared
ideal norm. The largest residual among the two
returned candidates at each of the four points is below
\(5.7\times10^{-5}\).

With the wall curvature omitted on the same frozen states, the
lowest returned Rayleigh quotients are \(-0.2692\) at asc_30 and
\(-0.2343\) at desc_50. Centered energy differences on these
directions reproduce the analytic WB1 and wall curvatures. Restoring
the original wall contributes \(+4.2215\) and \(+1.9098\) on
the respective negative directions. If only the amplitude of the
wall term is multiplied by \(\alpha\) at fixed density, nonnegative
curvature on each such direction requires
\(\alpha\ge -\langle v,H_{\rm off}v\rangle/
\langle v,H_{\rm wall}v\rangle\). The estimated necessary fractions
are 0.0638 and 0.1227, respectively.

The negative Rayleigh tests diagnose the effect of the wall on the
frozen constrained Hessian. The wall-on lower bounds are certified below
for [`asc_20`](#full-fixed-mass-bound-for-asc_20),
[`asc_25`](#full-fixed-mass-bound-for-asc_25), and
[`asc_30` and `desc_50`](#full-fixed-mass-bounds-for-asc_30-and-desc_50).
The equilibrium density without the wall remains open.

- [Matrix-free curvature replay](../tools/audit_scrda_tangent_spectrum.py)

## Wall-amplitude threshold at fixed density

Write \(H(\alpha)=H_0+\alpha W\) with \(W=H_{\rm wall}\succeq0\)
in the same ideal-normalized mass-tangent coordinates. Its smallest
Rayleigh value is nondecreasing and concave in \(\alpha\), as the
pointwise infimum of affine Rayleigh quotients. If \(H_0\) has a
negative direction in \(\ker W\), adding any amount of the wall
leaves a negative direction. Otherwise the exact nonnegativity
threshold is the supremum of \(-v^\mathsf TH_0v/(v^\mathsf TWv)\)
over directions with \(v^\mathsf TWv>0\), clipped below at zero.
That supremum may be infinite.

The null space matters on this grid. The wall action factors through
one \(n_3\) field. On the fixed-mass tangent its image under that
field map has zero mean, so \(\operatorname{rank}(W)\le140{,}607\).
The wall null space has dimension at least \(21{,}727\) at these
points. Split the tangent into \(\ker W\) and its orthogonal
complement and write
\[
H_0=\begin{pmatrix}A&B\\ B^\mathsf T&C\end{pmatrix},
\qquad W=\operatorname{diag}(0,D),\qquad D\succ0 .
\]
Finite stabilization is possible precisely when \(A\succeq0\)
and \(B^\mathsf T\ker A=0\). Necessity follows by testing vectors
in \(\ker W\) and by varying their amplitude at fixed complementary
component. With those conditions, completing the square using
\(A^\dagger B\) reduces nonnegativity of \(H(\alpha)\) to that of
\(C-B^\mathsf TA^\dagger B+\alpha D\). Thus the exact threshold
is the nonnegative part of the largest eigenvalue of
\(D^{-1/2}(B^\mathsf TA^\dagger B-C)D^{-1/2}\).
The two-dimensional rational checks cover both finite stabilization
and failure caused by cross coupling to a null direction.

For the two loaded fields that had negative no-wall directions,
the numerical search collects two Lanczos modes at each tested
\(\alpha\). Every sampled value is then retested in the common span
of all collected directions. An independently seeded solve at the
positive endpoint adds directions before the final check. This
cross-test is relevant when two soft branches exchange order.
In an orthonormal basis \(Q\) for the shared span, the maximum wall
requirement in that span is the largest generalized eigenvalue of
\((-Q^\mathsf TH_0Q,Q^\mathsf TWQ)\). The run checks that the
second form is positive definite on its retained span. It separately
checks the wall and WB1 energies by centered differences on the
direction that attains this projected requirement.

| Frozen point | Tested sign-change interval for \(\alpha\) | Endpoint Rayleigh values | Trial-space requirement |
| --- | ---: | ---: | ---: |
| asc_30 | [0.09375, 0.109375] | −0.01514, +0.01018 | 0.10297 |
| desc_50 | [0.15625, 0.171875] | −0.000477, +0.01235 | 0.15667 |

The negative Rayleigh values supply adverse directions. The
positive endpoints describe the numerical searches and the
retained trial spaces. The [full-space sufficient bound](#certified-wall-amplitude-bounds)
below uses the original wall-on spectrum and an upper bound on the
wall operator. At stiffness 80, moving the wall's packing threshold
from 0.70 to 0.73 multiplies its fixed-state curvature by
\(\exp(-2.4)\simeq0.0907\). On the optimized trial directions
this gives Rayleigh estimates of about −0.0197 and −0.0746,
respectively. The comparison keeps the original frozen profiles.

- [Wall-amplitude trial-space replay](../tools/audit_scrda_wall_threshold.py)

## Certified wall-amplitude bounds

At each of the two loaded profiles, use a numerical Ritz vector to
choose a density direction \(v\). Treat its binary64 entries as
dyadics and subtract each species' mass drift by an exact rational
multiple of its reference density. This gives a nonzero direction
on the positive support with both species mass variations zero.
The integer Fourier intervals enclose the tail, WB1, and wall
quadratic forms on this same direction. Its ideal norm is enclosed
independently. Testing the wall contribution separately gives the
directional requirement \(-v^\mathsf TH_0v/(v^\mathsf TWv)\).

For the sufficient bound, write \(w(x)\) for the wall second
derivative with unit amplitude and \(d_i=\max_x\rho_i(x)\). The
packing convolution on a fixed-mass direction has zero DC input.
Weighted Cauchy–Schwarz at each remaining Fourier mode and Parseval
give \(W\preceq U I\) in the ideal metric, with
\[
U=\max_x w(x)\ \max_{k\ne0}\sum_i d_i|\widehat K_{3,i}(k)|^2 .
\]
The interval bound uses the effective real-transform symbols. The
full-wall result \(H(1)\succ0.049I\) now gives
\(H(\alpha)\succeq[0.049-(1-\alpha)U]I\) for \(\alpha\le1\).
Larger amplitudes preserve positivity because \(W\succeq0\).

The bounds refer to fixed-mass curvature on the two archived
profiles with their densities held fixed. At stiffness 80 the
threshold change from 0.70 to 0.73 scales the wall by
\(\exp(-2.4)\), enclosed by inverting the positive Taylor interval
for \(\exp(2.4)\).

| Frozen profile | Trial wall requirement | Upper bound on \(U\) | Rayleigh enclosure at threshold 0.73 |
| --- | ---: | ---: | ---: |
| asc_30 | [0.10288, 0.10305] | 6031 | [−0.01994, −0.01967] |
| desc_50 | [0.15658, 0.15676] | 6045 | [−0.07490, −0.07469] |

The exact fixed-mass nonnegativity threshold for \(\alpha\) therefore
lies in \((0.10288,0.999993]\) at asc_30 and in
\((0.15658,0.999993]\) at desc_50. The sufficient endpoint gives a
positive lower bound on the full fixed-mass tangent. Its proximity
to one reflects the uniform wall-operator upper bound.
The [reduced-wall folded checks](#positive-full-hessian-with-reduced-wall-amplitude)
below give sharper sufficient amplitudes for both profiles.

- [Interval replay of the wall-amplitude bounds](../tools/certify_scrda_wall_amplitude.py)
- [Lean inequalities for wall scaling](../research_notes/scrda-bracket-selection/frozen_curvature_transfer.lean)

## Shape-relaxed species-mass curvature

Let \(h\) be the voxel volume and \(N_i=h\sum_x\rho_i(x)\).
On the positive-density support, use the ideal metric divided by
\(h\). The two normal directions \(m_i\) to the fixed-mass tangent
have component \(\rho_i/\sqrt{\sum_x\rho_i(x)}\) in species \(i\)
and zero in the other species. They are orthonormal and a normal
coordinate \(a_i\) changes the physical mass by
\(\delta N_i=\sqrt{hN_i}\,a_i\).

Write the full ideal-normalized Hessian in tangent and normal
coordinates as \(\begin{pmatrix}A&B\\B^\mathsf T&C\end{pmatrix}\).
If \(A\succ0\), relaxing the tangent at given masses gives the
Schur complement \(S=C-B^\mathsf TA^{-1}B\). The full Hessian
is then positive definite precisely when \(S\succ0\).
For a trial solution \(X\) of \(AX=B\), set \(R=B-AX\).
Direct substitution of the relaxed variation \((-Xa,a)\) gives
\[
S_{\rm trial}=C-B^\mathsf TX-X^\mathsf TB+X^\mathsf TAX,
\qquad
S_{\rm trial}-S=R^\mathsf TA^{-1}R.
\]
An available bound \(A\succeq a_0 I\) with \(a_0>0\) would enclose
the error by \(R^\mathsf T R/a_0\). A negative Rayleigh value of
\(S_{\rm trial}\) already gives a negative full-space direction.
At a regular stationary state of the same frozen model, the
predicted local species-mass response to changes in the two
reduced chemical potentials is
\(\operatorname{diag}(\sqrt{N_i})S^{-1}\operatorname{diag}(\sqrt{N_i})\).

The replay uses the five fields \((\delta N_i,\Lambda\cdot
\delta\Phi,\partial_{\sigma_j}\Lambda\cdot\delta\Phi)\).
The affine-reproduction identities of the window supply a right
inverse for their reduced coordinate map by using the all-ones
vector and the two node-coordinate vectors centered at \(\sigma\).
This compresses the midpoint of the saved 27-dimensional Hessian intervals.
The weighted tail kernel is mean-free while the hard-sphere and
wall channels keep the mass perturbation's zero Fourier mode.
Two tangent inverse actions give the relaxed block. The mass
normalization and residual identity are checked in exact rational
arithmetic. The total-mass curvature before relaxation is also
compared to an independent scalar differentiation using
\(\rho\mapsto s\rho,\ N\mapsto sN,\ \Phi\mapsto s^2\Phi\).

| Frozen point | Smallest eigenvalue of \(S_{\rm trial}\) | Largest eigenvalue | Estimated CH₄–CO₂ mass response |
| --- | ---: | ---: | ---: |
| asc_20 | 0.9049 | 1.7974 | −11.71 |
| asc_25 | 0.9570 | 4.8161 | −19.08 |
| asc_30 | 0.9583 | 6.4968 | −22.48 |
| desc_50 | 0.9376 | 9.0456 | −38.11 |

These are results with the original wall and the archived tables.
The largest relative tangent-solve residual was \(2.1\times10^{-6}\).
The independent common-scaling check agreed within
\(5.3\times10^{-6}\) in ideal units. At each point, numerical shape
relaxation leaves a positive two-dimensional mass block. The
negative off-diagonal response describes competition in the local
linearization with the frozen tables. The [summary of certified
bounds](#full-fixed-mass-bounds-for-asc_30-and-desc_50) combines
the interval mass-block and residual checks with the tangent bounds.

- [Shape-relaxed mass-curvature replay](../tools/audit_scrda_mass_response.py)

## Interval certificate for the unrelaxed mass block

Use fractional mass coordinates \(\rho_i\mapsto(1+a_i)\rho_i\).
Write \(M\) for the corresponding physical Hessian. For each
tail table, the Fourier calculation encloses the three pair
contributions to \(\Phi_m\) separately. Under this variation they
scale by \((1+a_0)^2,\ (1+a_0)(1+a_1),\ (1+a_1)^2\).
The interval chain rule uses these first and second derivatives
and the already archived reduced jets. A second calculation
reconstructs the implicit branch directly in \((a_0,a_1,t)\).
It centers the local splines in the two species densities and
combines the window coefficients before interval evaluation.
The intersection of the two enclosures is used for the tail block.

The WB1 and wall terms use the reconstructed binary64 weight
symbols from the pinned MOF52 archive as exact discrete inputs.
The integer interval DFT encloses the weighted fields of each
species separately. The inverse completes the interior half
spectrum and takes the real part of the full inverse, including
the two end planes. The four-point exact-transform examples
check both kinds of modes. Pointwise WB1 and wall terms use
IEEE binary64 basic operations with outward endpoint rounding.
The tail of the WB1 series and its first two derivatives are
bounded geometrically on \(|n_3|\le0.8\), and the wall exponential
has a range-reduced Taylor remainder. Polarization gives the
mixed entry. The ideal contribution adds \(N_i\) to each
amplitude diagonal.

With \(D=\operatorname{diag}(N_i)\), the earlier ideal-normalized
block is \(C=D^{-1/2}MD^{-1/2}\). To certify \(C\succ0.95 I\)
without relying on a numerical eigensolver, use the first
diagonal and determinant of \(M-0.95D\), with both quantities
enclosed outwards.

| Frozen point | \(C_{00}\) enclosure | \(C_{01}\) enclosure | \(C_{11}\) enclosure |
| --- | ---: | ---: | ---: |
| asc_20 | [1.42710, 1.42715] | [0.63416, 0.63421] | [1.80839, 1.80844] |
| asc_25 | [2.34424, 2.34436] | [2.60843, 2.60861] | [6.02481, 6.02493] |
| asc_30 | [3.65175, 3.65185] | [5.22026, 5.22049] | [11.30462, 11.30476] |
| desc_50 | [7.72895, 7.72903] | [9.40313, 9.40332] | [14.17510, 14.17522] |

The common lower bound is strict. The weakest determinant
enclosure for \(C-0.95I\) occurs at asc_20. In all four cases
\(C_{01}>0\), so the mixed entry of the inverse stiffness for
fixed shape is strictly negative. The
[shape-relaxed cross response](#cross-response-after-shape-relaxation)
uses the tangent bound and residual to enclose the corresponding
relaxed entry.

- [Integer transform and interval mass-block certificate](../tools/certify_scrda_frozen_mass_block.py)

## Interval certificate on the mass-relaxation trial space

The two numerical tangent solves supply binary64 shape corrections
\(s_{i,j}(x)\), one for each mass coordinate \(i\) and species
component \(j\). Promote those arrays to exact dyadic inputs and
define the physical trial directions by
\[
v_{i,j}=s_{i,j}+
\left(\delta_{ij}-\frac{\sum_x s_{i,j}(x)}{\sum_x\rho_j(x)}\right)\rho_j .
\]
The sums and the mass adjustment are exact rationals. Thus
\(h\sum_xv_{i,j}=\delta_{ij}N_j\) and the directions stay on the
archived positive support. The certificate applies to these exact
directions regardless of the numerical tangent-solve error.

Use a common fixed-point scale in the three integer transforms
of \(\rho,v_0,v_1\). Bound the forward error from the outward
intervals for the mass adjustment before multiplying the weights.
For each Fourier quadratic, polarize with \(\rho+v_i\) and
\(v_0+v_1\) to enclose \(D\Phi\) and \(D^2\Phi\). This supplies
the six coefficients of \(\Phi_m(\rho+a_0v_0+a_1v_1)\).
Apply both the archived reduced jet and the centered direct
amplitude calculation to those coefficients. Compute the WB1,
packing-wall, and ideal terms with outward interval operations
on the same directions, keeping the hard-sphere and wall zero
modes. Dividing by the mass factors gives \(S_{\rm trial}\)
in the earlier ideal-normalized normal coordinates.

| Frozen point | \((S_{\rm trial})_{00}\) | \((S_{\rm trial})_{01}\) | \((S_{\rm trial})_{11}\) |
| --- | ---: | ---: | ---: |
| asc_20 | [1.34521, 1.34527] | [0.44617, 0.44624] | [1.35697, 1.35702] |
| asc_25 | [1.95326, 1.95341] | [1.68875, 1.68896] | [3.81973, 3.81986] |
| asc_30 | [2.36769, 2.36780] | [2.41232, 2.41245] | [5.08736, 5.08746] |
| desc_50 | [4.06255, 4.06298] | [3.94563, 3.94673] | [5.92020, 5.92070] |

The interval leading entry and determinant give
\(S_{\rm trial}\succ0.9I\) at all four points. Subtracting these
outer intervals from the preceding frozen-block intervals gives
\(C-S_{\rm trial}\succ0\). The weakest determinant lower bound
exceeds \(0.00157\). Thus the chosen shape corrections soften
every nonzero mass variation while retaining positive curvature
on the trial space. The optimized Schur complement still differs
by \(R^\mathsf T A^{-1}R\) if the tangent block is positive.
Bounding that term requires a certified tangent lower bound
and residual enclosure.

- [Exact-mass trial-space certificate](../tools/certify_scrda_trial_mass_block.py)

## Certified tangent residual for the mass trial directions

For each exact mass-amplitude direction \(v_i\) from the preceding
test, enclose its Hessian potential \(Y_i\). The tail has a
mean-free direct kernel and the derivative of
\(F_{\Phi_m}=\Lambda_m/(2G_t)\). In the latter term the spatially
constant potentials from the mass derivatives drop out under
tangent projection. Writing \(K_\Lambda=\sum_m\Lambda_m K_m\)
and using the shape derivatives of the same weight combination
gives the nonconstant tail contribution
\[
\frac{K_\Lambda v_i}{G_t}
+\sum_j\frac{\delta_i\sigma_j}{G_t}K_{\partial_j\Lambda}\rho
-\frac{\delta_iG_t}{G_t^2}K_\Lambda\rho .
\]
The centered interval jets give \(\delta_i\sigma\) and
\(\delta_iG_t\) along the implicit root. The archived radial tables
are combined as polynomials before enclosing the root, with the
cell form factor enclosed separately.

For WB1 and the packing wall, enclose the weighted test direction,
apply the pointwise Hessian, then apply the real Fourier adjoint.
For an interval source to the adjoint, evaluate its binary64
midpoint by the integer transform. Bound the remaining input
error using its Euclidean norm and the convolution row norm from
Parseval. On half spectra the interior modes have multiplicity
two and both end planes have multiplicity one.

The squared norm of the ideal-metric projected residual column
is bounded by
\[
\|R_i\|^2\ \le\
\frac{h}{N_i}\sum_{j,x}\rho_j(x)\bigl(Y_{i,j}(x)-c_{i,j}\bigr)^2
\]
for any constants \(c_{i,j}\), with the sum on positive support.
The exact projection uses the weighted mean, which minimizes the
right-hand side. The chosen constants come from the interval
midpoints and are used only as exact numerical trial constants.
The factor \(h/N_i\) converts each amplitude direction to a unit
mass coordinate. The sum of the two column bounds controls
\(\|R\|_2^2\) by its squared Frobenius norm.

If \(A\succeq a_0 I\) for \(a_0>0\), a certified squared residual
bound \(T\) and the preceding trial-space result combine to give
\[
S=S_{\rm trial}-R^\mathsf TA^{-1}R
\ \succ\ (0.9-T/a_0)I .
\]
Here \(A\) is the full fixed-mass Hessian, including the archived
wall. In particular this argument uses a lower bound for the entire
tangent operator.

| Frozen point | Upper bound on \(\|R\|_F^2\) |
| --- | ---: |
| asc_20 | \(1.85\times10^{-8}\) |
| asc_25 | \(1.40\times10^{-6}\) |
| asc_30 | \(3.65\times10^{-7}\) |
| desc_50 | \(9.69\times10^{-5}\) |

The bound is strictly below \(10^{-4}\) in all four cases.
Consequently a certified tangent lower bound of \(A\succeq10^{-3}I\)
would give \(S\succ0.8I\) for all four frozen states. This residual
certificate supplies the remainder in the Schur estimate. The
[full tangent bound for `asc_20`](#full-fixed-mass-bound-for-asc_20)
uses this result to certify its relaxed mass curvature.

The combined replay certifies both \(S_{\rm trial}\) and the residual
from the same mass-constrained trial vectors in one run. It shares
their density and trial transforms, tail-kernel coefficients and
weighted fields between the two interval calculations.

The Lean replay of the exact inequalities checks adding the sector
bounds, transferring them to the original ideal metric, and completing
the square for the relaxation residual. The archive intervals and the
operator decomposition supply its hypotheses.

- [Lean inequalities for the frozen curvature transfer](../research_notes/scrda-bracket-selection/frozen_curvature_transfer.lean)

- [Tangent residual certificate](../tools/certify_scrda_trial_residual.py)

## Certified Fourier complement for the tangent Schur test

On the fixed-mass tangent write the quadratic form in physical
density coordinates and divide out the voxel volume. Let \(W\)
be the ten-channel FMT weight map, \(L_x\) its local WB1 plus
packing-wall Hessian, and \(K\) the mean-free weighted tail kernel.
The ideal part is \(\|v\|_{\rho^{-1}}^2\), and the remaining
implicit correction vanishes if \(\ell_0(v)=\Lambda\cdot
D\Phi[v]=0\). One scalar condition suffices because every
fixed-mass correction term contains \(\ell_0\).

Build a constant lower matrix \(L_*\) with \(L_x\succeq L_*\)
at every cell. The local interval calculation gives ranges for
each entry. Pick symmetric off-diagonal anchors, setting the
scalar–vector entries of the anchor to zero. If \(e_{ij}\)
bounds the off-diagonal deviation, choose positive scales \(s_i\)
and set \((L_*)_{ii}=\inf_x L_{x,ii}-\sum_{j\ne i}e_{ij}s_j/s_i\).
The congruence by \(\operatorname{diag}(s_i)\) makes
\(L_x-L_*\) diagonally dominant with nonnegative diagonal.

Set \(\eta=0.01\) and \(d_i=\max_x\rho_i(x)\). After reserving
\(\eta\|v\|_{\rho^{-1}}^2\), the remaining ideal part bounds the
constant density form \((1-\eta)\operatorname{diag}(1/d_i)\).
On \(\ell_0=0\) this gives the two-species Fourier comparison
\[
M(k)=(1-\eta)\operatorname{diag}(1/d_i)
       +\widehat K(k)+\widehat W(k)^* L_*\widehat W(k).
\]
For a mode where \(M(k)\) is certified positive, retain both
polarizations. For a mode with only one verified positive
direction, restrict to that direction and count one constraint.
Other modes count two constraints. On the two half-spectrum end
planes the FMT multiplier is first projected to its effective
Hermitian representative. Conjugate flags are paired, and the
interior half-spectrum multiplicity is two. The zero mode is
already excluded by the fixed masses.

The resulting subspace \(V\) satisfies \(A|_V\succeq0.01I\)
in the ideal metric. The number of Fourier constraints plus
one for \(\ell_0\) bounds its codimension. For the target
\(A\succeq10^{-3}I\), the block of \(A-10^{-3}I\) on \(V\)
is strictly positive. Completing the square reduces the full
test to positive semidefiniteness of the Schur complement on
the ideal-orthogonal complement of \(V\).

The positive scales are selected from the channel maxima and
several bandwise root-mean-square choices. For given mean square
weights \(q_i>0\), \(s_i\propto\sqrt{q_i}\) minimizes the sum of
diagonal deductions weighted by \(q_i\). Each pair contributes
\(e_{ij}(q_i s_j/s_i+q_j s_i/s_j)\), which attains its
arithmetic–geometric mean bound at that scaling. Numerical
mode counts select a candidate band. The certificate then
rebuilds the lower matrix using the selected binary64 scales
as exact positive numbers and repeats all modal tests with
intervals.

| Frozen point | Real modes losing one / two polarizations | Certified positive subspace dimension, at least | Remaining Schur dimension, at most |
| --- | ---: | ---: | ---: |
| asc_20 | 12,110 / 0 | 150,223 | 12,111 |
| asc_25 | 41,882 / 0 | 120,451 | 41,883 |
| asc_30 | 44,622 / 0 | 117,711 | 44,623 |
| desc_50 | 60,142 / 26 | 102,139 | 60,195 |

Each full fixed-mass tangent has dimension 162,334. The first
dimension bound counts a subspace with lower curvature 0.01
and also bounds, by its codimension, the number of eigenvalues
of \(A\) below 0.01. The Schur reduction accounts for coupling
between the subspaces. The full bound for `asc_20` is certified below.

- [Local and Fourier interval comparisons](../tools/certify_scrda_fourier_complement.py)

## FCC translation sectors of the tangent Schur test

On the \(52^3\) grid set \(m=26\). The positive-density support of
each species at all four frozen points is invariant under
\(G=\{(0,0,0),(m,m,0),(m,0,m),(0,m,m)\}\). An individual half-axis
shift changes the support. Each \(G\)-orbit has four points. The four
real characters can be labeled by the signs of the two generators
\((m,m,0)\) and \((m,0,m)\), or equivalently by the parities of
\(k_x+k_y\) and \(k_x+k_z\) in Fourier coordinates. There are
40,584 dimensions in each character before imposing the masses.
Both mass constraints belong to the trivial character, leaving
40,582 dimensions there.

Write the original quadratic form as \(H=D+K+W^*LW+\mathcal R\)
with the voxel volume divided out. The fixed-mass implicit part has
the form \(\mathcal R[v]=h(a\ell_f(v)^2+2b\ell_f(v)\ell_g(v))\),
with voxel volume \(h\), unweighted cell sums as linear pairings against
\(f=2K_\Lambda\rho\) and \(g=2K_{\Lambda_t}\rho\), and the
coefficients \(a,b\) from the fixed-mass rank formula above. Let a
bar denote the exact average over \(G\). Define \(\bar H\) by using
the ideal form \(D_s=\operatorname{diag}(1/\bar\rho)\), the local
matrices \(\bar L\), and the rank features \(\bar f,\bar g\), keeping
the Fourier kernel and both rank coefficients fixed. All four
characters are orthogonal in the \(D_s\) metric, and \(\bar H\)
splits into these four sectors. Both averaged features vanish as
linear forms on the three nontrivial sectors. The preceding
Fourier complement bound applies within each sector because
\(\bar L\succeq L_*\) and \(\max_x\bar\rho_i(x)\le d_i\).

| Frozen point | \((+,+)\) Schur dimension, at most | \((+,-)\) | \((-,+)\) | \((-,-)\) |
| --- | ---: | ---: | ---: | ---: |
| asc_20 | 3,069 | 3,014 | 3,014 | 3,014 |
| asc_25 | 10,435 | 10,488 | 10,480 | 10,480 |
| asc_30 | 11,065 | 11,182 | 11,188 | 11,188 |
| desc_50 | 15,025 | 15,070 | 15,050 | 15,050 |

Relative to \(D_s\), define \(\epsilon_D,\epsilon_L,\epsilon_R\)
as bounds on the differences in the ideal, local FMT and implicit
rank forms, respectively. The ideal defect is bounded by
\(\max_{i,x:\rho_i>0}|\bar\rho_i/\rho_i-1|\). For the local term,
a positive diagonal matrix \(\Gamma\) dominates both signs of
\(L_x-\bar L_x\) by scaled diagonal dominance. With
\(P=\operatorname{diag}(d_i)\), the Fourier trace bound is
\[
\epsilon_L=\max_k\operatorname{tr}\bigl(P^{1/2}\widehat W(k)^*\Gamma
                       \widehat W(k)P^{1/2}\bigr).
\]
For each cell let \(n=W\rho\), \(\bar n=W\bar\rho\), and
\(\Delta L=L(n)-L(\bar n)\). Bound \(\Delta L\) by the interval
of directional derivatives along the segment \(\bar n\) to \(n\),
using \(W(\rho-\bar\rho)\) as the direction. The invariant term
\(L(\bar n)\) cancels from \(L-\bar L=\Delta L-\overline{\Delta L}\).
For the third derivative of the WB1 series, a coefficient at degree
\(d\) before differentiation contributes at most \(d x^{d-3}\) in
absolute value when \(|n_3|\le x=4/5\). After degree \(m_0=96\), the
tail is bounded by
\(x^{m_0-2}((m_0+1)/(1-x)+x/(1-x)^2)\).

For the implicit correction, weighted Cauchy–Schwarz bounds each
linear pairing. With \(F_0=\|\bar f\|_{\bar\rho}\),
\(dF=\|f-\bar f\|_{\bar\rho}\), and analogous \(G_0,dG\), use
\[
\epsilon_R=h\bigl[|a|(2F_0 dF+dF^2)
             +2|b|(F_0dG+G_0dF+dF\,dG)\bigr].
\]
The small difference fields are transformed from \(\rho-\bar\rho\)
using their own integer Fourier scale. With
\(\epsilon=\epsilon_D+\epsilon_L+\epsilon_R\), the sufficient
target on each symmetric sector is
\[
\bar H\succeq \beta D_s,\qquad
\beta\ge \epsilon+(1+\epsilon_D)10^{-3}.
\]
Indeed, \(H\succeq(\beta-\epsilon)D_s\) and
\(D\preceq(1+\epsilon_D)D_s\). The target therefore transfers to
the original \(H\succeq10^{-3}D\).

| Frozen point | Upper bound on \(\epsilon\) | Sufficient \(\beta\) |
| --- | ---: | ---: |
| asc_20 | \(1.650\times10^{-4}\) | 0.00116500 |
| asc_25 | \(6.961\times10^{-7}\) | 0.001000697 |
| asc_30 | \(1.441\times10^{-10}\) | 0.001000001 |
| desc_50 | \(1.377\times10^{-4}\) | 0.001137679 |

The verifier establishes that the common target \(\beta=0.0012\)
suffices for all four points. It is below the certified Fourier
complement floor of 0.01, so each remaining check is a Schur
complement at this target. The largest such block is of dimension
15,070. The certificates below close the test for `asc_20` using
smaller inversion sectors.

- [FCC sector and perturbation certificate](../tools/certify_scrda_translation_sectors.py)

## Inversion parity within the FCC sectors

All four archived supports are invariant under the cell-centered
inversion \(I:x\mapsto-\mathbf1-x\pmod{52}\). It commutes with the
FCC translations. Each nonidentity translation acts without
fixed points. An inversion followed by an FCC translation would
fix \(x\) only if \(2x=g-\mathbf1\pmod{52}\), whose right-hand
entries are odd. Thus the eight-element action is free, giving
20,292 dimensions per character before mass constraints. Only
the character even under both translations and inversion loses
the two mass dimensions.

The tail symbols are real and even. The four scalar FMT symbols
are even and the six vector symbols are odd under \(k\mapsto-k\)
after applying the real-transform end-plane projection. Thus the
weighted density map intertwines inversion on densities with
inversion and an extra channel sign matrix
\(J=\operatorname{diag}(1,1,1,1,-1,-1,-1,-1,-1,-1)\) on FMT
fields. WB1 depends on its vector channels through their dot
products and squared norms, and the wall depends on \(n_3\).
Consequently \(L(Jn)=J L(n)J\).

Average \(\rho,f,g\) over all eight operations as scalar fields.
For the local WB1 Hessian use \(J L_{\rm WB1}(Ix)J\) in the inversion
terms. Apply the same channel signs to the mean field and to the
averaged entries of \(\Delta L\) in the directional defect calculation.

Let \(w(x)=6400\exp(80(n_3(x)-0.7))\) be the wall curvature and let
\(d=\sup_x|n_3(x)-\bar n_3(x)|\). The packing fields at any two points
of an orbit differ by at most \(2d\), so with \(s=160d\),
\[
w(x)\ge e^{-s}w(gx)\ge (1-s)w(gx)
\quad\Longrightarrow\quad w(x)\ge(1-s)\bar w(x).
\]
The certificate encloses \(d\) by the difference-first integer
Fourier calculation and uses the resulting rational upper bound
in \(s\). The comparator uses wall curvature \((1-s)\bar w\).
The wall inequality holds as a quadratic-form bound because it
multiplies the squared \(n_3\) variation at each cell. The transfer
inequality uses the additive defects of the ideal, WB1 and rank
terms. The local Fourier lower matrix is recomputed with the
same wall scale \(1-s\). Its scalar–vector block is zero, so
it commutes with \(J\) and remains a lower bound after averaging.

A non-self-conjugate Fourier pair contributes one even and one
odd real amplitude for each discarded polarization. On a
self-conjugate mode, inversion acts by \((-1)^j\), where \(j\)
counts Nyquist indices among the three coordinates. The DC mode
has already been removed. The extra rank constraint occurs only
in the even sector of the trivial translation character.

| Frozen point | \((+,+)\) even / odd | \((+,-)\) even / odd | \((-,+)\) even / odd | \((-,-)\) even / odd |
| --- | ---: | ---: | ---: | ---: |
| asc_20 | 1,535 / 1,534 | 1,507 / 1,507 | 1,507 / 1,507 | 1,507 / 1,507 |
| asc_25 | 5,218 / 5,217 | 5,244 / 5,244 | 5,240 / 5,240 | 5,240 / 5,240 |
| asc_30 | 5,533 / 5,532 | 5,591 / 5,591 | 5,594 / 5,594 | 5,594 / 5,594 |
| desc_50 | 7,513 / 7,512 | 7,535 / 7,535 | 7,525 / 7,525 | 7,525 / 7,525 |

These are upper bounds on the remaining Schur dimensions. The
recomputed transfer bounds for the eight-sector comparator are
as follows.

| Frozen point | Upper bound on \(s\) | Upper bound on \(\epsilon\) | Sufficient \(\beta\) |
| --- | ---: | ---: | ---: |
| asc_20 | \(2.722\times10^{-5}\) | \(1.650\times10^{-4}\) | 0.00116500 |
| asc_25 | \(4.632\times10^{-10}\) | \(1.121\times10^{-8}\) | 0.001000012 |
| asc_30 | \(6.064\times10^{-13}\) | \(1.069\times10^{-11}\) | 0.00100000002 |
| desc_50 | \(8.220\times10^{-6}\) | \(3.318\times10^{-4}\) | 0.00133180 |

The common comparison target \(\beta=0.00135\) therefore suffices
to transfer the original floor of 0.001 if the remaining Schur
complements at that target are positive semidefinite. The largest
dimension bound is 7,535. The full-sector certificates below exceed
the target at all four frozen profiles.

- [Interval verifier with `--inversion`](../tools/certify_scrda_translation_sectors.py)

## Folded matrix of one odd sector at asc_20

For the \((+,-)\) FCC character and odd inversion, use one
representative for each eight-point orbit on the positive support.
Lift each ideal-normalized coordinate \(z\) to physical density by
multiplying by \(\sqrt{\bar\rho/8}\) and using the character signs.
Every lift has zero mass for each species. Both implicit rank
features are even, so the rank form vanishes here.

Write a full cell index as \(x=x_0+26a\) with
\(x_0\in\{0,\ldots,25\}^3\) and \(a\in\{0,1\}^3\). The two
FCC octant representatives are \(a=0,e_x\). For a fixed translation
character the Fourier support is the union of two parity classes
\(k=2m+b\), here \(b=(0,0,1)\) and \(b=(1,1,0)\). In the unitary
transform, the two representatives enter each class through a sum
or difference before a twist \(\exp(-2\pi i b\cdot x_0/52)\) and a
\(26^3\) transform. The two representative values are related by
the inversion sign, the character of \((0,26,26)\), and reversal of
\(x_0\) in each coordinate. Each spatial Fourier transform thus
uses the two classes on the \(26^3\) grid. The numerical code
compares the projected bilinear form with a full-grid replay.

In Euclidean orbit coordinates the matrix has the form
\(I+P^*TP\), with density lift \(P\) and
\(T=K+W^*LW\). Here \(L\) includes the averaged, relatively
discounted wall. For binary64 choices denoted by a tilde, interpreted
with exact Fourier transforms and arithmetic, interval Frobenius
bounds on the local and spectral coefficient errors imply
\[
\begin{aligned}
e_T &\le e_K+\|W\|^2 e_L
          +e_W(\|W\|+\|\widetilde W\|)\|\widetilde L\|,\\
\|P^*TP-\widetilde P^*\widetilde T\widetilde P\|
 &\le \|P\|^2 e_T
      +e_P(\|P\|+\|\widetilde P\|)\|\widetilde T\|.
\end{aligned}
\]
Each coefficient bound uses the supremum of a matrix Frobenius
norm over a cell or Fourier mode. The density-lift error uses the
maximum deviation of its square-root multiplier on support.

The interval bound on coefficient replacement is strictly below
\(6.65\times10^{-3}\). The assembled numerical matrix has dimension
20,292. Cholesky succeeded after subtracting \(0.10135I\), with
minimum computed Cholesky diagonal 0.93810 and entrywise asymmetry
below \(2.1\times10^{-17}\) before factorization. Full assembly and
factorization took about 3.7 minutes, with peak RSS below 4.4 GiB.

The verification path uses the same certified coefficients with
explicit unitary \(26\)-point Fourier matrices along each axis.
Trigonometric intervals enclose both those matrices and the octant
twists. Each complex product or contraction is built from real
binary64 operations. With unit roundoff \(u=2^{-53}\) and
\(\gamma_m=mu/(1-mu)\), the four real dot products and the final
sum or difference in a single Fourier axis have normwise error
bounded by \(4\gamma_{2m+4}\|F_{\rm stored}\|_F\) times the input
norm, where \(m=26\). This follows by expanding the product of the
rounding factors in each real dot product. The stored matrix has
Frobenius norm below 6. Allowing the coefficient error, a relative
stage budget \(\eta=2^{-35}\) also covers the twists, the small
pointwise contractions and the orbit combinations. Permutations
and projection onto real parts are exact.

Let \(d,k,w,l\) bound the stored density root and the kernel, weight
and local matrix norms used above. Each path from a coordinate
column to the output has at most 32 stages. The two mixes between
parity classes and octants have norm product one, bounded here
by two. Summing the path bounds and using the lower triangle as
the symmetric assembly gives the operator-norm error bound
\[
E_{\rm asm}\le 2\sqrt{n}\left(
   \bigl((1+\eta)^{32}-1\bigr)\bigl(1+d^2(k+2w^2l)\bigr)+2^{-500}
                      \right).
\]
Here \(n\) is the number of columns. The triangle copy costs at
most \(\sqrt{2}\) in Frobenius norm. The binary64 error model allows
gradual underflow. Each stage has fewer than \(2^{20}\) real output
components per column and dot products of length at most 26, so
an additive allowance of \(2^{-900}\) per stage suffices. Even with
the stated norm bound \(2^{11}\) per stage its total contribution
is below \(2^{-500}\).

The Cholesky factor \(C\) is a trial matrix. For the symmetric
lower triangle of the assembled matrix \(G\) and exact rational
shift \(\sigma=0.10135\), recompute the residual against \(CC^*\)
in row blocks. Outward intervals enclose subtraction, including
the shift on the diagonal. The matrix multiplication roundoff
is bounded by \(\gamma_{2n+4}\|C\|_F^2+2^{-900}\). Thus the exact
comparison sector has a lower bound of
\(\sigma-E_{\rm coeff}-E_{\rm asm}-E_{\rm fac}\), where \(E_{\rm fac}\)
is the resulting residual bound. The argument uses only the
computed factor and its residual for the positive form \(CC^*\).

The full bounded replay gives \(E_{\rm asm}<0.001610\) and
\(E_{\rm fac}<8.24\times10^{-8}\). With the coefficient bound above,
this certifies the symmetric comparison block above 0.09. To
transfer it to the original profile on the same subspace, use
\(\epsilon,\epsilon_D<0.00035\) from the inversion check. The original
ideal-metric Rayleigh quotient is at least
\((0.09-0.00035)/(1+0.00035)>0.089\). The certificate covers this
one sector. The [full fixed-mass certificate](#full-fixed-mass-bound-for-asc_20)
combines it with the other sectors.

The bounded replay took about 9.5 minutes with peak RSS below
7.5 GiB. It used eight OpenBLAS threads for SciPy and two MKL
threads for NumPy. The full-size SciPy factorization with two
OpenBLAS threads also crashed on an identity matrix on this host.

- [Folded odd-sector verification with `--verify`](../tools/audit_scrda_odd_sector_matrix.py)

## Mass constraints and the rank correction in the trivial even sector

Each pair of FCC character signs and either inversion parity can use
the same two-parity Fourier folding. If the inversion sign is \(p\),
the second octant representative is the reversal of the first with
factor \(p\chi(0,26,26)\). All sectors other than the trivial even
sector automatically have zero species masses and zero rank-field
pairings. The WB1 transform retains its zero mode. Only the weighted
tail kernel has its zero mode set to zero.

In the trivial even sector, use the full 20,292 orbit coordinates
to certify a bound on their 20,290-dimensional fixed-mass subspace.
Let \(r=\sqrt{\bar\rho}\) on the orbit representatives. With
the scaling of the lift by \(1/\sqrt 8\), the species mass variations
are proportional to \(\sqrt 8\sum_{j\in i}r_j z_j\).
Let \(M\) have the two columns \(r_j\mathbf 1_{j\in i}/s_i\),
where \(s_i\) are positive stored normalizers. Keep the fixed-mass
quadratic form on these coordinates and extend it by \(4MM^*\).
The extension agrees with the fixed-mass form on \(M^*z=0\).

Use the values of the two symmetrized rank fields on those same
representatives. Multiplying them by \(r\) and dividing each by a
positive stored normalizer gives two columns \(Y\). If \(S_r\)
is the diagonal of the two rank-field normalizers, their small
matrix is \(8h S_r\bigl(\begin{smallmatrix}a&b\\b&0\end{smallmatrix}\bigr)S_r\).
The factor eight accounts for the orbit multiplicity in the two
pairings. The four columns \(T=(Y,M)\) then give a single correction
\(TCT^*\), with the rank matrix and \(4I\) on the diagonal of \(C\).

Interval tail convolutions and the same density-root enclosure give
Frobenius bounds on \(T\), its stored candidate \(\widetilde T\),
and their difference. The archive intervals give corresponding
coefficient bounds on \(C\). The operator replacement error is bounded
by \(\|T\|^2 e_C+(\|T\|+\|\widetilde T\|)e_T\|\widetilde C\|\).
For each basis column, evaluate the stored correction by two
dot products of length four. Hence the assembly rounding bound uses
the additional magnitude \(\|\widetilde T\|_F^2\|\widetilde C\|_F\)
in its existing path sum.

At `asc_20`, the bound for replacing the combined rank and mass
terms is below 0.021574. The total coefficient replacement bound
for the extension is 0.028220, and its assembly bound is 0.001616.
The shifted factorization at 0.125 has a verified residual below
\(8.03\times10^{-8}\). This gives the trivial even fixed-mass block
a lower bound of 0.09. The directly computed \((+,-)\) even block
also has lower bound 0.09, using shift 0.10135 and a factor residual
below \(8.24\times10^{-8}\).

## Axis-swap transfer between FCC characters

Swapping \(x\) and \(y\) preserves the positive support of `asc_20`
and commutes with center inversion. For the generators \(g_1=(26,26,0)\)
and \(g_2=(26,0,26)\) it sends \(g_1\) to itself and \(g_2\) to
\(g_1+g_2\). The two signs \((a,b)\) therefore become \((a,ab)\),
so the two characters with \(a=-1\) are exchanged at fixed inversion
parity. Swapping the axis indices also exchanges the two corresponding
components of each FMT vector. The stored weight and tail symbols
satisfy these covariance equalities exactly, including the real
projection of the end planes.

Let \(U\) be the induced permutation of the orbit coordinates. For
the exact-arithmetic binary64 candidate, the relevant coefficient
changes are the density root and the local FMT matrices. Permute the
two local representative arrays in their spatial and vector-channel
indices. The \(x,y\) swap preserves each class of octants, so these
two arrays still represent all grid points. Bound their largest
pointwise Frobenius discrepancy by \(e_L\), and the largest density
root discrepancy by \(e_d\). The operator discrepancy between the
two exact comparison sectors is at most
\[
2 E_{\rm coeff}+d^2 w^2e_L+2d e_d(k+w^2l).
\]
The two coefficient replacement errors compare each exact block to
its candidate. This gives a lower bound on the partner sector after
subtracting the discrepancy from a verified sector bound. The
interval check at `asc_20` uses the same bound for both inversion
parities.

The discrepancy bound is below 0.01330. The directly assembled
\((-,+)\) even block satisfies the 0.09 bound with factor residual
below \(8.24\times10^{-8}\). The exchange gives its \((-,-)\) even
partner a bound of 0.075. All four comparison blocks with even
inversion now have lower bound 0.075. In the original ideal metric
this gives a lower bound of \((0.075-0.00035)/(1+0.00035)>0.074\)
on the entire even fixed-mass subspace.

## Full fixed-mass bound for asc_20

Six directly assembled matrices and two axis-swap transfers cover
all eight comparison sectors. The factor residuals in the direct
checks are below \(8.24\times10^{-8}\). The verifier uses `--verify`
with the indicated FCC character and inversion parity in `--sector`.

| FCC character | Even lower bound | Odd lower bound |
| --- | ---: | ---: |
| \((+,+)\) | 0.09 | 0.09 |
| \((+,-)\) | 0.09 | 0.09 |
| \((-,+)\) | 0.09 | 0.09 |
| \((-,-)\) | 0.075 | 0.075 |

Orthogonality of the eight comparison sectors gives the common
lower bound 0.075 on the entire fixed-mass space. The perturbation
and ideal-metric transfer give \(A\succ0.074I\) on the 162,334-dimensional
fixed-mass tangent of the original frozen profile, since
\((0.075-0.00035)/(1+0.00035)>0.074\).

The mass-trial certificate gives \(S_{\rm trial}\succ0.9I\) and
\(\|R\|_F^2<1.85\times10^{-8}\) on the same profile. Combining
these bounds with the exact Schur identity certifies
\[
S\succ\bigl(0.9-1.85\times10^{-8}/0.074\bigr)I\succ0.899I.
\]
These bounds refer to the frozen `asc_20` profile.

## Pointwise lower matrices for the higher-density profiles

For a local exact comparison matrix \(L(x)\), keep the stored
symmetric off-diagonal entries \(c_{ij}(x)\). Let \(e_{ij}(x)\)
bound \(|L_{ij}(x)-c_{ij}(x)|\) outwards and let \(l_i(x)\) be an
interval lower bound on \(L_{ii}(x)\). Choose the stored diagonal
\(c_{ii}(x)\) by rounding \(l_i(x)-\sum_{j\ne i}e_{ij}(x)\)
downwards. Then \(L(x)-c(x)\) is symmetric with nonnegative
diagonal and diagonal dominance. Its quadratic form is a sum of
nonnegative signed-square terms and a nonnegative diagonal form.
Thus \(W^*L W\succeq W^*c W\) with the exact weight operator \(W\).
The archive coefficient allowance now covers the remaining kernel,
weight, density-root and implicit-rank differences. It omits the
previous two-sided local matrix allowance.

For axis exchange, compare the two binary64 candidates interpreted
in exact arithmetic. A lower bound for the assembled candidate
transfers to its partner after deducting the axis exchange error.
Apply the one-sided coefficient allowance to the resulting lower
bound of each candidate. This uses the allowance once for each
certificate and requires only the lower comparison for the local
matrices.

## Full fixed-mass bound for asc_25

The six direct tests use shift 0.13 on the trivial even extension
and 0.09 on the other sectors. Their factor residuals are below
\(8.40\times10^{-8}\). The coefficient allowance is below 0.057428
on the extension and 0.020387 on the other sectors. The axis
exchange error between the two candidates is below \(3.40\times10^{-5}\).
The two transfers and six direct tests give a common comparison
floor of 0.05 across all eight sectors.

For the original frozen `asc_25` profile,
\((0.05-0.00035)/(1+0.00035)>0.049\) gives \(A\succ0.049I\)
on the 162,334-dimensional fixed-mass tangent. The joint mass
replay on the same trial directions gives \(S_{\rm trial}\succ0.9I\)
and \(\|R\|_F^2<1.40\times10^{-6}\). Hence the relaxed mass
curvature satisfies
\[
S\succ\bigl(0.9-1.40\times10^{-6}/0.049\bigr)I\succ0.899I.
\]

## Shifted kernels for basis columns

An orbit basis vector has one charge at the first octant
representative and one at its reflected representative in the
second octant. The other six values are their signed FCC translates.
For a convolution kernel \(K\), its signed sum over the four FCC
translations has symbol \(4\widehat K\) on the two character parity
classes and zero elsewhere. Precompute that sum with a unitary
\(52^3\) inverse transform of the selected symbols scaled by
\(4/\sqrt{52^3}\). Gathering its shifts at the two basis charges
gives both the FMT fields and the tail action on the representative
octants. The adjoint FMT action still uses the two smaller
\(26^3\) transforms.

For the `--shifted-columns` path, the rounded scale, both explicit
Fourier transforms, and the phases satisfy the stage bound
\(\eta'=2^{-39}\). At either species, dividing the symbol vector
norm by \(\sqrt{52^3}\) bounds it by the uniform modal matrix norm.
The factor four in the kernel and the addition of both shifts give
a path magnitude of at most \(1+8d^2(k+w^2l)+m_{\rm rank}\), where
\(m_{\rm rank}\) is the existing small-matrix contribution. Kernel
precomputation and the subsequent action take at most 32 stages
along each path. The same symmetric-copy bound therefore applies
with the new magnitude and \(\eta'\).

The full `asc_30` trivial even replay with `--shifted-columns` uses
a shift of 0.14. Its coefficient allowance is below 0.076602, its
assembly allowance is below 0.005315, and the factor residual is
below \(8.02\times10^{-8}\). These bounds certify a floor of 0.05
on the trivial even fixed-mass sector of the comparison operator.

## Full fixed-mass bounds for asc_30 and desc_50

For each frozen profile, six direct shifted-kernel checks cover the even
and odd inversion sectors of the three FCC characters \((+,+)\),
\((+,-)\), and \((-,+)\). The two axis-exchange transfers certify the
even and odd \((-,-)\) sectors. All eight comparison sectors share
the floor 0.05. The direct factor residuals are below \(10^{-7}\).

The inversion replay bounds both the perturbation and the ideal-metric
defect by 0.00035 at each of these profiles. The ideal-metric transfer
therefore gives \(A\succ0.049I\) on each original 162,334-dimensional
fixed-mass tangent, since \((0.05-0.00035)/(1+0.00035)>0.049\).
The common-trial replay gives \(S_{\rm trial}\succ0.9I\) at both profiles.
Its certified squared residual bounds are \(3.65\times10^{-7}\) at
`asc_30` and \(9.69\times10^{-5}\) at `desc_50`. Subtracting each
residual budget divided by 0.049 gives the relaxed mass bounds below.

| Frozen profile | Fixed-mass Hessian \(A\) | Relaxed mass curvature \(S\) |
| --- | ---: | ---: |
| `asc_20` | \(\succ0.074I\) | \(\succ0.899I\) |
| `asc_25` | \(\succ0.049I\) | \(\succ0.899I\) |
| `asc_30` | \(\succ0.049I\) | \(\succ0.899I\) |
| `desc_50` | \(\succ0.049I\) | \(\succ0.898I\) |

These are local second-order bounds at the four archived wall-on
profiles on the pinned grid, in the ideal-metric and mass normalizations
defined above.

To replay the direct checks, run
[`audit_scrda_odd_sector_matrix.py`](../tools/audit_scrda_odd_sector_matrix.py)
with `--point`, `--verify`, `--shifted-columns`, and `--sector` over the
six direct sectors at each profile. The `-+` checks also report the axis
transfer. Run [`certify_scrda_translation_sectors.py`](../tools/certify_scrda_translation_sectors.py)
with `--inversion --points asc_30,desc_50` and
[`certify_scrda_trial_residual.py`](../tools/certify_scrda_trial_residual.py)
with `--points asc_30,desc_50` for the remaining bounds.

## Cross response after shape relaxation

Let \(E=S_{\rm trial}-S=R^\mathsf T A^{-1}R\). For each profile,
the column residual bounds and \(A\succeq a_0I\) give
\(\operatorname{tr} E\le T/a_0\). Both diagonal entries of \(E\) are
nonnegative. Evaluating its form at \((1,1)\) and \((1,-1)\) gives
\(|E_{01}|\le\operatorname{tr}E/2\). In the joint replay the trial
block and \(T\) use the same two exactly mass-adjusted directions.
Use \([0,T/a_0]\) for each diagonal loss and
\([-T/(2a_0),T/(2a_0)]\) for the mixed-entry loss.

For either normalized stiffness \(M=\begin{pmatrix}a&b\\b&c\end{pmatrix}\),
the physical mixed response is
\(-\sqrt{N_0N_1}\,b/(ac-b^2)\). Both determinants and both mixed
stiffnesses are strictly positive at all four profiles. The
exact interval quotient therefore gives a negative mixed response
in both cases. The common mass factor cancels in the ratio of
magnitudes, which directly compares the two responses.

| Frozen profile | Fixed-shape cross response | Relaxed cross response | Ratio of magnitudes |
| --- | ---: | ---: | ---: |
| asc_20 | [−12.421, −12.418] | [−11.707, −11.704] | [0.9423, 0.9427] |
| asc_25 | [−18.563, −18.557] | [−19.089, −19.079] | [1.0278, 1.0287] |
| asc_30 | [−21.590, −21.582] | [−22.482, −22.475] | [1.0410, 1.0417] |
| desc_50 | [−36.439, −36.428] | [−38.279, −38.030] | [1.0436, 1.0508] |

Shape relaxation weakens the magnitude of the mixed response at
asc_20 and strengthens it at asc_25, asc_30, and desc_50.

The comparison concerns the inverse Hessian at the archived frozen
profiles with the original wall. At a regular stationary state of
this model this inverse gives the infinitesimal species-mass
response to the reduced chemical potentials.

- [Joint interval replay](../tools/certify_scrda_trial_residual.py)
- [Lean inequalities for the mixed entry](../research_notes/scrda-bracket-selection/frozen_curvature_transfer.lean)

## Positive full Hessian with reduced wall amplitude

Scale the wall by \(1/4\) at asc_30 and \(5/16\) at desc_50 while
retaining the archived densities. The group-average wall lower bound
scales by the same nonnegative factor. The WB1, tail, ideal-metric,
and implicit-rank comparisons are independent of that factor. Thus the
two transfers to the original ideal metric use the same perturbation
budgets as at full amplitude.

At each profile, six directly verified folded matrices and the
two axis-exchange transfers give a comparison floor of 0.005
on all eight sectors. The direct factor residuals are below \(10^{-7}\).
On the original 162,334-dimensional
fixed-mass tangent this yields \(A\succ0.0046I\), since
\((0.005-0.00035)/(1+0.00035)>0.0046\).
The exact mass-trial replays at the same amplitudes give
\(S_{\rm trial}\succ0.9I\). The squared residual bound in the table
is rounded outwards. Subtracting that bound divided by 0.0046
gives the listed floor for the Schur complement \(S\).

| Frozen profile | Wall amplitude | Residual square upper bound | Fixed-mass \(A\) | Relaxed mass \(S\) |
| --- | ---: | ---: | ---: | ---: |
| asc_30 | 1/4 | \(1.381\times10^{-6}\) | \(\succ0.0046I\) | \(\succ0.899I\) |
| desc_50 | 5/16 | \(1.60350\times10^{-4}\) | \(\succ0.0046I\) | \(\succ0.865I\) |

The two positive blocks give positive definiteness of the full
frozen Hessian on positive density support. Increasing the wall
amplitude adds a positive semidefinite form. The resulting brackets
for both the fixed-mass and full-space nonnegativity thresholds are
\((0.10288,0.25]\) at asc_30 and \((0.15658,0.3125]\) at desc_50.
At stiffness 80 the same sufficient bounds cover packing thresholds
0.7173 at asc_30 and 0.7145 at desc_50. Their exponential wall factors
exceed the corresponding certified amplitudes by the exact Taylor
bounds.

Use `--wall-scale 1/4` or `--wall-scale 5/16` in both replays at
the respective point. For the folded matrices use `--verify` and
`--shifted-columns` with both parities of FCC characters `++`, `+-`,
and `-+` in `--sector`. These are quadratic forms at the two
archived frozen profiles on the pinned grid.

- [Folded sector replay](../tools/audit_scrda_odd_sector_matrix.py)
- [Joint mass-trial replay](../tools/certify_scrda_trial_residual.py)
- [Lean inequalities for transfer and relaxation](../research_notes/scrda-bracket-selection/frozen_curvature_transfer.lean)
