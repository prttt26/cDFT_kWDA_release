# Staggered-plane correction for the CH₄/CO₂ two-Yukawa tail

For the equimolar reduced CH₄/CO₂ pair model, numerical integration
gives \(\Gamma_3/(-A)\simeq0.74982815\) for the tail part of the direct
cubic adsorption at the two physical exclusion planes. The tail part
uses the full Mayer triangle minus the hard-sphere triangle. The
numerical shift is downward from \(3/4\). The corresponding
[pure hard-sphere reference](wall-third-virial-hs.md) has an upward
shift. The finite-offset error of the linear tail correction is
rigorously bounded by \(6.56\times10^{-7}\pi^2\) per cubed total
reservoir density. The direct side-length quadratures below give
numerical estimates. [Separate directed sign certificate](wall-third-virial-sign.md)

The calculation uses the captured binary pair parameters in
`research_notes/fewda-kappa-shape/certify_fewda_two_pocket.py`,
from the reduced `bn_mix.py` model at \(T^*=2.11587838\) and
cutoff 5. The pair contacts and two exponential amplitudes and rates
are taken as their exact archived binary64 values.
[Input provenance](fewda-two-pocket.md)

## Signed median mass

Anchor the unique vertex of a mixed triangle at the origin. Let
\(f_c(r)\) be the cross Mayer function, \(f_a(r)\) the Mayer function
for the repeated species and \(h_c,h_a\) their hard-core parts.
The triangle used here is
\[
 T_t(\mathbf u,\mathbf v)=
 f_c(|\mathbf u|)f_c(|\mathbf v|)f_a(|\mathbf u-\mathbf v|)
 -h_c(|\mathbf u|)h_c(|\mathbf v|)h_a(|\mathbf u-\mathbf v|).
\]
For each pair, \(h=-1\) below contact and zero above it,
and \(g=f-h\). The Mayer function outside the core is
\(\exp[-\beta u]-1\) up to the cutoff and zero beyond it.
Write \(P(s)\) for the integral of \(T_t\) over configurations
having \(s\) between \(u_z\) and \(v_z\), and \(V=\int T_t\).
These are signed masses. Reflection makes \(P\) even. Let
\(\delta\) be the signed offset of the unique species plane
relative to the repeated species. The
[median formula](wall-third-virial-offset.md) gives
\[
 D(\delta)=\frac14\int_0^\delta[P(s)-V/3]\,ds,\qquad
 D_{\mathrm{lin}}=\frac{\delta J}{4},\qquad J=P(0)-V/3.
\]
Here \(\delta>0\) for CH₄, CH₄, CO₂ and \(\delta<0\) for CH₄,
CO₂, CO₂. Its magnitude is about \(0.00875773\).

## A cubic remainder bound

Define \(M(f)=\int_0^\infty r|f(r)|\,dr\) and
\(Q(f)=\int_0^\infty R^2\,|df|(R)\). The latter includes
the jumps at contact and cutoff. The boundary derivative
of \(P\) puts \(u_z=s\). Reflecting the second vertex across
that plane preserves \(|\mathbf u-\mathbf v|\) and changes
only the reflected cross Mayer factor. The boundary derivative
exists by continuity of the slice integrals for these
piecewise smooth radial functions.

A compact radial Mayer function of bounded variation is
a signed integral of ball indicators, with measure \(-df\).
For a ball layer of radius \(R\), the reflected mass imbalance
on the lower side is at most \(2\pi R^2 s\) for \(s\ge0\).
This follows from the spherical slice between
\(-\min(R,s)\) and \(\min(R,s)\). The other cross factor on
the plane has absolute integral at most \(2\pi M(f_c)\).
The two straddling orders and the sup norm of the
remaining edge yield the coefficient \(8\pi^2\) in the bound
for \(|P'(s)|/s\).

One can combine full and core bounds, or use the three terms
obtained by telescoping \(T_t\) and differentiating through
reflection. Their common bound is
\[
 \begin{aligned}
 |P'(s)|&\le 8\pi^2 C\,s,\\
 C&=\min\big\{
 M(f_c)Q(f_c)\|f_a\|_\infty+M(h_c)Q(h_c),\\[-1mm]
 &\hspace{19mm}
 [M(g_c)Q(f_c)+M(h_c)Q(g_c)]\|f_a\|_\infty
    +M(h_c)Q(h_c)\|g_a\|_\infty\big\}.
 \end{aligned}
\]
In the three terms the reflected edge is respectively full,
tail and core. Integrating this inequality twice gives
\[
 |D(\delta)-D_{\mathrm{lin}}|
 \le \frac{\pi^2}{3}C|\delta|^3 .
\]

The bounds use exact moments on 2048 radial panels outside each
core. The archived dyadic interval implementation bounds the
Boltzmann factor and its derivative on the entire panel. The
contact and cutoff variations use one-sided values. The core
moments are exact. The resulting inequalities apply to the
two mixed contributions before density weights.

| Mixed type | Upper bound on \(\lvert D-D_{\mathrm{lin}}\rvert/\pi^2\) |
| --- | ---: |
| CH₄, CH₄, CO₂ | \(8.070\times10^{-7}\) |
| CH₄, CO₂, CO₂ | \(9.404\times10^{-7}\) |

For equimolar density each mixed type contributes with weight
\(3/8\) per cubed total density. Pure triangles have zero offset
correction. Therefore the total normalized error is less
than \(6.56\times10^{-7}\).

## Direct finite-offset quadrature

The relative-coordinate measure after orientation averaging
is \(8\pi^2rst\,dr\,ds\,dt\), where \(r,s\) are the cross
edges, \(t\) the repeated edge and \(|r-s|\le t\le r+s\).
At zero height the orientation factor for \(P(0)\) is
\(\theta_t/\pi\), with \(\theta_t\) opposite \(t\).
One integration uses this expression. A second uses the
opposite-edge angles in the combination
\(\tfrac23(\theta_t-\theta_r)/\pi\) for \(J\), which has the
same integral by \(r,s\) symmetry and the angle sum.

At a positive height \(z\), a wall normal on the unit sphere
places the projection of a cross edge above \(z\) on a
spherical cap. Its cosine radius is \(\min(1,z/r)\) or
\(\min(1,z/s)\). The median event is membership in exactly
one of the caps. Disjoint caps and containment use their
ordinary areas. In partial overlap, put \(\alpha,\beta\) for
the cap radii, and \(U,V,W\) for the angles in the spherical
triangle formed by the two axes and one circle intersection,
with \(W\) at the intersection. The overlap area is
\[
 2(\pi-W-U\cos\alpha-V\cos\beta).
\]
It follows by subtracting the two spherical triangles from
the two cap sectors. At \(z=0\) the formula recovers
\(\theta_t/\pi\) for the median probability.

The side integrator enumerates the triangle clipping pieces
and splits at contact, cutoff and the pair-plane gap. The
innermost coordinate uses \(x^2(3-2x)\) to soften the endpoint
square roots. A separate one-dimensional Gauss rule integrates
the cap probability from zero to the actual offset. Rotating
the order of side integration changes which side is innermost.
The denominator \(A\) uses the exact pair projection formula
from the [general result](wall-third-virial-offset.md).

For unit total reservoir density the two 48-node side
calculations give these rounded equimolar numerical estimates.

| Quantity | Estimate |
| --- | ---: |
| \(A/\pi^2\) | \(-0.02578078566\) |
| \(D_{\mathrm{lin}}/\pi^2\) | \(-4.432881\times10^{-6}\) |
| \(D(\delta)/\pi^2\) | \(-4.430470\times10^{-6}\) |
| \(3/4 + D(\delta)/(-A)\) | \(0.7498281484\) |

The difference between the two offset estimates is well inside
the analytic finite-offset remainder. The agreement of the
two side orderings and refinements checks numerical stability.
An integration-by-parts enclosure now certifies the sign and
brackets the ratio. [Directed enclosure](wall-third-virial-sign.md)

## Composition dependence for fixed pair potentials

Hold the captured pair parameters fixed while varying the
reservoir CO₂ fraction \(x\). Let \(m_i=-A_i/\pi^2\) for the
four triplet types ordered by the number \(i\) of CO₂ vertices.
Let \(w_i=-D_i/\pi^2\) for the two mixed types \(i=1,2\).
If the four booking coefficients and both mixed downward
corrections are positive, the magnitude of the downward shift
away from \(3/4\), in composition odds \(t=x/(1-x)\), is
\[
 R(t)=\frac{3(w_1t+w_2t^2)}
 {m_0+3m_1t+3m_2t^2+m_3t^3}.
\]
The sign of its derivative is the sign of
\[
 \frac{w_1m_0}{t^2}+\frac{2w_2m_0}{t}
 +3(w_2m_1-w_1m_2)-2w_1m_3t-w_2m_3t^2.
\]
This function strictly decreases from positive to negative,
giving one maximum for the magnitude of the correction.
The numerical coefficients of the frozen model satisfy the
positivity conditions and give the minimum estimated ratio
\(0.74982224\) at \(x\simeq0.3848\).

[Lean](../cDFT_Lean/CDFT/WdaWallThirdVirialTail.lean) proves the
layer cap bound, the triplet difference, integration of the
cubic error and monotonicity of the composition sign function.
[SymPy](../sympy/wall_third_virial_tail.py) checks
the identities and the outward radial remainder.

~~~sh
OPENBLAS_NUM_THREADS=1 python3 tools/wall_third_virial_tail.py --order 16 32 48
python3 sympy/wall_third_virial_tail.py
~~~
