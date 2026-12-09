# Third-virial wall adsorption with separated species exclusion planes

Different species can have different center-exclusion planes at
the same planar hard wall. The correction to the common-plane
three-quarter rule is an integral of the **median minus the mean**
of the three wall-crossing heights of each labelled triangle.
It can have either sign. Its magnitude is bounded by one sixth
of the spread of the species planes times the absolute integral
of the density-weighted triangle kernel. For isotropic kernels,
the first-order correction is weighted by the triangle angles.
[Common-plane result](wall-third-virial-shape.md)

## Exact correction

Use the cubic direct contribution at fixed reservoir densities
\(n_i\), with the ideal reference step for each species at its own
plane \(a_i\). With coordinates \(z_\ell\) along the wall normal,
particle \(\ell\) of species \(i_\ell\) is accessible when
\(z_\ell>a_{i_\ell}\). Let \(T_{i_1i_2i_3}\) be a translation-invariant,
particle-permutation-symmetric signed kernel. It may be the full
cubic Mayer triangle or its tail part after subtracting the pure
hard-sphere triangle. Write
\[
 \int W F =
 \sum_{i_1,i_2,i_3} n_{i_1}n_{i_2}n_{i_3}
 \int_{\mathbb R^3\times\mathbb R^3}
 T_{i_1i_2i_3}(0,\mathbf u,\mathbf v)\,
 F(i_1,i_2,i_3,\mathbf u,\mathbf v)\,d\mathbf u\,d\mathbf v .
\]
Assume the corresponding absolute integral with
\(1+|u_z|+|v_z|\) is finite.

For a given triangle hold its shape fixed and translate it by
\(Z\) along the normal. Set
\[
 c=(a_{i_1},\,a_{i_2}-u_z,\,a_{i_3}-v_z).
\]
Particle \(\ell\) is in the wall when \(Z<c_\ell\). The lengths
with particle 1 accessible and particle 2 in the wall, with or
without particle 3 also in the wall, are
\[
 L_A=(c_2-c_1)_+,\qquad L_B=(\min(c_2,c_3)-c_1)_+.
\]
Here \(A=\int W L_A\), \(B=\int W L_B\) and the total direct cubic
adsorption is \(\Gamma_3=-A+B/2\). To see the coefficients, write
\(\chi_2,\chi_3\) for the two partner wall indicators. On the
accessible side for particle 1 the cubic Euler contribution
relative to the bulk has multiplier
\(\big[(1-\chi_2)(1-\chi_3)-1\big]/2\). The two single-partner
terms agree after exchanging particles 2 and 3. The joint
term has coefficient \(1/2\). When the bulk RDA uses the same
contraction, its direct cubic term is \(-A\).

Permuting the three labelled vertices leaves the density product,
kernel and relative-coordinate measure invariant. For example,
swapping vertices 1 and 2 sends \((\mathbf u,\mathbf v)\) to
\((-\mathbf u,\mathbf v-\mathbf u)\), with unit absolute Jacobian.
It also changes the origin of \(Z\) by a common shift, preserving
all lengths. The six-permutation averages are
\[
 \overline L_A=\frac{c_{\max}-c_{\min}}3
  =\frac{|c_1-c_2|+|c_2-c_3|+|c_3-c_1|}{6},\qquad
 \overline L_B=\frac{c_{\mathrm{med}}-c_{\min}}3.
\]
If \(c_{\min}\le c_{\mathrm{med}}\le c_{\max}\), the first
length counts both intervals between adjacent heights. The
second counts only the lower interval, where two vertices are
inside the wall. It follows that
\[
 \boxed{\displaystyle
 D(a)=\Gamma_3+\frac34 A
 =\frac14\int W\left(c_{\mathrm{med}}-\frac{c_1+c_2+c_3}{3}\right).}
\]

If \(W\) is invariant under reflection of the wall normal, the
aligned heights change sign under that reflection, after the
common plane is subtracted. Thus \(D(0)=0\), and reflection also
gives \(D(-a)=-D(a)\). Moving every species plane by the same
constant has no effect. Adding offsets moves the median by a
value between the smallest and largest of the three offsets.
The mean of three offsets is within two thirds of their spread
of either extreme. Therefore
\[
 |D(a)|\le \frac{\Delta a}{6}\int |W|,
 \qquad \Delta a=\max_i a_i-\min_i a_i .
\]
The coefficient \(1/6\) is attained for a reflection-paired
triangle with equally spaced axial heights, shifting only its
middle vertex by less than the spacing. Shifting an endpoint in
that example gives the opposite sign and half the magnitude.
If \(-A\ne0\), the corresponding ratio error is bounded by
\(\Delta a\int|W|/(6|A|)\).

## Isotropic kernels and small plane offsets

For a fixed nondegenerate triangle let \(r_{\ell m}\) be its
pair distances and \(\theta_\ell\) its internal angles. With
an isotropic relative-coordinate distribution, the wall normal
is uniformly oriented relative to the triangle. A vertex is
the middle one in the axial ordering exactly when its two
outgoing edges have opposite axial signs. Their hemispheres
form two opposite wedges. The fraction of normals is
\(\theta_\ell/\pi\).

Apply offsets \(\lambda a_i\) to initially coincident planes.
Away from axial ties the median moves at the rate of the
middle vertex. The uniform offset bound permits differentiation
under the integral, giving
\[
 D'(0)=\frac14\int W\sum_{\ell=1}^3
 a_{i_\ell}\left(\frac{\theta_\ell}{\pi}-\frac13\right).
\]
This angular integral reduces to three side lengths
\(r=r_{12},s=r_{13},t=r_{23}\). The measure for rotationally
invariant quantities is \(8\pi^2 r s t\,dr\,ds\,dt\) on
\(|r-s|<t<r+s\). The factor comes from the \(4\pi\) orientation of
the first edge, the \(2\pi\) azimuth of the second, and
\(d\cos\theta_1=-t\,dt/(rs)\).

A finite error bound follows from the same argument. An order
change requires a pair's unshifted axial separation to have
magnitude at most \(|a_{i_\ell}-a_{i_m}|\). A vector of length
\(r_{\ell m}\) has a uniform axial projection on
\([-r_{\ell m},r_{\ell m}]\), so the probability of such a change
is at most the sum of the three pair probabilities. The median
displacement differs from the original middle vertex's offset
by at most \(\Delta a\). For the actual offsets \(a_i\) this gives
\[
 \left|D(a)-D'(0)\right|\le
 \frac{\Delta a}{4}\int |W|
 \sum_{\ell<m}
 \min\left(1,\frac{|a_{i_\ell}-a_{i_m}|}{r_{\ell m}}\right).
\]
Here \(D'(0)\) denotes the derivative along \(\lambda a\).
The error is quadratic for small common scale \(\lambda\) if
\(\int |W|\sum_{\ell<m}1/r_{\ell m}\) is finite.

The bulk RDA term \(A\) has no first-order change under reflection.
For isotropic kernels its finite change follows from the same
pair projections. The mean of \(|d-u_z|\) for a vector of
length \(r\) is \(r/2+d^2/(2r)\) when \(|d|\le r\) and
\(|d|\) when \(|d|\ge r\). Use \(d=a_i-a_j\) on each pair in
\(\overline L_A\).

## Pair contractions leave the correction undetermined

Even knowing all pair contractions of a symmetric cubic kernel
does not specify the first-order offset correction. It suffices
to construct a perturbation with zero contractions. Use only
AAB triangles and anchor B at the origin. Then \(r,s\) are the
BA lengths and \(t\) is the AA length. Take \(r,s\) in
\([0.99,1.01]\) and \(t\) in \([1.41,1.42]\), a box inside the
open triangle domain. Take smooth nonnegative bumps \(F,G\)
supported in the two intervals and set
\[
  Q(r,s,t)=\frac{F'(r)F'(s)G'(t)}{rst}.
\]
For a fixed side \(r\), contraction over the third vertex
uses the measure \(2\pi st\,ds\,dt/r\). The box is entirely
inside its angular integration domain, so both bump derivative
integrals vanish. The other two contractions vanish by the same
argument. The perturbation is symmetric under exchanging the
two A particles, and is assigned to all permutations of AAB.
It leaves (A) fixed for every set of exclusion planes, since
(L_A) depends on just the first two particles.

For the B offset, the angular integral includes
\(\theta_{\mathrm B}=\arccos[(r^2+s^2-t^2)/(2rs)]\).
After multiplying by the side-length measure, three integrations
by parts replace \(F'(r)F'(s)G'(t)\theta_{\mathrm B}\) by
\(-F(r)F(s)G(t)\partial_r\partial_s\partial_t\theta_{\mathrm B}\).
For \(L=4r^2s^2-(r^2+s^2-t^2)^2>0\) the mixed derivative is
\[
 \frac{8rst}{L^{5/2}}
 \bigl[3(s^2+t^2-r^2)(r^2+t^2-s^2)-L\bigr].
\]
It equals \(2\sqrt2\) at \((1,1,\sqrt2)\). On the stated box
the bracket exceeds \(7\) by rational bounds, so the first-order
coefficient changes. One can add a small multiple of \(Q\) to a
smooth kernel positive on that compact support and preserve
nonnegativity as well as every pair contraction.

## A smooth binary example

For an AAB triangle with \(a_{\mathrm A}=0\) and
\(a_{\mathrm B}=\delta\), put B at the origin and write
\(\mathbf u,\mathbf v\) for the two BA edges. As an analytic
test with only AAB triangles, use
\[
 T=\exp[-p(|\mathbf u|^2+|\mathbf v|^2)-q|\mathbf u-\mathbf v|^2],
 \qquad p>0,\quad q\ge0 .
\]
After normalization the two axial projections are centered
Gaussians of equal variance and correlation \(q/(p+q)\).
Writing them as linear forms in two independent standard
Gaussians gives a pair of vectors with that same cosine.
The angle between them divided by \(\pi\) is the probability
that B is the middle vertex. The predicted coefficient is
\[
 \frac{D'(0)}{\delta\int W}
 =\frac14\left[\frac{\arccos(q/(p+q))}{\pi}-\frac13\right].
\]

| \(q/p\) | \(0\) | \(1\) | \(1+\sqrt2\) |
| --- | ---: | ---: | ---: |
| \(D'(0)/(\delta\int W)\) | \(1/24\) | \(0\) | \(-1/48\) |

Actual mixture coefficients use their own signed kernels and
composition.

For hard-sphere wall exclusion \(a_i=d_i/2\) relative to the
physical plane. When a mesh rounds two exclusions to the same
cell, the common-plane identity applies to that geometry. The
offset correction gives the continuum cubic term once the two
planes are resolved.
[Additive hard-sphere benchmark](wall-third-virial-hs.md)

[Lean](../cDFT_Lean/CDFT/WdaWallThirdVirialOffset.lean) proves the
permutation algebra, the uniform spread bound, the fixed-order
response and the measure-preserving integral comparisons.
[SymPy](../sympy/wall_third_virial_offset.py) checks exact
bookings, reflection-paired sharp and signed examples and the
angular and side-length algebra.
