# Smooth cubic kernels invisible to every planar profile

For any prescribed cutoff \(R\) and triangle clearance
\(0<\gamma<R\), there are distinct smooth nonnegative, rotation- and
permutation-invariant one-component cubic kernels supported strictly
inside those bounds. The kernels have the same three bulk pair
contractions and agree on every density profile depending on a
single normal coordinate. In particular, changing the width or
exclusion offsets of parallel hard walls cannot detect this pair.
A noncollinear Fourier triad detects the difference with an
explicit sign and magnitude bound. Complete two-dimensional
profile data suffice for isotropic cubic kernels.

## A compactly supported perturbation with zero axial projection

Anchor vertex 1 at zero, and let \(u,v\in\mathbb R^3\) point to
vertices 2 and 3. Write
\[
  r=|u|,\qquad q=|v|,\qquad s=|u-v|,qquad
  G(u,v)=|u|^2|v|^2-(u\cdot v)^2.
\]
For a smooth seed \(F(u,v)\), use the fourth-order operator
\[
 \mathcal L F =
   \Delta_u\Delta_v F-
       \left(\sum_i\partial_{u_i}\partial_{v_i}\right)^2 F
   =\sum_{i<j}\bigl(\partial_{u_i}\partial_{v_j}
                     -\partial_{u_j}\partial_{v_i}\bigr)^2F.
\]
The second identity follows by expanding the squares and
commuting mixed derivatives. If \(F\) has compact support, put
\(W=\mathcal L F\). For the normal \(e_z\), every expanded term of
every squared minor has a derivative in at least one of
\(u_x,u_y,v_x,v_y\). Integrating that line first annihilates the
term by compact support, with the remaining variables fixed.
Hence the joint axial kernel vanishes pointwise:
\[
 \int_{\mathbb R^2}\!du_\perp\int_{\mathbb R^2}\!dv_\perp\,
  W(u_ze_z+u_\perp,v_ze_z+v_\perp)=0 .
\]
There are no boundary terms. All slices and derivatives are
integrable because the seed is smooth with compact support.
For a jointly rotation-invariant seed, the Laplacian and scalar
mixed derivative form makes \(W\) jointly rotation invariant,
so the same result holds for every normal.

The construction also preserves vertex permutations. Each
reanchoring of a three-vertex configuration, including a switch
of the two outgoing vectors, acts on the two columns \((u,v)\)
by a two-by-two matrix \(B\) of determinant \(\pm1\).
By the chain rule each differential minor is multiplied by
\(\det B\), after composing its result with the same column
transform. Its square therefore preserves the corresponding
symmetry of \(F\). The same covariance also follows from the
Gram symbol below.

The pair contractions agree for a direct reason. Integrating
\(W\) over all \(v\) at fixed \(u\) kills every term, because
every expanded term has a \(v\)-derivative. Likewise the
\(u\)-integral vanishes at fixed \(v\). Reanchoring gives
the same result for edge \(u-v\). Thus all three pointwise
bulk pair contractions vanish for the perturbation.

## Smooth nonnegative kernels with a prescribed support margin

Choose an equilateral length \(a\in(\gamma,R)\) and a band
\([l,h]\subset(0,R)\) around it such that \(2l-h>\gamma\). A smooth
nonnegative bump \(\chi\) supported in \([l^2,h^2]\) and identically
one near \(a^2\) gives the seed
\[
 F(u,v)=G(u,v)\chi(r^2)\chi(q^2)\chi(s^2) .
\]
It is rotation and permutation invariant. In the core of the
band, \(F=G\), and direct differentiation gives
\(\mathcal L G=36\) in three spatial dimensions.
Thus \(W\ne0\), while its support remains in the original
strict cutoff band. A slightly larger strict band gives a smooth
invariant plateau \(B\), constant on the closed support of \(W\).
Take it large enough there that \(B\ge |W|/2\).
The distinct kernels
\[
 T_+=B+W/2,\qquad T_-=B-W/2
\]
are smooth and nonnegative with the same support bounds. The
difference may be made arbitrarily small by scaling \(W\).
Disjoint equilateral bands give arbitrarily many independent
perturbations under the same prescribed cutoff and clearance.

Let the density of each species depend only on the common normal
coordinate, with any bounded one-dimensional profile. At any
anchor coordinate \(z\), the cubic pairing with \(W\) uses only
the two axial offsets and therefore vanishes. This covers
one-sided walls, finite slits with arbitrary species exclusion
offsets, and layered soft profiles at cubic order. For the
symmetric one-component kernel the cubic first variation also
agrees on planar profiles: its expression at the anchor uses two
planar densities and the same projected kernel. Thus varying
offsets can distinguish the [particular exchange
example](wda-slit-multiwidth.md) while leaving the kernels here
indistinguishable for all planar profiles.

## Detection by three Fourier modes

Use the transform with phase \(e^{-i(\xi\cdot u+\eta\cdot v)}\).
Integration by parts on the compact support gives
\[
 \widehat W(\xi,\eta)=
   \bigl(|\xi|^2|\eta|^2-(\xi\cdot\eta)^2\bigr)\widehat F(\xi,\eta)
   =|\xi\times\eta|^2\widehat F(\xi,\eta).
\]
This exact factor applies at all wave numbers for the constructed
kernels. The [matched feWDA third-vertex calculation](fewda-kappa-third-vertex.md)
has the same geometric factor in a low-wave-number coefficient;
that model comparison also has higher-order collinear terms.

A single nonnegative periodic density already detects the
constructed difference. In a cubic cell of side \(L\ge12R\)
take \(k=(2\pi/L)e_x\), \(l=(2\pi/L)e_y\) and
\[
 \rho(x)=1+\varepsilon\bigl[\cos(k\cdot x)+\cos(l\cdot x)+
                         \cos((k+l)\cdot x)\bigr],
 \quad 0<\varepsilon<1/3 .
\]
This profile is strictly positive and depends on two coordinates.
The Fourier weight of each of the six nonzero modes is
\(\varepsilon/2\). The closing triads without a zero mode are
the permutations of \((k,l,-k-l)\) and its negative, giving
twelve ordered terms, all noncollinear. Terms with a zero mode
have a collinear pair and vanish for \(W\). Permutation symmetry
and simultaneous inversion make the twelve factors equal to
\(\widehat W(k,l)\). Thus for the convention
\(-1/6\int T\rho\rho\rho\), the energy difference
\(T_+-T_-\) per cell volume is
\[
 -\tfrac14\varepsilon^3\widehat W(k,l).
\]
On the support of \(F\), the Fourier phase has absolute value
at most \(R(|k|+|l|)\le\pi/3\). The seed is even under simultaneous
inversion and nonnegative, so
\(\widehat F(k,l)\ge\frac12\int F>0\).
With \(\kappa=2\pi/L\), the magnitude of the energy difference
is at least \(\varepsilon^3\kappa^4\int F/8\).
This calculation changes the cubic term; the pair contractions
stay equal.

The same triad compares Hessians at a common planar profile.
Take \(\rho_0=1+\delta\cos(l\cdot x)\) and vary by
\(t[\cos(k\cdot x)+\cos((k+l)\cdot x)]\), with
\(|\delta|+2|t|<1\). The cubic energy difference along this line
is \(-\delta t^2\widehat W(k,l)/4\). Thus the value and first
variation agree at the planar base, while the second derivative
in this two-mode transverse direction differs by
\(-\delta\widehat W(k,l)/2\).

## Complete two-dimensional profile data

Let \(E\) be a fixed two-dimensional subspace and project both
relative displacement vectors onto it. Denote the joint projection
kernel by \(K_E\), obtained by integration over the two perpendicular
coordinates. If two symmetric one-component cubic kernels give the
same cubic functional on all nonnegative smooth profiles on \(E\),
then their \(K_E\) agree. In fact, evaluate the functional on positive
linear combinations of three nonnegative test profiles and compare
the coefficient of the product of the three parameters.
Symmetry gives equality of the mixed trilinear form.
After the change from anchor-relative coordinates to the
three vertex coordinates on \(E\), products of three independent
test functions determine the translation-invariant projected
kernel (for smooth kernels, localized approximate identities
also show this pointwise).

Fourier transformation of that joint projection gives
\(\widehat T(\xi,\eta)\) for both wave vectors in \(E\). Every pair
of three-dimensional vectors lies in a common plane and can
be simultaneously rotated into \(E\). Joint isotropy therefore
gives the full transform and determines the kernel. The planar
construction shows that one-coordinate profile data alone
have a nontrivial nullspace even in the smooth nonnegative class.
Two-coordinate profile data remove that ambiguity when the full
profile functional on the subspace is available.

The [projection-dimension result](wda-projection-rank.md) extends this
criterion to order \(n\) and gives a quartic example with identical
two-coordinate profile data and lower-order contractions.

Lean checks the Gram factor, determinant covariance of each minor,
compact line and weighted projection cancellation, the phase bound,
and the closing triads. The smooth kernel construction and the
Fourier and polarization deductions are proved in the text.
SymPy verifies the differential identity and the nonzero polynomial
core, as well as the symbol and triad constants.

- [Lean proof components](../cDFT_Lean/CDFT/WdaPlanarNull.lean)
- [SymPy checks](../sympy/wda_planar_null.py)
