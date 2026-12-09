# Sharp profile dimension for isotropic density kernels

For an isotropic, permutation-symmetric \(n\)-point kernel in
\(\mathbb R^d\), complete density-profile data on one fixed
\(p\)-dimensional subspace determine the kernel exactly when
\(p\ge\min(d,n-1)\). Below that threshold, distinct smooth
nonnegative kernels can share all such data and all proper
bulk contractions. In three dimensions this explains why the
[one-coordinate obstruction at cubic order](wda-planar-null.md)
disappears with complete two-coordinate data, while a quartic
kernel can still be invisible to all two-coordinate profiles.

## What complete profile data determine

Write \(m=n-1\) and anchor vertex zero at \(x\), with relative
displacements \(u_1,\ldots,u_m\). The kernel
\(T(u_1,\ldots,u_m)\) is jointly isotropic and invariant under
relabelling the vertices and reanchoring. We use integrable kernels;
the counterexamples will be smooth with compact support.
An order-\(n\) profile functional uses the product of the density
at the \(n\) vertices. A profile on a fixed subspace \(E\) of
dimension \(p\) is extended constantly in its perpendicular
coordinates. Its reduced functional per unit perpendicular volume
is obtained by projecting each relative variable onto \(E\) and
integrating the anchor over \(E\).

Complete data mean the value of that reduced functional for every
nonnegative smooth compactly supported profile on \(E\). They
determine the joint projection of \(T\) onto \(E^m\).
To see this, evaluate the functional on arbitrary positive linear
combinations of \(n\) nonnegative test profiles. The coefficient of
the product of their \(n\) parameters gives the mixed multilinear
form by permutation symmetry. Change from anchor-relative
coordinates on \(E\) to vertex coordinates. Products of independent
test profiles determine the translation-invariant projected kernel,
as a distribution and hence almost everywhere. Conversely, that
joint projection determines all the reduced values.

Using the Fourier convention \(e^{-i\sum_{j=1}^{m}k_j\cdot u_j}\),
the Fourier transform of the joint projection gives
\(\widehat T(k_1,\ldots,k_m)\) when all \(k_j\) belong to \(E\).
Any tuple whose span dimension is at most \(p\) can be rotated
jointly into \(E\). A tuple of \(m\) vectors in \(\mathbb R^d\) has
rank at most \(\min(d,m)\), so joint isotropy and Fourier uniqueness
give the sufficiency statement. Complete data here refer to the
profile functional, including its polarized observations. A
specified finite family of wall or slit measurements provides a
smaller subset of this information.

## Undetectable perturbations below the threshold

Suppose \(p<\min(d,m)\), let \(r=p+1\), and introduce the closing
vertex frequency \(k_0=-\sum_{j=1}^{m}k_j\). Define
\[
 P_p(k)=\sum_{\substack{J\subset\{0,\ldots,m\}\\ |J|=r}}
             \det\operatorname{Gram}(k_j:j\in J),
 \qquad Q_p(k)=P_p(k)\prod_{j=0}^{m}|k_j|^2 .
\]
Each Gram determinant is nonnegative, and at least one is
positive exactly when the frequency span has dimension greater
than \(p\). Equivalently it is a sum of squares of coordinate
minors. The closing vertex does not change the span. Using all
\(n\) vertex frequencies makes \(Q_p\) invariant under vertex
relabeling, including changes of anchor. Gram determinants and
norms give rotation invariance. The product also makes \(Q_p\)
zero whenever any vertex frequency vanishes, even when the
remaining vectors still span more than \(p\) dimensions.

Let \(F\) be a nonzero, nonnegative smooth seed with compact
support, invariant under the same rotations and permutations.
It may be made by averaging a bump in any nonempty invariant
open support region. The orbit of the bump's compact support is
compact and stays inside that region. Set
\[
 W=Q_p(-i\partial)F,\qquad \widehat W=Q_p\widehat F .
\]
The homogeneous polynomial has even degree, so the differential
operator is real. The Fourier equality follows by integration
by parts. Support stays inside the seed's support, and the
symmetries follow from the polynomial and those of the seed.
Every joint projection onto a \(p\)-dimensional subspace
vanishes, by the Fourier slice formula and uniqueness on that
subspace. The zero-frequency factor gives vanishing of every
one-vertex contraction. For a relative non-anchor vertex this
is the restriction \(k_j=0\); the anchor case is obtained by
reanchoring. Further contractions vanish by iterating the
integrations.

The perturbation is nonzero. To build a closing tuple of rank
greater than \(p\) with every frequency nonzero, choose \(r\)
independent directions and, if needed, add the remaining
positive multiples of the first direction before closing.
Scale the tuple toward zero. The polynomial remains positive
and \(\widehat F\) is nonzero there since \(\widehat F(0)=\int F>0\).
Taking a smooth invariant plateau \(B\ge |W|/2\) around the
compact support of \(W\) gives distinct nonnegative kernels
\(T_\pm=B\pm W/2\) in the same open support region. An allowable
plateau can be averaged over the symmetries; it stays constant
on the invariant support of \(W\). Thus the threshold is sharp
for smooth nonnegative pairs in a prescribed open support region
that agree in every proper bulk contraction.

## A compact quartic example in three dimensions

For four vertices in \(\mathbb R^3\), write the three relative
displacements as columns \(u,v,w\). The signed square of the
determinant of their derivatives gives a nonnegative Fourier
symbol.
\[
 \mathcal D=\det[\partial_u,\partial_v,\partial_w],\qquad
 W=-\mathcal D^2F,qquad
 \widehat W(\xi,\eta,\zeta)
     =\det[\xi,\eta,\zeta]^2\widehat F(\xi,\eta,\zeta).
\]
With this Fourier convention six derivatives contribute
\(i^6=-1\). The closing four frequencies have equal squared
determinants for any choice of three columns. At a zero vertex
frequency their common determinant vanishes. Thus the simpler
polynomial already has both the projection and lower-contraction
properties in this case.

The square of the determinant preserves both rotations and all
vertex reanchorings, whose column matrices have determinant
\(\pm1\). In real space every expanded term of \(\mathcal D^2\)
uses a derivative in each relative column and in the direction
normal to a fixed coordinate plane. Integrating one such
line kills the term by compact support. This gives a direct
proof of zero joint projection onto any two-coordinate plane and,
by reanchoring, of zero marginal on any three vertices.

To prescribe a common cutoff \(R\) and minimum triangle
clearance \(0<\gamma<R\), take a thin band \([l,h]\subset(0,R)\)
around a regular tetrahedron's edge length \(a\in(\gamma,R)\),
with \(2l-h>\gamma\). Make \(F\) the square of
\(\det[u,v,w]\) times a product of identical nonnegative
smooth bumps in the six squared edge lengths, plateaued near
\(a^2\). Its compact support has all six edges below \(R\)
and each face clearance above \(\gamma\). In the core the
determinant derivative takes the squared determinant to
\(24\det[u,v,w]\), then to \(144\). Hence \(W=-144\)
there. A larger strict band gives the positive plateau for
\(T_\pm\) described above.

## One three-coordinate profile distinguishes the quartic pair

In a cubic periodic cell of side \(L\ge18R\), take
\(k,l,m\) along the three axes with common length
\(\kappa=2\pi/L\). Choose the strictly positive density
\[
 \rho(x)=1+\varepsilon\,[\cos(k\cdot x)+\cos(l\cdot x)
     +\cos(m\cdot x)+\cos((k+l+m)\cdot x)],
 \qquad 0<\varepsilon<1/4.
\]
The permutations of \((k,l,m,-k-l-m)\) and their negatives are
the 48 ordered closing mode quartets of rank three. To verify
the count, express the modes as signed copies
of the three axes and their sum. A closing quartet with rank three
must use each of the four directions once, with signs fixed by
closure. Quartets containing zero or made up of opposite pairs
have rank at most two and give no contribution. Each rank-three
term has the same kernel value by permutation and inversion
symmetry, and each nonconstant profile coefficient is
\(\varepsilon/2\). For the quartic convention
\(+1/24\int T\rho^4\) in vertex variables, the energy per cell
volume differs by
\[
    \frac{\varepsilon^4}{8}\widehat W(k,l,m).
\]
On the seed's support the Fourier phase is at most
\(3\kappa R\le\pi/3\) in absolute value. The seed is even and
nonnegative, so \(\widehat F(k,l,m)\ge\tfrac12\int F>0\).
Consequently the difference is at least
\(\varepsilon^4\kappa^6\int F/16\), while every
two-coordinate profile and every proper bulk contraction still
agrees. Both the exact invisibility and this detection refer to the
quartic kernel contribution.

Lean checks the rank obstruction for coordinate minors, the
sum-of-squares and soft-leg arguments, determinant covariance,
vanishing in a coordinate plane and the number of closing
quartets. SymPy independently checks the symbols, the nonzero
polynomial core and the mode count. Projection, support and
functional reconstruction are proved above.

The [projection stability estimate](wda-projection-stability.md) gives
the exact Fourier weight and a sharp recovery rate when the projection
at or above the dimension threshold has an \(L^2\) error.

- [Lean proof components](../cDFT_Lean/CDFT/WdaProjectionRank.lean)
- [SymPy checks](../sympy/wda_projection_rank.py)
