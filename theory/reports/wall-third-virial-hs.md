# Staggered-plane correction for additive hard spheres

For an additive binary hard-sphere mixture, the exclusion-plane
correction \(D=\Gamma_3+3A/4\) starts at second order in the diameter
gap. Its leading coefficient is positive for positive densities
of both species. For the equimolar reduced CH₄/CO₂ hard-sphere
reference with diameters \(0.95517864\) and \(0.97269410\), the
direct cubic ratio \(\Gamma_3/(-A)\) lies between \(0.7500274\)
and \(0.7500332\). The calculation uses the hard-sphere Mayer
triangle at the two physical center-exclusion planes.
[General separated-plane result](wall-third-virial-offset.md)

## Median volume for one mixed triangle

Write \(a\) for the diameter of the repeated species and \(b\) for
the additive contact distance between the two species. Anchor
the single vertex at the origin. The two other vertices have
relative coordinates \(\mathbf u,\mathbf v\) in the region
\[
 |\mathbf u|<b,\quad|\mathbf v|<b,\quad|\mathbf u-\mathbf v|<a .
\]
The Mayer triangle is \(-1\) there. Let \(V\) be the volume of this
region in six dimensions. Relative to the plane of the repeated
species, the single vertex has threshold \(\delta=b-a\). The
other thresholds are \(-u_z,-v_z\).

Let \(p(s)\) be the volume of the same region with \(s\) between
\(u_z\) and \(v_z\). It is even in \(s\). The derivative of the median
when its first argument moves is the indicator that this argument
is in the middle, up to sets of measure zero. The median formula
therefore gives, per mixed triangle and before density factors,
\[
 D_{a,b}(\delta)=-\frac14\int_0^\delta [p(s)-V/3]\,ds .
\]
Put \(J(a,b)=p(0)-V/3\). The volume \(p(s)\) has a useful reflection
bound on \(0\le s\le b\). Differentiating the two straddling
regions puts one of the repeated vertices on \(u_z=s\).
For fixed \(u\) on that plane, reflect \(v\) in the same plane.
The sphere centered at \(u\) is invariant. For a point below the
plane, reflection increases the squared distance to the origin by
\(4s(s-v_z)\). The region of \(v\) below the plane therefore
has at least the volume above it.

Dropping the contact restriction \(|\mathbf u-\mathbf v|<a\)
from this nonnegative difference bounds it by the hemisphere
imbalance \(\int_{-s}^s\pi(b^2-z^2)\,dz\) of the centered ball.
Using the cut area of the \(u\) ball and the two straddling
regions gives \(0\le -p'(s)\le4\pi^2b^4s\).
The axial boundary integrals are continuous. In their lateral
coordinates the changes of the three sphere indicators occur
away from circle or sphere boundaries for almost every point,
so dominated convergence and the one-dimensional Leibniz rule
apply.
Integrating the deficit once more gives
\[
 D_{a,b}(\delta)=-\frac{\delta J(a,b)}4+\operatorname{sgn}(\delta)E,
 \qquad 0\le E\le\frac{\pi^2b^4|\delta|^3}{6}.
\]

## The equal-cap derivative

Scale lengths by \(b\), let \(t\) be the normalized separation
of the repeated vertices, and let \(V_t\) be the volume of the
lens of unit balls centered at \(\pm t/2\) on the first axis.
Write \(I(t)\) for the integral over that lens of the angle at
the single vertex. Its middle-position probability after
orientation averaging is that angle divided by \(\pi\). Thus
\[
 J(a,b)=4\pi b^6\int_{1}^{a/b} t^2 C(t)\,dt,\qquad
 C(t)=I(t)/\pi-V_t/3 .
\]
The lower endpoint uses the exact cancellation \(J(b,b)=0\),
which follows from permutation symmetry and the angle sum
when all three caps equal \(b\).

At \(t=1\), \(V_1=5\pi/12\). For a lens point with axial
coordinate \(x\ge0\) and cylindrical radius \(r\), its angle is
\(\arctan((1/2-x)/r)+\arctan((1/2+x)/r)\).
Set \(y=x+1/2\) and integrate over \(0\le r\le\sqrt{1-y^2}\).
The radial primitive for each term, for \(k\ge0\), is
\[
 \frac{r^2+k^2}{2}\arctan(k/r)+\frac{kr}2-\frac{\pi k^2}4 .
\]
It vanishes at the lower limit, with the \(k=0\) case understood
by continuity. The angles at the upper limit use the half-angle
identity, giving
\[
 I(1)=2\pi\int_{1/2}^1\big[-y\arccos y+\sqrt{1-y^2}
                    +\pi(y-y^2)\big]\,dy
     =\frac{5\pi^2}{12}-\frac{3\pi\sqrt3}{8}.
\]
Consequently \(4\pi C(1)=10\pi^2/9-3\pi\sqrt3/2>0\).
With \(\varepsilon=d_1-d_0\), fixed mean diameter
\(b=(d_0+d_1)/2\) and fixed reservoir densities, the binary
result is
\[
 D=\frac{3}{16} b^5
       \left(\frac{10\pi^2}{9}-\frac{3\pi\sqrt3}{2}\right)
       \varepsilon^2 n_0 n_1(n_0+n_1)+O(|\varepsilon|^3).
\]
Here there are three orderings of each mixed type. Pure triangles
have common planes. The positive leading term combines the
plane displacement with the change in the hard-sphere
triangle geometry.

## Finite reduced CH₄/CO₂ benchmark

To bound the derivative away from equal caps, note that the
lenses are nested as \(t\) varies between 0 and 2. The volume
difference is at most \(\pi|t-1|\). On the common part of the
lenses the derivative of the angle with respect to \(t\) is
nonnegative and at most one half the sum of the inverse
distances to the two centers. Each inverse distance integrates
to \(2\pi\) over its own unit ball. Integrating over the common
lens and using \(|\theta/\pi-1/3|\le2/3\) on the changed
part gives
\[
 |C(t)-C(1)|\le(2+2\pi/3)|t-1|.
\]
Inserting this inequality in the formula for \(J\) leaves
only integrals of \(t^2\) and \(t^2|t-1|\). Together with the
signed cubic debit above, this gives outward rational intervals.

The bound also certifies positivity for unequal diameters
with \(q=|\delta|/b\le1/50\). In the lower bound for either mixed
type, the coefficient of \(\pi^2 b^7 q^2\) is at least
\[
 (1-q)^2\big[C(1)/\pi-(2/\pi+2/3)q\big]-q/6,
\]
which is positive throughout that range.

The two decimal diameters are the hard-sphere reference in
`research/cDFT_WDA_weight/python/bn_mix.py` at engine commit
`546f03720`, taken as exact inputs to the benchmark.

| Mixed type | Enclosure of \(D_{a,b}/\pi^2\) |
| --- | ---: |
| CH₄, CH₄, CO₂ | \([4.119,\,4.963]\,10^{-6}\) |
| CH₄, CO₂, CO₂ | \([4.095,\,4.958]\,10^{-6}\) |

Both signs are certified for these diameters. With equimolar
composition the correction per cubed total reservoir density
lies in \([3.04,3.68]\,10^{-5}\) in the same reduced units.

The denominator \(-A\) uses the exact pair lens volumes.
For a given pair, let \(d\) be its additive contact distance,
\(R,S\) its contact distances to the third particle, and
\(h=|R-S|\), which equals the pair's plane separation.
For \(r<h\) one sphere contains the other. For \(h<r<d\), the
lens volume is
\(\pi(R+S-r)^2[r^2+2r(R+S)-3h^2]/(12r)\).
The orientation-averaged absolute projected gap is \(h\) on the
inner piece and \(r/2+h^2/(2r)\) on the outer piece. Their
product with \(4\pi r^2\) integrates to a rational multiple of
\(\pi^2\). Summing the three pair integrals and dividing by six
gives the permutation-averaged booking. For the equimolar
reference, \((-A)/(\pi^2(n_0+n_1)^3)\) is in
\([0.11237614,0.11237615]\), giving the ratio above.

## Extreme diameter disparity

At a fixed \(b>0\) let \(d_0\) tend to zero and \(d_1\) tend
to \(2b\). For two large vertices and one point particle,
the repeated-pair cap \(a=2b\) is automatic. The two vertices
are independent uniform points in the ball of radius \(b\).
Writing \(x=s/b\), their axial cumulative distribution is
\[
 F(x)=\frac12+\frac{3x-x^3}{4},\qquad -1\le x\le1 .
\]
Here \(p(s)/V=2F(x)[1-F(x)]\) and its average on \(0\le x\le1\)
is \(9/35\). The limiting signed offset is \(-b\), so
\[
 \lim_{d_0\to0} D_{a,b}(b-a)
 =\frac{b V}4\left(\frac9{35}-\frac13\right)
 =-\frac{32\pi^2 b^7}{945}.
\]
The type with two small vertices has zero limiting volume,
since its repeated-pair cap tends to zero. At fixed positive
\(n_0,n_1\) the total correction therefore tends to
\(-32\pi^2 b^7 n_0 n_1^2/315\). Continuity in the diameters
follows by dominated convergence over the two bounded balls.
The total correction is positive near equal diameters and
negative for sufficiently large disparity, with at least one
zero between them.

For an equimolar mixture this negative sign also follows
at the finite ratio \(d_0/d_1\le1/19\). Set \(q=d_0/b\le1/10\).
For the type with two large particles, restoring the
finite offset costs at most \((8/27)\pi^2 b^7 q\), using the
translation bound \(qb/6\) times the full two-ball volume.
The omitted region with \(|\mathbf u-\mathbf v|>(2-q)b\)
has volume at most \((8/3)\pi^2 b^6q^3\), by integrating
the equal-radius lens near its endpoint. Its correction
costs at most \(b/6\) times that volume. The type with two
small particles has volume at most \((16/9)\pi^2 b^6q^3\).
After the common positive density factor is removed, the
upper bound in units of \(\pi^2b^7\) is
\[
 -\frac{32}{945}+\frac{8q}{27}+
 \left(\frac49+\frac8{27}\right)q^3<0 .
\]

The benchmark isolates the direct hard-sphere cubic contribution.
An attractive tail requires its own Mayer triangle.
[Two-Yukawa tail benchmark](wall-third-virial-tail.md)
[Lean](../cDFT_Lean/CDFT/WdaWallThirdVirialHardSpheres.lean)
checks the reflection, integrated debit and signed-offset
inequalities. [SymPy](../sympy/wall_third_virial_hard_spheres.py)
checks the lens and angle algebra and the rational enclosures.
