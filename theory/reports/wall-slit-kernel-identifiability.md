# What the pair contraction determines in a hard slit

The construction below gives two nonnegative, permutation-symmetric
radial cubic kernels with identical pair contractions at every
radius, identical isolated-wall adsorption coefficients, and
distinct third-order adsorption in a finite hard slit. Their
adsorption difference satisfies
\[
 \frac{\Gamma_{3,+}(H)-\Gamma_{3,-}(H)}
      {\pi^2 n_{\rm tot}^3} \ \ge\ 2.43\times 10^{-4}
 \qquad (0.88\le H\le0.90)
\]
with a common quadratic functional and fixed reservoir-density
scaling. The widths are measured between the two center-exclusion
planes in one common length unit. The construction is a comparison
of symmetric cubic functionals.

The [pair-determined width regime](wda-slit-pair-onset.md) gives a
sharp support-based threshold at which the pair budget becomes exact.

## Width information and pair information

Use one species with the accessible interval \((0,H)\). Anchor one
vertex at zero and describe the other two by \(u,v\in\mathbb R^3\).
Any permutation-symmetric function \(T(|u|,|v|,|u-v|)\) defines a
translation- and rotation-invariant cubic kernel. Write
\[
 Q_T(r)=\int_{\mathbb R^3}T(r,|v|,|u-v|)\,dv,\qquad |u|=r,
 \quad
 D=\max(|u_z|,|v_z|,|u_z-v_z|).
\]
The pair contraction \(Q_T\) fixes the cubic bulk free-energy
coefficient and the first density derivative of the bulk pair
kernel coming from \(T\).

The accessible translation length is \((H-D)_+\). The direct
contribution to the fixed-reservoir-density third-order adsorption
divided by \(n_{\rm tot}^3\) is
\[
 \tfrac12\int T\big[(H-D)_+-H\big]\,du\,dv
 =-\tfrac12\int TD\,du\,dv+C_T(H),\qquad
 C_T(H)=\tfrac12\int T(D-H)_+\,du\,dv .
\]
The constant term is the sum for two isolated walls. Among the
three absolute edge projections the largest is the sum of the
other two. Thus \(D\) is half the sum of the three pair projections,
and \(\int TD\) is fixed by \(Q_T\). The chain contribution depends
on the quadratic kernel and is shared in this comparison.

For nonnegative \(T\), each pair clips by
\(b_e=(|e_z|-H)_+\). The pair clipping budget provides the bounds
\[
 U_T(H)=\tfrac12\int T\sum_e b_e\,du\,dv
       =3\pi\int_H^\infty r(r-H)^2Q_T(r)\,dr,\qquad
 \tfrac12 U_T(H)\le C_T(H)\le U_T(H).
\]
The upper bound follows from \(\max_e b_e\le\sum_e b_e\).
For \(a,b,H\ge0\), \((a-H)_++(b-H)_+\le(a+b-H)_+\).
This applied to the two smaller projections gives the lower bound.
For the radial formula, the absolute axial projection conditional
on a side of length \(r\) is uniform on \([0,r]\). Two nonnegative
kernels with the same contraction therefore differ in their direct
slit coefficients by at most \(U_T(H)/2\).

For a compactly supported integrable kernel \(T\), let \(\mu_T\) be
the signed measure of \(D\), obtained by pushing \(T\,du\,dv\)
forward under the span map. Then
\[
 C_T(H)=\tfrac12\int (d-H)_+\,d\mu_T(d),\qquad
 C'_{T,+}(H)=-\tfrac12\mu_T((H,\infty)).
\]
The decrease in clipping length divided by the width increment is
bounded by one and tends to the strict tail indicator, so dominated convergence
gives the right derivative. The tails determine \(\mu_T\) on
\((0,\infty)\), and the span has no atom at zero for an integrable
kernel with respect to \(du\,dv\). Thus the width data determine the
span measure and conversely. When two kernels share \(Q_T\), their
direct slit coefficients agree at every width exactly when their
span measures agree.
Lean proves recovery for finite nonnegative span measures with
no atom at zero. Applying that result to the positive sums on
either side of a signed equality gives the signed criterion.

When \(T\ge0\), two widths already give the tail mass bounds
\[
 \mu_T((H+h,\infty))
 \le 2\,\frac{C_T(H)-C_T(H+h)}{h}
 \le \mu_T((H,\infty)),\qquad h>0 .
\]
These follow by integrating the pointwise bounds on the clipping
decrease.

## Constructing two kernels with the same contraction

Take two radial bands \(A=[5/8,13/20]\) and \(B=[99/100,1]\).
For \(J=A,B\), put \(M_J=\int_J r\,dr\) and set
\[
 h(r)=\frac{\mathbf 1_B(r)}{M_B}-\frac{\mathbf 1_A(r)}{M_A},
 \qquad
\Delta T(r,q,s)=h(r)h(q)h(s),\qquad T_\pm=(\pm\Delta T)_+.
\]
The first radial moment of \(h\) is zero. Every triple of side
lengths from the two bands satisfies strict triangle inequalities
because the largest possible side is smaller than twice the
smallest. With \(u\) fixed and \(r=|u|>0\), write \(q=|v|\) and
\(s=|u-v|\). The azimuthal integral and the change from polar
cosine to \(s\) give
\[
 \int_{\mathbb R^3}\Delta T(r,q,s)\,dv
 =\frac{2\pi}{r}h(r)
   \left[\int_0^\infty q h(q)\,dq\right]^2=0 .
\]
For \(r\) outside the support both kernels vanish. Thus \(T_+\)
and \(T_-\) have identical contractions at every \(r\).
The same argument applies to smooth nonnegative bumps in the two
bands normalized by their first radial moments.

## Positive slit difference

Each individual pair clipping term integrates to zero against
\(\Delta T\), by its zero contraction and rotational symmetry.
It follows that the slit difference can be written as
\[
 C_{T_+}(H)-C_{T_-}(H)
 =-\tfrac12\int\Delta T\left(\sum_e b_e-\max_e b_e\right)du\,dv.
\]
The expression in parentheses is nonnegative. Short sides never
clip for \(H\in[0.88,0.90]\). Shapes with zero or one long side
therefore contribute zero.

In an all-long triangle, the absolute cosine between any two
unit sides meeting at a vertex is at most \(10199/19602\), by the
law of cosines. If two projections both exceeded \(H\), choose
their signs towards the normal \(n\). Their unit-vector sum would
then have projection greater than \(2H\). Cauchy–Schwarz bounds
the squared norm of that sum by \(2+2(10199/19602)\), which is
less than \(4(0.88)^2\). Thus the all-long shapes also contribute
zero.

For two long sides and one short side, the cosine between the two
outgoing long sides is at least \(15377/20000\). The unit bisector
of those sides gives a projection greater than \(0.93\) on each
long side, since
\[
 (0.99)^2\,\frac{1+15377/20000}{2}>(0.93)^2 .
\]
A normal within chord distance \(1/50\) of the bisector preserves
both projections above \(0.91\). Hence both clipping lengths are
at least \(0.01\), and their sum exceeds their maximum by at least
\(0.01\). The short side has negative \(h\), so \(\Delta T<0\)
on this shape group. Elsewhere in the same group the integrand
in the slit difference is still nonnegative.

At fixed side lengths the orientation average is the average
over a uniform normal on the unit sphere. A chord cap of radius
\(\epsilon\) then has mass \(\epsilon^2/4\). The \(1/50\) cap
already gives a positive bound for the slit difference.

For a tighter bound, let \(b\) be the bisector and let \(t,m\) be
the in-plane and out-of-plane orthogonal unit directions. The
two long unit directions are \(\cos(\theta/2)b\pm\sin(\theta/2)t\),
where \(\theta\) is their angle. The cosine bound gives
\(\cos(\theta/2)\ge0.94\) and \(\sin(\theta/2)\le0.34\).
Use the rectangle \(|n\cdot t|\le0.03,\ |n\cdot m|\le0.15\)
on both hemispheres. Then \(|n\cdot b|\ge0.988\). Both absolute
long projections are at least
\[
 0.99(0.988\cdot0.94-0.03\cdot0.34)>0.909.
\]
Projection onto the rectangle has surface Jacobian
\(1/|n\cdot b|\ge1\) on either hemisphere. With \(\pi<4\) the
two patches have total probability at least \(0.00225\).
Their clipping deficit is at least \(0.009\) throughout the
chosen slit widths.

Integrating the common rotation yields the six-dimensional radial measure
\(8\pi^2rqs\,dr\,dq\,ds\). Each of the three choices of the short
side has absolute radial weight one, by normalization of \(h\).
Multiplying by \(1/2\) for the direct term and dividing by \(\pi^2\)
gives the lower bound \(4\cdot3\cdot0.009\cdot0.00225\).

Rescaling the bands by \(\ell\) and taking
\(h_\ell(r)=\ell^{-2}h(r/\ell)\) scales \(C_{T_+}-C_{T_-}\) by
\(\ell\) at correspondingly scaled widths. For \(\ell=3\) the
support radius is 3, and the lower bound is \(7.29\times10^{-4}\)
over \(2.64\le H\le2.70\) in the same normalization. In the signed
kernel class, adding any scalar multiple of \(\Delta T\) preserves
the contraction, so the contraction alone gives no finite error
bound on that class.

A mixture can carry the same perturbation only in the cubic
kernel with all three labels of one species. It preserves the
entire pair-contraction tensor, and its slit difference is
weighted by the cube of that species' reservoir density. This
gives a finite-slit test of cubic kernel shape even among
functionals fitted to the same bulk contraction.

Lean checks the scalar span and clipping identities, the
pair-contraction factorization, the cosine and projection bounds,
the angular integral lower bound, and the span pushforward and recovery.
SymPy checks the rational bands, geometric margins, normalization,
and the tail recovery on signed atomic examples.

- [Lean declarations](../cDFT_Lean/CDFT/WdaWallSlitKernelIdentifiability.lean)
- [SymPy check](../sympy/wall_slit_kernel_identifiability.py)
