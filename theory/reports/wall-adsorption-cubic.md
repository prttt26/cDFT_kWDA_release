# Complete cubic wall adsorption at fixed reservoir densities

For the frozen CH₄/CO₂ two-Yukawa model, the **complete** cubic
adsorption coefficient changes sign once, at a CO₂ mole fraction
in \((0.140,0.142)\). It is positive below that fraction and negative
above it, including the corresponding pure endpoints. The quadratic
coefficient is strictly negative at every composition with positive
total reservoir density.

At equal reservoir fractions the normalized complete cubic
coefficient lies in \([-0.175548,-0.175022]\), with normalization
by \(\pi^2\) and the cube of the total reservoir density scale.
The chain term from the second-order kernel and the direct
Mayer triangle give the following directed intervals.

| Equimolar coefficient | Enclosure |
| --- | ---: |
| \(\Gamma_2/(2\pi n_{\rm tot}^2)\) | \([-0.316602,-0.316585]\) |
| \(\Gamma_3^{\rm chain}/(\pi^2 n_{\rm tot}^3)\) | \([-0.279035,-0.278769]\) |
| \(\Gamma_3^{\rm direct}/(\pi^2 n_{\rm tot}^3)\) | \([0.103486,0.103747]\) |
| \(\Gamma_3/(\pi^2 n_{\rm tot}^3)\) | \([-0.175548,-0.175022]\) |

The fixed pair parameters, cutoff 5 and species exclusion planes
are those of the [full Mayer triangle certificate](wall-third-virial-crossing.md).
The relative plane offset is about \(0.00875773\).

## Expansion at fixed reservoir densities

Scale the reservoir densities as \(\rho_i^b=\epsilon n_i\).
Write \(w_i(z)=\mathbf 1_{z>a_i}\), where \(a_i\) is the
species exclusion plane, and integrate adsorption relative to
\(\rho_i^b w_i\). A different fixed dividing plane alters the
linear geometric term and preserves these quadratic and cubic
coefficients.

Let \(K_{ij}(z)\) be the planar projection of the full Mayer
pair function, \(b_{ij}=\int_{\mathbb R}K_{ij}\), and define
\[
 m_i(z)=\sum_j n_j\int_{y\le a_j}K_{ij}(z-y)\,dy,\qquad
 u_i=\sum_j n_j b_{ij}.
\]
The quadratic excess functional is
\(-\tfrac12\sum_{ij}\int\rho_i K_{ij}\rho_j\).
The cubic excess functional is minus one sixth of the density
triple product integrated against the Mayer triangle.
Subtracting the bulk Euler equation makes the first-order
log-density correction on the accessible side equal to
\(-m_i(z)\). Its contribution to the profile at order
\(\epsilon^2\) is \(-n_i w_i(z)m_i(z)\).

At order \(\epsilon^3\), the pair kernel acts on this second-order
profile, the Euler exponential contributes \(m_i(z)^2/2\), and
the cubic functional contributes its direct variation on the ideal
step. In the integrated pair response, exchange the two spatial
integrals and use \(K_{ij}(z-y)=K_{ji}(y-z)\). The integral of the
receiving profile's ideal step against the kernel gives
\(u_j-m_j(y)\). The signed integrals are absolute on their relevant
supports since \(K_{ij}\) has compact support and each
\(w_i m_i\) is supported in a finite strip near the wall.
The quadratic and cubic coefficients are therefore
\[
 \Gamma_2=-\sum_i n_i\int_{a_i}^\infty m_i(z)\,dz,\qquad
 \Gamma_3=\Gamma_3^{\rm direct}
 +\sum_i n_i\int_{a_i}^\infty
       \left[\frac32 m_i(z)^2-u_i m_i(z)\right]\,dz .
\]
This calculation uses the coefficient expansion at fixed
reservoir density on the dilute gas branch.
Functionals with the same quadratic kernel and species exclusion
planes have the same chain term. Their cubic adsorption difference
then comes entirely from the direct variation.

## Directed integrals and composition

For \(s=z-a_j\ge0\), the missing pair field divided by \(2\pi\)
is
\[
 L_{ij}(s)=\int_s^5 r(r-s)f_{ij}(r)\,dr,\qquad
 \frac{b_{ij}}{2\pi}=2\int_0^5 r^2 f_{ij}(r)\,dr.
\]
\(L_{ij}\) vanishes for \(s\ge5\), and the field at a negative
offset follows from \(L_{ij}(-s)=b_{ij}/(2\pi)-L_{ij}(s)\).
The two radial moments are enclosed by signed midpoint
integration, splitting at contact and using exact hard-core
moments. Radial and outer panels have width at most \(1/512\).
The allowed axial interval of a shell of radius \(r\) has length
at most \(2r\), so \(|L|\le 2\int_0^5 r^2 |f_{ij}(r)|\,dr\).
Also, \(L'(s)=-\int_{|s|}^5 r f_{ij}(r)\,dr\) inside the cutoff.
The outer midpoint rule uses these moment bounds,
\(L''(s)=s f_{ij}(|s|)\) almost everywhere with \(f_{ij}=0\)
beyond the cutoff, and the product rule for \(L_{ij}L_{ik}\).
The derivative \(L'\) is continuous and
Lipschitz across contact and cutoff, so the midpoint error is
bounded by the cubed panel width times the second derivative
bound divided by 24. All panel calculations use outward
dyadic arithmetic.

Write \(x=n_{\rm CO2}/n_{\rm tot}\). The four coefficients below
include the ordered-label multiplicities in
\(\Gamma_3/(\pi^2n_{\rm tot}^3)=\sum_{j=0}^3 c_jx^j(1-x)^{3-j}\).

| \(j\) | \(c_j\) |
| --- | ---: |
| 0 | \([0.047133,0.047467]\) |
| 1 | \([-0.156470,-0.155131]\) |
| 2 | \([-0.718657,-0.716875]\) |
| 3 | \([-0.576392,-0.575639]\) |

For \(x<1\), divide by the positive factor \((1-x)^3\) and
put \(t=x/(1-x)\). The polynomial
\(c_0+c_1t+c_2t^2+c_3t^3\) strictly decreases on \(t\ge0\).
The directed values at \(x=0.140\) and \(0.142\) have opposite
signs, so exactly one zero lies between them. The three quadratic
coefficients are all negative in the same composition basis.
Thus the quadratic term controls the sign of the adsorption at
sufficiently low positive reservoir densities under the species
dividing-plane convention.

[Lean](../cDFT_Lean/CDFT/WdaWallAdsorptionCubic.lean) proves the
pair integral exchange, chain bookkeeping, uniqueness and
the bracket from the outward-rounded coefficients.
[SymPy](../sympy/wall_adsorption_cubic.py) checks the Euler
expansion, a two-species lattice with distinct exclusion masks,
the unit-hard-core moments, and the directed
[archive](../tools/data/wall_adsorption_cubic.json).

~~~sh
OPENBLAS_NUM_THREADS=1 python3 tools/certify_wall_adsorption_cubic.py \
    --output /tmp/wall-adsorption-cubic.json
cmp /tmp/wall-adsorption-cubic.json tools/data/wall_adsorption_cubic.json
~~~

## Overlap of two hard walls in a finite slit

Put the species exclusion planes at \(a_i\) and \(H-a_i\), with
\(H>2\max_i a_i\). For the frozen binary model take \(a_{\mathrm{CH4}}=0\),
\(a_{\mathrm{CO2}}=\delta\), so \(H\) measures the distance between the
methane center-exclusion planes. Adsorption is measured from the
ideal profile on each species' own accessible interval.

Hold a labelled pair or triangle fixed and write its axial
coordinates as \(Z+u_\ell\), with \(Z\) the common translation.
The length of translations for which every vertex is accessible is
\[
 (H-D)_+,\qquad
 D=\max_\ell(a_{i_\ell}+u_\ell)+\max_\ell(a_{i_\ell}-u_\ell).
\]
After symmetrizing the receiving label, the bulk reference length
is \(H-2\bar a\), where \(\bar a\) averages the offsets of the labeled
vertices. The two isolated-wall integrals have the combined multiplier
\(2\bar a-D\). Subtracting them leaves exactly \((D-H)_+\). Thus the
quadratic difference is the density-weighted pair integral of this
clipping length. The direct cubic difference is one half of its
density-weighted triangle integral. Both are zero once \(H\ge R+2a_*\),
where \(a_*\) is the largest offset with positive reservoir density
and \(R\) is the pair cutoff. Every pair of vertices in a supported
triangle has axial separation at most \(R\), so \(D\le R+2a_*\).

For equal exclusion planes, the bulk pair contraction fixes the
isolated-wall direct term and bounds the finite-slit clipping
correction for a nonnegative kernel. The finite-slit coefficient
depends on the full span measure. [Equal-contraction counterexample](wall-slit-kernel-identifiability.md)

The chain term has a different range. Write \(m_i(z)\) for the
single-left-wall missing field above and \(m_i(H-z)\) for its
reflection. Inside the slit the missing fields add. Subtracting two
isolated-wall chain terms gives
\[
 3\sum_i n_i\int_{a_i}^{H-a_i}m_i(z)m_i(H-z)\,dz
 -2\sum_i n_i\int_{H-a_i}^\infty
           \left[\tfrac32 m_i(z)^2-u_i m_i(z)\right]\,dz .
\]
The last integral vanishes for \(H\ge R+2a_*\). In that range,
including the quadratic and direct terms leaves only the chain
overlap. With \(d_{jk}=H-a_j-a_k\), it is
\[
 12\pi^2\sum_{i,j,k}n_i n_j n_k
     \int_{d_{jk}-R}^{R} L_{ij}(s)L_{ik}(d_{jk}-s)\,ds,
\]
where the overlap is zero for \(d_{jk}\ge2R\). Both arguments of
\(L\) in a nonempty overlap are nonnegative.

For each archived pair, the slow Yukawa amplitude is positive and
the fast amplitude negative. Factoring out the slow exponential
makes the signed shell sum increase with distance. It is already
positive at \(r_+=1.01\), as verified by the directed replay.
The Mayer function has a single change from negative to positive
between the hard core and \(r_+\), allowing the change to occur
at contact. Accordingly, \(L\) is positive from that crossing up
to \(R\), and \(L''(s)=s f(s)\le0\) below the crossing. The
certified \(L(0)>0\) then gives positivity throughout \(0\le s<R\)
by concavity on the first part. For \(-\delta\le s<0\),
\(L(s)\ge L(0)-\delta\int_0^R r|f(r)|\,dr>0\) by the same archive.
Moreover, \(L\), continued by zero, is decreasing on \([r_+,\infty)\).

The slit’s quadratic coefficient is strictly negative for every
admissible width and positive total reservoir density. In the
quadratic formula, the left and right missing fields are nonnegative
throughout the accessible interval and positive on a strip next
to each wall. This fixes the sign of the leading adsorption at
sufficiently small positive reservoir density.

The correction to twice the isolated-wall **complete cubic
coefficient** is strictly positive for \(R+2a_*\le H<2R+2a_*\)
and zero for \(H\ge2R+2a_*\). Strict positivity uses the term whose
two partners attain \(a_*\). The correction also decreases strictly
throughout this positive, chain-only range.

To see the monotonicity, differentiate a pair overlap with respect
to \(d\). The moving endpoint gives zero because \(L(R)=0\).
Integration by parts gives the equivalent differentiated integral
with the derivative on the first field. Thus twice the derivative
integrates \(L'_1(s)L_2(d-s)+L_1(s)L'_2(d-s)\). If both offsets
exceed \(r_+\), this is negative. If one offset is below \(r_+\)
and its derivative is positive, concavity gives
\(L'(s)/L(s)\le L'(0)/L(0)<6/5\), where the latter bound is directed.
The other offset \(t\) lies above \(R-r_+\). At that distance
\(w(r)=r f(r)\) decreases. Indeed if \(Y\) is the signed Yukawa
sum before dividing by \(r\), then \((r f(r))'\le e^{Y/r}Y'\).
The numerical certificate checks the sign of the factored \(Y'\)
at \(R-r_+\), which controls the whole tail.

Pairing points reflected around the midpoint of \([t,R]\) now gives
\[
 L(t)=\int_t^R(r-t)w(r)\,dr\le \frac{R-t}{2}\int_t^R w(r)\,dr .
\]
It follows that \(L'(t)/L(t)\le-2/(R-t)\le-2/r_+\), which
dominates the possible increase of the first field. This proves
strict decrease for every surviving pair overlap when \(R\le d<2R\).
For the archived mixture with CO₂ present, the chain-only regime
starts at \(5.01751546\) and decoupling occurs at \(10.01751546\),
in the same length units as \(R=5\).

[Lean](../cDFT_Lean/CDFT/WdaWallSlitOverlap.lean) verifies the
translation length and clearance, chain cross term, shell sign
mechanism, and positivity and monotone overlap comparisons.
[SymPy](../sympy/wall_slit_overlap.py) checks the geometry and chain
bookkeeping with exact examples and the directed
[archive](../tools/data/wall_slit_overlap.json). For the numeric
overlap integral, the midpoint rule bounds the second derivative
of the product on each panel. The bounds on \(L,L',L''\) come
from the local radial tails at positive shell offsets and from
absolute radial moments elsewhere.

At equal reservoir fractions the correction divided by
\(\pi^2 n_{\rm tot}^3\) has the following enclosures.

| \(H\) | Enclosure |
| --- | --- |
| \(5+2\delta\) | \([1.34936,1.34944]\times10^{-4}\) |
| \(6\) | \([5.73867,5.73896]\times10^{-6}\) |
| \(8\) | \([4.30497,4.30526]\times10^{-9}\) |
| \(10\) | \([4.30,6.80]\times10^{-21}\) |
| \(10+2\delta\) | \(0\) |

### Sign before the direct triangle decouples

For \(37/16\le H\le R+2\delta\) the two-wall direct correction can
still contribute. Its possible negative contribution is smaller
than the positive chain overlap for every reservoir composition.
The quadratic correction in this range is nonnegative, since a
clipping pair has radius at least \(H-2\delta>r_+\).

For a width slab \([H_0,H_1]\), put \(d=H_0-2\delta\).
The triangle clipping length is at most the sum of the three
unordered pair clipping lengths. For a pair of radius \(r>d\),
uniformly rotating the triangle gives the mean clipping length
at most \((r-d)^2/(2r)\), since the absolute axial projection is
uniform on \([0,r]\). The clipping bond is in the positive
shell. For a negative triangle product, exactly one of the
other two bonds is negative, and its endpoint lies in a ball of
radius \(r_+\) about the corresponding pair vertex. The remaining
bond has length at least \(r-r_+\), by the triangle inequality.

Let \(\kappa\) be a lower bound on the slow decay rates and let
\(S(s)=\max_{ij} U_{ij}(s)e^{U_{ij}(s)}\), where \(U_{ij}\)
contains the positive slow term of the temperature-scaled
Yukawa exponent. For \(r\ge s\ge r_+\),
\(f_{ij}(r)\le S(s)e^{-\kappa(r-s)}\), using
\(e^u-1\le u e^u\) for \(u\ge0\).
Taking the two possible balls for the negative bond, the three
candidate clipping pairs and the direct triangle's factor
\(1/2\) gives the upper bound
\[
 8r_+^3R\,S(d)S(d-r_+)\int_0^\infty t^2e^{-2\kappa t}\,dt
 =
 \frac{16r_+^3R\,S(d)S(d-r_+)}{(2\kappa)^3}
\]
on the magnitude of the negative direct correction divided by
\(\pi^2 n_{\rm tot}^3\). Here the pair radial measure is \(4\pi r^2\,dr\)
and each candidate negative bond has ball volume \(4\pi r_+^3/3\).

For the chain term the discarded isolated-wall integral is
nonpositive. Its offsets are at least \(d\), and the replay
verifies \(3\max_{ij}L_{ij}(d)\le2\min_{ij}b_{ij}/(2\pi)\).
For the cross term use panels \([z_0,z_1]\) inside
\([\delta+r_+,H_0-\delta-r_+]\). Its dimensionless lower sum is
\[
 12\sum_{\rm panels}(z_1-z_0)\,
       \min_{ij}L_{ij}(z_1)\,\min_{ij}L_{ij}(H_1-z_0).
\]
Monotonicity of \(L\) on the positive shell and the nonnegative
reservoir weights make this bound uniform on the width slab and
over all compositions. The directed replay uses width and
integration panels of at most \(1/16\), with the last width panel
clipped at \(R+2\delta\). On every width panel, subtracting the
negative direct bound from the chain lower bound leaves more than
\(4.8\times10^{-5}\) in the same normalization.

Combining the two width regimes, the complete cubic interaction
is strictly positive for \(2.3125\le H<2R+2a_*\). It is zero for
\(H\ge2R+2a_*\).

### Width monotonicity before the direct terms decouple

The complete cubic interaction also decreases strictly throughout
\(37/16\le H\le R+2\delta\), for every reservoir composition.
In the chain term, let \(m_a=m_i(a_i)\) and \(m_b=m_i(H-a_i)\).
Differentiating the moving endpoint and the discarded tails together
gives \(m_b[3(m_a+m_b)-2u_i]\), weighted by \(n_i\).
This is nonpositive. For each pair, the replay bounds \(L(a_i-a_j)\)
by the maximum of its upper endpoints at \(-\delta,0,\delta\) plus
the absolute radial first moment times \(\delta/2\). It bounds
\(L(H-a_i-a_j)\) at its smallest possible offset \(37/16-2\delta\).
The sum of these two bounds, times three, is smaller than
\(2b_{ij}/(2\pi)\) for every pair.

Reflection within the accessible interval symmetrizes the interior width
derivative. For each ordered triple, its integrand after division by
\(\pi^2 n_{\rm tot}^3\) is \(6[L'_{ij}(s)L_{ik}(t)+L_{ij}(s)L'_{ik}(t)]\)
times the composition weight, where \(s+t=H-a_j-a_k\). If one offset is
below \(r_+\) and that field grows, its logarithmic slope is less than
\(5/4\). For \(-\delta\le s\le0\), this uses
\(L'(s)\le L'(0)\) inside the hard core and the lower bound on \(L(s)\).
The other offset is at least \(37/16-2\delta-r_+\). On that tail the
Yukawa numerator satisfies \(Y'\le-\lambda Y\), with \(\lambda=3/2\).
The signed, slow-exponential-factored expression
\[
 (\kappa_s-\lambda)A_s+
   (\kappa_f-\lambda)A_f e^{-(\kappa_f-\kappa_s)(r-d_{ij})}
\]
is positive at the smallest tail offset and increases thereafter.
Here \(A_s>0>A_f\) are the two numerator amplitudes and \(d_{ij}\)
is contact. Thus \(w'= (r f(r))'\le e^{Y/r}Y'\le-\lambda w\).
Using the inner value \(w(R^-)\) at the cutoff, integration by parts gives
\[
 \lambda L(t)\le -\int_t^R(r-t)w'(r)\,dr
 =-L'(t)-(R-t)w(R^-)\le -L'(t).
\]
The tail decrease dominates any near-wall increase. If both offsets are
in the positive shell, both slopes are nonpositive. The zero extension of
\(L\) has zero derivative outside its support.

To give the negative interior derivative a quantitative bound, keep the
same central panels as for the positivity proof. On \([z_0,z_1]\) over a
width interval \([H_0,H_1]\), replace \(L_{ij}\) and \(-L'_{ij}\) by their
lower values at \(z_1\), and \(L_{ik}\) and \(-L'_{ik}\) by their lower
values at \(H_1-z_0\). Both the missing field and the positive radial
tail mass \(-L'\) decrease on these panels.

Only a negative Mayer triangle can make the direct correction increase
with width. An increase of \(h\) reduces its clipping length by at most
\(h\mathbf 1_{D>H}\). For \(d=H_0-2\delta\) and a candidate clipping bond
of radius \(r>d\), the angular probability of clipping is at most
\((r-d)/r\). Using the same two negative-bond balls as above gives an
upper bound on the normalized direct increase per unit width,
\[
 16r_+^3 S(d)S(d-r_+)
 \left[\frac{d}{(2\kappa)^2}+\frac{2}{(2\kappa)^3}\right].
\]
Here the last factor integrates \(r(r-d)e^{-2\kappa(r-d)}\) from \(d\)
to infinity. The differential bound also follows by taking the limit of
the clipping-increment bound. The direct integral is Lipschitz in \(H\)
because the clipping factor is Lipschitz and all three bonds have
bounded support and bounded weights. This allows the slope bound to be
integrated across width intervals.

For every width interval, the chain decrease minus this direct increase
exceeds \(1.48\times10^{-4}\) per unit width in the normalization above.
The wide-slit result then gives strict decrease for the complete
interaction from \(H=2.3125\) until \(H=2R+2a_*\). The quadratic
correction decreases strictly until \(H=R+2a_*\) in the same width
range, since every pair that can clip has a positive Mayer weight
and the clipping length decreases pointwise.

### Composition crossover when the direct terms have decoupled

For all \(H\ge R+2\delta\), the complete slit cubic coefficient has
exactly one composition zero, still in \((0.140,0.142)\).
The directed overlap at \(H=R+2\delta\) bounds every composition
coefficient of the overlap at wider \(H\) by the monotonicity just
proved. Adding these upper bounds to twice the isolated-wall
intervals gives four uniform coefficient intervals with signs
\(+,-,-,-\). The directed values at \(x=0.140\) and \(0.142\)
still have opposite signs.

In this range the slit zero lies strictly above the isolated-wall
zero while the two walls interact at that composition. It decreases
with \(H\) until it reaches the isolated-wall zero at \(H=2R+2\delta\).
These comparisons follow
by evaluating the larger cubic polynomial at the zero of the
smaller one, using strict decrease in the nonnegative odds variable.
The uniform bracket and root comparison are also checked in Lean.

### Composition crossover before the direct terms decouple

For \(37/16\le H\le R+2\delta\), there is still exactly one
composition zero, in \((0.140,0.500)\). To bound the chain term
from above, extend each decreasing shell tail \(L_{ij}\) towards
the wall by a constant majorant on \([-\delta,r_+]\). The majorant
uses the largest sampled head value plus a Lipschitz margin from
the absolute radial moment. Integrating the product of the two
majorants at \(d=37/16-2\delta\) bounds the cross term. Dropping the
square in \(3m_i^2-2u_i m_i\) bounds the correction from the
discarded isolated tails by \(2\sum_i n_i u_i\int_{H-a_i}^\infty m_i(z)\,dz\)
before normalization.

For a positive direct triangle contribution at clipping radius
\(r\ge d>2r_+\), both other bonds must be positive and at least
one has radius \(\ge r/2\). Let
\(M_2=\max_{ij}\int_0^R r^2|f_{ij}(r)|\,dr\). Integrating the third
bond by \(4\pi M_2\), summing over the two choices of long partner
and the three clipping pairs, and averaging the pair clipping over
orientations gives the normalized bound per ordered species triple
\[
 24RM_2 S(d)S(d/2)\frac{2}{(3\kappa/2)^3}.
\]
The resulting outward upper bounds on the complete odds polynomial
coefficients are \(0.319,\ 0.529,\ -0.324,\ -0.638\). The complete
coefficient at \(x=0.140\) is positive by the isolated-wall bracket
and the positive slit correction. The upper bounds give a negative
value at \(x=1/2\). With \(c_0>0\) and \(c_2,c_3<0\), the quotient
\(P(t)/t=c_0/t+c_1+c_2t+c_3t^2\) decreases strictly for \(t>0\).
Lean checks uniqueness given those signs and the endpoint bracket.
For any two widths in \([37/16,2R+2\delta]\), the complete cubic
coefficient at the wider slit is negative at the narrower slit’s
zero. Since there is a single positive-odds zero and the coefficient is
positive at \(x=0.140\), the zero moves to lower CO₂ fraction.
This extends the strict root order across \(H=R+2\delta\).

### Directed composition intervals at representative widths

The uniform narrow-slit bracket can be tightened at specified widths.
For a candidate clipping bond of length \(r\), write \(q,s\) for the
other two bond lengths. After rotation, the six-dimensional positional
measure for this triangle is \(8\pi^2 rqs\,dr\,dq\,ds\). Multiplication
by \((r-d)^2/(2r)\), the direct factor \(1/2\) and the normalization
by \(\pi^2\) leaves \(2(r-d)^2qs\,dr\,dq\,ds\) per candidate pair.
Enlarging the triangle region to \(q+s\ge r>d=H-2\delta\) preserves
upper bounds on both the positive and the absolute negative groups.
The upper bound uses both positive partner weights for the first group
and the two choices of a negative partner for the second. Radial cells
have width \(1/64\); for cells \(i,j,k\) of \(r,q,s\), only
\(j+k+2\ge i\) can contribute. The replay bounds the separate Mayer
weights over each cell and integrates its radial powers exactly.

The chain correction is integrated directly over the overlap and
discarded tails with the existing directed midpoint rule. At
\(H=2.3125\) the tighter clipping bound per ordered triple is
\([-1.0100,4.8690]\times10^{-4}\) after normalization. Combining the
chain, clipping and two isolated-wall intervals gives the following
brackets for the unique root.

| \(H\) | CO₂ mole fraction |
| ---: | ---: |
| 2.3125 | \((0.2884,0.2909)\) |
| 2.5000 | \((0.2342,0.2362)\) |
| 3.0000 | \((0.1674,0.1690)\) |
| 4.0000 | \((0.1420,0.1436)\) |
| 5.0000 | \((0.1401,0.1416)\) |

Together with the width ordering, the first row sharpens the upper
bound for all \(H\ge37/16\) to \(x<0.2909\).

### The pure-CO₂ width zero

For pure CO₂, strict width decrease extends down to \(H=1.5\),
and the complete cubic coefficient has exactly one width zero on
\(H\ge1.5\), in \((1.5625,1.584)\).

Use \(L=L_{22}\), \(W=-L'\) and \(d=H-2\delta\). The directed radial
moment gives \(W(0)>0\). Since the Mayer function changes sign from
negative to positive once, \(W\) increases before the change and
then decreases to zero at \(R\). Consequently \(L\) decreases
throughout the accessible offsets and the minimum of \(W\) on a
panel is attained at an endpoint. In the pure slit \(u=2m_a\).
The chain boundary term becomes \(m_b(3m_b-m_a)\) and is nonpositive
by \(3L(d)\le L(0)\) for all verified widths.

The interior normalized chain derivative is
\(-12\int_0^d L(s)W(d-s)\,ds\). On each width interval
\([H_0,H_1]\), keep integration panels inside \([0,H_0-2\delta]\);
bound \(L\) at the right endpoint and \(W\) by the lower value at its
two extreme offsets. The clipping rise follows from the same radial
triangle cells as the pointwise enclosure. For each candidate
clipping bond, \((r-d)/r\) replaces the average clipping length,
leaving \(4(r-d)qs\,dr\,dq\,ds\) in the rise bound. For the positive
pointwise clipping group, two negative partner weights are now
included since \(d\) can fall below \(2r_+\). For the rise only the
two choices of one negative partner contribute.

The certified chain fall minus the rise cap exceeds \(0.59\) per
unit width on \([1.5,2.3125]\), in the same normalization.
The complete coefficient is positive at \(H=1.5625\) and negative
at \(H=1.584\). Continuity and the combined width ordering yield
the unique zero and fix the signs on both sides throughout
\(H\ge1.5\). After decoupling the coefficient stays at its
negative isolated-wall sum.

### Composition sign change down to \(H=1.5\)

Write the normalized complete cubic coefficient as
\[
 C(H,x)=\sum_{j=0}^3 c_j(H)x^j(1-x)^{3-j},
\]
where \(x\) is the CO₂ mole fraction. For \(1.5\le H\le37/16\),
each of the four coefficients \(c_j\) strictly decreases with width.
This extends the strict width ordering of \(C(H,x)\) for every
composition from \(H=1.5\) up to its complete decoupling.

For the thin-slit derivative bound, fix ordered labels \(i,j,k\).
Let \(f(z)=L_{ij}(z-a_j)\), \(g(z)=L_{ik}(z-a_k)\),
\(v=H-a_i\), and \(B_{ij}=b_{ij}/(2\pi)\). The normalized chain
derivative before its composition weight is
\[
 12 f(v)g(a_i)+(12f(v)-8B_{ij})g(v)
 -12\int_{a_i}^{v} f(z)W_{ik}(H-z-a_k)\,dz ,
 \qquad W_{ik}=-L'_{ik}.
\]
The first term comes from the moving endpoint of the cross integral.
The term multiplying \(g(v)\) comes from the two discarded tails.
The assignments of the two labels still matter at the endpoint.

On a width interval \([H_0,H_1]\), subdivide
\([a_i,H_0-a_i]\) into panels of width at most \(1/64\).
Enclose \(L\) at the midpoint of its possible offsets and extend
that interval using its absolute first radial moment as a Lipschitz
constant. The enclosure can be intersected with nonnegative values.
The even field \(W\), considered on nonnegative offsets, increases
up to the Mayer sign change and then decreases, so its minimum over
an absolute-offset interval occurs at an endpoint. Interval
multiplication gives a lower sum for the integral. The remaining
axial interval has length between zero and \(H_1-H_0\), so its
lower bound uses the full width times the minimum of zero and its
integrand lower bound. Add the radial triangle rise cap to the
chain derivative upper bound. On every width interval the four
complete normalized coefficients decrease by more than
\(0.14,\ 0.65,\ 0.99,\ 0.49\) per unit width, respectively.

Let \(H_c\) be the pure-CO₂ zero in \((1.5625,1.584)\).
The bounds at \(37/16\) make \(c_0,c_1\) positive throughout
\([1.5,37/16]\). The bound on \(c_2(1.584)\), together with the
coefficient ordering, makes \(c_2\) positive up to \(H_c\).
These signs and the pure-CO₂ sign give the complete composition
classification.

- For \(1.5\le H<H_c\), \(C(H,x)>0\) at every composition.
- At \(H=H_c\), the sole zero is \(x=1\).
- For \(H>H_c\), there is exactly one zero \(x_*(H)\in(0,1)\).
  The cubic coefficient is positive below it and negative above
  it. The zero moves strictly towards lower CO₂ fraction up to
  \(2R+2\delta\), then stays at the isolated-wall value \(x_\infty\).

For \(H_c<H\le37/16\), set \(s=(1-x)/x\). The polynomial with
the same sign as \(C\) at \(0<x<1\) is
\(c_3+c_2s+c_1s^2+c_0s^3\). Dividing by \(s>0\) gives a strictly
increasing function since \(c_3<0,\ c_1>0,\ c_0>0\).
The endpoint signs give existence and this monotonicity gives
uniqueness. Lean checks the composition criterion. Strict decrease
with width compares the coefficient at any previous zero and
joins this curve to the already bracketed wider-slit curve.

The curve reaches \(x=1\) continuously at \(H_c\). For the direct
term, every clearance level above \(2\delta\) lies in a finite union
of affine hyperplanes in the relative coordinates, and the clipping
integrand has bounded support. Differentiating the integral gives a
continuous derivative by dominated convergence. The chain fields
\(L\) are continuously differentiable. Since \(c_2(H_c)>0\), the
implicit root in reverse odds satisfies
\[
  1-x_*(H)
    =-\frac{c'_3(H_c)}{c_2(H_c)}(H-H_c)+o(H-H_c)
    \qquad(H\downarrow H_c).
\]

For a fixed \(x>x_\infty\) there is one width zero. At \(x=x_\infty\),
the coefficient is positive before complete decoupling and zero
thereafter. For \(x<x_\infty\), it is positive at every width
\(H\ge1.5\). The following enclosures locate representative
width zeros in the fixed-composition formulation.

| CO₂ mole fraction | Width zero |
| ---: | ---: |
| 1.00 | \((1.5625,1.584)\) |
| 0.75 | \((1.703125,1.734375)\) |
| 0.50 | \((1.937500,1.953125)\) |
| 0.25 | \((2.3125,2.5000)\) |
| 0.15 | \((3.0000,4.0000)\) |

~~~sh
OPENBLAS_NUM_THREADS=1 python3 tools/certify_wall_slit_overlap.py
~~~
