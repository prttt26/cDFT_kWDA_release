# Full Mayer third-virial correction for staggered CH₄/CO₂ wall planes

At the physical exclusion-plane separation of the archived binary
two-Yukawa model, the full direct cubic adsorption ratio \(\Gamma_3/(-A)\)
lies in **\([0.7499860,0.7499991]\)** at equal reservoir fractions.
It is strictly below \(3/4\) for CO₂ mole fractions in \([0.442,1)\).
The pure endpoints give exactly \(3/4\). The enclosure for the
CH₄, CH₄, CO₂ triplet straddles zero here. A
[higher-order finite-offset bound](wall-third-virial-crossing.md)
locates the unique crossing in the CH₄-rich region.

All values use the exact archived binary64 pair parameters,
\(T^*=2.11587838\), cutoff 5 and plane separation of about \(0.00875773\).
The Mayer function is \(-1\) below contact, \(\exp[-\beta u]-1\)
between contact and cutoff, and zero beyond cutoff.
[Model and input provenance](wall-third-virial-tail.md)

| Triplet | \(A/\pi^2\) | \(D/\pi^2\) in units of \(10^{-6}\) |
| --- | ---: | ---: |
| CH₄, CH₄, CH₄ | \([-0.111660,-0.111445]\) | \(0\) |
| CH₄, CH₄, CO₂ | \([-0.131092,-0.130812]\) | \([-0.755,1.403]\) |
| CH₄, CO₂, CO₂ | \([-0.149590,-0.149203]\) | \([-4.385,-1.772]\) |
| CO₂, CO₂, CO₂ | \([-0.152937,-0.152376]\) | \(0\) |

Here \(D=\Gamma_3+3A/4\). The table is per labelled triplet before
density weighting. The equimolar mixture gives
\(D/(\pi^2\rho_{\mathrm{tot}}^3)
\in[-1.927\times10^{-6},-1.385\times10^{-7}]\).

## Full triangle and finite displacement

The [weighted midpoint and angular primitive rules](wall-third-virial-sign.md)
enclose \(A\) and \(J=P(0)-V/3\) directly for the full triangle.
The radial width is at most \(1/800\), with panels split at contact.
The angular average uses 1024 midpoints and the squared-distance
primitive retains spacing \(1/512\) with contact inserted. The bound
of \(2^{-35}\) for each primitive evaluation is unchanged. With unit
roundoff \(2^{-53}\), the extra rounding in the angular average
of primitive values of magnitude at most 2 is below \(2^{-41}\).
The combined factor and final sum retain their respective debits
of \(2^{-28}\) and \(2^{-20}\).

For signed displacement \(\delta\), the
[reflection estimate](wall-third-virial-tail.md#a-cubic-remainder-bound)
applied to the single full product gives
\[
 \left|\frac{D-\delta J/4}{\pi^2}\right|
 \le \frac{|\delta|^3}{3}
 M(f_c)\,Q(f_c)\,\|f_a\|_\infty .
\]
The panel enclosure of \(M(f_c)=\int r|f_c(r)|\,dr\) includes the
hard-core moment. The enclosure of \(Q(f_c)=\int r^2|df_c|(r)\)
includes both contact and cutoff jumps. This gives remainders
below \(7.271\times10^{-7}\) and \(8.265\times10^{-7}\) for
CH₄, CH₄, CO₂ and CH₄, CO₂, CO₂ respectively, with positive and
negative \(\delta\) respectively.

## Composition sign

With \(x=x_{\rm CO2}\), let \(d_1,d_2\) be the two mixed
triplet values of \(D/\pi^2\) in table order. The total normalized
displacement correction is
\[
 \frac{D}{\pi^2\rho_{\mathrm{tot}}^3}
 =3x(1-x)\{(1-x)d_1+xd_2\}.
\]
The upper endpoints in the exact archive give a decreasing
affine upper bound with zero below \(0.442\). All four booking
intervals are negative. The nonnegative composition weights
therefore give \(A<0\), and
\(\Gamma_3/(-A)=3/4+D/(-A)\) shifts downward in the certified range.
The sign interval applies at fixed pair parameters as \(x\) varies.

[Lean](../cDFT_Lean/CDFT/WdaWallThirdVirialFull.lean) proves the
composition factorization and derives the \(0.442\) threshold
from the rounded upper bounds.
[SymPy](../sympy/wall_third_virial_full.py) checks the identities,
rounding allowance and rational interval assembly in the
[archive](../tools/data/wall_third_virial_full.json).

~~~sh
OPENBLAS_NUM_THREADS=1 python3 tools/certify_wall_third_virial_full.py \
    --output /tmp/wall-third-virial-full.json
cmp /tmp/wall-third-virial-full.json tools/data/wall_third_virial_full.json
~~~
