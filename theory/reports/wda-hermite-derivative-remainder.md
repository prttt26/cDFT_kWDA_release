# Derivative errors of the FMSA Hermite tail table

For the binary CH₄/CO₂ two-Yukawa energy route, the compiled 17-node
Hermite table had sampled third-partial errors below `8.61e-7`, and the
65-node table reached about `5.80e-5`. At one common query in the CO₂-rich
box, the exact 65-node interpolant's error is much smaller than the
compiled table's error. The two errors have separate bounds.

## Exact interpolation on a cell

Let `H_{e,j}(t)` be the degree-seven cardinal polynomial for endpoint
`e∈{0,1}` and derivative index `j=0…3`. On a cell of width `h`,
a derivative of order `a` reads a stored `j`-th derivative with weight
`h^(j−a) H_{e,j}^(a)(t)`. These are the weights in the engine's
`ad::HermiteTable`. The exact basis reproduces degree seven and matches
all four endpoint derivatives. The tensor interpolant reproduces this
degree in each axis, including the quadratic mean field.

Subtract the degree-seven Taylor polynomial at the query. Its order
`a≤3` derivative agrees with the original function there. The remaining
node data obey
`|r_{e,j}| ≤ M₈ h^(8−j)|e−t|^(8−j)/(8−j)!`, with `M₈` a bound on the
eighth derivative on the cell. Summing the error with the absolute
weights and bounding the resulting polynomials on 32 Bernstein
subintervals gives the following upper bounds on `Rₐ` in
`|(f−Hf)^(a)| ≤ Rₐ h^(8−a) M₈`. The value bound also follows from the
usual repeated-node remainder and `t⁴(1−t)⁴≤1/256`.

| Order | `Rₐ` upper bound |
|---:|---:|
| 0 | `9.689e-8` |
| 1 | `3.231e-5` |
| 2 | `3.766e-4` |
| 3 | `5.384e-3` |

For two axes, let `M_{p,q}` bound the corresponding mixed partial on the
entire cell and `A_{a,j}=sup_t Σ_e |H_{e,j}^(a)(t)|`. Expanding
`I−H₀H₁=(I−H₀)+H₀(I−H₁)` gives the bound for `∂₀^a ∂₁^b(f−H₀H₁f)`

```text
R_a h0^(8−a) M_(8,b) + R_b h1^(8−b) Σ_(j=0)^3 A_(a,j) h0^(j−a) M_(j,8).
```

The other split swaps the axes. The smaller of the two bounds applies.
This is a whole-cell estimate when the listed source-derivative bounds
are available. The same absolute-weight calculation propagates
finite nodal precision. Along a narrow axis a value error can enter a
third derivative with a factor proportional to `h⁻³`. Dividing both
interval lengths by four can increase that factor by 64.
[SymPy basis and bounds](../research_notes/fewda-slit/check_hermite_remainder.py) · [Lean error transfer](../research_notes/fewda-slit/HermiteWeightedRemainder.lean)

## Interval comparison at in-box queries

The capture calls the unchanged FMSA adapter with `incore=2yk`, the
native diameters, and the default table geometry at five reservoirs
`(0.2,0.2)`, `(0.36,0.04)`, `(0.04,0.36)`, `(0.7625,0.2875)`,
and `(0.2875,0.7625)`. The Hermite implementation is the one merged
at engine `3feeed447`. The reference intervals enclose derivatives of
the direct outcore energy with the same frozen binary64 model
parameters. Reported errors are absolute and maximized over all five boxes
and derivative components of the specified total order.

| Nodes per axis and sample geometry | Value | First | Second | Third |
|---|---:|---:|---:|---:|
| 17, center and four quarter points of every cell, 6400 queries | `7.27e-13` | `1.93e-11` | `2.70e-9` | `8.61e-7` |
| 65, center of every cell, 20480 queries | `8.13e-13` | `1.06e-11` | `2.16e-9` | `5.797e-5` |

For the narrow CH₄ axis of the `(0.04,0.36)` box, query both tables at
`(0.04319352987724604,0.9315132952772118)` and read `∂₀³f`. On the
same query, the compiled errors are about `6.44e-7` and `5.797e-5` for
17 and 65 nodes. The 65-node exact-interpolant error is below
`2.68e-6`, using wider interval arithmetic on the four exact corner
jets and rational Hermite weights. Even with both bounds rounded
outward, the compiled and exact interpolant differ by more than
`5.52e-5` there. This checks finite-precision error in the compiled
table as a whole, including preparation and evaluation of node data.

The sample bounds cover the listed interior queries. A certified
supremum on the actual nonuniform weighted-density domain still needs
enclosures of the source derivatives and the implementation error
across its cells. In particular the reservoir checks of chemical
potentials and pressure give a different accuracy test.
[Sample replay and common query](../research_notes/fewda-slit/check_engine_hermite_samples.py)

## Attribution to the node value and a precision experiment

A scratch copy of the pinned adapter emits binary64 densities and jets
at the point of node construction, before and after subtracting the
mean field. Its sampled output agrees byte for byte with the
uninstrumented adapter at the six trace queries. The trace evaluates
each set of jets with exact rational Hermite weights. It compares the
ideal grid with the coordinates actually passed to the source, the
interval direct jets with the stored binary64 data, and the exact
interpolant of that data with the compiled result. To identify the
rounding from mean-field subtraction and storage, it restores the
exact quadratic jet at the actual node coordinates. The nominal
quadratic interpolant has zero third derivative. The linked Lean
theorem gives the error split after this restoration.
[Lean error split](../research_notes/fewda-slit/HermiteWeightedRemainder.lean)

At the common CO₂-rich 65-node witness, the signed contributions to
`∂₀³ f` are as follows. Independent interval enclosures allow for
cancellation between the terms.

| Contribution | Signed amount or enclosing interval |
|---|---:|
| Ideal Hermite approximation | `[-2.677e-6, 2.661e-6]` |
| Node-coordinate rounding in the source | `[-5.113e-6, 5.359e-6]` |
| Rounding of the direct source at the realized nodes | `[6.027e-5, 6.541e-5]` |
| Mean-field subtraction and storage | about `-4.260e-6` |
| Mean-field node-coordinate rounding | about `-1.672e-7` |
| Compiled polynomial evaluation with stored data | about `-5.594e-7` |
| Total | about `5.797e-5` |

The source value slot alone contributes between `6.005e-5` and
`6.490e-5` before the subtraction. The coefficients of this slot
carry the narrow-axis `h⁻³` amplification. The `(0.36,0.04)` table has
the same sensitivity in the opposite axis at its 65-node witness.

The experimental adapter computes just the node value and its
mean-field subtraction in extended precision, then stores the result
in the existing binary64 slot. The other node derivatives, table
geometry, and interpolation evaluator retain their original behavior.
Replaying the same in-box samples gives the following maximum
absolute third-partial errors.

| Samples | Original upper bound | Extended value upper bound |
|---|---:|---:|
| 17 nodes, 6400 queries | `8.61e-7` | `2.57e-7` |
| 65 nodes, 20480 queries | `5.797e-5` | `3.452e-6` |

The common CO₂-rich witness drops to `2.073e-7`, about 280 times
smaller. The values are evidence from the listed interior queries.
Individual errors can move in either direction, as in the balanced
17-node witness, and the default engine has retained its original
arithmetic. [Arithmetic replay](../research_notes/fewda-slit/check_hermite_arithmetic.py)

## Fourth derivatives at a kWDAfe Hermite face

The route-channel Hessian in engine snapshot `e492bcff1` uses a derivative of $f_E'''$. The tensor Hermite table matches derivatives through order three in the normal coordinate at an interior face. The polynomial difference across a single face $s_a=c$ is divisible by $(s_a-c)^4$. Any total-order-four derivative containing a tangential derivative therefore has the same trace on both sides. The pure normal derivative $f_{aaaa}$ can jump.

In the route energy $f(s)+\frac12\nabla f(s)\cdot(u_0+u_S)+\frac12 u_0^\top\nabla^2 f(s)u_S$, the jump of the second directional derivative at that cell is
$$
\tfrac12 u_{0a}u_{Sa}\,[f_{aaaa}]\,(\delta s_a)^2.
$$
This gives a term in the full Hessian through the smoothing pullback. It vanishes at uniform density because $u_0=u_S=0$. For a single crossed cell with a nonzero term, the two one-sided curvatures differ even though the gradient is continuous. SymPy checks the factor and Lean checks the conditions for its vanishing.

The engine's `piece_difference` chooses the one-sided third-derivative secant with smaller Euclidean norm when the two secants disagree by more than its threshold. This can select the secant that crosses the face. If the active-side slope $m$ exceeds the other side's positive slope $n$, and the distance to the face is $\theta$ times the differencing step, the crossing secant is $\theta m+(1-\theta)n<m$. The native probe extracts the current engine's function and uses the current `ad::HermiteTable` on an exactly representable fixture $f=c_\pm(s_1-1/2)^4(1+s_2)$. At $s_2=0.3125$, $c_\pm=3,1$ in either mirrored order, and $\theta$ near $1/4$, the selected slope is approximately 47.25 on either side while the active polynomial gives 94.5. Evaluating the normal fourth derivative directly from the public Hermite basis on the selected cell reproduces 94.5 within $2\times10^{-10}$.

For the actual $(0.04,0.36)$ FMSA table from the previous replay, the narrow CH₄ axis is scanned at a fixed 85% of the CO₂ axis. Each sample is about a quarter of the differencing step from an interior knot. Two sets of five interior evaluations reconstruct the active quartic $f_{111}$ along the CH₄ axis and give two estimates of its derivative. The Hermite evaluator and the FMSA adapter's executable source agree between the earlier capture and `e492bcff1`.

| Nodes per axis | CH₄ spacing | Largest difference from the primary active-piece estimate | Native stencil and two active-piece estimates at that query |
| ---: | ---: | ---: | --- |
| 17 | 0.00651978 | $8.82\times10^{-4}$ | $136.327037$ centred, $136.327918$ and $136.327726$ |
| 65 | 0.00162994 | $0.214$ | $136.306396$ centred, $136.092863$ and $136.143799$ |

The numbers are stencil and polynomial reconstructions from binary64 table outputs. They measure a local fourth-derivative effect. Its contribution to a solver action depends on the two route factors and the smoothed direction in the jump formula. Computing the fourth partial on the selected polynomial gives an in-piece derivative. At an exact face the two traces can still differ.

The same queries were then replayed from the actual stored binary64 node data. The reference treats the stored nodes, query coordinates and engine spacings as exact rational numbers and differentiates the active Hermite polynomial. The capture and stock programs returned byte-identical query output. The largest discrepancy on both grids occurs at $s_1=0.0521595287130481$, just inside the left face of the cell.

| Nodes per axis | Stock stencil | Active stored-table $f_{1111}$ | Largest absolute error in scan | Largest face jump in scan |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 136.327036762 | 136.327672086 | $6.35\times10^{-4}$ | $1.57\times10^{-3}$ |
| 65 | 136.306395826 | 136.143284830 | 0.163111 | 0.430005 |

[Exact rational replay from stored data](../research_notes/fewda-slit/check_kwdafe_stored_fourth.py)

## Fourth derivatives after computing the node value in extended precision

The kWDA branch `27e113620` computes the Hermite node value and mean-field subtraction in `long double` before storing the result in binary64. Its derivative slots still come from the original Jet. The traced branch produced byte-identical query output to the earlier scratch implementation. At the same CO₂-rich queries, an outward-rounded fourth-order Jet encloses $f_{1111}$ of the frozen FMSA source. The table gives approximate maximum absolute errors over each set of samples.

| Nodes and evaluator | Maximum difference from direct FMSA, 17 nodes | 65 nodes |
| --- | ---: | ---: |
| Stock nodes, analytic stored polynomial | $1.726\times10^{-3}$ | 0.37420 |
| Stock nodes, native stencil | $2.350\times10^{-3}$ | 0.32746 |
| Extended value nodes, analytic stored polynomial | $7.640\times10^{-5}$ | 0.007218 |
| Extended value nodes, native stencil | $9.659\times10^{-4}$ | 0.064406 |

The maximum fourth-derivative face jump on the 65-node table drops from 0.430005 to 0.00888305. With the extended value nodes, the largest stencil discrepancy from the active piece moves just to the left of the first interior knot. At $s_1=0.00162990377505657$, the native stencil gives 119.834333077 and the active polynomial gives 119.770093523. Computing the three samples of the third partials as rationals and rounding once before feeding them to the same native stencil yields 119.770038983. The discrepancy drops from 0.064240 to $5.46\times10^{-5}$, isolating the rounding amplified by differencing the third-derivative evaluations.

Direct contraction of the existing expanded basis in binary64 can still misread the analytic stored polynomial by 0.0352744 on the 65-node table with extended value nodes. The factored $(1-t)^4$ basis, reflection for the right endpoint and `long double` weights and accumulation reduce the largest sampled error to $1.79\times10^{-5}$. The corresponding 17-node errors are $8.33\times10^{-5}$ and $6.57\times10^{-8}$. This replay covers the local pure fourth partial along the narrow CH₄ axis.

### Remove a cubic before evaluating the fourth derivative

Fix one transverse node and derivative slot. Let $a_j,b_j$ be the four normal jets at the nearer and opposite endpoints, $d=\pm h$ the signed distance between them, and $u\in[0,1/2]$ the fractional distance from the nearer endpoint. The cubic based at the nearer endpoint has zero fourth derivative and the Hermite basis reproduces it exactly. Subtracting that cubic leaves zero data at the nearer endpoint and residuals
$$
R_j=(b_j-a_j)-\sum_{m=j+1}^3 a_m\frac{d^{m-j}}{(m-j)!}
$$
at the opposite endpoint. The fourth derivative of this column is $h^{-4}\sum_{j=0}^3 H_{1,j}^{(4)}(u)d^jR_j$. The transverse weights then combine the columns. The fourth derivative has even parity under reflection, and the signed powers of $d$ carry the orientation of the lower-order jets. Lean proves the identity in the unit coordinate, and SymPy checks the explicit Horner coefficients and both orientations.

The binary64 probe uses FMA to subtract the linear Taylor increments before subtracting the smaller higher-order terms. The direct expression avoids the cancellation between two full value slots weighted by $h^{-4}$. It evaluates the same stored polynomial as the original Hermite basis. This concerns arithmetic in the evaluator. The error in the stored input data and the difference between the two traces at an interior face are inherited from the table.

The table gives the maximum sampled arithmetic error against the rational stored-table derivative with `27e113620` extended value nodes. The additional CH₄-rich reservoir $(0.36,0.04)$ scans the narrow CO₂ axis on both sides of each internal knot, fixing the transverse coordinate at 85% of the span.

| Reservoir and normal axis | Nodes per axis | Expanded basis, binary64 | Factored basis, `long double` | Cubic removed, binary64 |
| --- | ---: | ---: | ---: | ---: |
| $(0.04,0.36)$, CH₄ | 17 | $8.33\times10^{-5}$ | $6.57\times10^{-8}$ | $8.95\times10^{-9}$ |
| $(0.04,0.36)$, CH₄ | 65 | 0.0352744 | $1.79\times10^{-5}$ | $1.89\times10^{-7}$ |
| $(0.36,0.04)$, CO₂ | 17 | $2.43\times10^{-5}$ | $2.13\times10^{-8}$ | $1.25\times10^{-8}$ |
| $(0.36,0.04)$, CO₂ | 65 | 0.0064840 | $5.32\times10^{-6}$ | $1.78\times10^{-7}$ |

For the CH₄-rich 65-node table with extended value nodes, the analytic stored polynomial differs from the direct FMSA interval by at most 0.003842 on the sampled CO₂ axis. The stock stencil on those nodes reaches 0.053364.

### Apply the same identity to mixed partials

Below order four, add back the analytic derivative of the cubic at the query after contracting the opposite-endpoint residuals. Applying this linear identity to each tensor axis gives all five independent binary fourth derivatives. The prototype contracts the larger derivative order first. SymPy checks orders 0 through 4 in both orientations, and Lean proves the residual identity given cubic reproduction. [Binary tensor probe](../research_notes/fewda-slit/probe_kwdafe_fourth_tensor.cpp)

The engine `fourth` API was captured in the kWDA working tree based on `5169eeaa1`, using header blob `c0547bb969dc64b98401c2cafd3e3fcafcc9d73b`. The captured version already uses cubic removal for the pure fourth terms. All 16 tensor positions were bitwise symmetric under permutations on 412 queries from the two extended-value tables. Each 65-node grid had 126 near-face and 25 additional queries. The table compares maximum absolute arithmetic errors of the three mixed terms with the same rational stored polynomial.

| Reservoir | Partial | Engine `fourth` | Cubic removal on both axes | Stored polynomial vs FMSA |
| --- | --- | ---: | ---: | ---: |
| $(0.04,0.36)$ | $\partial_1^3\partial_2$ | $6.99\times10^{-5}$ | $2.67\times10^{-10}$ | $9.39\times10^{-5}$ |
| | $\partial_1^2\partial_2^2$ | $8.45\times10^{-6}$ | $6.83\times10^{-11}$ | $2.54\times10^{-6}$ |
| | $\partial_1\partial_2^3$ | $2.62\times10^{-6}$ | $1.03\times10^{-9}$ | $7.77\times10^{-7}$ |
| $(0.36,0.04)$ | $\partial_1^3\partial_2$ | $1.54\times10^{-6}$ | $1.46\times10^{-9}$ | $2.14\times10^{-7}$ |
| | $\partial_1^2\partial_2^2$ | $1.83\times10^{-6}$ | $3.54\times10^{-9}$ | $7.25\times10^{-7}$ |
| | $\partial_1\partial_2^3$ | $2.44\times10^{-5}$ | $3.81\times10^{-10}$ | $2.32\times10^{-5}$ |

The prototype covers the mixed terms on the same cell selected by the engine. The last column uses the direct outward FMSA intervals, rounded for display.

## Pure-fluid Hessian action inside the table box

The pure-fluid kWDAfe path differences the third partials of $f_E-f_K$ along coordinate axes using step $10^{-4}\max(|s|,10^{-3})$. `refree_delta` checks the table box for those calls. The public `hessian_vector` entry point was tested on periodic 64-cell profiles using a Hermite table with bounds $[0,0.95492965855]$. All three profiles passed `in_domain`, had smoothed values inside the table box and returned finite energy and gradient.

| Smoothed density range | Peak FMT packing fraction | Stock HVP | Relative HVP error vs gradient differences with inward stencil |
| --- | ---: | --- | ---: |
| $[4.34,5.66]\times10^{-8}$ | $2.96\times10^{-8}$ | Lower probe refused | $7.31\times10^{-10}$ |
| $[0.16685,0.19315]$ | 0.10113 | Succeeds | $1.05\times10^{-9}$ |
| $[0.95488518,0.95489774]$ | 0.49998 | Upper probe refused | $2.09\times10^{-10}$ |

The scratch variant switches to an inward signed step $h$ only when a stock probe would leave the outer box. For the third-derivative tensor $T$ it uses
$$
\frac{4[T(s+h e_a)-T(s)]-[T(s+2h e_a)-T(s)]}{2h}.
$$
This is second-order when all three points lie in one smooth piece. The step is fixed by the state and the table box, which preserves linearity in the search direction. Lean checks the box inclusion of both probes and exactness on quadratics. The full HVP also passes a paired symmetry check with maximum absolute defect $7.55\times10^{-15}$. The numbers measure the full HVP, which at the dilute end is dominated by the ideal term. The scratch variant isolates the outer-box refusal. Inside the table the active Hermite polynomial still supplies the appropriate in-piece fourth derivative, and the pure-fluid $f_K$ term needs its own derivative or a valid stencil.

The same kWDA working tree's new finite-difference fallback initially kept $|h|=\epsilon$ on the inward branch. Only the first probe was checked indirectly by testing the original pair. A strict-box callback reproduces a second-probe refusal at $s=5\times10^{-8}$, $[0,2\times10^{-7}]$, $\epsilon=10^{-7}$. The first inward point is $1.5\times10^{-7}$ and the second is $2.5\times10^{-7}$. The mirrored witness fails on the lower side. If the longer inward room is $r>0$, choosing that side with $|h|\le r/2$ keeps both probes inside in real arithmetic. Taking $\min(\epsilon,r/4)$ also leaves slack for floating-point updates. The scratch fix passes the two witnesses, a narrow box with both original probes outside, and an ordinary wide box. These tests exercise the strict callback when the exact fourth-derivative API is unavailable. [Fallback probe](../research_notes/fewda-slit/probe_kwdafe_box_stencil.cpp)

## Analytic and fallback HVP on binary periodic fields

The [binary field probe](../research_notes/fewda-slit/probe_kwdafe_binary_field_hvp.cpp) toggles the fourth-derivative virtual method behind a single `Functional` object. Both paths use the same energy, gradient, nodes, profile and convolved fields. It uses 64 planar periodic cells, spacing 0.125, the two enriched reservoirs and each of 17 and 65 Hermite nodes per axis. The narrow-axis smoothed density is placed a quarter of the old differencing step from the middle knot at cell zero. Peak FMT packing is below 0.411 in all four runs.

The switched Hessian action is checked by reconstructing its difference independently. If $\Delta T_4$ is the analytic fourth tensor minus the symmetrized stencil tensor, then the route channel contributes
$$
(\Delta H)v=W^*\left[\tfrac12\sum_{i,j,l}(\Delta T_4)_{aijl}(\rho-s)_i(S\rho-s)_j(Wv)_l\right]_a .
$$
Here the model callback captures the engine's exact smoothed coordinates, and an independent planar sphere convolution supplies the tangent and adjoint. At each cell the probe compares the local fourth tensors and groups each binary permutation class by multiplicity. It also differences the full gradient with steps that keep every smoothed query inside its original Hermite cell. Timing alternates the methods over nine blocks of ten calls, in one process with the same resident tables.

The Release build used the kWDA snapshot with header blob `98fc82a7c77ee7aef04a809917d1d006b47ce32f` and `functional.cpp` blob `d894b7d0bb96543ff44521e345e36ae2a41cc858`. The maximum error in reconstructing the signed A/B action was $1.83\times10^{-15}$. The table reports maximum absolute field norms and the best of the three tested gradient differences for each path.

| Reservoir | Nodes | HVP path difference | Analytic vs gradient difference | Fallback vs gradient difference | Median analytic / fallback time |
| --- | ---: | ---: | ---: | ---: | ---: |
| $(0.04,0.36)$ | 17 | $2.68\times10^{-9}$ | $3.93\times10^{-8}$ | $4.13\times10^{-8}$ | 6.62 / 6.95 ms |
| $(0.36,0.04)$ | 17 | $4.95\times10^{-9}$ | $7.75\times10^{-8}$ | $7.91\times10^{-8}$ | 6.58 / 7.90 ms |
| $(0.04,0.36)$ | 65 | $5.99\times10^{-7}$ | $4.98\times10^{-6}$ | $4.38\times10^{-6}$ | 7.12 / 7.19 ms |
| $(0.36,0.04)$ | 65 | $3.85\times10^{-7}$ | $5.46\times10^{-6}$ | $5.70\times10^{-6}$ | 8.98 / 9.40 ms |

For the 65-node profiles, the gradient-difference discrepancy exceeds the path difference and grows as the step decreases. The signed reconstruction resolves the path difference independently of that numerical gradient check. The observed runtime ratios were 0.83–0.99 for complete HVP calls on these planar profiles. Repeating the 412-query rational table check against this updated header gave a maximum mixed-partial evaluation error below $1.47\times10^{-9}$.

The narrow-box repair was also retested directly in the kWDA working tree's updated `box_difference`. It passed all four strict-callback cases. The probe covers the difference fallback outside the analytic HVP comparison, whose base points and fallback probes lie strictly inside the table.

## Newton–Krylov comparison

The same engine snapshot and virtual-method switch were used through the normal `solve` entry point. Both paths use the default CG inner solve, the same start and the same residual tolerance. The known-stationary periodic case places a fixed external field $-g_0(\rho_*)$ on the sinusoidal target, where $g_0$ is the gradient without that field. Its initial profile multiplies the target by a smooth factor in $[0.75,0.89]$. The hard slit uses two walls separated by eight reduced length units, with the engine's bulk initialization on the active cells. The 65-node runs also use a manufactured positive dilute axis with density near $5\times10^{-8}$. Its original central difference would probe below zero, which exercises the new one-sided fallback in the actual Newton solve.

All 40 solves reach their requested tolerance, $10^{-8}$ or $10^{-10}$. At each tolerance the analytic and fallback paths have identical outer Newton and total inner CG counts in each case, with zero backtracks. At $10^{-10}$ the counts are as follows.

| Reservoir | Nodes | Manufactured periodic | Hard slit | Manufactured dilute axis |
| --- | ---: | ---: | ---: | ---: |
| $(0.04,0.36)$ | 17 | 9 / 43 | 9 / 26 | — |
| $(0.36,0.04)$ | 17 | 10 / 49 | 7 / 17 | — |
| $(0.04,0.36)$ | 65 | 9 / 43 | 9 / 26 | 7 / 20 |
| $(0.36,0.04)$ | 65 | 10 / 49 | 7 / 17 | 8 / 20 |

In the manufactured periodic cases, 60–64 of 64 smoothed cells per species have different Hermite intervals at the initial and target profiles. At the tighter tolerance, the largest final residual is $9.40\times10^{-11}$ and the maximum difference from a known target is $1.24\times10^{-11}$. Over both tolerances the two paths' final profiles differ by at most $1.62\times10^{-12}$ in any cell. The results cover these planar cases and initial profiles.

## Three-dimensional Newton–Krylov comparison

The same mode switch exercises the native FFT backend on a periodic $10\times8\times12$ grid, with route shape $S_*$. The prescribed density varies in all three coordinates. A fixed external field makes it an exact discrete stationary point. The start multiplies the target by a spatial factor in $[0.77,0.91]$. The masked case excludes 200 of 960 CH₄ cells and 160 of 960 CO₂ cells. The active density remains positive and the smoothed input remains inside the Hermite box. The two reservoirs, 17 and 65 nodes, and thresholds $10^{-8}$ and $10^{-10}$ give 32 solves.

All 16 analytic/fallback pairs converge with identical outer and inner iteration counts, and all take full Newton steps. For the tighter tolerance, both node counts give the same counts shown below.

| Reservoir | Unmasked outer / inner | Masked outer / inner |
| --- | ---: | ---: |
| $(0.04,0.36)$ | 10 / 36 | 10 / 41 |
| $(0.36,0.04)$ | 9 / 21 | 9 / 30 |

The maximum difference between paired profiles is $1.43\times10^{-12}$. At the tighter tolerance, the maximum residual is $5.52\times10^{-11}$ and the maximum error from the prescribed target is $2.56\times10^{-11}$. At the eight starting fields, the two Hessian actions differ by at most $2.80\times10^{-8}$. Against center differences of the full gradient, the largest best-step errors are $1.89\times10^{-7}$ for the analytic path and $1.95\times10^{-7}$ for fallback.

### IRMOF-1 warm-start replay

Use the archived LJ pt21 $S_*$ calculation with CH₄/CO₂ at 313.15 K, reservoir densities $4.269286\times10^{-4}\ \mathrm{\AA^{-3}}$ each, 424 framework atoms, and a $52^3$ grid. The same equilibrium profile from the earlier 17-node Hermite run seeds both paths, multiplied by $1+4\times10^{-5}\cos[2\pi(i_x/52+2i_y/52-3i_z/52)+0.37a]$ for species index $a=0,1$. The warm-start perturbation leaves the mask unchanged. The input SHA-256 is `8fc71d5958dd41f6d4dbbc4d9a08f4517a5d57d5ee6670ebe2e76d18fd402cdc` and the unperturbed profile SHA-256 is `bd7db348a4fb985cadaf3771380de036b3b575ab510c5e1340a4ff3698c567f8`. The Hessian and Hermite files, FMSA adapter and `mof` source match candidate engine commit `5a546cb39` before the switch is inserted.

Using the `mof` CLI, both runs start at residual $2.269\times10^{-4}$ and converge to $2.29\times10^{-6}$ at a tolerance of $10^{-5}$. Each takes two Newton steps and six inner CG iterations with no backtracking or rescues. Each excludes 118,880 of 281,216 cell-species entries, and all 140,608 final smoothed queries are inside the table. The maximum final profile difference is $2.59\times10^{-14}\ \mathrm{\AA^{-3}}$. The grand potential agrees to the printed ten decimals. One run per method took 178.78 s and 189.78 s in Newton. This check covers the existing stable branch from a perturbed converged profile.

### IRMOF-1 continuation from the previous pressure point

Use the original pt20 archived profile from the LJ 65-node cubic sweep as the starting point for pt21. Its SHA-256 is `e44ac1442344cddfeb1f624b8aa86c1d73362b4ba3ac59b600d938e5e14f3263`. Both paths read that profile verbatim and use the same 17-node Hermite pt21 configuration, input file and `mof` binary as in the preceding test.

The 10 printed Newton trace rows agree, including the start residual $1.337\times10^{-1}$, forcing values, internal counts and backtracking counts. Each solve takes 10 Newton steps and 41 inner CG iterations with no backtracking or rescues. They converge at residual $4.20\times10^{-7}$, within the requested $10^{-5}$ threshold. The terminal masks are identical, and neither final table report contains any out-of-box cells. The terminal density difference is $1.79\times10^{-10}\ \mathrm{\AA^{-3}}$ in max norm, about $1.11\times10^{-9}$ relative to the analytic peak density. Both print the same grand potential to ten decimals. The runs took place concurrently with one thread per process. These data measure convergence and agreement for this pressure step on the archived branch.

## Curvature at an isolated Hermite face

Consider a fixed profile at which one smoothed entry $(W\rho)_{ka}$ touches an interior face and all other entries stay in their own cells. The table matches through order three. The difference of the two cell polynomials has a factor equal to the fourth power of the normal displacement, so only the pure normal fourth derivative can jump. On the active entries fix $D=\operatorname{diag}(\sqrt{\rho})$, which normalizes the ideal-gas Hessian. Write $H_-$ and $H_+$ for the two Hessian traces scaled on both sides by $D$. The route term gives
$$
H_+-H_-=d\,nn^\top,\qquad
n=DW^\top e_{ka},\qquad
d=\tfrac12(\rho-W\rho)_{ka}(S\rho-W\rho)_{ka}[f_{aaaa}] .
$$
If $H_-\succ0$ and $n\ne0$, solve $H_-y=n$ and set $c=n^\top y>0$. Then $H_+\succ0$ if and only if $1+dc>0$. For $q(v)=v^\top H_-v$, Cauchy–Schwarz gives $(n^\top v)^2\le c\,q(v)$. With $d<0$, the updated quadratic form is bounded below by $(1+dc)q(v)$. The direction $v=y$ gives exactly $c(1+dc)$ and witnesses the loss of positive definiteness at or below the threshold. For $d\ge0$ curvature can only increase. When both traces are positive definite, every convex combination of them is positive definite. Lean verifies the positivity implication and sharp threshold, and SymPy checks the underlying decomposition and witness.

On a 64-cell periodic CH₄/CO₂ field with $S_*$, construct one isolated middle-knot crossing on the narrow species axis of the actual Hermite tables. The nearest other query to a knot stays at least $1.92\times10^{-5}$ away. For each table, estimate the two normal fourth partials by quadratic extrapolation in that cell alone. At one fixed profile, feed each of these values in turn to the native Hessian assembly, replacing only the normal entry at that cell. Assemble the resulting scaled matrices by applying the engine Hessian to coordinate vectors. The independently integrated smoothing row gives $n$.

| Reservoir | Nodes | Minimum eigenvalue of $H_-$ | $c$ | $dc$ |
| --- | ---: | ---: | ---: | ---: |
| $(0.04,0.36)$ | 17 | 0.649180 | 0.00811241 | $-2.43\times10^{-11}$ |
| $(0.36,0.04)$ | 17 | 0.653927 | 0.00850604 | $-1.07\times10^{-11}$ |
| $(0.04,0.36)$ | 65 | 0.649180 | 0.00811241 | $-2.03\times10^{-9}$ |
| $(0.36,0.04)$ | 65 | 0.653927 | 0.00850604 | $+7.33\times10^{-10}$ |

The rank-one reconstruction matches the isolated matrix difference within $3.8\times10^{-16}$ per entry. Its largest entry is $6.28\times10^{-10}$ across the four cases. A deliberate replacement $dc=-0.999,-1,-1.001$ recovers positive, singular and indefinite matrices in the same fixture. Directly extrapolating the full raw Hessian from both sides gives a residual of up to $4.28\times10^{-10}$ from the isolated jump, larger than the signal in three cases. The scalar criterion exposes the relevant curvature scale without relying on that subtraction. The measured margins are numerical results for the chosen isolated faces. Fold stability, multiple simultaneous joins and all other profiles require separate premises.

## Simultaneous Hermite faces

At a two-axis knot, let $f_{ij}$ be the four local cell polynomials. The rectangle difference $f_{11}-f_{10}-f_{01}+f_{00}$ is divisible by both normal displacements raised to the fourth power. Each divisibility follows from matching across that axis. Since the normal coordinates are independent, the difference is divisible by their product. Thus at total order four the pure normal jump along either axis has the same trace on either side of the other axis. Across several smoothed entries, the Hessian trace is the sum of the individual rank-one changes,
$$
H_J=H_0+\sum_{j\in J} d_j n_j n_j^\top .
$$
Here $H_0$ is the trace with all left choices, $J$ lists the right choices and each $d_j,n_j$ has the same definition as for a single face.

Suppose $H_0\succ0$. Form $U$ with columns $\sqrt{-d_j}\,n_j$ for the negative jumps. For every $J$, $H_J\succeq H_0-UU^\top$. Completing the square in the block form with diagonal blocks $H_0$ and $I$ shows that $H_0-UU^\top\succ0$ exactly when $I-U^\top H_0^{-1}U\succ0$. Equivalently,
$$
\lambda_{\max}(U^\top H_0^{-1}U)<1 .
$$
Lean verifies the lower bound for arbitrary subsets and the equivalence of strict contraction in field and face space after whitening $H_0$. SymPy checks the block square completion and the corner identities. When the choice of all negative jumps and no positive jumps is reachable from a common perturbation, this test is necessary and sufficient for positive definiteness on all incident sides. Otherwise it is sufficient. Independent projected normals imply that every sign pattern is reachable at an interior profile.

In the native periodic 64-cell $S_*$ fixture, the narrow-axis queries in two neighboring cells hit the same interior knot, and the broad-axis query in the first cell hits its own knot. For both CH₄/CO₂ reservoirs and 17/65 nodes, the three scaled smoothing rows are linearly independent. Assemble all eight Hessian traces at the common profile by switching only the corresponding fourth partials. The pure normal fourth trace inferred from approaching the companion face on either side agrees within $5.7\times10^{-14}$ at the same-cell corner. The eight native matrices agree with the rank sum within $5.0\times10^{-16}$ per entry.

| Reservoir | Nodes | Smallest Hessian eigenvalue over the eight choices | Largest negative-update Gram eigenvalue |
| --- | ---: | ---: | ---: |
| $(0.04,0.36)$ | 17 | 0.649526 | $6.84\times10^{-10}$ |
| $(0.36,0.04)$ | 17 | 0.660591 | $6.72\times10^{-10}$ |
| $(0.04,0.36)$ | 65 | 0.647322 | 0 |
| $(0.36,0.04)$ | 65 | 0.655189 | $2.79\times10^{-12}$ |

The adjacent normals have correlation 0.956–0.957 in the $H_0^{-1}$ metric to three decimal places. Artificial negative updates along these same normals with individual Gram diagonals of 0.8 each leave the Hessian positive definite when applied separately. Together the largest Gram eigenvalue is about 1.565 and the full Hessian has a negative eigenvalue of about −0.57. The example shows why the separate one-face thresholds cannot certify simultaneous joins. The actual numerical margins apply to these four fields.

## Hermite faces at a fixed-number arclength fold

The projected density Hessian $A=PHP$ can be singular at a fold. The fixed-number corrector in `newton.cpp` uses the density/parameter block $K_t$ with a secant row, and implements it by two MINRES solves with $K_s$,
$$
K_t=\begin{pmatrix}A&a\\t^\top&c_t\end{pmatrix},
\qquad
K_s=\begin{pmatrix}A&a\\a^\top&c_s\end{pmatrix}.
$$
Here $P$ enforces zero particle-number increments in the field variable, $a=PH(\rho_0)e$ is frozen at the start of the corrector, $e$ carries the ray's change in particle number and is proportional to the start density componentwise by species, $c_t=t^\top e+\tau$, and $c_s=|a^\top e|$ with the engine's zero fallback. The matrices act on the mean-free field and one scalar. At a simple zero of $A$ with unit null vector $v$, $K_t$ is nonsingular if $v^\top a$ and $t^\top v$ are nonzero. In the homogeneous bordered equations, projection onto $v$ first forces the scalar to vanish. The field lies in the span of $v$ and the secant row then forces it to vanish.

Within a single corrector the borders are fixed. Each face contributes $d_j (P W^\top e_j)(P W^\top e_j)^\top$ to $A$ by projection. Let $U$ contain the projected normals weighted by $\sqrt{|d_j|}$ and padded with a zero scalar entry. Then $K_J=K_0+U D_J U^\top$, where the diagonal has entries zero or $\operatorname{sign}(d_j)$ according to the right-side choices. For either invertible base border, the exact small system is $I+D_J U^\top K_0^{-1}U$. A sufficient condition for every incident choice is $\|U^\top K_0^{-1}U\|_2<1$. The result holds for the nonsymmetric secant row as well, and does not require $A^{-1}$. Lean verifies the equivalence of nontrivial kernels. SymPy checks the determinant ratios at a simple fold. If the start itself is on a join and the border is recomputed with a different trace, its change must be included in the update.

The two determinants can behave differently. An exact four-cell linear fixture uses a positive `rho` and the same $e$, $PHe$ and $|a^\top e|$ conventions as the engine. A rank-one change of $10^{-3}$ along its mean-free null direction makes the symmetric border singular while the secant border remains invertible. The null vector has nonzero pairing with the scalar unit right-hand side, making the second MINRES equation inconsistent in the fixture. With $A|_{v^\perp}=C$, $a=a_vv+a_\perp$, eliminating the hard block from the symmetric system yields the two-dimensional block
$$
\begin{pmatrix}0&a_v\\a_v&c_s-a_\perp^\top C^{-1}a_\perp\end{pmatrix}.
$$
At the simple fold, its two eigenvalue magnitudes have fixed product $a_v^2$. The smaller is largest at $c_s=a_\perp^\top C^{-1}a_\perp$, where both equal $|a_v|$. Lean verifies the product bound. This statement concerns the reduced block. The full-system singular values below are measured separately.

For a numerical test, use the four native periodic fixtures of the preceding section. Undo the ideal-gas scaling, project out both mean densities and set the lowest projected eigenvalue to zero by a rank-one subtraction, applied equally to every trace. Freeze the original border using a ray with $e=\rho$. Use the null direction as the secant with parameter tangent zero. The largest norm is over the four fixtures, and the reported minimum singular value ranges summarize the smallest value over the eight traces in each fixture.

| Bordered matrix | Largest response norm | Smallest singular values across fixtures |
| --- | ---: | ---: |
| Secant row | $1.94\times10^{-8}$ | $[2.42,3.06]\times10^{-3}$ |
| Engine symmetric auxiliary | $3.68\times10^{-6}$ | $[1.01,1.74]\times10^{-5}$ |
| Symmetric auxiliary with centered corner | $3.81\times10^{-8}$ | $[2.42,3.06]\times10^{-3}$ |

The measured Hermite jumps preserve invertibility in these fixtures even where the updated projected density Hessian has a negative eigenvalue. The centered corner increases the smallest singular value of the full symmetric system by factors of about 176–254. With the engine's particle-number-preserving density preconditioner and reciprocal scalar corner, the observed minimum singular values increase from $5.95\times10^{-6}$–$1.01\times10^{-5}$ to $1.57\times10^{-3}$–$1.99\times10^{-3}$, or about 197–264 times in matched cases. The fold was imposed in the projected block. The results concern linear systems and conditioning on captured fields. Actual adsorption-fold continuation and corrector iteration counts require a nonlinear test.

### Residual check for the two-RHS reconstruction

Let $u$ be the scalar unit vector, $w^\top$ the true secant row, and $s_1=K_s^{-1}u$. The denominator $L_1=w^\top s_1$ used by the engine equals $\det(K_t)/\det(K_s)$, by replacing the last row. For the computed $\widehat s_1$, set $r_1=K_s\widehat s_1-u$. Then
$$
|\widehat L_1-L_1|\le \|K_s^{-{\top}}w\|_2\,\|r_1\|_2 .
$$
An error bound strictly below $|\widehat L_1|$ proves the exact denominator is nonzero. Further, computing $\sigma=(b_t-w^\top\widehat s_0)/\widehat L_1$ enforces the secant row in exact arithmetic. The remaining field residual of $\widehat s_0+\sigma\widehat s_1$ is the field part of $r_0+\sigma r_1$, where $r_0=K_s\widehat s_0-(b_f,0)$. This identity determines which residuals must be controlled in the two inner solves.

Across all 32 fixture traces, the two linear solves reproduce the direct secant solution for a prescribed test correction. The exact-denominator magnitudes are 297–381. The minimum of $|L_1|/\|K_s^{-{\top}}w\|_2$ on each fixture ranges from 0.00357 to 0.00520 for the engine corner and from 0.900 to 0.922 with the centered corner. These are radii for keeping the denominator's sign under an arbitrary Euclidean residual of the scalar-unit solve. The calculation uses direct linear solves on captured matrices.

### A posteriori certificate for the full arclength correction

Write $A=K_s$, let $u$ be the last coordinate unit vector, and let $w^\top$ be the true secant row. For $s=A^{-1}u$, write $d=w^\top s$. Let $\widehat s$ and $\widehat z$ approximate $s$ and $A^{-\top}w$, respectively. Suppose $\|A^{-1}\|_2\le\beta$ and use the residuals $r_1=A\widehat s-u$ and $r_z=w-A^\top\widehat z$. Then
$$
\widetilde d=w^\top\widehat s-\widehat z^\top r_1,
\qquad |\widetilde d-d|\le \delta_d=\beta\|r_z\|_2\|r_1\|_2.
$$
The identity behind this estimate is $\widetilde d-d=r_z^\top A^{-1}r_1$. The product bound uses the direction of the first residual through the adjoint pairing. The lower bound $\gamma=|\widetilde d|-\delta_d>0$ proves that the true secant matrix is invertible whenever $A$ is invertible.

Let $e$ be the computed correction minus the exact true secant solution. Measure the true residual at the computed correction, pad its field part with a zero scalar to obtain $f$, and denote its scalar secant residual by $\eta$. The padded field residual can also be recovered from the two inner residuals if the rounding in the reconstruction is included. The exact error is
$$
v=A^{-1}f,
\qquad e=v+\tau s,
\qquad \tau=\frac{\eta-w^\top v}{d}.
$$
Set $\widetilde n=\eta-\widehat z^\top f$ and $\delta_f=\beta\|r_z\|_2\|f\|_2$. Then $|\widetilde n-(\eta-w^\top v)|\le\delta_f$. With $\|s\|_2\le B_1$, a bound requiring no further field solve is $\beta\|f\|_2+B_1(|\widetilde n|+\delta_f)/\gamma$. For example, $B_1=\|\widehat s\|_2+\beta\|r_1\|_2$ is admissible. The bound includes a nonzero scalar residual from the reconstructed step.

For a sharper enclosure, set $\widetilde\tau=\widetilde n/\widetilde d$ and form $\widetilde e=\widetilde v+\widetilde\tau\widetilde s$. If $\|v-\widetilde v\|_2\le\varepsilon_v$ and $\|s-\widetilde s\|_2\le\varepsilon_s$, then
$$
\|e-\widetilde e\|_2
\le \varepsilon_v+|\widetilde\tau|\varepsilon_s+
B_1\frac{\delta_f+|\widetilde\tau|\delta_d}{\gamma}.
$$
The directional estimate keeps cancellation in the vector sum. Each $\varepsilon$ can be supplied by an auxiliary solve residual and $\beta$. For a proposed approximate inverse $B$ with $\|I-BA\|_2\le q<1$, one has $\beta=\|B\|_2/(1-q)$ as an admissible bound. Using $\widetilde v=Bf$ and $\widetilde s=Bu$ gives $\varepsilon_v=q\beta\|f\|_2$ and $\varepsilon_s=q\beta$. Lean verifies the inverse-defect bound, the adjoint error bound, the reconstruction and the quotient and vector estimates. SymPy checks the exact identities.

Replay the four existing 64-cell captures and their eight traces under each auxiliary corner. The simple folds are imposed as above. The recorded base matrices and face updates are retained losslessly in `kwdafe_fold_matrix_inputs.npz`. In each stress test the prescribed residual of the scalar-unit solve has a transverse component twice the uncorrected norm-test radius plus a smaller component along the dual. The approximate adjoint has an independent residual of about $10^{-7}$. The exact right-hand side comes from a planted correction. After the matrix and solver estimates are formed in binary64, the replay uses exact dyadic matrix products, rational inverse-defect upper bounds and outward-rounded norms. It evaluates the true residual at the rounded correction.

| Corner | Max inverse defect | Min certified $|d|$ | Max relative denominator uncertainty | Upper directional norm bound / exact error |
| --- | ---: | ---: | ---: | ---: |
| Engine | $4.38\times10^{-10}$ | 297.24924 | $3.47\times10^{-7}$ | 1.000317–1.000486 |
| Centered | $5.46\times10^{-12}$ | 297.24897 | $1.34\times10^{-6}$ | 1.000025–1.000039 |

The uncorrected norm test is inconclusive on all 64 stress cases. The adjoint lower bound certifies every denominator and every computed correction error lies in its directional enclosure. The radius around the directional estimate is at most $5.78\times10^{-8}$. These tests use deliberately prescribed residuals scaled independently for each matrix. The tight directional enclosure uses a dense approximate inverse on the captured subspace. Applying the certificate at production grid sizes needs an independently certified inverse bound and the relevant solve residuals.

### Native nonlinear kWDAfe fold crossing

Use the pure LJ FMSA energy route, the native $S_*$ shape, periodic planar WB1, and two cells each of width $h=3.5\sigma$. The tail cutoff is $2.5\sigma$, the spherical smoothing radius is $0.65h$, and the dimensionless external potential difference is 0.04. The smoothing radius couples the two cells. Write $\rho_\pm=a(1\pm m)$, where $a$ is mean density and $m$ is contrast. The number ray is $N(a)=2ha$. The fixed-number stationary equation is $G(a,m)=g_+-g_-=0$.

Independently of the native arc corrector, solve $G=0$ for $a(m)$ using scalar brackets, and find its turn by differencing the native gradient in $m$. The gradient differences use the same physical model as continuation, independently of the fourth-derivative API, the bordered solver and its line search. At the computed turn, $G_a<0$, $G_m=0$ to numerical tolerance and $G_{mm}>0$, giving $a''=-G_{mm}/G_a>0$. Lean checks this implication and SymPy checks the differentiation. The local differences at the turn stay inside their Hermite cells. At a mean $7.5\times10^{-5}$ below the turn, the numerically minimized $G$ over the tested contrast interval is positive by at least $1.75\times10^{-4}$. At the same distance above, two independent scalar brackets yield roots of opposite $G_m$ sign. The curvature used for the wider interval check is sampled.

| $T^*$ | Nodes | Fold mean $a$ | Fold contrast $m$ | $G_a$ | $G_{mm}$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.9 | 17 | 0.138844215021 | 0.3082664405 | −4.24693 | 1.37856 |
| 0.9 | 65 | 0.138844215018 | 0.3082664406 | −4.24693 | 1.37856 |
| 1.1 | 17 | 0.212761301738 | 0.2960382280 | −2.34127 | 1.46913 |
| 1.1 | 65 | 0.212761301736 | 0.2960382278 | −2.34127 | 1.46913 |

For each case, test both directions across the fold and both directions starting at the numerically located fold. The independently constructed target lies on the requested side of the same secant hyperplane used by `solve_arclength`. All 16 predictors have mean below the turn, and seven start/target pairs change the Hermite cell of at least one query. The maximum absolute product of the two route factors at the turn is at least $3.9\times10^{-5}$ in all four cases. Each solve reaches the fourth-derivative interface at least four times. Compare the native analytic API with a virtual override that returns false and activates the box-safe fallback.

All 32 solves with the engine auxiliary corner converge on the requested side. The two paths agree in outer/inner counts for each case. Increasing contrast across the fold takes 13/52 steps, decreasing contrast takes 11/44, and starts at the fold take 8/32. The largest final projected residual is $1.07\times10^{-10}$. The largest paired density/mean difference is $4.0\times10^{-14}$. In a second binary the only solver change is to set the auxiliary scalar corner to zero, the centered value when the fixed-number field has just one dimension. The same 32 cases pass with the same counts, and the largest terminal change from the engine corner is $3.4\times10^{-16}$. These results apply to the two-cell FMSA fold and its tested secants. An IRMOF-1 adsorption fold and the many-mode MINRES performance remain separate.

### Coupled CH₄/CO₂ nonlinear fold crossing

Use the same two-cell geometry, cutoff, smoothing, FMSA energy route, WB1 and $S_*$ with equimolar CH₄/CO₂ LJ parameters. The two external potential differences in units of $k_BT$ are 0.02 and 0.04. Let $a$ be the total mean density and use contrasts $u,m$ for CH₄ and CO₂. Each species has two densities $a(1\pm u)/2$ or $a(1\pm m)/2$, with number ray $N_i(a)=ha$. Write $G(a,u,m)=(g_{1+}-g_{1-},g_{2+}-g_{2-})^\top$ for the stationary equations. Along $G=0$, if $[G_a,G_u]$ is invertible, then
$$
\det[G_a,G_u]a'(m)=\det[G_u,G_m].
$$
Lean verifies the elimination identity. In the orthonormal species contrast basis the projected Hessian is $[G_u,G_m]/a$. Thus a turn in $a$ with the continuation minor nonzero gives a simple zero of the projected Hessian if its other eigenvalue is nonzero.

The reference uses only the native gradient to solve for $a(m),u(m)$ and to locate the turn by finite differences. At the turns, an independent native Hessian action reproduces the contrast Jacobian within $2\times10^{-8}$. The soft mode has absolute CH₄ and CO₂ components $(0.576,0.818)$ at 170 K and $(0.566,0.824)$ at 190 K. The displayed fold data agree between the 17- and 65-node tables. At means $a$ lower and higher by $5\times10^{-5}$, eliminate $u$ using the first stationary equation. The reduced equation has a positive numerical minimum on the sampled neighborhood below the fold and two independently bracketed roots above it. The curvature checks on that neighborhood use sampled differences.

| Temperature | Fold mean $a$ | CH₄ contrast $u$ | CO₂ contrast $m$ | $a''(m)$ | Hard eigenvalue |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 170 K | 0.12852644 | 0.21858915 | 0.31766449 | 0.25549 | 16.80131 |
| 190 K | 0.15885535 | 0.21280347 | 0.31779828 | 0.32175 | 13.62275 |

Test both directions across the fold and both directions from the numerically located fold for each temperature and table. The independently constructed targets lie in the same secant hyperplanes as the engine correction. All 16 predictors have means at least $10^{-4}$ below the corresponding turn, and nine start/end pairs change at least one Hermite query cell. All 32 solves converge with the engine corner. The analytic fourth partials and the fallback give the same outer/inner counts on each pair, respectively 13/78 and 11/66 across the fold and 8/48 in either direction from it. Across both corner choices, the largest final projected residual is $8.04\times10^{-11}$, the largest density/mean error against the gradient reference is $3.56\times10^{-11}$, and the largest difference between the fourth-derivative paths is $1.08\times10^{-14}$.

At the fold with hard unit mode $v_h$, hard eigenvalue $\lambda_h$ and border $b=G_a/\sqrt{2}$, use $c_*=(v_h^\top b)^2/\lambda_h$. It is 0.000771 at 170 K and 0.001213 at 190 K. With the engine's field and scalar preconditioner evaluated there, the smallest singular values of the symmetric auxiliary matrix increase from 0.554 to 1.009 and from 0.550 to 1.014, respectively. A scratch solver replaces only the auxiliary scalar corner with this value computed at the fold and holds it fixed for every start of the corresponding fixture. It preserves the true secant equations. All 32 additional solves converge. At 170 K the two crossings save two inner steps each and the starts at the fold save one each. At 190 K the counts are identical. The largest terminal change between corner choices is $6.8\times10^{-15}$. The conditioning and iteration results apply to this two-dimensional field block on two periodic cells. Performance near an adsorption fold on a many-mode grid remains open.

## Replay

Run from `research_notes/fewda-slit`. The interval adapter is built
from the frozen FMSA source. For the capture, use the engine checkout
with the above implementation and its built static libraries.

```sh
bash build_probe.sh "$engine" "$probe"
e="$engine/cDFT_engine"
c++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations \
    -I"$e/adapters" -I"$e/include" -I"$e/../FMSA_model" -I"$e/../HS_FMT" -I"$e/../AUTODIFF" \
    -isystem /usr/include/eigen3 capture_engine_hermite.cpp \
    "$e/build/libcdft_fmsa.a" "$e/build/libcdft3d.a" "$e/build/libcdft.a" -lfftw3 -o "$capture"
python3 -B check_hermite_remainder.py
python3 -B check_hermite_midpoints.py "$probe"
python3 -B check_engine_hermite_samples.py "$capture" "$probe" 17 quarters
python3 -B check_engine_hermite_samples.py "$capture" "$probe" 65 centers
python3 -B check_engine_hermite_samples.py "$capture" "$probe" witness
```

The join probe includes the engine's `piece_difference` without editing the engine.

~~~sh
scratch=$(mktemp -d)
python3 - "$e/src/functional.cpp" "$scratch/piece_difference.inc" <<'PY'
from pathlib import Path
import sys
source, include = map(Path, sys.argv[1:])
text = source.read_text()
start = text.index("void piece_difference(")
end = text.index("\n}  // namespace", start)
assert text[start:end].rstrip().endswith("}")
include.write_text(text[start:end])
PY
c++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
    -I"$engine/AUTODIFF" -I"$scratch" probe_kwdafe_hermite_join.cpp -o "$scratch/join"
"$scratch/join"
python3 -B check_kwdafe_hermite_join.py
OPENBLAS_NUM_THREADS=1 python3 -B replay_kwdafe_hermite_faces.py "$capture" "$scratch/join"
~~~

The witness uses IEC 559 `long double` with at least 64 significand bits.
From `cDFT_Lean`, run
`../tools/run_lean_limited.sh lake env lean ../research_notes/fewda-slit/HermiteWeightedRemainder.lean`
to replay the error-bound statements, and use the same launcher for
`../research_notes/fewda-slit/KwdaHermiteJoin.lean` to replay the join statements.


To replay the arithmetic experiment without editing the engine checkout,
build the three captures into a writable directory `$arith`.

```sh
bash build_hermite_arithmetic.sh "$engine" "$arith"
python3 -B check_hermite_arithmetic.py "$arith/capture-engine-hermite" \
    "$arith/observed-engine-hermite" "$probe" "$arith/wide-value-engine-hermite"
python3 -B check_engine_hermite_samples.py "$arith/wide-value-engine-hermite" "$probe" 17 quarters
python3 -B check_engine_hermite_samples.py "$arith/wide-value-engine-hermite" "$probe" 65 centers
python3 -B check_kwdafe_stored_fourth.py "$arith/capture-engine-hermite" \
    "$arith/observed-engine-hermite" "$scratch/join"
```

The native comparison uses the kWDA checkout `$wide_engine` containing `27e113620` and `$probe` built above. The trace and executable are built in the scratch directory.

~~~sh
python3 -B prepare_fmsa_hermite_capture.py "$wide_engine" "$scratch/extended.cpp" trace 27e113620
we="$wide_engine/cDFT_engine"
c++ -std=c++17 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations \
    -I"$we/adapters" -I"$we/include" -I"$wide_engine/FMSA_model" -I"$wide_engine/HS_FMT" \
    -I"$wide_engine/AUTODIFF" -isystem /usr/include/eigen3 capture_engine_hermite.cpp \
    capture_fmsa_hermite_nodes.cpp "$scratch/extended.cpp" \
    "$e/build/libcdft_fmsa.a" "$e/build/libcdft3d.a" "$e/build/libcdft.a" -lfftw3 -o "$scratch/extended"
OPENBLAS_NUM_THREADS=1 python3 -B check_kwdafe_stored_fourth.py "$arith/capture-engine-hermite" \
    "$arith/observed-engine-hermite" "$scratch/join" --interval-probe "$probe" --native-active \
    --extended-capture "$arith/wide-value-engine-hermite" --extended-observed "$scratch/extended"
~~~

Append `--state .36 .04 --axis 1` to replay the narrow CO₂ axis in the CH₄-rich table.

The binary tensor probe is built against the kWDA header containing `HermiteTable::fourth`.

~~~sh
c++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -I"$wide_engine/AUTODIFF" \
    probe_kwdafe_fourth_tensor.cpp -o "$scratch/tensor"
OPENBLAS_NUM_THREADS=1 python3 -B check_kwdafe_fourth_tensor.py "$scratch/extended" \
    "$scratch/tensor" --interval-probe "$probe"
~~~

For the fallback probe, extract `piece_difference` as above from the kWDA checkout. Extract `box_difference` including its `template <class Third>` line up to the next namespace close into `$scratch/box_difference.inc`. Build `probe_kwdafe_box_stencil.cpp` with the same floating-point flags and `-I"$scratch"`. Run with `witness` for the original fallback, or `fixed` after adding the room limit.

For the binary HVP comparison, build `cdft_fmsa` from the kWDA checkout containing `beta_f_tail_fourth_piece`. With `engine` pointing to that checkout and `build` pointing to its binary directory, use the extracted `piece_difference.inc` from that checkout.

~~~sh
e="$engine/cDFT_engine"
c++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations \
    -I"$e/include" -I"$e/adapters" -I"$engine/FMSA_model" -I"$engine/AUTODIFF" \
    -I"$engine/HS_FMT" -I"$scratch" -isystem /usr/include/eigen3 probe_kwdafe_binary_field_hvp.cpp \
    "$build/libcdft_fmsa.a" "$build/libcdft3d.a" "$build/libcdft.a" -lfftw3 -o "$scratch/binary-hvp"
"$scratch/binary-hvp"
"$scratch/binary-hvp" --newton
"$scratch/binary-hvp" --newton-3d
"$scratch/binary-hvp" --face-stability > "$scratch/face-stability.jsonl"
OPENBLAS_NUM_THREADS=1 python3 -B check_kwdafe_face_stability.py "$scratch/face-stability.jsonl"
"$scratch/binary-hvp" --simultaneous-faces > "$scratch/simultaneous-faces.jsonl"
OPENBLAS_NUM_THREADS=1 python3 -B check_kwdafe_face_stability.py "$scratch/simultaneous-faces.jsonl" --simultaneous
OPENBLAS_NUM_THREADS=1 python3 -B check_kwdafe_arclength_faces.py "$scratch/simultaneous-faces.jsonl"
~~~

The full correction certificate reuses a compact copy of the captured base matrices and face updates, with SHA-256 `9ced1e9aea57bf4e7f399c78976e48fe7103a874bb0c5c987a245bfc93bb588c`.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B check_kwdafe_arclength_error.py
~~~

The IRMOF-1 replay uses a separate build and reads the existing input and converged profile from the local regeneration archive. Only the scratch adapter gets an analytic/fallback switch.

~~~sh
cpp=<cpp>
archive="$cpp/.claude/worktrees/cdft-wda-weight-research/research/cDFT_WDA_weight/data/regen_work"
mof_work=$(mktemp -d)
mkdir "$mof_work/source"
git -C "$cpp" archive 5a546cb39 cDFT_engine FMSA_model AUTODIFF HS_FMT \
    MSA_exact OZ_solver SCOZA_model research/formal_differential | tar -x -C "$mof_work/source"
adapter=cDFT_engine/adapters/fmsa_bulk_model.cpp
git -C "$cpp" show "5a546cb39:$adapter" > "$mof_work/adapter.cpp"
python3 -B replay_kwdafe_mof_fourth_ab.py prepare-adapter \
    "$mof_work/adapter.cpp" "$mof_work/source/$adapter"
mof_src="$mof_work/source/cDFT_engine"
mapfile -t flags < <(sed -n 's/^option(\(CDFT_FORMAL_[A-Z_]*\) .*/-D\1=OFF/p' "$mof_src/CMakeLists.txt")
cmake -S "$mof_src" -B "$mof_work/build" -DCMAKE_BUILD_TYPE=Release "${flags[@]}"
cmake --build "$mof_work/build" --target mof --parallel 3
python3 -B replay_kwdafe_mof_fourth_ab.py run "$mof_work/build/mof" \
    "$archive/mof_kwdafe_5ebeb0fc3_n65_stopped/lj/data/kWDAfe_Sx/asc/in_21.dat" \
    "$archive/mof_hermite_probe/lj_pt21_hermite17/pt21.rho" "$mof_work/lj21"
python3 -B replay_kwdafe_mof_fourth_ab.py run "$mof_work/build/mof" \
    "$archive/mof_kwdafe_5ebeb0fc3_n65_stopped/lj/data/kWDAfe_Sx/asc/in_21.dat" \
    "$archive/mof_kwdafe_5ebeb0fc3_n65_stopped/lj/data/kWDAfe_Sx/asc/pt20.rho" \
    "$mof_work/lj21-from-pt20" --previous-point
~~~

Use the same engine libraries for the nonlinear fold. The auxiliary-corner controls use scratch copies of the solver source.

~~~sh
e="$engine/cDFT_engine"
fold_cxx=(-std=c++17 -O3 -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations
          -I"$e/src" -I"$e/include" -I"$e/adapters" -I"$engine/FMSA_model"
          -I"$engine/AUTODIFF" -I"$engine/HS_FMT" -isystem /usr/include/eigen3
          probe_kwdafe_nonlinear_fold.cpp)
fold_libs=("$build/libcdft_fmsa.a" "$build/libcdft3d.a" "$build/libcdft.a" -lfftw3)
c++ "${fold_cxx[@]}" "${fold_libs[@]}" -o "$scratch/nonlinear-fold"
python3 -B - "$e/src/newton.cpp" "$scratch/newton-centered.cpp" "$scratch/newton-audit-corner.cpp" <<'PY'
from pathlib import Path
import sys
source, zero, adjustable = map(Path,sys.argv[1:])
text = source.read_text()
switch = ('            const double ae = dot_free(F, a, e);\n'
          '            corner = std::fabs(ae) > 0.0 ? std::fabs(ae) : 1.0;')
assert text.count(switch) == 1
zero.write_text(text.replace(switch,'            corner = 0.0;'))
hook = ('\n            if (const char* override = std::getenv("CDFT_AUDIT_AUX_CORNER"))\n'
        '                corner = std::stod(override);')
adjustable.write_text(text.replace(switch,switch+hook))
PY
c++ "${fold_cxx[@]}" "$scratch/newton-centered.cpp" "${fold_libs[@]}" \
    -o "$scratch/nonlinear-fold-centered"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B check_kwdafe_nonlinear_fold.py \
    "$scratch/nonlinear-fold" --centered-probe "$scratch/nonlinear-fold-centered"
c++ "${fold_cxx[@]}" "$scratch/newton-audit-corner.cpp" "${fold_libs[@]}" \
    -o "$scratch/nonlinear-fold-adjustable"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B check_kwdafe_binary_nonlinear_fold.py \
    "$scratch/nonlinear-fold" --centered-probe "$scratch/nonlinear-fold-adjustable"
~~~

The pure-fluid outer-box probe links against the same engine libraries. The scratch variant additionally compiles the modified copy of `functional.cpp`.

~~~sh
python3 -B prepare_kwdafe_box_probe.py "$e/src/functional.cpp" "$scratch/functional.cpp"
flags=(-std=c++17 -O2 -ffp-contract=off -I"$e/src" -I"$e/adapters" -I"$e/include"
       -I"$engine/FMSA_model" -I"$engine/HS_FMT" -I"$engine/AUTODIFF" -isystem /usr/include/eigen3)
libs=("$e/build/libcdft_fmsa.a" "$e/build/libcdft3d.a" "$e/build/libcdft.a" -lfftw3)
c++ "${flags[@]}" probe_kwdafe_hvp_box.cpp "${libs[@]}" -o "$scratch/stock"
c++ "${flags[@]}" probe_kwdafe_hvp_box.cpp "$scratch/functional.cpp" "${libs[@]}" -o "$scratch/box"
"$scratch/stock" stock
"$scratch/box" box-aware
~~~
