#pragma once
//  Gauss-Legendre quadrature, shared by the 1D and 3D tail convolutions.
//
//  Internal to src/ on purpose: it is an implementation detail of how the
//  kernels are built, not part of the engine's interface.  It lives in its own
//  file only so that the 1D real-space stencil and the 3D k-space transform
//  cannot drift apart in how they handle a kink -- they build DIFFERENT
//  integrals over the SAME potential, and `gl_cut` is what keeps a breakpoint
//  off the interior of a panel in both.

#include <algorithm>
#include <cmath>
#include <vector>

namespace cdft {
namespace quad {

// `inline`, not an anonymous namespace.  An anonymous-namespace constant gives
// every translation unit its OWN entity, so the inline functions below -- which
// read it, and one of which now owns a function-local static -- would not be
// the identical definitions the ODR requires them to be.  Benign here, since
// both copies hold the same bits, but "benign" is not a property to rely on
// once a cache is involved.
inline constexpr double kPi = 3.14159265358979323846;

//  COST, measured on 52^3 IRMOF-1's TailConvolution3D.  Both routines, both node
//  regimes, three r_cut, all on the one case (seconds of Functional
//  construction):
//
//                       nodes per call        nodes cached
//      r_cut (A)      gl_cut    gl_osc      gl_cut    gl_osc     osc/cut
//      12.916          8.68     30.18        0.25      0.97        3.9x
//       6.0            7.92     16.11        0.23      0.42        1.8x
//       3.0            3.89      7.41        0.12      0.20        1.7x
//
//  Two things read straight off it.
//
//  The cache is worth ~32x to BOTH (8.68/0.25 = 34.7, 30.18/0.97 = 31.1), which
//  is what it should be if the node solve was the same fixed part of every
//  panel in both -- it is a per-panel constant, and neither routine's panel
//  count changed.
//
//  The osc/cut RATIO barely moves (3.5x -> 3.9x at the production r_cut).  That
//  ratio is the panel-count ratio and the cache cannot touch it.  So the
//  panelling was always the small factor and the constant behind it was the
//  large one: the accuracy upgrade now costs 0.72 s where it appeared to cost
//  21.5 s -- 30x less, and 6% of an 11.25 s run.
//
//  Accuracy and speed were therefore never in tension here, which is the
//  opposite of what the previous measurement concluded from that same 21.5 s.
//  Localising a cost is not the same as explaining it: swapping gl_osc for
//  gl_cut did remove 21.5 s, and almost none of it was the thing being swapped.
//
//  For scale: at n = 24 Newton takes 3.7 iterations per node and each one runs
//  the degree-n Legendre recurrence, so a panel paid ~2100 recurrence steps to
//  place 24 abscissae before evaluating the integrand 24 times.
//
//  The r_cut scaling is still the panelling's fingerprint, and survives the
//  cache on both sides: gl_cut is nearly flat from 6.0 to 12.916 A (0.23 ->
//  0.25 s) because its panel count is fixed by the BREAKPOINTS and r_cut only
//  lengthens the last one, while gl_osc is roughly linear (0.42 -> 0.97 s)
//  because its panel count is r_cut / (2 wavelengths).
//
//  THE 1D STENCIL gets the same thing for free -- it is `gl` that caches, not
//  either caller -- and gains MORE.  Building the planar TailConvolution alone
//  (LJ/MSA, 2 species, WB2), seconds:
//
//      n       dz       r_cut     per call   cached
//      3200    0.005     3.0        0.086     0.001
//      5000    0.005    12.0        0.344     0.006
//      25000   0.001    12.0        1.620     0.030
//      50000   0.0005   12.0        3.274     0.060
//      33000   0.001    20.0        2.806     0.050
//
//  ~55x, against ~32x in 3D, and the difference is the INTEGRAND: the 1D
//  stencil panels one cell width at n = 20 over a bare LJ/Yukawa kernel, so the
//  node solve was an even larger share of each panel than in 3D, where every
//  evaluation also carries a sin(k r).  A cheaper integrand makes a fixed
//  per-panel cost hurt more, which is the opposite of the intuition that the
//  expensive path is the one worth optimising.
//
//  betaP came out bit-identical across all eight (n, dz, r_cut) probes, cached
//  against solving -- the same equality Q-1/Q-2 gate at the level of `gl`,
//  observed here at the level of the thing the engine actually builds.
//
//  (At n = 8 the `fabs(z - z1) < 1e-16` break does NOT fire for 2 of the 8
//  nodes: Newton ends up oscillating by an ulp and the loop runs to its cap of
//  100, mean 28.2 iterations.  Harmless -- the root converged long before -- and
//  now paid once per order rather than once per panel.  Recorded because anyone
//  reusing `gl_newton` should know the cap is load-bearing at low order.)
//
//  gl_osc remains what removed the 2.4e-04 3D-vs-1D floor, and that floor got
//  WORSE with refinement: a grid of spacing dz carries k up to pi/dz, so
//  refining is exactly what pushes the kernel past a fixed-order rule.

/// One abscissa of the n-point rule, with the Legendre derivative Newton left
/// behind -- the two numbers `gl` needs and the only ones that depend on n
/// alone.
struct GlNode {
    double z;    ///< the abscissa on [-1,1]
    double pp;   ///< P_n'(z), which the weight is built from
};

/// Newton's iteration for abscissa `i` of the n-point rule.
///
/// Lifted VERBATIM out of `gl`, expression for expression, because that is what
/// makes the cache safe: a rewrite here -- even an algebraically equal one --
/// would move the last bits of every quadrature in the engine.  The gate in
/// test_tail (Q-1) recomputes this independently and demands bit equality.
inline GlNode gl_newton(int n, int i) {
    double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
    double pp = 0.0;
    for (int it = 0; it < 100; ++it) {
        double p0 = 1.0, p1 = 0.0;
        for (int k = 0; k < n; ++k) {
            const double p2 = p1;
            p1 = p0;
            p0 = ((2.0 * k + 1.0) * z * p1 - k * p2) / (k + 1.0);
        }
        pp = n * (z * p0 - p1) / (z * z - 1.0);
        const double z1 = z;
        z = z1 - p0 / pp;
        if (std::fabs(z - z1) < 1e-16) break;
    }
    return GlNode{z, pp};
}

/// The n-point rule's nodes, solved once per order and kept.
///
/// The abscissae are a function of the ORDER and nothing else -- not of the
/// interval, not of the integrand -- while `gl` is called once per panel, and
/// `gl_osc` makes the panel count grow with r_cut and with k.  So the solve was
/// being repeated tens of millions of times for a table of 24 numbers.
///
/// A plain function-local static: this engine is single-threaded (there is no
/// OpenMP, no std::thread and no std::async anywhere in src/, apps/ or tests/),
/// and pretending otherwise here would buy nothing and cost a lock on the hot
/// path.  If that ever changes this is one of the places that has to change
/// with it, which is why it is said out loud rather than assumed.
///
/// Indexed by order rather than hashed: orders are small integers, this engine
/// uses 24 almost everywhere, and a vector lookup is a bounds check and a
/// pointer.
inline const std::vector<GlNode>& gl_nodes(int n) {
    static std::vector<std::vector<GlNode>> cache;
    const std::size_t un = static_cast<std::size_t>(n);
    if (cache.size() <= un) cache.resize(un + 1);
    std::vector<GlNode>& e = cache[un];
    if (e.empty()) {
        e.reserve(un);
        for (int i = 0; i < n; ++i) e.push_back(gl_newton(n, i));
    }
    return e;
}

/// Gauss-Legendre on [a,b].
///
/// The accumulation is unchanged from the version that solved for its own
/// nodes: same expression, same order, same `c - h*z`.  Only the source of `z`
/// and `pp` moved, so every quadrature in the engine is bit-identical to before
/// the cache -- gated in test_tail Q-2 against a self-contained reimplementation
/// rather than against a stored number.
template <typename F>
double gl(F&& f, double a, double b, int n) {
    if (!(b > a)) return 0.0;
    double s = 0.0;
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    const std::vector<GlNode>& nd = gl_nodes(n);
    for (int i = 0; i < n; ++i) {
        const double z = nd[static_cast<std::size_t>(i)].z;
        const double pp = nd[static_cast<std::size_t>(i)].pp;
        s += 2.0 / ((1.0 - z * z) * pp * pp) * f(c - h * z);
    }
    return h * s;
}

/// Gauss-Legendre with panel boundaries forced onto `cuts`, so a derivative
/// kink is never interior to a panel.
template <typename F>
double gl_cut(F&& f, double a, double b, const std::vector<double>& cuts, int n) {
    if (!(b > a)) return 0.0;
    std::vector<double> x{a, b};
    for (const double c : cuts)
        if (c > a && c < b) x.push_back(c);
    std::sort(x.begin(), x.end());
    x.erase(std::unique(x.begin(), x.end()), x.end());
    double tot = 0.0;
    for (std::size_t q = 0; q + 1 < x.size(); ++q) tot += gl(f, x[q], x[q + 1], n);
    return tot;
}

/// The same, for an integrand carrying an oscillatory factor of wavenumber `k`.
///
/// `gl_cut` panels on the potential's kinks, which is what a NON-oscillatory
/// integrand needs and all a kink can ask for.  An oscillatory one needs the
/// other kind of panelling, and needs it for a different reason: an n-point
/// Gauss rule resolves only a bounded number of wavelengths, and past that
/// bound it does not degrade gracefully -- it returns a value of the wrong
/// MAGNITUDE and then of the wrong SIGN.
///
/// Measured on this engine's own tail kernel over [0, 3] with the 24-point rule
/// `gl_cut` used to apply (two panels, so ~12 wavelengths per panel at the
/// onset):
///
///     k      wavelengths   uhat(24pt, gl_cut)   uhat(exact)     rel. to uhat(0)
///     25     11.9          -4.559314e-03        -4.559314e-03   6e-14
///     50     23.9          -9.450570e-04        -5.115595e-04   1.1e-04
///     75     35.8          -1.154485e-02        -1.594767e-04   2.9e-03
///     100    47.7          +1.017165e-02        -7.467005e-05   2.6e-03
///
/// -- exact to machine precision, then off by 72x, then the wrong sign.
///
/// This matters because k is not free: a grid of spacing dz carries wavenumbers
/// up to pi/dz, so REFINING THE GRID is what walks the kernel into the failure.
/// That is the mechanism behind the ~2.4e-04 floor in the 3D-vs-1D comparison
/// -- an error that grew as dz shrank, which is why it read as a plateau rather
/// than as a bug.
///
/// Each panel is therefore subdivided until it spans at most `waves_per_panel`
/// wavelengths.  Cost is proportional to k (b - a), which is the intrinsic cost
/// of an oscillatory integral rather than an overhead of the method.
template <typename F>
double gl_osc(F&& f, double a, double b, const std::vector<double>& cuts, int n,
              double k, double waves_per_panel = 2.0) {
    if (!(b > a)) return 0.0;
    std::vector<double> x{a, b};
    for (const double c : cuts)
        if (c > a && c < b) x.push_back(c);
    std::sort(x.begin(), x.end());
    x.erase(std::unique(x.begin(), x.end()), x.end());

    const double span = 2.0 * kPi * waves_per_panel / std::max(std::fabs(k), 1e-300);
    double tot = 0.0;
    for (std::size_t q = 0; q + 1 < x.size(); ++q) {
        const double lo = x[q], hi = x[q + 1];
        int m = static_cast<int>(std::ceil((hi - lo) / span));
        if (m < 1) m = 1;
        for (int s = 0; s < m; ++s)
            tot += gl(f, lo + (hi - lo) * s / m, lo + (hi - lo) * (s + 1) / m, n);
    }
    return tot;
}

}  // namespace quad
}  // namespace cdft
