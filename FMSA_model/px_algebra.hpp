#pragma once
//  px_algebra -- piecewise poly-exponential functions, closed under convolution.
//
//      f(t) = Σ_α P_α(t)·exp(−α·t)      on each piece [a, b)
//
//  This is the class the FMSA-DP closed form lives in: the triple convolution
//  𝒲 = 𝒬⁻ ⋆ ℬ ⋆ (𝒬⁻)ᵀ never leaves it, which is why c⁽¹⁾ comes out as a finite
//  sum of (polynomial × exponential) on finitely many pieces instead of an
//  integral.  Port of the `_px_*` block of fmsa_double_prop.py.
//
//  It gets its own translation unit because it is the highest-risk part of the
//  port and the only part testable with no physics at all: convolution has
//  exact properties (commutativity, associativity, the integral of a product)
//  that a quadrature can check to 1e-14 without any reference data.
//
//  ── why std::vector<Term> and never std::map<double, Poly> ────────────────
//
//  The Python original stores the rates in a dict {α: poly}, which has two
//  properties an ordered map does not:
//
//    * INSERTION ORDER.  It fixes the order in which residue contributions are
//      summed.  Reordering them moves results at 1e-16 -- under most gates
//      here, but not under the 1e-15 ones, and it would make a coefficient
//      diff impossible to attribute.
//    * TOLERANT LOOKUP.  `_px_add_term` merges any rate within 1e-11 of an
//      existing one.  Two rates that differ at 1e-13 are ONE term in Python
//      and would be TWO in a map keyed by exact double -- a difference in the
//      term count, not in a coefficient.
//
//  So: an insertion-ordered vector with a linear scan, matching Python's
//  first-match-wins semantics.

#include <Eigen/Dense>
#include <cstddef>
#include <vector>

namespace px {

using Poly = std::vector<double>;      // increasing order: p[0] + p[1]·t + …
using BiPoly = Eigen::MatrixXd;        // (i,j) = coefficient of u^i · r^j

// ── the two tolerances, deliberately named apart ──────────────────────────
// Python spells both `_PX_TOL = 1e-11`.  They are numerically equal and
// logically unrelated; separating them here means either can be re-tuned
// without silently moving the other.
constexpr double kRateMergeTol = 1e-11;  // two rates within this are ONE term
constexpr double kGammaZeroTol = 1e-11;  // |α−β| below this ⇒ the polynomial
                                         // (non-exponential) antiderivative
constexpr double kCoeffZero    = 1e-300; // a coefficient this small is absent
constexpr double kEdgeTol      = 1e-13;  // an overlap this thin contributes 0

struct Term {
    double alpha = 0.0;   // decay rate; the term is poly(t)·exp(−alpha·t)
    Poly   poly;
};

struct Piece {
    double a = 0.0;                // inclusive
    double b = 0.0;                // exclusive; may be +infinity
    std::vector<Term> terms;       // insertion-ordered, see above
};

using Pieces = std::vector<Piece>;

// ── Python's round(x, ndigits), bit-exactly ───────────────────────────────
//
// Load-bearing, not cosmetic: `convolve` rounds every candidate breakpoint
// this way before de-duplicating them, so the number and placement of output
// pieces depends on reproducing it.  Python rounds the EXACT binary value to
// `ndigits` decimals, half-to-even ON THE DECIMAL.  snprintf("%.*f") is
// correctly rounded under the same rule and strtod is correctly rounded
// coming back; std::round(x*1e10)/1e10 is not, because the scaling rounds
// first (it misses 37 of the 186 cases in reference/round10.ref).
double py_round(double x, int ndigits);
inline double py_round10(double x) { return py_round(x, 10); }

// ── polynomial helpers ────────────────────────────────────────────────────
double binom(int n, int k);
Poly   trim(const Poly& p);                       // drop trailing ~zeros
BiPoly bipoly_u(const Poly& P);                   // P(u)      → A[i,j]
BiPoly bipoly_r_minus_u(const Poly& Q);           // Q(r−u)    → A[i,j]
BiPoly bimul(const BiPoly& A, const BiPoly& B);   // bivariate product
BiPoly du(const BiPoly& A);                       // ∂/∂u

// Antiderivative in u of A(u,r)·e^{−γu}.
//   kPoly → F with F(u,r) = ∫A du            (γ ≈ 0)
//   kExp  → B with F = −e^{−γu}·B(u,r),  B = Σ_m ∂ᵐ_u A / γ^{m+1}
enum class Anti { kPoly, kExp };
Anti antideriv_u(const BiPoly& A, double gamma, BiPoly& out);

Poly subst_const(const BiPoly& B, double c);      // B(c, r)   → poly in r
Poly subst_r_minus_c(const BiPoly& B, double c);  // B(r−c, r) → poly in r

// Merge `poly` into the term of rate ≈ alpha, first match within
// kRateMergeTol; appends a new term if there is none.
void add_term(std::vector<Term>& terms, double alpha, const Poly& poly);

// ── the function class ────────────────────────────────────────────────────
double eval(const Pieces& pieces, double t);

// (f ⋆ g)(r) = ∫ f(u)·g(r−u) du, exactly, in the same class.
// Semi-infinite g (b = +inf) is supported; that is the ℬ kernel's shape.
Pieces convolve(const Pieces& f, const Pieces& g);

// acc + scale·pieces, re-gridded onto the merged breakpoints.
Pieces scale_add(const Pieces& acc, const Pieces& pieces, double scale);

}  // namespace px
