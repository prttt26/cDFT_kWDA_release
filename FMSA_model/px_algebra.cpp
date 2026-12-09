#include "px_algebra.hpp"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>

namespace px {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

void ensure_c_numeric() {
    static const bool done = [] { std::setlocale(LC_NUMERIC, "C"); return true; }();
    (void)done;
}

// True when any coefficient is above the absent-coefficient threshold --
// numpy's `np.any(np.abs(v) > 1e-300)`.
bool any_nonzero(const Poly& p) {
    for (const double v : p)
        if (std::fabs(v) > kCoeffZero) return true;
    return false;
}

bool any_nonzero(const BiPoly& A) {
    for (Eigen::Index i = 0; i < A.rows(); ++i)
        for (Eigen::Index j = 0; j < A.cols(); ++j)
            if (std::fabs(A(i, j)) > kCoeffZero) return true;
    return false;
}

}  // namespace

// ═══════════════════════════════════════════════════════════════════════════
// py_round
// ═══════════════════════════════════════════════════════════════════════════

double py_round(double x, int ndigits) {
    ensure_c_numeric();
    if (!std::isfinite(x)) return x;
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf), "%.*f", ndigits, x);
    if (n < 0 || static_cast<std::size_t>(n) >= sizeof(buf)) return x;
    return std::strtod(buf, nullptr);
}

// ═══════════════════════════════════════════════════════════════════════════
// Polynomial helpers
// ═══════════════════════════════════════════════════════════════════════════

double binom(int n, int k) {
    if (k < 0 || n < 0 || k > n) return 0.0;
    // Pascal's triangle in double: exact for every (n,k) that can arise here
    // (degrees stay in single digits), and free of the rounding a
    // tgamma/lgamma route would introduce.
    static constexpr int kMax = 64;
    static const std::vector<std::vector<double>> tab = [] {
        std::vector<std::vector<double>> t(kMax + 1);
        for (int i = 0; i <= kMax; ++i) {
            t[i].assign(i + 1, 1.0);
            for (int j = 1; j < i; ++j) t[i][j] = t[i - 1][j - 1] + t[i - 1][j];
        }
        return t;
    }();
    if (n <= kMax) return tab[n][k];
    double r = 1.0;                       // unreachable in practice
    for (int i = 0; i < k; ++i) r = r * (n - i) / (i + 1);
    return r;
}

Poly trim(const Poly& p) {
    int last = -1;
    for (int i = 0; i < static_cast<int>(p.size()); ++i)
        if (std::fabs(p[i]) > kCoeffZero) last = i;
    if (last < 0) return Poly(1, 0.0);
    return Poly(p.begin(), p.begin() + (last + 1));
}

BiPoly bipoly_u(const Poly& P) {
    BiPoly A = BiPoly::Zero(static_cast<Eigen::Index>(P.size()), 1);
    for (std::size_t i = 0; i < P.size(); ++i) A(static_cast<Eigen::Index>(i), 0) = P[i];
    return A;
}

BiPoly bipoly_r_minus_u(const Poly& Q) {
    // Q(r−u) = Σ_n Q[n]·Σ_k C(n,k)·r^k·(−u)^{n−k}
    const int n_max = static_cast<int>(Q.size());
    BiPoly A = BiPoly::Zero(n_max, n_max);
    for (int n = 0; n < n_max; ++n) {
        if (Q[n] == 0.0) continue;
        for (int k = 0; k <= n; ++k)
            A(n - k, k) += Q[n] * binom(n, k) * (((n - k) % 2 == 0) ? 1.0 : -1.0);
    }
    return A;
}

BiPoly bimul(const BiPoly& A, const BiPoly& B) {
    BiPoly out = BiPoly::Zero(A.rows() + B.rows() - 1, A.cols() + B.cols() - 1);
    for (Eigen::Index i = 0; i < A.rows(); ++i)
        for (Eigen::Index j = 0; j < A.cols(); ++j) {
            if (A(i, j) == 0.0) continue;
            out.block(i, j, B.rows(), B.cols()) += A(i, j) * B;
        }
    return out;
}

BiPoly du(const BiPoly& A) {
    if (A.rows() <= 1) return BiPoly::Zero(1, A.cols());
    BiPoly out = BiPoly::Zero(A.rows() - 1, A.cols());
    for (Eigen::Index i = 1; i < A.rows(); ++i)
        out.row(i - 1) = static_cast<double>(i) * A.row(i);
    return out;
}

Anti antideriv_u(const BiPoly& A, double gamma, BiPoly& out) {
    if (std::fabs(gamma) < kGammaZeroTol) {
        out = BiPoly::Zero(A.rows() + 1, A.cols());
        for (Eigen::Index i = 0; i < A.rows(); ++i)
            out.row(i + 1) = A.row(i) / static_cast<double>(i + 1);
        return Anti::kPoly;
    }
    // γB − B_u = A, solved by the terminating series B = Σ_m ∂ᵐ_u A / γ^{m+1}.
    // ∂_u lowers the u-degree by one, so it terminates after at most
    // A.rows() steps; the m-guard mirrors Python's and never fires.
    out = BiPoly::Zero(A.rows(), A.cols());
    BiPoly D = A;
    int m = 0;
    while (any_nonzero(D) && m <= A.rows() + 2) {
        out.topRows(D.rows()) += D / std::pow(gamma, m + 1);
        D = du(D);
        ++m;
    }
    return Anti::kExp;
}

Poly subst_const(const BiPoly& B, double c) {
    Poly out(static_cast<std::size_t>(B.cols()), 0.0);
    for (Eigen::Index i = 0; i < B.rows(); ++i) {
        const double ci = std::pow(c, static_cast<int>(i));
        for (Eigen::Index j = 0; j < B.cols(); ++j)
            out[static_cast<std::size_t>(j)] += B(i, j) * ci;
    }
    return out;
}

Poly subst_r_minus_c(const BiPoly& B, double c) {
    // u = r − c  ⇒  u^i = Σ_k C(i,k)·r^k·(−c)^{i−k}
    Poly out(static_cast<std::size_t>(B.rows() + B.cols() - 1), 0.0);
    for (Eigen::Index i = 0; i < B.rows(); ++i)
        for (Eigen::Index j = 0; j < B.cols(); ++j) {
            if (B(i, j) == 0.0) continue;
            for (Eigen::Index k = 0; k <= i; ++k)
                out[static_cast<std::size_t>(k + j)] +=
                    B(i, j) * binom(static_cast<int>(i), static_cast<int>(k))
                            * std::pow(-c, static_cast<int>(i - k));
        }
    return out;
}

void add_term(std::vector<Term>& terms, double alpha, const Poly& poly) {
    // First match wins, exactly as Python's `for k in d: if abs(k-alpha) < tol`
    // scans the dict in insertion order and breaks.
    int key = -1;
    for (std::size_t i = 0; i < terms.size(); ++i)
        if (std::fabs(terms[i].alpha - alpha) < kRateMergeTol) {
            key = static_cast<int>(i);
            break;
        }
    if (key < 0) {
        terms.push_back(Term{alpha, poly});
        return;
    }
    Poly& cur = terms[static_cast<std::size_t>(key)].poly;
    const std::size_t n = std::max(cur.size(), poly.size());
    Poly acc(n, 0.0);
    for (std::size_t i = 0; i < cur.size(); ++i) acc[i] += cur[i];
    for (std::size_t i = 0; i < poly.size(); ++i) acc[i] += poly[i];
    cur = std::move(acc);
}

// ═══════════════════════════════════════════════════════════════════════════
// The function class
// ═══════════════════════════════════════════════════════════════════════════

double eval(const Pieces& pieces, double t) {
    double v = 0.0;
    for (const Piece& pc : pieces) {
        if (!(pc.a <= t && t < pc.b)) continue;
        for (const Term& tm : pc.terms) {
            // Horner from the top, matching np.polyval(P[::-1], t) term for
            // term so the rounding sequence is the same.
            double y = 0.0;
            for (std::size_t q = tm.poly.size(); q-- > 0;) y = y * t + tm.poly[q];
            v += y * std::exp(-tm.alpha * t);
        }
    }
    return v;
}

namespace {

// Drop all-zero terms and trim the survivors, preserving insertion order --
// Python's `{k: _px_trim(v) for k, v in terms.items() if np.any(...)}`, whose
// comprehension inherits the dict's order.
std::vector<Term> finalize(const std::vector<Term>& terms) {
    std::vector<Term> out;
    out.reserve(terms.size());
    for (const Term& tm : terms)
        if (any_nonzero(tm.poly)) out.push_back(Term{tm.alpha, trim(tm.poly)});
    return out;
}

}  // namespace

Pieces convolve(const Pieces& f, const Pieces& g) {
    // Output breakpoints are the pairwise sums of the input edges.  std::set
    // orders exactly as Python's sorted(set): both treat 0.0 and −0.0 as one
    // key and keep the first inserted.
    std::set<double> bps;
    for (const Piece& pf : f)
        for (const Piece& pg : g)
            for (const double x : {pf.a + pg.a, pf.a + pg.b, pf.b + pg.a, pf.b + pg.b})
                if (std::isfinite(x)) bps.insert(py_round10(x));
    if (bps.empty()) return {};

    std::vector<double> edges(bps.begin(), bps.end());
    edges.push_back(kInf);

    Pieces out;
    for (std::size_t q = 0; q + 1 < edges.size(); ++q) {
        const double r0 = edges[q], r1 = edges[q + 1];
        const double rmid = std::isfinite(r1) ? (r0 + r1) / 2.0 : r0 + 1.0;

        std::vector<Term> terms;
        for (const Piece& pf : f) {
            const double a1 = pf.a, b1 = pf.b;
            for (const Piece& pg : g) {
                const double a2 = pg.a, b2 = pg.b;
                // On this output piece the u-limits are each either a constant
                // or (r − const); which one is fixed across the piece, so it
                // can be decided once at the midpoint.
                const double lo_lin = std::isfinite(b2) ? rmid - b2 : -kInf;
                const double hi_lin = rmid - a2;
                const bool lo_is_lin = lo_lin > a1;
                const bool hi_is_lin = hi_lin < b1;
                const double lo_val = lo_is_lin ? lo_lin : a1;
                const double hi_val = hi_is_lin ? hi_lin : b1;
                if (hi_val <= lo_val + kEdgeTol) continue;

                for (const Term& tf : pf.terms) {
                    for (const Term& tg : pg.terms) {
                        const BiPoly A = bimul(bipoly_u(tf.poly),
                                               bipoly_r_minus_u(tg.poly));
                        const double gam = tf.alpha - tg.alpha;
                        BiPoly F;
                        const Anti kind = antideriv_u(A, gam, F);

                        // Evaluate the antiderivative at the upper limit, then
                        // subtract it at the lower one.
                        const bool is_lin[2] = {hi_is_lin, lo_is_lin};
                        const double cval[2] = {hi_is_lin ? a2 : b1,
                                                lo_is_lin ? b2 : a1};
                        const double sgn[2] = {+1.0, -1.0};
                        for (int e = 0; e < 2; ++e) {
                            if (kind == Anti::kPoly) {
                                const Poly pr = is_lin[e]
                                    ? subst_r_minus_c(F, cval[e])
                                    : subst_const(F, cval[e]);
                                Poly scaled(pr.size());
                                for (std::size_t n = 0; n < pr.size(); ++n)
                                    scaled[n] = sgn[e] * pr[n];
                                add_term(terms, tg.alpha, scaled);
                            } else if (is_lin[e]) {
                                // −e^{−γ(r−c)}·B(r−c,r) carries rate β+γ = α
                                const Poly pr = subst_r_minus_c(F, cval[e]);
                                const double fac = -sgn[e] * std::exp(gam * cval[e]);
                                Poly scaled(pr.size());
                                for (std::size_t n = 0; n < pr.size(); ++n)
                                    scaled[n] = fac * pr[n];
                                add_term(terms, tf.alpha, scaled);
                            } else {
                                const Poly pr = subst_const(F, cval[e]);
                                const double fac = -sgn[e] * std::exp(-gam * cval[e]);
                                Poly scaled(pr.size());
                                for (std::size_t n = 0; n < pr.size(); ++n)
                                    scaled[n] = fac * pr[n];
                                add_term(terms, tg.alpha, scaled);
                            }
                        }
                    }
                }
            }
        }

        std::vector<Term> kept = finalize(terms);
        if (!kept.empty()) out.push_back(Piece{r0, r1, std::move(kept)});
    }
    return out;
}

Pieces scale_add(const Pieces& acc, const Pieces& pieces, double scale) {
    if (pieces.empty()) return acc;

    std::set<double> edge_set;
    for (const Pieces* src : {&acc, &pieces})
        for (const Piece& pc : *src) {
            edge_set.insert(py_round10(pc.a));
            if (std::isfinite(pc.b)) edge_set.insert(py_round10(pc.b));
        }
    std::vector<double> edges(edge_set.begin(), edge_set.end());
    edges.push_back(kInf);

    Pieces out;
    for (std::size_t q = 0; q + 1 < edges.size(); ++q) {
        const double r0 = edges[q], r1 = edges[q + 1];
        const double rmid = std::isfinite(r1) ? (r0 + r1) / 2.0 : r0 + 1.0;

        std::vector<Term> terms;
        const Pieces* srcs[2] = {&acc, &pieces};
        const double   scs[2] = {1.0, scale};
        for (int s = 0; s < 2; ++s)
            for (const Piece& pc : *srcs[s]) {
                if (!(pc.a <= rmid && rmid < pc.b)) continue;
                for (const Term& tm : pc.terms) {
                    Poly scaled(tm.poly.size());
                    for (std::size_t n = 0; n < tm.poly.size(); ++n)
                        scaled[n] = scs[s] * tm.poly[n];
                    add_term(terms, tm.alpha, scaled);
                }
            }

        std::vector<Term> kept = finalize(terms);
        if (!kept.empty()) out.push_back(Piece{r0, r1, std::move(kept)});
    }
    return out;
}

}  // namespace px
