#pragma once
//  c1_separable -- FMSA's first-order DCF as a fixed basis times density-
//  dependent coefficients.
//
//      c1(r; rho) = Sum_m  f_m(rho) * h_m(r)
//
//  where h_m is built from ONE (piece, decay rate, power) triple and carries no
//  density at all.  Measured 2026-09-01 on `bin2yk_asym`: the piece boundaries,
//  the rates and the polynomial degrees are bit-for-bit identical at rho* =
//  0.05, 0.139 and 0.30, so the basis really is fixed and every density
//  dependence sits in f_m.
//
//  ── why this is worth having ─────────────────────────────────────────────
//  A weighted-density rung needs a density-DEPENDENT kernel written as a
//  combination of a FIXED set that can be Fourier-transformed once.  That is
//  exactly this decomposition, exactly -- where cDFT's WDA ladder approximates
//  it by tabulating whole kernels at a few reference densities and
//  interpolating between them.  Sizes for a binary 2-Yukawa mixture: 212 basis
//  functions against 784 tabulated kernel spectra, and no interpolation in r.
//
//  ── the coefficients cancel, and it does not matter ──────────────────────
//  max |f_m| runs from 6.8e+05 at rho* = 0.02 to 7.9e+11 at rho* = 0.36 while
//  c1 itself stays O(1..30): about ten digits are lost in the sum.  That is
//  inherited from fitting LJ with two opposite-sign Yukawas, NOT from the
//  Baxter algebra -- the same algebra with one tail starts at max |f_m| = 0.54,
//  six orders lower at the same density.
//
//  It survives the Fourier transform: summing the transformed basis against
//  transforming the summed kernel agree to 7.6e-13 in plain double, and the gap
//  does not track coefficient size.  The large coefficients always pair with a
//  small integral, exactly as they pair with a small exp(-alpha r) in real
//  space.  See `todo/todo_numerical.md`, section SEP.

#include "FMSA_YK_dp.hpp"

#include <vector>

namespace fmsa_sep {

/// One basis function.  On its own piece,
///
///     B(t) = t^power * exp(-alpha * (t - a))   for t in [a, b), 0 elsewhere
///
/// and the basis function of c1 is the ODD reflection of it, divided by r:
///
///     h(r) = [ B(r) - B(-r) ] / (2 pi r)
///
/// The reflection is not decoration.  The k-space identity pins only the odd
/// part of W, and dropping B(-r) leaves a c(r) that looks plausible and breaks
/// real/k-space consistency by 107% -- the same trap `get_c1_inner` documents.
/// ── the exponential is measured from the piece's LEFT END ───────────────
///
///     B(t) = t^power * exp(-alpha * (t - a))   for t in [a, b)
///
/// not exp(-alpha t).  The two differ by the constant exp(-alpha a), which the
/// coefficient absorbs -- and that constant is the whole difference between a
/// splinable coefficient and an unusable one.  Measured on `bin2yk_asym`:
///
///     rho*      max |coeff|, exp(-alpha t)   ... exp(-alpha (t-a))
///     0.02      6.8e+05                          3.8e-01
///     0.20      3.2e+09                          1.8e+01
///     0.36      7.9e+11                          1.1e+04
///
/// Eight orders of magnitude, and it is not cosmetic: the coefficients have to
/// be tabulated in rho somewhere, and a spline good to 1e-10 RELATIVE on a
/// coefficient of 1e+12 leaves an absolute error of 100 on a kernel of size 1.
/// At 1e+04 the same spline is harmless.
///
/// The power is NOT shifted -- t^power, not (t-a)^power -- because the
/// magnitude is set by the exponential and shifting the polynomial as well
/// would change the basis rather than renormalise it.
struct BasisFn {
    double a = 0.0;      ///< inclusive; also the exponential's origin
    double b = 0.0;      ///< exclusive; may be +infinity
    double alpha = 0.0;  ///< decay rate
    int    power = 0;    ///< polynomial power within the piece
};

/// The basis for pair (i, j).  Density-independent: any model built from the
/// same species, tails and temperature gives the same list in the same order.
std::vector<BasisFn> basis(const FMSA_YK_dp& f, int i, int j);

/// The coefficients at THIS model's density, in `basis()` order.
///
/// ⚠ The LENGTH varies with density.  px trims trailing zero coefficients, so
/// a binary 2-Yukawa mixture produces 208 to 212 entries across a scan of 201
/// densities, and 149 to 152 for the one-tail case.  Two such vectors are NOT
/// positionally comparable, and treating them as if they were is a silent
/// misalignment that looks like non-smoothness: it cost this project two wrong
/// conclusions in one afternoon.  Use `coefficients_on` for anything that
/// compares or interpolates across densities.
std::vector<double> coefficients(const FMSA_YK_dp& f, int i, int j);

/// The coefficients laid out on a REFERENCE basis, zero-filled where this
/// density does not produce that entry.
///
/// This is the form everything cross-density needs.  The reference is normally
/// `basis()` taken at the densest state of interest, which contains every entry
/// the others do -- but nothing here assumes that: an entry present here and
/// absent from `ref` is an error, not a silent drop, because it would mean the
/// reference was not a superset and the alignment is not what the caller
/// thinks.
std::vector<double> coefficients_on(const FMSA_YK_dp& f, int i, int j,
                                    const std::vector<BasisFn>& ref);

/// One basis function at r, WITHOUT the 1/(2 pi rho r) normalisation -- i.e.
/// B(r) - B(-r).  Split out because the k-space kernel wants to transform this
/// and divide afterwards, and because it is what the reconstruction gate needs.
double eval_odd(const BasisFn& fn, double r);

/// c1(r) reassembled from the basis, to be held against `get_c1_inner`.
double eval_c1(const std::vector<BasisFn>& b, const std::vector<double>& c,
               double r, double rho_i, double rho_j);

/// ── the transform, in CLOSED FORM ───────────────────────────────────────
///
///     Int_p^q r^n exp(beta r) sin(k r) dr
///         = Im[ exp(z r) Sum_j (-1)^j (n!/(n-j)!) r^(n-j) / z^(j+1) ]_p^q
///
/// with z = beta + i k.  Elementary, and worth having as a closed form rather
/// than a quadrature for two reasons beyond speed: the basis pieces are
/// bounded intervals whose endpoints are where `px::eval` jumps, and a rule
/// that straddles one of those is silently wrong -- a mistake this project has
/// already made once, reporting a 93% error that was entirely its own
/// quadrature.  And q = infinity is exact here instead of a truncation.
///
/// `q` may be +infinity, which requires beta < 0; k = 0 gives 0 identically.
double sin_moment(double p, double q, int n, double beta, double k);

/// Hhat(k) = Int_0^inf sin(k r) [ B(r) - B(-r) ] dr for one basis function.
///
/// Both halves land on bounded intervals of their own: the forward part on
/// [max(a,0), b) and the reflected part on (max(-b,0), -a], so a piece that
/// lives entirely on one side of the origin contributes to only one of them.
double basis_transform(const BasisFn& fn, double k);
/// Same transform restricted to physical radii 0 <= r < r_cut. Both the
/// forward and reflected supports are cut; the exponential origin stays fn.a.
double basis_transform(const BasisFn& fn, double k, double r_cut);

/// The k -> 0 limit of (2/k) basis_transform(fn, k): 2 Int_0^inf r [B(r) - B(-r)] dr, in
/// closed form.  It is the radial transform of h = [B(r) - B(-r)]/(2 pi r) at k = 0, i.e. the
/// basis function's moment 4 pi Int r^2 h dr -- the identity the uniform-fluid limit rests on,
/// and not something the sin(kr)/k form has digits for near k = 0.
double basis_moment(const BasisFn& fn);
/// Physical-radius truncation of the moment, with the original exponential origin.
double basis_moment(const BasisFn& fn, double r_cut);

/// chat(k) for pair (i,j), assembled from the basis.
///
/// The engine's radial convention, chat(k) = (4 pi / k) Int r sin(kr) c(r) dr,
/// against c1 = S(r) / (2 pi sqrt(rho_i rho_j) r) collapses to
///
///     chat(k) = 2 / (k sqrt(rho_i rho_j)) * Sum_m f_m Hhat_m(k)
///
/// -- the 1/r of c1 cancels the r of the transform, which is why the basis is
/// transformed with sin and not with r sin.
double chat(const std::vector<BasisFn>& b, const std::vector<double>& c,
            double k, double rho_i, double rho_j);

}  // namespace fmsa_sep
