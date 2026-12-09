#pragma once
//  cdft::MixtureWeightFile -- the exported MIXTURE WDA weight (a MATRIX weight), and the backends it
//  becomes.
//
//  The weight is solved outside the engine (research/mixture_wda_weight for PY hard spheres,
//  research/fmsa_mixture_weight for FMSA's own tail) by demanding that the Curtin-Ashcroft functional
//  reproduce -c^(2)(k; rho) order by order in the density, and exported as
//
//      rhobar_a = Sum_j W_aj(rhobar) (*) rho_j,   W(rhobar) = Sum_alpha rhobar^alpha W^(alpha),
//
//  one `term` block per multi-index (current exporters use |alpha| <= 2), each a RADIAL table W^(alpha)_aj(r) on r = dr .. nr dr,
//  plus (in the "exp" export) `expterm` / `oscterm` lines carrying the tails of the PLANAR PROJECTION
//  ubar(s) = Re[c e^{-zeta |s|}] analytically, with the table holding only the compact remainder.
//
//  This header is where the file format, the MOMENT rule and the kernels live, so the 1D and 3D
//  backends cannot disagree about any of them:
//    * moment rule: Int W^(0)_aj = delta_aj and Int W^(alpha != 0)_aj = 0 -- a uniform fluid must come
//      back unchanged and rhobar must equal rho in the bulk, which the functional checks at
//      construction (Backends::MatrixWeightTerm).  The table's own quadrature misses it slightly, and
//      the difference is restored EXACTLY by a constant inside the core r <= (d_a + d_j)/2 (the engine's
//      own fix for Tarazona's w1).  With exponentials present, the constant restores the REMAINDER:
//      the terms already carry 2 Re[c/zeta] of the moment.
//    * transform: What_aj(k) = 4 pi Int r^2 W_aj(r) sinc(kr) dr as a sum over the SAME radial grid the
//      moment uses, so What_aj(0) is the pinned moment to the last bit; the exponential tails are
//      analytic, 2 Re[c zeta / (zeta^2 + k^2)] (in 3D there is then nothing to truncate at all).
//    * ⚠ the 1D stencil is pinned AGAIN, on its own sum.  The column's moment is 4 pi Sum r^2 w dr and the
//      stencil's is Sum_d Int_cell ubar: two quadratures of one number, and for the compact block of an
//      exponential export -- which carries the tails' -1/r piece -- they differed by 2.1e-2 (the 8 sigma
//      table's 7.6e-4).  Declaring the moment without enforcing it on the object that gets convolved left
//      rhobar != rho at a UNIFORM density by that much, invisible to the functional's construction check,
//      which reads the declared number.  It cost a hard-wall contact theorem of 2.3e-2 and 47 % of the
//      engine's reproduction of the study's own c^(2) metric at eta = 0.2.
//
//  ⚠ An FMSA weight belongs to ONE model, and the `model` line (LJ sigma, epsilon, whether the
//  diameters are given or from the BH rule) says which -- reading a weight built for another case is
//  the mistake it exists to prevent, so a caller that rebuilds the model must require has_model().
//  A hard-sphere export (research/mixture_wda_weight) has no tail and no such line.

#include "cdft/exp_tail.hpp"
#include "cdft/functional.hpp"
#include "cdft/grid.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace cdft {

struct MixtureWeightFile {
    int ns = 0;
    double rcut = 0.0, dr = 0.0, tstar = 0.0;
    int nr = 0;
    std::vector<double> sigma, gauge;               ///< gauge: ns*ns, antisymmetric (Backends::wda_ca_gauge)
    std::vector<double> siglj, eps;                 ///< the `model` line
    int dfix = -1;                                  ///< 1 = diameters given, 0 = the BH rule sets them
    std::vector<std::vector<int>> alpha;            ///< per term
    std::vector<std::vector<double>> w;             ///< per term: nr x (ns*ns), row-major in (a, j)
    std::vector<std::array<double, 3>> reference;   ///< eta, x2, the study's own (untruncated) metric
    std::vector<std::vector<ExpTail1D::ExpTerm>> exp_terms;   ///< per term
    bool has_exp() const;
    /// whether the `model` line was there (required of an FMSA weight, absent from a hard-sphere one)
    bool has_model() const { return dfix >= 0 && siglj.size() == 2 && eps.size() == 2; }
};

/// Read one complete export: exact decimal/integer fields, finite values, positive dimensions,
/// unique term indices (constant first), complete radial rows and tails naming existing terms.
/// The optional binary model record requires a positive tstar. Whitespace and # comments are allowed.
/// False for unreadable or malformed input; out is empty on failure and fully replaced on success.
/// Structural validation does not establish physical fitting accuracy or application model identity.
bool load_mixture_weight_file(const std::string& path, MixtureWeightFile& out);

/// What the moment of term `t`, pair (a, j) must be: I for alpha = 0 and 0 otherwise, minus what that
/// pair's exponential terms already carry.
double mixture_weight_target_moment(const MixtureWeightFile& K, std::size_t t, int a, int j);

/// Term `t`'s radial column for pair (a, j) with the core constant that pins its moment to `target`.
std::vector<double> mixture_weight_pinned_column(const MixtureWeightFile& K, std::size_t t, int a, int j,
                                                 double target);

/// What(k) = 4 pi Sum_i r_i^2 col_i sinc(k r_i) dr of a radial column on the file's own grid (k = 0 is
/// its moment, so a pinned column's moment is exact by construction).
double mixture_weight_column_hat(const std::vector<double>& col, double dr, int nr, double k);
/// The analytic tails of pair (a, j): 2 Re[c zeta / (zeta^2 + k^2)], whose k = 0 value is 2 Re[c/zeta].
double mixture_weight_exp_hat(const std::vector<ExpTail1D::ExpTerm>& terms, int a, int j, double k);

/// The planar backends of every term (Backends::tarazona_matrix), each with its transpose.  With
/// `use_exp` the tails go to cdft::ExpTail1D and the stencil carries the compact remainder only;
/// without it the whole table becomes a stencil (and a file that HAS tails is refused, since dropping
/// them would silently change the weight).
std::vector<Functional::Backends::MatrixWeightTerm> matrix_weight_terms_1d(const Grid1DPlanar& grid,
                                                                          const MixtureWeightFile& K,
                                                                          double r_cut, bool use_exp);

}  // namespace cdft
