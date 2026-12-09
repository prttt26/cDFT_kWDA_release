#pragma once
//  cdft::RefreeMixture -- the compatible core channels of kModelSmth_ModelAllRho_dSmthSet for a MIXTURE
//  (research/cDFT_WDA_weight/ENGINE_REFREE_DESIGN.md §5c; Python reference python/mix_completion.py).
//
//  The finite-rank core tables carry per-pair matrix spectra T_t^{ij} with weights lambda_t(rho).  A functional whose
//  uniform second variation is their kernel at EVERY composition needs, channel by channel, a coefficient matrix that
//  is a symmetrised gradient (Saint-Venant; FMSA's are not, X4).  So:
//
//    1. common scalar basis: the SVD of the stencils K_t^{ij}(d) over rows (t, i <= j), cut at `rank_tol` relative,
//       gives orthonormal scalar stencils V_c and coefficients C, K_t^{ij} = Sum_c C_(t,ij),c V_c;
//       G_c^{ij}(rho) = Sum_t lambda_t(rho) C_(t,ij),c.
//    2. compatible projection: L_c(s) (one component per species) with G~_c = dL_c + dL_c^T,
//         L_c = (exact constant + linear + quadratic part from G_c(0) and dG_c(0)) + a degree 3..D rest fitted by
//         least squares to G_c over the region; D is the LOWEST degree whose kernel-level residual
//         max_{samples, pairs} |G~ - G|_2 / max |G|_2 is below `fit_tol` (refused if none up to `max_degree`).
//       The quadratic part is exact because a linear strain is always compatible:
//         L_j = 1/2 Sum_ik b_jik s_i s_k,  b_jik = 1/2 (a^ij_k + a^jk_i - a^ik_j),  a^ij_k = d_k G^ij(0).
//
//  The region is s_a in [0, hi_a] with Sum_a s_a <= total; evaluation outside it is REFUSED (domain_error), never
//  extrapolated.  Polynomials are in scaled variables x_a = s_a / hi_a for conditioning.
#include "cdft/backend.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cdft {

class SeparableWeights;

/// The 3D side of the refree mixture path, supplied by the application: the core library cannot see the FFT-backed
/// spectral tables, so it reads their |k|-class spectra and builds new diagonal tables through this
/// (cdft::make_refree_spectral in spectrum_tables3d.hpp fills it for a Grid3D).
struct RefreeSpectral {
    std::size_t classes = 0;                 ///< |k| classes M
    std::size_t k0_class = 0;                ///< the class holding k = 0
    std::vector<double> counts;              ///< k-points per class (the SVD's Frobenius weight)
    std::vector<double> class_k;             ///< |k| per class
    /// a table's raw class spectra [(i ns + j) M + c] (no form factor); false if it is not a spectral table
    std::function<bool(const TailBackend&, std::vector<double>&)> rows;
    /// scalar kernels (raw class spectra) on the diagonal of every species, one table each, sharing one batch
    std::function<std::vector<std::unique_ptr<TailBackend>>(int ns, const std::vector<std::vector<double>>&, double)>
        diagonal;
};

struct RefreeRegion {
    std::vector<double> hi;     ///< per-species upper bound of s
    double total = 0.0;         ///< bound on Sum_a s_a (0: none beyond the box)
};

/// A polynomial vector field L: R^ns -> R^ns of total degree <= deg, in x = s / hi.
/// Every monomial's value and derivatives at one point, in s -- shared by all RefreePolyFields on the same basis (same
/// ns, degree and region scale), so the per-cell cost of r channels is one basis evaluation plus r coefficient sums.
struct RefreeMonomials {
    int ns = 0;
    std::size_t terms = 0;
    bool d1 = false, d2 = false, d3 = false;
    std::vector<double> m0, m1, m2, m3;   ///< [t], [t ns + k], [t ns^2 + k ns + l], [t ns^3 + (k ns + l) ns + m]
};

class RefreePolyField {
public:
    RefreePolyField() = default;
    RefreePolyField(int ns, int deg, std::vector<double> hi);
    int ns() const { return ns_; }
    int degree() const { return deg_; }
    std::size_t n_terms() const { return terms_.size(); }
    const std::vector<int>& term(std::size_t t) const { return terms_[t]; }
    double& coef(int comp, std::size_t t) { return coef_[static_cast<std::size_t>(comp) * terms_.size() + t]; }
    double coef(int comp, std::size_t t) const { return coef_[static_cast<std::size_t>(comp) * terms_.size() + t]; }
    /// L_j; dL[k ns + j] = d_k L_j; d2L[(k ns + l) ns + j] = d_k d_l L_j; d3L[((k ns + l) ns + m) ns + j]
    void eval(const double* s, double* L, double* dL, double* d2L, double* d3L) const;
    /// The basis part of eval: every monomial's value and derivatives up to the asked order (d3 implies d2 implies d1)
    void monomials(const double* s, bool d1, bool d2, bool d3, RefreeMonomials& M) const;
    /// The coefficient part of eval, on monomials of the same basis; eval(s, ...) == monomials + accumulate, bit for bit
    void accumulate(const RefreeMonomials& M, double* L, double* dL, double* d2L, double* d3L) const;
    /// Whether two fields share the monomial basis (so one RefreeMonomials serves both)
    bool same_basis(const RefreePolyField& o) const { return ns_ == o.ns_ && deg_ == o.deg_ && hi_ == o.hi_; }
    /// d^n/ds of one monomial (in s), for the fit's design matrix: value and first derivatives only
    void monomial(std::size_t t, const double* s, double* value, double* grad) const;

private:
    int ns_ = 0, deg_ = 0;
    std::vector<double> hi_;
    std::vector<std::vector<int>> terms_;
    std::vector<double> coef_;
};

class RefreeMixture {
public:
    struct Report {
        std::size_t core_tables = 0, rank = 0;
        double reconstruction = 0.0;        ///< max |Sum_c C V_c - K_t^{ij}| / max |K| over the stencils
        std::vector<int> degree;            ///< per channel
        double projection = 0.0;            ///< max over channels of the kernel-level fit residual
        std::size_t samples = 0;
        std::string summary() const;
    };

    /// `stencils[t]` the ns*ns*(2 half + 1) stencils of the t-th CORE table (TailConvolution layout,
    /// [(i ns + j) w + d + half]); `core` their indices into the weights' tables.
    RefreeMixture(const std::vector<std::vector<double>>& stencils, int half, const std::vector<std::size_t>& core,
                  const SeparableWeights& weights, int ns, RefreeRegion region, double rank_tol = 1e-10,
                  double fit_tol = 1e-3, int max_degree = 9, int samples_per_axis = 25);
    /// The general form: each core table's per-pair kernel as a vector of M values ([(i ns + j) M + m]: 1D stencil
    /// cells, or 3D |k| classes), the SVD taken in the norm Sum_m col_weight[m] x_m^2 (3D: the class counts, the
    /// k-point Frobenius norm), and h_c = Sum_m h_vector[m] V_c[m] (1D: all ones, the moment; 3D: the k = 0 class).
    RefreeMixture(const std::vector<std::vector<double>>& rows, std::size_t M, const std::vector<double>& col_weight,
                  const std::vector<double>& h_vector, const std::vector<std::size_t>& core,
                  const SeparableWeights& weights, int ns, RefreeRegion region, double rank_tol = 1e-10,
                  double fit_tol = 1e-3, int max_degree = 9, int samples_per_axis = 25);

    std::size_t rank() const { return V_.size(); }
    int half_width() const { return half_; }
    const std::vector<double>& stencil(std::size_t c) const { return V_[c]; }   ///< M values (1D: 2 half + 1 cells)
    double h(std::size_t c) const { return h_[c]; }                              ///< Sum_d V_c(d)
    const RefreePolyField& L(std::size_t c) const { return L_[c]; }
    const RefreeRegion& region() const { return region_; }
    /// refuses s outside the region (domain_error naming the species and the bound)
    void check_region(const double* s) const;
    /// how far s is outside the region, as the largest relative overshoot (s_a / hi_a - 1, Sum s / total - 1, or
    /// -s_a / hi_a below zero); 0 inside.  Never throws: what a solve's TRIAL iterates use (see Functional).
    double excursion(const double* s) const;
    const Report& report() const { return report_; }

private:
    void build(const std::vector<std::vector<double>>& rows, std::size_t M, const std::vector<double>& col_weight,
               const std::vector<double>& h_vector, const std::vector<std::size_t>& core, const SeparableWeights& weights,
               double rank_tol, double fit_tol, int max_degree, int samples_per_axis);
    int ns_, half_;
    RefreeRegion region_;
    std::vector<std::vector<double>> V_;
    std::vector<double> h_;
    std::vector<RefreePolyField> L_;
    Report report_;
};

}  // namespace cdft
