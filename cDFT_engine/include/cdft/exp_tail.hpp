#pragma once
//  cdft::ExpTail1D -- a planar pair kernel that is COMPACT + a finite sum of EXPONENTIALS, applied
//  without a stencil and without truncation.
//
//  ── why this exists ──────────────────────────────────────────────────────
//  FMSA's own mixture Tarazona weight (research/fmsa_mixture_weight) inherits the tail's Yukawa range:
//  its kernels need ~8 sigma to be faithful, against an interaction the engine cuts at 3-4 sigma, and a
//  stencil that long costs 27 % of the weight's accuracy where it is cut and 160 cells of half-width
//  where it is not.  But "long-ranged" and "expensive" are only the same thing for a STENCIL.
//
//  In planar geometry the projection of a Yukawa is an exponential:
//
//      w(r) = A e^{-z r}/r   =>   ubar(s) = 2 pi Int_s^inf r w dr = (2 pi A / z) e^{-z s}
//
//  and the engine's kernel is the CELL INTEGRAL of ubar, so for C e^{-z|s|}
//
//      K(0) = (2C/z) (1 - e^{-z dz/2}),   K(d) = G r^{|d|} for |d| >= 1,
//      r = e^{-z dz},  G = (2C/z) sinh(z dz / 2)
//
//  -- geometric off the centre.  A geometric kernel is summed EXACTLY by two first-order recursions,
//
//      S+_i = r (x_{i-1} + S+_{i-1}),   S-_i = r (x_{i+1} + S-_{i+1}),   out_i = K(0) x_i + G (S+_i + S-_i)
//
//  in O(N) per species pair, with no truncation anywhere: the infinite tail is carried in closed form,
//  including the part that lies outside the box (a fixed exterior contributes x_out r/(1-r); a periodic
//  box wraps, and the wrap is the geometric factor 1/(1 - r^N)).
//
//  So the range question becomes a representation question: get the kernel as "compact + a few
//  exponentials" and its range costs nothing.  Degree 0 of the FMSA weight is exactly of that form (the
//  in-core part is compact and the exterior is the Yukawa sum itself); the higher degrees are not, but
//  their tails are exponential with a few dominant rates, so a short Prony fit puts them here too with
//  an error one can state rather than a cut one cannot.
//
//  ⚠ The same trick applies to FMSA's TAIL convolution itself -- it is the same Yukawa sum -- which is
//  not done here: this class exists for the WEIGHT, and the tail keeps its (breakpoint-aware) stencil.

#include "cdft/backend.hpp"
#include "cdft/grid.hpp"

#include <vector>

namespace cdft {

/// A planar kernel K_ij = (a compact stencil) + Sum_e C_e exp(-z_e |s|), per species pair.
///
/// `compact` follows TailConvolution's layout exactly -- K[(i ns + j)(2 half + 1) + d + half], even in
/// d, the CELL INTEGRAL of the projection -- so a caller that already builds stencils can hand the
/// short-ranged remainder straight in.  The exponentials are given as (C, z) of the PROJECTION ubar,
/// i.e. ubar_ij(s) += C e^{-z |s|}; their moment is 2C/z and it is added to the compact one.
class ExpTail1D : public TailBackend {
public:
    /// ubar_ij(s) += Re[ (c_re + i c_im) exp(-(rate + i omega) |s|) ]
    ///
    /// omega = 0 with c_im = 0 is a plain Yukawa projection, c e^{-rate |s|}, which is what degree 0 of
    /// the FMSA weight is (analytically: its rates ARE the model's own Yukawa rates, reproduced to five
    /// figures by a free fit).  The higher degrees oscillate -- the poles of the weight hierarchy's
    /// inverse are the zeros of a transcendental function, hence complex -- and a damped cosine is the
    /// same recursion in complex arithmetic, which is why they cost nothing extra here.
    struct ExpTerm {
        int i = 0, j = 0;      ///< species pair this term belongs to
        double c = 0.0;        ///< real part of the amplitude
        double rate = 0.0;     ///< decay rate in the planar coordinate, > 0
        double c_im = 0.0;     ///< imaginary part of the amplitude
        double omega = 0.0;    ///< angular frequency; 0 is a pure exponential
    };

    /// `compact_moment` is the compact part's own moment matrix (ns*ns, row-major); each term's own
    /// moment, 2 Re[c / (rate + i omega)], is added to it here, so `moment()` is the whole kernel's.
    ExpTail1D(const Grid1DPlanar& grid, int n_species, double r_cut, int half,
              std::vector<double> compact, std::vector<double> compact_moment,
              std::vector<ExpTerm> terms);

    double r_cut() const override { return r_cut_; }
    double moment(int i, int j) const override {
        return moment_[static_cast<std::size_t>(i) * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)];
    }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;

    /// The same kernel with every pair transposed -- what an adjoint needs when K_ij != K_ji.
    ExpTail1D transposed() const;

    int half_width() const { return half_; }
    const std::vector<ExpTerm>& terms() const { return terms_; }

private:
    const Grid1DPlanar* grid_;
    int ns_ = 0, half_ = 0;
    double r_cut_ = 0.0;
    std::vector<double> compact_;   ///< ns*ns*(2 half + 1), TailConvolution's layout
    std::vector<double> moment_;    ///< ns*ns, compact + exponential
    std::vector<ExpTerm> terms_;
};

}  // namespace cdft
