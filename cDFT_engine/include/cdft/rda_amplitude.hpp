#pragma once
// The single-point rungs' AMPLITUDE rules, for any number of species -- ONE definition, used by `slit` and `mof`.
//
// A single-point quadratic rung can only choose its kernel C (research/open_region_rda/SINGLE_POINT.md section 0),
// and the part of that choice this header owns is the kernel's k = 0 value: a TARGET matrix T_ij, and the FORM by
// which the model's kernel K(.; rho_ref) is brought to it.
//
//   target   kE        T = H_tail(rho_b)                          the rung's compressibility matrix is the model f's own
//            kHalf     T = 1/2 [K0 + H_tail(rho_b)]               midpoint of the kernel's route and f's route
//            kSpan     T = Int_0^1 H_tail(lo + t (hi - lo)) dt    the mean Hessian over a span of bulk densities; by the
//                      fundamental theorem it meets the VECTOR secant condition grad f(hi) - grad f(lo) = T (hi - lo)
//                      exactly, and the residual of that is returned so a quadrature that misses it cannot hide
//   form     kAdd      C_ij = K_ij + beta_ij u_ij ,  beta_ij = (T_ij - K0_ij) / M_ij        (no pole)
//            kMul      C_ij = lambda_ij K_ij      ,  lambda_ij = T_ij / K0_ij               (K0 passes through zero
//                      in a dense fluid: T* = 2.5, rho = 1.05 gives lambda = 6.5 -- kept to reproduce earlier runs)
//
// Everything is a symmetric n x n matrix, row-major.  H and the moments are symmetric to rounding and are symmetrised
// here, because PairScaledTailBackend demands exact symmetry (an asymmetric factor would make the returned gradient
// differ from the gradient of the value, silently).
//
// Why it is a header and not two copies: slit and mof each had their own version of this arithmetic for a day, one
// additive and single-species, the other multiplicative and per-pair, and the comparison table that came out of it
// mixed rules that could not be run on the same system.
#include "cdft/backend.hpp"
#include "cdft/bulk_model.hpp"
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cdft {

enum class RdaTarget { kNone, kE, kHalf, kSpan };
enum class RdaForm { kAdd, kMul };

struct RdaAmplitude {
    std::vector<double> target;     ///< T_ij
    std::vector<double> k0, m;      ///< the kernel's and the bare tail's k = 0 moments, as the BACKENDS hold them
    std::vector<double> scale;      ///< lambda_ij (all 1 in the additive form)
    std::vector<double> add;        ///< beta_ij   (all 0 in the multiplicative form)
    double secant_residual = 0.0;   ///< kSpan only: |T dr - d(grad f)| / |d(grad f)| of the QUADRATURE, before the
                                    ///< symmetric rank-one update that then closes it exactly
};

inline RdaTarget rda_target_from_string(const std::string& s) {
    if (s.empty() || s == "none") return RdaTarget::kNone;
    if (s == "E") return RdaTarget::kE;
    if (s == "half") return RdaTarget::kHalf;
    if (s == "span") return RdaTarget::kSpan;
    throw std::invalid_argument("rda rule is E, half, span or none (got \"" + s + "\")");
}

/// `kernel` and `bare` are the backends the functional will actually convolve with: the rule is about THEIR k = 0
/// values (cut at r_cut, on this grid), which differ from the model's analytic integrals at the 0.2-1 % level.
/// `lo` / `hi` are read by kSpan only; kE and kHalf read the model's reservoir.
inline RdaAmplitude rda_amplitude(const BulkModel& model, const TailBackend& kernel, const TailBackend& bare,
                                  RdaTarget rule, RdaForm form,
                                  const std::vector<double>& lo = {}, const std::vector<double>& hi = {}) {
    const int ns = model.n_species();
    const std::size_t n2 = static_cast<std::size_t>(ns * ns);
    auto at = [ns](int i, int j) { return static_cast<std::size_t>(i * ns + j); };
    RdaAmplitude a;
    a.k0.resize(n2); a.m.resize(n2); a.target.assign(n2, 0.0);
    a.scale.assign(n2, 1.0); a.add.assign(n2, 0.0);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            a.k0[at(i, j)] = 0.5 * (kernel.moment(i, j) + kernel.moment(j, i));
            a.m[at(i, j)]  = 0.5 * (bare.moment(i, j) + bare.moment(j, i));
        }
    if (rule == RdaTarget::kNone) { a.target = a.k0; return a; }

    std::vector<double> rb(static_cast<std::size_t>(ns)), H(n2), r(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
    auto hess = [&](const std::vector<double>& x) {
        if (!model.beta_f_tail_hess(x.data(), H.data()))
            throw std::invalid_argument("rda amplitude rule: the mounted model has no beta_f_tail_hess");
    };
    if (rule == RdaTarget::kE || rule == RdaTarget::kHalf) {
        hess(rb);
        for (std::size_t q = 0; q < n2; ++q) a.target[q] = H[q];
    } else {
        if (static_cast<int>(lo.size()) != ns || static_cast<int>(hi.size()) != ns)
            throw std::invalid_argument("rda amplitude rule 'span' needs one density per species at each end");
        const int nq = (lo == hi) ? 0 : 64;                          // composite Simpson on t in [0, 1]
        for (int q = 0; q <= nq; ++q) {
            const double t = nq ? static_cast<double>(q) / nq : 0.0;
            const double w = nq ? ((q == 0 || q == nq) ? 1.0 : (q % 2 ? 4.0 : 2.0)) / (3.0 * nq) : 1.0;
            for (int i = 0; i < ns; ++i)
                r[static_cast<std::size_t>(i)] = lo[static_cast<std::size_t>(i)]
                    + t * (hi[static_cast<std::size_t>(i)] - lo[static_cast<std::size_t>(i)]);
            hess(r);
            for (std::size_t p = 0; p < n2; ++p) a.target[p] += w * H[p];
        }
        if (nq) {
            std::vector<double> g0(static_cast<std::size_t>(ns)), g1(static_cast<std::size_t>(ns));
            if (model.beta_f_tail_grad(lo.data(), g0.data()) && model.beta_f_tail_grad(hi.data(), g1.data())) {
                double worst = 0.0, big = 0.0;
                for (int i = 0; i < ns; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < ns; ++j)
                        acc += a.target[at(i, j)] * (hi[static_cast<std::size_t>(j)] - lo[static_cast<std::size_t>(j)]);
                    const double want = g1[static_cast<std::size_t>(i)] - g0[static_cast<std::size_t>(i)];
                    worst = std::max(worst, std::fabs(acc - want));
                    big = std::max(big, std::fabs(want));
                }
                a.secant_residual = big > 0.0 ? worst / big : 0.0;
                // Make the secant condition EXACT.  The quadrature (and a Hessian that is the derivative of an
                // interpolant, not of grad f) leaves it at ~1e-6; the Powell-symmetric-Broyden update is the
                // smallest symmetric change that closes it:
                //     T += (r dr^T + dr r^T) / (dr.dr) - (dr.r) dr dr^T / (dr.dr)^2 ,   r = d(grad f) - T dr.
                // For one species it reduces to T = d(grad f) / d(rho), the plain secant.
                std::vector<double> dr(static_cast<std::size_t>(ns)), rr(static_cast<std::size_t>(ns));
                double dd = 0.0, dres = 0.0;
                for (int i = 0; i < ns; ++i) {
                    dr[static_cast<std::size_t>(i)] = hi[static_cast<std::size_t>(i)] - lo[static_cast<std::size_t>(i)];
                    dd += dr[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < ns; ++i) {                        // symmetrise first, so the update starts symmetric
                    for (int j = 0; j < i; ++j) {
                        const double t = 0.5 * (a.target[at(i, j)] + a.target[at(j, i)]);
                        a.target[at(i, j)] = a.target[at(j, i)] = t;
                    }
                }
                for (int i = 0; i < ns; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < ns; ++j) acc += a.target[at(i, j)] * dr[static_cast<std::size_t>(j)];
                    rr[static_cast<std::size_t>(i)] = (g1[static_cast<std::size_t>(i)] - g0[static_cast<std::size_t>(i)]) - acc;
                    dres += rr[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j)
                        a.target[at(i, j)] += (rr[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(j)]
                                             + dr[static_cast<std::size_t>(i)] * rr[static_cast<std::size_t>(j)]) / dd
                                            - dres * dr[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(j)] / (dd * dd);
            }
        }
    }
    for (int i = 0; i < ns; ++i)                                     // symmetrise, then the midpoint if asked
        for (int j = i; j < ns; ++j) {
            double t = 0.5 * (a.target[at(i, j)] + a.target[at(j, i)]);
            if (rule == RdaTarget::kHalf) t = 0.5 * (a.k0[at(i, j)] + t);
            a.target[at(i, j)] = a.target[at(j, i)] = t;
        }
    for (std::size_t q = 0; q < n2; ++q) {
        if (form == RdaForm::kMul) {
            if (a.k0[q] == 0.0) throw std::invalid_argument("rda amplitude, multiplicative form: K0 is zero");
            a.scale[q] = a.target[q] / a.k0[q];
        } else {
            if (a.m[q] == 0.0) throw std::invalid_argument("rda amplitude, additive form: the bare tail's moment is zero");
            a.add[q] = (a.target[q] - a.k0[q]) / a.m[q];
        }
    }
    return a;
}

/// Parse "b00,b01,b11" -- the UPPER TRIANGLE, row-major -- into a symmetric ns x ns matrix.
///
/// For the long-range correction, whose coefficient is per pair: the mismatch between the potential the
/// truth was simulated with and the model's own tail is eps_ij sigma_ij^3 / M_ij weighted, so it does not
/// come out uniform (research/tc_quad_kernel/LRC_PREREG.md).  Upper triangle rather than all ns^2 entries
/// because an asymmetric additive factor would make the returned gradient differ from the gradient of the
/// value, exactly as PairScaledTailBackend refuses -- so the format cannot express the broken case.
inline std::vector<double> rda_pair_upper(const std::string& text, int ns, const char* what) {
    std::vector<double> v;
    for (std::size_t a = 0, b; a <= text.size(); a = b + 1) {
        b = text.find(',', a);
        if (b == std::string::npos) b = text.size();
        const std::string tok = text.substr(a, b - a);
        if (tok.empty()) throw std::invalid_argument(std::string(what) + ": empty entry in \"" + text + "\"");
        v.push_back(std::stod(tok));
        if (b == text.size()) break;
    }
    const std::size_t want = static_cast<std::size_t>(ns) * static_cast<std::size_t>(ns + 1) / 2;
    if (v.size() != want)
        throw std::invalid_argument(std::string(what) + ": " + std::to_string(ns) + " species need "
                                    + std::to_string(want) + " entries (the upper triangle, row-major), got "
                                    + std::to_string(v.size()));
    std::vector<double> m(static_cast<std::size_t>(ns * ns), 0.0);
    std::size_t q = 0;
    for (int i = 0; i < ns; ++i)
        for (int j = i; j < ns; ++j, ++q)
            m[static_cast<std::size_t>(i * ns + j)] = m[static_cast<std::size_t>(j * ns + i)] = v[q];
    return m;
}

/// The backend the rule produces.  `bare` is consumed only by the additive form.
inline std::unique_ptr<TailBackend> apply_rda_amplitude(std::unique_ptr<TailBackend> kernel,
                                                        std::unique_ptr<TailBackend> bare,
                                                        const RdaAmplitude& a, int ns) {
    bool scaled = false, added = false;
    for (double v : a.scale) scaled = scaled || v != 1.0;
    for (double v : a.add) added = added || v != 0.0;
    if (scaled) kernel = std::make_unique<PairScaledTailBackend>(std::move(kernel), ns, a.scale);
    if (added)
        kernel = std::make_unique<SumTailBackend>(
            std::move(kernel), std::make_unique<PairScaledTailBackend>(std::move(bare), ns, a.add));
    return kernel;
}

inline void print_rda_amplitude(const RdaAmplitude& a, int ns, const char* rule_name, RdaForm form, const char* unit) {
    for (int i = 0; i < ns; ++i)
        for (int j = i; j < ns; ++j) {
            const std::size_t q = static_cast<std::size_t>(i * ns + j);
            if (form == RdaForm::kAdd)
                std::printf("      rda rule %s [%d%d]: target %.10f against K0 %.10f %s -> ADD %.10f x u_tail (M %.10f)\n",
                            rule_name, i, j, a.target[q], a.k0[q], unit, a.add[q], a.m[q]);
            else
                std::printf("      rda rule %s [%d%d]: target %.10f against K0 %.10f %s -> amplitude x %.10f\n",
                            rule_name, i, j, a.target[q], a.k0[q], unit, a.scale[q]);
        }
    if (a.secant_residual > 0.0)
        std::printf("      rda rule %s: vector secant condition was %.1e off after quadrature; closed exactly by a symmetric rank-one update\n",
                    rule_name, a.secant_residual);
}

}  // namespace cdft
