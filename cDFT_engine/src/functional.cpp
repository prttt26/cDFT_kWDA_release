#include "cdft/functional.hpp"
#include "cdft/ladder_weights.hpp"
#include "cdft/refree_mixture.hpp"
#include "cdft/radial_poly.hpp"
#include "solver_evaluation.hpp"
#include "projected_join.hpp"

#include <memory>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace cdft {

std::string WdaLadder::summary() const {
    if (requested == 0) return "WDA ladder: none (this rung has no reference table)";
    char b[256];
    if (!window_centre.empty()) {
        std::string w = "cell-RDA window: " + std::to_string(kept()) + " nodes = "
                      + std::to_string(axes[0].size()) + "^" + std::to_string(axes.size())
                      + ", centre/half-width";
        for (std::size_t i = 0; i < window_centre.size(); ++i) {
            std::snprintf(b, sizeof b, " [%zu] %.6g +- %.4g", i, window_centre[i], window_halfwidth[i]);
            w += b;
        }
        return w;
    }
    if (!axes.empty()) {
        std::snprintf(b, sizeof b,
                      "WDA table: TENSOR, %d nodes = %d^%d (one axis per "
                      "species), top %.4g x rho_b (eta %.4g from bulk eta %.4g)",
                      kept(), static_cast<int>(axes[0].size()),
                      static_cast<int>(axes.size()), top_scale(), eta_top, eta_bulk);
        return b;
    }
    std::string s = "WDA ladder: ";
    std::snprintf(b, sizeof b, "%d of %d nodes, top %.4g x rho_b "
                               "(eta %.4g from bulk eta %.4g), ceiling set by %s",
                  kept(), requested, top_scale(), eta_top, eta_bulk,
                  eta_bound ? "eta_max" : "scale_max");
    s += b;
    s += truncated ? "; TRUNCATED -- " + why
                   : "; the model served every node asked for";
    return s;
}

namespace {

/// Lay a tensor grid out from its per-species axes, and ask the model for every
/// node.  Shared by the ladder's tensor table and the cell RDA's window so the node order
/// -- species 0 varying FASTEST, the order `wda_weights` walks its corners in --
/// is written once.
void finish_tensor_table(const BulkModel& model, WdaLadder& L) {
    const int ns = model.n_species();
    std::size_t M = 1;
    for (int i = 0; i < ns; ++i) M *= L.axes[static_cast<std::size_t>(i)].size();
    L.requested = static_cast<int>(M);
    L.node_rho.assign(M * static_cast<std::size_t>(ns), 0.0);
    L.nodes.assign(M, 0.0);
    for (std::size_t m = 0; m < M; ++m) {
        std::size_t r = m;
        double t = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t na = L.axes[static_cast<std::size_t>(i)].size();
            const double x = L.axes[static_cast<std::size_t>(i)][r % na];
            r /= na;
            L.node_rho[m * static_cast<std::size_t>(ns) + static_cast<std::size_t>(i)] = x;
            t += x;
        }
        L.nodes[m] = t;
    }

    // The model is asked in ASCENDING total density, which is its contract
    // -- a tensor grid in its natural order is nowhere near ascending, and
    // an iterative model walks from one solved node to the next.  Only the
    // ORDER of the request changes; every node still gets prepared.
    std::vector<std::size_t> order(M);
    for (std::size_t q = 0; q < M; ++q) order[q] = q;
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t c) { return L.nodes[a] < L.nodes[c]; });
    std::vector<double> tflat;
    tflat.reserve(M * static_cast<std::size_t>(ns));
    for (const std::size_t q : order)
        for (int i = 0; i < ns; ++i)
            tflat.push_back(L.node_rho[q * static_cast<std::size_t>(ns)
                                     + static_cast<std::size_t>(i)]);
    const BulkModel::Readiness trd =
        model.prepare_reference_densities(tflat.data(), static_cast<int>(M));
    // No partial service here.  A prefix of a sorted-by-total list is not a
    // sub-GRID, so there is no smaller tensor table to fall back to -- and
    // silently keeping a ragged one would make the blend read nodes that
    // were never prepared.
    if (trd.served_count(static_cast<int>(M)) < static_cast<int>(M))
        throw std::runtime_error(
            "build_wda_ladder: a tensor table needs every node -- a prefix "
            "of the sorted node list is not a sub-grid, so there is nothing "
            "to truncate to. " + trd.what);
}

}  // namespace

// ── the kMfBulk_ModelWtd_dBulk reference ladder ───────────────────────────────────────
//
// One builder for both geometries.  It used to be two literal copies of
// {0, 0.5, 1, 1.5, 2.5}, which is how a rung ends up checked on one geometry
// and not the other -- the same reason `prepare_reference_densities` is called
// from both.  See the header for why eta sets the ceiling and rho the spacing.
WdaLadder build_wda_ladder(const BulkModel& model, const WdaLadderSpec& spec) {
    const int ns = model.n_species();

    // ── the cell RDA's window: a small tensor grid around one state ────────
    if (!spec.window_centre.empty()) {
        if (spec.window_centre.size() != static_cast<std::size_t>(ns))
            throw std::invalid_argument(
                "build_wda_ladder: the cell-RDA window centre has "
                + std::to_string(spec.window_centre.size()) + " entries for "
                + std::to_string(ns) + " species");
        if (spec.window_nodes < 4 || spec.window_nodes > 64)
            throw std::invalid_argument(
                "build_wda_ladder: window_nodes = " + std::to_string(spec.window_nodes)
                + " -- need at least 4 (a Hermite stencil is four nodes per axis) and "
                  "at most 64 (each node is a whole kernel table, and there are "
                  "nodes^species of them)");
        if (!(spec.window_halfwidth > 0.0) || !(spec.window_floor > 0.0))
            throw std::invalid_argument(
                "build_wda_ladder: the cell-RDA window needs a positive half-width and floor");
        WdaLadder L;
        constexpr double kPiOver6 = 3.14159265358979323846 / 6.0;
        L.axes.assign(static_cast<std::size_t>(ns), {});
        L.window_centre = spec.window_centre;
        L.window_halfwidth.assign(static_cast<std::size_t>(ns), 0.0);
        const int nw = spec.window_nodes;
        for (int i = 0; i < ns; ++i) {
            const double c = spec.window_centre[static_cast<std::size_t>(i)];
            const double rb = model.bulk_density(i), d = model.hs_diameter(i);
            L.eta_bulk += kPiOver6 * rb * d * d * d;
            if (!(c >= 0.0))
                throw std::invalid_argument(
                    "build_wda_ladder: a negative cell-RDA window centre is not a density");
            const double hw = std::max(spec.window_halfwidth * c, spec.window_floor * rb);
            if (!(hw > 0.0))
                throw std::invalid_argument(
                    "build_wda_ladder: species " + std::to_string(i) + " has zero bulk "
                    "density and a zero centre, so its window has no width");
            L.window_halfwidth[static_cast<std::size_t>(i)] = hw;
            // Evenly spaced, and SHIFTED rather than clipped when it would reach
            // below zero: clipping would break the even spacing the exactness
            // argument rests on, and the centre stays inside either way.
            double lo = c - hw;
            if (lo < 0.0) lo = 0.0;
            const double step = 2.0 * hw / (nw - 1);
            for (int k = 0; k < nw; ++k)
                L.axes[static_cast<std::size_t>(i)].push_back(lo + step * k);
        }
        finish_tensor_table(model, L);
        L.requested = L.kept();
        L.scales.clear();
        double eta_top = 0.0;
        for (int i = 0; i < ns; ++i) {
            const double d = model.hs_diameter(i);
            eta_top += kPiOver6 * L.axes[static_cast<std::size_t>(i)].back() * d * d * d;
        }
        L.eta_top = eta_top;
        return L;
    }

    // 64 is not a numerical limit -- it is a cost one.  Every node is a full
    // radial quadrature per pair in 3D, and two OZ solves for an iterative
    // model, so a mistyped n_up buys a run that looks hung rather than an error.
    constexpr int kMaxUp = 64;
    if (spec.n_up < 1 || spec.n_up > kMaxUp)
        throw std::invalid_argument(
            "build_wda_ladder: n_up = " + std::to_string(spec.n_up)
            + " -- need between 1 and " + std::to_string(kMaxUp)
            + " nodes above the bulk. Each one is a whole kernel table (and two "
              "solves, for an iterative model), so this is a cost bound.");
    if (spec.n_down < 1 || spec.n_down > kMaxUp)
        throw std::invalid_argument(
            "build_wda_ladder: n_down = " + std::to_string(spec.n_down)
            + " -- need between 1 and " + std::to_string(kMaxUp)
            + " nodes between 0 and rho_b, on the same cost grounds as n_up.");

    constexpr double kPiOver6 = 3.14159265358979323846 / 6.0;
    WdaLadder L;
    double tot_b = 0.0;
    for (int i = 0; i < ns; ++i) {
        const double r = model.bulk_density(i), d = model.hs_diameter(i);
        tot_b      += r;
        L.eta_bulk += kPiOver6 * r * d * d * d;
    }
    if (!(tot_b > 0.0))
        throw std::invalid_argument(
            "build_wda_ladder: the bulk density is zero, so there is no ray to "
            "tabulate along -- every node would be the same empty state");

    // The reference-composition packing and scale ceilings size the TOTAL
    // density axis. A bent trajectory changes directions below, not this axis;
    // actual node packing is reported separately and readiness is the model's.
    // A bulk already past eta_max is not an error -- the
    // model may well still solve there -- so the ceiling never collapses the
    // ladder onto the bulk; it floors at a margin above and lets the model be
    // the one to refuse.
    const double s_eta = (L.eta_bulk > 0.0) ? spec.eta_max / L.eta_bulk
                                            : std::numeric_limits<double>::infinity();
    double s_top = std::min(spec.scale_max, s_eta);
    L.eta_bound = (s_eta < spec.scale_max);
    if (!(s_top > 1.0)) { s_top = 1.2; L.eta_bound = false; }

    // Below the bulk: LINEAR, and it must contain 0 -- an iterative model has
    // a closed form there (no medium, so c_tail is a difference of two Mayer
    // functions) and geometric spacing can never reach it.
    std::vector<double> scales{0.0};
    for (int k = 1; k <= spec.n_down; ++k)
        scales.push_back(static_cast<double>(k) / (spec.n_down + 1));
    scales.push_back(1.0);
    // Above it: GEOMETRIC at a FIXED RATIO, extended until the ceiling is
    // reached, with the ceiling itself as the last node.  The ratio comes from
    // n_up measured against the default ceiling of 32, so an unretuned ladder
    // is bit-for-bit the old one; a retuned one APPENDS instead of stretching.
    // See WdaLadderSpec::node_ratio for what that is worth.
    constexpr double kRefCeiling = 32.0;
    // min(s_top, 32), not 32: a ceiling BELOW the reference must keep the old
    // behaviour, which packed n_up nodes into whatever range there was and so
    // got FINER as the ceiling fell.  Taking the reference unconditionally
    // would coarsen exactly the dense end, where eta_max holds s_top down and
    // accuracy matters most -- caught by F-22h/F-25c, which is what they are
    // for.  So the ratio is the finer of the two, and the rule reads: never
    // worse than before, and no longer diluted by a widening.
    const double ratio = (spec.node_ratio > 1.0)
        ? spec.node_ratio
        : std::pow(std::min(s_top, kRefCeiling),
                   1.0 / static_cast<double>(spec.n_up));
    {
        // The cost bound from n_up applies to the COUNT that actually gets
        // built, which a high ceiling can now push past what n_up asked for.
        const int cap = 4 * kMaxUp;
        double sc = ratio;
        while (sc < s_top * (1.0 - 1e-12)) {
            // Keep the final slot for the ceiling that is appended below.
            if (static_cast<int>(scales.size()) >= cap - 1) {
                L.truncated = true;
                L.why = "the fixed-ratio ladder hit its node cap of "
                      + std::to_string(cap) + " before reaching the ceiling";
                break;
            }
            scales.push_back(sc);
            sc *= ratio;
        }
        scales.push_back(s_top);
    }
    L.requested = static_cast<int>(scales.size());
    // Strictly ascending -- which the blend requires -- is automatic here and
    // needs no check.  I wrote one, then measured what it would take to fire:
    // with s_top floored at 1.2, neighbours collide only once ln(1.2)/n_up
    // drops under the double epsilon, i.e. n_up ~ 1e15, which the bound above
    // rules out by four orders of magnitude more than necessary.  A guard that
    // cannot fire is an untested branch that reads as protection, so it went.

    // ── the composition each node is built at ─────────────────────────────
    const bool have_ray = !spec.ray_totals.empty();
    if (have_ray) {
        if (spec.ray_comps.size() != spec.ray_totals.size() * static_cast<std::size_t>(ns))
            throw std::invalid_argument(
                "build_wda_ladder: the composition trajectory has "
                + std::to_string(spec.ray_comps.size()) + " components for "
                + std::to_string(spec.ray_totals.size()) + " samples and "
                + std::to_string(ns) + " species");
        for (std::size_t q = 1; q < spec.ray_totals.size(); ++q)
            if (!(spec.ray_totals[q] > spec.ray_totals[q - 1]))
                throw std::invalid_argument(
                    "build_wda_ladder: the composition trajectory must be "
                    "ascending in total density -- it is interpolated on that "
                    "axis, and a repeated or reversed sample makes the lookup "
                    "meaningless rather than merely inaccurate");
        L.bent = true;
    }

    // The composition at total density `t`, as a UNIT-sum direction.  Linear in
    // t between samples, held flat outside them -- extrapolating a composition
    // can leave the simplex, and a negative species density is not a fluid.
    auto direction_at = [&](double t, double* out) {
        double s = 0.0;
        if (!have_ray) {
            for (int i = 0; i < ns; ++i) { out[i] = model.bulk_density(i); s += out[i]; }
        } else {
            const std::size_t nq = spec.ray_totals.size();
            std::size_t q = 0;
            while (q + 1 < nq && spec.ray_totals[q + 1] < t) ++q;
            const double* a = &spec.ray_comps[q * static_cast<std::size_t>(ns)];
            if (q + 1 < nq && t > spec.ray_totals[q]) {
                const double* c = &spec.ray_comps[(q + 1) * static_cast<std::size_t>(ns)];
                const double w = (t - spec.ray_totals[q])
                               / (spec.ray_totals[q + 1] - spec.ray_totals[q]);
                for (int i = 0; i < ns; ++i) { out[i] = (1.0 - w) * a[i] + w * c[i]; s += out[i]; }
            } else {
                for (int i = 0; i < ns; ++i) { out[i] = a[i]; s += out[i]; }
            }
        }
        if (!(s > 0.0)) {   // a sample with no fluid in it names no direction
            for (int i = 0; i < ns; ++i) { out[i] = model.bulk_density(i); s += out[i]; }
        }
        for (int i = 0; i < ns; ++i) out[i] /= s;
    };

    // ── the tensor-product table ──────────────────────────────────────────
    // One axis per species, each the SAME scale ladder times that species'
    // bulk density.  Built that way so the grid contains both pins for free:
    // the origin (every axis at scale 0) and rho_b (every axis at scale 1).
    if (spec.tensor) {
        L.axes.assign(static_cast<std::size_t>(ns), {});
        for (int i = 0; i < ns; ++i)
            for (const double sc : scales)
                L.axes[static_cast<std::size_t>(i)].push_back(sc * model.bulk_density(i));
        finish_tensor_table(model, L);
        L.scales = scales;
        L.eta_top = scales.back() * L.eta_bulk;
        return L;
    }

    std::vector<double> flat, dir(static_cast<std::size_t>(ns));
    flat.reserve(scales.size() * static_cast<std::size_t>(ns));
    for (const double sc : scales) {
        // PINNED at rho_b.  Not a convenience: the functional derives mu from
        // its own bulk limit, so the node at rho_b has to be the model's bulk
        // kernel or the uniform fluid stops being an exact stationary point --
        // and that is the one thing this functional guarantees.  (The origin is
        // pinned too, but trivially: at zero density every direction gives the
        // same empty state.)
        // The axis inserts the reservoir at exactly 1. A distinct ceiling
        // can be only one ulp above it; pinning that neighbour would replace
        // its trajectory direction with the reservoir's composition.
        const bool pinned = (sc == 1.0);
        if (pinned) {
            for (int i = 0; i < ns; ++i) flat.push_back(model.bulk_density(i));
            continue;
        }
        direction_at(sc * tot_b, dir.data());
        for (int i = 0; i < ns; ++i)
            flat.push_back(sc * tot_b * dir[static_cast<std::size_t>(i)]);
    }

    const BulkModel::Readiness rd =
        model.prepare_reference_densities(flat.data(), L.requested);
    const int kept = rd.served_count(L.requested);
    if (kept < L.requested) {
        L.truncated = true;
        if (!L.why.empty()) L.why += "; ";
        L.why += rd.what;
    }

    // ── the two refusals ──────────────────────────────────────────────────
    // Everything else is allowed: a ladder that stops at a spinodal is
    // reporting physics, and refusing the whole run over one node the profile
    // may never reach is the trade this replaced.
    if (kept < 2)
        throw std::runtime_error(
            "Functional: the bulk model can serve " + std::to_string(kept)
            + " of the " + std::to_string(L.requested) + " reference densities "
              "this rung needs, and the blend interpolates between neighbours -- "
              "there are none. " + rd.what);
    if (scales[static_cast<std::size_t>(kept - 1)] < 1.0)
        throw std::runtime_error(
            "Functional: the reference ladder stops BELOW the bulk density "
            "itself, so the uniform limit would be extrapolated -- and an exact "
            "uniform stationary point is the one thing this functional "
            "guarantees. A model that cannot solve at its own rho_b is not a "
            "model with a coarse ladder. " + rd.what);

    L.scales.assign(scales.begin(), scales.begin() + kept);
    for (const double sc : L.scales) L.nodes.push_back(sc * tot_b);
    // The per-node density vectors, taken from the SAME `flat` that was handed
    // to the model.  Recomputing them in the caller is how a table ends up
    // built at a composition the model was never asked to prepare.
    L.node_rho.assign(flat.begin(),
                      flat.begin() + static_cast<std::ptrdiff_t>(kept) * ns);
    // A bent path changes composition, so scaling the reservoir's packing
    // fraction does not describe the actual final prepared state.
    L.eta_top = 0.0;
    for (int i = 0; i < ns; ++i) {
        const double d = model.hs_diameter(i);
        L.eta_top += kPiOver6
            * L.node_rho[static_cast<std::size_t>((kept - 1) * ns + i)] * d * d * d;
    }
    return L;
}

namespace {

// The packing wall, as a value and its first two n3 derivatives.
//
// exp(k (n3 - t)) and its derivatives are k^m times itself, so all three come
// from one exponential.  Guarded at zero stiffness so the default costs an
// integer compare and nothing else.
//
// Past x0 = 300 in the exponent the wall is CONTINUED by exp's second-order
// Taylor polynomial at x0, s = x - x0:
//     v = e0 (1 + s + s^2/2),   dv/dn3 = k e0 (1 + s),   d2v/dn3^2 = k^2 e0
// -- C2 at x0 (not C3), and a pull-back that keeps growing, so a runaway n3 in a
// line search is still pushed back rather than taking the solve to inf.  No
// overflow for CONTROLLED parameters only: e0 s^2 / 2 passes DBL_MAX near
// s ~ 1e89, and inside the domain s <= k (1 - t) - x0, so an absurd k (1e100,
// t = 0, n3 = 0.5) still overflows -- this is not a guarantee for every finite
// (k, t) (theoretical_verification f1b2f03).  The wall is also FINITE at n3 = 1,
// so it bounds nothing there: on a fixed grid the FMT itself can run to -inf as
// n3 -> 1 (see README, "No global lower bound on Omega is claimed").  Until 2026-10-26 the exponent was CLIPPED instead:
// the value went flat at e0 while d and d2 kept k e0 and k^2 e0, so value and
// gradient described different functions there (test_gradient_all,
// n3wall-guard).  Reachable inside the domain n3 < 1 only when k (1 - t) > 300;
// the default k = 80, t = 0.7 peaks at x = 24 and is untouched.  Second order
// suffices here because the domain bounds n3 < 1 (cf. the GPU mfa's TA035,
// whose eta is unbounded and needed the quartic).
struct N3Wall { double v = 0.0, d = 0.0, d2 = 0.0; };
//
// With a packing cap (Functional::set_fmt_n3_cap, TA035's structure) the wall is continued past
// n3 = cap instead by its FOURTH-order Taylor polynomial there, c = k (n3 - cap):
//     v = e_c (1 + c + c^2/2 + c^3/6 + c^4/24),  e_c = exp(k (cap - t))
// -- C^4 at the join, and growing faster than the S^3 the clamped FMT can reach, which is what bounds
// Omega below once n3 >= 1 is allowed (theory repository d2ae674).  cap = 0 leaves the wall as it was.
// The join is C^4 only while the wall left of the cap is the plain exponential, i.e. k (cap - t) <= 300;
// past that the left side is the second-order continuation below and the two sides do not even meet
// (Codex 2026-11-03), so set_fmt_n3_cap refuses such a wall.
inline N3Wall n3_wall(double n3, double threshold, double stiffness, double cap = 0.0) {
    if (!(stiffness > 0.0)) return {};
    if (cap > 0.0 && n3 > cap) {
        const double e = std::exp(stiffness * (cap - threshold)), c = stiffness * (n3 - cap);
        const double p2 = 1.0 + c + 0.5 * c * c;
        const double p3 = p2 + c * c * c / 6.0;
        const double p4 = p3 + c * c * c * c / 24.0;
        return {e * p4, stiffness * e * p3, stiffness * stiffness * e * p2};
    }
    constexpr double kX0 = 300.0;
    const double x = stiffness * (n3 - threshold);
    if (x <= kX0) {
        const double e = std::exp(x);
        return {e, stiffness * e, stiffness * stiffness * e};
    }
    const double e0 = std::exp(kX0), s = x - kX0;
    return {e0 * (1.0 + s + 0.5 * s * s), stiffness * e0 * (1.0 + s), stiffness * stiffness * e0};
}


/// The FMT's view of the weighted densities under a packing cap: n3 -> min(n3, cap) in every
/// prefactor; the wall keeps reading the raw n3.  Returns `n` itself when the cap is off, so the
/// default path evaluates the very same object it always did.
const WeightedDensities& fmt_view(const WeightedDensities& n, double cap, WeightedDensities& tmp) {
    if (!(cap > 0.0)) return n;
    tmp = n;
    for (auto& v : tmp.n3) v = std::min(v, cap);
    return tmp;
}
/// A cell whose FMT is frozen in n3 by the cap: its n3-derivatives of the FMT are zero.
inline bool fmt_capped(double n3, double cap) { return cap > 0.0 && n3 > cap; }

/// The weighted densities at cell q, packed into phi_fmt's scalar convention.
///
/// Phi depends on the vectors ONLY through nv1.nv2 and |nv2|^2, and this
/// reproduces both exactly: nv2_s^2 = |nv2|^2, and nv1_s*nv2_s = (I1/s)*s = I1.
/// So the VALUE is dimension-independent even though the container is not.
///
/// At s = 0 -- a uniform fluid, i.e. the reference state of every bulk gate --
/// I1 vanishes with it and 0 is the right answer.
NAlpha packed(const WeightedDensities& n, std::size_t q) {
    NAlpha p;
    p.n0 = n.n0[q]; p.n1 = n.n1[q]; p.n2 = n.n2[q]; p.n3 = n.n3[q];
    const double s2 = n.nv2[0][q] * n.nv2[0][q] + n.nv2[1][q] * n.nv2[1][q]
                    + n.nv2[2][q] * n.nv2[2][q];
    const double s = std::sqrt(s2);
    const double i1 = n.nv1[0][q] * n.nv2[0][q] + n.nv1[1][q] * n.nv2[1][q]
                    + n.nv1[2][q] * n.nv2[2][q];
    p.nv2 = s;
    p.nv1 = (s > 0.0) ? i1 / s : 0.0;
    return p;
}

/// dPhi/dnv1_a and dPhi/dnv2_a, per component, from
///
///     Phi = -n0 ln(1-n3) + (n1 n2 - nv1.nv2) A + (n2^3 - 3 n2 |nv2|^2) phi
///
/// NOT read off phi_fmt's d[4] and d[5].  Those are derivatives with respect
/// to the PACKED scalars above, whose nv2_s = |nv2| has thrown the sign away:
/// d[4] = -|nv2| A, while the component derivative is -nv2_a A.  In planar
/// geometry the two differ by a sign wherever nv2_z < 0 -- i.e. on one side of
/// every density peak.  This form is also regular at |nv2| = 0, which the
/// chain rule through |nv2| is not.
void vector_adjoint(const WeightedDensities& n, std::size_t q, FmtFlavour fl,
                    WeightedDensities& dphi) {
    const AuxResult a = fmt_aux(n.n3[q], fl);
    for (int c = 0; c < 3; ++c) {
        const auto cc = static_cast<std::size_t>(c);
        dphi.nv1[cc][q] = -n.nv2[cc][q] * a.A;
        dphi.nv2[cc][q] = -n.nv1[cc][q] * a.A - 6.0 * n.n2[q] * n.nv2[cc][q] * a.phi;
    }
}

/// The RSLT q = 3 cubic numerator N(n2, V = |nv2|^2) and the derivatives the gradient
/// and the Hessian need, in w = 1 - t, t = |nv2|^2 / n2^2, u = nv2 / n2 -- so nothing
/// divides by a vanishing n2: |u| < 1 inside the cone, and outside it all is zero.
///   N = n2^3 w^3,  dN/dn2 = 3 n2^2 w^2 (2 - w),  dN/dV = -3 n2 w^2,
///   d2N/dn2^2 = 6 n2 w (2t^2 + t + 1),  d2N/dn2 dV = -3 w (3t + 1),  d2N/dV^2 = 6 w / n2.
/// The component Hessian's outer-product term 4 d2N/dV2 nv2_a nv2_b = 24 w n2 u_a u_b is
/// kept as `outer` and u.  At t = 0 every derivative the component Hessian sees equals
/// Rosenfeld's n2^3 - 3 n2 V (sympy, research/positive_weight/README.md).
struct RsltCubic {
    double N = 0.0, N2 = 0.0, NV = 0.0, N22 = 0.0, N2V = 0.0, outer = 0.0;
    double u[3] = {0.0, 0.0, 0.0};
};

RsltCubic rslt_cubic(const WeightedDensities& n, std::size_t q) {
    RsltCubic c;
    const double n2 = n.n2[q];
    if (!(n2 > 0.0)) return c;
    const double v[3] = {n.nv2[0][q], n.nv2[1][q], n.nv2[2][q]};
    // The cone test on the SCALED vector: every |v_a| < n2 first, then t = |v/n2|^2 < 1.  Testing
    // sqrt(|v|^2) < n2 let |v|^2 underflow to 0 at subnormal n2 (n2 = 2^-1074, v = (2^-540, 0, 0)),
    // pass, and then u = v/n2 = 2^534 overflowed t and gave N = NaN (theory 13f5757, 2026-11-23).
    for (int a = 0; a < 3; ++a)
        if (!(std::fabs(v[a]) < n2)) return c;
    double u[3];
    for (int a = 0; a < 3; ++a) u[a] = v[a] / n2;
    const double t = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    if (!(t < 1.0)) return c;
    for (int a = 0; a < 3; ++a) c.u[a] = u[a];
    const double w = 1.0 - t;
    c.N = n2 * n2 * n2 * w * w * w;
    c.N2 = 3.0 * n2 * n2 * w * w * (2.0 - w);
    c.NV = -3.0 * n2 * w * w;
    c.N22 = 6.0 * n2 * w * (2.0 * t * t + t + 1.0);
    c.N2V = -3.0 * w * (3.0 * t + 1.0);
    c.outer = 24.0 * w * n2;
    return c;
}

/// Phi and every dPhi/dn_alpha (vector ones per component) for FmtCubic::kRslt -- the
/// RSLT twin of phi_fmt + vector_adjoint.  Returns Phi; the n3 wall is the caller's.
double rslt_phi_adjoint(const WeightedDensities& n, std::size_t q, FmtFlavour fl,
                        WeightedDensities& dphi) {
    const AuxResult a = fmt_aux(n.n3[q], fl);
    const RsltCubic c = rslt_cubic(n, q);
    const double log_v = std::log1p(-n.n3[q]);
    double v12 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) v12 += n.nv1[k][q] * n.nv2[k][q];
    const double s12 = n.n1[q] * n.n2[q] - v12;
    dphi.n0[q] = -log_v;
    dphi.n1[q] = n.n2[q] * a.A;
    dphi.n2[q] = n.n1[q] * a.A + c.N2 * a.phi;
    dphi.n3[q] = n.n0[q] / (1.0 - n.n3[q]) + s12 * a.dA + c.N * a.dphi;
    for (std::size_t k = 0; k < 3; ++k) {
        dphi.nv1[k][q] = -n.nv2[k][q] * a.A;
        dphi.nv2[k][q] = -n.nv1[k][q] * a.A + 2.0 * c.NV * n.nv2[k][q] * a.phi;
    }
    return -n.n0[q] * log_v + s12 * a.A + c.N * a.phi;
}

}  // namespace

namespace {

constexpr double kPi = 3.14159265358979323846;

/// Neumaier compensated accumulator.
///
/// Omega is a small difference of large pieces -- here the ideal and the
/// -rho*mu terms each reach ~14 while the total is ~2.2 -- so naive summation
/// over the grid injects n*eps of noise into the VALUE.  That noise is
/// invisible in Omega itself but fatal to any finite-difference check of the
/// gradient, which divides it by 2*dh: it was worth 2e-5 relative, and it grew
/// with box length, which is what identified it.
struct Accum {
    double sum = 0.0, comp = 0.0;
    void operator+=(double v) {
        const double t = sum + v;
        comp += (std::fabs(sum) >= std::fabs(v)) ? (sum - t) + v : (v - t) + sum;
        sum = t;
    }
    double total() const { return sum + comp; }
};

/// Int w_alpha^i d^3r -- the zeroth moments, which are what a UNIFORM density
/// contributes to each weighted density.  Order: n0, n1, n2, n3, nv1, nv2.
inline void weight_moments(double R, double* m) {
    m[0] = 1.0;
    m[1] = R;
    m[2] = 4.0 * kPi * R * R;
    m[3] = (4.0 * kPi / 3.0) * R * R * R;
    m[4] = 0.0;                       // the vector weights are odd
    m[5] = 0.0;
}

/// The constructor-time twin of Functional::uses_cell_scalar(), for code that runs
/// before tail_kind_ is set: both cRDA members, self-consistent and strict.
inline bool cell_rda_rung(TailTreatment t) {
    return t == TailTreatment::kMfScCell_ModelScCell_dCell || t == TailTreatment::kModelScCell_ModelScCell_dCell
        || t == TailTreatment::kMfCell_ModelCell_dCell || t == TailTreatment::kModelCell_ModelCell_dCell;
}

}  // namespace

Functional::Functional(const Grid1DPlanar& grid, const BulkModel& model,
                       const ExternalPotential& vext, FmtFlavour flavour,
                       double r_cut, Boundary::Kind bc, double beta_v_cut,
                       TailTreatment tail_treatment, TailWeight tail_weight,
                       WdaLadderSpec ladder, double n3_wall_threshold,
                       double n3_wall_stiffness, RdaKernelSpec rda, double mf_scale)
    : grid_(&grid), model_(&model), vext_(&vext), flavour_(flavour),
      n3_wall_threshold_(n3_wall_threshold),
      n3_wall_stiffness_(n3_wall_stiffness),
      tail_weight_(tail_weight) {
    // The only place in this file that names a concrete backend or a planar
    // grid.  Everything below is written against WeightBackend/TailBackend.
    if (tail_treatment == TailTreatment::kModelWtd2_Pot_dRho_ResMf)
        throw std::invalid_argument(
            "cdft::Functional: kModelWtd2_Pot_dRho_ResMf needs the model's K0 target and its kappa shape "
            "(Backends::fewda2), which this constructor cannot make -- use the Backends constructor");
    if (tail_treatment == TailTreatment::kCompressSmth_ModelAllRho_dSmthSet
        || tail_treatment == TailTreatment::kModelSmth_ModelAllRho_dSmthSet)
        throw std::invalid_argument(
            "cdft::Functional: " + std::string(name(tail_treatment)) + " is built from a model's fixed tables and closed-form weights, which "
            "this constructor cannot make -- use the Backends constructor (make_finite_rank_rung_1d for FMSA)");
    std::vector<double> diam(static_cast<std::size_t>(model.n_species()));
    for (int i = 0; i < model.n_species(); ++i)
        diam[static_cast<std::size_t>(i)] = model.hs_diameter(i);
    weights_  = std::make_unique<FmtWeights>(grid, diam);
    tail_     = std::make_unique<TailConvolution>(grid, model, r_cut);
    // The mean-field temperature (header, `mf_scale`).  Applied HERE, before anything reads tail_ -- the
    // reservoir, mu_tail_ref_ and f_tail_ref_ below all take its moment, and a scale applied after them would
    // leave the uniform fluid's bookkeeping on the unscaled functional.  Scaling the backend, not beta_u:
    // FmsaBulkModel::beta_u_tail_integral reads its own virtual beta_u_tail for part of its value, so a scaled
    // potential would scale that part twice; and the RDA kernel (kernel_of) and f would move with it.
    if (mf_scale != 1.0) {
        if (tail_treatment != TailTreatment::kModelWtd_Pot_dRho_ResMf)
            throw std::invalid_argument(
                std::string("cdft::Functional: a mean-field temperature (mf_scale, slit tstarmf) is defined on "
                            "kModelWtd_Pot_dRho_ResMf only, whose non-local term and M subtraction cancel on every "
                            "uniform state; on ") + name(tail_treatment) + " it would move the bulk or be ignored");
        if (!(mf_scale > 0.0) || !std::isfinite(mf_scale))
            throw std::invalid_argument("cdft::Functional: mf_scale = T / T_mf must be finite and positive");
        tail_ = std::make_unique<ScaledTailBackend>(std::move(tail_), mf_scale);
        mf_scale_ = mf_scale;
    }
    if (!rda.is_default() && !cdft::uses_bulk_kernel(tail_treatment))
        throw std::invalid_argument(
            std::string("cdft::Functional: an RdaKernelSpec chooses a BULK kernel, and ") + name(tail_treatment)
            + " has none -- it would be accepted and ignored");
    // The strict bulk RDA is the definition, and the definition has no amplitude: its kernel is the model's
    // DCF at rho_r, not brought to any target.  Every amplitude option belongs to the TC-quad-kernel class,
    // which is a different functional -- refused here rather than accepted and quietly changing what the
    // rung's name says.  The reference (rho_r itself) is the one free thing and stays.
    // add_pairs (rdaaddvec) is the per-pair form of add and is refused with it -- it was not, until
    // test_gradient_all's refusal sweep accepted it on this rung (2026-10-20).
    if (bulk_reference_from_model(tail_treatment)
        && (rda.rule != RdaTarget::kNone || rda.scale != 1.0 || rda.add != 0.0 || !rda.add_pairs.empty()))
        throw std::invalid_argument(
            std::string("cdft::Functional: ") + name(tail_treatment) + " is the bulk RDA as DEFINED -- the model's DCF "
            "at rho_r, with rho_r the only free thing.  A target rule, a scale or an added tail (rdaadd or rdaaddvec) changes the "
            "kernel's amplitude, which makes it a different functional (the TC-quad-kernel class); "
            "use kMfBulk_ModelBulk_dBulk (eos=2 dcf=1) with those options.");
    rda_reference_ = rda.reference;
    rda_tail_ = std::make_unique<TailConvolution>(grid, model, r_cut, KernelSource::kRdaKernel, rda.reference);
    if (rda.rule != RdaTarget::kNone) {
        auto bare = std::make_unique<TailConvolution>(grid, model, r_cut);
        rda_report_ = rda_amplitude(model, *rda_tail_, *bare, rda.rule, rda.form, rda.span_lo, rda.span_hi);
        rda_tail_ = apply_rda_amplitude(std::move(rda_tail_), std::move(bare), rda_report_, model.n_species());
    }
    if (rda.scale != 1.0) rda_tail_ = std::make_unique<ScaledTailBackend>(std::move(rda_tail_), rda.scale);
    if (rda.add != 0.0 && !rda.add_pairs.empty())
        throw std::invalid_argument("rdaadd and rdaaddvec are alternatives: give one");
    if (!rda.add_pairs.empty()) {
        const int nsp = model.n_species();
        if (rda.add_pairs.size() != static_cast<std::size_t>(nsp) * static_cast<std::size_t>(nsp))
            throw std::invalid_argument("rdaaddvec: one entry per species pair");
        rda_tail_ = std::make_unique<SumTailBackend>(
            std::move(rda_tail_),
            std::make_unique<PairScaledTailBackend>(std::make_unique<TailConvolution>(grid, model, r_cut),
                                                    nsp, rda.add_pairs));
    } else if (rda.add != 0.0)

        rda_tail_ = std::make_unique<SumTailBackend>(
            std::move(rda_tail_),
            std::make_unique<ScaledTailBackend>(std::make_unique<TailConvolution>(grid, model, r_cut), rda.add));
    // The cRDA rungs read the same ladder, at one global density instead of a
    // field -- so they need the same tables, built the same way.
    // By CLASS, not by member: this was a list of enumerators, and a rung left off it
    // gets M = 0, which deletes its quadratic form in silence (it happened).  Every
    // rung whose kernel is read at a field blends this ladder.
    if (cdft::uses_field_kernel(tail_treatment) || cell_rda_rung(tail_treatment)) {
        // Tabulated along the composition ray, indexed by TOTAL density, as the
        // prototype does.  Not over the full simplex: an N-dimensional table is
        // not affordable, and the reservoir's composition is the only one the
        // reference knows.  A real limitation where species segregate at a
        // wall, stated rather than hidden.
        // Ask FIRST, build second.  The nodes go over ascending, which is the
        // contract BulkModel states, and a model that cannot serve them says so
        // here rather than from inside the quadrature -- where the failure
        // would arrive with a half-built table and no way to name the node.
        wda_ladder_ = build_wda_ladder(model, ladder);

        // Densities read from the LADDER, not recomputed as scale x bulk --
        // once the path bends at rho_b those two stop agreeing, and the table
        // would be built at a composition the model was never prepared for.
        const int nsp = model.n_species();
        for (int m = 0; m < wda_ladder_.kept(); ++m) {
            const std::vector<double> rr(
                wda_ladder_.node_rho.begin() + static_cast<std::ptrdiff_t>(m) * nsp,
                wda_ladder_.node_rho.begin() + static_cast<std::ptrdiff_t>(m + 1) * nsp);
            // ⚠ The rho = 0 node takes the POTENTIAL, not the model's kernel.
            //
            // The seam states the collapse this blend is built on: with no
            // medium for the reference density to attach to, RDA falls back on
            // mean field, so kernel(rho = 0) IS beta_u_tail.  That is exact for
            // MSA -- its closure says c_tail = -beta u at every density -- and
            // NOT exact for PY, HNC or HNCB, whose true zero-density DCF is the
            // Mayer function, differing at second order in beta u.
            //
            // Asking the model there let that second-order difference into the
            // blend's lower end while the functional's bulk reference stayed
            // mean field, and the two ends then belong to different objects.
            // Measured on the hard-wall sum rule: MSA -2.1e-04, and PY, HNC,
            // HNCB all -2.5e-02 -- and forcing this node to -beta u collapsed
            // all three onto MSA's level, 115x to 149x.
            //
            // So the functional CONSTRUCTS the contract rather than hoping the
            // model honours it.  The alternative -- making the models return
            // -beta u at rho = 0 -- would inject physics known to be wrong for
            // three closures to cover an assumption made here.  Gate X-1e
            // measures the models' own deviation and still reports it.
            double tot0 = 0.0;
            for (double v : rr) tot0 += v;
            wda_tables_.push_back(std::make_unique<TailConvolution>(
                grid, model, r_cut,
                tot0 > 0.0 ? KernelSource::kRdaKernel : KernelSource::kPotential,
                rr));
        }
        wda_rho_nodes_ = wda_ladder_.nodes;
        wda_axes_      = wda_ladder_.axes;
        wda_blend_     = ladder.blend;
        if (wda_blend_ == WdaBlend::kSpline) build_spline_weights();
    }
    if (tail_weight == TailWeight::kTarazona) taraz_ = tarazona_weight_stencils_1d(grid, diam);
    init(model, bc, beta_v_cut, tail_treatment);
}

Functional::Functional(const Geometry& grid, const BulkModel& model,
                       const ExternalPotential& vext, FmtFlavour flavour,
                       Backends backends, Boundary::Kind bc, double beta_v_cut,
                       TailTreatment tail_treatment, TailWeight tail_weight, double n3_wall_threshold,
                       double n3_wall_stiffness)
    : grid_(&grid), model_(&model), vext_(&vext), flavour_(flavour),
      n3_wall_threshold_(n3_wall_threshold),
      n3_wall_stiffness_(n3_wall_stiffness),
      weights_(std::move(backends.weights)), tail_(std::move(backends.tail)),
      rda_tail_(std::move(backends.rda_tail)),
      wda_tables_(std::move(backends.wda_tables)),
      sep_weights_(std::move(backends.separable_weights)),
      tail_weight_(tail_weight) {
    rda_reference_ = std::move(backends.rda_reference);
    // Backends INJECTED rather than built here, because the 3D ones live in
    // the optional cdft3d target: the core library must keep building and
    // passing with no FFTW anywhere, so it cannot name them.  The caller is
    // the translation unit that already knows about FFTW.
    wda_rho_nodes_ = std::move(backends.wda_rho_nodes);
    wda_exact_ray_ = backends.wda_exact_ray;
    ray_bands_opt_ = backends.wda_exact_ray_bands;
    if (sep_weights_) sep_weights_->set_closed_form_ray(backends.wda_exact_ray_closed);
    n0min_opts_    = backends.wda_exact_n0min;
    s0_opts_      = backends.wda_exact_s0;
    stationary_opt_ = backends.wda_exact_stationary_gauge;
    refree_shape_  = std::move(backends.refree_shape);
    refree_on_kwda_ = backends.refree_on_kwda;
    refree_diag_ = backends.refree_shape_diagonal;
    refree_ray_reduced_ = backends.refree_ray_reduced;
    fewda2_setup_  = std::move(backends.fewda2);
    refree_region_hi_ = std::move(backends.refree_region_hi);
    refree_region_total_ = backends.refree_region_total;
    refree_spectral_ = std::move(backends.refree_spectral);
    wda_ladder_    = std::move(backends.wda_ladder);
    taraz_         = std::move(backends.tarazona_weights);
    taraz_mat_     = std::move(backends.tarazona_matrix);
    ca_psi_tables_ = backends.wda_ca_psi_from_tables;
    ca_gauge_      = std::move(backends.wda_ca_gauge);
    wda_axes_      = wda_ladder_.axes;
    wda_blend_     = backends.wda_blend;
    if (wda_blend_ == WdaBlend::kSpline) build_spline_weights();

    if (!weights_ || !tail_)
        throw std::invalid_argument("cdft::Functional: weights and tail backends "
                                    "are both required");
    // The optional pieces are checked against the RUNG rather than always, so
    // a caller who does not use them need not build them -- in 3D each table is
    // a full radial quadrature over the whole spectrum, which is not something
    // to pay for unasked.
    if (!rda_tail_ && cdft::uses_bulk_kernel(tail_treatment))
        throw std::invalid_argument(
            "cdft::Functional: kMfBulk_ModelBulk_dBulk/kModelBulk_ModelBulk_dBulk/kModelWtd_ModelBulk_dBulk_ResBulkQuad "
            "need an RDA-kernel tail backend, which was not supplied");
    const bool cell_rda_rung_selected = cell_rda_rung(tail_treatment);
    // The cell RDA reads its tables' weights at ONE state vector through `wda_weights`,
    // which asks the separable weights exactly as it asks the blend -- value,
    // gradient and Hessian in sigma.  A separable rung whose weights are EXACT
    // (the finite-rank closed form) therefore gives the cell RDA with no interpolation
    // at all, which is what the window is measured against.
    if (cdft::uses_field_kernel(tail_treatment) || cell_rda_rung_selected) {
        if (wda_tables_.size() < 2 || wda_tables_.size() != wda_rho_nodes_.size())
            throw std::invalid_argument(
                "cdft::Functional: kMfBulk_ModelWtd_dBulk needs at least two tabulated "
                "kernels and one reference density per kernel");
        // Ascending is required of a PATH, whose blend picks the bracketing
        // pair off this one axis.  A tensor table has no such axis: its nodes
        // are a grid, indexed per species, and their totals are deliberately
        // not ordered.  Checking it there would reject every valid grid.
        //
        // The SEPARABLE rung has neither.  Its tables are basis functions, not states
        // at reference densities, so there is no density to order -- the weights come
        // from `sep_weights_` and this axis is not consulted at all.  Checking it there
        // rejected a rung that has no such array to get wrong.
        if (wda_axes_.empty() && !sep_weights_)
            for (std::size_t m = 1; m < wda_rho_nodes_.size(); ++m)
                if (!(wda_rho_nodes_[m] > wda_rho_nodes_[m - 1]))
                    throw std::invalid_argument(
                        "cdft::Functional: the kMfBulk_ModelWtd_dBulk reference densities must "
                        "be strictly ascending -- the blend interpolates between "
                        "neighbours and would otherwise pick the wrong pair");
        for (const auto& t : wda_tables_)
            if (!t) throw std::invalid_argument(
                "cdft::Functional: a null kMfBulk_ModelWtd_dBulk table was supplied");
    }
    init(model, bc, beta_v_cut, tail_treatment);
}

void Functional::init(const BulkModel& model, Boundary::Kind bc,
                      double beta_v_cut, TailTreatment tail_treatment) {
    // In init(), not in one constructor: there are two, and putting it in one of
    // them refused nothing -- a binary ran to 20000 iterations and a residual of
    // 4.7e-1 with a Hessian that silently returned zero.  Refused rather than
    // approximated: `wda_fluct_hessian` is written for one species (the ray
    // ladder's lambda' is a scalar per cell then); a mixture needs the
    // species-resolved form, which is not written.  A zero Hessian would leave
    // Newton with a direction that is not this functional's curvature.
    if (tail_treatment == TailTreatment::kModelWtd2_Pot_dRho_ResMf) {
        init_fewda2(model);
    } else if (fewda2_setup_) {
        throw std::invalid_argument(std::string("cdft::Functional: Backends::fewda2 is for kModelWtd2_Pot_dRho_ResMf; on ")
                                    + name(tail_treatment) + " it would be accepted and ignored");
    }
    if (tail_treatment == TailTreatment::kModelSmth_ModelSmth_dSmth && model.n_species() != 1)
        throw std::invalid_argument(
            "cdft::Functional: kModelSmth_ModelSmth_dSmth is implemented for ONE species; a mixture needs the "
            "species-resolved lambda derivatives its Hessian does not carry yet "
            "(research/cDFT_WDA_weight/open_region_wda/WDA_FLUCT.md)");
    wda_batch_ = nullptr;
    if (!wda_tables_.empty()) {
        std::size_t idx = 0;
        const TableBatch* b0 = wda_tables_[0]->batch(&idx);
        bool same = b0 && b0->size() == wda_tables_.size();
        for (std::size_t m = 0; same && m < wda_tables_.size(); ++m) {
            std::size_t im = 0;
            same = wda_tables_[m]->batch(&im) == b0 && im == m;
        }
        if (same) wda_batch_ = b0;
    }
    // kMfWtd_NoKernel_NoQuad IS the sphere-weighted member of the family, so a delta
    // weight would not produce a variant of it -- it would produce
    // kMfDeltaW_NoKernel_NoQuad under a name that says otherwise.  Named rather than
    // silently accepted, because the two have very different behaviour (the
    // contact-theorem error is 1.3e-06 against 1.6e-01) and a caller reading
    // "kMfWtd_NoKernel_NoQuad" in a log would have no way to tell which one ran.
    if (tail_weight_ == TailWeight::kTarazona || tail_weight_ == TailWeight::kStretched) {
        if (taraz_.size() != 3)
            throw std::invalid_argument(
                std::string("cdft::Functional: ") + cdft::name(tail_weight_)
                + " needs its three weight kernels w0, w1, w2 (Backends::tarazona_weights, or "
                  "the 1D constructor builds them). kStretched supplies (w0 = the shape, 0, 0), "
                  "which is why it shares this requirement without being the same weight.");
        for (const auto& t : taraz_)
            if (!t) throw std::invalid_argument("cdft::Functional: a null Tarazona weight kernel");
        // kMfWtd_NoKernel_NoQuad applies the weight inside a SYMMETRIC linear operator (W M W), which a
        // nonlinear rhobar is not; its gradient and Hessian would have to be rederived as
        // J^T M rhobar and J^T M J + curvature.  Refused until that is done, not approximated.
        if (tail_treatment == TailTreatment::kMfWtd_NoKernel_NoQuad)
            throw std::invalid_argument(
                "cdft::Functional: kMfWtd_NoKernel_NoQuad with Tarazona's density-dependent weight is "
                "not implemented (its W M W operator assumes a linear weight); use kMfBulk_ModelWtd_dBulk, "
                "kModelWtd_ModelWtd_dBulk_ResWtdQuad, kModelWtd_Pot_dRho_ResMf or kRdaResidual");
    }
    if (tail_weight_ == TailWeight::kTarazonaMatrix) {
        const int nsp = model.n_species();
        if (taraz_mat_.empty())
            throw std::invalid_argument(
                "cdft::Functional: TailWeight::kTarazonaMatrix needs the terms of its weight expansion "
                "(Backends::tarazona_matrix): one per multi-index, the alpha = 0 term first");
        if (tail_treatment == TailTreatment::kMfWtd_NoKernel_NoQuad)
            throw std::invalid_argument(
                "cdft::Functional: kMfWtd_NoKernel_NoQuad with a density-dependent weight is not implemented "
                "(its W M W operator assumes a linear weight)");
        // ── what the map rests on, checked before the first evaluation ──
        //
        // MW-1 the alpha = 0 term comes first and has moment matrix I; every other term has moment
        //      ZERO.  Together they are "a uniform fluid has rhobar = rho", which the bulk limit, the
        //      reservoir and every gate downstream assume.
        // MW-2 `wT` really is the transpose: <y, W x> = <x, W^T y> on two deterministic test fields.
        //      Moments cannot see this -- every density-dependent term has moment zero whichever way
        //      its matrix runs -- and the error is invisible in the value: only the gradient is wrong.
        double worst_i = 0.0, worst_0 = 0.0, worst_sym = 0.0, scale = 0.0;
        for (std::size_t t = 0; t < taraz_mat_.size(); ++t) {
            const auto& term = taraz_mat_[t];
            if (!term.w) throw std::invalid_argument("cdft::Functional: a null kTarazonaMatrix kernel");
            if (static_cast<int>(term.alpha.size()) != nsp)
                throw std::invalid_argument(
                    "cdft::Functional: a kTarazonaMatrix term's alpha must have one exponent per species");
            int degree = 0;
            for (const int e : term.alpha) {
                if (e < 0) throw std::invalid_argument("cdft::Functional: a negative kTarazonaMatrix exponent");
                // Compare before adding: even malformed INT_MAX exponents cannot overflow.
                if (e > 2 - degree)
                    throw std::invalid_argument("cdft::Functional: a kTarazonaMatrix total degree must not exceed two");
                degree += e;
            }
            const bool constant = degree == 0;
            if (t == 0 && !constant)
                throw std::invalid_argument(
                    "cdft::Functional: the first kTarazonaMatrix term must be the alpha = 0 one");
            if (t > 0 && constant)
                throw std::invalid_argument("cdft::Functional: two alpha = 0 kTarazonaMatrix terms");
            for (int i = 0; i < nsp; ++i)
                for (int j = 0; j < nsp; ++j) {
                    const double m = term.w->moment(i, j);
                    if (!std::isfinite(m))
                        throw std::invalid_argument("cdft::Functional: a kTarazonaMatrix moment must be finite");
                    scale = std::max(scale, std::fabs(m));
                    if (constant) worst_i = std::max(worst_i, std::fabs(m - (i == j ? 1.0 : 0.0)));
                    else worst_0 = std::max(worst_0, std::fabs(m));
                }
            // A whole-field adjoint diagnostic, not a proof for every possible backend.
            const Boundary zb = (bc == Boundary::Kind::kPeriodic)
                                    ? Boundary::periodic()
                                    : Boundary::uniform(std::vector<double>(static_cast<std::size_t>(nsp), 0.0));
            const Geometry& gg = *grid_;
            Field x = gg.make_field(nsp, 0.0), y = gg.make_field(nsp, 0.0), Wx, Wty;
            for (int i = 0; i < nsp; ++i)
                for (int k = 0; k < gg.n(); ++k) {
                    x[gg.index(k, i)] = std::sin(0.37 * k + 1.1 * i) + 0.5;
                    y[gg.index(k, i)] = std::cos(0.19 * k - 0.7 * i) + 0.5;
                }
            term.w->convolve(x, zb, Wx);
            (term.wT ? *term.wT : *term.w).convolve(y, zb, Wty);
            if (Wx.size() != x.size() || Wty.size() != y.size())
                throw std::invalid_argument("cdft::Functional: a kTarazonaMatrix convolution returned a wrong field size");
            double lhs = 0.0, rhs = 0.0, nrm = 0.0;
            for (std::size_t q = 0; q < x.size(); ++q) {
                if (!std::isfinite(Wx[q]) || !std::isfinite(Wty[q]))
                    throw std::invalid_argument("cdft::Functional: kTarazonaMatrix convolution fields must be finite");
                lhs += y[q] * Wx[q];
                rhs += x[q] * Wty[q];
                nrm = std::max(nrm, std::fabs(y[q] * Wx[q]));
            }
            // A zero-moment term on a one-cell periodic box is the zero map.
            // Normalize with a unit floor as well as the observed contraction:
            // dividing two rounding residuals there falsely rejects its adjoint.
            const double denominator = std::max(nrm * static_cast<double>(x.size()), 1.0);
            if (!std::isfinite(lhs) || !std::isfinite(rhs) || !std::isfinite(denominator))
                throw std::invalid_argument("cdft::Functional: kTarazonaMatrix adjoint diagnostics must be finite");
            const double defect = std::fabs(lhs - rhs) / denominator;
            if (!std::isfinite(defect))
                throw std::invalid_argument("cdft::Functional: kTarazonaMatrix adjoint defect must be finite");
            worst_sym = std::max(worst_sym, defect);
        }
        if (worst_i > 1e-12)
            throw std::invalid_argument(
                "cdft::Functional: the kTarazonaMatrix alpha = 0 kernel's moment matrix is not the identity ("
                + std::to_string(worst_i) + "), so a uniform fluid would not keep rhobar = rho");
        if (worst_0 > 1e-12 * std::max(scale, 1.0))
            throw std::invalid_argument(
                "cdft::Functional: a density-dependent kTarazonaMatrix kernel has a non-zero moment ("
                + std::to_string(worst_0) + "); rhobar would then leave rho in the bulk");
        if (worst_sym > 1e-12)
            throw std::invalid_argument(
                "cdft::Functional: a kTarazonaMatrix kernel fails the adjoint identity <y, W x> = <x, W^T y> ("
                + std::to_string(worst_sym) + ") -- give the real transpose in `wT`, or leave it null only "
                "when the kernel matrix is symmetric.  The value would not notice; the gradient would.");
    }
    if (tail_treatment == TailTreatment::kMfWtd_NoKernel_NoQuad
        && tail_weight_ == TailWeight::kDelta)
        throw std::invalid_argument(
            "cdft::Functional: kMfWtd_NoKernel_NoQuad with a delta weight IS "
            "kMfDeltaW_NoKernel_NoQuad -- select that rung instead of relabelling it");
    const Geometry& grid = *grid_;
    const int ns = model.n_species(), nc = grid.n();

    // ── the cell RDA: the two things one reference density per cell cannot mean ──
    //
    // Both are refusals of an OBJECT, not of an unimplemented path.
    //
    // (1) A fixed exterior attaches the box to an infinite reservoir.  N = Int rho
    //     and V are then the box's, not the system's, and rhohat would change
    //     with how much reservoir happened to be meshed -- in the limit of a big
    //     enough box it collapses onto an expansion about rho_b (CELL_RDA.md, M6).
    //     A periodic box IS the system, so there the average is intensive.
    // (2) A scalar rhohat carries no composition, and the generalisation to a
    //     mixture is not unique; which one to build is an open decision, not a
    //     detail to default.
    if (cell_rda_rung(tail_treatment)) {
        if (bc != Boundary::Kind::kPeriodic)
            throw std::invalid_argument(
                std::string("cdft::Functional: ") + name(tail_treatment)
                + " needs a PERIODIC box. Its reference density is an average over "
                  "the whole system, and with a fixed exterior the box is attached "
                  "to an infinite reservoir, so neither N nor V is defined -- rhohat "
                  "would depend on how much reservoir was meshed.");
        // A mixture reads its kernel at the BOX composition, which leaves the
        // reservoir ray in any selective pore -- so a ray table would hand it a
        // kernel at the wrong composition.  One scalar rhohat is enough
        // (CELL_RDA.md, MX1-MX3); the table has to be a tensor, in practice the
        // window around the state.
        if (ns > 1 && wda_axes_.empty() && !sep_weights_)
            throw std::invalid_argument(
                std::string("cdft::Functional: ") + name(tail_treatment)
                + " for a MIXTURE needs a TENSOR table (WdaLadderSpec::window_centre, "
                  "or tensor = true) or a separable one. The rung reads its kernel at the box "
                  "composition, and a table along the reservoir ray would supply it at the "
                  "wrong one.");
        if (tail_treatment == TailTreatment::kModelScCell_ModelScCell_dCell
            || tail_treatment == TailTreatment::kModelCell_ModelCell_dCell) {
            std::vector<double> rb0(static_cast<std::size_t>(ns));
            for (int i = 0; i < ns; ++i) rb0[static_cast<std::size_t>(i)] = model.bulk_density(i);
            if (!model.beta_f_tail(rb0.data()))
                throw std::invalid_argument(
                    std::string("cdft::Functional: ") + name(tail_treatment)
                    + " takes f from the model's beta_f_tail, and this model has none at "
                      "its own bulk density. kMfScCell_ModelScCell_dCell / kMfCell_ModelCell_dCell are the "
                      "members that use the functional's own mean-field bulk instead.");
        }
    }

    // A model that carries its own hard-sphere reference constrains which
    // functional it may drive.  Refusing the mismatch here is the whole point:
    // silently accepting it would mean the reservoir, the tail and the DCF came
    // from one FMT flavour while Phi came from another -- two theories averaged
    // together, with nothing in the output to say so.
    if (const auto want = model.hs_reference()) {
        if (*want != flavour_) {
            throw std::invalid_argument(
                std::string("cdft::Functional: FMT flavour mismatch. The bulk model's "
                            "own hard-sphere reference is ") + name(*want)
                + ", but the functional was constructed with " + name(flavour_)
                + ". Either construct the Functional with " + name(*want)
                + ", or build the model on " + name(flavour_) + ".");
        }
    }

    // The same argument for the FORM as for the flavour above.  Kierlik-
    // Rosinberg's four scalar weights reproduce Rosenfeld's Phi with the vector
    // sector identically zero -- but only Rosenfeld's, because KR rests on the
    // closure condition phi = A'/(24 pi), which both White Bears violate.
    //
    // Evaluating a White-Bear Phi on KR weights is the worst kind of wrong: the
    // weighted densities are all finite and plausible, nv1 = nv2 = 0 makes the
    // vector terms vanish quietly, the solver converges, and the answer is a
    // functional nobody chose.  Nothing downstream would notice.
    if (weights_->form() == FmtForm::kScalarLaplacian)
        scalar_coeffs_ = std::make_unique<FmtScalarCoeffs>(flavour_);
    if (weights_->form() == FmtForm::kScalarKR && flavour_ != FmtFlavour::kRosenfeld)
        throw std::invalid_argument(
            std::string("cdft::Functional: the weight backend is in the scalar "
                        "(Kierlik-Rosinberg) form, which reproduces ROSENFELD only -- "
                        "it rests on the closure condition phi = A'/(24 pi), and ")
            + name(flavour_) + " violates it. A scalar White-Bear form exists but "
              "needs two extra Laplacian densities and is not implemented here (see "
              "cpp/research/cDFT_WB_scalarized/). Use FmtFlavour::kRosenfeld with the "
              "scalar form, or the vector form with " + name(flavour_) + ".");

    // BEFORE the bulk limit is derived: the residual correction contributes to
    // mu and f_bulk, and reading a default here would leave the uniform fluid
    // non-stationary.
    tail_kind_ = tail_treatment;
    if (n0min_opts_.on && !kernel_exact_at_every_density())
        throw std::invalid_argument("cdft::Functional: Backends::wda_exact_n0min is a kCompressSmth_ModelAllRho_dSmthSet option; this rung is "
                                    + std::string(name(tail_kind_)));
    if (s0_opts_.on && !kernel_exact_at_every_density())
        throw std::invalid_argument("cdft::Functional: Backends::wda_exact_s0 is a kCompressSmth_ModelAllRho_dSmthSet option; this rung is "
                                    + std::string(name(tail_kind_)));
    if (int(n0min_opts_.on) + int(wda_exact_ray_) + int(s0_opts_.on) > 1)
        throw std::invalid_argument("cdft::Functional: Backends::wda_exact_ray, wda_exact_n0min and wda_exact_s0 are "
                                    "DIFFERENT mixture bulks (MIXTURE_WDA_VERSIONS.md §4.A / §4.B / §4.C) -- choose one");
    refree_ = tail_kind_ == TailTreatment::kModelSmth_ModelAllRho_dSmthSet;
    if (refree_shape_ && !refree_)
        throw std::invalid_argument("cdft::Functional: Backends::refree_shape is the route shape of "
                                    "kModelSmth_ModelAllRho_dSmthSet; this rung is " + std::string(name(tail_kind_)));
    if (refree_) {
        // Phase 1 (ENGINE_REFREE_DESIGN.md §5): one species, a linear weight, the ray bulk.  A mixture needs the
        // compatible projection of the core channels first; the wdaexact mixture bulks are other functionals.
        // a MIXTURE takes the compatible-projection path (ENGINE_REFREE_DESIGN.md §5c): 1D planar stencils, or a 3D
        // grid's spectral tables through Backends::refree_spectral
        const bool on_kwda = refree_on_kwda_ && n_species() > 1;
        if (n_species() > 1 && !on_kwda && !dynamic_cast<const Grid1DPlanar*>(grid_) && !refree_spectral_)
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet for a mixture off the 1D planar grid "
                                        "needs Backends::refree_spectral (cdft::make_refree_spectral for a Grid3D)");
        if (on_kwda) {
            // the mixture kWDAfe ON kWDA (Backends::refree_on_kwda): kWDA's own mixture bulk is required -- it is f_K
            if (int(n0min_opts_.on) + int(wda_exact_ray_) != 1 || s0_opts_.on || stationary_opt_)
                throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet on kWDA (a mixture) needs exactly "
                                            "one kWDA mixture bulk, wda_exact_n0min or wda_exact_ray (its f is f_K), and no s0 / "
                                            "stationary gauge");
            if (!refree_shape_ && !refree_diag_)
                throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet on kWDA (a mixture) needs "
                                            "Backends::refree_shape: the default S = w * w would differ by species (the weight "
                                            "has radius d_i), and Phi_R's second variation is S df'' only for ONE common S "
                                            "(or ask for the diagonal shape explicitly: Backends::refree_shape_diagonal)");
        } else if (n0min_opts_.on || wda_exact_ray_ || s0_opts_.on || stationary_opt_) {
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet takes none of the wdaexact mixture "
                                        "options (ray, n0min, s0, stationary gauge) unless built on kWDA (Backends::refree_on_kwda)");
        }
        if (refree_diag_ && n_species() > 1 && !on_kwda)
            throw std::invalid_argument("cdft::Functional: Backends::refree_shape_diagonal is a mode of the mixture kWDAfe on "
                                        "kWDA (Backends::refree_on_kwda)");
        if (weight_uses_smooth_state())
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs a linear weight (its route "
                                        "add-on is not written for a density-dependent smoothing)");
        if (kernel_local_)
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet has no localised-kernel variant");
        {
            // the route add-on reads f_E with its ANALYTIC gradient, Hessian and third partials: ask the model now,
            // at its own bulk, rather than fail at the first evaluation
            const int ns = n_species();
            std::vector<double> rb(static_cast<std::size_t>(ns)), g(static_cast<std::size_t>(ns)),
                h(static_cast<std::size_t>(ns * ns)), t3(static_cast<std::size_t>(ns * ns * ns));
            for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
            if (!model.beta_f_tail(rb.data()) || !model.beta_f_tail_grad(rb.data(), g.data())
                || !model.beta_f_tail_hess(rb.data(), h.data()) || !model.beta_f_tail_third_piece(rb.data(), t3.data()))
                throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the model's beta_f_tail with "
                                            "its ANALYTIC gradient, Hessian and third partials; this model does not supply them all");
        }
        if (refree_shape_) {
            for (int i = 0; i < n_species(); ++i)
                for (int j = 0; j < n_species(); ++j) {
                    const double m = refree_shape_->moment(i, j);
                    if (std::fabs(m - (i == j ? 1.0 : 0.0)) > 1e-10)
                        throw std::invalid_argument("cdft::Functional: Backends::refree_shape must be diagonal with "
                                                    "S(0) = 1 per species; moment(" + std::to_string(i) + ","
                                                    + std::to_string(j) + ") = " + std::to_string(m));
                }
            // diagonal as a KERNEL, not only in its moments (checks 2026-11-29): an impulse in species j must give
            // nothing in any other species, at any distance
            if (n_species() > 1) {
                const int ns = n_species(), nc = grid_->n();
                for (int j = 0; j < ns; ++j) {
                    Field imp = grid_->make_field(ns, 0.0), out;
                    imp[grid_->index(0, j)] = 1.0;
                    refree_shape_->convolve(imp, Boundary::periodic(), out = imp);
                    double off = 0.0, on = 0.0;
                    for (int k = 0; k < nc; ++k)
                        for (int i = 0; i < ns; ++i)
                            (i == j ? on : off) = std::max(i == j ? on : off, std::fabs(out[grid_->index(k, i)]));
                    if (off > 1e-12 * std::max(on, 1e-300))
                        throw std::invalid_argument("cdft::Functional: Backends::refree_shape must be diagonal in species; "
                                                    "an impulse in species " + std::to_string(j) + " reaches another "
                                                    "species (relative " + std::to_string(off / std::max(on, 1e-300)) + ")");
                }
            }
        }
    }
    if (refree_ && n_species() > 1 && !refree_on_kwda_) setup_refree_mixture();
    else if (kernel_exact_at_every_density()) check_wda_exact();
    if (refree_ && n_species() > 1 && refree_on_kwda_ && !proj_ && refree_ray_reduced_ && sep_weights_)
        ray_bulk_ready_ = sep_weights_->prepare_ray_bulk(n_species(), wda_mom_.data());
    if (refree_ && n_species() > 1 && refree_on_kwda_ && !refree_diag_) {
        // ONE route shape for all species (Backends::refree_on_kwda; not the explicit diagonal mode, which is per species
        // by design): convolve the same impulse as every species and
        // compare -- S df'' needs S to commute with df'', i.e. be the same scalar kernel for every species
        if (!refree_shape_)   // a clear refusal, not a null dereference (checks 2026-11-29: the guard above is the only door)
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet on kWDA needs ONE route shape S "
                                        "(Backends::refree_shape), or the explicit diagonal mode");
        const int ns = n_species(), nc = grid_->n();
        Field imp = grid_->make_field(ns, 0.0), out;
        for (int i = 0; i < ns; ++i) imp[grid_->index(0, i)] = 1.0;
        refree_shape_->convolve(imp, Boundary::periodic(), out = imp);   // a property of the kernel, not the boundary
        double worst = 0.0, scale = 0.0;
        for (int k = 0; k < nc; ++k)
            for (int i = 1; i < ns; ++i) {
                worst = std::max(worst, std::fabs(out[grid_->index(k, i)] - out[grid_->index(k, 0)]));
                scale = std::max(scale, std::fabs(out[grid_->index(k, 0)]));
            }
        if (worst > 1e-12 * std::max(scale, 1e-300))
            throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet on kWDA needs ONE route shape S for "
                                        "all species; the supplied shape differs by species (relative " +
                                        std::to_string(worst / std::max(scale, 1e-300)) + ")");
    }
    if (f_is_a_model_ray() && ca_psi_tables_) {
        // psi then comes from the tables' own ray free energy, so the tables and their closed-form
        // weights are REQUIRED, and their moments -- which is all K0 needs -- are cached here rather
        // than found missing in the first per-cell call.
        if (wda_tables_.empty() || !sep_weights_ || sep_weights_->size() != wda_tables_.size())
            throw std::invalid_argument(
                "cdft::Functional: kRayWtd_NoKernel_NoQuad with Backends::wda_ca_psi_from_tables needs the kernel tables "
                "(wda_tables) and one closed-form weight per table (separable_weights): psi is the "
                "compressibility route of THAT kernel, which is what a density-dependent weight is solved "
                "against.  Without them, use the model's beta_f_tail (the default).");
        const int nsp = model.n_species();
        const std::size_t ns2 = static_cast<std::size_t>(nsp) * static_cast<std::size_t>(nsp);
        wda_mom_.resize(wda_tables_.size() * ns2);
        for (std::size_t t = 0; t < wda_tables_.size(); ++t)
            for (int i = 0; i < nsp; ++i)
                for (int j = 0; j < nsp; ++j)
                    wda_mom_[t * ns2 + static_cast<std::size_t>(i * nsp + j)] = wda_tables_[t]->moment(i, j);
    }

    diam_.assign(static_cast<std::size_t>(ns), 0.0);
    for (int i = 0; i < ns; ++i) diam_[static_cast<std::size_t>(i)] = model.hs_diameter(i);


    if (const auto range = model.tail_range()) {
        if (*range > tail_->r_cut() * (1.0 + 1e-12))
            throw std::invalid_argument(
                "cdft::Functional: r_cut = " + std::to_string(tail_->r_cut())
                + " is shorter than the model's own tail range "
                + std::to_string(*range)
                + ". The convolution would truncate a second time and silently "
                  "solve a different model -- and with a shifted tail the cutoff "
                  "is part of the potential. Give the Functional an r_cut at "
                  "least as large, or build the model with a shorter one.");
    }

    std::vector<double> rb(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model.bulk_density(i);
    boundary_ = (bc == Boundary::Kind::kPeriodic) ? Boundary::periodic()
                                                  : Boundary::wall_below(rb);

    // The residual correction is part of the functional, so it is part of the
    // bulk limit the reservoir is derived from.  At a uniform density rhobar
    // == rho exactly (normalised weight), so this is just Delta f(rho_b).
    std::vector<double> res_mu(static_cast<std::size_t>(ns), 0.0);
    double res_f = 0.0;

    // The RDA reference: the tail chemical potential of the MEAN FIELD at
    // rho_b.  With the default kernel this makes RDA collapse onto mean field
    // exactly -- the linear term cancels the shift term term for term.
    // The density SCALE below which the f_tail'' fallback stops shrinking its step (see
    // hessian_vector's residual block, and residual_delta_grad): the reservoir's total density.
    {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) tot += rb[static_cast<std::size_t>(i)];
        fd_rho_scale_ = tot > 0.0 ? tot : 1e-8;
    }
    mu_tail_ref_.assign(static_cast<std::size_t>(ns), 0.0);
    for (int i = 0; i < ns; ++i) {
        double acc = 0.0;
        for (int j = 0; j < ns; ++j) acc += rb[static_cast<std::size_t>(j)] * tail_->moment(i, j);
        mu_tail_ref_[static_cast<std::size_t>(i)] = acc;
    }
    f_tail_ref_ = 0.0;
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            f_tail_ref_ += 0.5 * rb[static_cast<std::size_t>(i)] * rb[static_cast<std::size_t>(j)]
                         * tail_->moment(i, j);
    // The strict bulk RDA's zeroth- and first-order coefficients are the MODEL's, not the mean field's, and they
    // are read at the density the kernel is read at -- rho_r, which is the reservoir unless the caller placed it
    // elsewhere (RdaKernelSpec::reference / Backends::rda_reference):
    //
    //   F = V f_E(rho_r) + mu_E(rho_r) (N - rho_r V) + 1/2 Int Int (rho - rho_r) K(rho_r) (rho - rho_r)
    //
    // The code below expands about the RESERVOIR (d = rho - rho_b, no coupling to the exterior), and that is the
    // same functional: a quadratic functional restated about another point is the same functional with the
    // coefficients moved -- with delta = rho_b - rho_r,
    //
    //   f_ref  = f_E(rho_r) + mu_E . delta + 1/2 delta . K0 . delta       (the quadratic's own value at rho_b)
    //   mu_ref = mu_E(rho_r) + K0 . delta                                 (and its own slope)
    //
    // so at rho_r = rho_b these are f_E(rho_b) and mu_E(rho_b) exactly, and elsewhere they are what a
    // reservoir read off THIS functional has to carry for the uniform fluid to stay stationary.  The profile
    // cannot tell either way -- A is a constant and b_i shifts mu_i, and the reservoir shifts with it -- so it
    // depends on rho_r through the kernel alone; Omega, P and mu can.
    if (bulk_reference_from_model(tail_kind_)) {
        std::vector<double> rr(rb);
        if (!rda_reference_.empty()) {
            if (static_cast<int>(rda_reference_.size()) != ns)
                throw std::invalid_argument(
                    "cdft::Functional: kModelBulk_ModelBulk_dBulk's rho_r takes one density per species");
            rr = rda_reference_;
        }
        const auto fE = model.beta_f_tail(rr.data());
        if (!fE)
            throw std::invalid_argument(
                "cdft::Functional: kModelBulk_ModelBulk_dBulk takes f and mu from the model's tail free energy AT rho_r "
                "(the reservoir unless rdaref/rdarefvec moved it), and this model has none there (the two-phase gap, "
                "or no beta_f_tail at all).  There is no placeholder that would still be the definition -- use "
                "kMfBulk_ModelBulk_dBulk, which takes them from the mean field, or move rho_r.");
        std::vector<double> muE(static_cast<std::size_t>(ns), 0.0);
        if (!model.beta_f_tail_grad(rr.data(), muE.data())) {
            // A model without an analytic gradient: central differences of its own value.  Only rho_r is
            // asked, once, so the 1e-10-ish floor costs nothing that matters.
            std::vector<double> r(rr);
            for (int i = 0; i < ns; ++i) {
                const double h = 1e-5 * std::max(rr[static_cast<std::size_t>(i)], 1e-8);
                r[static_cast<std::size_t>(i)] = rr[static_cast<std::size_t>(i)] + h;
                const auto fp = model.beta_f_tail(r.data());
                r[static_cast<std::size_t>(i)] = rr[static_cast<std::size_t>(i)] - h;
                const auto fm = model.beta_f_tail(r.data());
                r[static_cast<std::size_t>(i)] = rr[static_cast<std::size_t>(i)];
                if (!fp || !fm)
                    throw std::invalid_argument(
                        "cdft::Functional: kModelBulk_ModelBulk_dBulk needs mu_E = grad f_E at rho_r, "
                        "and the model has no analytic gradient and no free energy on one side of it.");
                muE[static_cast<std::size_t>(i)] = (*fp - *fm) / (2.0 * h);
            }
        }
        // K0(rho_r): the backend's own k = 0 value, i.e. the kernel that is actually convolved with.
        f_tail_ref_ = *fE;
        for (int i = 0; i < ns; ++i) {
            const double di = rb[static_cast<std::size_t>(i)] - rr[static_cast<std::size_t>(i)];
            double mu = muE[static_cast<std::size_t>(i)];
            f_tail_ref_ += muE[static_cast<std::size_t>(i)] * di;
            for (int j = 0; j < ns; ++j) {
                const double dj = rb[static_cast<std::size_t>(j)] - rr[static_cast<std::size_t>(j)];
                mu += rda_tail_->moment(i, j) * dj;
                f_tail_ref_ += 0.5 * di * rda_tail_->moment(i, j) * dj;
            }
            mu_tail_ref_[static_cast<std::size_t>(i)] = mu;
        }
    }

    // ── the reservoir, from this functional's own bulk limit ─────────────
    NAlpha nb;
    for (int i = 0; i < ns; ++i) {
        double m[6];
        weight_moments(0.5 * model.hs_diameter(i), m);
        nb.n0 += rb[static_cast<std::size_t>(i)] * m[0];
        nb.n1 += rb[static_cast<std::size_t>(i)] * m[1];
        nb.n2 += rb[static_cast<std::size_t>(i)] * m[2];
        nb.n3 += rb[static_cast<std::size_t>(i)] * m[3];
    }
    const PhiResult pb = phi_fmt(nb, flavour_);

    mu_.assign(static_cast<std::size_t>(ns), 0.0);
    double f_ex_mf = 0.0;
    // kCompressSmth_ModelAllRho_dSmthSet's bulk tail is ITS OWN f -- the compressibility route of K -- not the mean field
    std::vector<double> exact_mu(static_cast<std::size_t>(ns), 0.0);
    double exact_f = 0.0;
    if (kernel_exact_at_every_density()) wda_exact_bulk(rb.data(), &exact_f, exact_mu.data(), nullptr);
    // kRayWtd_NoKernel_NoQuad: a uniform fluid IS the model's f_tail (Euler along the ray), so the reservoir is the
    // model's own -- and the model must be able to answer, which is checked here rather than per cell.
    std::vector<double> ca_mu(static_cast<std::size_t>(ns), 0.0);
    double ca_f = 0.0;
    if (f_is_a_model_ray() && ca_psi_tables_) {
        // the reservoir is the tables' own ray free energy -- exactly kCompressSmth_ModelAllRho_dSmthSet's bulk
        wda_exact_bulk(rb.data(), &ca_f, ca_mu.data(), nullptr);
    } else if (f_is_a_model_ray()) {
        const auto ft = model.beta_f_tail(rb.data());
        std::vector<double> hh(static_cast<std::size_t>(ns) * ns, 0.0);
        if (!ft || !model.beta_f_tail_grad(rb.data(), ca_mu.data())
            || !model.beta_f_tail_hess(rb.data(), hh.data()))
            throw std::invalid_argument(
                "cdft::Functional: kRayWtd_NoKernel_NoQuad is the model's own tail free energy weighted by rhobar, so it "
                "needs beta_f_tail with its ANALYTIC gradient and Hessian; this model supplies "
                + std::string(ft ? "the value" : "nothing") + ". Use kModelWtd_Pot_dRho_ResMf or a kernel rung instead.");
        ca_f = *ft;
    }
    // the gauge is checked for every model-ray route, the tables route included (it used to be checked only on the
    // f_tail route, which is also why its loss on the tables route went unnoticed)
    if (f_is_a_model_ray()) {
        if (!ca_gauge_.empty()) {
            if (ca_gauge_.size() != static_cast<std::size_t>(ns) * ns)
                throw std::invalid_argument("cdft::Functional: kRayWtd_NoKernel_NoQuad's gauge must be n_species^2 entries");
            double worst = 0.0, scale = 0.0;
            for (int a = 0; a < ns; ++a)
                for (int b = 0; b < ns; ++b) {
                    const double g1 = ca_gauge_[static_cast<std::size_t>(a * ns + b)];
                    worst = std::max(worst, std::fabs(g1 + ca_gauge_[static_cast<std::size_t>(b * ns + a)]));
                    scale = std::max(scale, std::fabs(g1));
                }
            if (worst > 1e-12 * std::max(scale, 1.0))
                throw std::invalid_argument(
                    "cdft::Functional: kRayWtd_NoKernel_NoQuad's gauge must be ANTISYMMETRIC (its symmetric part would change "
                    "f_ex itself, not just the functional off the bulk)");
        }
    }
    for (int i = 0; i < ns; ++i) {
        double m[6];
        weight_moments(0.5 * model.hs_diameter(i), m);
        double mu = std::log(rb[static_cast<std::size_t>(i)]);
        for (int q = 0; q < 6; ++q) mu += m[q] * pb.d[static_cast<std::size_t>(q)];
        if (kernel_exact_at_every_density())
            mu += exact_mu[static_cast<std::size_t>(i)];
        else if (f_is_a_model_ray())
            mu += ca_mu[static_cast<std::size_t>(i)];
        else if (quad_about_zero()) {
            // The quadratic form is built on rho, so at a uniform density it does NOT
            // vanish: it supplies base(rho) = 1/2 K0(rho) rho^2, and the residual then
            // adds f_model - base.  The reservoir has to carry the same two pieces or
            // mu and f are derivatives of different functionals.
            std::vector<double> bg(static_cast<std::size_t>(ns), 0.0);
            residual_baseline_grad(rb.data(), bg.data());
            mu += bg[static_cast<std::size_t>(i)];
        } else if (quad_on_smoothed_fluctuation()) {
            // Nothing.  WdaFluct's tail at a uniform state is f_model(rho) and nothing
            // else -- its quadratic form is built on rho - w*rho, which is zero
            // there -- so the whole tail chemical potential arrives below through
            // the residual channel, whose baseline for this rung is zero.  Adding
            // the mean-field moment here would count a term the functional does
            // not have, and the uniform fluid would stop being stationary.
        } else if (bulk_reference_from_model(tail_kind_)) {
            // The reservoir carries the SAME first-order coefficient the functional does, so the
            // uniform fluid at rho_b stays stationary; this is mu_E(rho_b), not M rho_b.
            mu += mu_tail_ref_[static_cast<std::size_t>(i)];
        } else
            for (int j = 0; j < ns; ++j)
                mu += rb[static_cast<std::size_t>(j)] * tail_->moment(i, j);
        // The wall is in f_bulk_ below, so it has to be in mu too: mu_i is
        // d(beta f)/d rho_i, and the wall depends on rho_i through n3 alone,
        // hence dw/dn3 * dn3/drho_i = w.d * m[3].  Without this, mu and f are
        // derivatives of DIFFERENT functionals -- the uniform fluid stops being
        // the stationary point, and beta P = Sum rho mu - f inherits the error.
        // Negligible for a dilute reservoir (n3 = 0.017 here gives 1e-22) and
        // not negligible at all for a dense one.  Gated by test_newton N-2b.
        mu += n3_wall(nb.n3, n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d * m[3];
        mu_[static_cast<std::size_t>(i)] = mu;
    }
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            f_ex_mf += 0.5 * rb[static_cast<std::size_t>(i)]
                     * rb[static_cast<std::size_t>(j)] * tail_->moment(i, j);
    if (kernel_exact_at_every_density()) f_ex_mf = exact_f;
    if (f_is_a_model_ray()) f_ex_mf = ca_f;
    // The twin of the mu branch above: f_E(rho_b), the zeroth-order coefficient the value below carries.
    if (bulk_reference_from_model(tail_kind_)) f_ex_mf = f_tail_ref_;
    // The twin of the mu branch above, and for the same reason.
    if (quad_on_smoothed_fluctuation()) f_ex_mf = 0.0;
    if (quad_about_zero()) f_ex_mf = residual_baseline(rb.data());

    double f_id = 0.0;
    for (int i = 0; i < ns; ++i) {
        const double r = rb[static_cast<std::size_t>(i)];
        f_id += (r > 0.0) ? r * (std::log(r) - 1.0) : 0.0;
    }
    // the wall enters the BULK too, or the uniform fluid stops being the
    // stationary point the whole functional is anchored on
    f_bulk_ = f_id + pb.phi + f_ex_mf
            + n3_wall(nb.n3, n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).v;
    if (has_residual()) {
        residual_delta_grad(rb.data(), res_mu.data());
        for (int i = 0; i < ns; ++i)
            mu_[static_cast<std::size_t>(i)] += res_mu[static_cast<std::size_t>(i)];
        res_f = residual_delta(rb.data());
        f_bulk_ += res_f;
    }
    // The cell RDA's uniform limit is its f source's f EXACTLY (CELL_RDA.md, M2): rhohat =
    // rho there, so beta F_tail = V f(rho) and mu_tail = f'(rho).  For
    // kMfScCell_ModelScCell_dCell that source IS the mean field already written above, so
    // only kModelScCell_ModelScCell_dCell swaps it -- through cell_rda_f, the same function the
    // evaluation reads, so the reservoir and the profile cannot use two psi.
    // The cRDA has the same uniform limit (Phi = 0, sigma = rho).
    if (cell_f_from_model()) {
        double fm = 0.0;
        std::vector<double> gm(static_cast<std::size_t>(ns), 0.0);
        cell_rda_f(rb.data(), 1, &fm, gm.data(), nullptr, nullptr);
        double fmf = 0.0;
        for (int i = 0; i < ns; ++i) {
            double gmf = 0.0;
            for (int j = 0; j < ns; ++j) {
                gmf += rb[static_cast<std::size_t>(j)] * tail_->moment(i, j);
                fmf += 0.5 * rb[static_cast<std::size_t>(i)] * rb[static_cast<std::size_t>(j)] * tail_->moment(i, j);
            }
            mu_[static_cast<std::size_t>(i)] += gm[static_cast<std::size_t>(i)] - gmf;
        }
        f_bulk_ += fm - fmf;
    }


    // Euler: beta P = Sum rho_i beta mu_i - beta f.
    p_bulk_ = 0.0;
    for (int i = 0; i < ns; ++i)
        p_bulk_ += rb[static_cast<std::size_t>(i)] * mu_[static_cast<std::size_t>(i)];
    p_bulk_ -= f_bulk_;

    // ── the external potential and the active mask ───────────────────────
    beta_v_cut_ = beta_v_cut;
    active_.assign(static_cast<std::size_t>(nc) * static_cast<std::size_t>(ns), 0);
    bv_ = grid.make_field(ns, 0.0);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const double v = vext_->beta_v(i, grid.position(k));
            // Two distinct reasons to exclude, counted separately: a hard wall
            // is +infinity, a soft wall merely becomes unrepresentable.
            const bool finite = std::isfinite(v);
            const bool ok = external_value_active(v, beta_v_cut_);
            if (finite && !ok) ++n_cut_;
            active_[grid.index(k, i)] = ok ? 1 : 0;
            bv_[grid.index(k, i)] = ok ? v : 0.0;
        }
}

Field Functional::bulk_profile() const {
    Field rho = grid_->make_field(n_species(), 0.0);
    for (int i = 0; i < n_species(); ++i)
        for (int k = 0; k < grid_->n(); ++k)
            rho[grid_->index(k, i)] =
                active(k, i) ? model_->bulk_density(i) : 0.0;
    return rho;
}

/// The boundary the ADJOINT of the smoothing must use.
///
/// The forward pass reads exterior densities; the adjoint is a map on the
/// INTERIOR variables only, so with a fixed exterior it must see zero there --
/// but with a periodic box there is no exterior and it must still wrap.  Using
/// a zero fixed-exterior boundary unconditionally is wrong for the periodic
/// case, and it shows up immediately: the uniform fluid stops being stationary
/// (measured residual 2.2e-01), because smoothing a CONSTANT no longer returns
/// that constant near the edges.
// lambda_m(rhobar) and d lambda_m / d rhobar_i, the latter one PER SPECIES.
//
// `bar` is the smoothed density VECTOR, `dlam` is M x ns row-major.  The
// species-resolved derivative is what makes an N-dimensional table possible at
// all: on a ray, lambda depends on rhobar only through its total, so every
// d/d rhobar_i is the same number and the whole chain rule collapses onto the
// total -- which is exactly what this used to assume.  Off a ray it does not
// collapse, and every consumer of `dlam` (the gradient's self-consistency term
// and the Hessian's N1/N2/N3) needs the index it was silently summing over.
//
// Generalising the SIGNATURE rather than adding a second rung keeps one
// implementation of the blend: a second one would be a second place for the
// factors that H-4's symmetry test exists to pin down.
// sigma_k = Sum_q W[k][q] y_q: the spline's second derivatives as a linear map
// on the node values.  Built once because the node positions fix it, and
// because a spline is NOT local -- solving the tridiagonal system couples every
// node to every other, which is exactly the property that buys C2 and the reason
// a cardinal form has to be precomputed rather than assembled per evaluation.
//
// The condition at the two ends is NOT-A-KNOT; it used to be natural (f'' = 0),
// which is false for anything the ladder tabulates and cost the whole
// interpolant two orders.  See src/ladder_blend.cpp, which now owns it.
void Functional::build_spline_weights() {
    ladder_spline_weights(wda_rho_nodes_, wda_spline_w_);
}

void Functional::wda_weights(const double* bar, double* lam, double* dlam,
                             double* d2lam) const {
    const int ns = n_species();
    const int M = wda_table_count();
    const int ns2 = ns * ns;
    // `dlam` may be null when only lambda is wanted.  The separable weights then skip their
    // derivatives (for FMSA's closed form that is the plain value, 8x cheaper than the jet); the
    // ladder computes both together anyway, so it writes into scratch.
    thread_local std::vector<double> dscratch;
    if (!dlam && !sep_weights_) {
        dscratch.resize(static_cast<std::size_t>(M) * ns);
        dlam = dscratch.data();
    }
    for (int m = 0; m < M; ++m) {
        lam[m] = 0.0;
        if (dlam)
            for (int i = 0; i < ns; ++i) dlam[m * ns + i] = 0.0;
        if (d2lam)
            for (int q = 0; q < ns2; ++q) d2lam[m * ns2 + q] = 0.0;
    }
    if (M == 0) return;

    // ── the SEPARABLE path ───────────────────────────────────────────────
    //
    // Here every table is ONE basis function of one species pair, and its weight is
    // that pair's coefficient f_m(rhobar). A bounded provider supplies the jet
    // of its clipped composite scalar through eval_scalar. The layout must
    // match `wda_tables_` entry for entry; whoever built the tables built them from the
    // same enumeration.
    //
    // Taken before the M == 1 shortcut on purpose: a separable rung with a single basis
    // function still has a real weight, and handing it 1.0 would silently drop f_m.
    if (sep_weights_) {
        if (sep_weights_->size() != static_cast<std::size_t>(M))
            throw std::logic_error(
                "Functional::wda_weights: the separable weights and the tables disagree "
                "in count, so they cannot be paired by index");
        sep_weights_->eval_scalar(bar, lam, dlam, d2lam);
        return;
    }

    if (M == 1) { lam[0] = 1.0; return; }

    if (!wda_axes_.empty()) {
        // ── tensor-product grid, C1 per axis ──────────────────────────────
        //
        // Was MULTILINEAR, i.e. C0, until 2026-09-01.  The ray blend moved to
        // Hermite on 2026-08-17 because "the kernel has a weak KINK wherever
        // rhobar crosses a node"; the tensor branch never followed, and a C0
        // blend does not merely blur the kernel -- it makes the GRADIENT jump
        // at every node crossing, which puts a FLOOR under the residual that no
        // solver can go below.
        //
        // Measured on IRMOF-1 at 313 K, point 14 (rho_b = 2.28e-04), which is
        // exactly where the FMSA (WDA) isotherm had always stopped:
        //
        //     Newton, scout ladder (4 scales)     stalls at 2.29e-03
        //     Newton, real ladder  (9 scales)     stalls at 1.48e-03
        //     Newton, widened ladder (sparser)    stalls at 2.41e-02
        //     nonlinear CG, real ladder           stalls at 4.06e-03
        //     Newton, RAY table (Hermite, C1)     CONVERGES to 1.27e-14
        //
        // A first-order and a second-order method stalling at the same scale is
        // not a solver problem, and sparser nodes making it worse is the
        // signature of a jump whose size follows the node spacing.
        //
        // Each axis now carries CARDINAL weights -- the same construction the
        // ray uses, applied per species -- and the blend is their product.  The
        // stencil is four nodes per axis rather than two (a Hermite slope is
        // itself a difference of neighbours), so 4^ns corners rather than 2^ns:
        // 16 for a binary mixture, against 4.
        struct AxisW { int k; double w, dw, ddw; };
        std::vector<std::vector<AxisW>> aw(static_cast<std::size_t>(ns));

        // One axis, in cardinal form.  Mirrors the ray's Hermite block; kept
        // here rather than shared because the ray works on the TOTAL density
        // and this works per species, and folding the two would mean passing
        // the axis in and reading the result out through the same buffers the
        // ray fills for a different meaning.
        // One axis, through the SAME interpolator the ray uses -- it used to be
        // a second copy of the Hermite block, kept apart because the ray works on
        // the total density and this works per species.  That was one copy too
        // many: when the slopes went from three points to five, a copy would have
        // been a second place to forget.
        auto hermite_axis = [&](const std::vector<double>& ax, double x,
                                std::vector<AxisW>& out) {
            const int na = static_cast<int>(ax.size());
            std::vector<double> w(static_cast<std::size_t>(na)), dw = w, ddw = w;
            // kSpline is HERMITE here (see the note at the call below): ladder_cardinal takes its spline
            // branch only with the M x M spline weights, which a per-species axis does not have, and
            // passing kSpline with none fell through to LINEAR -- C0 -- until 2026-10-22 (F-26g).
            const WdaBlend axis_blend = (wda_blend_ == WdaBlend::kSpline) ? WdaBlend::kHermite : wda_blend_;
            ladder_cardinal(ax, x, axis_blend, {}, w.data(), dw.data(), ddw.data());
            for (int k = 0; k < na; ++k)
                if (w[static_cast<std::size_t>(k)]  != 0.0
                 || dw[static_cast<std::size_t>(k)] != 0.0
                 || ddw[static_cast<std::size_t>(k)] != 0.0)
                    out.push_back({k, w[static_cast<std::size_t>(k)],
                                      dw[static_cast<std::size_t>(k)],
                                      ddw[static_cast<std::size_t>(k)]});
        };

        for (int i = 0; i < ns; ++i) {
            const std::vector<double>& ax = wda_axes_[static_cast<std::size_t>(i)];
            std::vector<AxisW>& out = aw[static_cast<std::size_t>(i)];
            const int na = static_cast<int>(ax.size());
            const double x = bar[i];
            // Clamped exactly as before: outside the grid the blend IS constant
            // in that direction, so weight 1 on the end node and a zero
            // derivative -- not an extrapolation.
            if (na < 2 || x <= ax.front()) { out.push_back({0, 1.0, 0.0, 0.0}); continue; }
            if (x >= ax.back())            { out.push_back({na - 1, 1.0, 0.0, 0.0}); continue; }
            if (wda_blend_ == WdaBlend::kLinear || na < 3) {
                int q = 0;
                while (q + 2 < na && ax[static_cast<std::size_t>(q + 1)] < x) ++q;
                const double a = ax[static_cast<std::size_t>(q)],
                             c = ax[static_cast<std::size_t>(q + 1)];
                const double t = (x - a) / (c - a), sl = 1.0 / (c - a);
                out.push_back({q,     1.0 - t, -sl, 0.0});
                out.push_back({q + 1, t,        sl, 0.0});
                continue;
            }
            // kSpline shares this path: the ray's spline needs a global solve
            // (wda_spline_w_) built on the TOTAL-density node list, which a
            // per-axis grid does not have.  Hermite is C1 and local, which is
            // what the residual floor needed; the difference between the two
            // is smaller than the C0/C1 step being fixed here.
            hermite_axis(ax, x, out);
        }

        // Odometer over the per-axis stencils.  Node index has species 0
        // varying FASTEST, which is the order build_wda_ladder lays the grid
        // out in -- the two must agree or the blend reads a table built at a
        // different composition.
        std::vector<std::size_t> c(static_cast<std::size_t>(ns), 0);
        for (;;) {
            int idx = 0;
            for (int i = ns - 1; i >= 0; --i)
                idx = idx * static_cast<int>(wda_axes_[static_cast<std::size_t>(i)].size())
                    + aw[static_cast<std::size_t>(i)][c[static_cast<std::size_t>(i)]].k;

            double prod = 1.0;
            for (int i = 0; i < ns; ++i)
                prod *= aw[static_cast<std::size_t>(i)][c[static_cast<std::size_t>(i)]].w;
            lam[idx] += prod;

            for (int g = 0; g < ns; ++g) {
                double d = aw[static_cast<std::size_t>(g)][c[static_cast<std::size_t>(g)]].dw;
                for (int i = 0; i < ns; ++i)
                    if (i != g)
                        d *= aw[static_cast<std::size_t>(i)][c[static_cast<std::size_t>(i)]].w;
                dlam[idx * ns + g] += d;
            }

            if (d2lam) {
                // Unlike the multilinear form, the PURE SQUARE no longer
                // vanishes: a Hermite factor is cubic in its own axis, so
                // d2/drhobar_g^2 is the second derivative of that factor times
                // the others.  Leaving it out was correct for multilinear and
                // would be a missing Hessian term here -- the same class of
                // omission as the n3 wall's, and gated the same way.
                for (int g = 0; g < ns; ++g)
                    for (int h = 0; h < ns; ++h) {
                        double d2;
                        if (g == h) {
                            d2 = aw[static_cast<std::size_t>(g)][c[static_cast<std::size_t>(g)]].ddw;
                            for (int i = 0; i < ns; ++i)
                                if (i != g)
                                    d2 *= aw[static_cast<std::size_t>(i)][c[static_cast<std::size_t>(i)]].w;
                        } else {
                            d2 = aw[static_cast<std::size_t>(g)][c[static_cast<std::size_t>(g)]].dw
                               * aw[static_cast<std::size_t>(h)][c[static_cast<std::size_t>(h)]].dw;
                            for (int i = 0; i < ns; ++i)
                                if (i != g && i != h)
                                    d2 *= aw[static_cast<std::size_t>(i)][c[static_cast<std::size_t>(i)]].w;
                        }
                        d2lam[(idx * ns + g) * ns + h] += d2;
                    }
            }

            int i = 0;
            for (; i < ns; ++i) {
                if (++c[static_cast<std::size_t>(i)]
                    < aw[static_cast<std::size_t>(i)].size()) break;
                c[static_cast<std::size_t>(i)] = 0;
            }
            if (i == ns) break;
        }
        return;
    }

    // ── the ray: one axis, the TOTAL density ──────────────────────────────
    double rho_tot = 0.0;
    for (int i = 0; i < ns; ++i) rho_tot += bar[i];

    // ── the ray, through the shared interpolator ──────────────────────────
    //
    // `ladder_cardinal` is the ONE definition of the blend (src/ladder_blend.cpp),
    // so the order gate measures what the functional runs.  Everything below is
    // the fan-out: the ray's lambda sees only the TOTAL density, so d lambda /
    // d rhobar_i is the same scalar for every species and d2 lambda / d rhobar_g
    // d rhobar_h the same for every (g,h) -- filling the whole block makes the
    // ray a special case of the tensor form rather than a second convention the
    // Hessian has to know about.
    if (M >= 2 && rho_tot > wda_rho_nodes_[0]
        && rho_tot < wda_rho_nodes_[static_cast<std::size_t>(M - 1)]) {
        std::vector<double> w(static_cast<std::size_t>(M)), dw = w, ddw = w;
        ladder_cardinal(wda_rho_nodes_, rho_tot, wda_blend_, wda_spline_w_,
                        w.data(), dw.data(), d2lam ? ddw.data() : nullptr);
        for (int q = 0; q < M; ++q) {
            lam[q] = w[static_cast<std::size_t>(q)];
            for (int i = 0; i < ns; ++i) dlam[q * ns + i] = dw[static_cast<std::size_t>(q)];
            if (d2lam)
                for (int gh = 0; gh < ns2; ++gh)
                    d2lam[q * ns2 + gh] = ddw[static_cast<std::size_t>(q)];
        }
        return;
    }

    if (rho_tot <= wda_rho_nodes_[0]) { lam[0] = 1.0; return; }
    if (rho_tot >= wda_rho_nodes_[static_cast<std::size_t>(M - 1)]) {
        lam[M - 1] = 1.0;
        return;
    }
    for (int m = 0; m + 1 < M; ++m) {
        const double a = wda_rho_nodes_[static_cast<std::size_t>(m)];
        const double c = wda_rho_nodes_[static_cast<std::size_t>(m + 1)];
        if (rho_tot >= a && rho_tot <= c) {
            const double t = (rho_tot - a) / (c - a);
            lam[m] = 1.0 - t;  lam[m + 1] = t;
            // Every species gets the SAME derivative: d tot / d rhobar_i = 1.
            for (int i = 0; i < ns; ++i) {
                dlam[m * ns + i] = -1.0 / (c - a);
                dlam[(m + 1) * ns + i] = 1.0 / (c - a);
            }
            return;
        }
    }
}

Boundary Functional::adjoint_boundary() const {
    if (boundary_.kind == Boundary::Kind::kPeriodic) return Boundary::periodic();
    return Boundary::uniform(std::vector<double>(
        static_cast<std::size_t>(n_species()), 0.0));
}

void Functional::apply_table(std::size_t m, const Field& x, const Boundary& b,
                             Field& out) const {
    if (!kernel_local_) {
        wda_tables_[m]->convolve(x, b, out);
        return;
    }
    // The k = 0 moment only: out_i(r) = Sum_j M^m_ij x_j(r).  `b` is unused for
    // the same reason the delta weight ignores it -- a zero-range operator reads
    // no neighbours, so no boundary rule applies.
    const int nc = grid_->n(), ns = n_species();
    out.assign(x.size(), 0.0);
    for (int k = 0; k < nc; ++k)
        for (int i = 0; i < ns; ++i) {
            double acc = 0.0;
            for (int j = 0; j < ns; ++j)
                acc += x[grid_->index(k, j)] * wda_tables_[m]->moment(i, j);
            out[grid_->index(k, i)] = acc;
        }
}

void Functional::smooth(const Field& x, const Boundary& b, Field& out) const {
    // The ONLY place a weight is applied, which is why making it selectable
    // reaches three rungs at once (kMfBulk_ModelWtd_dBulk, kModelWtd_Pot_dRho_ResMf, kModelWtd_ModelBulk_dBulk_ResBulkQuad)
    // without touching any of their algebra.
    //
    // The delta branch is a copy, not a special case elsewhere: every caller
    // then keeps its chain rule unchanged, because the adjoint of the identity
    // is the identity.  `b` is unused here for the same reason -- a zero-range
    // weight reads no neighbours, so no boundary rule applies.
    if (tail_weight_ == TailWeight::kDelta) { out = x; return; }
    // ⚠ THE SHAPE DECIDES FIRST, AND THE RADIUS ONLY WITHIN THE SHAPE THAT HAS ONE.
    //
    // This test used to come AFTER the radius branch, and that order was a defect rather
    // than a preference: with a radius set, the radius branch returned first, so a
    // kTarazona-slot weight reached through here did not get "a scaled Tarazona" -- the
    // packing quadratic was skipped entirely and the weight was silently replaced by a
    // plain scaled sphere, i.e. not the weight that was asked for.  Every OTHER path to
    // the same weight goes through smooth_state(), which never reads the radius and
    // ignored it.  One combination, two contradictory answers, chosen by which entry
    // point the rung happened to use.
    //
    // ☠ WHAT THE REORDER COSTS, stated honestly, because the first version of this comment got
    //   it wrong.  It argued: "if that branch were ever taken for a nonlinear weight the answer
    //   would depend on the radius; the answer does not depend on the radius; therefore the
    //   branch is dead."  THE MIDDLE STEP DOES NOT FOLLOW -- insensitivity to a parameter is not
    //   evidence that the code reading it never ran.  Measured, 3D (mof, in_p3_w3_eta0.24 at
    //   dL 0.5, --eos 2 --dcf 2):
    //
    //       --avg 4  no radius     betaOmega -280.7617016195
    //       --avg 4  radius 0.5    betaOmega -280.5936225165
    //       --avg 4  radius 1.0    betaOmega -280.5936225165   all three radii agree with each
    //       --avg 4  radius 2.0    betaOmega -280.5936225165   other but NOT with "no radius"
    //       --avg 5  radius 2.0    betaOmega -280.5936225165   and the coefficients stop mattering
    //
    //   So in 3D the branch IS taken: the flag's PRESENCE changes the answer while its VALUE does
    //   nothing, because what it does there is discard the packing coefficients -- avg=4 and avg=5
    //   collapse onto one number, and onto avg=6's, i.e. a plain w0 convolution.  In 1D the same
    //   combination is bit-identical with and without the flag (slit, eos=2 dcf=2: avg=4 is
    //   -0.2660405408 either way), so there the branch really is unreachable.  The defect was
    //   dimension-dependent, and worse in 3D than "silently ignored".
    //
    // ⇒ The reorder therefore DOES move 3D numbers for `packing weight + radius`.  Those numbers
    //   are unreachable from here on: the parser refuses that combination outright, which is the
    //   point of making the radius a field of the sphere rather than a global flag.  What moved is
    //   a set of answers no one can ask for any more -- and they were meaningless anyway, being
    //   the packing weight with its packing stripped out.
    // ⚠ ASKS WHICH EVALUATOR, not whether the weight is nonlinear.  kStretched is LINEAR in rho
    //   and still belongs here: its fixed shape arrives as (w0, 0, 0) and the general quadratic
    //   map collapses to rhobar = w0 (*) rho.  Asking the density-dependence question instead
    //   would send it down the sphere path, which has no w0 to convolve with.
    if (weight_uses_smooth_state()) {
        SmoothState s;
        smooth_state(x, b, s);
        out = std::move(s.bar);
        return;
    }
    // The sphere family.  The radius is THIS shape's parameter, so it decides here and
    // nowhere else.  The two fixed values keep their own entry points as a FAST PATH --
    // kSphere reuses the FMT w3 spectrum already in hand -- and taking the wrong one
    // could not change an answer: test_sphere_average_1d SA-5 measures scaled(0.5)
    // against sphere_average and scaled(1.0) against sphere_average_diameter at max diff
    // 0.000e+00, exactly zero rather than merely inside its 1e-14 tolerance.
    // ⚠ The two fixed radii dispatch to their OWN entry points, by value.  Routing every sphere
    //   through sphere_average_scaled() would have been simpler, and SA-5 licenses it -- but SA-5
    //   is test_sphere_average_1d.  THERE IS NO 3D EQUIVALENT, so "the paths agree bit-for-bit"
    //   is measured in 1D and merely assumed in 3D.  Dispatching on the value keeps every
    //   pre-existing selector on the exact code path it already used, in both dimensions, so the
    //   API change cannot move a number anywhere -- including where nothing has measured it.
    // The cell-integrated kernel is a separate, opt-in discretisation of the SAME sphere, so it
    // takes the radius the fast paths below would have taken and returns before them.  Off (the
    // default) never reaches this line's body, so every existing run keeps its path.
    if (tail_sphere_cell_) {
        const double lam = tail_radius_scale_ > 0.0 ? tail_radius_scale_
                         : tail_weight_ == TailWeight::kSphereDiameter ? 1.0 : 0.5;
        weights_->sphere_average_cell(lam, x, b, out);
        return;
    }
    if (tail_radius_scale_ == 0.5) { weights_->sphere_average(x, b, out); return; }
    if (tail_radius_scale_ == 1.0) { weights_->sphere_average_diameter(x, b, out); return; }
    if (tail_radius_scale_ > 0.0) {
        weights_->sphere_average_scaled(tail_radius_scale_, x, b, out);
        return;
    }
    if (tail_weight_ == TailWeight::kSphereDiameter) {
        weights_->sphere_average_diameter(x, b, out);
        return;
    }
    weights_->sphere_average(x, b, out);
}

// ── the smoothing map as a (possibly nonlinear) function ──────────────────────
//
// Tarazona, for a MIXTURE: species i's coefficients are evaluated at the local PACKING seen at its
// own size, rhobar_eff,i = etabar / s_i with s_i = sigma_i^3 and etabar = Sum_j s_j rhobar_j:
//     rhobar_i = n0_i + n1_i t_i + n2_i t_i^2,   t_i = etabar / s_i,   n_m,i = w_m(sigma_i) (*) rho_i.
// Summing s_i rhobar_i gives ONE quadratic per cell,
//     etabar = N0 + N1 etabar + N2 etabar^2,   N0 = Sum s_i n0_i,  N1 = Sum n1_i,  N2 = Sum n2_i / s_i,
// solved as etabar = 2 N0 / ((1 - N1) + sqrt(disc)) (no cancellation), D = 1 - N1 - 2 N2 etabar = sqrt(disc).
// One species: etabar = s rhobar and this IS the pure-fluid map.  Identical species: every rhobar_i is its
// share of the pure fluid's -- the per-species root (each species' coefficients at its own rhobar_i) is not,
// and research/mixture_wda_weight measures that at 9.5 % of -c against 0.7 % (eta 0.3) for a binary of
// identical spheres, and 7.9 % against 1.4 % at a diameter ratio of 1.3.
//
// Derivatives, with e_i = m0_i + m1_i t_i + m2_i t_i^2 (m_k = w_k (*) v) and g_i = (n1_i + 2 n2_i t_i)/s_i:
//     d etabar = Sum_j s_j e_j / D,          J v = e_i + g_i d etabar
//     J^T S    = Sum_k w_k (*) (t_j^k T_j),  T_j = S_j + s_j Gamma / D,  Gamma = Sum_i g_i S_i
//     curv     = Sum_k w_k (*) d(t_j^k T_j)[v],  dT_j = s_j (dGamma / D - Gamma dD / D^2),
//     dD = -M1 - 2 M2 etabar - 2 N2 d etabar,  dg_i = (m1_i + 2 m2_i t_i + 2 n2_i d t_i) / s_i.
namespace {
double cube(double x) { return x * x * x; }

/// Solve (I - D) x = r in place for small ns (Gauss-Jordan with partial pivoting); false if singular.
bool solve_small(int ns, std::vector<double>& A, double* x) {
    for (int c = 0; c < ns; ++c) {
        int piv = c;
        for (int r = c + 1; r < ns; ++r)
            if (std::fabs(A[static_cast<std::size_t>(r * ns + c)]) > std::fabs(A[static_cast<std::size_t>(piv * ns + c)]))
                piv = r;
        if (!(std::fabs(A[static_cast<std::size_t>(piv * ns + c)]) > 0.0)) return false;
        if (piv != c) {
            for (int j = 0; j < ns; ++j)
                std::swap(A[static_cast<std::size_t>(c * ns + j)], A[static_cast<std::size_t>(piv * ns + j)]);
            std::swap(x[c], x[piv]);
        }
        const double d = A[static_cast<std::size_t>(c * ns + c)];
        for (int j = 0; j < ns; ++j) A[static_cast<std::size_t>(c * ns + j)] /= d;
        x[c] /= d;
        for (int r = 0; r < ns; ++r) {
            if (r == c) continue;
            const double f = A[static_cast<std::size_t>(r * ns + c)];
            if (f == 0.0) continue;
            for (int j = 0; j < ns; ++j)
                A[static_cast<std::size_t>(r * ns + j)] -= f * A[static_cast<std::size_t>(c * ns + j)];
            x[r] -= f * x[c];
        }
    }
    return true;
}
}  // namespace

// ── TailWeight::kTarazonaMatrix ───────────────────────────────────────────────
//
//   rhobar_a = Sum_t m_t(rhobar) n^t_a,   n^t = W^(alpha_t) (*) rho,   m_t(rhobar) = rhobar^alpha_t
//
// a VECTOR quadratic per cell (Newton from rhobar = n^0), with D_ab = Sum_t (d m_t / d rhobar_b) n^t_a.
// Everything else follows from J = (I - D)^-1:
//
//   J v      = J Sum_t m_t (W^t (*) v)                                     (tangent)
//   J^T S    = Sum_t W^t^T (*) (m_t T),  T = J^T S                          (adjoint)
//   curvature: d(J^T S)[v] = Sum_t W^t^T (*) [ (grad m_t . dbar) T + m_t dT ],
//              dT = J^T (dD)^T T,  dD_ab = Sum_t [ (d2 m_t/d b d c) dbar_c n^t_a + (d m_t/d b) e^t_a ],
//              dbar = J v,  e^t = W^t (*) v.
double Functional::tm_monomial(std::size_t t, const double* bar) const {
    double m = 1.0;
    const auto& al = taraz_mat_[t].alpha;
    for (std::size_t a = 0; a < al.size(); ++a)
        for (int p = 0; p < al[a]; ++p) m *= bar[a];
    return m;
}

double Functional::tm_dmonomial(std::size_t t, const double* bar, int b) const {
    const auto& al = taraz_mat_[t].alpha;
    const int e = al[static_cast<std::size_t>(b)];
    if (e == 0) return 0.0;
    double m = e;
    for (std::size_t a = 0; a < al.size(); ++a) {
        const int p = al[a] - (static_cast<int>(a) == b ? 1 : 0);
        for (int q = 0; q < p; ++q) m *= bar[a];
    }
    return m;
}

double Functional::tm_d2monomial(std::size_t t, const double* bar, int b, int c) const {
    const auto& al = taraz_mat_[t].alpha;
    std::vector<int> e(al.begin(), al.end());
    double m = 1.0;
    for (const int idx : {b, c}) {
        const std::size_t u = static_cast<std::size_t>(idx);
        if (e[u] == 0) return 0.0;
        m *= e[u];
        --e[u];
    }
    for (std::size_t a = 0; a < e.size(); ++a)
        for (int q = 0; q < e[a]; ++q) m *= bar[a];
    return m;
}

void Functional::smooth_state(const Field& rho, const Boundary& b, SmoothState& s) const {
    if (tail_weight_ == TailWeight::kTarazonaMatrix) {
        const int nc = grid_->n(), ns = n_species();
        const std::size_t T = taraz_mat_.size(), nsz = static_cast<std::size_t>(ns);
        s.na.resize(T);
        for (std::size_t t = 0; t < T; ++t) taraz_mat_[t].w->convolve(rho, b, s.na[t]);
        s.bar.assign(rho.size(), 0.0);
        s.Jinv.assign(static_cast<std::size_t>(nc) * nsz * nsz, 0.0);
        std::vector<double> bar(nsz), rhs(nsz), A(nsz * nsz), col(nsz);
        long long bad = 0;
        for (int k = 0; k < nc; ++k) {
            for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = s.na[0][grid_->index(k, a)];
            // Newton on rhobar - Sum_t m_t(rhobar) n^t = 0.  The start is the linear term, which is
            // the whole map when the higher terms vanish (a uniform fluid, or a density-independent weight).
            bool ok = false;
            for (int it = 0; it < 64 && !ok; ++it) {
                for (int a = 0; a < ns; ++a) {
                    double acc = 0.0;
                    for (std::size_t t = 0; t < T; ++t)
                        acc += tm_monomial(t, bar.data()) * s.na[t][grid_->index(k, a)];
                    rhs[static_cast<std::size_t>(a)] = acc - bar[static_cast<std::size_t>(a)];
                }
                for (int a = 0; a < ns; ++a)
                    for (int c = 0; c < ns; ++c) {
                        double d = 0.0;
                        for (std::size_t t = 0; t < T; ++t)
                            d += tm_dmonomial(t, bar.data(), c) * s.na[t][grid_->index(k, a)];
                        A[static_cast<std::size_t>(a * ns + c)] = (a == c ? 1.0 : 0.0) - d;
                    }
                std::vector<double> M(A);
                if (!solve_small(ns, M, rhs.data())) break;
                double step = 0.0, scale = 0.0;
                for (int a = 0; a < ns; ++a) {
                    bar[static_cast<std::size_t>(a)] += rhs[static_cast<std::size_t>(a)];
                    step = std::max(step, std::fabs(rhs[static_cast<std::size_t>(a)]));
                    scale = std::max(scale, std::fabs(bar[static_cast<std::size_t>(a)]));
                }
                ok = step <= 1e-14 * std::max(scale, 1e-8);
            }
            if (!ok) ++bad;
            // (I - D)^-1, column by column, at the converged point
            for (int a = 0; a < ns; ++a)
                for (int c = 0; c < ns; ++c) {
                    double d = 0.0;
                    for (std::size_t t = 0; t < T; ++t)
                        d += tm_dmonomial(t, bar.data(), c) * s.na[t][grid_->index(k, a)];
                    A[static_cast<std::size_t>(a * ns + c)] = (a == c ? 1.0 : 0.0) - d;
                }
            for (int c = 0; c < ns; ++c) {
                std::vector<double> M(A);
                std::fill(col.begin(), col.end(), 0.0);
                col[static_cast<std::size_t>(c)] = 1.0;
                if (!solve_small(ns, M, col.data())) { ++bad; std::fill(col.begin(), col.end(), 0.0); }
                for (int a = 0; a < ns; ++a)
                    s.Jinv[(static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(a)) * nsz
                           + static_cast<std::size_t>(c)] = col[static_cast<std::size_t>(a)];
            }
            for (int a = 0; a < ns; ++a) s.bar[grid_->index(k, a)] = bar[static_cast<std::size_t>(a)];
        }
        taraz_no_root_ += bad;
        return;
    }
    if (!cdft::weight_uses_scalar_packing(tail_weight_)) {
        smooth(rho, b, s.bar);
        return;
    }
    const int nc = grid_->n(), ns = n_species();
    Field n0;
    taraz_[0]->convolve(rho, b, n0);
    taraz_[1]->convolve(rho, b, s.n1);
    taraz_[2]->convolve(rho, b, s.n2);
    s.bar.assign(rho.size(), 0.0);
    s.D.assign(static_cast<std::size_t>(nc), 0.0);
    s.eta.assign(static_cast<std::size_t>(nc), 0.0);
    long long bad = 0;
    for (int k = 0; k < nc; ++k) {
        double N0 = 0.0, N1 = 0.0, N2 = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]);
            N0 += si * n0[q];
            N1 += s.n1[q];
            N2 += s.n2[q] / si;
        }
        const double a = 1.0 - N1;
        double disc = a * a - 4.0 * N2 * N0;
        if (!(disc > 0.0) || !(a + std::sqrt(std::max(disc, 0.0)) > 0.0)) {
            ++bad;
            disc = std::max(disc, 0.0);
        }
        // a floor on D keeps the derivatives finite where the root was clamped; those cells are
        // counted, and a counted cell is not Tarazona's rhobar
        const double sq = std::max(std::sqrt(disc), 1e-8 * std::max(1.0, std::fabs(a)));
        const double den = a + sq;
        const double eta = (den > 0.0) ? 2.0 * N0 / den : N0;
        s.D[static_cast<std::size_t>(k)] = sq;
        s.eta[static_cast<std::size_t>(k)] = eta;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double t = eta / cube(diam_[static_cast<std::size_t>(i)]);
            s.bar[q] = n0[q] + s.n1[q] * t + s.n2[q] * t * t;
        }
    }
    taraz_no_root_ += bad;
}

void Functional::smooth_tangent(const SmoothState& s, const Field& v, Field& out) const {
    if (tail_weight_ == TailWeight::kTarazonaMatrix) {
        const Boundary zb = adjoint_boundary();
        const int nc = grid_->n(), ns = n_species();
        const std::size_t T = taraz_mat_.size(), nsz = static_cast<std::size_t>(ns);
        std::vector<Field> e(T);
        for (std::size_t t = 0; t < T; ++t) taraz_mat_[t].w->convolve(v, zb, e[t]);
        out.assign(v.size(), 0.0);
        std::vector<double> bar(nsz), rhs(nsz);
        for (int k = 0; k < nc; ++k) {
            for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = s.bar[grid_->index(k, a)];
            for (int a = 0; a < ns; ++a) {
                double acc = 0.0;
                for (std::size_t t = 0; t < T; ++t)
                    acc += tm_monomial(t, bar.data()) * e[t][grid_->index(k, a)];
                rhs[static_cast<std::size_t>(a)] = acc;
            }
            for (int a = 0; a < ns; ++a) {
                double acc = 0.0;
                for (int c = 0; c < ns; ++c)
                    acc += s.Jinv[(static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(a)) * nsz
                                  + static_cast<std::size_t>(c)] * rhs[static_cast<std::size_t>(c)];
                out[grid_->index(k, a)] = acc;
            }
        }
        return;
    }
    if (!cdft::weight_uses_scalar_packing(tail_weight_)) {
        smooth(v, adjoint_boundary(), out);
        return;
    }
    const Boundary zb = adjoint_boundary();
    const int nc = grid_->n(), ns = n_species();
    Field m0, m1, m2;
    taraz_[0]->convolve(v, zb, m0);
    taraz_[1]->convolve(v, zb, m1);
    taraz_[2]->convolve(v, zb, m2);
    out.assign(v.size(), 0.0);
    for (int k = 0; k < nc; ++k) {
        const double eta = s.eta[static_cast<std::size_t>(k)];
        double deta = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), t = eta / si;
            out[q] = m0[q] + t * m1[q] + t * t * m2[q];
            deta += si * out[q];
        }
        deta /= s.D[static_cast<std::size_t>(k)];
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), t = eta / si;
            out[q] += (s.n1[q] + 2.0 * s.n2[q] * t) / si * deta;
        }
    }
}

void Functional::smooth_adjoint(const SmoothState& s, const Field& S, Field& out) const {
    if (tail_weight_ == TailWeight::kTarazonaMatrix) {
        const Boundary zb = adjoint_boundary();
        const int nc = grid_->n(), ns = n_species();
        const std::size_t T = taraz_mat_.size(), nsz = static_cast<std::size_t>(ns);
        Field src(S.size()), tmp;
        out.assign(S.size(), 0.0);
        std::vector<double> bar(nsz), Tv(nsz);
        // T = J^T S once per cell, then one convolution per term against m_t T
        std::vector<double> TT(static_cast<std::size_t>(nc) * nsz, 0.0);
        for (int k = 0; k < nc; ++k)
            for (int a = 0; a < ns; ++a) {
                double acc = 0.0;
                for (int c = 0; c < ns; ++c)
                    acc += s.Jinv[(static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(c)) * nsz
                                  + static_cast<std::size_t>(a)] * S[grid_->index(k, c)];
                TT[static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(a)] = acc;
            }
        for (std::size_t t = 0; t < T; ++t) {
            for (int k = 0; k < nc; ++k) {
                for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = s.bar[grid_->index(k, a)];
                const double m = tm_monomial(t, bar.data());
                for (int a = 0; a < ns; ++a)
                    src[grid_->index(k, a)] = m * TT[static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(a)];
            }
            const TailBackend& adj = taraz_mat_[t].wT ? *taraz_mat_[t].wT : *taraz_mat_[t].w;
            adj.convolve(src, zb, tmp);
            for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
        }
        return;
    }
    if (!cdft::weight_uses_scalar_packing(tail_weight_)) {
        smooth(S, adjoint_boundary(), out);
        return;
    }
    const Boundary zb = adjoint_boundary();
    const int nc = grid_->n(), ns = n_species();
    Field f0(S.size()), f1(S.size()), f2(S.size()), t;
    for (int k = 0; k < nc; ++k) {
        const double eta = s.eta[static_cast<std::size_t>(k)], D = s.D[static_cast<std::size_t>(k)];
        double Gam = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), ti = eta / si;
            Gam += (s.n1[q] + 2.0 * s.n2[q] * ti) / si * S[q];
        }
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), ti = eta / si;
            const double T = S[q] + si * Gam / D;
            f0[q] = T;
            f1[q] = ti * T;
            f2[q] = ti * ti * T;
        }
    }
    taraz_[0]->convolve(f0, zb, out);
    taraz_[1]->convolve(f1, zb, t);
    for (std::size_t q = 0; q < S.size(); ++q) out[q] += t[q];
    taraz_[2]->convolve(f2, zb, t);
    for (std::size_t q = 0; q < S.size(); ++q) out[q] += t[q];
}

void Functional::smooth_curvature(const SmoothState& s, const Field& S, const Field& v,
                                  Field& out) const {
    if (tail_weight_ == TailWeight::kTarazonaMatrix) {
        const Boundary zb = adjoint_boundary();
        const int nc = grid_->n(), ns = n_species();
        const std::size_t T = taraz_mat_.size(), nsz = static_cast<std::size_t>(ns);
        std::vector<Field> e(T);
        for (std::size_t t = 0; t < T; ++t) taraz_mat_[t].w->convolve(v, zb, e[t]);
        Field dbar;
        smooth_tangent(s, v, dbar);
        Field src(S.size()), tmp;
        std::vector<double> bar(nsz), Tv(nsz), dT(nsz), work(nsz);
        for (std::size_t t = 0; t < T; ++t) {
            for (int k = 0; k < nc; ++k) {
                for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = s.bar[grid_->index(k, a)];
                // T = J^T S and dT = J^T (dD)^T T at this cell
                for (int a = 0; a < ns; ++a) {
                    double acc = 0.0;
                    for (int c = 0; c < ns; ++c)
                        acc += s.Jinv[(static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(c)) * nsz
                                      + static_cast<std::size_t>(a)] * S[grid_->index(k, c)];
                    Tv[static_cast<std::size_t>(a)] = acc;
                }
                for (int b = 0; b < ns; ++b) {   // work_b = ((dD)^T T)_b = Sum_a dD_ab T_a
                    double acc = 0.0;
                    for (int a = 0; a < ns; ++a) {
                        double dD = 0.0;
                        for (std::size_t u = 0; u < T; ++u) {
                            double dm = 0.0;
                            for (int c = 0; c < ns; ++c)
                                dm += tm_d2monomial(u, bar.data(), b, c) * dbar[grid_->index(k, c)];
                            dD += dm * s.na[u][grid_->index(k, a)]
                                + tm_dmonomial(u, bar.data(), b) * e[u][grid_->index(k, a)];
                        }
                        acc += dD * Tv[static_cast<std::size_t>(a)];
                    }
                    work[static_cast<std::size_t>(b)] = acc;
                }
                for (int a = 0; a < ns; ++a) {
                    double acc = 0.0;
                    for (int c = 0; c < ns; ++c)
                        acc += s.Jinv[(static_cast<std::size_t>(k) * nsz + static_cast<std::size_t>(c)) * nsz
                                      + static_cast<std::size_t>(a)] * work[static_cast<std::size_t>(c)];
                    dT[static_cast<std::size_t>(a)] = acc;
                }
                double dm_t = 0.0;
                for (int c = 0; c < ns; ++c)
                    dm_t += tm_dmonomial(t, bar.data(), c) * dbar[grid_->index(k, c)];
                const double m_t = tm_monomial(t, bar.data());
                for (int a = 0; a < ns; ++a)
                    src[grid_->index(k, a)] = dm_t * Tv[static_cast<std::size_t>(a)]
                                            + m_t * dT[static_cast<std::size_t>(a)];
            }
            const TailBackend& adj = taraz_mat_[t].wT ? *taraz_mat_[t].wT : *taraz_mat_[t].w;
            adj.convolve(src, zb, tmp);
            for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
        }
        return;
    }
    if (!cdft::weight_uses_scalar_packing(tail_weight_)) return;
    const Boundary zb = adjoint_boundary();
    const int nc = grid_->n(), ns = n_species();
    Field m0, m1, m2;
    taraz_[0]->convolve(v, zb, m0);
    taraz_[1]->convolve(v, zb, m1);
    taraz_[2]->convolve(v, zb, m2);
    Field a0(S.size()), a1(S.size()), a2(S.size()), t;
    for (int k = 0; k < nc; ++k) {
        const double eta = s.eta[static_cast<std::size_t>(k)], D = s.D[static_cast<std::size_t>(k)];
        double deta = 0.0, N2 = 0.0, M1 = 0.0, M2 = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), ti = eta / si;
            deta += si * (m0[q] + ti * m1[q] + ti * ti * m2[q]);
            N2 += s.n2[q] / si;
            M1 += m1[q];
            M2 += m2[q] / si;
        }
        deta /= D;
        const double dD = -M1 - 2.0 * M2 * eta - 2.0 * N2 * deta;
        double Gam = 0.0, dGam = 0.0;
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), ti = eta / si, dti = deta / si;
            Gam += (s.n1[q] + 2.0 * s.n2[q] * ti) / si * S[q];
            dGam += (m1[q] + 2.0 * m2[q] * ti + 2.0 * s.n2[q] * dti) / si * S[q];
        }
        for (int i = 0; i < ns; ++i) {
            const std::size_t q = grid_->index(k, i);
            const double si = cube(diam_[static_cast<std::size_t>(i)]), ti = eta / si, dti = deta / si;
            const double T = S[q] + si * Gam / D;
            const double dT = si * (dGam / D - Gam * dD / (D * D));
            a0[q] = dT;
            a1[q] = dti * T + ti * dT;
            a2[q] = 2.0 * ti * dti * T + ti * ti * dT;
        }
    }
    taraz_[0]->convolve(a0, zb, t);
    for (std::size_t q = 0; q < S.size(); ++q) out[q] += t[q];
    taraz_[1]->convolve(a1, zb, t);
    for (std::size_t q = 0; q < S.size(); ++q) out[q] += t[q];
    taraz_[2]->convolve(a2, zb, t);
    for (std::size_t q = 0; q < S.size(); ++q) out[q] += t[q];
}

/// What the non-local term ALREADY supplies at a uniform density `rho`.  The
/// residual add-on subtracts exactly this, so that the total tail free energy
/// at a uniform fluid is the model's own f -- which is the entire point of the
/// residual rungs, and what keeps the uniform fluid stationary.
///
/// Getting it wrong is SILENT: the profile still looks right and the solver
/// still converges, and the contact theorem then reports that error rather
/// than the model.  Hence the gate is stationarity of the bulk, first.
double Functional::baseline_hessian(int a, int b, const double* rho) const {
    thread_local std::vector<double> H;
    H.resize(static_cast<std::size_t>(n_species()) * n_species());
    baseline_hessian_matrix(rho, H.data());
    return H[static_cast<std::size_t>(a) * n_species() + b];
}

void Functional::baseline_hessian_matrix(const double* rho, double* H) const {
    if (quad_on_smoothed_fluctuation()) {
        // WdaFluct: drho = rho - w*rho vanishes at EVERY uniform state, so the non-local
        // term supplies nothing there and there is nothing to subtract.  That zero is
        // the whole reason its bulk free energy is f_model(rho) at every density.
        const int nz = n_species() * n_species();
        for (int k = 0; k < nz; ++k) H[k] = 0.0;
        return;
    }
    // The first two baselines are quadratic forms; this is the matrix of each.
    // Mean-field baseline 1/2 rho rho M  ->  M.  The RDA baseline
    // 1/2 rho_b rho_b M + mu_ref.delta + 1/2 delta delta K  ->  K, because only
    // the last term is quadratic in rho.
    //
    // The third is NOT a quadratic form, which is why this takes rho at all:
    //
    //   d2 base/drho_a drho_b = K_ab + Sum_j drho_j (K'_aj,b + K'_jb,a) + 1/2 Sum_ij drho_i drho_j K''_ij,ab
    //
    // ⚠ The last term was missing (fixed 2026-09-15).  It vanishes only for a piecewise-LINEAR blend,
    // which is what this comment used to assume; the Hermite and spline ladders and FMSA's closed-form
    // finite-rank weights all have lambda'' != 0.  Measured without it on a binary FMSA slab
    // (kModelWtd_ModelWtd_dBulk_ResWtdQuad, finite rank): H v against a difference of the gradient off by 7.6e-3 for
    // the sphere weight, 2.6e-3 / 2.9e-3 for Tarazona's -- the gradient itself was right.
    //
    // Dropping the two K' terms would be the frozen-lambda approximation the
    // kMfBulk_ModelWtd_dBulk DIRECTION already uses -- acceptable as a search direction,
    // not as the second derivative min_hessian_eigenvalue reports.  That
    // distinction is exactly what went wrong the last time this function was
    // written from memory instead of from the baseline.
    const int ns = n_species();
    // Every field-kernel baseline is a scalar with a state-dependent K.
    // Its second derivative includes K'' on both the plain and residual
    // routes. It vanishes at the reservoir (delta = 0), so a reservoir-only
    // comparison cannot detect its omission off the reference state.
    if (uses_field_kernel()) {
        thread_local std::vector<double> K, dK, d2K;
        const std::size_t ns2 = static_cast<std::size_t>(ns) * ns;
        K.resize(ns2);
        dK.resize(ns2 * ns);
        d2K.resize(ns2 * ns2);
        wda_blend_moment(rho, K.data(), dK.data(), d2K.data());
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                double acc = K[static_cast<std::size_t>(a) * ns + b];
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < ns; ++j)
                        acc += 0.5 * (rho[i] - quad_base(i)) * (rho[j] - quad_base(j))
                             * d2K[static_cast<std::size_t>(i * ns + j) * ns2 + static_cast<std::size_t>(a * ns + b)];
                // d/d rho_b of the quadratic form, with the derivative now carrying its
                // own species index: on a ray dK[..][g] is the same for every g and
                // this reduces to what it was.
                for (int j = 0; j < ns; ++j) {
                    const double dj = rho[j] - quad_base(j);
                    acc += dj * (dK[(static_cast<std::size_t>(a) * ns + j) * ns + b]
                               + dK[(static_cast<std::size_t>(j) * ns + b) * ns + a]);
                }
                H[a * ns + b] = acc;
            }
        return;
    }
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b)
            H[a * ns + b] = uses_bulk_kernel() ? rda_tail_->moment(a, b) : tail_->moment(a, b);
}

/// K_ij(t) = Sum_m lambda_m(t) M_m,ij and its derivative in t -- the moment of
/// the BLENDED kernel that kMfBulk_ModelWtd_dBulk's non-local term actually uses.  Split out
/// because the baseline, its gradient and its Hessian all need it and must not
/// re-derive it separately.
void Functional::wda_blend_moment(const double* rho, double* K, double* dK, double* d2K) const {
    const int ns = n_species(), M = wda_table_count();
    const std::size_t ns2 = static_cast<std::size_t>(ns) * ns;
    // The table moments are constants; this runs per cell, several times per evaluation, and
    // asking M*ns^2 virtual moment() calls each time was 2% of a residual-rung run by itself.
    if (wda_mom_.size() != static_cast<std::size_t>(M) * ns2) {
        wda_mom_.resize(static_cast<std::size_t>(M) * ns2);
        for (int m = 0; m < M; ++m)
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < ns; ++j)
                    wda_mom_[static_cast<std::size_t>(m) * ns2 + static_cast<std::size_t>(i * ns + j)] =
                        wda_tables_[static_cast<std::size_t>(m)]->moment(i, j);
    }
    for (int q = 0; q < ns * ns; ++q) K[q] = 0.0;
    if (dK) for (int q = 0; q < ns * ns * ns; ++q) dK[q] = 0.0;
    if (d2K) for (int q = 0; q < ns * ns * ns * ns; ++q) d2K[q] = 0.0;
    thread_local std::vector<double> lam, dlam, d2lam;
    lam.resize(static_cast<std::size_t>(M));
    if (dK || d2K) dlam.resize(static_cast<std::size_t>(M) * ns);
    if (d2K) d2lam.resize(static_cast<std::size_t>(M) * ns2);
    wda_weights(rho, lam.data(), (dK || d2K) ? dlam.data() : nullptr, d2K ? d2lam.data() : nullptr);
    for (int m = 0; m < M; ++m)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                const double mm = wda_mom_[static_cast<std::size_t>(m) * ns2 + static_cast<std::size_t>(i * ns + j)];
                K[i * ns + j] += lam[static_cast<std::size_t>(m)] * mm;
                if (dK)
                    for (int g = 0; g < ns; ++g)
                        dK[(i * ns + j) * ns + g] += dlam[m * ns + g] * mm;
                if (d2K)
                    for (int q = 0; q < ns * ns; ++q)
                        d2K[(i * ns + j) * ns2 + q] += d2lam[static_cast<std::size_t>(m) * ns2 + q] * mm;
            }
}

double Functional::residual_baseline(const double* rho) const {
    const int ns = n_species();
    double base = 0.0;
    // WdaFluct: drho = rho - w*rho vanishes at EVERY uniform state, so the non-local
    // term supplies nothing there and there is nothing to subtract.  That zero is
    // the whole reason its bulk free energy is f_model(rho) at every density.
    if (quad_on_smoothed_fluctuation()) return 0.0;
    if (residual_vs_wtd_quad(tail_kind_)) {
        // What the LOCALISED-kernel term already supplies at a uniform rho.
        // Same shape as the RDA line below, except that the quadratic form's
        // matrix is the blend K(rho_tot) rather than a constant -- because that
        // is what the non-local term uses, and a baseline that did not follow it
        // would leave the uniform fluid non-stationary.
        thread_local std::vector<double> K;
        K.resize(static_cast<std::size_t>(ns) * ns);
        wda_blend_moment(rho, K.data(), nullptr);
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                base += 0.5 * quad_base(i) * quad_base(j)
                      * tail_->moment(i, j);
        for (int i = 0; i < ns; ++i) {
            const double di = rho[i] - quad_base(i);
            base += quad_mu_ref(i) * di;
            for (int j = 0; j < ns; ++j)
                base += 0.5 * di * (rho[j] - quad_base(j))
                      * K[static_cast<std::size_t>(i) * ns + j];
        }
        return base;
    }
    if (tail_kind_ != TailTreatment::kModelWtd_ModelBulk_dBulk_ResBulkQuad) {
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                base += 0.5 * rho[i] * rho[j] * tail_->moment(i, j);
        return base;
    }
    // The RDA's own bulk value, with f_ref, mu_ref and the quadratic form taken
    // from exactly the expressions the kMfBulk_ModelBulk_dBulk branch uses, so the two cannot
    // disagree.  Null test: with a rho-independent kernel M^K = M this collapses
    // to 1/2 rho rho M, i.e. back to the mean-field line above.
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            base += 0.5 * model_->bulk_density(i) * model_->bulk_density(j)
                  * tail_->moment(i, j);
    for (int i = 0; i < ns; ++i) {
        const double di = rho[i] - model_->bulk_density(i);
        base += mu_tail_ref_[static_cast<std::size_t>(i)] * di;
        for (int j = 0; j < ns; ++j)
            base += 0.5 * di * (rho[j] - model_->bulk_density(j))
                  * rda_tail_->moment(i, j);
    }
    return base;
}

void Functional::residual_baseline_grad(const double* rho, double* out) const {
    const int ns = n_species();
    for (int k = 0; k < ns; ++k) out[k] = 0.0;
    // WdaFluct: drho = rho - w*rho vanishes at EVERY uniform state, so the non-local
    // term supplies nothing there and there is nothing to subtract.  That zero is
    // the whole reason its bulk free energy is f_model(rho) at every density.
    if (quad_on_smoothed_fluctuation()) return;
    if (residual_vs_wtd_quad(tail_kind_)) {
        // d/drho_k of the line above.  The second term is the one a
        // constant-matrix baseline would miss: rho_tot depends on EVERY
        // component, so the blend contributes through K'(t) as well.
        thread_local std::vector<double> K, dK, quad;
        K.resize(static_cast<std::size_t>(ns) * ns);
        dK.resize(K.size() * static_cast<std::size_t>(ns));
        wda_blend_moment(rho, K.data(), dK.data());
        // quad now depends on WHICH component we differentiate by, because
        // dK carries its own species index.  On a ray every quad[g] is equal
        // and this is the single number it used to be.
        quad.assign(static_cast<std::size_t>(ns), 0.0);
        for (int g = 0; g < ns; ++g)
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < ns; ++j)
                    quad[static_cast<std::size_t>(g)] +=
                        (rho[i] - quad_base(i))
                      * (rho[j] - quad_base(j))
                      * dK[(static_cast<std::size_t>(i) * ns + j) * ns + g];
        for (int k = 0; k < ns; ++k) {
            out[k] = quad_mu_ref(k)
                   + 0.5 * quad[static_cast<std::size_t>(k)];
            for (int j = 0; j < ns; ++j)
                out[k] += (rho[j] - quad_base(j))
                        * K[static_cast<std::size_t>(k) * ns + j];
        }
        return;
    }
    if (tail_kind_ != TailTreatment::kModelWtd_ModelBulk_dBulk_ResBulkQuad) {
        for (int k = 0; k < ns; ++k)
            for (int j = 0; j < ns; ++j) out[k] += rho[j] * tail_->moment(k, j);
        return;
    }
    for (int k = 0; k < ns; ++k) {
        out[k] = mu_tail_ref_[static_cast<std::size_t>(k)];
        for (int j = 0; j < ns; ++j)
            out[k] += (rho[j] - model_->bulk_density(j)) * rda_tail_->moment(k, j);
    }
}

/// The residual correction's VALUE (summed over cells) and its contribution to c^(1).
///
/// ⚠ ONE definition, because there are TWO consumers and they used to disagree.  The
/// gradient had this term; `excess_potential` -- which is what `euler_lagrange_map`
/// exponentiates, and therefore what Picard and Anderson iterate -- did NOT.  So on every
/// residual rung those solvers converged to the fixed point of a DIFFERENT functional and
/// the reported residual, computed from the true gradient, stalled at a constant: measured
/// 1.68e-01 on a slit that Newton solves in 3 steps, unchanged from iteration 20 to 20000.
/// Newton was unaffected (it reads the gradient), which is why the production isotherms were
/// never wrong -- and why nothing caught it.
double Functional::residual_correction(const Field& rho, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    out = grid_->make_field(ns, 0.0);
    if (!has_residual()) return 0.0;
    if (fewda2_) {
        // feWDA2: two channels with their own weights (cdft/fewda2.hpp); the same per-cell convention
        SmoothState rst;
        smooth_state(rho, boundary_, rst);
        record_rhobar_peaks(rst.bar);   // the m channel's density (the tail weight is W(d)): the reports' range
        return fewda2_->value_gradient(*grid_, rho, boundary_, adjoint_boundary(), out);
    }
    SmoothState rst;
    smooth_state(rho, boundary_, rst);
    const Field& bar = rst.bar;
    // Record the range the SOLVER'S PATH visits, not just its endpoint -- see
    // peak_rhobar_seen().  One pass over a field already in hand.
    record_rhobar_peaks(bar);
    std::vector<double> cell(static_cast<std::size_t>(ns)), dg(static_cast<std::size_t>(ns));
    Field gcell = grid_->make_field(ns, 0.0);
    double f = 0.0;
    for (int k = 0; k < nc; ++k) {
        for (int i = 0; i < ns; ++i)
            cell[static_cast<std::size_t>(i)] = bar[grid_->index(k, i)];
        f += residual_delta(cell.data());
        residual_delta_grad(cell.data(), dg.data());
        for (int i = 0; i < ns; ++i)
            gcell[grid_->index(k, i)] = dg[static_cast<std::size_t>(i)];
    }
    // The chain rule through the weight: dC/drho_k = w_k (*) (dDelta f/drhobar_k)
    smooth_adjoint(rst, gcell, out);
    return f;
}

double Functional::residual_delta(const double* rho) const {
    const auto fm = model_->beta_f_tail(rho);
    if (!fm) {
        // The model has no free energy at this state -- the two-phase gap.  The
        // rung falls back to its own baseline, which is what returning 0.0
        // means, and that is the mildest substitution available: every other
        // placeholder would be an invented free energy.
        //
        // ⚠ It is also DISCONTINUOUS.  The branch-end value is O(0.5) here, so
        // the fallback is a cliff, and a solver crossing it is being steered by
        // an artefact.  Counted rather than hidden; `tail_gap_report` says
        // whether the ANSWER sits on one, `tail_gap_hits` whether the path did.
        ++gap_hits_;
        return 0.0;
    }
    return *fm - residual_baseline(rho);
}

void Functional::residual_delta_grad(const double* rho, double* out) const {
    const int ns = n_species();
    for (int i = 0; i < ns; ++i) out[i] = 0.0;
    if (!has_residual()) return;

    // Analytic if the model has it: the mean-field part is differentiated here
    // (it is this class's own construction, not the model's), and only the
    // model-specific piece comes across the seam.
    if (model_->beta_f_tail_grad(rho, out)) {
        std::vector<double> db(static_cast<std::size_t>(ns), 0.0);
        residual_baseline_grad(rho, db.data());
        for (int i = 0; i < ns; ++i) out[i] -= db[static_cast<std::size_t>(i)];
        return;
    }

    // Central differences with the step floored at the density SCALE, for the reason given at the
    // Hessian's fallback (hessian_vector): Delta f is O(f_ref) at low rhobar, so a step 1e-5 rho
    // left a gradient error eps |f_ref| / (1e-5 rho) that grew without bound as rho -> 0.  The
    // balanced step is (eps F / f''')^(1/3) ~ 1e-5 of the scale; FORWARD (second order) where the
    // step would reach below zero.
    std::vector<double> r(rho, rho + ns);
    const double f0 = residual_delta(r.data());
    for (int i = 0; i < ns; ++i) {
        const double h = 1e-5 * std::max(std::fabs(rho[i]), fd_rho_scale_);
        auto at = [&](double d) {
            r[static_cast<std::size_t>(i)] = rho[i] + d;
            const double v = residual_delta(r.data());
            r[static_cast<std::size_t>(i)] = rho[i];
            return v;
        };
        out[i] = (rho[i] - h < 0.0) ? (-3.0 * f0 + 4.0 * at(h) - at(2.0 * h)) / (2.0 * h)
                                    : (at(h) - at(-h)) / (2.0 * h);
    }
}

void Functional::set_tarazona_weights(std::vector<std::unique_ptr<TailBackend>> w) {
    if (!cdft::weight_uses_scalar_packing(tail_weight_))
        throw std::logic_error("cdft::Functional::set_tarazona_weights: this functional's weight is not a scalar packing weight (kTarazona or kStretched)");
    if (w.size() != 3)
        throw std::invalid_argument("cdft::Functional::set_tarazona_weights: w0, w1, w2 are three kernels");
    const int ns = n_species();
    for (int m = 0; m < 3; ++m) {
        if (!w[static_cast<std::size_t>(m)])
            throw std::invalid_argument("cdft::Functional::set_tarazona_weights: a null kernel");
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                const double want = (i == j && m == 0) ? 1.0 : 0.0;
                const double got = w[static_cast<std::size_t>(m)]->moment(i, j);
                if (!(std::fabs(got - want) <= 1e-10))
                    throw std::invalid_argument(
                        "cdft::Functional::set_tarazona_weights: w" + std::to_string(m) + " has moment "
                        + std::to_string(got) + " for species (" + std::to_string(i) + ", " + std::to_string(j)
                        + "), not " + std::to_string(want) + " -- a uniform fluid would not keep rhobar = rho");
            }
    }
    taraz_ = std::move(w);
}

Functional::WdaClampReport
Functional::wda_clamp_report(const Field& rho) const {
    WdaClampReport r;
    r.cells = grid_->n();
    // The cell RDA reads the ladder at ONE density, so clamping is all or nothing: either
    // rhohat is past the top node and the whole box's kernel is the top table's,
    // or no cell is clamped.  Reported in the same shape so `wda_coverage` and
    // `retune_wda_ladder` work unchanged.
    // A separable rung has no reference densities: its nodes are placeholders,
    // and there is no box to clamp against -- the same answer the ladder rungs give.
    if (uses_cell_scalar() && sep_weights_) return r;
    if (uses_cell_scalar() && !wda_rho_nodes_.empty()) {
        r.applies = true;
        const CellRdaState st = cell_rda_state(rho);
        r.top_node = *std::max_element(wda_rho_nodes_.begin(), wda_rho_nodes_.end());
        r.max_rhobar = st.rhohat;
        // A window clamps on EITHER side of either axis; the ray only above.
        const bool out = st.windowed ? st.window_offset > 1.0 : st.rhohat > r.top_node;
        r.clamped = out ? r.cells : 0;
        return r;
    }
    if (!uses_field_kernel() || wda_rho_nodes_.empty()) return r;
    // The SEPARABLE rung has no reference densities: its tables are basis functions,
    // not states, and `wda_rho_nodes_` is a placeholder of zeros.  Comparing a profile
    // against a top node of zero declares every cell clamped, which sent the ladder
    // loop round a second time -- rebuilding 140 tables and re-solving for a retune
    // that has nothing to tune.  Declining is the honest answer here, and it is the
    // same one a tensor table gives for the same kind of reason.
    if (sep_weights_) return r;
    r.applies = true;

    // ── a TENSOR table clamps per AXIS ───────────────────────────────────
    //
    // This used to return `applies = false` here, on the ground that "cells
    // past the top node" is not a question a per-axis table has.  True as far
    // as it goes, and the consequence was that `mof`'s ladder loop hit
    // `if (!cov.applies) break;` and NEVER scouted or retuned a tensor ladder:
    // its ceiling stayed at whatever scale_max defaulted to, with nothing
    // sizing it to the profile.  That is why `--wda-top 38.56` existed -- it
    // was the only handle anyone had on a tensor ceiling, hand-measured at one
    // state point.  Measured cost of the gap: point 14 of the 313 K isotherm
    // (rho_b = 2.28e-04) stalls at residual 2.3e-03 after 28 Newton iterations,
    // and it is the same point the shipped FMSA (WDA) line has always stopped at.
    //
    // The question a tensor table DOES have is per axis, and every axis is the
    // same scale ladder times that species' bulk density, so one number governs
    // them all:
    //
    //     s_need = max_i ( max_cell rhobar_i / rho_b,i )
    //
    // Reported in the density units the retune already works in -- multiply by
    // the bulk total -- so `retune_wda_ladder` needs no tensor branch of its
    // own and the widening arithmetic is shared with the ray path.
    if (!wda_axes_.empty()) {
        const int nsp = n_species();
        Field bar_t(rho.size(), 0.0);
        smooth(rho, boundary_, bar_t);
        double tot_b = 0.0, s_top = 0.0, s_need = 0.0;
        for (int i = 0; i < nsp; ++i) tot_b += model_->bulk_density(i);
        for (int i = 0; i < nsp; ++i) {
            const auto& ax = wda_axes_[static_cast<std::size_t>(i)];
            const double rb = model_->bulk_density(i);
            if (!(rb > 0.0) || ax.empty()) continue;
            s_top = std::max(s_top, ax.back() / rb);
            double pk = 0.0;
            for (int k = 0; k < r.cells; ++k)
                pk = std::max(pk, bar_t[grid_->index(k, i)]);
            s_need = std::max(s_need, pk / rb);
        }
        // A cell is clamped if any species exceeds its own axis. Count the
        // union of those cells, rather than the number of affected species.
        for (int k = 0; k < r.cells; ++k) {
            for (int i = 0; i < nsp; ++i) {
                const auto& ax = wda_axes_[static_cast<std::size_t>(i)];
                if (!ax.empty() && bar_t[grid_->index(k, i)] > ax.back()) {
                    ++r.clamped;
                    break;
                }
            }
        }
        r.top_node   = s_top * tot_b;
        r.max_rhobar = s_need * tot_b;
        return r;
    }

    r.top_node = wda_rho_nodes_.back();

    // The same smoothed density the blend itself is driven by -- taken through
    // `smooth`, not recomputed, so the report cannot disagree with the thing it
    // is reporting on.
    const int ns = n_species();
    Field bar(rho.size(), 0.0);
    smooth(rho, boundary_, bar);
    for (int k = 0; k < r.cells; ++k) {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) tot += bar[grid_->index(k, i)];
        r.max_rhobar = std::max(r.max_rhobar, tot);
        if (tot > r.top_node) ++r.clamped;
    }
    return r;
}

Functional::WdaCompositionReport
Functional::wda_composition_report(const Field& rho, double floor_fraction) const {
    WdaCompositionReport r;
    const int nc = grid_->n(), ns = n_species();
    r.cells = 0;
    if (!uses_field_kernel() || wda_rho_nodes_.empty() || ns < 2) return r;
    // ns < 2 is not "not applicable" by accident: with one species the
    // composition is 1 by definition and the ray is the whole space, so the
    // limitation this reports does not exist.  Saying so beats reporting 0.
    r.applies = true;

    double tot_b = 0.0;
    for (int i = 0; i < ns; ++i) tot_b += model_->bulk_density(i);
    if (!(tot_b > 0.0)) return r;

    // Same smoothed density the blend reads, through the same routine.
    Field bar(rho.size(), 0.0);
    Boundary b;
    b.kind = Boundary::Kind::kPeriodic;
    smooth(rho, b, bar);

    double peak = 0.0;
    for (int k = 0; k < nc; ++k) {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) tot += bar[grid_->index(k, i)];
        peak = std::max(peak, tot);
    }
    if (!(peak > 0.0)) return r;
    const double floor = floor_fraction * peak;

    // Bins in TOTAL density over [0, peak], which is the axis the blend indexes
    // on -- so a bin is exactly the set of cells that would share a pair of
    // reference nodes.  32 is well above any ladder this feeds, so the ladder
    // interpolates the trajectory rather than the other way round.
    constexpr int kBins = 32;
    std::vector<double> bin_acc(static_cast<std::size_t>(kBins) * ns, 0.0);
    std::vector<double> bin_w(kBins, 0.0);

    for (int k = 0; k < nc; ++k) {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) tot += bar[grid_->index(k, i)];
        if (!(tot > floor)) continue;
        ++r.cells;
        double drift = 0.0;
        for (int i = 0; i < ns; ++i)
            drift += std::fabs(bar[grid_->index(k, i)] / tot
                             - model_->bulk_density(i) / tot_b);
        if (drift > r.max_drift) { r.max_drift = drift; r.at_rhobar = tot; }
        if (tot >= peak) r.drift_at_peak = drift;

        int bin = static_cast<int>(tot / peak * kBins);
        if (bin < 0) bin = 0;
        if (bin >= kBins) bin = kBins - 1;
        bin_w[static_cast<std::size_t>(bin)] += tot;
        for (int i = 0; i < ns; ++i)
            bin_acc[static_cast<std::size_t>(bin) * ns + static_cast<std::size_t>(i)]
                += tot * bar[grid_->index(k, i)];
    }

    for (int q = 0; q < kBins; ++q) {
        if (!(bin_w[static_cast<std::size_t>(q)] > 0.0)) continue;   // no fluid here: assert nothing
        r.ray_totals.push_back((q + 0.5) * peak / kBins);
        for (int i = 0; i < ns; ++i)
            r.ray_comps.push_back(
                bin_acc[static_cast<std::size_t>(q) * ns + static_cast<std::size_t>(i)]
                / bin_w[static_cast<std::size_t>(q)]);
    }
    return r;
}

Functional::TailTableReport
Functional::tail_table_report(const Field& rho, bool measure_accuracy) const {
    TailTableReport r;
    const int nc = grid_->n(), ns = n_species();
    r.cells = nc;
    // kModelScCell_ModelScCell_dCell reads the table too, at rhohat alone -- same all-or-nothing
    // shape as its clamp report.  kModelCell_ModelCell_dCell reads it at rho_avg.
    if (cell_f_from_model()) {
        std::vector<double> lo(static_cast<std::size_t>(ns)), hi(static_cast<std::size_t>(ns));
        if (!model_->tail_table_box(lo.data(), hi.data())) return r;
        r.applies = true;
        const CellRdaState st = cell_rda_state(rho);
        r.peak = st.sigma;
        r.trough = st.sigma;
        if (measure_accuracy) {
            const auto t0 = std::chrono::steady_clock::now();
            r.eta_checked = model_->tail_table_eta_checked();
            r.check_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        for (int i = 0; i < ns; ++i) {
            const double d = model_->hs_diameter(i);
            r.peak_eta += (M_PI / 6.0) * d * d * d * st.sigma[static_cast<std::size_t>(i)];
        }
        r.low_is_below_zero = std::all_of(lo.begin(), lo.end(), [](double v) { return v == 0.0; });
        bool out = false, high = false, low = false;
        for (int i = 0; i < ns; ++i) {
            const double x = st.sigma[static_cast<std::size_t>(i)], hb = hi[static_cast<std::size_t>(i)];
            if (hb > 0.0 && x / hb > r.worst_over) { r.worst_over = x / hb; r.worst_species = i; }
            if (x > hb) high = true;
            if (x < lo[static_cast<std::size_t>(i)]) low = true;
        }
        out = high || low;
        r.outside = out ? nc : 0;
        r.outside_high = high ? nc : 0;
        r.outside_low = low ? nc : 0;
        if (low) {   // every cell reads the table at the one state sigma
            const auto f = model_->beta_f_tail(st.sigma.data());
            if (f) r.low_f_abs = nc * grid_->cell_measure() * std::fabs(*f);
        }
        return r;
    }
    // only the residual rungs read the table -- and kModelSmth_ModelAllRho_dSmthSet, whose bulk IS the model's f_E,
    // read at s (until 2026-11-20 it was missed here, so the app's box retune never ran for it and a dense MOF state
    // left the box -- and the mixture path's fit region -- with no remedy)
    if (!has_residual() && !refree_) return r;
    std::vector<double> lo(static_cast<std::size_t>(ns)),
                        hi(static_cast<std::size_t>(ns));
    if (!model_->tail_table_box(lo.data(), hi.data())) return r;
    r.applies = true;
    r.peak.assign(static_cast<std::size_t>(ns), 0.0);
    r.trough.assign(static_cast<std::size_t>(ns), std::numeric_limits<double>::infinity());
    r.low_is_below_zero = std::all_of(lo.begin(), lo.end(), [](double v) { return v == 0.0; });
    const double hcell = grid_->cell_measure();
    std::vector<double> cell(static_cast<std::size_t>(ns)), cvol(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        const double d = model_->hs_diameter(i);
        cvol[static_cast<std::size_t>(i)] = (M_PI / 6.0) * d * d * d;
    }
    if (measure_accuracy) {
        const auto t0 = std::chrono::steady_clock::now();
        r.eta_checked = model_->tail_table_eta_checked();
        r.check_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    // rhobar, through the SAME smoothing the rung itself uses -- a report that
    // computed its own would be answering a different question.
    Field bar(rho.size(), 0.0);
    if (rmix_) rmix_weight().convolve(rho, boundary_, bar);   // the mixture path's common weight, as it reads f_E
    else smooth(rho, boundary_, bar);
    for (int k = 0; k < nc; ++k) {
        bool out = false, high = false, low = false;
        for (int i = 0; i < ns; ++i) {
            const double v = bar[grid_->index(k, i)];
            r.peak[static_cast<std::size_t>(i)] =
                std::max(r.peak[static_cast<std::size_t>(i)], v);
            r.trough[static_cast<std::size_t>(i)] =
                std::min(r.trough[static_cast<std::size_t>(i)], v);
            cell[static_cast<std::size_t>(i)] = v;
            const double h = hi[static_cast<std::size_t>(i)];
            if (h > 0.0) {
                const double frac = v / h;
                if (frac > r.worst_over) { r.worst_over = frac; r.worst_species = i; }
            }
            if (v > h) { out = true; high = true; }
            if (v < lo[static_cast<std::size_t>(i)]) { out = true; low = true; }
        }
        double eta = 0.0;
        for (int i = 0; i < ns; ++i)
            eta += cvol[static_cast<std::size_t>(i)] * cell[static_cast<std::size_t>(i)];
        r.peak_eta = std::max(r.peak_eta, eta);
        if (out) ++r.outside;
        if (high) ++r.outside_high;
        if (low) {
            ++r.outside_low;
            // the gap (no model value) reads as 0 in the rung too -- see residual_delta
            const auto f = model_->beta_f_tail(cell.data());
            if (f) r.low_f_abs += hcell * std::fabs(*f);
        }
    }
    return r;
}

std::string Functional::TailTableReport::extrapolation_warning() const {
    if (!applies || outside <= 0) return {};
    // Below a zero bottom the model has nothing to extrapolate AWAY from: low_side_note says that.
    if (low_is_below_zero && outside_high <= 0) return {};
    char b[800];
    std::snprintf(b, sizeof b,
                  "\u26a0 EXTRAPOLATED  the free-energy table was read OUTSIDE its box in %d of %d cells "
                  "(%d above the top, peak %.2f x the edge; %d below the bottom): f there continues the "
                  "spline's end cubic -- spline extrapolations, not directly validated model evaluations. "
                  "The result depends on this extrapolation; its suitability for the intended model and "
                  "accuracy target requires separate assessment",
                  outside, cells, outside_high, worst_over, outside_low);
    return b;
}

std::string Functional::TailTableReport::low_side_note() const {
    if (!applies || outside_low <= 0 || !low_is_below_zero) return {};
    std::string fl;
    char b[900];
    for (double v : trough) { std::snprintf(b, sizeof b, " %.3e", v); fl += b; }
    std::snprintf(b, sizeof b,
                  "BELOW THE BOX  rhobar < 0 in %d of %d cells (floor%s): negative component densities lie "
                  "outside the bulk model's physical density domain; the table's end cubic continued below 0 "
                  "is the numerical extension this run/table/code version uses there, part of its discrete "
                  "functional. B = sum over those cells of dV |beta f_tail| = %.3e, a frozen-profile "
                  "contribution scale: on a residual rung it bounds the fixed-profile change in betaOmega "
                  "from zeroing only that term (kernel, baseline, weights and all other terms kept), not the "
                  "change after re-solving, nor the difference to any other extension",
                  outside_low, cells, fl.c_str(), low_f_abs);
    return b;
}

std::string Functional::TailTableReport::accuracy_warning() const {
    if (!applies || !(peak_eta > eta_checked)) return {};   // NaN (not measured) compares false
    char b[1200];   // 466 literal bytes + two %.4f of any double (<= 314 each)
    std::snprintf(b, sizeof b,
                  "\u26a0 TABLE PAST ITS MEASURED RANGE  the largest eta at which the final state queries "
                  "the free-energy table, %.4f, exceeds %.4f, the screening level of the table's sampled "
                  "slope check (the lowest labelled eta of a failing tested sample, or the box-corner eta by "
                  "convention if none fails): a possible accuracy concern. It does not establish that the "
                  "discrepancy at the final state's own compositions exceeds the tolerance, and its absence "
                  "is not an accuracy certificate",
                  peak_eta, eta_checked);
    return b;
}

Functional::PackingReport Functional::packing_report(const Field& rho) const {
    PackingReport r;
    if (!sep_weights_ || !(uses_field_kernel() || kernel_exact_at_every_density())) return r;
    r.applies = true;
    const int nc = grid_->n(), ns = n_species();
    r.cells = nc;
    // rhobar through the SAME smoothing the rung uses (delta: rho itself; Tarazona: its root)
    Field bar(rho.size(), 0.0);
    smooth(rho, boundary_, bar);
    const double c = M_PI / 6.0;
    for (int k = 0; k < nc; ++k) {
        double eta = 0.0;
        for (int i = 0; i < ns; ++i)
            eta += c * cube(diam_[static_cast<std::size_t>(i)]) * bar[grid_->index(k, i)];
        r.peak_eta = std::max(r.peak_eta, eta);
        if (eta >= PackingReport::kWarnEta) ++r.over;
    }
    return r;
}

std::string Functional::PackingReport::summary() const {
    if (!applies) return "packing   not applicable (the kernel is not the closed form read at rhobar)";
    char buf[400];
    std::snprintf(buf, sizeof buf,
                  "packing   kernel argument: peak eta(rhobar) %.4f; %d of %d cells at eta >= %.2f%s",
                  peak_eta, over, cells, kWarnEta,
                  over ? "  <-- WARNING: the closed-form kernel is evaluated at or past the hard-sphere "
                         "pole (eta = 1); results here are not FMSA's. See WEIGHTSPEC.md section 8."
                       : "");
    return buf;
}

std::string Functional::SpinodalReport::summary() const {
    if (!applies)
        return "spinodal  not asked (the model reports no indicator, or no rung "
               "reads rhobar)";
    char buf[700];
    // Both routes, and the overlap named.  Reporting only the model's line is
    // what let a compressibility-stable saddle through unremarked.
    std::snprintf(buf, sizeof buf,
                  "spinodal  %d of %d cells probed\n"
                  "    model route (det F(0), compressibility): %d stable, "
                  "%d UNSTABLE, %d NO SOLUTION; worst %+.4f\n"
                  "    THIS functional's route (energy):        %d stable, "
                  "%d SADDLE, %d no answer; worst pivot %+.4g\n"
                  "    %s%d cell(s) the model admits and this functional calls "
                  "a SADDLE\n"
                  "    rhobar spans eta %.4f..%.4f, x_0 %.4f..%.4f",
                  probed, cells,
                  stable, unstable, fold, worst,
                  func_stable, func_unstable, func_none, func_worst,
                  admitted_saddles ? "⚠ " : "", admitted_saddles,
                  eta_lo, eta_hi, x_lo, x_hi);
    return buf;
}

std::string Functional::TailGapReport::summary() const {
    if (!applies) return "tail gap  not asked (no rung reads f_model(rhobar))";
    char buf[240];
    if (missing == 0)
        std::snprintf(buf, sizeof buf,
                      "tail gap  0 of %d cells without a model free energy",
                      cells);
    else
        std::snprintf(buf, sizeof buf,
                      "tail gap  %d of %d cells have NO model free energy "
                      "(densest at eta %.4f); the rung silently used its own "
                      "baseline there",
                      missing, cells, worst_eta);
    return buf;
}

Functional::TailGapReport
Functional::tail_gap_report(const Field& rho) const {
    TailGapReport r;
    const int nc = grid_->n(), ns = n_species();
    if (!has_residual()) return r;
    r.applies = true;
    Field bar(rho.size(), 0.0);
    smooth(rho, boundary_, bar);
    std::vector<double> cell(static_cast<std::size_t>(ns));
    for (int k = 0; k < nc; ++k) {
        double tot = 0.0, eta = 0.0;
        for (int i = 0; i < ns; ++i) {
            cell[static_cast<std::size_t>(i)] = bar[grid_->index(k, i)];
            tot += cell[static_cast<std::size_t>(i)];
            const double d = model_->hs_diameter(i);
            eta += (kPi / 6.0) * cell[static_cast<std::size_t>(i)] * d * d * d;
        }
        if (!(tot > 0.0)) continue;
        ++r.cells;
        if (!model_->beta_f_tail(cell.data())) {
            ++r.missing;
            r.worst_eta = std::max(r.worst_eta, eta);
        }
    }
    return r;
}

void Functional::bulk_hessian_hard_spheres(const double* rho, double* H) const {
    const int ns = model_->n_species();
    std::fill(H, H + static_cast<std::size_t>(ns) * ns, 0.0);
    // n_alpha is LINEAR in rho, so the chain rule is just the moments on both sides and there is no second term.
    NAlpha n{};
    std::vector<double> mm(static_cast<std::size_t>(ns) * 6, 0.0);
    for (int i = 0; i < ns; ++i) {
        double m[6];
        weight_moments(0.5 * model_->hs_diameter(i), m);
        for (int q = 0; q < 6; ++q) mm[static_cast<std::size_t>(i) * 6 + q] = m[q];
        n.n0 += rho[i] * m[0];
        n.n1 += rho[i] * m[1];
        n.n2 += rho[i] * m[2];
        n.n3 += rho[i] * m[3];
    }
    // With the packing cap on, the FMT reads min(n3, cap) and is flat in n3 past it (row and column 3 zero),
    // as in hessian_vector; the wall reads the raw n3.
    const double n3_raw = n.n3;
    const bool cp = fmt_capped(n3_raw, fmt_n3_cap_);
    if (cp) n.n3 = fmt_n3_cap_;
    PhiHessian ph = phi_fmt_hessian(n, flavour_);
    if (cp)
        for (int a = 0; a < 6; ++a) ph.h[3][a] = ph.h[a][3] = 0.0;
    // n3 is index 3; the wall is a function of n3 alone, so it contributes to
    // that diagonal entry and to nothing else.
    ph.h[3][3] += n3_wall(n3_raw, n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d2;
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            double acc = 0.0;
            for (int a = 0; a < 6; ++a)
                for (int b = 0; b < 6; ++b)
                    acc += mm[static_cast<std::size_t>(i) * 6 + a] * ph.h[a][b]
                         * mm[static_cast<std::size_t>(j) * 6 + b];
            H[static_cast<std::size_t>(i) * ns + j] += acc;
        }
}

std::optional<double> Functional::bulk_stability(const double* rho) const {
    const int ns = model_->n_species();

    // d2(beta f)/drho_i drho_j, assembled the way THIS functional assembles f.
    std::vector<double> H(static_cast<std::size_t>(ns) * ns, 0.0);

    // ── ideal ────────────────────────────────────────────────────────────
    for (int i = 0; i < ns; ++i) {
        if (!(rho[i] > 0.0) || !std::isfinite(rho[i])) return std::nullopt;   // finite log domain
        H[static_cast<std::size_t>(i) * ns + i] += 1.0 / rho[i];
    }

    // ── FMT (+ the n3 wall) ─────────────────────────────────────────────────
    {
        std::vector<double> Hhs(static_cast<std::size_t>(ns) * ns, 0.0);
        bulk_hessian_hard_spheres(rho, Hhs.data());
        for (std::size_t q = 0; q < Hhs.size(); ++q) H[q] += Hhs[q];
    }

    // ── the tail, as THIS rung builds it ─────────────────────────────────
    //
    // Mean-field rungs: f_tail = 1/2 Sum rho_i rho_j M_ij, so the Hessian is
    // that rung's OWN moment.  Residual rungs carry the model's f_tail and ask it;
    // if it has no Hessian to give there is no functional-route answer, which
    // is reported rather than guessed.
    if (has_residual()) {
        std::vector<double> ht(static_cast<std::size_t>(ns) * ns, 0.0);
        if (!model_->beta_f_tail_hess(rho, ht.data())) return std::nullopt;
        for (std::size_t q = 0; q < ht.size(); ++q) H[q] += ht[q];
    } else if (cell_f_from_model()) {
        // The k = 0 curvature of the cell RDA's uniform limit is f'' of its f source
        // (CELL_RDA.md, M3) -- the model's here.  kMfScCell_ModelScCell_dCell's is the moment,
        // which the branch below already returns.
        double f0 = 0.0;
        std::vector<double> g(static_cast<std::size_t>(ns)), ht(static_cast<std::size_t>(ns) * ns);
        try {
            cell_rda_f(rho, 2, &f0, g.data(), ht.data(), nullptr);
        } catch (const std::domain_error&) {
            return std::nullopt;
        }
        for (std::size_t q = 0; q < ht.size(); ++q) H[q] += ht[q];
    } else if (kernel_exact_at_every_density()) {
        // grad grad f -- K0 exactly for one species, the ray free energy's own Hessian in ray mode
        std::vector<double> Hf(static_cast<std::size_t>(ns) * ns, 0.0);
        wda_exact_bulk(rho, nullptr, nullptr, Hf.data());
        for (std::size_t q = 0; q < Hf.size(); ++q) H[q] += Hf[q];
    } else {
        // The rung's OWN tail Hessian, which is not always the potential's
        // moment -- read from `baseline_hessian`, the one place that already
        // knows each rung's quadratic form, so the two cannot drift apart.
        //
        // This used to be a bare tail_->moment for every non-residual rung.
        // hessian_vector has always disagreed: tail_kernel_apply ends on
        // (uses_bulk_kernel() ? *rda_tail_ : *tail_), and its own comment gives
        // the reason -- "a second derivative sees only the quadratic part, so
        // the reference mu and the Delta rho shift both drop out and every rung
        // reduces to its kernel".  Measured gap at eta = 0.30, on BOTH rungs
        // whose kernel is not the potential: 12.9 %, the same to every digit,
        // because at rho_b the ladder blend IS the model's kernel there.
        // Gated by A-RD, which fixes the ratio on kMfPotW_NoKernel_NoQuad and requires every
        // other rung to reproduce it.
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                H[static_cast<std::size_t>(i) * ns + j] += baseline_hessian(i, j, rho);
    }

    // Missing or non-finite curvature is not a stability classification.
    // Check the whole matrix before an early non-positive pivot can hide a
    // malformed component elsewhere (including an unused upper triangle).
    for (double x : H)
        if (!std::isfinite(x)) return std::nullopt;

    // ── smallest LDL^T pivot ─────────────────────────────────────────────
    //
    // Positive definite <=> every pivot positive, so the smallest pivot is a
    // sign-correct scalar for "is this a minimum".  Stops at the first
    // non-positive one and returns it: past that the factorisation is not
    // defined and the answer is already known.
    std::vector<double> L(static_cast<std::size_t>(ns) * ns, 0.0), d(static_cast<std::size_t>(ns), 0.0);
    double worst = 0.0;
    for (int j = 0; j < ns; ++j) {
        double dj = H[static_cast<std::size_t>(j) * ns + j];
        for (int k = 0; k < j; ++k)
            dj -= L[static_cast<std::size_t>(j) * ns + k] * L[static_cast<std::size_t>(j) * ns + k]
                * d[static_cast<std::size_t>(k)];
        if (!std::isfinite(dj)) return std::nullopt;
        d[static_cast<std::size_t>(j)] = dj;
        if (j == 0 || dj < worst) worst = dj;
        if (!(dj > 0.0)) return worst;          // not positive definite
        for (int i = j + 1; i < ns; ++i) {
            double v = H[static_cast<std::size_t>(i) * ns + j];
            for (int k = 0; k < j; ++k)
                v -= L[static_cast<std::size_t>(i) * ns + k] * L[static_cast<std::size_t>(j) * ns + k]
                   * d[static_cast<std::size_t>(k)];
            const double lij = v / dj;
            if (!std::isfinite(lij)) return std::nullopt;
            L[static_cast<std::size_t>(i) * ns + j] = lij;
        }
    }
    return worst;
}

Functional::SpinodalReport
Functional::spinodal_report(const Field& rho, int max_probes) const {
    SpinodalReport r;
    const int nc = grid_->n(), ns = n_species();
    // ⚠ Not `has_residual()`.  That predicate is about who reads
    // beta_f_tail, and it left this report BLIND on exactly the rungs OZ
    // uses: kMfBulk_ModelWtd_dBulk and kModelWtd_ModelWtd_dBulk_ResWtdQuad consume the model at rhobar
    // through the localised kernel blend, so "does the profile enter the
    // model's own two-phase dome?" is the same question there and was simply
    // never asked.  kMfBulk_ModelBulk_dBulk is excluded on purpose -- it expands about rho_b and
    // has no rhobar at all.
    if (!has_residual() && !uses_field_kernel()) return r;
    {   // does the model answer at all?  Ask once, at the bulk state.
        std::vector<double> rb(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = model_->bulk_density(i);
        if (!model_->spinodal_indicator(rb.data())) return r;
    }
    r.applies = true;

    Field bar(rho.size(), 0.0);
    smooth(rho, boundary_, bar);

    // Count the cells the rung evaluates first, so `probed` is a fraction OF
    // something rather than a bare number.
    std::vector<int> live;
    live.reserve(static_cast<std::size_t>(nc));
    for (int k = 0; k < nc; ++k) {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) tot += bar[grid_->index(k, i)];
        if (tot > 0.0) live.push_back(k);
    }
    r.cells = static_cast<int>(live.size());
    const int stride = max_probes > 0 && r.cells > max_probes
                     ? (r.cells + max_probes - 1) / max_probes : 1;

    r.eta_lo = 1e300; r.eta_hi = -1e300;
    r.x_lo = 1e300;   r.x_hi = -1e300;
    std::vector<double> cell(static_cast<std::size_t>(ns));
    for (std::size_t q = 0; q < live.size(); q += static_cast<std::size_t>(stride)) {
        const int k = live[q];
        double tot = 0.0, eta = 0.0;
        for (int i = 0; i < ns; ++i) {
            cell[static_cast<std::size_t>(i)] = bar[grid_->index(k, i)];
            tot += cell[static_cast<std::size_t>(i)];
            const double d = model_->hs_diameter(i);
            eta += (kPi / 6.0) * cell[static_cast<std::size_t>(i)] * d * d * d;
        }
        ++r.probed;
        r.eta_lo = std::min(r.eta_lo, eta);
        r.eta_hi = std::max(r.eta_hi, eta);
        if (tot > 0.0) {
            const double x0 = cell[0] / tot;
            r.x_lo = std::min(r.x_lo, x0);
            r.x_hi = std::max(r.x_hi, x0);
        }
        // ── the same cell, on BOTH routes ────────────────────────────────
        //
        // The model's indicator is a COMPRESSIBILITY statement; this
        // functional's free energy is built the ENERGY way, and they disagree
        // in sign past beta eps ~ 0.97.  Counting only the model's answer let
        // a state it calls stable be handed to a minimiser that considers it a
        // SADDLE -- and nothing said so.  Both are counted now, and so is the
        // overlap that matters: admitted_saddles.
        const auto fs = bulk_stability(cell.data());
        if (!fs) ++r.func_none;
        else if (*fs > 0.0) ++r.func_stable;
        else { ++r.func_unstable; r.func_worst = std::min(r.func_worst, *fs); }

        const auto ind = model_->spinodal_indicator(cell.data());
        if (ind && *ind > 0.0 && fs && *fs <= 0.0) ++r.admitted_saddles;
        if (!ind) { ++r.fold; continue; }
        if (*ind <= 0.0) { ++r.unstable; r.worst = std::min(r.worst, *ind); }
        else             ++r.stable;
    }
    if (r.probed == 0) { r.eta_lo = r.eta_hi = r.x_lo = r.x_hi = 0.0; }
    return r;
}

// ── feeding the profile's rhobar range back into the ladder ───────────────

std::string WdaCoverage::summary() const {
    if (!applies) return "WDA coverage: not applicable (no reference table)";
    char b[420];
    // ⚠ Name the peak's PROVENANCE.  "peak rhobar" used to mean the converged
    // profile's, and a retune driven by that leaves the clamping that happened
    // on the way in place.  When the path went higher, say so and by how much.
    char via[256] = "";
    if (path_exceeded_endpoint)
        std::snprintf(via, sizeof via,
                      " [⚠ the PATH crossed the top node at %.4g while the "
                      "converged profile (%.4g) did not -- cells WERE clamped "
                      "during the solve and the endpoint does not show it]",
                      path_peak_rhobar, endpoint_rhobar);
    if (covered) {
        std::snprintf(b, sizeof b,
                      "WDA coverage: COVERED -- peak rhobar %.4g is %.2f x "
                      "inside the top node %.4g, %d of %d cells clamped%s",
                      max_rhobar, top_node > 0.0 ? max_rhobar / top_node : 0.0,
                      top_node, clamped, cells, via);
        return b;
    }
    const char* why =
        ceiling_is_model
            ? "; the MODEL is the ceiling -- it could not solve that high, so "
              "no ladder reaches the peak and the clamp is about the fluid"
        : ceiling_is_eta
            ? "; eta_max is the ceiling -- there is no homogeneous fluid at the "
              "peak to tabulate, so widening would invent a reference state"
            : "";
    std::snprintf(b, sizeof b,
                  "WDA coverage: NOT covered -- peak rhobar %.4g is %.2f x the "
                  "top node %.4g, %d of %d cells clamped; would need scale_max "
                  "%.4g%s", max_rhobar,
                  top_node > 0.0 ? max_rhobar / top_node : 0.0, top_node,
                  clamped, cells, want_scale_max, why);
    return b;
}

WdaCoverage wda_coverage(const Functional& F, const Field& rho, double margin) {
    WdaCoverage c;
    const Functional::WdaClampReport r = F.wda_clamp_report(rho);
    c.applies = r.applies;
    if (!c.applies) return c;
    c.max_rhobar = r.max_rhobar;
    c.top_node   = r.top_node;
    c.clamped    = r.clamped;
    c.cells      = r.cells;
    // COVERED is "no cell clamped", not "the peak is below the top node".  They
    // are the same statement, but the first is the one the blend actually acts
    // on, and it is counted by the same routine the blend is driven by.
    c.covered = (r.clamped == 0);

    const WdaLadder& L = F.wda_ladder();
    c.ceiling_is_eta   = L.eta_bound;
    c.ceiling_is_model = L.truncated;

    double tot_b = 0.0;
    for (int i = 0; i < F.n_species(); ++i) tot_b += F.model().bulk_density(i);
    // ⚠ The final profile's peak is not what the ladder had to cover.  The
    // solver's PATH can overshoot and be clamped on the way, and converge to
    // something that fits -- so a retune driven by the endpoint alone leaves
    // the clamping that actually happened unaddressed.  The table retune has
    // taken the path peak into account for a while; the ladder did not.
    const double path_peak = F.peak_rhobar_total_seen();
    c.endpoint_rhobar = r.max_rhobar;          // keep it; max_rhobar is about to move
    c.path_peak_rhobar = path_peak;
    // ⚠ The threshold is tied to what the flag is FOR, not to a small number.
    //
    // First attempt used a bare `>`, and it fired on every run: the two are
    // computed at different moments -- the path peak while evaluating, the
    // endpoint from the profile that is returned -- so the last trial point
    // leaves them differing in the last bits even when nothing overshot.  The
    // report then said "the PATH peaked at 0.2907, above the converged
    // 0.2907", which contradicts itself and teaches the reader to skip it.
    //
    // Tightening to 1e-9 relative did not help, because the real excess is
    // around 1e-4 -- still pure trial-point noise, and still not overshoot.
    //
    // What the flag exists to catch is an excess that CHANGES THE VERDICT: the
    // path crossed the top node while the endpoint did not, so a retune driven
    // by the endpoint alone concludes "covered" about a ladder that clamped.
    // Anything smaller changes no decision, so it is not reported.
    c.path_exceeded_endpoint =
        r.max_rhobar > 0.0 && path_peak > r.top_node && r.max_rhobar <= r.top_node;
    c.max_rhobar = std::max(c.max_rhobar, path_peak);
    c.want_scale_max = (tot_b > 0.0) ? margin * c.max_rhobar / tot_b : 0.0;
    return c;
}

WdaLadderSpec scout_wda_spec(const WdaLadderSpec& full) {
    WdaLadderSpec s = full;
    // 1 and 2 are the floor, not a tuned choice: n_down >= 1 is required, and
    // n_up >= 2 keeps a node strictly between rho_b and the ceiling so the
    // scout's own blend is not a single interval in the ordinary derived-ratio
    // regime. Explicit ratios, extended ceilings and near-bulk ceilings can
    // change the node count; the projection preserves all those policies.
    s.n_down = 1;
    s.n_up   = 2;
    return s;
}

bool adopt_wda_ray(const Functional::WdaCompositionReport& cm,
                   WdaLadderSpec& spec, double tol) {
    if (!cm.applies || cm.ray_totals.empty()) return false;
    // Nothing to fix: the profile's composition never leaves the reservoir's,
    // so the straight path is the measured one.
    if (!(cm.max_drift > tol)) return false;

    // Converged: the trajectory already in `spec` is the one just measured, to
    // within a composition difference the blend could not resolve anyway.
    if (spec.ray_totals.size() == cm.ray_totals.size()
        && spec.ray_comps.size() == cm.ray_comps.size()) {
        // Sample vectors alone do not identify an interpolated path: moving
        // their total-density coordinates changes the direction at a fixed
        // density. Compare the coordinates on their own density scale too.
        double coordinate_change = 0.0, coordinate_scale = 0.0;
        for (std::size_t q = 0; q < cm.ray_totals.size(); ++q) {
            coordinate_change = std::max(coordinate_change,
                std::fabs(spec.ray_totals[q] - cm.ray_totals[q]));
            coordinate_scale = std::max(coordinate_scale, std::fabs(cm.ray_totals[q]));
        }
        double worst = 0.0;
        for (std::size_t q = 0; q < cm.ray_comps.size(); ++q)
            worst = std::max(worst, std::fabs(spec.ray_comps[q] - cm.ray_comps[q]));
        // Relative to the trajectory's own scale: these are densities, and on
        // the IRMOF-1 sample they are ~1e-06, where an absolute 1e-03 would
        // call every trajectory converged before the first pass.
        double scale = 0.0;
        for (const double v : cm.ray_comps) scale = std::max(scale, std::fabs(v));
        if (scale > 0.0 && worst <= tol * scale
            && coordinate_scale > 0.0 && coordinate_change <= tol * coordinate_scale)
            return false;
    }
    spec.ray_totals = cm.ray_totals;
    spec.ray_comps  = cm.ray_comps;
    return true;
}

bool retune_wda_ladder(const WdaCoverage& cov, WdaLadderSpec& spec) {
    if (!cov.applies) return false;

    // A range has two ends, and so does this.  Widening is the obvious half --
    // the peak was outside the table.  TIGHTENING is the half that actually
    // buys accuracy: the blend is linear in rhobar between neighbours, so a
    // ladder 2.6x wider than the profile ever reaches spends most of its nodes
    // on densities the fluid never visits.  Both ends are the same request:
    // put the nodes where rhobar is.
    double want = cov.want_scale_max;

    // Never below the bulk plus a margin.  Two nodes have to sit above rho_b
    // for the blend to interpolate there at all, and a table that does not
    // reach the bulk is refused outright -- see build_wda_ladder.  A depleted
    // profile (peak rhobar below rho_b, which a repulsive wall gives) would
    // otherwise tighten the ladder straight into that refusal.
    constexpr double kMinTop = 1.2;
    if (want < kMinTop) want = kMinTop;

    // Growing into the physics cap is refused; both flags say the peak sits
    // where no homogeneous reference exists -- one by the eta guess, one
    // because the model actually failed there -- and a wider request would be
    // ignored or answered with a state that is not a fluid.  Neither blocks
    // tightening, which only ever moves the ceiling down.
    if (want > spec.scale_max && (cov.ceiling_is_eta || cov.ceiling_is_model))
        return false;

    // 10%, not 0.1%: each pass is a full table rebuild plus a solve, and the
    // peak moves a little every time the kernel does.  Chasing that would
    // rebuild forever for a ladder that is already the right size.
    if (std::fabs(want / spec.scale_max - 1.0) < 0.10) return false;
    spec.scale_max = want;
    return true;
}

void Functional::tail_kernel_apply(const Field& x, const Boundary& b,
                                   Field& out) const {
    // The cell RDA's tail is not a linear operator on the density -- N and Phi couple
    // every cell to every other -- so there is nothing for this to apply.  Its
    // three consumers are branched before they get here; reaching this is a
    // new call site that forgot to, and it must say so rather than convolve
    // the potential and describe a different functional.
    if (uses_cell_scalar())
        throw std::logic_error("cdft::Functional: tail_kernel_apply reached on a cell-RDA "
                               "rung, which has no linear tail operator");
    if (tail_kind_ == TailTreatment::kMfDeltaW_NoKernel_NoQuad) {
        // Local: out_i(z) = Sum_j x_j(z) M_ij.  No neighbours, hence no
        // boundary -- which is exactly what this rung gives up.
        const int nc = grid_->n(), ns = n_species();
        out.assign(x.size(), 0.0);
        for (int k = 0; k < nc; ++k)
            for (int i = 0; i < ns; ++i) {
                double acc = 0.0;
                for (int j = 0; j < ns; ++j)
                    acc += x[grid_->index(k, j)] * tail_->moment(i, j);
                out[grid_->index(k, i)] = acc;
            }
        return;
    }
    if (tail_kind_ == TailTreatment::kMfWtd_NoKernel_NoQuad) {
        // F = Int f_tail(rhobar(r)) dr  with  f_tail(rho) = 1/2 SumSum rho_i rho_j M_ij
        // and rhobar_j = w_j (*) rho_j, w_j the normalised sphere of radius R_j.
        //
        // The free energy is a function of the SMOOTHED densities -- not of the
        // bare density evaluated at a smoothed argument.  That matters here
        // because the weight is per species: the asymmetric form
        // 1/2 Int rho_i M_ij rhobar_j is not symmetric under i<->j when
        // w_i != w_j, so its gradient carries two pieces that do not combine
        // and psi stops being the derivative of the value.  (Measured 147%
        // before this was fixed, while the Hessian still matched the gradient
        // -- the operator was self-consistent, the VALUE was not.)
        //
        // So the operator is W M W: smooth, multiply by the moment, smooth
        // again.  W and M are both symmetric, hence so is W M W, and psi is
        // then exactly the gradient of 1/2 Int rho psi.
        const int nc = grid_->n(), ns = n_species();


        Field bar, mid;
        smooth(x, b, bar);
        mid.assign(x.size(), 0.0);
        for (int k = 0; k < nc; ++k)
            for (int i = 0; i < ns; ++i) {
                double acc = 0.0;
                for (int j = 0; j < ns; ++j)
                    acc += bar[grid_->index(k, j)] * tail_->moment(i, j);
                mid[grid_->index(k, i)] = acc;
            }
        smooth(mid, adjoint_boundary(), out);
        return;
    }
    (uses_bulk_kernel() ? *rda_tail_ : *tail_).convolve(x, b, out);
}

namespace {
/// rows[m][k] over flat storage [m * stride + k]
struct RowView {
    double* base;
    std::size_t stride;
    double* operator[](std::size_t m) const { return base + m * stride; }
};
}  // namespace

void Functional::tail_hessian_apply(const Field& v, const Boundary& b,
                                    Field& out, const Field* rho) const {
    if (uses_cell_scalar()) {
        // (H v)_s = 2 Sum_m calF_m (Sum_t K^m_st * v_t - Sum_t M^m_st <v_t>/V)
        //         + Sum_t calF_{N_s N_t} <v_t> + 2 Sum_m calF_{N_s m} <A^m, v>
        //         + Sum_m (2 Sum_t calF_{m N_t} <v_t> + 4 Sum_n calF_mn <A^n, v>) A^m_s
        //
        // The kernel part plus a correction of rank <= ns(M+1) in the fields
        // {1_s, A^m}.  Symmetric term by term: each constant column pairs with a
        // <v_t> row, and A^m <A^n, v> with its transpose under calF_mn = calF_nm.
        if (!rho)
            throw std::logic_error("cdft::Functional: the cell-RDA Hessian depends on rho "
                                   "through rhohat and cannot be applied without it");
        CellRdaEval e;
        cell_rda_evaluate(*rho, e, true);
        const int ns = n_species(), nc = grid_->n(), M = wda_table_count();
        const std::size_t n1 = static_cast<std::size_t>(ns);
        const std::size_t Q = n1 + static_cast<std::size_t>(M);
        const double hcell = grid_->cell_measure();
        std::vector<double> vint(n1, 0.0);
        for (int s = 0; s < ns; ++s) {
            Accum a;
            for (int k = 0; k < nc; ++k) a += v[grid_->index(k, s)];
            vint[static_cast<std::size_t>(s)] = a.total() * hcell;
        }
        // A cell REGION chi (set_cell_region) changes two things, both exactly zero without one:
        //   A^m_s  ->  A^m_s - <chi, A^m_s>/V      wherever dPhi_m/drho appears (the rank part), and
        //   K^m    ->  P^T K^m P ,  P v = v - chi <1, v>/V      (Phi's own Hessian; for chi = 1 it is the
        //                                                         K - M/V of the line above).
        const bool masked = !cell_mask_.empty();
        std::vector<double> Av(static_cast<std::size_t>(M), 0.0);
        for (int m = 0; m < M; ++m) {
            const auto mm = static_cast<std::size_t>(m);
            if (!e.live[mm]) continue;
            Accum a;
            for (std::size_t q = 0; q < v.size(); ++q) a += e.A[mm][q] * v[q];
            Av[mm] = a.total() * hcell;
            if (masked)
                for (std::size_t t = 0; t < n1; ++t) Av[mm] -= e.amean[mm * n1 + t] * vint[t];
        }
        auto Fpp = [&](std::size_t a, std::size_t c) { return e.Fpp[a * Q + c]; };
        std::vector<double> cst(n1, 0.0);
        for (std::size_t s = 0; s < n1; ++s) {
            double c = 0.0;
            for (std::size_t t = 0; t < n1; ++t) c += Fpp(s, t) * vint[t];
            for (int m = 0; m < M; ++m) {
                const auto mm = static_cast<std::size_t>(m);
                if (!e.live[mm]) continue;
                c += 2.0 * Fpp(s, n1 + mm) * Av[mm];
                if (masked) continue;                       // the projected convolution below carries it
                double mv = 0.0;
                for (std::size_t t = 0; t < n1; ++t)
                    mv += wda_tables_[mm]->moment(static_cast<int>(s), static_cast<int>(t)) * vint[t];
                c -= 2.0 * e.Fp[n1 + mm] * mv / e.volume;
            }
            cst[s] = c;
        }
        Field pv;
        if (masked) {                                       // P v
            pv = v;
            for (int s = 0; s < ns; ++s) {
                const double sub = vint[static_cast<std::size_t>(s)] / e.volume;
                for (int k = 0; k < nc; ++k)
                    pv[grid_->index(k, s)] -= cell_mask_[static_cast<std::size_t>(k)] * sub;
            }
        }
        out.assign(v.size(), 0.0);
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nc; ++k) out[grid_->index(k, s)] = cst[static_cast<std::size_t>(s)];
        Field Kv = grid_->make_field(ns, 0.0);
        for (int m = 0; m < M; ++m) {
            const auto mm = static_cast<std::size_t>(m);
            if (!e.live[mm]) continue;
            wda_tables_[mm]->convolve(masked ? pv : v, b, Kv);
            double coef = 0.0;
            for (std::size_t t = 0; t < n1; ++t) coef += 2.0 * Fpp(n1 + mm, t) * vint[t];
            for (int n = 0; n < M; ++n)
                if (e.live[static_cast<std::size_t>(n)])
                    coef += 4.0 * Fpp(n1 + mm, n1 + static_cast<std::size_t>(n)) * Av[static_cast<std::size_t>(n)];
            const double c1 = 2.0 * e.Fp[n1 + mm];
            for (std::size_t q = 0; q < out.size(); ++q)
                out[q] += c1 * Kv[q] + coef * e.A[mm][q];
            if (masked)                                     // P^T (K P v), and A -> A - <chi, A>/V
                for (int s = 0; s < ns; ++s) {
                    Accum a;
                    for (int k = 0; k < nc; ++k)
                        a += cell_mask_[static_cast<std::size_t>(k)] * Kv[grid_->index(k, s)];
                    const double shift = c1 * a.total() * hcell / e.volume
                                       + coef * e.amean[mm * n1 + static_cast<std::size_t>(s)];
                    for (int k = 0; k < nc; ++k) out[grid_->index(k, s)] -= shift;
                }
        }
        return;
    }
    if (kernel_exact_at_every_density()) {
        if (!rho) throw std::logic_error("cdft::Functional: kCompressSmth_ModelAllRho_dSmthSet's Hessian needs the state rho");
        if (rmix_) refree_mix_hessian(*rho, v, b, out);
        else wda_exact_hessian(*rho, v, b, out);
        return;
    }
    if (f_is_a_model_ray()) {
        if (!rho) throw std::logic_error("cdft::Functional: kRayWtd_NoKernel_NoQuad's Hessian needs the state rho");
        wda_ca_hessian(*rho, v, b, out);
        return;
    }
    if (quad_on_smoothed_fluctuation()) {
        if (!rho)
            throw std::logic_error("cdft::Functional: WdaFluct's Hessian depends on rho through the "
                                   "smoothed reference density and cannot be applied without it");
        wda_fluct_hessian(*rho, v, out);
        return;
    }
    if (uses_field_kernel() && rho) {
        // The EXACT second derivative, lambda's own rho-dependence included.
        //
        //   F = 1/2 Sum_m Int lambda_m(rhobar_tot) d.(K^m * d),   d = rho - rho_b
        //
        // Differentiating twice along v gives the frozen-lambda part plus three
        // more, with u := Sum_i (w_i * v_i) the smoothed total of the direction
        // and A^m := K^m * d evaluated at the current rho:
        //
        //   N1 = 1/2 Sum_m lambda'_m u A^m_j
        //   N2 = 1/2 Sum_m [K^m * (lambda'_m u d)]_j
        //   N3 = w_j * ( Sum_m lambda'_m (v.A^m) )
        //
        // General blends also carry lambda'' contracted with the smoothed
        // direction (D2v below). Only the interior of a linear blend has no
        // such term; polynomial/separable, Hermite and spline blends need it.
        //
        // The factors are worth checking rather than trusting, and the check is
        // symmetry: N1 alone pairs with N3 at 1/2 against 1, i.e. NOT adjoint.
        // Only N1 and N2 TOGETHER balance N3 -- because d.(K^m * a) = a.(K^m * d)
        // by the kernel's own symmetry.  So dropping either one breaks
        // <a, Hv> = <Ha, v>, which is what H-4 measures.
        const int nc = grid_->n(), ns = n_species();
        const int M = static_cast<int>(wda_tables_.size());
        SmoothState sst;
        smooth_state(*rho, boundary_, sst);
        const Field& bar = sst.bar;
        // the first derivative dF/drhobar_g = 1/2 Sum_m dlambda_m/drhobar_g Q_m, for the
        // curvature of a nonlinear smoothing (Tarazona); accumulated below at no extra convolution
        Field Scur = grid_->make_field(ns, 0.0);
        // ── ray and tensor, ONE formula ───────────────────────────────────
        //
        // The two table shapes differ only in the RANK of lambda's derivatives.
        // On a ray lambda sees the total alone, so d lambda / d rhobar_g is the
        // same for every g and d2 lambda / d rhobar_g d rhobar_h is one scalar
        // repeated.  A tensor table is multilinear in the density VECTOR: the
        // pure squares vanish and the CROSS terms do not.
        //
        // Carrying the species-resolved form throughout makes the ray a special
        // case rather than a second path, and it is what lets a tensor table
        // report a Hessian at all.  It was REFUSED until 2026-09-01 on the
        // ground that the cross term was "not yet derived" -- it is
        // +/- slope_g slope_h times the remaining factors, and it costs no
        // extra convolution, because it multiplies Q_m, which every Hessian
        // application already forms for N3.
        std::vector<double> lam(static_cast<std::size_t>(M)),
                            dl(static_cast<std::size_t>(M) * ns),
                            d2l(static_cast<std::size_t>(M) * ns * ns),
                            bk(static_cast<std::size_t>(ns));
        Field A = grid_->make_field(ns, 0.0);
        out.assign(v.size(), 0.0);
        // Species-RESOLVED, indexed [m*ns + g][k].  `dLg` is d lambda_m /
        // d rhobar_g.  `D2v` is the second derivative ALREADY CONTRACTED with
        // the smoothed direction -- Sum_h d2lambda_m/drhobar_g drhobar_h *
        // vbar_h -- so nothing of rank ns^2 is stored per cell.
        // All three are written in full by the weight loop below before any read.
        const std::size_t ncz = static_cast<std::size_t>(nc);
        hs_L_.resize(static_cast<std::size_t>(M) * ncz);
        hs_dLg_.resize(static_cast<std::size_t>(M) * ns * ncz);
        hs_D2v_.resize(static_cast<std::size_t>(M) * ns * ncz);
        const RowView L{hs_L_.data(), ncz}, dLg{hs_dLg_.data(), ncz}, D2v{hs_D2v_.data(), ncz};

        // d and its zero-exterior boundary, exactly as wda_kernel_terms uses:
        // the kernels act on the DEVIATION, whose exterior is zero even when
        // the density's is not.
        Field d(rho->size(), 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                d[q] = (*rho)[q] - quad_base(i);
            }
        Boundary zero = boundary_;
        if (zero.kind == Boundary::Kind::kFixedExterior) {
            zero.lo.assign(static_cast<std::size_t>(ns), 0.0);
            zero.hi.assign(static_cast<std::size_t>(ns), 0.0);
        }

        // The smoothed direction.  It is what lambda actually sees, and it is
        // needed BEFORE the weight loop because D2v contracts against it.
        Field vbar = grid_->make_field(ns, 0.0);
        smooth_tangent(sst, v, vbar);

        for (int k = 0; k < nc; ++k) {
            for (int i = 0; i < ns; ++i)
                bk[static_cast<std::size_t>(i)] = bar[grid_->index(k, i)];
            wda_weights(bk.data(), lam.data(), dl.data(), d2l.data());
            for (int m = 0; m < M; ++m) {
                const std::size_t mm = static_cast<std::size_t>(m);
                L[mm][static_cast<std::size_t>(k)] = lam[mm];
                for (int g = 0; g < ns; ++g) {
                    const std::size_t mg = mm * static_cast<std::size_t>(ns)
                                         + static_cast<std::size_t>(g);
                    dLg[mg][static_cast<std::size_t>(k)] = dl[mm * ns + g];
                    double acc = 0.0;
                    for (int h = 0; h < ns; ++h)
                        acc += d2l[(mm * ns + g) * ns + h] * vbar[grid_->index(k, h)];
                    D2v[mg][static_cast<std::size_t>(k)] = acc;
                }
            }
        }
        // U_m = Sum_g (d lambda_m / d rhobar_g) vbar_g -- the ray's lambda'_m u
        hs_U_.assign(static_cast<std::size_t>(M) * ncz, 0.0);
        const RowView U{hs_U_.data(), ncz};
        for (int m = 0; m < M; ++m)
            for (int g = 0; g < ns; ++g) {
                const std::size_t mg = static_cast<std::size_t>(m) * ns
                                     + static_cast<std::size_t>(g);
                for (int k = 0; k < nc; ++k)
                    U[static_cast<std::size_t>(m)][static_cast<std::size_t>(k)] +=
                        dLg[mg][static_cast<std::size_t>(k)] * vbar[grid_->index(k, g)];
            }

        Field Ad = grid_->make_field(ns, 0.0), Y = grid_->make_field(ns, 0.0),
              KY = grid_->make_field(ns, 0.0);
        // N3 and N4 are now SPECIES-RESOLVED: on a ray every species shared the
        // same value, and a tensor table does not.  Indexed [k*ns + g].
        std::vector<double> T(static_cast<std::size_t>(nc) * ns, 0.0);
        std::vector<double> T4(static_cast<std::size_t>(nc) * ns, 0.0);

        // The frozen-lambda half 1/2 K^m (lambda_m v) and N2's 1/2 K^m (lambda'_m u d) act on the
        // same table with the same (zero-exterior) boundary -- `b` here IS boundary_ with its
        // exterior zeroed, like `zero` -- so they are ONE convolution of Y = lambda_m v + lambda'_m u d.
        // With a TableBatch, v and d are transformed once for all tables and the Y sum is
        // inverted once.
        const bool batched = wda_batch_ && !kernel_local_ && b.kind == Boundary::Kind::kPeriodic
                          && zero.kind == Boundary::Kind::kPeriodic;
        if (batched) {
            wda_batch_->load(0, v);
            wda_batch_->load(1, d);
            wda_batch_->sum_begin();
        }

        for (int m = 0; m < M; ++m) {
            const auto mm = static_cast<std::size_t>(m);
            // frozen-lambda: 1/2 (D C + C D) v, and A^m = K^m * d at the current rho
            if (batched) {
                wda_batch_->apply(0, mm, A);
                wda_batch_->apply(1, mm, Ad);
            } else {
                apply_table(mm, v, b, A);
                apply_table(mm, d, zero, Ad);
            }

            // N1, the Y source, and the accumulation for N3.
            for (int k = 0; k < nc; ++k) {
                const double lk = L[mm][static_cast<std::size_t>(k)];
                const double c = 0.5 * U[mm][static_cast<std::size_t>(k)];
                double va = 0.0, dav = 0.0;
                for (int i = 0; i < ns; ++i) {
                    const std::size_t q = grid_->index(k, i);
                    out[q] += 0.5 * lk * A[q] + c * Ad[q];
                    va  += v[q] * Ad[q];        // v . (K^m * d)
                    dav += d[q] * A[q];         // d . (K^m * v)
                    Y[q] = lk * v[q] + 2.0 * c * d[q];   // lambda_m v + lambda'_m u d
                }
                // Q_m(r) = Sum_i d_i(r) A^m_i(r) is POINTWISE, so its variation
                // has two distinct pieces:
                //
                //   delta Q_m = v.(K^m * d)  +  d.(K^m * v)
                //
                // and they are equal only under an integral, not at a point --
                // here Q is weighted by w before integrating, so the swap is
                // not available.  This used to read 2 * va, which double-counts
                // the first and drops the second.
                //
                // The pairing is what makes H symmetric: N1's transpose is the
                // va half and N2's transpose is the dav half.  With 2*va, N1
                // paired with half of N3 and N2 had no partner at all.
                for (int g = 0; g < ns; ++g)
                    T[static_cast<std::size_t>(k) * ns + static_cast<std::size_t>(g)] +=
                        0.5 * dLg[mm * static_cast<std::size_t>(ns)
                                  + static_cast<std::size_t>(g)]
                                 [static_cast<std::size_t>(k)] * (va + dav);
                // N4: the term the piecewise-linear blend never had.
                //
                //   delta(F)/delta(rho_g) contains  [w * S]_g,  S = 1/2 Sum_m
                //   lambda'_m Q_m  with  Q_m = Sum_i d_i A^m_i.  Differentiating
                //   again, S contributes TWO pieces: lambda' delta(Q_m) -- that
                //   is N3 -- and delta(lambda'_m) Q_m = lambda''_m u_v Q_m,
                //   which is this one.  It vanishes identically when lambda is
                //   piecewise linear, which is why three terms were enough.
                double q = 0.0;
                for (int i = 0; i < ns; ++i) {
                    const std::size_t qq = grid_->index(k, i);
                    q += d[qq] * Ad[qq];
                }
                for (int g = 0; g < ns; ++g)
                    Scur[grid_->index(k, g)] +=
                        0.5 * dLg[mm * static_cast<std::size_t>(ns) + static_cast<std::size_t>(g)]
                                 [static_cast<std::size_t>(k)] * q;
                for (int g = 0; g < ns; ++g)
                    T4[static_cast<std::size_t>(k) * ns + static_cast<std::size_t>(g)] +=
                        0.5 * D2v[mm * static_cast<std::size_t>(ns)
                                  + static_cast<std::size_t>(g)]
                                 [static_cast<std::size_t>(k)] * q;
            }
            // frozen-lambda's second half and N2, as one convolution
            if (batched) {
                wda_batch_->sum_add(mm, Y);
            } else {
                apply_table(mm, Y, zero, KY);
                for (std::size_t q = 0; q < out.size(); ++q) out[q] += 0.5 * KY[q];
            }
        }
        if (batched) {
            wda_batch_->sum_end(KY);
            for (std::size_t q = 0; q < out.size(); ++q) out[q] += 0.5 * KY[q];
        }

        // N3: the adjoint of the smoothing, same boundary as every other
        // gradient that passes through rhobar.
        Field Tf = grid_->make_field(ns, 0.0), Tsm = grid_->make_field(ns, 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k)
                Tf[grid_->index(k, i)] =
                    T[static_cast<std::size_t>(k) * ns + static_cast<std::size_t>(i)]
                  + T4[static_cast<std::size_t>(k) * ns + static_cast<std::size_t>(i)];
        smooth_adjoint(sst, Tf, Tsm);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                out[q] += Tsm[q];
            }
        smooth_curvature(sst, Scur, v, out);
        return;
    }
    // A second derivative sees only the quadratic part, so the reference mu and
    // the Delta rho shift both drop out and every rung reduces to its kernel.
    tail_kernel_apply(v, b, out);
}

/// kMfBulk_ModelWtd_dBulk's tail term: the gradient contribution, and the quadratic energy
/// density that goes with it.
///
///   F_quad = 1/2 Sum_m Int lambda_m(rhobar_tot(r)) drho(r).(K^m * drho)(r) dr
///
/// The blend is SYMMETRISED as 1/2 (D C + C D), not sqrt(D) C sqrt(D).  Both
/// are symmetric, but only the first reduces correctly: with a rho-independent
/// kernel every K^m is the same K and, because the weights sum to one,
/// 1/2 (D C + C D) -> C exactly, i.e. kMfBulk_ModelBulk_dBulk.  The sqrt form does not, because
/// lambda varies in space.  That is the null test, so the choice is not
/// cosmetic.
///
/// The gradient carries a third term the value does not: lambda depends on rho
/// through rhobar, so differentiating it gives w * S.  Without it the gradient
/// stops being the derivative of the value -- and the value CANNOT be recovered
/// as 1/2 drho.psi the way kMfBulk_ModelBulk_dBulk's can, precisely because of that term.
void Functional::wda_fluct_hessian(const Field& rho, const Field& v, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    const int M = static_cast<int>(wda_tables_.size());
    out.assign(v.size(), 0.0);
    if (ns != 1) return;   // refused at construction; belt and braces

    Boundary zero = boundary_;
    if (zero.kind == Boundary::Kind::kFixedExterior) {
        zero.lo.assign(static_cast<std::size_t>(ns), 0.0);
        zero.hi.assign(static_cast<std::size_t>(ns), 0.0);
    }

    SmoothState sst;
    smooth_state(rho, boundary_, sst);
    const Field& bar = sst.bar;

    // The fluctuation and its variation.  This is the whole difference from
    // kMfBulk_ModelWtd_dBulk's Hessian: there d = rho - rho_b varies by v, here d = rho - W rho
    // varies by u = v - Wv, and the gradient's outer (I - W^T) comes back as one here.
    Field d = grid_->make_field(ns, 0.0), sig;
    for (int k = 0; k < nc; ++k) {
        const std::size_t q = grid_->index(k, 0);
        d[q] = rho[q] - bar[q];
    }
    smooth_tangent(sst, v, sig);
    Field u = v;
    for (std::size_t q = 0; q < u.size(); ++q) u[q] -= sig[q];

    // lambda, lambda' and lambda'' along the ray, one cell at a time.
    std::vector<double> lam(static_cast<std::size_t>(M)), dl(static_cast<std::size_t>(M)),
                        d2l(static_cast<std::size_t>(M));
    std::vector<double> L(static_cast<std::size_t>(M) * nc), dL(static_cast<std::size_t>(M) * nc),
                        d2L(static_cast<std::size_t>(M) * nc);
    for (int k = 0; k < nc; ++k) {
        const double b0 = bar[grid_->index(k, 0)];
        wda_weights(&b0, lam.data(), dl.data(), d2l.data());
        for (int m = 0; m < M; ++m) {
            L[static_cast<std::size_t>(m) * nc + k] = lam[static_cast<std::size_t>(m)];
            dL[static_cast<std::size_t>(m) * nc + k] = dl[static_cast<std::size_t>(m)];
            d2L[static_cast<std::size_t>(m) * nc + k] = d2l[static_cast<std::size_t>(m)];
        }
    }

    // A density-dependent weight moves J itself: the gradient is C - J^T C + J^T D (C = dF/dd,
    // D = dF/ds at fixed d), so H v also carries (d/drho [J^T (D - C)])[v] at fixed D - C -- the
    // smoothing's curvature, zero for the linear weights.  G = D - C at this state.
    const bool nonlin = weight_is_density_dependent();
    Field A = grid_->make_field(ns, 0.0), Mu = grid_->make_field(ns, 0.0),
          tmp = grid_->make_field(ns, 0.0), Mtmp = grid_->make_field(ns, 0.0),
          Cp = grid_->make_field(ns, 0.0), Dp = grid_->make_field(ns, 0.0),
          G = grid_->make_field(ns, 0.0), Ld = grid_->make_field(ns, 0.0), MLd = grid_->make_field(ns, 0.0);
    for (int m = 0; m < M; ++m) {
        const std::size_t m0 = static_cast<std::size_t>(m) * nc;
        apply_table(static_cast<std::size_t>(m), d, zero, A);     // A_m = M_m d
        apply_table(static_cast<std::size_t>(m), u, zero, Mu);    // M_m u
        if (nonlin) {
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, 0);
                Ld[q] = L[m0 + k] * d[q];
            }
            apply_table(static_cast<std::size_t>(m), Ld, zero, MLd);   // M_m (lambda_m d)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, 0);
                G[q] += 0.5 * (dL[m0 + k] * d[q] * A[q] - L[m0 + k] * A[q] - MLd[q]);
            }
        }
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, 0);
            tmp[q] = dL[m0 + k] * sig[q] * d[q] + L[m0 + k] * u[q];
        }
        apply_table(static_cast<std::size_t>(m), tmp, zero, Mtmp);
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, 0);
            // C' = d(dF/dd)/dt.  The three pieces must stay together: C's own
            // N1/N2 pairing is what makes <a,Hv> = <Ha,v> hold (kMfBulk_ModelWtd_dBulk's
            // comment records the same for its Hessian), and LR-8 measures it.
            Cp[q] += 0.5 * (dL[m0 + k] * sig[q] * A[q] + L[m0 + k] * Mu[q] + Mtmp[q]);
            // D' = d(dF/ds|_lambda)/dt, with lambda'' -- which is real here: the
            // Hermite and spline ladders are not piecewise linear.
            Dp[q] += 0.5 * (d2L[m0 + k] * sig[q] * d[q] * A[q]
                          + dL[m0 + k] * u[q] * A[q]
                          + dL[m0 + k] * d[q] * Mu[q]);
        }
    }

    Field WD = grid_->make_field(ns, 0.0), WC = grid_->make_field(ns, 0.0);
    smooth_adjoint(sst, Dp, WD);
    smooth_adjoint(sst, Cp, WC);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] = WD[q] + Cp[q] - WC[q];
    if (nonlin) smooth_curvature(sst, G, v, out);
}

void Functional::wda_kernel_terms(const Field& rho, const Boundary& b,
                                  Field& psi, double* f_quad) const {
    const int nc = grid_->n(), ns = n_species();
    const int M = static_cast<int>(wda_tables_.size());

    Boundary zero = b;
    if (zero.kind == Boundary::Kind::kFixedExterior) {
        zero.lo.assign(static_cast<std::size_t>(ns), 0.0);
        zero.hi.assign(static_cast<std::size_t>(ns), 0.0);
    }

    SmoothState sst;
    smooth_state(rho, b, sst);
    const Field& bar = sst.bar;
    // ── the fluctuation's baseline: the ONE thing WdaFluct changes ─────────
    //
    // kMfBulk_ModelWtd_dBulk measures the fluctuation against the RESERVOIR and localises
    // only the kernel; WdaFluct localises the expansion point as well, so its
    // fluctuation is rho - w*rho.  One line, and it is the whole difference
    // between the two rungs -- which is what makes them each other's control.
    //
    // It costs one extra gradient term: d now depends on rho through bar, so
    // dd/drho = I - W and the chain rule brings -W^T (dF/dd).  Applied at the
    // end of this function, where dF/dd is finished.
    Field d(rho.size(), 0.0);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            d[q] = quad_on_smoothed_fluctuation() ? rho[q] - bar[q] : rho[q] - quad_base(i);
        }
    // ⚠ The kernel rungs use the LADDER too, and this recording used to happen
    // only on the residual path -- so a kMfBulk_ModelWtd_dBulk run reported a peak of zero
    // and its ladder was never retuned against anything.
    record_rhobar_peaks(bar);
    std::vector<double> lam(static_cast<std::size_t>(M)),
                        dlam(static_cast<std::size_t>(M) * ns), bk(static_cast<std::size_t>(ns));
    // dL is now per SPECIES: [m][k*ns + g] = d lambda_m / d rhobar_g at cell k.  Both written in
    // full by the loop below before any read; the storage is kept between calls.
    wk_L_.resize(static_cast<std::size_t>(M) * nc);
    wk_dL_.resize(static_cast<std::size_t>(M) * nc * ns);
    const RowView L{wk_L_.data(), static_cast<std::size_t>(nc)},
                  dL{wk_dL_.data(), static_cast<std::size_t>(nc) * ns};
    for (int k = 0; k < nc; ++k) {
        for (int i = 0; i < ns; ++i) bk[static_cast<std::size_t>(i)] = bar[grid_->index(k, i)];
        wda_weights(bk.data(), lam.data(), dlam.data());
        for (int m = 0; m < M; ++m) {
            L[static_cast<std::size_t>(m)][static_cast<std::size_t>(k)] = lam[static_cast<std::size_t>(m)];
            for (int g = 0; g < ns; ++g)
                dL[static_cast<std::size_t>(m)][static_cast<std::size_t>(k) * ns + g] =
                    dlam[static_cast<std::size_t>(m) * ns + g];
        }
    }

    psi.assign(rho.size(), 0.0);
    // Sv is per species too: lambda's dependence on rhobar_g feeds back into
    // psi_g, and on a ray every g gets the same number -- which is exactly why
    // this was one value per cell before.
    std::vector<double> Sv(static_cast<std::size_t>(nc) * ns, 0.0);
    if (f_quad) *f_quad = 0.0;

    // Pre-sized: convolve() writes into an existing field, it does not resize.
    Field A = grid_->make_field(ns, 0.0);
    Field Ld = grid_->make_field(ns, 0.0);
    Field KLd = grid_->make_field(ns, 0.0);
    // One transform of d for every table and one inverse transform for the whole lambda-weighted
    // sum, when the tables are a TableBatch (see backend.hpp).
    const bool batched = wda_batch_ && !kernel_local_ && zero.kind == Boundary::Kind::kPeriodic;
    bool loaded = false;
    for (int m = 0; m < M; ++m) {
        // ── skip a table no cell is asking for ────────────────────────────
        //
        // The blend is a partition of unity over the ladder and it is LOCAL: on
        // the ray ladder only the two nodes bracketing a cell's rhobar are
        // non-zero, on the tensor ladder 2^ns corners.  A profile that visits
        // part of the ladder therefore leaves whole tables at lambda = 0
        // everywhere, and each of those was still costing two convolutions --
        // 4*ns transforms -- to add nothing.
        //
        // Both lambda AND its derivative are checked, not just lambda.  The
        // derivative is what feeds Sv, and skipping on lambda alone would be
        // correct only because the interpolation's support and its derivative's
        // support happen to coincide; testing what is actually used removes the
        // dependence on that.
        bool dead = true;
        for (int k = 0; k < nc && dead; ++k) {
            if (L[static_cast<std::size_t>(m)][static_cast<std::size_t>(k)] != 0.0) dead = false;
            for (int g = 0; g < ns && dead; ++g)
                if (dL[static_cast<std::size_t>(m)][static_cast<std::size_t>(k) * ns + g] != 0.0)
                    dead = false;
        }
        if (dead) continue;
        std::fill(Ld.begin(), Ld.end(), 0.0);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k)
                Ld[grid_->index(k, i)] =
                    L[static_cast<std::size_t>(m)][static_cast<std::size_t>(k)] * d[grid_->index(k, i)];
        if (batched) {
            if (!loaded) { wda_batch_->load(0, d); wda_batch_->sum_begin(); loaded = true; }
            wda_batch_->apply(0, static_cast<std::size_t>(m), A);
            wda_batch_->sum_add(static_cast<std::size_t>(m), Ld);   // K^m (lambda_m d), added in k space
        } else {
            apply_table(static_cast<std::size_t>(m), d, zero, A);
            apply_table(static_cast<std::size_t>(m), Ld, zero, KLd);
        }

        for (int k = 0; k < nc; ++k) {
            const double lm = L[static_cast<std::size_t>(m)][static_cast<std::size_t>(k)];
            double dot = 0.0;
            for (int i = 0; i < ns; ++i) {
                const std::size_t q = grid_->index(k, i);
                psi[q] += 0.5 * (batched ? lm * A[q] : lm * A[q] + KLd[q]);
                dot += d[q] * A[q];
            }
            if (f_quad) *f_quad += 0.5 * lm * dot;
            for (int g = 0; g < ns; ++g)
                Sv[static_cast<std::size_t>(k) * ns + g] +=
                    0.5 * dL[static_cast<std::size_t>(m)][static_cast<std::size_t>(k) * ns + g]
                        * dot;
        }
    }

    if (batched && loaded) {
        wda_batch_->sum_end(KLd);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += 0.5 * KLd[q];
    }

    // ── WdaFluct's chain-rule term: -W^T (dF/dd) ───────────────────────────
    //
    // Taken BEFORE the lambda term and mu_tail_ref_ are added, because `psi` is
    // exactly dF/dd at this point (C in WDA_FLUCT.md) and neither of those two
    // belongs to it.  theoretical_verification/sympy/wda_fluct_gradient.py checks that dropping
    // this term is VISIBLE to a finite-difference gate -- it is the half of the
    // derivation a transcription is most likely to lose.
    if (quad_on_smoothed_fluctuation()) {
        Field Csm = grid_->make_field(ns, 0.0);
        smooth_adjoint(sst, psi, Csm);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] -= Csm[q];
    }

    // The self-consistency term: lambda depends on rho through rhobar.
    Field Sf = grid_->make_field(ns, 0.0), Ssm = grid_->make_field(ns, 0.0);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            Sf[grid_->index(k, i)] = Sv[static_cast<std::size_t>(k) * ns + i];
    smooth_adjoint(sst, Sf, Ssm);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            // mu_tail_ref_ is the reservoir expansion's linear term.  WdaFluct has no
            // such expansion -- rho_b does not enter it at all -- so it is absent.
            psi[q] += Ssm[q] + (quad_on_smoothed_fluctuation() ? 0.0 : quad_mu_ref(i));
        }
}

// ══════════════════════════════════════════════════════════════════════════
//  the cRDA -- one reference density for the whole periodic cell
//
//  Everything below follows theoretical_verification/sympy/cell_rda_self_consistent.py
//  (one component) and theoretical_verification/sympy/cell_rda_mixture_gradient_hessian.py (any
//  number of species) line for line -- `jet_route` there is `cell_rda_evaluate`
//  here -- and those scripts check the formulas against finite differences of
//  the DEFINITION at 40 digits.  So a disagreement between this and the engine
//  gates is a transcription error here, not an open question about the
//  derivation.
// ══════════════════════════════════════════════════════════════════════════

namespace {

/// A second-order jet over P variables: value, gradient, Hessian (row-major).
///
/// The SC cell RDA's scalar derivatives are compositions several levels deep -- sigma of
/// (rhohat, N), f and lambda of sigma, psi_1 of f's gradient, q of psi_1 and
/// lambda -- and writing each chain rule out by hand for a mixture is where a
/// cross term goes missing.  Carrying (value, gradient, Hessian) through every
/// operation makes the chain rule the ARITHMETIC, written once, below.  P is
/// 1 + n_species, so the cost is nothing.
struct Jet2 {
    int P = 0;
    double v = 0.0;
    std::vector<double> g, H;
    explicit Jet2(int p = 0, double val = 0.0)
        : P(p), v(val), g(static_cast<std::size_t>(p), 0.0),
          H(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0) {}
    static Jet2 var(int p, int k, double val) {
        Jet2 j(p, val);
        j.g[static_cast<std::size_t>(k)] = 1.0;
        return j;
    }
};

Jet2 operator+(const Jet2& a, const Jet2& b) {
    Jet2 r(a.P, a.v + b.v);
    for (std::size_t i = 0; i < r.g.size(); ++i) r.g[i] = a.g[i] + b.g[i];
    for (std::size_t i = 0; i < r.H.size(); ++i) r.H[i] = a.H[i] + b.H[i];
    return r;
}
Jet2 operator*(const Jet2& a, double c) {
    Jet2 r(a.P, a.v * c);
    for (std::size_t i = 0; i < r.g.size(); ++i) r.g[i] = a.g[i] * c;
    for (std::size_t i = 0; i < r.H.size(); ++i) r.H[i] = a.H[i] * c;
    return r;
}
Jet2 operator-(const Jet2& a, const Jet2& b) { return a + b * -1.0; }
Jet2 operator*(const Jet2& a, const Jet2& b) {
    const int P = a.P;
    Jet2 r(P, a.v * b.v);
    for (int i = 0; i < P; ++i)
        r.g[static_cast<std::size_t>(i)] = a.v * b.g[static_cast<std::size_t>(i)]
                                         + b.v * a.g[static_cast<std::size_t>(i)];
    for (int i = 0; i < P; ++i)
        for (int k = 0; k < P; ++k) {
            const std::size_t ik = static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k);
            r.H[ik] = a.v * b.H[ik] + b.v * a.H[ik]
                    + a.g[static_cast<std::size_t>(i)] * b.g[static_cast<std::size_t>(k)]
                    + b.g[static_cast<std::size_t>(i)] * a.g[static_cast<std::size_t>(k)];
        }
    return r;
}
Jet2 inverse(const Jet2& a) {
    const int P = a.P;
    const double v = a.v;
    Jet2 r(P, 1.0 / v);
    for (int i = 0; i < P; ++i) r.g[static_cast<std::size_t>(i)] = -a.g[static_cast<std::size_t>(i)] / (v * v);
    for (int i = 0; i < P; ++i)
        for (int k = 0; k < P; ++k) {
            const std::size_t ik = static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k);
            r.H[ik] = -a.H[ik] / (v * v)
                    + 2.0 * a.g[static_cast<std::size_t>(i)] * a.g[static_cast<std::size_t>(k)] / (v * v * v);
        }
    return r;
}
/// phi(inner_0 .. inner_{k-1}) from phi's value, gradient (k) and Hessian (k^2,
/// may be null = zero) at the inner values.
Jet2 compose(double val, const double* grad, const double* hess, const std::vector<Jet2>& inner) {
    const int P = inner[0].P, k = static_cast<int>(inner.size());
    Jet2 r(P, val);
    for (int a = 0; a < k; ++a) {
        const double ga = grad[a];
        if (ga == 0.0) continue;
        for (std::size_t i = 0; i < r.g.size(); ++i) r.g[i] += ga * inner[static_cast<std::size_t>(a)].g[i];
        for (std::size_t i = 0; i < r.H.size(); ++i) r.H[i] += ga * inner[static_cast<std::size_t>(a)].H[i];
    }
    if (hess)
        for (int a = 0; a < k; ++a)
            for (int b = 0; b < k; ++b) {
                const double hab = hess[a * k + b];
                if (hab == 0.0) continue;
                const Jet2& A = inner[static_cast<std::size_t>(a)];
                const Jet2& B = inner[static_cast<std::size_t>(b)];
                for (int i = 0; i < P; ++i)
                    for (int j = 0; j < P; ++j)
                        r.H[static_cast<std::size_t>(i) * P + static_cast<std::size_t>(j)] +=
                            hab * A.g[static_cast<std::size_t>(i)] * B.g[static_cast<std::size_t>(j)];
            }
    return r;
}

}  // namespace

void Functional::cell_rda_f(const double* sigma, int order, double* f, double* g,
                        double* H, double* T) const {
    const int ns = n_species();
    const std::size_t n1 = static_cast<std::size_t>(ns);
    if (!cell_f_from_model()) {
        // The functional's own mean-field bulk, in closed form -- so the null
        // test against kMfPotW_NoKernel_NoQuad is not diluted by a finite difference.
        double acc = 0.0;
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) acc += 0.5 * sigma[i] * sigma[j] * tail_->moment(i, j);
        *f = acc;
        if (order >= 1)
            for (int i = 0; i < ns; ++i) {
                double gi = 0.0;
                for (int j = 0; j < ns; ++j) gi += tail_->moment(i, j) * sigma[j];
                g[i] = gi;
            }
        if (order >= 2)
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < ns; ++j) H[static_cast<std::size_t>(i) * n1 + static_cast<std::size_t>(j)] = tail_->moment(i, j);
        if (order >= 3) std::fill(T, T + n1 * n1 * n1, 0.0);
        return;
    }
    // kModelScCell_ModelScCell_dCell.  A missing free energy is NOT substituted here, unlike
    // residual_delta's 0.0: that fallback is local to one cell, while rhohat is
    // the whole box's, so a substitute would silently swap the entire tail.
    std::vector<double> s(sigma, sigma + ns);
    auto value = [&](const std::vector<double>& at) {
        const auto v = model_->beta_f_tail(at.data());
        if (!v) {
            std::string where;
            for (double x : at) where += " " + std::to_string(x);
            throw std::domain_error(
                std::string("cdft::Functional: ") + name(tail_kind_)
                + " needs the model's beta_f_tail at the global state sigma =" + where
                + ", and the model has none there (a two-phase gap, or outside its "
                  "table). The rung has one reference state for the whole box, so there "
                  "is no local fallback to take.");
        }
        return *v;
    };
    *f = value(s);
    if (order < 1) return;
    if (!model_->beta_f_tail_grad(s.data(), g)) {
        // f' by FOURTH-order differences of values, step 1e-3 of max(|sigma_i|, Sum rho_b).  It was a
        // second-order central difference at 1e-5 sigma_i, and for this rung f' is not a Newton-direction
        // nicety: rhohat's implicit derivative carries it into the GRADIENT.  With two species and a model
        // that has no f_tail derivatives at all, that left the sqrt(rho) objective's slope off by up to
        // 8.3x the gate's tolerance on 5 of 60 random directions (K3b, 2026-10-26); fourth order at 1e-3:
        // 0 of 60, worst 0.14x.  The floor at the density scale is K2's lesson (a step that shrinks with
        // sigma meets the rounding floor), and where the step would reach sigma < 0 the stencil is the
        // forward one, also fourth order, so no evaluation leaves the physical domain.
        for (int i = 0; i < ns; ++i) {
            const std::size_t ii = static_cast<std::size_t>(i);
            const double h = 1e-3 * std::max(std::fabs(s[ii]), fd_rho_scale_);
            auto at = [&](double d) {
                std::vector<double> q = s;
                q[ii] += d;
                return value(q);
            };
            g[i] = (s[ii] - 2.0 * h >= 0.0)
                ? (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h)
                : (-25.0 * (*f) + 48.0 * at(h) - 36.0 * at(2.0 * h) + 16.0 * at(3.0 * h) - 3.0 * at(4.0 * h))
                      / (12.0 * h);
        }
    }
    if (order < 2) return;
    // The Hessian at an arbitrary point.  Preference order, by accuracy:
    //   1. the model's analytic Hessian;
    //   2. a central difference of the model's ANALYTIC gradient (floor macheps/h, not
    //      macheps/h^2), 4th order in h;
    //   3. a difference of values, 4th order on the diagonal and Richardson-corrected
    //      (h, 2h) off it, at a step 10x above the old 1e-4 so the macheps/h^2 floor drops.
    // This is not a Newton-direction nicety: for the self-consistent member the implicit
    // derivative of the root rhohat divides by psi_1', so f'' enters the GRADIENT.
    auto hess_at = [&](const std::vector<double>& at, double* out) {
        if (model_->beta_f_tail_hess(at.data(), out)) return;
        const std::size_t N = n1;
        auto step = [&](int a) { return 1e-3 * std::max(at[static_cast<std::size_t>(a)], 1e-8); };
        std::vector<double> gtmp(N);
        const bool grad_ok = model_->beta_f_tail_grad(at.data(), gtmp.data());
        if (grad_ok) {
            auto gat = [&](int a, double d, std::vector<double>& gout) {
                std::vector<double> q = at;
                q[static_cast<std::size_t>(a)] += d;
                if (!model_->beta_f_tail_grad(q.data(), gout.data()))
                    throw std::domain_error("cdft::Functional: beta_f_tail_grad refused inside its own stencil");
            };
            std::vector<double> g1(N), g2(N), g3(N), g4(N);
            for (int a = 0; a < ns; ++a) {
                const double h = step(a);
                gat(a, h, g1); gat(a, -h, g2); gat(a, 2.0 * h, g3); gat(a, -2.0 * h, g4);
                for (int b = 0; b < ns; ++b) {
                    const std::size_t bb = static_cast<std::size_t>(b);
                    out[static_cast<std::size_t>(a) * N + bb] =
                        (8.0 * (g1[bb] - g2[bb]) - (g3[bb] - g4[bb])) / (12.0 * h);
                }
            }
            for (std::size_t a = 0; a < N; ++a)
                for (std::size_t b = a + 1; b < N; ++b) {
                    const double m = 0.5 * (out[a * N + b] + out[b * N + a]);
                    out[a * N + b] = out[b * N + a] = m;
                }
            return;
        }
        const double f0 = value(at);
        auto shifted = [&](int a, double da, int b, double db) {
            std::vector<double> q = at;
            q[static_cast<std::size_t>(a)] += da;
            q[static_cast<std::size_t>(b)] += db;
            return value(q);
        };
        for (int a = 0; a < ns; ++a)
            for (int b = a; b < ns; ++b) {
                const double ha = step(a), hb = step(b);
                double hab;
                if (a == b) {
                    hab = (-shifted(a, 2 * ha, a, 0.0) + 16.0 * shifted(a, ha, a, 0.0) - 30.0 * f0
                           + 16.0 * shifted(a, -ha, a, 0.0) - shifted(a, -2 * ha, a, 0.0))
                        / (12.0 * ha * ha);
                } else {
                    auto cross = [&](double k) {
                        return (shifted(a, k * ha, b, k * hb) - shifted(a, k * ha, b, -k * hb)
                                - shifted(a, -k * ha, b, k * hb) + shifted(a, -k * ha, b, -k * hb))
                            / (4.0 * k * k * ha * hb);
                    };
                    hab = (4.0 * cross(1.0) - cross(2.0)) / 3.0;
                }
                out[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(b)] = hab;
                out[static_cast<std::size_t>(b) * N + static_cast<std::size_t>(a)] = hab;
            }
    };
    hess_at(s, H);
    if (order < 3) return;
    if (model_->beta_f_tail_third_piece(sigma, T)) return;
    // Only the Hessian of the rung reads f''' (through psi_1's Hessian), so its
    // finite-difference floor limits the Newton direction and never the gradient.
    // (f'' above is different: the self-consistent member's gradient reads it.)
    std::vector<double> Hp(n1 * n1), Hm(n1 * n1);
    for (int c = 0; c < ns; ++c) {
        const double h3 = 1e-3 * std::max(s[static_cast<std::size_t>(c)], 1e-8);
        std::vector<double> p = s, m = s;
        p[static_cast<std::size_t>(c)] += h3;
        m[static_cast<std::size_t>(c)] -= h3;
        hess_at(p, Hp.data());
        hess_at(m, Hm.data());
        for (std::size_t ab = 0; ab < n1 * n1; ++ab)
            T[ab * n1 + static_cast<std::size_t>(c)] = (Hp[ab] - Hm[ab]) / (2.0 * h3);
    }
}

void Functional::cell_rda_evaluate(const Field& rho, CellRdaEval& e, bool second, bool state_only) const {
    if (kernel_local_)
        throw std::logic_error(
            "cdft::Functional: set_kernel_local has no meaning for the cell-RDA rungs -- "
            "their kernel enters through Int drho (K * drho), whose k != 0 part is "
            "the whole of what they add, and a local kernel removes exactly that");
    const int ns = n_species(), nc = grid_->n();
    const int M = wda_table_count();
    const std::size_t n1 = static_cast<std::size_t>(ns);
    const double h = grid_->cell_measure();

    const bool masked = !cell_mask_.empty();
    if (masked) {
        Accum a;
        for (int k = 0; k < nc; ++k) a += cell_mask_[static_cast<std::size_t>(k)];
        e.volume = a.total() * h;
    } else {
        e.volume = h * nc;
    }
    e.Ns.assign(n1, 0.0);
    for (int s = 0; s < ns; ++s) {
        Accum a;
        for (int k = 0; k < nc; ++k) a += rho[grid_->index(k, s)];
        e.Ns[static_cast<std::size_t>(s)] = a.total() * h;
    }
    e.n_total = 0.0;
    for (double v : e.Ns) e.n_total += v;
    if (!(e.n_total > 0.0))
        throw std::domain_error("cdft::Functional: the cell RDA at N = 0 -- an empty box has "
                                "no reference density");
    e.rho_avg = e.n_total / e.volume;
    const double N = e.n_total, V = e.volume;

    Field d = grid_->make_field(ns, 0.0);
    for (int s = 0; s < ns; ++s)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, s);
            d[q] = masked ? rho[q] - cell_mask_[static_cast<std::size_t>(k)] * (e.Ns[static_cast<std::size_t>(s)] / V)
                          : rho[q] - e.Ns[static_cast<std::size_t>(s)] / V;
        }

    // Phi_m for EVERY table: the root must see them all before it can know
    // which ones are live.  One scratch field, so memory does not grow with the
    // table count -- a 3D window has nodes^species tables -- and the live ones
    // are convolved again once the root has named them.
    e.Phi.assign(static_cast<std::size_t>(M), 0.0);
    {
        Field A = grid_->make_field(ns, 0.0);
        for (int m = 0; m < M; ++m) {
            wda_tables_[static_cast<std::size_t>(m)]->convolve(d, boundary_, A);
            Accum a;
            for (std::size_t q = 0; q < d.size(); ++q) a += d[q] * A[q];
            e.Phi[static_cast<std::size_t>(m)] = a.total() * h;
        }
    }

    std::vector<double> xs(n1);
    for (int s = 0; s < ns; ++s) xs[static_cast<std::size_t>(s)] = e.Ns[static_cast<std::size_t>(s)] / N;
    std::vector<double> lam(static_cast<std::size_t>(M)), dl(static_cast<std::size_t>(M) * n1),
                        d2l(static_cast<std::size_t>(M) * n1 * n1), sv(n1);

    // G(t) on values alone -- what the bracket and the bisection need.
    // psi_1 = Sum_s x_s f_s(sigma)/t - f(sigma)/t^2, sigma = t x.
    std::vector<double> fg(n1);
    auto scalar_G = [&](double t) {
        for (std::size_t s = 0; s < n1; ++s) sv[s] = t * xs[s];
        double f0 = 0.0;
        cell_rda_f(sv.data(), 1, &f0, fg.data(), nullptr, nullptr);
        double xg = 0.0;
        for (std::size_t s = 0; s < n1; ++s) xg += xs[s] * fg[s];
        const double p1 = xg / t - f0 / (t * t);
        if (!(std::fabs(p1) > 0.0))
            throw std::domain_error(
                "cdft::Functional: psi_1 = d psi/d rhohat = 0 at rhohat = " + std::to_string(t)
                + ". The SC cell RDA weight is -c/(2 psi_1) and diverges there; the rung has "
                  "no reference density at this state.");
        wda_weights(sv.data(), lam.data(), dl.data(), nullptr);
        double J = 0.0;
        for (int m = 0; m < M; ++m) J += lam[static_cast<std::size_t>(m)] * e.Phi[static_cast<std::size_t>(m)];
        return t - N / V - J / (2.0 * p1 * N);
    };

    // G, E and r_m = q_m/N as jets in (rhohat, N_0..N_{ns-1}) at t.
    //
    // s_m is E's coefficient of Phi_m.  The SC cell RDA's E = N f(sigma)/rhohat has none
    // (Phi reaches it only through the root), so s is all zero there; the cell
    // RDA has no root -- G = rhohat - N/V, r = 0 -- and carries its whole
    // Phi-dependence in E = V f(sigma) + Sum_m s_m Phi_m, s_m = lambda_m(sigma)/2.
    const int P = 1 + ns;
    const bool cell = uses_strict_cell_scalar();
    struct Jets { Jet2 G, E, psi1; std::vector<Jet2> r, s; };
    auto jets_cell = [&](double t) {
        const Jet2 RH = Jet2::var(P, 0, t);
        Jet2 NT(P, 0.0);
        std::vector<Jet2> NS;
        for (int s = 0; s < ns; ++s) {
            NS.push_back(Jet2::var(P, 1 + s, e.Ns[static_cast<std::size_t>(s)]));
            NT = NT + NS.back();
        }
        const Jet2 iNT = inverse(NT);
        std::vector<Jet2> SIG;
        for (int s = 0; s < ns; ++s) {
            SIG.push_back(RH * (NS[static_cast<std::size_t>(s)] * iNT));
            sv[static_cast<std::size_t>(s)] = SIG.back().v;
        }
        double f0 = 0.0;
        std::vector<double> gg(n1), HH(n1 * n1);
        cell_rda_f(sv.data(), 2, &f0, gg.data(), HH.data(), nullptr);
        wda_weights(sv.data(), lam.data(), dl.data(), d2l.data());
        Jets out;
        out.psi1 = Jet2(P, 0.0);
        out.r.assign(static_cast<std::size_t>(M), Jet2(P, 0.0));
        out.s.assign(static_cast<std::size_t>(M), Jet2(P, 0.0));
        for (int m = 0; m < M; ++m) {
            const std::size_t mm = static_cast<std::size_t>(m);
            out.s[mm] = compose(lam[mm], &dl[mm * n1], &d2l[mm * n1 * n1], SIG) * 0.5;
        }
        out.G = RH - NT * (1.0 / V);
        // E is calF at FIXED Phi, as a jet in (rhohat, N): its (rhohat, N)
        // derivatives must see lambda(sigma)'s, so the Phi sum goes in here too,
        // while s_m separately carries d calF/d Phi_m and its (rhohat, N) jet.
        out.E = compose(f0, gg.data(), HH.data(), SIG) * V;
        for (int m = 0; m < M; ++m)
            out.E = out.E + out.s[static_cast<std::size_t>(m)] * e.Phi[static_cast<std::size_t>(m)];
        return out;
    };
    auto jets_at = [&](double t, bool third) {
        if (cell) return jets_cell(t);
        const Jet2 RH = Jet2::var(P, 0, t);
        std::vector<Jet2> NS;
        Jet2 NT(P, 0.0);
        for (int s = 0; s < ns; ++s) {
            NS.push_back(Jet2::var(P, 1 + s, e.Ns[static_cast<std::size_t>(s)]));
            NT = NT + NS.back();
        }
        const Jet2 iNT = inverse(NT), iRH = inverse(RH);
        std::vector<Jet2> X, SIG;
        for (int s = 0; s < ns; ++s) {
            X.push_back(NS[static_cast<std::size_t>(s)] * iNT);
            SIG.push_back(RH * X.back());
            sv[static_cast<std::size_t>(s)] = SIG.back().v;
        }
        double f0 = 0.0;
        std::vector<double> gg(n1), HH(n1 * n1), TT(n1 * n1 * n1, 0.0);
        cell_rda_f(sv.data(), third ? 3 : 2, &f0, gg.data(), HH.data(), third ? TT.data() : nullptr);
        const Jet2 fJ = compose(f0, gg.data(), HH.data(), SIG);
        Jet2 xfs(P, 0.0);
        for (int s = 0; s < ns; ++s) {
            const Jet2 fs = compose(gg[static_cast<std::size_t>(s)],
                                    &HH[static_cast<std::size_t>(s) * n1],
                                    third ? &TT[static_cast<std::size_t>(s) * n1 * n1] : nullptr, SIG);
            xfs = xfs + X[static_cast<std::size_t>(s)] * fs;
        }
        Jets out;
        out.s.assign(static_cast<std::size_t>(M), Jet2(P, 0.0));
        out.psi1 = xfs * iRH - fJ * iRH * iRH;
        if (!(std::fabs(out.psi1.v) > 0.0))
            throw std::domain_error("cdft::Functional: psi_1 = 0 at the SC cell RDA root");
        const Jet2 ihalf = inverse(out.psi1) * 0.5;
        wda_weights(sv.data(), lam.data(), dl.data(), d2l.data());
        Jet2 J(P, 0.0);
        out.r.assign(static_cast<std::size_t>(M), Jet2(P, 0.0));
        for (int m = 0; m < M; ++m) {
            const std::size_t mm = static_cast<std::size_t>(m);
            bool any = lam[mm] != 0.0;
            for (std::size_t q = 0; q < n1 && !any; ++q) any = dl[mm * n1 + q] != 0.0;
            for (std::size_t q = 0; q < n1 * n1 && !any; ++q) any = d2l[mm * n1 * n1 + q] != 0.0;
            if (!any) continue;
            const Jet2 qm = compose(lam[mm], &dl[mm * n1], &d2l[mm * n1 * n1], SIG) * ihalf;
            J = J + qm * e.Phi[mm];
            out.r[mm] = qm * iNT;
        }
        out.G = RH - NT * (1.0 / V) - J * iNT;
        out.E = NT * fJ * iRH;
        return out;
    };

    // ── the root: bracket outward from rho_avg, bisect, polish ─────────────
    //
    // Outward from rho_avg because that is where the correction vanishes, so
    // the sign change found first is the root connected to the uniform limit --
    // the one a continuation in the profile follows.  Bisection, never a fixed-
    // point iteration: the one-dimensional prototype of exactly this map cycled.
    //
    // The ceiling is eta = 1 for the box composition's hard spheres, beyond
    // which no density means anything; a root not found below it is refused.
    double v3 = 0.0;
    for (int s = 0; s < ns; ++s) {
        const double dhs = model_->hs_diameter(s);
        v3 += xs[static_cast<std::size_t>(s)] * dhs * dhs * dhs;
    }
    const double x_cap = 6.0 / (kPi * v3);
    int it = 0;
    // The cell RDA's reference point is rho_avg by definition: G(rho_avg) = 0.
    const double g0 = cell ? 0.0 : scalar_G(e.rho_avg);
    double lo = e.rho_avg, hi = e.rho_avg, x = e.rho_avg;
    if (g0 != 0.0) {
        double step = std::max(std::fabs(g0), 1e-6 * e.rho_avg);
        if (g0 < 0.0) {
            double g = g0;
            while (g < 0.0) {
                lo = hi;
                hi = std::min(e.rho_avg + step, x_cap);
                g = scalar_G(hi);
                if (++it > 200 || (g < 0.0 && hi >= x_cap))
                    throw std::domain_error(
                        "cdft::Functional: no SC cell RDA reference density between rho_avg = "
                        + std::to_string(e.rho_avg) + " and eta = 1");
                step *= 2.0;
            }
        } else {
            double g = g0;
            while (g > 0.0) {
                hi = lo;
                lo = e.rho_avg - step;
                if (!(lo > 0.0)) lo = 0.5 * hi;
                g = scalar_G(lo);
                if (++it > 200 || (g > 0.0 && lo < 1e-12 * e.rho_avg))
                    throw std::domain_error(
                        "cdft::Functional: no SC cell RDA reference density between 0 and "
                        "rho_avg = " + std::to_string(e.rho_avg));
                step *= 2.0;
            }
        }
        for (int b = 0; b < 200 && hi - lo > 4.0 * std::numeric_limits<double>::epsilon() * hi;
             ++b, ++it) {
            const double mid = 0.5 * (lo + hi);
            if (scalar_G(mid) < 0.0) lo = mid; else hi = mid;
        }
        // Newton from the bracket's midpoint, kept inside it: bisection leaves
        // x resolved only to where the bracket stopped, and a quadratic step
        // makes rhohat a smooth function of rho to rounding -- which is what a
        // finite-difference gate of the gradient actually sees.
        //
        // The polish reads the JET's G, the same expression the derivatives below
        // are taken from, and is bounded by a small relative step rather than by
        // the bisection bracket: that bracket is 4 eps wide and was built on the
        // value-only G, whose rounding differs from the jet's, so bounding by it
        // could reject a correct step.  (Checked, not assumed, to matter: it does
        // NOT move MW-3 -- that gate's rise from 1.3e-9 to 4.8e-9 came from the
        // toy kernel turning quadratic, and is rounding in the value difference.)
        x = 0.5 * (lo + hi);
        for (int p = 0; p < 4; ++p, ++it) {
            const Jets jt = jets_at(x, false);
            const double gx = jt.G.g[0];
            if (!(gx > 0.0)) break;
            const double dx = jt.G.v / gx;
            if (!(std::fabs(dx) <= 1e-8 * x)) break;
            x -= dx;
            if (std::fabs(dx) <= 2.0 * std::numeric_limits<double>::epsilon() * x) break;
        }
    }
    bool uniform_input = !masked;
    for (int s = 0; s < ns && uniform_input; ++s)
        for (int k = 1; k < nc; ++k)
            if (rho[grid_->index(k, s)] != rho[grid_->index(0, s)]) {
                uniform_input = false;break;
            }
    if (second && !cell && cell_f_from_model() && !uniform_input) {
        for (int s = 0; s < ns; ++s) sv[static_cast<std::size_t>(s)] = x * xs[static_cast<std::size_t>(s)];
        if (model_->beta_f_tail_third_join(sv.data())) {
            wda_weights(sv.data(), lam.data(), dl.data(), d2l.data());
            Accum projected, magnitude;
            for (int m = 0; m < M; ++m) {
                const double term = lam[static_cast<std::size_t>(m)] * e.Phi[static_cast<std::size_t>(m)];
                projected += term;magnitude += std::fabs(term);
            }
            // A C2 EOS leaves value/gradient and first-order reference reports
            // well defined. Its third jump enters the implicit Hessian only
            // through Phi. Zero projected quadratics retain ordinary Hessians.
            if (std::fabs(projected.total()) > 2048.0 * std::numeric_limits<double>::epsilon() * magnitude.total())
                throw std::domain_error("cdft::Functional: SC cell RDA Hessian at a model-energy join; the projected second derivatives differ");
        }
    }
    // Compare the projected tensor map across clamps at the derivative order
    // actually requested, for both strict and implicit cell references.
    // At unmasked uniform fields Phi vanishes quadratically, so a clamp first
    // affects third order. Test that input before mean rounding.
    // Strict reports describe the smooth identity reference N/V, independently
    // of the scalar energy's interpolation derivatives. SC reports also expose
    // G's slope and retain the first-order reference admission checks.
    if (!wda_axes_.empty() && !(cell && state_only)) {
        const bool uniform = uniform_input;
        std::vector<double> clamped(n1, std::numeric_limits<double>::quiet_NaN());
        if (!uniform)
            for (int s = 0; s < ns; ++s) {
                const auto& axis = wda_axes_[static_cast<std::size_t>(s)];
                const double density = x * xs[static_cast<std::size_t>(s)];
                for (double endpoint : {axis.front(), axis.back()})
                    if (std::fabs(density - endpoint) <= 64.0 * std::numeric_limits<double>::epsilon()
                            * std::max(std::fabs(density), std::fabs(endpoint)))
                        clamped[static_cast<std::size_t>(s)] = endpoint;
            }
        const bool linear = wda_blend_ == WdaBlend::kLinear;
        std::vector<double> joined(n1, std::numeric_limits<double>::quiet_NaN());
        if (!uniform && linear)
            for (std::size_t i = 0; i < n1; ++i) {
                const double density = x * xs[i];
                const auto& axis = wda_axes_[i];
                for (std::size_t k = 1; k + 1 < axis.size(); ++k)
                    if (std::fabs(density - axis[k]) <= 64.0 * std::numeric_limits<double>::epsilon()
                            * std::max(std::fabs(density), std::fabs(axis[k]))) {
                        joined[i] = axis[k];
                        break;
                    }
            }
        // A Hessian reads two tensor axes. Contexts include both clamp endpoints
        // and Linear internal nodes: their intersection has an inward/right
        // quadrant that neither kind of join can check in isolation.
        auto context_node = [&](std::size_t i) {
            return std::isfinite(clamped[i]) ? clamped[i]
                 : std::isfinite(joined[i]) ? joined[i] : x * xs[i];
        };
        auto opposite_context = [&](std::size_t i) {
            const double node = context_node(i);
            const bool decrease = std::isfinite(clamped[i]) && node == wda_axes_[i].back();
            return std::nextafter(node, decrease
                ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
        };
        constexpr double clamp_roundoff = 2048.0 * std::numeric_limits<double>::epsilon();
        for (int s = 0; s < ns; ++s) {
            const auto ss = static_cast<std::size_t>(s);
            const double endpoint = clamped[ss];
            if (!std::isfinite(endpoint)) continue;
            std::vector<int> contexts{-1};
            if (second)
                for (int i = 0; i < ns; ++i)
                    if (i != s && (std::isfinite(clamped[static_cast<std::size_t>(i)])
                            || std::isfinite(joined[static_cast<std::size_t>(i)]))) contexts.push_back(i);
            for (int inward_axis : contexts) {
                double first[2] = {0.0, 0.0}, first_magnitude = 0.0;
                std::vector<double> jump_coeff(second ? static_cast<std::size_t>(M) : 0, 0.0);
                std::vector<double> left(second ? n1*n1 : 0, 0.0), right=left, magnitude=left;
                for (int side = 0; side < 2; ++side) {
                    for (std::size_t i = 0; i < n1; ++i) {
                        sv[i] = static_cast<int>(i) == inward_axis
                            ? opposite_context(i) : context_node(i);
                    }
                    sv[ss] = std::nextafter(endpoint, side == 0
                        ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
                    wda_weights(sv.data(), lam.data(), dl.data(), second ? d2l.data() : nullptr);
                    for (int m = 0; m < M; ++m) {
                        const auto mm = static_cast<std::size_t>(m);
                        const double coefficient = dl[mm*n1+ss];
                        const double term = e.Phi[mm]*coefficient;
                        first[side] += term;first_magnitude += std::fabs(term);
                        if (second) {
                            jump_coeff[mm] += (side == 0 ? 1.0 : -1.0)*coefficient;
                            for (std::size_t ab = 0; ab < n1*n1; ++ab) {
                                const double value = e.Phi[mm]*d2l[mm*n1*n1+ab];
                                (side == 0 ? left : right)[ab] += value;
                                magnitude[ab] += std::fabs(value);
                            }
                        }
                    }
                }
                // A displaced neighbouring join supplies Hessian contexts only.
                if (inward_axis < 0 && std::fabs(first[0]-first[1]) > clamp_roundoff*first_magnitude)
                    throw std::domain_error(cell
                        ? "cdft::Functional: strict cell RDA gradient at a tensor clamp; the projected first derivatives differ"
                        : "cdft::Functional: SC cell RDA root at a tensor clamp; the projected first derivatives differ");
                if (!second) continue;
                auto refuse_clamp_hessian = [&]() {
                    throw std::domain_error(cell
                        ? "cdft::Functional: strict cell RDA Hessian at a tensor clamp; the projected second derivatives differ"
                        : "cdft::Functional: SC cell RDA Hessian at a tensor clamp; the projected second derivatives differ");
                };
                for (std::size_t ab = 0; ab < n1*n1; ++ab)
                    if (std::fabs(left[ab]-right[ab]) > clamp_roundoff*magnitude[ab]) refuse_clamp_hessian();
                if (inward_axis >= 0) continue;
                Field jump = grid_->make_field(ns, 0.0),
                      jump_magnitude = grid_->make_field(ns, 0.0), scratch = grid_->make_field(ns, 0.0);
                for (int m = 0; m < M; ++m) {
                    const double coefficient = jump_coeff[static_cast<std::size_t>(m)];
                    if (coefficient == 0.0) continue;
                    wda_tables_[static_cast<std::size_t>(m)]->convolve(d, boundary_, scratch);
                    for (std::size_t q = 0; q < jump.size(); ++q) {
                        const double term = coefficient*scratch[q];
                        jump[q] += term;jump_magnitude[q] += std::fabs(term);
                    }
                }
                // The mixed field derivative is 2 P^T (Delta K d), including
                // every exterior coordinate of a regional projection.
                for (int i = 0; i < ns; ++i) {
                    Accum mean_sum, magnitude_sum;
                    for (int c = 0; c < nc; ++c) {
                        const auto q = grid_->index(c, i);
                        const double mask = masked ? cell_mask_[static_cast<std::size_t>(c)] : 1.0;
                        mean_sum += mask*jump[q];magnitude_sum += std::fabs(mask)*jump_magnitude[q];
                    }
                    const double mean = h*mean_sum.total()/V, mean_magnitude = h*magnitude_sum.total()/V;
                    for (int c = 0; c < nc; ++c) {
                        const auto q = grid_->index(c, i);
                        if (std::fabs(jump[q]-mean) > clamp_roundoff*(jump_magnitude[q]+mean_magnitude)) refuse_clamp_hessian();
                    }
                }
            }
        }
        // Linear tensor weights may have a first-derivative jump; Hermite
        // weights are C1 but not generally C2. Check the required derivative
        // order at the actual root, projected onto Phi. Smooth affine kernels
        // remain admissible even when their cardinal weights have a join.
        if (!uniform && (linear || second)) {
            for (int s = 0; s < ns; ++s) {
                const auto ss = static_cast<std::size_t>(s);
                const auto& axis = wda_axes_[ss];
                const double density = x * xs[ss];
                for (std::size_t k = 1; k + 1 < axis.size(); ++k) {
                    const double knot = axis[k];
                    if (std::fabs(density - knot) > 64.0 * std::numeric_limits<double>::epsilon()
                            * std::max(std::fabs(density), std::fabs(knot))) continue;
                    // A tensor Hessian differentiates at most two axes. At a
                    // simultaneous join, use the other axes' exact nodes
                    // (clamp exterior or Linear left), then flip each individually.
                    // This covers all adjacent mixed limits in O(k^2), rather
                    // than testing only one quadrant or enumerating 2^k of them.
                    std::vector<int> contexts{-1};
                    if (linear && second)
                        for (int i = 0; i < ns; ++i)
                            if (i != s && (std::isfinite(joined[static_cast<std::size_t>(i)])
                                    || std::isfinite(clamped[static_cast<std::size_t>(i)])))
                                contexts.push_back(i);
                    for (int right_axis : contexts) {
                        detail::ProjectedJoinAccumulator limits;
                        const bool linear_hessian = linear && second;
                        std::vector<double> first_jump(linear_hessian ? static_cast<std::size_t>(M) : 0, 0.0);
                        std::vector<double> sigma_left(linear_hessian ? n1*n1 : 0, 0.0),
                                            sigma_right = sigma_left, sigma_magnitude = sigma_left;
                        for (int side = 0; side < 2; ++side) {
                            for (std::size_t i = 0; i < n1; ++i)
                                sv[i] = linear ? (static_cast<int>(i) == right_axis
                                    ? opposite_context(i) : context_node(i)) : x * xs[i];
                            sv[ss] = std::nextafter(knot, side == 0
                                ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity());
                            wda_weights(sv.data(), lam.data(), dl.data(), d2l.data());
                            for (int m = 0; m < M; ++m) {
                                const auto mm = static_cast<std::size_t>(m);
                                const double coefficient = linear ? dl[mm * n1 + ss]
                                    : d2l[mm * n1 * n1 + ss * n1 + ss];
                                const double term = e.Phi[mm] * coefficient;
                                limits.add(static_cast<std::size_t>(side), term);
                                if (linear_hessian) {
                                    first_jump[mm] += (side == 0 ? 1.0 : -1.0) * dl[mm * n1 + ss];
                                    for (std::size_t ab = 0; ab < n1*n1; ++ab) {
                                        const double entry = e.Phi[mm] * d2l[mm * n1*n1 + ab];
                                        (side == 0 ? sigma_left : sigma_right)[ab] += entry;
                                        sigma_magnitude[ab] += std::fabs(entry);
                                    }
                                }
                            }
                        }
                        // The adjacent samples are one ulp from the join. The
                        // relative allowance covers cardinal/weighted-sum rounding;
                        // it is a numerical admission policy, not an IEEE proof.
                        if (right_axis < 0 && limits.differs())
                            throw std::domain_error(std::string("cdft::Functional: ") + (cell ? "strict" : "SC")
                                + (linear ? " cell RDA gradient at a Linear tensor join; the projected kernel has different first derivatives"
                                          : " cell RDA Hessian at a tensor join; the projected kernel has different second derivatives"));
                        if (linear_hessian) {
                            // A cancelled d^T DeltaK d jump leaves a valid gradient,
                            // but the Hessian also reads its mixed field derivative
                            // 2 P^T DeltaK d and the complete sigma Hessian. Checking
                            // only Phi would return a side's Hessian on a null cone.
                            auto refuse = [&]() {
                                throw std::domain_error(std::string("cdft::Functional: ") + (cell ? "strict" : "SC")
                                    + " cell RDA Hessian at a Linear tensor join; the mixed field derivatives differ across the join");
                            };
                            constexpr double roundoff = 2048.0 * std::numeric_limits<double>::epsilon();
                            for (std::size_t ab = 0; ab < n1*n1; ++ab)
                                if (std::fabs(sigma_left[ab] - sigma_right[ab]) > roundoff * sigma_magnitude[ab])
                                    refuse();
                            // First and mixed field limits use the node values;
                            // the extra contexts are only for the sigma Hessian.
                            if (right_axis >= 0) continue;
                            Field jump = grid_->make_field(ns, 0.0),
                                  jump_magnitude = grid_->make_field(ns, 0.0),
                                  scratch = grid_->make_field(ns, 0.0);
                            for (int m = 0; m < M; ++m) {
                                const double coefficient = first_jump[static_cast<std::size_t>(m)];
                                if (coefficient == 0.0) continue;
                                wda_tables_[static_cast<std::size_t>(m)]->convolve(d, boundary_, scratch);
                                for (std::size_t q = 0; q < jump.size(); ++q) {
                                    const double term = coefficient * scratch[q];
                                    jump[q] += term;
                                    jump_magnitude[q] += std::fabs(term);
                                }
                            }
                            // P^T removes the mask-weighted mean of each component.
                            for (int i = 0; i < ns; ++i) {
                                Accum mean_sum, magnitude_sum;
                                for (int c = 0; c < nc; ++c) {
                                    const auto q = grid_->index(c, i);
                                    const double mask = masked ? cell_mask_[static_cast<std::size_t>(c)] : 1.0;
                                    mean_sum += mask * jump[q];
                                    magnitude_sum += std::fabs(mask) * jump_magnitude[q];
                                }
                                const double mean = h * mean_sum.total() / V;
                                const double mean_magnitude = h * magnitude_sum.total() / V;
                                for (int c = 0; c < nc; ++c) {
                                    const auto q = grid_->index(c, i);
                                    if (std::fabs(jump[q] - mean) > roundoff * (jump_magnitude[q] + mean_magnitude))
                                        refuse();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    e.x = x;
    e.iterations = it;

    // ── calF and its derivatives at the root ───────────────────────────────
    const Jets jt = jets_at(x, second);
    e.sigma = sv;
    e.psi0 = jt.E.v / N;
    e.psi1 = jt.psi1.v;
    const double Gx = jt.G.g[0];
    e.slope = Gx;
    if (!(Gx > 0.0))
        throw std::domain_error(
            "cdft::Functional: the SC cell RDA root has folded (dG/drhohat = "
            + std::to_string(Gx) + " at rhohat = " + std::to_string(x)
            + "); rhohat is no longer a smooth function of rho there.");

    // y = (rhohat | N_0..N_{ns-1} | Phi_1..Phi_M); the independent p = y[1:].
    const int Q = ns + M;
    auto Gy = [&](int i) -> double {
        return i < P ? jt.G.g[static_cast<std::size_t>(i)] : -jt.r[static_cast<std::size_t>(i - P)].v;
    };
    auto Gyy = [&](int i, int k) -> double {
        if (i < P && k < P) return jt.G.H[static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k)];
        if (i >= P && k >= P) return 0.0;
        if (i >= P) return -jt.r[static_cast<std::size_t>(i - P)].g[static_cast<std::size_t>(k)];
        return -jt.r[static_cast<std::size_t>(k - P)].g[static_cast<std::size_t>(i)];
    };
    auto Ey = [&](int i) -> double {
        return i < P ? jt.E.g[static_cast<std::size_t>(i)] : jt.s[static_cast<std::size_t>(i - P)].v;
    };
    auto Eyy = [&](int i, int k) -> double {
        if (i < P && k < P) return jt.E.H[static_cast<std::size_t>(i) * P + static_cast<std::size_t>(k)];
        if (i >= P && k >= P) return 0.0;
        if (i >= P) return jt.s[static_cast<std::size_t>(i - P)].g[static_cast<std::size_t>(k)];
        return jt.s[static_cast<std::size_t>(k - P)].g[static_cast<std::size_t>(i)];
    };
    std::vector<double> xp(static_cast<std::size_t>(Q));
    for (int a = 0; a < Q; ++a) xp[static_cast<std::size_t>(a)] = -Gy(1 + a) / Gx;
    e.Fp.assign(static_cast<std::size_t>(Q), 0.0);
    for (int a = 0; a < Q; ++a)
        e.Fp[static_cast<std::size_t>(a)] = Ey(1 + a) + Ey(0) * xp[static_cast<std::size_t>(a)];
    if (second) {
        e.Fpp.assign(static_cast<std::size_t>(Q) * Q, 0.0);
        for (int a = 0; a < Q; ++a)
            for (int b = a; b < Q; ++b) {
                const double xa = xp[static_cast<std::size_t>(a)], xb = xp[static_cast<std::size_t>(b)];
                const double xab = -(Gyy(1 + a, 1 + b) + Gyy(1 + a, 0) * xb + Gyy(1 + b, 0) * xa
                                     + Gyy(0, 0) * xa * xb) / Gx;
                const double val = Eyy(1 + a, 1 + b) + Eyy(1 + a, 0) * xb + Eyy(1 + b, 0) * xa
                                 + Eyy(0, 0) * xa * xb + Ey(0) * xab;
                e.Fpp[static_cast<std::size_t>(a) * Q + static_cast<std::size_t>(b)] = val;
                e.Fpp[static_cast<std::size_t>(b) * Q + static_cast<std::size_t>(a)] = val;
            }
    }

    // A table is live if lambda, d lambda or (for the Hessian) d2 lambda is
    // nonzero at the root.  Every calF derivative of a dead one is exactly
    // zero, so only the live ones are convolved again.
    e.live.assign(static_cast<std::size_t>(M), 0);
    e.A.assign(static_cast<std::size_t>(M), Field());
    for (int m = 0; m < M; ++m) {
        const std::size_t mm = static_cast<std::size_t>(m);
        bool on = lam[mm] != 0.0;
        for (std::size_t q = 0; q < n1 && !on; ++q) on = dl[mm * n1 + q] != 0.0;
        if (second)
            for (std::size_t q = 0; q < n1 * n1 && !on; ++q) on = d2l[mm * n1 * n1 + q] != 0.0;
        e.live[mm] = on ? 1 : 0;
        if (!on) continue;
        e.A[mm] = grid_->make_field(ns, 0.0);
        wda_tables_[mm]->convolve(d, boundary_, e.A[mm]);
    }
    // <chi, A^m_s>/V: the constant a cell REGION adds to dPhi_m/drho_s (set_cell_region).  Without a region
    // it is Int K*d / V = M Int d / V = 0, and is left at exactly zero.
    e.amean.assign(static_cast<std::size_t>(M) * n1, 0.0);
    if (masked)
        for (int m = 0; m < M; ++m) {
            const std::size_t mm = static_cast<std::size_t>(m);
            if (!e.live[mm]) continue;
            for (int s = 0; s < ns; ++s) {
                Accum a;
                for (int k = 0; k < nc; ++k)
                    a += cell_mask_[static_cast<std::size_t>(k)] * e.A[mm][grid_->index(k, s)];
                e.amean[mm * n1 + static_cast<std::size_t>(s)] = a.total() * h / V;
            }
        }
}

void Functional::set_cell_region(const std::vector<char>& chi) {
    if (!uses_cell_scalar())
        throw std::logic_error(std::string("cdft::Functional: set_cell_region on rung ") + name(tail_kind_)
                               + ", which has no cell scalar to average over a region");
    if (chi.empty()) { cell_mask_.clear(); return; }
    if (static_cast<int>(chi.size()) != grid_->n())
        throw std::invalid_argument("cdft::Functional: set_cell_region needs one entry per grid cell");
    std::vector<double> m(chi.size());
    std::size_t inside = 0;
    for (std::size_t k = 0; k < chi.size(); ++k) {
        if (chi[k] != 0 && chi[k] != 1)
            throw std::invalid_argument("cdft::Functional: a cell region is an indicator, 0 or 1 per cell");
        m[k] = chi[k];
        inside += static_cast<std::size_t>(chi[k]);
    }
    if (inside == 0) throw std::invalid_argument("cdft::Functional: set_cell_region with an EMPTY region (V = 0)");
    // The full indicator is the unmasked map, including its node admission
    // and uniform-field exceptions. Keep one canonical representation.
    if (inside == m.size()) { cell_mask_.clear(); return; }
    cell_mask_ = std::move(m);
}

Functional::CellRdaState Functional::cell_rda_state(const Field& rho) const {
    CellRdaState s;
    if (!uses_cell_scalar()) return s;
    CellRdaEval e;
    cell_rda_evaluate(rho, e, false, true);
    s.applies    = true;
    s.strict     = uses_strict_cell_scalar();
    s.rhohat     = e.x;
    s.rho_avg    = e.rho_avg;
    s.n_total    = e.n_total;
    s.volume     = e.volume;
    s.correction = e.x - e.rho_avg;
    s.slope      = e.slope;
    s.psi1       = e.psi1;
    s.top_node   = (wda_rho_nodes_.empty() || sep_weights_) ? 0.0
                 : *std::max_element(wda_rho_nodes_.begin(), wda_rho_nodes_.end());
    s.iterations = e.iterations;
    s.sigma      = e.sigma;
    if (!wda_ladder_.window_centre.empty()) {
        s.windowed = true;
        for (std::size_t i = 0; i < s.sigma.size(); ++i)
            s.window_offset = std::max(s.window_offset,
                std::fabs(s.sigma[i] - wda_ladder_.window_centre[i]) / wda_ladder_.window_halfwidth[i]);
    }
    return s;
}

std::string Functional::CellRdaState::summary() const {
    if (!applies) return "CELL-RDA  not applicable (the rung has no cell reference density)";
    char buf[600];
    std::string sig;
    if (sigma.size() > 1) {
        sig = "; sigma";
        for (double v : sigma) { char t[32]; std::snprintf(t, sizeof t, " %.6g", v); sig += t; }
    }
    char win[160] = "";
    if (windowed)
        std::snprintf(win, sizeof win, "; window offset %.3f of the half-width%s", window_offset,
                      window_offset > 1.0 ? " -- ⚠ OUTSIDE, the blend is CLAMPED" : "");
    else if (top_node > 0.0)
        std::snprintf(win, sizeof win, "; %s top node %.6g",
                      rhohat > top_node ? "⚠ ABOVE the ladder's" : "inside the ladder's", top_node);
    else
        std::snprintf(win, sizeof win, "; separable weights (no table box)");
    if (strict)
        std::snprintf(buf, sizeof buf,
                      "CELL-RDA  strict: reference = rho_avg %.10g (no root)%s%s",
                      rho_avg, sig.c_str(), win);
    else
        std::snprintf(buf, sizeof buf,
                      "CELL-RDA  self-consistent: rhohat %.10g = rho_avg %.10g %+.4e (x%.4f); dG/drhohat %.6f; "
                      "psi_1 %.6g%s%s; %d root steps",
                      rhohat, rho_avg, correction, rho_avg > 0.0 ? rhohat / rho_avg : 0.0,
                      slope, psi1, sig.c_str(), win, iterations);
    return buf;
}

bool recentre_cell_rda_window(const Functional::CellRdaState& st, WdaLadderSpec& spec, double inner) {
    if (!st.applies || !st.windowed || spec.window_centre.empty()) return false;
    if (st.window_offset <= inner) return false;
    spec.window_centre = st.sigma;
    return true;
}

// ══════════════════════════════════════════════════════════════════════════
//  kCompressSmth_ModelAllRho_dSmthSet -- the quadratic completion (research/cDFT_WDA_weight/FINITE_FFT_EXACT_WDA.md)
//
//  Target K(k; rho) = Sum_t lambda_t(rho) T_t(k)  (engine sign: minus the DCF), moments m_t = T_t(0),
//  K0 = Sum_t lambda_t m_t.  With s = w * rho (linear, normalised), u0 = rho - s, u_t = T_t * rho - m_t s
//  (both vanish in a uniform fluid) and the ray integrals Lambda_t, F_t of SeparableWeights::ray_integrals,
//
//    Phi = Sum_t [ F_t s.m_t.s + 1/2 Lambda_t (m_t s).u0 + 1/2 Lambda_t s.u_t + 1/2 lambda_t u0.u_t ]
//
//  i.e. f(s) + L0.u0 + Sum_t L_t.u_t + 1/2 Sum_t lambda_t u0.u_t with f = Sum_t F_t s.m_t.s (so f'' = K0),
//  L0 = 1/2 grad f = 1/2 Sum_t Lambda_t m_t s and L_t = 1/2 Lambda_t s (so d L_t / d s = 1/2 lambda_t I --
//  a potential for one species always, for several only when lambda_t is constant: check X4).
//  Second variation at a uniform rho: 1/2 w^2 K0 + (w - w^2) K0 + Sum_t lambda_t [w(T_t - m_t w) ...]
//  collapses to K(k; rho) for every w.  The gradient simplifies because grad f = 2 Sum_t m_t L_t:
//
//    dF/drho = 1/2 Sum_t (Lambda_t m_t s + lambda_t u_t)                      direct
//            + w^T  [ 1/2 Sum_t grad lambda_t (u0.u_t) ]                        through s
//            + Sum_t T_t^T [ 1/2 Lambda_t s + 1/2 lambda_t u0 ]                through n_t = T_t * rho
//
//  and the Hessian contraction along (v, ds = w v, dn_t = T_t v), with g_t = grad lambda_t . ds:
//
//    A_rho   = 1/2 Sum_t (lambda_t dn_t + g_t u_t)
//    A_n_t   = 1/2 (lambda_t v + g_t u0)
//    A_s,d   = 1/2 Sum_t [ d_d lambda_t (v.u_t + u0.dn_t) + (H lambda_t ds)_d (u0.u_t) - g_t (u_t + m_t u0)_d ]
//    H v     = A_rho + w^T A_s + Sum_t T_t^T A_n_t
// ══════════════════════════════════════════════════════════════════════════
namespace {
/// Gauss-Legendre on [0, 1]: (tau, weight) pairs, solved once per order.
const std::vector<std::pair<double, double>>& gl01(int n) {
    static std::vector<std::vector<std::pair<double, double>>> cache;
    const std::size_t un = static_cast<std::size_t>(n);
    if (cache.size() <= un) cache.resize(un + 1);
    auto& e = cache[un];
    if (e.empty()) {
        for (int i = 0; i < n; ++i) {
            double z = std::cos(kPi * (i + 0.75) / (n + 0.5)), pp = 0.0;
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
            e.emplace_back(0.5 * (1.0 - z), 1.0 / ((1.0 - z * z) * pp * pp));
        }
    }
    return e;
}
}  // namespace

namespace {
/// gl01(nodes) on every piece of [0, 1] between the weight's ray_breaks at s; gl01 itself when there are none
/// (bit-identical to the rule before ray_breaks existed, for every analytic provider)
const std::vector<std::pair<double, double>>& ray_rule_pieces(const SeparableWeights& w, int ns, const double* s,
                                                              int nodes) {
    thread_local std::vector<double> br;
    thread_local std::vector<std::pair<double, double>> out;
    w.ray_breaks(s, ns, br);
    const auto& base = gl01(nodes);
    if (br.empty()) return base;
    out.clear();
    double a = 0.0;
    for (std::size_t p = 0; p <= br.size(); ++p) {
        const double b = p < br.size() ? br[p] : 1.0;
        if (b > a)
            for (const auto& [t, wq] : base) out.emplace_back(a + (b - a) * t, (b - a) * wq);
        a = std::max(a, b);
    }
    return out;
}
}  // namespace

void wda_exact_ray_integrals(const SeparableWeights& w, int ns, const double* s, int nodes,
                             double* Lam, double* F, double* dLam, double* dF,
                             double* d2Lam, double* d2F) {
    const std::size_t T = w.size(), nsz = static_cast<std::size_t>(ns);
    thread_local std::vector<double> lam, dl, d2l, x;
    lam.resize(T);
    x.resize(nsz);
    const bool want_d = dLam || dF || d2Lam || d2F;
    const bool want_d2 = d2Lam || d2F;
    if (want_d) dl.resize(T * nsz);
    if (want_d2) d2l.resize(T * nsz * nsz);
    std::fill(Lam, Lam + T, 0.0);
    std::fill(F, F + T, 0.0);
    if (dLam) std::fill(dLam, dLam + T * nsz, 0.0);
    if (dF) std::fill(dF, dF + T * nsz, 0.0);
    if (d2Lam) std::fill(d2Lam, d2Lam + T * nsz * nsz, 0.0);
    if (d2F) std::fill(d2F, d2F + T * nsz * nsz, 0.0);
    for (const auto& [tau, wq] : ray_rule_pieces(w, ns, s, nodes)) {
        for (int a = 0; a < ns; ++a) x[static_cast<std::size_t>(a)] = tau * s[a];
        w.eval(x.data(), lam.data(), want_d ? dl.data() : nullptr, want_d2 ? d2l.data() : nullptr);
        for (std::size_t t = 0; t < T; ++t) {
            Lam[t] += wq * lam[t];
            F[t] += wq * (1.0 - tau) * lam[t];
            // d/ds_c of lambda_t(tau s) carries the chain factor tau, and one more per derivative
            if (dLam || dF)
                for (std::size_t c = 0; c < nsz; ++c) {
                    if (dLam) dLam[t * nsz + c] += wq * tau * dl[t * nsz + c];
                    if (dF) dF[t * nsz + c] += wq * (1.0 - tau) * tau * dl[t * nsz + c];
                }
            if (d2Lam || d2F)
                for (std::size_t q = 0; q < nsz * nsz; ++q) {
                    if (d2Lam) d2Lam[t * nsz * nsz + q] += wq * tau * tau * d2l[t * nsz * nsz + q];
                    if (d2F) d2F[t * nsz * nsz + q] += wq * (1.0 - tau) * tau * tau * d2l[t * nsz * nsz + q];
                }
        }
    }
}

bool wda_exact_ray_d3F(const SeparableWeights& w, int ns, const double* s, int nodes, double* d3F) {
    const std::size_t T = w.size(), nsz = static_cast<std::size_t>(ns), n3 = nsz * nsz * nsz;
    thread_local std::vector<double> lam, d3l, x;
    lam.resize(T);
    d3l.resize(T * n3);
    x.resize(nsz);
    std::fill(d3F, d3F + T * n3, 0.0);
    for (const auto& [tau, wq] : ray_rule_pieces(w, ns, s, nodes)) {
        for (int a = 0; a < ns; ++a) x[static_cast<std::size_t>(a)] = tau * s[a];
        if (!w.eval3(x.data(), lam.data(), nullptr, nullptr, d3l.data())) return false;
        const double fac = wq * (1.0 - tau) * tau * tau * tau;
        for (std::size_t q = 0; q < T * n3; ++q) d3F[q] += fac * d3l[q];
    }
    w.ray_third_impulses(s, ns, d3F);   // a C1 weight's lambda''' impulses at its knots (none for an analytic weight)
    return true;
}

void SeparableWeights::ray_integrals(const double* s, int ns, double* Lam, double* F,
                                     double* dLam, double* dF, double* d2Lam, double* d2F) const {
    wda_exact_ray_integrals(*this, ns, s, 24, Lam, F, dLam, dF, d2Lam, d2F);
}

namespace {
/// ONE species: the ray integrals' derivatives from the integrals themselves, no second pass.
///
///   (s Lambda)' = lambda  =>  s Lambda' = lambda - Lambda,  s Lambda'' = lambda' - 2 Lambda'
///   (s^2 F)' = s Lambda   =>  s F'      = Lambda - 2 F,     s F''      = Lambda' - 3 F'
///
/// Exact, and it keeps the pure fluid off the jet path -- the quadrature then needs values only,
/// which is what it cost before the mixture's general formulas arrived (measured: 0.68 s -> 0.33 s
/// for the slit solve).  Gated both ways in test_wda_exact (WX-10): against the quadrature's own
/// derivatives, and by running a pure fluid through the general path with ray mode on.
void ray_derivs_one_species(std::size_t T, double s, const double* lam, const double* dl,
                            const double* Lam, const double* F, double* dLam, double* dF,
                            double* d2Lam, double* d2F) {
    for (std::size_t t = 0; t < T; ++t) {
        dLam[t] = (lam[t] - Lam[t]) / s;
        dF[t] = (Lam[t] - 2.0 * F[t]) / s;
        if (d2Lam) d2Lam[t] = (dl[t] - 2.0 * dLam[t]) / s;
        if (d2F) d2F[t] = (dLam[t] - 3.0 * dF[t]) / s;
    }
}
}  // namespace

std::string Functional::WdaExactReport::summary() const {
    if (!applies) return "kCompressSmth_ModelAllRho_dSmthSet: not this rung";
    const bool reported = ray_mode || n0min_mode || s0_mode;
    // (the gauge and the weight are appended below)
    char buf[1400];
    int len = std::snprintf(buf, sizeof buf,
                  "kCompressSmth_ModelAllRho_dSmthSet%s checks: %zu tables, %d sample densities; X1 symmetry %.1e, X2 derivatives %.1e, "
                  "X3 compressibility %.1e%s, X4 construction %.1e%s, X5 ray rule %.1e / identities %.1e; "
                  "k = 0 error at the reservoir %.1e (dilation %.1e, composition %.1e; scale %.1e)",
                  ray_mode ? " (RAY approximation: exact in the dilation channel, NOT in the composition one)"
                  : n0min_mode ? " (N0-MINIMISED bulk: least-squares Hessian projection, nothing pointwise exact)"
                  : s0_mode ? (s0_spinodal ? " (SPINODAL-EXACT bulk: Hessian projection with det M = 0 held on the "
                                              "locus, nothing else pointwise exact)"
                              : s0_snn ? " (S_NN(0)-EXACT bulk: Hessian projection with S_NN(0) held, dilation channel "
                                         "NOT exact)"
                                       : " (S_cc(0)-EXACT bulk: Hessian projection with S_cc(0) held, dilation channel "
                                         "NOT exact)")
                            : "",
                  tables, samples, symmetry, derivative, compressibility, reported ? " (reported)" : "",
                  construction, reported ? " (reported)" : "", ray_rule, ray_identity,
                  reservoir_defect, reservoir_dilation, reservoir_composition, reservoir_scale);
    const auto append = [&](const char* fmt, auto... args) {
        if (len > 0 && static_cast<std::size_t>(len) < sizeof buf) {
            const int more = std::snprintf(buf + len, sizeof buf - static_cast<std::size_t>(len), fmt, args...);
            if (more > 0) len += more;
        }
    };
    if (ray_mode || n0min_mode || s0_mode)
        append("; reservoir S_cc(0) %+.1e, S_NN(0) %+.1e relative", reservoir_s_cc_rel, reservoir_s_nn_rel);
    if (ray_bands)
        append("; X5b ray nodes by cell packing %d/%d/%d/%d/%d below eta %.2f/%.2f/%.2f/%.2f/%.2f, else 24 "
               "(validated against 48: %.1e)", ray_band_nodes[0], ray_band_nodes[1], ray_band_nodes[2],
               ray_band_nodes[3], ray_band_nodes[4], ray_band_cut[0], ray_band_cut[1], ray_band_cut[2],
               ray_band_cut[3], ray_band_cut[4], ray_band_error);
    if (ray_closed)
        append("; X5c CLOSED-FORM ray integrals in use (validated against 48 nodes: %.1e)", ray_closed_error);
    else if (ray_closed_rejected)
        append("; X5c closed-form ray integrals REJECTED (%.1e against 48 nodes > 1e-13): bands used", ray_closed_error);
    if (n0min_mode || s0_mode)
        append("; projection degree %d (%zu functions, %zu points, eta <= %.2f), N0 fit residual %.1e",
               proj_degree, proj_basis, proj_points, proj_eta_max, proj_fit_residual);
    append("; %s weight%s, ray-gauge dPhi/ds at the reservoir %.1e", nonlinear_weight ? "density-dependent" : "linear",
           stationary_gauge ? ", STATIONARY gauge G = grad f - 1/2 Sum Lambda m s" : "", ray_gauge_stationarity);
    if (ray_mode && stationary_gauge) append("; X2 third derivatives %.1e", derivative3);
    if (s0_mode && s0_spinodal)
        append("; spinodal constraint weight %.0e on %zu locus points, %d Gauss-Newton steps (%s; last step %.1e, "
               "objective decrease %.1e), residual max %.1e, |d eta*| median %.1e max %.1e",
               s0_weight, s0_locus_points, s0_iterations, s0_converged ? "converged" : "NOT converged",
               s0_last_step, s0_last_decrease, s0_residual_max, s0_rel_median, s0_rel_max);
    else if (s0_mode)
        append("; %s constraint (%s residual) weight %.0e, %d Gauss-Newton steps (%s; last step %.1e, objective decrease %.1e), "
               "residual max %.1e, %s error on %zu stable fit points median %.1e max %.1e",
               s0_snn ? "S_NN" : "S_cc", s0_relative ? "relative" : "division-free", s0_weight, s0_iterations, s0_converged ? "converged" : "NOT converged", s0_last_step, s0_last_decrease,
               s0_residual_max, s0_snn ? "S_NN" : "S_cc", s0_stable_points, s0_rel_median, s0_rel_max);
    return buf;
}

void Functional::wda_exact_bulk(const double* rho, double* f, double* grad, double* H) const {
    // kModelSmth_ModelAllRho_dSmthSet for a mixture: every u vanishes on a uniform state, so the bulk IS f_E
    if (rmix_) {
        if (f) {
            const auto fe = model_->beta_f_tail(rho);
            if (!fe) throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet: beta_f_tail refused");
            *f = *fe;
        }
        if (grad && !model_->beta_f_tail_grad(rho, grad))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs beta_f_tail_grad");
        if (H && !model_->beta_f_tail_hess(rho, H))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs beta_f_tail_hess");
        return;
    }
    // kModelSmth_ModelAllRho_dSmthSet: a uniform fluid gives f_K + df = f_E (the route add-on's uniform value is df)
    wda_exact_bulk_kernel(rho, f, grad, H);
    if (!refree_) return;
    const int ns = n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns);
    thread_local std::vector<double> g, h;
    g.assign(nsz, 0.0);
    h.assign(nsz * nsz, 0.0);
    double df = 0.0;
    refree_delta(rho, f ? &df : nullptr, grad ? g.data() : nullptr, H ? h.data() : nullptr, nullptr);
    if (f) *f += df;
    for (std::size_t a = 0; a < nsz; ++a) {
        if (grad) grad[a] += g[a];
        if (H) for (std::size_t b = 0; b < nsz; ++b) H[a * nsz + b] += h[a * nsz + b];
    }
}

namespace {
/// d/ds_l of a tabulated third derivative on its OWN smooth piece.  The tail tables are piecewise polynomials whose
/// third partials jump at the knots, so a central difference that straddles a knot returns jump/(2 eps), a spike far
/// above the piece's derivative (measured: 50 against 0.2 at a CH4/CO2 knot).  Forward and backward differences that
/// agree mean no knot is inside the stencil and the central one is used; otherwise the knot is on one side and the
/// smaller one-sided difference, the one on the cell's own piece, is taken.
void piece_difference(const std::vector<double>& t0, const std::vector<double>& tp, const std::vector<double>& tm,
                      double eps, std::vector<double>& out) {
    double nf = 0.0, nb = 0.0, nd = 0.0;
    for (std::size_t q = 0; q < t0.size(); ++q) {
        const double f = (tp[q] - t0[q]) / eps, b = (t0[q] - tm[q]) / eps;
        nf += f * f; nb += b * b; nd += (f - b) * (f - b);
    }
    const bool smooth = std::sqrt(nd) <= 1e-2 * (std::sqrt(nf) + std::sqrt(nb)) + 1e-12;
    out.resize(t0.size());
    for (std::size_t q = 0; q < t0.size(); ++q)
        out[q] = smooth ? (tp[q] - tm[q]) / (2.0 * eps) : (nf <= nb ? (tp[q] - t0[q]) / eps : (t0[q] - tm[q]) / eps);
}
}  // namespace

namespace {
/// d/ds_l of a third-partial tensor T(s) by differences, never sampling outside [lo, hi] along l (has_box false: no
/// box).  Inside: piece_difference of the central pair.  When s -/+ eps would leave the box: the one-sided
/// second-order stencil pointing inward, (4 [T(s + h) - T(s)] - [T(s + 2h) - T(s)]) / (2h), h = +-eps (exact for a
/// quadratic on one piece; Codex 2026-11-22: the single-species HVP at smoothed densities 5e-8 and 0.95489 of a
/// [0, 0.95493] box).  `third` fills its output and may throw outside the model's domain.
template <class Third>
void box_difference(const Third& third, const double* s, std::size_t n, std::size_t l, double eps, bool has_box,
                    const double* lo, const double* hi, const std::vector<double>& t0, std::vector<double>& out) {
    std::vector<double> sp(s, s + n), sm(s, s + n), tp(t0.size()), tm(t0.size());
    const bool below = has_box && s[l] - eps < lo[l], above = has_box && s[l] + eps > hi[l];
    if (!below && !above) {
        sp[l] += eps;
        sm[l] -= eps;
        third(sp.data(), tp.data());
        third(sm.data(), tm.data());
        piece_difference(t0, tp, tm, eps, out);
        return;
    }
    // toward the side with more room, |h| = min(eps, room / 4): both one-sided probes s + h, s + 2h stay inside
    // (Codex 2026-11-22, theoretical repo b7749ab: s 5e-8, box [0, 2e-7], eps 1e-7 put s + 2h = 2.5e-7 outside)
    const double up = hi[l] - s[l], down = s[l] - lo[l];
    const double room = std::max(up, down);
    if (!(room > 0.0))
        throw std::domain_error("cdft::Functional: no room in the table box for the third-partial difference stencil");
    const double h = (up >= down ? 1.0 : -1.0) * std::min(eps, 0.25 * room);
    sp[l] += h;
    sm[l] += 2.0 * h;
    third(sp.data(), tp.data());
    third(sm.data(), tm.data());
    out.resize(t0.size());
    for (std::size_t q = 0; q < t0.size(); ++q) out[q] = (4.0 * (tp[q] - t0[q]) - (tm[q] - t0[q])) / (2.0 * h);
}
}  // namespace

void Functional::refree_shape_apply(const Field& f, Field& out) const {
    if (!refree_) throw std::logic_error("cdft::Functional::refree_shape_apply: the rung is " + std::string(name(tail_kind_)));
    refree_conv(f, boundary_, out);
}

void Functional::refree_conv(const Field& f, const Boundary& b, Field& out) const {
    out.assign(f.size(), 0.0);
    if (refree_shape_) {
        refree_shape_->convolve(f, b, out);
        return;
    }
    Field tmp = grid_->make_field(n_species(), 0.0);
    if (rmix_) {   // the mixture path's common weight, twice
        const TailBackend& W = rmix_weight();
        W.convolve(f, b, tmp);
        out.assign(f.size(), 0.0);
        W.convolve(tmp, b, out);
        return;
    }
    smooth(f, b, tmp);
    smooth(tmp, b, out);
}

bool Functional::refree_delta(const double* s, double* f, double* g, double* H, double* T3, double* fk4) const {
    // df = f_E - f_K.  f_E: the mounted model's beta_f_tail and its ANALYTIC derivatives (refused, not
    // approximated, when the model lacks one or s is outside its table box); f_K: the ray free energy
    //   f_K = Sum_t F_t q_t,  q_t = s.m_t.s,  q_a = 2 (m s)_a,  q_ab = 2 m_ab,
    //   d_abc f_K = Sum_t [F_abc q + F_ab q_c + F_ac q_b + F_bc q_a + F_a q_bc + F_b q_ac + F_c q_ab].
    const int ns = n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    {
        thread_local std::vector<double> lo, hi;
        lo.assign(nsz, 0.0);
        hi.assign(nsz, 0.0);
        if (model_->tail_table_box(lo.data(), hi.data()))
            for (std::size_t a = 0; a < nsz; ++a)
                if (s[a] > hi[a] || s[a] < lo[a] - 1e-14) {
                    // %.9e, not std::to_string: its six decimals print a density of 1e-6 as 0.000001 and cannot show
                    // by how much s left the box (checks 2026-11-28)
                    char msg[256];
                    std::snprintf(msg, sizeof msg,
                                  "cdft::Functional: kModelSmth_ModelAllRho_dSmthSet reads beta_f_tail at s = %.9e "
                                  "(species %zu), outside the model's table box [%.9e, %.9e]; refused rather than clamped",
                                  s[a], a, lo[a], hi[a]);
                    throw std::domain_error(msg);
                }
    }
    // f_K = the N0-min projection (the mixture on kWDA): every asked order in ONE polynomial evaluation -- each output
    // is accumulated on its own in eval, so the bits are those of separate calls
    // f_K = the ray bulk in closed form (kWDA_ray's, 2026-11-27): likewise one evaluation, refree_ray_fk
    thread_local std::vector<double> gk, hk, tk;
    double fk = 0.0;
    bool one = false, have4 = false;
    if (proj_) {
        gk.assign(nsz, 0.0);
        hk.assign(ns2, 0.0);
        tk.assign(ns2 * nsz, 0.0);
        proj_->eval(s, f ? &fk : nullptr, g ? gk.data() : nullptr, H ? hk.data() : nullptr, T3 ? tk.data() : nullptr);
        one = true;
        if (fk4) {
            std::vector<double> unit(nsz, 0.0), col(ns2 * nsz);
            for (std::size_t l = 0; l < nsz; ++l) {
                unit[l] = 1.0;
                proj_->fourth_along(s, unit.data(), col.data());
                unit[l] = 0.0;
                for (std::size_t q = 0; q < ns2 * nsz; ++q) fk4[q * nsz + l] = col[q];
            }
            have4 = true;
        }
    } else if (n_species() > 1) {
        gk.assign(nsz, 0.0);
        hk.assign(ns2, 0.0);
        tk.assign(ns2 * nsz, 0.0);
        one = refree_ray_fk(s, f ? &fk : nullptr, g ? gk.data() : nullptr, H ? hk.data() : nullptr,
                            T3 ? tk.data() : nullptr, nullptr, fk4);
        have4 = one && fk4;
    }
    if (f) {
        const auto fe = model_->beta_f_tail(s);
        if (!fe) throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet: beta_f_tail refused");
        if (!one) wda_exact_bulk_kernel(s, &fk, nullptr, nullptr);
        *f = *fe - fk;
    }
    if (g) {
        if (!model_->beta_f_tail_grad(s, g))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the model's analytic beta_f_tail_grad");
        if (!one) {
            gk.assign(nsz, 0.0);
            wda_exact_bulk_kernel(s, nullptr, gk.data(), nullptr);
        }
        for (std::size_t a = 0; a < nsz; ++a) g[a] -= gk[a];
    }
    if (H) {
        if (!model_->beta_f_tail_hess(s, H))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the model's analytic beta_f_tail_hess");
        if (!one) {
            hk.assign(ns2, 0.0);
            wda_exact_bulk_kernel(s, nullptr, nullptr, hk.data());
        }
        for (std::size_t q = 0; q < ns2; ++q) H[q] -= hk[q];
    }
    if (T3) {
        if (!model_->beta_f_tail_third_piece(s, T3))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the model's beta_f_tail_third_piece");
        if (one)
            for (std::size_t q = 0; q < ns2 * nsz; ++q) T3[q] -= tk[q];
        else
            refree_k_third_subtract(s, T3);
    }
    return have4;
}

bool Functional::refree_ray_fk(const double* s, double* f, double* g, double* H, double* T3, const double* d,
                               double* Q) const {
    if (proj_ || !sep_weights_) return false;
    const int ns = n_species();
    if (!sep_weights_->closed_form_ray(ns)) return false;
    const std::size_t T = sep_weights_->size(), n = static_cast<std::size_t>(ns), n2 = n * n, n3 = n2 * n, n4 = n3 * n;
    if (ray_bulk_ready_) {
        // the reduced bulk: one closed-form evaluation of f_K itself, no per-table work (prepare_ray_bulk)
        thread_local std::vector<double> q4;
        double* Q4 = Q ? (d ? (q4.assign(n4, 0.0), q4.data()) : Q) : nullptr;
        if (sep_weights_->ray_bulk(s, ns, f, g, H, T3, Q4)) {
            if (Q && d)
                for (std::size_t x = 0; x < n3; ++x) {
                    double acc = 0.0;
                    for (std::size_t l = 0; l < n; ++l) acc += q4[x * n + l] * d[l];
                    Q[x] = acc;
                }
            return true;
        }
    }
    thread_local std::vector<double> F, dF, d2F, d3F, d4F, ms;
    F.resize(T); dF.resize(T * n); d2F.resize(T * n2); d3F.resize(T * n3); d4F.resize(Q ? T * n4 : 0); ms.resize(n);
    if (!sep_weights_->ray_F_high(s, ns, F.data(), dF.data(), d2F.data(), d3F.data(), Q ? d4F.data() : nullptr))
        return false;
    // f_K = Sum_t F_t q_t, q = s.m.s, q_a = 2 (m s)_a, q_ab = 2 m_ab (m symmetric), higher partials of q zero
    if (f) *f = 0.0;
    if (g) std::fill(g, g + n, 0.0);
    if (H) std::fill(H, H + n2, 0.0);
    if (T3) std::fill(T3, T3 + n3, 0.0);
    if (Q) std::fill(Q, Q + (d ? n3 : n4), 0.0);
    for (std::size_t t = 0; t < T; ++t) {
        const double* m = &wda_mom_[t * n2];
        double q = 0.0;
        for (std::size_t a = 0; a < n; ++a) {
            double acc = 0.0;
            for (std::size_t b = 0; b < n; ++b) acc += m[a * n + b] * s[b];
            ms[a] = 2.0 * acc;   // q_a
            q += s[a] * acc;
        }
        const double* d1 = &dF[t * n];
        const double* d2 = &d2F[t * n2];
        const double* d3 = &d3F[t * n3];
        const auto qq = [&](std::size_t a, std::size_t b) { return 2.0 * m[a * n + b]; };
        if (f) *f += F[t] * q;
        if (g) for (std::size_t a = 0; a < n; ++a) g[a] += d1[a] * q + F[t] * ms[a];
        if (H)
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = 0; b < n; ++b)
                    H[a * n + b] += d2[a * n + b] * q + d1[a] * ms[b] + d1[b] * ms[a] + F[t] * qq(a, b);
        // the tensors are symmetric: only sorted index tuples are accumulated here, then copied (below the loop)
        if (T3)
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a; b < n; ++b)
                    for (std::size_t c = b; c < n; ++c)
                        T3[(a * n + b) * n + c] += d3[(a * n + b) * n + c] * q + d2[a * n + b] * ms[c]
                                                 + d2[a * n + c] * ms[b] + d2[b * n + c] * ms[a] + d1[a] * qq(b, c)
                                                 + d1[b] * qq(a, c) + d1[c] * qq(a, b);
        if (Q && !d) {   // the full fourth tensor
            const double* d4 = &d4F[t * n4];
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a; b < n; ++b)
                    for (std::size_t c = b; c < n; ++c)
                        for (std::size_t l = c; l < n; ++l)
                            Q[((a * n + b) * n + c) * n + l] += d4[((a * n + b) * n + c) * n + l] * q
                                + d3[(a * n + b) * n + c] * ms[l] + d3[(a * n + b) * n + l] * ms[c]
                                + d3[(a * n + c) * n + l] * ms[b] + d3[(b * n + c) * n + l] * ms[a]
                                + d2[a * n + b] * qq(c, l) + d2[a * n + c] * qq(b, l) + d2[a * n + l] * qq(b, c)
                                + d2[b * n + c] * qq(a, l) + d2[b * n + l] * qq(a, c) + d2[c * n + l] * qq(a, b);
        } else if (Q) {
            const double* d4 = &d4F[t * n4];
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a; b < n; ++b)
                    for (std::size_t c = b; c < n; ++c) {
                        double acc = 0.0;
                        for (std::size_t l = 0; l < n; ++l) {
                            // d_abcl f_K: the 4 (three-index F, one-index q) and 6 (two-index F, two-index q) splittings
                            const double v = d4[((a * n + b) * n + c) * n + l] * q
                                + d3[(a * n + b) * n + c] * ms[l] + d3[(a * n + b) * n + l] * ms[c]
                                + d3[(a * n + c) * n + l] * ms[b] + d3[(b * n + c) * n + l] * ms[a]
                                + d2[a * n + b] * qq(c, l) + d2[a * n + c] * qq(b, l) + d2[a * n + l] * qq(b, c)
                                + d2[b * n + c] * qq(a, l) + d2[b * n + l] * qq(a, c) + d2[c * n + l] * qq(a, b);
                            acc += v * d[l];
                        }
                        Q[(a * n + b) * n + c] += acc;
                    }
        }
    }
    // copy each sorted-index entry to its permutations
    const auto sorted3 = [n](std::size_t x) {
        std::size_t i3[3] = {x / (n * n), (x / n) % n, x % n};
        std::sort(i3, i3 + 3);
        return (i3[0] * n + i3[1]) * n + i3[2];
    };
    if (T3) for (std::size_t x = 0; x < n3; ++x) T3[x] = T3[sorted3(x)];
    if (Q && d) for (std::size_t x = 0; x < n3; ++x) Q[x] = Q[sorted3(x)];
    if (Q && !d)
        for (std::size_t x = 0; x < n4; ++x) {
            std::size_t i4[4] = {x / (n * n * n), (x / (n * n)) % n, (x / n) % n, x % n};
            std::sort(i4, i4 + 4);
            Q[x] = Q[((i4[0] * n + i4[1]) * n + i4[2]) * n + i4[3]];
        }
    return true;
}

void Functional::refree_k_third_subtract(const double* s, double* T3) const {
    // T3 -= d_abc f_K at s.  f_K is kWDA's own bulk, the function wda_exact_bulk_kernel returns: the N0-min projection
    // when there is one (the mixture kWDAfe on kWDA, 2026-11-27) -- its exact third partials -- otherwise the ray free
    // energy, table by table (refree_delta's own order; no table box)
    const int ns = n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz, ns3 = ns2 * nsz;
    if (proj_) {
        thread_local std::vector<double> t3;
        t3.assign(ns3, 0.0);
        proj_->eval(s, nullptr, nullptr, nullptr, t3.data());
        for (std::size_t q = 0; q < ns3; ++q) T3[q] -= t3[q];
        return;
    }
    {
        const std::size_t T = wda_tables_.size();
        thread_local std::vector<double> Lam, F, dF, d2F, d3F, ms;
        Lam.resize(T); F.resize(T); dF.resize(T * nsz); d2F.resize(T * ns2); d3F.resize(T * ns3); ms.resize(nsz);
        sep_weights_->ray_integrals(s, ns, Lam.data(), F.data(), nullptr, dF.data(), nullptr, d2F.data());
        if (!wda_exact_ray_d3F(*sep_weights_, ns, s, 24, d3F.data()))
            throw std::logic_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the weights' third derivatives (eval3)");
        for (std::size_t t = 0; t < T; ++t) {
            const double* m = &wda_mom_[t * ns2];
            double q = 0.0;
            for (std::size_t a = 0; a < nsz; ++a) {
                double acc = 0.0;
                for (std::size_t b = 0; b < nsz; ++b) acc += m[a * nsz + b] * s[b];
                ms[a] = acc;
                q += s[a] * acc;
            }
            for (std::size_t a = 0; a < nsz; ++a)
                for (std::size_t b = 0; b < nsz; ++b)
                    for (std::size_t c = 0; c < nsz; ++c) {
                        const double* d1 = &dF[t * nsz];
                        const double* d2 = &d2F[t * ns2];
                        const double v = d3F[t * ns3 + (a * nsz + b) * nsz + c] * q
                                       + d2[a * nsz + b] * 2.0 * ms[c] + d2[a * nsz + c] * 2.0 * ms[b]
                                       + d2[b * nsz + c] * 2.0 * ms[a]
                                       + d1[a] * 2.0 * m[b * nsz + c] + d1[b] * 2.0 * m[a * nsz + c]
                                       + d1[c] * 2.0 * m[a * nsz + b];
                        T3[(a * nsz + b) * nsz + c] -= v;
                    }
        }
    }
}

double Functional::refree_region_excursion(const Field& rho) const {
    if (!rmix_) return 0.0;
    const int ns = n_species(), nc = grid_->n();
    Field s = grid_->make_field(ns, 0.0);
    rmix_weight().convolve(rho, boundary_, s);
    std::vector<double> sk(static_cast<std::size_t>(ns));
    double ex = 0.0;
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) sk[static_cast<std::size_t>(a)] = s[grid_->index(k, a)];
        ex = std::max(ex, rmix_->excursion(sk.data()));
    }
    return ex;
}

const TailBackend& Functional::rmix_weight() const {
    const int ns = n_species();
    double lam = tail_radius_scale_ > 0.0 ? tail_radius_scale_ : (tail_weight_ == TailWeight::kSphere ? 0.5 : 1.0);
    double dbar = 0.0;
    for (int i = 0; i < ns; ++i) dbar += model_->hs_diameter(i);
    dbar /= ns;
    const double R = lam * dbar;
    if (rmix_W_ && rmix_W_R_ == R) return *rmix_W_;
    const auto* g1 = dynamic_cast<const Grid1DPlanar*>(grid_);
    if (!g1) {
        if (!refree_spectral_) throw std::logic_error("cdft::Functional: the refree mixture weight needs a 1D planar grid or "
                                                      "Backends::refree_spectral");
        // the normalised sphere, 3 (sin x - x cos x) / x^3 at x = k R
        const RefreeSpectral& rs = *refree_spectral_;
        std::vector<double> sp(rs.classes);
        for (std::size_t c = 0; c < rs.classes; ++c) {
            const double x = rs.class_k[c] * R;
            sp[c] = x < 1e-4 ? 1.0 - x * x / 10.0 : 3.0 * (std::sin(x) - x * std::cos(x)) / (x * x * x);
        }
        auto t = rs.diagonal(ns, {sp}, R);
        rmix_W_ = std::move(t[0]);
        rmix_W_R_ = R;
        return *rmix_W_;
    }
    const double h = g1->dz();
    const int half = static_cast<int>(std::ceil(R / h - 0.5)) + 1;
    const std::size_t w = static_cast<std::size_t>(2 * half + 1), nsz = static_cast<std::size_t>(ns);
    // the planar projection of the normalised sphere, w(z) = 3 (R^2 - z^2) / (4 R^3), integrated over each cell
    auto P = [&](double z) {
        z = std::max(-R, std::min(R, z));
        return 0.75 / (R * R * R) * (R * R * z - z * z * z / 3.0);
    };
    std::vector<double> st(w);
    double tot = 0.0;
    for (int d = -half; d <= half; ++d) {
        st[static_cast<std::size_t>(d + half)] = P((d + 0.5) * h) - P((d - 0.5) * h);
        tot += st[static_cast<std::size_t>(d + half)];
    }
    std::vector<double> K(nsz * nsz * w, 0.0), mom(nsz * nsz, 0.0);
    for (std::size_t i = 0; i < nsz; ++i) {
        for (std::size_t d = 0; d < w; ++d) K[(i * nsz + i) * w + d] = st[d] / tot;
        mom[i * nsz + i] = 1.0;
    }
    rmix_W_ = std::make_unique<TailConvolution>(*g1, ns, R, half, std::move(K), std::move(mom));
    rmix_W_R_ = R;
    return *rmix_W_;
}

void Functional::setup_refree_mixture() {
    // ENGINE_REFREE_DESIGN.md §5c.  The constant-weight tables (the exterior beta u, lambda = 1) keep wdaexact's form;
    // the core tables go onto a common scalar basis with a compatible projection (RefreeMixture).
    const int ns = n_species();
    const std::size_t T = wda_tables_.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    if (!sep_weights_ || T == 0 || sep_weights_->size() != T)
        throw std::invalid_argument("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet needs the model's fixed tables and one "
                                    "closed-form weight per table");
    const auto* g1 = dynamic_cast<const Grid1DPlanar*>(grid_);
    const RefreeSpectral* rs = g1 ? nullptr : refree_spectral_.get();
    if (!g1 && !rs) throw std::invalid_argument("cdft::Functional: the refree mixture path needs a 1D planar grid or "
                                                "Backends::refree_spectral");
    wda_mom_.resize(T * ns2);
    for (std::size_t t = 0; t < T; ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                wda_mom_[t * ns2 + static_cast<std::size_t>(i * ns + j)] = wda_tables_[t]->moment(i, j);
    // constant weights: equal at two compositions and with zero gradient at both
    std::vector<double> r1(nsz), r2(nsz), l1(T), l2(T), d1(T * nsz), d2(T * nsz);
    for (std::size_t a = 0; a < nsz; ++a) { r1[a] = 0.11 + 0.07 * a; r2[a] = 0.29 - 0.05 * a; }
    sep_weights_->eval(r1.data(), l1.data(), d1.data(), nullptr);
    sep_weights_->eval(r2.data(), l2.data(), d2.data(), nullptr);
    std::vector<std::vector<double>> stencils;
    std::vector<std::size_t> core;
    int half = -1;
    double rc = 0.0;
    rmix_const_.clear();
    rmix_const_lam_.clear();
    for (std::size_t t = 0; t < T; ++t) {
        bool flat = std::fabs(l1[t] - l2[t]) <= 1e-14 * std::max(1.0, std::fabs(l1[t]));
        for (std::size_t a = 0; a < nsz && flat; ++a) flat = d1[t * nsz + a] == 0.0 && d2[t * nsz + a] == 0.0;
        if (flat) {
            rmix_const_.push_back(t);
            rmix_const_lam_.push_back(l1[t]);
            continue;
        }
        if (rs) {
            std::vector<double> row;
            if (!rs->rows(*wda_tables_[t], row) || row.size() != ns2 * rs->classes)
                throw std::invalid_argument("cdft::Functional: the refree mixture path needs the 3D tables' class spectra");
            rc = std::max(rc, wda_tables_[t]->r_cut());
            stencils.push_back(std::move(row));
            core.push_back(t);
            continue;
        }
        const auto* tc = dynamic_cast<const TailConvolution*>(wda_tables_[t].get());
        if (!tc) throw std::invalid_argument("cdft::Functional: the refree mixture path needs 1D stencil tables");
        if (half < 0) half = tc->half_width();
        if (tc->half_width() != half) throw std::invalid_argument("cdft::Functional: core tables of unequal width");
        rc = std::max(rc, tc->r_cut());
        const std::size_t w = static_cast<std::size_t>(2 * half + 1);
        std::vector<double> K(ns2 * w);
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                for (int d = -half; d <= half; ++d)
                    K[static_cast<std::size_t>(i * ns + j) * w + static_cast<std::size_t>(d + half)] = tc->kernel(i, j, d);
        stencils.push_back(std::move(K));
        core.push_back(t);
    }
    if (core.empty()) throw std::invalid_argument("cdft::Functional: no density-dependent core table");
    RefreeRegion reg;
    reg.hi = refree_region_hi_;
    reg.total = refree_region_total_;
    if (reg.hi.empty()) {
        std::vector<double> lo(nsz), hi(nsz);
        if (!model_->tail_table_box(lo.data(), hi.data()))
            throw std::invalid_argument("cdft::Functional: the refree mixture path needs a fit region (Backends::"
                                        "refree_region_hi) when the model has no table box");
        reg.hi = hi;
    }
    rmix_V_.clear();
    if (rs) {
        std::vector<double> hv(rs->classes, 0.0);
        hv[rs->k0_class] = 1.0;
        rmix_ = std::make_unique<RefreeMixture>(stencils, rs->classes, rs->counts, hv, core, *sep_weights_, ns, reg);
        std::vector<std::vector<double>> V;
        for (std::size_t c = 0; c < rmix_->rank(); ++c) V.push_back(rmix_->stencil(c));
        rmix_V_ = rs->diagonal(ns, V, rc);
        return;
    }
    rmix_ = std::make_unique<RefreeMixture>(stencils, half, core, *sep_weights_, ns, reg);
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    for (std::size_t c = 0; c < rmix_->rank(); ++c) {
        std::vector<double> K(ns2 * w, 0.0), mom(ns2, 0.0);
        for (int i = 0; i < ns; ++i) {
            for (std::size_t d = 0; d < w; ++d) K[static_cast<std::size_t>(i * ns + i) * w + d] = rmix_->stencil(c)[d];
            mom[static_cast<std::size_t>(i * ns + i)] = rmix_->h(c);
        }
        rmix_V_.push_back(std::make_unique<TailConvolution>(*g1, ns, rc, half, std::move(K), std::move(mom)));
    }
}

namespace {
/// One channel's state at a cell: L, dL[k ns + j] = d_k L_j, G = dL + dL^T, dG[(k ns + i) ns + j] = d_k G_ij,
/// d2G[((k ns + l) ns + i) ns + j] = d_k d_l G_ij (H v only), and its h: scalar (hs) or a matrix (hm, ns^2).
struct RfChannel {
    std::vector<double> L, dL, G, dG, d2G, hm;
    double hs = 0.0;
    bool matrix_h = false;
};
void rf_from_poly(int ns, const double* L, const double* dL, const double* d2L, const double* d3L, RfChannel& c) {
    const std::size_t n = static_cast<std::size_t>(ns);
    c.L.assign(L, L + n);
    c.dL.assign(dL, dL + n * n);
    c.G.assign(n * n, 0.0);
    c.dG.assign(n * n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) c.G[i * n + j] = dL[i * n + j] + dL[j * n + i];
    if (d2L)
        for (std::size_t k = 0; k < n; ++k)
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    c.dG[(k * n + i) * n + j] = d2L[(k * n + i) * n + j] + d2L[(k * n + j) * n + i];
    if (d3L) {
        c.d2G.assign(n * n * n * n, 0.0);
        for (std::size_t k = 0; k < n; ++k)
            for (std::size_t l = 0; l < n; ++l)
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j)
                        c.d2G[((k * n + l) * n + i) * n + j] = d3L[((k * n + l) * n + i) * n + j] + d3L[((k * n + l) * n + j) * n + i];
    }
}
}  // namespace

namespace {
/// The channels of the refree mixture path at one composition s (ENGINE_REFREE_DESIGN.md §5c): core c (poly L_c,
/// scalar h_c), constant-weight tables q (L = lam_q/2 s, G = lam_q I, matrix h = m_q), and the route channel
/// L_S = 1/2 grad f_E - Sum_q lam_q/2 m_q s - Sum_c h_c L_c (scalar h = 1).  With `hess`, d2G is filled from the
/// polynomials' third derivatives; the route channel's fourth-derivative part of f_E is added by the caller.
void rf_channels(const RefreeMixture& rm, const std::vector<double>& lamq, const std::vector<const double*>& mq, int ns,
                 const double* s, const double* gf, const double* hf, const double* tf, bool hess,
                 std::vector<RfChannel>& ch) {
    const std::size_t n = static_cast<std::size_t>(ns), r = rm.rank(), Q = lamq.size();
    ch.resize(r + Q + 1);
    std::vector<double> L(n), dL(n * n), d2L(n * n * n), d3L(hess ? n * n * n * n : 0);
    std::vector<double> LS(n), dLS(n * n), d2LS(n * n * n), d3LS(hess ? n * n * n * n : 0, 0.0);
    for (std::size_t a = 0; a < n; ++a) LS[a] = 0.5 * gf[a];
    for (std::size_t q = 0; q < n * n; ++q) dLS[q] = 0.5 * hf[q];
    for (std::size_t q = 0; q < n * n * n; ++q) d2LS[q] = 0.5 * tf[q];
    // one basis evaluation for every channel on the same basis (bit-identical to per-channel eval; perf_kwda)
    thread_local RefreeMonomials M;
    bool shared = r > 0;
    for (std::size_t c = 1; c < r && shared; ++c) shared = rm.L(c).same_basis(rm.L(0));
    if (shared) rm.L(0).monomials(s, true, true, hess, M);
    for (std::size_t c = 0; c < r; ++c) {
        if (shared) rm.L(c).accumulate(M, L.data(), dL.data(), d2L.data(), hess ? d3L.data() : nullptr);
        else rm.L(c).eval(s, L.data(), dL.data(), d2L.data(), hess ? d3L.data() : nullptr);
        rf_from_poly(ns, L.data(), dL.data(), d2L.data(), hess ? d3L.data() : nullptr, ch[c]);
        ch[c].hs = rm.h(c);
        ch[c].matrix_h = false;
        for (std::size_t a = 0; a < n; ++a) LS[a] -= rm.h(c) * L[a];
        for (std::size_t q = 0; q < n * n; ++q) dLS[q] -= rm.h(c) * dL[q];
        for (std::size_t q = 0; q < n * n * n; ++q) d2LS[q] -= rm.h(c) * d2L[q];
        if (hess) for (std::size_t q = 0; q < d3L.size(); ++q) d3LS[q] -= rm.h(c) * d3L[q];
    }
    for (std::size_t q = 0; q < Q; ++q) {
        RfChannel& e = ch[r + q];
        const double lm = lamq[q];
        e.L.assign(n, 0.0); e.dL.assign(n * n, 0.0); e.G.assign(n * n, 0.0); e.dG.assign(n * n * n, 0.0);
        e.d2G.clear();
        if (hess) e.d2G.assign(n * n * n * n, 0.0);
        for (std::size_t a = 0; a < n; ++a) {
            e.L[a] = 0.5 * lm * s[a];
            e.dL[a * n + a] = 0.5 * lm;
            e.G[a * n + a] = lm;
        }
        e.matrix_h = true;
        e.hm.assign(mq[q], mq[q] + n * n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) {
                LS[j] -= 0.5 * lm * mq[q][j * n + i] * s[i];
                dLS[i * n + j] -= 0.5 * lm * mq[q][j * n + i];   // d_i (m s)_j = m_ji
            }
    }
    rf_from_poly(ns, LS.data(), dLS.data(), d2LS.data(), hess ? d3LS.data() : nullptr, ch[r + Q]);
    ch[r + Q].hs = 1.0;
    ch[r + Q].matrix_h = false;
}

/// (h^T x)_k: the channel's u = n - h s, so d u_j / d s_k = -h_jk
inline double rf_hT(const RfChannel& c, const double* x, std::size_t k, std::size_t n) {
    if (!c.matrix_h) return c.hs * x[k];
    double v = 0.0;
    for (std::size_t j = 0; j < n; ++j) v += c.hm[j * n + k] * x[j];
    return v;
}

/// u = n - h s for one channel at one cell
inline void rf_u(const RfChannel& C, const std::vector<Field>& nf, std::size_t c, const Geometry& g, int k,
                 const std::vector<double>& sk, std::vector<double>& u) {
    const std::size_t n = sk.size();
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t q = g.index(k, static_cast<int>(j));
        double hs = 0.0;
        if (C.matrix_h) for (std::size_t i = 0; i < n; ++i) hs += C.hm[j * n + i] * sk[i];
        else hs = C.hs * sk[j];
        u[j] = nf[c][q] - hs;
    }
}
}  // namespace

void Functional::refree_mix_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const {
    const int nc = grid_->n(), ns = n_species();
    const std::size_t n = static_cast<std::size_t>(ns), r = rmix_->rank(), Q = rmix_const_.size(), NC = r + Q + 1;
    Field s = grid_->make_field(ns, 0.0);
    const TailBackend& W = rmix_weight();
    W.convolve(rho, b, s);
    record_rhobar_peaks(s);
    // non-local fields: n_c = V_c * rho (diagonal), n_q = T_q * rho (matrix), n_S = S * rho
    std::vector<Field> nf(NC), Bf(NC);
    for (std::size_t c = 0; c < r; ++c) {
        nf[c].assign(rho.size(), 0.0);
        rmix_V_[c]->convolve(rho, b, nf[c]);
    }
    for (std::size_t q = 0; q < Q; ++q) {
        nf[r + q].assign(rho.size(), 0.0);
        wda_tables_[rmix_const_[q]]->convolve(rho, b, nf[r + q]);
    }
    refree_conv(rho, b, nf[r + Q]);
    for (std::size_t c = 0; c < NC; ++c) Bf[c] = grid_->make_field(ns, 0.0);
    std::vector<const double*> mq(Q);
    for (std::size_t q = 0; q < Q; ++q) mq[q] = &wda_mom_[rmix_const_[q] * n * n];
    psi.assign(rho.size(), 0.0);
    Field Gs = grid_->make_field(ns, 0.0);
    std::vector<double> sk(n), u0(n), gf(n), hf(n * n), tf(n * n * n), A(n), B0(n), u(n), Bc(n), hB(n);
    std::vector<RfChannel> ch;
    Accum energy;
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) {
            const std::size_t q = grid_->index(k, a);
            sk[static_cast<std::size_t>(a)] = s[q];
            u0[static_cast<std::size_t>(a)] = rho[q] - s[q];
        }
        rmix_excursion_seen_ = std::max(rmix_excursion_seen_, rmix_->excursion(sk.data()));   // recorded, not refused
        const auto fe = model_->beta_f_tail(sk.data());
        if (!fe || !model_->beta_f_tail_grad(sk.data(), gf.data()) || !model_->beta_f_tail_hess(sk.data(), hf.data())
            || !model_->beta_f_tail_third_piece(sk.data(), tf.data()))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet: the model refused f_E or a derivative");
        rf_channels(*rmix_, rmix_const_lam_, mq, ns, sk.data(), gf.data(), hf.data(), tf.data(), false, ch);
        double phi = *fe;
        for (std::size_t a = 0; a < n; ++a) {
            phi += 0.5 * gf[a] * u0[a];
            B0[a] = 0.5 * gf[a];
            A[a] = gf[a];
            hB[a] = 0.0;
            for (std::size_t i = 0; i < n; ++i) A[a] += 0.5 * hf[a * n + i] * u0[i];
        }
        for (std::size_t c = 0; c < NC; ++c) {
            const RfChannel& C = ch[c];
            rf_u(C, nf, c, *grid_, k, sk, u);
            for (std::size_t j = 0; j < n; ++j) {
                double Gu = 0.0, Gu0 = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    Gu += C.G[j * n + i] * u[i];
                    Gu0 += C.G[j * n + i] * u0[i];
                    phi += 0.5 * u0[j] * C.G[j * n + i] * u[i];
                }
                phi += C.L[j] * u[j];
                B0[j] += 0.5 * Gu;
                Bc[j] = C.L[j] + 0.5 * Gu0;
                Bf[c][grid_->index(k, static_cast<int>(j))] = Bc[j];
            }
            for (std::size_t kk = 0; kk < n; ++kk) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    acc += C.dL[kk * n + j] * u[j];
                    for (std::size_t i = 0; i < n; ++i) acc += 0.5 * C.dG[(kk * n + i) * n + j] * u0[i] * u[j];
                }
                A[kk] += acc;
                hB[kk] += rf_hT(C, Bc.data(), kk, n);
            }
        }
        for (std::size_t a = 0; a < n; ++a) {
            const std::size_t q = grid_->index(k, static_cast<int>(a));
            psi[q] += B0[a];
            Gs[q] += A[a] - B0[a] - hB[a];
        }
        energy += phi;
    }
    if (f_tail) *f_tail = energy.total();
    const Boundary ab = adjoint_boundary();
    Field tmp = grid_->make_field(ns, 0.0);
    W.convolve(Gs, ab, tmp);
    for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    for (std::size_t c = 0; c < r; ++c) {
        tmp.assign(psi.size(), 0.0);
        rmix_V_[c]->convolve(Bf[c], ab, tmp);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    }
    for (std::size_t qq = 0; qq < Q; ++qq) {
        tmp.assign(psi.size(), 0.0);
        wda_tables_[rmix_const_[qq]]->convolve(Bf[r + qq], ab, tmp);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    }
    refree_conv(Bf[r + Q], ab, tmp);
    for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
}

void Functional::refree_mix_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    const std::size_t n = static_cast<std::size_t>(ns), r = rmix_->rank(), Q = rmix_const_.size(), NC = r + Q + 1;
    Field s = grid_->make_field(ns, 0.0), ds = grid_->make_field(ns, 0.0);
    const TailBackend& W = rmix_weight();
    W.convolve(rho, boundary_, s);
    W.convolve(v, vb, ds);
    std::vector<Field> nf(NC), dnf(NC), dBf(NC);
    for (std::size_t c = 0; c < r; ++c) {
        nf[c].assign(rho.size(), 0.0);
        dnf[c].assign(rho.size(), 0.0);
        rmix_V_[c]->convolve(rho, boundary_, nf[c]);
        rmix_V_[c]->convolve(v, vb, dnf[c]);
    }
    for (std::size_t q = 0; q < Q; ++q) {
        nf[r + q].assign(rho.size(), 0.0);
        dnf[r + q].assign(rho.size(), 0.0);
        wda_tables_[rmix_const_[q]]->convolve(rho, boundary_, nf[r + q]);
        wda_tables_[rmix_const_[q]]->convolve(v, vb, dnf[r + q]);
    }
    refree_conv(rho, boundary_, nf[r + Q]);
    refree_conv(v, vb, dnf[r + Q]);
    for (std::size_t c = 0; c < NC; ++c) dBf[c] = grid_->make_field(ns, 0.0);
    std::vector<const double*> mq(Q);
    for (std::size_t q = 0; q < Q; ++q) mq[q] = &wda_mom_[rmix_const_[q] * n * n];
    out.assign(v.size(), 0.0);
    Field As = grid_->make_field(ns, 0.0);
    std::vector<double> sk(n), dsk(n), u0(n), du0(n), gf(n), hf(n * n), tf(n * n * n), tp(n * n * n), tm(n * n * n),
                        Qd(n * n * n), sp(n), sm(n), u(n), du(n), dA(n), dB0(n), dBc(n), hdB(n),
                        dGds(n * n), d2Lds(n * n), d2Gds(n * n * n);
    std::vector<RfChannel> ch;
    for (int k = 0; k < nc; ++k) {
        double smax = 1e-3, dmax = 0.0;
        for (int a = 0; a < ns; ++a) {
            const std::size_t q = grid_->index(k, a), aa = static_cast<std::size_t>(a);
            sk[aa] = s[q];
            dsk[aa] = ds[q];
            u0[aa] = rho[q] - s[q];
            du0[aa] = v[q] - ds[q];
            smax = std::max(smax, std::fabs(sk[aa]));
            dmax = std::max(dmax, std::fabs(dsk[aa]));
        }
        rmix_excursion_seen_ = std::max(rmix_excursion_seen_, rmix_->excursion(sk.data()));   // recorded, not refused
        if (!model_->beta_f_tail_grad(sk.data(), gf.data()) || !model_->beta_f_tail_hess(sk.data(), hf.data())
            || !model_->beta_f_tail_third_piece(sk.data(), tf.data()))
            throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet: the model refused a derivative");
        rf_channels(*rmix_, rmix_const_lam_, mq, ns, sk.data(), gf.data(), hf.data(), tf.data(), true, ch);
        // f_E's fourth derivative contracted with ds, Qd[(k n + i) n + j] = Sum_l f_kijl ds_l.  The models give the third
        // only, so f4 comes from central differences of it along each COORDINATE with a step set by s alone (not by v,
        // so the product is linear in v), fully symmetrised over its four indices (so H is symmetric even where the
        // tabulated f_E''' jumps at a knot inside the stencil).
        std::fill(Qd.begin(), Qd.end(), 0.0);
        if (dmax > 0.0) {
            std::vector<double> F4(n * n * n * n, 0.0);
            // the model's own fourth partials on the selected piece (Codex 2026-11-22: a difference of the third
            // straddling an interior Hermite face read 136.306 against the cell's 136.143); else differences
            if (!model_->beta_f_tail_fourth_piece(sk.data(), F4.data())) {
                std::vector<double> lo(n), hi(n);
                const bool box = model_->tail_table_box(lo.data(), hi.data());
                const auto third = [&](const double* x, double* t) {
                    if (!model_->beta_f_tail_third_piece(x, t))
                        throw std::domain_error("cdft::Functional: kModelSmth_ModelAllRho_dSmthSet: the model refused its third partials near s");
                };
                for (std::size_t l = 0; l < n; ++l) {
                    const double eps = 1e-4 * std::max(std::fabs(sk[l]), 1e-3);
                    std::vector<double> d;
                    box_difference(third, sk.data(), n, l, eps, box, lo.data(), hi.data(), tf, d);
                    for (std::size_t q = 0; q < n * n * n; ++q) F4[q * n + l] = d[q];   // [(k i j) l]
                }
            }
            std::vector<double> Fs(F4.size(), 0.0);
            std::size_t ix[4];
            for (std::size_t q = 0; q < F4.size(); ++q) {
                std::size_t t = q;
                for (int d = 3; d >= 0; --d) { ix[d] = t % n; t /= n; }
                std::size_t p[4] = {0, 1, 2, 3};
                double acc = 0.0;
                int cnt = 0;
                do {
                    acc += F4[((ix[p[0]] * n + ix[p[1]]) * n + ix[p[2]]) * n + ix[p[3]]];
                    ++cnt;
                } while (std::next_permutation(p, p + 4));
                Fs[q] = acc / cnt;
            }
            for (std::size_t q = 0; q < n * n * n; ++q)
                for (std::size_t l = 0; l < n; ++l) Qd[q] += Fs[q * n + l] * dsk[l];
        }
        for (std::size_t a = 0; a < n; ++a) {
            dB0[a] = 0.0; dA[a] = 0.0; hdB[a] = 0.0;
            for (std::size_t l = 0; l < n; ++l) {
                dB0[a] += 0.5 * hf[a * n + l] * dsk[l];
                dA[a] += hf[a * n + l] * dsk[l] + 0.5 * hf[a * n + l] * du0[l];
                for (std::size_t i = 0; i < n; ++i) dA[a] += 0.5 * tf[(a * n + i) * n + l] * dsk[l] * u0[i];
            }
        }
        for (std::size_t c = 0; c < NC; ++c) {
            const RfChannel& C = ch[c];
            const bool route = c == NC - 1;
            rf_u(C, nf, c, *grid_, k, sk, u);
            rf_u(C, dnf, c, *grid_, k, dsk, du);
            std::fill(dGds.begin(), dGds.end(), 0.0);
            std::fill(d2Lds.begin(), d2Lds.end(), 0.0);
            std::fill(d2Gds.begin(), d2Gds.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t kk = 0; kk < n; ++kk) dGds[i * n + j] += C.dG[(kk * n + i) * n + j] * dsk[kk];
            // d_k d_l L_j recovered from dG = d(dL + dL^T): X_kl,j = 1/2 (dG_l,kj + dG_k,lj - dG_j,kl)
            for (std::size_t kk = 0; kk < n; ++kk)
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t l = 0; l < n; ++l) {
                        const double X = 0.5 * (C.dG[(l * n + kk) * n + j] + C.dG[(kk * n + l) * n + j]
                                              - C.dG[(j * n + kk) * n + l]);
                        d2Lds[kk * n + j] += X * dsk[l];
                    }
            if (!C.d2G.empty())
                for (std::size_t kk = 0; kk < n; ++kk)
                    for (std::size_t i = 0; i < n; ++i)
                        for (std::size_t j = 0; j < n; ++j)
                            for (std::size_t l = 0; l < n; ++l)
                                d2Gds[(kk * n + i) * n + j] += C.d2G[((kk * n + l) * n + i) * n + j] * dsk[l];
            if (route)   // G_S carries f_E'' (1/2 of it twice), so d2G_S carries f_E'''' contracted along ds
                for (std::size_t q = 0; q < Qd.size(); ++q) d2Gds[q] += Qd[q];
            for (std::size_t j = 0; j < n; ++j) {
                double a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, dLds = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    a1 += dGds[j * n + i] * u[i];
                    a2 += C.G[j * n + i] * du[i];
                    a3 += dGds[j * n + i] * u0[i];
                    a4 += C.G[j * n + i] * du0[i];
                    dLds += C.dL[i * n + j] * dsk[i];
                }
                dB0[j] += 0.5 * (a1 + a2);
                dBc[j] = dLds + 0.5 * (a3 + a4);
                dBf[c][grid_->index(k, static_cast<int>(j))] = dBc[j];
            }
            for (std::size_t kk = 0; kk < n; ++kk) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    acc += d2Lds[kk * n + j] * u[j] + C.dL[kk * n + j] * du[j];
                    for (std::size_t i = 0; i < n; ++i)
                        acc += 0.5 * d2Gds[(kk * n + i) * n + j] * u0[i] * u[j]
                             + 0.5 * C.dG[(kk * n + i) * n + j] * (du0[i] * u[j] + u0[i] * du[j]);
                }
                dA[kk] += acc;
                hdB[kk] += rf_hT(C, dBc.data(), kk, n);
            }
        }
        for (std::size_t a = 0; a < n; ++a) {
            const std::size_t q = grid_->index(k, static_cast<int>(a));
            out[q] += dB0[a];
            As[q] += dA[a] - dB0[a] - hdB[a];
        }
    }
    const Boundary ab = adjoint_boundary();
    Field tmp = grid_->make_field(ns, 0.0);
    W.convolve(As, ab, tmp);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    for (std::size_t c = 0; c < r; ++c) {
        tmp.assign(out.size(), 0.0);
        rmix_V_[c]->convolve(dBf[c], ab, tmp);
        for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    }
    for (std::size_t qq = 0; qq < Q; ++qq) {
        tmp.assign(out.size(), 0.0);
        wda_tables_[rmix_const_[qq]]->convolve(dBf[r + qq], ab, tmp);
        for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    }
    refree_conv(dBf[r + Q], ab, tmp);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
}

void Functional::wda_exact_bulk_kernel(const double* rho, double* f, double* grad, double* H) const {
    // f(rho) = Sum_t F_t(rho) q_t, q_t = rho.m_t.rho -- the RAY integral, so its own derivatives are
    //   d_c f   = Sum_t [dF_t,c q_t + 2 F_t (m_t rho)_c]
    //   d_e d_c f = Sum_t [d2F_t,ce q_t + 2 dF_t,c (m_t rho)_e + 2 dF_t,e (m_t rho)_c + 2 F_t m_t,ce]
    // For ONE species these collapse onto Lambda_t and lambda_t by (s^2 F)' = s Lambda and (s Lambda)' =
    // lambda, i.e. grad f = Sum Lambda_t m_t rho and grad grad f = K0; for a mixture they do not, and it
    // is the Hessian -- not K0 -- that this functional's bulk actually has.
    if (proj_) {
        proj_->eval(rho, f, grad, H);
        return;
    }
    const int ns = n_species();
    const std::size_t T = wda_tables_.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    thread_local std::vector<double> Lam, F, dF, d2F, ms;
    Lam.resize(T);
    F.resize(T);
    dF.resize(T * nsz);
    d2F.resize(T * ns2);
    ms.resize(nsz);
    sep_weights_->ray_integrals(rho, ns, Lam.data(), F.data(), nullptr, dF.data(), nullptr,
                                H ? d2F.data() : nullptr);
    if (f) *f = 0.0;
    for (int a = 0; a < ns; ++a) {
        if (grad) grad[a] = 0.0;
        if (H) for (int b = 0; b < ns; ++b) H[a * ns + b] = 0.0;
    }
    for (std::size_t t = 0; t < T; ++t) {
        double q = 0.0;
        for (int a = 0; a < ns; ++a) {
            double acc = 0.0;
            for (int b = 0; b < ns; ++b) acc += wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + b)] * rho[b];
            ms[static_cast<std::size_t>(a)] = acc;
            q += rho[a] * acc;
        }
        if (f) *f += F[t] * q;
        for (int c = 0; c < ns; ++c) {
            if (grad) grad[c] += dF[t * nsz + static_cast<std::size_t>(c)] * q + 2.0 * F[t] * ms[static_cast<std::size_t>(c)];
            if (H)
                for (int e = 0; e < ns; ++e)
                    H[c * ns + e] += d2F[t * ns2 + static_cast<std::size_t>(c * ns + e)] * q
                                   + 2.0 * dF[t * nsz + static_cast<std::size_t>(c)] * ms[static_cast<std::size_t>(e)]
                                   + 2.0 * dF[t * nsz + static_cast<std::size_t>(e)] * ms[static_cast<std::size_t>(c)]
                                   + 2.0 * F[t] * wda_mom_[t * ns2 + static_cast<std::size_t>(c * ns + e)];
        }
    }
}

void Functional::check_wda_exact() {
    const int ns = n_species();
    const std::size_t T = wda_tables_.size(), ns2 = static_cast<std::size_t>(ns) * ns;
    WdaExactReport& r = wda_exact_;
    r = WdaExactReport{};
    r.applies = true;
    r.tables = T;
    const auto fail = [&](const std::string& what) {
        throw std::invalid_argument("cdft::Functional: kCompressSmth_ModelAllRho_dSmthSet interface check failed -- " + what
                                    + "\n  (" + r.summary() + ")");
    };
    if (!sep_weights_ || T == 0 || sep_weights_->size() != T)
        throw std::invalid_argument(
            "cdft::Functional: kCompressSmth_ModelAllRho_dSmthSet needs the model's fixed tables (Backends::wda_tables) and one "
            "closed-form weight per table (Backends::separable_weights, size() == tables)");
    for (const auto& t : wda_tables_)
        if (!t) throw std::invalid_argument("cdft::Functional: a null kCompressSmth_ModelAllRho_dSmthSet table was supplied");
    // A density-dependent (nonlinear) smoothing s = S[rho] adds exactly one term to the second variation at a
    // uniform state, (dPhi/ds) . D2S[v, v].  dPhi/ds there is grad f - G - Sum_t m_t L_t, which the construction
    // makes vanish IDENTICALLY for one species -- so any normalised density-dependent weight keeps the rung exact.
    // For a mixture it vanishes only in the stationary gauge (checked below, after the bulk is known).

    // X1 -- moments cached in the layout wda_blend_moment uses
    wda_mom_.resize(T * ns2);
    double mscale = 0.0;
    for (std::size_t t = 0; t < T; ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                const double m = wda_tables_[t]->moment(i, j);
                wda_mom_[t * ns2 + static_cast<std::size_t>(i * ns + j)] = m;
                mscale = std::max(mscale, std::fabs(m));
            }
    for (std::size_t t = 0; t < T; ++t)
        for (int i = 0; i < ns; ++i)
            for (int j = i + 1; j < ns; ++j)
                r.symmetry = std::max(r.symmetry,
                                      std::fabs(wda_mom_[t * ns2 + static_cast<std::size_t>(i * ns + j)]
                                                - wda_mom_[t * ns2 + static_cast<std::size_t>(j * ns + i)])
                                          / std::max(mscale, 1e-300));
    if (r.symmetry > 1e-12) fail("X1: a table's moment matrix is not symmetric, so its adjoint is not itself");

    // sample densities around the reservoir
    std::vector<std::vector<double>> samples;
    std::vector<double> rb(static_cast<std::size_t>(ns));
    double tot = 0.0;
    for (int i = 0; i < ns; ++i) tot += (rb[static_cast<std::size_t>(i)] = model_->bulk_density(i));
    if (!(tot > 0.0))
        for (int i = 0; i < ns; ++i) rb[static_cast<std::size_t>(i)] = 0.1 / ns;   // an empty reservoir
    for (const double sc : {0.3, 1.0, 1.7}) {
        std::vector<double> x(rb);
        for (double& v : x) v = std::max(v, 1e-3 * std::max(tot, 0.1)) * sc;
        samples.push_back(x);
        if (ns > 1)
            for (int i = 0; i < ns; ++i)
                for (const double sh : {0.8, 1.2}) {
                    std::vector<double> y(x);
                    y[static_cast<std::size_t>(i)] *= sh;
                    samples.push_back(y);
                }
    }
    r.samples = static_cast<int>(samples.size());

    std::vector<double> lam(T), dl(T * ns), d2l(T * ns2), lp(T), lm(T), dlp(T * ns), dlm(T * ns);
    std::vector<double> Lam(T), F(T), Lam2(T), F2(T);
    // A piecewise provider (ray_breaks non-empty, e.g. LadderRayWeights) is only C1 at its knots: lambda'' jumps there,
    // so a central difference straddling a knot carries an O(h) error instead of O(h^2) -- in lambda' (the average of
    // the two sides) and in lambda itself, which at the EDGE of a cardinal weight's support is a one-sided h^2 term
    // against an exact 0, i.e. 1.0 relative under the |fd| scale (measured at IRMOF-1 point 12, where a sample sits
    // exactly on a ladder node: both are multiples of rho_b).  X2 skips a sample whose stencil (total density +-2e-4
    // relative) holds a knot; the other samples are still compared.  An analytic provider reports no knots, and
    // nothing changes for it.
    std::vector<double> brk;
    const auto knot_near = [&](const std::vector<double>& x) {
        const double rel = 2e-4;
        std::vector<double> y(x);
        for (double& v : y) v *= 1.0 + rel;
        sep_weights_->ray_breaks(y.data(), ns, brk);
        for (double t : brk)
            if (t > (1.0 - rel) / (1.0 + rel)) return true;
        return false;
    };
    // X5c (perf_kwda 2026-11-26): a provider's CLOSED-FORM ray integrals (the FMSA channel weights of a mixture:
    // quadratic-over-quadratic in tau per rate group, integrated by the ideal-gas series) are validated here, on this
    // run's own weights, at the X5b states -- the band edges eta 0.05 .. 0.45 over the composition simplex -- against
    // 48 Gauss nodes through eval, for Lam, F and both derivative orders, on the X5b scale.  Missing 1e-13 switches the
    // closed form off for this run (the bands, or the 24-node rule, are used instead) and says so.  It runs BEFORE the
    // sample loop, so X5 (the hard 1e-12 check of the rule in use) checks whichever rule this leaves on -- a closed
    // form that is wrong in its values is switched off here instead of failing the construction (checks, 2026-11-26).
    if (ns > 1 && sep_weights_->closed_form_ray(ns)) {
        std::vector<double> vpk(static_cast<std::size_t>(ns));
        for (int a = 0; a < ns; ++a) {
            const double d = model_->hs_diameter(a);
            vpk[static_cast<std::size_t>(a)] = M_PI / 6.0 * d * d * d;
        }
        std::vector<std::vector<double>> comps;
        for (int a = 0; a < ns; ++a) {
            std::vector<double> c(static_cast<std::size_t>(ns), 0.0);
            c[static_cast<std::size_t>(a)] = 1.0;
            comps.push_back(c);
            for (int b2 = a + 1; b2 < ns; ++b2)
                for (const double fr : {0.05, 0.25, 0.5, 0.75, 0.95}) {
                    std::vector<double> e(static_cast<std::size_t>(ns), 0.0);
                    e[static_cast<std::size_t>(a)] = fr;
                    e[static_cast<std::size_t>(b2)] = 1.0 - fr;
                    comps.push_back(e);
                }
        }
        comps.push_back(std::vector<double>(static_cast<std::size_t>(ns), 1.0 / ns));
        const std::size_t n1 = T * static_cast<std::size_t>(ns);
        std::vector<double> L1(T), F1(T), dL1(n1), dF1(n1), d2L1(T * ns2), d2F1(T * ns2);
        std::vector<double> L2(T), F2c(T), dL2(n1), dF2(n1), d2L2(T * ns2), d2F2(T * ns2), y(static_cast<std::size_t>(ns));
        double worst = 0.0;
        for (const double edge : {0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45})
            for (const auto& c : comps) {
                double vc = 0.0;
                for (int a = 0; a < ns; ++a) vc += vpk[static_cast<std::size_t>(a)] * c[static_cast<std::size_t>(a)];
                const double rt = edge * (1.0 - 1e-9) / vc;
                for (int a = 0; a < ns; ++a) y[static_cast<std::size_t>(a)] = rt * c[static_cast<std::size_t>(a)];
                sep_weights_->ray_integrals(y.data(), ns, L1.data(), F1.data(), dL1.data(), dF1.data(), d2L1.data(),
                                            d2F1.data());
                wda_exact_ray_integrals(*sep_weights_, ns, y.data(), 48, L2.data(), F2c.data(), dL2.data(), dF2.data(),
                                        d2L2.data(), d2F2.data());
                double sc = 1e-300, e = 0.0;
                for (std::size_t t = 0; t < T; ++t) {
                    sc = std::max(sc, std::fabs(L2[t]) + std::fabs(F2c[t]));
                    e = std::max({e, std::fabs(L1[t] - L2[t]), std::fabs(F1[t] - F2c[t])});
                }
                for (std::size_t q = 0; q < n1; ++q)
                    e = std::max({e, rt * std::fabs(dL1[q] - dL2[q]), rt * std::fabs(dF1[q] - dF2[q])});
                for (std::size_t q = 0; q < T * ns2; ++q)
                    e = std::max({e, rt * rt * std::fabs(d2L1[q] - d2L2[q]), rt * rt * std::fabs(d2F1[q] - d2F2[q])});
                worst = std::max(worst, e / sc);
            }
        r.ray_closed_error = worst;
        if (worst > 1e-13) {
            sep_weights_->set_closed_form_ray(false);
            r.ray_closed_rejected = true;
        } else {
            r.ray_closed = true;
        }
    }
    for (auto x : samples) {
        double stot = 0.0;
        for (double v : x) stot += v;
        const bool skip_fd = knot_near(x);
        sep_weights_->eval(x.data(), lam.data(), dl.data(), d2l.data());
        // X2: the jets against central differences of the provider's own values
        for (int c = 0; c < ns && !skip_fd; ++c) {
            const double xc = x[static_cast<std::size_t>(c)], h = 1e-4 * xc;
            x[static_cast<std::size_t>(c)] = xc + h;
            sep_weights_->eval(x.data(), lp.data(), dlp.data(), nullptr);
            x[static_cast<std::size_t>(c)] = xc - h;
            sep_weights_->eval(x.data(), lm.data(), dlm.data(), nullptr);
            x[static_cast<std::size_t>(c)] = xc;
            for (std::size_t t = 0; t < T; ++t) {
                const double fd = (lp[t] - lm[t]) / (2 * h);
                const double scale = std::fabs(fd) + std::fabs(lam[t]) / stot + 1e-300;
                r.derivative = std::max(r.derivative, std::fabs(dl[t * ns + c] - fd) / scale);
                for (int a = 0; a < ns; ++a) {
                    const double fd2 = (dlp[t * ns + a] - dlm[t * ns + a]) / (2 * h);
                    const double sc2 = std::fabs(fd2) + std::fabs(dl[t * ns + a]) / stot
                                     + std::fabs(lam[t]) / (stot * stot) + 1e-300;
                    r.derivative = std::max(r.derivative,
                                            std::fabs(d2l[(t * ns + a) * ns + c] - fd2) / sc2);
                }
            }
        }
        if (ns > 1) {
            // X3: d_c K0_ab - d_b K0_ac
            double worst = 0.0, scale = 0.0;
            for (int a = 0; a < ns; ++a)
                for (int b = 0; b < ns; ++b)
                    for (int c = 0; c < ns; ++c) {
                        double dcab = 0.0, dbac = 0.0;
                        for (std::size_t t = 0; t < T; ++t) {
                            dcab += dl[t * ns + c] * wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + b)];
                            dbac += dl[t * ns + b] * wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)];
                        }
                        worst = std::max(worst, std::fabs(dcab - dbac));
                        scale = std::max(scale, std::fabs(dcab));
                    }
            r.compressibility = std::max(r.compressibility, worst / std::max(scale, 1e-300));
            // X4: every weight constant
            for (std::size_t t = 0; t < T; ++t)
                for (int c = 0; c < ns; ++c)
                    r.construction = std::max(r.construction, std::fabs(dl[t * ns + c]) * stot
                                                                  / (std::fabs(lam[t]) + 1e-300));
        }
        // X5: the rule in use against twice the nodes, and (one species) the derivative identities
        sep_weights_->ray_integrals(x.data(), ns, Lam.data(), F.data());
        wda_exact_ray_integrals(*sep_weights_, ns, x.data(), 48, Lam2.data(), F2.data());
        // relative to the LARGEST table's integrals: a compressed basis mixes the exact weights with
        // cancelling coefficients, and a per-table scale then reads rounding as rule error
        double rsc = 1e-300;
        for (std::size_t t = 0; t < T; ++t) rsc = std::max(rsc, std::fabs(Lam2[t]) + std::fabs(F2[t]));
        for (std::size_t t = 0; t < T; ++t)
            r.ray_rule = std::max(r.ray_rule, std::max(std::fabs(Lam[t] - Lam2[t]), std::fabs(F[t] - F2[t])) / rsc);
        if (ns == 1 && !skip_fd) {
            // d/ds (s Lambda_t) = lambda_t and f'' = K0, by five-point differences (truncation h^4); skipped next to a
            // knot of a piecewise provider for the reason X2 is (see knot_near)
            const double x0 = x[0], h = 1e-3 * x0;
            std::vector<std::vector<double>> Ls(5, std::vector<double>(T)), Fs(5, std::vector<double>(T));
            double fv[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, xs[5];
            for (int p = 0; p < 5; ++p) {
                xs[p] = x0 + (p - 2) * h;
                sep_weights_->ray_integrals(&xs[p], 1, Ls[p].data(), Fs[p].data());
                for (std::size_t t = 0; t < T; ++t) fv[p] += Fs[p][t] * xs[p] * xs[p] * wda_mom_[t];
            }
            double K0 = 0.0;
            // relative to the LARGEST weight, as ray_rule is: a cardinal (local-support) weight is exactly 0 away from
            // its nodes, and a per-table scale then divides a 1e-12 difference by 1e-300 (seen: 2e291)
            double lsc = 1e-300;
            for (std::size_t t = 0; t < T; ++t) lsc = std::max(lsc, std::fabs(lam[t]));
            for (std::size_t t = 0; t < T; ++t) {
                const auto P = [&](int p) { return xs[p] * Ls[p][t]; };
                const double d = (8.0 * (P(3) - P(1)) - (P(4) - P(0))) / (12.0 * h);
                r.ray_identity = std::max(r.ray_identity, std::fabs(d - lam[t]) / lsc);
                K0 += lam[t] * wda_mom_[t];
            }
            const double d2 = (-fv[4] + 16.0 * fv[3] - 30.0 * fv[2] + 16.0 * fv[1] - fv[0]) / (12.0 * h * h);
            r.ray_identity = std::max(r.ray_identity,
                                      std::fabs(d2 - K0) / (std::fabs(K0) + std::fabs(fv[2]) / (x0 * x0) + 1e-300));
        }
    }
    if (r.derivative > 1e-5)
        fail("X2: the weights' derivatives are not those of the weights they evaluate");
    if (r.ray_rule > 1e-12 || r.ray_identity > 1e-6)
        fail("X5: the ray integrals do not integrate the weights (against 48 Gauss nodes, or "
             "d/ds (s Lambda_t) != lambda_t, f'' != K0)");
    // X5b (perf_kwda): a mixture's per-cell ray integrals take 72 % of kWDA's instructions at 24 Gauss nodes, but the
    // integrand is rational in tau with its poles beyond 1/eta, so a dilute cell needs far fewer (measured for the
    // IRMOF-1 binary: research/cDFT_WDA_weight/data/perf_kwda/ray_nodes.txt).  The node count is chosen per cell from
    // its packing band, and every band is validated HERE, on this run's own weights, at its upper edge (the worst point
    // of the band) over the composition simplex, against 48 nodes, for Lam, F and both derivative orders (scaled by
    // the total density to its power, so they read like the values).  A band that misses 1e-13 keeps 24 nodes.  A
    // piecewise provider (ray_breaks, e.g. LadderRayWeights, exact with its own rule) is left alone.
    ray_bands_ = RayNodeBands{};
    if (ray_bands_opt_ && ns > 1 && !dynamic_cast<const LadderRayWeights*>(sep_weights_.get())) {
        RayNodeBands rb_{};
        rb_.v.resize(static_cast<std::size_t>(ns));
        for (int a = 0; a < ns; ++a) {
            const double d = model_->hs_diameter(a);
            rb_.v[static_cast<std::size_t>(a)] = M_PI / 6.0 * d * d * d;
        }
        // compositions: the corners, the edge points at 5 / 25 / 50 %, and the centre
        std::vector<std::vector<double>> comps;
        for (int a = 0; a < ns; ++a) {
            std::vector<double> c(static_cast<std::size_t>(ns), 0.0);
            c[static_cast<std::size_t>(a)] = 1.0;
            comps.push_back(c);
            for (int b2 = a + 1; b2 < ns; ++b2)
                for (const double f : {0.05, 0.25, 0.5, 0.75, 0.95}) {
                    std::vector<double> e(static_cast<std::size_t>(ns), 0.0);
                    e[static_cast<std::size_t>(a)] = f;
                    e[static_cast<std::size_t>(b2)] = 1.0 - f;
                    comps.push_back(e);
                }
        }
        comps.push_back(std::vector<double>(static_cast<std::size_t>(ns), 1.0 / ns));
        const std::size_t n1 = T * static_cast<std::size_t>(ns);
        std::vector<double> L1(T), F1(T), dL1(n1), dF1(n1), d2L1(T * ns2), d2F1(T * ns2);
        std::vector<double> L2(T), F2b(T), dL2(n1), dF2(n1), d2L2(T * ns2), d2F2(T * ns2), y(static_cast<std::size_t>(ns));
        bool breaks = false;
        for (int k = 0; k < RayNodeBands::kBands; ++k) {
            double worst = 0.0;
            for (const auto& c : comps) {
                double vc = 0.0;
                for (int a = 0; a < ns; ++a) vc += rb_.v[static_cast<std::size_t>(a)] * c[static_cast<std::size_t>(a)];
                const double rt = rb_.cut[k] * (1.0 - 1e-9) / vc;   // the band's upper edge
                for (int a = 0; a < ns; ++a) y[static_cast<std::size_t>(a)] = rt * c[static_cast<std::size_t>(a)];
                sep_weights_->ray_breaks(y.data(), ns, brk);
                if (!brk.empty()) { breaks = true; break; }
                wda_exact_ray_integrals(*sep_weights_, ns, y.data(), rb_.n[k], L1.data(), F1.data(), dL1.data(),
                                        dF1.data(), d2L1.data(), d2F1.data());
                wda_exact_ray_integrals(*sep_weights_, ns, y.data(), 48, L2.data(), F2b.data(), dL2.data(), dF2.data(),
                                        d2L2.data(), d2F2.data());
                double sc = 1e-300, e = 0.0;
                for (std::size_t t = 0; t < T; ++t) {
                    sc = std::max(sc, std::fabs(L2[t]) + std::fabs(F2b[t]));
                    e = std::max({e, std::fabs(L1[t] - L2[t]), std::fabs(F1[t] - F2b[t])});
                }
                for (std::size_t q = 0; q < n1; ++q)
                    e = std::max({e, rt * std::fabs(dL1[q] - dL2[q]), rt * std::fabs(dF1[q] - dF2[q])});
                for (std::size_t q = 0; q < T * ns2; ++q)
                    e = std::max({e, rt * rt * std::fabs(d2L1[q] - d2L2[q]), rt * rt * std::fabs(d2F1[q] - d2F2[q])});
                worst = std::max(worst, e / sc);
            }
            if (breaks) break;
            if (worst > 1e-13) rb_.n[k] = 24;   // this band keeps the old rule
            else r.ray_band_error = std::max(r.ray_band_error, worst);
        }
        if (!breaks) {
            rb_.on = true;
            ray_bands_ = rb_;
            r.ray_bands = true;
            for (int k = 0; k < RayNodeBands::kBands; ++k) {
                r.ray_band_cut[k] = rb_.cut[k];
                r.ray_band_nodes[k] = rb_.n[k];
            }
        }
    }
    // X3 before X4: X3 is about the MODEL (no functional of any form escapes it), X4 about this
    // construction.  In RAY mode both are reported instead: the ray integral is a chosen integration
    // path, which always exists, and the two numbers are what the composition channel then costs.
    if (ns > 1 && wda_exact_ray_) {
        r.ray_mode = true;
        // ⚠ DELIBERATELY THE EVALUATOR QUESTION, NOT THE NATURE QUESTION, and that is a
        //   CONSERVATIVE CHOICE rather than the right one.  On the nature question kStretched
        //   would answer "no" and skip the third-derivative demand below -- which is probably
        //   correct, and is a RELAXATION: a run that fails today would start succeeding.  It
        //   would take effect only for a MIXTURE in ray mode with a stretched weight, a corner
        //   with no baseline behind it, so it stays on the old path until one exists.  Relaxing
        //   it is a separate step; the measurement it needs is named in NAMING.md section 9.
        if (weight_uses_smooth_state() || stationary_opt_) {
            // the stationary gauge on the ray bulk: its Hessian carries f''' of the ray free energy, i.e. the weights'
            // THIRD derivatives -- the provider must give them, and they must be the derivatives of its own d2lam
            std::vector<double> l3(T), d3(T * ns2 * static_cast<std::size_t>(ns));
            if (!sep_weights_->eval3(rb.data(), l3.data(), nullptr, nullptr, d3.data()))
                fail("the stationary gauge on a MIXTURE's ray bulk (needed by a density-dependent weight) needs the "
                     "weights' THIRD derivatives, SeparableWeights::eval3, which this provider does not give");
            std::vector<double> d2p(T * ns2), d2m(T * ns2), lp3(T), lm3(T);
            for (auto x : samples) {
                double stot = 0.0;
                for (double vv : x) stot += vv;
                std::vector<double> l0(T), dl0(T * static_cast<std::size_t>(ns)), d2l0(T * ns2);
                sep_weights_->eval3(x.data(), l0.data(), dl0.data(), d2l0.data(), d3.data());
                for (int c = 0; c < ns; ++c) {
                    const double xc = x[static_cast<std::size_t>(c)], h = 1e-4 * xc;
                    x[static_cast<std::size_t>(c)] = xc + h;
                    sep_weights_->eval(x.data(), lp3.data(), nullptr, d2p.data());
                    x[static_cast<std::size_t>(c)] = xc - h;
                    sep_weights_->eval(x.data(), lm3.data(), nullptr, d2m.data());
                    x[static_cast<std::size_t>(c)] = xc;
                    for (std::size_t t = 0; t < T; ++t)
                        for (std::size_t q = 0; q < ns2; ++q) {
                            const double fd = (d2p[t * ns2 + q] - d2m[t * ns2 + q]) / (2 * h);
                            const double sc = std::fabs(fd) + std::fabs(d2l0[t * ns2 + q]) / stot
                                            + std::fabs(dl0[t * static_cast<std::size_t>(ns)]) / (stot * stot)
                                            + std::fabs(l0[t]) / (stot * stot * stot) + 1e-300;
                            r.derivative3 = std::max(r.derivative3,
                                                     std::fabs(d3[(t * ns2 + q) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(c)] - fd) / sc);
                        }
                }
            }
            if (r.derivative3 > 1e-5)
                fail("X2 (third order): the weights' third derivatives are not those of their own second derivatives");
            stationary_g_ = true;
        }
    } else if (ns > 1 && (n0min_opts_.on || s0_opts_.on)) {
        // the projection bulks: the ray construction with f replaced by the least-squares Hessian projection,
        // plain (N0-minimised) or with one S(0) scalar held exact (S_cc or S_NN)
        if (s0_opts_.on && ns != 2)
            fail("Backends::wda_exact_s0 is for BINARIES: with more species the composition block of S(0) is "
                 "ns(ns-1)/2 conditions on one scalar f, over-determined like N0 itself");
        r.n0min_mode = n0min_opts_.on;
        r.s0_mode = s0_opts_.on;
        r.s0_snn = s0_opts_.quantity == HessianProjection::S0Quantity::kSnn;
        r.s0_spinodal = s0_opts_.quantity == HessianProjection::S0Quantity::kSpinodal;
        std::vector<double> diam(static_cast<std::size_t>(ns));
        for (int i = 0; i < ns; ++i) diam[static_cast<std::size_t>(i)] = model_->hs_diameter(i);
        std::vector<double> lam_fit(T);
        const HessianProjection::Target K0_of = [&](const double* rho, double* K0) {
            sep_weights_->eval(rho, lam_fit.data(), nullptr, nullptr);
            std::fill(K0, K0 + ns2, 0.0);
            for (std::size_t t = 0; t < T; ++t)
                for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam_fit[t] * wda_mom_[t * ns2 + q];
        };
        if (s0_opts_.on) {
            HessianProjection::S0Constraint c;
            c.background = [this](const double* rho, double* B) { bulk_hessian_hard_spheres(rho, B); };
            c.quantity = s0_opts_.quantity;
            c.residual = s0_opts_.residual;
            c.locus_rays = s0_opts_.locus_rays;
            c.locus_steps = s0_opts_.locus_steps;
            c.weight = s0_opts_.weight;
            proj_ = std::make_unique<HessianProjection>(diam, s0_opts_.fit, K0_of, &c);
            const auto& sr = proj_->s0_report();
            r.s0_weight = sr.weight;
            r.s0_relative = sr.relative;
            r.s0_locus_points = sr.locus_points;
            r.s0_iterations = sr.iterations;
            r.s0_last_step = sr.last_step;
            r.s0_last_decrease = sr.last_decrease;
            r.s0_converged = sr.converged;
            r.s0_residual_max = sr.residual_max;
            r.s0_stable_points = sr.stable_points;
            r.s0_rel_median = sr.rel_median;
            r.s0_rel_max = sr.rel_max;
        } else {
            proj_ = std::make_unique<HessianProjection>(diam, n0min_opts_.fit, K0_of);
        }
        r.proj_degree = proj_->degree();
        r.proj_basis = proj_->basis_size();
        r.proj_points = proj_->fit_points();
        r.proj_eta_max = proj_->eta_max();
        r.proj_fit_residual = proj_->fit_residual();
        // Conservative for the same reason as the third-derivative demand above.
        if (stationary_opt_ || weight_uses_smooth_state()) stationary_g_ = true;
    } else if (ns == 1 && (n0min_opts_.on || s0_opts_.on)) {
        fail(std::string(s0_opts_.on ? "Backends::wda_exact_s0 is for BINARIES" : "Backends::wda_exact_n0min is for MIXTURES")
             + ": one species' K0 is always a Hessian, and the exact bulk is already the minimum");
    } else {
        if (ns > 1 && r.compressibility > 1e-9)
            fail("X3: d_c K0_ab != d_b K0_ac -- the model's k = 0 kernel is not the Hessian of any free energy, "
                 "so NO density functional reproduces its c^(2) at every composition (f'' = K0 has no solution; "
                 "FMSA mixtures violate it by 4-51 %, research/wda_exact_mixture/MIXTURE_EXACT_WDA.md). "
                 "Backends::wda_exact_ray runs the RAY approximation instead, exact in the dilation channel "
                 "and wrong in the composition channel by this much; Backends::wda_exact_n0min takes the bulk "
                 "with the smallest k = 0 error instead (research/wda_exact_mixture/MIXTURE_WDA_VERSIONS.md)");
        if (ns > 1 && r.construction > 1e-12)
            fail("X4: a weight lambda_t depends on the density, and for a mixture the linear coefficients "
                 "L_t = 1/2 Lambda_t s are then not potentials of 1/2 lambda_t I -- the construction is exact for "
                 "one species or for constant weights only.  Backends::wda_exact_ray (or wda_exact_n0min) runs "
                 "it anyway, as an approximation");
    }
    if (stationary_opt_ && !stationary_g_)
        fail("Backends::wda_exact_stationary_gauge applies to a MIXTURE with a ray, N0-minimised or S_cc(0) bulk; for "
             "one species the construction is already stationary");
    r.stationary_gauge = stationary_g_;
    // ⚠ REPORTS THE WEIGHT'S NATURE, so it takes the density-dependence question.  For
    // kStretched this used to report `true`, which was simply false: a fixed shape convolved
    // with rho is linear in rho whatever computes it.
    r.nonlinear_weight = weight_is_density_dependent();
    // dPhi/ds at the reservoir in the ray gauge, |grad f - Sum_t Lambda_t m_t rho| / |grad f| -- what a
    // density-dependent weight would multiply without the stationary gauge (0 for one species)
    {
        std::vector<double> gf(static_cast<std::size_t>(ns)), LamR(T), FR(T);
        wda_exact_bulk_kernel(rb.data(), nullptr, gf.data(), nullptr);
        sep_weights_->ray_integrals(rb.data(), ns, LamR.data(), FR.data());
        double num = 0.0, den = 0.0;
        for (int a = 0; a < ns; ++a) {
            double c = gf[static_cast<std::size_t>(a)];
            for (std::size_t t = 0; t < T; ++t)
                for (int b2 = 0; b2 < ns; ++b2)
                    c -= LamR[t] * wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + b2)] * rb[static_cast<std::size_t>(b2)];
            num += c * c;
            den += gf[static_cast<std::size_t>(a)] * gf[static_cast<std::size_t>(a)];
        }
        r.ray_gauge_stationarity = std::sqrt(num) / std::max(std::sqrt(den), 1e-300);
    }
    // the k = 0 error term at the reservoir, whichever bulk is running (one species: rule and rounding only)
    const WdaExactDefect dres = wda_exact_defect(rb.data());
    r.reservoir_defect = dres.full;
    r.reservoir_dilation = dres.dilation;
    r.reservoir_composition = dres.composition;
    r.reservoir_scale = dres.scale;
    r.reservoir_s_cc_rel = dres.s_cc_rel;
    r.reservoir_s_nn_rel = dres.s_nn_rel;
}

void Functional::note_projection_excursion(const double* s) const {
    const double ex = proj_->packing(s) / proj_->eta_max() - 1.0;
    if (ex > proj_excursion_) proj_excursion_ = ex;
}

Functional::WdaExactDefect Functional::wda_exact_defect(const double* rho) const {
    // the KERNEL completion's own k = 0 consistency (f_K against K0); the route add-on of
    // kModelSmth_ModelAllRho_dSmthSet is exact by construction (f_E'' = K0 + m) and is not part of it
    if (!kernel_exact_at_every_density())
        throw std::logic_error("cdft::Functional::wda_exact_defect: the rung is " + std::string(name(tail_kind_)));
    const int ns = n_species();
    const std::size_t T = wda_tables_.size(), ns2 = static_cast<std::size_t>(ns) * ns;
    WdaExactDefect d;
    d.E0.assign(ns2, 0.0);
    std::vector<double> lam(T), K0(ns2, 0.0);
    wda_exact_bulk_kernel(rho, nullptr, nullptr, d.E0.data());
    sep_weights_->eval(rho, lam.data(), nullptr, nullptr);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t q = 0; q < ns2; ++q) K0[q] += lam[t] * wda_mom_[t * ns2 + q];
    double n = 0.0;
    for (int a = 0; a < ns; ++a) n += rho[a];
    std::vector<double> xh(static_cast<std::size_t>(ns)), Et(ns2), Kt(ns2);
    for (int a = 0; a < ns; ++a) xh[static_cast<std::size_t>(a)] = n > 0.0 ? std::sqrt(std::max(rho[a], 0.0) / n) : 0.0;
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b) {
            const std::size_t q = static_cast<std::size_t>(a * ns + b);
            d.E0[q] -= K0[q];
            const double w = std::sqrt(std::max(rho[a], 0.0) * std::max(rho[b], 0.0));
            Et[q] = w * d.E0[q];
            Kt[q] = w * K0[q];
        }
    double full = 0.0, scale = 0.0, dil = 0.0;
    for (std::size_t q = 0; q < ns2; ++q) { full += Et[q] * Et[q]; scale += Kt[q] * Kt[q]; }
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b) dil += xh[static_cast<std::size_t>(a)] * Et[static_cast<std::size_t>(a * ns + b)] * xh[static_cast<std::size_t>(b)];
    // P Et P with P = I - x^ x^T:  Et - x^ (x^T Et) - (Et x^) x^T + (x^T Et x^) x^ x^T
    std::vector<double> ex(static_cast<std::size_t>(ns), 0.0);
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b) ex[static_cast<std::size_t>(a)] += Et[static_cast<std::size_t>(a * ns + b)] * xh[static_cast<std::size_t>(b)];
    double comp = 0.0;
    for (int a = 0; a < ns; ++a)
        for (int b = 0; b < ns; ++b) {
            const std::size_t aa = static_cast<std::size_t>(a), bb = static_cast<std::size_t>(b);
            const double v = Et[aa * static_cast<std::size_t>(ns) + bb] - xh[aa] * ex[bb] - ex[aa] * xh[bb] + dil * xh[aa] * xh[bb];
            comp += v * v;
        }
    d.full = std::sqrt(full);
    d.scale = std::sqrt(scale);
    d.dilation = std::fabs(dil);
    d.composition = std::sqrt(comp);
    // S(0) of the whole bulk (ideal + hard spheres + tail), this functional's against the same with K0
    d.s_cc_rel = d.s_nn_rel = std::numeric_limits<double>::quiet_NaN();
    if (ns == 2 && rho[0] > 0.0 && rho[1] > 0.0) {
        std::vector<double> af(4), at(4);
        bulk_hessian_hard_spheres(rho, af.data());
        for (int a = 0; a < 2; ++a) af[static_cast<std::size_t>(a * 3)] += 1.0 / rho[a];
        std::vector<double> Hf(4);
        wda_exact_bulk_kernel(rho, nullptr, nullptr, Hf.data());
        for (std::size_t q = 0; q < 4; ++q) {
            at[q] = af[q] + K0[q];
            af[q] += Hf[q];
        }
        const auto S = [&](const std::vector<double>& a, double& scc, double& snn) {
            const double det = a[0] * a[3] - a[1] * a[2];
            scc = (rho[0] * rho[0] * a[0] + 2.0 * rho[0] * rho[1] * a[1] + rho[1] * rho[1] * a[3]) / (n * n * n * det);
            snn = (a[0] + a[3] - 2.0 * a[1]) / (n * det);
            return a[0] > 0.0 && det > 0.0;
        };
        double scc_f = 0.0, snn_f = 0.0, scc_t = 0.0, snn_t = 0.0;
        S(af, scc_f, snn_f);
        if (S(at, scc_t, snn_t)) {
            d.s_cc_rel = scc_f / scc_t - 1.0;
            d.s_nn_rel = snn_f / snn_t - 1.0;
        }
    }
    return d;
}

int Functional::ray_nodes_at(const double* s) const {
    double eta = 0.0;
    for (std::size_t a = 0; a < ray_bands_.v.size(); ++a) {
        if (s[a] < 0.0) return 24;
        eta += ray_bands_.v[a] * s[a];
    }
    for (int k = 0; k < RayNodeBands::kBands; ++k)
        if (eta < ray_bands_.cut[k]) return ray_bands_.n[k];
    return 24;
}

void Functional::mixture_ray_integrals(const double* s, double* Lam, double* F, double* dLam, double* dF,
                                       double* d2Lam, double* d2F) const {
    // a provider's closed form (validated in check_wda_exact, X5c) or, without bands, the provider's own rule
    if (!ray_bands_.on || sep_weights_->closed_form_ray(n_species())) {
        sep_weights_->ray_integrals(s, n_species(), Lam, F, dLam, dF, d2Lam, d2F);
        return;
    }
    wda_exact_ray_integrals(*sep_weights_, n_species(), s, ray_nodes_at(s), Lam, F, dLam, dF, d2Lam, d2F);
}

void Functional::wda_exact_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const {
    if (kernel_local_)
        throw std::logic_error("cdft::Functional: kCompressSmth_ModelAllRho_dSmthSet has no localised-kernel variant (set_kernel_local)");
    const int nc = grid_->n(), ns = n_species();
    const std::size_t T = wda_tables_.size(), ns2 = static_cast<std::size_t>(ns) * ns;

    Field s = grid_->make_field(ns, 0.0);
    // The weights that go through the state API: their adjoint is the Jacobian's.  ASKS WHICH
    // EVALUATOR -- kStretched is linear in rho but is built by that API all the same.
    const bool nonlin = weight_uses_smooth_state();
    SmoothState st;
    if (nonlin) {
        smooth_state(rho, b, st);
        s = st.bar;
    } else {
        smooth(rho, b, s);
    }
    record_rhobar_peaks(s);
    wx_n_.resize(T);
    wx_g_.resize(T);
    const bool batched = wda_batch_ && b.kind == Boundary::Kind::kPeriodic;
    if (batched) wda_batch_->load(0, rho);
    for (std::size_t t = 0; t < T; ++t) {
        wx_n_[t].assign(rho.size(), 0.0);
        if (batched) wda_batch_->apply(0, t, wx_n_[t]);
        else wda_tables_[t]->convolve(rho, b, wx_n_[t]);
        wx_g_[t].assign(rho.size(), 0.0);
    }

    psi.assign(rho.size(), 0.0);
    Field Gs = grid_->make_field(ns, 0.0);
    const std::size_t nsz = static_cast<std::size_t>(ns);
    std::vector<double> sk(nsz), u0(nsz), ms(nsz), ut(nsz), mu0(nsz);
    std::vector<double> lam(T), dl(T * nsz), Lam(T), F(T), dLam(T * nsz), dF(T * nsz);
    // N0-minimised bulk: f(s) is the projection's, every other term the ray construction's
    const bool n0 = static_cast<bool>(proj_);
    std::vector<double> gN0(nsz);
    // the stationary gauge: Phi += c(s).u0, c = grad f - Sum_t Lambda_t m_t s, so that dPhi/ds = 0 at every uniform
    // state (see Backends::wda_exact_stationary_gauge); dc = grad c (row a, column b = d_b c_a)
    const bool stat = stationary_g_;
    std::vector<double> cvec(nsz), dcm(ns2), d2F(stat && !n0 ? T * ns2 : 0);
    // kModelSmth_ModelAllRho_dSmthSet: the route add-on's non-local field n_S = S * rho, and the field its
    // gradient sends back through S^T (dPhi_R/dn_S = 1/2 grad df + 1/2 H u0)
    Field nS, wS;
    std::vector<double> rg(nsz), rH(ns2), rT(ns2 * nsz), uS(nsz);
    if (refree_) {
        refree_conv(rho, b, nS);
        wS = grid_->make_field(ns, 0.0);
    }
    Accum energy;
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) {
            const std::size_t q = grid_->index(k, a);
            sk[static_cast<std::size_t>(a)] = s[q];
            u0[static_cast<std::size_t>(a)] = rho[q] - s[q];
        }
        sep_weights_->eval(sk.data(), lam.data(), dl.data(), nullptr);
        if (ns == 1 && !wda_exact_ray_ && sk[0] > 1e-12) {
            sep_weights_->ray_integrals(sk.data(), ns, Lam.data(), F.data());
            ray_derivs_one_species(T, sk[0], lam.data(), dl.data(), Lam.data(), F.data(),
                                   dLam.data(), dF.data(), nullptr, nullptr);
        } else {
            mixture_ray_integrals(sk.data(), Lam.data(), F.data(), dLam.data(), dF.data(), nullptr,
                                  stat && !n0 ? d2F.data() : nullptr);
        }
        double phi = 0.0;
        if (stat && !n0) {   // the ray bulk's gauge builds c and grad c from the tables below
            std::fill(cvec.begin(), cvec.end(), 0.0);
            std::fill(dcm.begin(), dcm.end(), 0.0);
        }
        if (n0) {
            double fN0 = 0.0;
            proj_->eval(sk.data(), &fN0, gN0.data(), stat ? dcm.data() : nullptr);
            note_projection_excursion(sk.data());
            phi += fN0;
            for (int c = 0; c < ns; ++c) Gs[grid_->index(k, c)] += gN0[static_cast<std::size_t>(c)];
            if (stat) cvec = gN0;
        }
        for (std::size_t t = 0; t < T; ++t) {
            double q_t = 0.0, msu0 = 0.0, sut = 0.0, u0ut = 0.0;
            for (int a = 0; a < ns; ++a) {
                double acc = 0.0, accu = 0.0;
                for (int c = 0; c < ns; ++c) {
                    const double m = wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)];
                    acc += m * sk[static_cast<std::size_t>(c)];
                    accu += m * u0[static_cast<std::size_t>(c)];
                }
                ms[static_cast<std::size_t>(a)] = acc;
                mu0[static_cast<std::size_t>(a)] = accu;
                ut[static_cast<std::size_t>(a)] = wx_n_[t][grid_->index(k, a)] - acc;
                q_t += sk[static_cast<std::size_t>(a)] * acc;
                msu0 += acc * u0[static_cast<std::size_t>(a)];
                sut += sk[static_cast<std::size_t>(a)] * ut[static_cast<std::size_t>(a)];
                u0ut += u0[static_cast<std::size_t>(a)] * ut[static_cast<std::size_t>(a)];
            }
            phi += (n0 ? 0.0 : F[t] * q_t) + 0.5 * Lam[t] * (msu0 + sut) + 0.5 * lam[t] * u0ut;
            if (stat)
                for (int a = 0; a < ns; ++a) {
                    const std::size_t aa = static_cast<std::size_t>(a);
                    cvec[aa] -= Lam[t] * ms[aa];
                    // the ray bulk: grad f = Sum_t [dF_t q_t + 2 F_t m_t s], and its Jacobian
                    if (!n0) cvec[aa] += dF[t * nsz + aa] * q_t + 2.0 * F[t] * ms[aa];
                    for (int c = 0; c < ns; ++c) {
                        const std::size_t cc = static_cast<std::size_t>(c);
                        const double m = wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)];
                        dcm[aa * nsz + cc] -= Lam[t] * m + ms[aa] * dLam[t * nsz + cc];
                        if (!n0)
                            dcm[aa * nsz + cc] += d2F[t * ns2 + aa * nsz + cc] * q_t + 2.0 * dF[t * nsz + aa] * ms[cc]
                                                + 2.0 * dF[t * nsz + cc] * ms[aa] + 2.0 * F[t] * m;
                    }
                }
            for (int c = 0; c < ns; ++c) {
                const std::size_t q = grid_->index(k, c);
                const std::size_t cc = static_cast<std::size_t>(c);
                // dPhi/drho and dPhi/dn_t
                psi[q] += 0.5 * (Lam[t] * ms[cc] + lam[t] * ut[cc]);
                wx_g_[t][q] = 0.5 * (Lam[t] * sk[cc] + lam[t] * u0[cc]);
                // dPhi/ds.  The first bracket is d_c f - G_c - Sum_a L_t,a m_t,ac and the second what
                // d_c G and d_c L_t contribute; for ONE species (or constant weights) the first vanishes
                // identically and the second collapses onto 1/2 dlambda (u0.u_t) -- see wda_exact_bulk.
                // (with the N0-minimised bulk the ray f's own slope dF q_t + 2 F ms is replaced, once per cell above)
                Gs[q] += (n0 ? -Lam[t] * ms[cc] : dF[t * nsz + cc] * q_t + (2.0 * F[t] - Lam[t]) * ms[cc])
                       + 0.5 * dLam[t * nsz + cc] * (msu0 + sut)
                       + 0.5 * (Lam[t] - lam[t]) * (mu0[cc] + ut[cc])
                       + 0.5 * dl[t * nsz + cc] * u0ut;
            }
        }
        if (stat) {
            // c.u0: d/drho = c, d/ds = (grad c)^T u0 - c
            for (int a = 0; a < ns; ++a) {
                const std::size_t aa = static_cast<std::size_t>(a);
                phi += cvec[aa] * u0[aa];
                psi[grid_->index(k, a)] += cvec[aa];
            }
            for (int c = 0; c < ns; ++c) {
                double acc = -cvec[static_cast<std::size_t>(c)];
                for (int a = 0; a < ns; ++a)
                    acc += u0[static_cast<std::size_t>(a)] * dcm[static_cast<std::size_t>(a) * nsz + static_cast<std::size_t>(c)];
                Gs[grid_->index(k, c)] += acc;
            }
        }
        if (refree_) {
            // Phi_R = df + 1/2 g.(u0 + uS) + 1/2 u0.H.uS (g, H, T: derivatives of df at s).  Its derivatives:
            //   d/drho = 1/2 g + 1/2 H uS,  d/dn_S = 1/2 g + 1/2 H u0,  d/ds = 1/2 T[u0, uS, .]
            // (the s-derivatives of the first three terms cancel against the -s inside u0 and uS).
            double df = 0.0;
            refree_delta(sk.data(), &df, rg.data(), rH.data(), rT.data());
            for (int a = 0; a < ns; ++a) {
                const std::size_t q = grid_->index(k, a);
                uS[static_cast<std::size_t>(a)] = nS[q] - s[q];
            }
            phi += df;
            for (std::size_t a = 0; a < nsz; ++a) {
                phi += 0.5 * rg[a] * (u0[a] + uS[a]);
                double Hu = 0.0, Hu0 = 0.0, Ts = 0.0;
                for (std::size_t c = 0; c < nsz; ++c) {
                    phi += 0.5 * u0[a] * rH[a * nsz + c] * uS[c];
                    Hu += rH[a * nsz + c] * uS[c];
                    Hu0 += rH[a * nsz + c] * u0[c];
                    for (std::size_t e = 0; e < nsz; ++e) Ts += rT[(c * nsz + e) * nsz + a] * u0[c] * uS[e];
                }
                const std::size_t q = grid_->index(k, static_cast<int>(a));
                psi[q] += 0.5 * rg[a] + 0.5 * Hu;
                wS[q] = 0.5 * rg[a] + 0.5 * Hu0;
                Gs[q] += 0.5 * Ts;
            }
        }
        energy += phi;
    }
    if (f_tail) *f_tail = energy.total();

    const Boundary ab = adjoint_boundary();
    Field tmp = grid_->make_field(ns, 0.0);
    if (nonlin) smooth_adjoint(st, Gs, tmp);
    else smooth(Gs, ab, tmp);
    for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    if (refree_) {
        refree_conv(wS, ab, tmp);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    }
    if (batched) {
        wda_batch_->sum_begin();
        for (std::size_t t = 0; t < T; ++t) wda_batch_->sum_add(t, wx_g_[t]);
        wda_batch_->sum_end(tmp);
        for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
    } else {
        for (std::size_t t = 0; t < T; ++t) {
            wda_tables_[t]->convolve(wx_g_[t], ab, tmp);
            for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += tmp[q];
        }
    }
}

void Functional::wda_exact_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    const std::size_t T = wda_tables_.size(), ns2 = static_cast<std::size_t>(ns) * ns;

    Field s = grid_->make_field(ns, 0.0), ds = grid_->make_field(ns, 0.0);
    // The evaluator question again, for the same reason as wda_exact_terms.
    const bool nonlin = weight_uses_smooth_state();
    SmoothState st;
    if (nonlin) {
        smooth_state(rho, boundary_, st);
        s = st.bar;
        smooth_tangent(st, v, ds);
    } else {
        smooth(rho, boundary_, s);
        smooth(v, vb, ds);
    }
    wx_n_.resize(T);
    wx_dn_.resize(T);
    wx_g_.resize(T);
    const bool batched = wda_batch_ && boundary_.kind == Boundary::Kind::kPeriodic
                      && vb.kind == Boundary::Kind::kPeriodic;
    if (batched) {
        wda_batch_->load(0, rho);
        wda_batch_->load(1, v);
    }
    for (std::size_t t = 0; t < T; ++t) {
        wx_n_[t].assign(rho.size(), 0.0);
        wx_dn_[t].assign(rho.size(), 0.0);
        if (batched) {
            wda_batch_->apply(0, t, wx_n_[t]);
            wda_batch_->apply(1, t, wx_dn_[t]);
        } else {
            wda_tables_[t]->convolve(rho, boundary_, wx_n_[t]);
            wda_tables_[t]->convolve(v, vb, wx_dn_[t]);
        }
        wx_g_[t].assign(rho.size(), 0.0);
    }

    out.assign(v.size(), 0.0);
    Field As = grid_->make_field(ns, 0.0);
    const std::size_t nsz = static_cast<std::size_t>(ns);
    std::vector<double> sk(nsz), u0(nsz), ut(nsz), ms(nsz), mu0(nsz), mds(nsz), mdu0(nsz),
                        du0(nsz), dut(nsz);
    std::vector<double> lam(T), dl(T * nsz), d2l(T * ns2),
                        Lam(T), F(T), dLam(T * nsz), dF(T * nsz), d2Lam(T * ns2), d2F(T * ns2);
    const bool n0 = static_cast<bool>(proj_);
    std::vector<double> HN0(ns2);
    // a density-dependent weight also needs the gradient's s-source at the state (for its curvature term), and
    // the stationary gauge c.u0 needs grad c and its derivative along ds (hence f''' of the projection)
    const bool stat = stationary_g_;
    Field Gstate;
    if (nonlin) Gstate = grid_->make_field(ns, 0.0);
    std::vector<double> gN0(nsz), T3(nsz * ns2), cvec(nsz), dcm(ns2), ddc(ns2), A2v(nsz);
    // the ray bulk's gauge: third derivatives of F_t along ds, and the per-table contractions
    std::vector<double> d3F(stat && !n0 ? T * ns2 * nsz : 0), D2Fv(nsz), d3Fds(ns2);
    // kModelSmth_ModelAllRho_dSmthSet: n_S = S * rho and dn_S = S * v; wSd is what goes back through S^T
    Field nS, dnS, wSd;
    // Phi_R's per-state cache (RefreeHessCache): hit when rho is the last Hessian state, bit for bit
    const std::size_t n3c = ns2 * nsz, n4c = n3c * nsz, ncz = static_cast<std::size_t>(nc);
    bool rhit = false;
    if (refree_) {
        rhit = rhc_.valid && rhc_.rho.size() == rho.size() && std::equal(rho.begin(), rho.end(), rhc_.rho.begin());
        if (!rhit) {
            rhc_.valid = false;
            rhc_.rho = rho;
            rhc_.g.assign(ncz * nsz, 0.0);
            rhc_.H.assign(ncz * ns2, 0.0);
            rhc_.T.assign(ncz * n3c, 0.0);
            rhc_.Q4.assign(ncz * n4c, 0.0);
            rhc_.q4ok.assign(ncz, 0);
        }
    }
    std::vector<double> rg(nsz), rH(ns2), rT(ns2 * nsz), rTp(ns2 * nsz), rTm(ns2 * nsz), sp(nsz), sm(nsz),
                        uS(nsz), duS(nsz), dsk(nsz);
    if (refree_) {
        refree_conv(rho, boundary_, nS);
        refree_conv(v, vb, dnS);
        wSd = grid_->make_field(ns, 0.0);
    }
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) {
            const std::size_t q = grid_->index(k, a);
            sk[static_cast<std::size_t>(a)] = s[q];
            u0[static_cast<std::size_t>(a)] = rho[q] - s[q];
            du0[static_cast<std::size_t>(a)] = v[q] - ds[q];
        }
        sep_weights_->eval(sk.data(), lam.data(), dl.data(), d2l.data());
        if (ns == 1 && !wda_exact_ray_ && sk[0] > 1e-12) {
            sep_weights_->ray_integrals(sk.data(), ns, Lam.data(), F.data());
            ray_derivs_one_species(T, sk[0], lam.data(), dl.data(), Lam.data(), F.data(),
                                   dLam.data(), dF.data(), d2Lam.data(), d2F.data());
        } else {
            mixture_ray_integrals(sk.data(), Lam.data(), F.data(), dLam.data(), dF.data(), d2Lam.data(), d2F.data());
        }
        if (n0) {
            // d/ds of grad f along ds, for the projection's f (it replaces the ray f's D2F / dF / F terms below)
            proj_->eval(sk.data(), nullptr, nonlin || stat ? gN0.data() : nullptr, HN0.data(), stat ? T3.data() : nullptr);
            for (int c = 0; c < ns; ++c) {
                double acc = 0.0;
                for (int e = 0; e < ns; ++e) acc += HN0[static_cast<std::size_t>(c * ns + e)] * ds[grid_->index(k, e)];
                As[grid_->index(k, c)] += acc;
                if (nonlin) Gstate[grid_->index(k, c)] += gN0[static_cast<std::size_t>(c)];
            }
            if (stat) {   // (the projection's c, grad c and (grad c)' ds start from f's own derivatives)
                cvec = gN0;
                dcm = HN0;
                for (int a = 0; a < ns; ++a)
                    for (int b2 = 0; b2 < ns; ++b2) {
                        double acc = 0.0;
                        for (int e = 0; e < ns; ++e)
                            acc += T3[(static_cast<std::size_t>(a) * nsz + static_cast<std::size_t>(b2)) * nsz + static_cast<std::size_t>(e)]
                                 * ds[grid_->index(k, e)];
                        ddc[static_cast<std::size_t>(a) * nsz + static_cast<std::size_t>(b2)] = acc;
                    }
            }
        }
        if (stat && !n0) {
            std::fill(cvec.begin(), cvec.end(), 0.0);
            std::fill(dcm.begin(), dcm.end(), 0.0);
            std::fill(ddc.begin(), ddc.end(), 0.0);
            if (!wda_exact_ray_d3F(*sep_weights_, ns, sk.data(), 24, d3F.data()))
                throw std::logic_error("cdft::Functional: the ray bulk's stationary gauge lost its weights' eval3");
        }
        for (std::size_t t = 0; t < T; ++t) {
            // the state's own contractions
            double q_t = 0.0, msu0 = 0.0, sut = 0.0, u0ut = 0.0, msds = 0.0, msdu0 = 0.0,
                   sdut = 0.0, dsut = 0.0, du0ut = 0.0, u0dut = 0.0, mu0ds = 0.0;
            double a_t = 0.0, b_t = 0.0, aF_t = 0.0;   // (dLambda_t . ds), (dlambda_t . ds), (dF_t . ds)
            for (int a = 0; a < ns; ++a) {
                const std::size_t q = grid_->index(k, a), aa = static_cast<std::size_t>(a);
                double acc = 0.0, accu = 0.0, accd = 0.0, accdu = 0.0;
                for (int c = 0; c < ns; ++c) {
                    const double m = wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)];
                    acc += m * sk[static_cast<std::size_t>(c)];
                    accu += m * u0[static_cast<std::size_t>(c)];
                    accd += m * ds[grid_->index(k, c)];
                    accdu += m * du0[static_cast<std::size_t>(c)];
                }
                ms[aa] = acc; mu0[aa] = accu; mds[aa] = accd; mdu0[aa] = accdu;
                ut[aa] = wx_n_[t][q] - acc;
                dut[aa] = wx_dn_[t][q] - accd;
                a_t += dLam[t * nsz + aa] * ds[q];
                b_t += dl[t * nsz + aa] * ds[q];
                aF_t += dF[t * nsz + aa] * ds[q];
                q_t += sk[aa] * acc;
                msu0 += acc * u0[aa];
                sut += sk[aa] * ut[aa];
                u0ut += u0[aa] * ut[aa];
                msds += acc * ds[q];
                msdu0 += acc * du0[aa];
                sdut += sk[aa] * dut[aa];
                dsut += ds[q] * ut[aa];
                du0ut += du0[aa] * ut[aa];
                u0dut += u0[aa] * dut[aa];
                mu0ds += accu * ds[q];
            }
            for (int c = 0; c < ns; ++c) {
                const std::size_t q = grid_->index(k, c), cc = static_cast<std::size_t>(c);
                double A2 = 0.0, L2 = 0.0, D2F = 0.0;   // (d2Lambda ds)_c, (d2lambda ds)_c, (d2F ds)_c
                for (int e = 0; e < ns; ++e) {
                    const double dse = ds[grid_->index(k, e)];
                    const std::size_t ce = static_cast<std::size_t>(c * ns + e);
                    A2 += d2Lam[t * ns2 + ce] * dse;
                    L2 += d2l[t * ns2 + ce] * dse;
                    D2F += d2F[t * ns2 + ce] * dse;
                }
                const double dLc = dLam[t * nsz + cc];
                // d/drho and d/dn_t of the gradient (d_c G_a ds_c and d_c L_t,a ds_c, then the bilinear term)
                out[q] += 0.5 * (a_t * ms[cc] + Lam[t] * mds[cc]) + 0.5 * (b_t * ut[cc] + lam[t] * dut[cc]);
                wx_g_[t][q] = 0.5 * (a_t * sk[cc] + Lam[t] * ds[q]) + 0.5 * (b_t * u0[cc] + lam[t] * du0[cc]);
                // d/ds of the gradient: d2f, then d2G and d2L_t against u0 / u_t, then the bilinear term
                As[q] += (n0 ? 0.0 : D2F * q_t + 2.0 * dF[t * nsz + cc] * msds + 2.0 * aF_t * ms[cc] + 2.0 * F[t] * mds[cc])
                       + 0.5 * (A2 * msu0 + dLc * mu0ds + a_t * mu0[cc])
                       + 0.5 * (dLc * msdu0 + Lam[t] * mdu0[cc])
                       - 0.5 * (a_t * ms[cc] + Lam[t] * mds[cc])
                       + 0.5 * (A2 * sut + dLc * dsut + a_t * ut[cc])
                       + 0.5 * (dLc * sdut + Lam[t] * dut[cc])
                       - 0.5 * (a_t * ms[cc] + Lam[t] * mds[cc])
                       + 0.5 * (L2 * u0ut + dl[t * nsz + cc] * (du0ut + u0dut))
                       - 0.5 * (b_t * (ut[cc] + mu0[cc]) + lam[t] * (dut[cc] + mdu0[cc]));
                // the gradient's s-source at the state itself (what the smoothing's curvature term contracts)
                if (nonlin)
                    Gstate[q] += (n0 ? -Lam[t] * ms[cc] : dF[t * nsz + cc] * q_t + (2.0 * F[t] - Lam[t]) * ms[cc])
                               + 0.5 * dLc * (msu0 + sut) + 0.5 * (Lam[t] - lam[t]) * (mu0[cc] + ut[cc])
                               + 0.5 * dl[t * nsz + cc] * u0ut;
                // the stationary gauge's c, grad c and (grad c)' along ds, column c
                if (stat) {
                    if (!n0 && c == 0) {
                        // (d2F_t ds)_a and (d3F_t ds)_ab, once per table
                        for (int a = 0; a < ns; ++a) {
                            const std::size_t aa = static_cast<std::size_t>(a);
                            double acc = 0.0;
                            for (int e = 0; e < ns; ++e) acc += d2F[t * ns2 + aa * nsz + static_cast<std::size_t>(e)] * ds[grid_->index(k, e)];
                            D2Fv[aa] = acc;
                            for (int b2 = 0; b2 < ns; ++b2) {
                                double acc3 = 0.0;
                                for (int e = 0; e < ns; ++e)
                                    acc3 += d3F[(t * ns2 + aa * nsz + static_cast<std::size_t>(b2)) * nsz + static_cast<std::size_t>(e)]
                                          * ds[grid_->index(k, e)];
                                d3Fds[aa * nsz + static_cast<std::size_t>(b2)] = acc3;
                            }
                        }
                    }
                    for (int a = 0; a < ns; ++a) {
                        const std::size_t aa = static_cast<std::size_t>(a), ac = aa * nsz + cc;
                        const double m = wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)];
                        if (c == 0) cvec[aa] -= Lam[t] * ms[aa];
                        dcm[ac] -= Lam[t] * m + ms[aa] * dLc;
                        ddc[ac] -= a_t * m + mds[aa] * dLc + ms[aa] * A2;
                        if (!n0) {
                            // the ray f's own part of c, grad c and (grad c)' ds
                            const double dFa = dF[t * nsz + aa], dFc = dF[t * nsz + cc];
                            if (c == 0) cvec[aa] += dFa * q_t + 2.0 * F[t] * ms[aa];
                            dcm[ac] += d2F[t * ns2 + ac] * q_t + 2.0 * dFa * ms[cc] + 2.0 * dFc * ms[aa] + 2.0 * F[t] * m;
                            ddc[ac] += d3Fds[ac] * q_t + 2.0 * d2F[t * ns2 + ac] * msds + 2.0 * D2Fv[aa] * ms[cc]
                                     + 2.0 * dFa * mds[cc] + 2.0 * D2Fv[cc] * ms[aa] + 2.0 * dFc * mds[aa] + 2.0 * aF_t * m;
                        }
                    }
                }
            }
        }
        if (stat) {
            // c.u0 along v: d/drho gives (grad c) ds, d/ds gives ((grad c)' ds)^T u0 + (grad c)^T du0 - (grad c) ds
            std::vector<double> dcv(nsz, 0.0);
            for (int a = 0; a < ns; ++a)
                for (int b2 = 0; b2 < ns; ++b2)
                    dcv[static_cast<std::size_t>(a)] += dcm[static_cast<std::size_t>(a) * nsz + static_cast<std::size_t>(b2)] * ds[grid_->index(k, b2)];
            for (int a = 0; a < ns; ++a) out[grid_->index(k, a)] += dcv[static_cast<std::size_t>(a)];
            for (int b2 = 0; b2 < ns; ++b2) {
                const std::size_t bb = static_cast<std::size_t>(b2);
                double acc = -dcv[bb], accg = -cvec[bb];
                for (int a = 0; a < ns; ++a) {
                    const std::size_t aa = static_cast<std::size_t>(a);
                    acc += u0[aa] * ddc[aa * nsz + bb] + du0[aa] * dcm[aa * nsz + bb];
                    accg += u0[aa] * dcm[aa * nsz + bb];
                }
                As[grid_->index(k, b2)] += acc;
                if (nonlin) Gstate[grid_->index(k, b2)] += accg;
            }
        }
        if (refree_) {
            // d/dv of the add-on's gradient (see wda_exact_terms), with ds = w v, du0 = v - ds, duS = S v - ds:
            //   rho:  1/2 H ds + 1/2 (T ds) uS + 1/2 H duS
            //   n_S:  1/2 H ds + 1/2 (T ds) u0 + 1/2 H du0
            //   s:    1/2 (Q ds)[u0, uS] + 1/2 T[du0, uS] + 1/2 T[u0, duS]
            // Q = the FOURTH derivative of df, which the models do not supply: its contraction with ds is the
            // central difference of the analytic third derivative along ds (step 1e-4 of max(|s|, 1e-3)).
            const std::size_t kk = static_cast<std::size_t>(k);
            if (rhit) {
                std::copy_n(&rhc_.g[kk * nsz], nsz, rg.begin());
                std::copy_n(&rhc_.H[kk * ns2], ns2, rH.begin());
                std::copy_n(&rhc_.T[kk * n3c], n3c, rT.begin());
            } else {
                // the FULL fourth tensor of df, once per state, from the SAME f_K evaluation as g, H, T: f_E's from the
                // model's piece, f_K's exact (the N0-min polynomial, or the ray closed form); else per-call differencing
                std::vector<double> e4(n4c), fk4(n4c, 0.0);
                const bool have4 = refree_delta(sk.data(), nullptr, rg.data(), rH.data(), rT.data(), fk4.data());
                std::copy(rg.begin(), rg.end(), &rhc_.g[kk * nsz]);
                std::copy(rH.begin(), rH.end(), &rhc_.H[kk * ns2]);
                std::copy(rT.begin(), rT.end(), &rhc_.T[kk * n3c]);
                const bool ok = have4 && model_->beta_f_tail_fourth_piece(sk.data(), e4.data());
                if (ok) {
                    for (std::size_t q = 0; q < n4c; ++q) rhc_.Q4[kk * n4c + q] = e4[q] - fk4[q];
                    rhc_.q4ok[kk] = 1;
                }
            }
            double smax = 1e-3, dmax = 0.0;
            for (int a = 0; a < ns; ++a) {
                const std::size_t q = grid_->index(k, a), aa = static_cast<std::size_t>(a);
                uS[aa] = nS[q] - s[q];
                duS[aa] = dnS[q] - ds[q];
                dsk[aa] = ds[q];
                smax = std::max(smax, std::fabs(sk[aa]));
                dmax = std::max(dmax, std::fabs(ds[q]));
            }
            // Q ds by central differences of the third along each coordinate, with a step set by s alone (so the
            // product is linear in v and H symmetric; ENGINE_REFREE_DESIGN.md §5c)
            std::fill(rTp.begin(), rTp.end(), 0.0);
            if (dmax > 0.0 && rhc_.q4ok[kk]) {
                // the cached fourth tensor contracted with ds (exact: the closed forms, no differencing)
                const double* Q4 = &rhc_.Q4[kk * n4c];
                for (std::size_t q = 0; q < n3c; ++q) {
                    double acc = 0.0;
                    for (std::size_t l = 0; l < nsz; ++l) acc += Q4[q * nsz + l] * dsk[l];
                    rTp[q] = acc;
                }
            } else if (dmax > 0.0) {
                std::vector<double> e4(rT.size() * nsz), qk(rT.size(), 0.0);
                const bool e4_ok = model_->beta_f_tail_fourth_piece(sk.data(), e4.data());
                if (e4_ok && !proj_ && refree_ray_fk(sk.data(), nullptr, nullptr, nullptr, nullptr, dsk.data(), qk.data())) {
                    // f_K = the ray bulk in closed form: its EXACT fourth partials along ds (ray_F_high, 2026-11-27)
                    for (std::size_t q = 0; q < rTp.size(); ++q) {
                        double acc = 0.0;
                        for (std::size_t l = 0; l < nsz; ++l) acc += e4[q * nsz + l] * dsk[l];
                        rTp[q] = acc - qk[q];
                    }
                } else if (e4_ok && proj_) {
                    // f_E: the model's fourth partials on the selected piece; f_K = kWDA's N0-min (or s0) polynomial:
                    // its EXACT fourth partials along ds (HessianProjection::fourth_along), no differencing
                    proj_->fourth_along(sk.data(), dsk.data(), qk.data());
                    for (std::size_t q = 0; q < rTp.size(); ++q) {
                        double acc = 0.0;
                        for (std::size_t l = 0; l < nsz; ++l) acc += e4[q * nsz + l] * dsk[l];
                        rTp[q] = acc - qk[q];
                    }
                } else if (e4_ok) {
                    // f_E: the model's fourth partials on the selected piece; f_K: its own third, differenced (the
                    // ray free energy has no table box; a cell the closed form declines)
                    std::vector<double> k0(rT.size(), 0.0);
                    refree_k_third_subtract(sk.data(), k0.data());
                    const auto third_k = [&](const double* x, double* t) {
                        std::fill(t, t + rT.size(), 0.0);
                        refree_k_third_subtract(x, t);   // = -d3 f_K
                    };
                    // densities are non-negative: the stencil stays at s >= 0 (Codex's 5e-8 profile), no upper box
                    const std::vector<double> klo(nsz, 0.0), khi(nsz, std::numeric_limits<double>::infinity());
                    for (std::size_t l = 0; l < nsz; ++l) {
                        const double eps = 1e-4 * std::max(std::fabs(sk[l]), 1e-3);
                        std::vector<double> d;
                        box_difference(third_k, sk.data(), nsz, l, eps, true, klo.data(), khi.data(), k0, d);
                        for (std::size_t q = 0; q < rTp.size(); ++q) rTp[q] += (e4[q * nsz + l] + d[q]) * dsk[l];
                    }
                } else {
                    std::vector<double> lo(nsz), hi(nsz);
                    const bool box = model_->tail_table_box(lo.data(), hi.data());
                    const auto third = [&](const double* x, double* t) { refree_delta(x, nullptr, nullptr, nullptr, t); };
                    for (std::size_t l = 0; l < nsz; ++l) {
                        const double eps = 1e-4 * std::max(std::fabs(sk[l]), 1e-3);
                        std::vector<double> d;
                        box_difference(third, sk.data(), nsz, l, eps, box, lo.data(), hi.data(), rT, d);
                        for (std::size_t q = 0; q < rTp.size(); ++q) rTp[q] += d[q] * dsk[l];
                    }
                }
            }
            for (std::size_t c = 0; c < nsz; ++c) {
                double Hds = 0.0, TdsuS = 0.0, Tdsu0 = 0.0, HduS = 0.0, Hdu0 = 0.0, Qs = 0.0, Td = 0.0;
                for (std::size_t a = 0; a < nsz; ++a) {
                    Hds += rH[c * nsz + a] * dsk[a];
                    HduS += rH[c * nsz + a] * duS[a];
                    Hdu0 += rH[c * nsz + a] * du0[a];
                    for (std::size_t e = 0; e < nsz; ++e) {
                        TdsuS += rT[(c * nsz + a) * nsz + e] * dsk[e] * uS[a];
                        Tdsu0 += rT[(c * nsz + a) * nsz + e] * dsk[e] * u0[a];
                        Qs += rTp[(a * nsz + e) * nsz + c] * u0[a] * uS[e];
                        Td += rT[(a * nsz + e) * nsz + c] * (du0[a] * uS[e] + u0[a] * duS[e]);
                    }
                }
                const std::size_t q = grid_->index(k, static_cast<int>(c));
                out[q] += 0.5 * Hds + 0.5 * TdsuS + 0.5 * HduS;
                wSd[q] = 0.5 * Hds + 0.5 * Tdsu0 + 0.5 * Hdu0;
                As[q] += 0.5 * Qs + 0.5 * Td;
            }
        }
    }

    if (refree_ && !rhit) rhc_.valid = true;   // every cell filled (an exception above leaves it invalid)
    const Boundary ab = adjoint_boundary();
    Field tmp = grid_->make_field(ns, 0.0);
    if (nonlin) smooth_adjoint(st, As, tmp);
    else smooth(As, ab, tmp);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    if (refree_) {
        refree_conv(wSd, ab, tmp);
        for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    }
    // a density-dependent weight: d/drho [J^T S] at the state's S, along v (zero for the linear weights)
    if (nonlin) smooth_curvature(st, Gstate, v, out);
    if (batched) {
        wda_batch_->sum_begin();
        for (std::size_t t = 0; t < T; ++t) wda_batch_->sum_add(t, wx_g_[t]);
        wda_batch_->sum_end(tmp);
        for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
    } else {
        for (std::size_t t = 0; t < T; ++t) {
            wda_tables_[t]->convolve(wx_g_[t], ab, tmp);
            for (std::size_t q = 0; q < out.size(); ++q) out[q] += tmp[q];
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════
//  kRayWtd_NoKernel_NoQuad -- Curtin-Ashcroft with the model's own tail free energy
//
//    F = Int Sum_l rho_l psi_l(rhobar),   psi_l(s) = Int_0^1 d_l f_tail(t s) dt
//
//  Euler along the ray gives Sum_l rho_l psi_l(rho) = f_tail(rho), so a uniform fluid returns the
//  model's free energy exactly and mu_a = d_a f_tail.  Derivatives, with S_b = Sum_l rho_l d_b psi_l:
//
//    dF/drho_a = psi_a(rhobar) + [J^T S]_a
//    H v       = dpsi (J v) + J^T [ dpsi^T v + (rho . d2psi) (J v) ] + (dJ^T/drho)[v] S
//
//  the last term being smooth_curvature -- zero for a linear weight, and the reason the two Tarazona
//  weights can drive this rung at all.
// ══════════════════════════════════════════════════════════════════════════
/// psi from the TABLES' own ray free energy, as a single ray integral.
///
///   f(x)      = Sum_t F_t(x) x.m_t.x,   F_t(x) = Int_0^1 (1-tau) lambda_t(tau x) dtau
///   psi_l(s)  = Int_0^1 d_l f(t s) dt
///
/// The double integral collapses: with u = tau t and the t integral done first,
///   Int_u^1 (1 - u/t) dt = 1 - u + u ln u =: c(u),
/// so ONE ray integral suffices,
///   psi_l(s)     = Sum_t Int_0^1 c(u) [ u Q_t d_l lambda_t(u s) + 2 (m_t s)_l lambda_t(u s) ] du
///   d_b psi_l(s) = Sum_t Int_0^1 c(u) [ 2 u (m_t s)_b d_l lambda_t + u^2 Q_t d_b d_l lambda_t
///                                       + 2 m_t,lb lambda_t + 2 u (m_t s)_l d_b lambda_t ] du
/// with Q_t = s.m_t.s.  c is continuous, c(0) = 1, c(1) = 0, with an integrable log at the origin.
/// Closed-form check, a constant weight: Int_0^1 c = 1/4, so psi_l = 1/2 (K0 s)_l, which is
/// f = 1/2 s.K0.s as it must be.
void Functional::wda_ca_psi_tables(const double* s, double* psi, double* dpsi) const {
    const int ns = n_species();
    const std::size_t T = wda_tables_.size(), nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    thread_local std::vector<double> lam, dl, d2l, x, ms, Q;
    lam.resize(T);
    dl.resize(T * nsz);
    d2l.resize(T * ns2);
    x.resize(nsz);
    ms.resize(T * nsz);
    Q.resize(T);
    for (std::size_t t = 0; t < T; ++t) {
        double q = 0.0;
        for (int a = 0; a < ns; ++a) {
            double acc = 0.0;
            for (int c = 0; c < ns; ++c)
                acc += wda_mom_[t * ns2 + static_cast<std::size_t>(a * ns + c)] * s[c];
            ms[t * nsz + static_cast<std::size_t>(a)] = acc;
            q += s[a] * acc;
        }
        Q[t] = q;
    }
    if (psi) std::fill(psi, psi + nsz, 0.0);
    if (dpsi) std::fill(dpsi, dpsi + ns2, 0.0);
    // u = v^2: c's derivative has a log at the origin, which Gauss-Legendre resolves slowly (measured
    // 1e-6 on the two-path gate at 48 nodes); the substitution multiplies the log by v^3 and the same
    // rule then lands at rounding.  CA-5 is what measures this.
    for (const auto& node : gl01(48)) {
        const double v = node.first, wq = node.second * 2.0 * node.first;
        const double u = v * v;
        const double c = (u > 0.0) ? (1.0 - u + u * std::log(u)) : 1.0;
        for (int a = 0; a < ns; ++a) x[static_cast<std::size_t>(a)] = u * s[a];
        sep_weights_->eval(x.data(), lam.data(), dl.data(), dpsi ? d2l.data() : nullptr);
        for (std::size_t t = 0; t < T; ++t)
            for (int l = 0; l < ns; ++l) {
                const std::size_t ll = static_cast<std::size_t>(l);
                if (psi)
                    psi[l] += wq * c * (u * Q[t] * dl[t * nsz + ll] + 2.0 * ms[t * nsz + ll] * lam[t]);
                if (dpsi)
                    for (int bq = 0; bq < ns; ++bq) {
                        const std::size_t bb = static_cast<std::size_t>(bq);
                        dpsi[ll * nsz + bb] +=
                            wq * c * (2.0 * u * ms[t * nsz + bb] * dl[t * nsz + ll]
                                      + u * u * Q[t] * d2l[(t * nsz + bb) * nsz + ll]
                                      + 2.0 * wda_mom_[t * ns2 + static_cast<std::size_t>(l * ns + bq)] * lam[t]
                                      + 2.0 * u * ms[t * nsz + ll] * dl[t * nsz + bb]);
                    }
            }
    }
}

void Functional::wda_ca_psi(const double* s, double* psi, double* dpsi, double* d2psi) const {
    const int ns = n_species();
    // the antisymmetric gauge is linear in s, so it lands on psi and dpsi and not on d2psi
    const bool gauge = !ca_gauge_.empty();
    const std::size_t nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    thread_local std::vector<double> x, g, h, hp, hm;
    x.resize(nsz);
    g.resize(nsz);
    h.resize(ns2);
    hp.resize(ns2);
    hm.resize(ns2);
    if (psi) std::fill(psi, psi + nsz, 0.0);
    if (dpsi) std::fill(dpsi, dpsi + ns2, 0.0);
    if (d2psi) std::fill(d2psi, d2psi + ns2 * nsz, 0.0);
    auto add_gauge = [&]() {
        if (!gauge) return;
        for (int l = 0; l < ns; ++l)
            for (int b = 0; b < ns; ++b) {
                const double G = ca_gauge_[static_cast<std::size_t>(l * ns + b)];
                if (psi) psi[l] += G * s[b];
                if (dpsi) dpsi[static_cast<std::size_t>(l * ns + b)] += G;
            }
    };
    if (ca_psi_tables_) {
        // wda_ca_psi_tables starts by ZEROING psi and dpsi, so the gauge goes on after it.  Until 2026-11-19 it was
        // added before, and the tables route silently ran the matrix weight without the gauge it was solved with
        // (found by checks; research/fmsa_mixture_weight: the gauge is part of the weight, not a knob).
        wda_ca_psi_tables(s, psi, dpsi);
        add_gauge();
        if (d2psi) {   // one more central difference, of d psi this time: same floor, same reason
            thread_local std::vector<double> dp, dm, y;
            dp.resize(ns2);
            dm.resize(ns2);
            y.assign(s, s + nsz);
            for (int c = 0; c < ns; ++c) {
                const double xc = y[static_cast<std::size_t>(c)];
                const double step = 1e-5 * std::max(std::fabs(xc), 1e-4);
                y[static_cast<std::size_t>(c)] = xc + step;
                wda_ca_psi_tables(y.data(), nullptr, dp.data());
                y[static_cast<std::size_t>(c)] = xc - step;
                wda_ca_psi_tables(y.data(), nullptr, dm.data());
                y[static_cast<std::size_t>(c)] = xc;
                for (std::size_t q = 0; q < ns2; ++q)
                    d2psi[q * nsz + static_cast<std::size_t>(c)] = (dp[q] - dm[q]) / (2.0 * step);
            }
        }
        return;
    }
    add_gauge();   // the model-ray route accumulates into psi/dpsi below, so the gauge can go first
    // ── THE RULE ON [0, 1], and a diagnosis this comment used to get wrong ───────────────────
    //
    // psi and d psi share their nodes, so the uniform state's stationarity residual is EXACTLY the
    // quadrature error of one integrand, d/dtau[tau g_l(tau rho)] -- nothing else can contribute,
    // provided the model's Hessian is the derivative of its gradient.  So the rule has to be exact
    // for whatever the model's f_tail IS along a ray.
    //
    // For a TABULATED model that is a piecewise polynomial, with a break wherever tau * s_d
    // crosses a knot.  Gauss-Legendre is exact for polynomials and not for piecewise ones, and its
    // error on such an integrand depends on where the knots fall between the nodes: erratic in the
    // node count and erratic in the table's size.  This comment previously read the first symptom
    // (1.11e-05 / 1.74e-06 / 2.48e-06 / 2.59e-07 at 24 / 48 / 96 / 192 nodes, "NOT monotonically")
    // as "the signature of the singularity", claimed a log at the origin, and substituted
    // tau = v^2.  All three were wrong.  A log converges MONOTONICALLY under Gauss-Legendre; the
    // table's box starts at rho = 0, where the spline is a plain cubic; and the substitution only
    // moved the nodes -- it is 2x WORSE than the plain rule at rho = 0.5 with 24 nodes and worse at
    // every count >= 48 at rho = 0.2 (research/cDFT_WDA_weight/cpp/ca_ray_quadrature_probe).  What
    // was left, 6.3e-07, was then blamed on "the table's interpolation" because it wandered as the
    // table went 9 -> 129 nodes; but this residual compares the table with itself.
    //
    // So: ask the model where its breaks are, and use a fixed low-order rule on each piece.  With
    // degree D along the ray every integrand here has degree <= D - 1, so ceil(D/2) points are
    // exact -- measured SHARP: one fewer leaves 1e-3, that many gives 1e-15, for 9..129-node
    // tables alike.  One more is taken as margin.  At the default 17-node table and rho = 0.5 that
    // is 24 model evaluations against the 48 of the rule it replaces.
    //
    // A model that reports no breaks (degree 0: closed form, e.g. the polynomial test models)
    // keeps the old rule unchanged, so no number produced with such a model moves.
    thread_local std::vector<double> cuts;
    thread_local std::vector<std::pair<double, double>> rule;
    rule.clear();
    const int ray_degree = model_->tail_ray_breaks(s, cuts);
    if (ray_degree > 0) {
        cuts.push_back(0.0);
        cuts.push_back(1.0);
        std::sort(cuts.begin(), cuts.end());
        const std::vector<std::pair<double, double>> base = gl01((ray_degree + 1) / 2 + 1);
        for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
            const double a = cuts[i], width = cuts[i + 1] - a;
            if (!(width > 0.0)) continue;   // coincident knots of two species: an empty piece
            for (const auto& nd : base) rule.emplace_back(a + width * nd.first, width * nd.second);
        }
    } else {
        for (const auto& nd : gl01(48)) rule.emplace_back(nd.first * nd.first, nd.second * 2.0 * nd.first);
    }
    for (const auto& node : rule) {
        const double tau = node.first, wq = node.second;
        for (int a = 0; a < ns; ++a) x[static_cast<std::size_t>(a)] = tau * s[a];
        if (psi) {
            if (!model_->beta_f_tail_grad(x.data(), g.data()))
                throw std::logic_error("cdft::Functional: kRayWtd_NoKernel_NoQuad needs the model's beta_f_tail_grad");
            for (int a = 0; a < ns; ++a) psi[a] += wq * g[static_cast<std::size_t>(a)];
        }
        if (dpsi || d2psi) {
            if (!model_->beta_f_tail_hess(x.data(), h.data()))
                throw std::logic_error("cdft::Functional: kRayWtd_NoKernel_NoQuad needs the model's beta_f_tail_hess");
            if (dpsi)
                for (std::size_t q = 0; q < ns2; ++q) dpsi[q] += wq * tau * h[q];
            if (d2psi)
                // the third derivative, by central differences of the model's Hessian: its floor is
                // macheps/h, not macheps, and it reaches the HESSIAN only (value and gradient are exact)
                // ⚠ A probe can leave the model's table box (a zero component: xc - step < 0), and then
                // beta_f_tail_hess returns false WITHOUT writing its buffer; reading it anyway used the
                // previous call's values (theory 17c4590/fee69f5, 2026-11-23).  The side that left is
                // replaced by the centre Hessian h, a one-sided difference over one step.
                for (int c = 0; c < ns; ++c) {
                    const double xc = x[static_cast<std::size_t>(c)];
                    const double step = 1e-5 * std::max(std::fabs(xc), 1e-4);
                    x[static_cast<std::size_t>(c)] = xc + step;
                    const bool up = model_->beta_f_tail_hess(x.data(), hp.data());
                    x[static_cast<std::size_t>(c)] = xc - step;
                    const bool dn = model_->beta_f_tail_hess(x.data(), hm.data());
                    x[static_cast<std::size_t>(c)] = xc;
                    if (!up && !dn)
                        throw std::logic_error("cdft::Functional: the ray's third-derivative probe left the "
                                               "model's table box on both sides");
                    const double* hi = up ? hp.data() : h.data();
                    const double* lo = dn ? hm.data() : h.data();
                    const double span = (up && dn) ? 2.0 * step : step;
                    for (std::size_t q = 0; q < ns2; ++q)
                        d2psi[q * nsz + static_cast<std::size_t>(c)] +=
                            wq * tau * tau * (hi[q] - lo[q]) / span;
                }
        }
    }
}

void Functional::wda_ca_terms(const Field& rho, const Boundary& b, Field& psi, double* f_tail) const {
    const int nc = grid_->n(), ns = n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    SmoothState st;
    smooth_state(rho, b, st);
    record_rhobar_peaks(st.bar);
    psi.assign(rho.size(), 0.0);
    Field S = grid_->make_field(ns, 0.0);
    std::vector<double> bar(nsz), ps(nsz), dps(ns2);
    Accum energy;
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = st.bar[grid_->index(k, a)];
        wda_ca_psi(bar.data(), ps.data(), dps.data(), nullptr);
        double phi = 0.0;
        for (int a = 0; a < ns; ++a) {
            const double r = rho[grid_->index(k, a)];
            phi += r * ps[static_cast<std::size_t>(a)];
            psi[grid_->index(k, a)] = ps[static_cast<std::size_t>(a)];
        }
        for (int bb = 0; bb < ns; ++bb) {
            double acc = 0.0;
            for (int l = 0; l < ns; ++l)
                acc += rho[grid_->index(k, l)] * dps[static_cast<std::size_t>(l * ns + bb)];
            S[grid_->index(k, bb)] = acc;
        }
        energy += phi;
    }
    if (f_tail) *f_tail = energy.total();
    Field adj;
    smooth_adjoint(st, S, adj);
    for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += adj[q];
}

void Functional::wda_ca_hessian(const Field& rho, const Field& v, const Boundary& vb, Field& out) const {
    const int nc = grid_->n(), ns = n_species();
    const std::size_t nsz = static_cast<std::size_t>(ns), ns2 = nsz * nsz;
    SmoothState st;
    smooth_state(rho, boundary_, st);
    Field dbar;
    smooth_tangent(st, v, dbar);
    out.assign(v.size(), 0.0);
    Field S = grid_->make_field(ns, 0.0), dS = grid_->make_field(ns, 0.0);
    std::vector<double> bar(nsz), ps(nsz), dps(ns2), d2ps(ns2 * nsz);
    for (int k = 0; k < nc; ++k) {
        for (int a = 0; a < ns; ++a) bar[static_cast<std::size_t>(a)] = st.bar[grid_->index(k, a)];
        wda_ca_psi(bar.data(), nullptr, dps.data(), d2ps.data());
        for (int a = 0; a < ns; ++a) {
            double acc = 0.0;
            for (int bb = 0; bb < ns; ++bb)
                acc += dps[static_cast<std::size_t>(a * ns + bb)] * dbar[grid_->index(k, bb)];
            out[grid_->index(k, a)] = acc;            // d psi_a . (J v)
        }
        for (int bb = 0; bb < ns; ++bb) {
            double s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int l = 0; l < ns; ++l) {
                s1 += v[grid_->index(k, l)] * dps[static_cast<std::size_t>(l * ns + bb)];
                s3 += rho[grid_->index(k, l)] * dps[static_cast<std::size_t>(l * ns + bb)];
                for (int c = 0; c < ns; ++c)
                    s2 += rho[grid_->index(k, l)]
                        * d2ps[static_cast<std::size_t>(l * ns + bb) * nsz + static_cast<std::size_t>(c)]
                        * dbar[grid_->index(k, c)];
            }
            dS[grid_->index(k, bb)] = s1 + s2;
            S[grid_->index(k, bb)] = s3;
        }
    }
    Field adj;
    smooth_adjoint(st, dS, adj);
    for (std::size_t q = 0; q < out.size(); ++q) out[q] += adj[q];
    smooth_curvature(st, S, v, out);
    (void)vb;
}

void Functional::tail_potential(const Field& rho, const Boundary& b,
                                Field& psi, double* f_quad) const {
    if (uses_cell_scalar()) {
        // mu_s = calF_{N_s} + 2 Sum_m calF_m A^m_s, and -- through f_quad, per unit
        // cell measure so value_and_gradient's final `* h` restores it -- the
        // value N psi(rhohat).  One solve for both, as for the ladder rungs.
        CellRdaEval e;
        cell_rda_evaluate(rho, e, false);
        const int ns = n_species(), nc = grid_->n();
        psi.assign(rho.size(), 0.0);
        for (int s = 0; s < ns; ++s)
            for (int k = 0; k < nc; ++k) psi[grid_->index(k, s)] = e.Fp[static_cast<std::size_t>(s)];
        for (int m = 0; m < wda_table_count(); ++m) {
            const auto mm = static_cast<std::size_t>(m);
            if (!e.live[mm]) continue;
            const double c = 2.0 * e.Fp[static_cast<std::size_t>(ns) + mm];
            for (std::size_t q = 0; q < psi.size(); ++q) psi[q] += c * e.A[mm][q];
            // A cell REGION: dPhi_m/drho_s = 2 (A^m_s - <chi, A^m_s>/V).  Zero without one.
            if (!cell_mask_.empty())
                for (int s = 0; s < ns; ++s) {
                    const double shift = c * e.amean[mm * static_cast<std::size_t>(ns) + static_cast<std::size_t>(s)];
                    for (int k = 0; k < nc; ++k) psi[grid_->index(k, s)] -= shift;
                }
        }
        if (f_quad) *f_quad = e.n_total * e.psi0 / grid_->cell_measure();
        // The coverage machinery reads the peak reference state the solver's
        // path visited; for the cell RDA that is sigma itself, and rhohat its total.
        if (peak_rhobar_.size() != static_cast<std::size_t>(ns))
            peak_rhobar_.assign(static_cast<std::size_t>(ns), 0.0);
        for (int s = 0; s < ns; ++s)
            peak_rhobar_[static_cast<std::size_t>(s)] =
                std::max(peak_rhobar_[static_cast<std::size_t>(s)], e.sigma[static_cast<std::size_t>(s)]);
        peak_rhobar_total_ = std::max(peak_rhobar_total_, e.x);
        return;
    }
    if (f_is_a_model_ray()) {
        wda_ca_terms(rho, b, psi, f_quad);
        return;
    }
    if (kernel_exact_at_every_density()) {
        if (rmix_) refree_mix_terms(rho, b, psi, f_quad);
        else wda_exact_terms(rho, b, psi, f_quad);
        return;
    }
    if (uses_field_kernel()) {
        wda_kernel_terms(rho, b, psi, f_quad);
        return;
    }
    if (f_quad) *f_quad = 0.0;
    if (!uses_bulk_kernel()) {
        tail_kernel_apply(rho, b, psi);
        return;
    }
    // RDA: psi_i = mu_i^ref + [K * (rho - rho_b)]_i.
    //
    // The reference profile is the reservoir, so Delta rho vanishes outside the
    // box by construction -- the exterior IS rho_b.  Inside a wall Delta rho is
    // -rho_b, which is right: that region really is depleted relative to the
    // reference.
    const int nc = grid_->n(), ns = n_species();
    Field d(rho.size(), 0.0);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            d[q] = rho[q] - model_->bulk_density(i);
        }
    Boundary zero = b;
    if (zero.kind == Boundary::Kind::kFixedExterior) {
        zero.lo.assign(static_cast<std::size_t>(ns), 0.0);
        zero.hi.assign(static_cast<std::size_t>(ns), 0.0);
    }
    tail_kernel_apply(d, zero, psi);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            psi[grid_->index(k, i)] += mu_tail_ref_[static_cast<std::size_t>(i)];
}

const char* name(FmtCubic c) {
    switch (c) {
        case FmtCubic::kStandard: return "standard";
        case FmtCubic::kRslt:     return "rslt";
    }
    return "?";
}

void Functional::set_fmt_cubic(FmtCubic cubic) {
    if (cubic == FmtCubic::kRslt && (scalar_coeffs_ || weights_->form() != FmtForm::kVector))
        throw std::invalid_argument(
            "cdft::Functional: the RSLT cubic is defined on the vector form only -- the scalar "
            "forms carry no |nv2| to measure the cone with");
    fmt_cubic_ = cubic;
}

bool Functional::fmt_n3_cap_allows(TailTreatment rung) {
    // Fixed quadratic tails only (theory repository d2ae674, "B": the mean-field class is covered; a
    // density-dependent kernel, a residual f_model(rhobar) read from a table, exact MSA and OZ need
    // their own global certificates, which do not exist yet).  kMfBulk_ModelBulk_dBulk's kernel is the
    // model's c_tail at the RESERVOIR density -- one finite table, fixed for the run.
    switch (rung) {
        case TailTreatment::kMfPotW_NoKernel_NoQuad:
        case TailTreatment::kMfDeltaW_NoKernel_NoQuad:
        case TailTreatment::kMfWtd_NoKernel_NoQuad:
        case TailTreatment::kMfBulk_ModelBulk_dBulk:
            return true;
        default:
            return false;
    }
}

void Functional::set_fmt_n3_cap(double cap) {
    if (cap == 0.0) { fmt_n3_cap_ = 0.0; return; }
    if (!(cap > 0.0 && cap < 1.0))
        throw std::invalid_argument("cdft::Functional: the FMT packing cap must lie in (0, 1); got "
                                    + std::to_string(cap));
    if (!(n3_wall_stiffness_ > 0.0) || !std::isfinite(n3_wall_stiffness_)
        || !std::isfinite(n3_wall_threshold_))
        throw std::invalid_argument(
            "cdft::Functional: a packing cap needs finite n3 wall parameters (stiffness > 0) -- the wall past the cap "
            "is what bounds Omega below once n3 >= 1 is allowed; without it the cap only removes the pole");
    if (n3_wall_stiffness_ * (cap - n3_wall_threshold_) > 300.0)
        throw std::invalid_argument(
            "cdft::Functional: the packing cap needs the wall to be the plain exponential up to the cap, "
            "stiffness*(cap - threshold) <= 300; got " + std::to_string(n3_wall_stiffness_ * (cap - n3_wall_threshold_))
            + " -- past 300 the wall left of the cap is its second-order continuation and the quartic join "
              "at the cap would not be continuous");
    // The quartic continuation needs a finite, strictly positive join coefficient
    // in the arithmetic actually used. A finite negative exponent can underflow
    // to zero and silently remove the wall beyond the cap.
    const double wall_at_cap = std::exp(n3_wall_stiffness_ * (cap - n3_wall_threshold_));
    if (!(wall_at_cap > 0.0) || !std::isfinite(wall_at_cap))
        throw std::invalid_argument(
            "cdft::Functional: the packing cap needs a finite positive wall value at the cap");
    if (scalar_coeffs_ || weights_->form() != FmtForm::kVector)
        throw std::invalid_argument(
            "cdft::Functional: the packing cap is implemented on the vector FMT form only, not on the "
            "scalar (KR / Laplacian) forms");
    if (!fmt_n3_cap_allows(tail_kind_))
        throw std::invalid_argument(
            std::string("cdft::Functional: the packing cap is certified only for fixed quadratic tails "
                        "(kMfPotW / kMfDeltaW / kMfWtd / kMfBulk_ModelBulk_dBulk); this rung is ")
            + name(tail_kind_));
    // Admission uses only n3, but its queries must obey the declared grid
    // shape and return finite values before any indexing or aggregation.
    const auto require_n3 = [&](const WeightedDensities& n, const char* query) {
        if (n.n != grid_->n() || n.n3.size() != static_cast<std::size_t>(grid_->n()))
            throw std::invalid_argument(std::string("cdft::Functional: packing cap ") + query
                                        + " returned an inconsistent n3 field shape");
        for (double x : n.n3)
            if (!std::isfinite(x))
                throw std::invalid_argument(std::string("cdft::Functional: packing cap ") + query
                                            + " returned non-finite n3");
    };
    // Test the reservoir itself, independent of the computational hard wall and
    // exclusion mask. bulk_profile() zeros excluded cells and the ordinary fixed
    // boundary has vacuum below the box; either can hide an overpacked reservoir.
    std::vector<double> reservoir(static_cast<std::size_t>(n_species()));
    Field uniform = grid_->make_field(n_species());
    for (int s = 0; s < n_species(); ++s) {
        reservoir[static_cast<std::size_t>(s)] = model_->bulk_density(s);
        for (int k = 0; k < grid_->n(); ++k)
            uniform[grid_->index(k, s)] = reservoir[static_cast<std::size_t>(s)];
    }
    WeightedDensities reservoir_n;
    weights_->weighted_densities(uniform,
        boundary_.kind == Boundary::Kind::kPeriodic ? Boundary::periodic() : Boundary::uniform(reservoir),
        reservoir_n);
    require_n3(reservoir_n, "uniform reservoir query");
    double bulk = 0.0;
    for (double x : reservoir_n.n3) bulk = std::max(bulk, x);
    if (!(bulk < cap))
        throw std::invalid_argument("cdft::Functional: the reservoir's own n3 (" + std::to_string(bulk)
                                    + ") is not below the packing cap (" + std::to_string(cap) + ")");
    // The lower bound past the cap (theory d2ae674, CDFT.fmt_unified_coercive) needs the frozen discrete n3
    // operator, n3 = A rho + b, to have every COLUMN sum of A positive: Sum_k dn3_k/drho_(q,s) >= v_min > 0 for
    // every free cell q and species s.  Then Sum_k n3_k >= v_min S + Sum_k b_k, so the mean, and so the max, of
    // the raw n3 grows with the total mass S and the wall sees it.  b is the exterior's fixed contribution (zero
    // in a periodic box), a finite constant that shifts the bound and does not affect the growth.  The column
    // sums are read from THIS operator (the tables as frozen, Fourier or cell; signed entries allowed) as the
    // adjoint of n3 against dphi.n3 = 1, with a zero exterior.  Cell measures enter as positive factors.
    // (Codex 2026-11-03: the first version checked ROW sums of a constant field, which equal the column sums
    // only in a periodic box.)
    {
        WeightedDensities ones;
        ones.resize(grid_->n());
        std::fill(ones.n3.begin(), ones.n3.end(), 1.0);
        const Boundary out = boundary_.kind == Boundary::Kind::kPeriodic
                                 ? Boundary::periodic()
                                 : Boundary{boundary_.kind, std::vector<double>(boundary_.lo.size(), 0.0),
                                            std::vector<double>(boundary_.hi.size(), 0.0)};
        // the exterior's fixed contribution b: sum_k b_k >= 0 is the other premise of the affine form
        // (theory 6dbe95e, CDFT.fmt_unified_affine_weight_zero_mode); b is the n3 of an empty interior
        if (boundary_.kind != Boundary::Kind::kPeriodic) {
            WeightedDensities nb;
            weights_->weighted_densities(
                Field(static_cast<std::size_t>(grid_->n()) * static_cast<std::size_t>(n_species()), 0.0),
                boundary_, nb);
            require_n3(nb, "fixed exterior query");
            double sb = 0.0;
            for (int k = 0; k < grid_->n(); ++k) sb += nb.n3[static_cast<std::size_t>(k)];
            if (!std::isfinite(sb) || !(sb >= 0.0))
                throw std::invalid_argument("cdft::Functional: the packing cap needs the exterior's total n3 "
                                            "contribution non-negative; it is " + std::to_string(sb));
        }
        Field colsum(static_cast<std::size_t>(grid_->n()) * static_cast<std::size_t>(n_species()), 0.0);
        weights_->accumulate_adjoint(ones, out, colsum);
        if (colsum.size() != uniform.size())
            throw std::invalid_argument("cdft::Functional: packing cap n3 adjoint returned an inconsistent field size");
        for (double x : colsum)
            if (!std::isfinite(x))
                throw std::invalid_argument("cdft::Functional: packing cap n3 adjoint returned a non-finite column sum");
        for (int s = 0; s < n_species(); ++s) {
            double lo = std::numeric_limits<double>::infinity();
            for (int k = 0; k < grid_->n(); ++k) lo = std::min(lo, colsum[grid_->index(k, s)]);
            if (!(lo > 0.0))
                throw std::invalid_argument("cdft::Functional: the packing cap needs every column sum of the "
                                            "frozen n3 operator positive; species " + std::to_string(s)
                                            + " has a smallest column sum of " + std::to_string(lo));
        }
    }
    fmt_n3_cap_ = cap;
}

void Functional::excess_potential(const Field& rho, Field& c) const {
    require_separable_derivative(rho, 1);
    const int nc = grid_->n(), ns = n_species();

    WeightedDensities n;
    weights_->weighted_densities(rho, boundary_, n);
    WeightedDensities n_capped;
    const WeightedDensities& nf = fmt_view(n, fmt_n3_cap_, n_capped);   // the FMT's n3 (raw when uncapped)

    WeightedDensities dphi;
    dphi.resize(nc);
    for (int k = 0; k < nc; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        if (scalar_coeffs_) {
            const PhiScalarResult r = phi_fmt_scalar(
                n.n0[kk], n.n1[kk], n.n2[kk], n.n3[kk],
                n.mM[kk], n.m3[kk], n.m2[kk], flavour_, *scalar_coeffs_);
            dphi.n0[kk] = r.d[0]; dphi.n1[kk] = r.d[1]; dphi.n2[kk] = r.d[2];
            dphi.n3[kk] = r.d[3];
            dphi.mM[kk] = r.d[4]; dphi.m3[kk] = r.d[5]; dphi.m2[kk] = r.d[6];
            dphi.n3[kk] += n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d;
            continue;
        }
        if (fmt_cubic_ == FmtCubic::kRslt) {
            rslt_phi_adjoint(nf, kk, flavour_, dphi);
        } else {
            const PhiResult r = phi_fmt(packed(nf, kk), flavour_);
            dphi.n0[kk] = r.d[0]; dphi.n1[kk] = r.d[1]; dphi.n2[kk] = r.d[2];
            dphi.n3[kk] = r.d[3];
            vector_adjoint(nf, kk, flavour_, dphi);
        }
        if (fmt_capped(n.n3[kk], fmt_n3_cap_)) dphi.n3[kk] = 0.0;   // the FMT is flat in n3 past the cap
        dphi.n3[kk] += n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d;
    }

    std::fill(c.begin(), c.end(), 0.0);
    weights_->accumulate_adjoint(dphi, boundary_, c);

    Field psi = grid_->make_field(ns, 0.0);
    tail_potential(rho, boundary_, psi);
    for (std::size_t q = 0; q < c.size(); ++q) c[q] += psi[q];

    // The residual rungs' correction is part of c^(1) too.  It was missing here, so the
    // Euler-Lagrange map this feeds had a different fixed point from the gradient's zero --
    // see `residual_correction`.
    if (has_residual()) {
        Field gsm;
        residual_correction(rho, gsm);
        for (std::size_t q = 0; q < c.size(); ++q) c[q] += gsm[q];
    }
}

void Functional::record_rhobar_peaks(const Field& bar) const {
    const int ns = model_->n_species();
    const int nc = grid_->n();
    if (peak_rhobar_.size() != static_cast<std::size_t>(ns))
        peak_rhobar_.assign(static_cast<std::size_t>(ns), 0.0);
    if (min_rhobar_.size() != static_cast<std::size_t>(ns))
        min_rhobar_.assign(static_cast<std::size_t>(ns), std::numeric_limits<double>::infinity());
    long neg = 0;
    for (int k = 0; k < nc; ++k) {
        double tot = 0.0;
        for (int i = 0; i < ns; ++i) {
            const double v = bar[grid_->index(k, i)];
            if (v < 0.0) ++neg;
            peak_rhobar_[static_cast<std::size_t>(i)] =
                std::max(peak_rhobar_[static_cast<std::size_t>(i)], v);
            // The MINIMUM, in the same pass: a weight with negative lobes can push rhobar below the
            // profile's own floor, and below zero.  See min_rhobar_seen().
            min_rhobar_[static_cast<std::size_t>(i)] =
                std::min(min_rhobar_[static_cast<std::size_t>(i)], v);
            tot += v;
        }
        // ⚠ the total is taken PER CELL and then maximised.  Summing the
        // per-species maxima would be a density no cell ever had.
        peak_rhobar_total_ = std::max(peak_rhobar_total_, tot);
        min_rhobar_total_ = std::min(min_rhobar_total_, tot);
    }
    neg_rhobar_cells_ = std::max(neg_rhobar_cells_, neg);
}

int Functional::separable_derivative_order(const Field& rho) const {
    if (!sep_weights_ || !sep_weights_->has_scalar_faces() || !uses_field_kernel()) return 2;
    const int nc = grid_->n(), ns = n_species();
    if (rho.size() != static_cast<std::size_t>(nc) * static_cast<std::size_t>(ns))
        throw std::invalid_argument("Functional: separable field size mismatch");
    if (!std::all_of(rho.begin(), rho.end(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("Functional: separable densities must be finite");
    // At Delta == 0 the coefficient kink multiplies a quadratic zero,
    // so the ordinary first derivative exists. A second-order Taylor jet
    // alone does not certify an ordinary Hessian: the gradient may fail
    // to exist on neighboring points of the same face.
    bool uniform_zero = false;
    if (tail_kind_ == TailTreatment::kMfBulk_ModelWtd_dBulk) {
        bool uniform = true;
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k)
                uniform = uniform && rho[grid_->index(k, i)] == quad_base(i);
        uniform_zero = uniform;
    }
    SmoothState state;
    // Admission is observational: nonlinear smoothing's diagnostic counter
    // belongs to actual evaluations, not this preflight.
    const auto saved = taraz_no_root_;
    try { smooth_state(rho, boundary_, state); }
    catch (...) { taraz_no_root_ = saved; throw; }
    taraz_no_root_ = saved;
    int order = 2;
    std::vector<double> point(static_cast<std::size_t>(ns));
    std::unique_ptr<bool[]> varying(new bool[static_cast<std::size_t>(ns)]);
    std::vector<bool> species_active(static_cast<std::size_t>(ns), false);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k)
            species_active[static_cast<std::size_t>(i)] = species_active[static_cast<std::size_t>(i)] || active_[grid_->index(k, i)];
    for (int k = 0; k < nc; ++k) {
        for (int i = 0; i < ns; ++i) {
            point[static_cast<std::size_t>(i)] = state.bar[grid_->index(k, i)];
            varying[static_cast<std::size_t>(i)] = tail_weight_ == TailWeight::kDelta ? active_[grid_->index(k, i)]
                : tail_weight_ == TailWeight::kSphere ? species_active[static_cast<std::size_t>(i)] : true;
        }
        order = std::min(order, sep_weights_->scalar_derivative_order_on_axes(point.data(), varying.get()));
    }
    return uniform_zero ? std::max(1, order) : order;
}

void Functional::require_separable_derivative(const Field& rho, int order) const {
    if (separable_derivative_order(rho) < order)
        throw std::domain_error("Functional: ordinary separable derivative is uncertified at a table face");
}

double Functional::value_and_gradient(const Field& rho, Field& grad) const {
    require_separable_derivative(rho, 1);
    return value_and_gradient_impl(rho, grad);
}

double Functional::value_and_gradient_impl(const Field& rho, Field& grad) const {
    const int nc = grid_->n(), ns = n_species();
    const double h = grid_->cell_measure();

    // Weighted densities and Phi, once.
    WeightedDensities n;
    weights_->weighted_densities(rho, boundary_, n);
    WeightedDensities n_capped;
    const WeightedDensities& nf = fmt_view(n, fmt_n3_cap_, n_capped);   // the FMT's n3 (raw when uncapped)

    WeightedDensities dphi;
    dphi.resize(nc);
    Accum phi_sum;
    for (int k = 0; k < nc; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        if (scalar_coeffs_) {
            const PhiScalarResult r = phi_fmt_scalar(
                n.n0[kk], n.n1[kk], n.n2[kk], n.n3[kk],
                n.mM[kk], n.m3[kk], n.m2[kk], flavour_, *scalar_coeffs_);
            dphi.n0[kk] = r.d[0]; dphi.n1[kk] = r.d[1]; dphi.n2[kk] = r.d[2];
            dphi.n3[kk] = r.d[3];
            dphi.mM[kk] = r.d[4]; dphi.m3[kk] = r.d[5]; dphi.m2[kk] = r.d[6];
            {
                const N3Wall w = n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_);
                dphi.n3[kk] += w.d;
                phi_sum += w.v;
            }
            phi_sum += r.phi;
            continue;
        }
        double phi_k;
        if (fmt_cubic_ == FmtCubic::kRslt) {
            phi_k = rslt_phi_adjoint(nf, kk, flavour_, dphi);
        } else {
            const PhiResult r = phi_fmt(packed(nf, kk), flavour_);
            dphi.n0[kk] = r.d[0]; dphi.n1[kk] = r.d[1]; dphi.n2[kk] = r.d[2];
            dphi.n3[kk] = r.d[3];
            vector_adjoint(nf, kk, flavour_, dphi);
            phi_k = r.phi;
        }
        if (fmt_capped(n.n3[kk], fmt_n3_cap_)) dphi.n3[kk] = 0.0;   // the FMT is flat in n3 past the cap
        {
            const N3Wall w = n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_);
            dphi.n3[kk] += w.d;
            phi_sum += w.v;
        }
        phi_sum += phi_k;
    }
    const double f_fmt = phi_sum.total() * h;

    // The mean field, used for BOTH the value (halved) and the gradient.
    //
    // For the kMfBulk_ModelWtd_dBulk rungs this sweep ALSO produces the quadratic energy, so
    // it is taken here rather than by a second identical sweep further down.
    Field psi = grid_->make_field(ns, 0.0);
    double fq_wda = 0.0;
    tail_potential(rho, boundary_, psi, &fq_wda);

    // The FMT part of the gradient.
    grad.assign(rho.size(), 0.0);
    weights_->accumulate_adjoint(dphi, boundary_, grad);

    // The plain mean field's energy is 1/2 Int rho psi -- over the BOX, with psi = K * rho reading the
    // pinned exterior too.  With a fixed exterior that halves the box-exterior cross term, which the
    // pair energy counts ONCE IN FULL: 1/2 (rho_box + rho_ext) K (rho_box + rho_ext) = 1/2 rho_box K
    // rho_box + rho_box K rho_ext + const.  The gradient carries psi in full and is right; the value
    // adds the missing 1/2 rho_box psi_ext, psi_ext = K * rho_ext = psi of an EMPTY box (psi is linear
    // in rho for these rungs).  Found by test_gradient_all (K1, 2026-10-20): g - dF/drho/h was
    // 1/2 K*rho_ext to 4 digits in every cell within r_cut of the exterior.
    const bool half_rho_psi = !uses_bulk_kernel()
        && !uses_field_kernel() && !kernel_exact_at_every_density() && !f_is_a_model_ray()
        && !uses_cell_scalar();
    Field psi_ext;
    if (half_rho_psi && boundary_.kind == Boundary::Kind::kFixedExterior)
        tail_kernel_apply(Field(rho.size(), 0.0), boundary_, psi_ext);

    Accum f_id, f_mf, f_ext;
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            const double r = rho[q];
            if (!active_[q]) { grad[q] = 0.0; continue; }

            f_id  += (r > 0.0) ? r * (std::log(r) - 1.0) : 0.0;
            // kMfBulk_ModelBulk_dBulk and kMfBulk_ModelWtd_dBulk both build their tail energy in their own
            // branch below -- neither is 1/2 rho psi, because psi carries a
            // reference chemical potential (both) and a self-consistency term
            // (kMfBulk_ModelWtd_dBulk) that the free energy does not.
            if (half_rho_psi)
                f_mf += 0.5 * r * (psi[q] + (psi_ext.empty() ? 0.0 : psi_ext[q]));
            f_ext += r * (bv_[q] - mu_solve(i));

            grad[q] += ((r > 0.0) ? std::log(r) : -1e300)
                     + psi[q] + bv_[q] - mu_solve(i);
        }

    // ── the residual correction, at the WEIGHTED density ─────────────────
    //
    // An ADD-ON: the mean-field tail above stays, and this supplies whatever
    // equation of state the model has that mean field does not.  Evaluated at
    // rhobar rather than rho, which is what keeps it non-local enough to be
    // worth having (the purely local version is the LDA rung, and it breaks the
    // contact theorem by 16%).
    if (has_residual()) {
        Field gsm;
        f_mf += residual_correction(rho, gsm);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                if (active_[q]) grad[q] += gsm[q];
            }
    }

    // ── the RDA tail free energy ─────────────────────────────────────────
    //
    //   f_tail = f_ref + Sum_i mu_i^ref drho_i + 1/2 Sum_i drho_i [K * drho]_i
    //
    // Over the WHOLE box, not just the free cells: inside a wall Delta rho is
    // -rho_b, which is not zero, and it couples to the free cells through K.
    // Dropping those pairs would lose exactly the cross terms that the gradient
    // (which convolves the full field) already contains -- and Omega would stop
    // being the integral of its own gradient.
    if (uses_field_kernel() && (quad_on_smoothed_fluctuation() || quad_about_zero())) {
        // f_model(bar) arrives through the residual channel against a ZERO
        // baseline; the quadratic form is all this rung adds here.  No f_ref and
        // no mu_ref: there is no expansion about rho_b to supply them.
        f_mf += fq_wda;
    } else if (uses_field_kernel()) {
        double f_ref = 0.0;
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                f_ref += 0.5 * model_->bulk_density(i) * model_->bulk_density(j)
                       * tail_->moment(i, j);
        for (int k = 0; k < nc; ++k) f_mf += f_ref;
        for (int i = 0; i < ns; ++i) {
            const double mr = mu_tail_ref_[static_cast<std::size_t>(i)];
            for (int k = 0; k < nc; ++k)
                f_mf += mr * (rho[grid_->index(k, i)] - model_->bulk_density(i));
        }
        // Already computed by the gradient sweep above -- this used to be a
        // second, identical pass over the whole ladder.
        f_mf += fq_wda;
    }

    // The cell RDA: calF, from the same evaluation that produced psi above.
    if (uses_cell_scalar()) f_mf += fq_wda;
    // kCompressSmth_ModelAllRho_dSmthSet and kRayWtd_NoKernel_NoQuad: Int Phi over the whole box, from the same sweep as their gradient
    if (kernel_exact_at_every_density() || f_is_a_model_ray()) f_mf += fq_wda;

    if (uses_bulk_kernel()) {
        // The reference free energy at rho_b, formed in the constructor: the mean field's for the
        // rungs that take f from the moment (the same sum this line used to repeat), the MODEL's
        // f_E for kModelBulk_ModelBulk_dBulk.
        const double f_ref = f_tail_ref_;
        for (int k = 0; k < nc; ++k) f_mf += f_ref;
        for (int i = 0; i < ns; ++i) {
            const double mr = mu_tail_ref_[static_cast<std::size_t>(i)];
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                const double dr = rho[q] - model_->bulk_density(i);
                f_mf += mr * dr + 0.5 * dr * (psi[q] - mr);
            }
        }
    }

    return f_fmt + (f_id.total() + f_mf.total() + f_ext.total()) * h;
}

void Functional::set_mu_shift(const std::vector<double>& shift) {
    if (!shift.empty()) {
        if (static_cast<int>(shift.size()) != n_species())
            throw std::invalid_argument("cdft::Functional::set_mu_shift: one shift per species");
        for (double s : shift)
            if (!std::isfinite(s))
                throw std::invalid_argument("cdft::Functional::set_mu_shift: a shift must be finite");
    }
    mu_shift_ = shift;
}

double Functional::value(const Field& rho) const {
    Field g;
    return value_and_gradient_impl(rho, g);
}

void Functional::euler_lagrange_map(const Field& rho, Field& rho_new) const {
    const int nc = grid_->n(), ns = n_species();
    Field c = grid_->make_field(ns, 0.0);
    excess_potential(rho, c);

    rho_new.assign(rho.size(), 0.0);
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            if (!active_[q]) { rho_new[q] = 0.0; continue; }
            const double arg = mu_solve(i) - bv_[q] - c[q];
            // exp overflow would be a runaway, not a solution; cap the argument
            // and let the residual report that we are far from converged.
            rho_new[q] = std::exp(std::min(arg, 200.0));
        }
}

void Functional::hessian_vector(const Field& rho, const Field& v, Field& out) const {
    require_separable_derivative(rho, 2);
    if (rho.size() != active_.size() || v.size() != active_.size())
        throw std::invalid_argument("Functional::hessian_vector: field or direction size mismatch");
    Field projected;
    const Field* direction = &v;
    for (std::size_t q = 0; q < v.size(); ++q)
        if (!active_[q] && v[q] != 0.0) {
            projected = v;
            for (std::size_t p = 0; p < projected.size(); ++p) if (!active_[p]) projected[p] = 0.0;
            direction = &projected;
            break;
        }
    if (&out == &rho || &out == &v) {
        Field staged;
        hessian_vector_impl(rho, *direction, staged);
        out.swap(staged);
    } else hessian_vector_impl(rho, *direction, out);
}

void Functional::hessian_vector_impl(const Field& rho, const Field& v, Field& out) const {
    const int nc = grid_->n(), ns = n_species();

    // A PERTURBATION has no exterior: the reservoir is fixed, so v vanishes
    // outside the box even when rho does not.  Using the density's own boundary
    // here would add the reservoir's contribution to a difference that has none.
    Boundary vb = boundary_;
    if (vb.kind == Boundary::Kind::kFixedExterior) {
        vb.lo.assign(static_cast<std::size_t>(ns), 0.0);
        vb.hi.assign(static_cast<std::size_t>(ns), 0.0);
    }

    // n_alpha at rho (where the Hessian is evaluated) and m_alpha of v.
    WeightedDensities n, m;
    weights_->weighted_densities(rho, boundary_, n);
    weights_->weighted_densities(v, vb, m);
    WeightedDensities n_capped;
    const WeightedDensities& nf = fmt_view(n, fmt_n3_cap_, n_capped);   // the FMT's n3 (raw when uncapped)

    // ── the Hessian, per vector COMPONENT ────────────────────────────────
    //
    // phi_fmt_hessian returns a 6x6 in the packed scalar convention, and that
    // cannot simply be relabelled: its rows 2 and 3 crossed with 5 carry the
    // packed |nv2| where the component derivative carries nv2_a, and the two
    // are not the same number.  (Nor can the mapping come from the chain rule
    // that produced `vector_adjoint`: the packing is not differentiable at the
    // uniform fluid, which is the reference state of every bulk gate.)
    //
    // But the split is clean.  With
    //
    //   Phi = -n0 ln(1-n3) + (n1 n2 - S) A(n3) + (n2^3 - 3 n2 V) phi(n3)
    //   S = nv1.nv2,  V = |nv2|^2
    //
    // every PURE SCALAR second derivative depends on the vectors only through
    // S and V -- checked term by term, the worst case being
    // d2Phi/dn3^2 = n0/(1-n3)^2 + (n1 n2 - S) A'' + (n2^3 - 3 n2 V) phi''.
    // So the 4x4 scalar block is exactly what phi_fmt_hessian gives on the
    // packed densities, and only the mixed and vector blocks are new:
    //
    //   d2Phi/dn2 dnv2_a  = -6 nv2_a phi
    //   d2Phi/dn3 dnv1_a  = -nv2_a A'
    //   d2Phi/dn3 dnv2_a  = -nv1_a A' - 6 n2 nv2_a phi'
    //   d2Phi/dnv1_a dnv2_b = -delta_ab A
    //   d2Phi/dnv2_a dnv2_b = -6 n2 phi delta_ab
    //   d2Phi/dnv1_a dnv1_b = 0
    //
    // all regular everywhere, and each written ONCE below so the symmetric
    // partner cannot drift from it.
    WeightedDensities hm;
    hm.resize(nc);
    if (scalar_coeffs_) {
        // ── the extended scalar form's component map (all scalar) ────────
        //
        // Seven densities {n0,n1,n2,n3,M,m3,m2}, no vector sector, no tensor
        // bookkeeping.  The non-zero second derivatives of
        //
        //   Phi = Phi|_{nv=0} + A_int(n3) M + b(n3) n2 m3 + c(n3) m2
        //
        // written once each, with the symmetric partner read from the same
        // variable so the two cannot drift.  A_int' = A, b' = 3 phi and
        // c' = -b are the same three ODEs the coefficient table was built on.
        for (int k = 0; k < nc; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            const AuxResult2 a2 = fmt_aux2(n.n3[kk], flavour_);
            const FmtScalarCoeffs::Value cv = scalar_coeffs_->at(n.n3[kk]);
            const double v = 1.0 - n.n3[kk];
            const double n0 = n.n0[kk], n1 = n.n1[kk], n2 = n.n2[kk];
            const double M = n.mM[kk], m3 = n.m3[kk], m2 = n.m2[kk];

            const double h03 = 1.0 / v;
            const double h12 = a2.A;
            const double h13 = a2.dA * n2;
            const double h22 = 6.0 * a2.phi * n2;
            const double h23 = a2.dA * n1 + 3.0 * a2.dphi * n2 * n2 + 3.0 * a2.phi * m3;
            const double h2m3 = cv.b;
            const double h33 = n0 / (v * v) + a2.ddA * n1 * n2 + a2.ddphi * n2 * n2 * n2
                             + a2.dA * M + 3.0 * a2.dphi * n2 * m3 - 3.0 * a2.phi * m2;
            const double h3M = a2.A;
            const double h3m3 = 3.0 * a2.phi * n2;
            const double h3m2 = -cv.b;
            // The n3 wall is a function of n3 ALONE, so d2/dn3^2 is its only
            // second derivative -- but it has to be here.  value() carries the
            // term and the gradient carries w.d; without this the Hessian is
            // the second derivative of a DIFFERENT functional, and at stiffness
            // 80 the missing piece is stiffness^2 e^x ~ 30 per cell, enough to
            // flip the sign of the smallest eigenvalue and report a spurious
            // saddle.  Gated by test_functional's finite-difference check.
            const double h33w = h33 + n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d2;

            const double e0 = m.n0[kk], e1 = m.n1[kk], e2 = m.n2[kk], e3 = m.n3[kk];
            const double eM = m.mM[kk], e3l = m.m3[kk], e2l = m.m2[kk];

            hm.n0[kk] = h03 * e3;
            hm.n1[kk] = h12 * e2 + h13 * e3;
            hm.n2[kk] = h12 * e1 + h22 * e2 + h23 * e3 + h2m3 * e3l;
            hm.n3[kk] = h03 * e0 + h13 * e1 + h23 * e2 + h33w * e3
                      + h3M * eM + h3m3 * e3l + h3m2 * e2l;
            hm.mM[kk] = h3M * e3;
            hm.m3[kk] = h2m3 * e2 + h3m3 * e3;
            hm.m2[kk] = h3m2 * e3;
        }
    } else if (fmt_cubic_ == FmtCubic::kRslt) {
        // ── RSLT: the same split, with N(n2, V) in place of n2^3 - 3 n2 V ─────
        //
        //   d2Phi/dn2^2          = N22 phi            d2Phi/dn2 dn3 = n1 A' + N2 phi'
        //   d2Phi/dn3^2          = n0/(1-n3)^2 + (n1 n2 - S) A'' + N phi''
        //   d2Phi/dn2 dnv2_a     = 2 N2V nv2_a phi
        //   d2Phi/dn3 dnv2_a     = -nv1_a A' + 2 NV nv2_a phi'
        //   d2Phi/dnv2_a dnv2_b  = (2 NV delta_ab + 4 NVV nv2_a nv2_b) phi
        //
        // and the A-sector entries unchanged.  The last line is the one new SHAPE: an
        // outer product, 4 NVV nv2_a nv2_b = outer u_a u_b (rslt_cubic).
        for (int k = 0; k < nc; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            // Past the packing cap the FMT is frozen in n3: every entry coupling n3 is zero there,
            // and only the wall (on the raw n3) keeps a d2/dn3^2.
            const bool cp = fmt_capped(n.n3[kk], fmt_n3_cap_);
            const AuxResult2 a2 = fmt_aux2(nf.n3[kk], flavour_);
            const RsltCubic c = rslt_cubic(nf, kk);
            const double v = 1.0 - nf.n3[kk];
            double v12 = 0.0;
            for (std::size_t q = 0; q < 3; ++q) v12 += n.nv1[q][kk] * n.nv2[q][kk];
            const double s12 = n.n1[kk] * n.n2[kk] - v12;

            const double h03 = cp ? 0.0 : 1.0 / v;
            const double h12 = a2.A;
            const double h13 = cp ? 0.0 : n.n2[kk] * a2.dA;
            const double h22 = c.N22 * a2.phi;
            const double h23 = cp ? 0.0 : n.n1[kk] * a2.dA + c.N2 * a2.dphi;
            const double h33 = (cp ? 0.0 : n.n0[kk] / (v * v) + s12 * a2.ddA + c.N * a2.ddphi)
                             + n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d2;

            const double e0 = m.n0[kk], e1 = m.n1[kk], e2 = m.n2[kk], e3 = m.n3[kk];
            double hs0 = h03 * e3;
            double hs1 = h12 * e2 + h13 * e3;
            double hs2 = h12 * e1 + h22 * e2 + h23 * e3;
            double hs3 = h03 * e0 + h13 * e1 + h23 * e2 + h33 * e3;

            double um = 0.0;   // u . m_v2
            for (std::size_t q = 0; q < 3; ++q) um += c.u[q] * m.nv2[q][kk];
            for (std::size_t q = 0; q < 3; ++q) {
                const double d2_v2 = 2.0 * c.N2V * n.nv2[q][kk] * a2.phi;
                const double d3_v1 = cp ? 0.0 : -n.nv2[q][kk] * a2.dA;
                const double d3_v2 = cp ? 0.0 : -n.nv1[q][kk] * a2.dA + 2.0 * c.NV * n.nv2[q][kk] * a2.dphi;

                hs2 += d2_v2 * m.nv2[q][kk];
                hs3 += d3_v1 * m.nv1[q][kk] + d3_v2 * m.nv2[q][kk];

                hm.nv1[q][kk] = d3_v1 * e3 - a2.A * m.nv2[q][kk];
                hm.nv2[q][kk] = d2_v2 * e2 + d3_v2 * e3 - a2.A * m.nv1[q][kk]
                              + a2.phi * (2.0 * c.NV * m.nv2[q][kk] + c.outer * c.u[q] * um);
            }
            hm.n0[kk] = hs0; hm.n1[kk] = hs1;
            hm.n2[kk] = hs2; hm.n3[kk] = hs3;
        }
    } else
    for (int k = 0; k < nc; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        const bool cp = fmt_capped(n.n3[kk], fmt_n3_cap_);
        PhiHessian H = phi_fmt_hessian(packed(nf, kk), flavour_);
        if (cp)   // the FMT frozen in n3 past the packing cap: no n3 row or column
            for (int a = 0; a < 4; ++a) H.h[3][a] = H.h[a][3] = 0.0;
        // Same term, same reason, as the scalar branch above.
        H.h[3][3] += n3_wall(n.n3[kk], n3_wall_threshold_, n3_wall_stiffness_, fmt_n3_cap_).d2;
        const AuxResult2 a2 = fmt_aux2(nf.n3[kk], flavour_);

        const double ms[4] = {m.n0[kk], m.n1[kk], m.n2[kk], m.n3[kk]};
        double hs[4] = {0.0, 0.0, 0.0, 0.0};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) hs[a] += H.h[a][b] * ms[b];

        const double vv = -6.0 * n.n2[kk] * a2.phi;   // d2/dnv2_a dnv2_b
        for (int c = 0; c < 3; ++c) {
            const auto cc = static_cast<std::size_t>(c);
            const double d2_v2   = -6.0 * n.nv2[cc][kk] * a2.phi;
            const double d3_v1   = cp ? 0.0 : -n.nv2[cc][kk] * a2.dA;
            const double d3_v2   = cp ? 0.0 : -n.nv1[cc][kk] * a2.dA
                                 - 6.0 * n.n2[kk] * n.nv2[cc][kk] * a2.dphi;

            hs[2] += d2_v2 * m.nv2[cc][kk];
            hs[3] += d3_v1 * m.nv1[cc][kk] + d3_v2 * m.nv2[cc][kk];

            hm.nv1[cc][kk] = d3_v1 * ms[3] - a2.A * m.nv2[cc][kk];
            hm.nv2[cc][kk] = d2_v2 * ms[2] + d3_v2 * ms[3]
                           - a2.A * m.nv1[cc][kk] + vv * m.nv2[cc][kk];
        }
        hm.n0[kk] = hs[0]; hm.n1[kk] = hs[1];
        hm.n2[kk] = hs[2]; hm.n3[kk] = hs[3];
    }

    out.assign(v.size(), 0.0);
    weights_->accumulate_adjoint(hm, boundary_, out);

    Field psi = grid_->make_field(ns, 0.0);
    tail_hessian_apply(v, vb, psi, &rho);

    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < nc; ++k) {
            const std::size_t q = grid_->index(k, i);
            if (!active_[q]) { out[q] = 0.0; continue; }
            out[q] += psi[q] + v[q] / rho[q];
        }

    // ── the residual correction's Hessian: W H_Delta W ───────────────────
    //
    // Symmetric because W is and H_Delta is.  H_Delta is a SECOND difference of
    // Delta f itself, not a difference of residual_delta_grad -- differencing an
    // already-differenced gradient costs eps/(h1 h2) ~ 1e-4 of noise, and was
    // worth 1.7e-2 in the gradient-vs-Hessian gate.
    if (fewda2_) {
        Field hv;
        fewda2_->hessian_vector(*grid_, rho, v, boundary_, adjoint_boundary(), hv);
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                if (active_[q]) out[q] += hv[q];
            }
    } else if (has_residual()) {
        Field barv, mid, sm;
        SmoothState hst;
        smooth_state(rho, boundary_, hst);
        const Field& barr = hst.bar;
        smooth_tangent(hst, v, barv);
        mid.assign(v.size(), 0.0);
        std::vector<double> cell(static_cast<std::size_t>(ns));
        std::vector<double> hcell(static_cast<std::size_t>(ns) * ns, 0.0),
                            bhcell(static_cast<std::size_t>(ns) * ns, 0.0);

        // Analytic if the model supplies it.  The BASELINE part of
        // residual_delta is subtracted here rather than asked of the model,
        // because it is this class's own construction -- and it is taken from
        // baseline_hessian() so that it cannot disagree with the baseline the
        // value and gradient actually subtract.  It did once: this line read
        // tail_->moment for both residual rungs, which is right for
        // kModelWtd_Pot_dRho_ResMf and wrong for kModelWtd_ModelBulk_dBulk_ResBulkQuad, whose baseline is the RDA's.
        //
        // The fallback below is a second difference of a scalar, whose floor is
        // macheps/h^2 -- measured 1e-04 against 1e-08 for every other rung.
        // Good enough for a Newton DIRECTION, not good enough to call the
        // Hessian verified, which is the whole reason the seam now has this.
        std::vector<double> gprobe(static_cast<std::size_t>(ns));
        for (int k = 0; k < nc; ++k) {
            for (int i = 0; i < ns; ++i)
                cell[static_cast<std::size_t>(i)] = barr[grid_->index(k, i)];
            // Derivative availability can change between weighted states.
            // Query this cell's species vector; a false Hessian result must
            // never leave a previous cell's matrix in use.
            const bool exact = model_->beta_f_tail_hess(cell.data(), hcell.data());
            if (exact) {
                baseline_hessian_matrix(cell.data(), bhcell.data());   // one blend per cell, not ns^2
                for (int a = 0; a < ns; ++a)
                    for (int c2 = 0; c2 < ns; ++c2) {
                        const double hab =
                            hcell[static_cast<std::size_t>(a) * ns + c2]
                          - bhcell[static_cast<std::size_t>(a) * ns + c2];
                        mid[grid_->index(k, a)] += hab * barv[grid_->index(k, c2)];
                    }
                continue;
            }
            // A model with an analytic GRADIENT but no Hessian (LJ + MBWR): difference the gradient.
            // Its floor is eps_g |g| / h, against eps_F |F| / h^2 for second differences of F -- and
            // LJ + MBWR's F is a difference of larger terms, noisy at ~1e-13 of F (test_gradient_all's
            // ECnoise), which left H v at 1.4e-5 against a 1e-5 gate even with the floored step below.
            // (Differencing a gradient that is ITSELF a difference is what the note above warns
            // against; an analytic one is not that.)  Symmetrised: H is.
            const bool grad_only = model_->beta_f_tail_grad(cell.data(), gprobe.data());
            if (grad_only) {
                std::vector<double> gp(static_cast<std::size_t>(ns)), gm(static_cast<std::size_t>(ns)),
                                    g0(static_cast<std::size_t>(ns)), hc(static_cast<std::size_t>(ns) * ns);
                residual_delta_grad(cell.data(), g0.data());
                for (int b = 0; b < ns; ++b) {
                    const double cb = cell[static_cast<std::size_t>(b)];
                    const double h = 1e-5 * std::max(std::fabs(cb), fd_rho_scale_);
                    const bool fwd = cb - h < 0.0;
                    cell[static_cast<std::size_t>(b)] = cb + h;
                    residual_delta_grad(cell.data(), gp.data());
                    cell[static_cast<std::size_t>(b)] = fwd ? cb + 2.0 * h : cb - h;
                    residual_delta_grad(cell.data(), gm.data());
                    cell[static_cast<std::size_t>(b)] = cb;
                    for (int a = 0; a < ns; ++a) {
                        const std::size_t ia = static_cast<std::size_t>(a);
                        hc[ia * ns + b] = fwd ? (-3.0 * g0[ia] + 4.0 * gp[ia] - gm[ia]) / (2.0 * h)
                                              : (gp[ia] - gm[ia]) / (2.0 * h);
                    }
                }
                for (int a = 0; a < ns; ++a)
                    for (int c2 = 0; c2 < ns; ++c2) {
                        const double hab = 0.5 * (hc[static_cast<std::size_t>(a) * ns + c2]
                                                + hc[static_cast<std::size_t>(c2) * ns + a]);
                        mid[grid_->index(k, a)] += hab * barv[grid_->index(k, c2)];
                    }
                continue;
            }
            // The fallback: second differences of the scalar Delta f.  The STEP is the whole question.
            // Delta f = f_model - baseline does NOT vanish at low rhobar -- the RDA baselines expand
            // about rho_b and are O(f_ref) there -- so its rounding error is ~ eps |f_ref|, and a step
            // that SHRINKS with rho -- it used to be 1e-4 max(rho, 1e-8) -- leaves a floor
            // eps |f_ref| / h^2 that grows without bound: f'' read 2e-3 off at rhobar 4e-4, 0.43 at
            // 4e-6 and 4.3 at 4e-7 for LJ + MBWR (test_gradient_all, K2, 2026-10-20).  The balanced
            // step is (eps F / f'''')^(1/4) ~ 1e-4 of the density scale, so the step is
            // 1e-4 max(|rho|, Sum rho_b), and where it would reach below zero the stencil goes
            // FORWARD (second order: no evaluation at rho < 0, where a model may have no free energy).
            // Each axis gets a first-derivative operator -- central {-h, +h} or forward {0, h, 2h} --
            // and the mixed term is their tensor product; the diagonal uses the matching
            // second-derivative stencil.
            struct Axis { double h; bool fwd; };
            std::vector<Axis> ax(static_cast<std::size_t>(ns));
            for (int a = 0; a < ns; ++a) {
                const double c = cell[static_cast<std::size_t>(a)];
                const double h = 1e-4 * std::max(std::fabs(c), fd_rho_scale_);
                ax[static_cast<std::size_t>(a)] = {h, c - h < 0.0};
            }
            auto at = [&](int a, double da, int b, double db) {
                const double ca = cell[static_cast<std::size_t>(a)], cb = cell[static_cast<std::size_t>(b)];
                cell[static_cast<std::size_t>(a)] += da;
                cell[static_cast<std::size_t>(b)] += db;
                const double val = residual_delta(cell.data());
                cell[static_cast<std::size_t>(a)] = ca;
                cell[static_cast<std::size_t>(b)] = cb;
                return val;
            };
            const double f0 = residual_delta(cell.data());
            for (int a = 0; a < ns; ++a)
                for (int c2 = 0; c2 < ns; ++c2) {
                    const Axis A = ax[static_cast<std::size_t>(a)], B = ax[static_cast<std::size_t>(c2)];
                    double hab = 0.0;
                    if (a == c2) {
                        const double h = A.h;
                        hab = A.fwd
                            ? (2.0 * f0 - 5.0 * at(a, h, a, 0.0) + 4.0 * at(a, 2.0 * h, a, 0.0)
                               - at(a, 3.0 * h, a, 0.0)) / (h * h)
                            : (at(a, h, a, 0.0) - 2.0 * f0 + at(a, -h, a, 0.0)) / (h * h);
                    } else {
                        // first-derivative operator nodes and weights (times h)
                        const double cn[2] = {-1.0, 1.0}, cw[2] = {-0.5, 0.5};
                        const double fn[3] = {0.0, 1.0, 2.0}, fw[3] = {-1.5, 2.0, -0.5};
                        const double* an = A.fwd ? fn : cn; const double* aw = A.fwd ? fw : cw;
                        const double* bn = B.fwd ? fn : cn; const double* bw = B.fwd ? fw : cw;
                        const int na = A.fwd ? 3 : 2, nb = B.fwd ? 3 : 2;
                        for (int i = 0; i < na; ++i)
                            for (int j = 0; j < nb; ++j) {
                                if (aw[i] == 0.0 || bw[j] == 0.0) continue;
                                const double val = (an[i] == 0.0 && bn[j] == 0.0)
                                    ? f0 : at(a, an[i] * A.h, c2, bn[j] * B.h);
                                hab += aw[i] * bw[j] * val;
                            }
                        hab /= A.h * B.h;
                    }
                    mid[grid_->index(k, a)] += hab * barv[grid_->index(k, c2)];
                }
        }
        smooth_adjoint(hst, mid, sm);
        // ⚠ EVALUATOR, NOT NATURE, and here the two differ in a way worth stating.  A LINEAR
        //   smoothing map has no curvature, so on the nature question kStretched would skip this
        //   block -- and mathematically it should, since its map is a plain convolution.  It stays
        //   because the general machinery computes that curvature as IDENTICALLY ZERO for
        //   (w0, 0, 0), so keeping the block cannot move a number while skipping it must be
        //   measured before it is believed.  Skipping it is an optimisation, not a correction.
        if (weight_uses_smooth_state()) {
            // curvature of the nonlinear smoothing, with S = d Delta f / d rhobar at this state
            Field gcell = grid_->make_field(ns, 0.0);
            std::vector<double> dgc(static_cast<std::size_t>(ns));
            for (int k = 0; k < nc; ++k) {
                for (int i = 0; i < ns; ++i)
                    cell[static_cast<std::size_t>(i)] = barr[grid_->index(k, i)];
                residual_delta_grad(cell.data(), dgc.data());
                for (int i = 0; i < ns; ++i) gcell[grid_->index(k, i)] = dgc[static_cast<std::size_t>(i)];
            }
            smooth_curvature(hst, gcell, v, sm);
        }
        for (int i = 0; i < ns; ++i)
            for (int k = 0; k < nc; ++k) {
                const std::size_t q = grid_->index(k, i);
                if (active_[q]) out[q] += sm[q];
            }
    }
}


bool Functional::in_domain(const Field& rho) const {
    // With the packing cap the FMT is finite at every n3 and the wall bounds Omega: n3 >= 1 is in the
    // domain (legal, not physical).  Only a non-finite n3 is out.
    if (fmt_n3_cap_ > 0.0) {
        if (!std::isfinite(max_packing(rho))) return false;
    } else if (!(max_packing(rho) < 1.0)) return false;
    if (!uses_cell_scalar()) return true;
    try {
        CellRdaEval e;
        cell_rda_evaluate(rho, e, false);
    } catch (const std::domain_error&) {
        return false;
    }
    return true;
}

double Functional::max_packing(const Field& rho) const {
    WeightedDensities n;
    weights_->weighted_densities(rho, boundary_, n);
    double worst = 0.0;
    for (int k = 0; k < grid_->n(); ++k) {
        const double v = n.n3[static_cast<std::size_t>(k)];
        if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
        worst = std::max(worst, v);
    }
    return worst;
}

std::size_t Functional::cells_with_packing_at_least(const Field& rho, double x) const {
    WeightedDensities n;
    weights_->weighted_densities(rho, boundary_, n);
    std::size_t count = 0;
    for (int k = 0; k < grid_->n(); ++k) {
        const double v = n.n3[static_cast<std::size_t>(k)];
        if (!std::isfinite(v) || v >= x) ++count;
    }
    return count;
}

double Functional::residual(const Field& rho) const {
    Field g;
    value_and_gradient(rho, g);
    return residual_norm(*this, g);
}

}  // namespace cdft
