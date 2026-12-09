#include "fmsa_bulk_model.hpp"
#include "FMSA_YK_energy_ad.hpp"
#include "FMSA_YK_energy_fast.hpp"

#include "c1_separable.hpp"
#include "../src/quadrature.hpp"

#include "FMSA_YK_free_energy.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;

// Integrate on the open smooth pieces. Evaluating the contact with a closed
// Simpson stencil can include the outer jump with a finite endpoint weight.
double physical_tail_moment(const FMSA_YK_dp& model, int i, int j) {
    const double R = model.radii(i, j);
    double outer = 0.0;
    for (int t = 0; t < model.n_tails; ++t) {
        const double z = model.z_matrices[static_cast<std::size_t>(t)](i, j);
        const double k = model.k_bare_matrices[static_cast<std::size_t>(t)](i, j);
        outer -= k * (R / z + 1.0 / (z * z));
    }
    outer *= 4.0 * kPi * model.beta;
    double total = 0.0;
    for (double rho : model.rho) total += rho;
    // The tail DCF vanishes inside a hard core in vacuum. A potential's
    // artificial inner continuation does not change that correlation limit.
    if (!(total > 1e-12)) return outer;
    const px::Pieces& pieces = model.has_empty_component
        ? model.w_red[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
        : model.closed_form_pieces(i, j);
    std::vector<double> cuts;
    for (const auto& piece : pieces)
        for (double edge : {std::fabs(piece.a), std::fabs(piece.b)})
            if (std::isfinite(edge) && edge > 0.0 && edge < R) cuts.push_back(edge);
    const auto integrand = [&](double r) { return -r * r * model.get_c1_inner(r, i, j); };
    return outer + 4.0 * kPi * quad::gl_cut(integrand, 0.0, R, cuts, 24);
}
}

FmsaBulkModel::FmsaBulkModel(FMSA_YK_dp model, TailInside inside, TailRoute route)
    : f_(std::move(model)), inside_(inside), route_(route) {}

double FmsaBulkModel::beta_u_tail(int i, int j, double r) const {
    const double R = f_.radii(i, j);
    const double rr = (r >= R) ? r
                     : (inside_ == TailInside::kZero ? 0.0 : R);
    if (rr == 0.0) return 0.0;

    double u = 0.0;
    for (int t = 0; t < f_.n_tails; ++t) {
        const std::size_t ts = static_cast<std::size_t>(t);
        const double k = f_.k_bare_matrices[ts](i, j);
        const double z = f_.z_matrices[ts](i, j);
        u -= k * std::exp(-z * (rr - R)) / rr;
    }
    return f_.beta * u;
}

double FmsaBulkModel::beta_u_tail_integral(int i, int j) const {
    // 4 pi Int_0^inf r^2 beta u dr, in closed form.
    //
    // Outside contact, for one Yukawa term,
    //   Int_R^inf r^2 (-beta k e^{-z(r-R)}/r) dr = -beta k (R/z + 1/z^2)
    // and the inside contribution is either nothing (kZero) or the flat value
    // u(R) over a sphere of radius R (kConstant).
    const double R = f_.radii(i, j);
    double total = 0.0;
    for (int t = 0; t < f_.n_tails; ++t) {
        const std::size_t ts = static_cast<std::size_t>(t);
        const double k = f_.k_bare_matrices[ts](i, j);
        const double z = f_.z_matrices[ts](i, j);
        total -= k * (R / z + 1.0 / (z * z));
    }
    double integral = 4.0 * kPi * f_.beta * total;

    if (inside_ == TailInside::kConstant)
        integral += (4.0 * kPi / 3.0) * R * R * R * beta_u_tail(i, j, 0.5 * R);

    return integral;
}

double FmsaBulkModel::kernel_of(const FMSA_YK_dp& m, int i, int j, double r) const {
    const double R = m.radii(i, j);
    if (r >= R) {
        // Outside contact MSA gives c = -beta u exactly, so this is the tail --
        // and taking it from beta_u_tail keeps the truncation and shift
        // conventions in ONE place rather than two that could drift.
        return beta_u_tail(i, j, r);
    }
    return -m.get_c1_inner(r, i, j);
}

std::vector<double> FmsaBulkModel::tail_breakpoints(int i, int j) const {
    const double R = f_.radii(i, j);
    std::vector<double> out{R};
    const px::Pieces& W = f_.has_empty_component ? f_.w_red[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                                                 : f_.closed_form_pieces(i, j);
    for (const px::Piece& p : W)
        for (const double e : {std::fabs(p.a), std::fabs(p.b)})
            if (std::isfinite(e) && e > 1e-12 * R && e < R * (1.0 - 1e-12)) out.push_back(e);
    std::sort(out.begin(), out.end());
    std::vector<double> u;
    for (const double e : out)
        if (u.empty() || e - u.back() > 1e-12 * R) u.push_back(e);
    return u;
}

double FmsaBulkModel::rda_kernel(int i, int j, double r) const {
    return kernel_of(f_, i, j, r);
}

double FmsaBulkModel::rda_kernel_at(int i, int j, double r, const double* rho) const {
    const int ns = f_.n_species;
    auto same = [&](const Vector& v) {
        if (static_cast<int>(v.size()) != ns) return false;
        for (int k = 0; k < ns; ++k)
            if (v[static_cast<std::size_t>(k)] != rho[k]) return false;
        return true;
    };

    if (same(f_.rho)) return kernel_of(f_, i, j, r);

    // In vacuum the tail DCF vanishes inside the hard core; outside it is
    // the bare potential, independent of the potential's inner continuation.
    double tot = 0.0;
    for (int k = 0; k < ns; ++k) tot += rho[k];
    if (!(tot > 1e-12)) return r >= f_.radii(i, j) ? beta_u_tail(i, j, r) : 0.0;

    if (!memo_ || !same(memo_rho_)) {
        memo_rho_.assign(rho, rho + ns);
        memo_ = std::make_unique<FMSA_YK_dp>(f_.make_at_rho(memo_rho_));
    }
    return kernel_of(*memo_, i, j, r);
}

double FmsaBulkModel::rda_kernel_integral(int i, int j) const {
    return physical_tail_moment(f_, i, j);
}

double FmsaBulkModel::rda_kernel_moment_at(int i, int j, const double* rho) const {
    const int ns = f_.n_species;
    double total = 0.0;
    for (int k = 0; k < ns; ++k) total += rho[k];
    if (!(total > 1e-12)) {
        const double R = f_.radii(i, j);
        double outer = 0.0;
        for (int t = 0; t < f_.n_tails; ++t) {
            const double z = f_.z_matrices[static_cast<std::size_t>(t)](i, j);
            const double k = f_.k_bare_matrices[static_cast<std::size_t>(t)](i, j);
            outer -= k * (R / z + 1.0 / (z * z));
        }
        return 4.0 * kPi * f_.beta * outer;
    }

    Vector rr(rho, rho + ns);
    const FMSA_YK_dp& m = [&]() -> const FMSA_YK_dp& {
        bool same = static_cast<int>(f_.rho.size()) == ns;
        for (int k = 0; same && k < ns; ++k)
            same = (f_.rho[static_cast<std::size_t>(k)] == rho[k]);
        if (same) return f_;
        bool hit = memo_ && static_cast<int>(memo_rho_.size()) == ns;
        for (int k = 0; hit && k < ns; ++k)
            hit = (memo_rho_[static_cast<std::size_t>(k)] == rho[k]);
        if (!hit) {
            memo_rho_ = rr;
            memo_ = std::make_unique<FMSA_YK_dp>(f_.make_at_rho(memo_rho_));
        }
        return *memo_;
    }();

    return physical_tail_moment(m, i, j);
}

double FmsaBulkModel::tail_excess_compr_at(const double* rho) const {
    const int ns = f_.n_species;
    // A tensor cubic restricts to a polynomial of degree at most 3*ns
    // on each density-ray cell. Split at every crossed axis knot: a single
    // Gaussian rule over the whole ray would integrate across cubic joins.
    std::vector<double> cuts;
    for (int i = 0; i < ns; ++i) {
        if (!(rho[i] > 0.0)) continue;
        for (int k = 1; k < table_nodes_; ++k) {
            const double lambda = m_tables_[0].hi(i) * k
                                / ((table_nodes_ - 1) * rho[i]);
            if (lambda > 0.0 && lambda < 1.0) cuts.push_back(lambda);
        }
    }
    std::vector<double> s(static_cast<std::size_t>(ns));
    const auto integrand = [&](double lambda) {
        for (int i = 0; i < ns; ++i) s[static_cast<std::size_t>(i)] = lambda * rho[i];
        double value = 0.0;
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) {
                const int a = std::min(i, j), b = std::max(i, j);
                const std::size_t t =
                    static_cast<std::size_t>(a) * ns + b - static_cast<std::size_t>(a) * (a + 1) / 2;
                value += rho[i] * rho[j] * m_tables_[t].value(s.data());
            }
        return (1.0 - lambda) * value;
    };
    // The extra (1-lambda) raises the degree to 3*ns+1.
    return quad::gl_cut(integrand, 0.0, 1.0, cuts, std::max(8, (3*ns+3)/2));
}

double FmsaBulkModel::tail_excess_at(const double* rho) const {
    if (route_ == TailRoute::kCompressibility) return tail_excess_compr_at(rho);
    const int ns = f_.n_species;
    Vector r(rho, rho + ns);
    double tot = 0.0;
    for (int i = 0; i < ns; ++i) tot += rho[i];

    // Delta f is O(rho^2), so the empty corner is 0 EXACTLY and there is no
    // reason to ask the model -- which at zero density would be asked to build
    // propagators for a medium that is not there.
    if (!(tot > 1e-10)) return 0.0;

    FMSAFreeEnergy fe(f_.make_at_rho(r));
    // The shell term is the LJ patch on R < r < sigma; kPureYukawa drops it so
    // the free energy is the 2YK potential and nothing else.  See TailCore.
    const double f_model = fe.betaf_outcore()
                         + (core_ == TailCore::kPureYukawa ? 0.0 : fe.betaf_incore_lj());
    double mf = 0.0;
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            mf += 0.5 * rho[i] * rho[j] * beta_u_tail_integral(i, j);
    return f_model - mf;
}

void FmsaBulkModel::ensure_moments() const {
    // Separated from build_tail_table because it is needed by callers that
    // deliberately BYPASS the table.
    //
    // ⚠ It used to live inside build_tail_table, and tail_free_energy_direct --
    // whose whole point is to skip the table -- read mf_moment_ without it.  On
    // a model whose table had not been built yet, that vector is empty, and the
    // read runs off the end.  It never fired in the probe that introduced the
    // accessor, because that probe happened to call tail_table_box first.
    if (!mf_moment_.empty()) return;
    const int ns = f_.n_species;
    mf_moment_.assign(static_cast<std::size_t>(ns) * ns, 0.0);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            mf_moment_[static_cast<std::size_t>(i) * ns + j] = beta_u_tail_integral(i, j);
}

void FmsaBulkModel::build_tail_table() const {
    if (table_done_) return;
    eta_checked_done_ = false;   // a new table has its own accuracy
    const int ns = f_.n_species;

    ensure_moments();

    // A species that is absent from the bulk still needs an axis with a
    // sensible extent, or the box degenerates; give it the mean partial
    // density.  (It cannot be inferred from the model, which has no other
    // scale for a component it does not contain.)
    double mean = 0.0;
    for (int i = 0; i < ns; ++i) mean += f_.rho[static_cast<std::size_t>(i)];
    mean /= ns;

    std::vector<int> m(static_cast<std::size_t>(ns), table_nodes_);
    std::vector<double> lo(static_cast<std::size_t>(ns), 0.0), hi(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        const double rb = f_.rho[static_cast<std::size_t>(i)];
        hi[static_cast<std::size_t>(i)] = (rb > 0.0 ? rb : mean);
    }

    // ── the box reaches a target PACKING FRACTION, not a multiple of rho_b ──
    //
    // The corner -- every species simultaneously at its maximum -- is the
    // densest point the table contains, and eta there is what decides whether
    // the spline is ever asked to EXTRAPOLATE.  A multiple of rho_b is not:
    // 6 x rho_b means a different eta at every temperature.  Measured at 170 K,
    // eta = 0.30, varying only rho_b (the pore there runs ~1e+05 x bulk, so the
    // rho_b-clamped box stops ~7000 x SHORT of the profile):
    //
    //   rho_b 2.35e-07  ->  +8.58e+04   (extrapolated: garbage, and POSITIVE)
    //   rho_b 1.00e-05  ->  -5.61e-02
    //   rho_b 1.75e-03  ->  -5.12e-02   (converged)
    //
    // The model is fine at every temperature -- a fixed-rho_b temperature scan
    // gives a smooth negative f_tail from 313 K down to 160 K.  It was the box.
    //
    // ⚠ This is the SAME failure MsaExactBulkModel::set_table_box_eta exists to
    // fix, found and written up first (SPINODAL.md A.6) and then not carried
    // across to this model.  If a third tabulated model appears, it needs this
    // too.
    //
    // Three ways to set the box, most specific first.  All three are read as a
    // corner eta, so they cannot disagree about what "far enough" means:
    //
    //   retune_tail_table    the box the solver's own path asked for, already
    //                        capped at the corner eta that function enforces
    //   set_table_box_eta    an explicit target corner eta, which REPLACES the
    //                        rho_b clamps below
    //   the default          corner eta = kTableEtaMax, but clamped to
    //                        [kTableScaleMin, kTableScaleMax] x rho_b, which is
    //                        the historical rule and what archived runs reproduce
    double eta_corner = 0.0;
    for (int i = 0; i < ns; ++i) {
        const double d = hs_diameter(i);
        eta_corner += (kPi / 6.0) * hi[static_cast<std::size_t>(i)] * d * d * d;
    }
    if (!box_hi_request_.empty()) {
        hi = box_hi_request_;
    } else {
        double scale = kTableScaleMax;
        if (table_box_eta_ > 0.0 && eta_corner > 0.0)
            scale = table_box_eta_ / eta_corner;
        else if (eta_corner > 0.0)
            // ⚠ DEFAULT CHANGED 2026-09-15 (the user's decision, CELL_RDA.md):
            // the corner packing fraction alone, with NO rho_b clamp.  The old
            // upper clamp kTableScaleMax = 6 is what truncated the box at 313 K
            // and at 170 K; the price of dropping it is a coarser grid at a
            // dilute state, which `measure_table_error()` reports honestly.
            // `set_legacy_rho_b_box(true)` restores the historical rule so an
            // archived command reproduces its archived number.
            scale = legacy_rho_b_box_
                        ? std::min(kTableScaleMax,
                                   std::max(kTableScaleMin, kTableEtaMax / eta_corner))
                        : kTableEtaMax / eta_corner;
        for (int i = 0; i < ns; ++i) hi[static_cast<std::size_t>(i)] *= scale;
    }

    // The compressibility route integrates the kernel's OWN k = 0 moment, so
    // that moment has to be tabulated on the SAME box before the free energy
    // can be assembled.  One `make_at_rho` per node -- the same count the
    // energy route already pays -- after which the ray quadrature runs entirely
    // on splines.  Doing it the other way round, calling the model inside the
    // quadrature, would cost nodes x quadrature points rebuilds instead.
    if (route_ == TailRoute::kCompressibility) {
        const std::size_t npair = static_cast<std::size_t>(ns) * (ns + 1) / 2;
        long tot_n = 1;
        for (int i = 0; i < ns; ++i) tot_n *= table_nodes_;
        std::vector<std::vector<double>> mv(npair,
            std::vector<double>(static_cast<std::size_t>(tot_n), 0.0));
        std::vector<double> rr(static_cast<std::size_t>(ns));
        for (long t = 0; t < tot_n; ++t) {
            long q = t;
            for (int i = ns - 1; i >= 0; --i) {
                const int e = static_cast<int>(q % table_nodes_);
                q /= table_nodes_;
                rr[static_cast<std::size_t>(i)] =
                    hi[static_cast<std::size_t>(i)] * e / (table_nodes_ - 1);
            }
            for (int i = 0; i < ns; ++i)
                for (int j = i; j < ns; ++j) {
                    const std::size_t p = static_cast<std::size_t>(i) * ns + j
                                        - static_cast<std::size_t>(i) * (i + 1) / 2;
                    // The EXCESS over the mean field, so that the ray integral
                    // returns Delta f directly and the mean-field add-back in
                    // beta_f_tail stays shared with the energy route.  It is
                    // a finite quantity at the origin; a constant potential
                    // continuation is cancelled by the mean-field add-back.
                    const double v = rda_kernel_moment_at(i, j, rr.data())
                                   - mf_moment_[static_cast<std::size_t>(i) * ns + j];
                    if (!std::isfinite(v))
                        throw std::runtime_error(
                            "FmsaBulkModel: the RDA kernel's k = 0 moment is not finite "
                            "at a table node -- the compressibility route integrates "
                            "this, so a hole here is a silent error in the free energy");
                    mv[p][static_cast<std::size_t>(t)] = v;
                }
        }
        m_tables_.assign(npair, TensorCubicSpline{});
        for (std::size_t p = 0; p < npair; ++p) m_tables_[p].build(m, lo, hi, mv[p]);
    }

    long total = 1;
    for (int i = 0; i < ns; ++i) total *= table_nodes_;
    std::vector<double> values(static_cast<std::size_t>(total));
    std::vector<double> r(static_cast<std::size_t>(ns));
    for (long t = 0; t < total; ++t) {
        // C order: axis 0 slowest, matching TensorCubicSpline::build.
        long q = t;
        for (int i = ns - 1; i >= 0; --i) {
            const int e = static_cast<int>(q % table_nodes_);
            q /= table_nodes_;
            r[static_cast<std::size_t>(i)] =
                hi[static_cast<std::size_t>(i)] * e / (table_nodes_ - 1);
        }
        const double v = tail_excess_at(r.data());
        if (!std::isfinite(v))
            throw std::runtime_error(
                "FmsaBulkModel: the model's tail free energy is not finite at a table "
                "node -- a hole in the table would be a silent error in every rung "
                "that reads it");
        values[static_cast<std::size_t>(t)] = v;
    }

    if (!face_clamp_) {
        tail_table_.build(m, lo, hi, values);
        if (hermite_) build_hermite_table(m, lo, hi);
        build_direct_fast();
        direct_generation_ = next_direct_generation();
        table_done_ = true;
        return;
    }

    // ── the low faces: the spline's slope there is the MODEL's ─────────────
    //
    // Delta f is O(rho^2): its gradient at the origin is zero, and along the
    // face rho_i = 0 its i-derivative is the tail chemical potential of species
    // i at infinite dilution in the others -- not zero, and not available in
    // closed form.  So the slope data are made from the model itself: a
    // one-sided difference along rho_i from the face node, at delta, delta/2
    // and delta/4, extrapolated twice (Richardson), which is exact to O(delta^3)
    // in truncation and ~1e-10 overall with delta = h_i / 100.  The origin gets
    // exactly 0 rather than a difference of two zeros.  Cost: 3 direct
    // evaluations per face node, i.e. 3 m^(ns-1) per species -- the table
    // itself costs m^ns.
    //
    // Not-a-knot on these faces leaves beta mu_ex(rho -> 0) at -8.3e-3 with the
    // default 17 nodes (T* = 0.9; see set_face_clamp).  Gated by
    // test_adapter D-12o and test_msa_adapter's reservoir limit.
    std::vector<std::vector<double>> slope(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        const std::size_t si = static_cast<std::size_t>(i);
        const long nface = total / table_nodes_;
        slope[si].assign(static_cast<std::size_t>(nface), 0.0);
        const double h = hi[si] / (table_nodes_ - 1);
        const double delta = 0.01 * h;
        for (long t = 0; t < total; ++t) {
            long q = t;
            bool on_face = true, origin = true;
            long face_index = 0, face_stride = 1;
            for (int k = ns - 1; k >= 0; --k) {
                const int e = static_cast<int>(q % table_nodes_);
                q /= table_nodes_;
                r[static_cast<std::size_t>(k)] = hi[static_cast<std::size_t>(k)] * e / (table_nodes_ - 1);
                if (k == i) { if (e != 0) on_face = false; continue; }
                face_index += e * face_stride;
                face_stride *= table_nodes_;
                if (e != 0) origin = false;
            }
            if (!on_face) continue;
            if (origin) continue;   // slope[si][0] stays exactly 0
            const double f0 = values[static_cast<std::size_t>(t)];
            double g[3];
            for (int lvl = 0; lvl < 3; ++lvl) {
                const double d = delta / (1 << lvl);
                r[si] = d;
                const double fd = tail_excess_at(r.data());
                if (!std::isfinite(fd))
                    throw std::runtime_error(
                        "FmsaBulkModel: the tail free energy is not finite next to a "
                        "face node -- the face slope cannot be measured there");
                g[lvl] = (fd - f0) / d;
            }
            r[si] = 0.0;
            const double r01 = 2.0 * g[1] - g[0], r12 = 2.0 * g[2] - g[1];
            slope[si][static_cast<std::size_t>(face_index)] = (4.0 * r12 - r01) / 3.0;
        }
    }
    tail_table_.build(m, lo, hi, values, slope);
    if (hermite_) build_hermite_table(m, lo, hi);
    build_direct_fast();
    direct_generation_ = next_direct_generation();
    table_done_ = true;
}

namespace {
/// Delta f(rho) = f_model(rho) - 1/2 rho^T mf rho as a jet at one node, NV = the species count
template <int NV>
void hermite_node(const FMSA_YK_dp& f, const double* rho, const std::vector<double>& mf, bool incore, double* out) {
    using J = ad::Jet<NV, ad::HermiteTable::K>;
    std::vector<J> r;
    for (int i = 0; i < NV; ++i) r.push_back(J::variable(rho[i], i));
    J df = fmsa::energy_route_free_energy(f, r, fmsa::EnergyRouteParts{true, incore});
    for (int i = 0; i < NV; ++i)
        for (int j = 0; j < NV; ++j) df = df - (0.5 * mf[static_cast<std::size_t>(i * NV + j)]) * (r[static_cast<std::size_t>(i)] * r[static_cast<std::size_t>(j)]);
    // derivatives (not Taylor coefficients), in the jet's order: ad::HermiteTable's node layout
    for (std::size_t q = 0; q < J::kSize; ++q) out[q] = df.derivative(J::multi(q));
    // The VALUE slot in extended precision (Codex ead9e8999): f_model and the mean-field quadratic are large and
    // nearly cancel, and the third partials carry the node values with a factor h^-3, so the double difference's
    // rounding was the dominant third-partial error (65 nodes, all five reservoir tables: 5.8e-5 -> 3.5e-6 with
    // this).  The derivative slots stay on the jet.
    std::vector<long double> rl(static_cast<std::size_t>(NV));
    for (int i = 0; i < NV; ++i) rl[static_cast<std::size_t>(i)] = static_cast<long double>(rho[i]);
    long double v = fmsa::energy_route_free_energy(f, rl, fmsa::EnergyRouteParts{true, incore});
    for (int i = 0; i < NV; ++i)
        for (int j = 0; j < NV; ++j)
            v -= 0.5L * static_cast<long double>(mf[static_cast<std::size_t>(i * NV + j)]) * rl[static_cast<std::size_t>(i)]
                 * rl[static_cast<std::size_t>(j)];
    out[0] = static_cast<double>(v);
}
}  // namespace

void FmsaBulkModel::build_hermite_table(const std::vector<int>& m, const std::vector<double>& lo,
                                        const std::vector<double>& hi) const {
    if (route_ == TailRoute::kCompressibility)
        throw std::logic_error("FmsaBulkModel: Hermite tail table on the compressibility route (refused at set_tail_hermite)");
    const int ns = f_.n_species;
    if (ns < 1 || ns > 3) throw std::invalid_argument("FmsaBulkModel: the Hermite tail table serves 1 to 3 species");
    std::size_t per = 1, total = 1;
    for (int i = 0; i < ns; ++i) { per *= ad::HermiteTable::K + 1; total *= static_cast<std::size_t>(m[static_cast<std::size_t>(i)]); }
    std::vector<double> data(total * per), r(static_cast<std::size_t>(ns));
    const bool incore = core_ != TailCore::kPureYukawa;
    for (std::size_t t = 0; t < total; ++t) {
        std::size_t q = t;
        for (int i = ns - 1; i >= 0; --i) {   // C order, axis 0 slowest
            const std::size_t mi = static_cast<std::size_t>(m[static_cast<std::size_t>(i)]);
            const std::size_t e = q % mi;
            q /= mi;
            r[static_cast<std::size_t>(i)] = lo[static_cast<std::size_t>(i)]
                + (hi[static_cast<std::size_t>(i)] - lo[static_cast<std::size_t>(i)]) * static_cast<double>(e) / static_cast<double>(mi - 1);
        }
        double* out = &data[t * per];
        if (ns == 1) hermite_node<1>(f_, r.data(), mf_moment_, incore, out);
        else if (ns == 2) hermite_node<2>(f_, r.data(), mf_moment_, incore, out);
        else hermite_node<3>(f_, r.data(), mf_moment_, incore, out);
        for (std::size_t k = 0; k < per; ++k)
            if (!std::isfinite(out[k]))
                throw std::runtime_error("FmsaBulkModel: a Hermite node datum is not finite -- the automatic "
                                         "differentiation of the energy route failed at a table node");
    }
    hermite_table_.build(m, lo, hi, std::move(data));
}

double FmsaBulkModel::tail_free_energy_direct(const double* rho) const {
    // ⚠ The compressibility route integrates the RDA moment off `m_tables_`,
    // and those are built inside build_tail_table -- so this accessor, whose
    // whole point is to SKIP the table, read an empty vector and segfaulted.
    // Exactly the failure ensure_moments() was added for, in a second place:
    // "direct" means bypassing the INTERPOLATION, not bypassing the setup the
    // model needs to answer at all. Configuration invalidation also requires
    // rebuilding these moments even when their old vector is nonempty.
    if (route_ == TailRoute::kCompressibility && !table_done_)
        build_tail_table();
    // The SAME composition beta_f_tail serves: the table holds Delta f only, so
    // the mean field has to go back on here too.  Returning tail_excess_at bare
    // would make this a different quantity, and comparing the two would then
    // "measure" a 174% table error at a point INSIDE the box.
    ensure_moments();
    const int ns = f_.n_species;
    double acc = tail_excess_at(rho);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            acc += 0.5 * rho[i] * rho[j]
                 * mf_moment_[static_cast<std::size_t>(i) * ns + j];
    return acc;
}

bool FmsaBulkModel::tail_table_box(double* lo, double* hi) const {
    build_tail_table();
    for (int i = 0; i < f_.n_species; ++i) { lo[i] = tail_table_.lo(i); hi[i] = tail_table_.hi(i); }
    return true;
}

int FmsaBulkModel::tail_ray_breaks(const double* s, std::vector<double>& taus) const {
    build_tail_table();
    taus.clear();
    const int ns = f_.n_species;
    for (int d = 0; d < ns; ++d) {
        if (!(s[d] > 0.0)) continue;
        const int m = tail_table_.nodes(d);
        const double lo = tail_table_.lo(d), h = (tail_table_.hi(d) - lo) / (m - 1);
        for (int j = 0; j < m; ++j) {
            const double t = (lo + j * h) / s[d];
            if (t >= 1.0) break;          // knots ascend, so every later one is past the ray's end
            if (t > 0.0) taus.push_back(t);
        }
    }
    return 3 * ns;
}

bool FmsaBulkModel::retune_tail_table(const double* hi) {
    build_tail_table();
    const int ns = f_.n_species;
    std::vector<double> want(static_cast<std::size_t>(ns));
    bool bigger = false;
    for (int i = 0; i < ns; ++i) {
        // never SHRINK an axis: a caller asking about one species must not cost
        // the other its coverage
        want[static_cast<std::size_t>(i)] = std::max(hi[i], tail_table_.hi(i));
        if (hi[i] > tail_table_.hi(i) * (1.0 + 1e-12)) bigger = true;
    }
    if (!bigger) return false;
    const auto eta_of = [&](const std::vector<double>& w, int i) {
        const double d = hs_diameter(i);
        return (kPi / 6.0) * w[static_cast<std::size_t>(i)] * d * d * d;
    };
    double eta_corner = 0.0;
    for (int i = 0; i < ns; ++i) eta_corner += eta_of(want, i);
    // One ceiling, in eta: the measured-accuracy limit, raised only if a caller
    // explicitly asked for a denser box through set_table_box_eta.
    const double eta_cap = std::max(kTableEtaRetuneMax, table_box_eta_);
    if (eta_corner > eta_cap)
        for (double& w : want) w *= eta_cap / eta_corner;
    bool covers = true;
    for (int i = 0; i < ns; ++i)
        if (want[static_cast<std::size_t>(i)] < hi[i] * (1.0 - 1e-12)) covers = false;

    // ── when that rule cannot cover the request: an ASYMMETRIC box ─────────
    //
    // The corner is every species at its own top at once, and a profile that enriches ONE
    // component never goes there.  Measured on the paper's kWDAfe_wn3 dense branch (IRMOF-1,
    // CH4 + CO2, 313 K): CO2's rhobar reaches eta 0.69 alone, CH4's never passes 0.095, and
    // where CO2 is past 0.5 CH4 stays below 0.032 -- the total never passes 0.693.  Yet the
    // rule above keeps CH4's axis at its default top (eta ~0.25, never shrink) and caps the
    // corner at 0.65, so CO2's axis could reach only ~0.40 and the state was answered by the
    // continued end cubic (d f / d rho_1 -12.7 kT per molecule against FMSA's -4.4).
    //
    // So, ONLY when the rule above leaves the request uncovered (every request it covers is
    // answered exactly as before, so no number that was right moves):
    //   * each axis takes what was asked, which may SHRINK it -- the callers ask for the
    //     PATH's peak per species x a margin, so that is what the state needs -- but never
    //     below the bulk state (the reservoir is evaluated on this table too), and an axis
    //     that shrank gets the slack under the corner cap back, up to its old top;
    //   * the cap is PER AXIS, at kTableEtaAxisMax, as MsaExactBulkModel learned first
    //     (a corner cap couples the axes: asking for more of one shrinks the others);
    //   * the corner keeps a safety cap, kTableEtaCornerMax, short of the pole at eta = 1;
    //   * an axis stretched past eta kTableEtaDenseAxis gets kTableNodesDense nodes (N <= 3).
    // Measured against FMSA itself on the region that branch visits (python/ftail_box_proto.py,
    // a replica gated on this table to 8e-11): with the CO2 axis to eta 0.75-0.86 and CH4 to
    // 0.10-0.12 (corner up to 0.98), 33 nodes give |d f / d rho| errors <= 0.013 kT; 17 nodes
    // give 0.3-3 kT, which is why the node count rises with the axis.
    bool dense_nodes = false;
    if (!covers) {
        for (int i = 0; i < ns; ++i) {
            double w = std::max(hi[i], 1.25 * f_.rho[static_cast<std::size_t>(i)]);
            if (!(w > 0.0)) w = tail_table_.hi(i);              // nothing known: keep the axis
            const double d = hs_diameter(i);
            const double alone = kTableEtaAxisMax / ((kPi / 6.0) * d * d * d);
            want[static_cast<std::size_t>(i)] = std::min(w, alone);
        }
        double corner = 0.0, widest = 0.0;
        for (int i = 0; i < ns; ++i) {
            corner += eta_of(want, i);
            widest = std::max(widest, eta_of(want, i));
        }
        if (corner > kTableEtaCornerMax)
            for (double& w : want) w *= kTableEtaCornerMax / corner;
        // An axis the request SHRANK gets the corner's slack back, up to its old top.  The
        // request is the path's peak so far, and a trace species' peak can be tiny: at
        // kWDAfe_wn3 desc pt01 (bulk ~0) CH4's axis came out at 1.2e-4 A^-3, and the very next
        // pass read it at 12.8 x that edge on its way to a different state.  The slack costs
        // nothing in accuracy -- the corner cap is what the 33-node table was measured to.
        double used = 0.0, deficit = 0.0;
        for (int i = 0; i < ns; ++i) {
            used += eta_of(want, i);
            const double d = hs_diameter(i);
            deficit += std::max(0.0, (kPi / 6.0) * (tail_table_.hi(i) - want[static_cast<std::size_t>(i)]) * d * d * d);
        }
        if (kTableEtaCornerMax - used > 0.0 && deficit > 0.0) {
            const double share = std::min(1.0, (kTableEtaCornerMax - used) / deficit);
            for (int i = 0; i < ns; ++i) {
                double& w = want[static_cast<std::size_t>(i)];
                if (w < tail_table_.hi(i)) w += share * (tail_table_.hi(i) - w);
            }
        }
        if (ns <= 3 && widest > kTableEtaDenseAxis && table_nodes_ < kTableNodesDense)
            dense_nodes = true;
    }
    // The cap can hand back a box no larger than the one already built (the request was past
    // the ceiling on the first retune, and asks again on every pass after it).  Rebuilding the
    // same box and re-solving changes nothing, so say "could not widen" instead -- otherwise a
    // state stuck past the ceiling spends every remaining pass on identical solves.
    bool grew = false;
    for (int i = 0; i < ns; ++i)
        if (want[static_cast<std::size_t>(i)] > tail_table_.hi(i) * (1.0 + 1e-12)) grew = true;
    if (!grew) return false;
    if (dense_nodes) table_nodes_ = kTableNodesDense;   // only with a box that is actually rebuilt
    box_hi_request_ = want;
    table_done_ = false;
    m_tables_.clear();
    build_tail_table();
    return true;
}

double FmsaBulkModel::measure_table_error() const {
    build_tail_table();
    const int ns = f_.n_species;

    long total = 1;
    for (int i = 0; i < ns; ++i) total *= (table_nodes_ - 1);
    std::vector<double> r(static_cast<std::size_t>(ns));
    double worst = 0.0, scale = 0.0;
    for (long t = 0; t < total; ++t) {
        long q = t;
        for (int i = ns - 1; i >= 0; --i) {
            const int e = static_cast<int>(q % (table_nodes_ - 1));
            q /= (table_nodes_ - 1);
            // Cell centre: the point of the cell furthest from every node.
            r[static_cast<std::size_t>(i)] =
                tail_table_.hi(i) * (e + 0.5) / (table_nodes_ - 1);
        }
        const double exact = tail_excess_at(r.data());
        worst = std::max(worst, std::fabs(table_eval(r.data(), nullptr, nullptr, nullptr) - exact));
        scale = std::max(scale, std::fabs(exact));
    }
    return scale > 0.0 ? worst / scale : worst;
}

double FmsaBulkModel::tail_table_eta_checked() const {
    build_tail_table();
    if (eta_checked_done_) return eta_checked_;
    eta_checked_done_ = true;
    eta_checked_ = std::numeric_limits<double>::quiet_NaN();
    const int ns = f_.n_species;
    if (ns > 2) return eta_checked_;
    const int m = table_nodes_, k = 2 * m - 1;
    std::vector<double> cv(static_cast<std::size_t>(ns)), step(static_cast<std::size_t>(ns)),
                        del(static_cast<std::size_t>(ns)), r(static_cast<std::size_t>(ns));
    double corner = 0.0;
    for (int i = 0; i < ns; ++i) {
        const double d = hs_diameter(i);
        cv[static_cast<std::size_t>(i)] = (kPi / 6.0) * d * d * d;
        step[static_cast<std::size_t>(i)] = (tail_table_.hi(i) - tail_table_.lo(i)) / (2.0 * (m - 1));
        // the prototype's difference step: 1e-5 of the density at eta 0.5 on that axis alone
        // Keep both samples inside even a box narrower than the default
        // density difference. Diagnostics must not create an excursion or
        // ask the physical model for a negative partial density.
        del[static_cast<std::size_t>(i)] = std::min(
            1e-5 * 0.5 / cv[static_cast<std::size_t>(i)],
            0.25 * (tail_table_.hi(i) - tail_table_.lo(i)));
        corner += cv[static_cast<std::size_t>(i)] * tail_table_.hi(i);
    }
    // indices 1 .. k-1: not the rho_i = lo faces, where a central difference steps below the box
    // (rho < 0, FMSA undefined).  The rho_i = hi faces ARE checked -- excluding them hid every miss
    // of the symmetric 0.325 box (0.6398 -> "none") -- but with the stencil shifted inward there,
    // (r, r - 2h), because a query past the box moves the spline's excursion() diagnostic, and a
    // check must not write to what the run reports.  Every query is inside the box.
    long total = 1;
    for (int i = 0; i < ns; ++i) total *= (k - 1);
    double lowest = std::numeric_limits<double>::infinity();
    for (long t = 0; t < total; ++t) {
        long q = t;
        bool node = true;
        double eta = 0.0;
        for (int i = ns - 1; i >= 0; --i) {
            const int a = 1 + static_cast<int>(q % (k - 1));
            q /= (k - 1);
            if (a % 2) node = false;
            r[static_cast<std::size_t>(i)] = tail_table_.lo(i) + a * step[static_cast<std::size_t>(i)];
            eta += cv[static_cast<std::size_t>(i)] * r[static_cast<std::size_t>(i)];
        }
        if (node || !(eta < lowest)) continue;   // a node interpolates exactly; a higher miss changes nothing
        for (int i = 0; i < ns; ++i) {
            const std::size_t ii = static_cast<std::size_t>(i);
            const double r0 = r[ii], h = del[ii];
            const double c0 = std::max(tail_table_.lo(i) + h,
                                      std::min(r0, tail_table_.hi(i) - h));
            // Clamp the final coordinates too: (hi-h)+h can exceed hi by
            // one ulp even when the projected centre is mathematically inside.
            r[ii] = std::min(tail_table_.hi(i), c0 + h);
            const double tp = table_eval(r.data(), nullptr, nullptr, nullptr), ep = tail_excess_at(r.data());
            r[ii] = std::max(tail_table_.lo(i), c0 - h);
            const double tm = table_eval(r.data(), nullptr, nullptr, nullptr), em = tail_excess_at(r.data());
            r[ii] = r0;
            const double err = std::fabs((tp - tm) - (ep - em)) / (2.0 * h);
            if (!(err <= kTableMuTol)) { lowest = eta; break; }
        }
    }
    eta_checked_ = std::isfinite(lowest) ? lowest : corner;
    return eta_checked_;
}

double FmsaBulkModel::hermite_eval_cached(const double* x, double* g, double* h, double* t) const {
    struct Slot {
        const ad::HermiteTable* table = nullptr;
        std::uint64_t generation = 0;
        std::size_t d = 0;
        bool valid = false, has_third = false;
        double x[4] = {0, 0, 0, 0}, val = 0.0, g[4] = {0, 0, 0, 0}, h[16] = {}, t[64] = {};
    };
    thread_local Slot c;
    const std::size_t d = static_cast<std::size_t>(hermite_table_.dim());
    if (d > 4) return hermite_table_.eval(x, g, h, t);
    bool hit = c.valid && c.table == &hermite_table_ && c.generation == hermite_table_.generation() && c.d == d
            && (t == nullptr || c.has_third);
    for (std::size_t a = 0; a < d && hit; ++a) hit = std::memcmp(&c.x[a], &x[a], sizeof(double)) == 0;
    if (!hit) {
        c.valid = false;   // stays invalid if eval throws
        c.val = hermite_table_.eval(x, c.g, c.h, t ? c.t : nullptr);
        c.table = &hermite_table_;
        c.generation = hermite_table_.generation();
        c.d = d;
        c.has_third = t != nullptr;
        std::memcpy(c.x, x, d * sizeof(double));
        c.valid = true;
    }
    if (g) std::memcpy(g, c.g, d * sizeof(double));
    if (h) std::memcpy(h, c.h, d * d * sizeof(double));
    if (t) std::memcpy(t, c.t, d * d * d * sizeof(double));
    return c.val;
}

namespace {
/// Delta f(rho) = f_model(rho) - 1/2 rho^T mf rho by the closed form at one point: the partials of total order 1..3
/// (g, h, t, each when non-null; per-axis order K >= the highest asked) from one jet, the value in extended precision
/// exactly as hermite_node writes a node's value slot.  Layouts: g[i], h[i*NV+j], t[(i*NV+j)*NV+k].
template <int NV, int K>
double direct_point(const FMSA_YK_dp& f, const double* rho, const std::vector<double>& mf, bool incore, double* g,
                    double* h, double* t) {
    if (g || h || t) {
        using J = ad::Jet<NV, K>;
        std::vector<J> r;
        for (int i = 0; i < NV; ++i) r.push_back(J::variable(rho[i], i));
        J df = fmsa::energy_route_free_energy(f, r, fmsa::EnergyRouteParts{true, incore});
        for (int i = 0; i < NV; ++i)
            for (int j = 0; j < NV; ++j)
                df = df - (0.5 * mf[static_cast<std::size_t>(i * NV + j)]) * (r[static_cast<std::size_t>(i)] * r[static_cast<std::size_t>(j)]);
        std::array<int, NV> k{};
        for (int i = 0; i < NV; ++i) {
            if (g) { k.fill(0); k[static_cast<std::size_t>(i)] += 1; g[i] = df.derivative(k); }
            for (int j = 0; j < NV; ++j) {
                if (h) {
                    k.fill(0); k[static_cast<std::size_t>(i)] += 1; k[static_cast<std::size_t>(j)] += 1;
                    h[i * NV + j] = df.derivative(k);
                }
                if (t)
                    for (int l = 0; l < NV; ++l) {
                        k.fill(0); k[static_cast<std::size_t>(i)] += 1; k[static_cast<std::size_t>(j)] += 1;
                        k[static_cast<std::size_t>(l)] += 1;
                        t[(i * NV + j) * NV + l] = df.derivative(k);
                    }
            }
        }
    }
    std::vector<long double> rl(static_cast<std::size_t>(NV));
    for (int i = 0; i < NV; ++i) rl[static_cast<std::size_t>(i)] = static_cast<long double>(rho[i]);
    long double v = fmsa::energy_route_free_energy(f, rl, fmsa::EnergyRouteParts{true, incore});
    for (int i = 0; i < NV; ++i)
        for (int j = 0; j < NV; ++j)
            v -= 0.5L * static_cast<long double>(mf[static_cast<std::size_t>(i * NV + j)]) * rl[static_cast<std::size_t>(i)]
                 * rl[static_cast<std::size_t>(j)];
    return static_cast<double>(v);
}

template <int NV>
double direct_dispatch_k(const FMSA_YK_dp& f, const void* fast, const double* rho, const std::vector<double>& mf,
                         bool incore, double* g, double* h, double* t) {
    // the third partials, when asked, from the reference template; they fill t ONLY, so the value, gradient and
    // Hessian at a point never depend on whether its third partials were asked first (checks P2)
    if (t) direct_point<NV, 3>(f, rho, mf, incore, nullptr, nullptr, t);
    // value, gradient and Hessian: fmsa::EnergyRouteFast on the dedicated second-order jet (the reference
    // template's function, agreeing with it to rounding: test_fmsa_direct FD-7), minus the mean field's exact
    // quadratic
    using J = fmsa::Jet2<NV>;
    std::array<J, NV> r;
    for (int i = 0; i < NV; ++i) r[static_cast<std::size_t>(i)] = J::variable(rho[i], i);
    const J fe = (*static_cast<const fmsa::EnergyRouteFast<NV>*>(fast))(r.data());
    double v = fe.v;
    for (int i = 0; i < NV; ++i) {
        if (g) {
            g[i] = fe.g[static_cast<std::size_t>(i)];
            for (int j = 0; j < NV; ++j) g[i] -= mf[static_cast<std::size_t>(i * NV + j)] * rho[j];
        }
        for (int j = 0; j < NV; ++j) {
            v -= 0.5 * mf[static_cast<std::size_t>(i * NV + j)] * rho[i] * rho[j];
            if (h) h[i * NV + j] = fe.hess(i, j) - mf[static_cast<std::size_t>(i * NV + j)];
        }
    }
    return v;
}

template <int NV>
void direct_fourth_point(const FMSA_YK_dp& f, const double* rho, const std::vector<double>& mf, bool incore, double* out) {
    using J = ad::Jet<NV, 4>;
    std::vector<J> r;
    for (int i = 0; i < NV; ++i) r.push_back(J::variable(rho[i], i));
    J df = fmsa::energy_route_free_energy(f, r, fmsa::EnergyRouteParts{true, incore});
    // the mean-field quadratic has no fourth partials: nothing to subtract
    (void)mf;
    std::array<int, NV> k{};
    for (int i = 0; i < NV; ++i)
        for (int j = 0; j < NV; ++j)
            for (int l = 0; l < NV; ++l)
                for (int n = 0; n < NV; ++n) {
                    k.fill(0);
                    k[static_cast<std::size_t>(i)] += 1; k[static_cast<std::size_t>(j)] += 1;
                    k[static_cast<std::size_t>(l)] += 1; k[static_cast<std::size_t>(n)] += 1;
                    out[((i * NV + j) * NV + l) * NV + n] = df.derivative(k);
                }
}
}  // namespace

std::uint64_t FmsaBulkModel::next_direct_generation() {
    // process-wide, as ad::HermiteTable::generation: a per-instance count would let a new model that reuses a
    // destroyed one's address (a stack slot in a loop, a recycled heap block) match the old one's cache slot
    // (checks P1, 2026-11-27: an incore=2yk model returned the lj model's value, 1.9 % off)
    static std::atomic<std::uint64_t> counter{0};
    return ++counter;
}

double FmsaBulkModel::direct_eval_cached(const double* x, double* g, double* h, double* t) const {
    struct Slot {
        const FmsaBulkModel* model = nullptr;
        std::uint64_t generation = 0;
        std::size_t d = 0;
        bool valid = false, has_third = false;
        double x[3] = {0, 0, 0}, val = 0.0, g[3] = {0, 0, 0}, h[9] = {}, t[27] = {};
    };
    thread_local Slot c;
    const int ns = f_.n_species;
    if (ns < 1 || ns > 3) throw std::invalid_argument("FmsaBulkModel: closed-form f_tail evaluation serves 1 to 3 species");
    const std::size_t d = static_cast<std::size_t>(ns);
    const bool incore = core_ != TailCore::kPureYukawa;
    bool hit = c.valid && c.model == this && c.generation == direct_generation_ && c.d == d && (t == nullptr || c.has_third);
    for (std::size_t a = 0; a < d && hit; ++a) hit = std::memcmp(&c.x[a], &x[a], sizeof(double)) == 0;
    if (!hit) {
        c.valid = false;   // stays invalid if the evaluation throws
        double* tt = t ? c.t : nullptr;
        const void* fast = direct_fast_.get();
        if (ns == 1) c.val = direct_dispatch_k<1>(f_, fast, x, mf_moment_, incore, c.g, c.h, tt);
        else if (ns == 2) c.val = direct_dispatch_k<2>(f_, fast, x, mf_moment_, incore, c.g, c.h, tt);
        else c.val = direct_dispatch_k<3>(f_, fast, x, mf_moment_, incore, c.g, c.h, tt);
        for (std::size_t q = 0; q < d * d; ++q)
            if (!std::isfinite(c.h[q]) || (q < d && !std::isfinite(c.g[q])))
                throw std::runtime_error("FmsaBulkModel: the closed-form f_tail (automatic differentiation of the "
                                         "energy route) is not finite at a queried density");
        if (!std::isfinite(c.val))
            throw std::runtime_error("FmsaBulkModel: the closed-form f_tail is not finite at a queried density");
        c.model = this;
        c.generation = direct_generation_;
        c.d = d;
        c.has_third = t != nullptr;
        std::memcpy(c.x, x, d * sizeof(double));
        c.valid = true;
    }
    if (g) std::memcpy(g, c.g, d * sizeof(double));
    if (h) std::memcpy(h, c.h, d * d * sizeof(double));
    if (t) std::memcpy(t, c.t, d * d * d * sizeof(double));
    return c.val;
}

void FmsaBulkModel::build_direct_fast() const {
    direct_fast_.reset();
    if (!direct_) return;
    const fmsa::EnergyRouteParts parts{true, core_ != TailCore::kPureYukawa};
    switch (f_.n_species) {
        case 1: direct_fast_ = std::make_shared<const fmsa::EnergyRouteFast<1>>(f_, parts); break;
        case 2: direct_fast_ = std::make_shared<const fmsa::EnergyRouteFast<2>>(f_, parts); break;
        case 3: direct_fast_ = std::make_shared<const fmsa::EnergyRouteFast<3>>(f_, parts); break;
        default: throw std::invalid_argument("FmsaBulkModel: closed-form f_tail evaluation serves 1 to 3 species");
    }
}

void FmsaBulkModel::direct_fourth(const double* x, double* out) const {
    const bool incore = core_ != TailCore::kPureYukawa;
    const int ns = f_.n_species;
    if (ns == 1) direct_fourth_point<1>(f_, x, mf_moment_, incore, out);
    else if (ns == 2) direct_fourth_point<2>(f_, x, mf_moment_, incore, out);
    else if (ns == 3) direct_fourth_point<3>(f_, x, mf_moment_, incore, out);
    else throw std::invalid_argument("FmsaBulkModel: closed-form f_tail evaluation serves 1 to 3 species");
}

std::optional<double> FmsaBulkModel::beta_f_tail(const double* rho) const {
    build_tail_table();
    const int ns = f_.n_species;
    // The table carries Delta f = f_model - f_meanfield; the seam wants f_model
    // itself, so the mean field -- exact, and exactly quadratic -- goes back on.
    double acc = table_eval(rho, nullptr, nullptr, nullptr);
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j)
            acc += 0.5 * rho[i] * rho[j] * mf_moment_[static_cast<std::size_t>(i) * ns + j];
    return acc;
}

namespace {
/// Corners plus the centre of the box.  The basis moves with density only by entries
/// appearing and disappearing, so a handful of samples spanning the box captures the
/// union; sampling the whole grid would cost a solve per node for a question whose
/// answer is a small set.
std::vector<std::vector<double>> box_probes(const double* lo, const double* hi, int ns) {
    std::vector<std::vector<double>> out;
    const std::size_t corners = std::size_t{1} << ns;
    for (std::size_t c = 0; c < corners; ++c) {
        std::vector<double> r(static_cast<std::size_t>(ns));
        for (int d = 0; d < ns; ++d)
            r[static_cast<std::size_t>(d)] = ((c >> d) & 1) ? hi[d] : lo[d];
        out.push_back(r);
    }
    std::vector<double> mid(static_cast<std::size_t>(ns));
    for (int d = 0; d < ns; ++d) mid[static_cast<std::size_t>(d)] = 0.5 * (lo[d] + hi[d]);
    out.push_back(mid);
    return out;
}

const px::Pieces& coefficient_pieces(const FMSA_YK_dp& state, int i, int j) {
    // The reduced object is W/sqrt(rho_i rho_j), formed analytically.
    // At positive pair density keep the original representation unchanged.
    const auto& pieces = state.rho[static_cast<std::size_t>(i)] == 0.0
                      || state.rho[static_cast<std::size_t>(j)] == 0.0
        ? state.w_red : state.w_pieces;
    return pieces.at(static_cast<std::size_t>(i)).at(static_cast<std::size_t>(j));
}
}  // namespace

bool FmsaBulkModel::separable_basis(const double* rho_lo, const double* rho_hi,
                                    int i, int j,
                                    std::vector<SeparableBasisFn>& out) const {
    out.clear();
    const int ns = f_.n_species;
    if (!rho_lo || !rho_hi || i < 0 || j < 0 || i >= ns || j >= ns)
        throw std::invalid_argument("FmsaBulkModel::separable_basis: invalid box pointer or pair");
    for (int d = 0; d < ns; ++d)
        if (!std::isfinite(rho_lo[d]) || !std::isfinite(rho_hi[d])
            || rho_lo[d] < 0.0 || rho_hi[d] < rho_lo[d])
            throw std::invalid_argument("FmsaBulkModel::separable_basis: finite nonnegative box required");
    for (const auto& r : box_probes(rho_lo, rho_hi, ns)) {
        const FMSA_YK_dp m = f_.make_at_rho(r);
        std::vector<fmsa_sep::BasisFn> local;
        for (const auto& piece : coefficient_pieces(m, i, j))
            for (const auto& term : piece.terms)
                for (std::size_t k = 0; k < term.poly.size(); ++k)
                    local.push_back({piece.a, piece.b, term.alpha, static_cast<int>(k)});
        for (const fmsa_sep::BasisFn& b : local) {
            bool have = false;
            for (const SeparableBasisFn& g : out)
                have = have || (g.a == b.a && g.b == b.b
                             && g.alpha == b.alpha && g.power == b.power);
            if (!have) out.push_back({b.a, b.b, b.alpha, b.power});
        }
    }
    return !out.empty();
}

bool FmsaBulkModel::separable_coefficients(const double* rho_lo, const double* rho_hi,
                                           int i, int j, const double* rho,
                                           double* out) const {
    // Same memoised rebuild `rda_kernel_at` uses: the coefficients are the model's own
    // at THIS density, and asking for them at another one has to solve there.
    const int ns = f_.n_species;
    if (!rho || !out || i < 0 || j < 0 || i >= ns || j >= ns)
        throw std::invalid_argument("FmsaBulkModel::separable_coefficients: invalid query pointer or pair");
    for (int d = 0; d < ns; ++d)
        if (!std::isfinite(rho[d]) || rho[d] < 0.0)
            throw std::invalid_argument("FmsaBulkModel::separable_coefficients: finite nonnegative densities required");
    auto same = [&](const Vector& v) {
        if (static_cast<int>(v.size()) != ns) return false;
        for (int k = 0; k < ns; ++k)
            if (v[static_cast<std::size_t>(k)] != rho[k]) return false;
        return true;
    };
    const FMSA_YK_dp* m = &f_;
    if (!same(f_.rho)) {
        if (!memo_ || !same(memo_rho_)) {
            Vector next_rho(rho, rho + ns);
            auto next_model = std::make_unique<FMSA_YK_dp>(f_.make_at_rho(next_rho));
            memo_rho_.swap(next_rho);
            memo_.swap(next_model);
        }
        m = memo_.get();
    }
    // ── ALIGNED ON THE REPORTED BASIS, zero-filled ──────────────────────
    //
    // Writing this model's own coefficient vector straight into `out` overflows it:
    // px trims trailing zero coefficients, so the COUNT moves with density -- 208..212
    // over a scan of 201 densities -- while `out` was sized from `separable_basis`,
    // which answered at one density.  Measured the direct way: heap corruption.
    //
    // So the contract is that `out` is indexed by the basis this model REPORTS, and an
    // entry this density does not produce is zero.  An entry it produces that the
    // reported basis does not have would mean the two disagree, and that is an error
    // rather than something to drop.
    std::vector<fmsa_sep::BasisFn> here;
    std::vector<double> c;
    for (const auto& piece : coefficient_pieces(*m, i, j))
        for (const auto& term : piece.terms)
            for (std::size_t k = 0; k < term.poly.size(); ++k) {
                here.push_back({piece.a, piece.b, term.alpha, static_cast<int>(k)});
                c.push_back(term.poly[k] * std::exp(-term.alpha * piece.a));
            }
    std::vector<SeparableBasisFn> refb;
    separable_basis(rho_lo, rho_hi, i, j, refb);
    std::vector<fmsa_sep::BasisFn> ref;
    for (const SeparableBasisFn& b : refb) ref.push_back({b.a, b.b, b.alpha, b.power});
    std::vector<double> result(ref.size(), 0.0);
    for (std::size_t q = 0; q < here.size(); ++q) {
        std::size_t hit = ref.size();
        for (std::size_t z = 0; z < ref.size(); ++z)
            if (ref[z].a == here[q].a && ref[z].b == here[q].b
                && ref[z].alpha == here[q].alpha && ref[z].power == here[q].power) {
                hit = z;
                break;
            }
        if (hit == ref.size())
            throw std::runtime_error(
                "FmsaBulkModel::separable_coefficients: this density produces a basis "
                "function the reported basis does not have, so the two do not describe "
                "the same decomposition");
        result[hit] += c[q];
    }
    // ── the NORMALISATION: c1 = Sum_m c_m [B(r) - B(-r)] / (2 pi sqrt(rho_i rho_j) r) ──
    //
    // The basis function the engine transforms is h_m = [B(r) - B(-r)]/(2 pi r), so the
    // coefficient multiplying it is c_m / sqrt(rho_i rho_j) at THIS density.  Leaving the
    // root out (with the 2/k missing from the store) made the separable rung's kernel 84%
    // wrong. At a zero pair density coefficient_pieces already supplies the
    // analytic reduced expression, so no quotient is performed.
    const double ri = rho[i], rj = rho[j];
    if (ri > 0.0 && rj > 0.0) {
        const double norm = 1.0 / std::sqrt(ri * rj);
        for (double& value : result) value *= norm;
    }
    if (!std::all_of(result.begin(), result.end(), [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("FmsaBulkModel::separable_coefficients: non-finite normalized coefficients");
    std::copy(result.begin(), result.end(), out);
    return true;
}

bool FmsaBulkModel::beta_f_tail_grad(const double* rho, double* grad) const {
    build_tail_table();
    const int ns = f_.n_species;
    table_eval(rho, grad, nullptr, nullptr);
    for (int k = 0; k < ns; ++k)
        for (int j = 0; j < ns; ++j)
            grad[k] += rho[j] * mf_moment_[static_cast<std::size_t>(k) * ns + j];
    return true;
}

bool FmsaBulkModel::beta_f_tail_hess(const double* rho, double* hess) const {
    build_tail_table();
    const int ns = f_.n_species;
    table_eval(rho, nullptr, hess, nullptr);
    for (int k = 0; k < ns; ++k)
        for (int l = 0; l < ns; ++l)
            hess[static_cast<std::size_t>(k) * ns + l] +=
                mf_moment_[static_cast<std::size_t>(k) * ns + l];
    return true;
}

bool FmsaBulkModel::beta_f_tail_third_piece(const double* rho, double* third) const {
    build_tail_table();
    table_eval(rho, nullptr, nullptr, third);
    // The restored mean-field term is quadratic and has no third partials.
    return true;
}

bool FmsaBulkModel::beta_f_tail_fourth_piece(const double* rho, double* fourth) const {
    build_tail_table();
    if (direct_) { direct_fourth(rho, fourth); return true; }
    if (!hermite_) return false;   // the C^2 cubic spline has no fourth derivative of its own pieces worth reading
    hermite_table_.fourth(rho, fourth);
    // The restored mean-field term is quadratic and has no fourth partials.
    return true;
}

bool FmsaBulkModel::beta_f_tail_third_join(const double* rho) const {
    build_tail_table();
    if (direct_) return false;   // the closed form is smooth: no knot to join across
    return hermite_ ? hermite_table_.has_third_join(rho) : tail_table_.has_third_join(rho);
}

double FmsaBulkModel::fmsa_bulk_pressure() const {
    return FMSAFreeEnergy(f_).get_pressure();
}

double FmsaBulkModel::fmsa_bulk_free_energy() const {
    return FMSAFreeEnergy(f_).get_total_free_energy_density();
}

bool mixture_weight_matches_model(const MixtureWeightFile& K, const FMSA_YK_dp& f, std::string* why) {
    if (why) why->clear();
    const auto say = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    const int ns = f.n_species;
    if (K.ns != ns)
        return say("the weight is for " + std::to_string(K.ns) + " species, the model has "
                   + std::to_string(ns));
    if (ns != 2) return say("the exported LJ model identity is binary");
    if (!K.has_model() || (K.dfix != 0 && K.dfix != 1))
        return say("the weight's LJ model identity is missing or incomplete");
    for (const auto* values : {&K.sigma, &K.siglj, &K.eps, &f.sigma, &f.sig_pure, &f.eps_pure}) {
        if (values->size() != static_cast<std::size_t>(ns)) return say("model identity vector shape");
        for (double x : *values)
            if (!(x > 0.0) || !std::isfinite(x)) return say("model identity needs positive finite parameters");
    }
    if (!(K.tstar > 0.0) || !std::isfinite(K.tstar) || !(f.tstar > 0.0) || !std::isfinite(f.tstar))
        return say("model identity needs positive finite temperatures");
    for (int i = 0; i < ns; ++i) {
        const auto q = static_cast<std::size_t>(i);
        const double d = f.sigma[q];
        if (std::fabs(K.sigma[q] - d) > 1e-6 * d)
            return say("diameter " + std::to_string(i) + ": the weight has "
                       + std::to_string(K.sigma[q]) + ", the model " + std::to_string(d));
    }
    if (std::fabs(K.tstar - f.tstar) > 1e-9 * std::max(1.0, f.tstar))
        return say("T*: the weight has " + std::to_string(K.tstar) + ", the model " + std::to_string(f.tstar));
    for (int i = 0; i < ns; ++i) {
        const auto q = static_cast<std::size_t>(i);
        if (std::fabs(K.siglj[q] - f.sig_pure[q]) > 1e-6)
            return say("sigma_LJ " + std::to_string(i) + ": the weight has "
                       + std::to_string(K.siglj[q]) + ", the model " + std::to_string(f.sig_pure[q]));
        if (std::fabs(K.eps[q] - f.eps_pure[q]) > 1e-6)
            return say("eps " + std::to_string(i) + ": the weight has "
                       + std::to_string(K.eps[q]) + ", the model " + std::to_string(f.eps_pure[q]));
    }
    // The legacy model record describes the standard LJ two-Yukawa fit. Its
    // sigma/epsilon labels alone cannot identify a different/custom tail.
    // Compare resolved coefficients, so explicit defaults and equivalent core
    // construction histories remain admissible.
    if (f.n_tails != 2 || f.z_matrices.size() != 2 || f.k_bare_matrices.size() != 2)
        return say("the model identity does not describe a standard LJ two-Yukawa tail");
    const auto same = [](double got, double expected) {
        return std::isfinite(got) && std::isfinite(expected)
            && std::fabs(got - expected) <= 2e-12 * std::max(1.0, std::fabs(expected));
    };
    for (std::size_t t = 0; t < 2; ++t)
        if (f.z_matrices[t].rows() != ns || f.z_matrices[t].cols() != ns
            || f.k_bare_matrices[t].rows() != ns || f.k_bare_matrices[t].cols() != ns)
            return say("model tail signature shape");
    const auto standard_order = [&](bool swapped) {
        for (std::size_t t = 0; t < 2; ++t) {
            const auto actual = swapped ? 1 - t : t;
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < ns; ++j) {
                    const auto a = static_cast<std::size_t>(i), b = static_cast<std::size_t>(j);
                    const double sigma = 0.5 * (f.sig_pure[a] + f.sig_pure[b]);
                    const double epsilon = std::sqrt(f.eps_pure[a] * f.eps_pure[b]);
                    const double radius = 0.5 * (f.sigma[a] + f.sigma[b]);
                    const double rate = (t == 0 ? 2.9637 : 14.0167) / sigma;
                    const double amplitude = (t == 0 ? 1.0 : -1.0) * 2.1714 * sigma * epsilon
                                           * std::exp(rate * (sigma - radius));
                    if (!same(f.z_matrices[actual](i,j), rate) || !same(f.k_bare_matrices[actual](i,j), amplitude))
                        return false;
                }
        }
        return true;
    };
    // Tail labels are not physical identity: swap rates and amplitudes together.
    if (!standard_order(false) && !standard_order(true))
        return say("the model's actual Yukawa tail differs from the exported LJ identity");
    return true;
}

}  // namespace cdft
