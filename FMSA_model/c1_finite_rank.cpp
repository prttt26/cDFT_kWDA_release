#include "c1_finite_rank.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <map>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fmsa_frk {
namespace {

constexpr double kPi = 3.14159265358979323846;
const double kInf = std::numeric_limits<double>::infinity();

}  // namespace

// ── pieces helpers ──────────────────────────────────────────────────────────

px::Pieces clip(const px::Pieces& f, double lo, double hi) {
    px::Pieces out;
    for (const px::Piece& p : f) {
        const double a2 = std::max(p.a, lo), b2 = std::min(p.b, hi);
        if (b2 > a2 + 1e-13) out.push_back(px::Piece{a2, b2, p.terms});
    }
    std::sort(out.begin(), out.end(), [](const px::Piece& x, const px::Piece& y) { return x.a < y.a; });
    return out;
}

px::Pieces reflect(const px::Pieces& f) {
    px::Pieces out;
    for (const px::Piece& p : f) {
        std::vector<px::Term> terms;
        for (const px::Term& t : p.terms) {
            px::Poly q(t.poly.size());
            for (std::size_t k = 0; k < t.poly.size(); ++k) q[k] = (k % 2) ? -t.poly[k] : t.poly[k];
            px::add_term(terms, -t.alpha, q);
        }
        out.push_back(px::Piece{std::isfinite(p.b) ? -p.b : -kInf, -p.a, std::move(terms)});
    }
    std::sort(out.begin(), out.end(), [](const px::Piece& x, const px::Piece& y) { return x.a < y.a; });
    return out;
}

namespace {

double factorial_ratio(int n, int m) {   // n!/(n-m)!
    double r = 1.0;
    for (int q = 0; q < m; ++q) r *= static_cast<double>(n - q);
    return r;
}

// Int_a^b t^n e^{-al t} sin(k t) dt  (k > 0; b = inf needs al > 0)
double int_tn_exp_sin(int n, double al, double k, double a, double b) {
    const std::complex<double> w(al, -k);
    auto anti = [&](double x) -> std::complex<double> {
        if (std::isinf(x)) {
            if (!(al > 0.0)) throw std::invalid_argument("fmsa_frk: growing exponential on an infinite piece");
            return {0.0, 0.0};
        }
        std::complex<double> tot(0.0, 0.0), wp = w;
        for (int m = 0; m <= n; ++m) {
            tot += factorial_ratio(n, m) * std::pow(x, n - m) / wp;
            wp *= w;
        }
        return -std::exp(-w * x) * tot;
    };
    return (anti(b) - anti(a)).imag();
}

// Int_a^b t^n e^{-al t} dt
double int_tn_exp(int n, double al, double a, double b) {
    if (al == 0.0) {
        if (std::isinf(b)) throw std::invalid_argument("fmsa_frk: polynomial on an infinite piece");
        return (std::pow(b, n + 1) - std::pow(a, n + 1)) / (n + 1);
    }
    auto anti = [&](double x) -> double {
        if (std::isinf(x)) return 0.0;
        double s = 0.0, ap = al;
        for (int m = 0; m <= n; ++m) {
            s += factorial_ratio(n, m) * std::pow(x, n - m) / ap;
            ap *= al;
        }
        return -std::exp(-al * x) * s;
    };
    return anti(b) - anti(a);
}

}  // namespace

double pieces_moment(const px::Pieces& C) {
    double out = 0.0;
    for (const px::Piece& p : C)
        for (const px::Term& t : p.terms)
            for (std::size_t n = 0; n < t.poly.size(); ++n)
                if (t.poly[n] != 0.0)
                    out += t.poly[n] * 2.0 * int_tn_exp(static_cast<int>(n) + 1, t.alpha, p.a, p.b);
    return out;
}

double pieces_tmoment(const px::Pieces& C, double lo, double hi, int s) {
    double out = 0.0;
    for (const px::Piece& p : C) {
        const double a = std::max(p.a, lo), b = std::min(p.b, hi);
        if (!(b > a)) continue;
        for (const px::Term& t : p.terms)
            for (std::size_t n = 0; n < t.poly.size(); ++n)
                if (t.poly[n] != 0.0) out += t.poly[n] * int_tn_exp(static_cast<int>(n) + s, t.alpha, a, b);
    }
    return out;
}

double pieces_hat(const px::Pieces& C, double k) {
    k = std::fabs(k);
    if (C.empty()) return 0.0;
    if (k == 0.0) return pieces_moment(C);
    double span = 0.0;
    for (const px::Piece& p : C)
        span = std::max(span, std::isfinite(p.b) ? std::fabs(p.b) : std::fabs(p.a) + 1.0);
    const bool big = k >= 0.5 / span;
    double out = 0.0;
    for (const px::Piece& p : C)
        for (const px::Term& t : p.terms)
            for (std::size_t n = 0; n < t.poly.size(); ++n) {
                const double cn = t.poly[n];
                if (cn == 0.0) continue;
                if (big) {
                    out += cn * (2.0 / k) * int_tn_exp_sin(static_cast<int>(n), t.alpha, k, p.a, p.b);
                } else {
                    double acc = 0.0, fact = 1.0, kp = 1.0;   // fact = (2j+1)!, kp = k^{2j}
                    for (int j = 0; j < 14; ++j) {
                        if (j > 0) {
                            fact *= static_cast<double>((2 * j) * (2 * j + 1));
                            kp *= k * k;
                        }
                        acc += ((j % 2) ? -1.0 : 1.0) * kp / fact
                             * int_tn_exp(static_cast<int>(n) + 2 * j + 1, t.alpha, p.a, p.b);
                    }
                    out += cn * 2.0 * acc;
                }
            }
    return out;
}

// ── keys ────────────────────────────────────────────────────────────────────

std::string Key::label() const {
    std::ostringstream s;
    switch (kind) {
        case KeyKind::kLinB: s << "LinB[" << A << "] z=" << rate; return s.str();
        case KeyKind::kLinG: s << "LinG[" << A << "] z=" << rate; return s.str();
        case KeyKind::kQuadBB: s << "QuadBB z=" << rate; return s.str();
        case KeyKind::kQuadBG: s << "QuadBG z=" << rate; return s.str();
        case KeyKind::kQuadGG: s << "QuadGG z=" << rate; return s.str();
        default: break;
    }
    const char* kn = kind == KeyKind::kT2 ? "T2" : kind == KeyKind::kT3 ? "T3"
                   : kind == KeyKind::kT23 ? "T23" : "T4";
    s << kn << "[" << A << B << "] z=" << rate << " ";
    for (int q = 0; q < nX; ++q) s << "X";
    for (int q = 0; q < nY; ++q) s << "Y";
    return s.str();
}

FiniteRankC1::FiniteRankC1(const FMSA_YK_dp& ref, Basis basis)
    : basis_(basis), ns_(ref.n_species), nt_(ref.n_tails), beta_(ref.beta), R_(ref.radii), lam_(ref.lambdas),
      sigma_(ref.sigma), z_(ref.z_matrices), kbare_(ref.k_bare_matrices) {
    if (ns_ > kMaxSpecies) throw std::invalid_argument("fmsa_frk: too many species for the jet");
    for (const auto& Z : z_)
        for (int i = 0; i < ns_; ++i)
            for (int j = 0; j < ns_; ++j)
                if (Z(i, j) > 0.0 && std::find(rates_.begin(), rates_.end(), Z(i, j)) == rates_.end())
                    rates_.push_back(Z(i, j));
    std::sort(rates_.begin(), rates_.end());
    if (basis_ == Basis::kChannels) {
        build_channels_();
        precompute_();
        return;
    }

    const auto pX = [&](int i, int m) {
        const double R = R_(i, m);
        // R (-u-R) + (-u-R)^2/2 in increasing powers of u
        return px::Pieces{px::Piece{-R, -lam_(i, m), {px::Term{0.0, {-R * R + 0.5 * R * R, -R + R, 0.5}}}}};
    };
    const auto pY = [&](int i, int m) {
        const double R = R_(i, m), si = sigma_[static_cast<std::size_t>(i)],
                     sm = sigma_[static_cast<std::size_t>(m)];
        // (si sm/2)(-u-R) + sm (-u-R)^2/2
        return px::Pieces{px::Piece{-R, -lam_(i, m),
                                    {px::Term{0.0, {-(si * sm / 2) * R + 0.5 * sm * R * R,
                                                    -(si * sm / 2) + sm * R, 0.5 * sm}}}}};
    };
    const auto p = [&](int a, int i, int m) { return a == 0 ? pX(i, m) : pY(i, m); };
    const auto odd_core = [](const px::Pieces& W, double R) {
        return px::scale_add(clip(W, 0.0, R), clip(reflect(W), 0.0, R), -1.0);
    };

    const auto add = [&](KeyKind kind, int A, int B, double z, int nX, int nY, int i, int j,
                         const px::Pieces& W, double sign) {
        if ((kind == KeyKind::kT2 || kind == KeyKind::kT3) && A == B) kind = KeyKind::kT23;
        auto it = std::find_if(keys_.begin(), keys_.end(), [&](const Key& k) {
            return k.kind == kind && k.A == A && k.B == B && k.rate == z && k.nX == nX && k.nY == nY;
        });
        if (it == keys_.end()) {
            Key k;
            k.kind = kind;
            k.A = A;
            k.B = B;
            k.rate = z;
            k.nX = nX;
            k.nY = nY;
            k.core.assign(static_cast<std::size_t>(ns_ * ns_), px::Pieces{});
            keys_.push_back(std::move(k));
            it = keys_.end() - 1;
        }
        const px::Pieces C = odd_core(W, R_(i, j));
        px::Pieces& slot = it->core[static_cast<std::size_t>(i * ns_ + j)];
        slot = px::scale_add(slot, C, sign);
    };

    for (int A = 0; A < ns_; ++A)
        for (int B = 0; B < ns_; ++B)
            for (double z : rates_) {
                const double RAB = R_(A, B);
                const px::Pieces E{px::Piece{RAB, kInf, {px::Term{z, {std::exp(z * RAB)}}}}};
                for (int a = 0; a < 2; ++a) {
                    // px::convolve supports a semi-infinite SECOND operand; convolution commutes
                    for (int j = 0; j < ns_; ++j)
                        add(KeyKind::kT2, A, B, z, a == 0, a == 1, A, j, px::convolve(p(a, j, B), E), -1.0);
                    for (int i = 0; i < ns_; ++i)
                        add(KeyKind::kT3, A, B, z, a == 0, a == 1, i, B, px::convolve(p(a, i, A), E), -1.0);
                }
                const int monos[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
                for (const auto& ab : monos) {
                    const int nX = (ab[0] == 0) + (ab[1] == 0), nY = 2 - nX;
                    for (int i = 0; i < ns_; ++i) {
                        const px::Pieces PE = px::convolve(p(ab[0], i, A), E);
                        for (int j = 0; j < ns_; ++j)
                            add(KeyKind::kT4, A, B, z, nX, nY, i, j, px::convolve(p(ab[1], j, B), PE), +1.0);
                    }
                }
            }
    // drop keys whose every accumulated kernel vanished
    std::vector<Key> kept;
    for (Key& k : keys_) {
        bool any = false;
        for (const px::Pieces& c : k.core) any = any || !c.empty();
        if (any) kept.push_back(std::move(k));
    }
    keys_ = std::move(kept);
    precompute_();
}

namespace {

// Solve (I - M D) X = M in place of Python's np.linalg.solve(eye - M * rho[None, :], M).
// N <= kMaxSpecies; `X` holds M on entry and the solution on exit; `A` is workspace.
template <class S>
void solve_ntilde(S* X, S* A, const S* rho, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            A[i * N + j] = S(i == j ? 1.0 : 0.0) - X[i * N + j] * rho[j];
    for (int c = 0; c < N; ++c) {
        int piv = c;
        for (int r = c + 1; r < N; ++r)
            if (std::fabs(value_of(A[r * N + c])) > std::fabs(value_of(A[piv * N + c]))) piv = r;
        if (piv != c)
            for (int q = 0; q < N; ++q) {
                std::swap(A[c * N + q], A[piv * N + q]);
                std::swap(X[c * N + q], X[piv * N + q]);
            }
        for (int r = 0; r < N; ++r) {
            if (r == c) continue;
            const S f = A[r * N + c] / A[c * N + c];
            for (int q = 0; q < N; ++q) {
                A[r * N + q] = A[r * N + q] - f * A[c * N + q];
                X[r * N + q] = X[r * N + q] - f * X[c * N + q];
            }
        }
    }
    for (int r = 0; r < N; ++r) {
        const S d = A[r * N + r];
        for (int q = 0; q < N; ++q) X[r * N + q] = X[r * N + q] / d;
    }
}

}  // namespace

void FiniteRankC1::precompute_() {
    const int N = ns_;
    const std::size_t nr = rates_.size();
    const auto ridx = [&](double z) {
        for (std::size_t q = 0; q < nr; ++q)
            if (rates_[q] == z) return q;
        throw std::logic_error("fmsa_frk: rate not in the rate list");
    };
    pairs_.clear();
    rix_.assign(static_cast<std::size_t>(nt_), {});
    kc_.assign(static_cast<std::size_t>(nt_), {});
    for (int t = 0; t < nt_; ++t) {
        const Eigen::MatrixXd& zp = z_[static_cast<std::size_t>(t)];
        const Eigen::MatrixXd& kb = kbare_[static_cast<std::size_t>(t)];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                rix_[t][i * N + j] = zp(i, j) > 0.0 ? static_cast<int>(ridx(zp(i, j))) : -1;
                kc_[t][i * N + j] = 2.0 * kPi * beta_ * kb(i, j);
            }
        for (int m = 0; m < N; ++m)
            for (int n = 0; n < N; ++n) {
                const double zv = zp(m, n);
                if (!(zv > 0.0)) continue;
                TailPair tp;
                tp.t = t;
                tp.m = m;
                tp.n = n;
                for (int i = 0; i < N; ++i) {
                    const double zs = zv * sigma_[i];
                    tp.p1[i] = (1.0 - zs - std::exp(-zs)) / (zv * zv);
                    tp.p2[i] = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (zv * zv * zv);
                    for (int j = 0; j < N; ++j) {
                        tp.eneg[i * N + j] = std::exp(-zv * lam_(i, j));
                        tp.epos[i * N + j] = std::exp(zv * lam_(i, j));
                    }
                }
                pairs_.push_back(tp);
            }
    }
    key_eval_.clear();
    if (basis_ != Basis::kKeys) return;
    key_eval_.resize(keys_.size());
    for (std::size_t p = 0; p < keys_.size(); ++p) {
        const Key& k = keys_[p];
        KeyEval& e = key_eval_[p];
        e.slot = static_cast<std::size_t>(k.A * N + k.B) * nr + ridx(k.rate);
        e.nX = k.nX;
        e.nY = k.nY;
        switch (k.kind) {
            case KeyKind::kT2: e.r0 = k.B; break;
            case KeyKind::kT3:
            case KeyKind::kT23: e.r0 = k.A; break;
            case KeyKind::kT4: e.r0 = k.A; e.r1 = k.B; break;
            // the channel kinds carry no row/column species here (listed, not defaulted, so -Wswitch
            // still flags a new kind)
            case KeyKind::kLinB:
            case KeyKind::kLinG:
            case KeyKind::kQuadBB:
            case KeyKind::kQuadBG:
            case KeyKind::kQuadGG: break;
        }
    }
}

// ── the rank-law channels ───────────────────────────────────────────────────

void FiniteRankC1::build_channels_() {
    const int N = ns_;
    std::array<double, kMaxSpecies> d{};
    for (int i = 0; i < N; ++i) d[i] = sigma_[static_cast<std::size_t>(i)];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (std::fabs(R_(i, j) - 0.5 * (d[i] + d[j])) > 1e-14 * R_(i, j)
                || std::fabs(lam_(i, j) - 0.5 * (d[j] - d[i])) > 1e-14 * R_(i, j))
                throw std::invalid_argument("fmsa_frk: the channel basis needs additive diameters, R_ij = (d_i + d_j)/2");
    const auto odd_core = [](const px::Pieces& W, double R) {
        return px::scale_add(clip(W, 0.0, R), clip(reflect(W), 0.0, R), -1.0);
    };
    // hB_i = u^2/2 - d_i^2/8, hG_i = -u/2 - d_i/4 on [-d_i/2, d_i/2]
    std::vector<px::Pieces> hB(static_cast<std::size_t>(N)), hG(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        const double h = 0.5 * d[i];
        hB[i] = {px::Piece{-h, h, {px::Term{0.0, {-0.5 * h * h, 0.0, 0.5}}}}};
        hG[i] = {px::Piece{-h, h, {px::Term{0.0, {-0.5 * h, -0.5}}}}};
    }
    const std::size_t NN = static_cast<std::size_t>(N * N);
    for (const double z : rates_) {
        // the group's amplitude matrix: every pole slot of every tail at this rate
        Eigen::MatrixXd K = Eigen::MatrixXd::Zero(N, N);
        for (int t = 0; t < nt_; ++t)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    if (z_[static_cast<std::size_t>(t)](i, j) == z)
                        K(i, j) += 2.0 * kPi * beta_ * kbare_[static_cast<std::size_t>(t)](i, j);
        const double kmax = K.cwiseAbs().maxCoeff();
        if (!(kmax > 0.0)) continue;
        if ((K - K.transpose()).cwiseAbs().maxCoeff() > 1e-14 * kmax)
            throw std::invalid_argument("fmsa_frk: a rate group's amplitude matrix is not symmetric");
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (K + K.transpose()));
        const double emax = es.eigenvalues().cwiseAbs().maxCoeff();
        ChannelGroup grp;
        grp.z = z;
        grp.first = keys_.size();
        for (int a = 0; a < N; ++a) {
            const double ev = es.eigenvalues()(a);
            if (!(std::fabs(ev) > 1e-12 * emax)) continue;
            std::array<double, kMaxSpecies> c{};
            for (int i = 0; i < N; ++i) c[i] = es.eigenvectors()(i, a) * std::sqrt(std::fabs(ev));
            grp.c.push_back(c);
            grp.sgn.push_back(ev > 0.0 ? 1.0 : -1.0);
        }
        for (int i = 0; i < N; ++i) {
            const double zs = z * d[i];
            const double phi1 = (1.0 - zs - std::exp(-zs)) / (z * z);
            const double phi2 = (1.0 - zs + 0.5 * zs * zs - std::exp(-zs)) / (z * z * z);
            grp.Bv[i] = 0.5 * d[i] * phi1 + phi2;
            grp.Gv[i] = 0.5 * phi1;
        }
        // PB[j N + i] = hB_j * E_{d_i/2} (and PG): the delta of species i against the smooth part of species j
        std::vector<px::Pieces> PB(NN), PG(NN), QBB(NN), QBG(NN), QGB(NN), QGG(NN);
        const px::Pieces E0{px::Piece{0.0, kInf, {px::Term{z, {1.0}}}}};
        std::vector<px::Pieces> hBE(static_cast<std::size_t>(N)), hGE(static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j) {
            hBE[j] = px::convolve(hB[j], E0);
            hGE[j] = px::convolve(hG[j], E0);
        }
        for (int i = 0; i < N; ++i) {
            const double s = 0.5 * d[i];
            const px::Pieces Es{px::Piece{s, kInf, {px::Term{z, {std::exp(z * s)}}}}};
            for (int j = 0; j < N; ++j) {
                PB[j * N + i] = px::convolve(hB[j], Es);
                PG[j * N + i] = px::convolve(hG[j], Es);
                QBB[i * N + j] = px::convolve(hB[i], hBE[j]);
                QBG[i * N + j] = px::convolve(hB[i], hGE[j]);
                QGB[i * N + j] = px::convolve(hG[i], hBE[j]);
                QGG[i * N + j] = px::convolve(hG[i], hGE[j]);
            }
        }
        const auto push = [&](KeyKind kind, int a, const std::function<px::Pieces(int, int)>& W) {
            Key k;
            k.kind = kind;
            k.A = a;
            k.B = -1;
            k.rate = z;
            k.core.assign(NN, px::Pieces{});
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) k.core[static_cast<std::size_t>(i * N + j)] = odd_core(W(i, j), R_(i, j));
            keys_.push_back(std::move(k));
        };
        const auto lin = [&](const std::vector<px::Pieces>& P, const std::array<double, kMaxSpecies>& c) {
            return [&P, &c, N](int i, int j) {
                return px::scale_add(px::scale_add({}, P[j * N + i], -c[i]), P[i * N + j], -c[j]);
            };
        };
        for (std::size_t a = 0; a < grp.c.size(); ++a) {
            push(KeyKind::kLinB, static_cast<int>(a), lin(PB, grp.c[a]));
            push(KeyKind::kLinG, static_cast<int>(a), lin(PG, grp.c[a]));
        }
        const auto& Bv = grp.Bv;
        const auto& Gv = grp.Gv;
        push(KeyKind::kQuadBB, -1, [&](int i, int j) {
            return px::scale_add(px::scale_add(QBB[i * N + j], PB[j * N + i], -Bv[i]), PB[i * N + j], -Bv[j]);
        });
        push(KeyKind::kQuadBG, -1, [&](int i, int j) {
            px::Pieces W = px::scale_add(QBG[i * N + j], QGB[i * N + j], 1.0);
            W = px::scale_add(W, PG[j * N + i], -Bv[i]);
            W = px::scale_add(W, PB[i * N + j], -Gv[j]);
            W = px::scale_add(W, PB[j * N + i], -Gv[i]);
            return px::scale_add(W, PG[i * N + j], -Bv[j]);
        });
        push(KeyKind::kQuadGG, -1, [&](int i, int j) {
            return px::scale_add(px::scale_add(QGG[i * N + j], PG[j * N + i], -Gv[i]), PG[i * N + j], -Gv[j]);
        });
        chan_.push_back(std::move(grp));
    }
}

template <class S>
void FiniteRankC1::channel_scalars_(const S* rho, S* out, const std::size_t* which, std::size_t count) const {
    const int N = ns_;
    S xi2(0.0), xi3(0.0);
    for (int k = 0; k < N; ++k) {
        const double s = sigma_[static_cast<std::size_t>(k)];
        xi2 = xi2 + rho[k] * (s * s);
        xi3 = xi3 + rho[k] * (s * s * s);
    }
    const S vac = 1.0 - (kPi / 6.0) * xi3;
    const S X = (2.0 * kPi) / vac;
    const S Y = (kPi * kPi) * xi2 / (vac * vac);
    thread_local std::vector<S> all;
    all.resize(keys_.size());
    for (const ChannelGroup& grp : chan_) {
        // w = c + s_B B + s_G G,  s_B = X mu0 + Y mu1,  s_G = X mu1,  mu0 = rho.w,  mu1 = (rho d).w:  a 2x2 solve
        S rB0(0.0), rB1(0.0), rG0(0.0), rG1(0.0);
        for (int m = 0; m < N; ++m) {
            const double dm = sigma_[static_cast<std::size_t>(m)];
            rB0 = rB0 + rho[m] * grp.Bv[m];
            rB1 = rB1 + rho[m] * (dm * grp.Bv[m]);
            rG0 = rG0 + rho[m] * grp.Gv[m];
            rG1 = rG1 + rho[m] * (dm * grp.Gv[m]);
        }
        const S a00 = 1.0 - X * rB0;
        const S a01 = 0.0 - (Y * rB0 + X * rG0);
        const S a10 = 0.0 - X * rB1;
        const S a11 = 1.0 - (Y * rB1 + X * rG1);
        const S det = a00 * a11 - a01 * a10;
        S qBB(0.0), qBG(0.0), qGG(0.0);
        const std::size_t nd = grp.c.size();
        for (std::size_t a = 0; a < nd; ++a) {
            S c0(0.0), c1(0.0);
            for (int m = 0; m < N; ++m) {
                c0 = c0 + rho[m] * grp.c[a][m];
                c1 = c1 + rho[m] * (sigma_[static_cast<std::size_t>(m)] * grp.c[a][m]);
            }
            const S mu0 = (a11 * c0 - a01 * c1) / det;
            const S mu1 = (a00 * c1 - a10 * c0) / det;
            const S sB = X * mu0 + Y * mu1;
            const S sG = X * mu1;
            const double sg = grp.sgn[a];
            all[grp.first + 2 * a] = sg * sB;
            all[grp.first + 2 * a + 1] = sg * sG;
            qBB = qBB + sg * (sB * sB);
            qBG = qBG + sg * (sB * sG);
            qGG = qGG + sg * (sG * sG);
        }
        all[grp.first + 2 * nd] = qBB;
        all[grp.first + 2 * nd + 1] = qBG;
        all[grp.first + 2 * nd + 2] = qGG;
    }
    for (std::size_t q = 0; q < count; ++q) out[q] = all[which ? which[q] : q];
}

template <class S>
void FiniteRankC1::scalars_(const S* rho, S* out, const std::size_t* which, std::size_t count) const {
    if (basis_ == Basis::kChannels) {
        channel_scalars_(rho, out, which, count);
        return;
    }
    const int N = ns_;
    const std::size_t nr = rates_.size();
    S xi2(0.0), xi3(0.0);
    for (int k = 0; k < N; ++k) {
        const double s = sigma_[static_cast<std::size_t>(k)];
        xi2 = xi2 + rho[k] * (s * s);
        xi3 = xi3 + rho[k] * (s * s * s);
    }
    const S vac = 1.0 - (kPi / 6.0) * xi3;
    const S X = (2.0 * kPi) / vac;
    const S Y = (kPi * kPi) * xi2 / (vac * vac);
    std::array<S, kMaxSpecies * kMaxSpecies> Q0, M, W;
    std::array<S, kMaxSpecies> Qpp;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            Q0[i * N + j] = X * R_(i, j) + (Y * 0.5) * (sigma_[i] * sigma_[j]);
    for (int j = 0; j < N; ++j) Qpp[j] = X + Y * sigma_[j];

    // per-thread scratch, sized on first use; every entry read below is written first
    thread_local std::vector<S> amp, Atab;
    amp.assign(static_cast<std::size_t>(N * N) * nr, S(0.0));   // [(i N + j) nr + q]
    Atab.resize(static_cast<std::size_t>(N * N * N * N));        // [(m N + n) N^2 + i N + j]

    std::size_t next_pair = 0;
    for (int t = 0; t < nt_; ++t) {
        for (; next_pair < pairs_.size() && pairs_[next_pair].t == t; ++next_pair) {
            const TailPair& tp = pairs_[next_pair];
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    M[i * N + j] = (Q0[i * N + j] * tp.p1[i] + Qpp[j] * tp.p2[i]) * tp.eneg[i * N + j];
            solve_ntilde(M.data(), W.data(), rho, N);
            const std::size_t base = static_cast<std::size_t>(tp.m * N + tp.n) * N * N;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) Atab[base + i * N + j] = M[i * N + j] * tp.epos[i * N + j];
        }
        const auto A = [&](int m, int n, int i, int j) -> const S& {
            return Atab[static_cast<std::size_t>(m * N + n) * N * N + static_cast<std::size_t>(i * N + j)];
        };
        const auto& rx = rix_[t];
        const auto& K = kc_[t];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                const std::size_t row = static_cast<std::size_t>(i * N + j) * nr;
                if (rx[i * N + j] >= 0) {
                    S& sl = amp[row + rx[i * N + j]];
                    sl = sl + K[i * N + j];
                }
                for (int nn = 0; nn < N; ++nn)
                    if (rx[i * N + nn] >= 0) {
                        S& sl = amp[row + rx[i * N + nn]];
                        sl = sl + A(i, nn, j, nn) * rho[nn] * K[i * N + nn];
                    }
                for (int mm = 0; mm < N; ++mm)
                    if (rx[mm * N + j] >= 0) {
                        S& sl = amp[row + rx[mm * N + j]];
                        sl = sl + A(mm, j, i, mm) * rho[mm] * K[mm * N + j];
                    }
                for (int mm = 0; mm < N; ++mm)
                    for (int nn = 0; nn < N; ++nn)
                        if (rx[mm * N + nn] >= 0) {
                            S& sl = amp[row + rx[mm * N + nn]];
                            sl = sl + A(mm, nn, i, mm) * A(mm, nn, j, nn) * rho[mm] * rho[nn] * K[mm * N + nn];
                        }
            }
    }

    for (std::size_t q = 0; q < count; ++q) {
        const KeyEval& e = key_eval_[which ? which[q] : q];
        S b = amp[e.slot];
        for (int c = 0; c < e.nX; ++c) b = b * X;
        for (int c = 0; c < e.nY; ++c) b = b * Y;
        if (e.r0 >= 0) b = b * rho[e.r0];
        if (e.r1 >= 0) b = b * rho[e.r1];
        out[q] = b;
    }
}

namespace {
// ---- closed-form ray integrals (FiniteRankC1::ray_integrals; perf_kwda 2026-11-26) ----
// The series of P^-m, P = 1 - beta tau - alpha tau^2: c_0 = 1, c_1 = m beta,
//   c_{n+1} = [beta (n + m) c_n + alpha (n - 1 + 2m) c_{n-1}] / (n + 1),
// and R[m-1][k] = Int_0^1 tau^k P^-m = Sum_n c_n / (k + n + 1).  |c_n| <= C(n + 2m - 1, 2m - 1) pm^n, pm the largest
// |reciprocal root| of P; terms are summed until that bound's tail is below 1e-18.
// kRayMmax / kRayKmax 6 / 14 since 2026-11-27 (ray_F_high's fourth-order jet; was 4 / 10): larger arrays only, the
// lower orders' arithmetic is unchanged
constexpr int kRayMmax = 6, kRayKmax = 14, kRayMaxTerms = 2000;
/// 1/j for j = 0 .. kRayMaxTerms + kRayKmax + 1 (entry 0 unused): the series multiplies instead of dividing
const double* ray_reciprocals() {
    static const std::vector<double> inv = [] {
        std::vector<double> v(kRayMaxTerms + kRayKmax + 2 * kRayMmax + 2, 0.0);   // n + 1 + ktop at most
        for (std::size_t j = 1; j < v.size(); ++j) v[j] = 1.0 / static_cast<double>(j);
        return v;
    }();
    return inv.data();
}
bool ray_series_table(double alpha, double beta, int mmax, int kmax, double max_p, double R[kRayMmax][kRayKmax]) {
    // The series only for the top power m = mmax, on k = 0 .. kmax + 2 (mmax - 1); each lower power from the identity
    // P^-(m-1) = P^-m P:  R_{k,m-1} = R_{k,m} - beta R_{k+1,m} - alpha R_{k+2,m}  (no division; P ~ 1 at low packing)
    const double* inv = ray_reciprocals();
    const double disc = beta * beta + 4.0 * alpha;
    const double pm = disc >= 0.0 ? 0.5 * (std::fabs(beta) + std::sqrt(disc)) : std::sqrt(std::fabs(alpha));
    if (!(pm <= max_p)) return false;   // also refuses NaN
    if (pm > 0.25) {
        // higher packing: P(1) is small and the identity below cancels (measured up to 1e-13 at eta 0.6); sum every
        // power's own series instead (5e-15 there)
        for (int mm = 1; mm <= mmax; ++mm) {
            double* acc = R[mm - 1];
            for (int k = 0; k <= kmax; ++k) acc[k] = inv[k + 1];
            double cp = 1.0, cc = mm * beta, bd = 1.0;
            for (int n = 1;; ++n) {
                bd *= pm * (n + 2 * mm - 1) * inv[n];
                const double* iv = inv + n + 1;
                for (int k = 0; k <= kmax; ++k) acc[k] += cc * iv[k];
                const double ratio = pm * (n + 2 * mm) * inv[n + 1];
                if (ratio < 1.0 && bd * ratio < 1e-18 * (1.0 - ratio)) break;
                if (n >= kRayMaxTerms) return false;
                const double cn = (beta * (n + mm) * cc + alpha * (n - 1 + 2 * mm) * cp) * inv[n + 1];
                cp = cc;
                cc = cn;
            }
        }
        return true;
    }
    const int m = mmax, ktop = kmax + 2 * (mmax - 1);
    double top[kRayKmax + 2 * kRayMmax];
    for (int k = 0; k <= ktop; ++k) top[k] = inv[k + 1];
    double c_prev = 1.0, c = m * beta, bound = 1.0;   // bound: C(n + 2m - 1, 2m - 1) pm^n at n
    for (int n = 1;; ++n) {
        bound *= pm * (n + 2 * m - 1) * inv[n];
        const double* iv = inv + n + 1;
        for (int k = 0; k <= ktop; ++k) top[k] += c * iv[k];
        const double ratio = pm * (n + 2 * m) * inv[n + 1];
        if (ratio < 1.0 && bound * ratio < 1e-18 * (1.0 - ratio)) break;   // tail beyond n
        if (n >= kRayMaxTerms) return false;
        const double c_next = (beta * (n + m) * c + alpha * (n - 1 + 2 * m) * c_prev) * inv[n + 1];
        c_prev = c;
        c = c_next;
    }
    double cur[kRayKmax + 2 * kRayMmax], lower[kRayKmax + 2 * kRayMmax];
    int kc = ktop;
    for (int k = 0; k <= kc; ++k) cur[k] = top[k];
    for (int mm = mmax;; --mm) {
        for (int k = 0; k <= kmax && k <= kc; ++k) R[mm - 1][k] = cur[k];
        if (mm == 1) break;
        for (int k = 0; k <= kc - 2; ++k) lower[k] = cur[k] - beta * cur[k + 1] - alpha * cur[k + 2];
        kc -= 2;
        for (int k = 0; k <= kc; ++k) cur[k] = lower[k];
    }
    return true;
}

template <class J> struct RayJet;   // the s-jet type's order and helpers
template <> struct RayJet<double> {
    static constexpr int order = 0;
    static double var(double x, int) { return x; }
    static double val(double x) { return x; }
};
template <int N> struct RayJet<DualN<N>> {
    static constexpr int order = 1;
    static DualN<N> var(double x, int i) { return DualN<N>::variable(x, i); }
    static double val(const DualN<N>& x) { return x.v; }
};
template <int N> struct RayJet<JetN<N>> {
    static constexpr int order = 2;
    static JetN<N> var(double x, int i) { return JetN<N>::variable(x, i); }
    static double val(const JetN<N>& x) { return x.v; }
};
template <int N> struct RayJet<Jet3N<N>> {
    static constexpr int order = 3;
    static Jet3N<N> var(double x, int i) { return Jet3N<N>::variable(x, i); }
    static double val(const Jet3N<N>& x) { return x.v; }
};
template <int N, int K> struct RayJet<JetK<N, K>> {
    static constexpr int order = K;
    static JetK<N, K> var(double x, int i) { return JetK<N, K>::variable(x, i); }
    static double val(const JetK<N, K>& x) { return x.v; }
};

/// Orders 3 and 4 (ray_F_high): R_{k,m}(alpha, beta) as the truncated Taylor sum
///   Sum_{p+q<=order} (m)_{p+q} / (p! q!) R_{k+2p+q, m+p+q} dalpha^p dbeta^q,   dalpha = alpha - alpha(s), likewise beta,
/// the d_beta / d_alpha rules iterated; the monomials dalpha^p dbeta^q are formed once per rate group (RayTaylor).
template <class J> struct RayTaylor {
    static constexpr int ord = RayJet<J>::order;
    J mono[ord + 1][ord + 1];   // dalpha^p dbeta^q, p + q <= ord
    RayTaylor(const J& al, const J& be) {
        J da = al, db = be;
        da.v = 0.0;
        db.v = 0.0;
        J pa[ord + 1], pb[ord + 1];
        pa[0] = J(1.0);
        pb[0] = J(1.0);
        for (int p = 1; p <= ord; ++p) { pa[p] = pa[p - 1] * da; pb[p] = pb[p - 1] * db; }
        for (int p = 0; p <= ord; ++p)
            for (int q = 0; p + q <= ord; ++q) mono[p][q] = pa[p] * pb[q];
    }
    J compose(const double R[kRayMmax][kRayKmax], int k, int m) const {
        static constexpr double fact[5] = {1.0, 1.0, 2.0, 6.0, 24.0};
        J r(0.0);
        for (int p = 0; p <= ord; ++p)
            for (int q = 0; p + q <= ord; ++q) {
                double rise = 1.0;
                for (int x = 0; x < p + q; ++x) rise *= m + x;
                r = r + (rise / (fact[p] * fact[q]) * R[m + p + q - 1][k + 2 * p + q]) * mono[p][q];
            }
        return r;
    }
};

// R_{k,m}(alpha(s), beta(s)) as an s-jet: d_beta R_{k,m} = m R_{k+1,m+1}, d_alpha R_{k,m} = m R_{k+2,m+1}
inline double ray_compose(const double R[kRayMmax][kRayKmax], int k, int m, double, double) { return R[m - 1][k]; }
template <int N>
DualN<N> ray_compose(const double R[kRayMmax][kRayKmax], int k, int m, const DualN<N>& al, const DualN<N>& be) {
    DualN<N> r(R[m - 1][k]);
    const double Ra = m * R[m][k + 2], Rb = m * R[m][k + 1];
    for (int i = 0; i < N; ++i) r.g[i] = Ra * al.g[i] + Rb * be.g[i];
    return r;
}
template <int N>
JetN<N> ray_compose(const double R[kRayMmax][kRayKmax], int k, int m, const JetN<N>& al, const JetN<N>& be) {
    JetN<N> r(R[m - 1][k]);
    const double Ra = m * R[m][k + 2], Rb = m * R[m][k + 1];
    const double Raa = m * (m + 1) * R[m + 1][k + 4], Rab = m * (m + 1) * R[m + 1][k + 3], Rbb = m * (m + 1) * R[m + 1][k + 2];
    for (int i = 0; i < N; ++i) r.g[i] = Ra * al.g[i] + Rb * be.g[i];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const int q = i * N + j;
            r.h[q] = Raa * al.g[i] * al.g[j] + Rab * (al.g[i] * be.g[j] + be.g[i] * al.g[j]) + Rbb * be.g[i] * be.g[j]
                   + Ra * al.h[q] + Rb * be.h[q];
        }
    return r;
}

inline void ray_store(double x, std::size_t, int, double* v, double*, double*) { if (v) *v = x; }
template <int N>
void ray_store(const DualN<N>& x, std::size_t q, int, double* v, double* d, double*) {
    if (v) *v = x.v;
    if (d) for (int a = 0; a < N; ++a) d[q * N + a] = x.g[a];
}
template <int N>
void ray_store(const JetN<N>& x, std::size_t q, int, double* v, double* d, double* d2) {
    if (v) *v = x.v;
    if (d) for (int a = 0; a < N; ++a) d[q * N + a] = x.g[a];
    if (d2) for (int a = 0; a < N * N; ++a) d2[q * N * N + a] = x.h[a];
}
template <class J>
void ray_store_hi(const J& x, std::size_t q, double* v, double* d, double* d2, double* d3, double* d4) {
    constexpr int ord = RayJet<J>::order;
    constexpr std::size_t N = sizeof(x.g) / sizeof(double);
    if (v) *v = x.v;
    if (d) for (std::size_t a = 0; a < N; ++a) d[q * N + a] = x.g[a];
    if (d2) for (std::size_t a = 0; a < N * N; ++a) d2[q * N * N + a] = x.h[a];
    if (d3) for (std::size_t a = 0; a < N * N * N; ++a) d3[q * N * N * N + a] = x.t[a];
    if constexpr (ord >= 4) {
        if (d4) for (std::size_t a = 0; a < N * N * N * N; ++a) d4[q * N * N * N * N + a] = x.q[a];
    }
}
}  // namespace

template <int N, class J>
bool FiniteRankC1::ray_integrals_n_(const double* s, double* Lam, double* F, double* dLam, double* dF, double* d2Lam,
                                    double* d2F, const std::size_t* which, std::size_t count, double max_p,
                                    double* d3F, double* d4F) const {
    using H = RayJet<J>;
    constexpr int ord = H::order;
    std::array<J, static_cast<std::size_t>(N)> sj;
    for (int i = 0; i < N; ++i) sj[i] = H::var(s[i], i);
    J a2(0.0), a3(0.0);
    for (int k = 0; k < N; ++k) {
        const double sg = sigma_[static_cast<std::size_t>(k)];
        a2 = a2 + sj[k] * (sg * sg);
        a3 = a3 + sj[k] * (sg * sg * sg);
    }
    thread_local std::vector<J> allL, allF;
    allL.resize(keys_.size());
    allF.resize(keys_.size());
    double R[kRayMmax][kRayKmax];
    const double pi2 = kPi * kPi;
    for (const ChannelGroup& grp : chan_) {
        J b0(0.0), b1(0.0), g0(0.0), g1(0.0);
        for (int m = 0; m < N; ++m) {
            const double dm = sigma_[static_cast<std::size_t>(m)];
            b0 = b0 + sj[m] * grp.Bv[m];
            b1 = b1 + sj[m] * (dm * grp.Bv[m]);
            g0 = g0 + sj[m] * grp.Gv[m];
            g1 = g1 + sj[m] * (dm * grp.Gv[m]);
        }
        // Q = -36 + B tau + A tau^2 along the ray (research/cDFT_WDA_weight/python/ray_series/derive.py)
        const J B = (12.0 * kPi) * (a3 + 6.0 * b0 + 6.0 * g1);
        const J A = pi2 * (36.0 * (a2 * b1) - a3 * a3 - 12.0 * (a3 * b0) - 12.0 * (a3 * g1) - 144.0 * (b0 * g1)
                           + 144.0 * (b1 * g0));
        const J alpha = A * (1.0 / 36.0), beta = B * (1.0 / 36.0);
        if (!ray_series_table(H::val(alpha), H::val(beta), 2 + ord, 5 + 2 * ord, max_p, R)) return false;
        J R11, R21, R31, R22, R32, R42, R52;
        if constexpr (ord >= 3) {
            const RayTaylor<J> rt(alpha, beta);
            R11 = rt.compose(R, 1, 1); R21 = rt.compose(R, 2, 1); R31 = rt.compose(R, 3, 1);
            R22 = rt.compose(R, 2, 2); R32 = rt.compose(R, 3, 2); R42 = rt.compose(R, 4, 2); R52 = rt.compose(R, 5, 2);
        } else {
            R11 = ray_compose(R, 1, 1, alpha, beta); R21 = ray_compose(R, 2, 1, alpha, beta);
            R31 = ray_compose(R, 3, 1, alpha, beta);
            R22 = ray_compose(R, 2, 2, alpha, beta); R32 = ray_compose(R, 3, 2, alpha, beta);
            R42 = ray_compose(R, 4, 2, alpha, beta); R52 = ray_compose(R, 5, 2, alpha, beta);
        }
        J BB2(0.0), BB3(0.0), BB4(0.0), BG2(0.0), BG3(0.0), BG4(0.0), GG2(0.0), GG3(0.0), GG4(0.0);
        const std::size_t nd = grp.c.size();
        for (std::size_t a = 0; a < nd; ++a) {
            J k0(0.0), k1(0.0);
            for (int m = 0; m < N; ++m) {
                k0 = k0 + sj[m] * grp.c[a][m];
                k1 = k1 + sj[m] * (sigma_[static_cast<std::size_t>(m)] * grp.c[a][m]);
            }
            // s_B = (NB1 tau + NB2 tau^2) / Q, s_G = (NG1 tau + NG2 tau^2) / Q
            const J NB1 = (-72.0 * kPi) * k0;
            const J NB2 = (-12.0 * pi2) * (3.0 * (a2 * k1) - a3 * k0 + 12.0 * (g0 * k1) - 12.0 * (g1 * k0));
            const J NG1 = (-72.0 * kPi) * k1;
            const J NG2 = (12.0 * pi2) * (a3 * k1 + 12.0 * (b0 * k1) - 12.0 * (b1 * k0));
            const double sg = grp.sgn[a], f1 = -sg / 36.0;
            if constexpr (ord < 3) {   // ray_F_high (orders 3, 4) reads F only
                allL[grp.first + 2 * a] = f1 * (NB1 * R11 + NB2 * R21);
                allL[grp.first + 2 * a + 1] = f1 * (NG1 * R11 + NG2 * R21);
            }
            allF[grp.first + 2 * a] = f1 * (NB1 * (R11 - R21) + NB2 * (R21 - R31));
            allF[grp.first + 2 * a + 1] = f1 * (NG1 * (R11 - R21) + NG2 * (R21 - R31));
            BB2 = BB2 + sg * (NB1 * NB1); BB3 = BB3 + (2.0 * sg) * (NB1 * NB2); BB4 = BB4 + sg * (NB2 * NB2);
            BG2 = BG2 + sg * (NB1 * NG1); BG3 = BG3 + sg * (NB1 * NG2 + NB2 * NG1); BG4 = BG4 + sg * (NB2 * NG2);
            GG2 = GG2 + sg * (NG1 * NG1); GG3 = GG3 + (2.0 * sg) * (NG1 * NG2); GG4 = GG4 + sg * (NG2 * NG2);
        }
        // quadratic channels: (C2 tau^2 + C3 tau^3 + C4 tau^4) / Q^2, Q^-2 = P^-2 / 1296
        const double f2 = 1.0 / 1296.0;
        const auto quad = [&](std::size_t idx, const J& C2, const J& C3, const J& C4) {
            if constexpr (ord < 3) allL[idx] = f2 * (C2 * R22 + C3 * R32 + C4 * R42);
            allF[idx] = f2 * (C2 * (R22 - R32) + C3 * (R32 - R42) + C4 * (R42 - R52));
        };
        quad(grp.first + 2 * nd, BB2, BB3, BB4);
        quad(grp.first + 2 * nd + 1, BG2, BG3, BG4);
        quad(grp.first + 2 * nd + 2, GG2, GG3, GG4);
    }
    for (std::size_t q = 0; q < count; ++q) {
        const std::size_t p = which ? which[q] : q;
        if constexpr (ord >= 3) {
            (void)Lam, (void)dLam, (void)d2Lam;   // ray_F_high: F's derivatives only
            ray_store_hi(allF[p], q, F ? &F[q] : nullptr, dF, d2F, d3F, d4F);
        } else {
            (void)d3F, (void)d4F;
            ray_store(allL[p], q, N, Lam ? &Lam[q] : nullptr, dLam, d2Lam);
            ray_store(allF[p], q, N, F ? &F[q] : nullptr, dF, d2F);
        }
    }
    return true;
}

bool FiniteRankC1::ray_F_high(const double* s, double* F, double* dF, double* d2F, double* d3F, double* d4F,
                              const std::size_t* which, std::size_t count, double max_p) const {
    if (basis_ != Basis::kChannels) return false;
    if (!which) count = keys_.size();
#define CDFT_RAY_HI(NN)                                                                                           \
    case NN:                                                                                                      \
        return d4F ? ray_integrals_n_<NN, Jet4N<NN>>(s, nullptr, F, nullptr, dF, nullptr, d2F, which, count, max_p, \
                                                      d3F, d4F)                                                    \
                   : ray_integrals_n_<NN, Jet3S<NN>>(s, nullptr, F, nullptr, dF, nullptr, d2F, which, count, max_p, \
                                                      d3F, nullptr);
    switch (ns_) {
        CDFT_RAY_HI(1)
        CDFT_RAY_HI(2)
        CDFT_RAY_HI(3)
        CDFT_RAY_HI(4)
        default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
    }
#undef CDFT_RAY_HI
}

bool FiniteRankC1::ray_integrals(const double* s, double* Lam, double* F, double* dLam, double* dF, double* d2Lam,
                                 double* d2F, const std::size_t* which, std::size_t count, double max_p) const {
    if (basis_ != Basis::kChannels) return false;
    if (!which) count = keys_.size();
    const bool d2 = d2Lam || d2F, d1 = d2 || dLam || dF;
#define CDFT_RAY_CASE(NN)                                                                                         \
    case NN:                                                                                                      \
        return d2 ? ray_integrals_n_<NN, JetN<NN>>(s, Lam, F, dLam, dF, d2Lam, d2F, which, count, max_p)          \
             : d1 ? ray_integrals_n_<NN, DualN<NN>>(s, Lam, F, dLam, dF, nullptr, nullptr, which, count, max_p)   \
                  : ray_integrals_n_<NN, double>(s, Lam, F, nullptr, nullptr, nullptr, nullptr, which, count, max_p);
    switch (ns_) {
        CDFT_RAY_CASE(1)
        CDFT_RAY_CASE(2)
        CDFT_RAY_CASE(3)
        CDFT_RAY_CASE(4)
        default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
    }
#undef CDFT_RAY_CASE
}


// ---- the reduced ray bulk (FiniteRankC1::make_ray_bulk / ray_bulk_eval; 2026-11-27) ----
namespace {
using Expo = std::array<int, kMaxSpecies>;
using PolyMap = std::map<Expo, double>;
PolyMap pm_linear(const double* a, int N) {   // Sum_m a_m s_m
    PolyMap p;
    for (int m = 0; m < N; ++m) {
        if (a[m] == 0.0) continue;
        Expo e{};
        e[static_cast<std::size_t>(m)] = 1;
        p[e] += a[m];
    }
    return p;
}
PolyMap pm_mul(const PolyMap& x, const PolyMap& y) {
    PolyMap r;
    for (const auto& [ex, cx] : x)
        for (const auto& [ey, cy] : y) {
            Expo e;
            for (std::size_t i = 0; i < e.size(); ++i) e[i] = ex[i] + ey[i];
            r[e] += cx * cy;
        }
    return r;
}
void pm_axpy(PolyMap& y, double a, const PolyMap& x) {   // y += a x
    for (const auto& [e, c] : x) y[e] += a * c;
}
PolyMap pm_scale(double a, const PolyMap& x) {
    PolyMap r;
    pm_axpy(r, a, x);
    return r;
}
/// the sorted index tuples of order 0..4 over N variables, in the order poly_jet stores them
std::vector<std::vector<int>> sorted_tuples(int N, int* n3) {
    std::vector<std::vector<int>> t{{}};
    for (int i = 0; i < N; ++i) t.push_back({i});
    for (int i = 0; i < N; ++i) for (int j = i; j < N; ++j) t.push_back({i, j});
    for (int i = 0; i < N; ++i) for (int j = i; j < N; ++j) for (int k = j; k < N; ++k) t.push_back({i, j, k});
    *n3 = static_cast<int>(t.size());
    for (int i = 0; i < N; ++i) for (int j = i; j < N; ++j) for (int k = j; k < N; ++k) for (int l = k; l < N; ++l)
        t.push_back({i, j, k, l});
    return t;
}
FiniteRankC1::RayBulkPoly pm_compile(const PolyMap& p, int N) {
    FiniteRankC1::RayBulkPoly r;
    for (const auto& [e, c] : p) {
        if (c == 0.0) continue;
        r.e.push_back(e);
        r.c.push_back(c);
        int d = 0;
        for (int v : e) d += v;
        r.deg = std::max(r.deg, d);
    }
    const auto tuples = sorted_tuples(N, &r.ntuple3);
    r.off.push_back(0);
    for (const auto& tu : tuples) {
        for (std::size_t m = 0; m < r.c.size(); ++m) {
            Expo e = r.e[m];
            double c = r.c[m];
            for (int v : tu) {   // differentiate once per index: c *= e_v, e_v -= 1
                if (e[static_cast<std::size_t>(v)] == 0) { c = 0.0; break; }
                c *= e[static_cast<std::size_t>(v)]--;
            }
            if (c == 0.0) continue;
            r.de.push_back(e);
            r.dc.push_back(c);
        }
        r.off.push_back(static_cast<int>(r.dc.size()));
    }
    return r;
}
PolyMap pm_quadform(const double* m, int N) {   // s.m.s, m row-major N x N
    PolyMap p;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double c = m[i * N + j];
            if (c == 0.0) continue;
            Expo e{};
            ++e[static_cast<std::size_t>(i)];
            ++e[static_cast<std::size_t>(j)];
            p[e] += c;
        }
    return p;
}

/// A polynomial with its exact partials to the jet's order, as a JetK (deg = the polynomial's degree, capped): the
/// partial polynomials expanded by pm_compile, summed on a table of powers
template <int N, int K>
JetK<N, K> poly_jet(const FiniteRankC1::RayBulkPoly& p, const double* s) {
    constexpr int D = 8;
    double pw[N][D + 1];
    for (int v = 0; v < N; ++v) {
        pw[v][0] = 1.0;
        for (int k = 1; k <= D; ++k) pw[v][k] = pw[v][k - 1] * s[v];
    }
    JetK<N, K> r(0.0);
    r.deg = std::min(K, p.deg);
    const auto sum = [&](int k) {
        double acc = 0.0;
        for (int x = p.off[static_cast<std::size_t>(k)]; x < p.off[static_cast<std::size_t>(k) + 1]; ++x) {
            double term = p.dc[static_cast<std::size_t>(x)];
            const auto& e = p.de[static_cast<std::size_t>(x)];
            for (int v = 0; v < N; ++v) term *= pw[v][e[static_cast<std::size_t>(v)]];
            acc += term;
        }
        return acc;
    };
    int k = 0;
    r.v = sum(k++);
    for (int i = 0; i < N; ++i) r.g[i] = sum(k++);
    for (int i = 0; i < N; ++i)
        for (int j = i; j < N; ++j) {
            const double v = r.deg >= 2 ? sum(k) : 0.0;
            ++k;
            r.h[i * N + j] = v;
            r.h[j * N + i] = v;
        }
    for (int i = 0; i < N; ++i)
        for (int j = i; j < N; ++j)
            for (int l = j; l < N; ++l) {
                r.t[(i * N + j) * N + l] = r.deg >= 3 ? sum(k) : 0.0;
                ++k;
            }
    const Jet4Canon<N>& cn = Jet4Canon<N>::get();
    if (r.deg >= 3)
        for (int x = 0; x < N * N * N; ++x) r.t[x] = r.t[cn.c3[static_cast<std::size_t>(x)]];
    if constexpr (K >= 4) {
        if (r.deg >= 4) {
            for (int i = 0; i < N; ++i)
                for (int j = i; j < N; ++j)
                    for (int l = j; l < N; ++l)
                        for (int m = l; m < N; ++m) r.q[((i * N + j) * N + l) * N + m] = sum(k++);
            for (int x = 0; x < N * N * N * N; ++x) r.q[x] = r.q[cn.c4[static_cast<std::size_t>(x)]];
        }
    }
    return r;
}

template <int N, int K>
bool ray_bulk_eval_n(const FiniteRankC1::RayBulk& rb, const double* s, double* f, double* g, double* H, double* T3,
                     double* Q4, double max_p) {
    using J = JetK<N, K>;
    constexpr int ord = K;
    static constexpr int KM[7][2] = {{1, 1}, {2, 1}, {3, 1}, {2, 2}, {3, 2}, {4, 2}, {5, 2}};
    J acc = poly_jet<N, K>(rb.ext, s);
    double R[kRayMmax][kRayKmax];
    for (const auto& grp : rb.groups) {
        const J alpha = poly_jet<N, K>(grp.alpha, s), beta = poly_jet<N, K>(grp.beta, s);
        if (!ray_series_table(alpha.v, beta.v, 2 + ord, 5 + 2 * ord, max_p, R)) return false;
        const RayTaylor<J> rt(alpha, beta);
        for (int q = 0; q < 7; ++q) {
            if (grp.P[q].c.empty()) continue;
            acc = acc + poly_jet<N, K>(grp.P[q], s) * rt.compose(R, KM[q][0], KM[q][1]);
        }
    }
    if (f) *f = acc.v;
    if (g) for (int a = 0; a < N; ++a) g[a] = acc.g[a];
    if (H) for (int a = 0; a < N * N; ++a) H[a] = acc.h[a];
    if (T3) for (int a = 0; a < N * N * N; ++a) T3[a] = acc.t[a];
    if constexpr (K >= 4) {
        if (Q4) for (int a = 0; a < N * N * N * N; ++a) Q4[a] = acc.q[a];
    } else {
        (void)Q4;
    }
    return true;
}
}  // namespace

FiniteRankC1::RayBulk FiniteRankC1::make_ray_bulk(const std::size_t* which, std::size_t count, const double* mom,
                                                  const double* mom_ext) const {
    RayBulk rb;
    rb.ns = ns_;
    if (basis_ != Basis::kChannels) return rb;
    const int N = ns_;
    const std::size_t n2 = static_cast<std::size_t>(N * N);
    // the role of every key: (group, channel a, 0 = B / 1 = G) for a linear channel, (group, -1, 0 BB / 1 BG / 2 GG)
    struct Role { int grp = -1, a = 0, kind = 0; };
    std::vector<Role> role(keys_.size());
    for (std::size_t gi = 0; gi < chan_.size(); ++gi) {
        const ChannelGroup& grp = chan_[gi];
        const std::size_t nd = grp.c.size();
        for (std::size_t a = 0; a < nd; ++a) {
            role[grp.first + 2 * a] = {static_cast<int>(gi), static_cast<int>(a), 0};
            role[grp.first + 2 * a + 1] = {static_cast<int>(gi), static_cast<int>(a), 1};
        }
        for (int k = 0; k < 3; ++k) role[grp.first + 2 * nd + static_cast<std::size_t>(k)] = {static_cast<int>(gi), -1, k};
    }
    // the linear forms of the closed form (ray_integrals_n_), as polynomials
    std::vector<double> sg2(static_cast<std::size_t>(N)), sg3(static_cast<std::size_t>(N));
    for (int k = 0; k < N; ++k) {
        const double sg = sigma_[static_cast<std::size_t>(k)];
        sg2[static_cast<std::size_t>(k)] = sg * sg;
        sg3[static_cast<std::size_t>(k)] = sg * sg * sg;
    }
    const PolyMap a2 = pm_linear(sg2.data(), N), a3 = pm_linear(sg3.data(), N);
    const double pi2 = kPi * kPi;
    struct Num {
        std::vector<PolyMap> NB1, NB2, NG1, NG2;   // per linear channel: s_B = (NB1 t + NB2 t^2) / Q, s_G likewise
        std::array<std::array<PolyMap, 3>, 3> C;   // quadratic channels BB, BG, GG: (C2 t^2 + C3 t^3 + C4 t^4) / Q^2
    };
    std::vector<Num> num(chan_.size());
    rb.groups.resize(chan_.size());
    for (std::size_t gi = 0; gi < chan_.size(); ++gi) {
        const ChannelGroup& grp = chan_[gi];
        std::vector<double> b0c(static_cast<std::size_t>(N)), b1c(b0c), g0c(b0c), g1c(b0c);
        for (int m = 0; m < N; ++m) {
            const double dm = sigma_[static_cast<std::size_t>(m)];
            b0c[static_cast<std::size_t>(m)] = grp.Bv[m];
            b1c[static_cast<std::size_t>(m)] = dm * grp.Bv[m];
            g0c[static_cast<std::size_t>(m)] = grp.Gv[m];
            g1c[static_cast<std::size_t>(m)] = dm * grp.Gv[m];
        }
        const PolyMap b0 = pm_linear(b0c.data(), N), b1 = pm_linear(b1c.data(), N), g0 = pm_linear(g0c.data(), N),
                      g1 = pm_linear(g1c.data(), N);
        // Q = -36 + B tau + A tau^2:  beta = B / 36, alpha = A / 36
        PolyMap B = pm_scale(12.0 * kPi, a3);
        pm_axpy(B, 72.0 * kPi, b0);
        pm_axpy(B, 72.0 * kPi, g1);
        PolyMap A = pm_scale(36.0, pm_mul(a2, b1));
        pm_axpy(A, -1.0, pm_mul(a3, a3));
        pm_axpy(A, -12.0, pm_mul(a3, b0));
        pm_axpy(A, -12.0, pm_mul(a3, g1));
        pm_axpy(A, -144.0, pm_mul(b0, g1));
        pm_axpy(A, 144.0, pm_mul(b1, g0));
        rb.groups[gi].alpha = pm_compile(pm_scale(pi2 / 36.0, A), N);
        rb.groups[gi].beta = pm_compile(pm_scale(1.0 / 36.0, B), N);
        Num& nu = num[gi];
        const std::size_t nd = grp.c.size();
        nu.NB1.resize(nd); nu.NB2.resize(nd); nu.NG1.resize(nd); nu.NG2.resize(nd);
        for (std::size_t a = 0; a < nd; ++a) {
            std::vector<double> c0(static_cast<std::size_t>(N)), c1(c0);
            for (int m = 0; m < N; ++m) {
                c0[static_cast<std::size_t>(m)] = grp.c[a][m];
                c1[static_cast<std::size_t>(m)] = sigma_[static_cast<std::size_t>(m)] * grp.c[a][m];
            }
            const PolyMap k0 = pm_linear(c0.data(), N), k1 = pm_linear(c1.data(), N);
            nu.NB1[a] = pm_scale(-72.0 * kPi, k0);
            PolyMap nb2 = pm_scale(3.0, pm_mul(a2, k1));
            pm_axpy(nb2, -1.0, pm_mul(a3, k0));
            pm_axpy(nb2, 12.0, pm_mul(g0, k1));
            pm_axpy(nb2, -12.0, pm_mul(g1, k0));
            nu.NB2[a] = pm_scale(-12.0 * pi2, nb2);
            nu.NG1[a] = pm_scale(-72.0 * kPi, k1);
            PolyMap ng2 = pm_mul(a3, k1);
            pm_axpy(ng2, 12.0, pm_mul(b0, k1));
            pm_axpy(ng2, -12.0, pm_mul(b1, k0));
            nu.NG2[a] = pm_scale(12.0 * pi2, ng2);
            const double sg = grp.sgn[a];
            // BB2 = sg NB1^2, BB3 = 2 sg NB1 NB2, BB4 = sg NB2^2; BG2 = sg NB1 NG1, BG3 = sg (NB1 NG2 + NB2 NG1),
            // BG4 = sg NB2 NG2; GG likewise with NG
            pm_axpy(nu.C[0][0], sg, pm_mul(nu.NB1[a], nu.NB1[a]));
            pm_axpy(nu.C[0][1], 2.0 * sg, pm_mul(nu.NB1[a], nu.NB2[a]));
            pm_axpy(nu.C[0][2], sg, pm_mul(nu.NB2[a], nu.NB2[a]));
            pm_axpy(nu.C[1][0], sg, pm_mul(nu.NB1[a], nu.NG1[a]));
            pm_axpy(nu.C[1][1], sg, pm_mul(nu.NB1[a], nu.NG2[a]));
            pm_axpy(nu.C[1][1], sg, pm_mul(nu.NB2[a], nu.NG1[a]));
            pm_axpy(nu.C[1][2], sg, pm_mul(nu.NB2[a], nu.NG2[a]));
            pm_axpy(nu.C[2][0], sg, pm_mul(nu.NG1[a], nu.NG1[a]));
            pm_axpy(nu.C[2][1], 2.0 * sg, pm_mul(nu.NG1[a], nu.NG2[a]));
            pm_axpy(nu.C[2][2], sg, pm_mul(nu.NG2[a], nu.NG2[a]));
        }
    }
    // every table's F times its s.m_q.s, into its group's seven coefficient polynomials:
    //   linear  F = f1 [N1 (R11 - R21) + N2 (R21 - R31)],             f1 = -sg / 36
    //   quad    F = f2 [C2 (R22 - R32) + C3 (R32 - R42) + C4 (R42 - R52)], f2 = 1 / 1296
    std::vector<std::array<PolyMap, 7>> P(chan_.size());
    for (std::size_t q = 0; q < count; ++q) {
        const std::size_t p = which ? which[q] : q;
        if (p >= role.size() || role[p].grp < 0) return rb;   // not a channel key: no reduction
        const Role& r = role[p];
        const Num& nu = num[static_cast<std::size_t>(r.grp)];
        std::array<PolyMap, 7>& Pg = P[static_cast<std::size_t>(r.grp)];
        const PolyMap Qf = pm_quadform(mom + q * n2, N);
        if (r.a >= 0) {
            const std::size_t a = static_cast<std::size_t>(r.a);
            const double f1 = -chan_[static_cast<std::size_t>(r.grp)].sgn[a] / 36.0;
            const PolyMap& N1 = r.kind == 0 ? nu.NB1[a] : nu.NG1[a];
            const PolyMap& N2 = r.kind == 0 ? nu.NB2[a] : nu.NG2[a];
            const PolyMap N1Q = pm_mul(N1, Qf), N2Q = pm_mul(N2, Qf);
            pm_axpy(Pg[0], f1, N1Q);
            pm_axpy(Pg[1], -f1, N1Q);
            pm_axpy(Pg[1], f1, N2Q);
            pm_axpy(Pg[2], -f1, N2Q);
        } else {
            const double f2 = 1.0 / 1296.0;
            const auto& C = nu.C[static_cast<std::size_t>(r.kind)];
            const PolyMap C2Q = pm_mul(C[0], Qf), C3Q = pm_mul(C[1], Qf), C4Q = pm_mul(C[2], Qf);
            pm_axpy(Pg[3], f2, C2Q);
            pm_axpy(Pg[4], -f2, C2Q);
            pm_axpy(Pg[4], f2, C3Q);
            pm_axpy(Pg[5], -f2, C3Q);
            pm_axpy(Pg[5], f2, C4Q);
            pm_axpy(Pg[6], -f2, C4Q);
        }
    }
    for (std::size_t gi = 0; gi < chan_.size(); ++gi)
        for (int k = 0; k < 7; ++k) rb.groups[gi].P[k] = pm_compile(P[gi][static_cast<std::size_t>(k)], N);
    rb.ext = pm_compile(pm_scale(0.5, pm_quadform(mom_ext, N)), N);
    rb.ready = true;
    return rb;
}

bool FiniteRankC1::ray_bulk_eval(const RayBulk& rb, const double* s, double* f, double* g, double* H, double* T3,
                                 double* Q4, double max_p) const {
    if (!rb.ready || rb.ns != ns_) return false;
#define CDFT_RAY_BULK(NN)                                                                                         \
    case NN:                                                                                                      \
        return Q4 ? ray_bulk_eval_n<NN, 4>(rb, s, f, g, H, T3, Q4, max_p)                                          \
                  : ray_bulk_eval_n<NN, 3>(rb, s, f, g, H, T3, nullptr, max_p);
    switch (ns_) {
        CDFT_RAY_BULK(1)
        CDFT_RAY_BULK(2)
        CDFT_RAY_BULK(3)
        CDFT_RAY_BULK(4)
        default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
    }
#undef CDFT_RAY_BULK
}

void FiniteRankC1::g(const double* rho, double* out) const { scalars_(rho, out, nullptr, keys_.size()); }

void FiniteRankC1::g(const double* rho, double* out, const std::size_t* which, std::size_t count) const {
    scalars_(rho, out, which, count);
}

template <int N>
void FiniteRankC1::g_jet_n_(const double* rho, double* out, double* dg, double* d2g, const std::size_t* which,
                            std::size_t count) const {
    std::array<JetN<N>, static_cast<std::size_t>(N)> r;
    for (int s = 0; s < N; ++s) r[s] = JetN<N>::variable(rho[s], s);
    thread_local std::vector<JetN<N>> o;
    o.resize(count);
    scalars_(r.data(), o.data(), which, count);
    for (std::size_t q = 0; q < count; ++q) {
        if (out) out[q] = o[q].v;
        for (int a = 0; a < N; ++a) {
            if (dg) dg[q * N + a] = o[q].g[a];
            if (d2g)
                for (int b = 0; b < N; ++b) d2g[(q * N + a) * N + b] = o[q].h[a * N + b];
        }
    }
}

template <int N>
void FiniteRankC1::g_dual_n_(const double* rho, double* out, double* dg, const std::size_t* which,
                             std::size_t count) const {
    std::array<DualN<N>, static_cast<std::size_t>(N)> r;
    for (int s = 0; s < N; ++s) r[s] = DualN<N>::variable(rho[s], s);
    thread_local std::vector<DualN<N>> o;
    o.resize(count);
    scalars_(r.data(), o.data(), which, count);
    for (std::size_t q = 0; q < count; ++q) {
        if (out) out[q] = o[q].v;
        if (dg)
            for (int a = 0; a < N; ++a) dg[q * N + a] = o[q].g[a];
    }
}

void FiniteRankC1::g_jet(const double* rho, double* out, double* dg, double* d2g, const std::size_t* which,
                         std::size_t count) const {
    if (!d2g) {   // gradient only: the first-order dual, same bits for v and g
        switch (ns_) {
            case 1: g_dual_n_<1>(rho, out, dg, which, count); return;
            case 2: g_dual_n_<2>(rho, out, dg, which, count); return;
            case 3: g_dual_n_<3>(rho, out, dg, which, count); return;
            case 4: g_dual_n_<4>(rho, out, dg, which, count); return;
            default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
        }
    }
    switch (ns_) {
        case 1: g_jet_n_<1>(rho, out, dg, d2g, which, count); return;
        case 2: g_jet_n_<2>(rho, out, dg, d2g, which, count); return;
        case 3: g_jet_n_<3>(rho, out, dg, d2g, which, count); return;
        case 4: g_jet_n_<4>(rho, out, dg, d2g, which, count); return;
        default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
    }
}

template <int N>
void FiniteRankC1::g_jet3_n_(const double* rho, double* out, double* dg, double* d2g, double* d3g,
                             const std::size_t* which, std::size_t count) const {
    std::array<Jet3N<N>, static_cast<std::size_t>(N)> r;
    for (int s = 0; s < N; ++s) r[s] = Jet3N<N>::variable(rho[s], s);
    thread_local std::vector<Jet3N<N>> o;
    o.resize(count);
    scalars_(r.data(), o.data(), which, count);
    for (std::size_t q = 0; q < count; ++q) {
        if (out) out[q] = o[q].v;
        for (int a = 0; a < N; ++a) {
            if (dg) dg[q * N + a] = o[q].g[a];
            for (int b = 0; b < N; ++b) {
                if (d2g) d2g[(q * N + a) * N + b] = o[q].h[a * N + b];
                if (d3g)
                    for (int c = 0; c < N; ++c) d3g[((q * N + a) * N + b) * N + c] = o[q].t[(a * N + b) * N + c];
            }
        }
    }
}

void FiniteRankC1::g_jet3(const double* rho, double* out, double* dg, double* d2g, double* d3g,
                          const std::size_t* which, std::size_t count) const {
    if (!which) count = keys_.size();
    switch (ns_) {
        case 1: g_jet3_n_<1>(rho, out, dg, d2g, d3g, which, count); return;
        case 2: g_jet3_n_<2>(rho, out, dg, d2g, d3g, which, count); return;
        case 3: g_jet3_n_<3>(rho, out, dg, d2g, d3g, which, count); return;
        case 4: g_jet3_n_<4>(rho, out, dg, d2g, d3g, which, count); return;
        default: throw std::logic_error("fmsa_frk: species count outside the jet's range");
    }
}

void FiniteRankC1::g_jet(const double* rho, double* out, double* dg, double* d2g) const {
    g_jet(rho, out, dg, d2g, nullptr, keys_.size());
}

std::size_t FiniteRankC1::transpose_partner(std::size_t p) const {
    if (basis_ == Basis::kChannels) return p;
    const Key& k = keys_[p];
    KeyKind want = k.kind;
    if (k.kind == KeyKind::kT2) want = KeyKind::kT3;
    else if (k.kind == KeyKind::kT3) want = KeyKind::kT2;
    for (std::size_t q = 0; q < keys_.size(); ++q) {
        const Key& o = keys_[q];
        if (o.kind == want && o.A == k.B && o.B == k.A && o.rate == k.rate && o.nX == k.nX && o.nY == k.nY)
            return q;
    }
    return keys_.size();
}

double FiniteRankC1::core_eval(std::size_t p, int i, int j, double r) const {
    if (!(r > 0.0) || !(r < R_(i, j))) return 0.0;
    const px::Pieces& C = keys_[p].core[static_cast<std::size_t>(i * ns_ + j)];
    return C.empty() ? 0.0 : px::eval(C, r) / (2.0 * kPi * r);
}

double FiniteRankC1::core_hat(std::size_t p, int i, int j, double k) const {
    return pieces_hat(keys_[p].core[static_cast<std::size_t>(i * ns_ + j)], k);
}

double FiniteRankC1::core_moment(std::size_t p, int i, int j) const {
    return pieces_moment(keys_[p].core[static_cast<std::size_t>(i * ns_ + j)]);
}

px::Pieces FiniteRankC1::exterior(int i, int j, double r_cut) const {
    const double R = R_(i, j);
    if (!(r_cut > R)) return {};
    std::vector<px::Term> terms;
    for (int t = 0; t < nt_; ++t) {
        const double z = z_[static_cast<std::size_t>(t)](i, j);
        px::add_term(terms, z, {2.0 * kPi * beta_ * kbare_[static_cast<std::size_t>(t)](i, j) * std::exp(z * R)});
    }
    return {px::Piece{R, r_cut, std::move(terms)}};
}

double FiniteRankC1::exterior_hat(int i, int j, double k, double r_cut) const {
    return pieces_hat(exterior(i, j, r_cut), k);
}

double FiniteRankC1::exterior_moment(int i, int j, double r_cut) const {
    return pieces_moment(exterior(i, j, r_cut));
}

double FiniteRankC1::c1(const double* rho, int i, int j, double r) const {
    if (r < R_(i, j)) {
        std::vector<double> gv(keys_.size());
        g(rho, gv.data());
        double acc = 0.0;
        for (std::size_t p = 0; p < keys_.size(); ++p) acc += gv[p] * core_eval(p, i, j, r);
        return acc;
    }
    return px::eval(exterior(i, j, kInf), r) / (2.0 * kPi * r);
}

}  // namespace fmsa_frk
