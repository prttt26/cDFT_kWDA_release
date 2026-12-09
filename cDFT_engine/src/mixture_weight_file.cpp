#include "cdft/mixture_weight_file.hpp"

#include "cdft/tail_convolution.hpp"

#include <charconv>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cdft {
namespace {
constexpr double kPi = 3.14159265358979323846;

/// The radial grid's own quadrature: r_i = (i + 1) dr, weight 4 pi r^2 dr.  Everything below --
/// the moment, the pinning constant, the transform -- uses THIS sum, so the moment is the k = 0
/// value of the transform exactly.
double radial_moment(const std::vector<double>& w, double dr, int nr) {
    double m = 0.0;
    for (int i = 0; i < nr; ++i) {
        const double r = (i + 1) * dr;
        m += 4.0 * kPi * r * r * w[static_cast<std::size_t>(i)] * dr;
    }
    return m;
}

double exp_moment(const std::vector<ExpTail1D::ExpTerm>& terms, int a, int j) {
    double m = 0.0;
    for (const auto& e : terms)
        if (e.i == a && e.j == j) {
            const std::complex<double> c(e.c, e.c_im), zeta(e.rate, e.omega);
            m += 2.0 * (c / zeta).real();
        }
    return m;
}
// File numbers are decimal tokens consumed in full, with finite binary64 results.
bool export_integer(const std::string& token, int& out) {
    if (token.empty()) return false;
    std::size_t p = (token[0] == '+' || token[0] == '-') ? 1 : 0;
    if (p == token.size()) return false;
    for (; p < token.size(); ++p) if (token[p] < '0' || token[p] > '9') return false;
    const char* first = token.data() + (token[0] == '+' ? 1 : 0);
    const char* last = token.data() + token.size();
    if (first == last) return false;
    const auto r = std::from_chars(first, last, out);
    return r.ec == std::errc{} && r.ptr == last;
}

bool export_real(const std::string& token, double& out) {
    std::size_t p = 0, digits = 0;
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    if (p < token.size() && (token[p] == '+' || token[p] == '-')) ++p;
    while (p < token.size() && digit(token[p])) { ++p; ++digits; }
    if (p < token.size() && token[p] == '.') {
        ++p;
        while (p < token.size() && digit(token[p])) { ++p; ++digits; }
    }
    if (!digits) return false;
    if (p < token.size() && (token[p] == 'e' || token[p] == 'E')) {
        ++p;
        if (p < token.size() && (token[p] == '+' || token[p] == '-')) ++p;
        const auto start = p;
        while (p < token.size() && digit(token[p])) ++p;
        if (p == start) return false;
    }
    if (p != token.size()) return false;
    const char* first = token.data() + (token[0] == '+' ? 1 : 0);
    const char* last = token.data() + token.size();
    const auto r = std::from_chars(first, last, out, std::chars_format::general);
    return r.ec == std::errc{} && r.ptr == last && std::isfinite(out);
}

bool export_values(const std::vector<std::string>& tokens, std::size_t first,
                   std::size_t count, std::vector<double>& out) {
    if (tokens.size() < first || tokens.size() - first != count) return false;
    out.clear(); out.reserve(count);
    for (std::size_t i = first; i < tokens.size(); ++i) {
        double value;
        if (!export_real(tokens[i], value)) return false;
        out.push_back(value);
    }
    return true;
}
}  // namespace

bool MixtureWeightFile::has_exp() const {
    for (const auto& v : exp_terms)
        if (!v.empty()) return true;
    return false;
}

bool load_mixture_weight_file(const std::string& path, MixtureWeightFile& K) {
    K = MixtureWeightFile{};
    std::ifstream f(path);
    if (!f) return false;
    MixtureWeightFile parsed;
    std::set<std::string> seen;
    std::size_t rows = 0;
    const auto complete = [&]() { return parsed.w.empty() || rows == static_cast<std::size_t>(parsed.nr); };
    std::string line;
    while (std::getline(f, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        std::istringstream is(line);
        std::vector<std::string> words;
        for (std::string word; is >> word;) words.push_back(std::move(word));
        if (words.empty()) continue;
        const std::string& tag = words[0];
        const bool singleton = tag == "ns" || tag == "sigma" || tag == "rcut"
                            || tag == "tstar" || tag == "model" || tag == "gauge";
        if (singleton && !seen.insert(tag).second) return false;
        if (tag == "ns") {
            if (words.size() != 2 || !export_integer(words[1], parsed.ns) || parsed.ns <= 0) return false;
            const auto ns = static_cast<std::size_t>(parsed.ns);
            if (ns > static_cast<std::size_t>(std::numeric_limits<int>::max()) / ns) return false;
            continue;
        }
        if (!seen.count("ns")) return false;
        const auto ns = static_cast<std::size_t>(parsed.ns), pairs = ns * ns;
        if (tag == "sigma") {
            if (!parsed.w.empty() || !export_values(words, 1, ns, parsed.sigma)) return false;
            for (double x : parsed.sigma) if (!(x > 0.0)) return false;
        } else if (tag == "rcut") {
            if (!parsed.w.empty() || words.size() != 6 || words[2] != "dr" || words[4] != "nr"
                || !export_real(words[1], parsed.rcut) || !export_real(words[3], parsed.dr)
                || !export_integer(words[5], parsed.nr)
                || !(parsed.rcut > 0.0) || !(parsed.dr > 0.0) || parsed.nr <= 0) return false;
            if (static_cast<std::size_t>(parsed.nr) > std::vector<double>().max_size() / pairs) return false;
        } else if (tag == "tstar") {
            if (words.size() != 2 || !export_real(words[1], parsed.tstar) || !(parsed.tstar > 0.0)) return false;
        } else if (tag == "model") {
            if (parsed.ns != 2 || words.size() != 9 || words[1] != "siglj" || words[4] != "eps"
                || words[7] != "dfix" || !export_integer(words[8], parsed.dfix)
                || (parsed.dfix != 0 && parsed.dfix != 1)) return false;
            parsed.siglj.resize(2); parsed.eps.resize(2);
            for (int i = 0; i < 2; ++i)
                if (!export_real(words[static_cast<std::size_t>(i + 2)], parsed.siglj[static_cast<std::size_t>(i)])
                    || !export_real(words[static_cast<std::size_t>(i + 5)], parsed.eps[static_cast<std::size_t>(i)])
                    || !(parsed.siglj[static_cast<std::size_t>(i)] > 0.0)
                    || !(parsed.eps[static_cast<std::size_t>(i)] > 0.0)) return false;
        } else if (tag == "gauge") {
            if (!export_values(words, 1, pairs, parsed.gauge)) return false;
        } else if (tag == "reference") {
            if (words.size() != 4) return false;
            std::array<double, 3> value{};
            for (std::size_t i = 0; i < value.size(); ++i) if (!export_real(words[i + 1], value[i])) return false;
            parsed.reference.push_back(value);
        } else if (tag == "term") {
            if (!seen.count("sigma") || !seen.count("rcut") || !complete() || words.size() != ns + 1) return false;
            std::vector<int> alpha(ns);
            int degree = 0;
            for (std::size_t i = 0; i < ns; ++i) {
                if (!export_integer(words[i + 1], alpha[i]) || alpha[i] < 0
                    || alpha[i] > std::numeric_limits<int>::max() - degree) return false;
                degree += alpha[i];
            }
            if (parsed.alpha.empty() && degree != 0) return false;
            for (const auto& previous : parsed.alpha) if (previous == alpha) return false;
            parsed.alpha.push_back(std::move(alpha));
            // Grow only from actual, fully parsed rows. Header dimensions alone
            // must not allocate or silently manufacture zero-filled table data.
            parsed.w.emplace_back(); parsed.exp_terms.emplace_back(); rows = 0;
        } else if (tag == "expterm" || tag == "oscterm") {
            if (words.size() != ns + (tag == "expterm" ? 5 : 7)) return false;
            std::vector<int> alpha(ns);
            for (std::size_t i = 0; i < ns; ++i) if (!export_integer(words[i + 1], alpha[i])) return false;
            std::size_t which = parsed.alpha.size();
            for (std::size_t t = 0; t < parsed.alpha.size(); ++t) if (parsed.alpha[t] == alpha) which = t;
            if (which == parsed.alpha.size()) return false;
            ExpTail1D::ExpTerm e{};
            if (!export_integer(words[ns + 1], e.i) || !export_integer(words[ns + 2], e.j)
                || e.i < 0 || e.i >= parsed.ns || e.j < 0 || e.j >= parsed.ns) return false;
            if (tag == "expterm") {
                if (!export_real(words[ns + 3], e.c) || !export_real(words[ns + 4], e.rate)) return false;
            } else {
                if (!export_real(words[ns + 3], e.c) || !export_real(words[ns + 4], e.c_im)
                    || !export_real(words[ns + 5], e.rate) || !export_real(words[ns + 6], e.omega)) return false;
                // The file uses 2 Re[C exp(-lambda |s|)].
                e.c *= 2.0; e.c_im *= 2.0;
            }
            if (!(e.rate > 0.0) || !std::isfinite(e.c) || !std::isfinite(e.c_im)) return false;
            parsed.exp_terms[which].push_back(e);
        } else {
            if (parsed.w.empty() || rows >= static_cast<std::size_t>(parsed.nr)) return false;
            std::vector<double> row;
            if (!export_values(words, 0, pairs, row)) return false;
            parsed.w.back().insert(parsed.w.back().end(), row.begin(), row.end()); ++rows;
        }
    }
    if (f.bad() || parsed.w.empty() || !complete() || (parsed.has_model() && !seen.count("tstar"))) return false;
    K = std::move(parsed);
    return true;
}

double mixture_weight_target_moment(const MixtureWeightFile& K, std::size_t t, int a, int j) {
    int deg = 0;
    for (const int e : K.alpha.at(t)) deg += e;
    const double whole = (deg == 0 && a == j) ? 1.0 : 0.0;
    const std::vector<ExpTail1D::ExpTerm>& ex =
        t < K.exp_terms.size() ? K.exp_terms[t] : std::vector<ExpTail1D::ExpTerm>{};
    return whole - exp_moment(ex, a, j);
}

std::vector<double> mixture_weight_pinned_column(const MixtureWeightFile& K, std::size_t t, int a, int j,
                                                 double target) {
    const int ns = K.ns;
    std::vector<double> col(static_cast<std::size_t>(K.nr));
    for (int i = 0; i < K.nr; ++i)
        col[static_cast<std::size_t>(i)] = K.w.at(t)[static_cast<std::size_t>(i * ns * ns + a * ns + j)];
    const double core = 0.5 * (K.sigma.at(static_cast<std::size_t>(a)) + K.sigma.at(static_cast<std::size_t>(j)));
    // the constant's own weight in the SAME sum the moment uses, not the continuum 4 pi/3 core^3: with
    // the discrete volume one pass is exact, so What(0) IS `target` to the last bit -- with the
    // continuum one the two disagree by the core's own discretisation (2e-6 absolute here), which the
    // 1D path hid by DECLARING the moment and the 3D path cannot (its moment is the k = 0 transform)
    double core_vol = 0.0;
    for (int i = 0; i < K.nr; ++i) {
        const double r = (i + 1) * K.dr;
        if (r <= core) core_vol += 4.0 * kPi * r * r * K.dr;
    }
    if (!(core_vol > 0.0))
        throw std::invalid_argument("cdft::mixture_weight_pinned_column: no radial point inside the core, so "
                                    "the moment cannot be pinned");
    for (int pass = 0; pass < 2; ++pass) {   // one correction is exact (the map is linear); two to be sure
        const double have = radial_moment(col, K.dr, K.nr);
        const double c = (target - have) / core_vol;
        for (int i = 0; i < K.nr; ++i)
            if ((i + 1) * K.dr <= core) col[static_cast<std::size_t>(i)] += c;
    }
    return col;
}

double mixture_weight_column_hat(const std::vector<double>& col, double dr, int nr, double k) {
    double acc = 0.0;
    for (int i = 0; i < nr; ++i) {
        const double r = (i + 1) * dr;
        const double kr = k * r;
        const double sinc = (std::fabs(kr) < 1e-12) ? 1.0 : std::sin(kr) / kr;
        acc += 4.0 * kPi * r * r * col[static_cast<std::size_t>(i)] * dr * sinc;
    }
    return acc;
}

double mixture_weight_exp_hat(const std::vector<ExpTail1D::ExpTerm>& terms, int a, int j, double k) {
    double acc = 0.0;
    for (const auto& e : terms)
        if (e.i == a && e.j == j) {
            // ubar(s) = Re[c e^{-zeta s}] is the PROJECTION, so W(r) = Re[c zeta e^{-zeta r}]/(2 pi r)
            // and 4 pi Int r^2 W sinc(kr) dr = 2 Re[c zeta / (zeta^2 + k^2)]  (k = 0: 2 Re[c/zeta])
            const std::complex<double> c(e.c, e.c_im), zeta(e.rate, e.omega);
            acc += 2.0 * (c * zeta / (zeta * zeta + k * k)).real();
        }
    return acc;
}

std::vector<Functional::Backends::MatrixWeightTerm> matrix_weight_terms_1d(const Grid1DPlanar& grid,
                                                                          const MixtureWeightFile& K,
                                                                          double r_cut, bool use_exp) {
    if (!use_exp && K.has_exp())
        throw std::invalid_argument("cdft::matrix_weight_terms_1d: this export carries exponential tails; "
                                    "dropping them would be a different weight");
    const int ns = K.ns, half = static_cast<int>(std::ceil(K.rcut / grid.dz())) + 1;
    const std::size_t w = static_cast<std::size_t>(2 * half + 1);
    std::vector<Functional::Backends::MatrixWeightTerm> out;
    for (std::size_t t = 0; t < K.w.size(); ++t) {
        std::vector<double> KK(static_cast<std::size_t>(ns * ns) * w, 0.0), KT(KK.size(), 0.0),
                            mom(static_cast<std::size_t>(ns * ns), 0.0), momT(mom.size(), 0.0);
        for (int a = 0; a < ns; ++a)
            for (int j = 0; j < ns; ++j) {
                const double target = mixture_weight_target_moment(K, t, a, j);
                const std::vector<double> col = mixture_weight_pinned_column(K, t, a, j, target);
                const double core = 0.5 * (K.sigma.at(static_cast<std::size_t>(a))
                                           + K.sigma.at(static_cast<std::size_t>(j)));
                // ubar(s) = 2 pi Int_s^inf r W(r) dr on the same radial grid, integrated over each cell
                const auto ubar = [&](double s) {
                    double acc = 0.0;
                    for (int i = 0; i < K.nr; ++i) {
                        const double r = (i + 1) * K.dr;
                        if (r > s) acc += 2.0 * kPi * r * col[static_cast<std::size_t>(i)] * K.dr;
                    }
                    return acc;
                };
                const int sub = 8;
                std::vector<double> st(static_cast<std::size_t>(half + 1), 0.0);
                for (int d = 0; d <= half; ++d) {
                    const double lo = (d - 0.5) * grid.dz(), hi = (d + 0.5) * grid.dz();
                    double acc = 0.0;
                    for (int q = 0; q < sub; ++q) {
                        const double x0 = lo + (hi - lo) * q / sub, x1 = lo + (hi - lo) * (q + 1) * 1.0 / sub;
                        acc += 0.5 * (x1 - x0) * (ubar(std::fabs(x0)) + ubar(std::fabs(x1)));
                    }
                    st[static_cast<std::size_t>(d)] = acc;
                }
                // ⚠ Pin the moment on the STENCIL, not only on the radial column.  The column's moment is
                // 4 pi Sum r^2 w dr; the stencil's is Sum_d Int_cell ubar, and the two quadratures differ --
                // the exported weights' compact block carries the tails' -1/r piece, where the difference
                // reached 2.1e-2 (the 8 sigma table's 7.6e-4).  Declaring the moment and not enforcing it on
                // the object that is convolved left rhobar != rho at a UNIFORM density by that much, which the
                // engine's construction check could not see: it reads the declared number.  The deficit goes
                // on the core cells, the same place the radial core constant went.
                double sum = st[0];
                for (int d = 1; d <= half; ++d) sum += 2.0 * st[static_cast<std::size_t>(d)];
                int core_cells = 1;
                for (int d = 1; d <= half; ++d)
                    if (d * grid.dz() <= core) core_cells += 2;
                const double fix = (target - sum) / core_cells;
                st[0] += fix;
                for (int d = 1; d <= half; ++d)
                    if (d * grid.dz() <= core) st[static_cast<std::size_t>(d)] += fix;
                for (int d = 0; d <= half; ++d) {
                    const std::size_t pa = static_cast<std::size_t>(a * ns + j) * w;
                    const std::size_t pt = static_cast<std::size_t>(j * ns + a) * w;
                    const double v = st[static_cast<std::size_t>(d)];
                    KK[pa + static_cast<std::size_t>(d + half)] = v;
                    KK[pa + static_cast<std::size_t>(half - d)] = v;
                    KT[pt + static_cast<std::size_t>(d + half)] = v;
                    KT[pt + static_cast<std::size_t>(half - d)] = v;
                }
                mom[static_cast<std::size_t>(a * ns + j)] = target;
                momT[static_cast<std::size_t>(j * ns + a)] = target;
            }
        Functional::Backends::MatrixWeightTerm term;
        term.alpha = K.alpha[t];
        if (use_exp) {
            const std::vector<ExpTail1D::ExpTerm> ex =
                t < K.exp_terms.size() ? K.exp_terms[t] : std::vector<ExpTail1D::ExpTerm>{};
            std::vector<ExpTail1D::ExpTerm> exT(ex);
            for (auto& e : exT) std::swap(e.i, e.j);
            term.w = std::make_unique<ExpTail1D>(grid, ns, r_cut, half, KK, mom, ex);
            term.wT = std::make_unique<ExpTail1D>(grid, ns, r_cut, half, KT, momT, exT);
        } else {
            term.w = std::make_unique<TailConvolution>(grid, ns, r_cut, half, KK, mom);
            term.wT = std::make_unique<TailConvolution>(grid, ns, r_cut, half, KT, momT);
        }
        out.push_back(std::move(term));
    }
    return out;
}

}  // namespace cdft
