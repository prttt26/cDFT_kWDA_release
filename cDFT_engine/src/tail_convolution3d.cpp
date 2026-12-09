#include "cdft/tail_convolution3d.hpp"

#include "quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdint>
#include <map>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace cdft {
namespace {

constexpr double kPi = 3.14159265358979323846;

// A local, versioned binary record. Lengths are compared with the requested
// table before reading; no allocation is controlled by an untrusted header.
struct RadialHeader {
    char magic[8];
    std::uint64_t order, version, classes, species, key_bytes, count, digest;
};
static_assert(sizeof(RadialHeader) == 64, "radial cache header is 64 bytes");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "radial cache stores local IEEE binary64 values");
constexpr char kRadialMagic[8] = {'c','d','f','t','T','3','C','h'};
constexpr std::uint64_t kRadialOrder = 0x0123456789abcdefULL;
constexpr std::uint64_t kRadialVersion = 2;

std::uint64_t radial_digest(const void* data, std::size_t size) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t q = 0; q < size; ++q) {
        hash ^= bytes[q]; hash *= 0x100000001b3ULL;
    }
    return hash;
}

bool read_radial(const std::string& path, const std::string& key, int classes,
                 int species, std::vector<double>& values) {
    std::ifstream in(path, std::ios::binary);
    RadialHeader h{};
    if (!in.read(reinterpret_cast<char*>(&h), sizeof h)
        || std::memcmp(h.magic, kRadialMagic, sizeof h.magic) != 0
        || h.order != kRadialOrder || h.version != kRadialVersion
        || h.classes != static_cast<std::uint64_t>(classes)
        || h.species != static_cast<std::uint64_t>(species)
        || h.key_bytes != key.size() || h.count != values.size()) return false;
    std::string got(key.size(), '\0');
    if (!in.read(got.data(), static_cast<std::streamsize>(got.size())) || got != key)
        return false;
    const auto bytes = values.size() * sizeof(double);
    if (!in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes))
        || in.peek() != std::char_traits<char>::eof()
        || h.digest != radial_digest(values.data(), bytes)) return false;
    return std::all_of(values.begin(), values.end(), [](double x){return std::isfinite(x);});
}

void write_radial(const std::string& path, const std::string& key, int classes,
                  int species, const std::vector<double>& values) {
    if (!std::all_of(values.begin(), values.end(), [](double x){return std::isfinite(x);})) return;
    RadialHeader h{};
    std::memcpy(h.magic, kRadialMagic, sizeof h.magic);
    h.order = kRadialOrder; h.version = kRadialVersion;
    h.classes = classes; h.species = species; h.key_bytes = key.size(); h.count = values.size();
    h.digest = radial_digest(values.data(), values.size() * sizeof(double));
    const std::string temporary = path + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out.write(reinterpret_cast<const char*>(&h), sizeof h);
    out.write(key.data(), static_cast<std::streamsize>(key.size()));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(double)));
    out.flush();
    const bool written = static_cast<bool>(out);
    out.close();
    // Failure is a cache miss, never a numerical failure or a reason to
    // truncate the previous target. Rename replaces atomically on POSIX.
    if (!written || !out || std::rename(temporary.c_str(), path.c_str()) != 0)
        std::remove(temporary.c_str());
}

/// Identical to the 1D backend's: one place decides which kernel a
/// KernelSource means, so the two convolutions cannot disagree about it.
inline double kernel_of(const BulkModel& m, KernelSource src, int i, int j, double r,
                        const std::vector<double>& rho_ref) {
    return src == KernelSource::kPotential ? m.beta_u_tail(i, j, r)
                                           : m.rda_kernel_at(i, j, r, rho_ref.data());
}

}  // namespace

TailConvolution3D::TailConvolution3D(const Grid3D& grid, const BulkModel& model,
                                     double r_cut, KernelSource source,
                                     std::vector<double> rho_ref,
                                     std::string cache_dir, std::string cache_key,
                                     std::function<double(int, int, double)> kernel_override,
                                     std::function<std::vector<double>(int, int)> override_cuts)
    : grid_(&grid), fft_(grid), r_cut_(r_cut), ns_(model.n_species()) {
    if (!(r_cut > 0.0)) throw std::invalid_argument("TailConvolution3D: r_cut must be > 0");

    // The model may own a shorter cutoff -- with a shifted tail the cutoff
    // value is part of the potential -- and truncating it again here would
    // silently solve a different model.  Same guard as the 1D backend.
    if (const auto rng = model.tail_range()) {
        if (r_cut < *rng - 1e-12)
            throw std::invalid_argument(
                "TailConvolution3D: r_cut is shorter than the model's own tail range");
        r_cut_ = *rng;
    }
    if (rho_ref.empty()) {
        rho_ref.resize(static_cast<std::size_t>(ns_));
        for (int i = 0; i < ns_; ++i)
            rho_ref[static_cast<std::size_t>(i)] = model.bulk_density(i);
    }

    // One place decides which radial function is quadratured: the override if there is one, the model's kernel otherwise.
    // An override cannot be part of the cache key, so it switches the cache off rather than risk a hit on the wrong table.
    const auto ker = [&](int i, int j, double r) {
        return kernel_override ? kernel_override(i, j, r) : kernel_of(model, source, i, j, r, rho_ref);
    };
    if (kernel_override) { cache_dir.clear(); cache_key.clear(); }
    const auto cuts_of = [&](int i, int j) {
        std::vector<double> c = !kernel_override && source == KernelSource::kRdaKernel
            ? model.rda_breakpoints(i, j) : model.tail_breakpoints(i, j);
        if (kernel_override && override_cuts) {
            for (const double x : override_cuts(i, j)) c.push_back(x);
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end(), [](double a, double b) { return std::fabs(a - b) < 1e-12; }), c.end());
        }
        // A nonoscillatory panel may still be underresolved: r^-12 changes
        // rapidly near a small core even when k is zero. Between positive
        // model edges, use panels with upper/lower radius at most two.
        // These numerical edges also enter the cache key below.
        std::vector<double> anchors{r_cut_}, extra;
        for (double edge : c) if (edge > 0 && edge < r_cut_) anchors.push_back(edge);
        std::sort(anchors.begin(), anchors.end());
        anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
        for (std::size_t q = 0; q + 1 < anchors.size(); ++q) {
            double edge = anchors[q];
            while (edge < anchors[q + 1] / 2) {
                edge *= 2;
                extra.push_back(edge);
            }
        }
        if (!extra.empty()) {
            c.insert(c.end(), extra.begin(), extra.end());
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
        }
        return c;
    };

    nk_ = fft_.spectrum_size();
    khat_.assign(static_cast<std::size_t>(ns_) * ns_ * nk_, 0.0);
    moment_.assign(static_cast<std::size_t>(ns_) * ns_, 0.0);

    const int nx = grid.nx(), ny = grid.ny(), nzc = grid.nz() / 2 + 1;

    // ── one quadrature per |k|, not per k VECTOR ──────────────────────────
    //
    // uhat_ij depends on the wavevector only through its LENGTH, and a periodic
    // box has far fewer distinct lengths than points: on this project's 52^3
    // cell, 73008 k-points carry 1243 distinct |k|, so 58.7 out of every 59
    // oscillatory quadratures were recomputing a number already in hand.
    // Measured on IRMOF-1: the kernel table was 111 s of the 127 s a state point
    // took, and that is 87% of a run spent on the 1.7% that is new work.
    //
    // The class of a k-point is its integer index triple (mx, my, mz), taken in
    // absolute value and then sorted WITHIN each group of axes that share a box
    // length -- permuting mx and my only leaves |k| unchanged if Lx == Ly.  So
    // the reduction is 58.7x on a cube, 3.7x on a fully anisotropic box, and
    // correct on both; nothing here assumes the cell is cubic.
    //
    // k is rebuilt from the CANONICAL triple rather than from the point's own
    // components, so every member of a class gets bit-identical u. That moves
    // the answer by at most an ulp of k against the old per-point form -- the
    // sum a^2/Lx^2 + b^2/Ly^2 + c^2/Lz^2 is reassociated, nothing more -- and
    // the 3D-vs-1D gates in test_tail bound the whole kernel far tighter than
    // that.
    //
    // The cell form factor stays per-POINT: sinc(kx dx/2) sinc(ky dy/2)
    // sinc(kz dz/2) is not a function of |k| and must not be pulled in here.
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double boxL[3] = {grid.lx(), grid.ly(), grid.lz()};
    const auto wrap = [](int m, int n) { return (m <= n / 2) ? m : m - n; };
    // Canonical class of one k-point, and the |k| that represents it.
    const auto classify = [&](int kx, int ky, int kz,
                              std::array<int, 3>& key, double& kmag) {
        int am[3] = {std::abs(wrap(kx, nx)), std::abs(wrap(ky, ny)),
                     std::abs(wrap(kz, grid.nz()))};
        // Sort only across axes of equal box length; three passes suffice for
        // three elements and cover the all-equal case.
        for (int pass = 0; pass < 3; ++pass)
            for (int a = 0; a < 3; ++a)
                for (int b = a + 1; b < 3; ++b)
                    if (boxL[a] == boxL[b] && am[a] > am[b])
                        std::swap(am[a], am[b]);
        // ── the key ──────────────────────────────────────────────────────
        //
        // On an ISOTROPIC box, k^2 = (2pi/L)^2 (a^2+b^2+c^2), so the integer
        // SUM OF SQUARES is the exact class label and two different triples with
        // the same sum share a |k|.  Keying on the sorted triple instead misses
        // that: 0..26 gives 3654 sorted triples against 1243 distinct sums, so
        // 2.9 out of every 3.9 quadratures were still redundant -- and the cache
        // files were 117 KB where 40 KB would do.
        //
        // Anisotropic boxes keep the sorted triple, which is all that is exactly
        // valid there: a^2/Lx^2 + b^2/Ly^2 + c^2/Lz^2 does not collapse to one
        // integer, and matching on a floating-point k^2 would be matching on the
        // last bit of a sum whose order of accumulation differs between members.
        if (boxL[0] == boxL[1] && boxL[1] == boxL[2])
            key = {am[0]*am[0] + am[1]*am[1] + am[2]*am[2], -1, -1};
        else
            key = {am[0], am[1], am[2]};
        double k2 = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double t = kTwoPi * am[a] / boxL[a];
            k2 += t * t;
        }
        kmag = std::sqrt(k2);
    };

    // ── 1. enumerate the |k| classes, once for the whole grid ────────────
    std::map<std::array<int, 3>, int> class_id;
    std::vector<double> class_k;                       // representative |k|
    std::vector<int> point_class(nk_, 0);
    std::vector<double> point_form(nk_, 0.0);
    for (int kx = 0; kx < nx; ++kx)
        for (int ky = 0; ky < ny; ++ky)
            for (int kz = 0; kz < nzc; ++kz) {
                const std::size_t q =
                    (static_cast<std::size_t>(kx) * ny + ky) * nzc + kz;
                const Vec3 kv = grid.wavevector(kx, ky, kz);
                std::array<int, 3> key{};
                double k = 0.0;
                classify(kx, ky, kz, key, k);
                const auto it = class_id.find(key);
                int id;
                if (it == class_id.end()) {
                    id = static_cast<int>(class_k.size());
                    class_id.emplace(key, id);
                    class_k.push_back(k);
                } else {
                    id = it->second;
                    // The reduction rests on the CLASSIFIER, not on the maths:
                    // uhat is a function of |k| by inspection, so the only way
                    // to get a wrong kernel is to put two points of different
                    // |k| in one class.  Checked for every point, every run.
                    const double kown = std::sqrt(kv.x * kv.x + kv.y * kv.y
                                                + kv.z * kv.z);
                    if (std::fabs(kown - class_k[static_cast<std::size_t>(id)])
                        > 1e-12 * (kown + class_k[static_cast<std::size_t>(id)]))
                        throw std::logic_error(
                            "TailConvolution3D: |k| class collision -- a k-point "
                            "was matched to a class of different length. The "
                            "canonical key is wrong for this box shape.");
                }
                point_class[q] = id;
                point_form[q] = sinc(0.5 * kv.x * grid.dx())
                              * sinc(0.5 * kv.y * grid.dy())
                              * sinc(0.5 * kv.z * grid.dz());
            }
    const int ncls = static_cast<int>(class_k.size());
    classes_ = static_cast<long long>(ncls) * ns_ * ns_;

    // The moments are one quadrature per pair and are the k = 0 identity the
    // whole uniform-fluid limit rests on, so they are always recomputed rather
    // than read back: cheap, and never the thing a stale file gets wrong.
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j) {
            const std::vector<double> cuts = cuts_of(i, j);
            moment_[static_cast<std::size_t>(i) * ns_ + j] =
                4.0 * kPi * quad::gl_cut(
                    [&](double r) {
                        return r * r * ker(i, j, r);
                    }, 0.0, r_cut_, cuts, 24);
        }

    // ── 2. the radial spectrum: off disk if it is there, else quadrature ──
    std::vector<double> vals(static_cast<std::size_t>(ns_) * ns_ * ncls, 0.0);
    std::string full_key, path;
    if (!cache_dir.empty() && !cache_key.empty()) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "|grid %dx%dx%d L %.17g %.17g %.17g|rcut %.17g|src %d|ns %d|",
                      grid.nx(), grid.ny(), grid.nz(), grid.lx(), grid.ly(),
                      grid.lz(), r_cut_, static_cast<int>(source), ns_);
        full_key = "tail3d-v2|tag " + std::to_string(cache_key.size()) + ":" + cache_key + buf;
        // The panel edges ARE the quadrature: a model that learns a new kink must
        // not be served a spectrum integrated across it.
        for (int i = 0; i < ns_; ++i)
            for (int j = 0; j < ns_; ++j) {
                full_key += "cuts";
                for (const double c : cuts_of(i, j)) {
                    std::snprintf(buf, sizeof buf, " %.17g", c);
                    full_key += buf;
                }
                full_key += "|";
            }
        if (source == KernelSource::kRdaKernel)
            for (int i = 0; i < ns_; ++i) {
                std::snprintf(buf, sizeof buf, "rho%d %.17g|", i,
                              rho_ref[static_cast<std::size_t>(i)]);
                full_key += buf;
            }
        // FNV-1a, for the FILENAME only.  A collision cannot cause a wrong hit:
        // the full key is stored in the file and compared below.
        const std::uint64_t h = radial_digest(full_key.data(), full_key.size());
        std::snprintf(buf, sizeof buf, "/kern_%016llx.bin",
                      static_cast<unsigned long long>(h));
        path = cache_dir + buf;

        cache_hit_ = read_radial(path, full_key, ncls, ns_, vals);
    }

    if (!cache_hit_) {
        for (int i = 0; i < ns_; ++i)
            for (int j = 0; j < ns_; ++j) {
                const std::vector<double> cuts = cuts_of(i, j);
                for (int c = 0; c < ncls; ++c) {
                    const double k = class_k[static_cast<std::size_t>(c)];
                    double u;
                    if (k * r_cut_ < 1e-8) {
                        // Not merely k == 0: below this the sin(kr)/k form is a
                        // tiny difference over a tiny number and has no digits
                        // left, while the moment is exact.
                        u = moment_[static_cast<std::size_t>(i) * ns_ + j];
                    } else {
                        // gl_OSC, not gl_cut: the integrand carries sin(k r),
                        // and a fixed-order rule cannot integrate an
                        // oscillation it does not resolve.
                        u = (4.0 * kPi / k) * quad::gl_osc(
                            [&](double r) {
                                return r * std::sin(k * r) * ker(i, j, r);
                            }, 0.0, r_cut_, cuts, 24, k);
                    }
                    vals[(static_cast<std::size_t>(i) * ns_ + j) * ncls + c] = u;
                }
            }
        if (!path.empty()) write_radial(path, full_key, ncls, ns_, vals);
    }

    // ── 3. expand onto the k-grid ────────────────────────────────────────
    for (int i = 0; i < ns_; ++i)
        for (int j = 0; j < ns_; ++j)
            for (std::size_t q = 0; q < nk_; ++q)
                khat_[slot(i, j, q)] =
                    vals[(static_cast<std::size_t>(i) * ns_ + j) * ncls
                       + point_class[q]] * point_form[q];
}

void TailConvolution3D::convolve(const Field& x, const Boundary& outside,
                                 Field& psi) const {
    if (outside.kind != Boundary::Kind::kPeriodic)
        throw std::invalid_argument(
            "TailConvolution3D: an FFT convolution is circular, so the only "
            "boundary it can honour is periodic");
    const std::size_t nr = fft_.real_size();
    psi.assign(x.size(), 0.0);

    std::vector<Complex> xhat(nk_), acc(nk_);
    std::vector<double> tmp(nr);

    // One forward transform per species, reused across all i -- the kernel is
    // a full ns x ns matrix and transforming x_j once per (i,j) would do ns
    // times the work for the same answer.
    std::vector<std::vector<Complex>> xh(static_cast<std::size_t>(ns_));
    for (int j = 0; j < ns_; ++j) {
        xh[static_cast<std::size_t>(j)].resize(nk_);
        fft_.forward(x.data() + grid_->index(0, j), xh[static_cast<std::size_t>(j)].data());
    }

    for (int i = 0; i < ns_; ++i) {
        std::fill(acc.begin(), acc.end(), Complex(0.0, 0.0));
        for (int j = 0; j < ns_; ++j)
            for (std::size_t q = 0; q < nk_; ++q)
                acc[q] += xh[static_cast<std::size_t>(j)][q] * khat_[slot(i, j, q)];
        fft_.backward(acc.data(), tmp.data());
        double* o = psi.data() + grid_->index(0, i);
        for (std::size_t q = 0; q < nr; ++q) o[q] = tmp[q];
    }
}

}  // namespace cdft
