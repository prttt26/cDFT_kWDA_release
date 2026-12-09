//  The on-disk external field: header, digests, and the two refusals.

#include "cdft/vext_file.hpp"

#include "cdft/mof.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace cdft {

namespace {

constexpr char     kMagic[8]  = {'c', 'd', 'f', 't', 'V', 'e', 'x', 't'};
constexpr std::uint64_t kByteOrder = 0x0123456789abcdefULL;

}  // namespace

std::uint64_t geometry_digest(const Geometry& g) {
    std::uint64_t h = fnv1a_of(g.n(), 0xcbf29ce484222325ULL);
    for (int k = 0; k < g.n(); ++k) {
        const Vec3 p = g.position(k);
        h = fnv1a_of(p.x, h);
        h = fnv1a_of(p.y, h);
        h = fnv1a_of(p.z, h);
    }
    return h;
}

// ══════════════════════════════════════════════════════════════════════════
//  The header, read and written in one place
// ══════════════════════════════════════════════════════════════════════════
namespace detail {

struct VextHeader {
    char          magic[8];
    std::uint64_t byte_order;
    std::uint32_t version;
    std::uint32_t n_species;
    long long     n_cells;
    std::uint64_t geometry;
    std::uint64_t source;
    std::uint64_t payload;
    double        build_seconds;
};
static_assert(sizeof(VextHeader) == 64, "the format's header is 64 bytes");

/// Read and validate the fixed part.  Everything here is a refusal that names
/// what it saw, because a Vext file is consulted precisely when someone is not
/// watching -- a message saying only "bad file" would send them to the wrong
/// place.
VextHeader read_header(std::istream& in, const std::string& path) {
    VextHeader h{};
    in.read(reinterpret_cast<char*>(&h), sizeof h);
    if (in.gcount() != static_cast<std::streamsize>(sizeof h))
        throw std::runtime_error(
            "read_vext: " + path + " is shorter than a header ("
            + std::to_string(in.gcount()) + " of " + std::to_string(sizeof h)
            + " bytes). A file this short is a failed write, not a field.");
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0)
        throw std::runtime_error(
            "read_vext: " + path + " is not a cdft external-field file (bad magic). "
            "This format is binary; a text file that happens to sit at this path is "
            "refused rather than parsed as doubles.");
    if (h.byte_order != kByteOrder)
        throw std::runtime_error(
            "read_vext: " + path + " was written on a machine of the opposite byte "
            "order. This is a LOCAL CACHE of raw IEEE doubles, not an interchange "
            "format -- delete it and let this run recompute the field.");
    if (h.version != kVextFormatVersion)
        throw std::runtime_error(
            "read_vext: " + path + " is format version " + std::to_string(h.version)
            + ", this build writes " + std::to_string(kVextFormatVersion)
            + ". The layout changed; delete the file and let it be rewritten.");
    if (h.n_species > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("read_vext: " + path + " declares " + std::to_string(h.n_species)
                                 + " species, which this build's int API cannot represent");
    if (h.n_species <= 0 || h.n_cells <= 0)
        throw std::runtime_error(
            "read_vext: " + path + " declares " + std::to_string(h.n_species)
            + " species and " + std::to_string(h.n_cells) + " cells; both must be >= 1.");
    return h;
}

}  // namespace detail

bool vext_file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return static_cast<bool>(f);
}

VextFileInfo read_vext_info(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("read_vext: cannot open " + path);
    const detail::VextHeader h = detail::read_header(in, path);
    VextFileInfo info;
    info.version = h.version;
    info.n_species = static_cast<int>(h.n_species);
    info.n_cells = h.n_cells;
    info.geometry = h.geometry;
    info.source = h.source;
    info.build_seconds = h.build_seconds;
    return info;
}

// ══════════════════════════════════════════════════════════════════════════
//  TabulatedExternal's two file operations
//
//  They live here rather than beside the evaluating constructor so that the
//  format is described, written and read in ONE translation unit.  A layout
//  that is written in one file and parsed in another is a layout that can drift
//  by a field.
// ══════════════════════════════════════════════════════════════════════════

void TabulatedExternal::write(const std::string& path) const {
    if (source_ == 0)
        throw std::runtime_error(
            "TabulatedExternal::write: this table has no source digest, so nothing "
            "could ever check the file it would produce. Build it with the digest of "
            "the potential it came from (MofAtomSum::digest()).");

    detail::VextHeader h{};
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.byte_order = kByteOrder;
    h.version    = kVextFormatVersion;
    h.n_species  = static_cast<std::uint32_t>(ns_);
    h.n_cells    = grid_->n();
    h.geometry   = geometry_digest(*grid_);
    h.source     = source_;
    h.payload    = fnv1a(value_.data(), value_.size() * sizeof(double));
    h.build_seconds = build_seconds_;

    // Write beside the target and rename.  An interrupted write then leaves the
    // PREVIOUS file intact instead of a truncated one -- and a truncated one is
    // exactly what a size check cannot catch, since a failure after the seek
    // leaves the right length with the wrong bytes.
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("TabulatedExternal::write: cannot open " + tmp);
        out.write(reinterpret_cast<const char*>(&h), sizeof h);
        out.write(reinterpret_cast<const char*>(value_.data()),
                  static_cast<std::streamsize>(value_.size() * sizeof(double)));
        if (!out)
            throw std::runtime_error(
                "TabulatedExternal::write: failed while writing " + tmp
                + " (disk full?). The previous file, if any, is untouched.");
    }
    // Rename replaces a file atomically on the supported POSIX host. Never
    // unlink the old target first: a failed rename must leave it intact.
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error(
            "TabulatedExternal::write: wrote " + tmp + " but could not rename it to "
            + path);
}

TabulatedExternal::TabulatedExternal(const Geometry& grid, const std::string& path,
                                     int n_species, std::uint64_t source_digest)
    : grid_(&grid), ns_(n_species) {
    if (n_species <= 0)
        throw std::invalid_argument("TabulatedExternal: n_species must be >= 1");
    if (source_digest == 0)
        throw std::invalid_argument(
            "TabulatedExternal: loading needs the digest of the potential the file is "
            "supposed to hold; 0 means unidentified, which is the one thing a cache "
            "must never accept.");
    const auto t0 = std::chrono::steady_clock::now();

    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("read_vext: cannot open " + path);
    const detail::VextHeader h = detail::read_header(in, path);

    // ── the three refusals, most specific first ──────────────────────────
    if (static_cast<int>(h.n_species) != ns_)
        throw std::runtime_error(
            "read_vext: " + path + " holds " + std::to_string(h.n_species)
            + " species, this run has " + std::to_string(ns_)
            + ". The field is per-species -- it mixes the framework against each gas "
              "-- so a file for a different mixture is a different field.");
    if (h.n_cells != grid.n())
        throw std::runtime_error(
            "read_vext: " + path + " holds " + std::to_string(h.n_cells)
            + " cells, this grid has " + std::to_string(grid.n())
            + ". Use one file per grid (the default path carries the cell counts for "
              "exactly this reason).");
    const std::uint64_t geom = geometry_digest(grid);
    if (h.geometry != geom) {
        char b[64];
        std::snprintf(b, sizeof b, "%016llx vs %016llx",
                      static_cast<unsigned long long>(h.geometry),
                      static_cast<unsigned long long>(geom));
        throw std::runtime_error(
            "read_vext: " + path + " was built on a DIFFERENT grid (" + b
            + ") -- same cell count, different cell centres. This is a cache and not "
              "an interpolator, so its values mean nothing at these points. Delete the "
              "file, or point --vext somewhere else.");
    }
    if (h.source != source_digest) {
        char b[64];
        std::snprintf(b, sizeof b, "%016llx vs %016llx",
                      static_cast<unsigned long long>(h.source),
                      static_cast<unsigned long long>(source_digest));
        throw std::runtime_error(
            "read_vext: " + path + " was built from a DIFFERENT potential (" + b
            + "). Something that beta_v reads has changed: the cell, the framework "
              "cutoff or tolerance, an atom position or type, the temperature, or a "
              "gas sigma/epsilon. Refusing rather than recomputing on top of it -- a "
              "stale field converges and reports a plausible answer for a system you "
              "are not simulating. Delete the file to have it rebuilt.");
    }

    const std::size_t count = static_cast<std::size_t>(h.n_cells)
                            * static_cast<std::size_t>(h.n_species);
    value_.resize(count);
    in.read(reinterpret_cast<char*>(value_.data()),
            static_cast<std::streamsize>(count * sizeof(double)));
    if (in.gcount() != static_cast<std::streamsize>(count * sizeof(double)))
        throw std::runtime_error(
            "read_vext: " + path + " ends after " + std::to_string(in.gcount())
            + " of " + std::to_string(count * sizeof(double))
            + " payload bytes -- a truncated or half-written file.");
    const std::uint64_t pay = fnv1a(value_.data(), count * sizeof(double));
    if (pay != h.payload)
        throw std::runtime_error(
            "read_vext: " + path + " has the right length but the wrong contents (its "
            "payload digest does not match its header). This is what a write "
            "interrupted AFTER the seek leaves behind, which a size check cannot see. "
            "Delete it.");

    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("read_vext: " + path + " has unexpected bytes after its declared payload");

    source_ = h.source;
    build_seconds_ = h.build_seconds;   // what the file SAVED, not what it cost
    loaded_ = true;
    build_index();
    load_seconds_ = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
}

}  // namespace cdft
