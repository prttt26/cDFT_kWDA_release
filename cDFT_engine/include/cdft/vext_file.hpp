#pragma once
//  An external field on disk -- what the prototype's `Read_Vext` asked for.
//
//  `TabulatedExternal` already evaluates a field once per Geometry and serves it
//  from a table; it costs O(cells * atoms), does not depend on the state point,
//  and is thrown away when the process exits.  An isotherm is a sequence of
//  processes over ONE cell and ONE framework, so it paid that cost at every
//  point for a field that never changed.
//
//  Measured on IRMOF-1 (424 atoms, 52^3 = 140608 cells, 2 species) with the
//  shipped sample, i.e. Cutoff = 0 and one image shell: 4.44 s to evaluate,
//  0.02 s to load -- 223x.  Writing the 2.2 MB costs 0.08 s, under 2% of the
//  evaluation.  At the prototype's finite 12.9 A cutoff, where no image shell is
//  needed, the same evaluation is 1.85 s.
//
//  On ONE run that is now most of the setup rather than a corner of it: the
//  whole run goes 11.25 s -> 6.93 s, i.e. 38%.  (It was 11% when this note was
//  first written, and the difference is not this file -- Functional's
//  construction fell from 30.08 s to 0.84 s when the Gauss-Legendre nodes
//  stopped being re-solved once per panel.  The atom sum did not get cheaper;
//  everything around it did.)
//
//  What it is really for is still the N state points of an isotherm, where the
//  saving is N * 4.44 s against a field that never changed.
//
//  ── the whole problem is not writing it, it is knowing when to trust it ──
//
//  A cached field that belongs to a DIFFERENT system does not crash and does not
//  look wrong: it converges, satisfies the solver's residual, and reports a
//  perfectly plausible uptake for a solid you are not simulating.  There is no
//  downstream check that catches it, because every downstream check is a
//  statement about the field it was given.
//
//  So the file is keyed by TWO digests, and a mismatch in either is a refusal
//  rather than a recompute:
//
//    GEOMETRY  every cell centre, bit for bit.  `TabulatedExternal` is a cache
//              and not an interpolator, so a value is meaningless anywhere but
//              at the point it was built on -- and cell centres are exact
//              functions of the grid's members (see `point_bits` in mof.cpp), so this is a
//              bit comparison rather than a tolerance.
//
//    SOURCE    everything the producing potential's `beta_v` reads.  For
//              MofAtomSum that is the cell, the resolved cutoff and image
//              shells, every atom position and type index, the mixed
//              (sigma^2, 4 beta eps, shift) per species-type pair, and the
//              analytic tail correction -- see `MofAtomSum::digest`, which is
//              enumerated against the body of `beta_v` rather than against a
//              description of it.
//
//  A digest can collide; this one is 64 bits over a few megabytes of input, so
//  the probability is not zero.  It is, however, the same bet every content-
//  addressed cache makes, and the alternative -- storing the inputs and
//  comparing them -- is storing the framework a second time.  What matters is
//  that the failure mode is a REFUSAL on any change we can see, not a silent
//  acceptance of any change we forgot to look at: the digest covers the state
//  `beta_v` reads, so nothing that changes the field can leave it unchanged.
//
//  ── the format ──────────────────────────────────────────────────────────
//
//  A LOCAL CACHE, not an interchange format.  Raw IEEE doubles in the host's
//  byte order, so a file does not travel between machines of different
//  endianness -- and says so, via a sentinel word that a byte-swapped reader
//  fails on immediately instead of reading 1e+300 everywhere.
//
//      offset  type      field
//      0       char[8]   "cdftVext"
//      8       u64       0x0123456789abcdef  -- byte-order sentinel
//      16      u32       format version
//      20      u32       n_species
//      24      i64       n_cells
//      32      u64       geometry digest
//      40      u64       source digest
//      48      u64       payload digest
//      56      f64       seconds the evaluation took, for the report
//      64      f64[]     n_species * n_cells values, species-major
//
//  The payload digest is what catches a truncated or half-written file, which a
//  size check alone does not: an interrupted write leaves a file of the right
//  length whenever the failure came after the seek.

#include "cdft/external.hpp"
#include "cdft/grid.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace cdft {

/// FNV-1a over raw bytes.  Not cryptographic and not meant to be: it is a
/// content key for a local cache, chosen because it is a dozen lines with no
/// dependency and gives the same answer on every build of this engine.
inline std::uint64_t fnv1a(const void* data, std::size_t bytes,
                           std::uint64_t seed = 0xcbf29ce484222325ULL) {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/// Fold one trivially-copyable value into a running digest.
template <typename T>
inline std::uint64_t fnv1a_of(const T& v, std::uint64_t seed) {
    static_assert(std::is_trivially_copyable<T>::value, "digest needs raw bytes");
    return fnv1a(&v, sizeof v, seed);
}

/// The digest of every cell centre this Geometry produces, in order.
///
/// O(cells) and evaluated twice per cached run -- once to write, once to check
/// -- which is nothing beside the O(cells * atoms) it guards.
std::uint64_t geometry_digest(const Geometry& g);

/// What a stored file says about itself, without reading its payload.
struct VextFileInfo {
    std::uint32_t version = 0;
    int           n_species = 0;
    long long     n_cells = 0;
    std::uint64_t geometry = 0;
    std::uint64_t source = 0;
    double        build_seconds = 0.0;
};

/// The format this build writes.  Bumped only when the LAYOUT changes; a
/// version it does not recognise is refused by number rather than misread.
inline constexpr std::uint32_t kVextFormatVersion = 1;

/// Read the header alone.  Throws if the file is missing, too short, not a Vext
/// file, byte-swapped, of an unknown version, or with an unrepresentable count.
/// The loading constructor also requires exactly the declared payload length.
VextFileInfo read_vext_info(const std::string& path);

/// True if `path` exists and can be opened for reading.  Separate from
/// `read_vext_info` because "not there yet" is the ordinary first-run case and
/// must not be reported the same way as "there and wrong".
bool vext_file_exists(const std::string& path);

}  // namespace cdft
