#pragma once
//  cdft::MofAtomSum -- the external potential of a crystalline adsorbent, as a
//  sum of Lennard-Jones 12-6 site-site terms over the framework atoms, and
//  cdft::read_mof_input -- the prototype's `input.dat` format.
//
//  This is the first external potential in the engine that is not a function of
//  z alone, and it is the reason `ExternalPotential::beta_v` takes a Vec3
//  rather than a height.  Nothing else about the interface changes.
//
//  ── what it computes ─────────────────────────────────────────────────────
//
//      beta V_i(r) = Sum_a 4 beta eps_ia [ (s_ia/d)^12 - (s_ia/d)^6 ] - shift_ia
//
//  summed over framework atoms `a` within `cutoff` of r, where d is the
//  minimum-image distance, the mixing is Lorentz-Berthelot on the site
//  parameters, and `shift_ia` is that pair's value AT the cutoff, so each
//  contributing term goes to zero continuously there.  The shift is applied per
//  contributing pair, not once at the end -- which is the same thing only if
//  you know how many pairs contributed.
//
//  ── periodic images: summed, not replicated ──────────────────────────────
//  The prototype made the cutoff legal by REPLICATING the unit cell until the
//  box was at least twice the cutoff (`pdx = int(2*cutoff/Lx) + 1`) and then
//  applying the minimum image.  That works, but it also enlarges the box the
//  FLUID is solved in, so a cutoff slightly over L/2 quadruples the grid for a
//  reason that has nothing to do with the fluid.
//
//  Here the image sum is explicit: minimum image first, then `image_shells()`
//  extra shells per axis, chosen as floor(cutoff/L + 1/2) -- the smallest
//  number that can still reach the cutoff once |d| <= L/2.  For a cell wider
//  than twice the cutoff that is zero extra shells and the two agree term for
//  term; for a narrower one this is exact where replication would have changed
//  the problem.
//
//  ── inside the cores: one rule, not two magic numbers ────────────────────
//  The prototype clamped the separation at 0.1*sigma_mix, capping beta V at
//  4*eps*1e12, and then guarded every consumer with `if (vext < 200)`.  The
//  engine already has exactly one mechanism for this -- `beta_v_cut`, which
//  EXCLUDES a cell from the variable set and reports how many it excluded --
//  so no cap is applied here.  A point on top of an atom returns +infinity, a
//  point near one returns a huge finite number, and both are excluded by the
//  same rule that handles a hard wall.  The guard below is an overflow guard
//  (the 12th power would become inf and inf-inf is NaN), not a physical cap:
//  it triggers only at separations ~1e-23 sigma, where the potential is
//  already 1e100 times over any cut.

#include "cdft/config.hpp"
#include "cdft/external.hpp"
#include "cdft/fmt.hpp"
#include "cdft/functional.hpp"
#include "cdft/grid.hpp"
#include "cdft/vext_file.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cdft {

/// What happens at the end of the sum.
enum class FrameworkTail {
    /// Truncate and SHIFT each contributing pair by its own value at the
    /// cutoff, so every term goes to zero continuously there.  This is the
    /// prototype's convention and reproduces it term for term.
    kShifted,
    /// Truncate without shifting.  Only meaningful together with the analytic
    /// tail correction below -- alone it leaves a discontinuity with nothing
    /// compensating it.
    kPlain,
};

class MofAtomSum : public ExternalPotential {
public:
    /// The tolerance a FrameworkSpec carries when its file gave none.  It lives
    /// with the spec because it is a FIELD's default, not a class's -- see
    /// FrameworkSpec::kDefaultTolerance for what the number is and why.
    static constexpr double kDefaultTolerance = FrameworkSpec::kDefaultTolerance;
    /// `cell` is the periodic box the potential repeats over -- the same box
    /// the fluid grid spans.  `type_id` indexes into `types` BY ITS id field,
    /// not by position; an atom whose id is not declared is an error, because
    /// silently dropping it would change the potential everywhere.
    ///
    /// ── cutoff > 0: the prototype's parameter, unchanged ────────────────
    /// Truncate at `cutoff` with `tail` deciding the shift.  Passing the
    /// cutoff from an input.dat reproduces the prototype exactly.
    ///
    /// ── cutoff == 0: NO CUTOFF ──────────────────────────────────────────
    /// The radius is then derived from `tolerance` instead, the shift is
    /// dropped, and the mean field of everything beyond that radius is added
    /// back ANALYTICALLY:
    ///
    ///     Int_R^inf 4 pi r^2 . 4 beta eps [(s/r)^12 - (s/r)^6] dr
    ///       = 16 pi beta eps [ s^12/(9 R^9) - s^6/(3 R^3) ]
    ///
    /// summed over framework types at their number density in the cell.  So
    /// the parameter changes from a LENGTH, which has no correct value, to a
    /// PRECISION, which does.
    ///
    /// This is not cosmetic.  Measured on IRMOF-1: the file's own cutoff of
    /// 12.9 A -- which is exactly L/2, the most a minimum-image code can use --
    /// puts the Henry constant 11.8% below its converged value.  See the note
    /// on `image_shells`: reaching past L/2 at all is something the image sum
    /// makes cheap and cell replication does not.
    MofAtomSum(Vec3 cell,
               std::vector<Vec3> position, std::vector<int> type_id,
               std::vector<MofAtomType> types,
               std::vector<double> sigma_fluid, std::vector<double> beta_eps_fluid,
               double cutoff,
               FrameworkTail tail = FrameworkTail::kShifted,
               double tolerance = kDefaultTolerance);

    /// The largest number of periodic image cells a tolerance-derived radius
    /// may ask for, per query.  Beyond this the constructor refuses rather
    /// than running for hours -- see the note on the cost law.
    static constexpr long kMaxImageCells = 343;   // shells <= 3 on every axis

    double beta_v(int species, Vec3 r) const override;

    int    n_atoms()   const { return static_cast<int>(pos_.size()); }
    int    n_species() const { return static_cast<int>(sigma_fluid_.size()); }
    int    n_types()   const { return static_cast<int>(types_.size()); }
    /// The radius actually summed to: the given cutoff, or the one derived
    /// from the tolerance when the cutoff was switched off.
    double cutoff()    const { return cutoff_; }
    Vec3   cell()      const { return cell_; }
    bool   cutoff_disabled() const { return corrected_; }
    /// The analytic mean field beyond `cutoff()`, added to every point.  Zero
    /// unless the cutoff was switched off.
    double tail_correction(int species) const {
        return correction_[static_cast<std::size_t>(species)];
    }

    /// Extra image shells needed on `axis` beyond the minimum image: zero
    /// whenever the box is at least twice the cutoff.
    int image_shells(int axis) const { return shells_[static_cast<std::size_t>(axis)]; }

    /// The mixed parameters actually in use, so a test can check the mixing
    /// rule against the inputs rather than against a restatement of it.
    double sigma_mix(int species, int type_index) const;
    double beta_eps_mix(int species, int type_index) const;

    /// A 64-bit key for everything `beta_v` reads.
    ///
    /// Enumerated against the BODY of `beta_v` rather than against a description
    /// of it: the cell, the resolved cutoff and its square, the image shells,
    /// every atom position and resolved type index, the mixed (sigma^2,
    /// 4 beta eps, shift) per species-type pair, and the per-species tail
    /// correction. A versioned domain and the species/type/atom counts delimit
    /// these arrays. Raw type-ID labels are represented by resolved indices.
    /// This is a native-ABI content hash; 64-bit collisions remain possible.
    ///
    /// Used to key the on-disk field (see vext_file.hpp).  Never zero for a
    /// constructed potential, because 0 is the "unidentified" sentinel there.
    std::uint64_t digest() const;

    /// Which entry of `types()` atom `a` resolved to.
    int  type_of(int a) const { return type_[static_cast<std::size_t>(a)]; }
    const std::vector<MofAtomType>& types() const { return types_; }

private:
    Vec3 cell_;
    double cutoff_ = 0.0, cutoff2_ = 0.0;
    std::vector<Vec3> pos_;
    std::vector<int>  type_;          ///< index into types_, resolved once
    std::vector<MofAtomType> types_;
    std::vector<double> sigma_fluid_, beta_eps_fluid_;
    /// Per (species, type): sigma^2, 4*beta*eps, and the value at the cutoff.
    std::vector<double> s2_, e4_, shift_;
    std::vector<double> correction_;   ///< per species; zero unless corrected_
    bool corrected_ = false;
    int shells_[3] = {0, 0, 0};

    std::size_t slot(int species, int t) const {
        return static_cast<std::size_t>(species) * types_.size()
             + static_cast<std::size_t>(t);
    }
};

// ══════════════════════════════════════════════════════════════════════════
//  The prototype's input.dat
//
//  Line-oriented, with a text header line before each numeric block.  The
//  reader consumes NUMERIC lines in order and skips anything else, rather than
//  counting header words as the prototype does (`ip >> tip >> tip >> tip`):
//  that version silently misparses the whole rest of the file if a header
//  gains or loses a word.
//
//  Deliberately parsed and kept: the box, the angles, dL and the Nmax caps,
//  the temperature, the gas parameters and their Special_case overrides, the
//  four cutoffs, the atom types and the atom positions.  Deliberately parsed
//  and DISCARDED: Kapa, Delta_Max, Torr, Read_Vext, EOS, Diff_EOS, N3_cutoff,
//  the masses and the Knudsen/MFV numbers.  They belong to the prototype's
//  solver and transport model, not to the external potential, and keeping them
//  here would suggest they do something.
// ══════════════════════════════════════════════════════════════════════════

/// The whole of an `input.dat`, as the four layers it actually describes.
///
/// It is an AGGREGATE, not a fifth kind of thing: every field lives in exactly
/// one spec and this struct adds none of its own.  That is what makes the split
/// worth doing -- `slit` takes the `model` member alone and gets the engine's
/// one reading of the selectors, and `read_framework` fills `framework` alone
/// from a file that mentions no fluid.
///
/// ── the file's two halves, and why the seam is where it is ───────────────
/// Everything up to and including the optional cutoff block describes the grid,
/// the fluid and the model; everything after it describes the framework.  That
/// split is why the cutoff block sits where it does rather than at the end of
/// the file: it is the last thing about the fluid, and it is the part a user
/// actually edits, so it must not be buried under hundreds of atom lines.
///
/// The seam is also exactly where `read_mof_input(fluid, framework)` cuts, so
/// the two-file form is the same reader stopping and resuming rather than a
/// second format.
struct MofInput {
    GridSpec      grid;
    FluidSpec     fluid;
    ModelSpec     model;
    FrameworkSpec framework;
};

/// One file, carrying all four layers -- the prototype's form, unchanged.
///
/// Counts, type/species IDs and serials must be finite representable integers.
/// Throws std::runtime_error with the offending line on any malformed field.
MofInput read_mof_input(const std::string& path);

/// TWO files: the fluid half in one, the framework in the other.
///
/// The cut is the seam the single-file format already has, so neither half is a
/// new dialect -- `fluid_path` is an input.dat that STOPS after the optional
/// cutoff block, and `framework_path` is one that STARTS at Read_Vext.  A file
/// that runs past the seam is refused by the same "unexpected extra data" check
/// the single-file form uses, naming the two-file form as the likely intent.
///
/// ── what this buys, and it is not tidiness ───────────────────────────────
/// A framework is hundreds to hundreds of thousands of lines and does not
/// change across an isotherm; the fluid half is the ten lines a user edits
/// between runs.  Splitting them means a sweep edits a small file and a
/// framework is shared by reference rather than by copy -- and a copy is how
/// two runs silently stop describing the same solid.
///
/// The one thing that does NOT split cleanly is the framework's epsilon: the
/// file column is in K and `MofAtomType::beta_eps` is divided by T at read
/// time, so the framework half cannot be parsed without the fluid half's
/// temperature.  Hence the order: the fluid file is read first, and its
/// temperature is what `read_framework` is then given.
MofInput read_mof_input(const std::string& fluid_path,
                        const std::string& framework_path);

/// The framework half alone, at a stated temperature.
///
/// `temperature` is in K and must be finite and > 0; it is used for exactly one thing --
/// turning the file's Epsilon column into `MofAtomType::beta_eps`.  Passing the
/// wrong one is not detectable here, which is why the two-file reader above
/// takes it from the fluid file rather than from an argument.
FrameworkSpec read_framework(const std::string& path, double temperature);

/// An external potential evaluated ONCE on a grid and served from the table.
///
/// `Functional` calls `beta_v` once per cell per species in its constructor, so
/// an atom sum costs O(cells * atoms) per Functional -- measured 4.39 s for
/// IRMOF-1 (424 atoms, 52^3 cells, 2 species) as the shipped sample configures
/// it, and 1.85 s at the prototype's finite 12.9 A cutoff, where no image shell
/// is needed.  An isotherm rebuilds the Functional at every state point and
/// would pay that again each time, for a field that does not depend on the
/// state point at all.  (This is what the prototype's `Read_Vext` flag and its
/// `Vext.dat` were for, and what the loading constructor below now does -- see
/// vext_file.hpp.)
///
/// The atom sum is now the LARGER part of the setup, which reverses what this
/// note used to say.  The REST of the construction was 30.08 s and is 0.84 s
/// since the Gauss-Legendre nodes stopped being re-solved per panel (see
/// src/quadrature.hpp), so the split is 4.39 s of field against 0.84 s of
/// everything else -- 84% of setup, and this cache removes essentially all of
/// it.  Whole run at 52^3: 40.07 s before either cache, 6.93 s with both.
///
/// It is a CACHE, not an interpolator.  A query that is not one of the grid
/// points it was built on throws rather than returning the nearest value:
/// silently answering a question it was not built for is exactly how a cache
/// turns into a wrong answer that still converges.
class TabulatedExternal : public ExternalPotential {
public:
    /// Evaluate `v` on every cell of `grid` and keep the values.
    ///
    /// `source_digest` identifies WHAT was evaluated, and is carried only so
    /// that `write()` can store it -- this constructor does not interpret it.
    /// 0 means "unidentified", and such a table refuses to be written: a file
    /// with no source key is one that can never be checked against anything.
    TabulatedExternal(const Geometry& grid, const ExternalPotential& v, int n_species,
                      std::uint64_t source_digest = 0);

    /// Load a table written by `write()`, and REFUSE it unless it belongs to
    /// this grid and this source.
    ///
    /// The check is the whole point of the constructor.  A stale field does not
    /// crash and does not look wrong -- it converges and reports a plausible
    /// answer for a system you are not simulating -- so the only place it can
    /// be caught is here, before anything downstream has been told anything.
    /// See vext_file.hpp for what each digest covers.
    TabulatedExternal(const Geometry& grid, const std::string& path,
                      int n_species, std::uint64_t source_digest);

    double beta_v(int species, Vec3 r) const override;

    /// Write this table where the loading constructor can find it.
    ///
    /// Writes to `path + ".tmp"` and renames, so an interrupted write leaves the
    /// previous file intact rather than a half one that passes a size check.
    /// On the supported POSIX host, replacement uses rename without unlinking
    /// the target first; an incompatible target such as a directory is preserved.
    void write(const std::string& path) const;

    /// Seconds spent filling the table, for whoever wants to report it.  For a
    /// loaded table this is what the ORIGINAL evaluation cost -- i.e. what the
    /// file saved -- and `load_seconds()` is what reading it cost instead.
    double build_seconds() const { return build_seconds_; }
    double load_seconds()  const { return load_seconds_; }
    /// True if the values came off disk rather than from an evaluation.
    bool   loaded() const { return loaded_; }
    std::uint64_t source_digest() const { return source_; }

private:
    void build_index();

    const Geometry* grid_;
    int ns_ = 0;
    std::vector<double> value_;
public:
    /// The key is the cell centre's three coordinates as EXACT bit patterns, so
    /// map equality is point equality.  A hash of them is only the bucket: it
    /// is not injective, and an index keyed on it read hash collisions as
    /// duplicate centres (false refusals at 138^3, 144^3, ... on a 30 A box)
    /// and could have matched an off-grid point to the wrong cell.
    struct PointBits {
        std::uint64_t x, y, z;
        bool operator==(const PointBits& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct PointBitsHash {
        std::size_t operator()(const PointBits& p) const;
    };

private:
    std::unordered_map<PointBits, int, PointBitsHash> index_;
    double build_seconds_ = 0.0;
    double load_seconds_ = 0.0;
    std::uint64_t source_ = 0;
    bool loaded_ = false;
};

/// The CELL BOLTZMANN AVERAGE of another field: what `mof --vext-sub S` solves in.
///
///     beta V_eff(r) = -ln( (1/S^3) Sum_j exp(-beta V(r + o_j)) ),
///     o_j = ((a + 1/2)/S - 1/2) h  per axis,  a = 0 .. S-1
///
/// so the S^3 points fill the cell centred on r in a regular sub-lattice.
///
/// ── why: the field is the one thing on the grid that is NOT smooth ──────
/// At a dilute state the uptake is ~ rho_b Int exp(-beta V), and a grid sum of a
/// periodic integrand is exact up to ALIASING -- the integrand's Fourier content
/// at the reciprocal grid vectors.  exp(-beta V) rises from 0 to O(1) across the
/// r^-12 wall in a few tenths of an angstrom, so at h ~ 0.5 A that content is
/// large, and it is what makes the answer change when the framework is rigidly
/// translated against the grid (research/grid_alias: 1e-3 relative at
/// h = 0.49 A on a 4095-atom carbon).  The sum of the cell averages IS the
/// h/S grid's sum of exp(-beta V), so the ideal part of the uptake gets the
/// fine grid's aliasing while the functional keeps the coarse one.
///
/// Log-sum-exp from the smallest sub-point value, so a cell that is mostly
/// inside an atom does not underflow to +inf while one sub-point is open; a
/// cell whose sub-points are ALL +inf is +inf.  S = 1 returns `v`'s own value
/// at r, bit for bit.
class CellBoltzmannAverage : public ExternalPotential {
public:
    CellBoltzmannAverage(const ExternalPotential& v, Vec3 spacing, int sub);
    double beta_v(int species, Vec3 r) const override;
    int sub() const { return sub_; }
    /// A key for the averaged field, from the source's: the same source at a
    /// different S or spacing is a different field and must not share a cache.
    std::uint64_t digest(std::uint64_t source_digest) const;

private:
    const ExternalPotential& v_;
    Vec3 h_;
    int sub_;
};

/// The potential the input file describes, with the gas sigmas and epsilons
/// mixed in.  Equivalent to constructing MofAtomSum by hand; provided so the
/// units conversion (epsilon in K -> beta*epsilon) happens in exactly one
/// place.
///
/// `tolerance` is consulted only when the file's Cutoff field is 0, which is
/// how an input.dat asks for the cutoff-free evaluation.
MofAtomSum make_mof_potential(const MofInput& in,
                              double tolerance = MofAtomSum::kDefaultTolerance);

}  // namespace cdft
