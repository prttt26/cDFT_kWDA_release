#include "cdft/mof.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace cdft {
namespace {

/// The 12th power of sigma/d overflows a double once (sigma/d)^6 passes ~1e154,
/// and inf - inf is NaN, so the sum has to stop before that.  This is a
/// REPRESENTABILITY bound, not a physical cap: at this value the potential is
/// already ~1e140 times any beta_v_cut a caller would set, and the cell it
/// belongs to is excluded either way.
constexpr double kPow6Overflow = 1e140;
constexpr double kPi = 3.14159265358979323846;

}  // namespace

MofAtomSum::MofAtomSum(Vec3 cell,
                       std::vector<Vec3> position, std::vector<int> type_id,
                       std::vector<MofAtomType> types,
                       std::vector<double> sigma_fluid,
                       std::vector<double> beta_eps_fluid,
                       double cutoff, FrameworkTail tail, double tolerance)
    : cell_(cell), cutoff_(cutoff),
      pos_(std::move(position)), types_(std::move(types)),
      sigma_fluid_(std::move(sigma_fluid)),
      beta_eps_fluid_(std::move(beta_eps_fluid)),
      corrected_(cutoff == 0.0) {
    if (!(cell_.x > 0.0 && cell_.y > 0.0 && cell_.z > 0.0))
        throw std::invalid_argument("MofAtomSum: the cell must have positive lengths");
    if (cutoff < 0.0)
        throw std::invalid_argument(
            "MofAtomSum: cutoff must be > 0, or exactly 0 to switch it off in "
            "favour of the tolerance");
    if (corrected_ && !(tolerance > 0.0))
        throw std::invalid_argument(
            "MofAtomSum: with the cutoff switched off, tolerance must be > 0 -- it "
            "is what replaces it");
    if (pos_.size() != type_id.size())
        throw std::invalid_argument("MofAtomSum: one type id per atom, please");
    if (types_.empty())
        throw std::invalid_argument("MofAtomSum: no atom types declared");
    if (sigma_fluid_.size() != beta_eps_fluid_.size() || sigma_fluid_.empty())
        throw std::invalid_argument("MofAtomSum: sigma and beta*eps must match, per species");

    // Resolve each atom's id to a type index ONCE.  An unresolved id is an
    // error: the prototype skipped such atoms silently, which changes the
    // potential everywhere and reports nothing.
    type_.resize(pos_.size());
    for (std::size_t a = 0; a < pos_.size(); ++a) {
        int found = -1;
        for (std::size_t t = 0; t < types_.size(); ++t)
            if (types_[t].id == type_id[a]) { found = static_cast<int>(t); break; }
        if (found < 0)
            throw std::runtime_error(
                "MofAtomSum: atom " + std::to_string(a) + " has type id "
                + std::to_string(type_id[a]) + ", which is not among the declared types");
        type_[a] = found;
    }

    const std::size_t ns = sigma_fluid_.size(), nt = types_.size();
    correction_.assign(ns, 0.0);

    // ── cutoff switched off: derive the radius from the tolerance ────────
    //
    // Beyond R the framework is uniform on the scale that matters, so the
    // neglected mean field is the analytic integral below.  Choosing R so that
    // THAT integral is itself at the tolerance makes the tolerance an upper
    // bound on the error even if the correction were not applied at all; since
    // it is applied, what survives is the framework's structure beyond R,
    // which decays faster.  The claim that this actually converges is not
    // asserted here -- test_mof gates it by refining the tolerance.
    auto mean_tail = [&](std::size_t i, double R) {
        double acc = 0.0;
        const double V = cell_.x * cell_.y * cell_.z;
        for (std::size_t t = 0; t < nt; ++t) {
            std::size_t n_of_type = 0;
            for (std::size_t a = 0; a < type_id.size(); ++a)
                if (type_id[a] == types_[t].id) ++n_of_type;
            if (n_of_type == 0) continue;
            const double nd = static_cast<double>(n_of_type) / V;
            const double sg = 0.5 * (sigma_fluid_[i] + types_[t].sigma);
            const double be = std::sqrt(beta_eps_fluid_[i] * types_[t].beta_eps);
            const double s3 = sg * sg * sg, s6 = s3 * s3, s12 = s6 * s6;
            const double R3 = R * R * R, R9 = R3 * R3 * R3;
            acc += nd * 16.0 * kPi * be * (s12 / (9.0 * R9) - s6 / (3.0 * R3));
        }
        return acc;
    };
    // The r^-6 coefficient alone: |mean_tail| -> C6/R^3 for large R, and it is
    // the r^-6 term that sets the range.  Taking mean_tail at R = 1 instead
    // would be dominated by the r^-12 term (sigma^12/9 ~ 4e+05 there) and give
    // the wrong sign entirely.
    auto tail_c6 = [&](std::size_t i) {
        double acc = 0.0;
        const double V = cell_.x * cell_.y * cell_.z;
        for (std::size_t t = 0; t < nt; ++t) {
            std::size_t n_of_type = 0;
            for (std::size_t a = 0; a < type_id.size(); ++a)
                if (type_id[a] == types_[t].id) ++n_of_type;
            if (n_of_type == 0) continue;
            const double nd = static_cast<double>(n_of_type) / V;
            const double sg = 0.5 * (sigma_fluid_[i] + types_[t].sigma);
            const double be = std::sqrt(beta_eps_fluid_[i] * types_[t].beta_eps);
            const double s3 = sg * sg * sg, s6 = s3 * s3;
            acc += nd * 16.0 * kPi * be * s6 / 3.0;
        }
        return acc;
    };
    if (corrected_) {
        tail = FrameworkTail::kPlain;   // the correction replaces the shift
        double R = 0.0;
        for (std::size_t i = 0; i < ns; ++i) {
            const double C6 = tail_c6(i);
            if (C6 > 0.0) R = std::max(R, std::cbrt(C6 / tolerance));
        }
        if (!(R > 0.0))
            throw std::invalid_argument(
                "MofAtomSum: the cutoff was switched off but the framework has no "
                "attractive interaction with any species, so no range can be derived");
        cutoff_ = R;
        for (std::size_t i = 0; i < ns; ++i) correction_[i] = mean_tail(i, cutoff_);
    }
    cutoff2_ = cutoff_ * cutoff_;

    // Lorentz-Berthelot, once per (species, type) rather than per (species,
    // atom): a framework has thousands of atoms and a handful of elements.
    s2_.resize(ns * nt);
    e4_.resize(ns * nt);
    shift_.resize(ns * nt);
    for (std::size_t i = 0; i < ns; ++i)
        for (std::size_t t = 0; t < nt; ++t) {
            const double s = 0.5 * (sigma_fluid_[i] + types_[t].sigma);
            const double e4 = 4.0 * std::sqrt(beta_eps_fluid_[i] * types_[t].beta_eps);
            const double x = std::pow(s / cutoff_, 6.0);
            s2_[slot(static_cast<int>(i), static_cast<int>(t))] = s * s;
            e4_[slot(static_cast<int>(i), static_cast<int>(t))] = e4;
            shift_[slot(static_cast<int>(i), static_cast<int>(t))] =
                tail == FrameworkTail::kShifted ? e4 * (x * x - x) : 0.0;
        }

    // Once |d| <= L/2, an image at d + nL is within the cutoff only if
    // nL - L/2 <= cutoff, i.e. n <= cutoff/L + 1/2.
    const double L[3] = {cell_.x, cell_.y, cell_.z};
    for (int d = 0; d < 3; ++d)
        shells_[d] = static_cast<int>(std::floor(cutoff_ / L[d] + 0.5));

    // A real-space sum of a 1/r^6 tail costs R^3, and R goes as tol^(-1/3), so
    // the cost goes as 1/tol.  That is not a defect to be tuned away -- it is
    // why Ewald/PME exists -- but it does mean a tolerance a few orders tighter
    // than useful turns into an unbounded wait rather than an answer.  Refuse,
    // and say which of the three ways out applies.
    const long images = (2L * shells_[0] + 1) * (2L * shells_[1] + 1)
                      * (2L * shells_[2] + 1);
    if (corrected_ && images > kMaxImageCells)
        throw std::invalid_argument(
            "MofAtomSum: a tolerance of " + std::to_string(tolerance)
            + " needs a radius of " + std::to_string(cutoff_)
            + " and " + std::to_string(images) + " periodic images per query, over "
            + std::to_string(pos_.size()) + " atoms. Real-space summation of a 1/r^6 "
              "tail costs 1/tolerance, so: ask for a looser tolerance (the measured "
              "accuracy is far better than the bound -- see the class note), give an "
              "explicit cutoff instead, or use a reciprocal-space method.");
}

double MofAtomSum::sigma_mix(int species, int t) const {
    return std::sqrt(s2_[slot(species, t)]);
}
double MofAtomSum::beta_eps_mix(int species, int t) const {
    return 0.25 * e4_[slot(species, t)];
}

double MofAtomSum::beta_v(int species, Vec3 r) const {
    if (species < 0 || species >= n_species())
        throw std::out_of_range("MofAtomSum::beta_v: species out of range");

    const double Lx = cell_.x, Ly = cell_.y, Lz = cell_.z;
    double acc = 0.0;

    for (std::size_t a = 0; a < pos_.size(); ++a) {
        const std::size_t sl = slot(species, type_[a]);
        const double sig2 = s2_[sl], e4 = e4_[sl], sh = shift_[sl];

        // Minimum image first, then whatever extra shells the cutoff needs.
        double dx = r.x - pos_[a].x;  dx -= Lx * std::round(dx / Lx);
        double dy = r.y - pos_[a].y;  dy -= Ly * std::round(dy / Ly);
        double dz = r.z - pos_[a].z;  dz -= Lz * std::round(dz / Lz);

        for (int ix = -shells_[0]; ix <= shells_[0]; ++ix) {
            const double X = dx + ix * Lx;
            if (X * X >= cutoff2_) continue;
            for (int iy = -shells_[1]; iy <= shells_[1]; ++iy) {
                const double Y = dy + iy * Ly;
                if (X * X + Y * Y >= cutoff2_) continue;
                for (int iz = -shells_[2]; iz <= shells_[2]; ++iz) {
                    const double Z = dz + iz * Lz;
                    const double d2 = X * X + Y * Y + Z * Z;
                    if (d2 >= cutoff2_) continue;

                    const double q = sig2 / d2;      // (sigma/d)^2; inf if d2 == 0
                    const double q3 = q * q * q;
                    if (!(q3 < kPow6Overflow))
                        return std::numeric_limits<double>::infinity();
                    acc += e4 * (q3 * q3 - q3) - sh;
                }
            }
        }
    }
    return acc + correction_[static_cast<std::size_t>(species)];
}

// ══════════════════════════════════════════════════════════════════════════
//  input.dat
// ══════════════════════════════════════════════════════════════════════════
namespace {

/// A line is DATA if, once any trailing comment is removed, it is non-empty
/// and every token parses completely as a number; anything else is one of the
/// format's text headers.  Every header starts with a letter and every data
/// line starts with a number, so this separates them without counting header
/// words -- which is what makes the reader survive a header gaining or losing
/// one.
///
/// COMMENTS.  Everything from the first '#' to the end of the line is dropped
/// first.  A whole-line comment therefore leaves nothing and is skipped, and a
/// TRAILING comment leaves a normal data line -- which is the case that
/// matters: without this, `1  2.462  62.4  # Zn` would fail to parse as
/// numbers, be classified as a header, and be silently DROPPED, shifting every
/// subsequent record by one.  Annotating the framework is exactly the sort of
/// thing a user does, so it had to be a supported thing rather than a trap.
/// The whitespace-separated tokens of a line, comment stripped the same way
/// numeric_line strips it -- so a header may carry a trailing comment too.
std::vector<std::string> tokens_of(const std::string& raw) {
    std::istringstream is(raw.substr(0, raw.find('#')));
    std::vector<std::string> t;
    std::string tok;
    while (is >> tok) t.push_back(tok);
    return t;
}

bool numeric_line(const std::string& raw, std::vector<double>& out) {
    const std::string line = raw.substr(0, raw.find('#'));
    std::istringstream is(line);
    out.clear();
    std::string tok;
    while (is >> tok) {
        try {
            std::size_t used = 0;
            const double v = std::stod(tok, &used);
            if (used != tok.size()) return false;
            out.push_back(v);
        } catch (...) {
            return false;
        }
    }
    return !out.empty();
}

int selector_integer(double value, const std::string& path, const std::string& field) {
    if (!std::isfinite(value) || std::trunc(value) != value
        || value < std::numeric_limits<int>::min()
        || value > std::numeric_limits<int>::max())
        throw std::runtime_error("read_mof_input: " + path + ": " + field
                                 + " must be a finite integer");
    return static_cast<int>(value);
}

class Reader {
public:
    Reader(std::ifstream& in, std::string path) : path_(std::move(path)) {
        std::string line;
        std::vector<std::string> pending;
        while (std::getline(in, line)) {
            ++lineno_;
            std::vector<double> v;
            if (numeric_line(line, v)) {
                rows_.push_back(std::move(v));
                where_.push_back(lineno_);
                // The NAMES that introduced this row, if any.  They used to be
                // discarded; the control block now reads them, so that adding a
                // field is not a fight over which field COUNT is still free.
                heads_.push_back(pending);
                pending.clear();
            } else {
                // Only a line that actually CARRIES names replaces the pending
                // header.  A blank line or a comment offers none, and letting it
                // clear the header would mean an explanatory comment placed
                // between a header and its values silently unnamed the block.
                std::vector<std::string> t = tokens_of(line);
                if (!t.empty()) pending = std::move(t);
            }
        }
    }

    /// The header tokens immediately above the next data row, empty if the file
    /// gave none.  Absent headers are legal -- the positional layouts remain
    /// readable -- so this reports rather than demands.
    const std::vector<std::string>& peek_header() const {
        static const std::vector<std::string> none;
        return at_ < heads_.size() ? heads_[at_] : none;
    }
    int peek_line() const {
        return at_ < where_.size() ? where_[at_] : -1;
    }

    bool more() const { return at_ < rows_.size(); }

    /// How many fields the next data row has, or -1 at end of file.  The one
    /// place the format is not purely positional: the optional cutoff block
    /// carries 3 fields where the `Kind_of_atoms` line that may follow it
    /// carries 1, so its presence is decided by a count that cannot collide.
    int peek_size() const {
        return at_ < rows_.size() ? static_cast<int>(rows_[at_].size()) : -1;
    }

    /// The next data row, required to have exactly `n` fields.
    const std::vector<double>& next(int n, const char* what) {
        if (at_ >= rows_.size())
            throw std::runtime_error("read_mof_input: " + path_
                                     + ": file ended while looking for " + what);
        const std::vector<double>& row = rows_[at_];
        if (static_cast<int>(row.size()) != n)
            throw std::runtime_error(
                "read_mof_input: " + path_ + ":" + std::to_string(where_[at_])
                + ": expected " + std::to_string(n) + " fields for " + what
                + ", found " + std::to_string(row.size()));
        ++at_;
        return row;
    }

private:
    std::string path_;
    std::vector<std::vector<double>> rows_;
    std::vector<std::vector<std::string>> heads_;
    std::vector<int> where_;
    std::size_t at_ = 0;
    int lineno_ = 0;
};

}  // namespace

// ══════════════════════════════════════════════════════════════════════════
//  Reading it: two halves, and either one or two files
//
//  The single-file format already has a seam -- everything up to and including
//  the optional cutoff block is grid/fluid/model, everything after it is the
//  framework -- and the two-file form cuts exactly there.  So there is one
//  reader with two halves rather than two formats, and a half is not allowed to
//  drift from its counterpart because there is only one copy of each.
// ══════════════════════════════════════════════════════════════════════════
namespace {

/// The fluid half: grid, fluid, model, and the framework's two cutoffs -- which
/// the format packs on this side, because they are per-RUN knobs (how far this
/// run sums the framework) rather than descriptions of the solid.
///
/// Returns true if the prototype's combined 5-field control line was used, in
/// which case it has already supplied Read_Vext and the framework half must not
/// look for one.
bool read_fluid_half(Reader& r, const std::string& path, MofInput& out) {
    {
        const auto& v = r.next(3, "Nmaxx Nmaxy Nmaxz");
        for (int d = 0; d < 3; ++d)
            out.grid.nmax[d] = selector_integer(v[static_cast<std::size_t>(d)], path, "Nmax");
    }
    {
        const auto& v = r.next(4, "Lxa Lyb Lzc dL");
        out.grid.cell = Vec3{v[0], v[1], v[2]};
        out.grid.spacing = v[3];
    }
    {
        const auto& v = r.next(3, "Alpha Beta Gamma");
        out.grid.angles = Vec3{v[0], v[1], v[2]};
    }
    {
        const auto& v = r.next(4, "Temperature Kapa Delta_Max Torr");
        out.fluid.temperature = v[0];   // Kapa, Delta_Max and Torr belong to the
                                        // prototype's solver, not to the potential
    }
    if (!std::isfinite(out.fluid.temperature) || !(out.fluid.temperature > 0.0))
        throw std::runtime_error("read_mof_input: " + path + ": temperature must be finite and > 0");

    const int k_gas = selector_integer(r.next(1, "Kind_of_gas")[0], path, "Kind_of_gas");
    if (k_gas <= 0)
        throw std::runtime_error("read_mof_input: " + path + ": Kind_of_gas must be >= 1");
    for (int i = 0; i < k_gas; ++i) {
        const auto& v = r.next(4, "Name Epsilon Sigma Bulk_Density");
        out.fluid.epsilon_K.push_back(v[1]);
        out.fluid.sigma.push_back(v[2]);
        out.fluid.rho_bulk.push_back(v[3]);
    }

    // Special_case overrides GAS-GAS pairs.  Kept rather than dropped or
    // refused: they do not enter the framework potential at all (that mixes
    // framework against gas), but they are a real part of the state the file
    // describes and an application driving a BulkModel needs them.
    const int special = selector_integer(r.next(1, "Special_case")[0], path, "Special_case");
    if (special < 0) throw std::runtime_error("read_mof_input: " + path + ": Special_case must be >= 0");
    for (int q = 0; q < special; ++q) {
        // 3 or 4 fields: the Sigma column may be omitted, because it is the one
        // thing an FMSA-family model cannot honour.  See GasPairOverride.
        const int w = r.peek_size();
        if (w != 3 && w != 4)
            throw std::runtime_error(
                "read_mof_input: " + path + ": a Special_case line must have 3 fields "
                "(Id1 Id2 Epsilon) or 4 (Id1 Id2 Epsilon Sigma), not "
                + std::to_string(w));
        const auto& v = r.next(w, w == 4 ? "Id1 Id2 Epsilon Sigma" : "Id1 Id2 Epsilon");
        GasPairOverride o;
        o.i = selector_integer(v[0], path, "Special_case Id1");
        o.j = selector_integer(v[1], path, "Special_case Id2");
        o.epsilon_K = v[2];
        if (!std::isfinite(o.epsilon_K))
            throw std::runtime_error("read_mof_input: " + path
                                     + ": Special_case energy must be finite");
        o.has_sigma = (w == 4);
        if (o.has_sigma) o.sigma = v[3];

        const std::size_t oi = static_cast<std::size_t>(o.i),
                          oj = static_cast<std::size_t>(o.j);
        if (o.i < 0 || o.j < 0 || oi >= out.fluid.sigma.size()
                               || oj >= out.fluid.sigma.size())
            throw std::runtime_error(
                "read_mof_input: " + path + ": Special_case names species "
                + std::to_string(o.i) + " and " + std::to_string(o.j)
                + ", but only " + std::to_string(out.fluid.sigma.size())
                + " are declared");

        // A cross-pair sigma is not a parameter these models have.  Refusing is
        // the only honest option: accepting it and mixing additively anyway
        // would solve a different system than the file describes, and say
        // nothing.
        if (o.has_sigma) {
            const double additive = 0.5 * (out.fluid.sigma[oi] + out.fluid.sigma[oj]);
            if (!std::isfinite(o.sigma) || !(o.sigma > 0.0)
                || std::fabs(o.sigma - additive) > 1e-9 * additive)
                throw std::runtime_error(
                    "read_mof_input: " + path + ": Special_case gives sigma = "
                    + std::to_string(o.sigma) + " for the pair ("
                    + std::to_string(o.i) + "," + std::to_string(o.j)
                    + "), but the additive value is " + std::to_string(additive)
                    + ". FMSA's analytic solution is built on additive hard cores -- "
                      "radii(i,j) = (sigma_i + sigma_j)/2 -- so a non-additive core is "
                      "a different problem, not a different parameter. Omit the Sigma "
                      "column (3 fields is legal) or give the additive value; epsilon "
                      "alone is freely overridable.");
        }
        out.fluid.pair_override.push_back(o);
    }

    // ── the control fields, in either of three layouts ───────────────────
    //
    // The prototype packs five unrelated things onto one line:
    //
    //     Read_Vext  EOS  Cutoff  Diff_EOS  N3_cutoff
    //
    // The split layout puts each with what it belongs to -- EOS/Diff_EOS with
    // the model, Cutoff/N3_cutoff with the other cutoffs, Read_Vext with the
    // framework it would replace.
    //
    // A control field is recognised by NAME, so the blocks may be split and
    // ordered however the file finds clearest.  That freedom is the point of
    // reading names at all: the hard-sphere pair and the tail's three axes are
    // different subjects and no longer have to share a line.
    //
    // A header token wrapped in [brackets] names a field that is AVAILABLE here
    // but not supplied on this line -- the convention this format already uses
    // for `Id1 Id2 Epsilon(K) [Sigma(A)]`.  It documents the slot without
    // filling it, so the values line stays shorter than the header.
    const auto bracketed = [](const std::string& n) {
        return !n.empty() && n.front() == '[';
    };
    const auto is_control_name = [](const std::string& n) {
        // ⚠ THIS LIST IS WHAT MAKES A HEADER A CONTROL BLOCK AT ALL, and it is separate from the
        //   else-if chain that reads the values.  Adding a field to only one of the two leaves it
        //   parsed-but-unrecognised: the block is not claimed, the next reader sees the values line
        //   and reports a field-count mismatch several lines away from the real cause.  That is
        //   exactly what happened on the first migrated file, which is why `Tail_average` stays
        //   here -- it must be RECOGNISED in order to be refused with a message that helps.
        return n == "EOS" || n == "EOS_route" || n == "HS_functional"
            || n == "HS_form" || n == "DCF_model" || n == "Tail_average"
            || n == "Weight_shape" || n == "Weight_radius" || n == "Weight_coefficients"
            || n == "Bulk_model" || n == "Closure";
    };
    // NAME first, count second.  A named block can be any width, so a 5-field
    // one would otherwise be captured by the prototype's 5-field layout -- which
    // is exactly the collision that made names necessary in the first place.
    // The two are told apart by what they call their first field.
    const bool named_control = !r.peek_header().empty()
                            && is_control_name(r.peek_header()[0])
                            && !bracketed(r.peek_header()[0]);
    if (!named_control && (r.peek_size() == 4 || r.peek_size() == 5)
        && !r.peek_header().empty()) {
        const std::string& first = r.peek_header()[0];
        // Id1 can be the unconsumed override header when Special_case is zero;
        // Read_Vext names the prototype's combined positional control line.
        if (first != "Id1" && first != "Read_Vext")
            throw std::runtime_error("read_mof_input: " + path
                + ": unknown control field " + first);
    }
    const bool legacy_control = !named_control && (r.peek_size() == 5);
    if (legacy_control) {
        const auto& v = r.next(5, "Read_Vext EOS Cutoff Diff_EOS N3_cutoff");
        out.framework.read_vext = selector_integer(v[0], path, "Read_Vext");
        selector_integer(v[1], path, "EOS");
        out.framework.cutoff = v[2];
        // `deos`, which IS live in the prototype
        out.model.hs_functional = selector_integer(v[3], path, "Diff_EOS");
        // The legacy EOS field is read and DISCARDED, which is precisely what
        // the prototype does with it: declared, read at line 1405, used
        // nowhere.  Honouring it would invent a demand the file never made --
        // a prototype file saying "1" did not get MBWR, it got FMSA like every
        // other run.  The default stands instead.
        r.next(3, "Mass Ds_Knudsen MFV_parameter");
    } else if (named_control) {
        // ── read BY NAME ────────────────────────────────────────────────
        //
        // The header line was always in the file; it was thrown away and used
        // only to label error messages.  Reading it is what lets a selector be
        // added without a fight over which field COUNT is still free -- 2, 3, 4
        // and 5 were all taken, and the next axis had nowhere to go.
        //
        // Consequences, all wanted: a field left out of the header IS omitted
        // (no placeholder to write); a name the engine does not know is an ERROR
        // rather than a value silently landing in the wrong slot, which is what
        // a positional format does with a typo; and the fields may be SPLIT
        // across as many lines as the file likes, in any order.
        // Every control field is OPTIONAL, and they are optional the same way:
        // a name that appears is read, a name that does not leaves the field at
        // its documented default.  EOS, HS_functional, HS_form and DCF_model
        // used to be required while EOS_route, Tail_average and Bulk_model were
        // not, which meant "omit it" had two meanings depending on which field
        // you were omitting.
        //
        // Nothing is lost by dropping the requirement.  A misspelled name is
        // still an error -- the unknown-name check below is what catches a typo
        // -- so the requirement was never protecting against the realistic
        // mistake.  What it protected against was silence, and `mof` now prints
        // the resolved mount, rung, flavour and form on every run, which is the
        // same protection without making short files illegal.
        bool radius_named = false, coefficients_named = false;
        while (!r.peek_header().empty() && is_control_name(r.peek_header()[0])) {
            std::vector<std::string> names;
            for (const std::string& n : r.peek_header())
                if (!bracketed(n)) names.push_back(n);
            const std::vector<double> vals = r.next(static_cast<int>(names.size()),
                                                    "a control block");
            for (std::size_t q = 0; q < names.size(); ++q) {
                const std::string& nm = names[q];
                const int v = nm == "Weight_radius" ? 0
                    : selector_integer(vals[q], path, nm);
                if      (nm == "EOS")           { out.model.eos = v; }
                else if (nm == "EOS_route")     { out.model.eos_route = v; }
                else if (nm == "HS_functional") { out.model.hs_functional = v; }
                else if (nm == "HS_form")       { out.model.hs_form = v; }
                else if (nm == "DCF_model")     { out.model.dcf_model = v; }
                // ⚠ API CHANGE.  `Tail_average` is GONE and is caught below with a message
                //   naming what replaced it, rather than left to the generic unknown-name error.
                //   A stale file must not merely fail; it must say what to write instead.
                else if (nm == "Weight_shape") {
                    switch (v) {
                        case 0: out.model.weight.shape = WeightSpec::Shape::kPotential;     break;
                        case 1: out.model.weight.shape = WeightSpec::Shape::kDelta;         break;
                        case 2: out.model.weight.shape = WeightSpec::Shape::kSphere;        break;
                        case 3: out.model.weight.shape = WeightSpec::Shape::kStretchedExp;  break;
                        case 4: out.model.weight.shape = WeightSpec::Shape::kPacking;       break;
                        default:
                            throw std::runtime_error(
                                "read_mof_input: " + path + ": Weight_shape = "
                                + std::to_string(v) + " names no shape (0 = the potential's own "
                                  "weight, 1 = delta, 2 = sphere, 3 = stretched exponential, "
                                  "4 = Tarazona's packing expansion).");
                    }
                    out.model.weight.specified = true;
                }
                else if (nm == "Weight_radius") {
                    // A parameter OF the sphere.  It is read whatever the shape, and then
                    // refused below if the shape has no radius -- saying so is the point.
                    out.model.weight.sphere_radius_scale = vals[q];
                    out.model.weight.specified = true;
                    radius_named = true;
                }
                else if (nm == "Weight_coefficients") {
                    if (v != 0 && v != 1)
                        throw std::runtime_error("read_mof_input: " + path
                            + ": Weight_coefficients must be 0 (published) or 1 (FMSA)");
                    out.model.weight.coefficients = (v == 1)
                        ? WeightSpec::Coefficients::kFmsaExact
                        : WeightSpec::Coefficients::kPublished;
                    out.model.weight.specified = true;
                    coefficients_named = true;
                }
                // ⚠ -1 IS LISTED FIRST because it is the value a migrating reader is most
                //    likely to be holding and the one the old table never spelled out: it was
                //    the "unspecified" SENTINEL, the value written precisely to mean "leave my
                //    file alone".  A migration message that enumerates 0..6 and "an omitted
                //    line" gives that reader nothing, which is the worst case to leave silent.
                //
                //    That -1 maps to the same place as an omitted line is CHECKED, not assumed:
                //    the pre-split `ModelSpec::tail_weight()` (8d912d9^, config.hpp:434) falls
                //    through to `return TailWeight::kSphere` for -1, and its own comment says
                //    "Unspecified (-1) gives kSphere, which is what those rungs have always
                //    used".  The doc-comment's phrase "each cell's own historical default"
                //    describes why the sentinel EXISTED, not a per-rung resolution -- the
                //    resolved weight was one value for every rung, and inert on the four where
                //    Functional never consults it.  So deleting the line cannot silently change
                //    the functional, which is the thing worth being sure of before saying so.
                //
                //    ⚠ ONE TRAP for anyone re-checking that in the old source: the fall-through
                //    returns kSphere for -1, 0 AND 2, while the table below sends 0 to
                //    Weight_shape 0 and 2 to Weight_shape 2.  Not a contradiction -- 0 only
                //    reaches rungs where the weight IS the rung (the mean field), so
                //    `tail_weight()`'s answer is never read there and `tail_treatment()` had
                //    already refused 0 anywhere else.  But the fall-through is what a reader
                //    meets first, so the mapping looks wrong before it looks right.
                else if (nm == "Tail_average")
                    throw std::runtime_error(
                        "read_mof_input: " + path + ": `Tail_average` no longer exists. It "
                        "encoded the weight's SHAPE, its DENSITY DEPENDENCE and its COEFFICIENT "
                        "SOURCE in one integer; those are now separate fields. Write instead: "
                        "-1 (the `unspecified` sentinel), 2, or an omitted line -> "
                        "Weight_shape 2 with Weight_radius 0.5; 0 -> Weight_shape 0; "
                        "1 -> Weight_shape 1; 3 -> Weight_shape 2 with "
                        "Weight_radius 1.0; 4 -> Weight_shape 4; 5 -> Weight_shape 4 with "
                        "Weight_coefficients 1; 6 -> Weight_shape 3 (sigma and p come from the "
                        "command line). The numbers each of those produces are unchanged -- see "
                        "cDFT_engine/WEIGHTSPEC.md for the measurements.");
                else if (nm == "Bulk_model")    { out.model.bulk_model = v; }
                else if (nm == "Closure")       { out.model.oz_closure = v; }
                else
                    throw std::runtime_error(
                        "read_mof_input: " + path + ": a control block names a field \""
                        + nm + "\" that this engine does not know. Known: EOS, "
                          "EOS_route, HS_functional, HS_form, DCF_model, Weight_shape, "
                          "Weight_radius, Weight_coefficients, Bulk_model, Closure. "
                          "A name is read rather than a position, so a misspelling is "
                          "caught here instead of putting the value in the wrong slot.");
            }
        }
        if (radius_named && (!std::isfinite(out.model.weight.sphere_radius_scale)
                             || !(out.model.weight.sphere_radius_scale > 0.0)
                             || out.model.weight.shape != WeightSpec::Shape::kSphere))
            throw std::runtime_error("read_mof_input: " + path
                + ": Weight_radius needs a positive finite radius and Weight_shape 2 (sphere)");
        if (coefficients_named && out.model.weight.shape != WeightSpec::Shape::kPacking)
            throw std::runtime_error("read_mof_input: " + path
                + ": Weight_coefficients needs Weight_shape 4 (packing)");
        r.next(3, "Mass Ds_Knudsen MFV_parameter");
        const auto& v = r.next(2, "Cutoff N3_cutoff");
        out.framework.cutoff = v[0];   // N3_cutoff is the prototype's packing guard
    } else if (r.peek_size() == 4) {
        // Headerless fallback: the positional layout this format had before the
        // block was named.  Kept because a header was never REQUIRED -- it was
        // discarded -- so a file that omitted it was legal and still is.
        const auto& e = r.next(4, "EOS HS_functional HS_form DCF_model");
        out.model.eos = selector_integer(e[0], path, "EOS");
        out.model.hs_functional = selector_integer(e[1], path, "HS_functional");
        out.model.hs_form = selector_integer(e[2], path, "HS_form");
        out.model.dcf_model = selector_integer(e[3], path, "DCF_model");
        if (r.peek_size() == 1)
            // ⚠ This trailing bare number WAS `Tail_average`, read by POSITION.  One number can
            //   no longer say which of the weight's axes it sets, and guessing would put a value
            //   in a slot the file never named -- the exact failure this format's named blocks
            //   exist to prevent.  Refused, with the spelling that replaces it.
            throw std::runtime_error(
                "read_mof_input: " + path + ": a bare trailing number after "
                "\"EOS HS_functional HS_form DCF_model\" used to be `Tail_average`, which no "
                "longer exists: one integer cannot say which of the weight's axes it sets. Use a "
                "NAMED control block instead -- Weight_shape, and Weight_radius or "
                "Weight_coefficients where the shape has them. See cDFT_engine/WEIGHTSPEC.md for "
                "the old-to-new table.");
        r.next(3, "Mass Ds_Knudsen MFV_parameter");
        const auto& v = r.next(2, "Cutoff N3_cutoff");
        out.framework.cutoff = v[0];
    } else if (r.peek_size() == 3) {
        // NO control block at all -- every selector takes its default.
        //
        // Recognised the way this format recognises everything else, by field
        // count: the `Mass Ds_Knudsen MFV_parameter` line that follows the
        // block has 3 fields, and no control layout has 3.  It is the end of
        // "every control field is optional": having made each one omittable it
        // would be strange for omitting ALL of them to be the one illegal case.
        r.next(3, "Mass Ds_Knudsen MFV_parameter");
        const auto& v = r.next(2, "Cutoff N3_cutoff");
        out.framework.cutoff = v[0];
    } else {
        throw std::runtime_error(
            "read_mof_input: " + path + ": after Special_case, expected a control "
            "block (named, or the 4-field positional form, or the prototype's "
            "5-field combined line), or no control block at all -- in which case "
            "the next data line is the 3-field Mass one. This line has "
            + std::to_string(r.peek_size()) + " fields, which is none of those.");
    }
    // 0 is legal and MEANINGFUL: it switches the cutoff off in favour of a
    // tolerance (see MofAtomSum).  Negative is not.
    if (out.framework.cutoff < 0.0)
        throw std::runtime_error("read_mof_input: " + path
                                 + ": Cutoff must be > 0, or 0 to switch it off");

    // ── the optional cutoff block: the last line of the fluid half ───────
    //
    // It carries the quantities the prototype's format has no place for,
    // because that format only ever had one field called `Cutoff`.  Absent, the
    // defaults stand and the file behaves exactly as the prototype's -- which is
    // what keeps the shipped input.dat working unchanged.  Nothing here overlaps
    // the legacy fields, so there is no rule about which wins.
    //
    // Presence is decided by the FIELD COUNT, the one non-positional step in
    // this reader: the block has 3 fields, the `Read_Vext` or `Kind_of_atoms`
    // line that otherwise follows has 1, and no third possibility is accepted.
    // In the two-file form the fluid file simply ENDS here instead, which is
    // the third accepted possibility and the reason `more()` is checked first.
    if (r.peek_size() == 3) {
        const auto& v = r.next(3, "Fluid_fluid_cutoff Vext_exclusion "
                                  "Framework_tolerance");
        out.fluid.cutoff = v[0];
        out.model.beta_v_cut = v[1];
        out.framework.tolerance = v[2];
        if (out.fluid.cutoff < 0.0)
            throw std::runtime_error("read_mof_input: " + path
                + ": Fluid_fluid_cutoff must be > 0, or 0 to leave it unspecified");
        if (!(out.model.beta_v_cut > 0.0))
            throw std::runtime_error("read_mof_input: " + path
                + ": Vext_exclusion must be > 0 (it is a beta V threshold)");
        if (out.framework.cutoff == 0.0 && !(out.framework.tolerance > 0.0))
            throw std::runtime_error("read_mof_input: " + path
                + ": Cutoff is 0, so Framework_tolerance must be > 0 -- it is what "
                  "replaces it");
    } else if (r.more() && r.peek_size() != 1) {
        throw std::runtime_error(
            "read_mof_input: " + path + ": expected either the optional cutoff block "
            "(3 fields: Fluid_fluid_cutoff, Vext_exclusion, Framework_tolerance) or a "
            "1-field line, but the next data line has "
            + std::to_string(r.peek_size()) + ".");
    }
    return legacy_control;
}

/// The framework half: Read_Vext, the atom types, and the atom list.
///
/// `temperature` turns the file's Epsilon column into beta*epsilon and is the
/// ONLY thing this half needs from the other one -- which is why the two-file
/// reader takes it from the fluid file rather than from an argument.
///
/// `has_read_vext` is false when the prototype's combined control line already
/// supplied it on the fluid side; there is then no Read_Vext line here.
void read_framework_half(Reader& r, const std::string& path,
                         FrameworkSpec& fw, double temperature,
                         bool has_read_vext) {
    // Read_Vext sits here in the split layout -- with the framework it would
    // replace -- and was field 0 of the combined line in the prototype's.
    if (has_read_vext) fw.read_vext = selector_integer(r.next(1, "Read_Vext")[0], path, "Read_Vext");

    const int k_atom = selector_integer(r.next(1, "Kind_of_atoms")[0], path, "Kind_of_atoms");
    if (k_atom <= 0)
        throw std::runtime_error("read_mof_input: " + path + ": Kind_of_atoms must be >= 1");
    for (int i = 0; i < k_atom; ++i) {
        const auto& v = r.next(3, "ID diameter Epsilon");
        MofAtomType t;
        t.id = selector_integer(v[0], path, "framework type ID");
        t.sigma = v[1];           // see the note on MofAtomType::sigma
        t.beta_eps = v[2] / temperature;
        fw.types.push_back(t);
    }

    const int n_atom = selector_integer(r.next(3, "Number_of_atoms Mass_MOF Mass_Gas")[0], path, "Number_of_atoms");
    if (n_atom <= 0)
        throw std::runtime_error("read_mof_input: " + path + ": Number_of_atoms must be >= 1");

    // The atom block comes in two widths, told apart by field count and then
    // required to be uniform within the file:
    //
    //   4 -- TypeID x y z         the prototype's, whose single `ID` column is
    //                             really the type reference, not a serial
    //   5 -- ID TypeID x y z      a serial number as well
    //
    // The serial is redundant, and that is the point of carrying it: when a
    // framework is hand-edited, the realistic mistake is a duplicated or lost
    // line among hundreds, which nothing else in the format would notice.
    const int width = r.peek_size();
    if (width != 4 && width != 5)
        throw std::runtime_error(
            "read_mof_input: " + path + ": an atom line must have 4 fields "
            "(TypeID x y z) or 5 (ID TypeID x y z), not " + std::to_string(width));
    const int tcol = (width == 5) ? 1 : 0;
    std::vector<int> seen_serial;
    for (int i = 0; i < n_atom; ++i) {
        if (r.peek_size() != width)
            throw std::runtime_error(
                "read_mof_input: " + path + ": atom " + std::to_string(i + 1)
                + " has " + std::to_string(r.peek_size()) + " fields where the block "
                  "started with " + std::to_string(width)
                + ". A file must use one atom-line width throughout.");
        const auto& v = r.next(width, width == 5 ? "ID TypeID x y z" : "TypeID x y z");
        if (width == 5) seen_serial.push_back(selector_integer(v[0], path, "atom serial ID"));
        fw.atom_type_id.push_back(selector_integer(v[static_cast<std::size_t>(tcol)], path, "atom type ID"));
        const std::size_t x0 = static_cast<std::size_t>(tcol) + 1;
        fw.atom_position.push_back(Vec3{v[x0], v[x0 + 1], v[x0 + 2]});
    }
    if (width == 5) {
        fw.atom_serial = seen_serial;
        std::vector<int> sorted = seen_serial;
        std::sort(sorted.begin(), sorted.end());
        const auto dup = std::adjacent_find(sorted.begin(), sorted.end());
        if (dup != sorted.end())
            throw std::runtime_error(
                "read_mof_input: " + path + ": atom ID " + std::to_string(*dup)
                + " appears more than once. The serial column exists to catch exactly "
                  "this -- a duplicated line while hand-editing.");
    }
}

/// Wrap the atom list into the cell, as the prototype does.  The image sum is
/// exact either way -- `MofAtomSum` applies the minimum image regardless -- but
/// a wrapped list is what a reader expects to see.
///
/// It is a separate step because the cell belongs to the GRID layer: a
/// framework file names no box, so `read_framework` cannot do this and does not
/// pretend to.
void wrap_into_cell(FrameworkSpec& fw, Vec3 cell) {
    for (Vec3& p : fw.atom_position) {
        p.x = std::fmod(std::fmod(p.x, cell.x) + cell.x, cell.x);
        p.y = std::fmod(std::fmod(p.y, cell.y) + cell.y, cell.y);
        p.z = std::fmod(std::fmod(p.z, cell.z) + cell.z, cell.z);
    }
}

void refuse_trailing_data(const Reader& r, const std::string& path, bool two_file) {
    if (!r.more()) return;
    throw std::runtime_error(
        "read_mof_input: " + path + ": unexpected extra data after the atom "
        "positions. The framework is the last section; a stray numeric line "
        "usually means a header was written as bare numbers -- or that the "
        "optional cutoff block was put at the END of the file, where it used to "
        "go. It now sits BEFORE Read_Vext, so that everything about the fluid "
        "comes before everything about the framework."
        + std::string(two_file ? "" :
              " If this file was meant to be the FLUID half of a two-file pair, "
              "it should stop after the optional cutoff block and the framework "
              "should go in its own file."));
}

}  // namespace

MofInput read_mof_input(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("read_mof_input: cannot open " + path);
    Reader r(in, path);
    MofInput out;
    const bool legacy_control = read_fluid_half(r, path, out);
    read_framework_half(r, path, out.framework, out.fluid.temperature, !legacy_control);
    wrap_into_cell(out.framework, out.grid.cell);
    refuse_trailing_data(r, path, false);
    return out;
}

MofInput read_mof_input(const std::string& fluid_path,
                        const std::string& framework_path) {
    MofInput out;
    bool legacy_control = false;
    {
        std::ifstream in(fluid_path);
        if (!in)
            throw std::runtime_error("read_mof_input: cannot open " + fluid_path);
        Reader r(in, fluid_path);
        legacy_control = read_fluid_half(r, fluid_path, out);
        // The fluid file must stop at the seam.  Reading on would work -- the
        // halves are sequential -- but it would mean a file that quietly ignored
        // its framework argument, which is the failure mode this form exists to
        // remove.
        if (r.more())
            throw std::runtime_error(
                "read_mof_input: " + fluid_path + ": this is the FLUID half of a "
                "two-file pair, so it must end after the optional cutoff block. It "
                "has more data at line " + std::to_string(r.peek_line())
                + " -- most likely the framework, which now belongs in "
                + framework_path + ".");
    }
    {
        std::ifstream in(framework_path);
        if (!in)
            throw std::runtime_error("read_mof_input: cannot open " + framework_path);
        Reader r(in, framework_path);
        read_framework_half(r, framework_path, out.framework, out.fluid.temperature,
                            !legacy_control);
        refuse_trailing_data(r, framework_path, true);
    }
    wrap_into_cell(out.framework, out.grid.cell);
    return out;
}

FrameworkSpec read_framework(const std::string& path, double temperature) {
    if (!std::isfinite(temperature) || !(temperature > 0.0))
        throw std::runtime_error(
            "read_framework: temperature must be finite and > 0 -- it is what turns the file's "
            "Epsilon column into beta*epsilon.");
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("read_framework: cannot open " + path);
    Reader r(in, path);
    FrameworkSpec fw;
    read_framework_half(r, path, fw, temperature, true);
    refuse_trailing_data(r, path, true);
    // `cutoff` and `tolerance` keep their defaults: they are per-run knobs that
    // the format keeps on the fluid side, and a framework file names neither.
    // The atom list is NOT wrapped, because wrapping needs a cell and this file
    // has none -- see wrap_into_cell.
    return fw;
}

namespace {
/// A cell centre is produced by `Geometry::position(k)`, a deterministic
/// expression on the grid's own members, so the same k on the same grid gives
/// BIT-identical doubles every time -- and -ffp-contract=off (see CMakeLists)
/// keeps it that way.  So the table can be keyed on the exact bits rather than
/// on a tolerance, which is both faster and stricter: a point that did not come
/// from this grid does not accidentally match a nearby one.
///
/// ⚠ The KEY is the three bit patterns themselves; the mix below is only the
/// bucket hash.  It used to be the key, and it is not injective: build_index
/// read its collisions as "two cells have the same centre" and refused ordinary
/// grids (138, 144, 152, 162, 168, 188 per side at a 30 A box), and beta_v
/// could have returned another cell's value for an off-grid point.  Gated by
/// test_mof M-5e.
TabulatedExternal::PointBits point_bits(const Vec3& p) {
    TabulatedExternal::PointBits b;
    std::memcpy(&b.x, &p.x, sizeof b.x);
    std::memcpy(&b.y, &p.y, sizeof b.y);
    std::memcpy(&b.z, &p.z, sizeof b.z);
    return b;
}
}  // namespace

std::size_t TabulatedExternal::PointBitsHash::operator()(const PointBits& p) const {
    std::uint64_t h = p.x;
    h ^= p.y + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= p.z + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return static_cast<std::size_t>(h);
}

void TabulatedExternal::build_index() {
    const int nc = grid_->n();
    index_.clear();
    index_.reserve(static_cast<std::size_t>(nc) * 2);
    for (int k = 0; k < nc; ++k) index_.emplace(point_bits(grid_->position(k)), k);
    if (static_cast<int>(index_.size()) != nc)
        throw std::runtime_error(
            "TabulatedExternal: two cells of this Geometry have the same centre -- "
            "the table cannot be keyed on position");
}

TabulatedExternal::TabulatedExternal(const Geometry& grid, const ExternalPotential& v,
                                     int n_species, std::uint64_t source_digest)
    : grid_(&grid), ns_(n_species), source_(source_digest) {
    if (n_species <= 0)
        throw std::invalid_argument("TabulatedExternal: n_species must be >= 1");
    const auto t0 = std::chrono::steady_clock::now();
    const int nc = grid.n();
    value_.resize(static_cast<std::size_t>(nc) * static_cast<std::size_t>(ns_));
    for (int k = 0; k < nc; ++k) {
        const Vec3 p = grid.position(k);
        for (int i = 0; i < ns_; ++i)
            value_[static_cast<std::size_t>(i) * nc + k] = v.beta_v(i, p);
    }
    build_index();
    build_seconds_ = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
}

std::uint64_t MofAtomSum::digest() const {
    // The closed list of members `beta_v` reads.  Kept in the order the body
    // touches them, so the two can be checked against each other by eye.
    // Domain and dimensions delimit the variable-length state arrays below.
    // Without them, different atom/type counts can produce identical bytes.
    constexpr char domain[] = "cdft::MofAtomSum/v2";
    std::uint64_t h = fnv1a(domain, sizeof domain);
    const std::uint64_t counts[] = {static_cast<std::uint64_t>(sigma_fluid_.size()),
                                   static_cast<std::uint64_t>(types_.size()),
                                   static_cast<std::uint64_t>(pos_.size())};
    h = fnv1a(counts, sizeof counts, h);
    h = fnv1a_of(cell_.x, h);
    h = fnv1a_of(cell_.y, h);
    h = fnv1a_of(cell_.z, h);
    h = fnv1a_of(cutoff_, h);
    h = fnv1a_of(cutoff2_, h);
    h = fnv1a_of(corrected_, h);
    for (int a = 0; a < 3; ++a) h = fnv1a_of(shells_[a], h);
    for (const Vec3& p : pos_) {
        h = fnv1a_of(p.x, h);
        h = fnv1a_of(p.y, h);
        h = fnv1a_of(p.z, h);
    }
    h = fnv1a(type_.data(), type_.size() * sizeof(int), h);
    h = fnv1a(s2_.data(),    s2_.size()    * sizeof(double), h);
    h = fnv1a(e4_.data(),    e4_.size()    * sizeof(double), h);
    h = fnv1a(shift_.data(), shift_.size() * sizeof(double), h);
    h = fnv1a(correction_.data(), correction_.size() * sizeof(double), h);
    // 0 is the "unidentified" sentinel in the file format, so it must not be a
    // reachable digest.  One value out of 2^64 maps to 1 instead.
    return h ? h : 1ULL;
}

double TabulatedExternal::beta_v(int species, Vec3 r) const {
    if (species < 0 || species >= ns_)
        throw std::out_of_range("TabulatedExternal::beta_v: species out of range");
    const auto it = index_.find(point_bits(r));
    if (it == index_.end())
        throw std::out_of_range(
            "TabulatedExternal: asked for a point that is not one of the grid points "
            "the table was built on. This is a cache, not an interpolator -- build it "
            "on the same Geometry the Functional uses.");
    return value_[static_cast<std::size_t>(species) * grid_->n() + it->second];
}

CellBoltzmannAverage::CellBoltzmannAverage(const ExternalPotential& v, Vec3 spacing, int sub)
    : v_(v), h_(spacing), sub_(sub) {
    if (sub < 1)
        throw std::invalid_argument("CellBoltzmannAverage: sub must be >= 1, got "
                                    + std::to_string(sub));
    if (!(spacing.x > 0.0) || !(spacing.y > 0.0) || !(spacing.z > 0.0))
        throw std::invalid_argument("CellBoltzmannAverage: every spacing must be > 0");
}

double CellBoltzmannAverage::beta_v(int species, Vec3 r) const {
    if (sub_ == 1) return v_.beta_v(species, r);
    const int S = sub_;
    // Two passes over the sub-points rather than an online log-sum-exp: the
    // values are cheap to keep (S^3 of them) and the reference is then the
    // true minimum, so every exponent is <= 0 and the sum is in [1, S^3].
    std::vector<double> v(static_cast<std::size_t>(S) * S * S);
    double vmin = std::numeric_limits<double>::infinity();
    std::size_t j = 0;
    for (int a = 0; a < S; ++a)
        for (int b = 0; b < S; ++b)
            for (int c = 0; c < S; ++c, ++j) {
                const Vec3 p{r.x + ((a + 0.5) / S - 0.5) * h_.x,
                             r.y + ((b + 0.5) / S - 0.5) * h_.y,
                             r.z + ((c + 0.5) / S - 0.5) * h_.z};
                v[j] = v_.beta_v(species, p);
                vmin = std::min(vmin, v[j]);
            }
    if (!std::isfinite(vmin)) return std::numeric_limits<double>::infinity();
    double acc = 0.0;
    for (const double x : v) acc += std::exp(vmin - x);   // exp(-inf) = 0
    return vmin - std::log(acc / static_cast<double>(v.size()));
}

std::uint64_t CellBoltzmannAverage::digest(std::uint64_t source_digest) const {
    if (sub_ == 1) return source_digest;     // the identical field, so the same key
    std::uint64_t h = fnv1a_of(source_digest, 0xcbf29ce484222325ULL);
    h = fnv1a_of(sub_, h);
    h = fnv1a_of(h_.x, h);
    h = fnv1a_of(h_.y, h);
    h = fnv1a_of(h_.z, h);
    return h ? h : 1ULL;
}

MofAtomSum make_mof_potential(const MofInput& in, double tolerance) {
    // Only orthorhombic.  A triclinic cell would need the metric in the
    // distance AND in the minimum image, and getting one of the two right is
    // worse than refusing: the potential would look plausible everywhere and be
    // wrong by a shear.
    const double a = in.grid.angles.x, b = in.grid.angles.y, c = in.grid.angles.z;
    if (std::fabs(a - 90.0) > 1e-9 || std::fabs(b - 90.0) > 1e-9
        || std::fabs(c - 90.0) > 1e-9)
        throw std::runtime_error(
            "make_mof_potential: cell angles are " + std::to_string(a) + ", "
            + std::to_string(b) + ", " + std::to_string(c)
            + " -- only orthorhombic cells are implemented");

    std::vector<double> beta_eps(in.fluid.epsilon_K.size());
    for (std::size_t i = 0; i < beta_eps.size(); ++i)
        beta_eps[i] = in.fluid.epsilon_K[i] / in.fluid.temperature;

    return MofAtomSum(in.grid.cell, in.framework.atom_position,
                      in.framework.atom_type_id, in.framework.types,
                      in.fluid.sigma, beta_eps, in.framework.cutoff,
                      FrameworkTail::kShifted, tolerance);
}

}  // namespace cdft
