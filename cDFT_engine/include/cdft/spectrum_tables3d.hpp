#pragma once
//  A family of FIXED 3D tables, each held as a spectrum per |k| class, and the shared FFT
//  that applies them.
//
//  ── why this is core and not an adapter ───────────────────────────────────
//
//  Two rungs now build their tables in k-space from closed forms rather than from a radial
//  quadrature of a real-space kernel: FMSA's finite-rank rung (`adapters/finite_rank_kernel`)
//  and the exact MSA's (`adapters/exact_msa_*`).  Everything after "here are the spectra" is
//  the same for both -- the |k| class map, the cell form factor, the moment at k = 0, the
//  shared transform, the per-table TailBackend -- and the second one was about to be a copy
//  of the first.  What differs is only where the numbers come from, so that part stays in the
//  adapters and this part lives once, under both.
//
//  ⚠ CONVENTIONS, all three of them, because a table that gets any of them wrong still
//  produces a plausible kernel:
//    * SIGN: the engine's tables are MINUS the DCF (KernelSource::kRdaKernel).
//    * the CELL FORM FACTOR sinc(k_x dx/2) sinc(k_y dy/2) sinc(k_z dz/2) is part of what
//      `spectrum()` returns; anything compared against a continuum expression has to divide
//      it out rather than wonder about an O(1) discrepancy.
//    * storage is by |k| CLASS: a 52^3 box carries 1243 distinct |k| against 73008 points.

#include "cdft/backend.hpp"
#include "cdft/fft.hpp"
#include "cdft/grid.hpp"

#include <cstddef>
#include <memory>
#include "cdft/refree_mixture.hpp"
#include <vector>

namespace cdft {

/// The |k| classes of a Grid3D, with the cell form factor: the canonical key
/// TailConvolution3D, SeparableKernel3D and every store here share.
///
/// Two points are in the same class when they have the same |k| BY CONSTRUCTION -- the same
/// multiset of |wrapped index| per axis, with axes of equal length interchangeable -- rather
/// than by comparing floats, so the classes are exact and reproducible.
class KClasses3D {
public:
    explicit KClasses3D(const Grid3D& grid);

    std::size_t points() const { return point_class_.size(); }
    std::size_t size() const { return class_k_.size(); }
    const int* point_class() const { return point_class_.data(); }
    const double* point_form() const { return point_form_.data(); }
    double class_k(std::size_t c) const { return class_k_[c]; }
    /// How many k-points each class holds -- what a compressor weights by.
    std::vector<std::size_t> counts() const;

private:
    std::vector<int> point_class_;
    std::vector<double> point_form_;
    std::vector<double> class_k_;
};

/// `ntab` tables on one grid, each a spectrum per |k| class per species pair.
///
/// Built by whoever knows the model: `set_class_spectrum` for every class and
/// `set_moment` for k = 0, then `finalise()`.  A pair left entirely at zero is marked
/// INACTIVE and the transform skips it, which is most of the saving on a mixture.
class SpectrumStore3D {
public:
    SpectrumStore3D(const Grid3D& grid, int n_species, std::size_t n_tables);
    /// Same grid and therefore the same classes as `like`, with a different table count --
    /// what a compressed rung is: new tables on the basis the old ones were sampled on.
    SpectrumStore3D(const SpectrumStore3D& like, std::size_t n_tables);
    virtual ~SpectrumStore3D() = default;

    // ── building ──────────────────────────────────────────────────────────
    void set_class_spectrum(std::size_t t, int i, int j, std::size_t c, double v) {
        spec_[((t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                   * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)) * ncls_ + c] = v;
    }
    void set_moment(std::size_t t, int i, int j, double v) {
        moment_[(t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                    * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)] = v;
    }
    /// Marks which (table, pair) entries carry anything.  Call once, after filling.
    void finalise();

    // ── reading ───────────────────────────────────────────────────────────
    int n_species() const { return ns_; }
    std::size_t size() const { return ntab_; }
    std::size_t kpoints() const { return kc_.points(); }
    std::size_t kclasses() const { return ncls_; }
    const KClasses3D& classes() const { return kc_; }
    std::vector<std::size_t> class_counts() const { return kc_.counts(); }
    const int* point_class() const { return kc_.point_class(); }
    const double* point_form() const { return kc_.point_form(); }

    /// Raw class spectrum, NO form factor -- what a compressor should see.
    double class_spectrum(std::size_t t, int i, int j, std::size_t c) const {
        return spec_[((t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                          * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)) * ncls_ + c];
    }
    /// Engine convention (minus the DCF), form factor INCLUDED.
    double spectrum(std::size_t t, int i, int j, std::size_t q) const;
    double moment(std::size_t t, int i, int j) const;
    bool active(std::size_t t, int i, int j) const;
    /// Raw access for the batch's inner loop.
    const double* spec_row(std::size_t t, int i, int j) const {
        return spec_.data() + ((t * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(i))
                                   * static_cast<std::size_t>(ns_) + static_cast<std::size_t>(j)) * ncls_;
    }

protected:
    KClasses3D kc_;
    int ns_ = 0;
    std::size_t ntab_ = 0, ncls_ = 0;
    std::vector<double> spec_;     ///< [(t ns + i) ns + j] ncls + class
    std::vector<double> moment_;   ///< [(t ns + i) ns + j]
    std::vector<char> active_;
};

/// The store's tables as ONE family sharing a single Fft3D (see TableBatch).
///
/// Every table of a rung holds a pointer to this: 103 tables used to carry 103 transforms
/// and their buffers, 2.3 MB of them, and the forward transform of the density was repeated
/// once per table.
class SpectrumBatch3D : public TableBatch {
public:
    SpectrumBatch3D(const Grid3D& grid, std::shared_ptr<const SpectrumStore3D> store);
    std::size_t size() const override { return store_->size(); }
    void load(int slot, const Field& x) const override;
    void apply(int slot, std::size_t m, Field& out) const override;
    void sum_begin() const override;
    void sum_add(std::size_t m, const Field& y) const override;
    void sum_end(Field& out) const override;
    /// psi = K^t * x through its own scratch (the slots and the sum are left alone).
    /// `sym` applies (K_ij + K_ji)/2 -- what the cell-RDA rungs read, and the one case the
    /// batched path cannot serve, since it transforms the pairs as stored.
    void convolve(std::size_t t, const Field& x, Field& psi, bool sym = false) const;
    const SpectrumStore3D& store() const { return *store_; }

private:
    /// xh[j nk + q] = form(q) * FT[x_j](q).
    void forward_(const Field& x, std::vector<Complex>& xh) const;
    /// acc[q] += Sum_j xh_j[q] * spec_row(t,i,j)[class(q)]; false if table t has no (i, .).
    bool combine_(std::size_t t, int i, const std::vector<Complex>& xh, Complex* acc,
                  bool sym = false) const;

    const Grid3D* grid_;
    std::shared_ptr<const SpectrumStore3D> store_;
    Fft3D fft_;
    int ns_ = 0;
    std::size_t nk_ = 0, nr_ = 0;
    mutable std::vector<Complex> slot_[2], scratch_, sum_, acc_;
    mutable std::vector<char> sum_touched_;
};

/// One table of the store as a TailBackend: psi_i = Sum_j K^t_ij (*) x_j.
class SpectrumTable3D : public TailBackend {
public:
    /// `symmetrise` applies (K_ij + K_ji)/2 instead of K_ij.
    SpectrumTable3D(std::shared_ptr<const SpectrumBatch3D> batch, std::size_t t, double r_cut,
                    bool symmetrise = false);
    double r_cut() const override { return r_cut_; }
    double moment(int i, int j) const override {
        return sym_ ? 0.5 * (batch_->store().moment(t_, i, j) + batch_->store().moment(t_, j, i))
                    : batch_->store().moment(t_, i, j);
    }
    void convolve(const Field& x, const Boundary& outside, Field& psi) const override;
    /// A symmetrised table cannot ride the shared batch: the batch transforms the pairs as
    /// STORED, and (K_ij + K_ji)/2 is not what it computes.  Returning null puts it back on
    /// the per-table path.
    const TableBatch* batch(std::size_t* index) const override {
        if (sym_) return nullptr;
        if (index) *index = t_;
        return batch_.get();
    }
    double khat(int i, int j, std::size_t q) const {
        return sym_ ? 0.5 * (batch_->store().spectrum(t_, i, j, q)
                           + batch_->store().spectrum(t_, j, i, q))
                    : batch_->store().spectrum(t_, i, j, q);
    }

private:
    std::shared_ptr<const SpectrumBatch3D> batch_;
    std::size_t t_ = 0;
    double r_cut_ = 0.0;
    bool sym_ = false;
};

/// Scalar kernels on the DIAGONAL of every species, one table each, sharing one batch: `spectra[t][c]` the t-th
/// kernel's raw class spectrum (no form factor) on KClasses3D(grid)'s classes, moment = its k = 0 class value.
/// What the refree mixture path builds its common basis V_c, its common sphere weight and its route shape S from.
std::vector<std::unique_ptr<TailBackend>> make_diagonal_spectrum_tables(const Grid3D& grid, int n_species,
                                                                        const std::vector<std::vector<double>>& spectra,
                                                                        double r_cut);

/// The refree mixture path's 3D adapter (refree_mixture.hpp): reads a SpectrumTable3D's class spectra through its
/// batch (a symmetrised table, which has none, is refused) and builds diagonal tables with
/// make_diagonal_spectrum_tables, on `grid`'s classes.
std::shared_ptr<const RefreeSpectral> make_refree_spectral(const Grid3D& grid);

}  // namespace cdft
