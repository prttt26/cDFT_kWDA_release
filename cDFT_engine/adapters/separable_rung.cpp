#include "separable_coeffs.hpp"
#include "separable_kernel.hpp"

#include <stdexcept>

namespace cdft {

bool make_separable_rung(const Grid3D& grid, const FMSA_YK_dp& f,
                         const BulkModel& model, double r_cut,
                         const std::vector<int>& m,
                         const std::vector<double>& lo,
                         const std::vector<double>& hi,
                         std::vector<std::unique_ptr<TailBackend>>& tables,
                         std::unique_ptr<SeparableWeights>& weights,
                         SeparableDensityDomain domain) {
    std::vector<SeparableBasisFn> probe;
    if (!model.separable_basis(lo.data(), hi.data(), 0, 0, probe) || probe.empty())
        return false;                    // declining is an answer, not a failure

    auto tab = std::make_shared<SeparableCoeffTable>(model, m, lo, hi, domain);
    // The SAME basis the coefficient table is keyed on -- the union over the box, not
    // the basis at any one density.  Building the spectra from a different basis is the
    // mismatch the assertion below exists to catch, and it caught it.
    std::vector<std::vector<fmsa_sep::BasisFn>> bas;
    for (int i = 0; i < tab->n_species(); ++i)
        for (int j = 0; j < tab->n_species(); ++j) {
            std::vector<fmsa_sep::BasisFn> one;
            for (const SeparableBasisFn& b : tab->basis(i, j))
                one.push_back({b.a, b.b, b.alpha, b.power});
            bas.push_back(one);
        }
    const SeparableKernel3D store(grid, tab->n_species(), r_cut, bas);
    const int ns = tab->n_species();

    // ONE enumeration for both.  The table's flat order is offset(i,j) + c, so the
    // tables are pushed in exactly that order -- and the assertion below is cheap
    // insurance against the two drifting if either side is ever reordered.
    tables.clear();
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            if (tab->offset(i, j) != tables.size())
                throw std::logic_error(
                    "make_separable_rung: the coefficient table's flat order is not the "
                    "order the tables are being built in; pairing by index would be wrong");
            const std::size_t nb = tab->n_basis(i, j);
            if (store.basis(i, j).size() != nb)
                throw std::logic_error(
                    "make_separable_rung: the kernel store and the coefficient table "
                    "report different basis sizes for the same pair, so they were built "
                    "from different bases");
            for (std::size_t c = 0; c < nb; ++c)
                tables.push_back(std::make_unique<SeparableBasisBackend>(
                    grid, store, i, j, c, r_cut));
        }
    weights = std::make_unique<SeparableTableWeights>(tab);
    return true;
}

}  // namespace cdft
