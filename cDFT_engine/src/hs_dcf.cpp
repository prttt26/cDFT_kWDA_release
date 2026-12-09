#include "cdft/hs_dcf.hpp"

#include "hs_fmt.hpp"

#include <stdexcept>

namespace cdft {

double hs_dcf_fmt(FmtFlavour flavour, const std::vector<double>& sigma,
                  const std::vector<double>& rho, int i, int j, double r) {
    // A name mapping and nothing else.  The formula lives one layer down, in
    // `hs_fmt`, which both this engine and FMSA_model depend on -- see that
    // header for why it is not in either of them.
    hsfmt::Flavour f = hsfmt::Flavour::kWB2;
    switch (flavour) {
        case FmtFlavour::kRosenfeld: f = hsfmt::Flavour::kRosenfeld; break;
        case FmtFlavour::kWB1:       f = hsfmt::Flavour::kWB1;       break;
        case FmtFlavour::kWB2:       f = hsfmt::Flavour::kWB2;       break;
    }
    return hsfmt::dcf(f, sigma, rho, i, j, r);
}

}  // namespace cdft
