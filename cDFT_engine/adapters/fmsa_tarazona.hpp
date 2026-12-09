#pragma once
//  cdft -- Tarazona's density-dependent weight with FMSA's OWN exact coefficients (Tail_average = 5).
//
//  TailWeight::kTarazona convolves three kernels w0, w1, w2 and solves the packing root per cell
//  (functional.cpp, smooth_state).  Tail_average = 4 uses Tarazona's published hard-sphere w_m; this
//  file supplies instead the EXACT order-0..2 coefficients of the self-consistent weight for FMSA's
//  residual c + beta u (PY hard spheres + the in-core first-order c1) at the model's temperature --
//  `fmsa_taraz::ExactTarazona` (FMSA_model/tarazona_exact.hpp).  A mixture uses each species' own
//  pure-fluid coefficients, as the packing root does with the published ones.
//
//  3D: the spectra w_n(|k|) are evaluated directly per |k| class (PolyKernel3D, form factor included).
//  1D: w_n = lead_n + rest_n.  The piecewise-polynomial lead_n has closed-form cell integrals; rest_n
//  decays as k^-4 and its cell integrals
//      K(d) = (1/pi) Int_0^inf rest(k) [sin(k z_hi) - sin(k z_lo)] / k dk
//  come from Gauss-Legendre panels in k.  The stencil is trimmed where it has fallen below 1e-15 of its
//  peak, and the central cell carries whatever the quadrature missed of the exact moment (1, 0, 0) --
//  reported, and refused if it exceeds 1e-8 of the peak.

#include "tarazona_exact.hpp"
#include "cdft/backend.hpp"
#include "cdft/grid.hpp"

#include <memory>
#include <vector>

namespace cdft {

using FmsaTarazonaCoefficients = std::vector<std::shared_ptr<const fmsa_taraz::ExactTarazona>>;

/// One ExactTarazona per species of `model` (its pure-species model), built once and shared.
FmsaTarazonaCoefficients fmsa_tarazona_coefficients(const FMSA_YK_dp& model);

/// w0, w1, w2 as 1D planar TailConvolution stencils, diagonal in species.  `moment_fix`, if given,
/// receives the largest central-cell correction relative to its stencil's peak.
std::vector<std::unique_ptr<TailBackend>> fmsa_tarazona_weight_stencils_1d(const Grid1DPlanar& grid,
                                                                          const FmsaTarazonaCoefficients& coeffs,
                                                                          double* moment_fix = nullptr);

/// w0, w1, w2 as periodic 3D kernels (needs FFTW; fmsa_tarazona3d.cpp).
std::vector<std::unique_ptr<TailBackend>> fmsa_tarazona_weight_kernels_3d(const Grid3D& grid,
                                                                         const FmsaTarazonaCoefficients& coeffs);

}  // namespace cdft
