#pragma once
//  The FMT functional now lives one layer down, in `hs_fmt`, because three
//  projects here wanted it: this engine (inhomogeneous Phi and its
//  derivatives), FMSA_model (the bulk free energy and the pair DCF) and
//  OZ_solver (the HNCB reference bridge).  Keeping a copy per project is how
//  "hard spheres" starts meaning three different things in one build.
//
//  What did NOT move: the WEIGHTED DENSITIES.  Phi(n_alpha) is FMT's content
//  and is shared; turning a density profile into n_alpha on a grid is this
//  engine's own machinery and stays in `weights.hpp`.  Moving it down would
//  have lifted a cDFT mechanism into a layer that has no grids.
//
//  This header re-exports, so every existing `cdft::FmtFlavour`,
//  `cdft::phi_fmt`, `cdft::NAlpha` ... keeps working unchanged.

#include "hsfmt_phi.hpp"    // from HS_FMT

namespace cdft {

using FmtForm  = hsfmt::FmtForm;
using Flavour  = hsfmt::Flavour;
/// The engine's long-standing spelling.  Same type.
using FmtFlavour = hsfmt::Flavour;

using NAlpha          = hsfmt::NAlpha;
using PhiResult       = hsfmt::PhiResult;
using AuxResult       = hsfmt::AuxResult;
using AuxResult2      = hsfmt::AuxResult2;
using PhiHessian      = hsfmt::PhiHessian;
using FmtScalarCoeffs = hsfmt::FmtScalarCoeffs;
using PhiScalarResult = hsfmt::PhiScalarResult;

using hsfmt::name;
using hsfmt::phi_fmt;
using hsfmt::fmt_aux;
using hsfmt::fmt_aux2;
using hsfmt::phi_fmt_hessian;
using hsfmt::fmt_dilog_of_s;
using hsfmt::fmt_scalar_closed_form;
using hsfmt::phi_fmt_scalar;
using hsfmt::betaf_hs_bulk;

}  // namespace cdft
