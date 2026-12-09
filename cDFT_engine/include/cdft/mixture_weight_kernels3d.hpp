#pragma once
//  The 3D twin of cdft::matrix_weight_terms_1d: the exported mixture MATRIX weight as
//  MatrixKernel3D backends, one per multi-index, each with its transpose.
//
//  Same file, same moment rule, same radial quadrature (cdft/mixture_weight_file.hpp) -- what changes
//  is only how the kernel is applied.  The exponential tails need no truncation here at all: in k
//  space they are 2 Re[c zeta / (zeta^2 + k^2)] exactly, so the 3 sigma-bar cut that the 1D stencil
//  pays for (research/mixture_wda_weight/RSPACE_CUT.md) does not arise, and an export WITHOUT tails
//  carries whatever cut its table was written with.

#include "cdft/functional.hpp"
#include "cdft/grid.hpp"
#include "cdft/mixture_weight_file.hpp"

#include <vector>

namespace cdft {

std::vector<Functional::Backends::MatrixWeightTerm> matrix_weight_terms_3d(const Grid3D& grid,
                                                                          const MixtureWeightFile& K);

}  // namespace cdft
