"""Binary64 roundoff bounds for the folded scRDA matrix assembly.

Run through audit_scrda_odd_sector_matrix.py --verify. The enclosure uses
binary64 dot-product error bounds and interval trigonometric coefficients.
See reports/scRDA-local-derivatives.md. Lean: none yet.
"""

from fractions import Fraction as Q

import numpy as np
from scipy.linalg import cholesky

from certify_scrda_frozen_mass_block import Box, down, up
from certify_scrda_phi import S, phases
from certify_scrda_trial_residual import point, sqrt_upper


AXES = (-3, -2, -1)
U = Q(1, 2**53)
ETA = Q(1, 2**35)
SHIFTED_ETA = Q(1, 2**39)
SHIFT = Q(2027, 20000)


def gamma(operations):
    mu = operations*U
    assert mu < 1
    return mu/(1-mu)


def phase_data(center_real, center_imag):
    real = center_real.astype(np.float64)/S
    imag = center_imag.astype(np.float64)/S
    # Each exact component is within 1/S of its integer phase center.
    # Conversion of the center to binary64 adds at most 1/S.
    radius = Box.rational(Q(-2, S), Q(2, S))
    return (real, imag), (point(real)+radius, point(imag)+radius)


def complex_product(left, right):
    return ((left.real*right.real-left.imag*right.imag)
            +1j*(left.real*right.imag+left.imag*right.real))


def complex_contract(signature, matrix, values):
    rr = np.einsum(signature, matrix.real, values.real)
    ri = np.einsum(signature, matrix.real, values.imag)
    if np.isrealobj(matrix):
        return rr+1j*ri
    ir = np.einsum(signature, matrix.imag, values.real)
    ii = np.einsum(signature, matrix.imag, values.imag)
    return (rr-ii)+1j*(ri+ir)


class UnitaryTransform:
    """Unitary transform of a cube using four real products per axis."""

    def __init__(self, size, eta):
        assert size in (26, 52)
        assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float64).tiny/2 > 0
        coeff, enclosure = phase_data(*phases(size))
        scale = np.sqrt(1/size)
        scale_lo, scale_hi = (Q(float(b(scale))) for b in (down, up))
        assert 0 < scale_lo and scale_lo**2 <= Q(1, size) <= scale_hi**2
        scale_box = Box.rational(scale_lo, scale_hi)
        self.real, self.imag = (v*scale for v in coeff)
        matrix_error = sqrt_upper(sum(((v*scale_box-point(c)).square()).total().hi
                                      for v, c in zip(enclosure, (self.real, self.imag), strict=True)))
        norm_cap = 6 if size == 26 else 8
        assert sqrt_upper(Q(size))+matrix_error < norm_cap
        assert matrix_error+4*norm_cap*gamma(2*size+4) < eta

    def __call__(self, values, *, inverse=False):
        imag = -self.imag if inverse else self.imag
        for axis in AXES:
            rows = np.moveaxis(values, axis, -1)
            shape = rows.shape
            r = np.ascontiguousarray(rows.real).reshape(-1, shape[-1])
            i = np.ascontiguousarray(rows.imag).reshape(-1, shape[-1])
            real = r@self.real-i@imag
            imaginary = r@imag+i@self.real
            values = np.moveaxis((real+1j*imaginary).reshape(shape), -1, axis)
        return values


class FoldedTransform(UnitaryTransform):
    def __init__(self, size, parities, *, shifted=False):
        assert size == 26
        eta = SHIFTED_ETA if shifted else ETA
        super().__init__(size, eta)
        n = np.arange(size)
        index = np.array([(a*n[:, None, None]+b*n[None, :, None]+c*n[None, None, :]) % (2*size)
                          for a, b, c in parities])
        coeff, enclosure = phase_data(*(v[1, index] for v in phases(2*size)))
        real, imag = coeff
        self.twist = (real+1j*imag)[:, None, None]
        phase_error = sum((v-point(c)).square() for v, c in zip(enclosure, coeff, strict=True))
        assert sqrt_upper(Q(float(np.max(phase_error.hi))))+8*gamma(6) < eta
        assert 8*gamma(24) < eta


def assembly_error(dimension, root, kernel, weight, local, low_rank=Q(0), *, shifted=False):
    """Sum the worst column errors and allow copying the lower triangle."""
    assert max(root, kernel, weight, local) < 2**10
    # Each FMT or tail path has at most 32 primitives. The orbit split
    # and projection have norm one. Use norm two for forming the two
    # octant fields and norm one for the reverse mix with its half factor.
    # The separate rank correction uses two dot products of length four
    # and one addition after the base action.
    if shifted:
        # Projecting Fourier symbols contributes four, then adding the
        # two shifted representative kernels contributes at most two.
        growth = (1+SHIFTED_ETA)**32-1
        magnitude = 1+8*root**2*(kernel+weight**2*local)+low_rank
    else:
        growth = (1+ETA)**32-1
        magnitude = 1+root**2*(kernel+2*weight**2*local)+low_rank
    # Gradual underflow contributes <2^-900 per primitive per column.
    # Even a suffix of 32 norm factors bounded by 2^11 leaves <2^-500.
    column = growth*magnitude+Q(1, 2**500)
    return 2*sqrt_upper(Q(dimension))*column


def shifted_factor_residual(matrix, *, shift=SHIFT, block_size=192):
    """Bound ||sym_lower(matrix) - shift I - F F.T|| using a trial factor."""
    n = len(matrix)
    candidate = matrix.copy(order="F")
    candidate.flat[::n+1] -= float(shift)
    factor = cholesky(candidate, lower=True, overwrite_a=True, check_finite=False)
    assert np.isfinite(factor).all() and np.all(factor.diagonal() > 0)
    print("computed shifted Cholesky factor, verifying residual", flush=True)

    residual_sq, factor_sq = Q(0), Q(0)
    for start in range(0, n, block_size):
        end = min(start+block_size, n)
        rows = factor[start:end]
        factor_sq += point(rows).square().total().hi
        product = rows @ factor[:end].T
        error = up(np.abs(product-matrix[start:end, :end]))
        j = np.arange(end-start)
        diagonal = (point(product[j, start+j])-point(matrix[start+j, start+j])+shift)
        error[j, start+j] = np.maximum(np.abs(diagonal.lo), np.abs(diagonal.hi))
        error[np.arange(end)[None, :] > np.arange(start, end)[:, None]] = 0.
        residual_sq += 2*point(error).square().total().hi
    assert factor_sq < 2**40 and n < 2**15
    return sqrt_upper(residual_sq)+gamma(2*n+4)*factor_sq+Q(1, 2**900)
