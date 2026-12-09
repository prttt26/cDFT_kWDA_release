"""Assemble and verify scRDA matrices in FCC orbit coordinates.

Run: OPENBLAS_NUM_THREADS=8 python -B tools/audit_scrda_odd_sector_matrix.py
Add --coefficient-only to verify the bounded coefficient replacement.
For the full bounded replay use OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=2
and MKL_NUM_THREADS=2 with --verify --batch 8 --streams 6.
Use --point for the other archived profiles. --shifted-columns caches
the signed kernels for the individual basis columns.
See reports/scRDA-local-derivatives.md. Lean: none yet for this numerical assembly.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import fft
from scipy.linalg import cholesky

from audit_scrda_mass_tangent_curvature import SIZE, exact_box, frozen_density, kernel_tables, spectral_grid
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import DEFAULT, build
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_folded_roundoff import (
    SHIFT, SHIFTED_ETA, U, FoldedTransform, UnitaryTransform, assembly_error, complex_contract,
    complex_product, shifted_factor_residual,
)
from certify_scrda_fourier_complement import correct_end_planes
from certify_scrda_frozen_mass_block import (
    Box, check_archived_wall_model, down, frozen_transform, up, wall_second, wb1_aux,
)
from certify_scrda_phi import phases, sinc_grid
from certify_scrda_trial_mass_block import transform_fields, weighted_pair
from certify_scrda_trial_residual import apply_tail, interval_box, point, sqrt_upper, tail_spectra, wb1_wall_local
from certify_scrda_translation_sectors import (
    CHANNEL_PARITY, HALF, INVERSION_FLOOR, SHIFTS, average, density_difference, maximum_abs, move,
    symmetric_support,
)


AXES = (-3, -2, -1)
ODD_CHARACTER = (1, -1)
ORBIT = [(g, inverse) for inverse in (False, True) for g in SHIFTS]
SECTORS = {s+":"+name: (tuple(1 if x == "+" else -1 for x in s), parity)
           for s in ("++", "+-", "-+", "--") for name, parity in (("even", 1), ("odd", -1))}


def full_symbol(half):
    """Effective full real-transform symbol, including both end planes."""
    indices = (-np.arange(SIZE)) % SIZE
    flipped = half[..., indices[:, None], indices[None, :], :].conj()
    start = (half[..., 0]+flipped[..., 0])/2
    end = (half[..., HALF]+flipped[..., HALF])/2
    return np.concatenate((start[..., None], half[..., 1:HALF], end[..., None],
                           flipped[..., HALF-1:0:-1]), axis=-1)


def orbit_mean(field, parity=1):
    return sum(move(field, (g, inverse))*(parity if inverse else 1)
               for g in SHIFTS for inverse in (False, True))/8


def local_matrices(hessian):
    local = np.empty((10, 10, SIZE, SIZE, SIZE))
    for j in range(10):
        d = np.zeros_like(hessian.n)
        d[j] = 1.
        local[:, j] = hessian.local(d)
    signs = CHANNEL_PARITY
    for i in range(10):
        for j in range(i+1):
            entry = orbit_mean((local[i, j]+local[j, i])/2, signs[i]*signs[j])
            local[i, j] = local[j, i] = entry
    return local


def representatives(field):
    return np.stack((field[..., :HALF, :HALF, :HALF], field[..., HALF:, :HALF, :HALF]))


class FoldedSector:
    def __init__(self, rho, weights, hessian, character, workers, verify, parity=-1, *,
                 shifted=False, wall_scale=Q(1)):
        self.workers = workers
        self.parity = parity
        self.trivial = character == (1, 1) and parity == 1
        self.sign = parity*character[0]*character[1]
        self.sign_by_shift = (1, character[0], character[1], character[0]*character[1])
        k0 = (0, int(character[0] < 0), int(character[1] < 0))
        parities = (k0, tuple(1-v for v in k0))
        self.bounded = FoldedTransform(HALF, parities, shifted=shifted) if verify else None
        if self.bounded is None:
            n = np.arange(HALF)
            self.twist = np.array([np.exp((-2j*np.pi/SIZE)*(a*n[:, None, None]+b*n[None, :, None]+c*n[None, None, :]))
                                   for a, b, c in parities])[:, None, None]
        else:
            self.twist = self.bounded.twist
        self.spectral_slices = [(Ellipsis, *(slice(v, None, 2) for v in p)) for p in parities]
        weight_full, tail_full = full_symbol(weights), full_symbol(hessian.tail)
        tail_full[..., 0, 0, 0] = 0.
        self.weights = np.array([weight_full[p] for p in self.spectral_slices])
        self.adjoint = self.weights.conj()
        self.tail = np.array([tail_full[p] for p in self.spectral_slices])
        assert np.array_equal(self.tail, self.tail.swapaxes(1, 2))

        self.rho = orbit_mean(rho)
        self.root = np.sqrt(self.rho[:, :HALF, :HALF, :HALF])
        self.support = self.root > 0
        assert np.array_equal(self.support, symmetric_support(rho, ORBIT)[:, :HALF, :HALF, :HALF])
        self.dimension = int(self.support.sum())
        assert self.dimension*8 == np.count_nonzero(rho)
        local = local_matrices(hessian.fmt)
        delta_n3 = hessian.fmt.n[3]-orbit_mean(hessian.fmt.n[3])
        self.discount = 160*np.max(np.abs(delta_n3))
        local[3, 3] += float(wall_scale)*(1-self.discount)*orbit_mean(hessian.fmt.wall)
        self.local = representatives(local)
        if self.trivial:
            self.species = np.broadcast_to(np.arange(2)[:, None, None, None], self.root.shape)[self.support]
            root_rows = np.array([self.root[self.support]*(self.species == i) for i in range(2)])
            fields = [orbit_mean(v)[:, :HALF, :HALF, :HALF] for v in hessian.fluctuation_fields]
            rank = np.array([v[self.support]*self.root[self.support] for v in fields])
            unscaled = np.concatenate((rank, root_rows))
            self.scales = np.maximum(1., np.linalg.norm(unscaled, axis=1))
            self.features = unscaled/self.scales[:, None]
            self.feature_matrix = np.zeros((4, 4))
            self.feature_matrix[:2, :2] = 8*hessian.small*np.outer(self.scales[:2], self.scales[:2])
            self.feature_matrix[2:, 2:] = 4*np.eye(2)
            assert np.array_equal(self.feature_matrix, self.feature_matrix.T)

    def rank_action(self, z):
        if not self.trivial:
            return np.zeros_like(z)
        return ((z@self.features.T)@self.feature_matrix)@self.features

    def expand(self, z):
        result = np.zeros((len(z), *self.root.shape))
        result[:, self.support] = z*self.root[self.support]
        return result

    def transform(self, values, *, inverse=False):
        if self.bounded is not None:
            return self.bounded(values, inverse=inverse)
        action = fft.ifftn if inverse else fft.fftn
        return action(values, axes=AXES, workers=self.workers, overwrite_x=True, norm="ortho")

    def action(self, z):
        product = complex_product if self.bounded is not None else np.multiply
        contract = complex_contract if self.bounded is not None else np.einsum
        base = self.expand(z)
        other = self.sign*np.flip(base, AXES)
        phased = product(self.twist, np.stack((base+other, base-other))/2)
        spectrum = self.transform(phased)
        fields_hat = contract("gaixyz,gbixyz->gbaxyz", self.weights, spectrum)
        fields = product(self.twist.conj(), self.transform(fields_hat, inverse=True)).real
        fields = np.stack((fields[0]+fields[1], fields[0]-fields[1]))
        local = np.einsum("gacxyz,gbcxyz->gbaxyz", self.local, fields)
        local = product(self.twist, np.stack((local[0]+local[1], local[0]-local[1]))/2)
        local_hat = self.transform(local)
        out = contract("gaixyz,gbaxyz->gbixyz", self.adjoint, local_hat)
        out += contract("gijxyz,gbjxyz->gbixyz", self.tail, spectrum)
        out = product(self.twist.conj(), self.transform(out, inverse=True)).real
        projected = (out[0]+out[1]+self.sign*np.flip(out[0]-out[1], AXES))/2
        return z+projected[:, self.support]*self.root[self.support]

    def check(self, weights, hessian):
        rng = np.random.default_rng(812)
        z = rng.normal(size=(2, self.dimension))/np.sqrt(self.dimension)
        lifts = self.expand(z)
        whole = np.zeros((2, 2, SIZE, SIZE, SIZE))
        whole[..., :HALF, :HALF, :HALF] = lifts/np.sqrt(8)
        whole[..., HALF:, :HALF, :HALF] = self.sign*np.flip(lifts, AXES)/np.sqrt(8)
        whole = sum(sign*move(whole, (g, False)) for g, sign in zip(SHIFTS, self.sign_by_shift, strict=True))
        signature = self.parity*move(whole, ((0, 0, 0), True))
        np.testing.assert_array_equal(signature, whole)
        if not self.trivial:
            np.testing.assert_allclose(whole.sum(axis=AXES), 0, atol=2e-13, rtol=0)
        take = self.rho > 0
        ideal = (whole[:, take]/self.rho[take])@whole[:, take].T
        np.testing.assert_allclose(ideal, z@z.T, atol=2e-13, rtol=0)

        vh = fft.rfftn(whole, axes=AXES)
        d = fft.irfftn(np.einsum("aixyz,bixyz->baxyz", weights, vh), s=(SIZE,)*3, axes=AXES)
        local = np.zeros((10, 10, SIZE, SIZE, SIZE))
        local[..., :HALF, :HALF, :HALF] = self.local[0]
        local[..., HALF:, :HALF, :HALF] = self.local[1]
        local = sum(move(local, (g, False)) for g in SHIFTS)
        p = np.einsum("acxyz,bcxyz->baxyz", local, d)
        vh[..., 0, 0, 0] = 0.
        tail = fft.irfftn(np.einsum("ijxyz,bjxyz->bixyz", hessian.tail, vh), s=(SIZE,)*3, axes=AXES)
        expected = ideal+np.einsum("aixyz,bixyz->ab", whole, tail)+np.einsum("aixyz,bixyz->ab", d, p)
        if self.trivial:
            features = np.array([orbit_mean(v) for v in hessian.fluctuation_fields])
            jets = np.einsum("fixyz,bixyz->bf", features, whole)
            masses = whole.sum(axis=AXES)/(np.sqrt(8)*self.scales[2:])
            expected += jets@hessian.small@jets.T+4*masses@masses.T
        np.testing.assert_allclose(z@(self.action(z)+self.rank_action(z)).T, expected, atol=3e-11, rtol=0)


# Preserve the odd-sector numerical entry used by the earlier replay.
OddSector = FoldedSector


class ShiftedColumnKernels:
    """Use the two representative charges of each orbit basis vector."""

    def __init__(self, sector):
        self.sector = sector
        indices = np.where(sector.support)
        self.species, self.positions = indices[0], indices[1:]
        self.root = sector.root[sector.support]
        n = np.arange(HALF)
        self.x = n[None, None, :, None, None]+HALF*np.arange(2)[:, None, None, None, None]
        self.y, self.z = n[None, None, None, :, None], n[None, None, None, None, :]
        inverse = UnitaryTransform(SIZE, SHIFTED_ETA)
        scale = 4/np.sqrt(SIZE**3)
        lo, hi = Q(float(down(scale))), Q(float(up(scale)))
        assert 0 < lo and lo**2 <= Q(16, SIZE**3) <= hi**2
        assert (hi/lo)*(1+U)-1 < SHIFTED_ETA

        def kernel(symbol):
            # Summing the four translations with this character multiplies
            # the selected parity classes by four.
            full = np.zeros((*symbol.shape[1:3], SIZE, SIZE, SIZE), dtype=np.complex128)
            for address, block in zip(sector.spectral_slices, symbol, strict=True):
                full[address] = block*scale
            return inverse(full, inverse=True).real.copy()

        self.weight = kernel(sector.weights)
        self.tail = kernel(sector.tail)

    def gather(self, kernel, ids):
        species = self.species[ids][None, :, None, None, None]
        i, j, k = (v[ids][None, :, None, None, None] for v in self.positions)
        first = kernel[:, species, (self.x-i)%SIZE, (self.y-j)%SIZE, (self.z-k)%SIZE]
        # The second charge is reflected inside its octant, then shifted by 26 in x.
        second = kernel[:, species, (self.x-SIZE+1+i)%SIZE, (self.y-HALF+1+j)%SIZE, (self.z-HALF+1+k)%SIZE]
        fields = (first+self.sector.sign*second).transpose(1, 2, 0, 3, 4, 5)
        return fields*self.root[ids][None, :, None, None, None, None]

    def __call__(self, ids, basis):
        sector = self.sector
        fields = self.gather(self.weight, ids)
        local = np.einsum("gacxyz,gbcxyz->gbaxyz", sector.local, fields)
        local = complex_product(sector.twist, np.stack((local[0]+local[1], local[0]-local[1]))/2)
        out = complex_contract("gaixyz,gbaxyz->gbixyz", sector.adjoint, sector.transform(local))
        out = complex_product(sector.twist.conj(), sector.transform(out, inverse=True)).real
        tail = self.gather(self.tail, ids)
        folded = out[0]+out[1]+sector.sign*np.flip(out[0]-out[1], AXES)
        folded += tail[0]+sector.sign*np.flip(tail[1], AXES)
        return basis+(folded/2)[:, sector.support]*self.root


def uniform_frobenius(squared_sum):
    return sqrt_upper(Q(float(np.max(squared_sum.hi))))


def local_coefficient_gap(fields, approx, wall_discount, *, lower=False, wall_scale=Q(1)):
    aux, wall = wb1_aux(fields[3]), wall_second(fields[3])*((1-wall_discount)*wall_scale)
    if lower:
        deduction = np.zeros((2, 10, HALF, HALF, HALF))
        diagonal = np.empty_like(deduction)
    error, size = point(0), point(0)
    for j, parity in enumerate(CHANNEL_PARITY):
        direction = [point(int(j == k)) for k in range(len(fields))]
        column = wb1_wall_local(fields, direction, aux, wall)
        for i, entry in enumerate(column):
            mean = average(entry, ORBIT, parity*CHANNEL_PARITY[i])
            folded = Box(representatives(mean.lo), representatives(mean.hi))
            candidate = point(approx[:, i, j])
            if lower:
                if i == j:
                    diagonal[:, i] = folded.lo
                else:
                    difference = folded-candidate
                    deduction[:, i] = up(deduction[:, i]+np.maximum(abs(difference.lo), abs(difference.hi)))
            else:
                error += (folded-candidate).square()
                size += candidate.square()
    if lower:
        # The exact block minus this candidate is symmetric diagonally dominant.
        for i in range(10):
            approx[:, i, i] = down(diagonal[:, i]-deduction[:, i])
        size = sum(point(approx[:, i, j]).square() for i in range(10) for j in range(10))
        return Q(0), uniform_frobenius(size)
    return uniform_frobenius(error), uniform_frobenius(size)


def low_rank_gap(sector, root, tails, transforms, phase, exponent, profile, saved):
    masses = [Q(v["decimal"]) for v in profile["a_cell_sums"]["Ns_exact"]]
    fraction = [m/sum(masses) for m in masses]
    derivative = tails[1]*fraction[0]+tails[2]*fraction[1]
    scales = [Q(float(x)) for x in sector.scales]
    features = []
    for i, weight in enumerate((tails[0], derivative)):
        field = [average(2*v, ORBIT) for v in apply_tail(weight, transforms, phase, exponent)]
        lo, hi = (np.array([getattr(v, name)[:HALF, :HALF, :HALF] for v in field])[sector.support]
                  for name in ("lo", "hi"))
        features.append(root*Box(lo, hi)*(1/scales[i]))
    for i, scale in enumerate(scales[2:]):
        features.append(root*point(sector.species == i)*(1/scale))
    candidate = [point(row) for row in sector.features]
    y_norm = sqrt_upper(sum(row.square().total().hi for row in features))
    y_approx = sqrt_upper(sum(row.square().total().hi for row in candidate))
    y_err = sqrt_upper(sum((x-y).square().total().hi for x, y in zip(features, candidate, strict=True)))

    voxel = Q(float.fromhex(profile["a_cell_sums"]["cell_measure"]["hex"]))
    gt = exact_box(saved["G_t"])
    a = sum(exact_box(v) for row in saved["energy_hessian"][2:] for v in row[2:])
    b = 1/(4*sum(masses)*exact_box(saved["psi1"])*gt**2)
    small = [[a, b], [b, exact_box(["0", "0"])]]
    entries = [[interval_box(8*voxel*small[i][j]*scales[i]*scales[j]) if i < 2 and j < 2
                else point(4 if i == j else 0) for j in range(4)] for i in range(4)]
    c_approx = sqrt_upper(point(sector.feature_matrix).square().total().hi)
    c_err = sqrt_upper(sum((v-point(sector.feature_matrix[i, j])).square().total().hi
                           for i, row in enumerate(entries) for j, v in enumerate(row)))
    gap = y_norm**2*c_err+(y_norm+y_approx)*y_err*c_approx
    assert max(y_approx, c_approx) < 2**10
    print(f"rank and mass replacement error {float(gap):.9g}", flush=True)
    return gap, y_approx**2*c_approx


def coefficient_gap(working, record, profile, raw, saved, weights, model, sector, rho, *,
                    local_lower=False, wall_scale=Q(1)):
    """Bound the decrease allowed by the binary64 comparison coefficients."""
    phase = phases(SIZE)
    exponent, transforms = frozen_transform(rho, phase)
    fields = weighted_pair(transforms, weights, phase, exponent)
    small_exponent, [delta] = transform_fields([density_difference(rho, ORBIT)], phase)
    [delta_n3] = weighted_pair(delta, weights[3:4], phase, small_exponent)
    l_err, l_approx = local_coefficient_gap(fields, sector.local, 160*maximum_abs(delta_n3),
                                           lower=local_lower, wall_scale=wall_scale)

    classes, tables = kernel_tables(working, record, profile, raw)
    tails = tail_spectra(record, profile, raw, saved, tables, classes, sinc_grid(SIZE))
    kernel = tails[0]*interval_box(1/exact_box(saved["G_t"]))
    k_candidate = full_symbol(model.tail)[..., :HALF+1]
    # The tail is mean-free. The WB1 forward transform retains DC.
    k_candidate[..., 0, 0, 0] = 0.
    k_err = uniform_frobenius(sum((Box(kernel.lo[i, j], kernel.hi[i, j])
                                  -point(k_candidate[i, j])).square()
                                 for i in range(2) for j in range(2)))
    k_approx = uniform_frobenius(sum(point(k_candidate[i, j]).square()
                                    for i in range(2) for j in range(2)))

    w_candidate = full_symbol(weights)[..., :HALF+1]
    w_err, w_size, w_approx = point(0), point(0), point(0)
    for i, symbol in enumerate(correct_end_planes(weights)):
        coefficient = w_candidate[i].real if CHANNEL_PARITY[i] > 0 else w_candidate[i].imag
        for j in range(2):
            exact = Box(symbol.lo[j], symbol.hi[j])
            value = point(coefficient[j])
            w_err += (exact-value).square()
            w_size += exact.square()
            w_approx += value.square()
    w_err, w_size, w_approx = map(uniform_frobenius, (w_err, w_size, w_approx))

    mean = average(point(rho), ORBIT)
    mean_lo, mean_hi = [v[:, :HALF, :HALF, :HALF][sector.support] for v in (mean.lo, mean.hi)]
    root = Box(down(np.sqrt(np.maximum(mean_lo, 0.))), up(np.sqrt(mean_hi)))
    root_candidate = point(sector.root[sector.support])
    d_size, d_approx = maximum_abs(root), maximum_abs(root_candidate)
    d_err = maximum_abs(root-root_candidate)
    t_err = k_err+w_size**2*l_err+w_err*(w_size+w_approx)*l_approx
    t_approx = k_approx+w_approx**2*l_approx
    gap = d_size**2*t_err+d_err*(d_size+d_approx)*t_approx
    rank_norm = Q(0)
    if sector.trivial:
        rank_error, rank_norm = low_rank_gap(sector, root, tails, transforms, phase, exponent, profile, saved)
        gap += rank_error
    detail = "local comparison is one-sided" if local_lower else f"local coefficient error {float(l_err):.9g}"
    print(f"coefficient replacement error {float(gap):.9g}, {detail}, root error {float(d_err):.9g}", flush=True)
    print("norm bounds for K error, K, W error, W, L and sqrt rho",
          [float(x) for x in (k_err, k_approx, w_err, w_size, l_approx, d_size)], flush=True)
    return gap, (d_approx, k_approx, w_approx, l_approx, rank_norm)


def axis_swap_gap(rho, weights, model, sector, norms):
    """Compare the two binary64 candidates interchanged by swapping x and y."""
    active = rho > 0
    channels = [0, 1, 2, 3, 5, 4, 6, 8, 7, 9]
    assert np.array_equal(active, active.swapaxes(-3, -2))
    assert np.array_equal(weights, weights[channels].swapaxes(-3, -2))
    assert np.array_equal(model.tail, model.tail.swapaxes(-3, -2))
    root, kernel, weight, local, rank = norms
    assert rank == 0

    # Both the first octant and the odd orbit of octants are preserved
    # by the axis swap. Use the two stored representative matrices.
    rotated = sector.local[:, channels][:, :, channels].swapaxes(-3, -2)
    entries = (point(sector.local)-point(rotated)).square()
    sq = sum(Box(entries.lo[:, i, j], entries.hi[:, i, j])
             for i in range(len(channels)) for j in range(len(channels)))
    local_error = uniform_frobenius(sq)
    root_error = maximum_abs(point(sector.root)-point(sector.root.swapaxes(-3, -2)))
    return root**2*weight**2*local_error+2*root*root_error*(kernel+weight**2*local)


def assembled_action(sector, batch, columns, streams, shifted_columns=None):
    n = sector.dimension
    matrix = np.empty((n, columns), order="F")
    at = perf_counter()

    def assemble(start):
        ids = np.arange(start, min(start+batch, columns))
        basis = np.zeros((len(ids), n))
        basis[np.arange(len(ids)), ids] = 1
        values = sector.action(basis) if shifted_columns is None else shifted_columns(ids, basis)
        if sector.trivial:
            values += (sector.features[:, ids].T@sector.feature_matrix)@sector.features
        matrix[:, ids] = values.T

    with ThreadPoolExecutor(max_workers=streams) as pool:
        for first in range(0, columns, batch*streams):
            end = min(first+batch*streams, columns)
            for _ in pool.map(assemble, range(first, end, batch)):
                pass
            if first == 0 or first//batch//streams % 32 == 31 or end == columns:
                print(f"assembled {end}/{columns} in {perf_counter()-at:.1f}s", flush=True)
    return matrix


def factor(matrix):
    at = perf_counter()
    n = matrix.shape[0]
    symmetry = 0.
    for start in range(0, n, 256):
        block = slice(start, start+256)
        symmetry = max(symmetry, float(np.max(np.abs(matrix[block, :]-matrix[:, block].T))))
    assert symmetry < 1e-10
    margin = .1
    matrix.flat[::n+1] -= float(INVERSION_FLOOR)+margin
    diagonal = np.diag(cholesky(matrix, lower=True, overwrite_a=True, check_finite=False))
    assert np.isfinite(diagonal).all() and diagonal.min() > 0.
    print(f"shifted Cholesky minimum diagonal {diagonal.min():.9g}, extra shift {margin}, "
          f"asymmetry {symmetry:.3g}, elapsed {perf_counter()-at:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", choices=DEFAULT, default="asc_20")
    parser.add_argument("--sector", choices=tuple(SECTORS), default="+-:odd")
    parser.add_argument("--columns", type=int, help="Only assemble the first N columns for a timing check")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--streams", type=int, default=3)
    parser.add_argument("--coefficient-only", action="store_true",
                        help="Verify the coefficient replacement bound without assembling the matrix")
    parser.add_argument("--verify", action="store_true", help="Enclose assembly rounding and the factor residual")
    parser.add_argument("--shifted-columns", action="store_true", help="Use cached shifted kernels for the basis columns")
    parser.add_argument("--matrix-output", type=Path,
                        help="Save the assembled binary64 matrix to a new .npy file before factoring")
    parser.add_argument("--wall-scale", type=Q, default=Q(1),
                        help="Multiply the original packing-wall curvature by this rational amplitude")
    args = parser.parse_args()
    assert args.workers > 0 and args.streams > 0 and args.batch > 0
    if args.shifted_columns and not args.verify:
        parser.error("--shifted-columns requires --verify")
    if not 0 <= args.wall_scale <= 1:
        parser.error("--wall-scale must lie in [0, 1]")
    character, parity = SECTORS[args.sector]
    weakened = args.wall_scale < 1
    local_lower = args.point != "asc_20" or weakened
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    records = [r for r in direct["results"] if r["point"] == args.point]
    saved = next(r for r in jets["results"] if r["point"] == args.point)
    weights, step = fmt_weights()
    with TemporaryDirectory(prefix="cdft-scrda-odd-sector-matrix-") as directory:
        working = Path(directory)/"full"
        for record, profile, raw, _ in verified_archive_records(direct, working, records):
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == profile["provenance"]["export_run"]["raw_export_sha256"]
            check_archived_wall_model(profile, raw, step)
            rho = frozen_density(profile)
            model = build(profile, raw, record, saved, working, weights, step, spectral_grid())
            sector = FoldedSector(rho, weights, model, character, args.workers, args.verify, parity,
                                  shifted=args.shifted_columns, wall_scale=args.wall_scale)
            print(f"{args.point} sector {args.sector}, dimension {sector.dimension}, "
                  f"numeric wall discount {sector.discount:.9g}", flush=True)
            if weakened:
                print(f"wall scale {args.wall_scale}", flush=True)
            swap_gap = Q(0)
            if args.coefficient_only or args.verify:
                data_error, norms = coefficient_gap(working, record, profile, raw, saved, weights, model,
                                                   sector, rho, local_lower=local_lower, wall_scale=args.wall_scale)
                if not local_lower:
                    assert data_error < (Q(3, 100) if sector.trivial else Q(133, 20000))
                if character[0] == -1:
                    swap_gap = axis_swap_gap(rho, weights, model, sector, norms)
                    if not local_lower:
                        swap_gap += 2*data_error
                        assert swap_gap < Q(3, 200)
                    print(f"axis swap partner error {float(swap_gap):.9g}", flush=True)
                roundoff = assembly_error(sector.dimension, *norms, shifted=args.shifted_columns)
                print(f"assembly rounding bound {float(roundoff):.9g}", flush=True)
            sector.check(weights, model)
            if not args.coefficient_only:
                columns = args.columns if args.columns is not None else sector.dimension
                assert 0 < columns <= sector.dimension
                shifted_columns = ShiftedColumnKernels(sector) if args.shifted_columns else None
                if shifted_columns is not None:
                    ids = np.linspace(0, sector.dimension-1, 4, dtype=int)
                    basis = np.zeros((len(ids), sector.dimension))
                    basis[np.arange(len(ids)), ids] = 1.
                    np.testing.assert_allclose(shifted_columns(ids, basis), sector.action(basis), atol=2e-12, rtol=0)
                matrix = assembled_action(sector, args.batch, columns, args.streams, shifted_columns)
                if args.matrix_output is not None:
                    with args.matrix_output.open("xb") as output:
                        np.save(output, matrix, allow_pickle=False)
                    print(f"saved assembled matrix to {args.matrix_output}", flush=True)
                if columns == sector.dimension:
                    if args.verify:
                        if weakened:
                            floor = partner_floor = Q(1, 200)
                            shift = Q(ceil(1000*(data_error+roundoff+swap_gap+floor+Q(1, 500))), 1000)
                        elif local_lower:
                            floor = partner_floor = Q(1, 20)
                            shift = Q(ceil(100*(data_error+roundoff+swap_gap+floor+Q(1, 200))), 100)
                        else:
                            floor, partner_floor = Q(9, 100), Q(3, 40)
                            shift = Q(1, 8) if sector.trivial else SHIFT
                        print(f"verifying shift {float(shift):g}", flush=True)
                        residue = shifted_factor_residual(matrix, shift=shift)
                        lower = shift-data_error-roundoff-residue
                        print(f"factor residual bound {float(residue):.9g}, sector floor {float(lower):.9g}", flush=True)
                        assert lower > floor
                        print(f"PASS: exact comparison sector has floor {float(floor):g}", flush=True)
                        if character[0] == -1:
                            partner = lower-swap_gap
                            assert partner > partner_floor
                            print(f"PASS: axis swap partner {float(partner):.9g}, floor {float(partner_floor):g}", flush=True)
                    else:
                        factor(matrix)
            print("PASS: folded and full-grid numerical Hessian agree on the reference directions", flush=True)


if __name__ == "__main__":
    main()
