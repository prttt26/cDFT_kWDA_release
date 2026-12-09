"""Certify scRDA curvature on the two mass-relaxation trial directions.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_trial_mass_block.py
The numerical tangent solve selects trial directions. An independent integer
DFT and outward arithmetic certify their mass constraints and curvatures.
See reports/scRDA-local-derivatives.md. Lean: none yet for this execution layer.
"""

import argparse
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import ceil, frexp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from audit_scrda_mass_response import build_mass_hessian, reduced_mass_response
from audit_scrda_mass_tangent_curvature import SIZE, exact_box, kernel_tables, spectral_grid
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import DEFAULT
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_derivatives import I
from certify_scrda_frozen_mass_block import (
    Box, amplitude_tail_block, check_inverse_example, hard_sphere_wall, inverse_weight,
    normalized_mass_block, radial_mapping, tail_pullback, up, wall_second, wb1_aux,
)
from certify_scrda_phi import BITS, S, normalized_dft, phases, sinc_grid
from certify_scrda_sector_curvature import sum_transform, table_forms


def exact_mass_direction(rho, shape, masses, voxel, amplitudes):
    """Enclose the exact dyadic shape after a rational mass correction."""
    direction = []
    for density, v, mass, amplitude in zip(rho, shape, masses, amplitudes, strict=True):
        assert not np.any(v[density == 0])
        total = mass/voxel
        summed = sum(Q(float(s)) for s in v.ravel() if s)
        coefficient = amplitude-summed/total
        assert summed+coefficient*total == amplitude*total
        direction.append(Box(v, v)+coefficient*Box(density, density))
    return direction


def trial_directions(hessian, x, masses, voxel):
    """Promote the solver's output to exact binary64 input then remove mass drift."""
    rho = hessian.rho
    result = []
    for i in range(2):
        shape = hessian.coordinates.lift(-x[:, i])*np.sqrt(rho[i].sum())
        amplitudes = [int(i == j) for j in range(2)]
        result.append(exact_mass_direction(rho, shape, masses, voxel, amplitudes))
    return result


def transform_fields(fields, phase):
    """Use a common power of two for the input pairs of real fields."""
    top = max(np.maximum(abs(v.lo), abs(v.hi)).max() for pair in fields for v in pair)
    exponent = frexp(float(top))[1]
    assert BITS-exponent >= 0

    def transform(x):
        center = np.floor(np.ldexp(x.lo, BITS-exponent)).astype(np.int64)
        assert np.max(abs(center)) <= S+1
        width = up(np.ldexp(up(x.hi-x.lo), BITS-exponent))
        error = ceil(float(np.max(width)))+1
        r, z, intrinsic = normalized_dft(center, phase)
        # Every normalized Fourier component of the real input error is
        # bounded by its pointwise maximum, without an extra FFT factor.
        return r, z, intrinsic+error

    return exponent, [[transform(x) for x in pair] for pair in fields]


def add_transforms(left, right):
    return [sum_transform(a, b, 1) for a, b in zip(left, right, strict=True)]


def trial_phi_coefficients(record, tables, classes, transforms, exponent, sinc, voxel):
    mapping = radial_mapping(classes)
    scale = voxel*SIZE**3*Q(2)**(2*exponent)/S
    rho, a, b = transforms
    inputs = (rho, a, b, add_transforms(a, b), add_transforms(rho, a), add_transforms(rho, b))
    quadratics = [table_forms(tables, x, sinc, mapping, len(classes), scale) for x in inputs]
    coefficients = []
    for boxes, reference in zip(zip(*quadratics, strict=True), record["phi_intervals_exact"], strict=True):
        total, qa, qb, mixed, rho_a, rho_b = boxes
        prior = exact_box(reference)
        total = I(max(total.lo, prior.lo), min(total.hi, prior.hi))
        delta_a, delta_b = rho_a-total-qa, rho_b-total-qb
        cross = mixed-qa-qb
        coefficients.append([total, delta_a, delta_b, qa, cross, qb])
    return coefficients


def tail_trial(coefficients, raw, previous, volume, masses):
    first = [[row[1], row[2]] for row in coefficients]
    second = [[2*row[3], row[4], 2*row[5]] for row in coefficients]
    chain = tail_pullback(first, second, previous, masses)
    direct = amplitude_tail_block(coefficients, masses, raw, previous, volume)
    return [I(max(a.lo, b.lo), min(a.hi, b.hi)) for a, b in zip(chain, direct, strict=True)]


def weighted_pair(pair, weights, phase, exponent):
    return [inverse_weight(pair[0], s[0], phase, exponent)+inverse_weight(pair[1], s[1], phase, exponent)
            for s in weights]


def ideal_entry(rho, a, b):
    result = I(0)
    for density, left, right in zip(rho, a, b, strict=True):
        active = density > 0
        exact = Box(density[active], density[active])
        x = Box(left.lo[active], left.hi[active])
        y = Box(right.lo[active], right.hi[active])
        result += (x*y*exact.reciprocal()).total()
    return result


def trial_mass_bounds(rho, trials, fields, aux, wall, tail, masses, voxel):
    n, da, db = fields
    qa, qb, joint = [hard_sphere_wall(n, d, aux, wall)
                     for d in (da, db, [x+y for x, y in zip(da, db, strict=True)])]
    hs = (qa, (joint-qa-qb)/2, qb)
    a, b = trials
    pairs = ((a, a), (a, b), (b, b))
    total = [t+voxel*(h+ideal_entry(rho, u, v)) for t, h, (u, v) in zip(tail, hs, pairs, strict=True)]
    return normalized_mass_block(total, masses, Q(9, 10))


def certify(working, record, point, raw, previous, weights, step, grid, phase, sinc):
    hessian, _ = build_mass_hessian(point, raw, record, previous, working, weights, step, grid)
    _, estimate, _, _, residual, x = reduced_mass_response(hessian, 1.)
    rho = hessian.rho
    voxel = Q(float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"]))
    masses = [Q(m["decimal"]) for m in point["a_cell_sums"]["Ns_exact"]]
    trials = trial_directions(hessian, x, masses, voxel)
    exponent, transforms = transform_fields([[Box(s, s) for s in rho], *trials], phase)
    classes, tables = kernel_tables(working, record, point, raw)
    phi = trial_phi_coefficients(record, tables, classes, transforms, exponent, sinc, voxel)
    volume = Q(point["a_cell_sums"]["V_exact"]["decimal"])
    tail = tail_trial(phi, raw, previous, volume, masses)
    fields = [weighted_pair(s, weights, phase, exponent) for s in transforms]
    n3 = fields[0][3]
    bounds = trial_mass_bounds(rho, trials, fields, wb1_aux(n3), wall_second(n3), tail, masses, voxel)
    for reference, bound in zip((estimate[0, 0], estimate[0, 1], estimate[1, 1]), bounds[:3], strict=True):
        assert bound.lo <= Q(float(reference)) <= bound.hi
    return bounds, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    args = parser.parse_args()
    assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float64).tiny/2 > 0
    check_inverse_example()
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    prev = {p["point"]: p for p in jets["results"] if p["status"] == "regular_local_C2"}
    selected = set(args.points.split(","))
    assert selected <= prev.keys()
    records = [r for r in direct["results"] if r["point"] in selected]
    assert len(records) == len(selected)
    weights, step = fmt_weights()
    phase, sinc, grid = phases(SIZE), sinc_grid(SIZE), spectral_grid()
    with TemporaryDirectory(prefix="cdft-scrda-mass-trial-cert-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            saved = prev[pid]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            bounds, residual = certify(working, record, point, raw, saved, weights, step, grid, phase, sinc)
            print(pid, [(float(v.lo), float(v.hi)) for v in bounds], f"numerical solve residual {residual:.2g}",
                  flush=True)
    print(f"PASS: {len(records)} exact trial blocks satisfy S_trial > 0.9 I")


if __name__ == "__main__":
    main()
