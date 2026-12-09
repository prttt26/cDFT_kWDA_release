"""Bound the fixed-mass wall threshold at two frozen scRDA profiles.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_wall_amplitude.py
The numerical eigensolver chooses a trial direction. Integer Fourier and
interval evaluations certify that exact mass-corrected direction.
See reports/scRDA-local-derivatives.md. Lean: frozen_curvature_transfer.lean
for the scalar transfers.
"""

import argparse
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import ceil, factorial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from audit_scrda_mass_tangent_curvature import SIZE, exact_box, frozen_density, kernel_tables, spectral_grid
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import build
from audit_scrda_wall_threshold import POINTS, smallest_candidates
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_derivatives import I
from certify_scrda_fourier_complement import correct_end_planes
from certify_scrda_frozen_mass_block import (
    Box, check_archived_wall_model, down, hard_sphere_wall, radial_mapping, tail_pullback, up,
    wall_second, wb1_aux,
)
from certify_scrda_phi import S, phases, sinc_grid
from certify_scrda_sector_curvature import table_forms
from certify_scrda_trial_mass_block import (
    add_transforms, exact_mass_direction, ideal_entry, transform_fields, weighted_pair,
)
from certify_scrda_trial_residual import TANGENT_FLOORS


TEST_SCALES = {"asc_30": Q("0.102"), "desc_50": Q("0.156")}


def raised_threshold_scale():
    """Enclose exp(-80(0.73-0.70)) by inverting a positive Taylor enclosure."""
    x = Q(12, 5)
    series = sum(x**i/factorial(i) for i in range(17))
    assert 0 < x/18 < 1
    remainder = x**17/factorial(17)/(1-x/18)
    return I(1/(series+remainder), 1/series)


def tangent_tail(working, record, point, raw, previous, rho_hat, v_hat, exponent, sinc, voxel):
    classes, tables = kernel_tables(working, record, point, raw)
    mapping = radial_mapping(classes)
    scale = voxel*SIZE**3*Q(2)**(2*exponent)/S
    quadratic = table_forms(tables, v_hat, sinc, mapping, len(classes), scale)
    displaced = table_forms(tables, add_transforms(rho_hat, v_hat), sinc, mapping, len(classes), scale)
    baseline = list(map(exact_box, record["phi_intervals_exact"]))
    zero = I(0)
    first = [(m-r-q, zero) for m, r, q in zip(displaced, baseline, quadratic, strict=True)]
    second = [(2*q, zero, zero) for q in quadratic]
    return tail_pullback(first, second, previous, (0, 0))[0]


def maximum_wall_action(rho, weights, wall):
    """Bound the ideal-metric wall form by Parseval on the nonzero modes."""
    [packing] = correct_end_planes(weights[3:4])
    peaks = rho.max(axis=(-3, -2, -1))[:, None, None, None]
    mode_gain = packing.square()*Box(peaks, peaks)
    gain = up(mode_gain.hi[0]+mode_gain.hi[1])
    gain[0, 0, 0] = 0.
    return Q(float(gain.max()))*Q(float(wall.hi.max()))


def certify(working, record, point, raw, previous, weights, step, phase, sinc):
    pid = record["point"]
    alpha = TEST_SCALES[pid]
    numerical = build(point, raw, record, previous, working, weights, step, spectral_grid())
    candidate, *_ = smallest_candidates(numerical, float(alpha), np.random.default_rng(240))
    rho = frozen_density(point)
    voxel = Q(float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"]))
    masses = [Q(x["decimal"]) for x in point["a_cell_sums"]["Ns_exact"]]
    direction = exact_mass_direction(rho, numerical.coordinates.lift(candidate.direction),
                                     masses, voxel, (0, 0))
    exponent, (rho_hat, v_hat) = transform_fields([[Box(x, x) for x in rho], direction], phase)
    background, variation = [weighted_pair(x, weights, phase, exponent) for x in (rho_hat, v_hat)]
    ideal = ideal_entry(rho, direction, direction)*voxel
    assert ideal.lo > 0
    weight = wall_second(background[3])
    wall = (weight*variation[3].square()).total()*voxel
    wb1 = hard_sphere_wall(background, variation, wb1_aux(background[3]), Box(0, 0))*voxel
    tail = tangent_tail(working, record, point, raw, previous, rho_hat, v_hat, exponent, sinc, voxel)
    off, unit_wall = (ideal+wb1+tail)/ideal, wall/ideal
    assert off.hi < 0 and unit_wall.lo > 0
    requirement = -off/unit_wall
    adverse = off+alpha*unit_wall
    raised = off+raised_threshold_scale()*unit_wall
    assert adverse.hi < 0 and raised.hi < 0
    wall_norm = maximum_wall_action(rho, weights, weight)
    floor = TANGENT_FLOORS[pid]
    stable = Q(ceil(10**6*(1-floor/wall_norm))+1, 10**6)
    assert alpha < stable <= 1 and floor-(1-stable)*wall_norm > 0
    print(f"{pid} sufficient alpha {float(stable):.6f}, wall norm upper {up(float(wall_norm))}", flush=True)
    for label, interval in (("no wall", off), ("unit wall", unit_wall),
                            ("trial wall requirement", requirement),
                            (f"curvature at alpha {float(alpha)}", adverse),
                            ("curvature at threshold 0.73", raised)):
        print(f"{pid} {label} [{down(float(interval.lo))}, {up(float(interval.hi))}]", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", choices=POINTS)
    args = parser.parse_args()
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets_path = DIRECT.with_name("scrda_derivative_100.json.gz")
    jets = json.loads(gzip.decompress(jets_path.read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    previous = {p["point"]: p for p in jets["results"] if p["status"] == "regular_local_C2"}
    selected = (args.point,) if args.point else POINTS
    records = [r for r in direct["results"] if r["point"] in selected]
    assert len(records) == len(selected)
    weights, step = fmt_weights()
    phase, sinc = phases(SIZE), sinc_grid(SIZE)
    with TemporaryDirectory(prefix="cdft-scrda-wall-amplitude-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            saved = previous[record["point"]]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            check_archived_wall_model(point, raw, step)
            certify(working, record, point, raw, saved, weights, step, phase, sinc)
    print(f"PASS: two-sided frozen wall-threshold bounds on {len(records)} archived profiles")


if __name__ == "__main__":
    main()
