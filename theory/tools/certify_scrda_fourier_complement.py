"""Certify positive curvature on a Fourier-restricted scRDA tangent space.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_fourier_complement.py
Uses archived spectra, integer Fourier enclosures, and local interval WB1
plus wall jets. See reports/scRDA-local-derivatives.md. Lean: none yet.
"""

import argparse
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

from audit_scrda_mass_tangent_curvature import SIZE, exact_box, frozen_density, kernel_tables
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import DEFAULT
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_frozen_mass_block import Box, frozen_transform, wall_second, wb1_aux
from certify_scrda_phi import phases, sinc_grid
from certify_scrda_trial_mass_block import weighted_pair
from certify_scrda_trial_residual import (
    HALF_MULTIPLICITY, WIDTH, interval_box, part, point, tail_spectra, wb1_wall_local,
)


FLOOR = Q(1, 100)


def check_exact_example():
    x, y, a, b, c, s = sp.symbols("x y a b c s", real=True)
    local = a*x*x+2*b*x*y+c*y*y
    diagonal = (a-b*s)*x*x+(c-b/s)*y*y
    assert sp.cancel(local-diagonal-b*(s*x+y)**2/s) == 0
    # A positive block gives the exact Schur remainder.
    t = sp.Matrix([x, y])
    matrix = sp.Matrix([[a, b], [b, c]])
    assert sp.cancel((t.T*matrix*t)[0]-a*(x+b*y/a)**2-(c-b*b/a)*y*y) == 0


def fmt_ranges(fields, *, wall_scale=Q(1)):
    """Local interval diagonal minima and off-diagonal deviations."""
    aux, wall = wb1_aux(fields[3]), wall_second(fields[3])
    if wall_scale != 1:
        wall = wall*wall_scale
    entry = []
    for i in range(len(fields)):
        unit = [point(int(i == j)) for j in range(len(fields))]
        column = wb1_wall_local(fields, unit, aux, wall)
        entry.append([(Q(float(np.min(v.lo))), Q(float(np.max(v.hi)))) for v in column])
    n = len(entry)
    reference = [[Q(0)]*n for _ in range(n)]
    error = [[Q(0)]*n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            lo = min(entry[i][j][0], entry[j][i][0])
            hi = max(entry[i][j][1], entry[j][i][1])
            anchor = (lo+hi)/2 if (i < 4) == (j < 4) else Q(0)
            reference[i][j] = reference[j][i] = anchor
            error[i][j] = error[j][i] = max(abs(lo-anchor), abs(hi-anchor))
    return [entry[i][i][0] for i in range(n)], reference, error


def choose_comparison(ranges, effective_w, tail, gt, density_max):
    """Choose scales numerically, then build the exact diagonal-dominance bound."""
    diagonal, anchor, deviations = ranges
    w = np.array([(x.lo+x.hi)/2 for x in effective_w])
    channel_energy = np.sum(w**2*density_max[None, :, None, None, None], axis=1)
    kxy = np.minimum(np.arange(SIZE), SIZE-np.arange(SIZE))
    kz = np.arange(WIDTH)
    bands = kxy[:, None, None]**2+kxy[None, :, None]**2+kz[None, None, :]**2
    choices = [(None, np.sqrt(np.max(np.sum(w**2, axis=1), axis=(-3, -2, -1))))]
    for cutoff in (0, 10, 15, 20, 24, 28, 32, 36):
        choices.append((cutoff, np.sqrt(channel_energy[:, bands >= cutoff**2].mean(axis=1))))
    e = np.array(deviations, dtype=float)
    kernel = (tail.lo+tail.hi)/float(gt.lo+gt.hi)
    channels = np.einsum("aixyz,ajxyz->aijxyz", w, w)
    base = kernel+np.einsum("aixyz,ab,bjxyz->ijxyz", w, np.array(anchor, dtype=float), w, optimize=True)
    for i in range(2):
        base[i, i] += float(1-FLOOR)/density_max[i]
    estimates = []
    for cutoff, scale in choices:
        assert np.all(scale > 0)
        diag = np.array(diagonal, dtype=float)-(e@scale)/scale
        spectrum = base+np.einsum("a,aijxyz->ijxyz", diag, channels)
        eigen = np.linalg.eigvalsh(np.moveaxis(spectrum, (0, 1), (-2, -1)))
        count = np.sum((eigen <= 0)*HALF_MULTIPLICITY[None, None, :, None])
        estimates.append(count)
    cutoff, numerical = choices[int(np.argmin(estimates))]
    scales = [Q(float(x)) for x in numerical]
    comparison = [v.copy() for v in anchor]
    for i in range(len(scales)):
        comparison[i][i] = diagonal[i]-sum(deviations[i][j]*scales[j]/scales[i] for j in range(len(scales)))
    return cutoff, comparison


def negate_xy(array):
    idx = (-np.arange(SIZE)) % SIZE
    return array[..., idx[:, None], idx[None, :], :]


def correct_end_planes(weights):
    """Effective real-transform symbols on kz=0/Nyquist."""
    output = []
    for i, symbol in enumerate(weights):
        vector = i >= 4
        assert not np.any(symbol.real if vector else symbol.imag)
        component = symbol.imag if vector else symbol.real
        partner = negate_xy(component)
        planes = [0, WIDTH-1]
        corrected = (point(component[..., planes])
                     + (-1 if vector else 1)*point(partner[..., planes]))*Q(1, 2)
        enclosure = point(component)
        enclosure.lo = enclosure.lo.copy()
        enclosure.hi = enclosure.hi.copy()
        enclosure.lo[..., planes] = corrected.lo
        enclosure.hi[..., planes] = corrected.hi
        output.append(enclosure)
    return output


def comparison_entries(rho, effective_w, comparison, tail, gt):
    entries = []
    n = len(effective_w)
    for i, j in ((0, 0), (0, 1), (1, 1)):
        hard_sphere = sum(part(effective_w[a], i)*part(effective_w[b], j)*comparison[a][b]
                          for a in range(n) for b in range(n) if comparison[a][b])
        value = hard_sphere+part(tail, (i, j))*interval_box(1/gt)
        if i == j:
            max_density = Q(float(rho[i].max()))
            value = value+(1-FLOOR)/max_density
        entries.append(value)
    return entries


def symmetric_end_flags(flags):
    planes = [0, WIDTH-1]
    result = flags.copy()
    result[..., planes] &= negate_xy(flags)[..., planes]
    return result


def discard_flags(entries):
    a, b, c = entries
    all_positive = symmetric_end_flags((a.lo > 0) & ((a*c-b.square()).lo > 0))
    any_positive = (a.lo > 0) | (c.lo > 0)
    positive_mixed = np.maximum(b.lo, -b.hi)
    for ratio in (Q(1, 4), Q(1, 2), Q(1), Q(2), Q(4)):
        tested = a+2*ratio*point(positive_mixed)+ratio*ratio*c
        any_positive |= tested.lo > 0
    # A mixed vector must use the same sign and ratio at conjugate modes.
    # Their effective comparison symbols enclose the same real entries.
    any_positive = symmetric_end_flags(any_positive)
    discard = np.where(all_positive, 0, np.where(any_positive, 1, 2))
    discard[0, 0, 0] = 0  # The two fixed-mass constraints already remove DC.
    return discard


def codimension_bound(entries):
    discard = discard_flags(entries)
    counts = [int(np.sum((discard == i)*HALF_MULTIPLICITY)) for i in (1, 2)]
    return counts[0]+2*counts[1]+1, counts  # One more constraint annihilates the rank correction.


def certify(working, record, profile, raw, previous, weights, effective_w, phase, sinc):
    rho = frozen_density(profile)
    exponent, transform = frozen_transform(rho, phase)
    fields = weighted_pair(transform, weights, phase, exponent)
    ranges = fmt_ranges(fields)
    classes, tables = kernel_tables(working, record, profile, raw)
    radii = tail_spectra(record, profile, raw, previous, tables, classes, sinc)
    gt = exact_box(previous["G_t"])
    assert gt.lo > 0
    selected, comparison = choose_comparison(ranges, effective_w, radii[0], gt, rho.max(axis=(-3, -2, -1)))
    entries = comparison_entries(rho, effective_w, comparison, radii[0], gt)
    dimension = int(np.count_nonzero(rho))-2
    codim, counts = codimension_bound(entries)
    assert codim < dimension
    return dimension, codim, counts, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    args = parser.parse_args()
    assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float64).tiny/2 > 0
    check_exact_example()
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
    effective_w = correct_end_planes(weights)
    phase, sinc = phases(SIZE), sinc_grid(SIZE)
    with TemporaryDirectory(prefix="cdft-scrda-fourier-complement-") as scratch:
        working = Path(scratch)/"full"
        for record, profile, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            saved = prev[pid]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == profile["provenance"]["export_run"]["raw_export_sha256"]
            assert float.fromhex(raw["grid"]["dx"]) == step
            path = Path(profile["provenance"]["profile"]["path"])
            log = path.with_name(f"log{path.stem[2:]}.txt").read_text()
            assert "HS_functional = 0 (White-Bear I), HS_form = 0 (vector)" in log
            assert "--n3-wall 0.7 80 " in log.splitlines()[0]
            dimension, codim, counts, choice = certify(working, record, profile, raw, saved, weights, effective_w,
                                                       phase, sinc)
            print(pid, "tangent", dimension, "discard 1/2", counts,
                  "codimension upper", codim, "positive subspace lower", dimension-codim,
                  "RMS cutoff", choice, flush=True)
    print(f"PASS: Fourier complement floor A >= 0.01 I at {len(records)} frozen states")


if __name__ == "__main__":
    main()
