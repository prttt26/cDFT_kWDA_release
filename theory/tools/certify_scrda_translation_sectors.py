"""Certify FCC and inversion sectors and their defect on frozen scRDA tangents.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_translation_sectors.py
Add --inversion to split each FCC character into even and odd sectors.
The original density, weight tables and scalar root enter as archived data.
See reports/scRDA-local-derivatives.md. Lean: none yet for the execution layer.
"""

import argparse
from dataclasses import dataclass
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
from certify_scrda_fourier_complement import (
    FLOOR, choose_comparison, comparison_entries, correct_end_planes, discard_flags, fmt_ranges,
)
from certify_scrda_frozen_mass_block import Box, box, frozen_transform, wall_second, wb1_aux
from certify_scrda_phi import phases, sinc_grid
from certify_scrda_trial_mass_block import transform_fields, weighted_pair
from certify_scrda_trial_residual import (
    HALF_MULTIPLICITY, WIDTH, apply_tail, interval_box, point, sqrt_upper, tail_spectra, wb1_wall_local,
)


HALF = SIZE//2
SHIFTS = [(0, 0, 0), (HALF, HALF, 0), (HALF, 0, HALF), (0, HALF, HALF)]
ORIGINAL_FLOOR = Q(1, 1000)
SYMMETRIC_FLOOR = Q(3, 2500)
INVERSION_FLOOR = Q(27, 20000)
CHANNEL_PARITY = (1, 1, 1, 1, -1, -1, -1, -1, -1, -1)


@dataclass(frozen=True)
class DirectionalBox:
    value: Box
    derivative: Box

    @classmethod
    def constant(cls, x):
        return cls(box(x), point(0))

    def __neg__(self):
        return DirectionalBox(-self.value, -self.derivative)

    def __add__(self, other):
        if not isinstance(other, DirectionalBox):
            other = self.constant(other)
        return DirectionalBox(self.value+other.value, self.derivative+other.derivative)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, DirectionalBox):
            return DirectionalBox(self.value*other, self.derivative*other)
        return DirectionalBox(self.value*other.value,
                              self.derivative*other.value+self.value*other.derivative)

    __rmul__ = __mul__

    def square(self):
        return DirectionalBox(self.value.square(), 2*self.value*self.derivative)


def check_exact_example():
    s = sp.Matrix([[0, 1], [1, 0]])
    t = sp.eye(2)
    a, b, c = sp.symbols("a b c", real=True)
    h = sp.Matrix([[a, b], [b, c]])
    avg = (h+s.T*h*s)/2
    p, m = (t+s)/2, (t-s)/2
    assert p*m == sp.zeros(2) and p*p == p and m*m == m
    assert p*avg*m == sp.zeros(2)
    x, t0, t1, t2, t3 = sp.symbols("x t0 t1 t2 t3", real=True)
    v = 1/(1-x)
    c2 = 6*v**4+t2*v+2*t1*v**2+2*(t0+sp.Rational(1, 2))*v**3
    derivative = sp.diff(c2, x)+sum(sp.diff(c2, t)*d for t, d in ((t0, t1), (t1, t2), (t2, t3)))
    c3 = 24*v**5+t3*v+3*t2*v**2+6*t1*v**3+6*(t0+sp.Rational(1, 2))*v**4
    assert sp.cancel(derivative-c3) == 0
    # Only the dot products and norms of the vector channels enter local WB1.
    v1 = sp.Matrix(sp.symbols("v1:4", real=True))
    v2 = sp.Matrix(sp.symbols("w1:4", real=True))
    invariant = a*(b*c-v1.dot(v2))+t0*(c**3-3*c*v2.dot(v2))
    assert sp.expand(invariant.xreplace({u: -u for u in (*v1, *v2)})-invariant) == 0


def shift(field, offsets):
    return np.roll(field, offsets, axis=(-3, -2, -1))


def move(field, action):
    offsets, invert = action
    if invert:
        field = np.flip(field, axis=(-3, -2, -1))
    return shift(field, offsets)


def average(entry, orbit, parity=1):
    images = []
    for action in orbit:
        image = Box(move(entry.lo, action), move(entry.hi, action))
        images.append(-image if action[1] and parity == -1 else image)
    return sum(images)*Q(1, len(orbit))


def maximum_abs(entry):
    return Q(float(np.max(np.maximum(abs(entry.lo), abs(entry.hi)))))


def symmetric_support(rho, orbit):
    active = rho > 0
    assert all(np.array_equal(active, move(active, g)) for g in orbit)
    assert not np.array_equal(active, shift(active, (HALF, 0, 0)))
    return active


def density_difference(rho, orbit):
    """Difference-first arithmetic avoids cancellation of separately averaged boxes."""
    return [sum(point(a)-point(move(a, g)) for g in orbit[1:])*Q(1, len(orbit)) for a in rho]


def ideal_defect(rho, differences):
    bounds = []
    for a, b in zip(rho, differences, strict=True):
        support = a > 0
        delta = Box(b.lo[support], b.hi[support])
        bounds.append(maximum_abs(delta*point(a[support]).reciprocal()))
    return max(bounds)


def local_defect(fields, delta_fields, effective_w, density_max, orbit, *, include_wall):
    # Enclose the derivative along the entire segment from the group-mean
    # fields to the original fields. The integral encloses L(n)-L(mean n).
    path = []
    for value, delta, parity in zip(fields, delta_fields, CHANNEL_PARITY, strict=True):
        mean = average(value, orbit, parity)
        hull = Box(np.minimum(value.lo, mean.lo), np.maximum(value.hi, mean.hi))
        path.append(DirectionalBox(hull, delta))
    n3 = path[3]
    a, c, c1, c2, c3 = wb1_aux(n3.value, third=True)
    aux = tuple(DirectionalBox(value, slope*n3.derivative)
                for value, slope in ((a, a.square()), (c, c1), (c1, c2), (c2, c3)))
    wall = DirectionalBox.constant(0)
    if include_wall:
        wall_value = wall_second(n3.value)
        wall = DirectionalBox(wall_value, 80*wall_value*n3.derivative)
    error = []
    for i in range(len(fields)):
        unit = [DirectionalBox.constant(int(i == j)) for j in range(len(fields))]
        delta = [v.derivative for v in wb1_wall_local(path, unit, aux, wall)]
        # The Hessian at the mean is equivariant under sign conjugation.
        error.append([maximum_abs(v-average(v, orbit, CHANNEL_PARITY[i]*parity))
                      for v, parity in zip(delta, CHANNEL_PARITY, strict=True)])
    return fmt_defect_from_matrix(error, effective_w, density_max)


def fmt_defect_from_matrix(error, effective_w, density_max):
    # A positive diagonal dominates both signs of the local matrix error.
    scales = [sqrt_upper(sum(maximum_abs(Box(w.lo[j], w.hi[j]))**2 for j in range(2)))
              for w in effective_w]
    diagonal = [sum(max(row[j], error[j][i])*scales[j]/scales[i] for j in range(len(scales)))
                for i, row in enumerate(error)]
    # The positive Fourier comparison's largest eigenvalue is at most its trace.
    trace = sum(w.square()*Q(float(density_max[j]))*diagonal[i]
                for i, spectrum in enumerate(effective_w)
                for j, w in enumerate([Box(spectrum.lo[k], spectrum.hi[k]) for k in range(2)]))
    return maximum_abs(trace)


def weighted_field_norm(fields, rho_bar):
    return sqrt_upper(sum((weight*v.square()).total().hi for weight, v in zip(rho_bar, fields, strict=True)))


def rank_defect(rho_bar, tail, previous, masses, voxel, phase, spectrum, difference_spectrum, orbit):
    u = [m/sum(masses) for m in masses]
    tangent = tail[1]*u[0]+tail[2]*u[1]
    exponent, base = spectrum
    small_exponent, delta = difference_spectrum
    norm = []
    for w in (tail[0], tangent):
        fields = [2*v for v in apply_tail(w, base, phase, exponent)]
        shift_fields = [2*v for v in apply_tail(w, delta, phase, small_exponent)]
        norm.append((weighted_field_norm([average(v, orbit) for v in fields], rho_bar),
                     weighted_field_norm(shift_fields, rho_bar)))
    (f0, df), (g0, dg) = norm
    gt = exact_box(previous["G_t"])
    c = 1/(2*sum(masses)*exact_box(previous["psi1"]))
    a = sum(exact_box(entry) for row in previous["energy_hessian"][2:] for entry in row[2:])
    b = c/(2*gt**2)
    return voxel*(a.absmax()*(2*f0*df+df*df)+2*b.absmax()*(f0*dg+g0*df+df*dg))


def sector_dimensions(active, discard, inversion):
    order = 8 if inversion else 4
    assert int(active.sum()) % order == 0
    size = int(active.sum())//order
    kx = np.arange(SIZE)[:, None, None]
    ky = np.arange(SIZE)[None, :, None]
    kz = np.arange(WIDTH)[None, None, :]
    sector_id = ((kx+ky) % 2)*2+(kx+kz) % 2
    self_pair = ((kx == 0) | (kx == HALF)) & ((ky == 0) | (ky == HALF)) & ((kz == 0) | (kz == HALF))
    # On a self-conjugate mode the inversion x -> -1-x acts by (-1) once
    # for each Nyquist index. Each other conjugate pair supplies one of each sign.
    even = ((kx == HALF).astype(int)+(ky == HALF)+(kz == HALF)) % 2 == 0
    labels = []
    for i in range(4):
        selected = np.where(sector_id == i, discard, 0)
        bad = int(np.sum(selected*HALF_MULTIPLICITY))
        # The zero-mode masses and the symmetrized rank feature live only
        # in the trivial character, including its even inversion sector.
        if inversion:
            even_self = int(selected[self_pair & even].sum())
            odd_self = int(selected[self_pair & ~even].sum())
            paired, remainder = divmod(bad-even_self-odd_self, 2)
            assert not remainder
            bounds = [paired+even_self, paired+odd_self]
        else:
            bounds = [bad]
        for j, bound in enumerate(bounds):
            trivial = i == j == 0
            labels.append((size-2*trivial, bound+trivial))
    assert all(rank < dim for dim, rank in labels)
    return labels


def certify(working, record, profile, raw, previous, weights, effective_w, phase, sinc, inversion):
    rho = frozen_density(profile)
    orbit = [(g, parity) for parity in ((False, True) if inversion else (False,)) for g in SHIFTS]
    active = symmetric_support(rho, orbit)
    voxel = Q(float.fromhex(profile["a_cell_sums"]["cell_measure"]["hex"]))
    masses = [Q(m["decimal"]) for m in profile["a_cell_sums"]["Ns_exact"]]
    differences = density_difference(rho, orbit)
    rho_bar = [average(point(a), orbit) for a in rho]
    peaks = rho.max(axis=(-3, -2, -1))
    exponent, transforms = frozen_transform(rho, phase)
    fields = weighted_pair(transforms, weights, phase, exponent)
    small_exponent, [delta] = transform_fields([differences], phase)
    delta_fields = weighted_pair(delta, weights, phase, small_exponent)
    # For the positive wall use a one-sided relative comparison. Two
    # points of the same orbit differ in n3 by at most twice its deviation
    # from the invariant mean. exp(-s) >= 1-s then gives the discount.
    wall_discount = 160*maximum_abs(delta_fields[3]) if inversion else Q(0)
    assert 0 <= wall_discount < 1
    classes, tables = kernel_tables(working, record, profile, raw)
    tail = tail_spectra(record, profile, raw, previous, tables, classes, sinc)
    gt = exact_box(previous["G_t"])
    ranges = fmt_ranges(fields, wall_scale=1-wall_discount)
    _, comparator = choose_comparison(ranges, effective_w, tail[0], gt, peaks)
    entries = comparison_entries(rho, effective_w, comparator, tail[0], gt)
    labels = sector_dimensions(active, discard_flags(entries), inversion)
    d = ideal_defect(rho, differences)
    fmt = local_defect(fields, delta_fields, effective_w, peaks, orbit, include_wall=not inversion)
    rank = rank_defect(rho_bar, tail, previous, masses, voxel, phase,
                       (exponent, transforms), (small_exponent, delta), orbit)
    return labels, (d, fmt, rank), wall_discount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    parser.add_argument("--inversion", action="store_true")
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
    target = INVERSION_FLOOR if args.inversion else SYMMETRIC_FLOOR
    with TemporaryDirectory(prefix="cdft-scrda-translation-sectors-") as scratch:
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
            labels, defects, wall_discount = certify(working, record, profile, raw, saved, weights,
                                                     effective_w, phase, sinc, args.inversion)
            needed = sum(defects)+(1+defects[0])*ORIGINAL_FLOOR
            print(pid, "sector (dimension, Schur upper)", labels, "defects", [float(v) for v in defects],
                  f"sufficient symmetric floor {float(needed):.9g}",
                  f"wall discount {float(wall_discount):.9g}", flush=True)
            assert needed < target < FLOOR
    kind = "FCC and inversion" if args.inversion else "FCC"
    print(f"PASS: {kind} sector dimensions and perturbation bounds on {len(records)} archived states")


if __name__ == "__main__":
    main()
