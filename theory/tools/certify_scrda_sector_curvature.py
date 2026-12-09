"""Certify fixed-mass CO2 transfer curvature for selected scRDA profiles.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_sector_curvature.py
See reports/scRDA-local-derivatives.md, "Negative ideal-plus-tail directions".
Lean: none yet for this execution layer. Uses archived rho, tables and jets.
"""

from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import frexp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

from audit_scrda_mass_tangent_curvature import SIZE, exact_box, frozen_density, kernel_tables
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_density_hessian_rank import window_features, weighted_polynomial
from certify_scrda_derivatives import I
from certify_scrda_phi import (
    BITS, I64, S, ceilq, class_sums, dyadic_dot, fixed_product, normalized_dft, phases, sinc_grid,
)


AXES = {"asc_01": 0, "desc_05": 0, "asc_20": 1, "asc_25": 1, "asc_30": 2, "desc_50": 1}
PAIR_CLASS = (0, 1, 1, 2)


def symbolic_identities():
    left, right = sp.symbols("N_A N_B", positive=True)
    p = left/(left+right)
    assert sp.simplify(left*(1-p)-right*p) == 0
    ideal = left*(1-p)**2+right*p**2
    assert sp.simplify(ideal-(left+right)*p*(1-p)) == 0
    a, b, c = sp.symbols("B_rr B_rv B_vv")
    plus = a+2*b+c
    minus = a-2*b+c
    assert (plus-minus)/2 == 2*b


def sum_transform(first, second, sign):
    """Sum two normalized integer DFT enclosures, discarding DC exactly."""
    r, z, radius = first
    a, b, rad = second
    maximum = max(int(abs(r).max()), int(abs(z).max()))
    added = max(int(abs(a).max()), int(abs(b).max()))
    assert maximum+added+radius+rad < I64
    real = r+sign*a
    imag = z+sign*b
    real[0, 0, 0] = imag[0, 0, 0] = 0
    return real, imag, radius+rad


def scale_transform(transform, fraction):
    """Multiply by an exact rational in [0,1], represented on the DFT grid."""
    assert 0 <= fraction <= 1
    real, imag, radius = transform
    coefficient = np.array((S*fraction).__floor__(), dtype=np.int64)
    maximum = max(int(abs(real).max()), int(abs(imag).max()))
    # Exact |fraction| <= 1 multiplies the old radius. Coefficient flooring
    # contributes at most maximum/S units, and the fixed product at most four.
    return (fixed_product(real, coefficient), fixed_product(imag, coefficient),
            radius+ceilq(Q(maximum, S))+4)


def read_sector(rho, axis, mass, volume):
    mask_shape = [1, 1, 1]
    mask_shape[axis] = SIZE
    slabs = (np.arange(SIZE)-SIZE//4) % SIZE < SIZE//2
    mask = np.broadcast_to(slabs.reshape(mask_shape), rho.shape)
    inner = sum(map(Q.from_float, rho[mask]))*volume
    outer = sum(map(Q.from_float, rho[~mask]))*volume
    assert inner+outer == mass and min(inner, outer) > 0
    return mask, inner/mass


def table_forms(tables, transforms, sinc, mapping, ncls, scale):
    sums = class_sums(transforms, sinc, mapping, ncls)
    out = []
    for table in tables:
        parts = [dyadic_dot(column, *sums[j]) for column, j in zip(table, PAIR_CLASS, strict=True)]
        center = sum(value for value, _ in parts)*scale
        radius = sum(error for _, error in parts)*scale
        out.append(I(center-radius, center+radius))
    return out


def verify(working, record, point, raw, jets, phase, sinc):
    rho = frozen_density(point)
    volume = Q(float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"]))
    mass = Q(point["a_cell_sums"]["Ns_exact"][1]["decimal"])
    full_mask, fraction = read_sector(rho[1], AXES[record["point"]], mass, volume)
    ideal = mass*fraction*(1-fraction)

    exponent = frexp(float(rho.max()))[1]
    assert BITS-exponent >= 0
    scaled = np.ldexp(rho, BITS-exponent)
    assert scaled.max() <= S and np.isfinite(scaled).all()
    floors = np.floor(scaled).astype(np.int64)
    reference = [normalized_dft(species, phase) for species in floors]
    sector = normalized_dft(floors[1]*full_mask, phase)
    transfer = sum_transform(sector, scale_transform(reference[1], fraction), -1)
    zero = (np.zeros_like(transfer[0]), np.zeros_like(transfer[1]), 0)

    classes, tables = kernel_tables(working, record, point, raw)
    k = np.minimum(np.arange(SIZE), SIZE-np.arange(SIZE))**2
    square = k[:, None, None]+k[None, :, None]+k[None, None, :]
    lookup = np.full(max(classes)+1, -1, dtype=np.int64)
    lookup[classes] = np.arange(len(classes))
    mapping = lookup[square]
    assert mapping.min() >= 0
    scale = volume*SIZE**3*Q(2)**(2*exponent)/S

    def forms(fields):
        return table_forms(tables, fields, sinc, mapping, len(classes), scale)

    v2 = forms((zero, transfer))
    plus = forms((reference[0], sum_transform(reference[1], transfer, +1)))
    minus = forms((reference[0], sum_transform(reference[1], transfer, -1)))
    first = [(a-b)/2 for a, b in zip(plus, minus, strict=True)]
    f_phiphi = [list(map(exact_box, row[2:])) for row in jets["energy_hessian"][2:]]
    features, offset = window_features(record, point, raw, jets)
    weights = features[0]
    centered = weighted_polynomial(weights, [(v.lo+v.hi)/2 for v in v2], offset)
    radius = sum(weighted_polynomial([p], [Q(1)], offset).absmax()*(v.hi-v.lo)/2
                 for p, v in zip(weights, v2, strict=True))
    kernel = (centered+I(-radius, radius))/(ideal*exact_box(jets["G_t"]))
    correction = sum(
        f_phiphi[i][j]*a*b for i, a in enumerate(first) for j, b in enumerate(first)
    )/ideal
    return kernel, correction, 1+kernel+correction


def main():
    symbolic_identities()
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    report = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert report["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    jets = {r["point"]: r for r in report["results"] if r["status"] == "regular_local_C2"}
    records = [r for r in direct["results"] if r["point"] in AXES]
    assert len(records) == len(AXES) and set(AXES) <= jets.keys()
    phase, sinc = phases(SIZE), sinc_grid(SIZE)

    def display(box):
        return f"[{float(box.lo):+.10g}, {float(box.hi):+.10g}]"

    with TemporaryDirectory(prefix="cdft-scrda-sector-") as scratch:
        working = Path(scratch)/"full"
        for rec, point, raw, _ in verified_archive_records(direct, working, records):
            pid = rec["point"]
            assert jets[pid]["point_sha256"] == rec["point_sha256"]
            assert jets[pid]["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            weighted, correction, total = verify(working, rec, point, raw, jets[pid], phase, sinc)
            print(pid, "xyz"[AXES[pid]], "weighted", display(weighted),
                  "implicit", display(correction), "ideal+tail", display(total), flush=True)
            assert total.hi-total.lo < Q("0.01")
            if pid in ("asc_01", "desc_05"):
                assert total.lo > Q("0.99")
            else:
                assert total.hi < Q("-0.70") and correction.absmax() < Q("0.00001")
    print(f"PASS: exact discrete ideal-plus-tail sector curvature on {len(records)} archived points")


if __name__ == "__main__":
    main()
