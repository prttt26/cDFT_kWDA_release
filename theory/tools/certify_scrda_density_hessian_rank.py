"""Certify the rank of the scRDA Hessian correction on density coordinates.

See reports/scRDA-local-derivatives.md, "Rank on the archived density grids".
Run: python -B tools/certify_scrda_density_hessian_rank.py
"""

from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import frexp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import audit_scrda_polynomials as audit
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_derivatives import I
from certify_scrda_phi import S, phases


SIZE = 52
MODES = (2, 4, 6)
PROFILE_SCALE = 1 << 45


def real_fourier_modes(profile, cosine):
    tokens = profile.read_bytes().split()
    assert tuple(map(int, tokens[:4])) == (SIZE, SIZE, SIZE, 2)
    density = np.array(tokens[4:], dtype=np.float64).reshape(2, SIZE, SIZE, SIZE)
    assert np.isfinite(density).all() and density.min() >= 0
    exponent = frexp(float(density.max()))[1]
    assert exponent <= 45 and SIZE**3*PROFILE_SCALE < 1 << 63
    scaled = np.ldexp(density, 45-exponent)
    assert scaled.max() <= PROFILE_SCALE
    # Sum the truncated integers along the two transverse axes without rounding.
    marginals = np.floor(scaled).astype(np.int64).sum(axis=(2, 3))
    denominator = PROFILE_SCALE*SIZE**3
    density_boxes = [[I(Q(int(value), denominator), Q(int(value)+SIZE**2, denominator))
                      for value in species] for species in marginals]
    rows = {}
    for mode in MODES:
        phase_boxes = [I(Q(int(value), S), Q(int(value)+1, S)) for value in cosine[mode]]
        rows[mode] = [sum((a*b for a, b in zip(species, phase_boxes, strict=True)), I(0))
                      for species in density_boxes]
    return rows


def window_features(record, point, raw, previous):
    root = audit.ieee(raw["cell"]["x"])
    radius = Q(record["root_error_abs_upper_exact"])
    assert [root-radius, root+radius] == list(map(Q, previous["root_interval_exact"]))
    masses = [Q(value["decimal"]) for value in point["a_cell_sums"]["Ns_exact"]]
    fraction = [mass/sum(masses) for mass in masses]
    values, slopes = [], []
    for i, axis in enumerate(raw["window"]["axes"]):
        nodes = list(map(audit.ieee, axis["nodes"]))
        x, error = root*fraction[i], radius*fraction[i]
        assert nodes[0] < x-error < x+error < nodes[-1]
        assert all(not x-error <= node <= x+error for node in nodes)
        polys = audit.hermite_axis(nodes, Q(1), x)[0]
        affine = [x, fraction[i]]
        values.append([audit.compose(poly, affine) for poly in polys])
        slopes.append([audit.compose(audit.derivative(poly), affine) for poly in polys])
    features = [[audit.mul(a, b) for b in y for a in x]
                for x, y in [(values[0], values[1]), (slopes[0], values[1]), (values[0], slopes[1])]]
    return features, I(-radius, radius)


def weighted_polynomial(weights, symbols, root_offset):
    combined = [Q(0)]
    for polynomial, symbol in zip(weights, symbols, strict=True):
        combined = audit.add(combined, audit.scale(polynomial, symbol))
    out = I(0)
    for coefficient in reversed(combined):
        out = out*root_offset+coefficient
    return out


def kernel_columns(working, record, point, raw):
    assert not raw["cell"]["masked"]
    grid = raw["grid"]
    assert all(grid[key] == SIZE for key in ("nx", "ny", "nz"))
    assert grid["dx"] == grid["dy"] == grid["dz"]
    assert grid["field_layout"] == "index(k, s) = s*n + k, k = (ix*ny + iy)*nz + iz (z fastest)"
    keys = raw["kernel_classes"]["keys"]
    assert len(keys) % 3 == 0 and all(key == -1 for i, key in enumerate(keys) if i % 3)
    radial = keys[::3]
    assert len(radial) == len(set(radial))
    indices = {mode: radial.index(mode**2) for mode in MODES}
    columns = {mode: ([], []) for mode in MODES}
    refs = point["b_Phi"]["tables"]
    assert len(refs) == 25
    hashes = record["table_sha256"]

    def checked_table(name):
        path = Path("tables")/Path(name).name
        data = (working/path).read_bytes()
        assert sha256(data).hexdigest() == hashes[path.as_posix()]
        return json.loads(data)

    class_ref = None
    for m, ref in enumerate(refs):
        table = checked_table(ref)
        if class_ref is None:
            class_ref = table["kclasses_ref"]
            assert checked_table(class_ref)["keys"] == keys
        assert table["kclasses_ref"] == class_ref
        node = raw["window"]["node_rho"][2*m:2*m+2]
        assert list(map(audit.ieee, table["node_rho"]["hex"])) == list(map(audit.ieee, node))
        assert table["pair_order"] == "values[(i*ns + j)] is the list over classes c = 0..ncls-1"
        cross_01, cross_10, diagonal = (col["hex"] for col in table["values"][1:])
        for mode, index in indices.items():
            columns[mode][0].append((audit.ieee(cross_01[index])+audit.ieee(cross_10[index]))/2)
            columns[mode][1].append(audit.ieee(diagonal[index]))
    return columns


def witness_rows(columns, features, root_offset, fourier):
    rows = []
    for mode, (cross, diagonal) in columns.items():
        # Keep the cancellation between kernel tables before enclosing the root.
        rows.append([weighted_polynomial(weights, cross, root_offset)*fourier[mode][0]
                     + weighted_polynomial(weights, diagonal, root_offset)*fourier[mode][1]
                     for weights in features])
    return rows


def determinant_lower(rows):
    scales = [max(entry.absmax() for entry in column) for column in zip(*rows, strict=True)]
    assert all(scale > 0 for scale in scales)
    a, b, c = ([value/scale for value, scale in zip(row, scales, strict=True)] for row in rows)
    det = a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    assert not det.lo <= 0 <= det.hi
    return min(abs(det.lo), abs(det.hi))


def main():
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    report = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert report["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    regular = {entry["point"]: entry for entry in report["results"] if entry["status"] == "regular_local_C2"}
    records = [rec for rec in direct["results"] if rec["point"] in regular]
    assert len(records) == len(regular) == 81
    cosine, _ = phases(SIZE)
    bounds = []
    with TemporaryDirectory(prefix="cdft-scrda-density-rank-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            point_id = record["point"]
            profile = Path(point["provenance"]["profile"]["path"])
            features, root_offset = window_features(record, point, raw, regular[point_id])
            fourier = real_fourier_modes(profile, cosine)
            columns = kernel_columns(working, record, point, raw)
            bound = determinant_lower(witness_rows(columns, features, root_offset, fourier))
            bounds.append((bound, point_id))
            print(f"{point_id}: scaled 3x3 determinant bound approximately {float(bound):.6g}", flush=True)
    smallest, point_id = min(bounds)
    assert smallest > Q("0.007")
    print(f"PASS: all {len(bounds)} density ranks; minimum scaled bound about {float(smallest):.8g} at {point_id}")


if __name__ == "__main__":
    main()
