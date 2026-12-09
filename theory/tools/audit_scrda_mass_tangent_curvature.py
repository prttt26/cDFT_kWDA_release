"""Measure the scRDA fixed-mass Hessian correction in the ideal metric.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/audit_scrda_mass_tangent_curvature.py
Use --points asc_25,desc_05 for a subset of the 81 smooth archive points.
The Gram identity is exact. FFT and midpoint archive estimates are numerical.
See reports/scRDA-local-derivatives.md. Lean: none yet for the Gram reduction.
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

from audit_scrda_polynomials import ieee
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_density_hessian_rank import SIZE, window_features
from certify_scrda_derivatives import I


def check_gram_identity():
    """Exact example with pinned vacuum entries and separate species masses."""
    et, ett, gt, gtt = sp.symbols("E_t E_tt G_t G_tt", nonzero=True)
    c = 1/(2*et)
    ct = -c*ett/et
    r_prime = c/gt
    r_second = (2*ct*r_prime-gtt*r_prime**2)/gt
    direct = ett*r_prime**2+et*r_second
    assert sp.simplify(direct+r_prime**2*(ett+et*gtt/gt)) == 0
    direct_mixed = et*c*r_prime/gt
    assert sp.simplify(direct_mixed-c/(2*gt**2)) == 0

    rho = sp.Matrix([2, 3, 0, 1, 4, 3])
    fields = sp.Matrix([[0, 1], [2, -1], [3, 8], [4, 2], [1, 3], [0, 1]])
    p = sp.zeros(6, 3)
    for col, (i, j) in enumerate([(0, 1), (3, 5), (4, 5)]):
        p[i, col], p[j, col] = 1, -1
    ideal = p.T*sp.diag(*[1/r if r else 0 for r in rho])*p
    lifting = p*ideal.inv()*p.T
    for a in (0, 3):
        indices = list(range(a, a+3))
        r = rho.extract(indices, [0])
        assert lifting.extract(indices, indices) == sp.diag(*r)-r*r.T/sum(r)
    gram = fields.T*lifting*fields
    assert gram.is_positive_definite
    h, b = sp.symbols("h b", real=True, nonzero=True)
    m = sp.Matrix([[h, b], [b, 0]])
    full = ideal+p.T*fields*m*fields.T*p
    q = sp.simplify(full.det()/ideal.det())
    assert sp.expand(q-(1+h*gram[0, 0]+2*b*gram[0, 1]-b*b*gram.det())) == 0
    # The inverse on the mass-tangent coordinates.
    m = m.subs({h: -1, b: sp.Rational(1, 8)})
    inverse = ideal.inv()
    x = p.T*fields
    woodbury = inverse-inverse*x*(m.inv()+gram).inv()*x.T*inverse
    assert woodbury == (ideal+x*m*x.T).inv()
    print("PASS: exact constrained ideal Gram, inertia determinant and inverse identities", flush=True)


def spectral_grid():
    k = np.rint(np.fft.fftfreq(SIZE)*SIZE).astype(int)
    l = np.arange(SIZE//2+1)
    square = k[:, None, None]**2+k[None, :, None]**2+l[None, None, :]**2
    sinc = np.sinc(k/SIZE)
    form = sinc[:, None, None]*sinc[None, :, None]*np.sinc(l/SIZE)[None, None, :]
    return square, form


def kernel_tables(working, record, point, raw):
    """Read the pinned radial classes and pair symbols in their original order."""
    def checked_table(name):
        path = Path("tables")/Path(name).name
        data = (working/path).read_bytes()
        assert sha256(data).hexdigest() == record["table_sha256"][path.as_posix()]
        return json.loads(data)

    grid = raw["grid"]
    assert not raw["cell"]["masked"]
    assert all(grid[key] == SIZE for key in ("nx", "ny", "nz"))
    assert grid["dx"] == grid["dy"] == grid["dz"]
    assert grid["field_layout"] == "index(k, s) = s*n + k, k = (ix*ny + iy)*nz + iz (z fastest)"
    keys = raw["kernel_classes"]["keys"]
    radial = keys[::3]
    assert len(keys) == 3*len(set(radial)) and all(key == -1 for i, key in enumerate(keys) if i % 3)
    tables = point["b_Phi"]["tables"]
    assert len(tables) == 25
    class_ref = checked_table(tables[0])["kclasses_ref"]
    assert checked_table(class_ref)["keys"] == keys
    columns = []
    for m, ref in enumerate(tables):
        table = checked_table(ref)
        assert table["kclasses_ref"] == class_ref
        assert list(map(ieee, table["node_rho"]["hex"])) == list(
            map(ieee, raw["window"]["node_rho"][2*m:2*m+2])
        )
        assert table["pair_order"] == "values[(i*ns + j)] is the list over classes c = 0..ncls-1"
        columns.append([col["hex"] for col in table["values"]])
    return radial, columns


def kernel_symbols(working, record, point, raw, coefficients, fourier):
    """Symmetric, cell-averaged symbols of the given kernel combinations."""
    radial, columns = kernel_tables(working, record, point, raw)
    values = np.array([[list(map(float.fromhex, col)) for col in table] for table in columns])
    values = values.reshape(len(columns), 2, 2, len(radial))
    values = (values+values.swapaxes(1, 2))/2
    square, form = fourier
    lookup = np.full(max(radial)+1, -1, dtype=int)
    lookup[radial] = np.arange(len(radial))
    index = lookup[square]
    assert index.min() >= 0
    return np.einsum("lm,mijc->lijc", coefficients, values)[..., index]*form


def kernel_fields(spec, rho):
    """Fréchet derivative fields with the cell-volume inner product."""
    rhohat = np.fft.rfftn(rho, axes=(1, 2, 3))
    rhohat[:, 0, 0, 0] = 0
    return 2*np.fft.irfftn(np.einsum("lijxyz,jxyz->lixyz", spec, rhohat),
                         s=(SIZE,)*3, axes=(2, 3, 4))


def exact_box(box):
    return I(*map(Q, box))


def midpoint(box):
    return float((box.lo+box.hi)/2)


def correction_data(point, raw, record, previous):
    basis, offset = window_features(record, point, raw, previous)
    masses = [Q(v["decimal"]) for v in point["a_cell_sums"]["Ns_exact"]]
    composition = [species/sum(masses) for species in masses]
    weights = [[poly[0] for poly in row] for row in basis]
    coeffs = [weights[0], [composition[0]*a+composition[1]*b
                          for a, b in zip(*weights[1:], strict=True)]]
    assert list(map(sum, coeffs)) == [1, 0]
    coeffs = np.array(coeffs, dtype=float)
    mass = np.array(masses, dtype=float)
    jacobian = exact_box(previous["G_t"])
    c = 1/(2*sum(masses)*exact_box(previous["psi1"]))
    phi_hess = [[exact_box(hij) for hij in row[2:]] for row in previous["energy_hessian"][2:]]
    h = sum(sum(row) for row in phi_hess)
    b = c/(2*jacobian**2)
    small = np.array([[midpoint(h), midpoint(b)], [midpoint(b), 0]])

    def eval_poly(poly):
        result = I(0)
        for coefficient in reversed(poly):
            result = result*offset+coefficient
        return result

    values, d0, d1 = [list(map(eval_poly, row)) for row in basis]
    tangent = [composition[0]*x+composition[1]*y for x, y in zip(d0, d1, strict=True)]
    for i, row in enumerate(phi_hess):
        for j in range(i, len(row)):
            compressed = h*values[i]*values[j]+b*(values[i]*tangent[j]+tangent[i]*values[j])
            assert max(compressed.lo, row[j].lo) <= min(compressed.hi, row[j].hi)
    return mass, coeffs, small


def frozen_density(point):
    tokens = Path(point["provenance"]["profile"]["path"]).read_bytes().split()
    assert tuple(map(int, tokens[:4])) == (SIZE, SIZE, SIZE, 2)
    rho = np.array(tokens[4:], dtype=np.float64).reshape(2, SIZE, SIZE, SIZE)
    assert np.isfinite(rho).all() and rho.min() >= 0
    return rho


def evaluate(working, record, point, raw, previous, fourier):
    rho = frozen_density(point)
    volume = float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"])
    mass, coeffs, small = correction_data(point, raw, record, previous)
    np.testing.assert_allclose(rho.sum(axis=(1, 2, 3))*volume, mass, atol=0, rtol=2e-14)
    spec = kernel_symbols(working, record, point, raw, coeffs, fourier)
    fields = kernel_fields(spec, rho).reshape(2, 2, -1)
    rho = rho.reshape(2, -1)
    mean = volume*np.einsum("ip,lip->li", rho, fields)/mass
    centered = fields-mean[:, :, None]
    gram = volume*np.einsum("ip,lip,mip->lm", rho, centered, centered)
    chol = np.linalg.cholesky(gram)
    eigenvalues = np.linalg.eigvalsh(chol.T@small@chol)
    assert eigenvalues[0] < 0 < eigenvalues[1]
    determinant = 1+np.trace(small@gram)+np.linalg.det(small)*np.linalg.det(gram)
    np.testing.assert_allclose(determinant, np.prod(1+eigenvalues), atol=0, rtol=2e-12)
    return eigenvalues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", help="comma-separated smooth point IDs")
    args = parser.parse_args()
    check_gram_identity()
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    report = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert report["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    regular = {entry["point"]: entry for entry in report["results"] if entry["status"] == "regular_local_C2"}
    assert len(regular) == 81
    chosen = regular.keys() if args.points is None else args.points.split(",")
    assert len(chosen) == len(set(chosen)) and set(chosen) <= regular.keys()
    records = [rec for rec in direct["results"] if rec["point"] in chosen]
    fourier = spectral_grid()
    negative, positive = [], []
    with TemporaryDirectory(prefix="cdft-scrda-ideal-curvature-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            lo, hi = evaluate(working, record, point, raw, regular[pid], fourier)
            negative.append((-lo, pid))
            positive.append((hi, pid))
            print(f"{pid}: negative={lo:+.9g}, positive={hi:+.9g}", flush=True)
    print(f"PASS: {len(records)} points; |negative| min={min(negative)},"
          f" median={np.median([value for value, _ in negative]):.9g}, max={max(negative)};"
          f" positive max={max(positive)}")


if __name__ == "__main__":
    main()
