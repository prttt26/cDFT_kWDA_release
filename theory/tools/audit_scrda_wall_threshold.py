"""Bracket frozen scRDA wall-amplitude crossings with matrix-free Ritz tests.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/audit_scrda_wall_threshold.py
Only frozen-state curvatures are evaluated. The positive Ritz tests are
numerical sign estimates, not lower bounds on the full operator spectrum.
See reports/scRDA-local-derivatives.md. Lean: none yet for this replay.
"""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh
import sympy as sp

from audit_scrda_mass_tangent_curvature import spectral_grid
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import build, check_sector
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_phi import phases, sinc_grid


POINTS = ("asc_30", "desc_50")
WIDTH = 1/64


@dataclass
class Candidate:
    value: float
    residual: float
    direction: np.ndarray


def check_exact_examples():
    alpha, x, y = sp.symbols("alpha x y", real=True)
    # One negative direction in the range of the wall and a positive null direction.
    h0 = sp.diag(-2, 1)
    wall = sp.diag(4, 0)
    q = sp.Matrix([x, y])
    assert (h0+wall*sp.Rational(1, 2)).is_positive_semidefinite
    assert sp.expand((q.T*(h0+alpha*wall)*q)[0]-(4*(alpha-sp.Rational(1, 2))*x*x+y*y)) == 0
    h0 = sp.Matrix([[2, 3], [3, 1]])
    wall = sp.diag(0, 4)
    schur = 1+4*alpha-sp.Rational(9, 2)
    assert sp.expand((q.T*(h0+alpha*wall)*q)[0]-2*(x+3*y/2)**2-schur*y*y) == 0
    assert sp.solve(schur, alpha) == [sp.Rational(7, 8)]
    # A zero-curvature null direction with mixed coupling can prevent stabilization.
    h0 = sp.Matrix([[0, 1], [1, 0]])
    wall = sp.diag(0, 1)
    assert (h0+alpha*wall).det() == -1


def smallest_candidates(hessian, alpha, rng):
    size = hessian.coordinates.size
    start = rng.normal(size=size)
    start /= np.linalg.norm(start)
    actions = 0

    def shifted(z):
        nonlocal actions
        actions += 1
        return hessian.action(z, alpha)+z

    operator = LinearOperator((size, size), matvec=shifted, dtype=float)
    values, vectors = eigsh(operator, k=2, which="SA", tol=4e-5, ncv=36, maxiter=100, v0=start)
    out = []
    for value, v in zip(values-1, vectors.T, strict=True):
        direct = shifted(v)-v
        residual = np.linalg.norm(direct-value*v)
        assert residual < 2e-4
        np.testing.assert_allclose(float(v@direct), value, atol=2e-9, rtol=0)
        out.append(Candidate(float(value), residual, v))
    print(f"  alpha {alpha:.7f}, Ritz {out[0].value:+.7f}, residual {out[0].residual:.2g},"
          f" {actions} actions", flush=True)
    return out


def projected_forms(hessian, candidates):
    directions = np.column_stack([c.direction for c in candidates])
    q, scales, _ = np.linalg.svd(directions, full_matrices=False)
    q = q[:, scales > 1e-6*scales[0]]
    h0q = np.column_stack([hessian.action(v, 0.) for v in q.T])
    h1q = np.column_stack([hessian.action(v, 1.) for v in q.T])
    h0 = q.T@h0q
    wall = q.T@(h1q-h0q)
    for matrix in (h0, wall):
        np.testing.assert_allclose(matrix, matrix.T, atol=5e-10, rtol=0)
    h0 = (h0+h0.T)/2
    wall = (wall+wall.T)/2
    assert np.linalg.eigvalsh(wall)[0] > 0
    return q, h0, wall


def projected_wall_requirement(hessian, q, h0, wall):
    needed, vec = eigh(-h0, wall, subset_by_index=[len(h0)-1, len(h0)-1])
    direction = q@vec[:, 0]
    direction /= np.linalg.norm(direction)
    parts = hessian.terms(direction, check_energy=True)
    direct = -parts[:4].sum()/parts[4]
    np.testing.assert_allclose(direct, needed[0], atol=1e-8, rtol=0)
    return direct, len(h0), parts[4]


def bracket(hessian):
    rng = np.random.default_rng(240)
    sampled = [0., .25]
    candidates = [c for a in sampled for c in smallest_candidates(hessian, a, rng)]
    checked_upper = set()
    for _ in range(14):
        q, h0, wall = projected_forms(hessian, candidates)
        values = [(a, np.linalg.eigvalsh(h0+a*wall)[0]) for a in sorted(sampled)]
        low, negative = max((a, v) for a, v in values if v < -1e-7)
        positive_points = [(a, v) for a, v in values if a > low and v > 1e-7]
        if not positive_points:
            alpha = 2*max(sampled)
            assert alpha <= 1.
        else:
            high, positive = min(positive_points)
            if high-low > WIDTH:
                gaps = [(b-a, (a+b)/2) for a, b in pairwise(sorted(sampled))
                        if low <= a and b <= high]
                alpha = max(gaps)[1]
            elif high not in checked_upper:
                candidates.extend(smallest_candidates(hessian, high, rng))
                checked_upper.add(high)
                continue
            else:
                break
        sampled.append(alpha)
        candidates.extend(smallest_candidates(hessian, alpha, rng))
    else:
        raise RuntimeError("the shared Ritz subspace did not bracket a crossing")
    necessary, dimension, added = projected_wall_requirement(hessian, q, h0, wall)
    assert low < necessary < high
    print(f"  shared-subspace signs {negative:+.7f} at {low:.7f}, {positive:+.7f} at {high:.7f}", flush=True)
    print(f"  sign bracket [{low:.7f}, {high:.7f}], projected necessary {necessary:.7f},"
          f" trial dimension {dimension}, unit wall curvature {added:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", choices=POINTS)
    args = parser.parse_args()
    check_exact_examples()
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    previous = {r["point"]: r for r in jets["results"] if r["status"] == "regular_local_C2"}
    selected = (args.point,) if args.point else POINTS
    records = [r for r in direct["results"] if r["point"] in selected]
    assert len(records) == len(selected)
    weights, step = fmt_weights()
    fourier = spectral_grid()
    phase, sinc = phases(52), sinc_grid(52)
    with TemporaryDirectory(prefix="cdft-scrda-wall-threshold-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            saved = previous[pid]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            hessian = build(point, raw, record, saved, working, weights, step, fourier)
            check_sector(hessian, point, raw, record, saved, working, phase, sinc)
            print(pid, flush=True)
            bracket(hessian)
    print(f"PASS: wall-strength sign brackets for {len(selected)} frozen profiles")


if __name__ == "__main__":
    main()
