"""Evaluate frozen scRDA mass curvature after relaxing density shape.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/audit_scrda_mass_response.py
Read-only profiles, kernels, and analytic Hessian actions. No density solve.
See reports/scRDA-local-derivatives.md. Lean: none yet for this replay.
"""

import argparse
import gzip
from hashlib import sha256
import json
from math import comb, factorial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
import sympy as sp

import audit_scrda_polynomials as audit
from audit_scrda_mass_tangent_curvature import (
    SIZE, exact_box, frozen_density, kernel_fields, kernel_symbols, midpoint, spectral_grid,
)
from audit_scrda_sector_wb1 import FFT_AXES, fmt_weights, wb1_curvature
from audit_scrda_tangent_spectrum import DEFAULT, build
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_density_hessian_rank import window_features


def exact_schur_example():
    a = sp.Matrix([[6, 1], [1, 2]])
    b = sp.Matrix([[1, 2], [-2, 1]])
    c = sp.Matrix([[4, 2], [2, 3]])
    trial = sp.Matrix([[sp.Rational(1, 5), 0], [-1, sp.Rational(1, 4)]])
    residual = b-a*trial
    complement = c-b.T*a.inv()*b
    restricted = c-trial.T*b-b.T*trial+trial.T*a*trial
    assert restricted-complement == residual.T*a.inv()*residual
    assert (restricted-complement).is_positive_semidefinite
    n = sp.diag(4, 9)
    normal = sp.diag(2, 3)
    assert normal*normal == n
    assert (normal.inv()*complement*normal.inv()).inv() == normal*complement.inv()*normal
    print("PASS: exact relaxed-curvature remainder and mass normalization", flush=True)


def compressed_reduced_matrix(record, point, raw, previous):
    """Use the window's reproduction of affine functions for a right inverse."""
    features, _ = window_features(record, point, raw, previous)
    weights = np.array([[float(poly[0]) for poly in row] for row in features])
    node = np.array(list(map(float.fromhex, raw["window"]["node_rho"]))).reshape(25, 2)
    state = weights[0]@node
    right = np.zeros((27, 5))
    right[:2, :2] = np.eye(2)
    right[2:, 2:] = np.column_stack((np.ones(25), node-state))
    forward = np.zeros((5, 27))
    forward[:2, :2] = np.eye(2)
    forward[2:, 2:] = weights
    np.testing.assert_allclose(forward@right, np.eye(5), atol=5e-12, rtol=0)
    reduced = np.array([[midpoint(exact_box(v)) for v in row] for row in previous["energy_hessian"]])
    small = right.T@reduced@right
    discrepancy = np.max(np.abs(reduced-forward.T@small@forward))/np.max(np.abs(reduced))
    assert discrepancy < 5e-5
    return weights, (small+small.T)/2, discrepancy


def check_joint_scaling(hessian, before, record, point, raw, previous):
    """Differentiate the scalar branch under a common density multiplier."""
    masses = [audit.Q(a["decimal"]) for a in point["a_cell_sums"]["Ns_exact"]]
    mass = sum(masses)
    volume = audit.Q(point["a_cell_sums"]["V_exact"]["decimal"])
    composition = [v/mass for v in masses]
    root = audit.ieee(raw["cell"]["x"])
    f = audit.spline_ray(raw["tail_table"], composition, root)[0]
    bulk = []
    for _ in range(4):
        bulk.append(audit.value(f, root))
        f = audit.derivative(f)
    psi = [sum(comb(r, j)*bulk[j]*(-1)**(r-j)*factorial(r-j)/root**(r-j+1)
               for j in range(r+1)) for r in (1, 2, 3)]
    p1, p2, p3 = psi
    features, _ = window_features(record, point, raw, previous)
    phis = [sum(map(audit.Q, v))/2 for v in record["phi_intervals_exact"]]
    poly = [audit.Q(0)]
    for basis, phi in zip(features[0], phis, strict=True):
        poly = audit.add(poly, audit.scale(basis, phi))
    j0, j1, j2 = [poly[i]*factorial(i) for i in range(3)]
    a0 = mass/volume+j0/(2*mass*p1)
    a1 = (j1/p1-j0*p2/p1**2)/(2*mass)
    a2 = (j2/p1-2*j1*p2/p1**2-j0*p3/p1**2+2*j0*p2**2/p1**3)/(2*mass)
    slope = a0/(1-a1)
    second = (2*a1*slope+a2*slope**2)/(1-a1)
    tail = float(2*p1*slope+p2*slope**2+p1*second)
    n = hessian.tangent.fmt.n
    _, wb1, _, wall = wb1_curvature(n, n)
    weights = np.sqrt(np.array(composition, dtype=float))
    observed = weights@before@weights
    replay = 1+tail+(wb1+wall)/hessian.rho.sum()
    np.testing.assert_allclose(observed, replay, atol=5e-5, rtol=0)
    return abs(observed-replay)


class PositiveSupportHessian:
    def __init__(self, tangent, fields, small, volume, rho):
        self.tangent = tangent
        self.fields = np.zeros((5, *rho.shape))
        for i in range(2):
            self.fields[i, i] = 1
        self.fields[2:] = fields
        self.small = volume*small
        self.coordinates = tangent.coordinates
        self.rho = rho

    def potential(self, v, wall):
        vh = np.fft.rfftn(v, axes=FFT_AXES)
        # Density weights see the full direction. Only the tail kernel is mean-free.
        d = self.tangent.fmt.forward(vh)
        wb1 = self.tangent.fmt.local(d)
        wb1[3] += wall*self.tangent.fmt.wall*d[3]
        vh[:, 0, 0, 0] = 0
        kernel = np.fft.irfftn(np.einsum("ijxyz,jxyz->ixyz", self.tangent.tail, vh),
                              s=(SIZE,)*3, axes=FFT_AXES)
        projection = np.einsum("aixyz,ixyz->a", self.fields, v)
        implicit = np.einsum("a,aixyz->ixyz", self.small@projection, self.fields)
        return self.tangent.fmt.backward(wb1)+kernel+implicit

    def action(self, z, wall):
        return z+self.coordinates.restrict(self.potential(self.coordinates.lift(z), wall))

    def uniform_normal_basis(self):
        normal = np.zeros_like(self.fields[:2])
        for i in range(2):
            normal[i, i] = self.rho[i]/np.sqrt(self.rho[i].sum())
        return normal

    def check_fixed_mass(self, rng):
        directions = rng.normal(size=(2, self.coordinates.size))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        u, v = directions
        hu = self.action(u, 1.)
        np.testing.assert_allclose(u@self.action(v, 1.), v@hu, atol=2e-11, rtol=0)
        np.testing.assert_allclose(hu, self.tangent.action(u, 1.), atol=2e-7, rtol=2e-6)


def reduced_mass_response(hessian, wall):
    # A is the fixed-mass block, B maps mass changes into it, and C is the
    # block before relaxation. Coordinates use the ideal metric divided by cell volume.
    normals = hessian.uniform_normal_basis()
    potentials = np.array([hessian.potential(v, wall) for v in normals])
    c = np.eye(2)+np.einsum("aixyz,bixyz->ab", normals, potentials)
    assert np.max(np.abs(c-c.T)) < 1e-9
    b = np.column_stack([hessian.coordinates.restrict(v) for v in potentials])
    size = hessian.coordinates.size
    actions = 0

    def action(z):
        nonlocal actions
        actions += 1
        return hessian.action(z, wall)

    op = LinearOperator((size, size), matvec=action, dtype=float)
    trial = []
    for direction in b.T:
        estimate, flag = cg(op, direction, rtol=2e-6, atol=0., maxiter=200)
        assert flag == 0
        trial.append(estimate)
    x = np.column_stack(trial)
    ax = np.column_stack([action(v) for v in trial])
    defect = b-ax
    residual = np.linalg.norm(defect, axis=0)/np.linalg.norm(b, axis=0)
    assert np.max(residual) < 3e-6
    s = c-b.T@x-x.T@b+x.T@ax
    assert np.max(np.abs(s-s.T)) < 1e-9
    s = (s+s.T)/2
    # Independently evaluate the full density direction with its tangent correction.
    order, eig = np.linalg.eigh(s)
    v = eig[:, 0]
    shape = hessian.coordinates.lift(-x@v)
    perturbation = np.einsum("a,aixyz->ixyz", v, normals)+shape
    rho = hessian.rho
    active = rho > 0
    ideal = np.sum(perturbation[active]**2/rho[active])
    total = ideal+np.vdot(perturbation, hessian.potential(perturbation, wall))
    np.testing.assert_allclose(total, order[0], atol=3e-9, rtol=0)
    return c, s, order, actions, np.max(residual), x


def build_mass_hessian(point, raw, record, previous, working, weights, step, grid):
    tangent = build(point, raw, record, previous, working, weights, step, grid)
    rho = frozen_density(point)
    volume = float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"])
    coeff, small, discrepancy = compressed_reduced_matrix(record, point, raw, previous)
    fields = kernel_fields(kernel_symbols(working, record, point, raw, coeff, grid), rho)
    return PositiveSupportHessian(tangent, fields, small, volume, rho), discrepancy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    args = parser.parse_args()
    exact_schur_example()
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    regular = {r["point"]: r for r in jets["results"] if r["status"] == "regular_local_C2"}
    selected = set(args.points.split(","))
    assert selected <= regular.keys()
    records = [r for r in direct["results"] if r["point"] in selected]
    assert len(records) == len(selected)
    weights, step = fmt_weights()
    grid = spectral_grid()
    rng = np.random.default_rng(749)
    with TemporaryDirectory(prefix="cdft-scrda-mass-response-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            previous = regular[pid]
            assert previous["point_sha256"] == record["point_sha256"]
            assert previous["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            print(pid, flush=True)
            hessian, discrepancy = build_mass_hessian(point, raw, record, previous, working, weights, step, grid)
            rho = hessian.rho
            volume = float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"])
            hessian.check_fixed_mass(rng)
            before, after, eigen, actions, error, _ = reduced_mass_response(hessian, 1.)
            scaling_error = check_joint_scaling(hessian, before, record, point, raw, previous)
            sizes = np.sqrt(rho.sum(axis=FFT_AXES)*volume)
            susceptibility = sizes[:, None]*np.linalg.inv(after)*sizes[None, :]
            print(f"  masses {sizes**2}, reduced block discrepancy {discrepancy:.2g}", flush=True)
            print(f"  frozen block {before.tolist()} relaxed Schur {after.tolist()}, eigen {eigen}", flush=True)
            print(f"  mass susceptibility {susceptibility.tolist()}, {actions} actions, residual {error:.2g}",
                  flush=True)
            print(f"  independent scalar mass-scaling error {scaling_error:.2g}", flush=True)
    print(f"PASS: shape-relaxed mass-curvature tests on {len(records)} frozen points")


if __name__ == "__main__":
    main()
