"""Matrix-free ideal-metric Hessian estimates on frozen scRDA profiles.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/audit_scrda_tangent_spectrum.py
Uses the pinned profile and kernel tables and an independent Python Hessian
action. It performs no density minimization and starts no engine.
See reports/scRDA-local-derivatives.md. Lean: none yet for the spectral replay.
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from audit_scrda_mass_tangent_curvature import (
    SIZE, correction_data, exact_box, frozen_density, kernel_fields, kernel_symbols, midpoint, spectral_grid,
)
from audit_scrda_sector_wb1 import (
    FFT_AXES, WALL_STIFFNESS, WALL_THRESHOLD, fmt_weights, wb1_aux, wb1_curvature, weighted_densities,
)
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_phi import phases, sinc_grid
from certify_scrda_sector_curvature import AXES, verify


DEFAULT = ("asc_20", "asc_25", "asc_30", "desc_50")


def dot(u, v):
    return np.einsum("axyz,axyz->xyz", u, v)


class Wb1Hessian:
    def __init__(self, weights, rho):
        self.weight = weights
        self.adjoint = weights.conj()
        self.n = weighted_densities(weights, rho)
        _, n1, n2, x = self.n[:4]
        v1, v2 = self.n[4:7], self.n[7:]
        self.a, self.c, self.c1, self.c2 = wb1_aux(x)
        self.q = n1*n2-dot(v1, v2)
        self.r = n2**3-3*n2*dot(v2, v2)
        self.n2m = n2**2-dot(v2, v2)
        self.wall = WALL_STIFFNESS**2*np.exp(WALL_STIFFNESS*(x-WALL_THRESHOLD))

    def forward(self, rhohat):
        return np.fft.irfftn(np.einsum("aixyz,ixyz->axyz", self.weight, rhohat),
                            s=(SIZE,)*3, axes=FFT_AXES)

    def backward(self, w):
        what = np.fft.rfftn(w, axes=FFT_AXES)
        return np.fft.irfftn(np.einsum("aixyz,axyz->ixyz", self.adjoint, what),
                            s=(SIZE,)*3, axes=FFT_AXES)

    def local(self, d):
        n0, n1, n2, _ = self.n[:4]
        d0, d1, d2, dx = d[:4]
        v1, v2, e1, e2 = self.n[4:7], self.n[7:], d[4:7], d[7:]
        a, c, c1, c2 = self.a, self.c, self.c1, self.c2
        dax = a*a*dx
        dcx = c1*dx
        dq = d1*n2+n1*d2-dot(e1, v2)-dot(v1, e2)
        dr = 3*d2*self.n2m-6*n2*dot(v2, e2)
        result = np.empty_like(d)
        result[0] = a*dx
        result[1] = a*d2+n2*dax
        result[2] = a*d1+n1*dax+6*c*(n2*d2-dot(v2, e2))+3*self.n2m*dcx
        result[3] = (a*d0+n0*dax+a*a*dq+2*a*dax*self.q+
                     c1*dr+c2*self.r*dx)
        result[4:7] = -a*e2-v2*dax
        result[7:] = -a*e1-v1*dax-6*c*(d2*v2+n2*e2)-6*n2*v2*dcx
        return result


class MassTangent:
    """Orthogonal coordinates on positive support with species masses fixed."""

    def __init__(self, rho):
        self.index = [np.flatnonzero(species.ravel() > 0) for species in rho]
        self.sqrt_rho = np.sqrt(rho)
        self.mass = [self.sqrt_rho[i].ravel()[take] for i, take in enumerate(self.index)]
        self.householder = []
        for mass in self.mass:
            normal = mass/np.linalg.norm(mass)
            normal[0] += 1
            self.householder.append(normal/np.linalg.norm(normal))
        self.split = len(self.index[0])-1
        self.size = sum(map(len, self.index))-2

    def lift(self, z):
        output = np.zeros_like(self.sqrt_rho)
        for i, values in enumerate((z[:self.split], z[self.split:])):
            v = np.r_[0., values]
            house = self.householder[i]
            output[i].flat[self.index[i]] = (v-2*house*(house@v))*self.mass[i]
        return output

    def restrict(self, field):
        output = []
        for i, take in enumerate(self.index):
            v = field[i].ravel()[take]*self.mass[i]
            house = self.householder[i]
            output.append((v-2*house*(house@v))[1:])
        return np.concatenate(output)


class TangentHessian:
    def __init__(self, rho, weights, tail, fluctuation_fields, small, volume):
        self.coordinates = MassTangent(rho)
        self.fmt = Wb1Hessian(weights, rho)
        self.tail = tail
        self.fluctuation_fields = fluctuation_fields
        self.small = volume*small

    def contributions(self, z):
        v = self.coordinates.lift(z)
        vh = np.fft.rfftn(v, axes=FFT_AXES)
        vh[:, 0, 0, 0] = 0
        kernel = np.fft.irfftn(np.einsum("ijxyz,jxyz->ixyz", self.tail, vh),
                              s=(SIZE,)*3, axes=FFT_AXES)
        feature = np.einsum("aixyz,ixyz->a", self.fluctuation_fields, v)
        implicit = np.einsum("a,aixyz->ixyz", self.small@feature, self.fluctuation_fields)
        d = self.fmt.forward(vh)
        wb1 = self.fmt.local(d)
        return v, kernel, implicit, d, wb1

    def action(self, z, wall):
        _, kernel, implicit, d, wb1 = self.contributions(z)
        if wall:
            wb1[3] += wall*self.fmt.wall*d[3]
        return z+self.coordinates.restrict(kernel+implicit+self.fmt.backward(wb1))

    def check(self, rng, start):
        v, kernel, _, d, wb1 = self.contributions(start)
        np.testing.assert_allclose(v.sum(axis=FFT_AXES), 0, atol=2e-13, rtol=0)
        rho = self.coordinates.sqrt_rho**2
        take = rho > 0
        np.testing.assert_allclose(np.sum(v[take]**2/rho[take]), start@start, atol=1e-12, rtol=0)
        _, curvature, _, wall = wb1_curvature(self.fmt.n, d)
        np.testing.assert_allclose(np.vdot(wb1, d), curvature, atol=2e-12, rtol=0)
        np.testing.assert_allclose(np.sum(self.fmt.wall*d[3]**2), wall, atol=2e-12, rtol=0)
        baseline = self.action(start, True)
        other = rng.normal(size=len(start))
        other /= np.linalg.norm(other)
        np.testing.assert_allclose(other@baseline, start@self.action(other, True), atol=2e-11, rtol=0)
        expected = 1+np.vdot(v, kernel)+curvature+wall
        actual = start@baseline
        np.testing.assert_allclose(actual-expected, self.terms(start)[2], atol=2e-11, rtol=0)

    def terms(self, z, *, check_energy=False):
        v, kernel, implicit, d, wb1 = self.contributions(z)
        parts = np.array([z@z, np.vdot(v, kernel), np.vdot(v, implicit), np.vdot(d, wb1),
                          np.sum(self.fmt.wall*d[3]**2)])
        if check_energy:
            amplitude = .002
            n = self.fmt.n
            _, fmt, _, wall = wb1_curvature(n, d)
            np.testing.assert_allclose(parts[-2:], [fmt, wall], atol=2e-11, rtol=0)
            center, plus, minus = [np.array(wb1_curvature(n+a*d, d))[[0, 2]]
                                   for a in (0, amplitude, -amplitude)]
            direct = (plus+minus-2*center)/amplitude**2
            np.testing.assert_allclose(direct, parts[-2:], atol=2e-6, rtol=3e-5)
        return parts


def build(point, raw, record, previous, working, weights, step, fourier):
    rho = frozen_density(point)
    profile = Path(point["provenance"]["profile"]["path"])
    log = profile.with_name(f"log{profile.stem[2:]}.txt").read_text()
    assert "HS_functional = 0 (White-Bear I), HS_form = 0 (vector)" in log
    assert "--n3-wall 0.7 80 " in log.splitlines()[0]
    assert float.fromhex(raw["grid"]["dx"]) == step
    volume = float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"])
    mass, coeffs, small = correction_data(point, raw, record, previous)
    np.testing.assert_allclose(volume*rho.sum(axis=FFT_AXES), mass, atol=0, rtol=2e-14)
    spec = kernel_symbols(working, record, point, raw, coeffs, fourier)
    hessian = TangentHessian(rho, weights, spec[0]/midpoint(exact_box(previous["G_t"])),
                             kernel_fields(spec, rho), small, volume)
    logged_n3 = float(re.search(r"max n3 ([0-9.eE+-]+)", log)[1])
    assert abs(hessian.fmt.n[3].max()-logged_n3) < 6e-7
    return hessian


def check_sector(hessian, point, raw, record, previous, working, phase, sinc):
    """Compare the matrix-free action with an existing interval witness."""
    axis = AXES[record["point"]]
    bit_mask = (np.arange(SIZE)-SIZE//4) % SIZE < SIZE//2
    rho = hessian.coordinates.sqrt_rho[1]**2
    mask = np.broadcast_to(np.moveaxis(bit_mask[:, None, None], 0, axis), rho.shape)
    factor = np.zeros_like(hessian.coordinates.sqrt_rho)
    factor[1] = mask-rho[mask].sum()/rho.sum()
    direction = hessian.coordinates.restrict(factor)
    direction /= np.linalg.norm(direction)
    terms = hessian.terms(direction)
    kernel, implicit, _ = verify(working, record, point, raw, previous, phase, sinc)
    assert float(kernel.lo) <= terms[1] <= float(kernel.hi)
    assert float(implicit.lo) <= terms[2] <= float(implicit.hi)


def estimate(hessian, wall):
    dof = hessian.coordinates.size
    rng = np.random.default_rng(812)
    start = rng.normal(size=dof)
    start /= np.linalg.norm(start)
    hessian.check(rng, start)

    def action(z):
        nonlocal iterations
        iterations += 1
        return hessian.action(z, wall)

    iterations = 0
    linop = LinearOperator((dof, dof), matvec=action, dtype=float)
    values, vectors = eigsh(linop, k=2, which="SA", tol=2e-4, maxiter=100, ncv=28, v0=start)
    for value, v in zip(values, vectors.T, strict=True):
        total = action(v)
        terms = hessian.terms(v, check_energy=not wall and value < 0)
        wall_component = terms[4]
        if not wall:
            terms[4] = 0
        residual = np.linalg.norm(total-value*v)
        assert residual < 5e-4
        np.testing.assert_allclose(terms.sum(), value, atol=2e-9, rtol=0)
        direction = hessian.coordinates.lift(v)
        support = hessian.coordinates.sqrt_rho[1] > 0
        co2_share = np.sum((direction[1][support]/hessian.coordinates.sqrt_rho[1][support])**2)
        print(f"  Ritz {value:+.7f}, residual {residual:.2g}, contributions "
              + " ".join(f"{x:+.7f}" for x in terms) + f", CO2 share {co2_share:.5f}", flush=True)
        if not wall and value < 0:
            assert wall_component > 0
            print(f"    wall would add {wall_component:+.7f} on this direction,"
                  f" necessary wall fraction {-value/wall_component:.6f}", flush=True)
    print(f"  dimension {dof}, {iterations} Hessian actions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    parser.add_argument("--without-wall", action="store_true", help="drop wall Hessian on the same frozen profiles")
    args = parser.parse_args()
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    report = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert report["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    regular = {r["point"]: r for r in report["results"] if r["status"] == "regular_local_C2"}
    chosen = set(args.points.split(","))
    assert len(chosen) > 0 and chosen <= regular.keys()
    records = [r for r in direct["results"] if r["point"] in chosen]
    assert len(records) == len(chosen)
    weights, step = fmt_weights()
    fourier = spectral_grid()
    phase, sinc = phases(SIZE), sinc_grid(SIZE)
    with TemporaryDirectory(prefix="cdft-scrda-tangent-spectrum-") as scratch:
        working = Path(scratch)/"full"
        for rec, point, raw, _ in verified_archive_records(direct, working, records):
            pid = rec["point"]
            previous = regular[pid]
            assert previous["point_sha256"] == rec["point_sha256"]
            assert previous["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            hessian = build(point, raw, rec, previous, working, weights, step, fourier)
            if pid in AXES:
                check_sector(hessian, point, raw, rec, previous, working, phase, sinc)
            print(f"{pid}: wall {'off' if args.without_wall else 'on'}", flush=True)
            estimate(hessian, not args.without_wall)
    print(f"PASS: mass-constrained Ritz candidates verified on {len(chosen)} frozen profiles")


if __name__ == "__main__":
    main()
