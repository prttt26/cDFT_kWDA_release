"""Certify mass-trial residuals and the cross response at frozen scRDA profiles.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_trial_residual.py
Uses exact-model potential enclosures, including the real Fourier adjoint.
See reports/scRDA-local-derivatives.md. Lean: none yet for this execution layer.
"""

import argparse
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

from audit_scrda_mass_response import build_mass_hessian, reduced_mass_response
from audit_scrda_mass_tangent_curvature import SIZE, exact_box, kernel_tables, spectral_grid
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import DEFAULT
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_density_hessian_rank import window_features
from certify_scrda_derivatives import I
from certify_scrda_frozen_mass_block import (
    Box, amplitude_jets, certify as certify_fixed_mass_block, check_archived_wall_model,
    check_inverse_example, dot, down,
    inverse_weight, radial_mapping, up,
    wall_second, wb1_aux,
)
from certify_scrda_phi import BITS, S, phases, sinc_grid
from certify_scrda_trial_mass_block import (
    tail_trial, transform_fields, trial_directions, trial_mass_bounds, trial_phi_coefficients, weighted_pair,
)


WIDTH = SIZE//2+1
HALF_MULTIPLICITY = np.r_[1, np.full(WIDTH-2, 2), 1]
# Full fixed-mass bounds proved in reports/scRDA-local-derivatives.md.
TANGENT_FLOORS = {"asc_20": Q("0.074"), "asc_25": Q("0.049"),
                  "asc_30": Q("0.049"), "desc_50": Q("0.049")}


def point(value):
    return Box(value, value)


def part(enclosure, key):
    return Box(enclosure.lo[key], enclosure.hi[key])


def interval_box(interval):
    return Box.rational(interval.lo, interval.hi)


def midpoint_and_radius(enclosure):
    center = enclosure.lo+(enclosure.hi-enclosure.lo)*.5
    return center, np.maximum(up(center-enclosure.lo), up(enclosure.hi-center))


def sqrt_upper(value):
    assert value >= 0
    bound = Q(float(up(np.sqrt(float(value)))))
    assert bound**2 >= value
    return bound


def cross_response_magnitude(block):
    """Enclose the magnitude of the inverse's mixed entry for a positive mixed stiffness."""
    a, b, c = block[:3]
    determinant = a*c-b*b
    assert a.lo > 0 and b.lo > 0 and determinant.lo > 0
    return b/determinant


def certify_cross_response(pid, fixed, trial, residual_sq, masses):
    # The Schur correction is PSD with trace at most the residual budget.
    # Its mixed entry is bounded by half the trace.
    budget = residual_sq/TANGENT_FLOORS[pid]
    a, b, c = trial[:3]
    diagonal_loss = I(0, budget)
    mixed_loss = I(-budget/2, budget/2)
    relaxed = cross_response_magnitude((a-diagonal_loss, b-mixed_loss, c-diagonal_loss))
    frozen = cross_response_magnitude(fixed)
    ratio = relaxed/frozen
    if pid == "asc_20":
        assert ratio.hi < 1
    else:
        assert ratio.lo > 1
    mass_product = masses[0]*masses[1]
    root_upper = sqrt_upper(mass_product)
    mass_scale = I(mass_product/root_upper, root_upper)
    for label, interval in (("fixed cross response", -mass_scale*frozen),
                            ("relaxed cross response", -mass_scale*relaxed),
                            ("relaxed/fixed ratio", ratio)):
        lo, hi = down(float(interval.lo)), up(float(interval.hi))
        print(f"{pid} {label} [{lo}, {hi}]", flush=True)


def bound_projection_example():
    n, m = sp.symbols("n m", positive=True)
    a, b, c = sp.symbols("a b c", real=True)
    mean = (n*a+m*b)/(n+m)
    difference = n*(a-c)**2+m*(b-c)**2-n*(a-mean)**2-m*(b-mean)**2
    assert sp.cancel(difference-(n+m)*(mean-c)**2) == 0


def tail_spectra(record, point_record, raw, previous, table_data, classes, sinc):
    """Combine exact window polynomials before using the root interval."""
    features, offset = window_features(record, point_record, raw, previous)
    radial = np.array([[list(map(float.fromhex, col)) for col in table] for table in table_data])
    radial = radial.reshape(25, 2, 2, len(classes))
    symmetric = (point(radial)+point(radial.swapaxes(1, 2)))*Q(1, 2)
    mapping = radial_mapping(classes)[:, :, :WIDTH]
    f, radius = sinc
    factor = Box(down(np.ldexp((f[:, :, :WIDTH]-radius).astype(float), -BITS)),
                 up(np.ldexp((f[:, :, :WIDTH]+radius).astype(float), -BITS)))
    result = []
    for row in features:
        combined = [Box.rational(0) for _ in range(max(map(len, row)))]
        for m, poly in enumerate(row):
            coefficient = part(symmetric, m)
            for i, weight in enumerate(poly):
                combined[i] = combined[i]+coefficient*weight
        value = Box.rational(0)
        for coefficient in reversed(combined):
            value = value*interval_box(offset)+coefficient
        full = part(value, (..., mapping))*factor
        # The zero mode of the mean-free tail is excluded exactly.
        full.lo[:, :, 0, 0, 0] = 0
        full.hi[:, :, 0, 0, 0] = 0
        result.append(full)
    return result


def inverse_interval_weight(transform, weights, phase, exponent):
    center, error = midpoint_and_radius(weights)
    value = inverse_weight(transform, center, phase, exponent)
    r, z, radius = transform
    abs_hat = up((np.abs(r[:, :, :WIDTH])+np.abs(z[:, :, :WIDTH])+2*radius).astype(float))
    uncertainty = (point(error)*point(abs_hat)*point(HALF_MULTIPLICITY)).total().hi*Q(2)**exponent/S
    return value+Box.rational(-uncertainty, uncertainty)


def apply_tail(weight, transforms, phase, exponent):
    return [sum(inverse_interval_weight(t, part(weight, (i, j)), phase, exponent)
                for j, t in enumerate(transforms)) for i in range(2)]


def tail_potential(spectra, transforms, G, masses, previous, phase, exponent):
    """Differentiate F_Phi = Lambda/(2 G_t), omitting spatial constants."""
    gt = G.g[2]
    prior = exact_box(previous["G_t"])
    gt = I(max(gt.lo, prior.lo), min(gt.hi, prior.hi))
    assert gt.lo > 0
    density, *variations = transforms
    background = [apply_tail(w, density, phase, exponent) for w in spectra]
    root = exact_box(previous["root_interval_exact"])
    u = [m/sum(masses) for m in masses]
    output = []
    for i, perturbation in enumerate(variations):
        dr = -G.g[i]/gt
        dt = G.h[2][i]+G.h[2][2]*dr
        ds = [uj*dr+root*uj*(int(i == j)-u[i]) for j, uj in enumerate(u)]
        weighted = apply_tail(spectra[0], perturbation, phase, exponent)
        potential = []
        for j in range(2):
            potential.append(weighted[j]*interval_box(1/gt)
                             -background[0][j]*interval_box(dt/(gt*gt))
                             +sum(background[k+1][j]*interval_box(ds[k]/gt) for k in range(2)))
        output.append(potential)
    return output


def wb1_wall_local(n, d, aux, wall):
    n0, n1, n2, _ = n[:4]
    d0, d1, d2, dx = d[:4]
    v1, v2, e1, e2 = n[4:7], n[7:], d[4:7], d[7:]
    a, c, c1, c2 = aux
    a2 = a.square()
    dx_a, dx_c = a2*dx, c1*dx
    q = n1*n2-dot(v1, v2)
    n2m = n2.square()-sum(x.square() for x in v2)
    r = n2*(3*n2m-2*n2.square())
    dq = d1*n2+n1*d2-dot(e1, v2)-dot(v1, e2)
    dr = 3*d2*n2m-6*n2*dot(v2, e2)
    return [
        a*dx, a*d2+n2*dx_a, a*d1+n1*dx_a+6*c*(n2*d2-dot(v2, e2))+3*n2m*dx_c,
        a*d0+n0*dx_a+a2*dq+2*a*dx_a*q+c1*dr+c2*r*dx+wall*dx,
        *[-a*x-y*dx_a for x, y in zip(e2, v2, strict=True)],
        *[-a*x-y*dx_a-6*c*(d2*z+n2*w)-6*n2*z*dx_c
          for x, y, z, w in zip(e1, v1, v2, e2, strict=True)],
    ]


def adjoint_norms(weights):
    return [[sqrt_upper(((point(s.real).square()+point(s.imag).square())*
                         point(HALF_MULTIPLICITY)).total().hi/SIZE**3)
             for s in row] for row in weights]


def apply_adjoint(fields, weights, norms, phase):
    centers, radii = zip(*(midpoint_and_radius(x) for x in fields), strict=True)
    errors = [sqrt_upper(point(radius).square().total().hi) for radius in radii]
    exponent, transformed = transform_fields([[point(c) for c in centers]], phase)
    result = []
    for i in range(2):
        potential = sum(inverse_weight(v, w[i].conj(), phase, exponent)
                        for v, w in zip(transformed[0], weights, strict=True))
        radius = sum(n[i]*e for n, e in zip(norms, errors, strict=True))
        result.append(potential+Box.rational(-radius, radius))
    return result


def projected_residual(rho, trial, potential, mass, voxel):
    """Upper bound on the true squared norm, using any species constants."""
    norm = I(0)
    for species, v, w in zip(rho, trial, potential, strict=True):
        active = species > 0
        density = species[active]
        values = part(v, active)*point(density).reciprocal()+part(w, active)
        center, _ = midpoint_and_radius(values)
        constant = float((density@center)/density.sum())
        norm += (point(density)*(values-constant).square()).total()
    return (norm*voxel/mass).hi


def certify(working, record, point_record, raw, previous, weights, norms, step, grid, phase, sinc, *,
            wall_scale=Q(1)):
    hessian, _ = build_mass_hessian(point_record, raw, record, previous, working, weights, step, grid)
    _, _, _, _, numerical_residual, x = reduced_mass_response(hessian, float(wall_scale))
    rho = hessian.rho
    voxel = Q(float.fromhex(point_record["a_cell_sums"]["cell_measure"]["hex"]))
    masses = [Q(m["decimal"]) for m in point_record["a_cell_sums"]["Ns_exact"]]
    trials = trial_directions(hessian, x, masses, voxel)
    exponent, transforms = transform_fields([[point(s) for s in rho], *trials], phase)
    classes, tables = kernel_tables(working, record, point_record, raw)
    phi = trial_phi_coefficients(record, tables, classes, transforms, exponent, sinc, voxel)
    volume = Q(point_record["a_cell_sums"]["V_exact"]["decimal"])
    G, _ = amplitude_jets(phi, masses, raw, previous, volume)
    spectra = tail_spectra(record, point_record, raw, previous, tables, classes, sinc)
    tail = tail_potential(spectra, transforms, G, masses, previous, phase, exponent)
    n, da, db = [weighted_pair(r, weights, phase, exponent) for r in transforms]
    aux, wall = wb1_aux(n[3]), wall_second(n[3])
    if wall_scale != 1:
        wall = wall*wall_scale
    # The trial block and its residual must use exactly the same trial directions.
    trial_block = trial_mass_bounds(rho, trials, (n, da, db), aux, wall,
                                    tail_trial(phi, raw, previous, volume, masses), masses, voxel)
    bounds = []
    for i, d in enumerate((da, db)):
        fmt = apply_adjoint(wb1_wall_local(n, d, aux, wall), weights, norms, phase)
        potential = [u+v for u, v in zip(fmt, tail[i], strict=True)]
        bounds.append(projected_residual(rho, trials[i], potential, masses[i], voxel))
    return bounds, numerical_residual, trial_block, masses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    parser.add_argument("--wall-scale", type=Q, default=Q(1),
                        help="Multiply the original packing-wall curvature by this rational amplitude")
    args = parser.parse_args()
    if not 0 <= args.wall_scale <= 1:
        parser.error("--wall-scale must lie in [0, 1]")
    original_wall = args.wall_scale == 1
    assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float64).tiny/2 > 0
    check_inverse_example()
    bound_projection_example()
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
    norms = adjoint_norms(weights)
    phase, sinc, grid = phases(SIZE), sinc_grid(SIZE), spectral_grid()
    with TemporaryDirectory(prefix="cdft-scrda-trial-residual-") as scratch:
        working = Path(scratch)/"full"
        for record, profile, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            saved = prev[pid]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == profile["provenance"]["export_run"]["raw_export_sha256"]
            check_archived_wall_model(profile, raw, step)
            bounds, numeric, trial, masses = certify(
                working, record, profile, raw, saved, weights, norms, step, grid, phase, sinc,
                wall_scale=args.wall_scale)
            total = sum(bounds)
            if not original_wall:
                print(f"{pid} wall scale {args.wall_scale}", flush=True)
                upper = Q(ceil(total*10**9), 10**9)
                print(f"{pid} outward residual square bound {upper}", flush=True)
            print(pid, "column squared bounds", [float(up(float(v))) for v in bounds],
                  f"total {up(float(total)):.8g}", f"numeric solve residual {numeric:.3g}", flush=True)
            if original_wall:
                assert total < Q("0.0001")
                if pid in TANGENT_FLOORS:
                    fixed = certify_fixed_mass_block(working, record, profile, raw, saved, weights, phase, sinc)
                    certify_cross_response(pid, fixed, trial, total, masses)
    if original_wall:
        print(f"PASS: squared residual norms on {len(records)} exact trials are below 0.0001")
    else:
        print(f"PASS: squared residual norms enclosed on {len(records)} exact trials")
    print("PASS: S_trial > 0.9 I on the same exact trial directions")


if __name__ == "__main__":
    main()
