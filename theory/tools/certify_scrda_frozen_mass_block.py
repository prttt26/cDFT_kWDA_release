"""Enclose the unrelaxed two-species mass block of four frozen scRDA models.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/certify_scrda_frozen_mass_block.py
The transformations use the integer interval DFT, not floating FFT results.
Pointwise WB1 and wall bounds use outward-rounded binary64 endpoints.
See reports/scRDA-local-derivatives.md. Lean: none yet for this execution layer.
"""

import argparse
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import factorial, frexp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import audit_scrda_polynomials as audit
from audit_scrda_mass_tangent_curvature import SIZE, exact_box, frozen_density, kernel_tables
from audit_scrda_sector_wb1 import fmt_weights
from audit_scrda_tangent_spectrum import DEFAULT
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_derivatives import I, Jet, tensor, tensor_coeff
from certify_scrda_phi import (
    BITS, I64, S, ceilq, class_sums, dyadic_dot, fixed_product, normalized_dft, phases,
    pi_interval, sinc_grid,
)


MASS_CURVATURE_FLOOR = Q(19, 20)


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class Box:
    """Array interval under IEEE binary64 nearest rounding of basic operations."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)

    @classmethod
    def rational(cls, lo, hi=None):
        return cls(down(float(lo)), up(float(lo if hi is None else hi)))

    def __neg__(a):
        return Box(-a.hi, -a.lo)

    def __add__(a, b):
        b = box(b)
        return Box(down(a.lo+b.lo), up(a.hi+b.hi))

    __radd__ = __add__

    def __sub__(a, b):
        return a + -box(b)

    def __rsub__(a, b):
        return box(b) + -a

    def __mul__(a, b):
        b = box(b)
        p = (a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi)
        return Box(down(np.minimum.reduce(p)), up(np.maximum.reduce(p)))

    __rmul__ = __mul__

    def reciprocal(a):
        assert np.all((a.lo > 0) | (a.hi < 0))
        return Box(down(1/a.hi), up(1/a.lo))

    def square(a):
        bound = np.maximum(a.lo*a.lo, a.hi*a.hi)
        floor = np.where((a.lo <= 0) & (a.hi >= 0), 0, down(np.minimum(a.lo*a.lo, a.hi*a.hi)))
        return Box(floor, up(bound))

    def total(a):
        lo, hi = a.lo.ravel(), a.hi.ravel()
        while lo.size > 1:
            even = (lo.size//2)*2
            lo = np.concatenate((down(lo[:even:2]+lo[1:even:2]), lo[even:]))
            hi = np.concatenate((up(hi[:even:2]+hi[1:even:2]), hi[even:]))
        assert np.isfinite(lo[0]) and np.isfinite(hi[0])
        return I(Q(float(lo[0])), Q(float(hi[0])))


def box(value):
    if isinstance(value, Box):
        return value
    return Box.rational(value)


def frozen_transform(rho, phase):
    exponent = frexp(float(rho.max()))[1]
    assert BITS-exponent >= 0 and np.isfinite(rho).all()
    scaled = np.ldexp(rho, BITS-exponent)
    assert scaled.max() <= S
    return exponent, [normalized_dft(np.floor(s).astype(np.int64), phase) for s in scaled]


def complete_half(half, sign):
    size = half.shape[0]
    flipped = (-np.arange(size)) % size
    rest = half[flipped[:, None], flipped[None, :], 1:size//2]
    return np.concatenate((half, sign*rest[:, :, ::-1]), axis=2)


def inverse_weight(transform, spectrum, phase, density_exponent):
    """Real inverse of the half-spectrum product, including the end planes."""
    r, z, radius = transform
    size = r.shape[0]
    is_imag = not np.any(spectrum.real)
    assert is_imag or not np.any(spectrum.imag)
    component = spectrum.imag if is_imag else spectrum.real
    exponent = frexp(float(abs(component).max()))[1]
    assert BITS-exponent >= 0
    scaled = np.ldexp(component, BITS-exponent)
    assert abs(scaled).max() <= S
    weight = np.floor(scaled).astype(np.int64)
    r, z = r[:, :, :size//2+1], z[:, :, :size//2+1]
    magnitude = max(int(abs(r).max()), int(abs(z).max()))
    product_radius = radius+ceilq(Q(magnitude, S))+4
    real, imag = fixed_product(r, weight), fixed_product(z, weight)
    if is_imag:
        real, imag = -imag, real
    real, imag = complete_half(real, 1), complete_half(imag, -1)
    inverse_phase = phase[0], -phase[1]
    a, _, ra = normalized_dft(real, inverse_phase)
    _, b, rb = normalized_dft(imag, inverse_phase)
    error = ra+rb+2*product_radius
    assert int(abs(a).max())+int(abs(b).max())+error < I64
    center = a-b
    whole = Box(down((center-error).astype(np.float64)), up((center+error).astype(np.float64)))
    return whole*(Q(2)**(density_exponent+exponent)*size**3/S)


def check_inverse_example():
    phase = phases(4)
    rho = np.zeros((4, 4, 4), dtype=np.int64)
    rho[0, 0, 0] = S
    transform = normalized_dft(rho, phase)
    identity = inverse_weight(transform, np.ones((4, 4, 3)), phase, 0)
    assert np.all(identity.lo <= rho/S) and np.all(rho/S <= identity.hi)
    # The kth half-spectrum end plane contributes once, the interior twice.
    for index, shape, count in [((1, 0, 0), (4, 1, 1), 1), ((0, 0, 1), (1, 1, 4), 2)]:
        symbol = np.zeros((4, 4, 3), dtype=np.complex128)
        symbol[index] = 1j
        result = inverse_weight(transform, symbol, phase, 0)
        expected = np.array([0., -1., 0., 1.]).reshape(shape)*(count/64)
        assert np.all(result.lo <= expected) and np.all(expected <= result.hi)


def wb1_aux(n3, *, third=False):
    limit = Q(4, 5)
    assert np.max(np.maximum(abs(n3.lo), abs(n3.hi))) <= down(float(limit))
    t0 = t1 = t2 = t3 = box(0)
    degree_max = 96
    for degree in range(degree_max, -1, -1):
        coeff = Q(1, (degree+1)*(degree+2)) if degree else Q(0)
        if third:
            t3 = n3*t3+3*t2
        t2, t1, t0 = n3*t2+2*t1, n3*t1+t0, n3*t0+coeff
    # Each omitted second-derivative coefficient is below one.
    # The same majorant covers the value and first derivative.
    tail = limit**(degree_max-1)/(1-limit)
    remainder = Box.rational(-tail, tail)
    t0, t1, t2 = t0+remainder, t1+remainder, t2+remainder
    v = (1-n3).reciprocal()
    v2 = v.square()
    v3, v4 = v2*v, v2.square()
    pi = Box.rational(*pi_interval())
    factor = (36*pi).reciprocal()
    auxiliary = (v, factor*(v2+(t0+Q(1, 2))*v),
                 factor*(2*v3+t1*v+(t0+Q(1, 2))*v2),
                 factor*(6*v4+t2*v+2*t1*v2+2*(t0+Q(1, 2))*v3))
    if third:
        # A third-derivative coefficient at degree d is bounded by d.
        tail3 = limit**(degree_max-2)*((degree_max+1)/(1-limit)+limit/(1-limit)**2)
        t3 += Box.rational(-tail3, tail3)
        c3 = factor*(24*v4*v+t3*v+3*t2*v2+6*t1*v3+6*(t0+Q(1, 2))*v4)
        auxiliary += (c3,)
    return auxiliary


def wall_second(n3):
    x = (n3-Q(7, 10))*Q(80, 128)
    assert np.max(np.maximum(abs(x.lo), abs(x.hi))) < .5
    polynomial = box(0)
    for power in range(16, -1, -1):
        polynomial = polynomial*x+Q(1, factorial(power))
    remainder = Q(2, 2**17*factorial(17))
    bound = polynomial+Box.rational(-remainder, remainder)
    for _ in range(7):
        bound = bound.square()
    return 80**2*bound


def dot(a, b):
    return sum(u*v for u, v in zip(a, b, strict=True))


def hard_sphere_wall(n, d, aux, wall):
    n0, n1, n2, _ = n[:4]
    d0, d1, d2, dx = d[:4]
    v1, v2, e1, e2 = n[4:7], n[7:], d[4:7], d[7:]
    a, c, c1, c2 = aux
    q = n1*n2-dot(v1, v2)
    dq = d1*n2+n1*d2-dot(e1, v2)-dot(v1, e2)
    ddq = 2*(d1*d2-dot(e1, e2))
    vector = sum(v.square() for v in v2)
    r = n2*n2.square()-3*n2*vector
    dr = 3*d2*(n2.square()-vector)-6*n2*dot(v2, e2)
    ddr = 6*n2*d2.square()-12*d2*dot(v2, e2)-6*n2*sum(e.square() for e in e2)
    a2 = a.square()
    value = (2*d0*a*dx+n0*(a*dx).square()+ddq*a+2*dq*a2*dx+2*q*a2*a*dx.square()
             +ddr*c+2*dr*c1*dx+r*c2*dx.square()+wall*dx.square())
    return value.total()


def amplitude_jets(phi_coefficients, masses, raw, previous, volume):
    """Recompute the implicit jets directly in the two amplitude coordinates."""
    root = audit.ieee(raw["cell"]["x"])
    center = [root*v/sum(masses) for v in masses]
    coeff, _, _, _ = tensor_coeff(raw["tail_table"], center)
    y_shift = [audit.compose(row, [center[1], Q(1)]) for row in coeff]
    columns = [audit.compose(col, [center[0], Q(1)]) for col in zip(*y_shift, strict=True)]
    f = list(zip(*columns, strict=True))

    changes = [Jet.variable(0, i) for i in range(2)]
    amplitude = [1+x for x in changes]
    rho = [a*m for a, m in zip(amplitude, masses, strict=True)]
    mass = sum(rho)
    composition = [r/mass for r in rho]
    t = Jet.variable(exact_box(previous["root_interval_exact"]), 2)
    shifted = [t*x-s0 for x, s0 in zip(composition, center, strict=True)]
    bulk = tensor(f, *shifted)
    fx = tensor([[i*f[i][j] for j in range(4)] for i in range(1, 4)], *shifted)
    fy = tensor([[j*f[i][j] for j in range(1, 4)] for i in range(4)], *shifted)
    psi1 = (t*(composition[0]*fx+composition[1]*fy)-bulk)/(t*t)

    axis = []
    for s0, spec in zip(center, raw["window"]["axes"], strict=True):
        knots = list(map(audit.ieee, spec["nodes"]))
        basis = audit.hermite_axis(knots, Q(1), s0)[0]
        axis.append([audit.compose(poly, [s0, Q(1)]) for poly in basis])
    cardinal = [(a, b) for b in axis[1] for a in axis[0]]
    averaged = []
    for values in zip(*phi_coefficients, strict=True):
        combined = [[I(0) for _ in range(5)] for _ in range(5)]
        for (a, b), weight in zip(cardinal, values, strict=True):
            for i, ai in enumerate(a):
                for j, bj in enumerate(b):
                    combined[i][j] += ai*bj*weight
        averaged.append(tensor(combined, *shifted))
    a, b = changes
    terms = (1, a, b, a*a, a*b, b*b)
    weighted = sum(term*value for term, value in zip(terms, averaged, strict=True))
    G = t-mass/volume-weighted/(2*mass*psi1)
    E = mass*bulk/t
    return G, E


def amplitude_tail_block(phi_coefficients, masses, raw, previous, volume):
    G, E = amplitude_jets(phi_coefficients, masses, raw, previous, volume)
    gt = G.g[2]
    assert gt.lo > 0
    slope = [-G.g[i]/gt for i in range(2)]
    out = []
    for i, j in ((0, 0), (0, 1), (1, 1)):
        root_h = -(G.h[i][j]+G.h[i][2]*slope[j]+G.h[j][2]*slope[i]+G.h[2][2]*slope[i]*slope[j])/gt
        out.append(E.h[i][j]+E.h[i][2]*slope[j]+E.h[j][2]*slope[i]+E.h[2][2]*slope[i]*slope[j]
                   + E.g[2]*root_h)
    return out


def radial_mapping(classes):
    k = np.minimum(np.arange(SIZE), SIZE-np.arange(SIZE))**2
    square = k[:, None, None]+k[None, :, None]+k[None, None, :]
    lookup = np.full(max(classes)+1, -1, dtype=np.int64)
    lookup[classes] = np.arange(len(classes))
    mapping = lookup[square]
    assert mapping.min() >= 0
    return mapping


def tail_pullback(first_phi, second_phi, previous, masses):
    first = [[I(masses[0]), I(0)], [I(0), I(masses[1])], *first_phi]
    second = [[I(0), I(0), I(0)] for _ in range(2)]+second_phi
    gradients = list(map(exact_box, previous["energy_gradient"]))
    hessians = [list(map(exact_box, row)) for row in previous["energy_hessian"]]
    block = []
    for e, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
        base = sum(g*row[e] for g, row in zip(gradients, second, strict=True))
        correction = sum(first[a][i]*row[b]*first[b][j]
                         for a, row in enumerate(hessians) for b in range(27))
        block.append(base+correction)
    return block


def tail_block(working, record, point, raw, previous, transforms, exponent, sinc, voxel, masses):
    classes, tables = kernel_tables(working, record, point, raw)
    mapping = radial_mapping(classes)
    sums = class_sums(transforms, sinc, mapping, len(classes))
    scale = voxel*SIZE**3*Q(2)**(2*exponent)/S
    first, second, coefficients = [], [], []
    for table, saved_phi in zip(tables, record["phi_intervals_exact"], strict=True):
        terms = []
        for column, j in zip(table, (0, 1, 1, 2), strict=True):
            center, error = dyadic_dot(column, *sums[j])
            terms.append(I((center-error)*scale, (center+error)*scale))
        aa, ab, ba, bb = terms
        total = aa+ab+ba+bb
        exact = exact_box(saved_phi)
        assert max(total.lo, exact.lo) <= min(total.hi, exact.hi)
        cross = ab+ba
        first.append([2*aa+cross, 2*bb+cross])
        second.append([2*aa, cross, 2*bb])
        coefficients.append([total, *first[-1], aa, cross, bb])
    block = tail_pullback(first, second, previous, masses)
    volume = Q(point["a_cell_sums"]["V_exact"]["decimal"])
    direct = amplitude_tail_block(coefficients, masses, raw, previous, volume)
    return [I(max(a.lo, b.lo), min(a.hi, b.hi)) for a, b in zip(block, direct, strict=True)]


def normalized_mass_block(entries, masses, floor):
    a, b, c = entries
    scaled_a, scaled_c = a/masses[0], c/masses[1]
    shift_a, shift_c = scaled_a-floor, scaled_c-floor
    determinant = shift_a*shift_c-b*b/(masses[0]*masses[1])
    assert shift_a.lo > 0 and determinant.lo > 0, float(determinant.lo)
    mass_product = masses[0]*masses[1]
    root = np.sqrt(float(mass_product))
    root_lo, root_hi = Q(float(down(root))), Q(float(up(root)))
    assert 0 < root_lo and root_lo**2 <= mass_product <= root_hi**2
    return scaled_a, b/I(root_lo, root_hi), scaled_c, determinant


def check_archived_wall_model(point, raw, step):
    assert float.fromhex(raw["grid"]["dx"]) == step
    profile = Path(point["provenance"]["profile"]["path"])
    log = profile.with_name(f"log{profile.stem[2:]}.txt").read_text()
    assert "HS_functional = 0 (White-Bear I), HS_form = 0 (vector)" in log
    assert "--n3-wall 0.7 80 " in log.splitlines()[0]


def certify(working, record, point, raw, previous, spectra, phase, sinc):
    rho = frozen_density(point)
    exponent, transforms = frozen_transform(rho, phase)
    voxel = Q(float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"]))
    masses = [Q(v["decimal"]) for v in point["a_cell_sums"]["Ns_exact"]]
    tail = tail_block(working, record, point, raw, previous, transforms, exponent, sinc, voxel, masses)
    fields = [[inverse_weight(transforms[i], s[i], phase, exponent) for s in spectra] for i in range(2)]
    n = [a+b for a, b in zip(*fields, strict=True)]
    aux, wall = wb1_aux(n[3]), wall_second(n[3])
    q0, q1 = [hard_sphere_wall(n, d, aux, wall) for d in fields]
    qjoint = hard_sphere_wall(n, n, aux, wall)
    values = [q0, (qjoint-q0-q1)/2, q1]
    a, b, c = [t+v*voxel for t, v in zip(tail, values, strict=True)]
    a, c = a+masses[0], c+masses[1]
    return normalized_mass_block((a, b, c), masses, MASS_CURVATURE_FLOOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default=",".join(DEFAULT))
    args = parser.parse_args()
    assert np.finfo(np.float64).nmant == 52 and np.finfo(np.float64).tiny/2 > 0
    check_inverse_example()
    source = DIRECT.read_bytes()
    direct = json.loads(source)
    jets = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert jets["direct_certificate_sha256"] == sha256(source).hexdigest()
    previous = {p["point"]: p for p in jets["results"] if p["status"] == "regular_local_C2"}
    selected = set(args.points.split(","))
    assert selected <= previous.keys()
    records = [r for r in direct["results"] if r["point"] in selected]
    spectra, step = fmt_weights()
    phase, sinc = phases(SIZE), sinc_grid(SIZE)
    with TemporaryDirectory(prefix="cdft-scrda-mass-block-interval-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, _ in verified_archive_records(direct, working, records):
            pid = record["point"]
            saved = previous[pid]
            assert saved["point_sha256"] == record["point_sha256"]
            assert saved["raw_sha256"] == point["provenance"]["export_run"]["raw_export_sha256"]
            check_archived_wall_model(point, raw, step)
            output = certify(working, record, point, raw, saved, spectra, phase, sinc)
            print(pid, [(float(v.lo), float(v.hi)) for v in output], flush=True)
    print(f"PASS: {len(records)} frozen mass blocks satisfy C > 0.95 I")


if __name__ == "__main__":
    main()
