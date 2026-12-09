#!/usr/bin/env python3
"""Independently reconstruct the frozen scRDA ray polynomials from raw exports.

Review target: cpp scrda-cert-data 38e5c0bc6, scrda_cert_inputs/layerA.
Only stdlib exact rationals are used. No package-generator or certificate code
is imported. This checks coefficient containment and EXACT joint jets, not
FFTW/libm error assumptions or continuum FMSA. Lean: none yet for this audit;
the general bracket argument is in CDFT/CellRdaContinuation.lean.

Run: python3 -I tools/audit_scrda_polynomials.py /path/to/scrda_cert_inputs/full
Expected: 100 points, 150 main pieces, 50 exact C1 joints; PASS.
Use --output /tmp/review.json for a reproducible machine-readable record.
The engine and supplied package are always read only.
"""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import comb, isqrt, sqrt
from pathlib import Path


def ieee(s):
    return Q(float.fromhex(s))


def add(a, b):
    return [(a[i] if i < len(a) else Q(0)) +
            (b[i] if i < len(b) else Q(0)) for i in range(max(len(a), len(b)))]


def scale(a, c):
    return [v * c for v in a]


def mul(a, b):
    out = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def power(a, n):
    out = [Q(1)]
    for _ in range(n):
        out = mul(out, a)
    return out


def derivative(a):
    return [i * a[i] for i in range(1, len(a))] or [Q(0)]


def value(a, x):
    out = Q(0)
    for c in reversed(a):
        out = out * x + c
    return out


def compose(a, affine):
    out = [Q(0)]
    for i, c in enumerate(a):
        out = add(out, scale(power(affine, i), c))
    return out


def pad(a):
    assert len(a) <= 7
    return a + [Q(0)] * (7 - len(a))


def contained(exact, boxes):
    assert len(exact) == len(boxes)
    return all(Q(b['lo']) <= c <= Q(b['hi']) for c, b in zip(exact, boxes))


def hermite_axis(nodes, u, t):
    """Derivative of global Lagrange basis, then cubic endpoint interpolation.

    Five nodes use one degree-four cardinal polynomial for each slope. This
    intentionally differs from the exporter's barycentric weight product.
    """
    assert len(nodes) == 5 and all(a < b for a, b in zip(nodes, nodes[1:]))
    if u * t <= nodes[0] or u * t >= nodes[-1]:
        k = 0 if u * t <= nodes[0] else len(nodes) - 1
        return [[Q(int(i == k))] for i in range(len(nodes))], 'clamp'
    seg = next(i for i in range(4) if nodes[i] < u * t < nodes[i + 1])
    x0, x1 = nodes[seg:seg + 2]
    dx = x1 - x0
    cardinals = []
    for i, xi in enumerate(nodes):
        lag = [Q(1)]
        for j, xj in enumerate(nodes):
            if i != j:
                lag = mul(lag, [-xj / (xi - xj), 1 / (xi - xj)])
        dlag = derivative(lag)
        y0, y1 = Q(int(i == seg)), Q(int(i == seg + 1))
        d0, d1 = value(dlag, x0), value(dlag, x1)
        cubic = [y0, dx * d0, 3 * (y1 - y0) - dx * (2 * d0 + d1),
                 2 * (y0 - y1) + dx * (d0 + d1)]
        cardinals.append(compose(cubic, [-x0 / dx, u / dx]))
    return cardinals, str(seg)


def spline_ray(table, u, t):
    """Cubic B-splines from their truncated-power definition, plus mean field."""
    ns = table['nodes']
    lo, hi = [list(map(ieee, table[k])) for k in ('lo', 'hi')]
    # The defining cell spacing is itself the engine's rounded binary64 value.
    h = [Q((float(hi[d]) - float(lo[d])) / (ns[d] - 1)) for d in range(2)]
    cells = [max(0, min(ns[d] - 2, (t * u[d] - lo[d]) // h[d])) for d in range(2)]
    bases = []
    for d in range(2):
        axis = []
        for a in range(4):
            # B3(tau+3-a) = sum_k (-1)^k choose(4,k) (tau+3-a-k)_+^3 / 6.
            p = [Q(0)]
            for k in range(4 - a):
                aff = [(3 - a - k) - cells[d] - lo[d] / h[d], u[d] / h[d]]
                p = add(p, scale(power(aff, 3), Q((-1) ** k * comb(4, k), 6)))
            axis.append(p)
        bases.append(axis)
    coeff = list(map(ieee, table['coef']))
    assert table['coef_shape'] == [ns[0] + 2, ns[1] + 2]
    f = [Q(0)]
    for a in range(4):
        for b in range(4):
            c = coeff[(cells[0] + a) * (ns[1] + 2) + cells[1] + b]
            f = add(f, scale(mul(bases[0][a], bases[1][b]), c))
    mf = list(map(ieee, table['mf_moment']))
    f = add(f, [Q(0), Q(0), sum(u[i] * u[j] * mf[2 * i + j] / 2
                                      for i in range(2) for j in range(2))])
    return pad(f), cells, h, lo, hi


def exact_profile_sums(profile):
    """Accumulate dyadic values as integers, independently of exported sums."""
    with profile.open() as f:
        nx, ny, nz, ns = map(int, f.readline().split())
        acc = [0] * ns
        count = 0
        for count, line in enumerate(f, 1):
            n, den = float(line).as_integer_ratio()
            acc[(count - 1) // (nx * ny * nz)] += n * ((1 << 1074) // den)
    nc = nx * ny * nz
    assert ns == 2 and count == ns * nc
    return [Q(n, 1 << 1074) for n in acc], nc


def jets_agree(left, right, t, order):
    for _ in range(order + 1):
        if value(left, t) != value(right, t):
            return False
        left, right = derivative(left), derivative(right)
    return True


def budget_evaluation_diagnostic():
    """Expose cancellation in the peer's displayed FFT budget constants.

    This compares the formula with its binary64 evaluation; it does not
    establish that the formula bounds FFTW. The 1% final safety factor is
    larger than this particular error, so this finding alone is not evidence
    that a root margin fails.
    """
    u = Q(1, 2**53)
    q = 10**40
    k = isqrt(2 * q * q)
    exact_ef = []
    for root2 in (Q(k, q), Q(k + 1, q)):
        eta = 2 * u + 4 * u / (1 - 4 * u) * (root2 + 2 * u)
        e1 = 10 * eta / (1 - 10 * eta)
        exact_ef.append((1 + e1)**3 - 1)
    uf = float(u)
    eta_f = 2 * uf + (4 * uf / (1 - 4 * uf)) * (sqrt(2) + 2 * uf)
    e1_f = 10 * eta_f / (1 - 10 * eta_f)
    ef_f = (1 + e1_f)**3 - 1
    assert Q(ef_f) < exact_ef[0] * (1 - Q(1, 10**9))
    rel = [(Q(ef_f) - e) / e for e in reversed(exact_ef)]
    return dict(binary64_eF=ef_f, formula_eF_enclosure=list(map(str, exact_ef)),
                relative_evaluation_error_enclosure=list(map(str, rel)),
                relative_evaluation_error_approx=float(rel[0]),
                conclusion='P5 must not assert <=1e-9 relative evaluation error for all budget expressions; '
                'FFT assumptions and total outward budget remain separate obligations.')


def audit_point(pkg, pid):
    p = json.loads((pkg / 'points' / (pid + '.json')).read_text())
    rawpath = pkg.parent / 'runs/export' / pid / ('raw_' + pid + '.json')
    raw = json.loads(rawpath.read_text())
    assert raw['window']['tensor'] and not p['a_cell_sums']['masked']
    prof = Path(p['provenance']['profile']['path'])
    assert sha256(prof.read_bytes()).hexdigest() == p['provenance']['profile']['sha256']
    sums, nc = exact_profile_sums(prof)
    h = ieee(raw['grid']['cell_measure'])
    assert nc == p['a_cell_sums']['nc']
    assert [h * s for s in sums] == [Q(x['decimal']) for x in p['a_cell_sums']['Ns_exact']]
    n = h * sum(sums)
    assert n == Q(p['a_cell_sums']['N_exact']['decimal']) and n > 0
    assert h * nc == Q(p['a_cell_sums']['V_exact']['decimal'])
    assert contained([sum(sums) / nc], [p['a_cell_sums']['c_exact']])
    u = [s / sum(sums) for s in sums]
    nodes = [list(map(ieee, axis['nodes'])) for axis in raw['window']['axes']]
    phi = list(map(ieee, raw['cell']['Phi']))
    assert phi == list(map(ieee, p['b_Phi']['Phi_engine']['hex'])) and len(phi) == 25
    joints = 0
    piece_count = 0
    boxes = [p['certification_bracket']]
    if p['certification_bracket'].get('knot_free_alternative'):
        boxes.append(p['certification_bracket']['knot_free_alternative'])
    for bi, cb in enumerate(boxes):
        a, b = [Q(cb[k]['exact']) for k in ('a', 'b')]
        assert 0 < a < b
        previous = None
        for pc in cb['pieces']:
            left, right = map(Q, pc['t_range_exact'])
            assert left < right and (left == a if previous is None else left == previous[0])
            mid = (left + right) / 2
            axes = [hermite_axis(nodes[d], u[d], mid) for d in range(2)]
            assert [ax[1] for ax in axes] == pc['window_segments']
            # Every model breakpoint must be in the cut list, never hidden inside a piece.
            assert all(not left < x / u[d] < right for d in range(2) for x in nodes[d])
            lam = [pad(mul(axes[0][0][i], axes[1][0][j])) for j in range(5) for i in range(5)]
            f, cells, sh, slo, shi = spline_ray(raw['tail_table'], u, mid)
            assert cells == pc['spline_cell']
            assert all(not left < (slo[d] + k * sh[d]) / u[d] < right
                       for d in range(2) for k in range(raw['tail_table']['nodes'][d]))
            # No low-face clamp or extrapolated cell is used in these certificates.
            assert all(slo[d] < a * u[d] < b * u[d] < shi[d] for d in range(2))
            big_lam = [sum(lam[m][k] * phi[m] for m in range(25)) for k in range(7)]
            assert contained(f, pc['F_coeffs_a0_to_a6']), (pid, 'F containment')
            assert len(pc['lambda_m_coeffs']) == 25
            assert all(contained(l, box) for l, box in zip(lam, pc['lambda_m_coeffs'])), (pid, 'lambda containment')
            assert contained(big_lam, pc['Lambda_coeffs_sum_lambda_m_Phi_m']), (pid, 'Lambda containment')
            if previous:
                _, pf, plam = previous
                assert jets_agree(pf, f, left, 2), (pid, 'F not C2')
                assert all(jets_agree(v, w, left, 1) for v, w in zip(plam, lam)), (pid, 'lambda not C1')
                if bi == 0:
                    joints += 1
            previous = right, f, lam
            if bi == 0:
                piece_count += 1
        assert previous[0] == b
    return dict(point=pid, main_pieces=piece_count, exact_C1_joints=joints,
                raw_sha256=sha256(rawpath.read_bytes()).hexdigest(), PASS=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    pkg = args.package.resolve()
    ids = json.loads((pkg / 'manifest.json').read_text())['trial_points']
    assert len(ids) == 100 and set(ids) == {f'{leg}_{i:02d}' for leg in ('asc', 'desc') for i in range(1, 51)}
    # A tiny nonzero jump can hide inside overlapping outward enclosures.
    assert not jets_agree([Q(0), Q(1)], [Q(1, 10**80), Q(1)], Q(1), 0)
    results = []
    for pid in ids:
        r = audit_point(pkg, pid)
        results.append(r)
        print(f'{pid}: {r["main_pieces"]} pieces, exact joint jets and coefficient containment PASS', flush=True)
    report = dict(package=str(pkg), points=len(results),
                  main_pieces=sum(r['main_pieces'] for r in results),
                  exact_C1_joints=sum(r['exact_C1_joints'] for r in results),
                  budget_evaluation_diagnostic=budget_evaluation_diagnostic(),
                  results=results, PASS=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'{report["points"]} points; {report["main_pieces"]} main pieces; '
          f'{report["exact_C1_joints"]} exact C1 joints; PASS')


if __name__ == '__main__':
    main()
