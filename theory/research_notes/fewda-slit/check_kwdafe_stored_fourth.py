#!/usr/bin/env python3
"""Differentiate the stored FMSA Hermite pieces with exact rational weights.

Run with CAPTURE, OBSERVED (from build_hermite_arithmetic.sh), and the stock
JOIN probe. The captured binary64 node values and spacings are exact inputs.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from check_engine_hermite_samples import abs_interval, from_hex_dyadic
from check_hermite_remainder import X, cardinal_polynomials


def weights_at(basis, h, t, r):
    return [[Fraction(basis[e][j].diff((X, r)).eval(t)) * h**(j-r)
             for j in range(4)] for e in range(2)]


def derivative(basis, data, nodes, spacing, cell, local, order):
    x = weights_at(basis, spacing[0], local[0], order[0])
    y = weights_at(basis, spacing[1], local[1], order[1])
    return sum(data[(cell[0]+ex)*nodes+cell[1]+ey][4*jy+jx] * x[ex][jx] * y[ey][jy]
               for ex, ey in product(range(2), repeat=2) for jx, jy in product(range(4), repeat=2))


@dataclass
class Sample:
    knot: int
    side: int
    x: float
    secant: Fraction
    active: Fraction
    face: Fraction
    computed_active: tuple[Fraction, ...] | None

    @property
    def stencil_error(self):
        return abs(self.secant-self.active)


def source_intervals(exe, x_values, y, axis):
    def row(x):
        normal, transverse = x.hex(), y.hex()
        a, b = (normal, transverse) if axis == 0 else (transverse, normal)
        return f'{a} {a} {b} {b}\n'

    payload = ''.join(map(row, x_values))
    mode = '--fourth-points' if axis == 0 else '--fourth-other-points'
    result = subprocess.run([exe, '--native-dbh', '--outcore-only', mode],
                            input=payload, text=True, capture_output=True, check=True)
    lines = result.stdout.splitlines()
    assert lines[-1] == 'PASS' and len(lines) == len(x_values)+1
    return [tuple(map(from_hex_dyadic, line.split())) for line in lines[:-1]]


def compare_sources(table, intervals):
    def bounds(value):
        bins = [abs_interval(value(row)-high, value(row)-low)
                for row, (low, high) in zip(table, intervals, strict=True)]
        lo, hi = map(max, zip(*bins))
        print(f'  max error against direct FMSA in [{float(lo):.10g}, {float(hi):.10g}]')
        return lo, hi

    print('  Active polynomial:')
    active = bounds(lambda row: row.active)
    print('  Native stencil:')
    stencil = bounds(lambda row: row.secant)
    return active, stencil


def precise_sample_stencil(join_probe, table, data, nodes, low, spacing, y):
    basis = cardinal_polynomials()
    worst = max(table, key=lambda row: row.stencil_error)
    eps = 1e-4*max(abs(worst.x), 1e-3)
    ty = (Fraction(y)-Fraction(low[1]))/spacing[1]
    iy = int(ty)
    values = [eps]
    for x in (worst.x, worst.x+eps, worst.x-eps):
        tx = (Fraction(x)-Fraction(low[0]))/spacing[0]
        ix = int(tx)
        for order in ((3, 0), (2, 1), (2, 1), (1, 2), (2, 1), (1, 2), (1, 2), (0, 3)):
            values.append(float(derivative(basis, data, nodes, spacing, (ix, iy), (tx-ix, ty-iy), order)))
    result = subprocess.run([join_probe, '--stencils'], text=True, capture_output=True, check=True,
                            input=' '.join(map(repr, values))+'\n')
    corrected = Fraction(float(result.stdout))
    print(f'  at the worst stencil discrepancy, with rational samples rounded once: '
          f'stencil {float(corrected):.12g}, error {float(abs(corrected-worst.active)):.9g}')


def replay(capture, observed, join_probe, nodes, *, native_active, state, axis):
    command = [*state, str(nodes), 'points']

    def run(exe, points=''):
        return subprocess.run([exe, *command], input=points, text=True, capture_output=True, check=True)

    box = tuple(map(float.fromhex, run(capture).stdout.splitlines()[0].split()))
    low, high = box[:2], box[2:]
    if axis == 1:
        low, high = low[::-1], high[::-1]
    step = tuple((hi-lo)/(nodes-1) for lo, hi in zip(low, high))
    spacing = tuple(map(Fraction, step))
    y = low[1]+.85*(high[1]-low[1])
    ty = (Fraction(y)-Fraction(low[1]))/spacing[1]
    iy = int(ty)
    records, queries = [], []
    for i in range(1, nodes-1):
        face = low[0]+i*step[0]
        for side in (-1, 1):
            x = face+side*.25e-4*max(abs(face), 1e-3)
            eps = 1e-4*max(abs(x), 1e-3)
            u = (Fraction(x)-Fraction(low[0]))/spacing[0]
            ix = i-1 if side == -1 else i
            assert int(u) == ix
            records.append((i, side, x, eps, ix, u-ix))
            queries.extend((x, x+eps, x-eps))
    points = ''.join(' '.join(z.hex() for z in ((x, y) if axis == 0 else (y, x)))+'\n'
                     for x in queries)
    trace = run(observed, points)
    assert trace.stdout == run(capture, points).stdout
    stored = [line.removeprefix('stored ') for line in trace.stderr.splitlines() if line.startswith('stored ')]
    data = [tuple(Fraction(float.fromhex(w)) for w in line.split()) for line in stored]
    assert len(data) == nodes**2 and all(len(row) == 16 for row in data)

    third = np.array([list(map(float.fromhex, line.split()[-4:]))
                      for line in trace.stdout.splitlines()[1:-1]])
    if axis == 1:
        data = [tuple(data[j*nodes+i][4*jx+jy] for jy in range(4) for jx in range(4))
                for i in range(nodes) for j in range(nodes)]
        third = third[:, ::-1]
    third = third[:, [0, 1, 1, 2, 1, 2, 2, 3]].reshape(len(records), 24)
    native = subprocess.run([join_probe, '--stencils'], text=True, capture_output=True, check=True,
                            input=''.join(' '.join(map(repr, [r[3], *t.tolist()]))+'\n'
                                          for r, t in zip(records, third, strict=True)))
    secants = [Fraction(float(w)) for w in native.stdout.splitlines()]
    computed_active = [None] * len(records)
    if native_active:
        payload = []
        for _, _, x, _, ix, _ in records:
            slots = [v for ey, ex in product(range(2), repeat=2)
                     for v in data[(ix+ex)*nodes+iy+ey]]
            t = (x-low[0])/step[0]-ix, (y-low[1])/step[1]-iy
            assert all(0 < u < 1 for u in t)
            values = [*step, x, y, *low]
            payload.append(' '.join([*map(repr, values), str(ix), str(iy),
                                     *(repr(float(v)) for v in slots)]))
        native = subprocess.run([join_probe, '--active-fourth'], text=True, capture_output=True, check=True,
                                input='\n'.join(payload)+'\n')
        computed_active = [tuple(Fraction(float(w)) for w in line.split())
                           for line in native.stdout.splitlines()]
    basis = cardinal_polynomials()
    scanned = []
    for (i, side, x, _, ix, tx), secant, computed in zip(records, secants, computed_active, strict=True):
        current = derivative(basis, data, nodes, spacing, (ix, iy), (tx, ty-iy), (4, 0))
        on_face = derivative(basis, data, nodes, spacing, (ix, iy), (i-ix, ty-iy), (4, 0))
        scanned.append(Sample(i, side, x, secant, current, on_face, computed))
    if native_active:
        precise_sample_stencil(join_probe, scanned, data, nodes, low, spacing, y)
    return y, scanned


def summarize(scanned, nodes):
    worst = max(scanned, key=lambda row: row.stencil_error)
    jumps = [abs(right.face-left.face) for left, right in zip(scanned[::2], scanned[1::2], strict=True)]
    print(f'{nodes} knots/axis, {len(scanned)} queries: largest abs error {float(worst.stencil_error):.9g}, '
          f'knot {worst.knot} side {worst.side} x {worst.x:.15g}, '
          f'stencil {float(worst.secant):.12g}, active {float(worst.active):.12g}')
    print(f'  largest absolute face jump {float(max(jumps)):.9g}')
    if worst.computed_active is not None:
        labels = ('binary64', 'extended factored', 'binary64 with cubic removed')
        thresholds = (None, 2e-7 if nodes == 17 else 2e-5, 2e-7 if nodes == 17 else 2e-6)
        for i, (label, maximum) in enumerate(zip(labels, thresholds, strict=True)):
            arithmetic = max(abs(row.computed_active[i]-row.active) for row in scanned)
            print(f'  {label} contraction vs rational stored polynomial {float(arithmetic):.9g}')
            if maximum is not None:
                assert arithmetic < maximum
    return worst.stencil_error, max(jumps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('observed', type=Path)
    parser.add_argument('join_probe', type=Path)
    parser.add_argument('--extended-capture', type=Path)
    parser.add_argument('--extended-observed', type=Path)
    parser.add_argument('--interval-probe', type=Path)
    parser.add_argument('--native-active', action='store_true')
    parser.add_argument('--state', nargs=2, default=('.04', '.36'))
    parser.add_argument('--axis', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if bool(args.extended_capture) != bool(args.extended_observed):
        parser.error('extended capture and observation are both required')
    for nodes in (17, 65):
        print('Stock nodes')
        y, stock = replay(args.capture.resolve(), args.observed.resolve(), args.join_probe.resolve(), nodes,
                          native_active=args.native_active, state=args.state, axis=args.axis)
        err, jump = summarize(stock, nodes)
        if tuple(args.state) == ('.04', '.36') and args.axis == 0:
            assert err > (4e-4 if nodes == 17 else 0.1)
        intervals = None
        if args.interval_probe:
            intervals = source_intervals(args.interval_probe.resolve(), [r.x for r in stock], y, args.axis)
            stock_error, _ = compare_sources(stock, intervals)
        if args.extended_observed:
            print('Extended-precision value nodes')
            wide_y, wide = replay(args.extended_capture.resolve(), args.extended_observed.resolve(),
                                  args.join_probe.resolve(), nodes, native_active=args.native_active,
                                  state=args.state, axis=args.axis)
            assert wide_y == y and [r.x for r in wide] == [r.x for r in stock]
            _, wide_jump = summarize(wide, nodes)
            assert wide_jump < jump
            if intervals:
                wide_error, _ = compare_sources(wide, intervals)
                assert wide_error[1] < stock_error[0]
    print('PASS: stored Hermite active-piece fourth derivative replay')
