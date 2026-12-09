#!/usr/bin/env python3
"""Bracket the compiled FMSA Hermite adapter's errors at declared cell samples."""

from fractions import Fraction as Q
from itertools import product
from math import floor
import subprocess
import sys

import numpy as np

from check_hermite_midpoints import ORDERS, STATES
from check_hermite_remainder import X, cardinal_polynomials
from check_masked_step_energy import enclose_derivatives


def compare_box(capture, probe, state, nodes, mode):
    raw = subprocess.check_output([capture, *state, str(nodes), mode], text=True).splitlines()
    assert raw[-1] == "PASS"
    lo_x, lo_y, hi_x, hi_y = map(float.fromhex, raw[0].split())
    actual = np.array([[float.fromhex(word) for word in line.split()] for line in raw[1:-1]])
    count = (nodes-1)**2*(1 if mode == "centers" else 5)
    assert actual.shape == (count, 12) and np.isfinite(actual).all()
    x, y = actual[:, :2].T
    assert (lo_x < x).all() and (x < hi_x).all() and (lo_y < y).all() and (y < hi_y).all()
    coordinates = [[(Q(float(x)),)*2 for x in axis] for axis in (x, y)]
    direct = enclose_derivatives([probe, "--native-dbh", "--outcore-only", "--hermite-node-jets"], coordinates, 16)
    bounds = []
    for order in range(4):
        columns = [i for i, (a, b) in enumerate(ORDERS) if a+b == order]
        source = direct[:, [4*ORDERS[i][0]+ORDERS[i][1] for i in columns]]
        observed = actual[:, [i+2 for i in columns]]
        lower = np.nextafter(observed-source[:, :, 1], -np.inf)
        upper = np.nextafter(observed-source[:, :, 0], np.inf)
        absolute_lo = np.maximum(np.maximum(lower, -upper), 0)
        absolute_hi = np.maximum(abs(lower), abs(upper))
        witness = np.unravel_index(np.argmax(absolute_lo), absolute_lo.shape)
        point = tuple(actual[witness[0], :2])
        derivative = ORDERS[columns[witness[1]]]
        maximum = (float(absolute_lo.max()), float(absolute_hi.max()))
        bounds.append(maximum)
        print("order", order, "max in", maximum,
              "lower-bound witness", point, derivative)
    return bounds


def to_hex_dyadic(value):
    exponent = value.denominator.bit_length()-1
    assert value.denominator == 1 << exponent and abs(value.numerator).bit_length() <= 64
    sign = "-" if value < 0 else ""
    return f"{sign}0x{abs(value.numerator):x}p-{exponent}"


def from_hex_dyadic(token):
    sign = -1 if token.startswith("-") else 1
    mantissa, exponent = token.lstrip("+-").split("p")
    assert mantissa.startswith("0x")
    whole, _, fractional = mantissa[2:].partition(".")
    return sign*Q(int(whole+fractional, 16))*Q(2)**(int(exponent)-4*len(fractional))


def wide_points(probe, coordinates):
    records = []
    for x, y in coordinates:
        records.append(" ".join(map(to_hex_dyadic, (x, x, y, y))))
    raw = subprocess.check_output([probe, "--native-dbh", "--outcore-only", "--hermite-wide-jets"],
                                  input="\n".join(records)+"\n", text=True).splitlines()
    assert raw[-1] == "PASS" and len(raw) == len(records)+1
    flat = [list(map(from_hex_dyadic, line.split())) for line in raw[:-1]]
    assert all(len(line) == 32 for line in flat)
    return [[(lo, hi) for lo, hi in zip(line[::2], line[1::2])] for line in flat]


def abs_interval(lo, hi):
    assert lo <= hi
    return max(Q(0), lo, -hi), max(abs(lo), abs(hi))


def check_witness(capture, probe):
    state = ("0.04", "0.36")
    point = tuple(Q(x) for x in (0.04319352987724604, 0.9315132952772118))
    order = (3, 0)
    basis = cardinal_polynomials()
    reference = wide_points(probe, [point])[0][4*order[0]+order[1]]
    for nodes in (17, 65):
        query = " ".join(map(to_hex_dyadic, point))+"\n"
        raw = subprocess.check_output([capture, *state, str(nodes), "points"], input=query,
                                      text=True).splitlines()
        assert raw[-1] == "PASS" and len(raw) == 3
        box = [Q(float.fromhex(word)) for word in raw[0].split()]
        row = [Q(float.fromhex(word)) for word in raw[1].split()]
        assert tuple(row[:2]) == point
        spacing = [(hi-lo)/(nodes-1) for lo, hi in zip(box[:2], box[2:])]
        offsets = [(x-lo)/h for x, lo, h in zip(point, box[:2], spacing)]
        index = [floor(t) for t in offsets]
        local = [t-i for t, i in zip(offsets, index)]
        assert all(0 <= t <= 1 for t in local)
        corners = list(product(range(2), repeat=2))
        grid = [tuple(lo+h*(i+e) for lo, h, i, e in zip(box[:2], spacing, index, corner))
                for corner in corners]
        jets = wide_points(probe, grid)
        p_lo = p_hi = Q(0)
        for (ex, ey), jet in zip(corners, jets):
            for j, k in product(range(4), repeat=2):
                wx = Q(basis[ex][j].diff((X, order[0])).eval(local[0]))*spacing[0]**(j-order[0])
                wy = Q(basis[ey][k].diff((X, order[1])).eval(local[1]))*spacing[1]**(k-order[1])
                low, high = sorted(wx*wy*v for v in jet[4*j+k])
                p_lo += low
                p_hi += high
        ideal = abs_interval(p_lo-reference[1], p_hi-reference[0])
        observed = row[ORDERS.index(order)+2]
        engine = abs_interval(observed-reference[1], observed-reference[0])
        print(nodes, "nodes common point exact-interpolant error bracket",
              tuple(map(float, ideal)), "compiled error bracket", tuple(map(float, engine)))
        if nodes == 65:
            assert engine[0] > Q("5.79e-5") and engine[0]-ideal[1] > Q("5.52e-5")
        else:
            assert engine[1] < Q("1e-6") and ideal[1] < Q("3e-8")
    print("PASS")


def main(capture, probe, count="17", mode="quarters"):
    if count == "witness":
        check_witness(capture, probe)
        return
    nodes = int(count)
    summaries = []
    for state in STATES:
        print("reservoir", *state, "nodes", nodes, "samples", mode, flush=True)
        summaries.append(compare_box(capture, probe, state, nodes, mode))
    for k, (lo, hi) in enumerate(np.max(summaries, axis=0)):
        print("all boxes, order", k, "maximum bracket", (lo, hi))
    print("PASS")


if __name__ == "__main__":
    main(*sys.argv[1:])
