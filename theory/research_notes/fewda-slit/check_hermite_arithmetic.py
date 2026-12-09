#!/usr/bin/env python3
"""Trace third-partial errors and test wider arithmetic in the value slot.

Lean: hermiteQuadraticStorageSplit in HermiteWeightedRemainder.lean.
Run: python3 -B check_hermite_arithmetic.py CAPTURE TRACE INTERVAL [WIDE_VALUE] -> PASS.
"""

from fractions import Fraction as Q
from itertools import product
from math import factorial, floor
import subprocess
import sys

from check_engine_hermite_samples import from_hex_dyadic, to_hex_dyadic, wide_points
from check_hermite_midpoints import ORDERS
from check_hermite_remainder import X, cardinal_polynomials


QUERIES = (
    (("0.04", "0.36"), (0.04319352987724604, 0.9315132952772118), (3, 0)),
    (("0.36", "0.04"), (0.9730326391951285, 0.09449398333391011), (0, 3)),
    (("0.2", "0.2"), (0.4788247875351039, 0.5038069503630224), (0, 3)),
)
SLOTS = tuple(product(range(4), repeat=2))


def words(line):
    return tuple(map(from_hex_dyadic, line.split()))


def capture_nodes(capture, observed, state, nodes, point):
    query = " ".join(map(to_hex_dyadic, point))+"\n"
    args = [*state, str(nodes), "points"]
    baseline = subprocess.run([capture, *args], input=query, check=True, text=True,
                              capture_output=True)
    traced = subprocess.run([observed, *args], input=query, check=True, text=True,
                            capture_output=True)
    assert traced.stdout == baseline.stdout
    box, row, status = traced.stdout.splitlines()
    assert status == "PASS" and words(row)[:2] == point
    lines = traced.stderr.splitlines()
    count = nodes**2
    assert len(lines) == 2*count+1
    assert all(line.startswith("raw ") for line in lines[:count])
    assert lines[count].startswith("mf ")
    assert all(line.startswith("stored ") for line in lines[count+1:])
    raw = [words(line.removeprefix("raw ")) for line in lines[:count]]
    mf = words(lines[count].removeprefix("mf "))
    data = [words(line.removeprefix("stored ")) for line in lines[count+1:]]
    assert all(len(x) == 18 for x in raw) and all(len(x) == 16 for x in data)
    return words(box), words(row)[2:], raw, data, mf


def interval_sum(weights, intervals):
    lo = hi = Q(0)
    for w, pair in zip(weights, intervals):
        a, b = sorted(w*v for v in pair)
        lo += a
        hi += b
    return lo, hi


def diff(before, after):
    return after[0]-before[1], after[1]-before[0]


def show(bounds):
    return tuple(map(float, bounds))


def quadratic_jet(coefficients, point, order):
    x, y = point
    a, b = order
    terms = ((2, 0), (1, 1), (0, 2))
    return sum((coeff*Q(factorial(j), factorial(j-a))*Q(factorial(k), factorial(k-b))
                * x**(j-a)*y**(k-b)
                for coeff, (j, k) in zip(coefficients, terms) if j >= a and k >= b), Q(0))


def decompose(capture, observed, probe, basis, state, nodes, point, order, wide_value):
    box, compiled, raw, stored, mf = capture_nodes(capture, observed, state, nodes, point)
    assert box[:2] == (0, 0)
    spacing = [hi/(nodes-1) for hi in box[2:]]
    offset = [value/h for value, h in zip(point, spacing)]
    cell = [floor(t) for t in offset]
    local = [t-i for t, i in zip(offset, cell)]
    assert all(0 < t < 1 for t in local)
    corners = list(product(range(2), repeat=2))
    indices = [(cell[0]+e)*nodes+cell[1]+f for e, f in corners]
    nominal = [((cell[0]+e)*spacing[0], (cell[1]+f)*spacing[1]) for e, f in corners]
    sampled = [raw[i][:2] for i in indices]
    assert all(abs(p-q) <= abs(p)*Q(1, 2**52) for pair, other in zip(nominal, sampled)
               for p, q in zip(pair, other))
    direct_jet, *jets = wide_points(probe, [point, *nominal, *sampled])
    direct = direct_jet[4*order[0]+order[1]]
    exact_node_jets, sampled_jet = jets[:4], jets[4:]
    weights = []
    for e, f in corners:
        for j, k in SLOTS:
            xweight = Q(basis[e][j].diff((X, order[0])).eval(local[0]))*spacing[0]**(j-order[0])
            yweight = Q(basis[f][k].diff((X, order[1])).eval(local[1]))*spacing[1]**(k-order[1])
            weights.append(xweight*yweight)
    def flatten(jets):
        return [entry for jet in jets for entry in jet]

    exact = interval_sum(weights, flatten(exact_node_jets))
    geometry = interval_sum(weights, flatten(sampled_jet))
    displacement = [(Q(0), Q(0)) if v == u else diff(nominal_range, sample_range)
                    for u, v, before, after in zip(nominal, sampled, exact_node_jets, sampled_jet)
                    for nominal_range, sample_range in zip(before, after)]
    coordinate_effect = interval_sum(weights, displacement)
    # The source AD node layout has the first axis varying fastest, in
    # contrast to the (j,k) iteration used in the interval probe.
    ad_nodes = [raw[i][2+4*k+j] for i in indices for j, k in SLOTS]
    table_nodes = [stored[i][4*k+j] for i in indices for j, k in SLOTS]
    ad = sum(w*v for w, v in zip(weights, ad_nodes))
    rounded = sum(w*v for w, v in zip(weights, table_nodes))
    # Restore the exact mean field at the captured node coordinates
    # when attributing rounding introduced by its subtraction.
    coeff = (mf[0]/2, (mf[1]+mf[2])/2, mf[3]/2)
    q_nominal = [quadratic_jet(coeff, node, slot) for node in nominal for slot in SLOTS]
    q_sampled = [quadratic_jet(coeff, node, slot) for node in sampled for slot in SLOTS]
    assert sum(w*v for w, v in zip(weights, q_nominal)) == 0
    q_displacement = sum(w*v for w, v in zip(weights, q_sampled))
    result = compiled[ORDERS.index(order)]
    print("reservoir", state, "nodes", nodes, "query", tuple(map(float, point)), "derivative", order)
    pieces = (
        ("ideal interpolation", diff(direct, exact)),
        ("rounded node coordinates for source", coordinate_effect),
        ("rounded source AD", diff(geometry, (ad, ad))),
        ("mean-field subtraction and storage", (rounded+q_displacement-ad,)*2),
        ("mean-field node coordinates", (-q_displacement,)*2),
        ("compiled polynomial evaluation", (result-rounded,)*2),
        ("total", diff(direct, (result, result))),
    )
    for label, bounds in pieces:
        print("  ", label, show(bounds))
    # The correlated coordinate enclosure can make the sum tighter than
    # independent interval recomputation. The boxes must overlap.
    assert sum(bounds[0] for _, bounds in pieces[:-1]) <= pieces[-1][1][1]
    assert sum(bounds[1] for _, bounds in pieces[:-1]) >= pieces[-1][1][0]
    if state == ("0.04", "0.36") and nodes == 65:
        assert pieces[2][1][0] > Q("6e-5")
        assert abs(result-rounded) < Q("6e-7")
    for slot, (j, k) in enumerate(SLOTS):
        ids = [16*corner+slot for corner in range(4)]
        source = interval_sum([weights[i] for i in ids],
                              [sampled_jet[i//16][i%16] for i in ids])
        read = sum(weights[i]*ad_nodes[i] for i in ids)
        stored_difference = sum(weights[i]*(table_nodes[i]+q_sampled[i]-ad_nodes[i]) for i in ids)
        slot_error = diff(source, (read, read))
        print("  slot", j, k, "AD", show(slot_error), "storage", float(stored_difference))
        if state == ("0.04", "0.36") and nodes == 65 and (j, k) == (0, 0):
            assert slot_error[0] > Q("6e-5")


    if wide_value is not None:
        query = " ".join(map(to_hex_dyadic, point))+"\n"
        raw = subprocess.check_output([wide_value, *state, str(nodes), "points"],
                                      input=query, text=True).splitlines()
        assert len(raw) == 3 and words(raw[0]) == box and raw[-1] == "PASS"
        row = words(raw[1])
        assert row[:2] == point
        widened = row[2+ORDERS.index(order)]
        error = diff(direct, (widened, widened))
        print("   wide value slot", show(error))
        if state == ("0.04", "0.36") and nodes == 65:
            assert max(map(abs, error)) < Q("2.08e-7")


def main(capture, observed, probe, wide_value=None):
    basis = cardinal_polynomials()
    for state, coords, order in QUERIES:
        point = tuple(map(Q, coords))
        for nodes in (17, 65):
            decompose(capture, observed, probe, basis, state, nodes, point, order, wide_value)
    print("PASS")


if __name__ == "__main__":
    main(*sys.argv[1:])
