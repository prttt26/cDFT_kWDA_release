"""Bound the conditional energy curvature jumps at the archived scRDA knots.

See reports/scRDA-local-derivatives.md, "The remaining window knots".
Lean: CellRdaImplicit.cellRda_local_root_mixed_formula and
CellRdaEnergyChain.cellRda_energy_pullback_second for the smooth side formulas.
Run: python -B tools/certify_scrda_knot_jumps.py
"""

from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import sympy as sp

import audit_scrda_polynomials as audit
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_phi import Interval


def check_jump_algebra():
    x, left, right, leading = sp.symbols("x h_L h_R a")
    difference = leading*x**2*((x+left)**2-(x-right)**2)
    assert sp.expand(sp.diff(difference, x, 2).subs(x, 0)-2*leading*(left**2-right**2)) == 0
    contraction, denominator, jacobian, dp, dt, tangent = sp.symbols("J D G_t dp dt r_p", nonzero=True)
    jump = -contraction/denominator
    pullback = -denominator/(2*jacobian)*jump*(dp*dp+2*dp*dt*tangent+dt*dt*tangent**2)
    assert sp.factor(pullback-contraction*(dp+dt*tangent)**2/(2*jacobian)) == 0


def cardinal_jump(nodes, index):
    knot = nodes[index]
    left = audit.hermite_axis(nodes, Q(1), (nodes[index-1]+knot)/2)[0]
    right = audit.hermite_axis(nodes, Q(1), (knot+nodes[index+1])/2)[0]
    assert all(audit.jets_agree(a, b, knot, 1) for a, b in zip(left, right, strict=True))
    result = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        jump_poly = audit.derivative(audit.derivative(audit.add(b, audit.scale(a, -1))))
        jump = audit.value(jump_poly, knot)
        leading = Q(1)
        for j, node in enumerate(nodes):
            if i != j:
                leading /= nodes[i]-node
        assert jump == 2*leading*((knot-nodes[index-1])**2-(nodes[index+1]-knot)**2)
        result.append(jump)
    return result


def cardinal_values(nodes, x):
    if x in nodes:
        return [Q(int(x == node)) for node in nodes]
    return [audit.value(p, x) for p in audit.hermite_axis(nodes, Q(1), x)[0]]


def tensor_contraction(factors, phi):
    weights = [a*b for b in factors[1] for a in factors[0]]
    return sum((a*b for a, b in zip(weights, phi, strict=True)), Interval(0))


def energy_jump_bound(record, point, raw, previous):
    sums = point["a_cell_sums"]
    masses = [Q(v["decimal"]) for v in sums["Ns_exact"]]
    mass = sum(masses)
    mean = mass/Q(sums["V_exact"]["decimal"])
    fractions = [value/mass for value in masses]
    xe = audit.ieee(point["d_root"]["rhohat_final"]["hex"])
    error = Q(record["root_error_abs_upper_exact"])
    left, right = xe-error, xe+error
    assert [left, right] == list(map(Q, previous["root_interval_exact"]))
    a, b = (Q(point["certification_bracket"][key]["exact"]) for key in ("a", "b"))
    assert 0 < a <= left < right <= b
    window = [list(map(audit.ieee, axis["nodes"])) for axis in raw["window"]["axes"]]
    assert all(nodes[0] < fractions[i]*left < fractions[i]*right < nodes[-1]
               for i, nodes in enumerate(window))
    active = [(axis, k, node/fractions[axis]) for axis, nodes in enumerate(window)
              for k, node in enumerate(nodes) if left <= node/fractions[axis] <= right]
    assert all(0 < k < 4 for _, k, _ in active)
    assert sorted(t for _, _, t in active) == sorted(map(Q, previous["intersecting_knots_exact"]))
    table = raw["tail_table"]
    energy, _, step, origin, _ = audit.spline_ray(table, fractions, xe)
    assert all(not left <= (origin[i]+index*step[i])/fractions[i] <= right
               for i, count in enumerate(table["nodes"]) for index in range(count))
    eta = Q(record["eta_lower_exact"])
    assert eta > 0
    phi = [Interval(*map(Q, bounds)) for bounds in record["phi_intervals_exact"]]
    total = Q(0)
    all_c2 = True
    for axis, k, t in active:
        weights = [cardinal_values(nodes, t*fraction) for nodes, fraction in zip(window, fractions, strict=True)]
        psi_slope = (t*audit.value(audit.derivative(energy), t)-audit.value(energy, t))/t**2
        residual = t-mean-tensor_contraction(weights, phi)/(2*mass*psi_slope)
        assert residual.lo <= 0 <= residual.hi
        jumps = cardinal_jump(window[axis], k)
        weights[axis] = jumps
        contracted = tensor_contraction(weights, phi)
        total += contracted.absmax()*window[axis][k]**2/(2*eta)
        all_c2 &= all(jump == 0 for jump in jumps)
    return total, all_c2


def main():
    check_jump_algebra()
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    derivatives = json.loads(gzip.decompress((DIRECT.parent/"scrda_derivative_100.json.gz").read_bytes()))
    assert derivatives["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    previous = {entry["point"]: entry for entry in derivatives["results"]
                if entry["status"] == "knot_intersection_unresolved"}
    records = [rec for rec in direct["results"] if rec["point"] in previous]
    assert len(records) == len(previous) == 19
    bounds, smooth = [], []
    with TemporaryDirectory(prefix="cdft-scrda-knot-jumps-") as scratch:
        for record, point, raw, _ in verified_archive_records(direct, Path(scratch)/"full", records):
            point_id = record["point"]
            bound, c2 = energy_jump_bound(record, point, raw, previous[point_id])
            bounds.append((bound, point_id))
            if c2:
                smooth.append(point_id)
            print(f"{point_id}: scaled curvature jump bound about {float(bound):.5g}, all C2 joins {c2}")
    maximum, point_id = max(bounds)
    assert maximum < Q("2e-17")
    assert smooth == ["desc_15"]
    print(f"Maximum bound about {float(maximum):.6g} kT per cell at {point_id}; desc_15 is C2.")
    print("PASS: all 19 archived window-knot cases, no tighter root isolation needed")


if __name__ == "__main__":
    main()
