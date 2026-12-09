#!/usr/bin/env python3
"""Enclose the direct-source and tensor Hermite derivatives at cell centers."""

from fractions import Fraction as Q
from itertools import product
import subprocess
import sys

import numpy as np

from check_hermite_remainder import X, cardinal_polynomials
from check_masked_step_energy import enclose_derivatives, hex_bounds


STATES = (("0.2", "0.2"), ("0.36", "0.04"), ("0.04", "0.36"),
          ("0.7625", "0.2875"), ("0.2875", "0.7625"))
ORDERS = tuple((a, r-a) for r in range(4) for a in range(r, -1, -1))


def native_volumes(probe):
    line = subprocess.check_output([probe, "--native-dbh", "--native-diameters"], text=True)
    d = tuple(Q(float.fromhex(value)) for value in line.split())
    assert len(d) == 2
    # Ideal fixed box with the same packing convention as the engine.
    return tuple(Q(float(np.pi)/6)*radius**3 for radius in d)


def table_spacing(state, volumes, edge):
    rho = tuple(map(Q, state))
    amount = sum(v*x for v, x in zip(volumes, rho))
    return tuple(x/(2*amount*edge) for x in rho)


def jet_points(probe, spacing, edge, midpoint):
    t = range(edge) if midpoint else range(edge+1)
    offset = Q(1, 2) if midpoint else Q(0)
    s = [[(h*(j+offset),)*2 for j in t] for h in spacing]
    xp, yp = (list(axis) for axis in zip(*product(*s)))
    grid = enclose_derivatives([probe, "--native-dbh", "--outcore-only", "--hermite-node-jets"], (xp, yp), 16)
    return grid.reshape(len(t), len(t), 4, 4, 2)


def outward_pair(x):
    return tuple(map(float.fromhex, hex_bounds((x, x))))


def tensor_midpoint(jets, spacing, basis, order):
    a, b = order
    local_weights = [[[Q(f.diff((X, r)).eval(Q(1, 2)))*h**(j-r) for j, f in enumerate(end)]
                      for end in basis] for r, h in zip((a, b), spacing)]
    size = jets.shape[0]-1
    lo, hi = np.zeros((size, size)), np.zeros((size, size))
    for e, f, j, k in product(range(2), range(2), range(4), range(4)):
        weight = local_weights[0][e][j]*local_weights[1][f][k]
        if not weight:
            continue
        wlo, whi = outward_pair(weight)
        data = jets[e:e+size, f:f+size, j, k]
        terms = np.stack((wlo*data[..., 0], wlo*data[..., 1], whi*data[..., 0], whi*data[..., 1]))
        lo = np.nextafter(lo+np.nextafter(terms.min(axis=0), -np.inf), -np.inf)
        hi = np.nextafter(hi+np.nextafter(terms.max(axis=0), np.inf), np.inf)
    return lo, hi


def check_box(probe, basis, state, edge, volumes):
    spacing = table_spacing(state, volumes, edge)
    jets = jet_points(probe, spacing, edge, midpoint=False)
    direct = jet_points(probe, spacing, edge, midpoint=True)
    maxima = []
    widths = []
    for a, b in ORDERS:
        lo, hi = tensor_midpoint(jets, spacing, basis, (a, b))
        d = direct[:, :, a, b, :]
        difference = np.stack((np.nextafter(lo-d[..., 1], -np.inf), np.nextafter(hi-d[..., 0], np.inf)))
        assert np.isfinite(difference).all()
        assert (difference[0] <= difference[1]).all()
        maxima.append(float(np.max(abs(difference))))
        widths.append(float(np.max(np.nextafter(difference[1]-difference[0], np.inf))))
    print("reservoir", *state, f"{edge+1} nodes per axis",
          "spacing", *(f"{float(h):.8g}" for h in spacing))
    bounds = [max(v for order, v in zip(ORDERS, maxima) if sum(order) == k) for k in range(4)]
    for k in range(4):
        print("order", k, "difference bound", bounds[k],
              "enclosure width", float(max(v for order, v in zip(ORDERS, widths) if sum(order) == k)))
    return bounds


def main(probe, nodes="17"):
    edge = int(nodes)-1
    assert edge > 0
    basis = cardinal_polynomials()
    volumes = native_volumes(probe)
    all_bounds = np.array([check_box(probe, basis, state, edge, volumes) for state in STATES])
    for order, value in enumerate(all_bounds.max(axis=0)):
        print("maximum order", order, "error bound", value)
    print("PASS")


if __name__ == "__main__":
    main(*sys.argv[1:])
