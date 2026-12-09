"""Encode rational input intervals and read the FMSA adapter output."""

from fractions import Fraction as Q
from hashlib import sha256
from math import inf, nextafter
from pathlib import Path
import subprocess

import numpy as np


PROJECTION = Path(__file__).with_name('projection_interval_input.txt')
PROJECTION_SHA256 = '6d1dd59ae17733021d807a24a4337f33da27aa62f3281d714837b52aebcb3367'


STANDARD_BOX = ((Q('-0.001'), Q('0.201')),)*2


def require_projection_inputs(fields, projection, box):
    if projection == PROJECTION:
        assert box == STANDARD_BOX and sha256(PROJECTION.read_bytes()).hexdigest() == PROJECTION_SHA256
    for name in ('k', 'm'):
        for row, (left, right) in zip(fields[name], box):
            assert all(left < lo <= hi < right for lo, hi in row)


def hex_bounds(bounds):
    lo, hi = bounds
    a, b = float(lo), float(hi)
    a = nextafter(a, -inf) if Q(a) > lo else a
    b = nextafter(b, inf) if Q(b) < hi else b
    assert Q(a) <= lo <= hi <= Q(b)
    return a.hex(), b.hex()


def enclose_derivatives(command, points, count):
    records = [' '.join(hex_bounds(x)+hex_bounds(y)) for x, y in zip(*points)]
    completed = subprocess.run(command, input='\n'.join(records)+'\n',
                               text=True, capture_output=True, check=True)
    *rows, status = completed.stdout.splitlines()
    assert status == 'PASS' and len(rows) == len(records)
    entries = np.array([[float.fromhex(word) for word in row.split()] for row in rows])
    assert np.isfinite(entries).all()
    entries = entries.reshape(len(records), count, 2)
    assert (entries[..., 0] <= entries[..., 1]).all()
    return entries


def centers(inputs):
    return np.array([[float((a+b)/2) for a, b in row] for row in inputs])
