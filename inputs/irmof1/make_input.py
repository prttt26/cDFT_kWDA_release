#!/usr/bin/env python3
"""Write the IRMOF-1 CH4 + CO2 input for `mof` at a given per-species reservoir density.

usage: make_input.py RHO_B OUT [T]

RHO_B is the reservoir number density of EACH species in A^-3 (the paper's
reservoir is equimolar; column 1 of axis50.dat), T the temperature in K
(default 313.15).  The template is irmof1_ch4_co2.dat next to this script.

The weight block of the template is removed unless MKIN_WEIGHT_SHAPE is set:
every member passes its weight on the command line, and a weight in the file
is refused by the members without a weighted density.
"""
import os
import sys

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'irmof1_ch4_co2.dat')
rho, out = sys.argv[1], sys.argv[2]
T = sys.argv[3] if len(sys.argv) > 3 else '313.15'
lines = open(src).read().split('\n')
for i, l in enumerate(lines):
    if l is None:
        continue
    if l.startswith('400.0'):
        lines[i] = l.replace('400.0', T, 1)
    if l.strip() == 'Weight_shape':
        shape = os.environ.get('MKIN_WEIGHT_SHAPE', '')
        if shape:
            lines[i + 1] = ' ' + shape
        else:
            lines[i] = None
            lines[i + 1] = None
    if l.startswith('0 148.0') or l.startswith('1 236.1'):
        p = l.split()
        p[3] = rho
        lines[i] = ' '.join(p[:4]) + '   ' + l.split('#', 1)[1].join(['# ', '']) if '#' in l else ' '.join(p[:4])
open(out, 'w').write('\n'.join(l for l in lines if l is not None))
