#!/usr/bin/env python3
"""Enclose the full CH4/CO2 two-Yukawa wall third-virial correction."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import certify_wall_third_virial_sign as sign


H, ANGLES = Q(1,800),1024
ARCHIVE = Path(__file__).with_name("data")/"wall_third_virial_full.json"


def manifest():
    return {
        **sign.manifest(),
        "tools/certify_wall_third_virial_full.py": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def composition(rows):
    booking = [tuple(map(Q,row["A"])) for row in rows]
    a = tuple(sum(w*row[i] for w,row in zip((1,3,3,1),booking,strict=True))/8 for i in (0,1))
    d1,d2 = [tuple(map(Q,row["D"])) for row in rows[1:3]]
    d = tuple(3*(d1[i]+d2[i])/8 for i in (0,1))
    assert all(lo <= hi < 0 for lo,hi in booking)
    assert d[0] <= d[1] < 0 and d2[1] < 0
    ratio = (Q(3,4)+d[0]/(-a[1]),Q(3,4)+d[1]/(-a[0]))
    # The upper affine envelope is strictly negative above this fraction.
    boundary = d1[1]/(d1[1]-d2[1]) if d1[1] > 0 else Q(0)
    return dict(equimolar_A=list(map(str,a)),equimolar_D=list(map(str,d)),
                equimolar_ratio=list(map(str,ratio)),negative_above=str(boundary))


def midpoint_rows():
    matrix = sign.tail.load_pairs("binary")
    pairs = (matrix[0][0],matrix[0][1],matrix[1][1])
    delta = (pairs[2].contact-pairs[0].contact)/2
    assert 0 < delta < Q(1,100) and 0 < sign.ANGLES <= 1024
    radial = list(map(sign.prepare_radial,pairs))
    assert all(a.maximum < 2 and a.mass[1] < 2 for a in radial)
    primitive = {j:sign.prepare_primitives(pairs[j]) for j in (0,2)}
    rows = []
    with TemporaryDirectory(prefix="wall-full-sign-") as tmp:
        root = Path(tmp)
        code = Path(sign.__file__).with_name("wall_third_virial_sign_sum.cpp")
        exe = root/"midpoint"
        subprocess.run(["c++","-std=c++20","-O3","-fno-fast-math","-ffp-contract=off",
                        str(code),"-o",str(exe)],check=True)
        for cross,repeat in sign.TYPES:
            mixed = cross != repeat
            offset = delta if mixed else Q(0)
            c,a,p = radial[cross],radial[repeat],primitive[repeat]
            booking,angle = sign.run_midpoint(exe,root/"panel.bin",c,p,offset,mixed)
            err_a,err_j = sign.budgets(c,a,p,offset,mixed)
            a_bounds = (booking-err_a,booking+err_a)
            row = dict(cross=cross,repeated=repeat,A=list(map(str,a_bounds)),
                       booking=str(booking),booking_error=str(err_a))
            if mixed:
                j_bounds = (angle-err_j,angle+err_j)
                signed = delta/4 if repeat == 0 else -delta/4
                lo,hi = sorted(signed*j for j in j_bounds)
                # All jumps are included in variation[2].
                gap = c.mass[1]*c.variation[2]*a.maximum*delta**3/3
                d_bounds = (lo-gap,hi+gap)
                row.update(J=list(map(str,j_bounds)),D=list(map(str,d_bounds)),
                           angle=str(angle),angle_error=str(err_j),remainder=str(gap))
                print("repeated",repeat,"J",tuple(map(float,j_bounds)),
                      "D",tuple(map(float,d_bounds)),flush=True)
            rows.append(row)
            print("cross, repeated",cross,repeat,"A",tuple(map(float,a_bounds)),flush=True)
    return delta,rows


def certify():
    # Use the finer grid only for the full certificate.
    width,angles = sign.H,sign.ANGLES
    sign.orientations.cache_clear()
    try:
        sign.H,sign.ANGLES = H,ANGLES
        delta,rows = midpoint_rows()
    finally:
        sign.H,sign.ANGLES = width,angles
        sign.orientations.cache_clear()
    return dict(radial_width=str(H),angular_nodes=ANGLES,q_scale=sign.QSCALE,
                rounding=str(sign.ROUND),delta=str(delta),rows=rows,
                composition=composition(rows),sha256=manifest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(certify(),indent=2)+"\n")


if __name__ == "__main__":
    main()
