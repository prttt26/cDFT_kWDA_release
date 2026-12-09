#!/usr/bin/env python3
"""Certify the composition crossing of the full binary Mayer correction."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import factorial
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import certify_wall_third_virial_full as full
import certify_wall_third_virial_sign as sign


I, UNIT, CUT = sign.I, sign.UNIT, sign.CUT
H, ANGLES, MAX_RADIAL = Q(1,1600),1024,8192
CURVE_WIDTH, CURVE_ANGLES = Q(1,64),128
POSITION_BITS, VALUE_BITS, TABLE_BITS = 16,20,8
POSITION, VALUE, TABLE = (1<<bits for bits in (POSITION_BITS,VALUE_BITS,TABLE_BITS))
ARCHIVE = Path(__file__).with_name("data")/"wall_third_virial_crossing.json"


def manifest():
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__).resolve(),full.ARCHIVE.resolve())
    return {**full.manifest(), **{str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest()
                                  for p in paths}}


def quantize(box, scale=VALUE):
    unit = UNIT//scale
    return box.lo//unit,-(-box.hi//unit)


def axis_panel(a,b,weight):
    lo,hi = quantize(I.bounds(a,b),POSITION)
    return lo,hi,*quantize(weight)


def add_signed_panel(panels,a,b,density,moment):
    # A fixed-sign measure can be bounded by its mass and the range of its integrand.
    if density.lo < 0 < density.hi:
        densities = (I(density.lo,0),I(0,density.hi))
    else:
        densities = (density,)
    for part in densities:
        panels.append(axis_panel(a,b,part*I.exact(moment)))


def radial_panels(pair):
    """Return intervals for the radius and the signed measures r f dr and R² df."""
    d = pair.contact
    edges = sorted({i*CURVE_WIDTH for i in range(int(CUT/CURVE_WIDTH)+1)} | {d})
    radial,variation = [],[]
    for a,b in zip(edges,edges[1:]):
        if b <= d:
            radial.append(axis_panel(a,b,I.exact(-sign.moment(a,b,1))))
        else:
            f,first,_ = sign.excess(pair,I.bounds(a,b))
            add_signed_panel(radial,a,b,f,sign.moment(a,b,1))
            add_signed_panel(variation,a,b,first,sign.moment(a,b,2))
    contact = pair.boltzmann_jet(I.exact(d))[0]
    cutoff = sign.excess(pair,I.exact(CUT))[0]
    variation.extend((axis_panel(d,d,contact*I.exact(d*d)),
                      axis_panel(CUT,CUT,-cutoff*I.exact(CUT*CUT))))
    return np.array(radial,dtype=np.int64),np.array(variation,dtype=np.int64)


def angular_panels():
    """Outward bounds for 1 - cos(theta) and sin²(theta) on an angle cell."""
    cosines = []
    error = Q(22,7)**32/factorial(32)
    for k in range(CURVE_ANGLES+1):
        x = sign.PI*I.exact(Q(k,CURVE_ANGLES))
        square = x*x
        value = term = I.exact(1)
        for n in range(1,16):
            term = -(term*square)/((2*n)*(2*n-1))
            value += term
        cosines.append(value+I.bounds(-error,error))
    rows = []
    for left,right in zip(cosines,cosines[1:]):
        c = I(max(-UNIT,right.lo),min(UNIT,left.hi))
        magnitude_low = max(0,c.lo,-c.hi)
        magnitude_high = max(-c.lo,c.hi)
        square = I(magnitude_low,magnitude_high)
        rows.append((*quantize(1-c,POSITION),*quantize(1-square*square)))
    return np.array(rows,dtype=np.int64)


def function_table(pair):
    """Range table for f(sqrt(q)), including cells that cross contact."""
    contact = pair.contact**2
    bounds = []
    for i in range(int(CUT*CUT*TABLE)):
        a,b = Q(i,TABLE),Q(i+1,TABLE)
        if b <= contact:
            value = I.exact(-1)
        else:
            value = sign.excess(pair,sign.sqrt_box(max(a,contact),b))[0]
            if a < contact:
                value = I(min(-UNIT,value.lo),max(-UNIT,value.hi))
        bounds.append(quantize(value))
    bounds.append((0,0))
    low,high = np.array(bounds,dtype=np.int64).T
    lower,upper = [low],[high]
    for span in (1<<n for n in range(len(low).bit_length()-1)):
        lower.append(np.pad(np.minimum(lower[-1][:-span],lower[-1][span:]),(0,span)))
        upper.append(np.pad(np.maximum(upper[-1][:-span],upper[-1][span:]),(0,span)))
    return np.stack(lower),np.stack(upper)


def product_bounds(a,b,c,d):
    candidates = (a*c,a*d,b*c,b*d)
    return np.minimum.reduce(candidates),np.maximum.reduce(candidates)


def curvature(cross,repeated):
    """Enclose P''(0)/pi² using the disk projection of the reflected sphere."""
    radial,variation = radial_panels(cross)
    dlo,dhi,slo,shi = angular_panels().T
    low,high = function_table(repeated)
    limit = low.shape[1]-1
    spans = 1<<np.arange(low.shape[0],dtype=np.int64)
    rlo,rhi,pmin,pmax = radial.T[:, :, None]
    shift = 3*POSITION_BITS-TABLE_BITS
    assert 8*(int(CUT)*POSITION)**2*POSITION < 1<<63
    assert np.all((0 <= slo) & (slo <= shi) & (shi <= VALUE))
    max_f = max(int(np.abs(low[0]).max()),int(np.abs(high[0]).max()))
    r_abs = sum(map(int,np.maximum(-radial[:,2],radial[:,3])))
    v_abs = sum(map(int,np.maximum(-variation[:,2],variation[:,3])))
    assert 0 < max_f*VALUE*CURVE_ANGLES < 1<<63
    assert 0 < r_abs*v_abs*(max_f+1) < 1<<63
    total_low = total_high = 0
    for qlo,qhi,wmin,wmax in variation:
        near = np.maximum(0,np.maximum(rlo-qhi,qlo-rhi))
        far = np.maximum(np.abs(rlo-qhi),np.abs(rhi-qlo))
        first = np.minimum(limit,(POSITION*near**2+2*rlo*qlo*dlo)>>shift)
        last = np.minimum(limit,(POSITION*far**2+2*rhi*qhi*dhi)>>shift)
        level = np.searchsorted(spans,last-first+1,side="right")-1
        other = last-spans[level]+1
        fmin = np.minimum(low[level,first],low[level,other])
        fmax = np.maximum(high[level,first],high[level,other])
        alo,ahi = product_bounds(fmin,fmax,slo,shi)
        denominator = CURVE_ANGLES*VALUE
        gmin = np.sum(alo,axis=1,keepdims=True)//denominator
        gmax = -(-np.sum(ahi,axis=1,keepdims=True)//denominator)
        p_lo,p_hi = product_bounds(pmin,pmax,wmin,wmax)
        c_lo,c_hi = product_bounds(p_lo,p_hi,gmin,gmax)
        total_low += int(np.sum(c_lo))
        total_high += int(np.sum(c_hi))
    return Q(16*total_low,VALUE**3),Q(16*total_high,VALUE**3)


def finite_error(cross,repeated,delta):
    """Bound the error after subtracting the linear and cubic terms."""
    variation,weighted = cross.variation[0],cross.variation[2]
    third_tv = repeated.variation[0]
    beta = 8*CUT*weighted*third_tv*cross.maximum/3
    gamma = (4*weighted*variation*repeated.maximum
             +4*weighted*third_tv*cross.maximum/3
             +8*cross.mass[1]*repeated.maximum*variation/3)
    return beta,gamma,beta*delta**4/48+gamma*delta**5/80


def mixed_rows(exe,input_path):
    matrix = sign.tail.load_pairs("binary")
    cross = matrix[0][1]
    rc = sign.prepare_radial(cross,MAX_RADIAL)
    delta = (matrix[1][1].contact-matrix[0][0].contact)/2
    assert 0 < delta < Q(1,100)
    rows = []
    for direction,pair in ((1,matrix[0][0]),(-1,matrix[1][1])):
        ra = sign.prepare_radial(pair,MAX_RADIAL)
        primitive = sign.prepare_primitives(pair)
        assert max(rc.maximum,ra.maximum) < 2 and max(rc.mass[1],ra.mass[1]) < 2
        _,center = sign.run_midpoint(exe,input_path,rc,primitive,delta,True)
        _,radius = sign.budgets(rc,ra,primitive,delta,True)
        angular = (center-radius,center+radius)
        curve = curvature(cross,pair)
        beta,gamma,debit = finite_error(rc,ra,delta)
        signed = sorted(direction*(delta*j/4+delta**3*c/24)
                        for j,c in zip(angular,curve,strict=True))
        bounds = (signed[0]-debit,signed[1]+debit)
        rows.append(dict(direction=direction,J=list(map(str,angular)),center=str(center),
                         radius=str(radius),curvature=list(map(str,curve)),beta=str(beta),
                         gamma=str(gamma),error=str(debit),D=list(map(str,bounds))))
        print("direction",direction,"J",tuple(map(float,angular)),"P''",tuple(map(float,curve)),
              "debit",float(debit),"D",tuple(map(float,bounds)),flush=True)
    return delta,rows


def composition(rows):
    a,b = (tuple(map(Q,row["D"])) for row in rows)
    assert 0 < a[0] <= a[1] and b[0] <= b[1] < 0
    crossing = (a[0]/(a[0]-b[0]),a[1]/(a[1]-b[1]))
    return list(map(str,crossing))


def certify():
    width,angles = sign.H,sign.ANGLES
    sign.orientations.cache_clear()
    try:
        sign.H,sign.ANGLES = H,ANGLES
        with TemporaryDirectory(prefix="wall-crossing-") as tmp:
            root = Path(tmp)
            exe = root/"midpoint"
            code = Path(sign.__file__).with_name("wall_third_virial_sign_sum.cpp")
            subprocess.run(["c++","-std=c++20","-O3","-fno-fast-math","-ffp-contract=off",
                            str(code),"-o",str(exe)],check=True)
            delta,rows = mixed_rows(exe,root/"panel.bin")
    finally:
        sign.H,sign.ANGLES = width,angles
        sign.orientations.cache_clear()
    return dict(radial_width=str(H),angular_nodes=ANGLES,curvature_width=str(CURVE_WIDTH),
                curvature_angles=CURVE_ANGLES,delta=str(delta),rows=rows,
                crossing=composition(rows),sha256=manifest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(certify(),indent=2)+"\n")


if __name__ == "__main__":
    main()
