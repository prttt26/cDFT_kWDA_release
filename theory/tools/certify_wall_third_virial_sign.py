#!/usr/bin/env python3
"""Enclose the CH4/CO2 two-Yukawa tail booking and linear wall correction."""

import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
import json
from math import factorial, isqrt
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp

import wall_third_virial_tail as tail
from dyadic_interval import PI


I, UNIT, CUT = tail.Interval, tail.UNIT, tail.CUTOFF
H = Q(1,512)
QSCALE = 512
ANGLES = 384
PI_LOW, PI_HIGH = Q(PI.lo,UNIT),Q(PI.hi,UNIT)
ROUND = Q(1,1<<20)
TYPES = ((0,0),(1,0),(1,2),(2,2))
ARCHIVE = Path(__file__).with_name("data")/"wall_third_virial_sign.json"


def manifest():
    root = Path(__file__).resolve().parents[1]
    files = (
        "tools/certify_wall_third_virial_sign.py",
        "tools/wall_third_virial_sign_sum.cpp",
        "tools/wall_third_virial_tail.py",
        "research_notes/fewda-kappa-shape/certify_fewda_two_pocket.py",
        "research_notes/exact-msa-implicit/dyadic_interval.py",
    )
    return {name:sha256((root/name).read_bytes()).hexdigest() for name in files}


def absolute(interval):
    return Q(interval.abs_upper(),UNIT)


def as_double(value):
    result = float(value)
    assert abs(Q(result)-value) <= Q(1,1<<50)
    return result


def midpoint(value):
    center = as_double(Q(value.lo+value.hi,2*UNIT))
    error = max(Q(center)-Q(value.lo,UNIT),Q(value.hi,UNIT)-Q(center))
    return center,error


def excess(pair, r):
    value, first, second = pair.boltzmann_jet(r)
    return value-1,first,second


def moment(a,b,j):
    return (b**(j+1)-a**(j+1))/(j+1)


@dataclass
class Radial:
    nodes: list
    weights: list
    weight_error: Q
    mass: list
    variation: list
    maximum: Q
    weighted_maximum: Q

    @property
    def weighted_variation(self):
        return self.mass[0]+self.variation[1]

    @property
    def second_weight_variation(self):
        return self.mass[1]+self.variation[2]/2


def prepare_radial(pair, max_nodes=4096):
    nodes, weights = [],[]
    mass = [Q(0)]*3
    variation = [Q(0)]*3
    maximum, weighted_maximum, error = Q(1),pair.contact,Q(0)
    edges = sorted({i*H for i in range(int(CUT/H)+1)} | {pair.contact})
    for a,b in zip(edges,edges[1:]):
        c = (a+b)/2
        if b <= pair.contact:
            bound, deriv = Q(1),Q(0)
            weight = I.exact(-moment(a,b,1))
        else:
            r = I.bounds(a,b)
            v,u,w = excess(pair,r)
            bound, deriv = absolute(v),absolute(u)
            window = b-a
            debit = absolute(2*u+r*w)*window**3/24
            value = excess(pair,I.exact(c))[0]*I.exact(c*window)
            weight = value+I.bounds(-debit,debit)
        p,e = midpoint(weight)
        error += e
        nodes.append(as_double(c))
        weights.append(p)
        maximum = max(maximum,bound)
        weighted_maximum = max(weighted_maximum,b*bound)
        for j in range(3):
            m = moment(a,b,j)
            mass[j] += m*bound
            variation[j] += m*deriv
    contact,cut = pair.contact,CUT
    origin = pair.boltzmann_jet(I.exact(contact))[0]
    end = excess(pair,I.exact(cut))[0]
    for j in range(3):
        variation[j] += contact**j*absolute(origin)+cut**j*absolute(end)
    assert len(nodes) < max_nodes and sum(map(lambda x: abs(Q(x)),weights)) < 2
    return Radial(nodes,weights,error,mass,variation,maximum,weighted_maximum)


def sqrt_box(a,b):
    return I(isqrt((a*UNIT**2).__floor__()),isqrt((b*UNIT**2).__floor__())+1)


@dataclass
class Primitives:
    contact_squared: Q
    first: int
    surface: list
    volume: list
    error_surface: Q
    error_volume: Q


def prepare_primitives(pair):
    contact = pair.contact
    q0 = contact**2
    first = (q0*QSCALE).__floor__()+1
    edges = [q0,*[Q(i,QSCALE) for i in range(first,int(CUT**2*QSCALE)+1)]]
    assert edges[1]-edges[0] > Q(1,1<<17)
    surf,vol = I.exact(-q0/2),I.exact(-contact**3/6)
    h,k = [midpoint(surf)[0]],[midpoint(vol)[0]]
    eh,ek = midpoint(surf)[1],midpoint(vol)[1]
    ih,ik = Q(0),Q(0)
    for a,b in zip(edges,edges[1:]):
        width = b-a
        r = sqrt_box(a,b)
        r2,r3 = r*r,r*r*r
        f,u,w = excess(pair,r)
        hp,kp = u/(4*r),(f/r+u)/8
        hpp,kpp = (w/r2-u/r3)/8,(w/r+u/r2-f/r3)/16
        ih = max(ih,width**2*absolute(hp)/8)
        ik = max(ik,width**2*absolute(kp)/8)
        dh,dk = width**3*absolute(hpp)/24,width**3*absolute(kpp)/24
        at = sqrt_box((a+b)/2,(a+b)/2)
        cf = excess(pair,at)[0]
        surf += cf*I.exact(width/2)+I.bounds(-dh,dh)
        vol += cf*at*I.exact(width/4)+I.bounds(-dk,dk)
        fh,sh = midpoint(surf)
        fk,sk = midpoint(vol)
        h.append(fh)
        k.append(fk)
        eh,ek = max(eh,sh),max(ek,sk)
    assert max(map(abs,h)) < 2 and max(map(abs,k)) < 5
    for values in (h,k):
        for left,right,x,y in zip(values,values[1:],edges,edges[1:]):
            assert abs(Q(right)-Q(left)) < 3*(y-x)
    return Primitives(q0,first,h,k,eh+ih,ek+ik)


@lru_cache(maxsize=1)
def orientations():
    out = []
    error = Q(22,7)**32/factorial(32)
    for k in range(ANGLES):
        x = PI*I.exact(Q(2*k+1,2*ANGLES))
        dot = x*x
        value = term = I.exact(1)
        for n in range(1,16):
            term = -(term*dot)/((2*n)*(2*n-1))
            value += term
        box = 1-value+I.bounds(-error,error)
        center,radius = midpoint(box)
        assert 0 < center < 2 and radius < Q(1,1<<48)
        out.append(center)
    return out


def run_midpoint(executable,input_path,cross,primitive,delta,mixed):
    nodes, weights = cross.nodes,cross.weights
    angles = orientations() if mixed else []
    with input_path.open("wb") as stream:
        stream.write(struct.pack("<5I2d",len(nodes),len(angles),QSCALE,primitive.first,
                                 len(primitive.surface),as_double(primitive.contact_squared),
                                 as_double(delta)))
        for values in (nodes,weights,angles,primitive.surface,primitive.volume):
            np.asarray(values,dtype="<f8").tofile(stream)
    text = subprocess.check_output([str(executable),str(input_path)],text=True)
    return tuple(Q(float.fromhex(word)) for word in text.split())


def outer_error(cross, lip, variation, supremum):
    m = cross.mass[1]
    e = cross.weight_error
    return (2*m*H**2*(cross.weighted_maximum*variation/8+lip*cross.weighted_variation/4)
            +(2*m+e)*e*supremum)


def budgets(cross, repeated, primitive, delta, mixed):
    m = cross.mass[1]+cross.weight_error
    z = repeated.weighted_maximum
    u = CUT+2*delta
    gm = repeated.mass[1]
    alip = gm/2+(2*u+CUT)*z
    avar = 2*gm+3*u*repeated.weighted_variation+CUT*z+3*repeated.second_weight_variation
    ab = outer_error(cross,alip,avar,(u+CUT/2)*gm)
    ab += 2*m*m*(u*primitive.error_surface+primitive.error_volume)
    aa = 8*ab/6+ROUND
    if not mixed:
        return aa,Q(0)
    jvar = Q(4,3)*repeated.weighted_variation+CUT*repeated.maximum+2*repeated.variation[1]
    ja = outer_error(cross,2*z,jvar,2*gm)
    ja += 2*m*m*primitive.error_surface
    m2 = cross.mass[2]+H*cross.mass[1]/2+CUT*cross.weight_error
    ja += PI_HIGH*(2*repeated.maximum+repeated.variation[0])*m2*m2/(8*ANGLES**2)
    return aa,8*ja+ROUND


def core_booking(contacts,delta):
    r = sp.Symbol("r",positive=True)
    total = Q(0)
    shifts = (delta,delta,Q(0))
    for j,(cut,shift) in enumerate(zip(contacts,shifts,strict=True)):
        u,v = contacts[(j+1)%3],contacts[(j+2)%3]
        containment = abs(u-v)
        assert max(shift,containment) <= cut < u+v
        edges = sorted({Q(0),shift,containment,cut})
        for a,b in zip(edges,edges[1:]):
            lens = (4*min(u,v)**3/3 if b <= containment else
                    (u+v-r)**2*(r*r+2*r*(u+v)-3*(u-v)**2)/(12*r))
            axial = shift if b <= shift else (r*r+shift*shift)/(2*r)
            item = sp.integrate(sp.expand(4*r*r*lens*axial),(r,a,b))
            total += Q(str(item))
    return -total/6


def core_angular(a,b):
    """Enclose the signed pure-core J/pi² using the unit-lens identity."""
    assert a != b
    assert Q("1.73205")**2 < 3 < Q("1.73206")**2
    t = a/b
    c = (Q(5,18)-3*Q("1.73206")/(8*PI_LOW),Q(5,18)-3*Q("1.73205")/(8*PI_HIGH))
    slope = 2/PI_LOW+Q(2,3)
    area = abs(t**3-1)/3
    debit = slope*abs((t**4-1)/4-(t**3-1)/3)
    lo,hi = [4*b**6*(c[0]*area-debit),4*b**6*(c[1]*area+debit)]
    assert lo > 0
    return (lo,hi) if a < b else (-hi,-lo)


def composition(rows):
    m = [tuple(-Q(x) for x in row["A"][::-1]) for row in rows]
    w = [tuple(-Q(x) for x in row["D"][::-1]) for row in rows[1:3]]
    total_m = [sum(weight*item[i] for weight,item in zip((1,3,3,1),m,strict=True))/8
               for i in (0,1)]
    total_w = [3*(w[0][i]+w[1][i])/8 for i in (0,1)]
    equimolar = (Q(3,4)-total_w[1]/total_m[0],Q(3,4)-total_w[0]/total_m[1])

    def signal(x):
        t = x/(1-x)
        c = (m[0][0]/t**2-3*m[2][1]-2*m[3][1]*t,
             m[0][1]/t**2-3*m[2][0]-2*m[3][0]*t)
        d = (2*m[0][0]/t+3*m[1][0]-m[3][1]*t*t,
             2*m[0][1]/t+3*m[1][1]-m[3][0]*t*t)
        terms = ([y*z for y in c for z in w[0]],[y*z for y in d for z in w[1]])
        return (sum(map(min,terms)),sum(map(max,terms)))

    low,high = Q("0.25"),Q("0.53")
    tests = (signal(low),signal(high))
    assert tests[0][0] > 0 > tests[1][1]
    return dict(equimolar=list(map(str,equimolar)),minimum_fraction=[str(low),str(high)],
                bracket_signs=[list(map(str,item)) for item in tests])


def certify():
    matrix = tail.load_pairs("binary")
    pairs = (matrix[0][0],matrix[0][1],matrix[1][1])
    delta = (pairs[2].contact-pairs[0].contact)/2
    assert 0 < delta < Q(1,100) and 0 < ANGLES < 512
    radial = list(map(prepare_radial,pairs))
    assert all(a.maximum < 2 and a.mass[1] < 2 for a in radial)
    primitive = {j:prepare_primitives(pairs[j]) for j in (0,2)}
    remainders = iter(tail.remainder_bounds(matrix))
    results = []
    with TemporaryDirectory(prefix="wall-tail-sign-") as tmp:
        root = Path(tmp)
        code = Path(__file__).with_name("wall_third_virial_sign_sum.cpp")
        exe = root/"midpoint"
        subprocess.run(["c++","-std=c++20","-O3","-fno-fast-math","-ffp-contract=off",
                        str(code),"-o",str(exe)],check=True)
        for cross,repeat in TYPES:
            mixed = cross != repeat
            offset = delta if mixed else Q(0)
            c,a,p = radial[cross],radial[repeat],primitive[repeat]
            booking,angle = run_midpoint(exe,root/"panel.bin",c,p,offset,mixed)
            err_a,err_j = budgets(c,a,p,offset,mixed)
            core_a = core_booking((pairs[cross].contact,)*2+(pairs[repeat].contact,),offset)
            ma = (booking-err_a-core_a,booking+err_a-core_a)
            row = dict(cross=cross,repeated=repeat,A=list(map(str,ma)),booking=str(booking),
                       booking_error=str(err_a),core_booking=str(core_a))
            assert ma[1] < 0
            if mixed:
                core_j = core_angular(pairs[repeat].contact,pairs[cross].contact)
                mj = (angle-err_j-core_j[1],angle+err_j-core_j[0])
                gap = next(remainders)
                d = sorted((delta/4*x if repeat==0 else -delta/4*x for x in mj))
                md = (d[0]-gap,d[1]+gap)
                row.update(J=list(map(str,mj)),D=list(map(str,md)),angle=str(angle),angle_error=str(err_j),
                           core_angle=list(map(str,core_j)),remainder=str(gap))
                assert md[1] < 0,(repeat,tuple(map(float,mj)),tuple(map(float,md)))
                print("repeated",repeat,"J",tuple(map(float,mj)),"D",tuple(map(float,md)),flush=True)
            results.append(row)
            print("cross, repeated",cross,repeat,"A",tuple(map(float,ma)),flush=True)
    return dict(radial_width=str(H),angular_nodes=ANGLES,q_scale=QSCALE,rounding=str(ROUND),
                delta=str(delta),rows=results,composition=composition(results),sha256=manifest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(certify(),indent=2)+"\n")


if __name__ == "__main__":
    main()
