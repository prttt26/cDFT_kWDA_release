#!/usr/bin/env python3
"""CH4/CO2 2YK wall correction, with a certified finite-offset remainder."""

import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import sys

import numpy as np


NOTES = Path(__file__).resolve().parents[1]/"research_notes"
sys.path.insert(0, str(NOTES/"fewda-kappa-shape"))
from certify_fewda_two_pocket import CUTOFF, Interval, PAIR_INPUTS, UNIT, load_pairs


@dataclass(frozen=True)
class RadialBounds:
    tail_sup: Q
    tail_moment: Q
    full_variation: Q
    tail_variation: Q


def radial_bounds(pair, panels=2048):
    """Bound the sup norm, surface moment and weighted radial variation."""
    contact = pair.contact
    maximum = 0
    moment = Q(0)
    variation = Q(0)
    edges = [contact+(CUTOFF-contact)*i/panels for i in range(panels+1)]
    for lo, hi in zip(edges, edges[1:]):
        factor, slope, _ = pair.boltzmann_jet(Interval.bounds(lo,hi))
        value = (factor-1).abs_upper()
        maximum = max(maximum,value)
        moment += Q(value,UNIT)*(hi**2-lo**2)/2
        variation += Q(slope.abs_upper(),UNIT)*(hi**3-lo**3)/3
    origin, _, _ = pair.boltzmann_jet(Interval.exact(contact))
    cutoff, _, _ = pair.boltzmann_jet(Interval.exact(CUTOFF))
    variation += Q((cutoff-1).abs_upper(),UNIT)*CUTOFF**2
    return RadialBounds(Q(maximum,UNIT), moment,
                        variation+Q(origin.abs_upper(),UNIT)*contact**2,
                        variation+Q((origin-1).abs_upper(),UNIT)*contact**2)


def remainder_bounds(pairs, panels=2048):
    """Return upper bounds on |D(delta)-D'(0)delta| / pi² for AAB, ABB."""
    cross = pairs[0][1]
    h_moment, h_variation = cross.contact**2/2,cross.contact**2
    c = radial_bounds(cross,panels)
    delta = abs(pairs[1][1].contact-pairs[0][0].contact)/2
    result = []
    for pair in (pairs[0][0],pairs[1][1]):
        a = radial_bounds(pair,panels)
        full_sup = max(Q(1),a.tail_sup)
        full_minus_core = (h_moment+c.tail_moment)*c.full_variation*full_sup+h_moment*h_variation
        expanded = (c.tail_moment*c.full_variation+h_moment*c.tail_variation)*full_sup
        expanded += h_moment*h_variation*a.tail_sup
        result.append(min(full_minus_core,expanded)*delta**3/3)
    return tuple(result)


def side_partitions(edges):
    """Break the outer variable where middle-side clipping lines cross."""
    x, y, z = edges
    lines = {(0,k) for k in y} | {(1,k) for k in z} | {(1,-k) for k in z}
    lines |= {(-1,k) for k in z}
    splits = set(x)
    for (p,u),(q,v) in combinations(lines,2):
        if p != q:
            cross = (v-u)/(p-q)
            if x[0] < cross < x[-1]:
                splits.add(cross)
    return sorted(splits),sorted(lines)


def median_probability(r, s, cosine, offset):
    """XOR area of the two spherical caps, divided by the sphere area."""
    a = np.minimum(1,offset/np.maximum(r,1e-30))
    b = np.minimum(1,offset/np.maximum(s,1e-30))
    sa, sb = np.sqrt((1-a)*(1+a)),np.sqrt((1-b)*(1+b))
    st = np.sqrt((1-cosine)*(1+cosine))

    def angle(numerator, denominator):
        return np.arccos(np.clip(numerator/np.maximum(denominator,1e-30),-1,1))

    x = angle(b-a*cosine,sa*st)
    y = angle(a-b*cosine,sb*st)
    z = angle(cosine-a*b,sa*sb)
    area = (np.pi-z-x*a-y*b)/(2*np.pi)
    area = np.where(cosine >= a*b+sa*sb,(1-np.maximum(a,b))/2,area)
    area = np.where(cosine <= a*b-sa*sb,0,area)
    return 1-(a+b)/2-2*area


def approximate_integrals(types, order, axes):
    """Gauss estimates of A/pi², J/pi² and finite D/pi²."""
    rt, rows = PAIR_INPUTS["binary"]
    rods = np.asarray([[float.fromhex(v) for v in rows[i]] for i in types])
    temp = float.fromhex(rt)
    contacts = tuple(Q(float.fromhex(rows[i][0])) for i in types)
    delta = abs(Q(float.fromhex(rows[2][0]))-Q(float.fromhex(rows[0][0])))/2
    shift = float(delta) if types[0] != types[2] else 0.0
    permuted = [tuple(sorted({Q(0),contacts[k],CUTOFF} | ({delta} if shift and k != 2 else set())))
                for k in axes]
    outer, lines = side_partitions(permuted)
    zcuts = tuple(map(float,permuted[2]))
    dx = np.asarray([(p,float(q)) for p,q in lines])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes+1)/2,weights/2
    inner = nodes**2*(3-2*nodes)
    inner_weights = weights*6*nodes*(1-nodes)
    off_nodes, off_weights = np.polynomial.legendre.leggauss(max(6,order//4))
    off_nodes, off_weights = shift*(off_nodes+1)/2,off_weights/2

    def tail_value(side, k):
        d,k1,k2,z1,z2 = rods[k]
        r = np.maximum(side,d)
        e = k1*np.exp(-z1*(r-d))+k2*np.exp(-z2*(r-d))
        return np.where(side < d,-1,np.expm1(e/(temp*r)))

    def projection(side):
        return np.where(side <= shift,shift,side/2+shift**2/(2*np.maximum(side,1e-30)))

    booking = angle = finite = 0.0
    inverse = tuple(axes.index(i) for i in range(3))
    for lo, hi in zip(outer,outer[1:]):
        length = float(hi-lo)
        x = float(lo)+length*nodes
        xweights = (length*weights)[:,None,None]
        middle = np.sort(np.clip(x[:,None]*dx[:,0]+dx[:,1],0,float(CUTOFF)),axis=1)
        for low, high in zip(middle.T,middle.T[1:]):
            width = (high-low)[:,None]
            if not np.any(width):
                continue
            y = low[:,None]+width*nodes
            yweights = (width*weights)[:,:,None]
            for zl, zh in zip(zcuts,zcuts[1:]):
                lower = np.maximum(zl,np.abs(x[:,None]-y))
                span = np.maximum(0,np.minimum(zh,x[:,None]+y)-lower)
                if not np.any(span):
                    continue
                z = lower[:,:,None]+span[:,:,None]*inner
                r,s,t = [(x[:,None,None],y[:,:,None],z)[i] for i in inverse]
                tail = tail_value(r,0)*tail_value(s,1)*tail_value(t,2)
                pure_core = (r < rods[0,0]) & (s < rods[1,0]) & (t < rods[2,0])
                integrand = np.where(pure_core,0,tail)*r*s*t
                measure = xweights*yweights*span[:,:,None]*inner_weights
                booking += np.sum(measure*integrand*(projection(r)+projection(s)+t/2))
                if shift:
                    cosine = np.clip((r*r+s*s-t*t)/np.maximum(2*r*s,1e-30),-1,1)
                    theta = np.arccos(cosine)/np.pi
                    centered = theta-1/3
                    if axes[0] == 2:
                        other = np.clip((t*t+s*s-r*r)/np.maximum(2*t*s,1e-30),-1,1)
                        centered = 2*(theta-np.arccos(other)/np.pi)/3
                    angle += np.sum(measure*integrand*centered)
                    for offset, weight in zip(off_nodes,off_weights,strict=True):
                        centered_at_offset = median_probability(r,s,cosine,offset)-1/3
                        finite += weight*np.sum(measure*integrand*centered_at_offset)
    signed_shift = shift if types[2] == 0 else -shift
    return 8*booking/6,8*angle,2*signed_shift*finite


def minimum_ratio(rows):
    """Numerical composition at the unique downward-shift maximum."""
    m0,m1,m2,m3 = (-row[0] for row in rows)
    w1,w2 = -rows[1][2],-rows[2][2]
    if min(m0,m1,m2,m3,w1,w2) <= 0:
        return None
    terms = [-w2*m3,-2*w1*m3,3*(w2*m1-w1*m2),2*w2*m0,w1*m0]
    ratio, = (r.real for r in np.roots(terms) if np.isreal(r) and r.real > 0)
    booking = m0+3*m1*ratio+3*m2*ratio**2+m3*ratio**3
    shift = 3*(w1*ratio+w2*ratio**2)/booking
    return ratio/(1+ratio),0.75-shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order",type=int,nargs="+",default=(24,48))
    parser.add_argument("--bounds-only",action="store_true")
    args = parser.parse_args()
    if any(order < 4 for order in args.order):
        parser.error("each quadrature order must be at least 4")
    pairs = load_pairs("binary")
    print("Certified remainder bounds in units of pi²",
          tuple(map(float,remainder_bounds(pairs))),flush=True)
    if args.bounds_only:
        return
    magnitude = float(abs(pairs[1][1].contact-pairs[0][0].contact)/2)
    types = ((0,0,0),(1,1,0),(1,1,2),(2,2,2))
    for order in args.order:
        for axes in ((0,1,2),(2,0,1)):
            rows = [approximate_integrals(key,order,axes) for key in types]
            booking = sum(w*row[0] for w,row in zip((1,3,3,1),rows,strict=True))/8
            linear = 3*magnitude*(rows[1][1]-rows[2][1])/32
            finite = 3*(rows[1][2]+rows[2][2])/8
            minimum = minimum_ratio(rows)
            print("order",order,"axes",axes,"A/pi², J/pi² and D/pi² by type",rows,
                  "equimolar A/pi²",booking,"equimolar linear correction/pi²",linear,
                  "finite correction/pi²",finite,"linear ratio",0.75-linear/booking,
                  "finite ratio",0.75-finite/booking,
                  "CO2 fraction and minimum ratio",
                  minimum if minimum is not None else "sign conditions unresolved at this order",
                  flush=True)


if __name__ == "__main__":
    main()
