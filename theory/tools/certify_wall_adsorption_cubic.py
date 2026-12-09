#!/usr/bin/env python3
"""Enclose the complete third-order hard-wall adsorption at fixed reservoir density."""

import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import comb
from pathlib import Path

import certify_wall_third_virial_crossing as triangle


sign = triangle.sign
I, UNIT, CUT = sign.I, sign.UNIT, sign.CUT
H = Q(1,512)
SPECIES = range(2)
PAIR_INDICES = tuple(combinations_with_replacement(SPECIES,2))
ARCHIVE = Path(__file__).with_name("data")/"wall_adsorption_cubic.json"


def manifest():
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__).resolve(),triangle.ARCHIVE.resolve())
    return {**triangle.manifest(), **{str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest()
                                      for p in paths}}


def endpoints(box):
    return Q(box.lo,UNIT),Q(box.hi,UNIT)


def archive_boxes(boxes):
    return [list(map(str,endpoints(box))) for box in boxes]


def midpoint(value, width, second_bound):
    debit = width**3*second_bound/24
    return value*I.exact(width)+I.bounds(-debit,debit)


@dataclass
class MayerProjection:
    moments: dict
    mass_one: Q
    mass_two: Q
    maximum: Q

    @property
    def bulk(self):
        return 2*self.moments[Q(0)][1]

    def missing(self, offset):
        distance = min(CUT,abs(offset))
        one,two = self.moments[distance]
        positive = two-I.exact(distance)*one
        return self.bulk-positive if offset < 0 else positive

    @property
    def bounds(self):
        return 2*self.mass_two,self.mass_one,CUT*self.maximum


def prepare_projection(pair, radial_queries):
    edges = sorted({i*H for i in range(int(CUT/H)+1)} | {pair.contact} | radial_queries)
    one = two = I.exact(0)
    moments = {CUT:(one,two)}
    mass_one = mass_two = Q(0)
    maximum = Q(1)
    for a,b in reversed(list(zip(edges,edges[1:]))):
        width = b-a
        moment_one,moment_two = (sign.moment(a,b,power) for power in (1,2))
        if b <= pair.contact:
            bound = Q(1)
            one -= I.exact(moment_one)
            two -= I.exact(moment_two)
        else:
            r = I.bounds(a,b)
            f,first,second = sign.excess(pair,r)
            bound = sign.absolute(f)
            center = I.exact((a+b)/2)
            value = sign.excess(pair,center)[0]
            one += midpoint(center*value,width,sign.absolute(2*first+r*second))
            two += midpoint(center*center*value,width,
                            sign.absolute(2*f+4*r*first+r*r*second))
        moments[a] = (one,two)
        mass_one += bound*moment_one
        mass_two += bound*moment_two
        maximum = max(maximum,bound)
    return MayerProjection(moments,mass_one,mass_two,maximum)


def wall_panels(plane, end):
    edges = [plane+i*H for i in range((end-plane)//H+1)]
    if edges[-1] < end:
        edges.append(end)
    return tuple(((a+b)/2,b-a) for a,b in zip(edges,edges[1:]))


def fields_at_wall(planes,pair_matrix):
    panels = tuple(wall_panels(plane,max(planes)+CUT) for plane in planes)
    queries = [set() for _ in range(3)]
    for i,row in enumerate(panels):
        for z,_ in row:
            for j,plane in enumerate(planes):
                queries[i+j].add(min(CUT,abs(z-plane)))
    pair_projections = tuple(prepare_projection(pair_matrix[i][j],queries[i+j])
                             for i,j in PAIR_INDICES)
    result = []
    for i,row in enumerate(panels):
        left,right = pair_projections[i:i+2]
        projections = (left,right)
        bounds = tuple(p.bounds for p in projections)
        products = {(j,k):bounds[j][2]*bounds[k][0]+2*bounds[j][1]*bounds[k][1]
                    +bounds[j][0]*bounds[k][2] for j,k in PAIR_INDICES}
        areas = [I.exact(0) for _ in SPECIES]
        squares = {jk:I.exact(0) for jk in PAIR_INDICES}
        for z,width in row:
            missing = [p.missing(z-a) for p,a in zip(projections,planes,strict=True)]
            for j in SPECIES:
                areas[j] += midpoint(missing[j],width,bounds[j][2])
            for j,k in PAIR_INDICES:
                squares[j,k] += midpoint(missing[j]*missing[k],width,products[j,k])
        result.append(dict(bulk=archive_boxes([p.bulk for p in projections]),
                           areas=archive_boxes(areas),
                           products=archive_boxes(list(squares.values()))))
    return result


def load_boxes(values):
    return [I.bounds(*map(Q,row)) for row in values]


def chain_coefficients(fields):
    quadratic = [I.exact(0) for _ in range(3)]
    cubic = [I.exact(0) for _ in range(4)]
    for i,row in enumerate(fields):
        areas,bulk,products = (load_boxes(row[key]) for key in ("areas","bulk","products"))
        for j in SPECIES:
            quadratic[i+j] -= areas[j]
            for k in SPECIES:
                cubic[i+j+k] += 6*products[j+k]-4*bulk[j]*areas[k]
    return quadratic,cubic


def triangle_coefficients():
    booking = json.loads(triangle.full.ARCHIVE.read_text())["rows"]
    shifts = json.loads(triangle.ARCHIVE.read_text())["rows"]
    result = []
    for i,row in enumerate(booking):
        a = load_boxes([row["A"]])[0]
        d = load_boxes([shifts[i-1]["D"]])[0] if i in (1,2) else I.exact(0)
        result.append(comb(3,i)*(d-I.exact(Q(3,4))*a))
    return result


def evaluate(coefficients,x):
    n = len(coefficients)-1
    return sum((box*I.exact(x**i*(1-x)**(n-i)) for i,box in enumerate(coefficients)),
               I.exact(0))


def certify():
    matrix = sign.tail.load_pairs("binary")
    delta = (matrix[1][1].contact-matrix[0][0].contact)/2
    assert 0 < delta < Q(1,100)
    fields = fields_at_wall((Q(0),delta),matrix)
    quadratic,chain = chain_coefficients(fields)
    direct = triangle_coefficients()
    total = [a+b for a,b in zip(chain,direct,strict=True)]
    assert all(box.hi < 0 for box in quadratic)
    assert total[0].lo > 0 and all(box.hi < 0 for box in total[1:])
    for label,rows in (("quadratic",quadratic),("chain",chain),("triangle",direct),("total",total)):
        print(label,[tuple(map(float,endpoints(row))) for row in rows],flush=True)
    return dict(radial_width=str(H),plane_offset=str(delta),fields=fields,
                quadratic=archive_boxes(quadratic),chain=archive_boxes(chain),
                triangle=archive_boxes(direct),total=archive_boxes(total),sha256=manifest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(certify(),indent=2)+"\n")


if __name__ == "__main__":
    main()
