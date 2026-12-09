"""Check the complete fixed-density wall adsorption in reports/wall-adsorption-cubic.md.

Lean: wdaWallAdsorption_pair_interchange, wdaWallAdsorption_chain_bookkeeping,
wdaWallAdsorption_oddsPolynomial, wdaWallAdsorption_odds_factor,
wdaWallAdsorption_odds_strictAnti, wdaWallAdsorption_unique_cubic_zero,
wdaWallAdsorption_certified_odds.
Run: python3 sympy/wall_adsorption_cubic.py  # PASS
"""

from fractions import Fraction as Q
import json
from math import comb
from pathlib import Path
import sys

import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import certify_wall_adsorption_cubic as cert


def euler():
    t,m,k,d = sp.symbols("t m k d",real=True)
    expansion = sp.series(sp.exp(-t*m+t*t*(k+d)),t,0,3).removeO().expand()
    assert sp.expand(expansion-(1-t*m+t*t*(k+d+m*m/2))) == 0
    bulk,weight = sp.symbols("bulk weight",real=True)
    assert sp.expand(weight*(-(bulk-m)*m+m*m/2)-weight*(3*m*m/2-bulk*m)) == 0

    n0,n1 = sp.symbols("n0 n1")
    sizes = (n0,n1)
    labels = [(i,z) for i in (0,1) for z in range(6)]
    accessible = sp.Matrix([sizes[i] if 1+i <= z <= 4 else 0 for i,z in labels])
    reference = sp.Matrix([sizes[i] for i,_ in labels])
    # Periodic translation-invariant signed pairs with distinct exclusion masks.
    kernel = sp.Matrix([[(1+i+j)*((z-y)%6 in (1,5))-3*((z-y)%6 == 0)
                         for j,y in labels] for i,z in labels])
    assert kernel == kernel.T
    missing = kernel*(reference-accessible)
    shifted_bulk = kernel*reference
    response = -accessible.multiply_elementwise(missing)
    square = missing.multiply_elementwise(missing)
    raw = accessible.dot(kernel*response+square/2)
    reduced = accessible.dot(3*square/2-shifted_bulk.multiply_elementwise(missing))
    assert sp.expand(raw-reduced) == 0


def geometric():
    q,r = sp.symbols("q r",nonnegative=True)
    f = sp.Function("f")
    l = sp.integrate(r*(r-q)*f(r),(r,q,5))
    assert sp.simplify(sp.diff(l,q,2)-q*f(q)) == 0
    unit_hard_core = sp.integrate(-r*(r-q),(r,q,1))
    assert sp.expand(unit_hard_core-(-sp.Rational(1,3)+q/2-q**3/6)) == 0
    assert sp.integrate(unit_hard_core,(q,0,1)) == -sp.Rational(1,8)
    assert sp.integrate(6*unit_hard_core**2+8*unit_hard_core/3,(q,0,1)) == -sp.Rational(37,210)
    a,b = sp.symbols("a b",real=True)
    assert sp.integrate((r-(a+b)/2)**2/2,(r,a,b)).expand() == sp.expand((b-a)**3/24)


def hard_core_enclosure():
    class Core:
        contact = Q(1)

        def boltzmann_jet(self,_):
            return cert.I.exact(1),cert.I.exact(0),cert.I.exact(0)

    core = Core()
    fields = cert.fields_at_wall((Q(0),Q(0)),((core,core),(core,core)))
    for coefficients,value in zip(cert.chain_coefficients(fields),(Q(1,8),Q(-37,210)),
                                  strict=True):
        degree = len(coefficients)-1
        for i,box in enumerate(coefficients):
            low,high = cert.endpoints(box)
            assert low <= comb(degree,i)*value <= high


def composition():
    c = sp.symbols("c0:4",real=True)
    x,z = sp.symbols("x z",real=True)
    polynomial = sum(v*z**i for i,v in enumerate(c))
    dens = sum(v*x**i*(1-x)**(3-i) for i,v in enumerate(c))
    assert sp.cancel(dens-(1-x)**3*polynomial.subs(z,x/(1-x))) == 0
    assert sp.expand(sp.diff(polynomial,z)-(c[1]+2*c[2]*z+3*c[3]*z*z)) == 0
    assert sp.diff(x/(1-x),x).simplify() == 1/(x-1)**2


def archive():
    data = json.loads(cert.ARCHIVE.read_text())
    assert data["sha256"] == cert.manifest()
    assert Q(data["radial_width"]) == cert.H
    assert Q("0.00875772") < Q(data["plane_offset"]) < Q("0.00875774")
    quadratic,chain = cert.chain_coefficients(data["fields"])
    direct = cert.triangle_coefficients()
    total = [p+q for p,q in zip(chain,direct,strict=True)]
    for key,boxes in (("quadratic",quadratic),("chain",chain),("triangle",direct),("total",total)):
        assert data[key] == cert.archive_boxes(boxes)
    assert all(y.hi < 0 for y in quadratic)
    assert total[0].lo > 0 and all(y.hi < 0 for y in total[1:])
    table = (("0.047133","0.047467"),("-0.156470","-0.155131"),
             ("-0.718657","-0.716875"),("-0.576392","-0.575639"))
    for box,(lo,hi) in zip(total,table,strict=True):
        a,b = cert.endpoints(box)
        assert Q(lo) < a <= b < Q(hi)
    for fraction,odds,edge,expected in ((Q("0.140"),Q(7,43),0,1),(Q("0.142"),Q(71,429),1,-1)):
        assert odds == fraction/(1-fraction)
        assert expected*sum(Q(pair[edge])*odds**i for i,pair in enumerate(table)) > 0
    assert cert.evaluate(total,Q("0.140")).lo > 0
    assert cert.evaluate(total,Q("0.142")).hi < 0
    for boxes,left,right in ((quadratic,"-0.316602","-0.316585"),
                            (chain,"-0.279035","-0.278769"),
                            (direct,"0.103486","0.103747"),
                            (total,"-0.175548","-0.175022")):
        lo,hi = cert.endpoints(cert.evaluate(boxes,Q(1,2)))
        assert Q(left) < lo <= hi < Q(right)


if __name__ == "__main__":
    euler()
    geometric()
    hard_core_enclosure()
    composition()
    archive()
    print("PASS")
