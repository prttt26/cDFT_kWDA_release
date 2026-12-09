"""Check the finite-displacement crossing in reports/wall-third-virial-crossing.md.

Lean: wdaWallCrossing_integrated_residual, wdaWallCrossing_unique,
wdaWallCrossing_certified_fraction, wdaWallCrossing_booking,
wdaWallCrossing_derivativeNumerator, wdaWallCrossing_odds_deriv,
wdaWallCrossing_numerator_strictAnti, wdaWallCrossing_unique_numerator_root,
wdaWallCrossing_reciprocal_odds.
Run: python3 sympy/wall_third_virial_crossing.py  # PASS
"""

from fractions import Fraction as Q
import json
from pathlib import Path
import sys

import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import certify_wall_third_virial_crossing as cert


def symbolic():
    delta,s,t,beta,gamma = sp.symbols("delta s t beta gamma",nonnegative=True)
    residual = beta*t**2+gamma*t**3
    weighted = sp.integrate((delta-t)*residual/4,(t,0,delta))
    twice = sp.integrate(sp.integrate(residual,(t,0,s))/4,(s,0,delta))
    assert sp.expand(weighted-twice) == 0
    assert sp.expand(weighted-beta*delta**4/48-gamma*delta**5/80) == 0
    assert sp.integrate((delta-t)*t/4,(t,0,delta)) == delta**3/24

    R,z,w = sp.symbols("R z w",nonnegative=True)
    assert sp.integrate(2*w*sp.sqrt(R*R-w*w),(w,0,R)).simplify() == 2*R**3/3
    assert sp.integrate(2*(s-z)*2*z,(z,0,s)) == 2*s**3/3
    assert 2*sp.integrate(z,(z,0,s)) == s*s
    assert 2*sp.integrate(z*z,(z,0,s)) == 2*s**3/3

    x,p,n = sp.symbols("x p n",positive=True)
    crossing = p/(p+n)
    assert sp.cancel((1-x)*p-x*n-(p+n)*(crossing-x)) == 0
    assert sp.cancel(sp.diff(crossing,p)-n/(p+n)**2) == 0
    assert sp.cancel(sp.diff(crossing,n)+p/(p+n)**2) == 0
    m0,m1,m2,m3 = sp.symbols("m0:4",positive=True)
    mass = m0+3*m1*x+3*m2*x*x+m3*x**3
    reversed_mass = m3+3*m2/x+3*m1/x**2+m0/x**3
    signal = p*m0-2*n*m0*x-3*(p*m2+n*m1)*x*x-2*p*m3*x**3+n*m3*x**4
    ratio_shift = 3*x*(p-n*x)/mass
    assert sp.cancel(mass**2*sp.diff(ratio_shift,x)-3*signal) == 0
    assert sp.cancel((signal+p*mass).subs(x,p/n)) == 0
    assert sp.cancel(ratio_shift+3*(n-p/x)/(x*reversed_mass)) == 0
    reduced = -2*n*m0-6*(p*m2+n*m1)*x-2*p*m3*x*x
    assert sp.expand(sp.diff(signal,x)-reduced+4*m3*x*x*(p-n*x)) == 0

    unit = Q(1,1<<53)
    n = cert.MAX_RADIAL*(cert.MAX_RADIAL-1)//2+8
    gamma = n*unit/(1-n*unit)
    angular_steps = cert.ANGLES+2
    angular_gamma = angular_steps*unit/(1-angular_steps*unit)
    assert cert.ANGLES == 1024 and 2*angular_gamma < Q(1,1<<41)
    for factor,maximum in ((Q(8,6),34),(8,4)):
        entry = Q(1,1<<28)
        assert 4*factor*(entry+gamma*(maximum+entry)) < cert.sign.ROUND


def unit_core():
    """Check the disk projection against the exact equal-hard-core limit."""
    theta = sp.Symbol("theta",real=True)
    first = sp.integrate(sp.sin(theta)**2/2,(theta,0,sp.pi/3))
    second = sp.integrate(2*sp.cos(theta)**2*sp.sin(theta)**2,
                          (theta,sp.pi/3,sp.pi/2))
    assert sp.simplify(16*(first+second)/sp.pi) == 2-3*sp.sqrt(3)/(2*sp.pi)

    class Core:
        contact = Q(1)

        def boltzmann_jet(self,_):
            return cert.I.exact(1),cert.I.exact(0),cert.I.exact(0)

    lo,hi = cert.curvature(Core(),Core())
    lower,upper = Q("1.7320508"),Q("1.7320509")
    assert lower**2 < 3 < upper**2
    exact_lower = 2-3*upper/(2*cert.sign.PI_LOW)
    exact_upper = 2-3*lower/(2*cert.sign.PI_HIGH)
    assert lo <= exact_lower < exact_upper <= hi


def turning_brackets(booking_rows,mixed_rows):
    mass = [tuple(-Q(z) for z in reversed(row["A"])) for row in booking_rows]
    p = tuple(map(Q,mixed_rows[0]["D"]))
    n = tuple(-Q(z) for z in reversed(mixed_rows[1]["D"]))
    assert all(0 < lo <= hi for lo,hi in (*mass,p,n))

    def weighted(coefficients):
        terms = [sorted(c*z for z in bounds) for c,bounds in zip(coefficients,mass,strict=True)]
        return tuple(sum(term[i] for term in terms) for i in (0,1))

    def signal(x):
        t = x/(1-x)
        a = weighted((1,0,-3*t*t,-2*t**3))
        b = weighted((-2*t,-3*t*t,0,t**4))
        terms = ([y*z for y in a for z in p],[y*z for y in b for z in n])
        return sum(map(min,terms)),sum(map(max,terms))

    low_max,high_max,low_min,high_min = [signal(Q(q)) for q in ("0.020","0.078","0.655","0.684")]
    assert low_max[0] > 0 > high_max[1]
    assert low_min[1] < 0 < high_min[0]


def archive():
    data = json.loads(cert.ARCHIVE.read_text())
    assert data["sha256"] == cert.manifest()
    assert Q(data["radial_width"]) == cert.H and data["angular_nodes"] == cert.ANGLES
    assert Q(data["curvature_width"]) == cert.CURVE_WIDTH
    assert data["curvature_angles"] == cert.CURVE_ANGLES
    delta = Q(data["delta"])
    assert Q("0.00875772") < delta < Q("0.00875774")
    rows = data["rows"]
    assert [r["direction"] for r in rows] == [1,-1]
    rounding = (("1.495e-7","5.560e-7","1.311e-8"),("-3.400e-6","-2.794e-6","1.932e-8"))
    for row,display in zip(rows,rounding,strict=True):
        center,radius = Q(row["center"]),Q(row["radius"])
        js = tuple(map(Q,row["J"]))
        cs = tuple(map(Q,row["curvature"]))
        assert radius > 0 and js == (center-radius,center+radius)
        assert cs[0] <= cs[1]
        beta,gamma,debit = (Q(row[k]) for k in ("beta","gamma","error"))
        assert beta > 0 and gamma > 0
        dlow,dhigh,emax = map(Q,display)
        assert 0 < debit == beta*delta**4/48+gamma*delta**5/80 < emax
        lo,hi = sorted(row["direction"]*(delta*j/4+delta**3*c/24)
                       for j,c in zip(js,cs,strict=True))
        assert tuple(map(Q,row["D"])) == (lo-debit,hi+debit)
        assert dlow < lo-debit <= hi+debit < dhigh

    assert data["crossing"] == cert.composition(rows)
    low,high = map(Q,data["crossing"])
    assert Q("0.0421") < low <= high < Q("0.1660")
    p_lower,p_upper = map(Q,rounding[0][:2])
    n_lower,n_upper = map(Q,rounding[1][:2])
    assert Q("0.0421") < p_lower/(p_lower-n_lower)
    assert p_upper/(p_upper-n_upper) < Q("0.1660")

    archived = json.loads(cert.full.ARCHIVE.read_text())["rows"]
    turning_brackets(archived,rows)
    for target,row in zip(archived[1:3],rows,strict=True):
        target["D"] = row["D"]
    lo,hi = map(Q,cert.full.composition(archived)["equimolar_ratio"])
    assert Q("0.74999116") < lo <= hi < Q("0.74999394")


if __name__ == "__main__":
    symbolic()
    unit_core()
    archive()
    print("PASS")
