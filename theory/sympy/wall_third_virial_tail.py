"""Verify the finite-shift remainder in reports/wall-third-virial-tail.md.

Lean: wdaWallTail_layer_cap, wdaWallTail_triangle_difference,
wdaWallTail_median_deviation, wdaWallTail_offset_remainder,
wdaWallTail_composition_signal_strict.
Run: python3 sympy/wall_third_virial_tail.py  # PASS
"""

from fractions import Fraction as Q
from pathlib import Path
import sys

import numpy as np
import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import wall_third_virial_tail as cert


def symbolic():
    f,g,h,a,b,c,p,q = sp.symbols("f g h a b c p q",real=True)
    full_minus_core = f*(g-h)*p-a*(b-c)*q
    expanded = (f-a)*(g-h)*p+a*((g-b)-(h-c))*p+a*(b-c)*(p-q)
    assert sp.expand(expanded-full_minus_core) == 0
    r,z,s,u = sp.symbols("r z s u",real=True)
    assert sp.expand(sp.integrate(sp.pi*(r*r-z*z),(z,-u,u))-2*sp.pi*(r*r*u-u**3/3)) == 0
    assert sp.expand((2*s-z)**2-z*z-4*s*(s-z)) == 0
    moment,variation,maximum = sp.symbols("M V S",nonnegative=True)
    linear_bound = 8*sp.pi**2*moment*variation*maximum*s
    deficit = sp.integrate(linear_bound,(s,0,u))
    remainder = sp.integrate(deficit,(u,0,z))/4
    assert remainder == sp.pi**2*moment*variation*maximum*z**3/3
    t,m0,m1,m2,m3,w1,w2 = sp.symbols("t m0 m1 m2 m3 w1 w2",positive=True)
    denom = m0+3*m1*t+3*m2*t*t+m3*t**3
    ratio = 3*(w1*t+w2*t*t)/denom
    signal = w1*m0/t**2+2*w2*m0/t+3*(w2*m1-w1*m2)-2*w1*m3*t-w2*m3*t*t
    assert sp.factor(sp.diff(ratio,t)-3*t*t*signal/denom**2) == 0
    assert sp.diff(signal,t).is_negative


def archived_pairs():
    pairs = cert.load_pairs("binary")
    diameter0,diameter1 = (pairs[i][i].contact for i in range(2))
    delta = (diameter1-diameter0)/2
    assert Q("0.00875772") < delta < Q("0.00875774")
    assert abs(pairs[0][1].contact-(diameter0+diameter1)/2) < Q(1,1<<52)
    lo,hi = cert.remainder_bounds(pairs)
    assert 0 < lo < Q("8.070e-7")
    assert 0 < hi < Q("9.404e-7")
    assert Q(3,8)*(lo+hi) < Q("6.56e-7")


def sphere_limits():
    cosine = np.array([-1,-0.5,0,0.5,1])
    np.testing.assert_allclose(cert.median_probability(1,1,cosine,0),
                               np.arccos(cosine)/np.pi,atol=1e-14,rtol=0)
    # Opposite equal caps are disjoint. Coincident equal caps cancel.
    np.testing.assert_allclose(cert.median_probability(1,1,np.array([-1,1]),0.3),[0.7,0],
                               atol=1e-14,rtol=0)
    # If only one cap is nonempty, its area is the median probability.
    np.testing.assert_allclose(cert.median_probability(0.1,1,cosine,0.3),0.35,
                               atol=1e-14,rtol=0)


if __name__ == "__main__":
    symbolic()
    archived_pairs()
    sphere_limits()
    print("PASS")
