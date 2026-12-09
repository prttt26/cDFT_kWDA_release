"""Check the separated-plane correction in reports/wall-third-virial-offset.md.

Lean: wdaWallThirdOffset_booking_sum, wdaWallThirdOffset_median, wdaWallThirdOffset_neg,
wdaWallThirdOffset_shift_bound, wdaWallThirdOffset_fixed_order,
wdaWallThirdOffset_integral_aligned, wdaWallThirdOffset_integral_bound.
Run: python3 sympy/wall_third_virial_offset.py  # PASS
"""

from itertools import permutations, product

import sympy as sp


def booking_defect(height):
    one_partner = two_partners = 0
    for x, y, z in permutations(height):
        one_partner += max(y-x, 0)
        two_partners += max(min(y,z)-x, 0)
    return (2*two_partners-one_partner)*sp.Rational(1,24)


def correction(height):
    return (3*sorted(height)[1]-sum(height))*sp.Rational(1,12)


def exact_bookings():
    triples = list(product(range(-2,3),repeat=3))
    for height in triples:
        original = correction(height)
        assert booking_defect(height) == original
        assert correction(tuple(-x for x in height)) == -original
        for shifts in triples:
            moved = tuple(x+a for x,a in zip(height,shifts,strict=True))
            spread = max(shifts)-min(shifts)
            assert abs(correction(moved)-original) <= sp.Rational(spread,6)

    d = sp.Rational(1,3)
    height = (-2,0,2)
    for index, expected in ((1,d/6),(2,-d/12)):
        shifts = tuple(d if i == index else 0 for i in range(3))
        forward = correction(tuple(x+a for x,a in zip(height,shifts,strict=True)))
        reflected = correction(tuple(-x+a for x,a in zip(height,shifts,strict=True)))
        assert (forward+reflected)/2 == expected
    weights = {height: sp.Rational(1+sum(x*x for x in height),7)*height[1]**2-1
               for height in triples}
    shifts = (0,d,0)
    assert sum(w*correction(height) for height,w in weights.items()) == 0
    tilted = sum(w*correction(tuple(x+a for x,a in zip(height,shifts,strict=True)))
                 for height,w in weights.items())
    assert abs(tilted) <= d*sum(map(abs,weights.values()))/6


def symbolic_orientation():
    x,y,z,a,b,c = sp.symbols("x y z a b c",real=True)
    fixed_order = (2*(y+b)-(x+a)-(z+c))/12-(2*y-x-z)/12
    assert sp.expand(fixed_order-(2*b-a-c)/12) == 0

    r = sp.symbols("r",positive=True)
    d,p = sp.symbols("delta p",real=True)
    # The axial projection of a vector of length r is uniform on [-r,r].
    split = (sp.integrate(d-p,(p,-r,d))+sp.integrate(p-d,(p,d,r)))/(2*r)
    assert sp.simplify(split-r/2-d*d/(2*r)) == 0
    assert sp.integrate(d-p,(p,-r,r))/(2*r) == d
    assert sp.integrate(p-d,(p,-r,r))/(2*r) == -d
    s,t = sp.symbols("s t",positive=True)
    cosine = (r*r+s*s-t*t)/(2*r*s)
    assert sp.diff(cosine,t)*8*sp.pi**2*r*r*s*s == -8*sp.pi**2*r*s*t
    angle = sp.acos(cosine)
    mixed = sp.diff(angle,r,s,t)
    assert sp.simplify(mixed.subs({r:1,s:1,t:sp.sqrt(2)})) == 2*sp.sqrt(2)
    discriminant = 4*r*r*s*s-(r*r+s*s-t*t)**2
    numerator = 3*(s*s+t*t-r*r)*(r*r+t*t-s*s)-discriminant
    rate = 2*t/sp.sqrt(discriminant)
    assert sp.simplify(sp.diff(angle,t)**2-rate**2) == 0
    assert sp.simplify(sp.diff(rate,r,s)-8*r*s*t*numerator/discriminant**sp.Rational(5,2)) == 0
    lo,hi = sp.Rational(99,100),sp.Rational(101,100)
    base_lo,base_hi = sp.Rational(141,100),sp.Rational(142,100)
    assert hi-lo < base_lo < base_hi < 2*lo
    factor_lower = lo*lo+base_lo*base_lo-hi*hi
    assert factor_lower > 0
    assert 3*factor_lower**2-4*hi**4 > 7
    # Products of bump derivatives over a side box have zero pair marginals.
    bump = p**2*(1-p)**2
    assert sp.integrate(sp.diff(bump,p),(p,0,1)) == 0

    theta1,theta2 = sp.symbols("theta1 theta2",real=True)
    theta3 = sp.pi-theta1-theta2
    coefficients = [theta/sp.pi-sp.Rational(1,3) for theta in (theta1,theta2,theta3)]
    assert sp.expand(sum(coefficients)) == 0
    unique_species = d*coefficients[2]/4
    assert unique_species.subs(theta3,sp.pi/3) == 0
    assert sp.simplify(unique_species.subs(theta2,sp.pi/3-theta1)-d/12) == 0

    p = sp.symbols("p", positive=True)
    q = sp.symbols("q", nonnegative=True)
    quadratic = p*(x*x+y*y)+q*(x-y)**2
    covariance = sp.hessian(quadratic,(x,y)).inv()
    assert sp.simplify(covariance[0,1]/covariance[0,0]-q/(p+q)) == 0
    for slope, cosine, coefficient in (
        (0, 0, sp.Rational(1,24)),
        (1, sp.Rational(1,2), 0),
        (1+sp.sqrt(2), sp.sqrt(2)/2, -sp.Rational(1,48)),
    ):
        slope = sp.sympify(slope)
        assert sp.simplify(slope/(1+slope)-cosine) == 0
        assert (sp.acos(cosine)/sp.pi-sp.Rational(1,3))/4 == coefficient


if __name__ == "__main__":
    exact_bookings()
    symbolic_orientation()
    print("PASS")
