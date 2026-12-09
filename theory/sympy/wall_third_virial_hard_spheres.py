"""Check the additive hard-sphere benchmark in reports/wall-third-virial-hs.md.

Lean: wdaHsPlane_reflectedBall, wdaHsPlane_median_deficit,
wdaHsPlane_integrated_deficit, wdaHsPlane_signed_correction.
Run: python3 sympy/wall_third_virial_hard_spheres.py  # PASS
"""

import sympy as sp


R = sp.Rational


def lens_and_angle():
    left,right,r = sp.symbols("left right r",positive=True)
    plane = (r*r+left*left-right*right)/(2*r)
    cap1,cap2 = left-plane,right-(r-plane)
    cap = lambda radius,height: sp.pi*height**2*(radius-height/3)
    lens = sp.pi*(left+right-r)**2*(r*r+2*r*(left+right)-3*(left-right)**2)/(12*r)
    assert sp.factor(cap(left,cap1)+cap(right,cap2)-lens) == 0
    assert lens.subs({r:1,left:1,right:1}) == 5*sp.pi/12

    k,y = sp.symbols("k y",positive=True)
    radial = (r*r+k*k)*sp.atan(k/r)/2+k*r/2-sp.pi*k*k/4
    assert sp.simplify(sp.diff(radial,r)-r*sp.atan(k/r)) == 0
    assert sp.limit(radial,r,0,dir="+") == 0
    primitive = -y*y*sp.acos(y)/2+3*y*sp.sqrt(1-y*y)/4+sp.asin(y)/4+sp.pi*(y*y/2-y**3/3)
    integrand = -y*sp.acos(y)+sp.sqrt(1-y*y)+sp.pi*(y-y*y)
    assert sp.simplify(sp.diff(primitive,y)-integrand) == 0
    angle = sp.simplify(2*sp.pi*(primitive.subs(y,1)-primitive.subs(y,R(1,2))))
    assert sp.expand(angle-5*sp.pi**2/12+3*sp.pi*sp.sqrt(3)/8) == 0
    shell = sp.expand(4*sp.pi*(angle/sp.pi-lens.subs({r:1,left:1,right:1})/3))
    assert shell == 10*sp.pi**2/9-3*sp.pi*sp.sqrt(3)/2
    b = sp.Symbol("b",positive=True)
    epsilon,n0,n1 = sp.symbols("epsilon n0 n1",real=True)
    leading = 0
    for sign,weight in ((-1,3*n0**2*n1),(1,3*n0*n1**2)):
        delta = -sign*epsilon/2
        normalized = 1-delta/b
        center = -delta*b**6*shell*(normalized**3-1)/12
        leading += weight*sp.series(center,epsilon,0,3).removeO()
    assert sp.simplify(leading-3*b**5*shell*epsilon**2*n0*n1*(n0+n1)/16) == 0


def reflection_and_bookings():
    z,s,b,u = sp.symbols("z s b u",real=True)
    assert sp.expand((2*s-z)**2-z*z) == 4*s*s-4*s*z
    cap_difference = sp.integrate(sp.pi*(b*b-z*z),(z,-s,s))
    assert sp.expand(cap_difference-2*sp.pi*(b*b*s-s**3/3)) == 0
    assert sp.integrate(2*sp.pi**2*b**4*u*u,(u,0,s))/4 == sp.pi**2*b**4*s**3/6
    cosine = sp.Symbol("cosine", real=True)
    radius = sp.Symbol("r",positive=True)
    uniform = (sp.integrate(s-cosine,(cosine,-radius,s))+
               sp.integrate(cosine-s,(cosine,s,radius)))/(2*radius)
    assert sp.simplify(uniform-(radius/2+s*s/(2*radius))) == 0


def point_particle_limit():
    x = sp.Symbol("x",real=True)
    cdf = R(1,2)+(3*x-x**3)/4
    assert sp.diff(cdf,x) == 3*(1-x*x)/4
    assert cdf.subs(x,-1) == 0 and cdf.subs(x,1) == 1
    split = 2*cdf*(1-cdf)
    assert sp.integrate(split,(x,0,1)) == R(9,35)
    assert (sp.integrate(split,(x,0,1))-R(1,3))*(4*sp.pi/3)**2/4 == -32*sp.pi**2/945
    # Domain removal and offset motion bound the two mixed contributions.
    gap = R(1,10)
    upper = -R(32,945)+R(8,27)*gap+(R(4,9)+R(8,27))*gap**3
    assert upper < 0


def pi_bounds():
    # Machin's formula. The even-length alternating sums end below arctan.
    def atan_pair(x):
        lo = sum((-1)**k*x**(2*k+1)/(2*k+1) for k in range(10))
        return lo,lo+x**21/21

    lo1,hi1 = atan_pair(R(1,5))
    lo2,hi2 = atan_pair(R(1,239))
    twice = 2*R(1,5)/(1-R(1,25))
    fourfold = 2*twice/(1-twice**2)
    assert (fourfold-R(1,239))/(1+fourfold*R(1,239)) == 1
    lo,hi = R("3.14159"),R("3.14160")
    assert lo < 16*lo1-4*hi2 < 16*hi1-4*lo2 < hi
    return lo,hi


def mixed_offset(a, b, constant, lipschitz):
    """Enclose D/pi² for one mixed triangle with majority side cap a."""
    delta = b-a
    edge = a/b
    zeroth = abs(edge**3-1)/3
    first = abs((edge**4-1)/4-(edge**3-1)/3)
    low,high = constant
    center = abs(delta)*b**6
    lower = center*(low*zeroth-lipschitz*first)
    upper = center*(high*zeroth+lipschitz*first)
    assert lower > 0
    loss = b**4*abs(delta)**3/6
    return (lower,upper+loss) if delta >= 0 else (lower-loss,upper)


def pair_booking(d1,d2,d3):
    """Unpermuted absolute-projection integral divided by pi²."""
    r = sp.Symbol("r",positive=True)
    contact = (d1+d2)/2
    left,right = (d1+d3)/2,(d2+d3)/2
    shift = abs(left-right)
    union = left+right
    assert 0 <= shift < contact < union
    polynomial = (union-r)**2*(r*r+2*r*union-3*shift**2)*(r*r+shift**2)
    inner = R(16,9)*min(left,right)**3*shift**4
    return inner+sp.integrate(polynomial,(r,shift,contact))/6


def benchmark():
    low_pi,high_pi = pi_bounds()
    low_sqrt,high_sqrt = R("1.73205"),R("1.73206")
    assert 0 < low_sqrt and low_sqrt**2 < 3 < high_sqrt**2
    constant = (R(5,18)-3*high_sqrt/(8*low_pi), R(5,18)-3*low_sqrt/(8*high_pi))
    lipschitz = 2/low_pi+R(2,3)
    gap = R(1,50)
    assert (1-gap)**2*(constant[0]-lipschitz*gap)-gap/6 > 0
    d0,d1 = R("0.95517864"),R("0.97269410")
    b = (d0+d1)/2
    aab,abb = (mixed_offset(a,b,constant,lipschitz) for a in (d0,d1))
    assert R("4.119e-6") < aab[0] <= aab[1] < R("4.963e-6")
    assert R("4.095e-6") < abb[0] <= abb[1] < R("4.958e-6")
    flow = 3*(aab[0]+abb[0])/8
    fhigh = 3*(aab[1]+abb[1])/8
    assert R("3.04e-5") < low_pi**2*flow <= high_pi**2*fhigh < R("3.68e-5")
    baseline = R(0)
    for species,weight in (
        ((d0,d0,d0),1), ((d0,d0,d1),3), ((d0,d1,d1),3), ((d1,d1,d1),1)
    ):
        a,b,c = species
        booking = (pair_booking(a,b,c)+pair_booking(b,c,a)+pair_booking(c,a,b))/6
        baseline += R(weight,8)*booking
    assert R("0.11237614") < baseline < R("0.11237615")
    assert R("0.7500274") < R(3,4)+flow/baseline
    assert R(3,4)+fhigh/baseline < R("0.7500332")


if __name__ == "__main__":
    lens_and_angle()
    reflection_and_bookings()
    point_particle_limit()
    benchmark()
    print("PASS")
