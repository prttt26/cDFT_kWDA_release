"""Check the full Mayer composition certificate in reports/wall-third-virial-full.md.

Lean: wdaWallFull_mixed_factor, wdaWallFull_ratio_lt_of_mixed_bounds,
wdaWallFull_ratio_lt_on_certified_range.
Run: python3 sympy/wall_third_virial_full.py  # PASS
"""

from fractions import Fraction as Q
import json
from pathlib import Path
import sys

import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import certify_wall_third_virial_full as cert


def symbolic():
    x,x0,d1,d2,u,v = sp.symbols("x x0 d1 d2 u v",real=True)
    d = 3*(1-x)**2*x*d1+3*(1-x)*x*x*d2
    assert sp.expand(d-3*x*(1-x)*((1-x)*d1+x*d2)) == 0
    assert [d.subs(x,point) for point in (0,1,sp.Rational(1,2))] == [0,0,3*(d1+d2)/8]
    assert sp.expand((1-x)*u+x*v-((1-x0)*u+x0*v)-(x-x0)*(v-u)) == 0
    assert sp.cancel(((1-x)*u+x*v).subs(x,u/(u-v))) == 0

    s,t,c = sp.symbols("s t c",nonnegative=True)
    assert sp.integrate(sp.integrate(8*c*t,(t,0,s))/4,(s,0,x)).expand() == c*x**3/3

    unit = Q(1,1<<53)
    angular_gamma = (cert.ANGLES+2)*unit/(1-(cert.ANGLES+2)*unit)
    assert cert.ANGLES <= 1024 and 2*angular_gamma < Q(1,1<<41)
    assert 2*Q(1,1<<35)+2*angular_gamma+16*unit < Q(1,1<<28)
    operations = (1<<23)+8
    gamma = operations*unit/(1-operations*unit)
    for factor,maximum in ((Q(8,6),34),(8,4)):
        entry = Q(1,1<<28)
        assert 4*factor*(entry+gamma*(maximum+entry)) < cert.sign.ROUND


def archive():
    data = json.loads(cert.ARCHIVE.read_text())
    assert data["sha256"] == cert.manifest()
    assert Q(data["radial_width"]) == cert.H
    assert data["angular_nodes"] == cert.ANGLES and data["q_scale"] == cert.sign.QSCALE
    assert Q(data["rounding"]) == cert.sign.ROUND
    delta = Q(data["delta"])
    assert Q("0.00875772") < delta < Q("0.00875774")
    rows = data["rows"]
    assert [(r["cross"],r["repeated"]) for r in rows] == list(cert.sign.TYPES)
    booking_intervals = (("-0.111660","-0.111445"),("-0.131092","-0.130812"),
                         ("-0.149590","-0.149203"),("-0.152937","-0.152376"))
    offset_intervals = {0:("-0.755e-6","1.403e-6"),2:("-4.385e-6","-1.772e-6")}
    remainder_upper = {0:Q("7.271e-7"),2:Q("8.265e-7")}
    u,v = (Q(offset_intervals[r][1]) for r in (0,2))
    x0 = Q("0.4419")
    assert (1-x0)*u+x0*v < 0 and v < u and x0 < Q("0.442")
    for row,bounds in zip(rows,booking_intervals,strict=True):
        center,radius = Q(row["booking"]),Q(row["booking_error"])
        assert radius > 0
        assert tuple(map(Q,row["A"])) == (center-radius,center+radius)
        low,high = map(Q,bounds)
        assert low <= center-radius <= center+radius <= high < 0
        if row["cross"] == row["repeated"]:
            assert "D" not in row
            continue
        center,radius = Q(row["angle"]),Q(row["angle_error"])
        assert radius > 0
        assert tuple(map(Q,row["J"])) == (center-radius,center+radius)
        offset = delta/4 if row["repeated"] == 0 else -delta/4
        low,high = sorted(offset*j for j in (center-radius,center+radius))
        remainder = Q(row["remainder"])
        assert 0 < remainder < remainder_upper[row["repeated"]]
        assert tuple(map(Q,row["D"])) == (low-remainder,high+remainder)
        dlo,dhi = map(Q,offset_intervals[row["repeated"]])
        assert dlo <= low-remainder <= high+remainder <= dhi

    composition = data["composition"]
    assert composition == cert.composition(rows)
    lo,hi = map(Q,composition["equimolar_ratio"])
    assert Q("0.7499860") < lo <= hi < Q("0.7499991")
    dlo,dhi = map(Q,composition["equimolar_D"])
    assert Q("-1.927e-6") < dlo <= dhi < Q("-1.385e-7")
    assert Q(0) < Q(composition["negative_above"]) < Q("0.442")
    assert Q(rows[1]["D"][0]) < 0 < Q(rows[1]["D"][1])


if __name__ == "__main__":
    symbolic()
    archive()
    print("PASS")
