"""Check finite-slit overlap in reports/wall-adsorption-cubic.md.

Lean: wdaWallSlit_translation_length, wdaWallSlit_clipping, wdaWallSlit_clipping_drop,
wdaWallSlit_triangle_clearance, wdaWallSlit_triangle_clip_bound,
wdaWallSlit_triangle_radial_clip_factor,
wdaWallSlit_chain_cross, wdaWallSlit_truncated_chain, wdaWallSlit_chain_boundary_nonpos,
wdaWallSlit_pure_chain_boundary_nonpos, wdaWallSlit_width_zero,
wdaWallSlit_shell_sign, wdaWallSlit_radial_decay, wdaWallSlit_integrated_radial_decay,
wdaWallSlit_exp_envelope, wdaWallSlit_positive_concave,
wdaWallSlit_positive_overlap, wdaWallSlit_overlap_antitone,
wdaWallSlit_reflected_tail_moment, wdaWallSlit_overlap_slope,
wdaWallSlit_zero_order, wdaWallSlit_certified_odds,
wdaWallSlit_narrow_odds_strictAnti, wdaWallSlit_narrow_crossover,
wdaWallSlit_remainder_floor, wdaWallSlit_compositionCubic,
wdaWallSlit_composition_pos_below_one, wdaWallSlit_mixed_onset_unique,
wdaWallSlit_mixed_onset_tangent.
Run: python3 sympy/wall_slit_overlap.py  # PASS
"""

from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import certify_wall_slit_overlap as cert


def geometry():
    for diameter, before, after in product(range(5), range(6), range(6)):
        if before <= after:
            drop = max(diameter-before, 0) - max(diameter-after, 0)
            assert 0 <= drop <= (after-before if before < diameter else 0)
    offsets = (0, 1, 2)
    for arity in (2, 3):
        for positions in product(range(-3, 4), repeat=arity):
            a = offsets[:arity]
            left = max(t - z for t, z in zip(a, positions, strict=True))
            right = max(t + z for t, z in zip(a, positions, strict=True))
            diameter = max(positions) - min(positions)
            assert left + right <= 2 * max(a) + diameter
            for width in range(5, 15):
                length = max(width - left - right, 0)
                lattice = sum(all(t <= q + z < width - t for t, z in zip(a, positions, strict=True))
                              for q in range(-16, 22))
                average = Q(2 * sum(a), arity)
                assert length == lattice
                assert length - (width - average) == average - left - right + max(left + right - width, 0)
                assert max(left + right - width, 0) <= sum(
                    max(a[i] + a[j] + abs(positions[i] - positions[j]) - width, 0)
                    for i in range(arity) for j in range(i+1, arity))
    # A coincident maximum species offset and an axial pair at its range saturate the clearance.
    assert max(2 - z for z in (0, 2, 5)) + max(2 + z for z in (0, 2, 5)) == 2 * 2 + 5


def chain():
    l, r, u = sp.symbols("l r u", real=True)
    term = lambda x: 3 * x**2 / 2 - u * x
    assert sp.expand(term(l+r) - term(l) - term(r)) == 3 * l * r

    # Finite slit with two species, different exclusion planes and an even
    # range-two lattice kernel. The independent full-lattice response gives
    # the same cross term and the discarded single-wall tails.
    n = (Q(2, 3), Q(1, 3))
    a = (0, 1)
    support = range(-2, 3)
    for width in range(3, 8):
        def wall(i, z):
            return sum(n[j] * (1 + i + j) * sum(z - q < a[j] for q in support) for j in range(2))

        def pair_integral(i, z):
            return sum(n[j] * (1 + i + j) * sum(not a[j] <= z-q < width-a[j] for q in support)
                       for j in range(2))

        finite = single = cross = discarded = Q(0)
        for i in range(2):
            bulk = sum(n[j] * (1 + i + j) * len(support) for j in range(2))
            for z in range(a[i], width - a[i]):
                f = pair_integral(i, z)
                assert f == wall(i, z) + wall(i, width - 1 - z)
                finite += n[i] * (3 * f**2 / 2 - bulk * f)
                cross += 3 * n[i] * wall(i, z) * wall(i, width - 1 - z)
            for z in range(a[i], 8):
                f = wall(i, z)
                isolated = n[i] * (3 * f**2 / 2 - bulk * f)
                single += isolated
                if z >= width - a[i]:
                    discarded += isolated
        assert finite - 2 * single == cross - 2 * discarded
        assert (discarded != 0) == (width == 3)
        assert (cross > 0) == (width < 6)

    # Independent exact check of the transformed radial product. For the
    # unit top-hat Mayer bond, L(s)=1/3 - s/2 + s³/6 on [0,1].
    s = sp.symbols("s")
    missing = lambda s: sp.Rational(1, 3) - s/2 + s**3/6
    for d in (sp.Rational(1), sp.Rational(3,2), sp.Rational(2)):
        value = sp.integrate(missing(s) * missing(d-s), (s, d-1, 1))
        assert (value > 0) == (d < 2)
        if d == sp.Rational(3,2):
            assert value == sp.Rational(47, 215040)


def triangle_clipping():
    # With a uniformly oriented triangle, the absolute normal projection of a side
    # of length r is uniform on [0,r]. A pair can clip only above distance d.
    d, w, t = sp.symbols("d w t", positive=True)
    assert sp.cancel(sp.integrate((t-d)/(d+w), (t,d,d+w)) - w**2/(2*(d+w))) == 0
    k = sp.symbols("k", positive=True)
    assert sp.integrate(t**2*sp.exp(-2*k*t),(t,0,sp.oo)) == 2/(2*k)**3
    assert sp.integrate(t**2*sp.exp(-3*k*t/2),(t,0,sp.oo)) == 2/(3*k/2)**3
    m, u = sp.symbols("m u", nonnegative=True)
    assert sp.expand(3*m**2/2-u*m - m*(3*m/2-u)) == 0
    tail, bulk = sp.symbols("L b", nonnegative=True)
    cutoff_correction = (-2*(3*m**2/2-u*m)).subs({m: 2*sp.pi*tail, u: 2*sp.pi*bulk})
    assert sp.expand(8*bulk*tail - cutoff_correction/sp.pi**2) == 12*tail**2
    x = sp.symbols("x", nonnegative=True)
    assert sp.expand((1-x)*sp.exp(x)-(sp.exp(x)-x*sp.exp(x))) == 0
    r, t, s, w, v = sp.symbols("r t s w v")
    reflected = (r-t)*(w+v)/2-(s-t)*w-(r-s)*v
    assert sp.expand(reflected-((r+t)/2-s)*(w-v)) == 0
    r, q, d, s = sp.symbols("r q d s", positive=True)
    radial_factor = (4*sp.pi*r**2)*((r-d)**2/(2*r))*(2*sp.pi*q*s/r)/(2*sp.pi**2)
    assert sp.cancel(radial_factor - 2*(r-d)**2*q*s) == 0
    slope_factor = (4*sp.pi*r**2)*((r-d)/r)*(2*sp.pi*q*s/r)/(2*sp.pi**2)
    assert sp.cancel(slope_factor - 4*(r-d)*q*s) == 0
    assert sp.simplify(sp.diff(sp.sqrt(r**2+q**2-2*r*q*t), t)) == -r*q/sp.sqrt(r**2+q**2-2*r*q*t)


def width_derivative():
    d, k, y, r = sp.symbols("d k y r", positive=True)
    assert sp.integrate((d+y)*y*sp.exp(-2*k*y), (y, 0, sp.oo)) == d/(2*k)**2 + 2/(2*k)**3

    Y = sp.Function("Y")
    w = r*(sp.exp(Y(r)/r)-1)
    assert sp.expand(sp.diff(w, r)-sp.exp(Y(r)/r)*sp.diff(Y(r), r)) == (
        sp.exp(Y(r)/r)-1-Y(r)*sp.exp(Y(r)/r)/r)
    t, R = sp.symbols("t R", real=True)
    exponential = sp.exp(-k*r)
    mass = sp.integrate(exponential, (r, t, R))
    moment = sp.integrate((r-t)*exponential, (r, t, R))
    assert sp.simplify(mass-k*moment-(R-t)*sp.exp(-k*R)) == 0

    a, H, u = sp.symbols("a H u", real=True)
    m = lambda z: (R-z)**3
    chain = (3*sp.integrate(m(r)*m(H-r), (r, a, H-a)) -
             2*sp.integrate(3*m(r)**2/2-u*m(r), (r, H-a, R)))
    boundary = m(H-a)*(3*(m(a)+m(H-a))-2*u)
    interior = 3*sp.integrate(m(r)*(-3*(R-H+r)**2), (r, a, H-a))
    assert sp.expand(sp.diff(chain, H)-boundary-interior) == 0
    near, far = sp.symbols("near far", nonnegative=True)
    assert sp.expand(3*near*far + 2*(3*far**2/2-2*near*far) - far*(3*far-near)) == 0
    b, e, bulk = sp.symbols("b e bulk", real=True)
    f = lambda z: (R-z+b)**3
    g = lambda z: (R-z+e)**2
    mixed = (12*sp.integrate(f(r)*g(H-r), (r, a, H-a))
             + sp.integrate(8*bulk*g(r)-12*f(r)*g(r), (r, H-a, R)))
    boundary = 12*f(H-a)*g(a) + (12*f(H-a)-8*bulk)*g(H-a)
    interior = -12*sp.integrate(f(r)*2*(R-H+r+e), (r, a, H-a))
    assert sp.expand(sp.diff(mixed, H)-boundary-interior) == 0
    for h in range(1, 6):
        for w,q in product(range(h+1), range(-3, 4)):
            assert h*min(0,q) <= w*q


def mixed_odds():
    x = sp.Symbol("x", positive=True)
    c0 = sp.Symbol("c0", positive=True)
    c1 = sp.Symbol("c1", nonnegative=True)
    c2 = sp.Symbol("c2", real=True)
    c3 = sp.Symbol("c3", negative=True)
    t = sp.Symbol("t", positive=True)
    p = c0*(1-x)**3 + c1*x*(1-x)**2 + c2*x**2*(1-x) + c3*x**3
    q = c3 + c2*t + c1*t**2 + c0*t**3
    assert sp.cancel(p - x**3*q.subs(t, (1-x)/x)) == 0
    assert sp.expand(sp.diff(q/t, t)) == -c3/t**2 + c1 + 2*c0*t
    assert sp.ask(sp.Q.positive(-c3/t**2 + c1 + 2*c0*t))
    assert p.subs(x, 0) == c0 and p.subs(x, 1) == c3 and sp.diff(q,t).subs(t, 0) == c2
    H = sp.Symbol("H")
    s = sp.Function("s")(H)
    coefficients = [sp.Function(f"c{j}")(H) for j in range(4)]
    along_root = sum(coefficient*s**(3-j) for j, coefficient in enumerate(coefficients))
    speed = sp.Symbol("speed")
    tangent = sp.diff(along_root, H).subs(sp.diff(s, H), speed).subs(s, 0)
    assert tangent == sp.diff(coefficients[3], H) + coefficients[2]*speed


def sampled_total(row, isolated):
    direct = cert.single.load_boxes([row["direct_per_label"]])[0]
    assert direct.lo < 0 < direct.hi
    total = cert.single.load_boxes(row["cubic"])
    chain = cert.single.load_boxes(row["chain"])
    expected = [2*iso + component + multiplicity*direct for iso,component,multiplicity in
                zip(cert.single.load_boxes(isolated), chain, (1, 3, 3, 1), strict=True)]
    assert cert.single.archive_boxes(expected) == row["cubic"]
    return total


def archive():
    data = json.loads(cert.ARCHIVE.read_text())
    assert data["sha256"] == cert.manifest()
    delta = Q(data["plane_offset"])
    start, tail, end = (Q(data[key]) for key in ("pair_only_from", "monotone_from", "separated_from"))
    assert Q(".00875772") < delta < Q(".00875774")
    assert start == cert.CUT + 2 * delta
    assert tail == cert.PURE_WIDTH_START and Q(data["positive_radius"]) == cert.POSITIVE_RADIUS
    assert end == 2 * (cert.CUT + delta)
    for row in data["positivity"]:
        assert Q(row["shell_factor_at_cut"][0]) > 0
        assert Q(row["missing_at_zero"][0]) > Q(row["negative_offset_lower"]) > 0
        assert Q(row["head_log_derivative_upper"]) < cert.HEAD_SLOPE_CAP < 2/cert.POSITIVE_RADIUS
        assert Q(row["slope_factor_at_far_join"][0]) > 0
        assert Q(row["negative_head_log_derivative_upper"]) < cert.NEAR_WALL_SLOPE_CAP < cert.TAIL_DECAY_RATE
        assert cert.HEAD_SLOPE_CAP < cert.NEAR_WALL_SLOPE_CAP
        assert Q(row["decay_factor_at_early_join"][0]) > 0
        wall, cap, bulk = (Q(row[key]) for key in
                           ("wall_missing_upper", "boundary_tail_upper", "boundary_bulk_lower"))
        assert Q(row["boundary_margin"]) == 2*bulk - 3*(wall+cap) > 0
    previous = None
    for i, row in enumerate(data["rows"]):
        width = Q(row["width"])
        values = cert.single.load_boxes(row["coefficients"])
        assert cert.single.archive_boxes([cert.single.evaluate(values, Q(1,2))])[0] == row["equimolar"]
        lo, hi = map(Q, row["equimolar"])
        assert 0 <= lo <= hi
        if width < end:
            assert lo > 0
        else:
            assert width == end and lo == hi == 0
        if i >= 3:
            assert hi < previous
        previous = lo
    assert Q(data["rows"][0]["width"]) == start
    assert Q(data["rows"][-1]["width"]) == end
    narrow = data["narrow"]
    rate, bulk = Q(narrow["slow_rate_lower"]), Q(narrow["bulk_lower"])
    assert rate > Q("2.9") and bulk > Q(".26")
    left = cert.NARROW_START
    assert left - 2*delta > 2 * cert.POSITIVE_RADIUS
    for row in narrow["rows"]:
        a,b = map(Q, row["width"])
        assert a == left and 0 < b-a <= cert.NARROW_STEP
        assert 3*Q(row["truncated_missing_upper"]) < 2*bulk
        f,g = map(Q, row["amplitude"])
        direct = 16*cert.POSITIVE_RADIUS**3*cert.CUT*f*g/(2*rate)**3
        assert direct == Q(row["direct_negative_upper"])
        assert Q(row["cross_lower"]) - direct == Q(row["lower"]) > Q(".000048")
        d = a - 2*delta
        direct_rise = 16*cert.POSITIVE_RADIUS**3*f*g*(d/(2*rate)**2 + 2/(2*rate)**3)
        assert direct_rise == Q(row["direct_rise_upper"])
        assert Q(row["chain_fall_lower"]) - direct_rise == Q(row["fall_lower"]) > Q(".000148")
        left = b
    assert left == start
    wide = data["wide_crossover"]
    isolated = json.loads(cert.single.ARCHIVE.read_text())["total"]
    caps = tuple(map(Q, wide["overlap_upper"]))
    assert caps == tuple(Q(box[1]) for box in data["rows"][0]["coefficients"])
    brackets = ((94267, 95169), (-312939, -309284), (-1437314, -1432397), (-1152783, -1150656))
    bracket = tuple(tuple(Q(v, 10**6) for v in pair) for pair in brackets)
    for v, cap, original, (a,b) in zip(wide["cubic"], caps, isolated, bracket, strict=True):
        lo, hi = map(Q, v)
        s, t = map(Q, original)
        assert a < lo == 2*s <= 2*t + cap <= hi < b
        assert cap > 0
    lo, hi = map(Q, wide["zero_bracket"])
    assert lo == Q(".140") and hi == Q(".142")
    for x, j, sign in ((lo, 0, 1), (hi, 1, -1)):
        odds = x/(1-x)
        assert sign*sum(pair[j]*odds**i for i,pair in enumerate(bracket)) > 0
    narrow_cross = data["narrow_crossover"]
    direct = Q(narrow_cross["positive_direct_upper_per_label"])
    upper = tuple(map(Q, narrow_cross["cubic_upper"]))
    assert 0 < direct < Q(".12")
    assert upper == tuple(2*Q(iso[1]) + Q(extra) + count*direct
                          for iso, extra, count in
                          zip(isolated, narrow_cross["chain_upper"], (1, 3, 3, 1), strict=True))
    rounded_caps = tuple(map(Q, (".319", ".529", "-.324", "-.638")))
    assert all(bound <= cap for bound, cap in zip(upper, rounded_caps, strict=True))
    assert rounded_caps[2] < 0 and rounded_caps[3] < 0 and sum(rounded_caps) < 0
    lo, hi = map(Q, narrow_cross["zero_bracket"])
    assert lo == Q(7, 50) and hi == Q(1, 2)
    odds = lo/(1-lo)
    assert Q(isolated[0][0]) > 0
    assert sum(Q(box[0])*odds**i for i,box in enumerate(isolated)) > 0
    t, c0 = sp.symbols("t c0", positive=True)
    c1 = sp.Symbol("c1", real=True)
    c2, c3 = sp.symbols("c2 c3", nonpositive=True)
    p = c0 + c1*t + c2*t**2 + c3*t**3
    assert sp.expand(sp.diff(p/t, t)) == -c0/t**2 + c2 + 2*c3*t
    assert sp.ask(sp.Q.negative(-c0/t**2 + c2 + 2*c3*t))
    previous_low = Q(".5")
    for row, (width, lo, hi) in zip(data["sampled_crossovers"], cert.SAMPLE_BRACKETS, strict=True):
        assert Q(row["width"]) == width and tuple(map(Q, row["zero_bracket"])) == (lo, hi)
        assert lo < hi <= previous_low
        previous_low = lo
        total = sampled_total(row, isolated)
        assert cert.single.evaluate(total, lo).lo > 0 > cert.single.evaluate(total, hi).hi
    pure = data["pure_co2_onset"]
    left, left_wall = cert.PURE_WIDTH_START, Q(pure["left_wall_lower"])
    assert Q(pure["left_moment_lower"]) > 0 and left_wall > 0
    for row in pure["monotonicity"]:
        lo, hi = map(Q, row["width"])
        assert lo == left and hi-lo == cert.DIRECT_STEP
        assert 3*Q(row["opposite_wall_upper"]) < left_wall
        chain_fall, direct_rise, fall = (Q(row[key]) for key in
                                         ("chain_fall_lower", "direct_rise_upper", "fall_lower"))
        assert chain_fall - direct_rise == fall > Q(".59")
        left = hi
    assert left == cert.NARROW_START
    for row, (width, direction) in zip(pure["signs"], zip(cert.PURE_WIDTH_BRACKET, (1, -1)), strict=True):
        assert Q(row["width"]) == width
        pure_iso, chain, triangle = cert.single.load_boxes([isolated[-1], row["chain"], row["direct"]])
        expected = 2*pure_iso + chain + triangle
        assert cert.single.archive_boxes([expected])[0] == row["cubic"]
        assert (expected.lo > 0 if direction == 1 else expected.hi < 0)
    mixed = data["mixed_onset"]
    left = cert.PURE_WIDTH_START
    fall_floor = tuple(map(Q, (".14", ".65", ".99", ".49")))
    for row in mixed["monotonicity"]:
        a, b = map(Q, row["width"])
        assert a == left and b-a == cert.DIRECT_STEP
        cap = Q(row["direct_rise_per_label"])
        assert all(Q(lower)-count*cap > floor
                   for lower, count, floor in zip(row["chain_fall_lower"], (1, 3, 3, 1), fall_floor, strict=True))
        left = b
    assert left == cert.NARROW_START
    assert all(Q(box[0]) > 0 for box in data["sampled_crossovers"][0]["cubic"][:2])
    anchor = mixed["c2_anchor"]
    assert Q(anchor["width"]) == cert.PURE_WIDTH_BRACKET[1]
    assert sampled_total(anchor, isolated)[2].lo > 0
    for row, (fraction, lower, upper) in zip(mixed["width_roots"], cert.WIDTH_ROOT_BRACKETS, strict=True):
        assert Q(row["fraction"]) == fraction
        for point, width, sign in ((row["lower"], lower, 1), (row["upper"], upper, -1)):
            assert Q(point["width"]) == width
            value = cert.single.evaluate(sampled_total(point, isolated), fraction)
            assert (value.lo > 0 if sign == 1 else value.hi < 0)


if __name__ == "__main__":
    geometry()
    chain()
    triangle_clipping()
    width_derivative()
    mixed_odds()
    archive()
    print("PASS")
