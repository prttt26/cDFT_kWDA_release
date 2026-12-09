#!/usr/bin/env python3
"""Interval benchmark for two uniformly weighted spherical hard-core pockets."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exact-msa-implicit"))
from dyadic_interval import Interval, ONE, UNIT, ZERO, exp


# Exact binary64 constants recorded from the pinned bn_nonlinear and bn_mix
# pair inputs. Each row is contact, the two amplitudes, and the two rates.
PAIR_INPUTS = {
    "pure": (
        "0x1.8000000000000p+0",
        (("0x1.edd2209eb105ap-1", "0x1.34c7edcfbb351p+1", "-0x1.c92eb571fcaf8p+1",
          "0x1.7b5a858793dd9p+1", "0x1.c088ce703afb8p+3"),),
    ),
    "binary": (
        "0x1.0ed51a4e34ec4p+1",
        (
            ("0x1.e90d2cb946882p-1", "0x1.3d6ca0af99ca7p+1", "-0x1.0479532908c32p+2",
             "0x1.7b5a858793dd9p+1", "0x1.c088ce703afb8p+3"),
            ("0x1.ed89116126609p-1", "0x1.8ab2c3de1f166p+1", "-0x1.2e7f6534726f4p+2",
             "0x1.7a56db6c15998p+1", "0x1.bf55c9c8a6232p+3"),
            ("0x1.f204f60906390p-1", "0x1.ead40de837a7dp+1", "-0x1.5f760adc03964p+2",
             "0x1.795493d7e69bcp+1", "0x1.be24684fb1b14p+3"),
        ),
    ),
}
CUTOFF = Fraction(5)


@dataclass(frozen=True)
class PairPotential:
    contact: Fraction
    strengths: tuple
    rates: tuple

    def boltzmann_jet(self, r):
        core = Interval.exact(self.contact)
        rr = 1/r
        terms = tuple(a*exp(-z*(r-core)) for a, z in zip(self.strengths, self.rates))
        factor = exp(sum(terms)*rr)
        first = -rr*sum(t*(z+rr) for t, z in zip(terms, self.rates))
        second = rr*sum(t*(z*z+2*z*rr+2*rr*rr) for t, z in zip(terms, self.rates))
        return factor, factor*first, factor*(first*first+second)


def load_pairs(fluid):
    raw_temperature, rows = PAIR_INPUTS[fluid]
    temperature = Fraction(float.fromhex(raw_temperature))
    pairs = []
    for row in rows:
        contact, k1, k2, z1, z2 = (Fraction(float.fromhex(number)) for number in row)
        strengths = tuple(Interval.exact(k/temperature) for k in (k1, k2))
        pairs.append(PairPotential(contact, strengths, tuple(map(Interval.exact, (z1, z2)))))
    if fluid == "pure":
        return ((pairs[0],),)
    a, b, c = pairs
    return ((a, b), (b, c))


def moments(left, right, center, width_ratio, *, single_ball=False):
    """Integrate p(x), (x-center)p(x), and (x-center)^2 p(x) exactly."""
    sign = -1 if right <= 0 else 1
    if single_ball:
        radial = (Fraction(3, 4), 0, -Fraction(3, 4))
    else:
        radial = (Fraction(6, 5), 0, -6, 6*sign, 0, -Fraction(6, 5)*sign)
    density = tuple(a+width_ratio*b for a, b in zip((*radial, 0), (0, *radial)))
    raw = [sum(c*(right**(i+j+1)-left**(i+j+1))/(i+j+1) for i, c in enumerate(density))
           for j in range(3)]
    mass, first, second = raw
    return mass, first-center*mass, second-2*center*first+center**2*mass


def distance_weight(pair, width, distance, tolerance, *, single_ball):
    assert Fraction(0) < width < distance
    if distance+width <= pair.contact:
        return ZERO, 0
    if distance-width >= CUTOFF:
        return ONE, 0
    breaks = {Fraction(-1), Fraction(0), Fraction(1)}
    for r in (pair.contact, CUTOFF):
        x = (r-distance)/width
        if -1 < x < 1:
            breaks.add(x)
    cuts = sorted(breaks)
    queue = list(zip(cuts, cuts[1:]))
    total, panels = ZERO, 0
    while queue:
        left, right = queue.pop()
        center = (left+right)/2
        mass, skew, variance = moments(left, right, center, width/distance, single_ball=single_ball)
        assert mass >= 0 and variance >= 0
        r_center = distance+width*center
        if r_center <= pair.contact:
            part = ZERO
        elif r_center >= CUTOFF:
            part = Interval.exact(mass)
        else:
            value, first, _ = pair.boltzmann_jet(Interval.exact(r_center))
            rbox = Interval.bounds(distance+width*left, distance+width*right)
            _, _, curvature = pair.boltzmann_jet(rbox)
            error = Fraction(curvature.abs_upper(), UNIT)*width**2*variance/2
            if error > tolerance*mass:
                queue.extend(((left, center), (center, right)))
                continue
            part = Interval.exact(mass)*value+Interval.exact(width*skew)*first+Interval.bounds(-error, error)
        total += part
        panels += 1
    assert Fraction(total.hi-total.lo, UNIT) <= 3*tolerance
    return total, panels


def pocket_weight(pair, radius, distance, tolerance):
    return distance_weight(pair, 2*radius, distance, tolerance, single_ball=False)


def point_ball_weight(pair, radius, distance, tolerance):
    return distance_weight(pair, radius, distance, tolerance, single_ball=True)


def occupancy_statistics(left, right, weights):
    if all(q == ONE for row in weights for q in row):
        ga, gb = 1+sum(left), 1+sum(right)
        return (ga*gb, tuple(ai/ga for ai in left), tuple(bj/gb for bj in right),
                tuple(tuple(ZERO for _ in right) for _ in left), ZERO)
    pair_activities = [[ai*bj*q for bj, q in zip(right, row)] for ai, row in zip(left, weights)]
    double_weight = sum(map(sum, pair_activities))
    grand = 1+sum(left)+sum(right)+double_weight
    a = tuple((ai+sum(row))/grand for ai, row in zip(left, pair_activities))
    b = tuple((bi+sum(col))/grand for bi, col in zip(right, zip(*pair_activities)))
    covariance = tuple(tuple(weight/grand-nai*nbj for weight, nbj in zip(row, b))
                       for row, nai in zip(pair_activities, a))
    total_covariance = (double_weight-sum(left)*sum(right))/(grand*grand)
    return grand, a, b, covariance, total_covariance


def full_covariance(a, b, cross):
    def within(values, i):
        return [(values[i] if i == j else ZERO)-values[i]*values[j] for j in range(len(values))]

    upper = [within(a, i)+list(row) for i, row in enumerate(cross)]
    lower = [list(col)+within(b, j) for j, col in enumerate(zip(*cross))]
    return upper+lower


def decimal_bounds(value, places=12):
    scale = 10**places

    def fixed(integer):
        head, tail = divmod(abs(integer), scale)
        return f"{'-' if integer < 0 else ''}{head}.{tail:0{places}d}"

    return fixed(value.lo*scale//UNIT), fixed(-(-value.hi*scale//UNIT))


def evaluate(fluid, radius, distance, tolerance, acts_a, acts_b):
    pairs = load_pairs(fluid)
    assert 2*radius < min(pair.contact for row in pairs for pair in row)
    assert len(pairs) == len(acts_a) == len(acts_b)
    computed = {(i, j): pocket_weight(pairs[i][j], radius, distance, tolerance)
                for i, j in product(range(len(pairs)), repeat=2) if i <= j}
    weights = [[computed[min(i, j), max(i, j)][0] for j in range(len(pairs))] for i in range(len(pairs))]
    a, b = tuple(map(Interval.exact, acts_a)), tuple(map(Interval.exact, acts_b))
    grand, mean_a, mean_b, cov, cov_total = occupancy_statistics(a, b, weights)
    if distance+2*radius <= min(pair.contact for row in pairs for pair in row):
        assert all(q == ZERO for row in weights for q in row)
    elif distance-2*radius >= CUTOFF:
        assert all(q == ONE for row in weights for q in row)
        assert cov_total == ZERO
    return dict(separation=str(distance), grand_partition=decimal_bounds(grand),
                boltzmann_integrals=[[decimal_bounds(v) for v in row] for row in weights],
                occupancy_a=[decimal_bounds(v) for v in mean_a], occupancy_b=[decimal_bounds(v) for v in mean_b],
                occupancy_covariance=[[decimal_bounds(v) for v in row] for row in full_covariance(mean_a, mean_b, cov)],
                total_cross_covariance=decimal_bounds(cov_total), panels=sum(n for _, n in computed.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fluid", choices=PAIR_INPUTS, default="binary")
    parser.add_argument("--radius", type=Fraction, default=Fraction("0.06"))
    parser.add_argument("--separation", type=Fraction, action="append")
    parser.add_argument("--tolerance", type=Fraction, default=Fraction("1e-8"))
    parser.add_argument("--activity-a", type=Fraction, nargs="+")
    parser.add_argument("--activity-b", type=Fraction, nargs="+")
    args = parser.parse_args()
    distances = args.separation or tuple(map(Fraction, ("0.8", "1", "1.15", "1.4", "5", "5.2")))
    a = args.activity_a or ((2, 1) if args.fluid == "binary" else (3,))
    b = args.activity_b or ((1, 2) if args.fluid == "binary" else (3,))
    pairs = load_pairs(args.fluid)
    if not 0 < args.radius < min(distances)/2 or not 0 < args.tolerance:
        parser.error("require positive tolerance and distinct pockets with center separation above twice the radius")
    if 2*args.radius >= min(pair.contact for row in pairs for pair in row):
        parser.error("the pocket diameter must be smaller than every hard-core contact distance")
    if len(a) != len(pairs) or len(b) != len(a) or any(x <= 0 for x in (*a, *b)):
        parser.error("provide one positive activity per species in each pocket")
    results = [evaluate(args.fluid, args.radius, d, args.tolerance, a, b) for d in distances]
    print(json.dumps(dict(fluid=args.fluid, radius=str(args.radius), activity_a=list(map(str, a)),
                          activity_b=list(map(str, b)), results=results), indent=2))


if __name__ == "__main__":
    main()
