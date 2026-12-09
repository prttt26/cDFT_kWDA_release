#!/usr/bin/env python3
"""Enclose the cubic overlap of the two walls of a hard slit."""

import argparse
from fractions import Fraction as Q
from functools import cache, partial
from hashlib import sha256
import json
from pathlib import Path

import certify_wall_adsorption_cubic as single
from dyadic_interval import exp


I, CUT, SPECIES, PAIRS = single.I, single.CUT, single.SPECIES, single.PAIR_INDICES
ARCHIVE = Path(__file__).with_name("data") / "wall_slit_overlap.json"
POSITIVE_RADIUS = Q("1.01")
HEAD_SLOPE_CAP = Q(6, 5)
NEAR_WALL_SLOPE_CAP = Q(5, 4)
TAIL_DECAY_RATE = Q(3, 2)
BOUNDS_STEP = Q(1, 16)
NARROW_START = Q(37, 16)
NARROW_STEP = Q(1, 16)
CROSSOVER_STEP = Q(1, 64)
DIRECT_STEP = Q(1, 64)
PURE_WIDTH_START = Q(3, 2)
PURE_WIDTH_BRACKET = (Q(25, 16), Q("1.584"))
SAMPLE_BRACKETS = (
    (NARROW_START, Q(".2884"), Q(".2909")),
    (Q(5, 2), Q(".2342"), Q(".2362")),
    (Q(3), Q(".1674"), Q(".1690")),
    (Q(4), Q(".1420"), Q(".1436")),
    (Q(5), Q(".1401"), Q(".1416")),
)
WIDTH_ROOT_BRACKETS = (
    (Q(3, 4), Q(109, 64), Q(111, 64)),
    (Q(1, 2), Q(31, 16), Q(125, 64)),
)


def manifest():
    root = Path(__file__).resolve().parents[1]
    paths = (Path(__file__).resolve(), Path(single.__file__).resolve(), single.ARCHIVE.resolve())
    return {**single.manifest(), **{
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in paths
    }}


def positive_shell(pair):
    """The slow positive plus fast negative amplitude increases after factoring out the slow exponential."""
    slow, fast = pair.strengths
    slow_rate, fast_rate = pair.rates
    assert pair.contact < POSITIVE_RADIUS < CUT
    assert slow.lo > 0 > fast.hi and fast_rate.lo > slow_rate.hi > 0
    value = slow + fast * exp(-(fast_rate - slow_rate) * I.exact(POSITIVE_RADIUS - pair.contact))
    assert value.lo > 0
    return value


def tail_bounds(pair, projection, lower):
    """Bounds on |L|, |L'|, |L''| for s in [lower, CUT]."""
    if lower < POSITIVE_RADIUS:
        return projection.bounds
    one, _ = projection.moments[lower]
    slow = pair.strengths[0] * exp(-pair.rates[0] * I.exact(lower - pair.contact))
    shell = exp(slow / I.exact(lower)) - 1
    return tuple(single.endpoints(box)[1] for box in (projection.missing(lower), one, I.exact(CUT) * shell))


def bound_location(endpoint, lower):
    return max(lower, (endpoint // BOUNDS_STEP) * BOUNDS_STEP)


def overlap(first, second, panels, distance, lower, bounds_first, bounds_second):
    """Integrate L_first(s) L_second(distance-s) for lower <= s <= CUT."""
    total = I.exact(0)
    for s, width in panels:
        f, df, ddf = bounds_first(bound_location(s - width / 2, lower))
        g, dg, ddg = bounds_second(bound_location(distance - s - width / 2, lower))
        curvature = ddf * g + 2 * df * dg + f * ddg
        total += single.midpoint(first.missing(s) * second.missing(distance - s), width, curvature)
    return total


def narrow_panels(width_lo, delta):
    first = -(-(delta + POSITIVE_RADIUS) // NARROW_STEP)
    last = (width_lo - delta - POSITIVE_RADIUS) // NARROW_STEP
    return range(first, last)


def exponential_amplitude(pairs, lower):
    """Bound f(r) by a constant times the slow exponential from lower onwards."""
    assert lower >= POSITIVE_RADIUS
    return max(single.endpoints(slow * exp(slow))[1] for pair in pairs
               for slow in (pair.strengths[0] * exp(-pair.rates[0] * I.exact(lower - pair.contact))
                            / I.exact(lower),))


def narrow_bounds(slabs, projections, pairs, delta):
    """Bound the cubic interaction and its fall with width before direct decoupling."""
    rate = min(single.endpoints(pair.rates[0])[0] for pair in pairs)

    @cache
    def tail_lower(s):
        return (min(single.endpoints(p.missing(s))[0] for p in projections),
                min(single.endpoints(p.moments[s][0])[0] for p in projections))

    rows = []
    minimum_bulk = min(single.endpoints(p.bulk)[0] for p in projections)
    for left, right in slabs:
        distance = left - 2 * delta
        largest_missing = max(single.endpoints(p.missing(distance))[1] for p in projections)
        assert 3 * largest_missing < 2 * minimum_bulk
        factors = (exponential_amplitude(pairs, distance),
                   exponential_amplitude(pairs, distance - POSITIVE_RADIUS))
        negative = (8 * POSITIVE_RADIUS**3 * CUT * factors[0] * factors[1] * 2 / (2 * rate)**3)
        cross = fall = Q(0)
        for z in narrow_panels(left, delta):
            f, fw = tail_lower((z+1) * NARROW_STEP)
            g, gw = tail_lower(right - z * NARROW_STEP)
            assert min(f, fw, g, gw) > 0
            cross += 12 * NARROW_STEP * f * g
            fall += 6 * NARROW_STEP * (fw * g + f * gw)
        surviving = cross - negative
        # The orientation probability is (r-d)/r. Keep the other r from
        # the pair radial measure inside the exponential integral.
        direct_rise = 16 * POSITIVE_RADIUS**3 * factors[0] * factors[1] * (
            distance / (2 * rate)**2 + 2 / (2 * rate)**3)
        fall_lower = fall - direct_rise
        assert surviving > 0 and fall_lower > 0
        rows.append(dict(width=list(map(str, (left, right))), cross_lower=str(cross),
                         amplitude=list(map(str, factors)), direct_negative_upper=str(negative),
                         truncated_missing_upper=str(largest_missing), lower=str(surviving),
                         chain_fall_lower=str(fall), direct_rise_upper=str(direct_rise),
                         fall_lower=str(fall_lower)))
    print("narrow slit minimum certified gain", float(min(Q(row["lower"]) for row in rows)), flush=True)
    print("narrow slit minimum certified fall", float(min(Q(row["fall_lower"]) for row in rows)), flush=True)
    return dict(slow_rate_lower=str(rate), bulk_lower=str(minimum_bulk), rows=rows)


def wide_crossover(onset):
    # Every overlap decreases from the width where the direct term decouples.
    envelope = [Q(box[1]) for box in onset]
    isolated = [2 * v for v in single.load_boxes(json.loads(single.ARCHIVE.read_text())["total"])]
    bounds = [I(value.lo, (value + I.exact(cap)).hi) for value, cap in zip(isolated, envelope, strict=True)]
    lo, hi = Q(".140"), Q(".142")
    assert bounds[0].lo > 0 and all(box.hi < 0 for box in bounds[1:])
    assert single.evaluate(bounds, lo).lo > 0 > single.evaluate(bounds, hi).hi
    return dict(overlap_upper=list(map(str, envelope)), cubic=single.archive_boxes(bounds),
                zero_bracket=list(map(str, (lo, hi))))


def narrow_crossover(pairs, projections, grid, delta):
    distance = NARROW_START - 2 * delta
    head = [x for x in grid if x <= POSITIVE_RADIUS]
    margin = max(b-a for a, b in zip(head, head[1:])) / 2
    head_caps = [max(single.endpoints(p.missing(x))[1] for x in head) + margin*p.mass_one
                 for p in projections]

    @cache
    def upper(key, s):
        if s < POSITIVE_RADIUS:
            return head_caps[key]
        return single.endpoints(projections[key].missing(s))[1]

    # Positive triangle clipping requires both other bonds to be positive.
    # At least one of those bonds has radius >= r/2 at a clipping radius r.
    rate = min(single.endpoints(pair.rates[0])[0] for pair in pairs)
    mass = max(p.mass_two for p in projections)
    edge, partner = (exponential_amplitude(pairs, d) for d in (distance, distance/2))
    direct = 24 * CUT * mass * edge * partner * 2 / (3*rate/2)**3
    tail_grid = [distance, *(s for s in grid if s > distance)]
    tails = [sum((b-a) * upper(k, a) for a,b in zip(tail_grid,tail_grid[1:])) for k in range(3)]
    chain = [Q(0)] * 4
    for i in SPECIES:
        for j in SPECIES:
            bulk = single.endpoints(projections[i+j].bulk)[1]
            for k in SPECIES:
                overlap_cap = sum((b-a) * upper(i+j, a) * upper(i+k, distance-b)
                                  for a,b in zip(grid,grid[1:]))
                # Subtracting two discarded tails gives 2*u*m after
                # dropping the square. Both fields carry a factor 2π.
                chain[i+j+k] += 12*overlap_cap + 8*bulk*tails[i+k]
    isolated = [Q(row[1]) for row in json.loads(single.ARCHIVE.read_text())["total"]]
    upper_cubic = [2*iso + extra + count*direct for iso,extra,count in
                   zip(isolated,chain,(1,3,3,1),strict=True)]
    assert upper_cubic[2] < 0 and upper_cubic[3] < 0 and sum(upper_cubic) < 0
    return dict(chain_upper=list(map(str,chain)), positive_direct_upper_per_label=str(direct),
                cubic_upper=list(map(str,upper_cubic)), zero_bracket=["7/50", "1/2"])


def direct_clipping_grid(pairs):
    """Bound the signed clipping groups using the radial triangle restriction."""
    cells = CUT // DIRECT_STEP
    positive = []
    negative = []
    for cell in range(cells):
        a, b = cell * DIRECT_STEP, (cell + 1) * DIRECT_STEP
        lo = hi = Q(0)
        for pair in pairs:
            if a < pair.contact:
                lo = min(lo, -1)
            if pair.contact < b:
                f, _, _ = single.sign.excess(pair, I.bounds(max(a, pair.contact), b))
                bounds = single.endpoints(f)
                lo, hi = min(lo, bounds[0]), max(hi, bounds[1])
        positive.append(hi)
        negative.append(-lo)
    moments = [single.sign.moment(i * DIRECT_STEP, (i + 1) * DIRECT_STEP, 1)
               for i in range(cells)]
    positive_mass = [bound * mass for bound, mass in zip(positive, moments, strict=True)]
    negative_mass = [bound * mass for bound, mass in zip(negative, moments, strict=True)]
    positive_suffix = [Q(0)] * (cells + 1)
    negative_suffix = [Q(0)] * (cells + 1)
    for j in reversed(range(cells)):
        positive_suffix[j] = positive_suffix[j+1] + positive_mass[j]
        negative_suffix[j] = negative_suffix[j+1] + negative_mass[j]

    # If r, q, s lie in cells i, j, k and q+s >= r, then j+k+2 >= i.
    same_sign = [sum(p_mass * positive_suffix[max(i-j-2, 0)] + n_mass * negative_suffix[max(i-j-2, 0)]
                     for j, (p_mass, n_mass) in enumerate(zip(positive_mass, negative_mass, strict=True)))
                 for i in range(cells)]
    one_negative = [sum(mass * positive_suffix[max(i-j-2, 0)] for j, mass in enumerate(negative_mass))
                    for i in range(cells)]
    return positive, same_sign, one_negative


def direct_clipping_envelope(grid, d):
    """Bound the direct correction and its possible rise per unit width."""
    assert d > POSITIVE_RADIUS
    positive, same_sign, one_negative = grid
    negative_cap = positive_cap = rise_cap = Q(0)
    for i in range(d // DIRECT_STEP, len(positive)):
        a, b = max(d, i * DIRECT_STEP), (i + 1) * DIRECT_STEP
        square_moment = ((b-d)**3 - (a-d)**3) / 3
        linear_moment = ((b-d)**2 - (a-d)**2) / 2
        positive_cap += 6 * square_moment * positive[i] * same_sign[i]
        negative_cap += 12 * square_moment * positive[i] * one_negative[i]
        rise_cap += 24 * linear_moment * positive[i] * one_negative[i]
    return I.bounds(-negative_cap, positive_cap), rise_cap


def sampled_chain(width, panels, projections, planes):
    """Integrate the finite chain correction in its four composition coefficients."""
    result = [I.exact(0) for _ in range(4)]
    for i, (slit, discarded) in enumerate(panels):
        for j, a_j in enumerate(planes):
            f = projections[i+j]
            f0, f1, f2 = f.bounds
            for k, a_k in enumerate(planes):
                g = projections[i+k]
                g0, g1, g2 = g.bounds
                curvature = f2*g0 + 2*f1*g1 + f0*g2
                cross = sum((single.midpoint(f.missing(z-a_j)*g.missing(width-z-a_k), h, curvature)
                             for z,h in slit), I.exact(0))
                product = sum((single.midpoint(f.missing(z-a_j)*g.missing(z-a_k), h, curvature)
                               for z,h in discarded), I.exact(0))
                tail = sum((single.midpoint(g.missing(z-a_k), h, g2) for z,h in discarded), I.exact(0))
                result[i+j+k] += 12*cross + 8*f.bulk*tail - 12*product
    return result


def sampled_cubic(width, grid, projections, panels, planes, isolated):
    triangle, _ = direct_clipping_envelope(grid, width - 2 * planes[1])
    chain = sampled_chain(width, panels, projections, planes)
    total = [2*iso + correction + count*triangle for iso, correction, count in
             zip(isolated, chain, (1, 3, 3, 1), strict=True)]
    return triangle, chain, total


def sampled_crossovers(grid, projections, grids, planes, isolated):
    rows = []
    for width, low, high in SAMPLE_BRACKETS:
        triangle, chain, total = sampled_cubic(width, grid, projections, grids[width], planes, isolated)
        assert single.evaluate(total, low).lo > 0 > single.evaluate(total, high).hi
        rows.append(dict(width=str(width), direct_per_label=single.archive_boxes([triangle])[0],
                         chain=single.archive_boxes(chain), cubic=single.archive_boxes(total),
                         zero_bracket=list(map(str, (low, high)))))
    return rows


def pure_co2_onset(pair, projections, slabs, grids, planes):
    """Enclose the width at which the pure-CO₂ cubic coefficient changes sign."""
    delta = planes[1]
    p = projections[-1]
    assert p.moments[Q(0)][0].lo > 0
    grid = direct_clipping_grid([pair])
    l0 = single.endpoints(p.missing(Q(0)))[0]
    rows = []
    for a, b in slabs:
        d0, d1 = a-2*delta, b-2*delta
        opposite_wall = single.endpoints(p.missing(d0))[1]
        assert 3 * opposite_wall < l0
        fall = Q(0)
        for j in range(d0 // DIRECT_STEP):
            lower, upper = j*DIRECT_STEP, (j+1)*DIRECT_STEP
            missing = single.endpoints(p.missing(upper))[0]
            mass = min(single.endpoints(p.moments[t][0])[0] for t in (d0-upper, d1-lower))
            assert missing > 0 and mass > 0
            fall += 12 * DIRECT_STEP * missing * mass
        _, rise = direct_clipping_envelope(grid, d0)
        assert fall > rise
        rows.append(dict(width=list(map(str, (a, b))), opposite_wall_upper=str(opposite_wall),
                         chain_fall_lower=str(fall), direct_rise_upper=str(rise), fall_lower=str(fall-rise)))

    isolated_pure = single.load_boxes(json.loads(single.ARCHIVE.read_text())["total"])[-1]
    signs = []
    for width in PURE_WIDTH_BRACKET:
        triangle, _ = direct_clipping_envelope(grid, width - 2 * delta)
        chain = sampled_chain(width, grids[width], projections, planes)[-1]
        coefficient = 2 * isolated_pure + chain + triangle
        signs.append(dict(width=str(width), direct=single.archive_boxes([triangle])[0],
                          chain=single.archive_boxes([chain])[0],
                          cubic=single.archive_boxes([coefficient])[0]))
    assert Q(signs[0]["cubic"][0]) > 0 > Q(signs[1]["cubic"][1])
    return dict(left_moment_lower=str(single.endpoints(p.moments[Q(0)][0])[0]),
                left_wall_lower=str(l0), monotonicity=rows, signs=signs)


def absolute_span(lo, hi):
    """Endpoints of the image of [lo, hi] under absolute value."""
    return (Q(0), max(-lo, hi)) if lo <= 0 <= hi else (min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))


def thin_mixture_grids(slabs, planes):
    queries = set()
    grids = {}
    for lo, hi in slabs:
        receivers = []
        for a_i in planes:
            edges = [a_i+j*DIRECT_STEP for j in range((lo-2*a_i)//DIRECT_STEP+1)]
            if edges[-1] < lo-a_i:
                edges.append(lo-a_i)
            fixed = tuple(zip(edges, edges[1:]))
            remainder = (lo-a_i, hi-a_i)
            receivers.append((fixed, remainder))
            for offset in planes:
                queries.add(abs((lo+hi)/2-a_i-offset))
                for z0, z1 in (*fixed, remainder):
                    queries.add(abs((z0+z1)/2-offset))
                    queries.update(absolute_span(lo-z1-offset, hi-z0-offset))
        grids[lo, hi] = receivers
    return grids, queries


def thin_mixture_derivatives(grid, projections, planes, width_grids):
    """Enclose the complete coefficient fall on the same slabs as the pure case."""
    @cache
    def field(key, lo, hi):
        projection = projections[key]
        error = projection.mass_one * (hi-lo)/2
        box = projection.missing((lo+hi)/2) + I.bounds(-error, error)
        return I(max(0, box.lo), box.hi)

    @cache
    def mass_lower(key, lo, hi):
        # On nonnegative offsets the mass increases and then decreases,
        # so its minimum on the image interval is at an endpoint.
        lower = min(projections[key].moments[s][0].lo for s in absolute_span(lo, hi))
        return I(lower, lower)

    rows = []
    for (lo, hi), receivers in width_grids.items():
        _, direct_rise = direct_clipping_envelope(grid, lo - 2 * planes[1])
        chain_fall = [Q(0)] * 4
        for i, (fixed, remainder) in enumerate(receivers):
            a_i = planes[i]
            for j, a_j in enumerate(planes):
                for k, a_k in enumerate(planes):
                    f_far = field(i+j, lo-a_i-a_j, hi-a_i-a_j)
                    g_far = field(i+k, lo-a_i-a_k, hi-a_i-a_k)
                    g_near = projections[i+k].missing(a_i-a_k)
                    boundary = 12*f_far*g_near + (12*f_far-8*projections[i+j].bulk)*g_far
                    integral_floor = I.exact(0)
                    for z0, z1 in fixed:
                        product = field(i+j, z0-a_j, z1-a_j)*mass_lower(i+k, lo-z1-a_k, hi-z0-a_k)
                        integral_floor += I.exact(z1-z0)*I(product.lo, product.lo)
                    z0, z1 = remainder
                    product = field(i+j, z0-a_j, z1-a_j)*mass_lower(i+k, lo-z1-a_k, hi-z0-a_k)
                    # The last interval has variable length between zero and hi-lo.
                    integral_floor += I.exact(hi-lo)*I(min(0, product.lo), min(0, product.lo))
                    chain_fall[i+j+k] += single.endpoints(12*integral_floor-boundary)[0]
        fall = [bound-count*direct_rise for bound, count in zip(chain_fall, (1, 3, 3, 1), strict=True)]
        assert min(fall) > 0
        rows.append(dict(width=list(map(str, (lo, hi))), chain_fall_lower=list(map(str, chain_fall)),
                         direct_rise_per_label=str(direct_rise)))
    return rows


def mixed_onset(grid, projections, grids, planes, isolated, narrow_samples, width_grids):
    def point(width):
        triangle, chain, total = sampled_cubic(width, grid, projections, grids[width], planes, isolated)
        return (dict(width=str(width), direct_per_label=single.archive_boxes([triangle])[0],
                     chain=single.archive_boxes(chain), cubic=single.archive_boxes(total)), total)

    # Positive c0 and c1 extend down to H=1.5 by the derivative bounds.
    assert all(Q(box[0]) > 0 for box in narrow_samples[0]["cubic"][:2])
    c2_anchor, at_upper_pure_width = point(PURE_WIDTH_BRACKET[1])
    assert at_upper_pure_width[2].lo > 0
    width_roots = []
    for fraction, lo, hi in WIDTH_ROOT_BRACKETS:
        lower, lower_total = point(lo)
        upper, upper_total = point(hi)
        assert single.evaluate(lower_total, fraction).lo > 0 > single.evaluate(upper_total, fraction).hi
        width_roots.append(dict(fraction=str(fraction), lower=lower, upper=upper))
    return dict(monotonicity=thin_mixture_derivatives(grid, projections, planes, width_grids),
                c2_anchor=c2_anchor, width_roots=width_roots)


def certify():
    matrix = single.sign.tail.load_pairs("binary")
    pairs = [matrix[i][j] for i, j in PAIRS]
    delta = (matrix[1][1].contact - matrix[0][0].contact) / 2
    planes = (Q(0), delta)
    assert 0 < delta < Q(1, 100)
    start, end = CUT + 2 * delta, 2 * (CUT + delta)
    widths = (start, Q(6), Q(7), Q(8), Q(9), Q(10), end)
    narrow_edges = [NARROW_START + k * NARROW_STEP for k in range((start - NARROW_START) // NARROW_STEP + 1)]
    narrow_edges.append(start)
    slabs = tuple(zip(narrow_edges, narrow_edges[1:]))
    thin_edges = [PURE_WIDTH_START + i*DIRECT_STEP
                  for i in range((NARROW_START-PURE_WIDTH_START) // DIRECT_STEP + 1)]
    assert thin_edges[-1] == NARROW_START
    thin_slabs = tuple(zip(thin_edges, thin_edges[1:]))
    queries = [set() for _ in PAIRS]
    quadratures = {}
    for width in widths:
        for j, k in PAIRS:
            if width >= 2 * CUT + planes[j] + planes[k]:
                continue
            distance = width - planes[j] - planes[k]
            lower = distance - CUT
            assert 0 <= lower < CUT
            panels = single.wall_panels(lower, CUT)
            quadratures[width, j, k] = (distance, lower, panels)
            for i in SPECIES:
                queries[i+j].add(lower)
                queries[i+k].add(lower)
                queries[i+j].update(s for s, _ in panels)
                queries[i+k].update(distance - s for s, _ in panels)
                queries[i+j].update(bound_location(s - w / 2, lower) for s, w in panels)
                queries[i+k].update(bound_location(distance - s - w / 2, lower) for s, w in panels)
    common_queries = {left - 2 * delta for left, _ in slabs} | {delta}
    width_grids, mixed_queries = thin_mixture_grids(thin_slabs, planes)
    common_queries.update(mixed_queries)
    for lo, hi in thin_slabs:
        d0, d1 = lo-2*delta, hi-2*delta
        common_queries.add(d0)
        for j in range(d0 // DIRECT_STEP):
            common_queries.update(((j+1)*DIRECT_STEP, d0-(j+1)*DIRECT_STEP, d1-j*DIRECT_STEP))
    sample_grids = {}
    sample_widths = {w for w, _, _ in SAMPLE_BRACKETS} | set(PURE_WIDTH_BRACKET)
    sample_widths.update(w for _, lo, hi in WIDTH_ROOT_BRACKETS for w in (lo, hi))
    for width in sorted(sample_widths):
        sample_grids[width] = tuple((single.wall_panels(a, width-a),
                                     single.wall_panels(width-a, CUT+delta)) for a in planes)
        for slit, discarded in sample_grids[width]:
            for a in planes:
                common_queries.update(min(CUT, abs(z-a)) for z, _ in (*slit, *discarded))
                common_queries.update(min(CUT, abs(width-z-a)) for z, _ in slit)
    crossover_grid = (-delta, *sorted({i * CROSSOVER_STEP for i in range(CUT // CROSSOVER_STEP + 1)}
                                    | {POSITIVE_RADIUS}))
    distance = NARROW_START - 2 * delta
    common_queries.update(abs(x) for x in crossover_grid)
    common_queries.update(distance - x for x in crossover_grid if POSITIVE_RADIUS <= distance - x <= CUT)
    for left, right in slabs:
        for z in narrow_panels(left, delta):
            common_queries.update(((z+1) * NARROW_STEP, right - z * NARROW_STEP))
    for query in queries:
        query.update(common_queries)
    projections = [single.prepare_projection(pair, queries[k]) for k, pair in enumerate(pairs)]

    @cache
    def bounds(key, lower):
        return tail_bounds(pairs[key], projections[key], lower)

    positivity = []
    for pair, projection in zip(pairs, projections, strict=True):
        minimum_left_offset = single.endpoints(projection.missing(Q(0)))[0] - delta * projection.mass_one
        assert minimum_left_offset > 0
        # In the increasing part, L'(s)/L(s) <= L'(0)/L(0) by concavity.
        head_ratio = single.endpoints(-projection.moments[Q(0)][0] / projection.missing(Q(0)))[1]
        negative_head_ratio = max(Q(0), single.endpoints(-projection.moments[Q(0)][0])[1]) / minimum_left_offset
        assert delta < pair.contact and negative_head_ratio < NEAR_WALL_SLOPE_CAP < TAIL_DECAY_RATE
        slow, fast = pair.strengths
        slow_rate, fast_rate = pair.rates
        join = CUT - POSITIVE_RADIUS
        factor = slow_rate * slow + fast_rate * fast * exp(
            -(fast_rate - slow_rate) * I.exact(join - pair.contact))
        assert factor.lo > 0 and head_ratio < HEAD_SLOPE_CAP < 2 / POSITIVE_RADIUS
        early_join = NARROW_START - 2 * delta - POSITIVE_RADIUS
        decay = I.exact(TAIL_DECAY_RATE)
        assert early_join > POSITIVE_RADIUS and slow_rate.lo > decay.hi
        decay_factor = (slow_rate - decay) * slow + (fast_rate - decay) * fast * exp(
            -(fast_rate - slow_rate) * I.exact(early_join - pair.contact))
        assert decay_factor.lo > 0
        at_wall = max(single.endpoints(projection.missing(offset))[1]
                      for offset in (-delta, Q(0), delta)) + delta * projection.mass_one / 2
        discarded = single.endpoints(projection.missing(NARROW_START - 2 * delta))[1]
        bulk = single.endpoints(projection.bulk)[0]
        boundary_margin = 2 * bulk - 3 * (at_wall + discarded)
        assert boundary_margin > 0
        positivity.append(dict(shell_factor_at_cut=single.archive_boxes([positive_shell(pair)])[0],
                               missing_at_zero=single.archive_boxes([projection.missing(Q(0))])[0],
                               negative_offset_lower=str(minimum_left_offset),
                               head_log_derivative_upper=str(head_ratio),
                               slope_factor_at_far_join=single.archive_boxes([factor])[0],
                               negative_head_log_derivative_upper=str(negative_head_ratio),
                               decay_factor_at_early_join=single.archive_boxes([decay_factor])[0],
                               wall_missing_upper=str(at_wall), boundary_tail_upper=str(discarded),
                               boundary_bulk_lower=str(bulk), boundary_margin=str(boundary_margin)))

    rows = []
    for width in widths:
        coefficients = [I.exact(0) for _ in range(4)]
        for j, k in PAIRS:
            if (width, j, k) not in quadratures:
                continue
            distance, lower, panels = quadratures[width, j, k]
            for i in SPECIES:
                first, second = projections[i+j], projections[i+k]
                product = overlap(first, second, panels, distance, lower,
                                  partial(bounds, i+j), partial(bounds, i+k))
                coefficients[i+j+k] += (12 if j == k else 24) * product
        value = single.evaluate(coefficients, Q(1, 2))
        assert value.lo >= 0, (width, single.archive_boxes(coefficients))
        rows.append(dict(width=str(width), coefficients=single.archive_boxes(coefficients),
                         equimolar=single.archive_boxes([value])[0]))
        print("wall slit", float(width), tuple(map(float, single.endpoints(value))), flush=True)
    grid = direct_clipping_grid(pairs)
    isolated = single.load_boxes(json.loads(single.ARCHIVE.read_text())["total"])
    narrow_samples = sampled_crossovers(grid, projections, sample_grids, planes, isolated)
    return dict(plane_offset=str(delta), positive_radius=str(POSITIVE_RADIUS),
                pair_only_from=str(start), monotone_from=str(PURE_WIDTH_START),
                separated_from=str(end), positivity=positivity, rows=rows,
                narrow=narrow_bounds(slabs, projections, pairs, delta),
                narrow_crossover=narrow_crossover(pairs, projections, crossover_grid, delta),
                sampled_crossovers=narrow_samples,
                pure_co2_onset=pure_co2_onset(pairs[-1], projections, thin_slabs, sample_grids, planes),
                mixed_onset=mixed_onset(grid, projections, sample_grids, planes, isolated,
                                        narrow_samples, width_grids),
                wide_crossover=wide_crossover(rows[0]["coefficients"]), sha256=manifest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(certify(), indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        assert rendered == ARCHIVE.read_text(), "wall slit overlap replay differs"
    print("PASS wall slit overlap")


if __name__ == "__main__":
    main()
