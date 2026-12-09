"""Check the clipping argument in reports/wall-slit-kernel-identifiability.md.

Lean: wdaWallSlit_edge_span, wdaWallSlit_pair_budget, wdaWallSlit_equal_budget_difference,
wdaWallSlit_span_pushforward, wdaWallSlit_hinge_secant, wdaWallSlit_spanTransform,
wdaWallSlit_span_tail_limit, wdaWallSlit_span_measure_unique,
wdaWallSlit_radial_contraction_zero, wdaWallSlit_band_triangle,
wdaWallSlit_pair_cos_upper, wdaWallSlit_pair_cos_lower,
wdaWallSlit_edge_cosine, wdaWallSlit_normalized_bisector,
wdaWallSlit_projection_exclusion, wdaWallSlit_bisector_floor,
wdaWallSlit_two_clips, wdaWallSlit_cap_lower, wdaWallSlit_rectangle_axis,
wdaWallSlit_rectangle_projection, wdaWallSlit_radial_clip_lower.
Run: python3 sympy/wall_slit_kernel_identifiability.py  # PASS
"""

from itertools import product

import sympy as sp


Q = sp.Rational
SHORT = (Q(5, 8), Q(13, 20))
LONG = (Q(99, 100), Q(1))
SLIT = (Q(22, 25), Q(9, 10))


def check_pair_budget():
    for vertices in product(range(-3, 4), repeat=3):
        x, y, z = vertices
        projections = abs(x-y), abs(x-z), abs(y-z)
        span = max(vertices)-min(vertices)
        assert span == max(projections) and 2*span == sum(projections)
        for width in (Q(0), Q(1), Q(5, 2), Q(9, 2), Q(7)):
            clips = tuple(max(0, p-width) for p in projections)
            triangle = max(0, span-width)
            assert triangle <= sum(clips) <= 2*triangle
    for height, first, second in product(range(4), repeat=3):
        if min(first, second) >= height:
            assert first+second-max(first, second) >= height
    for budget in range(7):
        candidates = [Q(budget, 2), Q(3*budget, 4), Q(budget)]
        assert all(abs(v-w) <= Q(budget, 2) for v,w in product(candidates, repeat=2))


def check_contraction():
    r = sp.Symbol("r", nonnegative=True)
    short_mass, long_mass = (sp.integrate(r, (r, *span)) for span in (SHORT, LONG))
    assert short_mass == Q(51, 3200) and long_mass == Q(199, 20000)
    short_amplitude, long_amplitude = -1/short_mass, 1/long_mass
    assert short_amplitude*short_mass + long_amplitude*long_mass == 0
    assert LONG[1] < 2*SHORT[0]
    for sides in product((*SHORT, *LONG), repeat=3):
        first, second, third = sides
        assert abs(second-third) < first < second+third
    pair_density, radial_mass, wave_mass = sp.symbols("h m n", real=True)
    factorization = 2*sp.pi*pair_density*(radial_mass+wave_mass)**2/r
    assert factorization.subs(wave_mass, -radial_mass) == 0


def check_bands():
    r, q, triangle_cos = sp.symbols("r q triangle_cos", positive=True)
    opposite_squared = r*r + q*q - 2*r*q*triangle_cos
    assert sp.cancel((r*r+q*q-opposite_squared)/(2*r*q)) == triangle_cos
    bisector_projection = (1+triangle_cos)/sp.sqrt(2+2*triangle_cos)
    assert sp.simplify(bisector_projection**2 - (1+triangle_cos)/2) == 0
    for a, b in product(LONG, repeat=2):
        for c in SHORT:
            assert (a*a+b*b-c*c)/(2*a*b) >= Q(15377, 20000)
        for c in LONG:
            assert 0 < (a*a+b*b-c*c)/(2*a*b) <= Q(10199, 19602)
    all_long_cap = (1+Q(10199, 19602))/2
    bisector_floor = LONG[0]**2*(1+Q(15377, 20000))/2
    assert all_long_cap < SLIT[0]**2
    assert Q(93, 100)**2 < bisector_floor
    assert SHORT[1] < SLIT[0]

    chord = Q(1, 50)
    cosine = sp.Symbol("cosine", real=True)
    cap_mass = sp.integrate(Q(1, 2), (cosine, 1-chord**2/2, 1))
    defect_floor = Q(93, 100)-chord-SLIT[1]
    assert cap_mass == Q(1, 10000) and defect_floor == Q(1, 100)
    bins = tuple(product((-1, 1), repeat=3))
    two_long = tuple(b for b in bins if b.count(1) == 2)
    assert len(two_long) == 3 and all(sp.prod(b) == -1 for b in two_long)
    normalized_floor = 4*len(two_long)*cap_mass*defect_floor
    assert normalized_floor == Q(3, 250000)
    axial, in_plane, out_of_plane = Q(247, 250), Q(3, 100), Q(3, 20)
    assert axial**2+in_plane**2+out_of_plane**2 < 1
    assert Q(47, 50)**2 < (1+Q(15377, 20000))/2
    assert Q(17, 50)**2 > (1-Q(15377, 20000))/2
    assert LONG[0]*(axial*Q(47, 50)-in_plane*Q(17, 50))-SLIT[1] > Q(9, 1000)
    # Both hemispheres project onto the rectangle. Use pi < 4.
    rectangle_mass = 2*4*in_plane*out_of_plane/16
    normalized_floor = 4*len(two_long)*rectangle_mass*Q(9, 1000)
    assert normalized_floor == Q(243, 1000000)
    scale = Q(3)
    assert tuple(scale*width for width in SLIT) == (Q(66, 25), Q(27, 10))
    assert scale**6 * (scale**-2)**3 * scale * normalized_floor == Q(729, 1000000)


def check_width_measure():
    distances = (Q(0), Q(1, 2), Q(7, 4), Q(9, 4))
    masses = (Q(0), Q(-2, 3), Q(5, 4), Q(-7, 12))
    hinge = lambda width, distance: max(0, distance-width)
    transform = lambda width: sum(m*hinge(width, d) for d, m in zip(distances, masses, strict=True))
    for width in (Q(0), Q(1, 2), Q(3, 4), Q(7, 4), Q(9, 4), Q(3)):
        increment = Q(1, 16)
        for distance in distances:
            difference = (hinge(width, distance)-hinge(width+increment, distance))/increment
            lower = 1 if distance > width+increment else 0
            upper = 1 if distance > width else 0
            assert lower <= difference <= upper
        left = (transform(width)-transform(width+increment))/increment
        tail = sum(m for d, m in zip(distances, masses, strict=True) if d > width)
        assert left == tail


if __name__ == "__main__":
    check_pair_budget()
    check_contraction()
    check_bands()
    check_width_measure()
    print("PASS")
