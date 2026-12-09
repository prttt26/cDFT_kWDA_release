"""Check reports/wda-projection-rank.md for the projection rank law.

Lean: wdaProjectionRank_sum_squares_zero, wdaProjectionRank_rank_minor_zero,
wdaProjectionRank_soft_product_zero, wdaProjectionRank_reanchor_square,
wdaProjectionRank_coplanar_det, wdaProjectionRank_wave,
wdaProjectionRank_quadruple_count.
Run: python3 sympy/wda_projection_rank.py  # PASS
"""

from itertools import combinations, permutations, product
from math import prod

from sympy import I, Matrix, Rational as Q, diff, expand, symbols, zeros


def projection_symbol(waves, order):
    total = 0
    for columns in combinations(waves, order):
        matrix = Matrix.hstack(*columns)
        total += (matrix.T*matrix).det()
    return total


def check_general_symbols():
    # The fifth frequency closes each five-leg list.
    independent = (Matrix([1, 0, 0]), Matrix([0, 1, 0]), Matrix([0, 0, 1]), Matrix([2, 1, 0]))
    waves = (*independent, -sum(independent, zeros(3, 1)))
    for order in (2, 3):
        symbol = projection_symbol(waves, order)
        assert symbol > 0
        for labels in permutations(range(5)):
            assert projection_symbol(tuple(waves[i] for i in labels), order) == symbol
    planar = tuple(Matrix([w[0], w[1], 0]) for w in waves)
    assert projection_symbol(planar, 3) == 0
    collinear = tuple(Matrix([w[0], 0, 0]) for w in waves)
    assert projection_symbol(collinear, 2) == 0
    soft = (*waves[:3], zeros(3, 1), -sum(waves[:3], zeros(3, 1)))
    assert projection_symbol(soft, 3) > 0
    assert prod(w.dot(w) for w in soft) == 0


def check_quartic_operator():
    X = Matrix(3, 3, symbols("x0:9"))
    Y = Matrix(3, 3, symbols("y0:9"))
    determinant = X.det()

    def determinant_derivative(f):
        total = 0
        for columns in permutations(range(3)):
            sign = (-1)**sum(columns[i] > columns[j] for i, j in combinations(range(3), 2))
            total += sign*diff(f, *(X[i, columns[i]] for i in range(3)))
        return expand(total)

    once = determinant_derivative(expand(determinant**2))
    assert expand(once-24*determinant) == 0
    assert determinant_derivative(once) == 144
    assert expand(-((I*X).det())**2-determinant**2) == 0
    assert expand((X*Y).det()-determinant*Y.det()) == 0
    assert X.subs({X[2, j]: 0 for j in range(3)}).det() == 0


def check_four_wave_density():
    modes = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
             (0, 0, 1), (0, 0, -1), (1, 1, 1), (-1, -1, -1))
    supported = set(modes)
    active = []
    for a, b, c in product(modes, repeat=3):
        fourth = tuple(-(x+y+z) for x, y, z in zip(a, b, c, strict=True))
        if fourth in supported:
            determinant = Matrix([a, b, c]).det()
            if determinant:
                assert abs(determinant) == 1
                active.append((a, b, c, fourth))
    basic = (modes[0], modes[2], modes[4], modes[7])
    mirrored = tuple(tuple(-x for x in v) for v in basic)
    assert set(active) == set(permutations(basic)) | set(permutations(mirrored))
    assert len(active) == 48
    assert len(active)*Q(1, 2)**4/24 == Q(1, 8)


if __name__ == "__main__":
    check_general_symbols()
    check_quartic_operator()
    check_four_wave_density()
    print("PASS")
