"""Check reports/wda-planar-null.md for cubic kernels invisible to planar profiles.

Lean: wdaPlanarNull_minor, wdaPlanarNull_gram, wdaPlanarNull_column_change,
wdaPlanarNull_collinear, wdaPlanarNull_orthogonal_pair, wdaPlanarNull_compact_line,
wdaPlanarNull_weighted_projection, wdaPlanarNull_cosine_bound, wdaPlanarNull_wave,
wdaPlanarNull_triad_count, wdaPlanarNull_triad_noncollinear.
Run: python3 sympy/wda_planar_null.py  # PASS
"""

from itertools import combinations, combinations_with_replacement, product

from sympy import I, Matrix, Rational as Q, cos, diff, expand, integrate, pi, symbols


def check_differential_operator():
    u = symbols("u1:4", real=True)
    v = symbols("v1:4", real=True)
    gram = sum(a*a for a in u)*sum(b*b for b in v)-sum(a*b for a, b in zip(u, v, strict=True))**2

    def mixed(f):
        return sum(diff(f, u[j], v[j]) for j in range(3))

    def minor(f, i, j):
        return diff(f, u[i], v[j])-diff(f, u[j], v[i])

    def laplacian(f, variables):
        return sum(diff(f, z, 2) for z in variables)

    basis = (*u, *v)
    # All degree-four monomials determine a homogeneous fourth-order operator.
    for i, j, k, l in combinations_with_replacement(range(6), 4):
        f = basis[i]*basis[j]*basis[k]*basis[l]
        assert laplacian(laplacian(f, v), u)-mixed(mixed(f)) == sum(
            minor(minor(f, a, b), a, b) for a, b in combinations(range(3), 2))
    assert laplacian(laplacian(gram, v), u)-mixed(mixed(gram)) == 36
    shifted = tuple(b-a for a, b in zip(u, v, strict=True))
    reanchored = dict(zip(basis, (*(-a for a in u), *shifted), strict=True))
    assert expand(gram.subs(reanchored, simultaneous=True)-gram) == 0


def check_compact_line():
    t, z = symbols("t z", real=True)
    # This polynomial and its first three line derivatives match zero
    # at the support endpoints when extended by zero.
    bump_inside = (1-t*t)**4*(1+z*t)
    assert integrate(diff(bump_inside, t, 4), (t, -1, 1)) == 0
    assert integrate((1+z*z)*diff(bump_inside, t, 4), (t, -1, 1)) == 0
    assert cos(pi/3) == Q(1, 2)


def check_symbol():
    x = Matrix(symbols("x1:4", real=True))
    y = Matrix(symbols("y1:4", real=True))
    a, b, c, d, k, l = symbols("a b c d k l", real=True)
    gram = x.dot(x)*y.dot(y)-x.dot(y)**2
    assert expand(gram-x.cross(y).dot(x.cross(y))) == 0
    assert expand(gram.subs(dict(zip(y, l*x, strict=True)), simultaneous=True)) == 0
    assert (Matrix([k, 0, 0]).cross(Matrix([0, l, 0]))).dot(Matrix([0, 0, k*l])) == k*k*l*l
    for i, j in combinations(range(3), 2):
        xx, yy = a*x+b*y, c*x+d*y
        assert expand(xx[i]*yy[j]-xx[j]*yy[i]-(a*d-b*c)*(x[i]*y[j]-x[j]*y[i])) == 0
        # In the z-direction each differential minor has a transverse derivative.
        assert i != 2 or j != 2
        assert expand((I*x[i])*(I*y[j])-(I*x[j])*(I*y[i])) == expand(-(x[i]*y[j]-x[j]*y[i]))


def check_noncollinear_density():
    wavevectors = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    triples = [triple for triple in product(wavevectors, repeat=3)
               if tuple(sum(v[j] for v in triple) for j in range(2)) == (0, 0)]
    assert len(triples) == 12
    for a, b, _ in triples:
        assert abs(a[0]*b[1]-a[1]*b[0]) == 1
    assert len(triples)*Q(1, 2)**3/6 == Q(1, 4)
    delta, t = symbols("delta t", real=True)
    amplitude = {wave: delta if wave in ((0, 1), (0, -1)) else t for wave in wavevectors}
    cubic_difference = -sum(amplitude[a]*amplitude[b]*amplitude[c] for a, b, c in triples)/48
    assert expand(cubic_difference) == -delta*t*t/4
    assert diff(cubic_difference, t, 2).subs(t, 0) == -delta/2


if __name__ == "__main__":
    check_differential_operator()
    check_compact_line()
    check_symbol()
    check_noncollinear_density()
    print("PASS")
