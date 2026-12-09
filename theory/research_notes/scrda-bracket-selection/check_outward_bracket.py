"""Check the two-cell scRDA branch-selection audit in scRDA-local-derivatives.md.

Lean: CDFT.RdaOutwardBracket.near_branch_slope,
CDFT.RdaOutwardBracket.near_branch_unique,
CDFT.RdaOutwardBracket.outward_bracket_skips_near_branch.
Run python -B check_outward_bracket.py. A successful check prints PASS.
"""

import sympy as sp


def check():
    x, u, a = sp.symbols("x u a", real=True)
    near, middle, far = map(sp.Rational, ("5/4", "11/8", "7/4"))
    final = sp.Rational(64, 9) * (x - near) * (x - middle) * (x - far)
    bulk = x**2
    specific_derivative = sp.diff(bulk / x, x)
    mean = sp.ones(2, 2) / 2
    contrast = sp.eye(2) - mean
    density = sp.Matrix([1 + u, 1 - u])
    mass = sum(density)
    d = density - sp.ones(2, 1) * mass / 2
    kernel = 2 * mean + 8 * ((x - 1) - final) * contrast
    assert kernel.T == kernel
    assert kernel * sp.ones(2, 1) == sp.diff(bulk, x, 2) * sp.ones(2, 1)
    contraction = (d.T * kernel * d)[0]
    residual = x - mass / 2 - contraction / (2 * mass * specific_derivative)
    homotopy = (1 - a) * (x - 1) + a * final
    assert mass == 2 and specific_derivative == 1
    assert sp.expand(residual - homotopy.subs(a, 4 * u**2)) == 0
    assert homotopy.subs(x, 1).expand() == -a / 2
    assert homotopy.subs(x, near).expand() == (1 - a) / 4
    # At x = 5/4 - z, the derivative is a sum of nonnegative terms for z >= 0
    # and 0 <= a <= 1, including the constant lower bound 4/9.
    z = sp.symbols("z", nonnegative=True)
    derivative = sp.diff(homotopy, x).subs(x, near - z)
    assert sp.expand(derivative - (sp.Rational(4, 9) + 5 * (1 - a) / 9
                                   + a * (sp.Rational(80, 9) * z + sp.Rational(64, 3) * z**2))) == 0

    initial = final.subs(x, 1)
    step = max(abs(initial), sp.Rational(1, 10**6))
    first, second = 1 + step, 1 + 2 * step
    assert initial == -sp.Rational(1, 2)
    assert 1 < near < middle < first < far < second
    assert final.subs(x, first) < 0 < final.subs(x, second)
    assert (first + second) / 2 == far
    assert sp.Poly(final, x).all_roots() == [near, middle, far]
    assert sp.diff(final, x).subs(x, near) == sp.Rational(4, 9)
    assert sp.diff(final, x).subs(x, far) == sp.Rational(4, 3)
    print("PASS: regular scRDA branch reaches 5/4; the doubling bracket selects 7/4")


if __name__ == "__main__":
    check()
