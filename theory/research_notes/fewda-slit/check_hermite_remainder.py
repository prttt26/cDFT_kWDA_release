#!/usr/bin/env python3
"""Check the septic Hermite derivative-remainder constants exactly.

Lean: hermiteWeightedRemainder and hermiteTensorRemainder_min in
HermiteWeightedRemainder.lean.
Run: python3 -B check_hermite_remainder.py -> PASS.
"""

from fractions import Fraction as Q
from math import ceil, comb, factorial

import sympy as sp


X = sp.Symbol("t")
N = 4


def cardinal_polynomials():
    left = [
        X**j*(1-X)**N*sum(comb(N-1+k, k)*X**k for k in range(N-j))/factorial(j)
        for j in range(N)
    ]
    right = [(-1)**j*f.subs(X, 1-X) for j, f in enumerate(left)]
    basis = [[sp.Poly(p, X, domain=sp.QQ) for p in functions] for functions in (left, right)]
    for e in range(2):
        for j in range(N):
            for end in range(2):
                for order in range(N):
                    assert basis[e][j].diff((X, order)).eval(end) == int((e, j) == (end, order))
    for k in range(2*N):
        f = sp.Poly(X**k, X, domain=sp.QQ)
        total = sum(f.diff((X, j)).eval(e)*basis[e][j] for e in range(2) for j in range(N))
        assert total == f
    return basis


def coefficients(poly):
    return [Q(c) for c in reversed(sp.Poly(poly, X, domain=sp.QQ).all_coeffs())]


def maximum_abs_on_interval(polynomial, start, stop):
    """Bernstein convex-hull bound for monomial coefficients on [start, stop]."""
    degree = len(polynomial)-1
    width = stop-start
    shifted = [width**j*sum(p*comb(i, j)*start**(i-j)
                            for i, p in enumerate(polynomial) if i >= j)
               for j in range(degree+1)]
    bernstein = [sum(shifted[j]*Q(comb(i, j), comb(degree, j)) for j in range(i+1))
                 for i in range(degree+1)]
    return max(map(abs, bernstein))


def envelope_constants(basis, pieces=32):
    """Pointwise basis masses and Taylor remainder weights for orders 0..3."""
    remainder = []
    masses = []
    knots = [Q(i, pieces) for i in range(pieces+1)]
    subintervals = list(zip(knots, knots[1:]))
    for order in range(N):
        derivatives = [[p.diff((X, order)) for p in end] for end in basis]
        data = [[coefficients(p) for p in end] for end in derivatives]
        weighted = [[coefficients(p*(X-e)**(2*N-j)/factorial(2*N-j))
                     for j, p in enumerate(end)] for e, end in enumerate(derivatives)]
        remainder.append(max(sum(maximum_abs_on_interval(p, a, b)
                                 for end in weighted for p in end) for a, b in subintervals))
        masses.append([max(sum(maximum_abs_on_interval(end[j], a, b) for end in data)
                           for a, b in subintervals) for j in range(N)])
    # The value remainder comes from the repeated-node interpolation theorem.
    # (t^4)*((1-t)^4) <= 1/256 on [0,1].
    remainder[0] = Q(1, 256*factorial(8))
    return remainder, masses


def tensor_error(spacing, derivative_sup, order, remainder, masses):
    """Apply the Taylor remainder in one axis, then bound interpolation in the other."""
    hx, hy = spacing
    a, b = order
    first = remainder[a]*hx**(8-a)*derivative_sup[8, b]
    second = remainder[b]*hy**(8-b)*sum(masses[a][j]*hx**(j-a)*derivative_sup[j, 8]
                                        for j in range(4))
    swapped_first = remainder[b]*hy**(8-b)*derivative_sup[a, 8]
    swapped_second = remainder[a]*hx**(8-a)*sum(masses[b][j]*hy**(j-b)*derivative_sup[8, j]
                                                for j in range(4))
    return min(first+second, swapped_first+swapped_second)


def check_tensor_polynomial(basis, remainder, masses):
    # An anisotropic cell and a monomial with a nonzero remainder in both axes.
    hx, hy = Q(1, 4), Q(1, 20)
    f = sp.Poly(X**8, X, domain=sp.QQ)
    interp = sum(f.diff((X, j)).eval(e)*basis[e][j] for e in range(2) for j in range(N))
    sup = {}
    for k in range(4):
        sup[8, k] = factorial(8)**2*hy**(8-k)/factorial(8-k)
        sup[k, 8] = factorial(8)**2*hx**(8-k)/factorial(8-k)
    for a in range(4):
        for b in range(4-a):
            envelope = tensor_error((hx, hy), sup, (a, b), remainder, masses)
            for x, y in ((Q(1, 4), Q(3, 4)), (Q(1, 2), Q(1, 2))):
                exact = Q(f.diff((X, a)).eval(x)*f.diff((X, b)).eval(y))
                fitted = Q(interp.diff((X, a)).eval(x)*interp.diff((X, b)).eval(y))
                assert abs(exact-fitted)*hx**(8-a)*hy**(8-b) <= envelope


def rounded_upper(value):
    scale = 10**14
    return f"{ceil(value*scale)/scale:.14f}"


def main():
    basis = cardinal_polynomials()
    remainder, masses = envelope_constants(basis)
    check_tensor_polynomial(basis, remainder, masses)
    for a, (r, row) in enumerate(zip(remainder, masses)):
        print("axis derivative", a, "remainder constant <=", rounded_upper(r),
              "node masses", *(rounded_upper(v) for v in row))
    print("PASS")


if __name__ == "__main__":
    main()
