"""Verify the compressed scRDA Hessian in reports/scRDA-local-derivatives.md.

Lean: CellRdaImplicit.cellRda_local_root_mixed_formula and
CellRdaEnergyChain.cellRda_energy_pullback_second for the pullback identities.
See also frozen_curvature_transfer.lean for sectorSumLowerBound,
originalMetricLowerBound, relaxedMassLowerBound, frozenMetricBudget,
asc30RelaxedBudget, desc50RelaxedBudget, mixedCorrectionLeHalfTrace,
mixedInverseMagnitudeBounds, wallScaledFloor, wallNegativeBelow,
wallLowerUnderScaling, weakenedWallMetricBudget and weakenedWallRelaxedBudgets.
Run: python -B research_notes/scrda-bracket-selection/check_reduced_hessian_rank.py
"""

from fractions import Fraction as Q
import gzip
from itertools import product
import json
from pathlib import Path

import sympy as sp


def compressed_example(energy_sign):
    n0, n1, t = sp.symbols("N0 N1 t", positive=True)
    phi = sp.symbols("phi:4")
    u, v = sp.symbols("sigma0 sigma1")
    n = n0+n1
    xi = (n0, n1, t)
    variables = xi+phi
    sigma = sp.Matrix([n0*t/n, n1*t/n])
    substitute_sigma = dict(zip((u, v), sigma, strict=True))
    shapes = sp.Matrix([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v])
    bulk = energy_sign*(u*u+u*v+v*v-u*u*v/7)
    f = bulk.subs(substitute_sigma, simultaneous=True)
    E = n*f/t
    C = 1/(2*sp.diff(E, t))
    G = t - n/25 - C*shapes.subs(substitute_sigma, simultaneous=True).dot(sp.Matrix(phi))
    nominal = {n0: 2, n1: 3, t: sp.Rational(1, 4)}
    common = (t-n/25).subs(nominal)/C.subs(nominal)
    nominal.update({p: common for p in phi})
    assert sp.simplify(G.subs(nominal)) == 0

    def at(expression):
        return expression.subs(nominal).applyfunc(sp.cancel)

    G_gradient = at(sp.Matrix([G]).jacobian(variables))
    g_t = G_gradient[0, 2]
    assert g_t > 0
    E_t = sp.cancel(sp.diff(E, t).subs(nominal))
    r_gradient = -G_gradient[:, :2].row_join(G_gradient[:, 3:])/g_t
    pullback = (sp.eye(2).row_join(sp.zeros(2, 4))).col_join(r_gradient)
    pullback = pullback.col_join(sp.zeros(4, 2).row_join(sp.eye(4)))
    hess_G = at(sp.hessian(G, variables))
    hess_E = at(sp.hessian(E, variables))
    exact = pullback.T*(hess_E-E_t/g_t*hess_G)*pullback

    # Coordinates are (delta N0, delta N1, delta r, Lambda_sigma dot delta Phi).
    lambda_gradient = at(shapes.jacobian((u, v)).subs(substitute_sigma, simultaneous=True))
    features = pullback[:3, :].col_join(sp.zeros(2, 2).row_join(lambda_gradient.T))
    J = at(sigma.jacobian(xi))
    dC = at(sp.Matrix([C]).jacobian(xi))
    # From G_t delta r + G_N delta N = C Lambda dot delta Phi.
    lambda_zero = G_gradient[:, :3]/C.subs(nominal)
    base = (hess_E-E_t/g_t*hess_G)[:3, :3]
    base += E_t/g_t*(dC.T*lambda_zero+lambda_zero.T*dC)
    mixed = J.T/(2*g_t)
    reduced = base.row_join(mixed).col_join(mixed.T.row_join(sp.zeros(2)))
    assert exact == features.T*reduced*features
    assert exact.rank() == 5 and features.rank() == 5

    mass_direction = sp.Matrix([nominal[n0], nominal[n1], 0])
    assert J*mass_direction == sp.zeros(2, 1)
    assert (mass_direction.T*base*mass_direction)[0] == 2*(n/25).subs(nominal)*E_t/g_t
    spectrum = reduced.charpoly().as_poly()
    assert spectrum.count_roots(-sp.oo, 0) == (3 if energy_sign < 0 else 2)
    assert spectrum.count_roots(0, sp.oo) == (2 if energy_sign < 0 else 3)


def folded_mass_extension_example():
    """Use two independent eight-point orbits for each of two species."""
    root = sp.diag(1, 2, 3, 1)
    weights = sp.Matrix([[1, 0], [1, 0], [0, 1], [0, 1]])
    fields = sp.Matrix([[1, -2], [3, 1], [2, -4], [1, 2]])
    rank_scale, mass_scale = sp.diag(2, 3), sp.diag(3, 5)
    lift = sp.Matrix.vstack(*([root/sp.sqrt(8)]*8))
    full_mass = sp.Matrix.vstack(*([weights]*8)).T*lift
    full_features = sp.Matrix.vstack(*([fields]*8)).T*lift
    y = root*fields*rank_scale.inv()
    m = root*weights*mass_scale.inv()
    assert full_mass == sp.sqrt(8)*mass_scale*m.T

    a, b, h = sp.symbols("a b h", real=True)
    small = sp.Matrix([[a, b], [b, 0]])
    rank = h*full_features.T*small*full_features
    extended = y*(8*h*rank_scale*small*rank_scale)*y.T+4*m*m.T
    x, v = sp.symbols("x v", real=True)
    z = sp.Matrix([2*x, -x, v, -3*v])
    assert full_mass*z == sp.zeros(2, 1)
    assert sp.expand((z.T*(extended-rank)*z)[0]) == 0


def local_lower_matrix_example():
    x = sp.Matrix(sp.symbols("x:3", real=True))
    a, b, c = sp.symbols("a b c", nonnegative=True)
    d = sp.Matrix(sp.symbols("d:3", nonnegative=True))
    rows = sp.Matrix([[a+b, a, -b], [a, a+c, c], [-b, c, b+c]])
    remainder = (x.T*(rows+sp.diag(*d))*x)[0]
    squares = a*(x[0]+x[1])**2+b*(x[0]-x[2])**2+c*(x[1]+x[2])**2
    assert sp.expand(remainder-squares-sum(d[i]*x[i]**2 for i in range(3))) == 0


def curvature_transfer_example():
    a, s, residual_sq = sp.symbols("a s residual_sq", positive=True)
    m, r, d = sp.symbols("m r d", real=True)
    trial_after_shift = s*m**2+a*d**2-2*r*d
    floor = (s-residual_sq/a)*m**2
    squares = ((a*d-r)**2+residual_sq*m**2-r**2)/a
    assert sp.cancel(trial_after_shift-floor-squares) == 0
    b, e, e_d, metric = sp.symbols("b e e_d metric", real=True)
    assert sp.expand((b-e)*metric-a*((1+e_d)*metric)-((b-e)-a*(1+e_d))*metric) == 0
    sectors = sp.symbols("q:8", real=True)
    assert sp.expand(a*sum(sectors)-sum(a*q for q in sectors)) == 0
    assert Q(49, 1000)*(1+Q(35, 100000)) < Q(1, 20)-Q(35, 100000)
    assert Q(899, 1000) < Q(9, 10)-Q(365, 10**9)/Q(49, 1000)
    assert Q(449, 500) < Q(9, 10)-Q(969, 10**7)/Q(49, 1000)


def cross_response_example():
    a, b, c, budget = sp.symbols("a b c budget", real=True)
    matrix = sp.Matrix([[a, b], [b, c]])
    for sign in (-1, 1):
        direction = sp.Matrix([1, sign])
        form = (direction.T*matrix*direction)[0]
        remainder = 2*(budget/2+sign*b)
        assert sp.expand(remainder-form-(budget-sp.trace(matrix))) == 0
    assert sp.cancel(matrix.inv()[0, 1] + b/(a*c-b*b)) == 0
    det, det_lo, det_hi, b_lo, b_hi = sp.symbols("det det_lo det_hi b_lo b_hi", positive=True)
    assert sp.expand(b*det_hi-b_lo*det-(b-b_lo)*det_hi-b_lo*(det_hi-det)) == 0
    assert sp.expand(b_hi*det-b*det_lo-(b_hi-b)*det-b*(det-det_lo)) == 0


def wall_amplitude_example():
    base, wall, lower, upper, norm_sq, alpha, tested = sp.symbols(
        "base wall lower upper norm_sq alpha tested", real=True
    )
    full_surplus = base+wall-lower*norm_sq
    wall_slack = (1-alpha)*(upper*norm_sq-wall)
    scaled_surplus = base+alpha*wall-(lower-(1-alpha)*upper)*norm_sq
    assert sp.expand(scaled_surplus-full_surplus-wall_slack) == 0
    assert sp.expand(base+tested*wall-(base+alpha*wall)-(tested-alpha)*wall) == 0
    reference, threshold, stiffness = sp.symbols("reference threshold stiffness", real=True)
    packing = sp.symbols("packing", real=True)
    original = sp.diff(sp.exp(stiffness*(packing-reference)), packing, 2)
    raised = sp.diff(sp.exp(stiffness*(packing-threshold)), packing, 2)
    assert sp.simplify(raised/original-sp.exp(-stiffness*(threshold-reference))) == 0
    d0, d1 = sp.symbols("d0 d1", positive=True)
    k0, k1, v0, v1 = sp.symbols("k0 k1 v0 v1", real=True)
    cauchy_slack = (d0*k0**2+d1*k1**2)*(v0**2/d0+v1**2/d1)-(k0*v0+k1*v1)**2
    square = (d0*k0*v1-d1*k1*v0)**2/(d0*d1)
    assert sp.cancel(cauchy_slack-square) == 0
    cmp_base, cmp_wall, error = sp.symbols("cmp_base cmp_wall error", real=True)
    scaled_gap = (base+alpha*wall)-(cmp_base+alpha*cmp_wall-error)
    assert sp.expand(scaled_gap-(base-cmp_base+error)-alpha*(wall-cmp_wall)) == 0
    assert Q("0.0046")*(1+Q("0.00035")) < Q("0.005")-Q("0.00035")
    assert Q("0.899") < Q("0.9")-Q("0.000001381")/Q("0.0046")
    assert Q("0.865") < Q("0.9")-Q("0.000160350")/Q("0.0046")
    for threshold, scale in ((sp.Rational("0.7173"), Q(1, 4)), (sp.Rational("0.7145"), Q(5, 16))):
        exponent = 80*(threshold-sp.Rational("0.70"))
        terms = [exponent**i/sp.factorial(i) for i in range(17)]
        exponential_upper = sum(terms[:-1])+terms[-1]/(1-exponent/17)
        assert scale*exponential_upper < 1


def fcc_character_example():
    """Check the Fourier selection and the axis swap on all parity classes."""
    for a, b in product((-1, 1), repeat=2):
        for x, y, z in product((0, 1), repeat=3):
            phase_a, phase_b = (-1)**(x+y), (-1)**(x+z)
            phase_ab = (-1)**(y+z)
            projector = 1+a*phase_a+b*phase_b+a*b*phase_ab
            assert projector == (4 if (phase_a, phase_b) == (a, b) else 0)
            swapped = (phase_a, phase_ab)
            assert (swapped == (a, a*b)) == ((phase_a, phase_b) == (a, b))


def main():
    a, r, c = sp.symbols("a r c")
    scaling_residual = r-(1+a)*c-(r-c+a*(r-2*c))/(1+a)
    assert sp.cancel(scaling_residual + c*a*a/(1+a)) == 0
    assert sp.diff(scaling_residual, a, 2).subs(a, 0) == -2*c
    compressed_example(1)
    compressed_example(-1)
    folded_mass_extension_example()
    local_lower_matrix_example()
    curvature_transfer_example()
    cross_response_example()
    wall_amplitude_example()
    fcc_character_example()

    data = Path(__file__).resolve().parents[2]/"tools/data/scrda_derivative_100.json.gz"
    report = json.loads(gzip.decompress(data.read_bytes()))
    regular = [point for point in report["results"] if point["status"] == "regular_local_C2"]
    assert len(regular) == 81
    assert all(Q(point["G_t"][0]) > 0 and Q(point["psi1"][1]) < 0 for point in regular)
    print("PASS: exact rank-five pullback, both inertia signs, and all 81 archived sign premises")


if __name__ == "__main__":
    main()
