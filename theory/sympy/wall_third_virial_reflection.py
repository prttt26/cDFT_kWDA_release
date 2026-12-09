#!/usr/bin/env python3
"""Reflection identity behind the wall third-virial limit (exact, on a lattice).

Checks: reports/wall-third-virial-shape.md, "The three-quarter limit".  For a three-body kernel
T(1,2,3) that depends only on the mutual distances (hence is symmetric under 1 <-> 2 and under a
reflection of the wall normal), the pairs that straddle a planar wall satisfy
    Sum_{1 in fluid, 2 in wall} Sum_{3 in wall} T = 1/2 Sum_{1 in fluid, 2 in wall} Sum_{3} T,
because (1, 2, 3) -> (P2, P1, P3) maps straddling pairs onto straddling pairs and swaps the two
half-spaces of 3.  Hence a reference-free cubic functional's share of the wall Gamma_3 is
-A + B/2 = -3/4 A: three quarters of the bulk RDA's, fixed by the bulk amplitude alone.

Here: a 1D lattice, sites i in [-N, N-1], wall = sites i < 0, reflection i -> -1 - i, and a
kernel T(i,j,k) = t(|i-j|) t(|i-k|) t(|j-k|) + s(|i-j|+|i-k|+|j-k|) with random rational t, s of
finite range (so the sums are finite and exact).  Several random kernels are checked with exact
rational arithmetic.

Mixtures: with a species-labelled kernel symmetric under permuting (site, species) pairs, the map swaps
the species of particles 1 and 2, so only B_ijk + B_jik = A_ijk holds.  The identity, and with it
the 3/4 limit, holds for the total Sum_i Gamma_i (every species seeing the same wall plane), not
species by species; both are checked here.

Lean: none yet.
Run:  python3 sympy/wall_third_virial_reflection.py   ->  PASS
"""
import itertools
import random

import sympy as sp


def check(seed, N=16, rng=4, one_centre=False):
    random.seed(seed)
    t = {n: sp.Rational(random.randint(-9, 9), random.randint(1, 7)) for n in range(rng + 1)}
    s = {n: sp.Rational(random.randint(-9, 9), random.randint(1, 7)) for n in range(3 * rng + 1)}
    tt = lambda n: t.get(n, 0)
    ss = lambda n: s.get(n, 0)

    def T(i, j, k):
        a, b, c = abs(i - j), abs(i - k), abs(j - k)
        if one_centre:                     # control: the third site hangs on site 1 only (kWDA-like)
            return tt(a) * tt(b)
        return tt(a) * tt(b) * tt(c) + ss(a + b + c)

    sites = range(-N, N)
    Bsum = Asum = 0
    for i in range(0, N):                  # fluid
        for j in range(-N, 0):             # wall
            if abs(i - j) > rng:
                continue
            for k in sites:
                val = T(i, j, k)
                Asum += val
                if k < 0:
                    Bsum += val
    # the box (symmetric under i -> -1 - i) holds every term within range of a straddling pair
    assert N > 3 * rng
    return Bsum, Asum


def check_mixture(seed, N=14, rng=3, ns=2):
    """Species-labelled kernel T((i,a),(j,b),(k,c)) = t_ij(|a-b|) t_ik(|a-c|) t_jk(|b-c|) + s_{sorted ijk}(...),
    symmetric under permuting (site, species) pairs.  Returns, per species i, the wall sums
    B_i = Sum_jk rho_j rho_k Sum_{a>=0, b<0, c<0} T and A_i = Sum_jk rho_j rho_k Sum_{a>=0, b<0, c} T."""
    random.seed(seed)
    R = lambda: sp.Rational(random.randint(-9, 9), random.randint(1, 7))
    t = {}
    for i in range(ns):
        for j in range(i, ns):
            t[(i, j)] = t[(j, i)] = {n: R() for n in range(rng + 1)}
    sk = {}
    for key in itertools.combinations_with_replacement(range(ns), 3):
        sk[key] = {n: R() for n in range(3 * rng + 1)}
    rho = [sp.Rational(random.randint(1, 9), random.randint(1, 5)) for _ in range(ns)]

    def T(i, a, j, b, k, c):
        x, y, z = abs(a - b), abs(a - c), abs(b - c)
        return (t[(i, j)].get(x, 0) * t[(i, k)].get(y, 0) * t[(j, k)].get(z, 0)
                + sk[tuple(sorted((i, j, k)))].get(x + y + z, 0))

    A, B = [0] * ns, [0] * ns
    for i in range(ns):
        for j in range(ns):
            for k in range(ns):
                w = rho[j] * rho[k]
                for a in range(0, N):
                    for b in range(-N, 0):
                        if abs(a - b) > rng:
                            continue
                        for c in range(-N, N):
                            val = w * T(i, a, j, b, k, c)
                            A[i] += val
                            if c < 0:
                                B[i] += val
    assert N > 3 * rng
    return rho, A, B


def main():
    for seed in range(6):
        B, A = check(seed)
        assert A != 0
        assert B == A / 2, (seed, B, A)
        print(f"seed {seed}: B = {B}, A = {A}, B/A = {B / A}")
    # control with teeth: a kernel that is not symmetric under 1 <-> 2 breaks the identity
    fails = sum(1 for seed in range(6) if (lambda BA: BA[0] != BA[1] / 2)(check(seed, one_centre=True)))
    print(f"one-centre control: identity broken for {fails} of 6 kernels")
    assert fails == 6
    # mixtures: the identity holds for Sum_i rho_i (.), the total adsorption, not species by species
    per_species_off = 0
    for seed in range(4):
        rho, A, B = check_mixture(seed)
        tot_B = sum(r * b for r, b in zip(rho, B))
        tot_A = sum(r * x for r, x in zip(rho, A))
        assert tot_B == tot_A / 2, (seed, tot_B, tot_A)
        per_species_off += sum(1 for x, b in zip(A, B) if b != x / 2)
        print(f"mixture seed {seed}: Sum rho_i B_i / Sum rho_i A_i = {tot_B / tot_A}; per species B_i/A_i = "
              + ", ".join(str(b / x) for x, b in zip(A, B)))
    assert per_species_off > 0          # species by species it is not an identity
    print("PASS")


if __name__ == "__main__":
    main()
