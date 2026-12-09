#!/usr/bin/env python3
"""Third virial order at a hard wall: the exact three-body shape against the kernel WDA's.

Report: reports/wall-third-virial-shape.md
Run:    OMP_NUM_THREADS=1 python3 tools/wall_third_virial_shape.py

Step 2 of the wall-edge-weight study.  Hamiltonian: hard spheres of the BH diameter d plus the 2YK
tail u(r) = -sum_i k_i exp(-z_i (r - d)) / r on d < r < 5 (the FMSA reference's k_bare, z_poles at
T* = 1.5; u(1) = 0, u(1.122) = -0.998).  Mayer f = -1 inside d, exp(-u/T*) - 1 outside, 0 beyond 5.

Exact low-density expansion: beta F_3 = -(1/6) Int rho rho rho T, T = f12 f13 f23.  Split
T = T_HS + T_t, T_HS the pure hard-sphere triangle (the FMT's job, common to every wall rule).
The tail part's bulk amplitude is c1_t(r12) = Int T_t(1,2,3) d3 (the O(rho) part of c beyond HS).

At a hard wall (rho = rho_b theta(z), chi = 1 - theta the wall indicator) the cubic term's share
of Gamma_3 (coefficient of rho_b^3) splits by how many of the two partners sit in the wall:
    Gamma_3^t = Int_0^inf dz1 [ -A(z1) + 1/2 B(z1) ],
    A(z1) = Int d2 chi2 c1_t(r12),          B(z1) = Int d2 d3 chi2 chi3 T_t(1,2,3).
A needs only the bulk amplitude.  B carries the three-body shape.

Kernel WDA with the same amplitude (gamma Q = -c1_t, one finite-rank channel), cubic order:
F = 1/2 gamma Int rhobar d (Q * d), d = rho - rho_b.  On the step profile its first variation
gives the same A (by construction) and, at second order in chi,
    B_kWDA(z1) = [(w*chi)(c*chi) + c*(chi w*chi) + w*(chi c*chi)](z1),  c = planar c1_t, w = weight.
So the wall-specific error of the kernel WDA at O(rho^3) is
    Delta = 1/2 Int_0^inf (B_exact - B_kWDA) dz1,
independent of the bulk B2/B3 errors of any model (both sides share the exact amplitude and the
exact second order, so chain terms cancel).

Exact side: G_B = Int_0^inf B dz1 = Int d r12 d r13 T_t max(0, min(-z12, -z13)) (z1 done
analytically), by Monte Carlo with r12, r13 drawn from |f| r^2 and T_HS subtracted on the same
samples.  Check: G_A = Int_0^inf A dz1 = pi Int r^3 c1_t(r) dr from the same samples against the
bipolar quadrature of c1_t.
"""
import sys
from pathlib import Path

import numpy as np

KERNEL_SRC = Path("<home>/YK_tail_FMSA/code/fmsa_dcf/src")
D = 0.96449377
TSTAR = 1.5
RCUT = 5.0


def tail_params():
    sys.path.insert(0, str(KERNEL_SRC))
    from fmsa_double_prop import FMSA_double_prop
    ref = FMSA_double_prop(np.array([1.0]), np.array([1.0]), np.array([1.0]), 0.2, TSTAR, n_tails=2,
                           input_type='lj', d_pure=np.array([D]), verbose=False)
    return np.ravel(ref.k_bare), np.ravel(ref.z_poles)


K_I, Z_I = tail_params()


def u(r):
    r = np.asarray(r, float)
    return -np.sum([k * np.exp(-z * (r - D)) for k, z in zip(K_I, Z_I)], 0) / r


def f_full(r):
    r = np.asarray(r, float)
    out = np.where(r < D, -1.0, np.expm1(-u(np.maximum(r, D)) / TSTAR))
    return np.where(r < RCUT, out, 0.0)


def f_hs(r):
    return np.where(np.asarray(r) < D, -1.0, 0.0)


# ------------------------------------------------------------- bulk amplitude by bipolar quadrature
def lens(fa, fb, r, s, t):
    """L(r) = Int d3 fa(r13) fb(r23) = (2 pi / r) Int ds s fa(s) Int_{|r-s|}^{r+s} dt t fb(t)."""
    ds = s[1] - s[0]
    Ft = np.concatenate([[0.0], np.cumsum(0.5 * (t[1:] * fb(t[1:]) + t[:-1] * fb(t[:-1])) * np.diff(t))])
    G = lambda x: np.interp(x, t, Ft)
    out = []
    for ri in r:
        inner = G(ri + s) - G(np.abs(ri - s))
        out.append(2 * np.pi / ri * np.sum(s * fa(s) * inner) * ds)
    return np.array(out)


def c1_tail(r):
    s = np.linspace(0, RCUT, 20001)[1:]
    t = np.linspace(0, 2 * RCUT + 1, 80001)
    return f_full(r) * lens(f_full, f_full, r, s, t) - f_hs(r) * lens(f_hs, f_hs, r, s, t)


# ------------------------------------------------------------- exact B by Monte Carlo
def sampler(rng, n, grid, cdf):
    r = np.interp(rng.random(n), cdf, grid)
    mu = 2 * rng.random(n) - 1
    ph = 2 * np.pi * rng.random(n)
    st = np.sqrt(1 - mu ** 2)
    return np.stack([r * st * np.cos(ph), r * st * np.sin(ph), r * mu], 1), r


def exact_GB(nchunks=40, n=5_000_000, seed=20261113):
    grid = np.linspace(0, RCUT, 200001)
    dens = grid ** 2 * np.abs(f_full(grid))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    I = 4 * np.pi * cdf[-1]                           # Int |f| d^3 r
    cdf /= cdf[-1]
    rng = np.random.default_rng(seed)
    gb, ga, gb2 = [], [], []
    for _ in range(nchunks):
        x2, r12 = sampler(rng, n, grid, cdf)
        x3, r13 = sampler(rng, n, grid, cdf)
        r23 = np.linalg.norm(x3 - x2, axis=1)
        f12, f13 = f_full(r12), f_full(r13)
        s = np.sign(f12) * np.sign(f13)
        whs = (f_hs(r12) / np.abs(f12)) * (f_hs(r13) / np.abs(f13))
        tt = s * f_full(r23) - whs * f_hs(r23)       # T_t / (|f12| |f13|)
        mB = np.maximum(0.0, np.minimum(-x2[:, 2], -x3[:, 2]))
        mA = np.maximum(0.0, -x2[:, 2])
        gb.append(I * I * np.mean(tt * mB))
        ga.append(I * I * np.mean(tt * mA))
        # independent estimator: x3 - x2 drawn instead of x3 (r12, r23 from |f|), weight f13
        y3 = x2 + x3
        r13b = np.linalg.norm(y3, axis=1)
        f23b = f_full(r13)                              # |x3| is now r23
        s2 = np.sign(f12) * np.sign(f23b)
        whs2 = (f_hs(r12) / np.abs(f12)) * (f_hs(r13) / np.abs(f23b))
        tt2 = s2 * f_full(r13b) - whs2 * f_hs(r13b)
        gb2.append(I * I * np.mean(tt2 * np.maximum(0.0, np.minimum(-x2[:, 2], -y3[:, 2]))))
    gb, ga, gb2 = np.array(gb), np.array(ga), np.array(gb2)
    e = lambda x: x.std(ddof=1) / np.sqrt(nchunks)
    return gb.mean(), e(gb), ga.mean(), e(ga), gb2.mean(), e(gb2)


# ------------------------------------------------------------- kernel-WDA B on a 1D grid
def planar(fun3d, zmax, dz):
    """Planar projection 2 pi Int_{|z|}^inf r F(r) dr on a symmetric grid."""
    r = np.linspace(0, zmax, int(round(zmax / 1e-3)) + 1)
    F = r * fun3d(r)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(r))])
    tail = cum[-1] - cum
    zz = np.arange(-int(round(zmax / dz)), int(round(zmax / dz)) + 1) * dz
    return 2 * np.pi * np.interp(np.abs(zz), r, tail)


def model_GB(c_r, c_v, lam, dz=0.005, L=14.0):
    z = np.arange(-int(round(L / dz)), int(round(L / dz)) + 1) * dz
    chi = (z < 0).astype(float)
    cp = planar(lambda r: np.interp(r, c_r, c_v, right=0.0), RCUT + 0.5, dz)
    cv = lambda f: np.convolve(f, cp, mode="same") * dz
    if lam == 0:
        W = lambda f: f
    else:
        R = lam * D
        zz = np.arange(-int(np.ceil(R / dz)), int(np.ceil(R / dz)) + 1) * dz
        wp = np.where(np.abs(zz) < R, 3 * (R ** 2 - zz ** 2) / (4 * R ** 3), 0.0)
        wp /= wp.sum() * dz
        W = lambda f: np.convolve(f, wp, mode="same") * dz
    wc, cc = W(chi), cv(chi)
    B = wc * cc + cv(chi * wc) + W(chi * cc)
    A = cc
    fl = (z >= 0) & (z < L - RCUT - 1)
    return np.sum(B[fl]) * dz, np.sum(A[fl]) * dz


def pure_cubic_ratio(c_r, c_v, lam, dz=0.005, L=14.0):
    """A reference-free cubic functional F = 1/2 Int rhobar rho (Q * rho) (symmetric kernel, no rho_b).
    Returns Gamma_3 from its first variation on the step and -3/4 Int_0^inf A, A its linear part."""
    z = np.arange(-int(round(L / dz)), int(round(L / dz)) + 1) * dz
    cp = planar(lambda r: np.interp(r, c_r, c_v, right=0.0), RCUT + 0.5, dz)
    Qc = lambda f: -np.convolve(f, cp, mode="same") * dz
    if lam == 0:
        W = lambda f: f
    else:
        R = lam * D
        zz = np.arange(-int(np.ceil(R / dz)), int(np.ceil(R / dz)) + 1) * dz
        wp = np.where(np.abs(zz) < R, 3 * (R ** 2 - zz ** 2) / (4 * R ** 3), 0.0)
        wp /= wp.sum() * dz
        W = lambda f: np.convolve(f, wp, mode="same") * dz
    v = lambda rho: 0.5 * (W(rho) * Qc(rho) + Qc(W(rho) * rho) + W(rho * Qc(rho)))
    one = np.ones_like(z)
    chi = (z < 0).astype(float)
    fl = (z >= 0) & (z < L - RCUT - 1) & (z > -L + RCUT + 1)
    vb = v(one)
    eps = 1e-6
    A = (v(one - eps * chi) - vb) / eps                # linear part: v - v_b = A - 1/2 B on rho = 1 - chi
    G3 = -np.sum((v(one - chi) - vb)[fl]) * dz
    return G3, -0.75 * np.sum(A[fl]) * dz


def fmsa_amplitude_f3():
    """f3 of the kernel WDA with the engine's own FMSA finite-rank amplitude (c = -sum_p g_p'(0) Q_p)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wda_wall_deficit_linear_response import DZ as dz, Kernel, conv, sphere_stencil
    K = Kernel()
    gp0 = K.dg(np.array([0.0])).ravel()
    n = 4000
    z = (np.arange(n) - n // 2) * dz
    chi = (z < 0).astype(float)
    cQ = lambda f: -np.sum([gp0[p] * conv(K.Q[p], f) for p in range(K.P)], 0)
    fl = (z >= 0) & (z < z.max() - 8)
    GA = np.sum(cQ(chi)[fl]) * dz
    out = {}
    for lam in (0.0, 1.0, 3.0):
        W = (lambda f: f) if lam == 0 else (lambda f, ws=sphere_stencil(lam): conv(ws, f))
        wc, cc = W(chi), cQ(chi)
        GB = np.sum((wc * cc + cQ(chi * wc) + W(chi * cc))[fl]) * dz
        out[lam] = 1 - 0.5 * GB / GA
    return GA, out


def main():
    print(f"2YK tail: k = {K_I}, z = {Z_I}; u(1) = {u(1.0):+.4f}, u(1.122) = {u(1.122):+.4f}")
    assert abs(u(1.0)) < 2e-3 and abs(u(1.122) + 1) < 5e-3
    c_r = np.concatenate([np.linspace(1e-4, D - 1e-9, 1200), np.linspace(D + 1e-9, RCUT, 4000)])  # nodes on both sides of the jump at d
    c_v = c1_tail(c_r)
    GA_quad = np.pi * np.sum(0.5 * (c_r[1:] ** 3 * c_v[1:] + c_r[:-1] ** 3 * c_v[:-1]) * np.diff(c_r))
    print(f"bulk: Int c1_t d^3r = {4 * np.pi * np.trapz(c_r ** 2 * c_v, c_r):+.4f}; "
          f"G_A = pi Int r^3 c1_t dr = {GA_quad:+.5f}")
    gb, egb, ga, ega, gb2, egb2 = exact_GB()
    print(f"Monte Carlo: G_A = {ga:+.5f} +- {ega:.5f} (quadrature {GA_quad:+.5f})")
    print(f"             G_B exact = {gb:+.5f} +- {egb:.5f}; second estimator {gb2:+.5f} +- {egb2:.5f}")
    assert abs(ga - GA_quad) < 4 * ega + 2e-3
    assert abs(gb - gb2) < 4 * np.hypot(egb, egb2)
    g3 = {"exact": -GA_quad + 0.5 * gb, "bRDA": -GA_quad}
    print(f"\nGamma_3 tail share: exact {g3['exact']:+.4f} +- {0.5 * egb:.4f}; bRDA (no B term) {g3['bRDA']:+.4f}; "
          f"MF 0; exact f3 = {g3['exact'] / g3['bRDA']:.3f}")
    print("\nkernel WDA with the exact amplitude: G_B(model) and Delta = 1/2 (G_B exact - G_B model)")
    print("weight   G_A(1D)   G_B(model)   Delta              Gamma_3^t   f3")
    res = {}
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        GBm, GAm = model_GB(c_r, c_v, lam)
        g = -GAm + 0.5 * GBm
        res[lam] = (GBm, 0.5 * (gb - GBm), g)
        print(f"{'delta' if lam == 0 else f'{lam:g} d':7s} {GAm:+.5f}  {GBm:+.5f}    {0.5 * (gb - GBm):+.5f} +- {0.5 * egb:.5f}"
              f"   {g:+.4f}    {g / g3['bRDA']:+.3f}")
        assert abs(GAm - GA_quad) < 2e-3 * max(1, abs(GA_quad))      # the A part matches by construction
    # claims: no one-centre radius reaches the exact shape; the delta weight is the closest and still short
    Bs = [res[l][0] for l in sorted(res)]
    assert all(x > y for x, y in zip(Bs, Bs[1:]))                     # B_model grows more negative with radius
    assert res[0.0][1] > 6 * 0.5 * egb                               # even delta misses by > 6 sigma
    assert 0.6 < g3["exact"] / g3["bRDA"] < 0.9
    print("\nreference-free symmetric cubic functional (planar): Gamma_3 against -3/4 Int A")
    for lam in (0.0, 1.0, 3.0):
        G3, pred34 = pure_cubic_ratio(c_r, c_v, lam)
        print(f"{'delta' if lam == 0 else f'{lam:g} d':7s} Gamma_3 = {G3:+.6f}   -3/4 Int A = {pred34:+.6f}")
        assert abs(G3 - pred34) < 1e-4 * max(1, abs(G3))
    print(f"exact 2YK: G_B / G_A = {gb / ga:.4f} +- {np.hypot(egb / ga, gb * ega / ga ** 2):.4f} (theorem: 1/2)")
    assert abs(gb / GA_quad - 0.5) < 4 * egb / abs(GA_quad) + 2e-3
    GAf, f3f = fmsa_amplitude_f3()
    print(f"\nFMSA amplitude (engine finite-rank core): G_A = {GAf:+.5f}; kernel-WDA f3: "
          + ", ".join(f"{'delta' if l == 0 else f'{l:g} d'} {v:+.4f}" for l, v in f3f.items()))
    assert abs(f3f[0.0] - 0.5) < 1e-9                                 # delta: 1/2 for any amplitude
    # cDFT_kWDA's self-consistent low-density extrapolation (engine repo 5eeac04bf, lowdensity.txt):
    # f(0) = 0.5000 / 0.178 / -0.713 and (Gamma_bRDA - Gamma_MF)/rho_b^3 -> -2.0591 for the two walls
    assert abs(f3f[1.0] - 0.178) < 2e-3 and abs(f3f[3.0] + 0.713) < 3e-3
    assert abs(-2 * GAf + 2.0591) < 2e-3
    print("PASS  wall_third_virial_shape")
    return gb, egb, res


if __name__ == "__main__":
    main()
