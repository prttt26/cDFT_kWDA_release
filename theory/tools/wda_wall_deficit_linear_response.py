#!/usr/bin/env python3
"""Linear-response decomposition of the kernel-WDA hard-wall deficit f.

Report: reports/wda-wall-deficit-linear-response.md
Run:    OMP_NUM_THREADS=1 python3 tools/wda_wall_deficit_linear_response.py
        (add --regenerate SCRATCH_DIR to re-solve the profiles with the frozen slit)

Engine side (read only).  research/cDFT_WDA_weight/data/wall_mechanism measured
    f = (Gamma_kWDA - Gamma_MF) / (Gamma_bRDA - Gamma_MF)
on a hard wall at the four T* = 1.5 2YK states, for eos=2 dcf=2 wdafinite=1 with a delta
weight and spheres of radius lambda d.  The three rungs differ only in the quadratic tail
term about rho_b (src/functional.cpp, "the RDA tail free energy"):
    MF    1/2 Int dr K_MF dr,            K_MF = beta u on (R, r_cut)
    bRDA  1/2 Int dr K(rho_b) dr
    kWDA  1/2 Int dr(r) [K(rhobar(r)) * dr](r),   dr = rho - rho_b over the whole box,
and every rung has the same reservoir beta mu, so fixed mu is fixed rho_b.
K(r; rho) - K_MF(r) = -c1_core(r; rho) = -sum_p g_p(rho) H_p(r) on r < R, every g_p carrying an
explicit rho (FMSA_model/c1_finite_rank.hpp), so the beyond-mean-field kernel vanishes at rho = 0.

Model side.  With v_X = delta(F_X - F_MF)/delta rho evaluated on a profile and
a(z) = d rho_MF(z)/d beta mu (symmetry of the response function), first order gives
    Gamma_X - Gamma_MF = -Int a(z) v_X(z) dz.
v is split by pair type: fluid-fluid; fluid-wall with the fluid member's g(rhobar); fluid-wall
with the wall member's g(rhobar_wall); the lambda' (self-consistency) term with its bracket in
fluid or wall cells.  The kernel is the Python twin of the engine's finite-rank FMSA kernel
(YK_tail_FMSA/code/fmsa_dcf/src/fmsa_kernel_finite_rank.py, read only), checked here against the
engine's printed K0 at six densities.

This is first-order perturbation theory on one 1D hard wall, four states, one temperature.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tools" / "data" / "wda_wall_deficit_profiles.npz"
KERNEL_SRC = Path("<home>/YK_tail_FMSA/code/fmsa_dcf/src")
SLIT = Path("<cpp>/research/cDFT_WDA_weight/bin/slit_cb6b9a5f1")  # rebuilt 2026-11-14 from cb6b9a5f1; same sha
SLIT_SHA = "d079bca59399f326"          # research/cDFT_WDA_weight/data/wall_paper/README.md
D = 0.96449377                          # BH diameter at T* = 1.5 (slit banner)
DZ = 0.02
STATES = [("state2", 0.215449), ("state3", 0.361748), ("state4", 0.430025), ("state5", 0.501307)]
WEIGHTS = [("delta", 0.0), ("r0.25", 0.25), ("r0.5", 0.5), ("r0.75", 0.75), ("r1", 1.0),
           ("r1.5", 1.5), ("r2", 2.0), ("r3", 3.0)]
BASE = ("model=fmsa sigma=1 eps=1 tstar=1.5 H=32 rcut=5 wallslab=7 wall=hard solver=fire "
        "incore=2yk tablenodes=65")
K0_RHO = [1e-6, 1e-3, 0.215449, 0.361748, 0.430025, 0.501307]


def run_slit(args, out):
    txt = subprocess.run(f"{SLIT} {BASE} {args} out={out}", shell=True, capture_output=True,
                         text=True, check=True).stdout
    gamma = float(re.search(r"Gamma = ([-0-9.eE+]+)", txt).group(1))
    mu = float(re.search(r"reservoir beta mu = ([-0-9.eE+]+)", txt).group(1))
    return np.loadtxt(out)[:, 1], gamma, mu


def regenerate(scratch):
    assert hashlib.sha256(SLIT.read_bytes()).hexdigest().startswith(SLIT_SHA), "frozen slit hash"
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {"slit_sha256_prefix": SLIT_SHA, "base": BASE, "states": {}}
    for st, rb in STATES:
        runs = {"MF": f"rho={rb:.6f} eos=2 dcf=0", "bRDA": f"rho={rb:.6f} eos=2 dcf=1",
                "MF_p": f"rho={rb * (1 + 1e-4):.10f} eos=2 dcf=0",
                "MF_m": f"rho={rb * (1 - 1e-4):.10f} eos=2 dcf=0"}
        for lab, lam in WEIGHTS:
            shape = "wdashape=delta" if lam == 0 else f"wdashape=sphere wdaradius={lam:g}"
            runs["kWDA_" + lab] = f"rho={rb:.6f} eos=2 dcf=2 wdafinite=1 {shape}"
        meta["states"][st] = {}
        for lab, a in runs.items():
            prof, g, mu = run_slit(a, scratch / f"{st}_{lab}.dat")
            arrays[f"{st}/{lab}"] = prof
            meta["states"][st][lab] = {"args": a, "Gamma": g, "beta_mu": mu}
    k0 = {}
    for rho in K0_RHO:
        txt = subprocess.run(f"{SLIT} model=fmsa sigma=1 eps=1 tstar=1.5 rho={rho} bulkonly=1 H=8 "
                             "incore=2yk rcut=5 tablenodes=65 eos=2 dcf=2 wdafinite=1 wdashape=sphere "
                             "wdaradius=1.0", shell=True, capture_output=True, text=True).stdout
        m = re.search(r"M\[00\] = ([-0-9.]+) +rda kernel integral K0\[00\] = ([-0-9.]+)", txt)
        k0[repr(rho)] = {"M00": float(m.group(1)), "K0": float(m.group(2))}
    meta["K0"] = k0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, meta=json.dumps(meta), **arrays)
    print("wrote", DATA)


class Kernel:
    def __init__(self):
        sys.path.insert(0, str(KERNEL_SRC))
        from fmsa_double_prop import FMSA_double_prop
        from fmsa_kernel_finite_rank import FiniteRankKernel, pieces_eval
        ref = FMSA_double_prop(np.array([1.0]), np.array([1.0]), np.array([1.0]), 0.2, 1.5,
                               n_tails=2, input_type='lj', d_pure=np.array([D]), verbose=False)
        self.frk = FiniteRankKernel(ref)
        self.R = float(self.frk.R[0, 0])
        self.P = len(self.frk.keys)
        rf = np.linspace(0, self.R, 200001)[1:]
        self.Q = []
        for key in self.frk.keys:      # planar projection of -H_p, cell averaged
            cp = pieces_eval(key.core[(0, 0)], rf)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(rf))])
            tail = c[-1] - c
            self.Q.append(stencil(lambda s: -np.interp(s, rf, tail, left=tail[0], right=0.0), self.R))
        self.Q = np.array(self.Q)
        self.H0 = self.frk.chat_core(np.array([1e-4]))[:, 0, 0, 0]

    def g(self, rho):
        return np.array(self.frk.g(np.asarray(rho)[:, None])).reshape(self.P, -1)

    def dg(self, rho):
        return self.frk.dg(np.asarray(rho)[:, None]).reshape(self.P, -1)


SUB = np.linspace(-0.5, 0.5, 41)


def stencil(fun, rmax):
    m = int(np.ceil(rmax / DZ)) + 1
    return np.array([np.mean(fun(np.abs(n * DZ + SUB * DZ))) for n in range(m)])


def conv(st, f):
    out = st[0] * f
    for n in range(1, len(st)):
        out = out + st[n] * (np.roll(f, n) + np.roll(f, -n))
    return out * DZ


def sphere_stencil(lam):
    rw = lam * D
    st = stencil(lambda s: np.where(s < rw, 3 * (rw ** 2 - s ** 2) / (4 * rw ** 3), 0.0), rw)
    return st / ((st[0] + 2 * st[1:].sum()) * DZ)


def first_variations(K, rho, rb, lam):
    wall = rho == 0.0
    d = rho - rb
    dw, df = np.where(wall, d, 0.0), np.where(wall, 0.0, d)
    if lam == 0:
        rbar, smear = rho, (lambda f: f)
    else:
        ws = sphere_stencil(lam)
        rbar, smear = conv(ws, rho), (lambda f: conv(ws, f))
    gb = K.g([rb]).ravel()
    g, dg = K.g(rbar), K.dg(rbar)
    QW = np.array([conv(K.Q[p], dw) for p in range(K.P)])
    QF = np.array([conv(K.Q[p], df) for p in range(K.P)])
    lp = 0.5 * np.sum(dg * (QF + QW), 0) * d
    v = {"b_ff": np.sum(gb[:, None] * QF, 0), "b_fw": np.sum(gb[:, None] * QW, 0),
         "k_ff": 0.5 * np.sum(g * QF, 0) + 0.5 * np.sum([conv(K.Q[p], g[p] * df) for p in range(K.P)], 0),
         "k_fw_own": 0.5 * np.sum(g * QW, 0),
         "k_fw_wall": 0.5 * np.sum([conv(K.Q[p], g[p] * dw) for p in range(K.P)], 0),
         "k_lp_fluid": smear(np.where(wall, 0.0, lp)), "k_lp_wall": smear(np.where(wall, lp, 0.0))}
    return v, wall


KPARTS = ("k_ff", "k_fw_own", "k_fw_wall", "k_lp_fluid", "k_lp_wall")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", metavar="SCRATCH_DIR")
    args = ap.parse_args()
    if args.regenerate:
        regenerate(args.regenerate)
    z = np.load(DATA)
    meta = json.loads(str(z["meta"]))
    K = Kernel()

    # 1. the Python kernel is the engine's: core moment against K0 - M00
    worst = 0.0
    for rho, row in meta["K0"].items():
        mom = float(np.sum(K.g([float(rho)]).ravel() * K.H0))
        worst = max(worst, abs((row["K0"] - row["M00"]) + mom))
    print(f"kernel check: max |(K0 - M00)_engine - (-c1 core moment)_python| = {worst:.1e} over {len(meta['K0'])} densities")
    assert worst < 1e-7
    planar = np.max(np.abs((K.Q[:, 0] + 2 * K.Q[:, 1:].sum(1)) * DZ + K.H0))
    assert planar < 1e-5, planar

    print("\nstate  weight  f_eng  f_LR   | phi_fw    ff   fw_own fw_wall lp_fluid lp_wall  (shares of the LR bRDA shift)")
    res = {}
    for st, rb in STATES:
        M = meta["states"][st]
        G = {k: v["Gamma"] for k, v in M.items()}
        mu = {k: v["beta_mu"] for k, v in M.items()}
        assert len({round(x, 9) for k, x in mu.items() if k not in ("MF_p", "MF_m")}) == 1
        a = (z[f"{st}/MF_p"] - z[f"{st}/MF_m"]) / (mu["MF_p"] - mu["MF_m"])
        rmf = z[f"{st}/MF"]
        for lab, lam in WEIGHTS:
            f_eng = (G["kWDA_" + lab] - G["MF"]) / (G["bRDA"] - G["MF"])
            v, wall = first_variations(K, rmf, rb, lam)
            I = {k: -np.sum(a * np.where(wall, 0.0, x)) * DZ for k, x in v.items()}
            b = I["b_ff"] + I["b_fw"]
            s = {k: I[k] / b for k in KPARTS}
            f_lr = sum(s.values())
            res[(st, lab)] = dict(f_eng=f_eng, f_lr=f_lr, phi=I["b_fw"] / b, **s,
                                  dG_eng=G["bRDA"] - G["MF"], dG_lr=b)
            print(f"{st} {lab:6s} {f_eng:6.3f} {f_lr:6.3f}  | {I['b_fw'] / b:6.3f} {s['k_ff']:+6.3f} {s['k_fw_own']:+6.3f} "
                  f"{s['k_fw_wall']:+6.3f}  {s['k_lp_fluid']:+6.3f}  {s['k_lp_wall']:+6.3f}")

    # 2. the claims of the report
    for st, _ in STATES:
        dl = res[(st, "delta")]
        assert abs(dl["k_fw_wall"]) < 1e-14 and abs(dl["k_lp_wall"]) < 1e-14     # g(0) = 0 exactly
        for lab, _ in WEIGHTS:
            assert abs(res[(st, lab)]["f_lr"] - res[(st, lab)]["f_eng"]) < 0.08
        lw = [res[(st, lab)]["k_lp_wall"] for lab, _ in WEIGHTS]
        assert all(x > y for x, y in zip(lw, lw[1:]))                              # grows with radius
        drop = res[(st, "r3")]["f_lr"] - dl["f_lr"]
        share = res[(st, "r3")]["k_lp_wall"] / drop
        print(f"{st}: f_LR(3d) - f_LR(delta) = {drop:+.3f}, of which the wall-side lambda' term {share:.0%}")
        assert drop < 0 and share > 0.85                                           # it carries the drop
    phis = [res[(st, "delta")]["phi"] for st, _ in STATES]
    assert all(x < y for x, y in zip(phis, phis[1:]))                              # phi rises with density
    worst_abs = max(abs(r["dG_lr"] / r["dG_eng"] - 1) for r in res.values())
    print(f"\nLR underestimates |Gamma_bRDA - Gamma_MF| by up to {100 * worst_abs:.0f} %; "
          f"max |f_LR - f_eng| = {max(abs(r['f_lr'] - r['f_eng']) for r in res.values()):.3f}")
    print("PASS  wda_wall_deficit_linear_response (first order, one wall, four states)")


if __name__ == "__main__":
    main()
