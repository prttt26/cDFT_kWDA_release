"""Replay the archived WB1 and n3-wall curvature on the sector directions.

Run: OPENBLAS_NUM_THREADS=1 python -B tools/audit_scrda_sector_wb1.py
Uses the pinned FMT weight archive, exact tail-sector interval code, and
NumPy for the directional FMT Hessian and energy differences. No engine runs.
See reports/scRDA-local-derivatives.md. Lean: none yet for this replay.
"""

from fractions import Fraction as Q
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from audit_scrda_mass_tangent_curvature import SIZE, frozen_density
from certify_scrda_continuation import DIRECT, verified_archive_records
from certify_scrda_phi import phases, sinc_grid
from certify_scrda_sector_curvature import AXES, read_sector, verify


DATA = DIRECT.parent
FFT_AXES = (-3, -2, -1)
WALL_STIFFNESS = 80
WALL_THRESHOLD = .7


def fmt_weights():
    provenance = json.loads((DATA/"fmt_production_provenance.json").read_text())
    article = provenance["modes"]["mof52"]
    raw = (DATA/article["file"]).read_bytes()
    assert sha256(raw).hexdigest() == article["sha256"]
    radius = np.array([float.fromhex(s)/2 for s in provenance["full_precision_input"]["mof_diameters_hex"]])
    with np.load(BytesIO(raw), allow_pickle=False) as spectra:
        w2, w3 = spectra["weights"].transpose(1, 0, 2, 3, 4)
        k = spectra["wavevectors"]
    assert k[SIZE//2] > 0
    k_component = (k[:, None, None], k[None, :, None], k[:SIZE//2+1][None, None, :])
    distance = 4*np.pi*radius[:, None, None, None]
    nv2 = np.array([-1j*q*w3 for q in k_component])
    symbols = np.concatenate(([w2/(distance*radius[:, None, None, None]), w2/distance, w2, w3],
                              nv2/distance, nv2))
    step = float.fromhex(re.search(r" h=(\S+)", article["header"])[1])
    return symbols, step


def weighted_densities(symbols, rho):
    rhohat = np.fft.rfftn(rho, axes=FFT_AXES)
    return np.fft.irfftn(np.einsum("aixyz,ixyz->axyz", symbols, rhohat),
                        s=(SIZE,)*3, axes=FFT_AXES)


def wb1_aux(x):
    """Use the convergent White Bear I series, including at vacuum."""
    assert np.max(np.abs(x)) < .8
    t0 = t1 = t2 = 0.
    for degree in range(128, -1, -1):
        coeff = 1/((degree+1)*(degree+2)) if degree else 0.
        t2, t1, t0 = x*t2+2*t1, x*t1+t0, x*t0+coeff
    a = 1/(1-x)
    c = (a*a+(t0+.5)*a)/(36*np.pi)
    c1 = (2*a**3+t1*a+(t0+.5)*a*a)/(36*np.pi)
    c2 = (6*a**4+t2*a+2*t1*a*a+2*(t0+.5)*a**3)/(36*np.pi)
    return a, c, c1, c2


def wb1_curvature(n, d):
    n0, n1, n2, x = n[:4]
    d0, d1, d2, dx = d[:4]
    v1, v2, e1, e2 = n[4:7], n[7:], d[4:7], d[7:]
    a, c, c1, c2 = wb1_aux(x)
    dot = lambda u, v: np.einsum("axyz,axyz->xyz", u, v)
    q = n1*n2-dot(v1, v2)
    dq = d1*n2+n1*d2-dot(e1, v2)-dot(v1, e2)
    ddq = 2*(d1*d2-dot(e1, e2))
    r = n2**3-3*n2*dot(v2, v2)
    dr = 3*d2*(n2*n2-dot(v2, v2))-6*n2*dot(v2, e2)
    ddr = 6*n2*d2*d2-12*d2*dot(v2, e2)-6*n2*dot(e2, e2)
    phi = (-n0*np.log1p(-x)+q*a+r*c).sum()
    curve = (2*d0*a*dx+n0*(a*dx)**2+ddq*a+2*dq*a*a*dx+2*q*a**3*dx**2
             +ddr*c+2*dr*c1*dx+r*c2*dx**2).sum()
    wall = np.exp(WALL_STIFFNESS*(x-WALL_THRESHOLD))
    return phi, curve, wall.sum(), (wall*(WALL_STIFFNESS*dx)**2).sum()


def replay(point, raw, symbols, step):
    rho = frozen_density(point)
    profile = Path(point["provenance"]["profile"]["path"])
    log = profile.with_name(f"log{profile.stem[2:]}.txt").read_text()
    assert "HS_functional = 0 (White-Bear I), HS_form = 0 (vector)" in log
    assert "--n3-wall 0.7 80 " in log.splitlines()[0]
    assert float.fromhex(raw["grid"]["dx"]) == step
    volume = Q(float.fromhex(point["a_cell_sums"]["cell_measure"]["hex"]))
    mass = Q(point["a_cell_sums"]["Ns_exact"][1]["decimal"])
    mask, fraction = read_sector(rho[1], AXES[point["point_id"]], mass, volume)
    rho_direction = np.zeros_like(rho)
    rho_direction[1] = rho[1]*(mask-float(fraction))
    n = weighted_densities(symbols, rho)
    d = weighted_densities(symbols, rho_direction)
    logged_n3 = float(re.search(r"max n3 ([0-9.eE+-]+)", log)[1])
    assert abs(float(n[3].max())-logged_n3) < 6e-7

    energy, phi, wall_energy, wall = wb1_curvature(n, d)
    amplitude = .00025
    plus = wb1_curvature(n+amplitude*d, d)
    minus = wb1_curvature(n-amplitude*d, d)
    direct = (np.array(plus)[[0, 2]]+np.array(minus)[[0, 2]]-2*np.array([energy, wall_energy]))/amplitude**2
    norm = float(volume/(mass*fraction*(1-fraction)))
    np.testing.assert_allclose(direct*norm, np.array([phi, wall])*norm, atol=3e-6, rtol=2e-5)
    return norm*phi, norm*wall


def main():
    symbols, step = fmt_weights()
    direct_bytes = DIRECT.read_bytes()
    direct = json.loads(direct_bytes)
    report = json.loads(gzip.decompress((DATA/"scrda_derivative_100.json.gz").read_bytes()))
    assert report["direct_certificate_sha256"] == sha256(direct_bytes).hexdigest()
    jets = {r["point"]: r for r in report["results"] if r["status"] == "regular_local_C2"}
    records = [r for r in direct["results"] if r["point"] in AXES]
    assert len(records) == len(AXES) and set(AXES) <= jets.keys()
    phase, sinc = phases(SIZE), sinc_grid(SIZE)
    with TemporaryDirectory(prefix="cdft-scrda-wb1-") as scratch:
        working = Path(scratch)/"full"
        for rec, point, raw, _ in verified_archive_records(direct, working, records):
            pid = rec["point"]
            phi, wall = replay(point, raw, symbols, step)
            _, _, total = verify(working, rec, point, raw, jets[pid], phase, sinc)
            low, high = float(total.lo)+phi+wall, float(total.hi)+phi+wall
            print(f"{pid}: WB1 {phi:+.8g} wall {wall:+.8g} combined ~ [{low:+.8g}, {high:+.8g}]", flush=True)
            assert low > .5
    print("PASS: WB1 and wall replay on all six archived directions")


if __name__ == "__main__":
    main()
