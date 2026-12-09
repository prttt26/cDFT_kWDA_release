"""Extend the archived scRDA bracket to include the uniform density.

Verify the original raw exports and recertify the regenerated point records.
See reports/scRDA-local-derivatives.md, "Uniform continuation on the 100-point archive".
Lean: CDFT.cellRda_unique_bracket_root.
Run: python -B tools/certify_scrda_continuation.py
"""

from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import audit_scrda_polynomials as audit
from certify_scrda_phi import Interval, certify_point, phases, root_certificate, sinc_grid


DIRECT = Path(__file__).resolve().parent/"data/scrda_direct_phi_100.json"
EXPORT_REVISION = "1cab58202"


def export_manifest(package, engine, expected_digest):
    path = package.parent/"layerA/full/full_package_checksums.sha256"
    ref = f"{EXPORT_REVISION}:{path.relative_to(engine).as_posix()}"
    manifest = subprocess.check_output(["git", "-C", engine, "show", ref])
    assert sha256(manifest).hexdigest() == expected_digest
    return {name: checksum for checksum, name in (line.split(None, 1) for line in manifest.decode().splitlines())}


def archived_export(package, engine, point):
    point_id = point["point_id"]
    relative = Path("runs/export")/point_id/f"raw_{point_id}.json"
    path = package.parent/relative
    if path.is_file():
        contents = path.read_bytes()
    else:
        # The four trial exports are tracked in the certification branch.
        ref = f"{EXPORT_REVISION}:{path.relative_to(engine).as_posix()}"
        contents = subprocess.check_output(["git", "-C", engine, "show", ref])
    assert sha256(contents).hexdigest() == point["provenance"]["export_run"]["raw_export_sha256"]
    return relative, contents


def continuation_bracket(point, raw):
    sums = point["a_cell_sums"]
    total = Q(sums["N_exact"]["decimal"])
    mean = total/Q(sums["V_exact"]["decimal"])
    fractions = [Q(species["decimal"])/total for species in sums["Ns_exact"]]
    assert all(x > 0 for x in fractions) and sum(fractions) == 1
    old = point["certification_bracket"]
    a, b = (Q(old[key]["exact"]) for key in ("a", "b"))
    padding = b-a
    lo, hi = min(a, mean)-padding, max(b, mean)+padding
    assert 0 < lo < mean < hi and lo < a < b < hi

    cuts = {lo, hi}
    for species, axis in enumerate(raw["window"]["axes"]):
        for node in axis["nodes"]:
            t = audit.ieee(node)/fractions[species]
            if lo < t < hi:
                cuts.add(t)
    table = raw["tail_table"]
    _, _, step, origin, _ = audit.spline_ray(table, fractions, (lo+hi)/2)
    for species, count in enumerate(table["nodes"]):
        for index in range(count):
            t = (origin[species]+index*step[species])/fractions[species]
            if lo < t < hi:
                cuts.add(t)
    cuts = sorted(cuts)
    return {
        "a": {"exact": str(lo)},
        "b": {"exact": str(hi)},
        "pieces": [{"t_range_exact": [str(x), str(y)]} for x, y in zip(cuts, cuts[1:])],
    }


def verified_archive_records(direct, working, records):
    """Stage pinned exports and verify the numerical inputs for each point."""
    package = Path(direct["package"])
    engine = next(path for path in package.parents if path.name == "cpp")
    pins = export_manifest(package, engine, direct["manifest_sha256"])
    phase, sinc = phases(52), sinc_grid(52)
    working.mkdir()
    for component in ("points", "tables"):
        (working/component).symlink_to(package/component, target_is_directory=True)
    for record in records:
        point_id = record["point"]
        source = package/"points"/f"{point_id}.json"
        blob = source.read_bytes()
        checksum = sha256(blob).hexdigest()
        point = json.loads(blob)
        assert point["point_id"] == point_id
        assert pins[f"points/{point_id}.json"] == record["point_sha256"]
        profile = Path(point["provenance"]["profile"]["path"])
        assert sha256(profile.read_bytes()).hexdigest() == record["profile_sha256"]
        relative, contents = archived_export(package, engine, point)
        assert sha256(contents).hexdigest() == pins[relative.as_posix()]
        raw = json.loads(contents)
        assert audit.ieee(raw["cell"]["x"]) == audit.ieee(point["d_root"]["rhohat_final"]["hex"])
        export = working.parent/relative
        export.parent.mkdir(parents=True)
        export.write_bytes(contents)
        regenerated = checksum != record["point_sha256"]
        if regenerated:
            fresh = certify_point(working, point_id, phase, sinc)
            assert fresh == {**record, "point_sha256": checksum}, (point_id, "direct certificate changed")
        yield record, point, raw, regenerated


def main():
    direct = json.loads(DIRECT.read_text())
    assert direct["PASS"] and len(direct["results"]) == 100
    bounds = []
    recomputed = 0
    with TemporaryDirectory(prefix="cdft-scrda-continuation-") as scratch:
        working = Path(scratch)/"full"
        for record, point, raw, regenerated in verified_archive_records(direct, working, direct["results"]):
            point_id = record["point"]
            recomputed += regenerated
            point["certification_bracket"] = continuation_bracket(point, raw)
            phi = [Interval(*map(Q, pair)) for pair in record["phi_intervals_exact"]]
            result = root_certificate(working, point, phi)
            lower = min(Q(1), Q(result["eta_lower_exact"]))
            bounds.append((lower, point_id))
            print(f"{point_id}: {result['pieces']} pieces, {result['subdivisions']} subintervals, "
                  f"homotopy Jacobian bound approximately {float(lower):.7g}", flush=True)

    assert len(bounds) == 100
    smallest, point = min(bounds)
    print(f"{len(bounds)} continuation brackets certified, {recomputed} regenerated point files independently recertified.")
    print(f"Minimum homotopy Jacobian lower bound is approximately {float(smallest):.8g} at {point}.")
    print("PASS: uniform continuation for the full archive")


if __name__ == "__main__":
    main()
