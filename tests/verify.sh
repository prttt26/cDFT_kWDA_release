#!/bin/bash
# Check a build against results of the paper.
# usage: tests/verify.sh BUILD_DIR [--slow] [--theory]
#   fast (seconds): hard wall, two-Yukawa fluid, T* = 1.5, rho_b sigma^3 = 0.430538, members
#       feWDA, kWDA, kWDAfe; the profiles must equal the paper's to 1e-12 (they were bit-identical,
#       kWDAfe within 2e-14, on the reference build: GCC 13.3, x86-64, Eigen 3.4, FFTW 3.3.10).
#   --slow (about 4 min): IRMOF-1, CH4 + CO2, 313.15 K, 24.91 bar (axis point 17), kWDAfe from a
#       cold start; the excess molecules per cell must agree with the paper's (seeded) values,
#       CH4 16.615215 and CO2 68.249374, to 1e-5 relative (the solver tolerance).
#   --theory (about 15 s, needs SymPy and NumPy): the exact-arithmetic checks of theory/ (theory/check.sh).
set -u
here=$(cd "$(dirname "$0")" && pwd)
B=$(cd "${1:?usage: verify.sh BUILD_DIR [--slow] [--theory]}" && pwd); shift
SLOW=; THEORY=
for a in "$@"; do case $a in --slow) SLOW=--slow;; --theory) THEORY=1;; *) echo "unknown option $a"; exit 2;; esac; done
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
fail=0
for m in feWDA kWDA kWDAfe; do
    "$here/../examples/hard_wall.sh" "$B" "$m" 2yk 0.430538 "$work/$m.dat" > "$work/$m.log" 2>&1
    python3 - "$work/$m.dat" "$here/reference/wall_2yk_0.430_$m.dat" "$m" <<'PY' || fail=1
import sys
def load(p):
    return [[float(x) for x in l.split()] for l in open(p) if l.strip() and not l.startswith('#')]
a, b, m = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
assert len(a) == len(b), f"{m}: {len(a)} rows, reference {len(b)}"
d = max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))
ok = d <= 1e-12
print(f"hard wall 2yk 0.430538 {m:7s} max |rho - rho_paper| = {d:.2e}  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
if [ "$SLOW" = --slow ]; then
    . "$here/../examples/members.sh"
    python3 "$here/../inputs/irmof1/make_input.py" 3.075097573516e-04 "$work/in_17.dat"
    ( cd "$work" && OMP_NUM_THREADS=1 "$B/mof" in_17.dat $MOF_kWDAfe --bulk 1 --framework-cut 12.916 \
        --hs 0 --n3-wall 0.7 80 --tol 1e-5 > mof17.log 2>&1 )
    python3 - "$work/mof17.log" <<'PY' || fail=1
import re, sys
t = open(sys.argv[1]).read()
n = [float(x) for x in re.findall(r"^ +\[\d\] ([+-][0-9.]+) molecules", t, re.M)[:2]]
ref = [16.615215, 68.249374]
if 'CONVERGED' not in t or len(n) != 2:
    print("IRMOF-1 pt17 kWDAfe: no converged solution  FAIL"); sys.exit(1)
r = max(abs(x - y) / y for x, y in zip(n, ref))
ok = r <= 1e-5
print(f"IRMOF-1 24.91 bar kWDAfe  CH4 {n[0]:.6f} CO2 {n[1]:.6f}  max rel. dev. {r:.1e}  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
fi
if [ -n "$THEORY" ]; then "$here/../theory/check.sh" || fail=1; fi
[ $fail = 0 ] && echo "all checks passed" || echo "SOME CHECKS FAILED"
exit $fail
