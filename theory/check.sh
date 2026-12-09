#!/bin/bash
# Run the exact-arithmetic checks of the theory records (Python 3 with SymPy and NumPy).
# usage: theory/check.sh            (about half a minute)
set -u
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fail=0
for f in sympy/*.py research_notes/fewda-slit/check_hermite_remainder.py \
         research_notes/scrda-bracket-selection/check_outward_bracket.py; do
    if out=$(python3 "$f" 2>&1) && printf '%s\n' "$out" | tail -n 1 | grep -q '^PASS'; then
        echo "PASS  $f"
    else
        echo "FAIL  $f"; printf '%s\n' "$out" | tail -n 5 | sed 's/^/      /'; fail=1
    fi
done
[ $fail = 0 ] && echo "theory checks passed" || echo "SOME THEORY CHECKS FAILED"
exit $fail
