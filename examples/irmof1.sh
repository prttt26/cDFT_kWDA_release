#!/bin/bash
# IRMOF-1, CH4 + CO2 at 313.15 K: an isotherm of one member as a continuation along the
# paper's 50-density axis, each state seeded by the previous converged profile.
# usage: irmof1.sh BUILD_DIR MEMBER OUTDIR [asc|desc] [POINTS...]
#   MEMBER  any MOF_* name of members.sh (MF, bRDA, scRDA, feWDA, kWDA, kWDAfe, ...)
#   POINTS  axis indices 1..50 (default: all, in the order of the leg)
# Writes OUTDIR/MEMBER_LEG.raw with one row per state:
#   rho_b status n_CH4 n_CO2 seconds betaOmega  (excess molecules per unit cell)
# and OUTDIR/MEMBER/LEG/{logNN.txt,ptNN.rho}.  52^3 cells; one state takes about 0.5-5 min.
set -u
here=$(cd "$(dirname "$0")" && pwd); . "$here/members.sh"
B=${1:?build dir}; M=${2:?member}; OUT=${3:?outdir}; LEG=${4:-asc}; shift 4 2>/dev/null || shift $#
flags=MOF_$M
FIXED="--bulk 1 --framework-cut 12.916 --hs 0 --n3-wall 0.7 80 --tol 1e-5"
mapfile -t RHO < <(awk '!/^#/ && NF {print $1}' "$here/../inputs/irmof1/axis50.dat")
N=${#RHO[@]}
if [ $# -gt 0 ]; then order="$*"; elif [ "$LEG" = asc ]; then order=$(seq 1 $N); else order=$(seq $N -1 1); fi
dir=$OUT/$M/$LEG; mkdir -p "$dir"; raw=$OUT/${M}_$LEG.raw
echo "# $M $LEG: $B/mof in_NN.dat ${!flags} $FIXED [--load-rho previous] --save-rho ptNN.rho" > "$raw"
prev=""
for n in $order; do
    pt=$(printf '%02d' "$n"); rho=${RHO[$((n-1))]}
    python3 "$here/../inputs/irmof1/make_input.py" "$rho" "$dir/in_$pt.dat"
    seed=""; [ -n "$prev" ] && seed="--load-rho $prev"
    ( cd "$dir" && OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} "$B/mof" "in_$pt.dat" ${!flags} $FIXED $seed \
        --save-rho "pt$pt.rho" > "log$pt.txt" 2>&1 )
    log=$dir/log$pt.txt
    st=$(grep -oE "CONVERGED|DID NOT CONVERGE" "$log" | head -1)
    n0=$(grep -oE "^ +\[0\] [+-][0-9.]+ molecules" "$log" | grep -oE "[+-][0-9.]+" | head -1)
    n1=$(grep -oE "^ +\[1\] [+-][0-9.]+ molecules" "$log" | grep -oE "[+-][0-9.]+" | head -1)
    sec=$(grep -oE "[A-Za-z]+ iterations, [0-9.]+ s" "$log" | grep -oE "[0-9.]+ s" | grep -oE "[0-9.]+" | head -1)
    om=$(grep -E "^\s*betaOmega\s+[-+0-9.eE]+\s*$" "$log" | awk '{print $2}' | tail -1)
    if [ "$st" = CONVERGED ]; then prev=$dir/pt$pt.rho; s=ok; else s=fail; fi
    echo "$rho $s ${n0:-nan} ${n1:-nan} ${sec:-nan} ${om:-nan}" | tee -a "$raw"
done
