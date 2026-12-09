#!/bin/bash
# Hard-wall slit, T* = 2.5: the profile in a slit of accessible width H_G at one reservoir density.
# usage: hard_slit.sh BUILD_DIR MEMBER FLUID H_G RHO_B [OUT]
#   MEMBER  MF | bRDA | scRDA | feWDA | kWDA | kWDAfe
#   FLUID   lj (cut and shifted at 3 sigma, rcut=3) | 2yk (cut at 5 sigma, rcut=5)
#   H_G     2 3 4 6 12; the program's H is H_G + 0.031475 (the hard-wall offset of the GCMC geometry)
# The per-state reservoir densities and the exact commands of every run are in the data record.
set -eu
here=$(cd "$(dirname "$0")" && pwd); . "$here/members.sh"
B=${1:?build dir}; M=${2:?member}; F=${3:?lj|2yk}; HG=${4:?H_G}; RHO=${5:?rho_b}
OUT=${6:-slit_${F}_H${HG}_${RHO}_${M}.dat}
H=$(python3 -c "print($HG + 0.031475)")
RC=3; [ "$F" = 2yk ] && RC=5
flags=SLIT_$M
"$B/slit" model=fmsa sigma=1 eps=1 tstar=2.5 solver=newton incore=$F rcut=$RC wall=hard \
    rho=$RHO H=$H ${!flags} out="$OUT"
