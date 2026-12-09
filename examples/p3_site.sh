#!/bin/bash
# P3 attractive site: one sphere of the fluid's size at the centre of a 30 A box, 313.15 K.
# usage: p3_site.sh BUILD_DIR MEMBER WELL ETA [GRID] [OUT]
#   MEMBER  MF | bRDA | scRDA | feWDA | kWDA | kWDAfe
#   WELL    w1 | w2 | w3 (site depth);  ETA 0.05 | 0.10 | 0.24 (reservoir packing fraction)
#   GRID    g158 (default, the paper's grid) | g202 | g122
set -eu
here=$(cd "$(dirname "$0")" && pwd); . "$here/members.sh"
B=${1:?build dir}; M=${2:?member}; W=${3:?w1|w2|w3}; E=${4:?eta}; G=${5:-g158}
OUT=${6:-p3_${M}_${W}_eta${E}_${G}.profile}
in=$here/../inputs/p3_site/in_p3_${W}_eta${E}_${G}.dat
# members without a weighted density read the input without a weight block
case $M in MF|bRDA|scRDA) in=$here/../inputs/p3_site/in_p3_rda_${W}_eta${E}_${G}.dat ;; esac
flags=MOF_$M
# one species: kWDA needs no mixture bulk choice
[ "$M" = kWDA ] && MOF_kWDA="--eos 2 --dcf 2 --wdaexact --wda-shape sphere --wda-radius 1.0"
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} "$B/mof" "$in" ${!flags} --bulk 1 \
    --framework-cut 12.916 --hs 0 --n3-wall 0.7 80 --tol 1e-6 --tp-rdf "$OUT"
