#!/bin/bash
# Hard wall, T* = 1.5: the density profile of one member at one reservoir density.
# usage: hard_wall.sh BUILD_DIR MEMBER FLUID RHO_B [OUT]
#   MEMBER  MF | bRDA | feWDA | kWDA | kWDAfe
#   FLUID   2yk (the model's two-Yukawa fluid) | lj (energy route with the LJ shell)
#   RHO_B   reservoir density rho*sigma^3; the paper's states are
#           2yk: 0.215633 0.362 0.430538 0.501   lj: 0.213775 ... (see the data record)
# The wall is the hard wall of a slab of width H = 32 sigma, solved with FIRE; rcut = 5 sigma.
set -eu
here=$(cd "$(dirname "$0")" && pwd); . "$here/members.sh"
B=${1:?build dir}; M=${2:?member}; F=${3:?2yk|lj}; RHO=${4:?rho_b}; OUT=${5:-wall_${F}_${RHO}_${M}.dat}
flags=SLIT_$M
"$B/slit" model=fmsa sigma=1 eps=1 tstar=1.5 H=32 rcut=5 wallslab=7 wall=hard solver=fire \
    incore=$F tablenodes=65 rho=$RHO ${!flags} out="$OUT"
