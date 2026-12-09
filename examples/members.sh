# The members of the paper and the flags that select them (sourced by the other scripts).
# Planar program `slit` takes key=value arguments; `mof` takes --flags.  Members with a
# weighted density use the sphere of radius d_i (wdaradius=1 / --wda-radius 1.0).

# slit (hard wall, hard-wall slits)
SLIT_MF="eos=2 dcf=0"
SLIT_bRDA="eos=2 dcf=1"
SLIT_scRDA="eos=0 dcf=3 cellregion=W"
SLIT_feWDA="eos=0 dcf=0 wdashape=sphere wdaradius=1 tailhermite=1"
SLIT_kWDA="eos=2 dcf=2 wdaexact=1 wdashape=sphere wdaradius=1"
SLIT_kWDAfe="eos=0 dcf=2 refree=1 refree_shape=mayer wdashape=sphere wdaradius=1"

# mof (P3 site, IRMOF-1); the mixture kWDAfe is built on kWDA with its N0-min bulk f_K
MOF_MF="--eos 2 --dcf 0"
MOF_bRDA="--eos 2 --dcf 1"
MOF_scRDA="--eos 0 --dcf 3 --cell-exact --fmsa-hermite"
MOF_feWDA="--eos 0 --dcf 0 --wda-shape sphere --wda-radius 1.0 --fmsa-hermite"
MOF_kWDA="--eos 2 --dcf 2 --wdaexact-n0min --wda-shape sphere --wda-radius 1.0"
MOF_kWDAfe="--eos 0 --dcf 2 --refree mayer --wda-shape sphere --wda-radius 1.0"
# variants discussed in the paper and its SI
MOF_kWDA_ray="--eos 2 --dcf 2 --wdaexact-ray --wda-shape sphere --wda-radius 1.0"
MOF_kWDAfe_ray="--eos 0 --dcf 2 --refree mayer --wdaexact-ray --wda-shape sphere --wda-radius 1.0"
MOF_hkWDA8="--eos 2 --dcf 2 --wda-scout 0 --wda-eta .64 --wda-nodes 8 --wda-ray 1 --wda-shape sphere --wda-radius 1.0"
MOF_hkWDAfe8="--eos 0 --dcf 2 --refree mayer --wdaexact-ladder --wda-scout 0 --wda-eta .64 --wda-nodes 8 --wda-ray 1 --wda-shape sphere --wda-radius 1.0"
MOF_kWDAfe_Swwdiag="--eos 0 --dcf 2 --refree ww --wda-shape sphere --wda-radius 1.0"
