# Theory records behind statements of the SI

Some statements of the paper's Supporting Information rest on proofs and exact computer algebra
rather than on cDFT runs. This folder holds the reports that state and derive them, with the SymPy
checks, the Lean proofs and the certification scripts, copied from the project's theory repository.
File paths are those of the theory repository, so the links between reports and code resolve.

| SI place | report | revision |
|---|---|---|
| sec. grids, after Table S5 (Hermite table error: exact cell remainder; third partials at 6400 in-cell points within 8.6e-7 of interval enclosures) | `reports/wda-hermite-derivative-remainder.md` | 8d1bc0a |
| sec. wall_extra, "What planar profiles determine" | `reports/wall-slit-kernel-identifiability.md`, `reports/wda-planar-null.md`, `reports/wda-projection-rank.md` | 8d1bc0a |
| sec. wall_extra, "Low-density limit at a hard wall" | `reports/wall-adsorption-cubic.md`, `reports/wall-third-virial-{shape,offset,hs,tail,crossing,full}.md` | 8d1bc0a |
| sec. scrda_conventions (root continuation on the 100 archived IRMOF-1 profiles; curvature of the four high-loading states) | `reports/scRDA-local-derivatives.md` | 544e7f2 (research branch scrda-bracket-selection) |

Only the reports listed are included; their links to other reports of the theory repository, and
to Chinese-language twins (removed), do not resolve here.

## SymPy checks

Requirements: Python 3 with SymPy and NumPy (tested: Python 3.12, SymPy 1.13, NumPy 1.26).

    theory/check.sh                  # about 15 s; or: tests/verify.sh BUILD_DIR --theory

This runs the eleven checks in `sympy/` and two in `research_notes/`; each must print PASS. Four of
them read the archived certificates in `tools/data/` (low-density wall coefficients and the slit
overlap, 214 KB together with the sign certificate), check them against the SHA-256 of the scripts
that produced them and recheck their exact bookkeeping. The certificates themselves are produced by
`tools/certify_wall_*.py`, which compile `tools/wall_third_virial_sign_sum.cpp` with the system C++
compiler and take much longer.

## Lean proofs

`cDFT_Lean/` is a Lake project holding the thirteen modules cited by the reports and the modules they
import; `research_notes/*/*.lean` are three further proof files that import Mathlib (and, for
`outward_bracket.lean`, the project's `CDFT.CellRdaContinuation`).

Requirements: [elan](https://github.com/leanprover/elan) (the Lean version manager), which installs
the toolchain named in `cDFT_Lean/lean-toolchain` (Lean 4.33.1); Mathlib v4.33.1 and its
dependencies, pinned in `lake-manifest.json`, are fetched by Lake. The Mathlib build cache needs
about 8 GB of disk.

    cd theory/cDFT_Lean
    lake exe cache get          # download the prebuilt Mathlib (otherwise Lake compiles it, hours)
    lake build                  # the CDFT library: the thirteen modules
    lake env lean ../research_notes/fewda-slit/HermiteWeightedRemainder.lean
    lake env lean ../research_notes/scrda-bracket-selection/frozen_curvature_transfer.lean
    lake env lean ../research_notes/scrda-bracket-selection/outward_bracket.lean

Before release this project, with the same Mathlib, built without error and the three files
checked without error; no file uses `sorry` or declares an axiom. Mathlib was taken from an existing
build of the same version, so `lake exe cache get` itself was not exercised.

## Kept as a record only

* `tools/*scrda*.py`, `research_notes/scrda-bracket-selection/check_reduced_hessian_rank.py`: the
  scRDA certificates. Their inputs are exports of the archived engine profiles and kernel tables
  (`<cpp>/results/irmof1_ch4_co2_313K/scrda_cert_inputs/`, not included); their results, with the
  SHA-256 of every input and script, are in the paper's data record (`08_theory/tools/data/`).
* `research_notes/fewda-slit/check_hermite_arithmetic.py`, `check_hermite_midpoints.py`,
  `check_engine_hermite_samples.py`, `check_kwdafe_stored_fourth.py` and the `probe_*.cpp` files read
  captures of the engine's Hermite tables or link against the development engine.
* `tools/wall_third_virial_shape.py`, `tools/wda_wall_deficit_linear_response.py`: Monte Carlo and
  linear-response computations that need the FMSA kernel source and a slit binary of the development
  repository.

Absolute paths of the machine on which the records were made are replaced by `<cpp>` (the
development repository of the engine) and `<home>`. The reports mention the working sessions and
development-repository revisions of the time; they are kept as written.
