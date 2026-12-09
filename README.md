# cDFT_kWDA_release

Source code of the classical density-functional theory (cDFT) programs used in

> R. Pan and J. Wu, *Analytical direct correlation functions in classical density-functional theory:
> FFT-separable FMSA kernels and periodic-cell approximations for mixture adsorption* (in preparation).

Releases of this repository are archived in Zenodo:
[doi:10.5281/zenodo.25023815](https://doi.org/10.5281/zenodo.25023815) (the DOI of all versions;
each version has its own DOI on that page).

The repository holds the two programs of the paper and, in `theory/`, the proofs and exact checks
behind statements of its Supporting Information:

| program | geometry | benchmarks of the paper |
|---|---|---|
| `slit` | planar (one coordinate) | hard wall; hard-wall slits |
| `mof` | three-dimensional periodic cell | attractive site (P3); IRMOF-1 with CH4 + CO2 |

Both programs evaluate the attractive functionals of the paper on a hard-sphere fundamental-measure
reference, with the first-order mean spherical approximation (FMSA) of hard-core
two-Yukawa fluids as the bulk model. The data behind the tables and figures, the analysis and
plotting scripts, and the reference simulations are in a separate data record (Zenodo,
[doi:10.5281/zenodo.25026755](https://doi.org/10.5281/zenodo.25026755)).

## Building

Requirements: CMake >= 3.16, a C++17 compiler, Eigen >= 3.3, FFTW 3 (double precision), and
Python 3 for the example and test scripts (standard library only; `--theory` also needs SymPy and
NumPy).

    cmake -S . -B build
    cmake --build build -j
    tests/verify.sh build            # seconds
    tests/verify.sh build --slow     # adds an IRMOF-1 state, about 4 minutes
    tests/verify.sh build --theory   # adds the SymPy checks of theory/ (needs SymPy and NumPy)

The build uses `-ffp-contract=off -fno-fast-math`, as for every number of the paper. On the
reference build (GCC 13.3 on x86-64, Eigen 3.4.0, FFTW 3.3.10) the fast checks reproduce the
paper's hard-wall profiles bit for bit (kWDAfe within 2e-14). Other compilers or libraries can
change the last digits.

## The members of the paper

`examples/members.sh` lists the flags of every member. `--eos` (`eos=`) chooses the source of
the bulk free energy (2: the mean-field moment, no model; 0: the FMSA energy route), `--dcf`
(`dcf=`) where the kernel is taken (0: the bare potential; 1: the model at the reservoir density;
3: at the self-consistent cell average; 2: at the weighted density). Members with a weighted
density use the sphere of radius d_i.

| member | `slit` | `mof` |
|---|---|---|
| MF | `eos=2 dcf=0` | `--eos 2 --dcf 0` |
| bRDA | `eos=2 dcf=1` | `--eos 2 --dcf 1` |
| scRDA | `eos=0 dcf=3 cellregion=W` | `--eos 0 --dcf 3 --cell-exact --fmsa-hermite` |
| feWDA | `eos=0 dcf=0 tailhermite=1` + sphere | `--eos 0 --dcf 0 --fmsa-hermite` + sphere |
| kWDA | `eos=2 dcf=2 wdaexact=1` + sphere | `--eos 2 --dcf 2 --wdaexact-n0min` + sphere |
| kWDAfe | `eos=0 dcf=2 refree=1 refree_shape=mayer` + sphere | `--eos 0 --dcf 2 --refree mayer` + sphere |

sphere: `wdashape=sphere wdaradius=1` (`slit`), `--wda-shape sphere --wda-radius 1.0` (`mof`).
For one species, `mof` takes `--wdaexact` for kWDA. The variants of the SI (kWDA_ray, kWDAfe_ray,
the ladder members hkWDA-8 and hkWDAfe-8, the diagonal route shape `ww`) are in `members.sh`.
Each program prints its full command line and the settings it resolved at the top of its output.

## Examples

    examples/hard_wall.sh build kWDAfe 2yk 0.430538          # T* = 1.5, H = 32 sigma
    examples/hard_slit.sh build kWDA 2yk 4 0.5190376          # T* = 2.5, H_G = 4 sigma
    examples/p3_site.sh   build MF w1 0.05                    # 158^3 cells, about 6 min
    examples/irmof1.sh    build kWDAfe out asc 1 2 3          # first three states of the isotherm

These scripts use the commands of the paper's runs. Checked with this source against the paper's
archived results: the hard-wall profiles of feWDA, kWDA and kWDAfe (two-Yukawa fluid,
rho_b sigma^3 = 0.430538); the slit loadings of MF, scRDA, feWDA, kWDA and kWDAfe (two-Yukawa fluid,
H_G = 4, rho_b sigma^3 = 0.5190376), equal to all twelve digits of the paper's score table; the P3 profile of MF (w1, eta 0.05),
bit for bit; and IRMOF-1 at 24.91 bar with kWDAfe, whose profile, seeded as in the paper, is bit for
bit the paper's.

`inputs/irmof1/` holds the IRMOF-1 input (rigid 424-atom cell, UFF parameters without charges;
single-site Lennard-Jones CH4 and CO2) and the 50 reservoir densities of the isotherms; `make_input.py` writes the
input for one density. `inputs/p3_site/` holds the inputs of the attractive-site benchmark
(three site depths, three packing fractions, three grids).

## Layout

    cDFT_engine/apps/      slit.cpp, mof.cpp
    cDFT_engine/include/   engine headers (functionals, solvers, weights, bulk-model interface)
    cDFT_engine/src/       engine sources
    cDFT_engine/adapters/  FMSA bulk model, kernels and free-energy tables
    FMSA_model/            closed-form FMSA of hard-core Yukawa mixtures
    HS_FMT/                hard-sphere fundamental-measure theory
    AUTODIFF/              forward-mode jets and the C^3 Hermite tables
    inputs/ examples/ tests/
    theory/                reports, SymPy checks and Lean proofs behind statements of the SI

`SOURCE.md` states how this snapshot was taken from the development repository.

## Theory records

`theory/README.md` lists which statement of the SI each report supports. The SymPy checks run with
`theory/check.sh` (seconds). The Lean proofs form a Lake project in `theory/cDFT_Lean` (Lean 4.33.1,
Mathlib v4.33.1); the README there gives the commands and the environment to install. Some
certification scripts are kept as a record only: they need inputs or engine builds that are not part
of this repository, and their results are in the data record.

## License and citation

Code, including `theory/`: Apache License 2.0 (`LICENSE`). Please cite the paper above; `CITATION.cff` gives the
software citation (Zenodo, doi:10.5281/zenodo.25023815).
