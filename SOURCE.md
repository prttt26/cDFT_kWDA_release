# How this snapshot was taken

The sources are a subset of the development repository of the cDFT engine at commit
`c84821c648bb5cb1e413f401b88073380813e462` (2026-11-30), which contains every code change
used by the paper. No source file was edited; only the selection and the build files are new.

1. The development tree (`cDFT_engine`, `HS_FMT`, `FMSA_model`, `AUTODIFF`) was configured and the
   targets `slit` and `mof` were built with compiler dependency output (`-MD`).
2. The files named in those dependency lists were copied with their relative paths.
3. Three optional bulk-model back ends that no result of the paper uses were left out: the
   self-consistent Ornstein-Zernike approximation (SCOZA), the exact mean spherical approximation and
   the numerical Ornstein-Zernike solver. The programs compile them only under `CDFT_HAVE_SCOZA`,
   `CDFT_HAVE_MSA_EXACT` and `CDFT_HAVE_OZ`, which this build does not define; the corresponding
   `--bulk` choices are therefore unavailable.
4. `CMakeLists.txt` replaces the development build, which also drives the test, formal-verification
   and benchmark suites. The compiler flags of the libraries and programs are those of the
   development build.

Check: `slit` and `mof` from this tree and from the full development build gave bit-identical output
on the hard-wall states of `tests/verify.sh`; the results listed under "Examples" in `README.md`
match the paper's archived runs, which were made with frozen builds of earlier commits of the same
repository.

Source comments keep the development history (dates, decisions, the names of reviewers and of
internal documents that are not part of this release).

`inputs/irmof1/irmof1_ch4_co2.dat` and `inputs/p3_site/` are copied from the same commit;
`inputs/irmof1/axis50.dat` is the density axis of the paper's IRMOF-1 isotherms with a new header,
and `make_input.py` is the development input writer with its template path made local (it writes
byte-identical inputs).

`theory/` is copied from the project's theory repository (prttt26/cDFT_theoretical_verification,
private): the reports, SymPy checks, scripts and certificates at commit 8d1bc0a, and the scRDA report,
scripts and Lean files at 544e7f2 of its branch research/scrda-bracket-selection. Absolute paths were
replaced by placeholders and links to Chinese-language twins removed; nothing else was changed.
`cDFT_Lean/CDFT.lean` is new: it imports the thirteen included modules (the theory repository's root
imports all of its modules).
