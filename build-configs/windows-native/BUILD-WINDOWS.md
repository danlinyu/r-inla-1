# Building the R-INLA `inla` Engine Natively on Windows (MSYS2 / UCRT64)

Official R-INLA Windows release binaries are cross-compiled on Linux by
`ci/build-mingw.sh` inside a Fedora container (using static OpenBLAS, standalone
`libRmath.a`, `WITH_LIBR=2` dynamic `dlopen` loading of `R.dll`, and prebuilt
`libstiles.dll`).

`build-windows.sh` is a **complementary, contributor-facing** script that builds
`inla.exe` directly on a Windows machine inside MSYS2 UCRT64 (or Rtools45/46 UCRT64),
with **no Docker, no WSL, no Linux cross-compiler, and no edits to any Makefile or C
source file**.

## Build Modes

| Mode | Command | Solver | Bundle contents |
|------|---------|--------|-----------------|
| **Pure from-source (default)** | `./build-configs/windows-native/build-windows.sh` | Built-in TAUCS | `inla.exe` + `Rmathfwd.dll` (2 files; numeric and GCC runtimes statically linked) |
| **With sTiles solver** | `WITH_STILES=1 ./build-configs/windows-native/build-windows.sh` | `libstiles.dll` + TAUCS | `inla.exe` + `Rmathfwd.dll` + `libstiles.dll` + shared `libgomp-1.dll` and runtime DLLs |

Why `WITH_STILES=1` disables blanket `-static`: `libstiles.dll` and `inla.exe` must
share a single `libgomp-1.dll` OpenMP runtime in the same process.

## Why `INLA_WITH_LIBR_DLOPEN` and `Rmathfwd.dll` Are Used Here

`build-windows.sh` compiles with `-DINLA_WITH_LIBR -DINLA_WITH_LIBR_DLOPEN` (matching
`ci/build-mingw.sh`'s `WITH_LIBR=2` mode), so `inla.exe` loads `R.dll` on demand via
`libltdl` when fitting `rgeneric` models and links with `-Wl,--disable-auto-import`
(zero 32-bit runtime pseudo-relocations).

Because INLA also compiles with `MATHLIB_STANDALONE` and calls unprefixed Rmath symbols
(`qgamma`, `dnorm4`, etc.), Windows R's missing standalone `libRmath` must still be
satisfied. While `ci/build-mingw.sh` downloads the R source tarball and cross-compiles
`libRmath.a`, `build-windows.sh` generates a tiny forwarder DLL (`Rmathfwd.dll`) inside
`$PREFIX/r-bridge` (never touching your R installation directory) that forwards
unprefixed Rmath names directly to `R.dll`'s `Rf_*` exports.

Note: because `Rmathfwd.dll` imports `R.dll` at startup, this native build requires a
matching R `bin/x64` directory on `PATH` and does not replace `ci/build-mingw.sh`'s
standalone-`libRmath.a` release packaging for portable distribution.

## Prerequisites

1. **MSYS2 UCRT64** (`https://www.msys2.org/`) or **Rtools45/46 UCRT64**
   (`https://cran.r-project.org/bin/windows/Rtools/`). Launch the **UCRT64** shell
   (`MSYSTEM=UCRT64`).
2. **R (UCRT64, e.g., R 4.5 or 4.6)** with its `bin/x64` directory on `PATH` inside the
   UCRT64 shell. Check with:
   ```bash
   Rscript -e "cat(R.version.string, '\n')"
   ```
3. A clone of `hrue/r-inla` (standard Windows clones with `core.symlinks=false` work;
   the script materializes the four repository symlinks under `gmrflib/` and
   `external-packages/` automatically).

## Usage

From the MSYS2 UCRT64 shell:

```bash
cd /path/to/r-inla
./build-configs/windows-native/build-windows.sh
```

To build with prebuilt `sTiles` (matching the solver used in official releases):

```bash
WITH_STILES=1 ./build-configs/windows-native/build-windows.sh
```

Useful environment variables:

- `SKIP_PACMAN=1` - skip `pacman -S --needed` on repeat builds.
- `STATIC_CRYPTO=0` - link `libcrypto` dynamically instead of statically (adds
  `libcrypto-3-x64.dll` to the bundle).
- `PREFIX=/path/to/stage` - override build staging directory.
- `OUT_DIR=/path/to/bundle` - override output bundle directory.
- `JOBS=N` - override parallel `make` jobs.

## Using the Built Engine From R

To test without overwriting your installed INLA binary:

```r
library(INLA)
bundle <- "C:/path/to/r-inla/bundle"
rbin <- file.path(R.home(), "bin", "x64")
Sys.setenv(PATH = paste(bundle, rbin, Sys.getenv("PATH"), sep = ";"))
inla.setOption(inla.call = file.path(bundle, "inla.exe"))
# Required for the default WITH_STILES=0 pure from-source build on INLA >= 26.12:
inla.setOption(smtp = "taucs")
```

To install into an existing `INLA` package directory:

```r
d <- system.file("bin/windows/64bit", package = "INLA")
file.copy(list.files("C:/path/to/r-inla/bundle", full.names = TRUE), d, overwrite = TRUE)
```

## Notes on Upstream Alignment

- Both C-level issues originally encountered during native Windows builds in June 2026
  (`Rinterface.h` / `R_CStackLimit` in `inlaprog/src/R-interface.c` and
  `taucs_ccs_permute_symmetrically` in `gmrflib/taucs/src/taucs_ccs_order.c`) are
  already fixed on `devel`. This build requires zero C-source or Makefile edits.
- `.github/workflows/windows-native-build.yml` only triggers on changes to
  `build-configs/windows-native/**` or `.github/workflows/windows-native-build.yml`,
  plus manual `workflow_dispatch`, so it adds zero CI load to routine `devel` commits.
