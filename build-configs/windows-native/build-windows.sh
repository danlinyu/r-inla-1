#!/usr/bin/env bash
# build-windows.sh - native Windows (MSYS2 / UCRT64) from-source build of the R-INLA `inla` engine.
#
# Official R-INLA release binaries for Windows are cross-compiled on Linux by
# ci/build-mingw.sh (using Fedora MinGW, static OpenBLAS, standalone libRmath.a,
# WITH_LIBR=2 dlopen mode, and libstiles.dll). This script provides a
# complementary native-Windows path that compiles directly on a Windows machine
# inside MSYS2 UCRT64 (or Rtools45/46 UCRT64) without Docker, WSL, or a Fedora
# cross-compilation container, and without patching any Makefile or C source.
#
# Environment knobs:
#   WITH_STILES=0   (default) Pure from-source TAUCS build; no external solver DLL.
#   WITH_STILES=1   Link against prebuilt libstiles.dll from esmail-abdulfattah/sTiles
#                   (keeps libgomp-1.dll shared so both share one OpenMP runtime).
#   STILES_DIR      Directory containing include/stiles.h and lib/libstiles.dll
#                   (default: $PREFIX/stiles). Downloaded automatically if absent.
#   STILES_TAG      sTiles release tag (default: latest).
#   STILES_ALLOW_COMPILER_MISMATCH=1  Warn instead of error on GCC version drift.
#   STATIC_LINK=1   (default when WITH_STILES=0) Static-link numeric and GCC runtimes
#                   into a compact bundle (inla.exe + Rmathfwd.dll).
#                   Forced to 0 when WITH_STILES=1 so libgomp-1.dll stays shared.
#   STATIC_CRYPTO=1 (default when STATIC_LINK=1) Link libcrypto statically.
#   SKIP_PACMAN=0   Set to 1 to skip `pacman -S --needed`.
#   JOBS            Parallel make jobs (default: nproc).
#   PREFIX          Build staging directory (default: $REPO_ROOT/local-win-native).
#   OUT_DIR         Final bundle directory (default: $REPO_ROOT/bundle).
#   R_BRIDGE_DIR    Scratch dir for libR.dll.a and Rmathfwd.dll (default: $PREFIX/r-bridge).
#                   Never modifies the user's R installation directory.
set -euo pipefail

# --- 0. Sanity: must be an MSYS2 UCRT64 shell with Rscript on PATH ----------------------
if [ "${MSYSTEM:-}" != "UCRT64" ]; then
  echo "ERROR: run this from an MSYS2 UCRT64 or Rtools UCRT64 shell (MSYSTEM=UCRT64)." >&2
  echo "       Current MSYSTEM='${MSYSTEM:-unset}'." >&2
  exit 1
fi
# Ensure MSYS2 UCRT64 binaries precede any inherited Windows PATH entries (e.g., Git's ucrt64/bin).
export PATH="/ucrt64/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
command -v Rscript >/dev/null 2>&1 || {
  echo "ERROR: Rscript not on PATH. Add your R 'bin/x64' (or 'bin') directory to PATH." >&2
  exit 1
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
echo "== repo root: $REPO_ROOT"

WITH_STILES="${WITH_STILES:-0}"
if [ "$WITH_STILES" = "1" ]; then
  STATIC_LINK="${STATIC_LINK:-0}"
else
  STATIC_LINK="${STATIC_LINK:-1}"
fi
STATIC_CRYPTO="${STATIC_CRYPTO:-1}"
SKIP_PACMAN="${SKIP_PACMAN:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
PREFIX="${PREFIX:-$REPO_ROOT/local-win-native}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/bundle}"
R_BRIDGE_DIR="${R_BRIDGE_DIR:-$PREFIX/r-bridge}"
STILES_DIR="${STILES_DIR:-$PREFIX/stiles}"
STILES_REPO="${STILES_REPO:-esmail-abdulfattah/sTiles}"
STILES_TAG="${STILES_TAG:-latest}"
STILES_ASSET="${STILES_ASSET:-libstiles-windows-x86_64.zip}"

echo "== mode: WITH_STILES=$WITH_STILES STATIC_LINK=$STATIC_LINK STATIC_CRYPTO=$STATIC_CRYPTO JOBS=$JOBS =="

# --- 0b. Materialize git symlink stubs / unreadable WSL reparse points ------------------
# Plain Windows `git clone` (core.symlinks=false) writes symlinks as small text files
# holding the target path, and WSL tar extraction onto NTFS creates LX_SYMLINK reparse
# points that Windows/MSYS2 tools cannot read. Replace both forms with real copies.
materialize_file_symlink() {
  local path="$1" target="$2"
  local abs_target
  abs_target="$(cd "$(dirname "$path")" && cd "$(dirname "$target")" && pwd)/$(basename "$target")"
  [ -f "$abs_target" ] || return 0
  if ! cat "$path" >/dev/null 2>&1; then
    echo "   materializing unreadable symlink: $path -> $target"
    rm -f "$path"
    cp -f "$abs_target" "$path"
    return 0
  fi
  if [ ! -L "$path" ] && [ -f "$path" ] && [ "$(wc -c < "$path")" -lt 256 ]; then
    local content
    content="$(tr -d '\r\n' < "$path")"
    if [ "$content" = "$target" ]; then
      echo "   materializing symlink stub: $path -> $target"
      rm -f "$path"
      cp -f "$abs_target" "$path"
    fi
  fi
}

materialize_file_symlink "external-packages/cgeneric.h" "../inlaprog/src/cgeneric.h"
materialize_file_symlink "gmrflib/cores.c" "cores/cores.c"
materialize_file_symlink "gmrflib/cores.h" "cores/cores.h"

# Remove unreadable or stub self-referential gmrflib/GMRFLib symlink so GCC -I never
# trips over it, and stage headers directly into $PREFIX/include.boot/GMRFLib.
if [ ! -f "gmrflib/GMRFLib/GMRFLib.h" ]; then
  rm -rf "gmrflib/GMRFLib" 2>/dev/null || true
fi
# Use -iquote/I staging via native Windows path-safe copy (prevents MSYS2 deep-copy).
mkdir -p "$PREFIX/lib" "$PREFIX/include" "$PREFIX/bin" "$PREFIX/include.boot/GMRFLib/fast-math" "$R_BRIDGE_DIR"
cp -f "$REPO_ROOT"/gmrflib/*.h "$PREFIX/include.boot/GMRFLib/"
cp -f "$REPO_ROOT"/gmrflib/fast-math/*.h "$PREFIX/include.boot/GMRFLib/fast-math/" 2>/dev/null || true

# --- 1. Install UCRT64 dependencies (idempotent) ----------------------------------------
if [ "$SKIP_PACMAN" != "1" ]; then
  echo "== installing UCRT64 dependencies via pacman ..."
  pacman -S --needed --noconfirm \
    base-devel \
    diffutils \
    rsync \
    mingw-w64-ucrt-x86_64-tools-git \
    mingw-w64-ucrt-x86_64-gcc \
    mingw-w64-ucrt-x86_64-gcc-fortran \
    mingw-w64-ucrt-x86_64-make \
    mingw-w64-ucrt-x86_64-pkgconf \
    mingw-w64-ucrt-x86_64-openblas \
    mingw-w64-ucrt-x86_64-gsl \
    mingw-w64-ucrt-x86_64-metis \
    mingw-w64-ucrt-x86_64-muparser \
    mingw-w64-ucrt-x86_64-zlib \
    mingw-w64-ucrt-x86_64-openssl \
    mingw-w64-ucrt-x86_64-libtool \
    mingw-w64-ucrt-x86_64-dlfcn \
    mingw-w64-ucrt-x86_64-cmake \
    mingw-w64-ucrt-x86_64-ninja
fi

echo "== compiler: $(gcc --version | head -1)"

# Version string derived from rinla/DESCRIPTION (matches ci/build-mingw.sh).
SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
TAG="$(sed -n 's/^Version:[[:space:]]*//p' "$REPO_ROOT/rinla/DESCRIPTION" 2>/dev/null | head -1 | tr -d '\r')"
[ -n "$TAG" ] || TAG="$SHA"
echo "== building INLA version $TAG ($SHA)"

# --- 2a. Vendor SIMDE (header-only; no MSYS2 package exists) ----------------------------
if [ ! -f "$REPO_ROOT/extern/simde/simde/x86/sse2.h" ]; then
  echo "== vendoring SIMDE v0.8.2 ..."
  rm -rf "$REPO_ROOT/extern/simde"
  mkdir -p "$REPO_ROOT/extern"
  git clone --depth 1 --branch v0.8.2 https://github.com/simd-everywhere/simde.git "$REPO_ROOT/extern/simde"
fi
SIMDE_INC="-I$REPO_ROOT/extern/simde"

# --- 2b. Static muParser (needed when STATIC_LINK=1; MSYS2 ships only the DLL) ----------
MUPARSER_INC=""
MUPARSER_FLAGS=""
MUPARSER_LIB="-lmuparser"
if [ "$STATIC_LINK" = "1" ] && [ ! -f /ucrt64/lib/libmuparser.a ]; then
  if [ ! -d "$REPO_ROOT/extern/muparser" ]; then
    echo "== vendoring static muParser v2.3.5 ..."
    mkdir -p "$REPO_ROOT/extern"
    git clone --depth 1 --branch v2.3.5 https://github.com/beltoforion/muparser.git "$REPO_ROOT/extern/muparser"
  fi
  echo "== building static muParser v2.3.5 ..."
  cmake -S "$REPO_ROOT/extern/muparser" -B "$REPO_ROOT/extern/muparser/build" \
    -G "Ninja" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DBUILD_SHARED_LIBS=OFF -DENABLE_SAMPLES=OFF -DENABLE_OPENMP=OFF
  cmake --build "$REPO_ROOT/extern/muparser/build" -j "$JOBS"
  MUPARSER_A="$(find "$REPO_ROOT/extern/muparser/build" -name 'libmuparser*.a' | head -1)"
  test -n "$MUPARSER_A" && test -f "$MUPARSER_A" || {
    echo "ERROR: static libmuparser.a not built" >&2
    exit 1
  }
  MUPARSER_INC="-I$REPO_ROOT/extern/muparser/include"
  MUPARSER_FLAGS="-DMUPARSER_STATIC"
  MUPARSER_LIB="$MUPARSER_A"
  echo "== static muParser: $MUPARSER_A"
fi

# --- 2c. Optional sTiles prebuilt solver DLL --------------------------------------------
STILES_FLAGS=""
STILES_LIBS=""
if [ "$WITH_STILES" = "1" ]; then
  if [ ! -f "$STILES_DIR/include/stiles.h" ] || [ ! -f "$STILES_DIR/lib/libstiles.dll" ]; then
    echo "== fetching $STILES_ASSET from $STILES_REPO ($STILES_TAG) ..."
    rm -rf "$STILES_DIR" "$PREFIX/stiles-dl"
    mkdir -p "$STILES_DIR/include" "$STILES_DIR/lib" "$PREFIX/stiles-dl"
    if [ "$STILES_TAG" = "latest" ]; then
      URL="https://github.com/$STILES_REPO/releases/latest/download/$STILES_ASSET"
    else
      URL="https://github.com/$STILES_REPO/releases/download/$STILES_TAG/$STILES_ASSET"
    fi
    curl -fL --retry 6 --retry-delay 10 -o "$PREFIX/stiles-dl/asset.zip" "$URL"
    unzip -qo "$PREFIX/stiles-dl/asset.zip" -d "$PREFIX/stiles-dl"
    HDR="$(find "$PREFIX/stiles-dl" -name 'stiles.h' | head -1)"
    LIB="$(find "$PREFIX/stiles-dl" -name 'libstiles.dll' | head -1)"
    test -n "$HDR" && test -n "$LIB" || {
      echo "ERROR: stiles.h or libstiles.dll missing in $STILES_ASSET" >&2
      exit 1
    }
    cp -f "$HDR" "$STILES_DIR/include/"
    cp -a "$(dirname "$LIB")"/. "$STILES_DIR/lib/"
    BI="$(find "$PREFIX/stiles-dl" -maxdepth 3 -name BUILDINFO | head -1 || true)"
    if [ -n "$BI" ]; then
      lib_cc="$(grep -i '^compiler' "$BI" | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
      our_cc="$(gcc -dumpfullversion 2>/dev/null || gcc -dumpversion)"
      if [ -n "$lib_cc" ] && [ "$lib_cc" != "$our_cc" ]; then
        msg="sTiles BUILDINFO compiler ($lib_cc) != local GCC ($our_cc)"
        if [ "${STILES_ALLOW_COMPILER_MISMATCH:-1}" = "1" ]; then
          echo "WARNING: $msg (continuing because STILES_ALLOW_COMPILER_MISMATCH=1)"
        else
          echo "ERROR: $msg" >&2
          exit 1
        fi
      fi
    fi
  fi
  # Link directly against libstiles.dll (not .dll.a) to avoid 32-bit pseudo-relocations.
  STILES_FLAGS="-DINLA_WITH_STILES -I$STILES_DIR/include"
  STILES_LIBS="$STILES_DIR/lib/libstiles.dll"
  echo "== sTiles enabled: $STILES_LIBS"
fi

# Clean stale object files if WITH_STILES toggled since the previous build in $PREFIX.
if [ -f "$PREFIX/.with_stiles" ] && [ "$(cat "$PREFIX/.with_stiles")" != "$WITH_STILES" ]; then
  echo "== WITH_STILES changed ($(cat "$PREFIX/.with_stiles") -> $WITH_STILES); cleaning gmrflib/inlaprog =="
  make -C gmrflib clean >/dev/null 2>&1 || true
  make -C inlaprog clean >/dev/null 2>&1 || true
fi
printf '%s\n' "$WITH_STILES" > "$PREFIX/.with_stiles"

# --- 3. Build + install GMRFLib (and vendored TAUCS) ------------------------------------
COMMON_FLAGS="-O2 -mtune=generic -pipe -pthread -fopenmp -fopenmp-simd -flax-vector-conversions -DINLA_WITH_OPENBLAS -DINLA_WITH_SIMDE -DINLA_WITH_DEVEL -DGITCOMMIT=$TAG -DINLA_TAG='\"$TAG+$SHA\"' -I$PREFIX/include.boot -I/ucrt64/include $SIMDE_INC $STILES_FLAGS"

echo "== building GMRFLib ..."
make -C gmrflib -j"$JOBS" \
  PREFIX="$PREFIX" LEXTPREFIX=/ucrt64 \
  CC=gcc CXX=g++ FC=gfortran AR=ar ARFLAGS=rvU \
  FLAGS="$COMMON_FLAGS"
make -C gmrflib \
  PREFIX="$PREFIX" LEXTPREFIX=/ucrt64 \
  CC=gcc CXX=g++ FC=gfortran AR=ar \
  FLAGS="$COMMON_FLAGS" install

# --- 4. Generate R.dll import lib + Rmathfwd.dll inside $R_BRIDGE_DIR -------------------
echo "== preparing R import lib + Rmathfwd.dll in $R_BRIDGE_DIR ..."
RHOME="$(cygpath -u "$(Rscript -e 'cat(normalizePath(R.home(), winslash="/"))' | tr -d '\r')")"
RBIN="$RHOME/bin/x64"
[ -d "$RBIN" ] || RBIN="$RHOME/bin"
echo "   RHOME=$RHOME"
echo "   RBIN=$RBIN"
(
  cd "$R_BRIDGE_DIR"
  gendef - "$RBIN/R.dll" > R.def 2>/dev/null
  dlltool -d R.def -l libR.dll.a
  echo "   generated $R_BRIDGE_DIR/libR.dll.a"

  # INLA compiles MATHLIB_STANDALONE and calls unprefixed Rmath symbols (qgamma, dnorm4, ...).
  # Windows R does not ship standalone libRmath, so Rmathfwd.dll forwards unprefixed exports
  # to R.dll's Rf_-prefixed symbols at load time.
  echo "LIBRARY Rmathfwd.dll" > Rmathfwd.def
  echo "EXPORTS" >> Rmathfwd.def
  grep -oE 'Rf_[A-Za-z0-9_]+' R.def | sort -u > rf-exports.txt
  grep -oE '\b(d|p|q|r)(norm|unif|gamma|beta|binom|pois|t|f|chisq|cauchy|exp|geom|hyper|lnorm|logis|nbinom|weibull|wilcox|signrank|nbeta|nchisq|nt|nf|nbinom_mu)[0-9]*\b|\b(gammafn|lgammafn|digamma|trigamma|tetragamma|pentagamma|beta|lbeta|choose|lchoose|bessel_i|bessel_j|bessel_k|bessel_y|psigamma|sign|fsign|fround|fprec|ftrunc|log1p|expm1|bessel_i_ex|bessel_k_ex)\b' "$RHOME/include/Rmath.h" | sort -u > rmath-names.txt
  n=0
  while read -r fn; do
    if grep -qx "Rf_$fn" rf-exports.txt; then
      echo "$fn = R.Rf_$fn" >> Rmathfwd.def
      n=$((n + 1))
    fi
  done < rmath-names.txt
  echo "   Rmathfwd.dll: forwarding $n symbols to R.dll Rf_* exports"
  printf 'int __rmathfwd_dummy;\n' > rmathfwd_dummy.c
  gcc -c rmathfwd_dummy.c -o rmathfwd_dummy.o
  gcc -shared -o Rmathfwd.dll rmathfwd_dummy.o Rmathfwd.def -Wl,--out-implib,libRmathfwd.dll.a
  # Copy R headers into $R_BRIDGE_DIR/include so -I never sees a space in "Program Files".
  rm -rf "$R_BRIDGE_DIR/include"
  cp -r "$RHOME/include" "$R_BRIDGE_DIR/include"
)

# --- 5. Generate empty cgeneric / cloglike headers --------------------------------------
echo "== generating cgeneric/cloglike table headers ..."
( cd external-packages && bash ./update-cgeneric )

# --- 6. Build inlaprog -> inla.exe ------------------------------------------------------
# Use INLA_WITH_LIBR_DLOPEN (matching ci/build-mingw.sh's WITH_LIBR=2) so inla.exe does not
# import R.dll directly (which also avoids the R_CStackLimit auto-import pseudo-relocation
# under MinGW with WITH_LIBR=1). Rmathfwd.dll still bridges standalone Rmath -> R.dll Rf_*.
INLA_FLAGS="-std=gnu99 $COMMON_FLAGS -I$REPO_ROOT/external-packages -DINLA_WITH_MUPARSER $MUPARSER_FLAGS $MUPARSER_INC"

if [ "$STATIC_LINK" = "1" ]; then
  echo "== building inlaprog (static link, INLA_WITH_LIBR_DLOPEN, STATIC_CRYPTO=$STATIC_CRYPTO) ..."
  INLA_LDFLAGS="-O2 -fopenmp -pipe -static -static-libgcc -static-libstdc++ -Wl,--disable-auto-import"
  RLIB_LIB="-L$R_BRIDGE_DIR -Wl,-Bdynamic -lRmathfwd -Wl,-Bstatic"
  if [ "$STATIC_CRYPTO" = "1" ]; then
    CRYPTO_LIBS="-lcrypto -lws2_32 -lcrypt32 -lbcrypt -ladvapi32 -luser32"
  else
    CRYPTO_LIBS="-Wl,-Bdynamic -lcrypto -Wl,-Bstatic"
  fi
  EXTLIBS2="-lgsl -lmetis -lopenblas $MUPARSER_LIB -lz -lltdl -ldl $CRYPTO_LIBS $STILES_LIBS"
  EXTLIBS3="-lgfortran -lquadmath -lm"
else
  echo "== building inlaprog (dynamic runtime link, INLA_WITH_LIBR_DLOPEN, keeps libgomp-1.dll shared) ..."
  INLA_LDFLAGS="-O2 -fopenmp -pipe -static-libgcc -static-libstdc++ -Wl,--disable-auto-import"
  RLIB_LIB="-L$R_BRIDGE_DIR -lRmathfwd"
  EXTLIBS2="-lgsl -lmetis -lopenblas -lmuparser -lz -lltdl -ldl -lcrypto $STILES_LIBS"
  EXTLIBS3="-lgfortran -lquadmath -lpthread -lm"
fi

# Strip R's bin dir from PATH while invoking make -C inlaprog so inlaprog/Makefile's
# `R_HOME_DERIVED := $(shell R --vanilla RHOME)` cannot spawn Windows Rterm.exe and stall
# on stdin. RLIB_INC and RLIB_LIB already supply exact paths.
MAKE_PATH="$(echo "$PATH" | tr ':' '\n' | grep -viE '/R(-[0-9.]+)?/bin' | paste -sd: -)"
PATH="$MAKE_PATH" make -C inlaprog -j"$JOBS" \
  PREFIX="$PREFIX" LEXTPREFIX=/ucrt64 \
  R_HOME_DERIVED="" \
  CC=gcc CXX=g++ FC=gfortran \
  FLAGS="$INLA_FLAGS" \
  LDFLAGS="$INLA_LDFLAGS" \
  RLIB_INC="-DINLA_WITH_LIBR -DINLA_WITH_LIBR_DLOPEN -I$R_BRIDGE_DIR/include" \
  RLIB_LIB="$RLIB_LIB" \
  EXTLIBS1="-L$PREFIX/lib -lGMRFLib -ltaucs" \
  EXTLIBS2="$EXTLIBS2" \
  EXTLIBS3="$EXTLIBS3" \
  inla

test -f inlaprog/inla.exe || {
  echo "ERROR: inlaprog/inla.exe was not produced" >&2
  exit 1
}

# Verify libR support is actually compiled in.
if LC_ALL=C grep -aq "libR is not supported in this build" inlaprog/inla.exe; then
  echo "ERROR: inla.exe was built WITHOUT libR support" >&2
  exit 1
fi
echo "== libR support in exe: yes"

# Verify zero 32-bit runtime pseudo-relocations (which crash under ASLR).
PSTART="$(nm inlaprog/inla.exe 2>/dev/null | awk '/ __RUNTIME_PSEUDO_RELOC_LIST__$/{print $1}')"
PEND="$(nm inlaprog/inla.exe 2>/dev/null | awk '/ __RUNTIME_PSEUDO_RELOC_LIST_END__$/{print $1}')"
if [ -n "$PSTART" ] && [ "$PSTART" != "$PEND" ]; then
  echo "ERROR: inla.exe contains 32-bit runtime pseudo-relocations ($PSTART != $PEND)" >&2
  exit 1
fi
echo "== pseudo-relocation check: clean"

strip inlaprog/inla.exe || true

# --- 7. Assemble drop-in bundle with transitive non-system DLL closure ------------------
echo "== assembling bundle in $OUT_DIR ..."
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
cp -f inlaprog/inla.exe "$OUT_DIR/"
cp -f "$R_BRIDGE_DIR/Rmathfwd.dll" "$OUT_DIR/"
if [ "$WITH_STILES" = "1" ]; then
  cp -f "$STILES_DIR/lib/libstiles.dll" "$OUT_DIR/"
fi

# Resolve transitive DLL imports from $STILES_DIR/lib (first, so newer shared runtime DLLs
# like libgomp-1.dll satisfy both libstiles.dll and inla.exe) and /ucrt64/bin.
# Never copy R.dll / Rblas.dll / Rlapack.dll / Rgraphapp.dll / Riconv.dll.
is_system_or_r_dll() {
  local low
  low="$(echo "$1" | tr 'A-Z' 'a-z')"
  case "$low" in
    api-ms-*|ext-ms-*|r.dll|rblas.dll|rlapack.dll|rgraphapp.dll|riconv.dll|rmathfwd.dll) return 0 ;;
  esac
  local base="${low%.*}"
  if [ -f "/ucrt64/lib/lib${base}.a" ] || [ -f "/ucrt64/lib/lib${base}.dll.a" ]; then
    # Windows system import libraries live under /ucrt64/lib; packages with DLLs in /ucrt64/bin do not.
    if [ ! -f "/ucrt64/bin/$1" ] && [ ! -f "$STILES_DIR/lib/$1" ]; then
      return 0
    fi
  fi
  return 1
}

for pass in 1 2 3 4 5; do
  copied=0
  for bin in "$OUT_DIR"/*.exe "$OUT_DIR"/*.dll; do
    [ -f "$bin" ] || continue
    objdump -p "$bin" 2>/dev/null | awk '/DLL Name:/ {print $3}'
  done | sort -u | while read -r dll; do
    [ -n "$dll" ] || continue
    [ -f "$OUT_DIR/$dll" ] && continue
    is_system_or_r_dll "$dll" && continue
    if [ "$WITH_STILES" = "1" ] && [ -f "$STILES_DIR/lib/$dll" ]; then
      cp -f "$STILES_DIR/lib/$dll" "$OUT_DIR/"
      echo "   bundled $dll (from sTiles)"
      copied=1
    elif [ -f "/ucrt64/bin/$dll" ]; then
      cp -f "/ucrt64/bin/$dll" "$OUT_DIR/"
      echo "   bundled $dll (from /ucrt64/bin)"
      copied=1
    fi
  done
done

echo "== direct DLL imports of inla.exe =="
objdump -p "$OUT_DIR/inla.exe" | awk '/DLL Name:/ {print "  " $3}' | sort -u

echo
echo "=== BUNDLE READY: $OUT_DIR ==="
ls -lh "$OUT_DIR"
echo
echo "Use from R without modifying your official INLA install:"
echo "    library(INLA)"
echo "    Sys.setenv(PATH = paste(\"$(cygpath -m "$OUT_DIR")\", file.path(R.home(), \"bin/x64\"), Sys.getenv(\"PATH\"), sep = \";\"))"
echo "    inla.setOption(inla.call = \"$(cygpath -m "$OUT_DIR/inla.exe")\")"
