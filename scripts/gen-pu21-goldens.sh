#!/usr/bin/env bash
#
# gen-pu21-goldens.sh — regenerate the reference values that tests/pu21_reference.rs
# checks `iqa::pu21_psnr` and `iqa::pu21_ssim` against, by running the AUTHORS' code:
# Mantiuk & Azimi's `pu21_metric.m` (https://github.com/gfxdisp/pu21). Octave and the
# Rust test read the same committed PPM fixtures.
#
#   scripts/gen-pu21-goldens.sh
#
# Regenerate the fixtures first if they changed:
#   cargo test --features pu21 --test pu21_reference \
#       write_pu21_fixtures -- --ignored
#
# Two things differ from running it in MATLAB. One line of `pu21_metric.m`, the
# declaration of an option, is shortened below to syntax that Octave has. And `ssim`, a
# function of MATLAB's Image Processing Toolbox, does not exist in Octave;
# scripts/gen-pu21-goldens.m says what stands in for it.
#
# The committed goldens are pinned from its output. CI compares them again every month,
# with `scripts/check-goldens.py`.
#
# Dependencies: `octave` with the `image` package, for `psnr` and `fspecial`. The
# goldens are from Octave 11.3.0 and image 2.20.2.
#   octave --eval "pkg install -forge image"
#
# The references are downloaded into $REF_DIR (default target/ref-oracle, gitignored and
# excluded from the packaged crate). `ssim_index.m` is for research use only, so it is
# never committed or published.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
FIXTURES="$REPO_ROOT/tests/fixtures/pu21"
REF_DIR="${IQA_REF_ORACLE_DIR:-$REPO_ROOT/target/ref-oracle}"
PU21_COMMIT="78340c0c4c20908c6bdcf0931dfde763c53a24ad"
PU21_URL="https://raw.githubusercontent.com/gfxdisp/pu21/$PU21_COMMIT/matlab"
SSIM_URL="https://ece.uwaterloo.ca/~z70wang/research/ssim/ssim_index.m"
SSIM_SHA256="aeab78fa3763951edfd2175ea67deef6325c4d85ae86db95f3fc4bb07288f044"

command -v octave >/dev/null || { echo "error: octave not found" >&2; exit 1; }

# Downloads URL $1 to $3 unless it is already there, and stops unless its SHA-256
# is $2. A cached copy is checked on every run too.
fetch() {
  local got
  [ -f "$3" ] || curl -fsSL -o "$3" "$1"
  got=$({ sha256sum "$3" 2>/dev/null || shasum -a 256 "$3"; } | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then
    echo "error: $3 has SHA-256 $got, expected $2" >&2
    echo "       (from $1); delete the file to download it again" >&2
    exit 1
  fi
}

mkdir -p "$REF_DIR"

echo ">> fetching the PU21 code and ssim_index.m..." >&2
fetch "$PU21_URL/pu21_encoder.m" \
  b6e755396ba015c1d15e3b8c40749311dee2fba43574601a8cc3b81eb8688275 "$REF_DIR/pu21_encoder.m"
fetch "$PU21_URL/pu21_display_model_gog.m" \
  0e0fb93b1de76d19c71614119993d7eee34cee349c0e984b08e98d1b3d413212 "$REF_DIR/pu21_display_model_gog.m"
fetch "$PU21_URL/pu21_metric.m" \
  4e33e748ac9063087f8024af071118be7d3742a7688f95f2d2eff01be7f24464 "$REF_DIR/pu21_metric.m.orig"
fetch "$SSIM_URL" "$SSIM_SHA256" "$REF_DIR/ssim_index.m"

# Octave cannot parse the declaration of a name-value argument, and ignores the block it
# is in. Shorten it to the name; scripts/gen-pu21-goldens.m passes every default itself.
sed 's/^    options\.crf_correction logical = false$/    options/' \
  "$REF_DIR/pu21_metric.m.orig" > "$REF_DIR/pu21_metric.m"
if [ "$(diff "$REF_DIR/pu21_metric.m.orig" "$REF_DIR/pu21_metric.m" | grep -c '^>')" != 1 ]; then
  echo "error: could not adapt pu21_metric.m to Octave" >&2
  exit 1
fi

echo ">> scoring the fixtures with pu21_metric.m..." >&2
octave --no-gui --norc --path "$REF_DIR" "$REPO_ROOT/scripts/gen-pu21-goldens.m" "$FIXTURES"
