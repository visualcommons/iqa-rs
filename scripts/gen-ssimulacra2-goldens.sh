#!/usr/bin/env bash
#
# Prints the table of tests/ssimulacra2.rs: the scores of the `ssimulacra2` tool, built from
# third_party/ssimulacra2, for the committed fixtures. The tool of libjxl v0.8.2 is version
# 2.0 of the metric, whose scores differ.
#
# Run it on a CPU with fused multiply-add. One without shifts the scores by up to 0.01, more
# than the test allows on other CPUs. Without -ffp-contract=off, they would depend on the
# default target of the compiler.
#
# The build is kept in $SSIMULACRA2_REF_DIR (default target/ssimulacra2-ref). It needs:
#   macOS:  brew install cmake ninja highway little-cms2 jpeg-turbo libpng
#   Debian: sudo apt install cmake ninja-build libhwy-dev liblcms2-dev \
#                            libjpeg-dev libpng-dev

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
SRC="$REPO_ROOT/third_party/ssimulacra2/src"
FIXTURES="$REPO_ROOT/tests/fixtures/ssimulacra2"
REF_DIR="${SSIMULACRA2_REF_DIR:-$REPO_ROOT/target/ssimulacra2-ref}"

# (case label, reference fixture, distorted fixture) — keep in lockstep with the
# files that `fixture` in tests/common/mod.rs reads. The PNG files declare their own
# color. SSIMULACRA2 is asymmetric, so the reference must come first.
CASES=(
  "gradient_lo   gradient_ref.ppm gradient_lo.ppm"
  "gradient_hi   gradient_ref.ppm gradient_hi.ppm"
  "chroma_dist   chroma_ref.ppm   chroma_dist.ppm"
  "oddwidth_dist oddwidth_ref.ppm oddwidth_dist.ppm"
  "odd_rect      odd_rect_ref.ppm odd_rect_dist.ppm"
  "sixteen_bit   sixteen_bit_ref.ppm sixteen_bit_dist.ppm"
  "photo_stream ../photos/stream_ref.ppm ../photos/stream_dist.ppm"
  "photo_fruit ../photos/fruit_ref.ppm ../photos/fruit_dist.ppm"
  "photo_flower ../photos/flower_ref.ppm ../photos/flower_dist.ppm"
  "photo_stone ../photos/stone_ref.ppm ../photos/stone_dist.ppm"
  "p3            p3_ref.png p3_dist.png"
  "adobe         adobe_ref.png adobe_dist.png"
  "bt2020        bt2020_ref.png bt2020_dist.png"
  "prophoto      prophoto_ref.png prophoto_dist.png"
  "linear        linear_ref.png linear_dist.png"
  "alpha         alpha_ref.png alpha_dist.png"
  "p3_alpha      p3_alpha_ref.png p3_alpha_dist.png"
)

# Non-aligned-width cases whose reference value we only trust if the tool prints
# the same score across repeated runs — i.e. the reference's own image loader
# must initialize its SIMD row padding deterministically for the golden to be
# admissible. (It does, as of the pinned submodule; this gate guards regressions.)
ODD_CASES="oddwidth_dist odd_rect sixteen_bit p3 adobe bt2020 prophoto linear alpha p3_alpha"

# Stops unless the submodule is a clean checkout of the commit this repository
# records, which pins the reference by hash.
verify_source() {
  case "$(git -C "$REPO_ROOT" submodule status third_party/ssimulacra2)" in
    " "*) ;;
    *) echo "error: third_party/ssimulacra2 is not at its recorded commit; run" >&2
       echo "       git submodule update --init third_party/ssimulacra2" >&2
       exit 1 ;;
  esac
  if [ -n "$(git -C "$SRC" status --porcelain)" ]; then
    echo "error: third_party/ssimulacra2 has local changes" >&2
    exit 1
  fi
}

build_tool() {
  if [ -x "$BIN" ]; then
    echo ">> reusing cached ssimulacra2 ($BIN)" >&2
    return
  fi
  command -v cmake >/dev/null || { echo "error: cmake not found" >&2; exit 1; }
  command -v ninja >/dev/null || { echo "error: ninja not found" >&2; exit 1; }
  [ -f "$SRC/ssimulacra2.cc" ] || {
    echo "error: vendored source missing at $SRC; run" >&2
    echo "       git submodule update --init third_party/ssimulacra2" >&2
    exit 1
  }

  echo ">> configuring vendored cloudinary src (system highway + lcms2)..." >&2
  CFLAGS="${CFLAGS:-} -ffp-contract=off" CXXFLAGS="${CXXFLAGS:-} -ffp-contract=off" \
  cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DJPEGXL_FORCE_SYSTEM_HWY=true \
    -DJPEGXL_FORCE_SYSTEM_LCMS2=true \
    -DJPEGXL_ENABLE_BENCHMARK=OFF \
    -DJPEGXL_ENABLE_EXAMPLES=OFF \
    -DJPEGXL_ENABLE_DOXYGEN=OFF \
    -DJPEGXL_ENABLE_MANPAGES=OFF \
    -DJPEGXL_ENABLE_JNI=OFF \
    -DJPEGXL_ENABLE_PLUGINS=OFF \
    -DJPEGXL_ENABLE_SKCMS=OFF >&2

  echo ">> building ssimulacra2..." >&2
  cmake --build "$BUILD" --target ssimulacra2 -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >&2
  [ -x "$BIN" ] || { echo "error: build did not produce $BIN" >&2; exit 1; }
}

# Prints the single score the tool emits for ref/dist.
score() {
  "$BIN" "$1" "$2" | awk 'NR==1{print $1}'
}

# Returns 0 if the tool prints the same score across 5 runs.
is_stable() {
  local first run
  first=$(score "$1" "$2")
  for _ in 1 2 3 4; do
    run=$(score "$1" "$2")
    [ "$run" = "$first" ] || return 1
  done
  return 0
}

verify_source
# One build directory per source commit, so moving the submodule never reuses a
# tool built from the previous reference.
BUILD="$REF_DIR/build-$(git -C "$SRC" rev-parse HEAD)"
BIN="$BUILD/ssimulacra2"
build_tool

# Confirm the binary is 2.1, not a stray 2.0 — the usage banner prints the version.
ver=$("$BIN" 2>&1 | head -1 || true)
case "$ver" in
  *"SSIMULACRA 2.1"*) : ;;
  *) echo "error: oracle is not SSIMULACRA 2.1 (banner: $ver)" >&2; exit 1 ;;
esac

echo ">> scoring fixtures with ssimulacra2 (SSIMULACRA 2.1)..." >&2
echo "// Vendored cloudinary ssimulacra2 (SSIMULACRA 2.1, no params)."
echo "// See scripts/gen-ssimulacra2-goldens.sh."
echo "const GOLDENS: &[(&str, f64)] = &["
for entry in "${CASES[@]}"; do
  # shellcheck disable=SC2086
  set -- $entry
  label=$1 ref=$2 dist=$3
  [ -f "$FIXTURES/$ref" ]  || { echo "error: missing fixture $ref"  >&2; exit 1; }
  [ -f "$FIXTURES/$dist" ] || { echo "error: missing fixture $dist" >&2; exit 1; }

  if [[ " $ODD_CASES " == *" $label "* ]]; then
    if ! is_stable "$FIXTURES/$ref" "$FIXTURES/$dist"; then
      echo "warning: $label is non-deterministic across runs (the reference does" >&2
      echo "         not initialize its SIMD row padding); dropping it." >&2
      echo "         Remove the \"$label\" case + fixtures from" >&2
      echo "         tests/ssimulacra2.rs; tests/native.rs still covers the padding." >&2
      continue
    fi
  fi

  val=$(score "$FIXTURES/$ref" "$FIXTURES/$dist")
  printf '    ("%s", %s),\n' "$label" "$val"
done
echo "];"
