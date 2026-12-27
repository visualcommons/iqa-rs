#!/usr/bin/env bash
#
# gen-butteraugli-goldens.sh — regenerate the reference values that
# tests/butteraugli_reference.rs checks `iqa::butteraugli` against.
#
# It builds libjxl's own `butteraugli_main` from the SAME version vendored under
# third_party/ (v0.8.2), runs it over the committed fixtures, and prints the
# Rust `GOLDENS` table to paste into tests/butteraugli_reference.rs. The fixtures
# are the single source of truth: this tool and the Rust test read the identical
# files, so the comparison isolates exactly what our FFI wrapper adds
# (color tagging, normalization, planar packing, parameter wiring).
#
# `butteraugli_main ref.ppm dist.ppm` prints two lines — the max-norm
# ButteraugliDistance, then `3-norm: <value>` from ComputeDistanceP(.., 3.0).
# Its defaults (intensity_target=80, hf_asymmetry=1.0, pnorm=3) are exactly
# `ButteraugliOptions::default()` for SDR, so the `3-norm:` line is the value we
# match. PQ and HLG cases pass the luminance their images state instead.
#
# The tool converts color with lcms2 here, as the vendored libjxl subset does, and
# not with libjxl's default, skcms. skcms approximates the transfer functions, which
# moves the cases in other colors by up to 0.0011; the sRGB ones stay the same.
#
# CI runs it every month, with `scripts/check-goldens.py`. Run it by hand after changing
# the fixtures
# (regenerate those first with the ignored writer test:
#   cargo test --features butteraugli --test butteraugli_reference \
#       write_butteraugli_fixtures -- --ignored
# ) or to re-verify the goldens against upstream.
#
# Run this on a CPU with fused multiply-add: one without it shifts the values by up to
# 0.00003, more than the test allows on other CPUs.
#
# -ffp-contract=off stops the compiler from merging a multiplication and an addition
# into one instruction, which rounds once instead of twice. GCC does that wherever its
# default target has the instruction, and the scores then depend on the machine.
#
# Build cache: $BUTTERAUGLI_REF_DIR (default target/butteraugli-ref, gitignored).
# Delete it to force a clean rebuild.
#
# macOS note: the build passes -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew so a
# newer Homebrew libjxl header can't shadow the in-tree v0.8.2 one, and disables
# the optional image codecs (PNG/JPEG/EXR/GIF) so no system libpng/etc. is
# needed — hence PPM fixtures, which libjxl decodes natively.

set -euo pipefail

LIBJXL_TAG="v0.8.2"
LIBJXL_COMMIT="954b460768c08a147abf47689ad69b0e7beff65e"
REPO_ROOT="$(git rev-parse --show-toplevel)"
FIXTURES="$REPO_ROOT/tests/fixtures/butteraugli"
REF_DIR="${BUTTERAUGLI_REF_DIR:-$REPO_ROOT/target/butteraugli-ref}"
SRC="$REF_DIR/libjxl"
# Named after the CMS, so that a cached build with skcms is not reused.
BUILD="$SRC/build-lcms2"
BIN="$BUILD/tools/butteraugli_main"

# (case label, reference fixture, distorted fixture, then optionally the color
# space and the intensity target) — keep in lockstep with CASES and color_cases()
# in tests/butteraugli_reference.rs. Butteraugli is asymmetric, so the reference
# must come first.
CASES=(
  "gradient_lo gradient_ref.ppm gradient_lo.ppm"
  "gradient_hi gradient_ref.ppm gradient_hi.ppm"
  "solid_dist  solid_ref.ppm   solid_dist.ppm"
  "chroma_dist chroma_ref.ppm  chroma_dist.ppm"
  "odd_rect    odd_rect_ref.ppm odd_rect_dist.ppm"
  "sixteen_bit sixteen_bit_ref.ppm sixteen_bit_dist.ppm"
  "photo_stream ../photos/stream_ref.ppm ../photos/stream_dist.ppm"
  "photo_fruit ../photos/fruit_ref.ppm ../photos/fruit_dist.ppm"
  "photo_flower ../photos/flower_ref.ppm ../photos/flower_dist.ppm"
  "photo_stone ../photos/stone_ref.ppm ../photos/stone_dist.ppm"
  "p3          odd_rect_ref.ppm odd_rect_dist.ppm RGB_D65_DCI_Rel_SRG"
  "gamma       odd_rect_ref.ppm odd_rect_dist.ppm RGB_D65_SRG_Rel_g0.4545455"
  "bt2020      sixteen_bit_ref.ppm sixteen_bit_dist.ppm RGB_D65_202_Rel_709"
  "linear      sixteen_bit_ref.ppm sixteen_bit_dist.ppm RGB_D65_202_Rel_Lin"
  "pq          sixteen_bit_ref.ppm sixteen_bit_dist.ppm RGB_D65_202_Rel_PeQ 10000"
  "hlg         sixteen_bit_ref.ppm sixteen_bit_dist.ppm RGB_D65_202_Rel_HLG 1000"
  "alpha       alpha_ref.pam alpha_dist.pam"
  "p3_alpha    alpha_ref.pam alpha_dist.pam RGB_D65_DCI_Rel_SRG"
  "pq_alpha    alpha_ref.pam alpha_dist.pam RGB_D65_202_Rel_PeQ 10000"
)

# Stops unless $SRC is a clean checkout of the pinned commit. A commit id is a hash
# of its content, submodule commits included, so this verifies the download.
verify_source() {
  if [ "$(git -C "$SRC" rev-parse HEAD)" != "$LIBJXL_COMMIT" ] ||
     [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]; then
    echo "error: $SRC is not a clean checkout of $LIBJXL_COMMIT ($LIBJXL_TAG);" >&2
    echo "       delete $REF_DIR to download it again" >&2
    exit 1
  fi
}

build_tool() {
  if [ -x "$BIN" ]; then
    verify_source
    echo ">> reusing cached butteraugli_main ($BIN)" >&2
    return
  fi
  command -v cmake >/dev/null || { echo "error: cmake not found" >&2; exit 1; }
  command -v ninja >/dev/null || { echo "error: ninja not found" >&2; exit 1; }

  mkdir -p "$REF_DIR"
  if [ ! -d "$SRC" ]; then
    echo ">> cloning libjxl $LIBJXL_TAG (shallow)..." >&2
    git clone --depth 1 --branch "$LIBJXL_TAG" https://github.com/libjxl/libjxl.git "$SRC" >&2
  fi
  echo ">> fetching libjxl deps (deps.sh)..." >&2
  ( cd "$SRC" && ./deps.sh ) >&2
  verify_source

  echo ">> configuring (Release, devtools on, external codecs off)..." >&2
  CFLAGS="${CFLAGS:-} -ffp-contract=off" CXXFLAGS="${CXXFLAGS:-} -ffp-contract=off" \
  cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew \
    -DBUILD_TESTING=OFF \
    -DJPEGXL_ENABLE_TOOLS=ON \
    -DJPEGXL_ENABLE_DEVTOOLS=ON \
    -DJPEGXL_ENABLE_BENCHMARK=OFF \
    -DJPEGXL_ENABLE_EXAMPLES=OFF \
    -DJPEGXL_ENABLE_DOXYGEN=OFF \
    -DJPEGXL_ENABLE_MANPAGES=OFF \
    -DJPEGXL_ENABLE_JNI=OFF \
    -DJPEGXL_ENABLE_PLUGINS=OFF \
    -DJPEGXL_ENABLE_APNG=OFF \
    -DJPEGXL_ENABLE_GIF=OFF \
    -DJPEGXL_ENABLE_EXR=OFF \
    -DJPEGXL_ENABLE_JPEG=OFF \
    -DJPEGXL_ENABLE_SJPEG=OFF \
    -DJPEGXL_ENABLE_SKCMS=OFF >&2

  echo ">> building butteraugli_main..." >&2
  cmake --build "$BUILD" --target butteraugli_main -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >&2
  [ -x "$BIN" ] || { echo "error: build did not produce $BIN" >&2; exit 1; }
}

build_tool

echo ">> scoring fixtures with butteraugli_main (default params)..." >&2
echo "// libjxl $LIBJXL_TAG butteraugli_main \"3-norm:\" line, default params"
echo "// (hf_asymmetry=1.0, pnorm=3; intensity_target=80 except for HDR). See"
echo "// scripts/gen-butteraugli-goldens.sh."
echo "const GOLDENS: &[(&str, f64)] = &["
for entry in "${CASES[@]}"; do
  # shellcheck disable=SC2086
  set -- $entry
  label=$1 ref=$2 dist=$3
  options=()
  if [ -n "${4:-}" ]; then options+=(--colorspace "$4"); fi
  if [ -n "${5:-}" ]; then options+=(--intensity_target "$5"); fi
  [ -f "$FIXTURES/$ref" ]  || { echo "error: missing fixture $ref"  >&2; exit 1; }
  [ -f "$FIXTURES/$dist" ] || { echo "error: missing fixture $dist" >&2; exit 1; }
  # The odd expansion keeps bash 3.2 (macOS) from calling an empty array unset.
  out=$("$BIN" "$FIXTURES/$ref" "$FIXTURES/$dist" ${options[@]+"${options[@]}"})
  p3=$(printf '%s\n' "$out" | awk 'NR==2{print $2}')
  printf '    ("%s", %s),\n' "$label" "$p3"
done
echo "];"
