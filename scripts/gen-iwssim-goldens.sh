#!/usr/bin/env bash
#
# gen-iwssim-goldens.sh — regenerate the reference values that
# tests/iw_ssim_reference.rs checks `iqa::iwssim` against, by running the
# ORIGINAL reference implementation: Wang & Li's `iwssim.m`
# (https://ece.uwaterloo.ca/~z70wang/research/iwssim/, iwssim_iwpsnr.zip —
# contains `iwssim.m`, `scale_quality_maps.m`, `info_content_weight_map.m`, and
# `imenlarge2.m`) on top of Simoncelli's matlabPyrTools (for `buildLpyr` and
# friends). `iqa::iwssim` reproduces that five-scale metric (the same
# sqrt(2)-scaled binom5 Laplacian pyramid, the same GSM information weighting,
# the same cs-then-full-SSIM combination), so this matches our output against the
# source of truth on identical pixels (the committed grayscale PGM fixtures,
# which Octave's `imread` and the Rust test both read).
#
#   scripts/gen-iwssim-goldens.sh
#
# Regenerate the fixtures first if they changed:
#   cargo test --features iw-ssim --test iw_ssim_reference \
#       write_iw_ssim_fixtures -- --ignored
#
# The committed goldens are pinned from its output. CI compares them again every month,
# with `scripts/check-goldens.py`.
# `scripts/gen-iwssim-goldens.py` is an independent NumPy/`pyrtools`
# reimplementation kept as a no-Octave cross-check; both print the same goldens.
#
# Dependencies: `octave` with the `image` package (for `imread`/`imresize`) and
# `git` (to fetch matlabPyrTools). On macOS:
#   brew install octave && octave --eval "pkg install -forge image"
#
# No MEX compilation is required: matlabPyrTools ships pure-`.m` fallbacks
# (`corrDn.m`/`upConv.m` via `rconv2`, plus `innerProd.m`) that implement the
# exact reflect1 behavior the metric needs; Octave uses them automatically when
# the compiled MEX is absent.
#
# `iwssim_iwpsnr.zip` and matlabPyrTools are fetched into $REF_DIR (default
# target/ref-oracle, gitignored and excluded from the packaged crate). The
# Waterloo code is academically licensed — research use only — so it is fetched
# on demand and never committed or published.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
FIXTURES="$REPO_ROOT/tests/fixtures/iw_ssim"
REF_DIR="${IQA_REF_ORACLE_DIR:-$REPO_ROOT/target/ref-oracle}"
IWSSIM_ZIP_URL="https://ece.uwaterloo.ca/~z70wang/research/iwssim/iwssim_iwpsnr.zip"
IWSSIM_ZIP_SHA256="db32daadbdb917cf18f508a9cba50f990408abc822f84a24289c314553f651da"
PYRTOOLS_REPO="https://github.com/LabForComputationalVision/matlabPyrTools.git"
PYRTOOLS_COMMIT="f02ab059d0f220fdee840c5a06769104c3e73d37"

command -v octave >/dev/null || { echo "error: octave not found (brew install octave)" >&2; exit 1; }
command -v git >/dev/null || { echo "error: git not found" >&2; exit 1; }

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

echo ">> fetching reference iwssim.m (research-use-only; not committed)..." >&2
fetch "$IWSSIM_ZIP_URL" "$IWSSIM_ZIP_SHA256" "$REF_DIR/iwssim_iwpsnr.zip"
( cd "$REF_DIR" && unzip -o iwssim_iwpsnr.zip \
    iwssim.m scale_quality_maps.m info_content_weight_map.m imenlarge2.m >/dev/null )

PYRTOOLS="$REF_DIR/matlabPyrTools"
if [ ! -d "$PYRTOOLS" ]; then
  echo ">> fetching matlabPyrTools $PYRTOOLS_COMMIT (Simoncelli; not committed)..." >&2
  git init -q "$PYRTOOLS"
  git -C "$PYRTOOLS" fetch -q --depth 1 "$PYRTOOLS_REPO" "$PYRTOOLS_COMMIT"
  git -C "$PYRTOOLS" checkout -q --detach FETCH_HEAD
fi
# A commit id is a hash of its content, so this also verifies the download.
if [ "$(git -C "$PYRTOOLS" rev-parse HEAD)" != "$PYRTOOLS_COMMIT" ] ||
   [ -n "$(git -C "$PYRTOOLS" status --porcelain)" ]; then
  echo "error: $PYRTOOLS is not a clean checkout of $PYRTOOLS_COMMIT; delete it" >&2
  exit 1
fi

# Driver: print the Rust GOLDENS table from iwssim.m over each fixture pair.
# `evalc` swallows the matlabPyrTools "compile the MEX" notices the pure-.m
# fallbacks print, so only the data lines reach stdout.
cat > "$REF_DIR/gen_iwssim.m" <<'OCTAVE'
addpath('matlabPyrTools');
addpath('.');
pkg load image;
% iwssim.m by default takes samples on a 0..255 scale. A 16-bit plane is divided by 257, which
% keeps its extra precision as a fraction.
function x = to_8bit_domain(raw)
  x = double(raw) / (double(intmax(class(raw))) / 255);
end
fixdir = argv(){1};
cases = {
  'gradient_lo',  'gradient_ref.pgm', 'gradient_lo.pgm';
  'gradient_hi',  'gradient_ref.pgm', 'gradient_hi.pgm';
  'texture_lo',   'texture_ref.pgm',  'texture_lo.pgm';
  'texture_hi',   'texture_ref.pgm',  'texture_hi.pgm';
  'odd_rect',     'odd_rect_ref.pgm', 'odd_rect_dist.pgm';
  'sixteen_bit',  'sixteen_bit_ref.pgm', 'sixteen_bit_dist.pgm';
  'photo_stream', '../photos/stream_ref.pgm', '../photos/stream_dist.pgm';
  'photo_fruit', '../photos/fruit_ref.pgm', '../photos/fruit_dist.pgm';
  'photo_flower', '../photos/flower_ref.pgm', '../photos/flower_dist.pgm';
  'photo_stone', '../photos/stone_ref.pgm', '../photos/stone_dist.pgm';
};
printf('// Wang & Li iwssim.m IW-SSIM, via scripts/gen-iwssim-goldens.sh.\n');
printf('const GOLDENS: &[(&str, f64)] = &[\n');
for i = 1:size(cases, 1)
  a = to_8bit_domain(imread(fullfile(fixdir, cases{i, 2})));
  b = to_8bit_domain(imread(fullfile(fixdir, cases{i, 3})));
  evalc('s = iwssim(a, b);');
  printf('    ("%s", %.10f),\n', cases{i, 1}, s);
end
printf('];\n');
OCTAVE

echo ">> scoring fixtures with iwssim.m..." >&2
# Run from $REF_DIR so the relative addpath('matlabPyrTools') / addpath('.') in
# the driver resolve; $FIXTURES is absolute.
( cd "$REF_DIR" && octave --no-gui --norc gen_iwssim.m "$FIXTURES" )
