#!/usr/bin/env bash
#
# gen-ssim-goldens.sh — regenerate the reference values that
# tests/ssim_reference.rs checks `iqa::ssim` against, by running the AUTHORS'
# implementation: Wang, Bovik, Sheikh & Simoncelli's `ssim_index.m`
# (https://ece.uwaterloo.ca/~z70wang/research/ssim/). Octave's `imread` and the
# Rust test read the same committed grayscale PGM fixtures, so the comparison is
# on identical pixels.
#
#   scripts/gen-ssim-goldens.sh
#
# Regenerate the fixtures first if they changed:
#   cargo test --features ssim --test ssim_reference \
#       write_ssim_fixtures -- --ignored
#
# The committed goldens are pinned from its output. CI compares them again every month,
# with `scripts/check-goldens.py`.
#
# Dependencies: `octave` with the `image` package (for `imread`, `fspecial`). On
# macOS:
#   brew install octave && octave --eval "pkg install -forge image"
#
# `ssim_index.m` is downloaded into $REF_DIR (default target/ref-oracle,
# gitignored and excluded from the packaged crate). It is academically licensed —
# research use only — so it is fetched on demand and never committed or published.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
FIXTURES="$REPO_ROOT/tests/fixtures/ssim"
REF_DIR="${IQA_REF_ORACLE_DIR:-$REPO_ROOT/target/ref-oracle}"
SSIM_URL="https://ece.uwaterloo.ca/~z70wang/research/ssim/ssim_index.m"
SSIM_SHA256="aeab78fa3763951edfd2175ea67deef6325c4d85ae86db95f3fc4bb07288f044"

command -v octave >/dev/null || { echo "error: octave not found (brew install octave)" >&2; exit 1; }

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

echo ">> fetching reference ssim_index.m (research-use-only; not committed)..." >&2
fetch "$SSIM_URL" "$SSIM_SHA256" "$REF_DIR/ssim_index.m"

# Driver: print the Rust GOLDENS table from ssim_index.m over each fixture pair.
# K and the window are the script's own defaults; it only takes the dynamic range
# L (255 or 65535) when they are passed too.
cat > "$REF_DIR/gen_ssim.m" <<'OCTAVE'
pkg load image;
fixdir = argv(){1};
cases = {
  'gradient_lo',  'gradient_ref.pgm',    'gradient_lo.pgm';
  'gradient_hi',  'gradient_ref.pgm',    'gradient_hi.pgm';
  'texture_dist', 'texture_ref.pgm',     'texture_dist.pgm';
  'odd_rect',     'odd_rect_ref.pgm',    'odd_rect_dist.pgm';
  'sixteen_bit',  'sixteen_bit_ref.pgm', 'sixteen_bit_dist.pgm';
  'photo_stream', '../photos/stream_ref.pgm', '../photos/stream_dist.pgm';
  'photo_fruit', '../photos/fruit_ref.pgm', '../photos/fruit_dist.pgm';
  'photo_flower', '../photos/flower_ref.pgm', '../photos/flower_dist.pgm';
  'photo_stone', '../photos/stone_ref.pgm', '../photos/stone_dist.pgm';
};
printf('// Wang et al. ssim_index.m SSIM, via scripts/gen-ssim-goldens.sh.\n');
printf('const GOLDENS: &[(&str, f64)] = &[\n');
for i = 1:size(cases, 1)
  a = imread(fullfile(fixdir, cases{i, 2}));
  b = imread(fullfile(fixdir, cases{i, 3}));
  l = double(intmax(class(a)));
  s = ssim_index(a, b, [0.01 0.03], fspecial('gaussian', 11, 1.5), l);
  printf('    ("%s", %.10f),\n', cases{i, 1}, s);
end
printf('];\n');
OCTAVE

echo ">> scoring fixtures with ssim_index.m..." >&2
octave --no-gui --norc --path "$REF_DIR" "$REF_DIR/gen_ssim.m" "$FIXTURES"
