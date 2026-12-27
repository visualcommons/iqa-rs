#!/usr/bin/env bash
#
# gen-msssim-goldens.sh — regenerate the reference values that
# tests/ms_ssim_reference.rs checks `iqa::msssim` against, by running the
# ORIGINAL reference implementation: Wang/Simoncelli/Bovik's `msssim.m`
# (https://ece.uwaterloo.ca/~z70wang/research/ssim/, msssim.zip — contains
# `msssim.m` and `ssim_index_new.m`). That is the canonical five-scale MS-SSIM;
# `iqa::msssim` reproduces it (the same 11x11 Gaussian, weights, and
# cs-then-full-SSIM combination), so this matches our output against the source
# of truth on identical pixels (the committed grayscale PGM fixtures, which
# Octave's `imread` and the Rust test both read).
#
#   scripts/gen-msssim-goldens.sh
#
# Regenerate the fixtures first if they changed:
#   cargo test --features ms-ssim --test ms_ssim_reference \
#       write_ms_ssim_fixtures -- --ignored
#
# The committed goldens are pinned from its output. CI compares them again every month,
# with `scripts/check-goldens.py`.
# `scripts/gen-msssim-goldens.py` is an independent NumPy reimplementation kept
# as a no-Octave cross-check; both print the same goldens.
#
# Dependencies: `octave` with the `image` package (for `imread`, `fspecial`,
# `imfilter`). On macOS:
#   brew install octave && octave --eval "pkg install -forge image"
#
# `msssim.m`/`ssim_index_new.m` are downloaded into $REF_DIR (default
# target/ref-oracle, gitignored and excluded from the packaged crate). They are
# academically licensed — research use only — so they are fetched on demand and
# never committed or published.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
FIXTURES="$REPO_ROOT/tests/fixtures/ms_ssim"
REF_DIR="${IQA_REF_ORACLE_DIR:-$REPO_ROOT/target/ref-oracle}"
MSSSIM_ZIP_URL="https://ece.uwaterloo.ca/~z70wang/research/ssim/msssim.zip"
MSSSIM_ZIP_SHA256="ff1426726ffa50892627407da64141d5ca0e16d48c80eb38a74d63487606602e"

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

echo ">> fetching reference msssim.m (research-use-only; not committed)..." >&2
fetch "$MSSSIM_ZIP_URL" "$MSSSIM_ZIP_SHA256" "$REF_DIR/msssim.zip"
( cd "$REF_DIR" && unzip -o msssim.zip msssim.m ssim_index_new.m >/dev/null )

# Driver: print the Rust GOLDENS table from msssim.m over each fixture pair.
cat > "$REF_DIR/gen_msssim.m" <<'OCTAVE'
pkg load image;
% msssim.m takes samples on a 0..255 scale. A 16-bit plane is divided by 257, which
% keeps its extra precision as a fraction.
function x = to_8bit_domain(raw)
  x = double(raw) / (double(intmax(class(raw))) / 255);
end
fixdir = argv(){1};
cases = {
  'gradient_lo',  'gradient_ref.pgm', 'gradient_lo.pgm';
  'gradient_hi',  'gradient_ref.pgm', 'gradient_hi.pgm';
  'solid_dist',   'solid_ref.pgm',    'solid_dist.pgm';
  'texture_dist', 'texture_ref.pgm',  'texture_dist.pgm';
  'odd_square',   'odd_square_ref.pgm', 'odd_square_dist.pgm';
  'odd_rect',     'odd_rect_ref.pgm',   'odd_rect_dist.pgm';
  'odd_deep',     'odd_deep_ref.pgm',   'odd_deep_dist.pgm';
  'sixteen_bit',  'sixteen_bit_ref.pgm', 'sixteen_bit_dist.pgm';
  'photo_stream', '../photos/stream_ref.pgm', '../photos/stream_dist.pgm';
  'photo_fruit', '../photos/fruit_ref.pgm', '../photos/fruit_dist.pgm';
  'photo_flower', '../photos/flower_ref.pgm', '../photos/flower_dist.pgm';
  'photo_stone', '../photos/stone_ref.pgm', '../photos/stone_dist.pgm';
};
printf('// Wang msssim.m MS-SSIM, via scripts/gen-msssim-goldens.sh.\n');
printf('const GOLDENS: &[(&str, f64)] = &[\n');
for i = 1:size(cases, 1)
  a = to_8bit_domain(imread(fullfile(fixdir, cases{i, 2})));
  b = to_8bit_domain(imread(fullfile(fixdir, cases{i, 3})));
  printf('    ("%s", %.10f),\n', cases{i, 1}, msssim(a, b));
end
printf('];\n');
OCTAVE

echo ">> scoring fixtures with msssim.m..." >&2
octave --no-gui --norc --path "$REF_DIR" "$REF_DIR/gen_msssim.m" "$FIXTURES"
