#!/usr/bin/env bash
#
# check-vendored.sh — verify that the hand-copied libjxl files in
# third_party/butteraugli are the ones recorded in its SHA256SUMS.
#
# The other third-party sources are Git submodules, which pin their own content.
# These files are plain copies, so nothing else would notice an accidental edit.
# Fails if a file is altered, missing, or present without a recorded hash. The
# only files that need no hash are README.md and SHA256SUMS itself, which are
# ours rather than libjxl's.
#
# Usage: ./scripts/check-vendored.sh

set -euo pipefail
# `sort` and `comm` must agree on the order.
export LC_ALL=C

cd "$(dirname "${BASH_SOURCE[0]}")/../third_party/butteraugli"

# macOS may ship only `shasum`.
if command -v sha256sum >/dev/null; then
  sha256=(sha256sum)
else
  sha256=(shasum -a 256)
fi

fail=0

if ! "${sha256[@]}" -c SHA256SUMS; then
  echo "::error::a vendored Butteraugli file is altered or missing" >&2
  fail=1
fi

# Each SHA256SUMS line is a 64-digit hash, two separator characters, the path.
unrecorded=$(comm -13 \
  <(cut -c67- SHA256SUMS | sort) \
  <(find . ! -type d ! -path ./README.md ! -path ./SHA256SUMS | sed 's|^\./||' | sort))
if [ -n "$unrecorded" ]; then
  echo "::error::files in third_party/butteraugli without a recorded hash:" >&2
  printf '%s\n' "$unrecorded" >&2
  fail=1
fi

exit "$fail"
