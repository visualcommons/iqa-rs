#!/usr/bin/env bash
# Run countersign (https://github.com/getkono/countersign) at the version pinned here, which mise
# downloads. Without arguments it opens the review. It has binaries for Linux only.
set -euo pipefail
exec mise exec github:getkono/countersign@0.1.0-rc.3 -- countersign "$@"
