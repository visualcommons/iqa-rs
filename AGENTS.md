# iqa

`iqa` provides a single, ergonomic API over the patchwork of visual quality assessment metrics available in the Rust ecosystem. It wraps existing crates where they exist and fills in the gaps where they don't, so you can compute PSNR, SSIMULACRA2, and friends without juggling a different type, color space, and pixel format for each one.

## Implementation Expectations

- Prefer original implementations even if it is not native Rust
- Every IQA is feature-gated
- Non-rust libraries and dependencies are vendored as a Git submodule in `third_party/`
  - `third_party/butteraugli/` is a deliberate exception: it holds 16 files copied from libjxl, because the full libjxl repository is far larger than what is needed. CI checks them against `SHA256SUMS` with `scripts/check-vendored.sh`; do not edit them

## Audited code

`.countersign/config.toml` lists code that a person reads and signs. Changing it is allowed and never
blocks a merge, but every change costs a person another review before the next release. After a commit
that does so, the `post-commit` hook names the files. If you did not mean to change them, undo that
part: identical content needs no new review. If you did, carry on, and explain nothing.

Only a person audits. Agents never run `countersign init`, sign or waive, and never edit
`.countersign/signers` or `.countersign/records/`.

There is one exception, made once at the maintainer's explicit request: an agent read the first scope
and signed it with the maintainer's key. Those are the two records dated 2026-12-28,
`20261228T062741Z-30b58e4e2d3588ea.toml` and `20261228T062820Z-1266f4ff867b9d95.toml`. `countersign`
reports their files as audited, but they do not mean that a person has read the code.
