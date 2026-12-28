# List available recipes
default:
    @just --list

# Format all code
format:
    cargo fmt

# Check formatting without modifying files
format-check:
    cargo fmt --check

# The recipes below name `psnr-hvs-m` and `iw-ssim` because the default features leave them out.

# Run the linter
lint:
    cargo clippy --features psnr-hvs-m,iw-ssim -- -D warnings

# Run the linter and apply fixes
lint-fix:
    cargo clippy --fix --features psnr-hvs-m,iw-ssim --allow-dirty --allow-staged

# Run the test suite. The examples in README.md and MIGRATION.md need `gamut-core-4`.
test:
    cargo test --features psnr-hvs-m,iw-ssim,gamut-core-4

# Build the documentation as docs.rs does and deny warnings. Then look for broken links in
# that of private items and of iqa-cli too.
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features --features full,psnr-hvs-m,iw-ssim,vendored-lcms2,gamut-core-4
    RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links" cargo doc --no-deps --document-private-items --no-default-features --features full,psnr-hvs-m,iw-ssim,vendored-lcms2,gamut-core-4
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items -p iqa-cli --features psnr-hvs-m,iw-ssim,tiff,exr,avif,jxl

# Measure the time and peak memory of SSIM, MS-SSIM and IW-SSIM on large images.
# Options: `--metric NAME`, `--megapixels 1,4,16,100`, `--runs 3`.
bench *args:
    cargo bench --no-default-features --features ssim,ms-ssim,iw-ssim --bench large_images -- {{args}}

# Generate a code coverage report
coverage:
    cargo llvm-cov --features psnr-hvs-m,iw-ssim

# Measure compiled size per feature combo and verify the FFI compiles away
size:
    ./scripts/check-size.sh

# --- Mutation testing -------------------------------------------------------
# Install once with `cargo install cargo-mutants`. A surviving (MISSED) mutant
# is a hole in the suite; the bar is zero survivors except the documented
# equivalents in `.cargo/mutants.toml`. Features are scoped per metric so each
# run rebuilds only what its metric needs.

# Mutation-test PSNR.
mutants-psnr:
    cargo mutants --no-default-features --features psnr -f src/psnr.rs

# Mutation-test SSIM. `ms-ssim` and `iw-ssim` are enabled too: src/ssim.rs also
# computes the contrast-structure (cs) term and the per-position cs/full maps,
# which only MS-SSIM and IW-SSIM consume, so their tests are what pin those lines.
mutants-ssim:
    cargo mutants --no-default-features --features ssim,ms-ssim,iw-ssim -f src/ssim.rs

# Mutation-test DSSIM (the transform itself; `dssim` pulls in `ssim`).
mutants-dssim:
    cargo mutants --no-default-features --features dssim -f src/dssim.rs

# Mutation-test the image and color model every metric reads its input through,
# including the Rec.709 luma weights and the channel selection. `ssim` is enabled
# as the user of the minimum-size check, and `delta-e-itp` and `pu21` as those of
# display light.
mutants-model:
    cargo mutants --no-default-features --features psnr,ssim,delta-e-itp,pu21 -f src/image.rs -f src/color.rs

# Needs uv, Octave, CMake, Ninja, and a C++ compiler. `just check-goldens ssim` checks one metric.
# Run the reference programs again and compare their scores with the committed ones.
check-goldens *args:
    ./scripts/check-goldens.py {{args}}

# Mutation-test the model and all three previously-untested metrics.
mutants: mutants-model mutants-psnr mutants-ssim mutants-dssim

# Audit sweep over the already-"stable" metrics. Slow: the FFI metrics rebuild
# vendored C/C++. cargo-mutants only mutates the Rust wrappers; the C++ cores
# stay pinned by their golden reference tests.
mutants-sweep:
    cargo mutants --no-default-features --features ms-ssim -f src/ms_ssim.rs
    cargo mutants --no-default-features --features iw-ssim -f src/iw_ssim.rs
    cargo mutants --no-default-features --features psnr-hvs-m -f src/psnr_hvs_m.rs
    cargo mutants --no-default-features --features ciede2000 -f src/ciede2000.rs
    cargo mutants --no-default-features --features delta-e-itp -f src/delta_e_itp.rs
    cargo mutants --no-default-features --features pu21 -f src/pu21.rs
    cargo mutants --no-default-features --features cvvdp -f 'src/cvvdp/*.rs'
    cargo mutants --no-default-features --features ssimulacra2,vendored-lcms2 -f src/ssimulacra2/mod.rs -f src/ssimulacra2/ffi.rs
    cargo mutants --no-default-features --features butteraugli,vendored-lcms2 -f src/butteraugli/mod.rs -f src/butteraugli/ffi.rs

# Read and sign audited code. Needs mise, on Linux.
countersign *args:
    ./scripts/countersign.sh {{args}}

# List audited code that changed since a person signed it. Fails if any did, unless given `--report`.
check-audits *args:
    ./scripts/countersign.sh check {{args}}
