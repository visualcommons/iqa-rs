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

# Run the test suite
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

# Needs `cargo install cargo-mutants`. `just mutants iw-ssim` takes one metric; `model` is the
# image and color types. A mutant that is missed is a hole in the tests. Skips the C++.
# Break the code in every way cargo-mutants knows, and check that a test fails each time.
mutants metric:
    CARGO_PROFILE_DEV_OPT_LEVEL=1 cargo mutants --no-default-features \
        --features {{ if metric == "model" { "full,iw-ssim,vendored-lcms2,gamut-core-4" } else { metric + ",vendored-lcms2" } }} \
        {{ if metric == "model" { "-f src/image.rs -f src/color.rs" } else { "-f 'src/" + replace(metric, "-", "_") + ".rs' -f 'src/" + replace(metric, "-", "_") + "/*.rs'" } }}

# Needs uv, Octave, CMake, Ninja, and a C++ compiler. `just check-goldens ssim` checks one metric.
# Run the reference programs again and compare their scores with the committed ones.
check-goldens *args:
    ./scripts/check-goldens.py {{args}}

# Read and sign audited code. Needs mise, on Linux.
countersign *args:
    ./scripts/countersign.sh {{args}}

# List audited code that changed since a person signed it. Fails if any did, unless given `--report`.
check-audits *args:
    ./scripts/countersign.sh check {{args}}
