//! Numerical cross-validation of `iqa::msssim` against an independent reference.
//!
//! Unlike the property battery (which checks algorithm-agnostic invariants),
//! this pins absolute MS-SSIM values on fixed inputs, so a transcription or
//! algebra slip in the port — wrong weight, misaligned downsample, a swapped
//! contrast-structure term — moves the number out of band and fails here.
//!
//! The committed [`GOLDENS`] are produced by `scripts/gen-msssim-goldens.sh`,
//! which runs the **original reference implementation** — Wang/Simoncelli/Bovik's
//! `msssim.m` — under Octave on these exact fixtures. `iqa::msssim` reproduces
//! that five-scale metric, so this pins our output to the canonical source of
//! truth, not a paraphrase of it. `scripts/gen-msssim-goldens.py` is an
//! independent NumPy reimplementation kept as a no-Octave cross-check; it
//! reproduces the same values. The fixtures are **grayscale**, so the luma path
//! has no color-conversion freedom and a single plane is compared.
//!
//! Fixtures are written by the `#[ignore]`d [`write_ms_ssim_fixtures`] below; if
//! you regenerate them you must regenerate the goldens too.
#![cfg(feature = "ms-ssim")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Gray8, Image, gray8};
use iqa::{MsssimOptions, SsimMode, msssim};

/// Committed PGM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/ms_ssim";

/// `(case, reference.pgm, distorted.pgm)`, kept in lockstep with the generator.
///
/// Every fixture is at least 176 pixels on each side, the smallest size the
/// reference scores, so the goldens exercise all five scales. The 192x192 cases
/// halve evenly at every scale; the `odd_*` cases do not:
///
/// - `odd_square`: 177, 89, 45, 23, 12: odd on both axes at the finest scales.
/// - `odd_rect`: 183x191, with a different width and height.
/// - `odd_deep`: 216x184, even until 27 and 23, so only the coarsest halving
///   rounds, as it does for a 1080-pixel side at 135.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
    ("solid_dist", "solid_ref.pgm", "solid_dist.pgm"),
    ("texture_dist", "texture_ref.pgm", "texture_dist.pgm"),
    ("odd_square", "odd_square_ref.pgm", "odd_square_dist.pgm"),
    ("odd_rect", "odd_rect_ref.pgm", "odd_rect_dist.pgm"),
    ("odd_deep", "odd_deep_ref.pgm", "odd_deep_dist.pgm"),
];

/// Five-scale MS-SSIM from the reference `msssim.m`, via
/// `scripts/gen-msssim-goldens.sh`. Regenerate after changing the fixtures.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 0.985502),
    ("gradient_hi", 0.859923),
    ("solid_dist", 0.981648),
    ("texture_dist", 0.992655),
    ("odd_square", 0.974334),
    ("odd_rect", 0.974302),
    ("odd_deep", 0.974145),
];

/// One unit in the last digit the generators print. Rounding alone accounts for
/// half of it. Dropping an odd trailing row, or normalizing the five weights,
/// moves at least one case by more than this.
const TOLERANCE: f64 = 1e-6;

#[test]
fn matches_reference_msssim() {
    for &(label, ref_pgm, dist_pgm) in CASES {
        let reference = load(&fixture_path(ref_pgm));
        let distorted = load(&fixture_path(dist_pgm));

        // Grayscale input: the two modes coincide, so either pins the luma path.
        let ours = msssim(
            &reference,
            &distorted,
            MsssimOptions {
                mode: SsimMode::Luma709,
            },
        )
        .unwrap_or_else(|e| panic!("{label}: msssim errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        eprintln!("{label}: ours={ours:.6} reference={golden:.6} (Δ={delta:.6})");
        assert!(
            delta <= TOLERANCE,
            "{label}: ours={ours:.9} reference={golden:.6} (|Δ|={delta:.9} > {TOLERANCE})",
        );
    }
}

/// Decodes a committed grayscale fixture into the `iqa` input type.
fn load(path: &Path) -> Image<Gray8> {
    let decoded = image::open(path)
        .unwrap_or_else(|e| {
            panic!(
                "open {}: {e}\n\
                 Run `cargo test --features ms-ssim --test ms_ssim_reference \
                 write_ms_ssim_fixtures -- --ignored` to (re)generate fixtures.",
                path.display(),
            )
        })
        .to_luma8();
    let (width, height) = decoded.dimensions();
    Image::gray8(width, height, decoded.into_raw()).expect("fixture dimensions match its buffer")
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name)
}

fn golden(label: &str) -> f64 {
    GOLDENS
        .iter()
        .find(|(l, _)| *l == label)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("no golden recorded for case `{label}`"))
}

// ---------------------------------------------------------------------------
// Fixture generation
// ---------------------------------------------------------------------------

/// The complete set of committed fixture images, by filename. Both the Rust test
/// and the reference generator consume these exact files, so they are the single
/// source of truth. All are 8-bit grayscale; distortions reuse the deterministic
/// `Fixture::distort` from `tests/common`.
fn fixtures() -> Vec<(&'static str, Image<Gray8>)> {
    let gradient = Gray8::base(192, 192);
    let solid = Gray8::solid(192, 192, 128.0);
    let texture = gray8(192, 192, texture_sample);
    let odd_square = gray8(177, 177, texture_sample);
    let odd_rect = gray8(183, 191, texture_sample);
    let odd_deep = gray8(216, 184, texture_sample);
    vec![
        ("gradient_ref.pgm", Gray8::base(192, 192)),
        ("gradient_lo.pgm", Gray8::distort(&gradient, 10.0)),
        ("gradient_hi.pgm", Gray8::distort(&gradient, 40.0)),
        ("solid_ref.pgm", Gray8::solid(192, 192, 128.0)),
        ("solid_dist.pgm", Gray8::distort(&solid, 5.0)),
        ("texture_ref.pgm", gray8(192, 192, texture_sample)),
        ("texture_dist.pgm", Gray8::distort(&texture, 20.0)),
        ("odd_square_dist.pgm", Gray8::distort(&odd_square, 40.0)),
        ("odd_square_ref.pgm", odd_square),
        ("odd_rect_dist.pgm", Gray8::distort(&odd_rect, 40.0)),
        ("odd_rect_ref.pgm", odd_rect),
        ("odd_deep_dist.pgm", Gray8::distort(&odd_deep, 40.0)),
        ("odd_deep_ref.pgm", odd_deep),
    ]
}

/// A high-frequency grayscale texture, so the pyramid's coarse scales see
/// structure that the fine scales do — exercising the multi-scale combination
/// rather than a single dominant scale.
fn texture_sample(x: u32, y: u32) -> u8 {
    let (fx, fy) = (x as f64, y as f64);
    let v = 128.0 + 70.0 * (fx * 0.42).sin() * (fy * 0.31).cos() + 25.0 * ((x ^ y) % 13) as f64;
    v.round().clamp(8.0, 247.0) as u8
}

/// Rewrites the committed PGM fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `scripts/gen-msssim-goldens.py`.
#[test]
#[ignore = "regenerates committed PGM fixtures; rerun scripts/gen-msssim-goldens.py after"]
fn write_ms_ssim_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, img) in fixtures() {
        // Hand-written binary PGM (P5): uncompressed 8-bit grayscale, read
        // identically by the `image` crate and any reference tool, so neither
        // side can disagree about the pixels.
        let mut bytes = format!("P5\n{} {}\n255\n", img.width(), img.height()).into_bytes();
        bytes.extend_from_slice(img.samples());
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
