//! Numerical cross-validation of `iqa::butteraugli` against libjxl's own
//! reference tool.
//!
//! Our FFI shim calls libjxl's `ButteraugliDistance` → `ComputeDistanceP`, so
//! the metric is canonical *by construction* — but the Rust wrapper adds four
//! steps that a property/relative test can't catch if they silently corrupt the
//! number: sRGB color tagging, `/255` normalization, interleaved→planar packing,
//! and parameter wiring. This file pins the absolute values against libjxl
//! **v0.8.2** (the version vendored under `third_party/`), on identical pixels.
//!
//! `butteraugli_main ref.ppm dist.ppm` from v0.8.2 prints two lines: the
//! max-norm `ButteraugliDistance`, then `3-norm: <value>` from
//! `ComputeDistanceP(distmap, params, 3.0)`. With its defaults
//! (`intensity_target = 80`, `hf_asymmetry = 1.0`, `--pnorm` default `3`) — which
//! are exactly [`ButteraugliOptions::default`] — that `3-norm:` line is the value
//! we reproduce. Binary PPM (P6) is uncompressed RGB and is read as
//! nonlinear sRGB on both sides, so feeding both the *same committed `.ppm`
//! files* isolates exactly what our wrapper adds. (PPM, not PNG, because the
//! reference tool's PNG codec needs system libpng; its PNM reader is built in.)
//!
//! The committed [`GOLDENS`] were produced by `scripts/gen-butteraugli-goldens.sh`
//! (which builds the tool and prints this table). The fixtures are written by the
//! `#[ignore]`d [`write_butteraugli_fixtures`] below; if you regenerate them you
//! must regenerate the goldens too.
#![cfg(feature = "butteraugli")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Image, Srgb8, Srgb16, srgb8, srgb16};
use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use iqa::{ButteraugliOptions, butteraugli};

/// Committed PPM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/butteraugli";

/// `(case, reference.ppm, distorted.ppm)`. Butteraugli is asymmetric, so the
/// reference-first order must match the `butteraugli_main <ref> <dist>` order
/// used to generate the goldens.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.ppm", "gradient_lo.ppm"),
    ("gradient_hi", "gradient_ref.ppm", "gradient_hi.ppm"),
    ("solid_dist", "solid_ref.ppm", "solid_dist.ppm"),
    ("chroma_dist", "chroma_ref.ppm", "chroma_dist.ppm"),
    ("odd_rect", "odd_rect_ref.ppm", "odd_rect_dist.ppm"),
    ("sixteen_bit", "sixteen_bit_ref.ppm", "sixteen_bit_dist.ppm"),
];

/// Reference 3-norm values from libjxl v0.8.2 `butteraugli_main`, default params
/// (`intensity_target = 80`, `hf_asymmetry = 1.0`, `pnorm = 3`). Regenerate with
/// `scripts/gen-butteraugli-goldens.sh`.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 1.997707),
    ("gradient_hi", 6.692956),
    ("solid_dist", 1.739091),
    ("chroma_dist", 2.272068),
    ("odd_rect", 2.254013),
    ("sixteen_bit", 2.254897),
];

/// About twice the largest difference measured, for compilers and targets not
/// measured. The goldens come from x86-64 with AVX-512; Highway picks the SIMD
/// target at run time, and a target without fused multiply-add rounds
/// differently. Largest |ours - golden| over the cases:
///
/// | Target                               | -O0     | optimized |
/// |--------------------------------------|---------|-----------|
/// | x86-64 AVX-512                       | 2.7e-6  | 2.7e-6    |
/// | x86-64 AVX2                          | 2.7e-6  | 2.7e-6    |
/// | x86-64 SSE4                          | 2.04e-5 | -         |
/// | x86-64 SSE2                          | 2.04e-5 | 2.04e-5   |
/// | aarch64 NEON, SVE2-128 (emulated)    | 2.7e-6  | 2.8e-6    |
const TOLERANCE: f64 = 5e-5;

#[test]
fn matches_libjxl_butteraugli_main() {
    // Scores every case before failing, so one run shows the whole spread of a
    // platform that is out of tolerance.
    let mut misses = Vec::new();
    for &(label, ref_ppm, dist_ppm) in CASES {
        let ours = score(ref_ppm, dist_ppm)
            .unwrap_or_else(|e| panic!("{label}: butteraugli errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.9} libjxl-3-norm={golden:.6} (Δ={delta:.2e})");
        if delta > TOLERANCE || delta.is_nan() {
            misses.push(label);
        }
    }
    assert!(
        misses.is_empty(),
        "more than {TOLERANCE:e} from the reference: {misses:?}",
    );
}

/// Scores a committed fixture pair at the bit depth it was stored in.
fn score(ref_ppm: &str, dist_ppm: &str) -> iqa::Result<f64> {
    match (open(ref_ppm), open(dist_ppm)) {
        (DynamicImage::ImageRgb8(r), DynamicImage::ImageRgb8(d)) => {
            let rgb = |i: RgbImage| Image::srgb8(i.width(), i.height(), i.into_raw());
            butteraugli(&rgb(r)?, &rgb(d)?, ButteraugliOptions::default())
        }
        (DynamicImage::ImageRgb16(r), DynamicImage::ImageRgb16(d)) => {
            let rgb = |i: ImageBuffer<Rgb<u16>, Vec<u16>>| {
                Image::srgb16(i.width(), i.height(), i.into_raw())
            };
            butteraugli(&rgb(r)?, &rgb(d)?, ButteraugliOptions::default())
        }
        _ => panic!("{ref_ppm}, {dist_ppm}: not a pair of 8-bit or 16-bit PPMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features butteraugli --test butteraugli_reference \
             write_butteraugli_fixtures -- --ignored` to (re)generate fixtures.",
            path.display(),
        )
    })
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
/// and `butteraugli_main` consume these exact files, so they are the single
/// source of truth. All are RGB; distortions reuse the deterministic
/// `Fixture::distort` from `tests/common`.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Srgb8::base(64, 64);
    let solid = Srgb8::solid(64, 64, 128.0);
    let chroma = srgb8(64, 64, chroma_sample);
    let odd_rect = srgb8(61, 43, chroma_sample);
    let sixteen_bit = srgb16(61, 43, chroma_sample16);
    vec![
        ("gradient_ref.ppm", ppm8(&Srgb8::base(64, 64))),
        ("gradient_lo.ppm", ppm8(&Srgb8::distort(&gradient, 10.0))),
        ("gradient_hi.ppm", ppm8(&Srgb8::distort(&gradient, 40.0))),
        ("solid_ref.ppm", ppm8(&Srgb8::solid(64, 64, 128.0))),
        ("solid_dist.ppm", ppm8(&Srgb8::distort(&solid, 5.0))),
        ("chroma_ref.ppm", ppm8(&srgb8(64, 64, chroma_sample))),
        ("chroma_dist.ppm", ppm8(&Srgb8::distort(&chroma, 20.0))),
        ("odd_rect_ref.ppm", ppm8(&odd_rect)),
        ("odd_rect_dist.ppm", ppm8(&Srgb8::distort(&odd_rect, 20.0))),
        ("sixteen_bit_ref.ppm", ppm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.ppm",
            ppm16(&Srgb16::distort(&sixteen_bit, 20.0)),
        ),
    ]
}

/// Saturated vertical color bands with a mild vertical brightness ramp, so the
/// chroma fixture exercises the opponent (X / B-Y) channels rather than luma
/// alone.
fn chroma_sample(x: u32, y: u32, c: usize) -> u8 {
    chroma(x, y, c).round() as u8
}

/// The same bands at 16 bits, keeping the precision [`chroma_sample`] rounds
/// away, so the low byte carries content.
fn chroma_sample16(x: u32, y: u32, c: usize) -> u16 {
    (chroma(x, y, c) * 257.0).round() as u16
}

fn chroma(x: u32, y: u32, c: usize) -> f64 {
    const PALETTE: [[u8; 3]; 8] = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
        [255, 128, 0],
        [128, 0, 255],
    ];
    let band = ((x / 8) % 8) as usize;
    let base = PALETTE[band][c] as f64;
    let scale = 0.7 + 0.3 * (y % 16) as f64 / 15.0;
    base * scale
}

/// A binary PPM (P6): uncompressed, and read identically by the `image` crate and
/// the reference, so neither side can disagree about the pixels.
fn ppm8(img: &Image<Srgb8>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n255\n", img.width(), img.height()).into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// The 16-bit form of [`ppm8`]; the format stores samples big-endian.
fn ppm16(img: &Image<Srgb16>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n65535\n", img.width(), img.height()).into_bytes();
    bytes.extend(img.samples().iter().flat_map(|s| s.to_be_bytes()));
    bytes
}

/// Rewrites the committed PPM fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `scripts/gen-butteraugli-goldens.sh`.
#[test]
#[ignore = "regenerates committed PPM fixtures; rerun scripts/gen-butteraugli-goldens.sh after"]
fn write_butteraugli_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
