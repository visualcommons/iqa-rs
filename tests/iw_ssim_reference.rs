//! Numerical cross-validation of `iqa::iwssim` against an independent reference.
//!
//! Unlike the property battery (which checks algorithm-agnostic invariants),
//! this pins absolute IW-SSIM values on fixed inputs, so a transcription or
//! algebra slip in the port — a misbuilt pyramid, a misaligned pooling crop, a
//! wrong GSM term — moves the number out of band and fails here.
//!
//! The committed [`GOLDENS`] are produced by `scripts/gen-iwssim-goldens.sh`,
//! which runs the **original reference implementation** — Wang & Li's `iwssim.m`
//! (with its `scale_quality_maps.m`, `info_content_weight_map.m`, `imenlarge2.m`
//! helpers and Simoncelli's matlabPyrTools) — under Octave on these exact
//! fixtures. `iqa::iwssim` reproduces that five-scale metric, so this pins our
//! output to the canonical source of truth, not a paraphrase of it.
//! `scripts/gen-iwssim-goldens.py` is an independent NumPy/`pyrtools`
//! reimplementation kept as a no-Octave cross-check; it reproduces the same
//! values. The fixtures are **grayscale**, so the luma path has no
//! color-conversion freedom and a single plane is compared.
//!
//! The references are non-degenerate (a gradient and a high-frequency texture):
//! IW-SSIM weights come from a model of the *reference*, so a flat reference
//! would make the reference implementation's covariance singular. Every fixture is
//! at least 176x176, the smallest size the reference scores, so all five scales
//! run. The 192x192 cases halve evenly at every scale; `odd_rect` (179x191) and
//! `sixteen_bit` (177x185) do not.
//!
//! Fixtures are written by the `#[ignore]`d [`write_iw_ssim_fixtures`] below; if
//! you regenerate them you must regenerate the goldens too.
#![cfg(feature = "iw-ssim")]

mod common;

use std::path::{Path, PathBuf};

use common::{
    Fixture, Gray8, Gray16, Image, color_cases, gray8, gray16, planes_from_gray, score_color_case,
};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma};
use iqa::{IwssimOptions, SsimMode, iwssim};

/// Committed PGM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/iw_ssim";

/// `(case, reference.pgm, distorted.pgm)`, kept in lockstep with the generator.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
    ("texture_lo", "texture_ref.pgm", "texture_lo.pgm"),
    ("texture_hi", "texture_ref.pgm", "texture_hi.pgm"),
    ("odd_rect", "odd_rect_ref.pgm", "odd_rect_dist.pgm"),
    ("sixteen_bit", "sixteen_bit_ref.pgm", "sixteen_bit_dist.pgm"),
    (
        "photo_stream",
        "../photos/stream_ref.pgm",
        "../photos/stream_dist.pgm",
    ),
    (
        "photo_fruit",
        "../photos/fruit_ref.pgm",
        "../photos/fruit_dist.pgm",
    ),
    (
        "photo_flower",
        "../photos/flower_ref.pgm",
        "../photos/flower_dist.pgm",
    ),
    (
        "photo_stone",
        "../photos/stone_ref.pgm",
        "../photos/stone_dist.pgm",
    ),
];

/// Five-scale IW-SSIM from the reference `iwssim.m`, via
/// `scripts/gen-iwssim-goldens.sh`. Regenerate after changing the fixtures.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 0.9702100404),
    ("gradient_hi", 0.7542727821),
    ("texture_lo", 0.9971933547),
    ("texture_hi", 0.9811401036),
    ("odd_rect", 0.9683509221),
    ("sixteen_bit", 0.9683400000),
    ("photo_stream", 0.9995385300),
    ("photo_fruit", 0.9972358699),
    ("photo_flower", 0.9950796549),
    ("photo_stone", 0.9841705141),
];

/// `(case, Luma mode, RgbAveraged mode)` for [`color_cases`], from
/// `scripts/gen-iwssim-goldens.py`. The authors' code takes a single 8-bit-range
/// plane, so the second implementation is the reference for color.
const COLOR_GOLDENS: &[(&str, f64, f64)] = &[
    ("p3_10_bit", 0.9708887332, 0.9685283046),
    ("bt2020_12_bit", 0.9709035959, 0.9684642633),
    ("adobe_16_bit", 0.9713172548, 0.9684623362),
    ("prophoto_16_bit", 0.9705227223, 0.9684623362),
    ("srgb_float", 0.9700324858, 0.9680014896),
    ("p3_float", 0.9702353239, 0.9680014896),
];

/// One unit in the last digit the generators print. Rounding alone accounts for
/// half of it.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_reference_iwssim() {
    for &(label, ref_pgm, dist_pgm) in CASES {
        let ours =
            score(ref_pgm, dist_pgm).unwrap_or_else(|e| panic!("{label}: iwssim errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.10} reference={golden:.10} (Δ={delta:.1e})");
        assert!(
            delta <= TOLERANCE,
            "{label}: ours={ours:.10} reference={golden:.10} (|Δ|={delta:.1e} > {TOLERANCE:e})",
        );
    }
}

#[test]
fn matches_reference_for_every_depth_and_color() {
    let plane = |name| {
        let image = open(name).into_luma16();
        (image.dimensions(), image.into_raw())
    };
    let (size, reference) = plane("sixteen_bit_ref.pgm");
    let (_, distorted) = plane("sixteen_bit_dist.pgm");
    let [a, b] = [&reference, &distorted].map(|gray| planes_from_gray(size.0, gray));

    let cases = color_cases();
    assert_eq!(cases.len(), COLOR_GOLDENS.len());
    for ((case, color, store), &(golden_case, luma, rgb)) in cases.into_iter().zip(COLOR_GOLDENS) {
        assert_eq!(case, golden_case);
        for (mode, golden) in [(SsimMode::Luma, luma), (SsimMode::RgbAveraged, rgb)] {
            let opts = IwssimOptions::new().with_mode(mode);
            let ours = score_color_case(
                size,
                [&a, &b],
                (color, store),
                |x, y| iwssim(x, y, opts),
                |x, y| iwssim(x, y, opts),
            );
            let delta = (ours - golden).abs();
            assert!(
                delta <= TOLERANCE,
                "{case} {mode:?}: ours={ours:.10} reference={golden:.10} (|Δ|={delta:.1e})",
            );
        }
    }
}

/// Scores a committed fixture pair at the bit depth it was stored in.
///
/// The fixtures are grayscale, so the two modes coincide and either pins the
/// luma path.
fn score(ref_pgm: &str, dist_pgm: &str) -> iqa::Result<f64> {
    let opts = IwssimOptions::new().with_mode(SsimMode::Luma709);
    match (open(ref_pgm), open(dist_pgm)) {
        (DynamicImage::ImageLuma8(r), DynamicImage::ImageLuma8(d)) => {
            let gray = |i: GrayImage| Image::gray8(i.width(), i.height(), i.into_raw());
            iwssim(&gray(r)?, &gray(d)?, opts)
        }
        (DynamicImage::ImageLuma16(r), DynamicImage::ImageLuma16(d)) => {
            let gray = |i: ImageBuffer<Luma<u16>, Vec<u16>>| {
                Image::gray16(i.width(), i.height(), i.into_raw())
            };
            iwssim(&gray(r)?, &gray(d)?, opts)
        }
        _ => panic!("{ref_pgm}, {dist_pgm}: not a pair of 8-bit or 16-bit PGMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features iw-ssim --test iw_ssim_reference \
             write_iw_ssim_fixtures -- --ignored` to (re)generate fixtures.",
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
/// and the reference generator consume these exact files, so they are the single
/// source of truth. All are grayscale; distortions reuse the
/// deterministic `Fixture::distort` from `tests/common`.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Gray8::base(192, 192);
    let texture = gray8(192, 192, texture_sample);
    let odd_rect = gray8(179, 191, texture_sample);
    let sixteen_bit = gray16(177, 185, texture_sample16);
    vec![
        ("gradient_ref.pgm", pgm8(&Gray8::base(192, 192))),
        ("gradient_lo.pgm", pgm8(&Gray8::distort(&gradient, 10.0))),
        ("gradient_hi.pgm", pgm8(&Gray8::distort(&gradient, 40.0))),
        ("texture_ref.pgm", pgm8(&gray8(192, 192, texture_sample))),
        ("texture_lo.pgm", pgm8(&Gray8::distort(&texture, 10.0))),
        ("texture_hi.pgm", pgm8(&Gray8::distort(&texture, 30.0))),
        ("odd_rect_ref.pgm", pgm8(&odd_rect)),
        ("odd_rect_dist.pgm", pgm8(&Gray8::distort(&odd_rect, 40.0))),
        ("sixteen_bit_ref.pgm", pgm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.pgm",
            pgm16(&Gray16::distort(&sixteen_bit, 40.0)),
        ),
    ]
}

/// A high-frequency grayscale texture, so the pyramid's coarse scales see
/// structure that the fine scales do — exercising the multi-scale combination
/// and a well-conditioned reference covariance for the GSM weighting.
fn texture_sample(x: u32, y: u32) -> u8 {
    texture(x, y).round() as u8
}

/// The same texture at 16 bits, keeping the precision [`texture_sample`] rounds
/// away, so the low byte carries content.
fn texture_sample16(x: u32, y: u32) -> u16 {
    (texture(x, y) * 257.0).round() as u16
}

fn texture(x: u32, y: u32) -> f64 {
    let (fx, fy) = (x as f64, y as f64);
    let v = 128.0 + 70.0 * (fx * 0.42).sin() * (fy * 0.31).cos() + 25.0 * ((x ^ y) % 13) as f64;
    v.clamp(8.0, 247.0)
}

/// A binary PGM (P5): uncompressed, and read identically by the `image` crate and
/// Octave, so neither side can disagree about the pixels.
fn pgm8(img: &Image<Gray8>) -> Vec<u8> {
    let mut bytes = format!("P5\n{} {}\n255\n", img.width(), img.height()).into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// The 16-bit form of [`pgm8`]; the format stores samples big-endian.
fn pgm16(img: &Image<Gray16>) -> Vec<u8> {
    let mut bytes = format!("P5\n{} {}\n65535\n", img.width(), img.height()).into_bytes();
    bytes.extend(img.samples().iter().flat_map(|s| s.to_be_bytes()));
    bytes
}

/// Rewrites the committed PGM fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `scripts/gen-iwssim-goldens.sh` (and the `.py` cross-check).
#[test]
#[ignore = "regenerates committed PGM fixtures; rerun scripts/gen-iwssim-goldens.sh after"]
fn write_iw_ssim_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
