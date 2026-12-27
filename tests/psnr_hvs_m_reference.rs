//! Numerical cross-validation of `iqa::psnr_hvs_m` against an independent
//! reference.
//!
//! Unlike the property battery (which checks algorithm-agnostic invariants),
//! this pins absolute PSNR-HVS-M values on fixed inputs, so a transcription or
//! algebra slip in the port — a wrong CSF/mask entry, a misnormalized DCT, the
//! masking threshold applied to the wrong coefficients — moves the number out of
//! band and fails here.
//!
//! The committed [`GOLDENS`] are produced by `scripts/gen-psnrhvs-goldens.sh`,
//! which runs the **original reference implementation** — Ponomarenko's
//! `psnrhvsm.m` — under Octave on these exact fixtures. `iqa::psnr_hvs_m` is a
//! direct port of that script, so this pins our output to the canonical source
//! of truth, not a paraphrase of it. `scripts/gen-psnrhvs-goldens.py` is an
//! independent NumPy reimplementation kept as a no-Octave cross-check; it
//! reproduces the same values. The fixtures are **grayscale**, so the luma path
//! has no color-conversion freedom and a single plane is compared.
//!
//! Fixtures are written by the `#[ignore]`d [`write_psnr_hvs_m_fixtures`] below;
//! if you regenerate them you must regenerate the goldens too.
#![cfg(feature = "psnr-hvs-m")]

mod common;

use std::path::{Path, PathBuf};

use common::{
    Fixture, Gray8, Gray16, Image, color_cases, gray8, gray16, planes_from_gray, score_color_case,
};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma};
use iqa::{PsnrHvsMode, PsnrHvsOptions, psnr_hvs_m};

/// Committed PGM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/psnr_hvs_m";

/// `(case, reference.pgm, distorted.pgm)`, kept in lockstep with the generator.
/// The 8-bit gradient, solid, and texture fixtures are 64x64 (64 non-overlapping
/// 8x8 blocks); `odd_rect` and `sixteen_bit` are 61x43, which leaves a partial
/// block on both axes for the metric to skip.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
    ("solid_dist", "solid_ref.pgm", "solid_dist.pgm"),
    ("texture_dist", "texture_ref.pgm", "texture_dist.pgm"),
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

/// PSNR-HVS-M (dB) from the reference `psnrhvsm.m`, via
/// `scripts/gen-psnrhvs-goldens.sh`. Regenerate after changing the fixtures.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 38.0188488619),
    ("gradient_hi", 23.5810204891),
    ("solid_dist", 40.9241109100),
    ("texture_dist", 33.6021628965),
    ("odd_rect", 26.0209791788),
    ("sixteen_bit", 26.0326003421),
    ("photo_stream", 63.4995017343),
    ("photo_fruit", 50.9581335479),
    ("photo_flower", 44.9052744032),
    ("photo_stone", 38.8891175030),
];

/// `(case, Luma mode, RgbAveraged mode)` for [`color_cases`], from
/// `scripts/gen-psnrhvs-goldens.py`. The authors' code takes a single 8-bit-range
/// plane, so the second implementation is the reference for color.
const COLOR_GOLDENS: &[(&str, f64, f64)] = &[
    ("p3_10_bit", 28.2803649678, 26.3859531753),
    ("bt2020_12_bit", 28.2832778178, 26.3629725285),
    ("adobe_16_bit", 28.5224048077, 26.3679902789),
    ("prophoto_16_bit", 28.0208823559, 26.3679902789),
    ("srgb_float", 26.1988879683, 24.4297898501),
    ("p3_float", 26.3209071460, 24.4297898501),
];

/// One unit in the last digit the generators print. Rounding alone accounts for
/// half of it.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_reference_psnr_hvs_m() {
    for &(label, ref_pgm, dist_pgm) in CASES {
        let ours =
            score(ref_pgm, dist_pgm).unwrap_or_else(|e| panic!("{label}: psnr_hvs_m errored: {e}"));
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
        for (mode, golden) in [(PsnrHvsMode::Luma, luma), (PsnrHvsMode::RgbAveraged, rgb)] {
            let opts = PsnrHvsOptions::new().with_mode(mode);
            let ours = score_color_case(
                size,
                [&a, &b],
                (color, store),
                |x, y| psnr_hvs_m(x, y, opts),
                |x, y| psnr_hvs_m(x, y, opts),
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
    let opts = PsnrHvsOptions::new().with_mode(PsnrHvsMode::Luma709);
    match (open(ref_pgm), open(dist_pgm)) {
        (DynamicImage::ImageLuma8(r), DynamicImage::ImageLuma8(d)) => {
            let gray = |i: GrayImage| Image::gray8(i.width(), i.height(), i.into_raw());
            psnr_hvs_m(&gray(r)?, &gray(d)?, opts)
        }
        (DynamicImage::ImageLuma16(r), DynamicImage::ImageLuma16(d)) => {
            let gray = |i: ImageBuffer<Luma<u16>, Vec<u16>>| {
                Image::gray16(i.width(), i.height(), i.into_raw())
            };
            psnr_hvs_m(&gray(r)?, &gray(d)?, opts)
        }
        _ => panic!("{ref_pgm}, {dist_pgm}: not a pair of 8-bit or 16-bit PGMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features psnr-hvs-m --test psnr_hvs_m_reference \
             write_psnr_hvs_m_fixtures -- --ignored` to (re)generate fixtures.",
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
    let gradient = Gray8::base(64, 64);
    let solid = Gray8::solid(64, 64, 128.0);
    let texture = gray8(64, 64, texture_sample);
    let odd_rect = gray8(61, 43, texture_sample);
    let sixteen_bit = gray16(61, 43, texture_sample16);
    vec![
        ("gradient_ref.pgm", pgm8(&Gray8::base(64, 64))),
        ("gradient_lo.pgm", pgm8(&Gray8::distort(&gradient, 10.0))),
        ("gradient_hi.pgm", pgm8(&Gray8::distort(&gradient, 40.0))),
        ("solid_ref.pgm", pgm8(&Gray8::solid(64, 64, 128.0))),
        ("solid_dist.pgm", pgm8(&Gray8::distort(&solid, 5.0))),
        ("texture_ref.pgm", pgm8(&gray8(64, 64, texture_sample))),
        ("texture_dist.pgm", pgm8(&Gray8::distort(&texture, 20.0))),
        ("odd_rect_ref.pgm", pgm8(&odd_rect)),
        ("odd_rect_dist.pgm", pgm8(&Gray8::distort(&odd_rect, 40.0))),
        ("sixteen_bit_ref.pgm", pgm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.pgm",
            pgm16(&Gray16::distort(&sixteen_bit, 40.0)),
        ),
    ]
}

/// A high-frequency grayscale texture, so blocks carry the AC energy that the
/// contrast-masking step acts on.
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
/// `scripts/gen-psnrhvs-goldens.sh`.
#[test]
#[ignore = "regenerates committed PGM fixtures; rerun scripts/gen-psnrhvs-goldens.sh after"]
fn write_psnr_hvs_m_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
