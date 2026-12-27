//! Numerical cross-validation of `iqa::ciede2000` against the `colour-science`
//! reference (the de-facto authority for color science in Python).
//!
//! The Sharma–Wu–Dalal test set (reproduced in `src/ciede2000.rs`'s inline
//! tests) pins the ΔE₀₀ *formula* on CIELAB inputs to four decimals. This file
//! pins the rest of the pipeline that those tests can't see: `/255`
//! normalization, the sRGB EOTF, the linear-sRGB→XYZ matrix, the XYZ→CIELAB
//! (D65) conversion, and the per-pixel mean. `scripts/gen-ciede2000-goldens.py`
//! runs `colour.sRGB_to_XYZ → colour.XYZ_to_Lab → colour.difference.
//! delta_E_CIE2000` over the same committed PPM fixtures and averages, so
//! feeding both sides the *same* `.ppm` files isolates exactly what our pipeline
//! computes. Binary PPM (P6) is uncompressed sRGB, read identically by the
//! `image` crate and NumPy, so neither side can disagree about the pixels.
//!
//! The committed [`GOLDENS`], [`GOLDENS_SAME_MATRIX`], and [`COLOR_GOLDENS`] were produced by
//! `scripts/gen-ciede2000-goldens.py`. The fixtures are written by the
//! `#[ignore]`d [`write_ciede2000_fixtures`] below; if you regenerate them you
//! must regenerate the goldens too.
#![cfg(feature = "ciede2000")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Image, Rgb8, Rgb16, color_cases, score_color_case, srgb8, srgb16};
use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use iqa::{Ciede2000Options, ciede2000};

/// Committed PPM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/ciede2000";

/// `(case, reference.ppm, distorted.ppm)`. ΔE₀₀ is symmetric, but the
/// reference-first order mirrors the generator for clarity.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.ppm", "gradient_lo.ppm"),
    ("gradient_hi", "gradient_ref.ppm", "gradient_hi.ppm"),
    ("solid_dist", "solid_ref.ppm", "solid_dist.ppm"),
    ("chroma_dist", "chroma_ref.ppm", "chroma_dist.ppm"),
    ("odd_rect", "odd_rect_ref.ppm", "odd_rect_dist.ppm"),
    ("sixteen_bit", "sixteen_bit_ref.ppm", "sixteen_bit_dist.ppm"),
    (
        "photo_stream",
        "../photos/stream_ref.ppm",
        "../photos/stream_dist.ppm",
    ),
    (
        "photo_fruit",
        "../photos/fruit_ref.ppm",
        "../photos/fruit_dist.ppm",
    ),
    (
        "photo_flower",
        "../photos/flower_ref.ppm",
        "../photos/flower_dist.ppm",
    ),
    (
        "photo_stone",
        "../photos/stone_ref.ppm",
        "../photos/stone_dist.ppm",
    ),
];

/// Mean ΔE₀₀ from `colour-science` as it ships. Its sRGB→XYZ matrix has the four
/// decimals IEC 61966-2-1 prints and ours has seven, so this comparison cannot be
/// tighter than that rounding: see [`MATRIX_TOLERANCE`]. Regenerate both tables
/// with `uv run scripts/gen-ciede2000-goldens.py`.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 4.6033485134),
    ("gradient_hi", 15.2786795222),
    ("solid_dist", 3.1690492922),
    ("chroma_dist", 2.9700711663),
    ("odd_rect", 3.0338749904),
    ("sixteen_bit", 3.0344845445),
    ("photo_stream", 1.7433952725),
    ("photo_fruit", 4.1039736415),
    ("photo_flower", 1.7599427982),
    ("photo_stone", 5.3070114291),
];

/// The same `colour-science` functions given our matrix and D65 white, which
/// leaves only the arithmetic to differ.
const GOLDENS_SAME_MATRIX: &[(&str, f64)] = &[
    ("gradient_lo", 4.6028922060),
    ("gradient_hi", 15.2782491603),
    ("solid_dist", 3.1686223105),
    ("chroma_dist", 2.9700202468),
    ("odd_rect", 3.0338147772),
    ("sixteen_bit", 3.0344244416),
    ("photo_stream", 1.7433211244),
    ("photo_fruit", 4.1037849652),
    ("photo_flower", 1.7599436326),
    ("photo_stone", 5.3069214174),
];

/// Mean ΔE₀₀ from `colour-science` for [`color_cases`], which it converts with the
/// matrices it derives from the chromaticities and its own Bradford adaptation.
const COLOR_GOLDENS: &[(&str, f64)] = &[
    ("p3_10_bit", 3.1386800350),
    ("bt2020_12_bit", 3.3015750538),
    ("adobe_16_bit", 3.0741086946),
    ("prophoto_16_bit", 2.9654159731),
    ("srgb_float", 3.6613799142),
    ("p3_float", 3.7549317743),
];

/// Room for the matrix and white-point rounding between `colour-science` and us.
/// The largest difference over these fixtures is 0.00046 (`gradient_lo`).
const MATRIX_TOLERANCE: f64 = 6e-4;

/// One unit in the last digit the generator prints. Rounding alone accounts for
/// half of it.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_colour_science_ciede2000() {
    check(GOLDENS, MATRIX_TOLERANCE);
}

#[test]
fn matches_colour_science_given_the_same_matrix() {
    check(GOLDENS_SAME_MATRIX, TOLERANCE);
}

fn check(goldens: &[(&str, f64)], tolerance: f64) {
    for &(label, ref_ppm, dist_ppm) in CASES {
        let ours =
            score(ref_ppm, dist_ppm).unwrap_or_else(|e| panic!("{label}: ciede2000 errored: {e}"));
        let golden = golden(goldens, label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.10} colour-science={golden:.10} (Δ={delta:.1e})");
        assert!(
            delta <= tolerance,
            "{label}: ours={ours:.10} colour-science={golden:.10} (|Δ|={delta:.1e} > {tolerance:e})",
        );
    }
}

#[test]
fn matches_colour_science_for_every_depth_and_color() {
    let samples = |name| {
        let image = open(name).into_rgb16();
        (image.dimensions(), image.into_raw())
    };
    let (size, a) = samples("sixteen_bit_ref.ppm");
    let (_, b) = samples("sixteen_bit_dist.ppm");
    assert_eq!(color_cases().len(), COLOR_GOLDENS.len());
    for (case, color, store) in color_cases() {
        let ours = score_color_case(
            size,
            [&a, &b],
            (color, store),
            |x, y| ciede2000(x, y, Ciede2000Options::default()),
            |x, y| ciede2000(x, y, Ciede2000Options::default()),
        );
        let golden = golden(COLOR_GOLDENS, case);
        let delta = (ours - golden).abs();
        assert!(
            delta <= TOLERANCE,
            "{case}: ours={ours:.10} colour-science={golden:.10} (|Δ|={delta:.1e})",
        );
    }
}

/// Scores a committed fixture pair at the bit depth it was stored in.
fn score(ref_ppm: &str, dist_ppm: &str) -> iqa::Result<f64> {
    match (open(ref_ppm), open(dist_ppm)) {
        (DynamicImage::ImageRgb8(r), DynamicImage::ImageRgb8(d)) => {
            let rgb = |i: RgbImage| Image::srgb8(i.width(), i.height(), i.into_raw());
            ciede2000(&rgb(r)?, &rgb(d)?, Ciede2000Options::default())
        }
        (DynamicImage::ImageRgb16(r), DynamicImage::ImageRgb16(d)) => {
            let rgb = |i: ImageBuffer<Rgb<u16>, Vec<u16>>| {
                Image::srgb16(i.width(), i.height(), i.into_raw())
            };
            ciede2000(&rgb(r)?, &rgb(d)?, Ciede2000Options::default())
        }
        _ => panic!("{ref_ppm}, {dist_ppm}: not a pair of 8-bit or 16-bit PPMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features ciede2000 --test ciede2000_reference \
             write_ciede2000_fixtures -- --ignored` to (re)generate fixtures.",
            path.display(),
        )
    })
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name)
}

fn golden(goldens: &[(&str, f64)], label: &str) -> f64 {
    goldens
        .iter()
        .find(|(l, _)| *l == label)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("no golden recorded for case `{label}`"))
}

// ---------------------------------------------------------------------------
// Fixture generation
// ---------------------------------------------------------------------------

/// The complete set of committed fixture images, by filename. Both the Rust test
/// and `gen-ciede2000-goldens.py` consume these exact files, so they are the
/// single source of truth. All are RGB; distortions reuse the
/// deterministic `Fixture::distort` from `tests/common`.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Rgb8::base(64, 64);
    let solid = Rgb8::solid(64, 64, 128.0);
    let chroma = srgb8(64, 64, chroma_sample);
    let odd_rect = srgb8(61, 43, chroma_sample);
    let sixteen_bit = srgb16(61, 43, chroma_sample16);
    vec![
        ("gradient_ref.ppm", ppm8(&Rgb8::base(64, 64))),
        ("gradient_lo.ppm", ppm8(&Rgb8::distort(&gradient, 10.0))),
        ("gradient_hi.ppm", ppm8(&Rgb8::distort(&gradient, 40.0))),
        ("solid_ref.ppm", ppm8(&Rgb8::solid(64, 64, 128.0))),
        ("solid_dist.ppm", ppm8(&Rgb8::distort(&solid, 5.0))),
        ("chroma_ref.ppm", ppm8(&srgb8(64, 64, chroma_sample))),
        ("chroma_dist.ppm", ppm8(&Rgb8::distort(&chroma, 20.0))),
        ("odd_rect_ref.ppm", ppm8(&odd_rect)),
        ("odd_rect_dist.ppm", ppm8(&Rgb8::distort(&odd_rect, 20.0))),
        ("sixteen_bit_ref.ppm", ppm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.ppm",
            ppm16(&Rgb16::distort(&sixteen_bit, 20.0)),
        ),
    ]
}

/// Saturated vertical color bands with a mild vertical brightness ramp, so the
/// chroma fixture exercises a* / b* (hue and chroma) rather than lightness alone
/// — the part of ΔE₀₀ a color metric most needs to get right.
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
fn ppm8(img: &Image<Rgb8>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n255\n", img.width(), img.height()).into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// The 16-bit form of [`ppm8`]; the format stores samples big-endian.
fn ppm16(img: &Image<Rgb16>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n65535\n", img.width(), img.height()).into_bytes();
    bytes.extend(img.samples().iter().flat_map(|s| s.to_be_bytes()));
    bytes
}

/// Rewrites the committed PPM fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `uv run scripts/gen-ciede2000-goldens.py`.
#[test]
#[ignore = "regenerates committed PPM fixtures; rerun scripts/gen-ciede2000-goldens.py after"]
fn write_ciede2000_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
