//! Independent-reference tests for SSIM.
//!
//! `tests/ssim.rs` pins SSIM's identity score, its *uniform* closed form, and a
//! set of orderings. None of those exercise the windowed path on structured
//! content: with a uniform image every window has zero variance and covariance,
//! so the Gaussian shape, the variance/covariance accumulation, and the `C2`
//! constant all drop out (`C2` cancels as `c2 / c2`). A wrong window σ, a
//! sign-flipped covariance, or a perturbed `K2` therefore passes the rest of the
//! suite untouched.
//!
//! This file closes that gap with two oracles:
//!
//! - **The authors' code.** [`GOLDENS`] holds the scores Wang et al.'s
//!   `ssim_index.m` gives the committed grayscale fixtures, run under Octave by
//!   `scripts/gen-ssim-goldens.sh`. That script takes one plane, so it pins the
//!   metric itself but not the color modes.
//! - **A self-contained second implementation**, written independently of
//!   `src/ssim.rs`: it derives the Gaussian window from `σ = 1.5` and takes
//!   `K1 = 0.01`, `K2 = 0.03`, and the 11×11 window straight from the spec. It
//!   covers what the authors' code does not: the color modes, at every bit depth
//!   and in several color spaces, down to a single window (11×11).
//!
//! The committed fixtures are written by the `#[ignore]`d [`write_ssim_fixtures`]
//! below; if you regenerate them you must regenerate the goldens too.
#![cfg(feature = "ssim")]

mod common;

use std::path::{Path, PathBuf};

use common::{
    Fixture, Gray16, color_case_signal, color_case_weights, color_cases, gray8, gray16,
    score_color_case,
};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma};
use iqa::{Gray8, Image, Rgb8, Rgb16, SsimMode, SsimOptions, ssim};

const RGB_AVERAGED: SsimOptions = SsimOptions::new().with_mode(SsimMode::RgbAveraged);
const LUMA709: SsimOptions = SsimOptions::new().with_mode(SsimMode::Luma709);

// --- The independent reference --------------------------------------------
//
// Spec constants, transcribed here so a mutated copy in `src/ssim.rs` diverges.
const WINDOW: usize = 11;
const SIGMA: f64 = 1.5;
const K1: f64 = 0.01;
const K2: f64 = 0.03;

/// Normalized 11×11 Gaussian window, derived from `σ = 1.5`.
fn gaussian() -> [[f64; WINDOW]; WINDOW] {
    let center = (WINDOW as f64 - 1.0) / 2.0;
    let mut w = [[0.0f64; WINDOW]; WINDOW];
    let mut sum = 0.0;
    for (j, row) in w.iter_mut().enumerate() {
        for (i, cell) in row.iter_mut().enumerate() {
            let dx = i as f64 - center;
            let dy = j as f64 - center;
            *cell = (-(dx * dx + dy * dy) / (2.0 * SIGMA * SIGMA)).exp();
            sum += *cell;
        }
    }
    for row in &mut w {
        for cell in row {
            *cell /= sum;
        }
    }
    w
}

/// Mean SSIM over every fully covered window of two single-channel planes,
/// computed from the textbook definition. `l` is the dynamic range.
fn mean_ssim(width: usize, height: usize, a: &[f64], b: &[f64], l: f64) -> f64 {
    let w = gaussian();
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);
    let mut total = 0.0;
    let mut count = 0usize;
    for y0 in 0..=(height - WINDOW) {
        for x0 in 0..=(width - WINDOW) {
            let mut mu_a = 0.0;
            let mut mu_b = 0.0;
            for (j, row) in w.iter().enumerate() {
                for (i, &wij) in row.iter().enumerate() {
                    let idx = (y0 + j) * width + (x0 + i);
                    mu_a += wij * a[idx];
                    mu_b += wij * b[idx];
                }
            }
            let mut var_a = 0.0;
            let mut var_b = 0.0;
            let mut cov = 0.0;
            for (j, row) in w.iter().enumerate() {
                for (i, &wij) in row.iter().enumerate() {
                    let idx = (y0 + j) * width + (x0 + i);
                    let da = a[idx] - mu_a;
                    let db = b[idx] - mu_b;
                    var_a += wij * da * da;
                    var_b += wij * db * db;
                    cov += wij * da * db;
                }
            }
            let s = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2))
                / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2));
            total += s;
            count += 1;
        }
    }
    total / count as f64
}

// --- Fixtures: structured content where every channel varies independently --
//
// All three channels vary in space *and* between reference and distorted, so the
// means, variances, and covariance are all non-trivial and distinct — the
// conditions under which the windowed path and the luma weighting actually
// matter.
fn ref_sample(x: u32, y: u32, c: usize) -> u8 {
    let v = match c {
        0 => 40 + (x * 7 + y * 3) % 120,
        1 => 30 + (x * 3 + y * 11) % 140,
        _ => 50 + (x * 13 + y * 5) % 100,
    };
    v as u8
}

fn dist_sample(x: u32, y: u32, c: usize) -> u8 {
    let perturb = match c {
        0 => ((x + 2 * y) % 5) as i32 * 6 - 12,
        1 => ((3 * x + y) % 7) as i32 * 4 - 12,
        _ => ((x + y) % 3) as i32 * 9 - 9,
    };
    (ref_sample(x, y, c) as i32 + perturb).clamp(0, 255) as u8
}

fn build_srgb8(width: u32, height: u32, f: impl Fn(u32, u32, usize) -> u8) -> Image<Rgb8> {
    let mut data = Vec::with_capacity((width * height) as usize * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                data.push(f(x, y, c));
            }
        }
    }
    Image::srgb8(width, height, data).unwrap()
}

fn build_srgb16(width: u32, height: u32, f: impl Fn(u32, u32, usize) -> u8) -> Image<Rgb16> {
    let mut data = Vec::with_capacity((width * height) as usize * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                // Mirror the 8-bit content scaled into the 16-bit range, so the
                // reference exercises `l = 65535` and the c1/c2 scaling.
                data.push(f(x, y, c) as u16 * 257);
            }
        }
    }
    Image::srgb16(width, height, data).unwrap()
}

fn build_gray8(width: u32, height: u32, f: impl Fn(u32, u32) -> u8) -> Image<Gray8> {
    let mut data = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(f(x, y));
        }
    }
    Image::gray8(width, height, data).unwrap()
}

/// One color channel of an sRGB-8 image as an `f64` plane.
fn channel_plane(img: &Image<Rgb8>, c: usize) -> Vec<f64> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let s = img.samples();
    let mut p = Vec::with_capacity(w * h);
    for px in 0..w * h {
        p.push(s[px * 3 + c] as f64);
    }
    p
}

/// Rec.709 luma plane of an sRGB-8 image.
fn luma_plane(img: &Image<Rgb8>) -> Vec<f64> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let s = img.samples();
    let mut p = Vec::with_capacity(w * h);
    for px in 0..w * h {
        let i = px * 3;
        p.push(0.2126 * s[i] as f64 + 0.7152 * s[i + 1] as f64 + 0.0722 * s[i + 2] as f64);
    }
    p
}

fn channel_plane16(img: &Image<Rgb16>, c: usize) -> Vec<f64> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let s = img.samples();
    let mut p = Vec::with_capacity(w * h);
    for px in 0..w * h {
        p.push(s[px * 3 + c] as f64);
    }
    p
}

fn gray_plane(img: &Image<Gray8>) -> Vec<f64> {
    img.samples().iter().map(|&v| v as f64).collect()
}

fn assert_close(got: f64, want: f64, context: &str) {
    assert!(
        (got - want).abs() <= 1e-9,
        "{context}: iqa::ssim = {got}, independent reference = {want} (delta {})",
        (got - want).abs(),
    );
}

// --- The tests -------------------------------------------------------------

#[test]
fn rgb_averaged_matches_independent_reference() {
    for (w, h) in [(11, 11), (16, 18)] {
        let reference = build_srgb8(w, h, ref_sample);
        let distorted = build_srgb8(w, h, dist_sample);
        let got = ssim(&reference, &distorted, RGB_AVERAGED).unwrap();
        let want = (0..3)
            .map(|c| {
                mean_ssim(
                    w as usize,
                    h as usize,
                    &channel_plane(&reference, c),
                    &channel_plane(&distorted, c),
                    255.0,
                )
            })
            .sum::<f64>()
            / 3.0;
        assert_close(got, want, &format!("rgb-averaged {w}x{h}"));
        // Sanity: the structured pair is a genuine, non-degenerate comparison.
        assert!(got < 1.0 && got > -1.0, "{w}x{h}: score {got} out of range");
    }
}

#[test]
fn luma_matches_independent_reference() {
    for (w, h) in [(11, 11), (16, 18)] {
        let reference = build_srgb8(w, h, ref_sample);
        let distorted = build_srgb8(w, h, dist_sample);
        let got = ssim(&reference, &distorted, LUMA709).unwrap();
        let want = mean_ssim(
            w as usize,
            h as usize,
            &luma_plane(&reference),
            &luma_plane(&distorted),
            255.0,
        );
        assert_close(got, want, &format!("luma709 {w}x{h}"));
    }
}

#[test]
fn grayscale_matches_independent_reference() {
    let (w, h) = (14, 14);
    let reference = build_gray8(w, h, |x, y| ref_sample(x, y, 0));
    let distorted = build_gray8(w, h, |x, y| dist_sample(x, y, 0));
    let got = ssim(&reference, &distorted, RGB_AVERAGED).unwrap();
    let want = mean_ssim(
        w as usize,
        h as usize,
        &gray_plane(&reference),
        &gray_plane(&distorted),
        255.0,
    );
    assert_close(got, want, "grayscale 14x14");
}

#[test]
fn sixteen_bit_matches_independent_reference() {
    let (w, h) = (13, 15);
    let reference = build_srgb16(w, h, ref_sample);
    let distorted = build_srgb16(w, h, dist_sample);
    let got = ssim(&reference, &distorted, RGB_AVERAGED).unwrap();
    let want = (0..3)
        .map(|c| {
            mean_ssim(
                w as usize,
                h as usize,
                &channel_plane16(&reference, c),
                &channel_plane16(&distorted, c),
                65535.0,
            )
        })
        .sum::<f64>()
        / 3.0;
    assert_close(got, want, "rgb-averaged 16-bit 13x15");
}

/// Structured 16-bit content whose low bits carry detail.
fn sample16(f: impl Fn(u32, u32, usize) -> u8, width: u32, height: u32) -> Vec<u16> {
    let mut data = Vec::new();
    for y in 0..height {
        for x in 0..width {
            data.extend((0..3).map(|c| u16::from(f(x, y, c)) * 257 + (x * 31 + y * 17) as u16));
        }
    }
    data
}

#[test]
fn every_depth_and_color_matches_independent_reference() {
    let (w, h) = (16, 18);
    let [a, b] = [sample16(ref_sample, w, h), sample16(dist_sample, w, h)];
    for (case, color, store) in color_cases() {
        let score = |mode| {
            let opts = SsimOptions::new().with_mode(mode);
            score_color_case(
                (w, h),
                [&a, &b],
                (color, store),
                |x, y| ssim(x, y, opts),
                |x, y| ssim(x, y, opts),
            )
        };
        // The reference scores the signal of each weighted sum of channels.
        let [a, b] = [&a, &b].map(|samples| color_case_signal(samples, store));
        let reference = |weights: [f64; 3]| {
            let plane = |signal: &[f64]| -> Vec<f64> {
                let mix = |p: &[f64; 3]| (0..3).map(|c| weights[c] * p[c]).sum();
                signal.as_chunks().0.iter().map(mix).collect()
            };
            mean_ssim(w as usize, h as usize, &plane(&a), &plane(&b), 1.0)
        };

        let luma = reference(color_case_weights(case));
        assert_close(score(SsimMode::Luma), luma, &format!("{case} luma"));
        let channels = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let rgb = channels.map(reference).iter().sum::<f64>() / 3.0;
        assert_close(score(SsimMode::RgbAveraged), rgb, &format!("{case} rgb"));
    }
}

// --- The authors' code ------------------------------------------------------

/// Committed PGM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/ssim";

/// `(case, reference.pgm, distorted.pgm)`, kept in lockstep with the generator.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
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

/// Mean SSIM from the authors' `ssim_index.m`, via
/// `scripts/gen-ssim-goldens.sh`. Regenerate after changing the fixtures.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 0.8490591575),
    ("gradient_hi", 0.3361896697),
    ("texture_dist", 0.9392534915),
    ("odd_rect", 0.8442171608),
    ("sixteen_bit", 0.8443735343),
    ("photo_stream", 0.9949152333),
    ("photo_fruit", 0.9734797942),
    ("photo_flower", 0.9805620241),
    ("photo_stone", 0.8542045972),
];

/// One unit in the last digit the generator prints. Rounding alone accounts for
/// half of it.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_authors_ssim_index() {
    for &(label, ref_pgm, dist_pgm) in CASES {
        let ours =
            score(ref_pgm, dist_pgm).unwrap_or_else(|e| panic!("{label}: ssim errored: {e}"));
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

/// Scores a committed fixture pair at the bit depth it was stored in.
///
/// The fixtures are grayscale, so the two modes coincide and either pins the
/// luma path.
fn score(ref_pgm: &str, dist_pgm: &str) -> iqa::Result<f64> {
    match (open(ref_pgm), open(dist_pgm)) {
        (DynamicImage::ImageLuma8(r), DynamicImage::ImageLuma8(d)) => {
            let gray = |i: GrayImage| Image::gray8(i.width(), i.height(), i.into_raw());
            ssim(&gray(r)?, &gray(d)?, LUMA709)
        }
        (DynamicImage::ImageLuma16(r), DynamicImage::ImageLuma16(d)) => {
            let gray = |i: ImageBuffer<Luma<u16>, Vec<u16>>| {
                Image::gray16(i.width(), i.height(), i.into_raw())
            };
            ssim(&gray(r)?, &gray(d)?, LUMA709)
        }
        _ => panic!("{ref_pgm}, {dist_pgm}: not a pair of 8-bit or 16-bit PGMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features ssim --test ssim_reference \
             write_ssim_fixtures -- --ignored` to (re)generate fixtures.",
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

/// The complete set of committed fixture images, by filename. Both the Rust test
/// and the reference generator consume these exact files, so they are the single
/// source of truth.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Gray8::base(64, 64);
    let texture = gray8(64, 64, texture_sample);
    let odd_rect = gray8(61, 43, texture_sample);
    let sixteen_bit = gray16(61, 43, texture_sample16);
    vec![
        ("gradient_ref.pgm", pgm8(&gradient)),
        ("gradient_lo.pgm", pgm8(&Gray8::distort(&gradient, 10.0))),
        ("gradient_hi.pgm", pgm8(&Gray8::distort(&gradient, 40.0))),
        ("texture_ref.pgm", pgm8(&texture)),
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

/// A high-frequency grayscale texture, so every window has variance and
/// covariance.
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
/// `scripts/gen-ssim-goldens.sh`.
#[test]
#[ignore = "regenerates committed PGM fixtures; rerun scripts/gen-ssim-goldens.sh after"]
fn write_ssim_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
