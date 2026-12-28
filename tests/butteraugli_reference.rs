//! Numerical cross-validation of `iqa::butteraugli` against libjxl's own
//! reference tool.
//!
//! Our FFI shim calls libjxl's `ButteraugliDistance` → `ComputeDistanceP`, so
//! the metric is canonical *by construction* — but the Rust wrapper adds four
//! steps that a property/relative test can't catch if they silently corrupt the
//! number: color tagging, sample normalization, interleaved→planar packing,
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
//! The cases in other colors pass the same files with `--colorspace`, and HDR ones
//! with `--intensity_target`; those with alpha are PAM (P7). The tool is built with
//! lcms2, which the vendored code uses, instead of its default, skcms, which moves
//! those cases by up to 0.0011.
//!
//! The committed [`GOLDENS`] were produced by `scripts/gen-butteraugli-goldens.sh`
//! (which builds the tool and prints this table). The fixtures are written by the
//! `#[ignore]`d [`write_butteraugli_fixtures`] below; if you regenerate them you
//! must regenerate the goldens too.
#![cfg(feature = "butteraugli")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Image, Rgb8, Rgb16, Rgba8, srgb8, srgb16, with_alpha_pattern};
use image::{DynamicImage, ImageBuffer, Pixel};
use iqa::{ButteraugliOptions, ColorSpace, PixelFormat, Primaries, TransferFunction, butteraugli};

/// Committed fixtures live here, relative to the crate root.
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

/// Cases in a declared color, as in `CASES`. `scripts/gen-butteraugli-goldens.sh`
/// holds the matching `--colorspace` and `--intensity_target` of each.
fn color_cases() -> Vec<(&'static str, &'static str, &'static str, ColorSpace)> {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    let eight = ("odd_rect_ref.ppm", "odd_rect_dist.ppm");
    let sixteen = ("sixteen_bit_ref.ppm", "sixteen_bit_dist.ppm");
    let alpha = ("alpha_ref.pam", "alpha_dist.pam");
    let hlg = ColorSpace::BT2100_HLG.with_peak_luminance(1000.0).unwrap();
    [
        ("p3", eight, ColorSpace::DISPLAY_P3),
        (
            "gamma",
            eight,
            new(Primaries::BT709, TransferFunction::Gamma(2.2)),
        ),
        (
            "bt2020",
            sixteen,
            new(Primaries::BT2020, TransferFunction::Bt709),
        ),
        (
            "linear",
            sixteen,
            new(Primaries::BT2020, TransferFunction::Linear),
        ),
        ("pq", sixteen, ColorSpace::BT2100_PQ),
        ("hlg", sixteen, hlg),
        ("alpha", alpha, ColorSpace::SRGB),
        ("p3_alpha", alpha, ColorSpace::DISPLAY_P3),
        ("pq_alpha", alpha, ColorSpace::BT2100_PQ),
    ]
    .map(|(label, (reference, distorted), color)| (label, reference, distorted, color))
    .into()
}

/// Reference 3-norm values from libjxl v0.8.2 `butteraugli_main`, default params
/// (`intensity_target = 80` unless the case has another, `hf_asymmetry = 1.0`,
/// `pnorm = 3`). Regenerate with
/// `scripts/gen-butteraugli-goldens.sh`.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 1.997707),
    ("gradient_hi", 6.692956),
    ("solid_dist", 1.739091),
    ("chroma_dist", 2.272068),
    ("odd_rect", 2.254013),
    ("sixteen_bit", 2.254897),
    ("p3", 2.348288),
    ("gamma", 2.227296),
    ("bt2020", 2.297289),
    ("linear", 3.652895),
    ("pq", 9.704525),
    ("hlg", 5.882262),
    ("alpha", 46.398856),
    ("p3_alpha", 46.955530),
    ("pq_alpha", 116.682191),
    ("photo_stream", 0.303401),
    ("photo_fruit", 1.649006),
    ("photo_flower", 0.965117),
    ("photo_stone", 2.245625),
];

/// How far a distance may be from its golden, over [`CASES`] and over
/// [`color_cases`], whose distances are up to 50 times as large. Each is at least twice
/// the largest difference measured on targets with fused multiply-add, of which up to
/// 5e-7 is that the tool prints 6 decimals:
///
/// | Target                  | Compiler             | [`CASES`] | [`color_cases`] |
/// |-------------------------|----------------------|-----------|-----------------|
/// | x86-64 AVX-512          | GCC -O3, Clang -O3   | 3.5e-7    | 1.2e-6          |
/// | x86-64 AVX2 (emulated)  | GCC -O0              | 3.4e-7    | 1.2e-6          |
/// | aarch64 NEON (emulated) | GCC -O2, Clang -O2   | 3.4e-7    | 1.2e-6          |
///
/// The -O3 builds had `-march=x86-64-v3`. `build.rs` passes `-ffp-contract=off`. Without
/// it, `pq_alpha` was 1.24e-5 off on aarch64.
const TOLERANCES: [f64; 2] = [2e-6, 3e-6];

/// The same without fused multiply-add, where every conversion and blur rounds
/// differently. Measured on x86-64 with SSE4 and with SSE2, at -O0: 2.13e-5
/// (`solid_dist`) and 3.25e-5 (`pq_alpha`). MSVC has these too, as its differences
/// have not been measured.
const LOOSE_TOLERANCES: [f64; 2] = [5e-5, 1e-4];

#[test]
fn matches_libjxl_butteraugli_main() {
    // Scores every case before failing, so one run shows the whole spread of a
    // platform that is out of tolerance.
    let mut misses = Vec::new();
    let [srgb_tolerance, color_tolerance] = if common::has_fma() && !cfg!(target_env = "msvc") {
        TOLERANCES
    } else {
        LOOSE_TOLERANCES
    };
    let srgb = CASES
        .iter()
        .map(|&(l, r, d)| ((l, r, d, ColorSpace::SRGB), srgb_tolerance));
    let color = color_cases()
        .into_iter()
        .map(|case| (case, color_tolerance));
    for ((label, reference, distorted, color), tolerance) in srgb.chain(color) {
        let ours = score(reference, distorted, color)
            .unwrap_or_else(|e| panic!("{label}: butteraugli errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.9} libjxl-3-norm={golden:.6} (Δ={delta:.2e})");
        if delta > tolerance || delta.is_nan() {
            misses.push((label, tolerance));
        }
    }
    assert!(
        misses.is_empty(),
        "further from the reference than allowed: {misses:?}",
    );
}

/// Scores a committed fixture pair at the bit depth it was stored in.
fn score(reference: &str, distorted: &str, color: ColorSpace) -> iqa::Result<f64> {
    use DynamicImage::{ImageRgb8, ImageRgb16, ImageRgba8};
    match (open(reference), open(distorted)) {
        (ImageRgb8(r), ImageRgb8(d)) => score_as::<Rgb8, _>(r, d, color),
        (ImageRgb16(r), ImageRgb16(d)) => score_as::<Rgb16, _>(r, d, color),
        (ImageRgba8(r), ImageRgba8(d)) => score_as::<Rgba8, _>(r, d, color),
        _ => panic!("{reference}, {distorted}: not a pair of 8-bit or 16-bit images"),
    }
}

fn score_as<F: PixelFormat, P: Pixel<Subpixel = F::Sample>>(
    reference: ImageBuffer<P, Vec<F::Sample>>,
    distorted: ImageBuffer<P, Vec<F::Sample>>,
    color: ColorSpace,
) -> iqa::Result<f64> {
    let image = |i: ImageBuffer<P, Vec<F::Sample>>| {
        Image::<F>::new(i.width(), i.height(), i.into_raw(), color)
    };
    butteraugli(
        &image(reference)?,
        &image(distorted)?,
        ButteraugliOptions::default(),
    )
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
/// source of truth. Distortions reuse the deterministic
/// `Fixture::distort` from `tests/common`.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Rgb8::base(64, 64);
    let solid = Rgb8::solid(64, 64, 128.0);
    let chroma = srgb8(64, 64, chroma_sample);
    let odd_rect = srgb8(61, 43, chroma_sample);
    let sixteen_bit = srgb16(61, 43, chroma_sample16);
    // The distorted image also moves the pattern, which distorts the alpha.
    let alpha = |img: &Image<Rgb8>, shift| {
        let samples = with_alpha_pattern(img.samples(), 61, shift, |a| a);
        Image::<Rgba8>::rgba8(61, 43, samples).unwrap()
    };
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
        ("alpha_ref.pam", pam8(&alpha(&odd_rect, 0))),
        (
            "alpha_dist.pam",
            pam8(&alpha(&Rgb8::distort(&odd_rect, 20.0), 3)),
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

/// A PAM (P7): [`ppm8`] with alpha.
fn pam8(img: &Image<Rgba8>) -> Vec<u8> {
    let (width, height) = img.dimensions();
    let mut bytes = format!(
        "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
    )
    .into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// Rewrites the committed fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `scripts/gen-butteraugli-goldens.sh`.
#[test]
#[ignore = "regenerates committed fixtures; rerun scripts/gen-butteraugli-goldens.sh after"]
fn write_butteraugli_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
