//! Numerical cross-validation of `iqa::pu21_psnr` and `iqa::pu21_ssim` against the
//! authors' MATLAB code, <https://github.com/gfxdisp/pu21>.
//!
//! `scripts/gen-pu21-goldens.sh` runs their `pu21_metric.m` under Octave on the committed
//! 16-bit PPM fixtures and prints [`GOLDENS`]. That code takes light, so
//! `scripts/gen-pu21-goldens.m` decodes the samples with transfer functions of its own;
//! in the `gamma` case, the authors' display model does it.
//!
//! **One part is not theirs.** `pu21_metric.m` calls `ssim` of MATLAB, which Octave does
//! not have, and no MATLAB was available. In its place stands `ssim_index.m` by the
//! authors of SSIM, applied to planes whose outermost pixels are repeated by the reach of
//! the window. MathWorks documents the constants, the Gaussian, and that every pixel gets
//! a value, but not the size of the window or how the edges are filled. Both are taken
//! from <https://github.com/mayorx/matlab_ssim_pytorch_implementation>, which comes with
//! two images and their score from MATLAB, 0.8433. For these images,
//!
//! - 11 pixels and repeating give 0.84334, and 9 or 13 pixels 0.84284 or 0.84341;
//! - leaving out the edges gives 0.84296, and filling them with zeros 0.84680;
//! - mirroring gives 0.84335 or 0.84343, so the score does not tell repeating from it
//!   for certain.
//!
//! The fixtures are written by the `#[ignore]`d [`write_pu21_fixtures`]; if you regenerate
//! them you must regenerate the goldens too.
#![cfg(feature = "pu21")]

mod common;

use std::path::{Path, PathBuf};

use common::{Image, Store, lit, prophoto_rgb, score_color_case};
use iqa::{
    BitDepth, ColorSpace, Gray16, ImageView, PixelFormat, Primaries, Pu21PsnrMode, Pu21PsnrOptions,
    Pu21SsimOptions, TransferFunction, pu21_psnr, pu21_ssim,
};

/// `(case, [PSNR, PSNRY, SSIM])`, as `pu21_metric.m` names them.
const GOLDENS: &[(&str, [f64; 3])] = &[
    (
        "linear_4000_float",
        [13.876309315687, 14.428525906404, 0.883194332982],
    ),
    (
        "linear_50000_16_bit",
        [6.168144354944, 11.806765853996, 0.841967405777],
    ),
    (
        "pq_10_bit",
        [17.797019803285, 17.086596475616, 0.900740843764],
    ),
    (
        "hlg_1000_10_bit",
        [21.236256893785, 21.247462631923, 0.903827698190],
    ),
    (
        "hlg_4000_12_bit",
        [19.184116052275, 19.019514855677, 0.903051617205],
    ),
    (
        "srgb_100_8_bit",
        [25.676200691329, 26.803824249984, 0.921762138279],
    ),
    (
        "gamma_100_8_bit",
        [25.737067603678, 26.792264364867, 0.926602729889],
    ),
    (
        "p3_500_12_bit",
        [21.341729556097, 23.701621354262, 0.915220791622],
    ),
    (
        "bt2020_203_10_bit",
        [24.229702914617, 25.340543912847, 0.923659377758],
    ),
    (
        "prophoto_120_16_bit",
        [24.737485434206, 26.203165527320, 0.917705856372],
    ),
    (
        "srgb_100_small",
        [26.773561212280, 28.782901010670, 0.931487544925],
    ),
    (
        "photo_stream",
        [32.807344412744, 42.345843734300, 0.995180346111],
    ),
    (
        "photo_fruit",
        [26.348512015074, 31.703645053238, 0.970138746447],
    ),
    (
        "photo_flower",
        [39.068232358781, 42.160900360489, 0.973723139836],
    ),
    (
        "photo_stone",
        [26.672016249636, 28.358886943760, 0.859905509608],
    ),
    (
        "pq_gray_16_bit",
        [17.779499003478, 17.779499003478, 0.897390277230],
    ),
];

/// The generator prints twelve decimals. The rest is for the differences between the
/// `pow` of platforms, which PQ magnifies.
const TOLERANCE: f64 = 1e-9;

const RGB: Pu21PsnrOptions = Pu21PsnrOptions::new().with_mode(Pu21PsnrMode::RgbAveraged);
const LUMINANCE: Pu21PsnrOptions = Pu21PsnrOptions::new().with_mode(Pu21PsnrMode::Luminance);

/// `(case, fixture, color, storage)`: the same as `cases` in the generator, except for
/// the gray one.
fn cases() -> Vec<(&'static str, &'static str, ColorSpace, Store)> {
    let new = |primaries, transfer, peak| lit(ColorSpace::new(primaries, transfer).unwrap(), peak);
    let linear = |peak| new(Primaries::BT709, TransferFunction::Linear, peak);
    let hlg = |peak| lit(ColorSpace::BT2100_HLG, peak);
    let gamma = new(Primaries::BT709, TransferFunction::Gamma(2.2), 100.0);
    let bt2020 = new(Primaries::BT2020, TransferFunction::Bt709, 203.0);
    let p3 = lit(ColorSpace::DISPLAY_P3, 500.0);
    let srgb = lit(ColorSpace::SRGB, 100.0);
    let [eight, ten, twelve, sixteen] = [
        BitDepth::Eight,
        BitDepth::Ten,
        BitDepth::Twelve,
        BitDepth::Sixteen,
    ]
    .map(Store::Depth);
    vec![
        // Some light is negative here, and some above 10,000 cd/m² in the next.
        ("linear_4000_float", "full", linear(4000.0), Store::Float),
        ("linear_50000_16_bit", "full", linear(50_000.0), sixteen),
        ("pq_10_bit", "full", ColorSpace::BT2100_PQ, ten),
        ("hlg_1000_10_bit", "full", hlg(1000.0), ten),
        ("hlg_4000_12_bit", "full", hlg(4000.0), twelve),
        ("srgb_100_8_bit", "full", srgb, eight),
        ("gamma_100_8_bit", "full", gamma, eight),
        ("p3_500_12_bit", "full", p3, twelve),
        ("bt2020_203_10_bit", "full", bt2020, ten),
        (
            "prophoto_120_16_bit",
            "full",
            lit(prophoto_rgb(), 120.0),
            sixteen,
        ),
        // Smaller than the window of SSIM.
        ("srgb_100_small", "small", srgb, eight),
        ("photo_stream", "../photos/stream", srgb, eight),
        ("photo_fruit", "../photos/fruit", srgb, eight),
        ("photo_flower", "../photos/flower", srgb, eight),
        ("photo_stone", "../photos/stone", srgb, eight),
    ]
}

/// What the generator prints for one case.
fn scores<F: PixelFormat>(a: &Image<F>, b: &Image<F>) -> [iqa::Result<f64>; 3] {
    [
        pu21_psnr(a, b, RGB),
        pu21_psnr(a, b, LUMINANCE),
        pu21_ssim(a, b, Pu21SsimOptions::new()),
    ]
}

#[test]
fn matches_the_authors_code_for_every_depth_and_color() {
    let mut ours: Vec<(&str, [f64; 3])> = Vec::new();
    for (case, fixture, color, store) in cases() {
        let (size, reference) = open(&format!("{fixture}_ref.ppm"));
        let (_, distorted) = open(&format!("{fixture}_dist.ppm"));
        let score = |i: usize| {
            score_color_case(
                size,
                [&reference, &distorted],
                (color, store),
                |a, b| scores(a, b).into_iter().nth(i).unwrap(),
                |a, b| scores(a, b).into_iter().nth(i).unwrap(),
            )
        };
        ours.push((case, [0, 1, 2].map(score)));
    }

    // The green channel alone, as a gray image.
    let [reference, distorted] = ["full_ref.ppm", "full_dist.ppm"].map(|name| {
        let ((width, height), samples) = open(name);
        let green = samples.into_iter().skip(1).step_by(3).collect();
        Image::<Gray16>::new(width, height, green, ColorSpace::BT2100_PQ).unwrap()
    });
    let gray = scores(&reference, &distorted).map(Result::unwrap);
    ours.push(("pq_gray_16_bit", gray));

    assert_eq!(ours.len(), GOLDENS.len());
    let mut misses = Vec::new();
    for ((case, ours), &(label, golden)) in ours.into_iter().zip(GOLDENS) {
        assert_eq!(case, label);
        for (metric, (ours, golden)) in ["PSNR", "PSNRY", "SSIM"]
            .iter()
            .zip(ours.iter().zip(golden))
        {
            let delta = (ours - golden).abs();
            // Captured by default; surfaces with `--nocapture` (or on failure).
            eprintln!("{case} {metric}: ours={ours:.12} authors={golden:.12} (Δ={delta:.1e})");
            if delta > TOLERANCE || delta.is_nan() {
                misses.push((case, metric));
            }
        }
    }
    assert!(misses.is_empty(), "further off than allowed: {misses:?}");
}

/// The images are given in light; a stated peak and a scaled sample are the same.
#[test]
fn only_the_light_matters_for_linear_images() {
    let (size, reference) = open("full_ref.ppm");
    let (_, distorted) = open("full_dist.ppm");
    let score = |peak: f32| {
        let color = ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap();
        let [a, b] = [&reference, &distorted].map(|samples| {
            samples
                .iter()
                .map(|&s| f32::from(s) / peak)
                .collect::<Vec<f32>>()
        });
        let [a, b] = [&a, &b].map(|samples| {
            ImageView::<iqa::RgbF32>::new(size.0, size.1, samples, lit(color, peak)).unwrap()
        });
        pu21_psnr(a, b, RGB).unwrap()
    };
    let (one, many) = (score(1.0), score(4096.0));
    assert!((one - many).abs() < 1e-9, "{one}, {many}");
}

// --- Fixtures -------------------------------------------------------------

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pu21")
}

fn open(name: &str) -> ((u32, u32), Vec<u16>) {
    let path = fixture_dir().join(name);
    let image = image::open(&path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .into_rgb16();
    (image.dimensions(), image.into_raw())
}

/// Ramps from black to full scale in each channel, in different directions, with
/// texture, and black and white areas.
fn reference_sample(x: u32, y: u32, c: u32, (width, height): (u32, u32)) -> f64 {
    let (u, v) = (
        f64::from(x) / f64::from(width - 1),
        f64::from(y) / f64::from(height - 1),
    );
    let ramp = [u, v, 0.5 * (1.0 - u + v)][c as usize];
    let texture = 0.12 * (1.9 * f64::from(x) + f64::from(c)).sin() * (1.3 * f64::from(y)).cos();
    let area = match (x / 7 + y / 5) % 9 {
        0 => -0.6,
        5 => 0.4,
        _ => 0.0,
    };
    (ramp + texture + area).clamp(0.0, 1.0)
}

/// The reference moved by a pixel, with less contrast and with noise.
fn distorted_sample(x: u32, y: u32, c: u32, size: (u32, u32)) -> f64 {
    let hash = (x * 7_919 + y * 104_729 + c * 1_299_709).wrapping_mul(2_654_435_761) >> 20;
    let noise = f64::from(hash) / 4095.0 - 0.5;
    let moved = reference_sample((x + 1).min(size.0 - 1), y, c, size);
    let here = reference_sample(x, y, c, size);
    (0.02 + 0.93 * (0.7 * here + 0.3 * moved) + 0.06 * noise).clamp(0.0, 1.0)
}

/// Writes the fixtures. Run with `cargo test --features pu21 --test pu21_reference \
/// write_pu21_fixtures -- --ignored`.
#[test]
#[ignore = "writes the committed fixtures"]
fn write_pu21_fixtures() {
    type Sample = fn(u32, u32, u32, (u32, u32)) -> f64;
    std::fs::create_dir_all(fixture_dir()).unwrap();
    for (name, size) in [("full", (61, 43)), ("small", (7, 5))] {
        for (suffix, sample) in [
            ("ref", reference_sample as Sample),
            ("dist", distorted_sample),
        ] {
            let mut bytes = format!("P6\n{} {}\n65535\n", size.0, size.1).into_bytes();
            for y in 0..size.1 {
                for x in 0..size.0 {
                    for c in 0..3 {
                        let value = (sample(x, y, c, size) * 65_535.0).round() as u16;
                        bytes.extend(value.to_be_bytes());
                    }
                }
            }
            std::fs::write(fixture_dir().join(format!("{name}_{suffix}.ppm")), bytes).unwrap();
        }
    }
}
