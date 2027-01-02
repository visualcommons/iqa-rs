//! PU21-PSNR and PU21-SSIM against the authors' MATLAB code,
//! <https://github.com/gfxdisp/pu21>.
//!
//! `scripts/gen-pu21-goldens.sh` runs their `pu21_metric.m` under Octave and prints
//! [`GOLDENS`].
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
#![cfg(feature = "pu21")]

mod common;

use common::{
    Content, EIGHT, Metric, Rgb16Pair, SIXTEEN, Store, TEN, TWELVE, check_goldens, lit,
    prophoto_rgb,
};
use iqa::{
    ColorSpace, Gray16, Image, Primaries, Pu21PsnrMode, Pu21PsnrOptions, RgbF32, TransferFunction,
};

/// The metrics that `pu21_metric.m` calls PSNR, PSNRY, and SSIM.
const METRICS: [Metric; 3] = [
    Metric::Pu21Psnr(Pu21PsnrMode::RgbAveraged),
    Metric::Pu21Psnr(Pu21PsnrMode::Luminance),
    Metric::Pu21Ssim,
];

/// `(case, scores of METRICS)`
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

/// The fixture, color, and storage of a case, as `cases` in the generator has them.
fn case(name: &str) -> (&str, ColorSpace, Store) {
    let new = |primaries, transfer, peak| lit(ColorSpace::new(primaries, transfer).unwrap(), peak);
    let linear = |peak| new(Primaries::BT709, TransferFunction::Linear, peak);
    let hlg = |peak| lit(ColorSpace::BT2100_HLG, peak);
    let srgb = lit(ColorSpace::SRGB, 100.0);
    let gamma = new(Primaries::BT709, TransferFunction::Gamma(2.2), 100.0);
    let bt2020 = new(Primaries::BT2020, TransferFunction::Bt709, 203.0);
    match name {
        // Some light is negative here, and some above 10,000 cd/m² in the next.
        "linear_4000_float" => ("full", linear(4000.0), Store::Float),
        "linear_50000_16_bit" => ("full", linear(50_000.0), SIXTEEN),
        "pq_10_bit" => ("full", ColorSpace::BT2100_PQ, TEN),
        "hlg_1000_10_bit" => ("full", hlg(1000.0), TEN),
        "hlg_4000_12_bit" => ("full", hlg(4000.0), TWELVE),
        "srgb_100_8_bit" => ("full", srgb, EIGHT),
        "gamma_100_8_bit" => ("full", gamma, EIGHT),
        "p3_500_12_bit" => ("full", lit(ColorSpace::DISPLAY_P3, 500.0), TWELVE),
        "bt2020_203_10_bit" => ("full", bt2020, TEN),
        "prophoto_120_16_bit" => ("full", lit(prophoto_rgb(), 120.0), SIXTEEN),
        // Smaller than the window of SSIM.
        "srgb_100_small" => ("small", srgb, EIGHT),
        photo => (photo, srgb, EIGHT),
    }
}

/// The green channel of a fixture alone, as gray images in PQ.
fn green(fixture: &str) -> [Image<Gray16>; 2] {
    let Rgb16Pair {
        size: (width, height),
        samples,
    } = Rgb16Pair::fixture("pu21", fixture);
    samples.map(|rgb| {
        let green = rgb.into_iter().skip(1).step_by(3).collect();
        Image::new(width, height, green, ColorSpace::BT2100_PQ).unwrap()
    })
}

#[test]
fn matches_the_authors_code_in_every_depth_and_color() {
    for (i, metric) in METRICS.into_iter().enumerate() {
        // The generator prints twelve decimals. PQ magnifies the differences between the
        // `pow` of platforms.
        let goldens = GOLDENS.iter().map(|&(case, scores)| (case, scores[i]));
        check_goldens(goldens, 1e-9, |name| {
            if name == "pq_gray_16_bit" {
                let [a, b] = green("full");
                return metric.score(&a, &b).unwrap();
            }
            let (fixture, color, store) = case(name);
            Rgb16Pair::fixture("pu21", fixture).score(metric, color, store)
        });
    }
}

#[test]
fn the_default_is_the_psnr_of_all_channels() {
    assert_eq!(Pu21PsnrOptions::default().mode, Pu21PsnrMode::RgbAveraged);
}

/// The weights of `pu21_metric.m`; those of BT.709 luma have fewer digits.
#[test]
fn colors_of_equal_luminance_differ_only_in_rgb() {
    let linear = ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap();
    let solid = |rgb: [f32; 3]| {
        Image::<RgbF32>::new(12, 12, rgb.repeat(12 * 12), lit(linear, 100.0)).unwrap()
    };
    let green = (0.212656 * 0.5 + 0.072186 * 0.5) / 0.715158;
    let (a, b) = (solid([0.5, 0.0, 0.5]), solid([0.0, green as f32, 0.0]));
    let [rgb, luminance, ssim] = METRICS.map(|metric| metric.score(&a, &b).unwrap());
    assert!(rgb < 10.0, "{rgb}");
    assert!(luminance > 100.0, "{luminance}");
    assert!(ssim > 1.0 - 1e-9, "{ssim}");
}

#[test]
fn a_brighter_display_shows_more() {
    let base = Content::gradient(24, 24);
    let distorted = base.with_noise(1, 20.0);
    for metric in METRICS {
        let [dim, bright] = [10.0, 1000.0].map(|peak| {
            let color = lit(ColorSpace::SRGB, peak);
            let [a, b] = [&base, &distorted].map(|content| content.image::<RgbF32>(color));
            metric.score(&a, &b).unwrap()
        });
        assert!(dim > bright, "{metric:?}: {dim}, {bright}");
    }
}
