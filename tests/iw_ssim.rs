//! IW-SSIM against the authors' code, and its colors against a second implementation.
//!
//! `scripts/gen-iwssim-goldens.sh` and `.py` print the tables. All fixtures have five
//! scales.
#![cfg(feature = "iw-ssim")]

mod common;

use common::{Content, Metric, Rgb16Pair, check_goldens, fixture, score_fixture};
use iqa::{ColorSpace, Rgb8, SsimMode};

/// Scores of gray images, from Wang & Li's `iwssim.m`.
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

/// `(case, Luma, RgbAveraged)`: from a second implementation in
/// NumPy, as the authors' code takes one plane.
const COLOR_GOLDENS: &[(&str, f64, f64)] = &[
    ("p3_10_bit", 0.9708887332, 0.9685283046),
    ("bt2020_12_bit", 0.9709035959, 0.9684642633),
    ("adobe_16_bit", 0.9713172548, 0.9684623362),
    ("prophoto_16_bit", 0.9705227223, 0.9684623362),
    ("srgb_float", 0.9700324858, 0.9680014896),
    ("p3_float", 0.9702353239, 0.9680014896),
];

/// One unit in the last digit that the generators print.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_the_authors_code() {
    check_goldens(GOLDENS.iter().copied(), TOLERANCE, |case| {
        let pair = fixture("iw_ssim", case, "pgm");
        score_fixture(Metric::IwSsim(SsimMode::Luma709), pair, ColorSpace::SRGB)
    });
}

#[test]
fn matches_a_second_implementation_in_every_depth_and_color() {
    let pair = Rgb16Pair::from_gray_fixture("iw_ssim", "sixteen_bit");
    let luma = COLOR_GOLDENS.iter().map(|&(case, luma, _)| (case, luma));
    let channels = COLOR_GOLDENS
        .iter()
        .map(|&(case, _, channels)| (case, channels));
    check_goldens(luma, TOLERANCE, |case| {
        pair.score_color_case(Metric::IwSsim(SsimMode::Luma), case)
    });
    check_goldens(channels, TOLERANCE, |case| {
        pair.score_color_case(Metric::IwSsim(SsimMode::RgbAveraged), case)
    });
}

/// Below 22 pixels a second scale would be smaller than the window.
#[test]
fn a_single_scale_is_plain_ssim() {
    for (width, height) in [(11, 11), (21, 40), (40, 21)] {
        let base = Content::gradient(width, height);
        let [a, b] = [&base, &base.with_noise(1, 20.0)]
            .map(|content| content.image::<Rgb8>(ColorSpace::SRGB));
        for mode in [SsimMode::RgbAveraged, SsimMode::Luma709] {
            let score = Metric::IwSsim(mode).score(&a, &b).unwrap();
            let ssim = Metric::Ssim(mode).score(&a, &b).unwrap();
            assert_eq!(
                score.to_bits(),
                ssim.to_bits(),
                "{width}x{height}: {score} {ssim}"
            );
        }
    }
}

/// Without any texture, only the luminance at the coarsest scale counts. Each of the two
/// reductions before it doubles the samples.
#[test]
fn three_scales_have_the_weights_of_three() {
    let [a, b] = [100, 120].map(|level| Content::solid(48, 48, [level; 3]));
    let [a, b] = [a, b].map(|content| content.image::<Rgb8>(ColorSpace::SRGB));
    let score = Metric::IwSsim(SsimMode::RgbAveraged).score(&a, &b).unwrap();
    let c1 = (0.01 * 255.0_f64).powi(2);
    let (a, b) = (400.0, 480.0);
    let luminance = (2.0 * a * b + c1) / (a * a + b * b + c1);
    let expected = luminance.powf(0.3001 / (0.0448 + 0.2856 + 0.3001));
    assert!((score - expected).abs() < 1e-9, "{score}, not {expected}");
}
