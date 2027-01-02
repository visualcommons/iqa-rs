//! MS-SSIM against the authors' code, and its colors against a second implementation.
//!
//! `scripts/gen-msssim-goldens.sh` and `.py` print the tables. All fixtures of
//! [`GOLDENS`] have five scales; `odd_square`, `odd_rect`, and `odd_deep` differ in which of
//! them have an odd side.
#![cfg(feature = "ms-ssim")]

mod common;

use common::{Content, Metric, Rgb16Pair, check_goldens, fixture, score_fixture};
use iqa::{ColorSpace, Rgb8, SsimMode};

/// Scores of gray images, from Wang, Simoncelli & Bovik's `msssim.m`.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 0.9855023346),
    ("gradient_hi", 0.8599229576),
    ("solid_dist", 0.9816475014),
    ("texture_dist", 0.9926548689),
    ("odd_square", 0.9743340133),
    ("odd_rect", 0.9743022554),
    ("odd_deep", 0.9741446329),
    ("sixteen_bit", 0.9743533101),
    ("photo_stream", 0.9995355164),
    ("photo_fruit", 0.9981444419),
    ("photo_flower", 0.9964704395),
    ("photo_stone", 0.9847145871),
];

/// `(case, Luma, RgbAveraged)`: from a second implementation in
/// NumPy, as the authors' code takes one plane.
const COLOR_GOLDENS: &[(&str, f64, f64)] = &[
    ("p3_10_bit", 0.9677088627, 0.9665684653),
    ("bt2020_12_bit", 0.9682742123, 0.9665051924),
    ("adobe_16_bit", 0.9700005566, 0.9665013831),
    ("prophoto_16_bit", 0.9674311835, 0.9665013831),
    ("srgb_float", 0.9652823807, 0.9655317532),
    ("p3_float", 0.9660940683, 0.9655317532),
];

/// One unit in the last digit that the generators print.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_the_authors_code() {
    check_goldens(GOLDENS.iter().copied(), TOLERANCE, |case| {
        let pair = fixture("ms_ssim", case, "pgm");
        score_fixture(Metric::MsSsim(SsimMode::Luma709), pair, ColorSpace::SRGB)
    });
}

#[test]
fn matches_a_second_implementation_in_every_depth_and_color() {
    let pair = Rgb16Pair::from_gray_fixture("ms_ssim", "sixteen_bit");
    let luma = COLOR_GOLDENS.iter().map(|&(case, luma, _)| (case, luma));
    let channels = COLOR_GOLDENS
        .iter()
        .map(|&(case, _, channels)| (case, channels));
    check_goldens(luma, TOLERANCE, |case| {
        pair.score_color_case(Metric::MsSsim(SsimMode::Luma), case)
    });
    check_goldens(channels, TOLERANCE, |case| {
        pair.score_color_case(Metric::MsSsim(SsimMode::RgbAveraged), case)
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
            let score = Metric::MsSsim(mode).score(&a, &b).unwrap();
            let ssim = Metric::Ssim(mode).score(&a, &b).unwrap();
            assert_eq!(
                score.to_bits(),
                ssim.to_bits(),
                "{width}x{height}: {score} {ssim}"
            );
        }
    }
}

/// Without any texture, only the luminance at the coarsest scale counts.
#[test]
fn three_scales_have_the_weights_of_three() {
    let [a, b] = [100, 120].map(|level| Content::solid(48, 48, [level; 3]));
    let [a, b] = [a, b].map(|content| content.image::<Rgb8>(ColorSpace::SRGB));
    let score = Metric::MsSsim(SsimMode::RgbAveraged).score(&a, &b).unwrap();
    let c1 = (0.01 * 255.0_f64).powi(2);
    let (a, b) = (100.0, 120.0);
    let luminance = (2.0 * a * b + c1) / (a * a + b * b + c1);
    let expected = luminance.powf(0.3001 / (0.0448 + 0.2856 + 0.3001));
    assert!((score - expected).abs() < 1e-9, "{score}, not {expected}");
}
