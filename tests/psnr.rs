//! PSNR against its definition.
#![cfg(feature = "psnr")]

mod common;

use common::{COLOR_CASES, Content, Metric, Rgb16Pair, luma_weights, random_pair};
use iqa::{ColorSpace, PsnrMode, Rgb8};
use proptest::prelude::*;

/// PSNR of a signal with full scale at 1.
fn psnr(errors: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = errors.len() as f64;
    -10.0 * (errors.map(|e| e * e).sum::<f64>() / count).log10()
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn every_mode_depth_and_color_matches_the_definition(
        [a, b] in random_pair(1),
        case in prop::sample::select(&COLOR_CASES),
    ) {
        let samples = [&a, &b].map(|content| {
            let rgb = content.pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]);
            // The low byte holds detail too.
            rgb.map(|s| u16::from(s) * 251).collect()
        });
        let pair = Rgb16Pair { size: (a.width, a.height), samples };
        let [x, y] = pair.signal(case);

        let errors: Vec<f64> = x.iter().zip(&y).flat_map(|(x, y)| [0, 1, 2].map(|c| x[c] - y[c])).collect();
        let score = pair.score_color_case(Metric::Psnr(PsnrMode::RgbAveraged), case);
        let expected = psnr(errors.iter().copied());
        prop_assert!(score == expected || (score - expected).abs() < 1e-9, "{} {}", score, expected);

        let weights = luma_weights(case);
        let luma = errors.as_chunks().0.iter().map(|e: &[f64; 3]| (0..3).map(|c| weights[c] * e[c]).sum());
        let score = pair.score_color_case(Metric::Psnr(PsnrMode::Luma), case);
        let expected = psnr(luma);
        prop_assert!(score == expected || (score - expected).abs() < 1e-9, "{} {}", score, expected);
    }
}

#[test]
fn luma709_is_the_luma_of_bt709() {
    let pair = [[10, 20, 30], [40, 60, 80]].map(|rgb| Content::solid(4, 4, rgb));
    let [a, b] = pair
        .each_ref()
        .map(|content| content.image::<Rgb8>(ColorSpace::SRGB));
    let error = 0.2126 * 30.0 + 0.7152 * 40.0 + 0.0722 * 50.0;
    let score = Metric::Psnr(PsnrMode::Luma709).score(&a, &b).unwrap();
    assert!(
        (score - 20.0 * (255.0_f64 / error).log10()).abs() < 1e-9,
        "{score}"
    );
}
