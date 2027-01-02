//! SSIM against the authors' code, and its colors and sizes against a second implementation.
//!
//! `scripts/gen-ssim-goldens.sh` prints [`GOLDENS`].
#![cfg(feature = "ssim")]

mod common;

use common::{
    COLOR_CASES, Content, Metric, Rgb16Pair, check_goldens, fixture, luma_weights, random_pair,
    score_fixture,
};
use iqa::{ColorSpace, Gray8, SsimMode};
use proptest::prelude::*;

/// Mean SSIM of gray images, from Wang et al.'s `ssim_index.m`.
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

#[test]
fn matches_the_authors_code() {
    check_goldens(GOLDENS.iter().copied(), 1e-10, |case| {
        let pair = fixture("ssim", case, "pgm");
        score_fixture(Metric::Ssim(SsimMode::Luma709), pair, ColorSpace::SRGB)
    });
}

// The constants of the paper.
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

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn every_size_depth_and_color_matches_the_definition(
        [a, b] in random_pair(WINDOW as u32),
        case in prop::sample::select(&COLOR_CASES),
    ) {
        let samples = [&a, &b].map(|content| {
            let rgb = content.pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]);
            // The low byte holds detail too.
            rgb.map(|s| u16::from(s) * 251).collect()
        });
        let pair = Rgb16Pair { size: (a.width, a.height), samples };
        let signal = pair.signal(case);
        let reference = |weights: [f64; 3]| {
            let [x, y] = signal.each_ref().map(|signal| {
                let mix = |p: &[f64; 3]| (0..3).map(|c| weights[c] * p[c]).sum();
                signal.iter().map(mix).collect::<Vec<f64>>()
            });
            mean_ssim(a.width as usize, a.height as usize, &x, &y, 1.0)
        };

        let score = pair.score_color_case(Metric::Ssim(SsimMode::Luma), case);
        let luma = reference(luma_weights(case));
        prop_assert!((score - luma).abs() < 1e-9, "luma: {} {}", score, luma);

        let score = pair.score_color_case(Metric::Ssim(SsimMode::RgbAveraged), case);
        let channels = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(reference);
        let mean = channels.iter().sum::<f64>() / 3.0;
        prop_assert!((score - mean).abs() < 1e-9, "channels: {} {}", score, mean);
    }
}

/// Every window has the same value here, so plain addition would round the same way each
/// time and be off by 1.5e-11.
#[test]
fn rounding_does_not_add_up_over_a_large_image() {
    let [a, b] = [200, 210].map(|level| Content::solid(1024, 768, [level; 3]));
    let [a, b] = [a, b].map(|content| content.image::<Gray8>(ColorSpace::SRGB));
    let score = Metric::Ssim(SsimMode::RgbAveraged).score(&a, &b).unwrap();
    let c1 = (K1 * 255.0).powi(2);
    let expected = (2.0 * 200.0 * 210.0 + c1) / (200.0 * 200.0 + 210.0 * 210.0 + c1);
    assert!((score - expected).abs() < 1e-13, "{score}, not {expected}");
}
