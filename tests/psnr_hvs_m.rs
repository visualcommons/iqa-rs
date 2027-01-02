//! PSNR-HVS-M against the authors' code, and its colors against a second implementation.
//!
//! `scripts/gen-psnrhvs-goldens.sh` and `.py` print the tables. `odd_rect` and
//! `sixteen_bit` have partial blocks on both axes.
#![cfg(feature = "psnr-hvs-m")]

mod common;

use common::{Content, Metric, Rgb16Pair, check_goldens, fixture, score_fixture};
use iqa::{ColorSpace, Gray8, PsnrHvsMode};

/// Scores in dB of gray images, from Ponomarenko's `psnrhvsm.m`.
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

/// `(case, Luma, RgbAveraged)`: from a second implementation in
/// NumPy, as the authors' code takes one plane.
const COLOR_GOLDENS: &[(&str, f64, f64)] = &[
    ("p3_10_bit", 28.2803649678, 26.3859531753),
    ("bt2020_12_bit", 28.2832778178, 26.3629725285),
    ("adobe_16_bit", 28.5224048077, 26.3679902789),
    ("prophoto_16_bit", 28.0208823559, 26.3679902789),
    ("srgb_float", 26.1988879683, 24.4297898501),
    ("p3_float", 26.3209071460, 24.4297898501),
];

/// One unit in the last digit that the generators print.
const TOLERANCE: f64 = 1e-10;

#[test]
fn matches_the_authors_code() {
    check_goldens(GOLDENS.iter().copied(), TOLERANCE, |case| {
        let pair = fixture("psnr_hvs_m", case, "pgm");
        score_fixture(
            Metric::PsnrHvsM(PsnrHvsMode::Luma709),
            pair,
            ColorSpace::SRGB,
        )
    });
}

#[test]
fn matches_a_second_implementation_in_every_depth_and_color() {
    let pair = Rgb16Pair::from_gray_fixture("psnr_hvs_m", "sixteen_bit");
    let luma = COLOR_GOLDENS.iter().map(|&(case, luma, _)| (case, luma));
    let channels = COLOR_GOLDENS
        .iter()
        .map(|&(case, _, channels)| (case, channels));
    check_goldens(luma, TOLERANCE, |case| {
        pair.score_color_case(Metric::PsnrHvsM(PsnrHvsMode::Luma), case)
    });
    check_goldens(channels, TOLERANCE, |case| {
        pair.score_color_case(Metric::PsnrHvsM(PsnrHvsMode::RgbAveraged), case)
    });
}

/// As in the authors' code, the 5 columns and 2 rows that are left over do not count.
#[test]
fn partial_blocks_are_ignored() {
    let sample = |x, y| (x * 7 + y * 5) as u8;
    let inverted_where = |inverted: fn(u32, u32) -> bool| {
        let pixel = |x, y| {
            if inverted(x, y) {
                !sample(x, y)
            } else {
                sample(x, y)
            }
        };
        Content::new(21, 18, |x, y| [pixel(x, y); 3]).image::<Gray8>(ColorSpace::SRGB)
    };
    let reference = inverted_where(|_, _| false);
    let metric = Metric::PsnrHvsM(PsnrHvsMode::Luma);
    let outside = inverted_where(|x, y| x >= 16 || y >= 16);
    assert_eq!(metric.score(&reference, &outside).unwrap(), f64::INFINITY);
    let inside = inverted_where(|x, y| (x, y) == (15, 15));
    assert!(metric.score(&reference, &inside).unwrap().is_finite());
}
