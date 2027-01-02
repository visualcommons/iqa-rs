//! CIEDE2000 from pixels to the mean, against `colour-science`.
//!
//! `scripts/gen-ciede2000-goldens.py` prints the tables. The unit tests check the formula
//! itself with the data of Sharma, Wu & Dalal.
#![cfg(feature = "ciede2000")]

mod common;

use common::{Metric, Rgb16Pair, check_goldens, fixture, score_fixture};
use iqa::ColorSpace;

/// From `colour-science` as it is. Its matrix from sRGB to XYZ has the four decimals of
/// IEC 61966-2-1, and ours has seven.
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

/// From `colour-science` with our matrix and white, so that only the arithmetic differs.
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

/// From `colour-science` with the matrices that it derives from the primaries.
const COLOR_GOLDENS: &[(&str, f64)] = &[
    ("p3_10_bit", 3.1386800350),
    ("bt2020_12_bit", 3.3015750538),
    ("adobe_16_bit", 3.0741086946),
    ("prophoto_16_bit", 2.9654159731),
    ("srgb_float", 3.6613799142),
    ("p3_float", 3.7549317743),
];

/// One unit in the last digit that the generator prints.
const TOLERANCE: f64 = 1e-10;

fn score(case: &str) -> f64 {
    score_fixture(
        Metric::Ciede2000,
        fixture("ciede2000", case, "ppm"),
        ColorSpace::SRGB,
    )
}

#[test]
fn matches_colour_science() {
    // The largest difference that the rounded matrix makes is 0.00046.
    check_goldens(GOLDENS.iter().copied(), 6e-4, score);
}

#[test]
fn matches_colour_science_with_the_same_matrix() {
    check_goldens(GOLDENS_SAME_MATRIX.iter().copied(), TOLERANCE, score);
}

#[test]
fn matches_colour_science_in_every_depth_and_color() {
    let pair = Rgb16Pair::fixture("ciede2000", "sixteen_bit");
    check_goldens(COLOR_GOLDENS.iter().copied(), TOLERANCE, |case| {
        pair.score_color_case(Metric::Ciede2000, case)
    });
}
