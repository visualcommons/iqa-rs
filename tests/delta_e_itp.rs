//! ΔE ITP from pixels to the mean, against `colour-science`.
//!
//! `scripts/gen-delta-e-itp-goldens.py` writes the fixtures and prints [`GOLDENS`]. The
//! unit tests check the formula itself with the worked example of BT.2124.
#![cfg(feature = "delta-e-itp")]

mod common;

use common::{
    EIGHT, Metric, Rgb16Pair, SIXTEEN, Store, TEN, TWELVE, adobe_rgb, check_goldens, lit,
    prophoto_rgb,
};
use iqa::{ColorSpace, Primaries, TransferFunction};

/// Mean ΔE ITP from `colour-science`.
const GOLDENS: &[(&str, f64)] = &[
    ("pq_10_bit", 16.7780056938),
    ("pq_16_bit_p3", 14.7522834748),
    ("hlg_1000_10_bit", 12.0898984853),
    ("hlg_400_12_bit", 11.8202302092),
    ("hlg_2000_16_bit", 12.3786530999),
    ("hlg_4000_10_bit", 12.4472417541),
    ("hlg_100_10_bit", 10.7635288909),
    ("hlg_1000_16_bit_bt709", 9.5544382422),
    ("srgb_80_8_bit", 8.0416833017),
    ("bt709_100_10_bit", 7.1264459803),
    ("bt2020_203_12_bit", 10.6348835765),
    ("adobe_160_16_bit", 8.7400043222),
    ("prophoto_120_16_bit", 16.8324971414),
    ("linear_1000_16_bit", 27.7806980433),
    ("srgb_100_float", 4.4920980211),
    ("p3_500_float", 6.1953448260),
    ("photo_stream", 5.3944276711),
    ("photo_fruit", 13.9597248580),
    ("photo_flower", 3.7389652089),
    ("photo_stone", 12.3271811310),
];

/// The fixture, color, and storage of a case, as `CASES` in the generator has them.
fn case(name: &str) -> (&str, ColorSpace, Store) {
    let new = |primaries, transfer, peak| lit(ColorSpace::new(primaries, transfer).unwrap(), peak);
    let hlg = |peak| lit(ColorSpace::BT2100_HLG, peak);
    let (bt709, bt2020) = (Primaries::BT709, Primaries::BT2020);
    let pq_p3 = ColorSpace::new(Primaries::DISPLAY_P3, TransferFunction::Pq).unwrap();
    match name {
        "pq_10_bit" => ("full", ColorSpace::BT2100_PQ, TEN),
        "pq_16_bit_p3" => ("full", pq_p3, SIXTEEN),
        "hlg_1000_10_bit" => ("full", hlg(1000.0), TEN),
        "hlg_400_12_bit" => ("full", hlg(400.0), TWELVE),
        "hlg_2000_16_bit" => ("full", hlg(2000.0), SIXTEEN),
        "hlg_4000_10_bit" => ("full", hlg(4000.0), TEN),
        "hlg_100_10_bit" => ("full", hlg(100.0), TEN),
        "hlg_1000_16_bit_bt709" => ("full", new(bt709, TransferFunction::Hlg, 1000.0), SIXTEEN),
        "srgb_80_8_bit" => ("full", lit(ColorSpace::SRGB, 80.0), EIGHT),
        "bt709_100_10_bit" => ("full", new(bt709, TransferFunction::Bt709, 100.0), TEN),
        "bt2020_203_12_bit" => ("full", new(bt2020, TransferFunction::Bt709, 203.0), TWELVE),
        "adobe_160_16_bit" => ("full", lit(adobe_rgb(), 160.0), SIXTEEN),
        "prophoto_120_16_bit" => ("full", lit(prophoto_rgb(), 120.0), SIXTEEN),
        "linear_1000_16_bit" => (
            "full",
            new(bt2020, TransferFunction::Linear, 1000.0),
            SIXTEEN,
        ),
        "srgb_100_float" => ("bright", lit(ColorSpace::SRGB, 100.0), Store::Float),
        "p3_500_float" => ("bright", lit(ColorSpace::DISPLAY_P3, 500.0), Store::Float),
        photo => (photo, lit(ColorSpace::SRGB, 100.0), EIGHT),
    }
}

#[test]
fn matches_colour_science_in_every_depth_and_color() {
    // The generator prints ten decimals. PQ raises to the power of 79, which magnifies the
    // differences between the math libraries of platforms.
    check_goldens(GOLDENS.iter().copied(), 1e-9, |name| {
        let (fixture, color, store) = case(name);
        Rgb16Pair::fixture("delta_e_itp", fixture).score(Metric::DeltaEItp, color, store)
    });
}
