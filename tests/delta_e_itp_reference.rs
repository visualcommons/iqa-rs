//! Numerical cross-validation of `iqa::delta_e_itp` against `colour-science`, an
//! independent implementation of ITU-R BT.2124 and BT.2100.
//!
//! The inline tests of `src/delta_e_itp.rs` check the formula with the worked example
//! of BT.2124. This file checks the whole path from samples to the mean: the scaling
//! of every bit depth, each transfer function, the system gamma of HLG, the conversion
//! of primaries, and the pooling. `scripts/gen-delta-e-itp-goldens.py` writes the
//! 16-bit PPM fixtures and prints [`GOLDENS`] for the same files.
#![cfg(feature = "delta-e-itp")]

mod common;

use std::path::Path;

use common::{Store, adobe_rgb, lit, prophoto_rgb, score_color_case};
use iqa::{BitDepth, ColorSpace, DeltaEItpOptions, Primaries, Rgb8, TransferFunction, delta_e_itp};

/// Mean ΔE ITP from `colour-science` 0.4.7. Regenerate with
/// `uv run scripts/gen-delta-e-itp-goldens.py`.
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

/// The generator prints ten decimals. PQ raises to the power of 79, which magnifies
/// the differences between the math libraries of platforms.
const TOLERANCE: f64 = 1e-9;

/// `(case, fixture, color, storage)`: the same as `CASES` in the generator.
fn cases() -> Vec<(&'static str, &'static str, ColorSpace, Store)> {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    let hlg = |peak| lit(ColorSpace::BT2100_HLG, peak);
    let bt709 = |primaries| new(primaries, TransferFunction::Bt709);
    let [eight, ten, twelve, sixteen] = [
        BitDepth::Eight,
        BitDepth::Ten,
        BitDepth::Twelve,
        BitDepth::Sixteen,
    ]
    .map(Store::Depth);
    let pq_p3 = new(Primaries::DISPLAY_P3, TransferFunction::Pq);
    let hlg_709 = new(Primaries::BT709, TransferFunction::Hlg);
    let linear = new(Primaries::BT2020, TransferFunction::Linear);
    vec![
        ("pq_10_bit", "full", ColorSpace::BT2100_PQ, ten),
        ("pq_16_bit_p3", "full", pq_p3, sixteen),
        ("hlg_1000_10_bit", "full", hlg(1000.0), ten),
        ("hlg_400_12_bit", "full", hlg(400.0), twelve),
        ("hlg_2000_16_bit", "full", hlg(2000.0), sixteen),
        ("hlg_4000_10_bit", "full", hlg(4000.0), ten),
        ("hlg_100_10_bit", "full", hlg(100.0), ten),
        (
            "hlg_1000_16_bit_bt709",
            "full",
            lit(hlg_709, 1000.0),
            sixteen,
        ),
        ("srgb_80_8_bit", "full", lit(ColorSpace::SRGB, 80.0), eight),
        (
            "bt709_100_10_bit",
            "full",
            lit(bt709(Primaries::BT709), 100.0),
            ten,
        ),
        (
            "bt2020_203_12_bit",
            "full",
            lit(bt709(Primaries::BT2020), 203.0),
            twelve,
        ),
        ("adobe_160_16_bit", "full", lit(adobe_rgb(), 160.0), sixteen),
        (
            "prophoto_120_16_bit",
            "full",
            lit(prophoto_rgb(), 120.0),
            sixteen,
        ),
        ("linear_1000_16_bit", "full", lit(linear, 1000.0), sixteen),
        (
            "srgb_100_float",
            "bright",
            lit(ColorSpace::SRGB, 100.0),
            Store::Float,
        ),
        (
            "p3_500_float",
            "bright",
            lit(ColorSpace::DISPLAY_P3, 500.0),
            Store::Float,
        ),
        (
            "photo_stream",
            "../photos/stream",
            lit(ColorSpace::SRGB, 100.0),
            eight,
        ),
        (
            "photo_fruit",
            "../photos/fruit",
            lit(ColorSpace::SRGB, 100.0),
            eight,
        ),
        (
            "photo_flower",
            "../photos/flower",
            lit(ColorSpace::SRGB, 100.0),
            eight,
        ),
        (
            "photo_stone",
            "../photos/stone",
            lit(ColorSpace::SRGB, 100.0),
            eight,
        ),
    ]
}

#[test]
fn matches_colour_science_for_every_depth_and_color() {
    let cases = cases();
    assert_eq!(cases.len(), GOLDENS.len());
    let mut misses = Vec::new();
    for ((case, fixture, color, store), &(label, golden)) in cases.into_iter().zip(GOLDENS) {
        assert_eq!(case, label);
        let (size, reference) = open(&format!("{fixture}_ref.ppm"));
        let (_, distorted) = open(&format!("{fixture}_dist.ppm"));
        let ours = score_color_case(
            size,
            [&reference, &distorted],
            (color, store),
            |a, b| delta_e_itp(a, b, DeltaEItpOptions::default()),
            |a, b| delta_e_itp(a, b, DeltaEItpOptions::default()),
        );
        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{case}: ours={ours:.10} colour-science={golden:.10} (Δ={delta:.1e})");
        if delta > TOLERANCE || delta.is_nan() {
            misses.push(case);
        }
    }
    assert!(misses.is_empty(), "further off than allowed: {misses:?}");
}

/// `Bt709` is shown as BT.1886 with a black level of zero, which is a power of 2.4.
#[test]
fn bt709_is_decoded_as_a_display_does() {
    let pair = [
        common::srgb8(8, 8, |x, y, c| (x * 30 + y + c as u32) as u8),
        common::srgb8(8, 8, |x, y, _| (x * 28 + y) as u8),
    ];
    let score = |transfer| {
        let color = lit(ColorSpace::new(Primaries::BT709, transfer).unwrap(), 100.0);
        let [a, b] = pair
            .each_ref()
            .map(|img| common::declared_as::<Rgb8>(img, color));
        delta_e_itp(&a, &b, DeltaEItpOptions::default()).unwrap()
    };
    assert_eq!(
        score(TransferFunction::Bt709),
        score(TransferFunction::Gamma(2.4))
    );
}

fn open(name: &str) -> ((u32, u32), Vec<u16>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/delta_e_itp")
        .join(name);
    let image = image::open(&path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .into_rgb16();
    (image.dimensions(), image.into_raw())
}
