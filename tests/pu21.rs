//! PU21-specific black-box tests.
//!
//! The universal property battery lives in `tests/properties.rs`, and the comparison
//! with the authors' code in `tests/pu21_reference.rs`. This file pins what sets these
//! metrics apart from PSNR and SSIM of code values: only the light matters, and how
//! bright it is does.
#![cfg(feature = "pu21")]

mod common;
#[path = "../benches/peak_heap/mod.rs"]
mod peak_heap;

use common::*;
use iqa::{
    ColorSpace, Primaries, Pu21PsnrMode, Pu21PsnrOptions, Pu21SsimOptions, TransferFunction,
    pu21_psnr, pu21_ssim,
};
use peak_heap::peak_heap;

const RGB: Pu21PsnrOptions = Pu21PsnrOptions::new().with_mode(Pu21PsnrMode::RgbAveraged);
const LUMINANCE: Pu21PsnrOptions = Pu21PsnrOptions::new().with_mode(Pu21PsnrMode::Luminance);

fn scores<F: iqa::PixelFormat>(a: &Image<F>, b: &Image<F>) -> [f64; 3] {
    [
        pu21_psnr(a, b, RGB),
        pu21_psnr(a, b, LUMINANCE),
        pu21_ssim(a, b, Pu21SsimOptions::new()),
    ]
    .map(Result::unwrap)
}

#[test]
fn the_default_is_the_psnr_of_all_channels() {
    let color = lit(ColorSpace::SRGB, 100.0);
    let base = declared_as(&Rgb8::base(16, 16), color);
    let distorted = declared_as(&Rgb8::distort(&Rgb8::base(16, 16), 20.0), color);
    let score = |opts| pu21_psnr(&base, &distorted, opts).unwrap();
    assert_eq!(score(Pu21PsnrOptions::default()), score(RGB));
    assert_ne!(score(RGB), score(LUMINANCE));
}

#[test]
fn how_light_is_encoded_does_not_matter() {
    // The same light as PQ and as linear samples.
    let base = RgbF32::base(24, 24);
    let pq =
        [&base, &RgbF32::distort(&base, 20.0)].map(|img| declared_as(img, ColorSpace::BT2100_PQ));
    let linear = lit(
        ColorSpace::new(Primaries::BT2020, TransferFunction::Linear).unwrap(),
        10_000.0,
    );
    let decoded = pq.each_ref().map(|img| {
        let samples = img.samples().iter().map(|&s| pq_light(s)).collect();
        Image::<RgbF32>::new(24, 24, samples, linear).unwrap()
    });
    let (a, b) = (scores(&pq[0], &pq[1]), scores(&decoded[0], &decoded[1]));
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() < 1e-3, "{a}, {b}");
    }
}

/// The EOTF of BT.2100, relative to 10,000 cd/m².
fn pq_light(signal: f32) -> f32 {
    let root = f64::from(signal).powf(32.0 / 2523.0);
    let ratio = (root - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * root);
    ratio.powf(16_384.0 / 2610.0) as f32
}

#[test]
fn a_brighter_display_shows_more() {
    let base = Rgb8::base(24, 24);
    let distorted = Rgb8::distort(&base, 20.0);
    let on = |peak| {
        let color = lit(ColorSpace::SRGB, peak);
        scores(&declared_as(&base, color), &declared_as(&distorted, color))
    };
    let (dim, bright) = (on(10.0), on(1000.0));
    for (dim, bright) in dim.iter().zip(bright) {
        assert!(*dim > bright, "{dim}, {bright}");
    }
}

#[test]
fn colors_of_equal_luminance_differ_only_in_rgb() {
    let color = lit(
        ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap(),
        100.0,
    );
    let solid = |rgb: [f32; 3]| Image::<RgbF32>::new(12, 12, rgb.repeat(12 * 12), color).unwrap();
    // The weights of `pu21_metric.m`; those of BT.709 luma have fewer digits.
    let green = (0.212656 * 0.5 + 0.072186 * 0.5) / 0.715158;
    let [rgb, luminance, ssim] = scores(&solid([0.5, 0.0, 0.5]), &solid([0.0, green as f32, 0.0]));
    assert!(rgb < 10.0, "{rgb}");
    assert!(luminance > 100.0, "{luminance}");
    assert!(ssim > 1.0 - 1e-9, "{ssim}");
}

#[test]
fn memory_does_not_grow_with_the_height() {
    let peak = |width, height| {
        let color = lit(ColorSpace::SRGB, 100.0);
        let base = declared_as(&Gray8::base(width, height), color);
        let distorted = declared_as(&Gray8::distort(&base, 20.0), color);
        let (score, bytes) = peak_heap(|| pu21_ssim(&base, &distorted, Pu21SsimOptions::new()));
        score.unwrap();
        let (score, none) = peak_heap(|| pu21_psnr(&base, &distorted, RGB));
        score.unwrap();
        assert_eq!(none, 0);
        bytes
    };
    let (low, high) = (peak(192, 192), peak(192, 960));
    assert_eq!(low, high);
    // The figure is not zero because nothing was counted: a row has 192 samples.
    assert!(low > 192 * size_of::<f64>(), "{low} bytes");
}
