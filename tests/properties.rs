//! What every metric promises, checked on random images.
//!
//! [`scores`] draws the size, the content, the color, and the pixel format, and shrinks a
//! failure to a small one. `PROPTEST_CASES=10000 cargo test --test properties` looks longer.

// Without a metric there is nothing to check. The others enable `ssim`.
#![cfg(any(
    feature = "psnr",
    feature = "ssim",
    feature = "iw-ssim",
    feature = "psnr-hvs-m",
    feature = "ciede2000",
    feature = "delta-e-itp",
    feature = "cvvdp",
    feature = "ssimulacra2",
    feature = "butteraugli",
))]

mod common;

use common::{Content, FromU8, Metric, adobe_rgb, lit, prophoto_rgb, random_pair};
use iqa::{
    BitDepth, ColorSpace, Error, Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32,
    Image, ImageView, PixelFormat, Primaries, Rgb8, Rgb16, RgbF32, Rgba8, Rgba16, RgbaF32,
    TransferFunction,
};
use proptest::prelude::*;

/// Three tests for each feature, over all modes of its metrics.
macro_rules! properties {
    ($($feature:literal, $name:ident: [$($metric:expr),+ $(,)?];)+) => {$(
        #[cfg(feature = $feature)]
        mod $name {
            #[allow(unused_imports)]
            use super::*;

            #[test]
            fn random_images_score_as_promised() {
                scores(&[$($metric),+]);
            }

            #[test]
            fn colors_are_scored_or_refused() {
                for metric in [$($metric),+] {
                    colors(metric);
                }
            }

            #[test]
            fn images_that_do_not_fit_are_refused() {
                for metric in [$($metric),+] {
                    refusals(metric);
                }
            }
        }
    )+};
}

properties! {
    "psnr", psnr: [
        Metric::Psnr(iqa::PsnrMode::RgbAveraged),
        Metric::Psnr(iqa::PsnrMode::Luma),
        Metric::Psnr(iqa::PsnrMode::Luma709),
    ];
    "ssim", ssim: [
        Metric::Ssim(iqa::SsimMode::RgbAveraged),
        Metric::Ssim(iqa::SsimMode::Luma),
        Metric::Ssim(iqa::SsimMode::Luma709),
    ];
    "dssim", dssim: [
        Metric::Dssim(iqa::SsimMode::RgbAveraged),
        Metric::Dssim(iqa::SsimMode::Luma),
        Metric::Dssim(iqa::SsimMode::Luma709),
    ];
    "ms-ssim", ms_ssim: [
        Metric::MsSsim(iqa::SsimMode::RgbAveraged),
        Metric::MsSsim(iqa::SsimMode::Luma),
        Metric::MsSsim(iqa::SsimMode::Luma709),
    ];
    "iw-ssim", iw_ssim: [
        Metric::IwSsim(iqa::SsimMode::RgbAveraged),
        Metric::IwSsim(iqa::SsimMode::Luma),
        Metric::IwSsim(iqa::SsimMode::Luma709),
    ];
    "psnr-hvs-m", psnr_hvs_m: [
        Metric::PsnrHvsM(iqa::PsnrHvsMode::RgbAveraged),
        Metric::PsnrHvsM(iqa::PsnrHvsMode::Luma),
        Metric::PsnrHvsM(iqa::PsnrHvsMode::Luma709),
    ];
    "ciede2000", ciede2000: [Metric::Ciede2000];
    "delta-e-itp", delta_e_itp: [Metric::DeltaEItp];
    "pu21", pu21: [
        Metric::Pu21Psnr(iqa::Pu21PsnrMode::RgbAveraged),
        Metric::Pu21Psnr(iqa::Pu21PsnrMode::Luminance),
        Metric::Pu21Ssim,
    ];
    "cvvdp", cvvdp: [
        Metric::Cvvdp(iqa::CvvdpDisplay::STANDARD_4K),
        Metric::Cvvdp(iqa::CvvdpDisplay::STANDARD_HDR_PQ),
        Metric::Cvvdp(iqa::CvvdpDisplay::STANDARD_HDR_HLG),
        Metric::Cvvdp(iqa::CvvdpDisplay::STANDARD_HDR_LINEAR),
    ];
    "ssimulacra2", ssimulacra2: [Metric::Ssimulacra2];
    "butteraugli", butteraugli: [Metric::Butteraugli];
}

/// Colors of every kind that some metric treats differently.
fn all_colors() -> Vec<ColorSpace> {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    vec![
        ColorSpace::SRGB,
        lit(ColorSpace::SRGB, 100.0),
        ColorSpace::DISPLAY_P3,
        adobe_rgb(),
        prophoto_rgb(),
        new(Primaries::BT2020, TransferFunction::Bt709),
        new(Primaries::BT709, TransferFunction::Bt709),
        new(Primaries::BT709, TransferFunction::Gamma(2.2)),
        new(Primaries::BT709, TransferFunction::Gamma(1.0)),
        new(Primaries::BT709, TransferFunction::Linear),
        lit(new(Primaries::BT709, TransferFunction::Linear), 1000.0),
        ColorSpace::BT2100_PQ,
        new(Primaries::BT709, TransferFunction::Pq),
        ColorSpace::BT2100_HLG,
        lit(ColorSpace::BT2100_HLG, 1000.0),
        new(Primaries::BT709, TransferFunction::Hlg),
    ]
}

/// Checks the promises for random images, each with one of `metrics`.
fn scores(metrics: &[Metric]) {
    let min_side = metrics[0].promise().min_side;
    let metric = prop::sample::select(metrics.to_vec()).prop_flat_map(|metric| {
        let mut colors = all_colors();
        colors.retain(|&color| metric.supports(color));
        (Just(metric), prop::sample::select(colors))
    });
    let config = ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").map_or(64, |cases| cases.parse().unwrap()),
        // A failure prints its input, so there is no file to keep.
        failure_persistence: None,
        ..ProptestConfig::default()
    };
    proptest!(config, |((metric, color) in metric, pair in random_pair(min_side), format in 0..12)| {
        match format {
            0 => promises::<Gray8>(metric, color, &pair),
            1 => promises::<Gray16>(metric, color, &pair),
            2 => promises::<GrayF32>(metric, color, &pair),
            3 => promises::<GrayAlpha8>(metric, color, &pair),
            4 => promises::<GrayAlpha16>(metric, color, &pair),
            5 => promises::<GrayAlphaF32>(metric, color, &pair),
            6 => promises::<Rgb8>(metric, color, &pair),
            7 => promises::<Rgb16>(metric, color, &pair),
            8 => promises::<RgbF32>(metric, color, &pair),
            9 => promises::<Rgba8>(metric, color, &pair),
            10 => promises::<Rgba16>(metric, color, &pair),
            _ => promises::<RgbaF32>(metric, color, &pair),
        }?;
    });
}

/// The promises for one pair, stored as `F`.
fn promises<F: PixelFormat<Sample: FromU8>>(
    metric: Metric,
    color: ColorSpace,
    pair: &[Content; 2],
) -> Result<(), TestCaseError> {
    let promise = metric.promise();
    let [a, b] = pair.each_ref().map(|content| content.image::<F>(color));
    let score = metric.score(&a, &b).unwrap();

    // Identical images are perfect, and nothing is better.
    for image in [&a, &b] {
        prop_assert_eq!(metric.score(image, image).unwrap(), promise.perfect);
    }
    prop_assert!(score.is_finite() || score == promise.perfect, "{}", score);
    prop_assert!(!metric.is_better(score, promise.perfect), "{}", score);

    // Neither the caller's buffer nor, if promised, the order makes a difference.
    let borrow = |image: &Image<F>| image.samples().to_vec();
    let (samples_a, samples_b) = (borrow(&a), borrow(&b));
    let view = |samples| ImageView::<F>::new(a.width(), a.height(), samples, color).unwrap();
    let borrowed = metric.score(view(&samples_a), view(&samples_b)).unwrap();
    prop_assert_eq!(borrowed.to_bits(), score.to_bits());
    if promise.symmetric {
        prop_assert_eq!(metric.score(&b, &a).unwrap().to_bits(), score.to_bits());
    }

    // Nor does how the same samples are stored.
    let gray = F::CHANNELS.count() < 3;
    let stored = |f: fn([u8; 4]) -> [u8; 4]| {
        pair.each_ref().map(|content| Content {
            pixels: content.pixels.iter().copied().map(f).collect(),
            ..*content
        })
    };
    let rgb = if gray {
        stored(|[r, _, _, a]| [r, r, r, a])
    } else {
        pair.clone()
    };
    let [a8, b8] = rgb.each_ref().map(|content| content.image::<Rgb8>(color));
    let eight = metric.score(&a8, &b8).unwrap();
    // `f32` cannot hold these samples exactly, and the C++ metrics compute in it.
    let tolerance = match size_of::<F::Sample>() {
        _ if metric.blends_alpha() => 0.05,
        4 => 1e-4,
        _ => 1e-8,
    };
    let close = eight == score || (eight - score).abs() <= tolerance * eight.abs().max(1.0);
    prop_assert!(close, "{} as 8-bit RGB, not {}", eight, score);
    let widened = [&a8, &b8].map(|image| {
        let samples = image.samples().iter().copied().map(u16::from).collect();
        Image::<Rgb16>::new(image.width(), image.height(), samples, color)
            .and_then(|image| image.with_bit_depth(BitDepth::Eight))
            .unwrap()
    });
    let same = metric.score(&widened[0], &widened[1]).unwrap();
    prop_assert_eq!(same.to_bits(), eight.to_bits());

    // Alpha is blended, or ignored.
    let [a, b] =
        [(&rgb[0], 2), (&rgb[0], 3)].map(|(x, seed)| x.with_alpha(seed).image::<Rgba8>(color));
    let transparent = metric.score(&a, &b).unwrap();
    if metric.blends_alpha() {
        prop_assert!(
            metric.is_better(promise.perfect, transparent),
            "{}",
            transparent
        );
    } else {
        prop_assert_eq!(transparent, promise.perfect);
    }
    Ok(())
}

/// Every color is scored, or refused by name, and more noise makes its score worse.
fn colors(metric: Metric) {
    let base = Content::gradient(48, 40);
    for color in all_colors() {
        let score = |amplitude| {
            let distorted = base.with_noise(1, amplitude);
            metric.score(&base.image::<Rgb8>(color), &distorted.image::<Rgb8>(color))
        };
        if metric.supports(color) {
            let scores = [0.0, 8.0, 22.0, 55.0].map(|amplitude| score(amplitude).unwrap());
            let falling = scores.is_sorted_by(|&a, &b| metric.is_better(a, b));
            assert!(falling, "{metric:?} in {color:?}: {scores:?}");
        } else {
            let result = score(8.0);
            let name = metric.promise().name;
            assert!(
                matches!(result, Err(Error::UnsupportedColor { metric, .. }) if metric == name),
                "{metric:?} in {color:?}: {result:?}",
            );
        }
    }
}

/// Two images that differ in size, color, or depth are refused, and so are small ones.
fn refusals(metric: Metric) {
    let color = all_colors()
        .into_iter()
        .find(|&color| metric.supports(color))
        .unwrap();
    let (base, other_size) = (Content::gradient(32, 32), Content::gradient(32, 24));
    let image = base.image::<Rgb16>(color);
    let refused = |a: &Image<Rgb16>, b: &Image<Rgb16>| metric.score(a, b).unwrap_err();

    let other_size = other_size.image(color);
    let p3 = ColorSpace::new(Primaries::DISPLAY_P3, color.transfer()).unwrap();
    let mut others = vec![p3];
    // PQ fixes its luminance.
    others.extend(color.with_peak_luminance(80.0));
    let other_depth = Content::solid(32, 32, [1; 3]).image::<Rgb16>(color);
    let other_depth = other_depth.with_bit_depth(BitDepth::Ten).unwrap();
    for swap in [false, true] {
        let refused = |other: &Image<Rgb16>| {
            if swap {
                refused(other, &image)
            } else {
                refused(&image, other)
            }
        };
        assert!(
            matches!(refused(&other_size), Error::DimensionMismatch { .. }),
            "{metric:?}"
        );
        assert!(
            matches!(refused(&other_depth), Error::BitDepthMismatch { .. }),
            "{metric:?}"
        );
        for &color in &others {
            let other_color = base.image(color);
            assert!(
                matches!(refused(&other_color), Error::ColorMismatch { .. }),
                "{metric:?}"
            );
        }
    }

    let min = metric.promise().min_side;
    for (width, height) in [(min - 1, min), (min, min - 1)] {
        if min == 1 {
            break;
        }
        let small = Content::gradient(width, height).image(color);
        let error = refused(&small, &small);
        assert!(
            matches!(error, Error::ImageTooSmall(w, h, m) if (w, h, m) == (width, height, min)),
            "{metric:?}: {error:?}",
        );
    }
}
