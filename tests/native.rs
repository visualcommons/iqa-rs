//! What the C++ metrics would get wrong, or end the process over, without the checks that
//! `iqa` puts before them.
#![cfg(any(feature = "ssimulacra2", feature = "butteraugli"))]

mod common;

use common::{Content, Metric, lit, prophoto_rgb};
use iqa::{ColorSpace, Error, Image, Primaries, Rgb8, RgbF32, Rgba8, TransferFunction};

const METRICS: &[Metric] = &[
    #[cfg(feature = "ssimulacra2")]
    Metric::Ssimulacra2,
    #[cfg(feature = "butteraugli")]
    Metric::Butteraugli,
];

/// Samples that libjxl cannot represent are refused in either image, and the largest one
/// that is accepted does not hide the distortion around it.
#[test]
fn extreme_samples_are_refused() {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    let largest = [
        (ColorSpace::SRGB, 65_504.0),
        (ColorSpace::DISPLAY_P3, 107.1),
        (new(Primaries::BT709, TransferFunction::Bt709), 161.4),
        (new(Primaries::BT2020, TransferFunction::Linear), 65_504.0),
        (new(Primaries::BT709, TransferFunction::Gamma(4.0)), 15.99),
        (prophoto_rgb(), 473.9),
        (ColorSpace::BT2100_PQ, 1.0),
        (lit(ColorSpace::BT2100_HLG, 1000.0), 1.0),
    ];
    let base = Content::gradient(64, 64);
    let distorted = base.with_noise(1, 40.0);
    let at = (32 * 64 + 32) * 3 + 1;
    for &metric in METRICS {
        for (color, max) in largest
            .into_iter()
            .filter(|&(color, _)| metric.supports(color))
        {
            let plain = [&base, &distorted].map(|content| content.image::<RgbF32>(color));
            let with = |value| {
                plain.each_ref().map(|image| {
                    let mut samples = image.samples().to_vec();
                    samples[at] = value;
                    Image::<RgbF32>::new(64, 64, samples, color).unwrap()
                })
            };
            for bad in [max * 1.001, f32::MAX, -0.5, -1e10] {
                let [a, b] = with(bad);
                for (x, y) in [(&a, &b), (&a, &plain[1]), (&plain[0], &b)] {
                    let result = metric.score(x, y);
                    assert!(
                        matches!(
                            result,
                            Err(Error::SampleOutOfRange { index, value, .. })
                                if index == at && value == f64::from(bad)
                        ),
                        "{metric:?}: {bad} in {color:?}: {result:?}",
                    );
                }
            }
            let score = metric.score(&plain[0], &plain[1]).unwrap();
            let [a, b] = with(max);
            let bright = metric.score(&a, &b).unwrap();
            let loss = (score - metric.promise().perfect).abs();
            assert!(
                (bright - score).abs() <= 0.1 * loss,
                "{metric:?}: one sample in {color:?} moved {score} to {bright}",
            );
        }
    }
}

/// libjxl would end the process for these colors. The limits are tight on both sides.
#[test]
fn colors_libjxl_cannot_convert_are_refused() {
    let d65 = (0.3127, 0.3290);
    let new = |red, green, blue, white| Primaries::new(red, green, blue, white).unwrap();
    let ap0 = new(
        (0.7347, 0.2653),
        (0.0, 1.0),
        (0.0001, -0.0770),
        (0.32168, 0.33767),
    );
    // libjxl stores coordinates in millionths and stops at about ±2^21 of them.
    let red_x = |x| new((x, 0.33), (0.3, 0.6), (0.15, 0.06), d65);
    let blue_y = |y| new((0.64, 0.33), (0.3, 0.6), (0.15, y), d65);
    let white = |white| new((2.0, -0.5), (0.3, 2.0), (-1.0, -0.5), white);
    let gamma = |exponent| (Primaries::BT709, TransferFunction::Gamma(exponent));
    let srgb = |primaries| (primaries, TransferFunction::Srgb);
    let content = Content::gradient(16, 16);
    let score = |metric: Metric, (primaries, transfer)| {
        let image = content.image::<Rgb8>(ColorSpace::new(primaries, transfer).unwrap());
        metric.score(&image, &image)
    };
    for &metric in METRICS {
        for color in [
            srgb(red_x(2.09)),
            srgb(blue_y(-2.09)),
            srgb(white((0.99, 0.33))),
            srgb(white((0.33, 0.99))),
            gamma(1.0),
            gamma(8192.0),
        ] {
            let score = score(metric, color).unwrap();
            assert_eq!(score, metric.promise().perfect, "{metric:?}: {color:?}");
        }
        for color in [
            (ap0, TransferFunction::Linear),
            srgb(red_x(2.1)),
            srgb(red_x(5.0)),
            srgb(blue_y(-2.1)),
            srgb(white((1.01, 0.33))),
            srgb(white((0.33, 1.01))),
            srgb(white((-0.01, 0.33))),
            gamma(0.99),
            gamma(8193.0),
        ] {
            let result = score(metric, color);
            assert!(
                matches!(
                    result,
                    Err(Error::UnsupportedColor { reason, .. })
                        if reason.contains("libjxl cannot convert")
                ),
                "{metric:?}: {color:?}: {result:?}",
            );
        }
    }
}

/// Runs the test above in a process of its own, as libjxl prints to standard error.
#[test]
fn refusing_a_color_prints_nothing() {
    let test = "colors_libjxl_cannot_convert_are_refused";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .output()
        .unwrap();
    let [stdout, stderr] =
        [&output.stdout, &output.stderr].map(|bytes| String::from_utf8_lossy(bytes));
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}{stderr}"
    );
    assert!(stderr.is_empty(), "{stderr}");
}

/// Alpha is skipped where every pixel is opaque. One that is not, in either image, counts.
#[test]
fn one_transparent_pixel_is_seen() {
    let white = Content::solid(16, 16, [255; 3]);
    for &metric in METRICS {
        for at in [0, 100, 255] {
            let mut hole = white.clone();
            hole.pixels[at][3] = 0;
            let [a, b] = [&white, &hole].map(|x| x.image::<Rgba8>(ColorSpace::SRGB));
            let perfect = metric.promise().perfect;
            for (x, y) in [(&a, &b), (&b, &a)] {
                let score = metric.score(x, y).unwrap();
                assert!(metric.is_better(perfect, score), "{metric:?}: pixel {at}");
            }
        }
    }
}

/// Rows are padded to whole SIMD vectors, which the metrics may read. Freed memory with
/// other contents must not reach the score, with or without a conversion and blending.
#[test]
fn row_padding_does_not_reach_the_score() {
    let base = Content::gradient(35, 33);
    let distorted = base.with_noise(1, 20.0);
    for &metric in METRICS {
        for color in [ColorSpace::SRGB, ColorSpace::DISPLAY_P3] {
            for reference in [base.clone(), base.with_alpha(2)] {
                let [a, b] = [&reference, &distorted].map(|x| x.image::<Rgba8>(color));
                let first = metric.score(&a, &b).unwrap();
                for byte in 0xA5..0xB5u8 {
                    for size in [4096usize, 8192, 16384, 65536] {
                        drop(std::hint::black_box(vec![byte; size]));
                    }
                    let again = metric.score(&a, &b).unwrap();
                    assert_eq!(first.to_bits(), again.to_bits(), "{metric:?}: {color:?}");
                }
            }
        }
    }
}
