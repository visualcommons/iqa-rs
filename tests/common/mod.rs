//! What the integration tests share: every metric behind one type, test images, and the
//! comparison with the scores of the reference programs.

// Each test crate uses a different part of this module.
#![allow(dead_code)]

mod metric;

use std::path::Path;

use image::DynamicImage;
use iqa::{
    BitDepth, ColorSpace, Gray8, Gray16, Image, PixelFormat, Primaries, Rgb8, Rgb16, RgbF32, Rgba8,
    Rgba16, TransferFunction,
};
pub use metric::Metric;
use proptest::prelude::*;

// --- Colors -----------------------------------------------------------------

/// `color`, with a full-scale sample at `luminance` cd/m².
pub fn lit(color: ColorSpace, luminance: f32) -> ColorSpace {
    color.with_peak_luminance(luminance).unwrap()
}

/// Adobe RGB (1998), whose exponent is 563/256.
pub fn adobe_rgb() -> ColorSpace {
    let primaries =
        Primaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), (0.3127, 0.3290)).unwrap();
    ColorSpace::new(primaries, TransferFunction::Gamma(563.0 / 256.0)).unwrap()
}

/// ProPhoto RGB without the linear toe of its curve. Its white is D50.
pub fn prophoto_rgb() -> ColorSpace {
    let primaries = Primaries::new(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        (0.3457, 0.3585),
    )
    .unwrap();
    ColorSpace::new(primaries, TransferFunction::Gamma(1.8)).unwrap()
}

// --- Test images ------------------------------------------------------------

/// A sample type that can hold 8-bit content.
pub trait FromU8 {
    fn from_u8(value: u8) -> Self;
}

impl FromU8 for u8 {
    fn from_u8(value: u8) -> Self {
        value
    }
}

impl FromU8 for u16 {
    fn from_u8(value: u8) -> Self {
        u16::from(value) * 257
    }
}

impl FromU8 for f32 {
    fn from_u8(value: u8) -> Self {
        // As libjxl scales it. SSIMULACRA2 tells a rounded quotient from that.
        f32::from(value) * (1.0 / 255.0)
    }
}

/// What an image shows, in 8-bit RGBA, before it is stored in some pixel format.
#[derive(Debug, Clone, PartialEq)]
pub struct Content {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[u8; 4]>,
}

impl Content {
    /// Opaque content with the color `f(x, y)`.
    pub fn new(width: u32, height: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Self {
        let at = |i| f(i % width, i / width);
        let pixels = (0..width * height).map(|i| {
            let [r, g, b] = at(i);
            [r, g, b, 255]
        });
        Self {
            width,
            height,
            pixels: pixels.collect(),
        }
    }

    pub fn solid(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        Self::new(width, height, |_, _| rgb)
    }

    /// Ramps within 96 to 159, which leaves room for noise.
    pub fn gradient(width: u32, height: u32) -> Self {
        Self::new(width, height, |x, y| {
            [0, 13, 26].map(|offset| (96 + (x * 2 + y * 3 + offset) % 64) as u8)
        })
    }

    /// Adds noise of up to `amplitude` to the color. The same `seed` gives the same noise
    /// at every amplitude.
    pub fn with_noise(&self, seed: u32, amplitude: f64) -> Self {
        let mut noisy = self.clone();
        for (i, pixel) in (0..).zip(&mut noisy.pixels) {
            for (c, sample) in (0..).zip(&mut pixel[..3]) {
                let unit = f64::from(hash(seed, i, c) % 20_001) / 10_000.0 - 1.0;
                *sample = (f64::from(*sample) + amplitude * unit).round() as u8;
            }
        }
        noisy
    }

    /// Alpha from transparent to opaque, which `seed` changes.
    pub fn with_alpha(&self, seed: u32) -> Self {
        let mut transparent = self.clone();
        for (i, pixel) in (0..).zip(&mut transparent.pixels) {
            pixel[3] = hash(seed, i, 3) as u8;
        }
        transparent
    }

    /// The content as an image in the pixel format `F`. Gray formats take the red channel.
    pub fn image<F: PixelFormat<Sample: FromU8>>(&self, color: ColorSpace) -> Image<F> {
        let channels: &[usize] = match F::CHANNELS.count() {
            1 => &[0],
            2 => &[0, 3],
            3 => &[0, 1, 2],
            _ => &[0, 1, 2, 3],
        };
        let samples = self.pixels.iter().flat_map(|pixel| {
            let stored = |&c: &usize| F::Sample::from_u8(pixel[c]);
            channels.iter().map(stored)
        });
        Image::new(self.width, self.height, samples.collect(), color).unwrap()
    }
}

/// Well-mixed bits of three integers.
fn hash(a: u32, b: u32, c: u32) -> u32 {
    let mut h =
        a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    h ^ h >> 13
}

/// A gradient and a pattern of its own, and that with added noise, at any size from
/// `min_side` up.
pub fn random_pair(min_side: u32) -> impl Strategy<Value = [Content; 2]> {
    let side = min_side..min_side + 40;
    let slopes = prop::array::uniform3((0u32..8, 0u32..8, 0u32..256));
    (
        side.clone(),
        side,
        slopes,
        any::<u32>(),
        0.0..90.0,
        1.0..90.0,
    )
        .prop_map(|(width, height, slopes, seed, texture, noise)| {
            let ramps = Content::new(width, height, |x, y| {
                slopes.map(|(across, down, offset)| (x * across + y * down + offset) as u8)
            });
            let reference = ramps.with_noise(seed, texture);
            let distorted = reference.with_noise(seed ^ 1, noise);
            [reference, distorted]
        })
}

// --- Reference scores -------------------------------------------------------

/// Compares `score` of every case with the score that a reference program gave it.
///
/// It prints every difference before it fails, so that one run shows how far off a
/// platform is. See them with `cargo test -- --nocapture`.
pub fn check_goldens<'a>(
    goldens: impl IntoIterator<Item = (&'a str, f64)>,
    tolerance: f64,
    score: impl Fn(&str) -> f64,
) {
    let mut misses = Vec::new();
    for (case, golden) in goldens {
        let ours = score(case);
        let delta = (ours - golden).abs();
        eprintln!("{case}: ours={ours:.12} reference={golden:.12} (Δ={delta:.1e})");
        if delta > tolerance || delta.is_nan() {
            misses.push(case);
        }
    }
    assert!(
        misses.is_empty(),
        "further off than {tolerance:e}: {misses:?}"
    );
}

/// The reference and the distorted image of a case, `tests/fixtures/<directory>/<case>`.
///
/// `a_lo`, `a_hi`, and `a_dist` are distortions of `a_ref`. Any other case `a` is `a_dist`
/// against `a_ref`, and `photo_a` is in `photos`.
pub fn fixture(directory: &str, case: &str, extension: &str) -> [DynamicImage; 2] {
    let (directory, case) = match case.strip_prefix("photo_") {
        Some(photo) => ("photos", photo),
        None => (directory, case),
    };
    let (reference, distorted) = match case.rsplit_once('_') {
        Some((base, "lo" | "hi" | "dist")) => (base, case.to_owned()),
        _ => (case, format!("{case}_dist")),
    };
    [format!("{reference}_ref"), distorted].map(|name| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(directory)
            .join(name)
            .with_extension(extension);
        image::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    })
}

/// Scores a fixture in the pixel format it is stored in.
pub fn score_fixture(metric: Metric, pair: [DynamicImage; 2], color: ColorSpace) -> f64 {
    use DynamicImage::{ImageLuma8, ImageLuma16, ImageRgb8, ImageRgb16, ImageRgba8, ImageRgba16};
    let [reference, distorted] = pair;
    let size = (reference.width(), reference.height());
    match (reference, distorted) {
        (ImageLuma8(a), ImageLuma8(b)) => {
            score_samples::<Gray8>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        (ImageLuma16(a), ImageLuma16(b)) => {
            score_samples::<Gray16>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        (ImageRgb8(a), ImageRgb8(b)) => {
            score_samples::<Rgb8>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        (ImageRgb16(a), ImageRgb16(b)) => {
            score_samples::<Rgb16>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        (ImageRgba8(a), ImageRgba8(b)) => {
            score_samples::<Rgba8>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        (ImageRgba16(a), ImageRgba16(b)) => {
            score_samples::<Rgba16>(metric, size, [a.into_raw(), b.into_raw()], color)
        }
        _ => panic!("a pair of no format that the fixtures have"),
    }
}

fn score_samples<F: PixelFormat>(
    metric: Metric,
    (width, height): (u32, u32),
    pair: [Vec<F::Sample>; 2],
    color: ColorSpace,
) -> f64 {
    let [a, b] =
        pair.map(|samples| Image::<F>::new(width, height, samples, color).expect("a valid image"));
    metric.score(&a, &b).unwrap()
}

// --- One fixture in many depths and colors ----------------------------------

/// How 16-bit samples are stored for a case.
#[derive(Debug, Clone, Copy)]
pub enum Store {
    /// The top bits, as `u16` of this depth.
    Depth(BitDepth),
    /// `sample / 65535 * 1.25 - 0.125` as `f32`, so some leave 0 to 1.
    Float,
}

pub const EIGHT: Store = Store::Depth(BitDepth::Eight);
pub const TEN: Store = Store::Depth(BitDepth::Ten);
pub const TWELVE: Store = Store::Depth(BitDepth::Twelve);
pub const SIXTEEN: Store = Store::Depth(BitDepth::Sixteen);

/// The cases that the metrics of code values share. `COLOR_CASES` in the
/// `scripts/gen-*-goldens.py` generators lists the same ones.
pub const COLOR_CASES: [&str; 6] = [
    "p3_10_bit",
    "bt2020_12_bit",
    "adobe_16_bit",
    "prophoto_16_bit",
    "srgb_float",
    "p3_float",
];

/// The color of one of [`COLOR_CASES`], and how it is stored.
pub fn color_case(case: &str) -> (ColorSpace, Store) {
    match case {
        "p3_10_bit" => (ColorSpace::DISPLAY_P3, TEN),
        "bt2020_12_bit" => {
            let bt2020 = ColorSpace::new(Primaries::BT2020, TransferFunction::Bt709);
            (bt2020.unwrap(), TWELVE)
        }
        "adobe_16_bit" => (adobe_rgb(), SIXTEEN),
        "prophoto_16_bit" => (prophoto_rgb(), SIXTEEN),
        "srgb_float" => (ColorSpace::SRGB, Store::Float),
        "p3_float" => (ColorSpace::DISPLAY_P3, Store::Float),
        _ => panic!("no color case {case}"),
    }
}

/// The luma weights of one of [`COLOR_CASES`]. BT.709 and BT.2020 print theirs; the others
/// are the solution of `sum(weight * XYZ of primary) = XYZ of white`, computed with NumPy.
pub fn luma_weights(case: &str) -> [f64; 3] {
    match case {
        "p3_10_bit" | "p3_float" => [0.228974564070, 0.691738521837, 0.079286914094],
        "bt2020_12_bit" => [0.2627, 0.6780, 0.0593],
        "adobe_16_bit" => [0.297344975251, 0.627363566255, 0.075291458494],
        "prophoto_16_bit" => [0.288071128229, 0.711843217810, 0.000085653961],
        "srgb_float" => [0.2126, 0.7152, 0.0722],
        _ => panic!("no luma weights for {case}"),
    }
}

/// Two images of the same size, in 16-bit RGB.
#[derive(Debug, Clone)]
pub struct Rgb16Pair {
    pub size: (u32, u32),
    pub samples: [Vec<u16>; 2],
}

impl Rgb16Pair {
    pub fn fixture(directory: &str, case: &str) -> Self {
        let [a, b] = fixture(directory, case, "ppm").map(DynamicImage::into_rgb16);
        Self {
            size: a.dimensions(),
            samples: [a.into_raw(), b.into_raw()],
        }
    }

    /// RGB from a gray fixture: red is the plane, green the plane turned by 180 degrees,
    /// and blue the plane mirrored left to right.
    pub fn from_gray_fixture(directory: &str, case: &str) -> Self {
        let pair = fixture(directory, case, "pgm").map(DynamicImage::into_luma16);
        let size @ (width, height) = pair[0].dimensions();
        let samples = pair.map(|gray| {
            let at = |x, y| gray.get_pixel(x, y).0[0];
            (0..width * height)
                .map(|i| (i % width, i / width))
                .flat_map(|(x, y)| {
                    let (right, bottom) = (width - 1 - x, height - 1 - y);
                    [at(x, y), at(right, bottom), at(right, y)]
                })
                .collect()
        });
        Self { size, samples }
    }

    /// Scores the pair in `color`, stored as `store`.
    pub fn score(&self, metric: Metric, color: ColorSpace, store: Store) -> f64 {
        let (width, height) = self.size;
        let pair = self.samples.each_ref();
        match store {
            Store::Depth(depth) => {
                let step = (65_536.0 / (depth.max_value() + 1.0)) as u16;
                let [a, b] = pair.map(|samples| {
                    let samples = samples.iter().map(|&s| s / step).collect();
                    Image::<Rgb16>::new(width, height, samples, color)
                        .and_then(|image| image.with_bit_depth(depth))
                        .unwrap()
                });
                metric.score(&a, &b)
            }
            Store::Float => {
                let [a, b] = pair.map(|samples| {
                    let samples = samples.iter().map(|&s| store_float(s)).collect();
                    Image::<RgbF32>::new(width, height, samples, color).unwrap()
                });
                metric.score(&a, &b)
            }
        }
        .unwrap()
    }

    /// Scores the pair as one of [`COLOR_CASES`].
    pub fn score_color_case(&self, metric: Metric, case: &str) -> f64 {
        let (color, store) = color_case(case);
        self.score(metric, color, store)
    }

    /// The samples that [`score_color_case`](Self::score_color_case) scores, with full
    /// scale at 1, for references that are written in Rust.
    pub fn signal(&self, case: &str) -> [Vec<[f64; 3]>; 2] {
        let (_, store) = color_case(case);
        let signal = |&s: &u16| match store {
            Store::Depth(BitDepth::Ten) => f64::from(s >> 6) / 1023.0,
            Store::Depth(BitDepth::Twelve) => f64::from(s >> 4) / 4095.0,
            Store::Depth(_) => f64::from(s) / 65_535.0,
            Store::Float => f64::from(store_float(s)),
        };
        self.samples.each_ref().map(|samples| {
            samples
                .as_chunks()
                .0
                .iter()
                .map(|p| p.each_ref().map(signal))
                .collect()
        })
    }
}

fn store_float(sample: u16) -> f32 {
    f32::from(sample) / 65_535.0 * 1.25 - 0.125
}

// --- The C++ metrics --------------------------------------------------------

/// Whether Highway, the SIMD library of the C++ metrics, picks a target with fused
/// multiply-add on this CPU. Without it, their results round differently.
pub fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // Its AVX2 target needs these, and its smaller ones do not use FMA.
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("lzcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // NEON always has it. Nothing else was measured.
        cfg!(target_arch = "aarch64")
    }
}
