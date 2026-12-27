//! Shared fixtures for the black-box test suite.
//!
//! This module is included by the integration tests via `mod common;`. It
//! provides typed image builders, the [`Fixture`] trait (per-format
//! reference/distortion generation), the [`Metric`] trait (a uniform
//! description of an IQA metric), and [`run_property_suite`], which exercises
//! a `(format, metric)` pair against the rules every full-reference IQA metric
//! must obey.
//!
//! Because [`Image`] is generic over its pixel format, the property battery is
//! dispatched at compile time: `tests/properties.rs` instantiates
//! [`run_property_suite`] once per `(format, metric)` pair.

// Each test crate that includes this module uses a different subset of it.
#![allow(dead_code)]

use iqa::{BitDepth, ColorSpace, Error, PixelFormat, Primaries, TransferFunction};

pub use iqa::{
    Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32, Image, ImageView, Rgb8, Rgb16,
    RgbF32, Rgba8, Rgba16, RgbaF32,
};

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

// ---------------------------------------------------------------------------
// Sample-type helpers
// ---------------------------------------------------------------------------

/// Bridges the 8-bit "design domain" used by the fixtures to a concrete sample
/// type. 16-bit and floating-point fixtures are the 8-bit ones scaled by
/// `SCALE`, so a given fixture has the same *relative* content in any format.
trait ScaledSample: Copy + Into<f64> {
    /// Multiplier from an 8-bit value to this sample type's full range.
    const SCALE: f64;
    /// Largest representable value.
    const MAXV: f64;
    /// Converts an 8-bit-domain value into a full-range sample.
    fn from_8bit(value8: f64) -> Self;
    /// Rounds and clamps a full-range value into a sample.
    fn from_full(value: f64) -> Self;
}

impl ScaledSample for u8 {
    const SCALE: f64 = 1.0;
    const MAXV: f64 = 255.0;
    fn from_8bit(value8: f64) -> Self {
        Self::from_full(value8 * Self::SCALE)
    }
    fn from_full(value: f64) -> Self {
        value.round().clamp(0.0, Self::MAXV) as u8
    }
}

impl ScaledSample for u16 {
    const SCALE: f64 = 257.0;
    const MAXV: f64 = 65_535.0;
    fn from_8bit(value8: f64) -> Self {
        Self::from_full(value8 * Self::SCALE)
    }
    fn from_full(value: f64) -> Self {
        value.round().clamp(0.0, Self::MAXV) as u16
    }
}

impl ScaledSample for f32 {
    const SCALE: f64 = 1.0 / 255.0;
    const MAXV: f64 = 1.0;
    fn from_8bit(value8: f64) -> Self {
        Self::from_full(value8 * Self::SCALE)
    }
    fn from_full(value: f64) -> Self {
        value.clamp(0.0, Self::MAXV) as f32
    }
}

/// Builds a tightly packed, row-major sample buffer from a generator.
fn grid<S>(
    width: u32,
    height: u32,
    channels: usize,
    mut f: impl FnMut(u32, u32, usize) -> S,
) -> Vec<S> {
    let mut data = Vec::with_capacity(width as usize * height as usize * channels);
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                data.push(f(x, y, c));
            }
        }
    }
    data
}

// ---------------------------------------------------------------------------
// Typed image builders (for the metric-specific test files)
// ---------------------------------------------------------------------------

/// Builds an 8-bit sRGB image from a per-sample generator `f(x, y, c)`.
pub fn srgb8(width: u32, height: u32, f: impl FnMut(u32, u32, usize) -> u8) -> Image<Rgb8> {
    Image::srgb8(width, height, grid(width, height, 3, f)).unwrap()
}

/// Builds a 16-bit sRGB image from a per-sample generator `f(x, y, c)`.
pub fn srgb16(width: u32, height: u32, f: impl FnMut(u32, u32, usize) -> u16) -> Image<Rgb16> {
    Image::srgb16(width, height, grid(width, height, 3, f)).unwrap()
}

/// Builds an 8-bit grayscale image from a per-pixel generator `f(x, y)`.
pub fn gray8(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> u8) -> Image<Gray8> {
    Image::gray8(width, height, grid(width, height, 1, |x, y, _| f(x, y))).unwrap()
}

/// Builds a 16-bit grayscale image from a per-pixel generator `f(x, y)`.
pub fn gray16(width: u32, height: u32, mut f: impl FnMut(u32, u32) -> u16) -> Image<Gray16> {
    Image::gray16(width, height, grid(width, height, 1, |x, y, _| f(x, y))).unwrap()
}

/// Builds an 8-bit RGBA image from a per-sample generator `f(x, y, c)`.
pub fn rgba8(width: u32, height: u32, f: impl FnMut(u32, u32, usize) -> u8) -> Image<Rgba8> {
    Image::rgba8(width, height, grid(width, height, 4, f)).unwrap()
}

/// Builds a 16-bit RGBA image from a per-sample generator `f(x, y, c)`.
pub fn rgba16(width: u32, height: u32, f: impl FnMut(u32, u32, usize) -> u16) -> Image<Rgba16> {
    Image::rgba16(width, height, grid(width, height, 4, f)).unwrap()
}

// ---------------------------------------------------------------------------
// Deterministic content & distortion
// ---------------------------------------------------------------------------

/// `rgb` with an alpha channel that has transparent, partly transparent, and
/// opaque areas, moved right by `shift` pixels. `from_u8` widens 8-bit alpha.
pub fn with_alpha_pattern<T: Copy>(
    rgb: &[T],
    width: u32,
    shift: u32,
    from_u8: fn(u8) -> T,
) -> Vec<T> {
    let pixels = rgb.as_chunks().0.iter().zip(0..);
    pixels
        .flat_map(|(&[r, g, b], i): (&[T; 3], u32)| {
            let (x, y) = (i % width, i / width);
            let ramp = (x + 64 - shift) % 64 * 8 + y;
            let alpha = ramp.saturating_sub(96).min(255) as u8;
            [r, g, b, from_u8(alpha)]
        })
        .collect()
}

/// Deterministic, well-mixed hash of three integers.
fn hash3(x: u32, y: u32, c: u32) -> u32 {
    let mut h =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    h ^= h >> 13;
    h
}

/// Deterministic pseudo-random offset in `-1.0..=1.0` for one sample.
fn delta(x: u32, y: u32, c: usize) -> f64 {
    (hash3(x, y, c as u32) % 20_001) as f64 / 10_000.0 - 1.0
}

/// A structured 8-bit-domain color sample kept in `96..=159`, so even the
/// largest distortion the property suite applies never needs clamping.
fn gradient_8bit(x: u32, y: u32, c: usize) -> f64 {
    (96 + ((x * 2 + y * 3 + c as u32 * 13) % 64)) as f64
}

// ---------------------------------------------------------------------------
// Fixture: per-format reference content and distortion
// ---------------------------------------------------------------------------

/// Generates reference images and deterministic distortions for one pixel
/// format, so the property suite can be run generically over any format.
pub trait Fixture: PixelFormat + Sized {
    /// A structured, non-trivial reference image.
    fn base(width: u32, height: u32) -> Image<Self>;
    /// A uniform image whose color channels all hold `value8` (8-bit domain).
    fn solid(width: u32, height: u32, value8: f64) -> Image<Self>;
    /// Deterministically distorts `base`; the mean squared error grows with
    /// `amplitude` (an 8-bit-domain figure), so a larger amplitude is
    /// unambiguously a worse image. An alpha channel, if present, is untouched.
    fn distort(base: &Image<Self>, amplitude: f64) -> Image<Self>;
    /// A copy of `base` with *only* the alpha channel changed, or `None` for
    /// formats without alpha.
    fn alpha_variant(base: &Image<Self>) -> Option<Image<Self>>;
}

/// Whether channel `c` of format `F` is its alpha channel, which comes last.
fn is_alpha<F: PixelFormat>(c: usize) -> bool {
    F::CHANNELS.has_alpha() && c + 1 == F::CHANNELS.count()
}

/// Implements [`Fixture`] for one pixel format.
macro_rules! impl_fixture {
    ($fmt:ty, $ctor:ident, $sample:ty) => {
        impl Fixture for $fmt {
            fn base(width: u32, height: u32) -> Image<$fmt> {
                let ch = <$fmt as PixelFormat>::CHANNELS.count();
                let data = grid::<$sample>(width, height, ch, |x, y, c| {
                    if is_alpha::<$fmt>(c) {
                        <$sample as ScaledSample>::from_8bit(255.0)
                    } else {
                        <$sample as ScaledSample>::from_8bit(gradient_8bit(x, y, c))
                    }
                });
                Image::$ctor(width, height, data).unwrap()
            }

            fn solid(width: u32, height: u32, value8: f64) -> Image<$fmt> {
                let ch = <$fmt as PixelFormat>::CHANNELS.count();
                let data = grid::<$sample>(width, height, ch, |_, _, c| {
                    let v = if is_alpha::<$fmt>(c) { 255.0 } else { value8 };
                    <$sample as ScaledSample>::from_8bit(v)
                });
                Image::$ctor(width, height, data).unwrap()
            }

            fn distort(base: &Image<$fmt>, amplitude: f64) -> Image<$fmt> {
                let ch = <$fmt as PixelFormat>::CHANNELS.count();
                let w = base.width();
                let src = base.samples();
                let scale = <$sample as ScaledSample>::SCALE;
                let data = grid::<$sample>(base.width(), base.height(), ch, |x, y, c| {
                    let idx = (y as usize * w as usize + x as usize) * ch + c;
                    if is_alpha::<$fmt>(c) {
                        src[idx]
                    } else {
                        let orig: f64 = src[idx].into();
                        <$sample as ScaledSample>::from_full(
                            orig + amplitude * scale * delta(x, y, c),
                        )
                    }
                });
                Image::$ctor(base.width(), base.height(), data).unwrap()
            }

            fn alpha_variant(base: &Image<$fmt>) -> Option<Image<$fmt>> {
                let ch = <$fmt as PixelFormat>::CHANNELS.count();
                if !<$fmt as PixelFormat>::CHANNELS.has_alpha() {
                    return None;
                }
                let w = base.width();
                let src = base.samples();
                let data = grid::<$sample>(base.width(), base.height(), ch, |x, y, c| {
                    let idx = (y as usize * w as usize + x as usize) * ch + c;
                    if is_alpha::<$fmt>(c) {
                        <$sample as ScaledSample>::from_8bit(((x * 7 + y) % 256) as f64)
                    } else {
                        src[idx]
                    }
                });
                Some(Image::$ctor(base.width(), base.height(), data).unwrap())
            }
        }
    };
}

impl_fixture!(Rgb8, srgb8, u8);
impl_fixture!(Rgb16, srgb16, u16);
impl_fixture!(RgbF32, srgb_f32, f32);
impl_fixture!(Gray8, gray8, u8);
impl_fixture!(Gray16, gray16, u16);
impl_fixture!(GrayF32, gray_f32, f32);
impl_fixture!(GrayAlpha8, gray_alpha8, u8);
impl_fixture!(GrayAlpha16, gray_alpha16, u16);
impl_fixture!(GrayAlphaF32, gray_alpha_f32, f32);
impl_fixture!(Rgba8, rgba8, u8);
impl_fixture!(Rgba16, rgba16, u16);
impl_fixture!(RgbaF32, rgba_f32, f32);

// ---------------------------------------------------------------------------
// Metric description
// ---------------------------------------------------------------------------

/// A uniform, compile-time description of an IQA metric specialized to a
/// pixel format `F`. Implementors are zero-sized tokens ([`PsnrRgbAvg`], ...).
pub trait Metric<F: PixelFormat> {
    /// Human-readable name, used in assertion messages.
    const NAME: &'static str;
    /// Name the metric gives itself in [`Error::UnsupportedColor`].
    const ERROR_NAME: &'static str;
    /// Score returned for two pixel-identical images.
    const IDENTITY_SCORE: f64;
    /// Whether a numerically higher score means better quality.
    const HIGHER_IS_BETTER: bool;
    /// Whether `compute(a, b) == compute(b, a)` for all inputs.
    const SYMMETRIC: bool;
    /// Smallest width/height the metric accepts.
    const MIN_DIM: u32;
    /// Whether a change of the alpha channel alone leaves the score perfect.
    const IGNORES_ALPHA: bool = true;
    /// The color the images of the property suite declare, which the metric must
    /// support.
    fn color() -> ColorSpace {
        ColorSpace::SRGB
    }
    /// Whether the metric scores images in `color`, rather than refusing them.
    fn supports(color: ColorSpace) -> bool;
    /// Runs the metric on borrowed images.
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64>;
    /// Runs the metric on owned images.
    fn compute(reference: &Image<F>, distorted: &Image<F>) -> iqa::Result<f64> {
        Self::compute_views(reference.into(), distorted.into())
    }
}

/// Whether `color` has the primaries the `Luma709` modes require.
fn is_709(color: ColorSpace) -> bool {
    color.primaries() == Primaries::BT709
}

/// Whether `color` is neither PQ nor HLG.
fn is_sdr(color: ColorSpace) -> bool {
    !matches!(
        color.transfer(),
        TransferFunction::Pq | TransferFunction::Hlg
    )
}

/// Whether the samples of `color` are SDR and gamma-encoded, as the tables of
/// PSNR-HVS-M assume.
fn is_gamma_encoded_sdr(color: ColorSpace) -> bool {
    is_sdr(color)
        && !matches!(
            color.transfer(),
            TransferFunction::Linear | TransferFunction::Gamma(1.0)
        )
}

/// PSNR in channel-pooled (`RgbAveraged`) mode.
#[cfg(feature = "psnr")]
pub struct PsnrRgbAvg;

#[cfg(feature = "psnr")]
impl<F: PixelFormat> Metric<F> for PsnrRgbAvg {
    const NAME: &'static str = "psnr (rgb-averaged)";
    const ERROR_NAME: &'static str = "PSNR";
    const IDENTITY_SCORE: f64 = f64::INFINITY;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 1;
    fn supports(_: ColorSpace) -> bool {
        true
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::psnr(
            reference,
            distorted,
            iqa::PsnrOptions::new().with_mode(iqa::PsnrMode::RgbAveraged),
        )
    }
}

/// PSNR in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "psnr")]
pub struct PsnrLuma;

#[cfg(feature = "psnr")]
impl<F: PixelFormat> Metric<F> for PsnrLuma {
    const NAME: &'static str = "psnr (luma709)";
    const ERROR_NAME: &'static str = "PSNR";
    const IDENTITY_SCORE: f64 = f64::INFINITY;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 1;
    fn supports(color: ColorSpace) -> bool {
        is_709(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::psnr(
            reference,
            distorted,
            iqa::PsnrOptions::new().with_mode(iqa::PsnrMode::Luma709),
        )
    }
}

/// SSIM in channel-averaged (`RgbAveraged`) mode.
#[cfg(feature = "ssim")]
pub struct SsimRgbAvg;

#[cfg(feature = "ssim")]
impl<F: PixelFormat> Metric<F> for SsimRgbAvg {
    const NAME: &'static str = "ssim (rgb-averaged)";
    const ERROR_NAME: &'static str = "SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(_: ColorSpace) -> bool {
        true
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::ssim(
            reference,
            distorted,
            iqa::SsimOptions::new().with_mode(iqa::SsimMode::RgbAveraged),
        )
    }
}

/// SSIM in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "ssim")]
pub struct SsimLuma;

#[cfg(feature = "ssim")]
impl<F: PixelFormat> Metric<F> for SsimLuma {
    const NAME: &'static str = "ssim (luma709)";
    const ERROR_NAME: &'static str = "SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(color: ColorSpace) -> bool {
        is_709(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::ssim(
            reference,
            distorted,
            iqa::SsimOptions::new().with_mode(iqa::SsimMode::Luma709),
        )
    }
}

/// DSSIM in channel-averaged (`RgbAveraged`) mode.
#[cfg(feature = "dssim")]
pub struct DssimRgbAvg;

#[cfg(feature = "dssim")]
impl<F: PixelFormat> Metric<F> for DssimRgbAvg {
    const NAME: &'static str = "dssim (rgb-averaged)";
    const ERROR_NAME: &'static str = "DSSIM";
    // DSSIM = (1 - SSIM)/2: a perfect match is 0.0, and lower is better.
    const IDENTITY_SCORE: f64 = 0.0;
    const HIGHER_IS_BETTER: bool = false;
    // DSSIM is a pure transform of SSIM, which is bit-exactly symmetric.
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(_: ColorSpace) -> bool {
        true
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::dssim(
            reference,
            distorted,
            iqa::DssimOptions::new().with_mode(iqa::SsimMode::RgbAveraged),
        )
    }
}

/// DSSIM in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "dssim")]
pub struct DssimLuma;

#[cfg(feature = "dssim")]
impl<F: PixelFormat> Metric<F> for DssimLuma {
    const NAME: &'static str = "dssim (luma709)";
    const ERROR_NAME: &'static str = "DSSIM";
    const IDENTITY_SCORE: f64 = 0.0;
    const HIGHER_IS_BETTER: bool = false;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(color: ColorSpace) -> bool {
        is_709(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::dssim(
            reference,
            distorted,
            iqa::DssimOptions::new().with_mode(iqa::SsimMode::Luma709),
        )
    }
}

/// MS-SSIM in channel-averaged (`RgbAveraged`) mode.
#[cfg(feature = "ms-ssim")]
pub struct MsssimRgbAvg;

#[cfg(feature = "ms-ssim")]
impl<F: PixelFormat> Metric<F> for MsssimRgbAvg {
    const NAME: &'static str = "ms-ssim (rgb-averaged)";
    const ERROR_NAME: &'static str = "MS-SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    // A weighted product of bit-exactly symmetric per-scale SSIM terms.
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(_: ColorSpace) -> bool {
        true
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::msssim(
            reference,
            distorted,
            iqa::MsssimOptions::new().with_mode(iqa::SsimMode::RgbAveraged),
        )
    }
}

/// PSNR-HVS-M in channel-pooled (`RgbAveraged`) mode.
#[cfg(feature = "psnr-hvs-m")]
pub struct PsnrHvsMRgbAvg;

#[cfg(feature = "psnr-hvs-m")]
impl<F: PixelFormat> Metric<F> for PsnrHvsMRgbAvg {
    const NAME: &'static str = "psnr-hvs-m (rgb-averaged)";
    const ERROR_NAME: &'static str = "PSNR-HVS-M";
    const IDENTITY_SCORE: f64 = f64::INFINITY;
    const HIGHER_IS_BETTER: bool = true;
    // The masking threshold is max(reference, distorted), so it is symmetric.
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 8;
    fn supports(color: ColorSpace) -> bool {
        is_gamma_encoded_sdr(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::psnr_hvs_m(
            reference,
            distorted,
            iqa::PsnrHvsOptions::new().with_mode(iqa::PsnrHvsMode::RgbAveraged),
        )
    }
}

/// MS-SSIM in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "ms-ssim")]
pub struct MsssimLuma;

#[cfg(feature = "ms-ssim")]
impl<F: PixelFormat> Metric<F> for MsssimLuma {
    const NAME: &'static str = "ms-ssim (luma709)";
    const ERROR_NAME: &'static str = "MS-SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 11;
    fn supports(color: ColorSpace) -> bool {
        is_709(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::msssim(
            reference,
            distorted,
            iqa::MsssimOptions::new().with_mode(iqa::SsimMode::Luma709),
        )
    }
}

/// IW-SSIM in channel-averaged (`RgbAveraged`) mode.
#[cfg(feature = "iw-ssim")]
pub struct IwssimRgbAvg;

#[cfg(feature = "iw-ssim")]
impl<F: PixelFormat> Metric<F> for IwssimRgbAvg {
    const NAME: &'static str = "iw-ssim (rgb-averaged)";
    const ERROR_NAME: &'static str = "IW-SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    // IW-SSIM's pooling weights come from a model of the *reference*, so swapping
    // the arguments can change the score: it is deliberately asymmetric.
    const SYMMETRIC: bool = false;
    const MIN_DIM: u32 = 11;
    fn supports(_: ColorSpace) -> bool {
        true
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::iwssim(
            reference,
            distorted,
            iqa::IwssimOptions::new().with_mode(iqa::SsimMode::RgbAveraged),
        )
    }
}

/// IW-SSIM in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "iw-ssim")]
pub struct IwssimLuma;

#[cfg(feature = "iw-ssim")]
impl<F: PixelFormat> Metric<F> for IwssimLuma {
    const NAME: &'static str = "iw-ssim (luma709)";
    const ERROR_NAME: &'static str = "IW-SSIM";
    const IDENTITY_SCORE: f64 = 1.0;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = false;
    const MIN_DIM: u32 = 11;
    fn supports(color: ColorSpace) -> bool {
        is_709(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::iwssim(
            reference,
            distorted,
            iqa::IwssimOptions::new().with_mode(iqa::SsimMode::Luma709),
        )
    }
}

/// PSNR-HVS-M in Rec.709 luma (`Luma709`) mode.
#[cfg(feature = "psnr-hvs-m")]
pub struct PsnrHvsMLuma;

#[cfg(feature = "psnr-hvs-m")]
impl<F: PixelFormat> Metric<F> for PsnrHvsMLuma {
    const NAME: &'static str = "psnr-hvs-m (luma709)";
    const ERROR_NAME: &'static str = "PSNR-HVS-M";
    const IDENTITY_SCORE: f64 = f64::INFINITY;
    const HIGHER_IS_BETTER: bool = true;
    const SYMMETRIC: bool = true;
    const MIN_DIM: u32 = 8;
    fn supports(color: ColorSpace) -> bool {
        is_709(color) && is_gamma_encoded_sdr(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::psnr_hvs_m(
            reference,
            distorted,
            iqa::PsnrHvsOptions::new().with_mode(iqa::PsnrHvsMode::Luma709),
        )
    }
}

/// Defines a metric in its `Luma` mode, which differs from the `Luma709` one,
/// `$base`, only in the color it accepts.
macro_rules! declared_luma {
    ($feature:literal, $token:ident, $base:ident, $name:literal, $supports:expr, $run:expr) => {
        #[doc = concat!("The metric of [`", stringify!($base), "`], in its `Luma` mode.")]
        #[cfg(feature = $feature)]
        pub struct $token;

        #[cfg(feature = $feature)]
        impl<F: PixelFormat> Metric<F> for $token {
            const NAME: &'static str = $name;
            const ERROR_NAME: &'static str = <$base as Metric<F>>::ERROR_NAME;
            const IDENTITY_SCORE: f64 = <$base as Metric<F>>::IDENTITY_SCORE;
            const HIGHER_IS_BETTER: bool = <$base as Metric<F>>::HIGHER_IS_BETTER;
            const SYMMETRIC: bool = <$base as Metric<F>>::SYMMETRIC;
            const MIN_DIM: u32 = <$base as Metric<F>>::MIN_DIM;
            fn supports(color: ColorSpace) -> bool {
                $supports(color)
            }
            fn compute_views(
                reference: ImageView<'_, F>,
                distorted: ImageView<'_, F>,
            ) -> iqa::Result<f64> {
                $run(reference, distorted)
            }
        }
    };
}

declared_luma!(
    "psnr",
    PsnrDeclaredLuma,
    PsnrLuma,
    "psnr (luma)",
    |_| true,
    |r, d| { iqa::psnr(r, d, iqa::PsnrOptions::new().with_mode(iqa::PsnrMode::Luma)) }
);
declared_luma!(
    "ssim",
    SsimDeclaredLuma,
    SsimLuma,
    "ssim (luma)",
    |_| true,
    |r, d| { iqa::ssim(r, d, iqa::SsimOptions::new().with_mode(iqa::SsimMode::Luma)) }
);
declared_luma!(
    "dssim",
    DssimDeclaredLuma,
    DssimLuma,
    "dssim (luma)",
    |_| true,
    |r, d| {
        iqa::dssim(
            r,
            d,
            iqa::DssimOptions::new().with_mode(iqa::SsimMode::Luma),
        )
    }
);
declared_luma!(
    "ms-ssim",
    MsssimDeclaredLuma,
    MsssimLuma,
    "ms-ssim (luma)",
    |_| true,
    |r, d| {
        iqa::msssim(
            r,
            d,
            iqa::MsssimOptions::new().with_mode(iqa::SsimMode::Luma),
        )
    }
);
declared_luma!(
    "iw-ssim",
    IwssimDeclaredLuma,
    IwssimLuma,
    "iw-ssim (luma)",
    |_| true,
    |r, d| {
        iqa::iwssim(
            r,
            d,
            iqa::IwssimOptions::new().with_mode(iqa::SsimMode::Luma),
        )
    }
);
declared_luma!(
    "psnr-hvs-m",
    PsnrHvsMDeclaredLuma,
    PsnrHvsMLuma,
    "psnr-hvs-m (luma)",
    is_gamma_encoded_sdr,
    |r, d| iqa::psnr_hvs_m(
        r,
        d,
        iqa::PsnrHvsOptions::new().with_mode(iqa::PsnrHvsMode::Luma)
    )
);

/// CIEDE2000 (mean ΔE₀₀).
#[cfg(feature = "ciede2000")]
pub struct Ciede2000;

#[cfg(feature = "ciede2000")]
impl<F: PixelFormat> Metric<F> for Ciede2000 {
    const NAME: &'static str = "ciede2000";
    const ERROR_NAME: &'static str = "CIEDE2000";
    // A perfect match is color difference zero, and lower is better.
    const IDENTITY_SCORE: f64 = 0.0;
    const HIGHER_IS_BETTER: bool = false;
    // ΔE₀₀ is symmetric, and the per-pixel formula is built to be bit-exactly so.
    const SYMMETRIC: bool = true;
    // A per-pixel metric with no windowing: it works at any size.
    const MIN_DIM: u32 = 1;
    fn supports(color: ColorSpace) -> bool {
        is_sdr(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::ciede2000(reference, distorted, iqa::Ciede2000Options::default())
    }
}

/// Defines ΔE ITP for images in one color, because it needs one of known luminance.
macro_rules! delta_e_itp {
    ($token:ident, $name:literal, $color:expr) => {
        #[doc = concat!("Mean ", $name, ".")]
        #[cfg(feature = "delta-e-itp")]
        pub struct $token;

        #[cfg(feature = "delta-e-itp")]
        impl<F: PixelFormat> Metric<F> for $token {
            const NAME: &'static str = $name;
            const ERROR_NAME: &'static str = "ΔE ITP";
            // A perfect match is color difference zero, and lower is better.
            const IDENTITY_SCORE: f64 = 0.0;
            const HIGHER_IS_BETTER: bool = false;
            // The differences of I, T, and P are squared.
            const SYMMETRIC: bool = true;
            // A per-pixel metric with no windowing: it works at any size.
            const MIN_DIM: u32 = 1;
            fn color() -> ColorSpace {
                $color
            }
            fn supports(color: ColorSpace) -> bool {
                color.peak_luminance().is_some()
            }
            fn compute_views(
                reference: ImageView<'_, F>,
                distorted: ImageView<'_, F>,
            ) -> iqa::Result<f64> {
                iqa::delta_e_itp(reference, distorted, iqa::DeltaEItpOptions::default())
            }
        }
    };
}

/// `color`, with a full-scale sample at `luminance` cd/m².
pub fn lit(color: ColorSpace, luminance: f32) -> ColorSpace {
    color.with_peak_luminance(luminance).unwrap()
}

delta_e_itp!(
    DeltaEItpSdr,
    "delta-e-itp (sdr)",
    lit(ColorSpace::SRGB, 100.0)
);
delta_e_itp!(DeltaEItpPq, "delta-e-itp (pq)", ColorSpace::BT2100_PQ);
delta_e_itp!(
    DeltaEItpHlg,
    "delta-e-itp (hlg)",
    lit(ColorSpace::BT2100_HLG, 1000.0)
);

/// Defines a PU21 metric for images in one color, because it needs one of known
/// luminance.
macro_rules! pu21 {
    ($token:ident, $name:literal, $error:literal, $identity:expr, $color:expr, $run:expr) => {
        #[doc = concat!($name, ".")]
        #[cfg(feature = "pu21")]
        pub struct $token;

        #[cfg(feature = "pu21")]
        impl<F: PixelFormat> Metric<F> for $token {
            const NAME: &'static str = $name;
            const ERROR_NAME: &'static str = $error;
            const IDENTITY_SCORE: f64 = $identity;
            const HIGHER_IS_BETTER: bool = true;
            const SYMMETRIC: bool = true;
            // SSIM places its window on every pixel and repeats those at the edges.
            const MIN_DIM: u32 = 1;
            fn color() -> ColorSpace {
                $color
            }
            fn supports(color: ColorSpace) -> bool {
                color.peak_luminance().is_some()
            }
            fn compute_views(
                reference: ImageView<'_, F>,
                distorted: ImageView<'_, F>,
            ) -> iqa::Result<f64> {
                $run(reference, distorted)
            }
        }
    };
}

pu21!(
    Pu21PsnrRgbSdr,
    "pu21-psnr (rgb-averaged, sdr)",
    "PU21-PSNR",
    f64::INFINITY,
    lit(ColorSpace::SRGB, 100.0),
    |r, d| iqa::pu21_psnr(r, d, iqa::Pu21PsnrOptions::default())
);
pu21!(
    Pu21PsnrRgbPq,
    "pu21-psnr (rgb-averaged, pq)",
    "PU21-PSNR",
    f64::INFINITY,
    ColorSpace::BT2100_PQ,
    |r, d| iqa::pu21_psnr(r, d, iqa::Pu21PsnrOptions::default())
);
pu21!(
    Pu21PsnrLuminanceHlg,
    "pu21-psnr (luminance, hlg)",
    "PU21-PSNR",
    f64::INFINITY,
    lit(ColorSpace::BT2100_HLG, 1000.0),
    |r, d| {
        let options = iqa::Pu21PsnrOptions::new().with_mode(iqa::Pu21PsnrMode::Luminance);
        iqa::pu21_psnr(r, d, options)
    }
);
pu21!(
    Pu21SsimSdr,
    "pu21-ssim (sdr)",
    "PU21-SSIM",
    1.0,
    lit(ColorSpace::SRGB, 100.0),
    |r, d| iqa::pu21_ssim(r, d, iqa::Pu21SsimOptions::default())
);
pu21!(
    Pu21SsimPq,
    "pu21-ssim (pq)",
    "PU21-SSIM",
    1.0,
    ColorSpace::BT2100_PQ,
    |r, d| iqa::pu21_ssim(r, d, iqa::Pu21SsimOptions::default())
);
pu21!(
    Pu21SsimHlg,
    "pu21-ssim (hlg)",
    "PU21-SSIM",
    1.0,
    lit(ColorSpace::BT2100_HLG, 1000.0),
    |r, d| iqa::pu21_ssim(r, d, iqa::Pu21SsimOptions::default())
);

/// Defines CVVDP on one display, which decides the color of the images.
macro_rules! cvvdp {
    ($token:ident, $name:literal, $display:ident, $color:expr) => {
        #[doc = concat!($name, ".")]
        #[cfg(feature = "cvvdp")]
        pub struct $token;

        #[cfg(feature = "cvvdp")]
        impl<F: PixelFormat> Metric<F> for $token {
            const NAME: &'static str = $name;
            const ERROR_NAME: &'static str = "CVVDP";
            const IDENTITY_SCORE: f64 = 10.0;
            const HIGHER_IS_BETTER: bool = true;
            // The sensitivity to a contrast is that at the luminance of the reference.
            const SYMMETRIC: bool = false;
            const MIN_DIM: u32 = 2;
            fn color() -> ColorSpace {
                $color
            }
            fn supports(color: ColorSpace) -> bool {
                let display = iqa::CvvdpDisplay::$display;
                let shown = display.color_space();
                let same =
                    (color.primaries(), color.transfer()) == (shown.primaries(), shown.transfer());
                same && match (color.transfer(), color.peak_luminance()) {
                    (TransferFunction::Pq, _) => true,
                    (TransferFunction::Linear, peak) => peak.is_some(),
                    (_, peak) => peak.is_none_or(|v| f64::from(v) == display.peak_luminance()),
                }
            }
            fn compute_views(
                reference: ImageView<'_, F>,
                distorted: ImageView<'_, F>,
            ) -> iqa::Result<f64> {
                let options = iqa::CvvdpOptions::new(iqa::CvvdpDisplay::$display);
                iqa::cvvdp(reference, distorted, options)
            }
        }
    };
}

cvvdp!(CvvdpSdr, "cvvdp (sdr)", STANDARD_4K, ColorSpace::SRGB);
cvvdp!(
    CvvdpPq,
    "cvvdp (pq)",
    STANDARD_HDR_PQ,
    ColorSpace::BT2100_PQ
);
cvvdp!(
    CvvdpHlg,
    "cvvdp (hlg)",
    STANDARD_HDR_HLG,
    ColorSpace::BT2100_HLG
);
cvvdp!(
    CvvdpLinear,
    "cvvdp (linear)",
    STANDARD_HDR_LINEAR,
    lit(
        ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap(),
        1000.0
    )
);

/// SSIMULACRA2.
#[cfg(feature = "ssimulacra2")]
pub struct Ssim2;

#[cfg(feature = "ssimulacra2")]
impl<F: PixelFormat> Metric<F> for Ssim2 {
    const NAME: &'static str = "ssimulacra2";
    const ERROR_NAME: &'static str = "SSIMULACRA2";
    const IDENTITY_SCORE: f64 = 100.0;
    const HIGHER_IS_BETTER: bool = true;
    // SSIMULACRA2 is deliberately asymmetric in reference vs distorted.
    const SYMMETRIC: bool = false;
    const MIN_DIM: u32 = 8;
    const IGNORES_ALPHA: bool = false;
    fn supports(color: ColorSpace) -> bool {
        is_sdr(color)
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::ssimulacra2(reference, distorted)
    }
}

/// Butteraugli (default options: 3-norm pooling).
#[cfg(feature = "butteraugli")]
pub struct Butteraugli;

#[cfg(feature = "butteraugli")]
impl<F: PixelFormat> Metric<F> for Butteraugli {
    const NAME: &'static str = "butteraugli";
    const ERROR_NAME: &'static str = "Butteraugli";
    // A perfect match is distance zero, and lower is better.
    const IDENTITY_SCORE: f64 = 0.0;
    const HIGHER_IS_BETTER: bool = false;
    // Butteraugli's masking is computed from the reference, so it is asymmetric.
    const SYMMETRIC: bool = false;
    const MIN_DIM: u32 = 8;
    const IGNORES_ALPHA: bool = false;
    fn supports(color: ColorSpace) -> bool {
        // How HLG looks depends on the display.
        color.transfer() != TransferFunction::Hlg || color.peak_luminance().is_some()
    }
    fn compute_views(reference: ImageView<'_, F>, distorted: ImageView<'_, F>) -> iqa::Result<f64> {
        iqa::butteraugli(reference, distorted, iqa::ButteraugliOptions::default())
    }
}

// ---------------------------------------------------------------------------
// Score comparison helpers
// ---------------------------------------------------------------------------

/// Whether `score` is a metric's perfect score (within float tolerance).
pub fn matches_identity(identity: f64, score: f64) -> bool {
    if identity.is_infinite() {
        score.is_infinite() && score.is_sign_positive() == identity.is_sign_positive()
    } else {
        (score - identity).abs() <= 1e-9
    }
}

/// Whether score `a` represents strictly better quality than score `b`.
pub fn strictly_better(higher_is_better: bool, a: f64, b: f64) -> bool {
    if higher_is_better { a > b } else { a < b }
}

/// Whether score `a` is *not* strictly better than `b` (worse or equal).
pub fn not_better(higher_is_better: bool, a: f64, b: f64) -> bool {
    !strictly_better(higher_is_better, a, b)
}

/// Short type name of a format, for assertion messages.
fn fmt_name<F: 'static>() -> &'static str {
    std::any::type_name::<F>()
}

// ---------------------------------------------------------------------------
// The universal property battery
// ---------------------------------------------------------------------------

/// Two fixtures in [`Metric::color`]: the gradient, and it distorted by `amplitude`.
fn fixture_pair<F: Fixture, M: Metric<F>>(size: u32, amplitude: f64) -> [Image<F>; 2] {
    let base = F::base(size, size);
    [&base, &F::distort(&base, amplitude)].map(|img| declared_as(img, M::color()))
}

/// Runs every universal full-reference property for metric `M` on format `F`.
///
/// `tests/properties.rs` calls this once per `(format, metric)` pair.
pub fn run_property_suite<F, M>()
where
    F: Fixture,
    M: Metric<F>,
{
    check_identity::<F, M>();
    check_determinism::<F, M>();
    check_dimension_mismatch::<F, M>();
    check_min_dimension::<F, M>();
    check_color_mismatch::<F, M>();
    check_unsupported_color::<F, M>();
    check_borrowed_views::<F, M>();
    check_monotonicity::<F, M>();
    check_finite_and_bounded::<F, M>();
    check_alpha::<F, M>();
    if M::SYMMETRIC {
        check_symmetry::<F, M>();
    }
}

/// Identical inputs must score the metric's perfect score.
fn check_identity<F: Fixture, M: Metric<F>>() {
    for (label, img) in [
        ("gradient", F::base(24, 24)),
        ("solid", F::solid(24, 24, 128.0)),
    ] {
        let img = declared_as(&img, M::color());
        let score = M::compute(&img, &img).unwrap_or_else(|e| {
            panic!(
                "{} [{}/{label}]: identical image errored: {e}",
                M::NAME,
                fmt_name::<F>()
            )
        });
        assert!(
            matches_identity(M::IDENTITY_SCORE, score),
            "{} [{}/{label}]: identical inputs scored {score}, expected {}",
            M::NAME,
            fmt_name::<F>(),
            M::IDENTITY_SCORE,
        );
    }
}

/// Repeated computation on the same inputs must be bit-identical.
fn check_determinism<F: Fixture, M: Metric<F>>() {
    let [reference, distorted] = fixture_pair::<F, M>(32, 20.0);
    let first = M::compute(&reference, &distorted).unwrap();
    let second = M::compute(&reference, &distorted).unwrap();
    assert_eq!(
        first.to_bits(),
        second.to_bits(),
        "{} [{}]: nondeterministic: {first} then {second}",
        M::NAME,
        fmt_name::<F>(),
    );
}

/// Images of different dimensions must be rejected.
fn check_dimension_mismatch<F: Fixture, M: Metric<F>>() {
    let a = F::base(32, 32);
    let b = F::base(32, 24);
    assert!(
        matches!(M::compute(&a, &b), Err(Error::DimensionMismatch { .. })),
        "{} [{}]: 32x32 vs 32x24 should fail with DimensionMismatch",
        M::NAME,
        fmt_name::<F>(),
    );
}

/// Images below the metric's minimum dimension must be rejected.
fn check_min_dimension<F: Fixture, M: Metric<F>>() {
    if M::MIN_DIM <= 1 {
        return;
    }
    let d = M::MIN_DIM - 1;
    let tiny = F::base(d, d);
    assert!(
        M::compute(&tiny, &tiny).is_err(),
        "{} [{}]: accepted a {d}x{d} image below the {min}x{min} minimum",
        M::NAME,
        fmt_name::<F>(),
        min = M::MIN_DIM,
    );
}

/// The samples of `img`, declared to be in another color space.
pub fn declared_as<F: PixelFormat>(img: &Image<F>, color: ColorSpace) -> Image<F> {
    Image::new(img.width(), img.height(), img.samples().to_vec(), color).unwrap()
}

/// Images that declare different colors must be rejected, even when only the
/// luminance differs.
fn check_color_mismatch<F: Fixture, M: Metric<F>>() {
    let base = declared_as(&F::base(24, 24), M::color());
    let p3 = ColorSpace::new(Primaries::DISPLAY_P3, M::color().transfer()).unwrap();
    let mut others = vec![p3];
    // PQ fixes its luminance.
    others.extend(M::color().with_peak_luminance(80.0));
    for color in others {
        let other = declared_as(&base, color);
        for (a, b) in [(&base, &other), (&other, &base)] {
            let result = M::compute(a, b);
            assert!(
                matches!(result, Err(Error::ColorMismatch { .. })),
                "{} [{}]: another color, {color:?}, should fail with ColorMismatch, got {result:?}",
                M::NAME,
                fmt_name::<F>(),
            );
        }
    }
}

/// Every color must be either scored or refused with an error that names the
/// metric, as [`Metric::supports`] says.
fn check_unsupported_color<F: Fixture, M: Metric<F>>() {
    let base = F::base(24, 24);
    let distorted = F::distort(&base, 20.0);
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    for color in [
        ColorSpace::SRGB,
        ColorSpace::SRGB.with_peak_luminance(80.0).unwrap(),
        ColorSpace::DISPLAY_P3,
        ColorSpace::BT2100_PQ,
        ColorSpace::BT2100_HLG,
        ColorSpace::BT2100_HLG.with_peak_luminance(1000.0).unwrap(),
        adobe_rgb(),
        prophoto_rgb(),
        new(Primaries::BT2020, TransferFunction::Bt709),
        new(Primaries::BT709, TransferFunction::Bt709),
        new(Primaries::BT709, TransferFunction::Gamma(2.2)),
        new(Primaries::BT709, TransferFunction::Gamma(1.0)),
        new(Primaries::BT709, TransferFunction::Linear),
        new(Primaries::BT709, TransferFunction::Pq),
        new(Primaries::BT709, TransferFunction::Hlg),
    ] {
        let result = M::compute(&declared_as(&base, color), &declared_as(&distorted, color));
        let as_expected = match &result {
            Ok(score) => {
                M::supports(color)
                    && strictly_better(M::HIGHER_IS_BETTER, M::IDENTITY_SCORE, *score)
            }
            Err(Error::UnsupportedColor { metric, .. }) => {
                !M::supports(color) && *metric == M::ERROR_NAME
            }
            Err(_) => false,
        };
        assert!(
            as_expected,
            "{} [{}]: {color:?} (supported: {}) gave {result:?}",
            M::NAME,
            fmt_name::<F>(),
            M::supports(color),
        );
    }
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

// ---------------------------------------------------------------------------
// Color cases, shared by the reference tests
// ---------------------------------------------------------------------------

/// How a color case stores the 16-bit samples of its fixture.
#[derive(Debug, Clone, Copy)]
pub enum Store {
    /// The top bits, as `u16` of this depth.
    Depth(BitDepth),
    /// `sample / 65535 * 1.25 - 0.125` as `f32`, so some leave 0 to 1.
    Float,
}

/// `(case, color, storage)`: every depth and several primaries, each scored from
/// the same 16-bit fixture. `COLOR_CASES` in the `scripts/gen-*-goldens.py`
/// generators lists the same ones.
pub fn color_cases() -> Vec<(&'static str, ColorSpace, Store)> {
    let bt2020 = ColorSpace::new(Primaries::BT2020, TransferFunction::Bt709).unwrap();
    vec![
        (
            "p3_10_bit",
            ColorSpace::DISPLAY_P3,
            Store::Depth(BitDepth::Ten),
        ),
        ("bt2020_12_bit", bt2020, Store::Depth(BitDepth::Twelve)),
        ("adobe_16_bit", adobe_rgb(), Store::Depth(BitDepth::Sixteen)),
        (
            "prophoto_16_bit",
            prophoto_rgb(),
            Store::Depth(BitDepth::Sixteen),
        ),
        ("srgb_float", ColorSpace::SRGB, Store::Float),
        ("p3_float", ColorSpace::DISPLAY_P3, Store::Float),
    ]
}

/// Scores a pair of 16-bit RGB sample buffers as one color case, on a metric
/// that is given as one closure for each sample type.
pub fn score_color_case(
    (width, height): (u32, u32),
    pair: [&[u16]; 2],
    (color, store): (ColorSpace, Store),
    integer: impl Fn(&Image<Rgb16>, &Image<Rgb16>) -> iqa::Result<f64>,
    float: impl Fn(&Image<RgbF32>, &Image<RgbF32>) -> iqa::Result<f64>,
) -> f64 {
    match store {
        Store::Depth(depth) => {
            let step = ((65_536.0 / (depth.max_value() + 1.0)) as u16).max(1);
            let [a, b] = pair.map(|samples| {
                let samples = samples.iter().map(|&s| s / step).collect();
                Image::<Rgb16>::new(width, height, samples, color)
                    .and_then(|image| image.with_bit_depth(depth))
                    .unwrap()
            });
            integer(&a, &b)
        }
        Store::Float => {
            let [a, b] = pair.map(|samples| {
                let float = |&s| f32::from(s) / 65_535.0 * 1.25 - 0.125;
                let samples = samples.iter().map(float).collect();
                Image::<RgbF32>::new(width, height, samples, color).unwrap()
            });
            float(&a, &b)
        }
    }
    .unwrap()
}

/// The luma weights of each of [`color_cases`], for the metrics whose reference is
/// written in Rust. BT.709 and BT.2020 print theirs; the others are the solution of
/// `sum(weight * XYZ of primary) = XYZ of white`, computed with NumPy.
pub fn color_case_weights(case: &str) -> [f64; 3] {
    match case {
        "p3_10_bit" | "p3_float" => [0.228974564070, 0.691738521837, 0.079286914094],
        "bt2020_12_bit" => [0.2627, 0.6780, 0.0593],
        "adobe_16_bit" => [0.297344975251, 0.627363566255, 0.075291458494],
        "prophoto_16_bit" => [0.288071128229, 0.711843217810, 0.000085653961],
        "srgb_float" => [0.2126, 0.7152, 0.0722],
        _ => panic!("no luma weights for {case}"),
    }
}

/// What [`score_color_case`] makes of `samples`, with full scale at `1.0`.
pub fn color_case_signal(samples: &[u16], store: Store) -> Vec<f64> {
    let signal = |&s: &u16| match store {
        Store::Depth(BitDepth::Ten) => f64::from(s >> 6) / 1023.0,
        Store::Depth(BitDepth::Twelve) => f64::from(s >> 4) / 4095.0,
        Store::Depth(BitDepth::Sixteen) => f64::from(s) / 65_535.0,
        Store::Depth(depth) => panic!("no color case is stored as {depth:?}"),
        Store::Float => f64::from(f32::from(s) / 65_535.0 * 1.25 - 0.125),
    };
    samples.iter().map(signal).collect()
}

/// RGB samples made from one grayscale fixture: red is the plane, green the
/// plane turned by 180 degrees, blue the plane mirrored left to right.
pub fn planes_from_gray(width: u32, gray: &[u16]) -> Vec<u16> {
    let width = width as usize;
    let last = gray.len() - 1;
    (0..gray.len())
        .flat_map(|i| {
            let mirrored = i / width * width + (width - 1 - i % width);
            [gray[i], gray[last - i], gray[mirrored]]
        })
        .collect()
}

/// A view over a borrowed buffer must score exactly as the owned image does.
fn check_borrowed_views<F: Fixture, M: Metric<F>>() {
    let [a, b] = fixture_pair::<F, M>(24, 20.0);
    let borrow = |img| -> ImageView<'_, F> {
        let img: &Image<F> = img;
        ImageView::new(24, 24, img.samples(), M::color()).unwrap()
    };
    let owned = M::compute(&a, &b).unwrap();
    let borrowed = M::compute_views(borrow(&a), borrow(&b)).unwrap();
    assert_eq!(
        owned.to_bits(),
        borrowed.to_bits(),
        "{} [{}]: owned {owned} != borrowed {borrowed}",
        M::NAME,
        fmt_name::<F>(),
    );
}

/// The declared bit depth, not the sample type, must decide how samples score.
///
/// `tests/properties.rs` calls this once per metric.
pub fn run_bit_depth_suite<M>()
where
    M: Metric<Rgb8> + Metric<Rgb16> + Metric<RgbF32>,
{
    let name = <M as Metric<Rgb8>>::NAME;
    // Noise in the reference too: IW-SSIM inverts its covariance, and that of the
    // bare gradient is singular, which magnifies the rounding of `f32`.
    let base = Rgb8::distort(&Rgb8::base(32, 32), 30.0);
    let pair = [&base, &Rgb8::distort(&base, 20.0)];
    let as_u16 = |step: u16, depth| {
        pair.map(|img| {
            let samples = img.samples().iter().map(|&s| u16::from(s) * step).collect();
            let color = <M as Metric<Rgb16>>::color();
            let img = Image::<Rgb16>::new(32, 32, samples, color).unwrap();
            img.with_bit_depth(depth).unwrap()
        })
    };

    let color = <M as Metric<Rgb8>>::color();
    let eight = M::compute(&declared_as(pair[0], color), &declared_as(pair[1], color)).unwrap();
    let [a, b] = as_u16(1, BitDepth::Eight);
    assert_eq!(
        eight.to_bits(),
        M::compute(&a, &b).unwrap().to_bits(),
        "{name}: 8-bit samples score differently when stored as u16",
    );

    // Floating-point samples are the only independent route to these depths. They are
    // scaled as libjxl does it: SSIMULACRA2 tells a rounded quotient from that.
    for (step, depth, max) in [(4, BitDepth::Ten, 1023.0), (16, BitDepth::Twelve, 4095.0)] {
        let [a, b] = as_u16(step, depth);
        let score = M::compute(&a, &b).unwrap();
        let [fa, fb] = [&a, &b].map(|img| {
            let scale = 1.0 / max;
            let samples = img.samples().iter().map(|&s| f32::from(s) * scale);
            Image::<RgbF32>::new(32, 32, samples.collect(), color).unwrap()
        });
        let float = M::compute(&fa, &fb).unwrap();
        assert!(
            (score - float).abs() <= 1e-5 * score.abs(),
            "{name}: {depth:?} scored {score}, the same content as f32 scored {float}",
        );

        // The same code values at full 16-bit depth are different content.
        let [full, _] = as_u16(step, BitDepth::Sixteen);
        for (x, y) in [(&a, &full), (&full, &a)] {
            assert!(
                matches!(M::compute(x, y), Err(Error::BitDepthMismatch { .. })),
                "{name}: {depth:?} vs Sixteen should fail with BitDepthMismatch",
            );
        }
    }
}

/// Samples the C++ metrics cannot represent must be refused in either image, and
/// the largest one they accept must not hide the distortion around it.
///
/// The tests of the C++ metrics call this once each, with the colors to try and
/// the largest sample accepted in each.
pub fn check_extreme_samples<M: Metric<RgbF32>>(colors: &[(ColorSpace, f32)]) {
    let pair = [
        RgbF32::base(64, 64),
        RgbF32::distort(&RgbF32::base(64, 64), 40.0),
    ];
    let index = (32 * 64 + 32) * 3 + 1;
    for &(color, max) in colors {
        let with = |img: &Image<RgbF32>, value| {
            let mut samples = img.samples().to_vec();
            samples[index] = value;
            Image::<RgbF32>::new(64, 64, samples, color).unwrap()
        };
        let plain = pair.each_ref().map(|img| declared_as(img, color));

        for bad in [max * 1.001, f32::MAX, -0.5, -1e10] {
            let [a, b] = [with(&pair[0], bad), with(&pair[1], bad)];
            for (x, y) in [(&a, &b), (&a, &plain[1]), (&plain[0], &b)] {
                let result = M::compute(x, y);
                assert!(
                    matches!(
                        result,
                        Err(Error::SampleOutOfRange { metric, index: i, value, .. })
                            if metric == M::ERROR_NAME && i == index && value == f64::from(bad)
                    ),
                    "{}: a sample of {bad} in {color:?} should be refused, got {result:?}",
                    M::NAME,
                );
            }
        }

        let score = M::compute(&plain[0], &plain[1]).unwrap();
        let largest = M::compute(&with(&pair[0], max), &with(&pair[1], max)).unwrap();
        eprintln!("{}: {color:?}: {score} -> {largest}", M::NAME);
        assert!(
            (largest - score).abs() <= 0.1 * (score - M::IDENTITY_SCORE).abs(),
            "{}: one shared sample in {color:?} moved the score from {score} to {largest}",
            M::NAME,
        );
    }
}

/// Colors for which libjxl would end the process must be refused instead.
///
/// Only the tests of the C++ metrics call this.
pub fn check_unconvertible_colors<M: Metric<Rgb8>>() {
    let d65 = (0.3127, 0.3290);
    let custom = |red, green, blue, white| Primaries::new(red, green, blue, white).unwrap();
    let ap0 = custom(
        (0.7347, 0.2653),
        (0.0, 1.0),
        (0.0001, -0.0770),
        (0.32168, 0.33767),
    );
    // libjxl stores coordinates in millionths and stops at about ±2^21 of them.
    let red_x = |x| custom((x, 0.33), (0.3, 0.6), (0.15, 0.06), d65);
    let blue_y = |y| custom((0.64, 0.33), (0.3, 0.6), (0.15, y), d65);
    let white = |white| custom((2.0, -0.5), (0.3, 2.0), (-1.0, -0.5), white);
    let compute = |primaries, transfer| {
        let color = ColorSpace::new(primaries, transfer).unwrap();
        let img = declared_as(&Rgb8::base(16, 16), color);
        (color, M::compute(&img, &img))
    };

    for (primaries, transfer) in [
        (red_x(2.09), TransferFunction::Srgb),
        (blue_y(-2.09), TransferFunction::Srgb),
        (white((0.99, 0.33)), TransferFunction::Srgb),
        (white((0.33, 0.99)), TransferFunction::Srgb),
        (Primaries::BT709, TransferFunction::Gamma(1.0)),
        (Primaries::BT709, TransferFunction::Gamma(8192.0)),
    ] {
        let (color, result) = compute(primaries, transfer);
        assert_eq!(result.unwrap(), M::IDENTITY_SCORE, "{color:?}");
    }

    for (primaries, transfer) in [
        (ap0, TransferFunction::Linear),
        (red_x(2.1), TransferFunction::Srgb),
        (red_x(5.0), TransferFunction::Srgb),
        (blue_y(-2.1), TransferFunction::Srgb),
        (white((1.01, 0.33)), TransferFunction::Srgb),
        (white((0.33, 1.01)), TransferFunction::Srgb),
        (white((-0.01, 0.33)), TransferFunction::Srgb),
        (Primaries::BT709, TransferFunction::Gamma(0.99)),
        (Primaries::BT709, TransferFunction::Gamma(8193.0)),
    ] {
        let (color, result) = compute(primaries, transfer);
        assert!(
            matches!(
                result,
                Err(Error::UnsupportedColor { metric, reason })
                    if metric == M::ERROR_NAME && reason.contains("libjxl cannot convert")
            ),
            "{color:?}: {result:?}",
        );
    }
}

/// Runs `test`, another test of the calling file, in a process of its own and
/// asserts that it passes and writes nothing to standard error.
pub fn check_silent(test: &str) {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .output()
        .unwrap();
    let [stdout, stderr] =
        [&output.stdout, &output.stderr].map(|bytes| String::from_utf8_lossy(bytes));
    assert!(output.status.success(), "{test} failed: {stderr}");
    assert!(stdout.contains("1 passed"), "{test} did not run: {stdout}");
    assert!(stderr.is_empty(), "{test} wrote to stderr: {stderr}");
}

/// The color conversion and the blending of alpha allocate images of their own.
/// Whatever is in the padding of their rows must not reach the score.
///
/// Only the tests of the C++ metrics call this. Set `MALLOC_PERTURB_` to make
/// glibc fill fresh memory too.
pub fn check_row_padding<M: Metric<Rgba8>>() {
    let mut reference = Rgba8::base(35, 33);
    let distorted = Rgba8::distort(&reference, 20.0);
    reference = Rgba8::alpha_variant(&reference).unwrap();
    for color in [ColorSpace::SRGB, ColorSpace::DISPLAY_P3] {
        let [a, b] = [&reference, &distorted].map(|img| declared_as(img, color));
        let first = M::compute(&a, &b).unwrap();
        for i in 0..16u8 {
            for size in [4096usize, 8192, 16384, 65536] {
                drop(std::hint::black_box(vec![0xA5u8.wrapping_add(i); size]));
            }
            let again = M::compute(&a, &b).unwrap();
            assert_eq!(first.to_bits(), again.to_bits(), "{}: {color:?}", M::NAME);
        }
    }
}

/// More distortion must never improve the score.
fn check_monotonicity<F: Fixture, M: Metric<F>>() {
    // Amplitudes are well separated so the ordering is unambiguous.
    let amplitudes = [0.0, 8.0, 22.0, 55.0];
    let scores: Vec<f64> = amplitudes
        .iter()
        .map(|&amp| {
            let [base, distorted] = fixture_pair::<F, M>(32, amp);
            M::compute(&base, &distorted).unwrap()
        })
        .collect();

    assert!(
        matches_identity(M::IDENTITY_SCORE, scores[0]),
        "{} [{}]: zero distortion scored {}, expected the perfect score",
        M::NAME,
        fmt_name::<F>(),
        scores[0],
    );
    for pair in scores.windows(2) {
        assert!(
            not_better(M::HIGHER_IS_BETTER, pair[1], pair[0]),
            "{} [{}]: increasing distortion improved the score: {scores:?}",
            M::NAME,
            fmt_name::<F>(),
        );
    }
    assert!(
        strictly_better(M::HIGHER_IS_BETTER, scores[1], scores[3]),
        "{} [{}]: light distortion ({}) did not beat heavy distortion ({})",
        M::NAME,
        fmt_name::<F>(),
        scores[1],
        scores[3],
    );
}

/// Distorted scores must be finite and never beat the perfect score.
fn check_finite_and_bounded<F: Fixture, M: Metric<F>>() {
    for amplitude in [5.0, 25.0, 70.0] {
        let [base, distorted] = fixture_pair::<F, M>(24, amplitude);
        let score = M::compute(&base, &distorted).unwrap();
        assert!(
            score.is_finite(),
            "{} [{}]: amplitude {amplitude} produced a non-finite score {score}",
            M::NAME,
            fmt_name::<F>(),
        );
        assert!(
            not_better(M::HIGHER_IS_BETTER, score, M::IDENTITY_SCORE),
            "{} [{}]: distorted score {score} beat the perfect score {}",
            M::NAME,
            fmt_name::<F>(),
            M::IDENTITY_SCORE,
        );
    }
}

/// Changing only the alpha channel must worsen the score of a metric that blends
/// it, and leave that of any other perfect.
fn check_alpha<F: Fixture, M: Metric<F>>() {
    let base = F::base(24, 24);
    if let Some(variant) = F::alpha_variant(&base) {
        let [base, variant] = [&base, &variant].map(|img| declared_as(img, M::color()));
        for (a, b) in [(&base, &variant), (&variant, &base)] {
            let score = M::compute(a, b).unwrap();
            let as_expected = if M::IGNORES_ALPHA {
                matches_identity(M::IDENTITY_SCORE, score)
            } else {
                strictly_better(M::HIGHER_IS_BETTER, M::IDENTITY_SCORE, score)
            };
            assert!(
                as_expected,
                "{} [{}]: changing only the alpha channel gave {score}",
                M::NAME,
                fmt_name::<F>(),
            );
        }
        // Transparency that both images share is no difference.
        let score = M::compute(&variant, &variant).unwrap();
        assert!(matches_identity(M::IDENTITY_SCORE, score), "{score}");
    }
}

/// A metric declared symmetric must ignore argument order.
fn check_symmetry<F: Fixture, M: Metric<F>>() {
    let [a, b] = fixture_pair::<F, M>(24, 18.0);
    let forward = M::compute(&a, &b).unwrap();
    let backward = M::compute(&b, &a).unwrap();
    assert_eq!(
        forward.to_bits(),
        backward.to_bits(),
        "{} [{}]: declared symmetric but compute(a,b)={forward} != compute(b,a)={backward}",
        M::NAME,
        fmt_name::<F>(),
    );
}
