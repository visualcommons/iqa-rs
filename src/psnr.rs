//! Peak signal-to-noise ratio (PSNR).
//!
//! PSNR is a native implementation. It reports `10 * log10(MAX^2 / MSE)` in
//! decibels, where `MAX` is derived from the image bit depth and `MSE` is the
//! mean squared error. Identical images yield [`f64::INFINITY`].

use crate::color::ColorSpace;
use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Which signal PSNR is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PsnrMode {
    /// Mean squared error pooled across the R, G, and B channels.
    ///
    /// For grayscale images this is simply the single-channel error.
    #[default]
    RgbAveraged,
    /// Mean squared error of Rec.709 luma (`0.2126 R + 0.7152 G + 0.0722 B`).
    ///
    /// For grayscale images the gray channel is treated as luma directly.
    /// Requires BT.709 primaries.
    Luma709,
    /// Luma weighted for the declared primaries.
    ///
    /// The weights are those of ITU-R BT.709 or BT.2020 for these primaries, and
    /// otherwise the luminance of each primary: for Display P3,
    /// `0.2290 R + 0.6917 G + 0.0793 B`. They apply to the samples as encoded. For
    /// grayscale images the gray channel is treated as luma directly.
    Luma,
}

impl PsnrMode {
    /// The luma weights of this mode, or `None` if it does not use luma.
    fn luma_weights(self, color: ColorSpace, metric: &'static str) -> Result<Option<[f64; 3]>> {
        match self {
            Self::RgbAveraged => Ok(None),
            Self::Luma => Ok(Some(color.primaries().luma_weights())),
            Self::Luma709 => color.luma709_weights(metric).map(Some),
        }
    }
}

/// Options controlling a PSNR computation.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct PsnrOptions {
    /// The signal PSNR is computed over.
    pub mode: PsnrMode,
}

impl PsnrOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: PsnrMode::RgbAveraged,
        }
    }

    /// Sets the signal PSNR is computed over.
    pub const fn with_mode(mut self, mode: PsnrMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the PSNR (in decibels) between `reference` and `distorted`.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
/// Returns [`f64::INFINITY`] when the two images are pixel-identical.
///
/// # Assumed input
///
/// - **Value range:** any full-range signal. `MAX` is the largest sample of the
///   declared bit depth, or `1.0` for floating point, whose samples may exceed it.
/// - **Encoding:** any transfer function; the error is that of the samples as they
///   are. On PQ or HLG the score compares code values and is not a perceptual HDR
///   score.
/// - **Color:** any primaries. The luma weights are those of ITU-R BT.709-6 (item
///   3.2) and BT.2020-2 (table 4), or derived from the primaries.
/// - **Viewing conditions:** none. PSNR has no model of vision (Wang & Bovik, *"Mean
///   Squared Error: Love It or Leave It?"*, IEEE Signal Processing Magazine 2009).
/// - **Alpha** is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`](crate::Error::DimensionMismatch),
///   [`Error::BitDepthMismatch`](crate::Error::BitDepthMismatch), or
///   [`Error::ColorMismatch`](crate::Error::ColorMismatch) if the images differ
///   in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`](crate::Error::UnsupportedColor) in the `Luma709`
///   mode if the primaries are not those of BT.709.
///
/// # Examples
///
/// ```
/// use iqa::{Image, PsnrOptions, psnr};
///
/// let reference = Image::srgb8(2, 2, vec![10; 12])?;
/// let distorted = Image::srgb8(2, 2, vec![12; 12])?;
/// let score = psnr(&reference, &distorted, PsnrOptions::default())?;
/// assert!(score > 0.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, PsnrOptions, psnr};
///
/// let rgb = Image::srgb8(1, 1, vec![0, 0, 0])?;
/// let gray = Image::gray8(1, 1, vec![0])?;
/// let _ = psnr(&rgb, &gray, PsnrOptions::default()); // channel mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// ```compile_fail
/// use iqa::{Image, PsnrOptions, psnr};
///
/// let eight = Image::srgb8(1, 1, vec![0, 0, 0])?;
/// let sixteen = Image::srgb16(1, 1, vec![0, 0, 0])?;
/// let _ = psnr(&eight, &sixteen, PsnrOptions::default()); // bit-depth mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn psnr<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: PsnrOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;

    let mse = match opts.mode.luma_weights(reference.color_space(), "PSNR")? {
        None => mse_rgb(&reference, &distorted),
        Some(weights) => mse_luma(&reference, &distorted, weights),
    };

    if mse == 0.0 {
        return Ok(f64::INFINITY);
    }
    let max = reference.max_value();
    Ok(10.0 * (max * max / mse).log10())
}

/// Mean squared error pooled across all color channels.
fn mse_rgb<F: PixelFormat>(a: &ImageView<'_, F>, b: &ImageView<'_, F>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in 0..a.height() {
        for x in 0..a.width() {
            for c in 0..a.color_channels() {
                let d = a.sample_at(x, y, c) - b.sample_at(x, y, c);
                sum += d * d;
                count += 1;
            }
        }
    }
    sum / count as f64
}

/// Mean squared error of luma with the given weights.
fn mse_luma<F: PixelFormat>(a: &ImageView<'_, F>, b: &ImageView<'_, F>, weights: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in 0..a.height() {
        for x in 0..a.width() {
            let d = a.luma_at(x, y, weights) - b.luma_at(x, y, weights);
            sum += d * d;
            count += 1;
        }
    }
    sum / count as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::image::Image;

    #[test]
    fn identical_images_are_infinite() {
        let img = Image::srgb8(2, 2, vec![10; 12]).unwrap();
        let result = psnr(&img, &img, PsnrOptions::default()).unwrap();
        assert_eq!(result, f64::INFINITY);
    }

    #[test]
    fn black_versus_white_is_zero_db() {
        // MSE = 255^2 = 65025, so PSNR = 10*log10(65025/65025) = 0 dB exactly.
        let black = Image::srgb8(2, 2, vec![0; 12]).unwrap();
        let white = Image::srgb8(2, 2, vec![255; 12]).unwrap();
        let result = psnr(&black, &white, PsnrOptions::default()).unwrap();
        assert!(result.abs() < 1e-12, "expected 0 dB, got {result}");
    }

    #[test]
    fn single_sample_off_by_one() {
        // 2x2 RGB = 12 samples; one sample off by 1 -> MSE = 1/12.
        let reference = Image::srgb8(2, 2, vec![100; 12]).unwrap();
        let mut data = vec![100; 12];
        data[0] = 101;
        let distorted = Image::srgb8(2, 2, data).unwrap();
        let result = psnr(&reference, &distorted, PsnrOptions::default()).unwrap();
        let expected = 10.0 * (255.0_f64 * 255.0 / (1.0 / 12.0)).log10();
        assert!((result - expected).abs() < 1e-9, "got {result}");
    }

    #[test]
    fn higher_bit_depth_raises_psnr() {
        // The same off-by-1 error scores far higher at 16-bit (larger MAX).
        let ref8 = Image::srgb8(1, 1, vec![100, 100, 100]).unwrap();
        let dist8 = Image::srgb8(1, 1, vec![101, 100, 100]).unwrap();
        let psnr8 = psnr(&ref8, &dist8, PsnrOptions::default()).unwrap();

        let ref16 = Image::srgb16(1, 1, vec![100, 100, 100]).unwrap();
        let dist16 = Image::srgb16(1, 1, vec![101, 100, 100]).unwrap();
        let psnr16 = psnr(&ref16, &dist16, PsnrOptions::default()).unwrap();

        assert!(psnr16 > psnr8 + 40.0, "psnr8={psnr8}, psnr16={psnr16}");
    }

    #[test]
    fn luma_weights_blue_channel_lightly() {
        // Distort only the blue channel: Luma709 weights B at 0.0722, so its
        // PSNR is much higher than the channel-pooled RgbAveraged result.
        let reference = Image::srgb8(1, 1, vec![100, 100, 100]).unwrap();
        let distorted = Image::srgb8(1, 1, vec![100, 100, 150]).unwrap();
        let rgb = psnr(&reference, &distorted, PsnrOptions::default()).unwrap();
        let luma = psnr(
            &reference,
            &distorted,
            PsnrOptions::new().with_mode(PsnrMode::Luma709),
        )
        .unwrap();
        assert!(luma > rgb + 10.0, "rgb={rgb}, luma={luma}");
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let a = Image::srgb8(2, 2, vec![0; 12]).unwrap();
        let b = Image::srgb8(1, 1, vec![0; 3]).unwrap();
        let err = psnr(&a, &b, PsnrOptions::default()).unwrap_err();
        assert!(matches!(err, Error::DimensionMismatch { .. }));
    }
}
