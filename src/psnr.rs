//! Peak signal-to-noise ratio (PSNR): `10 * log10(MAX² / MSE)`, in decibels.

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
