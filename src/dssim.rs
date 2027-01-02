//! Structural dissimilarity (DSSIM): `(1 - SSIM) / 2`.

use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;
use crate::ssim::{SsimMode, SsimOptions, ssim};

/// Options controlling a DSSIM computation.
///
/// [`SsimMode`] is that of [`ssim`](crate::ssim()).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct DssimOptions {
    /// The signal SSIM is computed over before the dissimilarity transform.
    pub mode: SsimMode,
}

impl DssimOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: SsimMode::RgbAveraged,
        }
    }

    /// Sets the signal SSIM is computed over.
    pub const fn with_mode(mut self, mode: SsimMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the structural dissimilarity (DSSIM) between `reference` and
/// `distorted` as `(1 - SSIM) / 2`.
///
/// The score ranges over `[0, 1)`; **lower is better**, and pixel-identical
/// images score exactly `0.0`. Each image must be at least 11x11 (the size of
/// SSIM's Gaussian window).
///
/// This is not the multi-scale L\*a\*b\* metric of
/// [`kornelski/dssim`](https://github.com/kornelski/dssim), and the scores are not
/// comparable.
///
/// # Assumed input
///
/// The same as [`ssim`](crate::ssim()): any full-range signal, whose samples are
/// scored as they are encoded, in any primaries. On PQ or HLG the score compares
/// code values and is not a perceptual HDR score. Alpha is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`](crate::Error::DimensionMismatch),
///   [`Error::BitDepthMismatch`](crate::Error::BitDepthMismatch), or
///   [`Error::ColorMismatch`](crate::Error::ColorMismatch) if the images differ
///   in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`](crate::Error::UnsupportedColor) in the `Luma709`
///   mode if the primaries are not those of BT.709.
/// - [`Error::ImageTooSmall`](crate::Error::ImageTooSmall) if either dimension is
///   below 11 pixels.
///
/// # Examples
///
/// ```
/// use iqa::{Image, DssimOptions, dssim};
///
/// let reference = Image::srgb8(11, 11, vec![128; 11 * 11 * 3])?;
/// let distorted = Image::srgb8(11, 11, vec![130; 11 * 11 * 3])?;
/// let score = dssim(&reference, &distorted, DssimOptions::default())?;
/// assert!(score >= 0.0);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn dssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: DssimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    // `ssim` checks the same, but its error would name the wrong metric.
    opts.mode.luma_weights(reference.color_space(), "DSSIM")?;
    let s = ssim(reference, distorted, SsimOptions { mode: opts.mode })?;
    Ok((1.0 - s) / 2.0)
}
