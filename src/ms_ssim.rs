//! Multi-scale SSIM (MS-SSIM), by Wang, Simoncelli & Bovik (2003).
//!
//! The images are halved repeatedly. Every scale but the coarsest contributes the mean of
//! its contrast-structure term `cs`, and the coarsest that of its whole SSIM:
//!
//! ```text
//! MS-SSIM = (∏ cs[i]^w[i] for i in 0..n-1) · ssim[n-1]^w[n-1]
//! ```
//!
//! From 176x176 on, this is the five scales of the authors' `msssim.m`, which refuses
//! smaller images. This implementation scores them with fewer scales, down to one, which is
//! plain SSIM.
//!
//! The images are read a row at a time. The working memory grows with their width and not
//! with their height.

use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;
use crate::scales::{MAX_SCALES, WEIGHTS, combine, normalized_weights, num_scales};
use crate::ssim::{K1, K2, Mean, Signal, SsimMode, SsimRows, Term, WINDOW, average_signals};

/// Options controlling an MS-SSIM computation.
///
/// MS-SSIM reuses [`SsimMode`], so the color handling matches [`ssim`](crate::ssim())
/// exactly.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct MsssimOptions {
    /// The signal MS-SSIM is computed over.
    pub mode: SsimMode,
}

impl MsssimOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: SsimMode::RgbAveraged,
        }
    }

    /// Sets the signal MS-SSIM is computed over.
    pub const fn with_mode(mut self, mode: SsimMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the MS-SSIM between `reference` and `distorted`.
///
/// The score ranges over `(-1, 1]`; higher is better, and pixel-identical
/// images score exactly `1.0`. Each image must be at least 11x11 (the size of
/// the Gaussian window). The metric uses up to five pyramid scales, dropping
/// coarser scales (and renormalizing their weights) for images too small to
/// hold them; all five run at 176x176 and larger, matching the reference.
///
/// # Assumed input
///
/// - **Value range:** any full-range signal. The dynamic range `L` is the largest
///   sample of the declared bit depth, or `1.0` for floating point.
/// - **Encoding:** any transfer function; the samples are scored as they are.
///   The evidence that the score follows perceived quality is for SDR images. On
///   PQ or HLG the score compares code values and is not a perceptual HDR score.
/// - **Color:** any primaries. The metric is defined for one gray plane, and the
///   modes say how a color image becomes one: the authors use luma.
/// - **Viewing conditions:** the scale weights were fitted to judgments of 8-bit
///   gray images seen at 32 pixels per degree of visual angle (Wang, Simoncelli &
///   Bovik, *"Multi-scale Structural Similarity for Image Quality Assessment"*,
///   Asilomar 2003, section 3.2).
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
/// - [`Error::ImageTooSmall`](crate::Error::ImageTooSmall) if either dimension is
///   below 11 pixels.
///
/// # Examples
///
/// ```
/// use iqa::{Image, MsssimOptions, msssim};
///
/// let reference = Image::srgb8(32, 32, vec![128; 32 * 32 * 3])?;
/// let distorted = Image::srgb8(32, 32, vec![130; 32 * 32 * 3])?;
/// let score = msssim(&reference, &distorted, MsssimOptions::default())?;
/// assert!(score <= 1.0);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn msssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: MsssimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let luma = opts.mode.luma_weights(reference.color_space(), "MS-SSIM")?;
    reference.check_min_size(WINDOW as u32)?;

    let l = reference.max_value();
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);
    Ok(average_signals(reference, distorted, luma, |r, d| {
        msssim_of_signal(r, d, c1, c2)
    }))
}

/// MS-SSIM of one signal of each image, given the SSIM stabilizing constants.
fn msssim_of_signal<F: PixelFormat>(
    reference: Signal<'_, F>,
    distorted: Signal<'_, F>,
    c1: f64,
    c2: f64,
) -> f64 {
    let (width, height) = reference.dimensions();
    let count = num_scales(width, height);
    let mut scale_width = width;
    let mut scales: Vec<Scale> = (0..count)
        .map(|scale| {
            // Intermediate scales contribute only the contrast-structure term; the
            // coarsest scale contributes the full SSIM (which folds in luminance).
            let term = if scale == count - 1 {
                Term::Full
            } else {
                Term::ContrastStructure
            };
            let this = Scale::new(scale_width, term, c1, c2);
            scale_width = scale_width.div_ceil(2);
            this
        })
        .collect();

    let (mut r, mut d) = (vec![0.0; width], vec![0.0; width]);
    for y in 0..height {
        reference.read_row(y, &mut r);
        distorted.read_row(y, &mut d);
        push_row(&mut scales, &r, &d);
    }
    finish(&mut scales);

    combine(
        scales.iter().map(|scale| scale.mean.get()),
        &scale_weights(count),
    )
}

/// One scale of the pyramid.
struct Scale {
    map: SsimRows,
    mean: Mean,
    /// The upper row of the 2x2 blocks being averaged, reference first, while
    /// `has_upper` is set: it waits for the lower one.
    upper: [Vec<f64>; 2],
    has_upper: bool,
    /// A row of the next scale.
    averaged: [Vec<f64>; 2],
}

impl Scale {
    fn new(width: usize, term: Term, c1: f64, c2: f64) -> Self {
        let rows = |width| [vec![0.0; width], vec![0.0; width]];
        Self {
            map: SsimRows::new(width, term, c1, c2),
            mean: Mean::default(),
            upper: rows(width),
            has_upper: false,
            averaged: rows(width.div_ceil(2)),
        }
    }
}

/// Adds the next row of both signals to the first of `scales`, and the row it may
/// complete at half the size to the scales after it.
fn push_row(scales: &mut [Scale], r: &[f64], d: &[f64]) {
    let Some((scale, coarser)) = scales.split_first_mut() else {
        return;
    };
    if let Some(values) = scale.map.push(r, d) {
        scale.mean.add_row(values);
    }
    if scale.has_upper {
        for ((upper, lower), averaged) in scale.upper.iter().zip([r, d]).zip(&mut scale.averaged) {
            downsample_row(upper, lower, averaged);
        }
        push_row(coarser, &scale.averaged[0], &scale.averaged[1]);
    } else {
        scale.upper[0].copy_from_slice(r);
        scale.upper[1].copy_from_slice(d);
    }
    scale.has_upper = !scale.has_upper;
}

/// Ends the signals. Where a scale has an odd height, its last row is averaged
/// with itself.
fn finish(scales: &mut [Scale]) {
    let Some((scale, coarser)) = scales.split_first_mut() else {
        return;
    };
    if scale.has_upper {
        for (upper, averaged) in scale.upper.iter().zip(&mut scale.averaged) {
            downsample_row(upper, upper, averaged);
        }
        push_row(coarser, &scale.averaged[0], &scale.averaged[1]);
    }
    finish(coarser);
}

/// The weights for a pyramid of `scales` scales.
///
/// The reference uses the published five as they are, although they sum to 1.0001.
fn scale_weights(scales: usize) -> Vec<f64> {
    if scales == MAX_SCALES {
        WEIGHTS.to_vec()
    } else {
        normalized_weights(scales)
    }
}

/// Low-pass-and-decimate two rows of a signal by a factor of two: each output
/// sample is the average of a 2x2 block of inputs. Odd sizes round up, and the
/// block that overhangs the edge repeats the last column, or the last row in
/// [`finish`], matching the reference's
/// `imfilter(..., ones(2)/4, 'symmetric', 'same')` followed by `1:2:end`.
fn downsample_row(upper: &[f64], lower: &[f64], out: &mut [f64]) {
    let blocks = upper.chunks(2).zip(lower.chunks(2));
    for (value, (upper, lower)) in out.iter_mut().zip(blocks) {
        let last = upper.len() - 1;
        *value = (upper[0] + upper[last] + lower[0] + lower[last]) / 4.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_averages_even_blocks() {
        let mut out = [0.0; 2];
        downsample_row(&[1.0, 3.0, 10.0, 20.0], &[5.0, 7.0, 30.0, 40.0], &mut out);
        assert_eq!(out, [4.0, 25.0]);
    }

    #[test]
    fn downsample_rounds_odd_widths_up_and_mirrors_the_edge() {
        // The right column averages x = 2 with itself.
        let mut out = [0.0; 2];
        downsample_row(&[1.0, 3.0, 10.0], &[5.0, 7.0, 20.0], &mut out);
        assert_eq!(out, [4.0, 15.0]);
    }

    #[test]
    fn odd_heights_mirror_the_last_row() {
        // 45 rows shrink to 23 and then 12. The last row of each is averaged with
        // itself, which is what doubling the last row of the image does too.
        let mut state = 3_u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect()
        };
        let (r, d) = (noise(48 * 45), noise(48 * 45));
        let averages = |height: usize, repeat_last: bool| {
            let mut scales: Vec<Scale> = [48, 24, 12]
                .map(|width| Scale::new(width, Term::ContrastStructure, 6.5025, 58.5225))
                .into();
            let widen = |row: &[u8]| -> Vec<f64> { row.iter().map(|&v| f64::from(v)).collect() };
            for y in (0..height).chain(repeat_last.then_some(height - 1)) {
                let row = y * 48..(y + 1) * 48;
                push_row(&mut scales, &widen(&r[row.clone()]), &widen(&d[row]));
            }
            finish(&mut scales);
            [scales[1].mean.get(), scales[2].mean.get()]
        };
        assert_eq!(averages(45, false), averages(45, true));
        assert_ne!(averages(45, false), averages(44, false));
    }
}
