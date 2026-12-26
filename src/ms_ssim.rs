//! Multi-scale structural similarity index (MS-SSIM).
//!
//! MS-SSIM is a native implementation of the metric introduced by Wang,
//! Simoncelli, and Bovik (2003). It evaluates SSIM over an image pyramid: at
//! each scale the same 11x11 Gaussian window (σ = 1.5) used by [`ssim`] slides
//! over the image, the image is then low-pass filtered and downsampled 2x, and
//! the process repeats. Coarse scales contribute only their *contrast-structure*
//! term, the single coarsest scale contributes the full SSIM (which folds in the
//! luminance term), and the per-scale results are combined as a weighted product
//! using the original paper's weights:
//!
//! ```text
//! MS-SSIM = (∏ cs[i]^w[i] for i in 0..n-1) · ssim[n-1]^w[n-1]
//! w = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
//! ```
//!
//! Scores lie in `(-1, 1]`, higher is better, and pixel-identical images score
//! exactly `1.0`. Each image must be at least 11x11 — the window has to fit at
//! least once at the finest scale.
//!
//! # Scale count
//!
//! The canonical metric uses five scales, and the authors' `msssim.m` accepts
//! only images whose smaller side is at least `11 * 2^4 = 176` pixels. At
//! 176x176 and larger this implementation runs the same five scales with the
//! weights exactly as published (they sum to 1.0001, and the reference does not
//! rescale them), matching the reference.
//!
//! The reference has no score for smaller images. To stay well-defined for
//! them, this implementation applies the same rule to fewer scales: `n` scales
//! need a smaller side of at least `11 * 2^(n-1)` pixels. Only then are the
//! weights of the scales in use renormalized to sum to one, so a one-scale
//! evaluation is exactly [`ssim`].
//!
//! # Odd sizes
//!
//! Downsampling rounds an odd size up: the trailing row or column is averaged
//! with its own mirror image, as in the reference. A 1080-pixel side therefore
//! shrinks to 540, 270, 135, and 68.
//!
//! # Memory
//!
//! The images are read a row at a time, and every scale is computed as its rows
//! arrive. The working memory grows with the width of the images and not with
//! their height.
//!
//! [`ssim`]: crate::ssim()

use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;
use crate::ssim::{K1, K2, Mean, Signal, SsimMode, SsimRows, Term, WINDOW, average_signals};

/// Maximum number of pyramid scales (the canonical MS-SSIM uses five).
const MAX_SCALES: usize = 5;

/// Per-scale weights from Wang, Simoncelli & Bovik (2003), finest scale first.
const WEIGHTS: [f64; MAX_SCALES] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// Lower bound applied to each per-scale factor before exponentiation.
///
/// The contrast-structure term can go slightly negative for pathologically
/// distorted content; clamping it to a tiny positive value keeps the weighted
/// product finite (a fractional power of a negative base is `NaN`) and drives
/// the score toward zero, as a near-zero factor should.
const TERM_FLOOR: f64 = 1e-12;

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
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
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
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, MsssimOptions, msssim};
///
/// let rgb = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let gray = Image::gray8(11, 11, vec![0; 11 * 11])?;
/// let _ = msssim(&rgb, &gray, MsssimOptions::default()); // channel mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// ```compile_fail
/// use iqa::{Image, MsssimOptions, msssim};
///
/// let eight = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let sixteen = Image::srgb16(11, 11, vec![0; 11 * 11 * 3])?;
/// let _ = msssim(&eight, &sixteen, MsssimOptions::default()); // bit-depth mismatch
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
    let count = num_scales(width as u32, height as u32);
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

    scales
        .iter()
        .zip(scale_weights(count))
        .map(|(scale, weight)| scale.mean.get().max(TERM_FLOOR).powf(weight))
        .product()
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

/// Number of pyramid scales to use for a `width`×`height` signal: up to
/// [`MAX_SCALES`], as long as the smaller side divided by `2^(scales - 1)` is at
/// least the window.
///
/// This is the reference's own size check, so it divides rounding down although
/// [`downsample_row`] rounds up: a 175-pixel side would still be 11 pixels at the
/// fifth scale, but the reference refuses to score it.
fn num_scales(mut width: u32, mut height: u32) -> usize {
    let mut scales = 1;
    while scales < MAX_SCALES {
        let (nw, nh) = (width / 2, height / 2);
        if nw < WINDOW as u32 || nh < WINDOW as u32 {
            break;
        }
        width = nw;
        height = nh;
        scales += 1;
    }
    scales
}

/// The weights for a pyramid of `scales` scales.
///
/// All five are returned as published, although they sum to 1.0001, because the
/// reference uses them unscaled. Fewer are renormalized to sum to one.
fn scale_weights(scales: usize) -> Vec<f64> {
    let used = &WEIGHTS[..scales];
    if scales == MAX_SCALES {
        return used.to_vec();
    }
    let sum: f64 = used.iter().sum();
    used.iter().map(|w| w / sum).collect()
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
    use crate::error::Error;
    use crate::image::Image;

    /// A solid sRGB image filled with `value` in every color channel.
    fn solid_srgb8(width: u32, height: u32, value: u8) -> Image<crate::format::Rgb8> {
        Image::srgb8(width, height, vec![value; (width * height * 3) as usize]).unwrap()
    }

    #[test]
    fn identical_images_are_one() {
        let img = solid_srgb8(64, 64, 100);
        let score = msssim(&img, &img, MsssimOptions::default()).unwrap();
        assert!((score - 1.0).abs() < 1e-12, "expected 1.0, got {score}");
    }

    #[test]
    fn uses_five_scales_only_once_large_enough() {
        // 175 is one short of the 176 needed for the coarsest of five 11x11
        // scales; 176 reaches it.
        assert_eq!(num_scales(175, 175), 4);
        assert_eq!(num_scales(176, 176), 5);
        assert_eq!(num_scales(11, 11), 1);
        // The smaller side decides, whichever axis it is.
        assert_eq!(num_scales(175, 400), 4);
        assert_eq!(num_scales(400, 175), 4);
    }

    #[test]
    fn only_a_shortened_pyramid_renormalizes_its_weights() {
        assert_eq!(scale_weights(MAX_SCALES), WEIGHTS);
        for scales in 1..MAX_SCALES {
            let weights = scale_weights(scales);
            assert_eq!(weights.len(), scales);
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "{scales} scales sum to {sum}");
        }
    }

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

    #[test]
    fn single_scale_matches_plain_ssim() {
        // An image too small to downsample collapses MS-SSIM to one full-SSIM
        // scale, which must equal `ssim` exactly.
        let reference = solid_srgb8(16, 16, 100);
        let distorted = solid_srgb8(16, 16, 120);
        assert_eq!(num_scales(16, 16), 1);
        let ms = msssim(&reference, &distorted, MsssimOptions::default()).unwrap();
        let plain =
            crate::ssim::ssim(&reference, &distorted, crate::ssim::SsimOptions::default()).unwrap();
        assert!((ms - plain).abs() < 1e-12, "ms={ms}, plain={plain}");
    }

    #[test]
    fn distortion_lowers_the_score() {
        let reference = solid_srgb8(64, 64, 128);
        let mut data = vec![128u8; 64 * 64 * 3];
        for (i, sample) in data.iter_mut().enumerate() {
            if i % 7 == 0 {
                *sample = 170;
            }
        }
        let distorted = Image::srgb8(64, 64, data).unwrap();
        let score = msssim(&reference, &distorted, MsssimOptions::default()).unwrap();
        assert!(score < 1.0, "distorted image scored {score}");
    }

    #[test]
    fn image_below_window_is_rejected() {
        let img = Image::srgb8(10, 10, vec![0; 10 * 10 * 3]).unwrap();
        let err = msssim(&img, &img, MsssimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::ImageTooSmall(10, 10, 11)));
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let a = Image::srgb8(16, 16, vec![0; 16 * 16 * 3]).unwrap();
        let b = Image::srgb8(16, 12, vec![0; 16 * 12 * 3]).unwrap();
        let err = msssim(&a, &b, MsssimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::DimensionMismatch { .. }));
    }
}
