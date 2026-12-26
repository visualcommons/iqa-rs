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
//! [`ssim`]: crate::ssim

use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;
use crate::ssim::{K1, K2, SsimMode, WINDOW, gaussian_window, ssim_cs_map_means};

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
/// MS-SSIM reuses [`SsimMode`], so the color handling matches [`ssim`](crate::ssim)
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

    let (width, height) = reference.dimensions();
    let l = reference.max_value();
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);

    let score = match luma {
        None => {
            let channels = reference.color_channels();
            let total: f64 = (0..channels)
                .map(|c| {
                    let r = channel_buffer(&reference, c);
                    let d = channel_buffer(&distorted, c);
                    msssim_of_signal(&r, &d, width, height, c1, c2)
                })
                .sum();
            total / channels as f64
        }
        Some(weights) => {
            let r = luma_buffer(&reference, weights);
            let d = luma_buffer(&distorted, weights);
            msssim_of_signal(&r, &d, width, height, c1, c2)
        }
    };

    Ok(score)
}

/// Extracts channel `c` of `img` into a row-major `f64` buffer.
fn channel_buffer<F: PixelFormat>(img: &ImageView<'_, F>, c: usize) -> Vec<f64> {
    let (width, height) = img.dimensions();
    let mut buf = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            buf.push(img.sample_at(x, y, c));
        }
    }
    buf
}

/// Extracts the luma of `img` into a row-major `f64` buffer.
fn luma_buffer<F: PixelFormat>(img: &ImageView<'_, F>, weights: [f64; 3]) -> Vec<f64> {
    let (width, height) = img.dimensions();
    let mut buf = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            buf.push(img.luma_at(x, y, weights));
        }
    }
    buf
}

/// MS-SSIM of one signal (a single channel, or luma), given as row-major `f64`
/// buffers of size `width * height` and the SSIM stabilizing constants.
fn msssim_of_signal(
    reference: &[f64],
    distorted: &[f64],
    width: u32,
    height: u32,
    c1: f64,
    c2: f64,
) -> f64 {
    let window = gaussian_window();
    let scales = num_scales(width, height);
    let weights = scale_weights(scales);

    let mut r = reference.to_vec();
    let mut d = distorted.to_vec();
    let (mut w, mut h) = (width, height);

    let mut product = 1.0;
    for (scale, &weight) in weights.iter().enumerate() {
        let stride = w as usize;
        let (full, cs) = ssim_cs_map_means(
            w,
            h,
            &window,
            c1,
            c2,
            |x, y| r[y as usize * stride + x as usize],
            |x, y| d[y as usize * stride + x as usize],
        );
        // Intermediate scales contribute only the contrast-structure term; the
        // coarsest scale contributes the full SSIM (which folds in luminance).
        let term = if scale == scales - 1 { full } else { cs };
        product *= term.max(TERM_FLOOR).powf(weight);

        if scale + 1 < scales {
            let (rn, nw, nh) = downsample(&r, w, h);
            let (dn, _, _) = downsample(&d, w, h);
            r = rn;
            d = dn;
            w = nw;
            h = nh;
        }
    }
    product
}

/// Number of pyramid scales to use for a `width`×`height` signal: up to
/// [`MAX_SCALES`], as long as the smaller side divided by `2^(scales - 1)` is at
/// least the window.
///
/// This is the reference's own size check, so it divides rounding down although
/// [`downsample`] rounds up: a 175-pixel side would still be 11 pixels at the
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

/// Low-pass-and-decimate one signal by a factor of two: each output sample is
/// the average of a 2x2 block of inputs. Odd sizes round up, and the block that
/// overhangs the edge repeats the last row or column, matching the reference's
/// `imfilter(..., ones(2)/4, 'symmetric', 'same')` followed by `1:2:end`.
fn downsample(src: &[f64], width: u32, height: u32) -> (Vec<f64>, u32, u32) {
    let (nw, nh) = (width.div_ceil(2), height.div_ceil(2));
    let stride = width as usize;
    let (last_x, last_y) = (stride - 1, height as usize - 1);
    let out_stride = nw as usize;
    let mut out = vec![0.0; out_stride * nh as usize];
    for j in 0..nh as usize {
        for i in 0..nw as usize {
            let (x0, y0) = (2 * i, 2 * j);
            let (x1, y1) = ((x0 + 1).min(last_x), (y0 + 1).min(last_y));
            let sum = src[y0 * stride + x0]
                + src[y0 * stride + x1]
                + src[y1 * stride + x0]
                + src[y1 * stride + x1];
            out[j * out_stride + i] = sum / 4.0;
        }
    }
    (out, nw, nh)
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
        let src = [
            1.0, 3.0, 10.0, 20.0, //
            5.0, 7.0, 30.0, 40.0,
        ];
        assert_eq!(downsample(&src, 4, 2), (vec![4.0, 25.0], 2, 1));
    }

    #[test]
    fn downsample_rounds_odd_sizes_up_and_mirrors_the_edge() {
        let src = [
            1.0, 3.0, 10.0, //
            5.0, 7.0, 20.0, //
            2.0, 6.0, 50.0,
        ];
        // The right column averages x = 2 with itself, the bottom row y = 2
        // with itself, and the corner is the source corner alone.
        assert_eq!(downsample(&src, 3, 3), (vec![4.0, 15.0, 4.0, 50.0], 2, 2));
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
