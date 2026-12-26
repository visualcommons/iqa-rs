//! Structural similarity index (SSIM).
//!
//! SSIM is a native implementation of the metric introduced by Wang, Bovik,
//! Sheikh, and Simoncelli (2004). It slides an 11x11 Gaussian window (σ = 1.5)
//! over the image, computes a structural similarity value at every fully
//! covered position, and reports the mean of that map (the *mean SSIM*, or
//! MSSIM). Scores lie in `(-1, 1]`, higher is better; pixel-identical images
//! score exactly `1.0`.
//!
//! Each window contributes
//! `((2 μx μy + C1)(2 σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))`, where the
//! means, variances, and covariance are all weighted by the same Gaussian
//! window and the stabilizing constants are `C1 = (K1·L)²`, `C2 = (K2·L)²` with
//! `K1 = 0.01`, `K2 = 0.03`, and `L` the dynamic range of the bit depth.
//!
//! Each image must be at least 11x11 — the window has to fit at least once.

use crate::color::ColorSpace;
use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Side length of the (square) Gaussian window.
pub(crate) const WINDOW: usize = 11;
/// Standard deviation of the Gaussian window, in pixels.
const SIGMA: f64 = 1.5;
/// First stabilizing constant coefficient (`C1 = (K1·L)²`).
pub(crate) const K1: f64 = 0.01;
/// Second stabilizing constant coefficient (`C2 = (K2·L)²`).
pub(crate) const K2: f64 = 0.03;

/// Which signal SSIM is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SsimMode {
    /// SSIM computed independently for the R, G, and B channels, then averaged.
    ///
    /// For grayscale images this is simply the single-channel SSIM.
    #[default]
    RgbAveraged,
    /// SSIM of Rec.709 luma (`0.2126 R + 0.7152 G + 0.0722 B`).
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

impl SsimMode {
    /// The luma weights of this mode, or `None` if it does not use luma.
    pub(crate) fn luma_weights(
        self,
        color: ColorSpace,
        metric: &'static str,
    ) -> Result<Option<[f64; 3]>> {
        match self {
            Self::RgbAveraged => Ok(None),
            Self::Luma => Ok(Some(color.primaries().luma_weights())),
            Self::Luma709 => color.luma709_weights(metric).map(Some),
        }
    }
}

/// Options controlling an SSIM computation.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct SsimOptions {
    /// The signal SSIM is computed over.
    pub mode: SsimMode,
}

impl SsimOptions {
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

/// Computes the mean SSIM between `reference` and `distorted`.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
/// The score ranges over `(-1, 1]`; higher is better, and pixel-identical
/// images score exactly `1.0`. Each image must be at least 11x11 (the size of
/// the Gaussian window).
///
/// # Assumed input
///
/// - **Value range:** any full-range signal. `L` is the largest sample of the
///   declared bit depth, or `1.0` for floating point (Wang, Bovik, Sheikh &
///   Simoncelli, *"Image Quality Assessment: From Error Visibility to Structural
///   Similarity"*, IEEE TIP 2004, equation 7).
/// - **Encoding:** any transfer function; the samples are scored as they are.
///   The evidence that the score follows perceived quality is for SDR images. On
///   PQ or HLG the score compares code values and is not a perceptual HDR score.
/// - **Color:** any primaries. The metric is defined for one gray plane, and the
///   modes say how a color image becomes one: the authors use luma.
/// - **Viewing conditions:** none are fixed, but the window size implies a scale.
///   For viewing from 3 to 5 image heights, the authors [advise] averaging and
///   downsampling the image to about 256 pixels first. This implementation does
///   not do that, like their `ssim_index.m`.
/// - **Alpha** is ignored.
///
/// [advise]: https://ece.uwaterloo.ca/~z70wang/research/ssim/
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
/// use iqa::{Image, SsimOptions, ssim};
///
/// let reference = Image::srgb8(11, 11, vec![128; 11 * 11 * 3])?;
/// let distorted = Image::srgb8(11, 11, vec![130; 11 * 11 * 3])?;
/// let score = ssim(&reference, &distorted, SsimOptions::default())?;
/// assert!(score <= 1.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, SsimOptions, ssim};
///
/// let rgb = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let gray = Image::gray8(11, 11, vec![0; 11 * 11])?;
/// let _ = ssim(&rgb, &gray, SsimOptions::default()); // channel mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// ```compile_fail
/// use iqa::{Image, SsimOptions, ssim};
///
/// let eight = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let sixteen = Image::srgb16(11, 11, vec![0; 11 * 11 * 3])?;
/// let _ = ssim(&eight, &sixteen, SsimOptions::default()); // bit-depth mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn ssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: SsimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let luma = opts.mode.luma_weights(reference.color_space(), "SSIM")?;
    reference.check_min_size(WINDOW as u32)?;

    let (width, height) = reference.dimensions();
    let window = gaussian_window();
    let l = reference.max_value();
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);

    let score = match luma {
        None => {
            let channels = reference.color_channels();
            let total: f64 = (0..channels)
                .map(|c| {
                    ssim_map_mean(
                        width,
                        height,
                        &window,
                        c1,
                        c2,
                        |x, y| reference.sample_at(x, y, c),
                        |x, y| distorted.sample_at(x, y, c),
                    )
                })
                .sum();
            total / channels as f64
        }
        Some(weights) => ssim_map_mean(
            width,
            height,
            &window,
            c1,
            c2,
            |x, y| reference.luma_at(x, y, weights),
            |x, y| distorted.luma_at(x, y, weights),
        ),
    };

    Ok(score)
}

/// Builds the normalized 11x11 Gaussian window (weights sum to 1.0).
///
/// The iteration order is fixed, so the weights are bit-identical on every
/// run — the determinism the metric guarantees depends on it.
pub(crate) fn gaussian_window() -> [[f64; WINDOW]; WINDOW] {
    let center = (WINDOW as f64 - 1.0) / 2.0;
    let mut window = [[0.0f64; WINDOW]; WINDOW];
    let mut sum = 0.0;
    for (j, row) in window.iter_mut().enumerate() {
        for (i, w) in row.iter_mut().enumerate() {
            let dx = i as f64 - center;
            let dy = j as f64 - center;
            // `2σ²` is grouped as `2 * (σ * σ)` (a bit-identical regrouping) so
            // each operator is independently meaningful: written flat as
            // `2.0 * SIGMA * SIGMA`, swapping the last `*` for `+` yields the
            // same 4.5 at σ = 1.5, an equivalent mutation no test could catch.
            *w = (-(dx * dx + dy * dy) / (2.0 * (SIGMA * SIGMA))).exp();
            sum += *w;
        }
    }
    for row in &mut window {
        for w in row {
            *w /= sum;
        }
    }
    window
}

/// Mean of the SSIM map over every fully covered window position.
///
/// `a` and `b` sample the signal (one channel, or luma) of the reference and
/// distorted images at a pixel. The result is bit-identical to the first
/// component of [`ssim_cs_map_means`], which this delegates to. The
/// minimum-dimension check in [`ssim`] guarantees at least one position.
fn ssim_map_mean(
    width: u32,
    height: u32,
    window: &[[f64; WINDOW]; WINDOW],
    c1: f64,
    c2: f64,
    a: impl Fn(u32, u32) -> f64,
    b: impl Fn(u32, u32) -> f64,
) -> f64 {
    ssim_cs_map_means(width, height, window, c1, c2, a, b).0
}

/// Means of the full-SSIM map and the contrast-structure (`cs`) map over every
/// fully covered window position, returned as `(full_ssim_mean, cs_mean)`.
///
/// MS-SSIM needs the contrast-structure term
/// `cs = (2σxy + C2) / (σx² + σy² + C2)` on its own — separate from the full
/// SSIM, which also folds in the luminance term — so this exposes both in a
/// single pass. The full-SSIM mean is bit-identical to what [`ssim_map_mean`]
/// returns. Positions are visited in a fixed row-major order, so the
/// accumulation — and hence the result — is deterministic.
pub(crate) fn ssim_cs_map_means(
    width: u32,
    height: u32,
    window: &[[f64; WINDOW]; WINDOW],
    c1: f64,
    c2: f64,
    a: impl Fn(u32, u32) -> f64,
    b: impl Fn(u32, u32) -> f64,
) -> (f64, f64) {
    let (full, cs, map_w, map_h) = ssim_cs_maps(width, height, window, c1, c2, a, b);
    let count = (map_w * map_h) as f64;
    // `full`/`cs` are filled in the same row-major order this used to accumulate
    // in, and `Iterator::sum` for `f64` folds left-to-right, so the means stay
    // bit-identical to the original single-pass form.
    (
        full.iter().sum::<f64>() / count,
        cs.iter().sum::<f64>() / count,
    )
}

/// Full-SSIM and contrast-structure (`cs`) values at *every* fully covered
/// window position, returned as `(full_map, cs_map, map_width, map_height)`.
///
/// Both maps are row-major and `map_width * map_height` long, where
/// `map_width = width - 10` and `map_height = height - 10` (one entry per
/// position where the 11x11 window fits — the `'valid'` region). This is the
/// per-position form that [`ssim_cs_map_means`] averages; IW-SSIM needs the maps
/// themselves to pool them by an information-content weight rather than
/// uniformly. Positions are visited in a fixed row-major order, so the maps are
/// deterministic.
pub(crate) fn ssim_cs_maps(
    width: u32,
    height: u32,
    window: &[[f64; WINDOW]; WINDOW],
    c1: f64,
    c2: f64,
    a: impl Fn(u32, u32) -> f64,
    b: impl Fn(u32, u32) -> f64,
) -> (Vec<f64>, Vec<f64>, usize, usize) {
    let (map_w, map_h) = map_size(width, height);
    let mut full = Vec::with_capacity(map_w * map_h);
    let mut cs = Vec::with_capacity(map_w * map_h);
    for y0 in 0..map_h {
        for x0 in 0..map_w {
            let (f, c) = ssim_at(window, c1, c2, x0 as u32, y0 as u32, &a, &b);
            full.push(f);
            cs.push(c);
        }
    }
    (full, cs, map_w, map_h)
}

/// Width and height of the map of fully covered window positions.
///
/// They are `usize` because their product passes `u32::MAX` for images from
/// about 65,546 pixels square. It always fits `usize`: it is smaller than the
/// pixel count, which image construction has checked.
fn map_size(width: u32, height: u32) -> (usize, usize) {
    let positions = |side: u32| side as usize - WINDOW + 1;
    (positions(width), positions(height))
}

/// Full SSIM and its contrast-structure term `cs` at the single window whose
/// top-left corner is `(x0, y0)`, returned as `(full, cs)`.
///
/// Two passes: the first accumulates the Gaussian-weighted means, the second
/// the weighted variances and covariance from deviations about those means.
/// The deviation form keeps the variance terms at exactly zero for identical
/// input, so an identical pair scores exactly `1.0` even at 16-bit, which the
/// algebraically equivalent `E[x²] − E[x]²` form would not. The full SSIM is
/// computed as one fraction (not `luminance * cs`) to keep its value
/// bit-identical to the original single-term form.
fn ssim_at<A, B>(
    window: &[[f64; WINDOW]; WINDOW],
    c1: f64,
    c2: f64,
    x0: u32,
    y0: u32,
    a: &A,
    b: &B,
) -> (f64, f64)
where
    A: Fn(u32, u32) -> f64,
    B: Fn(u32, u32) -> f64,
{
    let mut mu_x = 0.0;
    let mut mu_y = 0.0;
    for (j, row) in window.iter().enumerate() {
        for (i, &w) in row.iter().enumerate() {
            let x = x0 + i as u32;
            let y = y0 + j as u32;
            mu_x += w * a(x, y);
            mu_y += w * b(x, y);
        }
    }

    let mut var_x = 0.0;
    let mut var_y = 0.0;
    let mut cov = 0.0;
    for (j, row) in window.iter().enumerate() {
        for (i, &w) in row.iter().enumerate() {
            let x = x0 + i as u32;
            let y = y0 + j as u32;
            let dx = a(x, y) - mu_x;
            let dy = b(x, y) - mu_y;
            var_x += w * (dx * dx);
            var_y += w * (dy * dy);
            cov += w * (dx * dy);
        }
    }

    // The products are grouped so that swapping the two images — which swaps
    // `mu_x`/`mu_y` and `dx`/`dy` — leaves every term bit-identical, making the
    // metric exactly symmetric rather than symmetric up to rounding.
    let full = ((2.0 * (mu_x * mu_y) + c1) * (2.0 * cov + c2))
        / ((mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2));
    let cs = (2.0 * cov + c2) / (var_x + var_y + c2);
    (full, cs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::image::Image;

    /// An 11x11 solid sRGB image filled with `value` in every color channel.
    fn solid_srgb8(value: u8) -> Image<crate::format::Rgb8> {
        Image::srgb8(11, 11, vec![value; 11 * 11 * 3]).unwrap()
    }

    #[test]
    fn map_size_counts_window_positions() {
        assert_eq!(map_size(11, 11), (1, 1));
        assert_eq!(map_size(20, 30), (10, 20));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn map_size_does_not_wrap_past_u32() {
        // 65,536 positions per side: their count is 2^32, which is 0 in `u32`.
        let (w, h) = map_size(65_546, 65_546);
        assert_eq!(w * h, 1 << 32);
    }

    #[test]
    fn identical_images_are_one() {
        let img = solid_srgb8(100);
        let score = ssim(&img, &img, SsimOptions::default()).unwrap();
        assert!((score - 1.0).abs() < 1e-12, "expected 1.0, got {score}");
    }

    #[test]
    fn gaussian_window_sums_to_one_and_is_symmetric() {
        let window = gaussian_window();
        let sum: f64 = window.iter().flatten().sum();
        assert!((sum - 1.0).abs() < 1e-12, "window sum was {sum}");
        // Symmetric about both axes, with the maximum at the center.
        for j in 0..WINDOW {
            for i in 0..WINDOW {
                assert!((window[j][i] - window[i][j]).abs() < 1e-18);
                assert!(window[5][5] >= window[j][i]);
            }
        }
    }

    #[test]
    fn solid_offset_matches_closed_form() {
        // With both images uniform, every window has zero variance and
        // covariance, so SSIM collapses to (2ab + C1) / (a² + b² + C1).
        let reference = solid_srgb8(100);
        let distorted = solid_srgb8(120);
        let score = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        let c1 = (K1 * 255.0_f64).powi(2);
        let expected = (2.0 * 100.0 * 120.0 + c1) / (100.0 * 100.0 + 120.0 * 120.0 + c1);
        assert!(
            (score - expected).abs() < 1e-9,
            "got {score}, want {expected}"
        );
    }

    #[test]
    fn distortion_lowers_the_score() {
        let reference = solid_srgb8(128);
        let mut data = vec![128u8; 11 * 11 * 3];
        for (i, sample) in data.iter_mut().enumerate() {
            if i % 7 == 0 {
                *sample = 160;
            }
        }
        let distorted = Image::srgb8(11, 11, data).unwrap();
        let score = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        assert!(score < 1.0, "distorted image scored {score}");
    }

    #[test]
    fn luma_weights_blue_channel_lightly() {
        // Distort only blue: Luma709 weights it at 0.0722, so its score stays
        // closer to 1.0 than the channel-averaged result.
        let reference = solid_srgb8(128);
        let mut data = vec![128u8; 11 * 11 * 3];
        for px in data.chunks_mut(3) {
            px[2] = 180; // blue channel
        }
        let distorted = Image::srgb8(11, 11, data).unwrap();
        let rgb = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        let luma = ssim(
            &reference,
            &distorted,
            SsimOptions::new().with_mode(SsimMode::Luma709),
        )
        .unwrap();
        assert!(luma > rgb, "rgb={rgb}, luma={luma}");
    }

    #[test]
    fn image_below_window_is_rejected() {
        let img = Image::srgb8(10, 10, vec![0; 10 * 10 * 3]).unwrap();
        let err = ssim(&img, &img, SsimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::ImageTooSmall(10, 10, 11)));
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let a = Image::srgb8(11, 11, vec![0; 11 * 11 * 3]).unwrap();
        let b = Image::srgb8(12, 11, vec![0; 12 * 11 * 3]).unwrap();
        let err = ssim(&a, &b, SsimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::DimensionMismatch { .. }));
    }
}
