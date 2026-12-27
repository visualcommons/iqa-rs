//! Butteraugli, a perceptual full-reference metric.
//!
//! This binds Google libjxl's Butteraugli comparator via FFI rather than
//! reimplementing it in Rust, keeping results faithful to upstream. The C++
//! sources are vendored under `third_party/` and compiled by `build.rs`,
//! sharing the libjxl subset that the [`ssimulacra2`](crate::ssimulacra2())
//! metric also uses.

mod ffi;

use crate::color::{ColorSpace, TransferFunction};
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Minimum width and height the reference implementation accepts.
const MIN_DIMENSION: u32 = 8;

/// The metric's name in errors.
const METRIC: &str = "Butteraugli";

/// libjxl's default intensity target, in nits.
const DEFAULT_INTENSITY_TARGET: f32 = 80.0;

/// Tuning parameters for [`butteraugli`].
///
/// The defaults match libjxl's own (80 nits for SDR, `hf_asymmetry = 1.0`)
/// together with the `pnorm = 3.0` that libjxl's tools use, so
/// [`ButteraugliOptions::default`] gives what `butteraugli_main` prints as the 3-norm.
///
/// Every number must be finite and greater than zero; [`butteraugli`] returns
/// [`Error::InvalidOption`] otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ButteraugliOptions {
    /// Display luminance, in nits, of a full-scale sample. Raising it models a
    /// brighter display and makes the metric more sensitive to differences in dark
    /// regions.
    ///
    /// With `None`, the default, it is the luminance the images state, which PQ
    /// fixes at 10,000. SDR images that state none get libjxl's default of 80. HLG
    /// images that state none are refused: how they look depends on it.
    ///
    /// If the images state a luminance too, the two must be equal.
    pub intensity_target: Option<f32>,

    /// Multiplier penalizing newly introduced high-frequency artifacts over
    /// blurred-away detail. `1.0` is neutral (symmetric).
    pub hf_asymmetry: f32,

    /// Exponent `p` used to pool the per-pixel difference map into a single score: the
    /// mean of its norms with the exponents `p`, `2p`, and `4p`. libjxl calls that the
    /// "3-norm" for `3.0`, although it is the mean of the 3-, 6-, and 12-norms. Larger
    /// values weight the worst regions more heavily (approaching the max-norm). The default `3.0`
    /// uses libjxl's optimized pooling path; other values fall back to a slower
    /// scalar one.
    pub pnorm: f64,
}

impl Default for ButteraugliOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ButteraugliOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            intensity_target: None,
            hf_asymmetry: 1.0,
            pnorm: 3.0,
        }
    }

    /// Sets [`intensity_target`](Self::intensity_target), in nits.
    pub const fn with_intensity_target(mut self, intensity_target: f32) -> Self {
        self.intensity_target = Some(intensity_target);
        self
    }

    /// Sets [`hf_asymmetry`](Self::hf_asymmetry).
    pub const fn with_hf_asymmetry(mut self, hf_asymmetry: f32) -> Self {
        self.hf_asymmetry = hf_asymmetry;
        self
    }

    /// Sets [`pnorm`](Self::pnorm).
    pub const fn with_pnorm(mut self, pnorm: f64) -> Self {
        self.pnorm = pnorm;
        self
    }

    /// Rejects values the metric is not defined for: it multiplies by
    /// `intensity_target` and divides by `hf_asymmetry` and `pnorm`.
    fn validate(&self) -> Result<()> {
        if let Some(target) = self.intensity_target {
            Error::check_positive("intensity_target", target.into())?;
        }
        Error::check_positive("hf_asymmetry", self.hf_asymmetry.into())?;
        Error::check_positive("pnorm", self.pnorm)
    }

    /// The one intensity target of the images and the metric.
    fn resolve_intensity_target(&self, color: ColorSpace) -> Result<f32> {
        let refuse = |reason| {
            Err(Error::UnsupportedColor {
                metric: METRIC,
                reason,
            })
        };
        match (color.peak_luminance(), self.intensity_target) {
            (Some(stated), Some(target)) if stated != target => {
                refuse("the stated peak luminance differs from the `intensity_target` option")
            }
            (Some(target), _) | (None, Some(target)) => Ok(target),
            (None, None) if color.transfer() == TransferFunction::Hlg => refuse(
                "HLG needs the peak luminance of the display, from the color space or the \
                 `intensity_target` option",
            ),
            (None, None) => Ok(DEFAULT_INTENSITY_TARGET),
        }
    }
}

/// Computes the Butteraugli distance between `reference` and `distorted`.
///
/// The distance is `0.0` for identical images and grows with perceived
/// difference (**lower is better**); libjxl's
/// thresholds for a visible difference are for the largest local difference, not for this
/// score, which is an average over the image. Each image is an `&Image` or an [`ImageView`].
/// Both share the pixel format `F`, so a difference in channel layout or sample
/// type is rejected by the compiler rather than at run time. Each image must be at
/// least 8x8. See [`ButteraugliOptions`] for tuning.
///
/// # Assumed input
///
/// - **Value range:** full scale is
///   [`intensity_target`](ButteraugliOptions::intensity_target) nits. The images and
///   the metric share that one value.
/// - **Encoding:** SDR, PQ, or HLG. PQ is absolute (SMPTE ST 2084). HLG is shown on
///   a display of the intensity target, with the extended system gamma of ITU-R
///   BT.2390 that libjxl uses: `1.2 · 1.111^log2(target / 1000)`. `Bt709` is decoded
///   with the inverse of its camera curve.
/// - **Color:** any primaries libjxl can convert. As the reference tool does, it
///   converts the image to linear sRGB, adapts a white other than D65 with the
///   linear Bradford transform, and keeps colors outside the sRGB gamut as
///   negative light.
/// - **Alpha:** images with a pixel that is not opaque are blended with black and
///   with white, and each pixel counts with the larger of its two differences.
///   That is what the reference tool does (`enc_comparator.cc`). libjxl blends in
///   sRGB and clips partly transparent pixels to its gamut and to full scale.
/// - **Viewing conditions:** a display as bright as the intensity target. libjxl
///   states no viewing distance.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color
///   space.
/// - [`Error::UnsupportedColor`] if they state a peak luminance other than
///   [`ButteraugliOptions::intensity_target`], for HLG when neither states one, and
///   for color libjxl cannot convert: a chromaticity coordinate of exactly zero,
///   which the green of ACES AP0 has, or one beyond about ±2.097; a white with a
///   coordinate below 0 or above 1; or a gamma below 1 or above 8192. A few colors
///   close to these limits are refused too. Extreme colors may make libjxl print
///   messages to standard error, whether they are refused or scored.
/// - [`Error::SampleOutOfRange`] if a floating-point color sample is negative or
///   above the limit: 1 for PQ and HLG, 65,504 (the largest 16-bit float) for sRGB,
///   and otherwise the sample that decodes to 65,504 times full scale, for example
///   107 in Display P3. A single such sample can ruin the score of the whole image.
///   Clamp small undershoots, such as those of a sharpening resize filter, to zero.
///   Convert extended sRGB, whose negative samples stand for colors outside its
///   gamut, to primaries that contain them.
/// - [`Error::ImageTooSmall`] if either dimension is below 8 pixels.
/// - [`Error::ImageTooLarge`] if the native implementation cannot address an
///   image of this size.
/// - [`Error::InvalidOption`] if a field of `opts` is not finite and positive.
/// - [`Error::ButteraugliFailed`] if the native implementation reports failure,
///   which includes a C++ exception such as a failed `new`.
///
/// # Aborts
///
/// Some native failures terminate the process and cannot be returned as an
/// error, chiefly because libjxl traps when one of its internal checks fails:
///
/// - Memory for an image plane cannot be allocated. The metric needs many times
///   the memory of the input, so limit the dimensions of untrusted images, or
///   score them in a separate process.
/// - The color transform cannot be set up, which in practice also means
///   that memory ran out.
///
/// As elsewhere in Rust, a failed allocation on the Rust side aborts too.
///
/// # Examples
///
/// ```no_run
/// use iqa::{ButteraugliOptions, Image, butteraugli};
///
/// let reference = Image::srgb8(8, 8, vec![128; 192])?;
/// let distorted = Image::srgb8(8, 8, vec![130; 192])?;
/// let distance = butteraugli(&reference, &distorted, ButteraugliOptions::default())?;
/// assert!(distance >= 0.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{ButteraugliOptions, Image, butteraugli};
///
/// let rgb = Image::srgb8(8, 8, vec![0; 192])?;
/// let gray = Image::gray8(8, 8, vec![0; 64])?;
/// let _ = butteraugli(&rgb, &gray, ButteraugliOptions::default()); // mismatched formats
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn butteraugli<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: ButteraugliOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    reference.check_min_size(MIN_DIMENSION)?;
    let (width, height) = reference.dimensions();
    ffi::check_size(width, height)?;
    opts.validate()?;
    let color = reference.color_space();
    let intensity_target = opts.resolve_intensity_target(color)?;
    reference.check_native_range(METRIC)?;
    distorted.check_native_range(METRIC)?;

    let [orig, dist] = reference.to_native_pair(distorted);
    ffi::compute(
        &orig,
        &dist,
        (width, height),
        color,
        intensity_target,
        opts.hf_asymmetry,
        opts.pnorm,
    )
}
