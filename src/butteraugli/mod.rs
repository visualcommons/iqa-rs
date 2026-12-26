//! Butteraugli, a perceptual full-reference metric.
//!
//! This binds Google libjxl's Butteraugli comparator via FFI rather than
//! reimplementing it in Rust, keeping results faithful to upstream. The C++
//! sources are vendored under `third_party/` and compiled by `build.rs`,
//! sharing the libjxl subset that the [`ssimulacra2`](crate::ssimulacra2)
//! metric also uses.

mod ffi;

use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Minimum width and height the reference implementation accepts.
const MIN_DIMENSION: u32 = 8;

/// Tuning parameters for [`butteraugli`].
///
/// The defaults match libjxl's own (`intensity_target = 80`,
/// `hf_asymmetry = 1.0`) together with Butteraugli's canonical `pnorm = 3.0`,
/// so [`ButteraugliOptions::default`] reproduces a standard Butteraugli score.
///
/// Every field must be finite and greater than zero; [`butteraugli`] returns
/// [`Error::InvalidOption`] otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ButteraugliOptions {
    /// Display luminance, in nits, that an input value of `1.0` maps to. libjxl
    /// uses `80.0`; raising it models a brighter viewing environment and makes
    /// the metric more sensitive to differences in dark regions.
    pub intensity_target: f32,

    /// Multiplier penalizing newly introduced high-frequency artifacts over
    /// blurred-away detail. `1.0` is neutral (symmetric).
    pub hf_asymmetry: f32,

    /// Exponent used to pool the per-pixel difference map into a single score.
    /// `3.0` is the conventional "Butteraugli 3-norm"; larger values weight the
    /// worst regions more heavily (approaching the max-norm). The default `3.0`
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
            intensity_target: 80.0,
            hf_asymmetry: 1.0,
            pnorm: 3.0,
        }
    }

    /// Sets [`intensity_target`](Self::intensity_target), in nits.
    pub const fn with_intensity_target(mut self, intensity_target: f32) -> Self {
        self.intensity_target = intensity_target;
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
        Error::check_positive("intensity_target", self.intensity_target.into())?;
        Error::check_positive("hf_asymmetry", self.hf_asymmetry.into())?;
        Error::check_positive("pnorm", self.pnorm)
    }
}

/// Computes the Butteraugli distance between `reference` and `distorted`.
///
/// The distance is `0.0` for identical images and grows with perceived
/// difference (**lower is better**); a value near `1.0` corresponds roughly to
/// a just-noticeable difference. Each image is an `&Image` or an [`ImageView`].
/// Both share the pixel format `F`, so a difference in channel layout or sample
/// type is rejected by the compiler rather than at run time. An alpha channel,
/// if present, is ignored. Each image must be at least 8x8. See
/// [`ButteraugliOptions`] for tuning.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color
///   space.
/// - [`Error::UnsupportedColor`] if they are not sRGB, or if they state a peak
///   luminance other than [`ButteraugliOptions::intensity_target`].
/// - [`Error::SampleOutOfRange`] if a floating-point color sample is negative or
///   above 65,504, the largest 16-bit float. A single such sample can ruin the
///   score of the whole image. Clamp small undershoots, such as those of a
///   sharpening resize filter, to zero.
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
/// - The sRGB color transform cannot be set up, which in practice also means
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
    reference.check_pair(&distorted, "Butteraugli")?;
    reference.check_min_size(MIN_DIMENSION)?;
    let (width, height) = reference.dimensions();
    ffi::check_size(width, height)?;
    opts.validate()?;
    // Both state how bright a full-scale sample is, so they must agree.
    let peak = reference.color_space().peak_luminance();
    if peak.is_some_and(|peak| peak != opts.intensity_target) {
        return Err(Error::UnsupportedColor {
            metric: "Butteraugli",
            reason: "the stated peak luminance differs from the `intensity_target` option",
        });
    }
    reference.check_native_range("Butteraugli")?;
    distorted.check_native_range("Butteraugli")?;

    let orig = reference.to_rgb_f32_normalized();
    let dist = distorted.to_rgb_f32_normalized();
    ffi::compute(
        &orig,
        &dist,
        width,
        height,
        opts.intensity_target,
        opts.hf_asymmetry,
        opts.pnorm,
    )
}
