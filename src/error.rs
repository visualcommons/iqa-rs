//! Error type shared across all metrics.

use crate::color::ColorSpace;
use crate::image::BitDepth;

/// Errors produced when describing or constructing images, or computing metrics.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The two images passed to a metric have different dimensions.
    #[error("dimension mismatch: {a:?} vs {b:?}")]
    DimensionMismatch {
        /// Dimensions of the first (reference) image, as `(width, height)`.
        a: (u32, u32),
        /// Dimensions of the second (distorted) image, as `(width, height)`.
        b: (u32, u32),
    },

    /// The two images passed to a metric declare different bit depths.
    #[error("bit depth mismatch: {a:?} vs {b:?}")]
    BitDepthMismatch {
        /// Bit depth of the first (reference) image.
        a: BitDepth,
        /// Bit depth of the second (distorted) image.
        b: BitDepth,
    },

    /// The two images passed to a metric declare different color spaces.
    #[error("color mismatch: {a:?} vs {b:?}")]
    ColorMismatch {
        /// Color space of the first (reference) image.
        a: Box<ColorSpace>,
        /// Color space of the second (distorted) image.
        b: Box<ColorSpace>,
    },

    /// The metric is not defined for, or does not yet handle, the color the
    /// images declare.
    #[error("{metric} cannot score this color: {reason}")]
    UnsupportedColor {
        /// Name of the metric.
        metric: &'static str,
        /// What about the color it cannot handle.
        reason: &'static str,
    },

    /// A color space was described in a way no color space can be.
    #[error("invalid color: {reason}")]
    InvalidColor {
        /// The rule the description breaks.
        reason: &'static str,
    },

    /// An ITU-T H.273 code point does not lead to a color this crate supports.
    #[error("H.273 {name} {code} cannot be used: {reason}")]
    UnsupportedCodePoint {
        /// What the code point describes, such as the color primaries.
        name: &'static str,
        /// The rejected code point.
        code: u16,
        /// Why it cannot be used.
        reason: &'static str,
    },

    /// The signal is limited-range, which no metric accepts. Expand it to full
    /// range first.
    #[error("limited-range signals are not supported; expand to full range first")]
    LimitedRange,

    /// The declared bit depth does not fit the sample type.
    #[error("bit depth {0:?} does not fit the sample type")]
    InvalidBitDepth(BitDepth),

    /// A sample exceeds its declared bit depth, is not a finite number, or is
    /// floating-point alpha outside `0.0..=1.0`.
    #[error("sample {index} is {value}, which is not valid at bit depth {bit_depth:?}")]
    InvalidSample {
        /// Position of the first such sample in the buffer.
        index: usize,
        /// The rejected value.
        value: f64,
        /// The declared bit depth.
        bit_depth: BitDepth,
    },

    /// A floating-point color sample is valid, but outside the range in which the
    /// metric gives a meaningful score.
    #[error("{metric} cannot score sample {index}, which is {value}: it must be from 0 to {max}")]
    SampleOutOfRange {
        /// Name of the metric.
        metric: &'static str,
        /// Position of the first such sample in the buffer.
        index: usize,
        /// The rejected value.
        value: f64,
        /// The largest value the metric accepts. The smallest is zero.
        max: f64,
    },

    /// An image has no pixels.
    #[error("image has no pixels: {0}x{1}")]
    EmptyImage(u32, u32),

    /// An image is smaller than the minimum a metric can process.
    #[error("image too small: {0}x{1}, minimum is {2}x{2}")]
    ImageTooSmall(u32, u32, u32),

    /// An image is larger than can be addressed, either in memory or by the
    /// native libjxl code behind SSIMULACRA2 and Butteraugli.
    #[error("image too large: {0}x{1}")]
    ImageTooLarge(u32, u32),

    /// A metric option or color parameter is outside its valid range.
    #[error("invalid {name}: {value}, must be finite and greater than zero")]
    InvalidOption {
        /// Name of the rejected option or parameter.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },

    /// A metric option is outside its valid range, which is not just that of
    /// [`InvalidOption`](Self::InvalidOption).
    #[error("invalid {name}: {value}, must be {rule}")]
    OptionOutOfRange {
        /// Name of the rejected option.
        name: &'static str,
        /// The rejected value.
        value: f64,
        /// The values that are valid.
        rule: &'static str,
    },

    /// A sample buffer's length does not match the declared dimensions.
    #[error("buffer size mismatch: expected {expected} samples, got {actual}")]
    BufferSize {
        /// Number of samples the dimensions and format require.
        expected: usize,
        /// Number of samples actually provided.
        actual: usize,
    },

    /// The native SSIMULACRA2 implementation reported a failure.
    #[error("ssimulacra2 computation failed")]
    Ssimulacra2Failed,

    /// The native Butteraugli implementation reported a failure.
    #[error("butteraugli computation failed")]
    ButteraugliFailed,
}

impl Error {
    /// Returns [`Error::InvalidOption`] unless `value` is finite and positive.
    pub(crate) fn check_positive(name: &'static str, value: f64) -> Result<()> {
        if value.is_finite() && value > 0.0 {
            Ok(())
        } else {
            Err(Self::InvalidOption { name, value })
        }
    }

    /// Returns [`Error::OptionOutOfRange`] with `rule` unless `valid`.
    #[allow(dead_code, reason = "used only by CVVDP")]
    pub(crate) fn check_range(
        name: &'static str,
        value: f64,
        valid: bool,
        rule: &'static str,
    ) -> Result<()> {
        if valid {
            Ok(())
        } else {
            Err(Self::OptionOutOfRange { name, value, rule })
        }
    }
}

/// Convenience alias for results returned by this crate.
pub type Result<T> = std::result::Result<T, Error>;
