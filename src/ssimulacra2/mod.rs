//! SSIMULACRA2, a perceptual full-reference metric.
//!
//! This binds the original C++ reference implementation
//! ([cloudinary/ssimulacra2]) via FFI rather than reimplementing it in Rust,
//! keeping results faithful to upstream. The C++ sources are vendored as git
//! submodules under `third_party/` and compiled by `build.rs`.
//!
//! [cloudinary/ssimulacra2]: https://github.com/cloudinary/ssimulacra2

mod ffi;

use crate::color::TransferFunction;
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Minimum width and height the reference implementation accepts.
const MIN_DIMENSION: u32 = 8;

/// The metric's name in errors.
const METRIC: &str = "SSIMULACRA2";

/// Computes the SSIMULACRA2 score between `reference` and `distorted`.
///
/// The score ranges up to `100` (mathematically lossless) and is unbounded
/// below; higher is better. Each image is an `&Image` or an [`ImageView`]. Both
/// share the pixel format `F`, so a difference in channel layout or sample type
/// is rejected by the compiler rather than at run time. Each image must be at least
/// 8x8.
///
/// # Assumed input
///
/// - **Value range:** full scale is the white of the image. It is not tied to a
///   luminance, so a stated peak luminance does not change the score.
/// - **Encoding:** SDR. The weights were tuned on the CID22, TID2013, KADID-10k, and
///   KonFiG-IQA data sets (`ssimulacra2.cc`), which are SDR. PQ and HLG are refused.
/// - **Color:** any primaries libjxl can convert. As the reference tool does, it
///   converts the image to linear sRGB, adapts a white other than D65 with the
///   linear Bradford transform, and keeps colors outside the sRGB gamut as
///   negative light. `Bt709` is decoded with the inverse of its camera curve.
/// - **Alpha:** images with a pixel that is not opaque are blended with a dark and
///   a bright gray, 0.1 and 0.9 of full scale in the declared encoding, and the
///   lower of the two scores is returned. That is what the reference tool does
///   (`ssimulacra2_main.cc`).
/// - **Viewing conditions:** a normal viewing distance at a scale of 1:1, as the
///   reference's README describes its score bands.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color
///   space.
/// - [`Error::UnsupportedColor`] for PQ and HLG, and for color libjxl cannot
///   convert: a chromaticity coordinate of exactly zero, which the green of ACES
///   AP0 has, or one beyond about ±2.097; a white with a coordinate below 0 or
///   above 1; or a gamma below 1 or above 8192. A few colors close to these limits
///   are refused too. Extreme colors may make libjxl print messages to standard
///   error, whether they are refused or scored.
/// - [`Error::SampleOutOfRange`] if a floating-point color sample is negative or
///   above the limit: 65,504 (the largest 16-bit float) for sRGB, and otherwise the
///   sample that decodes to 65,504 times full scale, for example 107 in Display P3.
///   A single such sample can ruin the score of the whole image. Clamp small
///   undershoots, such as those of a sharpening resize filter, to zero. Convert
///   extended sRGB, whose negative samples stand for colors outside its gamut, to
///   primaries that contain them.
/// - [`Error::ImageTooSmall`] if either dimension is below 8 pixels.
/// - [`Error::ImageTooLarge`] if the native implementation cannot address an
///   image of this size.
/// - [`Error::Ssimulacra2Failed`] if the native implementation reports failure,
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
/// use iqa::{Image, ssimulacra2};
///
/// let reference = Image::srgb8(8, 8, vec![128; 192])?;
/// let distorted = Image::srgb8(8, 8, vec![130; 192])?;
/// let score = ssimulacra2(&reference, &distorted)?;
/// assert!(score <= 100.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, ssimulacra2};
///
/// let rgb = Image::srgb8(8, 8, vec![0; 192])?;
/// let gray = Image::gray8(8, 8, vec![0; 64])?;
/// let _ = ssimulacra2(&rgb, &gray); // mismatched formats
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn ssimulacra2<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let color = reference.color_space();
    if matches!(
        color.transfer(),
        TransferFunction::Pq | TransferFunction::Hlg
    ) {
        return Err(Error::UnsupportedColor {
            metric: METRIC,
            reason: "it was tuned on SDR images, so PQ and HLG have no meaningful score",
        });
    }
    reference.check_min_size(MIN_DIMENSION)?;
    let (width, height) = reference.dimensions();
    ffi::check_size(width, height)?;
    reference.check_native_range(METRIC)?;
    distorted.check_native_range(METRIC)?;

    let [orig, dist] = reference.to_native_pair(distorted);
    ffi::compute(&orig, &dist, (width, height), color)
}
