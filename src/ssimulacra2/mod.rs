//! SSIMULACRA2, a perceptual full-reference metric.
//!
//! This binds the original C++ reference implementation
//! ([cloudinary/ssimulacra2]) via FFI rather than reimplementing it in Rust,
//! keeping results faithful to upstream. The C++ sources are vendored as git
//! submodules under `third_party/` and compiled by `build.rs`.
//!
//! [cloudinary/ssimulacra2]: https://github.com/cloudinary/ssimulacra2

mod ffi;

#[cfg(doc)]
use crate::error::Error;
use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Minimum width and height the reference implementation accepts.
const MIN_DIMENSION: u32 = 8;

/// Computes the SSIMULACRA2 score between `reference` and `distorted`.
///
/// The score ranges up to `100` (mathematically lossless) and is unbounded
/// below; higher is better. Each image is an `&Image` or an [`ImageView`]. Both
/// share the pixel format `F`, so a difference in channel layout or sample type
/// is rejected by the compiler rather than at run time. An alpha channel, if
/// present, is ignored. Each image must be at least 8x8.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color
///   space.
/// - [`Error::UnsupportedColor`] if they are not sRGB.
/// - [`Error::SampleOutOfRange`] if a floating-point color sample is negative or
///   above 65,504, the largest 16-bit float. A single such sample can ruin the
///   score of the whole image. Clamp small undershoots, such as those of a
///   sharpening resize filter, to zero.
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
/// - The sRGB color transform cannot be set up, which in practice also means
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
    reference.check_pair(&distorted, "SSIMULACRA2")?;
    reference.check_min_size(MIN_DIMENSION)?;
    let (width, height) = reference.dimensions();
    ffi::check_size(width, height)?;
    reference.check_native_range("SSIMULACRA2")?;
    distorted.check_native_range("SSIMULACRA2")?;

    let orig = reference.to_rgb_f32_normalized();
    let dist = distorted.to_rgb_f32_normalized();
    ffi::compute(&orig, &dist, width, height)
}
