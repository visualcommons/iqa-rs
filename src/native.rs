//! What the bindings to both C++ metrics share: the limits of libjxl, the status codes of
//! the shims, and the pointers to samples.

use std::os::raw::c_int;
use std::ptr;

use crate::error::{Error, Result};
use crate::image::NativeSamples;

/// Largest width or height libjxl can process. Its color conversion interleaves a row into
/// one plane of `3 * width` samples and aborts if that does not fit `u32`. Butteraugli also
/// transposes planes, so the limit holds for the height.
const MAX_DIMENSION: u32 = u32::MAX / 3;

/// Upper bound on the bytes libjxl adds to each row of a plane: one SIMD vector,
/// then alignment, then a step off multiples of 2 KiB.
const MAX_ROW_PADDING: u128 = 1024;

/// Rejects dimensions whose buffers cannot be addressed, before anything is
/// allocated for them. It does not promise that the memory is available.
pub(crate) fn check_size(width: u32, height: u32) -> Result<()> {
    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || largest_buffer(width, height) > isize::MAX as u128
    {
        return Err(Error::ImageTooLarge(width, height));
    }
    Ok(())
}

/// Bytes of the largest of the packed buffers of [`Samples`] and the planes that libjxl
/// derives from them.
fn largest_buffer(width: u32, height: u32) -> u128 {
    let (w, h) = (u128::from(width), u128::from(height));
    let sample = size_of::<f32>() as u128;
    let packed = w * h * 3 * sample;
    let plane = (w * sample + MAX_ROW_PADDING) * h;
    let transposed = (h * sample + MAX_ROW_PADDING) * w;
    packed.max(plane).max(transposed)
}

/// Two images as a shim takes them: `width * height` pixels of packed RGB each, and as many
/// alpha samples, or null if both images are opaque.
pub(crate) struct Samples {
    pub rgb: [*const f32; 2],
    pub alpha: [*const f32; 2],
}

impl Samples {
    /// Points at the samples of both images.
    ///
    /// # Panics
    ///
    /// If a buffer does not hold `width * height` pixels, or only one image has alpha.
    pub(crate) fn new(images: [&NativeSamples; 2], (width, height): (u32, u32)) -> Self {
        let pixels = width as usize * height as usize;
        let rgb = images.map(|image| {
            assert_eq!(image.rgb.len(), pixels * 3, "length of the RGB buffer");
            image.rgb.as_ptr()
        });
        let alpha = match images.map(|image| image.alpha.as_ref()) {
            [Some(reference), Some(distorted)] => [reference, distorted].map(|alpha| {
                assert_eq!(alpha.len(), pixels, "length of the alpha buffer");
                alpha.as_ptr()
            }),
            [None, None] => [ptr::null(); 2],
            _ => panic!("only one image has alpha"),
        };
        Self { rgb, alpha }
    }
}

/// `IQA_STATUS_OK` in `shim_color.h`.
const STATUS_OK: c_int = 1;
/// `IQA_STATUS_UNSUPPORTED_COLOR` in `shim_color.h`.
const STATUS_UNSUPPORTED_COLOR: c_int = 2;

/// The score of a shim, or the error that its status stands for.
pub(crate) fn score_or_error(
    score: f64,
    status: c_int,
    metric: &'static str,
    failed: Error,
) -> Result<f64> {
    match status {
        STATUS_OK => Ok(score),
        STATUS_UNSUPPORTED_COLOR => Err(Error::UnsupportedColor {
            metric,
            reason: "libjxl cannot convert these primaries or this gamma to linear sRGB",
        }),
        _ => Err(failed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_makes_planes_the_largest_buffers_of_narrow_images() {
        assert_eq!(largest_buffer(8192, 8192), 8192 * 8192 * 3 * 4);
        assert_eq!(largest_buffer(8, 65_536), (8 * 4 + 1024) * 65_536);
        assert_eq!(largest_buffer(65_536, 8), (8 * 4 + 1024) * 65_536);
    }

    #[test]
    fn sizes_are_refused_only_past_what_libjxl_can_address() {
        let max = MAX_DIMENSION;
        for (width, height) in [(8, 8), (8192, 8192), (8, 65_536), (65_536, 8)] {
            assert!(check_size(width, height).is_ok(), "{width}x{height}");
        }
        for (width, height) in [(max, 8), (8, max)] {
            let fits = cfg!(target_pointer_width = "64");
            assert_eq!(check_size(width, height).is_ok(), fits, "{width}x{height}");
        }
        // The last is refused only for its product.
        for (width, height) in [(max + 1, 8), (8, max + 1), (max, max)] {
            assert!(matches!(
                check_size(width, height),
                Err(Error::ImageTooLarge(w, h)) if (w, h) == (width, height),
            ));
        }
    }
}
