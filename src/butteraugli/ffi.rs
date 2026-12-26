//! Raw FFI bindings to the Butteraugli C shim.
//!
//! The shim (`third_party/shim/butteraugli_shim.{h,cc}`) exposes a clean C ABI
//! around libjxl's Butteraugli comparator; it is compiled by `build.rs` into
//! the shared native archive when the `butteraugli` feature is enabled. The FFI
//! surface is two structs and a single function, so it is declared by hand
//! rather than generated.

use std::os::raw::{c_int, c_uint};
use std::ptr;

use crate::color::{ColorSpace, NativeColor};
use crate::error::{Error, Result};
use crate::image::NativeSamples;

/// Mirror of the C `BaResult` struct from `butteraugli_shim.h`.
#[repr(C)]
struct BaResult {
    score: f64,
    status: c_int,
}

/// `IQA_STATUS_OK` in `shim_color.h`.
const STATUS_OK: c_int = 1;
/// `IQA_STATUS_UNSUPPORTED_COLOR` in `shim_color.h`.
const STATUS_UNSUPPORTED_COLOR: c_int = 2;

unsafe extern "C" {
    /// See `iqa_butteraugli_rgb_f32` in `butteraugli_shim.h`.
    fn iqa_butteraugli_rgb_f32(
        orig_rgb: *const f32,
        dist_rgb: *const f32,
        orig_alpha: *const f32,
        dist_alpha: *const f32,
        width: c_uint,
        height: c_uint,
        color: *const NativeColor,
        intensity_target: f32,
        hf_asymmetry: f32,
        pnorm: f64,
    ) -> BaResult;

    /// See `iqa_butteraugli_throw_next` in `butteraugli_shim.h`.
    #[cfg(all(test, iqa_shim_faults))]
    fn iqa_butteraugli_throw_next();
}

/// Largest width or height libjxl can process. Its color conversion interleaves
/// a row into one plane of `3 * width` samples and aborts if that does not fit
/// `u32`; Butteraugli also transposes planes, so the limit holds for the height.
const MAX_DIMENSION: u32 = u32::MAX / 3;

/// Upper bound on the bytes libjxl adds to each row of a plane: one SIMD vector,
/// then alignment, then a step off multiples of 2 KiB.
const MAX_ROW_PADDING: u128 = 1024;

/// Rejects dimensions whose buffers cannot be addressed, before anything is
/// allocated for them.
///
/// This covers the packed buffers [`compute`] takes and every plane libjxl
/// derives from them. It does not promise that the memory is available.
pub(super) fn check_size(width: u32, height: u32) -> Result<()> {
    let (w, h) = (u128::from(width), u128::from(height));
    let sample = size_of::<f32>() as u128;
    let packed = w * h * 3 * sample;
    let plane = (w * sample + MAX_ROW_PADDING) * h;
    let transposed = (h * sample + MAX_ROW_PADDING) * w;

    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || packed.max(plane).max(transposed) > isize::MAX as u128
    {
        return Err(Error::ImageTooLarge(width, height));
    }
    Ok(())
}

/// Computes the Butteraugli distance between two images whose samples are encoded
/// as `color` says. Lower is better; `0.0` means identical.
///
/// Both must hold exactly `width * height` pixels, and either both or neither
/// alpha. The dimensions must have passed [`check_size`].
pub(super) fn compute(
    orig: &NativeSamples,
    dist: &NativeSamples,
    (width, height): (u32, u32),
    color: ColorSpace,
    intensity_target: f32,
    hf_asymmetry: f32,
    pnorm: f64,
) -> Result<f64> {
    let pixels = width as usize * height as usize;
    assert_eq!(orig.rgb.len(), pixels * 3, "orig buffer length");
    assert_eq!(dist.rgb.len(), pixels * 3, "dist buffer length");
    let [orig_alpha, dist_alpha] = match (&orig.alpha, &dist.alpha) {
        (Some(orig), Some(dist)) => {
            assert_eq!(orig.len(), pixels, "orig alpha length");
            assert_eq!(dist.len(), pixels, "dist alpha length");
            [orig.as_ptr(), dist.as_ptr()]
        }
        (None, None) => [ptr::null(); 2],
        _ => panic!("only one image has alpha"),
    };

    // SAFETY: the RGB pointers reference `pixels * 3` initialized `f32`s and the
    // alpha ones, unless null, `pixels`, matching the `width`/`height` passed
    // alongside them. `NativeColor` has the layout of `IqaColor` and outlives the
    // call. The shim only reads them and lets no C++ exception out.
    let result = unsafe {
        iqa_butteraugli_rgb_f32(
            orig.rgb.as_ptr(),
            dist.rgb.as_ptr(),
            orig_alpha,
            dist_alpha,
            width,
            height,
            &color.to_native(),
            intensity_target,
            hf_asymmetry,
            pnorm,
        )
    };

    match result.status {
        STATUS_OK => Ok(result.score),
        STATUS_UNSUPPORTED_COLOR => Err(Error::UnsupportedColor {
            metric: "Butteraugli",
            reason: "libjxl cannot convert these primaries or this gamma to linear sRGB",
        }),
        _ => Err(Error::ButteraugliFailed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_sizes_are_accepted() {
        for (width, height) in [(8, 8), (8192, 8192), (8, 65_536), (65_536, 8)] {
            assert!(check_size(width, height).is_ok(), "{width}x{height}");
        }
    }

    #[test]
    fn dimensions_past_the_libjxl_limit_are_rejected() {
        let over = MAX_DIMENSION + 1;
        for (width, height) in [(over, 8), (8, over)] {
            assert!(matches!(
                check_size(width, height),
                Err(Error::ImageTooLarge(w, h)) if (w, h) == (width, height),
            ));
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn dimensions_at_the_libjxl_limit_are_accepted() {
        assert!(check_size(MAX_DIMENSION, 8).is_ok());
        assert!(check_size(8, MAX_DIMENSION).is_ok());
    }

    #[test]
    fn unaddressable_buffers_are_rejected() {
        // Both dimensions are within the limit; only their product is not.
        assert!(matches!(
            check_size(MAX_DIMENSION, MAX_DIMENSION),
            Err(Error::ImageTooLarge(..)),
        ));
    }

    #[cfg(iqa_shim_faults)]
    #[test]
    fn cpp_exception_becomes_an_error() {
        let image = NativeSamples {
            rgb: vec![0.5; 8 * 8 * 3],
            alpha: None,
        };
        let score = || compute(&image, &image, (8, 8), ColorSpace::SRGB, 80.0, 1.0, 3.0);
        // SAFETY: the hook only sets a flag local to this thread.
        unsafe { iqa_butteraugli_throw_next() };
        assert!(matches!(score(), Err(Error::ButteraugliFailed),));
        // The failure is confined to that one call.
        assert_eq!(score().unwrap(), 0.0);
    }
}
