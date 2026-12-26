//! Raw FFI bindings to the Butteraugli C shim.
//!
//! The shim (`third_party/shim/butteraugli_shim.{h,cc}`) exposes a clean C ABI
//! around libjxl's Butteraugli comparator; it is compiled by `build.rs` into
//! the shared native archive when the `butteraugli` feature is enabled. The FFI
//! surface is a single struct and a single function, so it is declared by hand
//! rather than generated.

use std::os::raw::{c_int, c_uint};

use crate::error::{Error, Result};

/// Mirror of the C `BaResult` struct from `butteraugli_shim.h`.
#[repr(C)]
struct BaResult {
    score: f64,
    ok: c_int,
}

unsafe extern "C" {
    /// See `iqa_butteraugli_rgb_f32` in `butteraugli_shim.h`.
    fn iqa_butteraugli_rgb_f32(
        orig_rgb: *const f32,
        dist_rgb: *const f32,
        width: c_uint,
        height: c_uint,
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
/// This covers the packed RGB buffers [`compute`] takes and every plane libjxl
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

/// Computes the Butteraugli distance over two packed RGB `f32` buffers
/// (samples in `0..=1`). Lower is better; `0.0` means identical.
///
/// `orig` and `dist` must each contain exactly `width * height * 3` samples,
/// and the dimensions must have passed [`check_size`].
pub(super) fn compute(
    orig: &[f32],
    dist: &[f32],
    width: u32,
    height: u32,
    intensity_target: f32,
    hf_asymmetry: f32,
    pnorm: f64,
) -> Result<f64> {
    let expected = width as usize * height as usize * 3;
    assert_eq!(orig.len(), expected, "orig buffer length");
    assert_eq!(dist.len(), expected, "dist buffer length");

    // SAFETY: both pointers reference `expected` initialized `f32`s, matching
    // the `width`/`height` passed alongside them; the shim only reads them
    // and lets no C++ exception out.
    let result = unsafe {
        iqa_butteraugli_rgb_f32(
            orig.as_ptr(),
            dist.as_ptr(),
            width,
            height,
            intensity_target,
            hf_asymmetry,
            pnorm,
        )
    };

    if result.ok != 0 {
        Ok(result.score)
    } else {
        Err(Error::ButteraugliFailed)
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
        let image = vec![0.5; 8 * 8 * 3];
        // SAFETY: the hook only sets a flag local to this thread.
        unsafe { iqa_butteraugli_throw_next() };
        assert!(matches!(
            compute(&image, &image, 8, 8, 80.0, 1.0, 3.0),
            Err(Error::ButteraugliFailed),
        ));
        // The failure is confined to that one call.
        assert_eq!(compute(&image, &image, 8, 8, 80.0, 1.0, 3.0).unwrap(), 0.0);
    }
}
