//! The C ABI of `third_party/shim/butteraugli_shim.h`.

use std::os::raw::{c_int, c_uint};

use crate::color::{ColorSpace, NativeColor};
use crate::error::{Error, Result};
use crate::image::NativeSamples;
use crate::native::{Samples, score_or_error};

use super::METRIC;

/// Mirror of the C `BaResult` struct from `butteraugli_shim.h`.
#[repr(C)]
struct BaResult {
    score: f64,
    status: c_int,
}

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

/// Computes the Butteraugli distance between two images whose samples are encoded
/// as `color` says. Lower is better; `0.0` means identical.
///
/// Both must hold exactly `width * height` pixels, and either both or neither
/// alpha. The dimensions must have passed [`check_size`](crate::native::check_size).
pub(super) fn compute(
    orig: &NativeSamples,
    dist: &NativeSamples,
    (width, height): (u32, u32),
    color: ColorSpace,
    intensity_target: f32,
    hf_asymmetry: f32,
    pnorm: f64,
) -> Result<f64> {
    let Samples { rgb, alpha } = Samples::new([orig, dist], (width, height));

    // SAFETY: `Samples` checked that the pointers reference as many `f32`s as the shim
    // reads for this `width` and `height`, or are null for alpha. `NativeColor` has the
    // layout of `IqaColor` and outlives the call. The shim only reads them and lets no
    // C++ exception out.
    let result = unsafe {
        iqa_butteraugli_rgb_f32(
            rgb[0],
            rgb[1],
            alpha[0],
            alpha[1],
            width,
            height,
            &color.to_native(),
            intensity_target,
            hf_asymmetry,
            pnorm,
        )
    };

    score_or_error(
        result.score,
        result.status,
        METRIC,
        Error::ButteraugliFailed,
    )
}

#[cfg(all(test, iqa_shim_faults))]
mod tests {
    use super::*;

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
