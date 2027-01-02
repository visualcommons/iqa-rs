//! The C ABI of `third_party/shim/ssimulacra2_shim.h`.

use std::os::raw::{c_int, c_uint};

use crate::color::{ColorSpace, NativeColor};
use crate::error::{Error, Result};
use crate::image::NativeSamples;
use crate::native::{Samples, score_or_error};

use super::METRIC;

/// Mirror of the C `S2Result` struct from `ssimulacra2_shim.h`.
#[repr(C)]
struct S2Result {
    score: f64,
    status: c_int,
}

unsafe extern "C" {
    /// See `iqa_ssimulacra2_rgb_f32` in `ssimulacra2_shim.h`.
    fn iqa_ssimulacra2_rgb_f32(
        orig_rgb: *const f32,
        dist_rgb: *const f32,
        orig_alpha: *const f32,
        dist_alpha: *const f32,
        width: c_uint,
        height: c_uint,
        color: *const NativeColor,
    ) -> S2Result;

    /// See `iqa_ssimulacra2_throw_next` in `ssimulacra2_shim.h`.
    #[cfg(all(test, iqa_shim_faults))]
    fn iqa_ssimulacra2_throw_next();
}

/// Computes SSIMULACRA2 over two images whose samples are encoded as `color` says.
///
/// Both must hold exactly `width * height` pixels, and either both or neither
/// alpha. The dimensions must have passed [`check_size`](crate::native::check_size).
pub(super) fn compute(
    orig: &NativeSamples,
    dist: &NativeSamples,
    (width, height): (u32, u32),
    color: ColorSpace,
) -> Result<f64> {
    let Samples { rgb, alpha } = Samples::new([orig, dist], (width, height));

    // SAFETY: `Samples` checked that the pointers reference as many `f32`s as the shim
    // reads for this `width` and `height`, or are null for alpha. `NativeColor` has the
    // layout of `IqaColor` and outlives the call. The shim only reads them and lets no
    // C++ exception out.
    let result = unsafe {
        iqa_ssimulacra2_rgb_f32(
            rgb[0],
            rgb[1],
            alpha[0],
            alpha[1],
            width,
            height,
            &color.to_native(),
        )
    };

    score_or_error(
        result.score,
        result.status,
        METRIC,
        Error::Ssimulacra2Failed,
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
        let score = || compute(&image, &image, (8, 8), ColorSpace::SRGB);
        // SAFETY: the hook only sets a flag local to this thread.
        unsafe { iqa_ssimulacra2_throw_next() };
        assert!(matches!(score(), Err(Error::Ssimulacra2Failed),));
        // The failure is confined to that one call.
        assert_eq!(score().unwrap(), 100.0);
    }
}
