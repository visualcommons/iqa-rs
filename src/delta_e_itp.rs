//! ΔE ITP — the color difference of Recommendation ITU-R BT.2124-0, a native
//! implementation.
//!
//! BT.2124 defines the difference of two colors that a display shows, from their
//! absolute light. It suits HDR as well as SDR, unlike CIEDE2000, which is relative
//! to a diffuse white. This metric finds the light that each pixel stands for,
//! follows annex 1 of the recommendation, and pools the per-pixel differences by
//! their arithmetic mean, which is not part of the recommendation. The result is a
//! distance: identical images score `0.0`, and **lower is better**.
//!
//! From samples to light, it follows the conversions of annex 2, with the
//! generalizations that [`delta_e_itp`] lists. `tests/delta_e_itp_reference.rs`
//! compares the whole path, from samples to the mean, with `colour-science`.

use crate::color::{ColorSpace, DisplayLight, Matrix, TransferFunction, apply, pq_signal};
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;

/// The metric's name in errors.
const METRIC: &str = "ΔE ITP";

/// Linear R, G, and B to L, M, and S, times 4096 (BT.2124, annex 1, step 1).
const RGB_TO_LMS: Matrix = [
    [1688.0, 2146.0, 262.0],
    [683.0, 2951.0, 462.0],
    [99.0, 309.0, 3688.0],
];

/// Non-linear L', M', and S' to I, C_T, and C_P, times 4096 (BT.2124, annex 1,
/// step 3).
const LMS_TO_ICTCP: Matrix = [
    [2048.0, 2048.0, 0.0],
    [6610.0, -13613.0, 7003.0],
    [17933.0, -17390.0, -543.0],
];

/// The factor that makes a value of 1 the potential of a just noticeable difference
/// (BT.2124, annex 1, step 5).
const SCALE: f64 = 720.0;

/// The luminance of the largest PQ signal, in cd/m². The non-linearity of step 2 is
/// defined from zero to this.
const MAX_LIGHT: f64 = 10_000.0;

/// How far rounding may carry light below that range, in cd/m².
const ROUNDING: f64 = 1e-6;

/// How far rounding may carry light above that range, in cd/m². The rounded constants
/// of HLG put white 4.6e-4 above a peak of 10,000.
const ROUNDING_ABOVE: f64 = 1e-3;

/// I, T, and P of display light in cd/m², given as linear R, G, and B of BT.2100
/// (BT.2124, annex 1, steps 1 to 4). `None` if L, M, or S is outside the range for
/// which step 2 is defined.
fn itp(rgb: [f64; 3]) -> Option<[f64; 3]> {
    let lms = apply(&RGB_TO_LMS, rgb).map(|v| v / 4096.0);
    if !lms
        .iter()
        .all(|v| (-ROUNDING..=MAX_LIGHT + ROUNDING_ABOVE).contains(v))
    {
        return None;
    }
    let [i, ct, cp] = apply(&LMS_TO_ICTCP, lms.map(|v| pq_signal(v.max(0.0)))).map(|v| v / 4096.0);
    Some([i, 0.5 * ct, cp])
}

/// ΔE ITP of two colors (BT.2124, annex 1, step 5). Swapping them does not change a
/// single bit, because the differences are squared.
fn difference(a: [f64; 3], b: [f64; 3]) -> f64 {
    let [i, t, p] = [0, 1, 2].map(|c| (a[c] - b[c]) * (a[c] - b[c]));
    SCALE * (i + t + p).sqrt()
}

/// Options controlling a ΔE ITP computation.
///
/// Per-pixel values are pooled by their arithmetic mean. This struct currently
/// exposes no tunable fields; it exists so options can be added later without a
/// breaking change.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct DeltaEItpOptions {}

impl DeltaEItpOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {}
    }
}

/// Computes the mean ΔE ITP color difference (Recommendation ITU-R BT.2124-0) between
/// `reference` and `distorted`, for HDR and SDR.
///
/// Each pixel is converted to the light a display shows for it, in cd/m², and then to
/// ITP. The per-pixel ΔE ITP of annex 1 is averaged. The score is a distance:
/// identical images yield `0.0`, and larger values mean a larger color difference.
/// The metric has no minimum size.
///
/// The recommendation scales the difference of two colors so that 1 "indicates the
/// potential of a just noticeable colour difference" to a viewer adapted in the most
/// sensitive way, so it "may over-predict" differences but not under-predict them. It
/// says nothing about the mean over an image, which can be below 1 although a part of
/// the image differs visibly.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
///
/// # Assumed input
///
/// - **Luminance** must be known. PQ fixes it; for anything else, state it with
///   [`ColorSpace::with_peak_luminance`]. BT.2124 gives 100 cd/m² as typical for SDR
///   video and assumes 1000 for HLG (annex 2, conversions 5 and 4), but neither is
///   assumed here. The black level is zero, as in both conversions.
/// - **Encoding:** samples are decoded to display light:
///     - PQ with the EOTF of BT.2100-3, table 4.
///     - HLG with the EOTF of BT.2100-3, table 5, for a display with the stated peak
///       `Lw`. The system gamma is that of note 5f, not rounded:
///       `1.2 + 0.42 log10(Lw / 1000)` for a peak from 400 to 2000 cd/m², and
///       `1.2 * 1.111^log2(Lw / 1000)` outside that. It is 1.2 at 1000 cd/m².
///     - `Bt709` with the display curve of BT.1886, a power of 2.4 (annex 2,
///       conversion 5), and not with the inverse of the camera curve, as
///       [`TransferFunction::Bt709`] is elsewhere in this crate.
///     - sRGB, `Gamma`, and `Linear` as they are declared.
/// - **Value range:** 0 to 1 of full scale for PQ and HLG. PQ is defined only there
///   (BT.2100-3, table 4). HLG signals may leave the range during production (note 5h),
///   but this metric refuses them: with zero black, the EOTF shows every negative
///   signal as black, which would hide differences between them, and a signal above 1
///   asks for more light than the stated peak. Other floating-point samples may leave
///   the range, and negative ones are decoded as mirrored positive ones (CSS Color 4). The light of every pixel must then be one PQ can encode: L, M, and S
///   from 0 to 10,000 cd/m². Colors outside the BT.2100 gamut are not clipped to it
///   (annex 4, clause 2).
/// - **Color:** any primaries, converted to those of BT.2100. A white other than D65 is
///   adapted to it with the linear Bradford transform of ICC.1:2022, annex E.
/// - **Viewing conditions:** none in particular. The recommendation presumes the
///   adaptation that is most sensitive to each color (annex 1, clause 1). It is meant
///   for small differences, and compares pixels without regard to their neighbors.
/// - **Alpha** is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`] if the luminance is not known, or if the light of a
///   pixel is negative or more than PQ can encode.
/// - [`Error::SampleOutOfRange`] if a PQ or HLG sample is outside 0 to 1.
///
/// # Examples
///
/// ```
/// use iqa::{BitDepth, ColorSpace, DeltaEItpOptions, Image, Rgb16, delta_e_itp};
///
/// let pixel = |samples: [u16; 3]| {
///     Image::<Rgb16>::new(1, 1, samples.to_vec(), ColorSpace::BT2100_PQ)?
///         .with_bit_depth(BitDepth::Ten)
/// };
/// let (reference, distorted) = (pixel([296, 201, 582])?, pixel([300, 201, 582])?);
/// let score = delta_e_itp(&reference, &distorted, DeltaEItpOptions::default())?;
/// assert!(score > 0.0);
///
/// // SDR says how bright it is only if you state it.
/// let sdr = ColorSpace::SRGB.with_peak_luminance(100.0)?;
/// let gray = Image::<Rgb16>::new(1, 1, vec![30_000; 3], sdr)?;
/// assert_eq!(delta_e_itp(&gray, &gray, DeltaEItpOptions::default())?, 0.0);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn delta_e_itp<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    _opts: DeltaEItpOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let color = reference.color_space();
    let display = DisplayLight::new(color).ok_or(Error::UnsupportedColor {
        metric: METRIC,
        reason: "it needs the peak luminance, which the images do not state",
    })?;
    if is_bounded(color) {
        reference.check_native_range(METRIC)?;
        distorted.check_native_range(METRIC)?;
    }

    let max = reference.max_value();
    let itp_at = |image: &ImageView<'_, F>, x, y| {
        let signal = image.rgb_at(x, y).map(|v| v / max);
        itp(display.light(signal)).ok_or(Error::UnsupportedColor {
            metric: METRIC,
            reason: "a pixel has negative light or more than 10,000 cd/m², which PQ cannot encode",
        })
    };
    let mut sum = 0.0;
    for y in 0..reference.height() {
        for x in 0..reference.width() {
            sum += difference(itp_at(&reference, x, y)?, itp_at(&distorted, x, y)?);
        }
    }
    Ok(sum / (f64::from(reference.width()) * f64::from(reference.height())))
}

/// Whether samples of `color` must be from 0 to 1. [`delta_e_itp`] says why.
fn is_bounded(color: ColorSpace) -> bool {
    matches!(
        color.transfer(),
        TransferFunction::Pq | TransferFunction::Hlg
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Primaries;
    use crate::format::{GrayF32, Rgb16, RgbF32};
    use crate::image::{BitDepth, Image};

    fn assert_near(got: [f64; 3], want: [f64; 3], tolerance: f64) {
        let near = got
            .iter()
            .zip(&want)
            .all(|(g, w)| (g - w).abs() <= tolerance);
        assert!(near, "got {got:?}, want {want:?}");
    }

    fn score<F: PixelFormat>(a: &Image<F>, b: &Image<F>) -> Result<f64> {
        delta_e_itp(a, b, DeltaEItpOptions::new())
    }

    fn gray(value: f32, color: ColorSpace) -> Image<GrayF32> {
        Image::new(1, 1, vec![value], color).unwrap()
    }

    fn linear(primaries: Primaries, peak: f32) -> ColorSpace {
        ColorSpace::new(primaries, TransferFunction::Linear)
            .and_then(|color| color.with_peak_luminance(peak))
            .unwrap()
    }

    /// The worked example of BT.2124-0, annex 4: every intermediate value it prints.
    #[test]
    fn worked_example_of_the_recommendation() {
        let display = DisplayLight::new(ColorSpace::BT2100_PQ).unwrap();
        let expected = display.light([296.0, 201.0, 582.0].map(|v| v / 1023.0));
        assert_near(expected, [8.753, 2.291, 181.3], 0.05);
        let expected = itp(expected).unwrap();
        // It prints 0.3554 for I, but its own steps give 0.3557, as they do in
        // colour-science. The other values agree with it to the last digit but one.
        assert_near(expected, [0.35572, 0.13465, -0.16140], 5e-6);
        assert_near(expected, [0.3554, 0.1346, -0.1613], 4e-4);

        // XYZ to RGB, from annex 2, conversion 1.
        let xyz_to_rgb = [
            [1.716651187971268, -0.355670783776392, -0.253366281373660],
            [-0.666684351832489, 1.616481236634939, 0.015768545813911],
            [0.017639857445311, -0.042770613257809, 0.942103121235474],
        ];
        let measured = itp(apply(&xyz_to_rgb, [36.0, 15.0, 190.0])).unwrap();
        assert_near(measured, [0.3568, 0.1321, -0.1629], 5e-5);

        // The difference of the values it prints, and that of the exact ones.
        let printed = difference([0.3554, 0.1346, -0.1613], [0.3568, 0.1321, -0.1629]);
        assert!((printed - 2.363).abs() < 5e-4, "{printed}");
        let exact = difference(expected, measured);
        assert!((exact - 2.281_932).abs() < 1e-6, "{exact}");
    }

    #[test]
    fn the_whole_path_gives_the_worked_example() {
        let pixel = |samples: [u16; 3]| {
            Image::<Rgb16>::new(1, 1, samples.to_vec(), ColorSpace::BT2100_PQ)
                .and_then(|image| image.with_bit_depth(BitDepth::Ten))
                .unwrap()
        };
        let itp_of = |samples: [f64; 3]| {
            let display = DisplayLight::new(ColorSpace::BT2100_PQ).unwrap();
            itp(display.light(samples.map(|v| v / 1023.0))).unwrap()
        };
        let expected = difference(itp_of([296.0, 201.0, 582.0]), itp_of([300.0, 201.0, 582.0]));
        let got = score(&pixel([296, 201, 582]), &pixel([300, 201, 582])).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn gray_differs_only_in_intensity() {
        // PQ of gray is its signal, so the difference is 720 times that of the signals.
        let pq = |v| gray(v, ColorSpace::BT2100_PQ);
        let got = score(&pq(0.5), &pq(0.25)).unwrap();
        assert!((got - 180.0).abs() < 1e-9, "{got}");
    }

    #[test]
    fn unknown_luminance_is_an_error() {
        for color in [ColorSpace::SRGB, ColorSpace::BT2100_HLG] {
            let result = score(&gray(0.5, color), &gray(0.5, color));
            assert!(
                matches!(
                    result,
                    Err(Error::UnsupportedColor { metric: "ΔE ITP", reason })
                        if reason.contains("peak luminance")
                ),
                "{color:?}: {result:?}"
            );
        }
    }

    #[test]
    fn pq_and_hlg_samples_must_be_from_0_to_1() {
        let hlg = ColorSpace::BT2100_HLG.with_peak_luminance(1000.0).unwrap();
        for color in [ColorSpace::BT2100_PQ, hlg] {
            let good = gray(1.0, color);
            assert_eq!(score(&good, &good).unwrap(), 0.0);
            for bad in [-0.001, 1.001] {
                for (a, b) in [(&good, &gray(bad, color)), (&gray(bad, color), &good)] {
                    assert!(matches!(
                        score(a, b),
                        Err(Error::SampleOutOfRange {
                            metric: "ΔE ITP",
                            index: 0,
                            max: 1.0,
                            ..
                        })
                    ));
                }
            }
        }
    }

    #[test]
    fn light_that_pq_cannot_encode_is_an_error() {
        let color = linear(Primaries::BT2020, 100.0);
        let good = gray(1.0, color);
        // From black to 10,000 cd/m².
        for value in [0.0, 100.0] {
            assert!(score(&good, &gray(value, color)).unwrap() > 0.0, "{value}");
        }
        for value in [-0.001, 100.01, f32::MAX] {
            for (a, b) in [(&good, &gray(value, color)), (&gray(value, color), &good)] {
                assert!(
                    matches!(
                        score(a, b),
                        Err(Error::UnsupportedColor { reason, .. }) if reason.contains("10,000")
                    ),
                    "{value}"
                );
            }
        }
    }

    #[test]
    fn hlg_of_negative_luminance_is_an_error() {
        // ACES AP0, whose blue has a negative y.
        let ap0 = Primaries::new(
            (0.7347, 0.2653),
            (0.0, 1.0),
            (0.0001, -0.0770),
            (0.32168, 0.33767),
        );
        let color = ColorSpace::new(ap0.unwrap(), TransferFunction::Hlg)
            .and_then(|color| color.with_peak_luminance(1000.0))
            .unwrap();
        let pixel = |blue| Image::<RgbF32>::new(1, 1, vec![0.0, 0.0, blue], color).unwrap();
        let (blue, black) = (pixel(1.0), pixel(0.0));
        assert_eq!(score(&black, &black).unwrap(), 0.0);
        for (a, b) in [(&blue, &black), (&black, &blue)] {
            let result = score(a, b);
            assert!(
                matches!(
                    result,
                    Err(Error::UnsupportedColor { reason, .. }) if reason.contains("negative")
                ),
                "{result:?}"
            );
        }
    }

    #[test]
    fn hlg_white_may_be_as_bright_as_pq_can_encode() {
        for primaries in [Primaries::BT2020, Primaries::BT709] {
            let color = ColorSpace::new(primaries, TransferFunction::Hlg)
                .and_then(|color| color.with_peak_luminance(10_000.0))
                .unwrap();
            // From PQ 0 to PQ 1.
            let got = score(&gray(1.0, color), &gray(0.0, color)).unwrap();
            assert!((got - 720.0).abs() < 1e-2, "{primaries:?}: {got}");
        }
    }

    #[test]
    fn colors_outside_the_gamut_are_not_clipped() {
        // Negative red, but positive L, M, and S.
        let color = linear(Primaries::BT2020, 100.0);
        let green = |red| Image::<RgbF32>::new(1, 1, vec![red, 1.0, 0.0], color).unwrap();
        assert!(score(&green(-0.1), &green(0.0)).unwrap() > 1.0);
    }

    #[test]
    fn the_mean_is_over_all_pixels() {
        let image = |samples: [f32; 6]| {
            Image::<GrayF32>::new(3, 2, samples.to_vec(), ColorSpace::BT2100_PQ).unwrap()
        };
        let got = score(&image([0.5; 6]), &image([0.5, 0.5, 0.5, 0.5, 0.5, 0.25])).unwrap();
        assert!((got - 30.0).abs() < 1e-9, "{got}");
    }

    #[test]
    fn rounding_past_the_range_is_forgiven() {
        assert_eq!(itp([-1e-9; 3]), itp([0.0; 3]));
        assert!(itp([10_000.0 + 1e-9; 3]).is_some());
        assert_eq!(itp([-1e-3; 3]), None);
        assert_eq!(itp([10_000.01; 3]), None);
        assert_eq!(itp([f64::NAN; 3]), None);
    }
}
