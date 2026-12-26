//! PU21-PSNR and PU21-SSIM — PSNR and SSIM of light in a perceptually uniform
//! encoding, for HDR and SDR.
//!
//! PSNR and SSIM presume that equal differences of samples look about equally large.
//! That does not hold for light, nor for PQ over its whole range. PU21 (Mantiuk &
//! Azimi, *"PU21: A novel perceptually uniform encoding for adapting existing quality
//! metrics for HDR"*, Picture Coding Symposium 2021) is a function from absolute
//! luminance to values for which it does, scaled so that 0.1 to 100 cd/m² spans about
//! the 256 steps of an 8-bit image.
//!
//! The encoder is a port of [`pu21_encoder.m`] in the variant its authors tell users to
//! take, `banding_glare`. What each metric is computed over follows their
//! `pu21_metric.m`. `THIRD-PARTY-NOTICES.md` has the license, and
//! `tests/pu21_reference.rs` compares the scores with those of that code.
//!
//! [`pu21_encoder.m`]: https://github.com/gfxdisp/pu21/blob/78340c0c4c20908c6bdcf0931dfde763c53a24ad/matlab/pu21_encoder.m

use crate::color::{ColorSpace, DisplayLight, Primaries};
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;
use crate::ssim::{K1, K2, Mean, SsimRows, Term, WINDOW};

/// The names of the metrics in errors.
const PSNR: &str = "PU21-PSNR";
const SSIM: &str = "PU21-SSIM";

/// The parameters of the `banding_glare` variant.
const P: [f64; 7] = [
    0.353487901,
    0.3734658629,
    8.277049286e-05,
    0.9062562627,
    0.09150303166,
    0.9099517204,
    596.3148142,
];

/// The luminance the encoder is defined for, in cd/m².
const MIN_LIGHT: f64 = 0.005;
const MAX_LIGHT: f64 = 10_000.0;

/// The value `pu21_metric.m` passes to PSNR as the peak and to SSIM as the dynamic
/// range. It is not the largest encoded value, which is about 595.
const RANGE: f64 = 256.0;

/// The luminance of the BT.709 primaries in `pu21_metric.m`. It has more digits than the
/// luma weights of BT.709.
const LUMINANCE_709: [f64; 3] = [0.212656, 0.715158, 0.072186];

/// How many samples the window reaches past the pixel at its center.
const REACH: usize = WINDOW / 2;

/// The PU21 value of light in cd/m². Light outside the range of the encoder is encoded
/// as the end of the range nearest to it.
fn encode(light: f64) -> f64 {
    let power = light.clamp(MIN_LIGHT, MAX_LIGHT).powf(P[3]);
    let ratio = (P[0] + P[1] * power) / (1.0 + P[2] * power);
    P[6] * (ratio.powf(P[4]) - P[5])
}

/// The weights of linear R, G, and B in luminance.
fn luminance_weights(primaries: Primaries) -> [f64; 3] {
    if primaries == Primaries::BT709 {
        LUMINANCE_709
    } else {
        primaries.luma_weights()
    }
}

/// An image whose pixels are read as PU21 values.
struct Encoded<'a, F: PixelFormat> {
    image: ImageView<'a, F>,
    display: DisplayLight,
    weights: [f64; 3],
    metric: &'static str,
}

impl<F: PixelFormat> Encoded<'_, F> {
    /// The PU21 value of each channel of the pixel at `(x, y)`. All three are that of
    /// the gray channel if there is only one.
    fn rgb(&self, x: u32, y: u32) -> Result<[f64; 3]> {
        let light = self.light(x, y);
        // One undefined channel makes all of them undefined.
        self.check(light[0])?;
        Ok(light.map(encode))
    }

    /// The PU21 value of the luminance of the pixel at `(x, y)`.
    fn luminance(&self, x: u32, y: u32) -> Result<f64> {
        let light = self.light(x, y);
        let luminance = if self.image.color_channels() == 1 {
            light[0]
        } else {
            (0..3).map(|c| self.weights[c] * light[c]).sum()
        };
        self.check(luminance).map(encode)
    }

    /// The light of a pixel in cd/m², with the primaries the image declares.
    fn light(&self, x: u32, y: u32) -> [f64; 3] {
        let max = self.image.max_value();
        let signal = self.image.rgb_at(x, y).map(|v| v / max);
        self.display.declared_light(signal)
    }

    fn check(&self, light: f64) -> Result<f64> {
        if light.is_nan() {
            return Err(Error::UnsupportedColor {
                metric: self.metric,
                reason: "the light of a pixel is undefined, as that of an HLG color with negative luminance is",
            });
        }
        Ok(light)
    }
}

/// Checks that the images can be compared by `metric`, and prepares them for it.
fn prepare<'a, F: PixelFormat>(
    reference: ImageView<'a, F>,
    distorted: ImageView<'a, F>,
    metric: &'static str,
) -> Result<[Encoded<'a, F>; 2]> {
    reference.check_same_kind(&distorted)?;
    let color: ColorSpace = reference.color_space();
    let display = DisplayLight::new(color).ok_or(Error::UnsupportedColor {
        metric,
        reason: "it needs the peak luminance, which the images do not state",
    })?;
    // PQ and HLG, which are defined only from 0 to 1.
    if color.transfer().sdr_curve().is_none() {
        reference.check_native_range(metric)?;
        distorted.check_native_range(metric)?;
    }
    let weights = luminance_weights(color.primaries());
    Ok([reference, distorted].map(|image| Encoded {
        image,
        display,
        weights,
        metric,
    }))
}

/// Which signal PU21-PSNR is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Pu21PsnrMode {
    /// Mean squared error pooled across the R, G, and B channels, each encoded by
    /// itself. This is `PSNR` in the authors' `pu21_metric.m`.
    ///
    /// The channels are those of the declared primaries. For grayscale images this is
    /// the same as [`Luminance`](Self::Luminance).
    #[default]
    RgbAveraged,
    /// Mean squared error of the encoded luminance. This is `PSNRY` in the authors'
    /// `pu21_metric.m`.
    ///
    /// Luminance is computed from light, before the encoding, with weights for the
    /// declared primaries. The gray channel of a grayscale image is its luminance.
    Luminance,
}

/// Options controlling a PU21-PSNR computation.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct Pu21PsnrOptions {
    /// The signal PU21-PSNR is computed over.
    pub mode: Pu21PsnrMode,
}

impl Pu21PsnrOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: Pu21PsnrMode::RgbAveraged,
        }
    }

    /// Sets the signal PU21-PSNR is computed over.
    pub const fn with_mode(mut self, mode: Pu21PsnrMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Options controlling a PU21-SSIM computation.
///
/// This struct currently exposes no tunable fields; it exists so options can be added
/// later without a breaking change.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct Pu21SsimOptions {}

impl Pu21SsimOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {}
    }
}

/// Computes the PU21-PSNR (in decibels) between `reference` and `distorted`, for HDR
/// and SDR.
///
/// Each pixel is converted to the light a display shows for it, in cd/m², and then to
/// PU21 values, whose mean squared error `MSE` gives `10 log10(256² / MSE)`. Higher is
/// better, and images that are encoded alike yield [`f64::INFINITY`]. The metric has no
/// minimum size.
///
/// On an SDR display the score is roughly comparable with that of PSNR on 8-bit samples,
/// which is what the encoding is scaled for. Light above 100 cd/m² has values above 256,
/// so the score can be negative.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
///
/// # Assumed input
///
/// - **Luminance** must be known. PQ fixes it; for anything else, state it with
///   [`ColorSpace::with_peak_luminance`]. The black level is zero. The authors' display
///   model for SDR can add the light a real screen shows for black, which hides
///   differences in dark areas; this function does not.
/// - **Encoding:** samples are decoded to display light. PQ and HLG follow the EOTFs of
///   BT.2100-3, HLG for a display with the stated peak. `Bt709` follows the display
///   curve of BT.1886, a power of 2.4, and sRGB, `Gamma`, and `Linear` are decoded as
///   they are declared.
/// - **Value range:** 0 to 1 of full scale for PQ and HLG. Other floating-point samples
///   may leave the range, and negative ones are decoded as mirrored positive ones
///   (CSS Color 4).
/// - **Light** from 0.005 to 10,000 cd/m². The authors call the rest "outside the valid
///   range" and clamp it, after a warning, and so does this function, without one.
///   Differences below 0.005 cd/m², which includes negative light, and above
///   10,000 cd/m² do not affect the score. An HDR image that asks for more light than
///   the display has should be tone-mapped for it first, as in the paper (section II).
/// - **Color:** any primaries. R, G, and B are encoded with the primaries the images
///   declare, because the authors encode the values they are given. The same picture in
///   other primaries therefore has a somewhat different score.
/// - **Viewing conditions:** the encoding assumes a uniform glare of 0.5 cd/m² in the
///   eye (section III-E), and compares pixels without regard to their neighbors.
/// - **Alpha** is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`] if the luminance is not known, or if a pixel is an HLG
///   color of negative luminance.
/// - [`Error::SampleOutOfRange`] if a PQ or HLG sample is outside 0 to 1.
///
/// # Examples
///
/// ```
/// use iqa::{BitDepth, ColorSpace, Image, Pu21PsnrOptions, Rgb16, pu21_psnr};
///
/// let gray = |value| {
///     Image::<Rgb16>::new(8, 8, vec![value; 8 * 8 * 3], ColorSpace::BT2100_PQ)?
///         .with_bit_depth(BitDepth::Ten)
/// };
/// let score = pu21_psnr(&gray(520)?, &gray(524)?, Pu21PsnrOptions::default())?;
/// assert!((30.0..50.0).contains(&score));
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn pu21_psnr<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: Pu21PsnrOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    let [r, d] = prepare(reference, distorted, PSNR)?;

    let mut error = Mean::default();
    for y in 0..reference.height() {
        for x in 0..reference.width() {
            match opts.mode {
                Pu21PsnrMode::RgbAveraged => {
                    let (r, d) = (r.rgb(x, y)?, d.rgb(x, y)?);
                    error.add_row(&[0, 1, 2].map(|c| (r[c] - d[c]).powi(2)));
                }
                Pu21PsnrMode::Luminance => {
                    error.add_row(&[(r.luminance(x, y)? - d.luminance(x, y)?).powi(2)]);
                }
            }
        }
    }
    // Infinite if there is no error.
    Ok(10.0 * (RANGE * RANGE / error.get()).log10())
}

/// Computes the PU21-SSIM between `reference` and `distorted`, for HDR and SDR.
///
/// Each pixel is converted to the luminance a display shows for it, in cd/m², and then
/// to a PU21 value. The score is the mean SSIM of these values. It ranges over
/// `(-1, 1]`; higher is better, and identical images score exactly `1.0`.
///
/// The authors use the `ssim` function of MATLAB. It has the window and constants of
/// [`ssim`](crate::ssim()), here with `L = 256`, but it also places the window on pixels
/// near the edges. So the mean is over every pixel, and the metric has no minimum size.
/// Where the window reaches past an edge, the outermost pixels are repeated. MATLAB does
/// not document that; `tests/pu21_reference.rs` has the evidence.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
///
/// # Assumed input
///
/// As for [`pu21_psnr`], except that only luminance is compared, so a difference in
/// color alone does not affect the score. Luminance is computed from light, before the
/// encoding: with the weights of the authors for BT.709, `0.212656 R + 0.715158 G +
/// 0.072186 B`, with those of ITU-R BT.2020 for its primaries, and otherwise with the
/// luminance of each primary. The gray channel of a grayscale image is its luminance.
///
/// # Errors
///
/// As for [`pu21_psnr`].
///
/// # Examples
///
/// ```
/// use iqa::{ColorSpace, Image, Pu21SsimOptions, RgbF32, pu21_ssim};
///
/// // SDR says how bright it is only if you state it.
/// let sdr = ColorSpace::SRGB.with_peak_luminance(100.0)?;
/// let gray = |value| Image::<RgbF32>::new(16, 16, vec![value; 16 * 16 * 3], sdr);
/// let score = pu21_ssim(&gray(0.5)?, &gray(0.6)?, Pu21SsimOptions::default())?;
/// assert!(score < 1.0);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn pu21_ssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    _opts: Pu21SsimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    let [r, d] = prepare(reference, distorted, SSIM)?;

    let width = reference.width() as usize + 2 * REACH;
    let mut map = SsimRows::new(
        width,
        Term::Full,
        (K1 * RANGE).powi(2),
        (K2 * RANGE).powi(2),
    );
    let mut mean = Mean::default();
    let (mut r_row, mut d_row) = (vec![0.0; width], vec![0.0; width]);
    let last = reference.height() - 1;
    for y in 0..=last {
        read_padded_row(&r, y, &mut r_row)?;
        read_padded_row(&d, y, &mut d_row)?;
        // The first and the last row also stand for those the window finds outside.
        let copies = [true, y == 0, y == last].map(usize::from);
        for _ in 0..copies[0] + REACH * (copies[1] + copies[2]) {
            if let Some(values) = map.push(&r_row, &d_row) {
                mean.add_row(values);
            }
        }
    }
    Ok(mean.get())
}

/// Reads the encoded luminance of row `y` into the middle of `row`, and repeats its
/// ends in the [`REACH`] samples on either side.
fn read_padded_row<F: PixelFormat>(image: &Encoded<'_, F>, y: u32, row: &mut [f64]) -> Result<()> {
    let end = row.len() - REACH;
    for (x, value) in (0..).zip(&mut row[REACH..end]) {
        *value = image.luminance(x, y)?;
    }
    let (first, last) = (row[REACH], row[end - 1]);
    row[..REACH].fill(first);
    row[end..].fill(last);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::TransferFunction;
    use crate::format::{Gray8, GrayF32, RgbF32};
    use crate::image::Image;

    fn linear(primaries: Primaries, peak: f32) -> ColorSpace {
        ColorSpace::new(primaries, TransferFunction::Linear)
            .and_then(|color| color.with_peak_luminance(peak))
            .unwrap()
    }

    fn gray(value: f32, color: ColorSpace) -> Image<GrayF32> {
        Image::new(1, 1, vec![value], color).unwrap()
    }

    fn psnr<F: PixelFormat>(a: &Image<F>, b: &Image<F>, mode: Pu21PsnrMode) -> Result<f64> {
        pu21_psnr(a, b, Pu21PsnrOptions::new().with_mode(mode))
    }

    fn ssim<F: PixelFormat>(a: &Image<F>, b: &Image<F>) -> Result<f64> {
        pu21_ssim(a, b, Pu21SsimOptions::new())
    }

    /// Every metric and mode.
    fn scores<F: PixelFormat>(a: &Image<F>, b: &Image<F>) -> [(&'static str, Result<f64>); 3] {
        [
            (PSNR, psnr(a, b, Pu21PsnrMode::RgbAveraged)),
            (PSNR, psnr(a, b, Pu21PsnrMode::Luminance)),
            (SSIM, ssim(a, b)),
        ]
    }

    #[test]
    fn encoding_is_scaled_as_the_authors_say() {
        // "100 [nit] is mapped to 256 to mimic the input to SDR quality metrics."
        assert!((encode(100.0) - 256.0).abs() < 0.5, "{}", encode(100.0));
        // "V is in the range from 0 to circa 600."
        assert!((0.0..0.01).contains(&encode(MIN_LIGHT)));
        assert!((590.0..600.0).contains(&encode(MAX_LIGHT)));
    }

    #[test]
    fn light_outside_the_range_is_clamped() {
        for light in [0.0049, 0.0, -1.0, -1e30, f64::NEG_INFINITY] {
            assert_eq!(encode(light), encode(MIN_LIGHT), "{light}");
        }
        for light in [10_000.1, 1e30, f64::INFINITY] {
            assert_eq!(encode(light), encode(MAX_LIGHT), "{light}");
        }
        assert!(encode(0.0051) > encode(MIN_LIGHT));
        assert!(encode(9_999.0) < encode(MAX_LIGHT));

        let color = linear(Primaries::BT709, 1000.0);
        for (a, b) in [(0.0, -0.5), (10.0, 20.0)] {
            for (metric, score) in scores(&gray(a, color), &gray(b, color)) {
                let perfect = if metric == SSIM { 1.0 } else { f64::INFINITY };
                assert_eq!(score.unwrap(), perfect, "{metric}: {a} and {b}");
            }
        }
    }

    #[test]
    fn unknown_luminance_is_an_error() {
        for color in [ColorSpace::SRGB, ColorSpace::BT2100_HLG] {
            for (name, result) in scores(&gray(0.5, color), &gray(0.5, color)) {
                assert!(
                    matches!(
                        result,
                        Err(Error::UnsupportedColor { metric, reason })
                            if metric == name && reason.contains("peak luminance")
                    ),
                    "{color:?}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn pq_and_hlg_samples_must_be_from_0_to_1() {
        let hlg = ColorSpace::BT2100_HLG.with_peak_luminance(1000.0).unwrap();
        for color in [ColorSpace::BT2100_PQ, hlg] {
            let good = gray(1.0, color);
            for bad in [-0.001, 1.001] {
                let bad = gray(bad, color);
                for (a, b) in [(&good, &bad), (&bad, &good)] {
                    for (name, result) in scores(a, b) {
                        assert!(matches!(
                            result,
                            Err(Error::SampleOutOfRange { metric, index: 0, .. }) if metric == name
                        ));
                    }
                }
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
        for (a, b) in [(&blue, &black), (&black, &blue)] {
            for (name, result) in scores(a, b) {
                assert!(
                    matches!(
                        result,
                        Err(Error::UnsupportedColor { metric, reason })
                            if metric == name && reason.contains("negative")
                    ),
                    "{result:?}"
                );
            }
        }
    }

    #[test]
    fn color_is_encoded_in_the_declared_primaries() {
        // Only green differs, so only one of the three channels does.
        let light = |green: f64| 10.0 * green;
        let step = encode(light(0.75)) - encode(light(0.5));
        for primaries in [Primaries::BT709, Primaries::DISPLAY_P3, Primaries::BT2020] {
            let color = linear(primaries, 10.0);
            let pixel = |green| Image::<RgbF32>::new(1, 1, vec![0.25, green, 1.0], color).unwrap();
            let got = psnr(&pixel(0.5), &pixel(0.75), Pu21PsnrMode::RgbAveraged).unwrap();
            let want = 10.0 * (RANGE * RANGE / (step * step / 3.0)).log10();
            assert!((got - want).abs() < 1e-9, "{primaries:?}: {got}, {want}");
        }
    }

    #[test]
    fn luminance_weights_give_white_its_own() {
        for primaries in [Primaries::BT709, Primaries::DISPLAY_P3, Primaries::BT2020] {
            let sum: f64 = luminance_weights(primaries).iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "{primaries:?}: {sum}");
        }
    }

    #[test]
    fn ssim_of_one_pixel_is_that_of_a_flat_area() {
        let color = linear(Primaries::BT709, 100.0);
        let got = ssim(&gray(0.5, color), &gray(1.0, color)).unwrap();
        let (a, b) = (encode(50.0), encode(100.0));
        let c1 = 2.56 * 2.56;
        let want = (2.0 * a * b + c1) / (a * a + b * b + c1);
        assert!((got - want).abs() < 1e-12, "{got}, {want}");
    }

    #[test]
    fn differences_at_the_edges_count() {
        // One bright pixel, in every position. In a corner the window sees 36 copies.
        let color = ColorSpace::SRGB.with_peak_luminance(100.0).unwrap();
        let (width, height) = (13, 12);
        let image = |at: Option<usize>| {
            let mut samples = vec![100; width * height];
            if let Some(at) = at {
                samples[at] = 200;
            }
            Image::<Gray8>::new(width as u32, height as u32, samples, color).unwrap()
        };
        let score = |at| ssim(&image(None), &image(Some(at))).unwrap();
        let center = score(6 * width + 6);
        for corner in [0, width - 1, (height - 1) * width, height * width - 1] {
            assert!((score(corner) - score(0)).abs() < 1e-12, "{corner}");
            assert!(score(corner) < 1.0 && score(corner) != center);
        }
    }
}
