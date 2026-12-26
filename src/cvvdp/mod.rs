//! CVVDP (ColorVideoVDP): the visible difference between two images on a given display.
//!
//! A native implementation of the metric by Mantiuk et al., *"ColorVideoVDP: A visual
//! difference predictor for image, video and display distortions"*, ACM Transactions on
//! Graphics 43(4), 2024, for still images. It follows their code, [`gfxdisp/ColorVideoVDP`]
//! 0.5.8, whose calibrated parameters it carries over. `THIRD-PARTY-NOTICES.md` has the
//! license, and `tests/cvvdp_reference.rs` compares the scores with those of that code.
//!
//! For each image, and then for the pair:
//!
//! 1. [`display`]: samples become the light of the display, and that three opponent
//!    channels: achromatic, red-green, and violet-yellow. The fourth channel of the
//!    original, for changes over time, does not exist for a still image.
//! 2. [`pyramid`]: each channel is split into bands of spatial frequency. A band is
//!    divided by the local luminance, which makes it a contrast.
//! 3. [`csf`]: contrast is scaled by how well the eye sees it.
//! 4. The difference of the contrasts is reduced where both images have contrast that
//!    masks it, and pooled over pixels, bands, and channels into one number.
//! 5. That number is mapped to JOD.
//!
//! The original computes in single precision and this in double. Run in double precision,
//! the original gives the same scores for the primaries of BT.709, BT.2020, and Display P3.
//! For others it has a table of rounded matrices to CIE XYZ, where this derives the matrix
//! from the chromaticities. [`cvvdp`] says what else is not the same: gray images, the curve
//! of the color space `BT.709`, and the images that are refused.
//!
//! [`gfxdisp/ColorVideoVDP`]: https://github.com/gfxdisp/ColorVideoVDP/tree/4883a8b2a251f1a82c5a7e1d5878e5dc239ec4c8

mod csf;
mod csf_lut;
mod display;
mod pyramid;

pub use display::CvvdpDisplay;

use crate::color::TransferFunction;
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;
use csf::Sensitivity;
use display::Channels;
use pyramid::Plane;

/// The name of the metric in errors.
const METRIC: &str = "CVVDP";

// The calibrated parameters, in `cvvdp_parameters.json` of the original.

/// Exponent of the masked difference.
const MASK_P: f64 = 2.264355182647705;
/// `log10` of the gain of the masking signal.
const MASK_C: f64 = -0.7954971194267273;
/// Exponents of the masking signal of each channel.
const MASK_Q: [f64; 3] = [1.302622675895691, 2.8885908126831055, 3.6807713508605957];
/// `log2` of how strongly each channel (row) masks each other one (column).
const CROSS_MASKING: [[f64; 3]; 3] = [
    [-0.18950104713439941, -5.962151050567627, -4.31834602355957],
    [2.5655593872070312, 0.34406712651252747, -2.719646453857422],
    [3.8118371963500977, -1.0051705837249756, -0.5193376541137695],
];
/// `log10` of the largest difference.
const D_MAX: f64 = 2.5642454624176025;
/// Weight of each channel in the last band.
const BASE_WEIGHT: [f64; 3] = [0.0036334486212581396, 1.6627724170684814, 4.11874532699585];
/// Scales the difference of a still image to that of a video.
const IMAGE_SCALE: f64 = 0.577918291091919;
/// The scale and exponent of the difference in JOD.
const JOD_A: f64 = 0.0439569391310215;
const JOD_EXP: f64 = 0.9302042722702026;

/// Gain of the contrast of each channel (`apply_masking_model` of the original).
const CHANNEL_GAIN: [f64; 3] = [1.0, 1.45, 1.0];
/// Exponents that pool over pixels, and over both bands and channels.
const POOL_PIXELS: f64 = 2.0;
const POOL_BANDS: f64 = 4.0;

/// The least background luminance contrast is relative to, in cd/m².
const MIN_BACKGROUND: f64 = 0.01;
/// The largest contrast.
const MAX_CONTRAST: f64 = 1000.0;
/// The lowest frequency that a band but the last must have, in cycles per degree.
const MIN_FREQUENCY: f64 = 0.2;
/// The frequency the sensitivity of the last band is taken at.
const BASE_FREQUENCY: f64 = 0.1;

/// The smallest side of an image. The original fails on images with a side of 1.
const MIN_SIDE: u32 = 2;

/// Options controlling a CVVDP computation.
///
/// There is no default, because the score depends on the display and this crate does not
/// guess it. The original uses [`CvvdpDisplay::STANDARD_4K`] if it is not told.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CvvdpOptions {
    /// The display the images are shown on, and how it is viewed.
    pub display: CvvdpDisplay,
}

impl CvvdpOptions {
    /// Options for the given display.
    pub const fn new(display: CvvdpDisplay) -> Self {
        Self { display }
    }

    /// Sets the display.
    pub const fn with_display(mut self, display: CvvdpDisplay) -> Self {
        self.display = display;
        self
    }
}

/// Computes the CVVDP score of `distorted` against `reference`, in just-objectionable
/// differences (JOD), for HDR and SDR.
///
/// Identical images score exactly 10, and lower is worse. A score of 9 means that, of
/// viewers shown the distorted image and a perfect one, 75% would choose the perfect one.
/// Large distortions can score below 0. The images are not interchangeable: how well a
/// difference is seen depends on the luminance of the reference.
///
/// The metric compares contrast, which is relative to the luminance around it in the same
/// image. If a whole image becomes brighter or darker and its contrast stays the same, the
/// score hardly changes: two images of a single gray each score 10.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
///
/// # Assumed input
///
/// - **Display:** the options state it. Samples are converted to its light, with its peak,
///   its black, and what it reflects of the room. This is the display model of the
///   original, not the conversion that the other metrics of light in this crate share.
/// - **Color:** that of the display, with the same primaries and transfer function. Any is
///   possible if the display takes it. For primaries other than those of BT.709, BT.2020,
///   and Display P3, whose matrices are those of the original, the matrix to CIE XYZ is
///   derived from the chromaticities. The original has a table of matrices for some of them,
///   such as Adobe RGB and ProPhoto RGB, whose white is rounded differently. That moves a
///   score by up to 0.01 JOD.
/// - **Luminance:** linear images must state their peak luminance with
///   [`ColorSpace::with_peak_luminance`](crate::ColorSpace::with_peak_luminance), which
///   says how bright a sample of 1 is. Anything else does not have to, because the display
///   decides. If it does, the value must be that of the display.
/// - **Encoding:** `Bt709` is decoded with the display curve of BT.1886, a power of 2.4. The
///   color space that the original calls `BT.709` has the sRGB curve instead: state `Srgb`
///   for its scores. HLG has the system gamma of the original, which depends on the ambient
///   light, and is applied to the luminance of the primaries of BT.2020 whatever those of
///   the images are, as in the original. A black HLG pixel is shown as black. If the gamma
///   is below 1, which takes a peak above 1000 cd/m² in a bright room, the original
///   multiplies zero by infinity for it and fails.
/// - **Value range:** 0 to 1 of full scale for PQ and HLG. A display cannot show less than
///   its black or more than its peak, so other samples outside that range are clamped, and
///   so are PQ and linear samples that ask for more light than the peak or less than
///   0.005 cd/m². The original does so too.
/// - **Size:** at least 2 by 2 pixels. The images are taken to be shown pixel for pixel, so
///   do not resize them to the resolution of the display.
/// - **Gray** is scored as the same image in RGB. The original gives gray files another
///   score, because it uses their luminance as the two color channels as well.
/// - **Alpha** is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`], [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ in size, bit depth, or color space.
/// - [`Error::ImageTooSmall`] if a side is shorter than 2 pixels.
/// - [`Error::UnsupportedColor`] if the color of the images is not that of the display, if
///   linear images do not state their luminance, or if the light of a pixel overflows, which
///   takes a display or a room that cannot exist.
/// - [`Error::SampleOutOfRange`] if a PQ or HLG sample is outside 0 to 1.
///
/// # Examples
///
/// ```
/// use iqa::{CvvdpDisplay, CvvdpOptions, Image, cvvdp};
///
/// let reference = Image::srgb8(64, 64, vec![128; 64 * 64 * 3])?;
/// let distorted = Image::srgb8(64, 64, (0..64 * 64 * 3).map(|i| 120 + (i % 16) as u8).collect())?;
///
/// let score = cvvdp(&reference, &distorted, CvvdpOptions::new(CvvdpDisplay::STANDARD_4K))?;
/// assert!((7.0..9.0).contains(&score), "{score}");
///
/// // From further away the difference is harder to see.
/// let far = CvvdpDisplay::STANDARD_4K.with_pixels_per_degree(150.0)?;
/// assert!(cvvdp(&reference, &distorted, CvvdpOptions::new(far))? > score);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn cvvdp<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: CvvdpOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let color = reference.color_space();
    let channels = Channels::new(&opts.display, color, METRIC)?;
    reference.check_min_size(MIN_SIDE)?;
    // The curves of these two are defined only from 0 to 1.
    if matches!(
        color.transfer(),
        TransferFunction::Pq | TransferFunction::Hlg
    ) {
        reference.check_native_range(METRIC)?;
        distorted.check_native_range(METRIC)?;
    }

    let (width, height) = reference.dimensions();
    let frequencies = band_frequencies(width.min(height), opts.display.pixels_per_degree());

    let mut reference = read(&reference, &channels)?;
    let mut distorted = read(&distorted, &channels)?;
    // Per channel, the sum over the bands.
    let mut sums = [0.0; 3];
    let mut add = |differences: [f64; 3]| {
        for (sum, difference) in sums.iter_mut().zip(differences) {
            *sum += power(POOL_BANDS)(difference);
        }
    };
    for (band, &frequency) in frequencies.iter().enumerate() {
        // The original halves these bands when it takes the pyramid apart, and doubles
        // them again here.
        let gain = if band == 0 { 1.0 } else { 2.0 };
        let (next_reference, background) = split(&mut reference, gain);
        let (next_distorted, _) = split(&mut distorted, gain);
        let sensitivity = Sensitivity::at(frequency);
        add(masked_difference(
            reference,
            distorted,
            &background,
            &sensitivity,
        ));
        (reference, distorted) = (next_reference, next_distorted);
    }
    add(base_difference(&reference, &distorted));

    let pooled: f64 = sums
        .iter()
        .map(|&sum| power(POOL_BANDS)(root(POOL_BANDS)(sum)))
        .sum();
    Ok(jod(root(POOL_BANDS)(pooled) * IMAGE_SCALE))
}

/// The achromatic, red-green, and violet-yellow channel of an image.
type Opponent = [Plane; 3];

/// Reads an image as the opponent channels of the light the display shows for it.
fn read<F: PixelFormat>(image: &ImageView<'_, F>, channels: &Channels) -> Result<Opponent> {
    let (width, height) = image.dimensions();
    let mut planes = [(); 3].map(|()| Plane::new(width as usize, height as usize));
    let max = image.max_value();
    let mut at = 0;
    for y in 0..height {
        for x in 0..width {
            let values = channels.of(image.rgb_at(x, y).map(|v| v / max));
            // It has a share of R, G, and B, so it is not finite if one of them is not.
            if !values[0].is_finite() {
                return Err(Error::UnsupportedColor {
                    metric: METRIC,
                    reason: "the light of a pixel is not a finite number \
                             on so extreme a display",
                });
            }
            for (plane, value) in planes.iter_mut().zip(values) {
                plane.data[at] = value;
            }
            at += 1;
        }
    }
    Ok(planes)
}

/// The spatial frequency in cycles per degree of every band but the last, which has the
/// rest of the image. `side` is the shorter side.
fn band_frequencies(side: u32, pixels_per_degree: f64) -> Vec<f64> {
    let nyquist = pixels_per_degree / 2.0;
    let octaves = (0..).map(|octave| 0.3228 * 0.5_f64.powi(octave));
    let relative = std::iter::once(1.0).chain(octaves);
    // Each band halves the image. The last one keeps at least two pixels of its side.
    let most = (side.ilog2() as usize).saturating_sub(1);
    let mut frequencies = Vec::with_capacity(most);
    for frequency in relative.map(|f| f * nyquist).take(most) {
        frequencies.push(frequency);
        if frequency <= MIN_FREQUENCY {
            break;
        }
    }
    frequencies
}

/// Replaces an image by the contrast of its highest band, multiplied by `gain`. Returns the
/// rest of the image, at half the size, and the background luminance of each pixel.
fn split(image: &mut Opponent, gain: f64) -> (Opponent, Plane) {
    let next = image.each_ref().map(Plane::reduce);
    let (width, height) = (image[0].width, image[0].height);
    let subtract = |plane: &mut Plane, low: &Plane| {
        for (value, low) in plane.data.iter_mut().zip(&low.data) {
            *value -= low;
        }
    };
    let mut background = next[0].expand(width, height);
    subtract(&mut image[0], &background);
    for channel in [1, 2] {
        subtract(&mut image[channel], &next[channel].expand(width, height));
    }
    for value in &mut background.data {
        *value = value.max(MIN_BACKGROUND);
    }
    for plane in image {
        for (value, &background) in plane.data.iter_mut().zip(&background.data) {
            *value = gain * (*value / background).min(MAX_CONTRAST);
        }
    }
    (next, background)
}

/// The visible difference of a band in each channel, given its contrast in both images.
fn masked_difference(
    mut reference: Opponent,
    mut distorted: Opponent,
    background: &Plane,
    sensitivity: &Sensitivity,
) -> [f64; 3] {
    for (i, &luminance) in background.data.iter().enumerate() {
        let sensitivity = sensitivity.of(luminance);
        for channel in 0..3 {
            let scale = sensitivity[channel] * CHANNEL_GAIN[channel];
            reference[channel].data[i] *= scale;
            distorted[channel].data[i] *= scale;
        }
    }

    // Only contrast that both images have masks a difference.
    let gain = 10_f64.powf(MASK_C);
    let mut masks = [0, 1, 2].map(|channel| {
        let mut mask = reference[channel].clone();
        for (value, other) in mask.data.iter_mut().zip(&distorted[channel].data) {
            *value = value.abs().min(other.abs());
        }
        mask.blur();
        let power = power(MASK_Q[channel]);
        for value in &mut mask.data {
            *value = power(*value * gain);
        }
        mask
    });
    let weights = CROSS_MASKING.map(|row| row.map(f64::exp2));
    for i in 0..background.data.len() {
        let mask = masks.each_ref().map(|mask| mask.data[i]);
        for channel in 0..3 {
            masks[channel].data[i] = (0..3).map(|from| mask[from] * weights[from][channel]).sum();
        }
    }

    let largest = 10_f64.powf(D_MAX);
    let power = power(MASK_P);
    [0, 1, 2].map(|channel| {
        let pair = reference[channel].data.iter().zip(&distorted[channel].data);
        pool(pair.zip(&masks[channel].data).map(|((r, d), mask)| {
            let difference = power((d - r).abs()) / (1.0 + mask);
            largest * difference / (largest + difference)
        }))
    })
}

/// The visible difference in each channel of what is left of the images after the bands.
/// Nothing masks it.
fn base_difference(reference: &Opponent, distorted: &Opponent) -> [f64; 3] {
    let background = |image: &Opponent| {
        let luminance = &image[0].data;
        let sum: f64 = luminance.iter().map(|v| v.max(MIN_BACKGROUND)).sum();
        sum / luminance.len() as f64
    };
    let (r_background, d_background) = (background(reference), background(distorted));
    let sensitivity = Sensitivity::at(BASE_FREQUENCY).of(r_background);
    [0, 1, 2].map(|channel| {
        let pair = reference[channel].data.iter().zip(&distorted[channel].data);
        let difference = pool(pair.map(|(r, d)| {
            let r = (r / r_background).min(MAX_CONTRAST);
            let d = (d / d_background).min(MAX_CONTRAST);
            (d - r).abs() * sensitivity[channel]
        }));
        difference * BASE_WEIGHT[channel]
    })
}

/// Pools the differences of the pixels of a band.
fn pool(differences: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = differences.len() as f64;
    let sum: f64 = differences.map(power(POOL_PIXELS)).sum();
    root(POOL_PIXELS)(sum / count)
}

/// Keeps the slope of a power finite at zero (`safe_pow` of the original, which is trained
/// with it).
const EPSILON: f64 = 0.00001;

fn power(exponent: f64) -> impl Fn(f64) -> f64 {
    let at_zero = EPSILON.powf(exponent);
    move |value| (value + EPSILON).powf(exponent) - at_zero
}

fn root(exponent: f64) -> impl Fn(f64) -> f64 {
    power(1.0 / exponent)
}

/// Maps a difference to JOD. Close to 10 the power is replaced by a line.
fn jod(difference: f64) -> f64 {
    const LINEAR_UP_TO: f64 = 0.1;
    if difference <= LINEAR_UP_TO {
        10.0 - JOD_A * LINEAR_UP_TO.powf(JOD_EXP - 1.0) * difference
    } else {
        10.0 - JOD_A * difference.powf(JOD_EXP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_differences_continue_the_curve_of_large_ones() {
        assert_eq!(jod(0.0), 10.0);
        let (line, curve) = (jod(0.1), jod(0.1_f64.next_up()));
        assert!((line - curve).abs() < 1e-12, "{line}, {curve}");
        assert!((jod(0.05) - (10.0 + line) / 2.0).abs() < 1e-12);
    }
}
