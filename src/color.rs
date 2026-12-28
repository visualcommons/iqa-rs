//! The color an image declares: primaries, transfer function, and luminance.
//!
//! [`ColorSpace`] is a plain runtime value. The caller states it; nothing in
//! this crate guesses it from the pixels or falls back to a default. Metrics
//! refuse a pair of images whose colors differ, and any color they do not
//! handle.

use crate::error::{Error, Result};

/// CIE 1931 `(x, y)` chromaticity of the D65 white, as rounded by BT.709.
const D65: (f64, f64) = (0.3127, 0.3290);

/// Weights of R, G, and B in Rec. 709 luma (ITU-R BT.709, item 3.2).
const LUMA_709: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// Weights of R, G, and B in Rec. 2020 luma (ITU-R BT.2020, table 4).
const LUMA_2020: [f64; 3] = [0.2627, 0.6780, 0.0593];

/// The Bradford matrix, from CIE XYZ to sharpened cone responses (ICC.1:2022,
/// annex E).
const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// The luminance of a full-scale PQ signal, in cd/m² (SMPTE ST 2084).
const PQ_PEAK_LUMINANCE: f32 = 10_000.0;

/// The red, green, and blue primaries of an RGB color space, and its white.
///
/// Each is a CIE 1931 `(x, y)` chromaticity. Use a constant for a standard set
/// and [`Primaries::new`] for any other. Two values are equal when all four
/// chromaticities are, however they were built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Primaries {
    red: (f64, f64),
    green: (f64, f64),
    blue: (f64, f64),
    white: (f64, f64),
}

impl Primaries {
    /// ITU-R BT.709, which sRGB shares.
    pub const BT709: Self = Self {
        red: (0.640, 0.330),
        green: (0.300, 0.600),
        blue: (0.150, 0.060),
        white: D65,
    };

    /// Display P3: the DCI-P3 primaries with a D65 white (SMPTE EG 432-1).
    pub const DISPLAY_P3: Self = Self {
        red: (0.680, 0.320),
        green: (0.265, 0.690),
        blue: (0.150, 0.060),
        white: D65,
    };

    /// ITU-R BT.2020, which BT.2100 shares.
    pub const BT2020: Self = Self {
        red: (0.708, 0.292),
        green: (0.170, 0.797),
        blue: (0.131, 0.046),
        white: D65,
    };

    /// Primaries with the given CIE 1931 `(x, y)` chromaticities.
    ///
    /// The values are taken as they are: a set that is merely close to a
    /// standard one does not compare equal to it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidColor`] unless
    ///
    /// - the white lies inside the triangle the primaries span. Outside it, or
    ///   with primaries on one line, no mix of positive amounts of the primaries
    ///   gives white; and
    /// - the `y` of the white is positive. It is the white's share of luminance,
    ///   so no light has one that is zero or negative. A primary may: those of
    ///   ACES AP0 are not all real colors.
    ///
    /// # Examples
    ///
    /// ```
    /// use iqa::Primaries;
    ///
    /// // Adobe RGB (1998)
    /// let adobe = Primaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), (0.3127, 0.3290))?;
    /// assert_ne!(adobe, Primaries::BT709);
    /// # Ok::<(), iqa::Error>(())
    /// ```
    pub fn new(
        red: (f64, f64),
        green: (f64, f64),
        blue: (f64, f64),
        white: (f64, f64),
    ) -> Result<Self> {
        // Twice the signed area of a triangle.
        let area = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
            (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)
        };
        let whole = area(red, green, blue);
        // Barycentric coordinates of the white. Written so that NaN fails too.
        let inside = [
            area(white, green, blue) / whole,
            area(red, white, blue) / whole,
            area(red, green, white) / whole,
        ]
        .iter()
        .all(|&share| share > 0.0 && share.is_finite());
        if !inside {
            return Err(Error::InvalidColor {
                reason: "the white point must lie inside the triangle of the primaries",
            });
        }
        if white.1 <= 0.0 {
            return Err(Error::InvalidColor {
                reason: "the y chromaticity of the white point must be greater than zero",
            });
        }
        Ok(Self {
            red,
            green,
            blue,
            white,
        })
    }

    /// Chromaticity of the red primary.
    pub const fn red(&self) -> (f64, f64) {
        self.red
    }

    /// Chromaticity of the green primary.
    pub const fn green(&self) -> (f64, f64) {
        self.green
    }

    /// Chromaticity of the blue primary.
    pub const fn blue(&self) -> (f64, f64) {
        self.blue
    }

    /// Chromaticity of the white point.
    pub const fn white(&self) -> (f64, f64) {
        self.white
    }
}

// Each metric uses a different subset of these.
#[allow(dead_code)]
impl Primaries {
    /// The matrix from linear RGB to CIE XYZ, scaled so that white has `Y = 1`
    /// (SMPTE RP 177). Its middle row is the luminance of each primary.
    pub(crate) fn to_xyz(self) -> Matrix {
        let [r, g, b] = [self.red, self.green, self.blue].map(|(x, y)| [x, y, 1.0 - x - y]);
        let columns = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        let amounts = apply(&inverse(&columns), xyz_of(self.white));
        columns.map(|row| [0, 1, 2].map(|i| row[i] * amounts[i]))
    }

    /// The matrix from linear RGB to CIE XYZ as seen under D65, and the XYZ of
    /// that D65 white.
    ///
    /// Colors under another white are adapted with the linear Bradford transform,
    /// as ICC profiles are. For a D65 white the transform changes nothing.
    pub(crate) fn to_xyz_d65(self) -> (Matrix, [f64; 3]) {
        let white = xyz_of(D65);
        let (from, to) = (
            apply(&BRADFORD, xyz_of(self.white)),
            apply(&BRADFORD, white),
        );
        let scaled = [0, 1, 2].map(|i| BRADFORD[i].map(|v| v * (to[i] / from[i])));
        let adapt = multiply(&inverse(&BRADFORD), &scaled);
        (multiply(&adapt, &self.to_xyz()), white)
    }

    /// The matrix from linear RGB to linear RGB with the primaries of BT.2020, which
    /// BT.2100 shares. A white other than D65 is adapted as by
    /// [`to_xyz_d65`](Self::to_xyz_d65).
    fn to_bt2020(self) -> Matrix {
        if self == Self::BT2020 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        multiply(&inverse(&Self::BT2020.to_xyz()), &self.to_xyz_d65().0)
    }

    /// Weights of R, G, and B in luma.
    ///
    /// They are the ones the recommendation prints for BT.709 and BT.2020, and
    /// otherwise the luminance of each primary, which is how those two were
    /// derived too (ITU-T H.273, matrix coefficients 12).
    pub(crate) fn luma_weights(self) -> [f64; 3] {
        if self == Self::BT709 {
            LUMA_709
        } else if self == Self::BT2020 {
            LUMA_2020
        } else {
            self.to_xyz()[1]
        }
    }
}

/// A 3x3 matrix, as rows.
pub(crate) type Matrix = [[f64; 3]; 3];

/// The CIE XYZ, with `Y = 1`, of an `(x, y)` chromaticity.
#[allow(dead_code)]
fn xyz_of((x, y): (f64, f64)) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// The product of a matrix and a column vector.
#[allow(dead_code)]
pub(crate) fn apply(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

#[allow(dead_code)]
pub(crate) fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    a.map(|row| [0, 1, 2].map(|c| row[0] * b[0][c] + row[1] * b[1][c] + row[2] * b[2][c]))
}

/// The inverse, by cofactors. Primaries that span a triangle have one.
#[allow(dead_code)]
fn inverse(m: &Matrix) -> Matrix {
    // The cofactor at row `r`, column `c`: cyclic indices carry its sign.
    let cofactor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det = m[0][0] * cofactor(0, 0) + m[0][1] * cofactor(0, 1) + m[0][2] * cofactor(0, 2);
    [0, 1, 2].map(|r| [0, 1, 2].map(|c| cofactor(c, r) / det))
}

/// How sample values encode light.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TransferFunction {
    /// The piecewise sRGB curve (IEC 61966-2-1).
    Srgb,
    /// The ITU-R BT.709 curve, which BT.601 and BT.2020 share.
    Bt709,
    /// A pure power law: light is the sample value raised to this exponent, for
    /// example `2.2`.
    Gamma(f64),
    /// Sample values are proportional to light.
    Linear,
    /// Perceptual quantizer (SMPTE ST 2084, ITU-R BT.2100). A full-scale sample
    /// is always 10,000 cd/m².
    Pq,
    /// Hybrid log-gamma (ITU-R BT.2100). The light it stands for depends on the
    /// display; see [`ColorSpace::with_peak_luminance`].
    Hlg,
}

/// A transfer function that turns samples into light relative to full scale: a
/// linear segment up to `threshold`, then a power law.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Curve {
    threshold: f64,
    slope: f64,
    offset: f64,
    scale: f64,
    exponent: f64,
}

#[allow(dead_code, reason = "used only by metrics that need light")]
impl Curve {
    /// A pure power law.
    pub(crate) const fn power(exponent: f64) -> Self {
        Self {
            threshold: f64::NEG_INFINITY,
            slope: 1.0,
            offset: 0.0,
            scale: 1.0,
            exponent,
        }
    }

    /// The light of a sample whose full scale is `1.0`.
    ///
    /// Negative samples mirror positive ones, as in extended sRGB (CSS Color 4).
    pub(crate) fn decode(&self, value: f64) -> f64 {
        let magnitude = value.abs();
        let light = if magnitude <= self.threshold {
            magnitude / self.slope
        } else {
            ((magnitude + self.offset) / self.scale).powf(self.exponent)
        };
        light.copysign(value)
    }

    /// The sample that decodes to `light`, which must be on the power law.
    fn encode(&self, light: f64) -> f64 {
        light.powf(1.0 / self.exponent) * self.scale - self.offset
    }
}

#[allow(dead_code, reason = "used only by metrics that need light")]
impl TransferFunction {
    /// The curve from samples to relative light, or `None` for PQ and HLG, whose
    /// light is not relative to a white of the same signal.
    ///
    /// `Bt709` is the inverse of the camera curve the recommendation defines, as
    /// in libjxl. It is not the display curve of BT.1886, which is `Gamma(2.4)`.
    pub(crate) fn sdr_curve(self) -> Option<Curve> {
        match self {
            // IEC 61966-2-1
            Self::Srgb => Some(Curve {
                threshold: 0.04045,
                slope: 12.92,
                offset: 0.055,
                scale: 1.055,
                exponent: 2.4,
            }),
            // ITU-R BT.709, item 1.2, inverted
            Self::Bt709 => Some(Curve {
                threshold: 0.081,
                slope: 4.5,
                offset: 0.099,
                scale: 1.099,
                exponent: 1.0 / 0.45,
            }),
            Self::Gamma(gamma) => Some(Curve::power(gamma)),
            Self::Linear => Some(Curve::power(1.0)),
            Self::Pq | Self::Hlg => None,
        }
    }
}

// The constants of PQ (ITU-R BT.2100-3, table 4).
const PQ_M1: f64 = 2610.0 / 16_384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// The light in cd/m² of a PQ signal from 0 to 1: the EOTF of BT.2100-3, table 4.
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
pub(crate) fn pq_light(signal: f64) -> f64 {
    let root = signal.powf(1.0 / PQ_M2);
    let ratio = (root - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * root);
    f64::from(PQ_PEAK_LUMINANCE) * ratio.powf(1.0 / PQ_M1)
}

/// The PQ signal of light in cd/m², which must not be negative: the inverse EOTF of
/// BT.2100-3, table 4.
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
pub(crate) fn pq_signal(light: f64) -> f64 {
    let power = (light / f64::from(PQ_PEAK_LUMINANCE)).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * power) / (1.0 + PQ_C3 * power)).powf(PQ_M2)
}

// The constants of HLG (ITU-R BT.2100-3, table 5).
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
/// `0.5 - a ln(4a)`, which is not a constant expression.
const HLG_C: f64 = 0.559_910_729_529_562;

/// The scene light, relative to its maximum, of an HLG signal from 0 to 1: the
/// inverse OETF of BT.2100-3, table 5.
///
/// The constants of the table are rounded, so full scale is 1 + 2.7e-8.
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
pub(crate) fn hlg_scene_light(signal: f64) -> f64 {
    if signal <= 0.5 {
        signal * signal / 3.0
    } else {
        (((signal - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

/// The system gamma of HLG on a display with a nominal peak luminance of `peak` cd/m²
/// (BT.2100-3, note 5f), not rounded.
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
fn hlg_system_gamma(peak: f64) -> f64 {
    let ratio = peak / 1000.0;
    if (400.0..=2000.0).contains(&peak) {
        1.2 + 0.42 * ratio.log10()
    } else {
        1.2 * 1.111_f64.powf(ratio.log2())
    }
}

/// The conversion from samples of one color space to the light a display shows for
/// them. The display is black where the light is zero.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
pub(crate) struct DisplayLight {
    to_bt2020: Matrix,
    eotf: Eotf,
}

/// How a display turns samples into light.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code, reason = "used only by metrics that need absolute light")]
enum Eotf {
    Relative { curve: Curve, peak: f64 },
    Pq,
    Hlg { peak: f64, gamma: f64 },
}

#[allow(dead_code, reason = "used only by metrics that need absolute light")]
impl DisplayLight {
    /// `None` if `color` does not say how bright full scale is.
    pub(crate) fn new(color: ColorSpace) -> Option<Self> {
        let peak = f64::from(color.peak_luminance()?);
        // BT.709 defines what a camera does. A display follows BT.1886, whose curve
        // is a power of 2.4 if black is zero (BT.2124-0, annex 2, conversion 5).
        let shown = match color.transfer {
            TransferFunction::Bt709 => TransferFunction::Gamma(2.4),
            transfer => transfer,
        };
        let eotf = match (shown.sdr_curve(), shown) {
            (Some(curve), _) => Eotf::Relative { curve, peak },
            (None, TransferFunction::Hlg) => Eotf::Hlg {
                peak,
                gamma: hlg_system_gamma(peak),
            },
            (None, _) => Eotf::Pq,
        };
        Some(Self {
            to_bt2020: color.primaries.to_bt2020(),
            eotf,
        })
    }

    /// The light of an RGB sample triple whose full scale is `1.0`, as linear R, G, and
    /// B in cd/m² with the primaries of BT.2100.
    ///
    /// The light can be negative, for colors outside the gamut of these primaries. It
    /// is NaN for an HLG color other than black whose luminance is not positive, to
    /// which the system gamma cannot be applied.
    pub(crate) fn light(&self, rgb: [f64; 3]) -> [f64; 3] {
        let (linear, scale) = self.linear(rgb);
        apply(&self.to_bt2020, linear).map(|v| v * scale)
    }

    /// The same light as [`light`](Self::light), with the primaries that the color
    /// space declares.
    pub(crate) fn declared_light(&self, rgb: [f64; 3]) -> [f64; 3] {
        let (linear, scale) = self.linear(rgb);
        linear.map(|v| v * scale)
    }

    /// Linear R, G, and B with the declared primaries, and the factor that makes them
    /// light in cd/m².
    fn linear(&self, rgb: [f64; 3]) -> ([f64; 3], f64) {
        match self.eotf {
            Eotf::Relative { curve, peak } => (rgb.map(|v| curve.decode(v)), peak),
            Eotf::Pq => (rgb.map(pq_light), 1.0),
            Eotf::Hlg { peak, gamma } => {
                let signal = rgb.map(hlg_scene_light);
                let scene = apply(&self.to_bt2020, signal);
                if scene == [0.0; 3] {
                    // The gamma of a dim display is below 1, and the factor infinite.
                    return (signal, 0.0);
                }
                let luminance: f64 = (0..3).map(|i| LUMA_2020[i] * scene[i]).sum();
                if luminance <= 0.0 {
                    return (signal, f64::NAN);
                }
                (signal, peak * luminance.powf(gamma - 1.0))
            }
        }
    }
}

/// Which code values carry the signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SignalRange {
    /// Every code value, from zero to the maximum of the bit depth.
    Full,
    /// Part of the code values, as in most video (16 to 235 at 8 bits).
    Limited,
}

/// The color space of an image: primaries, transfer function, and, where it is
/// known, the luminance of a full-scale sample.
///
/// The signal is always full-range RGB, or gray encoded with the same transfer
/// function. For a gray image the white point of the primaries still applies.
///
/// # Examples
///
/// ```
/// use iqa::{ColorSpace, Primaries, TransferFunction};
///
/// let p3 = ColorSpace::new(Primaries::DISPLAY_P3, TransferFunction::Srgb)?;
/// assert_eq!(p3, ColorSpace::DISPLAY_P3);
///
/// let hlg = ColorSpace::BT2100_HLG.with_peak_luminance(1000.0)?;
/// assert_eq!(hlg.peak_luminance(), Some(1000.0));
/// # Ok::<(), iqa::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorSpace {
    primaries: Primaries,
    transfer: TransferFunction,
    /// Never set for PQ, whose luminance is fixed.
    peak_luminance: Option<f32>,
}

impl ColorSpace {
    /// sRGB (IEC 61966-2-1), with no stated luminance.
    pub const SRGB: Self = Self::unchecked(Primaries::BT709, TransferFunction::Srgb);

    /// Display P3 with the sRGB transfer function, with no stated luminance.
    pub const DISPLAY_P3: Self = Self::unchecked(Primaries::DISPLAY_P3, TransferFunction::Srgb);

    /// ITU-R BT.2100 with PQ.
    pub const BT2100_PQ: Self = Self::unchecked(Primaries::BT2020, TransferFunction::Pq);

    /// ITU-R BT.2100 with HLG, with no stated luminance.
    pub const BT2100_HLG: Self = Self::unchecked(Primaries::BT2020, TransferFunction::Hlg);

    /// Linear light with the primaries of BT.709, with no stated luminance.
    #[allow(dead_code, reason = "used only by the display models of CVVDP")]
    pub(crate) const LINEAR_BT709: Self =
        Self::unchecked(Primaries::BT709, TransferFunction::Linear);

    const fn unchecked(primaries: Primaries, transfer: TransferFunction) -> Self {
        Self {
            primaries,
            transfer,
            peak_luminance: None,
        }
    }

    /// A color space with the given primaries and transfer function.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOption`] for a [`TransferFunction::Gamma`] whose
    /// exponent is not finite and positive.
    pub fn new(primaries: Primaries, transfer: TransferFunction) -> Result<Self> {
        if let TransferFunction::Gamma(gamma) = transfer {
            Error::check_positive("gamma", gamma)?;
        }
        Ok(Self::unchecked(primaries, transfer))
    }

    /// The color space of two ITU-T H.273 code points: `ColourPrimaries` (table 2) and
    /// `TransferCharacteristics` (table 3).
    ///
    /// These two describe samples that are full-range RGB or gray. The other fields of
    /// H.273, matrix coefficients and the range, say how a file stores them, which its
    /// decoder undoes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedCodePoint`] for a code point that is unspecified,
    /// reserved, or has no counterpart here.
    ///
    /// # Examples
    ///
    /// ```
    /// use iqa::ColorSpace;
    ///
    /// assert_eq!(ColorSpace::from_cicp(1, 13)?, ColorSpace::SRGB);
    /// assert_eq!(ColorSpace::from_cicp(9, 16)?, ColorSpace::BT2100_PQ);
    /// assert!(ColorSpace::from_cicp(2, 2).is_err());
    /// # Ok::<(), iqa::Error>(())
    /// ```
    pub fn from_cicp(color_primaries: u16, transfer_characteristics: u16) -> Result<Self> {
        Self::new(
            cicp_primaries(color_primaries)?,
            cicp_transfer(transfer_characteristics)?,
        )
    }

    /// States the luminance, in cd/m², at which a full-scale sample (`1.0` in
    /// floating point) is displayed.
    ///
    /// For HLG this is the nominal peak of the display. Floating-point samples
    /// above `1.0` stand for more than this luminance.
    ///
    /// Leave it out when it is not known. Metrics that need it then return an
    /// error instead of assuming a value.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidOption`] if the luminance is not finite and positive.
    /// - [`Error::InvalidColor`] for PQ, which fixes its own luminance.
    pub fn with_peak_luminance(mut self, luminance: f32) -> Result<Self> {
        Error::check_positive("peak_luminance", luminance.into())?;
        if self.transfer == TransferFunction::Pq {
            return Err(Error::InvalidColor {
                reason: "PQ fixes the luminance of a full-scale sample at 10,000 cd/m²",
            });
        }
        self.peak_luminance = Some(luminance);
        Ok(self)
    }

    /// States the range of the signal, as a decoder reports it.
    ///
    /// Only full range is supported, so this either changes nothing or fails.
    /// It exists so that code handling video passes the range on and gets an
    /// error, rather than scoring limited-range samples as full-range ones.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitedRange`] for [`SignalRange::Limited`].
    pub fn with_range(self, range: SignalRange) -> Result<Self> {
        match range {
            SignalRange::Full => Ok(self),
            SignalRange::Limited => Err(Error::LimitedRange),
        }
    }

    /// The primaries and white point.
    pub const fn primaries(&self) -> Primaries {
        self.primaries
    }

    /// The transfer function.
    pub const fn transfer(&self) -> TransferFunction {
        self.transfer
    }

    /// The luminance of a full-scale sample in cd/m², or `None` if it was not
    /// stated. Always 10,000 for PQ.
    pub const fn peak_luminance(&self) -> Option<f32> {
        match self.transfer {
            TransferFunction::Pq => Some(PQ_PEAK_LUMINANCE),
            _ => self.peak_luminance,
        }
    }

    /// The weights of Rec. 709 luma, for the modes that name it. Fails for any
    /// other primaries, even for gray images, which need no weights.
    #[allow(dead_code, reason = "unused when no metric has luma modes")]
    pub(crate) fn luma709_weights(&self, metric: &'static str) -> Result<[f64; 3]> {
        if self.primaries == Primaries::BT709 {
            return Ok(LUMA_709);
        }
        Err(Error::UnsupportedColor {
            metric,
            reason: "the Luma709 mode needs BT.709 primaries; the Luma mode takes any",
        })
    }

    /// The largest sample the C++ metrics are given, where `1.0` is full scale. ΔE ITP
    /// follows it for PQ and HLG.
    ///
    /// Their arithmetic is single-precision and filters whole rows and columns, so
    /// one sample with too much light ruins the score of the entire image.
    ///
    /// - PQ is defined from 0 to 1 (ITU-R BT.2100, table 4), and HLG reaches the peak
    ///   of the display at 1 (table 5). Above that, PQ has a pole at 1.99 and HLG grows
    ///   exponentially.
    /// - sRGB takes samples up to the largest finite 16-bit float. libjxl decodes
    ///   it with an approximation that levels off far below that.
    /// - The rest are decoded exactly, so there the light is what ends at that
    ///   number. In Display P3, a sample of 1,000 (1.4e7 times white) already
    ///   turns a SSIMULACRA2 score of -10 into one of -27,000.
    #[allow(dead_code, reason = "unused when no C++ metric is enabled")]
    pub(crate) fn max_native_sample(&self) -> f64 {
        const LARGEST_F16: f64 = 65_504.0;
        if self.primaries == Primaries::BT709 && self.transfer == TransferFunction::Srgb {
            return LARGEST_F16;
        }
        self.transfer
            .sdr_curve()
            .map_or(1.0, |curve| curve.encode(LARGEST_F16).min(LARGEST_F16))
    }

    /// The form in which the C++ metrics take this color. They ignore a stated
    /// luminance here, because it does not change the encoding.
    #[allow(dead_code, reason = "unused when no C++ metric is enabled")]
    pub(crate) fn to_native(self) -> NativeColor {
        let pair = |(x, y)| [x, y];
        let (transfer, gamma) = match self.transfer {
            TransferFunction::Srgb => (0, 1.0),
            TransferFunction::Bt709 => (1, 1.0),
            TransferFunction::Gamma(gamma) => (2, gamma),
            TransferFunction::Linear => (3, 1.0),
            TransferFunction::Pq => (4, 1.0),
            TransferFunction::Hlg => (5, 1.0),
        };
        NativeColor {
            red: pair(self.primaries.red),
            green: pair(self.primaries.green),
            blue: pair(self.primaries.blue),
            white: pair(self.primaries.white),
            gamma,
            transfer,
        }
    }
}

pub(crate) const UNSPECIFIED: &str = "it means that the value is unspecified";
pub(crate) const RESERVED: &str = "it is reserved";

/// The primaries of a `ColourPrimaries` code point (H.273, table 2).
fn cicp_primaries(code: u16) -> Result<Primaries> {
    /// Illuminant C, as H.273 rounds it.
    const C: (f64, f64) = (0.310, 0.316);

    let refused = |reason| {
        Err(Error::UnsupportedCodePoint {
            name: "color primaries",
            code,
            reason,
        })
    };
    match code {
        1 => Ok(Primaries::BT709),
        2 => refused(UNSPECIFIED),
        4 => Primaries::new((0.67, 0.33), (0.21, 0.71), (0.14, 0.08), C),
        5 => Primaries::new((0.64, 0.33), (0.29, 0.60), (0.15, 0.06), D65),
        6 | 7 => Primaries::new((0.630, 0.340), (0.310, 0.595), (0.155, 0.070), D65),
        8 => Primaries::new((0.681, 0.319), (0.243, 0.692), (0.145, 0.049), C),
        9 => Ok(Primaries::BT2020),
        10 => Primaries::new((1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0 / 3.0, 1.0 / 3.0)),
        11 => Primaries::new(
            (0.680, 0.320),
            (0.265, 0.690),
            (0.150, 0.060),
            (0.314, 0.351),
        ),
        12 => Ok(Primaries::DISPLAY_P3),
        22 => Primaries::new((0.630, 0.340), (0.295, 0.605), (0.155, 0.077), D65),
        _ => refused(RESERVED),
    }
}

/// The function of a `TransferCharacteristics` code point (H.273, table 3).
fn cicp_transfer(code: u16) -> Result<TransferFunction> {
    let reason = match code {
        1 | 6 | 14 | 15 => return Ok(TransferFunction::Bt709),
        4 => return Ok(TransferFunction::Gamma(2.2)),
        5 => return Ok(TransferFunction::Gamma(2.8)),
        8 => return Ok(TransferFunction::Linear),
        13 => return Ok(TransferFunction::Srgb),
        16 => return Ok(TransferFunction::Pq),
        18 => return Ok(TransferFunction::Hlg),
        2 => UNSPECIFIED,
        // SMPTE ST 240, two logarithmic curves, xvYCC, BT.1361, and SMPTE ST 428-1.
        7 | 9..=12 | 17 => "no metric supports this transfer function",
        _ => RESERVED,
    };
    Err(Error::UnsupportedCodePoint {
        name: "transfer characteristics",
        code,
        reason,
    })
}

/// Mirror of the C `IqaColor` struct from `third_party/shim/shim_color.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code, reason = "read by the C++ shims")]
pub(crate) struct NativeColor {
    red: [f64; 2],
    green: [f64; 2],
    blue: [f64; 2],
    white: [f64; 2],
    gamma: f64,
    transfer: std::os::raw::c_int,
}

#[cfg(test)]
mod tests {
    use super::*;

    const D50: (f64, f64) = (0.3457, 0.3585);

    #[test]
    fn standard_primaries_pass_their_own_validation() {
        for p in [Primaries::BT709, Primaries::DISPLAY_P3, Primaries::BT2020] {
            assert_eq!(
                Primaries::new(p.red(), p.green(), p.blue(), p.white()).unwrap(),
                p
            );
        }
    }

    #[test]
    fn wide_custom_primaries_are_accepted() {
        // ProPhoto RGB, and ACES AP0, whose blue has a negative y.
        let prophoto = Primaries::new((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), D50);
        assert_eq!(prophoto.unwrap().white(), D50);
        let ap0 = ((0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770));
        assert!(Primaries::new(ap0.0, ap0.1, ap0.2, (0.32168, 0.33767)).is_ok());
    }

    #[test]
    fn primaries_that_cannot_mix_to_white_are_refused() {
        let Primaries {
            red, green, blue, ..
        } = Primaries::BT709;
        let refused = [
            // White beyond each of the three edges.
            Primaries::new(red, green, blue, (0.1, 0.5)),
            Primaries::new(red, green, blue, (0.4, 0.1)),
            Primaries::new(red, green, blue, (0.6, 0.6)),
            // Primaries on a line, or all the same point.
            Primaries::new((0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.2, 0.2)),
            Primaries::new(red, red, red, red),
            Primaries::new((f64::NAN, 0.33), green, blue, D65),
            Primaries::new((f64::INFINITY, 0.33), green, blue, D65),
            Primaries::new(red, green, blue, (0.3127, f64::NAN)),
        ];
        for (i, result) in refused.into_iter().enumerate() {
            assert!(
                matches!(result, Err(Error::InvalidColor { .. })),
                "case {i}: {result:?}"
            );
        }
    }

    #[test]
    fn white_without_luminance_is_refused() {
        // Each white is well inside this triangle, which reaches below y = 0.
        let new = |y| Primaries::new((1.0, -0.1), (0.0, 1.0), (0.0, -0.1), (0.3, y));
        for y in [0.0, -0.05] {
            assert!(
                matches!(new(y), Err(Error::InvalidColor { reason }) if reason.contains("white point must be greater")),
                "y = {y}"
            );
        }
        assert_eq!(new(0.01).unwrap().white(), (0.3, 0.01));
    }

    #[test]
    fn gamma_must_be_finite_and_positive() {
        let new = |gamma| ColorSpace::new(Primaries::BT709, TransferFunction::Gamma(gamma));
        assert_eq!(new(2.2).unwrap().transfer(), TransferFunction::Gamma(2.2));
        for gamma in [0.0, -2.2, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                new(gamma),
                Err(Error::InvalidOption { name: "gamma", .. })
            ));
        }
    }

    #[test]
    fn peak_luminance_is_only_what_was_stated() {
        assert_eq!(ColorSpace::SRGB.peak_luminance(), None);
        assert_eq!(ColorSpace::BT2100_HLG.peak_luminance(), None);
        let stated = ColorSpace::SRGB.with_peak_luminance(203.0).unwrap();
        assert_eq!(stated.peak_luminance(), Some(203.0));
        assert_ne!(stated, ColorSpace::SRGB);
        for luminance in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                ColorSpace::SRGB.with_peak_luminance(luminance),
                Err(Error::InvalidOption {
                    name: "peak_luminance",
                    ..
                })
            ));
        }
    }

    #[test]
    fn pq_fixes_its_own_luminance() {
        assert_eq!(ColorSpace::BT2100_PQ.peak_luminance(), Some(10_000.0));
        assert!(matches!(
            ColorSpace::BT2100_PQ.with_peak_luminance(1000.0),
            Err(Error::InvalidColor { .. })
        ));
    }

    #[test]
    fn limited_range_is_refused() {
        let srgb = ColorSpace::SRGB;
        assert_eq!(srgb.with_range(SignalRange::Full).unwrap(), srgb);
        assert!(matches!(
            srgb.with_range(SignalRange::Limited),
            Err(Error::LimitedRange)
        ));
    }

    fn assert_near(got: [f64; 3], want: [f64; 3], tolerance: f64) {
        let near = got
            .iter()
            .zip(&want)
            .all(|(g, w)| (g - w).abs() <= tolerance);
        assert!(near, "got {got:?}, want {want:?}");
    }

    /// Adobe RGB (1998) and ProPhoto RGB, whose white is D50.
    fn custom_primaries() -> [Primaries; 2] {
        [
            Primaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65),
            Primaries::new((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), D50),
        ]
        .map(Result::unwrap)
    }

    #[test]
    fn apply_multiplies_rows_by_the_vector() {
        let m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        assert_eq!(apply(&m, [2.0, 3.0, 5.0]), [23.0, 53.0, 83.0]);
    }

    #[test]
    fn xyz_matrices_match_published_ones() {
        // The Adobe RGB (1998) Color Image Encoding specification.
        let published = [
            [0.57667, 0.18556, 0.18823],
            [0.29734, 0.62736, 0.07529],
            [0.02703, 0.07069, 0.99134],
        ];
        let matrix = custom_primaries()[0].to_xyz();
        for (got, want) in matrix.into_iter().zip(published) {
            assert_near(got, want, 1e-5);
        }
    }

    #[test]
    fn white_becomes_d65_for_every_primaries() {
        let [adobe, prophoto] = custom_primaries();
        for p in [Primaries::BT2020, adobe, prophoto] {
            let (matrix, white) = p.to_xyz_d65();
            assert_near(white, [0.950_456, 1.0, 1.089_058], 1e-6);
            assert_near(apply(&matrix, [1.0; 3]), white, 1e-12);
        }
    }

    #[test]
    fn a_d50_white_is_adapted_as_by_colour_science() {
        // ProPhoto RGB, from `matrix_chromatic_adaptation_VonKries` with the
        // "Bradford" transform and `normalised_primary_matrix`.
        let expected = [
            [0.755_584_946_6, 0.112_723_995_9, 0.082_146_984_5],
            [0.268_318_280_6, 0.715_123_191_2, 0.016_558_528_1],
            [0.003_915_972_9, -0.012_933_550_7, 1.098_075_328_6],
        ];
        let (matrix, _) = custom_primaries()[1].to_xyz_d65();
        for (got, want) in matrix.into_iter().zip(expected) {
            assert_near(got, want, 1e-9);
        }
    }

    #[test]
    fn a_d65_white_needs_no_adaptation() {
        let (matrix, _) = Primaries::DISPLAY_P3.to_xyz_d65();
        for (got, want) in matrix.into_iter().zip(Primaries::DISPLAY_P3.to_xyz()) {
            assert_near(got, want, 1e-12);
        }
    }

    #[test]
    fn luma_weights_are_the_printed_ones_or_derived() {
        assert_eq!(Primaries::BT709.luma_weights(), [0.2126, 0.7152, 0.0722]);
        assert_eq!(Primaries::BT2020.luma_weights(), [0.2627, 0.6780, 0.0593]);
        // The printed ones are the derived ones, rounded.
        for p in [Primaries::BT709, Primaries::BT2020] {
            assert_near(p.luma_weights(), p.to_xyz()[1], 5e-5);
        }
        let p3 = Primaries::DISPLAY_P3.luma_weights();
        assert_near(p3, [0.228_974_6, 0.691_738_5, 0.079_286_9], 1e-7);
        assert_near([p3.iter().sum(), 0.0, 0.0], [1.0, 0.0, 0.0], 1e-12);
    }

    #[test]
    fn curves_decode_to_relative_light() {
        let decode =
            |transfer: TransferFunction, value| transfer.sdr_curve().unwrap().decode(value);
        let curves = [
            // Below, just above, and well above the end of the linear segment.
            (
                TransferFunction::Srgb,
                [
                    (0.04, 0.003_095_975),
                    (0.041, 0.003_174_1),
                    (0.5, 0.214_041_1),
                ],
            ),
            (
                TransferFunction::Bt709,
                [
                    (0.08, 0.017_777_8),
                    (0.082, 0.018_167_3),
                    (0.5, 0.259_589_4),
                ],
            ),
            (
                TransferFunction::Gamma(2.2),
                [(0.0, 0.0), (0.04, 0.000_840_5), (0.5, 0.217_637_6)],
            ),
            (
                TransferFunction::Linear,
                [(0.0, 0.0), (0.04, 0.04), (0.5, 0.5)],
            ),
        ];
        for (transfer, points) in curves {
            assert!((decode(transfer, 1.0) - 1.0).abs() < 1e-12, "{transfer:?}");
            for (value, light) in points {
                let got = decode(transfer, value);
                assert!((got - light).abs() < 1e-6, "{transfer:?} {value}: {got}");
                // Extended range: negative samples mirror positive ones.
                assert_eq!(decode(transfer, -value), -got, "{transfer:?} -{value}");
            }
        }
        assert!(TransferFunction::Pq.sdr_curve().is_none());
        assert!(TransferFunction::Hlg.sdr_curve().is_none());
    }

    #[test]
    fn bt709_converts_to_bt2020_as_printed() {
        // BT.2124-0, annex 2, conversion 5, which rounds to four decimals.
        let printed = [
            [0.6274, 0.3293, 0.0433],
            [0.0691, 0.9195, 0.0114],
            [0.0164, 0.0880, 0.8956],
        ];
        for (got, want) in Primaries::BT709.to_bt2020().into_iter().zip(printed) {
            assert_near(got, want, 6e-5);
        }
        let identity = Primaries::BT2020.to_bt2020();
        assert_eq!(apply(&identity, [2.0, 3.0, 5.0]), [2.0, 3.0, 5.0]);
        for p in custom_primaries() {
            assert_near(apply(&p.to_bt2020(), [1.0; 3]), [1.0; 3], 1e-12);
        }
    }

    #[test]
    fn pq_is_absolute() {
        assert_eq!(pq_light(0.0), 0.0);
        assert!((pq_light(1.0) - 10_000.0).abs() < 1e-8);
        // From `eotf_ST2084` of colour-science.
        for (signal, light) in [(0.58, 201.666_262_18), (0.75, 983.377_855_59)] {
            assert!((pq_light(signal) - light).abs() < 1e-7, "{signal}");
        }
        for light in [0.001, 1.0, 100.0, 5000.0] {
            let back = pq_light(pq_signal(light));
            assert!((back / light - 1.0).abs() < 1e-10, "{light}: {back}");
        }
    }

    #[test]
    fn hlg_constants_and_curve_join() {
        assert!((HLG_C - (0.5 - HLG_A * (4.0 * HLG_A).ln())).abs() < 1e-15);
        assert_eq!(hlg_scene_light(0.0), 0.0);
        assert_eq!(hlg_scene_light(0.3), 0.03);
        assert!((hlg_scene_light(0.5) - 1.0 / 12.0).abs() < 1e-15);
        assert!((hlg_scene_light(0.5_f64.next_up()) - 1.0 / 12.0).abs() < 1e-12);
        assert!((hlg_scene_light(1.0) - 1.0).abs() < 1e-7);
    }

    #[test]
    fn hlg_gamma_follows_both_formulas_of_the_note() {
        let near = |peak: f64, gamma: f64| {
            let got = hlg_system_gamma(peak);
            assert!((got - gamma).abs() < 1e-6, "{peak}: {got}");
        };
        near(1000.0, 1.2);
        // The ends of the usual range, and just outside it.
        near(400.0, 1.032_865);
        near(2000.0, 1.326_433);
        near(399.999_9, 1.044_120);
        near(2_000.000_1, 1.333_2);
        // One octave is a factor of 1.111.
        near(4000.0, 1.2 * 1.111 * 1.111);
        near(250.0, 1.2 / 1.111 / 1.111);
    }

    #[test]
    fn display_light_is_in_absolute_units() {
        let light = |color: ColorSpace, peak: Option<f32>, rgb| {
            let color = peak.map_or(color, |peak| color.with_peak_luminance(peak).unwrap());
            DisplayLight::new(color).unwrap().light(rgb)
        };
        let bt709 = ColorSpace::new(Primaries::BT2020, TransferFunction::Bt709).unwrap();
        assert_near(
            light(ColorSpace::SRGB, Some(80.0), [1.0; 3]),
            [80.0; 3],
            1e-9,
        );
        // BT.1886, not the inverse of the camera curve, which gives 25.96.
        let half = 100.0 * 0.5_f64.powf(2.4);
        assert_near(light(bt709, Some(100.0), [0.5; 3]), [half; 3], 1e-12);
        // The gamma applies to luminance, so it keeps the ratios of a color.
        let hlg = |peak, rgb| light(ColorSpace::BT2100_HLG, Some(peak), rgb);
        assert_near(hlg(1000.0, [1.0; 3]), [1000.0; 3], 1e-3);
        let gray = 1000.0 * (1.0_f64 / 12.0).powf(1.2);
        assert_near(hlg(1000.0, [0.5; 3]), [gray; 3], 1e-9);
        let red = 1000.0 / 12.0 * (0.2627_f64 / 12.0).powf(0.2);
        assert_near(hlg(1000.0, [0.5, 0.0, 0.0]), [red, 0.0, 0.0], 1e-9);
        // Black stays black where the gamma is below 1.
        assert!(hlg_system_gamma(100.0) < 1.0);
        assert_eq!(hlg(100.0, [0.0; 3]), [0.0; 3]);
        // Luminance that is negative has no power, on a bright display or a dim one.
        let ap0 = Primaries::new(
            (0.7347, 0.2653),
            (0.0, 1.0),
            (0.0001, -0.0770),
            (0.32168, 0.33767),
        );
        let ap0 = ColorSpace::new(ap0.unwrap(), TransferFunction::Hlg).unwrap();
        for peak in [100.0, 1000.0] {
            let blue = light(ap0, Some(peak), [0.0, 0.0, 1.0]);
            assert!(blue.iter().all(|v| v.is_nan()), "{peak}: {blue:?}");
            assert_eq!(light(ap0, Some(peak), [0.0; 3]), [0.0; 3]);
        }

        assert!(DisplayLight::new(ColorSpace::SRGB).is_none());
        assert!(DisplayLight::new(ColorSpace::BT2100_HLG).is_none());
    }

    #[test]
    fn luma709_needs_bt709_primaries() {
        let linear = ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap();
        for color in [ColorSpace::SRGB, linear] {
            assert_eq!(color.luma709_weights("m").unwrap(), LUMA_709);
        }
        assert!(matches!(
            ColorSpace::DISPLAY_P3.luma709_weights("m"),
            Err(Error::UnsupportedColor { metric: "m", .. })
        ));
    }

    #[test]
    fn native_color_carries_the_declaration() {
        let native = custom_colors().map(ColorSpace::to_native);
        let expected = |gamma, transfer| NativeColor {
            red: [0.7347, 0.2653],
            green: [0.1596, 0.8404],
            blue: [0.0366, 0.0001],
            white: [0.3457, 0.3585],
            gamma,
            transfer,
        };
        // The numbers of the enum in `third_party/shim/shim_color.h`.
        assert_eq!(
            native,
            [
                expected(1.0, 0),
                expected(1.0, 1),
                expected(1.8, 2),
                expected(1.0, 3),
                expected(1.0, 4),
                expected(1.0, 5),
            ]
        );
        let stated = ColorSpace::SRGB.with_peak_luminance(80.0).unwrap();
        assert_eq!(stated.to_native(), ColorSpace::SRGB.to_native());
    }

    /// ProPhoto primaries with each transfer function.
    fn custom_colors() -> [ColorSpace; 6] {
        [
            TransferFunction::Srgb,
            TransferFunction::Bt709,
            TransferFunction::Gamma(1.8),
            TransferFunction::Linear,
            TransferFunction::Pq,
            TransferFunction::Hlg,
        ]
        .map(|transfer| ColorSpace::new(custom_primaries()[1], transfer).unwrap())
    }

    #[test]
    fn native_samples_are_limited_by_the_light_they_give() {
        for color in custom_colors() {
            let max = color.max_native_sample();
            match color.transfer().sdr_curve() {
                Some(curve) => {
                    let light = curve.decode(max);
                    assert!((light - 65_504.0).abs() < 1e-6, "{color:?}: {light}");
                }
                None => assert_eq!(max, 1.0, "{color:?}"),
            }
        }
        // Encoded sRGB keeps the range of the samples, but only with its primaries.
        assert_eq!(ColorSpace::SRGB.max_native_sample(), 65_504.0);
        let p3 = ColorSpace::DISPLAY_P3.max_native_sample();
        assert!((107.0..107.2).contains(&p3), "{p3}");
        // A gamma below 1 does not raise the limit.
        let flat = ColorSpace::new(Primaries::BT709, TransferFunction::Gamma(0.5)).unwrap();
        assert_eq!(flat.max_native_sample(), 65_504.0);
    }
}
