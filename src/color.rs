//! The color an image declares: primaries, transfer function, and luminance.
//!
//! [`ColorSpace`] is a plain runtime value. The caller states it; nothing in
//! this crate guesses it from the pixels or falls back to a default. Metrics
//! refuse a pair of images whose colors differ, and any color they do not
//! handle.

use crate::error::{Error, Result};

/// CIE 1931 `(x, y)` chromaticity of the D65 white, as rounded by BT.709.
const D65: (f64, f64) = (0.3127, 0.3290);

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

    /// Fails unless the encoding is sRGB, the only one metrics handle so far. A
    /// stated luminance is accepted: it does not change the encoding.
    #[allow(dead_code, reason = "unused when no metric is enabled")]
    pub(crate) fn require_srgb(&self, metric: &'static str) -> Result<()> {
        if self.primaries == Primaries::BT709 && self.transfer == TransferFunction::Srgb {
            return Ok(());
        }
        Err(Error::UnsupportedColor {
            metric,
            reason: "only sRGB primaries and transfer function are supported",
        })
    }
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

    #[test]
    fn only_srgb_encoding_passes_the_srgb_gate() {
        let bright = ColorSpace::SRGB.with_peak_luminance(80.0).unwrap();
        assert!(ColorSpace::SRGB.require_srgb("m").is_ok());
        assert!(bright.require_srgb("m").is_ok());
        let linear = ColorSpace::new(Primaries::BT709, TransferFunction::Linear).unwrap();
        for color in [ColorSpace::DISPLAY_P3, ColorSpace::BT2100_PQ, linear] {
            assert!(matches!(
                color.require_srgb("m"),
                Err(Error::UnsupportedColor { metric: "m", .. })
            ));
        }
    }
}
