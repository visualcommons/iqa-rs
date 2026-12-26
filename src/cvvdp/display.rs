//! The display models of ColorVideoVDP: how bright a display shows a sample, and how
//! large a pixel appears.
//!
//! The light differs from that of the other metrics in this crate, which assume a black
//! of zero in a dark room. It follows `display_model.py`.

use crate::color::{ColorSpace, Curve, Matrix, Primaries, TransferFunction};
use crate::color::{apply, hlg_scene_light, multiply, pq_light};
use crate::error::{Error, Result};

/// The least light that PQ and linear samples are shown with, in cd/m².
const MIN_LIGHT: f64 = 0.005;

const METERS_PER_INCH: f64 = 0.0254;

/// CIE XYZ to the responses of the L, M, and S cones (CIE 2006).
const XYZ_TO_LMS: Matrix = [
    [0.187596268556126, 0.585168649077728, -0.026384263306304],
    [-0.133397430663221, 0.405505777260049, 0.034502127690364],
    [0.000244379021663, -0.000542995890619, 0.019406849066323],
];

/// Cone responses to the opponent channels of the DKL space for a D65 white: achromatic,
/// red-green, and violet-yellow.
const LMS_TO_DKL: Matrix = [
    [1.0, 1.0, 0.0],
    [1.0, -2.311130179947035, 0.0],
    [-1.0, -1.0, 50.97757132871878],
];

/// `sRGB` and `BT.709` in `color_spaces.json`.
const BT709_TO_XYZ: Matrix = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

/// `BT.2020-PQ`, `BT.2020-HLG`, and `BT.2020-linear` in `color_spaces.json`.
const BT2020_TO_XYZ: Matrix = [
    [0.6370, 0.1446, 0.1689],
    [0.2627, 0.6780, 0.0593],
    [0.0000, 0.0281, 1.0610],
];

/// `Display P3 Apple` in `color_spaces.json`.
const DISPLAY_P3_TO_XYZ: Matrix = [
    [0.4866, 0.2657, 0.1982],
    [0.2290, 0.6917, 0.0793],
    [0.0000, 0.0451, 1.0437],
];

/// How large a pixel appears.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Geometry {
    PixelsPerDegree(f64),
    /// A flat screen of the given resolution.
    Screen {
        resolution: (u32, u32),
        diagonal_inches: f64,
        distance_meters: f64,
    },
    /// A headset of the given resolution, with a diagonal field of view in degrees.
    Headset {
        resolution: (u32, u32),
        diagonal_degrees: f64,
    },
}

impl Geometry {
    /// Pixels per degree of visual angle in the center of the display.
    fn pixels_per_degree(self) -> f64 {
        // The distance to the display, in pixels.
        let distance = match self {
            Self::PixelsPerDegree(value) => return value,
            Self::Screen {
                resolution: (width, height),
                diagonal_inches,
                distance_meters,
            } => {
                let diagonal = f64::from(width).hypot(f64::from(height));
                distance_meters / (diagonal_inches * METERS_PER_INCH) * diagonal
            }
            Self::Headset {
                resolution: (width, height),
                diagonal_degrees,
            } => {
                let diagonal = f64::from(width).hypot(f64::from(height));
                0.5 * diagonal / (0.5 * diagonal_degrees).to_radians().tan()
            }
        };
        1.0 / (2.0 * (0.5 / distance).atan().to_degrees())
    }
}

/// A display and the conditions in which it is viewed, for CVVDP.
///
/// The score depends on both: how bright the display is, how much light the room adds to
/// it, and how large its pixels appear.
///
/// The constants are the standard displays of the original, and [`named`](Self::named) has
/// all of its displays. Describe any other with [`new`](Self::new), or change one of them,
/// for example if it is viewed from another distance:
///
/// ```
/// use iqa::{ColorSpace, CvvdpDisplay};
///
/// // A 27-inch monitor with 2560 by 1440 pixels, viewed from 70 cm.
/// let ppd = CvvdpDisplay::pixels_per_degree_of((2560, 1440), 27.0, 0.7)?;
/// let monitor = CvvdpDisplay::new(ColorSpace::DISPLAY_P3, 300.0, ppd)?
///     .with_contrast(1500.0)?
///     .with_ambient_light(100.0)?;
/// assert!((monitor.pixels_per_degree() - 52.4).abs() < 0.1);
///
/// let closer = CvvdpDisplay::STANDARD_4K.with_pixels_per_degree(40.0)?;
/// assert_ne!(closer, CvvdpDisplay::STANDARD_4K);
/// # Ok::<(), iqa::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvvdpDisplay {
    /// Never states a luminance.
    color: ColorSpace,
    peak_luminance: f64,
    contrast: f64,
    ambient_light: f64,
    reflectivity: f64,
    geometry: Geometry,
}

/// The names of [`CvvdpDisplay::named`] and what they stand for, as in
/// `display_models.json`.
const NAMED: [(&str, CvvdpDisplay); 26] = {
    use CvvdpDisplay as D;
    const PQ: ColorSpace = ColorSpace::BT2100_PQ;
    const HLG: ColorSpace = ColorSpace::BT2100_HLG;
    const SRGB: ColorSpace = ColorSpace::SRGB;
    const UHD: (u32, u32) = (3840, 2160);
    const FHD: (u32, u32) = (1920, 1080);
    const IPHONE: (u32, u32) = (2532, 1170);
    const IPHONE_VERTICAL: (u32, u32) = (1170, 2532);
    const VIEWED_20_INCHES: f64 = 20.0 * METERS_PER_INCH;
    const VIEWED_101_INCHES: f64 = 101.0 * METERS_PER_INCH;
    [
        ("standard_4k", D::STANDARD_4K),
        ("standard_fhd", D::STANDARD_FHD),
        ("standard_hdr_pq", D::STANDARD_HDR_PQ),
        ("standard_hdr_hlg", D::STANDARD_HDR_HLG),
        ("standard_hdr_linear", D::STANDARD_HDR_LINEAR),
        ("standard_hdr_linear_dark", D::STANDARD_HDR_LINEAR_DARK),
        ("standard_hdr_linear_zoom", D::STANDARD_HDR_LINEAR_ZOOM),
        ("standard_hmd", D::STANDARD_HMD),
        ("standard_phone", D::STANDARD_PHONE),
        (
            "sdr_4k_30",
            D::screen(SRGB, 100.0, 1000.0, 250.0, UHD, 30.0, 0.6),
        ),
        (
            "sdr_fhd_24",
            D::screen(SRGB, 100.0, 1000.0, 250.0, FHD, 24.0, 0.6),
        ),
        ("htc_vive_pro", D::headset(133.3, 133.3 / 0.1)),
        (
            "iphone_12_pro",
            D::screen(
                SRGB,
                825.0,
                825.0 / 0.0004,
                250.0,
                IPHONE,
                6.1,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "iphone_14_pro",
            D::screen(
                SRGB,
                1025.0,
                1025.0 / 0.0004,
                250.0,
                IPHONE,
                6.1,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "iphone_14_pro_vert",
            D::screen(
                SRGB,
                1025.0,
                1025.0 / 0.0004,
                250.0,
                IPHONE_VERTICAL,
                6.1,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "iphone_14_pro_hdr",
            D::screen(
                HLG,
                1590.0,
                1590.0 / 0.0004,
                10.0,
                IPHONE,
                6.1,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "iphone_14_pro_hdr_vert",
            D::screen(
                HLG,
                1590.0,
                1590.0 / 0.0004,
                10.0,
                IPHONE_VERTICAL,
                6.1,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "ipad_pro_12_9",
            D::screen(
                SRGB,
                600.0,
                600.0 / 0.37,
                250.0,
                (2732, 2048),
                12.9,
                VIEWED_20_INCHES,
            ),
        ),
        (
            "macbook_pro_16",
            D::screen(
                SRGB,
                500.0,
                500.0 / 0.37,
                250.0,
                (3072, 1920),
                16.0,
                25.0 * METERS_PER_INCH,
            ),
        ),
        (
            "lg_oled_2017_sdr",
            D::screen(
                SRGB,
                272.0,
                272.0 / 0.014,
                100.0,
                UHD,
                64.5,
                VIEWED_101_INCHES,
            ),
        ),
        (
            // Declared sRGB in the original too, in spite of the name.
            "lg_oled_2017_hdr",
            D::screen(
                SRGB,
                754.0,
                754.0 / 0.038,
                100.0,
                UHD,
                64.5,
                VIEWED_101_INCHES,
            ),
        ),
        (
            "eizo_CG3146",
            D::screen(SRGB, 300.0, 3000.0, 0.0, (4096, 2160), 31.063, 0.73406),
        ),
        (
            "65inch_hdr_pq_4knit",
            D::screen(PQ, 4000.0, 1e6, 5.0, UHD, 65.0, 1.98),
        ),
        (
            "65inch_hdr_pq_2Knit",
            D::screen(PQ, 2000.0, 1e6, 5.0, UHD, 65.0, 1.98),
        ),
        (
            "65inch_hdr_pq_1Knit",
            D::screen(PQ, 1000.0, 1e6, 5.0, UHD, 65.0, 1.98),
        ),
        (
            "lg_oled_2026_hdr_pq",
            D::screen(
                PQ,
                3000.0,
                3000.0 / 0.0005,
                5.0,
                UHD,
                64.9,
                86.62 * METERS_PER_INCH,
            ),
        ),
    ]
};

impl CvvdpDisplay {
    /// `standard_4k`: a 30-inch 4K monitor for sRGB with a peak of 200 cd/m², in an office
    /// (250 lux), viewed from twice its height.
    pub const STANDARD_4K: Self = Self::screen(
        ColorSpace::SRGB,
        200.0,
        1000.0,
        250.0,
        (3840, 2160),
        30.0,
        0.7472,
    );

    /// `standard_fhd`: a 24-inch Full HD monitor for sRGB with a peak of 200 cd/m², in an
    /// office (250 lux), viewed from twice its height.
    pub const STANDARD_FHD: Self = Self::screen(
        ColorSpace::SRGB,
        200.0,
        1000.0,
        250.0,
        (1920, 1080),
        24.0,
        0.6,
    );

    /// `standard_hdr_pq`: a 30-inch 4K monitor for BT.2100 PQ with a peak of 1500 cd/m², in
    /// low light (10 lux), viewed from twice its height.
    pub const STANDARD_HDR_PQ: Self = Self::standard_hdr(ColorSpace::BT2100_PQ, 10.0);

    /// `standard_hdr_hlg`: the same monitor for BT.2100 HLG.
    pub const STANDARD_HDR_HLG: Self = Self::standard_hdr(ColorSpace::BT2100_HLG, 10.0);

    /// `standard_hdr_linear`: the same monitor for linear light with the primaries of
    /// BT.709.
    pub const STANDARD_HDR_LINEAR: Self = Self::standard_hdr(ColorSpace::LINEAR_BT709, 10.0);

    /// `standard_hdr_linear_dark`: [`STANDARD_HDR_LINEAR`](Self::STANDARD_HDR_LINEAR) in a
    /// dark room.
    pub const STANDARD_HDR_LINEAR_DARK: Self = Self::standard_hdr(ColorSpace::LINEAR_BT709, 0.0);

    /// `standard_hdr_linear_zoom`: [`STANDARD_HDR_LINEAR`](Self::STANDARD_HDR_LINEAR) with a
    /// peak of 10,000 cd/m², viewed from 25 cm, to spot artifacts of super-resolution.
    pub const STANDARD_HDR_LINEAR_ZOOM: Self = Self::screen(
        ColorSpace::LINEAR_BT709,
        10_000.0,
        1e6,
        10.0,
        (3840, 2160),
        30.0,
        0.25,
    );

    /// `standard_hmd`: a VR headset for sRGB with 1440 by 1600 pixels for each eye, a field
    /// of view of 110 degrees, and a peak of 100 cd/m².
    pub const STANDARD_HMD: Self = Self::headset(100.0, 1000.0);

    /// `standard_phone`: a 6-inch phone for sRGB with a peak of 500 cd/m², in an office
    /// (250 lux), viewed from 40 cm.
    pub const STANDARD_PHONE: Self = Self::screen(
        ColorSpace::SRGB,
        500.0,
        10_000.0,
        250.0,
        (2400, 1080),
        6.0,
        0.4,
    );

    const fn standard_hdr(color: ColorSpace, ambient_light: f64) -> Self {
        Self::screen(
            color,
            1500.0,
            1e6,
            ambient_light,
            (3840, 2160),
            30.0,
            0.7472,
        )
    }

    const fn screen(
        color: ColorSpace,
        peak_luminance: f64,
        contrast: f64,
        ambient_light: f64,
        resolution: (u32, u32),
        diagonal_inches: f64,
        distance_meters: f64,
    ) -> Self {
        Self {
            color,
            peak_luminance,
            contrast,
            ambient_light,
            reflectivity: 0.005,
            geometry: Geometry::Screen {
                resolution,
                diagonal_inches,
                distance_meters,
            },
        }
    }

    const fn headset(peak_luminance: f64, contrast: f64) -> Self {
        Self {
            color: ColorSpace::SRGB,
            peak_luminance,
            contrast,
            ambient_light: 0.0,
            reflectivity: 0.005,
            geometry: Geometry::Headset {
                resolution: (1440, 1600),
                diagonal_degrees: 110.0,
            },
        }
    }

    /// A display for images in `color`, with a peak luminance in cd/m² and a number of
    /// pixels per degree of visual angle.
    ///
    /// Its contrast is 1000:1, it is in a dark room, and its screen reflects 0.5% of the
    /// ambient light, unless changed.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidOption`] unless the peak luminance and the pixels per degree are
    ///   finite and positive.
    /// - [`Error::InvalidColor`] if `color` states a peak luminance. That of the display is
    ///   given separately, because PQ has one that no display reaches.
    pub fn new(color: ColorSpace, peak_luminance: f64, pixels_per_degree: f64) -> Result<Self> {
        Error::check_positive("peak_luminance", peak_luminance)?;
        Self {
            color,
            peak_luminance,
            contrast: 1000.0,
            ambient_light: 0.0,
            reflectivity: 0.005,
            geometry: Geometry::PixelsPerDegree(pixels_per_degree),
        }
        .with_color_space(color)?
        .with_pixels_per_degree(pixels_per_degree)
    }

    /// The display that the original calls `name`, such as `"standard_4k"`.
    ///
    /// [`names`](Self::names) lists them.
    pub fn named(name: &str) -> Option<Self> {
        let found = NAMED.iter().find(|(known, _)| *known == name);
        found.map(|&(_, display)| display)
    }

    /// The names that [`named`](Self::named) knows.
    pub fn names() -> impl Iterator<Item = &'static str> {
        NAMED.iter().map(|&(name, _)| name)
    }

    /// Pixels per degree of visual angle in the center of a flat screen, from its
    /// resolution, the length of its diagonal in inches, and the viewing distance in meters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOption`] unless every value is finite and positive.
    pub fn pixels_per_degree_of(
        resolution: (u32, u32),
        diagonal_inches: f64,
        distance_meters: f64,
    ) -> Result<f64> {
        Error::check_positive("resolution", resolution.0.min(resolution.1).into())?;
        Error::check_positive("diagonal_inches", diagonal_inches)?;
        Error::check_positive("distance_meters", distance_meters)?;
        let screen = Geometry::Screen {
            resolution,
            diagonal_inches,
            distance_meters,
        };
        Ok(screen.pixels_per_degree())
    }

    /// Changes the color of the images that the display takes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidColor`] if `color` states a peak luminance, as in
    /// [`new`](Self::new).
    pub fn with_color_space(mut self, color: ColorSpace) -> Result<Self> {
        // PQ always has one.
        if color.transfer() != TransferFunction::Pq && color.peak_luminance().is_some() {
            return Err(Error::InvalidColor {
                reason: "the color space of a display must not state a peak luminance; \
                         the display has its own",
            });
        }
        self.color = color;
        Ok(self)
    }

    /// Changes how many pixels span a degree of visual angle, for example for another
    /// viewing distance.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOption`] unless the value is finite and positive.
    pub fn with_pixels_per_degree(mut self, value: f64) -> Result<Self> {
        Error::check_positive("pixels_per_degree", value)?;
        self.geometry = Geometry::PixelsPerDegree(value);
        Ok(self)
    }

    /// Changes the contrast in a dark room: the ratio of the peak luminance to that of
    /// black.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OptionOutOfRange`] unless the value is finite and greater than 1.
    pub fn with_contrast(mut self, value: f64) -> Result<Self> {
        let valid = value.is_finite() && value > 1.0;
        Error::check_range("contrast", value, valid, "finite and greater than one")?;
        self.contrast = value;
        Ok(self)
    }

    /// Changes the ambient light in lux, such as 250 for an office. Zero is a dark room.
    ///
    /// The screen reflects some of it, which hides detail in dark areas.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OptionOutOfRange`] unless the value is finite and not negative.
    pub fn with_ambient_light(mut self, lux: f64) -> Result<Self> {
        let valid = lux.is_finite() && lux >= 0.0;
        Error::check_range("ambient_light", lux, valid, "finite and not negative")?;
        self.ambient_light = lux;
        Ok(self)
    }

    /// Changes the share of the ambient light that the screen reflects, such as 0.005.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OptionOutOfRange`] unless the value is from 0 to 1.
    pub fn with_reflectivity(mut self, share: f64) -> Result<Self> {
        let valid = (0.0..=1.0).contains(&share);
        Error::check_range("reflectivity", share, valid, "from zero to one")?;
        self.reflectivity = share;
        Ok(self)
    }

    /// The color of the images that the display takes.
    pub const fn color_space(&self) -> ColorSpace {
        self.color
    }

    /// The peak luminance in cd/m², without reflected light.
    pub const fn peak_luminance(&self) -> f64 {
        self.peak_luminance
    }

    /// Pixels per degree of visual angle in the center of the display.
    pub fn pixels_per_degree(&self) -> f64 {
        self.geometry.pixels_per_degree()
    }
}

/// The conversion from samples to the opponent channels of the light a display shows.
#[derive(Debug, Clone, Copy)]
pub(super) struct Channels {
    to_dkl: Matrix,
    eotf: Eotf,
    /// The light of a black pixel, and that reflected from the room, in cd/m².
    black: f64,
    reflected: f64,
    peak: f64,
}

#[derive(Debug, Clone, Copy)]
enum Eotf {
    /// Light relative to the peak.
    Relative(Curve),
    Pq,
    /// The system gamma.
    Hlg(f64),
    /// Light relative to this many cd/m².
    Linear(f64),
}

impl Channels {
    /// Fails if `display` does not take images in `color`.
    pub(super) fn new(
        display: &CvvdpDisplay,
        color: ColorSpace,
        metric: &'static str,
    ) -> Result<Self> {
        let refuse = |reason| Err(Error::UnsupportedColor { metric, reason });
        let (primaries, transfer) = (color.primaries(), color.transfer());
        if (primaries, transfer) != (display.color.primaries(), display.color.transfer()) {
            return refuse(
                "the display model takes images with other primaries or another transfer function",
            );
        }

        let peak = display.peak_luminance;
        let eotf = match transfer {
            TransferFunction::Linear => match color.peak_luminance() {
                Some(scale) => Eotf::Linear(scale.into()),
                None => {
                    return refuse(
                        "linear images must state their peak luminance, \
                         which says how bright a sample of 1 is",
                    );
                }
            },
            TransferFunction::Pq => Eotf::Pq,
            _ if color.peak_luminance().is_some_and(|v| v != peak as f32) => {
                return refuse(
                    "the images state another peak luminance than that of the display model",
                );
            }
            TransferFunction::Hlg => Eotf::Hlg(hlg_gamma(peak, display.ambient_light)),
            // As everywhere in this crate, a display shows BT.709 with the curve of BT.1886.
            // The original calls that "2.4", and gives its color space `BT.709` that of sRGB.
            TransferFunction::Bt709 => Eotf::Relative(Curve::power(2.4)),
            sdr => match sdr.sdr_curve() {
                Some(curve) => Eotf::Relative(curve),
                None => return refuse("its transfer function is not known"),
            },
        };
        let to_xyz = match primaries {
            Primaries::BT709 => BT709_TO_XYZ,
            Primaries::BT2020 => BT2020_TO_XYZ,
            Primaries::DISPLAY_P3 => DISPLAY_P3_TO_XYZ,
            // The original has a table for some of them, with the white rounded otherwise.
            other => other.to_xyz(),
        };
        Ok(Self {
            to_dkl: multiply(&multiply(&LMS_TO_DKL, &XYZ_TO_LMS), &to_xyz),
            eotf,
            black: peak / display.contrast,
            reflected: display.ambient_light / std::f64::consts::PI * display.reflectivity,
            peak,
        })
    }

    /// The achromatic, red-green, and violet-yellow channel of an RGB sample triple whose
    /// full scale is `1.0`. Not finite if a number overflows.
    pub(super) fn of(&self, rgb: [f64; 3]) -> [f64; 3] {
        apply(&self.to_dkl, self.light(rgb))
    }

    /// Linear R, G, and B that reach the eye, in cd/m².
    fn light(&self, rgb: [f64; 3]) -> [f64; 3] {
        let base = self.black + self.reflected;
        let relative = |share: f64| (self.peak - self.black) * share + base;
        match self.eotf {
            Eotf::Relative(curve) => rgb.map(|v| relative(curve.decode(v.clamp(0.0, 1.0)))),
            Eotf::Pq => rgb.map(|v| pq_light(v).max(MIN_LIGHT).min(self.peak) + base),
            Eotf::Hlg(gamma) => {
                let scene = rgb.map(hlg_scene_light);
                if scene == [0.0; 3] {
                    // The gamma can be below 1 in bright light, and the factor infinite.
                    return [base; 3];
                }
                // BT.2100 defines HLG for its own primaries, and the original uses their
                // luminance for any others too (`hlg2lin`).
                let [_, luminance, _] = apply(&BT2020_TO_XYZ, scene);
                let factor = luminance.powf(gamma - 1.0);
                scene.map(|v| relative(factor * v))
            }
            Eotf::Linear(scale) => rgb.map(|v| {
                (v * scale).max(MIN_LIGHT.max(self.black)).min(self.peak) + self.reflected
            }),
        }
    }
}

/// The system gamma of HLG, which depends on the ambient light in lux for a peak above
/// 1000 cd/m² (BBC Research & Development White Paper WHP 369).
fn hlg_gamma(peak: f64, ambient_light: f64) -> f64 {
    if peak > 1000.0 {
        1.2 + 0.42 * (peak / 1000.0).log10() - 0.07623 * (ambient_light.max(0.001) / 5.0).log10()
    } else {
        1.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambient_light_changes_the_gamma_of_hlg_only_above_1000_nits() {
        assert_eq!(hlg_gamma(1000.0, 100.0), 1.2);
        // The room of the reference environment, 5 lux, adds nothing.
        assert!((hlg_gamma(10_000.0, 5.0) - 1.62).abs() < 1e-12);
        assert!(hlg_gamma(1001.0, 100.0) < 1.15);
    }
}
