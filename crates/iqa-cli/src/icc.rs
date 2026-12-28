//! The colors files declare: names and H.273 code points for `--color`, chromaticities, and
//! ICC profiles.

use anyhow::{Result, bail};
use iqa::{ColorSpace, Primaries, TransferFunction};

type Xy = (f64, f64);

/// The exponent of Adobe RGB (1998), 2 + 51/256.
const ADOBE_GAMMA: f64 = 563.0 / 256.0;

/// A constant set of chromaticities, known to be valid.
fn primaries(red: Xy, green: Xy, blue: Xy, white: Xy) -> Primaries {
    Primaries::new(red, green, blue, white).expect("a constant set of primaries is valid")
}

fn adobe_rgb() -> Primaries {
    primaries((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), (0.3127, 0.3290))
}

fn prophoto_rgb() -> Primaries {
    primaries(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        (0.3457, 0.3585),
    )
}

/// The names `--color` takes, besides a pair of H.273 code points.
pub const NAMES: &str = "srgb, display-p3, adobe-rgb, prophoto-rgb, bt709, bt2020, bt2100-pq, \
                         bt2100-hlg";

/// Parses the value of `--color`: a name, or H.273 primaries and transfer code
/// points such as `9/16`.
pub fn parse_color(text: &str) -> Result<ColorSpace> {
    let (primaries, transfer) = match text {
        "srgb" => return Ok(ColorSpace::SRGB),
        "display-p3" => return Ok(ColorSpace::DISPLAY_P3),
        "bt2100-pq" => return Ok(ColorSpace::BT2100_PQ),
        "bt2100-hlg" => return Ok(ColorSpace::BT2100_HLG),
        "adobe-rgb" => (adobe_rgb(), TransferFunction::Gamma(ADOBE_GAMMA)),
        "prophoto-rgb" => (prophoto_rgb(), TransferFunction::Gamma(1.8)),
        "bt709" => (Primaries::BT709, TransferFunction::Bt709),
        "bt2020" => (Primaries::BT2020, TransferFunction::Bt709),
        _ => {
            let codes = text
                .split_once('/')
                .and_then(|(p, t)| Some((p.parse().ok()?, t.parse().ok()?)));
            let Some((primaries, transfer)) = codes else {
                bail!("expected one of {NAMES}, or two H.273 code points such as 9/16");
            };
            return Ok(ColorSpace::from_cicp(primaries, transfer)?);
        }
    };
    Ok(ColorSpace::new(primaries, transfer)?)
}

/// Every set of primaries this CLI knows. A file stores rounded numbers, so a set
/// that matches one of these up to rounding is replaced by it: two files that
/// both mean Display P3 then declare the same color.
#[cfg(any(feature = "icc", feature = "exr"))]
fn known_primaries() -> impl Iterator<Item = Primaries> {
    let coded = [1, 12, 9, 11, 4, 5, 6, 8, 22]
        .into_iter()
        .filter_map(|code| Some(ColorSpace::from_cicp(code, 13).ok()?.primaries()));
    [adobe_rgb(), prophoto_rgb()].into_iter().chain(coded)
}

/// The primaries with these chromaticities, or the known set they round to.
#[cfg(any(feature = "png", feature = "tiff", feature = "exr", feature = "jxl"))]
pub fn nearest_primaries([red, green, blue, white]: [Xy; 4]) -> Result<Primaries> {
    /// Far below the distance between any two known sets.
    const TOLERANCE: f64 = 5e-4;
    let close = |a: Xy, b: Xy| (a.0 - b.0).abs() < TOLERANCE && (a.1 - b.1).abs() < TOLERANCE;
    let known = known_primaries().find(|p| {
        close(p.red(), red)
            && close(p.green(), green)
            && close(p.blue(), blue)
            && close(p.white(), white)
    });
    match known {
        Some(primaries) => Ok(primaries),
        None => Ok(Primaries::new(red, green, blue, white)?),
    }
}

/// The decoding exponent for a stored encoding exponent, which is `scale` times its
/// reciprocal. Rounded where that gives the same value, to two decimals or else to the
/// 256ths of ICC profiles: of 100,000, 45,455 means 2.2, and 45,471 the 563/256 of Adobe RGB.
#[cfg(any(feature = "png", feature = "jxl"))]
pub fn exponent(encoding: f64, scale: f64) -> f64 {
    let exact = scale / encoding;
    [100.0, 256.0]
        .into_iter()
        .map(|parts| (exact * parts).round() / parts)
        .find(|short| (scale / short).round() == encoding)
        .unwrap_or(exact)
}

#[cfg(feature = "png")]
pub use profile::coded;
#[cfg(feature = "icc")]
pub use profile::{convert, declared};

/// ICC profiles (ICC.1:2022).
#[cfg(feature = "icc")]
mod profile {
    use anyhow::{Context, Result, anyhow, bail};
    use gamut_cmm::{Pipeline, device_to_pcs};
    use gamut_color::lab::{D50_XYZ, lab_to_xyz};
    use gamut_color::linalg::{mat_inv_3x3, mat_mul3, matvec3};
    use gamut_color::matrix::{bradford_adapt, rgb_to_xyz_matrix};
    use gamut_color::transfer::{srgb_eotf, srgb_oetf};
    use gamut_core::Cicp;
    use gamut_icc::{DeviceClass, IccProfile, KnownTag, RenderingIntent, TagData};
    use iqa::{Channels, ColorSpace, Primaries, TransferFunction};

    use super::{ADOBE_GAMMA, known_primaries};
    use crate::load::{Declared, Decoded, Samples};

    /// The color of these H.273 code points.
    pub fn coded(cicp: Cicp) -> Result<ColorSpace> {
        Ok(ColorSpace::try_from(cicp)?)
    }

    /// Reads the color of an ICC profile embedded in an image with these channels: that of its
    /// `cicp` tag, or else the known color that it does not differ from. Any other is
    /// [`Declared::Profile`], for [`convert`].
    ///
    /// A gray image may carry an RGB profile: its samples are then those of equal R, G,
    /// and B.
    pub fn declared(icc: Vec<u8>, channels: Channels) -> Declared {
        let known = read(&icc, channels).and_then(|(profile, to_pcs)| {
            if let Some(TagData::Cicp(cicp)) = profile.get(KnownTag::Cicp) {
                return coded(*cicp)
                    .map(Some)
                    .context("the ICC profile has a cicp tag that cannot be used");
            }
            to_pcs?.known_color()
        });
        match known {
            Ok(Some(color)) => Declared::Color(color),
            Ok(None) => Declared::Profile(icc),
            Err(e) => Declared::Unusable(format!("{e:#}")),
        }
    }

    /// Converts the samples of an image to the primaries of BT.2020 with the curve of sRGB,
    /// by the ICC profile that it declares, and returns that color.
    ///
    /// The colors are those that the profile gives for the media-relative colorimetric
    /// intent, relative to its white. Alpha stays as it is.
    pub fn convert(image: &mut Decoded, icc: &[u8]) -> Result<ColorSpace> {
        /// How far light may be outside of 0 to 1: more than red in Display P3 is outside of
        /// BT.2020.
        const OUTSIDE: f64 = 2e-3;
        /// How far it can be because a profile stores rounded numbers, of which some have only
        /// four decimals. It then becomes 0 or 1, which is a third of an 8-bit step at most.
        const ROUNDING: f64 = 1e-4;
        let settled = |light: f64| {
            let inside = light.clamp(0.0, 1.0);
            if (light - inside).abs() <= ROUNDING {
                inside
            } else {
                light
            }
        };

        let alpha = image.channels.has_alpha();
        let count = image.channels.count();
        let (_, to_pcs) = read(icc, image.channels)?;
        let to_pcs = to_pcs?;
        let from_pcs = from_pcs(Primaries::BT2020)?;
        let at = |i: usize| match &image.samples {
            Samples::U8(samples) => f64::from(samples[i]) / 255.0,
            Samples::U16(samples, depth) => f64::from(samples[i]) / depth.max_value(),
            Samples::F32(samples) => samples[i].into(),
        };
        let pixels = image.width as usize * image.height as usize;
        let mut samples = Vec::with_capacity(pixels * (if to_pcs.gray { 1 } else { 3 } + 1));
        for pixel in 0..pixels {
            let first = pixel * count;
            let rgb = if count >= 3 {
                [0, 1, 2].map(|channel| at(first + channel))
            } else {
                [at(first); 3]
            };
            let xyz = to_pcs.xyz(rgb)?;
            let light = matvec3(&from_pcs, xyz);
            if light
                .iter()
                .any(|v| !(-OUTSIDE..=1.0 + OUTSIDE).contains(v))
            {
                bail!(
                    "the ICC profile gives colors that BT.2020 cannot hold, to which the samples \
                     would be converted; state a color with --color, or convert the image"
                );
            }
            if to_pcs.gray {
                samples.push(srgb_oetf(settled(xyz[1])) as f32);
            } else {
                samples.extend(light.map(|v| srgb_oetf(settled(v)) as f32));
            }
            if alpha {
                samples.push(at(first + count - 1) as f32);
            }
        }
        image.samples = Samples::F32(samples);
        image.channels = match (to_pcs.gray, alpha) {
            (true, false) => Channels::Gray,
            (true, true) => Channels::GrayAlpha,
            (false, false) => Channels::Rgb,
            (false, true) => Channels::Rgba,
        };
        Ok(ColorSpace::new(Primaries::BT2020, TransferFunction::Srgb)?)
    }

    /// Parses a profile that fits the samples of an image, and what it says about them.
    fn read(icc: &[u8], channels: Channels) -> Result<(IccProfile, Result<ToPcs>)> {
        use gamut_icc::ColorSpace::{Gray, Lab, Rgb, Xyz};

        let profile =
            IccProfile::parse(icc).map_err(|e| anyhow!("the ICC profile cannot be read: {e}"))?;
        let header = &profile.header;
        let gray = match header.data_color_space {
            Rgb => false,
            Gray if channels.count() < 3 => true,
            other => {
                bail!("the ICC profile is for {other:?} samples, which the image does not have")
            }
        };
        let lab = match (header.device_class, header.pcs) {
            (
                DeviceClass::Input
                | DeviceClass::Display
                | DeviceClass::Output
                | DeviceClass::ColorSpace,
                Xyz | Lab,
            ) => header.pcs == Lab,
            (class, _) => bail!("the ICC profile is of the class {class:?}, not for images"),
        };
        let to_pcs = device_to_pcs(&profile, RenderingIntent::MediaRelativeColorimetric)
            .map(|pipeline| ToPcs {
                pipeline,
                gray,
                lab,
            })
            .map_err(|e| anyhow!("the ICC profile cannot be used: {e}"));
        Ok((profile, to_pcs))
    }

    /// The conversion from samples to the profile connection space.
    struct ToPcs {
        pipeline: Pipeline,
        gray: bool,
        /// Whether the space is CIELAB and not CIE XYZ.
        lab: bool,
    }

    impl ToPcs {
        /// The CIE XYZ of a color, relative to a D50 white with a Y of 1.
        fn xyz(&self, rgb: [f64; 3]) -> Result<[f64; 3]> {
            let mut pcs = [0.0; 3];
            self.pipeline
                .eval(if self.gray { &rgb[..1] } else { &rgb }, &mut pcs)
                .map_err(|e| anyhow!("the ICC profile cannot be used: {e}"))?;
            Ok(if self.lab {
                lab_to_xyz(pcs, D50_XYZ)
            } else {
                pcs
            })
        }

        /// The known color that gives every probe the same light as the profile, up to the
        /// precision of 8-bit samples and of the numbers in profiles. The closest, if there
        /// are several.
        fn known_color(&self) -> Result<Option<ColorSpace>> {
            let mut probes = Vec::new();
            for probe in probes_of(self.gray) {
                probes.push((probe, self.xyz(probe)?));
            }
            let exponents = [1.8, 461.0 / 256.0, ADOBE_GAMMA, 2.2, 2.4, 2.6, 2.8];
            let transfers = exponents.map(TransferFunction::Gamma);
            let transfers = [TransferFunction::Srgb, TransferFunction::Linear]
                .into_iter()
                .chain(transfers);
            // Gray has no hue to place among primaries.
            let primaries = known_primaries().filter(|&p| !self.gray || p == Primaries::BT709);

            let mut best = None;
            for primaries in primaries {
                let from_pcs = from_pcs(primaries)?;
                let lights = probes
                    .iter()
                    .map(|&(probe, xyz)| (probe, matvec3(&from_pcs, xyz)));
                let lights: Vec<_> = lights.collect();
                for transfer in transfers.clone() {
                    if let Some(off) = distance(&lights, transfer)
                        && best.is_none_or(|(least, _)| off < least)
                    {
                        best = Some((off, ColorSpace::new(primaries, transfer)?));
                    }
                }
            }
            Ok(best.map(|(_, color)| color))
        }
    }

    /// The samples that profiles are compared at: ramps of gray and of each channel, which
    /// show their curves, and a grid, which shows how tables mix the channels.
    fn probes_of(gray: bool) -> Vec<[f64; 3]> {
        const STEPS: u32 = 255;
        const GRID: u32 = 8;
        let ramp = (0..=STEPS).map(|i| f64::from(i) / f64::from(STEPS));
        let mut probes: Vec<_> = ramp.clone().map(|v| [v; 3]).collect();
        if !gray {
            probes.extend(ramp.flat_map(|v| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]]));
            let side = GRID + 1;
            probes.extend((0..side.pow(3)).map(|i| {
                [i / side / side, i / side % side, i % side].map(|v| f64::from(v) / f64::from(GRID))
            }));
        }
        probes
    }

    /// The largest difference between the light of the probes and what `transfer` gives for
    /// them, or `None` if any is too large.
    fn distance(lights: &[([f64; 3], [f64; 3])], transfer: TransferFunction) -> Option<f64> {
        /// Less light than one 8-bit step of sRGB at black.
        const BLACK: f64 = 1.0 / 4096.0;
        /// Profiles store four decimals, and differ in how they round and adapt white.
        const MATRIX: f64 = 3e-3;
        /// Half an 8-bit step, which short tables miss between their entries.
        const SAMPLE: f64 = 0.5 / 255.0;

        let decode = |sample: f64| match transfer {
            TransferFunction::Srgb => srgb_eotf(sample),
            TransferFunction::Gamma(gamma) => sample.powf(gamma),
            _ => sample,
        };
        let mut most = 0.0_f64;
        for &(probe, light) in lights {
            let brightest = decode(probe.into_iter().fold(0.0, f64::max));
            let matrix = MATRIX * brightest;
            for (sample, light) in probe.into_iter().zip(light) {
                let off = (light - decode(sample)).abs();
                let low = decode((sample - SAMPLE).max(0.0)) - matrix;
                let high = decode((sample + SAMPLE).min(1.0)) + matrix;
                if off > BLACK + matrix && !(low..=high).contains(&light) {
                    return None;
                }
                most = most.max(off);
            }
        }
        Some(most)
    }

    /// The matrix from CIE XYZ, relative to the D50 white of the profile connection space, to
    /// linear RGB. Other whites are adapted with the Bradford transform (ICC.1:2022, annex E).
    fn from_pcs(primaries: Primaries) -> Result<[[f64; 3]; 3]> {
        let xy = |(x, y)| [x, y];
        let rgb = [primaries.red(), primaries.green(), primaries.blue()].map(xy);
        let white = xy(primaries.white());
        let sum: f64 = D50_XYZ.iter().sum();
        let d50 = [D50_XYZ[0] / sum, D50_XYZ[1] / sum];
        let to_xyz = rgb_to_xyz_matrix(&rgb, white);
        bradford_adapt(white, d50)
            .zip(to_xyz)
            .and_then(|(adapt, to_xyz)| mat_inv_3x3(&mat_mul3(&adapt, &to_xyz)))
            .context("the primaries have no matrix")
    }

    #[cfg(test)]
    mod tests {
        use serde_json::Value;

        use super::*;
        use crate::icc::parse_color;
        use crate::load::FullScale;

        fn fixture(name: &str) -> Vec<u8> {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
            std::fs::read(format!("{dir}{name}")).unwrap()
        }

        fn image(channels: Channels, samples: Samples) -> Decoded {
            let len = match &samples {
                Samples::U8(samples) => samples.len(),
                Samples::U16(samples, _) => samples.len(),
                Samples::F32(samples) => samples.len(),
            };
            Decoded {
                width: (len / channels.count()) as u32,
                height: 1,
                channels,
                samples,
                color: Declared::Nothing,
                full_scale: FullScale::Peak,
                left_out: None,
            }
        }

        fn converted(image: &Decoded) -> &[f32] {
            let Samples::F32(samples) = &image.samples else {
                panic!("converted samples are floating-point");
            };
            samples
        }

        /// `make.py` made these by the formulas of the specifications, and with lcms2 for the
        /// profile that has a table.
        #[test]
        fn conversions_match_the_formulas_and_lcms2() {
            let file = fixture("icc_reference.json");
            let references: Value = serde_json::from_slice(&file).unwrap();
            let references = references.as_object().unwrap();
            assert_eq!(references.len(), 5);
            for (name, rows) in references {
                let rows: Vec<Vec<f64>> = serde_json::from_value(rows.clone()).unwrap();
                let samples = rows.iter().flat_map(|row| &row[..3]).map(|&v| v as f32);
                let mut image = image(Channels::Rgb, Samples::F32(samples.collect()));
                let icc = fixture(&format!("icc/{name}.icc"));
                assert!(
                    matches!(declared(icc.clone(), Channels::Rgb), Declared::Profile(_)),
                    "{name}"
                );
                let color = convert(&mut image, &icc).unwrap();
                assert_eq!(color, ColorSpace::from_cicp(9, 13).unwrap());
                // lcms2 calculates with 16 bits in tables.
                let tolerance = if name == "Table" { 1e-4 } else { 1e-5 };
                let expected = rows.iter().flat_map(|row| &row[3..]);
                let off = converted(&image)
                    .iter()
                    .zip(expected)
                    .map(|(&a, &b)| (f64::from(a) - b).abs())
                    .fold(0.0, f64::max);
                assert!(off < tolerance, "{name}: {off}");
            }
        }

        #[test]
        fn profiles_of_known_colors_are_recognized() {
            let adobe = parse_color("adobe-rgb").unwrap();
            for (name, color) in [
                ("sRGB-v2-nano", ColorSpace::SRGB),
                ("sRGB-v2-magic", ColorSpace::SRGB),
                ("sRGB-v4", ColorSpace::SRGB),
                ("DisplayP3-v4", ColorSpace::DISPLAY_P3),
                ("DisplayP3Compat-v4", ColorSpace::DISPLAY_P3),
                ("AdobeCompat-v2", adobe),
            ] {
                let icc = fixture(&format!("icc/{name}.icc"));
                for channels in [Channels::Rgb, Channels::Gray] {
                    let declared = declared(icc.clone(), channels);
                    assert_eq!(declared, Declared::Color(color), "{name}");
                }
            }
            let gray = fixture("icc/sGrey-v4.icc");
            let declared = |channels| super::declared(gray.clone(), channels);
            assert_eq!(declared(Channels::Gray), Declared::Color(ColorSpace::SRGB));
            let Declared::Unusable(reason) = declared(Channels::Rgb) else {
                panic!("a gray profile does not fit RGB samples");
            };
            assert!(reason.contains("Gray samples"), "{reason}");
        }

        /// The profile with one more tag.
        fn with_tag(icc: &[u8], name: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let count = u32::from_be_bytes(icc[128..132].try_into().unwrap());
            let (table, rest) = icc[132..].split_at(12 * count as usize);
            let mut out = [&icc[..128], &(count + 1).to_be_bytes()].concat();
            for entry in table.as_chunks::<12>().0 {
                let offset = u32::from_be_bytes(entry[4..8].try_into().unwrap()) + 12;
                out.extend([&entry[..4], &offset.to_be_bytes(), &entry[8..]].concat());
            }
            let padded = rest.len().next_multiple_of(4);
            let start = (out.len() + 12 + padded) as u32;
            out.extend(
                [
                    &name[..],
                    &start.to_be_bytes(),
                    &(data.len() as u32).to_be_bytes(),
                ]
                .concat(),
            );
            out.extend(rest);
            out.resize(start as usize, 0);
            out.extend(data);
            let size = (out.len() as u32).to_be_bytes();
            out[..4].copy_from_slice(&size);
            out
        }

        #[test]
        fn the_cicp_tag_counts_the_most() {
            let icc = fixture("icc/sRGB-v4.icc");
            let tagged = |codes: [u8; 4]| {
                let data = [b"cicp\0\0\0\0", &codes[..]].concat();
                declared(with_tag(&icc, b"cicp", &data), Channels::Rgb)
            };
            assert_eq!(
                tagged([9, 16, 0, 1]),
                Declared::Color(ColorSpace::BT2100_PQ)
            );
            for unusable in [[2, 2, 0, 1], [9, 16, 0, 0], [9, 16, 9, 1]] {
                let Declared::Unusable(reason) = tagged(unusable) else {
                    panic!("{unusable:?} is no color");
                };
                assert!(reason.contains("cicp tag"), "{reason}");
            }
        }

        #[test]
        fn profiles_that_do_not_describe_the_samples_are_refused() {
            let icc = fixture("icc/sRGB-v4.icc");
            let edited = |at: usize, value: &[u8]| {
                let mut icc = icc.clone();
                icc[at..at + value.len()].copy_from_slice(value);
                icc
            };
            for (icc, reason) in [
                (b"not a profile".to_vec(), "cannot be read"),
                (edited(12, b"link"), "DeviceLink"),
                (edited(12, b"abst"), "Abstract"),
                (edited(16, b"CMYK"), "Cmyk samples"),
                (edited(16, b"Lab "), "Lab samples"),
                // A tag of the curves or colors that nobody finds.
                (edited(132 + 12 * 4, b"none"), "cannot be used"),
            ] {
                let declared = declared(icc, Channels::Rgb);
                let Declared::Unusable(why) = declared else {
                    panic!("{reason}: {declared:?}");
                };
                assert!(why.contains(reason), "{why}");
            }
        }

        /// The profile with a power of 3 in place of its last parametric curve of type 3.
        fn with_cubic_curve(mut icc: Vec<u8>) -> Vec<u8> {
            let at = icc.windows(4).rposition(|w| w == b"para").unwrap();
            let cube =
                [3.0, 1.0, 0.0, 1.0, 0.0].map(|v: f64| ((v * 65_536.0) as i32).to_be_bytes());
            icc[at + 12..at + 32].copy_from_slice(cube.as_flattened());
            icc
        }

        #[test]
        fn alpha_and_gray_are_kept() {
            let icc = fixture("icc/Rec2020-v4.icc");
            let deep = |samples: &[u16]| Samples::U16(samples.to_vec(), iqa::BitDepth::Ten);
            let mut rgba = image(Channels::Rgba, deep(&[1023, 1023, 1023, 341, 0, 0, 0, 0]));
            convert(&mut rgba, &icc).unwrap();
            assert_eq!(rgba.channels, Channels::Rgba);
            let samples = converted(&rgba);
            assert!(
                samples[..3].iter().all(|v| (v - 1.0).abs() < 1e-3),
                "{samples:?}"
            );
            assert_eq!(samples[3..], [341.0 / 1023.0, 0.0, 0.0, 0.0, 0.0]);

            // An RGB profile makes RGB of gray samples, as its white may not be that of them.
            let mut gray = image(Channels::GrayAlpha, Samples::U8(vec![128, 51]));
            convert(&mut gray, &icc).unwrap();
            assert_eq!(gray.channels, Channels::Rgba);
            assert_eq!(converted(&gray)[3], 0.2);

            // The curve of the gray profile becomes a power of 3, for which there is no color.
            let icc = with_cubic_curve(fixture("icc/sGrey-v4.icc"));
            assert!(matches!(
                declared(icc.clone(), Channels::Gray),
                Declared::Profile(_)
            ));
            let mut gray = image(Channels::Gray, Samples::U8(vec![0, 51, 255]));
            convert(&mut gray, &icc).unwrap();
            assert_eq!(gray.channels, Channels::Gray);
            let expected = [0.0, srgb_oetf(0.2_f64.powi(3)), 1.0];
            for (&ours, expected) in converted(&gray).iter().zip(expected) {
                assert!(
                    (f64::from(ours) - expected).abs() < 1e-4,
                    "{ours} {expected}"
                );
            }
        }

        /// The profile of Display P3 with a power of 3 as its curve, for which there is no color.
        /// The red is outside of BT.2020 by 0.0012 in one channel, which no rounding causes.
        #[test]
        fn colors_just_outside_stay_and_rounding_does_not() {
            let light = |sample: f32| srgb_eotf(sample.into());
            let red = |icc: &[u8]| {
                assert!(matches!(
                    declared(icc.to_vec(), Channels::Rgb),
                    Declared::Profile(_)
                ));
                let mut red = image(Channels::Rgb, Samples::U8(vec![255, 0, 0]));
                convert(&mut red, icc).unwrap();
                converted(&red).to_vec()
            };
            let p3 = red(&with_cubic_curve(fixture("icc/DisplayP3-v4.icc")));
            let least = p3.iter().copied().fold(f32::INFINITY, f32::min);
            assert!((-0.0015..-0.001).contains(&light(least)), "{p3:?}");

            // The numbers of this profile make its own red -0.000006 in one channel.
            let own = red(&fixture("icc/Rec2020-v4.icc"));
            assert!(own.iter().all(|v| (0.0..=1.0).contains(v)), "{own:?}");
            assert!(own.contains(&0.0), "{own:?}");
        }

        /// The green of ProPhoto RGB is outside of BT.2020.
        #[test]
        fn colors_that_do_not_fit_are_an_error() {
            let icc = fixture("icc/ProPhoto-v4.icc");
            let mut green = image(Channels::Rgb, Samples::U8(vec![0, 255, 0]));
            let error = convert(&mut green, &icc).unwrap_err().to_string();
            assert!(error.contains("BT.2020 cannot hold"), "{error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_code_points_are_colors() {
        assert_eq!(parse_color("9/16").unwrap(), ColorSpace::BT2100_PQ);
        assert_eq!(parse_color("1/13").unwrap(), ColorSpace::SRGB);
        for name in NAMES.split(", ") {
            assert!(parse_color(name).is_ok(), "{name}");
        }
        for wrong in ["", "rgb", "9", "9/", "9/16/0", "2/2", "70000/1"] {
            assert!(parse_color(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    #[cfg(any(feature = "png", feature = "jxl"))]
    fn exponents_are_what_their_rounded_reciprocal_stands_for() {
        for (encoding, expected) in [
            (45_455.0, 2.2),
            (55_556.0, 1.8),
            (45_471.0, 563.0 / 256.0),
            (55_531.0, 461.0 / 256.0),
            (45_460.0, 1e5 / 45_460.0),
        ] {
            assert_eq!(exponent(encoding, 1e5), expected, "{encoding}");
        }
    }
}
