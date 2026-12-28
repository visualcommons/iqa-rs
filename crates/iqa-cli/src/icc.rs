//! The colors files declare: H.273 code points, ICC profiles, and names for
//! `--color`.
//!
//! [`iqa::ColorSpace`] holds primaries and one transfer function, so that is all
//! a declaration can be turned into. What does not fit is an error, never an
//! approximation.

use anyhow::{Context, Result, bail};
use iqa::{ColorSpace, Primaries, SignalRange, TransferFunction};

type Xy = (f64, f64);

const D65: Xy = (0.3127, 0.3290);
/// Illuminant C, as H.273 rounds it.
const C: Xy = (0.310, 0.316);

/// The exponent of Adobe RGB (1998), 2 + 51/256.
const ADOBE_GAMMA: f64 = 563.0 / 256.0;

/// A constant set of chromaticities, known to be valid.
fn primaries(red: Xy, green: Xy, blue: Xy, white: Xy) -> Primaries {
    Primaries::new(red, green, blue, white).expect("a constant set of primaries is valid")
}

fn adobe_rgb() -> Primaries {
    primaries((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65)
}

fn prophoto_rgb() -> Primaries {
    primaries(
        (0.7347, 0.2653),
        (0.1596, 0.8404),
        (0.0366, 0.0001),
        (0.3457, 0.3585),
    )
}

/// The primaries of an ITU-T H.273 `ColourPrimaries` code point (table 2).
fn cicp_primaries(code: u8) -> Option<Primaries> {
    Some(match code {
        1 => Primaries::BT709,
        4 => primaries((0.67, 0.33), (0.21, 0.71), (0.14, 0.08), C),
        5 => primaries((0.64, 0.33), (0.29, 0.60), (0.15, 0.06), D65),
        6 | 7 => primaries((0.630, 0.340), (0.310, 0.595), (0.155, 0.070), D65),
        8 => primaries((0.681, 0.319), (0.243, 0.692), (0.145, 0.049), C),
        9 => Primaries::BT2020,
        10 => primaries((1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0 / 3.0, 1.0 / 3.0)),
        11 => primaries(
            (0.680, 0.320),
            (0.265, 0.690),
            (0.150, 0.060),
            (0.314, 0.351),
        ),
        12 => Primaries::DISPLAY_P3,
        22 => primaries((0.630, 0.340), (0.295, 0.605), (0.155, 0.077), D65),
        _ => return None,
    })
}

/// The function of an ITU-T H.273 `TransferCharacteristics` code point (table 3).
fn cicp_transfer(code: u8) -> Option<TransferFunction> {
    Some(match code {
        1 | 6 | 14 | 15 => TransferFunction::Bt709,
        4 => TransferFunction::Gamma(2.2),
        5 => TransferFunction::Gamma(2.8),
        8 => TransferFunction::Linear,
        13 => TransferFunction::Srgb,
        16 => TransferFunction::Pq,
        18 => TransferFunction::Hlg,
        _ => return None,
    })
}

/// The color that a set of H.273 code points stands for.
pub fn from_cicp(primaries: u8, transfer: u8, matrix: u8, full_range: bool) -> Result<ColorSpace> {
    let range = if full_range {
        SignalRange::Full
    } else {
        SignalRange::Limited
    };
    if matrix != 0 {
        bail!("H.273 matrix coefficients {matrix} mean that the samples are not RGB");
    }
    let primaries = cicp_primaries(primaries)
        .with_context(|| format!("H.273 color primaries {primaries} are not supported"))?;
    let transfer = cicp_transfer(transfer)
        .with_context(|| format!("H.273 transfer characteristics {transfer} are not supported"))?;
    Ok(ColorSpace::new(primaries, transfer)?.with_range(range)?)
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
            return from_cicp(primaries, transfer, 0, true);
        }
    };
    Ok(ColorSpace::new(primaries, transfer)?)
}

/// Every set of primaries this CLI knows. A file stores rounded numbers, so a set
/// that matches one of these up to rounding is replaced by it: two files that
/// both mean Display P3 then declare the same color.
#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "tiff",
    feature = "exr",
    feature = "avif",
    feature = "jxl"
))]
fn known_primaries() -> impl Iterator<Item = Primaries> {
    [adobe_rgb(), prophoto_rgb()].into_iter().chain(
        [1, 12, 9, 11, 4, 5, 6, 8, 22]
            .into_iter()
            .filter_map(cicp_primaries),
    )
}

/// The primaries with these chromaticities, or the known set they round to.
#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "tiff",
    feature = "exr",
    feature = "avif",
    feature = "jxl"
))]
pub fn nearest_primaries(red: Xy, green: Xy, blue: Xy, white: Xy) -> Result<Primaries> {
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

#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "tiff",
    feature = "avif",
    feature = "jxl"
))]
pub use profile::from_icc;

/// ICC profiles (ICC.1:2022).
#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "tiff",
    feature = "avif",
    feature = "jxl"
))]
mod profile {
    use anyhow::{Context, Result, anyhow, bail};
    use iqa::{ColorSpace, Primaries, TransferFunction};
    use moxcms::{
        Chromaticity, ColorProfile, DataColorSpace, Matrix3d, ParametricCurve, ToneReprCurve,
        Vector3d, XyY, Xyzd, adaption_matrix_d,
    };

    use super::{ADOBE_GAMMA, from_cicp, known_primaries, nearest_primaries};

    /// The white of the profile connection space (ICC.1:2022, 7.2.16).
    const D50: Xyzd = Xyzd::new(0.9642, 1.0, 0.8249);

    /// Reads the color of an ICC profile embedded in an RGB or a gray image.
    ///
    /// Accepted are profiles with a `cicp` tag, and those made of a matrix and one
    /// curve for all channels, where the curve is a transfer function that
    /// [`TransferFunction`] has, except [`TransferFunction::Bt709`]. A gray image may
    /// carry an RGB profile: its samples are then those of equal R, G, and B.
    pub fn from_icc(icc: &[u8], gray_image: bool) -> Result<ColorSpace> {
        let profile = ColorProfile::new_from_slice(icc)
            .map_err(|e| anyhow!("the ICC profile cannot be read: {e}"))?;
        let gray_profile = match profile.color_space {
            DataColorSpace::Rgb => false,
            DataColorSpace::Gray if gray_image => true,
            other => {
                bail!("the ICC profile is for {other:?} samples, which the image does not have")
            }
        };
        if let Some(cicp) = &profile.cicp {
            return from_cicp(
                cicp.color_primaries as u8,
                cicp.transfer_characteristics as u8,
                cicp.matrix_coefficients as u8,
                cicp.full_range,
            )
            .context("the ICC profile has a cicp tag that cannot be used");
        }
        // Where both exist, the table is the profile's meaning and the matrix only a
        // fallback (ICC.1:2022, 8.4.2).
        let tables = [
            &profile.lut_a_to_b_perceptual,
            &profile.lut_a_to_b_colorimetric,
            &profile.lut_a_to_b_saturation,
        ];
        if tables.iter().any(|table| table.is_some()) {
            bail!("the ICC profile is table-based");
        }
        if gray_profile {
            let curve = profile.gray_trc.as_ref();
            let curve = curve.context("the ICC profile has no gray curve")?;
            // Only the curve matters: gray has no hue to place among primaries.
            return Ok(ColorSpace::new(Primaries::BT709, transfer(&[curve])?)?);
        }
        let (Some(red), Some(green), Some(blue)) =
            (&profile.red_trc, &profile.green_trc, &profile.blue_trc)
        else {
            bail!("the ICC profile has neither a cicp tag nor a matrix with curves");
        };
        let transfer = transfer(&[red, green, blue])?;
        Ok(ColorSpace::new(primaries(&profile)?, transfer)?)
    }

    /// The primaries of a matrix profile.
    ///
    /// Its colorants are relative to D50. Known sets are recognized in that form,
    /// because profiles disagree on whether they state the white they were adapted
    /// from. For the rest the adaptation is undone, as libjxl does: with the `chad`
    /// tag, or else from the media white with the Bradford transform.
    fn primaries(profile: &ColorProfile) -> Result<Primaries> {
        /// Profiles store four decimals and differ in how they round D50.
        const TOLERANCE: f64 = 1e-3;

        let colorants = [
            profile.red_colorant,
            profile.green_colorant,
            profile.blue_colorant,
        ]
        .map(|c| [c.x, c.y, c.z]);
        let close =
            |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < TOLERANCE);
        let known = known_primaries().find(|known| {
            let known = d50_colorants(known);
            colorants.iter().zip(&known).all(|(a, b)| close(a, b))
        });
        if let Some(known) = known {
            return Ok(known);
        }

        // Primaries say how much of each makes white. Here the matrix says so too, so
        // the two must agree.
        let sum = [0, 1, 2].map(|i| colorants.iter().map(|c| c[i]).sum::<f64>());
        if !sum
            .iter()
            .zip([D50.x, D50.y, D50.z])
            .all(|(a, b)| (a - b).abs() < 5e-3)
        {
            bail!("the matrix of the ICC profile does not map white to white");
        }
        let undo = match profile.chromatic_adaptation {
            Some(chad) if chad.determinant().is_some_and(|d| d != 0.0) => chad.inverse(),
            Some(_) => bail!("the chromatic adaptation of the ICC profile cannot be undone"),
            None => {
                let white = profile.media_white_point.unwrap_or(D50);
                adaption_matrix_d(D50.to_xyz(), white.to_xyz())
            }
        };
        let xy = |v: [f64; 3]| {
            let v = undo.mul_vector(Vector3d { v }).v;
            let sum = v[0] + v[1] + v[2];
            (v[0] / sum, v[1] / sum)
        };
        let [red, green, blue] = colorants.map(xy);
        nearest_primaries(red, green, blue, xy([D50.x, D50.y, D50.z]))
            .context("the ICC profile has a matrix that is not made of primaries")
    }

    /// The XYZ of each primary as an ICC profile stores it, adapted to D50.
    fn d50_colorants(primaries: &Primaries) -> [[f64; 3]; 3] {
        let xyz = |(x, y): (f64, f64)| {
            let c = Chromaticity::new(x as f32, y as f32).to_scaled_xyzd();
            [c.x, c.y, c.z]
        };
        let [r, g, b] = [primaries.red(), primaries.green(), primaries.blue()].map(xyz);
        let (x, y) = primaries.white();
        let white = XyY::new(x, y, 1.0).to_xyzd();
        let columns = Matrix3d {
            v: [0, 1, 2].map(|i| [r[i], g[i], b[i]]),
        };
        let matrix = adaption_matrix_d(white.to_xyz(), D50.to_xyz())
            .mat_mul(ColorProfile::rgb_to_xyz_d(columns, white))
            .v;
        [0, 1, 2].map(|c| [0, 1, 2].map(|row| matrix[row][c]))
    }

    /// The transfer function that all `curves` follow.
    fn transfer(curves: &[&ToneReprCurve]) -> Result<TransferFunction> {
        let first = curves[0];
        let gamma = match first {
            ToneReprCurve::Lut(table) if table.is_empty() => 1.0,
            ToneReprCurve::Lut(table) if table.len() == 1 => f64::from(table[0]) / 256.0,
            // The parameter is a 16.16 fixed-point number, so 2.2 is stored as 2.199997.
            ToneReprCurve::Parametric(params) if params.len() == 1 => {
                let exact = f64::from(params[0]);
                let short = (exact * 1e4).round() / 1e4;
                if (exact - short).abs() < 1e-5 {
                    short
                } else {
                    exact
                }
            }
            _ => fit_gamma(first)?,
        };
        let candidates = [
            TransferFunction::Srgb,
            TransferFunction::Bt709,
            TransferFunction::Linear,
            TransferFunction::Gamma(gamma),
        ];
        let found = candidates
            .into_iter()
            .find(|&candidate| curves.iter().all(|curve| follows(curve, candidate)))
            .context("the curves of the ICC profile are not a transfer function iqa knows")?;
        // The curve of a profile gives the light that is shown. `Bt709` is a video signal:
        // cameras encode it with this curve, but displays decode it with a power of 2.4. The
        // metrics that measure the light of a display do so too; the others use this curve.
        if found == TransferFunction::Bt709 {
            bail!(
                "the ICC profile has the BT.709 curve, which iqa would decode as a power of 2.4 \
                 for delta-e-itp, pu21-psnr, pu21-ssim, and cvvdp"
            );
        }
        Ok(found)
    }

    /// The exponent for which a power law meets the curve at one half.
    fn fit_gamma(curve: &ToneReprCurve) -> Result<f64> {
        let gamma = evaluate(curve, 0.5)?.ln() / 0.5f64.ln();
        // A table of 16-bit values fixes the exponent to about four decimals.
        let common = [1.8, 461.0 / 256.0, ADOBE_GAMMA, 2.2, 2.4, 2.6];
        Ok(common
            .into_iter()
            .find(|common| (common - gamma).abs() < 3e-4)
            .unwrap_or((gamma * 1e3).round() / 1e3))
    }

    /// Whether the curve is the transfer function, up to the precision of tables.
    fn follows(curve: &ToneReprCurve, transfer: TransferFunction) -> bool {
        const STEPS: u32 = 1024;
        /// Less light than one 8-bit step of sRGB at black.
        const LIGHT: f64 = 1.0 / 4096.0;
        /// Half an 8-bit step, which short tables miss between their entries.
        const SAMPLE: f64 = 0.5 / 255.0;

        (0..=STEPS).all(|i| {
            let x = f64::from(i) / f64::from(STEPS);
            let Ok(light) = evaluate(curve, x) else {
                return false;
            };
            let near = |offset: f64| decode(transfer, (x + offset).clamp(0.0, 1.0));
            (light - near(0.0)).abs() <= LIGHT || (near(-SAMPLE)..=near(SAMPLE)).contains(&light)
        })
    }

    /// The light that a sample stands for, both from 0 to 1.
    fn decode(transfer: TransferFunction, x: f64) -> f64 {
        match transfer {
            TransferFunction::Srgb if x <= 0.04045 => x / 12.92,
            TransferFunction::Srgb => ((x + 0.055) / 1.055).powf(2.4),
            TransferFunction::Bt709 if x <= 0.081 => x / 4.5,
            TransferFunction::Bt709 => ((x + 0.099) / 1.099).powf(1.0 / 0.45),
            TransferFunction::Gamma(gamma) => x.powf(gamma),
            _ => x,
        }
    }

    /// The value of the curve at `x` (ICC.1:2022, 10.6 and 10.18).
    fn evaluate(curve: &ToneReprCurve, x: f64) -> Result<f64> {
        Ok(match curve {
            ToneReprCurve::Lut(table) => match table[..] {
                [] => x,
                [gamma] => x.powf(f64::from(gamma) / 256.0),
                _ => {
                    let at = x * (table.len() - 1) as f64;
                    let low = (at as usize).min(table.len() - 2);
                    let (a, b) = (f64::from(table[low]), f64::from(table[low + 1]));
                    (a + (b - a) * (at - low as f64)) / 65_535.0
                }
            },
            ToneReprCurve::Parametric(params) => {
                let curve = ParametricCurve::new(params)
                    .context("the ICC profile has a curve of an unknown type")?;
                f64::from(curve.eval(x as f32)).clamp(0.0, 1.0)
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::icc::parse_color;

        /// A profile from <https://github.com/saucecontrol/Compact-ICC-Profiles>,
        /// which its author dedicated to the public domain.
        macro_rules! file {
            ($name:literal) => {
                include_bytes!(concat!("../tests/fixtures/icc/", $name, ".icc"))
            };
        }

        #[test]
        fn known_profiles_get_their_standard_color() {
            for (icc, name) in [
                (&file!("sRGB-v2-nano")[..], "srgb"),
                (file!("sRGB-v2-magic"), "srgb"),
                (file!("sRGB-v4"), "srgb"),
                (file!("DisplayP3-v4"), "display-p3"),
                // Adapts from a slightly different D65.
                (file!("DisplayP3Compat-v4"), "display-p3"),
                (file!("AdobeCompat-v2"), "adobe-rgb"),
            ] {
                let expected = parse_color(name).unwrap();
                assert_eq!(from_icc(icc, false).unwrap(), expected, "{name}");
                assert_eq!(from_icc(icc, true).unwrap(), expected, "{name}, gray image");
            }
        }

        #[test]
        fn a_gray_profile_is_for_gray_images_only() {
            let icc = file!("sGrey-v4");
            assert_eq!(from_icc(icc, true).unwrap(), ColorSpace::SRGB);
            let error = from_icc(icc, false).unwrap_err().to_string();
            assert!(error.contains("Gray samples"), "{error}");
        }

        /// Apple RGB: Trinitron primaries, a D65 white, and an exponent of 1.8.
        #[test]
        fn other_matrix_profiles_get_their_own_primaries() {
            let color = from_icc(file!("AppleCompat-v4"), false).unwrap();
            assert_eq!(color.transfer(), TransferFunction::Gamma(1.8));
            assert_apple_rgb(color.primaries());
        }

        fn assert_apple_rgb(p: Primaries) {
            let found = [p.red(), p.green(), p.blue(), p.white()];
            let expected = [
                (0.625, 0.340),
                (0.280, 0.595),
                (0.155, 0.070),
                (0.3127, 0.3290),
            ];
            for (found, expected) in found.iter().zip(expected) {
                let off = (found.0 - expected.0)
                    .abs()
                    .max((found.1 - expected.1).abs());
                assert!(off < 5e-5, "{found:?} is not {expected:?}");
            }
        }

        #[test]
        fn curves_iqa_does_not_have_are_refused() {
            // Both have a linear part that their plain power law lacks.
            for icc in [&file!("ProPhoto-v4")[..], file!("AdobeCompat-v4")] {
                let error = from_icc(icc, false).unwrap_err().to_string();
                assert!(error.contains("not a transfer function"), "{error}");
            }
        }

        /// `TransferFunction::Bt709` stands for a video signal, which is shown with another curve.
        #[test]
        fn the_bt709_curve_is_refused_by_name() {
            let refuse = |icc: &[u8], gray_image| {
                let error = from_icc(icc, gray_image).unwrap_err().to_string();
                assert!(error.contains("BT.709 curve"), "{error}");
            };
            refuse(file!("Rec2020-v4"), false);
            refuse(file!("Rec2020-v4"), true);
            // Only its curve is in the way.
            let profile = ColorProfile::new_from_slice(file!("Rec2020-v4")).unwrap();
            assert_eq!(primaries(&profile).unwrap(), Primaries::BT2020);
            let curve = table((0..1024).map(|i| {
                let light = decode(TransferFunction::Bt709, f64::from(i) / 1023.0);
                (light * 65_535.0).round() as u16
            }));
            refuse(&build(b"RGB ", &matrix(SRGB, same(curve.clone()))), false);
            refuse(&build(b"GRAY", &[(b"kTRC", curve)]), true);

            // Code points do name the video signal.
            let mut tags = matrix(SRGB, same(table([])));
            tags.push((b"cicp", cicp([9, 14, 0, 1])));
            let color = from_icc(&build(b"RGB ", &tags), false).unwrap();
            assert_eq!(color, parse_color("bt2020").unwrap());
        }

        /// Assembles a display profile, with one block of data for each tag.
        fn build(space: &[u8; 4], tags: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
            let mut icc = vec![0; 128];
            icc[8] = 4;
            icc[12..16].copy_from_slice(b"mntr");
            icc[16..20].copy_from_slice(space);
            icc[20..24].copy_from_slice(b"XYZ ");
            icc[36..40].copy_from_slice(b"acsp");
            icc[68..80].copy_from_slice(&xyz([0.9642, 1.0, 0.8249])[8..]);
            icc.extend((tags.len() as u32).to_be_bytes());
            let mut at = icc.len() + tags.len() * 12;
            for (signature, data) in tags {
                icc.extend(*signature);
                icc.extend((at as u32).to_be_bytes());
                icc.extend((data.len() as u32).to_be_bytes());
                at += data.len();
            }
            icc.extend(tags.iter().flat_map(|(_, data)| data));
            let size = icc.len() as u32;
            icc[..4].copy_from_slice(&size.to_be_bytes());
            icc
        }

        fn xyz(values: [f64; 3]) -> Vec<u8> {
            let fixed = values.map(|v| ((v * 65_536.0).round() as i32).to_be_bytes());
            [&b"XYZ \0\0\0\0"[..], fixed.as_flattened()].concat()
        }

        fn table(values: impl IntoIterator<Item = u16>) -> Vec<u8> {
            let values: Vec<u8> = values.into_iter().flat_map(u16::to_be_bytes).collect();
            let count = (values.len() as u32 / 2).to_be_bytes();
            [&b"curv\0\0\0\0"[..], &count, &values].concat()
        }

        /// A minimal `lut8Type`: 3 channels in and out, 2 grid points each.
        fn lookup_table() -> Vec<u8> {
            let header = b"mft1\0\0\0\0\x03\x03\x02\0";
            let matrix = [0; 36];
            let curves = [0; 3 * 256];
            [&header[..], &matrix, &curves, &[0; 8 * 3], &curves].concat()
        }

        fn cicp(codes: [u8; 4]) -> Vec<u8> {
            [&b"cicp\0\0\0\0"[..], &codes].concat()
        }

        /// The colorants of sRGB, as most profiles store them.
        const SRGB: [[f64; 3]; 3] = [
            [0.4361, 0.2225, 0.0139],
            [0.3851, 0.7169, 0.0971],
            [0.1431, 0.0606, 0.7141],
        ];

        fn matrix(
            colorants: [[f64; 3]; 3],
            curves: [Vec<u8>; 3],
        ) -> Vec<(&'static [u8; 4], Vec<u8>)> {
            let [r, g, b] = colorants.map(xyz);
            let [rc, gc, bc] = curves;
            vec![
                (b"rXYZ", r),
                (b"gXYZ", g),
                (b"bXYZ", b),
                (b"rTRC", rc),
                (b"gTRC", gc),
                (b"bTRC", bc),
            ]
        }

        fn same(curve: Vec<u8>) -> [Vec<u8>; 3] {
            [curve.clone(), curve.clone(), curve]
        }

        fn power(gamma: f64) -> Vec<u8> {
            table(
                (0..1024).map(|i| ((f64::from(i) / 1023.0).powf(gamma) * 65_535.0).round() as u16),
            )
        }

        /// Apple RGB as in version 2 profiles, which state the white of the display
        /// and not how they adapted it.
        #[test]
        fn without_chad_the_adaptation_is_undone_from_the_media_white() {
            // From <http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html>,
            // adapted to D50 with the Bradford transform.
            const APPLE: [[f64; 3]; 3] = [
                [0.4755678, 0.2551812, 0.0184697],
                [0.3396722, 0.6725693, 0.1133771],
                [0.1489800, 0.0722496, 0.6933632],
            ];
            let mut tags = matrix(APPLE, same(table([461])));
            tags.push((b"wtpt", xyz([0.95047, 1.0, 1.08883])));
            let mut icc = build(b"RGB ", &tags);
            icc[8] = 2;

            let color = from_icc(&icc, false).unwrap();
            assert_eq!(color.transfer(), TransferFunction::Gamma(461.0 / 256.0));
            assert_apple_rgb(color.primaries());
        }

        #[test]
        fn curves_are_recognized_in_every_form() {
            let transfer = |curve| {
                let icc = build(b"RGB ", &matrix(SRGB, same(curve)));
                let color = from_icc(&icc, false).unwrap();
                assert_eq!(color.primaries(), Primaries::BT709);
                color.transfer()
            };
            assert_eq!(transfer(table([])), TransferFunction::Linear);
            assert_eq!(transfer(table([256])), TransferFunction::Linear);
            assert_eq!(transfer(table([0, 65_535])), TransferFunction::Linear);
            assert_eq!(
                transfer(table([461])),
                TransferFunction::Gamma(461.0 / 256.0)
            );
            for gamma in [1.8, ADOBE_GAMMA, 2.2, 2.4, 1.95] {
                assert_eq!(transfer(power(gamma)), TransferFunction::Gamma(gamma));
            }
            // 2.2 in the fixed-point form of a parametric curve.
            let parametric = [&b"para\0\0\0\0\0\0\0\0"[..], &144_179u32.to_be_bytes()].concat();
            assert_eq!(transfer(parametric), TransferFunction::Gamma(2.2));
        }

        #[test]
        fn profiles_that_are_not_one_curve_and_a_matrix_are_refused() {
            let refuse = |space, tags: &[_], reason: &str| {
                let error = from_icc(&build(space, tags), false).unwrap_err();
                let error = format!("{error:#}");
                assert!(error.contains(reason), "{error}");
            };
            let gamma = |g: f64| table([(g * 256.0).round() as u16]);
            let good = matrix(SRGB, same(gamma(2.2)));

            // A table wins over a matrix.
            let mut with_table = good.clone();
            with_table.push((b"A2B0", lookup_table()));
            refuse(b"RGB ", &with_table, "table-based");

            refuse(b"RGB ", &good[..5], "neither a cicp tag nor a matrix");
            let curves = [gamma(2.2), gamma(2.2), gamma(1.8)];
            refuse(b"RGB ", &matrix(SRGB, curves), "not a transfer function");
            let lifted = table((0..256).map(|i| 3000 + i * 240));
            refuse(
                b"RGB ",
                &matrix(SRGB, same(lifted)),
                "not a transfer function",
            );
            let dark = SRGB.map(|c| c.map(|v| v / 2.0));
            refuse(b"RGB ", &matrix(dark, same(gamma(2.2))), "white to white");
            refuse(b"CMYK", &[], "Cmyk samples");
            assert!(from_icc(b"not a profile", false).is_err());
        }

        #[test]
        fn a_cicp_tag_wins_over_tables_and_matrices() {
            let mut tags = matrix(SRGB, same(table([])));
            tags.push((b"A2B0", lookup_table()));
            tags.push((b"cicp", cicp([9, 16, 0, 1])));
            let color = from_icc(&build(b"RGB ", &tags), false).unwrap();
            assert_eq!(color, ColorSpace::BT2100_PQ);

            for (codes, reason) in [
                ([9, 16, 0, 0], "limited-range"),
                ([9, 16, 9, 1], "not RGB"),
                ([2, 2, 0, 1], "color primaries 2 are not supported"),
                (
                    [9, 17, 0, 1],
                    "transfer characteristics 17 are not supported",
                ),
            ] {
                let icc = build(b"RGB ", &[(b"cicp", cicp(codes))]);
                let error = format!("{:#}", from_icc(&icc, false).unwrap_err());
                assert!(error.contains(reason), "{error}");
            }
        }
    }
}
