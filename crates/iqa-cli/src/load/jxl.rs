//! JPEG XL files with one image of up to 16 bits.
//!
//! Layers are put together as libjxl does, but for one that multiplies what is below it and also
//! asks to clamp (which libjxl does not write unless told to): where what is below exceeds full
//! scale, the `jxl` crate cuts that off and libjxl does not. Neither crate reports such a layer.

use anyhow::{Context, Result, bail};
use gamut_jxl::{JxlColorEncoding, JxlDecoder, JxlTransfer};
use iqa::{BitDepth, Channels, ColorSpace, TransferFunction};

use super::{Decoded, FullScale, Samples, gain_map_note, samples};
use crate::icc::{self, exponent, nearest_primaries};

/// H.273 code points: the primaries of BT.709, primaries that are unspecified, and the transfer
/// function of BT.709.
const BT709_PRIMARIES: u16 = 1;
const UNSPECIFIED: u16 = 2;
const BT709_TRANSFER: u16 = 1;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    let decoder = JxlDecoder::new();
    let info = decoder.info(bytes)?;
    if info.animated {
        bail!("animated JPEG XL files are not supported");
    }
    if info.is_cmyk {
        bail!("CMYK JPEG XL files are not supported");
    }
    if info.is_float {
        bail!("JPEG XL files with floating-point samples are not supported");
    }
    let depth = match info.bits_per_sample {
        // The full scale of these divides 255.
        1 | 2 | 4 | 8 => BitDepth::Eight,
        10 => BitDepth::Ten,
        12 => BitDepth::Twelve,
        // For those between, that of 16 bits is the closest.
        ..=16 => BitDepth::Sixteen,
        more => bail!("JPEG XL files with {more} bits are not supported"),
    };
    let channels = match (info.color_channels, info.has_alpha) {
        (1, false) => Channels::Gray,
        (1, true) => Channels::GrayAlpha,
        (_, false) => Channels::Rgb,
        (_, true) => Channels::Rgba,
    };
    if !info.uses_original_profile && info.color_encoding == JxlColorEncoding::Icc {
        // The decoder would convert them to sRGB and clip what is outside of it.
        bail!(
            "lossy JPEG XL files with this kind of color profile are not supported; decode the \
             file to PNG first"
        );
    }
    let mut left_out = Vec::from_iter(gain_map_note(info.has_gain_map));
    if info.extra_channels > usize::from(info.has_alpha) {
        left_out.push(
            "has channels besides color and alpha, of which only spot colors are scored".into(),
        );
    }

    // Alpha has a depth of its own, which the decoder does not tell. Where that of the color
    // does not hold its samples, 16 bits hold both.
    let depth = if info.has_alpha && depth != BitDepth::Sixteen {
        match samples(&decoder, bytes, channels, BitDepth::Sixteen)? {
            (_, _, Samples::U16(samples, _)) if !holds_alpha(&samples, channels, depth) => {
                BitDepth::Sixteen
            }
            _ => depth,
        }
    } else {
        depth
    };
    // Otherwise the decoder stretches them to 16 bits.
    let as_stored = matches!(depth, BitDepth::Ten | BitDepth::Twelve);
    let as_stored = decoder.clone().with_codestream_bit_depth(as_stored);
    let (width, height, samples) = samples(&as_stored, bytes, channels, depth)?;
    Ok(Decoded {
        width,
        height,
        channels,
        samples,
        color: match decoder.embedded_icc_profile(bytes)? {
            Some(icc) if info.color_encoding == JxlColorEncoding::Icc => {
                icc::declared(icc, channels)
            }
            _ => color(info.color_encoding).into(),
        },
        full_scale: FullScale::Peak,
        left_out: (!left_out.is_empty()).then(|| left_out.join("; it ")),
    })
}

/// Whether samples of this depth can be all of the alpha, whose samples have 16 bits here.
fn holds_alpha(samples: &[u16], channels: Channels, depth: BitDepth) -> bool {
    let full = depth.max_value();
    samples
        .chunks_exact(channels.count())
        .filter_map(<[u16]>::last)
        .all(|&alpha| {
            let stored = (f64::from(alpha) * full / 65_535.0).round();
            (stored * 65_535.0 / full).round() == f64::from(alpha)
        })
}

fn color(encoding: JxlColorEncoding) -> Result<ColorSpace> {
    let (primaries, transfer) = match encoding {
        JxlColorEncoding::Cicp(cicp) => (
            match cicp.color_primaries {
                // Gray, which has no hue to place among primaries.
                UNSPECIFIED => BT709_PRIMARIES,
                primaries => primaries,
            },
            cicp.transfer_characteristics,
        ),
        JxlColorEncoding::Custom(custom) => {
            let primaries = match custom.primaries {
                Some([red, green, blue]) => nearest_primaries(
                    [red, green, blue, custom.white_point].map(|[x, y]| (x.into(), y.into())),
                )
                .context("its primaries are invalid")?,
                None => ColorSpace::SRGB.primaries(),
            };
            let transfer = match custom.transfer {
                JxlTransfer::Cicp(code) => {
                    check_transfer(code)?;
                    ColorSpace::from_cicp(BT709_PRIMARIES, code)?.transfer()
                }
                JxlTransfer::Gamma(encoding) => {
                    // Stored as an integer number of 1e-7. A `gAMA` chunk of a PNG file, where
                    // many come from, has 1e-5.
                    let encoding = (f64::from(encoding) * 1e7).round();
                    TransferFunction::Gamma(if encoding % 100.0 == 0.0 {
                        exponent(encoding / 100.0, 1e5)
                    } else {
                        exponent(encoding, 1e7)
                    })
                }
                _ => bail!("its transfer function is not supported"),
            };
            return Ok(ColorSpace::new(primaries, transfer)?);
        }
        JxlColorEncoding::Xyb => bail!("its samples are XYB"),
        _ => bail!("its color encoding is not supported"),
    };
    check_transfer(transfer)?;
    Ok(ColorSpace::from_cicp(primaries, transfer)?)
}

/// Refuses the function of BT.709: a video signal, which displays decode with a power of 2.4,
/// or an ICC profile with this curve, which gives the light itself. libjxl stores this name in
/// place of such a profile.
fn check_transfer(code: u16) -> Result<()> {
    if code == BT709_TRANSFER {
        bail!(
            "its BT.709 transfer function can stand for a video signal or for the curve of an ICC \
             profile, which differ for delta-e-itp, pu21-psnr, pu21-ssim, and cvvdp"
        );
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use iqa::Primaries;

    use super::super::{Declared, rescale};
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        std::fs::read(format!("{dir}{name}")).unwrap()
    }

    fn error(bytes: &[u8]) -> String {
        format!("{:#}", decode(bytes).err().unwrap())
    }

    /// The header of a JPEG XL image, and nothing after it: of this width and height, with these
    /// fields for its bit depth, its extra channels, and its color. Each has a value and a width
    /// in bits.
    fn header(
        [width, height]: [u32; 2],
        depth: &[(u32, u32)],
        extra: &[(u32, u32)],
        color: &[(u32, u32)],
    ) -> Vec<u8> {
        let count = u32::from(!extra.is_empty());
        let start = [
            (0x0AFF, 16),
            // The height as 18 bits, and the width, which is not given as a ratio, too.
            (0, 1),
            (2, 2),
            (height - 1, 18),
            (0, 3),
            (2, 2),
            (width - 1, 18),
            // Not all defaults, no orientation or animation.
            (0, 1),
            (0, 1),
        ];
        // Samples that fit in 16 bits, and the number of extra channels.
        let middle = [(1, 1), (count, 2)];
        // No extensions, and default transforms.
        let end = [(0, 2), (1, 1)];
        // Before the color: not XYB.
        let fields = [&start[..], depth, &middle, extra, &[(0, 1)], color, &end].concat();
        let (mut bytes, mut at) = (Vec::new(), 0);
        for (value, width) in fields {
            for bit in 0..width {
                if at % 8 == 0 {
                    bytes.push(0);
                }
                *bytes.last_mut().unwrap() |= ((value >> bit & 1) as u8) << (at % 8);
                at += 1;
            }
        }
        bytes
    }

    /// Integers of 8 bits.
    const EIGHT: [(u32, u32); 2] = [(0, 1), (0, 2)];
    /// The default color.
    const SRGB: [(u32, u32); 1] = [(1, 1)];

    /// A file that has no samples and claims this size.
    pub fn claiming(width: u32, height: u32) -> Vec<u8> {
        header([width, height], &EIGHT, &[], &SRGB)
    }

    #[test]
    fn unsupported_images_are_refused() {
        // Not the default, but of a type (2 + 2 is black, and 0 is alpha), with 8 bits, of full
        // size, and without a name. Alpha ends with whether color is multiplied by it.
        let black = [(0, 1), (2, 2), (2, 4), (0, 1), (0, 2), (0, 2), (0, 2)];
        let premultiplied = [(0, 1), (0, 2), (0, 1), (0, 2), (0, 2), (0, 2), (1, 1)];
        for (file, expected) in [
            (fixture("animated.jxl"), "animated JPEG XL"),
            (fixture("float.jxl"), "floating-point"),
            // 1 + 23 bits.
            (
                header([8, 8], &[(0, 1), (3, 2), (23, 6)], &[], &SRGB),
                "with 24 bits",
            ),
            (header([8, 8], &EIGHT, &black, &SRGB), "CMYK"),
            (
                header([8, 8], &EIGHT, &premultiplied, &SRGB),
                "premultiplied",
            ),
            (header([8, 8], &EIGHT, &[], &SRGB), "truncated"),
            (
                header([8, 8], &EIGHT, &[], &SRGB)[..5].to_vec(),
                "truncated",
            ),
        ] {
            let error = error(&file);
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    /// `make.py` had libjxl decode these files, which have layers, crops, blending, or shapes
    /// that repeat.
    #[test]
    fn frames_are_put_together_as_libjxl_does() {
        for (name, decoded, tolerance) in [
            ("layers", "layers", 0),
            ("patches", "patches", 0),
            ("patches_layers", "patches_layers", 0),
            // libjxl may round otherwise.
            ("blended", "blended", 1),
            // The same with profiles that hardly take space in the file, and one that does.
            ("icc_layers", "layers", 0),
            ("icc_1000_zeros_layers", "layers", 0),
            ("icc_250000_zeros_layers", "layers", 0),
            ("icc_6000_random_layers", "layers", 0),
        ] {
            let image = decode(&fixture(&format!("{name}.jxl"))).unwrap();
            let expected = fixture(&format!("{decoded}.jxl.png"));
            let expected = image::load_from_memory(&expected).unwrap();
            let size = (expected.width(), expected.height());
            assert_eq!((image.width, image.height), size, "{name}");
            let samples: Vec<u8> = match image.samples {
                Samples::U8(samples) => samples,
                // Blending makes alpha that is between those of 8 bits.
                Samples::U16(samples, BitDepth::Sixteen) if name == "blended" => {
                    let samples = samples.into_iter();
                    samples
                        .map(|v| rescale(v.into(), 65_535, 255) as u8)
                        .collect()
                }
                other => panic!("{name}: {other:?}"),
            };
            let expected = expected.into_bytes();
            assert_eq!(samples.len(), expected.len(), "{name}");
            let off = samples.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
            let off = off.max().unwrap();
            assert!(off <= tolerance, "{name}: {off}");
        }
    }

    #[test]
    fn icc_profiles_of_any_size_are_read() {
        let p3 = Declared::Color(ColorSpace::DISPLAY_P3);
        for profile in [
            "icc",
            "icc_1000_zeros",
            "icc_250000_zeros",
            "icc_6000_random",
        ] {
            let image = decode(&fixture(&format!("{profile}_single.jxl"))).unwrap();
            assert_eq!(image.color, p3, "{profile}");
        }
    }

    #[test]
    fn other_channels_are_noted() {
        let image = decode(&fixture("depth.jxl")).unwrap();
        assert_eq!(image.channels, Channels::Rgb);
        let note = image.left_out.unwrap();
        assert!(note.contains("channels besides color and alpha"), "{note}");
    }

    #[test]
    fn every_cut_is_an_error() {
        for name in ["p3_ref.jxl", "lossy.jxl", "jpeg.jxl"] {
            let file = fixture(name);
            for length in 0..file.len() {
                assert!(decode(&file[..length]).is_err(), "{name}: {length}");
            }
        }
    }

    #[test]
    fn gray_and_alpha_keep_ten_bits() {
        let image = decode(&fixture("gray_alpha.jxl")).unwrap();
        let expected = (0..256).flat_map(|i| [i * 4, 1023 - i * 4]).collect();
        assert_eq!(image.channels, Channels::GrayAlpha);
        assert_eq!(image.samples, Samples::U16(expected, BitDepth::Ten));
        assert_eq!(image.color, Declared::Color(ColorSpace::SRGB));
        assert_eq!(image.left_out, None);
    }

    #[test]
    fn sixteen_bits_hold_alpha_that_has_another_depth() {
        let mut file = fixture("gray_alpha.jxl");
        // Makes that of the color 12 and not 10 bits: number 2 and not 1 of the usual depths,
        // after 16 bits of the signature, 9 of the size, and 3 others.
        assert_eq!(file[3] >> 4 & 0b11, 1);
        file[3] ^= 0b11 << 4;
        let image = decode(&file).unwrap();
        let expected = (0..256).flat_map(|i| {
            [
                rescale(i * 4, 4095, 65_535),
                rescale(1023 - i * 4, 1023, 65_535),
            ]
        });
        assert_eq!(
            image.samples,
            Samples::U16(expected.collect(), BitDepth::Sixteen)
        );
    }

    #[test]
    fn icc_profiles_are_read_unless_the_decoder_would_convert() {
        let mut file = fixture("icc.jxl");
        let adobe = Declared::Color(crate::icc::parse_color("adobe-rgb").unwrap());
        assert_eq!(decode(&file).unwrap().color, adobe);
        // The bit that says that the samples are XYB: after 16 of the signature, 26 of the
        // size, and 8 that are as in `header`.
        let start = file.windows(2).position(|w| w == [0xFF, 0x0A]).unwrap();
        file[start + 50 / 8] ^= 1 << (50 % 8);
        assert!(error(&file).contains("this kind of color profile"));
    }

    #[test]
    fn encodings_become_the_color_they_name() {
        /// Not the default, no ICC profile, and RGB.
        const RGB: [(u32, u32); 3] = [(0, 1), (0, 1), (0, 2)];
        const GRAY: [(u32, u32); 3] = [(0, 1), (0, 1), (1, 2)];
        const D65: [(u32, u32); 1] = [(1, 2)];
        const RELATIVE: [(u32, u32); 1] = [(1, 2)];
        // Names from 2 on are stored with an offset, in 4 or 6 bits.
        let name = |code: u32| match code {
            0..=1 => vec![(code, 2)],
            2..=17 => vec![(2, 2), (code - 2, 4)],
            _ => vec![(3, 2), (code - 18, 6)],
        };
        let curve = |code: u32| [vec![(0, 1)], name(code)].concat();
        let gamma = |encoding: u32| vec![(1, 1), (encoding, 24)];
        let color = |fields: &[&[(u32, u32)]]| {
            let file = header(
                [8, 8],
                &EIGHT,
                &[],
                &[fields.concat(), RELATIVE.to_vec()].concat(),
            );
            color(JxlDecoder::new().info(&file).unwrap().color_encoding)
        };
        for (stored, expected) in [
            (curve(8), TransferFunction::Linear),
            (curve(13), TransferFunction::Srgb),
            (curve(16), TransferFunction::Pq),
            (curve(18), TransferFunction::Hlg),
            (gamma(4_545_500), TransferFunction::Gamma(2.2)),
            (gamma(4_545_455), TransferFunction::Gamma(2.2)),
            (gamma(5_555_556), TransferFunction::Gamma(1.8)),
        ] {
            for (primaries, code) in [
                (Primaries::BT709, 1),
                (Primaries::BT2020, 9),
                (Primaries::DISPLAY_P3, 11),
            ] {
                let expected = ColorSpace::new(primaries, expected).unwrap();
                let color = color(&[&RGB, &D65, &name(code), &stored]).unwrap();
                assert_eq!(color, expected);
            }
            // Only the curve of gray matters.
            let expected = ColorSpace::new(Primaries::BT709, expected).unwrap();
            assert_eq!(color(&[&GRAY, &D65, &stored]).unwrap(), expected);
        }
        let error = color(&[&RGB, &D65, &name(1), &curve(17)]).unwrap_err();
        assert!(error.to_string().contains("characteristics 17"), "{error}");
        // It may have been an ICC profile, whose curve is not that of a video signal.
        for ambiguous in [
            color(&[&RGB, &D65, &name(1), &curve(1)]),
            color(&[&GRAY, &D65, &curve(1)]),
        ] {
            let error = ambiguous.unwrap_err().to_string();
            assert!(error.contains("BT.709 transfer function"), "{error}");
        }
        // Numbers in place of a name, which are rounded. Millionths, doubled for the sign.
        let xy = |x: u32, y: u32| {
            [x, y].map(|v| match 2 * v {
                v if v < 1 << 19 => [(0, 2), (v, 19)],
                v if v < 1 << 20 => [(1, 2), (v - (1 << 19), 19)],
                v => [(2, 2), (v - (1 << 20), 20)],
            })
        };
        let numbers = [
            xy(640_010, 330_000),
            xy(300_000, 600_000),
            xy(150_000, 60_000),
        ];
        let numbers = numbers.as_flattened().as_flattened();
        let custom = color(&[&RGB, &D65, &name(2), numbers, &curve(13)]).unwrap();
        assert_eq!(custom, ColorSpace::SRGB);
    }

    #[test]
    fn a_gain_map_is_noted() {
        // `jpeg.jxl` has boxes. The last of its image data does not reach to the end of the file.
        let file = [&fixture("jpeg.jxl")[..], b"\0\0\0\x0Cjhgm\0\0\0\0"].concat();
        let note = decode(&file).unwrap().left_out.unwrap();
        assert!(note.contains("gain map"), "{note}");
    }
}
