//! TIFF files with integer samples of 1, 8, or 16 bits.

use anyhow::{Context, Result, bail};
use gamut_core::convert::unpremultiply_alpha;
use gamut_core::{Gray8, Gray16, GrayAlpha8, GrayAlpha16, Pixel, Rgb8, Rgb16, Rgba8, Rgba16};
use gamut_ifd::{Ifd, IfdReader};
use gamut_tiff::{DecodeLimits, ExtraSample, PhotometricInterpretation, TiffDecoder, tags};
use iqa::{BitDepth, Channels, ColorSpace, TransferFunction};

use super::{Declared, Decoded, FullScale, Samples};
use crate::icc::{from_icc, nearest_primaries};

/// `TransferFunction` (TIFF 6.0, section 20).
const TRANSFER_FUNCTION: u16 = 301;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    // The decoder takes memory only as it decodes samples, so no size needs a limit.
    let limits = DecodeLimits::new()
        .with_max_width(u32::MAX)
        .with_max_height(u32::MAX)
        .with_max_pixels(u64::MAX);
    let decoder = TiffDecoder::new().with_limits(limits);
    let info = decoder.info(bytes)?;
    // `info` fails if there is no first page.
    let pages = gamut_ifd::read(bytes)?.ifds;
    if is_reduced(&pages[0]) {
        bail!("the first image of the TIFF file is only a preview, as in camera raw files");
    }

    let channels = match (info.photometric, info.samples_per_pixel) {
        (PhotometricInterpretation::Cmyk, _) => bail!("CMYK TIFF files are not supported"),
        (PhotometricInterpretation::WhiteIsZero | PhotometricInterpretation::BlackIsZero, 2) => {
            Channels::GrayAlpha
        }
        (PhotometricInterpretation::WhiteIsZero | PhotometricInterpretation::BlackIsZero, _) => {
            Channels::Gray
        }
        (PhotometricInterpretation::Rgb, 4) => match info.extra_sample {
            Some(ExtraSample::AssociatedAlpha | ExtraSample::UnassociatedAlpha) => Channels::Rgba,
            // The decoder would divide color by it, but it can be anything, such as infrared.
            _ => bail!(
                "the TIFF file does not say what the fourth sample of its pixels is \
                 (ExtraSamples); mark it as alpha, or remove it"
            ),
        },
        // Palettes become RGB. The decoder refuses everything else.
        _ => Channels::Rgb,
    };
    let associated =
        channels.has_alpha() && info.extra_sample == Some(ExtraSample::AssociatedAlpha);
    let straight;
    let stored = if associated {
        straight = marked_straight(bytes)?;
        &straight
    } else {
        bytes
    };
    let samples = if info.bits_per_sample == 16 {
        let samples =
            samples::<Gray16, GrayAlpha16, Rgb16, Rgba16>(&decoder, stored, channels, associated)?;
        Samples::U16(samples, BitDepth::Sixteen)
    } else {
        let samples =
            samples::<Gray8, GrayAlpha8, Rgb8, Rgba8>(&decoder, stored, channels, associated)?;
        Samples::U8(samples)
    };

    let others = pages[1..].iter().filter(|page| !is_reduced(page)).count();
    let orientation = pages[0].get_u32(tags::ORIENTATION).unwrap_or(1);
    let decoded = Decoded {
        width: info.width,
        height: info.height,
        channels,
        samples,
        color: color(&pages[0], channels),
        full_scale: FullScale::Peak,
        left_out: (others > 0)
            .then(|| format!("has {} pages; only the first is scored", others + 1)),
    };
    Ok(decoded.turned(orientation.try_into().unwrap_or(1)))
}

/// A copy of the file that marks its alpha as straight where it is associated.
///
/// The decoder divides associated color by alpha, and gives no sign where color exceeds alpha
/// and is lost. From this copy it gives the samples as they are stored.
fn marked_straight(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut reader = IfdReader::open(bytes)?;
    let page = reader.read_ifd(reader.first_ifd_offset())?;
    // Of a repeated tag, the decoder takes the last.
    let mut entries = page.entries.iter();
    let place = entries
        .rfind(|entry| entry.tag == tags::EXTRA_SAMPLES)
        .and_then(|entry| {
            // A value that fits is at the end of its entry.
            let variant = reader.variant();
            let inline = (variant.entry_size() - variant.inline_threshold()) as u64;
            let start = reader.value_offset(entry).unwrap_or(entry.offset + inline);
            Some((start, entry.field_type()?.size()))
        });
    let (start, size) = place.context("the ExtraSamples tag of the TIFF file is damaged")?;
    let mut copy = bytes.to_vec();
    let code = usize::try_from(start)
        .ok()
        .and_then(|start| copy.get_mut(start..)?.get_mut(..size))
        .context("the ExtraSamples tag of the TIFF file is damaged")?;
    // The code is 1, so in any byte order and size one byte is 1 and the others are 0.
    for byte in code.iter_mut().filter(|byte| **byte == 1) {
        *byte = 2;
    }
    Ok(copy)
}

/// The samples of the first page, in whichever of the four layouts has these channels.
/// The decoder refuses one that would lose something. Color that is `associated` with alpha
/// is divided by it.
fn samples<G, Ga, Rgb, Rgba>(
    decoder: &TiffDecoder,
    bytes: &[u8],
    channels: Channels,
    associated: bool,
) -> Result<Vec<G::Sample>>
where
    G: Pixel,
    Ga: Pixel<Sample = G::Sample>,
    Rgb: Pixel<Sample = G::Sample>,
    Rgba: Pixel<Sample = G::Sample>,
{
    Ok(match channels.count() {
        1 => decoder.decode_page_as::<G>(bytes, 0)?.into_samples(),
        2 => with_alpha::<Ga>(decoder, bytes, associated)?,
        3 => decoder.decode_page_as::<Rgb>(bytes, 0)?.into_samples(),
        _ => with_alpha::<Rgba>(decoder, bytes, associated)?,
    })
}

fn with_alpha<P: Pixel>(
    decoder: &TiffDecoder,
    bytes: &[u8],
    associated: bool,
) -> Result<Vec<P::Sample>> {
    let mut image = decoder.decode_page_as::<P>(bytes, 0)?;
    if associated {
        let exceeds = |pixel: &[P::Sample]| {
            let (alpha, colors) = pixel.split_last().expect("a pixel has channels");
            colors.iter().any(|color| color > alpha)
        };
        if image.as_samples().chunks_exact(P::CHANNELS).any(exceeds) {
            bail!(
                "the TIFF file marks its color as multiplied by alpha, but some of it is \
                 greater than alpha, which cannot be expressed as color and alpha"
            );
        }
        unpremultiply_alpha(&mut image);
    }
    Ok(image.into_samples())
}

/// Whether the page is a smaller version of another one.
fn is_reduced(page: &Ifd) -> bool {
    page.get_u32(tags::NEW_SUBFILE_TYPE).unwrap_or(0) & 1 != 0
}

/// The color the tags declare: an ICC profile, or else primaries. As with `cHRM` in a PNG
/// file, primaries alone come with the transfer function of sRGB.
fn color(page: &Ifd, channels: Channels) -> Declared {
    if let Some(icc) = page.get(tags::ICC_PROFILE) {
        let gray = matches!(channels, Channels::Gray | Channels::GrayAlpha);
        return match icc.as_bytes() {
            Some(icc) => from_icc(icc, gray).into(),
            None => Declared::Unusable("its ICC profile is not stored as bytes".into()),
        };
    }
    if page.get(TRANSFER_FUNCTION).is_some() {
        return Declared::Unusable(
            "it has a table as its transfer function, in place of an ICC profile".into(),
        );
    }
    let (white, primaries) = (
        page.get(tags::WHITE_POINT),
        page.get(tags::PRIMARY_CHROMATICITIES),
    );
    if white.is_none() && primaries.is_none() {
        return Declared::Nothing;
    }
    let default = ColorSpace::SRGB.primaries();
    let white = match white.map(|v| v.as_f64_vec()) {
        None => default.white(),
        Some(Some(v)) if v.len() == 2 => (v[0], v[1]),
        Some(_) => return Declared::Unusable("its WhitePoint tag is damaged".into()),
    };
    let [red, green, blue] = match primaries.map(|v| v.as_f64_vec()) {
        None => [default.red(), default.green(), default.blue()],
        Some(Some(v)) if v.len() == 6 => [(v[0], v[1]), (v[2], v[3]), (v[4], v[5])],
        Some(_) => return Declared::Unusable("its PrimaryChromaticities tag is damaged".into()),
    };
    nearest_primaries(red, green, blue, white)
        .and_then(|primaries| Ok(ColorSpace::new(primaries, TransferFunction::Srgb)?))
        .into()
}

#[cfg(test)]
pub(super) mod tests {
    use gamut_ifd::{BlockRun, ByteOrder, Value, Variant, write_with_blocks};
    use iqa::ColorSpace;

    use super::*;
    use crate::icc::parse_color;

    /// Puts together a TIFF file from tags and the bytes of one strip per page.
    fn file(order: ByteOrder, variant: Variant, pages: &[(Ifd, Vec<u8>)]) -> Vec<u8> {
        let strips: Vec<_> = pages.iter().map(|(_, strip)| [strip.clone()]).collect();
        let runs: Vec<_> = strips.iter().map(|s| BlockRun::strips(s)).collect();
        write_with_blocks(order, variant, &runs, |placed| {
            let pages = pages.iter().zip(placed);
            pages
                .map(|((ifd, _), placed)| {
                    let mut ifd = ifd.clone();
                    placed.install(&mut ifd);
                    ifd
                })
                .collect()
        })
        .unwrap()
    }

    /// The tags of an image with one row.
    fn page(width: u32, bits: &[u16], photometric: u16) -> Ifd {
        let mut ifd = Ifd::new();
        ifd.set(tags::IMAGE_WIDTH, Value::Long(vec![width]));
        ifd.set(tags::IMAGE_LENGTH, Value::Long(vec![1]));
        ifd.set(tags::BITS_PER_SAMPLE, Value::Short(bits.to_vec()));
        let samples = bits.len() as u16;
        ifd.set(tags::SAMPLES_PER_PIXEL, Value::Short(vec![samples]));
        ifd.set(
            tags::PHOTOMETRIC_INTERPRETATION,
            Value::Short(vec![photometric]),
        );
        ifd
    }

    fn with(mut ifd: Ifd, tag: u16, value: Value) -> Ifd {
        ifd.set(tag, value);
        ifd
    }

    fn little(ifd: Ifd, strip: &[u8]) -> Vec<u8> {
        file(
            ByteOrder::LittleEndian,
            Variant::Classic,
            &[(ifd, strip.to_vec())],
        )
    }

    /// An 8-bit RGB file with an orientation tag.
    #[cfg(all(feature = "png", feature = "jpeg"))]
    pub fn oriented(width: u32, height: u32, samples: &[u8], orientation: u8) -> Vec<u8> {
        let ifd = with(
            page(width, &[8; 3], RGB),
            tags::IMAGE_LENGTH,
            Value::Long(vec![height]),
        );
        let orientation = Value::Short(vec![orientation.into()]);
        little(with(ifd, tags::ORIENTATION, orientation), samples)
    }

    /// A file that has 4 bytes of samples and claims a square of this size.
    #[cfg(target_os = "linux")]
    pub fn claiming(side: u32) -> Vec<u8> {
        let length = Value::Long(vec![side]);
        let ifd = with(page(side, &[8], BLACK_IS_ZERO), tags::IMAGE_LENGTH, length);
        little(ifd, &[0; 4])
    }

    const WHITE_IS_ZERO: u16 = 0;
    const BLACK_IS_ZERO: u16 = 1;
    const RGB: u16 = 2;
    const PALETTE: u16 = 3;
    const CMYK: u16 = 5;

    #[test]
    fn every_layout_becomes_full_scale_samples() {
        let straight = |ifd| with(ifd, tags::EXTRA_SAMPLES, Value::Short(vec![2]));
        let eight = |samples: &[u8]| Samples::U8(samples.to_vec());
        for (ifd, strip, channels, samples) in [
            (
                page(4, &[1], BLACK_IS_ZERO),
                &[0b0110_0000][..],
                Channels::Gray,
                eight(&[0, 255, 255, 0]),
            ),
            (
                page(3, &[8], WHITE_IS_ZERO),
                &[0, 1, 255],
                Channels::Gray,
                eight(&[255, 254, 0]),
            ),
            (
                straight(page(2, &[8; 2], BLACK_IS_ZERO)),
                &[1, 2, 3, 4],
                Channels::GrayAlpha,
                eight(&[1, 2, 3, 4]),
            ),
            (
                page(1, &[8; 3], RGB),
                &[1, 2, 3],
                Channels::Rgb,
                eight(&[1, 2, 3]),
            ),
            (
                straight(page(1, &[8; 4], RGB)),
                &[1, 2, 3, 4],
                Channels::Rgba,
                eight(&[1, 2, 3, 4]),
            ),
            (
                page(1, &[16; 3], RGB),
                &[1, 0, 0, 1, 255, 255],
                Channels::Rgb,
                Samples::U16(vec![1, 256, 65_535], BitDepth::Sixteen),
            ),
        ] {
            let decoded = decode(&little(ifd, strip)).unwrap();
            assert_eq!((decoded.channels, decoded.samples), (channels, samples));
            assert_eq!(decoded.color, Declared::Nothing);
            assert_eq!(decoded.left_out, None);
        }
    }

    #[test]
    fn palettes_become_rgb() {
        // All of red, then green, then blue.
        let map = (0..768).map(|i| (i % 256 + i / 256) * 257);
        let map = Value::Short(map.map(|v: u32| v.min(65_535) as u16).collect());
        let ifd = with(page(2, &[8], PALETTE), tags::COLOR_MAP, map);
        let decoded = decode(&little(ifd, &[7, 0])).unwrap();
        assert_eq!(decoded.channels, Channels::Rgb);
        assert_eq!(decoded.samples, Samples::U8(vec![7, 8, 9, 0, 1, 2]));
    }

    #[test]
    fn byte_order_and_big_tiff_are_read() {
        for variant in [Variant::Classic, Variant::Big] {
            for (order, strip) in [
                (ByteOrder::LittleEndian, [2, 1, 4, 3]),
                (ByteOrder::BigEndian, [1, 2, 3, 4]),
            ] {
                let page = (page(2, &[16], BLACK_IS_ZERO), strip.to_vec());
                let decoded = super::super::decode(&file(order, variant, &[page])).unwrap();
                let expected = Samples::U16(vec![0x0102, 0x0304], BitDepth::Sixteen);
                assert_eq!(decoded.samples, expected, "{order:?} {variant:?}");
            }
        }
    }

    /// The other metrics ignore alpha, so they need the color without it.
    #[test]
    fn premultiplied_color_is_divided_by_alpha() {
        let expected = [50, 100, 255, 51, 9, 9, 9, 255, 0, 0, 0, 0];
        // The last does not fit in its entry. Only the first of its codes is used.
        for code in [
            Value::Byte(vec![1]),
            Value::Short(vec![1]),
            Value::Short(vec![1, 0, 0]),
        ] {
            let ifd = with(page(3, &[8; 4], RGB), tags::EXTRA_SAMPLES, code);
            let strip = [10, 20, 51, 51, 9, 9, 9, 255, 0, 0, 0, 0];
            let decoded = decode(&little(ifd, &strip)).unwrap();
            assert_eq!(decoded.samples, Samples::U8(expected.to_vec()));
        }
        for variant in [Variant::Classic, Variant::Big] {
            for order in [ByteOrder::LittleEndian, ByteOrder::BigEndian] {
                let code = Value::Short(vec![1]);
                let ifd = with(page(1, &[16; 2], BLACK_IS_ZERO), tags::EXTRA_SAMPLES, code);
                let strip = [1000, 4000].map(|v| order.pack_u16(v)).concat();
                let decoded = decode(&file(order, variant, &[(ifd, strip)])).unwrap();
                let expected = Samples::U16(vec![16_384, 4000], BitDepth::Sixteen);
                assert_eq!(decoded.samples, expected, "{order:?} {variant:?}");
            }
        }
    }

    /// If another entry than the one the decoder takes were marked as straight, the decoder
    /// would divide the color too.
    #[test]
    fn a_repeated_extra_samples_tag_divides_color_once() {
        // `Ifd` keeps one entry per tag, so the first is written as the tag before it.
        const PLACEHOLDER: u16 = tags::EXTRA_SAMPLES - 1;
        let ifd = with(page(1, &[8; 4], RGB), PLACEHOLDER, Value::Short(vec![2]));
        let ifd = with(ifd, tags::EXTRA_SAMPLES, Value::Short(vec![1]));
        let mut bytes = little(ifd, &[2, 4, 6, 51]);
        // The tag, the type SHORT, and a count of 1.
        let entry = [&PLACEHOLDER.to_le_bytes()[..], &[3, 0, 1, 0, 0, 0]].concat();
        let places: Vec<_> = (0..bytes.len())
            .filter(|&at| bytes[at..].starts_with(&entry))
            .collect();
        let [at] = places[..] else {
            panic!("the placeholder is at {places:?}");
        };
        bytes[at..at + 2].copy_from_slice(&tags::EXTRA_SAMPLES.to_le_bytes());

        let decoded = decode(&bytes).unwrap();
        assert_eq!(decoded.samples, Samples::U8(vec![10, 20, 30, 51]));
    }

    /// The decoder would cut it off, or make it black where alpha is 0.
    #[test]
    fn premultiplied_color_above_alpha_is_refused() {
        for (bits, photometric, strip) in [
            (&[8; 4][..], RGB, &[0, 0, 101, 100][..]),
            (&[8; 4], RGB, &[1, 0, 0, 0]),
            (&[8; 2], BLACK_IS_ZERO, &[1, 0]),
            (&[16; 2], BLACK_IS_ZERO, &[1, 1, 0, 1]),
        ] {
            let code = Value::Short(vec![1]);
            let ifd = with(page(1, bits, photometric), tags::EXTRA_SAMPLES, code);
            let error = format!("{:#}", decode(&little(ifd, strip)).unwrap_err());
            assert!(error.contains("greater than alpha"), "{strip:?}: {error}");
        }
    }

    /// The decoder would take it for alpha and divide the color by it.
    #[test]
    fn an_extra_sample_without_a_stated_meaning_is_refused() {
        for extra in [None, Some(0)] {
            for (bits, photometric, reason) in [
                (&[8; 4][..], RGB, "what the fourth sample of its pixels is"),
                (&[16; 4], RGB, "what the fourth sample of its pixels is"),
                (&[8; 2], BLACK_IS_ZERO, "combination not supported"),
            ] {
                let mut ifd = page(1, bits, photometric);
                if let Some(code) = extra {
                    ifd.set(tags::EXTRA_SAMPLES, Value::Short(vec![code]));
                }
                let error = format!("{:#}", decode(&little(ifd, &[0; 8])).unwrap_err());
                assert!(error.contains(reason), "{extra:?} {bits:?}: {error}");
            }
        }
    }

    #[test]
    fn unsupported_files_are_refused_with_the_reason() {
        let float = Value::Short(vec![3]);
        for (ifd, reason) in [
            (
                with(page(1, &[32], BLACK_IS_ZERO), tags::SAMPLE_FORMAT, float),
                "floating-point samples not supported",
            ),
            (page(1, &[8; 4], CMYK), "CMYK"),
            (page(1, &[12], BLACK_IS_ZERO), "bits per sample"),
            (
                with(
                    page(4, &[8], BLACK_IS_ZERO),
                    tags::NEW_SUBFILE_TYPE,
                    Value::Long(vec![1]),
                ),
                "only a preview",
            ),
            // One row more than the strip has.
            (
                with(
                    page(4, &[8], BLACK_IS_ZERO),
                    tags::IMAGE_LENGTH,
                    Value::Long(vec![2]),
                ),
                "shorter than expected",
            ),
        ] {
            let error = format!("{:#}", decode(&little(ifd, &[0; 4])).unwrap_err());
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn other_pages_are_noted_unless_they_are_previews() {
        let gray = || (page(1, &[8], BLACK_IS_ZERO), vec![0]);
        let preview = (
            with(gray().0, tags::NEW_SUBFILE_TYPE, Value::Long(vec![1])),
            vec![0],
        );
        let note = |pages: &[_]| {
            let file = file(ByteOrder::LittleEndian, Variant::Classic, pages);
            decode(&file).unwrap().left_out
        };
        assert_eq!(note(&[gray(), preview.clone()]), None);
        assert_eq!(
            note(&[gray(), preview, gray()]).unwrap(),
            "has 2 pages; only the first is scored"
        );
    }

    #[test]
    fn colors_come_from_the_profile_or_the_primaries() {
        let ratios = |values: &[u32]| Value::Rational(values.iter().map(|&v| (v, 1000)).collect());
        let p3 = ratios(&[680, 320, 265, 690, 150, 60]);
        let d65 = Value::Rational(vec![(3127, 10_000), (3290, 10_000)]);
        let icc =
            Value::Undefined(include_bytes!("../../tests/fixtures/icc/AdobeCompat-v2.icc").into());
        let declared = |entries: &[(u16, &Value)]| {
            let mut ifd = page(1, &[8; 3], RGB);
            for &(tag, value) in entries {
                ifd.set(tag, value.clone());
            }
            decode(&little(ifd, &[0; 3])).unwrap().color
        };
        let (icc, p3) = (
            (tags::ICC_PROFILE, &icc),
            (tags::PRIMARY_CHROMATICITIES, &p3),
        );
        let white = (tags::WHITE_POINT, &d65);
        let adobe = parse_color("adobe-rgb").unwrap();
        assert_eq!(declared(&[white, p3, icc]), Declared::Color(adobe));
        let display_p3 = Declared::Color(ColorSpace::DISPLAY_P3);
        assert_eq!(declared(&[white, p3]), display_p3);
        assert_eq!(declared(&[p3]), display_p3);
        assert_eq!(declared(&[white]), Declared::Color(ColorSpace::SRGB));

        let (table, text) = (Value::Short(vec![0; 256]), Value::Short(vec![1]));
        let zero = Value::Rational(vec![(1, 0), (1, 0)]);
        for (tag, value, reason) in [
            (TRANSFER_FUNCTION, &table, "a table"),
            (tags::ICC_PROFILE, &text, "not stored as bytes"),
            (tags::WHITE_POINT, &zero, "WhitePoint tag is damaged"),
            (tags::WHITE_POINT, &table, "WhitePoint tag is damaged"),
            (
                tags::PRIMARY_CHROMATICITIES,
                &zero,
                "PrimaryChromaticities tag is damaged",
            ),
        ] {
            match declared(&[(tag, value)]) {
                Declared::Unusable(why) => assert!(why.contains(reason), "{why}"),
                other => panic!("{other:?}"),
            }
        }
    }
}
