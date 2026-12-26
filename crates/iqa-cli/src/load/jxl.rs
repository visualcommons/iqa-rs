//! JPEG XL files with one image of up to 16 bits.

use std::borrow::Cow;
use std::io::{self, IoSliceMut, Read};

use ::jxl::api::{
    Event, ExtraChannel, JxlBitDepth, JxlBitstreamInput, JxlColorEncoding, JxlColorProfile,
    JxlDecoderOptions, JxlTransferFunction,
};
use anyhow::{Context, Result, bail};
use gamut_core::{
    DecodeImage, DecodeLimits, Gray8, Gray16, GrayAlpha8, GrayAlpha16, Pixel, Rgb8, Rgb16, Rgba8,
    Rgba16,
};
use gamut_jxl::JxlDecoder;
use iqa::{BitDepth, Channels, ColorSpace, Primaries, TransferFunction};

use super::{Declared, Decoded, FullScale, Samples, check_memory, gain_map_note, rescale};
use crate::icc::{exponent, from_icc, nearest_primaries};

/// How a file starts that has boxes around the image data.
pub(super) const CONTAINER: [u8; 12] = *b"\0\0\0\x0CJXL \r\n\x87\n";

/// The number of samples up to which the decoder goes.
const MOST_SAMPLES: usize = 1 << 28;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    let mut header = ::jxl::api::JxlDecoder::new(JxlDecoderOptions::default());
    header.process(&mut &bytes[..], None, None)?;
    let (Some(info), Some(profile)) = (header.basic_info(), header.embedded_color_profile()) else {
        bail!("the JPEG XL file ends within its header");
    };
    if info.animation.is_some() {
        bail!("animated JPEG XL files are not supported");
    }
    let bits = match info.bit_depth {
        JxlBitDepth::Int { bits_per_sample } if bits_per_sample <= 16 => bits_per_sample,
        JxlBitDepth::Int { bits_per_sample } => {
            bail!("JPEG XL files with {bits_per_sample} bits are not supported")
        }
        JxlBitDepth::Float { .. } => {
            bail!("JPEG XL files with floating-point samples are not supported")
        }
    };
    let has = |kind| info.extra_channels.iter().any(|c| c.ec_type == kind);
    if profile.is_cmyk() || has(ExtraChannel::Black) {
        bail!("CMYK JPEG XL files are not supported");
    }
    let gray = profile.channels() == 1;
    let channels = match (gray, has(ExtraChannel::Alpha)) {
        (true, false) => Channels::Gray,
        (true, true) => Channels::GrayAlpha,
        (false, false) => Channels::Rgb,
        (false, true) => Channels::Rgba,
    };
    let color = color(profile, gray);
    if !info.uses_original_profile && !profile.can_output_to() {
        // The decoder would convert them to sRGB and clip what is outside of it.
        bail!(
            "lossy JPEG XL files with this kind of color profile are not supported; decode the \
             file to PNG first"
        );
    }

    let gain_map = boxes(bytes).iter().any(|(kind, _)| kind == b"jhgm");
    let mut left_out = Vec::from_iter(gain_map_note(gain_map));
    // Spot colors are drawn into the image. Of several alpha channels, the first counts.
    let known = [ExtraChannel::Alpha, ExtraChannel::SpotColor];
    let alphas = info.extra_channels.iter().map(|c| c.ec_type);
    let alphas = alphas.filter(|&kind| kind == ExtraChannel::Alpha).count();
    if alphas > 1
        || info
            .extra_channels
            .iter()
            .any(|c| !known.contains(&c.ec_type))
    {
        left_out.push("has channels besides color and alpha, which are not scored".into());
    }

    // The decoder has a limit of its own on the number of samples.
    let limits = DecodeLimits::new()
        .with_max_width(u32::MAX)
        .with_max_height(u32::MAX)
        .with_max_pixels(u64::MAX);
    let mut depth = match bits {
        // The full scale of these divides 255.
        1 | 2 | 4 | 8 => BitDepth::Eight,
        10 => BitDepth::Ten,
        12 => BitDepth::Twelve,
        // For those between, that of 16 bits is the closest.
        _ => BitDepth::Sixteen,
    };
    let (width, height) = info.size;
    // The decoder allocates its output, and would abort where there is no memory for it.
    let len = width.checked_mul(height);
    let len = len.and_then(|pixels| pixels.checked_mul(channels.count()));
    check_memory::<u8>(len)?;
    if has_layers(&codestream(bytes))? {
        bail!("JPEG XL files with several frames are not supported");
    }
    let decoder = JxlDecoder::new().with_limits(limits);
    let sixteen = |decoder: &JxlDecoder| {
        check_memory::<u16>(len)?;
        samples::<Gray16, GrayAlpha16, Rgb16, Rgba16>(decoder, bytes, channels)
    };
    let mut deeper = None;
    if depth != BitDepth::Sixteen && has(ExtraChannel::Alpha) {
        // Alpha has a depth of its own, which the decoder does not tell. Where that of the
        // color does not hold its samples, 16 bits hold both.
        let samples = sixteen(&decoder)?;
        let full = depth.max_value() as u32;
        let mut alpha = samples
            .iter()
            .skip(channels.count() - 1)
            .step_by(channels.count());
        if alpha.any(|&alpha| {
            let stored = rescale(alpha.into(), 65_535, full);
            rescale(stored.into(), full, 65_535) != alpha
        }) {
            depth = BitDepth::Sixteen;
            deeper = Some(samples);
        }
    }
    let samples = match (deeper, depth) {
        (Some(samples), _) => Samples::U16(samples, depth),
        (None, BitDepth::Eight) => {
            check_memory::<u8>(len)?;
            Samples::U8(samples::<Gray8, GrayAlpha8, Rgb8, Rgba8>(
                &decoder, bytes, channels,
            )?)
        }
        (None, _) => {
            let decoder = decoder.with_codestream_bit_depth(matches!(bits, 10 | 12));
            Samples::U16(sixteen(&decoder)?, depth)
        }
    };
    Ok(Decoded {
        width: width.try_into()?,
        height: height.try_into()?,
        channels,
        samples,
        color,
        full_scale: FullScale::Peak,
        left_out: (!left_out.is_empty()).then(|| left_out.join("; it ")),
    })
}

/// The samples of the image, in whichever of the four layouts has these channels.
fn samples<G, Ga, Rgb, Rgba>(
    decoder: &JxlDecoder,
    bytes: &[u8],
    channels: Channels,
) -> Result<Vec<G::Sample>>
where
    G: Pixel,
    Ga: Pixel<Sample = G::Sample>,
    Rgb: Pixel<Sample = G::Sample>,
    Rgba: Pixel<Sample = G::Sample>,
    JxlDecoder: DecodeImage<G> + DecodeImage<Ga> + DecodeImage<Rgb> + DecodeImage<Rgba>,
{
    Ok(match channels {
        Channels::Gray => DecodeImage::<G>::decode_image(decoder, bytes)?.into_samples(),
        Channels::GrayAlpha => DecodeImage::<Ga>::decode_image(decoder, bytes)?.into_samples(),
        Channels::Rgb => DecodeImage::<Rgb>::decode_image(decoder, bytes)?.into_samples(),
        _ => DecodeImage::<Rgba>::decode_image(decoder, bytes)?.into_samples(),
    })
}

fn color(profile: &JxlColorProfile, gray: bool) -> Declared {
    let encoding = match profile {
        JxlColorProfile::Icc(icc) => return from_icc(icc, gray).into(),
        JxlColorProfile::Simple(encoding) => encoding,
    };
    match encoding {
        JxlColorEncoding::RgbColorSpace {
            white_point,
            primaries,
            transfer_function,
            ..
        } => {
            let xy = |(x, y): (f32, f32)| (f64::from(x), f64::from(y));
            let [red, green, blue] = primaries.to_xy_coords().map(xy);
            nearest_primaries(red, green, blue, xy(white_point.to_xy_coords()))
                .context("its primaries are invalid")
                .and_then(|primaries| Ok(ColorSpace::new(primaries, transfer(transfer_function)?)?))
                .into()
        }
        // Only the curve matters: gray has no hue to place among primaries.
        JxlColorEncoding::GrayscaleColorSpace {
            transfer_function, ..
        } => transfer(transfer_function)
            .and_then(|transfer| Ok(ColorSpace::new(Primaries::BT709, transfer)?))
            .into(),
        JxlColorEncoding::XYB { .. } => Declared::Unusable("its samples are XYB".into()),
    }
}

fn transfer(function: &JxlTransferFunction) -> Result<TransferFunction> {
    Ok(match function {
        JxlTransferFunction::BT709 => TransferFunction::Bt709,
        JxlTransferFunction::Linear => TransferFunction::Linear,
        JxlTransferFunction::SRGB => TransferFunction::Srgb,
        JxlTransferFunction::PQ => TransferFunction::Pq,
        JxlTransferFunction::HLG => TransferFunction::Hlg,
        JxlTransferFunction::DCI => bail!("its DCI transfer function is not supported"),
        JxlTransferFunction::Gamma(encoding) => {
            // Stored as an integer number of 1e-7. A `gAMA` chunk of a PNG file, where many come
            // from, has 1e-5.
            let encoding = (f64::from(*encoding) * 1e7).round();
            TransferFunction::Gamma(if encoding % 100.0 == 0.0 {
                exponent(encoding / 100.0, 1e5)
            } else {
                exponent(encoding, 1e7)
            })
        }
    })
}

/// Whether the image is put together from several frames. The decoder does so without telling.
/// Frames that only help to decode another one, such as those with repeated shapes, do not count.
fn has_layers(codestream: &[u8]) -> Result<bool> {
    const UNCLEAR: &str = "cannot tell whether the JPEG XL file has several frames; decode the \
                           file to PNG first";

    let mut options = JxlDecoderOptions::default();
    // Ends at the header of the only frame that is shown, which is the last.
    options.scan_frames_only = true;
    options.sample_limit = Some(MOST_SAMPLES);
    let mut decoder = ::jxl::api::JxlDecoder::new(options);
    let mut input = Steps {
        rest: codestream,
        pause: false,
        in_sections: false,
        frames: Vec::new(),
    };
    loop {
        match decoder.process(&mut input, None, None)? {
            // The first frame follows.
            Event::BasicInfo => input.in_sections = true,
            Event::FrameHeader => break,
            // The pauses may make it give up early.
            Event::NeedMoreInput { .. } if !input.rest.is_empty() => {}
            // Only part of a file, which is an error later on.
            _ => return Ok(false),
        }
    }
    let starts = input.frames.iter().map(|&left| codestream.len() - left);
    let starts = Vec::from_iter(starts);
    let shown = decoder.scanned_frames().last();
    let shown = shown.and_then(|frame| usize::try_from(frame.file_offset).ok());
    let shown = shown.context("the JPEG XL file has no image")?;
    // The decoder may read further than it needs before the first frame, so that starts here or
    // a little earlier.
    if starts.first().is_some_and(|&start| shown <= start) {
        return Ok(false);
    }
    if starts.last() != Some(&shown) {
        bail!("{UNCLEAR}");
    }
    // The lowest bit is set in the header of a frame that has all defaults, which is shown. Else
    // the next two are the type: 1 is a smaller version of another frame, and 2 for reference.
    let helps = |start: usize| matches!(codestream[start] & 0b111, 0b010 | 0b100);
    if !starts[1..starts.len() - 1]
        .iter()
        .all(|&start| helps(start))
    {
        return Ok(true);
    }
    // The first frame starts after the fewest bytes that hold the information before it. The
    // decoder finds that number while they fit in its buffer, as all but large profiles do.
    if starts[0] > 2048 {
        bail!("{UNCLEAR}");
    }
    let is_short = |&length: &usize| {
        let mut decoder = ::jxl::api::JxlDecoder::new(JxlDecoderOptions::default());
        let event = decoder.process(&mut &codestream[..length], None, None);
        !matches!(event, Ok(Event::BasicInfo))
    };
    let lengths = Vec::from_iter(0..starts[0]);
    Ok(!helps(lengths.partition_point(is_short)))
}

/// Hands the decoder no more than what it needs to go on, and notes how much is left where each
/// frame starts. The decoder reads headers into a buffer of its own, and the sections that
/// follow in pieces as large as what is available, which is said to be one byte.
struct Steps<'a> {
    rest: &'a [u8],
    /// Whether to return nothing once, for the decoder to try with what it has.
    pause: bool,
    in_sections: bool,
    frames: Vec<usize>,
}

impl JxlBitstreamInput for Steps<'_> {
    fn available_bytes(&mut self) -> io::Result<usize> {
        Ok(self.rest.len().min(1))
    }

    fn read(&mut self, buffers: &mut [IoSliceMut]) -> io::Result<usize> {
        if buffers.iter().map(|buffer| buffer.len()).sum::<usize>() <= 1 {
            self.in_sections = true;
            self.pause = false;
            return self.rest.read_vectored(buffers);
        }
        if std::mem::take(&mut self.in_sections) {
            self.frames.push(self.rest.len());
            self.pause = false;
        }
        self.pause = !self.pause;
        let first = buffers.iter_mut().find(|buffer| !buffer.is_empty());
        match first {
            Some(buffer) if self.pause => Read::read(&mut self.rest, &mut buffer[..1]),
            _ => Ok(0),
        }
    }

    /// Only a preview is skipped, which is not a part of the image.
    fn skip(&mut self, bytes: usize) -> io::Result<usize> {
        self.frames.pop();
        self.in_sections = true;
        self.rest.skip(bytes)
    }
}

/// The image data of the file, without the boxes that may be around it.
fn codestream(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.starts_with(&CONTAINER) {
        return bytes.into();
    }
    let mut parts = Vec::new();
    for (kind, body) in boxes(bytes) {
        match (&kind, body.split_first_chunk()) {
            (b"jxlc", _) => return body.into(),
            // In parts that have a number, of which the highest bit marks the last.
            (b"jxlp", Some((&number, part))) => {
                parts.push((u32::from_be_bytes(number) & !(1 << 31), part));
            }
            _ => {}
        }
    }
    parts.sort_by_key(|&(number, _)| number);
    Vec::from_iter(parts.iter().flat_map(|(_, part)| *part).copied()).into()
}

/// The type and content of all boxes. For a compressed box, the type is that of its content.
fn boxes(bytes: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut boxes = Vec::new();
    // A file without boxes is only image data.
    let mut rest = if bytes.starts_with(&CONTAINER) {
        bytes
    } else {
        &[]
    };
    while let Some((&[l0, l1, l2, l3, ref kind @ ..], body)) = rest.split_first_chunk::<8>() {
        let (length, body) = match (u32::from_be_bytes([l0, l1, l2, l3]), body) {
            // Up to the end of the file.
            (0, _) => (rest.len(), body),
            (1, body) => match body.split_first_chunk() {
                Some((&length, body)) => (
                    usize::try_from(u64::from_be_bytes(length)).unwrap_or(usize::MAX),
                    body,
                ),
                None => break,
            },
            (length, _) => (length as usize, body),
        };
        let content = length.saturating_sub(rest.len() - body.len());
        let content = &body[..content.min(body.len())];
        let kind = match body.first_chunk() {
            Some(inner) if kind == b"brob" => *inner,
            _ => *kind,
        };
        boxes.push((kind, content));
        // A length that does not cover the header is an error, and would not end this loop.
        rest = rest.get(length.max(8)..).unwrap_or_default();
    }
    boxes
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        std::fs::read(format!("{dir}{name}")).unwrap()
    }

    fn error(bytes: &[u8]) -> String {
        format!("{:#}", decode(bytes).err().unwrap())
    }

    /// The header of a JPEG XL image, and nothing after it: a square of side `size`, with these
    /// fields for its bit depth and for its extra channels. Each has a value and a width in bits.
    fn header(size: u32, depth: &[(u32, u32)], extra: &[(u32, u32)]) -> Vec<u8> {
        let count = u32::from(!extra.is_empty());
        let start = [
            (0x0AFF, 16),
            // The height as 18 bits, and a width equal to it.
            (0, 1),
            (2, 2),
            (size - 1, 18),
            (1, 3),
            // Not all defaults, no orientation or animation.
            (0, 1),
            (0, 1),
        ];
        // Samples that fit in 16 bits, and the number of extra channels.
        let middle = [(1, 1), (count, 2)];
        // Not XYB, color as sRGB, no extensions, and default transforms.
        let end = [(0, 1), (1, 1), (0, 2), (1, 1)];
        let fields = [&start[..], depth, &middle, extra, &end].concat();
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

    /// A file that has no samples and claims a square of this size.
    #[cfg(target_os = "linux")]
    pub fn claiming(side: u32) -> Vec<u8> {
        header(side, &EIGHT, &[])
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
            (fixture("layers.jxl"), "several frames"),
            (fixture("patches_layers.jxl"), "several frames"),
            // 1 + 23 bits.
            (header(8, &[(0, 1), (3, 2), (23, 6)], &[]), "with 24 bits"),
            (header(8, &EIGHT, &black), "CMYK"),
            (header(8, &EIGHT, &premultiplied), "premultiplied"),
            (header(8, &EIGHT, &[]), "truncated"),
            (
                header(8, &EIGHT, &[])[..5].to_vec(),
                "ends within its header",
            ),
        ] {
            let error = error(&file);
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    /// A file with this image data in three boxes, of which the last part is the second.
    fn boxed(codestream: &[u8]) -> Vec<u8> {
        let (first, rest) = codestream.split_at(codestream.len() - 10);
        let (second, third) = rest.split_at(5);
        let part = |number: u32, data: &[u8]| {
            let length = data.len() as u32 + 12;
            [
                &length.to_be_bytes(),
                &b"jxlp"[..],
                &number.to_be_bytes(),
                data,
            ]
            .concat()
        };
        let brand = b"\0\0\0\x14ftypjxl \0\0\0\x01jxl ";
        let parts = [part(0, first), part(2 | 1 << 31, third), part(1, second)];
        [&CONTAINER, &brand[..], &parts.concat()].concat()
    }

    #[test]
    fn only_frames_that_are_a_part_of_the_image_are_refused() {
        // Has a frame with shapes that repeat before the one that is shown.
        for file in [fixture("patches.jxl"), boxed(&fixture("patches.jxl"))] {
            let image = decode(&file).unwrap();
            assert_eq!((image.width, image.height), (192, 128));
            assert_eq!(image.left_out, None);
        }
        for name in ["layers.jxl", "patches_layers.jxl"] {
            let error = error(&boxed(&fixture(name)));
            assert!(error.contains("several frames"), "{error}");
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
        for name in ["p3_ref.jxl", "lossy.jxl", "jpeg.jxl", "patches.jxl"] {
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
        use ::jxl::api::{JxlPrimaries, JxlWhitePoint, RenderingIntent};
        let rgb = |primaries, transfer_function| {
            let encoding = JxlColorEncoding::RgbColorSpace {
                white_point: JxlWhitePoint::D65,
                primaries,
                transfer_function,
                rendering_intent: RenderingIntent::Relative,
            };
            color(&JxlColorProfile::Simple(encoding), false)
        };
        use JxlTransferFunction as T;
        for (stored, expected) in [
            (T::BT709, TransferFunction::Bt709),
            (T::Linear, TransferFunction::Linear),
            (T::SRGB, TransferFunction::Srgb),
            (T::PQ, TransferFunction::Pq),
            (T::HLG, TransferFunction::Hlg),
            (T::Gamma(0.45455), TransferFunction::Gamma(2.2)),
            (T::Gamma(0.454_545_5), TransferFunction::Gamma(2.2)),
            (T::Gamma(0.555_555_6), TransferFunction::Gamma(1.8)),
        ] {
            let expected = ColorSpace::new(Primaries::BT2020, expected).unwrap();
            assert_eq!(rgb(JxlPrimaries::BT2100, stored), Declared::Color(expected));
        }
        let Declared::Unusable(reason) = rgb(JxlPrimaries::SRGB, T::DCI) else {
            panic!("DCI is not supported");
        };
        assert!(reason.contains("DCI"), "{reason}");
        // Numbers in place of a name, which are rounded.
        let chromaticities = JxlPrimaries::Chromaticities {
            rx: 0.64001,
            ry: 0.33,
            gx: 0.3,
            gy: 0.6,
            bx: 0.15,
            by: 0.06,
        };
        let color = rgb(chromaticities, T::SRGB);
        assert_eq!(color, Declared::Color(ColorSpace::SRGB));
    }

    #[test]
    fn boxes_are_found_by_type() {
        let file = |boxes: &[&[u8]]| [&CONTAINER, &boxes.concat()[..]].concat();
        let types = |boxes: &[&[u8]]| {
            let file = file(boxes);
            let types = self::boxes(&file).into_iter().map(|(kind, _)| kind);
            Vec::from_iter(types.skip(1))
        };
        assert_eq!(
            types(&[b"\0\0\0\x09jxlc\0", b"\0\0\0\x08jhgm"]),
            [*b"jxlc", *b"jhgm"]
        );
        // Compressed, with a long length, and up to the end.
        assert_eq!(types(&[b"\0\0\0\x0Dbrobjhgm\0"]), [*b"jhgm"]);
        let long = b"\0\0\0\x01free\0\0\0\0\0\0\0\x10";
        assert_eq!(types(&[long, b"\0\0\0\0jhgmabc"]), [*b"free", *b"jhgm"]);
        // Lengths that are too short or too long.
        assert_eq!(
            types(&[b"\0\0\0\x02free", b"\xFF\xFF\xFF\xFFfree"]),
            [*b"free"; 2]
        );
        assert!(self::boxes(b"\xFF\x0A").is_empty());
    }

    #[test]
    fn a_gain_map_is_noted() {
        // `jpeg.jxl` has boxes. The last of its image data does not reach to the end of the file.
        let file = [&fixture("jpeg.jxl")[..], b"\0\0\0\x0Cjhgm\0\0\0\0"].concat();
        let note = decode(&file).unwrap().left_out.unwrap();
        assert!(note.contains("gain map"), "{note}");
    }
}
