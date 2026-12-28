//! Reads image files with their bit depth, channels, and declared color, and makes
//! pairs of them that the `iqa` metrics can score.

#[cfg(feature = "avif")]
mod avif;
#[cfg(feature = "exr")]
mod exr;
#[cfg(feature = "jxl")]
mod jxl;
#[cfg(feature = "tiff")]
mod tiff;

use std::path::Path;

use anyhow::{Context, Result, bail};
#[cfg(any(feature = "png", feature = "tiff", feature = "jxl"))]
use gamut_core::{self as pixel, DecodeImage};
use iqa::{
    BitDepth, Channels, ColorSpace, Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32,
    Image, PixelFormat, Rgb8, Rgb16, RgbF32, Rgba8, Rgba16, RgbaF32,
};

use crate::Metric;

/// What a file says about its color.
#[derive(Debug, PartialEq)]
#[cfg_attr(
    not(any(feature = "icc", feature = "exr")),
    allow(dead_code, reason = "PNM files cannot declare a color")
)]
pub enum Declared {
    /// Nothing.
    Nothing,
    /// This color.
    Color(ColorSpace),
    /// That of this ICC profile, which is none that the metrics take. The samples have to be
    /// converted.
    #[cfg(feature = "icc")]
    Profile(Vec<u8>),
    /// A color that cannot be used, and why.
    Unusable(String),
}

impl From<Result<ColorSpace>> for Declared {
    fn from(color: Result<ColorSpace>) -> Self {
        match color {
            Ok(color) => Self::Color(color),
            Err(e) => Self::Unusable(format!("{e:#}")),
        }
    }
}

/// Interleaved samples, in full range.
#[derive(Debug, PartialEq)]
#[allow(dead_code, reason = "no format has all of these")]
pub enum Samples {
    U8(Vec<u8>),
    /// With this many significant bits.
    U16(Vec<u16>, BitDepth),
    /// With a full scale of 1, which samples may exceed.
    F32(Vec<f32>),
}

/// What a sample at full scale stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code, reason = "EXR files have only open values, and others none")]
pub enum FullScale {
    /// The brightest that a display shows.
    Peak,
    /// Some luminance, which the format leaves open. In cd/m², if the file states it.
    Open(Option<f32>),
}

/// A decoded image file.
#[derive(Debug)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub channels: Channels,
    pub samples: Samples,
    pub color: Declared,
    pub full_scale: FullScale,
    /// What to know about the file, such as what it also holds and the scores leave out. A
    /// sentence without its subject, which is the file.
    pub left_out: Option<String>,
}

#[cfg(any(feature = "png", feature = "jpeg", feature = "tiff"))]
impl Decoded {
    /// Turns the image as the orientation tag of its file says (EXIF 3.0, 4.6.5.1.6). The
    /// decoders for AVIF and JPEG XL do so on their own.
    fn turned(mut self, orientation: u32) -> Self {
        if !(2..=8).contains(&orientation) {
            return self;
        }
        let (width, height) = (self.width as usize, self.height as usize);
        let transposed = orientation >= 5;
        let from_right = matches!(orientation, 2 | 3 | 7 | 8);
        let from_bottom = matches!(orientation, 3 | 4 | 6 | 7);
        // The stored pixel that is shown at this column and row.
        let stored = move |column: usize, row: usize| {
            let (x, y) = if transposed {
                (row, column)
            } else {
                (column, row)
            };
            let x = if from_right { width - 1 - x } else { x };
            let y = if from_bottom { height - 1 - y } else { y };
            y * width + x
        };
        if transposed {
            std::mem::swap(&mut self.width, &mut self.height);
        }
        let (columns, rows) = (self.width as usize, self.height as usize);
        let channels = self.channels.count();
        let order = (0..rows).flat_map(|row| (0..columns).map(move |column| stored(column, row)));
        fn pick<T: Copy>(
            samples: &[T],
            channels: usize,
            order: impl Iterator<Item = usize>,
        ) -> Vec<T> {
            order
                .flat_map(|at| &samples[at * channels..][..channels])
                .copied()
                .collect()
        }
        self.samples = match self.samples {
            Samples::U8(samples) => Samples::U8(pick(&samples, channels, order)),
            Samples::U16(samples, depth) => Samples::U16(pick(&samples, channels, order), depth),
            Samples::F32(samples) => Samples::F32(pick(&samples, channels, order)),
        };
        let note = "is turned as its orientation tag says";
        self.left_out = Some(match self.left_out {
            None => note.into(),
            Some(other) => format!("{note}; it {other}"),
        });
        self
    }
}

#[cfg(any(feature = "png", feature = "jpeg", feature = "avif", feature = "jxl"))]
fn gain_map_note(present: bool) -> Option<String> {
    let note = "has an HDR gain map, which is not applied; only the base image is scored";
    present.then(|| note.into())
}

/// Reads and decodes an image file. The content decides its format, not its name.
pub fn load(path: &Path) -> Result<Decoded> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    decode(&bytes).with_context(|| format!("failed to decode image: {}", path.display()))
}

fn decode(bytes: &[u8]) -> Result<Decoded> {
    match bytes {
        #[cfg(feature = "png")]
        [0x89, b'P', b'N', b'G', ..] => png::decode(bytes),
        #[cfg(not(feature = "png"))]
        [0x89, b'P', b'N', b'G', ..] => not_built("PNG", "png"),
        #[cfg(feature = "jpeg")]
        [0xFF, 0xD8, 0xFF, ..] => jpeg::decode(bytes),
        #[cfg(not(feature = "jpeg"))]
        [0xFF, 0xD8, 0xFF, ..] => not_built("JPEG", "jpeg"),
        #[cfg(feature = "pnm")]
        [b'P', b'1'..=b'7', ..] => pnm::decode(bytes),
        #[cfg(not(feature = "pnm"))]
        [b'P', b'1'..=b'7', ..] => not_built("PNM", "pnm"),
        // The last two are BigTIFF.
        [b'I', b'I', 42, 0, ..]
        | [b'M', b'M', 0, 42, ..]
        | [b'I', b'I', 43, 0, ..]
        | [b'M', b'M', 0, 43, ..] => {
            #[cfg(feature = "tiff")]
            return tiff::decode(bytes);
            #[cfg(not(feature = "tiff"))]
            return not_built("TIFF", "tiff");
        }
        #[cfg(feature = "exr")]
        [0x76, 0x2F, 0x31, 0x01, ..] => exr::decode(bytes),
        #[cfg(not(feature = "exr"))]
        [0x76, 0x2F, 0x31, 0x01, ..] => not_built("EXR", "exr"),
        [0xFF, 0x0A, ..] | [0, 0, 0, 12, b'J', b'X', b'L', b' ', ..] => {
            #[cfg(feature = "jxl")]
            return jxl::decode(bytes);
            #[cfg(not(feature = "jxl"))]
            return not_built("JPEG XL", "jxl");
        }
        _ if is_avif(bytes) => {
            #[cfg(feature = "avif")]
            return avif::decode(bytes);
            #[cfg(not(feature = "avif"))]
            return not_built("AVIF", "avif");
        }
        _ => bail!("not a PNG, JPEG, PNM, TIFF, EXR, AVIF, or JPEG XL file"),
    }
}

#[cfg(not(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "tiff",
    feature = "exr",
    feature = "avif",
    feature = "jxl"
)))]
fn not_built(format: &str, feature: &str) -> Result<Decoded> {
    bail!("this iqa-cli was built without {format} support; enable its `{feature}` feature")
}

/// Whether the file has the brand of an AVIF image or sequence. Files of other formats, such
/// as HEIC and MP4, start in the same way.
fn is_avif(bytes: &[u8]) -> bool {
    let Some((&[l0, l1, l2, l3, b'f', b't', b'y', b'p'], rest)) = bytes.split_first_chunk() else {
        return false;
    };
    let length = u32::from_be_bytes([l0, l1, l2, l3]) as usize;
    let brands = &rest[..rest.len().min(length.saturating_sub(8))];
    // The second of these is a version and not a brand.
    let (brands, _) = brands.as_chunks::<4>();
    brands
        .iter()
        .any(|brand| [b"avif", b"avio", b"avis"].contains(&brand))
}

/// Refuses an image that is larger than the decoders of the `gamut` crates accept, which by
/// default is 32,768 pixels per side and 2^28 in all.
#[cfg(any(feature = "pnm", feature = "exr"))]
fn check_size(width: u32, height: u32) -> Result<()> {
    if !gamut_core::DecodeLimits::new().admits_dimensions(width, height) {
        bail!("the image has {width}x{height} pixels, which exceeds the limits");
    }
    Ok(())
}

/// Decodes an image in whichever layout has these channels: with 8-bit samples for a depth of
/// 8, or else with 16-bit samples of that depth.
#[cfg(any(feature = "png", feature = "tiff", feature = "jxl"))]
fn samples<D>(
    decoder: &D,
    bytes: &[u8],
    channels: Channels,
    depth: BitDepth,
) -> Result<(u32, u32, Samples)>
where
    D: DecodeImage<pixel::Gray8>
        + DecodeImage<pixel::GrayAlpha8>
        + DecodeImage<pixel::Rgb8>
        + DecodeImage<pixel::Rgba8>
        + DecodeImage<pixel::Gray16>
        + DecodeImage<pixel::GrayAlpha16>
        + DecodeImage<pixel::Rgb16>
        + DecodeImage<pixel::Rgba16>,
{
    fn read<P: pixel::Pixel>(
        decoder: &impl DecodeImage<P>,
        bytes: &[u8],
        samples: impl Fn(Vec<P::Sample>) -> Samples,
    ) -> Result<(u32, u32, Samples)> {
        let image = decoder.decode_image(bytes)?;
        let (width, height) = (image.width(), image.height());
        Ok((width, height, samples(image.into_samples())))
    }
    let deep = |samples| Samples::U16(samples, depth);
    match (channels, depth) {
        (Channels::Gray, BitDepth::Eight) => read::<pixel::Gray8>(decoder, bytes, Samples::U8),
        (Channels::GrayAlpha, BitDepth::Eight) => {
            read::<pixel::GrayAlpha8>(decoder, bytes, Samples::U8)
        }
        (Channels::Rgb, BitDepth::Eight) => read::<pixel::Rgb8>(decoder, bytes, Samples::U8),
        (_, BitDepth::Eight) => read::<pixel::Rgba8>(decoder, bytes, Samples::U8),
        (Channels::Gray, _) => read::<pixel::Gray16>(decoder, bytes, deep),
        (Channels::GrayAlpha, _) => read::<pixel::GrayAlpha16>(decoder, bytes, deep),
        (Channels::Rgb, _) => read::<pixel::Rgb16>(decoder, bytes, deep),
        _ => read::<pixel::Rgba16>(decoder, bytes, deep),
    }
}

/// The orientation in Exif data. As in other readers, damaged data has none.
#[cfg(any(feature = "png", feature = "jpeg"))]
fn orientation(exif: Option<Vec<u8>>) -> u32 {
    exif.and_then(|exif| gamut_exif::Exif::parse(&exif).ok()?.orientation())
        .map_or(1, u32::from)
}

/// `value · to / from`, rounded. `value` is at most `from`.
#[cfg(any(feature = "pnm", feature = "avif", all(test, feature = "jxl")))]
fn rescale(value: u32, from: u32, to: u32) -> u16 {
    ((value * to + from / 2) / from) as u16
}

#[cfg(feature = "png")]
mod png {
    use anyhow::{Context, Result, anyhow, bail};
    use gamut_core::Cicp;
    use gamut_png::{
        ColorType, DeconstructLimits, PngDecoder, PngMetadata, SegmentKind, deconstruct_with_limits,
    };
    use iqa::{BitDepth, Channels, ColorSpace, TransferFunction};

    use super::{Declared, Decoded, FullScale, gain_map_note, orientation, samples};
    use crate::icc::{self, exponent, nearest_primaries};

    /// The chunks that declare a color, in the precedence of the PNG specification (third
    /// edition, 4.3).
    const COLOR: [&[u8; 4]; 5] = [b"cICP", b"iCCP", b"sRGB", b"gAMA", b"cHRM"];

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        // Only for the chunks: the samples are not looked at.
        let report =
            deconstruct_with_limits(bytes, DeconstructLimits::default().with_max_image_bytes(0))?;
        let mut color_chunks = Vec::new();
        let mut in_samples = false;
        for segment in &report.segments {
            let SegmentKind::Chunk {
                chunk_type, crc_ok, ..
            } = segment.kind
            else {
                continue;
            };
            in_samples |= chunk_type == *b"IDAT";
            if COLOR.contains(&&chunk_type) {
                color_chunks.push((chunk_type, crc_ok && !in_samples));
            } else if !crc_ok {
                bail!(
                    "the {} chunk of the PNG file is damaged",
                    chunk_type.escape_ascii()
                );
            }
        }

        let transparent = report.chunk(b"tRNS").is_some();
        let channels = match report.header.color_type {
            ColorType::Grayscale if !transparent => Channels::Gray,
            ColorType::Grayscale | ColorType::GrayscaleAlpha => Channels::GrayAlpha,
            ColorType::Truecolor | ColorType::Indexed if !transparent => Channels::Rgb,
            _ => Channels::Rgba,
        };
        let depth = match report.header.bit_depth {
            16 => BitDepth::Sixteen,
            _ => BitDepth::Eight,
        };
        let decoder = PngDecoder::new();
        let (width, height, samples) = samples(&decoder, bytes, channels, depth)?;
        let mut metadata = decoder.metadata(bytes)?;
        let exif = metadata.exif.take();
        let decoded = Decoded {
            width,
            height,
            channels,
            samples,
            color: color(metadata, &color_chunks, channels),
            // As written by Skia.
            left_out: gain_map_note(report.chunk(b"gmAP").is_some()),
            full_scale: FullScale::Peak,
        };
        Ok(decoded.turned(orientation(exif)))
    }

    /// The color that the chunks declare, each of which comes with whether it is intact and in
    /// its place.
    fn color(metadata: PngMetadata, chunks: &[([u8; 4], bool)], channels: Channels) -> Declared {
        // Whether the chunk is there, or an error if it cannot be relied on.
        let there = |kind: &[u8; 4]| {
            let mut found = chunks.iter().filter(|(other, _)| other == kind);
            match (found.next(), found.next()) {
                (None, _) => Ok(false),
                (Some((_, true)), None) => Ok(true),
                _ => Err(damaged(kind)),
            }
        };
        let declared = || -> Result<Declared> {
            if there(b"cICP")? {
                let cicp = metadata.cicp.ok_or_else(|| damaged(b"cICP"))?;
                return Ok(icc::coded(Cicp {
                    color_primaries: cicp.color_primaries.into(),
                    transfer_characteristics: cicp.transfer_function.into(),
                    matrix_coefficients: cicp.matrix_coefficients.into(),
                    full_range: cicp.full_range,
                })
                .into());
            }
            if there(b"iCCP")? {
                let icc = metadata.icc_profile.ok_or_else(|| damaged(b"iCCP"))?;
                return Ok(icc::declared(icc.profile, channels));
            }
            // Its content is only a rendering intent, which does not matter here.
            if there(b"sRGB")? {
                return Ok(Declared::Color(ColorSpace::SRGB));
            }
            let (gama, chrm) = (there(b"gAMA")?, there(b"cHRM")?);
            if !gama && !chrm {
                return Ok(Declared::Nothing);
            }
            // Where one is missing, its half is that of sRGB, as in libjxl.
            let transfer = match metadata.gamma.filter(|&encoding| encoding != 0) {
                None if gama => return Err(damaged(b"gAMA")),
                None => TransferFunction::Srgb,
                Some(100_000) => TransferFunction::Linear,
                Some(encoding) => TransferFunction::Gamma(exponent(encoding.into(), 1e5)),
            };
            let primaries = match metadata.chromaticities {
                None if chrm => return Err(damaged(b"cHRM")),
                None => ColorSpace::SRGB.primaries(),
                Some(c) => nearest_primaries(
                    [c.red, c.green, c.blue, c.white]
                        .map(|(x, y)| (f64::from(x) / 1e5, f64::from(y) / 1e5)),
                )
                .context("its cHRM chunk is invalid")?,
            };
            ColorSpace::new(primaries, transfer)
                .map(Declared::Color)
                .map_err(|e| anyhow!("its gAMA chunk is invalid: {e}"))
        };
        declared().unwrap_or_else(|e| Declared::Unusable(format!("{e:#}")))
    }

    fn damaged(kind: &[u8; 4]) -> anyhow::Error {
        anyhow!("its {} chunk is damaged or misplaced", kind.escape_ascii())
    }

    #[cfg(test)]
    mod tests {
        use ::png::{self, ColorType};

        use super::*;
        use crate::load::Samples;

        /// A 4x1 PNG with these packed samples.
        fn file(
            color: ColorType,
            depth: png::BitDepth,
            palette: &[u8],
            transparent: &[u8],
            samples: &[u8],
        ) -> Vec<u8> {
            let mut file = Vec::new();
            let mut encoder = png::Encoder::new(&mut file, 4, 1);
            encoder.set_color(color);
            encoder.set_depth(depth);
            if !palette.is_empty() {
                encoder.set_palette(palette);
            }
            if !transparent.is_empty() {
                encoder.set_trns(transparent);
            }
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(samples).unwrap();
            writer.finish().unwrap();
            file
        }

        /// The samples of an interlaced file come in seven passes, of which each has the pixels
        /// with its number here (PNG, third edition, 8.1).
        #[test]
        fn interlaced_files_are_put_in_order() {
            const PASSES: [&[u8; 8]; 8] = [
                b"16462646",
                b"77777777",
                b"56565656",
                b"77777777",
                b"36463646",
                b"77777777",
                b"56565656",
                b"77777777",
            ];
            let chunk = |kind: &[u8; 4], data: &[u8]| {
                let body = [&kind[..], data].concat();
                let sum = crate::load::crc(&body).to_be_bytes();
                [&(data.len() as u32).to_be_bytes()[..], &body, &sum].concat()
            };
            let mut rows = Vec::new();
            for pass in b'1'..=b'7' {
                for (y, row) in PASSES.iter().enumerate() {
                    let pixels = (0..8).filter(|&x| row[x] == pass);
                    let pixels: Vec<u8> = pixels.map(|x| (y * 8 + x) as u8).collect();
                    if !pixels.is_empty() {
                        // Each row starts with its filter, which is none.
                        rows.push(0);
                        rows.extend(pixels);
                    }
                }
            }
            // A zlib stream that is not compressed, with its checksum.
            let (a, b) = rows.iter().fold((1, 0), |(a, b), &byte| {
                let a = (a + u32::from(byte)) % 65_521;
                (a, (a + b) % 65_521)
            });
            let length = rows.len() as u16;
            let data = [
                &b"\x78\x01\x01"[..],
                &length.to_le_bytes(),
                &(!length).to_le_bytes(),
                &rows,
                &(b << 16 | a).to_be_bytes(),
            ];
            let file = [
                b"\x89PNG\r\n\x1a\n".to_vec(),
                chunk(b"IHDR", &[0, 0, 0, 8, 0, 0, 0, 8, 8, 0, 0, 0, 1]),
                chunk(b"IDAT", &data.concat()),
                chunk(b"IEND", &[]),
            ];
            let image = decode(&file.concat()).unwrap();
            assert_eq!(image.samples, Samples::U8((0..64).collect()));
        }

        #[test]
        fn every_kind_of_png_becomes_full_scale_samples() {
            use ColorType::{Grayscale, GrayscaleAlpha, Indexed, Rgb};
            use png::BitDepth::{Eight, Four, One, Sixteen, Two};

            let check = |file: Vec<u8>, channels, samples| {
                let decoded = decode(&file).unwrap();
                assert_eq!((decoded.width, decoded.height), (4, 1));
                assert_eq!((decoded.channels, decoded.samples), (channels, samples));
            };
            let eight = |samples: &[u8]| Samples::U8(samples.to_vec());

            for (depth, packed, expected) in [
                (One, &[0b0110_0000][..], [0, 255, 255, 0]),
                (Two, &[0b0001_1011], [0, 85, 170, 255]),
                (Four, &[0x01, 0xEF], [0, 17, 238, 255]),
                (Eight, &[0, 1, 254, 255], [0, 1, 254, 255]),
            ] {
                let gray = file(Grayscale, depth, &[], &[], packed);
                check(gray, Channels::Gray, eight(&expected));
            }
            check(
                file(Grayscale, Sixteen, &[], &[], &[0, 1, 1, 0, 2, 3, 255, 255]),
                Channels::Gray,
                Samples::U16(vec![1, 256, 515, 65_535], BitDepth::Sixteen),
            );
            check(
                file(GrayscaleAlpha, Eight, &[], &[], &[1, 2, 3, 4, 5, 6, 7, 8]),
                Channels::GrayAlpha,
                eight(&[1, 2, 3, 4, 5, 6, 7, 8]),
            );

            let palette = [10, 11, 12, 20, 21, 22, 30, 31, 32];
            check(
                file(Indexed, Two, &palette, &[], &[0b1001_0010]),
                Channels::Rgb,
                eight(&[30, 31, 32, 20, 21, 22, 10, 11, 12, 30, 31, 32]),
            );
            // Colors after the end of `tRNS` are opaque.
            check(
                file(Indexed, Eight, &palette, &[0, 128], &[2, 1, 0, 2]),
                Channels::Rgba,
                eight(&[
                    30, 31, 32, 255, 20, 21, 22, 128, 10, 11, 12, 0, 30, 31, 32, 255,
                ]),
            );

            // One color is transparent, given with two bytes per channel.
            check(
                file(Grayscale, Two, &[], &[0, 2], &[0b0001_1011]),
                Channels::GrayAlpha,
                eight(&[0, 255, 85, 255, 170, 0, 255, 255]),
            );
            let rgb = [1, 2, 3, 1, 2, 4, 1, 2, 3, 9, 9, 9];
            check(
                file(Rgb, Eight, &[], &[0, 1, 0, 2, 0, 3], &rgb),
                Channels::Rgba,
                eight(&[1, 2, 3, 0, 1, 2, 4, 255, 1, 2, 3, 0, 9, 9, 9, 255]),
            );
        }
    }
}

#[cfg(feature = "jpeg")]
mod jpeg {
    use anyhow::{Result, anyhow, bail};
    use gamut_core::PixelFormat;
    use gamut_jpeg::JpegDecoder;
    use iqa::Channels;

    use super::{Declared, Decoded, FullScale, Samples, gain_map_note, orientation};
    use crate::icc;

    /// Strings that only files with a gain map contain: the XMP namespace of Ultra
    /// HDR, the identifier of ISO 21496-1, and Apple's name for the extra image.
    const GAIN_MAP: [&[u8]; 3] = [
        b"http://ns.adobe.com/hdr-gain-map/1.0/",
        b"urn:iso:std:iso:ts:21496:-1",
        b"urn:com:apple:photo:2020:aux:hdrgainmap",
    ];

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        let decoder = JpegDecoder::new();
        if decoder.info(bytes)?.components == 4 {
            bail!("CMYK JPEG files are not supported");
        }
        let image = decoder.decode_native(bytes)?;
        let channels = match image.format() {
            PixelFormat::Gray8 => Channels::Gray,
            PixelFormat::Rgb8 => Channels::Rgb,
            other => bail!("JPEG files with {other:?} samples are not supported"),
        };
        // The decoder has read the same segments, so what is left to fail are the parts that a
        // profile is stored in.
        let metadata = decoder
            .metadata(bytes)
            .map_err(|e| anyhow!("its ICC profile is incomplete: {e}"))?;
        let has_gain_map = GAIN_MAP
            .iter()
            .any(|name| bytes.windows(name.len()).any(|window| window == *name));
        let decoded = Decoded {
            width: image.width(),
            height: image.height(),
            channels,
            samples: Samples::U8(image.into_samples()),
            color: match metadata.icc {
                Some(icc) => icc::declared(icc, channels),
                None => Declared::Nothing,
            },
            left_out: gain_map_note(has_gain_map),
            full_scale: FullScale::Peak,
        };
        Ok(decoded.turned(orientation(metadata.exif)))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn fixture(name: &str) -> Vec<u8> {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
            std::fs::read(format!("{dir}{name}")).unwrap()
        }

        /// `make.py` had libjpeg-turbo decode these files.
        #[test]
        fn samples_are_those_of_libjpeg_turbo() {
            for name in ["420.jpg", "422_progressive.jpg", "gray.jpg"] {
                let image = decode(&fixture(name)).unwrap();
                let expected = image::load_from_memory(&fixture(&format!("{name}.png"))).unwrap();
                assert_eq!(
                    image.channels.count(),
                    usize::from(expected.color().channel_count())
                );
                assert_eq!(image.samples, Samples::U8(expected.into_bytes()), "{name}");
            }
        }

        #[test]
        fn every_cut_is_an_error() {
            for name in ["p3_ref.jpg", "422_progressive.jpg", "gray.jpg"] {
                let file = fixture(name);
                for length in 0..file.len() {
                    assert!(decode(&file[..length]).is_err(), "{name}: {length}");
                }
            }
        }
    }
}

#[cfg(feature = "pnm")]
mod pnm {
    use std::io::Cursor;

    use anyhow::{Result, bail};
    use image::codecs::pnm::PnmDecoder;
    use image::{ColorType, ExtendedColorType, ImageDecoder};
    use iqa::{BitDepth, Channels};

    use super::{Declared, Decoded, FullScale, Samples, check_size, rescale};

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        let decoder = PnmDecoder::new(Cursor::new(bytes))?;
        let (width, height) = decoder.dimensions();
        check_size(width, height)?;
        let maximum = decoder.header().maximal_sample();
        if maximum == 0 {
            bail!("the maximum sample value is zero");
        }
        let bitmap = matches!(
            decoder.original_color_type(),
            ExtendedColorType::L1 | ExtendedColorType::La1
        );
        let (channels, wide) = match decoder.color_type() {
            ColorType::L8 => (Channels::Gray, false),
            ColorType::La8 => (Channels::GrayAlpha, false),
            ColorType::Rgb8 => (Channels::Rgb, false),
            ColorType::Rgba8 => (Channels::Rgba, false),
            ColorType::L16 => (Channels::Gray, true),
            ColorType::La16 => (Channels::GrayAlpha, true),
            ColorType::Rgb16 => (Channels::Rgb, true),
            ColorType::Rgba16 => (Channels::Rgba, true),
            other => bail!("PNM files with {other:?} samples are not supported"),
        };
        let mut samples = vec![0; decoder.total_bytes().try_into()?];
        decoder.read_image(&mut samples)?;
        let samples = if wide {
            let (pairs, _) = samples.as_chunks::<2>();
            let samples = pairs.iter().map(|&pair| u16::from_ne_bytes(pair));
            restore(samples, 65_535, maximum)
        } else if bitmap || 255 % maximum == 0 {
            // Stretched to 255 without rounding.
            Samples::U8(samples)
        } else {
            restore(samples.into_iter().map(u16::from), 255, maximum)
        };
        Ok(Decoded {
            width,
            height,
            channels,
            samples,
            // The format has no way to state one.
            color: Declared::Nothing,
            left_out: None,
            full_scale: FullScale::Peak,
        })
    }

    /// Takes back that `image` stretches samples from the file's maximum to `full`,
    /// the largest value it stores them as.
    ///
    /// Where the maximum is not that of a bit depth, such as 100, they are stretched
    /// to 16 bits instead, where rounding costs the least.
    fn restore(samples: impl Iterator<Item = u16>, full: u32, maximum: u32) -> Samples {
        let samples = samples.map(|v| rescale(v.into(), full, maximum));
        let depth = match maximum {
            1023 => BitDepth::Ten,
            4095 => BitDepth::Twelve,
            65_535 => BitDepth::Sixteen,
            _ => {
                let samples = samples.map(|v| rescale(v.into(), maximum, 65_535));
                return Samples::U16(samples.collect(), BitDepth::Sixteen);
            }
        };
        Samples::U16(samples.collect(), depth)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn decode_gray(maximum: u32, values: &[u16]) -> Samples {
            // No side may be longer than the limit.
            let width = values.len().min(1000);
            let height = values.len().div_ceil(width);
            let mut file = format!("P5 {width} {height} {maximum}\n").into_bytes();
            let padding = [0].iter().cycle();
            for value in values.iter().chain(padding).take(width * height) {
                let bytes = value.to_be_bytes();
                file.extend(if maximum > 255 {
                    &bytes[..]
                } else {
                    &bytes[1..]
                });
            }
            match decode(&file).unwrap().samples {
                Samples::U8(samples) => Samples::U8(samples[..values.len()].to_vec()),
                Samples::U16(samples, depth) => {
                    Samples::U16(samples[..values.len()].to_vec(), depth)
                }
                Samples::F32(_) => panic!("the samples are integers"),
            }
        }

        #[test]
        fn samples_keep_the_depth_their_maximum_states() {
            for (maximum, depth) in [
                (1023, BitDepth::Ten),
                (4095, BitDepth::Twelve),
                (65_535, BitDepth::Sixteen),
            ] {
                let values: Vec<u16> = (0..=maximum).map(|v| v as u16).collect();
                let samples = decode_gray(maximum, &values);
                assert!(samples == Samples::U16(values, depth), "{maximum}");
            }
            let samples = decode_gray(255, &[0, 1, 254, 255]);
            assert_eq!(samples, Samples::U8(vec![0, 1, 254, 255]));
        }

        #[test]
        fn other_maximums_are_stretched_to_full_scale() {
            assert_eq!(decode_gray(15, &[0, 1, 15]), Samples::U8(vec![0, 17, 255]));
            for maximum in [100u32, 127, 254, 511, 60_000] {
                let values: Vec<u16> = (0..=maximum).map(|v| v as u16).collect();
                let full = values
                    .iter()
                    .map(|&v| (f64::from(v) * 65_535.0 / f64::from(maximum)).round() as u16);
                let expected = Samples::U16(full.collect(), BitDepth::Sixteen);
                assert!(decode_gray(maximum, &values) == expected, "{maximum}");
            }
        }

        #[test]
        fn bitmaps_and_alpha_are_read() {
            let bitmap = decode(b"P1 2 1\n1 0\n").unwrap();
            assert_eq!(bitmap.channels, Channels::Gray);
            assert_eq!(bitmap.samples, Samples::U8(vec![0, 255]));
            let header = "P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
            let rgba = decode(&[header.as_bytes(), &[1, 2, 3, 4]].concat()).unwrap();
            assert_eq!(rgba.channels, Channels::Rgba);
            assert_eq!(rgba.samples, Samples::U8(vec![1, 2, 3, 4]));
        }
    }
}

/// Two images of the same kind.
pub trait Pair {
    /// Scores the second image against the first.
    fn score(&self, metric: Metric) -> iqa::Result<f64>;
}

struct Images<F: PixelFormat> {
    reference: Image<F>,
    distorted: Image<F>,
    /// Whether nothing says what luminance a sample at full scale stands for.
    open_scale: bool,
}

impl<F: PixelFormat> Pair for Images<F> {
    fn score(&self, metric: Metric) -> iqa::Result<f64> {
        // The metric would take full scale as the brightness of an SDR display, which is
        // right for other files.
        if self.open_scale && metric == Metric::Butteraugli {
            return Err(iqa::Error::UnsupportedColor {
                metric: "Butteraugli",
                reason: "EXR files do not fix the luminance of a sample of 1; state it with \
                         --peak-luminance",
            });
        }
        metric.compute(&self.reference, &self.distorted)
    }
}

/// Two images of different depths.
struct Mixed {
    /// With both depths converted to one, for the metrics that take samples exactly.
    exact: Box<dyn Pair>,
    /// What the files hold, for the metrics whose reference tools scale each file by itself.
    reference: (Samples, Channels),
    distorted: (Samples, Channels),
    images: Unbuilt,
}

impl Pair for Mixed {
    fn score(&self, metric: Metric) -> iqa::Result<f64> {
        if !matches!(metric, Metric::Ssimulacra2 | Metric::Butteraugli) {
            return self.exact.score(metric);
        }
        // Built for each of the two metrics, so that no third copy stays in memory.
        let [reference, distorted] = [&self.reference, &self.distorted]
            .map(|(samples, channels)| (samples.scaled_as_libjxl(), *channels));
        self.images.build_f32(reference, distorted)?.score(metric)
    }
}

/// Makes a pair of two images that share a color.
///
/// Where they differ in channels or bit depth, both take on what holds either
/// without loss: gray becomes RGB, a missing alpha channel is opaque, and 8 bits
/// become 16. Depths that are not multiples of each other become `f32`, and so does
/// what is compared to `f32`. SSIMULACRA2 and Butteraugli get images of different depths
/// as `f32` always, each scaled as their reference tools load it.
pub fn pair(reference: Decoded, distorted: Decoded, color: ColorSpace) -> Result<Box<dyn Pair>> {
    let size = (reference.width, reference.height);
    if size != (distorted.width, distorted.height) {
        bail!(
            "the images differ in size: {}x{} and {}x{}",
            size.0,
            size.1,
            distorted.width,
            distorted.height
        );
    }
    let (a, b) = (reference.channels, distorted.channels);
    let rgb = [a, b].iter().any(|&c| c.count() >= 3);
    let channels = match (rgb, a.has_alpha() || b.has_alpha()) {
        (false, false) => Channels::Gray,
        (false, true) => Channels::GrayAlpha,
        (true, false) => Channels::Rgb,
        (true, true) => Channels::Rgba,
    };
    let images = Unbuilt {
        size,
        color,
        channels,
        open_scale: color.peak_luminance().is_none()
            && [reference.full_scale, distorted.full_scale]
                .iter()
                .any(|scale| matches!(scale, FullScale::Open(_))),
    };

    use Samples::{F32, U8, U16};
    let (r, d) = (reference.samples, distorted.samples);
    let (r, d) = match (r, d) {
        (U8(r), U8(d)) => {
            return Ok(images.build::<Gray8, GrayAlpha8, Rgb8, Rgba8>(
                (r, a),
                (d, b),
                255,
                BitDepth::Eight,
            )?);
        }
        (U16(r, depth), U16(d, other)) if depth == other => {
            return Ok(images.build_u16((r, a), (d, b), depth)?);
        }
        (F32(r), F32(d)) => return Ok(images.build_f32((r, a), (d, b))?),
        different => different,
    };
    let exact = match (&r, &d) {
        (U8(r), U16(d, BitDepth::Sixteen)) => {
            images.build_u16((widen(r), a), (d.clone(), b), BitDepth::Sixteen)?
        }
        (U16(r, BitDepth::Sixteen), U8(d)) => {
            images.build_u16((r.clone(), a), (widen(d), b), BitDepth::Sixteen)?
        }
        _ => images.build_f32((r.to_f32(), a), (d.to_f32(), b))?,
    };
    Ok(Box::new(Mixed {
        exact,
        reference: (r, a),
        distorted: (d, b),
        images,
    }))
}

/// The same samples at 16 bits. 65,535 is 257 times 255.
fn widen(samples: &[u8]) -> Vec<u16> {
    samples.iter().map(|&v| u16::from(v) * 257).collect()
}

impl Samples {
    /// The samples with a full scale of 1, each rounded once.
    fn to_f32(&self) -> Vec<f32> {
        self.normalized(|value, full| (f64::from(value) / full) as f32)
    }

    /// The samples with a full scale of 1, as the loader of the reference tools of
    /// SSIMULACRA2 and Butteraugli makes them (`ConvertFromExternal` in libjxl's
    /// `enc_external_image.cc`). It multiplies by the rounded reciprocal of full scale, as
    /// `iqa` does with integer samples for these metrics.
    fn scaled_as_libjxl(&self) -> Vec<f32> {
        self.normalized(|value, full| (1.0 / full) as f32 * f32::from(value))
    }

    /// Applies `normalize` to integer samples and the full scale of their depth.
    fn normalized(&self, normalize: impl Fn(u16, f64) -> f32) -> Vec<f32> {
        match self {
            Self::U8(samples) => {
                let full = BitDepth::Eight.max_value();
                samples.iter().map(|&v| normalize(v.into(), full)).collect()
            }
            Self::U16(samples, depth) => {
                let full = depth.max_value();
                samples.iter().map(|&v| normalize(v, full)).collect()
            }
            Self::F32(samples) => samples.clone(),
        }
    }
}

/// What the two images of a pair share.
struct Unbuilt {
    size: (u32, u32),
    color: ColorSpace,
    channels: Channels,
    open_scale: bool,
}

impl Unbuilt {
    fn build_u16(
        &self,
        reference: (Vec<u16>, Channels),
        distorted: (Vec<u16>, Channels),
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>> {
        let opaque = depth.max_value() as u16;
        self.build::<Gray16, GrayAlpha16, Rgb16, Rgba16>(reference, distorted, opaque, depth)
    }

    fn build_f32(
        &self,
        reference: (Vec<f32>, Channels),
        distorted: (Vec<f32>, Channels),
    ) -> iqa::Result<Box<dyn Pair>> {
        self.build::<GrayF32, GrayAlphaF32, RgbF32, RgbaF32>(
            reference,
            distorted,
            1.0,
            BitDepth::Float,
        )
    }

    /// Builds the pair in whichever of the four formats has the shared channels.
    fn build<G, Ga, Rgb, Rgba>(
        &self,
        reference: (Vec<G::Sample>, Channels),
        distorted: (Vec<G::Sample>, Channels),
        opaque: G::Sample,
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>>
    where
        G: PixelFormat,
        Ga: PixelFormat<Sample = G::Sample>,
        Rgb: PixelFormat<Sample = G::Sample>,
        Rgba: PixelFormat<Sample = G::Sample>,
    {
        let [reference, distorted] = [reference, distorted]
            .map(|(samples, from)| convert(samples, from, self.channels, opaque));
        match self.channels.count() {
            1 => self.images::<G>(reference, distorted, depth),
            2 => self.images::<Ga>(reference, distorted, depth),
            3 => self.images::<Rgb>(reference, distorted, depth),
            _ => self.images::<Rgba>(reference, distorted, depth),
        }
    }

    fn images<F: PixelFormat>(
        &self,
        reference: Vec<F::Sample>,
        distorted: Vec<F::Sample>,
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>> {
        let (width, height) = self.size;
        let image =
            |samples| Image::<F>::new(width, height, samples, self.color)?.with_bit_depth(depth);
        Ok(Box::new(Images {
            reference: image(reference)?,
            distorted: image(distorted)?,
            open_scale: self.open_scale,
        }))
    }
}

/// Repeats gray as R, G, and B and adds opaque alpha, as far as `to` has them and
/// `from` does not.
fn convert<T: Copy>(samples: Vec<T>, from: Channels, to: Channels, opaque: T) -> Vec<T> {
    if from == to {
        return samples;
    }
    let colors = |channels: Channels| channels.count() - usize::from(channels.has_alpha());
    let (stored, wanted) = (colors(from), colors(to));
    let pixels = samples.chunks_exact(from.count());
    let mut out = Vec::with_capacity(pixels.len() * to.count());
    for pixel in pixels {
        out.extend((0..wanted).map(|c| pixel[c.min(stored - 1)]));
        if to.has_alpha() {
            out.push(if from.has_alpha() {
                pixel[stored]
            } else {
                opaque
            });
        }
    }
    out
}

/// The checksum of PNG chunks (PNG, annex D).
#[cfg(all(test, feature = "png"))]
fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 * (crc & 1))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_adds_only_what_is_missing() {
        use Channels::{Gray, GrayAlpha, Rgb, Rgba};
        let two = vec![1, 2];
        assert_eq!(convert(two.clone(), Gray, Gray, 9), [1, 2]);
        assert_eq!(convert(two.clone(), Gray, GrayAlpha, 9), [1, 9, 2, 9]);
        assert_eq!(convert(two.clone(), Gray, Rgb, 9), [1, 1, 1, 2, 2, 2]);
        assert_eq!(
            convert(two.clone(), Gray, Rgba, 9),
            [1, 1, 1, 9, 2, 2, 2, 9]
        );
        assert_eq!(convert(two, GrayAlpha, Rgba, 9), [1, 1, 1, 2]);
        assert_eq!(convert(vec![1, 2, 3], Rgb, Rgba, 9), [1, 2, 3, 9]);
    }

    fn gray(samples: Samples) -> Decoded {
        Decoded {
            width: 4,
            height: 1,
            channels: Channels::Gray,
            samples,
            color: Declared::Nothing,
            left_out: None,
            full_scale: FullScale::Peak,
        }
    }

    /// The same signal at every depth has no error against itself at another.
    #[test]
    fn depths_are_compared_at_full_scale() {
        let eight = || gray(Samples::U8(vec![0, 51, 204, 255]));
        let at = |full: u32, depth| {
            let fifths = [0, 1, 4, 5].map(|fifth| (full * fifth / 5) as u16);
            gray(Samples::U16(fifths.to_vec(), depth))
        };
        let score = |a, b| {
            pair(a, b, ColorSpace::SRGB)
                .unwrap()
                .score(Metric::Psnr)
                .unwrap()
        };
        let sixteen = || at(65_535, BitDepth::Sixteen);
        let twelve = || at(4095, BitDepth::Twelve);
        assert_eq!(score(eight(), eight()), f64::INFINITY);
        assert_eq!(score(eight(), sixteen()), f64::INFINITY);
        assert_eq!(score(sixteen(), eight()), f64::INFINITY);
        assert_eq!(score(twelve(), twelve()), f64::INFINITY);
        assert_eq!(score(eight(), twelve()), f64::INFINITY);
        assert_eq!(score(twelve(), sixteen()), f64::INFINITY);
        // One step of 4095 at 12 bits stays that when the other image has 16.
        let mut off = twelve();
        off.samples = Samples::U16(vec![1, 819, 3276, 4095], BitDepth::Twelve);
        let expected = 20.0 * 4095f64.log10() + 10.0 * 4f64.log10();
        assert!((score(off, sixteen()) - expected).abs() < 1e-5);
    }

    #[test]
    #[cfg(not(all(
        feature = "png",
        feature = "jpeg",
        feature = "pnm",
        feature = "tiff",
        feature = "exr",
        feature = "avif",
        feature = "jxl"
    )))]
    fn a_format_that_is_not_built_is_named() {
        for (built, start, feature) in [
            (cfg!(feature = "png"), &b"\x89PNG"[..], "`png`"),
            (cfg!(feature = "jpeg"), b"\xFF\xD8\xFF", "`jpeg`"),
            (cfg!(feature = "pnm"), b"P5", "`pnm`"),
            (cfg!(feature = "tiff"), b"II*\0", "`tiff`"),
            (cfg!(feature = "tiff"), b"MM\0*", "`tiff`"),
            (cfg!(feature = "tiff"), b"II+\0", "`tiff`"),
            (cfg!(feature = "tiff"), b"MM\0+", "`tiff`"),
            (cfg!(feature = "exr"), b"\x76\x2F\x31\x01", "`exr`"),
            (
                cfg!(feature = "avif"),
                b"\0\0\0\x10ftypavif\0\0\0\0",
                "`avif`",
            ),
            (cfg!(feature = "jxl"), b"\xFF\x0A", "`jxl`"),
            (cfg!(feature = "jxl"), b"\0\0\0\x0CJXL \r\n\x87\n", "`jxl`"),
        ] {
            let error = decode(start).unwrap_err().to_string();
            let named = error.contains("without") && error.contains(feature);
            assert_eq!(named, !built, "{error}");
        }
    }

    #[test]
    fn avif_files_are_known_by_any_of_their_brands() {
        assert!(is_avif(b"\0\0\0\x10ftypavif\0\0\0\0"));
        assert!(is_avif(b"\0\0\0\x18ftypmif1\0\0\0\0miafavif"));
        for other in [
            &b"\0\0\0\x14ftypheic\0\0\0\0mif1"[..],
            // The brand is in the box that follows.
            b"\0\0\0\x10ftypheic\0\0\0\0avif",
            b"\0\0\0\x04ftypavif",
            b"\0\0\0\x10ftyp",
            b"\0\0\0\x10moovavif",
            b"",
        ] {
            assert!(!is_avif(other), "{other:?}");
        }
    }

    /// Files with few samples or none that claim this size.
    fn claiming(width: u32, height: u32) -> Vec<(&'static str, Vec<u8>)> {
        vec![
            #[cfg(feature = "pnm")]
            ("PNM", format!("P5 {width} {height} 255\n\0").into_bytes()),
            #[cfg(feature = "png")]
            ("PNG", {
                let sides = [width, height].map(u32::to_be_bytes);
                let header = [sides.as_flattened(), &[8, 0, 0, 0, 0]].concat();
                let chunk = |kind: &[u8; 4], data: &[u8]| {
                    let body = [&kind[..], data].concat();
                    let length = (data.len() as u32).to_be_bytes();
                    [&length[..], &body, &crc(&body).to_be_bytes()].concat()
                };
                [
                    b"\x89PNG\r\n\x1a\n".to_vec(),
                    chunk(b"IHDR", &header),
                    // The start of compressed samples.
                    chunk(b"IDAT", b"\x78\x01"),
                    chunk(b"IEND", &[]),
                ]
                .concat()
            }),
            #[cfg(feature = "jpeg")]
            ("JPEG", {
                let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gray.jpg");
                let mut jpeg = std::fs::read(path).unwrap();
                // After the marker of the frame are its length and the depth of its samples.
                let frame = jpeg.windows(2).position(|w| w == b"\xFF\xC0").unwrap();
                let sides = [height, width].map(|side| (side as u16).to_be_bytes());
                jpeg[frame + 5..frame + 9].copy_from_slice(sides.as_flattened());
                jpeg
            }),
            #[cfg(feature = "tiff")]
            ("TIFF", tiff::tests::claiming(width, height)),
            #[cfg(feature = "exr")]
            ("EXR", exr::tests::claiming(width, height)),
            #[cfg(feature = "avif")]
            ("AVIF", avif::tests::claiming(width, height)),
            #[cfg(feature = "jxl")]
            ("JPEG XL", jxl::tests::claiming(width, height)),
        ]
    }

    #[test]
    fn sizes_have_the_same_limits_in_every_format() {
        for (width, height, fits) in [
            (32_768, 1, true),
            (1, 32_768, true),
            (32_769, 1, false),
            (1, 32_769, false),
            // 2^28, and one row more.
            (16_384, 16_384, true),
            (16_384, 16_385, false),
        ] {
            for (format, file) in claiming(width, height) {
                let error = match decode(&file) {
                    Ok(_) => String::new(),
                    Err(e) => format!("{e:#}").to_lowercase(),
                };
                // Its decoder counts the samples of each channel, of which this file has three.
                let fits = fits && !(format == "JPEG XL" && height == 16_384);
                let limited = error.contains("limit");
                assert_eq!(limited, !fits, "{format}, {width}x{height}: {error}");
            }
        }
    }

    /// 256 MB of samples, of which the files do not have any.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_claimed_size_takes_no_memory() {
        for (format, file) in claiming(16_000, 16_000) {
            // The decoder takes the size of the AV1 data for AVIF.
            assert_eq!(decode(&file).is_err(), format != "AVIF", "{format}");
        }
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let peak = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
        let peak = peak.unwrap().trim().trim_end_matches(" kB");
        assert!(peak.parse::<u32>().unwrap() < 200_000, "{peak} kB");
    }

    /// The fixtures of the formats that are built, with their names.
    fn fixtures() -> Vec<(String, Vec<u8>)> {
        const BUILT: [(&str, bool); 7] = [
            ("png", cfg!(feature = "png")),
            ("jpg", cfg!(feature = "jpeg")),
            ("ppm", cfg!(feature = "pnm")),
            ("tif", cfg!(feature = "tiff")),
            ("exr", cfg!(feature = "exr")),
            ("avif", cfg!(feature = "avif")),
            ("jxl", cfg!(feature = "jxl")),
        ];
        let mut files = Vec::new();
        for dir in ["tests/fixtures", "../../tests/fixtures/ssimulacra2"] {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                let extension = path.extension().unwrap_or_default();
                if BUILT
                    .iter()
                    .any(|&(name, built)| built && extension == name)
                {
                    let name = path.file_name().unwrap().display().to_string();
                    files.push((name, std::fs::read(&path).unwrap()));
                }
            }
        }
        files
    }

    #[test]
    fn cut_fixtures_are_errors() {
        for (name, file) in fixtures() {
            for step in 0..40 {
                let length = file.len() * step / 40;
                assert!(decode(&file[..length]).is_err(), "{name}: {length}");
            }
            assert!(decode(&file[..file.len() - 1]).is_err(), "{name}");
        }
    }

    /// Only some formats have checksums, so other damage may go unnoticed. It must not panic.
    #[test]
    fn damaged_fixtures_do_not_panic() {
        for (name, file) in fixtures() {
            for step in 0..60 {
                let mut file = file.clone();
                // More of the start, where the headers are.
                let at = file.len() * step * step / 3600;
                file[at] ^= 1 << (step % 8);
                let image = decode(&file);
                if name.ends_with(".png") {
                    let noticed = match image {
                        Err(_) => true,
                        Ok(image) => matches!(image.color, Declared::Unusable(_)),
                    };
                    assert!(noticed, "{name}: {at}");
                }
            }
        }
    }

    #[test]
    fn libjxl_metrics_scale_each_depth_by_itself() {
        // The first sample per depth that the rounded quotient gets wrong, from libjxl.
        for (samples, bits) in [
            (Samples::U8(vec![3, 255]), 0x3c40_c0c2),
            (Samples::U16(vec![17, 1023], BitDepth::Ten), 0x3c88_2208),
            (Samples::U16(vec![3, 4095], BitDepth::Twelve), 0x3a40_0c02),
            (
                Samples::U16(vec![257, 65_535], BitDepth::Sixteen),
                0x3b80_8080,
            ),
        ] {
            let scaled = samples.scaled_as_libjxl();
            assert_eq!(scaled, [f32::from_bits(bits), 1.0], "{samples:?}");
            assert_ne!(scaled, samples.to_f32(), "{samples:?}");
        }

        // A dark ramp, and one that is a little brighter, as GrayAlpha.
        const SIDE: u32 = 32;
        let at = |depth: BitDepth, step: u32| {
            let full = depth.max_value() as u32;
            let samples = (0..SIDE * SIDE).flat_map(|i| {
                let value = (i % SIDE + i / SIDE) * step;
                [value, 255 - i % 7].map(|v| (v * full / 255) as u16)
            });
            match depth {
                BitDepth::Eight => Samples::U8(samples.map(|v| v as u8).collect()),
                _ => Samples::U16(samples.collect(), depth),
            }
        };
        let image = |samples| Decoded {
            width: SIDE,
            height: SIDE,
            channels: Channels::GrayAlpha,
            ..gray(samples)
        };
        let score = |a, b, metric| {
            let pair = pair(image(a), image(b), ColorSpace::SRGB).unwrap();
            pair.score(metric).unwrap()
        };
        let eight = BitDepth::Eight;
        for (a, b) in [
            (eight, BitDepth::Ten),
            (BitDepth::Twelve, eight),
            (eight, BitDepth::Sixteen),
            (BitDepth::Sixteen, eight),
            (BitDepth::Ten, BitDepth::Sixteen),
        ] {
            for metric in [Metric::Ssimulacra2, Metric::Butteraugli] {
                // `iqa` takes `f32` samples as they are.
                let [r, d] =
                    [at(a, 2), at(b, 3)].map(|samples| Samples::F32(samples.scaled_as_libjxl()));
                let expected = score(r, d, metric);
                assert_eq!(score(at(a, 2), at(b, 3), metric), expected, "{a:?} {b:?}");
                let [r, d] = [at(a, 2), at(b, 3)].map(|samples| Samples::F32(samples.to_f32()));
                assert_ne!(score(r, d, metric), expected, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn sizes_must_match() {
        let mut other = gray(Samples::U8(vec![0; 4]));
        (other.width, other.height) = (2, 2);
        let result = pair(gray(Samples::U8(vec![0; 4])), other, ColorSpace::SRGB);
        let error = result.err().unwrap().to_string();
        assert_eq!(error, "the images differ in size: 4x1 and 2x2");
    }

    /// Only EXR files leave open what full scale is.
    #[test]
    fn an_open_full_scale_needs_a_luminance_for_butteraugli() {
        let image = |full_scale| {
            let mut image = gray(Samples::F32(vec![0.5; 64]));
            (image.width, image.height, image.full_scale) = (8, 8, full_scale);
            image
        };
        let linear = ColorSpace::new(iqa::Primaries::BT709, iqa::TransferFunction::Linear).unwrap();
        let stated = linear.with_peak_luminance(100.0).unwrap();
        let score = |a, b, color, metric| {
            let pair = pair(image(a), image(b), color).unwrap();
            pair.score(metric).map_err(|e| e.to_string())
        };
        let (peak, open) = (FullScale::Peak, FullScale::Open(Some(100.0)));
        assert!(score(peak, peak, linear, Metric::Butteraugli).is_ok());
        for (a, b) in [(open, open), (peak, open), (open, peak)] {
            let error = score(a, b, linear, Metric::Butteraugli).unwrap_err();
            assert!(error.contains("--peak-luminance"), "{error}");
            assert!(score(a, b, linear, Metric::Psnr).is_ok());
            assert!(score(a, b, stated, Metric::Butteraugli).is_ok());
            assert!(score(a, b, ColorSpace::BT2100_PQ, Metric::Butteraugli).is_ok());
        }
    }
}

#[cfg(all(test, feature = "png", feature = "jpeg"))]
mod orientation_tests {
    use image::metadata::Orientation;
    use image::{DynamicImage, ImageFormat, RgbImage};

    use super::*;

    /// Exif data with only an orientation, as in an `APP1` segment after its identifier.
    fn exif(orientation: u8) -> Vec<u8> {
        let mut tiff = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        tiff.extend([orientation, 0, 0, 0, 0, 0, 0, 0]);
        tiff
    }

    /// 3x2 blocks of 16 pixels, no two alike, which JPEG keeps nearly as they are.
    fn picture() -> RgbImage {
        RgbImage::from_fn(48, 32, |x, y| {
            let (x, y) = ((x / 16) as u8, (y / 16) as u8);
            [40 + 80 * x, 60 + 120 * y, 200 - 60 * x].into()
        })
    }

    fn encoded(format: ImageFormat) -> Vec<u8> {
        let mut file = std::io::Cursor::new(Vec::new());
        picture().write_to(&mut file, format).unwrap();
        file.into_inner()
    }

    /// The `image` crate turns images on its own.
    fn expected(stored: Decoded, orientation: u8) -> (u32, u32, Vec<u8>) {
        let Samples::U8(samples) = stored.samples else {
            panic!("8-bit samples");
        };
        let image = RgbImage::from_raw(stored.width, stored.height, samples).unwrap();
        let mut image = DynamicImage::from(image);
        image.apply_orientation(Orientation::from_exif(orientation).unwrap());
        (image.width(), image.height(), image.into_bytes())
    }

    /// Checks that `tagged` makes files that are shown as they should be.
    fn check(plain: &[u8], tagged: impl Fn(u8) -> Vec<u8>) {
        for orientation in 1..=8 {
            let image = decode(&tagged(orientation)).unwrap();
            assert_eq!(image.left_out.is_some(), orientation != 1, "{orientation}");
            let Samples::U8(samples) = image.samples else {
                panic!("8-bit samples");
            };
            let expected = expected(decode(plain).unwrap(), orientation);
            assert!(
                (image.width, image.height, samples) == expected,
                "{orientation}"
            );
        }
        // Neither is an orientation.
        for unknown in [0, 9] {
            let image = decode(&tagged(unknown)).unwrap();
            assert_eq!((image.width, image.left_out), (48, None), "{unknown}");
        }
    }

    #[test]
    fn jpeg_files_are_turned() {
        let plain = encoded(ImageFormat::Jpeg);
        check(&plain, |orientation| {
            let body = [b"Exif\0\0", &exif(orientation)[..]].concat();
            let length = (body.len() as u16 + 2).to_be_bytes();
            [&plain[..2], b"\xFF\xE1", &length, &body, &plain[2..]].concat()
        });
    }

    #[test]
    fn png_files_are_turned_wherever_the_tag_is() {
        let plain = encoded(ImageFormat::Png);
        let end = plain.len() - 12;
        // After the signature and `IHDR`, or before `IEND`.
        for at in [33, end] {
            check(&plain, |orientation| {
                let body = [b"eXIf", &exif(orientation)[..]].concat();
                let length = (body.len() as u32 - 4).to_be_bytes();
                let sum = crc(&body).to_be_bytes();
                [&plain[..at], &length, &body, &sum, &plain[at..]].concat()
            });
        }
    }

    #[test]
    #[cfg(feature = "tiff")]
    fn tiff_files_are_turned() {
        let tagged = |orientation| super::tiff::tests::oriented(48, 32, &picture(), orientation);
        check(&tagged(1), tagged);
    }

    #[test]
    fn other_samples_are_turned_too() {
        let image = |samples| Decoded {
            width: 2,
            height: 1,
            channels: Channels::GrayAlpha,
            samples,
            color: Declared::Nothing,
            full_scale: FullScale::Peak,
            left_out: Some("has more".into()),
        };
        let turned = image(Samples::U16(vec![1, 2, 3, 4], BitDepth::Ten)).turned(6);
        assert_eq!((turned.width, turned.height), (1, 2));
        assert_eq!(
            turned.samples,
            Samples::U16(vec![1, 2, 3, 4], BitDepth::Ten)
        );
        let turned = image(Samples::F32(vec![1.0, 2.0, 3.0, 4.0])).turned(3);
        assert_eq!(turned.samples, Samples::F32(vec![3.0, 4.0, 1.0, 2.0]));
        let note = "is turned as its orientation tag says; it has more";
        assert_eq!(turned.left_out.as_deref(), Some(note));
    }
}
