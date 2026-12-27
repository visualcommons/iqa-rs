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
use iqa::{
    BitDepth, Channels, ColorSpace, Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32,
    Image, PixelFormat, Rgb8, Rgb16, RgbF32, Rgba8, Rgba16, RgbaF32,
};

use crate::Metric;

/// What a file says about its color.
#[derive(Debug, PartialEq)]
#[cfg_attr(
    not(any(
        feature = "png",
        feature = "jpeg",
        feature = "tiff",
        feature = "exr",
        feature = "avif",
        feature = "jxl"
    )),
    allow(dead_code, reason = "PNM files cannot declare a color")
)]
pub enum Declared {
    /// Nothing.
    Nothing,
    /// This color.
    Color(ColorSpace),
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
    fn turned(mut self, orientation: u8) -> Self {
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

/// A zeroed buffer, or an error where the memory for it is not available.
///
/// Its length is only what the header claims. The system provides zeroed memory when
/// it is written to, so a file that ends early costs no more than what it holds.
#[cfg(any(feature = "png", feature = "jpeg", feature = "pnm", feature = "exr"))]
fn buffer<T: Clone + Default>(len: Option<usize>) -> Result<Vec<T>> {
    // `vec!` asks for zeroed memory but aborts where there is none, so this asks first.
    Ok(vec![T::default(); check_memory::<T>(len)?])
}

/// Returns `len`, or an error where the memory for that many samples is not available.
#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "exr",
    feature = "avif",
    feature = "jxl"
))]
fn check_memory<T>(len: Option<usize>) -> Result<usize> {
    let len = len.context("the image is too large for this platform")?;
    let mut probe = Vec::<T>::new();
    probe
        .try_reserve_exact(len)
        .with_context(|| format!("not enough memory for {len} samples"))?;
    // Keeps the compiler from leaving out an allocation that nothing uses.
    drop(std::hint::black_box(probe));
    Ok(len)
}

/// `value · to / from`, rounded. `value` is at most `from`.
#[cfg(any(feature = "pnm", feature = "avif", feature = "jxl"))]
fn rescale(value: u32, from: u32, to: u32) -> u16 {
    ((value * to + from / 2) / from) as u16
}

#[cfg(feature = "png")]
mod png {
    use std::io::Cursor;

    use anyhow::{Context, Result, anyhow};
    use image::metadata::Orientation;
    use iqa::{BitDepth, Channels, ColorSpace, TransferFunction};
    use png::{ColorType, Decoder, Info, Limits, Transformations};

    use super::{Declared, Decoded, FullScale, Samples, buffer, gain_map_note};
    use crate::icc::{exponent, from_cicp, from_icc, nearest_primaries};

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        // Bounds one row and the metadata, such as a compressed ICC profile. The
        // samples are not counted.
        let limits = Limits { bytes: 1 << 30 };
        let mut decoder = Decoder::new_with_limits(Cursor::new(bytes), limits);
        // Palettes and depths below 8 become 8-bit samples, which is exact, and a
        // transparent color becomes an alpha channel.
        decoder.set_transformations(Transformations::EXPAND);
        let mut reader = decoder.read_info()?;
        let mut samples = buffer(reader.output_buffer_size())?;
        let frame = reader.next_frame(&mut samples)?;

        let channels = match frame.color_type {
            ColorType::Grayscale => Channels::Gray,
            ColorType::GrayscaleAlpha => Channels::GrayAlpha,
            ColorType::Rgb | ColorType::Indexed => Channels::Rgb,
            ColorType::Rgba => Channels::Rgba,
        };
        let samples = if frame.bit_depth == png::BitDepth::Sixteen {
            let (pairs, _) = samples.as_chunks::<2>();
            let samples = pairs.iter().map(|&pair| u16::from_be_bytes(pair));
            Samples::U16(samples.collect(), BitDepth::Sixteen)
        } else {
            Samples::U8(samples)
        };
        let chunks = chunks(bytes);
        // The tag may follow the samples. They are complete, so what is damaged here is not needed.
        let _ = reader.finish();
        let exif = reader.info().exif_metadata.as_deref();
        let orientation = exif.and_then(Orientation::from_exif_chunk);
        let decoded = Decoded {
            width: frame.width,
            height: frame.height,
            channels,
            samples,
            color: color(reader.info(), &chunks),
            // As written by Skia.
            left_out: gain_map_note(chunks.contains(b"gmAP")),
            full_scale: FullScale::Peak,
        };
        Ok(decoded.turned(orientation.map_or(1, Orientation::to_exif)))
    }

    /// The types of all chunks. The decoder skips a damaged color chunk without an
    /// error, and this is how that is noticed.
    fn chunks(bytes: &[u8]) -> Vec<[u8; 4]> {
        let mut types = Vec::new();
        let mut rest = bytes.get(8..).unwrap_or_default();
        while let Some(([l0, l1, l2, l3, kind @ ..], _)) = rest.split_first_chunk::<8>() {
            types.push(*kind);
            let length = u32::from_be_bytes([*l0, *l1, *l2, *l3]) as usize;
            // Length, type, and checksum are four bytes each.
            rest = rest.get(length.saturating_add(12)..).unwrap_or_default();
        }
        types
    }

    /// The color the chunks declare, in the precedence of the PNG specification
    /// (third edition, 4.3).
    fn color(info: &Info, chunks: &[[u8; 4]]) -> Declared {
        let damaged =
            |kind: &str| Declared::Unusable(format!("its {kind} chunk is damaged or misplaced"));
        if let Some(cicp) = &info.coding_independent_code_points {
            return from_cicp(
                cicp.color_primaries,
                cicp.transfer_function,
                cicp.matrix_coefficients,
                cicp.is_video_full_range_image,
            )
            .into();
        }
        if chunks.contains(b"cICP") {
            return damaged("cICP");
        }
        if let Some(icc) = &info.icc_profile {
            let gray = matches!(
                info.color_type,
                ColorType::Grayscale | ColorType::GrayscaleAlpha
            );
            return from_icc(icc, gray).into();
        }
        if chunks.contains(b"iCCP") {
            return damaged("iCCP");
        }
        // Its content is only a rendering intent, which does not matter here.
        if chunks.contains(b"sRGB") {
            return Declared::Color(ColorSpace::SRGB);
        }
        if info.gama_chunk.is_none() && chunks.contains(b"gAMA") {
            return damaged("gAMA");
        }
        if info.chrm_chunk.is_none() && chunks.contains(b"cHRM") {
            return damaged("cHRM");
        }
        if info.gama_chunk.is_none() && info.chrm_chunk.is_none() {
            return Declared::Nothing;
        }
        gama_chrm(info).into()
    }

    /// The color of the `gAMA` and `cHRM` chunks. Where one is missing, its half is
    /// that of sRGB, as in libjxl.
    fn gama_chrm(info: &Info) -> Result<ColorSpace> {
        let transfer = match info.gama_chunk.map(|gamma| gamma.into_scaled()) {
            None => TransferFunction::Srgb,
            Some(100_000) => TransferFunction::Linear,
            Some(encoding) => TransferFunction::Gamma(exponent(encoding.into(), 1e5)),
        };
        let primaries = match &info.chrm_chunk {
            None => ColorSpace::SRGB.primaries(),
            Some(c) => {
                let xy = |(x, y): (png::ScaledFloat, png::ScaledFloat)| {
                    (
                        f64::from(x.into_scaled()) / 1e5,
                        f64::from(y.into_scaled()) / 1e5,
                    )
                };
                nearest_primaries(xy(c.red), xy(c.green), xy(c.blue), xy(c.white))
                    .context("its cHRM chunk is invalid")?
            }
        };
        ColorSpace::new(primaries, transfer).map_err(|e| anyhow!("its gAMA chunk is invalid: {e}"))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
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
    use std::io::Cursor;

    use anyhow::{Result, bail};
    use image::codecs::jpeg::JpegDecoder;
    use image::{ColorType, ImageDecoder};
    use iqa::Channels;

    use super::{Declared, Decoded, FullScale, Samples, buffer, gain_map_note};
    use crate::icc::from_icc;

    /// Strings that only files with a gain map contain: the XMP namespace of Ultra
    /// HDR, the identifier of ISO 21496-1, and Apple's name for the extra image.
    const GAIN_MAP: [&[u8]; 3] = [
        b"http://ns.adobe.com/hdr-gain-map/1.0/",
        b"urn:iso:std:iso:ts:21496:-1",
        b"urn:com:apple:photo:2020:aux:hdrgainmap",
    ];

    /// The coded units of a JPEG file cover at most 32x32 pixels, with sampling factors
    /// of up to 4, and take at least one bit each.
    const MOST_PIXELS_PER_BYTE: u64 = 32 * 32 * 8;

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        let header = Header::read(bytes);
        if header.components == Some(4) {
            bail!("CMYK JPEG files are not supported");
        }
        let mut decoder = JpegDecoder::new(Cursor::new(bytes))?;
        if header.components.is_none() {
            bail!("the JPEG file has no frame header that can be read");
        }
        let (width, height) = decoder.dimensions();
        // The decoder fills in what is missing at the end, so it would write all of a
        // size that only the header claims.
        if u64::from(width) * u64::from(height) > bytes.len() as u64 * MOST_PIXELS_PER_BYTE {
            bail!("the file is too short for the {width}x{height} pixels it claims");
        }
        let channels = match decoder.color_type() {
            ColorType::L8 => Channels::Gray,
            ColorType::Rgb8 => Channels::Rgb,
            other => bail!("JPEG files with {other:?} samples are not supported"),
        };
        let color = match decoder.icc_profile()? {
            Some(icc) => from_icc(&icc, channels == Channels::Gray).into(),
            None if header.icc => Declared::Unusable("its ICC profile is incomplete".into()),
            None => Declared::Nothing,
        };
        let orientation = decoder.orientation()?.to_exif();
        let mut samples = buffer(decoder.total_bytes().try_into().ok())?;
        decoder.read_image(&mut samples)?;
        let decoded = Decoded {
            width,
            height,
            channels,
            samples: Samples::U8(samples),
            color,
            left_out: gain_map_note(
                GAIN_MAP
                    .iter()
                    .any(|name| bytes.windows(name.len()).any(|window| window == *name)),
            ),
            full_scale: FullScale::Peak,
        };
        Ok(decoded.turned(orientation))
    }

    /// What the segments before the first scan say that the decoder does not pass on.
    #[derive(Debug, Default, PartialEq)]
    struct Header {
        components: Option<u8>,
        /// Whether there is an ICC profile, complete or not.
        icc: bool,
    }

    impl Header {
        fn read(bytes: &[u8]) -> Self {
            const START_OF_SCAN: u8 = 0xDA;
            let mut header = Self::default();
            // Skips the start-of-image marker.
            let mut rest = bytes.get(2..).unwrap_or_default();
            // Like the decoder, this skips fill bytes and anything else between segments.
            while let Some(at) = rest
                .windows(2)
                .position(|pair| pair[0] == 0xFF && !matches!(pair[1], 0 | 0xFF))
            {
                let (marker, tail) = (rest[at + 1], &rest[at + 2..]);
                let [high, low, ..] = tail else { break };
                let length = usize::from(u16::from_be_bytes([*high, *low]));
                let Some(body) = tail.get(2..length) else {
                    break;
                };
                match marker {
                    // DHT, JPG, and DAC share the range of the frame headers.
                    0xC4 | 0xC8 | 0xCC => {}
                    0xC0..=0xCF => header.components = body.get(5).copied(),
                    0xE2 if body.starts_with(b"ICC_PROFILE\0") => header.icc = true,
                    START_OF_SCAN => break,
                    _ => {}
                }
                rest = &tail[length..];
            }
            header
        }
    }

    #[cfg(test)]
    mod tests {
        use super::Header;

        #[test]
        fn header_reads_segments_up_to_the_first_scan() {
            let icc = b"\xFF\xD8\xFF\xE2\x00\x10ICC_PROFILE\0\x01\x02";
            let table = b"\xFF\xC4\x00\x09\x01\x02\x03\x04\x05\x06\x07";
            let frame = b"\xFF\xFF\xC2\x00\x08\x08\x00\x01\x00\x01\x04";
            let scan = b"\xFF\xDA\x00\x02\xFF\xC0\x00\x08\x08\x00\x01\x00\x01\x03";
            let file = [&icc[..], table, frame, scan].concat();
            let expected = Header {
                components: Some(4),
                icc: true,
            };
            assert_eq!(Header::read(&file), expected);
            let file = [&icc[..2], table, scan].concat();
            assert_eq!(Header::read(&file), Header::default());
        }

        #[test]
        fn header_skips_what_is_between_segments() {
            for stray in [&b"\0\0"[..], b"\xFF\0", b"\x12\xFF\0\xFF\xFF"] {
                let segment = b"\xFF\xE1\0\x04\xFF\xC0";
                let frame = b"\xFF\xC0\x00\x08\x08\x00\x01\x00\x01\x04";
                let file = [b"\xFF\xD8", stray, segment, stray, frame].concat();
                assert_eq!(Header::read(&file).components, Some(4), "{stray:?}");
            }
        }

        /// The decoder would fill all of the 12 GB with gray.
        #[test]
        fn a_size_that_the_file_cannot_hold_is_refused() {
            let mut file = include_bytes!("../tests/fixtures/p3_ref.jpg").to_vec();
            let frame = file
                .windows(4)
                .position(|w| w == b"\xFF\xC0\0\x11")
                .unwrap();
            file[frame + 5..frame + 9].fill(0xFF);
            let error = super::decode(&file).unwrap_err().to_string();
            assert!(error.contains("too short for the 65535x65535"), "{error}");
        }

        #[test]
        fn header_stops_at_damage() {
            for file in [
                &b""[..],
                b"\xFF\xD8",
                b"\xFF\xD8\xFF\xE2",
                b"\xFF\xD8\xFF\xE2\x00\x00ICC_PROFILE\0",
                b"\xFF\xD8\xFF\xE2\xFF\xFFICC_PROFILE\0",
            ] {
                assert_eq!(Header::read(file), Header::default(), "{file:?}");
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

    use super::{Declared, Decoded, FullScale, Samples, buffer, rescale};

    pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
        let decoder = PnmDecoder::new(Cursor::new(bytes))?;
        let (width, height) = decoder.dimensions();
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
        let mut samples = buffer(decoder.total_bytes().try_into().ok())?;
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
            let mut file = format!("P5 {} 1 {maximum}\n", values.len()).into_bytes();
            for value in values {
                let bytes = value.to_be_bytes();
                file.extend(if maximum > 255 {
                    &bytes[..]
                } else {
                    &bytes[1..]
                });
            }
            decode(&file).unwrap().samples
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

    /// Files of a few bytes that claim 400 MB of samples.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_claimed_size_takes_no_memory() {
        let files: &[Vec<u8>] = &[
            #[cfg(feature = "pnm")]
            b"P5 20000 20000 255\n\0".to_vec(),
            #[cfg(feature = "png")]
            {
                let mut png = Vec::new();
                let mut encoder = ::png::Encoder::new(&mut png, 20_000, 20_000);
                encoder.set_depth(::png::BitDepth::Eight);
                drop(encoder.write_header().unwrap());
                // Replaces the chunks after the header with the start of one with samples.
                png.truncate(33);
                png.extend(b"\0\x01\0\0IDAT\x78\x01");
                png
            },
            #[cfg(feature = "tiff")]
            tiff::tests::claiming(20_000),
            #[cfg(feature = "exr")]
            exr::tests::claiming(20_000),
            #[cfg(feature = "jxl")]
            jxl::tests::claiming(20_000),
        ];
        for file in files {
            // The error is that of the end of the file, and not of missing memory.
            let error = format!("{:#}", decode(file).unwrap_err());
            assert!(!error.contains("memory"), "{error}");
        }
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let peak = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
        let peak = peak.unwrap().trim().trim_end_matches(" kB");
        assert!(peak.parse::<u32>().unwrap() < 200_000, "{peak} kB");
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

    /// The checksum of PNG chunks (PNG, annex D).
    fn crc(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(u32::MAX, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |crc, _| {
                (crc >> 1) ^ (0xEDB8_8320 * (crc & 1))
            })
        })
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
