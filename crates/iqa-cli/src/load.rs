//! Reads image files with their bit depth, channels, and declared color.

#[cfg(feature = "avif")]
mod avif;
#[cfg(feature = "exr")]
mod exr;
#[cfg(feature = "jpeg")]
mod jpeg;
#[cfg(feature = "jxl")]
mod jxl;
#[cfg(feature = "png")]
mod png;
#[cfg(feature = "pnm")]
mod pnm;
#[cfg(feature = "tiff")]
mod tiff;

use std::path::Path;

use anyhow::{Context, Result, bail};
#[cfg(any(feature = "png", feature = "tiff", feature = "jxl"))]
use gamut_core::{self as pixel, DecodeImage};
use iqa::{BitDepth, Channels, ColorSpace};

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
    fn sizes_have_limits_in_every_format() {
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
