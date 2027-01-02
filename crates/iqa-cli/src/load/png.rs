//! PNG files.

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
