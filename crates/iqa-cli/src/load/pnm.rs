//! PNM files, which cannot declare a color.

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
            Samples::U16(samples, depth) => Samples::U16(samples[..values.len()].to_vec(), depth),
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
