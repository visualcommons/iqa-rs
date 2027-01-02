//! JPEG files.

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
