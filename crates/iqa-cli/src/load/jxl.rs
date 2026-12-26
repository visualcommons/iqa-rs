//! JPEG XL files with one image of up to 16 bits.

use ::jxl::api::{
    ExtraChannel, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlDecoderOptions,
    JxlTransferFunction,
};
use anyhow::{Context, Result, bail};
use gamut_core::{
    DecodeImage, DecodeLimits, Gray8, Gray16, GrayAlpha8, GrayAlpha16, Pixel, Rgb8, Rgb16, Rgba8,
    Rgba16,
};
use gamut_jxl::JxlDecoder;
use iqa::{BitDepth, Channels, ColorSpace, Primaries, TransferFunction};

use super::{Declared, Decoded, FullScale, Samples, check_memory, gain_map_note};
use crate::icc::{exponent, from_icc, nearest_primaries};

/// How a file starts that has boxes around the image data.
pub(super) const CONTAINER: [u8; 12] = *b"\0\0\0\x0CJXL \r\n\x87\n";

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
    if !info.uses_original_profile
        && !profile.can_output_to()
        && color != Declared::Color(ColorSpace::SRGB)
    {
        // The decoder would convert them to sRGB and clip what is outside of it.
        bail!(
            "lossy JPEG XL files with this kind of color profile are not supported; decode the \
             file to PNG first"
        );
    }

    let mut left_out = Vec::from_iter(gain_map_note(boxes(bytes).contains(b"jhgm")));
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
    let depth = match bits {
        // The full scale of these divides 255.
        1 | 2 | 4 | 8 => BitDepth::Eight,
        10 => BitDepth::Ten,
        12 => BitDepth::Twelve,
        // For those between, that of 16 bits is the closest.
        _ => BitDepth::Sixteen,
    };
    let decoder = JxlDecoder::new()
        .with_limits(limits)
        .with_codestream_bit_depth(matches!(bits, 10 | 12));
    let (width, height) = info.size;
    // The decoder allocates its output, and would abort where there is no memory for it.
    let len = width.checked_mul(height);
    let len = len.and_then(|pixels| pixels.checked_mul(channels.count()));
    let samples = if depth == BitDepth::Eight {
        check_memory::<u8>(len)?;
        Samples::U8(samples::<Gray8, GrayAlpha8, Rgb8, Rgba8>(
            &decoder, bytes, channels,
        )?)
    } else {
        check_memory::<u16>(len)?;
        let samples = samples::<Gray16, GrayAlpha16, Rgb16, Rgba16>(&decoder, bytes, channels)?;
        Samples::U16(samples, depth)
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

/// The types of all boxes. Of a compressed box, that of its content.
fn boxes(bytes: &[u8]) -> Vec<[u8; 4]> {
    let mut types = Vec::new();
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
        types.push(match body.first_chunk() {
            Some(inner) if kind == b"brob" => *inner,
            _ => *kind,
        });
        // A length that does not cover the header is an error, and would not end this loop.
        rest = rest.get(length.max(8)..).unwrap_or_default();
    }
    types
}
