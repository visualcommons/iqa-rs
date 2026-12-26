//! OpenEXR files with half or full floating-point samples, which are linear light.

use std::collections::HashSet;
use std::io::Cursor;

use anyhow::{Context, Result, bail};
use exr::block::{self, UncompressedBlock};
use exr::math::Vec2;
use exr::meta::attribute::{ChannelList, Chromaticities, SampleType};
use exr::prelude::f16;
use iqa::{Channels, ColorSpace, Primaries, TransferFunction};

use super::{Decoded, FullScale, Samples, buffer};
use crate::icc::nearest_primaries;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    // The leniency is about attributes, such as a missing name of a part.
    let reader = block::read(Cursor::new(bytes), false)?;
    let meta = reader.meta_data().clone();
    let header = &meta.headers[0];
    if header.deep {
        bail!("deep EXR files are not supported");
    }
    let (channels, slots) = channels(&header.channels)?;

    // The image is the display window. The samples cover the data window, which may be
    // smaller or reach outside. What they do not cover is black, and transparent if there
    // is alpha.
    let window = header.shared_attributes.display_window;
    let (Ok(width), Ok(height)) = (
        u32::try_from(window.size.width()),
        u32::try_from(window.size.height()),
    ) else {
        bail!("the EXR file is too large");
    };
    let count = channels.count();
    let len = window.size.width().checked_mul(window.size.height());
    let mut samples = buffer::<f32>(len.and_then(|len| len.checked_mul(count)))?;
    let data = header.own_attributes.layer_position;
    let left = i64::from(data.x()) - i64::from(window.position.x());
    let top = i64::from(data.y()) - i64::from(window.position.y());

    // Only the first part, and of that the full resolution.
    let wanted = |layer: usize, level: Vec2<usize>| layer == 0 && level == Vec2(0, 0);
    let chunks = reader.filter_chunks(false, |_, _, block| wanted(block.layer, block.level))?;
    let (mut seen, mut pixels) = (HashSet::new(), 0);
    for chunk in chunks {
        let block = UncompressedBlock::decompress_chunk(chunk?, &meta, false)?;
        let index = block.index;
        if !wanted(index.layer, index.level) || !seen.insert(index.pixel_position) {
            bail!("the offset table of the EXR file is damaged");
        }
        pixels += index.pixel_size.area();
        for line in block.lines(&header.channels) {
            let at = line.location;
            let Some(slot) = slots[at.channel] else {
                continue;
            };
            let y = top + at.position.y() as i64;
            let Some(y) = usize::try_from(y)
                .ok()
                .filter(|&y| y < window.size.height())
            else {
                continue;
            };
            let row =
                &mut samples[y * window.size.width() * count..][..window.size.width() * count];
            // The column of the first sample, and the channel within a pixel.
            let x = left + at.position.x() as i64;
            let mut put = |i: usize, value: f32| {
                if let Some(pixel) = usize::try_from(x + i as i64)
                    .ok()
                    .and_then(|x| row.get_mut(x * count..))
                    .and_then(|rest| rest.get_mut(slot))
                {
                    *pixel = value;
                }
            };
            if header.channels.list[at.channel].sample_type == SampleType::F16 {
                for (i, value) in line.read_samples::<f16>().enumerate() {
                    put(i, value?.to_f32());
                }
            } else {
                for (i, value) in line.read_samples::<f32>().enumerate() {
                    put(i, value?);
                }
            }
        }
    }
    if pixels != header.layer_size.area() {
        bail!("the EXR file does not have all of its samples");
    }
    if channels.has_alpha() {
        divide_by_alpha(&mut samples, count)?;
    }

    let parts = meta.headers.len();
    Ok(Decoded {
        width,
        height,
        channels,
        samples: Samples::F32(samples),
        color: color(header.shared_attributes.chromaticities).into(),
        full_scale: FullScale::Open(header.own_attributes.white_luminance),
        left_out: (parts > 1).then(|| format!("has {parts} parts; only the first is scored")),
    })
}

/// The channels of the image, and for each channel of the file its place in a pixel, if
/// it has one.
fn channels(file: &ChannelList) -> Result<(Channels, Vec<Option<usize>>)> {
    let find = |name: &str| file.list.iter().position(|channel| channel.name.eq(name));
    let (rgb, luma, alpha) = (["R", "G", "B"].map(find), find("Y"), find("A"));
    let (mut places, channels) = match (rgb, luma) {
        ([Some(r), Some(g), Some(b)], _) => (vec![r, g, b], [Channels::Rgb, Channels::Rgba]),
        ([None, None, None], Some(y)) if find("RY").is_none() && find("BY").is_none() => {
            (vec![y], [Channels::Gray, Channels::GrayAlpha])
        }
        _ => {
            let names: Vec<_> = file.list.iter().map(|c| c.name.to_string()).collect();
            bail!(
                "the EXR file has neither R, G, and B nor only Y, but these channels: {}",
                names.join(", ")
            );
        }
    };
    places.extend(alpha);
    // Subsampling of any channel changes where the others are stored.
    if file
        .list
        .iter()
        .any(|channel| channel.sampling != Vec2(1, 1))
    {
        bail!("EXR files with subsampled channels are not supported");
    }
    if places
        .iter()
        .any(|&i| file.list[i].sample_type == SampleType::U32)
    {
        bail!("EXR files with integer samples are not supported");
    }
    let mut slots = vec![None; file.list.len()];
    for (place, &i) in places.iter().enumerate() {
        slots[i] = Some(place);
    }
    Ok((channels[usize::from(alpha.is_some())], slots))
}

/// EXR files store color multiplied by alpha, and `iqa` takes it without.
fn divide_by_alpha(samples: &mut [f32], count: usize) -> Result<()> {
    for pixel in samples.chunks_exact_mut(count) {
        let (alpha, colors) = pixel.split_last_mut().expect("a pixel has channels");
        if *alpha == 0.0 {
            if colors.iter().any(|&color| color != 0.0) {
                bail!(
                    "the EXR file has pixels that give light although they are fully \
                     transparent, which cannot be expressed as color and alpha"
                );
            }
        } else if *alpha != 1.0 {
            colors.iter_mut().for_each(|color| *color /= *alpha);
        }
    }
    Ok(())
}

/// Linear light in the primaries of the file. Without any, they are those of BT.709, as
/// the format defines.
fn color(chromaticities: Option<Chromaticities>) -> Result<ColorSpace> {
    // The shortest number that reads as the same `f32`: 0.7347, and not 0.73470002.
    let exact = |v: f32| v.to_string().parse().unwrap_or(f64::from(v));
    let xy = |v: Vec2<f32>| (exact(v.x()), exact(v.y()));
    let primaries = match chromaticities {
        None => Primaries::BT709,
        Some(c) => nearest_primaries(xy(c.red), xy(c.green), xy(c.blue), xy(c.white))
            .context("its chromaticities are invalid")?,
    };
    Ok(ColorSpace::new(primaries, TransferFunction::Linear)?)
}

#[cfg(test)]
mod tests {
    use exr::image::write::WritableImage;
    use exr::image::{AnyChannel, AnyChannels, Encoding, FlatImage, FlatSamples, Image, Layer};
    use exr::meta::attribute::{ChannelDescription, IntegerBounds};
    use exr::meta::header::{ImageAttributes, LayerAttributes};

    use super::super::Declared;
    use super::*;

    type Channel = AnyChannel<FlatSamples>;

    fn half(name: &str, samples: &[f32]) -> Channel {
        let samples = samples.iter().map(|&v| f16::from_f32(v)).collect();
        AnyChannel::new(name, FlatSamples::F16(samples))
    }

    fn full(name: &str, samples: &[f32]) -> Channel {
        AnyChannel::new(name, FlatSamples::F32(samples.to_vec()))
    }

    /// An image of `width` columns with one part for each list of channels.
    fn image(width: usize, parts: Vec<Vec<Channel>>) -> FlatImage {
        let height = |channels: &[Channel]| channels[0].sample_data.len() / width;
        let bounds = IntegerBounds::from_dimensions((width, height(&parts[0])));
        let parts = parts.into_iter().enumerate().map(|(i, channels)| {
            Layer::new(
                (width, height(&channels)),
                LayerAttributes::named(format!("part {i}").as_str()),
                Encoding::UNCOMPRESSED,
                AnyChannels::sort(channels.into()),
            )
        });
        let parts: Vec<_> = parts.collect();
        Image::from_layers(ImageAttributes::new(bounds), parts)
    }

    fn write(image: &FlatImage) -> Vec<u8> {
        let mut file = Cursor::new(Vec::new());
        image.write().to_buffered(&mut file).unwrap();
        file.into_inner()
    }

    fn row(channels: Vec<Channel>) -> Vec<u8> {
        write(&image(channels[0].sample_data.len(), vec![channels]))
    }

    fn error(file: &[u8]) -> String {
        format!("{:#}", decode(file).unwrap_err())
    }

    #[test]
    fn channels_are_found_by_name() {
        let (r, g, b) = ([0.0, 1.0], [0.25, 12.0], [-0.5, 1e9]);
        let depth = || full("Z", &[7.0, 7.0]);
        for (channels, expected, samples) in [
            (
                vec![full("R", &r), half("G", &g), full("B", &b), depth()],
                Channels::Rgb,
                &[0.0, 0.25, -0.5, 1.0, 12.0, 1e9][..],
            ),
            (
                vec![
                    half("A", &[1.0; 2]),
                    half("R", &r),
                    half("G", &g),
                    full("B", &b),
                ],
                Channels::Rgba,
                &[0.0, 0.25, -0.5, 1.0, 1.0, 12.0, 1e9, 1.0],
            ),
            (vec![half("Y", &g), depth()], Channels::Gray, &g),
            (
                vec![half("Y", &g), half("A", &[1.0; 2])],
                Channels::GrayAlpha,
                &[0.25, 1.0, 12.0, 1.0],
            ),
        ] {
            let decoded = super::super::decode(&row(channels)).unwrap();
            assert_eq!((decoded.width, decoded.height), (2, 1));
            assert_eq!(decoded.channels, expected);
            assert_eq!(decoded.samples, Samples::F32(samples.to_vec()));
            assert_eq!(decoded.full_scale, FullScale::Open(None));
            assert_eq!(decoded.left_out, None);
        }
    }

    #[test]
    fn unsupported_channels_are_refused_with_the_reason() {
        let one = [1.0];
        let error = |channels| error(&row(channels));
        for channels in [
            vec![half("R", &one), half("G", &one)],
            vec![half("A", &one)],
            vec![half("diffuse.R", &one), half("diffuse.Z", &one)],
            vec![half("Y", &one), half("RY", &one), half("BY", &one)],
        ] {
            let name = channels[0].name.to_string();
            let error = error(channels);
            assert!(error.contains("neither R, G, and B"), "{error}");
            assert!(error.contains(&name), "{error}");
        }
        let integers = AnyChannel::new("Y", FlatSamples::U32(vec![1]));
        assert!(error(vec![integers]).contains("integer samples"));

        // Not written, because the encoder does not support it either.
        let list = |sampling| {
            let mut z = ChannelDescription::named("Z", SampleType::F32);
            z.sampling = sampling;
            let y = ChannelDescription::named("Y", SampleType::F32);
            channels(&ChannelList::new([y, z].into_iter().collect()))
        };
        assert_eq!(list(Vec2(1, 1)).unwrap().1, [Some(0), None]);
        for sampling in [Vec2(2, 1), Vec2(1, 2)] {
            let error = list(sampling).unwrap_err().to_string();
            assert!(error.contains("subsampled"), "{error}");
        }
    }

    #[test]
    fn color_is_divided_by_alpha() {
        let decoded = |alpha: f32, light: f32| {
            decode(&row(vec![full("A", &[alpha]), full("Y", &[light])])).map(|d| d.samples)
        };
        assert_eq!(decoded(0.25, 0.5).unwrap(), Samples::F32(vec![2.0, 0.25]));
        assert_eq!(decoded(0.0, 0.0).unwrap(), Samples::F32(vec![0.0, 0.0]));
        for light in [0.5, f32::NAN] {
            let error = decoded(0.0, light).unwrap_err().to_string();
            assert!(error.contains("fully transparent"), "{error}");
        }
    }

    /// The display window is the image, wherever the samples are.
    #[test]
    fn samples_are_placed_in_the_display_window() {
        let numbers: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        for (corner, expected) in [
            // The display window is 3x2 at (10, -5), and there are 3x3 samples.
            ((10, -5), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ((9, -6), [5.0, 6.0, 0.0, 8.0, 9.0, 0.0]),
            ((12, -4), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            ((13, -5), [0.0; 6]),
        ] {
            let mut image = image(3, vec![vec![full("Y", &numbers)]]);
            image.attributes.display_window = IntegerBounds::new((10, -5), (3, 2));
            image.layer_data[0].attributes.layer_position = Vec2(corner.0, corner.1);
            let decoded = decode(&write(&image)).unwrap();
            assert_eq!((decoded.width, decoded.height), (3, 2));
            assert_eq!(decoded.samples, Samples::F32(expected.into()), "{corner:?}");
        }
    }

    #[test]
    fn only_the_first_part_is_read() {
        let file = write(&image(
            1,
            vec![vec![full("Y", &[1.0])], vec![full("Y", &[2.0])]],
        ));
        let decoded = decode(&file).unwrap();
        assert_eq!(decoded.samples, Samples::F32(vec![1.0]));
        let note = decoded.left_out.unwrap();
        assert_eq!(note, "has 2 parts; only the first is scored");
    }

    #[test]
    fn the_file_states_color_and_luminance() {
        let mut image = image(1, vec![vec![full("Y", &[1.0])]]);
        let color = |image: &FlatImage| decode(&write(image)).unwrap().color;
        let linear = |primaries| ColorSpace::new(primaries, TransferFunction::Linear).unwrap();
        assert_eq!(color(&image), Declared::Color(linear(Primaries::BT709)));

        let mut chromaticities = Chromaticities {
            red: Vec2(0.708, 0.292),
            green: Vec2(0.170, 0.797),
            blue: Vec2(0.131, 0.046),
            white: Vec2(0.3127, 0.3290),
        };
        image.attributes.chromaticities = Some(chromaticities);
        assert_eq!(color(&image), Declared::Color(linear(Primaries::BT2020)));
        // Not a standard set, so the numbers stay, as another file would state them.
        chromaticities.red = Vec2(0.7, 0.3);
        image.attributes.chromaticities = Some(chromaticities);
        let Declared::Color(custom) = color(&image) else {
            panic!("the color is not used");
        };
        assert_eq!(custom.primaries().red(), (0.7, 0.3));
        chromaticities.white = Vec2(0.0, 0.0);
        image.attributes.chromaticities = Some(chromaticities);
        assert!(matches!(color(&image), Declared::Unusable(why) if why.contains("chromaticities")));

        image.layer_data[0].attributes.white_luminance = Some(203.0);
        let scale = decode(&write(&image)).unwrap().full_scale;
        assert_eq!(scale, FullScale::Open(Some(203.0)));
    }

    #[test]
    fn damaged_files_are_errors() {
        let numbers = [1.0, 2.0, 3.0, 4.0];
        let file = write(&image(2, vec![vec![full("Y", &numbers)]]));
        assert!(decode(&file).is_ok());
        for length in 4..file.len() {
            assert!(decode(&file[..length]).is_err(), "{length}");
        }
        // Two rows, each with its position, its length, and 8 bytes. Their offsets come
        // before them.
        let first = file.len() - 2 * 16;
        let mut twice = file.clone();
        let offsets = first - 16;
        twice.copy_within(offsets..offsets + 8, offsets + 8);
        assert!(error(&twice).contains("offset table"));
    }
}
