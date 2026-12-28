//! OpenEXR files with half or full floating-point samples, which are linear light.

use std::collections::HashSet;
use std::io::Cursor;

use anyhow::{Context, Result, bail};
use exr::block;
use exr::block::chunk::{CompressedBlock, CompressedScanLineBlock, CompressedTileBlock};
use exr::compression::Compression;
use exr::math::Vec2;
use exr::meta::MetaData;
use exr::meta::attribute::{ChannelList, Chromaticities, SampleType};
use exr::prelude::{ReadChannels, ReadLayers};
use iqa::{Channels, ColorSpace, Primaries, TransferFunction};

use super::{Decoded, FullScale, Samples, check_size};
use crate::icc::nearest_primaries;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    // The leniency is about attributes, such as a missing name of a part. Files with deep data
    // in any part are refused here.
    let open = || block::read(Cursor::new(bytes), false);
    let reader = open()?;
    let meta = reader.meta_data().clone();
    let header = &meta.headers[0];
    let (channels, places) = channels(&header.channels)?;
    let (window, stored) = (header.shared_attributes.display_window, header.layer_size);
    let side = |side: usize| u32::try_from(side).unwrap_or(u32::MAX);
    let (width, height) = (side(window.size.width()), side(window.size.height()));
    check_size(width, height)?;
    check_size(side(stored.width()), side(stored.height()))?;
    check_blocks(reader, &meta)?;
    // Only the first part, and of that the full resolution.
    let part = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .non_parallel()
        .from_chunks(open()?)?
        .layer_data;

    // The image is the display window. The samples cover the data window, which may be
    // smaller or reach outside. What they do not cover is black, and transparent if there
    // is alpha.
    let count = channels.count();
    let mut samples = vec![0.0; window.size.area() * count];
    let offset = part.attributes.layer_position - window.position;
    // The part of an axis of the image that has samples.
    let covered = |offset: i32, stored: usize, shown: usize| {
        let at = |v: i64| v.clamp(0, shown as i64) as usize;
        at(offset.into())..at(i64::from(offset) + stored as i64)
    };
    let columns = covered(offset.x(), stored.width(), window.size.width());
    for (slot, &place) in places.iter().enumerate() {
        let channel = &part.channel_data.list[place].sample_data;
        for y in covered(offset.y(), stored.height(), window.size.height()) {
            let row = (y as i64 - i64::from(offset.y())) as usize * stored.width();
            for x in columns.clone() {
                let from = row + (x as i64 - i64::from(offset.x())) as usize;
                samples[(y * window.size.width() + x) * count + slot] =
                    channel.value_by_flat_index(from).to_f32();
            }
        }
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

/// Refuses a file that does not have each block of the image once, which the decoder does not
/// notice.
///
/// Also refuses a DWAA or DWAB block that claims to hold more than it can. The decoder takes
/// memory for what the block claims before it reads the content, and aborts if there is none.
fn check_blocks(reader: block::reader::Reader<Cursor<&[u8]>>, meta: &MetaData) -> Result<()> {
    let header = &meta.headers[0];
    let has_claims = matches!(
        header.compression,
        Compression::DWAA(_) | Compression::DWAB(_)
    );
    let full = Vec2(0, 0);
    let chunks =
        reader.filter_chunks(false, |_, _, block| block.layer == 0 && block.level == full)?;
    let mut seen = HashSet::new();
    for chunk in chunks {
        let chunk = chunk?;
        if chunk.layer_index != 0 {
            bail!("the offset table of the EXR file is damaged");
        }
        let place = header.get_block_data_indices(&chunk.compressed_block)?;
        let block = header.get_absolute_block_pixel_coordinates(place)?;
        if place.level_index != full || !seen.insert((block.position.x(), block.position.y())) {
            bail!("the offset table of the EXR file is damaged");
        }
        let (CompressedBlock::ScanLine(CompressedScanLineBlock {
            compressed_pixels_le: bytes,
            ..
        })
        | CompressedBlock::Tile(CompressedTileBlock {
            compressed_pixels_le: bytes,
            ..
        })) = chunk.compressed_block
        else {
            continue;
        };
        // The decoder takes a block of exactly the size of its samples as not compressed.
        let size = block.size;
        if !has_claims || bytes.len() == size.area() * header.channels.bytes_per_pixel {
            continue;
        }
        // DWAA and DWAB store whole squares of 8x8 samples, with up to two bytes for each byte.
        let area = (size.width() + 8) * (size.height() + 8);
        let limit = (area * header.channels.bytes_per_pixel * 2) as u64;
        // Any other starts with 11 numbers. These are the sizes and counts of what it unpacks to.
        let (numbers, _) = bytes.as_chunks::<8>();
        let claims = [1, 6, 7, 8, 9].map(|i| numbers.get(i).map_or(0, |&n| u64::from_le_bytes(n)));
        if claims.iter().any(|&claim| claim > limit) {
            bail!("a block of the EXR file claims to hold more than it can");
        }
    }
    Ok(())
}

/// The channels of the image, and the place in the file of each.
fn channels(file: &ChannelList) -> Result<(Channels, Vec<usize>)> {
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
    Ok((channels[usize::from(alpha.is_some())], places))
}

/// EXR files store color multiplied by alpha, and `iqa` takes it without.
fn divide_by_alpha(samples: &mut [f32], count: usize) -> Result<()> {
    /// Lossy compression (DWAA and DWAB) leaves about a fifth of this where there was none.
    const NOISE: f32 = 1e-4;

    for pixel in samples.chunks_exact_mut(count) {
        let (alpha, colors) = pixel.split_last_mut().expect("a pixel has channels");
        if *alpha == 0.0 {
            if !colors.iter().all(|color| color.abs() <= NOISE) {
                bail!(
                    "the EXR file has pixels that give light although they are fully \
                     transparent, which cannot be expressed as color and alpha"
                );
            }
            // Not where it is zero already: that would use the memory of areas without
            // samples.
            if colors.iter().any(|&color| color != 0.0) {
                colors.fill(0.0);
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
        Some(c) => nearest_primaries([c.red, c.green, c.blue, c.white].map(xy))
            .context("its chromaticities are invalid")?,
    };
    Ok(ColorSpace::new(primaries, TransferFunction::Linear)?)
}

#[cfg(test)]
pub(super) mod tests {
    use exr::image::write::WritableImage;
    use exr::image::{
        AnyChannel, AnyChannels, Blocks, Encoding, FlatImage, FlatSamples, Image, Layer, Levels,
        RipMaps,
    };
    use exr::math::RoundingMode;
    use exr::meta::attribute::{ChannelDescription, IntegerBounds, LineOrder};
    use exr::meta::header::{ImageAttributes, LayerAttributes};
    use exr::meta::{mip_map_levels, rip_map_levels};
    use exr::prelude::f16;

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

    /// A file without any samples that claims this size.
    pub fn claiming(width: u32, height: u32) -> Vec<u8> {
        let image = image(1, vec![vec![full("Y", &[0.0])]]);
        let mut file = write(&image);
        // The windows hold the first and the last coordinate of both axes.
        let last = [width, height].map(|side| (side - 1).to_le_bytes());
        let window = [&[0; 8], last.as_flattened()].concat();
        for name in [&b"dataWindow\0box2i\0"[..], b"displayWindow\0box2i\0"] {
            let at = file.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4;
            file[at..at + 16].copy_from_slice(&window);
        }
        let name = b"chunkCount\0int\0";
        let at = file.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4;
        file[at..at + 4].copy_from_slice(&height.to_le_bytes());
        // One offset for each row, and nothing where they point.
        let header = file.len() - 8 - 12;
        file.truncate(header);
        let end = (header + 8 * height as usize) as u64;
        file.extend((0..height).flat_map(|_| end.to_le_bytes()));
        file
    }

    /// Tiles can be larger than the image, whose size has a limit.
    #[test]
    fn a_large_block_of_a_large_image_is_an_error() {
        let mut image = image(1, vec![vec![full("Y", &[0.0])]]);
        image.layer_data[0].encoding = Encoding {
            compression: Compression::Uncompressed,
            blocks: Blocks::Tiles(Vec2(16, 16)),
            line_order: LineOrder::Increasing,
        };
        let mut file = write(&image);
        for (name, value) in [
            (
                &b"dataWindow\0box2i\0"[..],
                [0, 0, (1 << 29) - 1, (1 << 29) - 1],
            ),
            (b"tiles\0tiledesc\0", [1 << 29, 1 << 29, 0, 0]),
        ] {
            let at = file.windows(name.len()).position(|w| w == name).unwrap() + name.len();
            let length = file[at] as usize;
            let value = value.map(i32::to_le_bytes);
            file[at + 4..at + 4 + length].copy_from_slice(&value.as_flattened()[..length]);
        }
        let error = error(&file);
        assert!(error.contains("exceeds the limits"), "{error}");
    }

    /// The decoder would abort here too, and take a small block that is not compressed for one
    /// with these numbers if its size were not looked at.
    #[test]
    fn a_dwa_block_that_claims_too_much_is_an_error() {
        let light: Vec<f32> = (0..64 * 32).map(|i| (i % 64) as f32 / 64.0).collect();
        let mut image = image(64, vec![vec![half("Y", &light)]]);
        image.layer_data[0].encoding.compression = Compression::DWAA(None);
        let file = write(&image);
        assert!(decode(&file).is_ok());
        // The only offset is followed by the only block: its row, its length, its numbers.
        let version = [2, 0, 0, 0, 0, 0, 0, 0];
        let at = file.windows(8).rposition(|w| w == version).unwrap();
        for number in [1, 6, 7, 8, 9] {
            let mut file = file.clone();
            file[at + 8 * number..][..8].copy_from_slice(&(1_u64 << 56).to_le_bytes());
            assert!(error(&file).contains("claims to hold more"), "{number}");
        }

        let light = [f32::from_bits(0x7f7f_7f7f); 64];
        let mut small = self::image(8, vec![vec![full("Y", &light)]]);
        small.layer_data[0].encoding.compression = Compression::DWAA(None);
        assert!(decode(&write(&small)).is_ok());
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
        assert_eq!(list(Vec2(1, 1)).unwrap().1, [0]);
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
        for noise in [0.0, 2e-5, -2e-5] {
            assert_eq!(decoded(0.0, noise).unwrap(), Samples::F32(vec![0.0, 0.0]));
        }
        for light in [0.5, -0.5, 2e-4, f32::NAN] {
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

    /// Tiles at the right and at the bottom are smaller than the others.
    #[test]
    fn of_a_tiled_file_only_the_full_resolution_is_read() {
        let size = Vec2(5, 3);
        let numbers: Vec<f32> = (1..=15).map(|v| v as f32).collect();
        // The smaller levels hold samples that must not show up.
        let level = |level: Vec2<usize>, size: Vec2<usize>| {
            FlatSamples::F32(match level {
                Vec2(0, 0) => numbers.clone(),
                _ => vec![-1.0; size.area()],
            })
        };
        let mut files = vec![Levels::Singular(level(Vec2(0, 0), size))];
        for rounding_mode in [RoundingMode::Down, RoundingMode::Up] {
            let mips = mip_map_levels(rounding_mode, size);
            files.push(Levels::Mip {
                rounding_mode,
                level_data: mips.map(|(i, size)| level(Vec2(i, i), size)).collect(),
            });
            let rips: Vec<_> = rip_map_levels(rounding_mode, size).collect();
            let last = rips.last().unwrap().0;
            files.push(Levels::Rip {
                rounding_mode,
                level_data: RipMaps {
                    level_count: Vec2(last.x() + 1, last.y() + 1),
                    map_data: rips.iter().map(|&(i, size)| level(i, size)).collect(),
                },
            });
        }
        for levels in files {
            let kind = format!("{levels:?}");
            let layer = Layer::new(
                size,
                LayerAttributes::default(),
                Encoding {
                    compression: Compression::ZIP16,
                    blocks: Blocks::Tiles(Vec2(2, 2)),
                    line_order: LineOrder::Increasing,
                },
                AnyChannels::sort([AnyChannel::new("Y", levels)].into_iter().collect()),
            );
            let mut file = Cursor::new(Vec::new());
            let image = Image::from_layer(layer);
            image.write().to_buffered(&mut file).unwrap();
            let decoded = decode(file.get_ref()).unwrap();
            assert_eq!((decoded.width, decoded.height), (5, 3), "{kind}");
            assert_eq!(decoded.samples, Samples::F32(numbers.clone()), "{kind}");
        }
    }

    /// The encoder cannot write one, so this turns the header of another file into its header.
    #[test]
    fn deep_files_are_refused() {
        let mut file = row(vec![full("Y", &[1.0])]);
        // The flag for deep data, in the second byte of the version.
        file[5] |= 1 << 3;
        let name = b"type\0string\0";
        let flat = [&name[..], &13_i32.to_le_bytes(), b"scanlineimage"].concat();
        let at = file.windows(flat.len()).position(|w| w == flat).unwrap();
        let deep = [
            &name[..],
            &12_i32.to_le_bytes(),
            b"deepscanline",
            b"version\0int\0",
            &4_i32.to_le_bytes(),
            &1_i32.to_le_bytes(),
        ];
        file.splice(at..at + flat.len(), deep.concat());
        let error = error(&file);
        assert!(error.contains("deep data not supported"), "{error}");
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
