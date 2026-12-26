//! AVIF files with one image of 8, 10, or 12 bits.

use anyhow::{Context, Result, bail};
use gamut_avif::{Av1, AvifContainer, ChromaSubsampling, DecodeOptions, HeifImage, HeifItem};
use gamut_avif::{ItemKind, SequenceHeader};
use gamut_core::Cicp;
use gamut_isobmff::{ColourInformation, Property, PropertyKind};
use iqa::{BitDepth, Channels};

use super::{Declared, Decoded, FullScale, Samples, check_memory, gain_map_note, rescale};
use crate::icc::{from_cicp, from_icc};

/// The types of auxiliary images that are alpha (ISO/IEC 23000-22 and 23008-12).
const ALPHA: [&str; 2] = [
    "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
    "urn:mpeg:hevc:2015:auxid:1",
];
const APPLE_GAIN_MAP: &str = "urn:com:apple:photo:2020:aux:hdrgainmap";

/// The H.273 code point for a property that is unknown.
const UNSPECIFIED: u16 = 2;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    let container = AvifContainer::parse(bytes)?;
    if container.has_image_sequence() {
        bail!("animated AVIF files are not supported");
    }
    let image = container.image();
    let lineage = lineage(image, image.primary_item())?;
    let coded = lineage[lineage.len() - 1];
    let header = container.av1_sequence_header(coded.id())?;
    let nclx = lineage.iter().find_map(nclx);
    let cicp = nclx.unwrap_or(header.color.cicp);
    let gray = header.color.subsampling == ChromaSubsampling::Cs400;
    if cicp.matrix_coefficients == 0 && !cicp.full_range && !gray {
        // The decoder would take the samples as full range.
        bail!("AVIF files with limited-range RGB samples are not supported");
    }

    let alphas = image
        .items()
        .filter(|item| item.auxiliary_type().is_some_and(|t| ALPHA.contains(&t)));
    let mut pixels = canvas(&lineage, &header);
    let mut alpha_depths = Vec::new();
    for alpha in alphas {
        // The alpha of a grid may itself be one.
        let lineage = self::lineage(image, alpha)?;
        let coded = lineage[lineage.len() - 1];
        let header = container.av1_sequence_header(coded.id())?;
        alpha_depths.push(header.color.bit_depth);
        pixels = pixels.max(canvas(&lineage, &header));
    }
    let channels = match (gray, !alpha_depths.is_empty()) {
        (true, false) => Channels::Gray,
        (true, true) => Channels::GrayAlpha,
        (false, false) => Channels::Rgb,
        (false, true) => Channels::Rgba,
    };
    let depth = if alpha_depths.iter().all(|&d| d == header.color.bit_depth) {
        stored_depth(&header)?
    } else {
        // Holds both.
        BitDepth::Sixteen
    };

    // The decoder would abort where there is no memory for what the headers claim.
    let wide = depth != BitDepth::Eight || is_premultiplied(image);
    let bytes = pixels.saturating_mul(bytes_per_pixel(header.color.subsampling, wide));
    check_memory::<u8>(usize::try_from(bytes).ok())?;

    let id = image.primary_item().id();
    let stated = lineage.iter().find(|item| item.colour().is_some());
    let patched;
    let image = if stated.is_some_and(|item| self::nclx(item).is_none()) {
        // The decoder refuses an image that states only an ICC profile, as that does not say
        // how to convert its samples to RGB.
        patched = with_nclx(image, id, cicp)?;
        &patched
    } else {
        image
    };
    let options = DecodeOptions::default();
    let mut left_out = Vec::from_iter(gain_map_note(has_gain_map(image)));
    if is_premultiplied(image) && exceeds_alpha(image, id, options)? {
        left_out.push(
            "has color multiplied by alpha that is greater than alpha, which is clipped".into(),
        );
    }

    let (width, height, samples) = if depth == BitDepth::Eight {
        let rgba = image.decode_item_rgba8::<Av1>(id, &Default::default(), options)?;
        let (width, height) = (rgba.width(), rgba.height());
        let samples = Samples::U8(pick(rgba.into_samples(), channels));
        (width, height, samples)
    } else {
        let rgba = image.decode_item_rgba16::<Av1>(id, &Default::default(), options)?;
        let (width, height) = (rgba.width(), rgba.height());
        let mut samples = pick(rgba.into_samples(), channels);
        // The decoder stretched them to 16 bits. This gives back what it stretched.
        let full = depth.max_value() as u32;
        for sample in &mut samples {
            *sample = rescale((*sample).into(), 65_535, full);
        }
        (width, height, Samples::U16(samples, depth))
    };
    Ok(Decoded {
        width,
        height,
        channels,
        samples,
        color: color(stated.and_then(HeifItem::icc_profile), cicp, gray),
        full_scale: FullScale::Peak,
        left_out: (!left_out.is_empty()).then(|| left_out.join("; it ")),
    })
}

/// This item, what it is made from, and so on, up to the first with AV1 data. The tiles of a
/// grid are alike, so the first stands for all.
fn lineage<'a>(image: &'a HeifImage, mut item: HeifItem<'a>) -> Result<Vec<HeifItem<'a>>> {
    /// As many as the decoder follows.
    const MOST: usize = 8;

    let mut lineage = vec![item];
    while !matches!(item.kind(), ItemKind::CodedImage { .. }) {
        if !matches!(item.kind(), ItemKind::Grid | ItemKind::Identity) {
            bail!("an image in the AVIF file is of a kind that is not supported");
        }
        let source = item.derivation_target_ids().first();
        item = source
            .and_then(|&id| image.item(id))
            .filter(|_| lineage.len() < MOST)
            .context("an image in the AVIF file is made from others that are not there")?;
        lineage.push(item);
    }
    Ok(lineage)
}

/// The number of pixels that the decoder takes this image for, whose tiles have this header.
fn canvas(lineage: &[HeifItem], tile: &SequenceHeader) -> u64 {
    let sources = lineage
        .iter()
        .map(|item| item.derivation_target_ids().len());
    let tiles = sources.fold(1, |tiles: u64, n| tiles.saturating_mul(n.max(1) as u64));
    let pixels = u64::from(tile.max_frame_width) * u64::from(tile.max_frame_height);
    // It refuses larger ones itself.
    tiles.saturating_mul(pixels).min(1 << 28)
}

/// How much memory the decoder uses at most for each pixel, rounded up. `wide` is for RGBA
/// pixels of 16 bits.
fn bytes_per_pixel(subsampling: ChromaSubsampling, wide: bool) -> u64 {
    // Up to three copies of the planes, in 16 bits, and what it notes for each block.
    let decoding = 3 + match subsampling {
        ChromaSubsampling::Cs400 => 6,
        ChromaSubsampling::Cs420 => 9,
        ChromaSubsampling::Cs422 => 12,
        _ => 18,
    };
    // Alpha, which is gray, is decoded next to the RGBA pixels. Without it, they are copied.
    let rgba = if wide { 8 } else { 4 };
    decoding.max(rgba + 9)
}

fn nclx(item: &HeifItem) -> Option<Cicp> {
    match item.presentation_colour()? {
        ColourInformation::Nclx(cicp) => Some(*cicp),
        _ => None,
    }
}

fn stored_depth(header: &SequenceHeader) -> Result<BitDepth> {
    Ok(match header.color.bit_depth {
        gamut_avif::BitDepth::Eight => BitDepth::Eight,
        gamut_avif::BitDepth::Ten => BitDepth::Ten,
        gamut_avif::BitDepth::Twelve => BitDepth::Twelve,
        other => bail!("AVIF files with {other:?} bits are not supported"),
    })
}

/// The color of the image: its ICC profile, or else its code points.
fn color(icc: Option<&[u8]>, cicp: Cicp, gray: bool) -> Declared {
    if let Some(icc) = icc {
        return from_icc(icc, gray).into();
    }
    let (primaries, transfer) = (cicp.color_primaries, cicp.transfer_characteristics);
    if (primaries, transfer) == (UNSPECIFIED, UNSPECIFIED) {
        return Declared::Nothing;
    }
    let code = |code: u16| u8::try_from(code).context("its H.273 code points are out of range");
    // The decoded samples are full-range RGB, whatever the stored ones are.
    code(primaries)
        .and_then(|primaries| from_cicp(primaries, code(transfer)?, 0, true))
        .into()
}

/// A copy of the image in which the item `id` has these code points as well.
fn with_nclx(image: &HeifImage, id: u32, cicp: Cicp) -> Result<HeifImage> {
    let mut inner = image.as_isobmff().clone();
    let nclx = PropertyKind::Colour(ColourInformation::Nclx(cicp));
    for item in inner.items.iter_mut().filter(|item| item.id == id) {
        item.properties.push(Property::new(false, nclx.clone()));
    }
    Ok(HeifImage::new(inner)?)
}

/// Whether the file has a gain map: as ISO 21496-1 stores it, or as Apple does.
fn has_gain_map(image: &HeifImage) -> bool {
    image.items().any(|item| {
        item.kind() == ItemKind::Unknown(*b"tmap") || item.auxiliary_type() == Some(APPLE_GAIN_MAP)
    })
}

fn is_premultiplied(image: &HeifImage) -> bool {
    let mut references = image.items().flat_map(|i| &i.as_isobmff_item().references);
    references.any(|reference| reference.reference_type == *b"prem")
}

/// Whether color that is multiplied by alpha is greater than it anywhere. No color and alpha
/// express that, but lossy compression causes it.
fn exceeds_alpha(image: &HeifImage, id: u32, options: DecodeOptions) -> Result<bool> {
    let options = options.with_unpremultiply(false);
    let stored = image.decode_item_rgba16::<Av1>(id, &Default::default(), options)?;
    let (pixels, _) = stored.as_samples().as_chunks::<4>();
    Ok(pixels.iter().any(|&[r, g, b, a]| r.max(g).max(b) > a))
}

/// The samples of these channels from RGBA pixels. Those of gray images are equal in R, G,
/// and B.
fn pick<T: Copy>(rgba: Vec<T>, channels: Channels) -> Vec<T> {
    let wanted: &[usize] = match channels {
        Channels::Gray => &[0],
        Channels::GrayAlpha => &[0, 3],
        Channels::Rgb => &[0, 1, 2],
        _ => return rgba,
    };
    let (pixels, _) = rgba.as_chunks::<4>();
    let mut out = Vec::with_capacity(pixels.len() * wanted.len());
    for pixel in pixels {
        out.extend(wanted.iter().map(|&channel| pixel[channel]));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gamut_isobmff::{ImageGrid, IsoBmffImage, Item, ItemReference};
    use iqa::ColorSpace;

    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        std::fs::read(format!("{dir}{name}")).unwrap()
    }

    /// The fixture with some of its boxes changed.
    fn edited(name: &str, edit: impl Fn(&mut IsoBmffImage)) -> Vec<u8> {
        let file = fixture(name);
        let container = AvifContainer::parse(&file).unwrap();
        let mut inner = container.image().as_isobmff().clone();
        edit(&mut inner);
        inner.to_bytes().unwrap()
    }

    /// Sets the code points of all items that have some.
    fn recolor(image: &mut IsoBmffImage, edit: impl Fn(&mut Cicp)) {
        let properties = image.items.iter_mut().flat_map(|i| &mut i.properties);
        for property in properties {
            if let PropertyKind::Colour(ColourInformation::Nclx(cicp)) =
                Arc::make_mut(&mut property.kind)
            {
                edit(cicp);
            }
        }
    }

    /// Makes the main image one of this type that is derived from the one it was, `times` over.
    fn derive(image: &mut IsoBmffImage, kind: [u8; 4], payload: Vec<u8>, times: usize) {
        let id = 1 + image.items.iter().map(|i| i.id).max().unwrap();
        let sources = vec![image.primary_item_id; times];
        let item = Item::new(id, kind).with_payload(payload);
        let reference = ItemReference::new(*b"dimg", sources);
        image.items.push(item.with_references(vec![reference]));
        image.primary_item_id = id;
    }

    fn error(bytes: &[u8]) -> String {
        format!("{:#}", decode(bytes).err().unwrap())
    }

    #[test]
    fn unsupported_images_are_refused() {
        for (file, expected) in [
            (fixture("animated.avif"), "animated AVIF"),
            (fixture("grain.avif"), "film grain"),
            (
                edited("10_bit_ref.avif", |i| recolor(i, |c| c.full_range = false)),
                "limited-range RGB",
            ),
            // YCgCo.
            (
                edited("lossy.avif", |i| recolor(i, |c| c.matrix_coefficients = 8)),
                "unsupported",
            ),
            (
                edited("p3_ref.avif", |i| derive(i, *b"iovl", vec![], 1)),
                "a kind that is not supported",
            ),
            (
                edited("p3_ref.avif", |i| derive(i, *b"iden", vec![], 0)),
                "not there",
            ),
        ] {
            let error = error(&file);
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn every_cut_is_an_error() {
        for name in ["p3_ref.avif", "alpha_ref.avif", "lossy.avif"] {
            let file = fixture(name);
            for length in 0..file.len() {
                assert!(decode(&file[..length]).is_err(), "{name}: {length}");
            }
        }
    }

    #[test]
    fn gray_keeps_ten_bits() {
        let image = decode(&fixture("gray.avif")).unwrap();
        let expected = (0..256).map(|i| i * 4).collect();
        assert_eq!(image.channels, Channels::Gray);
        assert_eq!(image.samples, Samples::U16(expected, BitDepth::Ten));
        assert_eq!(image.left_out, None);
    }

    #[test]
    fn color_comes_from_the_profile_then_the_code_points() {
        let color = |file: &[u8]| decode(file).unwrap().color;
        let coded = |primaries, transfer| {
            color(&edited("10_bit_ref.avif", |image| {
                recolor(image, |cicp| {
                    cicp.color_primaries = primaries;
                    cicp.transfer_characteristics = transfer;
                });
            }))
        };
        assert_eq!(coded(9, 16), Declared::Color(ColorSpace::BT2100_PQ));
        assert_eq!(coded(9, 18), Declared::Color(ColorSpace::BT2100_HLG));
        assert_eq!(coded(12, 13), Declared::Color(ColorSpace::DISPLAY_P3));
        assert_eq!(coded(2, 2), Declared::Nothing);
        for (primaries, transfer) in [(2, 13), (1, 2), (1, 300)] {
            let color = coded(primaries, transfer);
            assert!(matches!(color, Declared::Unusable(_)), "{color:?}");
        }

        let p3 = Declared::Color(ColorSpace::DISPLAY_P3);
        assert_eq!(color(&fixture("p3_ref.avif")), p3);
        // Only the profile, so that the AV1 data has to say how the samples are stored.
        let only = edited("p3_ref.avif", |image| {
            for item in &mut image.items {
                item.properties.retain(|property| {
                    let kind = &*property.kind;
                    !matches!(kind, PropertyKind::Colour(ColourInformation::Nclx(_)))
                });
            }
        });
        let (only, both) = (
            decode(&only).unwrap(),
            decode(&fixture("p3_ref.avif")).unwrap(),
        );
        assert_eq!(only.color, p3);
        assert_eq!(only.samples, both.samples);
    }

    #[test]
    fn derived_images_are_put_together() {
        let whole = decode(&fixture("10_bit_ref.avif")).unwrap();
        let same = decode(&edited("10_bit_ref.avif", |i| {
            derive(i, *b"iden", vec![], 1);
        }))
        .unwrap();
        assert_eq!((same.samples, same.color), (whole.samples, whole.color));

        // Two of the 16x16 image side by side.
        let grid = ImageGrid {
            rows: 1,
            columns: 2,
            output_width: 32,
            output_height: 16,
        };
        let grid = decode(&edited("gray.avif", |i| {
            derive(i, *b"grid", grid.to_bytes().unwrap(), 2);
        }))
        .unwrap();
        assert_eq!((grid.width, grid.height), (32, 16));
        let row = |y: u16| (0..32).map(move |x| (y * 16 + x % 16) * 4);
        let expected = (0..16).flat_map(row).collect();
        assert_eq!(grid.samples, Samples::U16(expected, BitDepth::Ten));
    }

    /// As libavif writes grids: the alpha of a grid is one as well.
    #[test]
    fn the_alpha_of_a_grid_may_be_a_grid() {
        let whole = decode(&fixture("alpha_ref.avif")).unwrap();
        let (width, height) = (whole.width, whole.height);
        let payload = |columns| {
            let grid = ImageGrid {
                rows: 1,
                columns,
                output_width: u32::from(columns) * width,
                output_height: height,
            };
            grid.to_bytes().unwrap()
        };
        let grid = decode(&edited("alpha_ref.avif", |image| {
            let color = image.primary_item_id;
            let is_alpha =
                |item: &&mut Item| item.references.iter().any(|r| r.reference_type == *b"auxl");
            let alpha = image.items.iter_mut().find(is_alpha).unwrap();
            // The grid takes over that it is alpha.
            let (is_auxiliary, others) = std::mem::take(&mut alpha.properties)
                .into_iter()
                .partition(|p| matches!(&*p.kind, PropertyKind::AuxiliaryType { .. }));
            alpha.properties = others;
            alpha.references.clear();
            image.primary_item_id = alpha.id;
            derive(image, *b"grid", payload(2), 2);
            let alpha = image.primary_item_id;
            image.primary_item_id = color;
            derive(image, *b"grid", payload(2), 2);
            let grid = image.primary_item_id;
            let alpha = image
                .items
                .iter_mut()
                .find(|item| item.id == alpha)
                .unwrap();
            alpha.properties = is_auxiliary;
            alpha
                .references
                .push(ItemReference::new(*b"auxl", vec![grid]));
        }))
        .unwrap();
        assert_eq!((grid.width, grid.height), (2 * width, height));
        assert_eq!(grid.channels, Channels::Rgba);
        let (Samples::U8(grid), Samples::U8(whole)) = (grid.samples, whole.samples) else {
            panic!("the samples have 8 bits");
        };
        let rows = whole.chunks_exact(4 * width as usize);
        assert_eq!(
            grid,
            rows.flat_map(|row| [row, row].concat()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn what_is_left_out_is_noted() {
        let note = |file: &[u8]| decode(file).unwrap().left_out;
        let map = edited("p3_ref.avif", |image| {
            let primary = image.primary_item_id;
            derive(image, *b"tmap", vec![0], 1);
            image.primary_item_id = primary;
        });
        assert!(note(&map).unwrap().contains("gain map"));
        let clipped = note(&fixture("premultiplied.avif")).unwrap();
        assert!(clipped.contains("greater than alpha"), "{clipped}");
        assert_eq!(note(&fixture("alpha_ref.avif")), None);
    }
}
