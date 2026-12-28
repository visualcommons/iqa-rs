//! AVIF files with one image of 8, 10, or 12 bits.

use anyhow::{Result, bail};
use gamut_avif::{AvifContainer, AvifDecoder};
use gamut_core::{DecodeImage, Rgba8, Rgba16};
use iqa::{BitDepth, Channels, ColorSpace};

use super::{Declared, Decoded, FullScale, Samples, gain_map_note, rescale};
use crate::icc;

/// The H.273 code point for a property that is unknown.
const UNSPECIFIED: u16 = 2;

pub(super) fn decode(bytes: &[u8]) -> Result<Decoded> {
    if AvifContainer::parse(bytes)?.has_image_sequence() {
        bail!("animated AVIF files are not supported");
    }
    let decoder = AvifDecoder::new();
    let info = decoder.info(bytes)?;
    if info.cicp.matrix_coefficients == 0 && !info.cicp.full_range && !info.monochrome {
        // The decoder would take the samples as full range.
        bail!("AVIF files with limited-range RGB samples are not supported");
    }
    let channels = match (info.monochrome, info.alpha_bit_depth.is_some()) {
        (true, false) => Channels::Gray,
        (true, true) => Channels::GrayAlpha,
        (false, false) => Channels::Rgb,
        (false, true) => Channels::Rgba,
    };
    let depth = match (info.bit_depth, info.alpha_bit_depth) {
        // Holds both.
        (color, Some(alpha)) if alpha != color => BitDepth::Sixteen,
        (gamut_avif::BitDepth::Eight, _) => BitDepth::Eight,
        (gamut_avif::BitDepth::Ten, _) => BitDepth::Ten,
        (gamut_avif::BitDepth::Twelve, _) => BitDepth::Twelve,
        (other, _) => bail!("AVIF files with {other:?} bits are not supported"),
    };

    let mut left_out = Vec::from_iter(gain_map_note(info.has_gain_map));
    if info.premultiplied {
        // No color and alpha express color that is greater than alpha, but lossy compression
        // causes it.
        let stored = AvifDecoder::new().with_unpremultiply(false);
        let stored = DecodeImage::<Rgba16>::decode_image(&stored, bytes)?;
        let (pixels, _) = stored.as_samples().as_chunks::<4>();
        if pixels.iter().any(|&[r, g, b, a]| r.max(g).max(b) > a) {
            left_out.push(
                "has color multiplied by alpha that is greater than alpha, which is clipped".into(),
            );
        }
    }

    let (width, height, samples) = if depth == BitDepth::Eight {
        let image = DecodeImage::<Rgba8>::decode_image(&decoder, bytes)?;
        let (width, height) = (image.width(), image.height());
        let samples = Samples::U8(pick(image.into_samples(), channels));
        (width, height, samples)
    } else {
        let image = DecodeImage::<Rgba16>::decode_image(&decoder, bytes)?;
        let (width, height) = (image.width(), image.height());
        let mut samples = pick(image.into_samples(), channels);
        // The decoder stretched them to 16 bits. This gives back what it stretched.
        let full = depth.max_value() as u32;
        for sample in &mut samples {
            *sample = rescale((*sample).into(), 65_535, full);
        }
        (width, height, Samples::U16(samples, depth))
    };
    let (primaries, transfer) = (
        info.cicp.color_primaries,
        info.cicp.transfer_characteristics,
    );
    Ok(Decoded {
        width,
        height,
        channels,
        samples,
        color: match info.icc_profile {
            Some(icc) => icc::declared(icc, channels),
            None if (primaries, transfer) == (UNSPECIFIED, UNSPECIFIED) => Declared::Nothing,
            // The decoded samples are full-range RGB, whatever the stored ones are.
            None => ColorSpace::from_cicp(primaries, transfer)
                .map_err(Into::into)
                .into(),
        },
        full_scale: FullScale::Peak,
        left_out: (!left_out.is_empty()).then(|| left_out.join("; it ")),
    })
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
pub(super) mod tests {
    use std::sync::Arc;

    use gamut_core::Cicp;
    use gamut_isobmff::{
        ColourInformation, ImageGrid, IsoBmffImage, Item, ItemReference, PropertyKind,
    };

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

    /// A file whose boxes claim this size for an image of 16x16 pixels.
    pub fn claiming(width: u32, height: u32) -> Vec<u8> {
        edited("gray.avif", |image| {
            let properties = image.items.iter_mut().flat_map(|i| &mut i.properties);
            for property in properties {
                let kind = Arc::make_mut(&mut property.kind);
                if matches!(kind, PropertyKind::ImageSpatialExtents { .. }) {
                    *kind = PropertyKind::ImageSpatialExtents { width, height };
                }
            }
        })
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
                edited("p3_ref.avif", |i| derive(i, *b"iden", vec![], 0)),
                "does not lead to a coded one",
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
