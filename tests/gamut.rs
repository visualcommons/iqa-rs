//! Conversions from the types of `gamut-core` 4.x.
//!
//! That bilevel, palette, and CMYK images do not compile is tested by the
//! examples of `GamutCore4Pixel`.
#![cfg(feature = "gamut-core-4")]

use gamut_core_4::{self as gamut, Cicp, DecodeImage, Dimensions, ImageBuf, ImageRef};
use gamut_tiff::TiffDecoder;
use iqa::{
    BitDepth, ColorSpace, Error, GamutCore4Pixel, Image, ImageView, PixelFormat, Primaries, Sample,
    TransferFunction,
};

const WIDTH: u32 = 5;
const HEIGHT: u32 = 3;

/// A sample type, as TIFF stores it.
trait TiffSample: Sample + PartialEq + std::fmt::Debug {
    fn from_seed(seed: usize) -> Self;
    fn bytes(self) -> Vec<u8>;
}

impl TiffSample for u8 {
    fn from_seed(seed: usize) -> Self {
        (seed * 37 % 251) as u8
    }
    fn bytes(self) -> Vec<u8> {
        vec![self]
    }
}

impl TiffSample for u16 {
    fn from_seed(seed: usize) -> Self {
        (seed * 9_973 % 65_521) as u16
    }
    fn bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

/// An uncompressed little-endian TIFF file of one strip (TIFF 6.0, section 2),
/// with straight alpha where there is any.
fn tiff<S: TiffSample>(channels: u16, samples: &[S]) -> Vec<u8> {
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    let data: Vec<u8> = samples.iter().flat_map(|sample| sample.bytes()).collect();
    let bits = 8 * size_of::<S>() as u32;
    let has_alpha = channels.is_multiple_of(2);

    let entries = 9 + u32::from(has_alpha);
    let bits_at = 8 + 2 + 12 * entries + 4;
    let data_at = bits_at + 8;
    // One or two values of BitsPerSample fit in the entry itself.
    let bits_value = match channels {
        1 => bits,
        2 => bits | bits << 16,
        _ => bits_at,
    };
    let photometric = if channels < 3 { 1 } else { 2 };
    let mut tags = vec![
        (256, LONG, 1, WIDTH),
        (257, LONG, 1, HEIGHT),
        (258, SHORT, u32::from(channels), bits_value),
        (259, SHORT, 1, 1),
        (262, SHORT, 1, photometric),
        (273, LONG, 1, data_at),
        (277, SHORT, 1, u32::from(channels)),
        (278, LONG, 1, HEIGHT),
        (279, LONG, 1, data.len() as u32),
    ];
    if has_alpha {
        tags.push((338, SHORT, 1, 2));
    }

    let mut file = b"II\x2a\0\x08\0\0\0".to_vec();
    file.extend((entries as u16).to_le_bytes());
    for (tag, kind, count, value) in tags {
        file.extend(u16::to_le_bytes(tag));
        file.extend(kind.to_le_bytes());
        file.extend(u32::to_le_bytes(count));
        file.extend(value.to_le_bytes());
    }
    file.extend([0; 4]);
    file.extend([bits as u16; 4].iter().flat_map(|v| v.to_le_bytes()));
    file.extend(data);
    file
}

/// Decodes a pair of files, and checks that it is equal to the same pixels built by
/// hand, and scores the same.
fn decoded_pair_matches<P>()
where
    P: GamutCore4Pixel,
    TiffDecoder: DecodeImage<P>,
    <P as gamut::Pixel>::Sample: TiffSample,
    P::Format: PixelFormat<Sample = <P as gamut::Pixel>::Sample>,
{
    let depth = <<P as gamut::Pixel>::Sample as Sample>::BIT_DEPTH;
    let color = ColorSpace::DISPLAY_P3;
    let count = WIDTH as usize * HEIGHT as usize * P::CHANNELS;
    let samples = |offset: usize| -> Vec<<P as gamut::Pixel>::Sample> {
        (0..count)
            .map(|i| TiffSample::from_seed(i + offset))
            .collect()
    };
    let decode = |samples: &[_]| -> ImageBuf<P> {
        TiffDecoder::new()
            .decode_image(&tiff(P::CHANNELS as u16, samples))
            .unwrap()
    };

    let by_hand = [0, 1].map(|offset| {
        Image::<P::Format>::new(WIDTH, HEIGHT, samples(offset), color)
            .unwrap()
            .with_bit_depth(depth)
            .unwrap()
    });
    let decoded = [0, 1].map(|offset| decode(&samples(offset)));
    let views = [0, 1].map(|i| {
        let view = ImageView::from_gamut_core_4(decoded[i].as_ref(), color, depth).unwrap();
        assert_eq!(view.samples(), by_hand[i].samples());
        assert_eq!(view.dimensions(), (WIDTH, HEIGHT));
        assert_eq!(view.color_space(), color);
        assert_eq!(view.bit_depth(), depth);
        // Borrowed, not copied.
        assert!(std::ptr::eq(view.samples(), decoded[i].as_samples()));
        view
    });

    #[cfg(feature = "psnr")]
    {
        let options = iqa::PsnrOptions::default();
        let score = iqa::psnr(views[0], views[1], options).unwrap();
        assert!(score.is_finite());
        assert_eq!(score, iqa::psnr(&by_hand[0], &by_hand[1], options).unwrap());
    }
    #[cfg(not(feature = "psnr"))]
    let _ = views;
}

#[test]
fn decoded_files_score_like_the_same_pixels_built_by_hand() {
    decoded_pair_matches::<gamut::Gray8>();
    decoded_pair_matches::<gamut::Gray16>();
    decoded_pair_matches::<gamut::GrayAlpha8>();
    decoded_pair_matches::<gamut::GrayAlpha16>();
    decoded_pair_matches::<gamut::Rgb8>();
    decoded_pair_matches::<gamut::Rgb16>();
    decoded_pair_matches::<gamut::Rgba8>();
    decoded_pair_matches::<gamut::Rgba16>();
}

#[test]
fn the_stated_depth_is_checked_against_the_samples() {
    let dimensions = Dimensions::new(2, 1).unwrap();
    let sixteen = ImageRef::<gamut::Gray16>::new(&[0, 1023], dimensions).unwrap();
    let view = |depth| ImageView::from_gamut_core_4(sixteen, ColorSpace::SRGB, depth);
    for depth in [BitDepth::Ten, BitDepth::Twelve, BitDepth::Sixteen] {
        assert_eq!(view(depth).unwrap().bit_depth(), depth);
    }
    assert!(matches!(
        view(BitDepth::Eight),
        Err(Error::InvalidSample { index: 1, .. })
    ));
    assert!(matches!(
        view(BitDepth::Float),
        Err(Error::InvalidBitDepth(BitDepth::Float))
    ));

    let eight = ImageRef::<gamut::Gray8>::new(&[0, 255], dimensions).unwrap();
    assert!(matches!(
        ImageView::from_gamut_core_4(eight, ColorSpace::SRGB, BitDepth::Ten),
        Err(Error::InvalidBitDepth(BitDepth::Ten))
    ));
}

/// Full-range RGB with these primaries and transfer characteristics.
fn rgb(color_primaries: u16, transfer_characteristics: u16) -> Cicp {
    Cicp {
        color_primaries,
        transfer_characteristics,
        matrix_coefficients: 0,
        full_range: true,
    }
}

/// The name and the reason of the error that these code points give for `code`.
fn refusal(cicp: Cicp, expected: u16) -> (&'static str, &'static str) {
    match ColorSpace::try_from(cicp) {
        Err(Error::UnsupportedCodePoint { name, code, reason }) => {
            assert_eq!(code, expected, "{cicp:?}");
            (name, reason)
        }
        other => panic!("{cicp:?} gave {other:?}"),
    }
}

#[test]
fn common_code_points_are_the_named_color_spaces() {
    for (cicp, color) in [
        (rgb(1, 13), ColorSpace::SRGB),
        (rgb(12, 13), ColorSpace::DISPLAY_P3),
        (rgb(9, 16), ColorSpace::BT2100_PQ),
        (rgb(9, 18), ColorSpace::BT2100_HLG),
    ] {
        assert_eq!(ColorSpace::try_from(cicp).unwrap(), color);
    }
}

#[test]
fn primaries_follow_h273() {
    const D65: (f64, f64) = (0.3127, 0.3290);
    const C: (f64, f64) = (0.310, 0.316);
    const THIRD: f64 = 1.0 / 3.0;
    // Red, green, blue, white, from table 2.
    let smpte_170m = [(0.630, 0.340), (0.310, 0.595), (0.155, 0.070), D65];
    let known = [
        (1, [(0.640, 0.330), (0.300, 0.600), (0.150, 0.060), D65]),
        (4, [(0.67, 0.33), (0.21, 0.71), (0.14, 0.08), C]),
        (5, [(0.64, 0.33), (0.29, 0.60), (0.15, 0.06), D65]),
        (6, smpte_170m),
        (7, smpte_170m),
        (8, [(0.681, 0.319), (0.243, 0.692), (0.145, 0.049), C]),
        (9, [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046), D65]),
        (10, [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (THIRD, THIRD)]),
        (
            11,
            [
                (0.680, 0.320),
                (0.265, 0.690),
                (0.150, 0.060),
                (0.314, 0.351),
            ],
        ),
        (12, [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060), D65]),
        (22, [(0.630, 0.340), (0.295, 0.605), (0.155, 0.077), D65]),
    ];
    for (code, [red, green, blue, white]) in known {
        assert_eq!(
            ColorSpace::try_from(rgb(code, 13)).unwrap().primaries(),
            Primaries::new(red, green, blue, white).unwrap(),
            "{code}"
        );
    }
    for code in (0..=300).filter(|code| known.iter().all(|(known, _)| known != code)) {
        let (name, reason) = refusal(rgb(code, 13), code);
        assert_eq!(name, "color primaries");
        let expected = if code == 2 { "unspecified" } else { "reserved" };
        assert!(reason.contains(expected), "{code}: {reason}");
    }
}

#[test]
fn transfer_characteristics_follow_h273() {
    use TransferFunction::{Bt709, Gamma, Hlg, Linear, Pq, Srgb};
    // From table 3.
    let known = [
        (1, Bt709),
        (4, Gamma(2.2)),
        (5, Gamma(2.8)),
        (6, Bt709),
        (8, Linear),
        (13, Srgb),
        (14, Bt709),
        (15, Bt709),
        (16, Pq),
        (18, Hlg),
    ];
    for (code, transfer) in known {
        assert_eq!(
            ColorSpace::try_from(rgb(1, code)).unwrap().transfer(),
            transfer,
            "{code}"
        );
    }
    for code in (0..=300).filter(|code| known.iter().all(|(known, _)| known != code)) {
        let (name, reason) = refusal(rgb(1, code), code);
        assert_eq!(name, "transfer characteristics");
        let expected = match code {
            2 => "unspecified",
            7 | 9 | 10 | 11 | 12 | 17 => "no metric",
            _ => "reserved",
        };
        assert!(reason.contains(expected), "{code}: {reason}");
    }
}

#[test]
fn signals_that_are_not_full_range_rgb_are_refused() {
    for code in 1..=300 {
        let cicp = Cicp {
            matrix_coefficients: code,
            ..rgb(1, 13)
        };
        let (name, reason) = refusal(cicp, code);
        assert_eq!(name, "matrix coefficients");
        let expected = match code {
            2 => "unspecified",
            1 | 4..=17 => "not RGB",
            _ => "reserved",
        };
        assert!(reason.contains(expected), "{code}: {reason}");
    }
    let limited = Cicp {
        full_range: false,
        ..rgb(1, 13)
    };
    assert!(matches!(
        ColorSpace::try_from(limited),
        Err(Error::LimitedRange)
    ));
}
