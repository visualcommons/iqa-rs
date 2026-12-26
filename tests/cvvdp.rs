//! CVVDP-specific black-box tests.
//!
//! The universal property battery lives in `tests/properties.rs`, and the comparison
//! with the authors' code in `tests/cvvdp_reference.rs`. This file pins the display
//! model, which no other metric has, and what the metric refuses.
#![cfg(feature = "cvvdp")]

mod common;

use common::*;
use iqa::{ColorSpace, CvvdpDisplay, CvvdpOptions, Error, Primaries, TransferFunction, cvvdp};

fn pair() -> [Image<Rgb8>; 2] {
    let base = Rgb8::base(40, 40);
    let distorted = Rgb8::distort(&base, 20.0);
    [base, distorted]
}

fn on(display: CvvdpDisplay) -> f64 {
    let [a, b] = pair().map(|img| declared_as(&img, display.color_space()));
    cvvdp(&a, &b, CvvdpOptions::new(display)).unwrap()
}

#[test]
fn the_display_and_the_room_decide_what_is_seen() {
    let display = CvvdpDisplay::STANDARD_4K;
    let normal = on(display);
    assert!(on(display.with_pixels_per_degree(200.0).unwrap()) > normal);
    assert!(on(display.with_ambient_light(20_000.0).unwrap()) > normal);
    assert!(on(display.with_reflectivity(0.5).unwrap()) > normal);
    assert!(on(display.with_contrast(3.0).unwrap()) > normal);
    let dim = CvvdpDisplay::new(ColorSpace::SRGB, 1.0, display.pixels_per_degree()).unwrap();
    assert!(on(dim) > normal);
}

#[test]
fn options_hold_the_display_they_are_given() {
    let phone = CvvdpDisplay::STANDARD_PHONE;
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K).with_display(phone);
    assert_eq!(options, CvvdpOptions::new(phone));
}

#[test]
fn a_new_display_is_in_a_dark_room() {
    let ppd = CvvdpDisplay::STANDARD_HDR_LINEAR_DARK.pixels_per_degree();
    let color = CvvdpDisplay::STANDARD_HDR_LINEAR_DARK.color_space();
    let new = CvvdpDisplay::new(color, 1500.0, ppd).unwrap();
    assert_eq!(new.peak_luminance(), 1500.0);
    assert_eq!(new.color_space(), color);
    let explicit = new
        .with_contrast(1000.0)
        .and_then(|display| display.with_ambient_light(0.0))
        .and_then(|display| display.with_reflectivity(0.005))
        .unwrap();
    assert_eq!(new, explicit);
}

#[test]
fn names_find_the_displays_of_the_original() {
    let names: Vec<_> = CvvdpDisplay::names().collect();
    assert_eq!(names.len(), 26);
    for (i, name) in names.iter().enumerate() {
        assert!(CvvdpDisplay::named(name).is_some());
        assert!(!names[..i].contains(name), "{name} twice");
    }
    for (name, display) in [
        ("standard_4k", CvvdpDisplay::STANDARD_4K),
        ("standard_fhd", CvvdpDisplay::STANDARD_FHD),
        ("standard_hdr_pq", CvvdpDisplay::STANDARD_HDR_PQ),
        ("standard_hdr_hlg", CvvdpDisplay::STANDARD_HDR_HLG),
        ("standard_hdr_linear", CvvdpDisplay::STANDARD_HDR_LINEAR),
        (
            "standard_hdr_linear_dark",
            CvvdpDisplay::STANDARD_HDR_LINEAR_DARK,
        ),
        (
            "standard_hdr_linear_zoom",
            CvvdpDisplay::STANDARD_HDR_LINEAR_ZOOM,
        ),
        ("standard_hmd", CvvdpDisplay::STANDARD_HMD),
        ("standard_phone", CvvdpDisplay::STANDARD_PHONE),
    ] {
        assert_eq!(CvvdpDisplay::named(name), Some(display), "{name}");
    }
    assert_eq!(CvvdpDisplay::named("standard_8k"), None);
}

#[test]
fn pixels_per_degree_follow_from_the_geometry() {
    // What `vvdp_display_geometry.get_ppd` of the original says.
    let ppd = CvvdpDisplay::STANDARD_4K.pixels_per_degree();
    assert!((ppd - 75.402_449_345_163_05).abs() < 1e-9, "{ppd}");
    let of = CvvdpDisplay::pixels_per_degree_of;
    assert_eq!(of((3840, 2160), 30.0, 0.7472).unwrap(), ppd);
    for (resolution, diagonal, distance, name) in [
        ((3840, 0), 30.0, 0.7, "resolution"),
        ((0, 2160), 30.0, 0.7, "resolution"),
        ((3840, 2160), -30.0, 0.7, "diagonal_inches"),
        ((3840, 2160), 30.0, f64::INFINITY, "distance_meters"),
    ] {
        let result = of(resolution, diagonal, distance);
        assert!(
            matches!(result, Err(Error::InvalidOption { name: n, .. }) if n == name),
            "{result:?}"
        );
    }
}

#[test]
fn displays_that_cannot_exist_are_refused() {
    let new = CvvdpDisplay::new;
    for (result, option) in [
        (new(ColorSpace::SRGB, 0.0, 60.0), "peak_luminance"),
        (new(ColorSpace::SRGB, f64::NAN, 60.0), "peak_luminance"),
        (new(ColorSpace::SRGB, 100.0, 0.0), "pixels_per_degree"),
    ] {
        assert!(
            matches!(result, Err(Error::InvalidOption { name, .. }) if name == option),
            "{result:?}"
        );
    }

    let display = CvvdpDisplay::STANDARD_4K;
    for value in [f64::NAN, f64::INFINITY, -1.0, 1.0] {
        let result = display.with_contrast(value);
        assert!(
            matches!(
                result,
                Err(Error::OptionOutOfRange {
                    name: "contrast",
                    ..
                })
            ),
            "{result:?}"
        );
    }
    for value in [f64::NAN, f64::INFINITY, -1.0] {
        let result = display.with_ambient_light(value);
        assert!(
            matches!(
                result,
                Err(Error::OptionOutOfRange {
                    name: "ambient_light",
                    ..
                })
            ),
            "{result:?}"
        );
    }
    for value in [f64::NAN, -0.1, 1.1] {
        let result = display.with_reflectivity(value);
        assert!(
            matches!(
                result,
                Err(Error::OptionOutOfRange {
                    name: "reflectivity",
                    ..
                })
            ),
            "{result:?}"
        );
    }
    let message = display.with_contrast(1.0).unwrap_err().to_string();
    assert_eq!(
        message,
        "invalid contrast: 1, must be finite and greater than one"
    );
    for valid in [0.0, 1.0] {
        display.with_reflectivity(valid).unwrap();
    }

    for color in [
        lit(ColorSpace::SRGB, 200.0),
        lit(ColorSpace::BT2100_HLG, 1000.0),
    ] {
        assert!(matches!(
            new(color, 200.0, 60.0),
            Err(Error::InvalidColor { .. })
        ));
    }
    // PQ always states 10,000 cd/m², and no display reaches it.
    new(ColorSpace::BT2100_PQ, 1000.0, 60.0).unwrap();
}

#[test]
fn a_stated_luminance_must_be_that_of_the_display() {
    let [a, b] = pair();
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K);
    let score = |peak| {
        let color = lit(ColorSpace::SRGB, peak);
        cvvdp(&declared_as(&a, color), &declared_as(&b, color), options)
    };
    assert_eq!(score(200.0).unwrap(), cvvdp(&a, &b, options).unwrap());
    assert!(matches!(score(201.0), Err(Error::UnsupportedColor { .. })));
}

#[test]
fn linear_light_is_absolute() {
    let color = CvvdpDisplay::STANDARD_HDR_LINEAR.color_space();
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_HDR_LINEAR);
    let [a, b] = pair();
    let score = |scale: f32, peak: Option<f32>| {
        let color = peak.map_or(color, |peak| lit(color, peak));
        let [a, b] = [&a, &b].map(|img| {
            let samples = img.samples().iter().map(|&s| f32::from(s) * scale);
            Image::<RgbF32>::new(40, 40, samples.collect(), color).unwrap()
        });
        cvvdp(&a, &b, options)
    };
    let same = score(1.0, Some(1.0)).unwrap();
    assert_eq!(same, score(0.25, Some(4.0)).unwrap());
    assert_ne!(same, score(1.0, Some(4.0)).unwrap());
    assert!(matches!(
        score(1.0, None),
        Err(Error::UnsupportedColor {
            metric: "CVVDP",
            ..
        })
    ));
}

#[test]
fn a_display_shows_nothing_beyond_its_range() {
    let solid = |value: f32| Image::<RgbF32>::srgb_f32(16, 16, vec![value; 16 * 16 * 3]).unwrap();
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K);
    let score = |a, b| cvvdp(&solid(a), &solid(b), options).unwrap();
    assert_eq!(score(1.0, 7.0), 10.0);
    assert_eq!(score(0.0, -7.0), 10.0);

    // The curves of PQ and HLG end at 0 and 1.
    for display in [
        CvvdpDisplay::STANDARD_HDR_PQ,
        CvvdpDisplay::STANDARD_HDR_HLG,
    ] {
        let [good, high, low] =
            [0.5, 1.01, -0.01].map(|v| declared_as(&solid(v), display.color_space()));
        for (a, b) in [(&good, &high), (&high, &good), (&good, &low)] {
            let result = cvvdp(a, b, CvvdpOptions::new(display));
            assert!(
                matches!(result, Err(Error::SampleOutOfRange { .. })),
                "{result:?}"
            );
        }
    }
}

#[test]
fn hlg_black_is_black_in_bright_light() {
    // The system gamma falls below 1, where the light of black is a division by zero.
    let display = CvvdpDisplay::new(ColorSpace::BT2100_HLG, 1001.0, 60.0)
        .unwrap()
        .with_ambient_light(1e5)
        .unwrap();
    let [black, stripes] = [0, 255].map(|level| stripes(level, ColorSpace::BT2100_HLG));
    let options = CvvdpOptions::new(display);
    assert_eq!(cvvdp(&black, &black, options).unwrap(), 10.0);
    // ColorVideoVDP 0.5.8 fails on black here. This is its score, in double precision, with
    // samples of 1e-9 in place of black.
    let score = cvvdp(&black, &stripes, options).unwrap();
    assert!((score - 2.184_812_077_631).abs() < 1e-9, "{score}");
}

/// Black stripes, and between them stripes of the given level.
fn stripes(level: u8, color: ColorSpace) -> Image<Rgb8> {
    let samples = (0..32 * 32).flat_map(|i| [if i % 8 < 4 { level } else { 0 }; 3]);
    Image::new(32, 32, samples.collect(), color).unwrap()
}

#[test]
fn light_that_overflows_is_refused() {
    // In a room this bright the system gamma of HLG is far below zero.
    let color = ColorSpace::BT2100_HLG;
    let display = CvvdpDisplay::new(color, 2000.0, 60.0)
        .and_then(|display| display.with_ambient_light(1e300))
        .unwrap();
    let solid = |v: f32| Image::<RgbF32>::new(8, 8, vec![v; 8 * 8 * 3], color).unwrap();
    let (white, dark) = (solid(1.0), solid(1e-30));
    for (a, b) in [(&white, &dark), (&dark, &white)] {
        assert!(matches!(
            cvvdp(a, b, CvvdpOptions::new(display)),
            Err(Error::UnsupportedColor { .. })
        ));
    }
}

#[test]
fn hlg_is_scored_for_a_primary_of_negative_luminance() {
    // The blue primary is below the x axis, so blue has a negative luminance. The system
    // gamma of the original takes that of the BT.2020 primaries, which is never negative.
    let primaries = Primaries::new((0.7, 0.3), (0.2, 0.8), (0.1, -0.05), (0.3127, 0.3290)).unwrap();
    let color = ColorSpace::new(primaries, TransferFunction::Hlg).unwrap();
    let solid = |rgb: [u8; 3]| Image::<Rgb8>::new(8, 8, rgb.repeat(64), color).unwrap();
    let options = CvvdpOptions::new(CvvdpDisplay::new(color, 1000.0, 60.0).unwrap());
    let (white, blue) = (solid([255; 3]), solid([0, 0, 255]));
    assert_eq!(cvvdp(&white, &white, options).unwrap(), 10.0);
    for (a, b) in [(&white, &blue), (&blue, &white)] {
        let score = cvvdp(a, b, options).unwrap();
        assert!(score.is_finite() && score < 10.0, "{score}");
    }
}

#[test]
fn gray_is_scored_as_the_same_rgb() {
    let base = Gray8::base(40, 40);
    let [a, b] = [&base, &Gray8::distort(&base, 20.0)].map(|img| {
        let rgb = img.samples().iter().flat_map(|&s| [s; 3]).collect();
        (img.clone(), Image::<Rgb8>::srgb8(40, 40, rgb).unwrap())
    });
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K);
    assert_eq!(
        cvvdp(&a.0, &b.0, options).unwrap(),
        cvvdp(&a.1, &b.1, options).unwrap()
    );
}

#[test]
fn both_sides_need_two_pixels() {
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K);
    for (width, height) in [(1, 40), (40, 1)] {
        let img = Rgb8::base(width, height);
        assert!(matches!(
            cvvdp(&img, &img, options),
            Err(Error::ImageTooSmall { .. })
        ));
    }
    for (width, height) in [(2, 40), (40, 2), (3, 3), (4, 5)] {
        let img = Rgb8::base(width, height);
        let score = cvvdp(&img, &Rgb8::distort(&img, 30.0), options).unwrap();
        assert!(score < 10.0, "{width}x{height}: {score}");
    }
}

#[test]
fn scores_can_fall_below_zero() {
    let display = CvvdpDisplay::STANDARD_HDR_PQ;
    let solid = |rgb: [u8; 3]| {
        Image::<Rgb8>::new(32, 32, rgb.repeat(32 * 32), display.color_space()).unwrap()
    };
    let (yellow, blue) = (solid([255, 255, 0]), solid([0, 0, 255]));
    let score = cvvdp(&yellow, &blue, CvvdpOptions::new(display)).unwrap();
    assert!(score < 0.0, "{score}");
}

#[test]
fn only_contrast_counts_and_not_the_overall_brightness() {
    // The original divides each image by its own luminance too.
    let [dark, bright] = [100.0, 200.0].map(|level| Rgb8::solid(32, 32, level));
    let options = CvvdpOptions::new(CvvdpDisplay::STANDARD_4K);
    let score = cvvdp(&dark, &bright, options).unwrap();
    assert!((score - 10.0).abs() < 1e-3, "{score}");
}
