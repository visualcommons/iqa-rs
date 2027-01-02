//! CVVDP against the authors' Python code, and the display model that no other metric has.
//!
//! `scripts/gen-cvvdp-goldens.py` writes the fixtures, runs ColorVideoVDP 0.5.8,
//! <https://github.com/gfxdisp/ColorVideoVDP>, and prints the tables. Every case has two
//! scores: that of the code as published, in single precision, and that of the same code in
//! double precision. `iqa` computes in double precision, so it must match the second
//! closely, and the first as well as single precision allows.
#![cfg(feature = "cvvdp")]

mod common;

use common::{
    Content, EIGHT, Metric, Rgb16Pair, SIXTEEN, Store, TEN, TWELVE, adobe_rgb, check_goldens, lit,
    prophoto_rgb,
};
use iqa::{
    ColorSpace, CvvdpDisplay, CvvdpOptions, Error, Image, Primaries, Rgb8, RgbF32, TransferFunction,
};

/// `(case, single precision, double precision)`
const GOLDENS: &[(&str, f64, f64)] = &[
    ("4k_8_bit", 9.6449842, 9.644984299979),
    ("4k_float", 9.6112633, 9.611263117716),
    ("4k_small", 9.8899031, 9.889903265011),
    ("4k_tiny", 9.4918175, 9.491817102504),
    ("hdr_pq_10_bit", 9.3632965, 9.363299936874),
    ("hdr_pq_small", 9.6886797, 9.688679612547),
    ("hdr_hlg_10_bit", 9.5504036, 9.550403425292),
    ("hdr_linear_float", 9.6491766, 9.649176311699),
    ("hdr_linear_dark_16_bit", 9.6455250, 9.645525159123),
    ("p3_500_12_bit", 9.5486498, 9.548649640417),
    ("bt2020_203_10_bit", 9.4990015, 9.499001662691),
    ("gamma_100_8_bit", 8.4385090, 8.438508889104),
    ("hlg_800_12_bit", 9.8924856, 9.892486099842),
    ("linear_black_float", 9.2348490, 9.234848782187),
    ("dense_16_bit", 9.9853754, 9.985375782907),
    ("photo_stream", 9.9885778, 9.988578204599),
    ("photo_fruit", 9.7896538, 9.789653613512),
    ("photo_flower", 9.9039421, 9.903942064109),
    ("photo_stone", 9.6529007, 9.652900974020),
];

/// `(primaries and curve, single precision, double precision)`: every curve with every set
/// of primaries whose matrix `iqa` takes from the original, on one custom display.
const COMBINATIONS: &[(&str, f64, f64)] = &[
    ("bt709_srgb", 9.4861231, 9.486122664845),
    ("bt709_pq", 9.2279968, 9.228000431617),
    ("bt709_hlg", 9.3263426, 9.326342580928),
    ("bt709_linear", 9.5184565, 9.518456305220),
    ("bt709_2.2", 9.4833794, 9.483379176336),
    ("bt709_2.4", 9.4699640, 9.469963598328),
    ("bt709_1.8", 9.5173769, 9.517376968861),
    ("bt2020_srgb", 9.5808458, 9.580845405811),
    ("bt2020_pq", 9.2934933, 9.293495746111),
    ("bt2020_hlg", 9.4568853, 9.456885395415),
    ("bt2020_linear", 9.5528717, 9.552871694861),
    ("bt2020_2.2", 9.5760012, 9.576000784726),
    ("bt2020_2.4", 9.5717878, 9.571788025966),
    ("bt2020_1.8", 9.5836601, 9.583660181231),
    ("p3_srgb", 9.5255413, 9.525541302149),
    ("p3_pq", 9.2730370, 9.273039548131),
    ("p3_hlg", 9.3888988, 9.388899314517),
    ("p3_linear", 9.5354633, 9.535462855236),
    ("p3_2.2", 9.5224171, 9.522416819193),
    ("p3_2.4", 9.5137691, 9.513768647604),
    ("p3_1.8", 9.5454197, 9.545419466975),
];

/// `(primaries and curve, matrix of the original, derived matrix)`, both in double
/// precision. The original has matrices for more spaces, whose white is rounded otherwise
/// than the chromaticities from which `iqa` derives them.
const DERIVED: &[(&str, f64, f64)] = &[
    ("adobe_rgb_2.2", 9.586982486203, 9.586981752776),
    ("adobe_rgb_hlg", 9.490816318179, 9.490841461557),
    ("prophoto_rgb_1.8", 9.642115264687, 9.642125388814),
];

/// `(display, single precision, double precision)`: every display of the original.
const DISPLAYS: &[(&str, f64, f64)] = &[
    ("standard_4k", 9.6462374, 9.646237301261),
    ("standard_hdr_pq", 9.3632965, 9.363299936874),
    ("standard_hdr_hlg", 9.5504036, 9.550403425292),
    ("standard_hdr_linear", 9.6209354, 9.620935891856),
    ("standard_hdr_linear_dark", 9.6206722, 9.620671775660),
    ("standard_hdr_linear_zoom", 8.8842087, 8.884208710170),
    ("standard_fhd", 9.3717880, 9.371787500044),
    ("standard_hmd", 8.4538689, 8.453868471558),
    ("standard_phone", 9.7850094, 9.785008899058),
    ("sdr_4k_30", 9.6088095, 9.608808907189),
    ("sdr_fhd_24", 9.4346590, 9.434659342320),
    ("htc_vive_pro", 8.4024887, 8.402488683976),
    ("iphone_12_pro", 9.8584166, 9.858416908657),
    ("iphone_14_pro", 9.8553076, 9.855307456722),
    ("iphone_14_pro_vert", 9.8553076, 9.855307456722),
    ("iphone_14_pro_hdr", 9.8358364, 9.835836886631),
    ("iphone_14_pro_hdr_vert", 9.8358364, 9.835836886631),
    ("ipad_pro_12_9", 9.6808681, 9.680868397751),
    ("macbook_pro_16", 9.7129974, 9.712997446843),
    ("lg_oled_2017_sdr", 9.8048639, 9.804863405398),
    ("lg_oled_2017_hdr", 9.7744141, 9.774414245692),
    ("eizo_CG3146", 9.6221905, 9.622190220573),
    ("65inch_hdr_pq_4knit", 9.4219332, 9.421935740426),
    ("65inch_hdr_pq_2Knit", 9.3251095, 9.325101665958),
    ("65inch_hdr_pq_1Knit", 9.4739704, 9.473974311174),
    ("lg_oled_2026_hdr_pq", 9.4638033, 9.463805850250),
];

/// The generator prints twelve decimals. The rest is for the differences between the
/// `pow` of platforms, which PQ magnifies.
const DOUBLE_TOLERANCE: f64 = 1e-9;
const SINGLE_TOLERANCE: f64 = 2e-6;
/// The curve of PQ loses most of the digits of single precision.
const SINGLE_TOLERANCE_PQ: f64 = 3e-5;

fn display(
    primaries: Primaries,
    transfer: TransferFunction,
    peak: f64,
    [contrast, ambient, reflectivity, ppd]: [f64; 4],
) -> CvvdpDisplay {
    CvvdpDisplay::new(ColorSpace::new(primaries, transfer).unwrap(), peak, ppd)
        .and_then(|display| display.with_contrast(contrast))
        .and_then(|display| display.with_ambient_light(ambient))
        .and_then(|display| display.with_reflectivity(reflectivity))
        .unwrap()
}

/// A fixture, the display, the peak luminance that the images state, and their storage.
type Case<'a> = (&'a str, CvvdpDisplay, Option<f32>, Store);

/// The cases of [`GOLDENS`], as `CASES` in the generator has them.
fn case(name: &str) -> Case<'_> {
    use Primaries as P;
    use TransferFunction as T;
    let uhd = CvvdpDisplay::STANDARD_4K;
    let pq = CvvdpDisplay::STANDARD_HDR_PQ;
    let linear = CvvdpDisplay::STANDARD_HDR_LINEAR;
    let dark = CvvdpDisplay::STANDARD_HDR_LINEAR_DARK;
    let p3 = display(P::DISPLAY_P3, T::Srgb, 500.0, [2000.0, 100.0, 0.01, 60.0]);
    let bt2020 = display(P::BT2020, T::Bt709, 203.0, [1e3, 5.0, 0.005, 40.0]);
    let gamma = display(P::BT709, T::Gamma(2.2), 100.0, [100.0, 0.0, 0.005, 5.0]);
    let hlg_800 = display(P::BT2020, T::Hlg, 800.0, [1e5, 0.0, 0.005, 200.0]);
    let black = display(P::BT709, T::Linear, 300.0, [50.0, 500.0, 0.02, 30.0]);
    let dense = display(P::BT709, T::Srgb, 200.0, [1e3, 0.0, 0.005, 5000.0]);
    match name {
        "4k_8_bit" => ("full", uhd, None, EIGHT),
        "4k_float" => ("full", uhd, None, Store::Float),
        "4k_small" => ("small", uhd, None, SIXTEEN),
        "4k_tiny" => ("tiny", uhd, None, SIXTEEN),
        "hdr_pq_10_bit" => ("full", pq, None, TEN),
        "hdr_pq_small" => ("small", pq, None, TEN),
        "hdr_hlg_10_bit" => ("full", CvvdpDisplay::STANDARD_HDR_HLG, None, TEN),
        "hdr_linear_float" => ("full", linear, Some(2000.0), Store::Float),
        "hdr_linear_dark_16_bit" => ("full", dark, Some(400.0), SIXTEEN),
        "p3_500_12_bit" => ("full", p3, None, TWELVE),
        "bt2020_203_10_bit" => ("full", bt2020, None, TEN),
        "gamma_100_8_bit" => ("full", gamma, None, EIGHT),
        "hlg_800_12_bit" => ("full", hlg_800, None, TWELVE),
        "linear_black_float" => ("full", black, Some(300.0), Store::Float),
        "dense_16_bit" => ("full", dense, None, SIXTEEN),
        photo => (photo, uhd, None, EIGHT),
    }
}

/// The cases of [`COMBINATIONS`] and [`DERIVED`], on a display with `peak` and `room`.
fn combination(name: &str, peak: f64, room: [f64; 4]) -> Case<'_> {
    let (primaries, transfer) = name.rsplit_once('_').unwrap();
    let primaries = match primaries {
        "bt709" => Primaries::BT709,
        "bt2020" => Primaries::BT2020,
        "p3" => Primaries::DISPLAY_P3,
        "adobe_rgb" => adobe_rgb().primaries(),
        _ => prophoto_rgb().primaries(),
    };
    let transfer = match transfer {
        "srgb" => TransferFunction::Srgb,
        "pq" => TransferFunction::Pq,
        "hlg" => TransferFunction::Hlg,
        "linear" => TransferFunction::Linear,
        // `Bt709` is this power here. `BT.709` of the original has the sRGB curve instead.
        "2.4" => TransferFunction::Bt709,
        exponent => TransferFunction::Gamma(exponent.parse().unwrap()),
    };
    on_display(display(primaries, transfer, peak, room))
}

fn on_display(display: CvvdpDisplay) -> Case<'static> {
    let is_linear = display.color_space().transfer() == TransferFunction::Linear;
    ("full", display, is_linear.then_some(1000.0), TEN)
}

fn score((fixture, display, peak, store): Case) -> f64 {
    let color = display.color_space();
    let color = peak.map_or(color, |peak| lit(color, peak));
    Rgb16Pair::fixture("cvvdp", fixture).score(Metric::Cvvdp(display), color, store)
}

fn check(goldens: &[(&str, f64, f64)], case: impl Fn(&str) -> Case<'_>) {
    let double = goldens.iter().map(|&(name, _, double)| (name, double));
    check_goldens(double, DOUBLE_TOLERANCE, |name| score(case(name)));
    let is_pq = |name| case(name).1.color_space().transfer() == TransferFunction::Pq;
    let single = goldens.iter().map(|&(name, single, _)| (name, single));
    let (pq, other): (Vec<_>, Vec<_>) = single.partition(|&(name, _)| is_pq(name));
    check_goldens(pq, SINGLE_TOLERANCE_PQ, |name| score(case(name)));
    check_goldens(other, SINGLE_TOLERANCE, |name| score(case(name)));
}

#[test]
fn matches_the_authors_code_in_every_depth_and_color() {
    check(GOLDENS, case);
}

#[test]
fn matches_the_authors_code_for_every_curve_with_every_primaries() {
    check(COMBINATIONS, |name| {
        combination(name, 1500.0, [1e4, 50.0, 0.01, 60.0])
    });
}

#[test]
fn matches_the_authors_code_on_every_display() {
    check(DISPLAYS, |name| {
        on_display(CvvdpDisplay::named(name).unwrap())
    });
    let mut names: Vec<_> = CvvdpDisplay::names().collect();
    let mut goldens: Vec<_> = DISPLAYS.iter().map(|&(name, ..)| name).collect();
    names.sort();
    goldens.sort();
    assert_eq!(names, goldens);
}

#[test]
fn other_primaries_differ_from_the_authors_code_only_by_their_matrix() {
    let score = |name: &str| score(combination(name, 300.0, [1e3, 20.0, 0.005, 60.0]));
    let derived = DERIVED.iter().map(|&(name, _, derived)| (name, derived));
    check_goldens(derived, DOUBLE_TOLERANCE, score);
    let original = DERIVED.iter().map(|&(name, original, _)| (name, original));
    check_goldens(original, 1e-4, score);
}

const UHD: CvvdpDisplay = CvvdpDisplay::STANDARD_4K;

fn solid(value: f32, color: ColorSpace) -> Image<RgbF32> {
    Image::new(16, 16, vec![value; 16 * 16 * 3], color).unwrap()
}

#[test]
fn options_hold_the_display_they_are_given() {
    let phone = CvvdpDisplay::STANDARD_PHONE;
    assert_eq!(
        CvvdpOptions::new(UHD).with_display(phone),
        CvvdpOptions::new(phone)
    );
}

#[test]
fn a_new_display_is_in_a_dark_room() {
    let color = CvvdpDisplay::STANDARD_HDR_LINEAR.color_space();
    let new = CvvdpDisplay::new(color, 1500.0, 60.0).unwrap();
    assert_eq!(new.peak_luminance(), 1500.0);
    let (primaries, transfer) = (color.primaries(), color.transfer());
    assert_eq!(
        new,
        display(primaries, transfer, 1500.0, [1000.0, 0.0, 0.005, 60.0])
    );
}

#[test]
fn names_find_the_displays() {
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
    let ppd = UHD.pixels_per_degree();
    assert!((ppd - 75.402_449_345_163_05).abs() < 1e-9, "{ppd}");
    let of = CvvdpDisplay::pixels_per_degree_of;
    assert_eq!(of((3840, 2160), 30.0, 0.7472).unwrap(), ppd);
    for (resolution, diagonal, distance, option) in [
        ((3840, 0), 30.0, 0.7, "resolution"),
        ((0, 2160), 30.0, 0.7, "resolution"),
        ((3840, 2160), -30.0, 0.7, "diagonal_inches"),
        ((3840, 2160), 30.0, f64::INFINITY, "distance_meters"),
    ] {
        let result = of(resolution, diagonal, distance);
        assert!(
            matches!(result, Err(Error::InvalidOption { name, .. }) if name == option),
            "{result:?}",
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
            "{result:?}",
        );
    }
    let (nan, infinite) = (f64::NAN, f64::INFINITY);
    let contrast = [nan, infinite, -1.0, 1.0].map(|v| (UHD.with_contrast(v), "contrast"));
    let ambient = [nan, infinite, -1.0].map(|v| (UHD.with_ambient_light(v), "ambient_light"));
    let reflectivity = [nan, -0.1, 1.1].map(|v| (UHD.with_reflectivity(v), "reflectivity"));
    for (result, option) in contrast.into_iter().chain(ambient).chain(reflectivity) {
        assert!(
            matches!(result, Err(Error::OptionOutOfRange { name, .. }) if name == option),
            "{result:?}",
        );
    }
    for valid in [0.0, 1.0] {
        UHD.with_reflectivity(valid).unwrap();
    }
    // The luminance is that of the display, and the color must not state another.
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
fn linear_light_is_absolute() {
    let linear = CvvdpDisplay::STANDARD_HDR_LINEAR;
    let base = Content::gradient(40, 40);
    let pair = [&base, &base.with_noise(1, 20.0)];
    let score = |scale: f32, peak| {
        let color = lit(linear.color_space(), peak);
        let [a, b] = pair.map(|content| {
            let image = content.image::<Rgb8>(color);
            let samples = image.samples().iter().map(|&s| f32::from(s) * scale);
            Image::<RgbF32>::new(40, 40, samples.collect(), color).unwrap()
        });
        Metric::Cvvdp(linear).score(&a, &b).unwrap()
    };
    assert_eq!(score(1.0, 1.0), score(0.25, 4.0));
    assert_ne!(score(1.0, 1.0), score(1.0, 4.0));
}

#[test]
fn a_display_shows_nothing_beyond_its_range() {
    let score = |a, b| {
        let [a, b] = [a, b].map(|value| solid(value, ColorSpace::SRGB));
        Metric::Cvvdp(UHD).score(&a, &b).unwrap()
    };
    assert_eq!(score(1.0, 7.0), 10.0);
    assert_eq!(score(0.0, -7.0), 10.0);

    // The curves of PQ and HLG end at 0 and 1.
    for display in [
        CvvdpDisplay::STANDARD_HDR_PQ,
        CvvdpDisplay::STANDARD_HDR_HLG,
    ] {
        let [good, high, low] = [0.5, 1.01, -0.01].map(|v| solid(v, display.color_space()));
        for (a, b) in [(&good, &high), (&high, &good), (&good, &low)] {
            let result = Metric::Cvvdp(display).score(a, b);
            assert!(
                matches!(result, Err(Error::SampleOutOfRange { .. })),
                "{result:?}"
            );
        }
    }
}

/// The system gamma falls below 1 here, where the light of black is a division by zero.
#[test]
fn hlg_black_is_black_in_bright_light() {
    let bright_room = [1000.0, 1e5, 0.005, 60.0];
    let display = display(
        Primaries::BT2020,
        TransferFunction::Hlg,
        1001.0,
        bright_room,
    );
    let [black, stripes] = [0, 255].map(|level| {
        let stripes = |x, _| [if x % 8 < 4 { level } else { 0 }; 3];
        Content::new(32, 32, stripes).image::<Rgb8>(ColorSpace::BT2100_HLG)
    });
    let score = |a, b| Metric::Cvvdp(display).score::<Rgb8>(a, b).unwrap();
    assert_eq!(score(&black, &black), 10.0);
    // ColorVideoVDP 0.5.8 fails on black here. This is its score, in double precision, with
    // samples of 1e-9 in place of black.
    let score = score(&black, &stripes);
    assert!((score - 2.184_812_077_631).abs() < 1e-9, "{score}");
}

/// In a room this bright the system gamma of HLG is far below zero.
#[test]
fn light_that_overflows_is_refused() {
    let room = [1000.0, 1e300, 0.005, 60.0];
    let display = display(Primaries::BT2020, TransferFunction::Hlg, 2000.0, room);
    let [white, dark] = [1.0, 1e-30].map(|value| solid(value, ColorSpace::BT2100_HLG));
    for (a, b) in [(&white, &dark), (&dark, &white)] {
        let result = Metric::Cvvdp(display).score(a, b);
        assert!(
            matches!(result, Err(Error::UnsupportedColor { .. })),
            "{result:?}"
        );
    }
}

/// The blue primary is below the x axis, so blue has a negative luminance. The system gamma
/// of the original takes that of the BT.2020 primaries, which is never negative.
#[test]
fn hlg_is_scored_for_a_primary_of_negative_luminance() {
    let primaries = Primaries::new((0.7, 0.3), (0.2, 0.8), (0.1, -0.05), (0.3127, 0.3290)).unwrap();
    let color = ColorSpace::new(primaries, TransferFunction::Hlg).unwrap();
    let metric = Metric::Cvvdp(CvvdpDisplay::new(color, 1000.0, 60.0).unwrap());
    let solid = |rgb| Content::solid(8, 8, rgb).image::<Rgb8>(color);
    let (white, blue) = (solid([255; 3]), solid([0, 0, 255]));
    for (a, b) in [(&white, &blue), (&blue, &white)] {
        let score = metric.score(a, b).unwrap();
        assert!(score.is_finite() && score < 10.0, "{score}");
    }
}

#[test]
fn scores_can_fall_below_zero() {
    let display = CvvdpDisplay::STANDARD_HDR_PQ;
    let [yellow, blue] = [[255, 255, 0], [0, 0, 255]]
        .map(|rgb| Content::solid(32, 32, rgb).image::<Rgb8>(display.color_space()));
    let score = Metric::Cvvdp(display).score(&yellow, &blue).unwrap();
    assert!(score < 0.0, "{score}");
}
