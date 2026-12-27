//! Numerical cross-validation of `iqa::cvvdp` against the authors' Python code,
//! ColorVideoVDP 0.5.8, <https://github.com/gfxdisp/ColorVideoVDP>.
//!
//! `scripts/gen-cvvdp-goldens.py` writes the committed 16-bit PPM fixtures, runs that
//! code on them, and prints the tables below. Every case has two scores: that
//! of the code as published, which computes in single precision, and that of the same
//! code in double precision. This crate computes in double precision, so it must match
//! the second closely, and the first as well as single precision allows.
#![cfg(feature = "cvvdp")]

mod common;

use std::path::Path;

use common::{Store, lit, score_color_case};
use iqa::{
    BitDepth, ColorSpace, CvvdpDisplay, CvvdpOptions, Primaries, Rgb16, RgbF32, TransferFunction,
    cvvdp,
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
/// precision: spaces of the original whose matrix `iqa` derives from the chromaticities.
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

/// The largest difference seen in 12,520 random pairs, given the same matrices, is 2e-5, or
/// 6e-4 for PQ, whose curve loses most of the digits of single precision.
fn single_tolerance(color: ColorSpace) -> f64 {
    if color.transfer() == TransferFunction::Pq {
        3e-5
    } else {
        2e-6
    }
}

#[derive(Clone, Copy)]
struct Case {
    fixture: &'static str,
    display: CvvdpDisplay,
    /// The peak luminance that the images state.
    peak: Option<f32>,
    store: Store,
}

fn score(case: Case) -> f64 {
    let ((size, reference), (_, distorted)) = (
        open(&format!("{}_ref.ppm", case.fixture)),
        open(&format!("{}_dist.ppm", case.fixture)),
    );
    let color = case.display.color_space();
    let color = case.peak.map_or(color, |peak| lit(color, peak));
    let options = CvvdpOptions::new(case.display);
    score_color_case(
        size,
        [&reference, &distorted],
        (color, case.store),
        |a, b| cvvdp::<Rgb16>(a, b, options),
        |a, b| cvvdp::<RgbF32>(a, b, options),
    )
}

fn custom(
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

/// The same as `CASES` in the generator.
fn cases() -> Vec<(&'static str, Case)> {
    let [eight, ten, twelve, sixteen] = [
        BitDepth::Eight,
        BitDepth::Ten,
        BitDepth::Twelve,
        BitDepth::Sixteen,
    ]
    .map(Store::Depth);
    let case = |fixture, display, peak, store| Case {
        fixture,
        display,
        peak,
        store,
    };
    use Primaries as P;
    use TransferFunction as T;
    let uhd = CvvdpDisplay::STANDARD_4K;
    let pq = CvvdpDisplay::STANDARD_HDR_PQ;
    let hlg = CvvdpDisplay::STANDARD_HDR_HLG;
    let linear = CvvdpDisplay::STANDARD_HDR_LINEAR;
    let dark = CvvdpDisplay::STANDARD_HDR_LINEAR_DARK;
    let p3 = custom(P::DISPLAY_P3, T::Srgb, 500.0, [2000.0, 100.0, 0.01, 60.0]);
    let bt2020 = custom(P::BT2020, T::Bt709, 203.0, [1e3, 5.0, 0.005, 40.0]);
    let gamma = custom(P::BT709, T::Gamma(2.2), 100.0, [100.0, 0.0, 0.005, 5.0]);
    let hlg_800 = custom(P::BT2020, T::Hlg, 800.0, [1e5, 0.0, 0.005, 200.0]);
    let black = custom(P::BT709, T::Linear, 300.0, [50.0, 500.0, 0.02, 30.0]);
    let dense = custom(P::BT709, T::Srgb, 200.0, [1e3, 0.0, 0.005, 5000.0]);
    vec![
        ("4k_8_bit", case("full", uhd, None, eight)),
        ("4k_float", case("full", uhd, None, Store::Float)),
        ("4k_small", case("small", uhd, None, sixteen)),
        ("4k_tiny", case("tiny", uhd, None, sixteen)),
        ("hdr_pq_10_bit", case("full", pq, None, ten)),
        ("hdr_pq_small", case("small", pq, None, ten)),
        ("hdr_hlg_10_bit", case("full", hlg, None, ten)),
        (
            "hdr_linear_float",
            case("full", linear, Some(2000.0), Store::Float),
        ),
        (
            "hdr_linear_dark_16_bit",
            case("full", dark, Some(400.0), sixteen),
        ),
        ("p3_500_12_bit", case("full", p3, None, twelve)),
        ("bt2020_203_10_bit", case("full", bt2020, None, ten)),
        ("gamma_100_8_bit", case("full", gamma, None, eight)),
        ("hlg_800_12_bit", case("full", hlg_800, None, twelve)),
        (
            "linear_black_float",
            case("full", black, Some(300.0), Store::Float),
        ),
        ("dense_16_bit", case("full", dense, None, sixteen)),
        ("photo_stream", case("../photos/stream", uhd, None, eight)),
        ("photo_fruit", case("../photos/fruit", uhd, None, eight)),
        ("photo_flower", case("../photos/flower", uhd, None, eight)),
        ("photo_stone", case("../photos/stone", uhd, None, eight)),
    ]
}

fn check(cases: Vec<(&'static str, Case)>, goldens: &[(&str, f64, f64)]) {
    assert_eq!(cases.len(), goldens.len());
    let mut misses = Vec::new();
    for ((name, case), &(label, single, double)) in cases.into_iter().zip(goldens) {
        assert_eq!(name, label);
        let ours = score(case);
        let deltas @ [d1, d2] = [(ours - single).abs(), (ours - double).abs()];
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!(
            "{name}: ours={ours:.12} authors={single:.7} (Δ={d1:.1e}), {double:.12} (Δ={d2:.1e})"
        );
        let tolerances = [
            single_tolerance(case.display.color_space()),
            DOUBLE_TOLERANCE,
        ];
        if deltas.iter().zip(tolerances).any(|(&d, t)| d > t) || ours.is_nan() {
            misses.push(name);
        }
    }
    assert!(misses.is_empty(), "further off than allowed: {misses:?}");
}

#[test]
fn matches_the_authors_code_for_every_depth_and_color() {
    check(cases(), GOLDENS);
}

#[test]
fn matches_the_authors_code_for_every_curve_with_every_primaries() {
    use TransferFunction as T;
    let mut cases = Vec::new();
    let mut labels = COMBINATIONS.iter().map(|&(label, ..)| label);
    for primaries in [Primaries::BT709, Primaries::BT2020, Primaries::DISPLAY_P3] {
        // `Bt709` is a power of 2.4 here. The color space `BT.709` of the original has the
        // sRGB curve instead.
        for transfer in [
            T::Srgb,
            T::Pq,
            T::Hlg,
            T::Linear,
            T::Gamma(2.2),
            T::Bt709,
            T::Gamma(1.8),
        ] {
            let case = Case {
                fixture: "full",
                display: custom(primaries, transfer, 1500.0, [1e4, 50.0, 0.01, 60.0]),
                peak: (transfer == T::Linear).then_some(1000.0),
                store: Store::Depth(BitDepth::Ten),
            };
            cases.push((labels.next().unwrap(), case));
        }
    }
    check(cases, COMBINATIONS);
}

/// The one difference in color from the original: it has a table of matrices for more
/// spaces, whose white is rounded otherwise than the chromaticities that `iqa` is given.
#[test]
fn other_primaries_differ_from_the_authors_code_only_by_their_matrix() {
    let d65 = (0.3127, 0.3290);
    let adobe = Primaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), d65).unwrap();
    let d50 = (0.3457, 0.3585);
    let prophoto =
        Primaries::new((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), d50).unwrap();
    let colors = [
        (adobe, TransferFunction::Gamma(2.2)),
        (adobe, TransferFunction::Hlg),
        (prophoto, TransferFunction::Gamma(1.8)),
    ];
    assert_eq!(colors.len(), DERIVED.len());
    for ((primaries, transfer), &(name, theirs, derived)) in colors.into_iter().zip(DERIVED) {
        let ours = score(Case {
            fixture: "full",
            display: custom(primaries, transfer, 300.0, [1e3, 20.0, 0.005, 60.0]),
            peak: None,
            store: Store::Depth(BitDepth::Ten),
        });
        assert!((ours - derived).abs() < DOUBLE_TOLERANCE, "{name}: {ours}");
        let difference = (ours - theirs).abs();
        assert!((1e-7..1e-4).contains(&difference), "{name}: {difference}");
    }
}

#[test]
fn matches_the_authors_code_on_every_display() {
    let shown = CvvdpDisplay::names().map(|name| {
        let display = CvvdpDisplay::named(name).unwrap();
        let linear = display.color_space().transfer() == TransferFunction::Linear;
        let case = Case {
            fixture: "full",
            display,
            peak: linear.then_some(1000.0),
            store: Store::Depth(BitDepth::Ten),
        };
        (name, case)
    });
    // The names are not in the same order.
    let mut shown: Vec<_> = shown.collect();
    let place = |name: &str| DISPLAYS.iter().position(|(label, ..)| *label == name);
    shown.sort_by_key(|(name, _)| place(name));
    check(shown, DISPLAYS);
}

fn open(name: &str) -> ((u32, u32), Vec<u16>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cvvdp")
        .join(name);
    let image = image::open(&path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .into_rgb16();
    (image.dimensions(), image.into_raw())
}
