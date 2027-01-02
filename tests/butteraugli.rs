//! Butteraugli against the reference tool of libjxl, and its options.
//!
//! The metric is the vendored C++ itself. `scripts/gen-butteraugli-goldens.sh` builds
//! `butteraugli_main` of libjxl v0.8.2, which is that version, and runs it on the same
//! files, so the goldens check what `iqa` does around it: the color, the scaling of samples,
//! the packing of rows, and the default options.
#![cfg(feature = "butteraugli")]

mod common;

use common::{Content, Metric, check_goldens, fixture, has_fma, lit, score_fixture};
use iqa::{ButteraugliOptions, ColorSpace, Error, Primaries, Rgb8, TransferFunction, butteraugli};

/// What the tool prints as the 3-norm.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 1.997707),
    ("gradient_hi", 6.692956),
    ("solid_dist", 1.739091),
    ("chroma_dist", 2.272068),
    ("odd_rect", 2.254013),
    ("sixteen_bit", 2.254897),
    ("p3", 2.348288),
    ("gamma", 2.227296),
    ("bt2020", 2.297289),
    ("linear", 3.652895),
    ("pq", 9.704525),
    ("hlg", 5.882262),
    ("alpha", 46.398856),
    ("p3_alpha", 46.955530),
    ("pq_alpha", 116.682191),
    ("photo_stream", 0.303401),
    ("photo_fruit", 1.649006),
    ("photo_flower", 0.965117),
    ("photo_stone", 2.245625),
];

/// How far a distance may be from its golden, in sRGB and in
/// other colors, whose distances are up to 50 times as large. Each is at least twice
/// the largest difference measured on targets with fused multiply-add, of which up to
/// 5e-7 is that the tool prints 6 decimals:
///
/// | Target                  | Compiler             | sRGB      | other colors    |
/// |-------------------------|----------------------|-----------|-----------------|
/// | x86-64 AVX-512          | GCC -O3, Clang -O3   | 3.5e-7    | 1.2e-6          |
/// | x86-64 AVX2 (emulated)  | GCC -O0              | 3.4e-7    | 1.2e-6          |
/// | aarch64 NEON (emulated) | GCC -O2, Clang -O2   | 3.4e-7    | 1.2e-6          |
///
/// The -O3 builds had `-march=x86-64-v3`. `build.rs` passes `-ffp-contract=off`. Without
/// it, `pq_alpha` was 1.24e-5 off on aarch64.
const TOLERANCES: [f64; 2] = [2e-6, 3e-6];

/// The same without fused multiply-add, where every conversion and blur rounds
/// differently. Measured on x86-64 with SSE4 and with SSE2, at -O0: 2.13e-5
/// (`solid_dist`) and 3.25e-5 (`pq_alpha`). MSVC has these too, as its differences
/// have not been measured.
const LOOSE_TOLERANCES: [f64; 2] = [5e-5, 1e-4];

/// The fixture, its extension, and the color of a case that is not sRGB or has alpha.
/// `scripts/gen-butteraugli-goldens.sh` has the `--colorspace` and `--intensity_target`.
fn color_case(case: &str) -> Option<(&str, &str, ColorSpace)> {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    let gamma = new(Primaries::BT709, TransferFunction::Gamma(2.2));
    let bt2020 = new(Primaries::BT2020, TransferFunction::Bt709);
    let linear = new(Primaries::BT2020, TransferFunction::Linear);
    Some(match case {
        "p3" => ("odd_rect", "ppm", ColorSpace::DISPLAY_P3),
        "gamma" => ("odd_rect", "ppm", gamma),
        "bt2020" => ("sixteen_bit", "ppm", bt2020),
        "linear" => ("sixteen_bit", "ppm", linear),
        "pq" => ("sixteen_bit", "ppm", ColorSpace::BT2100_PQ),
        "hlg" => ("sixteen_bit", "ppm", lit(ColorSpace::BT2100_HLG, 1000.0)),
        "alpha" => ("alpha", "pam", ColorSpace::SRGB),
        "p3_alpha" => ("alpha", "pam", ColorSpace::DISPLAY_P3),
        "pq_alpha" => ("alpha", "pam", ColorSpace::BT2100_PQ),
        _ => return None,
    })
}

#[test]
fn matches_the_reference_tool() {
    let [srgb, other] = if has_fma() && !cfg!(target_env = "msvc") {
        TOLERANCES
    } else {
        LOOSE_TOLERANCES
    };
    let (colored, plain): (Vec<_>, Vec<_>) = GOLDENS
        .iter()
        .partition(|(case, _)| color_case(case).is_some());
    check_goldens(plain, srgb, |case| {
        score_fixture(
            Metric::Butteraugli,
            fixture("butteraugli", case, "ppm"),
            ColorSpace::SRGB,
        )
    });
    check_goldens(colored, other, |case| {
        let (name, extension, color) = color_case(case).unwrap();
        score_fixture(
            Metric::Butteraugli,
            fixture("butteraugli", name, extension),
            color,
        )
    });
}

/// The distance of one distorted pair.
fn distance(color: ColorSpace, opts: ButteraugliOptions) -> iqa::Result<f64> {
    let base = Content::gradient(35, 33);
    let [a, b] = [&base, &base.with_noise(1, 30.0)].map(|content| content.image::<Rgb8>(color));
    butteraugli(&a, &b, opts)
}

const DEFAULT: ButteraugliOptions = ButteraugliOptions::new();

/// The goldens have only the default options.
#[test]
fn every_option_reaches_libjxl() {
    let of = |opts| distance(ColorSpace::SRGB, opts).unwrap();
    let pnorms = [1.0, 3.0, 12.0].map(|pnorm| of(DEFAULT.with_pnorm(pnorm)));
    assert!(pnorms.is_sorted_by(|a, b| a < b), "{pnorms:?}");
    let default = of(DEFAULT);
    assert_eq!(default, pnorms[1]);
    assert!(of(DEFAULT.with_intensity_target(255.0)) > default);
    assert!(of(DEFAULT.with_hf_asymmetry(2.0)) > default);
}

#[test]
fn options_must_be_finite_and_positive() {
    for value in [0.0, -0.0, -80.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (option, opts) in [
            ("intensity_target", DEFAULT.with_intensity_target(value)),
            ("hf_asymmetry", DEFAULT.with_hf_asymmetry(value)),
            ("pnorm", DEFAULT.with_pnorm(value.into())),
        ] {
            let result = distance(ColorSpace::SRGB, opts);
            assert!(
                matches!(result, Err(Error::InvalidOption { name, .. }) if name == option),
                "{opts:?}: {result:?}",
            );
        }
    }
}

#[test]
fn the_luminance_is_stated_by_the_images_or_the_option() {
    let (srgb, pq, hlg) = (
        ColorSpace::SRGB,
        ColorSpace::BT2100_PQ,
        ColorSpace::BT2100_HLG,
    );
    for (color, nits) in [(srgb, 200.0), (hlg, 1000.0)] {
        let stated = distance(lit(color, nits), DEFAULT).unwrap();
        let option = |color, nits| distance(color, DEFAULT.with_intensity_target(nits));
        assert_eq!(stated, option(color, nits).unwrap());
        assert_eq!(stated, option(lit(color, nits), nits).unwrap());
        assert_ne!(stated, option(color, nits / 2.0).unwrap());
    }
    // SDR has the default of libjxl, and PQ a luminance of its own.
    for (color, nits) in [(srgb, 80.0), (pq, 10_000.0)] {
        let option = distance(color, DEFAULT.with_intensity_target(nits));
        assert_eq!(distance(color, DEFAULT).unwrap(), option.unwrap());
    }

    for (color, opts, text) in [
        (hlg, DEFAULT, "HLG needs the peak"),
        (pq, DEFAULT.with_intensity_target(80.0), "differs from"),
        (
            lit(srgb, 255.0),
            DEFAULT.with_intensity_target(80.0),
            "differs from",
        ),
    ] {
        let result = distance(color, opts);
        assert!(
            matches!(result, Err(Error::UnsupportedColor { reason, .. }) if reason.contains(text)),
            "{color:?}: {result:?}",
        );
    }
}
