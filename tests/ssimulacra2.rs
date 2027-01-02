//! SSIMULACRA2 against the reference tool.
//!
//! The metric is the vendored C++ itself. `scripts/gen-ssimulacra2-goldens.sh` builds the
//! tool from the same source and runs it on the same files, so this checks what `iqa` does
//! around it: the color, the scaling of samples, and the packing of rows.
#![cfg(feature = "ssimulacra2")]

mod common;

use common::{Content, Metric, check_goldens, fixture, has_fma, lit, score_fixture};
use iqa::{ColorSpace, Primaries, Rgb8, TransferFunction};

/// Scores that the tool prints.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 53.78061578),
    ("gradient_hi", -9.72360450),
    ("chroma_dist", 50.83180715),
    ("oddwidth_dist", 19.06314962),
    ("odd_rect", 33.55083830),
    ("sixteen_bit", 33.54039265),
    ("p3", 29.11994603),
    ("adobe", 27.00894923),
    ("bt2020", 18.42799383),
    ("prophoto", 20.61567632),
    ("linear", 36.67488300),
    ("alpha", -13.78623817),
    ("p3_alpha", -18.80655052),
    ("photo_stream", 91.49779387),
    ("photo_fruit", 76.93690500),
    ("photo_flower", 80.04541886),
    ("photo_stone", 56.41396514),
];

/// How far a score may be from its golden, in sRGB and in other colors.
/// The goldens come from an x86-64 CPU with fused multiply-add. On any CPU that has it,
/// the scores are the tool's own to all 8 digits it prints. The largest difference is
/// 4.1e-9, measured with GCC and Clang, at -O2 on aarch64 (NEON, emulated) and at -O3 on
/// x86-64 with `-march=x86-64-v3`, and with GCC at -O0 on x86-64 with AVX2 (emulated).
///
/// This holds only because `build.rs` passes `-ffp-contract=off`. Without it, compilers
/// may also fuse the multiplications and additions of code that does not use Highway,
/// which moved scores by up to 2.5e-3 with `-march=x86-64-v3` and by 9.9e-4 on aarch64.
const TOLERANCE: f64 = 1e-6;

/// The same without fused multiply-add. The rounding is then different in every
/// conversion and blur, in the reference tool as well, and the metric amplifies it.
/// About twice the largest difference measured, which is 0.0102 (`gradient_lo`) in
/// sRGB and 0.0104 (`prophoto`) in other colors, for both x86-64 SSE4 and
/// SSE2 at -O0.
const NO_FMA_TOLERANCE: f64 = 0.02;

/// The color that a PNG file declares in its `cHRM` and `gAMA` chunks, which the tool reads.
/// They hold 100,000 times each number.
fn declared_color(case: &str) -> Option<ColorSpace> {
    let d65 = (0.3127, 0.3290);
    let adobe = Primaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), d65).unwrap();
    let d50 = (0.3457, 0.3585);
    let prophoto =
        Primaries::new((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), d50).unwrap();
    let gamma = |stored: f64| TransferFunction::Gamma(100_000.0 / stored);
    let (primaries, transfer) = match case {
        "p3" | "p3_alpha" => (Primaries::DISPLAY_P3, TransferFunction::Srgb),
        "adobe" => (adobe, gamma(45_471.0)),
        "bt2020" => (Primaries::BT2020, gamma(41_667.0)),
        "prophoto" => (prophoto, gamma(55_556.0)),
        "linear" => (Primaries::BT2020, TransferFunction::Linear),
        "alpha" => (Primaries::BT709, TransferFunction::Srgb),
        _ => return None,
    };
    Some(ColorSpace::new(primaries, transfer).unwrap())
}

#[test]
fn matches_the_reference_tool() {
    let tolerance = if has_fma() {
        TOLERANCE
    } else {
        NO_FMA_TOLERANCE
    };
    check_goldens(GOLDENS.iter().copied(), tolerance, |case| {
        let (extension, color) = match declared_color(case) {
            Some(color) => ("png", color),
            None => ("ppm", ColorSpace::SRGB),
        };
        score_fixture(
            Metric::Ssimulacra2,
            fixture("ssimulacra2", case, extension),
            color,
        )
    });
}

#[test]
fn stated_luminance_does_not_change_the_score() {
    let base = Content::gradient(35, 33);
    let distorted = base.with_noise(1, 20.0);
    let [plain, bright] = [ColorSpace::SRGB, lit(ColorSpace::SRGB, 1000.0)].map(|color| {
        let [a, b] = [&base, &distorted].map(|content| content.image::<Rgb8>(color));
        Metric::Ssimulacra2.score(&a, &b).unwrap()
    });
    assert_eq!(plain, bright);
}
