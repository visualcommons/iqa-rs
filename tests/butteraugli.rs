//! Butteraugli-specific black-box tests.
//!
//! The universal property battery lives in `tests/properties.rs`; this file
//! pins behaviour particular to Butteraugli (distance `0.0` for identical
//! images, lower-is-better ordering, the configurable options, and the 8x8
//! minimum). The whole file compiles to nothing unless the `butteraugli`
//! feature is enabled.
#![cfg(feature = "butteraugli")]

mod common;

use common::*;
use iqa::{ButteraugliOptions, ColorSpace, Error, Primaries, TransferFunction, butteraugli};

#[test]
fn identical_image_scores_zero() {
    let img = Rgb8::base(64, 64);
    assert_eq!(
        butteraugli(&img, &img, ButteraugliOptions::default()).unwrap(),
        0.0
    );
}

#[test]
fn extreme_float_samples_are_refused() {
    let new = |primaries, transfer| ColorSpace::new(primaries, transfer).unwrap();
    let hlg = ColorSpace::BT2100_HLG.with_peak_luminance(1000.0).unwrap();
    check_extreme_samples::<Butteraugli>(&[
        (ColorSpace::SRGB, 65_504.0),
        (ColorSpace::DISPLAY_P3, 107.1),
        (new(Primaries::BT709, TransferFunction::Bt709), 161.4),
        (new(Primaries::BT2020, TransferFunction::Linear), 65_504.0),
        (new(Primaries::BT709, TransferFunction::Gamma(4.0)), 15.99),
        (prophoto_rgb(), 473.9),
        (ColorSpace::BT2100_PQ, 1.0),
        (hlg, 1.0),
    ]);
}

#[test]
fn grayscale_input_is_accepted() {
    // Grayscale is replicated to R=G=B internally.
    let img = gray8(32, 32, |x, y| (x * 4 + y * 3) as u8);
    assert_eq!(
        butteraugli(&img, &img, ButteraugliOptions::default()).unwrap(),
        0.0
    );
}

#[test]
fn smallest_accepted_size_does_not_panic() {
    // 8x8 is the minimum; the reference aborts below it, so this guards the
    // boundary the shim enforces.
    let base = Rgb8::base(8, 8);
    assert_eq!(
        butteraugli(&base, &base, ButteraugliOptions::default()).unwrap(),
        0.0
    );
    let score = butteraugli(
        &base,
        &Rgb8::distort(&base, 30.0),
        ButteraugliOptions::default(),
    )
    .unwrap();
    assert!(score > 0.0 && score.is_finite(), "8x8 distorted: {score}");
}

#[test]
fn distance_grows_with_distortion() {
    let base = Rgb8::base(64, 64);
    let light = butteraugli(
        &base,
        &Rgb8::distort(&base, 6.0),
        ButteraugliOptions::default(),
    )
    .unwrap();
    let heavy = butteraugli(
        &base,
        &Rgb8::distort(&base, 60.0),
        ButteraugliOptions::default(),
    )
    .unwrap();
    assert!(
        0.0 < light && light < heavy,
        "light distortion {light} should be a smaller distance than heavy {heavy}"
    );
}

#[test]
fn larger_pnorm_strictly_increases_distance() {
    // The p-norm pooling is a power mean, strictly increasing in p whenever the
    // diffmap is non-constant (which a real distortion guarantees). Asserting a
    // *strict* ordering across three exponents is what catches a `pnorm` that is
    // silently ignored or hard-coded: with `>=`, a wrapper that pinned the
    // exponent at 3.0 would still pass, since equal values satisfy it.
    let base = Rgb8::base(64, 64);
    let dist = Rgb8::distort(&base, 30.0);
    let at =
        |pnorm| butteraugli(&base, &dist, ButteraugliOptions::new().with_pnorm(pnorm)).unwrap();
    let (one, three, twelve) = (at(1.0), at(3.0), at(12.0));
    assert!(
        one < three && three < twelve,
        "p-norm pooling not strictly increasing in p: p1={one}, p3={three}, p12={twelve}",
    );
}

#[test]
fn higher_intensity_target_increases_distance() {
    let base = Rgb8::base(64, 64);
    let dist = Rgb8::distort(&base, 30.0);
    let dim = butteraugli(
        &base,
        &dist,
        ButteraugliOptions::new().with_intensity_target(80.0),
    )
    .unwrap();
    let bright = butteraugli(
        &base,
        &dist,
        ButteraugliOptions::new().with_intensity_target(255.0),
    )
    .unwrap();
    assert!(bright > dim, "brighter target {bright} should exceed {dim}");
}

#[test]
fn dimension_mismatch_is_an_error() {
    let a = Rgb8::base(32, 32);
    let b = Rgb8::base(32, 24);
    assert!(matches!(
        butteraugli(&a, &b, ButteraugliOptions::default()),
        Err(Error::DimensionMismatch { .. }),
    ));
}

#[test]
fn images_below_8x8_are_rejected() {
    let tiny = Rgb8::base(7, 7);
    assert!(matches!(
        butteraugli(&tiny, &tiny, ButteraugliOptions::default()),
        Err(Error::ImageTooSmall(7, 7, 8)),
    ));
}

/// Asserts that `opts` is rejected with an error naming `option`, whatever the
/// images hold.
fn assert_option_rejected(option: &str, opts: ButteraugliOptions) {
    let base = Rgb8::base(32, 32);
    let dist = Rgb8::distort(&base, 30.0);
    let result = butteraugli(&base, &dist, opts);
    assert!(
        matches!(result, Err(Error::InvalidOption { name, .. }) if name == option),
        "{opts:?}: expected {option} to be rejected, got {result:?}",
    );
}

#[test]
fn invalid_intensity_target_is_rejected() {
    for intensity_target in [0.0, -0.0, -80.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_option_rejected(
            "intensity_target",
            ButteraugliOptions::new().with_intensity_target(intensity_target),
        );
    }
}

#[test]
fn invalid_hf_asymmetry_is_rejected() {
    for hf_asymmetry in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_option_rejected(
            "hf_asymmetry",
            ButteraugliOptions::new().with_hf_asymmetry(hf_asymmetry),
        );
    }
}

#[test]
fn invalid_pnorm_is_rejected() {
    for pnorm in [0.0, -0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_option_rejected("pnorm", ButteraugliOptions::new().with_pnorm(pnorm));
    }
}

#[test]
fn invalid_option_error_reports_the_value() {
    let img = Rgb8::base(16, 16);
    let opts = ButteraugliOptions::new().with_hf_asymmetry(-1.5);
    assert_eq!(
        butteraugli(&img, &img, opts).unwrap_err().to_string(),
        "invalid hf_asymmetry: -1.5, must be finite and greater than zero",
    );
}

#[test]
fn stated_peak_luminance_must_equal_the_intensity_target() {
    let srgb = Rgb8::base(16, 16);
    let bright = ColorSpace::SRGB.with_peak_luminance(255.0).unwrap();
    let img = Image::<Rgb8>::new(16, 16, srgb.samples().to_vec(), bright).unwrap();
    let at = |target| {
        let opts = ButteraugliOptions::new().with_intensity_target(target);
        butteraugli(&img, &img, opts)
    };
    assert_eq!(at(255.0).unwrap(), 0.0);
    assert!(matches!(at(80.0), Err(Error::UnsupportedColor { .. })));
}

/// The distance of one distorted pair declared as `color`.
fn distance_in(color: ColorSpace, opts: ButteraugliOptions) -> iqa::Result<f64> {
    let reference = Rgb8::base(35, 33);
    let distorted = Rgb8::distort(&reference, 30.0);
    butteraugli(
        &declared_as(&reference, color),
        &declared_as(&distorted, color),
        opts,
    )
}

#[test]
fn intensity_target_defaults_to_the_stated_luminance() {
    let default = ButteraugliOptions::default();
    assert_eq!(default.intensity_target, None);
    let set = |target| default.with_intensity_target(target);
    let hlg = ColorSpace::BT2100_HLG;
    for (plain, luminance) in [(ColorSpace::SRGB, 200.0), (hlg, 1000.0)] {
        let stated = plain.with_peak_luminance(luminance).unwrap();
        let score = distance_in(stated, default).unwrap();
        // The option means the same as the statement.
        assert_eq!(score, distance_in(plain, set(luminance)).unwrap());
        assert_eq!(score, distance_in(stated, set(luminance)).unwrap());
        assert_ne!(score, distance_in(plain, set(luminance / 2.0)).unwrap());
    }
    // SDR has libjxl's default, and PQ a luminance of its own.
    for (color, target) in [(ColorSpace::SRGB, 80.0), (ColorSpace::BT2100_PQ, 10_000.0)] {
        assert_eq!(
            distance_in(color, default).unwrap(),
            distance_in(color, set(target)).unwrap()
        );
    }
}

#[test]
fn hdr_needs_its_own_luminance() {
    let refused = |color, opts, text: &str| {
        let result = distance_in(color, opts);
        assert!(
            matches!(
                result,
                Err(Error::UnsupportedColor { metric: "Butteraugli", reason })
                    if reason.contains(text)
            ),
            "{color:?}: {result:?}"
        );
    };
    let default = ButteraugliOptions::default();
    refused(ColorSpace::BT2100_HLG, default, "HLG needs the peak");
    let sdr_target = default.with_intensity_target(80.0);
    refused(ColorSpace::BT2100_PQ, sdr_target, "differs from");
}

#[test]
fn colors_libjxl_cannot_convert_are_refused() {
    check_unconvertible_colors::<Butteraugli>();
}

#[test]
fn refusing_a_color_prints_nothing() {
    check_silent("colors_libjxl_cannot_convert_are_refused");
}

#[test]
fn converted_scores_ignore_row_padding() {
    check_row_padding::<Butteraugli>();
}

#[test]
fn hf_asymmetry_changes_the_distance() {
    // `hf_asymmetry` is the one tuning parameter the reference cross-validation
    // can't exercise (it pins only the defaults), so this is the sole guard that
    // it is wired through to libjxl at all. A distortion that injects new
    // high-frequency content is penalized more heavily as the asymmetry rises
    // above the neutral 1.0; a wrapper that dropped the parameter on the floor
    // (or hard-coded it) would return the same score for both.
    //
    // Only the >1.0 side is asserted: the pooled distance is *not* monotonic in
    // hf_asymmetry (1.0 sits near a local minimum, since the diffmap mixes added
    // and removed detail), so a value below 1.0 is deliberately not compared.
    let base = Rgb8::base(64, 64);
    let dist = Rgb8::distort(&base, 30.0);
    let neutral = butteraugli(
        &base,
        &dist,
        ButteraugliOptions::new().with_hf_asymmetry(1.0),
    )
    .unwrap();
    let weighted = butteraugli(
        &base,
        &dist,
        ButteraugliOptions::new().with_hf_asymmetry(2.0),
    )
    .unwrap();
    assert!(
        weighted > neutral,
        "raising hf_asymmetry 1.0->2.0 did not increase the penalty on new \
         high-frequency detail: neutral={neutral}, weighted={weighted}",
    );
}

#[test]
fn argument_order_matters() {
    // Butteraugli's masking is derived from the reference image, so the metric
    // is asymmetric: `d(a, b) != d(b, a)`. This pins that asymmetry directly --
    // a wrapper that accidentally symmetrized the metric (e.g. averaging both
    // directions, or feeding the same buffer to both planes) would collapse the
    // gap and fail. The complementary failure, silently *swapping* reference and
    // distorted, is caught by the reference goldens, which fix the direction:
    // the ~9% gap here is comfortably outside the 1% band that test allows.
    let reference = chroma_bands(64, 64);
    let distorted = Rgb8::distort(&reference, 25.0);
    let forward = butteraugli(&reference, &distorted, ButteraugliOptions::default()).unwrap();
    let backward = butteraugli(&distorted, &reference, ButteraugliOptions::default()).unwrap();
    assert!(
        (forward - backward).abs() > 0.01 * forward,
        "expected an order-dependent (asymmetric) distance, got \
         forward={forward}, backward={backward}",
    );
}

#[test]
fn grayscale_equals_replicated_rgb() {
    // A grayscale image reaches the metric by replicating its single channel to
    // R=G=B (in `ImageView::to_rgb_f32_normalized`). Feeding an sRGB image whose
    // three channels already hold that same gray value must therefore produce a
    // *bit-identical* packed buffer, and so a bit-identical score. This pins the
    // grayscale-expansion path end to end; a transposed or mis-strided
    // replication would diverge from the explicit RGB build.
    let gray_ref = gray8(48, 40, gray_pattern);
    let gray_dist = Gray8::distort(&gray_ref, 18.0);
    let rgb_ref = replicate_gray(&gray_ref);
    let rgb_dist = replicate_gray(&gray_dist);

    let gray_score = butteraugli(&gray_ref, &gray_dist, ButteraugliOptions::default()).unwrap();
    let rgb_score = butteraugli(&rgb_ref, &rgb_dist, ButteraugliOptions::default()).unwrap();
    assert_eq!(
        gray_score.to_bits(),
        rgb_score.to_bits(),
        "grayscale score {gray_score} differs from the replicated-RGB score {rgb_score}",
    );
}

#[test]
fn score_is_invariant_to_bit_depth() {
    // The normalization in `ImageView::to_rgb_f32_normalized` scales by the
    // declared depth's full scale (255 for 8-bit, 65535 for 16-bit). The shared
    // fixtures scale the 8-bit design domain by exactly 257 to reach 16-bit, so
    // 255*257 == 65535: the *same* content at either depth must normalize to the
    // (essentially) same floats and score the same. A normalization that used a
    // fixed full scale of 255 for 16-bit would inflate the input ~257x and shift the
    // score by orders of magnitude -- this catches that. Not bit-exact: like
    // libjxl, it multiplies by the rounded `1/255` or `1/65535`, so the two differ in
    // the last place, and the metric's nonlinearities amplify it slightly. Hence the
    // small tolerance.
    //
    // The width is deliberately odd, so the native image always carries SIMD row
    // padding -- this also exercises the shim's padding initialization (a buggy,
    // uninitialized padding is what first surfaced through this invariant). That
    // failure mode is heap-state dependent and so not reliably caught by a value
    // assertion in a warm test run; the durable guard is the shim itself.
    let ref8 = Rgb8::base(41, 40);
    let dist8 = Rgb8::distort(&ref8, 20.0);
    let ref16 = Rgb16::base(41, 40);
    let dist16 = Rgb16::distort(&ref16, 20.0);

    let score8 = butteraugli(&ref8, &dist8, ButteraugliOptions::default()).unwrap();
    let score16 = butteraugli(&ref16, &dist16, ButteraugliOptions::default()).unwrap();
    let tol = 3e-3 + 0.02 * score8;
    assert!(
        (score8 - score16).abs() <= tol,
        "8-bit ({score8}) and 16-bit ({score16}) scores for identical content \
         diverged by more than {tol}",
    );
}

/// Mid-key gray ramp, kept clear of clipping so the largest distortion the
/// suite applies never needs clamping (mirrors the design domain in `common`).
fn gray_pattern(x: u32, y: u32) -> u8 {
    (96 + ((x * 2 + y * 3) % 64)) as u8
}

/// Expands a grayscale fixture into an sRGB image with R=G=B set to the gray
/// value, the explicit form of the metric's internal replication.
fn replicate_gray(gray: &iqa::Image<Gray8>) -> iqa::Image<Rgb8> {
    let (w, h) = gray.dimensions();
    let samples = gray.samples();
    srgb8(w, h, |x, y, _| {
        samples[y as usize * w as usize + x as usize]
    })
}

/// Saturated vertical color bands: a strongly chromatic reference so the
/// asymmetry it induces in Butteraugli's masking is large enough to assert on.
fn chroma_bands(width: u32, height: u32) -> Rgb8Img {
    const PALETTE: [[u8; 3]; 4] = [[255, 10, 10], [10, 255, 10], [10, 10, 255], [240, 240, 10]];
    srgb8(width, height, |x, _, c| PALETTE[((x / 8) % 4) as usize][c])
}

type Rgb8Img = iqa::Image<Rgb8>;
