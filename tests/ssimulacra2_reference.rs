//! Numerical cross-validation of `iqa::ssimulacra2` against the upstream
//! SSIMULACRA2 reference tool.
//!
//! Our FFI shim calls the vendored cloudinary `ComputeSSIMULACRA2`, so the metric
//! is canonical *by construction* — but the Rust wrapper adds steps a
//! property/relative test can't catch if they silently corrupt the number: sRGB
//! color tagging, `/255` normalization, interleaved→planar packing, and the SIMD
//! row-padding fill. This file pins the absolute values against the `ssimulacra2`
//! reference tool built from the **exact cloudinary source we vendor**
//! (`third_party/ssimulacra2/src`), on identical pixels.
//!
//! The version matters: SSIMULACRA2 changed numerically from 2.0 to **2.1** (April
//! 2023 — rescaled XYB and retuned weights), so a libjxl release old enough to
//! build self-contained (≤ v0.8.2, used for the butteraugli oracle) ships 2.0 and
//! scores these fixtures very differently (e.g. gradient_lo: 19.3 under 2.0 vs
//! 53.8 under our 2.1). The vendored submodule is the only oracle guaranteed to be
//! the same algorithm version our shim binds; its `ssimulacra2_main.cc` still
//! loads images through its own libjxl path (independent of our shim's
//! `MakeBundle`), so this remains a real cross-check.
//!
//! `ssimulacra2 original.png distorted.png` prints one line: the score (`-inf..100`,
//! 100 = identical). It loads images via libjxl's built-in PNM decoder, so binary
//! PPM (P6) — uncompressed RGB, read as nonlinear sRGB on both sides — lets
//! us feed both the metric and the reference the *same committed `.ppm` files*,
//! isolating exactly what our wrapper adds. (PPM, not PNG, because the reference
//! tool's PNG codec needs system libpng; its PNM reader is built in.)
//!
//! The committed [`GOLDENS`] were produced by `scripts/gen-ssimulacra2-goldens.sh`
//! (which builds the tool and prints this table). The fixtures are written by the
//! `#[ignore]`d [`write_ssimulacra2_fixtures`] below; if you regenerate them you
//! must regenerate the goldens too.
#![cfg(feature = "ssimulacra2")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Image, Srgb8, Srgb16, srgb8, srgb16};
use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};
use iqa::ssimulacra2;

/// Committed PPM fixtures live here, relative to the crate root.
const FIXTURE_DIR: &str = "tests/fixtures/ssimulacra2";

/// `(case, reference.ppm, distorted.ppm)`. SSIMULACRA2 is asymmetric, so the
/// reference-first order must match the `ssimulacra2 <original> <distorted>`
/// order used to generate the goldens.
const CASES: &[(&str, &str, &str)] = &[
    ("gradient_lo", "gradient_ref.ppm", "gradient_lo.ppm"),
    ("gradient_hi", "gradient_ref.ppm", "gradient_hi.ppm"),
    ("chroma_dist", "chroma_ref.ppm", "chroma_dist.ppm"),
    ("oddwidth_dist", "oddwidth_ref.ppm", "oddwidth_dist.ppm"),
    ("odd_rect", "odd_rect_ref.ppm", "odd_rect_dist.ppm"),
    ("sixteen_bit", "sixteen_bit_ref.ppm", "sixteen_bit_dist.ppm"),
];

/// Reference scores from the vendored `ssimulacra2` tool (SSIMULACRA 2.1, no params).
/// Regenerate with `scripts/gen-ssimulacra2-goldens.sh`.
const GOLDENS: &[(&str, f64)] = &[
    ("gradient_lo", 53.78061578),
    ("gradient_hi", -9.72360450),
    ("chroma_dist", 50.83180715),
    ("oddwidth_dist", 19.06314962),
    ("odd_rect", 33.55083830),
    ("sixteen_bit", 33.54039265),
];

/// About twice the largest difference measured, for compilers and targets not
/// measured. Most of it is not SIMD: libjxl's loader scales a sample by the `f32`
/// reciprocal of its maximum and we divide, which moves some inputs by one unit in
/// the last place, and SSIMULACRA2 amplifies that. With the tool's own pixels our
/// binding gives the goldens to all 8 digits. The rest is the SIMD target Highway
/// picks at run time. Largest |ours - golden| over the cases:
///
/// | Target                               | -O0    | optimized |
/// |--------------------------------------|--------|-----------|
/// | x86-64 AVX-512                       | 0.0059 | 0.0059    |
/// | x86-64 AVX2                          | 0.0059 | 0.0059    |
/// | x86-64 SSE4                          | 0.0050 | -         |
/// | x86-64 SSE2                          | 0.0050 | 0.0050    |
/// | aarch64 NEON, SVE2-128 (emulated)    | 0.0059 | 0.0059    |
const TOLERANCE: f64 = if cfg!(target_env = "msvc") {
    MSVC_TOLERANCE
} else {
    0.01
};

/// MSVC's `cbrtf` returns libjxl's one `cbrtf` constant (in `enc_xyb.cc`) one unit
/// in the last place above the correctly rounded value, which shifts every
/// converted sample (#83). Applying that one change on Linux gives all six scores
/// of the Windows CI job to 9 decimals. Largest |ours - golden|, and the case:
///
/// | Target                     | -O0                  | optimized            |
/// |----------------------------|----------------------|----------------------|
/// | Windows CI                 | 0.0143 `gradient_lo` | -                    |
/// | x86-64 AVX2, as described  | 0.0143 `gradient_lo` | 0.0143 `gradient_lo` |
/// | x86-64 SSE4, as described  | 0.0088 `gradient_lo` | -                    |
/// | x86-64 SSE2, as described  | 0.0088 `gradient_lo` | -                    |
///
/// The margin is smaller than above because this compiler is measured.
const MSVC_TOLERANCE: f64 = 0.02;

#[test]
fn matches_cloudinary_ssimulacra2() {
    // Scores every case before failing, so one run shows the whole spread of a
    // platform that is out of tolerance.
    let mut misses = Vec::new();
    for &(label, ref_ppm, dist_ppm) in CASES {
        let ours = score(ref_ppm, dist_ppm)
            .unwrap_or_else(|e| panic!("{label}: ssimulacra2 errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.9} cloudinary={golden:.6} (Δ={delta:.2e})");
        if delta > TOLERANCE || delta.is_nan() {
            misses.push(label);
        }
    }
    assert!(
        misses.is_empty(),
        "more than {TOLERANCE:e} from the reference: {misses:?}",
    );
}

/// Scores a committed fixture pair at the bit depth it was stored in.
fn score(ref_ppm: &str, dist_ppm: &str) -> iqa::Result<f64> {
    match (open(ref_ppm), open(dist_ppm)) {
        (DynamicImage::ImageRgb8(r), DynamicImage::ImageRgb8(d)) => {
            let rgb = |i: RgbImage| Image::srgb8(i.width(), i.height(), i.into_raw());
            ssimulacra2(&rgb(r)?, &rgb(d)?)
        }
        (DynamicImage::ImageRgb16(r), DynamicImage::ImageRgb16(d)) => {
            let rgb = |i: ImageBuffer<Rgb<u16>, Vec<u16>>| {
                Image::srgb16(i.width(), i.height(), i.into_raw())
            };
            ssimulacra2(&rgb(r)?, &rgb(d)?)
        }
        _ => panic!("{ref_ppm}, {dist_ppm}: not a pair of 8-bit or 16-bit PPMs"),
    }
}

fn open(name: &str) -> DynamicImage {
    let path = fixture_path(name);
    image::open(&path).unwrap_or_else(|e| {
        panic!(
            "open {}: {e}\n\
             Run `cargo test --features ssimulacra2 --test ssimulacra2_reference \
             write_ssimulacra2_fixtures -- --ignored` to (re)generate fixtures.",
            path.display(),
        )
    })
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name)
}

fn golden(label: &str) -> f64 {
    GOLDENS
        .iter()
        .find(|(l, _)| *l == label)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("no golden recorded for case `{label}`"))
}

// ---------------------------------------------------------------------------
// Fixture generation
// ---------------------------------------------------------------------------

/// The complete set of committed fixture images, by filename. Both the Rust test
/// and the reference `ssimulacra2` tool consume these exact files, so they are
/// the single source of truth. Distortions reuse the deterministic
/// `Fixture::distort` from `tests/common`. The 64x64 cases are vector-aligned
/// (no SIMD row padding); the 65x65 `oddwidth` pair and the 61x43 ones are
/// deliberately non-aligned to cross-validate the shim's padding fill against the
/// reference.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let gradient = Srgb8::base(64, 64);
    let chroma = srgb8(64, 64, chroma_sample);
    let oddwidth = Srgb8::base(65, 65);
    let odd_rect = srgb8(61, 43, chroma_sample);
    let sixteen_bit = srgb16(61, 43, chroma_sample16);
    vec![
        ("gradient_ref.ppm", ppm8(&Srgb8::base(64, 64))),
        ("gradient_lo.ppm", ppm8(&Srgb8::distort(&gradient, 10.0))),
        ("gradient_hi.ppm", ppm8(&Srgb8::distort(&gradient, 40.0))),
        ("chroma_ref.ppm", ppm8(&srgb8(64, 64, chroma_sample))),
        ("chroma_dist.ppm", ppm8(&Srgb8::distort(&chroma, 20.0))),
        ("oddwidth_ref.ppm", ppm8(&Srgb8::base(65, 65))),
        ("oddwidth_dist.ppm", ppm8(&Srgb8::distort(&oddwidth, 20.0))),
        ("odd_rect_ref.ppm", ppm8(&odd_rect)),
        ("odd_rect_dist.ppm", ppm8(&Srgb8::distort(&odd_rect, 20.0))),
        ("sixteen_bit_ref.ppm", ppm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.ppm",
            ppm16(&Srgb16::distort(&sixteen_bit, 20.0)),
        ),
    ]
}

/// Saturated vertical color bands with a mild vertical brightness ramp, so the
/// chroma fixture exercises the chromatic (X / B-Y) channels rather than luma
/// alone.
fn chroma_sample(x: u32, y: u32, c: usize) -> u8 {
    chroma(x, y, c).round() as u8
}

/// The same bands at 16 bits, keeping the precision [`chroma_sample`] rounds
/// away, so the low byte carries content.
fn chroma_sample16(x: u32, y: u32, c: usize) -> u16 {
    (chroma(x, y, c) * 257.0).round() as u16
}

fn chroma(x: u32, y: u32, c: usize) -> f64 {
    const PALETTE: [[u8; 3]; 8] = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
        [255, 128, 0],
        [128, 0, 255],
    ];
    let band = ((x / 8) % 8) as usize;
    let base = PALETTE[band][c] as f64;
    let scale = 0.7 + 0.3 * (y % 16) as f64 / 15.0;
    base * scale
}

/// A binary PPM (P6): uncompressed, and read identically by the `image` crate and
/// the reference, so neither side can disagree about the pixels.
fn ppm8(img: &Image<Srgb8>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n255\n", img.width(), img.height()).into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// The 16-bit form of [`ppm8`]; the format stores samples big-endian.
fn ppm16(img: &Image<Srgb16>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n65535\n", img.width(), img.height()).into_bytes();
    bytes.extend(img.samples().iter().flat_map(|s| s.to_be_bytes()));
    bytes
}

/// Rewrites the committed PPM fixtures from the deterministic generators above.
///
/// Ignored by default: it mutates checked-in files. Run it only to regenerate
/// fixtures, and regenerate the goldens afterwards via
/// `scripts/gen-ssimulacra2-goldens.sh`.
#[test]
#[ignore = "regenerates committed PPM fixtures; rerun scripts/gen-ssimulacra2-goldens.sh after"]
fn write_ssimulacra2_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR);
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for (name, bytes) in fixtures() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
    eprintln!("wrote {} fixtures to {}", fixtures().len(), dir.display());
}
