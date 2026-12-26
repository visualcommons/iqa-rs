//! Numerical cross-validation of `iqa::ssimulacra2` against the upstream
//! SSIMULACRA2 reference tool.
//!
//! Our FFI shim calls the vendored cloudinary `ComputeSSIMULACRA2`, so the metric
//! is canonical *by construction* — but the Rust wrapper adds steps a
//! property/relative test can't catch if they silently corrupt the number: color
//! tagging, `/255` normalization, interleaved→planar packing, and the SIMD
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
//! isolating exactly what our wrapper adds. PPM cannot declare a color and the tool
//! has no option for one, so those cases, and the ones with alpha, are PNG.
//!
//! The committed [`GOLDENS`] were produced by `scripts/gen-ssimulacra2-goldens.sh`
//! (which builds the tool and prints this table). The fixtures are written by the
//! `#[ignore]`d [`write_ssimulacra2_fixtures`] below; if you regenerate them you
//! must regenerate the goldens too.
#![cfg(feature = "ssimulacra2")]

mod common;

use std::path::{Path, PathBuf};

use common::{Fixture, Image, Rgb8, Rgb16, Rgba8, Rgba16, srgb8, srgb16, with_alpha_pattern};
use image::{DynamicImage, ImageBuffer, ImageEncoder, Pixel};
use iqa::{ColorSpace, PixelFormat, Primaries, TransferFunction, ssimulacra2};

/// Committed fixtures live here, relative to the crate root.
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

/// `(case, reference.png, distorted.png, color)`: files that declare a color, in
/// the only PNG chunks the tool reads besides ICC profiles: `cHRM` and `gAMA`.
/// Without `gAMA` it assumes the sRGB transfer function.
const COLOR_CASES: &[(&str, &str, &str, Chunks)] = &[
    ("p3", "p3_ref.png", "p3_dist.png", P3),
    ("adobe", "adobe_ref.png", "adobe_dist.png", ADOBE),
    ("bt2020", "bt2020_ref.png", "bt2020_dist.png", BT2020),
    (
        "prophoto",
        "prophoto_ref.png",
        "prophoto_dist.png",
        PROPHOTO,
    ),
    ("linear", "linear_ref.png", "linear_dist.png", LINEAR),
    ("alpha", "alpha_ref.png", "alpha_dist.png", Chunks::NONE),
    ("p3_alpha", "p3_alpha_ref.png", "p3_alpha_dist.png", P3),
];

/// The color chunks of a PNG, as the integers they store: 100,000 times the value.
#[derive(Clone, Copy)]
struct Chunks {
    /// White, red, green, and blue, each as x and y.
    chrm: Option<[u32; 8]>,
    /// The exponent from light to sample.
    gama: Option<u32>,
}

impl Chunks {
    const NONE: Self = Self {
        chrm: None,
        gama: None,
    };
}

const P3: Chunks = Chunks {
    chrm: Some([
        31_270, 32_900, 68_000, 32_000, 26_500, 69_000, 15_000, 6_000,
    ]),
    gama: None,
};
const ADOBE: Chunks = Chunks {
    chrm: Some([
        31_270, 32_900, 64_000, 33_000, 21_000, 71_000, 15_000, 6_000,
    ]),
    gama: Some(45_471),
};
const BT2020: Chunks = Chunks {
    chrm: Some([
        31_270, 32_900, 70_800, 29_200, 17_000, 79_700, 13_100, 4_600,
    ]),
    gama: Some(41_667),
};
/// Its white is D50.
const PROPHOTO: Chunks = Chunks {
    chrm: Some([34_570, 35_850, 73_470, 26_530, 15_960, 84_040, 3_660, 10]),
    gama: Some(55_556),
};
const LINEAR: Chunks = Chunks {
    chrm: BT2020.chrm,
    gama: Some(100_000),
};

impl Chunks {
    /// The color they declare, as a caller states it.
    fn color(self) -> ColorSpace {
        let real = |v: u32| f64::from(v) / 100_000.0;
        let primaries = self.chrm.map_or(Primaries::BT709, |c| {
            let xy = |i: usize| (real(c[i]), real(c[i + 1]));
            Primaries::new(xy(2), xy(4), xy(6), xy(0)).unwrap()
        });
        let transfer = match self.gama {
            None => TransferFunction::Srgb,
            Some(100_000) => TransferFunction::Linear,
            Some(gama) => TransferFunction::Gamma(1.0 / real(gama)),
        };
        ColorSpace::new(primaries, transfer).unwrap()
    }
}

/// Reference scores from the vendored `ssimulacra2` tool (SSIMULACRA 2.1, no params).
/// Regenerate with `scripts/gen-ssimulacra2-goldens.sh`.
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
];

/// About twice the largest difference measured, for compilers and targets not
/// measured. Most of it is not SIMD: libjxl's loader scales a sample by the `f32`
/// reciprocal of its maximum and we divide, which moves some inputs by one unit in
/// the last place, and SSIMULACRA2 amplifies that. With the tool's own pixels our
/// binding gives the goldens to all 8 digits. The rest is the SIMD target Highway
/// picks at run time. Largest |ours - golden| over [`CASES`]:
///
/// | Target                              | -O0    | optimized |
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

/// The same for [`COLOR_CASES`], about twice the largest difference measured. A CPU
/// without fused multiply-add rounds the color conversion differently, and the
/// darkest images amplify that most. Largest |ours - golden|, all in `prophoto` but
/// for the 0.0034 in `alpha`; "as described" is as for [`MSVC_TOLERANCE`]:
///
/// | Target                     | -O0    | optimized |
/// |----------------------------|--------|-----------|
/// | x86-64 AVX-512             | 0.0034 | 0.0034    |
/// | x86-64 AVX2                | 0.0034 | -         |
/// | x86-64 SSE4                | 0.0107 | -         |
/// | x86-64 SSE2                | 0.0107 | 0.0107    |
/// | x86-64 AVX2, as described  | 0.0023 | -         |
/// | x86-64 SSE2, as described  | 0.0121 | -         |
const COLOR_TOLERANCE: f64 = 0.025;

#[test]
fn matches_cloudinary_ssimulacra2() {
    // Scores every case before failing, so one run shows the whole spread of a
    // platform that is out of tolerance.
    let mut misses = Vec::new();
    let srgb = CASES
        .iter()
        .map(|&(l, r, d)| ((l, r, d, Chunks::NONE), TOLERANCE));
    let color = COLOR_CASES.iter().map(|&case| (case, COLOR_TOLERANCE));
    for ((label, reference, distorted, chunks), tolerance) in srgb.chain(color) {
        let ours = score(reference, distorted, chunks.color())
            .unwrap_or_else(|e| panic!("{label}: ssimulacra2 errored: {e}"));
        let golden = golden(label);

        let delta = (ours - golden).abs();
        // Captured by default; surfaces with `--nocapture` (or on failure).
        eprintln!("{label}: ours={ours:.9} cloudinary={golden:.6} (Δ={delta:.2e})");
        if delta > tolerance || delta.is_nan() {
            misses.push((label, tolerance));
        }
    }
    assert!(
        misses.is_empty(),
        "further from the reference than allowed: {misses:?}",
    );
}

/// Scores a committed fixture pair at the bit depth it was stored in.
fn score(reference: &str, distorted: &str, color: ColorSpace) -> iqa::Result<f64> {
    use DynamicImage::{ImageRgb8, ImageRgb16, ImageRgba8, ImageRgba16};
    match (open(reference), open(distorted)) {
        (ImageRgb8(r), ImageRgb8(d)) => score_as::<Rgb8, _>(r, d, color),
        (ImageRgb16(r), ImageRgb16(d)) => score_as::<Rgb16, _>(r, d, color),
        (ImageRgba8(r), ImageRgba8(d)) => score_as::<Rgba8, _>(r, d, color),
        (ImageRgba16(r), ImageRgba16(d)) => score_as::<Rgba16, _>(r, d, color),
        _ => panic!("{reference}, {distorted}: not a pair of 8-bit or 16-bit images"),
    }
}

fn score_as<F: PixelFormat, P: Pixel<Subpixel = F::Sample>>(
    reference: ImageBuffer<P, Vec<F::Sample>>,
    distorted: ImageBuffer<P, Vec<F::Sample>>,
    color: ColorSpace,
) -> iqa::Result<f64> {
    let image = |i: ImageBuffer<P, Vec<F::Sample>>| {
        Image::<F>::new(i.width(), i.height(), i.into_raw(), color)
    };
    ssimulacra2(&image(reference)?, &image(distorted)?)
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
    let gradient = Rgb8::base(64, 64);
    let chroma = srgb8(64, 64, chroma_sample);
    let oddwidth = Rgb8::base(65, 65);
    let odd_rect = srgb8(61, 43, chroma_sample);
    let sixteen_bit = srgb16(61, 43, chroma_sample16);
    let odd_rect_dist = Rgb8::distort(&odd_rect, 20.0);
    let sixteen_bit_dist = Rgb16::distort(&sixteen_bit, 20.0);
    // The distorted images also move the pattern, which distorts the alpha.
    let alpha8 = |img: &Image<Rgb8>, shift| {
        let samples = with_alpha_pattern(img.samples(), 61, shift, |a| a);
        Image::<Rgba8>::rgba8(61, 43, samples).unwrap()
    };
    let alpha16 = |img: &Image<Rgb16>, shift| {
        let samples = with_alpha_pattern(img.samples(), 61, shift, |a| u16::from(a) * 257);
        Image::<Rgba16>::rgba16(61, 43, samples).unwrap()
    };
    vec![
        ("gradient_ref.ppm", ppm8(&Rgb8::base(64, 64))),
        ("gradient_lo.ppm", ppm8(&Rgb8::distort(&gradient, 10.0))),
        ("gradient_hi.ppm", ppm8(&Rgb8::distort(&gradient, 40.0))),
        ("chroma_ref.ppm", ppm8(&srgb8(64, 64, chroma_sample))),
        ("chroma_dist.ppm", ppm8(&Rgb8::distort(&chroma, 20.0))),
        ("oddwidth_ref.ppm", ppm8(&Rgb8::base(65, 65))),
        ("oddwidth_dist.ppm", ppm8(&Rgb8::distort(&oddwidth, 20.0))),
        ("odd_rect_ref.ppm", ppm8(&odd_rect)),
        ("odd_rect_dist.ppm", ppm8(&Rgb8::distort(&odd_rect, 20.0))),
        ("sixteen_bit_ref.ppm", ppm16(&sixteen_bit)),
        (
            "sixteen_bit_dist.ppm",
            ppm16(&Rgb16::distort(&sixteen_bit, 20.0)),
        ),
        ("p3_ref.png", png8(&odd_rect, P3)),
        ("p3_dist.png", png8(&odd_rect_dist, P3)),
        ("adobe_ref.png", png8(&odd_rect, ADOBE)),
        ("adobe_dist.png", png8(&odd_rect_dist, ADOBE)),
        ("bt2020_ref.png", png16(&sixteen_bit, BT2020)),
        ("bt2020_dist.png", png16(&sixteen_bit_dist, BT2020)),
        ("prophoto_ref.png", png16(&sixteen_bit, PROPHOTO)),
        ("prophoto_dist.png", png16(&sixteen_bit_dist, PROPHOTO)),
        ("linear_ref.png", png16(&sixteen_bit, LINEAR)),
        ("linear_dist.png", png16(&sixteen_bit_dist, LINEAR)),
        ("alpha_ref.png", png8(&alpha8(&odd_rect, 0), Chunks::NONE)),
        (
            "alpha_dist.png",
            png8(&alpha8(&odd_rect_dist, 3), Chunks::NONE),
        ),
        ("p3_alpha_ref.png", png16(&alpha16(&sixteen_bit, 0), P3)),
        (
            "p3_alpha_dist.png",
            png16(&alpha16(&sixteen_bit_dist, 3), P3),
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
fn ppm8(img: &Image<Rgb8>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n255\n", img.width(), img.height()).into_bytes();
    bytes.extend_from_slice(img.samples());
    bytes
}

/// The 16-bit form of [`ppm8`]; the format stores samples big-endian.
fn ppm16(img: &Image<Rgb16>) -> Vec<u8> {
    let mut bytes = format!("P6\n{} {}\n65535\n", img.width(), img.height()).into_bytes();
    bytes.extend(img.samples().iter().flat_map(|s| s.to_be_bytes()));
    bytes
}

fn png8<F: PixelFormat<Sample = u8>>(img: &Image<F>, chunks: Chunks) -> Vec<u8> {
    let color = match F::CHANNELS.has_alpha() {
        true => image::ExtendedColorType::Rgba8,
        false => image::ExtendedColorType::Rgb8,
    };
    png(img.dimensions(), img.samples(), color, chunks)
}

fn png16<F: PixelFormat<Sample = u16>>(img: &Image<F>, chunks: Chunks) -> Vec<u8> {
    let color = match F::CHANNELS.has_alpha() {
        true => image::ExtendedColorType::Rgba16,
        false => image::ExtendedColorType::Rgb16,
    };
    // The encoder takes samples in native byte order.
    let bytes: Vec<u8> = img.samples().iter().flat_map(|s| s.to_ne_bytes()).collect();
    png(img.dimensions(), &bytes, color, chunks)
}

/// A PNG that declares its color with `chunks`.
fn png(
    (width, height): (u32, u32),
    samples: &[u8],
    color: image::ExtendedColorType,
    chunks: Chunks,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(samples, width, height, color)
        .unwrap();
    // The encoder writes neither chunk. They go right after the signature and the
    // `IHDR` chunk, which take 8 and 25 bytes.
    let mut extra = Vec::new();
    if let Some(chrm) = chunks.chrm {
        let data: Vec<u8> = chrm.iter().flat_map(|v| v.to_be_bytes()).collect();
        extra.extend(png_chunk(b"cHRM", &data));
    }
    if let Some(gama) = chunks.gama {
        extra.extend(png_chunk(b"gAMA", &gama.to_be_bytes()));
    }
    bytes.splice(33..33, extra);
    bytes
}

/// A PNG chunk: length, type, data, and the CRC-32 of the last two.
fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let body = [kind, data].concat();
    let crc = !body.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 * (c & 1))
        })
    });
    let length = u32::try_from(data.len()).unwrap();
    [&length.to_be_bytes()[..], &body, &crc.to_be_bytes()].concat()
}

/// Rewrites the committed fixtures from the deterministic generators above.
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
