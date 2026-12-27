//! `iqa` provides a single, ergonomic API over the patchwork of visual
//! quality assessment metrics available in the Rust ecosystem.
//!
//! Every metric takes two images, each an owned [`Image<F>`](Image) by reference
//! or a borrowed [`ImageView<F>`](ImageView). Comparing images that differ in
//! what their samples mean is a classic source of meaningless scores, so it
//! never happens silently:
//!
//! - The [`PixelFormat`] marker `F` fixes the channel layout and sample type.
//!   Both images must share it, or the call does not compile.
//! - Dimensions, significant bits ([`BitDepth`]), and [`ColorSpace`] are runtime
//!   values. Metrics compare them first and return a typed [`Error`] when they
//!   differ.
//!
//! The caller states the color; this crate never guesses it. The named
//! constructors, such as [`Image::srgb8`], mean sRGB, and [`Image::new`] takes
//! any [`ColorSpace`]. A metric refuses color it is not defined for with
//! [`Error::UnsupportedColor`]:
//!
//! | Metric | Accepts |
//! |---|---|
//! | PSNR, SSIM, DSSIM, MS-SSIM, IW-SSIM | Any color. The `Luma709` modes need BT.709 primaries |
//! | PSNR-HVS-M | SDR and gamma-encoded, so not PQ, HLG, or linear. Its `Luma709` mode needs BT.709 primaries |
//! | CIEDE2000 | SDR, so not PQ or HLG |
//! | ΔE ITP | PQ, and SDR and HLG with a known peak luminance |
//! | PU21-PSNR, PU21-SSIM | PQ, and SDR and HLG with a known peak luminance |
//! | CVVDP | The color of the display model: SDR, PQ, HLG, or linear with a known peak luminance |
//! | SSIMULACRA2 | SDR, so not PQ or HLG |
//! | Butteraugli | SDR, PQ, and HLG with a known peak luminance |
//!
//! PSNR and the SSIM family score samples as they are encoded. On PQ or HLG that
//! compares code values and is not a perceptual HDR score. PU21-PSNR and PU21-SSIM
//! compare light in a perceptually uniform encoding instead, and CVVDP the light that a
//! given display shows.
//!
//! SSIMULACRA2 and Butteraugli blend images with alpha on a dark and on a bright
//! background, as their reference tools do. The other metrics ignore alpha.
//!
//! Decoding external image formats into an [`Image`] is out of scope: callers
//! build one directly from a sample buffer.
//!
#![cfg_attr(feature = "psnr", doc = "```")]
#![cfg_attr(not(feature = "psnr"), doc = "```ignore")]
//! use iqa::{BitDepth, Error, Image, PsnrOptions, psnr};
//!
//! let ten_bit = |value| Image::srgb16(1, 1, vec![value; 3])?.with_bit_depth(BitDepth::Ten);
//! let score = psnr(&ten_bit(1023)?, &ten_bit(0)?, PsnrOptions::default())?;
//! assert_eq!(score, 0.0);
//!
//! let sixteen_bit = Image::srgb16(1, 1, vec![1023; 3])?;
//! assert!(matches!(
//!     psnr(&ten_bit(1023)?, &sixteen_bit, PsnrOptions::default()),
//!     Err(Error::BitDepthMismatch { .. })
//! ));
//! # Ok::<(), iqa::Error>(())
//! ```
//!
//! # Features
//!
//! Each metric is gated behind a Cargo feature:
//!
//! - `psnr` *(default)* — peak signal-to-noise ratio, a native implementation.
//! - `ssim` *(default)* — structural similarity index (SSIM), a native
//!   implementation.
//! - `dssim` *(default)* — structural dissimilarity, `(1 - SSIM) / 2`, a native
//!   implementation layered on `ssim` (which it enables).
//! - `ms-ssim` *(default)* — multi-scale SSIM (MS-SSIM), a native implementation
//!   that evaluates `ssim` over an image pyramid (and so enables `ssim`).
//! - `iw-ssim` *(opt-in)* — information content weighted SSIM (IW-SSIM, Wang &
//!   Li 2011), a native Laplacian-pyramid extension of MS-SSIM that pools
//!   `ssim`'s contrast-structure maps by a Gaussian-Scale-Mixture information
//!   weight (and so enables `ssim`). Part of it is a port of code that its authors
//!   publish without a license, so neither `default` nor `full` enables it. See
//!   `THIRD-PARTY-NOTICES.md`.
//! - `psnr-hvs-m` *(opt-in)* — PSNR-HVS-M (Ponomarenko et al. 2007), a native
//!   DCT-domain PSNR with a contrast-sensitivity function and contrast masking.
//!   It is a port of code that may not be used, rewritten, or adapted as the basis
//!   of a commercial product without its authors' permission, so neither `default`
//!   nor `full` enables it. See `THIRD-PARTY-NOTICES.md`.
//! - `ciede2000` *(default)* — CIEDE2000 (ΔE₀₀), a native implementation of the
//!   CIE's perceptual color difference in CIELAB (D65), mean-pooled.
//! - `delta-e-itp` *(default)* — ΔE ITP (ITU-R BT.2124), a native implementation of
//!   the ITU's color difference for HDR and SDR television, mean-pooled.
//! - `pu21` *(default)* — PU21-PSNR and PU21-SSIM (Mantiuk & Azimi 2021), native
//!   implementations of PSNR and SSIM for HDR and SDR, computed on light in a
//!   perceptually uniform encoding (and so enables `ssim`).
//! - `cvvdp` *(default)* — CVVDP (ColorVideoVDP, Mantiuk et al. 2024) for still images,
//!   a native implementation. It predicts the visible difference on a given display,
//!   for HDR and SDR, in just-objectionable differences (JOD).
//! - `ssimulacra2` *(default)* — SSIMULACRA2, bound via FFI to the vendored
//!   C++ reference. Enabling it requires the `third_party/` git submodules and
//!   a C++ toolchain; see the project README.
//! - `butteraugli` *(default)* — Butteraugli, bound via FFI to libjxl's
//!   vendored C++. Shares the same native build as `ssimulacra2`.
//!
//! One more feature is not a metric:
//!
//! - `gamut-core-4` *(opt-in)* — conversions from the types of `gamut-core` 4.x,
//!   which the decoders of the `gamut` crates return:
//!   `ImageView::from_gamut_core_4`, and `TryFrom<Cicp>` for [`ColorSpace`].

#![deny(missing_docs)]

mod color;
mod error;
mod format;
#[cfg(feature = "gamut-core-4")]
mod gamut;
mod image;

pub use color::{ColorSpace, Primaries, SignalRange, TransferFunction};
pub use error::{Error, Result};
pub use format::{
    Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32, PixelFormat, Rgb8, Rgb16,
    RgbF32, Rgba8, Rgba16, RgbaF32, Sample,
};
#[cfg(feature = "gamut-core-4")]
pub use gamut::GamutCore4Pixel;
pub use image::{BitDepth, Channels, Image, ImageView};

#[cfg(feature = "psnr")]
mod psnr;
#[cfg(feature = "psnr")]
pub use psnr::{PsnrMode, PsnrOptions, psnr};

#[cfg(feature = "ssim")]
mod ssim;
#[cfg(feature = "ssim")]
pub use ssim::{SsimMode, SsimOptions, ssim};

#[cfg(feature = "dssim")]
mod dssim;
#[cfg(feature = "dssim")]
pub use dssim::{DssimOptions, dssim};

#[cfg(feature = "ms-ssim")]
mod ms_ssim;
#[cfg(feature = "ms-ssim")]
pub use ms_ssim::{MsssimOptions, msssim};

#[cfg(feature = "iw-ssim")]
mod iw_ssim;
#[cfg(feature = "iw-ssim")]
pub use iw_ssim::{IwssimOptions, iwssim};

#[cfg(feature = "psnr-hvs-m")]
mod psnr_hvs_m;
#[cfg(feature = "psnr-hvs-m")]
pub use psnr_hvs_m::{PsnrHvsMode, PsnrHvsOptions, psnr_hvs_m};

#[cfg(feature = "ciede2000")]
mod ciede2000;
#[cfg(feature = "ciede2000")]
pub use ciede2000::{Ciede2000Options, ciede2000};

#[cfg(feature = "delta-e-itp")]
mod delta_e_itp;
#[cfg(feature = "delta-e-itp")]
pub use delta_e_itp::{DeltaEItpOptions, delta_e_itp};

#[cfg(feature = "pu21")]
mod pu21;
#[cfg(feature = "pu21")]
pub use pu21::{Pu21PsnrMode, Pu21PsnrOptions, Pu21SsimOptions, pu21_psnr, pu21_ssim};

#[cfg(feature = "cvvdp")]
mod cvvdp;
#[cfg(feature = "cvvdp")]
pub use cvvdp::{CvvdpDisplay, CvvdpOptions, cvvdp};

#[cfg(feature = "ssimulacra2")]
mod ssimulacra2;
#[cfg(feature = "ssimulacra2")]
pub use ssimulacra2::ssimulacra2;

#[cfg(feature = "butteraugli")]
mod butteraugli;
#[cfg(feature = "butteraugli")]
pub use butteraugli::{ButteraugliOptions, butteraugli};

// Compiles the Rust examples of both files as doctests. They use every default metric and
// `gamut-core`, so `cargo test` checks them only with these features, as CI does.
#[cfg(all(doctest, feature = "full", feature = "gamut-core-4"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

#[cfg(all(doctest, feature = "full", feature = "gamut-core-4"))]
#[doc = include_str!("../MIGRATION.md")]
struct MigrationExamples;
