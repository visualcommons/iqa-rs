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
//! Images of different formats do not compile:
//!
#![cfg_attr(feature = "psnr", doc = "```compile_fail,E0308")]
#![cfg_attr(not(feature = "psnr"), doc = "```ignore")]
//! use iqa::{Image, PsnrOptions, psnr};
//!
//! let rgb = Image::srgb8(1, 1, vec![0; 3])?;
//! let gray = Image::gray8(1, 1, vec![0])?;
//! psnr(&rgb, &gray, PsnrOptions::default())?;
//! # Ok::<(), iqa::Error>(())
//! ```
//!
//! # Features
//!
//! Each metric is behind a Cargo feature, and all but two are on by default: `psnr`, `ssim`,
//! `dssim`, `ms-ssim`, `ciede2000`, `delta-e-itp`, `pu21`, `cvvdp`, `ssimulacra2`, and
//! `butteraugli`. The last two compile C++ from the submodules of `third_party/`, which
//! takes a C++ toolchain.
//!
//! `iw-ssim` and `psnr-hvs-m` are ports of code without a license that permits every use, so
//! neither `default` nor `full` has them. `THIRD-PARTY-NOTICES.md` has their terms.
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
#[cfg(any(feature = "ssimulacra2", feature = "butteraugli"))]
mod native;
#[cfg(any(feature = "ms-ssim", feature = "iw-ssim"))]
mod scales;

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

// Compiles the example of the README.
#[cfg(all(doctest, feature = "psnr", feature = "ssimulacra2"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
