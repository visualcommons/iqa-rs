//! PSNR-HVS-M, by Ponomarenko et al. (2007): PSNR of DCT coefficients, weighted by contrast
//! sensitivity and reduced by contrast masking.
//!
//! This follows the authors' `psnrhvsm.m`. Daala's `tools/dump_psnrhvs.c` weights the
//! coefficients with another matrix, so its scores differ.
//!
//! # License
//!
//! This file is a port of `psnrhvsm.m`, Copyright (c) 2006 Nikolay Ponomarenko, all
//! rights reserved. Its header permits use for educational and research purposes, and
//! says that it "shall not be used, rewritten, or adapted as the basis of a commercial
//! software or hardware product without first obtaining permission of the authors".
//! That applies to this file too, although the rest of the crate is MIT OR Apache-2.0.
//! The `psnr-hvs-m` feature is therefore not in `default` or `full`. The full notice is
//! in `THIRD-PARTY-NOTICES.md`.

use std::f64::consts::PI;

use crate::color::{ColorSpace, TransferFunction};
use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::image::ImageView;

/// The metric's name in errors.
const METRIC: &str = "PSNR-HVS-M";

/// Side length of the (square) DCT block.
const BLOCK: usize = 8;

/// An 8x8 block of samples or DCT coefficients, or a table for one. Indexed
/// `[vertical][horizontal]`.
type Block = [[f64; BLOCK]; BLOCK];

/// Contrast-sensitivity weight of each coefficient (`CSFCof` in `psnrhvsm.m`).
#[rustfmt::skip]
const CSF_COF: Block = [
    [1.608443, 2.339554, 2.573509, 1.608443, 1.072295, 0.643377, 0.504610, 0.421887],
    [2.144591, 2.144591, 1.838221, 1.354478, 0.989811, 0.443708, 0.428918, 0.467911],
    [1.838221, 1.979622, 1.608443, 1.072295, 0.643377, 0.451493, 0.372972, 0.459555],
    [1.838221, 1.513829, 1.169777, 0.887417, 0.504610, 0.295806, 0.321689, 0.415082],
    [1.429727, 1.169777, 0.695543, 0.459555, 0.378457, 0.236102, 0.249855, 0.334222],
    [1.072295, 0.735288, 0.467911, 0.402111, 0.317717, 0.247453, 0.227744, 0.279729],
    [0.525206, 0.402111, 0.329937, 0.295806, 0.249855, 0.212687, 0.214459, 0.254803],
    [0.357432, 0.279729, 0.270896, 0.262603, 0.229778, 0.257351, 0.249855, 0.259950],
];

/// Masking weight of each coefficient (`MaskCof` in `psnrhvsm.m`).
#[rustfmt::skip]
const MASK_COF: Block = [
    [0.390625, 0.826446, 1.000000, 0.390625, 0.173611, 0.062500, 0.038447, 0.026874],
    [0.694444, 0.694444, 0.510204, 0.277008, 0.147929, 0.029727, 0.027778, 0.033058],
    [0.510204, 0.591716, 0.390625, 0.173611, 0.062500, 0.030779, 0.021004, 0.031888],
    [0.510204, 0.346021, 0.206612, 0.118906, 0.038447, 0.013212, 0.015625, 0.026015],
    [0.308642, 0.206612, 0.073046, 0.031888, 0.021626, 0.008417, 0.009426, 0.016866],
    [0.173611, 0.081633, 0.033058, 0.024414, 0.015242, 0.009246, 0.007831, 0.011815],
    [0.041649, 0.024414, 0.016437, 0.013212, 0.009426, 0.006830, 0.006944, 0.009803],
    [0.019290, 0.011815, 0.011080, 0.010412, 0.007972, 0.010000, 0.009426, 0.010203],
];

/// Which signal PSNR-HVS-M is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PsnrHvsMode {
    /// Computed independently for the R, G, and B channels, with the masked
    /// errors pooled across channels into a single perceptual MSE.
    ///
    /// The luma CSF/masking tables are applied to each channel; for grayscale
    /// images this is simply the single-channel metric.
    #[default]
    RgbAveraged,
    /// Computed on Rec.709 luma (`0.2126 R + 0.7152 G + 0.0722 B`).
    ///
    /// For grayscale images the gray channel is treated as luma directly.
    /// Requires BT.709 primaries.
    Luma709,
    /// Luma weighted for the declared primaries.
    ///
    /// The weights are those of ITU-R BT.709 or BT.2020 for these primaries, and
    /// otherwise the luminance of each primary: for Display P3,
    /// `0.2290 R + 0.6917 G + 0.0793 B`. They apply to the samples as encoded. For
    /// grayscale images the gray channel is treated as luma directly.
    Luma,
}

impl PsnrHvsMode {
    /// The luma weights of this mode, or `None` if it does not use luma.
    fn luma_weights(self, color: ColorSpace, metric: &'static str) -> Result<Option<[f64; 3]>> {
        match self {
            Self::RgbAveraged => Ok(None),
            Self::Luma => Ok(Some(color.primaries().luma_weights())),
            Self::Luma709 => color.luma709_weights(metric).map(Some),
        }
    }
}

/// Options controlling a PSNR-HVS-M computation.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct PsnrHvsOptions {
    /// The signal PSNR-HVS-M is computed over.
    pub mode: PsnrHvsMode,
}

impl PsnrHvsOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: PsnrHvsMode::RgbAveraged,
        }
    }

    /// Sets the signal PSNR-HVS-M is computed over.
    pub const fn with_mode(mut self, mode: PsnrHvsMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the PSNR-HVS-M (in decibels) between `reference` and `distorted`.
///
/// Returns [`f64::INFINITY`] when the two images are pixel-identical. Each image
/// must be at least 8x8 (one DCT block).
///
/// # License
///
/// This is a port of the authors' `psnrhvsm.m`, whose license permits educational and
/// research use. It may not be used, rewritten, or adapted as the basis of a commercial
/// software or hardware product without first obtaining the authors' permission. The
/// `psnr-hvs-m` feature is therefore off by default. The full notice is in
/// `THIRD-PARTY-NOTICES.md`.
///
/// # Partial blocks
///
/// Where a side is not a multiple of 8, the up to 7 columns at the right and rows
/// at the bottom that fill no block are ignored, as in the reference. A difference
/// there does not change the score.
///
/// # Assumed input
///
/// - **Value range:** 0 to 255, as the authors' `psnrhvsm.m` states (Ponomarenko et
///   al., *"On Between-Coefficient Contrast Masking of DCT Basis Functions"*,
///   VPQM 2007). Samples of any other bit depth are scaled to it first.
/// - **Encoding:** SDR and gamma-encoded. Both tables follow from the example
///   luminance quantization table of JPEG (ITU-T T.81, table K.1), whose steps are
///   for such samples: the weights are 25.735 divided by it, and the masking
///   weights the square of 10 divided by it. PQ, HLG, and linear samples are
///   refused.
/// - **Color:** any primaries. The reference takes one plane; the modes say how a
///   color image becomes one or more.
/// - **Viewing conditions:** the reference states none.
/// - **Alpha** is ignored.
///
/// # Errors
///
/// - [`Error::DimensionMismatch`],
///   [`Error::BitDepthMismatch`], or
///   [`Error::ColorMismatch`] if the images differ
///   in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`] for PQ, HLG, and
///   linear samples, `Gamma(1.0)` included, and in the `Luma709` mode if the
///   primaries are not those of BT.709.
/// - [`Error::ImageTooSmall`] if either dimension is
///   below 8 pixels.
///
/// # Examples
///
/// ```
/// use iqa::{Image, PsnrHvsOptions, psnr_hvs_m};
///
/// let reference = Image::srgb8(8, 8, vec![128; 8 * 8 * 3])?;
/// let distorted = Image::srgb8(8, 8, vec![130; 8 * 8 * 3])?;
/// let score = psnr_hvs_m(&reference, &distorted, PsnrHvsOptions::default())?;
/// assert!(score > 0.0);
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn psnr_hvs_m<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: PsnrHvsOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let color = reference.color_space();
    check_transfer(color.transfer())?;
    let luma = opts.mode.luma_weights(color, METRIC)?;
    reference.check_min_size(BLOCK as u32)?;

    let sources: Vec<Source> = match luma {
        None => (0..reference.color_channels())
            .map(Source::Channel)
            .collect(),
        Some(weights) => vec![Source::Luma(weights)],
    };
    // The tables are for 8-bit samples.
    let scale = 255.0 / reference.max_value();
    let basis = dct_basis();
    let (width, height) = reference.dimensions();
    let blocks = (width as usize / BLOCK) * (height as usize / BLOCK) * sources.len();

    let mut error = 0.0;
    for source in sources {
        for y in (0..=height - BLOCK as u32).step_by(BLOCK) {
            for x in (0..=width - BLOCK as u32).step_by(BLOCK) {
                let [r, d] = [&reference, &distorted].map(|image| source.block(image, x, y, scale));
                error += block_error(&r, &d, &basis);
            }
        }
    }

    // Infinite if there is no error.
    let mse = error / (blocks * BLOCK * BLOCK) as f64;
    Ok(10.0 * (255.0 * 255.0 / mse).log10())
}

/// Fails for samples whose steps are not those of an SDR display signal, which is
/// what the CSF and masking tables weigh.
fn check_transfer(transfer: TransferFunction) -> Result<()> {
    let reason = match transfer {
        TransferFunction::Pq | TransferFunction::Hlg => {
            "its tables are for SDR; PQ and HLG samples are not supported"
        }
        TransferFunction::Linear | TransferFunction::Gamma(1.0) => {
            "its tables are for gamma-encoded samples; linear ones are not supported"
        }
        _ => return Ok(()),
    };
    Err(Error::UnsupportedColor {
        metric: METRIC,
        reason,
    })
}

/// What a block is read from: a color channel, or luma.
#[derive(Clone, Copy)]
enum Source {
    Channel(usize),
    Luma([f64; 3]),
}

impl Source {
    /// The block whose first pixel is `(x, y)`, multiplied by `scale`.
    fn block<F: PixelFormat>(self, image: &ImageView<'_, F>, x: u32, y: u32, scale: f64) -> Block {
        let mut block = Block::default();
        for (y, row) in (y..).zip(&mut block) {
            for (x, value) in (x..).zip(row) {
                *value = scale
                    * match self {
                        Self::Channel(c) => image.sample_at(x, y, c),
                        Self::Luma(weights) => image.luma_at(x, y, weights),
                    };
            }
        }
        block
    }
}

/// The sum of the squared errors of the coefficients of a block, masked and weighted.
fn block_error(reference: &Block, distorted: &Block, basis: &Block) -> f64 {
    let (r, d) = (dct(reference, basis), dct(distorted, basis));
    let mask = maskeff(reference, &r).max(maskeff(distorted, &d));
    let mut sum = 0.0;
    for k in 0..BLOCK {
        for l in 0..BLOCK {
            let mut error = (r[k][l] - d[k][l]).abs();
            // Nothing masks the mean of the block.
            if (k, l) != (0, 0) {
                error = (error - mask / MASK_COF[k][l]).max(0.0);
            }
            sum += (error * CSF_COF[k][l]).powi(2);
        }
    }
    sum
}

/// The matrix `C` of the orthonormal DCT-II, which transforms a block to `C · block · Cᵀ`
/// like `dct2` of MATLAB.
fn dct_basis() -> Block {
    let n = BLOCK as f64;
    std::array::from_fn(|k| {
        let scale = if k == 0 { 1.0 / n } else { 2.0 / n }.sqrt();
        std::array::from_fn(|x| scale * (PI * (2.0 * x as f64 + 1.0) * k as f64 / (2.0 * n)).cos())
    })
}

/// The DCT of `block`, given the matrix `c` of [`dct_basis`].
fn dct(block: &Block, c: &Block) -> Block {
    let columns: Block = std::array::from_fn(|k| {
        std::array::from_fn(|x| (0..BLOCK).map(|y| c[k][y] * block[y][x]).sum())
    });
    std::array::from_fn(|k| {
        std::array::from_fn(|l| (0..BLOCK).map(|x| columns[k][x] * c[l][x]).sum())
    })
}

/// How strongly a block masks errors, given its samples and coefficients (`maskeff` in
/// `psnrhvsm.m`): the weighted energy of the coefficients but the first, times the variance
/// within the four quadrants relative to that of the whole block.
fn maskeff(samples: &Block, coefficients: &Block) -> f64 {
    let mut energy = 0.0;
    for k in 0..BLOCK {
        for l in 0..BLOCK {
            if (k, l) != (0, 0) {
                energy += coefficients[k][l].powi(2) * MASK_COF[k][l];
            }
        }
    }

    let whole = vari(samples.as_flattened());
    if whole == 0.0 {
        return 0.0;
    }
    let quadrant = |y: usize, x: usize| {
        let samples: [f64; 16] = std::array::from_fn(|i| samples[y + i / 4][x + i % 4]);
        vari(&samples)
    };
    let quadrants = quadrant(0, 0) + quadrant(0, 4) + quadrant(4, 4) + quadrant(4, 0);
    (energy * quadrants / whole).sqrt() / 32.0
}

/// The sample variance times the number of values (`vari` in `psnrhvsm.m`).
fn vari(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let squares: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
    squares * n / (n - 1.0)
}
