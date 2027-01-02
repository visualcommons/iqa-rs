//! Every metric behind one type, with what each one promises.

use iqa::{ColorSpace, ImageView, PixelFormat, Primaries, TransferFunction};

/// A metric in one of its modes.
#[derive(Debug, Clone, Copy)]
pub enum Metric {
    #[cfg(feature = "psnr")]
    Psnr(iqa::PsnrMode),
    #[cfg(feature = "ssim")]
    Ssim(iqa::SsimMode),
    #[cfg(feature = "dssim")]
    Dssim(iqa::SsimMode),
    #[cfg(feature = "ms-ssim")]
    MsSsim(iqa::SsimMode),
    #[cfg(feature = "iw-ssim")]
    IwSsim(iqa::SsimMode),
    #[cfg(feature = "psnr-hvs-m")]
    PsnrHvsM(iqa::PsnrHvsMode),
    #[cfg(feature = "ciede2000")]
    Ciede2000,
    #[cfg(feature = "delta-e-itp")]
    DeltaEItp,
    #[cfg(feature = "pu21")]
    Pu21Psnr(iqa::Pu21PsnrMode),
    #[cfg(feature = "pu21")]
    Pu21Ssim,
    #[cfg(feature = "cvvdp")]
    Cvvdp(iqa::CvvdpDisplay),
    #[cfg(feature = "ssimulacra2")]
    Ssimulacra2,
    #[cfg(feature = "butteraugli")]
    Butteraugli,
}

/// What a metric promises for all images.
#[derive(Debug, Clone, Copy)]
pub struct Promise {
    /// The name that the metric gives itself in errors.
    pub name: &'static str,
    /// The score of two identical images.
    pub perfect: f64,
    /// Whether a higher score is a better one.
    pub higher_is_better: bool,
    /// Whether the order of the images makes no difference, to the last bit.
    pub symmetric: bool,
    /// The smallest width and height.
    pub min_side: u32,
}

impl Metric {
    #[rustfmt::skip]
    pub fn promise(self) -> Promise {
        let (name, perfect, higher_is_better, symmetric, min_side) = match self {
            #[cfg(feature = "psnr")]
            Self::Psnr(_)     => ("PSNR",        f64::INFINITY, true,  true,  1),
            #[cfg(feature = "ssim")]
            Self::Ssim(_)     => ("SSIM",        1.0,           true,  true,  11),
            #[cfg(feature = "dssim")]
            Self::Dssim(_)    => ("DSSIM",       0.0,           false, true,  11),
            #[cfg(feature = "ms-ssim")]
            Self::MsSsim(_)   => ("MS-SSIM",     1.0,           true,  true,  11),
            #[cfg(feature = "iw-ssim")]
            Self::IwSsim(_)   => ("IW-SSIM",     1.0,           true,  false, 11),
            #[cfg(feature = "psnr-hvs-m")]
            Self::PsnrHvsM(_) => ("PSNR-HVS-M",  f64::INFINITY, true,  true,  8),
            #[cfg(feature = "ciede2000")]
            Self::Ciede2000   => ("CIEDE2000",   0.0,           false, true,  1),
            #[cfg(feature = "delta-e-itp")]
            Self::DeltaEItp   => ("ΔE ITP",      0.0,           false, true,  1),
            #[cfg(feature = "pu21")]
            Self::Pu21Psnr(_) => ("PU21-PSNR",   f64::INFINITY, true,  true,  1),
            #[cfg(feature = "pu21")]
            Self::Pu21Ssim    => ("PU21-SSIM",   1.0,           true,  true,  1),
            #[cfg(feature = "cvvdp")]
            Self::Cvvdp(_)    => ("CVVDP",       10.0,          true,  false, 2),
            #[cfg(feature = "ssimulacra2")]
            Self::Ssimulacra2 => ("SSIMULACRA2", 100.0,         true,  false, 8),
            #[cfg(feature = "butteraugli")]
            Self::Butteraugli => ("Butteraugli", 0.0,           false, false, 8),
        };
        Promise { name, perfect, higher_is_better, symmetric, min_side }
    }

    /// Scores two images with the options that [`Metric`] does not hold at their defaults.
    pub fn score<'a, F: PixelFormat>(
        self,
        reference: impl Into<ImageView<'a, F>>,
        distorted: impl Into<ImageView<'a, F>>,
    ) -> iqa::Result<f64> {
        let (a, b) = (reference.into(), distorted.into());
        match self {
            #[cfg(feature = "psnr")]
            Self::Psnr(mode) => iqa::psnr(a, b, iqa::PsnrOptions::new().with_mode(mode)),
            #[cfg(feature = "ssim")]
            Self::Ssim(mode) => iqa::ssim(a, b, iqa::SsimOptions::new().with_mode(mode)),
            #[cfg(feature = "dssim")]
            Self::Dssim(mode) => iqa::dssim(a, b, iqa::DssimOptions::new().with_mode(mode)),
            #[cfg(feature = "ms-ssim")]
            Self::MsSsim(mode) => iqa::msssim(a, b, iqa::MsssimOptions::new().with_mode(mode)),
            #[cfg(feature = "iw-ssim")]
            Self::IwSsim(mode) => iqa::iwssim(a, b, iqa::IwssimOptions::new().with_mode(mode)),
            #[cfg(feature = "psnr-hvs-m")]
            Self::PsnrHvsM(mode) => {
                iqa::psnr_hvs_m(a, b, iqa::PsnrHvsOptions::new().with_mode(mode))
            }
            #[cfg(feature = "ciede2000")]
            Self::Ciede2000 => iqa::ciede2000(a, b, iqa::Ciede2000Options::default()),
            #[cfg(feature = "delta-e-itp")]
            Self::DeltaEItp => iqa::delta_e_itp(a, b, iqa::DeltaEItpOptions::default()),
            #[cfg(feature = "pu21")]
            Self::Pu21Psnr(mode) => {
                iqa::pu21_psnr(a, b, iqa::Pu21PsnrOptions::new().with_mode(mode))
            }
            #[cfg(feature = "pu21")]
            Self::Pu21Ssim => iqa::pu21_ssim(a, b, iqa::Pu21SsimOptions::default()),
            #[cfg(feature = "cvvdp")]
            Self::Cvvdp(display) => iqa::cvvdp(a, b, iqa::CvvdpOptions::new(display)),
            #[cfg(feature = "ssimulacra2")]
            Self::Ssimulacra2 => iqa::ssimulacra2(a, b),
            #[cfg(feature = "butteraugli")]
            Self::Butteraugli => iqa::butteraugli(a, b, iqa::ButteraugliOptions::default()),
        }
    }

    /// Whether `a` is a strictly better score than `b`.
    pub fn is_better(self, a: f64, b: f64) -> bool {
        if self.promise().higher_is_better {
            a > b
        } else {
            a < b
        }
    }

    /// Whether the metric blends images with alpha, rather than ignoring it.
    pub fn blends_alpha(self) -> bool {
        matches!(self.promise().name, "SSIMULACRA2" | "Butteraugli")
    }

    /// Whether the metric scores images in `color`, rather than refusing them.
    #[allow(unused_variables, reason = "a build may have only some of the metrics")]
    pub fn supports(self, color: ColorSpace) -> bool {
        let is_709 = color.primaries() == Primaries::BT709;
        let transfer = color.transfer();
        let is_hdr = matches!(transfer, TransferFunction::Pq | TransferFunction::Hlg);
        let is_linear = matches!(
            transfer,
            TransferFunction::Linear | TransferFunction::Gamma(1.0)
        );
        let is_lit = color.peak_luminance().is_some();
        match self {
            #[cfg(feature = "psnr")]
            Self::Psnr(mode) => mode != iqa::PsnrMode::Luma709 || is_709,
            #[cfg(feature = "ssim")]
            Self::Ssim(mode) => mode != iqa::SsimMode::Luma709 || is_709,
            #[cfg(feature = "dssim")]
            Self::Dssim(mode) => mode != iqa::SsimMode::Luma709 || is_709,
            #[cfg(feature = "ms-ssim")]
            Self::MsSsim(mode) => mode != iqa::SsimMode::Luma709 || is_709,
            #[cfg(feature = "iw-ssim")]
            Self::IwSsim(mode) => mode != iqa::SsimMode::Luma709 || is_709,
            #[cfg(feature = "psnr-hvs-m")]
            Self::PsnrHvsM(mode) => {
                !is_hdr && !is_linear && (mode != iqa::PsnrHvsMode::Luma709 || is_709)
            }
            #[cfg(feature = "ciede2000")]
            Self::Ciede2000 => !is_hdr,
            #[cfg(feature = "delta-e-itp")]
            Self::DeltaEItp => is_lit,
            #[cfg(feature = "pu21")]
            Self::Pu21Psnr(_) | Self::Pu21Ssim => is_lit,
            #[cfg(feature = "cvvdp")]
            Self::Cvvdp(display) => {
                let shown = display.color_space();
                let peak = color.peak_luminance().map(f64::from);
                let peak_fits = match transfer {
                    TransferFunction::Pq => true,
                    TransferFunction::Linear => is_lit,
                    _ => peak.is_none_or(|peak| peak == display.peak_luminance()),
                };
                (color.primaries(), transfer) == (shown.primaries(), shown.transfer()) && peak_fits
            }
            #[cfg(feature = "ssimulacra2")]
            Self::Ssimulacra2 => !is_hdr,
            // How HLG looks depends on the display.
            #[cfg(feature = "butteraugli")]
            Self::Butteraugli => transfer != TransferFunction::Hlg || is_lit,
        }
    }
}
