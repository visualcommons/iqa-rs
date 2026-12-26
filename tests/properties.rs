//! Universal property battery for full-reference IQA metrics.
//!
//! [`run_property_suite`] encodes the rules any correct full-reference metric
//! must satisfy regardless of its algorithm. Because [`Image`] is generic over
//! its pixel format, the battery is dispatched at compile time: the
//! [`property_matrix!`] macro instantiates the suite once per pixel format for
//! each metric. A new metric inherits the whole battery by adding one module.

// With no metric features enabled there is nothing to instantiate the suite
// for, leaving the import and macro below genuinely unused.
#![cfg_attr(
    not(any(
        feature = "psnr",
        feature = "ssim",
        feature = "dssim",
        feature = "ms-ssim",
        feature = "iw-ssim",
        feature = "psnr-hvs-m",
        feature = "ciede2000",
        feature = "delta-e-itp",
        feature = "pu21",
        feature = "cvvdp",
        feature = "ssimulacra2",
        feature = "butteraugli"
    )),
    allow(unused_imports, unused_macros)
)]

mod common;

use common::*;

/// Generates one `#[test]` per pixel format, each running the full property
/// suite for the given metric on that format, and one for the bit depths.
macro_rules! property_matrix {
    ($metric:ty) => {
        property_matrix!(
            $metric,
            Gray8, Gray16, GrayF32,
            GrayAlpha8, GrayAlpha16, GrayAlphaF32,
            Rgb8, Rgb16, RgbF32,
            Rgba8, Rgba16, RgbaF32,
        );

        #[test]
        fn declared_bit_depth() {
            run_bit_depth_suite::<$metric>();
        }
    };
    ($metric:ty, $($fmt:ident),+ $(,)?) => {
        $(
            #[test]
            #[allow(non_snake_case)]
            fn $fmt() {
                run_property_suite::<$fmt, $metric>();
            }
        )+
    };
}

#[cfg(feature = "psnr")]
mod psnr_rgb_averaged {
    use super::*;
    property_matrix!(PsnrRgbAvg);
}

#[cfg(feature = "psnr")]
mod psnr_luma709 {
    use super::*;
    property_matrix!(PsnrLuma);
}

#[cfg(feature = "psnr")]
mod psnr_luma {
    use super::*;
    property_matrix!(PsnrDeclaredLuma);
}

#[cfg(feature = "ssim")]
mod ssim_rgb_averaged {
    use super::*;
    property_matrix!(SsimRgbAvg);
}

#[cfg(feature = "ssim")]
mod ssim_luma709 {
    use super::*;
    property_matrix!(SsimLuma);
}

#[cfg(feature = "ssim")]
mod ssim_luma {
    use super::*;
    property_matrix!(SsimDeclaredLuma);
}

#[cfg(feature = "dssim")]
mod dssim_rgb_averaged {
    use super::*;
    property_matrix!(DssimRgbAvg);
}

#[cfg(feature = "dssim")]
mod dssim_luma709 {
    use super::*;
    property_matrix!(DssimLuma);
}

#[cfg(feature = "dssim")]
mod dssim_luma {
    use super::*;
    property_matrix!(DssimDeclaredLuma);
}

#[cfg(feature = "ms-ssim")]
mod ms_ssim_rgb_averaged {
    use super::*;
    property_matrix!(MsssimRgbAvg);
}

#[cfg(feature = "ms-ssim")]
mod ms_ssim_luma709 {
    use super::*;
    property_matrix!(MsssimLuma);
}

#[cfg(feature = "ms-ssim")]
mod ms_ssim_luma {
    use super::*;
    property_matrix!(MsssimDeclaredLuma);
}

#[cfg(feature = "iw-ssim")]
mod iw_ssim_rgb_averaged {
    use super::*;
    property_matrix!(IwssimRgbAvg);
}

#[cfg(feature = "iw-ssim")]
mod iw_ssim_luma709 {
    use super::*;
    property_matrix!(IwssimLuma);
}

#[cfg(feature = "iw-ssim")]
mod iw_ssim_luma {
    use super::*;
    property_matrix!(IwssimDeclaredLuma);
}

#[cfg(feature = "psnr-hvs-m")]
mod psnr_hvs_m_rgb_averaged {
    use super::*;
    property_matrix!(PsnrHvsMRgbAvg);
}

#[cfg(feature = "psnr-hvs-m")]
mod psnr_hvs_m_luma709 {
    use super::*;
    property_matrix!(PsnrHvsMLuma);
}

#[cfg(feature = "psnr-hvs-m")]
mod psnr_hvs_m_luma {
    use super::*;
    property_matrix!(PsnrHvsMDeclaredLuma);
}

#[cfg(feature = "ciede2000")]
mod ciede2000 {
    use super::*;
    property_matrix!(Ciede2000);
}

#[cfg(feature = "delta-e-itp")]
mod delta_e_itp_sdr {
    use super::*;
    property_matrix!(DeltaEItpSdr);
}

#[cfg(feature = "delta-e-itp")]
mod delta_e_itp_pq {
    use super::*;
    property_matrix!(DeltaEItpPq);
}

#[cfg(feature = "delta-e-itp")]
mod delta_e_itp_hlg {
    use super::*;
    property_matrix!(DeltaEItpHlg);
}

#[cfg(feature = "pu21")]
mod pu21_psnr_rgb_averaged_sdr {
    use super::*;
    property_matrix!(Pu21PsnrRgbSdr);
}

#[cfg(feature = "pu21")]
mod pu21_psnr_rgb_averaged_pq {
    use super::*;
    property_matrix!(Pu21PsnrRgbPq);
}

#[cfg(feature = "pu21")]
mod pu21_psnr_luminance_hlg {
    use super::*;
    property_matrix!(Pu21PsnrLuminanceHlg);
}

#[cfg(feature = "pu21")]
mod pu21_ssim_sdr {
    use super::*;
    property_matrix!(Pu21SsimSdr);
}

#[cfg(feature = "pu21")]
mod pu21_ssim_pq {
    use super::*;
    property_matrix!(Pu21SsimPq);
}

#[cfg(feature = "pu21")]
mod pu21_ssim_hlg {
    use super::*;
    property_matrix!(Pu21SsimHlg);
}

#[cfg(feature = "cvvdp")]
mod cvvdp_sdr {
    use super::*;
    property_matrix!(CvvdpSdr);
}

#[cfg(feature = "cvvdp")]
mod cvvdp_pq {
    use super::*;
    property_matrix!(CvvdpPq);
}

#[cfg(feature = "cvvdp")]
mod cvvdp_hlg {
    use super::*;
    property_matrix!(CvvdpHlg);
}

#[cfg(feature = "cvvdp")]
mod cvvdp_linear {
    use super::*;
    property_matrix!(CvvdpLinear);
}

#[cfg(feature = "ssimulacra2")]
mod ssimulacra2 {
    use super::*;
    property_matrix!(Ssim2);
}

#[cfg(feature = "butteraugli")]
mod butteraugli {
    use super::*;
    property_matrix!(Butteraugli);
}
