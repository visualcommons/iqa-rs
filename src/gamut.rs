//! Conversions from the types of `gamut-core` 4.x.

use gamut_core_4 as gamut;

use crate::color::{ColorSpace, Primaries, SignalRange, TransferFunction};
use crate::error::{Error, Result};
use crate::format::{
    Gray8, Gray16, GrayAlpha8, GrayAlpha16, PixelFormat, Rgb8, Rgb16, Rgba8, Rgba16,
};
use crate::image::{BitDepth, ImageView};

mod private {
    pub trait Sealed {}
}

/// A `gamut-core` 4.x pixel type that [`ImageView::from_gamut_core_4`] accepts:
/// gray, gray with alpha, RGB, or RGBA, at 8 or 16 bits.
///
/// This trait is sealed; the crate defines every implementor.
///
/// # Examples
///
/// ```
/// use gamut_core_4::{Dimensions, Gray8, ImageRef};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Gray8>::new(&[0; 4], Dimensions::new(1, 4)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Bilevel images, palette indices, and CMYK do not compile, because their
/// samples are not light intensities:
///
/// ```compile_fail,E0277
/// use gamut_core_4::{Bilevel, Dimensions, ImageRef};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Bilevel>::new(&[0; 4], Dimensions::new(1, 4)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail,E0277
/// use gamut_core_4::{Dimensions, ImageRef, Indexed8};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Indexed8>::new(&[0; 4], Dimensions::new(1, 4)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail,E0277
/// use gamut_core_4::{Cmyk8, Dimensions, ImageRef};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Cmyk8>::new(&[0; 4], Dimensions::new(1, 1)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "iqa cannot score `gamut-core` images of `{Self}` pixels",
    note = "convert the image to gray or RGB, with or without alpha, first"
)]
pub trait GamutCore4Pixel: gamut::Pixel + private::Sealed {
    /// The format of this crate with the same layout and sample type.
    type Format: PixelFormat<Sample = <Self as gamut::Pixel>::Sample>;
}

macro_rules! pixels {
    ($($name:ident)+) => {$(
        impl private::Sealed for gamut::$name {}
        impl GamutCore4Pixel for gamut::$name {
            type Format = $name;
        }
    )+};
}

pixels!(Gray8 Gray16 GrayAlpha8 GrayAlpha16 Rgb8 Rgb16 Rgba8 Rgba16);

impl<'a, F: PixelFormat> ImageView<'a, F> {
    /// Borrows the samples of a `gamut-core` 4.x image. For an `ImageBuf`, pass
    /// `image.as_ref()`.
    ///
    /// `gamut` images carry neither color nor bit depth, so state both as the file
    /// or the decoder reports them. `bit_depth` is [`BitDepth::Eight`] for 8-bit
    /// images. 16-bit ones may hold fewer significant bits, in the low bits, but a
    /// decoder may also have scaled them up to all 16.
    ///
    /// The color is that of the decoded samples, which must be full-range RGB or
    /// gray, with alpha that is straight. To convert code points, see the
    /// `TryFrom<Cicp>` implementation of [`ColorSpace`].
    ///
    /// Needs the `gamut-core-4` feature.
    ///
    /// # Errors
    ///
    /// The same as for [`ImageView::new`] and [`ImageView::with_bit_depth`].
    ///
    /// # Examples
    ///
    /// ```
    /// use gamut_core_4::{Dimensions, ImageBuf, Rgb16};
    /// use iqa::{BitDepth, ColorSpace, ImageView};
    ///
    /// // As a decoder returns it: one 10-bit pixel.
    /// let decoded = ImageBuf::<Rgb16>::new(vec![512, 700, 1023], Dimensions::new(1, 1)?)?;
    /// let view =
    ///     ImageView::from_gamut_core_4(decoded.as_ref(), ColorSpace::BT2100_PQ, BitDepth::Ten)?;
    /// assert_eq!(view.samples(), [512, 700, 1023]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_gamut_core_4<P>(
        image: gamut::ImageRef<'a, P>,
        color_space: ColorSpace,
        bit_depth: BitDepth,
    ) -> Result<Self>
    where
        P: GamutCore4Pixel<Format = F>,
        F: PixelFormat<Sample = <P as gamut::Pixel>::Sample>,
    {
        Self::new(
            image.width(),
            image.height(),
            image.as_samples(),
            color_space,
        )?
        .with_bit_depth(bit_depth)
    }
}

/// Converts ITU-T H.273 code points. Needs the `gamut-core-4` feature.
///
/// Every code point must describe the samples that are scored, so only identity
/// matrix coefficients (0) and full range are accepted. A file that stores YCbCr or
/// limited-range samples states other values. If its decoder has converted them to
/// full-range RGB or gray, say so by replacing these two:
///
/// ```
/// use gamut_core_4::Cicp;
/// use iqa::{ColorSpace, Error};
///
/// // BT.2100 PQ, stored as limited-range YCbCr.
/// let stored = Cicp {
///     color_primaries: 9,
///     transfer_characteristics: 16,
///     matrix_coefficients: 9,
///     full_range: false,
/// };
/// assert!(ColorSpace::try_from(stored).is_err());
///
/// let decoded = Cicp { matrix_coefficients: 0, full_range: true, ..stored };
/// assert_eq!(ColorSpace::try_from(decoded)?, ColorSpace::BT2100_PQ);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// - [`Error::UnsupportedCodePoint`] if the primaries, transfer characteristics, or
///   matrix coefficients are unspecified, reserved, or have no counterpart here.
/// - [`Error::LimitedRange`] if the signal is not full-range.
impl TryFrom<gamut::Cicp> for ColorSpace {
    type Error = Error;

    fn try_from(cicp: gamut::Cicp) -> Result<Self> {
        let primaries = primaries(cicp.color_primaries)?;
        let transfer = transfer(cicp.transfer_characteristics)?;
        matrix(cicp.matrix_coefficients)?;
        let range = if cicp.full_range {
            SignalRange::Full
        } else {
            SignalRange::Limited
        };
        Self::new(primaries, transfer)?.with_range(range)
    }
}

const UNSPECIFIED: &str = "it means that the value is unspecified";
const RESERVED: &str = "it is reserved";

/// The primaries of a `ColourPrimaries` code point (H.273, table 2).
fn primaries(code: u16) -> Result<Primaries> {
    const D65: (f64, f64) = (0.3127, 0.3290);
    /// Illuminant C, as H.273 rounds it.
    const C: (f64, f64) = (0.310, 0.316);

    let refused = |reason| {
        Err(Error::UnsupportedCodePoint {
            name: "color primaries",
            code,
            reason,
        })
    };
    match code {
        1 => Ok(Primaries::BT709),
        2 => refused(UNSPECIFIED),
        4 => Primaries::new((0.67, 0.33), (0.21, 0.71), (0.14, 0.08), C),
        5 => Primaries::new((0.64, 0.33), (0.29, 0.60), (0.15, 0.06), D65),
        6 | 7 => Primaries::new((0.630, 0.340), (0.310, 0.595), (0.155, 0.070), D65),
        8 => Primaries::new((0.681, 0.319), (0.243, 0.692), (0.145, 0.049), C),
        9 => Ok(Primaries::BT2020),
        10 => Primaries::new((1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0 / 3.0, 1.0 / 3.0)),
        11 => Primaries::new(
            (0.680, 0.320),
            (0.265, 0.690),
            (0.150, 0.060),
            (0.314, 0.351),
        ),
        12 => Ok(Primaries::DISPLAY_P3),
        22 => Primaries::new((0.630, 0.340), (0.295, 0.605), (0.155, 0.077), D65),
        _ => refused(RESERVED),
    }
}

/// The function of a `TransferCharacteristics` code point (H.273, table 3).
fn transfer(code: u16) -> Result<TransferFunction> {
    let reason = match code {
        1 | 6 | 14 | 15 => return Ok(TransferFunction::Bt709),
        4 => return Ok(TransferFunction::Gamma(2.2)),
        5 => return Ok(TransferFunction::Gamma(2.8)),
        8 => return Ok(TransferFunction::Linear),
        13 => return Ok(TransferFunction::Srgb),
        16 => return Ok(TransferFunction::Pq),
        18 => return Ok(TransferFunction::Hlg),
        2 => UNSPECIFIED,
        // SMPTE ST 240, two logarithmic curves, xvYCC, BT.1361, and SMPTE ST 428-1.
        7 | 9..=12 | 17 => "no metric supports this transfer function",
        _ => RESERVED,
    };
    Err(Error::UnsupportedCodePoint {
        name: "transfer characteristics",
        code,
        reason,
    })
}

/// Checks that a `MatrixCoefficients` code point (H.273, table 4) means RGB.
fn matrix(code: u16) -> Result<()> {
    let reason = match code {
        0 => return Ok(()),
        2 => UNSPECIFIED,
        1 | 4..=17 => "it means that the samples are not RGB",
        _ => RESERVED,
    };
    Err(Error::UnsupportedCodePoint {
        name: "matrix coefficients",
        code,
        reason,
    })
}
