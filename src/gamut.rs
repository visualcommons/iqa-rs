//! Conversions from the types of `gamut-core` 4.x.

use gamut_core as gamut;

use crate::color::{ColorSpace, RESERVED, SignalRange, UNSPECIFIED};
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
/// use gamut_core::{Dimensions, Gray8, ImageRef};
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
/// use gamut_core::{Bilevel, Dimensions, ImageRef};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Bilevel>::new(&[0; 4], Dimensions::new(1, 4)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail,E0277
/// use gamut_core::{Dimensions, ImageRef, Indexed8};
/// use iqa::{BitDepth, ColorSpace, ImageView};
///
/// let image = ImageRef::<Indexed8>::new(&[0; 4], Dimensions::new(1, 4)?)?;
/// ImageView::from_gamut_core_4(image, ColorSpace::SRGB, BitDepth::Eight)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// ```compile_fail,E0277
/// use gamut_core::{Cmyk8, Dimensions, ImageRef};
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
    /// use gamut_core::{Dimensions, ImageBuf, Rgb16};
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
/// use gamut_core::Cicp;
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
        let color = Self::from_cicp(cicp.color_primaries, cicp.transfer_characteristics)?;
        matrix(cicp.matrix_coefficients)?;
        let range = if cicp.full_range {
            SignalRange::Full
        } else {
            SignalRange::Limited
        };
        color.with_range(range)
    }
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
