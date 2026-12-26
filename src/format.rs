//! Pixel-format marker types and the [`PixelFormat`] trait.
//!
//! A *pixel format* bundles two properties, channel layout and sample type,
//! into a single zero-sized marker type ([`Rgb8`], [`GrayF32`], ...).
//! [`Image`](crate::Image) and [`ImageView`](crate::ImageView) are generic over
//! that marker, so both properties are part of an image's type, and a metric
//! requires its two inputs to share them: comparing an 8-bit image with a
//! 16-bit one, or a color image with a grayscale one, does not compile.
//!
//! What cannot be known at compile time is checked at run time instead: the
//! dimensions, the significant bits, and the [`ColorSpace`](crate::ColorSpace).

use crate::image::{BitDepth, Channels};

mod private {
    /// Seals [`super::Sample`] and [`super::PixelFormat`] so that the set of
    /// valid sample types and pixel formats stays closed and curated.
    pub trait Sealed {}
}

/// A raw image sample type: [`u8`], [`u16`], or [`f32`].
///
/// This trait is sealed; the crate defines every implementor.
pub trait Sample: Copy + Into<f64> + private::Sealed + 'static {
    /// The bit depth an image of this sample type has unless it declares fewer
    /// significant bits.
    const BIT_DEPTH: BitDepth;
}

impl private::Sealed for u8 {}
impl Sample for u8 {
    const BIT_DEPTH: BitDepth = BitDepth::Eight;
}

impl private::Sealed for u16 {}
impl Sample for u16 {
    const BIT_DEPTH: BitDepth = BitDepth::Sixteen;
}

impl private::Sealed for f32 {}
impl Sample for f32 {
    const BIT_DEPTH: BitDepth = BitDepth::Float;
}

/// A compile-time description of how an [`Image`](crate::Image)'s pixels are
/// laid out in memory.
///
/// Every implementor is a zero-sized marker type. It says nothing about color,
/// which is the image's [`ColorSpace`](crate::ColorSpace).
///
/// In the formats with an alpha channel, alpha is *straight* (unassociated): the
/// color samples are not multiplied by it. Divide premultiplied samples, which
/// OpenEXR files usually hold, by their alpha first. Alpha is a linear share of
/// coverage from zero to full scale, whatever the transfer function.
///
/// This trait is sealed; the crate defines every valid format.
pub trait PixelFormat: private::Sealed + Copy + 'static {
    /// The storage sample type: [`u8`], [`u16`], or [`f32`].
    type Sample: Sample;
    /// Channel layout.
    const CHANNELS: Channels;
}

/// Defines a zero-sized pixel-format marker and its [`PixelFormat`] impl.
macro_rules! pixel_format {
    ($(#[$doc:meta])* $name:ident, $sample:ty, $channels:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name;

        impl private::Sealed for $name {}
        impl PixelFormat for $name {
            type Sample = $sample;
            const CHANNELS: Channels = $channels;
        }
    };
}

pixel_format!(
    /// [`u8`] grayscale, one channel per pixel.
    Gray8,
    u8,
    Channels::Gray
);
pixel_format!(
    /// [`u16`] grayscale, one channel per pixel.
    Gray16,
    u16,
    Channels::Gray
);
pixel_format!(
    /// [`f32`] grayscale, one channel per pixel.
    GrayF32,
    f32,
    Channels::Gray
);
pixel_format!(
    /// [`u8`] grayscale with straight alpha, two channels per pixel (gray, alpha).
    GrayAlpha8,
    u8,
    Channels::GrayAlpha
);
pixel_format!(
    /// [`u16`] grayscale with straight alpha, two channels per pixel (gray, alpha).
    GrayAlpha16,
    u16,
    Channels::GrayAlpha
);
pixel_format!(
    /// [`f32`] grayscale with straight alpha, two channels per pixel (gray, alpha).
    GrayAlphaF32,
    f32,
    Channels::GrayAlpha
);
pixel_format!(
    /// [`u8`] RGB, three channels per pixel (R, G, B).
    Rgb8,
    u8,
    Channels::Rgb
);
pixel_format!(
    /// [`u16`] RGB, three channels per pixel (R, G, B).
    Rgb16,
    u16,
    Channels::Rgb
);
pixel_format!(
    /// [`f32`] RGB, three channels per pixel (R, G, B).
    RgbF32,
    f32,
    Channels::Rgb
);
pixel_format!(
    /// [`u8`] RGB with straight alpha, four channels per pixel (R, G, B, A).
    Rgba8,
    u8,
    Channels::Rgba
);
pixel_format!(
    /// [`u16`] RGB with straight alpha, four channels per pixel (R, G, B, A).
    Rgba16,
    u16,
    Channels::Rgba
);
pixel_format!(
    /// [`f32`] RGB with straight alpha, four channels per pixel (R, G, B, A).
    RgbaF32,
    f32,
    Channels::Rgba
);
