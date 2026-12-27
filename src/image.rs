//! The image types accepted by every metric.
//!
//! [`Image`] owns its samples and [`ImageView`] borrows them; metrics take
//! either. Both are generic over a [`PixelFormat`] marker, so channel layout
//! and sample type are part of their type and a mismatch does not compile.
//! Dimensions, significant bits, and [`ColorSpace`] are runtime values, which
//! every metric compares before it computes anything.
//!
//! Converting external image formats (PNG, decoded video frames, ...) is
//! deliberately out of scope: a caller hands over an already correct, tightly
//! packed sample buffer.

use crate::color::ColorSpace;
use crate::error::{Error, Result};
use crate::format::{
    Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32, PixelFormat, Rgb8, Rgb16,
    RgbF32, Rgba8, Rgba16, RgbaF32, Sample,
};

/// Significant bits per sample of an [`Image`].
///
/// Integer samples hold their value in the low bits: a 10-bit sample in a
/// [`u16`] ranges over `0..=1023`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitDepth {
    /// 8-bit integer samples.
    Eight,
    /// 10-bit integer samples.
    Ten,
    /// 12-bit integer samples.
    Twelve,
    /// 16-bit integer samples.
    Sixteen,
    /// Floating-point samples, where `1.0` is full scale.
    Float,
}

impl BitDepth {
    /// The full-scale sample value (the `MAX` term in PSNR): the largest one for
    /// integers, and `1.0` for floating point, whose samples may exceed it.
    pub fn max_value(self) -> f64 {
        match self {
            BitDepth::Eight => 255.0,
            BitDepth::Ten => 1023.0,
            BitDepth::Twelve => 4095.0,
            BitDepth::Sixteen => 65_535.0,
            BitDepth::Float => 1.0,
        }
    }
}

/// Channel layout of an [`Image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Channels {
    /// A single grayscale channel.
    Gray,
    /// Two channels: gray, straight alpha.
    GrayAlpha,
    /// Three channels: red, green, blue.
    Rgb,
    /// Four channels: red, green, blue, straight alpha.
    Rgba,
}

impl Channels {
    /// Number of channels stored per pixel.
    pub fn count(self) -> usize {
        match self {
            Channels::Gray => 1,
            Channels::GrayAlpha => 2,
            Channels::Rgb => 3,
            Channels::Rgba => 4,
        }
    }

    /// Whether the last channel is alpha.
    pub fn has_alpha(self) -> bool {
        matches!(self, Channels::GrayAlpha | Channels::Rgba)
    }
}

/// Everything an image declares besides its format and samples.
#[derive(Debug, Clone, Copy)]
struct Info {
    width: u32,
    height: u32,
    color_space: ColorSpace,
    bit_depth: BitDepth,
}

impl Info {
    /// Validates `data` as a `width`×`height` image of format `F` at the sample
    /// type's own bit depth. Every image and view is created here.
    fn new<F: PixelFormat>(
        width: u32,
        height: u32,
        data: &[F::Sample],
        color_space: ColorSpace,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::EmptyImage(width, height));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(F::CHANNELS.count()))
            .ok_or(Error::ImageTooLarge(width, height))?;
        if data.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: data.len(),
            });
        }
        let info = Self {
            width,
            height,
            color_space,
            bit_depth: <F::Sample as Sample>::BIT_DEPTH,
        };
        info.with_bit_depth::<F>(info.bit_depth, data)
    }

    /// Declares `bit_depth` for `data`, which must be valid at it.
    fn with_bit_depth<F: PixelFormat>(
        mut self,
        bit_depth: BitDepth,
        data: &[F::Sample],
    ) -> Result<Self> {
        let native = <F::Sample as Sample>::BIT_DEPTH;
        let narrows = native == BitDepth::Sixteen && bit_depth != BitDepth::Float;
        if bit_depth != native && !narrows {
            return Err(Error::InvalidBitDepth(bit_depth));
        }
        // Integers cannot exceed their own type, so only floats and samples with
        // unused high bits need a look.
        let float = bit_depth == BitDepth::Float;
        if float || bit_depth != native {
            let max = bit_depth.max_value();
            let channels = F::CHANNELS.count();
            for (index, &sample) in data.iter().enumerate() {
                let value: f64 = sample.into();
                let alpha = F::CHANNELS.has_alpha() && index % channels == channels - 1;
                let valid = if float && alpha {
                    (0.0..=max).contains(&value)
                } else if float {
                    value.is_finite()
                } else {
                    value <= max
                };
                if !valid {
                    return Err(Error::InvalidSample {
                        index,
                        value,
                        bit_depth,
                    });
                }
            }
        }
        self.bit_depth = bit_depth;
        Ok(self)
    }
}

/// A decoded image of pixel format `F` that owns its samples.
///
/// Sample data is row-major and tightly packed: each pixel stores
/// `F::CHANNELS` samples of type `F::Sample`, with no padding. An image always
/// has at least one pixel. Alpha, where present, is straight: the color samples
/// are not multiplied by it.
///
/// For sRGB, use one of the named constructors, such as [`Image::srgb8`] or
/// [`Image::gray16`], which infer `F` for you. For any other color, state it
/// with [`Image::new`].
///
/// Metrics take `&Image`. To score samples without copying them into an
/// `Image`, use an [`ImageView`].
#[derive(Debug, Clone)]
pub struct Image<F: PixelFormat> {
    info: Info,
    data: Vec<F::Sample>,
}

/// An image of pixel format `F` that borrows its samples.
///
/// It is laid out and validated exactly like an [`Image`], has the same
/// constructors, and is cheap to copy. Metrics take it by value.
///
/// # Examples
///
#[cfg_attr(feature = "psnr", doc = "```")]
#[cfg_attr(not(feature = "psnr"), doc = "```ignore")]
/// use iqa::{Image, ImageView, PsnrOptions, psnr};
///
/// let decoder_buffer = [10_u8; 12];
/// let reference = ImageView::srgb8(2, 2, &decoder_buffer)?;
/// let distorted = Image::srgb8(2, 2, vec![12; 12])?;
/// psnr(reference, &distorted, PsnrOptions::default())?;
/// # Ok::<(), iqa::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a, F: PixelFormat> {
    info: Info,
    data: &'a [F::Sample],
}

/// Read access shared by [`Image`] and [`ImageView`].
macro_rules! accessors {
    () => {
        /// Image width in pixels.
        pub fn width(&self) -> u32 {
            self.info.width
        }

        /// Image height in pixels.
        pub fn height(&self) -> u32 {
            self.info.height
        }

        /// Dimensions as a `(width, height)` pair.
        pub fn dimensions(&self) -> (u32, u32) {
            (self.info.width, self.info.height)
        }

        /// Channel layout, as fixed by the format `F`.
        pub fn channels(&self) -> Channels {
            F::CHANNELS
        }

        /// The declared number of significant bits per sample.
        pub fn bit_depth(&self) -> BitDepth {
            self.info.bit_depth
        }

        /// The declared color space.
        pub fn color_space(&self) -> ColorSpace {
            self.info.color_space
        }

        /// Total number of samples stored (`width * height * channels`).
        pub fn sample_count(&self) -> usize {
            self.data.len()
        }
    };
}

impl<F: PixelFormat> Image<F> {
    /// Builds an image of format `F` in the given color space.
    ///
    /// The samples are taken to use every bit of their type; declare fewer with
    /// [`Image::with_bit_depth`].
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyImage`] if a dimension is zero.
    /// - [`Error::ImageTooLarge`] if the number of samples does not fit `usize`.
    /// - [`Error::BufferSize`] unless `data` holds exactly
    ///   `width * height * channels` samples.
    /// - [`Error::InvalidSample`] if a floating-point color sample is not finite,
    ///   or a floating-point alpha sample is outside `0.0..=1.0`. Color may exceed
    ///   that range, as HDR and wide-gamut content does.
    ///
    /// # Examples
    ///
    /// ```
    /// use iqa::{BitDepth, ColorSpace, Image, Rgb16};
    ///
    /// // One 10-bit BT.2100 PQ pixel.
    /// let image = Image::<Rgb16>::new(1, 1, vec![512, 700, 1023], ColorSpace::BT2100_PQ)?
    ///     .with_bit_depth(BitDepth::Ten)?;
    /// assert_eq!(image.color_space().peak_luminance(), Some(10_000.0));
    /// # Ok::<(), iqa::Error>(())
    /// ```
    pub fn new(
        width: u32,
        height: u32,
        data: Vec<F::Sample>,
        color_space: ColorSpace,
    ) -> Result<Self> {
        let info = Info::new::<F>(width, height, &data, color_space)?;
        Ok(Self { info, data })
    }

    /// Declares how many bits of each sample are significant.
    ///
    /// The value must be in the low bits. Samples that carry it in the high
    /// bits, as P010 video does, have to be shifted down first.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidBitDepth`] if the depth does not fit the sample type:
    ///   only [`u16`] samples have a choice, of any integer depth.
    /// - [`Error::InvalidSample`] if a sample exceeds the depth's maximum.
    pub fn with_bit_depth(self, bit_depth: BitDepth) -> Result<Self> {
        let info = self.info.with_bit_depth::<F>(bit_depth, &self.data)?;
        Ok(Self { info, ..self })
    }

    /// Borrows the image.
    pub fn view(&self) -> ImageView<'_, F> {
        ImageView {
            info: self.info,
            data: &self.data,
        }
    }

    /// The raw, row-major, tightly packed sample buffer.
    pub fn samples(&self) -> &[F::Sample] {
        &self.data
    }

    accessors!();
}

impl<'a, F: PixelFormat> ImageView<'a, F> {
    /// Borrows an image of format `F` in the given color space.
    ///
    /// The samples are taken to use every bit of their type; declare fewer with
    /// [`ImageView::with_bit_depth`].
    ///
    /// # Errors
    ///
    /// The same as for [`Image::new`].
    pub fn new(
        width: u32,
        height: u32,
        data: &'a [F::Sample],
        color_space: ColorSpace,
    ) -> Result<Self> {
        let info = Info::new::<F>(width, height, data, color_space)?;
        Ok(Self { info, data })
    }

    /// Declares how many bits of each sample are significant.
    ///
    /// # Errors
    ///
    /// The same as for [`Image::with_bit_depth`], which also describes how the
    /// samples must be aligned.
    pub fn with_bit_depth(self, bit_depth: BitDepth) -> Result<Self> {
        let info = self.info.with_bit_depth::<F>(bit_depth, self.data)?;
        Ok(Self { info, ..self })
    }

    /// The raw, row-major, tightly packed sample buffer.
    pub fn samples(&self) -> &'a [F::Sample] {
        self.data
    }

    accessors!();
}

impl<'a, F: PixelFormat> From<&'a Image<F>> for ImageView<'a, F> {
    fn from(image: &'a Image<F>) -> Self {
        image.view()
    }
}

// Each metric uses a different subset of these.
#[allow(dead_code)]
impl<F: PixelFormat> ImageView<'_, F> {
    /// Checks that the two images can be compared: that their dimensions, bit
    /// depths, and color spaces are the same.
    pub(crate) fn check_same_kind(&self, other: &Self) -> Result<()> {
        if self.dimensions() != other.dimensions() {
            return Err(Error::DimensionMismatch {
                a: self.dimensions(),
                b: other.dimensions(),
            });
        }
        if self.bit_depth() != other.bit_depth() {
            return Err(Error::BitDepthMismatch {
                a: self.bit_depth(),
                b: other.bit_depth(),
            });
        }
        if self.color_space() != other.color_space() {
            return Err(Error::ColorMismatch {
                a: Box::new(self.color_space()),
                b: Box::new(other.color_space()),
            });
        }
        Ok(())
    }

    /// Checks that both sides are at least `minimum` pixels.
    pub(crate) fn check_min_size(&self, minimum: u32) -> Result<()> {
        let (width, height) = self.dimensions();
        if width < minimum || height < minimum {
            return Err(Error::ImageTooSmall(width, height, minimum));
        }
        Ok(())
    }

    /// Checks that the color samples are in the range the C++ metrics can score,
    /// which ends at [`max_native_sample`](crate::ColorSpace::max_native_sample).
    ///
    /// Negative samples are refused as well as huge ones. They stand for negative
    /// light, for which the opsin models of these metrics have no meaning:
    /// Butteraugli's score jumps several-fold on a patch of -0.5 that both images
    /// share.
    pub(crate) fn check_native_range(&self, metric: &'static str) -> Result<()> {
        if self.bit_depth() != BitDepth::Float {
            return Ok(());
        }
        let max = self.color_space().max_native_sample();
        // Valid alpha is always in range, so it needs no exception.
        for (index, &sample) in self.data.iter().enumerate() {
            let value: f64 = sample.into();
            if !(0.0..=max).contains(&value) {
                return Err(Error::SampleOutOfRange {
                    metric,
                    index,
                    value,
                    max,
                });
            }
        }
        Ok(())
    }

    /// The full-scale sample value at the declared bit depth.
    pub(crate) fn max_value(&self) -> f64 {
        self.bit_depth().max_value()
    }

    /// Number of leading channels that carry color, which excludes alpha.
    pub(crate) fn color_channels(&self) -> usize {
        F::CHANNELS.count() - usize::from(F::CHANNELS.has_alpha())
    }

    /// Reads the sample at `(x, y)` for channel `c`, widened to `f64`.
    ///
    /// Callers must ensure `x < width`, `y < height`, and `c < channels`.
    pub(crate) fn sample_at(&self, x: u32, y: u32, c: usize) -> f64 {
        let channels = F::CHANNELS.count();
        let index = (y as usize * self.info.width as usize + x as usize) * channels + c;
        self.data[index].into()
    }

    /// The R, G, and B samples at `(x, y)`. Gray is replicated and alpha dropped.
    pub(crate) fn rgb_at(&self, x: u32, y: u32) -> [f64; 3] {
        if self.color_channels() == 1 {
            [self.sample_at(x, y, 0); 3]
        } else {
            [0, 1, 2].map(|c| self.sample_at(x, y, c))
        }
    }

    /// Luma of the pixel at `(x, y)` with the given weights of R, G, and B. For
    /// gray it is the gray sample itself.
    pub(crate) fn luma_at(&self, x: u32, y: u32, weights: [f64; 3]) -> f64 {
        if self.color_channels() == 1 {
            return self.sample_at(x, y, 0);
        }
        let [r, g, b] = self.rgb_at(x, y);
        weights[0] * r + weights[1] * g + weights[2] * b
    }

    /// Converts both images to the samples the C++ metrics' FFI shims take.
    ///
    /// Alpha is left out if every pixel of both is opaque. Blending changes no
    /// opaque pixel, so the score is the same and takes half the time.
    pub(crate) fn to_native_pair(self, other: Self) -> [NativeSamples; 2] {
        let pair = [self, other];
        let max = self.max_value();
        let opaque = |view: Self| {
            let channels = F::CHANNELS.count();
            let mut alpha = view.data.iter().skip(channels - 1).step_by(channels);
            alpha.all(|&a| a.into() == max)
        };
        let blend = F::CHANNELS.has_alpha() && !pair.into_iter().all(opaque);
        pair.map(|view| NativeSamples {
            rgb: view.to_rgb_f32_normalized(),
            alpha: blend.then(|| view.to_alpha_f32_normalized()),
        })
    }

    /// Scales a sample so that `1.0` is full scale, as the loader of the C++ metrics'
    /// reference tools does (`ConvertFromExternal` in libjxl's `enc_external_image.cc`).
    ///
    /// It multiplies by the reciprocal of the full scale, rounded to `f32`. Many
    /// samples come out one unit in the last place off the rounded quotient, which
    /// SSIMULACRA2 amplifies to a visible difference in the score. Full scale is exactly `1.0`
    /// at every depth, and `f32` samples stay as they are.
    fn normalize(&self) -> impl Fn(f64) -> f32 + use<F> {
        let scale = (1.0 / self.max_value()) as f32;
        // Every sample type converts to `f64` and back to `f32` exactly.
        move |sample| scale * sample as f32
    }

    /// The last channel as `f32` samples in which `1.0` is full scale.
    fn to_alpha_f32_normalized(self) -> Vec<f32> {
        let channels = F::CHANNELS.count();
        let normalize = self.normalize();
        let alpha = self.data.iter().skip(channels - 1).step_by(channels);
        alpha.map(|&a| normalize(a.into())).collect()
    }

    /// Converts the image to tightly packed RGB `f32` samples in which `1.0` is
    /// full scale.
    ///
    /// Grayscale input is expanded to RGB by replicating the gray value; an
    /// alpha channel, if present, is dropped. The returned buffer has length
    /// `width * height * 3`.
    pub(crate) fn to_rgb_f32_normalized(self) -> Vec<f32> {
        let normalize = self.normalize();
        let (width, height) = self.dimensions();
        let mut out = Vec::with_capacity(width as usize * height as usize * 3);
        for y in 0..height {
            for x in 0..width {
                out.extend(self.rgb_at(x, y).map(&normalize));
            }
        }
        out
    }
}

/// What the C++ metrics take of one image: samples in which `1.0` is full scale.
#[allow(dead_code)]
pub(crate) struct NativeSamples {
    /// Packed R, G, and B, encoded as the image declares.
    pub(crate) rgb: Vec<f32>,
    /// Straight alpha, unless both images are opaque.
    pub(crate) alpha: Option<Vec<f32>>,
}

/// Defines the sRGB constructor `$name` on [`Image`] and [`ImageView`].
macro_rules! srgb_constructors {
    ($($name:ident, $format:ident, $sample:ty, $what:literal, $layout:literal;)+) => {$(
        impl Image<$format> {
            #[doc = concat!("Builds ", $what, ": row-major, ", $layout, ".")]
            ///
            /// # Errors
            ///
            /// The same as for [`Image::new`].
            pub fn $name(width: u32, height: u32, data: Vec<$sample>) -> Result<Self> {
                Self::new(width, height, data, ColorSpace::SRGB)
            }
        }

        impl<'a> ImageView<'a, $format> {
            #[doc = concat!("Borrows ", $what, ": row-major, ", $layout, ".")]
            ///
            /// # Errors
            ///
            /// The same as for [`Image::new`].
            pub fn $name(width: u32, height: u32, data: &'a [$sample]) -> Result<Self> {
                Self::new(width, height, data, ColorSpace::SRGB)
            }
        }
    )+};
}

srgb_constructors! {
    srgb8, Rgb8, u8, "an 8-bit sRGB image",
        "three samples per pixel (R, G, B)";
    srgb16, Rgb16, u16, "a 16-bit sRGB image",
        "three samples per pixel (R, G, B)";
    srgb_f32, RgbF32, f32, "a floating-point image with the sRGB transfer function applied",
        "three samples per pixel (R, G, B)";
    rgba8, Rgba8, u8, "an 8-bit sRGB image with alpha",
        "four samples per pixel (R, G, B, A)";
    rgba16, Rgba16, u16, "a 16-bit sRGB image with alpha",
        "four samples per pixel (R, G, B, A)";
    rgba_f32, RgbaF32, f32,
        "a floating-point image with alpha and the sRGB transfer function applied",
        "four samples per pixel (R, G, B, A)";
    gray8, Gray8, u8, "an 8-bit sRGB-encoded grayscale image",
        "one sample per pixel";
    gray16, Gray16, u16, "a 16-bit sRGB-encoded grayscale image",
        "one sample per pixel";
    gray_f32, GrayF32, f32,
        "a floating-point grayscale image with the sRGB transfer function applied",
        "one sample per pixel";
    gray_alpha8, GrayAlpha8, u8, "an 8-bit sRGB-encoded grayscale image with alpha",
        "two samples per pixel (gray, alpha)";
    gray_alpha16, GrayAlpha16, u16, "a 16-bit sRGB-encoded grayscale image with alpha",
        "two samples per pixel (gray, alpha)";
    gray_alpha_f32, GrayAlphaF32, f32,
        "a floating-point grayscale image with alpha and the sRGB transfer function applied",
        "two samples per pixel (gray, alpha)";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_wrong_buffer_size() {
        let err = Image::srgb8(2, 2, vec![0; 10]).unwrap_err();
        assert!(matches!(
            err,
            Error::BufferSize {
                expected: 12,
                actual: 10
            }
        ));
    }

    #[test]
    fn rejects_empty_images() {
        for (width, height) in [(0, 0), (0, 5), (5, 0)] {
            assert!(matches!(
                Image::srgb8(width, height, vec![]),
                Err(Error::EmptyImage(w, h)) if (w, h) == (width, height)
            ));
            assert!(matches!(
                ImageView::srgb8(width, height, &[]),
                Err(Error::EmptyImage(..))
            ));
        }
    }

    #[test]
    fn rejects_a_sample_count_that_wraps_to_zero() {
        // 2^31 * 2^31 * 4 = 2^64, which is 0 in wrapping 64-bit arithmetic, so
        // an empty buffer used to match it.
        let side = 1 << 31;
        assert!(matches!(
            Image::rgba8(side, side, vec![]),
            Err(Error::ImageTooLarge(w, h)) if (w, h) == (side, side)
        ));
        assert!(matches!(
            ImageView::rgba8(side, side, &[]),
            Err(Error::ImageTooLarge(..))
        ));
    }

    #[test]
    fn sixteen_bit_samples_round_trip() {
        // No endianness handling: a `u16` goes in and comes back unchanged.
        let img = Image::gray16(1, 1, vec![258]).unwrap();
        assert_eq!(img.samples(), &[258]);
        assert_eq!(img.view().sample_at(0, 0, 0), 258.0);
    }

    #[test]
    fn to_rgb_f32_replicates_gray_and_normalizes() {
        let img = Image::gray8(1, 1, vec![255]).unwrap();
        assert_eq!(img.view().to_rgb_f32_normalized(), vec![1.0, 1.0, 1.0]);
        let img = Image::gray_alpha_f32(1, 1, vec![0.25, 0.5]).unwrap();
        assert_eq!(img.view().to_rgb_f32_normalized(), vec![0.25; 3]);
        let img = Image::rgba16(1, 1, vec![1023, 0, 1023, 7]).unwrap();
        let img = img.with_bit_depth(BitDepth::Ten).unwrap();
        assert_eq!(img.view().to_rgb_f32_normalized(), vec![1.0, 0.0, 1.0]);
    }

    /// Every sample value at every integer depth, as color and as alpha, against
    /// what libjxl's `ConvertFromExternal` makes of the same samples: an FNV-1a hash
    /// over the bits of its floats, recorded by running the vendored
    /// `enc_external_image.cc`. The one sample shown per depth is the first that the
    /// rounded quotient gets wrong.
    #[test]
    fn integer_samples_scale_as_in_libjxl() {
        for (depth, hash, sample, bits) in [
            (BitDepth::Eight, 0x7690_5b5b_1a7c_5ca4_u64, 3, 0x3c40_c0c2),
            (BitDepth::Ten, 0xba2f_63be_109c_78e1, 17, 0x3c88_2208),
            (BitDepth::Twelve, 0xedb5_d663_17f9_57c4, 3, 0x3a40_0c02),
            (BitDepth::Sixteen, 0xf026_0549_3d00_be65, 257, 0x3b80_8080),
        ] {
            let max = depth.max_value() as u16;
            let samples: Vec<u16> = (0..=max).flat_map(|v| [v, v]).collect();
            let img = Image::gray_alpha16(u32::from(max) + 1, 1, samples).unwrap();
            let img = img.with_bit_depth(depth).unwrap();
            let alpha = img.view().to_alpha_f32_normalized();
            assert_eq!(alpha[sample].to_bits(), bits, "{depth:?}");
            assert_eq!(alpha[usize::from(max)], 1.0, "{depth:?}");
            let fnv =
                |hash: u64, v: &f32| (hash ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
            let ours = alpha.iter().fold(0xcbf2_9ce4_8422_2325, fnv);
            assert_eq!(ours, hash, "{depth:?}");

            let rgb = img.view().to_rgb_f32_normalized();
            assert!(
                rgb.as_chunks()
                    .0
                    .iter()
                    .zip(&alpha)
                    .all(|(p, a)| *p == [*a; 3])
            );
        }

        // The storage type does not matter, only the depth.
        let img = Image::rgba8(1, 1, vec![3, 0, 255, 3]).unwrap();
        let three = f32::from_bits(0x3c40_c0c2);
        assert_eq!(img.view().to_rgb_f32_normalized(), [three, 0.0, 1.0]);
        assert_eq!(img.view().to_alpha_f32_normalized(), [three]);
    }

    #[test]
    fn float_samples_reach_the_native_metrics_unchanged() {
        let samples = [0.1, 1.0 / 3.0, 65_504.0, 0.7];
        let img = ImageView::rgba_f32(1, 1, &samples).unwrap();
        assert_eq!(img.to_rgb_f32_normalized(), samples[..3]);
        assert_eq!(img.to_alpha_f32_normalized(), samples[3..]);
    }

    #[test]
    fn accessors_reflect_the_declaration() {
        let img = Image::<Rgba16>::new(2, 3, vec![0; 24], ColorSpace::DISPLAY_P3)
            .unwrap()
            .with_bit_depth(BitDepth::Twelve)
            .unwrap();
        let view = img.view();
        assert_eq!(img.dimensions(), (2, 3));
        assert_eq!((view.width(), view.height()), (2, 3));
        assert_eq!(
            (img.channels(), view.channels()),
            (Channels::Rgba, Channels::Rgba)
        );
        assert_eq!(img.bit_depth(), BitDepth::Twelve);
        assert_eq!(view.bit_depth(), BitDepth::Twelve);
        assert_eq!(img.color_space(), ColorSpace::DISPLAY_P3);
        assert_eq!(view.color_space(), ColorSpace::DISPLAY_P3);
        assert_eq!((img.sample_count(), view.sample_count()), (24, 24));
        assert!(std::ptr::eq(img.samples(), view.samples()));
    }

    #[test]
    fn named_constructors_mean_srgb_at_full_depth() {
        let img = Image::srgb8(1, 1, vec![0; 3]).unwrap();
        assert_eq!(img.color_space(), ColorSpace::SRGB);
        assert_eq!(img.bit_depth(), BitDepth::Eight);
        let img = Image::gray16(1, 1, vec![0]).unwrap();
        assert_eq!(img.color_space(), ColorSpace::SRGB);
        assert_eq!(img.bit_depth(), BitDepth::Sixteen);
        let view = ImageView::rgba_f32(1, 1, &[0.0; 4]).unwrap();
        assert_eq!(view.color_space(), ColorSpace::SRGB);
        assert_eq!(view.bit_depth(), BitDepth::Float);
    }

    #[test]
    fn declared_depth_bounds_the_samples() {
        for (depth, max) in [
            (BitDepth::Eight, 255),
            (BitDepth::Ten, 1023),
            (BitDepth::Twelve, 4095),
            (BitDepth::Sixteen, 65_535),
        ] {
            assert_eq!(depth.max_value(), f64::from(max));
            let img = |value| Image::gray16(2, 1, vec![0, value]).unwrap();
            let view = img(max);
            let view = view.view().with_bit_depth(depth).unwrap();
            assert_eq!(view.bit_depth(), depth);
            assert_eq!(img(max).with_bit_depth(depth).unwrap().bit_depth(), depth);
            if let Some(over) = max.checked_add(1) {
                assert!(matches!(
                    img(over).view().with_bit_depth(depth),
                    Err(Error::InvalidSample { index: 1, value, bit_depth })
                        if value == f64::from(over) && bit_depth == depth
                ));
            }
        }
    }

    #[test]
    fn depth_must_fit_the_sample_type() {
        let refused = |result: Result<BitDepth>| {
            assert!(
                matches!(result, Err(Error::InvalidBitDepth(_))),
                "{result:?}"
            );
        };
        let eight = Image::gray8(1, 1, vec![0]).unwrap();
        for depth in [BitDepth::Ten, BitDepth::Sixteen, BitDepth::Float] {
            refused(eight.view().with_bit_depth(depth).map(|v| v.bit_depth()));
        }
        let sixteen = Image::gray16(1, 1, vec![0]).unwrap();
        refused(
            sixteen
                .with_bit_depth(BitDepth::Float)
                .map(|v| v.bit_depth()),
        );
        let float = Image::gray_f32(1, 1, vec![0.0]).unwrap();
        refused(float.with_bit_depth(BitDepth::Eight).map(|v| v.bit_depth()));
    }

    #[test]
    fn float_samples_must_be_finite_but_may_exceed_full_scale() {
        assert!(Image::gray_f32(2, 1, vec![-0.5, 12.0]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                Image::gray_f32(2, 1, vec![0.0, bad]),
                Err(Error::InvalidSample { index: 1, .. })
            ));
        }
    }

    #[test]
    fn native_pairs_carry_alpha_unless_all_of_it_is_opaque() {
        const THIRD: f32 = 1.0 / 3.0;
        let image = |alpha| Image::gray_alpha8(2, 1, vec![153, 255, 85, alpha]).unwrap();
        let native = |a, b| {
            let (a, b): (Image<_>, Image<_>) = (image(a), image(b));
            a.view().to_native_pair(b.view())
        };
        for [a, b] in [native(255, 153), native(153, 255)] {
            assert_eq!(a.rgb, [0.6, 0.6, 0.6, THIRD, THIRD, THIRD]);
            assert_eq!(b.rgb, a.rgb);
            let alpha = [a.alpha.unwrap(), b.alpha.unwrap()];
            assert!(alpha.contains(&vec![1.0, 1.0]) && alpha.contains(&vec![1.0, 0.6]));
        }
        assert!(native(255, 255).iter().all(|image| image.alpha.is_none()));

        // The full scale is that of the declared depth, and gray has no alpha.
        let ten = Image::rgba16(1, 1, vec![0, 0, 0, 1023]).unwrap();
        let ten = ten.with_bit_depth(BitDepth::Ten).unwrap();
        let [a, _] = ten.view().to_native_pair(ten.view());
        assert!(a.alpha.is_none());
        let gray = Image::gray8(1, 1, vec![7]).unwrap();
        let [a, _] = gray.view().to_native_pair(gray.view());
        assert!(a.alpha.is_none());
    }

    #[test]
    fn native_range_bounds_the_color_samples() {
        for good in [0.0, 1.0, 65_504.0] {
            let img = Image::gray_f32(2, 1, vec![0.5, good]).unwrap();
            assert!(img.view().check_native_range("m").is_ok(), "{good}");
        }
        for bad in [-f32::EPSILON, 65_505.0, -1e10, 1e38] {
            let img = Image::gray_alpha_f32(2, 1, vec![0.5, 1.0, bad, 1.0]).unwrap();
            assert!(
                matches!(
                    img.view().check_native_range("m"),
                    Err(Error::SampleOutOfRange { metric: "m", index: 2, value, max: 65_504.0 })
                        if value == f64::from(bad)
                ),
                "{bad}"
            );
        }
        // The limit follows the transfer function.
        for (value, ok) in [(1.0, true), (1.001, false)] {
            let img = Image::<GrayF32>::new(1, 1, vec![value], ColorSpace::BT2100_PQ).unwrap();
            assert_eq!(img.view().check_native_range("m").is_ok(), ok, "{value}");
        }
        // Integers are measured against their own full scale.
        let img = Image::gray16(1, 1, vec![65_535]).unwrap();
        assert!(img.view().check_native_range("m").is_ok());
    }

    #[test]
    fn float_alpha_must_lie_between_zero_and_one() {
        // Color beside it may leave that range, in either layout.
        let gray = |alpha| Image::gray_alpha_f32(2, 1, vec![-0.5, 1.0, 12.0, alpha]);
        let color = [-0.5, 12.0, 2.0];
        let rgba = |alpha| {
            let samples = [&color[..], &[1.0], &color, &[alpha]].concat();
            ImageView::rgba_f32(2, 1, &samples).map(|v| v.bit_depth())
        };
        for good in [0.0, 0.5, 1.0] {
            assert!(gray(good).is_ok(), "{good}");
            assert!(rgba(good).is_ok(), "{good}");
        }
        for bad in [-3.0, -f32::EPSILON, 1.0 + f32::EPSILON, f32::NAN] {
            assert!(
                matches!(gray(bad), Err(Error::InvalidSample { index: 3, .. })),
                "{bad}"
            );
            assert!(
                matches!(rgba(bad), Err(Error::InvalidSample { index: 7, .. })),
                "{bad}"
            );
        }
    }
}
