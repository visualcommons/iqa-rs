//! Makes pairs of decoded images that the `iqa` metrics can score.

use anyhow::{Result, bail};
use iqa::{
    BitDepth, Channels, ColorSpace, Gray8, Gray16, GrayAlpha8, GrayAlpha16, GrayAlphaF32, GrayF32,
    Image, PixelFormat, Rgb8, Rgb16, RgbF32, Rgba8, Rgba16, RgbaF32,
};

use crate::Metric;
use crate::load::{Decoded, FullScale, Samples};

/// Two images of the same kind.
pub trait Pair {
    /// Scores the second image against the first.
    fn score(&self, metric: Metric) -> iqa::Result<f64>;
}

struct Images<F: PixelFormat> {
    reference: Image<F>,
    distorted: Image<F>,
    /// Whether nothing says what luminance a sample at full scale stands for.
    open_scale: bool,
}

impl<F: PixelFormat> Pair for Images<F> {
    fn score(&self, metric: Metric) -> iqa::Result<f64> {
        // The metric would take full scale as the brightness of an SDR display, which is
        // right for other files.
        if self.open_scale && metric == Metric::Butteraugli {
            return Err(iqa::Error::UnsupportedColor {
                metric: "Butteraugli",
                reason: "EXR files do not fix the luminance of a sample of 1; state it with \
                         --peak-luminance",
            });
        }
        metric.compute(&self.reference, &self.distorted)
    }
}

/// Two images of different depths.
struct Mixed {
    /// With both depths converted to one, for the metrics that take samples exactly.
    exact: Box<dyn Pair>,
    /// What the files hold, for the metrics whose reference tools scale each file by itself.
    reference: (Samples, Channels),
    distorted: (Samples, Channels),
    images: Unbuilt,
}

impl Pair for Mixed {
    fn score(&self, metric: Metric) -> iqa::Result<f64> {
        if !matches!(metric, Metric::Ssimulacra2 | Metric::Butteraugli) {
            return self.exact.score(metric);
        }
        // Built for each of the two metrics, so that no third copy stays in memory.
        let [reference, distorted] = [&self.reference, &self.distorted]
            .map(|(samples, channels)| (samples.scaled_as_libjxl(), *channels));
        self.images.build_f32(reference, distorted)?.score(metric)
    }
}

/// Makes a pair of two images that share a color.
///
/// Where they differ in channels or bit depth, both take on what holds either
/// without loss: gray becomes RGB, a missing alpha channel is opaque, and 8 bits
/// become 16. Depths that are not multiples of each other become `f32`, and so does
/// what is compared to `f32`. SSIMULACRA2 and Butteraugli get images of different depths
/// as `f32` always, each scaled as their reference tools load it.
pub fn pair(reference: Decoded, distorted: Decoded, color: ColorSpace) -> Result<Box<dyn Pair>> {
    let size = (reference.width, reference.height);
    if size != (distorted.width, distorted.height) {
        bail!(
            "the images differ in size: {}x{} and {}x{}",
            size.0,
            size.1,
            distorted.width,
            distorted.height
        );
    }
    let (a, b) = (reference.channels, distorted.channels);
    let rgb = [a, b].iter().any(|&c| c.count() >= 3);
    let channels = match (rgb, a.has_alpha() || b.has_alpha()) {
        (false, false) => Channels::Gray,
        (false, true) => Channels::GrayAlpha,
        (true, false) => Channels::Rgb,
        (true, true) => Channels::Rgba,
    };
    let images = Unbuilt {
        size,
        color,
        channels,
        open_scale: color.peak_luminance().is_none()
            && [reference.full_scale, distorted.full_scale]
                .iter()
                .any(|scale| matches!(scale, FullScale::Open(_))),
    };

    use Samples::{F32, U8, U16};
    let (r, d) = (reference.samples, distorted.samples);
    let (r, d) = match (r, d) {
        (U8(r), U8(d)) => {
            return Ok(images.build::<Gray8, GrayAlpha8, Rgb8, Rgba8>(
                (r, a),
                (d, b),
                255,
                BitDepth::Eight,
            )?);
        }
        (U16(r, depth), U16(d, other)) if depth == other => {
            return Ok(images.build_u16((r, a), (d, b), depth)?);
        }
        (F32(r), F32(d)) => return Ok(images.build_f32((r, a), (d, b))?),
        different => different,
    };
    let exact = match (&r, &d) {
        (U8(r), U16(d, BitDepth::Sixteen)) => {
            images.build_u16((widen(r), a), (d.clone(), b), BitDepth::Sixteen)?
        }
        (U16(r, BitDepth::Sixteen), U8(d)) => {
            images.build_u16((r.clone(), a), (widen(d), b), BitDepth::Sixteen)?
        }
        _ => images.build_f32((r.to_f32(), a), (d.to_f32(), b))?,
    };
    Ok(Box::new(Mixed {
        exact,
        reference: (r, a),
        distorted: (d, b),
        images,
    }))
}

/// The same samples at 16 bits. 65,535 is 257 times 255.
fn widen(samples: &[u8]) -> Vec<u16> {
    samples.iter().map(|&v| u16::from(v) * 257).collect()
}

impl Samples {
    /// The samples with a full scale of 1, each rounded once.
    fn to_f32(&self) -> Vec<f32> {
        self.normalized(|value, full| (f64::from(value) / full) as f32)
    }

    /// The samples with a full scale of 1, as the loader of the reference tools of
    /// SSIMULACRA2 and Butteraugli makes them (`ConvertFromExternal` in libjxl's
    /// `enc_external_image.cc`). It multiplies by the rounded reciprocal of full scale, as
    /// `iqa` does with integer samples for these metrics.
    fn scaled_as_libjxl(&self) -> Vec<f32> {
        self.normalized(|value, full| (1.0 / full) as f32 * f32::from(value))
    }

    /// Applies `normalize` to integer samples and the full scale of their depth.
    fn normalized(&self, normalize: impl Fn(u16, f64) -> f32) -> Vec<f32> {
        match self {
            Self::U8(samples) => {
                let full = BitDepth::Eight.max_value();
                samples.iter().map(|&v| normalize(v.into(), full)).collect()
            }
            Self::U16(samples, depth) => {
                let full = depth.max_value();
                samples.iter().map(|&v| normalize(v, full)).collect()
            }
            Self::F32(samples) => samples.clone(),
        }
    }
}

/// What the two images of a pair share.
struct Unbuilt {
    size: (u32, u32),
    color: ColorSpace,
    channels: Channels,
    open_scale: bool,
}

impl Unbuilt {
    fn build_u16(
        &self,
        reference: (Vec<u16>, Channels),
        distorted: (Vec<u16>, Channels),
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>> {
        let opaque = depth.max_value() as u16;
        self.build::<Gray16, GrayAlpha16, Rgb16, Rgba16>(reference, distorted, opaque, depth)
    }

    fn build_f32(
        &self,
        reference: (Vec<f32>, Channels),
        distorted: (Vec<f32>, Channels),
    ) -> iqa::Result<Box<dyn Pair>> {
        self.build::<GrayF32, GrayAlphaF32, RgbF32, RgbaF32>(
            reference,
            distorted,
            1.0,
            BitDepth::Float,
        )
    }

    /// Builds the pair in whichever of the four formats has the shared channels.
    fn build<G, Ga, Rgb, Rgba>(
        &self,
        reference: (Vec<G::Sample>, Channels),
        distorted: (Vec<G::Sample>, Channels),
        opaque: G::Sample,
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>>
    where
        G: PixelFormat,
        Ga: PixelFormat<Sample = G::Sample>,
        Rgb: PixelFormat<Sample = G::Sample>,
        Rgba: PixelFormat<Sample = G::Sample>,
    {
        let [reference, distorted] = [reference, distorted]
            .map(|(samples, from)| convert(samples, from, self.channels, opaque));
        match self.channels.count() {
            1 => self.images::<G>(reference, distorted, depth),
            2 => self.images::<Ga>(reference, distorted, depth),
            3 => self.images::<Rgb>(reference, distorted, depth),
            _ => self.images::<Rgba>(reference, distorted, depth),
        }
    }

    fn images<F: PixelFormat>(
        &self,
        reference: Vec<F::Sample>,
        distorted: Vec<F::Sample>,
        depth: BitDepth,
    ) -> iqa::Result<Box<dyn Pair>> {
        let (width, height) = self.size;
        let image =
            |samples| Image::<F>::new(width, height, samples, self.color)?.with_bit_depth(depth);
        Ok(Box::new(Images {
            reference: image(reference)?,
            distorted: image(distorted)?,
            open_scale: self.open_scale,
        }))
    }
}

/// Repeats gray as R, G, and B and adds opaque alpha, as far as `to` has them and
/// `from` does not.
fn convert<T: Copy>(samples: Vec<T>, from: Channels, to: Channels, opaque: T) -> Vec<T> {
    if from == to {
        return samples;
    }
    let colors = |channels: Channels| channels.count() - usize::from(channels.has_alpha());
    let (stored, wanted) = (colors(from), colors(to));
    let pixels = samples.chunks_exact(from.count());
    let mut out = Vec::with_capacity(pixels.len() * to.count());
    for pixel in pixels {
        out.extend((0..wanted).map(|c| pixel[c.min(stored - 1)]));
        if to.has_alpha() {
            out.push(if from.has_alpha() {
                pixel[stored]
            } else {
                opaque
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::Declared;

    #[test]
    fn convert_adds_only_what_is_missing() {
        use Channels::{Gray, GrayAlpha, Rgb, Rgba};
        let two = vec![1, 2];
        assert_eq!(convert(two.clone(), Gray, Gray, 9), [1, 2]);
        assert_eq!(convert(two.clone(), Gray, GrayAlpha, 9), [1, 9, 2, 9]);
        assert_eq!(convert(two.clone(), Gray, Rgb, 9), [1, 1, 1, 2, 2, 2]);
        assert_eq!(
            convert(two.clone(), Gray, Rgba, 9),
            [1, 1, 1, 9, 2, 2, 2, 9]
        );
        assert_eq!(convert(two, GrayAlpha, Rgba, 9), [1, 1, 1, 2]);
        assert_eq!(convert(vec![1, 2, 3], Rgb, Rgba, 9), [1, 2, 3, 9]);
    }

    fn gray(samples: Samples) -> Decoded {
        Decoded {
            width: 4,
            height: 1,
            channels: Channels::Gray,
            samples,
            color: Declared::Nothing,
            left_out: None,
            full_scale: FullScale::Peak,
        }
    }

    /// The same signal at every depth has no error against itself at another.
    #[test]
    fn depths_are_compared_at_full_scale() {
        let eight = || gray(Samples::U8(vec![0, 51, 204, 255]));
        let at = |full: u32, depth| {
            let fifths = [0, 1, 4, 5].map(|fifth| (full * fifth / 5) as u16);
            gray(Samples::U16(fifths.to_vec(), depth))
        };
        let score = |a, b| {
            pair(a, b, ColorSpace::SRGB)
                .unwrap()
                .score(Metric::Psnr)
                .unwrap()
        };
        let sixteen = || at(65_535, BitDepth::Sixteen);
        let twelve = || at(4095, BitDepth::Twelve);
        assert_eq!(score(eight(), eight()), f64::INFINITY);
        assert_eq!(score(eight(), sixteen()), f64::INFINITY);
        assert_eq!(score(sixteen(), eight()), f64::INFINITY);
        assert_eq!(score(twelve(), twelve()), f64::INFINITY);
        assert_eq!(score(eight(), twelve()), f64::INFINITY);
        assert_eq!(score(twelve(), sixteen()), f64::INFINITY);
        // One step of 4095 at 12 bits stays that when the other image has 16.
        let mut off = twelve();
        off.samples = Samples::U16(vec![1, 819, 3276, 4095], BitDepth::Twelve);
        let expected = 20.0 * 4095f64.log10() + 10.0 * 4f64.log10();
        assert!((score(off, sixteen()) - expected).abs() < 1e-5);
    }

    #[test]
    fn libjxl_metrics_scale_each_depth_by_itself() {
        // The first sample per depth that the rounded quotient gets wrong, from libjxl.
        for (samples, bits) in [
            (Samples::U8(vec![3, 255]), 0x3c40_c0c2),
            (Samples::U16(vec![17, 1023], BitDepth::Ten), 0x3c88_2208),
            (Samples::U16(vec![3, 4095], BitDepth::Twelve), 0x3a40_0c02),
            (
                Samples::U16(vec![257, 65_535], BitDepth::Sixteen),
                0x3b80_8080,
            ),
        ] {
            let scaled = samples.scaled_as_libjxl();
            assert_eq!(scaled, [f32::from_bits(bits), 1.0], "{samples:?}");
            assert_ne!(scaled, samples.to_f32(), "{samples:?}");
        }

        // A dark ramp, and one that is a little brighter, as GrayAlpha.
        const SIDE: u32 = 32;
        let at = |depth: BitDepth, step: u32| {
            let full = depth.max_value() as u32;
            let samples = (0..SIDE * SIDE).flat_map(|i| {
                let value = (i % SIDE + i / SIDE) * step;
                [value, 255 - i % 7].map(|v| (v * full / 255) as u16)
            });
            match depth {
                BitDepth::Eight => Samples::U8(samples.map(|v| v as u8).collect()),
                _ => Samples::U16(samples.collect(), depth),
            }
        };
        let image = |samples| Decoded {
            width: SIDE,
            height: SIDE,
            channels: Channels::GrayAlpha,
            ..gray(samples)
        };
        let score = |a, b, metric| {
            let pair = pair(image(a), image(b), ColorSpace::SRGB).unwrap();
            pair.score(metric).unwrap()
        };
        let eight = BitDepth::Eight;
        for (a, b) in [
            (eight, BitDepth::Ten),
            (BitDepth::Twelve, eight),
            (eight, BitDepth::Sixteen),
            (BitDepth::Sixteen, eight),
            (BitDepth::Ten, BitDepth::Sixteen),
        ] {
            for metric in [Metric::Ssimulacra2, Metric::Butteraugli] {
                // `iqa` takes `f32` samples as they are.
                let [r, d] =
                    [at(a, 2), at(b, 3)].map(|samples| Samples::F32(samples.scaled_as_libjxl()));
                let expected = score(r, d, metric);
                assert_eq!(score(at(a, 2), at(b, 3), metric), expected, "{a:?} {b:?}");
                let [r, d] = [at(a, 2), at(b, 3)].map(|samples| Samples::F32(samples.to_f32()));
                assert_ne!(score(r, d, metric), expected, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn sizes_must_match() {
        let mut other = gray(Samples::U8(vec![0; 4]));
        (other.width, other.height) = (2, 2);
        let result = pair(gray(Samples::U8(vec![0; 4])), other, ColorSpace::SRGB);
        let error = result.err().unwrap().to_string();
        assert_eq!(error, "the images differ in size: 4x1 and 2x2");
    }

    /// Only EXR files leave open what full scale is.
    #[test]
    fn an_open_full_scale_needs_a_luminance_for_butteraugli() {
        let image = |full_scale| {
            let mut image = gray(Samples::F32(vec![0.5; 64]));
            (image.width, image.height, image.full_scale) = (8, 8, full_scale);
            image
        };
        let linear = ColorSpace::new(iqa::Primaries::BT709, iqa::TransferFunction::Linear).unwrap();
        let stated = linear.with_peak_luminance(100.0).unwrap();
        let score = |a, b, color, metric| {
            let pair = pair(image(a), image(b), color).unwrap();
            pair.score(metric).map_err(|e| e.to_string())
        };
        let (peak, open) = (FullScale::Peak, FullScale::Open(Some(100.0)));
        assert!(score(peak, peak, linear, Metric::Butteraugli).is_ok());
        for (a, b) in [(open, open), (peak, open), (open, peak)] {
            let error = score(a, b, linear, Metric::Butteraugli).unwrap_err();
            assert!(error.contains("--peak-luminance"), "{error}");
            assert!(score(a, b, linear, Metric::Psnr).is_ok());
            assert!(score(a, b, stated, Metric::Butteraugli).is_ok());
            assert!(score(a, b, ColorSpace::BT2100_PQ, Metric::Butteraugli).is_ok());
        }
    }
}
