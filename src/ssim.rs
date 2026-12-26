//! Structural similarity index (SSIM).
//!
//! SSIM is a native implementation of the metric introduced by Wang, Bovik,
//! Sheikh, and Simoncelli (2004). It slides an 11x11 Gaussian window (σ = 1.5)
//! over the image, computes a structural similarity value at every fully
//! covered position, and reports the mean of that map (the *mean SSIM*, or
//! MSSIM). Scores lie in `(-1, 1]`, higher is better; pixel-identical images
//! score exactly `1.0`.
//!
//! Each window contributes
//! `((2 μx μy + C1)(2 σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))`, where the
//! means, variances, and covariance are all weighted by the same Gaussian
//! window and the stabilizing constants are `C1 = (K1·L)²`, `C2 = (K2·L)²` with
//! `K1 = 0.01`, `K2 = 0.03`, and `L` the dynamic range of the bit depth.
//!
//! Each image must be at least 11x11 — the window has to fit at least once.
//!
//! The images are read a row at a time. The working memory grows with their width
//! and not with their height.

use crate::color::ColorSpace;
use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::ImageView;

/// Side length of the (square) Gaussian window.
pub(crate) const WINDOW: usize = 11;
/// Standard deviation of the Gaussian window, in pixels.
const SIGMA: f64 = 1.5;
/// First stabilizing constant coefficient (`C1 = (K1·L)²`).
pub(crate) const K1: f64 = 0.01;
/// Second stabilizing constant coefficient (`C2 = (K2·L)²`).
pub(crate) const K2: f64 = 0.03;

/// Which signal SSIM is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SsimMode {
    /// SSIM computed independently for the R, G, and B channels, then averaged.
    ///
    /// For grayscale images this is simply the single-channel SSIM.
    #[default]
    RgbAveraged,
    /// SSIM of Rec.709 luma (`0.2126 R + 0.7152 G + 0.0722 B`).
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

impl SsimMode {
    /// The luma weights of this mode, or `None` if it does not use luma.
    pub(crate) fn luma_weights(
        self,
        color: ColorSpace,
        metric: &'static str,
    ) -> Result<Option<[f64; 3]>> {
        match self {
            Self::RgbAveraged => Ok(None),
            Self::Luma => Ok(Some(color.primaries().luma_weights())),
            Self::Luma709 => color.luma709_weights(metric).map(Some),
        }
    }
}

/// Options controlling an SSIM computation.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct SsimOptions {
    /// The signal SSIM is computed over.
    pub mode: SsimMode,
}

impl SsimOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: SsimMode::RgbAveraged,
        }
    }

    /// Sets the signal SSIM is computed over.
    pub const fn with_mode(mut self, mode: SsimMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the mean SSIM between `reference` and `distorted`.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
/// The score ranges over `(-1, 1]`; higher is better, and pixel-identical
/// images score exactly `1.0`. Each image must be at least 11x11 (the size of
/// the Gaussian window).
///
/// # Assumed input
///
/// - **Value range:** any full-range signal. `L` is the largest sample of the
///   declared bit depth, or `1.0` for floating point (Wang, Bovik, Sheikh &
///   Simoncelli, *"Image Quality Assessment: From Error Visibility to Structural
///   Similarity"*, IEEE TIP 2004, equation 7).
/// - **Encoding:** any transfer function; the samples are scored as they are.
///   The evidence that the score follows perceived quality is for SDR images. On
///   PQ or HLG the score compares code values and is not a perceptual HDR score.
/// - **Color:** any primaries. The metric is defined for one gray plane, and the
///   modes say how a color image becomes one: the authors use luma.
/// - **Viewing conditions:** none are fixed, but the window size implies a scale.
///   For viewing from 3 to 5 image heights, the authors [advise] averaging and
///   downsampling the image to about 256 pixels first. This implementation does
///   not do that, like their `ssim_index.m`.
/// - **Alpha** is ignored.
///
/// [advise]: https://ece.uwaterloo.ca/~z70wang/research/ssim/
///
/// # Errors
///
/// - [`Error::DimensionMismatch`](crate::Error::DimensionMismatch),
///   [`Error::BitDepthMismatch`](crate::Error::BitDepthMismatch), or
///   [`Error::ColorMismatch`](crate::Error::ColorMismatch) if the images differ
///   in size, bit depth, or color space.
/// - [`Error::UnsupportedColor`](crate::Error::UnsupportedColor) in the `Luma709`
///   mode if the primaries are not those of BT.709.
/// - [`Error::ImageTooSmall`](crate::Error::ImageTooSmall) if either dimension is
///   below 11 pixels.
///
/// # Examples
///
/// ```
/// use iqa::{Image, SsimOptions, ssim};
///
/// let reference = Image::srgb8(11, 11, vec![128; 11 * 11 * 3])?;
/// let distorted = Image::srgb8(11, 11, vec![130; 11 * 11 * 3])?;
/// let score = ssim(&reference, &distorted, SsimOptions::default())?;
/// assert!(score <= 1.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, SsimOptions, ssim};
///
/// let rgb = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let gray = Image::gray8(11, 11, vec![0; 11 * 11])?;
/// let _ = ssim(&rgb, &gray, SsimOptions::default()); // channel mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// ```compile_fail
/// use iqa::{Image, SsimOptions, ssim};
///
/// let eight = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let sixteen = Image::srgb16(11, 11, vec![0; 11 * 11 * 3])?;
/// let _ = ssim(&eight, &sixteen, SsimOptions::default()); // bit-depth mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn ssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: SsimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let luma = opts.mode.luma_weights(reference.color_space(), "SSIM")?;
    reference.check_min_size(WINDOW as u32)?;

    let l = reference.max_value();
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);
    Ok(average_signals(reference, distorted, luma, |r, d| {
        ssim_of_signal(r, d, c1, c2)
    }))
}

/// Mean SSIM of one signal of each image.
fn ssim_of_signal<F: PixelFormat>(
    reference: Signal<'_, F>,
    distorted: Signal<'_, F>,
    c1: f64,
    c2: f64,
) -> f64 {
    let (width, height) = reference.dimensions();
    let mut map = SsimRows::new(width, Term::Full, c1, c2);
    let mut mean = Mean::default();
    let (mut r, mut d) = (vec![0.0; width], vec![0.0; width]);
    for y in 0..height {
        reference.read_row(y, &mut r);
        distorted.read_row(y, &mut d);
        if let Some(values) = map.push(&r, &d) {
            mean.add_row(values);
        }
    }
    mean.get()
}

/// One plane of an image, read a row at a time: a color channel, or luma.
#[derive(Clone, Copy)]
pub(crate) struct Signal<'a, F: PixelFormat> {
    image: ImageView<'a, F>,
    source: Source,
}

#[derive(Clone, Copy)]
enum Source {
    Channel(usize),
    Luma([f64; 3]),
}

impl<F: PixelFormat> Signal<'_, F> {
    /// Width and height in pixels.
    pub(crate) fn dimensions(&self) -> (usize, usize) {
        let (width, height) = self.image.dimensions();
        (width as usize, height as usize)
    }

    /// Reads row `y` into `row`, which is as long as the image is wide.
    pub(crate) fn read_row(&self, y: usize, row: &mut [f64]) {
        let y = y as u32;
        match self.source {
            Source::Channel(c) => {
                for (x, value) in (0..).zip(row) {
                    *value = self.image.sample_at(x, y, c);
                }
            }
            Source::Luma(weights) => {
                for (x, value) in (0..).zip(row) {
                    *value = self.image.luma_at(x, y, weights);
                }
            }
        }
    }
}

/// Scores the luma of the images if `luma` has its weights, and otherwise each
/// color channel, which are then averaged.
pub(crate) fn average_signals<'a, F: PixelFormat>(
    reference: ImageView<'a, F>,
    distorted: ImageView<'a, F>,
    luma: Option<[f64; 3]>,
    score: impl Fn(Signal<'a, F>, Signal<'a, F>) -> f64,
) -> f64 {
    let score_source = |source| {
        let [r, d] = [reference, distorted].map(|image| Signal { image, source });
        score(r, d)
    };
    match luma {
        Some(weights) => score_source(Source::Luma(weights)),
        None => {
            let channels = reference.color_channels();
            let total: f64 = (0..channels)
                .map(|c| score_source(Source::Channel(c)))
                .sum();
            total / channels as f64
        }
    }
}

/// The 11 weights of the Gaussian window along one axis. They sum to 1.0.
///
/// The square window is the product of this one with itself, so filtering the
/// rows and then the columns gives the same result as filtering with the square.
fn gaussian_window() -> [f64; WINDOW] {
    let center = (WINDOW as f64 - 1.0) / 2.0;
    let weights: [f64; WINDOW] = std::array::from_fn(|i| {
        let d = i as f64 - center;
        // `2σ²` is grouped as `2 * (σ * σ)` so each operator is independently
        // meaningful: written flat as `2.0 * SIGMA * SIGMA`, swapping the last
        // `*` for `+` yields the same 4.5 at σ = 1.5, an equivalent mutation no
        // test could catch.
        (-(d * d) / (2.0 * (SIGMA * SIGMA))).exp()
    });
    let sum: f64 = weights.iter().sum();
    weights.map(|w| w / sum)
}

/// A sum that keeps the rounding error of each addition, so its own error does
/// not grow with the number of values (Knuth's two-sum).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sum {
    sum: f64,
    error: f64,
}

impl Sum {
    pub(crate) fn add(&mut self, value: f64) {
        let sum = self.sum + value;
        let added = sum - self.sum;
        self.error += (self.sum - (sum - added)) + (value - added);
        self.sum = sum;
    }

    pub(crate) fn get(self) -> f64 {
        self.sum + self.error
    }
}

/// The mean of a map that arrives a row at a time.
#[derive(Clone, Copy, Default)]
pub(crate) struct Mean {
    sum: Sum,
    count: usize,
}

impl Mean {
    pub(crate) fn add_row(&mut self, values: &[f64]) {
        for &value in values {
            self.sum.add(value);
        }
        self.count += values.len();
    }

    pub(crate) fn get(self) -> f64 {
        self.sum.get() / self.count as f64
    }
}

/// Which value [`SsimRows`] computes at each window position.
#[derive(Clone, Copy)]
pub(crate) enum Term {
    /// The whole structural similarity.
    Full,
    /// Only the contrast-structure term `cs = (2σxy + C2) / (σx² + σy² + C2)`,
    /// which MS-SSIM and IW-SSIM take from every scale but the coarsest.
    #[cfg_attr(
        not(any(feature = "ms-ssim", feature = "iw-ssim")),
        allow(dead_code, reason = "only the multi-scale metrics use it")
    )]
    ContrastStructure,
}

/// The SSIM map of two planes, computed one row at a time.
///
/// The planes go in row by row through [`push`](Self::push). The map has one
/// value for each position where the 11x11 window fits, so it is 10 smaller than
/// the planes in each direction. Only the statistics of the last 11 rows are
/// kept: the memory grows with the width and not with the height.
///
/// Each statistic is computed along the rows first and then along the columns.
/// The variance of a window is the weighted mean of the variances of its rows,
/// plus the variance of the means of its rows; the covariance likewise. Unlike
/// `E[x²] − E[x]²`, this subtracts no two large numbers from each other, so
/// the variance of a flat area is as good as zero at every bit depth.
///
/// Swapping the planes swaps terms that are only multiplied or added, so the
/// result is the same to the last bit. For equal planes the numerator and the
/// denominator are the same number, so every value is exactly 1.0.
pub(crate) struct SsimRows {
    term: Term,
    c1: f64,
    c2: f64,
    window: [f64; WINDOW],
    /// The last rows pushed: row `y` is at `y % WINDOW`.
    rows: [RowStatistics; WINDOW],
    pushed: usize,
    values: Vec<f64>,
}

/// Weighted statistics of the 11 samples of one row under each window position.
struct RowStatistics {
    mean_a: Vec<f64>,
    mean_b: Vec<f64>,
    var_a: Vec<f64>,
    var_b: Vec<f64>,
    cov: Vec<f64>,
}

/// How many window positions of a row are computed at a time, so that the
/// statistics of 11 rows of them stay in the L1 or L2 cache.
const BLOCK: usize = 128;

impl SsimRows {
    /// Prepares the map of planes that are `width` samples wide, which must be at
    /// least the window.
    pub(crate) fn new(width: usize, term: Term, c1: f64, c2: f64) -> Self {
        let positions = width - WINDOW + 1;
        let zeros = || vec![0.0; positions];
        Self {
            term,
            c1,
            c2,
            window: gaussian_window(),
            rows: std::array::from_fn(|_| RowStatistics {
                mean_a: zeros(),
                mean_b: zeros(),
                var_a: zeros(),
                var_b: zeros(),
                cov: zeros(),
            }),
            pushed: 0,
            values: zeros(),
        }
    }

    /// How many rows of the planes were pushed.
    #[cfg(feature = "iw-ssim")]
    pub(crate) fn pushed(&self) -> usize {
        self.pushed
    }

    /// Takes the next row of both planes. From the 11th on, returns the row of the
    /// map for the windows that end in it.
    pub(crate) fn push(&mut self, a: &[f64], b: &[f64]) -> Option<&[f64]> {
        let row = &mut self.rows[self.pushed % WINDOW];
        for start in (0..self.values.len()).step_by(BLOCK) {
            row.measure(&self.window, a, b, start);
        }
        self.pushed += 1;
        if self.pushed < WINDOW {
            return None;
        }
        for start in (0..self.values.len()).step_by(BLOCK) {
            self.combine(start);
        }
        Some(&self.values)
    }

    /// Computes a block of the map from the statistics of the last 11 rows.
    fn combine(&mut self, start: usize) {
        let end = (start + BLOCK).min(self.values.len());
        let n = end - start;
        // The oldest row is the one that the next push replaces.
        let oldest = self.pushed % WINDOW;
        let rows = (0..WINDOW).map(|j| &self.rows[(oldest + j) % WINDOW]);
        let rows = self.window.into_iter().zip(rows);

        let (mut mu_a, mut mu_b) = ([0.0; BLOCK], [0.0; BLOCK]);
        for (w, row) in rows.clone() {
            let (mean_a, mean_b) = (&row.mean_a[start..end], &row.mean_b[start..end]);
            for x in 0..n {
                mu_a[x] += w * mean_a[x];
                mu_b[x] += w * mean_b[x];
            }
        }

        let (mut var_a, mut var_b, mut cov) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
        for (w, row) in rows {
            let (mean_a, mean_b) = (&row.mean_a[start..end], &row.mean_b[start..end]);
            let (row_a, row_b) = (&row.var_a[start..end], &row.var_b[start..end]);
            let row_cov = &row.cov[start..end];
            for x in 0..n {
                let da = mean_a[x] - mu_a[x];
                let db = mean_b[x] - mu_b[x];
                var_a[x] += w * (row_a[x] + da * da);
                var_b[x] += w * (row_b[x] + db * db);
                cov[x] += w * (row_cov[x] + da * db);
            }
        }

        let (c1, c2) = (self.c1, self.c2);
        let values = &mut self.values[start..end];
        match self.term {
            Term::Full => {
                for x in 0..n {
                    values[x] = ((2.0 * (mu_a[x] * mu_b[x]) + c1) * (2.0 * cov[x] + c2))
                        / ((mu_a[x] * mu_a[x] + mu_b[x] * mu_b[x] + c1)
                            * (var_a[x] + var_b[x] + c2));
                }
            }
            Term::ContrastStructure => {
                for x in 0..n {
                    values[x] = (2.0 * cov[x] + c2) / (var_a[x] + var_b[x] + c2);
                }
            }
        }
    }
}

impl RowStatistics {
    /// Computes the block of statistics from `start` on of the rows `a` and `b`.
    fn measure(&mut self, window: &[f64; WINDOW], a: &[f64], b: &[f64], start: usize) {
        let end = (start + BLOCK).min(self.cov.len());
        let n = end - start;
        let (mean_a, mean_b) = (&mut self.mean_a[start..end], &mut self.mean_b[start..end]);
        mean_a.fill(0.0);
        mean_b.fill(0.0);
        for (i, &w) in window.iter().enumerate() {
            let (a, b) = (&a[start + i..end + i], &b[start + i..end + i]);
            for x in 0..n {
                mean_a[x] += w * a[x];
                mean_b[x] += w * b[x];
            }
        }

        let (var_a, var_b) = (&mut self.var_a[start..end], &mut self.var_b[start..end]);
        let cov = &mut self.cov[start..end];
        var_a.fill(0.0);
        var_b.fill(0.0);
        cov.fill(0.0);
        for (i, &w) in window.iter().enumerate() {
            let (a, b) = (&a[start + i..end + i], &b[start + i..end + i]);
            for x in 0..n {
                let da = a[x] - mean_a[x];
                let db = b[x] - mean_b[x];
                var_a[x] += w * (da * da);
                var_b[x] += w * (db * db);
                cov[x] += w * (da * db);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::image::Image;

    /// An 11x11 solid sRGB image filled with `value` in every color channel.
    fn solid_srgb8(value: u8) -> Image<crate::format::Rgb8> {
        Image::srgb8(11, 11, vec![value; 11 * 11 * 3]).unwrap()
    }

    #[test]
    fn identical_images_are_one() {
        let img = solid_srgb8(100);
        let score = ssim(&img, &img, SsimOptions::default()).unwrap();
        assert!((score - 1.0).abs() < 1e-12, "expected 1.0, got {score}");
    }

    #[test]
    fn gaussian_window_sums_to_one_and_is_symmetric() {
        let window = gaussian_window();
        let sum: f64 = window.iter().sum();
        assert!((sum - 1.0).abs() < 1e-15, "window sum was {sum}");
        for i in 0..WINDOW {
            assert_eq!(window[i], window[WINDOW - 1 - i]);
            assert!(window[5] >= window[i]);
        }
    }

    #[test]
    fn sum_keeps_what_plain_addition_loses() {
        // Added one at a time, each of these is lost beside 2^53.
        let mut sum = Sum::default();
        sum.add(2.0_f64.powi(53));
        for _ in 0..1000 {
            sum.add(1.0);
        }
        sum.add(-(2.0_f64.powi(53)));
        assert_eq!(sum.get(), 1000.0);

        // The same with a large value after the small ones.
        let mut sum = Sum::default();
        for value in [1.0, 1e100, 1.0, -1e100] {
            sum.add(value);
        }
        assert_eq!(sum.get(), 2.0);
    }

    /// `(full, cs)` at one window position, straight from the definition: a loop
    /// over the 11x11 window for the means, and one for the variances. This is how
    /// the map was computed before the passes were separated.
    fn direct(
        [a, b]: [&[f64]; 2],
        width: usize,
        (x0, y0): (usize, usize),
        c1: f64,
        c2: f64,
    ) -> (f64, f64) {
        let gauss = |i: usize| (-(i as f64 - 5.0).powi(2) / (2.0 * 1.5 * 1.5)).exp();
        let square = || (0..11).flat_map(|j| (0..11).map(move |i| (i, j)));
        let total: f64 = square().map(|(i, j)| gauss(i) * gauss(j)).sum();
        let mean = |f: &dyn Fn(usize) -> f64| -> f64 {
            square()
                .map(|(i, j)| gauss(i) * gauss(j) / total * f((y0 + j) * width + x0 + i))
                .sum()
        };
        let (ma, mb) = (mean(&|k| a[k]), mean(&|k| b[k]));
        let va = mean(&|k| (a[k] - ma).powi(2));
        let vb = mean(&|k| (b[k] - mb).powi(2));
        let cov = mean(&|k| (a[k] - ma) * (b[k] - mb));
        let cs = (2.0 * cov + c2) / (va + vb + c2);
        ((2.0 * ma * mb + c1) / (ma * ma + mb * mb + c1) * cs, cs)
    }

    #[test]
    fn map_matches_the_definition_at_every_position() {
        // Wider than two blocks, and the last block is not full.
        let (width, height) = (2 * BLOCK + 37, 26);
        let mut state = 7_u32;
        let mut noise = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 24)
        };
        let a: Vec<f64> = (0..width * height).map(|_| noise()).collect();
        let b: Vec<f64> = a.iter().map(|v| 0.7 * v + 0.3 * noise()).collect();
        let (c1, c2) = (6.5025, 58.5225);

        let mut full = SsimRows::new(width, Term::Full, c1, c2);
        let mut cs = SsimRows::new(width, Term::ContrastStructure, c1, c2);
        let mut map_height = 0;
        for (y, (a_row, b_row)) in a.chunks(width).zip(b.chunks(width)).enumerate() {
            let full = full.push(a_row, b_row);
            let cs = cs.push(a_row, b_row);
            assert_eq!(full.is_some(), y >= 10, "row {y}");
            assert_eq!(cs.is_some(), y >= 10, "row {y}");
            let (Some(full), Some(cs)) = (full, cs) else {
                continue;
            };
            assert_eq!((full.len(), cs.len()), (width - 10, width - 10));
            for x in 0..width - 10 {
                let want = direct([&a, &b], width, (x, y - 10), c1, c2);
                assert!((full[x] - want.0).abs() < 1e-13, "full at {x}, {y}");
                assert!((cs[x] - want.1).abs() < 1e-13, "cs at {x}, {y}");
            }
            map_height += 1;
        }
        assert_eq!(map_height, height - 10);
    }

    #[test]
    fn solid_offset_matches_closed_form() {
        // With both images uniform, every window has zero variance and
        // covariance, so SSIM collapses to (2ab + C1) / (a² + b² + C1).
        let reference = solid_srgb8(100);
        let distorted = solid_srgb8(120);
        let score = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        let c1 = (K1 * 255.0_f64).powi(2);
        let expected = (2.0 * 100.0 * 120.0 + c1) / (100.0 * 100.0 + 120.0 * 120.0 + c1);
        assert!(
            (score - expected).abs() < 1e-9,
            "got {score}, want {expected}"
        );
    }

    #[test]
    fn distortion_lowers_the_score() {
        let reference = solid_srgb8(128);
        let mut data = vec![128u8; 11 * 11 * 3];
        for (i, sample) in data.iter_mut().enumerate() {
            if i % 7 == 0 {
                *sample = 160;
            }
        }
        let distorted = Image::srgb8(11, 11, data).unwrap();
        let score = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        assert!(score < 1.0, "distorted image scored {score}");
    }

    #[test]
    fn luma_weights_blue_channel_lightly() {
        // Distort only blue: Luma709 weights it at 0.0722, so its score stays
        // closer to 1.0 than the channel-averaged result.
        let reference = solid_srgb8(128);
        let mut data = vec![128u8; 11 * 11 * 3];
        for px in data.chunks_mut(3) {
            px[2] = 180; // blue channel
        }
        let distorted = Image::srgb8(11, 11, data).unwrap();
        let rgb = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        let luma = ssim(
            &reference,
            &distorted,
            SsimOptions::new().with_mode(SsimMode::Luma709),
        )
        .unwrap();
        assert!(luma > rgb, "rgb={rgb}, luma={luma}");
    }

    #[test]
    fn image_below_window_is_rejected() {
        let img = Image::srgb8(10, 10, vec![0; 10 * 10 * 3]).unwrap();
        let err = ssim(&img, &img, SsimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::ImageTooSmall(10, 10, 11)));
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let a = Image::srgb8(11, 11, vec![0; 11 * 11 * 3]).unwrap();
        let b = Image::srgb8(12, 11, vec![0; 12 * 11 * 3]).unwrap();
        let err = ssim(&a, &b, SsimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::DimensionMismatch { .. }));
    }
}
