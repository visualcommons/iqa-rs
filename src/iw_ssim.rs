//! Information content weighted structural similarity index (IW-SSIM).
//!
//! IW-SSIM is a native implementation of the metric introduced by Wang and Li
//! (*"Information Content Weighting for Perceptual Image Quality Assessment"*,
//! IEEE TIP 2011). It is a direct extension of [MS-SSIM](crate::ms_ssim): the
//! same per-scale structural-similarity machinery, but the uniform spatial
//! averaging is replaced by an *information-content* weighting derived from a
//! Gaussian Scale Mixture (GSM) model of the wavelet coefficients plus an HVS
//! internal-noise term.
//!
//! Concretely, both images are decomposed into a five-level **Laplacian
//! pyramid** (a sqrt(2)-scaled binomial-5 filter with reflect-about-the-edge
//! boundaries). At each scale the 11x11 Gaussian window (σ = 1.5) from [`ssim`]
//! slides over the *band* and yields a contrast-structure (`cs`) map; the
//! coarsest scale (the low-pass residual) additionally folds in the luminance
//! term to form a full-SSIM map. For every scale but the coarsest, a per-pixel
//! information-content weight is estimated from the reference/distorted band
//! coefficients, and the band's map is pooled as a weighted mean
//! `Σ(map · iw) / Σ(iw)` instead of a flat average. The coarsest scale is pooled
//! uniformly. The per-scale results are combined as a weighted product with the
//! MS-SSIM weights:
//!
//! ```text
//! IW-SSIM = ∏ pool[i]^w[i],  w = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
//! ```
//!
//! Scores lie in `(-1, 1]`, higher is better, and pixel-identical images score
//! exactly `1.0`.
//!
//! # License
//!
//! The information-content weighting is a port of the authors' `info_content_weight_map.m`,
//! which they publish without a license. The `iw-ssim` feature is therefore not in `default`
//! or `full`. See `THIRD-PARTY-NOTICES.md`.
//!
//! # Scale count
//!
//! The canonical metric uses five scales, which the reference requires an image
//! of at least 176x176 for (the coarsest band must still admit the 11x11
//! window). To stay well-defined for ordinary images, this implementation uses
//! *up to* five scales — the most that keep every scale at least 11 pixels —
//! and renormalizes the weights of the scales it uses so they sum to one. A
//! single-scale evaluation reduces to plain [`ssim`]. At 176x176 and larger all
//! five scales run, matching the reference.
//!
//! # Singular covariance
//!
//! The weights need the inverse of the covariance of each reference band. It has
//! none for some synthetic images, such as a linear gradient, and `iwssim.m` then
//! inverts eigenvalues that are only rounding errors. This implementation takes an
//! eigenvalue of up to 1e-12 of the largest one to be zero and leaves it out of the
//! inverse, so the score of such an image does not depend on rounding.
//!
//! # Memory
//!
//! The images are read a row at a time, twice: the weights depend on the
//! covariance of the whole reference band, so a first pass over the reference
//! collects it, and a second pass over both images computes and pools the maps.
//! The working memory grows with the width of the images and not with their
//! height.
//!
//! [`ssim`]: crate::ssim()

use crate::error::Result;
use crate::format::PixelFormat;
use crate::image::{BitDepth, ImageView};
use crate::ssim::{K1, K2, Mean, Signal, SsimMode, SsimRows, Sum, Term, WINDOW, average_signals};

/// Maximum number of pyramid scales (the canonical IW-SSIM uses five).
const MAX_SCALES: usize = 5;

/// Per-scale weights from Wang, Simoncelli & Bovik (2003), finest scale first —
/// shared with MS-SSIM, as IW-SSIM only changes the *pooling*, not the weights.
const WEIGHTS: [f64; MAX_SCALES] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// Side length of the spatial neighborhood used by the GSM model (`blk_size`).
const BLK: usize = 3;

/// HVS internal-noise variance for an 8-bit signal (`sigma_nsq`), the default
/// from Sheikh & Bovik (2006). Scaled by `(L / 255)²` for other bit depths so
/// the noise model tracks the coefficient magnitudes, which grow with `L`.
const SIGMA_NSQ_8BIT: f64 = 0.4;

/// Lower bound applied to each per-scale pooled factor before exponentiation, so
/// the weighted product stays finite even if a factor is non-positive (a
/// fractional power of a negative base is `NaN`). Mirrors MS-SSIM's floor.
const TERM_FLOOR: f64 = 1e-12;

/// Eigenvalues of a covariance up to this fraction of the largest one count as
/// zero.
///
/// Where one should be zero, rounding gave at most 7e-15 of the largest, measured
/// on gradients of up to 4090x4100. A real one can be small too: the noise from
/// rounding samples to 16 bits has a variance of 1/12, some 1e-11 of the largest
/// eigenvalue of a band of full contrast.
const NEGLIGIBLE_EIGENVALUE: f64 = 1e-12;

/// Numerical tolerance used by the reference for clamping near-zero quantities.
const TOL: f64 = 1e-15;

/// Options controlling an IW-SSIM computation.
///
/// IW-SSIM reuses [`SsimMode`], so the color handling matches [`ssim`](crate::ssim())
/// exactly.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct IwssimOptions {
    /// The signal IW-SSIM is computed over.
    pub mode: SsimMode,
}

impl IwssimOptions {
    /// The default options.
    pub const fn new() -> Self {
        Self {
            mode: SsimMode::RgbAveraged,
        }
    }

    /// Sets the signal IW-SSIM is computed over.
    pub const fn with_mode(mut self, mode: SsimMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Computes the IW-SSIM between `reference` and `distorted`.
///
/// Each image is an `&Image` or an [`ImageView`]. Both share the pixel format
/// `F`, so a difference in channel layout or sample type is rejected by the
/// compiler rather than at run time.
/// The score ranges over `(-1, 1]`; higher is better, and pixel-identical
/// images score exactly `1.0`. Each image must be at least 11x11 (the size of
/// the Gaussian window). The metric uses up to five pyramid scales, dropping
/// coarser scales (and renormalizing their weights) for images too small to
/// hold them; all five run at 176x176 and larger, matching the reference.
///
/// Unlike SSIM and MS-SSIM, IW-SSIM is **not symmetric**: its weights come from
/// a model of the *reference*, so swapping the arguments can change the score.
///
/// # Assumed input
///
/// - **Value range:** any full-range signal. The constants of the reference (Wang
///   & Li, *"Information Content Weighting for Perceptual Image Quality
///   Assessment"*, IEEE TIP 2011) are for 8-bit samples; those that depend on the
///   range, the noise variance included, are scaled to the declared bit depth.
/// - **Encoding:** any transfer function; the samples are scored as they are.
///   The evidence that the score follows perceived quality is for SDR images. On
///   PQ or HLG the score compares code values and is not a perceptual HDR score.
/// - **Color:** any primaries. The metric is defined for one gray plane, and the
///   modes say how a color image becomes one: the authors use luma.
/// - **Viewing conditions:** those of the [MS-SSIM](crate::msssim) scale weights,
///   which it reuses: 32 pixels per degree of visual angle.
/// - **Alpha** is ignored.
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
/// use iqa::{Image, IwssimOptions, iwssim};
///
/// let reference = Image::srgb8(32, 32, vec![128; 32 * 32 * 3])?;
/// let distorted = Image::srgb8(32, 32, vec![130; 32 * 32 * 3])?;
/// let score = iwssim(&reference, &distorted, IwssimOptions::default())?;
/// assert!(score <= 1.0);
/// # Ok::<(), iqa::Error>(())
/// ```
///
/// Comparing two different pixel formats does not type-check:
///
/// ```compile_fail
/// use iqa::{Image, IwssimOptions, iwssim};
///
/// let rgb = Image::srgb8(11, 11, vec![0; 11 * 11 * 3])?;
/// let gray = Image::gray8(11, 11, vec![0; 11 * 11])?;
/// let _ = iwssim(&rgb, &gray, IwssimOptions::default()); // channel mismatch
/// # Ok::<(), iqa::Error>(())
/// ```
pub fn iwssim<'a, F: PixelFormat>(
    reference: impl Into<ImageView<'a, F>>,
    distorted: impl Into<ImageView<'a, F>>,
    opts: IwssimOptions,
) -> Result<f64> {
    let (reference, distorted) = (reference.into(), distorted.into());
    reference.check_same_kind(&distorted)?;
    let luma = opts.mode.luma_weights(reference.color_space(), "IW-SSIM")?;
    reference.check_min_size(WINDOW as u32)?;

    // The reference's tolerances (`TOL`) are absolute and chosen for integer
    // code values, so float samples are scored in the 8-bit range. Integer
    // samples keep theirs, as the reference's do.
    let scale = match reference.bit_depth() {
        BitDepth::Float => 255.0,
        _ => 1.0,
    };
    let l = reference.max_value() * scale;
    let c1 = (K1 * l).powi(2);
    let c2 = (K2 * l).powi(2);
    let sigma_nsq = SIGMA_NSQ_8BIT * (l / 255.0).powi(2);

    Ok(average_signals(reference, distorted, luma, |r, d| {
        iwssim_of_signal(r, d, scale, c1, c2, sigma_nsq)
    }))
}

// ---------------------------------------------------------------------------
// Core: IW-SSIM of a single signal.
// ---------------------------------------------------------------------------

/// IW-SSIM of one signal of each image, multiplied by `scale`, given the SSIM
/// stabilizing constants plus the (bit-depth-scaled) GSM noise term.
fn iwssim_of_signal<F: PixelFormat>(
    reference: Signal<'_, F>,
    distorted: Signal<'_, F>,
    scale: f64,
    c1: f64,
    c2: f64,
    sigma_nsq: f64,
) -> f64 {
    let (width, height) = reference.dimensions();
    let nsc = num_scales(width, height);
    let read_row = |signal: &Signal<'_, F>, y, row: &mut [f64]| {
        signal.read_row(y, row);
        for value in row {
            *value *= scale;
        }
    };
    let mut row = vec![0.0; width];

    // First pass: the covariance of each band-pass scale of the reference.
    let mut pyr_ref = Pyramid::new(width, height, nsc);
    let mut covariances: Vec<Covariance> = (0..nsc - 1)
        .map(|s| Covariance::new(pyr_ref.band(s), pyr_ref.parent(s)))
        .collect();
    if !covariances.is_empty() {
        for y in 0..height {
            read_row(&reference, y, &mut row);
            pyr_ref.push(&row);
            for (s, covariance) in covariances.iter_mut().enumerate() {
                covariance.advance(pyr_ref.band(s), pyr_ref.parent(s));
            }
        }
    }

    // Second pass: the similarity maps, and their pooling.
    let mut pyr_ref = Pyramid::new(width, height, nsc);
    let mut pyr_dist = Pyramid::new(width, height, nsc);
    let mut pools: Vec<BandPool> = covariances
        .into_iter()
        .enumerate()
        .map(|(s, covariance)| {
            let model = GsmModel::new(covariance, sigma_nsq);
            BandPool::new(pyr_ref.band(s), pyr_ref.parent(s), model, c1, c2)
        })
        .collect();
    let mut residual = ResidualPool::new(pyr_ref.band(nsc - 1), c1, c2);
    for y in 0..height {
        read_row(&reference, y, &mut row);
        pyr_ref.push(&row);
        read_row(&distorted, y, &mut row);
        pyr_dist.push(&row);
        for (s, pool) in pools.iter_mut().enumerate() {
            pool.advance(pyr_ref.band(s), pyr_dist.band(s), pyr_ref.parent(s));
        }
        residual.advance(pyr_ref.band(nsc - 1), pyr_dist.band(nsc - 1));
    }

    let pooled = pools.iter().map(|pool| pool.mean.get());
    pooled
        .chain([residual.mean.get()])
        .zip(scale_weights(nsc))
        .map(|(pooled, weight)| pooled.max(TERM_FLOOR).powf(weight))
        .product()
}

/// Pools one band-pass scale: its contrast-structure map, weighted by
/// information content.
struct BandPool {
    model: GsmModel,
    parent: ParentRow,
    map: SsimRows,
    /// Height of the map, and how many of its rows are pooled.
    map_height: usize,
    pooled: usize,
    weights: Vec<f64>,
    mean: WeightedMean,
}

/// Distance from the first row or column of an 11x11 window to its center.
const CENTER: usize = WINDOW / 2;

impl BandPool {
    fn new(band: &Rows, parent: Option<&Rows>, model: GsmModel, c1: f64, c2: f64) -> Self {
        Self {
            model,
            parent: ParentRow::new(band.width, parent),
            map: SsimRows::new(band.width, Term::ContrastStructure, c1, c2),
            map_height: band.height - WINDOW + 1,
            pooled: 0,
            weights: vec![0.0; band.width - WINDOW + 1],
            mean: WeightedMean::default(),
        }
    }

    /// Pools every row of the map whose inputs are there.
    ///
    /// The weight of a window is that of the block at its center. The reference
    /// computes the weights of all blocks and then crops them to these.
    fn advance(&mut self, band_r: &Rows, band_d: &Rows, parent: Option<&Rows>) {
        while self.pooled < self.map_height {
            let last = self.pooled + WINDOW - 1;
            let center = self.pooled + CENTER;
            if last >= band_r.end || !self.parent.load(center, parent) {
                return;
            }
            let rows = Neighborhoods::new(band_r, center, &self.parent);
            let distorted = band_d.around(center);
            for (x, weight) in (CENTER..).zip(&mut self.weights) {
                *weight = self.model.weight(&rows, &distorted, x);
            }
            // The first row of the map needs 11 rows of the bands, and each one
            // after it needs one more.
            for y in self.map.pushed()..last {
                self.map.push(band_r.row(y), band_d.row(y));
            }
            let similarity = self.map.push(band_r.row(last), band_d.row(last));
            let similarity =
                similarity.expect("11 rows are there from the first row of the map on");
            self.mean.add_row(similarity, &self.weights);
            self.pooled += 1;
        }
    }
}

/// Pools the coarsest scale, the low-pass residual: the full SSIM, which folds in
/// luminance, with equal weights.
struct ResidualPool {
    map: SsimRows,
    mean: Mean,
}

impl ResidualPool {
    fn new(residual: &Rows, c1: f64, c2: f64) -> Self {
        Self {
            map: SsimRows::new(residual.width, Term::Full, c1, c2),
            mean: Mean::default(),
        }
    }

    fn advance(&mut self, residual_r: &Rows, residual_d: &Rows) {
        for y in self.map.pushed()..residual_r.end {
            if let Some(values) = self.map.push(residual_r.row(y), residual_d.row(y)) {
                self.mean.add_row(values);
            }
        }
    }
}

/// The information-weighted mean `Σ(term · weight) / Σ(weight)` of a map.
#[derive(Default)]
struct WeightedMean {
    weighted: Sum,
    weight: Sum,
    plain: Mean,
}

impl WeightedMean {
    fn add_row(&mut self, terms: &[f64], weights: &[f64]) {
        for (&term, &weight) in terms.iter().zip(weights) {
            self.weighted.add(term * weight);
            self.weight.add(weight);
        }
        self.plain.add_row(terms);
    }

    /// If the weights sum to zero (e.g. a flat band whose information content is
    /// everywhere zero), this is the uniform mean so the result stays finite — the
    /// reference would divide by zero there.
    fn get(&self) -> f64 {
        let weight = self.weight.get();
        if weight > 0.0 {
            self.weighted.get() / weight
        } else {
            self.plain.get()
        }
    }
}

/// Number of pyramid scales to use for a `w`×`h` signal: up to [`MAX_SCALES`],
/// stopping before any scale would fall below the 11-pixel window. Equivalent to
/// the reference's `min(size) >= win_size * 2^(Nsc-1)` requirement, but adaptive.
fn num_scales(w: usize, h: usize) -> usize {
    let min_dim = w.min(h);
    let mut nsc = 1;
    while nsc < MAX_SCALES && min_dim >= WINDOW * (1 << nsc) {
        nsc += 1;
    }
    nsc
}

/// The index of the parent (next-coarser) reference band to fold into band-pass
/// scale `s`'s GSM neighborhood, or `None` when no parent applies.
///
/// The reference includes the parent for every band-pass scale *except* the last
/// one (scale `nsc - 2`), whose parent would be the low-pass residual rather than
/// another band-pass band — matching `parent & (nband < Nsc-1)` in `iwssim.m`.
/// Returned as an index (not a borrow) so the gating *and* the `s + 1` offset are
/// pinned by a direct unit test, independent of the per-scale numerics.
fn parent_scale(s: usize, nsc: usize) -> Option<usize> {
    if s + 1 < nsc - 1 { Some(s + 1) } else { None }
}

/// The first `scales` of [`WEIGHTS`], renormalized to sum to one.
fn scale_weights(scales: usize) -> Vec<f64> {
    let used = &WEIGHTS[..scales];
    let sum: f64 = used.iter().sum();
    used.iter().map(|w| w / sum).collect()
}

// ---------------------------------------------------------------------------
// Laplacian pyramid (port of matlabPyrTools `buildLpyr`, default `binom5`
// filter and `reflect1` edges).
// ---------------------------------------------------------------------------

/// The sqrt(2)-scaled binomial-5 low-pass filter `namedFilter('binom5')`.
fn binom5() -> [f64; 5] {
    let s = 2.0_f64.sqrt();
    [0.0625 * s, 0.25 * s, 0.375 * s, 0.25 * s, 0.0625 * s]
}

/// Reflects index `i` into `[0, n)` about the edge *pixels* (whole-sample
/// symmetric), the `reflect1` rule matlabPyrTools subsamples with.
#[inline]
fn reflect1(i: i64, n: i64) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut k = i % period;
    if k < 0 {
        k += period;
    }
    if k >= n {
        k = period - k;
    }
    k as usize
}

/// The last rows of a plane that is computed from top to bottom.
struct Rows {
    width: usize,
    /// Height of the whole plane.
    height: usize,
    /// How many rows are computed. The last `capacity` of them are kept.
    end: usize,
    capacity: usize,
    data: Vec<f64>,
}

impl Rows {
    fn new(width: usize, height: usize, capacity: usize) -> Self {
        Self {
            width,
            height,
            end: 0,
            capacity,
            data: vec![0.0; width * capacity],
        }
    }

    /// The buffer for the next row, in place of the oldest one.
    fn next(&mut self) -> &mut [f64] {
        let start = self.end % self.capacity * self.width;
        self.end += 1;
        &mut self.data[start..start + self.width]
    }

    /// Row `y` of the plane.
    fn row(&self, y: usize) -> &[f64] {
        assert!(
            y < self.end && self.end <= y + self.capacity,
            "row {y} is not among the last {} of {}",
            self.capacity,
            self.end
        );
        let start = y % self.capacity * self.width;
        &self.data[start..start + self.width]
    }

    /// Row `y` between the rows above and below it.
    fn around(&self, y: usize) -> [&[f64]; BLK] {
        [y - 1, y, y + 1].map(|y| self.row(y))
    }
}

/// How many rows of a band are kept.
///
/// The enlarged parent row `c` needs row `c / 2 + 1` of the parent, which is there
/// once the scale itself has about 13 rows more than `c`. By then its band has about
/// 10 rows more than `c`, and the window centered on `c` starts 5 rows above it. The
/// rest is a margin, as the last row of an image completes several rows at once.
const BAND_ROWS: usize = 24;

/// A Laplacian pyramid, finest band first, computed from top to bottom while the
/// rows of the image arrive.
struct Pyramid {
    levels: Vec<Level>,
    /// The low-pass residual, which is the coarsest band.
    residual: Rows,
}

/// One band-pass scale of a [`Pyramid`].
struct Level {
    filt: [f64; 5],
    /// The image at this scale.
    current: Rows,
    /// `current` at half the width.
    narrow: Rows,
    /// `current` at half the width and height, which is the next scale's image.
    low: Rows,
    /// `current` less what `low` retains of it.
    band: Rows,
    /// A row of `low` at the full height, and a filter's input row with the
    /// samples it needs beyond both ends.
    tall: Vec<f64>,
    padded: Vec<f64>,
}

impl Pyramid {
    /// Prepares a pyramid of `nsc` scales, `nsc - 1` of them band-pass.
    fn new(width: usize, height: usize, nsc: usize) -> Self {
        let (mut w, mut h) = (width, height);
        let levels = (0..nsc - 1)
            .map(|_| {
                let level = Level::new(w, h);
                (w, h) = (w.div_ceil(2), h.div_ceil(2));
                level
            })
            .collect();
        Self {
            levels,
            residual: Rows::new(w, h, BAND_ROWS),
        }
    }

    /// Band `s`; the last one is the low-pass residual.
    fn band(&self, s: usize) -> &Rows {
        self.levels
            .get(s)
            .map_or(&self.residual, |level| &level.band)
    }

    /// The band to fold into the neighborhoods of band-pass scale `s`, if any.
    fn parent(&self, s: usize) -> Option<&Rows> {
        parent_scale(s, self.levels.len() + 1).map(|parent| self.band(parent))
    }

    /// Takes the next row of the image, and computes every row of the bands that
    /// it completes.
    fn push(&mut self, row: &[f64]) {
        push_row(&mut self.levels, &mut self.residual, row);
    }
}

fn push_row(levels: &mut [Level], residual: &mut Rows, row: &[f64]) {
    let Some((level, coarser)) = levels.split_first_mut() else {
        residual.next().copy_from_slice(row);
        return;
    };
    level.current.next().copy_from_slice(row);
    down_w(row, &level.filt, &mut level.padded, level.narrow.next());
    // Row `k` at half the height is centered on row `2k` and reaches two rows
    // further, or to the last one.
    let input = level.current.end;
    while level.low.end < level.low.height
        && (2 * level.low.end + 2 < input || input == level.current.height)
    {
        down_h(&level.narrow, &level.filt, level.low.end, level.low.next());
        push_row(coarser, residual, level.low.row(level.low.end - 1));
        level.compute_band();
    }
}

impl Level {
    fn new(width: usize, height: usize) -> Self {
        let (low_w, low_h) = (width.div_ceil(2), height.div_ceil(2));
        Self {
            filt: binom5(),
            // The filters span five rows, or three at half the height.
            current: Rows::new(width, height, 5),
            narrow: Rows::new(low_w, height, 5),
            low: Rows::new(low_w, low_h, 3),
            band: Rows::new(width, height, BAND_ROWS),
            tall: vec![0.0; low_w],
            padded: vec![0.0; width + 4],
        }
    }

    /// Computes the rows of the band that the rows of `low` suffice for: expands
    /// `low` back to the size of `current` (rows, then columns), and subtracts it.
    fn compute_band(&mut self) {
        while self.band.end < self.band.height
            && (self.band.end / 2 + 1 < self.low.end || self.low.end == self.low.height)
        {
            let y = self.band.end;
            up_h(&self.low, &self.filt, y, self.band.height, &mut self.tall);
            let band = self.band.next();
            up_w(&self.tall, &self.filt, &mut self.padded, band);
            for (band, current) in band.iter_mut().zip(self.current.row(y)) {
                *band = current - *band;
            }
        }
    }
}

/// Correlate a row with `filt` and decimate by two (`corrDn` with a row filter
/// and step `[1 2]`). The output is `ceil(w / 2)` long. `padded` is scratch space
/// for `w + 4` samples.
fn down_w(row: &[f64], filt: &[f64; 5], padded: &mut [f64], out: &mut [f64]) {
    let w = row.len();
    padded[2..w + 2].copy_from_slice(row);
    for (at, x) in [(0, -2), (1, -1), (w + 2, w as i64), (w + 3, w as i64 + 1)] {
        padded[at] = row[reflect1(x, w as i64)];
    }
    for (value, samples) in out.iter_mut().zip(padded.windows(5).step_by(2)) {
        *value = filt.iter().zip(samples).map(|(f, v)| f * v).sum();
    }
}

/// Correlate a plane with `filt` along the height and decimate by two (`corrDn`
/// with a column filter and step `[2 1]`): computes row `k` of the result, which
/// is `ceil(h / 2)` high.
fn down_h(plane: &Rows, filt: &[f64; 5], k: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (t, &f) in filt.iter().enumerate() {
        let y = reflect1((2 * k + t) as i64 - 2, plane.height as i64);
        for (value, &v) in out.iter_mut().zip(plane.row(y)) {
            *value += f * v;
        }
    }
}

/// Upsample a row by two to the length of `out`, then convolve with `filt`
/// (`upConv` with a row filter and step `[1 2]`). `padded` is scratch space.
///
/// Upsampling puts a zero after each sample, so the samples meet every other
/// weight of the filter.
fn up_w(row: &[f64], filt: &[f64; 5], padded: &mut [f64], out: &mut [f64]) {
    let (n, w) = (row.len(), out.len() as i64);
    let padded = &mut padded[..n + 2];
    padded[1..=n].copy_from_slice(row);
    padded[0] = row[reflect1(-2, w) / 2];
    padded[n + 1] = row[reflect1(2 * n as i64, w) / 2];
    for (pair, v) in out.chunks_mut(2).zip(padded.windows(3)) {
        pair[0] = filt[0] * v[0] + filt[2] * v[1] + filt[4] * v[2];
        if let Some(odd) = pair.get_mut(1) {
            *odd = filt[1] * v[1] + filt[3] * v[2];
        }
    }
}

/// Upsample a plane by two along the height to `target_h`, then convolve with
/// `filt` (`upConv` with a column filter and step `[2 1]`): computes row `y`.
fn up_h(plane: &Rows, filt: &[f64; 5], y: usize, target_h: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (t, &f) in filt.iter().enumerate() {
        let yy = reflect1((y + t) as i64 - 2, target_h as i64);
        // The odd rows are the zeros that upsampling put in.
        if yy % 2 == 0 {
            for (value, &v) in out.iter_mut().zip(plane.row(yy / 2)) {
                *value += f * v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Information-content weights (port of `info_content_weight_map.m`).
// ---------------------------------------------------------------------------

/// Most coefficients in a neighborhood: a 3x3 block and one of the parent band.
const MAX_NEIGHBORS: usize = BLK * BLK + 1;

/// One row of 3x3 blocks of the reference band, each with the parent coefficient
/// at its center, if there is a parent.
struct Neighborhoods<'a> {
    rows: [&'a [f64]; BLK],
    parent: Option<&'a [f64]>,
}

impl<'a> Neighborhoods<'a> {
    /// The blocks centered on row `y`, which `parent` must have loaded.
    fn new(band: &'a Rows, y: usize, parent: &'a ParentRow) -> Self {
        Self {
            rows: band.around(y),
            parent: parent.size.map(|_| &parent.row[..]),
        }
    }

    /// The coefficients of the block centered on column `x`. Without a parent the
    /// last one is zero.
    ///
    /// Their order is irrelevant: the covariance and the quadratic form it feeds
    /// are invariant to a consistent permutation of the neighbors.
    #[inline]
    fn at(&self, x: usize) -> [f64; MAX_NEIGHBORS] {
        let mut coefficients = [0.0; MAX_NEIGHBORS];
        let (blocks, _) = coefficients.as_chunks_mut::<BLK>();
        for (out, row) in blocks.iter_mut().zip(self.rows) {
            out.copy_from_slice(&row[x - 1..=x + 1]);
        }
        if let Some(parent) = self.parent {
            coefficients[BLK * BLK] = parent[x];
        }
        coefficients
    }
}

/// A row of the parent band, enlarged to the size of the band below it.
///
/// `imenlarge2.m` resizes an `M`x`N` band to `(4M-3)`x`(4N-3)`, adds a border, and
/// keeps every other sample. The border only reaches the first row and column of
/// the result, and the last ones where the band has an even size, and no 3x3
/// block has its center there. It is therefore left out.
struct ParentRow {
    /// Width and height of the parent, or `None` if there is none.
    size: Option<(usize, usize)>,
    /// Where column `x + 1` of the enlarged band lies in the parent.
    columns: Vec<(usize, f64)>,
    row: Vec<f64>,
}

impl ParentRow {
    /// `width` is that of the band below the parent.
    fn new(width: usize, parent: Option<&Rows>) -> Self {
        let size = parent.map(|parent| (parent.width, parent.height));
        let columns = size.map_or_else(Vec::new, |(parent_width, _)| {
            (1..width - 1)
                .map(|x| enlarged_position(x, parent_width))
                .collect()
        });
        Self {
            size,
            columns,
            row: vec![0.0; width],
        }
    }

    /// Computes row `y`, except for its first and last sample. Returns `false` if
    /// the parent's rows are not there yet, and `true` if there is no parent.
    fn load(&mut self, y: usize, parent: Option<&Rows>) -> bool {
        let Some(parent) = parent else {
            return true;
        };
        let (y0, fy) = enlarged_position(y, parent.height);
        let y1 = (y0 + 1).min(parent.height - 1);
        if y1 >= parent.end {
            return false;
        }
        let (upper, lower) = (parent.row(y0), parent.row(y1));
        for (value, &(x0, fx)) in self.row[1..].iter_mut().zip(&self.columns) {
            let x1 = (x0 + 1).min(parent.width - 1);
            *value = (1.0 - fy) * (1.0 - fx) * upper[x0]
                + (1.0 - fy) * fx * upper[x1]
                + fy * (1.0 - fx) * lower[x0]
                + fy * fx * lower[x1];
        }
        true
    }
}

/// Where row or column `child` of an enlarged band lies in the parent, which has
/// `size` of them: the one before it, and how far it is toward the next.
///
/// Without the border, `child` is sample `2 * child - 1` of the resized band. The
/// position follows the MATLAB/Octave `imresize` coordinate convention
/// `in = (out - 0.5) * (in_size / out_size) + 0.5`, with edge clamping.
fn enlarged_position(child: usize, size: usize) -> (usize, f64) {
    let ratio = size as f64 / (4 * size - 3) as f64;
    let position = ((2 * child - 1) as f64 + 0.5) * ratio + 0.5;
    let position = position.clamp(1.0, size as f64);
    let before = position.floor();
    (before as usize - 1, position - before)
}

/// The covariance `C_u = Y' * Y / nexp` of the neighborhoods of a band, where the
/// rows of `Y` are the neighborhoods of all its 3x3 blocks.
struct Covariance {
    /// The sums of the products of two coefficients, before the division by `nexp`.
    /// Each is `products`, which adds up `pending` blocks, plus `sums`.
    products: [[f64; MAX_NEIGHBORS]; MAX_NEIGHBORS],
    pending: usize,
    sums: [[Sum; MAX_NEIGHBORS]; MAX_NEIGHBORS],
    /// `pending` stays below about this.
    max_pending: usize,
    /// Number of blocks added in all.
    blocks: usize,
    /// The next row of the band whose blocks are to be added.
    center: usize,
    parent: ParentRow,
}

/// How many blocks are added up plainly before their total goes to a [`Sum`].
///
/// This bounds the rounding error on images of any size. A scale with fewer blocks
/// than this is added up plainly throughout.
const PLAIN_BLOCKS: usize = 1 << 24;

impl Covariance {
    fn new(band: &Rows, parent: Option<&Rows>) -> Self {
        Self {
            products: Default::default(),
            pending: 0,
            sums: Default::default(),
            max_pending: PLAIN_BLOCKS,
            blocks: 0,
            center: 1,
            parent: ParentRow::new(band.width, parent),
        }
    }

    /// Adds every row of blocks whose inputs are there.
    fn advance(&mut self, band: &Rows, parent: Option<&Rows>) {
        while self.center + 1 < band.end && self.parent.load(self.center, parent) {
            let rows = Neighborhoods::new(band, self.center, &self.parent);
            // A local copy, which the compiler can keep in registers.
            let mut products = self.products;
            for x in 1..band.width - 1 {
                let y = rows.at(x);
                for (products, yi) in products.iter_mut().zip(y) {
                    for (product, yj) in products.iter_mut().zip(y) {
                        *product += yi * yj;
                    }
                }
            }
            self.products = products;
            self.pending += band.width - 2;
            self.blocks += band.width - 2;
            self.center += 1;
            if self.pending >= self.max_pending {
                self.add_pending();
            }
        }
    }

    fn add_pending(&mut self) {
        let products = std::mem::take(&mut self.products);
        let sums = self.sums.as_flattened_mut();
        for (sum, &product) in sums.iter_mut().zip(products.as_flattened()) {
            sum.add(product);
        }
        self.pending = 0;
    }

    /// The `n`x`n` matrix, row by row, where `n` is the number of coefficients in
    /// a neighborhood.
    fn matrix(mut self) -> (Vec<f64>, usize) {
        self.add_pending();
        let n = BLK * BLK + usize::from(self.parent.size.is_some());
        let matrix = self.sums[..n]
            .iter()
            .flat_map(|sums| &sums[..n])
            .map(|sum| sum.get() / self.blocks as f64)
            .collect();
        (matrix, n)
    }
}

/// The Gaussian Scale Mixture model of a band, which turns a neighborhood into
/// its information content.
struct GsmModel {
    /// Number of coefficients in a neighborhood.
    n: usize,
    /// The eigenvalues of `C_u`, and their inverses, or zero where there is none.
    lam: [f64; MAX_NEIGHBORS],
    inv_lam: [f64; MAX_NEIGHBORS],
    /// Row `k` has coefficient `k` of every eigenvector.
    evec: [[f64; MAX_NEIGHBORS]; MAX_NEIGHBORS],
    sigma_nsq: f64,
}

impl GsmModel {
    fn new(covariance: Covariance, sigma_nsq: f64) -> Self {
        let (cu, n) = covariance.matrix();

        // Eigen-correct: zero negative and negligible eigenvalues, and rescale the
        // others to preserve the total variance.
        let (mut eig, vectors) = jacobi_symmetric(&cu, n);
        let sum_all: f64 = eig.iter().sum();
        zero_negligible(&mut eig);
        let sum_pos: f64 = eig.iter().sum();
        let scale = sum_all / if sum_pos > 0.0 { sum_pos } else { 1.0 };

        let mut model = Self {
            n,
            lam: [0.0; MAX_NEIGHBORS],
            inv_lam: [0.0; MAX_NEIGHBORS],
            evec: [[0.0; MAX_NEIGHBORS]; MAX_NEIGHBORS],
            sigma_nsq,
        };
        for (j, &l) in eig.iter().enumerate() {
            let l = l * scale;
            model.lam[j] = l;
            model.inv_lam[j] = if l > 0.0 { 1.0 / l } else { 0.0 };
        }
        for (row, vectors) in model.evec.iter_mut().zip(vectors.chunks(n)) {
            row[..n].copy_from_slice(vectors);
        }
        model
    }

    /// Information content of the 3x3 block centered on column `x` of `reference`,
    /// given the same three rows of the distorted band.
    fn weight(&self, reference: &Neighborhoods, distorted: &[&[f64]; BLK], x: usize) -> f64 {
        let y = reference.at(x);
        let (g, vv) = gain(&y[..BLK * BLK], distorted.map(|row| &row[x - 1..=x + 1]));

        // Signal strength ss = (y' inv(C_u) y) / N, using the eigen form
        // inv(C_u) = Σ_j v_j v_j' / λ_j, so ss = (1/N) Σ_j (v_j · y)² / λ_j.
        let mut proj = [0.0; MAX_NEIGHBORS];
        for (evec, yk) in self.evec.iter().zip(y) {
            for (proj, v) in proj.iter_mut().zip(evec) {
                *proj += v * yk;
            }
        }
        let ss: f64 = proj.iter().zip(&self.inv_lam).map(|(p, l)| p * p * l).sum();
        let ss = ss / self.n as f64;

        let sigma_nsq = self.sigma_nsq;
        let sigma_sq = sigma_nsq * sigma_nsq;
        let info: f64 = self.lam[..self.n]
            .iter()
            .map(|lj| {
                let numer = (vv + (1.0 + g * g) * sigma_nsq) * ss * lj + sigma_nsq * vv;
                (1.0 + numer / sigma_sq).log2()
            })
            .sum();
        if info < TOL { 0.0 } else { info }
    }
}

/// Zeroes the eigenvalues that are negative, or so small next to the largest one
/// that they are only its rounding error.
fn zero_negligible(eigenvalues: &mut [f64]) {
    let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
    for l in eigenvalues {
        if *l <= largest * NEGLIGIBLE_EIGENVALUE {
            *l = 0.0;
        }
    }
}

/// Local gain `g` and estimation-error variance `vv` of a 3x3 block of the
/// distorted band given that of the reference band.
///
/// The reference computes these for the whole band and pads it with zeros, but no
/// block has its center on the edge.
fn gain(reference: &[f64], distorted: [&[f64]; BLK]) -> (f64, f64) {
    let (mut x, mut y, mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&r, &d) in reference.iter().zip(distorted.into_iter().flatten()) {
        x += r;
        y += d;
        xy += r * d;
        xx += r * r;
        yy += d * d;
    }
    let size = (BLK * BLK) as f64;
    let (mean_x, mean_y) = (x / size, y / size);
    let cov_xy = xy / size - mean_x * mean_y;
    let ss_x = (xx / size - mean_x * mean_x).max(0.0);
    let ss_y = (yy / size - mean_y * mean_y).max(0.0);
    if ss_y < TOL {
        (0.0, 0.0)
    } else if ss_x < TOL {
        (0.0, ss_y)
    } else {
        let g = cov_xy / (ss_x + TOL);
        (g, ss_y - g * cov_xy)
    }
}

// ---------------------------------------------------------------------------
// Symmetric eigendecomposition (cyclic Jacobi), for the small (≤10x10) GSM
// covariance matrices.
// ---------------------------------------------------------------------------

/// Eigendecomposition of a symmetric `n`×`n` matrix `a` (row-major), returning
/// `(eigenvalues, eigenvectors)` where eigenvector `j` is column `j` of the
/// returned row-major `n`×`n` matrix. Uses cyclic Jacobi rotations, which are
/// deterministic and accurate for the small matrices here.
fn jacobi_symmetric(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off <= 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let eig = (0..n).map(|i| a[i * n + i]).collect();
    (eig, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::format::Rgb8;
    use crate::image::Image;
    use crate::ssim::{SsimOptions, ssim};

    fn solid_srgb8(width: u32, height: u32, value: u8) -> Image<Rgb8> {
        Image::srgb8(width, height, vec![value; (width * height * 3) as usize]).unwrap()
    }

    #[test]
    fn identical_images_are_one() {
        let img = solid_srgb8(64, 64, 100);
        let score = iwssim(&img, &img, IwssimOptions::default()).unwrap();
        assert!((score - 1.0).abs() < 1e-12, "expected 1.0, got {score}");
    }

    #[test]
    fn identical_textured_image_is_one() {
        // A non-flat image exercises the weighted-pooling path (non-zero info
        // weights) while still being identical, so it must score exactly 1.0.
        let mut data = vec![0u8; 64 * 64 * 3];
        for (i, px) in data.chunks_mut(3).enumerate() {
            let x = (i % 64) as f64;
            let y = (i / 64) as f64;
            let v = (128.0 + 60.0 * (x * 0.3).sin() * (y * 0.2).cos()).round() as u8;
            px[0] = v;
            px[1] = v;
            px[2] = v;
        }
        let img = Image::srgb8(64, 64, data).unwrap();
        let score = iwssim(&img, &img, IwssimOptions::default()).unwrap();
        assert!((score - 1.0).abs() < 1e-12, "expected 1.0, got {score}");
    }

    #[test]
    fn num_scales_matches_reference_thresholds() {
        // Five scales need the coarsest band to still admit the 11x11 window:
        // 176 = 11 * 2^4 reaches it, 175 does not.
        assert_eq!(num_scales(176, 176), 5);
        assert_eq!(num_scales(175, 175), 4);
        assert_eq!(num_scales(88, 88), 4);
        assert_eq!(num_scales(11, 11), 1);
        // However large the image, the count is capped at MAX_SCALES so the
        // renormalized weight slice never runs past WEIGHTS.
        assert_eq!(num_scales(4096, 4096), MAX_SCALES);
    }

    #[test]
    fn single_scale_matches_plain_ssim() {
        // Too small to build a pyramid: IW-SSIM collapses to one full-SSIM scale
        // on the original image, which must equal `ssim` exactly.
        let reference = solid_srgb8(16, 16, 100);
        let distorted = solid_srgb8(16, 16, 120);
        assert_eq!(num_scales(16, 16), 1);
        let iw = iwssim(&reference, &distorted, IwssimOptions::default()).unwrap();
        let plain = ssim(&reference, &distorted, SsimOptions::default()).unwrap();
        assert!((iw - plain).abs() < 1e-12, "iw={iw}, plain={plain}");
    }

    #[test]
    fn distortion_lowers_the_score() {
        let reference = solid_srgb8(192, 192, 128);
        let mut data = vec![128u8; 192 * 192 * 3];
        for (i, sample) in data.iter_mut().enumerate() {
            if i % 5 == 0 {
                *sample = 170;
            }
        }
        let distorted = Image::srgb8(192, 192, data).unwrap();
        let score = iwssim(&reference, &distorted, IwssimOptions::default()).unwrap();
        assert!(score < 1.0 && score.is_finite(), "distorted scored {score}");
    }

    #[test]
    fn constant_image_is_finite() {
        // A flat band has zero information content everywhere; the weighted pool
        // must fall back to the uniform mean rather than divide by zero.
        let reference = solid_srgb8(192, 192, 128);
        let distorted = solid_srgb8(192, 192, 130);
        let score = iwssim(&reference, &distorted, IwssimOptions::default()).unwrap();
        assert!(score.is_finite() && score > 0.0, "got {score}");
    }

    #[test]
    fn image_below_window_is_rejected() {
        let img = Image::srgb8(10, 10, vec![0; 10 * 10 * 3]).unwrap();
        let err = iwssim(&img, &img, IwssimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::ImageTooSmall(10, 10, 11)));
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let a = Image::srgb8(16, 16, vec![0; 16 * 16 * 3]).unwrap();
        let b = Image::srgb8(16, 12, vec![0; 16 * 12 * 3]).unwrap();
        let err = iwssim(&a, &b, IwssimOptions::default()).unwrap_err();
        assert!(matches!(err, Error::DimensionMismatch { .. }));
    }

    #[test]
    fn parent_scale_targets_all_but_the_last_band_pass_scale() {
        // Pins both the gating *and* the `s + 1` offset that select the parent
        // band: every band-pass scale takes the next-coarser band, except the
        // last band-pass scale (`nsc - 2`), whose parent would be the residual.
        // Five scales: band-pass 0,1,2 take parents 1,2,3; scale 3 takes none.
        assert_eq!(parent_scale(0, 5), Some(1));
        assert_eq!(parent_scale(1, 5), Some(2));
        assert_eq!(parent_scale(2, 5), Some(3));
        assert_eq!(parent_scale(3, 5), None);
        // Three scales: scale 0 takes parent 1; scale 1 (last band-pass) none.
        assert_eq!(parent_scale(0, 3), Some(1));
        assert_eq!(parent_scale(1, 3), None);
        // Two scales: the single band-pass scale's parent is the residual: none.
        assert_eq!(parent_scale(0, 2), None);
    }

    #[test]
    fn weighted_mean_is_the_information_weighted_mean() {
        let mut mean = WeightedMean::default();
        mean.add_row(&[10.0, 20.0], &[2.0, 5.0]);
        mean.add_row(&[30.0, 40.0], &[3.0, 7.0]);
        let num = 10.0 * 2.0 + 20.0 * 5.0 + 30.0 * 3.0 + 40.0 * 7.0;
        assert_eq!(mean.get(), num / (2.0 + 5.0 + 3.0 + 7.0));
    }

    #[test]
    fn weighted_mean_falls_back_to_uniform_mean_when_weights_vanish() {
        // A flat band carries zero information everywhere; rather than divide by
        // zero (as the reference would), the pool falls back to the plain mean.
        let mut mean = WeightedMean::default();
        mean.add_row(&[2.0, 4.0], &[0.0; 2]);
        mean.add_row(&[6.0, 8.0], &[0.0; 2]);
        assert_eq!(mean.get(), 5.0);
    }

    #[test]
    fn weighted_mean_stays_accurate_over_many_rows() {
        // Plain addition rounds these the same way time after time. Each sum is
        // checked by itself, as errors in both could cancel in the quotient.
        let (rows, term, weight) = (1000, 0.7, 0.3);
        let mut mean = WeightedMean::default();
        for _ in 0..rows {
            mean.add_row(&[term; 1000], &[weight; 1000]);
        }
        let count = f64::from(rows) * 1000.0;
        let near = |got: f64, want: f64| {
            assert!((got - want).abs() < 1e-14, "got {got}, want {want}");
        };
        near(mean.weighted.get() / count, term * weight);
        near(mean.weight.get() / count, weight);
        near(mean.plain.get(), term);
        near(mean.get(), term);
    }

    #[test]
    fn every_height_scores_like_the_same_image_on_its_side() {
        // The rows of an image go through buffers that hold only a few of them,
        // and its columns do not. Swapping the two must change nothing but the
        // rounding, whatever the height leaves over when it is halved.
        let wave = |x: u32, y: u32| {
            let (x, y) = (f64::from(x), f64::from(y));
            128.0 + 60.0 * (0.31 * x + 0.05 * y).sin() + 50.0 * (0.23 * y - 0.002 * x * y).cos()
        };
        let noise = |x: u32, y: u32| f64::from((x * 7919 + y * 104_729) % 31) - 15.0;
        let image = |width: u32, height: u32, sample: &dyn Fn(u32, u32) -> f64| {
            let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
            Image::gray8(
                width,
                height,
                pixels.map(|(x, y)| sample(x, y) as u8).collect(),
            )
            .unwrap()
        };
        let score = |width, height, transpose: bool| {
            let at = |f: &dyn Fn(u32, u32) -> f64, x, y| if transpose { f(y, x) } else { f(x, y) };
            let reference = image(width, height, &|x, y| at(&wave, x, y));
            let distorted = image(width, height, &|x, y| {
                at(&|x, y| wave(x, y) + noise(x, y), x, y)
            });
            iwssim(&reference, &distorted, IwssimOptions::new()).unwrap()
        };
        // From one scale to five, and at five every remainder of the height.
        let heights = (11..=26).chain(43..=46).chain(87..=89).chain(175..=191);
        for height in heights {
            let width = height.max(178);
            let (upright, sideways) = (score(width, height, false), score(height, width, true));
            assert!(
                (upright - sideways).abs() < 1e-11,
                "{width}x{height}: {upright} and {sideways}"
            );
        }
    }

    #[test]
    fn covariance_does_not_depend_on_how_often_the_sums_are_moved() {
        let band = whole_band(20, 15, |x, y| ((x * 31 + y * y * 17) % 23) as f64 - 9.5);
        let parent = whole_band(10, 8, |x, y| ((x * 7 + y * 5) % 11) as f64);
        let matrix = |max_pending| {
            let mut covariance = Covariance::new(&band, Some(&parent));
            covariance.max_pending = max_pending;
            covariance.advance(&band, Some(&parent));
            covariance.matrix()
        };
        let (plain, n) = matrix(PLAIN_BLOCKS);
        assert_eq!(n, 10);
        // Every row has 18 blocks: moved after each row, and after every other.
        for max_pending in [1, 19] {
            for (moved, plain) in matrix(max_pending).0.iter().zip(&plain) {
                assert!((moved - plain).abs() < 1e-12, "{moved} and {plain}");
            }
        }
    }

    #[test]
    fn gradients_score_the_same_on_their_side() {
        // The covariance of a gradient is singular: the coefficients of a row of
        // a block are all equal, and on its side those of a column.
        let score = |width: u32, height: u32, levels: f64, transpose: bool| {
            let level = |y: u32| (f64::from(y) / f64::from(height) * 255.0).round();
            let coarse = |y: u32| ((level(y) / 255.0 * levels).round() / levels * 255.0).round();
            let image = |level: &dyn Fn(u32) -> f64| {
                if transpose {
                    let row: Vec<u8> = (0..height).map(|y| level(y) as u8).collect();
                    Image::gray8(height, width, row.repeat(width as usize)).unwrap()
                } else {
                    let rows = (0..height).flat_map(|y| vec![level(y) as u8; width as usize]);
                    Image::gray8(width, height, rows.collect()).unwrap()
                }
            };
            iwssim(&image(&level), &image(&coarse), IwssimOptions::new()).unwrap()
        };
        // Three scales, and five.
        for (width, height) in [(44, 61), (177, 190)] {
            for levels in [5.0, 12.0, 20.0] {
                let upright = score(width, height, levels, false);
                let sideways = score(width, height, levels, true);
                assert!(
                    (upright - sideways).abs() < 1e-11,
                    "{width}x{height}, {levels} levels: {upright} and {sideways}"
                );
            }
        }
    }

    #[test]
    fn only_eigenvalues_above_the_rounding_error_are_kept() {
        let mut eigenvalues = [-3.0, 200.0, 1e-10, 3e-10, -1e-14, 5.0];
        zero_negligible(&mut eigenvalues);
        assert_eq!(eigenvalues, [0.0, 200.0, 0.0, 3e-10, 0.0, 5.0]);

        let mut none_positive = [0.0, -1.0];
        zero_negligible(&mut none_positive);
        assert_eq!(none_positive, [0.0, 0.0]);
    }

    /// A band whose rows are all kept.
    fn whole_band(width: usize, height: usize, sample: impl Fn(usize, usize) -> f64) -> Rows {
        let mut band = Rows::new(width, height, height);
        for y in 0..height {
            for (x, value) in band.next().iter_mut().enumerate() {
                *value = sample(x, y);
            }
        }
        band
    }

    /// The information content of every 3x3 block of a band, row by row.
    fn info_content_weight_map(
        band_r: &Rows,
        band_d: &Rows,
        parent: Option<&Rows>,
        sigma_nsq: f64,
    ) -> Vec<f64> {
        let mut covariance = Covariance::new(band_r, parent);
        covariance.advance(band_r, parent);
        let model = GsmModel::new(covariance, sigma_nsq);
        let mut parent_row = ParentRow::new(band_r.width, parent);
        let mut weights = Vec::new();
        for y in 1..band_r.height - 1 {
            assert!(parent_row.load(y, parent));
            let rows = Neighborhoods::new(band_r, y, &parent_row);
            let distorted = band_d.around(y);
            weights.extend((1..band_r.width - 1).map(|x| model.weight(&rows, &distorted, x)));
        }
        weights
    }

    /// A deterministic synthetic band `a·sin(b·x+0.3y)·cos(c·y−0.2x) +
    /// d·sin(0.17·(x²−y))`, matching `synth_band` in `scripts/gen-iwssim-goldens.py`.
    fn synth_band(a: f64, b: f64, c: f64, d: f64) -> impl Fn(usize, usize) -> f64 {
        move |x, y| {
            let (x, y) = (x as f64, y as f64);
            a * (b * x + 0.3 * y).sin() * (c * y - 0.2 * x).cos() + d * (0.17 * (x * x - y)).sin()
        }
    }

    #[test]
    fn info_content_weight_map_matches_independent_reference() {
        // The information-content weighting is the defining piece of IW-SSIM, yet
        // it only *reweights* an already near-uniform cs map, so its effect on the
        // final score is tiny (and globally scale-invariant) — an end-to-end
        // golden cannot pin it. This pins the map directly against the independent
        // NumPy/`pyrtools` reference (`scripts/gen-iwssim-goldens.py`, the
        // `info_content_weight_map` goldens), on a fixed, well-conditioned band
        // pair, with and without a parent band. Regenerate both together.
        //
        // The reference's `sigma_nsq` is the 8-bit default 0.4. The bands are
        // chosen so the GSM covariance has a cleanly positive smallest eigenvalue,
        // so an independent eigensolver agrees to far better than this tolerance.
        const IW_NO_PARENT: [f64; 100] = [
            54.098629926,
            58.087524623,
            68.171476426,
            65.283204892,
            64.143776494,
            71.546571069,
            71.411930712,
            68.083370322,
            72.756043031,
            78.513654621,
            57.174579933,
            61.257557847,
            64.439739637,
            59.168473961,
            59.862615098,
            71.724290599,
            73.191762705,
            73.638696317,
            75.880665985,
            73.967382674,
            57.469642383,
            57.359386310,
            59.545573301,
            63.555194173,
            65.843954054,
            73.190179625,
            75.293830801,
            73.959133024,
            73.601305638,
            65.784918125,
            55.832604981,
            58.103171200,
            59.588215385,
            68.297747296,
            70.576089331,
            73.932219385,
            75.132018725,
            69.960839486,
            64.777326824,
            61.832483198,
            62.346206777,
            66.985233052,
            65.731567970,
            69.684158068,
            70.633130329,
            71.950047359,
            71.177798519,
            64.572715778,
            65.497226848,
            63.980877102,
            69.924314761,
            71.695749367,
            71.508307317,
            66.718600494,
            63.596291390,
            64.061702005,
            66.870249837,
            66.551130843,
            67.795856569,
            63.148662953,
            70.607579283,
            65.035355578,
            63.662987063,
            59.104339836,
            61.694398446,
            68.628587878,
            66.394221162,
            64.670732058,
            67.167452258,
            62.489849361,
            64.694108671,
            60.799730512,
            64.739486544,
            65.385646033,
            72.332799649,
            73.734218027,
            62.637300198,
            60.118316409,
            67.192493135,
            62.404331869,
            67.522116130,
            69.113202100,
            69.982113646,
            68.103860586,
            74.721555746,
            71.709916788,
            59.554354315,
            58.831233250,
            65.507024896,
            63.426348805,
            69.563827192,
            72.759254693,
            72.660996431,
            66.578778364,
            68.202246897,
            62.256642973,
            61.174819463,
            63.368786562,
            69.260731471,
            69.380076624,
        ];
        const IW_WITH_PARENT: [f64; 100] = [
            65.179199793,
            70.329210667,
            82.688025465,
            79.487219428,
            76.313247826,
            81.657009345,
            81.778795360,
            80.478592785,
            87.538584562,
            89.230832416,
            66.857627878,
            72.244009882,
            76.635073217,
            70.887828863,
            70.428723724,
            81.516630268,
            83.239553703,
            85.330778476,
            89.696170957,
            84.122339818,
            65.945218577,
            66.488472157,
            69.463268389,
            74.160487662,
            76.260412628,
            83.061614632,
            85.481696859,
            85.213472669,
            86.755690793,
            75.021267134,
            63.857529276,
            66.439387252,
            68.338411642,
            78.292848877,
            80.982114189,
            83.867888666,
            85.301816527,
            80.659117853,
            77.059190463,
            70.559359622,
            71.069940872,
            76.083750435,
            74.836868241,
            79.493503755,
            81.086766484,
            81.730099126,
            80.881946544,
            75.154192405,
            78.407582022,
            73.007192936,
            79.464534731,
            81.350300718,
            81.239403567,
            76.181347362,
            73.610338283,
            73.284238912,
            76.130056899,
            77.820189131,
            81.252795601,
            72.446224431,
            80.497900270,
            74.348414719,
            72.730352673,
            67.842536085,
            71.768428328,
            78.640003891,
            75.628410947,
            75.831414033,
            80.109386726,
            71.957142878,
            74.769515932,
            70.434473932,
            74.013687741,
            74.626875560,
            83.183569357,
            84.254915467,
            71.421127207,
            69.995238904,
            78.621932881,
            71.604942884,
            78.513501526,
            79.860556866,
            79.603453193,
            77.399320920,
            84.947271833,
            81.552636532,
            68.201186230,
            67.505174983,
            75.299058248,
            72.489833313,
            81.068139813,
            83.637318609,
            82.412038769,
            76.272855985,
            77.712818434,
            71.141305870,
            71.139665109,
            72.337415404,
            78.906445693,
            79.108117206,
        ];

        let reference = synth_band(30.0, 0.40, 0.30, 9.0);
        let delta = synth_band(5.0, 0.70, 0.50, 2.0);
        let band_d = whole_band(12, 12, |x, y| reference(x, y) + 0.6 * delta(x, y));
        let band_r = whole_band(12, 12, reference);
        let parent = whole_band(6, 6, synth_band(22.0, 0.55, 0.25, 6.0));
        let sigma_nsq = 0.4;

        let mut worst = 0.0_f64;
        for (golden, parent) in [
            (&IW_NO_PARENT[..], None),
            (&IW_WITH_PARENT[..], Some(&parent)),
        ] {
            let iw = info_content_weight_map(&band_r, &band_d, parent, sigma_nsq);
            assert_eq!(iw.len(), golden.len(), "map size");
            for (k, (&got, &want)) in iw.iter().zip(golden).enumerate() {
                worst = worst.max((got - want).abs());
                assert!(
                    (got - want).abs() <= 1e-4,
                    "info weight [{k}]: got {got}, want {want} (parent={})",
                    parent.is_some(),
                );
            }
        }
        eprintln!("info_content_weight_map worst |Δ| vs reference = {worst:e}");
    }
}
