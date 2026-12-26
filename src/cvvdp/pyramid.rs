//! The image filters of ColorVideoVDP: the steps of its Gaussian pyramid, and the blur of
//! its masking signal.
//!
//! They follow `lpyr_dec.py`, and `torchvision.transforms.GaussianBlur`, which the
//! original calls for the blur.

/// The kernel of the pyramid: `[0.25 - a / 2, 0.25, a, 0.25, 0.25 - a / 2]`, `a = 0.4`.
const KERNEL: [f64; 5] = [0.05, 0.25, 0.4, 0.25, 0.05];

/// Standard deviation of the blur, in pixels.
const BLUR_SIGMA: f64 = 3.0;

/// How many pixels the blur reaches to each side.
const BLUR_REACH: usize = 6;

/// One channel of an image.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Plane {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) data: Vec<f64>,
}

impl Plane {
    pub(super) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    fn row(&self, y: usize) -> &[f64] {
        &self.data[y * self.width..][..self.width]
    }

    fn rows_mut(&mut self) -> impl Iterator<Item = &mut [f64]> {
        self.data.chunks_exact_mut(self.width)
    }

    /// Filters the plane and keeps every second row and column, starting with the first.
    /// Outside the plane its mirror image continues it, including the outermost pixels.
    ///
    /// Both sides must be at least 2.
    pub(super) fn reduce(&self) -> Self {
        let mirror = |i: usize, offset: usize, len: usize| {
            // The position of tap `offset`, plus 2 so that it is not negative.
            let at = 2 * i + offset;
            if at < 2 {
                1 - at
            } else if at - 2 >= len {
                2 * len - 1 - (at - 2)
            } else {
                at - 2
            }
        };
        let mut out = Self::new(self.width.div_ceil(2), self.height.div_ceil(2));
        let mut column = vec![0.0; self.width];
        for (y, out) in out.rows_mut().enumerate() {
            column.fill(0.0);
            for (tap, &weight) in KERNEL.iter().enumerate() {
                add_scaled(&mut column, self.row(mirror(y, tap, self.height)), weight);
            }
            for (x, out) in out.iter_mut().enumerate() {
                *out = (0..5)
                    .map(|tap| KERNEL[tap] * column[mirror(x, tap, self.width)])
                    .sum();
            }
        }
        out
    }

    /// Enlarges the plane to `width` by `height`, of which it has half, rounded up.
    ///
    /// The samples are set apart by zeros and filtered. One more sample on each side
    /// repeats the outermost one.
    pub(super) fn expand(&self, width: usize, height: usize) -> Self {
        let mut out = Self::new(width, height);
        let mut column = vec![0.0; self.width];
        for (y, out) in out.rows_mut().enumerate() {
            column.fill(0.0);
            for (row, weight) in taps(y, self.height) {
                add_scaled(&mut column, self.row(row), weight);
            }
            for (x, out) in out.iter_mut().enumerate() {
                *out = taps(x, self.width)
                    .map(|(i, weight)| weight * column[i])
                    .sum();
            }
        }
        out
    }

    /// Blurs the plane with a Gaussian of 13 by 13 taps. Outside the plane its mirror
    /// image continues it, without the outermost pixels.
    ///
    /// A plane with a side of 6 or less has too few pixels for that, and is left as it is,
    /// as in the original.
    pub(super) fn blur(&mut self) {
        if self.width <= BLUR_REACH || self.height <= BLUR_REACH {
            return;
        }
        let weight =
            |i: usize| (-0.5 * ((i as f64 - BLUR_REACH as f64) / BLUR_SIGMA).powi(2)).exp();
        let mut kernel: Vec<f64> = (0..=2 * BLUR_REACH).map(weight).collect();
        let sum: f64 = kernel.iter().sum();
        kernel.iter_mut().for_each(|weight| *weight /= sum);

        let mirror = |i: usize, tap: usize, len: usize| {
            let at = i + tap;
            if at < BLUR_REACH {
                BLUR_REACH - at
            } else if at - BLUR_REACH >= len {
                2 * (len - 1) - (at - BLUR_REACH)
            } else {
                at - BLUR_REACH
            }
        };
        let mut out = Self::new(self.width, self.height);
        for (y, out) in out.rows_mut().enumerate() {
            for (tap, &weight) in kernel.iter().enumerate() {
                add_scaled(out, self.row(mirror(y, tap, self.height)), weight);
            }
        }
        let width = self.width;
        for (y, row) in self.rows_mut().enumerate() {
            let column = out.row(y);
            for (x, value) in row.iter_mut().enumerate() {
                *value = kernel
                    .iter()
                    .enumerate()
                    .map(|(tap, &weight)| weight * column[mirror(x, tap, width)])
                    .sum();
            }
        }
    }
}

/// The samples that make up position `i` of an enlarged row of `len` samples, with their
/// weights: three at even positions, and two at odd ones.
fn taps(i: usize, len: usize) -> impl Iterator<Item = (usize, f64)> {
    (i % 2..5).step_by(2).map(move |tap| {
        // Counted from the sample before the first.
        let sample = (i + tap) / 2;
        (sample.saturating_sub(1).min(len - 1), 2.0 * KERNEL[tap])
    })
}

fn add_scaled(sum: &mut [f64], row: &[f64], weight: f64) {
    for (sum, &value) in sum.iter_mut().zip(row) {
        *sum += weight * value;
    }
}
