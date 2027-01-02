//! What MS-SSIM and IW-SSIM share: how many scales they use, and how they combine them.

use crate::ssim::WINDOW;

/// The most scales of a pyramid.
pub(crate) const MAX_SCALES: usize = 5;

/// The weight of each scale, finest first (Wang, Simoncelli & Bovik 2003).
pub(crate) const WEIGHTS: [f64; MAX_SCALES] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// The least value of a scale in [`combine`]. The mean of a contrast-structure map can be
/// negative, and a fractional power of that is `NaN`.
const TERM_FLOOR: f64 = 1e-12;

/// How many scales an image has: as many as leave the window room in the coarsest one.
///
/// Five need a smaller side of 176 pixels, below which both references refuse an image.
pub(crate) fn num_scales(width: usize, height: usize) -> usize {
    let side = width.min(height);
    let mut scales = 1;
    while scales < MAX_SCALES && side >= WINDOW << scales {
        scales += 1;
    }
    scales
}

/// The first `scales` of [`WEIGHTS`], rescaled to sum to one.
pub(crate) fn normalized_weights(scales: usize) -> Vec<f64> {
    let used = &WEIGHTS[..scales];
    let sum: f64 = used.iter().sum();
    used.iter().map(|weight| weight / sum).collect()
}

/// The product of the mean of each scale to the power of its weight.
pub(crate) fn combine(means: impl Iterator<Item = f64>, weights: &[f64]) -> f64 {
    means
        .zip(weights)
        .map(|(mean, &weight)| mean.max(TERM_FLOOR).powf(weight))
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_smaller_side_decides_the_number_of_scales() {
        for (side, scales) in [
            (11, 1),
            (21, 1),
            (22, 2),
            (43, 2),
            (44, 3),
            (87, 3),
            (88, 4),
            (175, 4),
            (176, 5),
            (100_000, 5),
        ] {
            for (width, height) in [(side, side), (side, 100_000), (100_000, side)] {
                assert_eq!(num_scales(width, height), scales, "{width}x{height}");
            }
        }
    }

    #[test]
    fn normalized_weights_sum_to_one() {
        for scales in 1..=MAX_SCALES {
            let weights = normalized_weights(scales);
            assert_eq!(weights.len(), scales);
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-15, "{scales} scales sum to {sum}");
        }
    }
}
