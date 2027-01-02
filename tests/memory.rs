//! The metrics that work on windows keep a few rows, so their memory does not grow with the
//! height, and PU21-PSNR needs none.

// The metrics below enable it.
#![cfg(feature = "ssim")]

mod common;
#[path = "../benches/peak_heap/mod.rs"]
mod peak_heap;

use common::{Content, Metric, lit};
use iqa::{ColorSpace, Gray8};
use peak_heap::peak_heap;

fn bytes(metric: Metric, height: u32) -> usize {
    let base = Content::gradient(192, height);
    let [a, b] = [&base, &base.with_noise(1, 20.0)]
        .map(|content| content.image::<Gray8>(lit(ColorSpace::SRGB, 100.0)));
    let (score, bytes) = peak_heap(|| metric.score(&a, &b));
    score.unwrap();
    bytes
}

#[test]
fn memory_does_not_grow_with_the_height() {
    let metrics: &[Metric] = &[
        Metric::Ssim(iqa::SsimMode::RgbAveraged),
        #[cfg(feature = "ms-ssim")]
        Metric::MsSsim(iqa::SsimMode::RgbAveraged),
        #[cfg(feature = "iw-ssim")]
        Metric::IwSsim(iqa::SsimMode::RgbAveraged),
        #[cfg(feature = "pu21")]
        Metric::Pu21Ssim,
    ];
    for &metric in metrics {
        // All scales run at both heights.
        let (low, high) = (bytes(metric, 192), bytes(metric, 960));
        assert_eq!(low, high, "{metric:?}");
        // At least one row was counted.
        assert!(low > 192 * size_of::<f64>(), "{metric:?}: {low} bytes");
    }
}

#[cfg(feature = "pu21")]
#[test]
fn pu21_psnr_allocates_nothing() {
    assert_eq!(
        bytes(Metric::Pu21Psnr(iqa::Pu21PsnrMode::RgbAveraged), 192),
        0
    );
}
