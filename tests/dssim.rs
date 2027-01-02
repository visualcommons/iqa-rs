//! DSSIM is (1 - SSIM) / 2, to the last bit.
#![cfg(feature = "dssim")]

mod common;

use common::{Metric, random_pair};
use iqa::{ColorSpace, Rgb8, SsimMode};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn is_half_of_what_ssim_lacks_to_one(
        pair in random_pair(11),
        mode in prop::sample::select(&[SsimMode::RgbAveraged, SsimMode::Luma, SsimMode::Luma709]),
    ) {
        let [a, b] = pair.map(|content| content.image::<Rgb8>(ColorSpace::SRGB));
        let ssim = Metric::Ssim(mode).score(&a, &b).unwrap();
        let dssim = Metric::Dssim(mode).score(&a, &b).unwrap();
        prop_assert_eq!(dssim.to_bits(), ((1.0 - ssim) / 2.0).to_bits());
    }
}
