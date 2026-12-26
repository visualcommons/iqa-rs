//! Time and peak memory of SSIM, MS-SSIM, and IW-SSIM on large images.
//!
//! ```text
//! just bench
//! just bench --metric msssim --megapixels 1,100 --runs 5
//! ```
//!
//! On Linux the time is the CPU time of the thread, so that other programs on the
//! machine disturb it less. Elsewhere it is the elapsed time.
//!
//! The images are 8-bit gray and 4:3, so a figure is for one channel. The memory
//! is the heap the metric allocates and leaves out the two images. It needs only
//! the public API, so an older version can be measured by copying `benches/` and
//! the `[[bench]]` entry of `Cargo.toml` to it.

mod peak_heap;

use std::hint::black_box;
use std::time::Instant;

use iqa::{Gray8, Image, IwssimOptions, MsssimOptions, SsimOptions, iwssim, msssim, ssim};
use peak_heap::peak_heap;

type Metric = fn(&Image<Gray8>, &Image<Gray8>) -> iqa::Result<f64>;

const METRICS: [(&str, Metric); 3] = [
    ("ssim", |r, d| ssim(r, d, SsimOptions::new())),
    ("msssim", |r, d| msssim(r, d, MsssimOptions::new())),
    ("iwssim", |r, d| iwssim(r, d, IwssimOptions::new())),
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Cargo passes this to a benchmark, but not when `cargo test --benches` runs
    // it, which should not take minutes.
    if !args.iter().any(|arg| arg == "--bench") {
        return;
    }
    let option = |name: &str| {
        let at = args.iter().position(|arg| arg == name)?;
        Some(args.get(at + 1).expect("the option needs a value").as_str())
    };
    let only = option("--metric");
    let megapixels = option("--megapixels").unwrap_or("1,4,16,100");
    let runs: usize = option("--runs").map_or(3, |n| n.parse().expect("--runs takes a count"));

    println!("| Megapixels | Metric | Fastest (s) | Slowest (s) | Peak heap (MiB) | Score |");
    println!("| ---: | --- | ---: | ---: | ---: | ---: |");
    for size in megapixels.split(',') {
        let size: f64 = size.parse().expect("--megapixels takes numbers");
        let (reference, distorted) = images(size);
        for (name, metric) in METRICS {
            if only.is_some_and(|only| only != name) {
                continue;
            }
            let (mut fastest, mut slowest) = (f64::INFINITY, 0.0_f64);
            let (mut score, mut peak) = (0.0, 0);
            for _ in 0..runs {
                let start = Clock::start();
                let (result, bytes) =
                    peak_heap(|| metric(black_box(&reference), black_box(&distorted)));
                let seconds = start.seconds();
                fastest = fastest.min(seconds);
                slowest = slowest.max(seconds);
                score = result.expect("both images have the same size and format");
                peak = bytes;
            }
            println!(
                "| {size} | {name} | {fastest:.3} | {slowest:.3} | {:.2} | {score:.17} |",
                peak as f64 / f64::from(1 << 20),
            );
        }
    }
}

struct Clock {
    elapsed: Instant,
    cpu: Option<u64>,
}

impl Clock {
    fn start() -> Self {
        Self {
            elapsed: Instant::now(),
            cpu: cpu_nanoseconds(),
        }
    }

    fn seconds(&self) -> f64 {
        match (self.cpu, cpu_nanoseconds()) {
            (Some(start), Some(end)) => (end - start) as f64 / 1e9,
            _ => self.elapsed.elapsed().as_secs_f64(),
        }
    }
}

/// How long this thread has run on a CPU, where Linux says so.
fn cpu_nanoseconds() -> Option<u64> {
    let times = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    times.split_whitespace().next()?.parse().ok()
}

/// A 4:3 image of about `megapixels`, and the same image with noise added.
///
/// Waves of several sizes and hard edges give every scale of the pyramids
/// something to measure.
fn images(megapixels: f64) -> (Image<Gray8>, Image<Gray8>) {
    let width = (megapixels * 1e6 * 4.0 / 3.0).sqrt().round() as u32;
    let height = (megapixels * 1e6 / f64::from(width)).round() as u32;
    let sample = |x: u32, y: u32| {
        let (u, v) = (f64::from(x), f64::from(y));
        let waves =
            50.0 * (u * 0.013).sin() * (v * 0.017).cos() + 25.0 * (u * 0.31 + v * 0.23).sin();
        let edges = if (x / 97 + y / 61) % 2 == 0 {
            20.0
        } else {
            -20.0
        };
        (128.0 + waves + edges) as u8
    };
    let pixels = || (0..height).flat_map(move |y| (0..width).map(move |x| (x, y)));
    let mut reference = Vec::with_capacity(width as usize * height as usize);
    reference.extend(pixels().map(|(x, y)| sample(x, y)));

    // A linear congruential generator: the noise is the same on every run.
    let mut state = 1_u32;
    let mut distorted = Vec::with_capacity(reference.len());
    distorted.extend(reference.iter().map(|&value| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        value.saturating_add_signed((state >> 28) as i8 - 8)
    }));
    let image =
        |data| Image::gray8(width, height, data).expect("the buffer has one sample a pixel");
    (image(reference), image(distorted))
}
