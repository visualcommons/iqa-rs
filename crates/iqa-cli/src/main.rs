//! `iqa-cli` — a command-line front-end to the [`iqa`] crate.
//!
//! It decodes two images (a reference and a distorted version), computes one or
//! more full-reference quality metrics between them, and prints the scores as a
//! JSON object keyed by metric name. All metric math lives in the `iqa` crate;
//! this binary only decodes the inputs — the one job `iqa` deliberately leaves
//! to the caller — and serializes the results.
//!
//! ```text
//! iqa-cli -r ref.png -d out.png -m ssimulacra2,psnr,ssim,butteraugli --decimals 3
//! # -> {"butteraugli":0.83,"psnr":38.114,"ssim":0.992,"ssimulacra2":87.421}
//! ```
//!
//! `-r`, `-d`, `-m`, `-f`, and `-l` are short for `--reference`, `--distorted`,
//! `--metric`, `--format`, and `--list-metrics`. Scores are printed at full
//! precision unless `--decimals` is given.
//!
//! Every metric in the `iqa` crate is available: `psnr`, `ssim`, `dssim`,
//! `ms-ssim`, `iw-ssim`, `psnr-hvs-m`, `ciede2000`, `ssimulacra2`, and
//! `butteraugli`.
//!
//! Non-finite scores (e.g. the PSNR of two pixel-identical images is `+inf`) are
//! emitted as JSON `null`. With no `--metric`, every available metric is
//! computed; `--list-metrics` prints the full set and each metric's direction.
//!
//! [`iqa`]: https://crates.io/crates/iqa

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use iqa::{
    ButteraugliOptions, Ciede2000Options, DssimOptions, Image, IwssimOptions, MsssimOptions,
    PsnrHvsOptions, PsnrOptions, Srgb8, SsimOptions,
};
use serde_json::{Map, Value};

/// A full-reference image-quality metric this CLI can compute.
struct MetricDef {
    /// CLI name, accepted by `--metric` and emitted as the JSON key.
    name: &'static str,
    /// Whether a higher score means better fidelity. `false` for Butteraugli,
    /// where `0.0` is identical and larger is worse.
    higher_is_better: bool,
    /// Computes the metric between a reference and a distorted image.
    compute: fn(&Image<Srgb8>, &Image<Srgb8>) -> iqa::Result<f64>,
}

fn compute_ssimulacra2(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::ssimulacra2(reference, distorted)
}
fn compute_psnr(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::psnr(reference, distorted, PsnrOptions::default())
}
fn compute_ssim(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::ssim(reference, distorted, SsimOptions::default())
}
fn compute_butteraugli(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::butteraugli(reference, distorted, ButteraugliOptions::default())
}
fn compute_dssim(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::dssim(reference, distorted, DssimOptions::default())
}
fn compute_msssim(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::msssim(reference, distorted, MsssimOptions::default())
}
fn compute_iwssim(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::iwssim(reference, distorted, IwssimOptions::default())
}
fn compute_psnr_hvs_m(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::psnr_hvs_m(reference, distorted, PsnrHvsOptions::default())
}
fn compute_ciede2000(reference: &Image<Srgb8>, distorted: &Image<Srgb8>) -> iqa::Result<f64> {
    iqa::ciede2000(reference, distorted, Ciede2000Options::default())
}

/// Every metric this CLI can compute. Add a metric by adding a row here — the
/// `--metric` parser, the default set, `--list-metrics`, and the
/// unknown-metric error all derive from this table.
const METRICS: &[MetricDef] = &[
    MetricDef {
        name: "psnr",
        higher_is_better: true,
        compute: compute_psnr,
    },
    MetricDef {
        name: "ssim",
        higher_is_better: true,
        compute: compute_ssim,
    },
    MetricDef {
        name: "dssim",
        // Structural dissimilarity `(1 - SSIM) / 2`; 0.0 is identical.
        higher_is_better: false,
        compute: compute_dssim,
    },
    MetricDef {
        name: "ms-ssim",
        higher_is_better: true,
        compute: compute_msssim,
    },
    MetricDef {
        name: "iw-ssim",
        higher_is_better: true,
        compute: compute_iwssim,
    },
    MetricDef {
        name: "psnr-hvs-m",
        higher_is_better: true,
        compute: compute_psnr_hvs_m,
    },
    MetricDef {
        name: "ciede2000",
        // CIEDE2000 (ΔE₀₀) perceptual color difference; 0.0 is identical.
        higher_is_better: false,
        compute: compute_ciede2000,
    },
    MetricDef {
        name: "ssimulacra2",
        higher_is_better: true,
        compute: compute_ssimulacra2,
    },
    MetricDef {
        name: "butteraugli",
        higher_is_better: false,
        compute: compute_butteraugli,
    },
];

fn lookup(name: &str) -> Option<&'static MetricDef> {
    METRICS.iter().find(|m| m.name == name)
}

fn available_metrics() -> String {
    METRICS
        .iter()
        .map(|m| m.name)
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Parser, Debug)]
#[command(author, version, about = "Image-quality metrics via the iqa crate", long_about = None)]
struct Args {
    /// Reference (original) image. PNG/JPEG/PPM.
    #[arg(short, long)]
    reference: Option<PathBuf>,

    /// Distorted image to compare against the reference. PNG/JPEG/PPM.
    #[arg(short, long)]
    distorted: Option<PathBuf>,

    /// Comma-separated metrics to compute. Defaults to every available metric;
    /// see `--list-metrics`.
    #[arg(short, long)]
    metric: Option<String>,

    /// Output format. Only `json` is currently supported.
    #[arg(short, long, default_value = "json")]
    format: String,

    /// Round finite scores to at most N decimal places (0-255). Without it,
    /// scores are printed at full precision.
    #[arg(long, value_name = "N")]
    decimals: Option<u8>,

    /// List the available metrics and their direction, then exit.
    #[arg(short, long)]
    list_metrics: bool,
}

/// Decodes an image file into the RGB8 buffer `iqa` consumes.
fn load(path: &Path) -> Result<Image<Srgb8>> {
    let decoded = image::open(path)
        .with_context(|| format!("failed to decode image: {}", path.display()))?
        .to_rgb8();
    let (width, height) = decoded.dimensions();
    Image::srgb8(width, height, decoded.into_raw())
        .with_context(|| format!("failed to build iqa image from {}", path.display()))
}

/// Parses a `--metric` spec into an order-preserving list of names, or the full
/// set when none was given.
fn requested_metrics(spec: Option<&str>) -> Vec<&str> {
    match spec {
        Some(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect(),
        None => METRICS.iter().map(|m| m.name).collect(),
    }
}

/// Rounds `score` to `decimals` decimal places. Non-finite scores are returned
/// unchanged.
fn round_score(score: f64, decimals: u8) -> f64 {
    if !score.is_finite() {
        return score;
    }
    // Going through the decimal representation gives the `f64` nearest to the
    // rounded value, where scaling by a power of ten can add error or overflow.
    let rounded: f64 = format!("{score:.prec$}", prec = usize::from(decimals))
        .parse()
        .expect("a formatted finite f64 parses back");
    // Adding zero turns `-0.0` into `0.0`.
    rounded + 0.0
}

/// Converts `score` to the JSON number to print, rounded when `decimals` is
/// given. Non-finite scores become `null`.
fn score_value(score: f64, decimals: Option<u8>) -> Value {
    let Some(decimals) = decimals else {
        return Value::from(score);
    };
    let rounded = round_score(score, decimals);
    // `serde_json` prints a whole `f64` as `12.0`, one place more than zero
    // decimals allows, so print an integer. Scores beyond `i64` stay `f64`:
    // they print in exponent form, without a trailing `.0`.
    if decimals == 0 && rounded.abs() < i64::MAX as f64 {
        Value::from(rounded as i64)
    } else {
        Value::from(rounded)
    }
}

/// Computes the named metrics and returns them as a JSON object, with finite
/// scores rounded when `decimals` is given. Non-finite scores serialize as
/// `null` (`serde_json` maps non-finite floats to null).
fn compute(
    reference: &Image<Srgb8>,
    distorted: &Image<Srgb8>,
    metrics: &[&str],
    decimals: Option<u8>,
) -> Result<Value> {
    let mut out = Map::new();
    for &name in metrics {
        let def = lookup(name).with_context(|| {
            format!(
                "unknown metric '{name}' (available: {})",
                available_metrics()
            )
        })?;
        let score =
            (def.compute)(reference, distorted).with_context(|| format!("{name} failed"))?;
        out.insert(def.name.to_string(), score_value(score, decimals));
    }
    Ok(Value::Object(out))
}

/// Loads the inputs, computes the requested metrics, and returns the JSON line.
fn run(args: &Args) -> Result<String> {
    if args.format != "json" {
        anyhow::bail!("unsupported --format '{}' (only 'json')", args.format);
    }
    let reference = args.reference.as_ref().context("--reference is required")?;
    let distorted = args.distorted.as_ref().context("--distorted is required")?;
    let reference = load(reference)?;
    let distorted = load(distorted)?;
    let metrics = requested_metrics(args.metric.as_deref());
    let value = compute(&reference, &distorted, &metrics, args.decimals)?;
    Ok(serde_json::to_string(&value)?)
}

fn print_metric_list() {
    for m in METRICS {
        let dir = if m.higher_is_better {
            "higher is better"
        } else {
            "lower is better"
        };
        println!("{:<14} {dir}", m.name);
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.list_metrics {
        print_metric_list();
        return Ok(());
    }
    println!("{}", run(&args)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// A deterministic gradient, large enough for SSIMULACRA2's and
    /// Butteraugli's multi-scale downsampling.
    fn sample() -> Image<Srgb8> {
        let (w, h) = (64u32, 64u32);
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push((x * 4 % 256) as u8);
                data.push((y * 4 % 256) as u8);
                data.push(((x + y) * 2 % 256) as u8);
            }
        }
        Image::srgb8(w, h, data).unwrap()
    }

    /// `sample()` brightened uniformly — a clear distortion in every metric.
    fn distorted() -> Image<Srgb8> {
        let base = sample();
        let bytes: Vec<u8> = base
            .samples()
            .iter()
            .map(|&b| b.saturating_add(40))
            .collect();
        Image::srgb8(64, 64, bytes).unwrap()
    }

    #[test]
    fn identical_images_score_perfectly() {
        let img = sample();
        assert!((compute_ssimulacra2(&img, &img).unwrap() - 100.0).abs() < 1e-4);
        assert!((compute_ssim(&img, &img).unwrap() - 1.0).abs() < 1e-6);
        assert!((compute_msssim(&img, &img).unwrap() - 1.0).abs() < 1e-6);
        assert!((compute_iwssim(&img, &img).unwrap() - 1.0).abs() < 1e-6);
        assert!(compute_butteraugli(&img, &img).unwrap().abs() < 1e-3);
        assert!(compute_dssim(&img, &img).unwrap().abs() < 1e-6); // 0 = identical
        assert!(compute_ciede2000(&img, &img).unwrap().abs() < 1e-6); // 0 = identical
        assert!(!compute_psnr(&img, &img).unwrap().is_finite()); // +inf
        assert!(!compute_psnr_hvs_m(&img, &img).unwrap().is_finite()); // +inf
    }

    #[test]
    fn non_finite_scores_serialize_as_null() {
        let img = sample();
        for decimals in [None, Some(2)] {
            let v = compute(&img, &img, &["psnr"], decimals).unwrap();
            assert!(v.get("psnr").unwrap().is_null());
        }
    }

    #[test]
    fn distortion_moves_each_metric_in_its_direction() {
        let (reference, distorted) = (sample(), distorted());
        assert!(compute_ssimulacra2(&reference, &distorted).unwrap() < 100.0);
        assert!(compute_ssim(&reference, &distorted).unwrap() < 1.0);
        assert!(compute_msssim(&reference, &distorted).unwrap() < 1.0);
        assert!(compute_iwssim(&reference, &distorted).unwrap() < 1.0);
        assert!(compute_dssim(&reference, &distorted).unwrap() > 0.0);
        assert!(compute_ciede2000(&reference, &distorted).unwrap() > 0.0);
        assert!(compute_butteraugli(&reference, &distorted).unwrap() > 0.0);
        assert!(compute_psnr(&reference, &distorted).unwrap().is_finite());
        assert!(
            compute_psnr_hvs_m(&reference, &distorted)
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn unknown_metric_errors() {
        let img = sample();
        assert!(compute(&img, &img, &["bogus"], None).is_err());
    }

    #[test]
    fn default_metric_set_is_all() {
        assert_eq!(requested_metrics(None).len(), METRICS.len());
        assert_eq!(requested_metrics(Some("psnr, ssim")), vec!["psnr", "ssim"]);
    }

    #[test]
    fn short_and_long_flags_parse_alike() {
        let short = [
            "iqa-cli", "-r", "a.png", "-d", "b.png", "-m", "psnr", "-f", "json", "-l",
        ];
        let long = [
            "iqa-cli",
            "--reference",
            "a.png",
            "--distorted",
            "b.png",
            "--metric",
            "psnr",
            "--format",
            "json",
            "--list-metrics",
        ];
        for argv in [&short, &long] {
            let args = Args::try_parse_from(argv).unwrap();
            assert_eq!(args.reference.as_deref(), Some(Path::new("a.png")));
            assert_eq!(args.distorted.as_deref(), Some(Path::new("b.png")));
            assert_eq!(args.metric.as_deref(), Some("psnr"));
            assert_eq!(args.format, "json");
            assert!(args.list_metrics);
            assert_eq!(args.decimals, None);
        }
    }

    #[test]
    fn help_shows_short_flags_and_keeps_the_builtin_ones() {
        // Also asserts that no two flags share a short form.
        Args::command().debug_assert();
        let help = Args::command().render_help().to_string();
        for flag in [
            "-r, --reference",
            "-d, --distorted",
            "-m, --metric",
            "-f, --format",
            "-l, --list-metrics",
            "--decimals <N>",
            "-h, --help",
            "-V, --version",
        ] {
            assert!(help.contains(flag), "{flag} missing from:\n{help}");
        }
    }

    #[test]
    fn decimals_must_be_a_small_non_negative_integer() {
        let parse = |n: &str| Args::try_parse_from(["iqa-cli", "--decimals", n]);
        assert_eq!(parse("0").unwrap().decimals, Some(0));
        assert_eq!(parse("255").unwrap().decimals, Some(255));
        for bad in ["-1", "256", "1.5", "x"] {
            assert!(parse(bad).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn round_score_rounds_finite_scores_only() {
        assert_eq!(round_score(38.11449, 3), 38.114);
        assert_eq!(round_score(38.1146, 3), 38.115);
        assert_eq!(round_score(-12.3456, 2), -12.35);
        assert_eq!(round_score(87.6, 0), 88.0);
        assert_eq!(round_score(0.1, 255), 0.1);
        assert_eq!(round_score(f64::MAX, 2), f64::MAX);
        assert!(round_score(-0.0001, 2).is_sign_positive());
        assert_eq!(round_score(f64::INFINITY, 2), f64::INFINITY);
        assert_eq!(round_score(f64::NEG_INFINITY, 2), f64::NEG_INFINITY);
        assert!(round_score(f64::NAN, 2).is_nan());
    }

    #[test]
    fn zero_decimals_prints_integers() {
        let print = |score, decimals| score_value(score, decimals).to_string();
        assert_eq!(print(87.6, Some(0)), "88");
        assert_eq!(print(-12.3, Some(0)), "-12");
        assert_eq!(print(-0.2, Some(0)), "0");
        assert_eq!(print(1e300, Some(0)), "1e+300");
        assert_eq!(print(i64::MAX as f64, Some(0)), "9.223372036854776e+18");
        for non_finite in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(print(non_finite, Some(0)), "null");
        }
        // Only zero decimals changes how a whole score prints.
        assert_eq!(print(12.0, Some(1)), "12.0");
        assert_eq!(print(12.0, None), "12.0");
    }

    #[test]
    fn decimals_flag_rounds_the_printed_scores() {
        let dir = std::env::temp_dir().join(format!("iqa-cli-decimals-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (r, d) = (dir.join("r.png"), dir.join("d.png"));
        for (path, img) in [(&r, sample()), (&d, distorted())] {
            image::save_buffer(path, img.samples(), 64, 64, image::ColorType::Rgb8).unwrap();
        }
        let output = |extra: &[&str]| {
            let mut argv = vec!["iqa-cli", "-r", r.to_str().unwrap(), "-d"];
            argv.extend([d.to_str().unwrap(), "-m", "psnr"]);
            argv.extend(extra);
            run(&Args::try_parse_from(argv).unwrap()).unwrap()
        };
        let (full, rounded) = (output(&[]), output(&["--decimals", "2"]));
        let whole = output(&["--decimals", "0"]);
        std::fs::remove_dir_all(&dir).unwrap();

        let score = compute_psnr(&sample(), &distorted()).unwrap();
        assert_eq!(full, format!("{{\"psnr\":{score}}}"));
        assert_eq!(rounded, format!("{{\"psnr\":{}}}", round_score(score, 2)));
        assert_ne!(full, rounded);
        assert_eq!(whole, format!("{{\"psnr\":{score:.0}}}"));
    }
}
