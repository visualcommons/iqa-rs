//! `iqa-cli` — a command-line front-end to the [`iqa`] crate.
//!
//! It decodes two images (a reference and a distorted version), computes one or
//! more full-reference quality metrics between them, and prints the scores as a
//! JSON object keyed by metric name. All metric math lives in the `iqa` crate;
//! this binary only decodes the inputs and reads what they declare — the jobs `iqa`
//! deliberately leaves to the caller — and serializes the results.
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
//! The metrics are `psnr`, `ssim`, `dssim`, `ms-ssim`, `ciede2000`,
//! `delta-e-itp`, `pu21-psnr`, `pu21-ssim`, `cvvdp`, `ssimulacra2`, and `butteraugli`, and
//! `iw-ssim` and `psnr-hvs-m` if the features of those names are enabled. They are not by
//! default, because of the licensing of the code they are ported from.
//!
//! Files keep their bit depth, alpha, and gray or RGB layout, and are scored in
//! the color they declare. Remarks, such as that a file declares none and is
//! treated as sRGB, go to standard error.
//!
//! An infinite score (e.g. the PSNR of two pixel-identical images) is the string
//! `"Infinity"`, and an undefined one is `null`. A metric that cannot be
//! computed has an object with an `error` in place of its score. The exit status is
//! non-zero if that happens to a metric named with `--metric`, or to all of them.
//!
//! `cvvdp` depends on the display that shows the images: `--display` names it, and must
//! fit the color of the images.
//!
//! With no `--metric`, every available metric is computed; `--list-metrics` prints
//! them and each metric's direction. `--interpret` adds what the source of a metric
//! says its score means, and lists all of that together with `--list-metrics`.
//!
//! [`iqa`]: https://crates.io/crates/iqa

mod bands;
mod icc;
mod load;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, anyhow, bail};
use bands::Scale;
use clap::Parser;
use iqa::{
    ButteraugliOptions, Ciede2000Options, ColorSpace, CvvdpDisplay, CvvdpOptions, DeltaEItpOptions,
    DssimOptions, Image, MsssimOptions, PixelFormat, PsnrOptions, Pu21PsnrOptions, Pu21SsimOptions,
    SsimOptions,
};
use load::{Declared, Decoded, FullScale, Pair};
use serde_json::{Map, Value, json};

/// A full-reference image-quality metric this CLI can compute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metric {
    Psnr,
    Ssim,
    Dssim,
    MsSsim,
    #[cfg(feature = "iw-ssim")]
    IwSsim,
    #[cfg(feature = "psnr-hvs-m")]
    PsnrHvsM,
    Ciede2000,
    DeltaEItp,
    Pu21Psnr,
    Pu21Ssim,
    Cvvdp(CvvdpDisplay),
    Ssimulacra2,
    Butteraugli,
}

impl Metric {
    /// Computes the metric, with default options but for a display, between a reference and a
    /// distorted image.
    pub fn compute<F: PixelFormat>(self, a: &Image<F>, b: &Image<F>) -> iqa::Result<f64> {
        match self {
            Self::Psnr => iqa::psnr(a, b, PsnrOptions::default()),
            Self::Ssim => iqa::ssim(a, b, SsimOptions::default()),
            Self::Dssim => iqa::dssim(a, b, DssimOptions::default()),
            Self::MsSsim => iqa::msssim(a, b, MsssimOptions::default()),
            #[cfg(feature = "iw-ssim")]
            Self::IwSsim => iqa::iwssim(a, b, iqa::IwssimOptions::default()),
            #[cfg(feature = "psnr-hvs-m")]
            Self::PsnrHvsM => iqa::psnr_hvs_m(a, b, iqa::PsnrHvsOptions::default()),
            Self::Ciede2000 => iqa::ciede2000(a, b, Ciede2000Options::default()),
            Self::DeltaEItp => iqa::delta_e_itp(a, b, DeltaEItpOptions::default()),
            Self::Pu21Psnr => iqa::pu21_psnr(a, b, Pu21PsnrOptions::default()),
            Self::Pu21Ssim => iqa::pu21_ssim(a, b, Pu21SsimOptions::default()),
            Self::Cvvdp(display) => iqa::cvvdp(a, b, CvvdpOptions::new(display)),
            Self::Ssimulacra2 => iqa::ssimulacra2(a, b),
            Self::Butteraugli => iqa::butteraugli(a, b, ButteraugliOptions::default()),
        }
    }
}

/// How the command line names and describes a metric.
struct MetricDef {
    /// CLI name, accepted by `--metric` and emitted as the JSON key.
    name: &'static str,
    /// Whether a higher score means better fidelity. `false` for Butteraugli,
    /// where `0.0` is identical and larger is worse.
    higher_is_better: bool,
    /// The metric, or why this build does not have it.
    metric: Result<Metric, &'static str>,
    /// What is published about the meaning of its scores.
    scale: &'static Scale,
}

#[cfg(feature = "iw-ssim")]
const IW_SSIM: Result<Metric, &str> = Ok(Metric::IwSsim);
#[cfg(not(feature = "iw-ssim"))]
const IW_SSIM: Result<Metric, &str> = Err(
    "this iqa-cli was built without IW-SSIM, because part of it is ported from code that its \
     authors publish without a license; if your use is permitted, enable the `iw-ssim` feature",
);

#[cfg(feature = "psnr-hvs-m")]
const PSNR_HVS_M: Result<Metric, &str> = Ok(Metric::PsnrHvsM);
#[cfg(not(feature = "psnr-hvs-m"))]
const PSNR_HVS_M: Result<Metric, &str> = Err(
    "this iqa-cli was built without PSNR-HVS-M, because its license does not allow use in \
     commercial products without the authors' permission; if your use is permitted, enable \
     the `psnr-hvs-m` feature",
);

/// Every metric this CLI knows. Add a metric by adding a row here — the
/// `--metric` parser, the default set, `--list-metrics`, and the
/// unknown-metric error all derive from this table.
const METRICS: &[MetricDef] = &[
    MetricDef {
        name: "psnr",
        higher_is_better: true,
        metric: Ok(Metric::Psnr),
        scale: &bands::PSNR,
    },
    MetricDef {
        name: "ssim",
        higher_is_better: true,
        metric: Ok(Metric::Ssim),
        scale: &bands::SSIM,
    },
    MetricDef {
        name: "dssim",
        // Structural dissimilarity `(1 - SSIM) / 2`; 0.0 is identical.
        higher_is_better: false,
        metric: Ok(Metric::Dssim),
        scale: &bands::DSSIM,
    },
    MetricDef {
        name: "ms-ssim",
        higher_is_better: true,
        metric: Ok(Metric::MsSsim),
        scale: &bands::MS_SSIM,
    },
    MetricDef {
        name: "iw-ssim",
        higher_is_better: true,
        metric: IW_SSIM,
        scale: &bands::IW_SSIM,
    },
    MetricDef {
        name: "psnr-hvs-m",
        higher_is_better: true,
        metric: PSNR_HVS_M,
        scale: &bands::PSNR_HVS_M,
    },
    MetricDef {
        name: "ciede2000",
        // CIEDE2000 (ΔE₀₀) perceptual color difference; 0.0 is identical.
        higher_is_better: false,
        metric: Ok(Metric::Ciede2000),
        scale: &bands::CIEDE2000,
    },
    MetricDef {
        name: "delta-e-itp",
        // The color difference of ITU-R BT.2124; 0.0 is identical.
        higher_is_better: false,
        metric: Ok(Metric::DeltaEItp),
        scale: &bands::DELTA_E_ITP,
    },
    MetricDef {
        name: "pu21-psnr",
        // PSNR of light in a perceptually uniform encoding, over R, G, and B.
        higher_is_better: true,
        metric: Ok(Metric::Pu21Psnr),
        scale: &bands::PU21_PSNR,
    },
    MetricDef {
        name: "pu21-ssim",
        // SSIM of luminance in the same encoding.
        higher_is_better: true,
        metric: Ok(Metric::Pu21Ssim),
        scale: &bands::PU21_SSIM,
    },
    MetricDef {
        name: "cvvdp",
        // Just-objectionable differences below 10, which is identical.
        higher_is_better: true,
        // `--display` replaces it.
        metric: Ok(Metric::Cvvdp(CvvdpDisplay::STANDARD_4K)),
        scale: &bands::CVVDP,
    },
    MetricDef {
        name: "ssimulacra2",
        higher_is_better: true,
        metric: Ok(Metric::Ssimulacra2),
        scale: &bands::SSIMULACRA2,
    },
    MetricDef {
        name: "butteraugli",
        higher_is_better: false,
        metric: Ok(Metric::Butteraugli),
        scale: &bands::BUTTERAUGLI,
    },
];

fn lookup(name: &str) -> Option<&'static MetricDef> {
    METRICS.iter().find(|m| m.name == name)
}

/// The metrics this build can compute.
fn available() -> impl Iterator<Item = &'static MetricDef> {
    METRICS.iter().filter(|m| m.metric.is_ok())
}

fn available_metrics() -> String {
    available().map(|m| m.name).collect::<Vec<_>>().join(", ")
}

#[derive(Parser, Debug)]
#[command(author, version, about = "Image-quality metrics via the iqa crate", long_about = None)]
struct Args {
    /// Reference (original) image. PNG, JPEG, or PNM, and TIFF, EXR, AVIF, or
    /// JPEG XL if this iqa-cli was built with them.
    #[arg(short, long)]
    reference: Option<PathBuf>,

    /// Distorted image to compare against the reference, in any of the same formats.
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

    /// Color of both images, replacing what the files declare: srgb, display-p3,
    /// adobe-rgb, prophoto-rgb, bt709, bt2020, bt2100-pq, bt2100-hlg, or two ITU-T
    /// H.273 code points for primaries and transfer function, such as 9/16.
    #[arg(long, value_name = "COLOR", value_parser = icc::parse_color)]
    color: Option<ColorSpace>,

    /// Luminance of a full-scale sample in cd/m².
    /// delta-e-itp, pu21-psnr, and pu21-ssim need it. Butteraugli needs it for HLG and
    /// for EXR files, and otherwise assumes 80. In EXR files it is the luminance of a
    /// sample of 1. Not for PQ, which fixes it.
    #[arg(long, value_name = "NITS")]
    peak_luminance: Option<f32>,

    /// Display that cvvdp takes the images to be shown on, by the name it has in
    /// ColorVideoVDP. It must fit the color of the images: standard_4k is for sRGB,
    /// standard_hdr_pq for bt2100-pq, and standard_hdr_hlg for bt2100-hlg.
    #[arg(
        long,
        value_name = "NAME",
        default_value = "standard_4k",
        value_parser = parse_display
    )]
    display: CvvdpDisplay,

    /// Print each score as an object that also has the description its source gives
    /// it. With `--list-metrics`, list those descriptions and their sources.
    #[arg(long)]
    interpret: bool,

    /// List the available metrics and their direction, then exit.
    #[arg(short, long)]
    list_metrics: bool,
}

/// Parses a `--display` name.
fn parse_display(name: &str) -> Result<CvvdpDisplay, String> {
    CvvdpDisplay::named(name).ok_or_else(|| {
        let known: Vec<_> = CvvdpDisplay::names().collect();
        format!("unknown display (known: {})", known.join(", "))
    })
}

/// Parses a `--metric` spec into an order-preserving list, or every
/// available metric when none was given.
fn requested_metrics(spec: Option<&str>) -> Result<Vec<&'static MetricDef>> {
    let Some(spec) = spec else {
        return Ok(available().collect());
    };
    let names = spec.split(',').map(str::trim).filter(|s| !s.is_empty());
    names
        .map(|name| {
            lookup(name).with_context(|| {
                format!(
                    "unknown metric '{name}' (available: {})",
                    available_metrics()
                )
            })
        })
        .collect()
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

/// Converts `score` to the JSON value to print, rounded when `decimals` is given.
///
/// JSON has no infinite numbers, so those become the strings `"Infinity"` and
/// `"-Infinity"`, which JavaScript, Python, and Rust all parse as numbers. An
/// undefined score (NaN) is `null`.
fn score_value(score: f64, decimals: Option<u8>) -> Value {
    if score.is_infinite() {
        let text = if score > 0.0 { "Infinity" } else { "-Infinity" };
        return Value::from(text);
    }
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

/// Computes the metrics and returns the scores as a JSON object, with finite ones
/// rounded when `decimals` is given, and the names of the metrics that failed.
///
/// With `interpret`, a score is an object that also has its `interpretation`, which is
/// that of the score before rounding.
///
/// A metric that cannot be computed does not stop the others. Its value is an
/// object whose `error` says why.
fn compute(
    pair: &dyn Pair,
    metrics: &[&'static MetricDef],
    display: CvvdpDisplay,
    decimals: Option<u8>,
    interpret: bool,
) -> (Value, Vec<&'static str>) {
    let mut out = Map::new();
    let mut failed = Vec::new();
    for def in metrics {
        let score = match def.metric {
            Ok(Metric::Cvvdp(_)) => pair
                .score(Metric::Cvvdp(display))
                .map_err(|e| e.to_string()),
            Ok(metric) => pair.score(metric).map_err(|e| e.to_string()),
            Err(reason) => Err(reason.to_string()),
        };
        let value = match score {
            Ok(score) if interpret => json!({
                "score": score_value(score, decimals),
                "interpretation": def.scale.interpret(score),
            }),
            Ok(score) => score_value(score, decimals),
            Err(e) => {
                failed.push(def.name);
                json!({ "error": e })
            }
        };
        out.insert(def.name.to_string(), value);
    }
    (Value::Object(out), failed)
}

/// Decides what color an image has: the one stated with `--color`, else the one the
/// file declares, else sRGB. Adds a note where that is not simply what the file says.
fn resolve_color(
    path: &Path,
    declared: Declared,
    stated: Option<ColorSpace>,
    notes: &mut Vec<String>,
) -> Result<ColorSpace> {
    let path = path.display();
    match (declared, stated) {
        (Declared::Nothing, None) => {
            notes.push(format!("{path} declares no color; treated as sRGB"));
            Ok(ColorSpace::SRGB)
        }
        (Declared::Color(color), None) => Ok(color),
        (Declared::Unusable(reason), None) => {
            bail!("cannot use the color {path} declares: {reason}; state one with --color")
        }
        (Declared::Color(color), Some(stated)) if color != stated => {
            notes.push(format!("--color replaces the color {path} declares"));
            Ok(stated)
        }
        (Declared::Unusable(reason), Some(stated)) => {
            notes.push(format!(
                "--color replaces the color {path} declares, which cannot be used: {reason}"
            ));
            Ok(stated)
        }
        (_, Some(stated)) => Ok(stated),
    }
}

/// What a run prints.
#[derive(Debug)]
struct Report {
    /// The JSON line for standard output.
    json: String,
    /// Why the run failed although it has output, if it did.
    failure: Option<String>,
}

/// Loads the inputs and computes the requested metrics. Adds remarks for standard
/// error to `notes`, also where it fails later: they can help to see why.
fn run(args: &Args, notes: &mut Vec<String>) -> Result<Report> {
    if args.format != "json" {
        bail!("unsupported --format '{}' (only 'json')", args.format);
    }
    let metrics = requested_metrics(args.metric.as_deref())?;
    let reference_path = args.reference.as_ref().context("--reference is required")?;
    let distorted_path = args.distorted.as_ref().context("--distorted is required")?;

    let mut open = |path: &Path| -> Result<(Decoded, ColorSpace)> {
        let mut image = load::load(path)?;
        if let Some(note) = &image.left_out {
            notes.push(format!("{} {note}", path.display()));
        }
        if let (FullScale::Open(Some(nits)), None) = (image.full_scale, args.peak_luminance) {
            notes.push(format!(
                "{} says that a sample of 1 is {nits} cd/m²; to use that, give \
                 --peak-luminance {nits}",
                path.display()
            ));
        }
        let declared = std::mem::replace(&mut image.color, Declared::Nothing);
        let color = resolve_color(path, declared, args.color, notes)?;
        Ok((image, color))
    };
    let (reference, color) = open(reference_path)?;
    let (distorted, other) = open(distorted_path)?;
    if color != other {
        // Computing anything would compare numbers that mean different colors.
        return Err(anyhow!(iqa::Error::ColorMismatch {
            a: Box::new(color),
            b: Box::new(other),
        })
        .context(
            "the images have different colors; convert one, or state the color of both with --color",
        ));
    }
    let color = match args.peak_luminance {
        Some(nits) => color.with_peak_luminance(nits)?,
        None => color,
    };
    let pair = load::pair(reference, distorted, color)?;

    let (json, failed) = compute(
        pair.as_ref(),
        &metrics,
        args.display,
        args.decimals,
        args.interpret,
    );
    // Without `--metric`, a metric that cannot score this kind of image is expected.
    let all_failed = !metrics.is_empty() && failed.len() == metrics.len();
    let failure = (!failed.is_empty() && (args.metric.is_some() || all_failed))
        .then(|| format!("not scored: {}", failed.join(", ")));
    Ok(Report {
        json: json.to_string(),
        failure,
    })
}

/// The metrics and their direction, and what their scores mean if `interpret`.
fn metric_list(interpret: bool) -> String {
    let mut out = String::new();
    for m in available() {
        let dir = if m.higher_is_better {
            "higher is better"
        } else {
            "lower is better"
        };
        out += &format!("{:<14} {dir}\n", m.name);
        if interpret {
            for line in m.scale.listing() {
                out += &format!("    {line}\n");
            }
        }
    }
    out
}

fn main() -> Result<ExitCode> {
    let args = Args::parse();
    if args.list_metrics {
        print!("{}", metric_list(args.interpret));
        return Ok(ExitCode::SUCCESS);
    }
    let mut notes = Vec::new();
    let report = run(&args, &mut notes);
    for note in &notes {
        eprintln!("note: {note}");
    }
    let report = report?;
    println!("{}", report.json);
    Ok(match report.failure {
        None => ExitCode::SUCCESS,
        Some(failure) => {
            eprintln!("error: {failure}");
            ExitCode::FAILURE
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use iqa::{Rgb8, TransferFunction};

    fn score(metric: Metric, a: &Image<Rgb8>, b: &Image<Rgb8>) -> f64 {
        metric.compute(a, b).unwrap()
    }

    /// A pair whose scores are given.
    struct Scores(fn(Metric) -> iqa::Result<f64>);

    impl Pair for Scores {
        fn score(&self, metric: Metric) -> iqa::Result<f64> {
            self.0(metric)
        }
    }

    fn defs(spec: &str) -> Vec<&'static MetricDef> {
        requested_metrics(Some(spec)).unwrap()
    }

    /// A deterministic gradient, large enough for SSIMULACRA2's and
    /// Butteraugli's multi-scale downsampling.
    fn sample() -> Image<Rgb8> {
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
    fn distorted() -> Image<Rgb8> {
        let base = sample();
        let bytes: Vec<u8> = base
            .samples()
            .iter()
            .map(|&b| b.saturating_add(40))
            .collect();
        Image::srgb8(64, 64, bytes).unwrap()
    }

    const DISPLAY: CvvdpDisplay = CvvdpDisplay::STANDARD_4K;

    /// `img` with its white at 100 cd/m², which the metrics of light have to know.
    fn lit(img: &Image<Rgb8>) -> Image<Rgb8> {
        let color = ColorSpace::SRGB.with_peak_luminance(100.0).unwrap();
        Image::new(img.width(), img.height(), img.samples().to_vec(), color).unwrap()
    }

    #[test]
    fn identical_images_score_perfectly() {
        let img = sample();
        assert!((score(Metric::Ssimulacra2, &img, &img) - 100.0).abs() < 1e-4);
        assert!((score(Metric::Ssim, &img, &img) - 1.0).abs() < 1e-6);
        assert!((score(Metric::MsSsim, &img, &img) - 1.0).abs() < 1e-6);
        #[cfg(feature = "iw-ssim")]
        assert!((score(Metric::IwSsim, &img, &img) - 1.0).abs() < 1e-6);
        assert!(score(Metric::Butteraugli, &img, &img).abs() < 1e-3);
        assert!(score(Metric::Dssim, &img, &img).abs() < 1e-6); // 0 = identical
        assert!(score(Metric::Ciede2000, &img, &img).abs() < 1e-6); // 0 = identical
        assert_eq!(score(Metric::DeltaEItp, &lit(&img), &lit(&img)), 0.0);
        assert_eq!(score(Metric::Pu21Ssim, &lit(&img), &lit(&img)), 1.0);
        assert!(!score(Metric::Pu21Psnr, &lit(&img), &lit(&img)).is_finite()); // +inf
        assert_eq!(score(Metric::Cvvdp(DISPLAY), &img, &img), 10.0);
        assert!(!score(Metric::Psnr, &img, &img).is_finite()); // +inf
        #[cfg(feature = "psnr-hvs-m")]
        assert!(!score(Metric::PsnrHvsM, &img, &img).is_finite()); // +inf
    }

    #[test]
    fn infinite_and_undefined_scores_are_told_apart() {
        let pair = Scores(|metric| {
            Ok(match metric {
                Metric::Psnr => f64::INFINITY,
                Metric::Ssimulacra2 => f64::NEG_INFINITY,
                _ => f64::NAN,
            })
        });
        for decimals in [None, Some(0), Some(2)] {
            let (json, failed) = compute(
                &pair,
                &defs("psnr,ssimulacra2,ssim"),
                DISPLAY,
                decimals,
                false,
            );
            let expected = r#"{"psnr":"Infinity","ssim":null,"ssimulacra2":"-Infinity"}"#;
            assert_eq!(json.to_string(), expected);
            assert!(failed.is_empty());
        }
    }

    #[test]
    fn a_failing_metric_keeps_the_scores_of_the_others() {
        let pair = Scores(|metric| match metric {
            Metric::Ssim => Err(iqa::Error::ImageTooSmall(4, 4, 11)),
            _ => Ok(0.5),
        });
        let (json, failed) = compute(&pair, &defs("psnr,ssim,dssim"), DISPLAY, None, false);
        let reason = "image too small: 4x4, minimum is 11x11";
        let expected = json!({ "psnr": 0.5, "ssim": { "error": reason }, "dssim": 0.5 });
        assert_eq!(json, expected);
        assert_eq!(failed, ["ssim"]);
    }

    #[test]
    fn interpret_puts_a_description_next_to_each_score() {
        let pair = Scores(|metric| match metric {
            Metric::Ssim => Err(iqa::Error::ImageTooSmall(4, 4, 11)),
            Metric::Ssimulacra2 => Ok(69.96),
            Metric::Dssim => Ok(f64::NAN),
            _ => Ok(f64::INFINITY),
        });
        let metrics = defs("psnr,ssim,dssim,ssimulacra2");
        let (json, failed) = compute(&pair, &metrics, DISPLAY, Some(0), true);
        let between = "between medium quality (50) and high quality (70)";
        let expected = json!({
            "psnr": { "score": "Infinity", "interpretation": "no published interpretation" },
            "ssim": { "error": "image too small: 4x4, minimum is 11x11" },
            "dssim": { "score": null, "interpretation": null },
            // The score before rounding is below 70.
            "ssimulacra2": { "score": 70, "interpretation": between },
        });
        assert_eq!(json, expected);
        assert_eq!(failed, ["ssim"]);
    }

    #[test]
    fn list_adds_the_descriptions_only_when_asked() {
        let plain = metric_list(false);
        assert_eq!(plain.lines().count(), available().count());
        assert!(plain.starts_with("psnr           higher is better\nssim "));
        let full = metric_list(true);
        for def in METRICS {
            let entry = format!("\n{:<14} ", def.name);
            assert_eq!(format!("\n{full}").contains(&entry), def.metric.is_ok());
        }
        assert!(full.contains("\n    70        high quality: artifacts are perceptible"));
        assert!(full.contains("\n    no published interpretation: "));
        // Without the added lines, it is the plain list.
        let mut kept: Vec<_> = full.lines().collect();
        kept.retain(|line| !line.starts_with(' '));
        assert_eq!(kept, plain.lines().collect::<Vec<_>>());
    }

    #[test]
    fn a_stated_color_replaces_the_declared_one_and_says_so() {
        let resolve = |declared, stated| {
            let mut notes = Vec::new();
            let color = resolve_color(Path::new("a.png"), declared, stated, &mut notes);
            (color.map_err(|e| e.to_string()), notes.join("\n"))
        };
        let p3 = ColorSpace::DISPLAY_P3;
        let unusable = || Declared::Unusable("it is table-based".into());

        let (color, note) = resolve(Declared::Nothing, None);
        assert_eq!(color, Ok(ColorSpace::SRGB));
        assert_eq!(note, "a.png declares no color; treated as sRGB");
        assert_eq!(resolve(Declared::Color(p3), None), (Ok(p3), String::new()));
        let (color, _) = resolve(unusable(), None);
        assert!(
            color
                .unwrap_err()
                .contains("it is table-based; state one with --color")
        );

        assert_eq!(
            resolve(Declared::Nothing, Some(p3)),
            (Ok(p3), String::new())
        );
        assert_eq!(
            resolve(Declared::Color(p3), Some(p3)),
            (Ok(p3), String::new())
        );
        for declared in [Declared::Color(ColorSpace::SRGB), unusable()] {
            let (color, note) = resolve(declared, Some(p3));
            assert_eq!(color, Ok(p3));
            assert!(note.starts_with("--color replaces the color a.png declares"));
        }
    }

    #[test]
    fn color_flag_takes_names_and_code_points() {
        let parse = |text: &str| Args::try_parse_from(["iqa-cli", "--color", text]);
        for name in icc::NAMES.split(", ") {
            assert!(parse(name).unwrap().color.is_some(), "{name}");
        }
        let color = |text: &str| parse(text).unwrap().color.unwrap();
        assert_eq!(color("1/13"), ColorSpace::SRGB);
        assert_eq!(color("srgb"), ColorSpace::SRGB);
        assert_eq!(color("12/13"), color("display-p3"));
        assert_eq!(color("9/16"), color("bt2100-pq"));
        assert_eq!(color("9/18"), color("bt2100-hlg"));
        assert_eq!(color("9/14"), color("bt2020"));
        assert_eq!(color("1/1"), color("bt709"));
        assert_eq!(color("1/8").transfer(), TransferFunction::Linear);
        assert_eq!(color("1/4").transfer(), TransferFunction::Gamma(2.2));
        for bad in ["", "p3", "9", "9/2", "2/13", "9/16/0", "256/1", "-1/1"] {
            assert!(parse(bad).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn distortion_moves_each_metric_in_its_direction() {
        let (reference, distorted) = (sample(), distorted());
        assert!(score(Metric::Ssimulacra2, &reference, &distorted) < 100.0);
        assert!(score(Metric::Ssim, &reference, &distorted) < 1.0);
        assert!(score(Metric::MsSsim, &reference, &distorted) < 1.0);
        #[cfg(feature = "iw-ssim")]
        assert!(score(Metric::IwSsim, &reference, &distorted) < 1.0);
        assert!(score(Metric::Dssim, &reference, &distorted) > 0.0);
        assert!(score(Metric::Ciede2000, &reference, &distorted) > 0.0);
        assert!(score(Metric::DeltaEItp, &lit(&reference), &lit(&distorted)) > 0.0);
        assert!(score(Metric::Pu21Ssim, &lit(&reference), &lit(&distorted)) < 1.0);
        assert!(score(Metric::Pu21Psnr, &lit(&reference), &lit(&distorted)).is_finite());
        assert!(score(Metric::Cvvdp(DISPLAY), &reference, &distorted) < 10.0);
        assert!(score(Metric::Butteraugli, &reference, &distorted) > 0.0);
        assert!(score(Metric::Psnr, &reference, &distorted).is_finite());
        #[cfg(feature = "psnr-hvs-m")]
        assert!(score(Metric::PsnrHvsM, &reference, &distorted).is_finite());
    }

    #[test]
    fn display_flag_takes_the_names_of_the_original() {
        let parse = |argv: &[&str]| Args::try_parse_from([&["iqa-cli"], argv].concat());
        assert_eq!(parse(&[]).unwrap().display, DISPLAY);
        for name in CvvdpDisplay::names() {
            let display = parse(&["--display", name]).unwrap().display;
            assert_eq!(Some(display), CvvdpDisplay::named(name));
        }
        let error = parse(&["--display", "tv"]).unwrap_err().to_string();
        assert!(error.contains("standard_hdr_pq"), "{error}");
    }

    #[test]
    fn unknown_metric_errors() {
        assert!(requested_metrics(Some("psnr,bogus")).is_err());
    }

    #[test]
    fn default_metric_set_is_all_that_are_built() {
        let names = |defs: Vec<&MetricDef>| defs.iter().map(|def| def.name).collect::<Vec<_>>();
        let mut built = names(METRICS.iter().collect());
        built.retain(|&name| cfg!(feature = "psnr-hvs-m") || name != "psnr-hvs-m");
        built.retain(|&name| cfg!(feature = "iw-ssim") || name != "iw-ssim");
        assert_eq!(names(requested_metrics(None).unwrap()), built);
        assert_eq!(available_metrics(), built.join(", "));
        assert_eq!(names(defs("psnr, ssim,")), ["psnr", "ssim"]);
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
            "--interpret",
            "--color <COLOR>",
            "--peak-luminance <NITS>",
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
        // Only zero decimals changes how a whole score prints.
        assert_eq!(print(12.0, Some(1)), "12.0");
        assert_eq!(print(12.0, None), "12.0");
    }

    #[test]
    #[cfg(feature = "png")]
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
            run(&Args::try_parse_from(argv).unwrap(), &mut Vec::new())
                .unwrap()
                .json
        };
        let (full, rounded) = (output(&[]), output(&["--decimals", "2"]));
        let whole = output(&["--decimals", "0"]);
        std::fs::remove_dir_all(&dir).unwrap();

        let score = score(Metric::Psnr, &sample(), &distorted());
        assert_eq!(full, format!("{{\"psnr\":{score}}}"));
        assert_eq!(rounded, format!("{{\"psnr\":{}}}", round_score(score, 2)));
        assert_ne!(full, rounded);
        assert_eq!(whole, format!("{{\"psnr\":{score:.0}}}"));
    }
}
