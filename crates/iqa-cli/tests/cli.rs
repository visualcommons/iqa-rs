//! Runs the built `iqa-cli` on files and checks what it prints.
//!
//! The scores of the reference tools come from the same files. Most are fixtures of
//! the `iqa` crate. The rest are made here, by giving those other color chunks or
//! fewer bits; [`write_files`] saves them for the tools.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

type Bytes = Vec<u8>;

/// A file of this crate's fixtures.
fn own(name: &str) -> Bytes {
    read(&Path::new("tests/fixtures").join(name))
}

/// A SSIMULACRA2 fixture of the `iqa` crate.
fn shared(name: &str) -> Bytes {
    read(&Path::new("../../tests/fixtures/ssimulacra2").join(name))
}

fn read(path: &Path) -> Bytes {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A PNG chunk: length, type, data, and the CRC-32 of the last two.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Bytes {
    let body = [kind, data].concat();
    let crc = !body.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 * (c & 1))
        })
    });
    let length = u32::try_from(data.len()).unwrap();
    [&length.to_be_bytes()[..], &body, &crc.to_be_bytes()].concat()
}

/// A zlib stream that stores the data without compression.
fn zlib(data: &[u8]) -> Bytes {
    let length = u16::try_from(data.len()).unwrap();
    let (a, b) = data.iter().fold((1u32, 0u32), |(a, b), &byte| {
        let a = (a + u32::from(byte)) % 65_521;
        (a, (b + a) % 65_521)
    });
    [
        &b"\x78\x01\x01"[..],
        &length.to_le_bytes(),
        &(!length).to_le_bytes(),
        data,
        &(b << 16 | a).to_be_bytes(),
    ]
    .concat()
}

/// An `iCCP` chunk.
fn iccp(profile: &[u8]) -> Bytes {
    chunk(b"iCCP", &[&b"profile\0\0"[..], &zlib(profile)].concat())
}

fn cicp(codes: [u8; 4]) -> Bytes {
    chunk(b"cICP", &codes)
}

/// The PNG with `color` in place of the color chunks it has.
fn recolor(png: &[u8], color: &[u8]) -> Bytes {
    let (header, mut rest) = png.split_at(33);
    let mut out = [header, color].concat();
    while !rest.is_empty() {
        let length = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        let (chunk, tail) = rest.split_at(length + 12);
        if ![b"cHRM", b"gAMA"]
            .iter()
            .any(|kind| chunk[4..].starts_with(*kind))
        {
            out.extend(chunk);
        }
        rest = tail;
    }
    out
}

/// The 16-bit PPM fixture `name` with only its highest `bits`.
fn fewer_bits(name: &str, bits: u32) -> Bytes {
    let file = shared(name);
    let header = b"P6\n61 43\n65535\n";
    let samples = file.strip_prefix(header).unwrap();
    let mut out = format!("P6\n61 43\n{}\n", (1 << bits) - 1).into_bytes();
    let (pairs, _) = samples.as_chunks::<2>();
    out.extend(
        pairs
            .iter()
            .map(|&pair| (u16::from_be_bytes(pair) >> (16 - bits)).to_be_bytes())
            // One byte per sample up to 8 bits.
            .flat_map(|bytes| bytes.into_iter().skip(usize::from(bits <= 8))),
    );
    out
}

/// A pair of files.
struct Case {
    label: &'static str,
    extension: &'static str,
    reference: Bytes,
    distorted: Bytes,
    args: &'static [&'static str],
}

/// The scores that the reference tools print for [`cases`]: the label, that of
/// `ssimulacra2` 2.1, and that of `butteraugli_main`.
///
/// `ssimulacra2` is built from `third_party/ssimulacra2`. It does not read `cICP`,
/// so it has no score there. `butteraugli_main` is that of libjxl 0.8.2, built with
/// lcms2. Its score is the 3-norm, with `--intensity_target` 10000 for PQ and 1000
/// for HLG. Both read the files with libpng and libjpeg-turbo.
const GOLDENS: &[(&str, Option<f64>, f64)] = &[
    ("p3", Some(29.11994603), 2.348288),
    ("adobe", Some(27.00894923), 2.445607),
    ("bt2020", Some(18.42799383), 2.600585),
    ("prophoto", Some(20.61567632), 4.892220),
    ("linear", Some(36.67488300), 3.652895),
    ("alpha", Some(-13.78623817), 46.398856),
    ("p3_alpha", Some(-18.80655052), 46.963676),
    ("icc_p3", Some(29.12353057), 2.348185),
    ("icc_adobe", Some(27.00175059), 2.446319),
    ("icc_p3_alpha", Some(-18.80284910), 46.962137),
    ("cicp_p3", None, 2.348288),
    ("cicp_pq", None, 9.704525),
    ("cicp_pq_alpha", None, 116.688677),
    ("cicp_hlg", None, 5.882261),
    ("ten_bit", Some(33.54281001), 2.254665),
    ("twelve_bit", Some(33.53460663), 2.255767),
    ("eight_and_sixteen_bit", Some(33.55661044), 2.239481),
    ("ten_and_eight_bit", Some(33.36065649), 2.271763),
    ("jpeg", Some(90.89647075), 0.628898),
    // The tools do not read TIFF. These are the scores of `icc_p3` and `icc_p3_alpha`, which
    // have the same samples and profile.
    ("tiff_p3", Some(29.12353057), 2.348185),
    ("tiff_p3_alpha", Some(-18.80284910), 46.962137),
    // Nor do they read AVIF or JPEG XL as built. These are the scores of the PNG and PPM files
    // that have the same samples and color.
    ("avif_p3", Some(29.12353057), 2.348185),
    ("avif_alpha", Some(-13.78623817), 46.398856),
    ("avif_ten_bit", Some(33.54281001), 2.254665),
    ("avif_twelve_bit", Some(33.53460663), 2.255767),
    ("jxl_p3", Some(29.11994603), 2.348288),
    ("jxl_p3_alpha", Some(-18.80655052), 46.963676),
    ("jxl_ten_bit", Some(33.54281001), 2.254665),
    ("jxl_pq", None, 9.704525),
    // Built with OpenEXR, and with `--intensity_target` 80 and 600. The tools round samples to
    // half floats. For `exr_hdr` they got the color divided by alpha: although they read EXR
    // color as multiplied by alpha, they multiply it again when they blend.
    ("exr_linear", Some(36.67435139), 3.653140),
    ("exr_hdr", Some(-37.65158634), 32.836520),
];

fn cases() -> Vec<Case> {
    let case = |label, extension, make: &dyn Fn(&str) -> Bytes| Case {
        label,
        extension,
        reference: make("ref"),
        distorted: make("dist"),
        args: &[],
    };
    let as_is =
        |label: &'static str| case(label, "png", &|side| shared(&format!("{label}_{side}.png")));
    let png = |label, base: &str, color: Bytes| {
        case(label, "png", &|side| {
            recolor(&shared(&format!("{base}_{side}.png")), &color)
        })
    };
    let icc = |name: &str| iccp(&own(&format!("icc/{name}.icc")));
    // In `base`: `p3` has 8-bit RGB, `bt2020` 16-bit RGB, `alpha` 8-bit RGBA, and
    // `p3_alpha` 16-bit RGBA.
    #[allow(unused_mut, reason = "more only with some features")]
    let mut cases = vec![
        as_is("p3"),
        as_is("adobe"),
        as_is("bt2020"),
        as_is("prophoto"),
        as_is("linear"),
        as_is("alpha"),
        as_is("p3_alpha"),
        png("icc_p3", "p3", icc("DisplayP3-v4")),
        png("icc_adobe", "bt2020", icc("AdobeCompat-v2")),
        png("icc_p3_alpha", "p3_alpha", icc("DisplayP3-v4")),
        png("cicp_p3", "p3", cicp([12, 13, 0, 1])),
        png("cicp_pq", "bt2020", cicp([9, 16, 0, 1])),
        png("cicp_pq_alpha", "p3_alpha", cicp([9, 16, 0, 1])),
        Case {
            args: &["--peak-luminance", "1000"],
            ..png("cicp_hlg", "bt2020", cicp([9, 18, 0, 1]))
        },
        case("ten_bit", "ppm", &|side| {
            fewer_bits(&format!("sixteen_bit_{side}.ppm"), 10)
        }),
        case("twelve_bit", "ppm", &|side| {
            fewer_bits(&format!("sixteen_bit_{side}.ppm"), 12)
        }),
        // The reference and the distorted file differ in depth.
        case("eight_and_sixteen_bit", "ppm", &|side| match side {
            "ref" => fewer_bits("sixteen_bit_ref.ppm", 8),
            _ => shared("sixteen_bit_dist.ppm"),
        }),
        case("ten_and_eight_bit", "ppm", &|side| {
            let bits = if side == "ref" { 10 } else { 8 };
            fewer_bits(&format!("sixteen_bit_{side}.ppm"), bits)
        }),
        case("jpeg", "jpg", &|side| own(&format!("p3_{side}.jpg"))),
    ];
    #[cfg(feature = "tiff")]
    cases.extend([
        case("tiff_p3", "tif", &|side| own(&format!("p3_{side}.tif"))),
        case("tiff_p3_alpha", "tif", &|side| {
            own(&format!("p3_alpha_{side}.tif"))
        }),
    ]);
    #[cfg(feature = "exr")]
    cases.extend([
        Case {
            args: &["--peak-luminance", "80"],
            ..case("exr_linear", "exr", &|side| {
                own(&format!("linear_{side}.exr"))
            })
        },
        Case {
            args: &["--peak-luminance", "600"],
            ..case("exr_hdr", "exr", &|side| own(&format!("hdr_{side}.exr")))
        },
    ]);
    #[cfg(feature = "avif")]
    cases.extend([
        case("avif_p3", "avif", &|side| own(&format!("p3_{side}.avif"))),
        case("avif_alpha", "avif", &|side| {
            own(&format!("alpha_{side}.avif"))
        }),
        case("avif_ten_bit", "avif", &|side| {
            own(&format!("10_bit_{side}.avif"))
        }),
        case("avif_twelve_bit", "avif", &|side| {
            own(&format!("12_bit_{side}.avif"))
        }),
    ]);
    #[cfg(feature = "jxl")]
    cases.extend([
        case("jxl_p3", "jxl", &|side| own(&format!("p3_{side}.jxl"))),
        case("jxl_p3_alpha", "jxl", &|side| {
            own(&format!("p3_alpha_{side}.jxl"))
        }),
        case("jxl_ten_bit", "jxl", &|side| {
            own(&format!("10_bit_{side}.jxl"))
        }),
        case("jxl_pq", "jxl", &|side| own(&format!("pq_{side}.jxl"))),
    ]);
    cases
}

/// A new directory for the files of one test, removed when dropped.
struct Files(PathBuf);

impl Files {
    fn new(test: &str) -> Self {
        let name = format!("iqa-cli-{test}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn add(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Runs the CLI on two files with this content.
    fn run(&self, reference: &[u8], distorted: &[u8], args: &[&str]) -> Output {
        let reference = self.add("reference", reference);
        let distorted = self.add("distorted", distorted);
        run(&reference, &distorted, args)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Output {
    success: bool,
    /// `Null` where nothing was printed.
    json: Value,
    stderr: String,
}

fn run(reference: &Path, distorted: &Path, args: &[&str]) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_iqa-cli"))
        .arg("-r")
        .arg(reference)
        .arg("-d")
        .arg(distorted)
        .args(args)
        .output()
        .unwrap();
    Output {
        success: output.status.success(),
        json: serde_json::from_slice(&output.stdout).unwrap_or_default(),
        stderr: String::from_utf8(output.stderr).unwrap(),
    }
}

#[test]
fn scores_match_the_reference_tools() {
    let files = Files::new("reference");
    let mut misses = Vec::new();
    for case in cases() {
        let output = files.run(&case.reference, &case.distorted, case.args);
        let label = case.label;
        assert!(output.success, "{label}: {}", output.stderr);
        let &(_, ssimulacra2, butteraugli) = GOLDENS.iter().find(|g| g.0 == label).unwrap();
        // Room for CPUs without fused multiply-add, as in the crate's own reference
        // tests, and for the rounding of colors described below. JPEG decoders may
        // round samples differently.
        let tolerance = if label == "jpeg" { 0.05 } else { 0.025 };
        // Relative. The tools take rounded numbers in color chunks and profiles at
        // face value: 55,556 in `gAMA` as an exponent of 1.79999, and not 1.8.
        let butteraugli_tolerance = butteraugli * 3e-4;
        for (metric, golden, tolerance) in [
            ("ssimulacra2", ssimulacra2, tolerance),
            ("butteraugli", Some(butteraugli), butteraugli_tolerance),
        ] {
            let Some(golden) = golden else { continue };
            let ours = output.json[metric].as_f64().unwrap_or(f64::NAN);
            let delta = (ours - golden).abs();
            eprintln!("{label} {metric}: ours={ours:.8} tool={golden} (Δ={delta:.1e})");
            if delta > tolerance || delta.is_nan() {
                misses.push((label, metric));
            }
        }
    }
    assert!(misses.is_empty(), "further off than allowed: {misses:?}");
}

/// `p3_ref.png` with another color.
fn colored(color: Bytes) -> Bytes {
    recolor(&shared("p3_ref.png"), &color)
}

#[test]
fn files_without_color_are_scored_as_srgb_with_a_note() {
    let files = Files::new("undeclared");
    let output = files.run(
        &colored(vec![]),
        &colored(chunk(b"sRGB", &[0])),
        &["-m", "psnr"],
    );
    assert!(output.success);
    assert_eq!(output.json, json!({ "psnr": "Infinity" }));
    let notes: Vec<_> = output.stderr.lines().collect();
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("reference declares no color; treated as sRGB"));
}

#[test]
fn one_refusal_does_not_discard_the_other_scores() {
    let files = Files::new("refusal");
    let [reference, distorted] = ["bt2020_ref.png", "bt2020_dist.png"]
        .map(|name| recolor(&shared(name), &cicp([9, 16, 0, 1])));
    // The default display of CVVDP is for sRGB.
    let refused = ["ciede2000", "psnr-hvs-m", "cvvdp", "ssimulacra2"];

    // Without `--metric`, some refusals are to be expected.
    let all = files.run(&reference, &distorted, &[]);
    assert!(all.success, "{}", all.stderr);
    let scores = all.json.as_object().unwrap();
    for (metric, built, _) in OPT_IN {
        assert_eq!(scores.contains_key(metric), built, "{metric}");
    }
    let opt_in = OPT_IN.iter().filter(|(_, built, _)| *built).count();
    assert_eq!(scores.len(), 11 + opt_in);
    for (metric, score) in scores {
        if refused.contains(&metric.as_str()) {
            let reason = score["error"].as_str().unwrap();
            assert!(reason.contains("cannot score this color"), "{reason}");
        } else {
            assert!(score.is_f64(), "{metric}: {score}");
        }
    }

    let named = files.run(&reference, &distorted, &["-m", "psnr,ssimulacra2"]);
    assert!(!named.success);
    assert_eq!(named.json["psnr"], all.json["psnr"]);
    assert_eq!(named.json["ssimulacra2"], all.json["ssimulacra2"]);
    assert_eq!(named.stderr, "error: not scored: ssimulacra2\n");
}

/// The metrics that are not built by default, whether they are here, and what the error has
/// to say where they are not: that the reason is a license.
const OPT_IN: [(&str, bool, &[&str]); 2] = [
    (
        "psnr-hvs-m",
        cfg!(feature = "psnr-hvs-m"),
        &["license", "commercial", "`psnr-hvs-m` feature"],
    ),
    (
        "iw-ssim",
        cfg!(feature = "iw-ssim"),
        &["without a license", "`iw-ssim` feature"],
    ),
];

#[test]
fn opt_in_metrics_are_scored_or_say_why_they_are_not_built() {
    let files = Files::new("opt-in");
    let [reference, distorted] = ["p3_ref.png", "p3_dist.png"].map(shared);
    for (metric, built, parts) in OPT_IN {
        let output = files.run(&reference, &distorted, &["-m", &format!("psnr,{metric}")]);
        assert_eq!(output.success, built, "{metric}: {}", output.stderr);
        assert!(output.json["psnr"].is_f64(), "{}", output.json);
        if built {
            assert!(output.json[metric].is_f64(), "{}", output.json);
            continue;
        }
        let reason = output.json[metric]["error"].as_str().unwrap();
        for part in parts {
            assert!(reason.contains(part), "{part} missing from: {reason}");
        }
        let error = format!("error: not scored: {metric}\n");
        assert!(output.stderr.ends_with(&error), "{}", output.stderr);
    }
}

#[test]
fn decimals_rounds_the_printed_scores() {
    let files = Files::new("decimals");
    let [a, b] = ["gradient_ref.ppm", "gradient_lo.ppm"].map(shared);
    let score = |args: &[&str]| {
        let output = files.run(&a, &b, &[&["-m", "psnr"], args].concat());
        output.json["psnr"].clone()
    };
    let exact = score(&[]).as_f64().unwrap();
    let rounded = (exact * 100.0).round() / 100.0;
    assert_ne!(exact, rounded);
    assert_eq!(score(&["--decimals", "2"]), json!(rounded));
    assert_eq!(score(&["--decimals", "0"]), json!(exact.round() as i64));
}

#[test]
fn a_run_without_any_score_fails() {
    let files = Files::new("unscored");
    let linear = colored(cicp([9, 16, 0, 1]));
    let output = files.run(&linear, &linear, &["-m", "ssimulacra2"]);
    assert!(!output.success);
    assert!(output.json["ssimulacra2"]["error"].is_string());
}

#[test]
fn hlg_needs_a_peak_luminance_for_metrics_of_light() {
    let files = Files::new("hlg");
    let hlg = colored(cicp([9, 18, 0, 1]));
    let output = files.run(
        &hlg,
        &hlg,
        &["-m", "psnr,butteraugli,delta-e-itp,pu21-psnr,pu21-ssim"],
    );
    assert!(!output.success);
    assert_eq!(output.json["psnr"], "Infinity");
    for metric in ["butteraugli", "delta-e-itp", "pu21-psnr", "pu21-ssim"] {
        let reason = output.json[metric]["error"].as_str().unwrap();
        assert!(reason.contains("peak luminance"), "{metric}: {reason}");
    }

    let metrics = "butteraugli,delta-e-itp,pu21-psnr,pu21-ssim";
    let args = ["-m", metrics, "--peak-luminance", "1000"];
    assert!(files.run(&hlg, &hlg, &args).success);
}

/// The files of the crate's own reference test, with its scores from `colour-science`.
#[test]
fn delta_e_itp_scores_files_as_colour_science_does() {
    let files = Files::new("delta-e-itp");
    let [reference, distorted] = ["full_ref.ppm", "full_dist.ppm"]
        .map(|name| read(&Path::new("../../tests/fixtures/delta_e_itp").join(name)));
    for (color, peak, golden) in [
        ("bt2100-hlg", "2000", 12.378_653_099_9),
        ("adobe-rgb", "160", 8.740_004_322_2),
        ("9/8", "1000", 27.780_698_043_3),
    ] {
        let args = [
            "-m",
            "delta-e-itp",
            "--color",
            color,
            "--peak-luminance",
            peak,
        ];
        let output = files.run(&reference, &distorted, &args);
        assert!(output.success, "{color}: {}", output.stderr);
        let score = output.json["delta-e-itp"].as_f64().unwrap();
        assert!((score - golden).abs() < 1e-9, "{color}: {score}");
    }
}

/// The files of the crate's own reference test, with the scores of the authors' code.
#[test]
fn pu21_scores_files_as_the_authors_code_does() {
    let files = Files::new("pu21");
    let read = |name| read(&Path::new("../../tests/fixtures/pu21").join(name));
    let linear = ["--color", "1/8", "--peak-luminance", "50000"];
    let mut args = vec!["-m", "pu21-psnr,pu21-ssim"];
    args.extend(linear);
    let output = files.run(&read("full_ref.ppm"), &read("full_dist.ppm"), &args);
    assert!(output.success, "{}", output.stderr);
    for (metric, golden) in [
        ("pu21-psnr", 6.168_144_354_944),
        ("pu21-ssim", 0.841_967_405_777),
    ] {
        let score = output.json[metric].as_f64().unwrap();
        assert!((score - golden).abs() < 1e-9, "{metric}: {score}");
    }
}

/// The files of the crate's own reference test, with the scores of the authors' code.
#[test]
fn cvvdp_scores_files_as_the_authors_code_does_on_each_display() {
    let files = Files::new("cvvdp");
    let [reference, distorted] = ["small_ref.ppm", "small_dist.ppm"]
        .map(|name| read(&Path::new("../../tests/fixtures/cvvdp").join(name)));
    let args = ["-m", "cvvdp"];
    let output = files.run(&reference, &distorted, &args);
    assert!(output.success, "{}", output.stderr);
    let score = output.json["cvvdp"].as_f64().unwrap();
    assert!((score - 9.889_903_265_011).abs() < 1e-9, "{score}");

    let phone = ["-m", "cvvdp", "--display", "standard_phone"];
    let output = files.run(&reference, &distorted, &phone);
    assert_ne!(output.json["cvvdp"].as_f64().unwrap(), score);

    // The default display is not for PQ.
    let pq = ["-m", "cvvdp", "--color", "bt2100-pq"];
    let output = files.run(&reference, &distorted, &pq);
    assert!(!output.success);
    let reason = output.json["cvvdp"]["error"].as_str().unwrap();
    assert!(reason.contains("display model"), "{reason}");
    let shown = [&pq[..], &["--display", "standard_hdr_pq"]].concat();
    assert!(files.run(&reference, &distorted, &shown).success);
}

#[test]
fn images_of_different_colors_are_not_compared() {
    let files = Files::new("mismatch");
    let (p3, srgb) = (shared("p3_ref.png"), colored(chunk(b"sRGB", &[0])));
    let output = files.run(&p3, &srgb, &["-m", "psnr"]);
    assert!(!output.success);
    assert_eq!(output.json, Value::Null);
    assert!(output.stderr.contains("different colors"));
    // The notes help to see where the difference comes from.
    let output = files.run(&p3, &colored(vec![]), &["-m", "psnr"]);
    assert!(output.stderr.contains("different colors"));
    assert!(output.stderr.contains("distorted declares no color"));

    let output = files.run(&p3, &srgb, &["-m", "psnr", "--color", "srgb"]);
    assert!(output.success);
    assert_eq!(output.json["psnr"], "Infinity");
    assert_eq!(output.stderr.lines().count(), 1, "{}", output.stderr);
    assert!(
        output.stderr.contains("reference declares"),
        "{}",
        output.stderr
    );
}

/// A `cHRM` chunk with these chromaticities times 100,000: white, red, green, blue.
fn chrm(values: [u32; 8]) -> Bytes {
    chunk(b"cHRM", values.map(u32::to_be_bytes).as_flattened())
}

fn gama(value: u32) -> Bytes {
    chunk(b"gAMA", &value.to_be_bytes())
}

/// Different ways to declare one color, in `gAMA` and `cHRM` or another chunk.
#[test]
fn gama_and_chrm_mean_the_same_color_as_other_declarations() {
    let files = Files::new("gama-chrm");
    let adobe = chrm([31270, 32900, 64000, 33000, 21000, 71000, 15000, 6000]);
    let p3 = chrm([31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000]);
    for (chunks, other) in [
        (
            [gama(45_471), adobe].concat(),
            iccp(&own("icc/AdobeCompat-v2.icc")),
        ),
        // Without `cHRM`, the primaries are those of sRGB: H.273 primaries 1 and an
        // exponent of 2.2.
        (gama(45_455), cicp([1, 4, 0, 1])),
        // Without `gAMA`, the transfer function is that of sRGB.
        (p3, cicp([12, 13, 0, 1])),
    ] {
        let output = files.run(&colored(chunks), &colored(other), &["-m", "psnr"]);
        assert!(output.success, "{}", output.stderr);
        assert_eq!(output.json["psnr"], "Infinity");
        assert_eq!(output.stderr, "");
    }
}

/// Three ways to declare Display P3 are the same color.
#[test]
fn declarations_of_one_color_agree() {
    let files = Files::new("agree");
    let icc = iccp(&own("icc/DisplayP3-v4.icc"));
    // Of several chunks, `cICP` counts the most and `gAMA` the least.
    let both = [
        &cicp([12, 13, 0, 1]),
        &iccp(&own("icc/AdobeCompat-v2.icc"))[..],
    ]
    .concat();
    let over_gama = [&chunk(b"gAMA", &100_000u32.to_be_bytes()), &icc[..]].concat();
    for (a, b) in [(&icc, cicp([12, 13, 0, 1])), (&both, over_gama)] {
        let output = files.run(&colored(a.clone()), &colored(b), &["-m", "psnr"]);
        assert!(output.success, "{}", output.stderr);
        assert_eq!(output.stderr, "");
    }
}

#[test]
fn unusable_colors_are_errors_unless_one_is_stated() {
    let files = Files::new("unusable");
    let mut damaged = iccp(&own("icc/DisplayP3-v4.icc"));
    // Not a zlib header. The checksum of the chunk has to match for it to be read.
    damaged = chunk(
        b"iCCP",
        &[&damaged[8..18], b"\0\0", &damaged[20..damaged.len() - 4]].concat(),
    );
    for (color, reason) in [
        (iccp(&own("icc/sGrey-v4.icc")), "for Gray samples"),
        (iccp(b"not a profile"), "cannot be read"),
        (damaged, "iCCP chunk is damaged"),
        (cicp([9, 16, 0, 0]), "limited-range"),
        (cicp([2, 2, 0, 1]), "primaries 2 cannot be used"),
        (chunk(b"gAMA", &[0; 4]), "gAMA chunk is damaged"),
        (chunk(b"cHRM", &[0; 32]), "cHRM chunk is invalid"),
    ] {
        let file = colored(color);
        let output = files.run(&file, &file, &["-m", "psnr"]);
        assert!(!output.success, "{reason}: {}", output.json);
        assert!(output.stderr.contains(reason), "{}", output.stderr);
        assert!(output.stderr.contains("--color"), "{}", output.stderr);

        let output = files.run(&file, &file, &["-m", "psnr", "--color", "srgb"]);
        assert!(output.success, "{}", output.stderr);
        assert!(output.stderr.contains(reason), "{}", output.stderr);
    }
}

/// A PNG file of 16x16 pixels whose 8-bit R, G, and B all are `value`.
fn flat(value: u8, color: &[u8]) -> Bytes {
    solid([value; 3], color)
}

/// A PNG file of 16x16 pixels of this color with 8 bits.
fn solid(rgb: [u8; 3], color: &[u8]) -> Bytes {
    let size = 16u32.to_be_bytes();
    let header = [&size[..], &size, &[8, 2, 0, 0, 0]].concat();
    let row = [&[0][..], &rgb.repeat(16)].concat();
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &chunk(b"IHDR", &header),
        color,
        &chunk(b"IDAT", &zlib(&row.repeat(16))),
        &chunk(b"IEND", &[]),
    ]
    .concat()
}

/// The profile with another curve: the parameters g, a, b, c, and d of the parametric curve of
/// type 3 (ICC.1:2022, 10.18).
fn with_curve(name: &str, parameters: [f64; 5]) -> Bytes {
    let mut icc = own(name);
    let curve = b"para\0\0\0\0\0\x03\0\0";
    let at = icc.windows(curve.len()).position(|w| w == curve).unwrap() + curve.len();
    let fixed = parameters.map(|v| ((v * 65_536.0).round() as i32).to_be_bytes());
    icc[at..at + 20].copy_from_slice(fixed.as_flattened());
    icc
}

/// By its own curve, the pair with that of BT.709 differs by 10.843. Decoded with a power
/// of 2.4, as `TransferFunction::Bt709` is, it would get the score of the other pair.
#[test]
fn the_bt709_curve_of_a_profile_is_not_scored_as_a_power_law() {
    let files = Files::new("bt709-curve");
    let args = ["-m", "delta-e-itp", "--peak-luminance", "100"];
    let run = |curve| {
        let color = iccp(&with_curve("icc/sRGB-v4.icc", curve));
        files.run(&flat(128, &color), &flat(140, &color), &args)
    };

    let power = run([2.4, 1.0, 0.0, 1.0, 0.0]);
    assert!(power.success, "{}", power.stderr);
    let score = power.json["delta-e-itp"].as_f64().unwrap();
    assert!((score - 13.479).abs() < 1e-3, "{score}");

    // The constants of BT.709 with more digits, as in ITU-R BT.2087.
    let (alpha, beta) = (1.099_296_826_809_442, 0.018_053_968_510_807);
    let offset = (alpha - 1.0) / alpha;
    let bt709 = run([1.0 / 0.45, 1.0 / alpha, offset, 1.0 / 4.5, 4.5 * beta]);
    assert!(bt709.success, "{}", bt709.stderr);
    let score = bt709.json["delta-e-itp"].as_f64().unwrap();
    assert!((score - 10.843).abs() < 1e-3, "{score}");
    let notes = bt709
        .stderr
        .matches("are converted to the primaries of BT.2020");
    assert_eq!(notes.count(), 2, "{}", bt709.stderr);
}

/// A profile that has to be converted, and what `--color` does with it.
#[test]
fn colors_that_no_metric_takes_are_converted_unless_one_is_stated() {
    let files = Files::new("converted");
    let prophoto = |value| flat(value, &iccp(&own("icc/ProPhoto-v4.icc")));
    let (reference, distorted) = (prophoto(128), prophoto(140));
    let output = files.run(&reference, &distorted, &["-m", "psnr"]);
    assert!(output.success, "{}", output.stderr);
    assert_eq!(output.stderr.lines().count(), 2, "{}", output.stderr);
    assert!(output.stderr.contains("are converted to the primaries"));
    // Gray in the curve of sRGB, for which `icc_reference.json` has the formulas.
    let srgb = |value: f64| {
        let light = (value / 255.0).powf(1.8);
        1.055 * light.powf(1.0 / 2.4) - 0.055
    };
    let expected = -20.0 * (srgb(140.0) - srgb(128.0)).log10();
    let score = output.json["psnr"].as_f64().unwrap();
    assert!((score - expected).abs() < 1e-2, "{score} {expected}");

    // The stored samples.
    let args = ["-m", "psnr", "--color", "prophoto-rgb"];
    let output = files.run(&reference, &distorted, &args);
    assert!(output.success, "{}", output.stderr);
    let expected = -20.0 * (12.0_f64 / 255.0).log10();
    let score = output.json["psnr"].as_f64().unwrap();
    assert!((score - expected).abs() < 1e-9, "{score} {expected}");
    let notes = output.stderr.matches("--color replaces the color");
    assert_eq!(notes.count(), 2, "{}", output.stderr);

    // Green, which BT.2020 does not have.
    let mut green = own("icc/ProPhoto-v4.icc");
    let red = green.windows(4).position(|w| w == b"rXYZ").unwrap();
    let other = green.windows(4).position(|w| w == b"gXYZ").unwrap();
    // `p3_ref.png` has a saturated red, which becomes that green.
    for i in 4..12 {
        green.swap(red + i, other + i);
    }
    let file = colored(iccp(&green));
    let output = files.run(&file, &file, &["-m", "psnr"]);
    assert!(!output.success, "{}", output.json);
    assert!(
        output.stderr.contains("BT.2020 cannot hold"),
        "{}",
        output.stderr
    );
    assert!(output.stderr.contains("--color"), "{}", output.stderr);
}

/// Rounded numbers in this profile make some of its own colors slightly negative in BT.2020.
#[test]
fn every_color_of_a_bt2020_profile_is_scored() {
    let files = Files::new("bt2020-profile");
    let profile = iccp(&own("icc/Rec2020-v4.icc"));
    for color in [[200, 0, 0], [0, 0, 200], [200, 200, 0], [200, 100, 0]] {
        let (reference, distorted) = (solid(color, &profile), solid([180; 3], &profile));
        let output = files.run(
            &reference,
            &distorted,
            &["-m", "psnr,ssimulacra2,butteraugli"],
        );
        assert!(output.success, "{color:?}: {}", output.stderr);
    }
}

/// The red of Display P3, with a curve for which there is no color, is negative in BT.2020.
#[test]
fn colors_just_outside_of_bt2020_are_scored_by_the_metrics_that_take_them() {
    let files = Files::new("just-outside");
    let profile = with_curve("icc/DisplayP3-v4.icc", [3.0, 1.0, 0.0, 1.0, 0.0]);
    let profile = iccp(&profile);
    let (reference, distorted) = (solid([255, 0, 0], &profile), solid([250, 0, 0], &profile));
    let scored = "psnr,ssim,dssim,ciede2000,delta-e-itp,pu21-psnr,pu21-ssim";
    let args = ["-m", scored, "--peak-luminance", "100"];
    let output = files.run(&reference, &distorted, &args);
    assert!(output.success, "{} {}", output.json, output.stderr);
    for metric in ["ssimulacra2", "butteraugli"] {
        let output = files.run(&reference, &distorted, &["-m", metric]);
        assert!(!output.success, "{metric}: {}", output.json);
        let reason = output.json[metric]["error"].as_str().unwrap();
        assert!(reason.contains("-0.01"), "{metric}: {reason}");
    }
}

/// The samples of both are converted to one color.
#[test]
fn files_with_different_profiles_that_are_converted_are_compared() {
    let files = Files::new("two-profiles");
    let file = |name| flat(128, &iccp(&own(name)));
    let (bt2020, prophoto) = (file("icc/Rec2020-v4.icc"), file("icc/ProPhoto-v4.icc"));
    let output = files.run(&bt2020, &prophoto, &["-m", "psnr"]);
    assert!(output.success, "{}", output.stderr);
    let notes = output
        .stderr
        .matches("are converted to the primaries of BT.2020");
    assert_eq!(notes.count(), 2, "{}", output.stderr);
    // The light of the same sample by the curve of each profile, in the curve of sRGB.
    let sample = 128.0_f64 / 255.0;
    let srgb = |light: f64| 1.055 * light.powf(1.0 / 2.4) - 0.055;
    let bt2020 = srgb(((sample + 0.0993) / 1.0993).powf(1.0 / 0.45));
    let expected = -20.0 * (bt2020 - srgb(sample.powf(1.8))).abs().log10();
    let score = output.json["psnr"].as_f64().unwrap();
    assert!((score - expected).abs() < 1e-2, "{score} {expected}");

    // Not with a color that is scored as it is stored.
    let srgb = flat(128, &chunk(b"sRGB", &[0]));
    let output = files.run(&file("icc/Rec2020-v4.icc"), &srgb, &["-m", "psnr"]);
    assert!(!output.success);
    assert!(
        output.stderr.contains("different colors"),
        "{}",
        output.stderr
    );
}

/// A JPEG segment.
fn segment(marker: u8, data: &[u8]) -> Bytes {
    let length = u16::try_from(data.len() + 2).unwrap();
    [&[0xFF, marker], &length.to_be_bytes()[..], data].concat()
}

/// The JPEG with `extra` after its start-of-image marker.
fn insert(jpeg: &[u8], extra: &[u8]) -> Bytes {
    [&jpeg[..2], extra, &jpeg[2..]].concat()
}

#[test]
fn gain_maps_are_noted() {
    let files = Files::new("gain-map");
    let jpeg = own("p3_ref.jpg");
    let xmp =
        b"http://ns.adobe.com/xap/1.0/\0<x xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"/>";
    let iso = b"urn:iso:std:iso:ts:21496:-1\0\0\0\0\0";
    // Apple describes the map in the metadata of an image that follows the main one.
    let apple = [&jpeg[..], b"<a>urn:com:apple:photo:2020:aux:hdrgainmap</a>"].concat();
    for with_map in [
        insert(&jpeg, &segment(0xE1, xmp)),
        insert(&jpeg, &segment(0xE2, iso)),
        apple,
        colored([cicp([12, 13, 0, 1]), chunk(b"gmAP", &[0; 4])].concat()),
    ] {
        let output = files.run(&with_map, &with_map, &["-m", "psnr"]);
        assert!(output.success, "{}", output.stderr);
        assert_eq!(output.stderr.matches("has an HDR gain map").count(), 2);
    }
    assert_eq!(files.run(&jpeg, &jpeg, &["-m", "psnr"]).stderr, "");
}

#[test]
fn cmyk_incomplete_profiles_and_stray_bytes_in_jpeg_files_are_refused() {
    let files = Files::new("jpeg");
    let jpeg = own("p3_ref.jpg");
    // The first of two parts, in a file whose own profile claims to be complete.
    let icc = jpeg
        .windows(12)
        .position(|w| w == b"ICC_PROFILE\0")
        .unwrap();
    let mut incomplete = jpeg.clone();
    incomplete[icc + 13] = 2;
    let output = files.run(&incomplete, &incomplete, &["-m", "psnr"]);
    assert!(
        output.stderr.contains("ICC profile is incomplete"),
        "{}",
        output.stderr
    );

    let cmyk = own("cmyk.jpg");
    let output = files.run(&cmyk, &cmyk, &["-m", "psnr"]);
    assert!(!output.success);
    assert!(output.stderr.contains("CMYK"), "{}", output.stderr);

    // After the first segment.
    let first = 4 + usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]));
    let stray = [&jpeg[..first], &[0, 0], &jpeg[first..]].concat();
    let output = files.run(&stray, &stray, &["-m", "psnr"]);
    assert!(!output.success);
    assert!(
        output.stderr.contains("expected a marker"),
        "{}",
        output.stderr
    );
}

/// The RGB samples of the two files are the same, and only one has alpha.
#[test]
fn an_image_without_alpha_is_opaque() {
    let files = Files::new("alpha");
    let (rgb, rgba) = (shared("odd_rect_ref.ppm"), shared("alpha_ref.png"));
    let output = files.run(&rgb, &rgba, &["-m", "psnr,ssimulacra2"]);
    assert!(output.success, "{}", output.stderr);
    assert_eq!(output.json["psnr"], "Infinity");
    assert!(output.json["ssimulacra2"].as_f64().unwrap() < 90.0);
}

#[test]
fn files_of_other_formats_are_refused() {
    let files = Files::new("formats");
    for bytes in [&b""[..], b"GIF89a", b"P8 1 1 255\n0"] {
        let output = files.run(bytes, bytes, &[]);
        assert!(!output.success);
        assert!(
            output
                .stderr
                .contains("not a PNG, JPEG, PNM, TIFF, EXR, AVIF, or JPEG XL file")
        );
    }
}

/// `make.py` had other programs write the samples of PNG files to these. The colors are
/// equal too, or there would be no score.
#[test]
#[cfg(any(feature = "tiff", feature = "exr", feature = "avif", feature = "jxl"))]
fn files_of_opt_in_formats_have_the_samples_of_the_png_files() {
    let files = Files::new("samples");
    let profile = iccp(&own("icc/DisplayP3-v4.icc"));
    let srgb = cicp([1, 13, 0, 1]);
    for side in ["ref", "dist"] {
        for (built, file, png) in [
            (
                cfg!(feature = "tiff"),
                format!("p3_{side}.tif"),
                recolor(&shared(&format!("p3_{side}.png")), &profile),
            ),
            (
                cfg!(feature = "tiff"),
                format!("p3_alpha_{side}.tif"),
                recolor(&shared(&format!("p3_alpha_{side}.png")), &profile),
            ),
            (
                cfg!(feature = "exr"),
                format!("linear_{side}.exr"),
                shared(&format!("linear_{side}.png")),
            ),
            (
                cfg!(feature = "avif"),
                format!("p3_{side}.avif"),
                recolor(&shared(&format!("p3_{side}.png")), &profile),
            ),
            (
                cfg!(feature = "avif"),
                format!("alpha_{side}.avif"),
                recolor(&shared(&format!("alpha_{side}.png")), &srgb),
            ),
            (
                cfg!(feature = "jxl"),
                format!("p3_{side}.jxl"),
                recolor(&shared(&format!("p3_{side}.png")), &profile),
            ),
            (
                cfg!(feature = "jxl"),
                format!("p3_alpha_{side}.jxl"),
                recolor(&shared(&format!("p3_alpha_{side}.png")), &profile),
            ),
            (
                cfg!(feature = "jxl"),
                format!("pq_{side}.jxl"),
                recolor(&shared(&format!("bt2020_{side}.png")), &cicp([9, 16, 0, 1])),
            ),
        ] {
            if !built {
                continue;
            }
            let output = files.run(&png, &own(&file), &["-m", "psnr"]);
            assert!(output.success, "{file}: {}", output.stderr);
            assert_eq!(output.json["psnr"], "Infinity", "{file}");
            assert_eq!(output.stderr, "", "{file}");
        }
    }
}

/// `make.py` had libavif and libjxl decode these files, whose compression has loss.
#[test]
#[cfg(any(feature = "avif", feature = "jxl"))]
fn lossy_files_have_the_samples_of_the_reference_decoders() {
    let files = Files::new("lossy");
    for (built, file, color, least) in [
        // libavif and libjxl may round otherwise: by 1 of 1023, and of 255.
        (cfg!(feature = "avif"), "lossy.avif", "bt2100-pq", 60.1),
        (cfg!(feature = "jxl"), "lossy.jxl", "srgb", 48.1),
        (cfg!(feature = "jxl"), "jpeg.jxl", "srgb", 48.1),
    ] {
        if !built {
            continue;
        }
        let decoded = own(&format!("{file}.ppm"));
        let output = files.run(&decoded, &own(file), &["-m", "psnr", "--color", color]);
        assert!(output.success, "{file}: {}", output.stderr);
        let psnr = &output.json["psnr"];
        assert!(
            psnr == "Infinity" || psnr.as_f64() > Some(least),
            "{file}: {psnr}"
        );
    }
}

/// The files have the samples of `p3_ref.png`, and say to turn them clockwise.
#[test]
#[cfg(any(feature = "avif", feature = "jxl"))]
fn images_are_turned_as_the_file_says() {
    let files = Files::new("turned");
    let turned = own("rotated.ppm");
    for (built, file) in [
        (cfg!(feature = "avif"), "rotated.avif"),
        (cfg!(feature = "jxl"), "rotated.jxl"),
    ] {
        if !built {
            continue;
        }
        let output = files.run(&turned, &own(file), &["-m", "psnr", "--color", "srgb"]);
        assert!(output.success, "{file}: {}", output.stderr);
        let psnr = &output.json["psnr"];
        assert!(
            psnr == "Infinity" || psnr.as_f64() > Some(35.0),
            "{file}: {psnr}"
        );
    }
}

#[test]
#[cfg(feature = "exr")]
fn exr_files_need_a_luminance_for_butteraugli_only() {
    let files = Files::new("exr-luminance");
    let [reference, distorted] = ["hdr_ref.exr", "hdr_dist.exr"].map(own);
    let score = |args: &[&str]| files.run(&reference, &distorted, args);

    let output = score(&["-m", "ssimulacra2,butteraugli"]);
    assert!(!output.success);
    assert!(output.json["ssimulacra2"].is_f64(), "{}", output.json);
    let reason = output.json["butteraugli"]["error"].as_str().unwrap();
    assert!(reason.contains("--peak-luminance"), "{reason}");
    let note = "reference says that a sample of 1 is 100 cd/m²; to use that, give \
                --peak-luminance 100";
    assert!(output.stderr.contains(note), "{}", output.stderr);
    // Without `--metric`, one refusal is no failure.
    assert!(score(&[]).success);

    let output = score(&["-m", "butteraugli", "--peak-luminance", "100"]);
    assert!(output.success, "{}", output.stderr);
    assert_eq!(output.stderr, "");
}

/// Saves the files of [`cases`] to the directory in `IQA_CLI_FILES`.
#[test]
#[ignore = "writes files for the reference tools"]
fn write_files() {
    let dir = PathBuf::from(std::env::var_os("IQA_CLI_FILES").expect("IQA_CLI_FILES is not set"));
    for case in cases() {
        for (side, bytes) in [("ref", case.reference), ("dist", case.distorted)] {
            let name = format!("{}_{side}.{}", case.label, case.extension);
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }
}
