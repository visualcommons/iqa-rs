# iqa

[![Crates.io](https://img.shields.io/crates/v/iqa.svg)](https://crates.io/crates/iqa)
[![Docs.rs](https://img.shields.io/docsrs/iqa)](https://docs.rs/iqa)
[![CI](https://github.com/visualcommons/iqa-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/visualcommons/iqa-rs/actions/workflows/ci.yml)
![License](https://img.shields.io/crates/l/iqa.svg)

`iqa` provides a single, ergonomic API over the patchwork of visual quality assessment metrics. It builds in the original C++ of some and implements the others in Rust, so you can compute PSNR, SSIMULACRA2, and friends without juggling a different type, color space, and pixel format for each one.

## Project status

The public API breaks only in a major release; [MIGRATION.md](MIGRATION.md) describes the move from 1.x to 2.0. Each metric is checked against its reference implementation, or against its defining formula where that is the reference, before it is marked stable; see [Metrics](#metrics) for the per-metric status.

Every supported metric is **full-reference and image-focused** — there is no
video quality assessment (temporal metrics, VMAF, and the like are out of
scope). CVVDP can also score video, but `iqa` has it for still images only. If you
need a metric that isn't here yet, a GitHub issue or PR is very welcome.

## Installation

```sh
cargo add iqa
```

This pulls in every metric except PSNR-HVS-M, whose license
[restricts commercial use](#license-of-psnr-hvs-m), and IW-SSIM, part of which
[has no license](#license-of-iw-ssim). Some (such as `ssimulacra2`)
compile vendored C/C++ and therefore need a C++ toolchain — but no system
libraries: `lcms2` is vendored and built from source by default. See
[Cargo features](#cargo-features) for the details. For a pure-Rust build with no
C/C++ toolchain at all, disable the defaults and take just the metrics you need:

```toml
[dependencies]
iqa = { version = "2", default-features = false, features = ["psnr"] }
```

## Quick start

`iqa` consumes a tightly packed, row-major sample buffer and deliberately
leaves image decoding to you (here, the [`image`](https://crates.io/crates/image)
crate):

```rust,no_run
use iqa::{ColorSpace, Image, ImageView, PsnrOptions, Rgb8, SsimOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Decode however you like, then hand iqa the raw samples.
    let reference = image::open("reference.png")?.to_rgb8();
    let distorted = image::open("distorted.jpg")?.to_rgb8();

    let (w, h) = reference.dimensions();
    let reference = Image::srgb8(w, h, reference.into_raw())?;
    let (w, h) = distorted.dimensions();
    let distorted = Image::srgb8(w, h, distorted.into_raw())?;

    // PSNR — pure Rust; infinite = identical, higher is better.
    let psnr = iqa::psnr(&reference, &distorted, PsnrOptions::default())?;
    println!("PSNR:        {psnr:.3} dB");

    // SSIM — pure Rust; 1.0 = identical.
    let ssim = iqa::ssim(&reference, &distorted, SsimOptions::default())?;
    println!("SSIM:        {ssim:.3}");

    // DSSIM — pure Rust; (1 - SSIM)/2, so 0.0 = identical and lower is better.
    let dssim = iqa::dssim(&reference, &distorted, iqa::DssimOptions::default())?;
    println!("DSSIM:       {dssim:.3}");

    // MS-SSIM — pure Rust; multi-scale SSIM, 1.0 = identical.
    let msssim = iqa::msssim(&reference, &distorted, iqa::MsssimOptions::default())?;
    println!("MS-SSIM:     {msssim:.3}");

    // CIEDE2000 — pure Rust; mean ΔE₀₀ color difference, 0.0 = identical, lower is better.
    let ciede2000 = iqa::ciede2000(&reference, &distorted, iqa::Ciede2000Options::default())?;
    println!("CIEDE2000:   {ciede2000:.3}");

    // ΔE ITP — pure Rust; mean color difference for HDR and SDR, 0.0 = identical, lower is
    // better. It compares light, so say how bright full scale is: here, 100 cd/m².
    let shown = ColorSpace::SRGB.with_peak_luminance(100.0)?;
    let delta_e_itp = iqa::delta_e_itp(
        ImageView::<Rgb8>::new(w, h, reference.samples(), shown)?,
        ImageView::<Rgb8>::new(w, h, distorted.samples(), shown)?,
        iqa::DeltaEItpOptions::default(),
    )?;
    println!("ΔE ITP:      {delta_e_itp:.3}");

    // PU21-PSNR and PU21-SSIM — pure Rust; PSNR and SSIM for HDR and SDR. They compare
    // light too, in an encoding in which equal steps look about equal.
    let pu21_ssim = iqa::pu21_ssim(
        ImageView::<Rgb8>::new(w, h, reference.samples(), shown)?,
        ImageView::<Rgb8>::new(w, h, distorted.samples(), shown)?,
        iqa::Pu21SsimOptions::default(),
    )?;
    println!("PU21-SSIM:   {pu21_ssim:.3}");

    // CVVDP — pure Rust; visible differences on a given display, for HDR and SDR.
    // 10 JOD = identical. Here, on a 30-inch 4K monitor in an office.
    let monitor = iqa::CvvdpOptions::new(iqa::CvvdpDisplay::STANDARD_4K);
    let cvvdp = iqa::cvvdp(&reference, &distorted, monitor)?;
    println!("CVVDP:       {cvvdp:.3} JOD");

    // SSIMULACRA2 — requires the `ssimulacra2` feature; 100 = identical.
    let ssimulacra2 = iqa::ssimulacra2(&reference, &distorted)?;
    println!("SSIMULACRA2: {ssimulacra2:.3}");

    // Butteraugli — requires the `butteraugli` feature; 0 = identical, lower is better.
    let butteraugli = iqa::butteraugli(&reference, &distorted, iqa::ButteraugliOptions::default())?;
    println!("Butteraugli: {butteraugli:.3}");

    Ok(())
}
```

See [`examples/compare.rs`](examples/compare.rs) for the full pipeline — run it
with `cargo run --release --example compare -- reference.png distorted.jpg`.

### Describing an image

Both inputs must share one pixel format, so a mismatch in channels or sample type
is a compile error rather than a meaningless score. Everything else an image
declares is compared at run time, and a difference is a typed error:

- **Pixel format:** gray, gray+alpha, RGB, or RGBA, each as `u8`, `u16`, or `f32`.
  Alpha is straight: color samples must not be multiplied by it.
- **Bit depth:** `u16` samples may declare 8, 10, 12, or 16 significant bits.
- **Color:** primaries, transfer function, and, where known, peak luminance. You
  state it; `iqa` never guesses. `Image::srgb8` and the other named constructors
  mean sRGB. Only full-range signals are accepted.

```rust
use iqa::{BitDepth, ColorSpace, ImageView, Rgb16};

/// Describes a 10-bit HDR frame. It borrows the samples instead of copying them.
fn frame(width: u32, height: u32, samples: &[u16]) -> iqa::Result<ImageView<'_, Rgb16>> {
    ImageView::new(width, height, samples, ColorSpace::BT2100_PQ)?.with_bit_depth(BitDepth::Ten)
}
```

Floating-point color may leave the range 0 to 1, but SSIMULACRA2 and Butteraugli
refuse samples that are negative or stand for too much light, because their
single-precision arithmetic can turn one into a wrong score for the whole image. The
limit is 65,504 for sRGB, 1 for PQ and HLG, and otherwise the sample that decodes to
65,504 times full scale, for example 107 in Display P3.

A metric scores only what its source defines and returns
`Error::UnsupportedColor` for the rest:

| Metric                              | Accepts                                       | Refuses                                          | Source |
| ----------------------------------- | --------------------------------------------- | ------------------------------------------------ | ------ |
| PSNR, SSIM, DSSIM, MS-SSIM, IW-SSIM | Any color                                     | `Luma709` mode on primaries other than BT.709    | [PSNR](tests/psnr.rs), [SSIM](https://doi.org/10.1109/TIP.2003.819861) |
| PSNR-HVS-M                          | SDR, gamma-encoded; scaled to 0 to 255        | PQ, HLG, linear; `Luma709` as above              | [`psnrhvsm.m`](https://web.archive.org/web/20240719160746/https://ponomarenko.info/psnrhvsm.m) |
| CIEDE2000                           | SDR in any primaries, adapted to D65          | PQ, HLG                                          | [Sharma et al.](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/) |
| ΔE ITP                              | PQ, and SDR and HLG of known luminance        | SDR and HLG without a known peak luminance       | [BT.2124](https://www.itu.int/rec/R-REC-BT.2124) |
| PU21-PSNR, PU21-SSIM                | PQ, and SDR and HLG of known luminance        | SDR and HLG without a known peak luminance       | [`pu21_encoder.m`](https://github.com/gfxdisp/pu21/blob/78340c0c4c20908c6bdcf0931dfde763c53a24ad/matlab/pu21_encoder.m) |
| CVVDP                               | The color of the display model you give       | Any other; linear without a known peak luminance | [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP/tree/4883a8b2a251f1a82c5a7e1d5878e5dc239ec4c8) |
| SSIMULACRA2                         | SDR in any primaries libjxl converts          | PQ, HLG                                          | [`ssimulacra2.cc`](https://github.com/cloudinary/ssimulacra2/blob/81feacf6a5b0bbd7ec11b4a881a4615033ab0b10/src/ssimulacra2.cc) |
| Butteraugli                         | SDR in any primaries libjxl converts, PQ, HLG | HLG without a known peak luminance               | [`butteraugli_main.cc`](https://github.com/libjxl/libjxl/blob/v0.8.2/tools/butteraugli_main.cc) |

[`tests/properties.rs`](tests/properties.rs) checks for every metric that it scores or
refuses SDR, PQ, HLG, and linear colors as the table says. The documentation of each metric
says how its limits follow from the source.

- PSNR and the SSIM family score samples as they are encoded, against the full
  scale of the declared bit depth. **On PQ or HLG they compare code values and are
  not perceptual HDR scores.** Use PU21-PSNR, PU21-SSIM, or CVVDP for HDR.
- By default they average over R, G, and B. The `Luma` mode weighs the channels for
  the declared primaries, and `Luma709` always as BT.709 does.
- PSNR-HVS-M ignores partial 8x8 blocks at the right and bottom edges, as its
  reference does.
- libjxl converts nearly every set of primaries. ACES AP0 is an exception, and so is
  a gamma below 1.
- Butteraugli needs to know how bright full scale is. It takes the peak luminance the
  images state, which PQ fixes at 10,000 cd/m², or
  `ButteraugliOptions::intensity_target`, and assumes 80 cd/m² for SDR if neither is
  given. If both are, they must be equal.
- ΔE ITP compares the light a display shows, so the images must state their peak
  luminance, except PQ, which fixes it. HLG is decoded for a display of that peak with a
  black level of zero, and `Bt709` with the display curve of BT.1886. PQ and HLG samples
  must be from 0 to 1, and no pixel may have negative light or more than 10,000 cd/m².
- PU21-PSNR and PU21-SSIM decode samples to light in the same way. Light outside 0.005 to
  10,000 cd/m² counts as the nearest end of that range, as in the authors' code, so
  differences beyond it do not affect the score. PU21-PSNR covers R, G, and B in the
  primaries of the images, or luminance with `Pu21PsnrMode::Luminance`. PU21-SSIM covers
  luminance.
- CVVDP needs a display and how it is viewed. `CvvdpDisplay` has the 26 displays of the
  original, such as `STANDARD_4K` and `STANDARD_HDR_PQ`, and describes others by color,
  peak luminance, contrast, ambient light, and pixels per degree. Images that state a peak
  luminance must state that of the display, except linear ones, whose samples it scales.
  Only still images are scored. The metric compares contrast, so a change of the overall
  brightness that keeps the contrast hardly counts.
- SSIMULACRA2 and Butteraugli blend images with alpha on a dark and on a bright
  background, as their reference tools do. The other metrics ignore alpha.

The documentation of each metric states the value range, encoding, color, and
viewing conditions it assumes, with the source.

## Command-line interface

The companion [`iqa-cli`](https://crates.io/crates/iqa-cli) crate is a thin
front-end: it decodes two PNG, JPEG, PNM, TIFF, OpenEXR, AVIF, or JPEG XL files, computes
the requested metrics, and prints them as a JSON object keyed by metric name. It is versioned and
released in lockstep with `iqa`.

```sh
cargo install iqa-cli
iqa-cli -r ref.png -d out.png -m ssimulacra2,psnr,ssim,butteraugli --decimals 3
# -> {"butteraugli":0.83,"psnr":38.114,"ssim":0.992,"ssimulacra2":87.421}
```

To run it without building it, see [Prebuilt binaries](#prebuilt-binaries).

The metrics are `psnr`, `ssim`, `dssim`, `ms-ssim`, `ciede2000`,
`delta-e-itp`, `pu21-psnr`, `pu21-ssim`, `cvvdp`, `ssimulacra2`, and `butteraugli`. With no `--metric`, every available metric is
computed; `--list-metrics` prints them and each metric's direction.

TIFF, EXR, AVIF, and JPEG XL files need a decoder that is not built by default. Ask for the ones you want;
a file of a format that was left out gives an error that names its feature.

```sh
cargo install iqa-cli --features tiff,exr,avif,jxl
```

`psnr-hvs-m` is available only if `iqa-cli` is installed with `--features psnr-hvs-m`,
because its license [restricts commercial use](#license-of-psnr-hvs-m). Naming it in
`--metric` otherwise gives an error that says so. The same holds for `iw-ssim`, because
part of the original [has no license](#license-of-iw-ssim).

| In place of a number      | Meaning                                                             |
| ------------------------- | ------------------------------------------------------------------- |
| `"Infinity"`              | The score is infinite, such as the PSNR of two identical images     |
| `null`                    | The score is undefined                                              |
| `{"error": "the reason"}` | The metric cannot be computed. The others still are                 |

The exit status is non-zero if a metric named with `--metric` has an error, or if all
metrics do. Remarks go to standard error, so standard output is always one line of
JSON, or empty if nothing could be scored.

| Flag                      | Short | Meaning                                                           |
| ------------------------- | ----- | ----------------------------------------------------------------- |
| `--reference <PATH>`      | `-r`  | Reference (original) image                                        |
| `--distorted <PATH>`      | `-d`  | Distorted image to compare against the reference                  |
| `--metric <LIST>`         | `-m`  | Comma-separated metrics to compute; defaults to all               |
| `--format <FORMAT>`       | `-f`  | Output format; only `json` is supported                           |
| `--list-metrics`          | `-l`  | List the available metrics and their direction                    |
| `--decimals <N>`          |       | Round finite scores to at most `N` decimals; unrounded by default |
| `--interpret`             |       | Add the published description of each score, see below            |
| `--color <COLOR>`         |       | Color of both images, replacing what the files declare            |
| `--peak-luminance <NITS>` |       | Luminance of a full-scale sample, in cd/m²                        |
| `--display <NAME>`        |       | Display for `cvvdp`; defaults to `standard_4k`                    |
| `--help`                  | `-h`  | Print help                                                        |
| `--version`               | `-V`  | Print version                                                     |

### Prebuilt binaries

Every `iqa-cli` release after 1.2.1 has an archive for each of these platforms on the
[releases page](https://github.com/visualcommons/iqa-rs/releases), under the release named
`iqa-cli-v` and the version:

| Archive ends in                    | Runs on                                                                                          |
| ---------------------------------- | ------------------------------------------------------------------------------------------------ |
| `x86_64-unknown-linux-gnu.tar.gz`  | Linux on x86-64 with glibc 2.28 or later, such as Debian 10, Ubuntu 20.04, RHEL 8, and later ones |
| `aarch64-unknown-linux-gnu.tar.gz` | Linux on 64-bit ARM, with the same glibc                                                         |
| `x86_64-apple-darwin.tar.gz`       | macOS 11 or later on Intel                                                                       |
| `aarch64-apple-darwin.tar.gz`      | macOS 11 or later on Apple silicon                                                               |
| `x86_64-pc-windows-msvc.zip`       | Windows 10 or later on x86-64                                                                    |

The Linux binaries also need `libstdc++`, which minimal container images may lack (`libstdc++6`
on Debian and Ubuntu). The others need nothing that the system does not have.

They read every file format above, including TIFF, EXR, AVIF, and JPEG XL. They do not compute
PSNR-HVS-M, because its license [restricts commercial use](#license-of-psnr-hvs-m). Each archive
also has the licenses of the code in the binary: `THIRD-PARTY-NOTICES.md`, `third_party/`, and
`licenses/`.

To download, check, and unpack one, with the version and platform you need:

```sh
name=iqa-cli-v2.0.0-x86_64-unknown-linux-gnu
url=https://github.com/visualcommons/iqa-rs/releases/download/iqa-cli-v2.0.0
curl -LO "$url/$name.tar.gz" -LO "$url/SHA256SUMS"
sha256sum --check --ignore-missing SHA256SUMS    # on macOS: shasum -a 256 instead of sha256sum
tar -xzf "$name.tar.gz"
"$name/iqa-cli" --version
```

On Windows, compare the output of `Get-FileHash` with the line in `SHA256SUMS`. The macOS binaries
are not notarized, so macOS blocks one that a browser downloaded until you run
`xattr -d com.apple.quarantine iqa-cli`.

With the [GitHub CLI](https://cli.github.com) you can also check that an archive was built from
this repository by its release workflow:

```sh
gh attestation verify "$name.tar.gz" --repo visualcommons/iqa-rs
```

The attestation names the commit that the archive was built from. That can be the merge commit of
the release PR while the release tag points to the last commit of the PR; both have the same files.

### What the scores mean

`--interpret` prints each score as an object that also has the description its source
gives it. `iqa-cli --list-metrics --interpret` lists all of them.

```sh
iqa-cli -r ref.png -d out.png -m ssimulacra2,psnr --decimals 1 --interpret
# -> {"psnr":{"interpretation":"no published interpretation","score":38.1},"ssimulacra2":{"interpretation":"between excellent quality (85) and visually lossless (90)","score":87.4}}
```

Only descriptions that a metric's authors or a standard have published are shown:

| Metric        | Score    | Published description                                                                 |
| ------------- | -------- | ------------------------------------------------------------------------------------- |
| `psnr-hvs-m`  | infinite | visually indistinguishable                                                            |
| `cvvdp`       | below 0  | very strong distortion: as between two unrelated images                               |
| `cvvdp`       | 10       | no difference                                                                         |
| `ssimulacra2` | below 0  | extremely low quality: very strong distortion                                         |
| `ssimulacra2` | 10       | very low quality: very obvious and annoying artifacts                                 |
| `ssimulacra2` | 30       | low quality: obvious and annoying artifacts                                           |
| `ssimulacra2` | 50       | medium quality: slightly annoying artifacts                                           |
| `ssimulacra2` | 70       | high quality: artifacts are perceptible, but not annoying                             |
| `ssimulacra2` | 80       | very high quality: an average observer notices no distortion side by side at 1:1      |
| `ssimulacra2` | 85       | excellent quality: an average observer notices no distortion in place at 1:1          |
| `ssimulacra2` | 90       | visually lossless: an average observer notices no distortion in a flicker test at 1:1 |
| `ssimulacra2` | 100      | mathematically lossless                                                               |

Sources: [`psnr-hvs-m`](https://web.archive.org/web/20240719160746/https://ponomarenko.info/psnrhvsm.m),
[`cvvdp`](https://github.com/gfxdisp/ColorVideoVDP/blob/4883a8b2a251f1a82c5a7e1d5878e5dc239ec4c8/README.md),
and [`ssimulacra2`](https://github.com/cloudinary/ssimulacra2/blob/81feacf6a5b0bbd7ec11b4a881a4615033ab0b10/README.md#usage).

- SSIMULACRA2's authors describe single scores, not ranges. A score between two of them
  is given as that, such as "between high quality (70) and very high quality (80)".
  Their tests at 1:1 are from a normal viewing distance.
- PSNR-HVS-M's authors describe only the score of images whose differences are all
  masked, 100000 in their program and infinite here. For any other score the
  interpretation is "not described by the source".
- CVVDP's authors describe the ends of its scale. In between, they say what a difference
  of two scores means: if one image scores 1 JOD more than another version of it, 75% of
  viewers would choose it, and 91% if it scores 2 more.
- `--decimals` does not affect the description: 69.96 is below 70 even if it prints as 70.
- An undefined score has `null` for both, and a metric with an error only has the `error`.

The other metrics have "no published interpretation":

| Metric        | Why no description is shown                                                      |
| ------------- | -------------------------------------------------------------------------------- |
| `psnr`        | no standard that gives any was found                                             |
| `ssim`        | the authors' paper and page give none                                            |
| `dssim`       | it is derived from SSIM, whose authors give none                                 |
| `ms-ssim`     | the authors' paper gives none                                                    |
| `iw-ssim`     | the authors' paper and page give none                                            |
| `ciede2000`   | none was found, but the text of the standard, ISO/CIE 11664-6, was not available |
| `delta-e-itp` | BT.2124 describes the difference of two colors, and this is the mean of many     |
| `pu21-psnr`   | the authors' paper and code give none                                            |
| `pu21-ssim`   | the authors' paper and code give none                                            |
| `butteraugli` | libjxl's thresholds are for the maximum norm, and this is a mean of three norms  |

[BT.2124](https://www.itu.int/rec/R-REC-BT.2124) scales the ΔE ITP of two colors so "that a
value of 1 indicates the potential of a just noticeable colour difference". `iqa-cli` prints
the mean over all pixels, which can be below 1 although part of the image differs visibly.

[libjxl](https://github.com/libjxl/libjxl/blob/v0.8.2/lib/jxl/butteraugli/butteraugli.h#L72-L77)
names a threshold below which two images look the same, and one above which a difference
can be seen. They are for the largest local difference, which `iqa-cli` does not print.

### What the files declare

Samples are scored as they are stored, with their bit depth, alpha, and gray or RGB
layout. Where the two files differ in these, both take on what holds either without
loss: gray becomes RGB, a missing alpha channel is opaque, and 8 bits become 16. Other
pairs of depths are compared in floating point. For SSIMULACRA2 and Butteraugli, files of
different depths are each scaled to floating point as the reference tools do it.

| File | Samples                                             | Color, the first that is present               |
| ---- | --------------------------------------------------- | ---------------------------------------------- |
| PNG  | 8 or 16 bits; fewer and palettes become 8           | `cICP`, `iCCP`, `sRGB`, then `gAMA` and `cHRM` |
| JPEG | 8 bits, gray or color; CMYK is refused              | ICC profile                                    |
| PNM  | 8, 10, 12, or 16 bits; others are scaled to 8 or 16 | None                                           |
| TIFF | 8 or 16 bits; bilevel and palettes become 8         | ICC profile, then the primaries and white tags |
| EXR  | Half or full float, linear light                    | `chromaticities`, or else those of BT.709      |
| AVIF | 8, 10, or 12 bits, gray or color                    | ICC profile, `nclx`, then the AV1 data         |
| JXL  | Integers of up to 16 bits, gray or color            | The color encoding or ICC profile it has       |

- **A file that declares no color is treated as sRGB**, and a note says so. EXR files are
  the exception, as the table says.
- An ICC profile is used if it has a `cicp` tag, or a matrix and one curve that is
  sRGB, BT.709, linear, or a power law. Chromaticities that equal a standard set up to
  rounding become that set.
- Any other profile, such as one based on tables, is an error, and so are code points
  `iqa` does not have and damaged color data. State the color with `--color` then.
- Two files that declare different colors are not compared. Convert one, or state the
  color of both with `--color`.
- Images are turned as their file says. For JPEG, PNG, and TIFF files, where that is an
  orientation tag, a note says so: other tools may ignore the tag.
- An HDR gain map is not applied. A note says that only the base image is scored.
- `--color` takes `srgb`, `display-p3`, `adobe-rgb`, `prophoto-rgb`, `bt709`, `bt2020`,
  `bt2100-pq`, `bt2100-hlg`, or two ITU-T H.273 code points for primaries and transfer
  function, such as `9/16`.
- `delta-e-itp`, `pu21-psnr`, and `pu21-ssim` need `--peak-luminance` for everything but PQ.
- `cvvdp` takes the images to be shown on the display that `--display` names, by the names
  of [`display_models.json`](https://github.com/gfxdisp/ColorVideoVDP/blob/4883a8b2a251f1a82c5a7e1d5878e5dc239ec4c8/pycvvdp/vvdp_data/display_models.json).
  The display must fit the color of the files: `standard_4k`, the default, is for sRGB,
  `standard_hdr_pq` for `bt2100-pq`, and `standard_hdr_hlg` for `bt2100-hlg`. There is none
  for other SDR colors, such as Display P3; the library can describe one. `cvvdp` gives an
  error if `--peak-luminance` is not the peak of the display, unless the images are linear.
- Butteraugli needs `--peak-luminance` for HLG. For SDR it is the brightness of the
  display, 80 if it is not given.
- An EXR file does not fix how bright a sample of 1 is. State it with `--peak-luminance`;
  Butteraugli, `delta-e-itp`, `pu21-psnr`, `pu21-ssim`, and `cvvdp`, on a display for linear
  light such as `standard_hdr_linear`, give an error without it. If the file has `whiteLuminance`, a note shows
  the value, but it is not used by itself.
- The image of an EXR file is its display window. Pixels without samples are black, and
  transparent if there is alpha. Color is divided by alpha, by which EXR files multiply
  it; light in a fully transparent pixel is an error.
- TIFF color that is marked as multiplied by alpha (`ExtraSamples` 1) is divided by it.
  Color greater than alpha, such as any light in a fully transparent pixel, is an error.
- An RGB TIFF file with a fourth sample that is not marked as alpha is refused, as that
  may be anything, such as infrared or a mask.
- Of a TIFF file with several pages or an EXR file with several parts, only the first is
  scored, and a note says so.
- TIFF files with floating-point samples, CMYK, or JPEG compression are refused, and so
  are EXR files with deep data, subsampled channels, or HTJ2K compression.
- Animated AVIF and JPEG XL files are refused, and so are still JPEG XL files that consist of
  several frames, such as layers. That includes some files that hold a single image: encoders
  may store repeated shapes, such as letters, or a smaller version as a frame of its own, and
  the decoder does not tell these from layers. Decode such files to PNG first.
- AVIF files that use a part of AV1 or HEIF that the decoder lacks, such as film grain, YCgCo
  color, or overlays, are refused, and so are JPEG XL files with floating-point samples, more
  than 16 bits, CMYK, or color multiplied by alpha.
- A lossy JPEG XL file whose color is an ICC profile that has no JPEG XL encoding is refused,
  as the decoder would convert it to sRGB.
- AVIF color that is marked as multiplied by alpha is divided by it. Color greater than
  alpha, which lossy compression causes, is clipped, and a note says so.
- AVIF and JPEG XL images are turned, mirrored, and cropped as the file says.
- Lossy AVIF and JPEG XL files decode to samples that can differ slightly from those of
  libavif and libjxl: mostly by 1, and in 8-bit AVIF files with subsampled color by up to 3.
  If the width of such an AVIF image is odd, its last column can differ far more, by 65 of 255
  in noise. AVIF does not say how to enlarge the color: libavif repeats the last sample there
  if it uses libyuv, and `iqa-cli` interpolates as elsewhere. Lossy JPEG XL files with PQ
  differ the most in a dark channel of a saturated color, by 259 of 65,535 in
  one test file.
- JPEG decoders may round samples and smooth subsampled color differently. Scores of
  JPEG files can therefore differ from those of tools that use another decoder. Decode
  to PNG first where that matters.

The sizes of images are limited only by memory, except that an AVIF image can have up to
2^28 pixels and 32,768 per side, and a JPEG XL image up to 2^28 samples. Each format is a
Cargo feature: `png`, `jpeg`, and `pnm` are on by default, `tiff`, `exr`, `avif`, and `jxl`
are not.

## Metrics

### Which metric to use

No metric is best everywhere, and none replaces looking at the images. The numbers are Spearman
rank correlations with human ratings (SRCC, 1 is perfect), without their sign. **Compare
numbers only within one study**: they depend on the images, the distortions, and the quality range.

| Metric       | Use it for                                                    | Do not use it for                                                                      | Evidence |
| ------------ | ------------------------------------------------------------- | -------------------------------------------------------------------------------------- | -------- |
| SSIMULACRA2  | Comparing lossy encoders and settings on SDR images           | HDR, which `iqa` refuses; ranking learned codecs on its own                            | 0.890 [A]\*, 0.913 [B]\*; 0.841 on JPEG AI alone [B]\* |
| Butteraugli  | Tuning at high quality; HDR compression                       | Strong or mixed distortions                                                            | 0.897 [B], 0.886 in HDR [C]; 0.543 on KADID-10k [A] |
| CVVDP        | Images seen on a known display at a known distance, SDR or HDR | A score without its display, which means nothing                                      | 0.961 [B], 0.861 [D]\*; 0.753 in HDR [C] |
| IW-SSIM      | The SSIM family's closest match to ratings in [B] and [D]     | Errors in color only, if scored on luma                                                | 0.951 [B], 0.850 [D] |
| MS-SSIM      | Comparing with published results                              | The same                                                                               | 0.941 [B], 0.795 [D], 0.778 [A] |
| SSIM         | Comparing with published results                              | The same; images much larger than the scale it was made for, as it does not downsample | 0.905 [B], 0.787 [A], 0.613 [D] |
| DSSIM        | Tools that need a distance, `(1 - SSIM) / 2`                  | Comparing with the `dssim` program, which is another metric†                           | That of SSIM: it ranks images the same |
| PSNR         | The size of the error; checking that a codec works            | Quality across different kinds of distortion                                           | 0.816 [B], 0.676 [D], 0.658 [A] |
| PSNR-HVS-M   | Reproducing research that used it                             | Commercial products without permission; comparing with PSNR-HVS                        | 0.625 on TID2013, below PSNR's 0.640 [E]\* |
| CIEDE2000    | Errors of a color conversion in SDR                           | Overall quality; errors in a small area, which the mean hides                          | 0.424 [D] |
| ΔE ITP       | Errors of a color conversion in HDR and SDR                   | The same                                                                               | 0.481 [D] |
| PU21-PSNR    | The size of the error in HDR, at a known luminance            | Overall quality                                                                        | 0.621 in HDR [C]‖ |
| PU21-SSIM    | SSIM in HDR, at a known luminance                             | Overall quality                                                                        | 0.676 in HDR [C]‖ |

\* An author of the metric is an author of the study. ‖ The study calls them PU2-PSNR and PU2-SSIM
and does not describe them further, so they may differ from what `iqa` computes.

- [A] [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2): the validation set of CID22,
  compressed SDR images, except where KADID-10k is named.
- [B] [Jenadeleh et al. 2025](https://arxiv.org/abs/2504.06301): 300 SDR images of high quality,
  from 5 sources and 6 codecs.
- [C] [The AIC-HDR2025 study](https://arxiv.org/abs/2506.12505): 100 compressed HDR images from 5
  sources.
- [D] [The benchmark of ColorVideoVDP](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/benchmark/):
  the test part of KADID-10k, SDR images with 25 kinds of distortion.
- [E] [TID2013](https://www.ponomarenko.info/tid2013.htm): SDR images with 24 kinds of distortion.

The studies ran the authors' own programs or other implementations, not `iqa`. SSIM and its
relatives were mostly run on luma, but **`iqa` averages R, G, and B by default**, so take the `Luma`
mode for scores that this evidence covers. The results of PSNR also differ between luma and RGB.

[libvmaf](https://github.com/Netflix/vmaf) has its own versions of PSNR, SSIM, MS-SSIM, PSNR-HVS,
and CIEDE2000. `iqa` has not been compared with them, so do not mix the scores of the two, for
example in a report that follows the AV1 or AV2 test conditions.

### Implementations

The table below lists the thirteen metrics that `iqa` has, and LPIPS, which it does not have.

The `Implementation` column points at the implementation `iqa` is built on. We prefer porting or binding the upstream source implementation over reusing a Rust-specific reimplementation: cross-compilation is a requirement, but portability beyond that is not, so staying close to the reference keeps results faithful.

| IQA         | Implementation                                                                      | Status            |
| ----------- | ----------------------------------------------------------------------------------- | ----------------- |
| SSIMULACRA2 | [cloudinary/ssimulacra2](https://github.com/cloudinary/ssimulacra2)                 | Stable and tested |
| Butteraugli | [libjxl](https://github.com/libjxl/libjxl)                                          | Stable and tested |
| DSSIM       | Native implementation†                                                              | Stable and tested |
| PSNR        | Native implementation                                                               | Stable and tested |
| PSNR-HVS-M  | [Ponomarenko `psnrhvsm.m`](https://www.ponomarenko.info/psnrhvsm.htm)               | Stable and tested |
| SSIM        | Native implementation                                                               | Stable and tested |
| MS-SSIM     | [Wang et al. `msssim.m`](https://ece.uwaterloo.ca/~z70wang/research/ssim/)          | Stable and tested |
| IW-SSIM     | [Wang & Li `iwssim.m`](https://ece.uwaterloo.ca/~z70wang/research/iwssim/)          | Stable and tested |
| CIEDE2000   | Native implementation                                                               | Stable and tested |
| ΔE ITP      | Native implementation of ITU-R BT.2124-0                                            | Stable and tested |
| PU21-PSNR   | [Mantiuk & Azimi `pu21_metric.m`](https://github.com/gfxdisp/pu21)                  | Stable and tested |
| PU21-SSIM   | [Mantiuk & Azimi `pu21_metric.m`](https://github.com/gfxdisp/pu21)‡                 | Stable and tested |
| CVVDP       | Native, still images only, after [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) | Stable and tested |
| LPIPS       | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | Not planned*      |

*: LPIPS compares images with a trained neural network. Its
[reference](https://github.com/richzhang/PerceptualSimilarity) needs PyTorch. A network and its
weights are a much larger dependency than any metric here.

†: DSSIM is implemented as the classic structural-dissimilarity transform
`(1 - SSIM) / 2` over the native SSIM (Wang et al. 2004). This is intentionally
**not** [kornelski/dssim](https://github.com/kornelski/dssim)'s multi-scale
L\*a\*b\* metric: that implementation is available under the AGPL or a commercial
license and defined only by its source, so it cannot be reproduced under this crate's permissive
(MIT OR Apache-2.0) license. No numeric parity with it is implied.

‡: `pu21_metric.m` calls the `ssim` function of MATLAB, which was not available. It was run
with the code of SSIM's authors in its place, see [below](#pu21).

**Status legend:**

- **Planned** — selected for implementation, not yet started.
- **Not validated** — implemented, but its reference could not be run, so no score
  has been compared with it. No metric is in this state.
- **Stable and tested** — implemented and compared with its reference: the authors'
  or the vendored code for SSIMULACRA2, Butteraugli, SSIM, MS-SSIM, IW-SSIM,
  PSNR-HVS-M, PU21-PSNR and PU21-SSIM‡, and CVVDP; the published data set and `colour-science` for CIEDE2000; the worked
  example of the recommendation and `colour-science` for ΔE ITP; the
  defining formula for PSNR and DSSIM, which have no reference program.

How closely each metric is held to its reference, as the tests enforce it:

| IQA         | Largest difference the tests allow | Compared with                                   | Fixtures                       |
| ----------- | ---------------------------------- | ----------------------------------------------- | ------------------------------ |
| SSIMULACRA2 | 0.000001§; 0.0001 on 64-bit ARM    | `ssimulacra2` 2.1, built from the vendored code | 8 and 16-bit, odd sizes        |
| SSIMULACRA2 | 0.000001§; 0.002 on 64-bit ARM     | the same                                        | Other color spaces, alpha      |
| Butteraugli | 0.000002§                          | libjxl v0.8.2 `butteraugli_main`                | 8 and 16-bit, odd sizes        |
| Butteraugli | 0.00003§                           | the same, built with lcms2                      | Other color spaces, HDR, alpha |
| DSSIM       | none, bit for bit                  | `(1 - SSIM) / 2` of `iqa::ssim`                 | 8 and 16-bit                   |
| PSNR        | 0.000000001 dB                     | `10·log10(MAX²/MSE)`                            | 8 to 16-bit, float             |
| PSNR-HVS-M  | 0.0000000001 dB                    | `psnrhvsm.m`                                    | 8 and 16-bit, odd sizes        |
| SSIM        | 0.0000000001                       | `ssim_index.m`                                  | 8 and 16-bit, odd sizes        |
| MS-SSIM     | 0.0000000001                       | `msssim.m`                                      | 8 and 16-bit, odd sizes        |
| IW-SSIM     | 0.0000000001                       | `iwssim.m`                                      | 8 and 16-bit, odd sizes        |
| CIEDE2000   | 0.0000000001                       | `colour-science` 0.4.7, given our sRGB matrix   | 8 and 16-bit, odd sizes        |
| CIEDE2000   | 0.0006                             | `colour-science` 0.4.7, as it ships             | 8 and 16-bit, odd sizes        |
| ΔE ITP      | 0.000000001                        | `colour-science` 0.4.7                          | 8 to 16-bit, float, HDR, SDR   |
| PU21-PSNR   | 0.000000001 dB                     | `pu21_metric.m`                                 | 8 to 16-bit, float, HDR, SDR   |
| PU21-SSIM   | 0.000000001                        | `pu21_metric.m`, with a stand-in for `ssim`‡    | 8 to 16-bit, float, HDR, SDR   |
| CVVDP       | 0.000000001 JOD                    | ColorVideoVDP 0.5.8, in double precision        | 8 to 16-bit, float, HDR, SDR   |
| CVVDP       | 0.000002 JOD; 0.00003 for PQ       | the same, in single precision as published      | the same                       |

§ On CPUs with fused multiply-add: 64-bit ARM, and x86-64 with AVX2. The reference
values come from x86-64. On ARM, compilers fuse more of the operations, which changes the
rounding. Without fused multiply-add it differs more, and the tests allow
0.02 for SSIMULACRA2, and 0.00005 and 0.0001 for Butteraugli. The Butteraugli tests allow
that on Windows (MSVC) too, where its differences have not been measured. The spread
measured across targets is recorded in their test files.

SSIMULACRA2 is cross-validated numerically: `tests/ssimulacra2_reference.rs`
checks `iqa::ssimulacra2` against the scores the reference `ssimulacra2` tool —
built from the exact cloudinary source we vendor (SSIMULACRA **2.1**) — produces
on the same files, in sRGB and five other color spaces, with and without alpha,
including deliberately non-vector-aligned fixtures that
exercise the SIMD row-padding handling. Samples are converted to floating point as
the tool does it, so on x86-64 with AVX2 the scores agree to all 8 decimals it
prints. `scripts/gen-ssimulacra2-goldens.sh`
rebuilds those reference values from source. (The oracle must be 2.1: the metric
was retuned from 2.0 in April 2023, so an older self-contained libjxl build would
score the same pixels very differently.)

Butteraugli is cross-validated numerically: `tests/butteraugli_reference.rs`
checks `iqa::butteraugli` against the distances libjxl's own `butteraugli_main`
(v0.8.2, the vendored version) prints for the same pixels, in sRGB, Display P3,
BT.2020, a gamma, PQ, and HLG, and with alpha. The tool is built with lcms2, the color
engine `iqa` uses. With its default, skcms, images that are not sRGB differ by up to
0.0011. `scripts/gen-butteraugli-goldens.sh` rebuilds those reference values from
source.

MS-SSIM is cross-validated the same way: `tests/ms_ssim_reference.rs` pins
`iqa::msssim` against Wang, Simoncelli & Bovik's original `msssim.m` run on the
same grayscale fixtures (`scripts/gen-msssim-goldens.sh`, via Octave), including
sizes that do not halve evenly, with an independent NumPy reimplementation
(`gen-msssim-goldens.py`) as a no-Octave cross-check. The reference does not score
images with a side below 176 pixels; for those, `iqa::msssim` uses fewer scales.

IW-SSIM is cross-validated the same way: `tests/iw_ssim_reference.rs` pins
`iqa::iwssim` against Wang & Li's original `iwssim.m` (atop Simoncelli's
matlabPyrTools) run on the same grayscale fixtures
(`scripts/gen-iwssim-goldens.sh`, via Octave), with an independent NumPy
reimplementation that reuses the authors' `pyrtools` Laplacian pyramid
(`gen-iwssim-goldens.py`) as a no-Octave cross-check. It too scores nothing below
176 pixels.

PSNR-HVS-M is cross-validated the same way: `tests/psnr_hvs_m_reference.rs` pins
`iqa::psnr_hvs_m` against Ponomarenko's original `psnrhvsm.m` run on the same
grayscale fixtures (`scripts/gen-psnrhvs-goldens.sh`, via Octave), with an
independent NumPy reimplementation (`gen-psnrhvs-goldens.py`) as a no-Octave
cross-check.

The authors' programs take one plane of 8-bit or 16-bit samples. Other depths and
color are therefore checked against the second implementations, at the same
tolerance: each scores one 16-bit fixture stored as 10, 12, and 16-bit and
floating-point samples, some of them outside 0 to 1, in sRGB, Display P3, BT.2020,
Adobe RGB, and ProPhoto RGB. For CIEDE2000 the second implementation is
`colour-science`, and for PSNR and SSIM it is in the test file.

CIEDE2000 is checked twice: the Sharma–Wu–Dalal data set pins the formula, and
`tests/ciede2000_reference.rs` pins the path from pixels to the mean ΔE₀₀
against [`colour-science`](https://www.colour-science.org/)
(`scripts/gen-ciede2000-goldens.py`). `colour-science` rounds the sRGB matrix to
four decimals where `iqa` uses seven, so the scores differ by up to 0.0005; given
the same matrix they agree to the printed precision.

ΔE ITP follows Recommendation
[ITU-R BT.2124-0](https://www.itu.int/rec/R-REC-BT.2124), and is checked against
`colour-science` from samples to score. `tests/delta_e_itp_reference.rs` covers PQ, HLG
for peaks from 100 to 4000 cd/m², and SDR in several primaries and transfer functions
(`scripts/gen-delta-e-itp-goldens.py`). The worked example in annex 4 of the
recommendation is a test too. One value it prints, I = 0.3554, does not follow from its
own steps, which give 0.3557 here and in `colour-science`.

<a id="pu21"></a>PU21-PSNR and PU21-SSIM port the `banding_glare` encoder of
[`gfxdisp/pu21`](https://github.com/gfxdisp/pu21), the variant its authors recommend, and
`tests/pu21_reference.rs` compares both with their `pu21_metric.m`, run in Octave
(`scripts/gen-pu21-goldens.sh`), on PQ, HLG, SDR, and linear light. That code calls `ssim`
of MATLAB, which Octave lacks and which could not be run. The `ssim_index.m` of SSIM's
authors stands in for it, on planes extended by repeating the outermost pixels, because
MATLAB gives every pixel a value. How it fills the edges is not documented. A published
MATLAB score rules out leaving them out or filling them with zeros, but hardly tells
repeating pixels from mirroring them, so PU21-SSIM may differ slightly from MATLAB for
content near the edges.

CVVDP is a Rust implementation of
[ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) 0.5.8 for still images.
`tests/cvvdp_reference.rs` compares it with that code (`scripts/gen-cvvdp-goldens.py`) on
all of its displays, on others, at every bit depth, and with every transfer function. It
was also compared on 12,520 random pairs from 2x2 to 199x199 pixels: every transfer
function with each of its 17 sets of primaries, on its displays and on random ones. The
original computes in single precision. Run in double precision, it gives the same scores as
`iqa` for the primaries of BT.709, BT.2020, and Display P3: none of those 4,139 pairs
differed by more than 0.0000000000001. As published, it differed on them by up to 0.00002,
and by up to 0.0003 for PQ, whose decoding loses most digits. These differences remain:

- For other primaries, such as Adobe RGB and ProPhoto RGB, `iqa` derives the matrix to CIE
  XYZ from the chromaticities. The original has a table of matrices whose white is rounded
  differently, which moved scores by up to 0.01 JOD in the other 8,381 pairs. Given the
  derived matrix, it gives the same scores there too.
- `iqa` decodes `Bt709` with a power of 2.4, the display curve of BT.1886. The original
  gives the color space it calls `BT.709` the sRGB curve. For its scores, state sRGB. On
  186 random pairs the choice of curve moved the score by 0.03 JOD in the median and by 5
  at most.
- The original uses the luminance of a gray file as its two color channels as well. `iqa`
  scores gray as the same image in RGB.
- `iqa` refuses images that do not fit the display, PQ and HLG samples outside 0 to 1, and
  a side of a single pixel, on which the original fails.
- `iqa` shows an HLG black pixel as black. Where the system gamma is below 1, as at a peak of
  1001 cd/m² in a room of 3000 lux, the original multiplies zero by infinity for one and
  fails, with an `IndexError` if it is in the reference and an `AssertionError` if not.

[fcvvdp](https://github.com/halidecx/fcvvdp) 0.4.1, a rewrite in C, gives other scores, by
0.01 to 0.02 JOD in the median of small random pairs and by more than 3 at most. All of
that is explained by what it does differently from the original: the blur for masking, the
edges of the image, the number of bands, the frequency of the last band, rounded color
matrices, no epsilon in powers, contrast in the darkest areas, and black added to linear
light. With these changed to match, it agrees with `iqa` to 0.00001. `iqa` follows the
original.

`iqa::cvvdp` has not been optimized. This is the median time for a pair of 8-bit images on a Ryzen 7
7800X3D, limited to 4 cores and with other programs running, so take it as a rough guide:

| Program       | Threads | 512x512 | 1920x1080 |
| ------------- | ------- | ------- | --------- |
| `iqa`         | 1       | 0.12 s  | 0.99 s    |
| fcvvdp, AVX2  | 1       | 0.08 s  | 0.59 s    |
| fcvvdp, AVX2  | 4       | 0.07 s  | 0.38 s    |
| ColorVideoVDP | 1       | 0.33 s  | 3.59 s    |
| ColorVideoVDP | 4       | 0.21 s  | 1.57 s    |

DSSIM is `(1 - SSIM) / 2` and nothing else, so its reference is SSIM's:
`tests/dssim.rs` checks bit for bit that `iqa::dssim` is that transform of
`iqa::ssim`, at both bit depths.

PSNR has a closed form, so it is pinned to the definition itself rather than to
an external tool: `tests/psnr.rs` checks `iqa::psnr` against
`10·log10(MAX²/MSE)` for hand-computed errors, and pins the
Rec.709 luma weights (`0.2126 / 0.7152 / 0.0722`) by distorting every channel at
once. A closed form is an exact oracle, and the suite's *completeness* is proven
by mutation testing — `just mutants-psnr` reports every mutant of `src/psnr.rs`
caught, and `just mutants-model` every mutant of `src/image.rs` and
`src/color.rs`, which holds the luma weights — so a green run leaves no untested path. See
[Mutation testing](#mutation-testing).

SSIM is pinned by the authors' code and by a second implementation, both in
`tests/ssim_reference.rs`. The first is Wang et al.'s `ssim_index.m`, run on
committed grayscale fixtures (`scripts/gen-ssim-goldens.sh`, via Octave). It takes
one plane, so a second implementation, derived from the textbook definition,
covers the color modes at every bit depth, down to a single window. `just
mutants-ssim` confirms every mutant of `src/ssim.rs` is caught.

The generators take their references at a pinned checksum or commit, check it on
every run, and refuse anything else. They run by hand, not in CI, which only
compares with the committed scores.

## Cargo features

Each metric is gated behind its own Cargo feature:

| Feature          | Default | Notes                                                                                                              |
| ---------------- | ------- | ------------------------------------------------------------------------------------------------------------------ |
| `psnr`           | yes     | Native Rust; no system dependencies.                                                                               |
| `ssim`           | yes     | Native Rust; no system dependencies.                                                                               |
| `dssim`          | yes     | Native Rust; structural dissimilarity `(1 - SSIM) / 2`. Enables `ssim`.                                            |
| `ms-ssim`        | yes     | Native Rust; multi-scale SSIM over an image pyramid. Enables `ssim`.                                               |
| `iw-ssim`        | **no**  | Native Rust; information content weighted SSIM. Enables `ssim`. **Part of the original has no license**, see below. |
| `psnr-hvs-m`     | **no**  | Native Rust; DCT-domain PSNR with a CSF and contrast masking. **License restricts commercial use**, see below.     |
| `ciede2000`      | yes     | Native Rust; CIEDE2000 (ΔE₀₀) mean color difference in CIELAB (D65).                                                |
| `delta-e-itp`    | yes     | Native Rust; ΔE ITP (ITU-R BT.2124) mean color difference for HDR and SDR.                                         |
| `pu21`           | yes     | Native Rust; PU21-PSNR and PU21-SSIM for HDR and SDR. Enables `ssim`.                                              |
| `cvvdp`          | yes     | Native Rust; CVVDP (ColorVideoVDP) for still images on a given display, for HDR and SDR.                           |
| `ssimulacra2`    | yes     | Binds the vendored C++ reference; see the build requirements below.                                                |
| `butteraugli`    | yes     | Binds vendored libjxl C++; shares the same native build as `ssimulacra2`.                                          |
| `vendored-lcms2` | yes     | Builds the `lcms2` dependency from vendored source — no system lib needed. Ignored when `system-lcms2` is on.      |
| `system-lcms2`   | no      | Links a system `lcms2` via `pkg-config` instead. Wins when `vendored-lcms2` is also enabled.                       |
| `gamut-core-4`   | no      | Converts images and color of `gamut-core` 4.x, see [below](#images-from-gamut-decoders).                           |

**Every metric except `psnr-hvs-m` and `iw-ssim` is enabled by default for convenience** —
`cargo add iqa` gets you the rest. Some metrics (such as `ssimulacra2`) bind native C/C++
code and therefore need a C++ toolchain to build, but
[no system libraries](#building-the-c-metrics-ssimulacra2-butteraugli).

For leaner builds, disable the default features and opt into exactly the
metrics you need:

```toml
[dependencies]
# Pure-Rust subset only — no C/C++ toolchain required.
iqa = { version = "2", default-features = false, features = ["psnr"] }
```

### Images from gamut decoders

The decoders of the [`gamut`](https://github.com/visualcommons/gamut) crates return
images of `gamut-core`. With the `gamut-core-4` feature, `iqa` scores them without
copying their samples:

```rust
use gamut_core::{DecodeImage, ImageBuf, Rgb16};
use iqa::{BitDepth, ColorSpace, ImageView, PsnrOptions};

/// The PSNR of two 16-bit sRGB images, given as the bytes of TIFF files.
fn psnr_of_tiffs(reference: &[u8], distorted: &[u8]) -> Result<f64, Box<dyn std::error::Error>> {
    let reference: ImageBuf<Rgb16> = gamut_tiff::TiffDecoder::new().decode_image(reference)?;
    let distorted: ImageBuf<Rgb16> = gamut_tiff::TiffDecoder::new().decode_image(distorted)?;

    let (color, depth) = (ColorSpace::SRGB, BitDepth::Sixteen);
    let reference = ImageView::from_gamut_core_4(reference.as_ref(), color, depth)?;
    let distorted = ImageView::from_gamut_core_4(distorted.as_ref(), color, depth)?;
    Ok(iqa::psnr(reference, distorted, PsnrOptions::default())?)
}
```

- Gray and RGB at 8 and 16 bits are accepted, with or without alpha. Bilevel, palette,
  and CMYK images do not compile.
- These images carry neither color nor bit depth, so you state both.
- `ColorSpace::try_from(cicp)` converts the H.273 code points of a `Cicp`. Values that are
  unspecified, reserved, limited-range, or not RGB are an error. If the decoder converted
  YCbCr or limited-range samples to full-range RGB, set `matrix_coefficients` to 0 and
  `full_range` to `true` first.
- The feature names the major version of `gamut-core`, whose types are in the API. A later
  major will get a feature of its own.

### License of IW-SSIM

The weighting of IW-SSIM is a port of the authors' `info_content_weight_map.m`, which they
publish without a license. Nothing therefore grants permission to use it, and `iw-ssim` is in
neither `default` nor `full`. As with `psnr-hvs-m` below, license scanners may not report
this, and the source is in the published `iqa` package even when the feature is off.

### License of PSNR-HVS-M

`iqa` is licensed under MIT OR Apache-2.0, but `psnr-hvs-m` is a port of Ponomarenko's
`psnrhvsm.m`. That code may be used for education and research. It may not be "used,
rewritten, or adapted as the basis of a commercial software or hardware product without
first obtaining permission of the authors". The feature is therefore in neither
`default` nor `full`, and nothing else enables it.

**License scanners may not report this.** The `license` field of both crates, which
crates.io and tools such as cargo-deny read, says MIT OR Apache-2.0. It does not cover
`psnr-hvs-m`, whose source is in the published `iqa` package even when the feature is off.

If your use is permitted, opt in:

```sh
cargo add iqa --features psnr-hvs-m
cargo install iqa-cli --features psnr-hvs-m
```

The full notice is in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

### Building the C++ metrics (`ssimulacra2`, `butteraugli`)

SSIMULACRA2 and Butteraugli are bound via FFI to their original libjxl-derived
C++ rather than reimplemented, and share one native build. Enabling either
(including via the default feature set) needs a native build environment:

1. **A C++ toolchain.** `build.rs` compiles the reference with the `cc` crate,
   which uses `c++` by default (override with the `CXX` environment variable).

That is the only requirement. libjxl's color management depends on `lcms2`,
which `iqa` **vendors and builds from source by default** (the `vendored-lcms2`
feature) — there is no system library to install.

If you would rather link a system `lcms2` (for example, as a distro packager),
enable `system-lcms2`, which locates the library via `pkg-config`. It wins when
both backends are enabled, so the default features may stay on:

```toml
[dependencies]
iqa = { version = "2", features = ["system-lcms2"] }
```

```sh
sudo apt install liblcms2-dev   # Debian / Ubuntu
brew install little-cms2        # macOS / Homebrew
```

When you depend on `iqa` from crates.io the vendored C/C++ sources (including
`lcms2`) are packaged inside the published crate, so there are no submodules to
fetch.

**Building from a git checkout** (contributors) additionally needs those
sources, which live under `third_party/` as git submodules (`ssimulacra2`,
`highway`, and `lcms2`):

```sh
git submodule update --init --recursive
```

Butteraugli's extra libjxl sources are hand-vendored directly under
`third_party/butteraugli/` (see its README), so they need no submodule fetch.

Either way, build or test with the feature enabled:

```sh
cargo test --features ssimulacra2,butteraugli
```

## Development

It is important that development velocity is maintained regardless of project complexity. Unit tests for all contributions are expected, especially for platform-specific behaviours!

### Setup

Install [lefthook](https://github.com/evilmartians/lefthook) and activate the pre-commit and pre-push hooks:

```sh
# macOS / Homebrew
brew install lefthook

# Linux (Homebrew on Linux)
brew install lefthook

# via cargo
cargo install lefthook

# then install the hooks
lefthook install
```

The pre-commit hook formats the code, applies the fixes of `cargo clippy`, and fails if
that changed a file. The pre-push hook checks both again and runs `just test`.

### Checking size

`just size` builds the library under every unique feature combination and prints
the compiled footprint of each, plus the published-crate size. It also enforces
that the C++ FFI **compiles away cleanly**: every pure-Rust combo must
link zero native code and pull neither `cc` nor `pkg-config` into its build
graph. A violation exits non-zero. The same check runs weekly (and on any PR that
touches `Cargo.toml`, `build.rs`, `third_party/`, or the script) via the `Size`
workflow, which posts the size table to the run summary.

### Mutation testing

The metric test suites are validated for *completeness* with
[`cargo-mutants`](https://github.com/sourcefrog/cargo-mutants): it compiles many
deliberately broken copies of a metric and checks the suite rejects each one. A
surviving (`MISSED`) mutant is a hole — a line the tests do not actually pin. The
bar is **zero survivors**, except the genuinely equivalent mutants documented
with their justification in `.cargo/mutants.toml`.

```sh
cargo install cargo-mutants   # once
just mutants                  # the image model, PSNR, SSIM, DSSIM
just mutants-sweep            # the remaining metrics (slow: rebuilds vendored C/C++)
```

Features are scoped per metric so each run rebuilds only what its metric needs.
`cargo-mutants` is a developer tool, run on demand rather than in CI, and is not a crate
dependency, so it has no effect on the published crate.

### Releasing

Releases are automated with [release-plz](https://release-plz.dev) and driven by
[Conventional Commits](https://www.conventionalcommits.org): the commit messages
landed on `master` decide the next version number and fill in `CHANGELOG.md`.

#### How release-plz picks the next version

release-plz scans every commit landed since the last release tag, maps each to a
bump from its Conventional Commit type, and applies the **largest** bump any one
of them implies. The version in the open release PR therefore reflects everything
accumulated on `master` since the last release, and rises as more commits land.

Now that the API is finalized the crate is `≥ 1.0.0`, so the standard SemVer
mapping applies — a breaking change bumps the *major* slot:

| Highest-ranked commit on `master`           | Bump once `≥ 1.0.0`         |
| ------------------------------------------- | --------------------------- |
| `feat!:` / `fix!:` / any `BREAKING CHANGE:` | major (`1.2.0 → 2.0.0`)     |
| `feat:`                                     | minor (`1.2.0 → 1.3.0`)     |
| `fix:`                                      | patch (`1.2.0 → 1.2.1`)     |
| `docs:`, `chore:`, `test:`, `refactor:`, …  | patch (`1.2.0 → 1.2.1`)     |

The `1.0.0` major bump was a deliberate one-time promotion (the `0.x → 1.x` step
is never produced by Conventional Commits alone, since under Cargo's pre-1.0
rules the *minor* slot played the role of "major"). The minor was carried over
unchanged, so `0.2.0` became `1.2.0`.

To cut a release:

1. Land changes on `master` with Conventional Commit messages (`feat:`, `fix:`,
   `refactor!:`, ...).
2. release-plz maintains an open **release PR** that bumps the version in
   `Cargo.toml`, updates `CHANGELOG.md`, and refreshes `Cargo.lock`. Review it as
   you would any other PR.
3. **Merge the release PR.** The release workflow then runs the full CI suite on
   the merged commit and builds the [`iqa-cli` archives](#prebuilt-binaries).
   Once all of that succeeds, release-plz publishes both crates to crates.io, and
   gives each a git tag (`iqa-vX.Y.Z` and `iqa-cli-vX.Y.Z`) and a GitHub release.
4. The workflow signs a build provenance attestation for the archives and attaches
   them to the `iqa-cli` release.

If any CI job or archive fails, is cancelled, or never gets a runner, the release job is
skipped and nothing is published. To recover, re-run the failed jobs of that
Release-plz workflow run, or land a fix on `master`: every push there runs the
workflow again, and it publishes any version that is not yet on crates.io.

The release PR can be squashed or merged with a merge commit. After a merge commit,
release-plz publishes and tags the last commit of the PR, while the archives are built
from the merge commit. If the two do not have the same files, because `master` had changes
that the PR lacked, `Plan binaries` fails and nothing is published. A re-run
fails too: land another change on `master`, and the version is published from there.

If attaching the archives fails, the crates are already published. Re-run the failed jobs:
that uploads the same archives again. Re-running all jobs works too, and builds them anew.
A release that already has its `SHA256SUMS` is never changed. Do this in the run that
published the release (after a merge commit, the run of the merge commit), because later
pushes do not touch a release made from an earlier commit.

If `iqa-cli` is on crates.io but has no tag or GitHub release, release-plz does not create them
any more, and `Attach binaries` fails after every later push. Create them at the commit
that the crate was published from, which the crate itself names, and not at the latest one. Then
re-run the failed jobs of the run that published it, which GitHub allows for 30 days. That
is the run of the commit that merged the PR, and not always of the published commit:

```sh
version=2.0.0
commit=$(curl -sSf "https://static.crates.io/crates/iqa-cli/iqa-cli-$version.crate" |
  tar -xzO "iqa-cli-$version/.cargo_vcs_info.json" | jq -r .git.sha1)
gh release create "iqa-cli-v$version" --target "$commit" --title "iqa-cli-v$version" --notes ""
merge=$(gh api "repos/visualcommons/iqa-rs/commits/$commit/pulls" --jq '.[0].merge_commit_sha // empty')
gh run list --workflow release-plz.yml --commit "${merge:-$commit}"    # prints the ID of the run
gh run rerun RUN_ID --failed
```

The [`Release binaries`](.github/workflows/release-binaries.yml) workflow builds and runs all
five archives on pull requests that change how they are built. It publishes nothing.

Publishing authenticates with crates.io
[trusted publishing](https://crates.io/docs/trusted-publishing) over OIDC, so no
registry token is stored in the repository. The workflow lives in
[`.github/workflows/release-plz.yml`](.github/workflows/release-plz.yml).

`0.1.0` was published by hand to bootstrap the crate — trusted publishing can
only be configured once a crate already exists on crates.io. Every release after
it is automated: merge the release PR, and it publishes once CI passes.
