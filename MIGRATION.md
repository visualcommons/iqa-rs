# Migrating from iqa 1.x to 2.0

This guide covers the `iqa` library and the `iqa-cli` program, compared with 1.2.1. Each
example is shown for both versions.

If you score 8-bit sRGB images with default options and `&Image` arguments, your code
probably compiles unchanged. Read at least [Scores that change](#scores-that-change), and, if
you run `iqa-cli`, [Command line](#command-line).

- [Rust version and Cargo features](#rust-version-and-cargo-features)
- [Renamed and removed items](#renamed-and-removed-items)
- [Color is a value](#color-is-a-value)
- [Metrics take borrowed views](#metrics-take-borrowed-views)
- [Options](#options)
- [Errors](#errors)
- [Scores that change](#scores-that-change)
- [Command line](#command-line)

## Rust version and Cargo features

- Rust 1.92 or later is needed. It was 1.85.
- **`psnr-hvs-m` is no longer in `default` or `full`**, because its license
  [restricts commercial use](README.md#license-of-psnr-hvs-m). If your use is permitted, name it:

  ```toml
  iqa = { version = "2", features = ["psnr-hvs-m"] }
  ```

- **`iw-ssim` is no longer in `default` or `full`** either, because part of the original
  [has no license](README.md#license-of-iw-ssim). Name it in the same way if your use is
  permitted.
- `default` and `full` gain `delta-e-itp`, `pu21`, and `cvvdp`. They are pure Rust and add no
  dependency.
- `system-lcms2` can be enabled together with the default `vendored-lcms2`, and wins. In 1.x
  that did not build, so `default-features = false` was needed.

## Renamed and removed items

| 1.x                                                      | 2.0                                                                     |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| `Srgb8`, `Srgb16`                                        | `Rgb8`, `Rgb16`; the constructors are still `Image::srgb8` and `srgb16` |
| `ColorSpace::Srgb`                                       | `ColorSpace::SRGB`                                                      |
| `ColorSpace::Grayscale`                                  | Removed. Gray images have a color space too; see `Image::channels`      |
| `PixelFormat::COLOR_SPACE`                               | `Image::color_space`                                                    |
| `PixelFormat::BIT_DEPTH`                                 | `Image::bit_depth`, or `Sample::BIT_DEPTH` for the sample type          |
| `Sample::MAX`                                            | `BitDepth::max_value`                                                   |
| `Ssimulacra2Input`, `ButteraugliInput`                   | Removed. Use `PixelFormat` as the bound                                 |
| `ButteraugliOptions::intensity_target: f32`              | `Option<f32>`, see [Options](#options)                                  |

The markers were renamed because they no longer say anything about color: an `Image<Rgb8>`
can hold Display P3.

Before:

```rust,ignore
use iqa::{Image, PixelFormat, Sample, Srgb8, Ssimulacra2Input};

fn load() -> iqa::Result<Image<Srgb8>> {
    Image::srgb8(8, 8, vec![0; 192])
}

fn score<F: Ssimulacra2Input>(a: &Image<F>, b: &Image<F>) -> iqa::Result<f64> {
    iqa::ssimulacra2(a, b)
}

fn full_scale<F: PixelFormat>(_: &Image<F>) -> f64 {
    <F::Sample as Sample>::MAX
}
```

After:

```rust
use iqa::{Image, PixelFormat, Rgb8};

fn load() -> iqa::Result<Image<Rgb8>> {
    Image::srgb8(8, 8, vec![0; 192])
}

fn score<F: PixelFormat>(a: &Image<F>, b: &Image<F>) -> iqa::Result<f64> {
    iqa::ssimulacra2(a, b)
}

fn full_scale<F: PixelFormat>(image: &Image<F>) -> f64 {
    image.bit_depth().max_value()
}
```

These public types are now `#[non_exhaustive]`, so that later additions do not break your code:

- `Error`, `BitDepth`, `Channels`, `PsnrMode`, `SsimMode`, and `PsnrHvsMode`: a `match` needs a
  `_` arm. `BitDepth` has gained 10, 12, and floating-point bits, `Channels` gray with alpha, and
  the three modes `Luma`.
- All option structs: they cannot be built with a struct literal, see [Options](#options), and a
  pattern needs `..`, as in `let PsnrOptions { mode, .. } = options`.

Casting `Channels` or `BitDepth` with `as` still compiles but can give another number:
`Channels::Rgb as u8` was 1 and is 2.

`ColorSpace` no longer implements `Eq` and `Hash`, because it holds floating-point numbers. It
still implements `PartialEq`.

## Color is a value

In 1.x the pixel format fixed the color, which was always sRGB or gray. In 2.0 an image
carries a `ColorSpace` made of primaries, a transfer function, and optionally the luminance of
a full-scale sample. The named constructors still mean sRGB, also for gray images.

If you had to pass other images off as sRGB, state what they are:

```rust,ignore
use iqa::{Image, Srgb8};

// Display P3 samples, scored as if they were sRGB.
fn display_p3(width: u32, height: u32, samples: Vec<u8>) -> iqa::Result<Image<Srgb8>> {
    Image::srgb8(width, height, samples)
}
```

```rust
use iqa::{ColorSpace, Image, Rgb8};

fn display_p3(width: u32, height: u32, samples: Vec<u8>) -> iqa::Result<Image<Rgb8>> {
    Image::new(width, height, samples, ColorSpace::DISPLAY_P3)
}
```

10-bit and 12-bit samples no longer need to be stretched to 16 bits:

```rust,ignore
use iqa::{Image, Srgb16};

fn ten_bit(width: u32, height: u32, samples: &[u16]) -> iqa::Result<Image<Srgb16>> {
    let stretch = |&v: &u16| (u32::from(v) * 65_535 / 1023) as u16;
    Image::srgb16(width, height, samples.iter().map(stretch).collect())
}
```

```rust
use iqa::{BitDepth, Image, Rgb16};

fn ten_bit(width: u32, height: u32, samples: Vec<u16>) -> iqa::Result<Image<Rgb16>> {
    Image::srgb16(width, height, samples)?.with_bit_depth(BitDepth::Ten)
}
```

Images can also hold `f32` samples and gray with alpha. The README lists
[what each metric accepts](README.md#describing-an-image).

To tell gray images apart, look at the channels:

```rust,ignore
use iqa::{ColorSpace, Image, PixelFormat};

fn is_gray<F: PixelFormat>(image: &Image<F>) -> bool {
    image.color_space() == ColorSpace::Grayscale
}
```

```rust
use iqa::{Channels, Image, PixelFormat};

fn is_gray<F: PixelFormat>(image: &Image<F>) -> bool {
    matches!(image.channels(), Channels::Gray | Channels::GrayAlpha)
}
```

## Metrics take borrowed views

Each metric now takes an `&Image` or an `ImageView`, which borrows its samples. If you copied
a buffer only to score it, you no longer need to:

```rust,ignore
use iqa::{Image, PsnrOptions, psnr};

fn score(width: u32, height: u32, a: &[u8], b: &[u8]) -> iqa::Result<f64> {
    let a = Image::srgb8(width, height, a.to_vec())?;
    let b = Image::srgb8(width, height, b.to_vec())?;
    psnr(&a, &b, PsnrOptions::default())
}
```

```rust
use iqa::{ImageView, PsnrOptions, psnr};

fn score(width: u32, height: u32, a: &[u8], b: &[u8]) -> iqa::Result<f64> {
    let a = ImageView::srgb8(width, height, a)?;
    let b = ImageView::srgb8(width, height, b)?;
    psnr(a, b, PsnrOptions::default())
}
```

Calls with `&Image` compile as before, with two exceptions that follow from the parameters
now being generic:

- Other references that used to convert to `&Image<F>`, such as `&Arc<Image<F>>`,
  `&Box<Image<F>>`, `&&Image<F>`, and `&mut Image<F>`, no longer do. Call `view()`, which works
  on all of them.
- A metric named as a value no longer works for every `&Image`. It cannot be coerced to a
  function pointer over `&Image`, passed as `impl Fn(&Image<F>, &Image<F>, ..)`, or boxed as
  `Box<dyn Fn(..)>`. After `let metric = psnr::<F>;`, `metric` cannot be called again once an
  image it was called with is dropped. Use a closure such as
  `|a: &Image<F>, b: &Image<F>, options| psnr(a, b, options)`.

```rust,ignore
use std::sync::Arc;
use iqa::{Image, Srgb8};

type Metric = fn(&Image<Srgb8>, &Image<Srgb8>) -> iqa::Result<f64>;
const METRICS: &[Metric] = &[iqa::ssimulacra2];

fn score(a: &Arc<Image<Srgb8>>, b: &Arc<Image<Srgb8>>) -> iqa::Result<f64> {
    iqa::ssimulacra2(a, b)
}
```

```rust
use std::sync::Arc;
use iqa::{Image, Rgb8};

type Metric = fn(&Image<Rgb8>, &Image<Rgb8>) -> iqa::Result<f64>;
const METRICS: &[Metric] = &[|a, b| iqa::ssimulacra2(a, b)];

fn score(a: &Arc<Image<Rgb8>>, b: &Arc<Image<Rgb8>>) -> iqa::Result<f64> {
    iqa::ssimulacra2(a.view(), b.view())
}
```

## Options

Options are built with `new()` or `default()` and `with_*` methods. Struct literals no longer
compile, not even with `..Default::default()`. Fields can still be read and assigned.

```rust,ignore
use iqa::{ButteraugliOptions, PsnrMode, PsnrOptions};

let psnr = PsnrOptions { mode: PsnrMode::Luma709 };
let butteraugli = ButteraugliOptions { intensity_target: 250.0, ..Default::default() };
```

```rust
use iqa::{ButteraugliOptions, PsnrMode, PsnrOptions};

let psnr = PsnrOptions::new().with_mode(PsnrMode::Luma709);
let butteraugli = ButteraugliOptions::new().with_intensity_target(250.0);
```

- **`ButteraugliOptions::intensity_target` is an `Option<f32>`.** The default is now `None`: the
  luminance the images state, or 80 for SDR images that state none. For images built with the
  constructors of 1.x that is 80, as before.
- `butteraugli` returns `Error::InvalidOption` if an option is not finite and greater than zero.
  1.x passed such values on to libjxl.
- `Luma709` works only for BT.709 primaries, which sRGB has. The new `Luma` modes follow the
  primaries of the image, and give the same score for sRGB.

## Errors

`Error` is `#[non_exhaustive]` and has new variants. No variant of 1.x was removed or changed.

```rust,ignore
use iqa::Error;

fn explain(error: &Error) -> &'static str {
    match error {
        Error::DimensionMismatch { .. } => "different sizes",
        Error::ImageTooSmall(..) => "too small",
        Error::BufferSize { .. } => "wrong buffer length",
        Error::Ssimulacra2Failed | Error::ButteraugliFailed => "native code failed",
    }
}
```

```rust
use iqa::Error;

fn explain(error: &Error) -> &'static str {
    match error {
        Error::DimensionMismatch { .. } => "different sizes",
        Error::ImageTooSmall(..) => "too small",
        Error::BufferSize { .. } => "wrong buffer length",
        Error::Ssimulacra2Failed | Error::ButteraugliFailed => "native code failed",
        Error::ColorMismatch { .. } | Error::BitDepthMismatch { .. } => "not comparable",
        Error::UnsupportedColor { .. } => "the metric is not defined for this color",
        _ => "other",
    }
}
```

Code that uses only what 1.x had can meet these:

| Error           | When                                                                                        | In 1.x                                                              |
| --------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `EmptyImage`    | Building an image with a side of 0                                                          | It was built                                                        |
| `ImageTooLarge` | The number of samples does not fit `usize`, or libjxl cannot address the image              | The number could wrap around in release builds                      |
| `InvalidOption` | A Butteraugli option is not finite and positive                                             | The value was used                                                  |

SSIMULACRA2 and Butteraugli also return `Ssimulacra2Failed` and `ButteraugliFailed` if C++ code
throws, for example because memory ran out. In 1.x such an exception crossed into Rust, which
is undefined behavior. The documentation of both lists the failures that still end the process.

The other new variants concern color, bit depths, floating-point samples, and options that 1.x
did not have. The documentation of `Error` describes them.

## Scores that change

Measured by scoring the 58 image pairs in `tests/fixtures` with 1.2.1 and 2.0, each as 8-bit and
16-bit RGB, 8-bit and 16-bit gray, and 8-bit RGBA, with default options and with `Luma709`.
For MS-SSIM, SSIM, and IW-SSIM, 144 synthetic pairs from 100x75 to 1920x1080 were added.

| Metric                          | Images affected                                       | Largest change measured                     |
| ------------------------------- | ----------------------------------------------------- | ------------------------------------------- |
| MS-SSIM                         | A width or height that is not divisible by 16         | 0.0006 from 176 pixels a side, 0.0021 below |
| MS-SSIM                         | Others from 176 pixels a side, unless the score is 1  | 0.00002, always down                        |
| IW-SSIM                         | Synthetic references, such as linear gradients        | 0.007, up or down                           |
| SSIMULACRA2                     | Those with a pixel that is not opaque                 | 33.56 became -13.79                         |
| Butteraugli                     | Those with a pixel that is not opaque                 | 2.26 became 46.41                           |
| SSIM, DSSIM, IW-SSIM            | All, by rounding                                      | 0.00000000000003                            |
| SSIMULACRA2                     | Others with 8-bit or 16-bit samples                   | 0.07, up or down                            |
| Butteraugli                     | Others with 8-bit or 16-bit samples                   | 0.00002                                     |
| PSNR, PSNR-HVS-M, CIEDE2000     | None                                                  | None                                        |

- **MS-SSIM** now matches the authors' `msssim.m`. It halves the image up to four times. Where a
  side was odd, 1.x dropped the last row or column, and 2.0 keeps it. A height of 1080 is
  affected, as it becomes 135, and 720 is not. Other content than that measured can change more.
  From 176 pixels a side it also uses the published weights as they are, which sum to 1.0001.
  That alone lowers a score by less than 0.00004.
  [`tests/ms_ssim_reference.rs`](tests/ms_ssim_reference.rs) compares it with `msssim.m`.
- **SSIMULACRA2 and Butteraugli** now give the scores of their reference tools. 1.x turned an
  integer sample into a floating-point one with slightly different rounding, which SSIMULACRA2
  amplifies. 0.07 was measured between two nearly uniform images that score 92.4. The same content
  at 8 and at 16 bits can now score differently, by 0.05 for one pair, as it does in the tools.
- **Windows:** in MSVC builds, SSIMULACRA2 scores change further, by up to about 0.01 in our
  tests. One constant was rounded differently there, and is now the same on every platform
  ([#83](https://github.com/visualcommons/iqa-rs/issues/83)).
- **Compiler flags:** the C++ code of SSIMULACRA2 and Butteraugli is now compiled with
  `-ffp-contract=off`. Before, the compiler could merge a multiplication and an addition into one
  operation, which rounds differently, so scores depended on the compiler and its flags. They can
  move in builds for aarch64, and in x86-64 builds whose C++ flags or compiler defaults allow
  fused multiply-add, such as `-march=x86-64-v3`. SSIMULACRA2 moved by up to 0.0025 in
  [`tests/ssimulacra2_reference.rs`](tests/ssimulacra2_reference.rs). Other x86-64 builds are not
  affected. `CFLAGS` and `CXXFLAGS` come after the flag, so `-ffp-contract=fast` there, or
  `-ffast-math` with Clang, still changes scores. MSVC does not take the flag, and since
  Visual Studio 2022 does not merge them by default. Older versions can, with `/arch:AVX2` or
  higher.
- **Alpha:** 1.x ignored it. SSIMULACRA2 and Butteraugli now blend the images with a dark and a
  bright background, as their reference tools do. To score the color alone, drop the alpha channel and
  use `Image::srgb8`. The other metrics still ignore alpha.
- **Rounding** of SSIM, DSSIM, and IW-SSIM can add up to more on large, uniform images: up
  to 0.0000000005 for SSIM at 8000x6000, as measured in
  [#100](https://github.com/visualcommons/iqa-rs/pull/100).
- **IW-SSIM** of a reference whose bands have a singular covariance, such as a linear gradient,
  depended on rounding errors, so an image and the same one on its side could score differently.
  It no longer does. The 0.007 was measured on gradients of 44x61 pixels. Other images keep
  their scores.
- **ARM:** on aarch64 CPUs with SVE, SSIMULACRA2 and Butteraugli of 1.x could give wrong scores or
  abort ([#82](https://github.com/visualcommons/iqa-rs/issues/82)). They no longer use SVE.

Recompute stored MS-SSIM and SSIMULACRA2 scores, and Butteraugli distances of images with
transparency, before you compare them with new ones.

Recompute stored IW-SSIM scores too if their references are synthetic, such as linear gradients.

## Command line

Every flag of 1.x still exists and has the same meaning. What `iqa-cli` reads from the files and
what it prints has changed.

### Output

| Case                                             | 1.x                                  | 2.0                                                                       |
| ------------------------------------------------ | ------------------------------------ | ------------------------------------------------------------------------- |
| Infinite score, such as PSNR of identical images | `null`                               | `"Infinity"`                                                              |
| Undefined score                                  | `null`                               | `null`                                                                    |
| A metric fails                                   | No output, non-zero exit status      | `{"error": "the reason"}` in place of its score; the others are printed   |
| Exit status if a metric fails                    | Always non-zero                      | Non-zero if it was named with `--metric`, or if every metric failed       |
| Standard error on success                        | Empty                                | May have lines that start with `note:`                                    |

**Without `--metric`, the output has other keys.** It gains `cvvdp`, `delta-e-itp`, `pu21-psnr`,
and `pu21-ssim`, and loses `psnr-hvs-m` and `iw-ssim`. `cvvdp` holds an error for files that are not sRGB,
unless `--display` names a display that fits. The other three hold one without
`--peak-luminance`, except for PQ. None of this changes the exit status. To keep the output
stable, name the metrics you want:

```sh
# 1.x
iqa-cli --reference ref.png --distorted out.png
# 2.0, for the same metrics except psnr-hvs-m and iw-ssim
iqa-cli --reference ref.png --distorted out.png \
  --metric psnr,ssim,dssim,ms-ssim,ciede2000,ssimulacra2,butteraugli
```

To get `psnr-hvs-m`, if your use is [permitted](README.md#license-of-psnr-hvs-m), install with
`cargo install iqa-cli --features psnr-hvs-m`. Without that, naming it gives an error entry and a
non-zero exit status. The same holds for `iw-ssim`.

### Input

1.x turned every file into 8-bit RGB without alpha and took it to be sRGB. 2.0 scores what the
file has, and refuses it where it would have to guess:

| File                                                   | 1.x                             | 2.0                                                                    |
| ------------------------------------------------------ | ------------------------------- | ---------------------------------------------------------------------- |
| 16-bit PNG, or PNM of more than 8 bits                 | Reduced to 8 bits               | Scored at its depth                                                    |
| PNM with a maximum below 255 that does not divide 255  | Rounded to 8 bits               | Stretched to 16 bits, which changes scores slightly                    |
| Alpha                                                  | Dropped                         | Used by SSIMULACRA2 and Butteraugli, ignored by the others             |
| JPEG or PNG with an orientation tag                    | Tag ignored                     | Turned as the tag says, with a note                                    |
| Declares a color                                       | Taken to be sRGB                | Scored in that color                                                   |
| Declares no color                                      | Taken to be sRGB                | The same, with a note                                                  |
| The two declare different colors                       | Compared                        | **Refused**; one that declares none counts as sRGB                     |
| ICC profile for a color that `iqa` does not have       | Ignored                         | Converted to BT.2020 with the curve of sRGB, with a note               |
| Two different such profiles                            | Compared                        | Both converted, then compared                                          |
| Such a profile, with colors outside of BT.2020         | Ignored                         | **Refused**, unless `--color` states the color                         |
| Damaged color data in a PNG file                       | Ignored                         | **Refused**, unless `--color` states the color                         |
| CMYK JPEG                                              | Converted to RGB                | **Refused**                                                            |
| JPEG with stray bytes between its segments             | Bytes skipped                   | **Refused**                                                            |
| More than 32,768 pixels per side, or 2^28 in all       | Scored, if memory allows        | **Refused**, as is a JPEG XL image of more than 2^28 samples           |
| Extension that does not fit the content                | Refused                         | Read by its content                                                    |

- A refused file ends the run without output on standard output, with a non-zero exit status.
- A PNG file with only a `gAMA` chunk of 1/2.2 declares a power law, not sRGB. It is therefore
  refused against a file without color data.
- `--color srgb` takes both files to be sRGB whatever they declare, as 1.x did. To get the scores of
  1.x, apart from the changes [above](#scores-that-change), for files with alpha, more than 8
  bits, an orientation tag, or such a PNM maximum, convert them to 8-bit RGB without the tag
  first.

Scores of other upright 8-bit files without alpha in sRGB change only as listed
[above](#scores-that-change). Examples of the others, with the files in `tests/fixtures/ssimulacra2`:

| Files                | Metric        | 1.x     | 2.0      |
| -------------------- | ------------- | ------- | -------- |
| `sixteen_bit_*.ppm`  | `psnr`        | 28.2875 | 28.2847  |
| `sixteen_bit_*.ppm`  | `ssimulacra2` | 33.5409 | 33.5404  |
| `p3_*.png`           | `ssimulacra2` | 33.5567 | 29.1199  |
| `alpha_*.png`        | `ssimulacra2` | 33.5567 | -13.7862 |

The [README](README.md#what-the-files-declare) has the full rules, the new formats, and the new flags.
