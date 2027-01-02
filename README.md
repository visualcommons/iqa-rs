# iqa

[![Crates.io](https://img.shields.io/crates/v/iqa.svg)](https://crates.io/crates/iqa)
[![Docs.rs](https://img.shields.io/docsrs/iqa)](https://docs.rs/iqa)
[![CI](https://github.com/visualcommons/iqa-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/visualcommons/iqa-rs/actions/workflows/ci.yml)

One typed API over full-reference image quality metrics. Two images that differ in size, bit
depth, or color are an error, never a meaningless score.

```rust,no_run
use iqa::{Image, PsnrOptions, psnr, ssimulacra2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let open = |path| -> Result<_, Box<dyn std::error::Error>> {
        let image = image::open(path)?.to_rgb8();
        Ok(Image::srgb8(image.width(), image.height(), image.into_raw())?)
    };
    let (reference, distorted) = (open("reference.png")?, open("distorted.jpg")?);
    println!("PSNR:        {:.3}", psnr(&reference, &distorted, PsnrOptions::default())?);
    println!("SSIMULACRA2: {:.3}", ssimulacra2(&reference, &distorted)?);
    Ok(())
}
```

[`examples/compare.rs`](examples/compare.rs) computes every metric.

## Metrics

Each metric is a Cargo feature. What color each one accepts, and what it assumes, is in its
[documentation](https://docs.rs/iqa).

| Feature       | Metric               | Identical | Checked against                       |
| ------------- | -------------------- | --------- | ------------------------------------- |
| `psnr`        | PSNR                 | ∞         | its definition                        |
| `ssim`        | SSIM                 | 1         | the authors' `ssim_index.m`           |
| `dssim`       | DSSIM, (1 − SSIM) / 2 | 0        | SSIM                                  |
| `ms-ssim`     | MS-SSIM              | 1         | the authors' `msssim.m`               |
| `iw-ssim`     | IW-SSIM              | 1         | the authors' `iwssim.m`               |
| `psnr-hvs-m`  | PSNR-HVS-M           | ∞         | the authors' `psnrhvsm.m`             |
| `ciede2000`   | CIEDE2000, mean      | 0         | `colour-science`                      |
| `delta-e-itp` | ΔE ITP, mean         | 0         | `colour-science`, ITU-R BT.2124       |
| `pu21`        | PU21-PSNR, PU21-SSIM | ∞, 1      | the authors' `pu21_metric.m`          |
| `cvvdp`       | CVVDP, still images  | 10        | the authors' ColorVideoVDP            |
| `ssimulacra2` | SSIMULACRA2          | 100       | the C++ it binds, run on its own      |
| `butteraugli` | Butteraugli          | 0         | libjxl's `butteraugli_main`           |

All are on by default except two, whose **licenses do not allow every use**. `license` in
`Cargo.toml` does not cover them, so license scanners may not report them:

- `psnr-hvs-m` is a port of code that may not be the basis of a commercial product without its
  authors' permission.
- `iw-ssim` is in part a port of code that was published without a license.

[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) has the details.

`ssimulacra2` and `butteraugli` compile vendored C++ and need a C++ compiler. `system-lcms2`
links the lcms2 of the system instead of the vendored one. Everything else is Rust alone:

```toml
iqa = { version = "2", default-features = false, features = ["psnr"] }
```

`gamut-core-4` scores images of the [`gamut`](https://github.com/visualcommons/gamut) decoders
without copying them.

## Command line

```sh
cargo install iqa-cli --features tiff,exr,avif,jxl
iqa-cli -r ref.png -d out.png -m ssimulacra2,psnr --decimals 3
# {"psnr":38.114,"ssimulacra2":87.421}
```

PNG, JPEG, and PNM are read by default. `iqa-cli --help` explains the options. Binaries are on
the [releases page](https://github.com/visualcommons/iqa-rs/releases); they leave out
`psnr-hvs-m` and `iw-ssim`.

Samples are scored in the color the file declares, and as sRGB if it declares none. Samples with
an ICC profile that `iqa` cannot express are converted. What cannot be read exactly is an error,
and every assumption is a note on standard error.

## Development

```sh
git submodule update --init --recursive
just            # lists the recipes
just test
just check-goldens   # runs the authors' programs again
```
