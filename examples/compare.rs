//! Decodes two PNG or JPEG files with the `image` crate, and scores them with every metric
//! that is enabled.
//!
//! ```text
//! cargo run --release --example compare -- reference.png distorted.jpg
//! ```

use std::error::Error;
use std::ffi::OsString;
use std::path::Path;

use iqa::{ColorSpace, Image, ImageView, PsnrMode, PsnrOptions, Rgb8};

/// Reads a file as 8-bit RGB, and takes it to be sRGB. [`Image::new`] takes other colors.
fn load(path: &Path) -> Result<Image<Rgb8>, Box<dyn Error>> {
    let decoded = image::open(path)?.to_rgb8();
    let (width, height) = decoded.dimensions();
    Ok(Image::srgb8(width, height, decoded.into_raw())?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(reference_path), Some(distorted_path)) = (args.next(), args.next()) else {
        eprintln!("usage: compare <reference-image> <distorted-image>");
        eprintln!("       both may be any PNG or JPEG file");
        std::process::exit(2);
    };

    let reference = load(Path::new(&reference_path))?;
    let distorted = load(Path::new(&distorted_path))?;

    describe("reference", &reference_path, &reference);
    describe("distorted", &distorted_path, &distorted);
    println!();

    report(
        "PSNR (RGB-averaged)",
        iqa::psnr(&reference, &distorted, PsnrOptions::default()),
        "dB  (higher is better)",
    );
    report(
        "PSNR (Rec.709 luma)",
        iqa::psnr(
            &reference,
            &distorted,
            PsnrOptions::new().with_mode(PsnrMode::Luma709),
        ),
        "dB  (higher is better)",
    );
    report(
        "SSIM (RGB-averaged)",
        iqa::ssim(&reference, &distorted, iqa::SsimOptions::default()),
        "    (1.0 = identical)",
    );
    report(
        "DSSIM (RGB-averaged)",
        iqa::dssim(&reference, &distorted, iqa::DssimOptions::default()),
        "    (0 = identical, lower is better)",
    );
    report(
        "MS-SSIM (RGB-averaged)",
        iqa::msssim(&reference, &distorted, iqa::MsssimOptions::default()),
        "    (1.0 = identical)",
    );
    #[cfg(feature = "iw-ssim")]
    report(
        "IW-SSIM (RGB-averaged)",
        iqa::iwssim(&reference, &distorted, iqa::IwssimOptions::default()),
        "    (1.0 = identical)",
    );
    #[cfg(feature = "psnr-hvs-m")]
    report(
        "PSNR-HVS-M (RGB-averaged)",
        iqa::psnr_hvs_m(&reference, &distorted, iqa::PsnrHvsOptions::default()),
        "dB  (higher is better)",
    );
    report(
        "CIEDE2000 (ΔE₀₀)",
        iqa::ciede2000(&reference, &distorted, iqa::Ciede2000Options::default()),
        "    (0 = identical, lower is better)",
    );
    // The next three need to know how bright the images are shown, so state it: here, as
    // on the reference display of sRGB, with a white of 80 cd/m².
    let shown = ColorSpace::SRGB.with_peak_luminance(80.0)?;
    let (reference_light, distorted_light) = (lit(&reference, shown)?, lit(&distorted, shown)?);
    report(
        "ΔE ITP (white 80 cd/m²)",
        iqa::delta_e_itp(
            reference_light,
            distorted_light,
            iqa::DeltaEItpOptions::default(),
        ),
        "    (0 = identical, lower is better)",
    );
    report(
        "PU21-PSNR (at 80 cd/m²)",
        iqa::pu21_psnr(
            reference_light,
            distorted_light,
            iqa::Pu21PsnrOptions::default(),
        ),
        "dB  (higher is better)",
    );
    report(
        "PU21-SSIM (at 80 cd/m²)",
        iqa::pu21_ssim(
            reference_light,
            distorted_light,
            iqa::Pu21SsimOptions::default(),
        ),
        "    (1.0 = identical)",
    );
    // This one needs to know the display and how it is viewed, too.
    report(
        "CVVDP (on a 4K monitor)",
        iqa::cvvdp(
            &reference,
            &distorted,
            iqa::CvvdpOptions::new(iqa::CvvdpDisplay::STANDARD_4K),
        ),
        "JOD (10 = identical)",
    );
    report(
        "SSIMULACRA2",
        iqa::ssimulacra2(&reference, &distorted),
        "    (100 = identical)",
    );
    report(
        "Butteraugli",
        iqa::butteraugli(&reference, &distorted, iqa::ButteraugliOptions::default()),
        "    (0 = identical, lower is better)",
    );

    Ok(())
}

/// The same samples, declared to be in `color`.
fn lit(image: &Image<Rgb8>, color: ColorSpace) -> iqa::Result<ImageView<'_, Rgb8>> {
    ImageView::new(image.width(), image.height(), image.samples(), color)
}

/// Prints a one-line summary of a loaded image.
fn describe(role: &str, path: &OsString, image: &Image<Rgb8>) {
    println!(
        "{role}: {}  ({}x{})",
        Path::new(path).display(),
        image.width(),
        image.height(),
    );
}

/// Prints one metric result, or the error explaining why it could not run.
fn report(name: &str, result: iqa::Result<f64>, unit: &str) {
    match result {
        Ok(score) => println!("  {name:<25} {score:>9.3}  {unit}"),
        Err(error) => println!("  {name:<25}     error: {error}"),
    }
}
