# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0](https://github.com/visualcommons/iqa-rs/compare/iqa-cli-v1.2.1...iqa-cli-v2.0.0) - 2027-01-02

### Added

- [**breaking**] take IW-SSIM out of the default features ([#116](https://github.com/visualcommons/iqa-rs/pull/116))
- add CVVDP for still images ([#107](https://github.com/visualcommons/iqa-rs/pull/107))
- add PU21-PSNR and PU21-SSIM for HDR ([#104](https://github.com/visualcommons/iqa-rs/pull/104))
- add the ΔE ITP color difference for HDR ([#103](https://github.com/visualcommons/iqa-rs/pull/103))
- *(cli)* show published interpretations of scores ([#101](https://github.com/visualcommons/iqa-rs/pull/101))
- *(cli)* read AVIF and JPEG XL files ([#97](https://github.com/visualcommons/iqa-rs/pull/97))
- *(cli)* read TIFF and EXR files ([#95](https://github.com/visualcommons/iqa-rs/pull/95))
- [**breaking**] redesign the image model for depth, color and size ([#88](https://github.com/visualcommons/iqa-rs/pull/88))
- *(cli)* add short flags and --decimals ([#86](https://github.com/visualcommons/iqa-rs/pull/86))

### Fixed

- *(iqa-cli)* refuse ICC profiles with the BT.709 curve ([#127](https://github.com/visualcommons/iqa-rs/pull/127))
- *(cli)* turn JPEG, PNG, and TIFF images as their orientation tag says ([#115](https://github.com/visualcommons/iqa-rs/pull/115))
- scale samples for the C++ metrics as libjxl's loader does ([#112](https://github.com/visualcommons/iqa-rs/pull/112))
- [**breaking**] make psnr-hvs-m opt-in and disclose its license ([#94](https://github.com/visualcommons/iqa-rs/pull/94))
- *(cli)* [**breaking**] honor bit depth, alpha and declared color ([#92](https://github.com/visualcommons/iqa-rs/pull/92))

### Other

- *(iqa-cli)* check --decimals through the built program
- *(iqa-cli)* give each file format and the pairing their own file
- *(iqa-cli)* [**breaking**] decode and read color with the gamut crates ([#128](https://github.com/visualcommons/iqa-rs/pull/128))
- say what each metric is for and on what evidence ([#117](https://github.com/visualcommons/iqa-rs/pull/117))
- *(cli)* cover a repeated ExtraSamples tag in TIFF files ([#98](https://github.com/visualcommons/iqa-rs/pull/98))
- test every promised configuration and gate publishing on it ([#77](https://github.com/visualcommons/iqa-rs/pull/77))
- update repository URLs to visualcommons organization

## [1.2.1](https://github.com/visualcommons/iqa-rs/compare/iqa-cli-v1.2.0...iqa-cli-v1.2.1) - 2026-06-10

### Other

- release v0.2.1

## [1.2.0](https://github.com/visualcommons/iqa-rs/compare/iqa-cli-v0.2.0...iqa-cli-v1.2.0) - 2026-06-10

### Added

- *(iw-ssim)* add native IW-SSIM metric (Wang & Li 2011)

## [0.2.0](https://github.com/visualcommons/iqa-rs/releases/tag/iqa-cli-v0.2.0) - 2026-06-09

### Added

- *(cli)* expose all iqa metrics in iqa-cli
- [**breaking**] integrate iqa-cli as a published workspace crate

### Other

- bump version of iqa and iqa-cli to 0.2.0 and update dependencies
