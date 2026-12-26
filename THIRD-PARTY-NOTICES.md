# Third-Party Notices

The `iqa` crate itself is licensed under **MIT OR Apache-2.0** (see `LICENSE-MIT` and
`LICENSE-APACHE`), with one exception: the `psnr-hvs-m` feature, which is off by default,
is a port of code that may not be the basis of a commercial product without its authors'
permission. See [PSNR-HVS-M](#psnr-hvs-m-psnrhvsmm) below.

When built with the `ssimulacra2` and/or `butteraugli` features (both on by default), `iqa`
compiles and statically links vendored native C/C++ libraries. The published crate therefore
**bundles and redistributes** the third-party components listed below, each under its own
license. This file collects their copyright notices so downstream redistributors — including
of compiled binaries, where these licenses require reproducing the notice in accompanying
materials — have them in one place.

The full, verbatim license text of each component ships alongside its sources under
`third_party/<component>/` (paths given per entry). Pure-Rust metrics (`psnr`, `ssim`,
`dssim`, `ms-ssim`, `iw-ssim`, `psnr-hvs-m`, `ciede2000`, `delta-e-itp`) link none of this
native code.
`iw-ssim` does contain Rust code ported from matlabPyrTools, and `psnr-hvs-m` code ported
from `psnrhvsm.m`; the full notices of both are in the last two entries below.

> Note: the lcms2 submodule also contains GPL-3.0 plugins and IJG-licensed utilities, but
> these are excluded from the published package (`Cargo.toml` `exclude`) and are never
> compiled by `build.rs` — only `third_party/lcms2/src/*.c` is built. They are not
> redistributed and so are not listed here.

---

## ssimulacra2

- Upstream: <https://github.com/cloudinary/ssimulacra2>
- License: BSD-3-Clause
- Bundled license text: `third_party/ssimulacra2/LICENSE`
- Additional patent grant from Cloudinary: `third_party/ssimulacra2/PATENTS`

```
Copyright (c) Cloudinary.
All rights reserved.
```

## libjxl (JPEG XL) subset

Used by both `ssimulacra2` and `butteraugli`. The shared subset is vendored inside the
ssimulacra2 submodule (`third_party/ssimulacra2/src/lib/`); the few additional files that the
`butteraugli` metric needs are hand-vendored under `third_party/butteraugli/` (extracted from
libjxl; see that directory's `README.md`).

- Upstream: <https://github.com/libjxl/libjxl>
- License: BSD-3-Clause
- Bundled license text: `third_party/ssimulacra2/src/lib/LICENSE` and
  `third_party/butteraugli/LICENSE`

```
Copyright (c) the JPEG XL Project Authors.
All rights reserved.
```

## APNG Disassembler (apngdis)

Vendored within the libjxl subset at `third_party/ssimulacra2/src/lib/extras/`.

- Upstream: <http://apngdis.sourceforge.net>
- License: Zlib
- Bundled license text: `third_party/ssimulacra2/src/lib/extras/LICENSE.apngdis`

```
APNG Disassembler 2.8
Copyright (c) 2010-2015 Max Stepin
maxst at users.sourceforge.net
```

This product includes software based in part on APNG Disassembler by Max Stepin.

## Highway

- Upstream: <https://github.com/google/highway>
- License: Apache-2.0 (the project is also available under BSD-3-Clause)
- Bundled license text: `third_party/highway/LICENSE` (Apache-2.0),
  `third_party/highway/LICENSE-BSD3` (BSD-3-Clause)

```
Copyright (c) the Highway Project Authors.
All rights reserved.
```

Highway is vendored unmodified and ships no `NOTICE` file.

## Little CMS (lcms2)

- Upstream: <https://github.com/mm2/Little-CMS>
- License: MIT
- Bundled license text: `third_party/lcms2/LICENSE`; contributor list: `third_party/lcms2/AUTHORS`

```
MIT License

Copyright (c) 2023 Marti Maria Saguer
```

## matlabPyrTools

The Laplacian pyramid in `src/iw_ssim.rs` (the `iw-ssim` feature, on by default) is a Rust port
of `buildLpyr` and the filter and edge handling it uses. No matlabPyrTools source file is
bundled, so the full license text is reproduced here.

- Upstream: <https://github.com/LabForComputationalVision/matlabPyrTools>
- License: MIT

```
The MIT License (MIT)

Copyright (c) 2015 LabForComputationalVision

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PSNR-HVS-M (psnrhvsm.m)

`src/psnr_hvs_m.rs` (the `psnr-hvs-m` feature, **off by default**) is a Rust port of
`psnrhvsm.m` and contains its two coefficient tables, as does the development script
`scripts/gen-psnrhvs-goldens.py`. `psnrhvsm.m` itself is not bundled.

**Its license is not permissive.** It allows educational and research use, and requires the
authors' permission before the code is used, rewritten, or adapted as the basis of a
commercial product. Builds without the feature contain none of this code. The published
source package does contain both files.

- Upstream: <https://www.ponomarenko.info/psnrhvsm.htm>
- License: custom, reproduced here in full

```
Copyright(c) 2006 Nikolay Ponomarenko
All Rights Reserved

Homepage: http://ponomarenko.info, E-mail: nikolay{}ponomarenko.info

Permission to use, copy, or modify this software and its documentation
for educational and research purposes only and without fee is hereby
granted, provided that this copyright notice and the original authors'
names appear on all copies and supporting documentation. This program
shall not be used, rewritten, or adapted as the basis of a commercial
software or hardware product without first obtaining permission of the
authors. The authors make no representations about the suitability of
this software for any purpose. It is provided "as is" without express
or implied warranty.
```
