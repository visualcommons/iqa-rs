#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "numpy==2.5.5",
#     "scipy==1.18.1",
#     "torch==2.16.0",
#     "torchvision==0.29.2",
#     "tqdm==4.70.2",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# ///
#
# gen-cvvdp-goldens.py — fixtures and reference scores of CVVDP.
#
# Writes the PPM fixtures in tests/fixtures/cvvdp and scores them with the AUTHORS'
# code, ColorVideoVDP 0.5.8 (https://github.com/gfxdisp/ColorVideoVDP), on the CPU.
# Paste the tables into tests/cvvdp_reference.rs.
#
#   uv run scripts/gen-cvvdp-goldens.py
#
# Each case is scored twice: as published, in single precision, and with `torch.float32`
# and the default type of PyTorch replaced by double precision. Nothing else is changed.
#
# With `--csf` it writes src/cvvdp/csf_lut.rs instead, from the table of that code:
#
#   uv run scripts/gen-cvvdp-goldens.py --csf
#
# uv installs the dependencies pinned in the header above. ColorVideoVDP, the reference
# itself, is not among them: the script downloads its wheel, whose files are those of the
# tag v0.5.8, and checks the SHA-256 on every run.

import atexit
import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import types
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_DIR = os.path.join(REPO_ROOT, "tests", "fixtures", "cvvdp")
CSF_PATH = os.path.join(REPO_ROOT, "src", "cvvdp", "csf_lut.rs")

WHEEL_URL = (
    "https://files.pythonhosted.org/packages/ec/31/"
    "74e98d32b349a47fa4784258812557e26646f5fd4fd8699125ef90a7acb6/"
    "cvvdp-0.5.8-py3-none-any.whl"
)
WHEEL_SHA256 = "fd42c6804ef78819b9248e015cb4cd057068311fe8d29c9156b996ab0dbec47c"


def unpack_wheel():
    """Unpacks the wheel afresh and returns the directory of the package `pycvvdp`."""
    ref_dir = os.environ.get(
        "IQA_REF_ORACLE_DIR", os.path.join(REPO_ROOT, "target", "ref-oracle")
    )
    path = os.path.join(ref_dir, os.path.basename(WHEEL_URL))
    if not os.path.exists(path):
        os.makedirs(ref_dir, exist_ok=True)
        urllib.request.urlretrieve(WHEEL_URL, path)
    with open(path, "rb") as f:
        wheel = f.read()
    got = hashlib.sha256(wheel).hexdigest()
    if got != WHEEL_SHA256:
        sys.exit(
            f"error: {path} has SHA-256 {got}, expected {WHEEL_SHA256}\n"
            f"       (from {WHEEL_URL}); delete the file to download it again"
        )
    site = tempfile.mkdtemp(prefix="cvvdp-", dir=ref_dir)
    atexit.register(shutil.rmtree, site, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(wheel)).extractall(site)
    return os.path.join(site, "pycvvdp")


PACKAGE = unpack_wheel()


def data(name):
    with open(os.path.join(PACKAGE, "vvdp_data", name), encoding="utf-8") as f:
        return json.load(f)


# --- Sensitivity table --------------------------------------------------------

CSF_HEAD = """\
//! The contrast sensitivity function of ColorVideoVDP, castleCSF, as a table.
//!
//! Written by `scripts/gen-cvvdp-goldens.py --csf` from `csf_lut_weber_fixed_size.json`
//! of ColorVideoVDP, which is under the MIT license in `THIRD-PARTY-NOTICES.md`. Do not
//! edit it by hand.
"""

CSF_LUMINANCE = """
/// Background luminance of each row of [`LOG_SENSITIVITY`], in cd/m². Their logarithms are
/// evenly spaced.
#[rustfmt::skip]
pub(super) static LUMINANCE: [f64; 32] = [
"""

CSF_FREQUENCY = """
/// Spatial frequency of each column of [`LOG_SENSITIVITY`], in cycles per degree.
#[rustfmt::skip]
pub(super) static FREQUENCY: [f64; 32] = [
"""

CSF_SENSITIVITY = """
/// `log10` of the sensitivity of each channel to patterns that do not change over time:
/// achromatic, red-green, and violet-yellow.
#[rustfmt::skip]
pub(super) static LOG_SENSITIVITY: [[[f64; 32]; 32]; 3] = [
"""


def write_csf():
    table = data("csf_lut_weber_fixed_size.json")
    with open(CSF_PATH, "w", encoding="utf-8") as f:
        f.write(CSF_HEAD)
        for head, key in [(CSF_LUMINANCE, "L_bkg"), (CSF_FREQUENCY, "rho")]:
            f.write(head)
            f.writelines(f"    {float(v)!r},\n" for v in table[key])
            f.write("];\n")
        f.write(CSF_SENSITIVITY)
        for channel in ["o0_c1", "o0_c2", "o0_c3"]:
            f.write("    [\n")
            for row in table[channel]:
                f.write("        [" + ", ".join(repr(float(v)) for v in row) + "],\n")
            f.write("    ],\n")
        f.write("];\n")


if sys.argv[1:] == ["--csf"]:
    write_csf()
    sys.exit()

import numpy as np  # noqa: E402
import torch  # noqa: E402

# --- Fixtures -----------------------------------------------------------------


def picture(width, height):
    """Ramps from black to full scale in each channel, in different directions, with
    texture, and black and white areas."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    u, v = x / (width - 1), y / (height - 1)
    ramps = np.stack([u, v, 0.5 * (1 - u + v)], axis=-1)
    c = np.arange(3)
    texture = 0.12 * np.sin(1.9 * x[..., None] + c) * np.cos(1.3 * y)[..., None]
    area = np.zeros((height, width, 1))
    kind = (x // 11 + y // 9) % 9
    area[kind == 0] = -0.6
    area[kind == 5] = 0.4
    return np.clip(ramps + texture + area, 0, 1)


def distort(signal):
    """Moves the picture by a pixel, and lowers its contrast and adds noise."""
    index = np.arange(signal.size, dtype=np.uint64).reshape(signal.shape)
    noise = (index * 2654435761 % 2**32) / 2**32 - 0.5
    moved = np.concatenate([signal[:, 1:], signal[:, -1:]], axis=1)
    return np.clip(0.01 + 0.96 * (0.7 * signal + 0.3 * moved) + 0.04 * noise, 0, 1)


# Several bands with odd sizes, one band and the rest, and only the rest.
SIZES = [("full", 97, 75), ("small", 9, 5), ("tiny", 2, 3)]


def write_fixtures():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    for name, width, height in SIZES:
        reference = picture(width, height)
        for side, signal in [("ref", reference), ("dist", distort(reference))]:
            samples = np.rint(signal * 65535).astype(">u2")
            with open(os.path.join(FIXTURE_DIR, f"{name}_{side}.ppm"), "wb") as f:
                f.write(f"P6\n{width} {height}\n65535\n".encode())
                f.write(samples.tobytes())


def read_fixture(name):
    """The samples of a binary PPM, scaled to 16 bits if it has 8."""
    with open(os.path.join(FIXTURE_DIR, name), "rb") as f:
        magic, size, maximum = (f.readline() for _ in range(3))
        assert magic == b"P6\n" and maximum in (b"255\n", b"65535\n"), name
        width, height = map(int, size.split())
        samples = np.frombuffer(f.read(), dtype=np.uint8 if maximum == b"255\n" else ">u2")
        return samples.reshape(height, width, 3) * np.uint16(65535 // int(maximum))


# --- Reference ----------------------------------------------------------------


def import_reference():
    """Imports the modules of the metric without `pycvvdp/__init__.py`, which wants the
    libraries that read videos."""
    package = types.ModuleType("pycvvdp")
    package.__path__ = [PACKAGE]
    sys.modules["pycvvdp"] = package
    import pycvvdp.cvvdp_metric as metric
    import pycvvdp.display_model as display

    logging.disable(logging.CRITICAL)
    return metric, display


metric, display = import_reference()


def use_double_precision():
    """Makes the modules of the metric find double precision as `torch.float32`."""

    class Double(types.ModuleType):
        def __getattr__(self, name):
            return torch.float64 if name == "float32" else getattr(torch, name)

    double = Double("torch")
    torch.set_default_dtype(torch.float64)
    for name, module in list(sys.modules.items()):
        if name.startswith("pycvvdp.") and hasattr(module, "torch"):
            module.torch = double


def named(name):
    return lambda: {"display_name": name}


def custom(space, eotf, peak, contrast, ambient, reflectivity, ppd):
    # Made for each run, because the display keeps matrices of the default precision.
    return lambda: {
        "display_photometry": display.vvdp_display_photo_eotf(
            peak, contrast, space, eotf, ambient, reflectivity
        ),
        "display_geometry": display.vvdp_display_geometry((1000, 1000), ppd=ppd),
    }


P3 = "Display P3 Apple"
BT2020 = "BT.2020-linear"

# (case, fixture, display, peak that linear samples are relative to, bits), where 0 bits
# means float. The same cases as in tests/cvvdp_reference.rs.
CASES = [
    ("4k_8_bit", "full", named("standard_4k"), 1, 8),
    ("4k_float", "full", named("standard_4k"), 1, 0),
    ("4k_small", "small", named("standard_4k"), 1, 16),
    ("4k_tiny", "tiny", named("standard_4k"), 1, 16),
    ("hdr_pq_10_bit", "full", named("standard_hdr_pq"), 1, 10),
    ("hdr_pq_small", "small", named("standard_hdr_pq"), 1, 10),
    ("hdr_hlg_10_bit", "full", named("standard_hdr_hlg"), 1, 10),
    ("hdr_linear_float", "full", named("standard_hdr_linear"), 2000, 0),
    ("hdr_linear_dark_16_bit", "full", named("standard_hdr_linear_dark"), 400, 16),
    ("p3_500_12_bit", "full", custom(P3, "sRGB", 500, 2000, 100, 0.01, 60), 1, 12),
    ("bt2020_203_10_bit", "full", custom(BT2020, "2.4", 203, 1e3, 5, 0.005, 40), 1, 10),
    ("gamma_100_8_bit", "full", custom("BT.709", "2.2", 100, 100, 0, 0.005, 5), 1, 8),
    ("hlg_800_12_bit", "full", custom(BT2020, "HLG", 800, 1e5, 0, 0.005, 200), 1, 12),
    ("linear_black_float", "full", custom("BT.709", "linear", 300, 50, 500, 0.02, 30), 300, 0),
    # Every band there can be. The first is far above the frequencies of the table.
    ("dense_16_bit", "full", custom("BT.709", "sRGB", 200, 1e3, 0, 0.005, 5000), 1, 16),
    ("photo_stream", "../photos/stream", named("standard_4k"), 1, 8),
    ("photo_fruit", "../photos/fruit", named("standard_4k"), 1, 8),
    ("photo_flower", "../photos/flower", named("standard_4k"), 1, 8),
    ("photo_stone", "../photos/stone", named("standard_4k"), 1, 8),
]

# Every curve with every set of primaries that both programs have the same matrix for. The
# peak is one for which the system gamma of HLG depends on the room.
SPACES = [("bt709", "BT.709"), ("bt2020", BT2020), ("p3", P3)]
EOTFS = ["sRGB", "PQ", "HLG", "linear", "2.2", "2.4", "1.8"]
COMBINATIONS = [
    (
        f"{name}_{eotf.lower()}",
        "full",
        custom(space, eotf, 1500, 1e4, 50, 0.01, 60),
        1000 if eotf == "linear" else 1,
        10,
    )
    for name, space in SPACES
    for eotf in EOTFS
]

# Spaces of the original for which `iqa` derives the matrix to CIE XYZ from the
# chromaticities of red, green, blue, and white.
D65, D50 = (0.3127, 0.3290), (0.3457, 0.3585)
DERIVED = [
    ("adobe_rgb_2.2", "Adobe RGB (1998)", "2.2", [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65]),
    ("adobe_rgb_hlg", "Adobe RGB (1998)", "HLG", [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65]),
    (
        "prophoto_rgb_1.8",
        "ProPhoto RGB",
        "1.8",
        [(0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), D50],
    ),
]


def derived_matrix(chromaticities):
    """The matrix from linear RGB to CIE XYZ (SMPTE RP 177)."""
    x, y = np.array(chromaticities).T
    columns = np.stack([x / y, np.ones(4), (1 - x - y) / y])
    amounts = np.linalg.solve(columns[:, :3], columns[:, 3])
    return (columns[:, :3] * amounts).tolist()


def derived(space, eotf, chromaticities):
    """A display of the original whose matrix is replaced by the derived one."""
    make = custom(space, eotf, 300, 1e3, 20, 0.005, 60)

    def shown():
        parts = make()
        if chromaticities:
            parts["display_photometry"].rgb2xyz_list = derived_matrix(chromaticities)
        return parts

    return shown


def signal(name, peak, bits):
    """The samples of a fixture as the Rust test stores them, at full scale 1."""
    samples = read_fixture(name)
    if bits:
        values = (samples >> (16 - bits)) / (2.0**bits - 1.0)
    else:
        # Single precision, as in the Rust test. Some samples leave 0..1.
        unit = samples.astype(np.float32) / np.float32(65535.0)
        values = (unit * np.float32(1.25) - np.float32(0.125)).astype(np.float64)
    return torch.tensor(values * peak, dtype=torch.get_default_dtype())


def score(fixture, shown, peak, bits):
    distorted, reference = (
        signal(f"{fixture}_{side}.ppm", peak, bits) for side in ("dist", "ref")
    )
    cvvdp = metric.cvvdp(device=torch.device("cpu"), quiet=True, **shown())
    return cvvdp.predict(distorted, reference, dim_order="HWC")[0].item()


def main():
    write_fixtures()
    # Linear samples are relative to 1000 cd/m² here.
    presets = [
        (name, "full", named(name), 1000 if "linear" in name else 1, 10)
        for name in data("display_models.json")
    ]
    tables = [("GOLDENS", CASES), ("COMBINATIONS", COMBINATIONS), ("DISPLAYS", presets)]
    single = [[score(*case[1:]) for case in cases] for _, cases in tables]
    use_double_precision()
    print("// ColorVideoVDP 0.5.8, scripts/gen-cvvdp-goldens.py.")
    for (table, cases), singles in zip(tables, single):
        print(f"const {table}: &[(&str, f64, f64)] = &[")
        for case, one in zip(cases, singles):
            print(f'    ("{case[0]}", {one:.7f}, {score(*case[1:]):.12f}),')
        print("];")
    print("const DERIVED: &[(&str, f64, f64)] = &[")
    for name, space, eotf, chromaticities in DERIVED:
        own, replaced = (
            score("full", derived(space, eotf, c), 1, 10) for c in (None, chromaticities)
        )
        print(f'    ("{name}", {own:.12f}, {replaced:.12f}),')
    print("];")


if __name__ == "__main__":
    main()
