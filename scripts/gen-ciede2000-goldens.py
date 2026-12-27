#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#     "numpy==2.5.5",
# ]
# ///
#
# gen-ciede2000-goldens.py — authoritative cross-check of the CIEDE2000 goldens.
#
# Computes the mean CIEDE2000 (ΔE₀₀) over the committed sRGB PPM fixtures using
# colour-science (https://www.colour-science.org/), the de-facto reference for
# color science in Python. The pipeline is the crate's:
#
#   RGB  = sample / 255 (or / 65535)             # normalize
#   XYZ  = sRGB EOTF, then an sRGB→XYZ matrix (D65)
#   Lab  = colour.XYZ_to_Lab(XYZ, white)         # XYZ→CIELAB
#   dE   = colour.difference.delta_E_CIE2000(Lab_ref, Lab_dist)   # per pixel
#   golden = dE.mean()
#
# It prints two tables, because the matrix and white point are published at
# different precisions and the crate and colour-science picked different ones:
#
#   GOLDENS              colour-science as it ships: the four-decimal matrix of
#                        IEC 61966-2-1 and the white of xy = (0.3127, 0.3290).
#   GOLDENS_SAME_MATRIX  the same colour-science functions given the crate's
#                        seven-decimal matrix and D65 = (0.95047, 1, 1.08883), so
#                        nothing but the arithmetic can differ.
#
# A third table, COLOR_GOLDENS, scores the 16-bit fixture as other color spaces and
# bit depths. colour-science derives each matrix from the chromaticities, adapts
# the white to D65 with its Bradford transform, and decodes the samples.
#
# Reads the committed binary (P6) PPM fixtures; the Rust test reads the identical
# files. Paste the tables into tests/ciede2000_reference.rs.
#
#   uv run scripts/gen-ciede2000-goldens.py
#
# uv installs the dependencies pinned in the header above. colour-science, the
# reference itself, is not among them: the script downloads its wheel and checks
# the SHA-256 on every run, because uv ignores a hash given in a script header.
#
# Regenerate the fixtures first if they changed:
#   cargo test --features ciede2000 --test ciede2000_reference \
#       write_ciede2000_fixtures -- --ignored

import atexit
import hashlib
import io
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COLOUR_URL = (
    "https://files.pythonhosted.org/packages/6d/9e/"
    "ce54e33f383d7e1432be9fb39557477779ccb155c60033c491609936dacf/"
    "colour_science-0.4.7-py3-none-any.whl"
)
COLOUR_SHA256 = "fe2383d86e507fc11a4b5206ff31a7399031e0dce527e22ec06eeb491d45d9a7"


def import_colour():
    """Imports colour-science from its wheel, whose SHA-256 is checked on every run.

    Only the wheel is kept between runs. It is unpacked afresh each time, so an
    edited or half-written copy of the package is never imported.
    """
    ref_dir = os.environ.get(
        "IQA_REF_ORACLE_DIR", os.path.join(REPO_ROOT, "target", "ref-oracle")
    )
    path = os.path.join(ref_dir, os.path.basename(COLOUR_URL))
    if not os.path.exists(path):
        os.makedirs(ref_dir, exist_ok=True)
        urllib.request.urlretrieve(COLOUR_URL, path)
    with open(path, "rb") as f:
        wheel = f.read()
    got = hashlib.sha256(wheel).hexdigest()
    if got != COLOUR_SHA256:
        sys.exit(
            f"error: {path} has SHA-256 {got}, expected {COLOUR_SHA256}\n"
            f"       (from {COLOUR_URL}); delete the file to download it again"
        )
    # A pure-Python wheel is a zip of its packages.
    site = tempfile.mkdtemp(prefix="colour-science-", dir=ref_dir)
    atexit.register(shutil.rmtree, site, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(wheel)).extractall(site)
    sys.path.insert(0, site)
    import colour

    return colour


colour = import_colour()

FIXTURE_DIR = os.path.join(
    REPO_ROOT,
    "tests",
    "fixtures",
    "ciede2000",
)

# (case label, reference fixture, distorted fixture) — keep in lockstep with the
# CASES table in tests/ciede2000_reference.rs.
CASES = [
    ("gradient_lo", "gradient_ref.ppm", "gradient_lo.ppm"),
    ("gradient_hi", "gradient_ref.ppm", "gradient_hi.ppm"),
    ("solid_dist", "solid_ref.ppm", "solid_dist.ppm"),
    ("chroma_dist", "chroma_ref.ppm", "chroma_dist.ppm"),
    ("odd_rect", "odd_rect_ref.ppm", "odd_rect_dist.ppm"),
    ("sixteen_bit", "sixteen_bit_ref.ppm", "sixteen_bit_dist.ppm"),
    ("photo_stream", "../photos/stream_ref.ppm", "../photos/stream_dist.ppm"),
    ("photo_fruit", "../photos/fruit_ref.ppm", "../photos/fruit_dist.ppm"),
    ("photo_flower", "../photos/flower_ref.ppm", "../photos/flower_dist.ppm"),
    ("photo_stone", "../photos/stone_ref.ppm", "../photos/stone_dist.ppm"),
]

# SRGB_TO_XYZ and D65_* of src/ciede2000.rs. colour-science takes a white as
# chromaticities and restores Y = 1, so (X, Y, Z) / (X + Y + Z) is the same white.
CRATE_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
CRATE_WHITE_XY = np.array([0.95047, 1.0]) / (0.95047 + 1.0 + 1.08883)


def read_ppm(path):
    """Reads a binary (P6) PPM into an (h, w, 3) float64 array in 0..1."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"P6":
        raise ValueError(f"{path}: not a binary PPM")
    idx = 2
    fields = []
    while len(fields) < 3:
        while idx < len(data) and data[idx] in b" \t\n\r":
            idx += 1
        if data[idx : idx + 1] == b"#":
            while data[idx] not in b"\n":
                idx += 1
            continue
        start = idx
        while data[idx] not in b" \t\n\r":
            idx += 1
        fields.append(int(data[start:idx]))
    w, h, maxv = fields
    idx += 1  # exactly one whitespace byte follows maxval
    dtype = np.dtype(">u2") if maxv > 255 else np.dtype(np.uint8)
    buf = np.frombuffer(data, dtype=dtype, count=w * h * 3, offset=idx)
    return buf.reshape(h, w, 3) / maxv


def published_lab(rgb):
    """CIELAB with colour-science's own sRGB matrix and D65 white."""
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(rgb))


def same_matrix_lab(rgb):
    """CIELAB with the matrix and white of src/ciede2000.rs."""
    linear = colour.models.eotf_sRGB(rgb)
    return colour.XYZ_to_Lab(linear @ CRATE_RGB_TO_XYZ.T, CRATE_WHITE_XY)


def mean_ciede2000(ref, dist, to_lab):
    """Mean ΔE₀₀ between two (h, w, 3) sRGB arrays in 0..1, via colour-science."""
    return float(colour.difference.delta_E_CIE2000(to_lab(ref), to_lab(dist)).mean())


D65 = np.array([0.3127, 0.3290])
D50 = np.array([0.3457, 0.3585])
P3 = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]
BT709 = [[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]]


def power(exponent):
    return lambda v: colour.models.gamma_function(v, exponent)


# (case, primaries, white, transfer function, bits), where 0 bits means float. The
# same cases as `color_cases` in tests/common/mod.rs.
COLOR_CASES = [
    ("p3_10_bit", P3, D65, colour.models.eotf_sRGB, 10),
    (
        "bt2020_12_bit",
        [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
        D65,
        colour.models.oetf_inverse_BT709,
        12,
    ),
    ("adobe_16_bit", [[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]], D65, power(563 / 256), 16),
    (
        "prophoto_16_bit",
        [[0.7347, 0.2653], [0.1596, 0.8404], [0.0366, 0.0001]],
        D50,
        power(1.8),
        16,
    ),
    ("srgb_float", BT709, D65, colour.models.eotf_sRGB, 0),
    ("p3_float", P3, D65, colour.models.eotf_sRGB, 0),
]


def color_lab(path, case):
    """CIELAB under D65 of the 16-bit fixture `path`, stored as `case` says."""
    name, primaries, white, decode, bits = case
    samples = np.rint(read_ppm(path) * 65535.0).astype(np.uint16)
    if bits:
        signal = (samples >> (16 - bits)) / (2.0**bits - 1.0)
    else:
        # Single precision, as in the Rust test. Some samples leave 0..1.
        unit = samples.astype(np.float32) / np.float32(65535.0)
        signal = (unit * np.float32(1.25) - np.float32(0.125)).astype(np.float64)
    # Negative samples mirror positive ones.
    linear = np.copysign(decode(np.abs(signal)), signal)
    if name == "srgb_float":
        # sRGB keeps the matrix and white the crate prints for it.
        return colour.XYZ_to_Lab(linear @ CRATE_RGB_TO_XYZ.T, CRATE_WHITE_XY)
    to_xyz = colour.normalised_primary_matrix(np.array(primaries), white)
    adapt = colour.adaptation.matrix_chromatic_adaptation_VonKries(
        colour.xy_to_XYZ(white), colour.xy_to_XYZ(D65), transform="Bradford"
    )
    return colour.XYZ_to_Lab(linear @ (adapt @ to_xyz).T, D65)


def print_color_goldens():
    print("const COLOR_GOLDENS: &[(&str, f64)] = &[")
    ref = os.path.join(FIXTURE_DIR, "sixteen_bit_ref.ppm")
    dist = os.path.join(FIXTURE_DIR, "sixteen_bit_dist.ppm")
    for case in COLOR_CASES:
        delta = colour.difference.delta_E_CIE2000(color_lab(ref, case), color_lab(dist, case))
        print(f'    ("{case[0]}", {float(delta.mean()):.10f}),')
    print("];")


def main():
    print("// colour-science CIEDE2000 reference, scripts/gen-ciede2000-goldens.py.")
    for name, to_lab in [
        ("GOLDENS", published_lab),
        ("GOLDENS_SAME_MATRIX", same_matrix_lab),
    ]:
        print(f"const {name}: &[(&str, f64)] = &[")
        for label, ref, dist in CASES:
            a = read_ppm(os.path.join(FIXTURE_DIR, ref))
            b = read_ppm(os.path.join(FIXTURE_DIR, dist))
            print(f'    ("{label}", {mean_ciede2000(a, b, to_lab):.10f}),')
        print("];")
    print_color_goldens()


if __name__ == "__main__":
    sys.exit(main())
