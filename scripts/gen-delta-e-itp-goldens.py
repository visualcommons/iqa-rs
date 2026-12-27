#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#     "numpy==2.5.5",
# ]
# ///
#
# gen-delta-e-itp-goldens.py — fixtures and reference scores of ΔE ITP.
#
# Writes the PPM fixtures in tests/fixtures/delta_e_itp and scores them with
# colour-science (https://www.colour-science.org/), an implementation of ITU-R
# BT.2124 and BT.2100 that is independent of this crate. From samples to score:
#
#   signal = samples / full scale
#   light  = the EOTF of the color, in cd/m²
#   RGB    = light with the primaries of BT.2020, a white other than D65 adapted
#   ICtCp  = colour.models.RGB_to_ICtCp(RGB, "ITU-R BT.2100-2 PQ")
#   dE     = colour.difference.delta_E_ITP(ICtCp_ref, ICtCp_dist)   # per pixel
#   golden = dE.mean()
#
# colour-science has only the first of the two formulas for the system gamma of HLG
# (BT.2100-3, note 5f). For peaks outside 400 to 2000 cd/m² this script passes the
# gamma of the second one, worked out here.
#
# Paste the table into tests/delta_e_itp_reference.rs.
#
#   uv run scripts/gen-delta-e-itp-goldens.py
#
# uv installs the dependencies pinned in the header above. colour-science, the
# reference itself, is not among them: the script downloads its wheel and checks
# the SHA-256 on every run, because uv ignores a hash given in a script header.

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
FIXTURE_DIR = os.path.join(REPO_ROOT, "tests", "fixtures", "delta_e_itp")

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

# --- Fixtures ---------------------------------------------------------------

HUES = np.array(
    [
        [1, 1, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 0.5, 0],
    ]
)


def bands(width, height, darkest):
    """Vertical bands of eight hues, from `darkest` at the top to 1 at the bottom."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    ramp = darkest + (1 - darkest) * y / (height - 1)
    return HUES[x * len(HUES) // width] * ramp[..., None]


def distort(signal, amplitude):
    """Adds a different offset, of up to `amplitude`, to each sample."""
    index = np.arange(signal.size, dtype=np.uint64).reshape(signal.shape)
    noise = (index * 2654435761 % 2**32) / 2**31 - 1
    return np.clip(signal + amplitude * noise, 0, 1)


def fixtures():
    # Every level from black to full scale.
    full = bands(61, 43, 0.0)
    # Bright enough that the pixels keep positive L, M, and S when `Float` moves
    # their dark channels below zero.
    bright = bands(37, 16, 0.85)
    for name, signal in [("full", full), ("bright", bright)]:
        yield f"{name}_ref.ppm", signal
        yield f"{name}_dist.ppm", distort(signal, 0.03)


def write_fixtures():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    for name, signal in fixtures():
        height, width, _ = signal.shape
        samples = np.rint(signal * 65535).astype(">u2")
        with open(os.path.join(FIXTURE_DIR, name), "wb") as f:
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

D65 = np.array([0.3127, 0.3290])
D50 = np.array([0.3457, 0.3585])
BT709 = ([[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]], D65)
P3 = ([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]], D65)
BT2020 = ([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]], D65)
ADOBE = ([[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]], D65)
PROPHOTO = ([[0.7347, 0.2653], [0.1596, 0.8404], [0.0366, 0.0001]], D50)


def to_bt2020(primaries):
    """The matrix from linear RGB with `primaries` to that of BT.2020."""
    chromaticities, white = primaries
    if primaries is BT2020:
        return np.eye(3)
    to_xyz = colour.normalised_primary_matrix(np.array(chromaticities), white)
    adapt = colour.adaptation.matrix_chromatic_adaptation_VonKries(
        colour.xy_to_XYZ(white), colour.xy_to_XYZ(D65), transform="Bradford"
    )
    from_xyz = np.linalg.inv(colour.normalised_primary_matrix(np.array(BT2020[0]), D65))
    return from_xyz @ adapt @ to_xyz


def relative(decode):
    """An SDR color, whose light is relative to the peak luminance."""

    def light(signal, primaries, peak):
        # Negative samples mirror positive ones.
        linear = np.copysign(decode(np.abs(signal)), signal)
        return peak * linear @ to_bt2020(primaries).T

    return light


def power(exponent):
    return relative(lambda v: colour.models.gamma_function(v, exponent))


def bt1886(signal, primaries, peak):
    light = colour.models.eotf_BT1886(signal, L_B=0, L_W=peak)
    return light @ to_bt2020(primaries).T


def pq(signal, primaries, _):
    return colour.models.eotf_BT2100_PQ(signal) @ to_bt2020(primaries).T


def hlg(signal, primaries, peak):
    gamma = None
    if not 400 <= peak <= 2000:
        gamma = 1.2 * 1.111 ** np.log2(peak / 1000)
    scene = colour.models.oetf_inverse_BT2100_HLG(signal) @ to_bt2020(primaries).T
    # Black is zero, which the formula leaves undefined for a gamma below 1.
    light = np.zeros_like(scene)
    lit = scene.any(axis=-1)
    light[lit] = colour.models.ootf_BT2100_HLG(scene[lit], L_W=peak, gamma=gamma)
    return light


srgb = relative(colour.models.eotf_sRGB)

# (case, fixture, primaries, light, peak in cd/m², bits), where 0 bits means float.
# The same cases as in tests/delta_e_itp_reference.rs.
CASES = [
    ("pq_10_bit", "full", BT2020, pq, 10_000, 10),
    ("pq_16_bit_p3", "full", P3, pq, 10_000, 16),
    ("hlg_1000_10_bit", "full", BT2020, hlg, 1000, 10),
    ("hlg_400_12_bit", "full", BT2020, hlg, 400, 12),
    ("hlg_2000_16_bit", "full", BT2020, hlg, 2000, 16),
    ("hlg_4000_10_bit", "full", BT2020, hlg, 4000, 10),
    ("hlg_100_10_bit", "full", BT2020, hlg, 100, 10),
    ("hlg_1000_16_bit_bt709", "full", BT709, hlg, 1000, 16),
    ("srgb_80_8_bit", "full", BT709, srgb, 80, 8),
    ("bt709_100_10_bit", "full", BT709, bt1886, 100, 10),
    ("bt2020_203_12_bit", "full", BT2020, bt1886, 203, 12),
    ("adobe_160_16_bit", "full", ADOBE, power(563 / 256), 160, 16),
    ("prophoto_120_16_bit", "full", PROPHOTO, power(1.8), 120, 16),
    ("linear_1000_16_bit", "full", BT2020, power(1), 1000, 16),
    ("srgb_100_float", "bright", BT709, srgb, 100, 0),
    ("p3_500_float", "bright", P3, srgb, 500, 0),
    ("photo_stream", "../photos/stream", BT709, srgb, 100, 8),
    ("photo_fruit", "../photos/fruit", BT709, srgb, 100, 8),
    ("photo_flower", "../photos/flower", BT709, srgb, 100, 8),
    ("photo_stone", "../photos/stone", BT709, srgb, 100, 8),
]


def ictcp(name, case):
    """ICtCp of the 16-bit fixture `name`, stored as `case` says."""
    _, _, primaries, light, peak, bits = case
    samples = read_fixture(name)
    if bits:
        signal = (samples >> (16 - bits)) / (2.0**bits - 1.0)
    else:
        # Single precision, as in the Rust test. Some samples leave 0..1.
        unit = samples.astype(np.float32) / np.float32(65535.0)
        signal = (unit * np.float32(1.25) - np.float32(0.125)).astype(np.float64)
    rgb = light(signal, primaries, peak)
    # Where L, M, or S is negative, PQ is undefined and the score meaningless.
    lms = rgb @ colour.models.rgb.ictcp.MATRIX_ICTCP_RGB_TO_LMS.T
    assert lms.min() > -1e-9 and lms.max() < 10_000 + 1e-6, case[0]
    return colour.models.RGB_to_ICtCp(rgb, method="ITU-R BT.2100-2 PQ", L_p=10_000)


def main():
    write_fixtures()
    print("// colour-science ΔE ITP reference, scripts/gen-delta-e-itp-goldens.py.")
    print("const GOLDENS: &[(&str, f64)] = &[")
    for case in CASES:
        ref, dist = (ictcp(f"{case[1]}_{side}.ppm", case) for side in ("ref", "dist"))
        score = float(colour.difference.delta_E_ITP(ref, dist).mean())
        assert np.isfinite(score), case[0]
        print(f'    ("{case[0]}", {score:.10f}),')
    print("];")


if __name__ == "__main__":
    sys.exit(main())
