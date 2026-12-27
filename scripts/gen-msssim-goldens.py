#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
# ]
# ///
#
# gen-msssim-goldens.py — a no-dependency cross-check of the MS-SSIM goldens.
#
# The AUTHORITATIVE goldens come from `scripts/gen-msssim-goldens.sh`, which runs
# the original reference `msssim.m` (Wang, Simoncelli & Bovik, "Multiscale
# Structural Similarity for Image Quality Assessment", 2003) under Octave. This
# script is an INDEPENDENT NumPy reimplementation of that same five-scale
# algorithm, written from the paper rather than from the Rust: a different
# language, a separate convolution, and the textbook E[x^2]-E[x]^2 variance form
# (the crate uses the deviation form). It exists so the goldens can be re-derived
# without Octave and so a third implementation has to agree — it prints the
# same goldens.
#
# It reads the committed grayscale PGM fixtures and prints the Rust `GOLDENS`
# table to paste into tests/ms_ssim_reference.rs. The fixtures are the single
# source of truth: this script and the Rust test read the identical .pgm files.
#
#   uv run scripts/gen-msssim-goldens.py
#
# Regenerate the fixtures first if they changed:
#   cargo test --features ms-ssim --test ms_ssim_reference \
#       write_ms_ssim_fixtures -- --ignored

import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 11
SIGMA = 1.5
K1, K2 = 0.01, 0.03
WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "fixtures",
    "ms_ssim",
)

# (case label, reference fixture, distorted fixture) — keep in lockstep with the
# CASES table in tests/ms_ssim_reference.rs.
CASES = [
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
    ("solid_dist", "solid_ref.pgm", "solid_dist.pgm"),
    ("texture_dist", "texture_ref.pgm", "texture_dist.pgm"),
    ("odd_square", "odd_square_ref.pgm", "odd_square_dist.pgm"),
    ("odd_rect", "odd_rect_ref.pgm", "odd_rect_dist.pgm"),
    ("odd_deep", "odd_deep_ref.pgm", "odd_deep_dist.pgm"),
    ("sixteen_bit", "sixteen_bit_ref.pgm", "sixteen_bit_dist.pgm"),
    ("photo_stream", "../photos/stream_ref.pgm", "../photos/stream_dist.pgm"),
    ("photo_fruit", "../photos/fruit_ref.pgm", "../photos/fruit_dist.pgm"),
    ("photo_flower", "../photos/flower_ref.pgm", "../photos/flower_dist.pgm"),
    ("photo_stone", "../photos/stone_ref.pgm", "../photos/stone_dist.pgm"),
]


def read_pgm(path):
    """Reads a binary (P5) PGM into an (h, w) float64 array on a 0..255 scale."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"P5":
        raise ValueError(f"{path}: not a binary PGM")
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
    buf = np.frombuffer(data, dtype=dtype, count=w * h, offset=idx)
    return buf.reshape(h, w) / (maxv / 255.0)


def gaussian_window():
    c = (WINDOW - 1) / 2.0
    ax = np.arange(WINDOW) - c
    xx, yy = np.meshgrid(ax, ax)
    w = np.exp(-(xx**2 + yy**2) / (2 * SIGMA**2))
    return w / w.sum()


def scale_means(a, b, win, c1, c2):
    """Mean full-SSIM and mean contrast-structure over all valid windows."""
    wa = sliding_window_view(a, (WINDOW, WINDOW))
    wb = sliding_window_view(b, (WINDOW, WINDOW))
    mu_a = np.einsum("ijkl,kl->ij", wa, win)
    mu_b = np.einsum("ijkl,kl->ij", wb, win)
    aa = np.einsum("ijkl,kl->ij", wa * wa, win)
    bb = np.einsum("ijkl,kl->ij", wb * wb, win)
    ab = np.einsum("ijkl,kl->ij", wa * wb, win)
    var_a = aa - mu_a * mu_a
    var_b = bb - mu_b * mu_b
    cov = ab - mu_a * mu_b
    luminance = (2 * mu_a * mu_b + c1) / (mu_a * mu_a + mu_b * mu_b + c1)
    cs = (2 * cov + c2) / (var_a + var_b + c2)
    return float((luminance * cs).mean()), float(cs.mean())


def downsample(img):
    """Average each aligned 2x2 block, rounding odd sizes up.

    An odd trailing row/column is averaged with its own mirror image, as
    msssim.m's `imfilter(..., 'symmetric', 'same')` and `1:2:end` do.
    """
    h, w = img.shape
    img = np.pad(img, ((0, h % 2), (0, w % 2)), mode="symmetric")
    return (
        img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2]
    ) / 4.0


def msssim(a, b):
    c1 = (K1 * 255.0) ** 2
    c2 = (K2 * 255.0) ** 2
    win = gaussian_window()
    n = len(WEIGHTS)
    product = 1.0
    for i in range(n):
        full, cs = scale_means(a, b, win, c1, c2)
        term = full if i == n - 1 else cs
        product *= max(term, 1e-12) ** WEIGHTS[i]
        if i < n - 1:
            a, b = downsample(a), downsample(b)
    return product


def score(a, b):
    """Mean score of the planes of two images."""
    return float(np.mean([msssim(x, y) for x, y in zip(a, b)]))


D65 = (0.3127, 0.3290)
D50 = (0.3457, 0.3585)

# (case, red, green, blue, white, bits), where 0 bits means float. The same cases
# as `color_cases` in tests/common/mod.rs. The transfer function is left out:
# this metric scores the samples as they are encoded.
COLOR_CASES = [
    ("p3_10_bit", (0.680, 0.320), (0.265, 0.690), (0.150, 0.060), D65, 10),
    ("bt2020_12_bit", (0.708, 0.292), (0.170, 0.797), (0.131, 0.046), D65, 12),
    ("adobe_16_bit", (0.64, 0.33), (0.21, 0.71), (0.15, 0.06), D65, 16),
    ("prophoto_16_bit", (0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001), D50, 16),
    ("srgb_float", (0.640, 0.330), (0.300, 0.600), (0.150, 0.060), D65, 0),
    ("p3_float", (0.680, 0.320), (0.265, 0.690), (0.150, 0.060), D65, 0),
]

# The weights that BT.709 and BT.2020 print, to four decimals.
PRINTED_LUMA = {
    "bt2020_12_bit": (0.2627, 0.6780, 0.0593),
    "srgb_float": (0.2126, 0.7152, 0.0722),
}


def luma_weights(case, red, green, blue, white):
    """Printed weights, or else the luminances that mix to the white."""
    if case in PRINTED_LUMA:
        return np.array(PRINTED_LUMA[case])
    # One column of (X, Y, Z) per primary, each with Y = 1.
    columns = np.array([(x / y, 1.0, (1 - x - y) / y) for x, y in (red, green, blue)]).T
    x, y = white
    return np.linalg.solve(columns, (x / y, 1.0, (1 - x - y) / y))


def color_planes(path, bits):
    """R, G, and B on a 0..255 scale, made from a 16-bit grayscale fixture.

    Red is the plane, green the plane turned by 180 degrees, blue the plane
    mirrored left to right, as `planes_from_gray` in tests/common/mod.rs.
    """
    gray = np.rint(read_pgm(path) * 257.0).astype(np.uint16)
    if bits:
        signal = (gray >> (16 - bits)) / (2.0**bits - 1.0)
    else:
        # Single precision, as in the Rust test.
        unit = gray.astype(np.float32) / np.float32(65535.0)
        signal = (unit * np.float32(1.25) - np.float32(0.125)).astype(np.float64)
    signal = signal * 255.0
    return [signal, signal[::-1, ::-1], signal[:, ::-1]]


def print_color_goldens():
    """Prints each color case in the Luma and RgbAveraged modes."""
    print("const COLOR_GOLDENS: &[(&str, f64, f64)] = &[")
    ref = os.path.join(FIXTURE_DIR, "sixteen_bit_ref.pgm")
    dist = os.path.join(FIXTURE_DIR, "sixteen_bit_dist.pgm")
    for case, red, green, blue, white, bits in COLOR_CASES:
        a, b = color_planes(ref, bits), color_planes(dist, bits)
        weights = luma_weights(case, red, green, blue, white)
        luma = [sum(w * plane for w, plane in zip(weights, p)) for p in (a, b)]
        print(f'    ("{case}", {score([luma[0]], [luma[1]]):.10f}, {score(a, b):.10f}),')
    print("];")


def main():
    print('// Independent NumPy MS-SSIM reference, scripts/gen-msssim-goldens.py.')
    print("const GOLDENS: &[(&str, f64)] = &[")
    for label, ref, dist in CASES:
        a = read_pgm(os.path.join(FIXTURE_DIR, ref))
        b = read_pgm(os.path.join(FIXTURE_DIR, dist))
        print(f'    ("{label}", {msssim(a, b):.10f}),')
    print("];")
    print_color_goldens()


if __name__ == "__main__":
    sys.exit(main())
