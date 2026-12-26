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


def main():
    print('// Independent NumPy MS-SSIM reference, scripts/gen-msssim-goldens.py.')
    print("const GOLDENS: &[(&str, f64)] = &[")
    for label, ref, dist in CASES:
        a = read_pgm(os.path.join(FIXTURE_DIR, ref))
        b = read_pgm(os.path.join(FIXTURE_DIR, dist))
        print(f'    ("{label}", {msssim(a, b):.10f}),')
    print("];")


if __name__ == "__main__":
    sys.exit(main())
