#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
# ]
# ///
#
# gen-psnrhvs-goldens.py — a no-dependency cross-check of the PSNR-HVS-M goldens.
#
# The AUTHORITATIVE goldens come from `scripts/gen-psnrhvs-goldens.sh`, which runs
# the original reference `psnrhvsm.m` (Ponomarenko et al. 2007) under Octave. This
# script is an INDEPENDENT NumPy reimplementation of that same algorithm (its
# CSFCof/MaskCof tables, its maskeff with the N-1 sample variance MATLAB's `var`
# uses, its DC-exempt masking threshold, and the 255^2/MSE dB conversion), written
# separately from both the Rust and the .m. It exists so the goldens can be
# re-derived without Octave and so a third implementation has to agree — it
# prints the same goldens.
#
# It reads the committed grayscale PGM fixtures and prints the Rust `GOLDENS`
# table to paste into tests/psnr_hvs_m_reference.rs.
#
#   uv run scripts/gen-psnrhvs-goldens.py
#
# Regenerate the fixtures first if they changed:
#   cargo test --features psnr-hvs-m --test psnr_hvs_m_reference \
#       write_psnr_hvs_m_fixtures -- --ignored

import os
import sys

import numpy as np

BLOCK = 8
STEP = 8

# CSFCof and MaskCof from the reference psnrhvsm.m, [row][col].
CSF_COF = np.array(
    [
        [1.608443, 2.339554, 2.573509, 1.608443, 1.072295, 0.643377, 0.504610, 0.421887],
        [2.144591, 2.144591, 1.838221, 1.354478, 0.989811, 0.443708, 0.428918, 0.467911],
        [1.838221, 1.979622, 1.608443, 1.072295, 0.643377, 0.451493, 0.372972, 0.459555],
        [1.838221, 1.513829, 1.169777, 0.887417, 0.504610, 0.295806, 0.321689, 0.415082],
        [1.429727, 1.169777, 0.695543, 0.459555, 0.378457, 0.236102, 0.249855, 0.334222],
        [1.072295, 0.735288, 0.467911, 0.402111, 0.317717, 0.247453, 0.227744, 0.279729],
        [0.525206, 0.402111, 0.329937, 0.295806, 0.249855, 0.212687, 0.214459, 0.254803],
        [0.357432, 0.279729, 0.270896, 0.262603, 0.229778, 0.257351, 0.249855, 0.259950],
    ]
)
MASK_COF = np.array(
    [
        [0.390625, 0.826446, 1.000000, 0.390625, 0.173611, 0.062500, 0.038447, 0.026874],
        [0.694444, 0.694444, 0.510204, 0.277008, 0.147929, 0.029727, 0.027778, 0.033058],
        [0.510204, 0.591716, 0.390625, 0.173611, 0.062500, 0.030779, 0.021004, 0.031888],
        [0.510204, 0.346021, 0.206612, 0.118906, 0.038447, 0.013212, 0.015625, 0.026015],
        [0.308642, 0.206612, 0.073046, 0.031888, 0.021626, 0.008417, 0.009426, 0.016866],
        [0.173611, 0.081633, 0.033058, 0.024414, 0.015242, 0.009246, 0.007831, 0.011815],
        [0.041649, 0.024414, 0.016437, 0.013212, 0.009426, 0.006830, 0.006944, 0.009803],
        [0.019290, 0.011815, 0.011080, 0.010412, 0.007972, 0.010000, 0.009426, 0.010203],
    ]
)

FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "fixtures",
    "psnr_hvs_m",
)

CASES = [
    ("gradient_lo", "gradient_ref.pgm", "gradient_lo.pgm"),
    ("gradient_hi", "gradient_ref.pgm", "gradient_hi.pgm"),
    ("solid_dist", "solid_ref.pgm", "solid_dist.pgm"),
    ("texture_dist", "texture_ref.pgm", "texture_dist.pgm"),
    ("odd_rect", "odd_rect_ref.pgm", "odd_rect_dist.pgm"),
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


def dct_basis():
    """8x8 orthonormal DCT-II basis C, so dct2(block) = C @ block @ C.T."""
    n = BLOCK
    k = np.arange(n).reshape(n, 1)
    x = np.arange(n).reshape(1, n)
    c = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    alpha = np.full((n, 1), np.sqrt(2.0 / n))
    alpha[0, 0] = np.sqrt(1.0 / n)
    return alpha * c


C = dct_basis()


def dct2(block):
    return C @ block @ C.T


def vari(arr):
    # var with the N-1 (sample) denominator, times N — exactly MATLAB var()*len.
    flat = arr.ravel()
    return float(np.var(flat, ddof=1) * flat.size)


def maskeff(z, zdct):
    m = float(np.sum((zdct**2) * MASK_COF)) - (zdct[0, 0] ** 2) * MASK_COF[0, 0]
    pop = vari(z)
    if pop != 0.0:
        quads = vari(z[0:4, 0:4]) + vari(z[0:4, 4:8]) + vari(z[4:8, 4:8]) + vari(z[4:8, 0:4])
        pop = quads / pop
    return np.sqrt(m * pop) / 32.0


def masked_mse(a, b):
    """Mean masked, CSF-weighted squared error of one plane."""
    h, w = a.shape
    s1 = 0.0
    num = 0
    y = 0
    while y + BLOCK <= h:
        x = 0
        while x + BLOCK <= w:
            ablk = a[y : y + BLOCK, x : x + BLOCK]
            bblk = b[y : y + BLOCK, x : x + BLOCK]
            adct = dct2(ablk)
            bdct = dct2(bblk)
            mask = max(maskeff(ablk, adct), maskeff(bblk, bdct))
            for k in range(BLOCK):
                for l in range(BLOCK):
                    u = abs(adct[k, l] - bdct[k, l])
                    if k != 0 or l != 0:
                        thr = mask / MASK_COF[k, l]
                        u = 0.0 if u < thr else u - thr
                    e = u * CSF_COF[k, l]
                    s1 += e * e
                    num += 1
            x += STEP
        y += STEP
    return s1 / num


def to_db(mse):
    return 1e9 if mse == 0.0 else 10.0 * np.log10(255.0 * 255.0 / mse)


def score(a, b):
    """PSNR-HVS-M of two images, whose planes share one mean squared error."""
    return to_db(float(np.mean([masked_mse(x, y) for x, y in zip(a, b)])))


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
    print('// Independent NumPy psnrhvsm.m reference, scripts/gen-psnrhvs-goldens.py.')
    print("const GOLDENS: &[(&str, f64)] = &[")
    for label, ref, dist in CASES:
        a = read_pgm(os.path.join(FIXTURE_DIR, ref))
        b = read_pgm(os.path.join(FIXTURE_DIR, dist))
        print(f'    ("{label}", {score([a], [b]):.10f}),')
    print("];")
    print_color_goldens()


if __name__ == "__main__":
    sys.exit(main())
