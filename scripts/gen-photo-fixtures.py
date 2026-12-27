#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["pillow==12.1.0", "pillow-jxl-plugin==1.3.7"]
# ///
#
# gen-photo-fixtures.py — writes tests/fixtures/photos: small photos, and what real
# encoders make of them.
#
#   uv run scripts/gen-photo-fixtures.py
#
# The other fixtures are synthetic. These have the content and the distortions the
# metrics are for, at qualities people use. Every generator scores them.
#
# The decoded samples are committed, so nothing else needs the encoders. Another version
# of an encoder writes other samples; run the generators of the goldens afterwards.
#
# All photos are under CC0 1.0. Their pages:
#   stream  Blake Verdoorn, https://stocksnap.io/photo/river-stream-VIP10FPNEE
#   fruit   Jakub Kapusnak, https://stocksnap.io/photo/fruits-market-66TNA0T1AA
#   flower  Macro Mama, https://stocksnap.io/photo/flower-macro-QTTID74Y1O
#   stone   Neslihan Turan, https://commons.wikimedia.org/w/index.php?curid=60340724

import hashlib
import io
import os
import sys
import urllib.request

import pillow_jxl  # noqa: F401
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_DIR = os.path.join(REPO_ROOT, "tests", "fixtures", "photos")
REF_DIR = os.environ.get("IQA_REF_ORACLE_DIR", os.path.join(REPO_ROOT, "target", "ref-oracle"))

# name -> URL, SHA-256, and how to encode it.
PHOTOS = {
    "stream": (
        "https://cdn.stocksnap.io/img-thumbs/960w/VIP10FPNEE.jpg",
        "9593b99a4af22a4edd512baa10d81c4300f3ac66316117bc5ba38eb8ffbba2ed",
        {"format": "JXL", "quality": 97},
    ),
    "fruit": (
        "https://cdn.stocksnap.io/img-thumbs/960w/66TNA0T1AA.jpg",
        "93c8c1386b389460b12a4560b0c31ffa7c4d6557624ba75a39658ac310dd66a0",
        {"format": "JPEG", "quality": 80},
    ),
    "flower": (
        "https://cdn.stocksnap.io/img-thumbs/960w/QTTID74Y1O.jpg",
        "d711aa75022a7cb1eede0e6356eb24d675833b89f8dc83f53001961dd619758f",
        {"format": "AVIF", "quality": 70},
    ),
    "stone": (
        "https://upload.wikimedia.org/wikipedia/commons/a/a7/Old_bricks_window_arches.jpg",
        "25aed32e0e8ff8459eacbc2beb23a58611fbdb939123f9c85ec7b1e816ca1b72",
        {"format": "JPEG", "quality": 30},
    ),
}


def fetch(url, sha256):
    path = os.path.join(REF_DIR, os.path.basename(url))
    if not os.path.exists(path):
        os.makedirs(REF_DIR, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "gen-photo-fixtures/1.0"})
        with urllib.request.urlopen(request) as response, open(path, "wb") as f:
            f.write(response.read())
    with open(path, "rb") as f:
        data = f.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        sys.exit(f"error: {path} has SHA-256 {got}, expected {sha256}; delete it to download it again")
    return data


def main():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    for name, (url, sha256, encoding) in PHOTOS.items():
        photo = Image.open(io.BytesIO(fetch(url, sha256))).convert("RGB")
        # MS-SSIM needs 176 pixels. Shrinking by 3.6 or more hides the JPEG artifacts of
        # the source.
        photo = photo.resize((264, 176), Image.Resampling.LANCZOS).crop((36, 0, 228, 176))
        encoded = io.BytesIO()
        photo.save(encoded, **encoding)
        decoded = Image.open(encoded).convert("RGB")
        for side, image in [("ref", photo), ("dist", decoded)]:
            image.save(os.path.join(FIXTURE_DIR, f"{name}_{side}.ppm"))
            # The luma of BT.601, for the metrics whose reference takes one plane.
            image.convert("L").save(os.path.join(FIXTURE_DIR, f"{name}_{side}.pgm"))


if __name__ == "__main__":
    main()
