# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "OpenEXR==3.5.5", "pillow==13.0.0", "tifffile==2026.12.12", "imagecodecs==2026.11.11"]
# ///
"""Makes the TIFF, EXR, AVIF, and JPEG XL fixtures from the PNG ones of the `iqa` crate.

    uv run crates/iqa-cli/tests/fixtures/make.py

The files are written by libtiff (through Pillow), tifffile, OpenEXR, libavif, and libjxl
(both through imagecodecs or Pillow), and not by the crates that `iqa-cli` reads them with, so
its tests compare two implementations.
"""

from io import BytesIO
from pathlib import Path

import imagecodecs
import numpy as np
import OpenEXR
import tifffile
from PIL import Image

HERE = Path(__file__).parent
PNG = HERE / "../../../../tests/fixtures/ssimulacra2"
ICC = (HERE / "icc/DisplayP3-v4.icc").read_bytes()

BT2020 = (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290)
ACESCG = (0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767)


def png(name):
    return imagecodecs.png_decode((PNG / name).read_bytes())


def write(name, data):
    (HERE / name).write_bytes(data)


def avif(image, **kwargs):
    """Without loss, unless `kwargs` say otherwise."""
    lossless = {"level": 100, "pixelformat": "yuv444", "matrix": "identity", "speed": 0}
    return imagecodecs.avif_encode(image, **{**lossless, **kwargs})


def turned(jxl):
    """An sRGB image of 61x43 pixels with a header that says to turn it, which imagecodecs
    cannot write."""
    bits = "".join(f"{byte:08b}"[::-1] for byte in jxl)
    # The signature and the size take 42 bits, and the other fields 13. The rest starts at the
    # next whole byte.
    start, fields, rest = bits[:42], bits[42:55], bits[56:]
    assert fields == "0000010001001", fields
    # Has more fields: a turn (6 - 1, lowest bit first), no intrinsic size, preview, or
    # animation, and after the color a default tone mapping.
    bits = start + "01" + "101" + "000" + fields[2:10] + "1" + fields[10:]
    bits = bits.ljust(-(-len(bits) // 8) * 8, "0") + rest
    return bytes(int(bits[i : i + 8][::-1], 2) for i in range(0, len(bits), 8))


def pillow(image, format, **kwargs):
    out = BytesIO()
    Image.fromarray(image).save(out, format, **kwargs)
    return out.getvalue()


def exr(name, header, channels):
    header = {"type": OpenEXR.scanlineimage, **header}
    OpenEXR.File(header, channels).write(str(HERE / name))


for side in ["ref", "dist"]:
    # The samples of `p3_*.png`: 8-bit RGB, in strips.
    Image.fromarray(png(f"p3_{side}.png")).save(
        HERE / f"p3_{side}.tif",
        compression="tiff_lzw",
        tiffinfo={317: 2},  # Horizontal differencing.
        icc_profile=ICC,
    )

    # The samples of `p3_alpha_*.png`: 16-bit RGB with straight alpha, in tiles.
    tifffile.imwrite(
        HERE / f"p3_alpha_{side}.tif",
        png(f"p3_alpha_{side}.png"),
        byteorder=">",
        photometric="rgb",
        extrasamples=["unassalpha"],
        tile=(16, 16),
        compression="zlib",
        predictor=True,
        iccprofile=ICC,
        metadata=None,
    )

    # The samples of `linear_*.png`, as full floats from 0 to 1.
    exr(
        f"linear_{side}.exr",
        {"compression": OpenEXR.ZIP_COMPRESSION, "chromaticities": BT2020},
        {"RGB": np.ascontiguousarray((png(f"linear_{side}.png") / 65535).astype(np.float32))},
    )

    # Highlights above 1, color multiplied by alpha, half floats, and samples that reach
    # outside of the display window on the left and leave out its last rows.
    image = png(f"p3_alpha_{side}.png") / 65535
    alpha = image[..., 3:]
    light = np.concatenate([image[..., :3] ** 2.2 * 6 * alpha, alpha], axis=2)
    exr(
        f"hdr_{side}.exr",
        {
            "compression": OpenEXR.PIZ_COMPRESSION,
            "chromaticities": ACESCG,
            "whiteLuminance": 100.0,
            "dataWindow": ((-3, 0), (57, 42)),
            "displayWindow": ((0, 0), (57, 47)),
        },
        {"RGBA": np.ascontiguousarray(light.astype(np.float16))},
    )

    # The samples of `p3_*.png`, of `alpha_*.png`, and the highest 10 and 12 bits of
    # `sixteen_bit_*.ppm`.
    p3 = png(f"p3_{side}.png")
    srgb = {"primaries": "bt709", "transfer": "srgb"}
    write(f"p3_{side}.avif", avif(p3, iccprofile=ICC))
    write(f"alpha_{side}.avif", avif(png(f"alpha_{side}.png"), **srgb))
    ppm = (PNG / f"sixteen_bit_{side}.ppm").read_bytes().removeprefix(b"P6\n61 43\n65535\n")
    sixteen = np.frombuffer(ppm, ">u2").reshape(43, 61, 3).astype(np.uint16)
    for bits in [10, 12]:
        image = sixteen >> (16 - bits)
        write(f"{bits}_bit_{side}.avif", avif(image, bitspersample=bits, **srgb))

    # The samples of `p3_*.png`, `p3_alpha_*.png`, and `bt2020_*.png`, and again 10 bits.
    jxl = imagecodecs.jpegxl_encode
    p3_color = {"primaries": "p3", "transfer": "srgb", "lossless": True}
    write(f"p3_{side}.jxl", jxl(p3, **p3_color))
    write(f"p3_alpha_{side}.jxl", jxl(png(f"p3_alpha_{side}.png"), **p3_color))
    pq = {"primaries": "bt2100", "transfer": "pq", "lossless": True}
    write(f"pq_{side}.jxl", jxl(png(f"bt2020_{side}.png"), **pq))
    write(f"10_bit_{side}.jxl", jxl(sixteen >> 6, bitspersample=10, transfer="srgb", lossless=True))

p3 = png("p3_ref.png")

# With loss, and what libavif and libjxl decode them to: 10 bits with subsampled color, XYB,
# and a recompressed JPEG file.
image = png("bt2020_ref.png") >> 6
bt2020 = {"primaries": "bt2020", "transfer": "pq", "matrix": "bt2020_ncl"}
lossy = avif(image, level=70, bitspersample=10, pixelformat="yuv420", **bt2020)
write("lossy.avif", lossy)
decoded = imagecodecs.avif_decode(lossy).astype(">u2").tobytes()
write("lossy.avif.ppm", b"P6\n61 43\n1023\n" + decoded)
xyb = imagecodecs.jpegxl_encode(p3, distance=1.0, primaries="srgb", transfer="srgb")
jpeg = imagecodecs.jpegxl_encode_jpeg(pillow(p3, "JPEG", quality=90))
for name, data in [("lossy.jxl", xyb), ("jpeg.jxl", jpeg)]:
    write(name, data)
    write(f"{name}.ppm", b"P6\n61 43\n255\n" + imagecodecs.jpegxl_decode(data).tobytes())

# 16x16 pixels whose samples are known: gray from 0 up, and alpha from the maximum down.
ramp = np.arange(256, dtype=np.uint16).reshape(16, 16) * 4
write("gray.avif", imagecodecs.avif_encode(ramp, level=100, bitspersample=10, speed=0))
gray_alpha = np.stack([ramp, 1023 - ramp], axis=2)
write("gray_alpha.jxl", jxl(gray_alpha, bitspersample=10, transfer="srgb", lossless=True))

# An ICC profile that is not one of the encodings that JPEG XL has numbers for.
adobe = (HERE / "icc/AdobeCompat-v2.icc").read_bytes()
write("icc.jxl", imagecodecs.jpegxl_encode_jpeg(pillow(p3, "JPEG", icc_profile=adobe)))

# A quarter turn clockwise, color multiplied by alpha, and a coding tool that `gamut-av1` lacks.
exif = Image.Exif()
exif[274] = 6
write("rotated.avif", pillow(p3, "AVIF", quality=100, subsampling="4:4:4", exif=exif))
write("rotated.jxl", turned(jxl(p3, transfer="srgb", lossless=True)))
write("rotated.ppm", b"P6\n43 61\n255\n" + np.rot90(p3, -1).tobytes())
write(
    "premultiplied.avif",
    pillow(png("alpha_ref.png"), "AVIF", quality=95, subsampling="4:4:4", alpha_premultiplied=True),
)
grain = {"codec": "aom", "advanced": {"film-grain-test": "1"}}
write("grain.avif", pillow(p3, "AVIF", quality=60, **grain))

frames = np.stack([p3, p3[::-1]])
write("animated.avif", imagecodecs.avif_encode(frames, level=60, speed=9))
write("animated.jxl", jxl(frames, photometric="rgb", lossless=True))
write("float.jxl", jxl((p3 / 255).astype(np.float32), lossless=True))
