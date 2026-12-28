# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "OpenEXR==3.5.5", "pillow==13.0.0", "tifffile==2026.12.12", "imagecodecs==2026.11.11", "colour-science==0.4.7"]
# ///
"""Makes the TIFF, EXR, AVIF, JPEG XL, and most JPEG fixtures from the PNG ones of the `iqa` crate.

    uv run crates/iqa-cli/tests/fixtures/make.py

The files are written by libtiff (through Pillow), tifffile, OpenEXR, libavif, and libjxl
(both through imagecodecs or Pillow), and not by the crates that `iqa-cli` reads them with, so
its tests compare two implementations. The conversions of ICC profiles come from the formulas of
the specifications, with colour-science, and from lcms2.
"""

import ctypes
import json
from ctypes import byref, c_uint32, c_void_p
from io import BytesIO
from pathlib import Path

import colour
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


def libjxl(layers, profile=None, extra=None, options=(), blends=None):
    """8-bit RGB images on top of each other at (5, 7), and an extra channel for the only one.
    Or RGBA images, of which `blends` has the mode, column, and row for each but the first.
    imagecodecs cannot write these, so this calls the libjxl that comes with it."""
    folder = Path(imagecodecs.__file__).parent.with_suffix(".libs")
    lib = ctypes.CDLL(next(folder.glob("libjxl-*")))
    for function in [lib.JxlEncoderCreate, lib.JxlEncoderFrameSettingsCreate]:
        function.restype = c_void_p

    def checked(name, *args):
        assert getattr(lib, name)(*args) == 0, name

    def pixels(image, channels):
        # The number and type (2 is `uint8_t`) of the channels, and the default layout.
        format = (ctypes.c_uint64 * 3)(channels | 2 << 32)
        return byref(format), image.ctypes.data_as(c_void_p), ctypes.c_size_t(image.nbytes)

    encoder = c_void_p(lib.JxlEncoderCreate(None))
    # Structures as arrays of their fields, all of which have 32 bits, and some room.
    info = (c_uint32 * 64)()
    lib.JxlEncoderInitBasicInfo(info)
    info[1], info[2] = layers[0].shape[1], layers[0].shape[0]
    info[9] = 1  # Without loss.
    info[14] = int(extra is not None or blends is not None)
    info[15] = 8 * int(blends is not None)
    checked("JxlEncoderSetBasicInfo", encoder, info)
    if extra is not None:
        kind, plane = extra
        channel = (c_uint32 * 32)()
        lib.JxlEncoderInitExtraChannelInfo(kind, channel)
        checked("JxlEncoderSetExtraChannelInfo", encoder, ctypes.c_size_t(0), channel)
    if profile is not None:
        checked("JxlEncoderSetICCProfile", encoder, profile, ctypes.c_size_t(len(profile)))
    else:
        srgb = (ctypes.c_double * 32)()
        lib.JxlColorEncodingSetToSRGB(srgb, 0)
        checked("JxlEncoderSetColorEncoding", encoder, srgb)
    for i, image in enumerate(layers):
        settings = c_void_p(lib.JxlEncoderFrameSettingsCreate(encoder, None))
        checked("JxlEncoderSetFrameLossless", settings, 1)
        for number in options:
            checked("JxlEncoderFrameSettingsSetOption", settings, number, ctypes.c_int64(1))
        frame = (c_uint32 * 32)()
        lib.JxlEncoderInitFrameHeader(frame)
        if i > 0:
            # A crop, its place and size, and what it is laid on.
            mode, x, y = blends[i - 1] if blends else (0, 5, 7)
            frame[4:9] = 1, x % 2**32, y % 2**32, image.shape[1], image.shape[0]
            # With the first extra channel as alpha, and without clamping, as by default.
            frame[9:13] = mode, 1, 0, 0
        frame[13] = int(i + 1 < len(layers))  # Where to keep the result for the next one.
        checked("JxlEncoderSetFrameHeader", settings, frame)
        if i > 0 and blends:
            blend = (c_uint32 * 4)(*frame[9:13])
            checked("JxlEncoderSetExtraChannelBlendInfo", settings, ctypes.c_size_t(0), blend)
        checked("JxlEncoderAddImageFrame", settings, *pixels(image, image.shape[2]))
        if extra is not None:
            checked("JxlEncoderSetExtraChannelBuffer", settings, *pixels(plane, 1), 0)
    lib.JxlEncoderCloseInput(encoder)
    out = ctypes.create_string_buffer(1 << 20)
    end, left = c_void_p(ctypes.addressof(out)), ctypes.c_size_t(len(out))
    checked("JxlEncoderProcessOutput", encoder, byref(end), byref(left))
    lib.JxlEncoderDestroy(encoder)
    return out.raw[: len(out) - left.value]


def larger(profile, data):
    """The ICC profile with one more tag, of a type that readers ignore."""
    count = int.from_bytes(profile[128:132], "big")
    table, rest = profile[132 : 132 + 12 * count], profile[132 + 12 * count :]
    table = b"".join(
        table[i : i + 4] + (int.from_bytes(table[i + 4 : i + 8], "big") + 12).to_bytes(4, "big")
        + table[i + 8 : i + 12]
        for i in range(0, len(table), 12)
    )
    rest += bytes(-len(rest) % 4)
    start = 132 + len(table) + 12 + len(rest)
    data = b"data" + bytes(4) + data
    table += b"priv" + start.to_bytes(4, "big") + len(data).to_bytes(4, "big")
    data += bytes(-len(data) % 4)
    size = (start + len(data)).to_bytes(4, "big")
    # The hash of the content, at 84, may be zero.
    header = size + profile[4:84] + bytes(16) + profile[100:128]
    return header + (count + 1).to_bytes(4, "big") + table + rest + data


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

# Layers of a still image; a depth channel (type 1); and shapes that repeat, which libjxl stores
# as a frame of their own (option 8), as a single image and with a layer on top.
write("layers.jxl", libjxl([p3, p3[:20, :30].copy()]))
write("depth.jxl", libjxl([p3], extra=(1, p3[..., 0].copy())))
shapes = np.random.default_rng(1).random((12, 9, 7)) < 0.5
text = np.full((128, 192, 3), 255, np.uint8)
for i in range(8 * 18):
    y, x = 2 + i // 18 * 16, 4 + i % 18 * 10
    text[y : y + 9, x : x + 7][shapes[i * 5 % 12]] = 0
write("patches.jxl", libjxl([text], profile=adobe, options=[8]))
write("patches_layers.jxl", libjxl([text, text[:40, :60].copy()], profile=adobe, options=[8]))

# One frame, and layers, with ICC profiles that take little and much space in the file.
for name, profile in [
    ("icc", ICC),
    ("icc_1000_zeros", larger(ICC, bytes(1000))),
    ("icc_250000_zeros", larger(ICC, bytes(250_000))),
    ("icc_6000_random", larger(ICC, np.random.default_rng(2).bytes(6000))),
]:
    write(f"{name}_single.jxl", libjxl([p3], profile))
    write(f"{name}_layers.jxl", libjxl([p3, p3[:20, :30].copy()], profile))

# Every blend mode of libjxl but the first, which replaces: to add, to lay on top, to lay on top
# and add, and to multiply. The last two reach outside of the image.
rgba = png("alpha_ref.png")
turned_over = rgba[::-1, ::-1]
parts = [turned_over[:20, :30], turned_over[3:33, 5:45], turned_over[:25, :25], turned_over[9:, 9:]]
blends = [(1, 4, 6), (2, 15, 9), (3, -5, -3), (4, 30, 20)]
write("blended.jxl", libjxl([rgba, *(part.copy() for part in parts)], blends=blends))

# What libjxl puts the layers together to, as `djxl` does. The profiles make no difference.
for name in ["layers", "patches", "patches_layers", "blended"]:
    decoded = imagecodecs.jpegxl_decode((HERE / f"{name}.jxl").read_bytes())
    write(f"{name}.jxl.png", imagecodecs.png_encode(decoded, level=9))

# Baseline and progressive JPEG files, with less resolution for color or without color, and what
# libjpeg-turbo decodes them to.
for name, image, options in [
    ("420.jpg", p3, {"subsampling": "4:2:0"}),
    ("422_progressive.jpg", p3, {"subsampling": "4:2:2", "progressive": True}),
    ("gray.jpg", p3[..., 1], {}),
]:
    data = pillow(image, "JPEG", quality=85, **options)
    write(name, data)
    write(f"{name}.png", imagecodecs.png_encode(imagecodecs.jpeg8_decode(data), level=9))

# The same compression in a TIFF file, and what libtiff makes of it.
data = pillow(p3, "TIFF", compression="jpeg", quality=85)
write("jpeg.tif", data)
with Image.open(BytesIO(data)) as image:
    write("jpeg.tif.png", imagecodecs.png_encode(np.asarray(image.convert("RGB")), level=9))


def curve(data):
    """The parametric curve of an ICC profile (ICC.1:2022, 10.18)."""
    kind = int.from_bytes(data[8:10], "big")
    g, a, b, c, d, e, f = [1.0] * 7
    values = np.frombuffer(data[12:], ">i4") / 65536
    if kind == 0:
        return lambda x: x ** values[0]
    if kind == 3:
        g, a, b, c, d = values[:5]
        return lambda x: np.where(x >= d, (a * x + b) ** g, c * x)
    raise ValueError(kind)


def tags(profile):
    count = int.from_bytes(profile[128:132], "big")
    for i in range(count):
        entry = profile[132 + 12 * i :][:12]
        start, size = (int.from_bytes(entry[at : at + 4], "big") for at in [4, 8])
        yield entry[:4].decode(), profile[start : start + size]


D50 = np.array([0.9642, 1.0, 0.8249])


def bt2020_with_srgb_curve(xyz):
    """Light relative to D50 (ICC.1:2022, annex E) in the primaries of BT.2020, and with the
    curve of IEC 61966-2-1."""
    space = colour.RGB_COLOURSPACES["ITU-R BT.2020"]
    white = colour.xy_to_XYZ(space.whitepoint)
    adapted = colour.chromatic_adaptation(xyz, D50, white, "Von Kries", transform="Bradford")
    light = np.einsum("ij,...j", np.linalg.inv(colour.normalised_primary_matrix(
        space.primaries, space.whitepoint)), adapted)
    return light, colour.models.eotf_inverse_sRGB(light)


def table_profile():
    """An RGB profile (version 2) with nothing but a table of CIELAB values (`mft2`), which has
    curves and 5 colors for each channel."""
    grid = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), axis=-1)
    # Mixes the channels, which no matrix after a curve for each does like this.
    mixed = 0.05 + 0.85 * (0.9 * grid**1.2 + 0.1 * grid[..., [1, 2, 0]] * grid)
    to_xyz = colour.normalised_primary_matrix([[0.64, 0.33], [0.3, 0.6], [0.15, 0.06]],
                                              colour.XYZ_to_xy(D50))
    lab = colour.XYZ_to_Lab(np.einsum("ij,...j", to_xyz, mixed), colour.XYZ_to_xy(D50))
    # ICC.1:2001-04, 6.3.4.2: 100 and 255 are 0xFF00.
    codes = np.stack([lab[..., 0] * 652.8, *((lab[..., i] + 128) * 256 for i in [1, 2])], -1)
    inputs = np.tile(np.linspace(0, 1, 33) ** 1.8 * 65535, 3)
    outputs = np.tile([0, 65535], 3)
    words = [np.round(part).astype(">u2").tobytes() for part in [inputs, codes.ravel(), outputs]]
    identity = np.eye(3, dtype=">i4") * 65536
    table = (b"mft2" + bytes(4) + bytes([3, 3, 5, 0]) + identity.astype(">i4").tobytes()
             + (33).to_bytes(2, "big") + (2).to_bytes(2, "big") + b"".join(words))
    table += bytes(-len(table) % 4)
    white = b"XYZ " + bytes(4) + np.round(D50 * 65536).astype(">i4").tobytes()
    start = 132 + 2 * 12
    entries = [(b"wtpt", start, 20), (b"A2B0", start + 20, len(table))]
    directory = (2).to_bytes(4, "big") + b"".join(
        name + at.to_bytes(4, "big") + size.to_bytes(4, "big") for name, at, size in entries)
    size = start + 20 + len(table)
    header = (size.to_bytes(4, "big") + bytes(4) + bytes([2, 0x40, 0, 0]) + b"mntrRGB Lab "
              + bytes(12) + b"acsp" + bytes(28) + white[8:] + bytes(48))
    return header + directory + white + table


# Samples, and what converting them by the profile gives: by the formulas of the specifications
# for profiles with curves and a matrix, and by lcms2 for the one with a table.
write("icc/Table.icc", table_profile())
rng = np.random.default_rng(3)
samples = np.concatenate([np.linspace(0, 1, 9)[:, None] * [1, 1, 1], rng.random((200, 3))])
references = {}
for name in ["AdobeCompat-v4", "AppleCompat-v4", "ProPhoto-v4", "Rec2020-v4", "Table"]:
    profile = (HERE / f"icc/{name}.icc").read_bytes()
    if name == "Table":
        # The intent is the colorimetric one, relative to white.
        xyz = imagecodecs.cms_transform(
            samples[None], profile, imagecodecs.cms_profile("xyz"), colorspace="rgb",
            outcolorspace="xyz", outdtype="float64", intent=1)[0]
    else:
        tag = dict(tags(profile))
        light = np.stack([curve(tag[f"{c}TRC"])(samples[:, i]) for i, c in enumerate("rgb")], 1)
        matrix = [np.frombuffer(tag[f"{c}XYZ"][8:], ">i4") / 65536 for c in "rgb"]
        xyz = light @ np.array(matrix)
    light, converted = bt2020_with_srgb_curve(xyz)
    inside = ((light >= 0) & (light <= 1)).all(axis=1)
    rows = np.concatenate([samples, converted], axis=1)[inside][:40]
    assert len(rows) == 40, (name, len(rows))
    references[name] = rows.round(9).tolist()
rows = ("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]" for rows in references.values())
pairs = ",\n".join(f"{json.dumps(name)}: {rows}" for name, rows in zip(references, rows))
write("icc_reference.json", ("{" + pairs + "}\n").encode())
