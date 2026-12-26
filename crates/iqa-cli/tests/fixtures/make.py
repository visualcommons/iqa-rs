# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "OpenEXR==3.5.5", "pillow==13.0.0", "tifffile==2026.12.12", "imagecodecs==2026.11.11"]
# ///
"""Makes the TIFF and EXR fixtures from the PNG ones of the `iqa` crate.

    uv run crates/iqa-cli/tests/fixtures/make.py

The files are written by libtiff (through Pillow), tifffile, and OpenEXR, and not by the
crates that `iqa-cli` reads them with, so its tests compare two implementations.
"""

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
