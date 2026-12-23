"""Turns a file or an array into the working image every measurement reads."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

Transfer = Literal["linear", "srgb"]

# Rec. 709 weights applied to the stored values, the same convention gtbench uses.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)


@dataclass(frozen=True)
class WorkingImage:
    """Brightness on the file's own scale, plus what measurements must know about it.

    `white` is the value of full scale: 255, 65535, or 1.0 for float data.
    `at_low` and `at_high` mark pixels where any source channel sits exactly at
    0 or at `white`; noise there has been cut off. `invalid` marks pixels that
    held NaN or infinity; their brightness is stored as 0 and must not be used.
    """

    luma: np.ndarray
    white: float
    bit_depth: int | None
    transfer: Transfer
    transfer_assumed: bool
    channels: int
    at_low: np.ndarray
    at_high: np.ndarray
    invalid: np.ndarray
    source: str

    @property
    def height(self) -> int:
        return int(self.luma.shape[0])

    @property
    def width(self) -> int:
        return int(self.luma.shape[1])


def from_array(
    data: np.ndarray,
    *,
    transfer: Transfer | None = None,
    white: float | None = None,
    source: str = "array",
) -> WorkingImage:
    """Builds a working image from (H, W) or (H, W, C) data, C being 1, 2, 3 or 4.

    A fourth channel (or the second of two) is treated as alpha and dropped.
    Integer data keeps its scale; float data is taken to have full scale 1.0
    unless `white` says otherwise.
    """
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3 or arr.shape[2] not in (1, 2, 3, 4):
        raise ValueError(f"expected (H, W) or (H, W, C) with C from 1 to 4, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("image has no pixels")

    bit_depth: int | None
    if arr.dtype == np.bool_:
        arr, bit_depth, scale = arr.astype(np.uint8), 1, 1.0
    elif np.issubdtype(arr.dtype, np.integer):
        if arr.dtype.itemsize == 1:
            bit_depth, scale = 8, 255.0
        else:
            bit_depth, scale = 16, 65535.0
            if int(arr.max()) > 65535 or int(arr.min()) < 0:
                raise ValueError("integer data outside the 16-bit range")
    elif np.issubdtype(arr.dtype, np.floating):
        bit_depth, scale = None, 1.0
    else:
        raise ValueError(f"unsupported data type {arr.dtype}")
    full = float(white) if white is not None else scale

    colour = arr[:, :, :3] if arr.shape[2] >= 3 else arr[:, :, :1]
    invalid = ~np.all(np.isfinite(colour), axis=2)
    values = np.where(invalid[:, :, np.newaxis], 0.0, colour.astype(np.float64))
    if colour.shape[2] == 3:
        luma = values @ np.array(LUMA_WEIGHTS)
    else:
        luma = values[:, :, 0]
    return WorkingImage(
        luma=luma.astype(np.float32),
        white=full,
        bit_depth=bit_depth,
        transfer=transfer if transfer is not None else ("linear" if bit_depth is None else "srgb"),
        transfer_assumed=transfer is None,
        channels=int(arr.shape[2]),
        at_low=np.any(colour == 0, axis=2) & ~invalid,
        at_high=np.any(colour == full, axis=2) & ~invalid,
        invalid=invalid,
        source=source,
    )


def load_image(path: str | Path, *, transfer: Transfer | None = None) -> WorkingImage:
    """Reads a `.npy` array or any picture file Pillow can decode.

    Only the first frame of an animated or multi-page file is read. When
    `transfer` is not given, integer files are assumed tone-curved (sRGB) and
    float files linear, and the working image records that it was an assumption.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return from_array(np.load(p, allow_pickle=False), transfer=transfer, source=str(p))
    with Image.open(p) as im:
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        data = np.asarray(im)
    return from_array(data, transfer=transfer, source=str(p))
