"""Turns a file or an array into the working image every measurement reads."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

Transfer = Literal["linear", "srgb"]

# Rec. 709 weights applied to the stored values, the same convention gtbench uses.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
# Pillow modes whose arrays mean what `from_array` assumes.
_DIRECT_MODES = frozenset({"1", "L", "LA", "RGB", "RGBA", "F", "I;16", "I;16L", "I;16B", "I;16N"})
# Modes whose channels are not red, green and blue; Pillow converts them.
_TO_RGB_MODES = frozenset({"CMYK", "YCbCr", "LAB", "HSV"})
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_EXIF_ORIENTATION = 0x0112


@dataclass(frozen=True)
class WorkingImage:
    """Brightness on the file's own scale, plus what measurements must know about it.

    `white` is the value of full scale: 255, 65535, or 1.0 for float data
    unless the caller said otherwise. `step` is the spacing of the stored
    values when they sit on a grid (1 for whole numbers), else None.
    `at_low` and `at_high` mark pixels where any colour channel sits exactly at
    0 or at `white`; noise there has been cut off. `invalid` marks pixels that
    held NaN or infinity or were fully transparent; their brightness is stored
    as 0 and must not be used.
    """

    luma: np.ndarray
    white: float
    white_assumed: bool
    bit_depth: int | None
    step: float | None
    transfer: Transfer
    transfer_assumed: bool
    channels: int
    at_low: np.ndarray
    at_high: np.ndarray
    invalid: np.ndarray
    notes: tuple[str, ...]
    source: str

    @property
    def height(self) -> int:
        return int(self.luma.shape[0])

    @property
    def width(self) -> int:
        return int(self.luma.shape[1])


def _grid_step(values: np.ndarray, white: float) -> float | None:
    """Spacing of float values that were whole 8-bit or 16-bit levels once."""
    sample = values.ravel()[::7]
    if sample.size == 0:
        return None
    for levels in (255.0, 65535.0):
        scaled = sample * (levels / white)
        if np.mean(np.abs(scaled - np.rint(scaled)) < 0.02) >= 0.999:
            return white / levels
    return None


def from_array(
    data: np.ndarray,
    *,
    transfer: Transfer | None = None,
    white: float | None = None,
    source: str = "array",
    notes: tuple[str, ...] = (),
) -> WorkingImage:
    """Builds a working image from (H, W) or (H, W, C) data, C being 1, 2, 3 or 4.

    A fourth channel, or the second of two, is alpha. It is dropped, and fully
    transparent pixels are left out. Full scale is 255 for uint8, 65535 for
    uint16 and 1.0 for float data. Any other integer type has no obvious full
    scale, so `white` must be given.
    """
    arr = np.asarray(data)
    arr = arr.astype(arr.dtype.newbyteorder("="), copy=False)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3 or arr.shape[2] not in (1, 2, 3, 4):
        raise ValueError(f"expected (H, W) or (H, W, C) with C from 1 to 4, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("image has no pixels")
    if white is not None and not (math.isfinite(white) and white > 0):
        raise ValueError(f"white must be a finite positive number, got {white}")

    kind, is_float = arr.dtype.kind, False
    bit_depth: int | None
    if kind == "b":
        arr, bit_depth, scale = arr.astype(np.uint8), 1, 1.0
    elif kind == "u" and arr.dtype.itemsize == 1:
        bit_depth, scale = 8, 255.0
    elif kind == "u" and arr.dtype.itemsize == 2:
        bit_depth, scale = 16, 65535.0
    elif kind in "ui":
        if white is None:
            raise ValueError(f"{arr.dtype} data has no obvious full scale; state it as white")
        if int(arr.min()) < 0:
            raise ValueError("integer data holds negative values")
        bit_depth, scale = None, float(white)
    elif kind == "f":
        bit_depth, scale, is_float = None, 1.0, True
    else:
        raise ValueError(f"unsupported data type {arr.dtype}")
    full = float(white) if white is not None else scale

    has_alpha = arr.shape[2] in (2, 4)
    colour = arr[:, :, :3] if arr.shape[2] >= 3 else arr[:, :, :1]
    values = colour.astype(np.float64)
    invalid = ~np.all(np.isfinite(values), axis=2)
    if has_alpha:
        clear = arr[:, :, -1] == 0
        invalid |= clear
        hidden = int(np.count_nonzero(clear))
        notes = notes + (f"alpha channel dropped; {hidden} fully transparent pixels left out",)
    values = np.where(invalid[:, :, np.newaxis], 0.0, values)
    luma64 = values @ np.array(LUMA_WEIGHTS) if colour.shape[2] == 3 else values[:, :, 0]
    with np.errstate(over="ignore"):
        luma = luma64.astype(np.float32)
    overflowed = ~np.isfinite(luma)
    invalid |= overflowed
    luma[overflowed] = 0.0

    return WorkingImage(
        luma=luma,
        white=full,
        white_assumed=is_float and white is None,
        bit_depth=bit_depth,
        step=_grid_step(values[~invalid], full) if is_float else 1.0,
        transfer=transfer if transfer is not None else ("linear" if is_float else "srgb"),
        transfer_assumed=transfer is None,
        channels=int(arr.shape[2]),
        at_low=np.any(colour == 0, axis=2) & ~invalid,
        at_high=np.any(colour == full, axis=2) & ~invalid,
        invalid=invalid,
        notes=notes,
        source=source,
    )


def _png_is_deep_colour(path: Path) -> bool:
    """True for a PNG with 16 bits per channel and more than one channel."""
    with path.open("rb") as f:
        head = f.read(26)
    return (
        head[:8] == _PNG_SIGNATURE and len(head) == 26 and head[24] == 16 and head[25] in (2, 4, 6)
    )


def load_image(
    path: str | Path, *, transfer: Transfer | None = None, white: float | None = None
) -> WorkingImage:
    """Reads a `.npy` array or a picture file Pillow can decode.

    Only the first frame of an animated or multi-page file is read, and a
    rotation stored as an EXIF tag is not applied; both are recorded in the
    working image's notes. When `transfer` is not given, integer files are
    assumed tone-curved (sRGB) and float files linear.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        data = np.load(p, allow_pickle=False)
        return from_array(data, transfer=transfer, white=white, source=str(p))
    if _png_is_deep_colour(p):
        # Pillow hands these back as 8 bits per channel without saying so.
        raise ValueError(f"{p}: 16-bit colour PNG is not supported yet; convert it to .npy")
    notes: list[str] = []
    with Image.open(p) as im:
        frames = getattr(im, "n_frames", 1)
        if frames > 1:
            notes.append(f"file has {frames} frames; only the first was read")
        orientation = im.getexif().get(_EXIF_ORIENTATION)
        if orientation not in (None, 1):
            notes.append(f"EXIF orientation {orientation} was not applied")
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        elif im.mode in _TO_RGB_MODES:
            notes.append(f"converted from {im.mode} to RGB")
            im = im.convert("RGB")
        elif im.mode == "I":
            wide = np.asarray(im)
            if int(wide.min()) < 0 or int(wide.max()) > 65535:
                raise ValueError(f"{p}: 32-bit integer picture outside the 16-bit range")
            return from_array(
                wide.astype(np.uint16),
                transfer=transfer,
                white=white,
                source=str(p),
                notes=tuple(notes),
            )
        elif im.mode not in _DIRECT_MODES:
            raise ValueError(f"{p}: picture mode {im.mode} is not supported")
        data = np.asarray(im)
    return from_array(data, transfer=transfer, white=white, source=str(p), notes=tuple(notes))
