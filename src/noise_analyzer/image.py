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
# Modes that hold 8 bits per channel whatever the file held.
_EIGHT_BIT_MODES = frozenset({"L", "LA", "RGB", "RGBA", "P"})
_EXIF_ORIENTATION = 0x0112
_TIFF_BITS_PER_SAMPLE = 258
# Values looked at to find the spacing of the stored values.
_SAMPLE = 200_000
# How far from its grid a stored value may sit, as a share of the spacing.
# Half-float storage moves 8-bit levels by up to 6%.
_ON_GRID = 0.1
# A limit is inferred at the highest or lowest value present when at least this
# share of all values sits exactly there, and more than twice as many as at the
# value next to it. A tail that is not cut off thins out towards its end.
_PILE_UP = 0.001
# With fewer distinct values than this, the commonest value is often the highest
# or lowest one with nothing cut off, so no limit is inferred.
_MIN_LEVELS_FOR_LIMIT = 8


@dataclass(frozen=True)
class WorkingImage:
    """Brightness on the file's own scale, plus what measurements must know about it.

    `white` is the value of full scale: 255, 65535, or 1.0 for float data
    unless the caller said otherwise. `above_white` says some value exceeds it.
    `step` is the spacing of the stored values when they sit on an evenly
    spaced grid, measured from the data, else None. `at_low` and `at_high` mark
    pixels where any colour channel sits exactly at 0, at `white`, or at a
    value where the data piles up; noise there has been cut off. `invalid`
    marks pixels that held NaN or infinity or were fully transparent; their
    brightness is stored as 0 and must not be used.
    """

    luma: np.ndarray
    white: float
    white_assumed: bool
    above_white: bool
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


def _stored_step(
    flat: np.ndarray, levels: np.ndarray, counts: np.ndarray, whole: bool
) -> float | None:
    """Spacing of the stored values when they sit on an evenly spaced grid.

    `flat` is a sample of the values, `levels` its distinct values and `counts`
    how often each occurs. The spacing is measured, because the data type does
    not give it: 12-bit data in a 16-bit file has a spacing of 16, and 8-bit
    data saved as fractions has 1/255. Whole-number types fall back to 1. Float
    data falls back to None, which means no grid.
    """
    fallback = 1.0 if whole else None
    # A grid shows as repeated values. Data without repeats has no ties to resolve.
    if levels.size < 2 or levels.size > flat.size // 4:
        return fallback
    gaps = np.sort(np.diff(levels))
    breaks = np.flatnonzero(np.diff(gaps) > 1e-3 * gaps[1:]) + 1
    starts, ends = np.concatenate(([0], breaks)), np.concatenate((breaks, [gaps.size]))
    most = int(np.argmax(ends - starts))
    step = float(np.median(gaps[starts[most] : ends[most]]))
    origin = levels[np.argmax(counts)]
    # One gap between float values is known to a few digits only. Fitting over a
    # range that widens in stages keeps that error from adding up across levels.
    reach = 4.0
    while True:
        k = np.rint((levels - origin) / step)
        near = np.abs(k) <= reach
        if np.any(k[near] != 0):
            step = float((levels[near] - origin) @ k[near] / (k[near] @ k[near]))
        if near.all():
            break
        reach *= 4
    off = (flat - origin) / step
    if np.mean(np.abs(off - np.rint(off)) < _ON_GRID) < 0.999:
        return fallback
    return float(max(1, round(step))) if whole else step


def _piled_limit(values: np.ndarray, highest: bool) -> float | None:
    """The highest or lowest value, when the data piles up there as a limit makes it do."""
    extreme = values.max() if highest else values.min()
    rest = values[values != extreme]
    if rest.size == 0:
        return None
    count = values.size - rest.size
    beside = int(np.count_nonzero(rest == (rest.max() if highest else rest.min())))
    piled = count >= _PILE_UP * values.size and count > 2 * beside
    return float(extreme) if piled else None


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

    usable = values[~invalid]
    sample = usable.ravel()
    if sample.size > _SAMPLE:
        sample = sample[np.random.default_rng(0).integers(0, sample.size, _SAMPLE)]
    levels, counts = np.unique(sample, return_counts=True)
    at_low, at_high = np.any(colour == 0, axis=2), np.any(colour == full, axis=2)
    top = float(usable.max()) if usable.size else full
    if levels.size >= _MIN_LEVELS_FOR_LIMIT:
        ceiling, floor = _piled_limit(usable, highest=True), _piled_limit(usable, highest=False)
        if ceiling is not None and ceiling != full:
            at_high |= np.any(values == ceiling, axis=2)
            notes = notes + (f"values pile up at {ceiling:g}; counted as a limit",)
        if floor is not None and floor != 0:
            at_low |= np.any(values == floor, axis=2)
            notes = notes + (f"values pile up at {floor:g}; counted as a limit",)
    white_assumed = white is None and bit_depth not in (1, 8)
    if white_assumed and top > full:
        notes = notes + (
            f"values reach {top:g}, above the assumed full scale of {full:g}; "
            "state the full scale as white to get readings in 8-bit levels",
        )
    elif white_assumed and bit_depth == 16 and top <= 16383:
        notes = notes + (
            f"the largest value is {top:g} of a possible 65535; "
            "if full scale is lower, state it as white",
        )

    return WorkingImage(
        luma=luma,
        white=full,
        white_assumed=white_assumed,
        above_white=top > full,
        bit_depth=bit_depth,
        step=_stored_step(sample, levels, counts, whole=not is_float),
        transfer=transfer if transfer is not None else ("linear" if is_float else "srgb"),
        transfer_assumed=transfer is None,
        channels=int(arr.shape[2]),
        at_low=at_low & ~invalid,
        at_high=at_high & ~invalid,
        invalid=invalid,
        notes=notes,
        source=source,
    )


def _file_bits(im: Image.Image, path: Path) -> int:
    """Bits per channel in the file, for the formats Pillow may cut to 8 without saying."""
    if im.format == "PNG":
        with path.open("rb") as f:
            head = f.read(26)
        return head[24] if len(head) == 26 else 8
    if im.format == "TIFF":
        bits = getattr(im, "tag_v2", {}).get(_TIFF_BITS_PER_SAMPLE, 8)
        return max(bits) if isinstance(bits, tuple) else int(bits)
    if im.format == "PPM":
        with path.open("rb") as f:
            head = f.read(512)
        fields = b" ".join(line.split(b"#")[0] for line in head.split(b"\n")).split()
        deep = len(fields) >= 4 and fields[0] in (b"P5", b"P6") and int(fields[3]) > 255
        return 16 if deep else 8
    return 8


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
    notes: list[str] = []
    with Image.open(p) as im:
        if im.mode in _EIGHT_BIT_MODES and _file_bits(im, p) > 8:
            # Pillow hands these back as 8 bits per channel without saying so.
            raise ValueError(f"{p}: 16-bit colour is not supported yet; convert it to .npy")
        frames = getattr(im, "n_frames", 1)
        if frames > 1:
            notes.append(f"file has {frames} frames; only the first was read")
        orientation = im.getexif().get(_EXIF_ORIENTATION)
        if orientation not in (None, 1):
            notes.append(f"EXIF orientation {orientation} was not applied")
        key = im.info.get("transparency")
        if im.mode == "P":
            im = im.convert("RGB" if key is None else "RGBA")
        elif key is not None and im.mode in ("L", "RGB"):
            im = im.convert("LA" if im.mode == "L" else "RGBA")
        elif im.mode in _TO_RGB_MODES:
            notes.append(f"converted from {im.mode} to RGB")
            im = im.convert("RGB")
        elif im.mode not in _DIRECT_MODES | {"I"}:
            raise ValueError(f"{p}: picture mode {im.mode} is not supported")
        data = np.asarray(im)
        if im.mode == "I":
            if int(data.min()) < 0 or int(data.max()) > 65535:
                raise ValueError(f"{p}: 32-bit integer picture outside the 16-bit range")
            notes.append("32-bit integer picture read as 16-bit")
            data = data.astype(np.uint16)
        if isinstance(key, int) and data.dtype == np.uint16:
            data = np.dstack([data, np.where(data == key, 0, 65535).astype(np.uint16)])
    return from_array(data, transfer=transfer, white=white, source=str(p), notes=tuple(notes))
