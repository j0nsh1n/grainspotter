"""Turns a file or an array into the working image every measurement reads."""

import hashlib
import math
import struct
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from noise_analyzer.png16 import is_colour_16, read_png16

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
# A pile-up is called where a channel's highest or lowest level holds more than
# its tail allows. This is how far past that it must be, before chance is added.
_PILE_MARGIN = 1.25
# The last level must also hold this share of the channel's values. Counts of a
# handful scatter more than the chance term assumes.
_PILE_UP = 0.001
# Whole numbers above this are not exact as 32-bit floats.
_EXACT_FLOAT32 = 2**24


@dataclass(frozen=True)
class WorkingImage:
    """Brightness on the file's own scale, plus what measurements must know about it.

    `white` is the value of full scale: 255, 65535, or 1.0 for float data
    unless the caller said otherwise. `above_white` says some value exceeds it.
    `step` is the spacing of the stored values when they sit on an evenly
    spaced grid, measured from the data, else None. `at_low` and `at_high` mark
    pixels where any colour channel sits exactly at 0 or at `white`; noise
    there has been cut off. `piled` marks pixels on a level at the end of a
    channel's range where the values pile up, which is either a limit the file
    does not state or a flat area. `invalid` marks pixels that held NaN or
    infinity or were fully transparent; their brightness is stored as 0 and
    must not be used. `file_sha256` is the SHA-256 of the file's bytes when the image was read
    from a file, else None. `pixels_sha256` is the hash of the decoded samples, taken while the
    image was made (PIXEL_HASH_COVERS). `stored` is the colour values of an 8-bit picture as
    they were stored, (H, W) for one channel and (H, W, 3) for colour, not copied; None for any
    other sample type, which has no JPEG comb to look for.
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
    piled: np.ndarray
    invalid: np.ndarray
    notes: tuple[str, ...]
    source: str
    file_sha256: str | None = None
    pixels_sha256: str = ""
    stored: np.ndarray | None = None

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


def _piled_limit(levels: np.ndarray, counts: np.ndarray, highest: bool) -> float | None:
    """The highest or lowest level of one channel, when its values pile up there.

    Counts in the tail of a bell curve fall off faster and faster. Each level
    holds a smaller share of its neighbour than that neighbour holds of the
    next one in. The last level can then hold at most near * near / far, where
    near and far are the counts one and two levels in. A limit moves everything
    beyond it onto the last level, which then holds more than that. The
    derivation is in section 2 of the walkthrough page.
    """
    if levels.size < 3:
        return None
    order = (-1, -2, -3) if highest else (0, 1, 2)
    end, near, far = (float(counts[i]) for i in order)
    allowed = near * near / far
    chance = 3 * allowed * math.sqrt(4 / near + 1 / far) + 3 * math.sqrt(allowed)
    piled = end >= _PILE_UP * counts.sum() and end > _PILE_MARGIN * allowed + chance
    return float(levels[order[0]]) if piled else None


PIXEL_HASH_TAG = b"noise-analyzer.pixels/2\0"
PIXEL_HASH_COVERS = (
    "SHA-256 of: the text 'noise-analyzer.pixels/2' and a zero byte; height, width and the "
    "number of colour channels (1 or 3, alpha not counted) as three unsigned 64-bit "
    "little-endian integers; the sample type of the decoded array (such as 'u1', 'u2', 'f4') "
    "and a zero byte; the transfer curve taken ('srgb' or 'linear') and a zero byte; the full "
    "scale as a float64 little-endian number; the invalid mask as one byte per pixel (1 for a "
    "pixel with NaN or infinity, an overflowing sum or a fully transparent alpha), row by row "
    "from the top; then every colour sample as decoded, before colour is reduced to "
    "brightness, little-endian, row by row from the top, the channels of a pixel together. "
    "Alpha counts only through the mask, as the analyzer uses it. The limits the analyzer "
    "finds follow from these samples and are not hashed. Two colour pictures with the same "
    "brightness but other colours differ; the same samples saved as PNG or .npy, "
    "little-endian or big-endian, hash alike; the same samples read under another transfer "
    "curve or full scale differ"
)
_HASH_BLOCK = 1 << 22


def _hash_pixels(
    colour: np.ndarray, invalid: np.ndarray, kind: str, transfer: str, full: float
) -> str:
    """The pixel hash PIXEL_HASH_COVERS describes, taken from the decoded colour samples.

    `kind` is the sample type of the array as decoded, such as 'u1'. The samples go in a block
    of rows at a time, so no second copy of the whole array is made.
    """
    h = hashlib.sha256(PIXEL_HASH_TAG)
    h.update(struct.pack("<QQQ", *colour.shape))
    h.update(kind.encode() + b"\0" + transfer.encode() + b"\0")
    h.update(struct.pack("<d", full))
    h.update(np.ascontiguousarray(invalid, dtype=bool).view(np.uint8).data)
    little = colour.dtype.newbyteorder("<")
    rows = max(1, _HASH_BLOCK // max(colour[0].nbytes, 1))
    for start in range(0, colour.shape[0], rows):
        h.update(np.ascontiguousarray(colour[start : start + rows], dtype=little).data)
    return h.hexdigest()


def pixel_sha256(image: WorkingImage) -> str:
    """The SHA-256 of the decoded pixels, taken when the image was made (see PIXEL_HASH_COVERS)."""
    return image.pixels_sha256


def sha256_file(path: str | Path) -> str:
    """The SHA-256 of a file's bytes."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
    sample_type = f"{kind}{arr.dtype.itemsize}"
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
        if int(arr.max()) > _EXACT_FLOAT32:
            raise ValueError("integer values above 16,777,216 are not exact here; scale them down")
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
    taken = transfer if transfer is not None else ("linear" if kind == "f" else "srgb")
    digest = _hash_pixels(colour, invalid, sample_type, taken, full)

    usable = values[~invalid]
    picked = usable
    if usable.shape[0] > _SAMPLE:
        picked = usable[np.random.default_rng(0).integers(0, usable.shape[0], _SAMPLE)]
    at_low, at_high = np.any(colour == 0, axis=2), np.any(colour == full, axis=2)
    piled = np.zeros(invalid.shape, dtype=bool)
    top = float(usable.max()) if usable.size else full
    limits: set[float] = set()
    # Each channel is looked at alone. A limit at 115 in one channel is hidden
    # among the values of another.
    for channel in range(usable.shape[1]):
        levels, counts = np.unique(picked[:, channel], return_counts=True)
        ceiling = _piled_limit(levels, counts, highest=True)
        if ceiling is not None and ceiling != full:
            piled |= values[:, :, channel] == ceiling
            limits.add(ceiling)
        floor = _piled_limit(levels, counts, highest=False)
        if floor is not None and floor != 0:
            piled |= values[:, :, channel] == floor
            limits.add(floor)
    for limit in sorted(limits):
        notes = notes + (f"values pile up at {limit:g}; left out as a limit or a flat area",)
    sample = picked.ravel()
    levels, counts = np.unique(sample, return_counts=True)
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

    eight_bit = kind == "u" and arr.dtype.itemsize == 1
    stored = (colour[:, :, 0] if colour.shape[2] == 1 else colour) if eight_bit else None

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
        piled=piled & ~invalid,
        invalid=invalid,
        notes=notes,
        source=source,
        pixels_sha256=digest,
        stored=stored,
    )


def _pnm_maxval(path: Path) -> int | None:
    """The largest sample value a PNM file declares; None for a bitmap or a float map."""
    fields: list[bytes] = []
    with path.open("rb") as f:
        while len(fields) < 4:
            line = f.readline()
            if not line:
                return None
            fields += line.split(b"#")[0].split()
    return int(fields[3]) if fields[0] in (b"P2", b"P3", b"P5", b"P6") else None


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
        return 16 if (_pnm_maxval(path) or 0) > 255 else 8
    if im.format == "SGI":
        with path.open("rb") as f:
            head = f.read(4)
        return 16 if len(head) == 4 and head[3] == 2 else 8
    return 8


def _exif_orientation(block: bytes | None) -> int | None:
    """The orientation tag in an EXIF block, or None when there is none or it cannot be read."""
    if block is None:
        return None
    exif = Image.Exif()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exif.load(block)
        value = exif.get(_EXIF_ORIENTATION)
    except (SyntaxError, ValueError, OSError, KeyError, struct.error):
        return None
    return value if isinstance(value, int) else None


def _load_png16(p: Path, transfer: Transfer | None, white: float | None) -> WorkingImage:
    """A 16-bit colour PNG, which Pillow would hand back cut to 8 bits."""
    png = read_png16(p)
    notes: list[str] = []
    if png.frames > 1:
        notes.append(f"file has {png.frames} frames; only the first was read")
    orientation = _exif_orientation(png.exif)
    if orientation not in (None, 1):
        notes.append(f"EXIF orientation {orientation} was not applied")
    data = png.pixels
    if png.key is not None:
        # A transparent colour becomes an alpha channel, as it does for 8-bit files.
        clear = np.all(data == np.array(png.key, dtype=np.uint16), axis=2)
        data = np.dstack([data, np.where(clear, 0, 65535).astype(np.uint16)])
    return from_array(data, transfer=transfer, white=white, source=str(p), notes=tuple(notes))


def load_image(
    path: str | Path, *, transfer: Transfer | None = None, white: float | None = None
) -> WorkingImage:
    """Reads a `.npy` array or a picture file Pillow can decode.

    Only the first frame of an animated or multi-page file is read, and a
    rotation stored as an EXIF tag is not applied; both are recorded in the
    working image's notes. When `transfer` is not given, integer files are
    assumed tone-curved (sRGB) and float files linear. The image carries the
    SHA-256 of the file's bytes.
    """
    image = _read_picture(path, transfer=transfer, white=white)
    return replace(image, file_sha256=sha256_file(path))


def _read_picture(
    path: str | Path, *, transfer: Transfer | None = None, white: float | None = None
) -> WorkingImage:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        data = np.load(p, allow_pickle=False)
        return from_array(data, transfer=transfer, white=white, source=str(p))
    with p.open("rb") as f:
        head = f.read(26)
    if is_colour_16(head):
        return _load_png16(p, transfer, white)
    notes: list[str] = []
    with Image.open(p) as im:
        bits = _file_bits(im, p)
        if im.mode in _EIGHT_BIT_MODES | _TO_RGB_MODES and bits > 8:
            # Pillow hands these back as 8 bits per channel without saying so.
            raise ValueError(f"{p}: this 16-bit file would be cut to 8 bits; convert it to .npy")
        maxval = _pnm_maxval(p) if im.format == "PPM" else None
        if maxval not in (None, 255, 65535):
            notes.append(f"the reader rescaled values from a maximum of {maxval}")
        frames = getattr(im, "n_frames", 1)
        if frames > 1:
            notes.append(f"file has {frames} frames; only the first was read")
        orientation = im.getexif().get(_EXIF_ORIENTATION)
        if orientation not in (None, 1):
            notes.append(f"EXIF orientation {orientation} was not applied")
        key = im.info.get("transparency")
        if im.mode == "P":
            im = im.convert("RGB" if key is None else "RGBA")
        elif key is not None and im.mode == "RGB":
            im = im.convert("RGBA")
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
        if isinstance(key, int) and data.ndim == 2:
            if data.dtype == bool:
                data, key = data.astype(np.uint8) * 255, key * 255
            elif im.format == "PNG" and bits < 8:
                # Pillow stretches low-depth grey to 0-255 and leaves the key as stored.
                key = key * 255 // (2**bits - 1)
            opaque = np.iinfo(data.dtype).max
            data = np.dstack([data, np.where(data == key, 0, opaque).astype(data.dtype)])
    return from_array(data, transfer=transfer, white=white, source=str(p), notes=tuple(notes))
