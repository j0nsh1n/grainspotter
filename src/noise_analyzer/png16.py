"""Reads 16-bit colour PNG files, which Pillow would hand back cut to 8 bits.

Only zlib and numpy are used. The five PNG filters each predict a byte from the
byte one pixel to the left, the one above and the one above and to the left, so
a pixel can be undone as soon as those three are. Pixels on one anti-diagonal
(row plus column the same) do not need each other, so each diagonal is undone
in one numpy step. The file is checked as it is read: signature, every chunk's
length and checksum, the sizes in the header and the size of the inflated data.

A picture's orientation is noticed only when it is in an `eXIf` chunk. An orientation kept in
XMP or in a "Raw profile type exif" text chunk is not noticed for 16-bit files (Pillow's
reader for 8-bit files finds both), so such a file is read as stored, without the note that
the loader adds for an `eXIf` orientation. No reader for those two was added.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import as_strided

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_RGB, _RGBA = 2, 6
_CHANNELS = {_RGB: 3, _RGBA: 4}
# The most inflated bytes taken from one file: a 16-bit RGBA picture of 134 million pixels.
MAX_INFLATED = 2**30
# The unfiltering takes one numpy step per anti-diagonal, so its time grows with width plus
# height whatever the size of the file: a 1 x 400,000 file of 4 KB took 7 s with Paeth rows
# (32 s on a slower machine). A square picture at this limit is 100,000 x 100,000, far past
# MAX_INFLATED, so only very long and thin files are met by it.
MAX_SIDE_SUM = 200_000


@dataclass(frozen=True)
class Png16:
    """What a 16-bit colour PNG holds that the loader uses."""

    pixels: np.ndarray  # (H, W, 3) or (H, W, 4), uint16
    key: tuple[int, int, int] | None  # an RGB colour that is fully transparent
    frames: int  # more than 1 for an animated file, whose first frame is read
    exif: bytes | None


def is_colour_16(head: bytes) -> bool:
    """Whether the first bytes of a file are a PNG signature and a 16-bit RGB or RGBA header."""
    return len(head) >= 26 and head[:8] == SIGNATURE and head[24] == 16 and head[25] in _CHANNELS


def read_png16(path: str | Path) -> Png16:
    """Reads a non-interlaced 16-bit RGB or RGBA PNG; a damaged or other file is a ValueError."""
    p = Path(path)
    data = p.read_bytes()
    if data[:8] != SIGNATURE:
        raise ValueError(f"{p}: not a PNG file (the signature is wrong)")
    chunks = _chunks(data, p)
    if not chunks or chunks[0][0] != b"IHDR" or len(chunks[0][1]) != 13:
        raise ValueError(f"{p}: the PNG header chunk is missing or the wrong size")
    width, height, depth, colour, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", chunks[0][1]
    )
    if depth != 16 or colour not in _CHANNELS:
        raise ValueError(f"{p}: not a 16-bit RGB or RGBA PNG")
    if interlace != 0:
        raise ValueError(
            f"{p}: interlaced 16-bit PNG files are not read; save it without interlacing"
        )
    if compression != 0 or filtering != 0:
        raise ValueError(f"{p}: unknown PNG compression or filter method")
    if not (0 < width < 2**31 and 0 < height < 2**31):
        raise ValueError(f"{p}: the PNG header gives a size of {width} x {height}")
    if width + height > MAX_SIDE_SUM:
        raise ValueError(
            f"{p}: {width} x {height} is too long and thin for the reader "
            f"(width plus height may be at most {MAX_SIDE_SUM:,})"
        )
    channels = _CHANNELS[colour]
    stride = width * channels * 2
    expected = height * (1 + stride)
    if expected > MAX_INFLATED:
        raise ValueError(
            f"{p}: {width} x {height} 16-bit pixels are more than the reader takes "
            f"({MAX_INFLATED // 2**20} MiB inflated)"
        )
    deflated = b"".join(body for tag, body in chunks if tag == b"IDAT")
    if not deflated:
        raise ValueError(f"{p}: the PNG has no pixel data")
    raw = _inflate(deflated, expected, p)
    pixels = _unfilter(raw, width, height, channels * 2, p).view(">u2").astype(np.uint16)
    pixels = pixels.reshape(height, width, channels)
    return Png16(pixels, _key(chunks, colour, p), _frames(chunks), _exif(chunks))


def _chunks(data: bytes, p: Path) -> list[tuple[bytes, bytes]]:
    """Every chunk up to IEND, each one's checksum checked."""
    found: list[tuple[bytes, bytes]] = []
    at = 8
    while True:
        if at + 8 > len(data):
            raise ValueError(f"{p}: the PNG ends early (no IEND chunk)")
        length, tag = struct.unpack(">I4s", data[at : at + 8])
        end = at + 8 + length
        if length > 2**31 - 1 or end + 4 > len(data):
            raise ValueError(f"{p}: the PNG ends early inside a {tag.decode('latin-1')} chunk")
        body = data[at + 8 : end]
        (crc,) = struct.unpack(">I", data[end : end + 4])
        if zlib.crc32(tag + body) != crc:
            raise ValueError(f"{p}: the checksum of a {tag.decode('latin-1')} chunk is wrong")
        found.append((tag, body))
        if tag == b"IEND":
            return found
        at = end + 4


def _inflate(deflated: bytes, expected: int, p: Path) -> bytes:
    """The pixel bytes, which must be exactly the size the header implies."""
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(deflated, expected + 1)
    except zlib.error as err:
        raise ValueError(f"{p}: the PNG pixel data cannot be inflated ({err})") from None
    if len(raw) > expected or stream.unconsumed_tail or stream.unused_data:
        raise ValueError(f"{p}: the PNG holds more pixel data than its header implies")
    if len(raw) < expected or not stream.eof:
        raise ValueError(f"{p}: the PNG pixel data ends early")
    return raw


def _unfilter(raw: bytes, width: int, height: int, bpp: int, p: Path) -> np.ndarray:
    """Undoes the row filters; returns (H, W * bpp) bytes."""
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, 1 + width * bpp)
    kinds = rows[:, 0]
    present = {int(k) for k in np.unique(kinds)}
    if present - {0, 1, 2, 3, 4}:
        raise ValueError(f"{p}: a PNG row names a filter type that does not exist")
    filt = np.ascontiguousarray(rows[:, 1:])
    # A row and a column of zeros stand for the pixels outside the picture.
    padded = np.zeros((height + 1) * (width + 1) * bpp, dtype=np.uint8)
    row_step = (width + 1) * bpp
    filt_flat = filt.reshape(-1)
    for d in range(height + width - 1):
        y0, y1 = max(0, d - width + 1), min(height - 1, d)
        n = y1 - y0 + 1
        here = ((y0 + 1) * (width + 1) + (d - y0 + 1)) * bpp
        diag = (n, bpp), (width * bpp, 1)
        out = as_strided(padded[here:], *diag)
        f = as_strided(filt_flat[(y0 * width + d - y0) * bpp :], diag[0], ((width - 1) * bpp, 1))
        kind = kinds[y0 : y1 + 1, np.newaxis]
        if present == {0}:
            out[:] = f
            continue
        left = as_strided(padded[here - bpp :], *diag)
        up = as_strided(padded[here - row_step :], *diag)
        corner = as_strided(padded[here - row_step - bpp :], *diag)
        guess = np.zeros((n, bpp), dtype=np.uint8)
        if 1 in present:
            guess = np.where(kind == 1, left, guess)
        if 2 in present:
            guess = np.where(kind == 2, up, guess)
        if 3 in present:
            mean = (left.astype(np.uint16) + up) >> 1
            guess = np.where(kind == 3, mean.astype(np.uint8), guess)
        if 4 in present:
            guess = np.where(kind == 4, _paeth(left, up, corner), guess)
        out[:] = f + guess
    return np.ascontiguousarray(
        padded.reshape(height + 1, width + 1, bpp)[1:, 1:].reshape(height, width * bpp)
    )


def _paeth(left: np.ndarray, up: np.ndarray, corner: np.ndarray) -> np.ndarray:
    """Whichever of left, up and corner is nearest left + up - corner, ties in that order."""
    a, b, c = left.astype(np.int16), up.astype(np.int16), corner.astype(np.int16)
    # The distances of left + up - corner from left, from up and from corner.
    near_a, near_b, near_c = np.abs(b - c), np.abs(a - c), np.abs(a + b - 2 * c)
    take_a = (near_a <= near_b) & (near_a <= near_c)
    return np.where(take_a, left, np.where(near_b <= near_c, up, corner))


def _key(chunks: list[tuple[bytes, bytes]], colour: int, p: Path) -> tuple[int, int, int] | None:
    """The transparent colour of an RGB file, if it names one."""
    if colour != _RGB:
        return None
    for tag, body in chunks:
        if tag == b"tRNS":
            if len(body) != 6:
                raise ValueError(f"{p}: the PNG transparency chunk is the wrong size")
            r, g, b = struct.unpack(">3H", body)
            return r, g, b
    return None


def _frames(chunks: list[tuple[bytes, bytes]]) -> int:
    for tag, body in chunks:
        if tag == b"acTL" and len(body) >= 4:
            return int(struct.unpack(">I", body[:4])[0])
    return 1


def _exif(chunks: list[tuple[bytes, bytes]]) -> bytes | None:
    return next((body for tag, body in chunks if tag == b"eXIf"), None)
