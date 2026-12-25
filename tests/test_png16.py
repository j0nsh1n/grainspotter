"""The 16-bit colour PNG reader, on files written by hand.

Each file is built here with a plain byte-by-byte version of the five filters
as the PNG specification states them, so the reader is checked against the
picture that went in, not against its own output.
"""

import struct
import tracemalloc
import zlib

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import from_array, load_image
from noise_analyzer.png16 import SIGNATURE, read_png16

NONE, SUB, UP, AVERAGE, PAETH = range(5)


def chunk(tag, body):
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filtered(pixels, kinds):
    """The scanlines of `pixels` ((H, W, C) uint16), row y filtered with kinds[y % len(kinds)]."""
    height, width, channels = pixels.shape
    bpp = 2 * channels
    rows = pixels.astype(">u2").reshape(height, width * bpp // 2).view(np.uint8)
    out = bytearray()
    for y in range(height):
        kind = kinds[y % len(kinds)]
        row = rows[y].tolist()
        prior = rows[y - 1].tolist() if y else [0] * len(row)
        line = bytearray([kind])
        for i, value in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b = prior[i]
            c = prior[i - bpp] if i >= bpp else 0
            guess = (0, a, b, (a + b) // 2, paeth(a, b, c))[kind]
            line.append((value - guess) % 256)
        out += line
    return bytes(out)


def idat_chunks(deflated, parts):
    step = -(-len(deflated) // parts)
    return b"".join(chunk(b"IDAT", deflated[i : i + step]) for i in range(0, len(deflated), step))


def png_bytes(
    width, height, colour, scanlines, *, interlace=0, extra=(), depth=16, tail=(), parts=1
):
    head = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, interlace)
    middle = b"".join(chunk(tag, body) for tag, body in extra)
    return (
        SIGNATURE
        + chunk(b"IHDR", head)
        + middle
        + idat_chunks(zlib.compress(scanlines), parts)
        + b"".join(chunk(tag, body) for tag, body in tail)
        + chunk(b"IEND", b"")
    )


def write(path, pixels, kinds=(NONE,), **kw):
    height, width, channels = pixels.shape
    colour = {3: 2, 4: 6}[channels]
    path.write_bytes(png_bytes(width, height, colour, filtered(pixels, kinds), **kw))
    return path


def picture(height, width, channels, seed, spread=65536):
    rng = np.random.default_rng(seed)
    return rng.integers(0, spread, size=(height, width, channels)).astype(np.uint16)


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("kind", [NONE, SUB, UP, AVERAGE, PAETH])
@pytest.mark.parametrize("spread", [65536, 300])
def test_every_filter_gives_back_the_picture_that_went_in(tmp_path, channels, kind, spread):
    # A narrow spread makes the three neighbours close, which sends Paeth down each branch.
    pixels = picture(9, 7, channels, kind, spread)
    path = write(tmp_path / "a.png", pixels, (kind,))
    assert np.array_equal(read_png16(path).pixels, pixels)


@pytest.mark.parametrize("channels", [3, 4])
def test_rows_with_different_filters_are_each_undone(tmp_path, channels):
    pixels = picture(31, 23, channels, 7, 500)
    path = write(tmp_path / "a.png", pixels, (PAETH, NONE, AVERAGE, SUB, UP, UP, PAETH, SUB))
    assert np.array_equal(read_png16(path).pixels, pixels)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (2, 2)])
def test_pictures_one_pixel_wide_or_high_are_read(tmp_path, shape):
    pixels = picture(*shape, 3, 7, 40000)
    path = write(tmp_path / "a.png", pixels, (UP, PAETH, AVERAGE, SUB, NONE))
    assert np.array_equal(read_png16(path).pixels, pixels)


def test_the_low_byte_is_kept_and_the_high_byte_is_the_big_end(tmp_path):
    pixels = np.array([[[0x1234, 0x00FF, 0xFF00]]], dtype=np.uint16)
    path = write(tmp_path / "a.png", pixels)
    assert read_png16(path).pixels.tolist() == [[[0x1234, 0x00FF, 0xFF00]]]


def test_pillow_reads_the_same_file_with_the_high_bytes_only(tmp_path):
    # An independent decoder of the same bytes; Pillow keeps the high byte of 16-bit colour.
    pixels = picture(12, 10, 3, 5)
    path = write(tmp_path / "a.png", pixels, (PAETH, AVERAGE, UP, SUB))
    with Image.open(path) as im:
        cut = np.asarray(im)
    assert np.array_equal(cut, (read_png16(path).pixels >> 8).astype(np.uint8))


def test_load_image_reads_16bit_colour_with_every_bit(tmp_path):
    pixels = picture(8, 9, 3, 11, 60000) + 1
    image = load_image(write(tmp_path / "a.png", pixels, (PAETH, SUB)))
    expected = from_array(pixels)
    assert np.array_equal(image.luma, expected.luma)
    assert (image.white, image.bit_depth) == (65535.0, 16)
    assert (image.at_high == expected.at_high).all() and (image.at_low == expected.at_low).all()


def test_alpha_is_handled_as_it_is_for_8_bit_files(tmp_path):
    pixels = picture(6, 6, 4, 2, 60000) + 1
    pixels[:, :, 3] = 65535
    pixels[1, 2, 3] = 0
    pixels[4, 4, 3] = 0
    pixels[3, 3, 3] = 1  # nearly clear is still seen
    image = load_image(write(tmp_path / "a.png", pixels, (UP,)))
    expected = from_array(pixels)
    assert np.array_equal(image.invalid, expected.invalid)
    assert int(image.invalid.sum()) == 2
    assert any("2 fully transparent" in n for n in image.notes)
    assert np.array_equal(image.luma, expected.luma)


def test_a_transparent_colour_leaves_those_pixels_out(tmp_path):
    pixels = picture(5, 5, 3, 4, 60000) + 1
    pixels[2, 2] = (1000, 2000, 3000)
    pixels[0, 4] = (1000, 2000, 3000)
    pixels[1, 1] = (1000, 2000, 3001)  # one count off is not the key
    key = struct.pack(">3H", 1000, 2000, 3000)
    path = write(tmp_path / "a.png", pixels, extra=[(b"tRNS", key)])
    image = load_image(path)
    assert int(image.invalid.sum()) == 2
    assert bool(image.invalid[2, 2]) and bool(image.invalid[0, 4]) and not image.invalid[1, 1]
    assert any("2 fully transparent" in n for n in image.notes)


def test_a_file_that_is_not_in_the_key_colour_has_no_transparent_pixels(tmp_path):
    pixels = picture(5, 5, 3, 4, 60000) + 1
    key = struct.pack(">3H", 0, 0, 0)
    image = load_image(write(tmp_path / "a.png", pixels, extra=[(b"tRNS", key)]))
    assert int(image.invalid.sum()) == 0


def test_an_animated_file_says_only_its_first_frame_was_read(tmp_path):
    path = write(
        tmp_path / "a.png", picture(4, 4, 3, 1), extra=[(b"acTL", struct.pack(">II", 3, 0))]
    )
    assert any("3 frames; only the first was read" in n for n in load_image(path).notes)


def test_an_exif_rotation_is_named_and_not_applied(tmp_path):
    # Big-endian TIFF header, one entry: tag 0x0112 (orientation), type 3 (short), value 6.
    exif = b"MM\x00\x2a\x00\x00\x00\x08" + struct.pack(">HHHIHH", 1, 0x0112, 3, 1, 6, 0) + bytes(4)
    path = write(tmp_path / "a.png", picture(4, 4, 3, 1), extra=[(b"eXIf", exif)])
    assert any("EXIF orientation 6 was not applied" in n for n in load_image(path).notes)


def test_a_damaged_exif_block_is_ignored(tmp_path):
    path = write(tmp_path / "a.png", picture(4, 4, 3, 1), extra=[(b"eXIf", b"not a tiff")])
    assert not any("EXIF" in n for n in load_image(path).notes)


def raw_file(tmp_path, data):
    path = tmp_path / "bad.png"
    path.write_bytes(data)
    return path


def good(tmp_path):
    return write(tmp_path / "good.png", picture(6, 5, 3, 1)).read_bytes()


def test_a_wrong_signature_is_refused(tmp_path):
    data = bytearray(good(tmp_path))
    data[1] = ord("X")
    with pytest.raises(ValueError, match="signature"):
        read_png16(raw_file(tmp_path, bytes(data)))


@pytest.mark.parametrize("where", ["header", "pixels", "end"])
def test_a_flipped_bit_in_any_chunk_is_a_checksum_error(tmp_path, where):
    data = bytearray(good(tmp_path))
    at = {"header": 20, "pixels": data.index(b"IDAT") + 8, "end": len(data) - 6}[where]
    data[at] ^= 0x10
    with pytest.raises(ValueError, match="checksum"):
        read_png16(raw_file(tmp_path, bytes(data)))


def test_a_file_cut_short_is_refused_wherever_it_is_cut(tmp_path):
    data = good(tmp_path)
    for cut in (30, 40, data.index(b"IDAT") + 10, len(data) - 20, len(data) - 1):
        with pytest.raises(ValueError, match="ends early"):
            read_png16(raw_file(tmp_path, data[:cut]))


def test_pixel_data_that_ends_early_is_refused(tmp_path):
    pixels = picture(6, 5, 3, 1)
    lines = filtered(pixels, (NONE,))
    # One row short, and then a whole stream cut off in the middle.
    short = png_bytes(5, 6, 2, lines[: -(1 + 5 * 6)])
    with pytest.raises(ValueError, match="pixel data ends early"):
        read_png16(raw_file(tmp_path, short))
    body = zlib.compress(lines)[:-12]
    cut = SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 5, 6, 16, 2, 0, 0, 0))
    cut += chunk(b"IDAT", body) + chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="pixel data ends early|inflated"):
        read_png16(raw_file(tmp_path, cut))


def test_more_pixel_data_than_the_header_implies_is_refused_without_inflating_it_all(tmp_path):
    # 200 MB of zeros squeeze to about 200 KB; the header allows 5 * 6 * 6 + 6 bytes.
    bomb = png_bytes(5, 6, 2, bytes(200 * 2**20))
    with pytest.raises(ValueError, match="more pixel data"):
        read_png16(raw_file(tmp_path, bomb))


def test_a_header_that_claims_an_enormous_picture_is_refused_before_inflating(tmp_path):
    big = png_bytes(100_000, 100_000, 6, bytes(100))
    with pytest.raises(ValueError, match="more than the reader takes"):
        read_png16(raw_file(tmp_path, big))


def test_a_row_naming_a_filter_that_does_not_exist_is_refused(tmp_path):
    lines = bytearray(filtered(picture(3, 3, 3, 1), (NONE,)))
    lines[1 + 3 * 6] = 5
    with pytest.raises(ValueError, match="filter type"):
        read_png16(raw_file(tmp_path, png_bytes(3, 3, 2, bytes(lines))))


def test_an_interlaced_file_is_refused_with_a_clear_message(tmp_path):
    path = raw_file(
        tmp_path, png_bytes(4, 4, 2, filtered(picture(4, 4, 3, 1), (NONE,)), interlace=1)
    )
    with pytest.raises(ValueError, match="interlaced"):
        load_image(path)


def test_a_file_with_no_pixel_data_or_no_end_is_refused(tmp_path):
    head = SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 16, 2, 0, 0, 0))
    with pytest.raises(ValueError, match="no pixel data"):
        read_png16(raw_file(tmp_path, head + chunk(b"IEND", b"")))
    with pytest.raises(ValueError, match="ends early"):
        read_png16(raw_file(tmp_path, head))


def test_a_header_with_a_zero_size_or_a_wrong_length_is_refused(tmp_path):
    lines = filtered(picture(2, 2, 3, 1), (NONE,))
    with pytest.raises(ValueError, match="size of 0 x 2"):
        read_png16(raw_file(tmp_path, png_bytes(0, 2, 2, lines)))
    short = SIGNATURE + chunk(b"IHDR", bytes(5)) + chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="header chunk"):
        read_png16(raw_file(tmp_path, short))


def test_a_transparency_chunk_of_the_wrong_size_is_refused(tmp_path):
    path = write(tmp_path / "a.png", picture(2, 2, 3, 1), extra=[(b"tRNS", bytes(2))])
    with pytest.raises(ValueError, match="transparency"):
        read_png16(path)


def test_other_kinds_of_png_are_not_this_readers(tmp_path):
    path = tmp_path / "eight.png"
    path.write_bytes(png_bytes(2, 2, 2, bytes(2 * (1 + 6)), depth=8))
    with pytest.raises(ValueError, match="not a 16-bit RGB or RGBA"):
        read_png16(path)


def _chunks_of(data):
    found, at = [], 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        found.append((data[at + 4 : at + 8], data[at + 8 : at + 8 + length]))
        at += 12 + length
    return found


def _damaged(rng, pixels, kinds):
    """A file whose damage sits under correct checksums, so the code after them is reached."""
    exif = Image.Exif()
    exif[274] = 6
    extra = [(b"acTL", struct.pack(">II", 2, 0)), (b"tRNS", bytes(6)), (b"eXIf", exif.tobytes())]
    lines = bytearray(filtered(pixels, kinds))
    height, width, channels = pixels.shape
    head = bytearray(struct.pack(">IIBBBBB", width, height, 16, 2 if channels == 3 else 6, 0, 0, 0))
    where = int(rng.integers(0, 5))
    for _ in range(int(rng.integers(1, 4))):
        if where == 0:  # filter bytes and pixel bytes, then compressed again
            row_size = 1 + width * channels * 2
            at = int(rng.integers(0, len(lines)))
            if rng.random() < 0.5:
                at -= at % row_size
            lines[at] = int(rng.integers(0, 8))
        elif where == 1:  # the header fields
            head[int(rng.integers(0, 13))] = int(rng.integers(0, 256))
        elif where == 2:  # the bodies of the transparency, animation and EXIF chunks
            k = int(rng.integers(0, len(extra)))
            body = bytearray(extra[k][1])
            body[int(rng.integers(0, len(body)))] = int(rng.integers(0, 256))
            extra[k] = (extra[k][0], bytes(body))
    deflated = bytearray(zlib.compress(bytes(lines)))
    if where == 3:  # the compressed stream itself
        deflated[int(rng.integers(2, len(deflated)))] = int(rng.integers(0, 256))
    if where == 4:  # a length that no longer fits the chunk
        extra[int(rng.integers(0, len(extra)))] = (b"tRNS", bytes(int(rng.integers(0, 12))))
    return (
        SIGNATURE
        + chunk(b"IHDR", bytes(head))
        + b"".join(chunk(tag, body) for tag, body in extra)
        + chunk(b"IDAT", bytes(deflated))
        + chunk(b"IEND", b"")
    )


def test_hostile_files_never_crash_with_anything_but_a_value_error(tmp_path):
    # Every file here has valid checksums, so the damage is met by the inflating, the filter
    # rules, the transparency and animation chunks and the EXIF reading, not by the checksums.
    rng = np.random.default_rng(0)
    pixels = picture(6, 5, 3, 1)
    outcomes = {}
    for _ in range(400):
        path = raw_file(tmp_path, _damaged(rng, pixels, (PAETH, SUB, UP, AVERAGE, NONE)))
        try:
            read_png16(path)
            load_image(path)  # the EXIF and transparency handling of the loader
            seen = "read"
        except ValueError as err:
            text = str(err)
            seen = next(
                (
                    word
                    for word in (
                        "checksum",
                        "inflated",
                        "more pixel data",
                        "pixel data ends early",
                        "filter type",
                        "transparency",
                        "header",
                        "size of",
                        "not a 16-bit",
                        "unknown PNG",
                        "interlaced",
                        "too long",
                        "more than the reader",
                        "ends early",
                    )
                    if word in text
                ),
                "other",
            )
        outcomes[seen] = outcomes.get(seen, 0) + 1
    assert "checksum" not in outcomes, outcomes
    for stage in ("read", "filter type", "inflated", "transparency"):
        assert outcomes.get(stage, 0) >= 5, outcomes
    assert sum(outcomes.values()) == 400


def test_pixel_data_split_over_several_idat_chunks_is_joined(tmp_path):
    pixels = picture(12, 9, 4, 3, 700)
    lines = filtered(pixels, (PAETH, SUB, UP))
    path = raw_file(tmp_path, png_bytes(9, 12, 6, lines, parts=5))
    assert path.read_bytes().count(b"IDAT") == 5
    assert np.array_equal(read_png16(path).pixels, pixels)


def test_bytes_after_the_end_of_the_pixel_stream_are_refused(tmp_path):
    lines = filtered(picture(3, 3, 3, 1), (NONE,))
    head = SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 3, 16, 2, 0, 0, 0))
    for extra in (b"junk", zlib.compress(b"more")):
        body = chunk(b"IDAT", zlib.compress(lines) + extra) + chunk(b"IEND", b"")
        with pytest.raises(ValueError, match="more pixel data"):
            read_png16(raw_file(tmp_path, head + body))


def test_a_stream_that_lacks_only_its_closing_checksum_is_refused(tmp_path):
    lines = filtered(picture(3, 3, 3, 1), (NONE,))
    head = SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 3, 16, 2, 0, 0, 0))
    body = chunk(b"IDAT", zlib.compress(lines)[:-4]) + chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="ends early"):
        read_png16(raw_file(tmp_path, head + body))


def test_a_bomb_is_stopped_after_a_little_more_than_the_header_allows(tmp_path):
    path = raw_file(tmp_path, png_bytes(5, 6, 2, bytes(100 * 2**20)))
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="more pixel data"):
            read_png16(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * 2**20, f"{peak / 2**20:.0f} MiB were held while refusing it"


def test_the_size_limit_lies_between_8k_square_and_16k_square(tmp_path):
    # 8192 x 8192 of 16-bit RGBA is 512 MiB inflated and passes the size check (and then
    # fails for the data being short); 16384 x 16384 is 2 GiB and does not.
    ok = raw_file(tmp_path, png_bytes(8192, 8192, 6, bytes(100)))
    with pytest.raises(ValueError, match="ends early"):
        read_png16(ok)
    huge = raw_file(tmp_path, png_bytes(16384, 16384, 6, bytes(100)))
    with pytest.raises(ValueError, match="more than the reader takes"):
        read_png16(huge)


def test_a_very_long_and_thin_file_is_refused_before_its_diagonals_are_walked(tmp_path):
    # The time grows with width plus height, not with the size of the file: 4 KB of Paeth rows
    # 400,000 long took seconds. The limit sits at 200,000 for the sum.
    for width, height in ((1, 200_001), (200_001, 1), (100_000, 100_001)):
        path = raw_file(tmp_path, png_bytes(width, height, 2, bytes(100)))
        with pytest.raises(ValueError, match="too long and thin"):
            read_png16(path)
    # Exactly at the limit it is not this rule that refuses it (the short data is).
    at_limit = raw_file(tmp_path, png_bytes(1, 199_999, 2, bytes(100)))
    with pytest.raises(ValueError, match="ends early"):
        read_png16(at_limit)
