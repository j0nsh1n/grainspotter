"""Build step 1: loading, the result shape, noise level, clipping, whiteness.

Every expected value comes from the math in docs/math-walkthrough.html
(sections 2 and 8), never from what the code returned. The median rule's
relative scatter from n blocks is 1.1664 / sqrt(n); "k spreads" below means
k times that.
"""

import json
import math
import struct
import zlib
from statistics import NormalDist

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze, build_report, from_array, load_image, write_report
from noise_analyzer.cli import main
from noise_analyzer.measure import (
    clipped_fraction,
    compute_bands,
    curve_gaps,
    median_abs,
    noise_level,
    whiteness_ratio,
)

LUMA_GAIN = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)  # 0.7496
SCATTER = 1.1664  # derived on the page; not read from the code under test
MAD_K = 0.6744897501960817  # the normal CDF reaches 3/4 here
ROUNDING = 1 / 12  # variance added by rounding to whole levels


def spreads(shape, k):
    return k * SCATTER / math.sqrt((shape[0] // 2) * (shape[1] // 2))


def noise(shape, sigma, seed):
    return sigma * np.random.default_rng(seed).standard_normal(shape)


def as_8bit(values):
    """Rounded to whole levels and kept clear of 0 and 255, so nothing is pinned."""
    return np.clip(np.rint(values), 1, 254).astype(np.uint8)


def read_level(data, **kw):
    image = from_array(data, **kw)
    return noise_level(compute_bands(image), image)


def read_ratio(data, **kw):
    return whiteness_ratio(compute_bands(from_array(data, **kw)))


def assert_within(actual, expected, rel):
    assert actual is not None
    off = abs(actual - expected) / abs(expected)
    assert off <= rel, f"got {actual:.5g}, want {expected:.5g} within {rel:.2%}, off by {off:.2%}"


def by_name(results):
    return {r.name: r for r in results}


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def write_png(path, width, height, bit_depth, colour_type, rows, extra=()):
    """A PNG written by hand, for kinds Pillow will not save."""

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    head = struct.pack(">IIBBBBB", width, height, bit_depth, colour_type, 0, 0, 0)
    middle = b"".join(chunk(tag, body) for tag, body in extra)
    body = chunk(b"IHDR", head) + middle + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)


def write_tiff(path, pixels, photometric=2):
    """An uncompressed 16-bit TIFF written by hand; Pillow will not save colour this deep.

    `photometric` 2 is RGB and 5 is the four inks of print.
    """
    height, width, channels = pixels.shape
    raster = pixels.astype("<u2").tobytes()
    count = 10
    bits_at = 8 + 2 + 12 * count + 4
    raster_at = bits_at + 2 * channels

    def short(tag, value):
        return struct.pack("<HHIHH", tag, 3, 1, value, 0)

    def long(tag, kind, n, value):
        return struct.pack("<HHII", tag, kind, n, value)

    entries = [
        short(256, width), short(257, height), long(258, 3, channels, bits_at), short(259, 1),
        short(262, photometric), long(273, 4, 1, raster_at), short(277, channels),
        short(278, height), long(279, 4, 1, len(raster)), short(284, 1),
    ]  # fmt: skip
    directory = struct.pack("<H", count) + b"".join(entries) + struct.pack("<I", 0)
    depths = struct.pack(f"<{channels}H", *([16] * channels))
    path.write_bytes(b"II*\x00" + struct.pack("<I", 8) + directory + depths + raster)


def blur(a, e):
    """The kernel [e, 1 - 2e, e] across and then down; e = 1/4 is the 3x3 binomial blur."""
    p = np.pad(a, 1, mode="edge")
    rows = e * p[:, :-2] + (1 - 2 * e) * p[:, 1:-1] + e * p[:, 2:]
    return e * rows[:-2] + (1 - 2 * e) * rows[1:-1] + e * rows[2:]


# ---------- loading ----------


def test_8bit_png_keeps_values_scale_and_marks_limits(tmp_path):
    data = np.array([[0, 17], [128, 255]], dtype=np.uint8)
    path = tmp_path / "a.png"
    Image.fromarray(data).save(path)
    image = load_image(path)
    assert image.luma.dtype == np.float32 and image.luma.shape == (2, 2)
    assert np.array_equal(image.luma, data.astype(np.float32))
    assert (image.white, image.bit_depth, image.channels) == (255.0, 8, 1)
    assert (image.white_assumed, image.step, image.notes) == (False, 1.0, ())
    assert (image.transfer, image.transfer_assumed) == ("srgb", True)
    assert np.array_equal(image.at_low, data == 0)
    assert np.array_equal(image.at_high, data == 255)


def test_16bit_png_is_not_rescaled(tmp_path):
    data = np.array([[0, 1], [40000, 65535]], dtype=np.uint16)
    path = tmp_path / "a.png"
    Image.fromarray(data).save(path)
    image = load_image(path)
    assert np.array_equal(image.luma, data.astype(np.float32))
    assert (image.white, image.bit_depth) == (65535.0, 16)
    assert bool(image.at_high[1, 1]) and bool(image.at_low[0, 0])


def test_16bit_colour_png_is_read_with_every_bit(tmp_path):
    row = b"\x00" + struct.pack(">6H", 40000, 20000, 10000, 300, 200, 100)
    write_png(tmp_path / "deep.png", 2, 2, 16, 2, row * 2)
    with Image.open(tmp_path / "deep.png") as im:
        assert im.size == (2, 2)  # a real PNG, which Pillow would hand back as 8-bit
    image = load_image(tmp_path / "deep.png")
    first, second = (
        np.array(v) @ np.array([0.2126, 0.7152, 0.0722])
        for v in ((40000, 20000, 10000), (300, 200, 100))
    )
    assert np.allclose(image.luma, [[first, second]] * 2, rtol=1e-6)
    assert (image.white, image.bit_depth) == (65535.0, 16)


def test_other_16bit_colour_files_are_refused_too(tmp_path):
    pixels = np.array([[[40000, 20000, 10000], [300, 200, 100]]] * 2)
    write_tiff(tmp_path / "deep.tiff", pixels)
    (tmp_path / "deep.ppm").write_bytes(
        b"P6\n# deep\n2 2\n65535\n" + pixels.astype(">u2").tobytes()
    )
    for name in ("deep.tiff", "deep.ppm"):
        with Image.open(tmp_path / name) as im:
            assert im.size == (2, 2)
        with pytest.raises(ValueError, match="cut to 8 bits"):
            load_image(tmp_path / name)


def test_16bit_grey_pgm_keeps_its_values(tmp_path):
    data = np.array([[0, 1], [40000, 65535]], dtype=np.uint16)
    path = tmp_path / "a.pgm"
    path.write_bytes(b"P5\n2 2\n65535\n" + data.astype(">u2").tobytes())
    image = load_image(path)
    assert np.array_equal(image.luma, data.astype(np.float32))
    assert (image.white, image.bit_depth) == (65535.0, 16)
    assert any("32-bit integer" in note for note in image.notes)


def test_float_tiff_keeps_values_above_one(tmp_path):
    data = np.array([[0.25, 1.0], [7.5, 0.5]], dtype=np.float32)
    path = tmp_path / "a.tiff"
    Image.fromarray(data).save(path)
    image = load_image(path)
    assert np.array_equal(image.luma, data)
    assert (image.white, image.white_assumed, image.bit_depth) == (1.0, True, None)
    assert (image.transfer, image.transfer_assumed) == ("linear", True)


def test_colour_npy_becomes_weighted_brightness(tmp_path):
    data = np.full((4, 4, 3), 0.3, dtype=np.float32)
    data[0, 0] = (0.2, 0.5, 0.9)
    path = tmp_path / "a.npy"
    np.save(path, data)
    image = load_image(path, transfer="srgb")
    assert image.channels == 3 and not image.transfer_assumed
    # The weights sum to 1, so equal channels pass through unchanged.
    assert image.luma[1, 1] == pytest.approx(0.3, rel=1e-6)
    assert image.luma[0, 0] == pytest.approx(0.2126 * 0.2 + 0.7152 * 0.5 + 0.0722 * 0.9, rel=1e-6)


def test_animated_file_gives_its_first_frame_and_says_so(tmp_path):
    frames = [Image.fromarray(np.full((8, 8), v, dtype=np.uint8)) for v in (10, 200)]
    path = tmp_path / "a.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    image = load_image(path)
    assert np.all(image.luma == 10)
    assert any("2 frames" in note for note in image.notes)


def test_a_stored_rotation_is_reported_and_not_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate a quarter turn to view"
    path = tmp_path / "a.jpg"
    Image.fromarray(np.full((8, 16), 128, dtype=np.uint8)).save(path, exif=exif)
    image = load_image(path)
    assert (image.width, image.height) == (16, 8)
    assert any("orientation 6" in note for note in image.notes)


def test_palette_picture_gives_its_colours_not_its_indices(tmp_path):
    im = Image.new("P", (4, 4), 0)
    im.putpalette([10, 10, 10, 200, 100, 50] + [0] * 762)
    im.putpixel((1, 2), 1)
    path = tmp_path / "a.png"
    im.save(path)
    image = load_image(path)
    assert image.channels == 3
    assert image.luma[0, 0] == pytest.approx(10, rel=1e-6)
    assert image.luma[2, 1] == pytest.approx(0.2126 * 200 + 0.7152 * 100 + 0.0722 * 50, rel=1e-6)


def test_one_bit_picture_loads_and_counts_as_fully_pinned(tmp_path):
    bits = np.random.default_rng(1).random((64, 64)) < 0.5
    path = tmp_path / "a.png"
    Image.fromarray(bits).save(path)
    image = load_image(path)
    assert (image.white, image.bit_depth) == (1.0, 1)
    results = analyze(image)
    assert by_name(results)["clipped_fraction"].value == 1.0
    assert by_name(results)["noise_level"].value is None
    write_report(tmp_path / "r.json", build_report(image, results))


def test_a_transparent_colour_key_leaves_its_pixels_out(tmp_path):
    grey = np.full((4, 4), 50, dtype=np.uint8)
    grey[0, 0] = 7
    Image.fromarray(grey).save(tmp_path / "grey.png", transparency=7)
    colour = np.full((4, 4, 3), 50, dtype=np.uint8)
    colour[0, 0] = (1, 2, 3)
    Image.fromarray(colour).save(tmp_path / "colour.png", transparency=(1, 2, 3))
    deep = np.full((4, 4), 5000, dtype=np.uint16)
    deep[0, 0] = 7
    Image.fromarray(deep).save(tmp_path / "deep.png", transparency=7)
    for name in ("grey.png", "colour.png", "deep.png"):
        image = load_image(tmp_path / name)
        assert bool(image.invalid[0, 0]) and int(image.invalid.sum()) == 1, name
    assert load_image(tmp_path / "deep.png").luma[1, 1] == 5000


def test_cmyk_ink_becomes_light_and_is_not_read_as_colour_plus_alpha(tmp_path):
    ink = np.zeros((8, 8, 4), dtype=np.uint8)
    ink[:, :, 3] = 128  # half black ink, no coloured ink
    path = tmp_path / "a.tiff"
    Image.frombytes("CMYK", (8, 8), ink.tobytes()).save(path)
    image = load_image(path)
    # Half black ink leaves half the light: 255 * (1 - 128/255) = 127.
    assert np.all(np.abs(image.luma - 127) <= 2)
    assert not image.at_low.any() and not image.at_high.any() and not image.invalid.any()
    assert any("CMYK" in note for note in image.notes)


def test_a_pixel_is_marked_when_any_channel_is_pinned():
    data = np.full((4, 4, 3), 128, dtype=np.uint8)
    data[2, 1] = (255, 0, 0)
    image = from_array(data)
    assert bool(image.at_high[2, 1]) and bool(image.at_low[2, 1])
    assert int(image.at_high.sum()) == 1 and int(image.at_low.sum()) == 1


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError):
        from_array(np.zeros((4, 4, 5)))
    with pytest.raises(ValueError):
        from_array(np.zeros((0, 4)))


def test_wide_integers_need_their_full_scale_stated():
    shape = (512, 512)
    data = as_8bit(128 + noise(shape, 5, seed=80)).astype(np.int64)
    with pytest.raises(ValueError, match="full scale"):
        from_array(data)
    image = from_array(data, white=255)
    assert (image.white, image.white_assumed, image.bit_depth, image.step) == (
        255.0,
        False,
        None,
        1,
    )
    result = noise_level(compute_bands(image), image)
    assert_within(result.value, math.sqrt(25 + ROUNDING), spreads(shape, 5) + 0.01)
    assert result.details["in_8bit_levels"] == pytest.approx(result.value)


def test_negative_integers_are_refused():
    with pytest.raises(ValueError, match="negative"):
        from_array(np.array([[-3, 5], [7, 9]], dtype=np.int8), white=127)


@pytest.mark.parametrize("white", [0, -1, math.nan, math.inf])
def test_a_full_scale_that_is_not_a_positive_number_is_refused(white):
    with pytest.raises(ValueError, match="white"):
        from_array(np.full((4, 4), 0.5), white=white)


def test_transparent_pixels_are_left_out_and_noted():
    shape = (512, 512)
    grey = as_8bit(128 + noise(shape, 5, seed=81))
    hidden = np.zeros(shape, dtype=bool)
    hidden[:, :46] = True  # 9% of the picture, under the 10% limit on excluded blocks
    # What sits under full transparency is arbitrary; here it is much noisier.
    grey[hidden] = as_8bit(128 + noise(shape, 60, seed=82))[hidden]
    data = np.dstack([grey, grey, grey, np.where(hidden, 0, 255).astype(np.uint8)])
    image = from_array(data)
    assert np.array_equal(image.invalid, hidden)
    assert any("transparent" in note for note in image.notes)
    result = noise_level(compute_bands(image), image)
    # Measured with the hidden strip, the median rule would read 12% high.
    assert_within(result.value, math.sqrt(25 + ROUNDING), spreads(shape, 5) + 0.01)
    assert result.details["pixels_left_out"] == 512 * 46
    assert result.checks_passed


def test_values_too_large_for_the_working_precision_are_left_out(tmp_path):
    shape = (128, 128)
    data = 0.5 + noise(shape, 0.02, seed=83)
    data[3, 4], data[10, 11] = 1e39, -1e39  # finite as float64, infinite as float32
    image = from_array(data)
    assert int(image.invalid.sum()) == 2 and bool(np.all(np.isfinite(image.luma)))
    results = analyze(image)
    level = by_name(results)["noise_level"]
    assert level.details["pixels_left_out"] == 2
    assert_within(level.value, 0.02, spreads(shape, 5))
    write_report(tmp_path / "r.json", build_report(image, results))


def test_deep_files_in_rarer_formats_are_refused_too(tmp_path):
    deep = np.array([40000, 20000, 10000], dtype=">u2").tobytes()
    (tmp_path / "text.ppm").write_bytes(b"P3\n1 2\n65535\n40000 20000 10000\n300 200 100\n")
    (tmp_path / "comment.ppm").write_bytes(b"P6\n#" + b"x" * 600 + b"\n1 1\n65535\n" + deep)
    # SGI header: magic 474, verbatim storage, 2 bytes per channel, one 2 x 2 channel.
    head = struct.pack(">hBBHHHHii", 474, 0, 2, 2, 2, 2, 1, 0, 65535) + bytes(492)
    (tmp_path / "deep.sgi").write_bytes(head + np.array([40000, 300, 2, 1], dtype=">u2").tobytes())
    for name in ("text.ppm", "comment.ppm", "deep.sgi"):
        with Image.open(tmp_path / name) as im:
            assert im.mode in ("L", "RGB"), name  # Pillow reads each one as 8-bit
        with pytest.raises(ValueError, match="cut to 8 bits"):
            load_image(tmp_path / name)


def test_a_float_map_loads_with_its_values(tmp_path):
    # PFM: Pillow calls its format "PPM" too, and its third header field is a
    # scale such as -1.0, not a largest value.
    values = np.array([[0.25, 1.0], [7.5, 0.5]], dtype="<f4")
    path = tmp_path / "a.pfm"
    path.write_bytes(b"Pf\n2 2\n-1.0\n" + values.tobytes())
    image = load_image(path)
    assert sorted(image.luma.ravel().tolist()) == [0.25, 0.5, 1.0, 7.5]
    assert image.bit_depth is None


def test_16bit_ink_files_are_refused_like_16bit_colour(tmp_path):
    ink = np.full((2, 2, 4), 30000)
    write_tiff(tmp_path / "ink.tiff", ink, photometric=5)
    with Image.open(tmp_path / "ink.tiff") as im:
        assert im.mode == "CMYK"
    with pytest.raises(ValueError, match="cut to 8 bits"):
        load_image(tmp_path / "ink.tiff")


def test_a_file_the_reader_rescaled_says_so(tmp_path):
    path = tmp_path / "twelve.pgm"
    path.write_bytes(b"P5\n2 2\n4095\n" + np.array([4095, 2000, 100, 0], dtype=">u2").tobytes())
    image = load_image(path)
    assert image.luma[0, 0] == 65535  # no longer the file's own 4095
    assert any("maximum of 4095" in note for note in image.notes)


def test_a_colour_key_in_low_depth_grey_is_matched_after_the_stretch(tmp_path):
    # Four bits per pixel: values 5, 5, 5, 10 in each row, and 5 is the key.
    # Pillow stretches 5 to 85 and leaves the key at 5.
    rows = (b"\x00" + bytes([0x55, 0x5A])) * 2
    path = tmp_path / "key4.png"
    write_png(path, 4, 2, 4, 0, rows, extra=[(b"tRNS", struct.pack(">H", 5))])
    image = load_image(path)
    assert np.array_equal(image.invalid, np.array([[True, True, True, False]] * 2))
    assert image.luma[0, 3] == 170
    # One bit per pixel: the row 1, 0, 1, 0 with 0 as the key.
    path = tmp_path / "key1.png"
    write_png(path, 4, 1, 1, 0, b"\x00\xa0", extra=[(b"tRNS", struct.pack(">H", 0))])
    assert load_image(path).invalid.tolist() == [[False, True, False, True]]


def test_whole_numbers_too_large_to_stay_exact_are_refused():
    data = np.full((4, 4), 2**31, dtype=np.uint32)
    with pytest.raises(ValueError, match="not exact"):
        from_array(data, white=2**32 - 1)
    assert from_array(np.full((4, 4), 2**24, dtype=np.uint32), white=2**24).luma[0, 0] == 2**24


# ---------- the spacing of stored values ----------


def test_the_spacing_of_stored_values_is_measured_not_assumed():
    shape = (256, 256)
    levels = as_8bit(128.3 + noise(shape, 3, seed=84))
    twelve = np.clip(np.rint(2000.3 + noise(shape, 3, seed=85)), 1, 4094).astype(np.uint16)
    assert from_array(levels).step == 1
    assert from_array(levels.astype(np.uint16) * 257).step == 257
    assert from_array(twelve << 4).step == 16
    assert from_array(twelve.astype(np.float64), white=4095).step == 1
    assert from_array((twelve / 4095).astype(np.float32)).step == pytest.approx(1 / 4095, rel=1e-6)
    # Half floats near 0.5 are 1/2048 apart, an eighth of a level, so each level
    # is off by 3.6% of a step (one standard deviation). A line fitted through
    # about 19 levels is then good to 0.036 / sqrt(570) = 0.15%; allow three.
    assert from_array((levels / 255).astype(np.float16)).step == pytest.approx(1 / 255, rel=5e-3)
    assert from_array(np.rint(32768 + noise(shape, 500, seed=86)).astype(np.uint16)).step == 1
    # A stray value or two must not change the answer.
    stray = levels.astype(np.uint16) * 257
    stray[5, 5] += 100
    assert from_array(stray).step == 257


def test_data_without_a_grid_has_no_spacing():
    shape = (256, 256)
    assert from_array(0.5 + noise(shape, 0.02, seed=87)).step is None
    # Quiet data that happens to sit near a whole number is not on a grid.
    assert from_array(128 + noise(shape, 0.005, seed=88), white=255).step is None
    assert from_array(np.full(shape, 0.2)).step is None
    # Levels that are not evenly spaced, as after undoing a tone curve.
    curved = (as_8bit(128 + noise(shape, 3, seed=89)) / 255.0) ** 2.2
    assert from_array(curved).step is None


@pytest.mark.parametrize("sigma", [0.5, 1.5, 3.0])
def test_a_coarser_spacing_than_the_file_type_is_used_for_the_reading(sigma):
    shape = (512, 512)
    want = math.sqrt(sigma**2 + ROUNDING)
    twelve = np.clip(np.rint(2000.3 + noise(shape, sigma, seed=90)), 1, 4094).astype(np.uint16)
    cases = [
        (as_8bit(128.3 + noise(shape, sigma, seed=91)).astype(np.uint16) * 257, {}, 257.0),
        (twelve << 4, {}, 16.0),
        ((twelve / 4095).astype(np.float32), {}, 1 / 4095),
        (twelve.astype(np.float64), {"white": 4095}, 1.0),
    ]
    for data, kw, scale in cases:
        result = read_level(data, **kw)
        if sigma < 1:
            # Under one stored step the reading is known to be poor, and says so.
            assert not check(result, "above_one_stored_step").passed and not result.checks_passed
        else:
            assert_within(result.value, scale * want, spreads(shape, 5) + 0.01)
            assert result.checks_passed


def test_half_float_storage_of_8bit_levels_still_counts_as_a_grid():
    shape = (512, 512)
    data = (as_8bit(128 + noise(shape, 2, seed=92)) / 255).astype(np.float16)
    assert_within(read_level(data).value, math.sqrt(4 + ROUNDING) / 255, spreads(shape, 5) + 0.01)


def test_a_grey_picture_with_a_patch_of_colour_noise_keeps_its_grid():
    shape = (512, 512)
    grey = as_8bit(128 + noise(shape, 2.5, seed=93)).astype(np.int16)
    data = np.dstack([grey + 10, grey, grey - 5]).astype(np.uint8)
    data[:64, :64] = as_8bit(128 + noise((64, 64, 3), 2.5, seed=94))  # 1.6% of the picture
    result = read_level(data)
    # The patch's brightness noise is smaller, so it can pull the median down
    # by at most 1.17 times its share of the blocks.
    low = 1 - 1.17 * 64 * 64 / (512 * 512) - spreads(shape, 5) - 0.01
    want = math.sqrt(2.5**2 + ROUNDING)
    assert want * low <= result.value <= want * (1 + spreads(shape, 5) + 0.01)
    assert result.details["rounding_floor"] == pytest.approx(1 / math.sqrt(12))


def test_ties_at_the_median_are_flagged_when_no_grid_was_found():
    shape = (512, 512)
    levels = np.rint(128 + noise(shape, 2.5, seed=95))
    one_grid = read_level(levels, white=255)
    assert one_grid.checks_passed and all(c.name != "median_not_tied" for c in one_grid.checks)
    # Two halves on grids that do not line up: no single spacing fits, yet HH
    # still sits on half steps, so about one block in eight shares the median.
    levels[:, 256:] += 0.37
    two_grids = read_level(levels, white=255)
    assert from_array(levels, white=255).step is None
    assert not check(two_grids, "median_not_tied").passed and not two_grids.checks_passed
    smooth = read_level(128 + noise(shape, 2.5, seed=96), white=255)
    assert check(smooth, "median_not_tied").passed


# ---------- limits the file does not state ----------


def test_values_piled_up_below_full_scale_are_left_out_and_counted_apart():
    shape = (512, 512)
    data = np.minimum(np.rint(4095 + noise(shape, 30, seed=97)), 4095).astype(np.uint16)
    image = from_array(data)
    # A value lands on 4095 when the noise is above -0.5 before rounding.
    share = NormalDist().cdf(0.5 / 30)
    three_errors = 3 * math.sqrt(0.25 / data.size)
    assert abs(float(image.piled.mean()) - share) <= three_errors
    assert not image.at_high.any()
    assert image.white_assumed and any("pile up at 4095" in note for note in image.notes)
    results = by_name(analyze(image))
    # Nothing sits at 0 or at 65535, so the exact count of clipped pixels is 0.
    # The file cannot say whether 4095 is a limit or a flat area.
    assert results["clipped_fraction"].value == 0
    assert results["clipped_fraction"].details["piled"] == int(image.piled.sum())
    assert not check(results["noise_level"], "little_clipping").passed
    assert not results["noise_level"].checks_passed
    pedestal = np.maximum(np.rint(64 + noise(shape, 3, seed=98)), 64).astype(np.uint16)
    low = from_array(pedestal)
    assert abs(float(low.piled.mean()) - NormalDist().cdf(0.5 / 3)) <= three_errors
    assert any("pile up at 64" in note for note in low.notes)


def test_a_flat_area_at_the_end_of_the_range_is_left_out_not_called_clipped():
    shape = (512, 512)
    x = np.tile(np.arange(512), (512, 1))
    data = as_8bit(60 + 0.25 * x + noise(shape, 5, seed=103))
    data[:150] = 240  # a plain background, brighter than the rest
    image = from_array(data)
    assert np.array_equal(image.piled, data == 240) and not image.at_high.any()
    results = by_name(analyze(image))
    assert results["clipped_fraction"].value == 0
    assert results["clipped_fraction"].details["piled"] == 150 * 512
    # The rest of the picture still gives its noise level. Measured together
    # with the flat 29%, the reading would be 44% low.
    level = results["noise_level"]
    assert_within(level.value, math.sqrt(25 + ROUNDING), spreads((362, 512), 5) + 0.01)
    assert not check(level, "few_blocks_excluded").passed


@pytest.mark.parametrize("channels", [1, 3])
def test_uncut_noise_never_gets_a_pile_up_note(channels):
    # The last level of a tail holds a handful of pixels, and counts that small
    # scatter more than a square-root rule allows for.
    shape = (256, 256) if channels == 1 else (256, 256, 3)
    for seed in range(100):
        image = from_array(as_8bit(128 + noise(shape, 5, seed=900 + seed)))
        assert not image.piled.any() and not image.notes, f"seed {seed}"


def test_small_clean_pictures_rarely_get_a_pile_up_note():
    # At 64 pixels a side, one pixel in a thousand is 4 pixels, so the floor on
    # the last count no longer keeps chance out. The scatter terms of the rule
    # have to. They allow three scatters at each of 6 ends, about 1 picture in
    # 120 for exact bell-shaped scatter. Counts this small scatter more, so the
    # pass mark is 1 clean picture in 20.
    pictures = 200
    noted = sum(
        bool(from_array(as_8bit(128 + noise((64, 64, 3), 2, seed=1200 + seed))).notes)
        for seed in range(pictures)
    )
    assert noted <= pictures // 20


@pytest.mark.parametrize(("mean", "sigma"), [(128, 0.5), (128, 5), (128.42, 0.15)])
def test_an_ordinary_tail_is_not_taken_for_a_limit(mean, sigma):
    # At sigma 0.5 the highest level present holds over 0.1% of the pixels, but
    # fewer than the level below it, which is how a tail that is not cut looks.
    # At sigma 0.15 only 128 and 129 occur and 128 holds 70%: too few levels to
    # call either one a limit.
    image = from_array(as_8bit(mean + noise((512, 512), sigma, seed=99)))
    assert not image.piled.any()
    assert not any("pile up" in note for note in image.notes)


def test_an_even_spread_of_levels_is_not_taken_for_a_limit():
    # Each of 216 levels holds 0.46% of the pixels, the end ones included.
    ramp = np.tile((20 + np.arange(432) // 2).astype(np.uint8), (64, 1))
    image = from_array(ramp)
    assert not image.piled.any()


def test_a_16bit_file_that_uses_few_bits_says_so():
    data = np.rint(2000 + noise((64, 64), 30, seed=101)).astype(np.uint16)
    image = from_array(data)
    assert image.white_assumed and any("largest value" in note for note in image.notes)
    assert not from_array(data, white=4095).white_assumed
    assert not from_array(as_8bit(128 + noise((64, 64), 3, seed=102))).white_assumed


def test_a_limit_in_one_colour_channel_is_found():
    data = np.array([100.0, 120.0, 200.0]) + noise((512, 512, 3), 5, seed=840)
    data[:, :, 1] = np.maximum(data[:, :, 1], 115.0)
    image = from_array(as_8bit(data))
    # Green lands on 115 when it lies under 115.5 before rounding, which is
    # 0.9 sigma below its mean. Red runs from about 80 to 120, so 115 is not
    # the lowest value of the picture, only of its green channel.
    three_errors = 3 * math.sqrt(0.25 / (512 * 512))
    assert abs(float(image.piled.mean()) - NormalDist().cdf(-0.9)) <= three_errors
    assert any("pile up at 115" in note for note in image.notes)
    assert not by_name(analyze(image))["noise_level"].checks_passed


@pytest.mark.parametrize(("sigma", "above"), [(3, 1.0), (5, 2.0), (10, 1.5)])
def test_a_limit_a_little_above_the_mean_is_found(sigma, above):
    # The last level then holds more than a tail that is not cut could:
    # more than near * near / far, with near and far the counts one and two
    # levels in.
    limit = round(128 + above * sigma)
    data = np.minimum(np.rint(128 + noise((512, 512), sigma, seed=841)), limit).astype(np.uint8)
    image = from_array(data)
    share = 1 - NormalDist().cdf((limit - 0.5 - 128) / sigma)
    assert abs(float(image.piled.mean()) - share) <= 3 * math.sqrt(0.25 / data.size)
    assert any(f"pile up at {limit}" in note for note in image.notes)


# ---------- the median on a grid ----------


def test_median_without_a_grid_is_the_ordinary_median():
    assert median_abs(np.array([0.4, 14.0, 2.2, 0.9, 3.1])) == 2.2
    assert math.isnan(median_abs(np.array([])))


def test_median_on_a_grid_spreads_each_value_over_its_cell():
    # Cell 1 covers 0.25 to 0.75 and holds 6 of 10 values; 2 lie below it, so
    # the 5th of 10 sits 3/6 of the way through: 0.25 + 0.5 * 0.5 = 0.5.
    values = np.array([0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0])
    assert median_abs(values, step=0.5) == pytest.approx(0.5, rel=1e-12)
    # Cell 1 holds 4 values and 3 lie below it; the 5th sits 2/4 through.
    values = np.array([0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    assert median_abs(values, step=0.5) == pytest.approx(0.5, rel=1e-12)
    values = np.array([0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0])
    assert median_abs(values, step=0.5) == pytest.approx(0.25 + 0.5 / 4, rel=1e-12)
    # A value on a cell's lower edge belongs to that cell.
    assert median_abs(np.full(4, 0.25), step=0.5) == pytest.approx(0.5, rel=1e-12)


def test_median_in_the_zero_cell_comes_from_the_share_of_zeros():
    # 60% of values rounded to zero means P(|N(0, sigma)| < 0.25) = 0.6, so
    # sigma = 0.25 / z with z the 80% point of the normal curve, 0.8416212.
    values = np.array([0.0] * 6 + [0.5] * 4)
    expected = MAD_K * 0.25 / 0.8416212335729143
    assert median_abs(values, step=0.5) == pytest.approx(expected, rel=1e-9)
    assert median_abs(np.zeros(50), step=0.5) == 0.0


def test_median_on_a_grid_ignores_float_jitter_and_rare_outliers():
    values = np.array([0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0])
    jitter = np.random.default_rng(2).uniform(-1e-6, 1e-6, values.size)
    assert median_abs(np.abs(values + jitter), step=0.5) == pytest.approx(0.5, rel=1e-9)
    # One wild value in 1024 leaves 99.9% in the zero cell: the 99.95% point of
    # the normal curve is 3.3, so the answer is 0.6745 * 0.25 / 3.3 = 0.05.
    mostly_zero = np.array([0.0] * 1023 + [50.0])
    assert 0.045 < median_abs(mostly_zero, step=0.5) < 0.056


# ---------- noise level ----------


@pytest.mark.parametrize("sigma", [1, 2, 5, 10, 25])
def test_flat_image_reads_sigma_within_five_spreads(sigma):
    shape = (512, 512)
    result = read_level(128 + noise(shape, sigma, seed=sigma), white=255)
    assert_within(result.value, sigma, spreads(shape, 5))
    assert result.checks_passed


def test_a_slope_and_an_upright_edge_do_not_reach_hh():
    shape = (512, 512)
    y, x = np.mgrid[0:512, 0:512]
    ramp = 10 + 0.5 * x + 0.25 * y
    edge = np.where(x < 201, 40.0, 200.0)
    for scene in (ramp, edge):
        result = read_level(scene + noise(shape, 10, seed=3), white=1000)
        assert_within(result.value, 10, spreads(shape, 5))


def test_a_slanted_edge_barely_moves_the_reading():
    shape = (512, 512)
    y, x = np.mgrid[0:512, 0:512]
    scene = np.where(y - 0.6 * 512 > 0.35 * x, 170.0, 90.0)
    a, b, c, d = scene[0::2, 0::2], scene[0::2, 1::2], scene[1::2, 0::2], scene[1::2, 1::2]
    cut = float(np.mean(a - b - c + d != 0))  # blocks where the edge clips one corner
    assert 0.001 < cut < 0.003
    value = read_level(scene + noise(shape, 5, seed=4), white=255).value
    # A share f of blocks far above the median moves it up by 0.5 f / 0.6356 in
    # units of sigma (0.6356 is the density of |Z| at its median), which is
    # 1.17 f of the reading. It can only go up.
    assert 5 * (1 - spreads(shape, 5)) <= value <= 5 * (1 + 1.17 * cut + spreads(shape, 5))


def test_one_percent_of_wild_pixels_lifts_the_reading_by_about_five_percent():
    shape = (512, 512)
    data = 128 + noise(shape, 5, seed=5)
    hit = np.random.default_rng(6).random(shape) < 0.01
    data[hit] = 250.0  # wild but not pinned, so nothing is masked
    value = read_level(data, white=255).value
    # 1 - 0.99^4 = 3.9% of blocks are hit, which lifts the median rule by 4.8%.
    assert 5 * (1 - spreads(shape, 5)) <= value <= 5 * (1.048 + spreads(shape, 5))


def test_pinned_impulses_are_masked_out():
    shape = (512, 512)
    data = as_8bit(128 + noise(shape, 5, seed=7))
    hit = np.random.default_rng(8).random(shape)
    data[hit < 0.005] = 0
    data[hit > 0.995] = 255
    result = read_level(data)
    assert_within(result.value, math.sqrt(25 + ROUNDING), spreads(shape, 5) + 0.01)
    assert check(result, "few_blocks_excluded").passed


def test_reading_scales_with_the_data_and_ignores_an_offset():
    base = 128 + noise((256, 256), 6, seed=9)
    one = read_level(base, white=255).value
    assert read_level(base * 257, white=65535).value == pytest.approx(257 * one, rel=1e-5)
    assert read_level(base + 1000, white=4096).value == pytest.approx(one, rel=1e-4)


def test_reported_spread_matches_the_formula_and_the_seed_to_seed_scatter():
    shape = (128, 128)
    values = []
    for seed in range(30):
        result = read_level(128 + noise(shape, 10, seed=100 + seed), white=255)
        assert result.spread == pytest.approx(SCATTER * result.value / 64, rel=1e-12)
        values.append(result.value)
    # Predicted scatter 1.1664 / 64 = 1.82% of sigma. Thirty draws pin a
    # standard deviation to about 13%, so 40% is three of those.
    assert_within(float(np.std(values)) / 10, SCATTER / 64, 0.40)


@pytest.mark.parametrize("sigma", [1.0, 1.4, 2.0, 3.0, 5.0])
def test_8bit_data_reads_sigma_plus_rounding_despite_the_half_level_grid(sigma):
    shape = (512, 512)
    values = []
    for seed in range(16):
        result = read_level(as_8bit(128.3 + noise(shape, sigma, seed=200 + seed)))
        assert result.checks_passed
        assert result.details["rounding_floor"] == pytest.approx(1 / math.sqrt(12))
        values.append(result.value)
    # Rounding to whole levels adds variance 1/12. The ordinary median can only
    # land on multiples of 0.74 here; the grid-aware one is claimed good to
    # about 1%. Sixteen images average the scatter down to 0.1%.
    assert_within(float(np.mean(values)), math.sqrt(sigma**2 + ROUNDING), 0.015)


@pytest.mark.parametrize(("sigma", "resolved"), [(0.3, False), (0.6, False), (1.2, True)])
def test_noise_under_one_stored_level_is_flagged(sigma, resolved):
    result = read_level(as_8bit(128.3 + noise((512, 512), sigma, seed=220)))
    assert check(result, "above_one_stored_step").passed is resolved
    assert result.checks_passed is resolved


def test_a_clean_picture_with_a_thin_line_reads_no_noise():
    ramp = (90 + np.arange(256) // 12).astype(np.uint8)  # 22 whole levels, left to right
    data = np.tile(ramp, (256, 1))
    data[np.arange(256), np.arange(256)] = 200
    result = read_level(data)
    # Nothing here is noise, so the reading may not exceed what rounding hides.
    assert result.value < 1 / math.sqrt(12)
    assert not result.checks_passed and not check(result, "above_one_stored_step").passed
    # With two levels only, the spacing is their difference and the same holds.
    two = np.full((256, 256), 100, dtype=np.uint8)
    two[np.arange(256), np.arange(256)] = 200
    assert not read_level(two).checks_passed


@pytest.mark.parametrize("sigma", [1, 2, 5])
def test_grey_stored_as_tinted_colour_or_as_fractions_still_sits_on_the_grid(sigma):
    shape = (512, 512)
    grey = as_8bit(128 + noise(shape, sigma, seed=230 + sigma)).astype(np.int16)
    want = math.sqrt(sigma**2 + ROUNDING)
    tol = spreads(shape, 5) + 0.01
    tinted = np.dstack([grey + 10, grey, grey - 5]).astype(np.uint8)
    result = read_level(tinted)
    assert_within(result.value, want, tol)
    # The channels move as one, so nothing is shrunk by the brightness weights.
    assert result.details["rounding_floor"] == pytest.approx(1 / math.sqrt(12))
    for kind in (np.float32, np.float64):
        image = from_array((grey / 255).astype(kind))
        assert image.step == pytest.approx(1 / 255)
        assert_within(noise_level(compute_bands(image), image).value, want / 255, tol)


def test_16bit_and_float_data_report_the_8bit_equivalent():
    shape = (512, 512)
    deep = np.rint(32768 + noise(shape, 500, seed=30)).astype(np.uint16)
    result = read_level(deep)
    assert_within(result.value, 500, spreads(shape, 5))
    assert_within(result.details["in_8bit_levels"], 500 / 65535 * 255, spreads(shape, 5))
    unit = read_level(0.5 + noise(shape, 0.02, seed=31))
    assert_within(unit.value, 0.02, spreads(shape, 5))
    assert_within(unit.details["in_8bit_levels"], 5.1, spreads(shape, 5))
    assert_within(unit.details["psnr_db"], 20 * math.log10(1 / 0.02), 0.01)
    assert "rounding_floor" not in unit.details


def test_independent_channel_noise_adds_by_the_squared_weights():
    shape = (512, 512, 3)
    result = read_level(128 + noise(shape, 10, seed=32), white=255)
    assert_within(result.value, 10 * LUMA_GAIN, spreads(shape, 5))
    stored = read_level(as_8bit(128 + noise(shape, 10, seed=33)))
    assert_within(stored.value, LUMA_GAIN * math.sqrt(100 + ROUNDING), spreads(shape, 5))
    assert stored.details["rounding_floor"] == pytest.approx(LUMA_GAIN / math.sqrt(12))


# ---------- one bell curve ----------


def gaps_of(data, **kw):
    bands = compute_bands(from_array(data, **kw))
    sigma = median_abs(bands.fine, bands.fine_step) / MAD_K
    return curve_gaps(bands.fine, sigma, bands.fine_step)


def test_the_share_comparison_scatters_as_derived():
    # Derived on the page: the gap between the observed share and the share
    # the curve predicts scatters by 0.355 / sqrt(n) at the 25% point and by
    # 0.409 / sqrt(n) at the 90% point, n being the number of blocks.
    shape, n = (128, 128), 64 * 64
    runs = [gaps_of(128 + noise(shape, 10, seed=800 + s), white=255) for s in range(200)]
    low = np.array([run[0][0] for run in runs])
    high = np.array([run[1][0] for run in runs])
    # 200 draws pin a standard deviation to 5%, so 20% is four of those.
    assert_within(float(low.std()), 0.355 / math.sqrt(n), 0.2)
    assert_within(float(high.std()), 0.409 / math.sqrt(n), 0.2)
    assert runs[0][0][1] == pytest.approx(0.01 + 3 * 0.355 / math.sqrt(n), rel=0.01)
    assert runs[0][1][1] == pytest.approx(0.01 + 3 * 0.409 / math.sqrt(n), rel=0.01)


@pytest.mark.parametrize("kind", ["uint8", "float"])
def test_a_flat_part_bends_the_curve_and_is_flagged(kind):
    shape = (512, 512)
    kw = {} if kind == "uint8" else {"white": 255}

    def with_flat(columns):
        data = 128 + noise(shape, 10, seed=810)
        data[:, :columns] = 128.0
        return as_8bit(data) if kind == "uint8" else data

    def reading_ratio(f):
        # A share f of zero blocks moves the median to where the noisy rest
        # holds (0.5 - f) / (1 - f) of its values.
        return NormalDist().inv_cdf((1 + (0.5 - f) / (1 - f)) / 2) / MAD_K

    sigma = math.sqrt(100 + ROUNDING) if kind == "uint8" else 10
    f = 52 / 512
    tenth = read_level(with_flat(52), **kw)
    assert reading_ratio(f) == pytest.approx(0.871, abs=0.001)
    assert_within(tenth.value, sigma * reading_ratio(f), spreads(shape, 5) + 0.01)
    assert not check(tenth, "one_bell_curve").passed and not tenth.checks_passed
    # At 5% flat the 25% point alone decides. The share under it is the zeros
    # plus the rest's share under 0.3186 of the lowered reading.
    f = 26 / 512
    under = f + (1 - f) * (2 * NormalDist().cdf(0.3186 * reading_ratio(f)) - 1)
    low_gap, allowed = gaps_of(with_flat(26), **kw)[0]
    assert low_gap == pytest.approx(under - 0.25, abs=0.007)
    assert low_gap > allowed
    # One part in a hundred lowers the reading by 1.2% and is let through.
    hundredth = read_level(with_flat(5), **kw)
    assert check(hundredth, "one_bell_curve").passed
    assert_within(hundredth.value, sigma, spreads(shape, 5) + 0.02)


def test_two_noise_levels_and_picture_detail_bend_the_curve():
    shape = (512, 512)
    mixed = 128 + noise(shape, 10, seed=811)
    mixed[:, :154] = 128 + noise((512, 154), 1, seed=812)
    assert not check(read_level(mixed, white=255), "one_bell_curve").passed
    y, x = np.mgrid[0:512, 0:512]
    tiles = 128 + 40 * ((x // 37 + y // 29) % 2) + 30 * (((x + 2 * y) // 23) % 2)
    a, b, c, d = tiles[0::2, 0::2], tiles[0::2, 1::2], tiles[1::2, 0::2], tiles[1::2, 1::2]
    assert float(np.mean(a - b - c + d != 0)) > 0.05  # one block in twelve holds a corner
    busy = read_level(tiles + noise(shape, 5, seed=813), white=255)
    assert busy.value > 5 * 1.05 and not check(busy, "one_bell_curve").passed
    # One slanted edge cuts 0.2% of the blocks, which barely moves the median.
    edge = np.where(y - 0.6 * 512 > 0.35 * x, 170.0, 90.0)
    assert check(read_level(edge + noise(shape, 5, seed=814), white=255), "one_bell_curve").passed


def test_a_grid_coarser_than_assumed_shows_in_the_medians_cell():
    shape = (512, 512)
    levels = np.rint(128 + noise(shape, 3, seed=820))
    levels[:, 256:] += 0.5
    assert from_array(levels, white=255).step == 0.5
    # Each half still sits on whole levels, so HH sits on half levels and every
    # other quarter-level cell is empty. The median's cell holds about twice
    # the share the curve gives it, a gap near +1.
    gaps = gaps_of(levels, white=255)
    assert len(gaps) == 3, "on a grid the median's cell is compared too"
    cell_gap, allowed = gaps[2]
    assert 0.7 < cell_gap < 1.3 and cell_gap > allowed
    assert not check(read_level(levels, white=255), "one_bell_curve").passed


def test_a_cell_the_curve_gives_nothing_is_skipped():
    # Past 2^53 half a step is lost in rounding, so the median's cell has no
    # width and no share to compare. That must not stop the other comparisons.
    values = np.array([1e17, 2e17, 1e17, 2e17, 3.0])
    assert len(curve_gaps(values, 1e17 / MAD_K, 0.5)) == 2


def test_8bit_data_after_a_contrast_stretch_is_flagged():
    # Levels 59, 60 and 61 become 206, 210 and 214, with 203 and 217 beside
    # them: gaps of 3 and 4, which no single spacing fits.
    stretched = np.rint(np.rint(60 + noise((512, 512), 0.5, seed=821)) * 3.5).astype(np.uint8)
    result = read_level(stretched)
    assert not check(result, "one_bell_curve").passed and not result.checks_passed


@pytest.mark.parametrize("sigma", [1.3, 1.6])
def test_one_wild_value_does_not_switch_the_grid_off(sigma):
    shape = (512, 512)
    data = as_8bit(128 + noise(shape, sigma, seed=830)) / 255.0
    data[3, 3] = -9999.0
    result = read_level(data)
    assert_within(result.value, math.sqrt(sigma**2 + ROUNDING) / 255, spreads(shape, 5) + 0.01)
    assert result.checks_passed


# ---------- clipping ----------


def test_clipped_fraction_counts_pinned_pixels_exactly():
    data = np.full(512 * 512, 128, dtype=np.uint8)
    data[:1000] = 0
    data[1000:3500] = 255
    result = clipped_fraction(from_array(data.reshape(512, 512)))
    assert result.value == 3500 / (512 * 512)
    assert (result.details["at_low"], result.details["at_high"]) == (1000, 2500)
    assert result.checks_passed  # an exact count depends on no assumption


@pytest.mark.parametrize(("rows", "trusted"), [(2, True), (11, False)])  # 0.4% and 2.1%
def test_clipping_over_one_percent_marks_the_noise_level_not_the_count(rows, trusted):
    data = as_8bit(128 + noise((512, 512), 5, seed=42))
    data[:rows] = 255
    results = by_name(analyze(from_array(data)))
    assert results["clipped_fraction"].value == rows / 512
    assert results["clipped_fraction"].checks_passed
    assert check(results["noise_level"], "little_clipping").passed is trusted
    assert results["noise_level"].checks_passed is trusted


def test_noise_is_read_from_the_unpinned_half_only():
    shape = (512, 512)
    data = 128 + noise(shape, 5, seed=40)
    data[:, :256] = 255.0
    result = read_level(data, white=255)
    assert_within(result.value, 5, spreads((512, 256), 5))
    assert not check(result, "few_blocks_excluded").passed
    assert not result.checks_passed


def test_noise_cut_off_at_zero_reads_low_and_is_flagged():
    shape = (512, 512)
    data = np.maximum(noise(shape, 20, seed=41), 0.0)
    image = from_array(data, white=255)
    fraction = clipped_fraction(image)
    # Half the values fall below zero; three standard errors of a proportion.
    assert abs(fraction.value - 0.5) <= 3 * math.sqrt(0.25 / data.size)
    level = noise_level(compute_bands(image), image)
    assert level.value < 0.8 * 20 and not level.checks_passed


def test_readings_in_8bit_levels_wait_for_a_scale_that_fits_the_data():
    data = 128 + noise((256, 256), 4, seed=43)
    guessed_image = from_array(data)
    guessed = by_name(analyze(guessed_image))["noise_level"]
    # The reading in the file's own units does not depend on the scale.
    assert_within(guessed.value, 4, spreads((256, 256), 5))
    assert guessed.checks_passed
    assert "in_8bit_levels" not in guessed.details and "psnr_db" not in guessed.details
    assert any("above the assumed full scale" in note for note in guessed_image.notes)
    stated = by_name(analyze(from_array(data, white=255)))["noise_level"]
    assert stated.details["in_8bit_levels"] == pytest.approx(stated.value)
    unit = by_name(analyze(from_array(data / 255)))["noise_level"]
    assert unit.details["in_8bit_levels"] == pytest.approx(unit.value * 255)


# ---------- whiteness ----------


def blur3(a):
    p = np.pad(a, 1, mode="edge")
    rows = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return (rows[:-2] + 2 * rows[1:-1] + rows[2:]) / 4


def test_white_noise_gives_ratio_one():
    result = read_ratio(128 + noise((256, 256), 10, seed=50), white=255)
    # Scatter of the ratio: 1.1664 * sqrt(1/16384 + 1/4096) = 2.0%; four of those.
    assert_within(result.value, 1.0, 0.08)
    assert 0.015 < result.spread < 0.025


def test_a_3x3_binomial_blur_gives_two_sevenths():
    result = read_ratio(128 + blur3(noise((256, 256), 10, seed=51)), white=255)
    assert_within(result.value, 2 / 7, 0.08)


def test_an_aligned_pixel_copy_enlargement_reads_zero_at_the_finest_scale():
    small = 128 + noise((128, 128), 10, seed=52)
    big = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    results = by_name(analyze(from_array(big, white=255)))
    assert results["noise_level"].value == 0
    assert results["whiteness_ratio"].value == 0
    assert not check(results["noise_level"], "noise_is_white").passed
    # Shifted by one pixel, the finest scale sees sigma and the next sees sigma / 2.
    assert_within(read_ratio(big[1:-1, 1:-1], white=255).value, 2.0, 0.08)


def test_noise_level_and_whiteness_share_one_finest_scale_reading():
    results = by_name(analyze(from_array(128 + noise((256, 256), 7, seed=53), white=255)))
    assert results["noise_level"].value == results["whiteness_ratio"].details["fine"]
    assert results["noise_level"].checks_passed


def test_pinned_pixels_are_kept_out_of_the_next_scale_too():
    shape = (512, 512)
    data = as_8bit(128 + noise(shape, 10, seed=54))
    data[:, :256] = 255
    # The pinned half is flat. Counted at the next scale it would halve that
    # reading's median and send the ratio far above 1.
    assert_within(read_ratio(data).value, 1.0, 0.08)


def whiteness_check(data, **kw):
    return check(by_name(analyze(from_array(data, **kw)))["noise_level"], "noise_is_white")


def test_white_noise_passes_the_whiteness_check_from_160_pixels_up():
    # The ratio scatters by 1.1664 * sqrt(5 / blocks): 3.3% at 160 x 160. The
    # margin is 0.03 plus three of those, so chance alone does not fail it.
    for seed in range(100):
        verdict = whiteness_check(128 + noise((160, 160), 10, seed=300 + seed), white=255)
        assert verdict.passed, f"seed {seed}"


@pytest.mark.parametrize("size", [64, 128])
def test_small_pictures_cannot_vouch_for_white_noise(size):
    # Under 160 pixels the ratio scatters too much to show mild smoothing, so
    # the check says it cannot tell. It still sees strong smoothing.
    verdict = whiteness_check(128 + noise((size, size), 10, seed=400), white=255)
    assert not verdict.passed and "too few blocks" in verdict.note
    blurred = whiteness_check(128 + blur(noise((size, size), 10, seed=401), 0.25), white=255)
    assert not blurred.passed and "should lie within" in blurred.note


def test_mild_smoothing_that_lowers_the_reading_by_a_tenth_is_caught():
    shape, e = (512, 512), 0.0457
    # One pass of [e, 1 - 2e, e] scales the pixel spread by 2e^2 + (1 - 2e)^2
    # and the HH spread by e^2 + (1 - 3e)^2. Two passes, across and down,
    # square both, so the reading is 0.90 of the true spread at this e.
    pixel, fine = 2 * e**2 + (1 - 2 * e) ** 2, e**2 + (1 - 3 * e) ** 2
    assert fine / pixel == pytest.approx(0.90, abs=0.001)
    for seed in range(20):
        smoothed = 128 + blur(noise(shape, 10, seed=500 + seed), e)
        level = by_name(analyze(from_array(smoothed, white=255)))["noise_level"]
        assert_within(level.value, 10 * fine, spreads(shape, 5))
        assert not check(level, "noise_is_white").passed and not level.checks_passed, f"seed {seed}"


def test_a_missing_ratio_passes_only_for_a_constant_picture():
    y, x = np.mgrid[0:64, 0:64]
    checker = np.where((x + y) % 2 == 0, 100, 110).astype(np.uint8)
    copied = np.repeat(np.repeat(0.5 + noise((128, 128), 0.05, seed=600), 4, axis=0), 4, axis=1)
    half_flat = 128 + noise((512, 512), 10, seed=601)
    half_flat[:, :288] = 128.0
    strip = 0.5 + blur(noise((2, 8192), 0.05, seed=602), 0.25)
    for name, data, kw in (
        ("checkerboard", checker, {}),
        ("enlarged four times", copied, {}),
        ("more than half flat", half_flat, {"white": 255}),
        ("two rows", strip, {}),
    ):
        results = by_name(analyze(from_array(data, **kw)))
        assert results["whiteness_ratio"].value is None, name
        assert not check(results["noise_level"], "noise_is_white").passed, name
        assert not results["noise_level"].checks_passed, name
    assert whiteness_check(np.full((64, 64), 0.5)).passed
    # Pinned rows are not part of the question.
    with_white_rows = np.full((64, 64), 0.5)
    with_white_rows[:3] = 1.0
    assert whiteness_check(with_white_rows).passed


@pytest.mark.parametrize("sigma", [1.0, 1.4, 2.0, 3.0])
def test_the_ratio_is_one_on_8bit_white_noise_at_low_levels(sigma):
    values = []
    for seed in range(12):
        values.append(read_ratio(as_8bit(128.3 + noise((512, 512), sigma, seed=700 + seed))).value)
    # Both scales sit on grids here, half a level and a quarter of a level.
    # Each reading is good to about 1%, and twelve images average the scatter
    # of 1% down to 0.3%.
    assert_within(float(np.mean(values)), 1.0, 0.02)


# ---------- edge cases ----------


def test_constant_images_give_no_error_and_no_false_reading(tmp_path):
    exact = by_name(analyze(from_array(np.full((64, 64), 0.5))))
    assert exact["noise_level"].value == 0 and exact["noise_level"].spread == 0
    assert exact["noise_level"].checks_passed
    assert exact["whiteness_ratio"].value is None and not exact["whiteness_ratio"].checks_passed
    mid = by_name(analyze(from_array(np.full((64, 64), 128, dtype=np.uint8))))
    assert mid["noise_level"].value == 0 and mid["clipped_fraction"].value == 0
    # Nothing to compare is not a failed comparison; what cannot be trusted is
    # a claim of zero noise from whole-number storage.
    failed = {c.name for c in mid["noise_level"].checks if not c.passed}
    assert failed == {"above_one_stored_step"}
    for pinned in (0, 255):
        image = from_array(np.full((64, 64), pinned, dtype=np.uint8))
        results = analyze(image)
        named = by_name(results)
        assert named["noise_level"].value is None
        assert named["clipped_fraction"].value == 1.0
        write_report(tmp_path / f"c{pinned}.json", build_report(image, results))


@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (1, 9), (63, 63), (33, 65), (100, 100)])
def test_any_size_works_and_small_ones_are_flagged(shape):
    result = read_level(128 + noise(shape, 10, seed=60), white=255)
    blocks = (shape[0] // 2) * (shape[1] // 2)
    assert result.details["blocks_used"] == blocks
    assert check(result, "enough_blocks").passed == (blocks >= 1024)
    if blocks == 0:
        assert result.value is None
    elif blocks >= 256:
        assert_within(result.value, 10, spreads(shape, 4))


def test_non_finite_pixels_are_left_out_and_counted():
    shape = (512, 512)
    data = 128 + noise(shape, 10, seed=61)
    bad = np.random.default_rng(62).random(shape) < 0.01
    data[bad] = np.nan
    data[0, 0] = np.inf
    result = read_level(data, white=255)
    assert_within(result.value, 10, spreads(shape, 5) + 0.01)
    assert result.details["pixels_left_out"] == int(bad.sum()) + (0 if bad[0, 0] else 1)
    assert read_level(np.full((8, 8), np.nan), white=255).value is None


# ---------- report and command ----------


def test_report_is_valid_json_with_every_field(tmp_path):
    image = from_array(128 + noise((256, 256), 4, seed=70), white=255, source="test")
    path = tmp_path / "report.json"
    write_report(path, build_report(image, analyze(image)))
    report = json.loads(path.read_text())
    assert report["schema"] == "noise-analyzer.report/1"
    block = dict(report["image"])
    assert {k: block.pop(k) for k in ("sha256_file", "sha256_pixels", "sha256_pixels_covers")}[
        "sha256_file"
    ] is None  # an array has no file; the hashes themselves are tested in test_hash.py
    assert block == {
        "width": 256, "height": 256, "channels": 1, "bit_depth": None,
        "white": 255.0, "white_assumed": False, "above_white": False, "step": None,
        "transfer": "linear", "transfer_assumed": True, "notes": [],
    }  # fmt: skip
    assert [r["name"] for r in report["results"]] == [
        "noise_level",
        "clipped_fraction",
        "whiteness_ratio",
    ]
    for r in report["results"]:
        assert set(r) == {
            "name",
            "version",
            "use",
            "use_reason",
            "value",
            "unit",
            "spread",
            "checks_passed",
            "could_hide",
            "checks",
            "details",
            "blind_spots",
        }
    # A passed check is not a guarantee, and the report says what it leaves open.
    level, clipped, _ = report["results"]
    assert len(level["blind_spots"]) >= 5 and all(isinstance(s, str) for s in level["blind_spots"])
    assert clipped["blind_spots"] == []


def test_command_prints_readings_and_writes_the_report(tmp_path, capsys):
    data = as_8bit(128 + noise((256, 256), 6, seed=71))
    picture, out = tmp_path / "in.png", tmp_path / "out.json"
    Image.fromarray(data).save(picture)
    assert main([str(picture), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "noise_level" in text and "8-bit" in text and "srgb (assumed)" in text
    assert "all checks passed" in text and "reliable" not in text
    assert json.loads(out.read_text())["results"][0]["checks_passed"] is True


def test_command_takes_the_full_scale_and_explains_a_refusal(tmp_path, capsys):
    path = tmp_path / "wide.npy"
    np.save(path, as_8bit(128 + noise((256, 256), 6, seed=72)).astype(np.int64))
    with pytest.raises(SystemExit) as stop:
        main([str(path)])
    assert stop.value.code == 2 and "full scale" in capsys.readouterr().err
    assert main([str(path), "--white", "255"]) == 0
    text = capsys.readouterr().out
    assert "noise_level" in text and "full scale 255" in text and "float" not in text


def test_command_will_not_write_the_report_over_the_picture(tmp_path):
    picture, link = tmp_path / "in.png", tmp_path / "link.json"
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8)).save(picture)
    link.hardlink_to(picture)
    before = picture.read_bytes()
    for out in (tmp_path / "." / "in.png", link):
        with pytest.raises(SystemExit) as stop:
            main([str(picture), "--out", str(out)])
        assert stop.value.code == 2 and picture.read_bytes() == before


def test_command_reports_bad_files_and_folders_in_one_line(tmp_path, capsys):
    picture, empty = tmp_path / "in.png", tmp_path / "empty.npy"
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8)).save(picture)
    empty.write_bytes(b"")
    for argv in (
        [str(empty)],
        [str(picture), "--out", str(tmp_path / "missing" / "r.json")],
        [str(picture), "--out", str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2
    assert "noise_level" not in capsys.readouterr().out
