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

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze, build_report, from_array, load_image, write_report
from noise_analyzer.cli import main
from noise_analyzer.measure import (
    clipped_fraction,
    compute_bands,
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


def write_png(path, width, height, bit_depth, colour_type, rows):
    """A PNG written by hand, for kinds Pillow will not save."""

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    head = struct.pack(">IIBBBBB", width, height, bit_depth, colour_type, 0, 0, 0)
    body = chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)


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


def test_16bit_colour_png_is_refused_rather_than_read_as_8bit(tmp_path):
    path = tmp_path / "deep.png"
    row = b"\x00" + struct.pack(">6H", 40000, 20000, 10000, 300, 200, 100)
    write_png(path, 2, 2, 16, 2, row * 2)
    with Image.open(path) as im:
        assert im.size == (2, 2)  # a real PNG, which Pillow would hand back as 8-bit
    with pytest.raises(ValueError, match="16-bit colour"):
        load_image(path)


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
    assert result.reliable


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
    assert result.reliable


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
        assert result.reliable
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
    assert result.reliable is resolved


def test_a_clean_picture_with_a_thin_line_reads_no_noise():
    data = np.full((256, 256), 100, dtype=np.uint8)
    data[np.arange(256), np.arange(256)] = 200
    result = read_level(data)
    # Nothing here is noise, so the reading may not exceed what rounding hides.
    assert result.value < 1 / math.sqrt(12)
    assert not result.reliable and not check(result, "above_one_stored_step").passed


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


# ---------- clipping ----------


def test_clipped_fraction_counts_pinned_pixels_exactly():
    data = np.full(512 * 512, 128, dtype=np.uint8)
    data[:1000] = 0
    data[1000:3500] = 255
    result = clipped_fraction(from_array(data.reshape(512, 512)))
    assert result.value == 3500 / (512 * 512)
    assert (result.details["at_low"], result.details["at_high"]) == (1000, 2500)
    assert result.reliable  # an exact count depends on no assumption


@pytest.mark.parametrize(("rows", "trusted"), [(2, True), (11, False)])  # 0.4% and 2.1%
def test_clipping_over_one_percent_marks_the_noise_level_not_the_count(rows, trusted):
    data = as_8bit(128 + noise((512, 512), 5, seed=42))
    data[:rows] = 255
    results = by_name(analyze(from_array(data)))
    assert results["clipped_fraction"].value == rows / 512
    assert results["clipped_fraction"].reliable
    assert check(results["noise_level"], "little_clipping").passed is trusted
    assert results["noise_level"].reliable is trusted


def test_noise_is_read_from_the_unpinned_half_only():
    shape = (512, 512)
    data = 128 + noise(shape, 5, seed=40)
    data[:, :256] = 255.0
    result = read_level(data, white=255)
    assert_within(result.value, 5, spreads((512, 256), 5))
    assert not check(result, "few_blocks_excluded").passed
    assert not result.reliable


def test_noise_cut_off_at_zero_reads_low_and_is_flagged():
    shape = (512, 512)
    data = np.maximum(noise(shape, 20, seed=41), 0.0)
    image = from_array(data, white=255)
    fraction = clipped_fraction(image)
    # Half the values fall below zero; three standard errors of a proportion.
    assert abs(fraction.value - 0.5) <= 3 * math.sqrt(0.25 / data.size)
    level = noise_level(compute_bands(image), image)
    assert level.value < 0.8 * 20 and not level.reliable


def test_float_data_on_a_0_to_255_scale_is_flagged_until_the_scale_is_stated():
    data = 128 + noise((256, 256), 4, seed=43)
    guessed = by_name(analyze(from_array(data)))["noise_level"]
    assert not check(guessed, "values_fit_assumed_scale").passed and not guessed.reliable
    stated = by_name(analyze(from_array(data, white=255)))["noise_level"]
    assert stated.reliable and all(c.name != "values_fit_assumed_scale" for c in stated.checks)
    unit = by_name(analyze(from_array(data / 255)))["noise_level"]
    assert check(unit, "values_fit_assumed_scale").passed and unit.reliable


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
    assert results["noise_level"].reliable


def test_pinned_pixels_are_kept_out_of_the_next_scale_too():
    shape = (512, 512)
    data = as_8bit(128 + noise(shape, 10, seed=54))
    data[:, :256] = 255
    # The pinned half is flat. Counted at the next scale it would halve that
    # reading's median and send the ratio far above 1.
    assert_within(read_ratio(data).value, 1.0, 0.08)


def test_small_white_noise_images_pass_the_whiteness_check():
    # At 64 x 64 the ratio scatters by 1.1664 * sqrt(1/1024 + 1/256) = 8.2%, so
    # a fixed 15% margin would fail about one image in fifteen.
    for seed in range(100):
        image = from_array(128 + noise((64, 64), 10, seed=300 + seed), white=255)
        level = by_name(analyze(image))["noise_level"]
        assert check(level, "noise_is_white").passed, f"seed {seed}"
    blurred = from_array(128 + blur3(noise((64, 64), 10, seed=400)), white=255)
    assert not check(by_name(analyze(blurred))["noise_level"], "noise_is_white").passed


# ---------- edge cases ----------


def test_constant_images_give_no_error_and_no_false_reading(tmp_path):
    exact = by_name(analyze(from_array(np.full((64, 64), 0.5))))
    assert exact["noise_level"].value == 0 and exact["noise_level"].spread == 0
    assert exact["noise_level"].reliable
    assert exact["whiteness_ratio"].value is None and not exact["whiteness_ratio"].reliable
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
    assert report["image"] == {
        "width": 256, "height": 256, "channels": 1, "bit_depth": None,
        "white": 255.0, "white_assumed": False, "step": None,
        "transfer": "linear", "transfer_assumed": True, "notes": [],
    }  # fmt: skip
    assert [r["name"] for r in report["results"]] == [
        "noise_level",
        "clipped_fraction",
        "whiteness_ratio",
    ]
    for r in report["results"]:
        assert set(r) == {"name", "value", "unit", "spread", "reliable", "checks", "details"}


def test_command_prints_readings_and_writes_the_report(tmp_path, capsys):
    data = as_8bit(128 + noise((256, 256), 6, seed=71))
    picture, out = tmp_path / "in.png", tmp_path / "out.json"
    Image.fromarray(data).save(picture)
    assert main([str(picture), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "noise_level" in text and "8-bit" in text and "srgb (assumed)" in text
    assert json.loads(out.read_text())["results"][0]["reliable"] is True


def test_command_takes_the_full_scale_and_explains_a_refusal(tmp_path, capsys):
    path = tmp_path / "wide.npy"
    np.save(path, as_8bit(128 + noise((256, 256), 6, seed=72)).astype(np.int64))
    with pytest.raises(SystemExit) as stop:
        main([str(path)])
    assert stop.value.code == 2 and "full scale" in capsys.readouterr().err
    assert main([str(path), "--white", "255"]) == 0
    assert "noise_level" in capsys.readouterr().out


def test_command_will_not_write_the_report_over_the_picture(tmp_path):
    picture = tmp_path / "in.png"
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8)).save(picture)
    before = picture.read_bytes()
    with pytest.raises(SystemExit) as stop:
        main([str(picture), "--out", str(tmp_path / "." / "in.png")])
    assert stop.value.code == 2 and picture.read_bytes() == before
