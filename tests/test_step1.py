"""Build step 1: loading, the result shape, noise level, clipping, whiteness.

Every expected value comes from the math in docs/math-walkthrough.html
(sections 2 and 8), never from what the code returned. The median rule's
relative scatter from n blocks is 1.1664 / sqrt(n); "k spreads" below means
k times that.
"""

import json
import math

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze, build_report, from_array, load_image, write_report
from noise_analyzer.cli import main
from noise_analyzer.measure import (
    SCATTER,
    clipped_fraction,
    compute_bands,
    noise_level,
    whiteness_ratio,
)

LUMA_GAIN = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)  # 0.7496


def spreads(shape, k):
    return k * SCATTER / math.sqrt((shape[0] // 2) * (shape[1] // 2))


def noise(shape, sigma, seed):
    return sigma * np.random.default_rng(seed).standard_normal(shape)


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


# ---------- loading ----------


def test_8bit_png_keeps_values_scale_and_marks_limits(tmp_path):
    data = np.array([[0, 17], [128, 255]], dtype=np.uint8)
    path = tmp_path / "a.png"
    Image.fromarray(data).save(path)
    image = load_image(path)
    assert image.luma.dtype == np.float32 and image.luma.shape == (2, 2)
    assert np.array_equal(image.luma, data.astype(np.float32))
    assert (image.white, image.bit_depth, image.channels) == (255.0, 8, 1)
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


def test_float_tiff_keeps_values_above_one(tmp_path):
    data = np.array([[0.25, 1.0], [7.5, 0.5]], dtype=np.float32)
    path = tmp_path / "a.tiff"
    Image.fromarray(data).save(path)
    image = load_image(path)
    assert np.array_equal(image.luma, data)
    assert (image.white, image.bit_depth) == (1.0, None)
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


def test_animated_file_gives_its_first_frame(tmp_path):
    frames = [Image.fromarray(np.full((8, 8), v, dtype=np.uint8)) for v in (10, 200)]
    path = tmp_path / "a.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    image = load_image(path)
    assert np.all(image.luma == 10)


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


# ---------- noise level ----------


@pytest.mark.parametrize("sigma", [1, 2, 5, 10, 25])
def test_flat_image_reads_sigma_within_five_spreads(sigma):
    shape = (512, 512)
    result = read_level(128 + noise(shape, sigma, seed=sigma), white=255)
    assert_within(result.value, sigma, spreads(shape, 5))
    assert result.reliable is False or result.checks  # checks exist; trust is tested below


def test_a_slope_and_an_upright_edge_do_not_reach_hh():
    shape = (512, 512)
    y, x = np.mgrid[0:512, 0:512]
    ramp = 10 + 0.5 * x + 0.25 * y
    edge = np.where(x < 201, 40.0, 200.0)
    for scene in (ramp, edge):
        result = read_level(scene + noise(shape, 10, seed=3), white=1000)
        assert_within(result.value, 10, spreads(shape, 5))


def test_a_slanted_edge_biases_the_reading_by_under_one_percent():
    shape = (512, 512)
    y, x = np.mgrid[0:512, 0:512]
    scene = np.where(y - 0.6 * 512 > 0.35 * x, 170.0, 90.0)
    value = read_level(scene + noise(shape, 5, seed=4), white=255).value
    # About 0.8% of blocks straddle the edge; outliers at that share move the
    # median by 0.5 * 0.008 / 0.6356 = 0.6% of sigma, upward only.
    assert 5 * (1 - spreads(shape, 5)) <= value <= 5 * (1 + 0.009 + spreads(shape, 5))


def test_one_percent_of_wild_pixels_moves_the_reading_by_under_five_percent():
    shape = (512, 512)
    data = 128 + noise(shape, 5, seed=5)
    hit = np.random.default_rng(6).random(shape) < 0.01
    data[hit] = 250.0  # wild but not pinned, so nothing is masked
    value = read_level(data, white=255).value
    # 1 - 0.99^4 = 3.9% of blocks are hit, which lifts the median rule by 4.8%.
    assert 5 * (1 - spreads(shape, 5)) <= value <= 5 * (1.048 + spreads(shape, 5))


def test_pinned_impulses_are_masked_out():
    shape = (512, 512)
    data = np.clip(np.rint(128 + noise(shape, 5, seed=7)), 1, 254).astype(np.uint8)
    hit = np.random.default_rng(8).random(shape)
    data[hit < 0.005] = 0
    data[hit > 0.995] = 255
    result = read_level(data)
    assert_within(result.value, math.sqrt(25 + 1 / 12), spreads(shape, 5) + 0.02)
    assert by_name_check(result, "few_blocks_excluded").passed


def by_name_check(result, name):
    return next(c for c in result.checks if c.name == name)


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


@pytest.mark.parametrize("sigma", [1, 2, 5, 10])
def test_8bit_data_reads_sigma_plus_rounding_despite_the_half_level_lattice(sigma):
    shape = (512, 512)
    data = np.clip(np.rint(128 + noise(shape, sigma, seed=20 + sigma)), 1, 254).astype(np.uint8)
    result = read_level(data)
    # Rounding to whole levels adds variance 1/12. Interpolating inside the
    # lattice step costs about 1% at sigma = 1; allow 2% on top of five spreads.
    assert_within(result.value, math.sqrt(sigma**2 + 1 / 12), spreads(shape, 5) + 0.02)
    assert result.details["rounding_floor"] == pytest.approx(1 / math.sqrt(12))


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


def test_independent_channel_noise_adds_by_the_squared_weights():
    shape = (512, 512, 3)
    result = read_level(128 + noise(shape, 10, seed=32), white=255)
    assert_within(result.value, 10 * LUMA_GAIN, spreads(shape, 5))


# ---------- clipping ----------


def test_clipped_fraction_counts_pinned_pixels_exactly():
    data = np.full(512 * 512, 128, dtype=np.uint8)
    data[:1000] = 0
    data[1000:3500] = 255
    result = clipped_fraction(from_array(data.reshape(512, 512)))
    assert result.value == 3500 / (512 * 512)
    assert (result.details["at_low"], result.details["at_high"]) == (1000, 2500)
    assert not result.reliable  # 1.3% is over the 1% limit


def test_noise_is_read_from_the_unpinned_half_only():
    shape = (512, 512)
    data = 128 + noise(shape, 5, seed=40)
    data[:, :256] = 255.0
    result = read_level(data, white=255)
    assert_within(result.value, 5, spreads((512, 256), 5))
    assert not by_name_check(result, "few_blocks_excluded").passed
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
    assert not by_name_check(results["noise_level"], "noise_is_white").passed
    # Shifted by one pixel, the finest scale sees sigma and the next sees sigma / 2.
    assert_within(read_ratio(big[1:-1, 1:-1], white=255).value, 2.0, 0.08)


def test_noise_level_and_whiteness_share_one_finest_scale_reading():
    results = by_name(analyze(from_array(128 + noise((256, 256), 7, seed=53), white=255)))
    assert results["noise_level"].value == results["whiteness_ratio"].details["fine"]
    assert results["noise_level"].reliable


# ---------- edge cases ----------


def test_constant_images_give_no_error_and_no_false_reading(tmp_path):
    mid = by_name(analyze(from_array(np.full((64, 64), 128, dtype=np.uint8))))
    assert mid["noise_level"].value == 0 and mid["noise_level"].spread == 0
    assert mid["clipped_fraction"].value == 0
    assert mid["whiteness_ratio"].value is None and not mid["whiteness_ratio"].reliable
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
    assert by_name_check(result, "enough_blocks").passed == (blocks >= 1024)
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
    check = by_name_check(result, "finite_values")
    assert not check.passed and check.value == int(bad.sum()) + (0 if bad[0, 0] else 1)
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
        "white": 255.0, "transfer": "linear", "transfer_assumed": True,
    }  # fmt: skip
    assert [r["name"] for r in report["results"]] == [
        "noise_level",
        "clipped_fraction",
        "whiteness_ratio",
    ]
    for r in report["results"]:
        assert set(r) == {"name", "value", "unit", "spread", "reliable", "checks", "details"}


def test_command_prints_readings_and_writes_the_report(tmp_path, capsys):
    data = np.clip(np.rint(128 + noise((256, 256), 6, seed=71)), 1, 254).astype(np.uint8)
    picture, out = tmp_path / "in.png", tmp_path / "out.json"
    Image.fromarray(data).save(picture)
    assert main([str(picture), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "noise_level" in text and "8-bit" in text and "srgb (assumed)" in text
    assert json.loads(out.read_text())["results"][0]["reliable"] is True
