"""Repeating patterns: the floor, the two tests, the amplitude and the four quarters.

Expected values come from the module text of periodic.py (and section 6 of the walkthrough page):
a wave of amplitude A gives A back once the Hann window and the loss of a wave between bins are
taken out, with a scatter of 2.12 sigma / sqrt(M N) from the noise; honest noise of any shape
passes the bar at most 0.01 times per picture.
"""

import json
import math
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import from_array
from noise_analyzer import periodic as periodic_module
from noise_analyzer.cli import main, periodic_line
from noise_analyzer.periodic import (
    FALSE_RATE,
    MAX_LISTED,
    analyze_waves,
    bar_over_median,
    find_waves,
    periodic_block,
    periodic_reading,
    tail_of_median,
)
from noise_analyzer.readings import READINGS
from noise_analyzer.spectrumimage import render_spectrum

SUPERSAMPLE = 4


def grid(shape):
    return np.mgrid[: shape[0], : shape[1]]


def wave(shape, period, angle, amplitude, phase=0.3):
    """amplitude x cos of a plane wave of the given period (pixels) whose brightness changes
    along `angle` degrees from the horizontal axis, y pointing down."""
    yy, xx = grid(shape)
    f = 1.0 / period
    fx, fy = f * math.cos(math.radians(angle)), f * math.sin(math.radians(angle))
    return amplitude * np.cos(2 * np.pi * (fx * xx + fy * yy) + phase)


def noise(shape, seed, sigma=10.0, level=128.0):
    return level + sigma * np.random.default_rng(seed).standard_normal(shape)


def waves_of(luma, invalid=None, **kw):
    invalid = np.zeros(luma.shape, bool) if invalid is None else invalid
    return find_waves(luma, invalid, 255.0, keep_spectrum=kw.pop("keep_spectrum", False), **kw)


def working(pixels):
    return from_array(pixels, transfer="linear", white=255.0)


def edge_scene(kind, shape, seed):
    """A scene of straight edges or smooth outlines with antialiasing (drawn four times larger and
    averaged down), so that no staircase of the drawing repeats."""
    from PIL import ImageDraw

    height, width = shape
    rg = np.random.default_rng(seed)
    big = Image.new("L", (width * SUPERSAMPLE, height * SUPERSAMPLE), 60)
    draw = ImageDraw.Draw(big)
    s = SUPERSAMPLE
    if kind == "axis":
        draw.rectangle(
            [width // 5 * s, height // 4 * s, width * 3 // 5 * s, height * 3 // 4 * s], fill=190
        )
        draw.rectangle(
            [width // 2 * s, height // 8 * s, width * 9 // 10 * s, height // 3 * s], fill=120
        )
    elif kind == "slant":
        draw.polygon(
            [
                (width * 0.1 * s, height * 0.9 * s),
                (width * 0.7 * s, height * 0.1 * s),
                (width * 0.95 * s, height * 0.6 * s),
            ],
            fill=200,
        )
        draw.line(
            [(0, height * 0.3 * s), (width * s, height * 0.55 * s)],
            fill=20,
            width=max(3, height // 80) * s,
        )
    else:
        for _ in range(6):
            cx, cy = rg.uniform(0.15, 0.85) * width, rg.uniform(0.15, 0.85) * height
            r = rg.uniform(0.05, 0.15) * min(width, height)
            draw.ellipse(
                [(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s],
                fill=int(rg.integers(100, 240)),
            )
    return np.asarray(big.resize((width, height), Image.Resampling.BOX), dtype=float)


# --- the exact tail of a median ------------------------------------------------------------


def test_the_tail_of_a_median_matches_a_simulation_of_exponentials():
    n, m, c = 8, 4, 12.0
    rg = np.random.default_rng(3)
    draws = rg.exponential(size=(400_000, n + 1))
    others = np.sort(draws[:, :n], axis=1)[:, m - 1]
    seen = float(np.mean(draws[:, n] > c * others))
    wanted = tail_of_median(n, m, c)
    assert seen == pytest.approx(wanted, abs=4 * math.sqrt(wanted / 400_000))
    assert 0.002 < wanted < 0.02


@pytest.mark.parametrize("n,m", [(8, 4), (8, 6), (240, 120), (7, 4)])
def test_the_bar_over_a_median_gives_back_the_chance_asked_for(n, m):
    for chance in (1e-2, 1e-5, 1e-9):
        bar = bar_over_median(n, m, chance)
        assert tail_of_median(n, m, bar) == pytest.approx(chance, rel=1e-6)


# --- planted waves ----------------------------------------------------------------------------


def test_a_stripe_of_a_tenth_of_sigma_is_found_in_a_1024_picture_with_its_period_angle_and_size():
    shape = (1024, 1024)
    sigma, amplitude, period, angle = 10.0, 1.0, 17.3, 33.0
    luma = noise(shape, 11, sigma) + wave(shape, period, angle, amplitude)
    found = waves_of(luma)
    assert found.count == 1 and len(found.patterns) == 1
    p = found.patterns[0]
    assert p.period == pytest.approx(period, rel=0.002)
    assert p.direction == pytest.approx(angle, abs=0.1)
    # The scatter is 2.12 sigma / sqrt(M N) = 0.0207; a 1% error of the kernel is allowed too.
    spread = 2.12 * sigma / math.sqrt(shape[0] * shape[1])
    assert p.amplitude_spread == pytest.approx(spread, rel=0.05)
    assert abs(p.amplitude - amplitude) <= 4 * spread + 0.01 * amplitude
    # power over the floor: A^2 M N / (9 sigma^2) from the page, give or take its own scatter
    expected = amplitude**2 * shape[0] * shape[1] / (9 * sigma**2)
    assert p.height == pytest.approx(expected, rel=0.35)
    assert p.scope == "whole picture" and not p.may_be_scene
    assert p.multiple_of is None and p.multiples == ()


@pytest.mark.parametrize(
    "period,angle",
    [(8.0, 0.0), (8.0, 90.0), (13.7, -40.0), (5.3, 61.0), (2.4, 12.0), (41.0, 45.0), (3.0, -89.0)],
)
def test_the_amplitude_comes_back_whatever_the_period_angle_and_place_between_bins(period, angle):
    shape = (512, 512)
    amplitude, sigma = 2.0, 4.0
    luma = noise(shape, int(period * 10) + int(angle) + 100, sigma) + wave(
        shape, period, angle, amplitude, 1.1
    )
    found = waves_of(luma)
    assert found.count == 1
    p = found.patterns[0]
    spread = 2.12 * sigma / 512
    assert abs(p.amplitude - amplitude) <= 4 * spread + 0.01 * amplitude
    assert p.period == pytest.approx(period, rel=0.003)
    assert abs(((p.direction - angle) + 90) % 180 - 90) < 0.3


def test_a_wave_that_falls_midway_between_bins_gives_the_same_amplitude_as_one_on_a_bin():
    shape = (512, 512)
    on_bin = wave(shape, 512 / 64.0, 0.0, 3.0)
    between = wave(shape, 512 / 64.5, 0.0, 3.0)
    amplitudes = []
    for k, wave_ in enumerate((on_bin, between)):
        found = waves_of(noise(shape, 40 + k, 3.0) + wave_)
        assert found.count == 1
        amplitudes.append(found.patterns[0].amplitude)
    assert amplitudes[0] == pytest.approx(3.0, abs=0.06)
    assert amplitudes[1] == pytest.approx(3.0, abs=0.06)


def test_the_direction_axis_and_periods_along_x_and_y_are_those_of_the_wave():
    shape = (480, 640)
    found = waves_of(noise(shape, 5, 5.0) + wave(shape, 10.0, 0.0, 2.0))
    p = found.patterns[0]
    assert p.along_axis == "x" and abs(p.direction) < 0.05
    assert p.period_x == pytest.approx(10.0, rel=0.002) and p.period_y is None
    found = waves_of(noise(shape, 6, 5.0) + wave(shape, 10.0, 90.0, 2.0))
    p = found.patterns[0]
    assert p.along_axis == "y" and abs(abs(p.direction) - 90) < 0.05
    assert p.period_y == pytest.approx(10.0, rel=0.002) and p.period_x is None
    found = waves_of(noise(shape, 7, 5.0) + wave(shape, 10.0, 45.0, 2.0))
    p = found.patterns[0]
    assert p.along_axis is None and p.direction == pytest.approx(45.0, abs=0.1)
    assert p.period_x == pytest.approx(10 * math.sqrt(2), rel=0.003)


def test_two_waves_are_two_patterns_strongest_first():
    shape = (512, 512)
    luma = noise(shape, 8, 4.0) + wave(shape, 9.0, 20.0, 1.0) + wave(shape, 5.0, -70.0, 2.0)
    found = waves_of(luma)
    assert found.count == 2
    assert [round(p.period, 1) for p in found.patterns] == [5.0, 9.0]
    assert [p.rank for p in found.patterns] == [1, 2]
    assert found.patterns[0].height > found.patterns[1].height


def test_a_sawtooth_gives_its_period_and_the_patterns_at_its_multiples_name_it():
    shape = (512, 512)
    xx = grid(shape)[1]
    luma = noise(shape, 9, 5.0) + ((xx % 16) / 16.0 - 0.5) * 8
    found = waves_of(luma)
    first = found.patterns[0]
    assert first.period == pytest.approx(16.0, rel=0.002)
    assert first.multiple_of is None
    assert first.multiples[:3] == (2, 3, 4)
    for p in found.patterns[1:]:
        assert p.multiple_of == 1
        assert p.multiple_order == round(16.0 / p.period)
    # the amplitude of the m-th is that of the sawtooth's series: 2 x 8 / (pi m) over 2... of 8/pi m
    assert found.patterns[1].amplitude == pytest.approx(8 / (math.pi * 2), rel=0.08)


def test_a_wave_far_apart_from_an_unrelated_one_is_not_called_a_multiple():
    shape = (512, 512)
    luma = noise(shape, 10, 4.0) + wave(shape, 16.0, 0.0, 2.0) + wave(shape, 7.1, 0.0, 2.0)
    found = waves_of(luma)
    assert found.count == 2
    assert all(p.multiple_of is None and p.multiples == () for p in found.patterns)


# --- noise alone ----------------------------------------------------------------------------


def false_pictures(make, count):
    return sum(waves_of(make(i)).count > 0 for i in range(count))


def test_white_noise_gives_no_pattern_in_more_pictures_than_the_planned_rate_allows():
    count = 1500
    bad = false_pictures(lambda i: noise((96, 128), 1000 + i, 3.0), count)
    # 0.01 per picture is the ceiling; the count may scatter by 3 roots of it
    assert bad <= FALSE_RATE * count + 3 * math.sqrt(FALSE_RATE * count)


def test_coloured_noise_gives_no_pattern_beyond_the_planned_rate():
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9

    def make(i):
        x = np.random.default_rng(5000 + i).standard_normal((96, 160))
        x = np.apply_along_axis(lambda r: np.convolve(r, kernel, "same"), 1, x)
        x = np.apply_along_axis(
            lambda r: np.convolve(r, kernel[1:4] / kernel[1:4].sum(), "same"), 0, x
        )
        return 128 + 20 * x

    count = 600
    bad = false_pictures(make, count)
    assert bad <= FALSE_RATE * count + 3 * math.sqrt(FALSE_RATE * count)


def test_a_wave_is_found_in_coloured_noise_whose_floor_slopes_steeply():
    shape = (256, 384)
    x = np.random.default_rng(14).standard_normal(shape)
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9
    x = np.apply_along_axis(lambda r: np.convolve(r, kernel, "same"), 1, x)
    luma = 128 + 20 * x + wave(shape, 6.2, 0.0, 1.5)
    found = waves_of(luma)
    assert found.count == 1 and found.patterns[0].period == pytest.approx(6.2, rel=0.01)


@pytest.mark.parametrize("kind", ["axis", "slant", "discs"])
@pytest.mark.parametrize("shape", [(256, 256), (301, 477)])
@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_straight_edges_and_smooth_outlines_with_noise_give_no_pattern(kind, shape, sigma):
    luma = edge_scene(kind, shape, 7) + noise(shape, 77, sigma, 0.0)
    assert waves_of(luma).count == 0


def test_a_wave_on_a_scene_with_a_strong_edge_is_found_and_the_edge_is_not():
    shape = (512, 512)
    scene = edge_scene("slant", shape, 3)
    found = waves_of(scene + noise(shape, 31, 2.0, 0.0) + wave(shape, 9.0, 0.0, 1.5))
    assert [round(p.period, 1) for p in found.patterns] == [9.0]


def test_what_is_left_out_as_a_streak_is_still_reported_as_a_hump_with_its_reason():
    # An edge drawn without antialiasing leaves a staircase on lines through the copies of the
    # centre. It is not counted as a pattern, and it is not hidden either.
    from PIL import ImageDraw

    shape = (301, 477)
    im = Image.new("L", (477, 301), 60)
    draw = ImageDraw.Draw(im)
    draw.polygon([(48, 271), (334, 30), (453, 181)], fill=200)
    draw.line([(0, 90), (477, 166)], fill=20, width=3)
    luma = np.asarray(im, float) + noise(shape, 12, 1.0, 0.0)
    found = waves_of(luma)
    assert found.count == 0
    assert 0 < len(found.humps) <= periodic_module.MAX_HUMPS
    assert any("streak of a straight edge" in h.reason for h in found.humps)
    heights = [h.height for h in found.humps]
    assert heights == sorted(heights, reverse=True)
    block = periodic_block(found, working(luma))
    assert len(block["broad_humps"]) == len(found.humps) and block["broad_humps_cap"] == 10


# --- the four quarters --------------------------------------------------------------------------


def test_a_wave_that_runs_across_the_whole_frame_holds_in_all_four_quarters():
    shape = (512, 512)
    found = waves_of(noise(shape, 21, 4.0) + wave(shape, 8.0, 0.0, 2.0))
    p = found.patterns[0]
    assert not p.may_be_scene
    assert [q.holds for q in p.quarters] == [True] * 4
    assert [q.name for q in p.quarters] == ["top left", "top right", "bottom left", "bottom right"]
    assert all(q.amplitude == pytest.approx(2.0, abs=4 * q.spread + 0.05) for q in p.quarters)
    assert "all four quarters" in p.why and "along the horizontal axis" in p.why


def test_a_wave_that_is_missing_from_one_quarter_may_be_scene_and_names_the_quarter():
    shape = (512, 512)
    yy, xx = grid(shape)
    missing = (yy >= 256) & (xx >= 256)
    luma = noise(shape, 22, 3.0) + np.where(missing, 0.0, wave(shape, 8.0, 0.0, 3.0))
    found = waves_of(luma)
    p = found.patterns[0]
    assert p.may_be_scene
    assert [q.holds for q in p.quarters] == [True, True, True, False]
    assert "bottom right" in p.why and "amplitude" in p.why


def test_a_wave_whose_phase_flips_halfway_across_the_picture_may_be_scene():
    shape = (512, 512)
    xx = grid(shape)[1]
    flip = np.where(xx < 256, 0.0, np.pi)
    luma = noise(shape, 23, 5.0) + 2 * np.cos(2 * np.pi * xx / 8.0 + flip)
    p = waves_of(luma).patterns[0]
    assert p.may_be_scene
    assert not any(q.holds for q in p.quarters)


def test_a_wave_in_the_bottom_half_only_may_be_scene_with_the_amplitudes_of_the_quarters():
    shape = (512, 512)
    yy = grid(shape)[0]
    luma = noise(shape, 24, 5.0) + np.where(yy >= 256, wave(shape, 8.0, 0.0, 2.0), 0.0)
    p = waves_of(luma).patterns[0]
    assert p.may_be_scene
    assert "amplitudes in the four quarters" in p.why


def test_a_quarter_with_fewer_than_three_cycles_cannot_show_that_the_wave_runs_across_the_frame():
    missing = tuple(
        periodic_module.Quarter(name, None, None, None, False, "fewer than 3 cycles")
        for name in periodic_module.QUARTER_NAMES
    )
    scene, why = periodic_module._verdict(missing, None)
    assert scene and "fewer than 3 cycles" in why


def test_the_slowest_wave_allowed_still_has_three_cycles_in_a_quarter_and_can_hold():
    shape = (512, 512)
    found = waves_of(noise(shape, 25, 3.0) + wave(shape, 512 / 6.3, 0.0, 3.0))
    p = found.patterns[0]
    assert p.period == pytest.approx(512 / 6.3, rel=0.01)
    assert not p.may_be_scene


def test_a_wave_slower_than_six_cycles_across_the_picture_is_left_to_the_scene():
    shape = (512, 512)
    assert waves_of(noise(shape, 26, 3.0) + wave(shape, 170.0, 0.0, 6.0)).count == 0


# --- patterns of part of the frame ---


def test_a_wave_in_a_patch_of_the_picture_is_found_in_the_tiles_and_may_be_scene():
    shape = (512, 512)
    yy, xx = grid(shape)
    luma = noise(shape, 27, 5.0) + np.where(
        (yy < 128) & (xx < 128), wave(shape, 8.0, 0.0, 3.0), 0.0
    )
    found = waves_of(luma)
    assert found.count == 1
    p = found.patterns[0]
    assert p.scope == "part of the picture" and p.may_be_scene
    assert p.period == pytest.approx(8.0, rel=0.05)
    x0, y0, x1, y1 = p.region
    assert x0 >= 0 and y0 >= 0 and x1 <= 192 and y1 <= 192 and p.tiles >= 2
    assert "covers part of the frame" in p.why


def test_stripes_that_change_period_down_the_picture_are_found_tile_by_tile():
    # Horizontal stripes whose period goes from 6 to 9 pixels over the bottom 212 rows, as the
    # courses of a floor in perspective do: no narrow peak, but each tile has one.
    shape = (512, 512)
    yy = grid(shape)[0]
    period = np.interp(yy, [300, 512], [6, 9])
    phase = np.cumsum(2 * np.pi / period, axis=0)
    luma = noise(shape, 28, 5.0) + np.where(yy >= 300, 2.5 * np.cos(phase), 0.0)
    found = waves_of(luma)
    assert found.whole_count == 0 and found.count >= 1
    p = found.patterns[0]
    assert p.scope == "part of the picture" and p.may_be_scene
    assert p.region[1] >= 256 and p.tiles >= 3
    assert p.period_high > p.period_low


def test_a_wave_of_the_whole_picture_is_not_listed_again_from_its_tiles():
    shape = (512, 512)
    found = waves_of(noise(shape, 29, 3.0) + wave(shape, 8.0, 0.0, 2.0))
    assert found.count == 1 and found.whole_count == 1


def test_white_noise_gives_no_part_pattern_in_more_pictures_than_the_planned_rate_allows():
    count = 400
    bad = false_pictures(lambda i: noise((256, 256), 9000 + i, 3.0), count)
    assert bad <= FALSE_RATE * count + 3 * math.sqrt(FALSE_RATE * count)


# --- the reading, its checks and the block ---


def reading_of(luma):
    image = working(luma)
    return image, periodic_reading(analyze_waves(image), image)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def test_the_reading_is_the_count_and_passes_its_checks_on_white_noise_with_a_wave():
    image, result = reading_of(noise((512, 512), 30, 3.0) + wave((512, 512), 8.0, 20.0, 1.0))
    assert result.name == "periodic_peaks" and result.value == 1.0 and result.unit == "patterns"
    assert result.spread == pytest.approx(math.sqrt(FALSE_RATE))
    assert result.checks_passed
    assert result.version == READINGS["periodic_peaks"].version == 1
    assert result.use == "judge"
    assert result.details["patterns"] == 1 and result.details["listed"] == 1


def test_a_picture_with_no_pattern_has_a_value_of_zero_that_passes():
    _, result = reading_of(noise((256, 256), 31, 3.0))
    assert result.value == 0.0 and result.checks_passed


@pytest.mark.parametrize(
    "shape,make",
    [
        ((5, 5), lambda s: noise(s, 1)),
        ((1, 40), lambda s: noise(s, 2)),
        ((1, 1), lambda s: np.full(s, 7.0)),
        ((64, 64), lambda s: np.full(s, 100.0)),
        ((7, 9), lambda s: noise(s, 3)),
    ],
)
def test_a_picture_with_no_floor_has_no_value_and_a_failed_check_that_says_why(shape, make):
    image, result = reading_of(make(shape))
    assert result.value is None
    failed = check(result, "floor_exists")
    assert not failed.passed and failed.note
    assert "reason" in result.details


def test_the_floor_check_fails_when_scene_structure_shows_through_it():
    shape = (512, 512)
    text = edge_scene("axis", shape, 1) + noise(shape, 32, 1.0, 0.0)
    _, result = reading_of(text)
    assert not check(result, "bins_follow_the_noise_law").passed
    _, honest = reading_of(noise(shape, 33, 3.0))
    assert check(honest, "bins_follow_the_noise_law").passed


def test_holes_over_a_tenth_of_the_picture_fail_a_check_and_fewer_do_not():
    shape = (256, 256)
    rg = np.random.default_rng(34)
    base = noise(shape, 35, 3.0) + wave(shape, 8.0, 0.0, 1.5)
    for share, passes in ((0.03, True), (0.2, False)):
        image = from_array(base, transfer="linear", white=255.0)
        mask = rg.random(shape) < share
        luma = np.where(mask, np.nan, base)
        result = periodic_reading(
            analyze_waves(from_array(luma, transfer="linear", white=255.0)), image
        )
        assert check(result, "few_pixels_missing").passed is passes


def test_a_wave_is_found_through_holes_with_its_amplitude():
    shape = (512, 512)
    rg = np.random.default_rng(36)
    luma = noise(shape, 37, 4.0) + wave(shape, 8.0, 0.0, 2.0)
    invalid = rg.random(shape) < 0.05
    found = waves_of(np.where(invalid, 0.0, luma), invalid)
    assert found.count == 1
    assert found.patterns[0].amplitude == pytest.approx(2.0, abs=0.08)


def test_a_wave_is_found_across_bands_of_holes():
    shape = (512, 512)
    luma = noise(shape, 38, 4.0) + wave(shape, 8.0, 0.0, 2.0)
    invalid = np.zeros(shape, bool)
    invalid[100:160, :] = True
    invalid[:, 300:330] = True
    found = waves_of(luma, invalid)
    assert found.count == 1 and found.patterns[0].period == pytest.approx(8.0, rel=0.005)


def test_the_block_gives_each_pattern_in_levels_with_the_full_count_beside_the_list():
    shape = (512, 512)
    image = from_array(
        np.clip(noise(shape, 39, 3.0, 512.0) + wave(shape, 8.0, 0.0, 8.0), 0, 1023).astype(
            np.uint16
        ),
        transfer="linear",
        white=1023.0,
    )
    block = periodic_block(analyze_waves(image), image)
    assert block["patterns_found"] == 1 and block["listed"] == 1 and block["list_cap"] == MAX_LISTED
    p = block["patterns"][0]
    assert p["amplitude"] == pytest.approx(8.0, abs=0.2)
    assert p["amplitude_in_8bit_levels"] == pytest.approx(8.0 * 255 / 1023, abs=0.06)
    assert p["scope"] == "whole picture" and p["may_be_scene"] is False and p["why"]
    assert {q["quarter"] for q in p["quarters"]} == {
        "top left",
        "top right",
        "bottom left",
        "bottom right",
    }
    json.dumps(block, allow_nan=False)


def test_the_list_stops_at_the_cap_and_the_count_beside_it_does_not():
    shape = (512, 512)
    rg = np.random.default_rng(40)
    luma = noise(shape, 41, 2.0)
    used = set()
    while len(used) < MAX_LISTED + 10:
        u, v = int(rg.integers(8, 120)), int(rg.integers(-120, 120))
        if all(abs(u - a) > 4 or abs(v - b) > 4 for a, b in used):
            used.add((u, v))
    yy, xx = grid(shape)
    for u, v in used:
        luma = luma + 2.5 * np.cos(2 * np.pi * (u * xx + v * yy) / 512.0 + 0.4)
    found = waves_of(luma)
    assert found.count >= MAX_LISTED + 5 and len(found.patterns) == MAX_LISTED
    heights = [p.height for p in found.patterns]
    assert heights == sorted(heights, reverse=True)
    block = periodic_block(found, working(luma))
    assert block["patterns_found"] == found.count and block["listed"] == MAX_LISTED


def test_the_odd_sizes_and_small_pictures_do_not_raise():
    rg = np.random.default_rng(42)
    for rows, cols in [(1, 1), (2, 7), (8, 8), (9, 31), (33, 17), (64, 65), (101, 3), (130, 257)]:
        luma = 100 + 3 * rg.standard_normal((rows, cols))
        for mask in (np.zeros((rows, cols), bool), rg.random((rows, cols)) < 0.1):
            found = waves_of(luma, mask)
            assert found.count >= 0
            result = periodic_reading(found, working(luma))
            assert result.value is None or result.value >= 0


def test_four_k_costs_at_most_two_seconds():
    luma = noise((2160, 3840), 43, 3.0) + wave((2160, 3840), 12.0, 30.0, 1.0)
    start = time.perf_counter()
    found = waves_of(luma, keep_spectrum=True)
    took = time.perf_counter() - start
    assert found.count == 1 and found.patterns[0].period == pytest.approx(12.0, rel=0.002)
    assert took < 2.0


# --- the command and the picture ---


def write_png(path, luma):
    Image.fromarray(np.clip(np.rint(luma), 0, 255).astype(np.uint8)).save(path)


def test_the_command_prints_one_line_writes_the_block_and_the_spectrum(tmp_path, capsys):
    shape = (256, 320)
    luma = noise(shape, 44, 6.0) + wave(shape, 8.0, 0.0, 4.0)
    src = tmp_path / "t.png"
    write_png(src, luma)
    out = tmp_path / "r.json"
    spec = tmp_path / "s.png"
    assert main([str(src), "--out", str(out), "--spectrum", str(spec)]) == 0
    text = capsys.readouterr().out
    lines = [ln for ln in text.splitlines() if ln.startswith("repeating patterns:")]
    assert len(lines) == 1
    assert "1 found" in lines[0] and "period 7.99" in lines[0] and "whole frame" in lines[0]
    report = json.loads(out.read_text())
    assert report["repeating_patterns"]["patterns_found"] == 1
    assert next(r for r in report["results"] if r["name"] == "periodic_peaks")["value"] == 1
    assert Image.open(spec).format == "PNG"
    assert f"spectrum written to {spec}" in text


def test_the_line_says_none_when_nothing_stands_out_and_names_a_failed_check():
    image = working(noise((200, 200), 45, 3.0))
    waves = analyze_waves(image)
    line = periodic_line(waves, periodic_reading(waves, image), image)
    assert line.startswith("repeating patterns: none stands out")
    shape = (512, 512)
    scene = working(edge_scene("axis", shape, 1) + noise(shape, 46, 1.0, 0.0))
    waves = analyze_waves(scene)
    line = periodic_line(waves, periodic_reading(waves, scene), scene)
    assert "a check failed (bins_follow_the_noise_law)" in line


def test_the_command_says_why_no_spectrum_was_written_for_a_picture_with_no_floor(tmp_path, capsys):
    src = tmp_path / "flat.png"
    write_png(src, np.full((64, 64), 90.0))
    spec = tmp_path / "s.png"
    assert main([str(src), "--spectrum", str(spec)]) == 1
    captured = capsys.readouterr()
    assert "--spectrum: no picture was written" in captured.err and not spec.exists()
    assert "repeating patterns: no floor to measure them against" in captured.out


def test_the_spectrum_is_never_written_over_the_input_or_another_picture(tmp_path, capsys):
    src = tmp_path / "t.png"
    write_png(src, noise((128, 128), 47, 5.0))
    with pytest.raises(SystemExit):
        main([str(src), "--spectrum", str(src)])
    assert "would overwrite one of the input pictures" in capsys.readouterr().err
    other = tmp_path / "x.png"
    with pytest.raises(SystemExit):
        main([str(src), "--spectrum", str(other), "--stray-map", str(other)])
    assert "name the same file" in capsys.readouterr().err


def test_the_spectrum_picture_rings_a_wave_round_and_orange_and_scene_square_and_blue():
    shape = (256, 256)
    yy = grid(shape)[0]
    luma = (
        noise(shape, 48, 4.0)
        + wave(shape, 8.0, 0.0, 3.0)
        + np.where(yy >= 128, wave(shape, 5.0, 90.0, 3.0), 0.0)
    )
    found = find_waves(luma, np.zeros(shape, bool), 255.0, keep_spectrum=True)
    assert [p.may_be_scene for p in found.patterns] == [False, True] or [
        p.may_be_scene for p in found.patterns
    ] == [True, False]
    picture = render_spectrum(found, "t.png")
    assert picture.mode == "RGB" and picture.width >= 480
    array = np.asarray(picture)
    orange = (np.abs(array.astype(int) - np.array([230, 97, 1])).sum(axis=2) < 40).sum()
    blue = (np.abs(array.astype(int) - np.array([33, 102, 172])).sum(axis=2) < 40).sum()
    assert orange > 20 and blue > 20


def test_the_spectrum_picture_is_not_drawn_without_a_kept_spectrum():
    found = waves_of(noise((64, 64), 49, 3.0))
    with pytest.raises(ValueError):
        render_spectrum(found)


def test_every_constant_that_sets_a_bar_is_stated_in_the_module():
    assert periodic_module.FALSE_RATE == 0.01
    assert periodic_module.SPACING == 3


def test_a_quarter_shifted_in_phase_alone_does_not_hold_and_says_so():
    shape = (512, 512)
    yy, xx = grid(shape)
    shift = np.where((yy >= 256) & (xx >= 256), 1.5, 0.0)
    luma = noise(shape, 50, 3.0) + 3 * np.cos(2 * np.pi * xx / 8.0 + shift)
    p = waves_of(luma).patterns[0]
    assert p.may_be_scene
    failed = [q for q in p.quarters if not q.holds]
    assert [q.name for q in failed] == ["bottom right"] or len(failed) >= 1
    assert any("phase differs" in q.note for q in failed)


def test_the_first_bar_is_the_exact_one_for_the_smallest_block_and_the_bins_tested():
    found = waves_of(noise((256, 256), 51, 3.0))
    m = (found.block_bins + 1) // 2
    wanted = bar_over_median(
        found.block_bins, m, FALSE_RATE * periodic_module.WHOLE_SHARE / found.bins
    )
    assert found.bar_first == pytest.approx(wanted, rel=1e-9)
    assert found.tiles_total == 16 and found.tile_size == 64
    share = FALSE_RATE * (1 - periodic_module.WHOLE_SHARE) / found.tiles_total
    assert found.tile_chance == pytest.approx(share, rel=1e-12)


def test_the_whole_spectrum_is_drawn_symmetric_about_its_centre_and_the_shrink_keeps_peaks():
    from noise_analyzer.spectrumimage import _full_plane, _shrink

    rows, cols = 6, 9
    spectrum = np.fft.rfft2(np.random.default_rng(52).standard_normal((rows, cols)))
    half = np.abs(spectrum) ** 2
    full = _full_plane(half, rows, cols)
    assert full.shape == (rows, cols)
    centre_v, centre_u = rows // 2, cols // 2
    for dv in range(-2, 3):
        for du in range(-4, 5):
            a = full[centre_v + dv, centre_u + du]
            b = full[centre_v - dv, centre_u - du] if abs(dv) < rows // 2 else a
            assert a == b
    grey = np.zeros((10, 10), np.uint8)
    grey[3, 7] = 255
    small = _shrink(grey, 4)
    assert small.shape == (3, 3) and small.max() == 255


def test_the_ring_test_takes_the_sixth_smallest_of_the_eight_bins_three_away():
    power = np.full((64, 64), 100.0)
    for value, (dv, du) in enumerate(periodic_module.RING, start=1):
        power[10 + dv, 10 + du] = float(value)
    got = periodic_module._ring_test(power, np.array([10]), np.array([10]), 64, 64)
    assert got[0] == 6.0


def test_the_floor_is_interpolated_in_the_log_so_a_log_linear_floor_is_followed_exactly():
    rows = cols = 64
    centre_v = np.array([-24.0, -8.0, 8.0, 24.0])
    centre_u = np.array([4.0, 16.0])
    medians = np.exp(0.05 * centre_v[:, None] + 0.03 * centre_u[None, :])
    floor = periodic_module._floor_median(medians, centre_v, centre_u, rows, cols)
    assert floor[0, 10] == pytest.approx(math.exp(0.03 * 10), rel=1e-9)
    assert floor[16, 10] == pytest.approx(math.exp(0.05 * 16 + 0.03 * 10), rel=1e-9)


def test_the_floor_is_made_of_every_third_row_and_column_so_its_bins_are_independent():
    found = waves_of(noise((96, 160), 60, 10.0))
    # rows -48..47 every third: 32; columns 0..80 every third: 27
    assert found.independent_bins == 32 * 27


def test_pixels_marked_invalid_do_not_count_whatever_finite_value_they_hold():
    shape = (200, 200)
    invalid = np.zeros(shape, bool)
    invalid[40:90, 20:150] = True
    luma = noise(shape, 61, 10.0)
    plain = np.where(invalid, 128.0, luma)
    wild = np.where(invalid, 5000.0, luma)
    a = waves_of(plain, invalid)
    b = waves_of(wild, invalid)
    assert a.count == b.count == 0
    assert b.floor_mean_median == pytest.approx(a.floor_mean_median, rel=1e-9)


def test_the_noise_law_check_allows_the_chance_scatter_of_the_shares_and_no_more():
    base = waves_of(noise((200, 200), 62, 5.0))
    n = 100
    high, low = math.exp(-3), 1 - math.exp(-0.25)
    room = high * periodic_module.LAW_SLACK + 3 * math.sqrt(high * (1 - high) / n)
    fine = replace(
        base,
        shares_n=n,
        share_high_wanted=high,
        share_low_wanted=low,
        share_high=high + room * 0.9,
        share_low=low,
    )
    assert periodic_module._law_check(fine).passed
    too_many = replace(fine, share_high=high + room * 1.2)
    assert not periodic_module._law_check(too_many).passed
    no_scatter = high * periodic_module.LAW_SLACK
    assert room > 2 * no_scatter


def test_the_line_names_the_strongest_three_and_counts_the_rest():
    shape = (256, 256)
    luma = (
        noise(shape, 63, 2.0)
        + wave(shape, 8.0, 0.0, 6.0)
        + wave(shape, 6.4, 90.0, 5.0)
        + wave(shape, 5.0, 45.0, 4.0)
        + wave(shape, 11.0, -30.0, 3.0)
    )
    image = working(luma)
    waves = analyze_waves(image)
    line = periodic_line(waves, periodic_reading(waves, image), image)
    assert waves.count == 4
    assert "1) period" in line and "3) period" in line and "4) period" not in line
    assert "and 1 more in the report" in line


def test_a_wave_with_fewer_than_three_cycles_across_a_quarter_of_an_odd_picture_says_so():
    shape = (256, 513)
    luma = noise(shape, 2, 2.0) + wave(shape, 513 / 6.0, 0.0, 5.0)
    found = waves_of(luma)
    assert found.count == 1 and found.patterns[0].may_be_scene
    assert "fewer than 3 cycles" in found.patterns[0].quarters[0].note


def spectrum_body(picture, shape):
    """The grey plane of a spectrum picture, without the header and the margin to its right."""
    zoom = min(8, max(1, -(-480 // shape[1])))
    return np.asarray(picture).astype(int)[-shape[0] * zoom :, : shape[1] * zoom], zoom


def spectrum_colours(body):
    orange = np.abs(body - np.array([230, 97, 1])).sum(axis=2) < 40
    blue = np.abs(body - np.array([33, 102, 172])).sum(axis=2) < 40
    return orange, blue


def test_a_wave_that_holds_is_ringed_round_and_orange_on_both_sides_of_the_centre():
    shape = (256, 256)
    found = find_waves(
        noise(shape, 64, 4.0) + wave(shape, 8.0, 0.0, 3.0), np.zeros(shape, bool), 255.0
    )
    assert [p.may_be_scene for p in found.patterns] == [False]
    body, zoom = spectrum_body(render_spectrum(found, "t.png"), shape)
    orange, blue = spectrum_colours(body)
    assert blue.sum() == 0
    middle = body.shape[1] // 2
    assert orange[:, middle:].sum() > 20 and orange[:, :middle].sum() > 20
    # the ring on the unnumbered side: round leaves the corners of its box empty
    ys, xs = np.nonzero(orange[:, :middle])
    assert not orange[ys.min() : ys.min() + 2, xs.min() : xs.min() + 2].all()
    assert not orange[ys.max() - 1 : ys.max() + 1, xs.max() - 1 : xs.max() + 1].all()


def test_a_wave_that_may_be_scene_is_ringed_square_and_blue():
    shape = (256, 256)
    yy = grid(shape)[0]
    luma = noise(shape, 65, 4.0) + np.where(yy >= 128, wave(shape, 5.0, 90.0, 3.0), 0.0)
    found = find_waves(luma, np.zeros(shape, bool), 255.0)
    assert [p.may_be_scene for p in found.patterns] == [True]
    body, _ = spectrum_body(render_spectrum(found, "t.png"), shape)
    orange, blue = spectrum_colours(body)
    assert orange.sum() == 0 and blue.sum() > 40
    upper = blue[: blue.shape[0] // 2]
    ys, xs = np.nonzero(upper)
    assert upper[ys.min() : ys.min() + 2, xs.min() : xs.min() + 2].all()
    assert upper[ys.max() - 1 : ys.max() + 1, xs.max() - 1 : xs.max() + 1].all()


def test_a_small_picture_is_enlarged_and_the_ring_sits_where_the_wave_is():
    shape = (64, 64)
    found = find_waves(
        noise(shape, 66, 4.0) + wave(shape, 8.0, 0.0, 3.0), np.zeros(shape, bool), 255.0
    )
    picture = render_spectrum(found, "t.png")
    assert picture.height >= 480
    body, zoom = spectrum_body(picture, shape)
    assert zoom == 8
    orange, _ = spectrum_colours(body)
    xs = np.nonzero(orange)[1]
    # the rings are 8 bins either side of the centre, 8 pixels to a bin
    assert xs.max() - xs.min() > 2 * 8 * 8 - 40


def test_the_grey_scale_leaves_a_few_percent_black_and_hardly_any_white():
    shape = (128, 128)
    found = find_waves(noise(shape, 67, 4.0), np.zeros(shape, bool), 255.0)
    body, _ = spectrum_body(render_spectrum(found, "t.png"), shape)
    grey = body[:, :, 0]
    assert 0.01 < (grey == 0).mean() < 0.035
    assert (grey == 255).mean() < 0.005


def test_candidates_within_two_bins_merge_into_the_stronger_and_three_apart_stay_two():
    v = np.array([10, 12, 20, 23])
    u = np.array([10, 10, 30, 30])
    strength = np.array([5.0, 9.0, 7.0, 6.0])
    keep = periodic_module._local_maxima(v, u, strength, 64, 64)
    assert keep.tolist() == [False, True, True, True]


def antialiased_lines(shape, seed, scale=4):
    """Three long straight lines at random angles, drawn four times larger and averaged down."""
    from PIL import ImageDraw

    height, width = shape
    rg = np.random.default_rng(seed)
    big = Image.new("L", (width * scale, height * scale), 60)
    draw = ImageDraw.Draw(big)
    for _ in range(3):
        a = rg.uniform(0, 2 * np.pi)
        rg.uniform()  # the draw that fixed these seeds' scenes
        cx, cy = rg.uniform(0.2, 0.8) * width, rg.uniform(0.2, 0.8) * height
        reach = max(height, width)
        draw.line(
            [
                ((cx - reach * np.cos(a)) * scale, (cy - reach * np.sin(a)) * scale),
                ((cx + reach * np.cos(a)) * scale, (cy + reach * np.sin(a)) * scale),
            ],
            fill=int(rg.integers(100, 250)),
            width=int(rg.integers(2, 6)) * scale,
        )
    return np.asarray(big.resize((width, height), Image.Resampling.BOX), dtype=float)


def test_a_candidate_on_a_streak_needs_a_higher_bar_and_fewer_lines_give_patterns(monkeypatch):
    shape = (256, 256)
    seeds = [4, 6, 16, 18, 24, 34]

    def total():
        return sum(
            waves_of(antialiased_lines(shape, s) + noise(shape, 500 + s, 0.6, 0.0)).count
            for s in seeds
        )

    with_margin = total()
    monkeypatch.setattr(periodic_module, "STREAK_MARGIN", 1.0)
    assert with_margin < total()


def test_a_quarter_amplitude_has_the_bias_of_the_noise_taken_out():
    shape = (256, 256)
    sigma = 10.0
    data = noise(shape, 70, sigma, 0.0)
    rg = np.random.default_rng(71)
    k = 200
    fx = rg.uniform(0.03, 0.4, k)
    fy = rg.uniform(-0.4, 0.4, k)
    out = periodic_module._quarters(data, np.ones(shape, bool), fx, fy, np.full(k, sigma**2))
    amplitudes = np.array([q.amplitude for quarters in out for q in quarters])
    spreads = np.array([q.spread for quarters in out for q in quarters])
    # the bare amplitude of noise has a mean square of 2 scatters squared (3 with the search for
    # the quarter's own frequency); with that taken out about 1.3 is left
    assert np.mean(amplitudes**2) < 2.0 * np.mean(spreads**2)
    assert np.mean(amplitudes**2) > 0.3 * np.mean(spreads**2)


def test_a_wave_half_as_strong_in_one_quarter_is_mostly_not_called_scene_when_it_is_in_the_noise():
    shape = (256, 256)
    yy, xx = grid(shape)
    scene = 0
    for seed in range(20):
        w = wave(shape, 8.0, 0.0, 2.0)
        luma = noise(shape, 80 + seed, 10.0) + np.where((yy < 128) & (xx < 128), 0.5 * w, w)
        patterns = waves_of(luma).patterns
        assert len(patterns) == 1
        scene += patterns[0].may_be_scene
    # the quarter's own scatter is allowed for: about a third are called scene, not all
    assert scene < 14


def banded_noise(shape, seed, centre, width, gain):
    """Noise with one broad hump of extra power in its spectrum: a texture, not a wave."""
    x = np.random.default_rng(seed).standard_normal(shape)
    spectrum = np.fft.fft2(x)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    hump = np.exp(-((fx - centre[0]) ** 2 + (fy - centre[1]) ** 2) / (2 * width**2))
    hump += np.exp(-((fx + centre[0]) ** 2 + (fy + centre[1]) ** 2) / (2 * width**2))
    return 128 + 10 * np.real(np.fft.ifft2(spectrum * (1 + gain * hump)))


def test_the_bins_round_a_candidate_must_be_low_so_a_broad_hump_of_texture_is_mostly_left_out():
    total = sum(
        waves_of(banded_noise((256, 256), seed, (0.2, 0.1), 0.04, 4.0)).count for seed in range(15)
    )
    # 8 over 15 pictures; with no test of the ring round each candidate it is 17
    assert total <= 12


def test_a_wave_is_found_through_pixels_that_hold_nan_even_when_none_is_marked_invalid():
    shape = (256, 256)
    luma = noise(shape, 72, 5.0) + wave(shape, 8.0, 0.0, 3.0)
    luma[30:60, 40:200] = np.nan
    found = waves_of(luma)
    assert found.reason is None and found.count == 1
    assert found.patterns[0].period == pytest.approx(8.0, rel=0.01)


# --- waves that are their own mirror image: half a cycle per pixel ---------------------------


def cosine(shape, fx, fy, amplitude, phase=0.0):
    yy, xx = grid(shape)
    return amplitude * np.cos(2 * np.pi * (fx * xx + fy * yy) + phase)


def only_pattern(found):
    assert found.count == 1 and len(found.patterns) == 1
    assert found.patterns[0].scope == "whole picture"
    return found.patterns[0]


@pytest.mark.parametrize("shape", [(1024, 1024), (512, 640), (1023, 1021), (1024, 1021)])
def test_a_checkerboard_reads_its_amplitude_once_holds_in_all_quarters_and_is_listed_once(shape):
    luma = noise(shape, 90, 4.0, 120.0) + cosine(shape, 0.5, 0.5, 2.0)
    p = only_pattern(waves_of(luma))
    assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.02)
    assert p.period == pytest.approx(math.sqrt(2), rel=1e-3)
    assert abs(p.direction) == pytest.approx(45.0, abs=0.1)
    assert not p.may_be_scene
    assert all(q.holds for q in p.quarters)
    assert p.amplitude_spread < 0.02


@pytest.mark.parametrize("shape", [(1024, 1024), (512, 640), (1023, 1021)])
def test_lines_on_every_second_column_or_row_read_their_amplitude_and_hold(shape):
    for fx, fy, axis in ((0.5, 0.0, "x"), (0.0, 0.5, "y")):
        luma = noise(shape, 91, 4.0, 120.0) + cosine(shape, fx, fy, 2.0)
        p = only_pattern(waves_of(luma))
        assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.03)
        assert p.period == pytest.approx(2.0, rel=1e-3)
        assert p.along_axis == axis and not p.may_be_scene
        assert all(q.holds for q in p.quarters)


@pytest.mark.parametrize("shape", [(1024, 1024), (1023, 1021)])
@pytest.mark.parametrize("period", [2.0, 2.01, 2.1])
def test_a_wave_close_to_half_a_cycle_per_pixel_reads_its_period_and_amplitude(shape, period):
    luma = noise(shape, 92, 4.0, 120.0) + cosine(shape, 1 / period, 0.0, 2.0)
    p = only_pattern(waves_of(luma))
    assert p.period == pytest.approx(period, rel=1e-3)
    assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.06)
    assert not p.may_be_scene and all(q.holds for q in p.quarters)


@pytest.mark.parametrize("shape", [(1024, 1024), (1023, 1021)])
@pytest.mark.parametrize("period", [2.001, 2.002])
def test_a_wave_within_two_bins_of_its_mirror_is_read_whole_and_not_judged_by_its_quarters(
    shape, period
):
    luma = noise(shape, 93, 4.0, 120.0) + cosine(shape, 1 / period, 0.0, 2.0)
    p = only_pattern(waves_of(luma))
    assert p.period == pytest.approx(period, abs=3e-4)
    assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.15)
    # a quarter's lobe is twice as wide, and cannot tell the wave from its mirror image there
    assert p.may_be_scene and "mirror image" in p.why and "cannot show it running" in p.why
    assert all(q.amplitude is None and "mirror image" in q.note for q in p.quarters)


@pytest.mark.parametrize("phase", [0.0, 0.3, 1.0])
def test_at_half_a_cycle_the_amplitude_is_that_of_the_samples_a_times_cos_of_the_phase(phase):
    shape = (512, 512)
    luma = noise(shape, 94, 1.0, 120.0) + cosine(shape, 0.5, 0.5, 2.0, phase)
    p = only_pattern(waves_of(luma))
    assert p.amplitude == pytest.approx(2.0 * math.cos(phase), abs=4 * p.amplitude_spread + 0.01)
    assert (p.fx, p.fy) == (0.5, 0.5)


def test_a_wave_whose_samples_are_all_zero_is_not_there():
    shape = (512, 512)
    luma = noise(shape, 95, 1.0, 120.0) + cosine(shape, 0.5, 0.5, 2.0, math.pi / 2)
    assert waves_of(luma).count == 0


def test_waves_with_half_a_cycle_one_way_and_another_frequency_the_other_read_as_before():
    shape = (512, 512)
    for fx, fy in ((0.5, 0.2), (0.499, 0.2), (0.3, 0.5), (0.3, 0.499), (0.5, 0.49)):
        luma = noise(shape, 96, 3.0, 120.0) + cosine(shape, fx, fy, 2.0)
        p = only_pattern(waves_of(luma))
        assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.03), (fx, fy)
        assert not p.may_be_scene, (fx, fy)


def test_a_checkerboard_and_a_stripe_are_two_patterns_each_with_its_own_amplitude():
    shape = (512, 512)
    luma = (
        noise(shape, 97, 3.0, 120.0) + cosine(shape, 0.5, 0.5, 2.0) + cosine(shape, 1 / 8, 0, 3.0)
    )
    found = waves_of(luma)
    assert found.count == 2
    by_period = {round(p.period, 2): p for p in found.patterns}
    assert by_period[1.41].amplitude == pytest.approx(2.0, abs=0.05)
    assert by_period[8.0].amplitude == pytest.approx(3.0, abs=0.05)


def test_the_checkerboard_pattern_is_not_listed_again_as_a_pattern_of_part_of_the_picture():
    shape = (1024, 1024)
    found = waves_of(noise(shape, 98, 4.0, 120.0) + cosine(shape, 0.5, 0.5, 2.0))
    assert [p.scope for p in found.patterns] == ["whole picture"]


def test_a_frequency_has_one_standard_form_whatever_its_sign_or_whole_cycles():
    fold = periodic_module._fold
    for given, want in (
        ((0.5, -0.5), (0.5, 0.5)),
        ((-0.5, -0.5), (0.5, 0.5)),
        ((0.0, -0.5), (0.0, 0.5)),
        ((-0.3, 0.2), (0.3, -0.2)),
        ((0.7, 0.1), (0.3, -0.1)),
        ((0.5, -0.2), (0.5, 0.2)),
    ):
        got = fold(np.array([given[0]]), np.array([given[1]]))
        assert (float(got[0][0]), float(got[1][0])) == pytest.approx(want, abs=1e-12), given


def test_frequencies_that_sampling_or_the_mirror_makes_one_are_no_distance_apart():
    gap = periodic_module._alias_gap
    assert gap(0.5, 0.5, 0.5, -0.5) == pytest.approx(0.0, abs=1e-12)
    assert gap(0.5, 0.49, 0.5, -0.49) == pytest.approx(0.0, abs=1e-12)
    assert gap(0.3, 0.1, -0.3, -0.1) == pytest.approx(0.0, abs=1e-12)
    assert gap(0.3, 0.1, 1.3, 0.1) == pytest.approx(0.0, abs=1e-12)
    assert gap(0.3, 0.1, 0.3, 0.2) == pytest.approx(0.1, abs=1e-12)


def test_a_wave_and_its_mirror_image_overlap_only_near_the_few_points_that_are_their_own():
    gap = periodic_module._near_mirror
    assert gap(np.array([0.5]), np.array([0.0]), 1024, 1024)[0]
    assert gap(np.array([0.5]), np.array([0.5]), 1024, 1024)[0]
    assert gap(np.array([0.5 - 2 / 1024]), np.array([2 / 1024]), 1024, 1024)[0]
    assert not gap(np.array([0.5 - 4 / 1024]), np.array([0.0]), 1024, 1024)[0]
    assert not gap(np.array([0.5]), np.array([0.2]), 1024, 1024)[0]
    assert not gap(np.array([0.1]), np.array([0.1]), 1024, 1024)[0]


def test_the_scatter_of_a_wave_on_a_bin_that_is_its_own_mirror_is_that_of_one_real_part():
    shape = (512, 512)
    sigma = 4.0
    p = only_pattern(waves_of(noise(shape, 99, sigma, 120.0) + cosine(shape, 0.5, 0.5, 2.0)))
    window = np.hanning(512)
    s1, s2 = np.outer(window, window).sum(), (np.outer(window, window) ** 2).sum()
    # one real number, not a complex one: sigma sqrt(S2) / S1; any other bin gives sqrt(2) times it
    assert p.amplitude_spread == pytest.approx(sigma * math.sqrt(s2) / s1, rel=0.15)


def test_a_quarter_amplitude_on_a_mirror_bin_has_the_noise_taken_out():
    shape = (128, 128)
    sigma = 10.0
    amplitudes, spreads = [], []
    for seed in range(60):
        data = noise(shape, 300 + seed, sigma, 0.0)
        out = periodic_module._quarters(
            data, np.ones(shape, bool), np.array([0.5]), np.array([0.5]),
            np.array([sigma**2]), np.array([True]),
        )  # fmt: skip
        amplitudes += [q.amplitude for q in out[0]]
        spreads += [q.spread for q in out[0]]
    # noise alone: the squared amplitude's mean is the scatter squared, and about half of
    # that is left once the scatter squared is taken out
    assert np.mean(np.square(amplitudes)) < 0.75 * np.mean(np.square(spreads))
