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
from noise_analyzer.spectrumimage import legend_lines, render_spectrum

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
    assert p.scope == "whole picture" and p.even_over_the_picture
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
    assert p.even_over_the_picture
    assert [q.holds for q in p.quarters] == [True] * 4
    assert [q.name for q in p.quarters] == ["top left", "top right", "bottom left", "bottom right"]
    assert all(q.amplitude == pytest.approx(2.0, abs=4 * q.spread + 0.05) for q in p.quarters)
    assert "all four quarters" in p.why and "along the horizontal axis" in p.why


def test_a_wave_missing_from_one_quarter_is_not_even_and_names_the_quarter():
    shape = (512, 512)
    yy, xx = grid(shape)
    missing = (yy >= 256) & (xx >= 256)
    luma = noise(shape, 22, 3.0) + np.where(missing, 0.0, wave(shape, 8.0, 0.0, 3.0))
    found = waves_of(luma)
    p = found.patterns[0]
    assert not p.even_over_the_picture
    assert [q.holds for q in p.quarters] == [True, True, True, False]
    assert "bottom right" in p.why and "amplitude" in p.why


def test_an_even_wave_says_what_else_runs_evenly_and_an_uneven_one_does_not():
    shape = (512, 512)
    yy = grid(shape)[0]
    even = waves_of(noise(shape, 23, 3.0) + wave(shape, 8.0, 0.0, 3.0)).patterns[0]
    assert even.even_over_the_picture
    assert "runs evenly over the whole picture" in even.why
    assert "tiles, rows of text and fabric seen square on" in even.why
    half = np.where(yy >= 256, wave(shape, 8.0, 0.0, 3.0), 0.0)
    uneven = waves_of(noise(shape, 24, 3.0) + half).patterns[0]
    assert not uneven.even_over_the_picture
    assert "runs evenly" not in uneven.why


def test_the_line_and_the_block_use_the_even_label_and_not_the_old_one():
    shape = (512, 512)
    yy = grid(shape)[0]
    luma = noise(shape, 25, 3.0) + np.where(yy >= 256, wave(shape, 8.0, 0.0, 3.0), 0.0)
    image = working(luma)
    waves = analyze_waves(image)
    line = periodic_line(waves, periodic_reading(waves, image), image)
    assert ", not even over the picture" in line
    block = periodic_block(waves, image)
    assert block["patterns"][0]["even_over_the_picture"] is False
    assert "may_be_scene" not in block["patterns"][0]
    assert "even_over_the_picture" in block["note"]


def test_a_wave_whose_phase_flips_halfway_across_the_picture_is_not_even_over_the_picture():
    shape = (512, 512)
    xx = grid(shape)[1]
    flip = np.where(xx < 256, 0.0, np.pi)
    luma = noise(shape, 23, 5.0) + 2 * np.cos(2 * np.pi * xx / 8.0 + flip)
    p = waves_of(luma).patterns[0]
    assert not p.even_over_the_picture
    assert not any(q.holds for q in p.quarters)


def test_a_wave_in_the_bottom_half_only_is_not_even_with_the_amplitudes_of_the_quarters():
    shape = (512, 512)
    yy = grid(shape)[0]
    luma = noise(shape, 24, 5.0) + np.where(yy >= 256, wave(shape, 8.0, 0.0, 2.0), 0.0)
    p = waves_of(luma).patterns[0]
    assert not p.even_over_the_picture
    assert "amplitudes in the four quarters" in p.why


def test_a_quarter_with_fewer_than_three_cycles_cannot_show_that_the_wave_runs_across_the_frame():
    missing = tuple(
        periodic_module.Quarter(name, None, None, None, False, "fewer than 3 cycles")
        for name in periodic_module.QUARTER_NAMES
    )
    even, why = periodic_module._verdict(missing, None)
    assert not even and "fewer than 3 cycles" in why


def test_the_slowest_wave_allowed_still_has_three_cycles_in_a_quarter_and_can_hold():
    shape = (512, 512)
    found = waves_of(noise(shape, 25, 3.0) + wave(shape, 512 / 6.3, 0.0, 3.0))
    p = found.patterns[0]
    assert p.period == pytest.approx(512 / 6.3, rel=0.01)
    assert p.even_over_the_picture


def test_a_wave_slower_than_six_cycles_across_the_picture_is_left_to_the_scene():
    shape = (512, 512)
    assert waves_of(noise(shape, 26, 3.0) + wave(shape, 170.0, 0.0, 6.0)).count == 0


# --- patterns of part of the frame ---


def test_a_wave_in_a_patch_of_the_picture_is_found_in_the_tiles_and_is_not_even_over_the_picture():
    shape = (512, 512)
    yy, xx = grid(shape)
    luma = noise(shape, 27, 5.0) + np.where(
        (yy < 128) & (xx < 128), wave(shape, 8.0, 0.0, 3.0), 0.0
    )
    found = waves_of(luma)
    assert found.count == 1
    p = found.patterns[0]
    assert p.scope == periodic_module.PART == "part of the picture" and not p.even_over_the_picture
    assert p.tiles * 2 <= found.tiles_total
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
    assert p.scope == "part of the picture" and not p.even_over_the_picture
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


def first_pass_of(luma):
    """The search of the picture as it is, without the second one (test_quiet.py has that one)."""
    return find_waves(luma, np.zeros(luma.shape, bool), 255.0, quiet=False)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def test_the_reading_is_the_count_and_passes_its_checks_on_white_noise_with_a_wave():
    image, result = reading_of(noise((512, 512), 30, 3.0) + wave((512, 512), 8.0, 20.0, 1.0))
    assert result.name == "periodic_peaks" and result.value == 1.0 and result.unit == "patterns"
    assert result.spread == pytest.approx(math.sqrt(FALSE_RATE))
    assert result.checks_passed
    assert result.version == READINGS["periodic_peaks"].version == 3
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
    assert p["scope"] == "whole picture" and p["even_over_the_picture"] is True and p["why"]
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


def test_four_k_costs_at_most_three_seconds():
    luma = noise((2160, 3840), 43, 3.0) + wave((2160, 3840), 12.0, 30.0, 1.0)
    start = time.perf_counter()
    found = waves_of(luma, keep_spectrum=True)
    took = time.perf_counter() - start
    assert found.count == 1 and found.patterns[0].period == pytest.approx(12.0, rel=0.002)
    # 1.1 s for the first search and about 1 s more for the second (the brief allows 1 s more)
    assert took < 3.0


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
    assert "1 found" in lines[0] and "period 7.99" in lines[0]
    assert ", even over the picture" in lines[0] and "not even" not in lines[0]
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
    assert "may be wrong" in line and "(bins_follow_the_noise_law)" in line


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
    # the wave of the whole frame is the stronger of the two (the other is in half of it)
    assert [round(p.period) for p in found.patterns] == [8, 5]
    assert [p.even_over_the_picture for p in found.patterns] == [True, False]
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
    assert not p.even_over_the_picture
    failed = [q for q in p.quarters if not q.holds]
    # One quarter is blamed, for its phase and not its amplitude. It is not always the shifted
    # one: the shifted quarter pulls the frequency the whole picture found by about a tenth of a
    # bin, which tilts the four quarters' phases by about 0.3 rad, and here the tilt carries the
    # top left quarter furthest from the middle phase. (A doubt for the report.)
    assert len(failed) == 1 and "phase differs" in failed[0].note
    assert all("amplitude" not in q.note.split("differs")[0] for q in failed)


def test_the_first_bar_is_the_exact_one_for_the_smallest_block_and_the_bins_tested():
    found = waves_of(noise((256, 256), 51, 3.0))
    m = (found.block_bins + 1) // 2
    # the first search has what the second one leaves of the whole picture's share
    wanted = bar_over_median(found.block_bins, m, PLAIN_RATE / found.bins)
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
            # the two powers come from the sums of two transforms and differ in the last digit
            # on some platforms
            assert a == pytest.approx(b, rel=1e-9)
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
    assert found.count == 1 and found.patterns[0].even_over_the_picture is None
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
    assert [p.even_over_the_picture for p in found.patterns] == [True]
    body, zoom = spectrum_body(render_spectrum(found, "t.png"), shape)
    orange, blue = spectrum_colours(body)
    assert blue.sum() == 0
    middle = body.shape[1] // 2
    assert orange[:, middle:].sum() > 20 and orange[:, :middle].sum() > 20
    # the ring on the unnumbered side: round leaves the corners of its box empty
    ys, xs = np.nonzero(orange[:, :middle])
    assert not orange[ys.min() : ys.min() + 2, xs.min() : xs.min() + 2].all()
    assert not orange[ys.max() - 1 : ys.max() + 1, xs.max() - 1 : xs.max() + 1].all()


def test_a_wave_not_even_over_the_picture_is_ringed_square_and_blue():
    shape = (256, 256)
    yy = grid(shape)[0]
    luma = noise(shape, 65, 4.0) + np.where(yy >= 128, wave(shape, 5.0, 90.0, 3.0), 0.0)
    found = find_waves(luma, np.zeros(shape, bool), 255.0)
    assert [p.even_over_the_picture for p in found.patterns] == [False]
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
    # The bare amplitude of noise has a mean square of 2 scatters squared (3 with the search for
    # the quarter's own frequency). With 2 scatters squared taken off and the floor at 0, a fixed
    # frequency leaves 2 / e = 0.74 of a scatter squared; the search for the quarter's own
    # frequency raises that, to about 1.3 over this sample. The upper limit is the 2 of the bare
    # amplitude (the correction does something), the lower is under half of 0.74 (it does not
    # take everything off).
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
        scene += not patterns[0].even_over_the_picture
    # "Mostly not called scene" is at most half of the 20. The quarter's own scatter is allowed
    # for and 4 were called scene; at that rate (0.2) more than 10 of 20 has a chance of 0.0006.
    assert scene <= 10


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
    assert p.even_over_the_picture
    assert all(q.holds for q in p.quarters)
    assert p.amplitude_spread < 0.02


@pytest.mark.parametrize("shape", [(1024, 1024), (512, 640), (1023, 1021)])
def test_lines_on_every_second_column_or_row_read_their_amplitude_and_hold(shape):
    for fx, fy, axis in ((0.5, 0.0, "x"), (0.0, 0.5, "y")):
        luma = noise(shape, 91, 4.0, 120.0) + cosine(shape, fx, fy, 2.0)
        p = only_pattern(waves_of(luma))
        assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.03)
        assert p.period == pytest.approx(2.0, rel=1e-3)
        assert p.along_axis == axis and p.even_over_the_picture
        assert all(q.holds for q in p.quarters)


@pytest.mark.parametrize("shape", [(1024, 1024), (1023, 1021)])
@pytest.mark.parametrize("period", [2.0, 2.01, 2.1])
def test_a_wave_close_to_half_a_cycle_per_pixel_reads_its_period_and_amplitude(shape, period):
    luma = noise(shape, 92, 4.0, 120.0) + cosine(shape, 1 / period, 0.0, 2.0)
    p = only_pattern(waves_of(luma))
    assert p.period == pytest.approx(period, rel=1e-3)
    assert p.amplitude == pytest.approx(2.0, abs=4 * p.amplitude_spread + 0.06)
    assert p.even_over_the_picture and all(q.holds for q in p.quarters)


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
    assert (
        p.even_over_the_picture is None
        and "mirror image" in p.why
        and "cannot show it running" in p.why
    )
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
        assert p.even_over_the_picture, (fx, fy)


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
    # Noise alone: one real part, so the squared amplitude is the scatter squared times a chi
    # squared with 1 degree of freedom. With the scatter squared taken off and the floor at 0,
    # E(chi2 - 1)+ = P(chi2(3) > 1) - P(chi2(1) > 1) = 0.801 - 0.317 = 0.48 of it is left, and
    # the mean over 240 quarters scatters by about 0.06; 0.75 is 4.5 of those over.
    assert np.mean(np.square(amplitudes)) < 0.75 * np.mean(np.square(spreads))


# --- soft edges, the foot of a streak, waves near the slow limit, crowded waves --------------


def blurred(x, sigma):
    """`x` blurred by a Gaussian of `sigma` pixels, through the Fourier transform."""
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    gain = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    return np.fft.irfft2(np.fft.rfft2(x) * gain, x.shape)


def soft_triangles(shape, seed, blur):
    """Four flat triangles (drawn four times larger and averaged down) blurred by `blur` pixels,
    with noise of 1 level: soft edges, which leave a streak that falls steeply with the
    distance from the centre of the spectrum, and noise that lifts it at the far end."""
    from PIL import ImageDraw

    height, width = shape
    rg = np.random.default_rng(seed)
    big = Image.new("L", (width * SUPERSAMPLE, height * SUPERSAMPLE), 60)
    draw = ImageDraw.Draw(big)
    for _ in range(4):
        corners = [
            (
                rg.uniform(0.05, 0.95) * width * SUPERSAMPLE,
                rg.uniform(0.05, 0.95) * height * SUPERSAMPLE,
            )
            for _ in range(3)
        ]
        draw.polygon(corners, fill=int(rg.integers(100, 240)))
    flat = np.asarray(big.resize((width, height), Image.Resampling.BOX), dtype=float)
    scene = blurred(flat, blur) if blur else flat
    return scene + np.random.default_rng(777000 + seed).standard_normal(shape)


@pytest.mark.parametrize("blur", [1.0, 1.5, 2.0, 4.0])
def test_soft_edges_with_noise_give_no_pattern_in_more_pictures_than_the_planned_rate_allows(blur):
    count = 40
    bad = false_pictures(lambda i: soft_triangles((384, 512), 100 + i, blur), count)
    # 0.01 per picture is the ceiling; with the bins under 6 from the centre left out of the
    # search for a peak the soft edge's foot was taken for one in 4 pictures or more
    assert bad <= FALSE_RATE * count + 3 * math.sqrt(FALSE_RATE * count)


# Pictures that still gave a pattern when the foot of the streak was kept out but the lobes of
# the streak (nulls between them, so that the median of the bins on the line is low) were not.
@pytest.mark.parametrize(
    "blur, seed",
    [
        (1.5, 125),
        (1.5, 150),
        (1.5, 211),
        (1.5, 236),
        (1.5, 274),
        (2.0, 211),
        (2.0, 465),
    ],
)
def test_a_soft_edge_cut_by_a_tile_leaves_lobes_that_are_not_a_pattern(blur, seed):
    assert waves_of(soft_triangles((384, 512), seed, blur)).count == 0


@pytest.mark.parametrize("sigma", [2.0, 4.0])
def test_blurred_noise_gives_no_pattern_beyond_the_planned_rate(sigma):
    count = 100

    def make(i):
        x = np.random.default_rng(i).standard_normal((256, 256))
        x = blurred(x, sigma)
        return 128 + 10 * (x - x.mean()) / x.std()

    bad = false_pictures(make, count)
    assert bad <= FALSE_RATE * count + 3 * math.sqrt(FALSE_RATE * count)


def test_a_candidate_is_not_a_peak_when_a_stronger_bin_lies_beside_it_under_the_first_radius():
    power = np.zeros((40, 40))
    power[0, 5] = 10.0  # inside MIN_RADIUS, so never a candidate
    power[0, 7] = 5.0  # a candidate at the foot of it
    power[12, 12] = 5.0  # a candidate with nothing stronger near it
    v, u = np.array([0, 12]), np.array([7, 12])
    got = periodic_module._above_neighbours(power, v, u, power[v, u], 40, 40)
    assert got.tolist() == [False, True]


def test_the_line_test_gives_the_highest_neighbour_and_the_second_highest_not_beside_it():
    power = np.ones((64, 64))
    # candidate at (v=24, u=0); the line to the centre has neighbours at v = 21, 18, 15, 12 (and
    # 27, 30, 33, 36 on the other side). 21 is the highest; 18 is beside it (a step away), so the
    # second highest of the others is 12 (3.0), then 30 (2.0)
    power[21, 0], power[18, 0], power[12, 0], power[30, 0] = 50.0, 7.0, 3.0, 2.0
    ref, high, apart, n = periodic_module._line_test(
        power, np.array([24]), np.array([0]), 64, 64, (0, 0)
    )
    assert high[0] == 50.0 and apart[0] == 2.0 and n[0] >= 4
    assert (
        ref[0]
        == np.sort([power[v, 0] for v in (21, 18, 15, 12, 27, 30, 33, 36)][: int(n[0])])[
            (int(n[0]) + 1) // 2 - 1
        ]
    )


@pytest.mark.parametrize("bins", [5.8, 6.0, 6.3, 6.7, 7.2, 8.0])
def test_a_wave_just_over_the_slow_limit_reads_its_own_period_and_amplitude(bins):
    shape = (240, 683)
    period = 683 / bins
    found = waves_of(noise(shape, 3, 3.0) + wave(shape, period, 0.0, 3.0))
    assert found.count == 1
    p = found.patterns[0]
    assert p.period == pytest.approx(period, rel=0.004)
    assert abs(p.amplitude - 3.0) <= 4 * p.amplitude_spread + 0.03


@pytest.mark.parametrize("bins", [4.6, 5.0, 5.4])
def test_a_wave_just_under_the_slow_limit_is_not_read_as_another_period(bins):
    shape = (240, 683)
    found = waves_of(noise(shape, 3, 3.0) + wave(shape, 683 / bins, 0.0, 3.0))
    # it is left to the scene, as the blind spots say, and not given a wrong period
    assert found.count == 0


def test_the_blind_spot_for_slow_waves_names_the_longest_period_for_the_picture_and_a_tile():
    text = next(s for s in periodic_module.BLIND_SPOTS if "slower than 6 cycles" in s)
    assert "a sixth of the width" in text and "10.7" in text


def test_a_pattern_in_most_of_the_tiles_but_not_one_wave_of_the_picture_says_so_and_not_part():
    # stripes whose period goes from 6 to 9 over the whole height: a smear in the picture's
    # spectrum, and a pattern in most tiles
    shape = (512, 512)
    yy = grid(shape)[0]
    phase = np.cumsum(2 * np.pi / np.interp(yy, [0, 511], [6, 9]), axis=0)
    found = waves_of(noise(shape, 28, 5.0) + 2.5 * np.cos(phase))
    assert found.whole_count == 0 and found.count == 1
    p = found.patterns[0]
    assert p.tiles * 2 > found.tiles_total
    assert p.scope == periodic_module.MANY and not p.even_over_the_picture
    assert "not confirmed as one wave of the whole picture" in p.why
    assert "covers part of the frame" not in p.why
    assert "the whole picture's test left a candidate there out as" in p.why


def test_a_tile_pattern_is_compared_with_every_wave_that_passed_and_not_only_the_listed():
    # 50 waves of 3 and 10 of 2.4 over noise: the ten unlisted ones are as plain in the tiles as
    # the listed, and are not patterns of part of the picture for not being listed
    shape = (512, 512)
    rg = np.random.default_rng(40)
    luma = noise(shape, 41, 1.0)
    used = []
    while len(used) < MAX_LISTED + 10:
        u, v = int(rg.integers(70, 200)), int(rg.integers(-200, 200))
        if all(abs(u - a) > 6 or abs(v - b) > 6 for a, b in used):
            used.append((u, v))
    yy, xx = grid(shape)
    for i, (u, v) in enumerate(used):
        luma = luma + (3.0 if i < MAX_LISTED else 2.4) * np.cos(
            2 * np.pi * (u * xx + v * yy) / 512.0 + 0.4
        )
    found = waves_of(luma)
    assert found.whole_count > MAX_LISTED
    assert found.passed_at is not None and len(found.passed_at) == found.whole_count
    assert found.count == found.whole_count


@pytest.mark.parametrize(
    "gap, crowded",
    # 4.8 and 5.2 bins apart are the same 5 bins apart when each wave is put at its bin
    [(3.0, True), (4.0, True), (4.5, True), (4.8, True), (5.2, False), (5.5, False), (8.0, False)],
)
def test_two_waves_nearer_than_five_bins_are_both_listed_and_their_quarters_say_why_not(
    gap, crowded
):
    shape = (512, 512)
    luma = (
        noise(shape, 2, 3.0)
        + wave(shape, 512 / 50, 0.0, 3.0)
        + wave(shape, 512 / (50 + gap), 0.0, 3.0, 1.0)
    )
    found = waves_of(luma)
    assert found.count == 2
    for p in found.patterns:
        if crowded:
            assert all(q.amplitude is None for q in p.quarters)
            assert p.even_over_the_picture is None
            assert "another pattern lies within 5 bins" in p.why
        else:
            assert all(q.amplitude is not None and q.holds for q in p.quarters)
            assert p.even_over_the_picture


def test_crowding_counts_a_waves_mirror_image_and_leaves_a_lone_wave_alone():
    # (20, 1) and (-19, 1) bins: the second's mirror image (19, -1) is 2.2 bins from the first
    fx, fy = np.array([1, 1, 100]) / 256, np.array([20, -19, 60]) / 256
    assert periodic_module._crowded(fx, fy, 256, 256).tolist() == [True, True, False]
    # (-26, 1) has its mirror image 6.3 bins away; 4.9 bins is crowded and 5.1 is not
    far = periodic_module._crowded(np.array([1, 1]) / 256, np.array([20, -26]) / 256, 256, 256)
    assert far.tolist() == [False, False]
    along = np.array([40.0, 44.9]) / 256, np.zeros(2)
    assert periodic_module._crowded(*along, 256, 256).tolist() == [True, True]
    along = np.array([40.0, 45.1]) / 256, np.zeros(2)
    assert periodic_module._crowded(*along, 256, 256).tolist() == [False, False]


@pytest.mark.parametrize("shape", [(256, 256), (255, 257), (300, 301)])
@pytest.mark.parametrize("kind", ["x", "y", "diagonal"])
def test_waves_up_to_four_bins_below_half_a_cycle_per_pixel_read_their_amplitude_and_period(
    shape, kind
):
    rows, cols = shape
    yy, xx = grid(shape)
    # 0.7 to 0.9 bins below are where a search that starts at the bin and reaches half a bin
    # either way climbs the wrong side of the mirror valley (13 of 360 pictures of the sweep)
    for bins in (0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 4.0):
        for seed, phase in ((1, 0.3), (7, 3.3), (8, 5.1), (9, 2.2)):
            fx = (cols / 2 - bins) / cols if kind in ("x", "diagonal") else 0.0
            fy = (rows / 2 - bins) / rows if kind in ("y", "diagonal") else 0.0
            luma = noise(shape, seed, 3.0) + 3 * np.cos(2 * np.pi * (fx * xx + fy * yy) + phase)
            found = waves_of(luma)
            assert found.count == 1, (bins, seed)
            p = found.patterns[0]
            assert abs(p.amplitude - 3.0) <= 4 * p.amplitude_spread + 0.03, (bins, seed)
            assert p.period == pytest.approx(1 / math.hypot(fx, fy), rel=0.002), (bins, seed)


def test_the_second_bar_is_shared_over_a_ninth_of_the_candidates_which_stand_three_bins_apart():
    # candidates three bins apart each way are as many as nine bins of the spectrum, so the
    # chance of a false pass is shared over a ninth of them, and over the local maxima when
    # those are more (the second picture); a wave and the blurred noise of 4 have many
    # candidates and few maxima
    pictures = [
        noise((256, 256), 5, 3.0)
        + wave((256, 256), 256 / 20, 0.0, 2.5)
        + wave((256, 256), 256 / 9.5, 0.4, 2.0),
        blurred(noise((384, 320), 9, 3.0), 2),
        blurred(noise((384, 320), 9, 3.0), 4),
    ]
    ninth_wins = []
    for luma in pictures:
        found = waves_of(luma)
        shared = max(found.merged, -(-found.candidates // 9), 1)
        ninth_wins.append(-(-found.candidates // 9) > found.merged)
        expected = periodic_module.bar_over_median(8, 4, PLAIN_RATE / shared)
        assert found.bar_second == pytest.approx(expected, rel=1e-6)
    assert ninth_wins == [True, False, True]


def test_what_the_whole_pictures_tests_made_of_a_candidate_at_a_tile_pattern_is_said_by_its_kind():
    from types import SimpleNamespace

    whole = replace(
        periodic_module._empty(256, 256, "x"),
        rejected_at=np.array([[0.10, 0.20], [0.30, 0.10]]),
        rejected_streak=np.array([True, False]),
    )

    def said(fx, fy):
        return periodic_module._left_out(SimpleNamespace(fx=fx, fy=fy), whole, 64)

    assert said(0.10, 0.20) == "a streak of a straight edge or the scene's own structure"
    assert said(0.30, 0.10) == "broader than one wave"
    assert said(0.45, 0.45) is None
    # a mirror image of the candidate is the same frequency
    assert said(-0.10, -0.20) == "a streak of a straight edge or the scene's own structure"
    assert (
        periodic_module._left_out(
            SimpleNamespace(fx=0.1, fy=0.2), periodic_module._empty(8, 8, "x"), 64
        )
        is None
    )


def test_a_candidate_left_out_for_lying_on_a_line_is_a_streak_and_one_left_out_for_its_ring_not():
    # straight edges: every candidate the tests leave out lies on a line of strong bins
    streaks = [waves_of(edge_scene("lines", (256, 256), seed)) for seed in range(3)]
    assert all(f.rejected_at.shape[0] > 10 and f.rejected_streak.all() for f in streaks)
    # narrow bands of noise: some humps are left out for the bins round them though no line of
    # strong bins runs through them
    banded = [waves_of(banded_noise((256, 256), s, (0.2, 0.1), 0.01, 8.0)) for s in range(12)]
    left = sum(f.rejected_at.shape[0] for f in banded)
    streak = sum(int(f.rejected_streak.sum()) for f in banded)
    assert left - streak >= 3 and streak < left


# --- the line test against the trend of the line ------------------------------------------------


def test_the_geometric_mean_of_two_exponentials_has_the_moments_the_gamma_function_gives():
    g, under, over, density = periodic_module._mean_of_two()
    # E[(E1 E2)^(k/2)] = Gamma(1 + k/2)^2 for independent exponentials: pi/4, 1, 9 pi/16, 4
    assert np.trapezoid(density, g) == pytest.approx(1.0, abs=1e-4)
    for k in (1, 2, 3):
        assert np.trapezoid(g**k * density, g) == pytest.approx(
            math.gamma(1 + k / 2) ** 2, rel=1e-3
        )
    assert np.allclose(under + over, 1.0, atol=1e-9)


def test_the_tail_of_one_geometric_mean_follows_its_moments_for_a_small_bar():
    # E exp(-c G) = 1 - c E G + c^2 E G^2 / 2 - c^3 E G^3 / 6 + ..., with E G = pi / 4, E G^2 = 1
    # and E G^3 = 9 pi / 16; the next term is c^4 E G^4 / 24 = c^4 x 4 / 24
    c = 0.01
    series = 1 - c * math.pi / 4 + c**2 / 2 - c**3 * 9 * math.pi / 16 / 6
    assert periodic_module.tail_of_pair_median(1, 1, c) == pytest.approx(series, abs=1e-8)


@pytest.mark.parametrize("n,m,c", [(3, 2, 4.0), (4, 2, 4.0), (4, 4, 4.0), (2, 1, 1.0)])
def test_the_tail_of_a_median_of_pairs_matches_a_simulation_of_exponentials(n, m, c):
    draws = 400_000
    rg = np.random.default_rng(7)
    means = np.sqrt(rg.exponential(size=(draws, n)) * rg.exponential(size=(draws, n)))
    median = np.sort(means, axis=1)[:, m - 1]
    seen = float(np.mean(rg.exponential(size=draws) > c * median))
    wanted = periodic_module.tail_of_pair_median(n, m, c)
    assert seen == pytest.approx(wanted, abs=4 * math.sqrt(wanted * (1 - wanted) / draws))


@pytest.mark.parametrize("n,m", [(3, 2), (4, 2), (4, 4), (3, 3)])
def test_the_bar_over_a_median_of_pairs_gives_back_the_chance_asked_for(n, m):
    for chance in (1e-2, 1e-5, 1e-8):
        bar = periodic_module.bar_over_pair_median(n, m, chance)
        assert periodic_module.tail_of_pair_median(n, m, bar) == pytest.approx(chance, rel=1e-4)


def power_with(rows, cols, at, value=1.0):
    """A flat spectrum of 1 with `value` at the (v, u) bins of `at`."""
    power = np.full((rows, cols // 2 + 1), 1.0)
    for (v, u), x in at.items():
        power[v % rows, u] = x
    return power


def test_the_pairs_of_a_power_law_give_the_trend_at_the_candidate_just_above_it():
    rows = cols = 512
    u0, p = 30, 3.0
    power = np.full((rows, cols // 2 + 1), 1.0)
    power[0, 1:] = np.arange(1, cols // 2 + 1) ** -p
    v, u = np.array([0]), np.array([u0])
    ref, high, apart, n = periodic_module._pair_test(power, v, u, rows, cols, (0, 0))
    # the four pairs (u0 -+ 3d): the geometric means are (u0^2 - 9 d^2)^(-p / 2), rising with d;
    # the median of four is the second smallest, d = 2; the highest is d = 4, and of those not
    # next to it (d = 1 and 2) the second highest is d = 1
    mean = lambda d: (u0**2 - 9 * d**2) ** (-p / 2)  # noqa: E731
    assert int(n[0]) == 4
    assert ref[0] == pytest.approx(mean(2), rel=1e-12)
    assert high[0] == pytest.approx(mean(4), rel=1e-12) and apart[0] == pytest.approx(mean(1))
    trend = u0**-p
    assert trend < ref[0] < 1.1 * trend
    # the median of the bins themselves (the 4th smallest of 8) is the bin 3 further out, under it
    raw, _, _, m = periodic_module._line_test(power, v, u, rows, cols, (0, 0))
    assert int(m[0]) == 8 and raw[0] == pytest.approx((u0 + 3) ** -p, rel=1e-12)
    assert raw[0] < trend


def test_a_pair_needs_both_its_bins():
    rows = cols = 512
    power = np.full((rows, cols // 2 + 1), 1.0)
    # at u = 14 the bins 12, 9 and 6 steps in are 11, 8, 5 and 2, and 2 is within 3 of the centre
    ref, high, apart, n = periodic_module._pair_test(
        power, np.array([0]), np.array([14]), rows, cols, (0, 0)
    )
    assert int(n[0]) == 3 and ref[0] == 1.0 and high[0] == 1.0


def trend_case(rows, cols, u0, outer, peak_over_pairs, inner=1e4, trend=True):
    """A candidate at (0, u0) whose neighbours towards the centre are `inner` (a value or the 4
    of k = 1 .. 4) and away from it `outer` (the 4 of k = -1 .. -4), on a floor of 1. Returns the
    verdict of the line test for a peak of `peak_over_pairs` times the geometric mean of the
    first pair, that peak, and the reference."""
    inner = list(inner) if np.ndim(inner) else [inner] * 4
    power = np.full((rows, cols // 2 + 1), 1.0)
    for k in range(1, 5):
        power[0, u0 - 3 * k] = inner[k - 1] if u0 - 3 * k >= 3 else 1.0
        power[0, u0 + 3 * k] = outer[k - 1]
    peak = peak_over_pairs * math.sqrt(inner[0] * outer[0])
    ok, ref = periodic_module._line_verdict(
        power, np.array([0]), np.array([u0]), np.array([peak]), np.array([1.0]),
        rows, cols, (0, 0), 7.58e-5, trend,
    )  # fmt: skip
    return bool(ok[0]), peak, ref[0]


def test_a_wide_peak_over_the_trend_of_its_line_stands_out_when_the_bins_nearer_in_do_not_let_it():
    # u = 14: the neighbours 11, 8 and 5 are 1e4, and 2 is left out: 3 pairs, whose means are
    # sqrt(1e4 x 1) = 100; the 4 bins out are 1, 1, 1 and 1e4, so that the median of the 7 bins
    # is 1e4 and no peak under about 52 x 1e4 stands over it
    chance = 7.58e-5
    bar = periodic_module.bar_over_pair_median(3, 2, chance * periodic_module.PAIR_SHARE)
    bar_high = periodic_module.bar_over_pair_median(3, 3, chance * periodic_module.PAIR_SHARE)
    over = max(bar, bar_high) * 1.2
    ok, peak, _ = trend_case(512, 512, 14, [1.0, 1.0, 1.0, 1e4], over)
    assert ok and peak < 52 * 1e4
    under = min(bar, bar_high) * 0.8
    assert not trend_case(512, 512, 14, [1.0, 1.0, 1.0, 1e4], under)[0]


CHANCE = 7.58e-5
# what the first search has of the whole picture's share when the second search is made
PLAIN_RATE = FALSE_RATE * periodic_module.WHOLE_SHARE * (1 - periodic_module.QUIET_SHARE)
ONE_OVER = [1.0, 1.0, 1.0, 1e4]


def test_a_peak_over_the_full_chance_bar_but_under_the_bar_of_the_pairs_does_not_stand_out():
    share = periodic_module.PAIR_SHARE
    bar = periodic_module.bar_over_pair_median(3, 2, CHANCE * share)
    full = periodic_module.bar_over_pair_median(3, 2, CHANCE)
    under = 0.7 * bar
    # the pairs are allowed a share of the chance, so their bar is higher than at the full chance
    assert 0 < share < 1 and full < under < bar
    assert not trend_case(512, 512, 14, ONE_OVER, under)[0]


def test_the_trend_of_the_line_is_used_only_when_asked_and_at_periods_of_8_pixels_or_more():
    over = 1.2 * periodic_module.bar_over_pair_median(3, 2, CHANCE * periodic_module.PAIR_SHARE)
    assert trend_case(512, 512, 14, ONE_OVER, over)[0]
    # the tiles ask for none of it
    assert not trend_case(512, 512, 14, ONE_OVER, over, trend=False)[0]
    # the same bins in a picture 64 across are at a period of 64 / 14 = 4.6 pixels
    assert not trend_case(64, 64, 14, ONE_OVER, over)[0]


def test_two_pairs_are_not_enough_for_the_trend_of_the_line():
    # u = 11: the neighbours 8 and 5 are in, 2 and -1 are left out, so 2 pairs, each sqrt(1e4 x 1);
    # the bins out are 1, 1, 1e4, 1e4, so that the median of the 6 bins is 1e4. Two pairs have a
    # bar of 2,700, which a peak of 1.2 times that stands over, and the bar for the median of the
    # bins is 112 x 1e4, which it does not
    bar2 = periodic_module.bar_over_pair_median(2, 1, CHANCE * periodic_module.PAIR_SHARE)
    ok, peak, _ = trend_case(512, 512, 11, [1.0, 1.0, 1e4, 1e4], 1.2 * bar2)
    assert bar2 > 1000 and peak < 112 * 1e4 and not ok


def big_triangles(seed, size=512):
    """Six flat triangles of a picture `size` across, drawn four times larger and averaged down:
    hard edges, which leave streaks that are far over a wave of 16 levels near the centre."""
    from PIL import ImageDraw

    rg = np.random.default_rng(seed)
    big = Image.new("L", (size * SUPERSAMPLE, size * SUPERSAMPLE), 60)
    draw = ImageDraw.Draw(big)
    for _ in range(6):
        corners = [
            (rg.uniform(0, 1) * size * SUPERSAMPLE, rg.uniform(0, 1) * size * SUPERSAMPLE)
            for _ in range(3)
        ]
        draw.polygon(corners, fill=int(rg.integers(100, 240)))
    return np.asarray(big.resize((size, size), Image.Resampling.BOX), dtype=float)


WIDE = (37.1, 0.6)


def wide_wave_picture(seed, amplitude=16.0):
    """Hard edges, noise of 2 levels and a wave of 37.1 pixels at 0.6 radian."""
    period, angle = WIDE
    size = 512
    yy, xx = grid((size, size))
    fx, fy = math.cos(angle) / period, math.sin(angle) / period
    pixels = big_triangles(seed) + amplitude * np.cos(2 * np.pi * (fx * xx + fy * yy) + 0.7)
    pixels += np.random.default_rng(900 + seed).standard_normal((size, size)) * 2.0
    return np.rint(pixels), (fx, fy)


def has_wave(found, fx, fy, size=512):
    return any(
        math.hypot(p.fx - e * fx, p.fy - e * fy) * size < 1.5
        for p in found.patterns
        for e in (1, -1)
    )


# Seeds on which a wave of 37.1 pixels, 16 levels, 14 bins from the centre was turned away as the
# streak of an edge before the line test took the trend of the line, and was one of 4 in 14.
@pytest.mark.parametrize("seed", [2, 3, 6, 13])
def test_a_wide_wave_over_hard_edges_is_found_though_the_bins_nearer_in_are_far_over_it(seed):
    luma, (fx, fy) = wide_wave_picture(seed)
    found = waves_of(luma)
    assert has_wave(found, fx, fy) and found.count == 1
    plain = periodic_module._find_whole(
        luma, np.zeros(luma.shape, bool), 255.0, False,
        FALSE_RATE * periodic_module.WHOLE_SHARE, trend=False,
    )  # fmt: skip
    assert not has_wave(plain, fx, fy)


def sharp_lines(seed, shape=(256, 256)):
    """Three straight lines 2 to 5 pixels wide at random angles (drawn four times larger and
    averaged down) with noise of 0.6 level."""
    from PIL import ImageDraw

    height, width = shape
    rg = np.random.default_rng(seed)
    big = Image.new("L", (width * SUPERSAMPLE, height * SUPERSAMPLE), 60)
    draw = ImageDraw.Draw(big)
    for _ in range(3):
        angle = rg.uniform(0, 2 * np.pi)
        rg.uniform()
        cx, cy = rg.uniform(0.2, 0.8) * width, rg.uniform(0.2, 0.8) * height
        length = max(height, width)
        draw.line(
            [
                (
                    (cx - length * math.cos(angle)) * SUPERSAMPLE,
                    (cy - length * math.sin(angle)) * SUPERSAMPLE,
                ),
                (
                    (cx + length * math.cos(angle)) * SUPERSAMPLE,
                    (cy + length * math.sin(angle)) * SUPERSAMPLE,
                ),
            ],
            fill=int(rg.integers(100, 250)),
            width=int(rg.integers(2, 6)) * SUPERSAMPLE,
        )
    flat = np.asarray(big.resize((width, height), Image.Resampling.BOX), dtype=float)
    return flat + 0.6 * np.random.default_rng(777000 + seed).standard_normal(shape)


# Pictures of sharp lines that gave no pattern before the trend of the line was used, and gave one
# when it was used at every period: near half a cycle per pixel the spectrum is flat and the
# median of the bins is the trend already.
@pytest.mark.parametrize("seed", [75, 90])
def test_the_trend_of_the_line_is_not_used_for_the_short_periods_of_lines_and_edges(seed):
    assert waves_of(sharp_lines(seed)).count == 0


def test_the_tiles_do_not_use_the_trend_of_the_line_and_the_whole_picture_does(monkeypatch):
    seen = []
    real = periodic_module._find_in

    def spy(spec, keep_spectrum=True, false_rate=FALSE_RATE, quarters=True, trend=True, **kw):
        seen.append((quarters, trend))
        return real(spec, keep_spectrum, false_rate, quarters, trend, **kw)

    monkeypatch.setattr(periodic_module, "_find_in", spy)
    waves_of(noise((256, 256), 61, 3.0))
    # the first search, the second one (which uses the trend too) and the 16 tiles
    assert seen[:2] == [(True, True), (False, True)]
    assert len(seen) == 18 and all(s == (False, False) for s in seen[2:])


def test_a_streak_of_the_pairs_asks_for_the_bar_over_the_highest_pair():
    # u = 30: the pair means are 1000, 100, 100, 100 (the bins in 1e6, 1e4, 1e4, 1e4 and out 1);
    # the median of them is 100 and the highest, 1000, has two that are not next to it over 6
    # times the floor, so that a peak must be over the bar of the highest too: 177 x 100 clears
    # the median and 26 x 1000 is more than it has
    share = periodic_module.PAIR_SHARE
    bar = periodic_module.bar_over_pair_median(4, 2, CHANCE * share)
    bar_high = periodic_module.bar_over_pair_median(4, 4, CHANCE * share)
    inner = [1e6, 1e4, 1e4, 1e4]
    outer = [1.0, 1.0, 1.0, 1.0]
    just_over = 1.2 * bar * 100 / math.sqrt(1e6)
    assert bar * 100 < 1.2 * bar * 100 < bar_high * 1000
    assert not trend_case(512, 512, 30, outer, just_over, inner)[0]
    clear = 1.2 * bar_high * 1000 / math.sqrt(1e6)
    ok, peak, ref = trend_case(512, 512, 30, outer, clear, inner)
    # (the bins' own median, 1, stands under the peak, so it is the reference; the highest bin
    # is 1e6, over which no peak here stands, and only the pairs let it pass)
    assert ok and ref == 1.0 and peak < 8 * 1e6


def test_the_reference_of_a_candidate_that_stands_out_on_the_trend_is_the_median_pair():
    over = 1.2 * periodic_module.bar_over_pair_median(3, 2, CHANCE * periodic_module.PAIR_SHARE)
    ok, peak, ref = trend_case(512, 512, 14, ONE_OVER, over)
    assert ok and ref == pytest.approx(100.0)


# --- a strong peak that the line test turned away ----------------------------------------------


def test_a_wave_turned_away_as_a_streak_is_named_by_a_failed_check_with_its_period_and_direction():
    luma, _ = wide_wave_picture(0)
    image = working(luma)
    found = first_pass_of(luma)
    result = periodic_reading(found, image)
    assert result.value == 0.0
    failed = check(result, "no_strong_peak_turned_away")
    assert not failed.passed and failed.value >= 1.0
    # the peak is 37.6 pixels (a bin of the 512 spectrum next to the wave's 37.1) at 36 degrees
    # (0.6 radian is 34.4) and over the floor by thousands
    assert "period 37.6 px at 36.0 degrees" in failed.note
    assert "a real stripe may be among them" in failed.note
    first = found.turned_away[0]
    assert first.period == pytest.approx(37.1, rel=0.02)
    assert first.direction == pytest.approx(math.degrees(0.6), abs=2.0)
    assert first.height > 1000
    assert 1 <= len(found.turned_away) <= periodic_module.MAX_TURNED_AWAY <= found.turned_away_count


def test_the_turned_away_check_passes_when_no_narrow_peak_was_left_out_by_the_line_test():
    image, result = reading_of(noise((512, 512), 30, 3.0) + wave((512, 512), 8.0, 20.0, 1.0))
    passed = check(result, "no_strong_peak_turned_away")
    assert passed.passed and passed.value == 0.0
    assert analyze_waves(image).turned_away == ()


def test_the_block_names_the_peaks_turned_away_and_how_many():
    luma, _ = wide_wave_picture(0)
    image = working(luma)
    found = first_pass_of(luma)
    block = periodic_block(found, image)
    assert block["narrow_peaks_turned_away"] == found.turned_away_count >= 1
    first = block["narrow_peaks_turned_away_strongest"][0]
    assert first["period_pixels"] == pytest.approx(found.turned_away[0].period)
    assert first["height_over_floor"] > 1000


def test_a_peak_that_stands_out_is_not_counted_as_turned_away_nor_one_that_is_not_narrow():
    # the 37.1 px wave of seed 2 is found: nothing narrow was turned away that is the wave
    luma, (fx, fy) = wide_wave_picture(2)
    found = waves_of(luma)
    assert has_wave(found, fx, fy)
    assert all(abs(h.period - 37.6) > 1.0 for h in found.turned_away)


def test_the_peaks_turned_away_are_the_narrow_ones_among_the_humps_left_out_as_streaks():
    # a hump is listed with why it was left out: "as high as the bins along a line ..." for a
    # narrow peak the line test turned away, "broader than one wave ..." for the rest. The
    # strongest hump is the wave and the next ones are broad, stronger than the second peak
    # that was turned away, which is not counted with them
    luma, _ = wide_wave_picture(0)
    found = first_pass_of(luma)
    narrow = [h for h in found.humps if h.reason.startswith("as high as the bins along a line")]
    broad = [h for h in found.humps if h.reason.startswith("broader")]
    assert found.turned_away[0].height == pytest.approx(narrow[0].height)
    assert max(h.height for h in broad) > found.turned_away[1].height
    assert all(h.height < narrow[0].height for h in found.turned_away[1:])
    assert found.turned_away_count >= 3
    note = check(periodic_reading(found, working(luma)), "no_strong_peak_turned_away").note
    assert f"{found.turned_away_count} narrow peaks" in note
    assert "(the strongest 3 are named)" in note


def test_neighbouring_candidates_are_merged_into_the_strongest_by_the_merge_alone(monkeypatch):
    # The other test of a candidate against the whole spectrum's bins (_above_neighbours) is
    # switched off, so that what leaves a wave's side bins out of the list is the merge of the
    # candidates themselves: a wave over the bar makes several candidates, within MERGE bins of
    # each other, and one is left.
    monkeypatch.setattr(
        periodic_module,
        "_above_neighbours",
        lambda power, v, u, strength, rows, cols: np.ones(v.size, bool),
    )
    shape = (256, 256)
    for fx in (40 / 256, 40.4 / 256, 40.5 / 256):
        found = waves_of(noise(shape, 5, 3.0) + cosine(shape, fx, 0.1, 6.0))
        assert found.candidates > 5 and found.merged == 1 and found.count == 1


def test_a_quarter_whose_own_frequency_is_far_from_the_pictures_says_so_and_holds_its_amplitude():
    shape = (256, 256)
    fx0, fy0 = 20 / 256, 11 / 256
    luma = noise(shape, 3, 3.0, 0.0) + cosine(shape, fx0, fy0, 6.0)
    density = np.full(1, 9.0)
    # a frequency supplied 0.45 bins of the quarter (128 pixels, so 1 / 128 of a cycle a pixel is
    # a bin) off the wave's own: past HOLD_FREQUENCY of 0.35, and a quarter looks only half a
    # bin either side, so it reads 0.50
    far = np.array([fx0 + 0.45 / 128])
    for q in periodic_module._quarters(luma, np.ones(shape, bool), far, np.array([fy0]), density)[
        0
    ]:
        assert not q.holds and "its frequency here is 0.50 bins of the quarter" in q.note
        assert q.amplitude == pytest.approx(6.0, abs=4 * q.spread + 0.05)
    # 0.1 of a bin is allowed: the quarters hold
    near = np.array([fx0 + 0.1 / 128])
    held = periodic_module._quarters(luma, np.ones(shape, bool), near, np.array([fy0]), density)[0]
    assert all(q.holds for q in held)


def crowded_pair():
    """Two waves 3 bins apart: each is listed, and neither can be judged by its quarters."""
    shape = (512, 512)
    luma = (
        noise(shape, 2, 3.0)
        + wave(shape, 512 / 50, 0.0, 3.0)
        + wave(shape, 512 / 53, 0.0, 3.0, 1.0)
    )
    return shape, luma


def test_a_pattern_the_quarters_could_not_judge_is_neither_even_nor_not_even_in_line_and_block():
    shape, luma = crowded_pair()
    image = working(luma)
    waves = analyze_waves(image)
    assert [p.even_over_the_picture for p in waves.patterns] == [None, None]
    line = periodic_line(waves, periodic_reading(waves, image), image)
    assert line.count("evenness not measured") == 2 and "even over the picture" not in line
    block = periodic_block(waves, image)
    assert [p["even_over_the_picture"] for p in block["patterns"]] == [None, None]
    assert all("another pattern lies within 5 bins" in p["why"] for p in block["patterns"])
    assert "null where the quarters could not judge" in block["note"]


def test_a_pattern_whose_evenness_was_not_measured_is_a_purple_diamond_with_its_legend():
    shape, luma = crowded_pair()
    found = find_waves(luma, np.zeros(shape, bool), 255.0)
    picture = render_spectrum(found, "t.png")
    body, _ = spectrum_body(picture, shape)
    orange, blue = spectrum_colours(body)
    purple = np.abs(body - np.array([128, 64, 160])).sum(axis=2) < 40
    assert orange.sum() == 0 and blue.sum() == 0 and purple.sum() > 40
    # a diamond's corners are at the middle of the box's sides, so the box's own corner is bare
    ys, xs = np.nonzero(purple[: purple.shape[0] // 2])
    assert not purple[ys.min() : ys.min() + 2, xs.min() : xs.min() + 2].all()
    legend = " ".join(legend_lines(found, "t.png"))
    assert "purple diamond: evenness not measured (2)" in legend
    assert (
        "not even over the picture (0)" in legend
        and "runs evenly over the whole picture (0)" in legend
    )


def hump_at(fx, fy):
    return periodic_module.Hump(1 / math.hypot(fx, fy), 0.0, 100.0, "turned away", fx, fy)


def test_a_peak_that_a_tile_pattern_lies_within_the_link_distance_of_is_not_turned_away():
    size = 64
    tile = replace(
        only_pattern(waves_of(noise((256, 256), 3, 3.0) + wave((256, 256), 8.0, 0.0, 3.0)))
    )
    humps = (hump_at(0.1, 0.05), hump_at(0.2, 0.0), hump_at(0.3, 0.1))
    link = periodic_module.TILE_LINK / size
    # 1.4 bins of a tile from the first, 1.6 from the second (just over), and on the third's mirror
    at = [(0.1 + 0.9 * link, 0.05), (0.2 + 1.1 * link, 0.0), (-0.3, -0.1)]
    for (x, y), kept in zip(at, ([1, 2], [0, 1, 2], [0, 1]), strict=True):
        near = replace(tile, fx=x, fy=y)
        got = periodic_module._not_listed_by_the_tiles(humps, (near,), size)
        assert got == tuple(humps[i] for i in kept), (x, y)
    assert periodic_module._not_listed_by_the_tiles(humps, (), size) == humps


def test_the_check_does_not_name_a_peak_that_the_tiles_list_and_says_what_it_covers(monkeypatch):
    luma, _ = wide_wave_picture(0)
    image = working(luma)
    whole = periodic_module._find_whole(
        luma,
        np.zeros(luma.shape, bool),
        255.0,
        False,
        FALSE_RATE * periodic_module.WHOLE_SHARE,
        quarters=True,
    )
    top = whole.turned_away[0]
    size = 64
    tile = only_pattern(waves_of(noise((256, 256), 3, 3.0) + wave((256, 256), 8.0, 0.0, 3.0)))
    listed = replace(tile, fx=top.fx, fy=top.fy, scope=periodic_module.PART)
    monkeypatch.setattr(periodic_module, "_part_patterns", lambda *a: ((listed,), size, 64, 0.0))
    link = periodic_module.TILE_LINK
    expected = [
        h
        for h in whole.turned_away
        # a wave and its mirror image are one wave, so the mirror of a peak counts as near too
        if min(
            math.hypot((h.fx - top.fx) * size, (h.fy - top.fy) * size),
            math.hypot((h.fx + top.fx) * size, (h.fy + top.fy) * size),
        )
        > link
    ]
    assert len(expected) < len(whole.turned_away)
    found = first_pass_of(luma)
    assert found.turned_away_count == len(expected)
    assert found.turned_away == tuple(expected[: periodic_module.MAX_TURNED_AWAY])
    assert top not in found.turned_away
    note = check(periodic_reading(found, image), "no_strong_peak_turned_away").note
    assert "covers the search over the whole picture" in note
    assert "that the tiles or the second pass list as a pattern is not named here" in note


def test_the_rule_names_the_second_route_the_trend_of_the_line():
    luma, _ = wide_wave_picture(0)
    image = working(luma)
    result = periodic_reading(analyze_waves(image), image)
    assert "over the trend of the line" in result.details["rule"]
    assert "8 pixels or more" in result.details["rule"]


def a_spectrum_with_candidates(seed, rows=200, cols=300, k=60):
    rng = np.random.default_rng(seed)
    shape = (rows, cols // 2 + 1)
    power = np.exp(rng.standard_normal(shape) * 1.2) * (1 + 30 * (rng.random(shape) < 0.02))
    v = rng.integers(-rows // 2, rows // 2, k)
    u = rng.integers(2, cols // 2, k)
    peak = power[np.mod(v, rows), u] * rng.uniform(1, 30, k)
    return power, v, u, peak, np.ones(k), rows, cols


def verdict_from_the_two_tests(power, v, u, peak, floor, rows, cols, origin, trend):
    """The verdict as the module's docstring states it, from `_line_test` and `_pair_test`
    called on their own (each reads the line itself)."""
    bars = periodic_module._line_bars(0.01)
    ref, high, apart, n = periodic_module._line_test(power, v, u, rows, cols, origin)
    pref, phigh, papart, pairs = periodic_module._pair_test(power, v, u, rows, cols, origin)
    slow = np.hypot(u / cols, v / rows) * periodic_module.TREND_PERIOD <= 1.0
    paired = (pairs >= periodic_module.MIN_PAIRS) & slow & trend
    by_bins = peak > periodic_module._bars_for(bars.bins, n) * ref
    by_pairs = paired & (peak > periodic_module._bars_for(bars.pairs, pairs) * pref)
    streak = periodic_module.STREAK_HIGH * floor
    high_by_bins = ~(apart > streak) | (peak > periodic_module._bars_for(bars.bins_high, n) * high)
    high_by_pairs = paired & (
        ~(papart > streak) | (peak > periodic_module._bars_for(bars.pairs_high, pairs) * phigh)
    )
    ok = (by_bins | by_pairs) & (high_by_bins | high_by_pairs)
    return ok, np.where(by_bins | ~by_pairs, ref, pref)


@pytest.mark.parametrize("trend", [True, False])
def test_the_line_is_read_once_and_pairs_are_made_only_when_the_trend_is_allowed(
    monkeypatch, trend
):
    calls = {"values": 0, "pairs": 0}
    values, pairs = periodic_module._line_values, periodic_module._pair_test

    def counted_values(*args):
        calls["values"] += 1
        return values(*args)

    def counted_pairs(*args):
        calls["pairs"] += 1
        return pairs(*args)

    monkeypatch.setattr(periodic_module, "_line_values", counted_values)
    monkeypatch.setattr(periodic_module, "_pair_test", counted_pairs)
    power, v, u, peak, floor, rows, cols = a_spectrum_with_candidates(0)
    periodic_module._line_verdict(power, v, u, peak, floor, rows, cols, (0, 0), 0.01, trend)
    assert calls == {"values": 1, "pairs": 1 if trend else 0}


@pytest.mark.parametrize("trend", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_reading_the_line_once_gives_the_verdict_and_reference_of_the_two_separate_tests(
    seed, trend
):
    power, v, u, peak, floor, rows, cols = a_spectrum_with_candidates(seed)
    for origin in ((0, 0), (rows, 0), (0, -cols)):
        args = (power, v, u, peak, floor, rows, cols, origin)
        ok, ref = periodic_module._line_verdict(*args, 0.01, trend)
        want_ok, want_ref = verdict_from_the_two_tests(*args, trend)
        assert np.array_equal(ok, want_ok) and np.array_equal(ref, want_ref)
