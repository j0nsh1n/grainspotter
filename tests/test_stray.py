"""Stray pixels: the residual against the median of nine, the bar, and what the reading says.

Expected values come from the maths in the module text of stray.py (and section 5 of the
walkthrough page): the residual of a flat Gaussian area has a spread of 0.9715 sigma, and honest
noise passes k x 0.9715 sigma with probability 2 (1 - Phi((0.9715 k + 0.1525) / 1.0896)), which
is 4.3e-6 at k = 5.
"""

import json
import math
import time

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import from_array
from noise_analyzer import stray as stray_module
from noise_analyzer.cli import main, stray_line
from noise_analyzer.localmap import analyze_local
from noise_analyzer.readings import READINGS
from noise_analyzer.report import analyze
from noise_analyzer.stray import (
    MAX_LISTED,
    MAX_SHARE,
    RESIDUAL_SPREAD,
    chance_rate,
    find_strays,
    residuals,
    stray_block,
)

POISSON = 3.5  # standard deviations of a count allowed: the draws are fixed, not repeated


def smooth_scene(shape, low=70.0, high=190.0):
    """A gentle scene, a few slow waves between `low` and `high`, flat enough that its second
    differences are far under the noise."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    wave = np.sin(xx / 61.0) * np.cos(yy / 83.0) + 0.5 * np.sin((xx + yy) / 140.0)
    return (low + high) / 2 + (high - low) / 3.2 * wave


def eight_bit(values):
    return np.clip(np.rint(values), 1, 254).astype(np.uint8)


def analysed(pixels, **kw):
    """The working image, its stray pixels and the reading, by the pipeline `analyze_all` uses."""
    kw.setdefault("transfer", "srgb" if pixels.dtype == np.uint8 else "linear")
    if pixels.dtype.kind == "f":
        kw.setdefault("white", 255.0)
    image = from_array(pixels, **kw)
    level = analyze(image)[0]
    found = stray_module.analyze_strays(image, level, analyze_local(image))
    return image, found, stray_module.stray_reading(found, image)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def planted(shape, density, seed, values=None):
    """A mask of planted impulses and the values they take: salt or pepper unless given."""
    rg = np.random.default_rng(seed)
    mask = rg.random(shape) < density
    salt = rg.random(shape) < 0.5
    new = np.where(salt, 255, 0) if values is None else values(rg, shape)
    return mask, new


def places(found):
    mask = np.zeros((found.height, found.width), bool)
    mask[found.ys, found.xs] = True
    return mask


def spots(found):
    """The places (y, x) of the flagged pixels as a set."""
    return set(zip(found.ys.tolist(), found.xs.tolist(), strict=True))


def inside(shape):
    mask = np.zeros(shape, bool)
    mask[1:-1, 1:-1] = True
    return mask


# ---------- the residual ----------


def window_median(a, i, j):
    return float(np.median(a[i - 1 : i + 2, j - 1 : j + 2]))


@pytest.mark.parametrize("shape", [(3, 3), (7, 9), (300, 11), (515, 40)])
def test_the_sorting_network_gives_the_median_of_nine_in_every_window_ties_included(shape):
    a = np.random.default_rng(1).integers(0, 6, shape).astype(np.float64)
    r = residuals(a)
    assert r.shape == (shape[0] - 2, shape[1] - 2)
    for i in range(1, shape[0] - 1, 37) if shape[0] > 40 else range(1, shape[0] - 1):
        for j in range(1, shape[1] - 1):
            assert r[i - 1, j - 1] == a[i, j] - window_median(a, i, j)
    # The chunks of rows join without a seam: the rows around each multiple of the chunk size.
    seam = stray_module._CHUNK_ROWS
    for i in (seam - 1, seam, seam + 1, shape[0] - 2):
        if 1 <= i <= shape[0] - 2:
            assert r[i - 1, 3 % (shape[1] - 2)] == a[i, 3 % (shape[1] - 2) + 1] - window_median(
                a, i, 3 % (shape[1] - 2) + 1
            )


def test_the_window_holds_the_pixel_itself_and_the_residual_is_the_pixel_minus_its_median():
    a = np.array([[1, 2, 3], [4, 100, 6], [7, 8, 9]], dtype=np.float64)
    assert residuals(a).tolist() == [[94.0]]  # the nine sort to 1 2 3 4 6 7 8 9 100: median 6
    # Here the pixel is the middle of the nine, so its residual is 0. Leaving it out of the
    # window would give the midpoint of 1 and 9 and a residual of -3.
    b = np.array([[1, 1, 1], [1, 2, 9], [9, 9, 9]], dtype=np.float64)
    assert residuals(b).tolist() == [[0.0]]
    assert residuals(-b).tolist() == [[0.0]]


@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (2, 9), (9, 2), (1, 50)])
def test_an_array_under_three_by_three_has_no_residuals(shape):
    assert residuals(np.zeros(shape)).shape[0] * residuals(np.zeros(shape)).shape[1] == 0


# ---------- the maths of honest noise ----------


def test_the_chance_rate_is_the_pages_4e_minus_6_at_k_5_and_falls_with_k():
    assert chance_rate(5) == pytest.approx(4.2563e-6, rel=1e-4)
    assert 4.2e-6 < chance_rate(5) < 4.3e-6  # the page: a simulation of 40 million windows
    assert chance_rate(3) > chance_rate(4) > chance_rate(5) > chance_rate(6)
    # Treating r as a plain Gaussian of spread 0.9715 would have promised 0.6 per million.
    assert chance_rate(5) > 6 * 2 * (1 - 0.5 * (1 + math.erf(5 / math.sqrt(2))))


def flat_noise_counts(chunks, seed, ks):
    """How many pixels of flat unit noise lie beyond k x 0.9715, for each k; the pixels tested."""
    rg = np.random.default_rng(seed)
    counts = {k: 0 for k in ks}
    spreads, total = [], 0
    for _ in range(chunks):
        r = residuals(rg.standard_normal((2000, 2000)))
        total += r.size
        spreads.append(float(r.std()))
        for k in ks:
            counts[k] += int(np.count_nonzero(np.abs(r) > k * RESIDUAL_SPREAD))
    return counts, total, float(np.mean(spreads))


def test_flat_gaussian_noise_is_flagged_at_the_formulas_rate_and_its_residual_spreads_by_0_9715():
    counts, total, spread = flat_noise_counts(6, 7, (2, 3, 5))
    assert spread == pytest.approx(RESIDUAL_SPREAD, abs=0.0015)
    for k, count in counts.items():
        want = total * chance_rate(k)
        assert abs(count - want) < POISSON * math.sqrt(want), (k, count, want)
    # At k = 5 this is the count of the page: 4.3 per million pixels.
    assert 4.3e-6 * total * 0.7 < counts[5] < 4.3e-6 * total * 1.3


def test_find_strays_on_flat_noise_with_the_sigma_given_flags_at_the_same_rate():
    rg = np.random.default_rng(11)
    shape = (2000, 2000)
    flagged = tested = 0
    for _ in range(6):
        found = find_strays(rg.standard_normal(shape), np.zeros(shape, bool), 1.0)
        flagged, tested = flagged + found.flagged, tested + found.tested
    want = tested * chance_rate(5)
    assert tested == 6 * 1998 * 1998
    assert abs(flagged - want) < POISSON * math.sqrt(want)


# ---------- planted strays ----------


def salt_and_pepper(density, seed=5, shape=(1024, 1024), sigma=3.0):
    rg = np.random.default_rng(seed)
    base = smooth_scene(shape) + sigma * rg.standard_normal(shape)
    mask, new = planted(shape, density, seed + 1)
    return eight_bit(base), np.where(mask, new, eight_bit(base)).astype(np.uint8), mask


def test_one_percent_salt_and_pepper_on_a_smooth_scene_is_found_and_false_flags_are_at_chance():
    shape = (1024, 1024)
    _, pixels, mask = salt_and_pepper(0.01)
    image, found, reading = analysed(pixels)
    want = mask & inside(shape)
    hit = places(found)
    n = int(want.sum())
    assert n > 10_000
    # Pepper at 0 or salt at 255 on a scene between 70 and 190 is 21 noise sigmas away; only a
    # window with five or more bad pixels in nine could hide one, which happens a million times
    # less often than not.
    assert (hit & want).sum() >= 0.999 * n
    false = int((hit & ~mask).sum())
    chance = found.tested * chance_rate(5)
    assert false <= chance + POISSON * math.sqrt(chance)
    assert reading.value == pytest.approx(found.flagged / found.tested)
    assert found.bright > 0.45 * n and found.dark > 0.45 * n
    assert found.bright + found.dark == found.flagged
    assert all(c.passed for c in reading.checks), [c.name for c in reading.checks if not c.passed]
    # About 1 in 25 of the pixels touch another flagged one: 1 - 0.99^8 of them.
    assert found.touching == pytest.approx(found.flagged * (1 - 0.99**8), rel=0.15)


def test_five_percent_salt_and_pepper_is_still_found_and_ten_percent_fails_the_share_check():
    shape = (1024, 1024)
    for density, passes in ((0.05, True), (0.10, False)):
        _, pixels, mask = salt_and_pepper(density, seed=15)
        _, found, reading = analysed(pixels)
        want = mask & inside(shape)
        assert (places(found) & want).sum() >= 0.999 * want.sum()
        assert check(reading, "share_under_breakdown").passed is passes
        # The strays themselves lie beyond two spreads, as many as are flagged at most.
        assert check(reading, "residuals_follow_a_bell_curve").passed
        assert (reading.value or 0) == pytest.approx(density, rel=0.03)
        # Impulses in a window pull its median off by a rank, which makes honest pixels beside
        # them a little likelier to be flagged: a few times the rate of untouched noise at 5%,
        # and at 10%, past the limit, tens of times.
        false = int((places(found) & ~mask).sum())
        chance = found.tested * chance_rate(5)
        if passes:
            assert false <= 4 * chance + POISSON * math.sqrt(4 * chance)
        else:
            assert false > 5 * chance


def test_impulses_of_random_value_are_missed_where_their_value_is_within_the_bar():
    shape = (1024, 1024)
    for density in (0.01, 0.05):
        rg = np.random.default_rng(5)
        base = smooth_scene(shape) + 3.0 * rg.standard_normal(shape)
        mask, new = planted(shape, density, 6, values=lambda r, s: r.integers(1, 255, s))
        pixels = eight_bit(np.where(mask, new, base))
        image, found, _ = analysed(pixels)
        want = mask & inside(shape)
        seen = (places(found) & want).sum() / want.sum()
        # A value uniform on 1..253 lies within the bar of the scene with probability 2 bar / 253
        # (the scene is far from both ends). The bar is 4.8575 of the picture's noise level at the
        # least and, where a window reads higher, up to some tenths more.
        level = analyze(image)[0].value
        miss = 2 * 4.8575 * level / 253
        scatter = math.sqrt(miss * (1 - miss) / want.sum())
        assert 1 - 1.15 * miss - 3 * scatter <= seen <= 1 - miss + 3 * scatter, (
            density,
            seen,
            miss,
        )


def test_a_stuck_pixel_beside_an_invalid_one_is_not_tested_and_the_hole_is_never_flagged():
    pixels = eight_bit(100 + 3 * np.random.default_rng(2).standard_normal((64, 64)))
    pixels[30, 30] = 255
    flat = pixels.astype(np.float64)
    flat[30, 31] = np.nan  # a hole beside the stuck pixel
    image = from_array(flat, transfer="srgb", white=255.0)
    found = find_strays(image.luma, image.invalid, 3.0, None, image.step, image.white)
    assert (30, 30) not in spots(found)
    assert found.left_out_invalid == 9 and found.tested == 62 * 62 - 9
    # The hole's own stored 0 is not a dark stray and its neighbours are not tested.
    assert not places(found)[30, 31]
    free = find_strays(image.luma, np.zeros(flat.shape, bool), 3.0, None, image.step, image.white)
    assert (30, 30) in spots(free)
    assert free.left_out_invalid == 0 and free.tested == 62 * 62


def test_noise_twice_as_strong_in_one_half_is_flagged_at_its_own_rate_in_each_half():
    shape = (2048, 4096)
    half = shape[1] // 2
    rg = np.random.default_rng(8)
    sigma = np.where(np.arange(shape[1])[None, :] < half, 2.0, 4.0)
    image, found, reading = analysed(smooth_scene(shape) + sigma * rg.standard_normal(shape))
    level = analyze(image)[0].value
    assert 2.0 < level < 4.0
    left, right = int((found.xs < half).sum()), int((found.xs >= half).sum())
    # The noisy half has the bar of its own windows, whose reading scatters by 7% and so lets
    # more through than the formula's 4.3e-6: the share expected at the bar used says how many.
    per_half = (shape[0] - 2) * (half - 1) * chance_rate(5)
    at_bar = found.expected_at_bar
    assert per_half < at_bar < 4 * per_half
    assert abs(right - at_bar) < POISSON * math.sqrt(at_bar)
    # The quiet half has the bar of the whole picture, above its own noise: fewer than chance.
    assert left <= per_half + POISSON * math.sqrt(per_half)
    # One number for the picture would flag a third of a percent of the noisy half.
    single = find_strays(image.luma, image.invalid, level, None, None, 255.0)
    assert (single.xs >= half).sum() > 100 * right
    assert (single.xs < half).sum() == 0


# ---------- what the method cannot tell apart, and what it spares ----------


@pytest.mark.parametrize("slope", [0.2, 0.5, 1.0, 2.0, 5.0])
def test_a_slanted_straight_edge_is_not_flagged(slope):
    shape = (512, 512)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    edge = np.where(xx - slope * yy * 0.5 > 150, 200.0, 60.0)
    pixels = eight_bit(edge + 3 * np.random.default_rng(3).standard_normal(shape))
    _, found, _ = analysed(pixels)
    # A pixel on the edge keeps five of its nine on its own side, the pixel included, so the
    # median is its own side; leaving the pixel out of the window would flag the edge's pixels.
    chance = found.tested * chance_rate(5)
    assert found.flagged <= chance + POISSON * math.sqrt(chance) + 3


def test_without_the_pixel_in_its_own_window_a_slanted_edge_would_be_flagged():
    # Four neighbours on each side of a 45 degree edge: the median of the eight is a midpoint of
    # the two sides, and the pixel is half the step from it however clean the edge.
    n = 40
    yy, xx = np.mgrid[:n, :n]
    edge = np.where(xx - yy > 0, 200.0, 60.0)
    r = residuals(edge)
    assert np.abs(r[np.abs(xx - yy)[1:-1, 1:-1] == 0]).max() == 0  # on the diagonal: itself
    eight = np.array([60, 60, 60, 60, 200, 200, 200, 200.0])
    assert abs(60 - np.median(eight)) == 70  # what leaving it out would give for a pixel of 60


def test_a_one_pixel_line_and_the_corners_of_a_rectangle_are_flagged_as_the_page_says():
    shape = (512, 512)
    rg = np.random.default_rng(4)
    base = 100 + 3 * rg.standard_normal(shape)
    base[200, 50:450] += 80  # a horizontal line, 400 pixels
    base[50:450, 300] += 80  # a vertical line crossing it
    _, found, _ = analysed(eight_bit(base))
    line = np.zeros(shape, bool)
    line[200, 50:450] = True
    line[50:450, 300] = True
    # Three of nine are on the line, so the median is the background's. Where the lines cross,
    # five of nine in the window are on one line or the other, and those pixels are spared.
    missed = np.argwhere(line & ~places(found))
    assert 0 < len(missed) <= 5
    assert np.abs(missed - [200, 300]).max() <= 1
    assert (places(found) & line).sum() == line.sum() - len(missed)
    box = 100 + 3 * rg.standard_normal(shape)
    box[100:200, 100:200] += 80
    _, found, _ = analysed(eight_bit(box))
    corners = {(100, 100), (100, 199), (199, 100), (199, 199)}
    assert corners <= spots(found)
    # Four of nine are the rectangle's at a corner, so the median is the background's. A pixel
    # on a side has six of nine and is spared.
    assert found.flagged <= 4 + found.tested * chance_rate(5) + POISSON * 2 + 3


def test_two_stuck_pixels_side_by_side_are_both_flagged_and_touch_each_other():
    pixels = eight_bit(100 + 3 * np.random.default_rng(6).standard_normal((200, 200)))
    pixels[90, 90:92] = 255
    _, found, reading = analysed(pixels)
    hits = spots(found)
    assert {(90, 90), (90, 91)} <= hits
    assert found.touching >= 2 and reading.details["touching_another_flagged_pixel"] >= 2


def test_a_blob_of_five_pixels_agrees_with_itself_and_is_missed():
    pixels = eight_bit(100 + 3 * np.random.default_rng(6).standard_normal((200, 200)))
    pixels[50:52, 50:52] = 255  # four pixels: the median of nine still sits on the background
    pixels[100:103, 100:103] = 255  # nine pixels: the centre's window is all stuck
    _, found, _ = analysed(pixels)
    hits = spots(found)
    assert {(50, 50), (50, 51), (51, 50), (51, 51)} <= hits
    assert (101, 101) not in hits
    # Of the nine, the middle one and, of the 3 x 3 window with five stuck, the ones beside it.
    assert len({(y, x) for y in range(100, 103) for x in range(100, 103)} & hits) <= 4


def test_salt_on_white_changed_nothing_and_is_not_flagged_but_pepper_on_white_is():
    pixels = eight_bit(100 + 3 * np.random.default_rng(6).standard_normal((200, 200)))
    pixels[:, 100:] = 255
    pixels[50, 150] = 255  # already 255
    pixels[60, 150] = 0
    _, found, _ = analysed(pixels)
    hits = spots(found)
    assert (50, 150) not in hits and (60, 150) in hits
    assert found.dark >= 1


# ---------- stored steps, the floor, pinned areas, borders ----------


def test_noise_on_whole_steps_is_flagged_at_or_under_the_chance_the_bar_gives():
    # Residuals of whole-number pixels are whole numbers, so |r| > t holds from the next whole
    # number: the chance is that of a smooth density beyond the middle of the two numbers, which
    # `expected_at_bar` says. Sigmas of 2 and 3 steps, 24 million pixels each.
    for sigma in (2.0, 3.0):
        rg = np.random.default_rng(31)
        flagged = want = nominal = 0
        for _ in range(6):
            pixels = eight_bit(128 + sigma * rg.standard_normal((2000, 2000)))
            _, found, reading = analysed(pixels)
            flagged += found.flagged
            want += found.expected_at_bar
            nominal += found.expected
            assert check(reading, "residuals_follow_a_bell_curve").passed
        assert want > 0.7 * nominal
        assert flagged <= want + POISSON * math.sqrt(want), (sigma, flagged, want)
        assert flagged >= 0.5 * want, (sigma, flagged, want)


def test_half_a_stored_step_is_the_least_sigma_and_the_bar_is_5_times_0_9715_of_it():
    # A noise-free ramp rounded to whole steps has residuals of 1 and 0 where the rounding
    # steps are; with no floor each of them would be flagged. The floor 0.5 gives a bar of 2.43.
    ramp = np.rint(40 + 0.3 * np.arange(300)[None, :] + 0.3 * np.arange(300)[:, None])
    ramp = ramp.astype(np.uint8)
    image, found, reading = analysed(ramp)
    assert found.floor == pytest.approx(0.5)
    assert found.flagged == 0 and reading.value == 0
    off = find_strays(image.luma, image.invalid, 0.0, None, None, 255.0)  # no step, no floor
    assert off.flagged > 100
    bumpy = ramp.astype(np.float64)
    bumpy[100, 100] += 2.0  # under the bar of 2.43
    bumpy[200, 200] += 3.0  # over it
    bumpy[150, 150] -= 3.0
    low = find_strays(bumpy, np.zeros(bumpy.shape, bool), 0.0, None, 1.0, 255.0)
    assert spots(low) == {(200, 200), (150, 150)}
    # The bar is exactly 5 x 0.9715 x 0.5 = 2.43 steps: with the step 2, 4.86 is the bar.
    wide = find_strays(bumpy * 2, np.zeros(bumpy.shape, bool), 0.0, None, 2.0, 255.0)
    assert spots(wide) == {(200, 200), (150, 150)}
    wider = find_strays(bumpy * 2, np.zeros(bumpy.shape, bool), 0.0, None, 4.0, 255.0)
    assert wider.flagged == 0  # a jump of 6 is under the bar of 9.7


def test_the_floor_is_half_the_pictures_own_step_and_a_millionth_of_white_without_one():
    data = np.zeros((20, 20))
    one = find_strays(data, np.zeros(data.shape, bool), None, None, 16.0, 65535.0)
    assert one.floor == 8.0
    none = find_strays(data, np.zeros(data.shape, bool), None, None, None, 4095.0)
    assert none.floor == pytest.approx(4095e-6)
    # 12-bit data stored in 16 bits has a step of 16: a jump of 32 steps of the file is not
    # flagged (the bar is 38.9), one of 48 is.
    for jump, flagged in ((32.0, 0), (48.0, 1)):
        d = np.zeros((20, 20))
        d[10, 10] = jump
        found = find_strays(d, np.zeros(d.shape, bool), 0.0, None, 16.0, 65535.0)
        assert found.flagged == flagged


def test_a_pinned_area_has_no_flags_inside_and_its_edge_no_more_than_chance():
    shape = (1024, 1024)
    rg = np.random.default_rng(9)
    # The left half is noise around 255 cut off at 255: half its pixels are pinned.
    pixels = np.clip(
        np.rint(np.where(np.arange(shape[1]) < 512, 255, 120) + 4 * rg.standard_normal(shape)),
        0,
        255,
    )
    pixels = pixels.astype(np.uint8)
    pixels[300, 100] = 0  # pepper inside the pinned area
    pixels[400, 700] = 255  # salt on the dark half
    pixels[500, 200] = 255  # salt where the picture is white anyway
    image, found, reading = analysed(pixels)
    hits = spots(found)
    assert {(300, 100), (400, 700)} <= hits and (500, 200) not in hits
    assert found.flagged <= 2 + found.tested * chance_rate(5) + POISSON * 2 + 3
    assert image.at_high.sum() > 0.2 * pixels.size


def test_a_stuck_white_pixel_is_flagged_though_white_is_a_pinned_value():
    pixels = eight_bit(100 + 3 * np.random.default_rng(5).standard_normal((64, 64)))
    pixels[20, 20] = 255
    image, found, _ = analysed(pixels)
    assert image.at_high[20, 20] and (20, 20) in spots(found)
    assert found.residual[(found.ys == 20) & (found.xs == 20)][0] > 100


@pytest.mark.parametrize(("shape", "tested"), [((1, 1), 0), ((2, 2), 0), ((3, 3), 1), ((4, 6), 8)])
def test_small_pictures_test_only_pixels_with_a_full_window_and_say_so(shape, tested):
    pixels = np.random.default_rng(1).integers(40, 200, shape).astype(np.uint8)
    pixels[1 % shape[0], 1 % shape[1]] = 255
    _, found, reading = analysed(pixels)
    assert found.tested == tested
    assert found.left_out_border == shape[0] * shape[1] - tested
    if tested == 0:
        assert reading.value is None and reading.spread is None
        assert not check(reading, "has_3x3_window").passed
        assert "full 3 x 3 window" in str(reading.details["reason"])
    else:
        assert reading.value is not None and check(reading, "has_3x3_window").passed


def test_a_stray_in_the_first_or_last_row_or_column_is_not_tested():
    pixels = eight_bit(100 + 3 * np.random.default_rng(5).standard_normal((64, 64)))
    for y, x in ((0, 10), (63, 10), (10, 0), (10, 63), (0, 0), (63, 63)):
        pixels[y, x] = 255
    _, found, _ = analysed(pixels)
    assert found.flagged == 0 and found.tested == 62 * 62 and found.left_out_border == 4 * 63


def test_the_picture_is_not_changed_by_looking_for_strays():
    pixels = eight_bit(100 + 3 * np.random.default_rng(5).standard_normal((64, 64)))
    pixels[20, 20] = 255
    image = from_array(pixels, transfer="srgb")
    before = image.luma.copy(), image.invalid.copy()
    find_strays(image.luma, image.invalid, 3.0, None, image.step, image.white)
    assert np.array_equal(image.luma, before[0]) and np.array_equal(image.invalid, before[1])


# ---------- the reading, its scatter and its checks ----------


def test_the_reading_is_the_share_flagged_with_the_scatter_of_a_count_and_a_table_entry():
    _, pixels, mask = salt_and_pepper(0.01, seed=41, shape=(256, 256))
    image, found, reading = analysed(pixels)
    assert reading.name == "stray_pixels" and reading.unit == "fraction"
    assert reading.value == found.flagged / found.tested
    assert reading.spread == pytest.approx(math.sqrt(found.flagged) / found.tested)
    assert reading.version == 1 and reading.use == "judge" and reading.use_reason
    assert READINGS["stray_pixels"].version == 1
    d = reading.details
    assert d["flagged"] == found.flagged == d["bright"] + d["dark"]
    assert d["pixels_tested"] == found.tested == 254 * 254
    assert d["expected_from_noise_alone"] == pytest.approx(254 * 254 * 4.2563e-6, rel=1e-4)
    assert d["border_pixels_not_tested"] == 4 * 255 and d["threshold_in_sigmas"] == pytest.approx(
        5 * 0.9715
    )
    assert reading.blind_spots and any("star" in s for s in reading.blind_spots)
    assert any("salt" in s or "white" in s for s in reading.blind_spots)


def test_when_chance_alone_could_make_the_count_the_scatter_is_the_chance_count_s_root():
    # 3 flagged where the chance number is larger: the scatter is that of the chance count.
    pixels = np.random.default_rng(12).standard_normal((1500, 1500)) * 4 + 100
    _, found, reading = analysed(pixels)
    expected = max(found.expected, found.expected_at_bar)
    assert found.flagged < expected
    assert reading.spread == pytest.approx(math.sqrt(expected) / found.tested)


def test_no_flag_at_all_is_a_reading_of_zero_that_passes_every_check():
    pixels = np.random.default_rng(3).standard_normal((300, 300)) * 4 + 100
    _, found, reading = analysed(pixels)
    assert found.flagged == 0
    assert reading.value == 0.0 and reading.checks_passed
    assert "no pixel is flagged" in check(reading, "more_than_noise_alone").note


def test_a_count_within_what_honest_noise_gives_fails_the_check_that_says_so():
    pixels = np.random.default_rng(12).standard_normal((2048, 2048)) * 4 + 100
    _, found, reading = analysed(pixels)
    chance = max(found.expected, found.expected_at_bar)
    assert 0 < found.flagged <= chance + 3 * math.sqrt(chance)
    c = check(reading, "more_than_noise_alone")
    assert not c.passed and "honest" in c.note and c.value == found.flagged
    assert not reading.checks_passed and reading.value > 0


def test_one_more_than_noise_gives_passes_the_check_and_one_less_fails_it():
    base = np.random.default_rng(4).standard_normal((1000, 1000)) * 4 + 100
    _, found, _ = analysed(base)
    chance = max(found.expected, found.expected_at_bar)
    top = chance + 3 * math.sqrt(chance)
    # Plant stuck pixels until the count passes the limit.
    for count in (math.floor(top) - found.flagged, math.floor(top) + 1 - found.flagged):
        pixels = base.copy()
        spots = np.random.default_rng(5).choice(900 * 900, count, replace=False)
        ys, xs = np.divmod(spots, 900)
        pixels[ys + 50, xs + 50] = 255.0
        _, f, reading = analysed(pixels)
        assert check(reading, "more_than_noise_alone").passed is (f.flagged > top)
        assert abs(f.flagged - (found.flagged + count)) <= 2


def test_over_eight_percent_flagged_the_share_check_fails_and_under_it_passes():
    assert MAX_SHARE == 0.08
    for density, passes in ((0.07, True), (0.09, False)):
        _, pixels, _ = salt_and_pepper(density, seed=51, shape=(300, 300))
        _, found, reading = analysed(pixels)
        c = check(reading, "share_under_breakdown")
        assert c.passed is passes and c.value == pytest.approx(density, rel=0.1)
        assert reading.value == c.value


def smoothed(shape, sigma, seed):
    """White noise of unit spread blurred by a Gaussian of `sigma` pixels, scaled back to 1."""
    white = np.random.default_rng(seed).standard_normal(shape)
    f2 = np.fft.fftfreq(shape[0])[:, None] ** 2 + np.fft.rfftfreq(shape[1])[None, :] ** 2
    blurred = np.fft.irfft2(np.fft.rfft2(white) * np.exp(-2 * (np.pi * sigma) ** 2 * f2), s=shape)
    return blurred / blurred.std()


@pytest.mark.parametrize("blur", [0.3, 0.4])
def test_lightly_smoothed_noise_fails_the_bell_curve_check_and_white_noise_passes_it(blur):
    shape = (1024, 1024)
    _, _, plain = analysed(100 + 4 * smoothed(shape, 0.0, 7))
    image, found, smooth = analysed(100 + 4 * smoothed(shape, blur, 7))
    assert check(plain, "residuals_follow_a_bell_curve").passed
    c = check(smooth, "residuals_follow_a_bell_curve")
    assert found.bell_tested > 100_000  # windows were kept, so it is the share that fails
    assert not c.passed and c.value > 1.3


def test_noise_that_is_not_a_bell_curve_fails_the_check_on_both_sides():
    rg = np.random.default_rng(7)
    shape = (768, 768)
    heavy = rg.laplace(size=shape)
    light = rg.uniform(-1, 1, shape)
    _, _, many = analysed(100 + 4 * heavy / heavy.std())
    _, _, few = analysed(100 + 4 * light / light.std())
    assert not check(many, "residuals_follow_a_bell_curve").passed
    assert check(many, "residuals_follow_a_bell_curve").value > 1.3
    assert not check(few, "residuals_follow_a_bell_curve").passed
    assert check(few, "residuals_follow_a_bell_curve").value < 0.75


def test_without_a_kept_window_the_bell_curve_check_cannot_be_made_and_fails_with_its_reason():
    pixels = np.tile(np.arange(64.0) * 3, (64, 1)) + np.random.default_rng(2).normal(0, 1, (64, 64))
    _, found, reading = analysed(pixels)
    assert found.bell_tested == 0
    c = check(reading, "residuals_follow_a_bell_curve")
    assert not c.passed and "no window" in c.note


def test_a_picture_with_no_noise_level_still_gets_a_reading_with_the_check_that_says_so():
    pixels = np.full((64, 64), 255, np.uint8)
    pixels[30, 30] = 0
    image, found, reading = analysed(pixels)
    assert found.picture_sigma is None  # every block is pinned: no level could be read
    assert not check(reading, "noise_level_read").passed
    assert reading.value == 0.0 and found.floor == 127.5  # the picture's own step is 255
    # With a step of 1 the half step alone sets the bar, and the pepper is 255 above it.
    alone = find_strays(image.luma, image.invalid, None, None, 1.0, 255.0)
    assert alone.flagged == 1 and alone.picture_sigma is None


# ---------- the report block ----------


def test_the_block_lists_the_strongest_first_with_a_cap_and_the_full_count_beside_it():
    shape = (700, 700)
    rg = np.random.default_rng(14)
    base = eight_bit(100 + 3 * rg.standard_normal(shape))
    spots = rg.choice(698 * 698, 1500, replace=False)
    ys, xs = np.divmod(spots, 698)
    height = rg.integers(25, 150, 1500)
    sign = np.where(rg.random(1500) < 0.5, 1, -1)
    pixels = base.astype(np.int64)
    pixels[ys + 1, xs + 1] += sign * height
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    image, found, reading = analysed(pixels)
    block = stray_block(found, image)
    assert block["flagged"] == found.flagged >= 1400
    assert block["listed"] == len(block["pixels"]) == MAX_LISTED == block["list_cap"]
    assert block["bright"] + block["dark"] == block["flagged"]
    heights = [p["height_in_sigmas"] for p in block["pixels"]]
    assert heights == sorted(heights, reverse=True)
    full = np.sort(found.heights)[::-1]
    assert np.allclose(heights, full[:MAX_LISTED])
    top = block["pixels"][0]
    assert top["residual"] == pytest.approx(
        float(pixels[top["y"], top["x"]])
        - float(np.median(pixels[top["y"] - 1 : top["y"] + 2, top["x"] - 1 : top["x"] + 2]))
    )
    assert top["side"] == ("bright" if top["residual"] > 0 else "dark")
    assert top["height_in_sigmas"] == pytest.approx(abs(top["residual"]) / top["sigma_used"])
    assert top["residual_in_8bit_levels"] == pytest.approx(top["residual"])  # 8-bit data
    assert block["threshold_in_sigmas"] == pytest.approx(4.8575)
    assert all(p["height_in_sigmas"] > block["threshold_in_sigmas"] for p in block["pixels"])


def test_the_block_lists_everything_under_the_cap_and_is_plain_json():
    pixels = eight_bit(100 + 3 * np.random.default_rng(14).standard_normal((100, 100)))
    pixels[40, 41] = 255
    pixels[60, 10] = 0
    image, found, _ = analysed(pixels)
    block = stray_block(found, image)
    assert block["flagged"] == block["listed"] == 2
    assert {(p["x"], p["y"], p["side"]) for p in block["pixels"]} == {
        (41, 40, "bright"),
        (10, 60, "dark"),
    }
    assert json.loads(json.dumps(block, allow_nan=False)) == block
    empty = stray_block(analysed(np.full((8, 8), 7.0))[1], from_array(np.full((8, 8), 7.0)))
    assert empty["flagged"] == 0 and empty["pixels"] == []


def test_pixels_of_equal_height_are_listed_by_row_then_column():
    pixels = np.full((20, 20), 100, np.uint8)
    for y, x in ((12, 2), (5, 9), (5, 4)):
        pixels[y, x] = 250
    image = from_array(pixels, transfer="srgb")
    found = find_strays(image.luma, image.invalid, 0.0, None, 1.0, 255.0)
    block = stray_block(found, image)
    assert [(p["y"], p["x"]) for p in block["pixels"]] == [(5, 4), (5, 9), (12, 2)]
    assert {p["height_in_sigmas"] for p in block["pixels"]} == {300.0}  # 150 over the floor 0.5


def test_levels_are_left_out_of_the_block_when_the_scale_is_assumed_and_exceeded():
    pixels = np.random.default_rng(2).normal(0, 3, (50, 50)) + 1000.0
    pixels[20, 20] = 5000.0
    image = from_array(pixels, transfer="linear")  # float data above 1: scale assumed, exceeded
    assert image.white_assumed and image.above_white
    found = find_strays(image.luma, image.invalid, 3.0, None, None, image.white)
    block = stray_block(found, image)
    assert block["in_8bit_factor"] is None
    assert all(p["residual_in_8bit_levels"] is None for p in block["pixels"])
    assert block["pixels"][0]["residual"] == pytest.approx(4000.0, abs=20)


def test_the_pairs_report_carries_the_stray_block_and_the_reading_with_or_without_a_reference():
    from noise_analyzer import analyze_pairs

    pixels = eight_bit(100 + 3 * np.random.default_rng(14).standard_normal((100, 100)))
    pixels[40, 41] = 255
    first, second = list(analyze_pairs([(pixels, None), (pixels, pixels)], transfer="srgb"))
    for pair in (first, second):
        assert pair.report["stray_pixels"]["flagged"] >= 1
        reading = next(r for r in pair.report["results"] if r["name"] == "stray_pixels")
        assert reading["value"] == pair.report["stray_pixels"]["flagged"] / (98 * 98)
    assert first.report["stray_pixels"] == second.report["stray_pixels"]


# ---------- the command and the map ----------


def write_npy(path, pixels):
    np.save(path, pixels)
    return str(path)


def stray_picture(path, shape=(120, 160), strays=((10, 10, 255), (50, 60, 0), (80, 100, 255))):
    pixels = eight_bit(100 + 3 * np.random.default_rng(2).standard_normal(shape))
    for y, x, v in strays:
        pixels[y, x] = v
    return write_npy(path, pixels), pixels


def drawn_text(monkeypatch):
    from PIL import ImageDraw

    drawn = []
    original = ImageDraw.ImageDraw.text

    def text(self, xy, string, *args, **kwargs):
        drawn.append(string)
        return original(self, xy, string, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    return drawn


def test_the_command_prints_one_line_and_the_report_carries_the_block_and_the_reading(
    tmp_path, capsys
):
    test, _ = stray_picture(tmp_path / "t.npy")
    out = tmp_path / "r.json"
    assert main([test, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    line = next(s for s in text.splitlines() if s.startswith("stray pixels:"))
    assert line.startswith("stray pixels: 3 of 18644 pixels tested flagged (2 bright, 1 dark)")
    assert "honest noise alone gives about 0.079" in line and "touch another" in line
    assert any(s.strip().startswith("stray_pixels:") for s in text.splitlines())
    report = json.loads(out.read_text())
    assert report["stray_pixels"]["flagged"] == 3
    assert {(p["x"], p["y"]) for p in report["stray_pixels"]["pixels"]} == {
        (10, 10),
        (60, 50),
        (100, 80),
    }
    assert report["results"][-1]["name"] == "stray_pixels"
    assert report["results"][-1]["value"] == 3 / 18644


def test_the_line_names_the_checks_that_failed_and_a_picture_without_a_window():
    pixels = np.random.default_rng(12).standard_normal((1500, 1500)) * 4 + 100
    image, found, reading = analysed(pixels)
    assert "a check failed (more_than_noise_alone)" in stray_line(found, reading)
    tiny, f, r = analysed(np.zeros((2, 2), np.uint8))
    assert stray_line(f, r) == "stray pixels: no pixel has a full 3 x 3 window of valid values"


def test_the_stray_map_has_a_ring_round_each_flagged_pixel_round_orange_or_square_blue(
    tmp_path, monkeypatch
):
    from noise_analyzer.mapimage import HIGH, LOW

    test, pixels = stray_picture(tmp_path / "t.npy")
    png = tmp_path / "s.png"
    drawn = drawn_text(monkeypatch)
    assert main([test, "--stray-map", str(png)]) == 0
    image = np.asarray(Image.open(png).convert("RGB")).astype(int)
    assert any(s.startswith("stray pixels: 3 pixels flagged, 2 bright") for s in drawn)
    assert any("1 dark (square, blue)" in s for s in drawn)
    # A 160 pixel wide picture is drawn 3 times as wide; a ring has the half-width 6 round the
    # pixel's middle, and the picture starts under the header.
    header = image.shape[0] - 120 * 3
    assert image.shape[1] == 160 * 3 or image.shape[1] > 160 * 3

    def near(rgb, colour):
        return bool(np.abs(rgb - np.rint(colour)).max() <= 2)

    def at(y, x, dy, dx):
        return image[header + int((y + 0.5) * 3 + dy), int((x + 0.5) * 3 + dx)]

    for y, x in ((10, 10), (80, 100)):  # bright: round, orange
        assert near(at(y, x, 0, 5), HIGH) and near(at(y, x, 5, 0), HIGH)
        assert not near(at(y, x, 5, 5), HIGH)  # the corner of the square is outside the circle
    y, x = 50, 60  # dark: square, blue
    assert near(at(y, x, 5, 5), LOW) and near(at(y, x, 0, 5), LOW)
    # Away from the rings the picture is the grey of the file, every pixel enlarged to 3 x 3.
    grey = image[header:, : 160 * 3, 0]
    assert grey[30 * 3 + 1, 30 * 3 + 1] == grey[30 * 3, 30 * 3] == grey[30 * 3 + 2, 30 * 3 + 2]
    from noise_analyzer.mapimage import grey_picture

    want = np.repeat(np.repeat(grey_picture(pixels.astype(float), 255.0, "srgb"), 3, 0), 3, 1)
    far = np.ones(want.shape, bool)
    for y, x, _ in ((10, 10, 0), (50, 60, 0), (80, 100, 0)):
        far[max(0, (y - 6) * 3) : (y + 7) * 3, max(0, (x - 6) * 3) : (x + 7) * 3] = False
    assert np.array_equal(grey[far], want[far])


def test_over_the_limit_the_map_marks_pixels_by_colour_alone_and_says_so(tmp_path, monkeypatch):
    from noise_analyzer import strayimage

    shape = (300, 500)
    rg = np.random.default_rng(3)
    pixels = eight_bit(100 + 3 * rg.standard_normal(shape))
    spots = rg.choice(298 * 498, strayimage.MAX_RINGS + 50, replace=False)
    ys, xs = np.divmod(spots, 498)
    pixels[ys + 1, xs + 1] = 255
    test = write_npy(tmp_path / "t.npy", pixels)
    png = tmp_path / "s.png"
    drawn = drawn_text(monkeypatch)
    assert main([test, "--stray-map", str(png)]) == 0
    assert any("no rings" in s and str(strayimage.MAX_RINGS) in s for s in drawn)
    assert not any("has a ring round it" in s for s in drawn)
    image = np.asarray(Image.open(png).convert("RGB")).astype(int)
    orange = np.abs(image - np.rint(strayimage.HIGH)).max(axis=2) <= 2
    white = (image == 255).all(axis=2)
    # No ring means no white edge in the picture: only the header is white, and the marks are
    # squares of 3 pixels, one for each flagged pixel.
    header = image.shape[0] - 300
    assert not white[header:].any()
    assert orange[header:].sum() >= 0.8 * (strayimage.MAX_RINGS + 50) * 9


def test_the_title_counts_one_pixel_in_the_singular_and_the_file_name_and_no_change(
    tmp_path, monkeypatch
):
    test, _ = stray_picture(tmp_path / "t.npy", strays=((10, 10, 255),))
    drawn = drawn_text(monkeypatch)
    assert main([test, "--stray-map", str(tmp_path / "s.png")]) == 0
    assert any(s.startswith("stray pixels: 1 pixel flagged, 1 bright") for s in drawn)
    assert any(s == "the picture is not changed (t.npy)" for s in drawn)


def test_a_picture_without_strays_still_gives_a_map_that_says_none_were_flagged(
    tmp_path, monkeypatch
):
    test, _ = stray_picture(tmp_path / "t.npy", strays=())
    drawn = drawn_text(monkeypatch)
    assert main([test, "--stray-map", str(tmp_path / "s.png")]) == 0
    assert any(s.startswith("stray pixels: 0 pixels flagged, 0 bright") for s in drawn)


@pytest.mark.parametrize(
    ("width", "drawn", "rows"),
    [(50, 8 * 50, 160), (100, 5 * 100, 100), (400, 2 * 400, 40), (480, 480, 20), (3200, 1600, 10)],
)
def test_a_wide_picture_is_drawn_smaller_and_a_narrow_one_larger_by_whole_numbers(
    width, drawn, rows
):
    from noise_analyzer.strayimage import render_stray_map

    pixels = np.full((20, width), 120, np.uint8)
    image = render_stray_map(
        pixels, find_strays(pixels.astype(float), np.zeros((20, width), bool), 1.0)
    )
    canvas = np.asarray(image.convert("RGB"))
    assert int((canvas[-1] != 255).any(axis=1).sum()) == drawn
    # The canvas is as wide as the longest line of the title, so no line is cut off at its edge.
    assert (canvas[: canvas.shape[0] - rows, -2:] == 255).all()


def test_the_stray_map_refuses_and_fails_like_the_other_pictures(tmp_path, capsys, monkeypatch):
    import os

    test, _ = stray_picture(tmp_path / "t.npy")
    other = tmp_path / "o.png"
    held = tmp_path / "held.png"
    held.mkdir()
    for argv, message in (
        ([test, "--stray-map", str(tmp_path / "s.jpg")], "--stray-map: the file name must end"),
        ([test, "--stray-map", str(tmp_path / "no" / "s.png")], "--stray-map: the folder"),
        ([test, "--stray-map", str(held)], f"--stray-map: {held} is a folder"),
        (
            [test, "--stray-map", str(other), "--out", str(other)],
            "--stray-map and --out name the same file",
        ),
        (
            [test, "--stray-map", str(other), "--noise-map", str(other)],
            "--stray-map and --noise-map name the same file",
        ),
        (
            [test, "--stray-map", str(other), "--noise-curve", str(other)],
            "--stray-map and --noise-curve name the same file",
        ),
    ):
        with pytest.raises(SystemExit):
            main(argv)
        assert message in capsys.readouterr().err
    png = tmp_path / "in.png"
    Image.fromarray(np.full((64, 64), 100, np.uint8)).save(png)
    with pytest.raises(SystemExit):
        main([str(png), "--stray-map", str(png)])
    assert "--stray-map would overwrite one of the input pictures" in capsys.readouterr().err
    first, second = tmp_path / "m.png", tmp_path / "again.png"
    assert main([test, "--noise-map", str(first)]) == 0
    os.link(first, second)
    capsys.readouterr()
    status = main([test, "--noise-map", str(first), "--stray-map", str(second)])
    assert status == 1
    assert (
        "--stray-map: not written, it is the same file as the noise map" in capsys.readouterr().err
    )
    status = main([test, "--stray-map", str(first), "--out", str(second)])
    assert status == 1 and second.read_bytes()[:4] == b"\x89PNG"
    assert "--out: not written, it is the same file as the stray map" in capsys.readouterr().err
    monkeypatch.setattr(
        Image.Image, "save", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )
    status = main([test, "--stray-map", str(tmp_path / "c.png"), "--out", str(tmp_path / "r.json")])
    assert (
        status == 1 and "--stray-map: the map was not written: disk full" in capsys.readouterr().err
    )
    assert (tmp_path / "r.json").exists()


def test_a_picture_without_a_full_window_writes_no_stray_map_and_says_why(tmp_path, capsys):
    test = write_npy(tmp_path / "t.npy", np.zeros((2, 2), np.uint8))
    status = main([test, "--stray-map", str(tmp_path / "s.png")])
    assert status == 1 and not (tmp_path / "s.png").exists()
    assert (
        "--stray-map: no map was written; no pixel has a full 3 x 3 window"
        in capsys.readouterr().err
    )


def test_the_stray_map_describes_the_test_picture_alone_also_with_a_reference(tmp_path):
    test, _ = stray_picture(tmp_path / "t.npy")
    ref = write_npy(tmp_path / "r.npy", eight_bit(np.full((120, 160), 100.0)))
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    assert main([test, "--stray-map", str(a)]) == 0
    assert main([test, "--reference", ref, "--stray-map", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()


# ---------- speed ----------


def test_the_stray_pixels_of_a_4k_picture_take_about_a_second_or_less():
    x = 100 + 4 * np.random.default_rng(21).standard_normal((2160, 3840))
    image = from_array(x, transfer="linear", white=255.0)
    level = analyze(image)[0]
    local = analyze_local(image)
    stray_module.analyze_strays(image, level, local)
    start = time.perf_counter()
    found = stray_module.analyze_strays(image, level, local)
    took = time.perf_counter() - start
    assert found.tested == 2158 * 3838
    assert took < 2.5  # about 0.6 s on the development machine, with other programs running


def test_a_coarse_grid_of_stored_steps_has_more_honest_flags_than_the_page_says():
    # Noise of 0.7 of a step: residuals are whole numbers and the bar of 3.8 steps lets |r| = 4
    # through, a bar of 3.5 for a smooth density, so honest noise is flagged 1.7 times as often as
    # the formula says. The number expected at the bar says so and the check does not call it
    # strays: 75 flagged of 10 million pixels, over the 63 the page's number allows.
    pixels = eight_bit(128 + 0.7 * np.random.default_rng(31).standard_normal((3200, 3200)))
    _, found, reading = analysed(pixels)
    nominal = found.expected
    assert found.flagged > nominal + 3 * math.sqrt(nominal)  # more than the page's number gives
    assert found.expected_at_bar > 4 * nominal
    assert not check(reading, "more_than_noise_alone").passed


def test_windows_marked_as_scene_detail_are_left_out_of_the_bell_curve_check():
    shape = (512, 512)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    texture = np.zeros(shape)
    texture[:, :256] = 30 * np.sin(xx[:, :256] / 2.3) * np.cos(yy[:, :256] / 1.7)
    pixels = 100 + texture + 3 * np.random.default_rng(31).standard_normal(shape)
    image, found, reading = analysed(pixels)
    local = analyze_local(image)
    assert local.marked.any() and (~local.marked).any()
    assert 0.4 * found.tested < found.bell_tested < 0.6 * found.tested
    assert check(reading, "residuals_follow_a_bell_curve").passed


def test_the_block_gives_residuals_in_8_bit_levels_when_full_scale_is_not_255():
    pixels = np.full((20, 20), 0.5)
    pixels += np.random.default_rng(1).normal(0, 0.004, pixels.shape)
    pixels[10, 10] = 0.9
    image = from_array(pixels, transfer="linear", white=1.0)
    found = find_strays(image.luma, image.invalid, 0.004, None, None, 1.0)
    block = stray_block(found, image)
    (p,) = block["pixels"]
    assert block["in_8bit_factor"] == 255 and p["residual_in_8bit_levels"] == pytest.approx(
        255 * p["residual"]
    )
    assert p["residual"] == pytest.approx(0.4, abs=0.01)


def test_the_rings_stay_clear_of_the_enlarged_pixel_they_mark_at_every_zoom(tmp_path):
    from noise_analyzer.strayimage import render_stray_map

    pixels = np.full((40, 50), 120, np.uint8)
    pixels[20, 25] = 250
    found = find_strays(
        pixels.astype(np.float64), np.zeros(pixels.shape, bool), 0.0, None, 1.0, 255.0
    )
    assert found.flagged == 1
    canvas = np.asarray(render_stray_map(pixels, found).convert("RGB")).astype(int)
    zoom = 8  # 50 pixels wide: 480 / 50 rounded up
    body = canvas[canvas.shape[0] - 40 * zoom :]
    footprint = body[20 * zoom : 21 * zoom, 25 * zoom : 26 * zoom]
    assert (footprint == [250, 250, 250]).all()  # the stored pixel, whole, and no ring on it
    # The ring is its colour on the outside and two pixels of white inside it, so that it shows
    # on any grey.
    from noise_analyzer.mapimage import HIGH
    from noise_analyzer.strayimage import MIN_HALF

    half = max(MIN_HALF, int(zoom * 1.5) + 2)
    row = body[20 * zoom + zoom // 2]
    middle = 25 * zoom + zoom // 2
    assert (row[middle + half] == np.rint(HIGH)).all()
    assert (row[middle + half - 2] == 255).all()
