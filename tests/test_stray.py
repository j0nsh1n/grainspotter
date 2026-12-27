"""Stray pixels: the residual against the median of nine, the bar, and what the reading says.

Expected values come from the maths in the module text of stray.py (and section 5 of the
walkthrough page): the residual of a flat Gaussian area has a spread of 0.9715 sigma, and honest
noise passes k x 0.9715 sigma with probability 2 (1 - Phi((0.9715 k + 0.1525) / 1.0896)), which
is 4.3e-6 at k = 5.
"""

import json
import math
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import from_array
from noise_analyzer import stray as stray_module
from noise_analyzer.cli import main, stray_line
from noise_analyzer.localmap import analyze_local
from noise_analyzer.readings import READINGS
from noise_analyzer.report import analyze, analyze_all
from noise_analyzer.stray import (
    ISOLATED_SHARE,
    MAX_LISTED,
    MAX_SHARE,
    RESIDUAL_SPREAD,
    STRAY_BLIND_SPOTS,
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


def lost_by_isolation(density):
    """An upper bound on the share of planted salt and pepper that isolation loses.

    A neighbour is planted on the pixel's own side with probability p = density / 2, salt and
    pepper being equally likely. A planted pixel is lost when two or more of its eight neighbours
    are, which has probability 1 - (1 - p)^8 - 8 p (1 - p)^7, or when exactly one is (8 p
    (1 - p)^7) and that neighbour, the partner, has another planted one among its own other seven.
    """
    p = density / 2
    none, one = (1 - p) ** 8, 8 * p * (1 - p) ** 7
    return (1 - none - one) + one * (1 - (1 - p) ** 7)


def test_one_percent_salt_and_pepper_on_a_smooth_scene_is_found_and_false_flags_are_at_chance():
    shape = (1024, 1024)
    _, pixels, mask = salt_and_pepper(0.01)
    image, found, reading = analysed(pixels)
    want = mask & inside(shape)
    hit = places(found)
    n = int(want.sum())
    assert n > 10_000
    # Pepper at 0 or salt at 255 on a scene between 70 and 190 is 21 noise sigmas away, so only
    # company hides one: at 1% the bound is 0.20% lost.
    lost = lost_by_isolation(0.01)
    assert lost == pytest.approx(0.0020, abs=0.0001)
    assert (hit & want).sum() >= (1 - lost) * n - POISSON * math.sqrt(lost * n)
    false = int((hit & ~mask).sum())
    chance = found.tested * chance_rate(5) * ISOLATED_SHARE
    assert false <= chance + POISSON * math.sqrt(chance) + 3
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
        lost = lost_by_isolation(density)
        n = want.sum()
        assert (places(found) & want).sum() >= (1 - lost) * n - POISSON * math.sqrt(lost * n)
        assert check(reading, "share_under_breakdown").passed is passes
        # The strays themselves lie beyond two spreads, as many as are flagged at most.
        assert check(reading, "residuals_follow_a_bell_curve").passed
        assert (reading.value or 0) == pytest.approx(density * (1 - lost / 2), rel=0.1)
        # Impulses in a window pull its median off by a rank, which made honest pixels beside
        # them tens of times likelier to be flagged past the limit. A honest pixel beside an
        # impulse has that impulse among its neighbours, so it is not isolated: a few times the
        # rate of untouched noise at most, at both densities.
        false = int((places(found) & ~mask).sum())
        chance = found.tested * chance_rate(5) * ISOLATED_SHARE
        assert false <= 4 * chance + POISSON * math.sqrt(4 * chance) + 3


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


def test_a_one_pixel_line_and_the_corners_of_a_box_pass_the_page_s_test_but_are_not_isolated():
    shape = (512, 512)
    rg = np.random.default_rng(4)
    base = 100 + 3 * rg.standard_normal(shape)
    base[200, 50:450] += 80  # a horizontal line, 400 pixels
    base[50:450, 300] += 80  # a vertical line crossing it
    _, found, _ = analysed(eight_bit(base))
    line = np.zeros(shape, bool)
    line[200, 50:450] = True
    line[50:450, 300] = True
    # Three of nine are on the line, so the median is the background's and the page's test
    # passes; where the lines cross, five of nine in the window are on one line or the other,
    # and those pixels (at most five) are spared. But the two neighbours along the line agree
    # with the pixel, so the second nearest neighbour is no further than the nearest and neither
    # the single nor the pair condition holds (the 3 sigma is 9 levels, the line and its
    # neighbours differ by noise alone): none of the 799 is flagged but by a chance of a few
    # in ten thousand.
    assert found.page_only >= line.sum() - 5
    assert (places(found) & line).sum() <= 3
    box = 100 + 3 * rg.standard_normal(shape)
    box[100:200, 100:200] += 80
    _, found, _ = analysed(eight_bit(box))
    corners = {(100, 100), (100, 199), (199, 100), (199, 199)}
    # Four of nine are the rectangle's at a corner, so the median is the background's and the
    # page's test passes; the three neighbours inside agree with it. A pixel on a side has six
    # of nine and is spared.
    assert found.page_only >= 4
    assert not corners & spots(found)
    assert found.flagged <= found.tested * chance_rate(5) + POISSON * 2 + 3


def test_two_stuck_pixels_side_by_side_are_both_flagged_and_touch_each_other():
    pixels = eight_bit(100 + 3 * np.random.default_rng(6).standard_normal((200, 200)))
    pixels[90, 90:92] = 255
    _, found, reading = analysed(pixels)
    hits = spots(found)
    assert {(90, 90), (90, 91)} <= hits
    assert found.touching >= 2 and reading.details["touching_another_flagged_pixel"] >= 2


def test_three_or_more_touching_pixels_agree_with_themselves_and_are_lost_to_isolation():
    pixels = eight_bit(100 + 3 * np.random.default_rng(6).standard_normal((200, 200)))
    pixels[50:52, 50:52] = 255  # four pixels: each has three neighbours at 255
    pixels[100:103, 100:103] = 255  # nine pixels
    pixels[150, 150:153] = 255  # three in a row: the ends have the middle one as partner
    _, found, _ = analysed(pixels)
    hits = spots(found)
    blobs = {(y, x) for y in range(50, 52) for x in range(50, 52)}
    blobs |= {(y, x) for y in range(100, 103) for x in range(100, 103)}
    blobs |= {(150, x) for x in range(150, 153)}
    # The page's test passes for the four of the square (the median of nine sits on the
    # background), for the 4 corners of the nine (four of nine stuck; a side has six, the centre
    # nine, so their residual is 0) and for the three of the row (at most three of nine are
    # stuck). Isolation takes all 11 out: the second nearest neighbour is as far up as the
    # nearest, or the partner is not near.
    assert not blobs & hits
    assert found.page_only >= 4 + 4 + 3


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
    assert off.page_flagged > 100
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
    assert reading.version == 3 and reading.use == "judge" and reading.use_reason
    assert READINGS["stray_pixels"].version == 3
    d = reading.details
    assert d["flagged"] == found.flagged == d["bright"] + d["dark"]
    assert d["pixels_tested"] == found.tested == 254 * 254
    # The page's number is 4.2563e-6 of the 254 x 254 pixels tested, and the isolated share of it
    # (0.665) is what the reading expects.
    assert d["expected_past_the_page_test_from_noise_alone"] == pytest.approx(
        254 * 254 * 4.2563e-6, rel=1e-4
    )
    assert d["expected_from_noise_alone"] == pytest.approx(254 * 254 * 4.2563e-6 * 0.665, rel=1e-4)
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
    # 18644 pixels at 4.2563e-6 is 0.0794 past the page's test, of which 0.665 is isolated.
    assert "honest noise alone gives about 0.053" in line and "touch another" in line
    assert line.endswith("0 more pass only the page's test and are not counted")
    assert any(s.strip().startswith("stray_pixels:") for s in text.splitlines())
    report = json.loads(out.read_text())
    assert report["stray_pixels"]["flagged"] == 3
    assert {(p["x"], p["y"]) for p in report["stray_pixels"]["pixels"]} == {
        (10, 10),
        (60, 50),
        (100, 80),
    }
    reading = next(r for r in report["results"] if r["name"] == "stray_pixels")
    assert reading["value"] == 3 / 18644


def test_the_line_names_the_checks_that_failed_and_a_picture_without_a_window():
    pixels = np.random.default_rng(12).standard_normal((1500, 1500)) * 4 + 100
    image, found, reading = analysed(pixels)
    line = stray_line(found, reading)
    assert "may be wrong" in line and "(more_than_noise_alone)" in line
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
    # One site in three along each axis, so that no two flagged pixels touch and isolation keeps
    # every one: 100 rows and 166 columns of them.
    sites = rg.choice(100 * 166, strayimage.MAX_RINGS + 50, replace=False)
    ys, xs = np.divmod(sites, 166)
    pixels[1 + 3 * ys, 1 + 3 * xs] = 255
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


def test_the_stray_map_with_a_reference_shows_the_pixels_added_and_the_title_says_so(
    tmp_path, monkeypatch
):
    test, _ = stray_picture(tmp_path / "t.npy")
    ref = write_npy(tmp_path / "r.npy", eight_bit(np.full((120, 160), 100.0)))
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    drawn = drawn_text(monkeypatch)
    assert main([test, "--stray-map", str(a)]) == 0
    alone = [s for s in drawn if s.startswith("stray pixels")]
    drawn.clear()
    assert main([test, "--reference", ref, "--stray-map", str(b)]) == 0
    with_reference = [s for s in drawn if s.startswith("stray pixels")]
    assert alone and not any("added" in s for s in alone)
    assert len(with_reference) == 1 and "stray pixels added to the reference: " in with_reference[0]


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
    # strays: 71 pixels pass the page's test among 10 million, over the 63 the page's number
    # allows, and 29 of them are isolated.
    pixels = eight_bit(128 + 0.7 * np.random.default_rng(31).standard_normal((3200, 3200)))
    _, found, reading = analysed(pixels)
    nominal = found.expected_page
    assert found.page_flagged > nominal + 3 * math.sqrt(nominal)  # more than the page's number
    assert found.page_expected_at_bar > 4 * nominal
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


# ---------- isolation: single, pair, and what is lost, worked by hand on small windows ----------
#
# Every picture below is flat at 0 or 8 with a few planted values, read with sigma 1 (the bar of
# the page's test is 5 x 0.9715 = 4.8575). A pixel on its own side has v, its eight neighbours
# put in order on that side have the most extreme t and the second s, and the window's median is
# m, which is the fifth of the eight neighbours when v is above them all.


def hand(size=(7, 7), base=0.0, **planted_values):
    """A flat array with values put in at (row, column), keys written `p33=10` for (3, 3)."""
    a = np.full(size, float(base))
    for key, value in planted_values.items():
        a[int(key[1]), int(key[2])] = value
    return a


def read_by_hand(a, sigma=1.0, invalid=None, isolate=True):
    invalid = np.zeros(a.shape, bool) if invalid is None else invalid
    return find_strays(a, invalid, sigma, None, None, 1.0, isolate=isolate)


def test_a_lone_pixel_is_single_and_a_dark_one_is_turned_round_to_the_same_rule():
    # v = 10 on zeros: m = 0, r = 10 > 4.8575; t = s = 0, so v - t = 10 > 3 and v - s = 10 > 0.
    found = read_by_hand(hand(p33=10))
    assert spots(found) == {(3, 3)} and found.page_only == 0
    assert found.residual.tolist() == [10.0] and found.bright == 1
    # The same pixel at -10 is, on its own side, v = 10 over neighbours at 0.
    found = read_by_hand(hand(p33=-10))
    assert spots(found) == {(3, 3)} and found.residual.tolist() == [-10.0] and found.dark == 1


def test_a_bright_and_a_dark_pixel_side_by_side_are_two_singles_not_a_pair():
    # On the bright pixel's side the dark neighbour (-9) is the lowest, so t = s = 0 and
    # v - t = 10. On the dark pixel's side it is v = 9 and the bright one is at -10.
    found = read_by_hand(hand(p33=10, p34=-9))
    assert spots(found) == {(3, 3), (3, 4)} and found.page_only == 0
    assert (found.bright, found.dark) == (1, 1)


@pytest.mark.parametrize(
    ("t", "flagged"), [(8.0, True), (9.0, True), (9.5, True), (10.0, False), (11.0, False)]
)
def test_a_single_pixel_must_stand_more_than_3_sigma_above_its_nearest_neighbour(t, flagged):
    # Neighbours at 8 and one at t; v = 13: the median of nine is 8, r = 5 > 4.8575. The gap is
    # v - t = 13 - t, over 3 for t = 8, 9 and 9.5 and exactly 3 at t = 10 (not over). The neighbour
    # at t has r = t - 8, at most 3, under the bar, so it is no partner either.
    found = read_by_hand(hand(base=8.0, p33=13, p34=t))
    assert (spots(found) == {(3, 3)}) is flagged
    assert found.page_only == (0 if flagged else 1)


@pytest.mark.parametrize(("t", "flagged"), [(13.0, True), (14.0, False), (15.0, False)])
def test_the_3_sigma_is_in_the_sigma_of_the_picture(t, flagged):
    # Sigma 2: the bar is 9.715 and the gap 6. v = 20 over 8: r = 12. v - t = 20 - t is over 6
    # at t = 13 (7) and not at 14 (exactly 6) or 15.
    found = read_by_hand(hand(base=8.0, p33=20, p34=t), sigma=2.0)
    assert (spots(found) == {(3, 3)}) is flagged


def test_a_pixel_under_the_page_s_bar_is_not_looked_at_whatever_its_neighbours_are():
    found = read_by_hand(hand(base=8.0, p33=12))  # r = 4 is under 4.8575
    assert found.flagged == 0 and found.page_only == 0


@pytest.mark.parametrize(
    ("second", "flagged"), [(0.0, True), (3.0, True), (3.9, True), (4.0, False), (6.0, False)]
)
def test_the_second_nearest_neighbour_must_be_under_a_third_of_the_way_up(second, flagged):
    # v = 12 on zeros with two neighbours at `second`: t = s, the window's median is 0 and
    # r = 12. The gap v - s = 12 - s must pass 2 (s - m) = 2 s, which it does only under 4.
    # (v - t > 3 sigma holds all the way.) A pixel on the slope of an edge or in a corner of
    # the scene has company on its own side.
    found = read_by_hand(hand(p33=12, p32=second, p34=second))
    assert (spots(found) == {(3, 3)}) is flagged
    assert (found.page_only == 0) is flagged


@pytest.mark.parametrize(
    ("v", "flagged"), [(20.0, False), (30.0, False), (31.0, True), (40.0, True)]
)
def test_a_bump_at_the_foot_of_a_step_has_to_clear_twice_the_step_to_count(v, flagged):
    # A step of 10 with the pixel on the low side beside it: five neighbours at 0, three at 10.
    # m = 0 (five of nine are at or under it), t = s = 10, so v - s = v - 10 must pass
    # 2 (s - m) = 20: v over 30.
    a = np.zeros((7, 9))
    a[:, 4:] = 10
    a[3, 3] = v
    found = read_by_hand(a)
    assert (spots(found) == {(3, 3)}) is flagged
    assert found.page_only == (0 if flagged else 1)


def test_a_pair_is_two_touching_pixels_each_the_other_s_most_extreme_neighbour():
    # v = 10 beside p = 9 on zeros. For v: t = 9, v - t = 1 (not single); s = 0, v - s = 10 > 3
    # and > 2 (0 - 0). For p: t = 10, s = 0, v - s = 9. Each is near and the other's top.
    found = read_by_hand(hand(p33=10, p34=9))
    assert spots(found) == {(3, 3), (3, 4)} and found.page_only == 0
    assert sorted(found.residual.tolist()) == [9.0, 10.0]
    assert found.touching == 2


def test_a_row_of_three_has_a_middle_that_is_not_near_and_all_three_are_lost():
    # The middle pixel has two neighbours at its own height: s = 9, v - s = 0. The end pixels
    # are near (s = 0) but their top neighbour is the middle one, which is not near. The page's
    # test passes all three (three of nine at most are up, so the median is 0).
    found = read_by_hand(hand(size=(7, 9), p33=10, p34=9, p35=9))
    assert found.flagged == 0 and found.page_only == 3


def test_the_page_s_test_alone_flags_the_row_of_three_when_isolation_is_off():
    found = read_by_hand(hand(size=(7, 9), p33=10, p34=9, p35=9), isolate=False)
    assert spots(found) == {(3, 3), (3, 4), (3, 5)} and found.page_only == 0
    assert found.isolated is False
    # Without isolation the share kept is 1 and the expected count is the page's.
    assert found.expected == pytest.approx(found.expected_page)


def test_a_square_of_four_and_the_corners_of_a_block_of_nine_are_lost():
    # Four up in a window of nine: the median is 0 and r = 10 for each of the four; each has three
    # neighbours as high, so v - s = 0. A block of nine: the corners have four up in their
    # window (r = 10), the sides six (r = 0) and the centre nine (r = 0).
    found = read_by_hand(hand(p33=10, p34=10, p43=10, p44=10))
    assert found.flagged == 0 and found.page_only == 4
    block = hand(size=(9, 9))
    block[3:6, 3:6] = 10
    found = read_by_hand(block)
    assert found.flagged == 0 and found.page_only == 4


def test_a_pair_whose_partner_is_not_tested_is_not_a_pair():
    # v = 10 at (3, 3) with p = 9 at (3, 4) and a hole at (3, 5): the hole is in p's window
    # (columns 3 to 5) but not in v's (2 to 4), so p is not tested, is not near, and v, whose top
    # neighbour is p, is lost; it still passes the page's test.
    a = hand(size=(7, 9), p33=10, p34=9)
    hole = np.zeros(a.shape, bool)
    hole[3, 5] = True
    found = read_by_hand(a, invalid=hole)
    assert found.flagged == 0 and found.page_only == 1
    # A partner in the first row is not tested either: v = 10 at (1, 1) and 9 at (0, 1).
    found = read_by_hand(hand(p11=10, p01=9))
    assert found.flagged == 0 and found.page_only == 1


# ---------- the expected number for the new rule ----------


def test_the_isolated_share_is_the_integral_of_the_rule_over_the_pixel():
    # P(the page's test and the isolation) = 2 integral of phi(v) P(... | v) dv, found by drawing
    # the eight neighbours at each of 111 values of v, 40,000 draws each; the 2 is the mirror
    # case, and a pair needs two such pixels side by side (about 1e-11) and is left out.
    rg = np.random.default_rng(2)
    vs = np.linspace(3.5, 9.0, 111)
    phi = np.exp(-vs * vs / 2) / math.sqrt(2 * math.pi)
    page = np.empty(vs.size)
    both = np.empty(vs.size)
    for i, v in enumerate(vs):
        around = np.sort(rg.standard_normal((40_000, 8)), axis=1)
        window = np.sort(np.concatenate([around, np.full((40_000, 1), v)], axis=1), axis=1)
        m = window[:, 4]
        t, s = around[:, -1], around[:, -2]
        passes = v - m > 5 * RESIDUAL_SPREAD
        page[i] = passes.mean()
        both[i] = (passes & (v - t > 3) & (v - s > 2 * (s - m))).mean()
    step = vs[1] - vs[0]
    page_rate = 2 * float(np.sum(phi * page) * step)
    rate = 2 * float(np.sum(phi * both) * step)
    assert page_rate == pytest.approx(4.2e-6, rel=0.05)  # the page's simulation; the formula 4.26
    assert rate / page_rate == pytest.approx(ISOLATED_SHARE, rel=0.03)
    assert rate == pytest.approx(2.8e-6, rel=0.05)


def test_one_window_through_the_rule_and_through_the_code_agree_on_random_neighbours():
    rg = np.random.default_rng(8)
    seen = 0
    for _ in range(400):
        around = np.round(rg.standard_normal(8) * 2.5, 1)
        v = float(np.round(rg.uniform(4.0, 12.0), 1))
        a = np.zeros((5, 5))
        a[1:4, 1:4] = np.insert(around, 4, v).reshape(3, 3)
        found = find_strays(a, np.zeros(a.shape, bool), 1.0, None, None, 1.0)
        ordered = np.sort(around)
        m = np.sort(np.append(around, v))[4]
        t, s = ordered[-1], ordered[-2]
        page = v - m > 5 * RESIDUAL_SPREAD
        near = page and v - s > 3 and v - s > 2 * (s - m)
        single = near and v - t > 3
        flagged = (2, 2) in spots(found)
        seen += single
        assert flagged or not single  # a single pixel is always flagged
        assert flagged <= near  # and a pixel that is not even near never is
    assert seen > 20


def test_white_noise_gives_the_new_rule_about_two_thirds_of_the_page_s_flags():
    rg = np.random.default_rng(11)
    shape = (2000, 2000)
    flagged = page = tested = 0
    for _ in range(6):
        found = find_strays(rg.standard_normal(shape), np.zeros(shape, bool), 1.0)
        flagged, page, tested = (
            flagged + found.flagged,
            page + found.page_flagged,
            tested + found.tested,
        )
    assert tested == 6 * 1998 * 1998
    want_page = tested * chance_rate(5)
    assert abs(page - want_page) < POISSON * math.sqrt(want_page)
    want = tested * chance_rate(5) * ISOLATED_SHARE
    assert abs(flagged - want) < POISSON * math.sqrt(want)
    assert found.expected == pytest.approx(found.tested * chance_rate(5) * ISOLATED_SHARE)


# ---------- the check that strays outnumber the other marks ----------


@pytest.mark.parametrize(
    ("flagged", "page_only", "passes"),
    [
        (0, 10, True),
        (0, 11, False),
        (10, 11, False),
        (11, 11, True),
        (12, 11, True),
        (20, 10, True),
    ],
)
def test_pixels_past_only_the_page_s_test_fail_the_check_when_they_outnumber_the_strays_and_chance(
    flagged, page_only, passes
):
    # A million pixels tested: the page's number is 1e6 x 4.2563e-6 = 4.2563, its root 2.063, and
    # three roots more is 10.446, so 11 pixels past only the page's test are beyond chance and 10
    # are not. They must outnumber the flagged ones too: 11 against 10 fails, 11 against 11 not.
    base = find_strays(np.zeros((6, 6)), np.zeros((6, 6), bool), 1.0)
    found = replace(
        base,
        ys=np.arange(flagged),
        xs=np.arange(flagged),
        residual=np.ones(flagged),
        sigma=np.ones(flagged),
        page_only=page_only,
        tested=1_000_000,
        page_expected_at_bar=0.0,
    )
    image = from_array(np.zeros((6, 6)), transfer="linear", white=1.0)
    c = check(stray_module.stray_reading(found, image), "strays_outnumber_other_marks")
    assert c.passed is passes and c.value == page_only
    assert "10.4" in c.note
    for word in ("corners", "thin lines", "text", "blobs of three or more"):
        assert word in c.note


def test_a_scene_of_one_pixel_lines_fails_the_check_and_marks_none_of_them():
    shape = (256, 256)
    rg = np.random.default_rng(4)
    base = 100 + 3 * rg.standard_normal(shape)
    base[16:250:16, :] += 80  # one pixel lines, as mortar: 15 of them, 256 pixels each
    _, found, reading = analysed(eight_bit(base))
    c = check(reading, "strays_outnumber_other_marks")
    # Each line pixel has two neighbours on the line, so none is single or a pair; 254 of each
    # line pass the page's test (not the two at the borders). Chance gives about 0.7.
    assert not c.passed and found.page_only >= 15 * 254 - 5
    assert reading.details["pixels_passing_only_the_page_test"] == found.page_only
    assert found.flagged <= 4
    # Marked, listed and counted are the same pixels: the others are in the details alone.
    block = stray_block(found, from_array(eight_bit(base), transfer="srgb"))
    assert block["flagged"] == found.flagged == len(block["pixels"])
    assert block["pixels_passing_only_the_page_test"] == found.page_only


def test_planted_pictures_and_white_noise_pass_the_check_on_other_marks():
    for density in (0.01, 0.05):
        _, pixels, _ = salt_and_pepper(density, seed=15, shape=(512, 512))
        _, found, reading = analysed(pixels)
        assert check(reading, "strays_outnumber_other_marks").passed, (density, found.page_only)
    noise = np.random.default_rng(3).standard_normal((1500, 1500)) * 4 + 100
    assert check(analysed(noise)[2], "strays_outnumber_other_marks").passed


# ---------- with a reference: the page's test on the aligned difference ----------


def textured(shape=(120, 160), seed=3):
    """A scene with texture to align on, in 8-bit steps."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rg = np.random.default_rng(seed)
    scene = 110 + 40 * np.sin(xx / 7.0) * np.cos(yy / 5.0) + 6 * rg.standard_normal(shape)
    return scene


def compared(added_values, seed=5, shape=(120, 160), noise=2.0):
    """A reference, and a test picture that is the reference plus noise of `noise` levels and the
    values of `added_values` ({(row, column): value}) put in; both in 8 bits."""
    from noise_analyzer.compare import compare_all

    scene = textured(shape)
    reference = eight_bit(scene)
    test = scene + noise * np.random.default_rng(seed).standard_normal(shape)
    test = eight_bit(test).astype(np.float64)
    for (y, x), value in added_values.items():
        test[y, x] = value
    pictures = (test.astype(np.uint8), reference)
    images = [from_array(p, transfer="srgb") for p in pictures]
    return compare_all(images[0], images[1]), images


def test_the_page_s_test_on_the_difference_flags_what_the_test_added_and_needs_no_isolation():
    spots_added = {(40, 50): 255, (80, 100): 0}
    row = {(60, 30): 255, (60, 31): 255, (60, 32): 255}  # three in a row: lost by isolation
    both, images = compared({**spots_added, **row})
    found = both.difference_map.strays
    # The aligned difference y - g x_s - b has the spots as its only large values: gain 1,
    # offset 0 and no shift, up to the noise of 2 levels, so the bar is 4.8575 x about 2.8.
    assert found is not None and found.isolated is False
    assert found.page_only == 0
    want = set(spots_added) | set(row)
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    assert result.value == pytest.approx(found.flagged / found.tested)
    assert result.unit == "fraction" and result.version == 3 and result.use == "judge"
    # In the test picture's own places: the difference starts where the resampling kernel's
    # margin ends, so its own places are that many rows and columns less.
    in_picture = both.difference_map.strays_in_picture()
    assert in_picture is not None and want <= spots(in_picture)
    assert found.flagged <= len(want) + 2
    assert spots(in_picture) == {
        (y + both.difference_map.row0, x + both.difference_map.column0) for y, x in spots(found)
    }
    # The same row, seen as the test picture alone, is not stray: it has company.
    analysis = analyze_all(images[0])
    assert not set(row) & spots(analysis.stray)


def test_the_added_reading_carries_the_checks_that_make_the_difference_valid_and_its_blind_spots():
    both, _ = compared({(40, 50): 255})
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    names = [c.name for c in result.checks]
    assert [n for n in names if n in ("few_pixels_left_out", "shift_measured", "gain_known")] == [
        "few_pixels_left_out",
        "shift_measured",
        "gain_known",
    ]
    assert "has_3x3_window" in names and "more_than_noise_alone" in names
    assert "strays_outnumber_other_marks" not in names
    text = " ".join(result.blind_spots)
    for word in ("shift", "moved", "noise in the reference", "clipping"):
        assert word in text
    # They are the checks under the three parts of the difference, first and unchanged.
    part = next(r for r in both.results if r.name == "difference_unrelated")
    assert names[: len(part.checks)] == [c.name for c in part.checks]


def test_an_unchanged_copy_has_no_added_pixels_and_a_reading_of_zero():
    both, _ = compared({}, noise=0.0)
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    assert result.value == 0 and both.difference_map.strays.flagged == 0


def test_the_report_lists_the_added_pixels_in_the_test_pictures_places_and_the_reading_by_name(
    tmp_path,
):
    scene = textured()
    ref = write_npy(tmp_path / "r.npy", eight_bit(scene))
    test = eight_bit(scene + 2 * np.random.default_rng(5).standard_normal(scene.shape))
    test[40, 50], test[80, 100] = 255, 0
    path = write_npy(tmp_path / "t.npy", test)
    out = tmp_path / "r.json"
    assert main([path, "--reference", ref, "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    block = report["comparison"]["difference_map"]["stray_pixels_added"]
    places_listed = {(p["x"], p["y"]) for p in block["pixels"]}
    assert {(50, 40), (100, 80)} <= places_listed
    assert block["flagged"] == len(block["pixels"]) and block["in_8bit_factor"] == 255
    names = [r["name"] for r in report["comparison"]["results"]]
    assert "stray_pixels_added" in names
    entry = report["comparison"]["results"][names.index("stray_pixels_added")]
    assert entry["version"] == 3 and entry["value"] == block["flagged"] / block["pixels_tested"]
    assert READINGS["stray_pixels_added"].version == 3


def test_pairs_with_a_reference_carry_the_added_pixels_too():
    from noise_analyzer.pairs import analyze_pairs

    scene = textured()
    test = eight_bit(scene + 2 * np.random.default_rng(5).standard_normal(scene.shape))
    test[40, 50] = 255
    reports = list(analyze_pairs([(test, eight_bit(scene))]))
    block = reports[0].report["comparison"]["difference_map"]["stray_pixels_added"]
    assert (50, 40) in {(p["x"], p["y"]) for p in block["pixels"]}


def test_the_expected_number_at_the_bar_is_the_page_s_times_the_isolated_share():
    flat = np.random.default_rng(1).standard_normal((300, 300))
    none = np.zeros(flat.shape, bool)
    found = find_strays(flat, none, 1.0)
    plain = find_strays(flat, none, 1.0, isolate=False)
    # Sigma 1 for the whole picture and no scatter of a window's reading: the bar is 4.8575 and the
    # number expected is the chance of the formula for each pixel tested.
    assert found.page_expected_at_bar == pytest.approx(found.tested * chance_rate(5))
    assert found.expected_at_bar == pytest.approx(found.page_expected_at_bar * ISOLATED_SHARE)
    assert plain.expected_at_bar == pytest.approx(plain.page_expected_at_bar)
    assert plain.expected == pytest.approx(plain.expected_page)


def test_the_title_says_how_many_more_pass_only_the_page_s_test(tmp_path, monkeypatch):
    pixels = eight_bit(100 + 3 * np.random.default_rng(2).standard_normal((120, 160)))
    pixels[60, 20:140] = 200  # a line: 118 of its pixels have a full window and pass the test
    path = write_npy(tmp_path / "t.npy", pixels)
    _, found, _ = analysed(pixels)
    drawn = drawn_text(monkeypatch)
    assert main([path, "--stray-map", str(tmp_path / "s.png")]) == 0
    want = f"{found.page_only} more pass only the page's test and are not marked"
    assert found.page_only >= 100 and any(want in s for s in drawn)


def test_a_pixel_with_no_value_in_the_test_picture_is_no_difference_and_is_not_flagged():
    from noise_analyzer.compare import compare_all

    scene = textured()
    test = np.rint(scene + 2 * np.random.default_rng(5).standard_normal(scene.shape))
    test[60, 70] = np.nan
    both = compare_all(
        from_array(test, transfer="srgb", white=255.0),
        from_array(eight_bit(scene), transfer="srgb"),
    )
    found = both.difference_map.strays
    # The hole is not a pixel of the difference; the nine pixels whose window holds it are left out.
    assert found is not None and found.left_out_invalid == 9
    row, column = both.difference_map.row0, both.difference_map.column0
    assert not {(y, x) for y in range(59, 62) for x in range(69, 72)} & {
        (y + row, x + column) for y, x in spots(found)
    }


def test_with_an_identical_reference_the_map_shows_no_pixel_though_the_picture_has_strays(
    tmp_path, monkeypatch
):
    test, pixels = stray_picture(tmp_path / "t.npy")
    same = write_npy(tmp_path / "r.npy", pixels)
    drawn = drawn_text(monkeypatch)
    assert main([test, "--reference", same, "--stray-map", str(tmp_path / "s.png")]) == 0
    titles = [s for s in drawn if s.startswith("stray pixels added")]
    assert len(titles) == 1 and "0 pixels flagged" in titles[0]


# ---------- the stored step of the difference, and the detail the difference holds ----------


def smooth8(shape, seed=3, noise=6.0):
    """A scene in 8 bits with noise; `shape` rows and columns."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    scene = 110 + 40 * np.sin(xx / 7.0) * np.cos(yy / 5.0)
    return eight_bit(scene + noise * np.random.default_rng(seed).standard_normal(shape))


PLACES = [(60, 70), (150, 200), (230, 350), (300, 500), (90, 410)]


def case_one_stray_on_a_clean_scene():
    x = smooth8((400, 600), noise=0.0)
    y = x.copy()
    y[60, 70] = 255
    return y, x, PLACES[:1]


def case_one_level_changes_on_one_percent():
    x = smooth8((400, 600))
    changed = np.random.default_rng(4).random(x.shape) < 0.01
    return eight_bit(x + changed * 1.0), x, []


def case_a_picture_of_a_gain_of_0_02_and_an_offset():
    x = smooth8((400, 600))
    y = eight_bit(0.02 * x.astype(np.float64) + 100)
    y[60, 70] = 255
    return y, x, PLACES[:1]


def case_flat_against_flat_with_five_spikes():
    x = np.full((400, 600), 90, np.uint8)
    y = x.copy()
    for place in PLACES:
        y[place] = 255
    return y, x, PLACES


@pytest.mark.parametrize(
    "case",
    [
        case_one_stray_on_a_clean_scene,
        case_one_level_changes_on_one_percent,
        case_a_picture_of_a_gain_of_0_02_and_an_offset,
        case_flat_against_flat_with_five_spikes,
    ],
)
def test_the_difference_is_read_on_the_stored_step_of_the_pictures_and_finds_what_was_planted(case):
    # The stored step of the difference is the larger of the two pictures' steps, 1/255 in each
    # case (the reference's times |g| is under it for the gain of 0.02), so the floor of the bar
    # is half a level and the rounding of 8-bit values is never a stray. Without it a float
    # difference reads no grid: the floor falls to a millionth, or to half a spike when the
    # picture's few levels are read as a grid of 165.
    from noise_analyzer.compare import compare_all

    y, x, planted_at = case()
    both = compare_all(from_array(y), from_array(x))
    found = both.difference_map.strays_in_picture()
    assert found.floor == pytest.approx(0.5 / 255)
    assert spots(found) == set(planted_at)


def test_a_step_read_from_two_levels_is_not_a_step_and_a_real_one_stays():
    from noise_analyzer.compare import _credible_step

    spiked = np.full((50, 50), 90, np.uint8)
    spiked[5, 5] = 255
    assert from_array(spiked).step == 165.0
    assert _credible_step(from_array(spiked)) == 1.0
    # 12-bit values stored in 16 bits: a step of 16 over many levels is read and kept.
    wide = (np.random.default_rng(1).integers(0, 200, (60, 60)) * 16).astype(np.uint16)
    assert from_array(wide).step == 16.0 and _credible_step(from_array(wide)) == 16.0


def test_the_details_give_the_pixels_the_resampling_margin_leaves_out():
    both, _ = compared({(40, 50): 255})
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    margin = both.difference_map.row0
    assert margin > 0
    assert result.details["resampling_margin_pixels_not_tested"] == 120 * 160 - (
        120 - 2 * margin
    ) * (160 - 2 * margin)


def fine_row(f, t, spread):
    return {"f": f, "transfer_over_gain": t, "spread": spread}


@pytest.mark.parametrize(
    ("rows", "passes"),
    [
        ([fine_row(0.1, 1.0, 0.01), fine_row(0.2, 0.95, 0.001)], True),  # off by 0.05, under 0.1
        ([fine_row(0.1, 1.0, 0.01), fine_row(0.2, 0.8, 0.1)], True),  # off by 0.2 but 2 scatters
        ([fine_row(0.1, 1.0, 0.01), fine_row(0.2, 0.8, 0.05)], False),  # 0.2 over 4 scatters
        ([fine_row(0.1, 1.0, 0.01), fine_row(0.2, 1.3, 0.05)], False),  # a gain of detail too
        ([fine_row(0.2, None, None), fine_row(0.3, 0.9, 0.01)], True),  # 0.1 is not more than 0.1
        ([fine_row(0.2, None, None)], False),  # no ring read
        ([], False),
        (None, False),
    ],
)
def test_the_detail_check_fails_when_a_ring_is_off_by_over_a_tenth_and_three_scatters(rows, passes):
    from noise_analyzer.stray import fine_detail_check

    c = fine_detail_check(rows)
    assert c.name == "fine_detail_kept" and c.passed is passes
    if not rows or all(r["transfer_over_gain"] is None for r in rows):
        assert "could not be checked" in c.note


def lines_and_dots():
    scene = np.full((400, 600), 100.0)
    for i in range(10, 390, 23):
        scene[i, 10:590] = 180
    for i in range(15, 590, 31):
        scene[40:350:9, i] = 30
    return scene


def blurred(a, sigma):
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None]
    gain = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.irfft2(np.fft.rfft2(a) * gain, s=a.shape)


def test_a_blurred_test_picture_leaves_its_lost_detail_in_the_difference_and_the_check_says_so():
    from noise_analyzer.compare import compare_all

    scene = lines_and_dots()
    x = eight_bit(scene)
    rg = np.random.default_rng(6)
    copy = eight_bit(scene + 1.5 * rg.standard_normal(scene.shape))
    soft = eight_bit(blurred(scene, 0.8) + 1.5 * rg.standard_normal(scene.shape))
    kept = compare_all(from_array(copy), from_array(x))
    lost = compare_all(from_array(soft), from_array(x))
    same = next(r for r in kept.results if r.name == "stray_pixels_added")
    blur = next(r for r in lost.results if r.name == "stray_pixels_added")
    assert check(same, "fine_detail_kept").passed and same.value < 1e-4
    # The blur turns lines and dots into flags that are no strays.
    assert not check(blur, "fine_detail_kept").passed
    assert blur.value > 0.005
    text = " ".join(blur.blind_spots)
    for word in ("blur", "sharpening", "denoising", "fine_detail_kept"):
        assert word in text


def test_the_added_reading_does_not_say_the_scene_is_gone_without_a_qualification():
    both, _ = compared({(40, 50): 255})
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    words = " ".join((*result.blind_spots, str(result.details)))
    assert "scene is gone" not in words and "mostly gone" in words
    block = both.difference_map
    from noise_analyzer.compare import map_block

    note = map_block(block, both.pair)["stray_pixels_added"]["note"]
    assert "scene is gone" not in note and "detail the test picture lost" in note


def test_the_blind_spots_name_the_coarse_step_the_spike_step_the_chain_and_the_reference_spike():
    own = " ".join(STRAY_BLIND_SPOTS)
    for words in (
        "coarse stored steps",
        "reads its stored step from the spikes",
        "rising values can all be flagged as a chain",
        "strays_outnumber_other_marks",
    ):
        assert words in own
    both, _ = compared({(40, 50): 255})
    added = " ".join(next(r for r in both.results if r.name == "stray_pixels_added").blind_spots)
    assert "cluster of rings" in added and "fraction of a pixel" in added


def test_three_in_a_row_with_rising_values_are_a_chain_and_all_flagged():
    # 5, 19, 20 on zeros, sigma 1. The 5 passes the page's test (r = 5 > 4.8575); its top
    # neighbour 19 is near: s = 5, 19 - 5 = 14 > 3 and 14 > 2 (5 - 0). The 19 has the 20 as its
    # top neighbour (gap 1, not single), which is near (s = 0). The 20 has the 19 as top. All
    # three are flagged, though the 19 is not the 5's partner by choice of the 5: the end pixel
    # is the 19's second neighbour and not its top.
    found = read_by_hand(hand(size=(7, 9), p33=5, p34=19, p35=20))
    assert spots(found) == {(3, 3), (3, 4), (3, 5)}


# ---------- where a stray cannot show: the blind share and strays_would_show ----------


def window_of(neighbours, value=None):
    """A 3 x 3 picture with the eight `neighbours` round its middle pixel `value` (all left
    in the order of np.nditer over the ring, which does not matter to the rule)."""
    ring = list(neighbours)
    pic = np.zeros((3, 3))
    for (dy, dx), v in zip(stray_module._AROUND, ring, strict=True):
        pic[dy, dx] = v
    pic[1, 1] = 0.0 if value is None else value
    return pic


def blind_of(neighbours, sigma=1.0, value=0.0):
    pic = window_of(neighbours, value=value)
    # the height asked about is 10 sigma, in the units of the picture, over the pixel as it is
    return stray_module.blind_sides(pic, np.ones((1, 1), bool), sigma, reach=10 * sigma)[0]


@pytest.mark.parametrize(
    "neighbours, sigma, value, blind_sides_expected",
    [
        # flat: h = max(4.8575, 0 + 3, 0) = 4.86 sigma on both sides, far under 10
        ([0, 0, 0, 0, 0, 0, 0, 0], 1.0, 0.0, 0),
        # one neighbour 9 up: bright t - m + 3 = 12 > 10; dark side is flat, h = 4.86
        ([0, 0, 0, 0, 0, 0, 0, 9], 1.0, 0.0, 1),
        # the same neighbour 7 up: t - m + 3 = 10 exactly. A stray of 10 lands on m + h, which
        # is not flagged (it has to be over), so a stray of the asked height is missed: blind
        ([0, 0, 0, 0, 0, 0, 0, 7], 1.0, 0.0, 1),
        ([0, 0, 0, 0, 0, 0, 0, 6.99], 1.0, 0.0, 0),
        # the same tie on the dark side: one neighbour 7 down
        ([0, 0, 0, 0, 0, 0, 0, -7], 1.0, 0.0, 1),
        ([0, 0, 0, 0, 0, 0, 0, -6.99], 1.0, 0.0, 0),
        ([0, 0, 0, 0, 0, 0, 0, 7.01], 1.0, 0.0, 1),
        # three neighbours 3.5 up: s = n7 = 3.5, m = n5 = 0, 3 (s - m) = 10.5 > 10 bright only
        ([0, 0, 0, 0, 0, 3.5, 3.5, 3.5], 1.0, 0.0, 1),
        # a mirror of it on the dark side, the pixel at 3.5: m = n4 = 3.5, s = n2 = 0, and
        # 3 (m - s) = 10.5 over the 10 that the pixel has to fall
        ([0, 0, 0, 3.5, 3.5, 3.5, 3.5, 3.5], 1.0, 3.5, 1),
        # a ramp 1 .. 8, the pixel at 5: both sides need 6 sigma, 10 is asked; blind when sigma
        # is 0.5 (6 > 5 on the bright side, 6 > 4 on the dark side), not at 1
        ([1, 2, 3, 4, 5, 6, 7, 8], 1.0, 5.0, 0),
        ([1, 2, 3, 4, 5, 6, 7, 8], 0.5, 5.0, 2),
        # a ramp of step 1.5, the pixel half way between m = 7.5 and 6: both sides need
        # max(4.5 + 3, 3 x 3) = 9 sigma against 9.25 asked, which is not blind; taking m one
        # place off on either side would give 13.5
        ([1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12], 1.0, 6.75, 0),
        # the gap is 3 sigma, not 3: t - m = 14.01 at sigma 2 gives 14.01 + 6 = 20.01 > 20
        ([0, 0, 0, 0, 0, 0, 0, 14.01], 2.0, 0.0, 1),
        ([0, 0, 0, 0, 0, 0, 0, 13.99], 2.0, 0.0, 0),
        # the pixel's own value enters: the same neighbours, the pixel 3 up needs 13 over m
        # to be 10 higher, which h = 12 does not reach, and 3 down needs 7, which it does
        ([0, 0, 0, 0, 0, 0, 0, 9], 1.0, 3.0, 0),
        ([0, 0, 0, 0, 0, 0, 0, 9], 1.0, -3.0, 1),
        # in flat neighbours a pixel already 5.2 over m cannot fall 10 and land 4.86 under it:
        # the dark side is hidden (10 - 5.2 = 4.8 < 4.8575), at 5.1 it is not (4.9)
        ([0, 0, 0, 0, 0, 0, 0, 0], 1.0, 5.2, 1),
        ([0, 0, 0, 0, 0, 0, 0, 0], 1.0, 5.1, 0),
        ([0, 0, 0, 0, 0, 0, 0, 0], 1.0, -5.2, 1),
    ],
)
def test_a_stray_has_to_stand_h_above_the_median_and_h_over_the_reach_is_blind(
    neighbours, sigma, value, blind_sides_expected
):
    assert blind_of(neighbours, sigma, value) == blind_sides_expected


@pytest.mark.parametrize(
    "neighbours",
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 9],
        [0, 0, 0, 0, 0, 3.5, 3.5, 3.5],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [-4, -2, 0, 1, 2, 3, 5, 7],
    ],
)
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_stray_just_over_m_plus_h_is_flagged_and_just_under_it_is_not(neighbours, side):
    """h from the module text, worked out here by hand from the neighbours sorted on the side:
    the pixel itself is on top, so m is the fifth smallest of the eight."""
    sigma = 1.0
    turned = sorted(side * v for v in neighbours)
    m, s, t = turned[4], turned[6], turned[7]
    h = max(5 * RESIDUAL_SPREAD * sigma, t - m + 3 * sigma, 3 * (s - m))
    flagged = []
    for value in (m + h + 0.02, m + h - 0.02):
        pic = window_of(neighbours, value=side * value)
        found = find_strays(pic, np.zeros((3, 3), bool), sigma, None, 1e-9, 1.0)
        flagged.append(found.flagged)
    assert flagged == [1, 0]


def test_the_sorting_network_puts_eight_values_in_order():
    rg = np.random.default_rng(3)
    bits = np.array([[(n >> i) & 1 for i in range(8)] for n in range(256)], float)
    for table in (bits, rg.standard_normal((500, 8))):
        out = stray_module._sorted_around([table[:, i] for i in range(8)])
        assert np.array_equal(np.stack(out, axis=1), np.sort(table, axis=1))


def test_white_noise_has_a_blind_share_near_the_maths_and_passes_the_check():
    # in pure noise of 3 levels a stray of 40 levels (13 sigma) is blind only where the
    # neighbours spread over 10 sigma (t - m > 10 sigma) or lean (s - m > 4.3 sigma): of the
    # order of 1e-8 of the pixels, far under the allowed 5%
    rg = np.random.default_rng(7)
    y = eight_bit(120 + 3 * rg.standard_normal((400, 500)))
    _, found, result = analysed(y)
    assert found.blind_share is not None and found.blind_share < 5e-4
    assert found.blind_left_out == 0
    assert check(result, "strays_would_show").passed
    assert result.details["blind_share_at_40_levels"] == found.blind_share
    assert result.details["blind_stray_height_in_levels"] == stray_module.BLIND_LEVELS == 40.0


def text_like_marks(n, gap=18, seed=3):
    """Rows of small random 7 x 5 marks, dark on a flat grey, as text or a code is."""
    rg = np.random.default_rng(seed)
    out = np.full((n, n), 120.0)
    for top in range(20, n - 30, gap):
        left = 20
        while left < n - 30:
            bits = rg.random((7, 5)) < 0.5
            out[top : top + 7, left : left + 5] = np.where(bits, 40.0, 120.0)
            left += int(rg.choice([6, 6, 6, 7, 12]))
    return out


@pytest.mark.parametrize("gap, least", [(12, 0.15), (18, 0.1), (30, 0.06)])
def test_text_like_marks_blind_the_places_round_them_and_fail_the_check(gap, least):
    # the sparser the rows, the smaller the share of the picture whose neighbours spread by 80
    # levels over a noise of 1 to 2: 19%, 13% and 8% measured
    noise = np.random.default_rng(1).standard_normal((320, 320))
    _, found, result = analysed(eight_bit(text_like_marks(320, gap) + 2 * noise))
    assert found.blind_share > least
    failed = check(result, "strays_would_show")
    assert not failed.passed and failed.value == found.blind_share
    assert "5%" in failed.note and "40 levels too bright or too dark" in failed.note
    assert f"hidden in {found.blind_share:.2%} of this picture" in failed.note


@pytest.mark.parametrize("blind, passes", [(1000, True), (1001, False)])
def test_the_check_allows_a_blind_share_of_5_percent_and_no_more(blind, passes):
    # 102 x 102 picture: 100 x 100 pixels tested, 20000 (pixel, side) pairs, 5% is 1000
    flat = np.full((102, 102), 128.0)
    found = find_strays(flat, np.zeros((102, 102), bool), 1.0, None, None, 255.0)
    assert found.tested == 10000 and found.blind == 0 and found.blind_left_out == 0
    found = replace(found, blind=blind)
    assert found.blind_share == blind / 20000
    assert stray_module._blind_check(found).passed == passes


def test_a_pixel_that_is_not_tested_is_not_counted_blind():
    pic = window_of([0, 0, 0, 0, 0, 0, 0, 9])
    one = np.ones((1, 1), bool)
    assert stray_module.blind_sides(pic, one, 1.0, reach=10.0) == (1, 0)
    assert stray_module.blind_sides(pic, ~one, 1.0, reach=10.0) == (0, 0)
    dark = window_of([-9, 0, 0, 0, 0, 0, 0, 0])
    assert stray_module.blind_sides(dark, one, 1.0, reach=10.0) == (1, 0)
    assert stray_module.blind_sides(dark, ~one, 1.0, reach=10.0) == (0, 0)


def test_with_no_isolation_asked_the_height_needed_is_the_pages_bar_alone():
    # h = 5 x 0.9715 sigma = 4.8575 sigma, so a stray of 40 levels is hidden everywhere at
    # sigma 8.24 levels and above and nowhere below (40 / 4.8575 = 8.234)
    flat = np.full((50, 50), 128.0)
    none = np.zeros(flat.shape, bool)
    for sigma, share in ((8.0, 0.0), (8.3, 1.0)):
        found = find_strays(flat, none, sigma, None, None, 255.0, isolate=False)
        assert found.blind_share == share, sigma
    # a step of 100 levels hides a stray beside it only when isolation is asked: with none the
    # bar of 4.9 levels is all that a pixel has to stand over
    step = np.where(np.arange(50)[None, :] < 25, 100.0, 200.0) + np.zeros((50, 1))
    assert find_strays(step, none, 1.0, None, None, 255.0, isolate=False).blind_share == 0.0
    assert find_strays(step, none, 1.0, None, None, 255.0, isolate=True).blind_share > 0.0


def test_a_pair_of_unknown_full_scale_has_no_blind_share_in_the_difference_reading():
    # float values above an assumed full scale of 1: levels of 255 mean nothing
    from noise_analyzer.compare import compare_all

    scene = textured((120, 160)).astype(float)
    test = scene + 2 * np.random.default_rng(5).standard_normal(scene.shape)
    pair = [from_array(p, transfer="linear") for p in (test, scene)]
    both = compare_all(pair[0], pair[1])
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    assert "strays_would_show" not in [c.name for c in result.checks]
    assert result.details["blind_share_at_40_levels"] is None
    assert "full scale" in str(result.details["blind_share_reason"])
    # and with 8-bit pictures the same reading has the check
    known, _ = compared({})
    result = next(r for r in known.results if r.name == "stray_pixels_added")
    assert "strays_would_show" in [c.name for c in result.checks]


def test_the_difference_reading_has_the_check_and_the_block_the_share_from_the_pages_bar():
    # a difference in fractions of full scale: noise of 10 levels of 255 puts the bar at 48.6
    # levels. A pixel is hidden when its own residual e plus 40 is under that, e < 8.6; e is the
    # pixel less the 5th smallest of its 8 neighbours (mean 0.15 sigma under, sd 1.08 sigma),
    # so the share hidden is Phi((8.6 + 1.5) / 10.8) = 0.825
    noise = np.random.default_rng(1).standard_normal((120, 120))
    usable = np.ones((120, 120), bool)
    loud = stray_module.added_strays(noise * 10 / 255, usable)
    assert loud.blind_share == pytest.approx(0.825, abs=0.02)
    result = stray_module.added_reading(loud, (), 255.0)
    check_ = check(result, "strays_would_show")
    assert not check_.passed and "40 levels too bright or too dark" in check_.note
    block = stray_module.added_block(loud, 255.0, 0, 0)
    assert block["blind_share_at_40_levels"] == loud.blind_share
    quiet = stray_module.added_strays(noise * 2 / 255, usable)
    assert quiet.blind_share == 0.0 and quiet.blind_left_out == 0
    # a difference is not clipped at a limit of its own: a part of it at 0.4 of full scale (the
    # working image holds it at 0.9, 40 levels being 0.157) leaves no side out
    high = noise * 2 / 255
    high[10:30, 10:30] += 0.4
    assert stray_module.added_strays(high, usable).blind_left_out == 0
    assert check(stray_module.added_reading(quiet, (), 255.0), "strays_would_show").passed
    # with the full scale unknown there is no share, and the details say why
    unknown = stray_module.added_strays(noise * 2 / 255, usable, scale_known=False)
    assert unknown.blind_share is None
    result = stray_module.added_reading(unknown, (), None)
    assert "strays_would_show" not in [c.name for c in result.checks]
    assert "full scale" in str(result.details["blind_share_reason"])
    assert result.details["blind_share_at_40_levels"] is None


def test_a_pixel_within_40_levels_of_a_limit_has_that_side_left_out_and_the_check_says_so():
    # 0 and 255 are the limits of an 8-bit picture. A stray of 40 on a pixel of 230 would be 270
    # and one on a pixel of 20 would be -20: those sides cannot be placed and are not counted.
    flat = np.full((52, 52), 128.0)
    flat[10:20, 10:20] = 230.0
    flat[30:40, 30:40] = 20.0
    found = find_strays(flat, np.zeros(flat.shape, bool), 1.0, None, None, 255.0)
    # every pixel of each 10 x 10 square has one side that cannot be placed: 2 x 100 pairs. The
    # edges of the squares are blind at sigma 1 (a step of 100 levels), and the share is the
    # blind pairs over the pairs that are left, 2 x 2500 - 200.
    assert found.blind_left_out == 200 and found.blind_pixels == 2500
    assert found.blind is not None and found.blind > 0
    assert found.blind_share == found.blind / (2 * 2500 - 200)
    note = stray_module._blind_check(found).note
    assert "200 (pixel, side) pairs within 40 levels of a limit" in note
    # with the limits not applied nothing is left out and the sides near a limit are counted
    free = find_strays(flat, np.zeros(flat.shape, bool), 1.0, None, None, 255.0, limits=False)
    assert free.blind_left_out == 0 and free.blind is not None and free.blind > found.blind
    # the same on a float picture whose full scale is 1: 0.157 is 40 levels, 0.9 is within it
    small = np.full((52, 52), 0.5)
    small[10:20, 10:20] = 0.9
    found = find_strays(small, np.zeros(small.shape, bool), 0.001, None, None, 1.0)
    assert found.blind_left_out == 100
    # a pixel exactly 40 levels from a limit can take a stray of 40 (it lands on the limit)
    edge = np.full((52, 52), 128.0)
    edge[10:20, 10:20] = 215.0
    edge[30:40, 30:40] = 40.0
    found = find_strays(edge, np.zeros(edge.shape, bool), 1.0, None, None, 255.0)
    assert found.blind_left_out == 0
    one_more = np.where(edge == 215.0, 215.5, np.where(edge == 40.0, 39.5, edge))
    found = find_strays(one_more, np.zeros(edge.shape, bool), 1.0, None, None, 255.0)
    assert found.blind_left_out == 200
    # the sides are counted for each side alone: a square near the top costs only its bright side
    top = np.full((52, 52), 128.0)
    top[10:20, 10:20] = 230.0
    found = find_strays(top, np.zeros(top.shape, bool), 1.0, None, None, 255.0)
    assert found.blind_left_out == 100
    # pixels that are not tested have no sides to leave out
    hidden = np.zeros(top.shape, bool)
    hidden[10:20, 10:20] = True
    found = find_strays(top, hidden, 1.0, None, None, 255.0)
    assert found.blind_left_out == 0
    # with the full scale unknown there is no share and the reason is in the details
    unknown = find_strays(
        flat, np.zeros(flat.shape, bool), 1.0, None, None, 255.0, scale_known=False
    )
    assert unknown.blind_share is None and "full scale" in str(unknown.blind_reason)


def test_the_blind_share_is_in_the_block_and_the_blind_spot_says_where_a_stray_cannot_show():
    rg = np.random.default_rng(9)
    y = eight_bit(120 + 6 * rg.standard_normal((200, 200)))
    image, found, _ = analysed(y)
    block = stray_block(found, image)
    assert block["blind_share_at_40_levels"] == found.blind_share
    assert block["blind_stray_height_in_levels"] == 40.0
    assert block["blind_sides_near_a_limit_not_counted"] == found.blind_left_out
    clipped = np.full((60, 60), 128.0)
    clipped[10:20, 10:20] = 230.0
    _, near, reading = analysed(clipped)
    assert near.blind_left_out == 100
    assert reading.details["blind_sides_near_a_limit_not_counted"] == 100
    spots = " ".join(STRAY_BLIND_SPOTS)
    assert "strays_would_show" in spots and "fine texture" in spots
    assert "where a stray cannot show" in spots


def test_a_stray_made_by_adding_40_to_a_pixel_is_found_where_the_blind_share_says():
    # The scene has 50 level edges every 24 and 18 pixels and a wave, on a noise of 8 levels, so
    # the bar of 38.9 levels is close to 40 and a pixel's own noise decides: it is hidden when
    # its own value over the window's median e plus 40 is under h. 40 is added to a pixel as it
    # is, up on every other place and down on the rest, and the share found is 1 - blind, the share
    # stated for the picture with its strays in (they nudge the noise level read by a little).
    rg = np.random.default_rng(11)
    n = 360
    yy, xx = np.mgrid[:n, :n]
    scene = 100 + 50 * ((xx // 24 + yy // 18) % 2) + 20 * np.sin(xx / 5.0) * np.cos(yy / 7.0)
    y = eight_bit(scene + 8 * rg.standard_normal(scene.shape))
    _, found, _ = analysed(y)
    # one place in every 12 x 12 cell, at random in the cell, so no lattice meets the scene's own
    places_ = [
        (r + int(rg.integers(0, 10)), c + int(rg.integers(0, 10)))
        for r in range(20, n - 32, 12)
        for c in range(20, n - 32, 12)
    ]
    z = y.astype(float)
    for k, (r, c) in enumerate(places_):
        z[r, c] += 40 if k % 2 == 0 else -40
    _, after, _ = analysed(np.clip(np.rint(z), 0, 255).astype(np.uint8))
    seen = set(zip(after.ys.tolist(), after.xs.tolist(), strict=True))
    share_found = sum(p in seen for p in places_) / len(places_)
    assert 0.3 < found.blind_share < 0.8
    assert share_found == pytest.approx(1 - after.blind_share, abs=0.05)


def test_the_blind_share_of_a_texture_of_whole_levels_is_the_share_tried_one_by_one():
    # With whole levels many pixels sit exactly at m + h, a place where a stray of the asked height
    # lands on the bar and is not flagged, so it counts as blind. The stated share is held against
    # the share of 40-level strays, 1 of 25 pixels at a time, that the search really misses.
    rg = np.random.default_rng(3)
    luma = np.round(128 + 12 * rg.normal(size=(120, 120)))
    none = np.zeros(luma.shape, bool)
    kw = dict(picture_sigma=2.13, step=1.0, white=255.0)
    missed = tried = 0
    for sign in (1, -1):
        for oy in range(5):
            for ox in range(5):
                moved = luma.copy()
                ys, xs = np.mgrid[1 + oy : 119 : 5, 1 + ox : 119 : 5]
                ys, xs = ys.ravel(), xs.ravel()
                moved[ys, xs] += sign * 40
                got = find_strays(moved, none, **kw)
                hit = np.zeros(luma.shape, bool)
                hit[got.ys, got.xs] = True
                use = (moved[ys, xs] <= 255) & (moved[ys, xs] >= 0)
                tried += int(use.sum())
                missed += int((use & ~hit[ys, xs]).sum())
    stated = find_strays(luma, none, **kw).blind_share
    # within a point: counting a pixel exactly at h as seen made it 2.2 points off here
    assert stated == pytest.approx(missed / tried, abs=0.01)


def test_the_blind_pairs_of_a_planted_picture_are_the_ones_counted_by_hand():
    # Flat zeros with sigma 1, so h = 4.8575 on both sides, and 10 asked. A pixel 6 over its
    # neighbours has its dark side hidden (needs 10 - 6 = 4 under m, less than 4.86), one 6 under
    # its bright side; one 4 over is not (needs 6 under); every other pair, among them those of
    # the neighbours, which see a 6 as t (h = 6 + 3 = 9 < 10), is found. 3 up and 2 down: 5.
    pic = np.zeros((20, 20))
    for y, x in ((4, 4), (4, 10), (4, 16)):
        pic[y, x] = 6.0
    for y, x in ((12, 5), (12, 14)):
        pic[y, x] = -6.0
    pic[16, 10] = 4.0
    ok = np.ones((18, 18), bool)
    assert stray_module.blind_sides(pic, ok, 1.0, reach=10.0) == (5, 0)
    # and with the reach 4.5 over the one at 4 (needs 0.5 under m): a pixel 4 over is hidden
    # only where 4.5 - 4 < 4.86, and so is every pixel of the flat ground
    assert stray_module.blind_sides(pic, ok, 1.0, reach=4.5)[0] > 5


def test_the_number_expected_is_the_larger_of_the_pages_and_the_one_at_the_bar_used():
    # On a coarse grid of stored steps honest noise passes more often than the page's number says
    # (the bar of 3.8 steps lets 4 through, a smooth density's 3.5), and expected_at_bar says so.
    # Flags that are over the page's number by 3 roots but within what the bar used allows are
    # honest pixels, and the reading's scatter is that of the larger number.
    pixels = eight_bit(128 + 3 * np.random.default_rng(5).standard_normal((1200, 1200)))
    image, found, _ = analysed(pixels)
    page = found.expected
    count = int(page + 3 * math.sqrt(page)) + 3
    at_bar = 3 * page
    assert count <= at_bar + 3 * math.sqrt(at_bar)  # the bar used explains them
    made_up = replace(
        found,
        ys=np.arange(count) + 1,
        xs=np.full(count, 5),
        residual=np.ones(count),
        sigma=np.ones(count),
        expected_at_bar=at_bar,
    )
    reading = stray_module.stray_reading(made_up, image)
    assert not check(reading, "more_than_noise_alone").passed
    assert reading.spread == pytest.approx(math.sqrt(max(count, at_bar)) / found.tested)
    # without the second number the same flags would be called strays
    plain = stray_module.stray_reading(replace(made_up, expected_at_bar=0.0), image)
    assert check(plain, "more_than_noise_alone").passed
    # and a page number above the one at the bar is the one used
    high = stray_module.stray_reading(replace(made_up, expected_at_bar=0.5 * page), image)
    assert (
        check(high, "more_than_noise_alone").passed == check(plain, "more_than_noise_alone").passed
    )
    assert high.spread == pytest.approx(math.sqrt(max(count, page)) / found.tested)


def test_over_a_million_pixels_the_blind_share_rests_on_evenly_spread_rows_and_agrees(monkeypatch):
    # 1500 x 2000 with text-like marks over a fifth of it, from row 900 on: the top rows alone
    # would say 0, the whole picture about 2.6%
    rg = np.random.default_rng(12)
    scene = np.full((1500, 2000), 120.0)
    scene[900:1200] = text_like_marks(2000, gap=18)[:300]
    y = eight_bit(scene + 2 * rg.standard_normal(scene.shape))
    image = from_array(y, transfer="srgb")
    level = analyze(image)[0]
    local = analyze_local(image)
    sampled = stray_module.analyze_strays(image, level, local)
    monkeypatch.setattr(stray_module, "BLIND_SAMPLE", 10**9)
    full = stray_module.analyze_strays(image, level, local)
    assert full.blind_pixels == full.tested == 1498 * 1998
    assert 1_000_000 <= sampled.blind_pixels < 1_050_000 < sampled.tested
    assert full.blind_share > 0.02
    assert sampled.blind_share == pytest.approx(full.blind_share, abs=0.005)
    result = stray_module.stray_reading(sampled, image)
    assert result.details["blind_pixels_looked_at"] == sampled.blind_pixels
    assert result.details["blind_rows_sampled"] is True
    assert stray_module.stray_reading(full, image).details["blind_rows_sampled"] is False


def test_the_rows_of_the_blind_share_are_all_or_evenly_spread_and_none_at_a_million_or_less():
    assert stray_module.blind_rows(np.ones((1000, 1000), bool)) is None
    rows = stray_module.blind_rows(np.ones((2000, 1500), bool))
    # 1,000,000 / 1500 = 666.7, so 667 rows, one in the middle of each band of 2000 / 667
    assert rows.size == 667
    assert rows[0] == int(0.5 * 2000 / 667) and rows[-1] == int(666.5 * 2000 / 667)
    assert np.all(np.diff(rows) >= 2) and np.all(np.diff(rows) <= 3)


def centre_only(pic, sigma=1.0, untested=None):
    """The blind count of the middle pixel of a 5 x 5 picture, all nine inside being tested
    (but the one at `untested`, a (row, column) of those nine, when given)."""
    counted = np.zeros((3, 3), bool)
    counted[1, 1] = True
    ok = np.ones((3, 3), bool)
    if untested is not None:
        ok[untested] = False
    return stray_module.blind_sides(pic, ok, sigma, counted=counted, reach=10 * sigma)[0]


def five(cells):
    """A 5 x 5 picture of zeros with the given values at (row, column)."""
    pic = np.zeros((5, 5))
    for (row, column), value in cells.items():
        pic[row, column] = value
    return pic


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    "cells, blind_expected, why",
    [
        # a lone 30 sigma neighbour beside the middle pixel: the single rule asks 30 + 3 > 10
        # sigma (blind); but the neighbour is near itself (30 over its own second neighbour 0),
        # so the middle pixel can be its pair, and then h = max(4.86, 0 + 3, 0) is not over 10
        ({(2, 3): 30}, 0, "the partner is near: the middle pixel pairs with it"),
        # two more neighbours at 29 touch that one: its second neighbour is 29, not 3 sigma
        # under it, so it is not near, there is no pair and the single rule stands
        ({(2, 3): 30, (1, 3): 29, (3, 3): 29}, 1, "the partner has company: not near"),
        # a partner that is near, but the middle pixel also leans on two others at 4: the pair
        # asks 3 (s - m) = 12 > 10, so it is blind even as a pair
        ({(2, 3): 30, (1, 1): 4, (3, 1): 4}, 1, "a pair still too high"),
        # a neighbour at 7: t - m + 3 = 10, which is not over 10 with or without the pair
        ({(2, 3): 7}, 0, "t - m + 3 = 10 is not over 10"),
        # the partner has a mate of its own at 29: it stands 30 over its second neighbour, so it
        # is near and the middle pixel pairs with it
        ({(2, 3): 30, (1, 4): 29}, 0, "the partner is one of a pair itself"),
        # three neighbours of the partner at 15: it stands 15 over its second neighbour, which is
        # not enough to lean, 15 > 2 (30 - 15) failing, so it is no pair and the single rule stands
        ({(2, 3): 30, (1, 4): 15, (2, 4): 15, (3, 4): 15}, 1, "the partner does not lean enough"),
    ],
)
def test_beside_a_near_pixel_a_stray_is_a_pair_and_needs_the_gap_to_the_second_neighbour(
    cells, blind_expected, why, sign
):
    assert centre_only(sign * five(cells)) == blind_expected, why


def test_a_neighbour_that_was_not_tested_is_no_partner_so_the_single_rule_stands():
    pic = five({(2, 3): 30})
    assert centre_only(pic) == 0
    assert centre_only(pic, untested=(1, 2)) == 1


def test_salt_and_pepper_reads_far_less_blind_with_the_pair_rule_than_without_it():
    # 2% salt and pepper at 10 and 245 on 120 with noise 5: a stray planted beside a salt grain is
    # found as its pair. The single rule alone called 7.5% blind there; 0.7% were really missed.
    g = np.random.default_rng(1)
    y = 120 + 5 * g.standard_normal((300, 300))
    u = g.random((300, 300))
    y[u < 0.01] = 10
    y[u > 0.99] = 245
    _, found, result = analysed(eight_bit(y))
    assert found.blind_share < 0.025
    assert check(result, "strays_would_show").passed
