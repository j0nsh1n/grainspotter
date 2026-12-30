"""Ripples beside straight edges: `ringing` and `ringing_added`.

The pictures are straight stripes whose edges follow a formula, so the expected profile comes from
the physics and not from the output. A step cut at f_c becomes 1/2 + Si(2 pi f_c t) / pi (Si the
sine integral), whose 1-pixel bin means are the integrals of that over each bin; unsharp masking
is (1 + A) Phi(t / s1) - A Phi(t / s2), one hump on each side; a blur is Phi(t / s) and has none.
"""

import json
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from noise_analyzer import from_array
from noise_analyzer import ringing as rg
from noise_analyzer.checks import kind_of
from noise_analyzer.cli import added_ringing_line, main, ringing_line
from noise_analyzer.compare import compare_all
from noise_analyzer.pairs import analyze_pairs
from noise_analyzer.readings import READINGS
from noise_analyzer.result import Check, Result
from noise_analyzer.ringing import (
    analyze_ringing,
    crossing,
    read_profile,
    ringing_block,
    ringing_reading,
)
from noise_analyzer.ringing_added import AddedRinging, ringing_added, ringing_added_reading

HEIGHT = 60.0
BASE = 80.0
CUT = 0.25
ERF = np.frompyfunc(math.erf, 1, 1)

_X = np.arange(0, 1400, 0.001)
_SINC = np.sinc(_X / np.pi)
_SI = np.concatenate(([0.0], np.cumsum((_SINC[1:] + _SINC[:-1]) / 2) * 0.001))


def sine_integral(x):
    """Si(x) by the integral of sin(t) / t from 0, summed on a fine grid; odd in x."""
    return np.sign(x) * np.interp(np.abs(x), _X, _SI)


def lowpass_step(d, cut=CUT):
    """A step cut above `cut` cycles per pixel, at distance d from its middle."""
    return 0.5 + sine_integral(2 * np.pi * cut * d) / np.pi


def blur_step(d, sigma):
    return 0.5 * (1 + ERF(d / (sigma * math.sqrt(2))).astype(float))


def unsharp_step(d, amount=1.0, s1=1.0, s2=3.0):
    return (1 + amount) * blur_step(d, s1) - amount * blur_step(d, s2)


def stripes(response, shape=(384, 512), angle=0.0, spacing=160.0, noise=0.6, seed=1, height=HEIGHT):
    """Straight edges every `spacing` pixels, alternately up and down by `height`, each with the
    profile `response(d)` at the distance d (positive on the bright side) from its middle."""
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(float)
    a = math.radians(angle)
    along = xx * math.cos(a) + yy * math.sin(a)
    out = np.full(shape, BASE)
    k = 0
    offset = 61.3
    while offset < along.max() + spacing:
        out += (-1) ** k * height * response(along - offset)
        offset += spacing
        k += 1
    return out + noise * np.random.default_rng(seed).standard_normal(shape)


def as_image(values, **kw):
    return from_array(np.clip(np.rint(values), 0, 255).astype(np.uint8), transfer="srgb", **kw)


def bins_of(response, size=22, points=(0.3, 0.7)):
    """The mean of response(t) - 1 over each 1 pixel bin t in [k, k + 1), k < size, less the
    straight line (least squares) through the bins 12 to 21: what the mean profile u(t) of the
    bright side should be. The edges of `stripes` sit 61.3 pixels from the left, so the pixels
    of a vertical edge lie 0.3 and 0.7 pixels into their bins (the two sides): the mean is of the
    response at those points. `points=None` is the mean over the whole bin, for a tilted edge
    whose pixels fall everywhere in it."""
    fractions = np.array(points) if points is not None else (np.arange(1000) + 0.5) / 1000
    t = (np.arange(size)[:, None] + fractions).ravel()
    bins = (response(t) - 1).reshape(size, -1).mean(1)
    far = np.arange(12, 22)
    return bins - np.polyval(np.polyfit(far, bins[far], 1), np.arange(size))


def swings_of(expected):
    """The swings of bins 1 to 11 of an expected profile: runs of one sign beyond 0.3%, the
    leading dips (the foot of the edge) not counted."""
    runs = []
    for value in expected[1:12]:
        sign = 0 if abs(value) <= rg.LEAST else int(np.sign(value))
        if sign and (not runs or runs[-1] != sign):
            runs.append(sign)
    while runs and runs[0] < 0:
        runs.pop(0)
    return len(runs)


def strength_of(expected):
    """R: the root mean square of the bins from the first one past 0.3% to bin 11."""
    first = next(i for i in range(1, 12) if abs(expected[i]) > rg.LEAST)
    return math.sqrt(float((expected[first:12] ** 2).mean()))


def read_of(values, **kw):
    image = as_image(values, **kw)
    found = analyze_ringing(image)
    return found, ringing_reading(found, image)


@pytest.fixture(scope="module")
def lowpassed():
    return read_of(stripes(lowpass_step))


# --- the strength and the swings, from the physics -----------------------------------------------


def test_a_cut_step_gives_the_swings_and_strength_its_step_response_predicts():
    # t = 1/(2 f_c), 2/(2 f_c), ... = 2, 4, 6 pixels at f_c = 0.25: peaks of +8.9%, -4.9%, +3.3%,
    # then -2.5%; the bin means below are those integrals. The first bin past the foot is bin 1.
    expected = bins_of(lowpass_step)
    assert (lowpass_step(np.linspace(0, 10, 100001)) - 1).max() == pytest.approx(0.0895, abs=0.0005)
    found, result = read_of(stripes(lowpass_step))
    assert found.profile is not None
    assert swings_of(expected) == 6
    assert found.profile.swings == 6
    assert result.value == pytest.approx(strength_of(expected), rel=0.06)
    assert result.details["halo_strength"] == 0
    assert result.details["highest_point_past_the_level"] == pytest.approx(
        expected[1:12].max(), abs=0.006
    )
    assert result.details["deepest_swing_back"] == pytest.approx(-expected[3:7].min(), abs=0.006)
    assert np.allclose(found.profile.mean[1:], expected[1:], atol=0.004)


def test_the_angle_of_an_edge_does_not_change_what_is_read():
    # Twenty degrees off the grid, the 1 pixel bins hold pixels at all fractions of a pixel from
    # the line, and the line must be found at its true angle or the profile smears.
    expected = bins_of(lowpass_step, points=None)
    for angle in (20.0, -35.0):
        _, result = read_of(stripes(lowpass_step, angle=angle, shape=(480, 640)))
        assert result.details["swings"] == 6, angle
        assert result.value == pytest.approx(strength_of(expected), rel=0.12), angle


def test_the_ridge_line_turns_the_angle_by_the_slope_it_finds_the_right_way():
    # An edge whose normal points 20 degrees from the x axis, started 3 degrees off: the ridge
    # runs at the true angle, so the corrected angle must come back to 20 degrees, not to 26.
    image = stripes(lambda d: blur_step(d, 1.0), shape=(200, 200), angle=20.0, noise=0.0)
    gx, gy = rg.gradient(image)
    m = np.hypot(gx, gy)
    # the edge lies where x cos 20 + y sin 20 = 61.3: at row 60 that is column 43.4
    r, c = np.array([60]), np.array([43])
    start = np.array([math.radians(23.0)])
    unusable, theta, _, wobble, steady = rg._ridge(m, r, c, start)
    assert not unusable[0] and wobble[0] < 0.1 and steady[0] > 0.8
    assert math.degrees(theta[0]) == pytest.approx(20.0, abs=0.3)
    unusable, theta, _, _, _ = rg._ridge(m, r, c, np.array([math.radians(17.0)]))
    assert math.degrees(theta[0]) == pytest.approx(20.0, abs=0.3)


def test_unsharp_masking_gives_one_halo_and_no_ripples():
    expected = bins_of(unsharp_step)
    found, result = read_of(stripes(unsharp_step))
    assert found.profile is not None and found.profile.swings == 1
    assert result.value == 0.0
    assert result.details["halo_strength"] == pytest.approx(
        math.sqrt(float((expected[1:12] ** 2).mean())), rel=0.06
    )
    assert result.details["deepest_swing_back"] == 0


def test_a_blur_gives_no_swing_at_all():
    found, result = read_of(stripes(lambda d: blur_step(d, 1.2)))
    assert found.profile is not None and found.profile.swings == 0
    assert result.value == 0.0 and result.details["halo_strength"] == 0
    assert result.details["highest_point_past_the_level"] == 0


def test_a_picture_without_edges_has_no_value_and_says_why():
    flat = BASE + np.random.default_rng(2).standard_normal((200, 300))
    found, result = read_of(flat)
    assert result.value is None and "blocks" in str(result.details["reason"])
    assert found.candidates == 0
    wrong = [c for c in result.checks if c.name == "enough_straight_edges"]
    assert wrong and not wrong[0].passed and kind_of("enough_straight_edges") == "wrong"
    assert not result.checks_passed


# --- the rules that choose places and sides ------------------------------------------------------


def edge_picture(shape=(200, 200), height=HEIGHT, sigma=1.0, seed=3, noise=0.7):
    """One vertical edge in the middle of the picture."""
    x = np.arange(shape[1])[None, :] - 99.6
    values = BASE + height * blur_step(x, sigma) + np.zeros(shape)
    return values + noise * np.random.default_rng(seed).standard_normal(shape)


def test_one_place_for_each_8_by_8_cell_and_none_in_the_24_pixels_at_the_border():
    # Rows 24 to 175 hold the edge's places: cells 3 to 21 of 8 rows, one place in each.
    found = analyze_ringing(as_image(edge_picture()))
    assert found.candidates == 19


def test_the_gradient_must_reach_2_and_a_half_levels_a_pixel():
    # Height 40 and blur s: the steepest slope is 40 / (s sqrt(2 pi)), 3.2 for s = 5
    # and 1.6 for s = 10.
    steep = analyze_ringing(as_image(edge_picture(height=40.0, sigma=5.0, noise=0.3)))
    soft = analyze_ringing(as_image(edge_picture(height=40.0, sigma=10.0, noise=0.3)))
    assert steep.candidates > 0
    assert soft.candidates == 0


def test_at_most_1500_places_are_read_and_the_rest_are_dropped_evenly(monkeypatch):
    # Edges 16 pixels apart: 4096 cells with a place, of which 1500 are looked at. What the place
    # rules leave out and what stays make 1500.
    values = stripes(lowpass_step, shape=(512, 1024), spacing=16.0)
    found = analyze_ringing(as_image(values))
    assert found.candidates > 1500
    place_rules = ("border", "not straight", "weak", "invalid pixel")
    assert found.places.rows.size + sum(found.left_out.get(k, 0) for k in place_rules) <= 1500
    assert (found.places.rows.size + sum(found.left_out.get(k, 0) for k in place_rules)) > 1400


def test_a_weak_edge_under_20_levels_is_left_out_and_one_over_it_is_kept():
    kept = analyze_ringing(as_image(edge_picture(height=21.0)))
    weak = analyze_ringing(as_image(edge_picture(height=19.0)))
    assert kept.sides.u.shape[0] > 0 and "weak" not in kept.left_out
    assert weak.sides.u.shape[0] == 0 and weak.left_out["weak"] >= 15


def test_a_bent_edge_is_left_out_as_not_straight():
    straight = analyze_ringing(as_image(edge_picture()))
    assert straight.sides.u.shape[0] >= 30

    # The line runs A pixels either side of the straight one with a period of 20 rows, symmetric
    # about the place, so the two halves agree: the ridge's scatter from its fitted line is about
    # 0.63 A for A = 1 and 0.16 for A = 0.25, against the bar of 0.35.
    def wavy(amplitude):
        y = np.arange(200, dtype=float)[:, None]
        x = np.arange(200)[None, :] - (99.6 + amplitude * np.cos(2 * np.pi * (y - 100) / 20))
        noise = 0.4 * np.random.default_rng(1).standard_normal((200, 200))
        return BASE + HEIGHT * blur_step(x, 1.0) + noise

    bent, gentle = _one_place(100, 100, wavy(1.0)), _one_place(100, 100, wavy(0.25))
    assert bent[1][0].size == 0 and bent[2]["not straight"] == 1
    assert gentle[1][0].size == 2


def test_an_edge_that_fades_along_its_length_is_left_out():
    # The height falls by the factor e every L rows, so over the 33 rows round the place the
    # weakest cross section is about exp(-16 / L) of the middle one: 0.34 for L = 15, 0.67 for
    # L = 40. The rule asks for 0.4. The gradient at the place is steeper than 2.5 either way.
    def fading(length):
        y = np.arange(200, dtype=float)[:, None]
        height = 60.0 * np.exp(-(y - 100) / length)
        x = np.arange(200)[None, :] - 99.6
        noise = 0.5 * np.random.default_rng(1).standard_normal((200, 200))
        return BASE + height * blur_step(x, 1.0) + noise

    fast = _one_place(100, 100, fading(15.0))
    slow = _one_place(100, 100, fading(40.0))
    assert fast[1][0].size == 0 and fast[2]["not straight"] == 1
    assert slow[1][0].size == 2


def test_the_two_halves_of_an_edge_must_cross_the_middle_within_half_a_pixel(monkeypatch):
    # No picture moves the two crossings apart without also bending the ridge or fading it, so
    # the crossings are moved by hand: 0.6 apart is left out, 0.4 apart is kept.
    real = rg.crossing

    def apart(by):
        calls = []

        def crossing_of(profile):
            calls.append(1)
            z = real(profile)
            return z + {2: by / 2, 3: -by / 2}.get(len(calls), 0.0)

        return crossing_of

    monkeypatch.setattr(rg, "crossing", apart(0.6))
    wide = _one_place(100, 100)
    monkeypatch.setattr(rg, "crossing", apart(0.4))
    narrow = _one_place(100, 100)
    assert wide[1][0].size == 0 and wide[2]["not straight"] == 1
    assert narrow[1][0].size == 2


def _one_place(r, c, picture=None):
    y = (edge_picture() if picture is None else picture).astype(float)
    flags = np.zeros(y.shape, dtype=np.uint8)
    gx, gy = rg.gradient(y)
    why: dict[str, int] = {}
    with np.errstate(all="ignore"):
        places, sides = rg._read_chunk(
            y, flags, gx, gy, np.hypot(gx, gy), np.array([r]), np.array([c]), why
        )
    return places, sides, why


def test_a_place_off_the_ridge_is_put_on_it_and_one_too_far_off_is_left_out():
    # The line fit sees 3 pixels to each side, so it reads at most about 2 pixels of shift: a
    # place 3 pixels off finds a ridge at the edge of its window and fails the line's own rules
    # (a scatter of 0.66 pixel and a weakest cross section of 0.05).
    on = _one_place(100, 100)
    two = _one_place(100, 102)
    three = _one_place(100, 103)
    assert on[1][0].size == 2 and two[1][0].size == 2
    assert three[1][0].size == 0 and three[2]["not straight"] == 1
    assert two[0][3][0] == pytest.approx(-2.0, abs=0.4)


def test_the_middle_of_the_step_must_lie_within_a_pixel_and_a_half_of_the_line(monkeypatch):
    # The ridge line is moved by hand: 1 pixel off is found and put right again, 2 pixels is not.
    real = rg._ridge

    def moved(by):
        def ridge(m, r, c, theta):
            unusable, theta, shift, wobble, steady = real(m, r, c, theta)
            return unusable, theta, shift + by, wobble, steady

        return ridge

    monkeypatch.setattr(rg, "_ridge", moved(1.0))
    assert _one_place(100, 100)[1][0].size == 2
    monkeypatch.setattr(rg, "_ridge", moved(-2.0))
    assert _one_place(100, 100)[1][0].size == 0
    assert _one_place(100, 100)[2]["not straight"] == 1


def edge_with_far(extra, noise=0.7):
    x = np.arange(200)[None, :] - 99.6
    y = np.arange(200)[:, None] + np.zeros((1, 200))
    return (
        BASE
        + HEIGHT * blur_step(x, 1.0)
        + extra(x + 0 * y, y)
        + noise * np.random.default_rng(5).standard_normal((200, 200))
    )


def test_a_side_whose_far_part_slopes_over_1_percent_of_the_edge_a_pixel_is_left_out():
    # 2% of 60 levels is 1.2 levels a pixel through the far bins, 0.4% is 0.24.
    steep = analyze_ringing(as_image(edge_with_far(lambda x, y: 1.2 * np.clip(x, -30, 30))))
    gentle = analyze_ringing(as_image(edge_with_far(lambda x, y: 0.24 * np.clip(x, -30, 30))))
    assert steep.left_out["slope"] >= 30
    assert gentle.left_out.get("slope", 0) == 0 and gentle.sides.u.shape[0] >= 30


def test_a_side_whose_far_part_is_not_quiet_is_left_out():
    # A wiggle of 3 levels every 7 pixels: 5% of the edge, 3.5% rms, no slope to speak of.
    def wiggle(x, y):
        return 3.0 * np.sin(2 * np.pi * x / 7.0) * (np.abs(x) < 26)

    found = analyze_ringing(as_image(edge_with_far(wiggle)))
    assert found.left_out.get("busy far", 0) >= 20


def test_a_side_whose_near_bins_vary_along_the_edge_is_left_out():
    # +- 10 levels along the edge in the bins 3 to 12, none beside the step itself: the mean of a
    # bin stays 0 but its own scatter is far over twice the far part's plus 0.4%.
    def varying(x, y):
        taper = np.clip((np.abs(x) - 2.5) / 2.0, 0, 1) * np.clip(1 - (np.abs(x) - 8) / 4.0, 0, 1)
        return 10.0 * np.sin(2 * np.pi * y / 10.0) * taper

    found = analyze_ringing(as_image(edge_with_far(varying)))
    assert found.left_out.get("busy near", 0) >= 20


def test_a_side_against_a_clipped_white_is_left_out_and_the_dark_side_is_kept():
    # Bright side at 255 with noise: half its pixels are at the limit, far over 10%.
    x = np.arange(200)[None, :] - 99.6
    values = (
        90.0
        + 165.0 * blur_step(x, 1.0)
        + 4.0 * np.random.default_rng(2).standard_normal((200, 200))
    )
    found = analyze_ringing(as_image(values))
    assert found.left_out["pinned or piled"] >= 15
    assert (found.sides.sign < 0).all() and found.sides.u.shape[0] >= 15


def test_a_place_with_an_invalid_pixel_in_its_profile_is_left_out():
    values = edge_picture().astype(np.float32) / 255
    values[100, 90] = np.nan
    image = from_array(values, transfer="srgb")
    found = analyze_ringing(image)
    # the pixel lies in the profile of every place within 16 rows of it, two passes each
    assert 3 <= found.left_out["invalid pixel"] <= 8
    assert found.sides.u.shape[0] >= 20


# --- the picture: blocks, trimmed mean, scatter, swings ------------------------------------------


def profile_from(means, count=10, spread=0.0, bin_=None):
    """u arrays for `count` blocks, each a side of its own, whose profile is `means` (a list of
    (bin, value)) with `spread` added to the blocks at one bin."""
    u = np.zeros((count, rg.REACH))
    for b, v in means:
        u[:, b] = v
    if bin_ is not None:
        u[:, bin_] += spread
    return u, np.arange(count)


def test_fewer_than_8_blocks_give_no_mean_edge_and_8_do():
    u, block = profile_from([(3, 0.05)], count=8)
    assert read_profile(u[:7], block[:7]) is None
    assert read_profile(u, block) is not None


def test_a_block_is_the_median_of_its_sides_so_one_wild_side_does_not_count():
    # Blocks 0 to 3 hold three sides each, 9.0, 0.05 and 0.05: their median is 0.05, their mean
    # 3.03. Of 9 blocks one is left out at each end, so three wild means would show.
    u, block = profile_from([(3, 0.05)], count=9)
    u = np.concatenate([u, u[:4], u[:4]])
    block = np.concatenate([block, [0, 1, 2, 3], [0, 1, 2, 3]])
    u[:4, 3] = 9.0
    profile = read_profile(u, block)
    assert profile is not None and profile.mean[3] == pytest.approx(0.05)


def test_the_mean_leaves_out_the_lowest_and_highest_fifth_of_the_blocks():
    # 10 blocks with 1 .. 9 and 100 at bin 3: c = int(0.2 x 10) = 2 are left out at each end,
    # the mean of 3 .. 8 is 5.5; the clipped values are 3, 3, 3, 4, 5, 6, 7, 8, 8, 8, with a
    # sample variance of 42.5 / 9, so the scatter is sqrt(42.5 / 9) / (1 - 4 / 10) / sqrt(10).
    u = np.zeros((10, rg.REACH))
    u[:, 3] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
    profile = read_profile(u, np.arange(10))
    assert profile is not None
    assert profile.mean[3] == pytest.approx(5.5)
    assert profile.scatter[3] == pytest.approx(math.sqrt(42.5 / 9) / 0.6 / math.sqrt(10))
    assert profile.mean[4] == 0 and profile.scatter[4] == 0


def test_a_bin_stands_out_past_3_tenths_of_a_percent_and_past_4_scatters():
    # Equal blocks have no scatter: only the 0.3% floor is left.
    for value, swings in ((0.0025, 0), (0.0035, 1)):
        u, block = profile_from([(3, value)])
        assert read_profile(u, block).swings == swings, value
    # Blocks that scatter: values 0.0115 +- 0.0015 give the mean 0.0115 and a scatter s of about
    # 0.0006; 4 s is 0.0024, under the mean, so it stands out. At 0.0017 it is under 4 s? no:
    # the scatter is the same and 0.0017 is under 0.003, so it does not.
    u, block = profile_from([(3, 0.0115)], spread=0.0)
    u[:, 3] += np.array([-1, 1] * 5) * 0.004
    scatter = read_profile(u, block).scatter[3]
    assert 4 * scatter > 0.003
    assert read_profile(u, block).mean[3] == pytest.approx(0.0115)
    assert read_profile(u, block).swings == (1 if 0.0115 > 4 * scatter else 0)
    u2, _ = profile_from([(3, 0.0085)])
    u2[:, 3] += np.array([-1, 1] * 5) * 0.004
    assert 4 * read_profile(u2, block).scatter[3] > 0.0085 > 0.003
    assert read_profile(u2, block).swings == 0


def test_the_scatter_of_a_bin_decides_what_stands_out_by_the_factor_4():
    # 10 blocks of 0.020 +- 0.006 with a scatter of 0.0030 (computed by hand below): 4 x 0.0030 =
    # 0.0120 is under 0.020, so it stands; the same blocks at 0.010 do not (0.010 < 0.012).
    wobble = np.array([-1, 1] * 5) * 0.006
    # sorted: five -0.006, five +0.006; c = 2: clipped values -0.006 x 5 and 0.006 x 5 ->
    # unchanged, sample variance = 10 x 0.006^2 / 9, s = 0.006 sqrt(10 / 9) / 0.6 / sqrt(10) =
    # 0.006 / (0.6 x 3) = 0.00333
    hand = 0.006 * math.sqrt(10 / 9) / 0.6 / math.sqrt(10)
    for mean, swings in ((0.020, 1), (0.010, 0)):
        u = np.zeros((10, rg.REACH))
        u[:, 3] = mean + wobble
        profile = read_profile(u, np.arange(10))
        assert profile.scatter[3] == pytest.approx(hand)
        assert 4 * hand < 0.020 and 4 * hand > 0.010
        assert profile.swings == swings


def test_a_leading_dip_is_the_edges_own_foot_and_later_swings_count():
    u, block = profile_from([(1, -0.05), (2, -0.05), (4, 0.06), (5, 0.06), (7, -0.04), (9, 0.03)])
    profile = read_profile(u, block)
    assert profile.swings == 3
    # R: the rms of the mean from bin 4 (the first swing) to bin 11, no scatter
    tail = np.zeros(8)
    tail[0:2] = 0.06
    tail[3] = -0.04
    tail[5] = 0.03
    assert profile.strength == pytest.approx(math.sqrt((tail**2).mean()))
    assert profile.over == pytest.approx(0.06) and profile.back == pytest.approx(0.04)


def test_bins_that_do_not_stand_out_do_not_break_a_run_of_one_sign():
    u, block = profile_from([(3, 0.05), (5, 0.05)])
    assert read_profile(u, block).swings == 1


def test_only_bins_1_to_11_are_looked_at_for_swings():
    for b in (0, 12, 15):
        u, block = profile_from([(b, 0.2)])
        assert read_profile(u, block).swings == 0, b
    for b in (1, 11):
        u, block = profile_from([(b, 0.2)])
        assert read_profile(u, block).swings == 1, b


def test_the_strength_is_the_root_mean_square_less_the_scatter_squared():
    u = np.zeros((10, rg.REACH))
    u[:, 3] = 0.05 + np.array([-1, 1] * 5) * 0.004
    profile = read_profile(u, np.arange(10))
    s = profile.scatter[3]
    # bins 3 to 11 are 9 values; the mean of the squares less s^2 is (0.05^2 - s^2) / 9 at bin 3
    # and 0 elsewhere (no scatter there)
    assert profile.strength == pytest.approx(math.sqrt((0.05**2 - s**2) / 9))


def test_the_smallest_ripple_seen_is_the_largest_bar_of_bins_1_to_11_past_the_foot():
    def bars(**at):
        u = np.zeros((10, rg.REACH))
        for b, size in at.items():
            u[:, int(b[1:])] += np.array([-1, 1] * 5) * size
        return u

    # A bar is 4 scatters; for +-a in 10 blocks, 2 left out at each end, the scatter is this.
    of = 4 * math.sqrt(10 / 9) / 0.6 / math.sqrt(10)
    # The scatter in one bin near the edge decides, not the quiet bins; bins 0 and 12 do not count.
    u = bars(b2=0.02, b7=0.004)
    assert read_profile(u, np.arange(10)).smallest == pytest.approx(0.02 * of)
    assert read_profile(bars(b0=0.02, b12=0.02), np.arange(10)).smallest == pytest.approx(0.003)
    # The dip of the edge's own foot, bins 1 and 2 here, is left out with its scatter.
    u = bars(b1=0.02, b2=0.02, b7=0.004)
    u[:, 1:3] -= 0.3
    assert read_profile(u, np.arange(10)).smallest == pytest.approx(0.004 * of)


def test_ripples_that_were_found_do_not_warn_that_some_could_hide():
    u, block = profile_from([(2, 0.2), (4, -0.2)])
    u[:, 6] = np.array([-1, 1] * 5) * 0.02
    found = read_profile(u, block)
    assert found.swings == 2 and found.smallest > 0.01
    assert all(c.passed for c in rg.edge_checks(found))
    u[:, 4] = 0.0
    halo = read_profile(u, block)
    assert halo.swings == 1 and halo.smallest > 0.01
    assert [c.passed for c in rg.edge_checks(halo)] == [True, False]


def test_the_smallest_ripple_seen_is_4_scatters_or_3_tenths_of_a_percent():
    quiet, block = profile_from([(3, 0.05)])
    assert read_profile(quiet, block).smallest == pytest.approx(0.003)
    noisy = np.zeros((10, rg.REACH))
    noisy += np.array([-1, 1] * 5)[:, None] * 0.006
    hand = 0.006 * math.sqrt(10 / 9) / 0.6 / math.sqrt(10)
    assert read_profile(noisy, np.arange(10)).smallest == pytest.approx(4 * hand)


# --- the shape of a sharp cut --------------------------------------------------------------------


TAILS = (0.5, 1.0, 2.0, 3.0, 5.0)


def ideal(response):
    """The bins 0 to 21 of a profile with pixels at every distance."""
    return bins_of(response, points=None)


def cut(period):
    return ideal(lambda t: lowpass_step(t, 1 / period))


def blocks_of(rows):
    """One side for each block: the profile of each row of bins."""
    u = np.array(rows, dtype=float)
    return read_profile(u, np.arange(u.shape[0]))


@pytest.mark.parametrize("period", [2.4, 2.5, 2.7, 2.9, 3.0, 3.1, 3.3, 4.0, 5.0, 6.0, 7.1, 8.0])
def test_a_cut_step_has_a_share_of_1_at_the_period_of_its_cut(period):
    # Cutting at f_c leaves ripples of period 1/f_c and is a full cut.
    shape = blocks_of([cut(period)] * 10).shape
    # The tried periods lie at most 1/240 apart in 1/period.
    assert shape.found and 1 / shape.period == pytest.approx(1 / period, abs=1 / 480 + 1e-9)
    assert shape.share == pytest.approx(1.0, abs=0.03)
    assert shape.fit > 0.98
    # The strength is that of the ripples past the foot of the edge.
    full = cut(period)
    first = int(np.flatnonzero(full[1:] > 0)[0]) + 1
    assert shape.strength == pytest.approx(math.sqrt((full[first:12] ** 2).mean()), rel=0.04)


def test_the_share_is_the_part_of_the_cut_mixed_with_any_blur():
    # (1 - k) blur + k cut: the blur's tail is taken off whole, so the share left is k.
    for k in (0.2, 0.5, 0.8):
        for sigma in TAILS:
            row = (1 - k) * ideal(lambda t, s=sigma: blur_step(t, s)) + k * cut(4.0)
            shape = blocks_of([row] * 10).shape
            assert shape.share == pytest.approx(k, abs=0.005) and shape.found
            assert shape.period == pytest.approx(4.0, abs=0.01)


def test_blurs_and_halos_of_any_width_have_no_ripple_shape():
    for amount in (0.0, 0.5, 1.5, 4.0):
        for s1, s2 in ((0.7, 1.5), (1.0, 3.0), (0.6, 4.0), (1.3, 2.4)):
            row = ideal(lambda t, a=amount, p=s1, q=s2: unsharp_step(t, a, p, q))
            found = blocks_of([row] * 10)
            # What the five tails cannot copy grows with the amount; its shape is not a ripple's.
            assert abs(found.shape.share) < 0.04 * (1 + amount) and not found.shape.found
            assert found.swings < 2 and not found.rings


def softened(edge, sigma):
    """`edge` convolved with a Gaussian: its mean over the Gaussian's offsets."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(41)
    return lambda t: sum(
        w * edge(t + sigma * z) for w, z in zip(weights / weights.sum(), nodes, strict=True)
    )


def motion_step(width):
    return lambda d: np.clip(d / width + 0.5, 0, 1)


def defocus_step(radius):
    # The share of a disc's area on one side of a line at distance d from its middle.
    def share(d):
        v = np.clip(d / radius, -1, 1)
        return 0.5 + (v * np.sqrt(1 - v * v) + np.arcsin(v)) / math.pi

    return share


@pytest.mark.parametrize(
    "edge, sigma",
    [(motion_step(w), s) for w, s in ((6, 0.5), (19.5, 0.8), (20.5, 1.2), (23.5, 0.8), (25.2, 0.7))]
    + [(defocus_step(r), 0.8) for r in (3, 11, 11.5, 12.7)],
)
def test_motion_blur_and_defocus_are_no_ripples_of_either_picture(edge, sigma):
    # Neither blur ever takes the brightness past its level, so there is nothing to find, with
    # either sign: the difference to a sharp picture turns the sign when the reference is blurred.
    row = ideal(softened(edge, sigma))
    blurred, turned = blocks_of([row] * 10), blocks_of([-row] * 10)
    flat = blocks_of([np.zeros(22)] * 10)
    assert not blurred.shape.found and not turned.shape.found
    assert not blurred.rings and rg.value_of(blurred) == 0.0
    added = AddedRinging(blurred, flat, blurred, 10, {}, 1.0)
    assert added.value == 0.0 and not added.reference_rings_more


def test_edges_that_only_one_kind_of_look_alike_explains_are_no_ripples():
    def sharpened(d):
        # Softening by 0.8 and then by 3 pixels is softening by the root of 0.8^2 + 3^2.
        once, twice = softened(motion_step(23), 0.8), softened(motion_step(23), math.hypot(0.8, 3))
        return 3 * once(d) - 2 * twice(d)

    lens, camera = softened(defocus_step(12), 0.8), softened(motion_step(22.5), 0.8)
    for row in (
        ideal(sharpened),
        ideal(lens) - ideal(camera),
        ideal(softened(motion_step(20), 2.0)),
        ideal(softened(lambda t: lowpass_step(t, 1 / 11.6), 3.0)),
    ):
        shape = blocks_of([row] * 10).shape
        assert shape.fit > rg.MIN_FIT and not shape.found


def test_ripples_of_a_cut_coarser_than_8_pixels_stay_with_the_picture_that_has_them():
    # Softened by 2 pixels, such a cut has the shape of one near 6 pixels with its sign turned.
    row = ideal(softened(lambda t: lowpass_step(t, 1 / 8.6), 2.0))
    own, flat = blocks_of([row] * 10), blocks_of([np.zeros(22)] * 10)
    assert own.swings >= 2 and own.shape.look_alike > own.shape.fit
    added = AddedRinging(own, flat, own, 10, {}, 1.0)
    assert added.value == pytest.approx(rg.value_of(own)) and added.value > 0.01
    assert not added.reference_rings_more


def test_edges_of_unlike_sharpness_hide_the_swings_and_not_the_shape():
    # Photo-like: each block's edge has its own blur, which scatters the mean's bars, and 0.25 of
    # a full cut. The scatter leaves under two swings; the shape is in every block alike.
    k = 0.25
    rows = [
        (1 - k) * ideal(lambda t, s=sigma: blur_step(t, s)) + k * cut(5.0) for sigma in TAILS * 2
    ]
    found = blocks_of(rows)
    assert found.swings < 2
    assert found.shape.share == pytest.approx(k, abs=0.005) and found.shape.found
    assert found.rings
    full = cut(5.0)
    first = int(np.flatnonzero(full[1:] > 0)[0]) + 1
    wanted = k * math.sqrt(float((full[first:12] ** 2).mean()))
    assert rg.value_of(found) == pytest.approx(wanted, rel=0.02)
    # One swing beside a shape that rings is part of the ripples, not a halo.
    assert rg.halo_of(replace(found, swings=1, strength=0.05)) == 0.0
    assert all(c.passed for c in rg.edge_checks(found))
    details = rg.profile_details(found)
    assert details["sharp_cut_found"] is True
    assert details["sharp_cut_period_in_pixels"] == pytest.approx(5.0)
    assert details["sharp_cut_share"] == pytest.approx(k, abs=0.005)
    # Without the cut the same edges have no ripples, by either way of looking.
    plain = blocks_of([ideal(lambda t, s=sigma: blur_step(t, s)) for sigma in TAILS * 2])
    assert not plain.rings and rg.value_of(plain) == 0.0


def test_a_turned_shape_is_no_ringing_of_a_picture_and_keeps_its_sign():
    rows = [ideal(lambda t, s=s: blur_step(t, s)) - 0.35 * cut(5.0) for s in TAILS * 4]
    found = blocks_of(rows)
    assert found.swings < 2 and found.shape.found
    assert found.shape.share == pytest.approx(-0.35, abs=0.005)
    assert not found.rings and rg.value_of(found) == 0.0
    # The picture reads as without ripples, so the check has to say that one could hide. In a
    # difference the turned ripple is found.
    assert found.smallest > 0.01
    assert [c.passed for c in rg.edge_checks(found)] == [True, False]
    assert [c.passed for c in rg.edge_checks(found, difference=True)] == [True, True]


def test_the_share_must_be_over_a_tenth():
    assert not blocks_of([0.095 * cut(5.0)] * 10).shape.found
    assert blocks_of([0.105 * cut(5.0)] * 10).shape.found


def test_the_share_must_be_over_3_and_a_half_of_its_scatters():
    # Ten blocks with shares 0.5 + d and 0.5 - d in turn: with a fifth left out at each end the
    # mean stays 0.5 and its scatter is d sqrt(10 / 9) / 0.6 / sqrt(10).
    for ratio, found in ((3.4, False), (3.6, True)):
        d = 0.5 / ratio * 0.6 * math.sqrt(10) / math.sqrt(10 / 9)
        shape = blocks_of([(0.5 + d * (-1) ** i) * cut(5.0) for i in range(10)]).shape
        assert shape.share / shape.scatter == pytest.approx(ratio, rel=0.01)
        assert shape.found is found


def test_the_shape_must_explain_94_percent_of_what_no_tail_can_copy():
    # Add q lengths of a profile that no tail and no cut of any period holds: the fit is
    # 1 / sqrt(1 + q^2), which is 0.94 at q = 0.363.
    tails = np.array([ideal(lambda t, s=s: blur_step(t, s))[:16] for s in TAILS]).T
    cuts = np.array([cut(p)[:16] for p in np.arange(2.4, 8.1, 0.2)]).T
    other = np.linalg.svd(np.hstack([tails, cuts]))[0][:, -1]
    basis = np.linalg.qr(tails)[0]
    length = np.linalg.norm(cut(5.0)[:16] - basis @ (basis.T @ cut(5.0)[:16]))
    for q, found in ((0.33, True), (0.40, False)):
        row = cut(5.0).copy()
        row[:16] += q * length * other
        shape = blocks_of([row] * 10).shape
        assert shape.fit == pytest.approx(1 / math.sqrt(1 + q * q), abs=0.005)
        assert shape.found is found


def test_the_shape_is_read_from_bins_0_to_15():
    row = cut(5.0)
    changed = row.copy()
    changed[16:] += 0.2
    assert blocks_of([changed] * 10).shape == blocks_of([row] * 10).shape
    changed = row.copy()
    changed[15] += 0.2
    assert blocks_of([changed] * 10).shape != blocks_of([row] * 10).shape


def test_a_picture_with_edges_of_unlike_sharpness_and_a_weak_cut_rings():
    # 6 strips of 64 rows, each with its own blur, all with 0.35 of a cut at 5 pixels.
    def strips(k):
        return np.vstack(
            [
                stripes(
                    lambda d, s=s: (1 - k) * blur_step(d, s) + k * lowpass_step(d, 0.2),
                    shape=(64, 1024),
                    seed=i,
                )
                for i, s in enumerate((0.8, 1.6, 1.0, 1.4, 0.8, 1.8))
            ]
        )

    found, result = read_of(strips(0.35))
    assert found.profile.shape.found and result.value > 0
    assert found.profile.shape.share == pytest.approx(0.35, abs=0.06)
    assert found.profile.shape.period == pytest.approx(5.0, abs=0.4)
    _, plain = read_of(strips(0.0))
    assert plain.value == 0.0


def test_a_block_is_64_by_64_pixels_and_a_side():
    found = analyze_ringing(as_image(edge_picture(shape=(384, 200))))
    # rows 24 to 359 are in 6 blocks of 64 rows, the edge in one column of blocks, two sides
    assert np.unique(found.sides.block).size == 12


def test_the_reading_has_its_checks_and_hide_check_fails_when_the_mean_edge_is_too_noisy(lowpassed):
    _, clean = lowpassed
    assert [c.name for c in clean.checks] == ["enough_straight_edges", "ripples_would_show"]
    assert all(c.passed for c in clean.checks) and clean.could_hide == ()
    _, loud = read_of(stripes(lambda d: blur_step(d, 1.0), noise=12.0, seed=4))
    hide = next(c for c in loud.checks if c.name == "ripples_would_show")
    assert loud.value is not None and loud.details["smallest_ripple_seen"] > 0.01
    assert not hide.passed and kind_of("ripples_would_show") == "hide"
    assert loud.could_hide == ("ripples_would_show",) and loud.checks_passed


def test_the_reading_in_the_table_and_its_details(lowpassed):
    found, result = lowpassed
    assert result.name == "ringing" and result.version == 2 and result.use == "judge"
    assert READINGS["ringing"].version == 2 and "ringing_added" in READINGS
    assert result.unit == "fraction of the edge height" and result.spread is None
    assert result.details["edge_height_median_in_8bit_levels"] == pytest.approx(HEIGHT, abs=1.5)
    assert result.details["edge_sides_used"] == found.sides.u.shape[0]
    assert result.details["places_found"] == found.candidates
    assert result.details["blocks"] == found.profile.blocks
    assert len(result.blind_spots) >= 5


def test_sixteen_bit_and_eight_bit_give_the_same_reading_and_levels_follow_the_scale():
    values = stripes(lowpass_step)
    eight = as_image(values)
    wide = from_array(np.rint(np.clip(values, 0, 255) * 257).astype(np.uint16), transfer="srgb")
    a = ringing_reading(analyze_ringing(eight), eight)
    b = ringing_reading(analyze_ringing(wide), wide)
    assert (
        b.value == pytest.approx(a.value, rel=0.02) and b.details["swings"] == a.details["swings"]
    )
    assert b.details["edge_height_median_in_8bit_levels"] == pytest.approx(
        a.details["edge_height_median_in_8bit_levels"], rel=0.02
    )


def test_where_the_scale_is_unknown_the_levels_are_none_and_the_value_is_not():
    values = stripes(lowpass_step) / 255 * 2.0
    image = from_array(values.astype(np.float32), transfer="linear")
    assert image.white_assumed and image.above_white
    result = ringing_reading(analyze_ringing(image), image)
    assert result.details["edge_height_median_in_8bit_levels"] is None
    assert result.value is not None and result.value > 0.03


def test_colour_float_constant_odd_and_tiny_pictures_give_a_value_or_a_reason_without_a_warning():
    g = np.random.default_rng(1)
    gray = stripes(lowpass_step)
    colour = np.stack([gray, gray * 0.9, gray * 0.8], axis=-1)
    pictures = [
        np.clip(colour, 0, 255).astype(np.uint8),
        np.clip(gray, 0, 255).astype(np.uint8)[:, :, None],
        (np.clip(gray, 0, 255) / 255).astype(np.float32),
        np.full((50, 50), 7, dtype=np.uint8),
        g.integers(0, 255, (1, 1)).astype(np.uint8),
        g.integers(0, 255, (5, 7)).astype(np.uint8),
        g.integers(0, 255, (47, 49)).astype(np.uint8),
        np.clip(gray, 0, 255).astype(np.uint8)[:133, :257],
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for arr in pictures:
            image = from_array(arr, transfer="srgb")
            result = ringing_reading(analyze_ringing(image), image)
            assert result.value is None or result.value >= 0
            assert result.value is not None or result.details["reason"]
            json.dumps(result.to_dict(), allow_nan=False)


def test_the_same_picture_gives_the_same_reading_twice(lowpassed):
    again = read_of(stripes(lowpass_step))[1]
    assert again.value == lowpassed[1].value and again.details == lowpassed[1].details


def test_the_block_of_the_report_holds_the_mean_profile_as_distance_height_scatter(lowpassed):
    found, _ = lowpassed
    block = ringing_block(found)
    assert len(block["profile"]) == 22
    first = block["profile"][1]
    assert set(first) == {"distance", "height", "scatter"} and first["distance"] == 1.5
    assert first["height"] == pytest.approx(found.profile.mean[1])
    none = ringing_block(read_of(BASE + np.zeros((60, 60)))[0])
    assert none["profile"] is None
    json.dumps(block, allow_nan=False)


def test_the_report_lists_the_squares_that_hold_the_edges_read():
    # One step from 80 to 140 at column 224. Its pixels, 223 and 224, lie in the squares of
    # columns 192 to 255. 24 pixels at each end of 400 rows are left out, so rows 24 to 375 are
    # read, in the squares that start at row 0, 64, 128, 192, 256 and 320.
    step = np.full((400, 448), 80.0)
    step[:, 224:] = 140.0
    step += 0.6 * np.random.default_rng(5).standard_normal(step.shape)
    rows = [0, 64, 128, 192, 256, 320]
    upright = ringing_block(analyze_ringing(as_image(step)))
    assert [(q["x"], q["y"]) for q in upright["squares"]] == [(192, y) for y in rows]
    lying = ringing_block(analyze_ringing(as_image(step.T)))
    assert [(q["x"], q["y"]) for q in lying["squares"]] == [(x, 192) for x in rows]
    for block in (upright, lying):
        assert sum(q["edge_sides"] for q in block["squares"]) == block["edge_sides_used"]
    flat = ringing_block(analyze_ringing(as_image(BASE + np.zeros((400, 448)))))
    assert flat["squares"] == []


def test_crossing_finds_where_a_profile_passes_the_middle():
    # a profile that is 0 up to bin 21, 10 from bin 22: the middle 5 lies between the centres of
    # bins 21 and 22, at the edge, x = 0 exactly half way (-0.5 + 0.5 = 0)
    profile = np.zeros((2, rg.BINS))
    profile[0, 22:] = 10.0
    profile[1, 24:] = 10.0
    z = crossing(profile)
    assert z[0] == pytest.approx(0.0)
    assert z[1] == pytest.approx(2.0)
    assert np.isnan(crossing(np.zeros((1, rg.BINS)))[0])


# --- the report, the command and the printed line ------------------------------------------------


def texts():
    return {
        "ripples": Result(
            "ringing",
            0.023,
            "fraction of the edge height",
            None,
            (),
            {
                "swings": 6,
                "edge_sides_used": 412,
                "halo_strength": 0.0,
                "highest_point_past_the_level": 0.079,
                "deepest_swing_back": 0.044,
            },
        ),
        "halo": Result(
            "ringing",
            0.0,
            "fraction of the edge height",
            None,
            (),
            {"swings": 1, "edge_sides_used": 300, "halo_strength": 0.05},
        ),
        "none": Result(
            "ringing",
            0.0,
            "fraction of the edge height",
            None,
            (),
            {"swings": 0, "edge_sides_used": 300, "smallest_ripple_seen": 0.004},
        ),
        "off": Result(
            "ringing", None, "fraction of the edge height", None, (), {"reason": "too few"}
        ),
    }


def test_the_printed_line_for_ripples_a_halo_none_and_no_value():
    t = texts()
    assert ringing_line(t["ripples"]) == (
        "ringing: ripples of 2.3% of the edge height beside straight edges "
        "(6 swings, up to 7.9% past the level and 4.4% back, 412 edge sides)"
    )
    assert ringing_line(t["halo"]) == "ringing: none; a sharpening halo of 5.0% (1 swing)"
    assert ringing_line(t["none"]) == (
        "ringing: none; no ripple of 0.4% of the edge height or more beside 300 edge sides"
    )
    assert ringing_line(t["off"]) == "ringing: not measured (too few)"
    shape = {"swings": 1, "sharp_cut_found": True, "sharp_cut_period_in_pixels": 4.2}
    by_shape = Result("ringing", 0.02, "x", None, (), {**t["ripples"].details, **shape})
    assert ringing_line(by_shape) == (
        "ringing: ripples of 2.0% of the edge height beside straight edges (the shape left by "
        "cutting off all waves finer than 4.2 pixels, 412 edge sides)"
    )
    hidden = Result(
        "ringing",
        0.023,
        "x",
        None,
        (Check("ripples_would_show", False, "n"),),
        t["ripples"].details,
    )
    assert "could hide something" in ringing_line(hidden)


def added_text(value, more=False, **extra):
    details = {
        "swings": 3,
        "edge_sides_used": 120,
        "highest_point_past_the_level": 0.06,
        "deepest_swing_back": 0.02,
        "reference_strength": 0.012,
        "test_strength": 0.04,
        "reference_rings_more": more,
        "whose_ripples_unknown": False,
        "difference_strength": 0.025,
        "smallest_ripple_seen": 0.004,
        "sharp_cut_found": False,
        "test_halo_strength": 0.0,
        "reference_halo_strength": 0.0,
        **extra,
    }
    return Result("ringing_added", value, "x", None, (), details)


def test_the_printed_line_for_what_the_test_picture_added():
    assert added_ringing_line(added_text(0.031)) == (
        "ringing the reference does not have: ripples of 3.1% of the edge height (3 swings, "
        "up to 6.0% past the level and 2.0% back, 120 edge sides); the reference's own are 1.2%"
    )
    assert added_ringing_line(added_text(0.0, more=True)) == (
        "ringing the reference does not have: none; the reference rings more than the test "
        "picture does, by ripples of 2.5% of the edge height (the reference's own 1.2%, the test "
        "picture's 4.0%)"
    )
    assert added_ringing_line(added_text(0.0, more=True, sharp_cut_found=True)) == (
        "ringing the reference does not have: none; the two pictures differ by ripples of 2.5% of "
        "the edge height, and their sign says that they are the reference's (read alone, the "
        "reference shows 1.2% and the test picture 4.0%)"
    )
    none = (
        "ringing the reference does not have: none (beside 120 edge sides, ripples of 0.4% "
        "would show)"
    )
    assert added_ringing_line(added_text(0.0, swings=0)) == none
    # A halo is named when the difference shows it and it is the test picture's.
    halo = {"test_halo_strength": 0.06, "reference_halo_strength": 0.01}
    assert added_ringing_line(added_text(0.0, swings=1, **halo)) == (
        "ringing the reference does not have: none; a sharpening halo of 6.0% (the reference's "
        "own 1.0%)"
    )
    assert added_ringing_line(added_text(0.0, swings=0, **halo)) == none
    halo = {"test_halo_strength": 0.01, "reference_halo_strength": 0.06}
    assert added_ringing_line(added_text(0.0, swings=1, **halo)) == none
    assert added_ringing_line(added_text(0.0, whose_ripples_unknown=True)) == (
        "ringing the reference does not have: none counted; the two pictures differ by ripples of "
        "2.5% of the edge height (3 swings, up to 6.0% past the level and 2.0% back, 120 edge "
        "sides), and neither alone shows whose they are"
    )
    shape = {"swings": 1, "sharp_cut_found": True, "sharp_cut_period_in_pixels": 4.0}
    assert added_ringing_line(added_text(0.031, **shape)) == (
        "ringing the reference does not have: ripples of 3.1% of the edge height (the shape left "
        "by cutting off all waves finer than 4.0 pixels, 120 edge sides); the reference's own are "
        "1.2%"
    )
    off = Result("ringing_added", None, "x", None, (), {"reason": "no shift"})
    assert added_ringing_line(off) == (
        "ringing the reference does not have: not measured (no shift)"
    )


def test_the_command_prints_the_line_and_writes_the_block(tmp_path, capsys):
    from PIL import Image

    path = tmp_path / "stripes.png"
    Image.fromarray(np.clip(np.rint(stripes(lowpass_step)), 0, 255).astype(np.uint8)).save(path)
    out = tmp_path / "report.json"
    assert main([str(path), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    line = next(row for row in text.splitlines() if row.startswith("ringing:"))
    assert "ripples of" in line and "straight edges" in line
    report = json.loads(out.read_text())
    assert len(report["ringing"]["profile"]) == 22
    assert any(r["name"] == "ringing" for r in report["results"])


def test_analyze_pairs_carries_the_block_and_the_reading_for_both_kinds_of_pair():
    values = stripes(lowpass_step)
    reference = stripes(lambda d: blur_step(d, 1.2), seed=2)
    pairs = [
        (as_image(values), None),
        (as_image(values), as_image(reference)),
    ]
    for done in analyze_pairs(pairs):
        assert done.error is None
        assert len(done.report["ringing"]["profile"]) == 22
        assert any(r["name"] == "ringing" for r in done.report["results"])


# --- the reference ------------------------------------------------------------------------------


def moved(values):
    """The reference as `compare` gives it to the reading: on the scale where full scale is 1."""
    return values / 255.0


def added_of(test, reference, gain=1.0, row0=0, column0=0, usable=None, limited=None):
    image = as_image(test)
    found = analyze_ringing(image)
    x = moved(np.clip(np.rint(reference), 0, 255))
    ok = np.ones(x.shape, dtype=bool) if usable is None else usable
    at_limit = np.zeros(x.shape, dtype=bool) if limited is None else limited
    return found, ringing_added(found, x, ok, at_limit, gain, row0, column0)


def mixed(k, sigma=1.2, seed=1, **kw):
    """A cut step with its ripples scaled by k, on top of a blur: k = 0 is a blur, 1 a cut step."""
    return stripes(lambda d: (1 - k) * blur_step(d, sigma) + k * lowpass_step(d), seed=seed, **kw)


def test_ripples_only_the_test_picture_has_are_added_and_the_reference_has_none():
    # Cut step against a blur: the difference is the cut step's response less the blur's, whose
    # bin means are those of the two integrals.
    found, got = added_of(mixed(1.0), mixed(0.0, seed=2))
    result = ringing_added_reading(got, (), None)
    expected = bins_of(lowpass_step) - bins_of(lambda t: blur_step(t, 1.2))
    assert got.reference.swings == 0 and got.test.swings == swings_of(bins_of(lowpass_step))
    assert got.difference.swings == swings_of(expected)
    assert result.value == pytest.approx(strength_of(expected), rel=0.1)
    assert not got.reference_rings_more
    assert result.details["reference_strength"] == 0 and result.details["swings"] >= 2
    assert result.name == "ringing_added"


def test_ripples_only_the_reference_has_count_for_nothing_and_the_details_say_so():
    # The difference shows the reference's ripples with the sign turned: two or more swings, but
    # the test picture's own profile has none.
    found, got = added_of(mixed(0.0), mixed(1.0, seed=2))
    result = ringing_added_reading(got, (), None)
    assert got.difference.swings >= 2 and got.test.swings == 0 and got.reference.swings >= 2
    assert result.value == 0.0 and result.details["reference_rings_more"] is True


def test_a_halo_only_the_test_picture_has_is_in_the_details_and_is_no_ringing():
    found, got = added_of(stripes(unsharp_step), stripes(lambda d: blur_step(d, 1.0), seed=2))
    result = ringing_added_reading(got, (), None)
    assert result.value == 0.0 and result.details["swings"] == 1
    assert result.details["test_halo_strength"] == pytest.approx(
        strength_of(bins_of(unsharp_step)), rel=0.1
    )
    assert result.details["reference_halo_strength"] == 0.0
    assert result.details["reference_rings_more"] is False


def test_a_reference_without_ripples_does_not_ring_more_whatever_the_difference_shows():
    ripples = read_profile(*profile_from([(2, 0.05), (4, -0.05), (6, 0.05)]))
    flat = read_profile(*profile_from([]))
    halo = read_profile(*profile_from([(2, 0.05)]))
    assert ripples.swings == 3 and flat.swings == 0 and halo.swings == 1
    for test, reference, more in ((halo, flat, False), (flat, halo, False), (flat, ripples, True)):
        got = AddedRinging(test, reference, ripples, 10, {}, 1.0)
        assert got.reference_rings_more is more and got.value == 0.0
        assert got.whose_ripples_unknown is not more


def test_ripples_of_the_difference_that_neither_picture_shows_alone_are_named_with_a_warning():
    # Edges as unlike each other as a photo's: the same scatter of 20% of the edge in both
    # pictures hides ripples of 5% in each mean and drops out of the difference.
    ripples = [(2, 0.05), (4, -0.05), (6, 0.05)]
    test, block = profile_from(ripples)
    plain, _ = profile_from([])
    unlike = np.zeros_like(test)
    unlike[:, 1:12] = 0.2 * np.random.default_rng(6).standard_normal((test.shape[0], 11))
    for a, b, sign in ((test, plain, 1), (plain, test, -1)):
        difference = a - b
        got = AddedRinging(
            read_profile(a + unlike, block),
            read_profile(b + unlike, block),
            read_profile(difference, block),
            10,
            {},
            1.0,
        )
        assert got.test.swings < 2 and got.reference.swings < 2
        assert got.difference.swings >= 2, sign
        result = ringing_added_reading(got, (), None)
        assert result.value == 0.0 and result.details["whose_ripples_unknown"] is True
        assert result.could_hide == ("ripples_have_an_owner",) and result.checks_passed
        assert result.details["difference_strength"] == pytest.approx(value_of(got.difference))
        assert result.details["difference_strength"] > 0.02
        assert "none counted" in added_ringing_line(result)
    clear = AddedRinging(
        read_profile(test, block), read_profile(plain, block), read_profile(test, block), 10, {}, 1
    )
    assert not clear.whose_ripples_unknown
    assert not ringing_added_reading(clear, (), None).could_hide


def test_the_sign_of_the_shape_says_whose_ripples_they_are():
    # Edges of unlike sharpness, each as sharp in one picture as its neighbour is in the other:
    # the difference holds tails of both signs, and plus or minus 0.25 of a cut in every block.
    blurs = np.array([ideal(lambda t, s=s: blur_step(t, s)) for s in TAILS * 2])
    k = 0.25
    ringing = (1 - k) * np.roll(blurs, 1, axis=0) + k * cut(4.0)
    block = np.arange(blurs.shape[0])

    def pair(test, reference):
        profiles = (read_profile(u, block) for u in (test, reference, test - reference))
        return AddedRinging(*profiles, test.shape[0], {}, 1.0)

    mine = pair(ringing, blurs)
    assert mine.difference.swings < 2 and mine.test_rings_more
    assert mine.value == pytest.approx(mine.difference.shape.strength) and mine.value > 0.005
    theirs = pair(blurs, ringing)
    assert theirs.value == 0.0 and theirs.reference_rings_more
    assert theirs.strength == pytest.approx(mine.value)
    assert not mine.whose_ripples_unknown and not theirs.whose_ripples_unknown


def test_the_sign_of_the_shape_goes_before_the_pictures_own_ripples():
    # The difference holds the cut with its sign turned: the reference's, though the test
    # picture's own mean edge rings and the reference's own does not.
    own = blocks_of([0.5 * cut(4.0)] * 10)
    flat = blocks_of([np.zeros(22)] * 10)
    turned = blocks_of([-0.5 * cut(4.0)] * 10)
    got = AddedRinging(own, flat, turned, 10, {}, 1.0)
    assert got.value == 0.0 and got.reference_rings_more
    # Between edges of unlike sharpness too the turned ripples count as found by the check.
    rows = [ideal(lambda t, s=s: blur_step(t, s)) - 0.35 * cut(5.0) for s in TAILS * 4]
    got = AddedRinging(flat, own, blocks_of(rows), 20, {}, 1.0)
    assert got.reference_rings_more and got.difference.smallest > 0.01
    checks = {c.name: c.passed for c in ringing_added_reading(got, ()).checks}
    assert checks["ripples_would_show"] and checks["ripples_have_an_owner"]


def test_ripples_both_have_alike_cancel_in_the_difference():
    found, got = added_of(mixed(1.0), mixed(1.0, seed=2))
    assert got.test.swings == 6 and got.reference.swings == 6
    assert got.difference.swings == 0 and got.value == 0.0 and not got.reference_rings_more


def test_a_test_picture_that_rings_less_than_the_reference_has_added_nothing():
    # 0.4 of the ripples against 1.0: the difference rings, with the sign turned, and the test
    # picture's own ripples are weaker than the reference's.
    found, got = added_of(mixed(0.4), mixed(1.0, seed=2))
    assert got.test.swings >= 2 and got.difference.swings >= 2
    assert value_of(got.test) < value_of(got.reference)
    assert got.value == 0.0 and got.reference_rings_more


def test_a_test_picture_that_rings_more_than_the_reference_has_added_the_difference():
    # Against 0.4 of the ripples on a blur the difference is 0.6 (cut step less blur).
    found, got = added_of(mixed(1.0), mixed(0.4, seed=2))
    expected = 0.6 * (bins_of(lowpass_step) - bins_of(lambda t: blur_step(t, 1.2)))
    assert value_of(got.test) > value_of(got.reference)
    assert got.value == pytest.approx(strength_of(expected), rel=0.12)
    assert not got.reference_rings_more


def value_of(profile):
    return rg.value_of(profile)


def test_the_reference_is_taken_at_the_gain_the_comparison_measured():
    # A reference with half the contrast and 100 levels of offset: the gain 2 brings its ripples
    # to the test picture's size and they cancel; at gain 1 they would not.
    test = mixed(1.0)
    half = (test - BASE) * 0.5 + 40.0
    found, right = added_of(test, half, gain=2.0)
    _, wrong = added_of(test, half, gain=1.0)
    assert right.value == 0.0 and right.difference.swings == 0
    assert wrong.difference is not None and wrong.difference.swings >= 2
    assert right.gain == 2.0


@pytest.mark.parametrize("angle", [0.0, 90.0])
def test_the_compared_area_may_start_anywhere_in_the_test_picture(angle):
    # Vertical edges do not tell a wrong row from a right one, horizontal edges do not tell a
    # wrong column: both directions are tried.
    test = mixed(1.0, angle=angle)
    found = analyze_ringing(as_image(test))
    reference = moved(np.rint(mixed(0.0, seed=2, angle=angle)))
    full = ringing_added(
        found, reference, np.ones(test.shape, bool), np.zeros(reference.shape, bool), 1.0, 0, 0
    )
    crop = reference[40:340, 20:490]
    part = ringing_added(
        found, crop, np.ones(crop.shape, bool), np.zeros(crop.shape, bool), 1.0, 40, 20
    )
    assert part.sides <= full.sides
    assert part.value == pytest.approx(full.value, rel=0.1)
    assert (part.sides < full.sides) == (angle == 0.0)
    for wrong in ((0, 0), (20, 40)):
        off = ringing_added(
            found, crop, np.ones(crop.shape, bool), np.zeros(crop.shape, bool), 1.0, *wrong
        )
        assert off.difference is None or off.value != pytest.approx(full.value, rel=0.1)


def test_places_whose_reference_has_an_unusable_pixel_are_left_out():
    test = mixed(1.0)
    found = analyze_ringing(as_image(test))
    x = moved(np.rint(mixed(0.0, seed=2)))
    ok = np.ones(x.shape, bool)
    ok[200, 61:64] = False
    ok[:, 400:402] = False
    got = ringing_added(found, x, ok, np.zeros(x.shape, bool), 1.0, 0, 0)
    assert got.left_out["reference pixel not usable"] >= 5
    assert got.sides < found.sides.u.shape[0]
    x_bad = x.copy()
    x_bad[150, 60:64] = np.nan
    nan = ringing_added(
        found, x_bad, np.ones(x.shape, bool), np.zeros(x_bad.shape, bool), 1.0, 0, 0
    )
    assert nan.left_out["reference pixel not usable"] >= 1


def test_a_side_where_the_reference_is_at_a_limit_is_left_out_and_the_other_side_is_kept():
    # The reference's bright stripes are clipped and hold no ripples; those of the test picture
    # are not. The dark sides are the same in both, so nothing was added.
    test = mixed(1.0)
    top = BASE + HEIGHT
    clipped = np.minimum(test, top)
    found, wrong = added_of(test, clipped)
    assert np.abs(wrong.difference.mean[1:12]).max() > 0.01
    _, right = added_of(test, clipped, limited=np.rint(clipped) >= top)
    bright = int(np.count_nonzero(found.sides.sign > 0))
    assert right.left_out == {"reference pinned or piled": bright}
    assert right.sides == found.sides.sign.size - bright > 0
    assert right.value == 0.0 and np.abs(right.difference.mean[1:12]).max() < 0.001


def test_no_value_and_the_reason_when_the_reference_was_not_moved():
    reading = ringing_added_reading(None, (), "the shift could not be read")
    assert reading.value is None and reading.details["reason"] == "the shift could not be read"
    assert len(reading.blind_spots) >= 5


def test_too_few_blocks_in_the_difference_give_no_value():
    found = analyze_ringing(as_image(edge_picture()))
    got = ringing_added(
        found,
        moved(np.rint(edge_picture(seed=9))),
        np.ones((200, 200), bool),
        np.zeros((200, 200), bool),
        1.0,
        0,
        0,
    )
    result = ringing_added_reading(got, (), None)
    assert result.value is None and "blocks" in result.details["reason"]
    assert not next(c for c in result.checks if c.name == "enough_straight_edges").passed


def grid_scene(response, seed=1):
    """Stripes across and down at once, so that the shift between two copies can be read."""
    across = stripes(response, shape=(384, 512), seed=seed)
    down = stripes(response, shape=(512, 384), seed=seed + 50).T
    return across + down - BASE


def test_the_comparison_gives_the_reading_and_the_map_carries_its_block():
    from noise_analyzer.compare import map_block

    cut = as_image(grid_scene(lowpass_step))
    blurred = as_image(grid_scene(lambda d: blur_step(d, 1.2), seed=2))
    both = compare_all(cut, blurred)
    result = next(r for r in both.results if r.name == "ringing_added")
    assert result.value is not None and result.value > 0.03
    assert result.details["reference_rings_more"] is False
    assert both.difference_map.ringing is not None
    block = map_block(both.difference_map, both.pair)["ringing_added"]
    assert len(block["difference_profile"]) == 22 and block["reference_rings_more"] is False
    # the picture against itself: nothing is added
    same = next(r for r in compare_all(cut, cut).results if r.name == "ringing_added")
    assert same.value == 0.0
    # only the reference rings
    back = next(r for r in compare_all(blurred, cut).results if r.name == "ringing_added")
    assert back.value == 0.0 and back.details["reference_rings_more"] is True


def test_the_edges_of_the_single_reading_are_used_when_given_and_found_when_not():
    cut = as_image(grid_scene(lowpass_step))
    blurred = as_image(grid_scene(lambda d: blur_step(d, 1.2), seed=2))
    given = compare_all(cut, blurred, ringing=analyze_ringing(cut))
    alone = compare_all(cut, blurred)
    first = next(r for r in given.results if r.name == "ringing_added")
    second = next(r for r in alone.results if r.name == "ringing_added")
    assert first.value == second.value and first.details == second.details


def test_unrelated_pictures_have_no_shift_and_so_no_value_and_a_tiny_pair_no_map():
    g = np.random.default_rng(1)
    a = as_image(128 + 30 * g.standard_normal((160, 200)))
    b = as_image(128 + 30 * g.standard_normal((160, 200)))
    both = compare_all(a, b)
    result = next(r for r in both.results if r.name == "ringing_added")
    if both.difference_map is not None:
        assert result.value is None and "shift" in str(result.details["reason"])
    tiny = compare_all(as_image(np.full((6, 6), 5.0)), as_image(np.full((6, 6), 5.0)))
    assert next(r for r in tiny.results if r.name == "ringing_added").value is None


def test_a_place_found_on_a_frame_edge_is_read_with_the_row_shift_the_right_way():
    # The reference is the cropped area; rows 10.. of the test picture are its row 0.
    test = mixed(1.0)
    found = analyze_ringing(as_image(test))
    x = moved(np.rint(test))[10:, 20:]
    got = ringing_added(found, x, np.ones(x.shape, bool), np.zeros(x.shape, bool), 1.0, 10, 20)
    # the test picture against itself, cropped: the difference holds nothing but noise
    assert got.difference.swings == 0 and got.value == 0.0
    wrong = ringing_added(found, x, np.ones(x.shape, bool), np.zeros(x.shape, bool), 1.0, 20, 10)
    assert wrong.difference is None or wrong.difference.swings > 0
