"""A test picture that lost detail (enlarged, say) against its true picture.

Two additions read such a pair: `stray_pixels_not_in_reference` (the strays of the test picture
that the reference does not explain) and, for each pattern of `periodic_peaks_added`, whether the
reference has it too (`reference_has_it`). Expected values come from the formulas of
`stray_reference.py` and `periodic_reference.py` worked by hand, or from what is planted.
"""

import functools
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from test_aligned import scenes
from test_periodic_added import banded_pair, eight_bit

from noise_analyzer import from_array
from noise_analyzer.cli import _reference_has_words, main
from noise_analyzer.compare import ACROSS_ONLY, compare_all, map_block
from noise_analyzer.pairs import analyze_pairs
from noise_analyzer.periodic import Pattern, Waves
from noise_analyzer.periodic_added import ADDED_WAVES_NAME
from noise_analyzer.periodic_reference import (
    HAS_IT_SHARE,
    HIDDEN,
    OUT_OF_STEP,
    OUT_OF_STEP_SHARE,
    STANDS_OUT,
    STRONGER,
    UNMEASURED,
    PatternInReference,
    milder_fine_detail,
    patterns_in_reference,
)
from noise_analyzer.readings import READINGS
from noise_analyzer.result import Check, Result
from noise_analyzer.stray import RESIDUAL_SPREAD, find_strays
from noise_analyzer.stray_reference import (
    NO_SHIFT,
    NOT_IN_REFERENCE_NAME,
    not_in_reference,
    not_in_reference_block,
    strays_of,
)

WHITE = 255.0
ADDED = "stray_pixels_added"
FINE = "fine_detail_kept"
BAR = 5 * RESIDUAL_SPREAD * 1.0  # levels: k x 0.9715 x sigma of 1 level
WHITES = [255.0, 65535.0, 1.0]  # 8 bit, 16 bit and float pictures: full scale in file units


# ---------- by hand: the two rules on arrays whose answer follows from the formula ----------


def hand(
    test_dots=(),
    ref_dots=(),
    gain=1.0,
    size=(40, 40),
    plateau=None,
    usable=None,
    at=(0, 0),
    white=WHITE,
    base=100.0,
    window_sigma=None,
    difference_less=(),
    ref_base=None,
):
    """The two rules on a flat test picture and a flat reference (both `base` levels of 255) with
    dots, no noise, a sigma of 1 level.

    `test_dots` and `ref_dots` map a place of the compared area to the height added, in levels of
    255. The offset leaves a flat difference of 0 for any gain. `plateau` raises a 7 x 7 square of
    the reference by 80 round that place. `at` is where the compared area starts in the test
    picture, which ends with the area. `white` is the full scale of the test picture in file units
    and `window_sigma` the sigma of the search's window, in levels, where it is not the picture's.
    `difference_less` maps a place to what is taken from the difference there by hand, in levels.
    `ref_base` is the level of the flat reference where it is not the test picture's (the whole
    difference is then `gain x (base - ref_base)`)."""
    scale = white / 255
    full = np.full((at[0] + size[0], at[1] + size[1]), float(base))
    x = np.full(size, float(base if ref_base is None else ref_base))
    for place, height in dict(test_dots).items():
        full[place[0] + at[0], place[1] + at[1]] += height
    for place, height in dict(ref_dots).items():
        x[place] += height
    if plateau is not None:
        r, c = plateau
        x[r - 3 : r + 4, c - 3 : c + 4] = 180.0
    picture = from_array(full * scale, white=white, transfer="srgb")
    alone = find_strays(picture.luma, picture.invalid, scale, white=white)
    if window_sigma is not None:
        assert alone.sigma_map is not None
        alone = replace(
            alone,
            sigma=np.full_like(alone.sigma, window_sigma * scale),
            sigma_map=replace(
                alone.sigma_map, grid=np.full_like(alone.sigma_map.grid, window_sigma * scale)
            ),
        )
    y = full[at[0] :, at[1] :]
    difference = y / 255 - gain * x / 255 - base * (1 - gain) / 255
    for place, less in dict(difference_less).items():
        difference[place] -= less / 255
    ok = np.ones(size, bool) if usable is None else usable
    found = not_in_reference(alone, x / 255, difference, ok, gain, picture, at[0], at[1])
    return found, alone


def places(found):
    return {(int(y), int(x)) for y, x in zip(found.kept.ys, found.kept.xs, strict=True)}


P = (20, 20)


def test_a_dot_of_40_in_a_flat_test_picture_and_a_flat_reference_is_found():
    found, alone = hand({P: 40})
    # r_y = 40, nothing stands out in the reference (e = 0), d = 40: 40 - 0 > 4.86 and 40 > 4.86.
    assert alone.flagged == 1 and places(found) == {P}
    assert found.alone == 1 and found.reference_too == 0 and found.difference_does_not == 0
    assert found.not_tested == 0
    assert found.stands_out[0] == pytest.approx(0.0)


def test_the_same_dot_in_both_pictures_is_the_references_and_is_left_out():
    found, _ = hand({P: 40}, {P: 40})
    # e = g x 40 = 40: 40 - 40 = 0 is under the bar, so the reference stands out there too.
    assert places(found) == set() and found.reference_too == 1 and found.difference_does_not == 0


def test_a_dot_of_80_over_a_reference_dot_of_40_keeps_what_the_reference_does_not_explain():
    found, _ = hand({P: 80}, {P: 40})
    # 80 - 40 = 40 > 4.86 and d = 80 - 40 = 40 > 4.86.
    assert places(found) == {P}
    assert found.stands_out[0] == pytest.approx(40.0)


def test_a_reference_dot_on_the_other_side_does_not_explain_a_bright_one():
    found, _ = hand({P: 40}, {P: -40})
    # s r_x = -40, which is under 0, so e = 0; d = 40 - (-40) = 80 to the same side as the dot.
    assert places(found) == {P} and found.reference_too == 0
    assert found.stands_out[0] == pytest.approx(0.0)


def test_a_difference_that_does_not_stand_out_to_the_same_side_leaves_the_pixel_out():
    # The reference has a plateau of 180 under the dot (140): e = 0 (a plateau is not a residual
    # inside it) but d = 140 - 180 = -40, the opposite side, so the second rule fails.
    found, alone = hand({P: 40}, plateau=P)
    assert alone.flagged == 1
    assert places(found) == set() and found.difference_does_not == 1 and found.reference_too == 0


def test_a_reference_dot_in_the_3_by_3_places_explains_a_pixel_and_one_two_away_does_not():
    diagonal, _ = hand({P: 40}, {(21, 21): 40})
    assert places(diagonal) == set() and diagonal.reference_too == 1
    beside, _ = hand({P: 40}, {(20, 21): 40})
    assert places(beside) == set() and beside.reference_too == 1
    two_away, _ = hand({P: 40}, {(22, 20): 40})
    # The residual of the reference at (22, 20) is 40 but is not one of the 9 places round P;
    # the residual at (21, 20) is 0, as one outlier does not move its window's median.
    assert places(two_away) == {P} and two_away.reference_too == 0


def test_a_gain_of_one_half_takes_half_of_the_reference_dot_off():
    # g = 0.5 and a dot of 80 in the reference: e = 0.5 x 80 = 40, and 40 - 40 = 0: left out.
    explained, _ = hand({P: 40}, {P: 80}, gain=0.5)
    assert places(explained) == set() and explained.reference_too == 1
    # A dot of 40: e = 20; 40 - 20 = 20 > 4.86 and d = 40 - 0.5 x 40 = 20 > 4.86: kept.
    partly, _ = hand({P: 40}, {P: 40}, gain=0.5)
    assert places(partly) == {P}
    assert partly.stands_out[0] == pytest.approx(20.0)
    # A dot of 8: e = 4; 36 > 4.86.
    little, _ = hand({P: 40}, {P: 8}, gain=0.5)
    assert places(little) == {P} and little.stands_out[0] == pytest.approx(4.0)


def test_the_bar_is_k_times_the_residual_spread_times_sigma():
    # A test dot of 40 over a reference dot of 35.5 leaves 4.5 < 4.8575; over one of 34.5, 5.5 > it.
    under, _ = hand({P: 40}, {P: 35.5})
    over, _ = hand({P: 40}, {P: 34.5})
    assert BAR == pytest.approx(4.8575, abs=1e-4)
    assert places(under) == set() and places(over) == {P}


def test_strays_that_cannot_be_tested_are_counted_and_the_parts_add_up():
    size = (60, 60)
    dots = {(10, 10): 40, (30, 30): 40, (45, 45): 40, (50, 20): 40}
    ok = np.ones(size, bool)
    ok[47, 47] = False  # two from (45, 45): inside its 5 x 5 places
    # (10, 10) and (50, 20) are tested and kept, (30, 30) is the reference's too and (45, 45) has
    # an unusable pixel in its 5 x 5 places.
    found, alone = hand(dots, {(30, 30): 40}, size=size, usable=ok)
    assert alone.flagged == 4
    assert found.unusable == 1 and found.outside == 0 and found.reference_too == 1
    assert places(found) == {(10, 10), (50, 20)}
    assert (
        found.alone
        == len(places(found)) + found.reference_too + found.difference_does_not + found.not_tested
    )
    # A dot at row 1 of the compared area is within 2 of its edge: its 5 x 5 places are not all
    # there, so it is not tested. The area starts at (9, 4) of the test picture, whose places are
    # listed.
    edge, _ = hand({(1, 20): 40, (30, 30): 40}, size=size, at=(9, 4))
    assert edge.outside == 1 and edge.alone == 2 and places(edge) == {(39, 34)}


# ---------- by hand: what the rules hide, counted as the search of one picture counts ----------

# A 40 x 40 area tests the pixels whose 5 x 5 places lie inside it: rows and columns 2 to 37.
AREA = 36 * 36


def test_the_pixels_tested_are_those_with_all_their_5_by_5_places_inside_and_usable():
    found, alone = hand({P: 40})
    # The search of the test picture alone tests the pixels with a 3 x 3 window: 38 x 38.
    assert alone.tested == 38 * 38 and found.kept.tested == AREA
    assert found.kept.blind_pixels == AREA
    # 60 x 60 with the pixel (47, 47) unusable: 56 x 56 inside, less the 5 x 5 centres round it.
    ok = np.ones((60, 60), bool)
    ok[47, 47] = False
    holed, _ = hand({P: 40}, size=(60, 60), usable=ok)
    assert holed.kept.tested == 56 * 56 - 25 and holed.kept.blind_pixels == 56 * 56 - 25


@pytest.mark.parametrize("white", WHITES)
@pytest.mark.parametrize(
    ("gain", "base", "hidden", "left_out"),
    [
        (1.0, 100.0, 9, 0),
        (-1.0, 100.0, 9, 0),
        (1.0, 240.0, 0, AREA),
        (-1.0, 240.0, 9, AREA),
        (1.0, 15.0, 9, AREA),
        (-1.0, 15.0, 0, AREA),
    ],
    ids=[
        "gain 1",
        "gain -1",
        "gain 1 near white",
        "gain -1 near white",
        "gain 1 near 0",
        "gain -1 near 0",
    ],
)
def test_a_reference_dot_of_40_hides_a_stray_of_40_in_the_9_places_round_it_on_one_side(
    gain, base, hidden, left_out, white
):
    # A flat picture with no noise: the search alone hides nothing (a stray of 40 stands 40 over
    # its median, the bar is 4.86). A reference dot of 40 has the residual 40 at its own place and
    # 0 at the others (one dot does not move the median), so g r_x is 40 g in the 3 x 3 places of
    # the 9 pixels round it. A stray of 40 on the side of s = 1 (bright) there has 40 - 40 = 0 left
    # over the bar when g = 1, and none left on the dark side: so 9 pairs, all on one side, the
    # bright one for a positive gain and the dark one for a negative one. A pair whose stray of 40
    # would pass 255 (bright) or 0 (dark) is left out instead, and is not counted as hidden.
    found, _ = hand(ref_dots={P: 40}, gain=gain, base=base, white=white)
    kept = found.kept
    assert kept.blind == hidden and kept.blind_left_out == left_out
    assert kept.blind_pixels == AREA
    assert kept.blind_share == pytest.approx(hidden / (2 * AREA - left_out))


@pytest.mark.parametrize("white", WHITES)
@pytest.mark.parametrize(("dot", "hidden"), [(35.1, 0), (35.2, 9)])
def test_the_blind_count_has_the_same_bar_as_the_rule(dot, hidden, white):
    # A stray of 40 over a reference dot of 35.1 has 4.9 left, over the bar of 4.8575: it shows.
    # Over one of 35.2 it has 4.8, under the bar: it is hidden in the 9 places.
    found, _ = hand(ref_dots={P: dot}, white=white)
    assert found.kept.blind == hidden


@pytest.mark.parametrize("white", WHITES)
def test_a_leftover_of_4_9_levels_passes_the_bar_and_one_of_4_8_does_not(white):
    # The bar is 5 x 0.9715 x 1 = 4.8575 levels. A dot of 44.9 over a reference dot of 40 leaves
    # 4.9 in the residual and in the difference; a dot of 44.8 leaves 4.8.
    over, _ = hand({P: 44.9}, {P: 40}, white=white)
    under, _ = hand({P: 44.8}, {P: 40}, white=white)
    assert places(over) == {P} and over.stands_out[0] == pytest.approx(40 * white / 255)
    assert places(under) == set() and under.reference_too == 1 and under.difference_does_not == 0


def test_the_bar_is_the_sigma_of_the_pixels_window_not_the_pictures():
    # A window sigma of 3 levels makes the bar 5 x 0.9715 x 3 = 14.57 levels. A dot of 50 over a
    # reference dot of 40 leaves 10: under it, so the reference explains it (over the picture's 4.86
    # it would be kept). A reference dot of 30 leaves 10 of a stray of 40, which is hidden in the 9
    # places under that bar and shows under the picture's.
    found, alone = hand({P: 50}, {P: 40}, window_sigma=3.0)
    assert alone.flagged == 1 and places(found) == set()
    assert found.reference_too == 1 and found.difference_does_not == 0
    assert hand(ref_dots={P: 30}, window_sigma=3.0)[0].kept.blind == 9
    assert hand(ref_dots={P: 30})[0].kept.blind == 0


def test_with_a_negative_gain_only_a_reference_dot_of_the_other_sign_explains_a_pixel():
    # g = -1 and the offset 200 keep the flat difference at 0. A reference dot of +40 gives
    # g r_x = -40, which is under 0 and takes nothing off (and the difference is 140 + 140 - 200 =
    # 80 at the dot); a dot of -40 gives +40, which explains it (the difference is 0 there).
    same_sign, _ = hand({P: 40}, {P: 40}, gain=-1.0)
    assert places(same_sign) == {P} and same_sign.stands_out[0] == pytest.approx(0.0)
    other_sign, _ = hand({P: 40}, {P: -40}, gain=-1.0)
    assert places(other_sign) == set() and other_sign.reference_too == 1


@pytest.mark.parametrize("white", WHITES)
def test_what_the_reference_stands_out_by_is_listed_in_file_units_and_in_8_bit_levels(white):
    found, _ = hand({P: 80}, {P: 40}, white=white)
    assert places(found) == {P}
    # 80 - 40 = 40 is left; the 40 taken off is 40 of 255 of full scale, in file units and levels.
    assert found.stands_out[0] == pytest.approx(40 * white / 255)
    pixel = not_in_reference_block(found, 255 / white)["pixels"][0]
    assert pixel["reference_stands_out"] == pytest.approx(40 * white / 255)
    assert pixel["reference_stands_out_in_8bit_levels"] == pytest.approx(40.0)


# The second rule: the difference less the median of the nine pixels of it in the rows and columns
# -7, 0 and +9 from the pixel's own (LIGHT_STEPS).
P30 = (30, 30)
HOLES = [(30, 23), (30, 39), (23, 30), (39, 30)]


def usable_without(places_):
    ok = np.ones((60, 60), bool)
    for place in places_:
        ok[place] = False
    return ok


def test_a_dot_in_a_large_area_darker_than_the_reference_is_found():
    # The whole area is 80 darker, d = -80, and -40 at the dot (140 - 180). The nine places
    # (all inside) hold -80 eight times and the dot's -40: the median is -80 and the dot stands
    # out by 40, to the bright side. The raw difference, -40, is on the wrong side.
    found, _ = hand({P30: 40}, ref_base=180.0, size=(60, 60))
    assert places(found) == {P30} and found.difference_does_not == 0


def test_a_pixel_beside_a_band_of_the_difference_that_is_not_wider_than_a_3_by_3_is_left_out():
    # The difference is -36 in the 3 x 3 places round the dot and 40 - 36 = +4 at it, as beside an
    # enlarged edge. It stands out of its own 3 x 3 by 40, but the nine places hold 0
    # eight times: the median is 0 and the dot stands out by 4, between 0 and the bar of 4.8575.
    band = {(20 + a, 20 + b): 36 for a in (-1, 0, 1) for b in (-1, 0, 1)}
    found, alone = hand({P: 40}, difference_less=band)
    assert 0 < 4 < BAR and alone.flagged == 1
    assert places(found) == set() and found.difference_does_not == 1 and found.reference_too == 0


def test_the_bar_of_the_second_rule_is_the_windows_sigma_too():
    # The difference is 10 at the dot and 0 at the nine places: 10 is over the picture's bar (4.86)
    # and under the window's (14.57 for a sigma of 3).
    found, _ = hand({P: 40}, window_sigma=3.0, difference_less={P: 30})
    assert places(found) == set() and found.difference_does_not == 1


def test_a_place_with_no_value_among_the_nine_counts_as_the_pixels_own():
    # The area is 80 darker (see above). With three of the eight places empty (their stored value
    # is -80 all the same) the nine hold the dot's -40 four times and -80 five times: the median
    # is -80. With four empty it is -40 (five times), and the dot stands out by 0.
    three, _ = hand({P30: 40}, ref_base=180.0, size=(60, 60), usable=usable_without(HOLES[:3]))
    assert places(three) == {P30}
    four, _ = hand({P30: 40}, ref_base=180.0, size=(60, 60), usable=usable_without(HOLES))
    assert places(four) == set() and four.difference_does_not == 1


@pytest.mark.parametrize("turned", [False, True], ids=["top edge", "left edge"])
def test_a_place_past_the_areas_edge_is_taken_at_the_edge(turned):
    # The reference is 80 brighter in rows 0 to 5, so d = -80 there and -40 at the dot (3, 20). The
    # nine places: row 3 - 7 = -4 is taken as row 0 (-80 three times), row 3 holds -80, -40, -80,
    # row 12 holds 0 three times: the median is -80. Round the other way the row would be 36, where
    # d is 0: six zeros and the median 0, which would leave the dot out. Turned: columns 0 to 5.
    band = {((k, n) if turned else (n, k)): 80 for n in range(6) for k in range(40)}
    dot = (20, 3) if turned else (3, 20)
    found, _ = hand({dot: 40}, band)
    assert places(found) == {dot}


@pytest.mark.parametrize("side", [1, -1], ids=["bright", "dark"])
@pytest.mark.parametrize("spacing", [4, 7, 8, 9, 16])
def test_dots_that_come_at_a_fixed_spacing_are_found(spacing, side):
    # A dot every `spacing` rows and columns: at most two of -7, 0 and 9 are a multiple of it, so at
    # most four of the nine places hold a dot and the median is 0. With places 8 apart all nine
    # hold one for a spacing of 4 or 8: the median is 40 and no dot stands out.
    lattice = range(10, 50, spacing)
    dots = {(r, c): 40 * side for r in lattice for c in lattice}
    found, alone = hand(dots, size=(60, 60))
    assert alone.flagged == len(dots)
    assert places(found) == set(dots) and found.difference_does_not == 0


@pytest.mark.parametrize("place", [(2, 20), (20, 2), (37, 20), (20, 37)])
def test_what_a_reference_dot_hides_is_counted_at_its_own_place(place):
    # The dot hides a bright stray in the 9 places round it, but the pixels tested end at rows and
    # columns 2 and 37: for a dot on that border 3 of the 9 are not tested, and 6 are left. Counted
    # one row or column off it would be 9 or 3.
    found, _ = hand(ref_dots={place: 40})
    assert found.kept.blind == 6


def test_a_stray_is_hidden_where_the_difference_is_off_at_one_pixel_to_its_side():
    # The difference is +40 at one pixel and 0 elsewhere. A stray of 40 darker there would make it
    # 0, no more than its nine places: hidden on the dark side, at that pixel only (a pixel that
    # has it among its nine sees one place in nine, which moves no median).
    found, _ = hand(difference_less={P: -40})
    assert found.kept.blind == 1 and found.kept.blind_left_out == 0


def test_a_large_area_darker_than_the_reference_hides_nothing():
    # The nine places of every pixel hold -80: a stray of 40 stands out of them by 40.
    found, _ = hand(ref_base=180.0, size=(60, 60))
    assert found.kept.blind == 0


def test_places_with_no_value_count_as_the_pixels_own_in_the_blind_count_too():
    # Four of the eight places of one pixel are empty: its median is its own value on either side
    # whatever the stray, so both sides are hidden there, and at no other pixel (no other has
    # more than two of the holes among its nine).
    found, _ = hand(ref_base=180.0, size=(60, 60), usable=usable_without(HOLES))
    assert found.kept.blind == 2


# ---------- made pictures, enlarged 2 times ----------

Resampling = Image.Resampling


def scene_discs(shape, seed):
    """Hard-edged discs of both signs on a faintly noisy grey."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pixels = np.full(shape, 128.0) + 3 * g.standard_normal(shape)
    for _ in range(90):
        cx, cy, r = g.uniform(0, shape[1]), g.uniform(0, shape[0]), g.uniform(4, 22)
        pixels[np.hypot(xx - cx, yy - cy) < r] += g.choice([-1, 1]) * g.uniform(0.3, 1) * 70
    return pixels


def scene_blocks(shape, seed):
    """Axis-aligned blocks of both signs: long straight edges and corners."""
    g = np.random.default_rng(seed)
    height, width = shape
    pixels = np.full(shape, 128.0) + 2 * g.standard_normal(shape)
    for _ in range(60):
        r0, c0 = int(g.integers(0, height - 8)), int(g.integers(0, width - 8))
        rows, cols = int(g.integers(5, 50)), int(g.integers(5, 50))
        pixels[r0 : r0 + rows, c0 : c0 + cols] += g.choice([-1, 1]) * g.uniform(0.3, 1) * 70
    return pixels


def flat_places(picture, count, seed, reach=3, limit=20.0):
    """`count` places, 7 apart each way and clear of the border, whose 7 x 7 window varies by at
    most `limit` levels: a stray there is not on an edge."""
    height, width = picture.shape
    window = sliding_window_view(picture, (2 * reach + 1, 2 * reach + 1))
    span = window.max(axis=(2, 3)) - window.min(axis=(2, 3))
    ok = np.argwhere(span <= limit) + reach
    ok = ok[(ok[:, 0] >= 8) & (ok[:, 0] < height - 8) & (ok[:, 1] >= 8) & (ok[:, 1] < width - 8)]
    taken = np.zeros(picture.shape, bool)
    chosen = []
    for i in np.random.default_rng(seed + 5).permutation(len(ok)):
        r, c = ok[i]
        if taken[r - 3 : r + 4, c - 3 : c + 4].any():
            continue
        taken[r, c] = True
        chosen.append((int(r), int(c)))
        if len(chosen) == count:
            break
    return chosen


def enlarged(true, resampling, seed, planted=40, levels=40.0):
    """(test, reference, planted places): the reference is the true picture; the test is that
    picture halved by averaging and enlarged again, with `planted` pixels moved by `levels`."""
    reference = np.clip(np.rint(true), 1, 254)
    height, width = reference.shape
    small = Image.fromarray(reference.astype(np.float32)).resize(
        (width // 2, height // 2), Resampling.BOX
    )
    up = np.asarray(small.resize((width, height), resampling)).astype(float)
    spots = flat_places(up, planted, seed)
    test = up.copy()
    for r, c in spots:
        test[r, c] += levels if up[r, c] < 127 else -levels
    return (
        np.clip(np.rint(test), 0, 255).astype(np.uint8),
        reference.astype(np.uint8),
        set(spots),
    )


def read(test, reference, **kw):
    return compare_all(
        from_array(test, transfer="srgb"), from_array(reference, transfer="srgb"), **kw
    )


def by_name(both):
    return {r.name: r for r in both.results}


def kept_places(both):
    found = both.difference_map.not_in_reference
    return {(int(y), int(x)) for y, x in zip(found.kept.ys, found.kept.xs, strict=True)}


def in_the_compared_area(both, spots):
    """The places of `spots` that are tested: at least 2 pixels inside the compared area, which
    the kernel's margin trims from the picture when the shift is a fraction of a pixel (the
    area is symmetric here, as no whole pixel step is taken)."""
    shape = both.pair.shape
    row0, column0 = both.difference_map.row0, both.difference_map.column0
    return {
        (r, c)
        for r, c in spots
        if row0 + 2 <= r < shape[0] - row0 - 2 and column0 + 2 <= c < shape[1] - column0 - 2
    }


def added_places(both):
    found = both.difference_map.strays_in_picture()
    return {(int(y), int(x)) for y, x in zip(found.ys, found.xs, strict=True)}


SHAPE = (240, 320)


@pytest.mark.parametrize("make", [scene_discs, scene_blocks], ids=["discs", "blocks"])
@pytest.mark.parametrize(
    "resampling", [Resampling.BICUBIC, Resampling.NEAREST], ids=["bicubic", "nearest"]
)
@pytest.mark.parametrize("seed", [3, 4])
def test_planted_pixels_of_an_enlarged_picture_are_nearly_all_found_with_few_false_ones(
    make, resampling, seed
):
    test, reference, planted = enlarged(make(SHAPE, seed), resampling, seed)
    assert len(planted) == 40
    both = read(test, reference, aligned=True)
    found, added = kept_places(both), added_places(both)
    false_new, false_added = len(found - planted), len(added - planted)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    # The reading states the share of (pixel, side) pairs where a stray of 40 would be missed. Of 40
    # planted strays the number missed follows a binomial count of that share: allow 4 spreads.
    stated = result.details["blind_share_at_40_levels"]
    assert len(planted - found) <= 40 * stated + 4 * math.sqrt(40 * stated * (1 - stated))
    # The page's test on the difference calls every softened edge a stray. The aim of the reading is
    # under a twentieth of those false ones (the 1 keeps a pair from passing with none at all).
    assert false_added >= 20 * (false_new + 1)
    assert result.value == pytest.approx(len(found) / result.details["pixels_tested"])
    assert not next(c for c in by_name(both)[ADDED].checks if c.name == FINE).passed


def test_the_reading_splits_the_strays_found_alone_and_names_its_checks_and_rule():
    test, reference, _ = enlarged(scene_discs(SHAPE, 3), Resampling.BICUBIC, 3)
    both = read(test, reference, aligned=True)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    d = result.details
    assert result.unit == "fraction" and result.version == 1 and result.use == "judge"
    assert d["found_in_the_test_picture_alone"] == (
        d["flagged"]
        + d["left_out_the_reference_stands_out_too"]
        + d["left_out_the_difference_does_not_stand_out"]
        + d["not_tested"]
    )
    assert d["flagged"] == d["bright"] + d["dark"]
    assert d["left_out_the_reference_stands_out_too"] > 100
    assert (
        d["not_tested"]
        == d["not_tested_outside_the_compared_area"] + d["not_tested_beside_an_unusable_pixel"]
    )
    names = [c.name for c in result.checks]
    # The checks that make the difference valid come first, as under the three parts of it.
    part = by_name(both)["difference_unrelated"]
    assert names[: len(part.checks)] == [c.name for c in part.checks]
    assert names[-4:] == [
        "more_than_noise_alone",
        "share_under_breakdown",
        "strays_would_show",
        "residuals_follow_a_bell_curve",
    ]
    assert FINE not in names and "strays_outnumber_other_marks" not in names
    assert "stray_pixels_added" in " ".join(result.blind_spots)
    spots = " ".join(result.blind_spots)
    for words in ("own texture", "overshoot", "same side"):
        assert words in spots
    assert "taken off" in str(d["rule"]) and "same side" in str(d["rule"])
    assert READINGS[NOT_IN_REFERENCE_NAME].version == 1


def test_fine_detail_kept_of_the_added_pixels_stays_failed_and_says_which_reading_to_read():
    test, reference, _ = enlarged(scene_discs(SHAPE, 3), Resampling.BICUBIC, 3)
    both = read(test, reference, aligned=True)
    check = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
    assert not check.passed and check.note.endswith(
        f"read {NOT_IN_REFERENCE_NAME} for the strays the test picture has"
    )
    # The new reading itself carries no such check.
    assert FINE not in [c.name for c in by_name(both)[NOT_IN_REFERENCE_NAME].checks]


def test_a_picture_that_kept_its_detail_has_the_old_text_on_the_check_and_none_in_the_reading():
    scene = scene_discs(SHAPE, 3)
    g = np.random.default_rng(1)
    both = read(eight_bit(scene + 2 * g.standard_normal(SHAPE)), eight_bit(scene))
    check = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
    assert check.passed and NOT_IN_REFERENCE_NAME not in check.note


def test_the_block_lists_the_kept_pixels_in_the_test_pictures_places_beside_the_added_ones():
    test, reference, planted = enlarged(scene_blocks(SHAPE, 3), Resampling.NEAREST, 3)
    both = read(test, reference, aligned=True)
    block = map_block(both.difference_map, both.pair)
    entry = block[NOT_IN_REFERENCE_NAME]
    assert ADDED in block and entry["unit"] == "file units" and entry["in_8bit_factor"] == 1
    listed = {(p["y"], p["x"]) for p in entry["pixels"]}
    assert listed == kept_places(both) and planted <= listed
    first = entry["pixels"][0]
    assert {"reference_stands_out", "reference_stands_out_in_8bit_levels", "sigma_used"} <= set(
        first
    )
    assert (
        entry["found_in_the_test_picture_alone"]
        == by_name(both)[NOT_IN_REFERENCE_NAME].details["found_in_the_test_picture_alone"]
    )
    json.dumps(block, allow_nan=False)


def test_when_the_shift_is_not_known_there_is_no_value_and_the_reason_is_said():
    g = np.random.default_rng(1)
    a = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    b = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    both = read(a, b)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is None and result.details["reason"] == NO_SHIFT
    assert "shift" in NO_SHIFT and not result.checks_passed
    assert both.difference_map is None or both.difference_map.not_in_reference is None
    if both.difference_map is not None:
        assert map_block(both.difference_map, both.pair)[NOT_IN_REFERENCE_NAME] is None


def test_with_only_the_movement_across_bands_known_there_is_no_value_and_the_reason_is_said():
    test, reference = banded_pair(6.0, 3.0)
    both = read(test, reference)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is None and result.details["reason"] == ACROSS_ONLY
    assert not next(c for c in result.checks if c.name == "shift_measured").passed


def fourier_shift(a, rows, columns):
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fx * columns + fy * rows))).real


@pytest.mark.parametrize("shift", [(3.0, -5.0), (0.4, 0.3)], ids=["whole pixels", "a fraction"])
def test_in_a_shifted_pair_the_places_listed_are_the_test_pictures(shift):
    # A smooth scene with texture, moved by `shift` (rows, columns), a stray of 40 levels in the
    # test picture at a place chosen there.
    f = np.hypot(np.fft.fftfreq(200)[:, None], np.fft.fftfreq(260)[None])
    f[0, 0] = 1
    noise = np.random.default_rng(11).standard_normal((200, 260))
    a = np.fft.ifft2(np.fft.fft2(noise) / f**1.6).real
    reference = 128 + 25 * (a - a.mean()) / a.std()
    moved = fourier_shift(reference, *shift)
    spots = {(60, 90), (100, 150), (140, 70)}
    test = moved + 0.8 * np.random.default_rng(12).standard_normal(moved.shape)
    for r, c in spots:
        test[r, c] += 40
    both = read(eight_bit(test), eight_bit(reference))
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is not None
    assert abs(by_name(both)["shift_y"].value) == pytest.approx(abs(shift[0]), abs=0.1)
    assert spots <= kept_places(both)
    # Strays that are not planted are noise alone: a Poisson count of what the reading expects.
    expected = max(
        result.details["expected_from_noise_alone"], result.details["expected_at_the_bar_used"]
    )
    assert len(kept_places(both) - spots) <= expected + 4 * math.sqrt(expected)
    entry = map_block(both.difference_map, both.pair)[NOT_IN_REFERENCE_NAME]
    assert spots <= {(p["y"], p["x"]) for p in entry["pixels"]}
    assert both.difference_map.row0 > 0 or both.difference_map.column0 > 0 or shift == (0.0, 0.0)


# ---------- with and without --aligned ----------


def test_a_very_smooth_picture_gives_the_reading_only_with_the_option_aligned():
    x = scenes()["smooth"]
    y = x + np.random.default_rng(9).normal(0, 1.5 / 255, x.shape)
    y[40, 50] += 40 / 255
    y[80, 100] -= 40 / 255
    plain = read(y, x)
    said = read(y, x, aligned=True)
    assert by_name(plain)[NOT_IN_REFERENCE_NAME].value is None
    result = by_name(said)[NOT_IN_REFERENCE_NAME]
    assert result.value is not None
    assert {(40, 50), (80, 100)} <= kept_places(said)
    assert all(c.passed for c in result.checks if c.name in ("shift_measured", "lined_up_as_said"))


def test_the_enlarged_pair_is_read_the_same_with_and_without_the_option_when_the_shift_is_zero():
    test, reference, planted = enlarged(scene_blocks(SHAPE, 4), Resampling.NEAREST, 4)
    said = read(test, reference, aligned=True)
    assert planted <= kept_places(said)
    plain = read(test, reference)
    tested = in_the_compared_area(plain, planted)
    # The planted pixels with 2 or more pixels of the compared area round them are tested; the area
    # starts at the margin of the measured fraction of a pixel (`row0`, `column0`).
    assert tested and tested <= kept_places(plain)
    # The planted pixels in the margin that a measured fraction of a pixel cuts are not tested,
    # and the details count them.
    outside = by_name(plain)[NOT_IN_REFERENCE_NAME].details["not_tested_outside_the_compared_area"]
    assert outside >= len(planted - tested)


# ---------- the command and analyze_pairs read the pair the same ----------


def fail_if_searched(monkeypatch):
    def searched(*_args, **_kw):
        raise AssertionError("the strays of the test picture were searched a second time")

    monkeypatch.setattr("noise_analyzer.compare.strays_of", searched)


@pytest.mark.parametrize("aligned", [False, True])
def test_the_command_and_analyze_pairs_give_the_same_reading_and_search_the_strays_once(
    tmp_path, monkeypatch, capsys, aligned
):
    test, reference, planted = enlarged(scene_discs(SHAPE, 5), Resampling.BICUBIC, 5)
    t, r, out = tmp_path / "t.npy", tmp_path / "r.npy", tmp_path / "out.json"
    np.save(t, test)
    np.save(r, reference)
    fail_if_searched(monkeypatch)
    argv = [str(t), "--reference", str(r), "--out", str(out)] + (["--aligned"] if aligned else [])
    assert main(argv) == 0
    printed = capsys.readouterr().out
    line = next(x for x in printed.splitlines() if x.startswith("stray pixels the reference"))
    assert "found in the test picture alone" in line and "because the reference stands out" in line
    from_command = json.loads(out.read_text())["comparison"]
    from_pairs = next(iter(analyze_pairs([(test, reference)], aligned=aligned))).report
    assert from_pairs is not None
    for key in (NOT_IN_REFERENCE_NAME, ADDED_WAVES_NAME):
        assert (
            from_command["difference_map"][key] == from_pairs["comparison"]["difference_map"][key]
        )
    names = [e["name"] for e in from_command["results"]]
    for name in (NOT_IN_REFERENCE_NAME, ADDED_WAVES_NAME):
        left = from_command["results"][names.index(name)]
        right = from_pairs["comparison"]["results"][names.index(name)]
        assert left["value"] == right["value"] and left["details"] == right["details"]
    entry = from_command["results"][names.index(NOT_IN_REFERENCE_NAME)]
    assert entry["version"] == 1 and entry["value"] is not None
    block = from_command["difference_map"][NOT_IN_REFERENCE_NAME]
    listed = {(p["y"], p["x"]) for p in block["pixels"]}
    if aligned:
        assert planted <= listed
    else:
        # The compared area starts at the margin of the measured fraction of a pixel; the planted
        # pixels 2 or more inside it are tested. The strays of the page's test are the false ones
        # to compare with, and the reading has under a twentieth of them (as above).
        shape = np.load(t).shape
        row0 = from_command["difference_map"]["tile_rows"][0]
        column0 = from_command["difference_map"]["tile_columns"][0]
        tested = {
            (r, c)
            for r, c in planted
            if row0 + 2 <= r < shape[0] - row0 - 2 and column0 + 2 <= c < shape[1] - column0 - 2
        }
        assert tested and tested <= listed
        added = from_command["difference_map"]["stray_pixels_added"]["flagged"]
        assert 20 * (len(listed - planted) + 1) <= added
    assert ("aligned_by_the_user" in from_command) is aligned


def test_compare_all_without_the_strays_searches_them_once_and_gives_the_same_readings(
    monkeypatch,
):
    from noise_analyzer import stray_reference
    from noise_analyzer.report import analyze_all

    test, reference, _ = enlarged(scene_blocks(SHAPE, 3), Resampling.BICUBIC, 3)
    image, other = from_array(test, transfer="srgb"), from_array(reference, transfer="srgb")
    calls = []
    real = stray_reference.strays_of
    monkeypatch.setattr(
        "noise_analyzer.compare.strays_of", lambda picture: calls.append(1) or real(picture)
    )
    alone = read(test, reference, aligned=True)
    assert calls == [1]
    given = compare_all(image, other, aligned=True, strays=analyze_all(image).stray)
    assert calls == [1]
    for left, right in zip(alone.results, given.results, strict=True):
        assert left.to_dict() == right.to_dict()


# ---------- patterns: does the reference have them too ----------


def stripe(shape, amplitude, period, angle, box=None):
    """A stripe of an amplitude in levels, in all the picture or in `box` (rows, columns)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    f = 1.0 / period
    phase = (
        2
        * np.pi
        * (f * math.cos(math.radians(angle)) * xx + f * math.sin(math.radians(angle)) * yy)
    )
    wave = amplitude * np.cos(phase + 0.4)
    if box is not None:
        (r0, r1), (c0, c1) = box
        mask = np.zeros(shape)
        mask[r0:r1, c0:c1] = 1.0
        wave *= mask
    return wave


STRIPE_SHAPE = (256, 320)
STRIPE_SCENE = scene_discs(STRIPE_SHAPE, 3)
NOTHING = np.zeros(STRIPE_SHAPE)
PART = ((64, 128), (64, 128))
OFF_THE_DIAGONAL = ((64, 128), (192, 320))  # rows 64 to 128, columns 192 to 320


def cloud(shape, seed, sd=30.0, beta=1.0, mean=120.0):
    """A cloudy scene: noise whose amplitude falls as 1 over the frequency to the power `beta`,
    `sd` levels strong."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None])
    f[0, 0] = 1
    noise = np.random.default_rng(seed).standard_normal(shape)
    a = np.fft.ifft2(np.fft.fft2(noise) / f**beta).real
    return mean + sd * (a - a.mean()) / a.std()


def enlarge(scene, factor=2):
    """The scene reduced `factor` times by averaging and enlarged again: its fine detail is gone."""
    height, width = scene.shape
    small = Image.fromarray(scene.astype(np.float32)).resize(
        (width // factor, height // factor), Resampling.BOX
    )
    return np.asarray(small.resize((width, height), Resampling.BICUBIC)).astype(float)


def striped(in_test, in_reference, scene=None, gain=1.0, noise=0.0):
    """An enlarged picture and its reference, with a stripe added to each (levels, 0 for none).

    The test picture is the enlarged scene at `gain` round the middle grey, with `noise` levels."""
    reference = np.clip(np.rint(STRIPE_SCENE if scene is None else scene), 1, 254)
    up = 128 + gain * (enlarge(reference) - 128)
    if noise:
        up = up + noise * np.random.default_rng(51).standard_normal(up.shape)
    test = np.clip(np.rint(up + in_test), 0, 255).astype(np.uint8)
    return read(
        test, np.clip(np.rint(reference + in_reference), 0, 255).astype(np.uint8), aligned=True
    )


def pattern_entries(both):
    return map_block(both.difference_map, both.pair)[ADDED_WAVES_NAME]["patterns"]


def one_pattern(both):
    entries = pattern_entries(both)
    assert len(entries) == 1
    return entries[0]


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_planted_on_an_enlarged_picture_is_not_the_references(box):
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0, box), NOTHING)
    pattern = one_pattern(both)
    assert pattern["period_pixels"] == pytest.approx(9.0, rel=0.03)
    assert pattern["scope"] == ("whole picture" if box is None else "part of the picture")
    assert pattern["reference_has_it"] is False
    assert pattern["amplitude_in_the_test_picture"] * 255 == pytest.approx(
        pattern["amplitude_in_the_test_picture_in_8bit_levels"]
    )
    # The stripe is 6 levels in the whole picture or in its part; the scene's own leakage at its
    # frequency, in the reference too, is under a level.
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(6.0, abs=1.0)
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] < 1.5


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_both_pictures_have_and_the_test_picture_halved_is_the_references(box):
    both = striped(
        stripe(STRIPE_SHAPE, 4.0, 9.0, 30.0, box), stripe(STRIPE_SHAPE, 8.0, 9.0, 30.0, box)
    )
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is True
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(4.0, abs=1.0)
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] == pytest.approx(8.0, abs=1.0)
    # The reference's amplitude over the test picture's is 2, at least HAS_IT_SHARE.
    assert (
        pattern["amplitude_in_the_reference"]
        >= HAS_IT_SHARE * pattern["amplitude_in_the_test_picture"]
    )


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_the_reference_has_at_a_third_of_the_test_pictures_cannot_be_told(box):
    # The reference has a wave there that stands out of its surroundings, under half as strong as
    # the test picture's: the test picture made it stronger, or put another on top. Not False.
    both = striped(
        stripe(STRIPE_SHAPE, 18.0, 9.0, 30.0, box), stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0, box)
    )
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is None and pattern["why_not_known"] == STRONGER
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] == pytest.approx(6.0, abs=1.0)


def test_a_stripe_planted_in_a_part_off_the_diagonal_is_measured_in_that_part():
    # Rows 64 to 128 and columns 192 to 320: a box with its two sides swapped holds no stripe.
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0, OFF_THE_DIAGONAL), NOTHING)
    pattern = one_pattern(both)
    assert pattern["scope"] == "part of the picture" and pattern["reference_has_it"] is False
    # 6 levels planted, and the scene's own wave at that frequency inside a box of 64 x 128 pixels
    # (a coarse bin) adds up to about a level and a half, as it does in the reference.
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(6.0, abs=1.5)


def test_the_details_count_the_patterns_the_reference_has_and_the_ones_only_the_test_has():
    both = striped(
        stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0) + stripe(STRIPE_SHAPE, 6.0, 13.0, 70.0),
        stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0),
    )
    result = by_name(both)[ADDED_WAVES_NAME]
    d = result.details
    assert result.value == 2 and d["patterns"] == 2
    assert d["patterns_the_reference_has_too"] == 1 and d["patterns_only_in_the_test_picture"] == 1
    assert d["patterns_that_cannot_be_told"] == 0
    assert "patterns_not_measured_against_the_reference" not in d
    by_period = {round(p["period_pixels"]): p["reference_has_it"] for p in pattern_entries(both)}
    assert by_period == {9: True, 13: False}
    assert _reference_has_words(result) == ", 1 of them also in the reference"


def test_the_words_on_the_printed_line_say_how_many_of_the_patterns_the_reference_has():
    def reading(value, has, listed, unknown=0):
        details = {
            "patterns_the_reference_has_too": has,
            "listed": listed,
            "patterns_that_cannot_be_told": unknown,
        }
        return Result(ADDED_WAVES_NAME, value, "patterns", None, (), details)

    assert _reference_has_words(reading(3.0, 2, 3)) == ", 2 of them also in the reference"
    assert _reference_has_words(reading(3.0, 0, 3)) == ", none of them also in the reference"
    assert _reference_has_words(reading(60.0, 2, 50)) == (
        ", 2 of them also in the reference (of the 50 listed)"
    )
    # The words end with how many cannot be told, when any.
    assert _reference_has_words(reading(3.0, 1, 3, 2)) == (
        ", 1 of them also in the reference, 2 cannot be told"
    )
    assert _reference_has_words(reading(60.0, 0, 50, 4)) == (
        ", none of them also in the reference (of the 50 listed), 4 cannot be told"
    )
    assert _reference_has_words(reading(0.0, 0, 0)) == ""
    assert _reference_has_words(Result("stray_pixels", 3.0, "fraction")) == ""
    assert _reference_has_words(Result(ADDED_WAVES_NAME, None, "patterns")) == ""


def test_the_command_prints_the_patterns_with_how_many_the_reference_has_too(tmp_path, capsys):
    test = eight_bit(
        STRIPE_SCENE + stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0) + stripe(STRIPE_SHAPE, 6.0, 13.0, 70.0)
    )
    reference = eight_bit(STRIPE_SCENE + stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0))
    t, r = tmp_path / "t.npy", tmp_path / "r.npy"
    np.save(t, test)
    np.save(r, reference)
    assert main([str(t), "--reference", str(r), "--aligned"]) == 0
    lines = capsys.readouterr().out.splitlines()
    line = next(x for x in lines if x.startswith("repeating patterns added by the test picture"))
    assert "2 found, 1 of them also in the reference;" in line
    result_line = next(x for x in lines if x.startswith(f"  {ADDED_WAVES_NAME}:"))
    assert "2 patterns, 1 of them also in the reference" in result_line


# The surroundings of a wave, 0.125 in the reference and in the difference: a wave stands out when
# it is over 4 times that, 0.5 (4 x 0.125 is exact in binary, so the edge can be tried). The numbers
# are the wave in the test picture, in the reference and in the difference, then the surroundings.
ROUND = 0.125
OWN = PatternInReference(2.0, 1.2, 0.8, ROUND, ROUND)  # stands out in both, 0.6 of the test's
STRONGER_IN_TEST = PatternInReference(2.0, 0.8, 1.2, ROUND, ROUND)  # stands out, 0.4 of the test's
ONLY_IN_TEST = PatternInReference(2.0, 0.4, 1.8, ROUND, ROUND)  # not in the reference, under half
SCENE_IS_AS_STRONG = [
    PatternInReference(0.5, 0.1, 0.4, ROUND, ROUND),  # does not stand out in the difference
    PatternInReference(2.0, 0.4, 2.0, ROUND, 0.5),  # exactly 4 times the surroundings: not over
    PatternInReference(1.2, 0.4, 0.8, ROUND, ROUND),  # exactly half of the difference: not under
    PatternInReference(2.1, 0.1, 2.0, 1.0, ROUND),  # the scene round it is half as strong
]


def test_the_reference_has_a_pattern_when_it_stands_out_there_and_is_at_least_half_as_strong():
    assert STANDS_OUT == 4.0 and HAS_IT_SHARE == 0.5
    assert OWN.has_it is True and OWN.why_unknown is None
    assert PatternInReference(2.0, 1.0, 1.0, ROUND, ROUND).has_it is True  # exactly half
    assert PatternInReference(0.0, 0.6, 0.6, ROUND, ROUND).has_it is True  # the test's is gone
    # Exactly half of the difference is out of step.
    assert PatternInReference(2.0, 1.2, 0.8, ROUND, ROUND, 0.4).has_it is True


def test_a_wave_of_the_reference_that_the_difference_is_out_of_step_with_cannot_be_told():
    assert OUT_OF_STEP_SHARE == 0.5
    moved = PatternInReference(2.0, 1.2, 0.8, ROUND, ROUND, 0.41)
    assert moved.has_it is None and moved.why_unknown == OUT_OF_STEP
    # Under half as strong as the test picture's too: that is the reason given.
    assert PatternInReference(2.0, 0.8, 1.2, ROUND, ROUND, 1.0).why_unknown == STRONGER


def test_a_wave_of_the_reference_under_half_as_strong_as_the_test_pictures_cannot_be_told():
    assert STRONGER_IN_TEST.has_it is None and STRONGER_IN_TEST.why_unknown == STRONGER


def test_a_wave_only_the_test_picture_has_is_false():
    assert ONLY_IN_TEST.has_it is False and ONLY_IN_TEST.why_unknown is None
    assert PatternInReference(2.0, 0.0, 2.0, ROUND, ROUND).has_it is False
    # Exactly 4 times its surroundings (0.25): the reference's wave does not stand out.
    assert PatternInReference(2.0, 1.0, 3.0, 0.25, ROUND).has_it is False
    # The scene round it is just under half as strong as the difference.
    assert PatternInReference(2.2, 0.1, 2.1, 1.0, ROUND).has_it is False


@pytest.mark.parametrize("measured", SCENE_IS_AS_STRONG)
def test_a_wave_the_scene_is_as_strong_at_cannot_be_told(measured):
    assert measured.has_it is None and measured.why_unknown == HIDDEN


def test_a_wave_that_could_not_be_measured_cannot_be_told_and_says_so():
    for measured in (PatternInReference(None, 1.0), PatternInReference(1.0, None)):
        assert measured.has_it is None and measured.why_unknown == UNMEASURED
    assert len({STRONGER, OUT_OF_STEP, HIDDEN, UNMEASURED}) == 4


def failed_base():
    return Check(FINE, False, "2 of 9 rings read are off", 1.5)


@functools.cache
def real_waves():
    """The patterns of an enlarged picture with one stripe added, for the unit tests."""
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    return both.difference_map.waves


def fake_waves(count, listed, reason=None):
    waves = real_waves()
    assert isinstance(waves, Waves) and isinstance(waves.patterns[0], Pattern)
    return replace(waves, count=count, patterns=waves.patterns[:1] * listed, reason=reason)


def test_fine_detail_kept_of_the_patterns_passes_and_fails_as_written():
    base = failed_base()
    has, only, unknown = OWN, ONLY_IN_TEST, STRONGER_IN_TEST
    # A check that passed stays as it is, and so does one with no search made.
    good = Check(FINE, True, "all rings read", 0.0)
    assert milder_fine_detail(good, fake_waves(1, 1), (has,)) is good
    assert milder_fine_detail(base, None, ()) is base
    assert milder_fine_detail(base, fake_waves(0, 0, reason="no floor"), ()) is base
    # No pattern was found: passes and says so.
    none = milder_fine_detail(base, fake_waves(0, 0), ())
    assert none.passed and "no pattern was found" in none.note and none.value == 1.5
    # Every pattern is listed and the reference has none of them (false for all): passes, and the
    # note says what was found, not that the reference has none.
    added = milder_fine_detail(base, fake_waves(2, 2), (only, only))
    assert added.passed and "all 2 patterns are listed" in added.note
    assert "none of them stands out in the reference" in added.note
    assert "the reference has none of them" not in added.note
    # One of them the reference's: fails, and says how many of how many.
    own = milder_fine_detail(base, fake_waves(2, 2), (only, has))
    assert not own.passed and "1 of 2 listed patterns are the reference's own" in own.note
    # One that cannot be told (null) counts against: fails, and says so.
    blind = milder_fine_detail(base, fake_waves(2, 2), (only, unknown))
    assert (
        not blind.passed and "for 1 it cannot be told whether the reference has them" in blind.note
    )
    assert not milder_fine_detail(
        base, fake_waves(2, 2), (only, PatternInReference(None, None))
    ).passed
    # A pattern that is not listed cannot be told: fails even when the listed ones are added.
    capped = milder_fine_detail(base, fake_waves(60, 50), (only,) * 50)
    assert not capped.passed and "only 50 of the 60 found are listed" in capped.note


def test_the_check_on_the_patterns_follows_the_rule_on_real_pictures():
    # Added only: passes. The reference's own, halved in the test picture: fails.
    added = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    own = striped(stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0), stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0))
    for both, passes in ((added, True), (own, False)):
        check = next(c for c in by_name(both)[ADDED_WAVES_NAME].checks if c.name == FINE)
        assert check.passed is passes
        # The added pixels' own check is not made milder.
        pixels = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
        assert not pixels.passed


def test_the_report_carries_the_new_fields_beside_the_old_ones(tmp_path):
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    block = map_block(both.difference_map, both.pair)[ADDED_WAVES_NAME]
    assert block["patterns_found"] == 1 and "reference_has_it_rule" in block
    entry = block["patterns"][0]
    assert {"amplitude", "period_pixels", "quarters"} <= set(entry)
    assert entry["amplitude_in_the_test_picture"] is not None
    json.dumps(block, allow_nan=False)
    d = by_name(both)[ADDED_WAVES_NAME].details
    assert d["patterns"] == block["patterns_found"] and d["reference_has_it_share"] == HAS_IT_SHARE


# ---------- patterns the reference cannot tell: weak stripes in clouds, sharpened fabric ----------


def detail_check(both):
    return next(c for c in by_name(both)[ADDED_WAVES_NAME].checks if c.name == FINE)


CLOUDY = cloud(STRIPE_SHAPE, 1)


def test_a_weak_stripe_added_to_a_cloudy_scene_cannot_be_told_and_the_check_stays_failed():
    # A cloud has waves of its own at every period, about as strong as a stripe of 1 level at 24
    # pixels: the stripe shows in the difference, where the scene is gone, but without it the
    # reference is over half as strong there. The test picture is enlarged (detail lost), so the
    # check on the patterns fails.
    both = striped(stripe(STRIPE_SHAPE, 1.0, 24.0, 30.0), NOTHING, scene=CLOUDY, noise=1.0)
    pattern = one_pattern(both)
    assert pattern["period_pixels"] == pytest.approx(24.0, rel=0.05)
    assert pattern["reference_has_it"] is None and pattern["why_not_known"] == HIDDEN
    assert not detail_check(both).passed
    details = by_name(both)[ADDED_WAVES_NAME].details
    assert (
        details["patterns_that_cannot_be_told"] == 1
        and details["patterns_the_reference_has_too"] == 0
    )
    assert _reference_has_words(by_name(both)[ADDED_WAVES_NAME]).endswith(", 1 cannot be told")


def test_a_strong_stripe_added_to_the_same_cloudy_scene_is_the_test_pictures_alone():
    both = striped(stripe(STRIPE_SHAPE, 6.0, 24.0, 30.0), NOTHING, scene=CLOUDY, noise=1.0)
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is False and pattern["why_not_known"] is None
    assert detail_check(both).passed


FABRIC = cloud(STRIPE_SHAPE, 3, sd=20.0)


@pytest.mark.parametrize(("times", "has_it"), [(1.5, True), (2.5, None)])
def test_a_fabric_sharpened_up_to_two_times_is_the_references_and_beyond_cannot_be_told(
    times, has_it
):
    # A weave with a period of 5 pixels and 5 levels in the reference, `times` as strong in the
    # test picture: the reference has 1 / times of it. At 1.5 that is 0.67, at least half; at 2.5
    # it is 0.4, under half, and the test picture may have put another wave of that period on top.
    noise = 0.5 * np.random.default_rng(7).standard_normal(STRIPE_SHAPE)
    test = eight_bit(FABRIC + stripe(STRIPE_SHAPE, 5.0 * times, 5.0, 0.0) + noise)
    reference = eight_bit(FABRIC + stripe(STRIPE_SHAPE, 5.0, 5.0, 0.0))
    both = read(test, reference, aligned=True)
    pattern = one_pattern(both)
    assert pattern["period_pixels"] == pytest.approx(5.0, rel=0.02)
    assert pattern["reference_has_it"] is has_it
    assert (pattern["why_not_known"] == STRONGER) is (has_it is None)
    assert not detail_check(both).passed


def test_the_reference_is_measured_at_the_gain():
    # The test picture holds the scene at half the contrast: half of the reference's stripe (4
    # levels, so 2) and a stripe of its own on top, 6 levels in all. The reference at the gain
    # has 2, under half of 6: cannot be told. Not at the gain it would have 4, over half.
    both = striped(
        stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), stripe(STRIPE_SHAPE, 4.0, 9.0, 30.0), gain=0.5
    )
    assert by_name(both)["gain"].value == pytest.approx(0.5, abs=0.02)
    pattern = one_pattern(both)
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] == pytest.approx(2.0, abs=0.5)
    assert pattern["reference_has_it"] is None and pattern["why_not_known"] == STRONGER


# The amplitude of a pattern by hand: a wave of A levels over the usable pixels, with the weighted
# mean taken out and a smooth window, has the amplitude A (the Fourier sum at its own frequency;
# the term of its mirror image and the leak of the mean sum to almost nothing).


def wave(fx, fy, levels, phase=0.4):
    yy, xx = np.mgrid[: STRIPE_SHAPE[0], : STRIPE_SHAPE[1]]
    return levels / 255 * np.cos(2 * np.pi * (fx * xx + fy * yy) + phase)


def one_pattern_of(fx, fy, region=None):
    waves = real_waves()
    assert isinstance(waves, Waves)
    return replace(waves, patterns=(replace(waves.patterns[0], fx=fx, fy=fy, region=region),))


ALL_USABLE = np.ones(STRIPE_SHAPE, bool)


def test_a_pattern_of_part_of_the_picture_is_measured_in_the_box_of_its_tiles():
    first = real_waves().patterns[0]
    y = np.zeros(STRIPE_SHAPE)
    rows, columns = slice(64, 128), slice(192, 320)
    y[rows, columns] = wave(first.fx, first.fy, 6.0)[rows, columns]
    # The box is (x0, y0, x1, y1): columns 192 to 320, rows 64 to 128, which is not on the diagonal.
    # Taken with x and y swapped it is rows 192 to 256 and columns 64 to 128, which hold no stripe.
    waves = one_pattern_of(first.fx, first.fy, region=(192, 64, 320, 128))
    measured = patterns_in_reference(waves, y, np.zeros(STRIPE_SHAPE), ALL_USABLE)[0]
    assert measured.test is not None and measured.test * 255 == pytest.approx(6.0, rel=0.01)
    assert measured.reference == pytest.approx(0.0, abs=1e-9)


def test_pixels_that_are_not_usable_are_left_out_of_the_amplitudes():
    first = real_waves().patterns[0]
    usable = ALL_USABLE.copy()
    usable[64:192, 80:240] = False
    y = wave(first.fx, first.fy, 6.0)
    y[~usable] *= -3  # what an unusable pixel holds is whatever: here a wave against the stripe
    waves = one_pattern_of(first.fx, first.fy)
    measured = patterns_in_reference(waves, y, y, usable)[0]
    assert measured.test is not None and measured.test * 255 == pytest.approx(6.0, rel=0.01)
    assert measured.reference is not None and measured.reference * 255 == pytest.approx(
        6.0, rel=0.01
    )


def test_the_weighted_mean_is_taken_out_of_the_amplitudes():
    # A brightness of 128 and a stripe of 6 levels 2.5 cycles across the picture: the window leaks
    # the mean into that frequency by sinc(2.5) / (1 - 2.5^2) = 0.024 of 2 x 128, about 6 levels.
    fx = 2.5 / STRIPE_SHAPE[1]
    y = 128 / 255 + wave(fx, 0.0, 6.0)
    measured = patterns_in_reference(one_pattern_of(fx, 0.0), y, y, ALL_USABLE)[0]
    assert measured.test is not None and measured.test * 255 == pytest.approx(6.0, rel=0.01)


def test_the_surroundings_of_the_reference_are_measured_in_the_reference():
    # The reference holds the pattern's wave (5 levels) and waves of 2 levels at the 16 places that
    # are 6 bins away one way or both, which are most of the 24; the test picture holds the same
    # and 15 levels more of the pattern. The reference's wave is under 4 times its surroundings'
    # median (2 levels), so it does not stand out, and it is under half of the 15 of the difference:
    # added. Taken with the difference's surroundings (0) the reference's wave would stand out:
    # "cannot be told".
    rows, columns = STRIPE_SHAPE
    fx0, fy0 = 0.11, 0.07
    rng = np.random.default_rng(3)
    reference = wave(fx0, fy0, 5.0)
    for a in (-6, -3, 0, 3, 6):
        for b in (-6, -3, 0, 3, 6):
            if max(abs(a), abs(b)) == 6:
                reference += wave(fx0 + a / columns, fy0 + b / rows, 2.0, rng.uniform(0, 2 * np.pi))
    y = reference + wave(fx0, fy0, 15.0)
    measured = patterns_in_reference(one_pattern_of(fx0, fy0), y, reference, ALL_USABLE)[0]
    assert measured.around_reference * 255 == pytest.approx(2.0, rel=0.05)
    assert measured.around_added * 255 < 0.01
    assert measured.added * 255 == pytest.approx(15.0, rel=0.01)
    assert measured.has_it is False


@pytest.mark.parametrize("held", [(-6, -5, -4, -3, 3), (-3, 3, 4, 5, 6)], ids=["near", "far"])
@pytest.mark.parametrize(
    ("shape", "cycles"),
    [((120, 480), (10, 24)), ((120, 480), (60, 20)), ((480, 120), (24, 10))],
    ids=["wide, counted down", "wide, counted across", "tall, counted across"],
)
def test_the_places_on_the_line_are_whole_bins_along_the_longer_part_of_the_frequency(
    shape, cycles, held
):
    # A pattern with `cycles` periods across and down the picture. One bin along the line through
    # zero is one period more in the direction that has more of them, and the same share more in the
    # other. The reference holds waves of 2 levels at 5 of the 8 places, on both sides of the
    # pattern's own of 5: the median of the 8 is 2, and the 5 do not stand out of it. The window
    # spreads half of a wave to the places beside it; with the phases a quarter turn apart in the
    # middle of the picture the halves from the two sides cancel.
    rows, columns = shape
    across, down = cycles
    yy, xx = np.mgrid[:rows, :columns]
    yy, xx = yy - (rows - 1) / 2, xx - (columns - 1) / 2

    def cycling(times, levels, phase):
        turn = across * times * xx / columns + down * times * yy / rows
        return levels / 255 * np.cos(2 * np.pi * turn + phase)

    reference = cycling(1.0, 5.0, 0.4)
    for n, k in enumerate(held):
        reference += cycling(1 + k / max(cycles), 2.0, n * math.pi / 2)
    y = reference + cycling(1.0, 15.0, 0.4)
    waves = one_pattern_of(across / columns, down / rows)
    measured = patterns_in_reference(waves, y, reference, np.ones(shape, bool))[0]
    assert measured.around_reference * 255 == pytest.approx(2.0, rel=0.05)
    assert measured.has_it is False


@pytest.mark.parametrize(
    ("step", "out_of_step", "has_it"),
    [(0, 0.0, True), (20, 4 * math.sin(math.radians(20)), True), (90, 4.0, None), (180, 0.0, True)],
)
def test_a_wave_put_on_top_of_the_references_own_is_told_by_its_step(step, out_of_step, has_it):
    # The reference has a wave of 5 levels and the test picture one of 4 on top, `step` degrees
    # further on: 4 sin(step) of the difference is at right angles to the reference's wave. Of 4
    # levels over half is over 2, which is past 30 degrees.
    fx, fy = 0.11, 0.07
    reference = wave(fx, fy, 5.0)
    y = reference + wave(fx, fy, 4.0, 0.4 + math.radians(step))
    measured = patterns_in_reference(one_pattern_of(fx, fy), y, reference, ALL_USABLE)[0]
    assert measured.added * 255 == pytest.approx(4.0, rel=0.01)
    assert measured.out_of_step * 255 == pytest.approx(out_of_step, abs=0.02)
    assert measured.has_it is has_it
    assert measured.why_unknown == (None if has_it else OUT_OF_STEP)


def test_a_stripe_put_on_top_of_a_weave_is_not_called_the_weaves():
    # The weave of 5 levels and period 5 is in both pictures; the test picture has 3 levels more of
    # that period, a quarter of it further on (90 degrees).
    noise = 0.5 * np.random.default_rng(7).standard_normal(STRIPE_SHAPE)
    weave = stripe(STRIPE_SHAPE, 5.0, 5.0, 0.0)
    put_on_top = 255 * wave(1 / 5, 0.0, 3.0, 0.4 + math.pi / 2)
    both = read(
        eight_bit(FABRIC + weave + put_on_top + noise), eight_bit(FABRIC + weave), aligned=True
    )
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is None and pattern["why_not_known"] == OUT_OF_STEP
    assert by_name(both)[ADDED_WAVES_NAME].details["patterns_that_cannot_be_told"] == 1


# ---------- stripes along a straight edge of the scene ----------


@pytest.mark.parametrize("angle", [90.0, 0.0, 30.0], ids=["level", "upright", "slanted"])
def test_a_straight_edge_of_the_scene_is_not_taken_for_a_stripe_that_lies_along_it(angle):
    # An edge of 100 levels, and stripes that run along it. All the edge has lies on one line
    # through zero, and falls slowly along it (as 1 over the frequency), so at the frequency of the
    # stripes it is about as strong as 3 to 6 bins further on that line: it does not stand out.
    # Compared only with the places beside the line, which hold almost nothing, it would stand out.
    turn = math.radians(angle)
    yy, xx = np.mgrid[: STRIPE_SHAPE[0], : STRIPE_SHAPE[1]]
    across = (xx - 150.3) * math.cos(turn) + (yy - 120.3) * math.sin(turn)
    reference = np.where(across > 0, 180.0, 80.0) / 255
    fx, fy = math.cos(turn) / 5, math.sin(turn) / 5
    y = reference + wave(fx, fy, 4.0)
    measured = patterns_in_reference(one_pattern_of(fx, fy), y, reference, ALL_USABLE)[0]
    assert measured.reference is not None and measured.reference * 255 > 0.1
    assert measured.around_reference == pytest.approx(measured.reference, rel=0.5)
    assert measured.has_it is False


def strongest_pattern(both, period):
    """The first pattern listed, checked to be the one planted (rounding adds weak overtones)."""
    first = pattern_entries(both)[0]
    assert first["period_pixels"] == pytest.approx(period, rel=0.03)
    return first


def boxes():
    """A scene with four boxes: long level and upright edges."""
    out = np.full(STRIPE_SHAPE, 110.0)
    for top, left, height, width, step in (
        (20, 30, 60, 90, 60.0),
        (120, 40, 80, 60, -50.0),
        (50, 180, 70, 100, 40.0),
        (150, 160, 60, 120, 60.0),
    ):
        out[top : top + height, left : left + width] += step
    return out


@pytest.mark.parametrize("angle", [90.0, 0.0], ids=["level", "upright"])
@pytest.mark.parametrize("period", [3.3, 5.0, 7.1])
def test_a_stripe_in_a_scene_of_boxes_is_never_called_the_other_pictures(angle, period):
    # Added by the test picture: added, or for a weak one cannot be told, and never the reference's.
    # The reference's own, faded to half or gone: never added.
    noise = np.random.default_rng(8).standard_normal(STRIPE_SHAPE)
    for levels in (1.0, 6.0):
        wave_of = stripe(STRIPE_SHAPE, levels, period, angle)
        added = read(eight_bit(boxes() + noise + wave_of), eight_bit(boxes()), aligned=True)
        told = strongest_pattern(added, period)["reference_has_it"]
        assert told is False or (levels == 1.0 and told is None)
        for kept in (0.0, 0.5):
            own = read(
                eight_bit(boxes() + noise + kept * wave_of),
                eight_bit(boxes() + wave_of),
                aligned=True,
            )
            assert strongest_pattern(own, period)["reference_has_it"] is not False


# ---------- the blind share against strays planted ----------


def planted_strays(picture, count, seed, gap=10, border=16, low=50.0, high=205.0):
    """`count` places at least `gap` apart each way and `border` from the edge, where the picture
    holds a value from `low` to `high`, so a stray of 40 levels is not cut off by a limit."""
    rng = np.random.default_rng(seed)
    taken = np.zeros(picture.shape, bool)
    out: list[tuple[int, int]] = []
    while len(out) < count:
        r = int(rng.integers(border, picture.shape[0] - border))
        c = int(rng.integers(border, picture.shape[1] - border))
        if (
            low <= picture[r, c] <= high
            and not taken[max(r - gap, 0) : r + gap, max(c - gap, 0) : c + gap].any()
        ):
            taken[r, c] = True
            out.append((r, c))
    return out


def test_the_blind_share_is_the_share_of_planted_strays_the_reading_misses():
    # A smooth picture, the reference with grain: the enlarging took the grain away, so the
    # reference stands out beside every pixel and the difference carries it. 800 strays of 40
    # levels (half bright, half dark) are planted; each is missed with the stated share, so the
    # number missed is a binomial count and its share is within 4 spreads of the stated one.
    shape = (640, 800)
    rng = np.random.default_rng(9)
    grain = cloud(shape, 4, sd=25.0, beta=2.0, mean=125.0)
    grain += 15 * rng.standard_normal(shape)
    smooth = enlarge(grain, 3) + 2 * rng.standard_normal(shape)
    spots = planted_strays(smooth, 800, 2)
    test = smooth.copy()
    for i, (r, c) in enumerate(spots):
        test[r, c] += 40 if i % 2 else -40
    both = read(eight_bit(test), eight_bit(grain), aligned=True)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    stated = result.details["blind_share_at_40_levels"]
    missed = 1 - len(kept_places(both) & set(spots)) / len(spots)
    spread = math.sqrt(stated * (1 - stated) / len(spots))
    assert abs(missed - stated) <= 4 * spread
    note = next(c for c in result.checks if c.name == "strays_would_show").note
    assert "of the part tested here" in note and "one of the two rules would leave it out" in note
    # The two rules add to what the search of the test picture alone hides, by more than that.
    alone = strays_of(both.pair.test)
    assert alone.blind_share is not None and stated - alone.blind_share > 4 * spread


# ---------- the share is of the pixels tested here ----------


def test_a_pair_shifted_by_whole_columns_is_divided_by_the_pixels_tested_in_the_overlap():
    # The test picture's column j + 35 is the reference's column j: the pictures overlap in 365 of
    # 400 columns. A shift of a fraction of a pixel is read along the rows too, which cuts the
    # kernel's margin of m pixels (the map's row0) from every side of the overlap.
    big = cloud((400, 500), 9, sd=25.0, beta=1.3, mean=125.0)
    first, second = big[20:340, 20:420], big[20:340, 55:455]
    y = first + np.random.default_rng(5).standard_normal(first.shape)
    spots = [(r, c) for r in range(7, 315, 20) for c in range(6, 395, 20)]  # 16 x 20 on a grid
    for i, (r, c) in enumerate(spots):
        y[r, c] += 40 if i % 2 else -40
    both = read(eight_bit(y), eight_bit(second))
    drawn = both.difference_map
    margin = drawn.row0
    assert drawn.column0 == 35 + margin
    # The compared area is 320 - 2m rows and 365 - 2m columns; a pixel is tested when its 5 x 5
    # places are inside it.
    tested = (320 - 2 * margin - 4) * (365 - 2 * margin - 4)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    d = result.details
    assert d["pixels_tested"] == tested
    assert drawn.not_in_reference.kept.blind_pixels == tested
    assert d["pixels_tested_in_the_test_picture_alone"] == 318 * 398  # 3 x 3 inside 320 x 400
    # The planted pixels that are tested: rows margin + 2 to 319 - margin - 2, columns 35 + margin
    # + 2 to 399 - margin - 2.
    inside = {
        (r, c)
        for r, c in spots
        if margin + 2 <= r <= 317 - margin and 37 + margin <= c <= 397 - margin
    }
    found = kept_places(both)
    stated = d["blind_share_at_40_levels"]
    allowed = 4 * math.sqrt(len(inside) * stated * (1 - stated))
    assert len(inside - found) <= len(inside) * stated + allowed
    expected = max(d["expected_from_noise_alone"], d["expected_at_the_bar_used"])
    assert len(found - set(spots)) <= expected + 4 * math.sqrt(expected)
    # The reading divides by the pixels tested here, and so does its scatter and what noise alone
    # is expected to give: the search of the test picture alone had its own count to work from.
    alone = strays_of(both.pair.test)
    assert result.value == pytest.approx(d["flagged"] / tested)
    assert result.spread == pytest.approx(math.sqrt(max(d["flagged"], expected)) / tested)
    assert d["expected_at_the_bar_used"] == pytest.approx(
        alone.expected_at_bar * tested / alone.tested
    )


# ---------- 16 bit and float pictures say 8 bit levels the same ----------


@pytest.mark.parametrize("kind", ["16 bit", "float"])
def test_a_16_bit_and_a_float_pair_give_the_8_bit_pairs_strays_in_8_bit_levels(kind):
    test, reference, _ = enlarged(scene_discs(SHAPE, 3), Resampling.BICUBIC, 3)
    plain = read(test, reference, aligned=True)
    if kind == "16 bit":
        both = read(test.astype(np.uint16) * 257, reference.astype(np.uint16) * 257, aligned=True)
        white = 65535.0
    else:
        both = read(test / 255.0, reference / 255.0, aligned=True)
        white = 1.0
    assert kept_places(both) == kept_places(plain)
    entry = map_block(both.difference_map, both.pair)[NOT_IN_REFERENCE_NAME]
    first = map_block(plain.difference_map, plain.pair)[NOT_IN_REFERENCE_NAME]
    assert entry["in_8bit_factor"] == pytest.approx(255 / white)
    assert len(entry["pixels"]) == len(first["pixels"]) > 20
    there_at = {(p["y"], p["x"]): p for p in first["pixels"]}
    for here in entry["pixels"]:
        there = there_at[here["y"], here["x"]]
        for key in ("residual_in_8bit_levels", "reference_stands_out_in_8bit_levels"):
            assert here[key] == pytest.approx(there[key], abs=0.02)
        assert here["residual"] == pytest.approx(here["residual_in_8bit_levels"] * white / 255)
    if kind == "16 bit":
        # Half a stored step, 128.5 of 65535, is half a level of 255 in the 8 bit picture as well.
        floor = by_name(both)[NOT_IN_REFERENCE_NAME].details["sigma_floor_in_8bit_levels"]
        assert floor == pytest.approx(0.5)
        assert by_name(plain)[NOT_IN_REFERENCE_NAME].details["sigma_floor_in_8bit_levels"] == 0.5
    # Patterns: the same stripe of 6 levels reads 6 levels in a 16 bit picture.
    scene16 = eight_bit(STRIPE_SCENE + stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0)).astype(np.uint16) * 257
    both16 = read(scene16, eight_bit(STRIPE_SCENE).astype(np.uint16) * 257, aligned=True)
    pattern = one_pattern(both16)
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(6.0, abs=1.0)
