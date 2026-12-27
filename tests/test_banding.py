"""Steps between flat bands (`banding`) and the borders the reference lacks (`banding_added`).

Every expected number below is worked out from the rule in src/noise_analyzer/banding.py, in the
comment above the test, and never read from an output. The windows are built by hand where the
math is exact (a step of height h in cells of -h/2 and +h/2, a plane of slope m), and whole pictures
are staircases whose borders sit where the windows are centred.

Facts the comments use. A window of n x n cells has cell centres at -(n-1)/2 ... (n-1)/2. For an
upright step h/2 sign(X) the step template is sign(X)/n, so (w . t) = (h/2) n^2 / n = h n / 2, the
plane template p_x gives (w . p_x)^2 = (h/2)^2 (sum |X|)^2 / (sum X^2), and the gain of a step of
height 1 is unit_gain(n) = n^2 / 4 x (1 - 3/4 x n^2 / (n^2 - 1)). Rounding leaves a variance of
(1/12) / q^2 per cell of q x q pixels, which is 1/48 for q = 2 and 1/192 for q = 4.
"""

import math
import re
import warnings
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze_pairs, from_array
from noise_analyzer.banding import (
    CHECK_PIXELS,
    LIMIT,
    MAX_LISTED,
    REACH,
    SIZES,
    Borders,
    analyze_banding,
    banding_block,
    banding_reading,
    cells_with,
    empty_borders,
    listed,
    rounding_step,
    share_beside,
    unit_gain,
    window_counts,
)
from noise_analyzer.banding import _partners as partners
from noise_analyzer.banding import _scan as scan
from noise_analyzer.banding import _step_that_would_show as would_show
from noise_analyzer.banding_reference import (
    BANDING_ADDED_NAME,
    banding_added,
    banding_added_block,
    banding_added_reading,
)
from noise_analyzer.banding_reference import _steps as steps_of
from noise_analyzer.checks import CHECKS, kind_of
from noise_analyzer.cli import banding_added_line, banding_line, main
from noise_analyzer.compare import compare_all, map_block
from noise_analyzer.readings import READINGS
from noise_analyzer.report import analyze_all, build_report
from noise_analyzer.result import Check, Result

FLOOR_2 = 1 / 12 / 4  # rounding alone, per 2 x 2 pixel cell
FLOOR_4 = 1 / 12 / 16  # per 4 x 4 pixel cell


def picture(a):
    return from_array(np.asarray(a, dtype=np.uint8), transfer="srgb")


def stairs(columns=400, rows=96, spacing=60, step=2, base=100, count=None):
    """Vertical bands `spacing` pixels wide, each `step` levels above the last, so the borders sit
    at spacing, 2 spacing, ..."""
    k = np.arange(columns) // spacing
    if count is not None:
        k = np.minimum(k, count)
    return np.tile((base + step * k).astype(np.uint8), (rows, 1))


def step_window(height, slope=0.0, n=8):
    """A window of n x n cells: a step of `height` through the middle (cells of -h/2 and +h/2) and a
    plane that rises by `slope` per cell down the rows."""
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    return height / 2 * np.sign(x) + slope * y


def places(w, q=2, floor=FLOOR_2, bad=None):
    n = w.shape[0]
    return scan(w, np.zeros(w.shape, bool) if bad is None else bad, q, n, floor, False)


# ---------- the numbers of the math ----------


def test_the_gain_of_a_unit_step_is_the_closed_form():
    # (w . t)^2 = (n / 2)^2 and (w . p_x)^2 = (sum |X| / 2)^2 / sum X^2; for n = 16 the sums are
    # sum |X| = 16 x 64 = 1024 and sum X^2 = 16 x 340 = 5440, so the gain is 64 - 1024^2 / 4 / 5440
    assert unit_gain(16) == pytest.approx(64 - 1024**2 / 4 / 5440, rel=1e-12)
    assert unit_gain(16) == pytest.approx(256 / 4 * (1 - 0.75 * 256 / 255), rel=1e-12)
    # n = 8: sum |X| = 8 x 16 = 128, sum X^2 = 8 x 42 = 336
    assert unit_gain(8) == pytest.approx(16 - 128**2 / 4 / 336, rel=1e-12)


def test_a_step_of_one_level_over_grain_of_one_level_has_t_of_58_in_a_window_of_32_pixels():
    # The module text: grain of 1 level in 2 x 2 cells leaves 1/4 per cell, rounding 1/12 of that
    # more, so T = unit_gain / (1/4 (1 + 1/12)) = 256 (1 - 3/4 256/255) / (1 + 1/12) = 58.4
    s2 = 0.25 * (1 + 1 / 12)
    assert unit_gain(16) / s2 == pytest.approx(256 * (1 - 0.75 * 256 / 255) / (13 / 12), rel=1e-12)
    assert unit_gain(16) / s2 == pytest.approx(58.4, abs=0.05)
    assert 58.4 > LIMIT


@pytest.mark.parametrize("height", [1.0, 2.0, 5.0])
def test_a_clean_step_has_its_height_and_t_from_the_gain_over_the_rounding(height):
    # No leftover: s2 is the rounding alone (1/48 for cells of 2 x 2 pixels) and the long-range
    # value is 0, so T = height^2 unit_gain(8) / (1/48)
    found = places(step_window(height))
    assert found.height == pytest.approx([height], abs=1e-12)
    assert found.k.tolist() == [0]
    assert found.statistic == pytest.approx([height**2 * unit_gain(8) / FLOOR_2], rel=1e-9)


def test_cells_of_4_pixels_have_a_sixteenth_of_the_rounding_to_beat():
    # q = 4: rounding leaves (1/12) / 16 per cell, so the same step has 4 times the T of q = 2
    q4 = places(step_window(2.0, n=16), q=4, floor=FLOOR_4)
    assert q4.statistic == pytest.approx([4 * unit_gain(16) / FLOOR_4], rel=1e-9)


def test_a_plane_is_taken_off_the_gain_and_its_energy_sets_the_long_range_value():
    # w = h/2 sign(X) + m Y, h = 2, m = 0.1, n = 8. The step is orthogonal to p_y, so
    #   gain = h^2 unit_gain(8) - m^2 sum Y^2 = 4 x 3.8095 - 0.01 x 336 = 11.878
    # The step leaves m Y: its 2 x 2 blocks have means +-1 and +-3 (times m) over 4 columns of
    # blocks and 2 rows of each sign, so sum z^2 = m^2 x 4 x 2 x (1 + 9) = 80 m^2 and the
    # long-range value is 4 cells x 80 m^2 / 14 = 22.857 m^2, above the plain leftover 336 m^2 / 62
    gain = 4 * unit_gain(8) - 0.01 * 336
    found = places(step_window(2.0, 0.1))
    assert found.statistic == pytest.approx([gain / (4 * 80 * 0.01 / 14)], rel=1e-9)
    assert found.height == pytest.approx([2.0], abs=1e-12)


def test_a_leftover_finer_than_the_blocks_sets_the_noise_by_its_own_energy():
    # A checkerboard of +-c over the step: its 2 x 2 blocks average to 0, so the long-range value
    # is 0, and it is orthogonal to the step and the plane, so the gain is that of the step alone,
    # h^2 unit_gain(8). It leaves c^2 in each of the 64 cells, spread over 64 - 2 = 62 numbers:
    # s2 = 64 c^2 / 62, which is over the rounding 1/48 for c = 0.3 (0.093)
    n, c, h = 8, 0.3, 2.0
    cells = np.arange(n)
    checker = c * (-1.0) ** (cells[:, None] + cells[None, :])
    found = places(step_window(h) + checker)
    assert found.statistic == pytest.approx([h * h * unit_gain(8) / (64 * c * c / 62)], rel=1e-9)
    assert found.height == pytest.approx([h], abs=1e-12)


def test_a_plane_as_steep_as_the_step_leaves_no_gain():
    # h = 4, m = 1: the plane takes m^2 x 336 = 336 of the gain, h^2 unit_gain(8) = 61: negative
    assert len(places(step_window(4.0, 1.0)).row) == 0


def test_slope_left_inside_the_halves_over_half_the_step_is_no_band_border():
    # A sawtooth: w = sign(X) + m X, n = 8, sloping against the step. The slope left in the halves
    # is m (the step is orthogonal to the half-slope template), the step fitted is
    # h' = h + m n / 2 = 2 + 4 m (h = 2), and left = m n / (2 h') = 4 m / (2 + 4 m):
    #   m = -0.2 gives h' = 1.2, left = -0.67 (over half: out; its T is 65.8, so only this rule
    #   refuses it); m = -0.1 gives h' = 1.6, left = -0.25 (in)
    n = 8
    c = np.arange(n) - (n - 1) / 2
    x, _ = np.meshgrid(c, c)
    out = places(np.sign(x) - 0.2 * x)
    assert len(out.row) == 0
    kept = places(np.sign(x) - 0.1 * x)
    assert len(kept.row) == 1 and kept.height[0] == pytest.approx(1.6, abs=1e-12)


def test_a_step_over_six_levels_is_an_edge_of_the_scene():
    assert len(places(step_window(6.0)).row) == 1
    assert len(places(step_window(6.1)).row) == 0


def test_the_steps_of_16_bit_storage_are_not_bands():
    # A 16-bit gradient of 1/20 stored step per pixel has flat bands 20 pixels wide, 1/257 = 0.004
    # levels high. The same staircase 26 stored steps high is 0.101 levels, just over the limit
    ramp = np.tile(np.arange(400) // 20, (96, 1))
    for height, share in ((1, 0.0), (26, 1.0)):
        image = from_array((25700 + height * ramp).astype(np.uint16), transfer="srgb")
        reading = banding_reading(analyze_banding(image), ~image.invalid)
        assert reading.value == pytest.approx(share, abs=0.35 * share)


def test_a_window_with_a_flagged_cell_is_left_out():
    bad = np.zeros((8, 8), bool)
    bad[3, 3] = True
    assert len(places(step_window(2.0), bad=bad).row) == 0
    assert len(places(step_window(2.0), bad=bad.copy() & False).row) == 1


@pytest.mark.parametrize("angle", range(12))
def test_a_step_in_any_of_the_twelve_directions_is_found_in_that_direction(angle):
    # A step through the middle at angle k pi / 12, one cell wide ramp: the template of its own
    # direction fits best and the reading names it, the height staying near the drawn one
    n = 16
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    a = angle * np.pi / 12
    w = 1.0 * np.clip((x * np.cos(a) + y * np.sin(a)) / 0.5, -1, 1)
    found = scan(w, np.zeros(w.shape, bool), 2, n, FLOOR_2, False)
    assert found.k.tolist() == [angle]
    assert found.height[0] == pytest.approx(2.0, abs=0.35)


# ---------- the partner rule ----------


def pair_of(*specs):
    """specs: (row, column, direction in degrees, signed height) of each place."""
    rows, columns, normals, heights = [], [], [], []
    for r, c, degrees, h in specs:
        a = math.radians(degrees)
        rows.append(r)
        columns.append(c)
        normals.append([math.sin(a), math.cos(a)])
        heights.append(h)
    normal = np.array(normals) * np.sign(heights)[:, None]
    return partners(np.array(rows, float), np.array(columns, float), normal, np.array(heights))


def test_two_steps_of_one_sign_and_height_across_a_band_are_partners():
    found, distance = pair_of((50, 100, 0, 2.0), (50, 160, 0, 2.0))
    assert found.tolist() == [True, True]
    assert distance == pytest.approx([60.0, 60.0])


def test_a_lone_step_has_no_partner():
    found, distance = pair_of((50, 100, 0, 2.0))
    assert found.tolist() == [False] and math.isnan(distance[0])


def test_steps_of_opposite_sign_are_not_partners():
    # Brighter to the right at one, darker to the right at the other: a stripe, not a staircase
    assert pair_of((50, 100, 0, 2.0), (50, 160, 0, -2.0))[0].tolist() == [False, False]


def test_a_partner_lies_8_to_256_pixels_across_the_band():
    assert pair_of((50, 100, 0, 2.0), (50, 108, 0, 2.0))[0].tolist() == [True, True]
    assert pair_of((50, 100, 0, 2.0), (50, 104, 0, 2.0))[0].tolist() == [False, False]
    assert pair_of((50, 100, 0, 2.0), (50, 352, 0, 2.0))[0].tolist() == [True, True]
    assert pair_of((50, 100, 0, 2.0), (50, 360, 0, 2.0))[0].tolist() == [False, False]


def test_a_partner_has_a_height_of_0_6_to_1_67_times_as_much():
    # 3 / 2 = 1.5 and 2 / 3 = 0.67 lie inside; 4 / 2 = 2 and 2 / 4 = 0.5 outside
    assert pair_of((50, 100, 0, 2.0), (50, 160, 0, 3.0))[0].tolist() == [True, True]
    assert pair_of((50, 100, 0, 2.0), (50, 160, 0, 4.0))[0].tolist() == [False, False]
    # 1.7 / 1 is just over 1.67 one way and 0.59 under 0.6 the other
    assert pair_of((50, 100, 0, 1.0), (50, 160, 0, 1.7))[0].tolist() == [False, False]
    assert pair_of((50, 100, 0, 1.0), (50, 160, 0, 1.6))[0].tolist() == [True, True]


def test_a_partner_has_a_direction_with_a_cosine_over_0_8():
    # cos 30 degrees = 0.87 passes, cos 45 degrees = 0.71 does not. The rule looks from each place
    # along its own direction: from the turned place the first one lies 60 sin 30 = 30 pixels
    # beside its line, over 6 + 52 / 4 = 19, so only the first place finds a partner
    assert pair_of((50, 100, 0, 2.0), (50, 160, 30, 2.0))[0].tolist() == [True, False]
    assert pair_of((50, 100, 0, 2.0), (50, 160, 45, 2.0))[0].tolist() == [False, False]


def test_a_partner_lies_on_the_line_across_the_band_not_far_beside_it():
    # 60 across and 30 along is over 6 + 60 / 4 = 21 pixels of play; 8 along is inside
    assert pair_of((50, 100, 0, 2.0), (80, 160, 0, 2.0))[0].tolist() == [False, False]
    assert pair_of((50, 100, 0, 2.0), (58, 160, 0, 2.0))[0].tolist() == [True, True]


def test_a_close_partner_has_little_room_beside_the_line():
    # 8 across leaves 6 + 8 / 4 = 8 pixels of play: 6 beside is inside, 12 beside is not (both
    # places share the square of 16 x 16 pixels that the search looks in)
    assert pair_of((50, 100, 0, 2.0), (56, 108, 0, 2.0))[0].tolist() == [True, True]
    assert pair_of((50, 100, 0, 2.0), (62, 108, 0, 2.0))[0].tolist() == [False, False]


def test_places_far_beside_the_picture_edge_search_without_error():
    found, _ = pair_of((0, 0, 0, 2.0), (0, 60, 0, 2.0), (5, 3, 90, -1.0))
    assert found.tolist() == [True, True, False]


# ---------- pictures ----------


def test_a_staircase_gives_the_share_of_columns_within_16_pixels_of_its_borders():
    # Borders at 60, 120, ..., 360 of 400 columns. Windows of 16 pixels start every 4 pixels, so
    # the ones centred on a border (start 52, ..., a multiple of 4) see a clean step and every
    # other window holds a border off-centre, which the slope rule or T rejects (the run says the
    # marks all sit on the borders); marks run over all rows, so each border covers its column
    # +-16 = 33 columns of every row: 6 x 33 / 400
    found = analyze_banding(picture(stairs()))
    assert set(found.marked.centre_column.tolist()) == {60, 120, 180, 240, 300, 360}
    result = banding_reading(found, np.ones((96, 400), bool))
    assert result.value == pytest.approx(6 * 33 / 400, abs=1e-12)
    assert result.spread is None and result.unit == "fraction"
    assert result.details["median_step_in_8bit_levels"] == pytest.approx(2.0, abs=1e-9)
    assert result.details["median_distance_between_partners_in_pixels"] == 60.0
    assert result.details["places_marked"] == result.details["places_before_the_partner_rule"]


def test_the_step_drawn_in_rows_is_a_border_across_the_rows():
    # The same staircase turned a quarter: the direction across the border is 90 degrees
    found = analyze_banding(picture(stairs(columns=400, rows=96).T))
    assert np.degrees(found.marked.angle).tolist() == pytest.approx([90.0] * len(found.marked))
    assert set(found.marked.centre_row.tolist()) == {60, 120, 180, 240, 300, 360}
    assert np.all(found.marked.height > 0)


def test_a_staircase_going_down_has_borders_of_the_other_sign():
    up = analyze_banding(picture(stairs()))
    down = analyze_banding(picture(stairs()[:, ::-1]))
    assert np.all(up.marked.height > 0) and np.all(down.marked.height < 0)


def test_a_single_step_has_no_partner_and_the_reading_is_0():
    a = np.full((96, 400), 100, np.uint8)
    a[:, 200:] = 102
    found = analyze_banding(picture(a))
    assert len(found.borders) > 0 and len(found.marked) == 0
    assert banding_reading(found, np.ones(a.shape, bool)).value == 0.0


def test_a_stripe_has_steps_of_opposite_signs_and_no_partner():
    a = np.full((96, 400), 100, np.uint8)
    a[:, 150:210] = 102
    assert len(analyze_banding(picture(a)).marked) == 0


def test_steps_300_pixels_apart_are_no_band_and_200_pixels_apart_are():
    far, near = np.full((96, 700), 100, np.uint8), np.full((96, 700), 100, np.uint8)
    far[:, 100:] += 2
    far[:, 400:] += 2
    near[:, 100:] += 2
    near[:, 300:] += 2
    assert len(analyze_banding(picture(far)).marked) == 0
    assert len(analyze_banding(picture(near)).marked) > 0


def test_a_staircase_of_steps_over_6_levels_is_left_to_the_scene():
    assert len(analyze_banding(picture(stairs(step=8))).marked) == 0
    assert len(analyze_banding(picture(stairs(step=5))).marked) > 0


def test_white_noise_gives_no_band_border():
    # A place needs a normal value over 5 (T > 25): about 3e-7 for each of 12 directions in each
    # of the 5000 windows, 0.02 places expected, and the partner rule asks for two
    g = np.random.default_rng(1)
    a = np.clip(np.rint(128 + 2 * g.standard_normal((160, 160))), 0, 255).astype(np.uint8)
    found = analyze_banding(picture(a))
    assert len(found.marked) == 0


def test_a_picture_with_a_borders_window_of_pinned_pixels_loses_those_windows():
    a = stairs().copy()
    a[:, 118:122] = 255
    found = analyze_banding(picture(a))
    assert 120 not in set(found.marked.centre_column.tolist())
    assert found.free_windows < found.windows


@pytest.mark.parametrize("flag", ["invalid", "at_low", "at_high", "piled"])
def test_a_window_with_an_invalid_pinned_or_piled_pixel_is_left_out(flag):
    # One flagged pixel at (40, 119) lies in every window of the border at 120 that holds it
    # (rows 40 +-: all windows of 16, 32 and 64 pixels whose rows reach 40 and columns 119)
    image = picture(stairs())
    mask = np.zeros((96, 400), bool)
    mask[40, 119] = True
    flagged = replace(image, **{flag: mask})
    clean, found = analyze_banding(image), analyze_banding(flagged)
    m, c = found.marked, clean.marked

    def holds(b):
        return (b.top <= 40) & (b.top + b.size > 40) & (b.left <= 119) & (b.left + b.size > 119)

    assert holds(c).sum() > 0 and holds(m).sum() == 0
    assert len(m) == len(c) - int(holds(c).sum())
    assert found.free_windows < clean.free_windows


def test_a_16_bit_picture_reads_as_the_8_bit_one():
    a = stairs()
    eight = analyze_banding(picture(a))
    deep = analyze_banding(from_array(a.astype(np.uint16) * 257, transfer="srgb"))
    assert len(deep.borders) == len(eight.borders)
    assert deep.borders.height == pytest.approx(eight.borders.height, abs=1e-9)
    assert deep.borders.statistic == pytest.approx(eight.borders.statistic, rel=1e-9)


def test_the_rounding_of_a_colour_picture_adds_the_squared_weights():
    # Three independent roundings of 1/12 each, weighted 0.2126, 0.7152 and 0.0722
    weights = 0.2126**2 + 0.7152**2 + 0.0722**2
    grey = from_array(np.zeros((8, 8), np.uint8), transfer="srgb")
    colour = from_array(np.zeros((8, 8, 3), np.uint8), transfer="srgb")
    assert rounding_step(grey) == pytest.approx(1 / 12)
    assert rounding_step(colour) == pytest.approx(weights / 12)
    assert weights == pytest.approx(0.5619, abs=1e-4)


def test_a_picture_with_no_stored_step_is_rounded_at_a_16_bit_step():
    x = np.random.default_rng(2).random((16, 16))
    image = from_array(x, transfer="srgb", white=1.0)
    assert image.step is None
    assert rounding_step(image) == pytest.approx((255 / 65535) ** 2 / 12)


def test_the_reading_has_no_value_when_no_window_fits_and_says_why():
    result = banding_reading(analyze_banding(picture(np.zeros((10, 40)))), np.ones((10, 40), bool))
    assert result.value is None and "smaller than the smallest window" in result.details["reason"]
    assert result.checks_passed is False


def test_the_reading_has_no_value_when_every_window_holds_a_pinned_pixel():
    a = np.zeros((64, 64), np.uint8)
    result = banding_reading(analyze_banding(picture(a)), np.ones(a.shape, bool))
    assert result.value is None and "pinned" in result.details["reason"]


def test_the_reading_has_no_value_when_every_window_holds_an_invalid_pixel():
    x = np.full((48, 48), np.nan)
    image = from_array(x, transfer="srgb", white=255.0)
    result = banding_reading(analyze_banding(image), ~image.invalid)
    assert result.value is None and result.details["reason"]


@pytest.mark.parametrize("shape", [(1, 1), (7, 9), (15, 200), (17, 17), (33, 31), (40, 41, 3)])
@pytest.mark.parametrize("kind", ["constant", "noise", "float", "deep"])
def test_odd_pictures_give_a_value_or_a_reason_and_no_warning(shape, kind):
    g = np.random.default_rng(3)
    if kind == "constant":
        a = np.full(shape, 90, np.uint8)
    elif kind == "noise":
        a = g.integers(0, 256, shape).astype(np.uint8)
    elif kind == "float":
        a = g.random(shape)
    else:
        a = g.integers(0, 65536, shape).astype(np.uint16)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = from_array(a, transfer="srgb", white=1.0 if kind == "float" else None)
        result = banding_reading(analyze_banding(image), ~image.invalid)
    assert (result.value is None and result.details["reason"]) or 0.0 <= result.value <= 1.0


def test_the_same_picture_gives_the_same_borders():
    a = stairs()
    first, second = analyze_banding(picture(a)), analyze_banding(picture(a))
    for name in ("top", "left", "size", "height", "angle", "statistic", "paired"):
        assert np.array_equal(getattr(first.borders, name), getattr(second.borders, name))


# ---------- the share of the picture ----------


def marks(*centres, size=16):
    rows = np.array([r - size // 2 for r, _ in centres])
    columns = np.array([c - size // 2 for _, c in centres])
    n = len(centres)
    return Borders(
        rows,
        columns,
        np.full(n, size),
        np.zeros(n, np.int64),
        np.ones(n),
        np.zeros(n),
        np.full(n, 99.0),
        np.ones(n, bool),
        np.full(n, np.nan),
    )


def test_the_share_counts_the_pixels_within_16_pixels_square_of_a_border():
    # One mark at (50, 100) covers rows 34..66 and columns 84..116: 33 x 33 pixels of 100 x 200
    valid = np.ones((100, 200), bool)
    assert REACH == 16
    assert share_beside(marks((50, 100)), (100, 200), valid) == pytest.approx(33 * 33 / 20000)
    # at the corner the square is cut: rows 0..21, columns 0..21
    assert share_beside(marks((5, 5)), (100, 200), valid) == pytest.approx(22 * 22 / 20000)
    assert share_beside(empty_borders(), (100, 200), valid) == 0.0


def test_the_share_is_of_the_valid_pixels_only():
    valid = np.ones((100, 200), bool)
    valid[:, :100] = False
    # of the 10000 valid pixels (columns 100..199) the square holds columns 100..116: 33 x 17
    assert share_beside(marks((50, 100)), (100, 200), valid) == pytest.approx(33 * 17 / 10000)
    assert share_beside(marks((50, 100)), (100, 200), np.zeros((100, 200), bool)) == 0.0


def test_the_reading_is_over_the_valid_pixels_given():
    found = analyze_banding(picture(stairs()))
    valid = np.ones((96, 400), bool)
    valid[:, 200:] = False
    # columns 0..199 valid; borders 60, 120, 180 cover 44..76, 104..136, 164..196: 3 x 33 columns
    assert banding_reading(found, valid).value == pytest.approx(3 * 33 / 200)


def test_the_block_lists_at_most_1000_borders_evenly_spread_not_the_first_1000():
    n = 2500
    rows = np.arange(n)
    many = Borders(
        rows,
        rows,
        np.full(n, 16),
        np.zeros(n, np.int64),
        np.ones(n),
        np.zeros(n),
        np.full(n, 99.0),
        np.ones(n, bool),
        np.full(n, np.nan),
    )
    out = listed(many, True)
    assert MAX_LISTED == 1000 and len(out) == 1000
    assert out[0]["row"] == 8 and out[-1]["row"] == n - 1 + 8
    assert max(e["row"] for e in out) > 2400
    spacing = np.diff([e["row"] for e in out])
    assert spacing.min() >= 2 and spacing.max() <= 3
    assert len(listed(marks((50, 100), (60, 120)), True)) == 2
    assert listed(marks((50, 100)), False)[0]["height_in_8bit_levels"] is None


def test_the_block_of_a_picture_names_each_border():
    found = analyze_banding(picture(stairs()))
    block = banding_block(found)
    assert block["borders_marked"] == len(found.marked) == block["borders_listed"]
    first = block["borders"][0]
    assert set(first) == {
        "row",
        "column",
        "height_in_8bit_levels",
        "direction_degrees",
        "window_pixels",
    }
    assert first["height_in_8bit_levels"] == pytest.approx(2.0)
    assert first["direction_degrees"] == pytest.approx(0.0)


# ---------- the checks ----------


def test_the_two_checks_are_in_the_table_with_their_kinds():
    assert kind_of("band_windows_valid") == "wrong"
    assert kind_of("bands_would_show") == "hide"
    assert CHECKS["bands_would_show"].reason


def test_the_windows_with_a_bad_pixel_are_counted_by_a_summed_table():
    # 64 x 64 pixels = 32 x 32 cells, windows of 16 cells every second cell: 9 x 9 = 81. A flagged
    # cell at (16, 16) lies in the windows starting at 2, 4, ..., 16 in each axis: 8 x 8 = 64.
    bad = np.zeros((32, 32), bool)
    bad[16, 16] = True
    starts = np.arange(0, 17, 2)
    free = window_counts(bad, 16, starts, starts) == 0
    assert free.shape == (9, 9) and int(free.sum()) == 81 - 64
    corner = np.zeros((32, 32), bool)
    corner[0, 0] = True
    assert int((window_counts(corner, 16, starts, starts) == 0).sum()) == 80


def test_a_bad_pixel_in_the_middle_fails_the_windows_check_and_one_in_the_corner_does_not():
    mid = np.full((64, 64), 100.0)
    mid[32, 32] = np.nan
    corner = np.full((64, 64), 100.0)
    corner[0, 0] = np.nan
    checks = {}
    for name, x in (("mid", mid), ("corner", corner)):
        image = from_array(x, transfer="srgb", white=255.0)
        found = analyze_banding(image)
        checks[name] = {c.name: c for c in banding_reading(found, ~image.invalid).checks}
    # the 32-pixel windows start at 0, 4, ..., 32 of the 64 pixels: 9 x 9 = 81 of them. A cell at
    # (16, 16) is in the 64 that start at 2..16 cells; one at the corner is in 1 of them.
    assert not checks["mid"]["band_windows_valid"].passed
    assert checks["mid"]["band_windows_valid"].value == pytest.approx(17 / 81)
    assert checks["corner"]["band_windows_valid"].passed
    assert checks["corner"]["band_windows_valid"].value == pytest.approx(80 / 81)


def test_a_flat_picture_shows_a_step_far_under_one_level():
    # Every window leaves only the rounding, 1/48 per cell, so T reaches 25 at
    # sqrt(25 / 48 / unit_gain(16)) = 0.1815 levels, and all windows show a step of 1 level
    image = picture(np.full((96, 96), 100))
    found = analyze_banding(image)
    result = banding_reading(found, ~image.invalid)
    expected = math.sqrt(LIMIT * FLOOR_2 / unit_gain(16))
    assert expected == pytest.approx(0.1815, abs=1e-4)
    assert found.show_height == pytest.approx(expected, rel=1e-9)
    shows = {c.name: c for c in result.checks}["bands_would_show"]
    assert shows.passed and shows.value == 1.0
    assert result.details["median_step_that_would_show_in_8bit_levels"] == pytest.approx(expected)


def test_grain_of_2_levels_hides_a_step_of_1_level():
    # Grain of 2 levels leaves 4 / 4 = 1 per 2 x 2 cell, so T reaches 25 at about
    # sqrt(25 x 1 / unit_gain(16)) = 1.26 levels: over 1 level in at least half of the windows
    g = np.random.default_rng(4)
    a = np.clip(np.rint(128 + 2 * g.standard_normal((160, 160))), 0, 255).astype(np.uint8)
    image = picture(a)
    result = banding_reading(analyze_banding(image), ~image.invalid)
    shows = {c.name: c for c in result.checks}["bands_would_show"]
    assert not shows.passed and shows.value < 0.5
    assert 1.2 < result.details["median_step_that_would_show_in_8bit_levels"] < 1.6
    assert "bands_would_show" in result.could_hide
    assert result.value == 0.0 and result.checks_passed


def test_the_step_that_would_show_is_worked_out_after_the_plane_is_taken_off():
    # A smooth ramp of 0.1 and 0.05 levels per cell leaves nothing after a plane, so it shows
    # a step as small as a flat window does: sqrt(25 x (1/48) / unit_gain(16)) = 0.1815 levels
    n = 16
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    ramp = 100 + 0.1 * x + 0.05 * y
    shown = scan(ramp, np.zeros(ramp.shape, bool), 2, n, FLOOR_2, True).show
    assert shown == pytest.approx([math.sqrt(LIMIT * FLOOR_2 / unit_gain(16))], rel=1e-9)


def test_a_picture_half_flat_and_half_grain_passes_when_only_a_part_of_it_shows():
    # Left 48 columns flat, the rest grain of 2 levels. The 32-pixel windows start every 4
    # pixels: the 5 that start at 0 to 16 lie in the flat part (5 of 33 positions), and the
    # ones in the grain do not show 1 level, so between 5/33 and a half of the windows show it
    g = np.random.default_rng(6)
    a = np.clip(np.rint(128 + 2 * g.standard_normal((160, 160))), 0, 255)
    a[:, :48] = 128
    image = picture(a)
    result = banding_reading(analyze_banding(image), ~image.invalid)
    shows = {c.name: c for c in result.checks}["bands_would_show"]
    assert 5 / 33 <= shows.value < 0.5 and not shows.passed


def test_bands_do_not_count_as_grain_that_hides_bands():
    # Clean bands 40 pixels wide with steps of 5 levels: most windows of 32 pixels hold a step off
    # their middle, which a plane does not explain, so the leftover alone would ask for a step over
    # 1 level there. A band found shows that the rounding is all that hides a step. The picture
    # holds multiples of 5 only, so its rounding is 25/12 a pixel, and in a window of 32 pixels
    # T = 25 at 5 times the 0.1815 levels of whole-number rounding, 0.91
    image = picture(stairs(spacing=40, step=5))
    result = banding_reading(analyze_banding(image), ~image.invalid)
    shows = {c.name: c for c in result.checks}["bands_would_show"]
    assert shows.passed and shows.value > 0.9
    most = 5 * math.sqrt(LIMIT * FLOOR_2 / unit_gain(16))
    assert result.details["median_step_that_would_show_in_8bit_levels"] <= most * (1 + 1e-9)


def test_a_band_found_says_what_would_show_within_16_pixels_of_it():
    # Windows start every 4 pixels, so 16 pixels are 4 places. The band at the middle of place
    # (7, 9) has a height of -2 and T = 100: a step of 2 sqrt(25 / 100) = 1 level would show there
    own = np.full((20, 20), 3.0)
    own[7, 8] = 0.5
    own[0, 0] = np.nan
    borders = replace(
        empty_borders(),
        top=np.array([7 * 4]),
        left=np.array([9 * 4]),
        size=np.array([32]),
        height=np.array([-2.0]),
        statistic=np.array([100.0]),
    )
    expected = np.full((20, 20), 3.0)
    expected[3:12, 5:14] = 1.0
    expected[7, 8] = 0.5
    expected[0, 0] = np.nan
    assert would_show(own, borders).tolist() == expected[~np.isnan(expected)].tolist()


def test_without_a_known_scale_the_levels_are_not_given_and_the_check_says_so():
    x = np.random.default_rng(5).random((96, 96)) * 3
    image = from_array(x, transfer="linear")
    assert image.white_assumed and image.above_white
    found = analyze_banding(image)
    assert not found.levels_known
    result = banding_reading(found, ~image.invalid)
    assert result.details["median_step_in_8bit_levels"] is None
    assert result.details["median_step_that_would_show_in_8bit_levels"] is None
    shows = {c.name: c for c in result.checks}["bands_would_show"]
    assert not shows.passed and "scale" in shows.note
    assert banding_block(found)["unit"] is None


# ---------- the registers ----------


def test_both_readings_are_in_the_table_of_readings():
    for name, version in (("banding", 1), ("banding_added", 2)):
        assert READINGS[name].version == version and READINGS[name].use == "judge"
        assert READINGS[name].reason.endswith("scores best")
    assert Result("banding", 0.0, "fraction").version == 1


def test_the_reading_names_its_blind_spots():
    spots = " ".join(
        banding_reading(analyze_banding(picture(stairs())), np.ones((96, 400), bool)).blind_spots
    )
    for word in (
        "narrower than 8 pixels",
        "under the grain",
        "one colour channel",
        "two flat fills",
        "over about 7 levels",
        "wavy",
        "enlarging",
    ):
        assert word in spots


# ---------- the report and the command ----------


def test_analyze_all_carries_the_reading_and_the_report_the_block():
    image = picture(stairs())
    analysis = analyze_all(image)
    reading = next(r for r in analysis.results if r.name == "banding")
    assert reading.value == pytest.approx(6 * 33 / 400)
    marked = analyze_banding(image).marked
    assert analysis.banding.marked.centre_column.tolist() == marked.centre_column.tolist()
    report = build_report(image, analysis.results, banding=banding_block(analysis.banding))
    assert report["banding"]["borders_marked"] == len(analysis.banding.marked)
    assert "banding" not in build_report(image, analysis.results)


def test_analyze_pairs_carries_both_readings_and_the_blocks():
    a = stairs()
    alone = next(analyze_pairs([(a, None)]))
    assert alone.error is None
    assert "banding" in {r["name"] for r in alone.report["results"]}
    assert alone.report["banding"]["borders_marked"] > 0
    both = next(analyze_pairs([(a, a)], aligned=True))
    names = {r["name"] for r in both.report["comparison"]["results"]}
    assert BANDING_ADDED_NAME in names
    assert (
        both.report["comparison"]["difference_map"][BANDING_ADDED_NAME]["borders_the_reference_has"]
        > 0
    )


def test_the_line_of_the_command_reads_as_the_example():
    clean = Result(
        "banding",
        0.23,
        "fraction",
        None,
        (),
        {"places_marked": 40, "median_step_in_8bit_levels": 1.0},
    )
    assert banding_line(clean) == (
        "banding: 23% of the picture lies beside a step between flat bands (typical step 1.0 level)"
    )
    coarse = Result(
        "banding",
        0.5,
        "fraction",
        None,
        (),
        {"places_marked": 40, "median_step_in_8bit_levels": 2.0},
    )
    assert "(typical step 2.0 levels)" in banding_line(coarse)
    none = Result(
        "banding",
        0.0,
        "fraction",
        None,
        (),
        {"places_marked": 0, "median_step_in_8bit_levels": None},
    )
    assert banding_line(none) == "banding: no step between flat bands found"
    unknown = Result(
        "banding",
        0.5,
        "fraction",
        None,
        (),
        {"places_marked": 3, "median_step_in_8bit_levels": None},
    )
    assert (
        banding_line(unknown) == "banding: 50% of the picture lies beside a step between flat bands"
    )
    missing = Result("banding", None, "fraction", None, (), {"reason": "too small"})
    assert banding_line(missing) == "banding: not measured (too small)"


def test_the_line_of_a_failed_check_is_added_to_the_banding_line():
    failed = Result(
        "banding", 0.1, "fraction", None, (Check("bands_would_show", False, "n"),),
        {"places_marked": 3, "median_step_in_8bit_levels": 1.5},
    )  # fmt: skip
    assert "could hide something" in banding_line(failed)


def test_the_line_of_the_reference_says_how_much_the_true_picture_has_too():
    details = {
        "borders_tested": 40,
        "borders_the_reference_has": 30,
        "borders_the_reference_lacks": 7,
        "borders_not_decided": 3,
        "not_tested": 2,
    }
    line = banding_added_line(Result("banding_added", 0.05, "fraction", None, (), details))
    assert line.startswith(
        "banding the reference does not have: 5% of the picture lies beside a step the "
        "reference lacks"
    )
    assert (
        "of 40 borders of the test picture tested, 30 are in the reference too, 7 are not, "
        "3 could be either and 2 could not be tested"
    ) in line
    missing = Result("banding_added", None, "fraction", None, (), {"reason": "no shift"})
    assert (
        banding_added_line(missing)
        == "banding the reference does not have: not measured (no shift)"
    )


# ---------- the reference ----------


def arrays(test, reference, gain=1.0, row0=0, column0=0, usable=None, limited=None):
    """banding_added on the arrays of a pair: the reference on the scale where full scale is 1."""
    found = analyze_banding(picture(test))
    x_s = np.asarray(reference, float) / 255.0
    usable = np.ones(x_s.shape, bool) if usable is None else usable
    limited = np.zeros(x_s.shape, bool) if limited is None else limited
    return found, banding_added(found, x_s, usable, limited, gain, row0, column0)


def test_a_reference_with_the_same_bands_has_every_border():
    found, added = arrays(stairs(), stairs())
    assert len(found.marked) > 0
    assert added.tested.all() and added.has_it.all() and len(added.added) == 0
    assert added.height_in_reference == pytest.approx(found.marked.height, abs=1e-9)
    assert added.outside == 0 and added.unusable == 0 and added.in_reference == len(found.marked)


def test_a_reference_without_the_bands_lacks_every_border():
    # A ramp of 2 levels per 60 pixels in the reference fits a plane and a step of 0 in every window
    ramp = np.tile(100 + 2 * np.arange(400) / 60, (96, 1))
    found, added = arrays(stairs(), ramp)
    assert not added.has_it.any() and added.tested.all()
    assert len(added.added) == len(found.marked)
    assert np.abs(added.height_in_reference).max() < 0.5


def test_a_reference_with_half_the_step_has_the_border_only_from_half_up():
    # The test picture's step is 2: a reference step of 1.2 is over half (1), 0.8 is under it
    for step, has in ((1.2, True), (0.8, False)):
        reference = 100 + step * (np.arange(400) // 60) * np.ones((96, 1))
        _, added = arrays(stairs(), reference)
        assert added.has_it.all() == has and added.has_it.any() == has
        assert added.height_in_reference == pytest.approx([step] * len(added.marked), abs=1e-9)


def test_a_reference_step_of_the_other_sign_is_not_the_border():
    reference = 100 - 2.0 * (np.arange(400) // 60) * np.ones((96, 1)) + 12
    _, added = arrays(stairs(), reference)
    assert not added.has_it.any()


def test_the_gain_scales_the_reference_before_its_step_is_taken():
    # reference step 0.6 at gain 2 is 1.2 of the test's 2 (has it); at gain 1 it would be 0.6 (not)
    reference = 100 + 0.6 * (np.arange(400) // 60) * np.ones((96, 1))
    assert arrays(stairs(), reference, gain=2.0)[1].has_it.all()
    assert not arrays(stairs(), reference, gain=1.0)[1].has_it.any()


def test_a_border_whose_window_leaves_the_compared_area_is_not_tested():
    # The compared area starts at column 100 of the test picture: windows that begin before it are
    # outside. The border at 120 (a window of 16 starts at 112, of 32 at 104, of 64 at 88) is
    # tested for the first two sizes and not the last; the border at 60 and its windows are out
    found = analyze_banding(picture(stairs()))
    reference = stairs()[:, 100:]
    added = banding_added(
        found,
        reference / 255.0,
        np.ones(reference.shape, bool),
        np.zeros(reference.shape, bool),
        1.0,
        0,
        100,
    )
    marked = found.marked
    outside = marked.left < 100
    assert added.outside == int(outside.sum()) > 0
    assert not added.tested[outside].any()
    assert added.tested[~outside].all()
    assert added.has_it[~outside].all()


def test_the_row_and_column_of_the_compared_area_move_the_windows():
    full = arrays(stairs(), stairs())[1]
    found = analyze_banding(picture(stairs()))
    cut = stairs()[8:, 12:]
    shifted = banding_added(
        found, cut / 255.0, np.ones(cut.shape, bool), np.zeros(cut.shape, bool), 1.0, 8, 12
    )
    inside = (found.marked.top >= 8) & (found.marked.left >= 12)
    assert shifted.tested[inside].all() and shifted.has_it[inside].all()
    assert full.tested.all()


def test_a_window_with_an_unusable_pixel_is_not_tested():
    usable = np.ones((96, 400), bool)
    usable[40, 118] = False
    found, added = arrays(stairs(), stairs(), usable=usable)
    around = (found.marked.left <= 118) & (found.marked.left + found.marked.size > 118)
    around &= (found.marked.top <= 40) & (found.marked.top + found.marked.size > 40)
    assert added.unusable == int(around.sum()) > 0
    assert not added.tested[around].any() and added.tested[~around].all()


def test_a_window_where_the_reference_is_pinned_is_not_tested():
    limited = np.zeros((96, 400), bool)
    limited[40, 118] = True
    found, added = arrays(stairs(), stairs(), limited=limited)
    around = (found.marked.left <= 118) & (found.marked.left + found.marked.size > 118)
    around &= (found.marked.top <= 40) & (found.marked.top + found.marked.size > 40)
    assert added.unusable == int(around.sum()) > 0
    assert not added.tested[around].any()


def test_the_reading_is_the_share_beside_the_borders_the_reference_lacks():
    found, added = arrays(stairs(), 100 + np.zeros((96, 400)))
    valid = np.ones((96, 400), bool)
    result = banding_added_reading(added, found, (), valid)
    assert result.value == pytest.approx(banding_reading(found, valid).value)
    assert result.details["borders_the_reference_lacks"] == len(found.marked)
    assert result.details["borders_the_reference_has"] == 0
    same = banding_added_reading(arrays(stairs(), stairs())[1], found, (), valid)
    assert same.value == 0.0 and same.details["borders_the_reference_has"] == len(found.marked)


def test_the_reading_carries_the_line_up_checks_and_those_of_the_single_picture():
    found, added = arrays(stairs(), stairs())
    line_up = (Check("shift_measured", True, "ok"),)
    result = banding_added_reading(added, found, line_up, np.ones((96, 400), bool))
    assert [c.name for c in result.checks] == [
        "shift_measured",
        "band_windows_valid",
        "bands_would_show",
        "reference_shows_its_steps",
    ]


def grained(values, grain, seed):
    return np.rint(values + grain * np.random.default_rng(seed).standard_normal(values.shape))


def test_the_same_bands_under_separate_grain_are_not_added():
    # Steps of 3 levels in both pictures, each with its own grain of 1 level.
    bands = stairs(columns=1200, rows=384, spacing=100, step=3).astype(float)
    found, added = arrays(grained(bands, 1.0, 1), grained(bands, 1.0, 2))
    assert len(found.marked) > 100 and added.has_it.mean() > 0.9
    result = banding_added_reading(added, found, (), np.ones(bands.shape, bool))
    assert result.value <= 0.01


def test_a_grainy_reference_without_the_bands_still_lacks_them():
    bands = stairs(columns=1200, rows=384, spacing=100, step=3).astype(float)
    ramp = np.tile(98.5 + 3 * np.arange(1200) / 100, (384, 1))
    found, added = arrays(grained(bands, 1.0, 1), grained(ramp, 1.0, 2))
    valid = np.ones(bands.shape, bool)
    assert not added.has_it.any() and added.lacks_it.mean() > 0.9
    result = banding_added_reading(added, found, (), valid)
    assert result.value == pytest.approx(banding_reading(found, valid).value, abs=0.01)


@pytest.mark.parametrize("same", [True, False])
def test_a_reference_with_grain_far_above_the_steps_decides_nothing_and_fails_the_check(same):
    # Steps of 1 level and grain of 20 in the reference: whether the bands are in it cannot be
    # seen, so no share may be called added or shared, and the check has to say so.
    bands = stairs(columns=1200, rows=384, spacing=100, step=1).astype(float)
    ramp = np.tile(99.5 + np.arange(1200) / 100, (384, 1))
    found, added = arrays(bands, grained(bands if same else ramp, 20.0, 2))
    assert len(found.marked) > 100
    result = banding_added_reading(added, found, (), np.ones(bands.shape, bool))
    assert added.undecided.mean() > 0.95 and result.value <= 0.05
    check = next(c for c in result.checks if c.name == "reference_shows_its_steps")
    assert not check.passed and check.value > 0.1


def test_a_step_under_3_errors_of_the_reference_is_not_decided():
    bands = stairs(columns=1200, rows=384, spacing=100, step=1).astype(float)
    found, added = arrays(bands, grained(bands, 4.0, 2))
    again, error = np.abs(found.marked.height), np.zeros(len(found.marked))
    cells = grained(bands, 4.0, 2)
    for i in range(len(error)):
        which = int(found.marked.which[i])
        q, n = SIZES[which]
        top, left = int(found.marked.top[i]), int(found.marked.left[i])
        window = cells[top : top + q * n, left : left + q * n].reshape(n, q, n, q).mean(axis=(1, 3))
        k = np.array([round(found.marked.angle[i] / (np.pi / 12))])
        error[i] = steps_of(window.reshape(1, -1), which, k)[1][0]
    open_ = again < 3 * error
    assert 0.05 < open_.mean() < 0.95
    assert not ((added.has_it | added.lacks_it) & open_).any()
    assert (added.has_it | added.lacks_it)[~open_].mean() > 0.5


def test_the_standard_error_of_the_step_is_the_scatter_the_fitted_steps_have():
    # 3000 windows of a step of 1.5, a plane and grain of 0.4 a cell: the fitted steps are 1.5 on
    # average and scatter by their standard error. The larger of two estimates of the variance is
    # taken, so the error may be up to a fifth too high.
    n = SIZES[0][1]
    noise = 0.4 * np.random.default_rng(5).standard_normal((3000, n, n))
    cells = (step_window(1.5, 0.05, n) + noise).reshape(3000, -1)
    height, error = steps_of(cells, 0, np.zeros(3000, int))
    assert height.mean() == pytest.approx(1.5, abs=0.02)
    assert 1.0 <= np.sqrt((error**2).mean()) / height.std() <= 1.2


def test_grain_that_hangs_together_makes_the_error_larger():
    # The same scatter in blocks of a quarter window leaves far fewer free numbers.
    n = SIZES[0][1]
    g = np.random.default_rng(6)
    loose = 0.4 * g.standard_normal((500, n, n))
    blocks = np.kron(0.4 * g.standard_normal((500, 4, 4)), np.ones((n // 4, n // 4)))
    k = np.zeros(500, int)
    one = steps_of(loose.reshape(500, -1), 0, k)[1].mean()
    other = steps_of(blocks.reshape(500, -1), 0, k)[1].mean()
    assert other / one == pytest.approx(n // 4, rel=0.25)


def test_a_border_between_the_two_limits_is_not_decided_and_is_left_out_of_the_value():
    # The test picture's step is 2, so half is 1. A reference step of 0.9 without grain is lacking;
    # with grain that puts 1.5 standard errors past 0.1 it is not decided.
    base = 100 + 0.9 * (np.arange(400) // 60) * np.ones((96, 1))
    assert arrays(stairs(), base)[1].lacks_it.all()
    noisy = base + 0.8 * np.random.default_rng(3).standard_normal(base.shape)
    found, added = arrays(stairs(), noisy)
    open_ = added.undecided
    assert open_.any() and not (open_ & (added.has_it | added.lacks_it)).any()
    assert (added.has_it | added.lacks_it | open_).all()
    result = banding_added_reading(added, found, (), np.ones((96, 400), bool))
    assert result.details["borders_not_decided"] == int(open_.sum())
    assert result.details["borders_the_reference_lacks"] == int(added.lacks_it.sum())
    listed_ = banding_added_block(added)
    assert listed_["borders_not_decided"] == int(open_.sum())
    flags = [entry["reference_has_it"] for entry in listed_["borders"]]
    assert flags.count(None) == int(open_.sum()) and flags.count(True) == int(added.has_it.sum())


def test_the_check_fails_when_over_1_percent_lies_only_beside_borders_not_decided():
    found, added = arrays(stairs(), stairs())
    valid = np.ones((96, 400), bool)
    near_60 = found.marked.left + found.marked.size / 2 < 90

    def check_of(undecided):
        half = replace(added, has_it=added.has_it & ~undecided)
        result = banding_added_reading(half, found, (), valid)
        return next(c for c in result.checks if c.name == "reference_shows_its_steps")

    # The border at 60 has 32 of the 400 columns beside it.
    all_of_them = check_of(near_60)
    assert not all_of_them.passed and all_of_them.value == pytest.approx(32 / 400, abs=0.02)
    # One of its windows alone lies beside others that are decided, so it hides nothing.
    one = np.zeros(len(found.marked), bool)
    one[np.flatnonzero(near_60)[1]] = True
    assert check_of(one).value <= 0.01 and check_of(one).passed


def test_no_shift_gives_no_value_and_the_reason():
    result = banding_added_reading(None, None, (), None, "no shift")
    assert result.value is None and result.details["reason"] == "no shift"


def test_no_border_inside_the_compared_area_gives_no_value_and_the_reason():
    found = analyze_banding(picture(stairs()))
    tiny = np.zeros((20, 20))
    added = banding_added(found, tiny, np.ones((20, 20), bool), np.zeros((20, 20), bool), 1.0, 0, 0)
    assert added.tested.sum() == 0
    result = banding_added_reading(added, found, (), np.ones((96, 400), bool))
    assert result.value is None and "inside the compared area" in result.details["reason"]


def test_the_block_says_for_each_border_whether_the_reference_has_it():
    found, added = arrays(stairs(), 100 + np.zeros((96, 400)))
    block = banding_added_block(added)
    assert block["borders_marked"] == len(found.marked) and block["borders_the_reference_has"] == 0
    assert all(entry["reference_has_it"] is False for entry in block["borders"])
    cut = stairs()[:, 100:]
    partly = banding_added(
        found, cut / 255.0, np.ones(cut.shape, bool), np.zeros(cut.shape, bool), 1.0, 0, 100
    )
    flags = {entry["reference_has_it"] for entry in banding_added_block(partly)["borders"]}
    assert flags == {True, None}


def test_the_block_lists_at_most_1000_borders():
    found = analyze_banding(picture(stairs(columns=4000, rows=96, spacing=60)))
    assert len(found.marked) > MAX_LISTED
    _, added = arrays(
        stairs(columns=4000, rows=96, spacing=60), stairs(columns=4000, rows=96, spacing=60)
    )
    assert len(banding_added_block(added)["borders"]) == 1000


# ---------- a whole comparison ----------


def smooth_scene(rows=128, columns=256, seed=7):
    """A ramp of about 0.12 level per pixel with grain of 0.7 level, as floats, and its grain."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:columns]
    return 60 + 0.12 * xx + 0.05 * yy, 0.7 * g.standard_normal((rows, columns))


def eight(a):
    return from_array(np.clip(np.rint(a), 0, 255).astype(np.uint8), transfer="srgb")


def test_a_quantised_copy_of_a_smooth_picture_has_borders_the_reference_lacks():
    ramp, grain = smooth_scene()
    test, reference = eight(2 * np.rint(ramp / 2) + grain), eight(ramp + grain)
    both = compare_all(test, reference, aligned=True)
    found = both.difference_map.banding_added
    assert found is not None and len(found.marked) > 0
    # the reference is a ramp with the same grain: its step in a window is 0, within the grain
    assert found.in_reference == 0 and found.tested.all()
    reading = next(r for r in both.results if r.name == BANDING_ADDED_NAME)
    assert reading.value == pytest.approx(
        next(r for r in analyze_all(test).results if r.name == "banding").value, abs=0.01
    )
    assert reading.value > 0.5
    block = map_block(both.difference_map, both.pair)[BANDING_ADDED_NAME]
    lacking = block["borders_the_reference_lacks"]
    assert lacking + block["borders_not_decided"] == len(found.marked)
    assert lacking > 0.95 * len(found.marked)


def test_a_test_picture_that_kept_the_references_bands_has_none_added():
    ramp, grain = smooth_scene()
    picture_ = eight(2 * np.rint(ramp / 2) + grain)
    both = compare_all(picture_, picture_, aligned=True)
    reading = next(r for r in both.results if r.name == BANDING_ADDED_NAME)
    assert reading.value == 0.0
    assert reading.details["borders_the_reference_has"] == reading.details["borders_tested"] > 0


def test_a_comparison_whose_shift_is_not_read_gives_no_value_and_the_reason():
    # Two unrelated noise pictures have no structure to measure a shift from
    g = np.random.default_rng(9)
    a = from_array(
        np.clip(np.rint(128 + 8 * g.standard_normal((64, 64))), 0, 255).astype(np.uint8),
        transfer="srgb",
    )
    b = from_array(
        np.clip(np.rint(128 + 8 * g.standard_normal((64, 64))), 0, 255).astype(np.uint8),
        transfer="srgb",
    )
    both = compare_all(a, b)
    reading = next(r for r in both.results if r.name == BANDING_ADDED_NAME)
    assert reading.value is None and reading.details["reason"]


def test_the_comparison_uses_the_borders_given_and_does_not_search_again(monkeypatch):
    ramp, grain = smooth_scene()
    test, reference = eight(2 * np.rint(ramp / 2) + grain), eight(ramp + grain)
    alone = analyze_banding(test)
    import noise_analyzer.compare as compare_module

    def refuse(*_):
        raise AssertionError("searched again")

    monkeypatch.setattr(compare_module, "analyze_banding", refuse)
    both = compare_all(test, reference, aligned=True, bands=alone)
    assert both.difference_map.banding_added.found is alone


def test_the_sizes_and_check_size_are_the_ones_the_module_text_names():
    assert SIZES == ((2, 8), (2, 16), (4, 16))
    assert [q * n for q, n in SIZES] == [16, 32, 64]
    assert SIZES[1][0] * SIZES[1][1] == CHECK_PIXELS == 32
    assert cells_with(np.zeros((4, 4), bool), 2).shape == (2, 2)


def test_the_command_prints_the_banding_line_and_the_line_of_the_reference(tmp_path, capsys):
    ramp, grain = smooth_scene()
    banded = tmp_path / "banded.png"
    Image.fromarray(np.clip(np.rint(2 * np.rint(ramp / 2) + grain), 0, 255).astype(np.uint8)).save(
        banded
    )
    assert main([str(banded), "--aligned", "--reference", str(banded)]) == 0
    lines = capsys.readouterr().out.splitlines()
    alone = next(line for line in lines if line.startswith("banding: "))
    # a staircase of 2 levels is read a little under (the grain and the windows off its middle)
    assert re.search(
        r"banding: \d+% of the picture lies beside a step between flat bands "
        r"\(typical step 1\.[5-9] levels\)",
        alone,
    )
    added = next(line for line in lines if line.startswith("banding the reference does not have"))
    assert added.startswith("banding the reference does not have: 0% of the picture lies beside")
    assert main([str(banded)]) == 0
    out = capsys.readouterr().out
    assert "banding: " in out and "banding the reference does not have" not in out


def test_the_gain_of_the_comparison_scales_the_reference_before_its_steps_are_read():
    # The reference is the test picture's bands at half the height about the same mean, so the
    # gain is 2 (y = g x): the steps of g x are the test picture's own
    ramp, grain = smooth_scene()
    test = np.clip(np.rint(2 * np.rint(ramp / 2) + grain), 0, 255)
    half = np.clip(np.rint(0.5 * test + 40), 0, 255)
    both = compare_all(eight(test), eight(half), aligned=True)
    added = both.difference_map.banding_added
    gain = next(r for r in both.results if r.name == "gain").value
    assert gain == pytest.approx(2.0, abs=0.1) and added.gain == gain
    assert added.in_reference > 0.9 * len(added.marked)
