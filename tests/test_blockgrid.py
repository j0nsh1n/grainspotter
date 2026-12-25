"""The block grid of one picture: planted tile offsets with a known strength, JPEG by Pillow,
crops, enlargements, holes, false grids on pictures with no tiles, small and odd pictures."""

import io
import json
import math
import time
from statistics import NormalDist

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import blockgrid as grid_module
from noise_analyzer import from_array
from noise_analyzer.blockgrid import (
    JPEG_TILE,
    analyze_grid,
    find_grid,
    grid_block,
    grid_reading,
)
from noise_analyzer.cli import grid_line, main
from noise_analyzer.pairs import analyze_pairs
from noise_analyzer.readings import READINGS


def working(pixels):
    return from_array(pixels, transfer="linear", white=255.0)


def found(luma, invalid=None, white=255.0):
    invalid = np.zeros(luma.shape, bool) if invalid is None else invalid
    return find_grid(np.asarray(luma, float), invalid, white)


def tiles(shape, period, sigma, tau, seed, left=0, top=0):
    """Noise of sd sigma on a level, plus an offset of sd tau per tile of period x period whose
    first tile starts `left` columns and `top` rows before the picture (a crop)."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    ty = (np.arange(rows) + top) // period
    tx = (np.arange(cols) + left) // period
    offsets = tau * rng.standard_normal((ty.max() + 1, tx.max() + 1))
    return 128.0 + offsets[np.ix_(ty, tx)] + sigma * rng.standard_normal(shape)


def planted_strength(sigma, tau):
    """Mean jump across a tile border over mean jump inside, less 1, for normal noise."""
    return math.sqrt((sigma**2 + tau**2) / sigma**2) - 1


def scene(seed, shape=(512, 640), sigma=3.0):
    """A picture with real edges and no periodicity of its own, plus noise."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    yy, xx = np.mgrid[:rows, :cols]
    base = 100.0 + 50 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
    for _ in range(25):
        x0, y0 = int(rng.integers(0, cols - 40)), int(rng.integers(0, rows - 40))
        w, h = int(rng.integers(20, 200)), int(rng.integers(20, 200))
        base[y0 : y0 + h, x0 : x0 + w] += rng.uniform(-40, 40)
    return np.clip(np.rint(base + sigma * rng.standard_normal(shape)), 0, 255)


def jpeg(luma, quality):
    buffer = io.BytesIO()
    Image.fromarray(luma.astype(np.uint8)).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"), float)


def test_a_planted_tile_offset_gives_its_period_and_a_strength_within_its_scatter():
    sigma, tau = 2.0, 2.0
    g = found(tiles((384, 512), 8, sigma, tau, 1))
    assert g.period == 8 and g.direction == "both"
    assert (g.cut_left, g.cut_top) == (0, 0)
    want = planted_strength(sigma, tau)
    assert abs(g.strength - want) < 3 * g.spread + 0.02
    assert 0 < g.spread < 0.1


@pytest.mark.parametrize("period", [3, 5, 6, 8, 12, 16, 24])
def test_the_period_is_the_planted_one_and_never_a_multiple_or_a_part_of_it(period):
    g = found(tiles((384, 512), period, 2.0, 2.0, period))
    assert g.period == period and g.direction == "both"
    assert (g.cut_left, g.cut_top) == (0, 0)


@pytest.mark.parametrize("left,top", [(3, 5), (1, 0), (0, 7), (6, 2)])
def test_tiles_that_started_before_the_picture_give_the_columns_and_rows_cut_off(left, top):
    g = found(tiles((384, 512), 8, 2.0, 2.0, 7, left=left, top=top))
    assert g.period == 8 and (g.cut_left, g.cut_top) == (left, top)


def test_a_grid_in_one_direction_only_is_named_by_it_and_the_other_is_not_claimed():
    luma = tiles((384, 512), 8, 2.0, 2.0, 8)
    # every tile offset taken along the rows only: a picture of horizontal bands of 8 rows
    rng = np.random.default_rng(9)
    bands = 2.0 * rng.standard_normal(384 // 8 + 1)[np.arange(384) // 8]
    luma = 128.0 + bands[:, None] + 2.0 * rng.standard_normal((384, 512))
    g = found(luma)
    assert g.direction == "rows" and g.period == 8 and g.cut_top == 0 and g.cut_left is None


def test_noise_alone_gives_no_grid_and_a_strength_of_zero():
    g = found(128 + 5 * np.random.default_rng(10).standard_normal((300, 400)))
    assert g.period is None and g.strength == 0.0 and g.direction is None


def count_false(make, count):
    return sum(found(make(i)).period is not None for i in range(count))


def test_white_noise_gives_false_grids_at_no_more_than_about_the_planned_rate():
    count = 400
    bad = count_false(
        lambda i: np.rint(128 + 10 * np.random.default_rng(1000 + i).standard_normal((96, 96))),
        count,
    )
    # 1% planned: 4 expected, and 12 would be a 3 scatter excess
    assert bad <= 12


def test_pictures_with_real_edges_and_no_tiles_give_false_grids_at_about_the_planned_rate():
    count = 80
    bad = count_false(lambda i: scene(2000 + i, (256, 320)), count)
    assert bad <= 5


def test_a_jpeg_gives_period_8_and_no_cut_at_every_quality_and_stronger_when_coarser():
    luma = scene(3)
    assert found(luma).period is None
    strengths = []
    for quality in (30, 60, 90):
        g = found(jpeg(luma, quality))
        assert g.period == JPEG_TILE and g.direction == "both"
        assert (g.cut_left, g.cut_top) == (0, 0)
        assert g.strength > 0.1
        strengths.append(g.strength)
    assert strengths[0] > strengths[1] > strengths[2]


@pytest.mark.parametrize("quality", [30, 60, 90])
def test_a_jpeg_cropped_by_3_columns_and_5_rows_after_saving_names_those_cuts(quality):
    j = jpeg(scene(4), quality)
    g = found(j[5:, 3:])
    assert g.period == 8 and (g.cut_left, g.cut_top) == (3, 5)


def test_a_picture_cropped_before_saving_has_its_grid_at_the_start_again():
    g = found(jpeg(scene(5)[5:, 3:].copy(), 60))
    assert g.period == 8 and (g.cut_left, g.cut_top) == (0, 0)


def test_a_jpeg_enlarged_by_one_and_a_half_gives_period_12_at_quality_30():
    im = Image.fromarray(jpeg(scene(6), 30).astype(np.uint8))
    big = np.asarray(im.resize((960, 768), Image.Resampling.BILINEAR), float)
    g = found(big)
    assert g.period == 12 and g.direction == "both"


def test_a_picture_enlarged_by_two_with_nearest_pixels_shows_the_enlargements_own_period_of_2():
    small = tiles((192, 256), 8, 2.0, 2.0, 11)
    big = np.kron(small, np.ones((2, 2)))
    g = found(big)
    # every other border has no jump at all, so the enlargement's grid is by far the tallest
    assert g.period == 2 and g.strength > 10


def test_a_grid_is_found_with_a_fifth_of_the_pixels_missing():
    luma = tiles((384, 512), 8, 2.0, 2.0, 12)
    invalid = np.random.default_rng(13).random(luma.shape) < 0.2
    g = found(luma, invalid)
    assert g.period == 8 and (g.cut_left, g.cut_top) == (0, 0)


def test_a_planted_grid_is_not_found_in_pixels_that_are_all_marked_missing():
    luma = tiles((128, 128), 8, 2.0, 2.0, 14)
    g = found(luma, np.ones(luma.shape, bool))
    assert g.period is None


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 40), (40, 1), (7, 300), (33, 31), (8, 8), (16, 17), (2, 2000)]
)
def test_small_and_odd_pictures_do_not_raise_and_give_no_value_or_a_checked_one(shape):
    pixels = np.random.default_rng(15).integers(0, 255, shape).astype(float)
    image = working(pixels)
    reading = grid_reading(analyze_grid(image), image)
    if reading.value is None:
        assert any(not c.passed for c in reading.checks)
    block = grid_block(analyze_grid(image), image)
    json.dumps(block)


@pytest.mark.parametrize("make", ["flat", "white", "black", "nan"])
def test_pictures_with_nothing_to_compare_have_no_value_and_a_failed_check(make):
    shape = (64, 64)
    pixels = {
        "flat": np.full(shape, 90.0),
        "white": np.full(shape, 255.0),
        "black": np.zeros(shape),
        "nan": np.full(shape, np.nan),
    }[make]
    image = working(pixels)
    reading = grid_reading(analyze_grid(image), image)
    assert reading.value is None
    assert any(not c.passed for c in reading.checks)


def test_a_picture_of_all_edges_has_no_jumps_left_to_compare_and_says_so():
    rng = np.random.default_rng(16)
    pixels = 200.0 * rng.integers(0, 2, (96, 96))
    image = working(pixels)
    reading = grid_reading(analyze_grid(image), image)
    assert reading.value is None
    failed = {c.name for c in reading.checks if not c.passed}
    assert {"few_jumps_left_out", "jumps_are_above_the_floor"} <= failed


def test_a_picture_with_most_jumps_cut_as_edges_keeps_its_value_and_fails_the_share_check():
    rng = np.random.default_rng(17)
    pixels = 128 + 2 * rng.standard_normal((200, 200))
    pixels += 100.0 * (rng.random((200, 200)) < 0.5) * rng.choice([-1, 1], (200, 200))
    image = working(np.clip(pixels, 0, 255))
    reading = grid_reading(analyze_grid(image), image)
    check = next(c for c in reading.checks if c.name == "few_jumps_left_out")
    assert not check.passed and check.value is not None and check.value > 0.5


def test_a_reading_with_a_grid_has_its_strength_and_spread_and_passing_checks():
    image = working(tiles((384, 512), 8, 2.0, 2.0, 18))
    reading = grid_reading(analyze_grid(image), image)
    assert reading.name == "block_grid" and reading.unit == "ratio"
    assert reading.value == pytest.approx(planted_strength(2.0, 2.0), abs=0.1)
    assert reading.spread is not None and 0 < reading.spread < 0.1
    assert reading.checks_passed
    assert reading.details["period"] == 8
    assert reading.details["cut_from_the_left"] == 0
    assert reading.version == READINGS["block_grid"].version == 1
    assert reading.use == "judge"


def test_a_reading_with_no_grid_is_zero_and_passes():
    image = working(128 + 5 * np.random.default_rng(19).standard_normal((200, 300)))
    reading = grid_reading(analyze_grid(image), image)
    assert reading.value == 0.0 and reading.checks_passed
    assert reading.details["period"] is None


def test_the_block_says_found_period_cuts_and_both_searches_and_dumps_as_json():
    image = working(tiles((384, 512), 8, 2.0, 2.0, 20, left=2, top=1))
    block = grid_block(analyze_grid(image), image)
    assert block["found"] and block["period"] == 8 and block["jpeg_tile_size"]
    assert (block["cut_from_the_left"], block["cut_from_the_top"]) == (2, 1)
    assert block["columns"]["significant"] and block["rows"]["significant"]
    assert len(block["columns"]["group_mean_jumps"]) == 8
    json.dumps(block)
    none = grid_block(
        analyze_grid(working(128 + 5 * np.random.default_rng(21).standard_normal((100, 100)))),
        image,
    )
    assert not none["found"] and not none["jpeg_tile_size"]


def test_a_grid_that_is_not_of_8_is_not_called_a_jpeg_tile():
    image = working(tiles((384, 512), 12, 2.0, 2.0, 22))
    block = grid_block(analyze_grid(image), image)
    assert block["found"] and block["period"] == 12 and not block["jpeg_tile_size"]


def test_when_the_two_directions_find_different_periods_the_note_says_so():
    rng = np.random.default_rng(23)
    rows, cols = 384, 512
    luma = (
        128.0
        + 2.0 * rng.standard_normal(rows // 8 + 1)[np.arange(rows) // 8][:, None]
        + 2.0 * rng.standard_normal(cols // 12 + 1)[np.arange(cols) // 12][None, :]
        + 2.0 * rng.standard_normal((rows, cols))
    )
    g = found(luma)
    assert g.note and "instead" in g.note


def test_a_4k_picture_takes_about_a_second_or_less():
    luma = np.random.default_rng(24).integers(0, 255, (2160, 3840)).astype(float)
    invalid = np.zeros(luma.shape, bool)
    start = time.perf_counter()
    g = find_grid(luma, invalid, 255.0)
    took = time.perf_counter() - start
    assert g.period is None
    assert took < 2.0


def test_the_command_prints_one_line_for_the_grid_and_writes_the_block(tmp_path, capsys):
    luma = jpeg(scene(25), 60)
    src = tmp_path / "t.png"
    Image.fromarray(luma.astype(np.uint8)).save(src)
    out = tmp_path / "r.json"
    assert main([str(src), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    lines = [ln for ln in text.splitlines() if ln.startswith("block grid:")]
    assert len(lines) == 1 and "period 8" in lines[0]
    assert "0 columns cut from the left and 0 rows from the top" in lines[0]
    report = json.loads(out.read_text())
    assert report["block_grid"]["period"] == 8
    assert report["results"][-1]["name"] == "block_grid"


def test_the_line_says_none_found_and_says_why_when_nothing_could_be_tested():
    noisy = working(128 + 5 * np.random.default_rng(26).standard_normal((200, 200)))
    grid = analyze_grid(noisy)
    line = grid_line(grid, grid_reading(grid, noisy))
    assert line.startswith("block grid: none found")
    flat = working(np.full((64, 64), 90.0))
    grid = analyze_grid(flat)
    line = grid_line(grid, grid_reading(grid, flat))
    assert "not measured" in line


def test_the_constants_that_set_the_bar_and_the_cut_off_are_stated():
    assert grid_module.FALSE_RATE == 0.01
    assert grid_module.JUMP_LEVELS == 30.0
    assert grid_module.MAX_PERIOD == 32 and grid_module.MIN_PERIOD == 2


def test_the_pairs_report_carries_the_grid_block_with_and_without_a_reference():
    luma = jpeg(scene(27), 60)
    plain = from_array(luma, transfer="linear", white=255.0)
    (alone,) = list(analyze_pairs([(plain, None)]))
    (paired,) = list(analyze_pairs([(plain, working(scene(27)))]))
    for entry in (alone, paired):
        block = entry.report["block_grid"]
        assert block["found"] and block["period"] == 8
        assert entry.report["results"][-1]["name"] == "block_grid"


def test_the_line_names_the_rows_alone_when_only_the_rows_have_a_grid():
    rng = np.random.default_rng(28)
    bands = 2.0 * rng.standard_normal(384 // 8 + 1)[np.arange(384) // 8]
    image = working(128.0 + bands[:, None] + 2.0 * rng.standard_normal((384, 512)))
    grid = analyze_grid(image)
    line = grid_line(grid, grid_reading(grid, image))
    assert "period 8 (the size of a JPEG tile) in the rows only" in line
    assert "0 rows from the top" in line and "columns cut" not in line


def test_the_line_for_a_period_that_is_not_8_does_not_call_it_a_jpeg_tile():
    image = working(tiles((384, 512), 12, 2.0, 2.0, 29))
    grid = analyze_grid(image)
    line = grid_line(grid, grid_reading(grid, image))
    assert "period 12 in both" in line and "JPEG" not in line


def test_a_period_needs_eight_borders_in_every_group_so_a_64_wide_picture_stops_at_period_7():
    g = found(tiles((64, 64), 8, 2.0, 2.0, 30))
    # 63 borders: periods 2 to 7 can have 8 borders in each of their groups, 8 cannot
    assert g.columns.periods == 6 and g.rows.periods == 6
    assert g.period is None or g.period < 8


def test_the_bar_is_the_normal_point_that_spreads_the_false_rate_over_every_period_and_offset():
    g = found(tiles((100, 100), 8, 2.0, 2.0, 31))
    periods = range(2, 100 // 8 + 1)
    tried = sum(periods)
    want = NormalDist().inv_cdf(1 - 0.01 / (2 * tried)) + 0.3
    assert g.columns.tried == tried and g.columns.bar == pytest.approx(want, rel=1e-12)


def test_the_spread_of_a_groups_mean_rank_is_that_of_a_draw_without_replacement():
    rng = np.random.default_rng(32)
    borders, n = 200, 50
    ranks = np.arange(1, borders + 1, dtype=float)
    means = np.array([rng.choice(ranks, n, replace=False).mean() for _ in range(20000)])
    got = grid_module._spread_of_mean_rank(float(np.var(ranks)), n, borders)
    assert got == pytest.approx(float(np.var(means)), rel=0.05)


def test_the_median_of_a_few_values_scatters_by_pi_over_two_m_of_one_value():
    rng = np.random.default_rng(33)
    m = 15
    medians = np.median(rng.standard_normal((40000, m)), axis=1)
    assert grid_module._median_variance(m) == pytest.approx(float(np.var(medians)), rel=0.1)
    assert grid_module._median_variance(1) == 1.0
