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
from noise_analyzer.dctcomb import BAR, CombGrid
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
    assert abs(g.strength - want) <= 3 * g.spread
    assert g.spread > 0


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


def planned_most(count):
    """The most false grids that `count` pictures may show: the planned rate times the count and
    3 scatters of a count with that mean."""
    return grid_module.FALSE_RATE * count + 3 * math.sqrt(grid_module.FALSE_RATE * count)


def test_white_noise_gives_false_grids_at_no_more_than_about_the_planned_rate():
    count = 400
    bad = count_false(
        lambda i: np.rint(128 + 10 * np.random.default_rng(1000 + i).standard_normal((96, 96))),
        count,
    )
    assert bad <= planned_most(count)


def test_pictures_with_real_edges_and_no_tiles_give_false_grids_at_about_the_planned_rate():
    count = 80
    bad = count_false(lambda i: scene(2000 + i, (256, 320)), count)
    assert bad <= planned_most(count)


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
    # the enlarged picture's own tiles start at its left and top edge, and the bilinear
    # enlargement smears each border over 2 pixels: the strength is real but weaker than at 8
    assert (g.cut_left, g.cut_top) == (0, 0) and 1.0 < g.strength < 4.0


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
    "shape, has_value",
    [
        ((1, 1), False),
        ((1, 40), False),
        ((40, 1), False),
        ((7, 300), True),
        ((33, 31), True),
        ((8, 8), False),
        ((16, 17), False),
        ((2, 2000), True),
    ],
)
def test_small_and_odd_pictures_do_not_raise_and_say_what_was_not_tested(shape, has_value):
    # Random pixels have jumps of 85 levels on the average, so most are left out as edges and the
    # check on the share left out fails everywhere. A direction with too few borders, or with no
    # group of 8 borders with a jump kept, is not tested: a picture with none tested has no value.
    pixels = np.random.default_rng(15).integers(0, 255, shape).astype(float)
    image = working(pixels)
    reading = grid_reading(analyze_grid(image), image)
    assert (reading.value is not None) == has_value
    assert any(not c.passed for c in reading.checks)
    if not has_value:
        assert not next(c for c in reading.checks if c.name == "borders_enough_for_a_period").passed
    json.dumps(grid_block(analyze_grid(image), image))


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
    assert reading.version == READINGS["block_grid"].version == 4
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
    quiet_image = working(128 + 5 * np.random.default_rng(21).standard_normal((100, 100)))
    none = grid_block(analyze_grid(quiet_image), quiet_image)
    assert not none["found"] and not none["jpeg_tile_size"] and none["measured"]
    assert none["jpeg_tile_size_was_tried"] and none["periods_tried"] == "periods 2 to 12"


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
    assert g.note and "beside it" in g.note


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
    assert "the grid starts at column 0 and row 0" in lines[0]
    assert "a cut of 0 columns from the left and 0 rows from the top" in lines[0]
    assert "or that and a multiple of 8" in lines[0]
    report = json.loads(out.read_text())
    assert report["block_grid"]["period"] == 8
    assert "block_grid" in [r["name"] for r in report["results"]]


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
        assert "block_grid" in [r["name"] for r in entry.report["results"]]


def test_the_line_names_the_rows_alone_when_only_the_rows_have_a_grid():
    rng = np.random.default_rng(28)
    bands = 2.0 * rng.standard_normal(384 // 8 + 1)[np.arange(384) // 8]
    image = working(128.0 + bands[:, None] + 2.0 * rng.standard_normal((384, 512)))
    grid = analyze_grid(image)
    line = grid_line(grid, grid_reading(grid, image))
    assert "period 8 (the size of a JPEG tile) in the rows only" in line
    assert "a cut of 0 rows from the top" in line and "columns" not in line.split("starts")[1]


def test_the_line_for_a_period_that_is_not_8_does_not_call_it_a_jpeg_tile():
    image = working(tiles((384, 512), 12, 2.0, 2.0, 29))
    grid = analyze_grid(image)
    line = grid_line(grid, grid_reading(grid, image))
    assert "period 12 in both" in line and "the size of a JPEG tile" not in line
    assert "the enlargement itself" in line and "cut" not in line
    assert "the grid starts at column 0 and row 0" in line


def test_a_period_needs_eight_borders_in_every_group_so_a_64_wide_picture_stops_at_period_7():
    # 63 borders: periods 2 to 7 can have 8 borders in each of their groups, 8 cannot
    for seed in range(30, 50):
        g = found(tiles((64, 64), 8, 2.0, 2.0, seed))
        assert g.columns.periods == 6 and g.rows.periods == 6
        assert g.period in (None, 2, 3, 4, 5, 6, 7) and not g.tile_tried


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


# --- flat tile insides, a divisor against a multiple, the other direction, the words ----------


def measured_all_ways(luma):
    image = working(luma)
    grid = analyze_grid(image)
    reading = grid_reading(grid, image)
    return grid, reading, grid_block(grid, image), grid_line(grid, reading)


def test_a_ramp_saved_as_jpeg_has_flat_tile_insides_and_is_measured_with_a_lower_bound():
    ramp = np.tile(np.linspace(0, 255, 512), (384, 1))
    grid, reading, block, line = measured_all_ways(jpeg(ramp, 25))
    assert grid.period == 8 and grid.lower_bound and not grid.quiet
    assert reading.value == grid.strength and reading.value is not None
    assert reading.details["strength_is_a_lower_bound"] is True
    assert block["found"] and block["measured"] and block["strength_is_a_lower_bound"] is True
    assert "strength at least" in line and "not measured" not in line
    assert any(
        c.name == "jumps_are_above_the_floor" and "lower bound" in c.note for c in reading.checks
    )


@pytest.mark.parametrize("factor", [2, 3])
def test_pixels_doubled_or_tripled_have_flat_insides_and_a_grid_of_the_enlargement(factor):
    small = tiles((192, 256), 8, 2.0, 2.0, 11)
    grid, reading, block, line = measured_all_ways(np.kron(small, np.ones((factor, factor))))
    assert grid.period == factor and grid.direction == "both" and grid.lower_bound
    assert reading.value is not None and block["measured"] and block["found"]
    assert "strength at least" in line and "the enlargement itself" in line
    assert "not measured" not in line


def test_a_picture_whose_every_group_is_under_the_floor_is_quiet_in_all_three_places():
    # 0.004 of a level a pixel: under the floor of 0.01 level whatever the groups' order
    grid, reading, block, line = measured_all_ways(np.tile(np.linspace(100, 102, 512), (384, 1)))
    assert grid.quiet and reading.value is None and not block["measured"]
    assert line.startswith("block grid: not measured")
    assert "too small to say anything about a grid" in line


def test_a_noise_free_ramp_gives_no_grid_and_not_a_strength_of_a_millionth():
    ramp = np.tile(np.linspace(0, 200, 512), (384, 1))
    grid, reading, block, line = measured_all_ways(ramp)
    assert grid.period is None and reading.value == 0.0 and not block["found"]
    assert not grid.columns.significant and not grid.rows.significant
    # the borders at every 8th column jump a little more, but by less than the floor
    nudged = ramp + 0.003 * (np.arange(512) // 8)[None, :]
    assert found(nudged).period is None
    stepped = ramp + 0.5 * (np.arange(512) // 8 % 2)[None, :]
    assert found(stepped).period == 16  # a grid that is over the floor is still found


@pytest.mark.parametrize("seed", [100, 116, 123])
def test_a_weak_grid_of_8_is_not_reported_as_its_divisor_when_8_stood_over_the_bar(seed):
    # a divisor (4) stands out of a period-8 grid too, and 8 as a repeat of it lost to it; 8
    # passed the bar here with a higher z than 4
    g = found(tiles((384, 512), 8, 2.0, 0.45, seed))
    assert g.columns.period == 8 and g.columns.significant
    stats = {s.period: s for s in g.columns.per_period}
    assert stats[8].z > stats[4].z


def test_a_true_grid_of_4_is_still_not_reported_as_its_multiple_8():
    for seed in range(5):
        g = found(tiles((384, 512), 4, 2.0, 2.0, seed))
        assert g.period == 4


def test_the_strength_scatter_is_that_of_the_readings_with_the_grid_itself_out_of_it():
    for tau in (0.6, 2.0):
        values, printed = [], []
        for seed in range(60):
            g = found(tiles((384, 512), 8, 2.0, tau, 500 + seed))
            if g.refused:
                # a weak grid whose 8 one direction refused for a repeat (a false refusal) is
                # lost without the comb, with the refusal said
                continue
            assert g.period == 8
            values.append(g.strength)
            printed.append(g.spread)
        # the scatter of a scatter over 60 readings is 9%, and the delta method with the median
        # of 7 groups taken as pi / 14 of a group's variance is about 20% short
        assert 0.6 < np.mean(printed) / np.std(values) < 1.4


def test_when_one_direction_has_a_grid_the_other_is_asked_for_the_same_period_alone():
    for seed in (11, 12):
        j = jpeg(scene(seed, (256, 320)), 50)[5:, 3:]
        g = found(j)
        assert g.direction == "both" and (g.cut_left, g.cut_top) == (3, 5)
        assert g.rows.from_the_other and not g.columns.from_the_other
        # alone the rows are under the bar for every period and offset
        assert g.rows.z < NormalDist().inv_cdf(1 - 0.01 / (2 * g.rows.tried)) + 0.3
        assert g.rows.bar == pytest.approx(NormalDist().inv_cdf(1 - 0.01 / 16))


def test_the_other_direction_needs_the_bar_for_its_offsets_and_a_gap_over_the_floor():
    axis = found(128 + 5 * np.random.default_rng(31).standard_normal((300, 400))).rows
    floor = 0.01 / 255 * 255.0
    bar = NormalDist().inv_cdf(1 - 0.01 / 16)
    means = np.ones(8)

    def stat(z, gap):
        return grid_module.PeriodStat(8, 2, z, gap, 0.3, 0.05, 1.0, means)

    for z, gap, passes in (
        (bar + 0.05, 0.05, True),
        (bar - 0.05, 0.05, False),
        (9.0, 0.005, False),
    ):
        axis_with = grid_module.replace(axis, per_period=(stat(z, gap),))
        got = grid_module._in_the_other_direction(axis_with, 8, floor)
        assert got.significant is passes
        if passes:
            assert (got.period, got.offset, got.cut) == (8, 2, 5) and got.from_the_other
        else:
            assert got is axis_with
    # another period asked for: nothing at that period to look at
    assert grid_module._in_the_other_direction(axis_with, 5, floor) is axis_with


def test_the_line_says_where_the_grid_starts_and_a_cut_only_for_the_tile_of_a_jpeg():
    j = jpeg(scene(4), 60)[5:, 3:]
    grid, reading, block, line = measured_all_ways(j)
    assert "the grid starts at column 5 and row 3" in line
    assert (
        "a cut of 3 columns from the left and 5 rows from the top, or that and a multiple of 8"
        in line
    )
    assert (block["grid_starts_at_column"], block["grid_starts_at_row"]) == (5, 3)
    assert block["cut_is_known_only_modulo_the_period"] is True
    assert reading.details["grid_starts_at_column"] == 5
    enlarged = tiles((384, 512), 12, 2.0, 2.0, 41, left=4, top=1)
    grid, reading, block, line = measured_all_ways(enlarged)
    assert "the grid starts at column 8 and row 11" in line and "cut" not in line
    assert "the enlargement itself" in block["meaning"]


def test_the_line_names_the_periods_tried_and_says_when_8_was_not_among_them():
    noisy = 128 + 5 * np.random.default_rng(26).standard_normal((64, 64))
    grid, reading, block, line = measured_all_ways(noisy)
    assert "none found (periods 2 to 7 tried" in line
    assert "8, the size of a JPEG tile, was not among them" in line
    assert block["periods_tried"] == "periods 2 to 7" and not block["jpeg_tile_size_was_tried"]
    big = 128 + 5 * np.random.default_rng(27).standard_normal((300, 400))
    grid, reading, block, line = measured_all_ways(big)
    assert "none found (periods 2 to 32 tried" in line and "not among" not in line
    assert block["jpeg_tile_size_was_tried"]
    odd = 128 + 5 * np.random.default_rng(28).standard_normal((33, 31))
    assert found(odd).tried == "periods 2 to 3 in the columns and 2 to 4 in the rows"


def test_the_strength_scatter_has_the_tallest_groups_own_and_the_rests_own_parts():
    # tallest group: mean 2.0, scatter 0.1 of a border over 100 borders; the median of the 7
    # others (mean 1.0 each, scatter 0.5 of a border, 100 borders in a group) has pi / 14 of one
    # group's variance; strength = 2 - 1 so d(strength) = d(tall) / 1 and d(ref) * 2 / 1
    got = grid_module._strength_spread((0.1, 0.5), 2.0, 1.0, 100.0, 100.0, 7)
    var_tall = 0.1**2 / 100
    var_ref = (math.pi / 14) * 0.5**2 / 100
    assert got == pytest.approx(math.sqrt(var_tall + 4 * var_ref), rel=1e-12)


# --- a grid of 8 under another period ------------------------------------------------------------


def under_a_longer_period(
    seed, tau8=4.0, period=21, tau_period=10.0, sigma=3.0, shape=(512, 640), cuts8=(3, 5)
):
    """Noise of sd sigma, tile offsets of sd tau_period on `period` (cut 2 columns and 7 rows)
    and tile offsets of sd tau8 on tiles of 8 (cut by `cuts8`): the period wins over the 8."""
    longer = tiles(shape, period, 0.0, tau_period, seed * 7 + 1, 2, 7) - 128.0
    return longer + tiles(shape, 8, sigma, tau8, seed * 7 + 2, *cuts8)


def eight_in_each_direction(seed, tau_columns, tau_rows, sigma=3.0, shape=(512, 640)):
    """A period of 21 with a tile grid of 8 whose offsets differ by column tile (sd tau_columns)
    and by row tile (sd tau_rows), cut by 3 columns and 5 rows."""
    rows, cols = shape
    rng = np.random.default_rng(seed)
    longer = tiles(shape, 21, 0.0, 10.0, seed * 7 + 1, 2, 7) - 128.0
    tx = (np.arange(cols) + 3) // 8
    ty = (np.arange(rows) + 5) // 8
    by_column = tau_columns * rng.standard_normal(tx.max() + 1)
    by_row = tau_rows * rng.standard_normal(ty.max() + 1)
    noise = sigma * rng.standard_normal(shape)
    return 128.0 + longer + by_column[tx][None, :] + by_row[ty][:, None] + noise


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_grid_of_8_under_a_stronger_grid_of_21_is_found_with_its_planted_strength_and_cuts(seed):
    grid = found(under_a_longer_period(seed))
    # a jump across a border of a tile is the difference of two draws of sd sqrt(sigma^2 + tau^2)
    # and one inside a tile of sd sigma, so the mean jumps are in the ratio sqrt((9 + 16) / 9)
    planted = planted_strength(3.0, 4.0)
    assert (grid.period, grid.direction) == (JPEG_TILE, "both")
    assert (grid.cut_left, grid.cut_top) == (3, 5) and grid.eight_after_removal
    assert grid.strength == pytest.approx(planted, abs=4 * grid.spread)
    assert grid.other is not None and grid.other.period == 21 and grid.other.direction == "both"
    assert (grid.other.cut_left, grid.other.cut_top) == (2, 7) and grid.other.strength > 1.0
    assert grid.columns.period == grid.rows.period == JPEG_TILE


def test_without_the_8_the_same_picture_reads_21_and_has_no_jpeg_grid_or_other_period():
    grid = found(under_a_longer_period(0, tau8=0.0))
    assert grid.period == 21 and grid.other is None and not grid.eight_after_removal
    block = grid_block(grid, working(under_a_longer_period(0, tau8=0.0)))
    assert block["jpeg_grid"] is None and block["repetition"] is None
    assert block["jpeg_tile_size"] is False and block["reading_holds"] == "the only period found"


def test_the_block_gives_the_jpeg_grid_and_the_repetition_apart_and_the_reading_holds_the_8():
    grid, reading, block, line = measured_all_ways(under_a_longer_period(1))
    assert block["period"] == 8 and block["jpeg_tile_size"] is True
    assert reading.value == grid.strength and block["strength"] == grid.strength
    jpeg_grid = block["jpeg_grid"]
    assert jpeg_grid["period"] == 8 and jpeg_grid["direction"] == "both"
    assert (jpeg_grid["cut_from_the_left"], jpeg_grid["cut_from_the_top"]) == (3, 5)
    assert (
        jpeg_grid["strength"] == grid.strength and jpeg_grid["found_after_removing_another_period"]
    )
    repetition = block["repetition"]
    assert repetition["period"] == 21 and repetition["direction"] == "both"
    assert (repetition["cut_from_the_left"], repetition["cut_from_the_top"]) == (2, 7)
    assert repetition["grid_starts_at_column"] == 19 and repetition["grid_starts_at_row"] == 14
    assert "not a JPEG tile" in repetition["meaning"]
    assert block["reading_holds"].startswith("the grid of 8")
    assert reading.details["other_period"] == 21 and reading.details["other_direction"] == "both"
    assert reading.details["eight_found_after_removing_another_period"] == 1
    assert "holds the 8" in block["meaning"]


def test_the_line_says_a_repetition_lies_beside_the_8_and_is_not_a_jpeg_tile():
    grid, reading, block, line = measured_all_ways(under_a_longer_period(2))
    assert "period 8 (the size of a JPEG tile) in both" in line
    assert "a cut of 3 columns from the left and 5 rows from the top" in line
    assert "a repetition of period 21 lies beside it, in the columns and rows" in line
    assert "not a JPEG tile" in line and "found only after that period's borders" in line
    plain = measured_all_ways(under_a_longer_period(2, tau8=0.0))[3]
    assert "repetition" not in plain and "period 21 in both" in plain


def test_a_grid_of_8_that_stands_under_the_bar_for_its_offsets_is_not_read_under_the_21():
    # tau 0.3 is a strength of 0.005, under any bar for 8 offsets of 512 x 640 borders
    for seed in range(3):
        grid = found(under_a_longer_period(seed, tau8=0.3))
        assert grid.period == 21 and grid.other is None and not grid.eight_after_removal


def test_only_a_period_of_8_is_ever_called_a_jpeg_tile_when_a_grid_hides_under_another():
    # a 16 stands among the borders left (it lies on borders of 8) and is a grid of its own, so
    # it is not read as a tile of 8
    longer = tiles((512, 640), 21, 0.0, 10.0, 7, 2, 7) - 128.0
    luma = longer + tiles((512, 640), 16, 3.0, 4.0, 8, 1, 1)
    grid, reading, block, line = measured_all_ways(luma)
    assert grid.period != JPEG_TILE and block["jpeg_grid"] is None
    assert block["jpeg_tile_size"] is False and "the size of a JPEG tile" not in line


def test_a_lone_grid_of_21_on_many_pictures_gives_no_false_8():
    # FALSE_RATE of 0.01 per picture over every period and offset tried, so 0.0003 for the 8
    # alone: 40 pictures with a 21 and no 8 should give none
    for seed in range(40):
        grid = found(under_a_longer_period(seed, tau8=0.0, shape=(320, 384)))
        assert grid.period != JPEG_TILE and grid.other is None, seed


def test_the_other_direction_needs_only_the_bar_for_its_8_offsets_without_the_margin():
    # a strong 8 in the columns and a weak one in the rows, whose z lies between the bar with
    # BAR_MARGIN (a search of everything) and without it (the same period in the other direction)
    grid = found(eight_in_each_direction(1, 3.0, 0.6))
    assert grid.period == JPEG_TILE and grid.direction == "both"
    bar = NormalDist().inv_cdf(1 - grid_module.FALSE_RATE / (2 * JPEG_TILE))
    assert bar <= grid.rows.z < bar + grid_module.BAR_MARGIN
    assert grid.rows.from_the_other and not grid.columns.from_the_other
    assert (grid.cut_left, grid.cut_top) == (3, 5)


def test_the_weak_direction_alone_is_not_taken_for_a_grid_of_8_when_neither_has_one():
    # the same weak row grid with no grid of 8 in the columns stays under the bar with the margin
    grid = found(eight_in_each_direction(1, 0.0, 0.6))
    assert grid.period == 21 and grid.other is None
    assert grid.rows.period == 21 and not grid.rows.from_the_other


def test_a_grid_of_8_in_the_rows_only_under_a_21_is_found_in_the_rows_alone():
    # a weak 8 (z about 5 against 9 for the 21), so that it wins only because only 8 is a JPEG tile
    grid = found(eight_in_each_direction(0, 0.0, 1.0))
    assert (grid.period, grid.direction) == (JPEG_TILE, "rows")
    assert grid.cut_top == 5 and grid.cut_left is None
    assert grid.other is not None and grid.other.period == 21


def under_lines_of_21(seed, tau8=4.0, step=20.0, shape=(512, 640)):
    """Tiles of 8 (cut 3 columns and 5 rows) with a line one pixel wide every 21 pixels, which
    makes two borders of the 21 stand up, one on each side of the line."""
    luma = tiles(shape, 8, 3.0, tau8, seed * 7 + 2, 3, 5)
    luma[:, 2::21] += step
    luma[5::21, :] += step
    return luma


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_group_of_the_21_over_the_bar_is_taken_out_before_the_8_is_read(seed):
    grid = found(under_lines_of_21(seed))
    assert (grid.period, grid.direction) == (JPEG_TILE, "both")
    assert grid.strength == pytest.approx(planted_strength(3.0, 4.0), abs=4 * grid.spread)
    # a line in column c puts up the borders c - 1 and c, which are groups 1 and 2 of 21; the 639
    # column borders are 30 groups of 21 and 9 over, so groups 0 to 8 hold 31 each: 62 taken out;
    # the 511 row borders are 24 groups and 7 over, groups 0 to 6 hold 25: lines at row 5 (borders
    # 4 and 5) take out 50
    assert (grid.columns.taken_out, grid.rows.taken_out) == (62, 50)
    block = grid_block(grid, working(under_lines_of_21(seed)))
    assert block["columns"]["borders_taken_out_to_read_the_8"] == 62
    assert block["rows"]["borders_taken_out_to_read_the_8"] == 50


def test_the_period_kept_beside_the_8_is_the_strongest_of_those_shown():
    # the columns show a 21 (tile offsets of sd 5) and the rows a 27 (sd 10), each over a grid of
    # 8 of sd 4 and noise of sd 3: the 27 stands higher (z 7.1 against 6.9), in the rows alone
    rows, cols = 512, 640
    rng = np.random.default_rng(3)
    tx = (np.arange(cols) + 2) // 21
    ty = (np.arange(rows) + 7) // 27
    by_column = 5.0 * rng.standard_normal(tx.max() + 1)[tx][None, :]
    by_row = 10.0 * rng.standard_normal(ty.max() + 1)[ty][:, None]
    luma = by_column + by_row + tiles((rows, cols), 8, 3.0, 4.0, 4, 3, 5)
    grid = found(luma)
    assert (grid.period, grid.direction, grid.cut_left, grid.cut_top) == (JPEG_TILE, "both", 3, 5)
    assert grid.other is not None and grid.other.period == 27
    assert grid.other.direction == "rows" and grid.other.cut_top == 7
    assert grid.other.cut_left is None
    # the 21 of the columns is named too, after the 27, and nowhere is it lost
    assert [(o.period, o.direction) for o in grid.others] == [(27, "rows"), (21, "columns")]
    assert grid.others[1].cut_left == 2 and grid.others[1].cut_top is None
    assert "repetitions lie beside it: period 27 in the rows, period 21 in the columns" in grid.note
    block = grid_block(grid, working(luma))
    assert [r["period"] for r in block["repetitions"]] == [27, 21]
    assert block["repetition"]["period"] == 27
    assert block["reading_holds"] == "the grid of 8, the JPEG's, found beside other periods"
    result = grid_reading(grid, working(luma))
    assert result.details["other_periods"] == "27 in the rows; 21 in the columns"


@pytest.mark.parametrize("seed", [0, 2])
def test_two_periods_that_are_not_8_in_the_two_directions_keep_the_note_that_names_the_other(seed):
    rng = np.random.default_rng(seed)
    rows, cols = 384, 512
    luma = (
        128.0
        + 2.0 * rng.standard_normal(rows // 20 + 1)[np.arange(rows) // 20][:, None]
        + 2.0 * rng.standard_normal(cols // 12 + 1)[np.arange(cols) // 12][None, :]
        + 2.0 * rng.standard_normal((rows, cols))
    )
    grid = found(luma)
    assert grid.period == 12 and grid.direction == "columns" and grid.other is None
    assert grid.note == "the rows show a grid of period 20 instead"


def test_a_grid_of_8_read_under_another_period_needs_the_bar_and_a_gap_over_the_floor():
    axis = found(under_a_longer_period(0)).columns
    original = grid_module.replace(axis, period=21, significant=True, from_the_other=False)
    floor = 0.01 / 255 * 255.0
    strict = NormalDist().inv_cdf(1 - grid_module.FALSE_RATE / 16) + grid_module.BAR_MARGIN
    means = np.ones(8)

    def stat(z, gap):
        return grid_module.PeriodStat(8, 2, z, gap, 0.3, 0.05, 1.0, means)

    for z, gap, loose, passes in (
        (strict + 0.05, 0.05, False, True),
        (strict - 0.05, 0.05, False, False),
        (strict - 0.05, 0.05, True, True),
        (strict - grid_module.BAR_MARGIN - 0.05, 0.05, True, False),
        (9.0, 0.005, False, False),
    ):
        hidden = grid_module.replace(original, eight=stat(z, gap), eight_bar=strict)
        got = grid_module._jpeg_view(hidden, floor, loose)
        assert (got is not None) is passes, (z, gap, loose)
        if got is not None:
            assert (got.period, got.offset, got.cut) == (8, 2, 5)
            assert got.from_the_other is loose and got.significant


@pytest.mark.parametrize(("longer", "other", "tau"), [(21, 12, 2.0), (21, 6, 2.0), (27, 12, 4.0)])
def test_a_grid_of_another_even_period_beside_a_longer_one_is_not_read_as_a_grid_of_8(
    longer, other, tau
):
    # A grid of 12 (an enlarged JPEG's) or 6 shares a factor with 8, so what is left of it when
    # the borders of the longer grid are out falls unevenly on the 8 groups. Left unchecked, 8
    # was read in all 12 of these pictures, with no tile of 8 in any of them.
    shape = (512, 640)
    for seed in range(4):
        luma = tiles(shape, longer, 0.0, 10.0, seed * 5 + 1, 2, 7) - 128.0
        luma += tiles(shape, other, 3.0, tau, seed * 5 + 2, 1, 1)
        grid = found(luma)
        assert grid.period != JPEG_TILE and grid.other is None and not grid.eight_after_removal


def repeating_scene(period, seed, amp, shape=(320, 384)):
    """Noise of sd 3 on a texture of sd `amp` that repeats every `period` px both ways: no JPEG,
    no tile of 8, only a scene that repeats."""
    rng = np.random.default_rng(1000 + seed)
    texture = amp * rng.standard_normal((period, period))
    tiled = np.tile(texture, (shape[0] // period + 1, shape[1] // period + 1))[
        : shape[0], : shape[1]
    ]
    return np.clip(np.rint(128 + 3 * rng.standard_normal(shape) + tiled), 0, 255)


def evenly(groups_of_q, raised, by, wiggle=0.0):
    """Mean ranks of the groups of a repetition of Q px, in units of the rank scatter of one
    group: `raised` groups stand `by` over the rest; `wiggle` alternates the rest by +- wiggle."""
    means = np.where(np.arange(groups_of_q) % 2 == 0, wiggle, -wiggle).astype(float)
    means[list(raised)] += by
    return means


def lifts_of(means_by_q):
    """What `_refusing_repeat` reads: for each Q the tallest group, its z (unused), the mean ranks,
    the borders in each group (100) and the variance of a rank, set so that the scatter that
    ranks alone give a group is 1 (variance / n x (1 - n / borders) with n = 100)."""
    return {q: (int(np.argmax(m)), 0.0, m, np.full(q, 100.0), 100.0) for q, m in means_by_q.items()}


@pytest.mark.parametrize(
    ("q", "place_values", "repeat_at", "refused"),
    [
        # A repeat on one group of place 0 alone leaves the other places flat: it says nothing
        # unless it is known; known, the lowest group of the place is no taller than the rest.
        (16, {0: 20.0}, None, False),
        (16, {0: 20.0}, 16, True),
        # a true grid of 8 raises both groups of its place; a repeat that raises group 3 by 12
        # puts +-6 on the two groups of place 3: s = sqrt(72 / 7) = 3.21, bar 3.28 x 3.21 = 10.5
        (16, {0: 20.0, 8: 20.0, 3: 12.0}, None, False),
        (16, {0: 5.0, 8: 5.0, 3: 12.0}, None, True),
        # Q = 24: group 3 up by 12 gives 8, -4, -4 on its place: s = sqrt(96 / 14) = 2.62,
        # bar 1.77 x 2.62 = 4.63
        (24, {0: 6.0, 8: 6.0, 16: 6.0, 3: 12.0}, None, False),
        (24, {0: 4.0, 8: 4.0, 16: 4.0, 3: 12.0}, None, True),
        # Q = 32: 9, -3, -3, -3: s = sqrt(108 / 21) = 2.27, bar 1.22 x 2.27 = 2.77
        (32, {0: 3.0, 8: 3.0, 16: 3.0, 24: 3.0, 3: 12.0}, None, False),
        (32, {0: 2.0, 8: 2.0, 16: 2.0, 24: 2.0, 3: 12.0}, None, True),
    ],
)
def test_a_repetition_refuses_an_8_unless_the_lowest_group_of_its_place_stands_over_the_scatter(
    q, place_values, repeat_at, refused
):
    means = np.zeros(q)
    for group, value in place_values.items():
        means[group] = value
    got = grid_module._refusing_repeat(lifts_of({q: means}), 0, 100000, known=repeat_at)
    assert got == (q if refused else None)


def test_a_repetition_with_even_groups_says_nothing_about_the_8():
    # flat groups alternating by +-0.2 scatters: s = 0.2, under 1.5 times the rank scatter of 1
    means = evenly(16, [], 0.0, wiggle=0.2)
    assert grid_module._refusing_repeat(lifts_of({16: means}), 0, 10**9) is None


def test_the_bars_for_the_repetitions_are_the_points_that_leave_one_in_1600_of_equal_groups():
    rng = np.random.default_rng(7)
    draws = 200000
    for q, bar in grid_module.REPEAT_BARS.items():
        rows = q // 8
        a = rng.standard_normal((draws, rows, 8))
        median = np.median(a[:, :, 1:].reshape(draws, -1), axis=1)
        off = (a - a.mean(axis=1, keepdims=True))[:, :, 1:].reshape(draws, -1)
        s = np.sqrt((off**2).sum(axis=1) / (7 * (rows - 1)))
        over = (a[:, :, 0].min(axis=1) - median) / s > bar
        # 1 in 1600 of 200000 is 125 draws, scattering by 11; the bars are rounded up a little
        assert 60 <= over.sum() <= 190, (q, int(over.sum()))


@pytest.mark.parametrize("period", [16, 24, 32])
def test_a_texture_that_repeats_every_16_24_or_32_px_is_no_jpeg_grid_and_the_refusal_is_said(
    period,
):
    # a repeat of 32 also shows on the groups of 16, so the finest repetition that refuses is named
    allowed = {period} | {q for q in grid_module.REPEAT_BARS if period % q == 0}
    said = 0
    for seed in range(6):
        luma = repeating_scene(period, seed, 3.0)
        grid = found(luma)
        assert grid.period != JPEG_TILE, (period, seed)
        block = grid_block(grid, working(luma))
        assert block["jpeg_grid"] is None and not block["jpeg_tile_size"]
        for r in block["eight_refused"] or ():
            said += 1
            assert r["repetition_period"] in allowed
            assert r["z"] > 3.0
            assert f"the repetition of {r['repetition_period']} px can do that" in block["note"]
            assert "a JPEG grid cannot be told from it" in block["note"]
    # period 8 stands out in most of these (z 4 to 7 in 4 of 6 pictures or more), and is said
    assert said >= 4


def test_a_refused_8_is_in_the_details_and_the_line_with_its_z():
    luma = repeating_scene(16, 0, 3.0)
    grid = found(luma)
    result = grid_reading(grid, working(luma))
    refused = grid.refused
    assert refused and result.details["eight_refused_for_a_repetition"]
    assert f"z {refused[0].z:.3g}" in result.details["eight_refused_for_a_repetition"]
    assert "period 8 stands out too" in grid_line(grid, result)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_grid_of_8_under_a_repetition_of_24_is_read_from_the_full_scan_with_nothing_taken_out(
    seed,
):
    luma = under_a_longer_period(seed, period=24, tau_period=10.0)
    grid = found(luma)
    # 24 is a multiple of 8: its groups fall on the 8's own, so taking them out would take out the
    # grid itself, and the 8 is read from all the borders
    assert (grid.period, grid.direction) == (JPEG_TILE, "both")
    assert (grid.cut_left, grid.cut_top) == (3, 5) and grid.eight_after_removal
    assert grid.strength == pytest.approx(planted_strength(3.0, 4.0), abs=4 * grid.spread)
    assert grid.other is not None and grid.other.period == 24
    assert grid.columns.taken_out == grid.rows.taken_out == 0
    assert not grid.refused


def test_a_weak_8_under_a_repetition_of_16_that_the_repeat_can_explain_is_refused_and_said():
    # seed 0: tiles of 16 with sd 10 and tiles of 8 with sd 4 (planted): 8 stands out in the
    # columns, but the groups of 16 on its place differ by more than the scatter allows
    luma = under_a_longer_period(0, period=16, tau_period=10.0)
    grid = found(luma)
    assert grid.period == 16 and grid.other is None
    assert grid.refused and all(r.repeat == 16 for r in grid.refused)
    assert "the repetition of 16 px can do that" in grid.note


def test_a_refused_8_under_its_bar_is_said_only_beside_a_direction_that_shows_a_grid_of_8():
    base = found(under_a_longer_period(0)).columns
    bar = 4.0
    refused = grid_module.Refusal(16, bar - 0.1, bar)
    axis = grid_module.replace(base, period=21, significant=True, eight_refusal=refused)
    elsewhere = grid_module.replace(base, period=JPEG_TILE, significant=True)
    lonely = grid_module.replace(base, period=21, significant=True)
    for other, said in ((elsewhere, True), (lonely, False)):
        got = grid_module._refusals((axis, other), (axis, other), 0.01)
        assert bool(got) is said
        if said:
            assert got == (grid_module.RefusedEight("columns", 16, bar - 0.1),)
    over = grid_module.replace(axis, eight_refusal=grid_module.Refusal(16, bar + 0.1, bar))
    assert grid_module._refusals((over, lonely), (over, lonely), 0.01)


def test_an_8_that_is_the_best_period_but_not_a_grid_and_was_refused_is_said():
    # 24 px texture, seed 1: the rows' best period is 8 at z 6.9, over the bar, but it is no grid
    # because the repetition of 24 px can do that; it is said though the axis names period 8
    luma = repeating_scene(24, 1, 3.0)
    grid = found(luma)
    assert grid.period != JPEG_TILE and not grid.rows.significant
    assert any(r.direction == "rows" and r.repeat == 24 and r.z > 6 for r in grid.refused)


def tiles_of_8_in_the_columns_over_rows_that_repeat(seed, amp, tau=4.0, shape=(320, 384)):
    """A grid of 8 in the columns alone (offsets of sd tau by column tile) and, in the rows, a
    pattern of sd amp that repeats every 16 rows: no tile of 8 in the rows."""
    rng = np.random.default_rng(seed)
    rows = amp * rng.standard_normal(16)[np.arange(shape[0]) % 16]
    by_tile = tau * rng.standard_normal(shape[1] // 8 + 1)[np.arange(shape[1]) // 8]
    return 128 + rows[:, None] + by_tile[None, :] + 3 * rng.standard_normal(shape)


def test_an_8_in_the_columns_beside_rows_that_repeat_every_16_needs_the_comb():
    grid = found(tiles_of_8_in_the_columns_over_rows_that_repeat(3, 3.0))
    # the rows' period 8 stands at z 10.6 over the bar, as the 16 can make it; the columns' 8
    # is then no more than the borders alone can say beside a repeat, so it is refused as well
    assert grid.period is None
    assert not grid.rows.significant and grid.rows.period == JPEG_TILE
    assert not grid.columns.significant
    assert [(r.direction, r.repeat, r.beside) for r in grid.refused] == [
        ("rows", 16, None),
        ("columns", 16, "rows"),
    ]
    assert grid.refused[0].z > 10
    assert "only the comb could tell" in grid.note


def test_an_8_in_the_columns_beside_rows_that_repeat_every_16_stays_when_the_comb_has_it():
    luma = tiles_of_8_in_the_columns_over_rows_that_repeat(3, 3.0)
    # the columns' 8 as the borders read it, then a comb that knows the columns at that place
    stat = next(s for s in found(luma).columns.per_period if s.period == JPEG_TILE)
    cut = (JPEG_TILE - 1 - stat.offset) % JPEG_TILE
    comb = CombGrid(
        True, True, 20.0, BAR, 700, None, (JPEG_TILE - cut) % JPEG_TILE, None, 30, 0, 700
    )
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb)
    assert (grid.period, grid.direction) == (JPEG_TILE, "columns")
    assert grid.found_by == "both" and grid.cut_left == cut
    assert [(r.direction, r.repeat) for r in grid.refused] == [("rows", 16)]


def test_an_8_refused_with_no_other_grid_found_is_said_in_the_line_and_the_note():
    # 32 px texture, seed 7: nothing stands over the bar as a grid, but the rows' 8 does, at z 7.1,
    # and the repetition (16 px, the finest that refuses) can make it
    luma = repeating_scene(32, 7, 3.0)
    grid = found(luma)
    assert grid.period is None and [(r.direction, r.repeat) for r in grid.refused] == [("rows", 16)]
    assert "the repetition of 16 px can do that" in grid.note
    line = grid_line(grid, grid_reading(grid, working(luma)))
    assert line.startswith("block grid: none found") and "period 8 stands out too" in line


def test_the_blind_spots_say_an_8_behind_a_repetition_of_16_px_is_often_refused():
    luma = repeating_scene(16, 0, 3.0)
    result = grid_reading(found(luma), working(luma))
    assert any("behind a repetition of 16, 24 or 32 px" in text for text in result.blind_spots)
    assert any("one behind a repetition of 16 px is often refused" in t for t in result.blind_spots)


def eight_in_the_columns_and_21_in_the_rows(seed, shape=(512, 640)):
    """Offsets of sd 4 by column tile of 8 (cut 3) and of sd 10 by row tile of 21 (cut 7), noise
    of sd 3: the 8 is read from the columns as they are, and the 21 is in the other direction."""
    rows, cols = shape
    rng = np.random.default_rng(seed)
    by_column = 4.0 * rng.standard_normal((cols + 3) // 8 + 2)[(np.arange(cols) + 3) // 8]
    by_row = 10.0 * rng.standard_normal((rows + 7) // 21 + 2)[(np.arange(rows) + 7) // 21]
    return 128.0 + by_column[None, :] + by_row[:, None] + 3.0 * rng.standard_normal(shape)


def test_an_8_read_in_one_direction_as_it_is_is_not_said_to_be_found_after_removing_a_period():
    luma = eight_in_the_columns_and_21_in_the_rows(0)
    grid = found(luma)
    assert grid.period == JPEG_TILE and grid.direction == "columns" and grid.cut_left == 3
    assert grid.other is not None and grid.other.period == 21 and grid.other.direction == "rows"
    assert not grid.eight_after_removal
    block = grid_block(grid, working(luma))
    assert block["jpeg_grid"]["found_after_removing_another_period"] is False
    assert (
        grid_reading(grid, working(luma)).details["eight_found_after_removing_another_period"] == 0
    )
    assert block["reading_holds"] == "the grid of 8, the JPEG's, found beside another period"


def test_the_reading_is_not_called_the_only_period_when_the_two_directions_show_two():
    rng = np.random.default_rng(0)
    rows, cols = 384, 512
    luma = (
        128.0
        + 2.0 * rng.standard_normal(rows // 20 + 1)[np.arange(rows) // 20][:, None]
        + 2.0 * rng.standard_normal(cols // 12 + 1)[np.arange(cols) // 12][None, :]
        + 2.0 * rng.standard_normal((rows, cols))
    )
    grid = found(luma)
    holds = grid_block(grid, working(luma))["reading_holds"]
    assert holds != "the only period found" and "period 20 in the rows" in holds
