"""The block grid joined with the DCT comb: who found the grid, where the two disagree, a repeat
that the comb settles, a picture saved twice, and the pictures the comb cannot read."""

import numpy as np
import pytest
from PIL import Image
from test_blockgrid import repeating_scene, tiles, working
from test_dctcomb import jpeg, smooth_scene
from test_dctcomb import repeating_scene as repeating_8bit

from noise_analyzer import dctcomb
from noise_analyzer.blockgrid import (
    JPEG_TILE,
    analyze_grid,
    find_grid,
    grid_block,
    grid_reading,
)
from noise_analyzer.cli import grid_line
from noise_analyzer.dctcomb import CombGrid
from noise_analyzer.readings import READINGS


def comb_at(cut_left, cut_top, z=20.0, margin=30.0):
    """A comb that found a grid whose picture was cut by this many columns and rows."""
    return CombGrid(
        True, True, z, dctcomb.BAR, 700, (JPEG_TILE - cut_top) % JPEG_TILE,
        (JPEG_TILE - cut_left) % JPEG_TILE, None, margin, margin, 700,
    )  # fmt: skip


def borders_alone(image):
    return find_grid(image.luma, image.invalid, image.white)


def measured(picture):
    image = working(picture)
    grid = analyze_grid(image)
    reading = grid_reading(grid, image)
    return grid, reading, grid_block(grid, image), grid_line(grid, reading)


def test_the_comb_finds_a_jpeg_grid_that_the_borders_do_not_and_the_block_says_so():
    picture = jpeg(smooth_scene(21), 98)[3:, 5:]
    assert borders_alone(working(picture)).period != JPEG_TILE
    grid, reading, block, line = measured(picture)
    assert (grid.period, grid.direction) == (JPEG_TILE, "both")
    assert (grid.cut_left, grid.cut_top) == (5, 3)
    assert grid.found_by == "comb" and not grid.conflicts
    assert block["jpeg_tile_size"] and block["jpeg_grid"]["found_by"] == "comb"
    assert block["columns"]["found_by"] == block["rows"]["found_by"] == "comb"
    assert block["jpeg_grid"]["cut_from_the_left"] == 5
    assert reading.details["jpeg_grid_found_by"] == "comb"
    assert reading.details["jpeg_comb_found"] is True and reading.details["jpeg_comb_z"] > 7
    # at quality 98 the borders show no excess at the comb's place: no strength, not 0
    assert reading.value is None and reading.details["strength_reason"]
    assert all(c.passed for c in reading.checks)
    assert "found by the comb" in line and "no strength" in line


def test_a_grid_that_both_find_at_one_place_is_said_to_be_found_by_both():
    picture = jpeg(smooth_scene(22), 60)[2:, 6:]
    borders = borders_alone(working(picture))
    assert (borders.period, borders.cut_left, borders.cut_top) == (JPEG_TILE, 6, 2)
    grid, reading, block, line = measured(picture)
    assert (grid.cut_left, grid.cut_top) == (6, 2) and grid.found_by == "both"
    assert block["jpeg_grid"]["found_by"] == "both" and not block["jpeg_grid"]["places_disagree"]
    assert reading.checks_passed and "borders and the comb" in line


def test_a_picture_the_comb_cannot_read_has_the_borders_grid_alone_and_the_reason():
    image = working(tiles((384, 512), 8, 2.0, 2.0, 5, left=3, top=5))
    grid = analyze_grid(image)
    assert (grid.period, grid.cut_left, grid.cut_top) == (JPEG_TILE, 3, 5)
    assert grid.found_by == "borders"
    reading = grid_reading(grid, image)
    assert reading.details["jpeg_comb_found"] is None
    assert "not 8-bit" in reading.details["jpeg_comb_reason"]
    assert grid_block(grid, image)["dct_comb"]["found"] is None


def test_a_comb_that_found_nothing_leaves_the_borders_reading_as_it_was():
    luma = tiles((384, 512), 8, 2.0, 2.0, 6, left=3, top=5)
    none = CombGrid(False, True, 2.0, dctcomb.BAR, 700, None, None)
    invalid = np.zeros(luma.shape, bool)
    with_comb = find_grid(luma, invalid, 255.0, none)
    without = find_grid(luma, invalid, 255.0)
    assert (with_comb.period, with_comb.cut_left, with_comb.cut_top) == (8, 3, 5)
    assert with_comb.strength == without.strength and with_comb.found_by == "borders"


def test_a_comb_at_the_place_of_the_borders_makes_it_found_by_both():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(3, 5))
    assert (grid.cut_left, grid.cut_top) == (3, 5)
    assert grid.found_by == "both" and grid.conflicts == ()
    assert grid.columns.found_by == grid.rows.found_by == "both"


def test_where_borders_and_comb_disagree_the_comb_place_is_given_and_the_disagreement_is_said():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    image = working(luma)
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(1, 5))
    assert grid.period == JPEG_TILE and (grid.cut_left, grid.cut_top) == (1, 5)
    assert len(grid.conflicts) == 1 and "columns" in grid.conflicts[0]
    assert "a cut of 3" in grid.conflicts[0] and "the comb one of 1" in grid.conflicts[0]
    assert grid.columns.found_by == "comb" and grid.rows.found_by == "both"
    assert grid.found_by == "both"
    assert "different places" in grid.note and "comb's place is the one given" in grid.note
    reading = grid_reading(grid, image)
    check = next(c for c in reading.checks if c.name == "borders_and_comb_agree_on_the_place")
    assert not check.passed and check.value == 1.0 and "different places" in check.note
    assert reading.details["jpeg_grid_places_disagree"] == "; ".join(grid.conflicts)
    block = grid_block(grid, image)
    assert block["jpeg_grid"]["places_disagree"] == list(grid.conflicts)
    assert block["columns"]["places_disagree"] == grid.conflicts[0]
    assert block["rows"]["places_disagree"] is None
    assert "a check failed" in grid_line(grid, reading)


def test_a_weak_comb_does_not_overturn_the_place_of_the_borders():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    invalid = np.zeros(luma.shape, bool)
    just_found = (dctcomb.MARGIN_FIND + dctcomb.MARGIN_CHECK) / 2
    grid = find_grid(luma, invalid, 255.0, comb_at(1, 5, margin=just_found))
    assert (grid.cut_left, grid.cut_top) == (3, 5)
    assert grid.columns.found_by is None and grid.rows.found_by == "both"
    assert grid.conflicts == ()
    strong = find_grid(luma, invalid, 255.0, comb_at(1, 5, margin=dctcomb.MARGIN_CHECK))
    assert strong.cut_left == 1 and len(strong.conflicts) == 1


def test_the_borders_place_kept_against_a_weak_comb_is_said_with_both_places_and_fails_the_check():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    image = working(luma)
    margin = (dctcomb.MARGIN_FIND + dctcomb.MARGIN_CHECK) / 2
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(1, 5, margin=margin))
    assert (grid.cut_left, grid.cut_top) == (3, 5)
    assert len(grid.kept) == 1 and "columns" in grid.kept[0]
    assert "a cut of 3" in grid.kept[0] and "the comb one of 1" in grid.kept[0]
    assert "the borders' place is kept" in grid.note and "a cut of 3" in grid.note
    reading = grid_reading(grid, image)
    check = next(c for c in reading.checks if c.name == "borders_and_comb_agree_on_the_place")
    assert not check.passed and check.value == 1.0 and "kept" in check.note
    assert reading.details["jpeg_grid_place_kept_from_the_borders"] == grid.kept[0]
    block = grid_block(grid, image)
    assert block["jpeg_grid"]["places_disagree"] == list(grid.kept)
    assert block["columns"]["places_disagree"] == grid.kept[0]
    assert block["rows"]["places_disagree"] is None
    assert "a check failed" in grid_line(grid, reading)
    agreeing = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(3, 5, margin=margin))
    assert agreeing.kept == ()


def test_an_8_only_the_borders_found_beside_a_comb_that_could_read_is_no_jpeg_grid():
    luma = tiles((384, 512), 8, 2.0, 2.0, 6, left=3, top=5)
    image = working(luma)
    invalid = np.zeros(luma.shape, bool)
    none = CombGrid(False, True, 2.0, dctcomb.BAR, 700, None, None)
    grid = find_grid(luma, invalid, 255.0, none)
    assert (grid.period, grid.found_by, grid.no_rounding) == (8, "borders", True)
    assert "repeats every 8 pixels" in grid.note
    reading = grid_reading(grid, image)
    line = grid_line(grid, reading)
    assert "the rounding a JPEG leaves was not found" in line
    assert "JPEG tile" not in line and "cut of" not in line
    block = grid_block(grid, image)
    assert block["jpeg_tile_size"] is False and block["jpeg_grid"] is None
    assert block["eight_without_the_jpeg_rounding"] is True and block["period"] == 8
    assert "the rounding a JPEG leaves was not found" in block["note"]
    assert reading.details["eight_without_the_jpeg_rounding"] is True
    for other in (None, CombGrid(False, False, None, dctcomb.BAR, 0, None, None, "not 8-bit")):
        called = find_grid(luma, invalid, 255.0, other)
        assert not called.no_rounding
        assert "(the size of a JPEG tile)" in grid_line(called, grid_reading(called, image))
        assert grid_block(called, image)["jpeg_tile_size"] is True
    found = find_grid(luma, invalid, 255.0, comb_at(3, 5))
    assert not found.no_rounding and found.found_by == "both"


def test_a_direction_the_comb_does_not_know_is_left_to_the_borders():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    invalid = np.zeros(luma.shape, bool)
    # a comb that knows the columns only, at another place than the borders put them
    column_only = CombGrid(True, True, 20.0, dctcomb.BAR, 700, None, 7, None, 30.0, 0.0, 700)
    grid = find_grid(luma, invalid, 255.0, column_only)
    assert grid.columns.found_by == "comb" and grid.columns.cut == 1
    assert grid.rows.found_by is None and grid.rows.cut == 5


def test_the_comb_gives_the_direction_the_borders_do_not_find():
    # a grid in the rows' borders only (bands of 8 rows); the comb has it in both directions
    rng = np.random.default_rng(9)
    bands = 2.0 * rng.standard_normal(384 // 8 + 1)[np.arange(384) // 8]
    luma = 128.0 + bands[:, None] + 2.0 * rng.standard_normal((384, 512))
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(4, 0))
    assert (grid.period, grid.direction) == (JPEG_TILE, "both")
    assert (grid.cut_left, grid.cut_top) == (4, 0)
    assert grid.columns.found_by == "comb" and grid.rows.found_by == "both"
    assert grid.found_by == "both"


def lowest_cut(axis):
    """The cut whose group of borders has the smallest mean jump: no excess there."""
    stat = next(s for s in axis.per_period if s.period == JPEG_TILE)
    return (JPEG_TILE - 1 - int(np.argmin(stat.means))) % JPEG_TILE


def test_a_grid_the_comb_alone_found_with_no_excess_at_the_borders_has_no_strength():
    # noise: the comb's place is the one with the least jump, so 0 or less, and 0 would say that
    # there is no grid, so there is no strength
    luma = 128.0 + 5 * np.random.default_rng(10).standard_normal((300, 400))
    image = working(luma)
    alone = borders_alone(image)
    cut_left, cut_top = lowest_cut(alone.columns), lowest_cut(alone.rows)
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(cut_left, cut_top))
    assert grid.period == JPEG_TILE and grid.found_by == "comb"
    assert (grid.cut_left, grid.cut_top) == (cut_left, cut_top)
    assert grid.strength is None and grid.spread is None
    assert "no jump excess at the comb's place" in (grid.strength_reason or "")
    reading = grid_reading(grid, image)
    assert reading.value is None and reading.spread is None
    assert reading.details["strength"] is None
    assert "no jump excess" in reading.details["strength_reason"]
    block = grid_block(grid, image)
    assert block["found"] and block["strength"] is None
    assert block["jpeg_grid"]["strength"] is None
    line = grid_line(grid, reading)
    assert "no strength (the borders of the" in line and "not measured" not in line


def test_a_grid_with_an_excess_at_the_borders_keeps_its_strength_and_no_reason():
    luma = tiles((384, 512), 8, 2.0, 2.0, 7, left=3, top=5)
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0, comb_at(3, 5))
    assert grid.strength is not None and grid.strength > 0 and grid.strength_reason is None


# a scene that repeats both ways in which one direction refuses its 8 and the other shows an 8
# the borders alone cannot tell from the same repeat (found by trying seeds; no JPEG in it)
BESIDE = [(32, 4.5, 9, "columns", "rows"), (24, 4.5, 17, "rows", "columns")]


@pytest.mark.parametrize("period,amp,seed,refusing,beside", BESIDE)
def test_an_8_the_borders_alone_found_beside_a_refused_8_is_refused_too(
    period, amp, seed, refusing, beside
):
    luma = repeating_scene(period, seed, amp, shape=(320, 384))
    grid = find_grid(luma, np.zeros(luma.shape, bool), 255.0)
    assert grid.period != JPEG_TILE and grid.found_by is None
    said = {r.direction: r for r in grid.refused}
    assert set(said) == {"columns", "rows"}
    assert said[refusing].beside is None and said[refusing].repeat in (16, 24, 32)
    assert said[beside].beside == refusing and said[beside].repeat == said[refusing].repeat
    assert "only the comb could tell" in grid.note
    assert not any(a.significant and a.period == JPEG_TILE for a in (grid.columns, grid.rows))


@pytest.mark.parametrize("period,amp,seed,refusing,beside", BESIDE)
def test_an_8_that_the_comb_confirms_is_not_refused_beside_a_refusal(
    period, amp, seed, refusing, beside
):
    luma = repeating_scene(period, seed, amp, shape=(320, 384))
    invalid = np.zeros(luma.shape, bool)
    both = borders_alone(working(luma))
    axis = both.columns if beside == "columns" else both.rows
    # the place of the 8 that the borders read there, before it was refused
    stat = next(s for s in axis.per_period if s.period == JPEG_TILE)
    cut = (JPEG_TILE - 1 - stat.offset) % JPEG_TILE
    cut_left = cut if beside == "columns" else 2
    cut_top = cut if beside == "rows" else 2
    grid = find_grid(luma, invalid, 255.0, comb_at(cut_left, cut_top))
    assert grid.period == JPEG_TILE and grid.found_by in ("comb", "both")
    assert grid.refused == ()


def test_a_comb_settles_an_8_that_the_borders_refused_for_a_repeat_of_16_px():
    luma = repeating_scene(16, 0, 3.0)
    invalid = np.zeros(luma.shape, bool)
    assert find_grid(luma, invalid, 255.0).refused
    grid = find_grid(luma, invalid, 255.0, comb_at(3, 5))
    assert (grid.period, grid.cut_left, grid.cut_top) == (JPEG_TILE, 3, 5)
    assert grid.refused == () and grid.found_by == "comb"
    assert "can do that" not in grid.note


@pytest.mark.parametrize("period", [16, 24, 32])
def test_a_scene_that_repeats_is_read_as_a_jpeg_only_when_it_was_one(period):
    scene = repeating_8bit(period, period)
    grid, _, block, _ = measured(scene)
    assert block["jpeg_grid"] is None and not block["jpeg_tile_size"]
    assert grid.found_by is None and grid.comb is not None and not grid.comb.found
    grid, _, block, _ = measured(jpeg(scene, 90)[3:, 5:])
    assert (grid.period, grid.cut_left, grid.cut_top) == (JPEG_TILE, 5, 3)
    assert grid.found_by in ("comb", "both") and not grid.refused


def test_a_picture_saved_at_75_and_then_95_shows_the_grid_of_the_first_save():
    first = jpeg(smooth_scene(15), 75)
    second = jpeg(np.ascontiguousarray(first[2:, 3:]), 95)
    grid, _, block, _ = measured(second[4:, 1:])
    assert (grid.period, grid.cut_left, grid.cut_top) == (JPEG_TILE, 4, 6)
    assert block["jpeg_grid"]["cut_from_the_left"] == 4


def test_a_jpeg_enlarged_one_and_a_half_times_has_no_grid_of_8_and_the_comb_found_none():
    packed = jpeg(smooth_scene(23), 90)
    wide = Image.fromarray(packed).resize(
        (packed.shape[1] * 3 // 2, packed.shape[0] * 3 // 2), Image.Resampling.BICUBIC
    )
    grid, _, block, _ = measured(np.asarray(wide))
    assert grid.period != JPEG_TILE and block["jpeg_grid"] is None
    assert block["dct_comb"]["found"] is False


def test_the_block_names_the_combs_numbers_and_the_rate_it_was_set_for():
    _, reading, block, _ = measured(jpeg(smooth_scene(24), 90)[1:, 7:])
    comb = block["dct_comb"]
    assert comb["found"] is True and comb["z"] > comb["bar"] == dctcomb.BAR
    assert comb["false_grids_allowed_per_picture"] == dctcomb.FALSE_RATE
    assert (comb["cut_from_the_left"], comb["cut_from_the_top"]) == (7, 1)
    assert comb["tiles_read"] > 0 and comb["reason"] is None
    assert reading.details["jpeg_comb_bar"] == dctcomb.BAR


def test_the_version_of_the_reading_is_the_one_after_the_comb_was_joined():
    assert READINGS["block_grid"].version == 4
