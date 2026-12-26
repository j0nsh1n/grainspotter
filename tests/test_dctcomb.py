"""The tile grid from the DCT comb: pictures made from coefficients on known steps, JPEG by Pillow,
a scene that repeats, a picture saved twice, and the pictures that cannot be read."""

import io
import math

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import dctcomb, from_array
from noise_analyzer.dctcomb import BAR, FREQUENCIES, JPEG_TILE, STEPS, find_comb


def no_invalid(picture):
    return np.zeros(picture.shape[:2], bool)


def dct_matrix():
    """The orthonormal 8 point DCT, row u the cosine of frequency u (the maths, not the module)."""
    k = np.arange(JPEG_TILE)
    d = np.cos((2 * k[None] + 1) * k[:, None] * np.pi / 16)
    return d * np.sqrt(np.where(k == 0, 1.0, 2.0) / JPEG_TILE)[:, None]


def picture_of_coefficients(coefficients):
    """The 8-bit picture whose tiles have these DCT coefficients, (tile rows, tile columns, 8, 8),
    on a level of 128, rounded to whole pixels as a decoder does."""
    d = dct_matrix()
    tiles = np.einsum("ui,rcuv,vj->rcij", d, coefficients, d)
    rows, cols = coefficients.shape[:2]
    pixels = tiles.transpose(0, 2, 1, 3).reshape(rows * JPEG_TILE, cols * JPEG_TILE) + 128
    assert pixels.min() > 1 and pixels.max() < 254, "the planted picture must not clip"
    return np.rint(pixels).astype(np.uint8)


def planted(step_of, quantised=True, scale=10.0, seed=0, size=(60, 70), normal=False):
    """A picture made of coefficients that are whole multiples of `step_of(u, v)` (when
    `quantised`) at the low frequencies, cut so that the first tile border is at row 3, column 6.

    The coefficients are Laplace with sd `scale` * sqrt(2), a sharp-peaked bell shape, rounded to
    the step; `quantised` False leaves them as drawn, which is the same picture with no comb.
    `normal` draws them from a normal law of the same sd instead: a tile that mixes 64 of them
    at another place is then of the same law, where a Laplace tile mixes into a different shape
    (so the planted place alone would stand out with no comb)."""
    rng = np.random.default_rng(seed)
    shape = (size[0], size[1], JPEG_TILE, JPEG_TILE)
    drawn = (
        rng.normal(0.0, scale * math.sqrt(2), shape) if normal else rng.laplace(0.0, scale, shape)
    )
    coefficients = np.zeros_like(drawn)
    for u, v in FREQUENCIES:
        step = step_of(u, v)
        on_steps = np.rint(drawn[:, :, u, v] / step) * step
        coefficients[:, :, u, v] = on_steps if quantised else drawn[:, :, u, v]
    full = picture_of_coefficients(coefficients)
    # the first tile border at row 3 and column 6: 5 rows and 2 columns cut from the front
    return full[(JPEG_TILE - 3) :, (JPEG_TILE - 6) :]


def smooth_scene(seed, shape=(320, 384), colour=True):
    """Smooth swells, rectangles with sharp edges and a little noise: a picture with detail."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    yy, xx = np.mgrid[:rows, :cols]
    channels = []
    for _ in range(3 if colour else 1):
        a = 120 + 40 * np.sin(xx / rng.uniform(25, 60) + rng.uniform(0, 6))
        a = a + 30 * np.cos(yy / rng.uniform(25, 60) + rng.uniform(0, 6))
        for _ in range(30):
            x0, y0 = int(rng.integers(0, cols - 30)), int(rng.integers(0, rows - 30))
            w, h = int(rng.integers(10, 120)), int(rng.integers(10, 120))
            a[y0 : y0 + h, x0 : x0 + w] += rng.uniform(-45, 45)
        channels.append(a + 2.0 * rng.standard_normal(shape))
    stacked = np.stack(channels, axis=2) if colour else channels[0]
    return np.clip(np.rint(stacked), 8, 247).astype(np.uint8)


def jpeg(picture, quality, chroma_halved=False):
    """The picture through Pillow's JPEG codec: 4:2:0 (chroma halved both ways) or 4:4:4."""
    buffer = io.BytesIO()
    options = {"subsampling": 2 if chroma_halved else 0} if picture.ndim == 3 else {}
    Image.fromarray(picture).save(buffer, "JPEG", quality=quality, **options)
    buffer.seek(0)
    return np.asarray(Image.open(buffer))


def read(picture):
    return find_comb(picture, no_invalid(picture))


# --- pictures made from coefficients on known steps ---------------------------------------------


def test_a_picture_of_exact_multiples_is_found_at_the_place_it_was_cut():
    picture = planted(lambda u, v: 2 + u + v)
    got = read(picture)
    # first tile border at row 3, column 6, so 5 rows and 2 columns were cut from the front
    assert got.found and (got.start_row, got.start_col) == (3, 6)
    assert (got.cut_top, got.cut_left) == (5, 2)
    assert got.z > 5 * BAR


def test_the_comb_at_the_planted_step_has_the_height_that_the_rounding_of_pixels_leaves():
    picture = planted(lambda u, v: 2 + u + v)
    sums = dctcomb.place_sums(picture, no_invalid(picture))
    place = 3 * JPEG_TILE + 6
    checked = 0
    for f, (u, v) in enumerate(FREQUENCIES):
        q = 2 + u + v
        n = int(sums.counts[place, f, q - 2])
        if n < 300:
            continue
        # E cos(2 pi (k Q + e) / Q) = exp(-2 pi^2 sd^2 / Q^2) with the sd of a pixel's rounding,
        # sqrt(1/12), carried through an orthonormal transform unchanged
        want = math.exp(-(math.pi**2) / (6 * q * q))
        assert sums.mean_cos[place, f, q - 2] == pytest.approx(want, abs=0.04), (u, v)
        checked += 1
    assert checked >= 20


def test_the_same_coefficients_with_no_rounding_to_the_step_have_no_comb_and_no_grid():
    picture = planted(lambda u, v: 2 + u + v, quantised=False)
    got = read(picture)
    assert got.known and not got.found and got.z < BAR


def test_a_step_of_23_is_found_and_a_step_of_1_is_not_looked_for():
    # 23 is prime: no divisor of it is in range but 23 itself, the top of the steps tried
    got = read(planted(lambda u, v: 23, scale=20.0))
    assert got.found and (got.start_row, got.start_col) == (3, 6)
    assert read(planted(lambda u, v: 1)).found is False
    assert STEPS[0] == 2 and STEPS[-1] == 24


def test_a_step_above_the_top_of_the_range_shows_through_its_divisor():
    # 30 = 2 x 15: the comb of 30 is also a comb of 15
    got = read(planted(lambda u, v: 30, scale=20.0))
    assert got.found and (got.start_row, got.start_col) == (3, 6)


def test_a_narrow_spread_of_values_does_not_look_like_a_comb():
    # sd 3 x sqrt 2 on steps up to 24: few values reach half a step, and what does is the same
    # at every place (normal, which a mixed tile keeps)
    picture = planted(lambda u, v: 24, quantised=False, scale=3.0, normal=True)
    sums = dctcomb.place_sums(picture, no_invalid(picture))
    # values under half a step (12) are left out of step 24, so they cannot stand for a comb
    assert (sums.counts[:, :, 24 - 2] < dctcomb.MIN_VALUES).all()
    got = read(picture)
    assert not got.found


def test_what_every_place_shares_is_taken_out_of_the_score():
    # every place has a mean cosine of 0.5 at every frequency and step, a bias that is no comb;
    # the planted place has 0.9 at one step of each frequency. With 400 values each, the excess
    # over the middle place is (0.9 - 0.5) * sqrt(2 * 400) at the planted place and 0 elsewhere.
    places, frequencies, steps = 64, len(FREQUENCIES), len(STEPS)
    mean_cos = np.full((places, frequencies, steps), 0.5)
    mean_cos[3 * JPEG_TILE + 6, :, 5] = 0.9
    counts = np.full((places, frequencies, steps), 400)
    sums = dctcomb.PlaceSums(mean_cos, counts, np.full(places, 700))
    table, usable = dctcomb.place_scores(sums)
    assert usable == frequencies
    want = 0.4 * math.sqrt(800)
    assert table[3, 6] == pytest.approx(want)
    assert np.delete(table.ravel(), 3 * JPEG_TILE + 6) == pytest.approx(0.0)


def test_a_place_with_too_few_values_says_nothing_instead_of_standing_over_a_bias():
    # every place with enough values has a mean cosine of -0.5 (a narrow spread of values, which
    # is no comb); one place has too few values to say, with a mean of 0. It must score 0, not
    # 0.5 * sqrt(2 * 400) over the others.
    places, frequencies, steps = 64, len(FREQUENCIES), len(STEPS)
    mean_cos = np.full((places, frequencies, steps), -0.5)
    counts = np.full((places, frequencies, steps), 400)
    mean_cos[3 * JPEG_TILE + 6, :, :] = 0.0
    counts[3 * JPEG_TILE + 6, :, :] = dctcomb.MIN_VALUES - 1
    table, usable = dctcomb.place_scores(dctcomb.PlaceSums(mean_cos, counts, np.full(places, 700)))
    assert usable == frequencies
    assert table.ravel() == pytest.approx(0.0)


def upright_stripes(seed, noise, shape=(320, 384)):
    """Every row alike but for `noise`: a picture with detail along the columns only."""
    rng = np.random.default_rng(seed)
    columns = np.clip(128 + 40 * rng.standard_normal(shape[1]), 20, 235)
    return np.clip(np.rint(columns[None, :] + noise * rng.standard_normal(shape)), 8, 247).astype(
        np.uint8
    )


def cross_with(row_arm, column_arm):
    """A table of scores with a centre at row 2, column 4, a background that varies a little, a
    row that has `row_arm` at every other column and a column that has `column_arm` at every
    other row."""
    table = 1.0 + 0.1 * ((np.arange(64) % 5) - 2).reshape(8, 8)
    table[2, :] = row_arm
    table[:, 4] = column_arm
    table[2, 4] = 10.0
    return table


def test_a_direction_is_judged_over_the_other_places_in_its_own_line():
    # the centre's row is as high as the centre at every column, the column's cells are low:
    # the row is known (nothing in its column comes near) and the column is not
    got = dctcomb.read_margins(cross_with(row_arm=9.9, column_arm=3.0), 2, 4)
    col_margin, row_margin = got
    assert col_margin < 1.0 and row_margin > 2 * dctcomb.MARGIN_CHECK
    # an arm higher than the centre gives a negative margin
    assert dctcomb.read_margins(cross_with(row_arm=10.5, column_arm=3.0), 2, 4)[0] < 0


def with_table(monkeypatch, table):
    monkeypatch.setattr(dctcomb, "place_scores", lambda sums: (table, len(FREQUENCIES)))


def test_a_comb_whose_centre_stands_clear_in_neither_direction_is_not_a_grid(monkeypatch):
    picture = smooth_scene(3)
    with_table(monkeypatch, cross_with(row_arm=9.9, column_arm=9.9))
    got = read(picture)
    assert got.known and not got.found and got.z > BAR
    assert got.start_row is None and got.start_col is None
    assert "neither the column nor the row" in (got.reason or "")


def test_a_comb_that_stands_clear_in_one_direction_gives_that_direction_only(monkeypatch):
    picture = smooth_scene(3)
    with_table(monkeypatch, cross_with(row_arm=3.0, column_arm=9.9))
    got = read(picture)
    # the column's margin is over the row's cells (3.0), the row's margin over the column's (9.9)
    assert got.found and got.start_col == 4 and got.start_row is None
    assert got.cut_left == 4 and got.cut_top is None
    assert got.col_margin > dctcomb.MARGIN_CHECK and got.row_margin < dctcomb.MARGIN_FIND


@pytest.mark.parametrize("seed", range(4))
def test_a_jpeg_of_upright_stripes_gives_the_column_and_not_a_row(seed):
    # every row alike: the rows carry no tile border of their own to read
    got = read(jpeg(upright_stripes(seed, 0.3), 95)[3:, 5:])
    assert got.found and got.start_col == 3 and got.cut_left == 5
    assert got.start_row is None and got.cut_top is None
    assert got.col_margin >= dctcomb.MARGIN_FIND > got.row_margin


def test_two_jpegs_side_by_side_give_the_grid_of_one_of_them_never_a_mix():
    # the left half's tiles start at column 0 and row 7, the right half's at column 5 and row 3
    places = {(0, 7), (5, 3)}
    read_ones = 0
    for seed in range(8):
        left = jpeg(smooth_scene(seed), 95)[1:313, 0:192]
        right = jpeg(smooth_scene(seed + 100), 95)[5:317, 3:195]
        got = read(np.ascontiguousarray(np.concatenate([left, right], axis=1)))
        if got.found:
            read_ones += 1
            assert (got.start_col, got.start_row) in places
    assert read_ones >= 4


def repeated_tiles(kinds, seed, shape=(320, 384)):
    """A picture made of `kinds` different 8 x 8 tiles drawn over and over, cut so that the
    first tile border is at row 3 and column 6; no JPEG."""
    rng = np.random.default_rng(seed)
    tiles = rng.integers(30, 220, (kinds, JPEG_TILE, JPEG_TILE))
    pick = rng.integers(0, kinds, (shape[0] // JPEG_TILE + 1, shape[1] // JPEG_TILE + 1))
    full = tiles[pick].transpose(0, 2, 1, 3).reshape(pick.shape[0] * 8, pick.shape[1] * 8)
    return full[5 : 5 + shape[0] - 8, 2 : 2 + shape[1] - 8].astype(np.uint8)


@pytest.mark.parametrize("seed", range(3))
def test_a_few_tiles_drawn_over_and_over_stand_out_but_are_not_a_grid(seed):
    picture = repeated_tiles(12, seed)
    got = read(picture)
    # the repeats put a strong comb at one place, as planted; 12 different tiles is all there is
    assert got.z > 3 * BAR
    assert got.distinct == 12 and not got.found
    assert got.start_row is None and got.start_col is None
    assert "12 different pictures" in (got.reason or "")


def test_the_different_tiles_are_counted_at_the_place_asked_for_not_the_ones_drawn():
    picture = repeated_tiles(5, 7)
    invalid = no_invalid(picture)
    assert dctcomb.distinct_tiles(picture, invalid, 3, 6) == 5
    # at another place a tile mixes two or four of the five, and almost every one differs
    assert dctcomb.distinct_tiles(picture, invalid, 0, 0) > 300


def test_tiles_that_all_differ_are_all_counted():
    picture = smooth_scene(4)
    got = dctcomb.distinct_tiles(picture, no_invalid(picture), 0, 0)
    assert got > 600


# --- JPEG by Pillow: colour with the chroma halved, grey, qualities -----------------------------


@pytest.mark.parametrize("quality", [98, 90, 75])
@pytest.mark.parametrize("halved", [False, True])
def test_a_colour_jpeg_is_found_at_its_crop_whatever_the_chroma(quality, halved):
    scene = smooth_scene(11)
    picture = jpeg(scene, quality, chroma_halved=halved)[5:, 3:]
    got = read(picture)
    assert got.found, (quality, halved, got.z)
    assert (got.cut_left, got.cut_top) == (3, 5)


@pytest.mark.parametrize("quality", [95, 80])
def test_a_grey_jpeg_is_found_as_it_is(quality):
    picture = jpeg(smooth_scene(12, colour=False), quality)[2:, 6:]
    got = read(picture)
    assert got.found and (got.cut_left, got.cut_top) == (6, 2)


def test_brightness_is_the_one_jpeg_makes_from_the_stored_colour():
    # a strongly coloured scene at quality 98 with the chroma whole: with the analyzer's own
    # weights (Rec. 709) the chroma's own comb leaks into the brightness and the comb of the
    # luminance is smeared out (z under 1); with JPEG's 0.299, 0.587, 0.114 it stands out (z 82)
    scene = smooth_scene(13)
    scene[:, :, 0] = np.clip(scene[:, :, 0].astype(int) + 70, 0, 247)
    scene[:, :, 2] = np.clip(scene[:, :, 2].astype(int) - 60, 8, 247)
    got = read(jpeg(scene, 98)[1:, 4:])
    assert got.found and (got.cut_left, got.cut_top) == (4, 1)
    assert got.z > 3 * BAR


def test_a_picture_that_was_saved_at_every_place_is_found_at_each():
    scene = smooth_scene(14)
    packed = jpeg(scene, 90)
    for cut_top in range(JPEG_TILE):
        for cut_left in (0, 3, 7):
            got = read(packed[cut_top:, cut_left:])
            assert got.found and (got.cut_left, got.cut_top) == (cut_left, cut_top)


def saved_twice(seed, first_quality, last_quality):
    """A scene saved, cut by (3, 2) and saved again so that the second grid starts at the
    corner, then cut by (1, 4): the last save's grid is at a cut of (1, 4) and the first's at
    (4, 6)."""
    first = jpeg(smooth_scene(seed), first_quality)
    second = jpeg(np.ascontiguousarray(first[2:, 3:]), last_quality)
    return second[4:, 1:]


@pytest.mark.parametrize("seed", range(15, 21))
def test_a_picture_saved_at_75_and_then_95_shows_the_grid_of_the_first_save(seed):
    # the stronger comb is the coarser save's, which is the first here, not the last
    got = read(saved_twice(seed, 75, 95))
    assert got.found and (got.cut_left, got.cut_top) == (4, 6)


@pytest.mark.parametrize("seed", range(15, 21))
def test_a_picture_saved_at_95_and_then_75_shows_the_grid_of_the_last_save(seed):
    got = read(saved_twice(seed, 95, 75))
    assert got.found and (got.cut_left, got.cut_top) == (1, 4)


# --- scenes that repeat, pictures that never were a JPEG, enlarged ones -------------------------


def repeating_scene(period, seed, shape=(320, 384)):
    """A picture that repeats every `period` px both ways with detail and a little noise: no JPEG,
    no tile of 8; as 8-bit values."""
    rng = np.random.default_rng(seed)
    texture = 128 + 40 * rng.standard_normal((period, period))
    tiled = np.tile(texture, (shape[0] // period + 1, shape[1] // period + 1))[: shape[0], :]
    tiled = tiled[:, : shape[1]]
    return np.clip(np.rint(tiled + 2 * rng.standard_normal(shape)), 8, 247).astype(np.uint8)


@pytest.mark.parametrize("period", [16, 24, 32])
def test_a_scene_that_repeats_has_no_comb_and_the_same_scene_as_a_jpeg_has(period):
    scene = repeating_scene(period, period)
    assert not read(scene).found
    got = read(jpeg(scene, 90)[3:, 5:])
    assert got.found and (got.cut_left, got.cut_top) == (5, 3)


def test_pictures_that_never_were_a_jpeg_have_no_comb():
    for seed in range(12):
        picture = smooth_scene(100 + seed, colour=seed % 2 == 0)
        got = read(picture)
        assert got.known and not got.found, (seed, got.z)


def test_a_jpeg_that_was_enlarged_one_and_a_half_times_has_no_comb():
    for seed in range(6):
        packed = jpeg(smooth_scene(200 + seed), 90)
        wide = Image.fromarray(packed).resize(
            (packed.shape[1] * 3 // 2, packed.shape[0] * 3 // 2), Image.Resampling.BICUBIC
        )
        got = read(np.asarray(wide))
        assert not got.found, (seed, got.z)


def test_a_jpeg_that_was_blurred_afterwards_has_no_comb_left():
    packed = jpeg(smooth_scene(16), 90).astype(float)
    blurred = (packed + np.roll(packed, 1, axis=0) + np.roll(packed, 1, axis=1)) / 3
    got = read(np.rint(blurred).astype(np.uint8))
    assert not got.found


# --- pictures that cannot be read ---------------------------------------------------------------


def test_a_picture_that_is_not_8_bit_is_unknown_and_says_why():
    wide = from_array(np.zeros((64, 64), np.uint16) + 100, white=65535.0)
    assert wide.stored is None
    got = find_comb(wide.stored, wide.invalid)
    assert not got.known and not got.found and "not 8-bit" in (got.reason or "")
    assert from_array(np.full((64, 64, 3), 0.5)).stored is None


def test_a_tiny_picture_is_unknown():
    got = read(np.random.default_rng(17).integers(0, 256, (20, 20)).astype(np.uint8))
    assert not got.known and "too small" in (got.reason or "")


def test_a_flat_picture_is_unknown_with_too_little_detail():
    got = read(np.full((200, 200), 128, np.uint8))
    assert not got.known and "too little detail" in (got.reason or "")


def test_a_handful_of_values_is_too_few_to_read():
    flat = np.full((200, 200), 128, np.uint8)
    for r, c in ((20, 30), (90, 100), (150, 40), (60, 170), (170, 160)):
        flat[r : r + 3, c : c + 3] = 200
    got = read(flat)
    assert not got.known and "too little detail" in (got.reason or "")


def test_a_picture_clipped_in_most_tiles_is_unknown_and_says_so():
    rng = np.random.default_rng(1)
    picture = np.clip(128 + 400 * rng.standard_normal((200, 200)), 0, 255).astype(np.uint8)
    got = read(picture)
    assert not got.known and "free of pixels at 0 or 255" in (got.reason or "")


def test_tiles_with_a_pixel_at_0_or_255_or_an_invalid_pixel_are_left_out():
    picture = smooth_scene(18, colour=False)
    left = dctcomb._draw(*picture.shape)[1]
    picture[:, : picture.shape[1] // 2] = 255
    got = dctcomb.place_sums(picture, no_invalid(picture))
    # place (0, 0): a tile is the 8 x 8 at its corner; one in the clipped left half holds a 255
    free = int(np.count_nonzero(left >= picture.shape[1] // 2))
    assert got.tiles[0] == free
    invalid = no_invalid(picture)
    invalid[:, picture.shape[1] // 2 :] = True
    assert dctcomb.place_sums(picture, invalid).tiles[0] == 0


def test_the_same_picture_gives_the_same_result():
    picture = jpeg(smooth_scene(19), 85)[1:, 2:]
    a, b = read(picture), read(picture.copy())
    assert a == b and a.z == b.z
    assert np.array_equal(dctcomb._draw(300, 300)[0], dctcomb._draw(300, 300)[0])


def test_only_the_tiles_drawn_are_read_however_large_the_picture():
    assert len(dctcomb._draw(2160, 3840)[0]) == dctcomb.TILES
    assert len(dctcomb._draw(100, 100)[0]) == (100 - 8) // 8 * ((100 - 8) // 8)


# --- the cross: the centre of a bright row and column --------------------------------------------


def cross_table():
    table = np.fromfunction(lambda r, c: (r + c) % 2, (8, 8)).astype(float)
    table[4, :] += 10
    table[:, 4] += 10
    table[4, 4] -= 3
    table[4, 0] += 8
    return table


def test_the_single_highest_cell_on_an_arm_of_the_cross_is_not_the_place():
    table = cross_table()
    assert np.unravel_index(np.argmax(table), table.shape) == (4, 0)
    z, row, col = dctcomb.read_table(table)
    assert (row, col) == (4, 4)
    middle = float(np.median(table))
    spread = float(np.median(np.abs(table - middle))) / 0.6745
    assert z == pytest.approx((table[4, 4] - middle) / spread, rel=1e-6)
