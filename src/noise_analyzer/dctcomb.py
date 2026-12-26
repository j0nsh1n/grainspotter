"""The tile grid of a JPEG, found by the comb that its rounding leaves in the DCT coefficients.

JPEG cuts a picture into tiles 8 pixels on a side, takes the 64 DCT coefficients of each tile
and stores each as a whole multiple of a step Q (a different Q for each frequency). Decoded
and cut at the right one of the 64 places, a tile gives back coefficients that sit on multiples
of Q with an error of sd about 0.29 (the rounding of the pixels to whole numbers, 1/12 of a
squared level, spread over an orthonormal transform). At any other place the tile mixes two
codec tiles and its coefficients sit nowhere in particular. See section 2 of
docs/research/compression-artifacts.md.

For one frequency and one step s, over n coefficients C, the sum of cos(2 pi C / s) has mean 0
and variance n / 2 when C is spread evenly over a step, so R = sqrt(2 / n) * sum cos(2 pi C / s)
= sqrt(2 n) * mean cos has mean 0 and variance 1 without a comb, and sqrt(2 n) * exp(-2 pi^2
0.29^2 / s^2) with one when s is Q or Q divided by a whole number (a multiple of Q is no comb). s
runs over 2 to 24: a Q above 24 shows through its divisors that are in range, and a step of 1 has
no comb to find (a whole number is on every multiple of 1).

Which values count for s: those of at least max(1, s / 2) in size. A value under 1 agrees with
every step; one under s / 2 is where a comb puts its zero, so it carries no word on the comb and
is where a narrow spread lives. How a narrow spread of values is kept from looking like a comb:
a smooth tile whose coefficients all fall within a small part of a large step agrees with that
step wherever the picture is cut, so its R is far from 0 at every place alike. Two things take
it out. Its values are under s / 2 and are not counted. What is left of it (the density of
values falls with their size, which leaves R off 0) is the same at every place, and the score
of a place is its R less the median of the R over the 64 places; only what one place has over
the middle one stays. A comb of the tile grid is not the only thing that stays: a tile that is
drawn again and again (a sprite, a pattern cut to 8 pixels) gives the same coefficients at its
place and a different mix at every other, so its place stands out with no JPEG. That is why the
tiles at the winning place are counted by what they hold, not by how often they were drawn.

The score of a place is the mean over the BEST frequencies that did best (of the FREQUENCIES
with at least MIN_VALUES values for a step) of the best step's excess over the middle place.
The 64 scores make an 8 x 8 table of the first tile border's row and column. A place that has
the right row but the wrong column keeps the comb of the frequencies that do not vary along the
column (and the same the other way round), so on a smooth picture the table has a bright cross
and its single highest cell can sit on an arm of the cross. The row is therefore the one with the
highest mean score and the column the one with the highest mean score: the cross's centre. Its
z is the score of that cell over the middle of the 64 scores in spreads (median absolute
deviation scaled to a standard deviation), and a grid is found when z is over BAR, the tiles at
the centre hold at least MIN_DISTINCT different pictures, and at least one direction is known.

Each direction is judged by itself. The column is known when the centre stands over the best of
the other 7 places of its own row by a margin, the row when it stands over the best of the other
7 places of its own column by one (both in spreads). The cell of a wrong place on an arm of the
cross is as high as the centre, so its margin is about 0: in the JPEGs that were read (480 at
8 qualities from 98 to 20, 140 of upright stripes, 120 saved twice and others) the 40 directions
that were wrong had a margin of at most 2.9 (stripes at most 0.5), and the right ones at
quality 60 and up had 1 in 100 under 3 (0.3 at quality 60) with medians from 30 to 150.
MARGIN_FIND, over those 2.9, is the margin for finding a grid where the borders found none, and
MARGIN_CHECK the larger one that the comb needs to put its place against one that the borders
found. A direction that is not known is left to the borders, or unknown, with the reason.

BAR is not derived: the tails of a maximum over 64 places, 23 steps and a choice of the best
frequencies are not a known law, and neighbouring places share most of their pixels. It was set
from pictures that were never in a JPEG, which is what CALIBRATION records, and checked on
others. This is a measured rate that holds for pictures like those, not a guarantee.

Brightness is the one JPEG makes: 0.299 R + 0.587 G + 0.114 B on the stored values (0 to 255),
not the analyzer's own weights; a grey picture is its own brightness. A tile that holds a colour
channel at 0 or 255 (clipped, so not on the comb) or an invalid pixel is left out of the place it
is in. The tiles are a fixed draw from the picture (the same picture gives the same tiles).
Blind spots: any resizing, blurring or editing after the JPEG fills the comb in; a picture saved
twice shows the grid of the save whose comb is stronger, which is often the coarser one (the
lower quality), not the last: quality 75 and then 95 shows the first save's grid (12 of 12
pictures), the other save only as a weaker comb at its own place; two pictures side by side with
different grids give the grid of one of them (10 of 16 pictures read, none a place that is
neither's), the other half not read; and a picture with too little detail has too few
coefficients to say anything, which is reported as unknown with its reason, not as no grid.
"""

import warnings
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

JPEG_TILE = 8
# Frequencies (u, v) with 1 <= u + v <= 7: the low ones, where the steps are small and the
# values large enough to show a comb.
FREQUENCIES = tuple((u, v) for u in range(8) for v in range(8) if 1 <= u + v <= 7)
STEPS = np.arange(2, 25)
# Tiles drawn from the picture, and the least values (of at least half a step) that a frequency
# needs for a step to be read.
TILES = 700
MIN_VALUES = 30
# How many of the best frequencies are averaged into the score of a place.
BEST = 12
# Fewest tiles free of clipped pixels that can be read at all, and fewest different tiles (by
# the pixels they hold) among those drawn at the winning place.
MIN_TILES = 100
MIN_DISTINCT = 50
# How far (in spreads) the centre of the cross must stand over the best other place of its row
# for the column to be known, or of its column for the row: to find a grid, and to put the
# comb's place against one that the borders found.
MARGIN_FIND = 4.0
MARGIN_CHECK = 8.0
# z that the centre of the cross must reach over the middle of the 64 scores, and the false rate
# it is for.
BAR = 7.0
FALSE_RATE = 0.01
CALIBRATION = (
    "1,150 pictures were read, of 1,200 made scenes of five kinds (smooth ramps and blobs, "
    "shapes, clouds, grain and glyphs; grey and colour; noise 0 to 8; 8-bit; seeds from 70000), "
    "never in a JPEG, except that the last set was saved as one and then enlarged. The bar was "
    "set on 289 read of 300 at 512 x 640 (random crops): the highest z was 6.09 and the 99th "
    "percentile 4.3. The other 861 checked it and set nothing: 288 read of 300 more at 512 x 640 "
    "(highest 4.76), 281 of 300 at 136 x 136 (highest 5.22), and 292 of 300 saved as JPEG at "
    "quality 60 to 98 and enlarged 1.5 times (highest 6.66). None of the 861 reached 7, so for "
    "pictures like these the rate is under 0.35% (3 in 861, 95% confidence), under FALSE_RATE; "
    "the enlarged JPEGs come closest, and the margin and distinct tile rules sit on top"
)
# The draw of tiles is the same for the same picture.
DRAW_SEED = 0
# Brightness as JPEG makes it from the stored values.
JPEG_WEIGHTS = np.array([0.299, 0.587, 0.114])


@dataclass(frozen=True)
class CombGrid:
    """The tile grid read from the comb: where it starts, how sure, or why nothing was read."""

    found: bool
    # False: the picture could not be read (`reason` says why), which is not the same as no grid.
    known: bool
    z: float | None
    bar: float
    tiles: int
    # Row and column of the first tile border, 0 to 7; None when not found, or when that
    # direction is not known (see MARGIN_FIND).
    start_row: int | None
    start_col: int | None
    reason: str | None = None
    # How far the centre of the cross stands over the best other place of its row (for the
    # column) and of its column (for the row), in spreads, and how many different tiles the
    # drawn ones at the centre hold.
    col_margin: float = 0.0
    row_margin: float = 0.0
    distinct: int = 0

    @property
    def cut_top(self) -> int | None:
        return None if self.start_row is None else (JPEG_TILE - self.start_row) % JPEG_TILE

    @property
    def cut_left(self) -> int | None:
        return None if self.start_col is None else (JPEG_TILE - self.start_col) % JPEG_TILE


class PlaceSums(NamedTuple):
    """The comb sums of the 64 places, from the drawn tiles."""

    # mean of cos(2 pi C / s) over the values counted, (64, frequencies, steps); 0 where fewer
    # than MIN_VALUES were counted
    mean_cos: np.ndarray
    # how many values were counted, same shape
    counts: np.ndarray
    # tiles free of clipped pixels, at each place, (64,)
    tiles: np.ndarray


def _basis() -> np.ndarray:
    """The 64 pixels of a tile to the FREQUENCIES' DCT coefficients, as a (64, count) matrix."""
    k = np.arange(JPEG_TILE)
    d = np.cos((2 * k[None] + 1) * k[:, None] * np.pi / 16)
    d = d * np.sqrt(np.where(k == 0, 1.0, 2.0) / JPEG_TILE)[:, None]
    return np.stack([np.outer(d[u], d[v]).ravel() for u, v in FREQUENCIES], axis=1)


def _unknown(reason: str, tiles: int = 0) -> CombGrid:
    return CombGrid(False, False, None, BAR, tiles, None, None, reason)


def _draw(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Top left corners of the drawn tiles: whole tile steps, so every place of the 64 fits."""
    rows, cols = (height - 8) // 8, (width - 8) // 8
    pick = np.random.default_rng(DRAW_SEED).permutation(rows * cols)[:TILES]
    return pick // cols * 8, pick % cols * 8


def _gather(stored: np.ndarray, invalid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The drawn tiles with the 7 rows and columns after them, so that every place of the 64 fits,
    (tiles, 15, 15[, 3]), and which of their pixels cannot be read (an invalid pixel, or a colour
    channel at 0 or 255)."""
    height, width = stored.shape[:2]
    top, left = _draw(height, width)
    reach = np.arange(2 * JPEG_TILE - 1)
    rows, cols = top[:, None, None] + reach[None, :, None], left[:, None, None] + reach[None, None]
    raw = stored[rows, cols]
    clipped = (raw == 0) | (raw == 255)
    return raw, invalid[rows, cols] | (clipped.any(axis=3) if raw.ndim == 4 else clipped)


def place_sums(stored: np.ndarray, invalid: np.ndarray) -> PlaceSums:
    """The comb sums at each of the 64 places.

    `stored` is the picture's values on the 0 to 255 scale, (H, W) or (H, W, 3); `invalid` marks
    pixels to leave out. A tile with a colour channel at 0 or 255 is left out as well."""
    raw, unusable = _gather(stored, invalid)
    patch = raw.astype(np.float64) @ JPEG_WEIGHTS if raw.ndim == 4 else raw.astype(np.float64)
    basis = _basis()
    angle = (2 * np.pi / STEPS).astype(np.float32)
    smallest = np.maximum(1.0, STEPS / 2)
    places = JPEG_TILE * JPEG_TILE
    mean_cos = np.zeros((places, len(FREQUENCIES), len(STEPS)))
    counts = np.zeros((places, len(FREQUENCIES), len(STEPS)), dtype=np.int64)
    tiles = np.zeros(places, dtype=np.int64)
    for place in range(places):
        a, b = divmod(place, JPEG_TILE)
        keep = ~unusable[:, a : a + JPEG_TILE, b : b + JPEG_TILE].any(axis=(1, 2))
        tiles[place] = int(keep.sum())
        c = patch[keep, a : a + JPEG_TILE, b : b + JPEG_TILE].reshape(-1, JPEG_TILE**2) @ basis
        counted = np.abs(c)[:, :, None] >= smallest
        counts[place] = counted.sum(axis=0)
        # single precision keeps the angle within 1e-3 rad at the largest values, far under the comb
        total = (np.cos(c.astype(np.float32)[:, :, None] * angle) * counted).sum(axis=0)
        mean_cos[place] = total / np.maximum(counts[place], 1)
    return PlaceSums(mean_cos, counts, tiles)


def place_scores(sums: PlaceSums) -> tuple[np.ndarray, int]:
    """The score of each of the 64 places as an 8 x 8 table, and how many frequencies had enough
    values at the middle place to be read at all."""
    enough = sums.counts >= MIN_VALUES
    # R = sqrt(2 / n) * sum cos = sqrt(2 n) * mean cos, which has variance 1 without a comb
    r = sums.mean_cos * np.sqrt(2 * sums.counts)
    # The middle place is taken over the places that have enough values, and a place without
    # enough scores 0 (it says nothing). Left at an R of 0 it would stand far over the rest
    # wherever a narrow spread of values puts R well under 0 at every other place.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        middle = np.nan_to_num(np.nanmedian(np.where(enough, r, np.nan), axis=0))
    best = np.where(enough, r - middle, 0.0).max(axis=2)
    usable = int((enough.any(axis=2).mean(axis=0) > 0.5).sum())
    score = np.sort(best, axis=1)[:, -BEST:].mean(axis=1)
    return score.reshape(JPEG_TILE, JPEG_TILE), usable


def _spread(score: np.ndarray) -> tuple[float, float]:
    """The middle of the 64 scores and their spread (median absolute deviation, scaled)."""
    middle = float(np.median(score))
    return middle, float(np.median(np.abs(score - middle))) / 0.6745 + 1e-9


def read_table(score: np.ndarray) -> tuple[float, int, int]:
    """z, row and column of the centre of the cross of the 8 x 8 table of scores."""
    row, col = int(np.argmax(score.mean(axis=1))), int(np.argmax(score.mean(axis=0)))
    middle, spread = _spread(score)
    return (float(score[row, col]) - middle) / spread, row, col


def read_margins(score: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """How far the centre of the cross stands over the best of the 7 other places of its row (the
    column's margin) and of its column (the row's margin), in spreads. On an arm of the cross the
    arm's cell is as high as the centre, so the margin of the direction it runs across is 0 or
    less."""
    _, spread = _spread(score)
    centre = float(score[row, col])
    return (
        (centre - float(np.delete(score[row], col).max())) / spread,
        (centre - float(np.delete(score[:, col], row).max())) / spread,
    )


def distinct_tiles(stored: np.ndarray, invalid: np.ndarray, row: int, col: int) -> int:
    """How many different tiles (by every pixel they hold) the drawn tiles that can be read have
    at the place `row`, `col`: a picture that repeats a few tiles has few however many were
    drawn."""
    raw, unusable = _gather(stored, invalid)
    tile = (slice(None), slice(row, row + JPEG_TILE), slice(col, col + JPEG_TILE))
    keep = ~unusable[tile].reshape(len(raw), -1).any(axis=1)
    held = raw[tile][keep].reshape(int(keep.sum()), -1)
    return len(np.unique(held, axis=0))


def find_comb(stored: np.ndarray | None, invalid: np.ndarray | None) -> CombGrid:
    """The tile grid of a picture from its comb, or why it could not be read."""
    if stored is None or invalid is None:
        return _unknown("the picture is not 8-bit, so there is no JPEG comb to look for")
    height, width = stored.shape[:2]
    if height < 3 * JPEG_TILE or width < 3 * JPEG_TILE:
        return _unknown("the picture is too small for tiles")
    sums = place_sums(stored, invalid)
    tiles = int(np.median(sums.tiles))
    if tiles < MIN_TILES:
        return _unknown(
            f"only {tiles} tiles are free of pixels at 0 or 255, of at least {MIN_TILES} needed",
            tiles,
        )
    score, usable = place_scores(sums)
    if usable < BEST:
        return _unknown(
            f"only {usable} of the {len(FREQUENCIES)} frequencies have {MIN_VALUES} values of "
            f"half a step or more, of at least {BEST} needed, so there is too little detail",
            tiles,
        )
    z, row, col = read_table(score)
    if z < BAR:
        return CombGrid(False, True, z, BAR, tiles, None, None)
    distinct = distinct_tiles(stored, invalid, row, col)
    if distinct < MIN_DISTINCT:
        return CombGrid(
            False, True, z, BAR, tiles, None, None,
            f"the comb stands out (z {z:.3g}) but the tiles at its place hold only {distinct} "
            f"different pictures, of at least {MIN_DISTINCT} needed: a repeated tile has the same "
            "coefficients each time, which is no JPEG's comb",
            distinct=distinct,
        )  # fmt: skip
    col_margin, row_margin = read_margins(score, row, col)
    col_known, row_known = col_margin >= MARGIN_FIND, row_margin >= MARGIN_FIND
    if not (col_known or row_known):
        return CombGrid(
            False, True, z, BAR, tiles, None, None,
            f"the comb stands out (z {z:.3g}) but neither the column nor the row stands "
            f"{MARGIN_FIND:g} spreads over the other places in its line (margins "
            f"{col_margin:.2g} and {row_margin:.2g}), so the place is not known in either",
            col_margin, row_margin, distinct,
        )  # fmt: skip
    return CombGrid(
        True, True, z, BAR, tiles, row if row_known else None, col if col_known else None, None,
        col_margin, row_margin, distinct,
    )  # fmt: skip
