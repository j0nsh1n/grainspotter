"""Steps between flat bands (`banding`).

Banding is a staircase of flat areas a few levels apart: the border of a band is a straight step
between two flat areas, and the next border lies further across the band, with a step of the same
sign and about the same height. A picture of the scene alone seldom has two such steps in a row.

Cells and windows. The brightness (8-bit levels, 255 / white times the file's luma) is cut into
cells, the means of q x q pixels, and windows of n x n cells are taken at every second cell. The
three sizes (q, n) = (2, 8), (2, 16) and (4, 16) give windows of 16, 32 and 64 pixels. A window that
holds an invalid, pinned or piled pixel is left out: such a pixel is never evidence.

The fit. Write w for the window's cells less their mean, as a vector of n^2 numbers. The templates
have a mean of 0 and a length of 1: t_k, a step through the middle in 12 directions (angles
k pi / 12, a ramp one cell wide, so the cells either side of the border keep their sign), and p_x,
p_y, a plane that slopes along the columns and along the rows. Then

    gain = max_k (w . t_k)^2 - (w . p_x)^2 - (w . p_y)^2        T = gain / s^2

The step is the best of the 12; what a plane through the window explains is taken off, so a smooth
slope does not look like a step. The height of the step is h = 2 (w . t_k) mean|t_k|, which for a
step of height h between two flat halves gives h, and its sign says which side is brighter.

The noise s^2, per cell, is the largest of three numbers:
    1. what the step leaves over, |w|^2 - (w . t_k)^2 spread over n^2 - 2 cells;
    2. what rounding alone leaves, step^2 x (sum of the squared channel weights) / 12 / q^2, with
       step the stored step in levels (the weights are 1 for one channel);
    3. the long-range value: the leftover of the step cut into 4 x 4 blocks of cells, the variance
       of a block mean times the cells in a block (so smoothed grain, whose variance lies in the
       long waves, does not look like steps), over 14 numbers.
For white noise T passes 25 only when an independent normal value passes 5 (sqrt(25)). For an
upright step of 1 level over grain of 1 level (s^2 = 1/4 x (1 + 1/12)) in a window of 16 x 16 cells
T = 256 x (1 - 3/4 x 256 / 255) / (1 + 1/12) = 58.4, which tests/test_banding.py works out.

A place counts when T > 25, the fitted step is 0.1 to 6 levels, and the slope left inside the two
halves is under half of the step's (a staircase's flat halves are flat; a ramp's are not). The lower
end keeps out the steps of 16-bit storage (1/257 level), which every clean gradient has and nobody
sees. A place is a BAND border only when a second place of the same size has the same sign, a like
height (ratio 0.6 to 1.67) and a like direction (cosine over 0.8) 8 to 256 pixels further across the
band, within 6 + a quarter of that distance of the line across the band and in a 16 x 16 square that
the line runs through. One faint edge of the scene has no such partner.

The reading is the share of the picture's valid pixels that lie within 16 pixels (a square) of a
band border; 0 when there is none. `reference_has_it` and `banding_added` are in
banding_reference.py.
"""

from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from noise_analyzer.image import LUMA_WEIGHTS, WorkingImage
from noise_analyzer.result import Check, Result

NAME = "banding"
# The directions of the step, the sizes (cell side q, cells n) and the stride between windows.
DIRECTIONS = 12
ANGLES = np.arange(DIRECTIONS) * np.pi / DIRECTIONS
SIZES = ((2, 8), (2, 16), (4, 16))
STRIDE = 2
# The size the checks speak of: windows of 32 pixels.
CHECK_SIZE = 1
CHECK_PIXELS = 32
# T a place must pass; the smallest and the largest step (levels) and the largest slope left in
# the halves.
LIMIT = 25.0
MIN_STEP = 0.1
MAX_STEP = 6.0
INNER = 0.5
# Cells in a block of the long-range value and the numbers left after the step is cut into blocks.
BLOCKS = 4
BLOCK_NUMBERS = BLOCKS * BLOCKS - 2
# A partner lies this far across the band (pixels), and within 6 + a quarter of that distance of
# the line across the band, in a BIN x BIN square that the line runs through.
NEAR = (8, 256)
PROBE = 4
BIN = 16
LATERAL = (6.0, 0.25)
LIKE_DIRECTION = 0.8
LIKE_HEIGHT = (0.6, 1.67)
# A pixel counts as beside a border when it lies within this many pixels (a square) of one.
REACH = 16
# The step the check `bands_would_show` asks for (levels of 255) and the share of windows that must
# show it.
SHOW_STEP = 1.0
SHOW_SHARE = 0.5
# Valid windows needed, as a share of the windows of 32 pixels.
VALID_SHARE = 0.5
# Borders listed in the report, evenly spread.
MAX_LISTED = 1000
# The step used for rounding when the picture has no stored step (float data), as levels of a
# 16-bit file: the finest grid a stored picture has.
FINEST_STEP = 1 / 65535

RULE = (
    "windows of 16, 32 and 64 pixels (cells of 2 x 2 or 4 x 4 pixels) hold a step through the "
    "middle in 12 directions against a plane; T = (the step's squared fit less the plane's) over "
    "the leftover per cell, which is at least the rounding of the stored values and at least the "
    "long-range value of 4 x 4 blocks of the window; a place counts when T > 25, the fitted step "
    "is 0.1 to 6 levels of 255 and the slope left inside its halves is under half the step; it is "
    "a band border only when a place of the same size 8 to 256 pixels across the band has the same "
    "sign, a height of 0.6 to 1.67 times as much and a direction with a cosine over 0.8; the "
    "reading is the share of valid pixels within 16 pixels of a band border"
)

BLIND_SPOTS = (
    "bands narrower than 8 pixels are not seen: a border needs a partner 8 pixels or more away",
    "steps under the grain are not found: on 20 new made pictures 94% of the borders of 1 level "
    "were found without grain, 82% over grain of 0.5 levels, 58% over 1 level and 8% over 2 levels "
    "(steps of 2 levels: 79% over grain of 2 levels). Where 1-level steps cross busy detail, only "
    "3% were found. A reading of 0 over grain is not a clean picture",
    "bands in one colour channel only, that hardly move the brightness, are not seen: the "
    "reading follows the weighted sum of the channels (0.2126, 0.7152, 0.0722)",
    "two flat fills a few levels apart, drawn on purpose, with a third beside them look like "
    "bands: the scene's own staircase is read as banding. So are faint edges of the scene that "
    "happen to follow each other: 4 of 80 new made pictures without bands had a reading above 0, "
    "of at most 0.8% of the picture",
    "steps over about 7 levels are left out as edges of the scene, so a coarse staircase is "
    "missed, and a step of 6 to 7 levels reads up to a level too low; "
    "steps under 0.1 level are left out as the storage of a 12-bit or 16-bit picture",
    "strongly curved or wavy bands are missed: a place needs a straight step across 16 to 64 "
    "pixels, and a border that bends within its window leaves its halves sloped",
    "steps blurred by enlarging or by a video codec are found less: a window needs the step to "
    "come within about one cell, and the halves flat",
    "windows with an invalid, pinned or piled pixel are left out, so a band that runs only "
    "through such places is not counted; the check band_windows_valid says how many are left",
)


@dataclass(frozen=True)
class Borders:
    """The places where a step beat a slope, in the order of the sizes and then of the rows.

    `top` and `left` are the window's first pixel, `size` its side in pixels, `which` the index of
    its size in SIZES. `height` is the step in 8-bit levels (signed: positive when the side towards
    `angle` is brighter), `angle` the direction across the border in radians from the columns axis
    towards the rows, `statistic` the T of the place. `paired` says that a partner was found, and
    `partner` its distance across the band in pixels (NaN when none).
    """

    top: np.ndarray
    left: np.ndarray
    size: np.ndarray
    which: np.ndarray
    height: np.ndarray
    angle: np.ndarray
    statistic: np.ndarray
    paired: np.ndarray
    partner: np.ndarray

    def __len__(self) -> int:
        return int(self.top.size)

    @property
    def centre_row(self) -> np.ndarray:
        return self.top + self.size // 2

    @property
    def centre_column(self) -> np.ndarray:
        return self.left + self.size // 2

    def where(self, keep: np.ndarray) -> "Borders":
        return Borders(*(getattr(self, f)[keep] for f in _FIELDS))


_FIELDS = (
    "top", "left", "size", "which", "height", "angle", "statistic", "paired", "partner",
)  # fmt: skip


def empty_borders() -> Borders:
    ints = np.zeros(0, dtype=np.int64)
    floats = np.zeros(0)
    return Borders(ints, ints, ints, ints, floats, floats, floats, np.zeros(0, bool), floats)


@dataclass(frozen=True)
class Banding:
    """The borders found in one picture, and what the checks need to know about its windows.

    `borders` holds every place that passed the rule, `paired` marking the band borders.
    `windows` is the number of windows of 32 pixels that fit, `free_windows` those of them with no
    invalid, pinned or piled pixel, `show_height` the step in 8-bit levels at which each free window
    would reach T = 25 (`_step_that_would_show`). `anywhere` says a window of some size fits and
    `anywhere_free` that one of them is free of such pixels. `factor` turns file units to 8-bit
    levels and `levels_known` says whether levels mean anything for this picture.
    """

    borders: Borders
    shape: tuple[int, int]
    valid_pixels: int
    windows: int
    free_windows: int
    show_height: np.ndarray
    anywhere: bool
    anywhere_free: bool
    factor: float
    levels_known: bool
    rounding_step: float

    @property
    def marked(self) -> Borders:
        return self.borders.where(self.borders.paired)


@cache
def templates(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The 12 step templates, the 2 plane templates (rows of n^2 numbers each, length 1, mean 0),
    the mean |step template| of each direction and the slope templates of each half (the position
    along the step's direction less the mean |position| of its side) with their squared lengths."""
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    along = np.stack([x * np.cos(a) + y * np.sin(a) for a in ANGLES]).reshape(DIRECTIONS, -1)
    steps = np.clip(along / 0.5, -1.0, 1.0)
    steps -= steps.mean(axis=1, keepdims=True)
    steps /= np.sqrt((steps * steps).sum(axis=1, keepdims=True))
    planes = np.stack([(x / np.sqrt((x * x).sum())).ravel(), (y / np.sqrt((y * y).sum())).ravel()])
    inner = along - np.sign(along) * np.abs(along).mean(axis=1, keepdims=True)
    return steps, planes, np.abs(steps).mean(axis=1), inner, (inner * inner).sum(axis=1)


@cache
def _blocks(n: int) -> np.ndarray:
    """(n^2, 16): the means over the 4 x 4 blocks of the window."""
    side = n // BLOCKS
    out = np.zeros((n * n, BLOCKS * BLOCKS))
    for i in range(BLOCKS):
        for j in range(BLOCKS):
            m = np.zeros((n, n))
            m[i * side : (i + 1) * side, j * side : (j + 1) * side] = 1 / side / side
            out[:, BLOCKS * i + j] = m.ravel()
    return out


def unit_gain(n: int) -> float:
    """The gain of an upright step of height 1 (cells of -1/2 and +1/2) in a window of n x n cells:
    n^2 / 4 x (1 - 3/4 x n^2 / (n^2 - 1))."""
    steps, planes, _, _, _ = templates(n)
    c = np.arange(n) - (n - 1) / 2
    w = 0.5 * np.sign(np.meshgrid(c, c)[0]).ravel()
    return float((w @ steps[0]) ** 2 - ((planes @ w) ** 2).sum())


def cell_means(a: np.ndarray, q: int) -> np.ndarray:
    """The means of q x q blocks of `a`; the rows and columns beyond the last whole block go."""
    h, w = (v // q * q for v in a.shape)
    return a[:h, :w].reshape(h // q, q, w // q, q).mean(axis=(1, 3))


def cells_with(bad: np.ndarray, q: int) -> np.ndarray:
    """The q x q blocks of `bad` that hold a flagged pixel."""
    h, w = (v // q * q for v in bad.shape)
    return bad[:h, :w].reshape(h // q, q, w // q, q).any(axis=(1, 3))


def window_counts(flags: np.ndarray, n: int, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """How many flagged cells each window of n x n cells holds, for the windows starting at
    `rows` x `columns` (a summed-area table, so the work does not grow with n)."""
    table = np.zeros((flags.shape[0] + 1, flags.shape[1] + 1), dtype=np.int32)
    table[1:, 1:] = flags.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    r, c = rows[:, None], columns[None, :]
    return table[r + n, c + n] - table[r, c + n] - table[r + n, c] + table[r, c]


@dataclass(frozen=True)
class _Places:
    row: np.ndarray
    column: np.ndarray
    height: np.ndarray
    k: np.ndarray
    statistic: np.ndarray
    show: np.ndarray
    windows: int
    free: int


def _scan(cells: np.ndarray, bad: np.ndarray, q: int, n: int, floor: float, show: bool) -> _Places:
    """The places of one size whose step beats a slope, as the module text says.

    `row` and `column` are the window's first cell. With `show` the step at which T would reach
    LIMIT is also worked out for every window free of flagged cells, from what a plane leaves over
    (NaN for the others; one row per row of windows)."""
    steps, planes, mean_abs, inner, inner_ss = templates(n)
    blocks = _blocks(n)
    plane_blocks = planes @ blocks
    nn = n * n
    side = (n // BLOCKS) ** 2
    height, width = cells.shape
    rows = np.arange(0, height - n + 1, STRIDE)
    columns = np.arange(0, width - n + 1, STRIDE)
    if rows.size == 0 or columns.size == 0:
        return _Places(*(np.zeros(0) for _ in range(5)), np.zeros((0, 0)), 0, 0)
    free = window_counts(bad, n, rows, columns) == 0
    views = np.lib.stride_tricks.sliding_window_view(cells, (n, n))[::STRIDE, ::STRIDE]
    unit = unit_gain(n)
    found: list[tuple[np.ndarray, ...]] = []
    shows = np.full(free.shape if show else (0, 0), np.nan)
    for r in range(rows.size):
        if not free[r].any():
            continue
        w = views[r][free[r]].reshape(-1, nn)
        w = w - w.mean(axis=1, keepdims=True)
        total = (w * w).sum(axis=1)
        a = w @ steps.T
        b = w @ planes.T
        k = np.abs(a).argmax(axis=1)
        ak = a[np.arange(k.size), k]
        slope = (b * b).sum(axis=1)
        gain = ak**2 - slope
        s2 = np.maximum(np.maximum(total - ak**2, 0.0) / (nn - 2), floor)
        if show:
            z = w @ blocks - b @ plane_blocks
            long = side * (z * z).sum(axis=1) / BLOCK_NUMBERS
            own = np.maximum(np.maximum((total - slope) / (nn - 2), floor), long)
            shows[r, free[r]] = np.sqrt(LIMIT * own / unit)
        go = np.flatnonzero(gain / s2 > LIMIT)
        if not go.size:
            continue
        kg = k[go]
        e = w[go] - ak[go, None] * steps[kg]
        z = e @ blocks
        long = side * (z * z).sum(axis=1) / BLOCK_NUMBERS
        t = gain[go] / np.maximum(s2[go], long)
        h = 2 * ak[go] * mean_abs[kg]
        left_in = (w[go] * inner[kg]).sum(axis=1) / inner_ss[kg] * n / 2 / h
        size = np.abs(h)
        ok = (t > LIMIT) & (size >= MIN_STEP) & (size <= MAX_STEP) & (np.abs(left_in) < INNER)
        if not ok.any():
            continue
        columns_at = np.flatnonzero(free[r])[go[ok]] * STRIDE
        found.append((np.full(ok.sum(), r * STRIDE), columns_at, h[ok], kg[ok], t[ok]))
    if found:
        row, column, height_of, k_of, t_of = (
            np.concatenate(part) for part in zip(*found, strict=True)
        )
    else:
        row = column = k_of = np.zeros(0, dtype=np.int64)
        height_of = t_of = np.zeros(0)
    return _Places(
        row,
        column,
        height_of,
        k_of,
        t_of,
        shows,
        rows.size * columns.size,
        int(free.sum()),
    )


def _step_that_would_show(own: np.ndarray, marked: Borders) -> np.ndarray:
    """The step in 8-bit levels at which T would reach LIMIT in each window of 32 pixels that is
    free of flagged pixels. `own` is that step from what a plane leaves over in the window. Bands
    are part of that leftover, so a clean staircase would pass for grain. Where a band border of
    height h and statistic T lies within REACH pixels of the window's middle, T grows with h^2, so
    a step of |h| sqrt(LIMIT / T) would have shown there; the smaller of the two counts."""
    seen = np.full(own.shape, np.inf)
    apart = STRIDE * SIZES[CHECK_SIZE][0]
    row, column = (
        np.clip(np.rint((centre - CHECK_PIXELS / 2) / apart).astype(np.int64), 0, size - 1)
        for centre, size in zip((marked.centre_row, marked.centre_column), own.shape, strict=True)
    )
    np.minimum.at(seen, (row, column), np.abs(marked.height) * np.sqrt(LIMIT / marked.statistic))
    for axis in (0, 1):
        reach = min(REACH // apart, own.shape[axis] - 1)
        padding = [(reach, reach) if a == axis else (0, 0) for a in (0, 1)]
        padded = np.pad(seen, padding, constant_values=np.inf)
        seen = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=axis).min(-1)
    return np.minimum(own, seen)[~np.isnan(own)]


def _partners(
    row: np.ndarray, column: np.ndarray, normal: np.ndarray, height: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each place (its centre in pixels, the unit vector across its border towards the
    brighter side, its height) whether another place of the list is a partner, and how far across
    the band the nearest found one lies (NaN when none).

    A partner lies within 6 + a quarter of the distance of the line across the band at NEAR[0] to
    NEAR[1] pixels, with a direction whose cosine is over LIKE_DIRECTION and a height of LIKE_HEIGHT
    times this one's. The search probes the line across the band every PROBE pixels to both
    sides, and looks at the places that share the BIN x BIN square of each probe."""
    n = row.size
    found = np.zeros(n, dtype=bool)
    distance = np.full(n, np.nan)
    if n < 2:
        return found, distance
    pos = np.stack([row, column], axis=1)
    big = np.abs(height)
    squares = np.floor(pos / BIN).astype(np.int64)
    span = int(squares.max()) + NEAR[1] // BIN + 2
    key = squares[:, 0] * span + squares[:, 1]
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    for d in range(NEAR[0], NEAR[1] + 1, PROBE):
        for sign in (1, -1):
            todo = np.flatnonzero(~found)
            if not todo.size:
                return found, distance
            spot = np.floor((pos[todo] + sign * d * normal[todo]) / BIN).astype(np.int64)
            inside = (spot >= 0).all(axis=1) & (spot <= span - 1).all(axis=1)
            todo, spot = todo[inside], spot[inside]
            probe = spot[:, 0] * span + spot[:, 1]
            lo = np.searchsorted(sorted_key, probe, side="left")
            count = np.searchsorted(sorted_key, probe, side="right") - lo
            for extra in range(int(count.max(initial=0))):
                use = (count > extra) & ~found[todo]
                i, j = todo[use], order[lo[use] + extra]
                v = pos[j] - pos[i]
                across = np.abs((v * normal[i]).sum(axis=1))
                along = np.abs(v[:, 0] * normal[i, 1] - v[:, 1] * normal[i, 0])
                ratio = big[i] / big[j]
                ok = (
                    (across >= NEAR[0])
                    & (across <= NEAR[1])
                    & (along <= LATERAL[0] + LATERAL[1] * across)
                    & ((normal[i] * normal[j]).sum(axis=1) > LIKE_DIRECTION)
                    & (ratio > LIKE_HEIGHT[0])
                    & (ratio < LIKE_HEIGHT[1])
                )
                found[i[ok]] = True
                distance[i[ok]] = across[ok]
    return found, distance


def rounding_step(image: WorkingImage) -> float:
    """What rounding alone leaves per pixel, as a variance in 8-bit levels: step^2 x the sum of the
    squared channel weights / 12. A picture with no stored step (float data) is taken at the
    finest step a stored picture has."""
    factor = 255 / image.white
    step = (image.step if image.step is not None else FINEST_STEP * image.white) * factor
    weights = float(np.sum(np.square(LUMA_WEIGHTS))) if image.channels >= 3 else 1.0
    return step * step * weights / 12


def analyze_banding(image: WorkingImage) -> Banding:
    """The borders of one picture, as the module text says."""
    factor = 255 / image.white
    levels = image.luma.astype(np.float64) * factor
    bad = image.invalid | image.at_low | image.at_high | image.piled
    variance = rounding_step(image)
    by_cell = {2: cell_means(levels, 2)}
    by_cell[4] = cell_means(by_cell[2], 2)
    bad_cell = {2: cells_with(bad, 2)}
    bad_cell[4] = cells_with(bad_cell[2], 2)
    parts: list[Borders] = []
    shows = np.zeros((0, 0))
    total = free_total = 0
    anywhere = anywhere_free = False
    for which, (q, n) in enumerate(SIZES):
        check = which == CHECK_SIZE
        places = _scan(by_cell[q], bad_cell[q], q, n, variance / q / q, check)
        height, width = by_cell[q].shape
        if height >= n and width >= n:
            anywhere = True
        if check:
            shows, total, free_total = places.show, places.windows, places.free
        anywhere_free = anywhere_free or places.free > 0
        if not places.row.size:
            continue
        size = np.full(places.row.size, q * n)
        top, left = places.row * q, places.column * q
        angle = ANGLES[places.k]
        normal = np.stack([np.sin(angle), np.cos(angle)], axis=1) * np.sign(places.height)[:, None]
        paired, partner = _partners(
            (top + size // 2).astype(float), (left + size // 2).astype(float), normal, places.height
        )
        parts.append(
            Borders(
                top,
                left,
                size,
                np.full(size.size, which),
                places.height,
                angle,
                places.statistic,
                paired,
                partner,
            )
        )
    borders = (
        Borders(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))
        if parts
        else empty_borders()
    )
    if shows.size:
        shows = _step_that_would_show(shows, borders.where(borders.paired))
    return Banding(
        borders,
        (image.height, image.width),
        int(np.count_nonzero(~image.invalid)),
        total,
        free_total,
        shows,
        anywhere,
        anywhere_free,
        factor,
        not (image.white_assumed and image.above_white),
        variance,
    )


def share_beside(
    borders: Borders, shape: tuple[int, int], valid: np.ndarray, reach: int = REACH
) -> float:
    """The share of the valid pixels that lie within `reach` pixels (a square) of a border's
    centre; 0 when there is no valid pixel."""
    count = int(np.count_nonzero(valid))
    if not count or not len(borders):
        return 0.0
    mask = np.zeros(shape, dtype=bool)
    mask[
        np.clip(borders.centre_row, 0, shape[0] - 1),
        np.clip(borders.centre_column, 0, shape[1] - 1),
    ] = True
    side = 2 * reach + 1
    table = np.zeros((shape[0] + side, shape[1] + side), dtype=np.int32)
    table[reach + 1 : reach + 1 + shape[0], reach + 1 : reach + 1 + shape[1]] = mask
    table = table.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    near = (
        table[side : side + shape[0], side : side + shape[1]]
        - table[: shape[0], side : side + shape[1]]
        - table[side : side + shape[0], : shape[1]]
        + table[: shape[0], : shape[1]]
    ) > 0
    return float(np.count_nonzero(near & valid)) / count


def band_checks(found: Banding) -> tuple[Check, ...]:
    """`band_windows_valid`: at least half of the windows of 32 pixels hold no invalid, pinned or
    piled pixel. `bands_would_show`: for each of those windows the step at which T would reach
    25 (`_step_that_would_show`); the check fails when under half of the windows would show a step
    of 1 level."""
    valid_share = found.free_windows / found.windows if found.windows else 0.0
    valid = Check(
        "band_windows_valid",
        found.windows > 0 and valid_share >= VALID_SHARE,
        f"{found.free_windows} of the {found.windows} windows of {CHECK_PIXELS} pixels hold no "
        "invalid, pinned or piled pixel; windows that do are left out, and half of them are wanted",
        valid_share if found.windows else None,
    )
    shows = found.show_height
    if not shows.size or not found.levels_known:
        why = (
            "no window of 32 pixels is free of invalid, pinned or piled pixels"
            if not shows.size
            else "the full scale is not known, so a step in levels cannot be judged"
        )
        return valid, Check("bands_would_show", False, why)
    seen = float(np.mean(shows <= SHOW_STEP))
    median = float(np.median(shows))
    return valid, Check(
        "bands_would_show",
        seen >= SHOW_SHARE,
        f"a step of {SHOW_STEP:g} level would show in {seen:.0%} of the windows of {CHECK_PIXELS} "
        f"pixels (half are wanted); the median step that would reach T = {LIMIT:g} there is "
        f"{median:.2g} levels, from what a plane leaves over in each window or from a band found "
        "there",
        seen,
    )


def _levels(value: float, found: Banding) -> float | None:
    return value if found.levels_known else None


def band_details(found: Banding) -> dict[str, float | int | str | None]:
    """The numbers the reading and the report block share."""
    marked = found.marked
    shows = found.show_height
    return {
        "places_before_the_partner_rule": len(found.borders),
        "places_marked": len(marked),
        "median_step_in_8bit_levels": (
            _levels(float(np.median(np.abs(marked.height))), found) if len(marked) else None
        ),
        "median_distance_between_partners_in_pixels": (
            float(np.nanmedian(marked.partner)) if len(marked) else None
        ),
        "windows_32px": found.windows,
        "windows_32px_free_of_invalid_pinned_piled": found.free_windows,
        "median_step_that_would_show_in_8bit_levels": (
            _levels(float(np.median(shows)), found) if shows.size else None
        ),
        "share_reach_in_pixels": REACH,
        "valid_pixels": found.valid_pixels,
        **{
            f"places_in_windows_of_{q * n}px": int(np.count_nonzero(found.borders.which == i))
            for i, (q, n) in enumerate(SIZES)
        },
        "rule": RULE,
    }


def no_value_reason(found: Banding) -> str | None:
    if not found.anywhere:
        return "the picture is smaller than the smallest window of 16 x 16 pixels"
    if not found.anywhere_free:
        return "every window holds an invalid, pinned or piled pixel"
    return None


def banding_reading(found: Banding, valid: np.ndarray) -> Result:
    """The reading `banding`: the share of the picture's valid pixels (`valid`) that lie within 16
    pixels of a band border, with the checks first. No value, and the reason, when no window fits or
    none is free of invalid, pinned or piled pixels."""
    checks = band_checks(found)
    details = band_details(found)
    reason = no_value_reason(found)
    if reason is not None:
        return Result(
            NAME, None, "fraction", None, checks, {**details, "reason": reason}, BLIND_SPOTS
        )
    share = share_beside(found.marked, found.shape, valid)
    return Result(NAME, share, "fraction", None, checks, details, BLIND_SPOTS)


def listed(
    borders: Borders,
    levels_known: bool,
    reference_has_it: np.ndarray | None = None,
    limit: int = MAX_LISTED,
) -> list[dict[str, Any]]:
    """At most `limit` borders, evenly spread over the list sorted by row and column (not the first
    `limit`), each with its place, height in 8-bit levels (None when levels mean nothing) and
    direction across the border in degrees. `reference_has_it` (an object array of True, False or
    None, as long as `borders`) adds that answer to each."""
    order = np.lexsort((borders.centre_column, borders.centre_row))
    if order.size > limit:
        order = order[np.linspace(0, order.size - 1, limit).astype(np.int64)]
    out = []
    for i in order:
        entry: dict[str, Any] = {
            "row": int(borders.centre_row[i]),
            "column": int(borders.centre_column[i]),
            "height_in_8bit_levels": float(borders.height[i]) if levels_known else None,
            "direction_degrees": float(np.degrees(borders.angle[i])),
            "window_pixels": int(borders.size[i]),
        }
        if reference_has_it is not None:
            entry["reference_has_it"] = reference_has_it[i]
        out.append(entry)
    return out


def banding_block(found: Banding) -> dict[str, Any]:
    """The `banding` block of the report: the borders marked, at most MAX_LISTED, evenly spread."""
    marked = found.marked
    return {
        "borders": listed(marked, found.levels_known),
        "borders_marked": len(marked),
        "borders_listed": min(len(marked), MAX_LISTED),
        "unit": "8-bit levels" if found.levels_known else None,
        "note": "each border is the centre of a window where a straight step between two flat "
        "areas has a partner of the same sign across the band; direction is the angle in degrees "
        "across the border from the columns axis towards the rows, and the height is positive "
        "when the side that direction points to is the brighter. The list is evenly spread over "
        "the places sorted by row and column",
        "rule": RULE,
    }
