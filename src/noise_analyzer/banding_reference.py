"""Band borders of the test picture that its reference does not have (`banding_added`).

A reference with bands of its own (a gradient quantised to few levels) shows the same borders as
a test picture that kept them, so the single picture's reading cannot tell a staircase the test
picture made from one it was given. Take the borders of the test picture read alone (`banding`:
a step with a partner across the band), and look at the same window in the reference moved to the
test picture's place and scaled by the gain g. Write h for the border's step and s for its sign.
The window of n x n cells is fitted by step (in the border's direction) + plane + constant, all
together by least squares, so a smooth slope gives a step of 0 and a staircase gives its height.
Call the fitted step h_x. The border is in the reference when

    s h_x >= h / 2

Grain in the reference moves h_x, so a step under half is not yet a missing one, and in heavy grain
a step over half may be the grain's. The standard error
of h_x is e = s_x |w|, with w the weights that turn the cells into h_x and s_x^2 the variance of a
cell: what the fit leaves over, spread over n^2 - 4 cells, or the long-range value as in `banding`
(the leftover's 4 x 4 block means, over 16 - 4 numbers) when that is larger. The reference lacks the
border when

    s h_x + SURE e < h / 2

and the borders in between are not decided. Nor is any border with h < 2 SURE e: a step of 0 and one
of h then lie less than SURE errors from the limit h / 2 on either side, and the reference's grain
alone would say which. The test picture's own grain matters too: a border
passes `banding` at a step of about 5 standard errors, often because its grain made the step look
higher. Measure steps in standard errors and say the test picture's step reads 5 where the true one
is 4. A reference with the same step and the same grain reads under h / 2 = 2.5 when its own error
is below -1.5, one time in 15; with SURE = 1.5 the error must be below -3, one time in 740. A
reference with the same grain and no step passes for lacking the border when its error is below
2.5 - 1.5 = 1: five times in six at this faintest step, and more often at every higher one.

The reading counts the borders the reference lacks. The value is the share of the test picture's
valid pixels within 16 pixels of such a border.

A border is tested only when its window lies inside the compared area, holds no pixel without a
value in either picture, and the reference holds no pinned or piled pixel there (a pinned
reference is flat by the clipping and would lack every step). The rest are counted as not tested.
"""

from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from noise_analyzer.banding import (
    ANGLES,
    BLIND_SPOTS,
    BLOCKS,
    MAX_LISTED,
    SIZES,
    Banding,
    Borders,
    band_checks,
    listed,
    no_value_reason,
    share_beside,
)
from noise_analyzer.result import Check, Result

BANDING_ADDED_NAME = "banding_added"
# The step of the reference must be at least this share of the test picture's, with its sign.
HAS_SHARE = 0.5
# Standard errors of the reference's step that must still leave it under that share, and the share
# of the valid pixels that may lie beside borders not decided alone.
SURE = 1.5
MAX_UNDECIDED = 0.01
# Windows handled at a time: 2000 windows of 16 x 16 cells hold 4 MB of 8-byte numbers per plane.
_CHUNK = 2000

BANDING_NO_SHIFT = (
    "the shift could not be read along both axes, so the reference was not moved to the test "
    "picture's place and its own bands stay in the difference"
)

RULE = (
    "the band borders of the test picture read alone (banding), each looked at in the same window "
    "of the reference moved to the test picture's place and scaled by the gain: step, plane and "
    "constant fitted together over the window's cells; the border is the reference's too when its "
    "fitted step, with the border's sign, is at least half the test picture's, and the reference "
    "lacks it when that step plus 1.5 of its standard errors is under half; the borders between, "
    "and those where the test picture's step is under 3 of these errors, "
    "are not decided; the reading is the share of valid pixels within 16 pixels of a border the "
    "reference lacks"
)

BANDING_ADDED_BLIND_SPOTS = (
    *BLIND_SPOTS,
    "a band border that the reference has and the test picture lost (smoothed or dithered away) is "
    "not counted: only the test picture's own borders are looked at",
    "a border whose window is not inside the compared area, holds a pixel with no value, or lies "
    "where the reference has a pinned or piled pixel is not tested; their number is in the details",
    "a reference whose steps are blurred or half the height (an enlarged one, a video codec) lacks "
    "a border the test picture keeps, so the border counts as added",
    "a shift or a resampling error that moves the reference by more than a cell leaves its steps "
    "off the window, and a border of both pictures then counts as added",
)


@cache
def _fits(which: int) -> tuple[np.ndarray, np.ndarray]:
    """For each direction the design of the joint fit step + plane + constant (12, n^2, 4) and its
    pseudo-inverse (12, 4, n^2), whose first row turns a window's cell means into the step."""
    n = SIZES[which][1]
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    designs = []
    for a in ANGLES:
        step = np.clip((x * np.cos(a) + y * np.sin(a)) / 0.5, -1.0, 1.0) / 2
        designs.append(np.column_stack([step.ravel(), x.ravel(), y.ravel(), np.ones(n * n)]))
    design = np.stack(designs)
    return design, np.linalg.pinv(design)


def _steps(cells: np.ndarray, which: int, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fitted step of each window (rows of n^2 cell means) in its direction `k`, and the step's
    standard error."""
    q, n = SIZES[which]
    design, inverse = _fits(which)
    height, error = np.zeros(k.size), np.zeros(k.size)
    side = n // BLOCKS
    for direction in np.unique(k):
        here = k == direction
        fit = cells[here] @ inverse[direction].T
        left = cells[here] - fit @ design[direction].T
        blocks = left.reshape(-1, BLOCKS, side, BLOCKS, side).mean(axis=(2, 4))
        variance = np.maximum(
            (left * left).sum(axis=1) / (n * n - 4),
            side * side * (blocks * blocks).sum(axis=(1, 2)) / (BLOCKS * BLOCKS - 4),
        )
        height[here] = fit[:, 0]
        error[here] = np.sqrt(variance * (inverse[direction][0] ** 2).sum())
    return height, error


def _table(a: np.ndarray) -> np.ndarray:
    """The summed-area table of `a`, one row and column larger."""
    table = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    table[1:, 1:] = a.cumsum(axis=0, dtype=np.float64).cumsum(axis=1, dtype=np.float64)
    return table


def _boxes(table: np.ndarray, top: np.ndarray, left: np.ndarray, side: int) -> np.ndarray:
    """The sums over the boxes of `side` x `side`, whose first pixels are `top` and `left` (arrays
    that broadcast to the shape of the result)."""
    return (
        table[top + side, left + side]
        - table[top, left + side]
        - table[top + side, left]
        + table[top, left]
    )


@dataclass(frozen=True)
class BandingAdded:
    """The borders of the test picture against the reference.

    `marked` is the test picture's band borders; `tested`, `has_it` and `lacks_it` are as long and
    say which were looked at, which of those the reference has and which it lacks (both False where
    not tested or not decided).
    `height_in_reference` is the fitted step of the reference in the border's direction, NaN where
    not tested. `outside` counts the borders whose window is not inside the compared area,
    `unusable` those with a pixel that has no value or a pinned reference pixel in the window.
    `gain` is the gain used.
    """

    found: Banding
    marked: Borders
    tested: np.ndarray
    has_it: np.ndarray
    lacks_it: np.ndarray
    height_in_reference: np.ndarray
    outside: int
    unusable: int
    gain: float

    @property
    def added(self) -> Borders:
        return self.marked.where(self.lacks_it)

    @property
    def undecided(self) -> np.ndarray:
        return self.tested & ~self.has_it & ~self.lacks_it

    @property
    def in_reference(self) -> int:
        return int(np.count_nonzero(self.tested & self.has_it))


def banding_added(
    found: Banding,
    x_s: np.ndarray,
    usable: np.ndarray,
    limited: np.ndarray,
    gain: float,
    row0: int,
    column0: int,
) -> BandingAdded:
    """Looks up the borders of the test picture in the reference.

    `x_s` is the reference moved to the test picture's place, on the scale where full scale is 1;
    `usable` marks the pixels that hold a value in both pictures and `limited` those where the
    reference sits at a limit or piles up; all of the compared area, whose first pixel is the test
    picture's (`row0`, `column0`)."""
    marked = found.marked
    count = len(marked)
    rows, columns = x_s.shape
    top, left, size = marked.top - row0, marked.left - column0, marked.size
    inside = (top >= 0) & (left >= 0) & (top + size <= rows) & (left + size <= columns)
    clear = np.zeros(count, dtype=bool)
    height = np.full(count, np.nan)
    error = np.zeros(count)
    has_it = np.zeros(count, dtype=bool)
    lacks_it = np.zeros(count, dtype=bool)
    bad = _table((~usable) | limited)
    levels = _table(gain * 255.0 * x_s)
    for which, (q, n) in enumerate(SIZES):
        picked = np.flatnonzero(inside & (marked.which == which))
        if not picked.size:
            continue
        clear[picked] = _boxes(bad, top[picked], left[picked], q * n) == 0
        picked = picked[clear[picked]]
        offsets = q * np.arange(n)
        for start in range(0, picked.size, _CHUNK):
            part = picked[start : start + _CHUNK]
            r = (top[part, None] + offsets)[:, :, None]
            c = (left[part, None] + offsets)[:, None, :]
            cells = _boxes(levels, r, c, q) / (q * q)
            k = np.rint(marked.angle[part] / (np.pi / len(ANGLES))).astype(np.int64)
            height[part], error[part] = _steps(cells.reshape(part.size, -1), which, k)
    tested = inside & clear
    seen = np.sign(marked.height[tested]) * height[tested]
    wanted = HAS_SHARE * np.abs(marked.height[tested])
    clear_enough = np.abs(marked.height[tested]) >= 2 * SURE * error[tested]
    has_it[tested] = clear_enough & (seen >= wanted)
    lacks_it[tested] = clear_enough & (seen + SURE * error[tested] < wanted)
    return BandingAdded(
        found,
        marked,
        tested,
        has_it,
        lacks_it,
        height,
        int(np.count_nonzero(~inside)),
        int(np.count_nonzero(inside & ~clear)),
        gain,
    )


def banding_added_reading(
    found: BandingAdded | None,
    alone: Banding | None,
    checks: tuple[Check, ...],
    valid: np.ndarray | None,
    reason: str | None = None,
) -> Result:
    """The reading `banding_added`: the share of the test picture's valid pixels (`valid`) within 16
    pixels of a band border that the reference lacks, with the checks that make the difference valid
    first and those of the reading `banding`. `found` is None, and `reason` says why, when the
    reference was not moved to the test picture's place or the pictures share too few pixels: there
    is then no value."""
    if found is None or alone is None or valid is None:
        return Result(
            BANDING_ADDED_NAME,
            None,
            "fraction",
            None,
            checks,
            {"reason": reason, "rule": RULE},
            BANDING_ADDED_BLIND_SPOTS,
        )
    marked = found.marked
    decided = found.has_it | found.lacks_it
    beside_undecided = share_beside(marked.where(found.tested), alone.shape, valid) - share_beside(
        marked.where(decided), alone.shape, valid
    )
    checks = (
        *checks,
        *band_checks(alone),
        Check(
            "reference_shows_its_steps",
            beside_undecided <= MAX_UNDECIDED,
            f"{beside_undecided:.1%} of the valid pixels lie only beside borders that the "
            "reference's grain leaves open (its step is under half the test picture's but not by "
            "1.5 standard errors, or the test picture's step is under 3 of them); at most "
            f"{MAX_UNDECIDED:.0%} may",
            beside_undecided,
        ),
    )
    tested = int(np.count_nonzero(found.tested))
    added = found.added
    details: dict[str, float | int | str | None] = {
        "places_marked_in_the_test_picture_alone": len(marked),
        "borders_tested": tested,
        "borders_the_reference_has": found.in_reference,
        "borders_the_reference_lacks": len(added),
        "borders_not_decided": int(np.count_nonzero(found.undecided)),
        "not_tested": found.outside + found.unusable,
        "not_tested_outside_the_compared_area": found.outside,
        "not_tested_beside_an_unusable_pixel": found.unusable,
        "not_tested_note": (
            "a border is not tested when its window is not inside the compared area, holds a "
            "pixel with no value or lies where the reference has a pinned or piled pixel"
        ),
        "median_step_in_8bit_levels": (
            float(np.median(np.abs(added.height))) if len(added) and alone.levels_known else None
        ),
        "gain_used": found.gain,
        "share_reach_in_pixels": 16,
        "rule": RULE,
    }
    why = no_value_reason(alone)
    if why is None and len(marked) and not tested:
        why = "no band border has its window inside the compared area with a value in both pictures"
    if why is not None:
        return Result(
            BANDING_ADDED_NAME,
            None,
            "fraction",
            None,
            checks,
            {**details, "reason": why},
            BANDING_ADDED_BLIND_SPOTS,
        )
    return Result(
        BANDING_ADDED_NAME,
        share_beside(added, alone.shape, valid),
        "fraction",
        None,
        checks,
        details,
        BANDING_ADDED_BLIND_SPOTS,
    )


def banding_added_block(found: BandingAdded) -> dict[str, Any]:
    """The `banding_added` entry of the difference map: the test picture's band borders (at most
    MAX_LISTED, evenly spread over the list sorted by row and column), each with whether the
    reference has it (null where it was not tested or not decided)."""
    flags = np.full(len(found.marked), None, dtype=object)
    decided = found.has_it | found.lacks_it
    flags[decided] = found.has_it[decided]
    return {
        "borders": listed(found.marked, found.found.levels_known, flags, MAX_LISTED),
        "borders_marked": len(found.marked),
        "borders_listed": min(len(found.marked), MAX_LISTED),
        "borders_the_reference_has": found.in_reference,
        "borders_the_reference_lacks": len(found.added),
        "borders_not_decided": int(np.count_nonzero(found.undecided)),
        "not_tested": found.outside + found.unusable,
        "gain_used": found.gain,
        "rule": RULE,
        "note": "band borders of the test picture read alone, each with whether the reference has "
        "a step of at least half its height, with its sign, at the same place (reference_has_it); "
        "null where the border could not be tested or the reference's grain leaves it open. A "
        "reference that was blurred or enlarged has lower steps than the test picture's and lacks "
        "some it should have",
    }
