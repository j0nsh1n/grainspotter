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

and the reading counts the others: the borders the test picture has and the reference lacks. The
value is the share of the test picture's valid pixels within 16 pixels of such a border.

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
    "fitted step, with the border's sign, is at least half the test picture's; the reading is the "
    "share of valid pixels within 16 pixels of a border the reference lacks"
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
def _fit_rows(which: int) -> np.ndarray:
    """(12, n^2): for each direction the weights that turn a window's cell means into the step of
    the joint fit step + plane + constant (the first row of the pseudo-inverse of the design)."""
    n = SIZES[which][1]
    c = np.arange(n) - (n - 1) / 2
    x, y = np.meshgrid(c, c)
    rows = []
    for a in ANGLES:
        step = np.clip((x * np.cos(a) + y * np.sin(a)) / 0.5, -1.0, 1.0) / 2
        design = np.column_stack([step.ravel(), x.ravel(), y.ravel(), np.ones(n * n)])
        rows.append(np.linalg.pinv(design)[0])
    return np.stack(rows)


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

    `marked` is the test picture's band borders; `tested` and `has_it` are as long and say which
    were looked at and which of those the reference has (False where not tested).
    `height_in_reference` is the fitted step of the reference in the border's direction, NaN where
    not tested. `outside` counts the borders whose window is not inside the compared area,
    `unusable` those with a pixel that has no value or a pinned reference pixel in the window.
    `gain` is the gain used.
    """

    found: Banding
    marked: Borders
    tested: np.ndarray
    has_it: np.ndarray
    height_in_reference: np.ndarray
    outside: int
    unusable: int
    gain: float

    @property
    def added(self) -> Borders:
        return self.marked.where(self.tested & ~self.has_it)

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
    has_it = np.zeros(count, dtype=bool)
    bad = _table((~usable) | limited)
    levels = _table(gain * 255.0 * x_s)
    for which, (q, n) in enumerate(SIZES):
        picked = np.flatnonzero(inside & (marked.which == which))
        if not picked.size:
            continue
        clear[picked] = _boxes(bad, top[picked], left[picked], q * n) == 0
        picked = picked[clear[picked]]
        weights = _fit_rows(which)
        offsets = q * np.arange(n)
        for start in range(0, picked.size, _CHUNK):
            part = picked[start : start + _CHUNK]
            r = (top[part, None] + offsets)[:, :, None]
            c = (left[part, None] + offsets)[:, None, :]
            cells = _boxes(levels, r, c, q) / (q * q)
            k = np.rint(marked.angle[part] / (np.pi / len(ANGLES))).astype(np.int64)
            height[part] = (cells.reshape(part.size, -1) * weights[k]).sum(axis=1)
    tested = inside & clear
    seen = np.sign(marked.height[tested]) * height[tested]
    has_it[tested] = seen >= HAS_SHARE * np.abs(marked.height[tested])
    return BandingAdded(
        found,
        marked,
        tested,
        has_it,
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
    checks = (*checks, *band_checks(alone))
    marked = found.marked
    tested = int(np.count_nonzero(found.tested))
    added = found.added
    details: dict[str, float | int | str | None] = {
        "places_marked_in_the_test_picture_alone": len(marked),
        "borders_tested": tested,
        "borders_the_reference_has": found.in_reference,
        "borders_the_reference_lacks": len(added),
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
    reference has it (null where it was not tested)."""
    flags = np.full(len(found.marked), None, dtype=object)
    flags[found.tested] = found.has_it[found.tested]
    return {
        "borders": listed(found.marked, found.found.levels_known, flags, MAX_LISTED),
        "borders_marked": len(found.marked),
        "borders_listed": min(len(found.marked), MAX_LISTED),
        "borders_the_reference_has": found.in_reference,
        "borders_the_reference_lacks": len(found.added),
        "not_tested": found.outside + found.unusable,
        "gain_used": found.gain,
        "rule": RULE,
        "note": "band borders of the test picture read alone, each with whether the reference has "
        "a step of at least half its height, with its sign, at the same place (reference_has_it); "
        "null where the border could not be tested. A reference that was blurred or enlarged has "
        "lower steps than the test picture's and lacks some it should have",
    }
