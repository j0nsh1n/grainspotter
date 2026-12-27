"""Strays of the test picture that its reference does not explain (`stray_pixels_not_in_reference`).

A test picture that lost detail (an enlarged one, say) has its edges softened, and the page's test
on the aligned difference y - g x_s - b reads every softened edge as an added pixel
(`stray_pixels_added`, which `fine_detail_kept` then fails). A stray pixel the test picture really
has stands out of its own neighbours AND out of the difference, and the reference does not stand
out there by as much.

Start from the stray pixels of the test picture read alone (`stray.StrayPixels`: isolated, past K x
0.9715 sigma of their own window). Write r_y for the residual of such a pixel (y less the median of
its 3 x 3), s for its sign, r_x for the same residual of x_s (the reference moved to y's place), g
for the gain used by the difference map and bar = K x 0.9715 x sigma, the sigma used there. A pixel
is kept when both hold:

    1. |r_y| - max(0, the largest s g r_x in the 3 x 3 places round it) > bar: what the true
       picture stands out by at the pixel, or next to it, is taken off, and what is left must still
       pass the bar.
    2. s r_d > bar, r_d the difference at the pixel less the median of nine pixels of it: this one
       and those LIGHT_STEPS away. The difference stands out there too, to the same side. The
       difference itself will not do: where an object or a shadow changed the brightness by 30
       levels, every difference there is off by 30, and a stray to the other side would be lost.
       The 3 x 3 round the pixel will not do either: beside a softened edge its median is off by
       the edge, which let the edges of enlarged text back in.

The places round the pixel are looked at because the enlarging softens a stray or an edge by up to
a pixel; with g negative the sign of the taken-off part is that of g r_x, which is the part of y's
own residual the reference accounts for. docs/plan.md has the measurement.

What this hides is counted, as the search of one picture does it (`stray.blind_sides`): a pixel and
side are blind when a stray of BLIND_LEVELS levels there would be missed by that search, or would be
left out by rule 1 or rule 2.

The residual of x_s at the 9 places needs x_s at the 5 x 5 places round the pixel. A pixel whose
5 x 5 is not all inside the compared area, or holds a pixel that is not usable (no value in either
picture, or within the resampling kernel's reach of a hole of the reference), is not tested, and is
counted as such. The residuals of x_s are worked out only for these 25 places of each stray, never
for the whole picture, so a picture with few strays costs next to nothing.
"""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.localmap import analyze_local
from noise_analyzer.measure import compute_bands, noise_level
from noise_analyzer.result import Check, Result
from noise_analyzer.stray import (
    BLIND_LEVELS,
    RESIDUAL_SPREAD,
    K,
    StrayPixels,
    _bell_check,
    _blind_check,
    _count_checks,
    _listed,
    _sorted_around,
    analyze_strays,
    blind_rows,
    blind_sides,
    residuals,
)

NOT_IN_REFERENCE_NAME = "stray_pixels_not_in_reference"

# The residual of x_s at the places round a pixel needs x_s this many pixels out from it each way.
REACH = 2
# The rows and columns, from the pixel's own, of the nine pixels whose median is the local change of
# brightness: wider than the edges enlarging softens, narrower than most objects and shadows. Wrong
# pixels often come at a fixed spacing. No spacing over 1 divides both 7 and 9, so at most four of
# the nine fall on such a grid and their median stays off it; with equal steps of 8 all nine did.
LIGHT_STEPS = (-7, 0, 9)
# Strays handled at a time; 25 planes of 8 bytes each stay near 20 MB.
_CHUNK = 100_000

NO_SHIFT = (
    "the shift could not be read along both axes, so the reference was not moved to the test "
    "picture's place and its own edges and strays stay in the difference"
)

HIDDEN_HERE = (
    "the search of the test picture alone would miss it, or one of the two rules would leave it out"
)

NOT_IN_REFERENCE_BLIND_SPOTS = (
    "what the test picture hides in its own texture is missed here, though the difference would "
    "show it: only the pixels that the search of the test picture alone flags are looked at, and "
    "that search needs a pixel to stand out of its own neighbours (stray_pixels_added has no such "
    "need); the check strays_would_show says how much of the picture that is",
    "overshoot tips that sharp enlarging really makes (the bright and dark rims of an edge) are "
    "not in the reference and are counted as strays when they are isolated",
    "a wrong pixel on a place where the true picture stands out to the same side by as much is "
    "left out, as the reference explains it",
    "a shift or a resampling error that moves the reference by a fraction of a pixel leaves the "
    "scene's edges in the difference, and the reference's residual is taken at the place it was "
    "moved to",
    "a star, a glint or a lone dot of the scene that the reference does not show (a detail the "
    "reference lost) stands alone like a stuck pixel; one picture cannot tell them apart",
    "the pixels within 2 of the compared area's edge, and those near an unusable pixel, are not "
    "tested; their number is in the details",
)

RULE = (
    "a stray pixel of the test picture alone (isolated, |y - median of its 3 x 3| over {k:g} x "
    f"{RESIDUAL_SPREAD} x sigma, sigma the largest of the picture's noise level, the reading of "
    "its 32 x 32 window and half a stored step) is kept when, with what the reference stands out "
    "by there taken off (the largest of g x r_x on the pixel's own side over the 3 x 3 places "
    "round it, never under 0, r_x the same residual of the reference moved to the test picture's "
    "place), its residual still passes the bar, and the aligned difference y - g x_s - b, less "
    f"the median of the nine pixels in the rows and columns {LIGHT_STEPS[0]}, {LIGHT_STEPS[1]} and "
    f"+{LIGHT_STEPS[2]} from it (the local change of brightness), "
    "passes the bar at the pixel, to the same side"
)


@dataclass(frozen=True)
class NotInReference:
    """The strays of the test picture that the reference does not explain.

    `kept` holds them (places in the test picture, residual and sigma of the search alone, in file
    units), `stands_out` how much the reference stands out there on their side, in file units, at
    the gain used (the part taken off). `alone` is how many strays the search of the test picture
    alone found; they split exactly into the kept ones, those left out because the reference
    stands out there too (`reference_too`), those left out because the difference does not
    (`difference_does_not`) and those not tested (`outside` the compared area or the 2 pixels at its
    edge, `unusable` beside a pixel that has no value).
    """

    kept: StrayPixels
    stands_out: np.ndarray
    alone: int
    reference_too: int
    difference_does_not: int
    outside: int
    unusable: int
    gain: float

    @property
    def not_tested(self) -> int:
        return self.outside + self.unusable


def strays_of(image: WorkingImage) -> StrayPixels:
    """The stray pixels of a picture read alone, as the single picture's reading finds them: for
    when `compare_all` was not given them."""
    return analyze_strays(image, noise_level(compute_bands(image), image), analyze_local(image))


def _clear(usable: np.ndarray) -> np.ndarray:
    """The pixels whose 5 x 5 places are all inside the area and usable: the ones tested."""
    out = np.zeros(usable.shape, dtype=bool)
    rows, columns = usable.shape
    if rows <= 2 * REACH or columns <= 2 * REACH:
        return out
    wide = 2 * REACH + 1
    along = usable[:, : columns - wide + 1].copy()
    for b in range(1, wide):
        along &= usable[:, b : columns - wide + 1 + b]
    both = along[: rows - wide + 1].copy()
    for a in range(1, wide):
        both &= along[a : rows - wide + 1 + a]
    out[REACH : rows - REACH, REACH : columns - REACH] = both
    return out


def _light(
    i: np.ndarray, j: np.ndarray, shape: tuple[int, int]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The nine places LIGHT_STEPS away from each pixel (`i`, `j`), the pixel's own in the middle
    of the list; a place past the area's edge is taken at the edge."""
    rows = [np.clip(i + a, 0, shape[0] - 1) for a in LIGHT_STEPS]
    columns = [np.clip(j + b, 0, shape[1] - 1) for b in LIGHT_STEPS]
    return [(a, b) for a in rows for b in columns]


def _blind(
    alone: StrayPixels,
    picture: WorkingImage,
    x_s: np.ndarray,
    difference: np.ndarray,
    usable: np.ndarray,
    centre: np.ndarray,
    gain: float,
    row0: int,
    column0: int,
) -> tuple[int | None, int, int | None]:
    """How many (pixel, side) pairs of the pixels tested here (`centre`) would hide a stray of
    BLIND_LEVELS levels, how many are left out near a limit, and how many pixels were looked at.

    A stray is hidden when the search of the test picture alone would miss it, or when one of the
    two rules would leave it out: what the reference stands out by there is taken off its height
    before the bar, and its difference has to stand over the local change of brightness."""
    if alone.blind is None or alone.sigma_map is None or not centre.any():
        return None, 0, None
    height, width = picture.luma.shape
    rows, columns = centre.shape
    counted = np.zeros((height - 2, width - 2), dtype=bool)
    inner = centre[REACH : rows - REACH, REACH : columns - REACH]
    top, left = row0 + REACH - 1, column0 + REACH - 1
    counted[top : top + inner.shape[0], left : left + inner.shape[1]] = inner
    white = picture.white
    reach = BLIND_LEVELS / 255
    known: dict[str, Any] = {"rows": None}

    def strips(chosen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For the rows `chosen`: the largest and least g r_x of the 3 x 3 places, and the
        difference less the median of its nine places with a much brighter, and a much darker,
        pixel in the middle."""
        shape = (chosen.size, width - 2)
        most, least = np.zeros(shape), np.zeros(shape)
        bright, dark = np.full(shape, np.nan), np.full(shape, np.nan)
        across = np.arange(REACH, columns - REACH)
        for n, row in enumerate(chosen):
            i = int(row) + 1 - row0
            if i < REACH or i >= rows - REACH:
                continue
            r = gain * residuals(x_s[i - 2 : i + 3])
            high, low = r.max(axis=0), r.min(axis=0)
            high = np.maximum(np.maximum(high[:-2], high[1:-1]), high[2:])
            low = np.minimum(np.minimum(low[:-2], low[1:-1]), low[2:])
            nine = _light(np.full(across.size, i), across, usable.shape)
            others = nine[:4] + nine[5:]
            held = [usable[a, b] for a, b in others]
            values = [difference[a, b] for a, b in others]
            # The pixel is the top of the nine on its own side, and so is a place with no value,
            # which counts as the pixel's own: the median is the fifth, or the fourth, of the rest.
            upper = _sorted_around(
                [np.where(h, v, np.inf) for h, v in zip(held, values, strict=True)]
            )[4]
            lower = _sorted_around(
                [np.where(h, v, -np.inf) for h, v in zip(held, values, strict=True)]
            )[3]
            middle = difference[i, across]
            here = slice(left, left + columns - 2 * REACH)
            most[n, here], least[n, here] = high, low
            bright[n, here] = middle - upper
            dark[n, here] = lower - middle
        return most, least, bright, dark

    def also_hidden(
        chosen: np.ndarray, side: float, need: np.ndarray, bar: np.ndarray
    ) -> np.ndarray:
        if known["rows"] is not chosen:
            known["rows"], known["strips"] = chosen, strips(chosen)
        most, least, bright, dark = known["strips"]
        taken = np.maximum(0.0, most if side > 0 else -least) * white
        stands = ((bright if side > 0 else dark) + reach) * white
        with np.errstate(invalid="ignore"):
            return (need - taken <= bar) | (stands <= bar)

    chosen = blind_rows(counted)
    blind, left_out = blind_sides(
        picture.luma,
        counted,
        alone.sigma_map.full(),
        alone.k,
        chosen,
        reach=reach * white,
        limits=(0.0, white),
        also_hidden=also_hidden,
    )
    looked = counted if chosen is None else counted[chosen]
    return blind, left_out, int(np.count_nonzero(looked))


def not_in_reference(
    alone: StrayPixels,
    x_s: np.ndarray,
    difference: np.ndarray,
    usable: np.ndarray,
    gain: float,
    picture: WorkingImage,
    row0: int,
    column0: int,
) -> NotInReference:
    """Splits the strays of the test picture alone by the two rules of the module text.

    `x_s` is the reference moved to the test picture's place, `difference` is y - g x_s - b and
    `usable` marks the pixels that hold one, all of the compared area whose first pixel is the test
    picture's (`row0`, `column0`), on the scale where full scale is 1. `alone` and its residuals are
    in the file units of the test picture, `picture`, whose white turns them to that scale.
    """
    rows, columns = x_s.shape
    count = alone.flagged
    white = picture.white
    i = alone.ys - row0
    j = alone.xs - column0
    inside = (i >= REACH) & (i < rows - REACH) & (j >= REACH) & (j < columns - REACH)
    centre = _clear(usable)
    tested = int(np.count_nonzero(centre))
    clear = np.zeros(count, dtype=bool)
    stands = np.zeros(count, dtype=bool)
    stand = np.zeros(count)
    side = np.where(alone.residual > 0, 1.0, -1.0)
    places = np.nonzero(inside)[0]
    for start in range(0, places.size, _CHUNK):
        part = places[start : start + _CHUNK]
        pi, pj = i[part], j[part]
        ok = centre[pi, pj]
        clear[part] = ok
        part, pi, pj = part[ok], pi[ok], pj[ok]
        if not part.size:
            continue
        around = {
            (a, b): x_s[pi + a, pj + b]
            for a in range(-REACH, REACH + 1)
            for b in range(-REACH, REACH + 1)
        }
        best = np.zeros(part.size)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                window = np.stack([around[a + u, b + v] for u in (-1, 0, 1) for v in (-1, 0, 1)])
                residual = around[a, b] - np.median(window, axis=0)
                best = np.maximum(best, side[part] * gain * residual)
        stand[part] = best
        own = difference[pi, pj]
        # A place that holds no value counts as the pixel's own, which can only lower its height.
        nine = np.stack(
            [np.where(usable[a, b], difference[a, b], own) for a, b in _light(pi, pj, usable.shape)]
        )
        out = side[part] * (own - np.median(nine, axis=0))
        stands[part] = out > alone.k * RESIDUAL_SPREAD * alone.sigma[part] / white
    looked_at = inside & clear
    seen = np.abs(alone.residual) / white
    bar = alone.k * RESIDUAL_SPREAD * alone.sigma / white
    explained = seen - stand <= bar
    excess = looked_at & ~explained
    keep = excess & stands
    share = tested / alone.tested if alone.tested else 0.0
    blind = _blind(alone, picture, x_s, difference, usable, centre, gain, row0, column0)
    kept = replace(
        alone,
        ys=alone.ys[keep],
        xs=alone.xs[keep],
        residual=alone.residual[keep],
        sigma=alone.sigma[keep],
        tested=tested,
        expected_at_bar=alone.expected_at_bar * share,
        page_expected_at_bar=alone.page_expected_at_bar * share,
        blind=blind[0],
        blind_left_out=blind[1],
        blind_pixels=blind[2],
    )
    return NotInReference(
        kept,
        stand[keep] * white,
        count,
        int(np.count_nonzero(looked_at & explained)),
        int(np.count_nonzero(excess & ~stands)),
        int(np.count_nonzero(~inside)),
        int(np.count_nonzero(inside & ~clear)),
        gain,
    )


def _not_in_reference_checks(found: NotInReference, alone: StrayPixels) -> tuple[Check, ...]:
    """The checks of the single picture's reading that still mean something here.

    The count check is made on the pixels kept, the number the reading gives; the others are about
    the search of the test picture alone that the reading starts from: how many pixels it flagged
    against the breakdown share, whether a wrong pixel of 40 levels would show in the test picture,
    and whether its residuals follow a bell curve. `strays_outnumber_other_marks` is left out: the
    reference settles that question."""
    kept = found.kept
    here = max(kept.expected, kept.expected_at_bar)
    expected = max(alone.expected, alone.expected_at_bar)
    more = next(c for c in _count_checks(kept, here) if c.name == "more_than_noise_alone")
    breakdown = next(c for c in _count_checks(alone, expected) if c.name == "share_under_breakdown")
    checks = [more, breakdown]
    if kept.blind_share is not None:
        checks.append(_blind_check(kept, "the part tested here", HIDDEN_HERE))
    checks.append(_bell_check(alone, alone.flagged / alone.tested))
    return tuple(checks)


def not_in_reference_reading(
    found: NotInReference | None,
    alone: StrayPixels | None,
    checks: tuple[Check, ...],
    factor: float | None,
    reason: str | None = None,
) -> Result:
    """The reading `stray_pixels_not_in_reference`: the share of the test picture's pixels tested
    that are strays of its own that the reference does not explain, with the checks that make the
    difference valid first.

    `found` is None, and `reason` says why, when the reference was not moved to the test picture's
    place, or the difference holds no pixel: there is then no value. `factor` turns file units into
    8-bit levels (None when levels mean nothing)."""
    k = K if alone is None else alone.k
    rule = RULE.format(k=k)
    if found is None or alone is None:
        details: dict[str, float | int | str | None] = {"reason": reason, "rule": rule}
        return Result(
            NOT_IN_REFERENCE_NAME, None, "fraction", None, checks, details,
            NOT_IN_REFERENCE_BLIND_SPOTS,
        )  # fmt: skip
    kept = found.kept
    details = {
        "pixels_tested": kept.tested,
        "pixels_tested_in_the_test_picture_alone": alone.tested,
        "flagged": kept.flagged,
        "bright": kept.bright,
        "dark": kept.dark,
        "found_in_the_test_picture_alone": found.alone,
        "left_out_the_reference_stands_out_too": found.reference_too,
        "left_out_the_difference_does_not_stand_out": found.difference_does_not,
        "not_tested": found.not_tested,
        "not_tested_outside_the_compared_area": found.outside,
        "not_tested_beside_an_unusable_pixel": found.unusable,
        "not_tested_note": (
            "a stray is not tested when the 5 x 5 places round it are not all inside the compared "
            "area or hold a pixel that is not usable: the residual of the reference at its 3 x 3 "
            f"places needs them; {found.not_tested} of the {found.alone} found alone were not"
        ),
        "gain_used": found.gain,
        "k": alone.k,
        "threshold_in_sigmas": alone.k * RESIDUAL_SPREAD,
        "expected_from_noise_alone": kept.expected,
        "expected_at_the_bar_used": kept.expected_at_bar,
        "picture_noise_level": alone.picture_sigma,
        "sigma_floor": alone.floor,
        "sigma_floor_in_8bit_levels": None if factor is None else alone.floor * factor,
        "blind_share_at_40_levels": kept.blind_share,
        "blind_stray_height_in_levels": BLIND_LEVELS,
        "blind_share_reason": alone.blind_reason,
        "rule": rule,
    }
    if kept.tested == 0:
        details["reason"] = "no pixel has its 5 x 5 places inside the compared area with a value"
        return Result(
            NOT_IN_REFERENCE_NAME, None, "fraction", None, checks, details,
            NOT_IN_REFERENCE_BLIND_SPOTS,
        )  # fmt: skip
    expected = max(kept.expected, kept.expected_at_bar)
    spread = math.sqrt(max(kept.flagged, expected)) / kept.tested
    return Result(
        NOT_IN_REFERENCE_NAME,
        kept.flagged / kept.tested,
        "fraction",
        spread,
        (*checks, *_not_in_reference_checks(found, alone)),
        details,
        NOT_IN_REFERENCE_BLIND_SPOTS,
    )


def not_in_reference_block(found: NotInReference, factor: float | None) -> dict[str, Any]:
    """The `stray_pixels_not_in_reference` entry of the difference map: the strongest kept pixels
    (`stray.MAX_LISTED` at most) in the test picture's places, each with how much the reference
    stands out there on its side (file units, and 8-bit levels when `factor` is given), and the
    counts that split the strays found alone."""
    block = _listed(found.kept, factor, 0, 0)
    stands = {
        (int(y), int(x)): float(v)
        for y, x, v in zip(found.kept.ys, found.kept.xs, found.stands_out, strict=True)
    }
    for pixel in block["pixels"]:
        out = stands[pixel["y"], pixel["x"]]
        pixel["reference_stands_out"] = out
        pixel["reference_stands_out_in_8bit_levels"] = None if factor is None else out * factor
    return {
        **block,
        "found_in_the_test_picture_alone": found.alone,
        "left_out_the_reference_stands_out_too": found.reference_too,
        "left_out_the_difference_does_not_stand_out": found.difference_does_not,
        "not_tested": found.not_tested,
        "not_tested_outside_the_compared_area": found.outside,
        "not_tested_beside_an_unusable_pixel": found.unusable,
        "gain_used": found.gain,
        "rule": RULE.format(k=found.kept.k),
        "note": "pixels that the test picture has as strays (isolated, past the bar among its own "
        "neighbours) and that the reference does not explain: the reference stands out there by "
        "less than the pixel does, and the aligned difference stands out to the same side. A pixel "
        "that sharp enlarging made or softened is mostly left out; reference_stands_out says how "
        "much of the pixel's residual the reference accounts for",
    }
