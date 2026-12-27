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
    2. s d > bar, d the difference at the pixel: the difference stands out there too, to the same
       side.

The places round the pixel are looked at because the enlarging softens a stray or an edge by up to
a pixel; with g negative the sign of the taken-off part is that of g r_x, which is the part of y's
own residual the reference accounts for. On 95 enlarged pictures (2, 1.5 and 3 times; nearest,
bilinear, bicubic and lanczos) with 40 planted pixels each, this found 3438 of 3800 with 971 false
ones, where leaving out only the places near a stray of the reference left 18,861 false.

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
    analyze_strays,
)

NOT_IN_REFERENCE_NAME = "stray_pixels_not_in_reference"

# The residual of x_s at the places round a pixel needs x_s this many pixels out from it each way.
REACH = 2
# Strays handled at a time; 25 planes of 8 bytes each stay near 20 MB.
_CHUNK = 100_000

NO_SHIFT = (
    "the shift could not be read along both axes, so the reference was not moved to the test "
    "picture's place and its own edges and strays stay in the difference"
)

NOT_IN_REFERENCE_BLIND_SPOTS = (
    "what the test picture hides in its own texture is missed here, though the difference would "
    "show it: only the pixels that the search of the test picture alone flags are looked at, and "
    "that search needs a pixel to stand out of its own neighbours (stray_pixels_added has no such "
    "need)",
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
    "place), its residual still passes the bar, and the aligned difference y - g x_s - b passes "
    "the bar at the pixel, to the same side"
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


def not_in_reference(
    alone: StrayPixels,
    x_s: np.ndarray,
    difference: np.ndarray,
    usable: np.ndarray,
    gain: float,
    white: float,
    row0: int,
    column0: int,
) -> NotInReference:
    """Splits the strays of the test picture alone by the two rules of the module text.

    `x_s` is the reference moved to the test picture's place, `difference` is y - g x_s - b and
    `usable` marks the pixels that hold one, all of the compared area whose first pixel is the test
    picture's (`row0`, `column0`), on the scale where full scale is 1. `alone` and its residuals are
    in file units, `white` of the test picture turns them to that scale.
    """
    rows, columns = x_s.shape
    count = alone.flagged
    i = alone.ys - row0
    j = alone.xs - column0
    inside = (i >= REACH) & (i < rows - REACH) & (j >= REACH) & (j < columns - REACH)
    clear = np.zeros(count, dtype=bool)
    stand = np.zeros(count)
    side = np.where(alone.residual > 0, 1.0, -1.0)
    places = np.nonzero(inside)[0]
    for start in range(0, places.size, _CHUNK):
        part = places[start : start + _CHUNK]
        pi, pj = i[part], j[part]
        ok = np.ones(part.size, dtype=bool)
        for a in range(-REACH, REACH + 1):
            for b in range(-REACH, REACH + 1):
                ok &= usable[pi + a, pj + b]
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
    tested = inside & clear
    seen = np.abs(alone.residual) / white
    bar = alone.k * RESIDUAL_SPREAD * alone.sigma / white
    explained = seen - stand <= bar
    excess = tested & ~explained
    safe_i = np.where(inside, i, 0)
    safe_j = np.where(inside, j, 0)
    stands = side * difference[safe_i, safe_j] > bar
    keep = excess & stands
    kept = replace(
        alone,
        ys=alone.ys[keep],
        xs=alone.xs[keep],
        residual=alone.residual[keep],
        sigma=alone.sigma[keep],
    )
    return NotInReference(
        kept,
        stand[keep] * white,
        count,
        int(np.count_nonzero(tested & explained)),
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
    expected = max(alone.expected, alone.expected_at_bar)
    more = next(c for c in _count_checks(found.kept, expected) if c.name == "more_than_noise_alone")
    breakdown = next(c for c in _count_checks(alone, expected) if c.name == "share_under_breakdown")
    checks = [more, breakdown]
    if alone.blind_share is not None:
        checks.append(_blind_check(alone))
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
        "pixels_tested": alone.tested,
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
        "expected_from_noise_alone": alone.expected,
        "expected_at_the_bar_used": alone.expected_at_bar,
        "picture_noise_level": alone.picture_sigma,
        "sigma_floor": alone.floor,
        "sigma_floor_in_8bit_levels": None if factor is None else alone.floor * factor,
        "blind_share_at_40_levels": alone.blind_share,
        "blind_stray_height_in_levels": BLIND_LEVELS,
        "blind_share_reason": alone.blind_reason,
        "rule": rule,
    }
    if alone.tested == 0:
        details["reason"] = "no pixel has a full 3 x 3 window of valid values"
        return Result(
            NOT_IN_REFERENCE_NAME, None, "fraction", None, checks, details,
            NOT_IN_REFERENCE_BLIND_SPOTS,
        )  # fmt: skip
    expected = max(alone.expected, alone.expected_at_bar)
    spread = math.sqrt(max(kept.flagged, expected)) / alone.tested
    return Result(
        NOT_IN_REFERENCE_NAME,
        kept.flagged / alone.tested,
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
