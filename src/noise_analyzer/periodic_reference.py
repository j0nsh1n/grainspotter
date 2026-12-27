"""Does the reference have the pattern that the aligned difference holds? (`periodic_peaks_added`)

A pattern of the difference y - g x_s - b is in the test picture and not in the reference moved to
its place only when the test picture added it. But a test picture that lost detail (an enlarged
one) or strengthened it leaves the scene's own lines, bricks and fabric in the difference, and the
search lists them as patterns that were added. Each pattern is therefore measured where the test
picture and the reference can be held side by side: the amplitude of the wave at the pattern's
frequency in y and in g x_s, on the same usable pixels with the same Hann window as the search
(`periodic._hann`, the weighted mean taken out first, a wave of amplitude A giving A). For a
pattern of part of the picture the measure is made inside the box of the tiles it was found in
(`Pattern.region`).

Two amplitudes alone do not answer the question. Every scene has some of every wave in it, and the
difference, where the scene is gone, shows a stripe far weaker than that. A stripe of 1 level on a
cloudy sky with 1.8 levels of its own at that frequency gives 1.7 levels in the one picture and 1.8
in the other, and neither number shows that a stripe was added. So it is also asked whether the wave
stands out of its surroundings, in the reference and in the difference: over STANDS_OUT times the
median amplitude at the places round it (AROUND) and on the line through zero (ALONG).

A stripe can also be put on top of a wave the scene has (a fence, bricks, lines of text). A wave
that was only weakened or strengthened stays in step with the reference's: the difference is the
reference's wave times a number. Of a wave put on top, the part at right angles to the reference's
wave (a quarter of a period away) is left in the difference, whatever the strengths.

    stands out in the reference, at least half as strong as in the test picture (HAS_IT_SHARE), and
        the difference is in step with it: the reference has it. The test picture lost it, made it
        up to two times stronger, or put another on top that is nearly in step with it.
    the same, but over OUT_OF_STEP_SHARE of the difference is out of step: not known. The test
        picture moved the wave or put another on top, which may be an added stripe.
    stands out in the reference, but under half as strong: not known. The test picture made it more
        than two times stronger, or put another wave of the same period on top.
    stands out in the difference only, and the reference and its surroundings have under half of
        what the difference has: added. Where the test picture made all of the scene's waves of
        about one frequency stronger or weaker by the same factor, the difference is the scene
        times a number, and the wave stands out in it no more than in the reference.
    anything else: not known. The scene is about as strong there as the pattern.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from noise_analyzer.periodic import MAX_LISTED, Waves, _hann
from noise_analyzer.result import Check

# The reference has a pattern that stands out in it when it is at least this share as strong as in
# the test picture.
HAS_IT_SHARE = 0.5
# The difference is out of step with the reference's wave when over this share of it is at right
# angles to that wave, which is 30 degrees off. A third of the waves put on top at a random step are
# nearer than that. In 104 made scenes whose detail was only weakened or strengthened none of 1,422
# patterns passed it; an enlarging by 1.5, which folds fine lines onto others, passed it often.
OUT_OF_STEP_SHARE = 0.5
# A wave stands out of a picture when its amplitude is over this many times the median amplitude of
# the AROUND places round its frequency, and of the ALONG places on the line through zero. With
# only noise or plain texture there the amplitudes follow the Rayleigh curve, of which a share of
# 2^-(4 x 4) = 1.5e-5 is over 4 medians.
STANDS_OUT = 4.0
# The places round a frequency, in bins of the searched area: 3 and 6 bins away in either direction,
# out of reach of the wave itself (the Hann window spreads it over 2 bins each way).
AROUND = (-6, -3, 0, 3, 6)
# The places on the line from frequency zero through the pattern's, in bins. A straight edge puts
# all it has on one such line (a level edge on that of level stripes), where it is far stronger than
# beside the line. Compared only with the places beside it, every edge would look like a stripe.
ALONG = (-6, -5, -4, -3, 3, 4, 5, 6)

UNMEASURED = "the pattern's frequency could not be measured in the two pictures"
STRONGER = (
    "the reference has a wave there too, but under half as strong: the test picture made it "
    "stronger or put another on top, and the two cannot be told apart"
)
OUT_OF_STEP = (
    "the reference has a wave there too, but the difference is out of step with it: the test "
    "picture moved that wave or put another on top"
)
HIDDEN = (
    "the scene is about as strong there as the pattern, or the pattern hardly stands out of the "
    "difference, so it may be added, or a wave of the scene's own that the test picture lost or "
    "made stronger"
)

HAS_IT_RULE = (
    "the reference has a pattern when the wave at the pattern's frequency stands out there (over "
    f"{STANDS_OUT:g} times the median amplitude at the places 3 and 6 bins round it, and of those "
    "3 to 6 bins away on the line through zero, where straight edges have theirs) and is at "
    f"least half ({HAS_IT_SHARE:g}) as strong as in the test picture, and at most "
    f"{OUT_OF_STEP_SHARE:g} of the difference is out of step with it; it does not have it when the "
    "wave stands out in the difference only and the reference and its surroundings have under "
    "half of what the difference has; in every other case it cannot be told, and why_not_known "
    "says why. All are measured on the same usable pixels with the window of the search, the "
    "reference at the measured gain and moved to the test picture's place (inside the pattern's "
    "tiles for a pattern of part of the picture)"
)


@dataclass(frozen=True)
class PatternInReference:
    """The amplitude of one pattern in the test picture, in the reference at the test picture's gain
    and in their difference, in fractions of full scale (None where it could not be measured), and
    the amplitude of its surroundings in the last two: the larger of the medians of AROUND and
    ALONG. `out_of_step` is the part of `added` at right angles to the reference's wave."""

    test: float | None
    reference: float | None
    added: float = 0.0
    around_reference: float = 0.0
    around_added: float = 0.0
    out_of_step: float = 0.0

    @property
    def in_reference(self) -> bool:
        """Whether the wave stands out of the reference's own surroundings."""
        return self.reference is not None and self.reference > STANDS_OUT * self.around_reference

    @property
    def in_difference(self) -> bool:
        """Whether the wave stands out of its surroundings in the difference."""
        return self.added > STANDS_OUT * self.around_added

    @property
    def has_it(self) -> bool | None:
        return self._answer()[0]

    @property
    def why_unknown(self) -> str | None:
        """Why `has_it` has no answer; None when it has one."""
        return self._answer()[1]

    def _answer(self) -> tuple[bool | None, str | None]:
        if self.test is None or self.reference is None:
            return None, UNMEASURED
        if self.in_reference:
            if self.reference < HAS_IT_SHARE * self.test:
                return None, STRONGER
            if self.out_of_step > OUT_OF_STEP_SHARE * self.added:
                return None, OUT_OF_STEP
            return True, None
        # A wave of the reference that cancels the scene by chance leaves next to nothing there, so
        # the scene is taken to be at least as strong as its surroundings.
        scene = max(self.reference, self.around_reference)
        if self.in_difference and scene < HAS_IT_SHARE * self.added:
            return False, None
        return None, HIDDEN


def _amplitudes(
    y: np.ndarray, reference: np.ndarray, valid: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> tuple[np.ndarray, ...] | None:
    """The fields of `PatternInReference`, in their order, for the wave at each frequency (cycles
    per pixel), from the Hann window over the whole of `valid` and the weighted mean taken out, as
    the search does. None when no valid pixel is left."""
    rows, columns = valid.shape
    weight = (_hann(rows)[:, None] * _hann(columns)[None, :]) * valid
    total = float(weight.sum())
    if total <= 0 or fx.size == 0:
        return None
    xs = np.arange(columns) - (columns - 1) / 2
    ys = np.arange(rows) - (rows - 1) / 2
    steps = np.array(AROUND, dtype=np.float64)[:, None]
    # One bin along the line is the step that moves one bin in x or in y, whichever comes first.
    bins = np.maximum(np.abs(fx) * columns, np.abs(fy) * rows)
    away = np.array(ALONG, dtype=np.float64)[:, None] / bins
    at_x = np.concatenate([fx + steps / columns, fx + away * fx])
    at_y = np.concatenate([fy + steps / rows, fy + away * fy])
    ex = np.exp(-2j * np.pi * xs[:, None] * at_x.ravel()[None, :])
    ey = np.exp(-2j * np.pi * ys[:, None] * at_y.ravel()[None, :]).reshape(rows, *at_y.shape)
    both = np.concatenate([ex.real, ex.imag], axis=1)
    n = len(AROUND)
    grids, lines = [], []
    for picture in (y, reference):
        data = np.where(valid, picture, 0.0)
        centred = weight * (data - float((weight * data).sum() / total))
        t = centred @ both
        along = (t[:, : ex.shape[1]] + 1j * t[:, ex.shape[1] :]).reshape(rows, *at_x.shape)
        # One value for each pattern and each pair of steps away from its frequency.
        grids.append(2 * np.einsum("yap,ybp->abp", ey[:, :n], along[:, :n]) / total)
        lines.append(2 * np.einsum("yap,yap->ap", ey[:, n:], along[:, n:]) / total)
    middle = AROUND.index(0)
    grids.append(grids[0] - grids[1])
    lines.append(lines[0] - lines[1])
    test, own, added = (grid[middle, middle] for grid in grids)
    around = []
    for grid, line in zip(grids[1:], lines[1:], strict=True):
        ring = np.delete(np.abs(grid).reshape(-1, fx.size), middle * n + middle, axis=0)
        around.append(np.maximum(np.median(ring, axis=0), np.median(np.abs(line), axis=0)))
    size = np.abs(own)
    across = np.abs((added * np.conj(own)).imag)
    out_of_step = np.divide(across, size, out=np.zeros_like(size), where=size > 0)
    return np.abs(test), size, np.abs(added), *around, out_of_step


def patterns_in_reference(
    waves: Waves, y: np.ndarray, reference: np.ndarray, usable: np.ndarray
) -> tuple[PatternInReference, ...]:
    """One `PatternInReference` for each listed pattern of the aligned difference.

    `y` and `reference` (g x_s) are the compared area's two pictures on the scale where full scale
    is 1, `usable` marks the pixels that hold a difference, all of the shape that was searched.
    A pattern of the whole picture is measured over the whole area; one of part of the picture in
    the box of its tiles."""
    found = waves.patterns
    out: list[PatternInReference | None] = [None] * len(found)
    whole = [k for k, p in enumerate(found) if p.region is None]
    groups: list[tuple[list[int], tuple[slice, slice]]] = []
    if whole:
        groups.append((whole, (slice(None), slice(None))))
    for k, p in enumerate(found):
        if p.region is not None:
            x0, y0, x1, y1 = p.region
            groups.append(([k], (slice(y0, y1), slice(x0, x1))))
    for members, where in groups:
        fx = np.array([found[k].fx for k in members])
        fy = np.array([found[k].fy for k in members])
        valid = usable[where] & np.isfinite(y[where]) & np.isfinite(reference[where])
        if valid.shape[0] < 3 or valid.shape[1] < 3:
            continue
        measured = _amplitudes(y[where], reference[where], valid, fx, fy)
        if measured is None:
            continue
        for slot, k in enumerate(members):
            out[k] = PatternInReference(*(float(v[slot]) for v in measured))
    return tuple(o if o is not None else PatternInReference(None, None) for o in out)


def counts(measured: tuple[PatternInReference, ...]) -> tuple[int, int, int]:
    """How many of the listed patterns the reference has too, how many are only in the test
    picture, and for how many it cannot be told."""
    has = sum(1 for m in measured if m.has_it is True)
    only = sum(1 for m in measured if m.has_it is False)
    return has, only, len(measured) - has - only


def reference_details(
    waves: Waves, measured: tuple[PatternInReference, ...]
) -> dict[str, float | int | str | None]:
    """The details of `periodic_peaks_added` that say which of its patterns the reference has."""
    has, only, unknown = counts(measured)
    return {
        "patterns_the_reference_has_too": has,
        "patterns_only_in_the_test_picture": only,
        "patterns_that_cannot_be_told": unknown,
        "reference_has_it_over": f"the {len(waves.patterns)} listed patterns of {waves.count}",
        "reference_has_it_share": HAS_IT_SHARE,
        "reference_has_it_rule": HAS_IT_RULE,
    }


def add_to_block(
    block: dict[str, Any], measured: tuple[PatternInReference, ...], factor: float | None
) -> dict[str, Any]:
    """The patterns of `block` (see `periodic.waves_block`) with the fields that say how strong each
    is in the test picture and in the reference, and whether the reference has it. `factor` turns
    fractions of full scale into 8-bit levels (None when levels mean nothing)."""

    def levels(value: float | None) -> float | None:
        return None if value is None or factor is None else value * factor

    for entry, m in zip(block["patterns"], measured, strict=True):
        entry["amplitude_in_the_test_picture"] = m.test
        entry["amplitude_in_the_test_picture_in_8bit_levels"] = levels(m.test)
        entry["amplitude_in_the_reference"] = m.reference
        entry["amplitude_in_the_reference_in_8bit_levels"] = levels(m.reference)
        entry["reference_has_it"] = m.has_it
        entry["why_not_known"] = m.why_unknown
    block["reference_has_it_rule"] = HAS_IT_RULE
    return block


def milder_fine_detail(
    check: Check, waves: Waves | None, measured: tuple[PatternInReference, ...]
) -> Check:
    """`fine_detail_kept` for the patterns, made milder where the reference tells added from lost.

    A passing check stays as it is. A failing one (detail was lost or gained, or the detail curve
    could not be read) passes when no pattern was found, or when every pattern is listed (the list
    holds MAX_LISTED) and the reference has none of them (none has `reference_has_it` true, and
    none is not measured); otherwise it fails, and says how many of how many patterns are the
    reference's own, lost or strengthened by the test picture and not added."""
    if check.passed or waves is None or waves.reason is not None:
        return check
    listed = len(waves.patterns)
    if waves.count == 0:
        return Check(
            check.name,
            True,
            f"{check.note}; but no pattern was found in the difference, so none was added "
            "by the lost or gained detail",
            check.value,
        )
    has, only, unknown = counts(measured)
    if listed == waves.count and only == listed:
        return Check(
            check.name,
            True,
            f"{check.note}; but all {listed} patterns are listed and none of them stands out in "
            "the reference, where each is under half as strong as in the difference, so the lost "
            "or gained detail made none of them",
            check.value,
        )
    parts = [
        f"{has} of {listed} listed patterns are the reference's own, lost or strengthened by the "
        "test picture, not added"
    ]
    if unknown:
        parts.append(f"for {unknown} it cannot be told whether the reference has them")
    if listed < waves.count:
        parts.append(
            f"only {listed} of the {waves.count} found are listed (at most {MAX_LISTED}), so the "
            "others cannot be told from added ones"
        )
    return Check(check.name, False, f"{check.note}; " + "; ".join(parts), check.value)
