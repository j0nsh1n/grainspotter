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

The reference has the pattern when its amplitude is at least half the test picture's
(HAS_IT_SHARE). A pattern that the test picture only lost or strengthened by up to two times is the
scene's own and has a reference amplitude of at least half; one that the test picture added stands
over the scene there, and the reference's amplitude at its frequency is the scene's, small against
it. In 95 enlarged pictures with a stripe planted every planted pattern had `reference_has_it`
false and all 121 patterns that the search of the reference's own lists were true.

The measure is the Fourier sum at the pattern's own frequency, not the fitted wave of the search,
so a pattern within two bins of its own mirror image (near 0 or half a cycle per pixel) is read
with its mirror image's leakage added, in y and in g x_s alike; the ratio holds, the amplitude may
be up to twice a wave's.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from noise_analyzer.periodic import MAX_LISTED, Waves, _hann
from noise_analyzer.result import Check

# The reference has a pattern when its amplitude is at least this share of the test picture's.
HAS_IT_SHARE = 0.5

HAS_IT_RULE = (
    "the reference has a pattern when the wave's amplitude at the pattern's frequency in the "
    "reference, at the measured gain and moved to the test picture's place, is at least half "
    f"({HAS_IT_SHARE:g}) of its amplitude in the test picture, both measured on the same usable "
    "pixels with the window of the search (inside the pattern's tiles for a pattern of part of "
    "the picture); a pattern the test picture only lost or strengthened by up to two times is the "
    "scene's own, and one it added stands over the scene there"
)


@dataclass(frozen=True)
class PatternInReference:
    """The amplitude of one pattern in the test picture and in the reference at the test
    picture's gain, in fractions of full scale; None where it could not be measured."""

    test: float | None
    reference: float | None

    @property
    def has_it(self) -> bool | None:
        if self.test is None or self.reference is None:
            return None
        return self.reference >= HAS_IT_SHARE * self.test


def _amplitudes(
    pictures: list[np.ndarray], valid: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> list[np.ndarray | None]:
    """The amplitude of the wave at each frequency (cycles per pixel) in each picture, from the
    Hann window over the whole of `valid` and the weighted mean taken out, as the search does; one
    array of amplitudes for each picture, None for all when no valid pixel is left."""
    rows, columns = valid.shape
    weight = (_hann(rows)[:, None] * _hann(columns)[None, :]) * valid
    total = float(weight.sum())
    if total <= 0 or fx.size == 0:
        return [None for _ in pictures]
    xs = np.arange(columns) - (columns - 1) / 2
    ys = np.arange(rows) - (rows - 1) / 2
    ex = np.exp(-2j * np.pi * xs[:, None] * fx[None, :])
    ey = np.exp(-2j * np.pi * ys[:, None] * fy[None, :])
    both = np.concatenate([ex.real, ex.imag], axis=1)
    out: list[np.ndarray | None] = []
    for picture in pictures:
        data = np.where(valid, picture, 0.0)
        centred = weight * (data - float((weight * data).sum() / total))
        t = centred @ both
        phasor = np.sum(ey * (t[:, : fx.size] + 1j * t[:, fx.size :]), axis=0)
        out.append(2 * np.abs(phasor) / total)
    return out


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
        measured = _amplitudes([y[where], reference[where]], valid, fx, fy)
        if measured[0] is None or measured[1] is None:
            continue
        for slot, k in enumerate(members):
            out[k] = PatternInReference(float(measured[0][slot]), float(measured[1][slot]))
    return tuple(o if o is not None else PatternInReference(None, None) for o in out)


def counts(measured: tuple[PatternInReference, ...]) -> tuple[int, int, int]:
    """How many of the listed patterns the reference has too, how many are only in the test
    picture, and how many could not be measured."""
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
        "patterns_not_measured_against_the_reference": unknown,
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
            f"{check.note}; but all {listed} patterns are listed and the reference has none of "
            "them (its amplitude at each is under half the test picture's), so the lost or gained "
            "detail added none of them",
            check.value,
        )
    parts = [
        f"{has} of {listed} listed patterns are the reference's own, lost or strengthened by the "
        "test picture, not added"
    ]
    if unknown:
        parts.append(f"{unknown} could not be measured in the reference")
    if listed < waves.count:
        parts.append(
            f"only {listed} of the {waves.count} found are listed (at most {MAX_LISTED}), so the "
            "others cannot be told from added ones"
        )
    return Check(check.name, False, f"{check.note}; " + "; ".join(parts), check.value)
