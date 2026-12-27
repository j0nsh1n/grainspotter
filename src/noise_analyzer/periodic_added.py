"""Repeating patterns that the test picture added to its reference.

The aligned difference y - g x_s - b (the test picture less the reference moved to its place at
the measured gain and offset) has most of the scene gone, so a stripe the test picture has and
the reference lacks stands out of it. It is searched with the same two searches as a picture
itself (`periodic.find_waves`), its amplitude in fractions of full scale. Where the difference
still holds scene, because the test picture lost or gained fine detail (check `fine_detail_kept`),
the scene is read as patterns of its own, and where the shift is not known the reference was not
moved to the test picture's place, so no value is given.
"""

from dataclasses import replace
from typing import Any

import numpy as np

from noise_analyzer.periodic import (
    BLIND_SPOTS,
    Waves,
    find_waves,
    unsearched,
    waves_block,
    waves_reading,
)
from noise_analyzer.periodic_reference import (
    PatternInReference,
    add_to_block,
    reference_details,
)
from noise_analyzer.result import Check, Result

ADDED_WAVES_NAME = "periodic_peaks_added"

ADDED_WAVES_BLIND_SPOTS = (
    *BLIND_SPOTS,
    "scene that the difference still holds, where the test picture blurred, sharpened or "
    "denoised the reference (the check fine_detail_kept): lines, edges and texture it lost "
    "remain as patterns of their own, which are not added",
    "a pattern that the reference has and the test picture lacks, which stays in the difference "
    "with the opposite sign and is counted like an added one",
    "a pattern that both pictures share, which cancels in the difference and is not counted, as "
    "it was not added",
    "an enlarged picture can hold mirrored copies of the scene's patterns, which the enlarging "
    "really adds: they are listed as added, and the reference has their original and not the copy",
    "a shift or a resampling error that moves the reference by a fraction of a pixel, which "
    "leaves the scene's edges in the difference as streaks",
)

_RULE = (
    "the aligned difference y - g x_s - b, the test picture less the reference moved to its "
    "place by {shift} at the measured gain and offset, is searched like a picture "
    "(see periodic_peaks); a pattern in it is in the test picture and not in the reference"
)
RULE = _RULE.format(shift="the measured shift")
# With the option aligned the reference is not moved: the user said the pictures lie on each other.
RULE_SAID = _RULE.format(
    shift="the shift (taken as 0 because the user said the pictures lie on each other)"
)

NOTE = (
    "patterns of the aligned difference, in fractions of full scale: ones the test picture "
    "added to its reference (or lacks, with the opposite sign), where the checks of the "
    "difference hold. "
)


# A difference whose spread (a fraction of full scale) is under this is rounding of the shift and
# the gain, not a picture: well under the step of any stored picture, which is 1/65535 at most.
AGREE = 1e-6
AGREE_REASON = "the pictures agree to rounding, so the aligned difference holds no pattern"
# A difference whose spread is under this many stored steps is mostly the rounding of two stored
# pictures, not noise: the rounding error follows the scene, so it repeats where the scene does
# (text, tiles, weave). On 181 pairs of scenes with no stripe, 18 gave a false pattern, every one
# at a spread under 0.9 of a step, and none of the 115 pairs at a spread of one step or more did.
ROUNDING_STEPS = 1.0
ROUNDING_REASON = (
    "the aligned difference is under one stored step, so it is mostly the rounding of the two "
    "pictures, which repeats where the scene does, and no pattern of it can be told from the scene"
)


def added_waves(difference: np.ndarray, usable: np.ndarray, step: float | None) -> Waves:
    """The patterns of the aligned difference, leaving out the pixels that are not usable.
    `step` is the stored step of the difference on the scale of full scale 1, None when unknown."""
    spread = float(difference[usable].std()) if usable.any() else 0.0
    if spread <= AGREE:
        return unsearched(*difference.shape, AGREE_REASON)
    if step is not None and spread < ROUNDING_STEPS * step:
        return unsearched(*difference.shape, ROUNDING_REASON)
    return find_waves(difference, ~usable, 1.0, keep_spectrum=False)


def added_waves_reading(
    waves: Waves | None,
    checks: tuple[Check, ...],
    factor: float | None,
    reason: str | None = None,
    said: bool = False,
    in_reference: tuple[PatternInReference, ...] | None = None,
) -> Result:
    """The reading `periodic_peaks_added`: how many patterns the aligned difference holds, with
    the checks that make the difference valid first. `waves` is None, and `reason` says why, when
    the difference was not searched: there is then no value. `said` is True when the user said the
    pictures lie on each other, which the rule in the details then states. `in_reference` says,
    for each listed pattern, how strong it is in the reference too: the details then count the
    ones the reference has."""
    rule = RULE_SAID if said else RULE
    if waves is None:
        details: dict[str, float | int | str | None] = {"reason": reason, "rule": rule}
        return Result(
            ADDED_WAVES_NAME, None, "patterns", None, checks, details, ADDED_WAVES_BLIND_SPOTS
        )
    if waves.reason == AGREE_REASON:
        details = {"reason": waves.reason, "rule": rule, "patterns": 0}
        return Result(
            ADDED_WAVES_NAME, 0.0, "patterns", None, checks, details, ADDED_WAVES_BLIND_SPOTS
        )
    result = waves_reading(ADDED_WAVES_NAME, waves, factor, checks, ADDED_WAVES_BLIND_SPOTS)
    more = {} if in_reference is None else reference_details(waves, in_reference)
    return replace(result, details={**result.details, **more, "rule": rule})


def added_waves_block(
    waves: Waves,
    factor: float | None,
    in_reference: tuple[PatternInReference, ...] | None = None,
) -> dict[str, Any]:
    """The `periodic_peaks_added` entry of the difference map; with `in_reference` each pattern
    also says how strong it is in the test picture and in the reference, and whether the reference
    has it."""
    block = waves_block(waves, factor, "fraction of full scale")
    if in_reference is not None:
        block = add_to_block(block, in_reference, factor)
    return {**block, "note": NOTE + str(block["note"])}
