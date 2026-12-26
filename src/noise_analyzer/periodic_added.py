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
    "a shift or a resampling error that moves the reference by a fraction of a pixel, which "
    "leaves the scene's edges in the difference as streaks",
)

RULE = (
    "the aligned difference y - g x_s - b, the test picture less the reference moved to its "
    "place by the measured shift at the measured gain and offset, is searched like a picture "
    "(see periodic_peaks); a pattern in it is in the test picture and not in the reference"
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


def added_waves(difference: np.ndarray, usable: np.ndarray) -> Waves:
    """The patterns of the aligned difference, leaving out the pixels that are not usable."""
    if not usable.any() or float(difference[usable].std()) <= AGREE:
        return unsearched(*difference.shape, AGREE_REASON)
    return find_waves(difference, ~usable, 1.0, keep_spectrum=False)


def added_waves_reading(
    waves: Waves | None, checks: tuple[Check, ...], factor: float | None, reason: str | None = None
) -> Result:
    """The reading `periodic_peaks_added`: how many patterns the aligned difference holds, with
    the checks that make the difference valid first. `waves` is None, and `reason` says why, when
    the difference was not searched: there is then no value."""
    if waves is None:
        details: dict[str, float | int | str | None] = {"reason": reason, "rule": RULE}
        return Result(
            ADDED_WAVES_NAME, None, "patterns", None, checks, details, ADDED_WAVES_BLIND_SPOTS
        )
    if waves.reason == AGREE_REASON:
        details = {"reason": waves.reason, "rule": RULE, "patterns": 0}
        return Result(
            ADDED_WAVES_NAME, 0.0, "patterns", None, checks, details, ADDED_WAVES_BLIND_SPOTS
        )
    result = waves_reading(ADDED_WAVES_NAME, waves, factor, checks, ADDED_WAVES_BLIND_SPOTS)
    return replace(result, details={**result.details, "rule": RULE})


def added_waves_block(waves: Waves, factor: float | None) -> dict[str, Any]:
    """The `periodic_peaks_added` entry of the difference map."""
    block = waves_block(waves, factor, "fraction of full scale")
    return {**block, "note": NOTE + str(block["note"])}
