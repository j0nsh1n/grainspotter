"""The table of every reading the analyzer gives, in one place.

`version` is a whole number that goes up whenever the same picture could give another value
for that reading: a change of the formula, of a constant that moves values, of the order of the
sums by more than rounding, or of a rule that decides which pixels count. A change that cannot
move a value (a faster way to the same numbers, a new check, new words) leaves it alone. The
number is in the report beside each reading and on `Result.version`, so a stored score can be
told from one that a later release would compute differently. tests/test_pins.py stores the
values of every reading on a few fixed pictures and fails when one moves while its version here
stayed.

`use` says what a reading is good for. "steer" readings are smooth in the pixels of the test
picture, so a model can be trained to lower them; "judge" readings can only tell how a finished
picture scores, because a median, a count, a search or a crossing point has no usable slope, or
because a wrong picture can still score well. `reason` says why in one sentence. A score used to
train a model can no longer judge that model fairly: keep other pictures, and other readings,
apart for judging. This package has no training code.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Reading:
    version: int
    use: Literal["steer", "judge"]
    reason: str


_SEARCHED = "it is found by a search for the best step, so it changes in jumps"
_FITTED = "it is found by a fit that follows the shift search, so it changes in jumps"
_MEDIAN = "only the middle blocks feel a change"
_PART = (
    "a smooth sum of squares of the pixels once shift, gain and offset are held fixed, but "
    "it is one of three parts that change in jumps where a tile stops being read, so steer "
    "with the three together"
)

READINGS: dict[str, Reading] = {
    "noise_level": Reading(
        1, "judge", f"a median of block values, so {_MEDIAN}, and a blank picture scores best"
    ),
    "noise_level_second_opinion": Reading(
        1,
        "judge",
        "the mean of the flat tail of eigenvalues, where the tail is found by dropping the "
        "largest until balanced, so it changes in jumps when one more is dropped, and random fine "
        "texture lifts it",
    ),
    "clipped_fraction": Reading(1, "judge", "a count of pixels at a limit has no slope"),
    "whiteness_ratio": Reading(
        1, "judge", "a ratio of two medians, which only the middle blocks feel"
    ),
    "difference_mean": Reading(
        1, "judge", "it is smooth, but a wrong picture can have a mean difference of 0"
    ),
    "difference_rms": Reading(
        1,
        "steer",
        "a smooth sum of squares of the pixel differences, so its slope exists wherever "
        "the pictures differ",
    ),
    "shift_x": Reading(2, "judge", _SEARCHED),
    "shift_y": Reading(2, "judge", _SEARCHED),
    "gain": Reading(2, "judge", _FITTED),
    "offset": Reading(2, "judge", _FITTED),
    "added_noise": Reading(
        2, "judge", f"a median of what is left after the reference is taken out, so {_MEDIAN}"
    ),
    "detail_kept_half": Reading(
        2, "judge", "the point where a curve crosses one half, which changes in jumps"
    ),
    "unrelated_noise": Reading(
        2, "judge", "which rings count switches, and smoothing everything lowers it"
    ),
    "noise_gain": Reading(
        3,
        "judge",
        "the slope of a straight line through bins that changes with how the bins are cut, and "
        "it is only a gain when the values are linear and one channel, so it is no target to "
        "train a model towards",
    ),
    "read_noise": Reading(
        3,
        "judge",
        "the root of an intercept extrapolated back to brightness 0, which jumps between a value, "
        "0 and no value as the intercept crosses its own scatter, so it is no target to train "
        "towards",
    ),
    "noise_unevenness": Reading(
        1,
        "judge",
        "a spread of medians over the windows that pass a rule which drops windows, so it "
        "changes in jumps, and a picture whose noise is smoothed or whose windows are mostly "
        "scene scores near 0 or nothing at all",
    ),
    "stray_pixels": Reading(
        3,
        "judge",
        "a count of pixels past a threshold that are also alone among their neighbours, which "
        "changes in whole pixels and has no slope, and a picture with its strays taken out "
        "scores best",
    ),
    "stray_pixels_added": Reading(
        3,
        "judge",
        "a count of pixels of the aligned difference past a threshold, which changes in whole "
        "pixels and has no slope, and a picture that is smoothed or copied from the reference "
        "scores best",
    ),
    "stray_pixels_not_in_reference": Reading(
        1,
        "judge",
        "a count of pixels of the test picture that pass a threshold, stand alone among their "
        "neighbours and are not explained by the reference. The count changes in whole pixels "
        "and has no slope, and a test picture copied from the reference scores best",
    ),
    "ringing": Reading(
        2,
        "judge",
        "a strength read only when two swings or the shape of a sharp cut stand out of their "
        "scatter, so it changes in jumps and has no slope, and a blurred picture scores best",
    ),
    "ringing_added": Reading(
        2,
        "judge",
        "the strength of the ripples in the difference of two mean edges, read only when two "
        "swings or the shape of a sharp cut stand out, so it changes in jumps and has no slope, "
        "and a picture copied from the reference scores best",
    ),
    "periodic_peaks": Reading(
        3,
        "judge",
        "a count of bins over a bar, which changes in whole patterns and has no slope, and a "
        "picture with its patterns smoothed out or its fine detail blurred scores best",
    ),
    "periodic_peaks_added": Reading(
        1,
        "judge",
        "a count of patterns of the aligned difference, which changes in whole patterns and has "
        "no slope, and a picture that is smoothed or copied from the reference scores best",
    ),
    "block_grid": Reading(
        4,
        "judge",
        "a ratio of mean jumps that is zero when no period stands out and jumps when one does, and "
        "a picture that was saved at high quality, or resized, scores best",
    ),
    "banding": Reading(
        1,
        "judge",
        "a share of pixels beside steps that pass a threshold and have a partner across the band, "
        "which changes in whole windows and has no slope, and a picture that is dithered or "
        "smoothed until its steps are gone scores best",
    ),
    "banding_added": Reading(
        2,
        "judge",
        "a share of pixels beside steps of the test picture that the reference lacks, which "
        "changes in whole windows and has no slope, and a test picture copied from the reference, "
        "or one dithered until its steps are gone, scores best",
    ),
    "difference_brightness": Reading(3, "steer", _PART),
    "difference_detail": Reading(3, "steer", _PART),
    "difference_unrelated": Reading(3, "steer", _PART),
}
