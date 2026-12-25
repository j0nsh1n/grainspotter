"""The table of every reading the analyzer gives, in one place.

`version` is a whole number that goes up whenever the same picture could give another value
for that reading: a change of the formula, of a constant that moves values, of the order of the
sums by more than rounding, or of a rule that decides which pixels count. A change that cannot
move a value (a faster way to the same numbers, a new check, new words) leaves it alone. The
number is in the report beside each reading and on `Result.version`, so a stored score can be
told from one that a later release would compute differently. tests/test_pins.py stores the
values of every reading on a few fixed pictures and fails when one moves while its version here
stayed.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    version: int


READINGS: dict[str, Reading] = {
    "noise_level": Reading(1),
    "clipped_fraction": Reading(1),
    "whiteness_ratio": Reading(1),
    "difference_mean": Reading(1),
    "difference_rms": Reading(1),
    "shift_x": Reading(1),
    "shift_y": Reading(1),
    "gain": Reading(1),
    "offset": Reading(1),
    "added_noise": Reading(1),
    "detail_kept_half": Reading(1),
    "unrelated_noise": Reading(1),
    "difference_brightness": Reading(1),
    "difference_detail": Reading(1),
    "difference_unrelated": Reading(1),
}
