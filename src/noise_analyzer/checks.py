"""The table of every check the analyzer makes, in one place, with the kind each one is.

A failed check means one of two things, and a person reads them differently:

- "wrong": the number may be wrong, because something the reading assumes does not hold here
  (too few pixels, noise that is not white, pictures that do not line up). `Result.checks_passed`
  speaks of these alone.
- "hide": the number is right as far as it goes, but the picture has places or strengths where a
  fault of this kind would not show, so a clean count there proves less than it seems to. Every
  check of this kind has a `reason` that says why the number still stands. `Result.could_hide`
  lists the failed ones.

`plain` is the short sentence a person sees where the check failed, in words that do not need
the check's name. A check that is not in this table is a test failure (tests/test_checks.py
reads the source for every name given to `Check`); the name of one that slipped through is
treated as "wrong", so it can only make a number look less safe.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

Kind = Literal["wrong", "hide"]


class _Checked(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def passed(self) -> bool: ...


KINDS_EXPLAINED = (
    "A failed check means one of two things. Each check has a kind. A check of the kind "
    '"wrong" failing means the number may be wrong, because something the reading assumes does '
    "not hold here; `checks_passed` is false when one of these failed. A check of the kind "
    '"hide" failing means the number is right as far as it goes, but the picture has places or '
    "strengths where a fault would not show; `checks_passed` is not touched, and the names of "
    "the failed ones are in `could_hide`. A reading with no value was not measured: its `value` is "
    "null, `checks_passed` is false and `details.reason` or the failed checks say why."
)


@dataclass(frozen=True)
class CheckInfo:
    kind: Kind
    plain: str
    reason: str = ""


def _wrong(plain: str) -> CheckInfo:
    return CheckInfo("wrong", plain)


def _hide(plain: str, reason: str) -> CheckInfo:
    return CheckInfo("hide", plain, reason)


CHECKS: dict[str, CheckInfo] = {
    # --- the noise level and the picture it was read from (measure.py, report.py) ---
    "enough_blocks": _wrong("too few 2 x 2 blocks to read the noise"),
    "few_blocks_excluded": _wrong(
        "too many blocks touch a pixel at a limit or on a piled-up level"
    ),
    "one_bell_curve": _wrong(
        "the block values do not follow one bell curve (flat areas, a second noise level or "
        "picture detail)"
    ),
    "median_not_tied": _wrong("many blocks share the median value, so the reading moves in jumps"),
    "enough_blocks_next_scale": _wrong(
        "too few blocks at the next scale to say if the noise is white"
    ),
    "next_scale_has_noise": _wrong("the next scale shows no noise to compare with"),
    "above_one_stored_step": _wrong(
        "the noise is under one step of the stored values, so it is read too coarsely"
    ),
    "little_clipping": _wrong("pixels at a limit lost part of their noise, so the noise reads low"),
    "noise_is_white": _wrong("the noise is not the same at every pixel (smoothed or patterned)"),
    # --- the second way to read the noise (patches.py) ---
    "enough_patches": _wrong("too few 5 x 5 patches for the second noise reading"),
    "flat_tail_long_enough": _wrong(
        "the scene fills most directions of a patch, so no part of it is noise alone"
    ),
    "tail_is_white": _wrong("the noise directions of a patch are unequal, as after smoothing"),
    "tail_follows_a_bell_curve": _wrong(
        "what is left in a patch after the scene is taken out is not a bell curve"
    ),
    "agrees_with_second_opinion": _wrong("the two ways of reading the noise disagree"),
    # --- the local noise map (localmap.py) ---
    "enough_windows_kept": _wrong(
        "too few windows of the map were kept to say how even the noise is"
    ),
    "share_kept": _wrong("most windows were marked as scene detail or smoothed noise"),
    # --- noise against brightness (brightness.py) ---
    "has_2x2_block": _wrong("the picture holds no 2 x 2 block"),
    "linear_data": _wrong(
        "the values are tone curved, so no straight line of noise against brightness is expected"
    ),
    "enough_bins": _wrong("too few brightness bins to fit a line"),
    "line_fitted": _wrong("the line of noise against brightness could not be solved"),
    "brightness_range": _wrong(
        "the brightnesses are too close together to tell the slope from the intercept"
    ),
    "brightness_spread_evenly": _wrong("the brightnesses sit in a few tones, so any line fits"),
    "line_fits": _wrong("the noise does not follow a straight line against brightness"),
    "weights_settle": _wrong("the fit of the line did not settle"),
    "intercept_not_below_zero": _wrong("the line gives a negative read noise, which no sensor has"),
    # --- stray pixels (stray.py) ---
    "has_3x3_window": _wrong("no pixel has a full 3 x 3 window of valid values"),
    "noise_level_read": _wrong(
        "no noise level could be read, so the bar rests on half a stored step alone"
    ),
    "more_than_noise_alone": _wrong(
        "no more pixels are flagged than honest noise gives, so they may all be honest"
    ),
    "strays_outnumber_other_marks": _wrong(
        "pixels that pass only the first rule outnumber the strays, so the marks may be scene"
    ),
    "share_under_breakdown": _wrong(
        "so many pixels are flagged that the noise level rises with them and the method breaks down"
    ),
    "residuals_follow_a_bell_curve": _wrong(
        "the residuals of the pixels do not follow the bell curve that honest noise gives"
    ),
    "strays_would_show": _hide(
        "in part of the picture a pixel 40 levels too bright or too dark would not show",
        "the count of flagged pixels is right as far as the rule goes; the check says where a "
        "wrong pixel would be hidden by the picture's own texture or noise, so a count of none "
        "there does not mean that none is there",
    ),
    "fine_detail_kept": _wrong(
        "the test picture lost or gained fine detail, which the difference holds as added pixels"
    ),
    # --- steps between flat bands (banding.py) ---
    "band_windows_valid": _wrong(
        "too many windows of 32 pixels hold an invalid, pinned or piled pixel, so the bands in the "
        "rest are all that was looked at"
    ),
    "bands_would_show": _hide(
        "in half of the picture or more a step of 1 level would not show over the grain, or the "
        "full scale is not known",
        "the share found is right as far as the rule goes; the check says where a step of 1 level "
        "would be hidden by the picture's own noise, so a share of none there does not mean that "
        "no band is there",
    ),
    # --- repeating patterns (periodic.py) ---
    "few_pixels_missing": _wrong(
        "too many pixels are invalid, so the floor of the spectrum is not trusted"
    ),
    "floor_exists": _wrong("the spectrum has no floor to measure patterns against"),
    "bins_follow_the_noise_law": _wrong(
        "the floor is not a noise floor here, so the count may take scene for pattern or miss a "
        "pattern"
    ),
    "no_strong_peak_turned_away": _hide(
        "a strong narrow peak was left out as the streak of a straight edge, and it may be a "
        "real stripe",
        "the patterns listed are real as far as the line test goes; the peak is named in the "
        "check, and it is either the streak of an edge or a stripe that lies where such a streak "
        "is, which one picture cannot tell",
    ),
    "quiet_bins_follow_the_noise_law": _hide(
        "the search behind scene detail does not work on this picture, so a stripe there may be "
        "missed",
        "the patterns listed come from the plain search, which has its own check; only the second "
        "search, which holds the scene's loud places down, is left out",
    ),
    # --- the block grid (blockgrid.py) ---
    "borders_and_comb_agree_on_the_place": _wrong(
        "the two ways to find a JPEG's tiles put them at different places, so the crop may be wrong"
    ),
    "borders_enough_for_a_period": _hide(
        "too few block borders to test the periods, so a grid of that period would not show",
        "a picture too small for a period holds no grid that could be read, and the grid found, "
        "or none, is right for the periods it could test; no number is made wrong by the periods "
        "left untested",
    ),
    "few_jumps_left_out": _hide(
        "so many jumps were left out as the picture's own edges that a grid in the rest may not "
        "show",
        "the grid found, or none, is right for the quiet part of the picture; the jumps taken "
        "out as edges are where a grid could hide",
    ),
    "jumps_are_above_the_floor": _hide(
        "the jumps between pixels are too small to say anything about a grid, so a weak grid "
        "would not show",
        "a grid weaker than the jumps of the picture itself cannot be told from them, and the "
        "result, none or a grid, is right for the grids strong enough to read; no number is "
        "made wrong by a grid that is too weak to see",
    ),
    # --- band borders in the reference (banding_reference.py) ---
    "reference_shows_its_steps": _hide(
        "the reference is too noisy to say for some band borders whether it has them too",
        "the borders counted are missing from the reference beyond its grain; those left open are "
        "not counted, so bands the test picture added may be among them",
    ),
    # --- ripples beside edges (ringing.py) ---
    "enough_straight_edges": _wrong(
        "too few blocks of the picture hold a straight, strong edge, so no average edge can be read"
    ),
    "ripples_would_show": _hide(
        "the edges are too noisy or too unlike each other for every ripple of 1% of the edge "
        "height to show in their average",
        "the swings found, or none, are right for ripples above the smallest one named in the "
        "details; a weaker ripple would not stand out of the scatter of the average edge, so a "
        "count of none does not mean that none is there",
    ),
    "ripples_have_an_owner": _hide(
        "the two pictures differ by ripples beside their edges, and neither one alone shows whose "
        "they are",
        "the value counts only ripples that are known to be the test picture's; the ripples of the "
        "difference are in the details with their strength, and they are either added by the test "
        "picture or lost from the reference",
    ),
    # --- the comparison with a reference (compare.py) ---
    "few_pixels_left_out": _wrong("too many pixels are left out of the comparison"),
    "enough_pixels": _wrong("too few pixels are shared to compare"),
    "has_structure": _wrong(
        "the picture has no detail that varies enough to measure the shift along this direction"
    ),
    "plane_fits": _wrong("the shift differs between parts of the picture (a warp or a zoom)"),
    "pictures_correlate": _wrong("the test picture's detail does not follow the reference's"),
    "whole_pixel_step_found": _wrong(
        "the whole pixel step looks wrong: what is left is over three quarters of a pixel"
    ),
    "fixed_in_both_directions": _wrong(
        "the picture varies in one direction only, so the shift along the bands cannot be read"
    ),
    "limits_match": _wrong("pixels sit at a limit in one picture and not in the other"),
    "few_holes": _wrong("too many pixels with no value lie near the detail that sets the shift"),
    "gain_known": _wrong("the gain could not be measured, so 1 and 0 are used"),
    "reference_has_contrast": _wrong("the reference has too little contrast to read the gain"),
    "reference_finer_than_its_steps": _wrong(
        "the reference is so flat that its own rounding to whole levels counts as contrast, "
        "which pulls the gain down"
    ),
    "shift_measured": _wrong("the shift could not be measured, so it stays in the difference"),
    "lined_up_as_said": _wrong(
        "the pictures were said to lie on each other, but the measured shift, the drift towards "
        "the edge or the detail says they do not"
    ),
    "shift_known": _wrong("the shift is not known, so the detail rings cannot be read"),
    "shift_not_needed": _wrong(
        "the shift is unknown and only rings where the reference has no detail are read"
    ),
    "texture_cancels": _wrong("the texture of the reference does not cancel from the difference"),
    "half_point_known": _wrong("the detail curve does not cross one half where it can be read"),
    "enough_rings": _wrong("no ring has enough independent values to be tested"),
    "unrelated_is_white": _wrong(
        "the part of the difference that is unrelated is not white noise (aliased or smoothed "
        "detail)"
    ),
    "agrees_with_unrelated_noise": _wrong(
        "the noise added to the test picture does not agree with the unrelated part of the "
        "difference"
    ),
}


def kind_of(name: str) -> Kind:
    """ "hide" or "wrong"; a name that is not in the table counts as "wrong"."""
    entry = CHECKS.get(name)
    return "wrong" if entry is None else entry.kind


def plain_of(name: str) -> str:
    """The short sentence for a check that failed; the name itself when it has none."""
    entry = CHECKS.get(name)
    return name if entry is None else entry.plain


def failed_of(checks: Iterable[_Checked], kind: Kind) -> tuple[str, ...]:
    """The names of the failed checks of one kind, in the order they were made."""
    return tuple(c.name for c in checks if not c.passed and kind_of(c.name) == kind)


def failed_words(checks: Iterable[_Checked]) -> str:
    """What a person reads for the failed checks: "may be wrong: ..." and "could hide something:
    ..." with the plain sentence of each and its name; an empty string when none failed."""
    checks = tuple(checks)
    parts = []
    heads: tuple[tuple[Kind, str], ...] = (
        ("wrong", "may be wrong"),
        ("hide", "could hide something"),
    )
    for kind, head in heads:
        names = failed_of(checks, kind)
        if names:
            parts.append(f"{head}: " + "; ".join(f"{plain_of(n)} ({n})" for n in names))
    return "; ".join(parts)


def verdict_words(checks: Iterable[_Checked]) -> str:
    """`failed_words`, or the words for no check failed."""
    return failed_words(checks) or "all checks passed"
