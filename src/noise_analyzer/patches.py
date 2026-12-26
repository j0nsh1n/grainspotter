"""A second way to measure the noise: the eigenvalues of 5 x 5 patches.

The median rule (`measure.py`) decides in advance where the scene is absent: in a Haar filter. A
regular texture breaks that bet. Here the picture shows which directions it leaves empty. Every
5 x 5 patch is a list of d = 25 numbers y = x + n. The covariance of the patches is the scene's
plus sigma^2 I for white noise, so every eigenvalue is the scene's plus sigma^2, and the
directions the scene leaves empty settle at sigma^2. The flat tail is found by the rule of Chen,
Zhu and Heng (2015): sort the eigenvalues, take the mean of those left, and if as many lie above
it as below it stop; otherwise drop the largest and go on. The page of the math walkthrough,
section 3, has the steps.

The reading means what `noise_level` means. Both measure the standard deviation of the stored
brightness about the scene, so both include the rounding of whole-step data (a variance of
step^2 / 12 that is white): 8-bit noise of 1 level reads sqrt(1 + 1 / 12) = 1.041 by both. That
holds while the noise is at least about half a stored step. Under that the rounding is no longer
white noise added to the picture, since a value moves to another level only now and then, and
the two readings leave it out in different amounts (flat grey with noise 0.3 reads 0.310 by the
patches and 0.246 by the median rule, against 0.416 with the rounding): see ROUNDING_BLIND_SPOT.

Which patches. Every patch is used, up to MAX_PATCHES. Beyond that, MAX_PATCHES of them are
taken by a fixed rule with no seed: the points of a low-discrepancy sequence (the plastic number
sequence of Roberts), which spreads over the picture and does not fall into step with a regular
texture the way a lattice of patches would. A patch with a pixel at a limit, piled up or invalid
is left out. The covariance is made from the patches taken from a window view of the picture, so
only the chosen patches are ever copied.

Scatter, measured. The products y_j y_k of different patches are uncorrelated for white noise,
so each entry of the covariance scatters as it would from independent patches, and the sum of
the squared eigenvalues does too. But entries of the same lag (a - b) share their pixel pairs, so
the 325 entries hold only 81 numbers and the eigenvalues spread and the tail mean scatters more
than for independent patches (a factor 2.4 with every position used). That has no clean formula,
so it was measured on white noise (see LOW_SCATTER) as a function of the share of positions used.

The pull of the rule, measured. On pure noise the sample eigenvalues are spread, the rule drops
the largest, and the mean of what is left sits below sigma^2. The pull is of the order of the
scatter (about one scatter at a few thousand patches), so the reading is corrected by it.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from noise_analyzer.image import WorkingImage
from noise_analyzer.result import Check, Result

PATCH = 5
DIM = PATCH * PATCH
# At most this many patches are used; the covariance is 25 x 25 and its error falls as one over
# the root of the count, so 100000 give a reading good to under 0.1%.
MAX_PATCHES = 100_000
# Below a few thousand patches the eigenvalues scatter widely (section 3 of the page): 3000 give
# a reading good to under 1%.
MIN_PATCHES = 3000
# With n patches the covariance has rank n - 1 at most: 24 of the 25 eigenvalues of 25 patches are
# 0, and the tail then reads 0 +- 0. A few more than 25 are no better; under this many there is
# no value, and above it the check enough_patches asks for MIN_PATCHES.
MIN_VALUE_PATCHES = 100
# The flat tail is the set of eigenvalues no higher than the white-noise range above the tail
# mean (see WHITE_RANGES); it must hold at least this many of the 25. White noise leaves 20 to
# 25 of them (measured), a regular weave 19, and a picture whose fine content fills the
# directions 5 to 10. The count the rule of Chen, Zhu and Heng keeps is not used for this: on
# pure noise it takes any value from 4 to 24, since it stops where the set happens to balance.
MIN_FLAT = 10
# The scatter of the reading, and the pull of the rule on pure noise, both of sigma itself, as a
# multiple of sigma / sqrt(patches), measured on white noise. Both depend on how densely the
# patches sit, because patches of the same lag share pixel pairs: with a tenth of the positions
# or less the patches behave like independent ones (0.45 for both); with every position the
# scatter is 1.09 and the pull 0.81. In between they are taken as straight lines (measured at
# 0.4, 0.7 and 1.0 of the positions, tests/test_patches.py).
LOW_SCATTER, FULL_SCATTER, SCATTER_KNEE = 0.45, 1.09, 0.15
LOW_PULL, FULL_PULL, PULL_KNEE = 0.45, 0.81, 0.4
# The eigenvalues of white noise lie within 2 sqrt(25 / n) of their mean above and below (the law
# of Marchenko and Pastur, for independent patches; the overlap of the patches widens it, so
# WHITE_RANGES times that, plus WHITE_FLOOR). Measured on white noise the highest eigenvalue of
# the flat tail and the lowest one both stay under 0.7 of that allowance; smoothed noise, whose
# noise eigenvalues are unequal, reaches 8.7 and a picture of fine grain 3.
WHITE_RANGES = 1.6
WHITE_FLOOR = 0.03
# The two readings agree when they differ by no more than this many of their combined scatters
# plus this share of the larger: as for added_noise against unrelated_noise.
AGREEMENT_SCATTERS = 3.0
AGREEMENT_SHARE = 0.10
_PLASTIC = 1.32471795724474602596
# The bell check: the root mean square of the tail projections over their median rule is 1 for
# normal values, and its scatter is the one of a ratio of two estimates of one scale from N values:
# sqrt(1.166^2 - 0.707^2) / sqrt(N) = 0.93 / sqrt(N) for independent values, N = patches x kept
# directions. Measured on white noise (64 x 64 to 700 x 700) it stayed between 0.6 and 1.33 of
# that, so the scatter is taken as BELL_SCATTER / sqrt(N). Rounding of whole-step data moves the
# ratio by under 0.002 from half a stored step of noise up (8 bit, noise 1 to 5 levels, 16
# levels apart), so BELL_ALLOWANCE covers it. Under half a step the projections turn into a
# few distinct values and the ratio is over the limit: 1.10 at noise 0.3, 1.03 at 0.4 and
# 280 and more at 0.2 of flat grey. The check fails there for the rounding alone, which
# ROUNDING_AT and WHY_ROUNDING say.
BELL_SCATTER = 1.2
BELL_SCATTERS = 3.0
BELL_ALLOWANCE = 0.002
# The rounding of the stored values decides the readings when the patches read noise under this
# share of the stored step (half a step: the rounding adds a variance of step^2 / 12 to sigma^2).
ROUNDING_AT = 0.5

# What a user can do about two readings that disagree, chosen by the failed check of the second
# reading, in the same words in the printed line, the note of the check and the blind spots.
WHY_TEXTURE = (
    "edges or texture fill the patch directions, so the patches read the scene as well as the "
    "noise, and the median rule is the better reading"
)
WHY_SMOOTHED = "smoothed noise lowers both readings, by different amounts"
WHY_MARKS = (
    "marks, edges, uneven noise or wild pixels: the patches are not all alike, so the tail is "
    "not noise alone and the median rule, which reads the typical patch, is the better reading"
)
WHY_ROUNDING = (
    "the noise is under half a stored step, where the rounding of the values, not marks or "
    "edges, decides both readings: they read it unequally and low, and the bell check fails "
    "for the rounding alone"
)
WHY_UNEVEN = (
    "uneven noise or a few wild pixels lift the patches, which take a mean of squares where the "
    "median rule ignores them"
)
WHY_MEDIAN_HIGH = (
    "fine texture lifts the median rule (a regular texture such as a weave doubles it) while the "
    "patches read it"
)
ROUNDING_BLIND_SPOT = (
    "noise under about half a stored step (0.5 level of 8 bits) is not read with its rounding "
    "alike by the two: flat grey with noise 0.3 reads 0.310 by the patches and 0.246 by the "
    "median rule, where both would read 0.416 with rounding as white noise; at 0.5 both are "
    "within 3%; the bell check also fails there for the rounding alone (ratio 1.10 at 0.3 and "
    "1.03 at 0.4, over 100 at 0.2, against a limit of about 1.005), and the reason given is "
    "the rounding, not marks or edges"
)
NARROW_BLIND_SPOT = "on narrow strips (5 to 7 rows high) the stated scatter is up to twice too wide"
PATCHES_BLIND_SPOTS = (
    "random fine texture (sand, foliage at a distance, film grain kept on purpose) fills the "
    "directions the noise is read in and lifts the reading, as the page says: the page's grain "
    "(noise smoothed by 1 2 1 in both directions, standard deviation 14) read 79% high under "
    "noise of 2, 26% high under noise of 4, 6% high under noise of 10 and 2% high under noise "
    "of 25; the median rule read it 158%, 57%, 13% and 3% high; the flat tail check marks it "
    "once the grain is a few times the noise or more",
    "a regular texture is read to within 6% (the page's weave, noise 1 to 25 on 8-bit data), "
    "which the median rule reads up to 16 times too high, but only while 10 or more of the 25 "
    "eigenvalues stay in the flat tail",
    "hard edges fill the patch directions as texture does (noise 1 on shapes with edges: the "
    "median rule read 1.04 and the patches 2.29): when the patches read higher and the flat tail "
    f"check failed, {WHY_TEXTURE}",
    "noise that is not white (smoothed, resized, demosaiced) has unequal eigenvalues and the "
    "rule averages their weak tail, so the reading is low; when the tail check failed, "
    f"{WHY_SMOOTHED} (Gaussian smoothing of 0.3 to 0.5 pixel already does it)",
    "noise that is uneven over the picture, or a few wild pixels (1% of the pixels at the "
    "ends of the range tripled the reading), is blended in as a mean of squares and lifts the "
    "reading, where the median rule ignores them; the check tail_follows_a_bell_curve fails "
    f"for them, and when the patches read higher and it failed, {WHY_MARKS}",
    "small random marks (text, a code, speckle) fill all 25 directions alike, so the flat tail "
    "looks long and white and the other checks pass while the reading is 1.13 to 25 times too "
    "high; they sit in some patches and not in others, noise is in all, so the tail "
    "projections have a long tail and the check tail_follows_a_bell_curve fails (the ratio of "
    "their root mean square to their median rule was 1.05 at noise 25 and 10.8 at noise 1 on "
    "marks, against 0.998 to 1.002 on noise alone at 300 x 300 and 0.98 to 1.01 at 60 x 60); "
    "marks that fill every patch alike do not show in it: fine random grain read up to 6.6 "
    "times too high with a ratio of 1.002 to 1.005, about the limit, and only the flat tail "
    "check marks it; and edges, which also lift the "
    "tail, fail it even where the reading is right to within 10% (30 seeds of the page's shapes: "
    "at noise 8 and 10 all 30 fail, at 15 29, at 20 19 and at 25 4; at noise 5 the reading is "
    "high and the flat tail check marks it)",
    ROUNDING_BLIND_SPOT,
    f"a picture of fewer than {MIN_VALUE_PATCHES} usable patches gives no value, and one of "
    f"fewer than {MIN_PATCHES} a value with a failed check: the eigenvalues scatter widely",
    NARROW_BLIND_SPOT,
)


def why_they_differ(
    larger: str, failed: tuple[str, ...] | list[str], rounding: bool = False
) -> str:
    """The reason to give for the larger reading, from the checks of the second reading that
    failed. When the noise is under half a stored step (`rounding`) it is the rounding, whichever
    is larger. When the patches are the larger: texture when the flat tail was too short, smoothed
    noise when only its tail is not white (both read low), marks, edges, uneven noise or wild
    pixels when the tail does not follow a bell curve, and the same without a check to show it
    when none failed. When the median rule is the larger: smoothed noise when the tail is
    not white, else fine texture lifts it."""
    if rounding:
        return WHY_ROUNDING
    if larger == "patches":
        if "flat_tail_long_enough" in failed:
            return WHY_TEXTURE
        if "tail_is_white" in failed:
            return WHY_SMOOTHED
        return WHY_MARKS if "tail_follows_a_bell_curve" in failed else WHY_UNEVEN
    return WHY_SMOOTHED if "tail_is_white" in failed else WHY_MEDIAN_HIGH


@dataclass(frozen=True)
class Patches:
    """What the patches gave: the eigenvalues, the tail kept and the reading."""

    sigma: float | None
    spread: float | None
    eigenvalues: tuple[float, ...]
    kept: int
    patches_used: int
    patches_valid: int
    patches_total: int
    uncorrected: float | None
    flat: int
    low_deviation: float | None
    allowed: float | None
    tail_ratio: float | None = None
    tail_limit: float | None = None


def _blocked(bad: np.ndarray) -> np.ndarray:
    """For each patch origin, whether the patch holds a pixel marked in `bad`."""
    rows, cols = bad.shape
    ps = np.cumsum(np.cumsum(bad.astype(np.int32), axis=0), axis=1)
    ps = np.pad(ps, ((1, 0), (1, 0)))
    sums = (
        ps[PATCH:, PATCH:]
        - ps[: rows - PATCH + 1, PATCH:]
        - ps[PATCH:, : cols - PATCH + 1]
        + ps[: rows - PATCH + 1, : cols - PATCH + 1]
    )
    return sums > 0


def _spread_over(valid: np.ndarray | None, ph: int, pw: int) -> np.ndarray:
    """Up to MAX_PATCHES origins (as row * pw + column) over the picture, by the plastic number
    sequence: the same picture always gives the same patches."""
    a1, a2 = 1 / _PLASTIC, 1 / _PLASTIC**2
    taken = np.empty(0, dtype=np.int64)
    start, block = 0, 2 * MAX_PATCHES
    while taken.size < MAX_PATCHES and start < 20 * MAX_PATCHES:
        i = np.arange(start, start + block, dtype=np.float64)
        y = ((0.5 + a2 * i) % 1.0 * ph).astype(np.int64)
        x = ((0.5 + a1 * i) % 1.0 * pw).astype(np.int64)
        lin = y * pw + x
        if valid is not None:
            lin = lin[valid[lin]]
        taken = np.concatenate([taken, lin])
        _, first = np.unique(taken, return_index=True)
        taken = taken[np.sort(first)]
        start += block
    return taken[:MAX_PATCHES]


def chen_rule(eigenvalues: np.ndarray) -> tuple[float, int]:
    """The mean of the flat tail of the sorted eigenvalues and how many were kept: drop the
    largest until as many lie above the mean as below it."""
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    for drop in range(ev.size):
        tail = ev[drop:]
        mean = float(tail.mean())
        if int(np.sum(tail > mean)) == int(np.sum(tail < mean)):
            return mean, int(tail.size)
    return float(ev[-1]), 1


def patch_covariance(patches: np.ndarray) -> np.ndarray:
    """The 25 x 25 covariance of the rows of `patches` about their mean."""
    patches = np.asarray(patches, dtype=np.float64)
    centred = patches - patches.mean(axis=0)
    return centred.T @ centred / max(patches.shape[0] - 1, 1)


def _tail_ratio(chosen: np.ndarray, tail_vectors: np.ndarray) -> float:
    """Root mean square of the patches projected on the kept tail directions over their median
    rule, median(|t|) / 0.6745. For noise the projections are normal and the two agree; marks
    that sit in some patches and not in others give long tails and a larger root mean square."""
    t = (chosen - chosen.mean(axis=0)) @ tail_vectors
    rms = math.sqrt(float(np.mean(t * t)))
    rule = float(np.median(np.abs(t))) / 0.6744897501960817
    if rule > 0:
        return rms / rule
    return 1.0 if rms == 0 else math.inf


def analyze_patches(image: WorkingImage) -> Patches:
    rows, cols = image.luma.shape
    ph, pw = rows - PATCH + 1, cols - PATCH + 1
    if ph < 1 or pw < 1:
        return Patches(None, None, (), 0, 0, 0, 0, None, 0, None, None)
    total = ph * pw
    bad = image.at_low | image.at_high | image.piled | image.invalid
    blocked = _blocked(bad) if bool(bad.any()) else None
    valid = None if blocked is None else (~blocked).ravel()
    n_valid = total if valid is None else int(np.count_nonzero(valid))
    if n_valid < MIN_VALUE_PATCHES:
        return Patches(None, None, (), 0, 0, n_valid, total, None, 0, None, None)
    if n_valid <= MAX_PATCHES:
        lin = np.arange(total, dtype=np.int64) if valid is None else np.flatnonzero(valid)
    else:
        lin = _spread_over(valid, ph, pw)
    windows = sliding_window_view(image.luma, (PATCH, PATCH))
    chosen = windows[lin // pw, lin % pw].reshape(lin.size, DIM).astype(np.float64)
    values, vectors = np.linalg.eigh(patch_covariance(chosen))
    eigenvalues = np.maximum(values[::-1], 0.0)
    variance, kept = chen_rule(eigenvalues)
    tail_ratio = _tail_ratio(chosen, vectors[:, :kept])
    tail_limit = 1 + BELL_ALLOWANCE + BELL_SCATTERS * BELL_SCATTER / math.sqrt(lin.size * kept)
    n = int(lin.size)
    raw = math.sqrt(variance)
    density = n / n_valid
    pull = LOW_PULL + (FULL_PULL - LOW_PULL) * max(density - PULL_KNEE, 0.0) / (1 - PULL_KNEE)
    scatter = LOW_SCATTER + (FULL_SCATTER - LOW_SCATTER) * max(density - SCATTER_KNEE, 0.0) / (
        1 - SCATTER_KNEE
    )
    sigma = raw / (1 - pull / math.sqrt(n))
    allowed = WHITE_RANGES * 2 * math.sqrt(DIM / n) + WHITE_FLOOR
    flat = int(np.sum(eigenvalues <= variance * (1 + allowed)))
    low = float((variance - eigenvalues.min()) / variance) if variance > 0 else 0.0
    return Patches(
        sigma,
        scatter * sigma / math.sqrt(n),
        tuple(float(v) for v in eigenvalues),
        kept,
        n,
        n_valid,
        total,
        raw,
        flat,
        low,
        allowed,
        tail_ratio,
        tail_limit,
    )


def patches_reading(found: Patches, image: WorkingImage) -> Result:
    """`noise_level_second_opinion`: sigma from the eigenvalues of the patches, in the units of
    `noise_level`."""
    checks = (
        Check(
            "enough_patches",
            found.patches_used >= MIN_PATCHES,
            f"{found.patches_used} usable 5 x 5 patches; {MIN_PATCHES} wanted, below which the "
            "eigenvalues scatter widely",
            found.patches_used,
        ),
    )
    details: dict[str, float | int | str | None] = {
        "patches_used": found.patches_used,
        "patches_usable": found.patches_valid,
        "patches_in_picture": found.patches_total,
        "patches_left_out": found.patches_total - found.patches_valid,
        "patches_chosen_by": "all"
        if found.patches_used == found.patches_valid
        else ("a fixed spread over the picture, no seed"),
    }
    if found.sigma is None:
        details["reason"] = (
            f"{found.patches_valid} usable patches; under {MIN_VALUE_PATCHES} the covariance of "
            "25 values has too little rank to read a noise level from"
        )
        return Result(
            "noise_level_second_opinion", None, "file units", None, checks, details,
            PATCHES_BLIND_SPOTS,
        )  # fmt: skip
    assert found.low_deviation is not None and found.allowed is not None
    details["eigenvalues_kept"] = found.kept
    details["eigenvalues_dropped"] = DIM - found.kept
    details["eigenvalues_in_flat_range"] = found.flat
    details["eigenvalues_total"] = DIM
    details["reading_before_correction"] = found.uncorrected
    if not (image.white_assumed and image.above_white) and found.sigma > 0:
        details["in_8bit_levels"] = found.sigma / image.white * 255
    if image.step is not None:
        details["noise_under_half_a_stored_step"] = found.sigma < ROUNDING_AT * image.step
    checks += (
        Check(
            "flat_tail_long_enough",
            found.flat >= MIN_FLAT,
            f"{found.flat} of the 25 eigenvalues lie within {found.allowed:.2f} above the tail "
            f"mean, the range white noise gives; {MIN_FLAT} wanted: with fewer the scene fills "
            "most directions of the patch and no eigenvalue is noise alone",
            found.flat,
        ),
        Check(
            "tail_is_white",
            found.low_deviation <= found.allowed,
            "the smallest eigenvalue should lie within "
            f"{found.allowed:.2f} of the tail mean, the range white noise gives; further below "
            "means the noise eigenvalues are unequal, as they are after smoothing",
            found.low_deviation / found.allowed,
        ),
    )
    if found.tail_ratio is not None and found.tail_limit is not None:
        details["tail_rms_over_median_rule"] = found.tail_ratio
        checks += (
            Check(
                "tail_follows_a_bell_curve",
                found.tail_ratio <= found.tail_limit,
                "the patches projected on the kept tail directions should be normal when only "
                "noise is left there, so their root mean square and their median rule "
                "(median of the absolute values over 0.6745) agree; the ratio "
                f"{found.tail_ratio:.4f} may be {found.tail_limit:.4f} at most (1, the rounding of "
                f"whole-step data, and {BELL_SCATTERS:g} scatters measured on white noise for "
                f"{found.patches_used} patches); marks that sit in some patches and not in "
                "others, uneven noise and wild pixels make the tail long, and then the reading "
                f"is a blend; noise under {ROUNDING_AT:g} of a stored step fails it for the "
                "rounding alone",
                found.tail_ratio,
            ),
        )
    return Result(
        "noise_level_second_opinion",
        found.sigma,
        "file units",
        found.spread,
        checks,
        details,
        PATCHES_BLIND_SPOTS,
    )


def with_second_opinion(level: Result, second: Result) -> Result:
    """`noise_level` with the agreement check, and a detail that says which reading is larger.

    The two may differ by AGREEMENT_SCATTERS of their combined scatters plus AGREEMENT_SHARE of
    the larger. Without a value from the second reading there is no check and the details say
    so. The two are compared only when the second reading passes all of its own checks: one that
    failed a check is wrong on scenes where it fails (film grain, texture, edges, smoothing), and
    held against the median rule it raised an alarm on 21 of 277 readings where the median rule
    was right; no wrong reading had this check as its only warning. Then the check passes and
    its note says that nothing was compared and which check failed; the details keep both
    values. The check adds nothing to a value, so the version of `noise_level` stays.
    """
    if level.value is None or second.value is None:
        why = "not checked: the second opinion has no value, so there is nothing to compare with"
        return replace(level, details={**level.details, "agrees_with_second_opinion": why})
    scatter = math.hypot(level.spread or 0.0, second.spread or 0.0)
    larger_value = max(level.value, second.value)
    allowed = AGREEMENT_SCATTERS * scatter + AGREEMENT_SHARE * larger_value + 1e-12
    difference = level.value - second.value
    if level.value == second.value:
        larger = "equal"
    else:
        larger = "median rule" if level.value > second.value else "patches"
    failed = [c.name for c in second.checks if not c.passed]
    reason = why_they_differ(
        larger, failed, second.details.get("noise_under_half_a_stored_step") is True
    )
    note = (
        "the median rule (noise_level) and the eigenvalues of 5 x 5 patches "
        "(noise_level_second_opinion) should agree within "
        f"{AGREEMENT_SCATTERS:g} combined scatters and {AGREEMENT_SHARE:.0%} of the larger; "
        f"the {larger} reading is the larger, and the likely reason, from the checks of the "
        f"patches, is that {reason}. The value is the difference in units of what is allowed"
    )
    compared = not failed
    if not compared:
        note = (
            "not compared: the second reading (noise_level_second_opinion) failed "
            f"{', '.join(failed)}, so it is not held against the median rule and this check "
            f"passes whatever the difference. {note}"
        )
    check = Check(
        "agrees_with_second_opinion",
        abs(difference) <= allowed or not compared,
        note,
        difference / allowed,
    )
    return replace(
        level,
        checks=level.checks + (check,),
        details={
            **level.details,
            "larger_of_median_and_patches": larger,
            "likely_reason_they_differ": reason,
            "second_opinion": second.value,
            "agreement_compared": compared,
        },
    )


def patches_block(found: Patches, level: Result, second: Result, image: WorkingImage) -> dict:
    """The `noise_second_opinion` block of the report: both readings and the 25 eigenvalues."""
    agree = next((c for c in level.checks if c.name == "agrees_with_second_opinion"), None)
    return {
        "unit": "file units",
        "median_rule": level.value,
        "median_rule_spread": level.spread,
        "patches": second.value,
        "patches_spread": second.spread,
        "agree": None
        if agree is None or level.details.get("agreement_compared") is False
        else agree.passed,
        "compared": level.details.get("agreement_compared"),
        "larger": level.details.get("larger_of_median_and_patches"),
        "eigenvalues": list(found.eigenvalues),
        "eigenvalues_kept": found.kept if found.sigma is not None else None,
        "patches_used": found.patches_used,
        "meaning": (
            "noise_level is the median rule and stays the main number; this is a second way to "
            "measure the same quantity, the eigenvalues of the covariance of 5 x 5 patches by "
            "the rule of Chen, Zhu and Heng. Both include the rounding of whole-step data. When "
            "this reading passes all of its own checks and they disagree beyond their scatters, "
            "noise_level carries a failed check agrees_with_second_opinion and both are shown; "
            "when this reading failed a check the two are not compared, that check passes and "
            "says so"
        ),
    }
