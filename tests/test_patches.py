"""The second way to measure the noise: eigenvalues of 5 x 5 patches by the rule of Chen, Zhu and
Heng. Planted noise on scenes, the rule on crafted eigenvalues, the covariance against numpy,
the choice of patches, the scatter and the pull of the rule measured on white noise, the page's
weave and grain, uneven noise, stray pixels, small and constant pictures, holes, the agreement
check on noise_level, and the report and the printed line."""

import json
import math
import time
from dataclasses import replace

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from noise_analyzer import from_array
from noise_analyzer import patches as patches_module
from noise_analyzer.cli import main, second_opinion_line
from noise_analyzer.measure import compute_bands, noise_level
from noise_analyzer.pairs import analyze_pairs
from noise_analyzer.patches import (
    DIM,
    PATCH,
    analyze_patches,
    chen_rule,
    patch_covariance,
    patches_reading,
    with_second_opinion,
)
from noise_analyzer.readings import READINGS
from noise_analyzer.report import analyze, analyze_all
from noise_analyzer.result import Check, Result

# --- scenes of the page (docs/walkthrough/core.js), ported ---------------------------------------


def ramp(n):
    return np.tile(16 + 224 * np.arange(n) / (n - 1), (n, 1))


def weave(n):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    t = 2 * math.pi
    return (
        128
        + 22 * np.cos(t * (x / 4 + y / 5))
        + 16 * np.cos(t * (x / 3.2 - y / 6.4))
        + 12 * np.cos(t * (y / 3.6))
    )


def grain(n, seed=7):
    raw = np.random.default_rng(seed).standard_normal((n, n))
    p = np.pad(raw, 1, mode="edge")
    k = (1, 2, 1)
    soft = sum(k[i] * k[j] * p[i : i + n, j : j + n] for i in range(3) for j in range(3)) / 16
    return 128 + 14 * soft / soft.std()


def blobs(n, seed):
    """A smooth scene: a ramp and a few broad Gaussian bumps."""
    rg = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    out = 80 + 60 * x + 30 * y
    for _ in range(5):
        cx, cy, w = rg.random(), rg.random(), 0.05 + 0.15 * rg.random()
        out = out + 50 * rg.uniform(-1, 1) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w * w))
    return out


def shapes(n):
    y, x = np.mgrid[0:n, 0:n] / n
    val = 90 + 50 * y + 60 * np.exp(-((x - 0.75) ** 2 + (y - 0.78) ** 2) / (2 * 0.08**2))
    val = np.where(y - 0.6 > 0.35 * x, 170, val)
    val = np.where((x - 0.3) ** 2 + (y - 0.33) ** 2 < 0.18**2, 205, val)
    return np.where((x >= 0.55) & (x < 0.9) & (y >= 0.15) & (y < 0.45), 45, val)


def working(pixels, white=255.0):
    return from_array(pixels, transfer="linear", white=white)


def noisy(clean, sigma, seed, eight_bit=True):
    y = clean + sigma * np.random.default_rng(seed).standard_normal(clean.shape)
    return np.clip(np.rint(y), 1, 254) if eight_bit else y


def both(pixels, white=255.0):
    """The step-1 noise level with its agreement check, and the second opinion."""
    image = working(pixels, white)
    found = analyze_patches(image)
    second = patches_reading(found, image)
    return with_second_opinion(analyze(image)[0], second), second, found


def agrees(level):
    return next(c for c in level.checks if c.name == "agrees_with_second_opinion").passed


def failed(result):
    return [c.name for c in result.checks if not c.passed]


# --- the rule ------------------------------------------------------------------------------------


def test_the_rule_drops_the_largest_until_as_many_lie_above_the_mean_as_below():
    # the mean of all six is 2.5 with one above and five below: drop 10; the five left have mean
    # 1.0, two above (1.1 and 1.2) and two below (0.9 and 0.8), the one at 1.0 on the mean
    mean, kept = chen_rule(np.array([0.8, 10.0, 1.1, 1.0, 0.9, 1.2]))
    assert (mean, kept) == (pytest.approx(1.0), 5)
    # equal eigenvalues are balanced at once and nothing is dropped
    assert chen_rule(np.full(25, 3.0)) == (3.0, 25)
    # two large ones, then balance: [50, 20, 1.2, 1.1, 1.0, 0.9, 0.8]
    mean, kept = chen_rule(np.array([1.2, 50.0, 1.1, 20.0, 1.0, 0.9, 0.8]))
    assert (mean, kept) == (pytest.approx(1.0), 5)
    # [10, 4, 1] has mean 5 with one above and two below: drop 10; [4, 1] has one above, one below
    assert chen_rule(np.array([10.0, 4.0, 1.0])) == (2.5, 2)


def test_the_covariance_of_the_chosen_patches_is_that_of_numpys_on_the_patches_one_by_one():
    rg = np.random.default_rng(1)
    luma = 100 + 7 * rg.standard_normal((40, 37)) + np.arange(37)[None, :] * 0.5
    image = working(luma)
    everything = sliding_window_view(image.luma, (PATCH, PATCH)).reshape(-1, DIM)
    assert np.allclose(patch_covariance(everything), np.cov(everything.T), rtol=1e-12)
    found = analyze_patches(image)
    expected = np.sort(np.linalg.eigvalsh(np.cov(everything.T)))[::-1]
    assert found.patches_used == 36 * 33 == everything.shape[0]
    assert np.allclose(found.eigenvalues, expected, rtol=1e-9, atol=1e-9)


# --- which patches ------------------------------------------------------------------------------


@pytest.mark.parametrize("mask_name", ["at_low", "at_high", "piled", "invalid"])
def test_a_patch_with_a_pixel_at_a_limit_piled_up_or_invalid_is_left_out_and_all_others_used(
    mask_name,
):
    rg = np.random.default_rng(2)
    image = working(np.clip(np.rint(100 + 8 * rg.standard_normal((60, 70))), 1, 254))
    mask = np.zeros((60, 70), bool)
    mask[10, 10] = mask[30:32, 40:43] = mask[55, 69] = True
    image = replace(image, **{mask_name: mask})
    by_hand = sum(1 for y in range(56) for x in range(66) if not mask[y : y + 5, x : x + 5].any())
    found = analyze_patches(image)
    assert found.patches_used == found.patches_valid == by_hand
    assert found.patches_total == 56 * 66 and by_hand < found.patches_total - 25
    reading = patches_reading(found, image)
    assert reading.details["patches_left_out"] == found.patches_total - by_hand
    # a wild value in a masked pixel reaches no patch that is used
    wild = image.luma.copy()
    wild[mask] = 1e6
    assert analyze_patches(replace(image, luma=wild)).eigenvalues == found.eigenvalues


def test_more_patches_than_the_limit_are_chosen_by_a_fixed_rule_spread_over_the_picture(
    monkeypatch,
):
    monkeypatch.setattr(patches_module, "MAX_PATCHES", 700)
    rg = np.random.default_rng(3)
    luma = 128 + 5 * rg.standard_normal((90, 120))
    image = working(luma)
    a, b = analyze_patches(image), analyze_patches(image)
    assert a.patches_used <= 700 and a.patches_used > 500  # unique origins of the sequence
    assert a.patches_valid == a.patches_total == 86 * 116
    assert a.eigenvalues == b.eigenvalues  # no seed: the same picture, the same patches
    # spread: the positions reach every part of the frame and every residue of 8 in both
    # directions, so a regular texture of period 8 is not met at one phase only
    lin = patches_module._spread_over(None, 86, 116)
    ys, xs = lin // 116, lin % 116
    assert ys.min() <= 1 and ys.max() >= 84 and xs.min() <= 1 and xs.max() >= 114
    assert set(ys % 8) == set(range(8)) and set(xs % 8) == set(range(8))
    counts = np.histogram2d(ys, xs, bins=(4, 4), range=((0, 86), (0, 116)))[0]
    assert counts.min() >= 0.6 * counts.mean()
    assert len(set(lin.tolist())) == lin.size


def test_when_most_patches_are_invalid_the_choice_still_reaches_the_limit_from_those_that_are_left(
    monkeypatch,
):
    monkeypatch.setattr(patches_module, "MAX_PATCHES", 1000)
    rg = np.random.default_rng(4)
    luma = 128 + 5 * rg.standard_normal((200, 200))
    luma[:, 100:] = np.nan
    found = analyze_patches(working(luma))
    assert found.patches_valid > 1000 and found.patches_used == 1000
    # the invalid half (stored as 0) reaches none of them: the reading stays near 5
    assert found.sigma == pytest.approx(5.0, abs=4 * found.spread + 0.005)
    valid = np.zeros((196, 196), bool)
    valid[:, :95] = True
    lin = patches_module._spread_over(valid.ravel(), 196, 196)
    assert valid.ravel()[lin].all() and lin.size == 1000


def test_with_barely_more_positions_than_patches_the_sequence_gives_each_origin_once(monkeypatch):
    monkeypatch.setattr(patches_module, "MAX_PATCHES", 700)
    lin = patches_module._spread_over(None, 30, 30)  # 900 positions, 700 wanted
    assert lin.size == 700 and len(set(lin.tolist())) == 700


# --- the scatter and the pull of the rule on white noise (measured) -----------------------------


@pytest.mark.parametrize(
    "shape, cap, draws",
    [((64, 64), None, 150), ((128, 128), 6000, 150), ((128, 128), 500, 150)],
)
def test_on_white_noise_the_reading_is_unbiased_and_its_printed_scatter_is_the_measured_one(
    monkeypatch, shape, cap, draws
):
    # every position (density 1), about a third of them and about a thirtieth
    if cap is not None:
        monkeypatch.setattr(patches_module, "MAX_PATCHES", cap)
    rg = np.random.default_rng(10)
    ratio, printed, raw = [], [], []
    for _ in range(draws):
        found = analyze_patches(working(128 + 5 * rg.standard_normal(shape)))
        assert found.sigma is not None and found.spread is not None and found.uncorrected
        ratio.append(found.sigma / 5)
        raw.append(found.uncorrected / 5)
        printed.append(found.spread / 5)
    ratio, raw = np.array(ratio), np.array(raw)
    se = ratio.std() / math.sqrt(draws)
    # unbiased within 3 standard errors of the mean of the draws (and under 0.5%)
    assert abs(ratio.mean() - 1) <= 3 * se + 0.002
    # the printed scatter is the measured one within 25% (the scatter of a scatter over 150
    # draws is 6%)
    assert np.mean(printed) == pytest.approx(ratio.std(), rel=0.25)
    # the rule's own pull is real: without the correction the same draws sit low by more than
    # 3 standard errors
    assert raw.mean() - 1 < -3 * se


def test_the_pull_of_the_rule_on_pure_noise_is_about_one_scatter_and_is_taken_out():
    rg = np.random.default_rng(11)
    for shape in ((64, 64), (200, 200)):
        raw, fixed, spread = [], [], []
        for _ in range(80):
            f = analyze_patches(working(128 + 5 * rg.standard_normal(shape)))
            raw.append(f.uncorrected / 5)
            fixed.append(f.sigma / 5)
            spread.append(f.spread / 5)
        pull = 1 - np.mean(raw) / np.mean(fixed)
        assert 0.4 * np.mean(spread) < pull < 1.6 * np.mean(spread), (shape, pull)


def test_the_reading_on_a_big_white_picture_uses_100000_patches_and_is_within_a_third_of_percent():
    rg = np.random.default_rng(12)
    image = working(128 + 5 * rg.standard_normal((700, 900)))
    found = analyze_patches(image)
    assert found.patches_used == patches_module.MAX_PATCHES
    assert found.patches_total == 696 * 896
    assert found.sigma == pytest.approx(5.0, abs=4 * found.spread + 0.005)


# --- whole-step data: the same sense as noise_level ---------------------------------------------


@pytest.mark.parametrize("sigma", [1.0, 2.0, 3.0, 5.0])
def test_8_bit_noise_is_read_with_its_rounding_as_noise_level_reads_it(sigma):
    truth = math.sqrt(sigma**2 + 1 / 12)
    ratios_patches, ratios_median = [], []
    for seed in range(6):
        level, second, _ = both(noisy(np.full((256, 256), 128.0), sigma, seed))
        ratios_patches.append(second.value / truth)
        ratios_median.append(level.value / truth)
        assert agrees(level)
    assert np.mean(ratios_patches) == pytest.approx(1.0, abs=0.012)
    assert np.mean(ratios_median) == pytest.approx(1.0, abs=0.012)


def test_data_stored_16_apart_reads_the_noise_with_the_rounding_of_its_own_step():
    rg = np.random.default_rng(13)
    levels = np.rint((30000 + 40 * rg.standard_normal((300, 300))) / 16) * 16
    level, second, _ = both(levels, white=65535.0)
    truth = math.sqrt(40**2 + 16**2 / 12)
    assert second.value == pytest.approx(truth, rel=0.02)
    assert level.value == pytest.approx(truth, rel=0.02)
    assert agrees(level)


def test_float_noise_has_no_rounding_to_add():
    rg = np.random.default_rng(14)
    _, second, _ = both(0.5 + 0.02 * rg.standard_normal((300, 300)), white=1.0)
    assert second.value == pytest.approx(0.02, rel=0.02)


# --- scenes -------------------------------------------------------------------------------------


@pytest.mark.parametrize("scene", ["ramp", "blobs"])
@pytest.mark.parametrize("sigma", [1, 2, 4, 10, 25])
def test_smooth_scenes_with_noise_from_1_to_25_are_read_within_5_percent(scene, sigma):
    truth = math.sqrt(sigma**2 + 1 / 12)
    for seed in range(3):
        clean = ramp(256) if scene == "ramp" else blobs(256, seed)
        if sigma == 25:  # keep the noisy values off the limits
            clean = 60 + 0.5 * (clean - 60)
        level, second, _ = both(noisy(clean, sigma, seed))
        assert second.value == pytest.approx(truth, rel=0.05), seed
        assert not failed(second), failed(second)


@pytest.mark.parametrize("sigma", [1, 2, 4, 10, 25])
def test_the_pages_weave_is_read_within_6_percent_where_the_median_rule_reads_far_too_high(sigma):
    truth = math.sqrt(sigma**2 + 1 / 12)
    for seed in range(3):
        level, second, found = both(noisy(weave(256), sigma, seed))
        assert second.value == pytest.approx(truth, rel=0.06)
        assert level.value > (1.15 if sigma <= 10 else 0.5) * truth
        assert not agrees(level) or sigma > 10
        assert not failed(second)
        assert found.flat >= 15  # six stripe directions stay out of the tail, nineteen are in it


def test_at_noise_10_the_median_rule_reads_the_weave_about_twice_the_truth_as_the_page_says():
    level, second, _ = both(noisy(weave(256), 10, 0))
    truth = math.sqrt(100 + 1 / 12)
    assert 1.8 < level.value / truth < 2.2
    assert second.value == pytest.approx(truth, rel=0.06)


def test_random_fine_grain_reads_high_by_the_numbers_the_blind_spot_gives():
    spot = " ".join(patches_module.PATCHES_BLIND_SPOTS)
    for sigma, patches_says, median_says in (
        (2, "79%", "158%"),
        (4, "26%", "57%"),
        (10, "6%", "13%"),
        (25, "2%", "3%"),
    ):
        assert f"{patches_says} high under noise of {sigma}" in spot
        assert f"{median_says}" in spot
        level, second, found = both(noisy(grain(256), sigma, 0, eight_bit=False))
        # the grain has a standard deviation of 14, its own part of the eigenvalues
        assert second.value / sigma - 1 == pytest.approx(float(patches_says[:-1]) / 100, abs=0.15)
        assert level.value / sigma - 1 == pytest.approx(float(median_says[:-1]) / 100, abs=0.2)
    # grain well above the noise is marked: the flat tail is too short
    _, second, _ = both(noisy(grain(256), 4, 0, eight_bit=False))
    assert "flat_tail_long_enough" in failed(second)


def test_hard_edged_shapes_read_high_at_low_noise_and_the_flat_tail_check_says_so():
    level, second, found = both(noisy(shapes(256), 2, 0))
    assert second.value > 1.4 * level.value
    assert "flat_tail_long_enough" in failed(second)
    # the second reading is the one that is wrong here, so the two are not compared
    assert agrees(level) and level.details["agreement_compared"] is False
    assert level.value == pytest.approx(math.sqrt(4 + 1 / 12), rel=0.03)
    # at noise 25 the reading is right and the two agree, yet the edges still fail the bell
    # check for 4 of 30 seeds (the first of them is 0): the blind spot of that check says so
    level, second, _ = both(noisy(shapes(256), 25, 0))
    assert second.value == pytest.approx(25, rel=0.05) and agrees(level)
    assert failed(second) == ["tail_follows_a_bell_curve"]
    level, second, _ = both(noisy(shapes(256), 25, 2))
    assert second.value == pytest.approx(25, rel=0.05) and not failed(second)


def test_shapes_at_noise_25_fail_the_bell_check_for_4_of_30_seeds_with_the_reading_right():
    fails = 0
    for seed in range(30):
        level, second, _ = both(noisy(shapes(256), 25, seed))
        assert second.value == pytest.approx(25, rel=0.05)
        fails += "tail_follows_a_bell_curve" in failed(second)
    assert fails == 4
    spots = " ".join(patches_module.PATCHES_BLIND_SPOTS)
    assert "at 20 19 and at 25 4" in spots and "30 seeds" in spots


def test_the_ratio_on_noise_alone_is_stated_for_the_picture_sizes_it_was_measured_on():
    spots = " ".join(patches_module.PATCHES_BLIND_SPOTS)
    assert "0.998 to 1.002 on noise alone at 300 x 300 and 0.98 to 1.01 at 60 x 60" in spots
    rg = np.random.default_rng(55)
    for side, low, high in ((300, 0.997, 1.003), (60, 0.97, 1.015)):
        ratios = []
        for sigma in (1, 5, 25):
            for _ in range(8):
                pic = np.clip(np.rint(120 + sigma * rg.standard_normal((side, side))), 1, 254)
                ratios.append(analyze_patches(working(pic)).tail_ratio)
        assert low < min(ratios) and max(ratios) < high


def test_uneven_noise_lifts_the_patches_above_the_median_and_the_two_are_not_compared():
    n = 256
    rg = np.random.default_rng(15)
    sigma = np.tile(np.linspace(2, 14, n), (n, 1))
    level, second, _ = both(np.rint(ramp(n) + sigma * rg.standard_normal((n, n))))
    assert second.value > 1.15 * level.value
    assert "tail_follows_a_bell_curve" in failed(second)
    # the second reading failed a check, so the two are not compared; the median rule, which the
    # uneven noise blends, still carries its own failed check
    assert agrees(level) and level.details["agreement_compared"] is False
    assert "one_bell_curve" in failed(level)
    check = next(c for c in level.checks if c.name == "agrees_with_second_opinion")
    assert level.details["larger_of_median_and_patches"] == "patches"
    assert check.note.startswith("not compared") and "tail_follows_a_bell_curve" in check.note
    assert "the patches reading is the larger" in check.note


@pytest.mark.parametrize("share", [0.01, 0.003])
def test_stray_pixels_lift_the_patches_which_take_a_mean_and_the_median_rule_ignores_them(share):
    n = 256
    rg = np.random.default_rng(16)
    y = ramp(n) + 5 * rg.standard_normal((n, n))
    hit = rg.random((n, n)) < share
    y = np.where(hit, np.where(rg.random((n, n)) < 0.5, 10, 245), y)
    level, second, _ = both(np.clip(np.rint(y), 1, 254))
    truth = math.sqrt(25 + 1 / 12)
    assert level.value == pytest.approx(truth, rel=0.06)
    assert second.value > 1.5 * truth
    assert agrees(level) and level.details["agreement_compared"] is False
    assert level.details["larger_of_median_and_patches"] == "patches"
    assert "tail_follows_a_bell_curve" in failed(second)


def test_smoothed_noise_is_read_low_by_both_and_the_whiteness_check_warns_in_the_median_rule():
    n = 256
    w = np.random.default_rng(17).standard_normal((n, n))
    p = np.pad(w, 1, mode="wrap")
    k = (1, 2, 1)
    sm = sum(k[i] * k[j] * p[i : i + n, j : j + n] for i in range(3) for j in range(3)) / 16
    level, second, _ = both(128 + 10 * sm / sm.std())
    assert level.value < 5 and second.value < 5
    assert "tail_is_white" in failed(second)
    # lowered by different amounts, but the second reading failed a check: not compared, and
    # the whiteness check of the median rule is what warns
    assert agrees(level) and level.details["agreement_compared"] is False
    assert "noise_is_white" in failed(level)


# --- small, constant and holed pictures ---------------------------------------------------------


@pytest.mark.parametrize("side", [16, 24, 32, 48])
def test_a_small_picture_gives_a_value_with_a_failed_check_for_too_few_patches(side):
    level, second, _ = both(
        np.rint(128 + 5 * np.random.default_rng(side).standard_normal((side, side)))
    )
    assert second.value is not None
    assert failed(second)[:1] == ["enough_patches"]
    assert second.details["patches_in_picture"] == (side - 4) ** 2
    assert second.spread is not None and second.spread > 0.015 * second.value


def test_a_picture_with_under_100_patches_has_no_value_and_noise_level_has_no_check():
    # 25 patches or fewer have a covariance of rank 24 at most and read 0 +- 0; no value under 100
    for shape in ((4, 40), (5, 5), (30, 4), (9, 9), (13, 13), (5, 103), (6, 52)):
        level, second, found = both(np.random.default_rng(1).random(shape) * 100)
        assert second.value is None and second.spread is None
        assert not any(c.name == "agrees_with_second_opinion" for c in level.checks)
        assert "not checked" in str(level.details["agrees_with_second_opinion"])
        assert found.patches_valid < patches_module.MIN_VALUE_PATCHES == 100
        assert "usable patches; under 100" in str(second.details["reason"])
        assert failed(second)[:1] == ["enough_patches"]
        assert "patches give no reading, " + str(second.details["reason"]) in second_opinion_line(
            found, level, second
        )


def test_a_picture_with_exactly_100_patches_has_a_value_and_a_failed_enough_patches_check():
    level, second, found = both(np.random.default_rng(1).random((14, 14)) * 100)
    assert found.patches_valid == 100 and second.value is not None and second.value > 0
    assert failed(second)[:1] == ["enough_patches"]
    assert any(c.name == "agrees_with_second_opinion" for c in level.checks)


def test_a_constant_picture_reads_zero_by_both_and_they_agree():
    level, second, found = both(np.full((100, 100), 77.0))
    assert second.value == 0.0 and level.value == 0.0
    assert agrees(level) and not failed(second)
    assert second.spread == 0.0


def test_holes_do_not_change_the_reading_and_patches_across_them_are_not_used():
    rg = np.random.default_rng(18)
    clean = 128 + 5 * rg.standard_normal((256, 256))
    holed = clean.copy()
    holed[50:150, 60:200] = np.nan
    holed[200, :] = np.nan
    found = analyze_patches(working(holed))
    assert found.patches_valid < found.patches_total
    assert found.sigma == pytest.approx(5.0, abs=4 * found.spread + 0.005)
    assert np.isfinite(found.eigenvalues).all()


# --- the reading and the check ------------------------------------------------------------------


def test_the_reading_is_in_the_table_of_readings_as_a_judge_reading_of_version_1():
    entry = READINGS["noise_level_second_opinion"]
    assert entry.version == 1 and entry.use == "judge" and "jumps" in entry.reason
    assert READINGS["noise_level"].version == 1  # a check changes no value


def test_the_agreement_check_allows_3_combined_scatters_and_a_tenth_of_the_larger():
    def level(value, spread):
        return Result("noise_level", value, "file units", spread)

    def second(value, spread):
        return Result("noise_level_second_opinion", value, "file units", spread)

    # scatters 0.3 and 0.4 combine to 0.5; allowed 3 * 0.5 + 0.10 * 10 = 2.5
    ok = with_second_opinion(level(10.0, 0.3), second(7.51, 0.4))
    bad = with_second_opinion(level(10.0, 0.3), second(7.49, 0.4))
    assert agrees(ok) and not agrees(bad)
    check = next(c for c in bad.checks if c.name == "agrees_with_second_opinion")
    assert check.value == pytest.approx(2.51 / 2.5, rel=1e-6)
    assert bad.details["larger_of_median_and_patches"] == "median rule"
    assert "the median rule reading is the larger" in check.note
    # the other way round, and equal
    other = with_second_opinion(level(5.0, 0.1), second(9.0, 0.1))
    assert other.details["larger_of_median_and_patches"] == "patches"
    assert next(c for c in other.checks if c.name == "agrees_with_second_opinion").value < 0
    same = with_second_opinion(level(5.0, 0.1), second(5.0, 0.1))
    assert same.details["larger_of_median_and_patches"] == "equal" and agrees(same)
    # a share of the larger and the scatters both count
    assert not agrees(with_second_opinion(level(10.0, 0.0), second(8.99, 0.0)))
    assert agrees(with_second_opinion(level(10.0, 0.0), second(9.01, 0.0)))


@pytest.mark.parametrize(
    "name",
    ["enough_patches", "flat_tail_long_enough", "tail_is_white", "tail_follows_a_bell_curve"],
)
def test_the_two_are_compared_only_when_the_second_reading_passes_each_of_its_checks(name):
    def second(*checks):
        return Result("noise_level_second_opinion", 5.0, "u", 0.1, checks)

    level = Result("noise_level", 10.0, "u", 0.1)
    # scatters 0.1 and 0.1 combine to sqrt(0.02); allowed 3 * sqrt(0.02) + 0.10 * 10; gap 5
    allowed = 3 * math.sqrt(0.02) + 1.0
    held = with_second_opinion(level, second(Check("x", True, ""), Check(name, False, "")))
    check = next(c for c in held.checks if c.name == "agrees_with_second_opinion")
    assert check.passed and check.value == pytest.approx(5.0 / allowed, rel=1e-6)
    assert check.note.startswith("not compared") and f"failed {name}" in check.note
    assert held.details["agreement_compared"] is False
    assert held.value == 10.0 and held.details["second_opinion"] == 5.0
    # the same two values with every check of the second reading passed are compared and fail
    compared = with_second_opinion(level, second(Check("x", True, ""), Check(name, True, "")))
    check = next(c for c in compared.checks if c.name == "agrees_with_second_opinion")
    assert not check.passed and not check.note.startswith("not compared")
    assert compared.details["agreement_compared"] is True
    # several failed checks are all named
    both_failed = with_second_opinion(level, second(Check(name, False, ""), Check("y", False, "")))
    note = next(c.note for c in both_failed.checks if c.name == "agrees_with_second_opinion")
    assert f"failed {name}, y" in note


def test_a_failed_second_reading_leaves_the_failed_checks_that_warn_about_a_wrong_median_rule():
    # marks of 5 levels at noise 1: the median rule reads 22% high (truth 1.04), the patches 17
    # times high and fail the bell check; the two are not compared, and the median rule still
    # carries two failed checks of its own
    level, second, _ = both(noisy(marks(320), 1, 3))
    assert level.value > 1.2 * math.sqrt(1 + 1 / 12)
    assert failed(second) == ["tail_follows_a_bell_curve"]
    assert agrees(level) and level.details["agreement_compared"] is False
    assert {"one_bell_curve", "noise_is_white"} <= set(failed(level))


def second_with(*failed_names):
    checks = tuple(Check(name, False, "") for name in failed_names)
    return Result("noise_level_second_opinion", 5.0, "u", 0.1, checks)


@pytest.mark.parametrize(
    "median, patches, failed_names, larger, reason",
    [
        # the patches are larger: texture fills the directions, smoothing, or neither
        (5.0, 9.0, ("flat_tail_long_enough",), "patches", "WHY_TEXTURE"),
        (5.0, 9.0, ("flat_tail_long_enough", "tail_is_white"), "patches", "WHY_TEXTURE"),
        (5.0, 9.0, ("tail_is_white",), "patches", "WHY_SMOOTHED"),
        (5.0, 9.0, (), "patches", "WHY_UNEVEN"),
        (5.0, 9.0, ("enough_patches",), "patches", "WHY_UNEVEN"),
        (5.0, 9.0, ("tail_follows_a_bell_curve",), "patches", "WHY_MARKS"),
        (
            5.0,
            9.0,
            ("flat_tail_long_enough", "tail_follows_a_bell_curve"),
            "patches",
            "WHY_TEXTURE",
        ),
        (5.0, 9.0, ("tail_is_white", "tail_follows_a_bell_curve"), "patches", "WHY_SMOOTHED"),
        (9.0, 5.0, ("tail_follows_a_bell_curve",), "median rule", "WHY_MEDIAN_HIGH"),
        # the median rule is the larger
        (9.0, 5.0, (), "median rule", "WHY_MEDIAN_HIGH"),
        (9.0, 5.0, ("tail_is_white",), "median rule", "WHY_SMOOTHED"),
        (9.0, 5.0, ("flat_tail_long_enough",), "median rule", "WHY_MEDIAN_HIGH"),
    ],
)
def test_the_reason_given_for_the_larger_reading_follows_the_failed_check_of_the_second(
    median, patches, failed_names, larger, reason
):
    second = second_with(*failed_names)
    second = replace(second, value=patches)
    out = with_second_opinion(Result("noise_level", median, "u", 0.1), second)
    words = getattr(patches_module, reason)
    assert out.details["larger_of_median_and_patches"] == larger
    assert out.details["likely_reason_they_differ"] == words
    note = next(c.note for c in out.checks if c.name == "agrees_with_second_opinion")
    assert f"the {larger} reading is the larger" in note and words in note
    assert patches_module.why_they_differ(larger, list(failed_names)) == words


def test_hard_edges_at_noise_1_are_called_texture_in_the_note_the_line_and_the_blind_spots():
    level, second, _ = both(noisy(shapes(256), 1, 0))
    truth = math.sqrt(1 + 1 / 12)
    assert level.value == pytest.approx(truth, rel=0.06) and second.value > 2 * truth
    assert "flat_tail_long_enough" in failed(second)
    words = patches_module.WHY_TEXTURE
    assert level.details["likely_reason_they_differ"] == words
    note = next(c.note for c in level.checks if c.name == "agrees_with_second_opinion")
    assert words in note and "uneven noise" not in note
    line = second_opinion_line(analyze_patches(working(noisy(shapes(256), 1, 0))), level, second)
    assert "not compared" in line and "flat_tail_long_enough" in line
    assert words in " ".join(patches_module.PATCHES_BLIND_SPOTS)


def gaussian_smoothed(sigma_px, seed=1, n=256):
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / sigma_px) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(np.random.default_rng(seed).standard_normal((n, n)), 4, mode="wrap")
    rows = sum(kernel[i] * padded[i : i + n, :] for i in range(9))
    out = sum(kernel[i] * rows[:, i : i + n] for i in range(9))
    return 128 + 6 * out / out.std()


def test_lightly_smoothed_noise_is_called_smoothing_when_the_patches_read_higher():
    level, second, _ = both(np.clip(np.rint(gaussian_smoothed(0.5)), 0, 255))
    assert second.value > level.value
    assert failed(second) == ["tail_is_white", "tail_follows_a_bell_curve"]
    assert agrees(level) and level.details["agreement_compared"] is False
    assert "noise_is_white" in failed(level)
    assert level.details["likely_reason_they_differ"] == patches_module.WHY_SMOOTHED
    assert "smoothed" in " ".join(patches_module.PATCHES_BLIND_SPOTS)
    # 0.4 pixel already fails the tail check although the two still agree
    _, second, _ = both(np.clip(np.rint(gaussian_smoothed(0.4)), 0, 255))
    assert "tail_is_white" in failed(second)


def test_stray_pixels_are_called_marks_or_wild_and_a_weave_is_called_texture_of_the_median():
    n = 256
    rg = np.random.default_rng(16)
    y = ramp(n) + 5 * rg.standard_normal((n, n))
    hit = rg.random((n, n)) < 0.01
    y = np.where(hit, np.where(rg.random((n, n)) < 0.5, 10, 245), y)
    level, second, _ = both(np.clip(np.rint(y), 1, 254))
    assert failed(second) == ["tail_follows_a_bell_curve"]
    assert level.details["likely_reason_they_differ"] == patches_module.WHY_MARKS
    level, second, _ = both(noisy(weave(256), 5, 1))
    assert level.details["likely_reason_they_differ"] == patches_module.WHY_MEDIAN_HIGH


def test_no_value_from_the_second_reading_means_no_check_and_a_detail_that_says_so():
    level = Result("noise_level", 9.0, "u", 0.1, (Check("x", True, ""),))
    out = with_second_opinion(level, Result("noise_level_second_opinion", None, "u"))
    assert out.checks == level.checks
    assert "not checked" in str(out.details["agrees_with_second_opinion"])
    assert with_second_opinion(Result("noise_level", None, "u"), Result("s", 1.0, "u")).checks == ()


def test_white_noise_fails_the_agreement_check_in_no_more_pictures_than_planned():
    # 8-bit noise of 1.5 to 25 at three sizes: 0 failures of 540 measured; three scatters of a
    # difference that is close to normal leave about 0.3% to chance, so 6 of 360 is a wide limit
    rg = np.random.default_rng(19)
    count, total = 0, 0
    for side, draws in ((64, 40), (128, 40), (256, 40)):
        for sigma in (1.5, 5, 25):
            for _ in range(draws if sigma != 25 else draws // 2):
                level, second, _ = both(
                    np.clip(np.rint(128 + sigma * rg.standard_normal((side, side))), 0, 255)
                )
                count += not agrees(level)
                total += 1
    assert total == 300 and count <= 5


def test_white_noise_passes_the_checks_of_the_second_reading_at_the_planned_rate():
    rg = np.random.default_rng(20)
    count = 0
    for _ in range(120):
        _, second, _ = both(np.rint(128 + 5 * rg.standard_normal((100, 100))))
        count += bool(failed(second))
    assert count <= 5  # none seen in 400; 100 x 100 is the smallest size that passes enough_patches


# --- the report, the line, the pairs ------------------------------------------------------------


def test_analyze_all_carries_the_reading_the_check_and_the_eigenvalues():
    image = working(noisy(weave(200), 5, 3))
    analysis = analyze_all(image)
    names = [r.name for r in analysis.results]
    assert "noise_level_second_opinion" in names
    level = analysis.results[0]
    assert level.name == "noise_level" and not agrees(level)
    assert len(analysis.patches.eigenvalues) == DIM
    assert list(analysis.patches.eigenvalues) == sorted(analysis.patches.eigenvalues, reverse=True)


def test_the_printed_line_shows_both_readings_and_says_which_is_larger_and_why(capsys, tmp_path):
    from PIL import Image

    for name, pixels in (
        ("weave", noisy(weave(200), 5, 1)),
        ("white", noisy(np.full((200, 200), 128.0), 5, 2)),
    ):
        Image.fromarray(pixels.astype(np.uint8)).save(tmp_path / f"{name}.png")
    assert main([str(tmp_path / "weave.png"), "--out", str(tmp_path / "w.json")]) == 0
    text = capsys.readouterr().out
    line = next(x for x in text.splitlines() if x.startswith("noise two ways:"))
    assert "median rule" in line and "patches" in line and "eigenvalues kept" in line
    assert "they disagree" in line and "the median rule reading is larger" in line
    assert (
        "fine texture lifts the median rule" in line
        and "the median rule stays the main number" in line
    )
    assert main([str(tmp_path / "white.png"), "--out", str(tmp_path / "x.json")]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("noise two ways:"))
    assert "they agree" in line and "disagree" not in line


def test_the_report_has_one_block_with_both_readings_the_verdict_and_the_25_eigenvalues(tmp_path):
    from PIL import Image

    Image.fromarray(noisy(weave(200), 5, 1).astype(np.uint8)).save(tmp_path / "a.png")
    assert main([str(tmp_path / "a.png"), "--out", str(tmp_path / "a.json")]) == 0
    report = json.loads((tmp_path / "a.json").read_text())
    block = report["noise_second_opinion"]
    assert len(block["eigenvalues"]) == 25 and block["agree"] is False
    assert block["compared"] is True
    assert block["eigenvalues"] == sorted(block["eigenvalues"], reverse=True)
    assert 1 <= block["eigenvalues_kept"] <= 25 and block["patches_used"] == 196 * 196
    assert block["larger"] == "median rule"
    names = {r["name"]: r for r in report["results"]}
    second = names["noise_level_second_opinion"]
    assert (
        second["version"] == 1 and second["use"] == "judge" and second["value"] == block["patches"]
    )
    assert names["noise_level"]["value"] == block["median_rule"]
    assert any(
        c["name"] == "agrees_with_second_opinion" and not c["passed"]
        for c in names["noise_level"]["checks"]
    )
    assert "stays the main number" in block["meaning"]


def test_a_second_reading_with_a_failed_check_is_not_compared_in_the_line_and_the_block(
    capsys, tmp_path
):
    from PIL import Image

    Image.fromarray(noisy(marks(320), 2, 3).astype(np.uint8)).save(tmp_path / "m.png")
    assert main([str(tmp_path / "m.png"), "--out", str(tmp_path / "m.json")]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("noise two ways:"))
    assert "not compared" in line and "they agree" not in line and "disagree" not in line
    assert "tail_follows_a_bell_curve" in line
    report = json.loads((tmp_path / "m.json").read_text())
    block = report["noise_second_opinion"]
    assert block["agree"] is None and block["compared"] is False
    assert block["median_rule"] is not None and block["patches"] > 5 * math.sqrt(4 + 1 / 12)
    names = {r["name"]: r for r in report["results"]}
    check = next(
        c for c in names["noise_level"]["checks"] if c["name"] == "agrees_with_second_opinion"
    )
    assert check["passed"] and check["note"].startswith("not compared")
    assert "one_bell_curve" in [
        c["name"] for c in names["noise_level"]["checks"] if not c["passed"]
    ]
    assert "not compared" in block["meaning"]


def test_a_pairs_report_has_the_block_too():
    reports = list(analyze_pairs([(noisy(np.full((120, 120), 100.0), 4, 5), None)]))
    assert reports[0].error is None
    block = reports[0].report["noise_second_opinion"]
    assert block["agree"] is True and len(block["eigenvalues"]) == 25


def test_the_line_for_a_reading_without_a_value_says_so():
    image = working(np.random.default_rng(1).random((5, 5)) * 100)
    found = analyze_patches(image)
    second = patches_reading(found, image)
    level = noise_level(compute_bands(image), image)
    assert "patches give no reading" in second_opinion_line(found, level, second)


# --- time ---------------------------------------------------------------------------------------


def test_the_second_opinion_adds_well_under_a_second_on_a_4k_picture():
    rg = np.random.default_rng(22)
    image = working(128 + 5 * rg.standard_normal((2160, 3840)))
    start = time.perf_counter()
    found = analyze_patches(image)
    elapsed = time.perf_counter() - start
    assert found.patches_used == patches_module.MAX_PATCHES
    assert elapsed < 1.0


@pytest.mark.parametrize("cap", [None, 2500, 600])
def test_the_scatter_and_the_pull_follow_the_share_of_positions_that_are_used(monkeypatch, cap):
    # a picture with a hole: the share is of the usable positions, which all are used when
    # there is no cap, so the share is 1 (a break that divides by all positions reads less)
    if cap is not None:
        monkeypatch.setattr(patches_module, "MAX_PATCHES", cap)
    luma = 128 + 5 * np.random.default_rng(30).standard_normal((120, 120))
    luma[:, 60:] = np.nan
    f = analyze_patches(working(luma))
    density = f.patches_used / f.patches_valid
    assert f.patches_total > 1.5 * f.patches_valid
    assert density == (1.0 if cap is None else pytest.approx(cap / f.patches_valid, rel=0.2))
    m = patches_module
    scatter = m.LOW_SCATTER + (m.FULL_SCATTER - m.LOW_SCATTER) * max(
        density - m.SCATTER_KNEE, 0
    ) / (1 - m.SCATTER_KNEE)
    pull = m.LOW_PULL + (m.FULL_PULL - m.LOW_PULL) * max(density - m.PULL_KNEE, 0) / (
        1 - m.PULL_KNEE
    )
    n = f.patches_used
    assert f.spread * math.sqrt(n) / f.sigma == pytest.approx(scatter, rel=1e-9)
    assert 1 - f.uncorrected / f.sigma == pytest.approx(pull / math.sqrt(n), rel=1e-9)
    # the two ends and the middle differ, as the measurements on white noise said
    assert (m.FULL_SCATTER, m.LOW_SCATTER) == (1.09, 0.45) and (m.FULL_PULL, m.LOW_PULL) == (
        0.81,
        0.45,
    )


def test_white_noise_stays_inside_the_range_the_tail_check_allows_with_room_to_spare():
    # the lowest eigenvalue of white noise sits at most 0.7 of the allowed range below the tail
    # mean (measured on 400 pictures of 64 x 64, the densest case): the allowance is not looser
    # than that by more than a third, and not tighter than the noise itself
    rg = np.random.default_rng(31)
    ratio = []
    for _ in range(150):
        f = analyze_patches(working(128 + 5 * rg.standard_normal((64, 64))))
        ratio.append(f.low_deviation / f.allowed)
    assert 0.35 < max(ratio) < 0.9


def test_noise_under_half_a_step_is_not_read_with_its_rounding_alike_and_the_blind_spot_says_so():
    spot = patches_module.ROUNDING_BLIND_SPOT
    assert "0.310 by the patches and 0.246 by the median rule" in spot and "0.416" in spot
    rg = np.random.default_rng(40)
    patches, median = [], []
    for _ in range(10):
        level, second, _ = both(np.rint(128 + 0.3 * rg.standard_normal((300, 300))))
        patches.append(second.value)
        median.append(level.value)
    assert np.mean(patches) == pytest.approx(0.310, abs=0.02)
    assert np.mean(median) == pytest.approx(0.246, abs=0.02)
    assert abs(np.mean(patches) - math.sqrt(0.09 + 1 / 12)) > 0.08  # both leave rounding out
    # at half a step and over they agree with the rounding in: within 3%
    for sigma in (0.5, 1.0):
        level, second, _ = both(np.rint(128 + sigma * rg.standard_normal((300, 300))))
        assert second.value == pytest.approx(math.sqrt(sigma**2 + 1 / 12), rel=0.03)
    assert spot in patches_module.PATCHES_BLIND_SPOTS
    assert "at least about half a stored step" in patches_module.__doc__.replace("\n", " ")


def flat_grey_with_noise(sigma, seed=1, side=300):
    y = 120 + sigma * np.random.default_rng(seed).standard_normal((side, side))
    return np.clip(np.rint(y), 1, 254)


@pytest.mark.parametrize("sigma", [0.3, 0.4])
def test_under_half_a_step_the_reason_is_the_rounding_in_the_note_the_line_and_the_blind_spot(
    sigma,
):
    pic = flat_grey_with_noise(sigma)
    level, second, found = both(pic)
    assert second.details["noise_under_half_a_stored_step"] is True
    assert "tail_follows_a_bell_curve" in failed(second)
    words = patches_module.WHY_ROUNDING
    assert level.details["likely_reason_they_differ"] == words
    note = next(c.note for c in level.checks if c.name == "agrees_with_second_opinion")
    assert words in note and "uneven noise" not in note
    line = second_opinion_line(found, level, second)
    assert level.details["agreement_compared"] is False and agrees(level)
    assert "not compared" in line
    spots = " ".join(patches_module.PATCHES_BLIND_SPOTS)
    assert "the reason given is the rounding, not marks or edges" in spots
    assert "marks" in patches_module.WHY_MARKS and "rounding" not in patches_module.WHY_MARKS


def test_the_rounding_is_the_reason_whichever_reading_is_larger():
    assert patches_module.why_they_differ("patches", ["tail_follows_a_bell_curve"], True) == (
        patches_module.WHY_ROUNDING
    )
    assert patches_module.why_they_differ("median rule", [], True) == patches_module.WHY_ROUNDING
    assert patches_module.why_they_differ("patches", ["tail_follows_a_bell_curve"]) == (
        patches_module.WHY_MARKS
    )


def test_from_half_a_step_up_the_reason_is_not_the_rounding_and_the_bell_check_holds():
    level, second, _ = both(flat_grey_with_noise(1.0))
    assert second.details["noise_under_half_a_stored_step"] is False
    assert not failed(second) and agrees(level)
    _, second, _ = both(flat_grey_with_noise(0.7))
    assert second.details["noise_under_half_a_stored_step"] is False
    # a picture of marks at noise 1 keeps its own reason
    level, second, _ = both(noisy(shapes(256), 1, 0))
    assert second.details["noise_under_half_a_stored_step"] is False
    assert level.details["likely_reason_they_differ"] == patches_module.WHY_TEXTURE


def test_noise_on_data_with_no_stored_step_makes_no_claim_of_rounding():
    level, second, _ = both(120 + 0.3 * np.random.default_rng(1).standard_normal((300, 300)))
    assert "noise_under_half_a_stored_step" not in second.details
    assert level.details.get("likely_reason_they_differ") != patches_module.WHY_ROUNDING


def test_on_a_strip_5_rows_high_the_stated_scatter_is_wider_than_the_measured_one():
    rg = np.random.default_rng(41)
    ratio, printed = [], []
    for _ in range(300):
        found = analyze_patches(working(128 + 5 * rg.standard_normal((5, 4000))))
        ratio.append(found.sigma / 5)
        printed.append(found.spread / 5)
    wide = np.mean(printed) / np.std(ratio)
    assert 1.3 < wide < 2.3  # measured 1.6 to 1.9 over draws; the blind spot says up to twice
    assert "narrow strips (5 to 7 rows high) the stated scatter is up to twice too wide" in (
        " ".join(patches_module.PATCHES_BLIND_SPOTS)
    )


# --- the tail follows a bell curve ---------------------------------------------------------------


def mixture_ratio(share, factor):
    """The ratio the check forms for normal values of scale 1, `share` of them with scale
    `factor`, from the mathematics: rms = sqrt(1 - share + share factor^2); the median x of the
    absolute values solves (1 - share) erf(x / sqrt 2) + share erf(x / (factor sqrt 2)) = 1/2."""
    rms = math.sqrt(1 - share + share * factor**2)
    low, high = 0.0, 10.0 * factor
    for _ in range(80):
        mid = (low + high) / 2
        cdf = (1 - share) * math.erf(mid / math.sqrt(2)) + share * math.erf(
            mid / (factor * math.sqrt(2))
        )
        low, high = (mid, high) if cdf < 0.5 else (low, mid)
    return rms / ((low + high) / 2 / 0.6744897501960817)


@pytest.mark.parametrize(
    "share, factor", [(0.0, 1.0), (0.05, 4.0), (0.2, 3.0), (0.5, 2.0), (0.02, 10.0)]
)
def test_the_ratio_of_the_tail_is_1_for_normal_values_and_follows_the_mathematics_for_a_mixture(
    share, factor
):
    rg = np.random.default_rng(41)
    rows, tail = 60_000, 3
    scale = np.where(rg.random(rows) < share, factor, 1.0)[:, None]
    chosen = np.zeros((rows, DIM))
    chosen[:, :tail] = scale * rg.standard_normal((rows, tail))
    got = patches_module._tail_ratio(chosen, np.eye(DIM)[:, :tail])
    assert got == pytest.approx(mixture_ratio(share, factor), rel=0.02)
    if share == 0.0:
        assert mixture_ratio(0.0, 1.0) == pytest.approx(1.0, abs=1e-12)


def test_the_ratio_of_a_tail_with_a_median_of_zero_is_infinite_and_of_an_empty_one_is_1():
    chosen = np.zeros((500, DIM))
    chosen[::100, 0] = 7.0
    chosen[50::100, 0] = -7.0
    assert patches_module._tail_ratio(chosen, np.eye(DIM)[:, :1]) == math.inf
    assert patches_module._tail_ratio(np.zeros((500, DIM)), np.eye(DIM)[:, :1]) == 1.0


def check_of(result, name):
    return next(c for c in result.checks if c.name == name)


@pytest.mark.parametrize("sigma", [1, 2, 5, 25])
@pytest.mark.parametrize("scene", ["flat", "ramp", "blobs"])
def test_noise_alone_on_a_plain_scene_passes_the_bell_check_and_reads_a_ratio_of_1(scene, sigma):
    clean = {"flat": np.full((300, 300), 100.0), "ramp": ramp(300), "blobs": blobs(300, 5)}[scene]
    for seed in range(4):
        _, second, found = both(noisy(clean, sigma, seed))
        assert "tail_follows_a_bell_curve" not in failed(second)
        assert found.tail_ratio == pytest.approx(1.0, abs=0.006)


def test_data_16_levels_apart_passes_the_bell_check_as_the_rounding_is_in_its_allowance():
    rg = np.random.default_rng(42)
    for sigma in (8, 16, 32):
        stored = 16 * np.rint((100 + sigma * rg.standard_normal((300, 300))) / 16)
        _, second, found = both(np.clip(stored, 16, 240))
        assert "tail_follows_a_bell_curve" not in failed(second)
        assert found.tail_ratio < 1 + patches_module.BELL_ALLOWANCE + 0.003


def marks(n, seed=3):
    """Small random marks on a flat scene, as rows of 7 x 5 bit patterns (text, a code)."""
    rg = np.random.default_rng(seed)
    out = np.full((n, n), 120.0)
    for top in range(20, n - 30, 18):
        left = 20
        while left < n - 30:
            bits = rg.random((7, 5)) < 0.5
            out[top : top + 7, left : left + 5] = np.where(bits, 40.0, 120.0)
            left += int(rg.choice([6, 6, 6, 7, 12]))
    return out


@pytest.mark.parametrize("sigma", [1, 2, 5, 25])
def test_small_marks_fool_the_other_checks_of_the_patches_and_fail_the_bell_check(sigma):
    level, second, found = both(noisy(marks(320), sigma, 3))
    truth = math.sqrt(sigma**2 + 1 / 12)
    assert second.value > 1.1 * truth
    assert found.tail_ratio > (1.3 if sigma <= 2 else 1.02)
    assert failed(second) == ["tail_follows_a_bell_curve"]
    # the second reading failed the bell check, so the two are not compared at any noise; below
    # noise 25 the marks lift the median rule too and its own checks say so
    assert agrees(level) and level.details["agreement_compared"] is False
    assert ("one_bell_curve" in failed(level)) == (sigma < 25)
    assert level.details["likely_reason_they_differ"] == patches_module.WHY_MARKS


def test_the_limit_is_1_plus_the_allowance_plus_3_scatters_of_a_ratio_of_independent_values():
    sizes = {}
    for side in (80, 160, 400):
        found = analyze_patches(working(noisy(np.full((side, side), 100.0), 5, side)))
        scatter = (found.tail_limit - 1 - patches_module.BELL_ALLOWANCE) / 3
        sizes[side] = scatter * math.sqrt(found.patches_used * found.kept)
    assert patches_module.BELL_ALLOWANCE == 0.002 and patches_module.BELL_SCATTERS == 3.0
    # the same multiple of one over the root of values at every size, and above the 0.93 the
    # mathematics gives for independent values
    assert max(sizes.values()) == pytest.approx(min(sizes.values()), rel=1e-9)
    assert 0.93 < sizes[80] < 1.5


def test_white_noise_scatters_by_the_mathematics_and_the_limit_is_wider_than_that():
    rg = np.random.default_rng(43)
    ratios, counts = [], []
    for _ in range(40):
        found = analyze_patches(working(np.rint(128 + 4 * rg.standard_normal((80, 80)))))
        ratios.append(found.tail_ratio)
        counts.append(found.patches_used * found.kept)
    root = 0.93 / math.sqrt(np.mean(counts))
    assert 0.6 * root < np.std(ratios) < 1.4 * root
    assert max(ratios) < 1 + patches_module.BELL_ALLOWANCE + 3 * 1.2 / math.sqrt(min(counts))


def test_the_bell_check_has_its_value_and_a_detail_and_no_value_means_no_check():
    _, second, found = both(noisy(marks(320), 2, 4))
    check = check_of(second, "tail_follows_a_bell_curve")
    assert check.value == found.tail_ratio and not check.passed
    assert str(round(found.tail_limit, 4)) in check.note
    assert second.details["tail_rms_over_median_rule"] == found.tail_ratio
    tiny = both(np.rint(128 + 5 * np.random.default_rng(1).standard_normal((9, 9))))[1]
    assert "tail_follows_a_bell_curve" not in [c.name for c in tiny.checks]


def test_the_blind_spots_name_the_bell_check_and_what_it_does_not_see():
    spots = " ".join(patches_module.PATCHES_BLIND_SPOTS)
    assert "tail_follows_a_bell_curve" in spots
    assert patches_module.WHY_MARKS in spots
    assert "marks" in spots and "1.13 to 25 times" in spots
    assert "fine random grain" in spots and "only the flat tail check" in spots
    for word in ("marks", "edges", "uneven noise", "wild pixels"):
        assert word in patches_module.WHY_MARKS
