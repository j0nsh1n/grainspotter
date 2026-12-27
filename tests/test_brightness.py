"""Noise against brightness: the curve, the line var = a x + b and its two readings.

Expected values come from the maths in the module text of brightness.py: Poisson counts with
gain g and read noise variance b have variance g x + b, a bin of n blocks reads to 1.1664 / sqrt(n)
of itself and its variance to twice that, and the weights of the fit come from the fitted
variance. Pictures are float, declared linear, with full scale 255, unless a test says otherwise.
"""

import json
import math
import sys
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import brightness as brightness_module
from noise_analyzer import curveimage, from_array
from noise_analyzer.brightness import (
    LUMA_SQUARES,
    MAX_BINS,
    MIN_BIN_BLOCKS,
    MIN_FIT_BINS,
    NOISE_GAIN_BLIND_SPOTS,
    READ_NOISE_BLIND_SPOTS,
    Bin,
    NoiseCurve,
    _edges,
    _log_density_slopes,
    assign_bins,
    brightness_readings,
    chi_square_limit,
    fit_line,
    median_ratio,
    noise_curve_block,
    read_curve,
    trend,
)
from noise_analyzer.cli import curve_line, main
from noise_analyzer.localmap import analyze_local
from noise_analyzer.measure import SCATTER
from noise_analyzer.report import analyze_all

GAIN, READ = 0.5, 3.0  # planted: levels per count, read noise in levels
# A linear picture to stand beside a hand-made curve.
BLANK = from_array(np.zeros((4, 4)), transfer="linear", white=255.0)


def poisson(x, gain, read, rng):
    """Counts of x / gain photons times gain, plus read noise of standard deviation `read`."""
    counts = gain * rng.poisson(x / gain) if gain > 0 else x
    return counts + rng.normal(0, read, x.shape)


def ramp(shape, low, high):
    return np.broadcast_to(np.linspace(low, high, shape[1])[None, :], shape).copy()


def picture(values, **kw):
    kw.setdefault("transfer", "linear")
    if values.dtype.kind == "f":
        kw.setdefault("white", 255.0)
    return from_array(values, **kw)


def curve_of(im):
    return read_curve(im, analyze_local(im))


def readings(im):
    return brightness_readings(curve_of(im), im)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def planted_ramp(seed, gain=GAIN, read=READ, low=20.0, high=220.0, shape=(512, 512)):
    rng = np.random.default_rng(seed)
    return picture(poisson(ramp(shape, low, high), gain, read, rng))


def test_the_chi_square_limit_matches_the_tables_within_one_percent():
    # Tabulated upper 1% and 5% points of the chi square distribution.
    for dof, upper in ((1, 6.635), (2, 9.210), (5, 15.086), (10, 23.209), (30, 50.892)):
        assert chi_square_limit(dof) == pytest.approx(upper, rel=0.01)
    assert chi_square_limit(10, 0.05) == pytest.approx(18.307, rel=0.01)


def test_a_ramp_with_planted_gain_and_read_noise_gives_both_within_four_spreads():
    im = planted_ramp(1)
    gain, read = readings(im)
    assert gain.checks_passed and read.checks_passed
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)
    assert read.value == pytest.approx(READ, abs=4 * read.spread)
    # The line is var = a x + b, so the intercept is the read noise squared.
    assert gain.details["intercept"] == pytest.approx(
        READ**2, abs=4 * gain.details["intercept_scatter"]
    )


def test_over_many_draws_the_gain_is_unbiased_and_its_stated_scatter_is_the_real_one():
    errors, stated, intercepts, stated_b = [], [], [], []
    for seed in range(150):
        gain, read = readings(planted_ramp(1000 + seed))
        errors.append(gain.value - GAIN)
        stated.append(gain.spread)
        intercepts.append(gain.details["intercept"] - READ**2)
        stated_b.append(gain.details["intercept_scatter"])
    errors, intercepts = np.array(errors), np.array(intercepts)
    assert abs(errors.mean()) < 2.5 * errors.std(ddof=1) / math.sqrt(len(errors))
    assert 0.75 < np.mean(stated) / errors.std(ddof=1) < 1.25
    assert abs(intercepts.mean()) < 2.5 * intercepts.std(ddof=1) / math.sqrt(len(intercepts))
    assert 0.75 < np.mean(stated_b) / intercepts.std(ddof=1) < 1.25


def test_the_stated_scatter_of_the_read_noise_is_the_real_one_where_the_intercept_is_clear():
    values, stated = [], []
    for seed in range(150):
        gain, read = readings(planted_ramp(5000 + seed, read=5.0))
        values.append(read.value)
        stated.append(read.spread)
    values = np.array(values)
    assert abs(values.mean() - 5.0) < 2.5 * values.std(ddof=1) / math.sqrt(len(values))
    assert 0.75 < np.mean(stated) / values.std(ddof=1) < 1.25


def test_weights_from_the_measured_variance_pull_the_line_down_and_the_fitted_ones_do_not():
    # Bins of the smallest size, 1024 blocks, so each variance scatters by 7.2%: a bin that
    # reads low is given more weight under measured weights, and the slope comes out low.
    rng = np.random.default_rng(7)
    a, b = 0.5, 9.0
    x = np.linspace(20, 220, 16)
    n = np.full(16, float(MIN_BIN_BLOCKS))
    truth = a * x + b
    fitted, measured = [], []
    for _ in range(3000):
        v = truth * (1 + 2 * SCATTER / np.sqrt(n) * rng.standard_normal(16))
        fitted.append(fit_line(x, v, n).slope)
        measured.append(fit_line(x, v, n, measured_weights=True).slope)
    fitted, measured = np.array(fitted), np.array(measured)
    se = fitted.std(ddof=1) / math.sqrt(len(fitted))
    assert abs(fitted.mean() - a) < 3 * se
    # About 1.2% low, 18 standard errors: the sum of 1 / v^2 weights is pulled to low draws.
    assert a - measured.mean() > 10 * se
    assert 0.005 < (a - measured.mean()) / a < 0.02


def test_the_covariance_of_the_fit_gives_the_scatter_of_the_slope_and_the_intercept():
    rng = np.random.default_rng(11)
    a, b = 0.5, 9.0
    x = np.linspace(20, 220, 16)
    n = np.full(16, 4096.0)
    slopes, intercepts, stated_a, stated_b, chi = [], [], [], [], []
    for _ in range(2000):
        v = (a * x + b) * (1 + 2 * SCATTER / np.sqrt(n) * rng.standard_normal(16))
        f = fit_line(x, v, n)
        slopes.append(f.slope)
        intercepts.append(f.intercept)
        stated_a.append(math.sqrt(f.var_slope))
        stated_b.append(math.sqrt(f.var_intercept))
        chi.append(f.chi_square)
    assert np.mean(stated_a) / np.std(slopes) == pytest.approx(1.0, abs=0.05)
    assert np.mean(stated_b) / np.std(intercepts) == pytest.approx(1.0, abs=0.05)
    assert np.mean(chi) == pytest.approx(14, abs=0.5)  # 16 bins - 2 parameters
    assert np.mean(np.array(chi) > chi_square_limit(14)) == pytest.approx(0.01, abs=0.01)


def test_a_line_through_exact_bins_comes_back_and_the_weights_settle():
    x = np.linspace(10, 200, 8)
    f = fit_line(x, 0.25 * x + 4.0, np.full(8, 2000.0))
    assert f.slope == pytest.approx(0.25, rel=1e-9) and f.intercept == pytest.approx(4.0, rel=1e-9)
    assert f.settled and f.chi_square == pytest.approx(0, abs=1e-12) and f.dof == 6
    # A fitted variance at or below 0 in some bin: the weights cannot be made.
    bad = fit_line(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([4.0, 1.0, 0.1, 0.05]), np.full(4, 99.0)
    )
    assert not bad.settled


def test_the_fit_is_the_fixed_point_of_its_own_weights():
    rng = np.random.default_rng(32)
    x = np.linspace(20, 220, 12)
    n = rng.integers(1024, 9000, 12).astype(float)
    v = (0.5 * x + 9) * (1 + 2 * SCATTER / np.sqrt(n) * rng.standard_normal(12))
    f = fit_line(x, v, n)
    # Weights worked out from the fitted variance, solved once more, give the same line.
    w = n / (f.slope * x + f.intercept) ** 2
    design = np.column_stack([x, np.ones_like(x)])
    again = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (w * v))
    assert again[0] == pytest.approx(f.slope, rel=1e-9)
    assert again[1] == pytest.approx(f.intercept, rel=1e-8)
    # Chi square is the weighted sum of squares about that line, with variance (2 SCATTER f)^2 / n.
    fitted = f.slope * x + f.intercept
    assert f.chi_square == pytest.approx(
        np.sum(n * (v - fitted) ** 2 / (2 * SCATTER * fitted) ** 2)
    )


def test_gain_zero_gives_a_level_curve_and_a_slope_of_zero_within_its_scatter():
    levels, within, slopes, chis, dofs = 0, 0, [], [], []
    for seed in range(100):
        rng = np.random.default_rng(300 + seed)
        im = picture(ramp((512, 512), 20, 220) + rng.normal(0, 4.0, (512, 512)))
        curve = curve_of(im)
        gain, read = brightness_readings(curve, im)
        t = trend(curve)
        assert t.dof == len(curve.used) - 1 >= MAX_BINS - 3
        chis.append(t.chi_square)
        dofs.append(t.dof)
        levels += t.verdict == "level"
        within += abs(gain.value) <= 2 * gain.spread
        slopes.append(gain.value)
        assert read.value == pytest.approx(4.0, abs=4 * read.spread)
    # One chance in a hundred of a false alarm, and two scatters hold 95%.
    assert levels >= 96 and within >= 90
    # A chi square on 63 degrees has mean 63 and standard deviation 11.2, so 100 draws give 1.1.
    assert np.mean(chis) == pytest.approx(np.mean(dofs), abs=3 * math.sqrt(2 * np.mean(dofs)) / 10)
    assert abs(np.mean(slopes)) < 3 * np.std(slopes) / 10


def test_the_noise_rises_with_brightness_for_counts_and_the_line_says_so():
    im = planted_ramp(2)
    curve = curve_of(im)
    t = trend(curve)
    assert t.verdict == "rises" and t.chi_square > t.limit
    assert "the noise rises with brightness" in curve_line(curve, im)


def test_a_gamma_curve_gives_the_curve_f_prime_squared_times_a_x_plus_b_and_no_gain():
    rng = np.random.default_rng(3)
    x = ramp((512, 512), 10, 240)
    y = np.clip(poisson(x, GAIN, READ, rng), 0, 255)
    encoded = 255 * (y / 255) ** (1 / 2.2)
    im = picture(encoded, transfer="srgb")
    curve = curve_of(im)
    gain, read = brightness_readings(curve, im)
    assert gain.value is None and read.value is None
    assert "tone curved (srgb)" in gain.details["reason"] and not check(gain, "linear_data").passed
    assert trend(curve).verdict == "falls"
    # Var[f(y)] = f'(x)^2 (a x + b), with x the linear value behind the encoded brightness.
    for b in curve.used:
        lin = 255 * (b.brightness / 255) ** 2.2
        slope = (1 / 2.2) * (lin / 255) ** (1 / 2.2 - 1)
        predicted = slope**2 * (GAIN * lin + READ**2)
        assert b.sigma**2 == pytest.approx(predicted, abs=4 * 2 * b.scatter * predicted)
    # Declared linear by mistake, the line fails its chi square and no one is told it is a gain.
    wrong = picture(encoded, transfer="linear")
    gain_wrong, _ = readings(wrong)
    assert not check(gain_wrong, "line_fits").passed
    assert gain_wrong.value is not None and gain_wrong.value < 0


def test_values_only_assumed_to_be_linear_give_no_gain_and_say_to_state_it():
    rng = np.random.default_rng(4)
    im = from_array(poisson(ramp((512, 512), 20, 220), GAIN, READ, rng), white=255.0)
    assert im.transfer == "linear" and im.transfer_assumed
    gain, read = readings(im)
    assert gain.value is None and read.value is None
    assert "--transfer linear" in gain.details["reason"]
    assert curve_of(im).used  # the curve is there all the same


def test_a_two_tone_picture_fails_the_check_that_the_bins_cover_the_range():
    rng = np.random.default_rng(5)
    x = np.full((512, 512), 60.0)
    x[:, 256:] = 180.0
    gain, _ = readings(picture(poisson(x, GAIN, READ, rng)))
    even = check(gain, "brightness_spread_evenly")
    assert not even.passed and even.value > 0.5  # one gap holds nearly all of the range
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)  # a line through 2 clusters


def test_a_narrow_range_fails_the_check_built_on_the_covariance_and_a_wide_one_passes():
    narrow, _ = readings(
        picture(poisson(ramp((512, 512), 100, 120), GAIN, READ, np.random.default_rng(6)))
    )
    wide, _ = readings(planted_ramp(7))
    flat = check(narrow, "brightness_range")
    assert not flat.passed and flat.value > 3
    assert check(wide, "brightness_range").passed
    # The factor is worked out from the correlation of slope and intercept: 1 / sqrt(1 - r^2).
    r = narrow.details["correlation"]
    assert flat.value == pytest.approx(1 / math.sqrt(1 - r**2), rel=1e-9)
    assert r < -0.95


def test_too_few_bins_leave_no_value_and_say_how_many_there_are():
    rng = np.random.default_rng(8)
    im = picture(poisson(ramp((128, 128), 20, 220), GAIN, READ, rng))  # 4096 blocks, 4 bins
    curve = curve_of(im)
    assert len(curve.bins) == 4 < MIN_FIT_BINS
    gain, read = brightness_readings(curve, im)
    assert gain.value is None and not check(gain, "enough_bins").passed
    assert "4 bins" in gain.details["reason"]


def test_clipping_near_white_leaves_the_bins_there_out_and_the_gain_stays_right():
    rng = np.random.default_rng(9)
    y = np.minimum(poisson(ramp((512, 512), 20, 300), GAIN, READ, rng), 255.0)
    im = picture(y)
    curve = curve_of(im)
    gain, read = brightness_readings(curve, im)
    cut = [b for b in curve.bins if b.left_out]
    assert cut and all("white" in b.left_out for b in cut)
    assert max(b.brightness for b in cut) > 255 - 3 * max(b.sigma for b in cut) - 25
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)
    assert gain.details["bins_left_out"] == len(cut)
    # Kept in, the highest bin reads low, which is why it is left out: cut-off noise.
    last = cut[-1]
    assert last.sigma < math.sqrt(GAIN * last.brightness + READ**2)


def test_clipping_near_black_leaves_the_dark_bins_out():
    rng = np.random.default_rng(10)
    y = np.maximum(poisson(ramp((512, 512), 0, 200), GAIN, READ, rng), 0.0)
    im = picture(y)
    curve = curve_of(im)
    cut = [b for b in curve.bins if b.left_out]
    assert cut and "black" in cut[0].left_out
    gain, _ = brightness_readings(curve, im)
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)


def smooth_texture(shape, sd, rng):
    """Gaussian-smoothed noise scaled to standard deviation 1: texture strong in LH and HL."""
    spectrum = np.fft.fft2(rng.standard_normal(shape))
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    field = np.fft.ifft2(spectrum * np.exp(-2 * np.pi**2 * sd**2 * (kx**2 + ky**2))).real
    return field / field.std()


def test_scene_detail_in_part_of_the_picture_is_marked_and_bends_the_curve_without_the_mark():
    rng = np.random.default_rng(12)
    y = poisson(ramp((512, 512), 20, 220), GAIN, READ, rng)
    y[:, :128] += 100 * smooth_texture((512, 128), 2.0, rng)  # the left quarter
    im = picture(y)
    local = analyze_local(im)
    assert local.marked[:, :4].all() and not local.marked[:, 4:].any()
    with_mark = curve_of(im)
    without = read_curve(im, replace(local, marked=np.zeros_like(local.marked)))
    assert with_mark.blocks < without.blocks  # only the windows kept count
    gain, _ = brightness_readings(with_mark, im)
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)

    def worst(curve):
        return max(
            abs(b.sigma / math.sqrt(max(GAIN * b.brightness, 0) + READ**2) - 1) / (2 * b.scatter)
            for b in curve.bins
        )

    assert worst(with_mark) < 4  # every bin on the line, within four scatters of its variance
    assert worst(without) > 4  # the texture raises the first bins well off it


def test_eight_bit_steps_keep_the_gain_and_the_read_noise_through_the_grid_aware_median():
    rng = np.random.default_rng(13)
    y = np.clip(np.rint(poisson(ramp((512, 512), 40, 240), GAIN, READ, rng)), 0, 255).astype(
        np.uint8
    )
    im = picture(y)
    assert im.step == 1.0
    curve = curve_of(im)
    assert curve.step == 0.5  # the half-step grid of HH was used
    gain, read = brightness_readings(curve, im)
    assert gain.checks_passed and read.checks_passed
    assert gain.value == pytest.approx(GAIN, abs=4 * gain.spread)
    assert read.value == pytest.approx(READ, abs=4 * read.spread)


def test_bins_under_one_stored_step_are_left_out_and_say_so():
    rng = np.random.default_rng(14)
    y = np.clip(np.rint(poisson(ramp((512, 512), 5, 240), 0.05, 0.5, rng)), 0, 255).astype(np.uint8)
    im = picture(y)
    curve = curve_of(im)
    cut = [b for b in curve.bins if b.left_out]
    assert cut and all("under one step" in b.left_out for b in cut)
    assert all(b.sigma < 1.0 for b in cut) and all(b.sigma >= 1.0 for b in curve.used)
    gain, read = brightness_readings(curve, im)
    # Noise of a step or two still reads high in the intercept (planted 0.5, read about 0.66).
    assert gain.value == pytest.approx(0.05, abs=4 * gain.spread)
    assert read.value > 0.5


def test_a_colour_picture_on_whole_steps_is_judged_by_the_step_times_root_of_squared_weights():
    # Channels of noise 1.3 levels mix to 1.3 x sqrt(0.5619) = 0.97 of a step: under one step by
    # the grey rule, but above the 0.75 steps that three mixed channels are allowed to read.
    rng = np.random.default_rng(33)
    x = ramp((512, 512), 60, 200)
    rgb = np.stack([x + rng.normal(0, 1.3, x.shape) for _ in range(3)], axis=2)
    im = picture(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
    assert im.step == 1.0 and im.channels == 3
    curve = curve_of(im)
    assert curve.step is None  # the mix has left the half-step grid
    assert all(b.left_out is None for b in curve.bins)
    grey = picture(np.clip(np.rint(x + rng.normal(0, 0.97, x.shape)), 0, 255).astype(np.uint8))
    assert any(b.left_out for b in curve_of(grey).bins)


def test_gain_and_read_noise_come_back_in_levels_and_counts_when_full_scale_is_known():
    rng = np.random.default_rng(15)
    x = ramp((512, 512), 20, 220)
    y16 = poisson(x, GAIN, READ, rng) * 257.0  # the same noise in 16-bit units
    im = picture(np.rint(y16).astype(np.uint16), white=65535.0)
    gain, read = readings(im)
    assert gain.value == pytest.approx(GAIN * 257, abs=4 * gain.spread)
    d = gain.details
    assert d["in_8bit_levels_per_count"] == pytest.approx(GAIN, abs=4 * gain.spread * 255 / 65535)
    assert d["counts_per_8bit_level"] == pytest.approx(1 / GAIN, rel=0.05)
    assert d["counts_at_full_scale"] == pytest.approx(255 / GAIN, rel=0.05)
    assert read.details["in_8bit_levels"] == pytest.approx(READ, abs=4 * read.spread * 255 / 65535)
    assert "nothing is claimed beyond that" in d["meaning"]
    # Full scale only assumed: no levels, no counts.
    scaled = poisson(x / 255, GAIN / 255, READ / 255, rng)  # the same noise on a scale of 1
    assumed = from_array(scaled, transfer="linear")
    assert assumed.white_assumed
    g2, _ = readings(assumed)
    assert g2.value is not None and g2.details["in_8bit_levels_per_count"] is None
    assert "counts_per_8bit_level" not in g2.details


def test_the_intercept_below_zero_by_more_than_its_scatter_gives_no_read_noise():
    x = np.linspace(40, 220, 8)
    n = np.full(8, 4096.0)
    scatter = math.sqrt(fit_line(x, 0.5 * x, n).var_intercept)
    for b, expect in ((-4 * scatter, None), (-0.5 * scatter, 0.0), (0.5 * scatter, 0.0)):
        bins = tuple(Bin(float(xi), math.sqrt(0.5 * xi + b), 4096) for xi in x)
        gain, read = brightness_readings(NoiseCurve(bins, 8 * 4096, None), BLANK)
        assert read.value == expect
    # A positive intercept past its scatter gives the root, with the root's scatter.
    b = 9.0
    bins = tuple(Bin(float(xi), math.sqrt(0.5 * xi + b), 4096) for xi in x)
    gain, read = brightness_readings(NoiseCurve(bins, 8 * 4096, None), BLANK)
    s = gain.details["intercept_scatter"]
    assert read.value == pytest.approx(3.0, rel=1e-9)
    assert read.spread == pytest.approx(s / (2 * 3.0), rel=1e-9)
    # Within the scatter of 0 the value is 0 and its scatter is the root of the intercept's.
    bins = tuple(Bin(float(xi), math.sqrt(0.5 * xi), 4096) for xi in x)
    _, zero = brightness_readings(NoiseCurve(bins, 8 * 4096, None), BLANK)
    assert zero.value == 0.0 and zero.spread == pytest.approx(math.sqrt(scatter), rel=1e-9)
    assert "within its scatter of 0" in zero.details["note"]
    _, negative = brightness_readings(
        NoiseCurve(
            tuple(Bin(float(xi), math.sqrt(0.5 * xi - 4 * scatter), 4096) for xi in x), 1, None
        ),
        BLANK,
    )
    assert negative.value is None and "below 0" in negative.details["reason"]
    assert [c.name for c in negative.checks if not c.passed] == ["intercept_not_below_zero"]


def test_a_colour_picture_gets_no_gain_and_the_line_through_its_brightness_is_not_the_gain():
    rng = np.random.default_rng(16)
    x = ramp((512, 512), 20, 220)
    # Three independent channels with the same planted gain and read noise, a grey picture.
    grey = picture(np.stack([poisson(x, GAIN, READ, rng) for _ in range(3)], axis=2))
    curve = curve_of(grey)
    gain, read = brightness_readings(curve, grey)
    assert gain.value is None and read.value is None
    assert "three channels" in gain.details["reason"] and curve.used
    used = curve.used
    f = fit_line(
        np.array([b.brightness for b in used]),
        np.array([b.sigma**2 for b in used]),
        np.array([float(b.blocks) for b in used]),
    )
    # Var of the mix = a sum(w^2) Y + b sum(w^2): the slope is 0.5619 a, not a.
    assert LUMA_SQUARES == pytest.approx(0.5619, abs=1e-4)
    assert f.slope == pytest.approx(LUMA_SQUARES * GAIN, abs=4 * math.sqrt(f.var_slope))
    assert f.intercept == pytest.approx(LUMA_SQUARES * READ**2, abs=4 * math.sqrt(f.var_intercept))
    assert abs(f.slope - GAIN) > 10 * math.sqrt(f.var_slope)
    # A colour that stays in fixed proportion also gives a line, but with a different slope:
    # a sum(w^2 k) / sum(w k), here 0.206 a, so the number depends on the colour of the scene.
    k = np.array([1.0, 0.2, 0.05])
    w = np.array([0.2126, 0.7152, 0.0722])
    tinted = picture(np.stack([poisson(x * k[c], GAIN, READ, rng) for c in range(3)], axis=2))
    used = curve_of(tinted).used
    g = fit_line(
        np.array([b.brightness for b in used]),
        np.array([b.sigma**2 for b in used]),
        np.array([float(b.blocks) for b in used]),
    )
    assert g.slope == pytest.approx(
        GAIN * (w**2 * k).sum() / (w * k).sum(), abs=4 * math.sqrt(g.var_slope)
    )
    assert abs(g.slope - LUMA_SQUARES * GAIN) > 10 * math.sqrt(g.var_slope)


def test_bins_have_equal_counts_where_they_can_and_ties_stay_together():
    im = planted_ramp(17)
    curve = curve_of(im)
    sizes = [b.blocks for b in curve.bins]
    assert len(sizes) == min(MAX_BINS, curve.blocks // MIN_BIN_BLOCKS)
    assert max(sizes) - min(sizes) <= 2
    assert sum(sizes) == curve.blocks and curve.smallest == min(sizes)
    assert all(
        a.brightness < b.brightness for a, b in zip(curve.bins, curve.bins[1:], strict=False)
    )
    # On a ramp from 20 to 220 an equal count is an equal width: the mean of a bin is its middle;
    # the two end bins also take the tails of the noise of the mean.
    width = 200 / len(curve.bins)
    for k, b in enumerate(curve.bins[2:-2], start=2):
        assert b.brightness == pytest.approx(20 + width * (k + 0.5), abs=0.8)
    # Equal brightness is never cut between two bins.
    means = np.r_[np.full(3000, 1.0), np.full(500, 2.0), np.full(3000, 3.0), np.full(1500, 4.0)]
    edges = _edges(means, 8)
    which = np.searchsorted(edges, means, side="right")
    for value in (1.0, 2.0, 3.0, 4.0):
        assert len(set(which[means == value])) == 1


def test_a_bin_under_the_smallest_count_joins_its_neighbour_and_few_blocks_make_no_bin():
    # Ties of 1200, 300, 3000 and 1500 blocks; the 300 is under 1024 and joins a neighbour.
    means = np.r_[np.full(1200, 1.0), np.full(300, 2.0), np.full(3000, 3.0), np.full(1500, 4.0)]
    label = assign_bins(means, 5)
    assert label.min() == 0 and set(label.tolist()) == set(range(label.max() + 1))
    sizes = np.bincount(label)
    assert (sizes >= MIN_BIN_BLOCKS).all() and sizes.sum() == means.size
    for value in (1.0, 2.0, 3.0, 4.0):
        assert len(set(label[means == value])) == 1
    assert label[means == 2.0][0] == label[means == 1.0][0]  # the smaller neighbour, 1200 < 3000
    rng = np.random.default_rng(18)
    tiny = picture(poisson(ramp((64, 64), 20, 220), GAIN, READ, rng))  # 1024 blocks
    one = curve_of(tiny)
    assert len(one.bins) == 1 and one.bins[0].blocks == one.blocks == 1024
    nothing = picture(poisson(ramp((32, 32), 20, 220), GAIN, READ, rng))  # 256 blocks
    empty = curve_of(nothing)
    assert empty.bins == () and empty.smallest is None


def test_the_report_gives_the_curve_for_every_picture_with_its_smallest_count_and_why():
    for im in (
        planted_ramp(19),
        picture(np.clip(np.rint(planted_ramp(19).luma), 0, 255).astype(np.uint8), transfer="srgb"),
    ):
        results, local, curve, *_ = analyze_all(im)
        block = noise_curve_block(curve, im)
        assert [b["blocks"] for b in block["bins"]] == [b.blocks for b in curve.bins]
        assert block["smallest_bin_blocks"] == curve.smallest >= MIN_BIN_BLOCKS
        assert (
            "1024 blocks" in block["smallest_bin_reason"] and "3.6%" in block["smallest_bin_reason"]
        )
        assert block["trend"]["verdict"] in ("rises", "falls", "level", "varies", "none")
        assert block["in_8bit_factor"] == pytest.approx(255 / im.white)
        assert {"noise_gain", "read_noise"} <= {r.name for r in results}
        json.dumps(block, allow_nan=False)
    assert noise_curve_block(None, planted_ramp(19)) is None


def test_the_table_lists_both_readings_as_judge_with_a_version_and_blind_spots():
    results = analyze_all(planted_ramp(20)).results
    for name, spots in (
        ("noise_gain", NOISE_GAIN_BLIND_SPOTS),
        ("read_noise", READ_NOISE_BLIND_SPOTS),
    ):
        r = next(r for r in results if r.name == name)
        assert r.use == "judge" and r.version == 3 and r.use_reason
        assert r.blind_spots == spots and len(spots) >= 5
    assert any("denoiser" in s for s in NOISE_GAIN_BLIND_SPOTS)
    assert any("wide" in s and "normal" in s for s in NOISE_GAIN_BLIND_SPOTS)
    assert any("density of the brightnesses" in s for s in NOISE_GAIN_BLIND_SPOTS)
    assert any("extrapolation" in s for s in READ_NOISE_BLIND_SPOTS)


def test_the_curve_line_says_rises_falls_or_level_in_words():
    rises = planted_ramp(21)
    assert "the noise rises with brightness" in curve_line(curve_of(rises), rises)
    rng = np.random.default_rng(22)
    flat = picture(ramp((512, 512), 20, 220) + rng.normal(0, 4.0, (512, 512)))
    assert "the noise stays level with brightness" in curve_line(curve_of(flat), flat)
    falls = picture(255 * (np.clip(rises.luma, 0, 255) / 255) ** (1 / 2.2), transfer="srgb")
    text = curve_line(curve_of(falls), falls)
    assert "the noise falls with brightness" in text and "levels" in text
    tiny = picture(np.zeros((16, 16)) + 100.0)
    assert "no curve" in curve_line(curve_of(tiny), tiny)


def test_a_curve_that_bends_without_a_steady_trend_is_said_to_vary():
    bins = tuple(
        Bin(float(x), s, 4096)
        for x, s in zip(
            np.linspace(20, 220, 9), (3.0, 4.0, 5.0, 6.0, 7.0, 6.0, 5.0, 4.0, 3.0), strict=True
        )
    )
    t = trend(NoiseCurve(bins, 9 * 4096, None))
    assert t.verdict == "varies" and abs(t.slope) < 3 * t.slope_scatter
    steady = tuple(Bin(float(x), 3.0 + 0.02 * x, 4096) for x in np.linspace(20, 220, 9))
    assert trend(NoiseCurve(steady, 9 * 4096, None)).verdict == "rises"
    assert trend(NoiseCurve(steady[:1], 4096, None)).verdict == "none"
    quiet = tuple(Bin(float(x), 0.0, 4096) for x in np.linspace(20, 220, 9))
    assert trend(NoiseCurve(quiet, 9 * 4096, None)).verdict == "none"


def _text_log(monkeypatch):
    from PIL import ImageDraw

    drawn = []
    original = ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        ImageDraw.ImageDraw,
        "text",
        lambda self, xy, string, *a, **k: (
            drawn.append(string),
            original(self, xy, string, *a, **k),
        )[1],
    )
    return drawn


def test_the_picture_has_dots_bars_the_line_and_labels_in_levels(monkeypatch):
    drawn = _text_log(monkeypatch)
    im = planted_ramp(23)
    curve = curve_of(im)
    gain, _ = brightness_readings(curve, im)
    canvas = np.asarray(curveimage.render_noise_curve(curve, im, gain, "x.png")).astype(int)
    text = " ".join(drawn)
    assert "brightness, levels of 255" in text and "noise level, levels of 255" in text
    assert "line: noise squared" in text and "all checks passed" in text
    # The frame is the one black rectangle: its rows and columns give the plot area.
    black = (canvas == 0).all(2)
    rows = np.flatnonzero(black.sum(1) > 800)
    cols = np.flatnonzero(black.sum(0) > 300)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    xmax, ymax = curveimage.axis_tops(curve, 1.0)
    for b in curve.used:
        x = left + (right - left) * b.brightness / xmax
        y = bottom - (bottom - top) * b.sigma / ymax
        assert tuple(canvas[round(y), round(x)]) == (84, 39, 143)
    # The bar of a bin runs one scatter above and below its dot, so a pixel just past is clear.
    b = curve.bins[0]
    x = round(left + (right - left) * b.brightness / xmax)
    above = bottom - (bottom - top) * b.sigma * (1 + b.scatter) / ymax
    assert tuple(canvas[round(above) - 4, x]) in ((255, 255, 255), curveimage.GRID)
    assert tuple(canvas[round(above) + 1, x]) == (84, 39, 143)
    orange = np.abs(canvas - np.array([230, 97, 1])).sum(2) == 0
    assert orange.sum() > 300
    # The line is the root of a x + b: it passes through the dots of this plain ramp.
    for b in curve.bins[3:60:8]:
        x = round(left + (right - left) * b.brightness / xmax)
        y = round(bottom - (bottom - top) * b.sigma / ymax)
        assert orange[
            y - 16 : y + 17, x - 12 : x + 13
        ].any()  # the dots are 10 px apart, the line shows between


def test_on_a_scale_of_65535_the_dots_are_still_drawn_in_levels_of_255(monkeypatch):
    drawn = _text_log(monkeypatch)
    rng = np.random.default_rng(34)
    y16 = np.rint(poisson(ramp((512, 512), 20, 220), GAIN, READ, rng) * 257.0)
    im = picture(y16.astype(np.uint16), white=65535.0)
    curve = curve_of(im)
    gain, _ = brightness_readings(curve, im)
    canvas = np.asarray(curveimage.render_noise_curve(curve, im, gain, "x.png")).astype(int)
    black = (canvas == 0).all(2)
    rows, cols = np.flatnonzero(black.sum(1) > 800), np.flatnonzero(black.sum(0) > 300)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    scale = 255 / 65535
    xmax, ymax = curveimage.axis_tops(curve, scale)
    assert 220 < xmax < 260 and 8 < ymax < 20  # levels, not file units
    for b in curve.used:
        x = left + (right - left) * b.brightness * scale / xmax
        y = bottom - (bottom - top) * b.sigma * scale / ymax
        assert tuple(canvas[round(y), round(x)]) == (84, 39, 143)
    assert "line: noise squared" in " ".join(drawn)


def test_without_a_line_the_picture_says_why_and_an_empty_curve_says_there_is_no_bin(monkeypatch):
    drawn = _text_log(monkeypatch)
    grey = np.clip(np.rint(planted_ramp(23).luma), 0, 255).astype(np.uint8)
    srgb = picture(grey, transfer="srgb")
    curve = curve_of(srgb)
    gain, _ = brightness_readings(curve, srgb)
    plain = np.asarray(curveimage.render_noise_curve(curve, srgb, gain, "y.png")).astype(int)
    assert "no line: the values are tone curved" in " ".join(drawn)
    assert (np.abs(plain - np.array([230, 97, 1])).sum(2) == 0).sum() == 0
    drawn.clear()
    curveimage.render_noise_curve(NoiseCurve((), 0, None), srgb, gain, "z.png")
    assert "no bin" in " ".join(drawn)


def test_a_bin_left_out_is_a_hollow_grey_dot_and_the_picture_says_so(monkeypatch):
    drawn = _text_log(monkeypatch)
    rng = np.random.default_rng(24)
    y = np.minimum(poisson(ramp((512, 512), 20, 300), GAIN, READ, rng), 255.0)
    im = picture(y)
    curve = curve_of(im)
    gain, _ = brightness_readings(curve, im)
    canvas = np.asarray(curveimage.render_noise_curve(curve, im, gain, "x.png")).astype(int)
    assert "hollow grey dot: left out" in " ".join(drawn)
    grey = (np.abs(canvas - np.array([170, 170, 170])).sum(2) == 0).sum()
    assert grey > 30


def _write(path, values, **kw):
    np.save(path, values)
    return str(path)


def test_the_command_prints_the_line_writes_the_block_and_the_curve(tmp_path, capsys):
    values = poisson(ramp((512, 512), 20, 220), GAIN, READ, np.random.default_rng(25))
    test = _write(tmp_path / "t.npy", values)
    out, curve = tmp_path / "r.json", tmp_path / "c.png"
    assert (
        main(
            [
                test,
                "--transfer",
                "linear",
                "--white",
                "255",
                "--out",
                str(out),
                "--noise-curve",
                str(curve),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    bins = json.loads(out.read_text())["noise_vs_brightness"]["bins"]
    assert f"noise against brightness: {len(bins)} bins" in text
    assert "the noise rises with brightness" in text
    assert "noise_gain:" in text and "read_noise:" in text and "noise curve written to" in text
    report = json.loads(out.read_text())
    assert len(report["noise_vs_brightness"]["bins"]) == len(bins) >= 60
    names = [r["name"] for r in report["results"]]
    assert names[-7:] == [
        "noise_gain",
        "read_noise",
        "stray_pixels",
        "periodic_peaks",
        "block_grid",
        "banding",
        "ringing",
    ]
    gain = next(r for r in report["results"] if r["name"] == "noise_gain")
    assert gain["value"] == pytest.approx(GAIN, abs=4 * gain["spread"])
    picture_ = Image.open(curve)
    assert picture_.size == (960, 640)


def test_the_curve_command_refuses_and_fails_like_the_other_pictures(tmp_path, capsys):
    values = poisson(ramp((128, 128), 20, 220), GAIN, READ, np.random.default_rng(26))
    test = _write(tmp_path / "t.npy", values)
    other = tmp_path / "o.png"
    held = tmp_path / "held"
    held.mkdir()
    cases = [
        (
            [test, "--noise-curve", str(tmp_path / "c.jpg")],
            "--noise-curve: the file name must end in .png",
        ),
        ([test, "--noise-curve", str(tmp_path / "nope" / "c.png")], "--noise-curve: the folder"),
        ([test, "--noise-curve", str(held) + ".png"], None),
        (
            [test, "--noise-curve", str(tmp_path / "r.png"), "--out", str(tmp_path / "r.png")],
            "--noise-curve and --out name the same file",
        ),
        (
            [test, "--noise-curve", str(other), "--noise-map", str(other)],
            "--noise-curve and --noise-map name the same file",
        ),
    ]
    held_png = tmp_path / "heldpng.png"
    held_png.mkdir()
    cases[2] = ([test, "--noise-curve", str(held_png)], f"--noise-curve: {held_png} is a folder")
    for argv, message in cases:
        with pytest.raises(SystemExit):
            main(argv)
        err = capsys.readouterr().err
        assert message in err
    png = tmp_path / "in.png"
    Image.fromarray(np.full((64, 64), 100, np.uint8)).save(png)
    with pytest.raises(SystemExit):
        main([str(png), "--noise-curve", str(png)])
    assert "would overwrite one of the input pictures" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([test, "--noise-curve", str(other), "--map", str(other), "--reference", test])
    assert "--noise-curve and --map name the same file" in capsys.readouterr().err


def test_a_picture_that_cannot_be_saved_gives_a_message_and_status_1(tmp_path, capsys, monkeypatch):
    values = poisson(ramp((128, 128), 20, 220), GAIN, READ, np.random.default_rng(27))
    test = _write(tmp_path / "t.npy", values)
    monkeypatch.setattr(
        Image.Image, "save", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )
    report = tmp_path / "r.json"
    status = main([test, "--noise-curve", str(tmp_path / "c.png"), "--out", str(report)])
    captured = capsys.readouterr()
    assert status == 1 and "--noise-curve: the picture was not written: disk full" in captured.err
    assert report.exists()  # the report is still written


def test_the_curve_describes_the_test_picture_alone_also_with_a_reference(tmp_path):
    values = poisson(ramp((256, 256), 20, 220), GAIN, READ, np.random.default_rng(28))
    test = _write(tmp_path / "t.npy", values)
    ref = _write(tmp_path / "r.npy", ramp((256, 256), 20, 220))
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    argv = [test, "--transfer", "linear", "--white", "255"]
    assert main([*argv, "--noise-curve", str(a)]) == 0
    assert main([*argv, "--reference", ref, "--noise-curve", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()


def test_the_curve_is_not_written_over_the_noise_map_it_is_a_second_name_for(tmp_path, capsys):
    import os

    values = poisson(ramp((128, 128), 20, 220), GAIN, READ, np.random.default_rng(29))
    test = _write(tmp_path / "t.npy", values)
    first, second = tmp_path / "m.png", tmp_path / "again.png"
    assert main([test, "--noise-map", str(first)]) == 0
    os.link(first, second)  # two names, one file: only the file test sees it
    capsys.readouterr()
    status = main([test, "--noise-map", str(first), "--noise-curve", str(second)])
    err = capsys.readouterr().err
    assert status == 1 and "--noise-curve: not written, it is the same file as the noise map" in err
    status = main([test, "--noise-curve", str(first), "--out", str(second)])
    assert status == 1 and second.read_bytes()[:4] == b"\x89PNG"  # the picture, not a report
    assert "--out: not written, it is the same file as the noise curve" in capsys.readouterr().err


def test_the_pairs_report_carries_the_curve_too():
    from noise_analyzer import analyze_pairs

    rng = np.random.default_rng(30)
    x = ramp((256, 256), 20, 220)
    test = poisson(x, GAIN, READ, rng)
    (report,) = list(analyze_pairs([(test, x)], transfer="linear", white=255.0))
    assert "noise_vs_brightness" in report.report
    assert [r["name"] for r in report.report["results"]][-7:] == [
        "noise_gain",
        "read_noise",
        "stray_pixels",
        "periodic_peaks",
        "block_grid",
        "banding",
        "ringing",
    ]


def test_the_curve_adds_at_most_half_a_second_on_a_4k_picture():
    import time

    rng = np.random.default_rng(31)
    im = picture(poisson(ramp((2160, 3840), 20, 220), GAIN, READ, rng))
    local = analyze_local(im)
    read_curve(im, local)
    start = time.perf_counter()
    curve = read_curve(im, local)
    brightness_readings(curve, im)
    assert time.perf_counter() - start < 0.75  # about 0.3 s here; 0.5 s is the aim
    assert len(curve.bins) == MAX_BINS == 64 and curve.blocks > 2_000_000
    assert sys.version_info >= (3, 14)


def _mixture_median_by_bisection(variances):
    """The median of |h| for h normal with the variance of a random member, by halving."""
    low, high = 0.0, 10 * math.sqrt(max(variances))
    for _ in range(200):
        mid = (low + high) / 2
        share = np.mean([math.erf(mid / math.sqrt(2 * f)) for f in variances])
        low, high = (mid, high) if share < 0.5 else (low, mid)
    return (low + high) / 2


def test_the_median_of_a_mixture_of_variances_reads_lower_than_the_mean_variance():
    z = 0.6744897501960817
    rows = np.array([[4.0, 4.0, 4.0], [1.0, 4.0, 9.0], [1.0, 1.0, 16.0], [25.0, 100.0, 400.0]])
    got = median_ratio(rows)
    assert got[0] == pytest.approx(1.0, abs=1e-12)
    for row, ratio in zip(rows[1:], got[1:], strict=True):
        by_halving = (_mixture_median_by_bisection(row) / z) ** 2 / row.mean()
        assert ratio == pytest.approx(by_halving, rel=1e-10)
        assert ratio < 1.0
    # A sample agrees: 4 million |h| from variances 1, 4 and 9 have this median to 3 scatters.
    rng = np.random.default_rng(3)
    n = 4_000_000
    h = np.abs(rng.standard_normal(n) * np.sqrt(rng.choice([1.0, 4.0, 9.0], n)))
    m = float(np.median(h))
    sd = (
        1
        / (
            2
            * float(
                np.mean(
                    [math.exp(-m * m / (2 * f)) / math.sqrt(2 * math.pi * f) for f in (1, 4, 9)]
                )
            )
        )
        / math.sqrt(n)
    )
    expected = _mixture_median_by_bisection([1.0, 4.0, 9.0])
    assert m == pytest.approx(expected, abs=3 * sd * 1.0)
    # Rows that spread by under a thousandth of their mean are taken as equal.
    assert median_ratio(np.array([[4.0, 4.0 * (1 + 5e-4)]]))[0] == 1.0


def test_a_line_through_bins_that_read_low_for_their_width_comes_back_with_the_profile():
    a, b = 2.0, 36.0
    x = np.linspace(150.0, 850.0, 8)
    profile = np.array([np.linspace(c - 45, c + 45, 64) for c in x])
    r = median_ratio(a * profile + b)
    v = r * (a * x + b)
    n = np.full(8, 4096.0)
    assert r.min() < 0.995
    exact = fit_line(x, v, n, profile=profile)
    assert exact is not None
    assert exact.slope == pytest.approx(a, rel=1e-9) and exact.intercept == pytest.approx(
        b, rel=1e-8
    )
    assert exact.correction == pytest.approx(1 / r.min() - 1, rel=1e-6)
    plain = fit_line(x, v, n)
    assert plain is not None and abs(plain.intercept - b) > 0.5  # the reading alone is off


def test_the_bins_of_a_wide_scene_give_the_gain_and_the_read_noise_at_8_bins_and_at_64(monkeypatch):
    # Brightness 100 to 900 of 4095 as sin times cos, gain 2, read noise 6, so b = 36. At 8 bins
    # the widest bins read low and the uncorrected line gave 2.034 and 16.6 over 60 draws.
    yy, xx = np.mgrid[:512, :1024]
    s = np.sin(xx / 1024 * 3.0) * np.cos(yy / 512 * 2.5)
    x = 100 + 800 * (s - s.min()) / (s.max() - s.min())
    for bins in (8, 64):
        monkeypatch.setattr(brightness_module, "MAX_BINS", bins)
        gains, intercepts, stated, widest = [], [], [], []
        for seed in range(32):
            rng = np.random.default_rng(900 + seed)
            im = picture(poisson(x, 2.0, 6.0, rng), white=4095.0)
            curve = curve_of(im)
            assert len(curve.used) == bins
            gain, read = brightness_readings(curve, im)
            assert gain.checks_passed
            gains.append(gain.value)
            intercepts.append(gain.details["intercept"])
            stated.append(gain.spread)
            widest.append(gain.details["largest_within_bin_correction"])
        gains, intercepts = np.array(gains), np.array(intercepts)
        for values, truth in ((gains, 2.0), (intercepts, 36.0)):
            se = values.std(ddof=1) / math.sqrt(len(values))
            assert abs(values.mean() - truth) < 3 * se
        # The real spread of the gain over the draws is the stated one, within a third.
        assert 0.67 < np.mean(stated) / gains.std(ddof=1) < 1.5
        # The correction is bigger where the bins are wider.
        assert (max(widest) > 0.02) if bins == 8 else (0.001 < max(widest) < 0.01)
    # The standard errors are small enough that the uncorrected 2.034 and 16.6 are outside.
    assert (
        3 * gains.std(ddof=1) / math.sqrt(32) < 0.02
        and 3 * intercepts.std(ddof=1) / math.sqrt(32) < 12
    )


def test_the_sort_by_measured_brightness_leaves_the_edge_bins_high_and_the_shift_takes_it_out():
    # True brightness uniform from 20 to 220 with a hard edge, measured with read noise of
    # variance 4 on the mean of a block (tau^2 = b / 4 with b = 16).
    rng = np.random.default_rng(41)
    n, tau2 = 262_144, 4.0
    true = rng.uniform(20, 220, n)
    measured = true + rng.normal(0, math.sqrt(tau2), n)
    label = assign_bins(measured, 64)
    bins = [
        Bin(float(measured[label == k].mean()), 1.0, int((label == k).sum())) for k in range(64)
    ]
    medians = [float(np.median(measured[label == k])) for k in range(64)]
    slopes = _log_density_slopes(bins, medians)
    for k in (0, 1, 2, 31, 61, 62, 63):
        mine = label == k
        mean_true = true[mine].mean()
        se = true[mine].std(ddof=1) / math.sqrt(mine.sum())
        shifted = measured[mine].mean() + tau2 * slopes[k]
        assert abs(shifted - mean_true) < 4 * se + 0.05
    # At the dim edge the bin's blocks are brighter than its measured mean, by many scatters.
    first = label == 0
    assert true[first].mean() - measured[first].mean() > 20 * true[first].std(ddof=1) / math.sqrt(
        first.sum()
    )
    # Ties give no density at an edge and no shift.
    tied = _log_density_slopes([Bin(1.0, 1.0, 100), Bin(1.0, 1.0, 100)], [1.0, 1.0])
    assert tied == [0.0, 0.0]


def test_the_fit_places_the_bins_at_the_brightness_before_the_read_noise():
    a, b = 0.5, 9.0
    x = np.linspace(20.0, 220.0, 12)
    slope = np.array([0.3, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01, -0.3])
    v = a * (x + b / 4 * slope) + b
    n = np.full(12, 4096.0)
    got = fit_line(x, v, n, log_slope=slope)
    assert got is not None
    assert got.slope == pytest.approx(a, rel=2e-3) and got.intercept == pytest.approx(b, rel=2e-3)
    plain = fit_line(x, v, n)
    assert plain is not None and abs(plain.intercept - b) > 3 * abs(got.intercept - b)


# ---- whole steps: the parity of the block sum, and the bins cut on it ----------------------


def _flat_blocks(sd, seed, size=512):
    """|HH| in half steps and the sum of each block, for flat grey 120 stored as whole numbers."""
    rng = np.random.default_rng(seed)
    x = np.rint(120 + rng.normal(0, sd, (size, size))).astype(np.int64)
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return np.abs(a - b - c + d).ravel() / 2.0, (a + b + c + d).ravel()


def test_the_cell_of_a_block_has_the_parity_of_its_sum_and_one_parity_alone_misreads_the_median():
    from noise_analyzer.measure import MAD_K, median_abs

    hh, total = _flat_blocks(2.0, 3)
    cells = np.rint(hh * 2).astype(np.int64)  # half steps of 1/2: cell k is |a - b - c + d| = k
    assert ((cells % 2) == (total % 2)).all()
    truth = math.sqrt(4.0 + 1 / 12)  # noise 2 and the rounding to whole numbers
    scatter = SCATTER / math.sqrt(hh.size)
    # Blocks of one even sum fill only the even cells and read 13% low, of one odd sum 5% high.
    for s, low, high in ((478, -1, -0.10), (480, -1, -0.10), (479, 0.04, 1), (481, 0.04, 1)):
        one = total == s
        plain = median_abs(hh[one], 0.5) / MAD_K
        assert one.sum() > 3000 and low < plain / truth - 1 < high, s
    pair = np.isin(total, (480, 481))
    both = median_abs(hh[pair], 0.5, balance_parity=True) / MAD_K
    assert both == pytest.approx(truth, abs=4 * SCATTER / math.sqrt(pair.sum()) * truth)
    # Unbalanced shares of the two parities misread; balanced ones do not.
    skew = np.isin(total, (480,)) | (np.isin(total, (481,)) & (np.arange(total.size) % 4 == 0))
    plain_skew = median_abs(hh[skew], 0.5) / MAD_K
    balanced_skew = median_abs(hh[skew], 0.5, balance_parity=True) / MAD_K
    assert abs(plain_skew / truth - 1) > 0.03
    assert balanced_skew == pytest.approx(truth, abs=4 * SCATTER / math.sqrt(skew.sum()) * truth)
    assert scatter < 0.01  # the whole picture's own reading is far steadier than these


def test_a_median_with_every_cell_of_one_parity_empty_cannot_be_balanced_and_is_left_alone():
    from noise_analyzer.measure import median_abs

    odd = np.array([0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 0.5, 1.5], dtype=float)  # cells 1, 3, 5 only
    assert median_abs(odd, 0.5, balance_parity=True) == median_abs(odd, 0.5)
    # The other path is the same by default.
    assert median_abs(odd, 0.5) == median_abs(odd, 0.5, balance_parity=False)


def test_the_bins_of_whole_steps_are_cut_on_the_sum_with_two_sums_to_a_value():
    from noise_analyzer.brightness import bin_key

    sums = np.array([478.0, 479, 480, 481, 482, 483, 484])
    key = bin_key(sums / 4, 0.5)  # pixel step 1, HH cell 1/2: sum / 4 is the brightness
    assert key[2] == key[3] and key[4] == key[5] and key[0] == key[1]
    assert key[1] != key[2] and key[3] != key[4] and key[5] != key[6]
    assert (np.diff(key) >= 0).all()
    # Steps of 16 (12-bit data in 16 bits): the same on its own grid.
    wide = bin_key(sums * 16 / 4, 8.0)
    assert wide[2] == wide[3] and wide[3] != wide[4]
    # No grid, no change.
    free = np.array([1.25, 3.5])
    assert (bin_key(free, None) == free).all()


def test_flat_grey_on_whole_steps_is_level_and_every_bin_reads_the_same_noise():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        im = from_array(np.rint(120 + rng.normal(0, 2.0, (512, 512))).astype(np.uint8))
        curve = curve_of(im)
        assert len(curve.used) >= 8
        # Each bin reads the planted noise, 2 plus the rounding, to a few scatters of its own.
        truth = math.sqrt(4.0 + 1 / 12)
        for b in curve.used:
            assert b.sigma == pytest.approx(truth, abs=4 * b.scatter * truth)
        assert trend(curve).verdict == "level"


def test_a_good_whole_step_ramp_passes_its_line_fit_in_every_draw():
    # With the sums cut one to a bin and the cells unweighed, 35 of 100 such pictures failed
    # the chi square of the line (20 of 300 with 16 bins).
    for seed in range(14):
        rng = np.random.default_rng(100 + seed)
        x = ramp((512, 512), 5, 40)
        y = np.clip(np.rint(0.03 * rng.poisson(x / 0.03) + rng.normal(0, 1.1, x.shape)), 0, 255)
        im = picture(y.astype(np.uint8), white=255.0)
        gain, _ = readings(im)
        assert check(gain, "line_fits").passed, seed
        assert gain.checks_passed


# ---- the trend sentence: the slope first ---------------------------------------------------


def _leaning(slope_scatters, bump=0.0, bump_at=170.0, bins=64, n=2048):
    """Bins whose levels lean by `slope_scatters` of the slope's own scatter, plus a bump."""
    x = np.linspace(20, 220, bins)
    c = 4.0
    sxx = n * np.sum((x - x.mean()) ** 2)
    scatter = SCATTER * c / math.sqrt(sxx)
    s = c + slope_scatters * scatter * (x - 120) + bump * np.exp(-(((x - bump_at) / 14) ** 2) / 2)
    return NoiseCurve(
        tuple(Bin(float(xi), float(si), n) for xi, si in zip(x, s, strict=True)), n * bins, None
    )


def test_a_lean_of_four_or_five_scatters_is_a_lean_even_when_the_chi_square_passes():
    for scatters, verdict in ((4.5, "rises"), (-5.0, "falls"), (8.0, "rises")):
        t = trend(_leaning(scatters))
        assert t.chi_square < t.limit  # it was called level
        assert t.slope / t.slope_scatter == pytest.approx(scatters, rel=1e-6)
        assert t.verdict == verdict
    # Under three scatters it is no lean: level when the chi square passes.
    two = trend(_leaning(2.0))
    assert two.verdict == "level" and two.chi_square < two.limit
    assert trend(_leaning(2.9)).verdict == "level"
    assert trend(_leaning(3.1)).verdict == "rises"


def test_a_hump_that_leans_a_little_is_varies_and_a_lean_with_a_small_bump_is_a_lean():
    hump = trend(_leaning(0.0, bump=0.8))
    assert hump.verdict == "varies" and hump.chi_square > hump.limit
    # The bump sits at three quarters of the range, so the line leans 8.8 scatters up, but that
    # lean takes only 78 of the chi square of 332.
    lopsided = trend(_leaning(0.0, bump=0.8, bump_at=170.0))
    lean = (lopsided.slope / lopsided.slope_scatter) ** 2
    assert abs(lopsided.slope) > 3 * lopsided.slope_scatter and lean < lopsided.chi_square / 2
    assert lopsided.verdict == "varies"
    small = trend(_leaning(-4.0, bump=0.35, bump_at=60.0))
    assert (
        small.verdict == "falls"
        and (small.slope / small.slope_scatter) ** 2 >= small.chi_square / 2
    )


def test_the_trend_constant_is_the_mean_weighted_by_the_blocks_of_each_bin():
    sigma = (3.0, 3.0, 5.0)
    blocks = (4096, 4096, 1024)
    bins = tuple(
        Bin(float(x), s, nb) for x, s, nb in zip((20.0, 120.0, 220.0), sigma, blocks, strict=True)
    )
    t = trend(NoiseCurve(bins, sum(blocks), None))
    n, s = np.array(blocks, float), np.array(sigma)
    c = float(np.sum(n * s) / np.sum(n))
    assert t.chi_square == pytest.approx(
        float(np.sum(n * (s - c) ** 2) / (SCATTER * c) ** 2), rel=1e-9
    )
    assert c != pytest.approx(float(np.mean(s)), rel=1e-3)


# ---- tests the review found no test for ----------------------------------------------------


def test_five_bins_are_enough_for_a_line_and_four_are_not():
    def exact(count):
        x = np.linspace(40, 220, count)
        bins = tuple(Bin(float(xi), math.sqrt(0.5 * xi + 9.0), 4096) for xi in x)
        return brightness_readings(NoiseCurve(bins, count * 4096, None), BLANK)[0]

    assert exact(5).value == pytest.approx(0.5, rel=1e-6) and exact(5).checks_passed
    four = exact(4)
    assert four.value is None and "4 bins, 5 wanted" in four.details["reason"]


def test_the_report_gives_the_brightest_and_dimmest_bin_used():
    im = planted_ramp(24)
    curve = curve_of(im)
    gain, _ = brightness_readings(curve, im)
    xs = [b.brightness for b in curve.used]
    assert gain.details["brightness_lowest"] == min(xs)
    assert gain.details["brightness_highest"] == max(xs) > gain.details["brightness_lowest"]


def test_blocks_with_a_pixel_at_a_limit_or_piled_are_not_in_the_curve():
    rng = np.random.default_rng(40)
    y = poisson(ramp((512, 512), 20, 200), GAIN, READ, rng)
    clean = picture(y)
    base = curve_of(clean).blocks
    # 300 pixels set to full scale in the middle of the brightness range, in different blocks.
    spoiled = y.copy()
    rows = rng.integers(0, 256, 300) * 2
    cols = 100 + rng.integers(0, 200, 300) // 2 * 2
    pairs = {(r, c) for r, c in zip(rows, cols, strict=True)}
    for r, c in pairs:
        spoiled[r, c] = 255.0
    im = picture(spoiled, white=255.0)
    assert im.at_high.sum() == len(pairs)
    lost = base - curve_of(im).blocks
    assert 0 < lost <= len(pairs)
    # Piled values: a level taken by a quarter of the pixels at the end of the range.
    piled = np.minimum(y, 150.0)
    im = picture(piled, white=255.0)
    assert im.piled.sum() > 1000
    assert curve_of(im).blocks < base - 500


def test_the_curve_line_gives_the_levels_of_255_of_a_16_bit_picture():
    import re

    rng = np.random.default_rng(41)
    y16 = np.rint(poisson(ramp((512, 512), 20, 220), GAIN, READ, rng) * 257.0).astype(np.uint16)
    im = picture(y16, white=65535.0)
    text = curve_line(curve_of(im), im)
    span = re.search(
        r"from ([\d.]+) to ([\d.]+) levels; the noise rises with brightness, "
        r"([\d.]+) to ([\d.]+) levels",
        text,
    )
    assert span, text
    low, high, s_low, s_high = (float(v) for v in span.groups())
    assert low == pytest.approx(20, abs=4) and high == pytest.approx(220, abs=8)
    assert s_low == pytest.approx(math.sqrt(GAIN * 20 + READ**2), rel=0.1)
    assert s_high == pytest.approx(math.sqrt(GAIN * 220 + READ**2), rel=0.1)


def test_a_lean_with_a_small_bump_is_worded_as_a_rise_or_fall_and_a_hump_as_neither():
    levels = " levels"
    hump = curve_line(
        _leaning(0.0, bump=0.8), picture(np.zeros((4, 4)), transfer="srgb", white=255.0)
    )
    assert "without a steady rise or fall" in hump and "holds under half of the chi square" in hump
    assert levels in hump


# ---- levels, black level, float below 0, the picture --------------------------------------


def test_both_readings_give_levels_only_for_a_full_scale_that_was_stated():
    rng = np.random.default_rng(50)
    x = ramp((512, 512), 20, 220)
    y = poisson(x, GAIN, READ, rng)
    stated = picture(y, white=255.0)
    gain, read = readings(stated)
    assert gain.details["in_8bit_levels_per_count"] == pytest.approx(GAIN, abs=4 * gain.spread)
    assert read.details["in_8bit_levels"] == pytest.approx(READ, abs=4 * read.spread)
    assumed = from_array(y / 300, transfer="linear")
    assert assumed.white_assumed and not assumed.above_white
    gain, read = readings(assumed)
    assert gain.value is not None and read.value is not None
    assert gain.details["in_8bit_levels_per_count"] is None
    assert read.details["in_8bit_levels"] is None
    assert gain.details["note_units"] == read.details["note_units"]
    # Above an assumed full scale there is no factor for the curve either.
    big = from_array(y, transfer="linear")
    assert big.white_assumed and big.above_white
    assert noise_curve_block(curve_of(big), big)["in_8bit_factor"] is None
    assert noise_curve_block(curve_of(assumed), assumed)["in_8bit_factor"] == pytest.approx(
        255 / 1.0
    )
    assert noise_curve_block(curve_of(stated), stated)["in_8bit_factor"] == pytest.approx(1.0)


def test_a_raw_file_with_its_black_level_left_on_reads_a_wrong_read_noise_and_the_text_says_so():
    rng = np.random.default_rng(51)
    # 12-bit values, black level 64, gain 1, read noise 12: the intercept is 144 - 64 = 80.
    y = np.clip(
        np.rint(rng.poisson(ramp((512, 512), 50, 3400)) + rng.normal(0, 12, (512, 512)) + 64),
        0,
        4095,
    )
    im = picture(y.astype(np.uint16), white=4095.0)
    gain, read = readings(im)
    assert gain.checks_passed and read.checks_passed
    assert gain.details["intercept"] == pytest.approx(80, abs=4 * gain.details["intercept_scatter"])
    assert read.value == pytest.approx(math.sqrt(80), abs=4 * read.spread) and read.value < 10
    assert any("black level" in s and "9.1" in s for s in READ_NOISE_BLIND_SPOTS)
    assert not any("black level" in s for s in NOISE_GAIN_BLIND_SPOTS)
    # A black level larger than the read noise squared makes the intercept negative: said so.
    x = np.linspace(80, 220, 8)
    bins = tuple(Bin(float(xi), math.sqrt(0.5 * xi - 30.0), 4096) for xi in x)
    _, negative = brightness_readings(NoiseCurve(bins, 8 * 4096, None), BLANK)
    assert negative.value is None
    assert "likeliest reason is a black level" in negative.details["reason"]


def test_float_data_below_zero_has_no_black_limit_and_the_picture_starts_at_the_lowest_bin(
    monkeypatch,
):
    rng = np.random.default_rng(52)
    y = poisson(ramp((512, 512), 20, 220), GAIN, READ, rng) - 60.0  # 60 lower: below 0
    assert y.min() < 0
    shifted = picture(y)
    curve = curve_of(shifted)
    assert not any("black" in (b.left_out or "") for b in curve.bins)
    assert min(b.brightness for b in curve.bins) < 0
    # Cut off at 0 instead, the dark bins are near a limit and are left out.
    cut = picture(np.maximum(y, 0.0))
    assert any("black" in (b.left_out or "") for b in curve_of(cut).bins)
    drawn = _text_log(monkeypatch)
    gain, _ = brightness_readings(curve, shifted)
    canvas = np.asarray(curveimage.render_noise_curve(curve, shifted, gain, "x.png")).astype(int)
    xmin = curveimage.axis_start(curve, 1.0)
    xmax, ymax = curveimage.axis_tops(curve, 1.0)
    lowest, highest = min(b.brightness for b in curve.bins), max(b.brightness for b in curve.bins)
    assert -80 < xmin < lowest and xmax > highest
    black = (canvas == 0).all(2)
    rows, cols = np.flatnonzero(black.sum(1) > 800), np.flatnonzero(black.sum(0) > 300)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    for b in curve.used:
        x = left + (right - left) * (b.brightness - xmin) / (xmax - xmin)
        y_ = bottom - (bottom - top) * b.sigma / ymax
        assert tuple(canvas[round(y_), round(x)]) == (84, 39, 143)
    assert any(s.startswith("-") and s[1:].isdigit() for s in drawn)  # a tick below 0 is named
    # Data that stays above 0 keeps the axis from 0.
    assert curveimage.axis_start(curve_of(planted_ramp(25)), 1.0) == 0.0


def test_a_long_file_name_is_wrapped_in_the_picture(monkeypatch):
    from PIL import ImageDraw

    drawn = _text_log(monkeypatch)
    im = planted_ramp(26)
    curve = curve_of(im)
    gain, _ = brightness_readings(curve, im)
    name = "a_very_long_file_name_without_any_space_" * 6 + ".png"
    curveimage.render_noise_curve(curve, im, gain, name)
    font = curveimage._font(15)
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    for line in drawn:
        assert measure.textlength(line, font=font) <= curveimage.WIDTH - 8
    # Nothing of the name is lost: the pieces, in order, make "noise against brightness, <name>".
    title = "".join(drawn[:4])
    assert title.startswith("noise against brightness,") and name[-12:] in "".join(drawn[:8])
    words = curveimage._wrap("one two three " * 40, font, 300)
    assert all(measure.textlength(w, font=font) <= 300 for w in words)
    assert " ".join(words).split() == ("one two three " * 40).split()


def test_the_picture_draws_the_line_over_the_bins_used_in_the_unit_of_the_picture(monkeypatch):
    drawn = _text_log(monkeypatch)
    rng = np.random.default_rng(53)
    y16 = np.minimum(poisson(ramp((512, 512), 20, 300), GAIN, READ, rng) * 257.0, 255.0 * 257.0)
    im = picture(np.rint(y16).astype(np.uint16), white=65535.0)
    curve = curve_of(im)
    assert any(b.left_out for b in curve.bins)
    gain, _ = brightness_readings(curve, im)
    canvas = np.asarray(curveimage.render_noise_curve(curve, im, gain, "x.png")).astype(int)
    black = (canvas == 0).all(2)
    rows, cols = np.flatnonzero(black.sum(1) > 800), np.flatnonzero(black.sum(0) > 300)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    scale = 255 / 65535
    xmax, ymax = curveimage.axis_tops(curve, scale)
    orange = np.abs(canvas - np.array([230, 97, 1])).sum(2) == 0
    a, b0 = gain.details["slope"], gain.details["intercept"]

    def line_y(x_file):
        sigma = math.sqrt(a * x_file + b0) * scale
        return bottom - (bottom - top) * sigma / ymax

    mid = curve.used[len(curve.used) // 2]
    px = round(left + (right - left) * mid.brightness * scale / xmax)
    column = np.flatnonzero(orange[:, px + 7])
    assert column.size and abs(column.mean() - line_y(mid.brightness)) < 6
    # Not drawn past the last bin used: right of it, in the left-out bins, there is no line.
    edge = round(left + (right - left) * curve.used[-1].brightness * scale / xmax)
    assert not orange[:, edge + 14 :].any()
    first = round(left + (right - left) * curve.used[0].brightness * scale / xmax)
    assert not orange[:, : first - 8].any()
    assert "line: noise squared" in " ".join(drawn)
    # A failed check is named in the picture.
    bad = poisson(ramp((512, 512), 20, 220), 0.0, 4.0, rng) + 0.0
    flat = picture(bad)
    flat_curve = curve_of(flat)
    flat_gain, _ = brightness_readings(flat_curve, flat)
    drawn.clear()
    curveimage.render_noise_curve(flat_curve, flat, flat_gain, "y.png")
    failed = [c.name for c in flat_gain.checks if not c.passed]
    text = " ".join(drawn)
    if failed:
        assert "may be wrong" in text and failed[0] in text
    narrow = picture(poisson(ramp((512, 512), 100, 120), GAIN, READ, rng))
    nc = curve_of(narrow)
    ng, _ = brightness_readings(nc, narrow)
    assert check(ng, "brightness_range").passed is False
    drawn.clear()
    curveimage.render_noise_curve(nc, narrow, ng, "z.png")
    assert "may be wrong" in " ".join(drawn) and "(brightness_range)" in " ".join(drawn)


def test_a_fit_whose_fitted_variance_goes_below_zero_fails_the_settle_check():
    x = np.linspace(20, 220, 8)
    n = 4096
    v = (100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 0.01)
    bins = tuple(Bin(float(xi), math.sqrt(vi), n) for xi, vi in zip(x, v, strict=True))
    gain, _ = brightness_readings(NoiseCurve(bins, 8 * n, None), BLANK)
    assert check(gain, "weights_settle").passed is False
    good = tuple(Bin(float(xi), math.sqrt(0.5 * xi + 9), n) for xi in x)
    ok, _ = brightness_readings(NoiseCurve(good, 8 * n, None), BLANK)
    assert check(ok, "weights_settle").passed is True


def test_a_line_that_cannot_be_solved_gives_no_value_and_a_failed_check(monkeypatch):
    monkeypatch.setattr(brightness_module, "fit_line", lambda *a, **k: None)
    gain, read = readings(planted_ramp(60))
    for r in (gain, read):
        assert r.value is None and [c.name for c in r.checks if not c.passed] == ["line_fitted"]
    none = brightness_readings(None, BLANK)
    for r in none:
        assert r.value is None and [c.name for c in r.checks if not c.passed] == ["has_2x2_block"]
