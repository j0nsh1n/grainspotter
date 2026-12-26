"""Pictures of parallel bands: the shift across them is known, the shift along them is not.

A scene that varies in one direction only (bands) leaves a shift along the bands unseen, since
moving the bands along themselves changes nothing. Every expected value is planted: the scenes
are sums of waves of the position across the bands evaluated at the shifted position, so a
shifted copy is exact, and the movement across the bands is the shift times the unit vector
across them.
"""

import math

import numpy as np
import pytest

import noise_analyzer.compare as compare_module
from noise_analyzer import from_array
from noise_analyzer.compare import compare


def across_of(angle):
    """The unit vector across the bands (x, y), pointing towards +x or, along y, towards +y."""
    unit = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    if unit[0] < -1e-12 or (abs(unit[0]) <= 1e-12 and unit[1] < 0):
        unit = (-unit[0], -unit[1])
    return unit


def field(angle, shift, seed, shape, fmax=0.3):
    """Brightness near 0.5 with waves across the bands at `angle`, moved by shift (x, y)."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(0.02, fmax, 24)
    amp = k**-0.5 / math.sqrt(float((k**-1).sum()) / 2)
    phase = rng.uniform(0, 2 * np.pi, 24)
    rows = np.arange(shape[0])[:, None, None] - shift[1]
    cols = np.arange(shape[1])[None, :, None] - shift[0]
    t = math.cos(math.radians(angle)) * cols + math.sin(math.radians(angle)) * rows
    return 0.5 + 0.06 * (amp * np.cos(2 * np.pi * k * t + phase)).sum(axis=2)


def pair(angle, shift, seed=0, noise=2.0, shape=(256, 256), extra=None, fmax=0.3):
    """(test, reference): the reference is clean, the test has noise of `noise` levels of 255.

    `extra` is a second set of bands, (angle, weight), added to both pictures.
    """
    x = field(angle, (0, 0), seed, shape, fmax)
    y = field(angle, shift, seed, shape, fmax)
    if extra is not None:
        x = x + extra[1] * (field(extra[0], (0, 0), seed + 1, shape) - 0.5)
        y = y + extra[1] * (field(extra[0], shift, seed + 1, shape) - 0.5)
    y = y + noise / 255 * np.random.default_rng(seed + 500).standard_normal(shape)
    return y, x


def read(y, x):
    return {
        r.name: r for r in compare(from_array(y, transfer="srgb"), from_array(x, transfer="srgb"))
    }


def failed(result):
    return {c.name for c in result.checks if not c.passed}


def truth_across(angle, shift):
    unit = across_of(angle)
    return shift[0] * unit[0] + shift[1] * unit[1]


@pytest.mark.parametrize("angle", [30, 45, 63, 135])
@pytest.mark.parametrize("noise", [1.0, 8.0])
def test_slanted_bands_give_the_movement_across_them_and_no_shift_on_either_axis(angle, noise):
    shift = (4.0, 7.0)
    r = read(*pair(angle, shift, seed=angle, noise=noise))
    for name in ("shift_x", "shift_y"):
        assert r[name].value is None and r[name].spread is None
        assert "fixed_in_both_directions" in failed(r[name])
    details = r["shift_x"].details
    assert details["shift_across"] == pytest.approx(truth_across(angle, shift), abs=0.05)
    unit = across_of(angle)
    assert details["direction_across_degrees"] == pytest.approx(
        math.degrees(math.atan2(unit[1], unit[0])), abs=0.2
    )
    assert 0 < details["shift_across_spread"] < 0.25


@pytest.mark.parametrize(
    "angle, known, truth",
    [(0, "shift_x", 4.0), (90, "shift_y", 7.0)],
)
def test_upright_and_level_bands_give_the_axis_across_them_as_before(angle, known, truth):
    r = read(*pair(angle, (4.0, 7.0), seed=3))
    other = "shift_y" if known == "shift_x" else "shift_x"
    assert r[known].value == pytest.approx(truth, abs=0.05) and not failed(r[known])
    assert r[other].value is None and "has_structure" in failed(r[other])
    assert "fixed_in_both_directions" not in failed(r[known]) | failed(r[other])
    assert "shift_across" not in r[known].details


def test_bands_within_half_a_degree_of_an_axis_are_read_by_the_checks_of_the_axes():
    r = read(*pair(0.3, (4.0, 7.0), seed=4))
    assert r["shift_x"].value == pytest.approx(4.0, abs=0.1)
    assert r["shift_y"].value is None and "has_structure" in failed(r["shift_y"])
    assert "fixed_in_both_directions" not in failed(r["shift_x"])
    # a lean of 2 degrees is already bands that are neither upright nor level
    r = read(*pair(2.0, (4.0, 7.0), seed=4))
    assert r["shift_x"].value is None and r["shift_y"].value is None
    assert "fixed_in_both_directions" in failed(r["shift_x"])
    assert r["shift_x"].details["shift_across"] == pytest.approx(
        truth_across(2.0, (4.0, 7.0)), abs=0.05
    )


def test_no_band_picture_has_a_shift_off_by_a_pixel_and_no_failed_check():
    rng = np.random.default_rng(2026)
    for index in range(24):
        angle = float(rng.uniform(0, 180))
        shift = (float(rng.integers(-12, 13)), float(rng.integers(-12, 13)))
        r = read(*pair(angle, shift, seed=index, noise=float(rng.uniform(1, 8))))
        for name, planted in (("shift_x", shift[0]), ("shift_y", shift[1])):
            if r[name].value is not None and abs(r[name].value - planted) > 1:
                assert failed(r[name]), (angle, shift, name, r[name].value)
        if r["shift_x"].value is None and r["shift_y"].value is None:
            assert "shift_across" in r["shift_x"].details or "has_structure" in failed(r["shift_x"])


def test_a_second_direction_that_is_real_gets_both_shifts():
    shift = (4.0, -5.0)
    for extra in ((120, 1.0), (120, 0.5), (100, 0.6)):
        r = read(*pair(30, shift, seed=5, extra=extra))
        assert r["shift_x"].value == pytest.approx(shift[0], abs=0.05), extra
        assert r["shift_y"].value == pytest.approx(shift[1], abs=0.05), extra
        assert not failed(r["shift_x"]) and not failed(r["shift_y"]), extra
        assert "shift_across" not in r["shift_x"].details


def test_bands_too_noisy_to_read_have_no_movement_across_either():
    r = read(*pair(30, (4.0, 7.0), seed=6, noise=90.0))
    assert r["shift_x"].value is None
    assert "shift_across" not in r["shift_x"].details
    assert "fixed_in_both_directions" not in failed(r["shift_x"])


def test_a_movement_across_that_is_not_known_to_the_limit_is_not_given(monkeypatch):
    y, x = pair(30, (4.0, 7.0), seed=6, noise=2.0)
    assert "shift_across" in read(y, x)["shift_x"].details
    # With the limit on the scatter under what noise of 2 levels leaves (about 0.002 pixel)
    # the movement across is not known either
    monkeypatch.setattr(compare_module, "MAX_SHIFT_SPREAD", 1e-4)
    r = read(y, x)
    assert "shift_across" not in r["shift_x"].details
    assert "fixed_in_both_directions" not in failed(r["shift_x"])
    assert r["shift_x"].value is None


@pytest.mark.parametrize("angle", [30, 63])
def test_the_readings_after_the_shift_use_the_shortest_shift_that_has_the_movement_across(angle):
    # The planted noise is 3 levels of 255 in the test picture and none in the reference
    # Waves of 0.08 cycle per pixel at most: the shortest shift has a fraction on both axes, and
    # a finer wave is not resampled exactly
    y, x = pair(angle, (4.0, 7.0), seed=7, noise=3.0, fmax=0.08)
    r = read(y, x)
    assert r["gain"].value == pytest.approx(1.0, abs=0.01)
    assert abs(r["offset"].value) < 0.003
    assert r["added_noise"].value == pytest.approx(3 / 255, rel=0.1)
    assert "shift_known" not in failed(r["gain"])
    # the same pictures with no movement at all read the same added noise
    still = read(*pair(angle, (0.0, 0.0), seed=7, noise=3.0, fmax=0.08))
    assert r["added_noise"].value == pytest.approx(still["added_noise"].value, rel=0.1)
    assert r["difference_unrelated"].value == pytest.approx(
        still["difference_unrelated"].value, rel=0.1
    )


def test_the_whole_pixel_part_follows_the_shortest_shift():
    r = read(*pair(30, (4.0, 7.0), seed=8))
    details = r["shift_x"].details
    unit = across_of(30)
    shortest = (details["shift_across"] * unit[0], details["shift_across"] * unit[1])
    assert details["whole_pixels_x"] == round(shortest[0])
    assert details["whole_pixels_y"] == round(shortest[1])


def test_the_reach_and_the_scatter_along_an_axis_are_those_of_the_axes():
    # A picture that is not square: the bins along x and along y are not the same size
    rng = np.random.default_rng(9)
    x = rng.standard_normal((96, 160))
    x = (x + np.roll(x, 1, 0) + np.roll(x, 1, 1)) / 3
    y = x + 0.05 * rng.standard_normal(x.shape)
    sp = compare_module._spectra(x, y, np.ones(x.shape, dtype=bool))
    fit = compare_module._fit_plane(sp, 0.05)
    assert fit is not None
    shift, cov, misfit, _, reach, moments = fit
    fractions = (float(shift[0]), float(shift[1]))
    along_x = compare_module._along(np.array([1.0, 0.0]), moments, cov, misfit, sp, fractions)
    along_y = compare_module._along(np.array([0.0, 1.0]), moments, cov, misfit, sp, fractions)
    assert along_x.reach == pytest.approx(reach[0], rel=1e-9)
    assert along_y.reach == pytest.approx(reach[1], rel=1e-9)
    # the scatter along an axis is the formula of the axes
    expected = misfit * math.sqrt(compare_module._axis_bandwidth(sp, 1) * float(cov[0, 0]))
    assert along_x.spread == pytest.approx(expected, rel=1e-9)


def test_the_window_factor_along_any_direction_is_that_of_a_wave_whose_slope_it_reads():
    # A single wave x = cos(2 pi f . p) has the slope g = -2 pi |f| sin(...) along its normal
    # and (n . u) times that along any unit vector u, so the factor N sum(w^4 g^2) / (E sum(w^2
    # g^2)) has the factor (n . u)^2 on top and bottom: it is the same along every direction
    # that has a slope.
    rows, columns = 128, 160
    angle = math.radians(30)
    yy, xx = np.mgrid[:rows, :columns]
    x = 0.5 + 0.2 * np.cos(2 * np.pi * 0.07 * (math.cos(angle) * xx + math.sin(angle) * yy))
    sp = compare_module._spectra(x, x, np.ones(x.shape, dtype=bool))
    factors = [
        compare_module._direction_bandwidth(sp, (math.cos(a), math.sin(a)))
        for a in (angle, math.radians(75), math.radians(-20))
    ]
    assert factors[1] == pytest.approx(factors[0], rel=1e-4)
    assert factors[2] == pytest.approx(factors[0], rel=1e-4)
    assert compare_module._axis_bandwidth(sp, 1) == pytest.approx(
        compare_module._direction_bandwidth(sp, (1.0, 0.0)), rel=1e-12
    )
