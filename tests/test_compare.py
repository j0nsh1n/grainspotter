"""Build step 2a: a test picture against a clean reference of the same size.

Every expected value is a planted number or comes from the math of the
reference-comparison section of docs/math-walkthrough.html, never from what the
code returned. Scenes are sums of sinusoids evaluated at (p - shift), so a
shifted copy is exact and made without the code under test. The median rule's
relative scatter from n blocks is 1.1664 / sqrt(n); "k scatters" below means k
times that.
"""

import io
import json
import math
from functools import cache

import numpy as np
import pytest
from PIL import Image

import noise_analyzer.compare as compare_module
from noise_analyzer import analyze, build_report, from_array, load_image, write_report
from noise_analyzer.banding import banding_block
from noise_analyzer.blockgrid import grid_block
from noise_analyzer.brightness import noise_curve_block
from noise_analyzer.cli import main
from noise_analyzer.compare import compare, compare_with_curve, comparison_block
from noise_analyzer.localmap import local_noise_block
from noise_analyzer.measure import compute_bands, noise_level
from noise_analyzer.patches import patches_block
from noise_analyzer.periodic import periodic_block
from noise_analyzer.report import analyze_all
from noise_analyzer.ringing import ringing_block
from noise_analyzer.stray import stray_block

LUMA_GAIN = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)  # 0.7496
SCATTER = 1.1664  # derived on the page; not read from the code under test
ROUNDING = 1 / 12  # variance added by rounding to whole levels


@cache
def _components(seed, n, fmin, fmax, power, only_x):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = np.sqrt(rng.uniform(fmin**2, fmax**2, n))
    fx, fy = radius * np.cos(angle), radius * np.sin(angle)
    if only_x:
        fx, fy = np.abs(fx) + 0.02, np.zeros(n)
    amp = radius**-power
    amp = amp / math.sqrt(float((amp**2).sum()) / 2)  # unit variance
    return fx, fy, amp, rng.uniform(0, 2 * np.pi, n)


def scene(shape, seed=0, *, fmax=0.45, power=0.5, fmin=0.01, n=100, only_x=False, shift=(0, 0)):
    """Brightness in (0.15, 0.85): a sum of sinusoids of unit variance, soft-limited.

    The picture is the analytic function at (column - shift_x, row - shift_y),
    so y(p) = x(p - shift) holds exactly for any real shift.
    """
    fx, fy, amp, phase = _components(seed, n, fmin, fmax, power, only_x)
    rows = np.arange(shape[0])[:, None, None] - shift[1]
    cols = np.arange(shape[1])[None, :, None] - shift[0]
    total = (amp * np.cos(2 * np.pi * (fx * cols + fy * rows) + phase)).sum(axis=2)
    return 0.5 + 0.35 * np.tanh(0.12 * total / 0.35)


def noisy(values, sigma_levels, seed):
    return values + sigma_levels / 255 * np.random.default_rng(seed).standard_normal(values.shape)


def as_8bit(values):
    return np.clip(np.rint(values * 255), 1, 254).astype(np.uint8)


def read(y, x, **kw):
    kw.setdefault("transfer", "srgb")
    results = compare(from_array(y, **kw), from_array(x, **kw))
    return {r.name: r for r in results}


def failed(result):
    return {c.name for c in result.checks if not c.passed}


def spreads(shape, k):
    return k * SCATTER / math.sqrt((shape[0] // 2) * (shape[1] // 2))


def assert_within(actual, expected, rel):
    assert actual is not None
    off = abs(actual - expected) / abs(expected)
    assert off <= rel, f"got {actual:.5g}, want {expected:.5g} within {rel:.2%}, off by {off:.2%}"


SHAPE = (128, 128)


# ---------- the difference ----------


def test_identical_pictures_differ_by_nothing_and_every_check_passes():
    x = scene(SHAPE)
    r = read(x, x)
    assert r["difference_mean"].value == 0 and r["difference_rms"].value == 0
    assert r["difference_rms"].details["psnr_db"] is None
    assert r["gain"].value == pytest.approx(1, abs=1e-9)
    assert r["offset"].value == pytest.approx(0, abs=1e-9)
    # A shift that is exactly 0 gives phases of exactly 0, so the plane fit is exact.
    assert r["shift_x"].value == pytest.approx(0, abs=1e-9)
    assert r["shift_y"].value == pytest.approx(0, abs=1e-9)
    assert r["added_noise"].value == 0
    # The curve of identical pictures never falls through one half: no reading, and it says why.
    assert r["detail_kept_half"].value is None
    assert "stays at or above one half" in r["detail_kept_half"].details["reason"]
    assert r["unrelated_noise"].value == pytest.approx(0, abs=1e-9)
    # The scene has no straight strong edge, so the ripples have nothing to be read from.
    for name, result in r.items():
        if name not in ("detail_kept_half", "ringing_added"):
            assert result.checks_passed, (name, failed(result))
    assert failed(r["ringing_added"]) == {"enough_straight_edges"}


def test_a_planted_offset_gain_and_both_come_back():
    x = scene(SHAPE, seed=1)
    mean_x = float(x.mean())
    for gain, offset in ((1.0, 0.05), (0.8, 0.0), (1.1, -0.03)):
        r = read(gain * x + offset, x)
        # d = (gain - 1) x + offset, so its mean is (gain - 1) mean(x) + offset. The
        # tolerance is float32 storage of the brightness, 6e-8 relative.
        want = (gain - 1) * mean_x + offset
        assert r["difference_mean"].value == pytest.approx(want, abs=1e-6)
        assert r["gain"].value == pytest.approx(gain, abs=1e-5)
        assert r["offset"].value == pytest.approx(offset, abs=1e-5)
        # Nothing but the line is between the pictures, so nothing is left over.
        assert r["added_noise"].value == pytest.approx(0, abs=1e-6)


def test_the_gain_and_offset_scatter_follow_the_scatter_over_noise_seeds():
    # Planted: gain 0.9, offset 0.04, noise 4 levels, 40 noise seeds on one scene. The
    # standard deviation of the readings is the scatter the stated spread must describe;
    # that of 40 values is itself known to about 11%, so 30% either way is about 2.7 of
    # those.
    x = scene(SHAPE, seed=2)
    gains, offsets, gain_spreads, offset_spreads = [], [], [], []
    for seed in range(40):
        r = read(noisy(0.9 * x + 0.04, 4, seed), x)
        assert not failed(r["gain"]) and not failed(r["offset"])
        gains.append(r["gain"].value)
        offsets.append(r["offset"].value)
        gain_spreads.append(r["gain"].spread)
        offset_spreads.append(r["offset"].spread)
    gain_ratio = np.std(gains, ddof=1) / np.mean(gain_spreads)
    offset_ratio = np.std(offsets, ddof=1) / np.mean(offset_spreads)
    assert 0.7 <= gain_ratio <= 1.3, gain_ratio
    assert 0.7 <= offset_ratio <= 1.3, offset_ratio
    assert abs(np.mean(gains) - 0.9) <= 3 * np.mean(gain_spreads) / math.sqrt(40)
    assert abs(np.mean(offsets) - 0.04) <= 3 * np.mean(offset_spreads) / math.sqrt(40)


def test_the_noise_left_over_is_taken_from_y_minus_gain_times_x():
    x = scene(SHAPE, seed=2)
    r = read(noisy(0.9 * x + 0.04, 4, 5), x)
    assert_within(r["added_noise"].value, 4 / 255, spreads(SHAPE, 3))
    assert r["added_noise"].details["remainder"] == "y minus gain times x"


def test_the_difference_scatter_follows_the_independent_pixel_formulas():
    # d is pure Gaussian noise of sigma 5 levels: the mean scatters by sigma / sqrt(n) and
    # the root mean square by sigma / sqrt(2 n) (variance of a mean square is 2 sigma^4 / n).
    x = scene((256, 256), seed=3)
    sigma = 5 / 255
    r = read(noisy(x, 5, 6), x)
    n = x.size
    assert r["difference_mean"].spread == pytest.approx(sigma / math.sqrt(n), rel=0.05)
    assert r["difference_rms"].spread == pytest.approx(sigma / math.sqrt(2 * n), rel=0.05)
    assert abs(r["difference_mean"].value) <= 3 * sigma / math.sqrt(n)
    assert abs(r["difference_rms"].value - sigma) <= 3 * sigma / math.sqrt(2 * n)
    assert r["difference_rms"].details["psnr_db"] == pytest.approx(-20 * math.log10(sigma), abs=0.1)


# ---------- the noise left over ----------


def one_picture_reading(y):
    image = from_array(y, transfer="srgb")
    return noise_level(compute_bands(image), image).value


@pytest.mark.parametrize("sigma", [1, 5, 10])
@pytest.mark.parametrize("kind", ["float", "8bit", "colour"])
def test_planted_noise_comes_back_on_a_strongly_textured_scene(kind, sigma):
    shape = (256, 256)
    if kind == "colour":
        x = np.stack([scene(shape, seed=10 + c, power=0.0) for c in range(3)], axis=2)
    else:
        x = scene(shape, seed=10, power=0.0)
    y = noisy(x, sigma, seed=sigma)
    # Rounding y to whole levels adds 1/12 of a squared level. Brightness of independent
    # colour channels mixes them with squared weights summing to 0.7496^2.
    want = sigma / 255
    if kind != "float":
        y = as_8bit(y)
        want = math.sqrt(sigma**2 + ROUNDING) / 255
    if kind == "colour":
        want *= LUMA_GAIN
    r = read(y, x)
    # Three scatters of the median rule from the 128 x 128 blocks of the remainder.
    assert_within(r["added_noise"].value, want, spreads(shape, 3))
    assert r["added_noise"].checks_passed, failed(r["added_noise"])
    # The picture alone reads the scene's texture as noise, which is the reason for this slice.
    assert one_picture_reading(y) > 2 * want


@pytest.mark.parametrize("sigma", [3, 5])
def test_two_8bit_files_keep_the_remainder_on_the_grid_of_whole_levels(sigma):
    shape = (256, 256)
    x = as_8bit(scene(shape, seed=11, power=0.0))
    # The noise is rounded, so d is whole numbers and its variance is sigma^2 + 1/12.
    y = np.clip(x.astype(float) + np.rint(noisy(np.zeros(shape), sigma, 4) * 255), 1, 254)
    r = read(y.astype(np.uint8), x)
    assert r["added_noise"].details["rounding_floor"] == pytest.approx(1 / 255 / math.sqrt(12))
    assert_within(r["added_noise"].value, math.sqrt(sigma**2 + ROUNDING) / 255, spreads(shape, 3))
    assert r["added_noise"].checks_passed, failed(r["added_noise"])


# ---------- the shift ----------

SHIFTS = [
    (3, 0),
    (-5, 0),
    (0, 2),
    (0, -4),
    (0.5, 0),
    (-0.3, 0),
    (0, 0.25),
    (0, -0.5),
    (0.37, -0.62),
    (7.3, -2.6),
    (-6.5, 4.4),
]


@pytest.mark.parametrize("shift", SHIFTS)
def test_planted_shifts_come_back_to_two_hundredths_of_a_pixel_without_noise(shift):
    # Positive shift_x means y's content sits to the right, positive shift_y lower.
    x = scene(SHAPE, seed=20)
    r = read(scene(SHAPE, seed=20, shift=shift), x)
    # 0.02 pixel is the aim of the slice; the measured error is under 0.002.
    assert r["shift_x"].value == pytest.approx(shift[0], abs=0.02)
    assert r["shift_y"].value == pytest.approx(shift[1], abs=0.02)
    for name in ("shift_x", "shift_y"):
        assert not {"has_structure", "whole_pixel_step_found", "enough_pixels"} & failed(r[name])


@pytest.mark.parametrize("shift", SHIFTS)
def test_planted_shifts_come_back_within_three_spreads_with_noise(shift):
    x = scene(SHAPE, seed=21)
    y = noisy(scene(SHAPE, seed=21, shift=shift), 5, seed=7)
    r = read(y, x)
    for axis, name in enumerate(("shift_x", "shift_y")):
        result = r[name]
        # The stated spread is checked against the seed-to-seed scatter in
        # scratch/run/spread_check.py (200 seeds); here the reading must lie within three of it.
        assert abs(result.value - shift[axis]) <= 3 * result.spread, (name, result.value)
        assert result.spread < 0.05
        assert result.checks_passed, failed(result)


def test_a_whole_pixel_shift_is_found_through_heavy_noise():
    x = scene((256, 256), seed=22)
    y = noisy(scene((256, 256), seed=22, shift=(9, -6)), 20, seed=3)
    r = read(y, x)
    assert abs(r["shift_x"].value - 9) <= 3 * r["shift_x"].spread
    assert abs(r["shift_y"].value + 6) <= 3 * r["shift_y"].spread


def test_stripes_in_one_direction_have_no_shift_across_them():
    # Detail varies along x only. A shift along y moves nothing, so it cannot be measured.
    x = scene(SHAPE, seed=23, only_x=True, fmax=0.2)
    for sigma in (0, 5):
        y = noisy(scene(SHAPE, seed=23, only_x=True, fmax=0.2, shift=(1.3, 0.7)), sigma, seed=2)
        r = read(y, x)
        assert r["shift_y"].value is None and r["shift_y"].spread is None
        assert "has_structure" in failed(r["shift_y"])
        assert abs(r["shift_x"].value - 1.3) <= max(3 * r["shift_x"].spread, 0.02)
        assert "has_structure" not in failed(r["shift_x"])
        # A shift that is not known along y is not taken as zero in the gain's check, but
        # these stripes have no detail along y, so nothing there can bias anything.
        assert r["gain"].value is not None


def test_noisy_stripes_do_not_invent_a_shift_across_them():
    x = scene(SHAPE, seed=24, only_x=True, fmax=0.2)
    y = noisy(scene(SHAPE, seed=24, only_x=True, fmax=0.2), 15, seed=9)
    assert read(y, x)["shift_y"].value is None


# 0.123456 is not exact in binary, so removing its mean leaves rounding noise, not zeros.
@pytest.mark.parametrize("level", [0.4, 0.123456])
def test_a_flat_reference_has_no_shift_and_no_gain_but_still_gives_the_noise(level):
    # Under 160 pixels a side the whiteness check cannot vouch for white noise (step 1).
    big = (256, 256)
    flat = np.full(big, level)
    r = read(noisy(flat, 4, seed=1), flat)
    for name in ("shift_x", "shift_y"):
        assert r[name].value is None and "has_structure" in failed(r[name])
    assert r["gain"].value is None and r["offset"].value is None
    # A flat reference has no texture to leak, so no shift can bias anything. The
    # contrast fails, and with no bins the bin count fails too.
    assert failed(r["gain"]) == {"reference_has_contrast", "enough_bins"}
    assert failed(r["offset"]) == failed(r["gain"])
    assert_within(r["added_noise"].value, 4 / 255, spreads(big, 3))
    assert r["added_noise"].checks_passed, failed(r["added_noise"])
    assert r["difference_mean"].value == pytest.approx(0, abs=3 * 4 / 255 / 256)


def test_a_reference_with_almost_no_contrast_has_no_gain():
    # Detail between 0.03 and 0.3 cycles per pixel at 0.15 of the amplitude, against
    # noise of 5 levels: the shift is still found, but the coarse end holds so little
    # that the gain's scatter is over the limit of 0.1 (about 0.14 here).
    base = scene(SHAPE, seed=3, fmin=0.03, fmax=0.3, power=0.0)
    x = 0.5 + 0.15 * (base - 0.5)
    r = read(noisy(x, 5, seed=2), x)
    assert r["shift_x"].value is not None
    assert r["gain"].value is None and r["offset"].value is None
    assert "reference_has_contrast" in failed(r["gain"])


def test_a_reference_with_no_shift_to_read_and_no_detail_has_no_gain():
    # White noise has no structure to align on and nothing at the coarse end.
    x = 0.5 + 1e-4 * np.random.default_rng(1).standard_normal(SHAPE)
    r = read(noisy(x, 5, seed=2), x)
    assert r["gain"].value is None and r["offset"].value is None
    assert {"enough_bins", "shift_known"} <= failed(r["gain"])


# ---------- what the shift does to the other readings ----------


@pytest.mark.parametrize("shift", [(0, 0), (0.5, -0.3), (-2.4, 1.5)])
def test_a_shift_does_not_bias_the_gain_because_the_phase_is_taken_out(shift):
    # A pixel regression of y on x reads the lag autocorrelation (0.94 or less here);
    # the cross-spectrum with the measured shift removed reads the planted 1.
    x = scene(SHAPE, seed=30, power=0.0)
    y = scene(SHAPE, seed=30, power=0.0, shift=shift)
    r = read(y, x)
    assert not failed(r["gain"]) and not failed(r["offset"])
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread + 1e-4
    assert abs(r["offset"].value) <= 3 * r["offset"].spread + 1e-4
    assert "aligned" not in {c.name for c in r["gain"].checks}


@pytest.mark.parametrize("shift", [(0.5, -0.3), (-2.4, 1.5), (0.25, 0.5)])
def test_the_fraction_of_a_pixel_is_taken_out_before_the_gain_is_read(shift):
    # Planted 1 with nothing noisy. Leaving the shift's phase in moves the gain by about 1%
    # on this scene, reading the reference through the unmoved window by 0.3% at 128 pixels
    # (measured at 1e-4 and under with the window moved), so 0.1% tells both apart.
    x = scene(SHAPE, seed=31, fmax=0.2)
    r = read(scene(SHAPE, seed=31, fmax=0.2, shift=shift), x)
    assert not failed(r["gain"])
    assert abs(r["gain"].value - 1) <= 1e-3, r["gain"].value
    assert abs(r["offset"].value) <= 1e-3


# ---------- lost detail is not lost contrast ----------


def smooth_field(shape, blur, seed):
    """Gaussian noise blurred by exp(-2 (pi blur f)^2) in the spectrum, unit sd times 0.12."""
    h, w = shape
    spectrum = np.fft.fft2(np.random.default_rng(seed).standard_normal(shape))
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    spectrum *= np.exp(-2 * (np.pi * blur) ** 2 * (fx**2 + fy**2))
    spectrum[0, 0] = 0
    s = np.fft.ifft2(spectrum).real
    return 0.5 + 0.12 * s / s.std()


def blurred(values, sigma):
    """Values through a Gaussian of sd `sigma` pixels: T = exp(-2 (pi sigma f)^2), exact."""
    h, w = values.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    gain = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(values) * gain).real


def moved(values, dx, dy):
    """Values moved by (dx, dy) pixels, exact for a periodic picture: y(p) = x(p - shift)."""
    h, w = values.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    return np.fft.ifft2(np.fft.fft2(values) * np.exp(-2j * np.pi * (fx * dx + fy * dy))).real


def down_and_up(values, extra=0.0):
    """A 2x box down and a bilinear 2x up, the second `extra` of an output pixel off."""
    lo = values.reshape(values.shape[0] // 2, 2, values.shape[1] // 2, 2).mean((1, 3))

    def up(a, axis):
        m = a.shape[axis]
        at = (np.arange(2 * m) + 0.5 - extra) / 2 - 0.5
        i = np.floor(at).astype(int)
        frac = at - i
        frac = frac[:, None] if axis == 0 else frac[None]
        low = np.take(a, i.clip(0, m - 1), axis)
        return low * (1 - frac) + np.take(a, (i + 1).clip(0, m - 1), axis) * frac

    return up(up(lo, 0), 1)


@pytest.mark.parametrize("extra", [0.0, 0.5])
@pytest.mark.parametrize("blur", [1, 3])
def test_a_picture_that_lost_its_fine_detail_does_not_read_as_lost_contrast(blur, extra):
    # The pixel regression of y on x reads 0.66 for blur 1 here, and every check passed.
    # At the coarse end the transfer is 1, and the fine detail shows only in c.
    x = smooth_field((512, 512), blur, 3)
    r = read(as_8bit(down_and_up(x, extra)), as_8bit(x), transfer=None)
    assert not failed(r["gain"]) and not failed(r["offset"])
    assert abs(r["gain"].value - 1) <= 0.005, r["gain"].value
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread
    assert abs(r["offset"].value) <= 3 * r["offset"].spread + 0.5 / 255
    assert r["gain"].details["curvature_c"] < 0
    if extra:
        assert r["shift_x"].value == pytest.approx(extra, abs=0.02)


@pytest.mark.parametrize("blur", [1, 3])
def test_a_gain_of_a_tenth_less_on_top_of_a_loss_of_detail_reads_the_gain(blur):
    x = smooth_field((512, 512), blur, 3)
    r = read(0.9 * down_and_up(x), x)
    assert not failed(r["gain"])
    assert abs(r["gain"].value - 0.9) <= 0.005 * 0.9, r["gain"].value
    assert abs(r["gain"].value - 0.9) <= 3 * r["gain"].spread


@pytest.mark.parametrize("sigma", [0.5, 0.7, 1.0])
def test_a_planted_blur_reads_gain_1_and_the_curvature_it_has(sigma):
    # T(f) = exp(-2 (pi sigma f)^2) = 1 - 2 pi^2 sigma^2 f^2 + ..., so c is -2 pi^2 sigma^2
    # to first order. The band reaches 0.1 cycles per pixel, where the next term is 5 to 10%
    # of the first for these blurs, so c is read within 15%.
    x = smooth_field((256, 256), 1, 3)
    r = read(blurred(x, sigma), x)
    assert not failed(r["gain"])
    assert abs(r["gain"].value - 1) <= max(3 * r["gain"].spread, 1e-3)
    c = r["gain"].details["curvature_c"]
    assert c == pytest.approx(-2 * math.pi**2 * sigma**2, rel=0.15)
    assert "negative means fine detail is weaker" in r["gain"].details["curvature_note"]
    assert r["gain"].details["model_error"] <= r["gain"].spread


def test_a_planted_gain_with_noise_reads_the_gain_and_the_offset_next_to_it():
    x = smooth_field((256, 256), 2, 4)
    r = read(noisy(0.9 * x + 0.03, 5, 8), x)
    assert not failed(r["gain"]) and not failed(r["offset"])
    assert abs(r["gain"].value - 0.9) <= 3 * r["gain"].spread
    assert abs(r["offset"].value - 0.03) <= 3 * r["offset"].spread
    assert_within(r["added_noise"].value, 5 / 255, spreads((256, 256), 3))


def test_a_picture_with_too_few_low_frequency_bins_has_no_gain():
    # 40 pixels a side leave 24 bins below 0.1 cycles per pixel, 5.8 independent ones
    # (24 - 2 over the window's 3.78), under the 8 wanted. 48 pixels leave 8.5.
    for side, read_it in ((40, False), (48, True)):
        x = scene((side, side), seed=3)
        r = read(noisy(x, 1, 2), x)
        assert (r["gain"].value is not None) is read_it, side
        assert ("enough_bins" in failed(r["gain"])) is (not read_it), side
        assert ("enough_bins" in failed(r["offset"])) is (not read_it), side


# ---------- a shift read a pixel off is moved and fitted again ----------


@pytest.mark.parametrize(
    "setup",
    [
        ("8bit", 1, 2, (0, 0)),
        ("float", 15, 3, (0, 0)),
        ("8bit", 1, 4, (0, 0)),
        ("float", 5, 5, (3, -2)),
    ],
)
def test_a_smooth_scene_with_no_shift_or_a_planted_one_raises_no_false_shift_warning(setup):
    kind, level, seed, shift = setup
    x = smooth_field((512, 512), 8, seed)
    y = moved(x, *shift)
    y = noisy(y, level, 100 + seed)
    r = read(as_8bit(y), as_8bit(x), transfer=None) if kind == "8bit" else read(y, x)
    for name, planted in (("shift_x", shift[0]), ("shift_y", shift[1])):
        assert not failed(r[name]), (name, failed(r[name]))
        assert abs(r[name].value - planted) <= max(4 * r[name].spread, 0.01)


@pytest.mark.parametrize("blur", [2, 24])
@pytest.mark.parametrize("shift", [(0.5, 0.5), (-0.4, 0.25), (3.45, -2.3)])
def test_the_window_does_not_pull_a_fraction_of_a_pixel_towards_zero(blur, shift):
    # The fade to the borders sits still while the scene moves. Seen through one window on
    # both pictures, a planted 0.5 read 0.464 at blur 24. Nothing else is in the pair, so
    # what is left must be far under the 0.02 pixel the readings aim for.
    x = smooth_field((512, 512), blur, 1)
    r = read(moved(x, *shift), x)
    assert r["shift_x"].value == pytest.approx(shift[0], abs=0.002)
    assert r["shift_y"].value == pytest.approx(shift[1], abs=0.002)


def test_the_scene_texture_a_shift_leaves_behind_is_predicted_and_flagged():
    x = scene(SHAPE, seed=31, power=0.0)
    y = scene(SHAPE, seed=31, power=0.0, shift=(0.4, 0.0))
    r = read(y, x)
    # The remainder is d = y - x; its HH has this spread whatever the noise is.
    diff = y - x
    hh = (diff[0::2, 0::2] - diff[0::2, 1::2] - diff[1::2, 0::2] + diff[1::2, 1::2]) / 2
    actual = float(np.sqrt(np.mean(hh**2)))
    check = next(c for c in r["added_noise"].checks if c.name == "texture_cancels")
    assert not check.passed
    assert check.value == pytest.approx(actual, rel=0.15)
    # With no shift, nothing is left and the check passes.
    r0 = read(noisy(x, 5, seed=1), x)
    assert next(c for c in r0["added_noise"].checks if c.name == "texture_cancels").passed


# ---------- pixels that are not usable ----------


@pytest.mark.parametrize("pinned", ["test", "reference"])
def test_pixels_at_a_limit_stay_in_the_difference_and_the_fits_and_out_of_the_noise(pinned):
    x = scene(SHAPE, seed=3)  # a scene with a fair share of power below 0.1 cycles per pixel
    y = noisy(x, 3, seed=3)
    # 6 of 128 rows, 4.7%, are pinned at full scale in one picture and read 0.7 in the other.
    if pinned == "test":
        y[:6] = 1.0
    else:
        x = x.copy()
        x[:6] = 1.0
        y[:6] = 0.7
    r = read(y, x)
    assert r["difference_mean"].value == pytest.approx(float((y - x).mean()), abs=1e-6)
    assert r["difference_mean"].details["pixels"] == x.size
    # The spectra keep the pinned rows, whose content is the scene clipped; the noise
    # reading leaves them out, the 122 free rows being the picture it reads.
    sigma = 3 / 255
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread
    assert r["gain"].spread < 0.01
    assert abs(r["offset"].value) <= 3 * r["offset"].spread
    assert_within(r["added_noise"].value, sigma, spreads((122, 128), 3))
    assert "few_pixels_left_out" not in failed(r["gain"])
    assert "limits_match" in failed(r["gain"])  # 4.7% of the pixels at a limit in one picture


def test_pinned_pixels_in_one_picture_only_fail_the_limits_check_for_gain_and_offset():
    x = scene(SHAPE, seed=41)
    y = noisy(x, 3, seed=3)
    y[:20] = 1.0  # 15.6% of the rows
    r = read(y, x)
    for name in ("gain", "offset"):
        assert "limits_match" in failed(r[name])
        assert next(c for c in r[name].checks if c.name == "limits_match").value > 0.15
    assert not r["added_noise"].checks_passed


def test_too_many_missing_pixels_fail_the_check_that_names_them():
    x = np.dstack([scene(SHAPE, seed=41)] * 3)
    alpha = np.ones(SHAPE)
    alpha[:20] = 0  # 15.6% of the rows have no value
    rgba = lambda a: np.dstack([a, alpha])  # noqa: E731
    r = read(rgba(noisy(x, 3, seed=3)), rgba(x))
    for name in ("gain", "offset", "shift_x"):
        assert "few_pixels_left_out" in failed(r[name])


def test_transparent_pixels_are_left_out_of_every_reading():
    x = np.dstack([scene(SHAPE, seed=42)] * 3)
    y = x + 0.03
    alpha = np.ones(SHAPE)
    alpha[:16, :16] = 0
    y[:16, :16] = 0.99  # what a hidden pixel may hold means nothing
    rgba = lambda a: np.dstack([a, alpha])  # noqa: E731
    r = read(rgba(y), rgba(x))
    assert r["difference_mean"].value == pytest.approx(0.03, abs=1e-6)
    assert r["difference_mean"].details["pixels"] == x.shape[0] * x.shape[1] - 256
    assert r["offset"].value == pytest.approx(0.03, abs=1e-5)
    assert r["shift_x"].value == pytest.approx(0, abs=0.01)
    # The reference's own hidden pixels leave the readings too.
    alpha_x = alpha.copy()
    alpha_x[-16:, -16:] = 0
    mixed = compare(
        from_array(rgba(y), transfer="srgb"), from_array(np.dstack([x, alpha_x]), transfer="srgb")
    )
    assert mixed[0].details["pixels"] == x.shape[0] * x.shape[1] - 512


# ---------- pictures that cannot be compared ----------


def test_pictures_of_different_size_are_refused_with_both_sizes():
    a = from_array(scene((64, 64)), transfer="srgb")
    b = from_array(scene((64, 48)), transfer="srgb")
    with pytest.raises(ValueError, match=r"reference is 48 x 64 but the test picture is 64 x 64"):
        compare(a, b)
    with pytest.raises(ValueError, match="same size"):
        compare(b, a)


def test_pictures_with_different_transfer_are_refused():
    x = scene((64, 64))
    with pytest.raises(ValueError, match="test picture is srgb and the reference is linear"):
        compare(from_array(x, transfer="srgb"), from_array(x, transfer="linear"))
    with pytest.raises(ValueError, match="--transfer"):
        compare(from_array(x, transfer="linear"), from_array(x, transfer="srgb"))


@pytest.mark.parametrize("size", [1, 2, 4, 15, 20, 33])
def test_very_small_pictures_give_what_they_can_and_say_what_they_cannot(size):
    shape = (size, size)
    x = scene(shape, seed=50)
    y = noisy(x + 0.02, 3, seed=size)
    results = compare(from_array(y, transfer="srgb"), from_array(x, transfer="srgb"))
    r = {res.name: res for res in results}
    json.dumps([res.to_dict() for res in results], allow_nan=False)
    assert r["difference_mean"].value is not None
    if size < 16:
        assert r["shift_x"].value is None and "enough_pixels" in failed(r["shift_x"])
    if size * size < 64:
        assert "enough_pixels" in failed(r["gain"]) and "enough_pixels" in failed(
            r["difference_rms"]
        )
    # A picture this small has too few blocks for a noise level that can be trusted.
    assert not r["added_noise"].checks_passed


# ---------- the command ----------


def test_the_report_of_identical_pictures_is_valid_json(tmp_path):
    x = scene(SHAPE)
    image = from_array(x, transfer="srgb")
    results, curve = compare_with_curve(image, image)
    block = comparison_block(image, results, curve)
    write_report(tmp_path / "r.json", build_report(image, analyze(image), block))
    loaded = json.loads((tmp_path / "r.json").read_text())
    names = [r["name"] for r in loaded["comparison"]["results"]]
    assert names == [
        "difference_mean",
        "difference_rms",
        "shift_x",
        "shift_y",
        "gain",
        "offset",
        "added_noise",
        "detail_kept_half",
        "unrelated_noise",
        "stray_pixels_added",
        "stray_pixels_not_in_reference",
        "periodic_peaks_added",
        "banding_added",
        "ringing_added",
        "difference_brightness",
        "difference_detail",
        "difference_unrelated",
    ]
    assert isinstance(loaded["comparison"]["detail_curve"], list)
    assert loaded["comparison"]["detail_curve"]
    assert loaded["comparison"]["results"][1]["details"]["psnr_db"] is None


def write_pair(tmp_path, shift=(0, 0), sigma=5, size=(128, 128)):
    x = scene(size, seed=60)
    y = noisy(scene(size, seed=60, shift=shift), sigma, seed=8)
    Image.fromarray(as_8bit(x)).save(tmp_path / "ref.png")
    Image.fromarray(as_8bit(y)).save(tmp_path / "test.png")
    return tmp_path / "test.png", tmp_path / "ref.png"


def test_the_command_prints_the_picture_report_and_then_the_comparison(tmp_path, capsys):
    test, ref = write_pair(tmp_path, shift=(0.3, 0.0))
    assert main([str(test), "--reference", str(ref), "--out", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].startswith(str(test)) and "noise_level" in lines[1]
    assert lines.index(next(line for line in lines if line.startswith("compared with"))) > 3
    for name in (
        "difference_mean",
        "difference_rms",
        "shift_x",
        "shift_y",
        "gain",
        "offset",
        "added_noise",
    ):
        assert any(line.startswith(f"  {name}:") for line in lines), name
    report = json.loads((tmp_path / "r.json").read_text())
    assert [r["name"] for r in report["results"]] == [
        "noise_level",
        "noise_level_second_opinion",
        "clipped_fraction",
        "whiteness_ratio",
        "noise_unevenness",
        "noise_gain",
        "read_noise",
        "stray_pixels",
        "periodic_peaks",
        "block_grid",
        "banding",
        "ringing",
    ]
    block = report["comparison"]
    assert block["reference"]["width"] == 128 and block["reference"]["source"] == str(ref)
    shift_x = next(r for r in block["results"] if r["name"] == "shift_x")
    assert abs(shift_x["value"] - 0.3) <= 3 * shift_x["spread"]


def test_without_a_reference_the_command_and_the_report_are_unchanged(tmp_path, capsys):
    test, _ = write_pair(tmp_path)
    assert main([str(test), "--out", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "compared with" not in out and "difference" not in out
    image = load_image(test)
    results, local, curve, strays, waves, grid, eigen, bands, edges = analyze_all(image)
    assert json.loads((tmp_path / "r.json").read_text()) == json.loads(
        json.dumps(
            build_report(
                image,
                results,
                None,
                local_noise_block(local, image),
                noise_curve_block(curve, image),
                stray_block(strays, image),
                periodic_block(waves, image),
                grid_block(grid, image),
                patches_block(eigen, results[0], results[1], image),
                banding_block(bands),
                ringing_block(edges),
            )
        )
    )
    assert "comparison" not in json.loads((tmp_path / "r.json").read_text())


def test_the_command_refuses_a_reference_that_does_not_match(tmp_path, capsys):
    test, ref = write_pair(tmp_path)
    other = tmp_path / "small.png"
    Image.fromarray(as_8bit(scene((64, 64)))).save(other)
    for bad, text in ((tmp_path / "missing.png", "--reference"), (other, "same size")):
        with pytest.raises(SystemExit) as exc:
            main([str(test), "--reference", str(bad)])
        assert exc.value.code == 2
        assert text in capsys.readouterr().err
    np.save(tmp_path / "lin.npy", scene((128, 128)).astype(np.float32))
    with pytest.raises(SystemExit):
        main([str(test), "--reference", str(tmp_path / "lin.npy")])
    assert "--transfer" in capsys.readouterr().err
    assert main([str(test), "--reference", str(tmp_path / "lin.npy"), "--transfer", "srgb"]) == 0


def test_the_command_will_not_write_the_report_over_the_reference(tmp_path, capsys):
    test, ref = write_pair(tmp_path)
    before = ref.read_bytes()
    with pytest.raises(SystemExit):
        main([str(test), "--reference", str(ref), "--out", str(ref)])
    assert "reference" in capsys.readouterr().err
    assert ref.read_bytes() == before


def test_the_help_says_the_options_apply_to_both_files(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert text.count("applies to both files") == 2


# ---------- limits of the shift and of the remainder ----------


def test_bilinear_resampling_is_read_to_two_hundredths_of_a_pixel():
    # y = 0.7 x(p) + 0.3 x(p - 1) moves the content by 0.3 pixel at low frequency. The phase of
    # this kernel bends away from a plane at high frequency, which is why the plane is fitted
    # below 0.25 cycles per pixel. Measured error: 0.018 at that band, 0.078 over the whole range.
    x = scene(SHAPE, seed=25, fmax=0.45)
    y = x.copy()
    y[:, 1:] = 0.7 * x[:, 1:] + 0.3 * x[:, :-1]
    r = read(y, x)
    assert r["shift_x"].value == pytest.approx(0.3, abs=0.02)
    assert r["shift_y"].value == pytest.approx(0, abs=0.02)


def test_a_shift_too_noisy_to_measure_is_unknown_and_the_gain_is_not_read_across_it():
    # Noise of 0.5 of full scale buries the shift. A textured scene shifted by 0.3 pixel
    # could be biased by an unknown amount at every bin but those along the stripes' axis,
    # and a picture with detail along both axes has none of those, so there is no gain.
    x = scene((256, 256), seed=26, power=0.0)
    y = x + 0.5 * np.random.default_rng(3).standard_normal(x.shape)
    r = read(y, x)
    assert r["shift_x"].value is None and "has_structure" in failed(r["shift_x"])
    assert r["gain"].value is None and r["offset"].value is None
    assert "shift_known" in failed(r["gain"])
    assert "texture_cancels" in failed(r["added_noise"])


def test_the_stated_shift_spread_matches_the_scatter_over_many_noise_draws():
    # Measured over 200 draws the ratio of scatter to stated spread is 0.85 to 1.12 for
    # this case (scratch/run/spread_check.py). With 80 draws the ratio itself scatters by
    # 1 / sqrt(2 * 80) = 8%, so 0.7 to 1.3 is about three of those around the measured value.
    shift = (0.37, -0.62)
    x = scene(SHAPE, seed=70)
    truth = scene(SHAPE, seed=70, shift=shift)
    found, stated = [[], []], [[], []]
    for draw in range(80):
        r = read(noisy(truth, 5, 1000 + draw), x)
        for axis, name in enumerate(("shift_x", "shift_y")):
            found[axis].append(r[name].value - shift[axis])
            stated[axis].append(r[name].spread)
    for axis in range(2):
        ratio = float(np.std(found[axis], ddof=1) / np.mean(stated[axis]))
        assert 0.7 <= ratio <= 1.3, (axis, ratio)


def test_a_whole_pixel_step_that_was_missed_is_flagged_when_the_refit_is_off(monkeypatch):
    import noise_analyzer.compare as module

    # With the whole pixel part taken as 0, a true shift of 1.4 is left to the plane fit, which
    # finds it but is asked for more than the 0.75 it may have left.
    monkeypatch.setattr(module, "_whole_pixel_parts", lambda *_: [(0, 0)])
    monkeypatch.setattr(module, "MAX_REFITS", 0)
    x = scene(SHAPE, seed=27, fmax=0.3)
    r = read(scene(SHAPE, seed=27, fmax=0.3, shift=(1.4, 0)), x)
    assert "whole_pixel_step_found" in failed(r["shift_x"])
    assert "whole_pixel_step_found" not in failed(read(x, x)["shift_x"])


def test_a_rest_that_never_settles_is_refitted_three_times_and_flagged(monkeypatch):
    import noise_analyzer.compare as module

    # A plane fit that always finds a rest of one pixel along x cannot be settled by moving
    # the whole pixel part; the loop stops after MAX_REFITS and the check keeps the warning.
    real = module._fit_plane

    def always_one_pixel(spectra, sigma):
        fit = real(spectra, sigma)
        shift, cov, misfit, bins, reach, moments = fit
        return np.array([1.0, 0.0]), cov, misfit, bins, reach, moments

    monkeypatch.setattr(module, "_fit_plane", always_one_pixel)
    monkeypatch.setattr(module, "_correlation", lambda *_: 1.0)
    x = scene(SHAPE, seed=27, fmax=0.3)
    r = read(x, x)
    assert r["shift_x"].details["refits"] == 3
    assert "whole_pixel_step_found" in failed(r["shift_x"])


def test_a_whole_pixel_step_that_was_missed_is_moved_and_fitted_again(monkeypatch):
    import noise_analyzer.compare as module

    monkeypatch.setattr(module, "_whole_pixel_parts", lambda *_: [(0, 0)])
    x = scene(SHAPE, seed=27, fmax=0.3)
    r = read(scene(SHAPE, seed=27, fmax=0.3, shift=(1.4, 0)), x)
    assert not failed(r["shift_x"]) and not failed(r["shift_y"])
    assert r["shift_x"].value == pytest.approx(1.4, abs=0.01)
    assert r["shift_x"].details["refits"] == 1
    assert r["shift_x"].details["whole_pixels_x"] == 1


def test_scene_content_that_differs_in_part_of_the_picture_bends_the_bell_curve():
    shape = (256, 256)
    x = scene(shape, seed=28, power=0.0)
    y = noisy(x, 5, seed=4)
    moved = scene(shape, seed=28, power=0.0, shift=(3, 2))
    y[:96, :96] = noisy(moved, 5, seed=5)[:96, :96]  # 14% of the picture moved by 3 pixels
    r = read(y, x)
    assert "one_bell_curve" in failed(r["added_noise"])


def test_every_reading_lists_what_its_checks_cannot_see_and_none_promises_anything():
    x = scene(SHAPE, seed=29)
    r = read(noisy(x, 5, 1), x)
    for name, result in r.items():
        assert result.blind_spots, name
        text = " ".join(result.blind_spots + tuple(c.note for c in result.checks)).lower()
        assert "reliable" not in text and "correct" not in text, name
    spots = " ".join(r["added_noise"].blind_spots)
    for phrase in ("rotation", "scaling", "local movement", "noise in the reference", "smoothing"):
        assert phrase in spots, phrase
    for name in ("shift_x", "gain", "offset"):
        assert "rotation" in " ".join(r[name].blind_spots)


def test_levels_wait_for_a_scale_that_fits_the_data():
    # Float data above 1 has no known full scale, so 8-bit levels are not given.
    x = 3 * scene(SHAPE, seed=30)
    r = read(x + 0.1, x)
    assert r["difference_mean"].details["in_8bit_levels"] is None
    ok = read(scene(SHAPE, seed=30) + 0.1, scene(SHAPE, seed=30))
    assert ok["difference_mean"].details["in_8bit_levels"] == pytest.approx(25.5, abs=0.01)


# ---------- the review of 2a: offset, limits, planarity, window factor ----------


def sloped(shape, seed, shift=(0, 0), slope=0.4):
    """A scene on a slope across the width, as render with a gradient background has."""
    h, w = shape
    cols = np.arange(w)[None, :] - shift[0]
    rows = np.arange(h)[:, None] - shift[1]
    return (
        0.1
        + 0.7 * scene(shape, seed=seed, shift=shift)
        + slope * (cols / w - 0.5)
        + 0.1 * (rows / h - 0.5)
    )


@pytest.mark.parametrize("shift", [(0, 0), (0.5, 0.5), (3, 0), (8, -2)])
def test_the_offset_follows_the_shift_on_a_sloped_scene(shift):
    # Planted offset 0. With the plain means of the pictures, a shift of 8 pixels on a slope of
    # 0.4 across 256 pixels reads an offset of 0.0125, 3 levels; with the windowed means of the
    # shared crop it reads 0 to within its scatter.
    shape = (256, 256)
    x = sloped(shape, 5)
    r = read(noisy(sloped(shape, 5, shift), 2, 7), x)
    assert not failed(r["offset"])
    assert abs(r["offset"].value) <= 3 * r["offset"].spread, (shift, r["offset"].value)
    assert r["offset"].spread < 0.5 / 255


def test_gain_and_offset_planted_together_under_a_shift_on_a_slope():
    shape = (256, 256)
    x = sloped(shape, 5)
    y = noisy(0.9 * sloped(shape, 5, (3, 0)) + 0.03, 2, 7)
    r = read(y, x)
    assert abs(r["gain"].value - 0.9) <= 3 * r["gain"].spread
    assert abs(r["offset"].value - 0.03) <= 3 * r["offset"].spread


def clipped_pair(shape, seed, share, shift):
    base = scene(shape, seed=seed)
    top = float(np.quantile(base, 1 - share))
    x = np.clip(base / top, 0, 1)
    y = np.clip(noisy(np.clip(scene(shape, seed=seed, shift=shift) / top, 0, 1), 1, 5), 0, 1)
    return y, x


@pytest.mark.parametrize("share", [0.01, 0.03, 0.08])
def test_pixels_at_a_limit_do_not_pull_a_fractional_shift_towards_zero(share):
    # Planted 0.5 with 1, 3 and 8% of the pixels clipped at full scale in both pictures. With
    # those pixels masked out the shift read 0.443 at 3.3%; kept, the scene clipped moves with
    # the scene and the reading stays at 0.5 to within 0.005.
    y, x = clipped_pair((256, 256), 7, share, (0.5, 0.5))
    r = read(y, x)
    assert float(np.mean(x >= 1)) == pytest.approx(share, abs=0.002)
    for name in ("shift_x", "shift_y"):
        assert not failed(r[name])
        assert abs(r[name].value - 0.5) <= 0.02, (name, r[name].value)


def test_missing_pixels_pull_a_fractional_shift_and_the_scatter_says_so():
    # 3% of the pixels scattered with no value, planted shift 0.5: the mask does not move
    # with the scene and pulls the reading towards 0 (measured 0.48 to 0.49). The scatter
    # carries an upper bound of 1.3 times the share times the fraction.
    shape = (256, 256)
    x, y = sloped(shape, 3), noisy(sloped(shape, 3, (0.5, 0.5)), 1, 5)
    alpha = np.ones(shape)
    alpha[np.random.default_rng(3).random(shape) < 0.03] = 0
    r = read(np.dstack([y] * 3 + [alpha]), np.dstack([x] * 3 + [alpha]))
    share = 1 - float(alpha.mean())
    for name in ("shift_x", "shift_y"):
        assert abs(r[name].value - 0.5) <= 3 * r[name].spread
        assert r[name].spread >= 1.3 * share * 0.5 * 0.9
    assert "mask" in " ".join(r["shift_x"].blind_spots)


def test_a_hole_in_the_reference_only_stays_out_of_the_crop_of_both_pictures():
    # The reference has no value in a block; the test picture does, with the scene there. The
    # crop to the shared part moves the two pictures by the whole pixel shift, and the mask of
    # both has to move with them or the block's content leaks into the means.
    shape = (256, 256)
    x = sloped(shape, 4)
    y = noisy(sloped(shape, 4, (12, 0)), 1, 6)
    x_with_garbage = x.copy()
    x_with_garbage[100:164, 100:164] = 0.99
    alpha = np.ones(shape)
    alpha[100:164, 100:164] = 0
    r = read(np.dstack([y] * 3 + [np.ones(shape)]), np.dstack([x_with_garbage] * 3 + [alpha]))
    assert abs(r["offset"].value) <= 3 * r["offset"].spread
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread


# The base scene's own detail is all fine, as in the 4x case of the passing set below.
PLANE_N = 264


def _resize(a, method):
    from PIL import Image

    image = Image.fromarray(a.astype(np.float32), "F")
    return np.asarray(image.resize((PLANE_N, PLANE_N), method), dtype=float)


def _box(a, k):
    return a.reshape(PLANE_N // k, k, PLANE_N // k, k).mean((1, 3))


def _median3(a):
    p = np.pad(a, 1, mode="reflect")
    stack = [
        p[1 + i : p.shape[0] - 1 + i, 1 + j : p.shape[1] - 1 + j]
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    ]
    return np.median(np.stack(stack), 0)


def _jpeg(a, quality):
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.dstack([as_8bit(a)] * 3)).save(out, "JPEG", quality=quality)
    return np.asarray(Image.open(out).convert("L")) / 255


def _affine(a, degrees, zoom):
    from PIL import Image

    angle, c = math.radians(degrees), PLANE_N / 2
    cs, sn = math.cos(angle) / zoom, math.sin(angle) / zoom
    coefficients = (cs, sn, c - cs * c - sn * c, -sn, cs, c + sn * c - cs * c)
    image = Image.fromarray(a.astype(np.float32), "F")
    return np.asarray(
        image.transform((PLANE_N, PLANE_N), Image.AFFINE, coefficients, Image.BILINEAR), dtype=float
    )


def _planarity_cases():
    from PIL import Image

    x = smooth_field((PLANE_N, PLANE_N), 1.5, 2)
    passing = {}
    for k in (2, 3, 4):
        for name, method in (
            ("bilinear", Image.BILINEAR),
            ("bicubic", Image.BICUBIC),
            ("lanczos", Image.LANCZOS),
        ):
            passing[f"{k}x {name}"] = _resize(_box(x, k), method)
    passing["median of noisy"] = _median3(noisy(x, 10, 4))
    passing["jpeg 50"] = _jpeg(x, 50)
    passing["jpeg 95"] = _jpeg(x, 95)
    passing["shift 0.5"] = moved(x, 0.5, 0.5)
    passing["noise 30 levels"] = noisy(x, 30, 3)
    passing["noise 75 levels"] = noisy(x, 75, 3)
    failing = {
        "rotation 0.3 degree": noisy(_affine(x, 0.3, 1), 1, 1),
        "rotation 1 degree": noisy(_affine(x, 1, 1), 1, 1),
        "zoom 1%": noisy(_affine(x, 0, 1.01), 1, 1),
        "rotation 0.3 degree, noise 10": noisy(_affine(x, 0.3, 1), 10, 1),
        "unrelated": noisy(smooth_field((PLANE_N, PLANE_N), 1.5, 12), 1, 1),
    }
    return x, passing, failing


PLANARITY = _planarity_cases() if False else None


@cache
def planarity_cases():
    return _planarity_cases()


PASSING_NAMES = [f"{k}x {m}" for k in (2, 3, 4) for m in ("bilinear", "bicubic", "lanczos")] + [
    "median of noisy",
    "jpeg 50",
    "jpeg 95",
    "shift 0.5",
    "noise 30 levels",
    "noise 75 levels",
]
FAILING_NAMES = [
    "rotation 0.3 degree",
    "rotation 1 degree",
    "zoom 1%",
    "rotation 0.3 degree, noise 10",
    "unrelated",
]
PLANE_CHECKS = {"plane_fits", "pictures_correlate"}


@pytest.mark.parametrize("name", PASSING_NAMES)
def test_pictures_that_follow_the_reference_pass_the_planarity_checks(name):
    x, passing, _ = planarity_cases()
    r = read(as_8bit(passing[name]), as_8bit(x))
    for reading in ("shift_x", "shift_y", "gain", "offset"):
        assert not failed(r[reading]) & PLANE_CHECKS, (name, reading, failed(r[reading]))
    details = r["shift_x"].details
    assert details["strain"] <= 0.003 and details["correlation"] >= 0.4
    if name == "shift 0.5":
        # With the shift taken out the two spectra agree to within the noise; left in, a
        # half pixel turns the phase by up to 45 degrees at the edge of the band.
        assert details["correlation"] >= 0.97


@pytest.mark.parametrize("name", FAILING_NAMES)
def test_rotation_zoom_and_unrelated_pictures_fail_the_planarity_checks_for_all_four(name):
    x, _, failing = planarity_cases()
    r = read(as_8bit(failing[name]), as_8bit(x))
    for reading in ("shift_x", "shift_y", "gain", "offset"):
        assert failed(r[reading]) & PLANE_CHECKS, (name, reading, failed(r[reading]))


def test_the_planarity_note_says_what_was_measured_and_not_a_cause():
    x, _, failing = planarity_cases()
    r = read(as_8bit(failing["rotation 1 degree"]), as_8bit(x))
    note = next(c for c in r["shift_x"].checks if c.name == "plane_fits").note
    assert "pixel per pixel" in note
    for cause in ("rotation", "scaling", "local movement", "bend"):
        assert cause not in note


def test_a_noise_free_upscale_is_not_failed_by_a_misfit_scaled_to_a_tiny_noise_level():
    # The old yardstick, residual over the noise level taken from the median of HH(y - x),
    # read 5000 here and failed an aligned 2x upscale. The strain does not use the noise level.
    x, passing, _ = planarity_cases()
    r = read(passing["2x bilinear"], x)
    assert "plane_fits" not in failed(r["shift_x"])


def test_unrelated_pictures_do_not_get_a_gain_that_passes_every_check():
    x, _, failing = planarity_cases()
    r = read(as_8bit(failing["unrelated"]), as_8bit(x))
    assert failed(r["gain"]) and failed(r["offset"])


def test_stripes_along_y_give_the_shift_along_y_from_the_fx_zero_bins():
    # Detail that varies along y only has all its power in bins with fx = 0.
    x = scene(SHAPE, seed=23, only_x=True, fmax=0.2).T
    y = noisy(scene(SHAPE, seed=23, only_x=True, fmax=0.2, shift=(1.3, 0.0)).T, 3, seed=2)
    r = read(y, x)
    assert abs(r["shift_y"].value - 1.3) <= max(3 * r["shift_y"].spread, 0.02)
    assert r["shift_x"].value is None


def test_the_gain_reads_each_bin_of_the_half_plane_once():
    x = scene(SHAPE, seed=2)
    r = read(noisy(x, 4, 5), x)
    fx = np.fft.rfftfreq(128)[None, :]
    fy = np.fft.fftfreq(128)[:, None]
    radius = np.hypot(fx, fy)
    wanted = int(np.count_nonzero((radius > 0) & (radius <= 0.1) & ((fx > 0) | (fy > 0))))
    assert r["gain"].details["bins"] == wanted


def test_a_grid_that_is_not_a_multiple_of_the_other_gives_no_common_step():
    x = scene(SHAPE, seed=2)
    eight = from_array(as_8bit(x), transfer="srgb")
    sixteen = from_array(np.rint(x * 65535).astype(np.uint16), transfer="srgb")
    thousand = from_array(np.rint(x * 1000).astype(np.uint16), transfer="srgb", white=1000)
    pair = compare_module.pair_images(eight, sixteen)
    assert compare_module._common_step(pair) == pytest.approx(1 / 65535)
    pair = compare_module.pair_images(eight, thousand)
    assert compare_module._common_step(pair) is None


def test_the_offset_scatter_has_a_term_for_the_noise_of_the_windowed_mean():
    # A picture of a few small spots on black: its mean is tiny, so the gain's scatter times
    # that mean is small and the windowed mean of the noise, sd * sqrt(sum w^2) / sum w, is
    # nearly half of the scatter squared. Without that term the stated scatter is 20% short.
    base = scene(SHAPE, seed=2)
    x = 0.4 * (base / base.max()) ** 40
    values, stated = [], []
    for seed in range(80):
        y = x + 0.004 * np.random.default_rng(seed + 10).standard_normal(x.shape)
        r = read(y, x)
        assert r["offset"].value is not None
        values.append(r["offset"].value)
        stated.append(r["offset"].spread)
    ratio = np.std(values, ddof=1) / np.mean(stated)
    assert 0.82 <= ratio <= 1.12, ratio


def test_a_picture_that_is_mostly_another_scene_fails_for_its_correlation_alone():
    # A fifth of the reference's contrast over the detail of an unrelated scene: the shift
    # still lies within the strain limit (0.0028 of 0.003), the correlation is 0.26.
    x = smooth_field((PLANE_N, PLANE_N), 1.5, 2)
    other = smooth_field((PLANE_N, PLANE_N), 1.5, 12)
    y = 0.5 + 0.2 * (x - 0.5) + 0.8 * (other - 0.5)
    y = 0.5 + (y - 0.5) * 0.6 / (np.std(y) / np.std(x))
    r = read(as_8bit(y), as_8bit(x))
    for name in ("shift_x", "gain", "offset"):
        assert "pictures_correlate" in failed(r[name]), name
    assert "plane_fits" not in failed(r["shift_x"])
    assert 0.1 < r["shift_x"].details["correlation"] < 0.4


def test_the_fx_zero_bins_count_in_the_plane_fit_of_stripes_along_y():
    # All the detail of this picture is in the column fx = 0 and the one beside it. Without
    # the column the fit had 58 bins instead of 89 and a spread 1.6 times as large.
    y = noisy(scene(SHAPE, seed=23, only_x=True, fmax=0.2, shift=(1.3, 0.0)).T, 3, 2)
    r = read(y, scene(SHAPE, seed=23, only_x=True, fmax=0.2).T)
    assert r["shift_y"].details["bins"] >= 80
    assert r["shift_y"].spread < 0.0042


def test_an_unknown_shift_axis_adds_the_slope_along_it_to_the_offset_scatter():
    # The reference has stripes along x only and a ramp of 0.5 down the picture. Along y the
    # fraction of a pixel is unknown, anywhere in half a pixel either way: sd 1/sqrt(12) of
    # the ramp's 0.5 / 127 per row, which is 0.0011 and most of the stated scatter.
    ramp = np.linspace(0, 1, 128)[:, None]
    x = scene(SHAPE, seed=23, only_x=True, fmax=0.2) + 0.8 * ramp
    x = x / x.max()
    r = read(noisy(x, 1, 2), x)
    assert r["shift_y"].value is None and not failed(r["offset"])
    slope = float((x[-1] - x[0]).mean()) / 127
    assert r["offset"].spread >= 0.8 * slope / math.sqrt(12)


def test_a_fraction_of_a_pixel_moves_the_reference_mean_on_a_steep_slope():
    # Slope 0.9 across the width: half a pixel is 0.0018 of full scale, nine times the stated
    # scatter, so a reference mean taken under the unmoved window is caught.
    def steep(shift):
        return 0.5 * sloped((256, 256), 5, shift, slope=0.9) + 0.3

    r = read(noisy(steep((0.5, 0.5)), 1, 4), steep((0, 0)))
    assert not failed(r["offset"])
    assert abs(r["offset"].value) <= 3 * r["offset"].spread
    assert r["offset"].spread < 0.0006


# ---------- limits that differ, the unknown scale, identical pictures ----------


def test_a_black_background_at_the_limit_in_both_pictures_does_not_fail_the_limits_check():
    shape = (256, 256)
    base = scene(shape, seed=9)
    x = (base > 0.5) * (0.15 + 0.8 * base)  # exact zeros over about half the picture
    y = np.clip(x + (x > 0) * (4 / 255) * np.random.default_rng(2).standard_normal(shape), 0, 1)
    r = read(y, x)
    check = next(c for c in r["gain"].checks if c.name == "limits_match")
    assert check.passed and check.value < 0.002
    assert not failed(r["gain"]) and not failed(r["offset"])
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread


def test_noise_cut_at_black_in_the_test_picture_only_fails_the_limits_check_for_gain_and_offset():
    shape = (256, 256)
    x = np.clip(scene(shape, seed=9), 0, 1) * 1.6 - 0.45
    x = np.clip(x, 0, 1)
    y = np.clip(noisy(x, 4, 3), 0, 1)
    r = read(y, x)
    for name in ("gain", "offset"):
        assert "limits_match" in failed(r[name])
    assert next(c for c in r["gain"].checks if c.name == "limits_match").value > 0.01
    assert not failed(r["shift_x"]) & {"limits_match"}


def test_a_small_cut_of_noise_at_black_passes_and_the_bias_is_under_the_scatter():
    # About 0.7% of the pixels at a limit in one picture only, noise of 2 to 8 levels:
    # the bias measured on 512 pixel scenes was 0.3 to 0.9 of the scatter.
    shape = (256, 256)
    base = scene(shape, seed=9)
    x = np.clip(base * 1.6 - 0.45, 0, 1)
    cut = np.quantile(base * 1.6 - 0.45, 0.012)
    x = np.clip(base * 1.6 - 0.45 - cut, 0, 1)
    gains = []
    for seed in range(8):
        r = read(np.clip(noisy(x, 4, seed), 0, 1), x)
        assert "limits_match" not in failed(r["gain"])
        gains.append(r["gain"].value)
    assert abs(np.mean(gains) - 1) <= 3 * r["gain"].spread


def test_levels_and_psnr_are_withheld_for_the_noise_left_over_when_the_scale_is_unknown():
    # Float data above 1 has no known full scale: the remainder was put on a scale of 1, but
    # the levels it would give mean nothing, as for the difference.
    x = 3 * scene(SHAPE, seed=30)
    r = read(noisy(x, 20, 3), x)
    assert r["difference_rms"].details["in_8bit_levels"] is None
    assert r["difference_rms"].details["psnr_db"] is None
    assert "in_8bit_levels" not in r["added_noise"].details
    assert "psnr_db" not in r["added_noise"].details
    ok = scene(SHAPE, seed=30)
    known = read(noisy(ok, 20, 3), ok)
    assert known["difference_rms"].details["psnr_db"] is not None
    assert "psnr_db" in known["added_noise"].details


def test_identical_8bit_pictures_read_zero_noise_with_every_check_passed():
    x = as_8bit(scene(SHAPE, seed=2))
    for pictures in (x, np.dstack([x] * 3)):
        r = read(pictures, pictures)
        assert r["added_noise"].value == 0
        assert r["added_noise"].checks_passed, failed(r["added_noise"])


# ---------- the window factor comes from the picture ----------


def _factor(x, axis):
    sp = compare_module._spectra(x, x, np.ones(x.shape, dtype=bool))
    return compare_module._axis_bandwidth(sp, axis), sp.bandwidth


def test_the_window_factor_is_3_78_for_even_detail_and_larger_for_a_central_subject():
    even = scene((192, 192), seed=3)
    for axis in (0, 1):
        factor, uniform = _factor(even, axis)
        assert uniform == pytest.approx(3.78, abs=0.02)
        assert factor == pytest.approx(3.78, rel=0.15)
    yy, xx = np.indices((192, 192)) - 95.5
    subject = 0.4 + 0.3 * np.exp(-(xx**2 + yy**2) / (2 * 9**2)) * (1 + 0.6 * np.sin(0.5 * xx))
    for axis in (0, 1):
        assert _factor(subject, axis)[0] > 6


def test_the_shift_scatter_of_a_central_subject_matches_what_is_seen():
    n = 160
    yy, xx = np.indices((n, n)) - n / 2 + 0.5

    def picture(dx, dy):
        u, v = xx - dx, yy - dy
        e = np.exp(-(u * u + v * v) / (2 * 9**2))
        return 0.4 + 0.3 * e * (1 + 0.6 * np.sin(0.45 * u) * np.sin(0.4 * v + 1))

    x, truth = picture(0, 0), picture(0.3, 0)
    found, stated = [], []
    for seed in range(60):
        r = read(noisy(truth, 3, seed), x)
        if r["shift_x"].value is not None:
            found.append(r["shift_x"].value)
            stated.append(r["shift_x"].spread)
    ratio = np.std(found, ddof=1) / np.mean(stated)
    assert len(found) >= 50
    assert 0.7 <= ratio <= 1.25, ratio


# ---------- the whole pixel step on a scene of a few strong waves ----------


def waves(dx=0.0, dy=0.0, slope=0.4, low=0.25, size=512):
    """A ramp with two strong waves and a fine one: a repeating texture of few frequencies."""
    rows, columns = np.mgrid[:size, :size].astype(float)
    a, b = columns - dx, rows - dy
    return (
        low
        + slope * a / size
        + 0.05 * np.sin(a / 6 + np.sin(b / 17)) * np.cos(b / 9)
        + 0.04 * np.sin(a / 2.7 + b / 3.1)
    )


def as_exact_8bit(values):
    return np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)


WAVE_SHIFTS = [(0.0, 0.0), (0.5, 0.5), (3.0, 0.0), (8.0, -2.0), (-5.25, 3.0)]


@pytest.mark.parametrize("gain", [1.0, 0.5])
@pytest.mark.parametrize("shift", WAVE_SHIFTS)
def test_a_scene_of_a_few_strong_waves_gets_the_planted_shift_at_gain_1_and_one_half(shift, gain):
    # With the peak of the whitened cross-spectrum alone, noise bins outvoted the strong ones:
    # a planted (0.5, 0.5) read (36.78, -1.95) and (8, -2) read (-28.27, 0.43), every check
    # passed. The candidate that leaves the least of y after the gain and offset, as here, is
    # the planted step; the plain difference y - x picks (0, -28) at gain 0.5 for (8, -2).
    y = gain * waves(*shift) + 0.1 * (1 - gain)
    r = read(as_exact_8bit(noisy(y, 1, 7)), as_exact_8bit(waves()))
    for name, planted in (("shift_x", shift[0]), ("shift_y", shift[1])):
        assert not failed(r[name]), (name, failed(r[name]))
        assert abs(r[name].value - planted) <= 3 * r[name].spread, (name, r[name].value)
        assert r[name].spread < 0.02
    assert not failed(r["gain"])
    assert abs(r["gain"].value - gain) <= 3 * r["gain"].spread


def test_an_unrelated_picture_against_a_scene_of_waves_fails_for_all_four_readings():
    r = read(as_8bit(smooth_field((512, 512), 2, 99)), as_exact_8bit(waves()))
    for name in ("shift_x", "shift_y", "gain", "offset"):
        assert failed(r[name]) & {"plane_fits", "pictures_correlate", "has_structure"}, name


def test_the_step_is_the_candidate_that_leaves_least_of_y_after_gain_and_offset():
    shape = (512, 512)
    for gain in (1.0, 0.5):
        x = as_exact_8bit(waves()) / 255
        y = as_exact_8bit(noisy(gain * waves(8, -2) + 0.1 * (1 - gain), 1, 7)) / 255
        sp = compare_module._spectra(x, y, np.ones(shape, dtype=bool))
        found = compare_module._step_candidates(sp, shape)
        assert found[0][1] == (-2, 8)
        # The next candidate leaves at least 1.4 times as much (measured 1.5 to 2.5 here).
        assert found[1][0] >= 1.4 * found[0][0]


@pytest.mark.parametrize(
    ("shift", "name"),
    [((8, -2), "only the plain surface peaks at it"), ((12, 12), "only the whitened one does")],
)
def test_the_step_is_found_when_only_one_of_the_two_surfaces_peaks_at_it(shift, name):
    # Smooth scenes of blur 12 with 5 levels of noise: the whitened surface misses (8, -2)
    # and the plain one misses (12, 12) among its four highest peaks; either alone is wrong.
    x = smooth_field((264, 264), 12, 2)
    y = noisy(moved(x, *shift), 5, 5)
    sp = compare_module._spectra(x, y, np.ones(x.shape, dtype=bool))
    assert compare_module._whole_pixel_parts(sp, x.shape)[0] == (shift[1], shift[0]), name


def test_no_shift_is_always_a_candidate_and_a_candidate_with_a_small_crop_is_dropped():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20, 300))
    y = np.roll(x, 8, 0)
    sp = compare_module._spectra(x, y, np.ones(x.shape, dtype=bool))
    steps = [whole for _, whole in compare_module._step_candidates(sp, x.shape)]
    # y is x moved by 8 rows exactly, but 12 rows are left of 20, under the smallest side of 16.
    assert (8, 0) not in steps
    unrelated = rng.standard_normal((264, 264))
    sp = compare_module._spectra(
        unrelated, rng.standard_normal((264, 264)), np.ones((264, 264), bool)
    )
    assert (0, 0) in [whole for _, whole in compare_module._step_candidates(sp, (264, 264))]


# ---------- planarity with parts that carry no detail ----------


def _black_half(values):
    yy, xx = np.mgrid[: values.shape[0], : values.shape[1]]
    return np.where(xx < values.shape[1] // 2, 0.0, values)


def _exact(values):
    return np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)


def test_an_aligned_picture_with_one_half_black_in_both_passes_the_planarity_checks():
    # Black at 0 in both gives HH of exactly 0 over half the blocks; the noise level taken
    # from their median was zero (a misfit of 8468) and the quarters' scatter with it.
    x = smooth_field((264, 264), 1.5, 2)
    y = _black_half(noisy(x, 3, 1))
    r = read(_exact(y), _exact(_black_half(x)))
    for name in ("shift_x", "shift_y", "gain", "offset"):
        assert not failed(r[name]) & PLANE_CHECKS, (name, failed(r[name]))
    assert r["shift_x"].details["misfit"] < 3
    assert abs(r["shift_x"].value) <= 3 * r["shift_x"].spread


@pytest.mark.parametrize(
    ("name", "degrees", "zoom"),
    [("rotation 0.3 degree", 0.3, 1), ("rotation 1 degree", 1, 1), ("zoom 1%", 0, 1.01)],
)
def test_rotation_and_zoom_of_a_picture_with_one_half_black_still_fail_the_planarity_checks(
    name, degrees, zoom
):
    # Only the two right quarters can be read, one above the other; a rotation of 0.3 degree
    # reads a strain of 0.0051 there against the limit 0.003.
    x = smooth_field((264, 264), 1.5, 2)
    y = _black_half(_affine(x, degrees, zoom))
    r = read(_exact(noisy(y, 1, 1)), _exact(_black_half(x)))
    for reading in ("shift_x", "shift_y", "gain", "offset"):
        assert "plane_fits" in failed(r[reading]), (name, reading)


def test_a_quarter_that_cannot_be_read_does_not_vote_in_the_strain():
    # Left quarters black: only the two right ones can be compared, one above the other.
    x = _black_half(smooth_field((264, 264), 1.5, 2))
    y = _black_half(noisy(smooth_field((264, 264), 1.5, 2), 3, 1))
    sp = compare_module._spectra(x, y, np.ones(x.shape, dtype=bool))
    strain = compare_module.shift_strain(sp, 3 / 255)
    assert strain is not None and strain <= 0.003


# ---------- the whole pixel step is the first candidate whose pictures correlate ----------


def smooth_wallpaper(seed=0, shape=(512, 640), power=4.0):
    """A very smooth picture, as a gradient with a few broad swells (an amplitude spectrum that
    falls as 1 / f^power), in 8 bits, periodic so that `moved` shifts it exactly."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None])
    f[0, 0] = 1
    swell = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * f**-power).real
    swell = 10 * (swell - swell.mean()) / swell.std()
    ramp = 15 * (np.arange(shape[1]) / shape[1] - 0.5)[None, :]
    return 110 + swell + ramp


def with_strays(values, count, amount, seed=1):
    rng = np.random.default_rng(seed)
    out = values.copy()
    rows, cols = (
        rng.integers(14, values.shape[0] - 14, count),
        rng.integers(14, values.shape[1] - 14, count),
    )
    out[rows, cols] += np.where(values[rows, cols] < 128, amount, -amount)
    return out


def aligned_8bit(y, x):
    pair = compare_module.pair_images(
        from_array(np.clip(np.rint(y), 0, 255).astype(np.uint8), transfer="srgb"),
        from_array(np.clip(np.rint(x), 0, 255).astype(np.uint8), transfer="srgb"),
    )
    return compare_module.align(pair)


def step_taken(found):
    """The whole pixel step the alignment used, from its details: a picture too smooth to read
    a shift from has no x and y, but the step it was cropped by is still stated."""
    return found.details["whole_pixels_y"], found.details["whole_pixels_x"]


def with_candidates(monkeypatch, steps):
    monkeypatch.setattr(compare_module, "_whole_pixel_parts", lambda *_: list(steps))


@pytest.mark.parametrize(
    "wrong",
    [
        [(-175, 62)],
        [(60, -45)],
        [(-12, 30)],
        [(-175, 62), (60, -45), (-12, 30)],
    ],
)
def test_a_candidate_whose_pictures_do_not_correlate_is_passed_over_for_no_shift(
    monkeypatch, wrong
):
    # on a very smooth picture the step that leaves least can be far off, winning by a hair; at
    # such a step the correlation is 0.2 here and at no shift 0.6, so the steps before (0, 0) go
    x = smooth_wallpaper()
    y = with_strays(x, 200, 40)
    with_candidates(monkeypatch, [*wrong, (0, 0)])
    found = aligned_8bit(y, x)
    assert step_taken(found) == (0, 0)
    assert found.x is None or abs(found.x) < 0.1
    assert found.details["steps_fitted"] == len(wrong) + 1
    assert found.details["correlation"] >= compare_module.MIN_CORRELATION


def test_a_wrong_candidate_ahead_of_the_true_step_is_passed_over_for_the_true_step(monkeypatch):
    x = smooth_wallpaper(2)
    y = with_strays(moved(x, 20, 9), 200, 40)
    with_candidates(monkeypatch, [(-175, 62), (9, 20), (0, 0)])
    found = aligned_8bit(y, x)
    # the picture is too smooth for a shift to be read, so no step is stated (as before), but
    # the second candidate was the one taken, and its pictures correlate where the first's do not
    assert found.details["steps_fitted"] == 2
    assert found.details["correlation"] >= compare_module.MIN_CORRELATION


@pytest.mark.parametrize("shift", [(3, -2), (30, 20), (60, -45), (-8, 12)])
def test_a_true_step_is_the_first_candidate_and_nothing_more_is_fitted(shift):
    x = scene((320, 320), seed=32)
    y = noisy(scene((320, 320), seed=32, shift=shift), 2, 1)
    pair = compare_module.pair_images(
        from_array(as_8bit(y), transfer="srgb"), from_array(as_8bit(x), transfer="srgb")
    )
    found = compare_module.align(pair)
    assert found.x == pytest.approx(shift[0], abs=0.05)
    assert found.y == pytest.approx(shift[1], abs=0.05)
    assert found.details["steps_fitted"] == 1


def test_no_shift_is_fitted_when_the_candidates_leave_it_out_and_none_correlates(monkeypatch):
    x = smooth_wallpaper()
    y = with_strays(x, 200, 40)
    with_candidates(monkeypatch, [(-175, 62), (60, -45)])
    found = aligned_8bit(y, x)
    assert step_taken(found) == (0, 0)
    assert found.details["steps_fitted"] == 3
    assert found.x is None or abs(found.x) < 0.1


def test_pictures_that_match_at_no_candidate_get_no_shift_and_fail_pictures_correlate():
    x = scene((256, 256), seed=34)
    y = noisy(scene((256, 256), seed=35), 2, 3)
    pair = compare_module.pair_images(
        from_array(as_8bit(y), transfer="srgb"), from_array(as_8bit(x), transfer="srgb")
    )
    found = compare_module.align(pair)
    assert step_taken(found) == (0, 0)
    assert found.details["correlation"] is None or found.details["correlation"] < 0.4
    r = read(as_8bit(y) / 255, as_8bit(x) / 255)
    assert "pictures_correlate" in failed(r["shift_x"])


def test_the_blind_spots_say_how_a_far_step_on_a_smooth_picture_is_passed_over():
    spots = " ".join(compare_module.SHIFT_BLIND_SPOTS)
    assert "60 to 235 pixels" in spots and "first whose pictures correlate" in spots
    assert "(0, 0)" in spots and "-0.00 to 0.11" in spots


def settled_at(y, x, step, refit=True):
    pair = compare_module.pair_images(
        from_array(np.clip(np.rint(y), 0, 255).astype(np.uint8), transfer="srgb"),
        from_array(np.clip(np.rint(x), 0, 255).astype(np.uint8), transfer="srgb"),
    )
    first = compare_module._spectra(pair.x, pair.y, pair.usable)
    return compare_module._settle(pair, step, first, refit)


def test_when_no_candidate_correlates_the_step_is_the_one_fitted_at_no_shift_not_the_first(
    monkeypatch,
):
    x = smooth_wallpaper(0)
    y = smooth_wallpaper(5)  # another picture: it matches at no step
    with_candidates(monkeypatch, [(-175, 62), (60, -45), (0, 0)])
    found = aligned_8bit(y, x)
    at_zero = settled_at(y, x, (0, 0), refit=False)
    first = settled_at(y, x, (-175, 62))
    assert at_zero.correlation < compare_module.MIN_CORRELATION
    assert first.correlation != pytest.approx(at_zero.correlation, abs=0.005)
    assert found.details["steps_fitted"] == 3
    assert found.details["correlation"] == pytest.approx(at_zero.correlation)


def test_a_candidate_whose_correlation_cannot_be_read_is_not_taken_for_one_that_reached_it(
    monkeypatch,
):
    # detail far under the noise: no ring of the spectrum stands above it, so no correlation
    x = 120 + 0.02 * (smooth_wallpaper(0) - 110)
    y = x + 4 * np.random.default_rng(3).standard_normal(x.shape)
    with_candidates(monkeypatch, [(-175, 62), (60, -45), (0, 0)])
    found = aligned_8bit(y, x)
    assert settled_at(y, x, (-175, 62)).correlation is None
    assert found.details["steps_fitted"] == 3
    assert found.details["correlation"] is None


FAINT_SIDE, FAINT_MARGIN = 320, 100


def faint_waves(seed, amplitude, count, noise, shift=(17, 40)):
    """A pair of a few faint waves under noise (the second picture holds the first moved by
    `shift` as (x, y)): the detail stands under the noise in every ring of the spectrum, so no
    correlation can be read, but the phases still lie on a plane."""
    size = FAINT_SIDE + 2 * FAINT_MARGIN
    g = np.random.default_rng(seed + 50)
    rows, cols = np.mgrid[:size, :size]
    base = np.full((size, size), 120.0)
    for _ in range(count):
        angle, freq, phase = g.uniform(0, np.pi), g.uniform(0.03, 0.2), g.uniform(0, 6)
        base += amplitude * np.sin(
            2 * np.pi * freq * (cols * np.cos(angle) + rows * np.sin(angle)) + phase
        )
    y = base + noise * np.random.default_rng(seed).standard_normal(base.shape)
    m, n = FAINT_MARGIN, FAINT_SIDE
    return y[m - shift[1] : m - shift[1] + n, m - shift[0] : m - shift[0] + n], base[
        m : m + n, m : m + n
    ]


# (waves, amplitude, noise, seed): the true step is a first candidate whose correlation has
# no value; before MAX_MISFIT_UNREAD it was passed over and a wrong step won with no check failed
FAINT = [(5, 3, 10, 0), (5, 3, 10, 3), (8, 2.5, 10, 0), (12, 3, 20, 7), (12, 4, 20, 3)]


@pytest.mark.parametrize(("count", "amplitude", "noise", "seed"), FAINT)
def test_faint_waves_under_noise_keep_their_true_step_when_no_correlation_can_be_read(
    count, amplitude, noise, seed
):
    y, x = faint_waves(seed, amplitude, count, noise)
    found = aligned_8bit(y, x)
    assert settled_at(y, x, (40, 17)).correlation is None
    assert step_taken(found) == (40, 17)
    assert found.details["steps_fitted"] == 1
    assert found.details["misfit"] < compare_module.MAX_MISFIT_UNREAD
    assert found.x == pytest.approx(17, abs=0.3) and found.y == pytest.approx(40, abs=0.3)


def test_a_candidate_with_no_correlation_and_a_misfit_over_the_limit_is_passed_over(monkeypatch):
    y, x = faint_waves(0, 3, 5, 10)
    wrong = (-31, -17)
    assert settled_at(y, x, wrong).correlation is None
    assert settled_at(y, x, wrong).fit[2] > compare_module.MAX_MISFIT_UNREAD
    with_candidates(monkeypatch, [wrong, (40, 17), (0, 0)])
    found = aligned_8bit(y, x)
    assert step_taken(found) == (40, 17)
    assert found.details["steps_fitted"] == 2
    assert found.x == pytest.approx(17, abs=0.3) and found.y == pytest.approx(40, abs=0.3)


def test_the_misfit_limit_lies_over_the_true_steps_and_under_the_wrong_ones():
    true = [
        settled_at(*faint_waves(seed, amp, count, noise), (40, 17)).fit[2]
        for count, amp, noise, seed in FAINT
    ]
    wrong = [
        settled_at(*faint_waves(seed, amp, count, noise), (-31, -17)).fit[2]
        for count, amp, noise, seed in FAINT
    ]
    assert max(true) < compare_module.MAX_MISFIT_UNREAD < min(wrong)


def test_the_no_shift_fallback_is_not_moved_by_a_refit(monkeypatch):
    # (0, 0) is itself a poor candidate here: a refit moves it a pixel along each axis, which
    # would be a step nobody found, so the fallback stays at (0, 0) as the text says
    y, x = faint_waves(0, 3, 5, 10)
    assert settled_at(y, x, (0, 0)).whole != (0, 0)
    with_candidates(monkeypatch, [(-31, -17), (0, 0)])
    found = aligned_8bit(y, x)
    assert step_taken(found) == (0, 0)
    assert found.details["refits"] == 0
    assert found.details["steps_fitted"] == 2


def test_the_blind_spots_name_jpeg_beside_heavy_noise_and_blur_and_say_no_refit():
    spots = " ".join(compare_module.SHIFT_BLIND_SPOTS)
    assert "JPEG at low quality, heavy noise or a strong blur" in spots
    assert "(0, 0) with no refit" in spots and "MAX_MISFIT_UNREAD" in spots
