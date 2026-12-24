"""Build step 2a: a test picture against a clean reference of the same size.

Every expected value is a planted number or comes from the math of the
reference-comparison section of docs/math-walkthrough.html, never from what the
code returned. Scenes are sums of sinusoids evaluated at (p - shift), so a
shifted copy is exact and made without the code under test. The median rule's
relative scatter from n blocks is 1.1664 / sqrt(n); "k scatters" below means k
times that.
"""

import json
import math
from functools import cache

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze, build_report, from_array, load_image, write_report
from noise_analyzer.cli import main
from noise_analyzer.compare import compare, comparison_block
from noise_analyzer.measure import compute_bands, noise_level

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
    for result in r.values():
        assert result.checks_passed, (result.name, failed(result))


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
    assert failed(r["gain"]) == {"reference_has_contrast"}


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
def test_pixels_at_a_limit_stay_in_the_difference_and_out_of_the_fit(pinned):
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
    # The spectra are read on the 122 free rows, where the planted gain is 1 and noise 3 levels.
    sigma = 3 / 255
    assert abs(r["gain"].value - 1) <= 3 * r["gain"].spread
    assert r["gain"].spread < 0.01
    assert abs(r["offset"].value) <= 3 * r["offset"].spread
    assert_within(r["added_noise"].value, sigma, spreads((122, 128), 3))
    # A fit that kept the pinned rows would be pulled far off, which is what the exclusion avoids.
    scatter = sigma / (x[6:].std() * math.sqrt(x[6:].size))
    kept = np.polyfit(x.ravel(), y.ravel(), 1)[0]
    assert abs(kept - 1) > 10 * scatter
    assert "few_pixels_left_out" not in failed(r["gain"])


def test_too_many_pinned_pixels_fail_the_check_that_names_them():
    x = scene(SHAPE, seed=41)
    y = noisy(x, 3, seed=3)
    y[:20] = 1.0  # 15.6% of the rows
    r = read(y, x)
    for name in ("gain", "offset", "shift_x"):
        assert "few_pixels_left_out" in failed(r[name])
    assert not r["added_noise"].checks_passed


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
    results = compare(image, image)
    block = comparison_block(image, results)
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
    ]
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
        "clipped_fraction",
        "whiteness_ratio",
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
    assert json.loads((tmp_path / "r.json").read_text()) == json.loads(
        json.dumps(build_report(image, analyze(image)))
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
    monkeypatch.setattr(module, "_whole_pixel_part", lambda *_: (0, 0))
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
        shift, cov, misfit, bins, reach = fit
        return np.array([1.0, 0.0]), cov, misfit, bins, reach

    monkeypatch.setattr(module, "_fit_plane", always_one_pixel)
    x = scene(SHAPE, seed=27, fmax=0.3)
    r = read(x, x)
    assert r["shift_x"].details["refits"] == 3
    assert "whole_pixel_step_found" in failed(r["shift_x"])


def test_a_whole_pixel_step_that_was_missed_is_moved_and_fitted_again(monkeypatch):
    import noise_analyzer.compare as module

    monkeypatch.setattr(module, "_whole_pixel_part", lambda *_: (0, 0))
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
