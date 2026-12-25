"""Detail kept per scale and the energy that is not in the reference (build step 2b).

Every test plants a truth that is written down here, from the model and not from the
code under test: a Gaussian blur has T = exp(-2 (pi s f)^2), a [1 2 1]/4 blur along x has
T = cos^2(pi fx), white noise of sd s leaves s^2 in every ring.
"""

import json
import math

import numpy as np
import pytest
from PIL import Image
from test_compare import (
    as_8bit,
    blurred,
    failed,
    moved,
    noisy,
    scene,
    smooth_field,
)

from noise_analyzer import analyze, build_report, from_array, write_report
from noise_analyzer.cli import main
from noise_analyzer.compare import compare_with_curve, comparison_block
from noise_analyzer.detail import (
    RING_WIDTH,
    Ring,
    half_point,
    independent_bins,
    noise_plateau,
    ring_table,
)

N = 256
LEVEL = 1 / 255


def compared(y, x, **kw):
    kw.setdefault("transfer", "srgb")
    results, curve = compare_with_curve(from_array(y, **kw), from_array(x, **kw))
    return {r.name: r for r in results}, curve


def blur_curve(s):
    return lambda f: math.exp(-2 * (math.pi * s * f) ** 2)


def half_of_blur(s):
    return math.sqrt(math.log(2) / 2) / (math.pi * s)


def readable(curve):
    return [row for row in curve if row["transfer_over_gain"] is not None]


# ---------- the curve ----------


@pytest.mark.parametrize("s", [1.0, 1.5])
def test_a_gaussian_blur_gives_its_transfer_in_every_ring_within_the_stated_spread(s):
    x = scene((N, N), seed=4)
    r, curve = compared(noisy(blurred(x, s), 2, 7), x)
    rows = readable(curve)
    assert len(rows) >= 10
    truth = blur_curve(s)
    for row in rows:
        assert abs(row["transfer_over_gain"] - truth(row["f"])) <= 3.5 * row["spread"], row
    # Where the curve is above 0.3 the stated spread is under 0.1: the curve is a measurement.
    assert max(row["spread"] for row in rows if row["transfer_over_gain"] > 0.3) < 0.1


@pytest.mark.parametrize("s", [0.8, 1.0, 1.5, 2.0])
def test_the_half_point_of_a_gaussian_blur_is_where_the_formula_puts_it(s):
    x = scene((N, N), seed=4)
    r, _ = compared(noisy(blurred(x, s), 2, 7), x)
    kept = r["detail_kept_half"]
    assert kept.value is not None
    assert abs(kept.value - half_of_blur(s)) <= 3 * kept.spread + 0.001
    assert kept.details["wavelength_pixels"] == pytest.approx(1 / kept.value)
    assert kept.unit == "cycles per pixel"
    assert kept.checks_passed, failed(kept)


def test_a_blur_along_x_gives_the_power_weighted_cosine_squared_in_each_ring():
    # y = [1 2 1]/4 along x: T = cos^2(pi fx) for each bin. A ring holds bins of every
    # direction, so its T is the mean of that over the ring's bins, weighted by the
    # reference's power; the window and the ring edges are written out again here.
    x = scene((N, N), seed=4)
    y = (np.roll(x, 1, 1) + 2 * x + np.roll(x, -1, 1)) / 4
    r, curve = compared(noisy(y, 1, 3), x)
    spectrum = np.fft.rfft2(
        (x - x.mean())
        * np.outer(np.sin(np.pi * (np.arange(N) + 0.5) / N) ** 2, 1 + 0 * x[0])
        * np.sin(np.pi * (np.arange(N) + 0.5) / N) ** 2
    )
    fx = np.fft.rfftfreq(N)[None, :] + 0 * spectrum.real
    fy = np.fft.fftfreq(N)[:, None] + 0 * spectrum.real
    radius = np.hypot(fx, fy)
    power = np.abs(spectrum) ** 2
    transfer = np.cos(np.pi * fx) ** 2
    checked = 0
    for row in readable(curve):
        k = int(round(row["f"] / RING_WIDTH - 0.5))
        ring = (radius > k * RING_WIDTH) & (radius <= (k + 1) * RING_WIDTH) & ((fx > 0) | (fy > 0))
        want = float((power[ring] * transfer[ring]).sum() / power[ring].sum())
        assert abs(row["transfer_over_gain"] - want) <= 4 * row["spread"] + 0.01, (row["f"], want)
        checked += 1
    assert checked >= 10


def test_sharpening_reads_above_one_and_the_curve_says_so():
    x = scene((N, N), seed=4)
    soft = (np.roll(x, 1, 1) + 2 * x + np.roll(x, -1, 1)) / 4
    y = x + 0.8 * (x - soft)  # T = 1 + 0.8 sin^2(pi fx), up to 1.8 at fx = 0.5
    r, curve = compared(noisy(y, 1, 3), x)
    values = [row["transfer_over_gain"] for row in readable(curve)]
    assert max(values) > 1.25
    assert values[0] < 1.1
    assert r["detail_kept_half"].value is None
    assert "stays at or above one half" in r["detail_kept_half"].details["reason"]


# ---------- the energy that is not in the reference ----------


@pytest.mark.parametrize("level", [1, 5, 15])
@pytest.mark.parametrize("kind", ["textured", "smooth", "colour"])
def test_planted_noise_comes_back_as_unrelated_noise_and_agrees_with_added_noise(kind, level):
    if kind == "textured":
        x = scene((N, N), seed=4)
        factor = 1.0
    elif kind == "smooth":
        x = smooth_field((264, 264), 6, 2)
        factor = 1.0
    else:
        x = np.stack([scene((N, N), seed=80 + c) for c in range(3)], axis=2)
        factor = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)
    r, _ = compared(noisy(x, level, 1000 + level), x)
    unrelated, added = r["unrelated_noise"], r["added_noise"]
    assert unrelated.checks_passed, failed(unrelated)
    assert added.checks_passed, failed(added)
    assert abs(unrelated.value - level * LEVEL * factor) <= 3 * unrelated.spread
    assert unrelated.details["in_8bit_levels"] == pytest.approx(unrelated.value * 255)
    # The spread follows from the degrees of freedom: sqrt(bandwidth / (2 K)) of the sd's own
    # size, about 0.5% for a picture of 256 pixels.
    assert unrelated.spread < 0.01 * unrelated.value


def test_white_noise_leaves_the_same_energy_in_every_ring():
    x = scene((N, N), seed=4)
    r, curve = compared(noisy(x, 5, 3), x)
    big = [row for row in curve if row["bins"] >= 500]
    assert len(big) >= 15
    levels = np.array([row["unrelated"] / LEVEL for row in big])
    assert np.all(np.abs(levels - 5) < 0.4), levels


def test_noise_below_a_stored_step_is_read_with_its_rounding():
    # Whole levels: the rounding of the test picture adds 1/12 of a squared level.
    x = scene((N, N), seed=4)
    y = np.rint(noisy(x, 5, 3) * 255) / 255
    r, _ = compared(y, x)
    want = math.sqrt(25 + 1 / 12) * LEVEL
    assert abs(r["unrelated_noise"].value - want) <= 3 * r["unrelated_noise"].spread


def test_rounding_alone_reads_one_over_the_root_of_twelve_levels():
    x = scene((N, N), seed=4)
    r, _ = compared(np.rint(x * 255) / 255, x)
    assert (
        abs(r["unrelated_noise"].value - LEVEL / math.sqrt(12)) <= 3 * r["unrelated_noise"].spread
    )


# ---------- lost detail is not noise ----------


def _up(values, k, method):
    lo = values.reshape(N // k, k, N // k, k).mean((1, 3))
    image = Image.fromarray(lo.astype(np.float32), "F")
    return np.asarray(image.resize((N, N), method), dtype=float)


@pytest.mark.parametrize("method", [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])
@pytest.mark.parametrize("k", [2, 4])
def test_an_upscale_with_no_noise_reads_almost_none_while_added_noise_reads_a_lot(k, method):
    x = scene((N, N), seed=4)
    r, _ = compared(_up(x, k, method), x)
    # added_noise counts the lost detail: many levels, with its own checks possibly passed;
    # the unrelated energy of the highest rings holds none of it.
    assert r["added_noise"].value > 10 * LEVEL
    assert r["unrelated_noise"].value < 0.05 * LEVEL
    assert "agrees_with_unrelated_noise" in failed(r["added_noise"])
    assert "unrelated_is_white" in failed(r["unrelated_noise"])
    check = next(c for c in r["added_noise"].checks if c.name == "agrees_with_unrelated_noise")
    assert "lost fine detail is one reason" in check.note


@pytest.mark.parametrize("level", [2, 8])
def test_an_upscale_with_noise_reads_the_noise_and_added_noise_reads_more(level):
    x = scene((N, N), seed=4)
    y = noisy(_up(x, 2, Image.LANCZOS), level, 5)
    r, _ = compared(y, x)
    assert abs(r["unrelated_noise"].value - level * LEVEL) <= 3 * r["unrelated_noise"].spread
    assert r["added_noise"].value > 1.2 * level * LEVEL
    assert "agrees_with_unrelated_noise" in failed(r["added_noise"])


def test_a_mild_blur_that_leaves_noise_untouched_is_caught_by_the_agreement_check():
    x = scene((N, N), seed=4)
    r, _ = compared(noisy(blurred(x, 0.5), 8, 3), x)
    assert "agrees_with_unrelated_noise" in failed(r["added_noise"])
    assert abs(r["unrelated_noise"].value - 8 * LEVEL) <= 3 * r["unrelated_noise"].spread


# ---------- what must not be read as noise or as lost detail ----------


def test_a_fractional_shift_leaves_the_whole_curve_at_one_and_no_energy():
    # A periodic picture, moved exactly: a shifted scene that is not periodic brings new
    # texture in at the edges, which the unrelated energy then rightly counts.
    x = smooth_field((N, N), 1.0, 2)
    r, curve = compared(moved(x, 0.37, -0.62), x)
    # Past 0.45 the picture holds almost no power and the half-integer part of a shift is
    # not representable, so the rings there are left to the stated spread of the plain tests.
    for row in readable(curve):
        if row["f"] < 0.45:
            assert abs(row["transfer_over_gain"] - 1) <= 4 * row["spread"] + 0.002, row
    assert r["unrelated_noise"].value < 0.05 * LEVEL


def test_a_gain_of_one_half_is_not_lost_detail():
    x = scene((N, N), seed=4)
    r, curve = compared(0.5 * x + 0.1, x)
    assert r["gain"].value == pytest.approx(0.5, abs=0.002)
    for row in readable(curve):
        assert row["transfer_over_gain"] == pytest.approx(1, abs=0.01)
    assert r["unrelated_noise"].value < 0.01 * LEVEL
    assert r["detail_kept_half"].value is None


def test_noise_that_went_through_a_heavy_blur_is_not_seen_in_the_highest_rings_and_says_so():
    x = scene((N, N), seed=4)
    y = blurred(x + 10 * LEVEL * np.random.default_rng(3).standard_normal(x.shape), 2.0)
    r, curve = compared(y, x)
    unrelated = r["unrelated_noise"]
    assert "unrelated_is_white" in failed(unrelated)
    assert unrelated.value < 0.5 * LEVEL
    # Through the blur ring f holds T(f)^2 of the noise: the energy over all rings is the
    # mean of T^2 over the bins, with T written out again here.
    fx = np.fft.fftfreq(N)[None, :]
    fy = np.fft.fftfreq(N)[:, None]
    gain = np.exp(-2 * (np.pi * 2.0) ** 2 * (fx**2 + fy**2))
    want = 10 * LEVEL * math.sqrt(float(np.mean(gain**2)))
    assert unrelated.details["all_rings_sd"] == pytest.approx(want, rel=0.25)


def test_a_scene_of_a_few_waves_leaves_most_rings_unreadable_but_the_noise_is_read():
    cols = np.arange(N)[None, :]
    rows = np.arange(N)[:, None]
    x = (
        0.5
        + 0.1 * np.cos(2 * np.pi * (0.05 * cols + 0.02 * rows) + 1)
        + 0.08 * np.cos(2 * np.pi * (0.11 * cols - 0.03 * rows))
    )
    r, curve = compared(noisy(x, 3, 1), x)
    assert 1 <= len(readable(curve)) < len(curve) / 2
    assert abs(r["unrelated_noise"].value - 3 * LEVEL) <= 3 * r["unrelated_noise"].spread
    # The curve is nulls where no ring can be read, and valid JSON.
    json.dumps(curve, allow_nan=False)
    assert any(row["transfer_over_gain"] is None for row in curve)


def test_a_very_small_picture_gives_a_curve_or_says_why_not():
    x = scene((24, 24), seed=4)
    r, curve = compared(noisy(x, 3, 1), x)
    json.dumps(curve, allow_nan=False)
    for name in ("detail_kept_half", "unrelated_noise"):
        assert r[name].blind_spots
    if r["unrelated_noise"].value is None:
        assert "enough_rings" in failed(r["unrelated_noise"]) or failed(r["unrelated_noise"])
    tiny = scene((12, 12), seed=4)
    r, curve = compared(tiny, tiny)
    assert r["unrelated_noise"].value is None and r["detail_kept_half"].value is None
    assert curve == []


def test_unrelated_pictures_fail_the_checks_that_name_what_they_are_not():
    x = scene((N, N), seed=4)
    y = scene((N, N), seed=11)
    r, _ = compared(y, x)
    for name in ("detail_kept_half", "unrelated_noise"):
        assert failed(r[name]) & {"plane_fits", "pictures_correlate", "shift_known"}, name
    assert not r["detail_kept_half"].checks_passed


# ---------- the report ----------


def test_the_report_carries_the_curve_as_a_list_with_nulls(tmp_path):
    x = scene((N, N), seed=4)
    image = from_array(noisy(blurred(x, 1.5), 5, 3), transfer="srgb")
    reference = from_array(x, transfer="srgb")
    results, curve = compare_with_curve(image, reference)
    block = comparison_block(reference, results, curve)
    write_report(tmp_path / "r.json", build_report(image, analyze(image), block))
    loaded = json.loads((tmp_path / "r.json").read_text())
    rows = loaded["comparison"]["detail_curve"]
    assert isinstance(rows, list) and len(rows) == len(curve) > 10
    assert set(rows[0]) == {
        "f",
        "transfer_over_gain",
        "spread",
        "unrelated",
        "unrelated_8bit_levels",
        "bins",
    }
    names = [r["name"] for r in loaded["comparison"]["results"]]
    assert names[-2:] == ["detail_kept_half", "unrelated_noise"]


def test_the_command_line_writes_the_curve(tmp_path):
    x = scene((128, 128), seed=60)
    Image.fromarray(as_8bit(x)).save(tmp_path / "ref.png")
    Image.fromarray(as_8bit(noisy(x, 5, 8))).save(tmp_path / "test.png")
    out = tmp_path / "report.json"
    code = main(
        [str(tmp_path / "test.png"), "--reference", str(tmp_path / "ref.png"), "--out", str(out)]
    )
    assert code == 0
    comparison = json.loads(out.read_text())["comparison"]
    assert comparison["detail_curve"]
    unrelated = next(r for r in comparison["results"] if r["name"] == "unrelated_noise")
    assert unrelated["value"] == pytest.approx(5 / 255, rel=0.15)


def test_a_picture_moved_by_whole_pixels_reads_the_same_curve():
    x = scene((N, N), seed=4)
    r0, c0 = compared(noisy(blurred(x, 1.5), 3, 1), x)
    r1, c1 = compared(noisy(moved(blurred(x, 1.5), 5, -3), 3, 1), x)
    assert r1["detail_kept_half"].value == pytest.approx(r0["detail_kept_half"].value, abs=0.01)


# ---------- the arithmetic on its own ----------


def _ring(index, f, transfer, spread=0.01, variance=1.0, dof=1000, bins=500):
    return Ring(index, f, bins, transfer, spread if transfer is not None else None, variance, dof)


def test_independent_bins_count_each_conjugate_pair_once():
    for rows, columns in ((8, 8), (8, 9), (9, 8), (9, 9)):
        fx = np.fft.rfftfreq(columns)[None, :] + np.zeros((rows, 1))
        fy = np.fft.fftfreq(rows)[:, None] + np.zeros((1, columns // 2 + 1))
        # Each real picture has rows * columns real numbers; N - 1 complex bins plus the real
        # ones at DC and (for even sizes) Nyquist: count the independent complex bins.
        independent = int(independent_bins(fx, fy, columns).sum())
        total = rows * columns
        real_bins = (
            1 + (rows % 2 == 0) + (columns % 2 == 0) + ((rows % 2 == 0) and (columns % 2 == 0))
        )
        assert 2 * independent + real_bins == total, (rows, columns)


def test_ring_table_recovers_a_planted_transfer_and_noise_exactly():
    rng = np.random.default_rng(1)
    rows = cols = 128
    fx = np.fft.rfftfreq(cols)[None, :] + np.zeros((rows, 1))
    fy = np.fft.fftfreq(rows)[:, None] + np.zeros((1, cols // 2 + 1))
    x = rng.standard_normal(fx.shape) + 1j * rng.standard_normal(fx.shape)
    transfer = 0.7
    sd = 0.3
    noise = sd * (rng.standard_normal(fx.shape) + 1j * rng.standard_normal(fx.shape))
    energy = 2.0  # E|N|^2 = s^2 E, so sd^2 per complex component pair means 2 sd^2 = s^2 E
    rings = ring_table(transfer * x + noise, x, fx, fy, cols, energy, 1.0)
    for ring in rings:
        if ring.transfer is None:
            continue
        assert ring.transfer == pytest.approx(transfer, abs=5 * ring.transfer_spread + 1e-9)
        # A variance read from `dof` real numbers scatters by sqrt(2 / dof); allow four of those.
        assert ring.variance == pytest.approx(2 * sd**2 / energy, rel=4 * math.sqrt(2 / ring.dof))


def test_the_plateau_stops_where_a_lower_ring_disagrees_and_takes_all_when_they_agree():
    agree = [_ring(k, 0.05 * k, 1.0, variance=1.0 + 0.01 * (k % 2)) for k in range(10)]
    pooled, scatter, chosen = noise_plateau(agree, 1.0)
    assert len(chosen) == 10 and pooled == pytest.approx(1.005, rel=0.01)
    stray = [_ring(k, 0.05 * k, 1.0, variance=9.0 if k < 4 else 1.0) for k in range(10)]
    pooled, scatter, chosen = noise_plateau(stray, 1.0)
    assert [r.index for r in chosen] == [4, 5, 6, 7, 8, 9]
    assert pooled == pytest.approx(1.0)
    assert noise_plateau([_ring(0, 0.1, 1.0, dof=10)], 1.0) is None


def test_the_half_point_reads_the_first_fall_and_gives_a_reason_when_there_is_none():
    rows = [(k, 0.05 * (k + 1), 1 - 0.2 * k, 0.01) for k in range(6)]
    point, spread, reason = half_point(rows)
    assert reason is None and point == pytest.approx(0.05 * 3.5 + 0.0, abs=0.01)
    assert spread is not None and 0 < spread < 0.02
    assert half_point([(0, 0.1, 0.9, 0.01), (1, 0.2, 0.8, 0.01)])[2].startswith("the curve stays")
    assert "already below" in half_point([(0, 0.1, 0.3, 0.01), (1, 0.2, 0.2, 0.01)])[2]
    gap = [(0, 0.1, 0.9, 0.01), (1, 0.2, None, None), (2, 0.3, 0.2, 0.01)]
    assert "cannot be read between" in half_point(gap)[2]
    assert half_point([])[2] == "no ring could be read"
    # The gain's error moves every ring together and widens the point.
    plain = half_point(rows)[1]
    assert half_point(rows, 0.1)[1] > plain


# ---------- noise on top of a blur, and the words ----------


@pytest.mark.parametrize("level", [1, 5, 15])
@pytest.mark.parametrize("s", [0.0, 1.0])
def test_noise_on_top_of_a_blur_is_read_in_the_rings_where_the_blur_still_leaves_detail(s, level):
    x = scene((N, N), seed=4)
    y = noisy(blurred(x, s) if s else x, level, 40 + level)
    r, _ = compared(y, x)
    unrelated, kept = r["unrelated_noise"], r["detail_kept_half"]
    assert abs(unrelated.value - level * LEVEL) <= 3 * unrelated.spread + 0.01 * LEVEL
    if s and level == 1:
        # Detail that the blur changes inside one ring is left in the energy: said, not hidden.
        assert failed(unrelated) == {"unrelated_is_white"}
    else:
        assert unrelated.checks_passed, failed(unrelated)
    if not s:
        assert kept.value is None
        assert "stays at or above one half" in kept.details["reason"]
    elif level < 15:
        assert kept.value == pytest.approx(half_of_blur(s), abs=3 * kept.spread + 0.001)
    else:
        # The rings next to the half point hold less power than the noise: the point is not read.
        assert kept.value is None and "cannot be read between" in kept.details["reason"]
        assert "half_point_found" in failed(kept)


def test_no_new_reading_or_check_calls_itself_reliable_or_correct():
    x = scene((N, N), seed=4)
    for y in (noisy(x, 5, 1), noisy(blurred(x, 1.5), 5, 2), _up(x, 2, Image.LANCZOS)):
        r, _ = compared(y, x)
        for name in ("detail_kept_half", "unrelated_noise", "added_noise"):
            words = " ".join((*r[name].blind_spots, *(c.note or "" for c in r[name].checks)))
            assert "reliable" not in words.lower() and "correct" not in words.lower(), name
