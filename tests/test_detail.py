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
    _affine,
    as_8bit,
    blurred,
    failed,
    moved,
    noisy,
    scene,
    smooth_field,
)

import noise_analyzer.compare as compare_module
from noise_analyzer import analyze, build_report, from_array, write_report
from noise_analyzer.cli import main
from noise_analyzer.compare import (
    _agrees_with,
    _moved_spectrum,
    _near_holes,
    _noise_window,
    _with_agreement,
    align,
    compare_with_curve,
    comparison_block,
    pair_images,
)
from noise_analyzer.detail import (
    RING_WIDTH,
    Ring,
    half_point,
    independent_bins,
    noise_plateau,
    ring_table,
)
from noise_analyzer.result import Result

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
    for reason in ("lost fine detail", "uneven over the picture", "outliers"):
        assert reason in check.note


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
            assert abs(row["transfer_over_gain"] - 1) <= 0.002, row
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
    assert names[7:9] == ["detail_kept_half", "unrelated_noise"]


def test_the_command_line_writes_the_curve(tmp_path, capsys):
    x = scene((128, 128), seed=60)
    Image.fromarray(as_8bit(x)).save(tmp_path / "ref.png")
    Image.fromarray(as_8bit(noisy(x, 5, 8))).save(tmp_path / "test.png")
    out = tmp_path / "report.json"
    code = main(
        [str(tmp_path / "test.png"), "--reference", str(tmp_path / "ref.png"), "--out", str(out)]
    )
    assert code == 0
    line = next(s for s in capsys.readouterr().out.splitlines() if "detail_kept_half" in s)
    assert "no reading [not measured: the curve stays at or above one half" in line
    assert line.endswith("the highest ring that could be read]")  # its reason alone, no check
    comparison = json.loads(out.read_text())["comparison"]
    assert comparison["detail_curve"]
    half = next(r for r in comparison["results"] if r["name"] == "detail_kept_half")
    assert half["value"] is None
    assert all(c["passed"] for c in half["checks"])
    unrelated = next(r for r in comparison["results"] if r["name"] == "unrelated_noise")
    assert unrelated["value"] == pytest.approx(5 / 255, rel=0.15)


def test_a_picture_moved_by_whole_pixels_reads_the_same_curve():
    x = scene((N, N), seed=4)
    r0, c0 = compared(noisy(blurred(x, 1.5), 3, 1), x)
    r1, c1 = compared(noisy(moved(blurred(x, 1.5), 5, -3), 3, 1), x)
    assert r1["detail_kept_half"].value == pytest.approx(r0["detail_kept_half"].value, abs=0.01)


# ---------- the arithmetic on its own ----------


def _ring(index, f, transfer, spread=0.01, variance=1.0, dof=1000.0, bins=500, power=0.0):
    spread = spread if transfer is not None else None
    return Ring(index, f, bins, transfer, spread, variance, dof, power)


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
    # A ring is tested when its degrees of freedom divided by the bandwidth reach 40.
    assert noise_plateau([_ring(0, 0.1, 1.0, dof=100.0)], 3.0) is None
    assert noise_plateau([_ring(0, 0.1, 1.0, dof=130.0)], 3.0) is not None


def test_the_half_point_reads_the_first_fall_and_gives_a_reason_when_there_is_none():
    rows = [(k, 0.05 * (k + 1), 1 - 0.2 * k, 0.01) for k in range(6)]
    point, spread, reason = half_point(rows)
    assert reason is None and point == pytest.approx(0.05 * 3.5 + 0.0, abs=0.01)
    assert spread is not None and 0 < spread < 0.02
    # A curve that stays above one half is a finding only when it was read to the finest detail.
    short = half_point([(0, 0.1, 0.9, 0.01), (1, 0.2, 0.8, 0.01)])[2]
    assert short == (
        "at least half is kept up to 0.200 cycles per pixel; finer detail could not be read, "
        "so what happened to it is not known"
    )
    full = half_point([(0, 0.1, 0.9, 0.01), (1, 0.46, 0.8, 0.01)])[2]
    assert full.startswith("the curve stays at or above one half up to 0.460")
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
        # No detail was lost. That is a finding and not a failed check.
        assert kept.value is None and not failed(kept)
        assert "stays at or above one half" in kept.details["reason"]
    else:
        # A ring is read when its transfer is known to 0.1, so the rings next to the half point
        # are read even under 15 levels of noise; the gain's bias is in the stated spread.
        assert kept.value == pytest.approx(half_of_blur(s), abs=3 * kept.spread + 0.001)


def test_no_new_reading_or_check_calls_itself_reliable_or_correct():
    x = scene((N, N), seed=4)
    for y in (noisy(x, 5, 1), noisy(blurred(x, 1.5), 5, 2), _up(x, 2, Image.LANCZOS)):
        r, _ = compared(y, x)
        for name in ("detail_kept_half", "unrelated_noise", "added_noise"):
            words = " ".join((*r[name].blind_spots, *(c.note or "" for c in r[name].checks)))
            assert "reliable" not in words.lower() and "correct" not in words.lower(), name


def _reading(name, value, spread):
    return Result(name, value, "fraction of full scale", spread)


def test_the_agreement_check_allows_three_scatters_and_a_tenth_of_the_larger():
    noise = _reading("added_noise", 1.0, 0.1)
    scatter = math.hypot(0.1, 0.05)
    base = 1.0
    # Just inside and just outside the allowance 3 hypot(spreads) + 10% of the larger + floor.
    inside = _reading("unrelated_noise", base - (3 * scatter + 0.1 * base) * 0.98, 0.05)
    outside = _reading("unrelated_noise", base - (3 * scatter + 0.1 * base) * 1.05, 0.05)
    assert _agrees_with(noise, inside).passed
    assert not _agrees_with(noise, outside).passed
    assert _agrees_with(noise, inside).value == pytest.approx(0.98, abs=0.02)
    # With no scatter the tenth alone decides, and a missing reading fails.
    exact = _reading("unrelated_noise", 0.91, None)
    assert _agrees_with(_reading("added_noise", 1.0, None), exact).passed
    assert not _agrees_with(_reading("added_noise", 1.0, None), _reading("u", 0.85, None)).passed
    # The tenth is of the larger of the two, whichever it is.
    low = _reading("added_noise", 0.905, None)
    assert _agrees_with(low, _reading("unrelated_noise", 1.0, None)).passed
    assert not _agrees_with(low, _reading("unrelated_noise", 1.01, None)).passed
    # With no second reading there is nothing to compare: no check, and the details say so.
    nothing = _reading("unrelated_noise", None, None)
    assert _agrees_with(noise, nothing) is None
    assert _agrees_with(_reading("added_noise", None, None), exact) is None
    left_out = _with_agreement(noise, nothing)
    assert "agrees_with_unrelated_noise" not in {c.name for c in left_out.checks}
    assert left_out.details["agrees_with_unrelated_noise"].startswith("not checked")
    # The details say which reading is larger.
    assert _with_agreement(noise, exact).details["larger_of_added_and_unrelated"] == "added_noise"
    assert _with_agreement(low, exact).details["larger_of_added_and_unrelated"] == "unrelated_noise"


def test_a_rotated_picture_fails_the_planarity_check_for_the_rings_too():
    x = smooth_field((264, 264), 1.5, 2)
    r, _ = compared(_affine(x, 1, 1), x)
    for name in ("detail_kept_half", "unrelated_noise"):
        assert "plane_fits" in failed(r[name]), name


def test_pixels_at_a_limit_in_one_picture_only_fail_limits_match_for_the_rings_too():
    x = scene((128, 128), seed=41)
    y = noisy(x, 3, 3)
    y[:20] = 1.0
    r, _ = compared(y, x)
    for name in ("detail_kept_half", "unrelated_noise"):
        assert "limits_match" in failed(r[name]), name


def test_stripes_with_no_shift_to_read_across_them_read_no_transfer_but_the_quiet_rings():
    # The shift across the stripes is unknown, so no transfer can be read. The reference has
    # no power in its finest rings, where the shift does not enter, so the noise is read there.
    x = scene((N, N), seed=3, only_x=True)
    r, curve = compared(noisy(x, 3, 1), x)
    assert r["detail_kept_half"].value is None
    assert "shift_known" in failed(r["detail_kept_half"])
    assert all(row["transfer_over_gain"] is None for row in curve)
    unrelated = r["unrelated_noise"]
    assert "shift_known" not in {c.name for c in unrelated.checks}
    assert next(c for c in unrelated.checks if c.name == "shift_not_needed").passed
    assert abs(unrelated.value - 3 * LEVEL) <= 3 * unrelated.spread + 0.01 * LEVEL


def test_a_small_picture_moved_by_half_a_pixel_reads_one_through_the_window_that_moved_with_it():
    x = smooth_field((72, 72), 1.0, 2)
    r, curve = compared(moved(x, 0.5, -0.5), x)
    rows = [row for row in readable(curve) if row["f"] < 0.4]
    assert rows
    # No noise: the transfer is 1 to the rounding of the arithmetic, whatever spread is stated.
    for row in rows:
        assert abs(row["transfer_over_gain"] - 1) <= 0.002, row
    assert r["unrelated_noise"].value < 0.2 * LEVEL


def _direct_rings(z, x, fx, fy, columns, energy, bandwidth, gain):
    """Ring by ring, by hand: the same formulas as detail.py, written with plain masks."""
    keep = (fx > 0) | ((fx == 0) & (fy > 0))
    if columns % 2 == 0:
        keep &= ~((fx == 0.5) & (fy <= 0))
    radius = np.hypot(fx, fy)
    out = {}
    for k in range(int(math.ceil(math.hypot(0.5, 0.5) / RING_WIDTH))):
        inside = keep & (radius > k * RING_WIDTH) & (radius <= (k + 1) * RING_WIDTH)
        m = int(inside.sum())
        if m < 8:
            continue
        zz, xx = z[inside], x[inside]
        power = float((np.abs(xx) ** 2).sum())
        t = float((zz * np.conj(xx)).real.sum()) / power
        dof = 2 * m - bandwidth
        if dof < 2:
            continue
        variance = 2 * float((np.abs(zz - t * xx) ** 2).sum()) / (energy * dof)
        centre = float((np.abs(xx) ** 2 * radius[inside]).sum() / power)
        spread = math.sqrt(bandwidth * variance * energy / (2 * power))
        readable_ring = spread <= 0.1 * gain
        out[k] = (
            m,
            centre,
            t if readable_ring else None,
            spread if readable_ring else None,
            variance,
            power / m,
        )
    return out


@pytest.mark.parametrize("size", [(37, 38), (46, 41)])
def test_ring_table_matches_a_ring_by_ring_reading_done_with_plain_masks(size):
    rng = np.random.default_rng(5)
    rows, cols = size
    fx = np.fft.rfftfreq(cols)[None, :] + np.zeros((rows, 1))
    fy = np.fft.fftfreq(rows)[:, None] + np.zeros((1, cols // 2 + 1))
    shape = fx.shape
    # Power falls with f so that some rings are read and the highest ones are not.
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / (
        0.05 + np.hypot(fx, fy)
    ) ** 2
    z = 0.6 * x + 3.0 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    got = {r.index: r for r in ring_table(z, x, fx, fy, cols, 3.0, 2.5, 1.5)}
    want = _direct_rings(z, x, fx, fy, cols, 3.0, 2.5, 1.5)
    assert set(got) == set(want)
    assert any(v[2] is None for v in want.values()) and any(v[2] is not None for v in want.values())
    assert min(v[0] for v in want.values()) >= 8 and len(want) < 29
    for k, (m, centre, t, spread, variance, mean_power) in want.items():
        ring = got[k]
        assert (ring.bins, ring.dof) == (m, 2 * m - 2.5)
        assert ring.f == pytest.approx(centre, rel=1e-12)
        assert ring.variance == pytest.approx(variance, rel=1e-12)
        assert ring.power == pytest.approx(mean_power, rel=1e-12)
        assert (ring.transfer is None) == (t is None)
        if t is not None:
            assert ring.transfer == pytest.approx(t, rel=1e-12)
            assert ring.transfer_spread == pytest.approx(spread, rel=1e-12)


def test_the_plateau_stops_below_as_well_as_above():
    low = [_ring(k, 0.05 * k, 1.0, variance=0.2 if k < 4 else 1.0) for k in range(10)]
    pooled, _, chosen = noise_plateau(low, 1.0)
    assert [r.index for r in chosen] == [4, 5, 6, 7, 8, 9]
    assert pooled == pytest.approx(1.0)


def test_the_half_point_is_on_the_straight_line_between_the_rings_that_bracket_one_half():
    rings = [
        (0, 0.10, 0.90, 0.01),
        (1, 0.15, 0.60, 0.01),
        (2, 0.20, 0.40, 0.01),
        (3, 0.25, 0.2, 0.01),
    ]
    assert half_point(rings)[0] == pytest.approx(0.175, abs=1e-12)
    # On a Gaussian blur sampled at the ring spacing the line reads within 0.0003 of the true
    # point (a parabola through a third ring was no closer).
    curve = blur_curve(1.0)
    sampled = [(k, 0.125 + 0.025 * k, curve(0.125 + 0.025 * k), 1e-4) for k in range(4)]
    assert abs(half_point(sampled)[0] - half_of_blur(1.0)) < 0.0003
    # The rings before the bracket do not move it.
    far = [(k, 0.025 * k, 1.0, 1e-4) for k in range(4)] + [
        (4, 0.1, 0.7, 1e-4),
        (5, 0.125, 0.3, 1e-4),
    ]
    assert half_point(far)[0] == pytest.approx(0.1 + 0.025 * 0.2 / 0.4, abs=1e-12)


def test_the_half_point_spread_is_what_the_rings_scatters_make_of_it():
    rings = [
        (0, 0.10, 0.80, 0.010),
        (1, 0.15, 0.55, 0.004),
        (2, 0.20, 0.30, 0.020),
        (3, 0.25, 0.15, 0.03),
    ]
    point, spread, _ = half_point(rings)
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(4000):
        noisy_rows = [(i, f, v + s * rng.standard_normal(), s) for i, f, v, s in rings]
        draws.append(half_point(noisy_rows)[0])
    assert point is not None and spread is not None
    assert np.std(draws, ddof=1) == pytest.approx(spread, rel=0.06)
    # With two rings only the two readings matter, each by its own weight.
    two = [(0, 0.10, 0.80, 0.010), (1, 0.15, 0.20, 0.020)]
    step, drop = 0.05, 0.60
    want = step * math.hypot((0.5 - 0.20) * 0.010, (0.80 - 0.5) * 0.020) / drop**2
    assert half_point(two)[1] == pytest.approx(want, rel=1e-5)


# ---------- the second round: curve reach, unknown shift, pinned areas, holes ----------


def _pinned_8bit(values):
    return np.clip(np.rint(values * 255), 0, 255).astype(np.uint8)


def test_rings_are_read_where_the_transfer_is_known_to_a_tenth_and_not_only_where_power_is_high():
    # 2x bicubic and 10 levels of noise: the rings beyond 0.14 cycles per pixel hold less power
    # than the noise but still give T to 0.01, and the half point of the upscale is found.
    x = scene((N, N), seed=4)
    clean, _ = compared(_up(x, 2, Image.BICUBIC), x)
    r, curve = compared(noisy(_up(x, 2, Image.BICUBIC), 10, 3), x)
    kept = r["detail_kept_half"]
    assert kept.value is not None and kept.checks_passed, kept.details["reason"]
    assert kept.value > 0.14
    assert abs(kept.value - clean["detail_kept_half"].value) <= 3 * kept.spread + 0.002
    assert max(row["spread"] for row in readable(curve)) <= 0.1 + 0.02


def test_transfer_in_the_rings_added_by_the_spread_limit_is_unbiased():
    x = scene((N, N), seed=4)
    y = _up(x, 2, Image.BICUBIC)
    _, base = compared(y, x)
    truth = {round(row["f"], 6): row["transfer_over_gain"] for row in readable(base)}
    z = {}
    for seed in range(12):
        _, curve = compared(noisy(y, 10, seed), x)
        for row in readable(curve):
            key = round(row["f"], 6)
            if key in truth and row["f"] > 0.2:
                z.setdefault(key, []).append(
                    (row["transfer_over_gain"] - truth[key]) / row["spread"]
                )
    assert len(z) >= 5
    # Each ring's mean z over 12 draws scatters by 0.29; the mean over rings by about 0.1.
    assert abs(np.mean([np.mean(v) for v in z.values()])) < 0.35
    assert 0.7 < np.std(np.concatenate(list(z.values()))) < 1.3


def test_a_curve_that_ends_before_the_finest_detail_does_not_say_what_became_of_it():
    # A reference with no detail beyond 0.26 cycles per pixel: the rings above hold no power to
    # read T from, and the curve up to there says nothing of what lies beyond.
    x = smooth_field((N, N), 2.0, 2)
    r, curve = compared(noisy(x, 3, 3), x)
    kept = r["detail_kept_half"]
    top = max(row["f"] for row in readable(curve))
    assert top < 0.3
    assert kept.value is None
    assert "half_point_known" in failed(kept)
    assert kept.details["reason"] == (
        f"at least half is kept up to {top:.3f} cycles per pixel; finer detail could not be "
        "read, so what happened to it is not known"
    )


def test_a_curve_read_to_the_finest_detail_that_stays_above_one_half_is_known():
    x = scene((N, N), seed=4)
    r, curve = compared(noisy(x, 3, 1), x)
    assert max(row["f"] for row in readable(curve)) >= 0.45
    assert r["detail_kept_half"].value is None and not failed(r["detail_kept_half"])


@pytest.mark.parametrize("shape", ["gradient", "soft blob"])
def test_plain_noise_over_a_scene_with_no_fine_detail_is_read_without_a_shift(shape):
    cols = np.arange(N)[None, :] / N
    rows = np.arange(N)[:, None] / N
    x = (
        0.2 + 0.6 * cols + 0 * rows
        if shape == "gradient"
        else 0.3 + 0.4 * np.exp(-(((cols - 0.5) ** 2 + (rows - 0.5) ** 2) * 20))
    )
    r, _ = compared(noisy(x, 5, 1), x)
    unrelated = r["unrelated_noise"]
    assert abs(unrelated.value - 5 * LEVEL) <= 3 * unrelated.spread + 0.01 * LEVEL
    assert unrelated.checks_passed, failed(unrelated)
    assert next(c for c in unrelated.checks if c.name == "shift_not_needed").passed
    # With a second reading the agreement check is there, and passes on plain noise.
    check = next(c for c in r["added_noise"].checks if c.name == "agrees_with_unrelated_noise")
    assert check.passed
    assert "shift_known" in failed(r["detail_kept_half"])


def test_with_no_unrelated_reading_the_agreement_check_is_left_out_and_the_details_say_so():
    # Texture in every ring and nothing to read it by: white noise against another picture.
    x = np.random.default_rng(3).random((N, N))
    y = np.random.default_rng(4).random((N, N))
    r, _ = compared(y, x)
    assert r["unrelated_noise"].value is None
    assert "agrees_with_unrelated_noise" not in {c.name for c in r["added_noise"].checks}
    assert r["added_noise"].details["agrees_with_unrelated_noise"].startswith("not checked")


@pytest.mark.parametrize("kind", ["half black", "white disc"])
def test_areas_with_no_noise_do_not_pull_unrelated_noise_down(kind):
    x = scene((N, N), seed=4)
    rows, cols = np.mgrid[:N, :N]
    if kind == "half black":
        pinned, value = rows < N // 2, 0.0
    else:
        pinned, value = np.hypot(rows - N / 2, cols - N / 2) < 38, 1.0  # 7% of the picture
    y = np.where(pinned, value, noisy(x, 8, 5))
    r, _ = compared(_pinned_8bit(y), _pinned_8bit(np.where(pinned, value, x)))
    unrelated = r["unrelated_noise"]
    assert abs(unrelated.value - 8 * LEVEL) <= 3 * unrelated.spread + 0.03 * LEVEL, (
        unrelated.value * 255,
        unrelated.spread * 255,
    )
    assert unrelated.spread < 0.1 * LEVEL * 3


def test_the_energy_of_the_window_counts_only_the_pixels_that_carry_noise():
    x = scene((N, N), seed=4)
    pinned = np.arange(N)[:, None] < N // 2
    y = _pinned_8bit(np.where(pinned, 0.0, noisy(x, 8, 5)))
    ref = _pinned_8bit(np.where(pinned, 0.0, x))
    pair = pair_images(from_array(y, transfer="srgb"), from_array(ref, transfer="srgb"))
    alignment = align(pair)
    energy, bandwidth = _noise_window(pair, alignment)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(N) + 0.5) / N)
    window = np.outer(hann, hann)
    free = np.broadcast_to(~pinned, (N, N))
    assert energy == pytest.approx(float((window[free] ** 2).sum()), rel=1e-9)
    assert bandwidth == pytest.approx(N * N * float((window[free] ** 4).sum()) / energy**2)
    assert bandwidth > 1.5 * alignment.spectra.bandwidth


def test_uneven_noise_and_outliers_name_which_reading_is_larger_and_fail_the_agreement_check():
    x = scene((N, N), seed=4)
    rng = np.random.default_rng(2)
    # 0.2% of the pixels hit by large spikes: the median ignores them, the mean square counts.
    y = noisy(x, 5, 1)
    spikes = rng.random((N, N)) < 0.004
    y[spikes] = 0.95
    r, _ = compared(y, x)
    added = r["added_noise"]
    assert "agrees_with_unrelated_noise" in failed(added)
    assert added.details["larger_of_added_and_unrelated"] == "unrelated_noise"
    note = next(c for c in added.checks if c.name == "agrees_with_unrelated_noise").note
    for reason in ("lost fine detail", "uneven over the picture", "outliers"):
        assert reason in note


def _holes(share, seed=1):
    return np.random.default_rng(seed).random((N, N)) < share


def _with_alpha(values, holes):
    alpha = np.where(holes, 0.0, 1.0)
    return np.dstack([values, alpha])


def test_scattered_missing_pixels_fail_few_holes_for_the_curve_the_half_point_and_the_noise():
    x = smooth_field((N, N), 2.0, 2) * 0 + scene((N, N), seed=4)
    holes = _holes(0.05)
    y = noisy(blurred(x, 1.0), 3, 2)
    r, _ = compared(_with_alpha(y, holes), _with_alpha(x, holes))
    for name in ("detail_kept_half", "unrelated_noise"):
        assert "few_holes" in failed(r[name]), name
        check = next(c for c in r[name].checks if c.name == "few_holes")
        assert check.value > 0.5


def test_a_few_missing_pixels_and_a_border_strip_pass_few_holes():
    x = scene((N, N), seed=4)
    y = noisy(blurred(x, 1.0), 3, 2)
    strip = np.zeros((N, N), bool)
    strip[:6] = strip[-6:] = True  # at the border the window all but ignores them
    r, _ = compared(_with_alpha(y, strip), _with_alpha(x, strip))
    assert "few_holes" not in failed(r["unrelated_noise"])
    few = np.zeros((N, N), bool)
    few[N // 4, N // 4] = True  # one pixel, a quarter in, where the window is 0.25 of its peak
    r, _ = compared(_with_alpha(y, few), _with_alpha(x, few))
    assert "few_holes" not in failed(r["unrelated_noise"])


def test_the_share_near_holes_is_the_window_weighted_share_within_reach():
    rng = np.random.default_rng(6)
    usable = rng.random((20, 24)) > 0.04
    rows, cols = usable.shape
    wy = (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(rows) + 0.5) / rows)) ** 2
    wx = (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(cols) + 0.5) / cols)) ** 2
    weight = np.outer(wy, wx)
    near = np.zeros_like(usable)
    for i in range(rows):
        for j in range(cols):
            box = ~usable[max(i - 2, 0) : i + 3, max(j - 2, 0) : j + 3]
            near[i, j] = usable[i, j] and bool(box.any())
    want = float((weight * near).sum() / (weight * usable).sum())
    assert near.any() and not near.all()
    assert _near_holes(usable) == pytest.approx(want, rel=1e-5)
    assert _near_holes(np.ones((9, 9), bool)) == 0.0


def test_windows_moved_by_nearly_the_same_fraction_are_shared_and_others_are_not():
    x = scene((N, N), seed=4)
    pair = pair_images(from_array(noisy(x, 3, 1), transfer="srgb"), from_array(x, transfer="srgb"))
    sp = align(pair).spectra
    first = _moved_spectrum(sp, 0.25, -0.125)
    assert _moved_spectrum(sp, 0.25 + 3e-9, -0.125 - 3e-9) is first
    assert _moved_spectrum(sp, 0.25 + 1e-3, -0.125) is not first


def test_a_curve_with_a_gap_that_falls_below_one_half_is_not_called_known():
    cols = np.arange(N)[None, :]
    rows = np.arange(N)[:, None]

    def waves(strong):
        a = np.cos(2 * np.pi * (0.0625 * cols + 0.03 * rows) + 1)
        b = np.cos(2 * np.pi * (0.04 * cols - 0.02 * rows))
        c = np.cos(2 * np.pi * (0.21 * cols + 0.17 * rows))
        d = np.cos(2 * np.pi * (0.34 * cols + 0.31 * rows) + 2)
        return 0.5 + 0.1 * a + 0.08 * b + strong * c + 0.1 * d

    # The middle wave keeps 0.3; the finest one, at 0.46, keeps all, so the curve is read up to
    # the finest detail and still has a gap where it fell below one half.
    r, curve = compared(noisy(waves(0.03), 1, 2), waves(0.1))
    assert max(row["f"] for row in readable(curve)) >= 0.45
    kept = r["detail_kept_half"]
    assert kept.value is None
    assert kept.details["reason"].startswith("the curve cannot be read between")
    assert "half_point_known" in failed(kept)


def test_with_the_shift_unknown_the_reason_says_so_and_no_ring_keeps_a_transfer(monkeypatch):
    x = scene((N, N), seed=3, only_x=True)
    r, _ = compared(noisy(x, 3, 1), x)
    assert r["detail_kept_half"].details["reason"] == "the shift is unknown, so T could not be read"
    pair = pair_images(from_array(noisy(x, 3, 1), transfer="srgb"), from_array(x, transfer="srgb"))
    alignment = align(pair)
    assert alignment.x is None or alignment.y is None
    # The rings as the table gives them: one that the reference does not reach, and one that it
    # does. For a big picture the quiet one can have a transfer known to 0.03, with a phase
    # that is wrong; it must not keep it.
    energy = compare_module._noise_window(pair, alignment)[0]
    quiet = Ring(30, 0.4, 20000, 0.9, 0.03, 4.0, 39990.0, 0.001 * 4.0 * energy)
    loud = Ring(31, 0.45, 20000, 0.9, 0.003, 4.0, 39990.0, 10 * 4.0 * energy)
    monkeypatch.setattr(compare_module, "ring_table", lambda *a, **k: [quiet, loud])
    found = compare_module._detail_rings(pair, alignment, 1.0)
    assert [ring.index for ring in found.rings] == [30]
    assert found.rings[0].transfer is None and found.rings[0].transfer_spread is None
    assert not found.shift_read


def test_a_flat_reference_needs_no_shift_for_the_rings():
    x = np.full((N, N), 0.5)
    r, _ = compared(noisy(x, 3, 1), x)
    assert "shift_known" not in failed(r["detail_kept_half"])
    assert "shift_known" in {c.name for c in r["unrelated_noise"].checks}
    assert abs(r["unrelated_noise"].value - 3 * LEVEL) <= 3 * r["unrelated_noise"].spread


def test_pixels_at_a_limit_in_the_reference_only_still_carry_the_test_picture_noise():
    x = scene((N, N), seed=4)
    ref = np.where(np.arange(N)[:, None] < 20, 1.0, x)  # clipped highlights in the reference
    y = noisy(x, 5, 1)  # the test picture keeps the scene and its noise there
    pair = pair_images(
        from_array(_pinned_8bit(y), transfer="srgb"), from_array(_pinned_8bit(ref), transfer="srgb")
    )
    assert bool(pair.noisy[:20].all())
    assert not bool(pair.fit[:20].any())


@pytest.mark.parametrize(("centre", "radius", "fails"), [(N // 8, 5, False), (N // 2, 30, True)])
def test_a_disc_of_missing_pixels_fails_few_holes_when_the_window_weight_near_it_is_large(
    centre, radius, fails
):
    x = scene((N, N), seed=4)
    y = noisy(blurred(x, 1.0), 3, 2)
    rows, cols = np.mgrid[:N, :N]
    disc = np.hypot(rows - centre, cols - centre) < radius
    r, _ = compared(_with_alpha(y, disc), _with_alpha(x, disc))
    check = next(c for c in r["unrelated_noise"].checks if c.name == "few_holes")
    assert check.passed != fails, check.value


# ---------- a gradient with uneven noise: no step can be told from no step ----------


def _gradient_with_noise(shape_of_noise, seed):
    rows, cols = 288, 384
    yy, xx = np.mgrid[:rows, :cols].astype(float)
    g = 0.2 + 0.6 * xx / cols
    sd = {
        "grows along x": 16 * g,
        "shrinks along x": 16 * (1 - g),
        "grows along y": 16 * (0.2 + 0.6 * yy / rows),
        "even": 8 + 0 * xx,
    }[shape_of_noise]
    y = g + sd / 255 * np.random.default_rng(seed).standard_normal(g.shape)
    to16 = lambda v: np.clip(np.rint(65535 * v), 0, 65535).astype(np.uint16)  # noqa: E731
    w = np.outer(compare_module._hann(rows), compare_module._hann(cols))
    window_sd = math.sqrt(float(((w**2) * sd**2).sum() / (w**2).sum()))
    return to16(y), to16(g), window_sd


@pytest.mark.parametrize("kind", ["grows along x", "shrinks along x", "grows along y", "even"])
def test_noise_that_grows_along_a_gradient_is_read_over_the_whole_picture(kind):
    y, g, truth = _gradient_with_noise(kind, 3)
    r = {x.name: x for x in compare_module.compare(from_array(y), from_array(g))}
    unrelated = r["unrelated_noise"]
    # The window weighted sd of the noise is the truth: 8.11 for the uneven ones.
    assert abs(unrelated.value * 255 - truth) <= 3 * unrelated.spread * 255 + 0.02, truth
    assert r["shift_x"].value is None and r["shift_y"].value is None
    assert unrelated.checks_passed, failed(unrelated)


def test_a_step_that_is_no_better_than_no_step_gains_nothing_and_the_axis_gets_none():
    y, g, _ = _gradient_with_noise("grows along x", 3)
    pair = pair_images(from_array(y), from_array(g))
    sp = compare_module._spectra(pair.x, pair.y, pair.usable)
    found = compare_module._step_candidates(sp, y.shape)
    # Every step fits a gradient equally well, so each leaves within chance of what no shift
    # leaves on the same pixels (the one that drops the noisy side no longer scores 0.69).
    assert found[-1] == (1.0, (0, 0)) and min(score for score, _ in found) > 0.99
    alignment = align(pair)
    assert alignment.whole == (0, 0) and alignment.x is None and alignment.y is None


def _smooth_scene(seed, rows=288, cols=384, length=6):
    """Random scene whose detail is blurred over about `length` pixels, as 16-bit levels."""
    field = np.random.default_rng(seed).standard_normal((rows, cols))
    f = np.fft.rfft2(field)
    fy, fx = np.fft.fftfreq(rows)[:, None], np.fft.rfftfreq(cols)[None, :]
    f *= np.exp(-((fx**2 + fy**2) * (2 * np.pi * length) ** 2) / 2)
    s = np.fft.irfft2(f, s=(rows, cols))
    return np.clip(np.rint(65535 * (0.5 + 0.1 * s / s.std())), 0, 65535).astype(np.uint16)


def test_two_unrelated_smooth_scenes_never_give_a_shift_without_a_failed_check():
    # A step that leaves a little less than no shift is taken as a candidate whatever its
    # margin, so by chance about half of the candidates are; what stops a wrong shift being
    # reported clean is the plane and correlation checks that follow.
    for seed in range(20):
        pair = pair_images(from_array(_smooth_scene(1000 + seed)), from_array(_smooth_scene(seed)))
        alignment = align(pair)
        shifted = alignment.x is not None or alignment.y is not None
        clean = all(c.passed for c in alignment.checks_x + alignment.checks_y)
        assert not (shifted and clean), (seed, alignment.x, alignment.y)


def test_a_true_step_scores_far_below_one_and_the_unknown_axis_gets_no_step():
    # Stripes across x only: the shift along y cannot be read, so the step along y is 0 whatever
    # the candidates that differ along y only by chance.
    for sx in (5, -7):
        x = scene((256, 256), seed=3, only_x=True, n=40)
        y = noisy(scene((256, 256), seed=3, only_x=True, n=40, shift=(sx, 0)), 3, 3)
        pair = pair_images(from_array(y, transfer="srgb"), from_array(x, transfer="srgb"))
        sp = compare_module._spectra(pair.x, pair.y, pair.usable)
        found = compare_module._step_candidates(sp, x.shape)
        assert 0.05 < found[0][0] < 0.3 and found[0][1][1] == sx
        assert any(whole[0] != 0 for _, whole in found)  # candidates that differ along y
        alignment = align(pair)
        assert alignment.y is None and alignment.whole == (0, sx)
        assert alignment.x == pytest.approx(sx, abs=0.01)


def test_blind_spots_name_the_window_weight_of_uneven_noise_and_the_aliased_shift():
    x = scene((N, N), seed=4)
    r, _ = compared(noisy(x, 5, 1), x)
    unrelated = " ".join(r["unrelated_noise"].blind_spots)
    assert "weighted by the window" in unrelated and "5.31" in unrelated and "9.69" in unrelated
    for name in ("shift_x", "shift_y"):
        spots = " ".join(r[name].blind_spots)
        assert "enlarged or aliased" in spots and "too small" in spots and "0.003" in spots
        assert "reliable" not in spots.lower() and "correct" not in spots.lower()


def _power_law_pair(n, slope, amplitude, noise, shift, seed, pad=64):
    """A scene with power 1/f^(2 slope) (most contrast in a few low bins) seen at a true shift.

    The test picture is the same scene moved by `shift` (rows, columns) with white noise
    added; both are in levels around 128, so the shift is exact for the integer values used.
    """
    size = n + 2 * pad
    spectrum = np.fft.rfft2(np.random.default_rng(seed).standard_normal((size, size)))
    radius = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None])
    radius[0, 0] = 1
    field = np.fft.irfft2(spectrum * radius**-slope, s=(size, size))
    field = (field - field.mean()) / field.std()
    inner = field[pad : pad + n, pad : pad + n]
    k = amplitude / inner.std()
    moved = field[pad - shift[0] : pad - shift[0] + n, pad - shift[1] : pad - shift[1] + n] * k
    x = 128 + inner * k
    y = 128 + moved + noise * np.random.default_rng(seed + 999).standard_normal((n, n))
    return (x / 255).astype(np.float32), (y / 255).astype(np.float32)


@pytest.mark.parametrize("seed", [101, 103, 104])
def test_a_true_large_shift_is_read_on_a_scene_with_most_of_its_contrast_in_few_low_bins(seed):
    # 1/f^1.2 at 512 x 512, contrast sd 10, noise 15: the true step (30, 60) leaves only 0.36
    # less than no shift does, and a margin of chi-square 20 over the bins refused it.
    x, y = _power_law_pair(512, 1.2, 10, 15, (30, 60), seed)
    alignment = align(pair_images(from_array(y, white=1.0), from_array(x, white=1.0)))
    assert alignment.whole == (30, 60)
    assert alignment.x == pytest.approx(60, abs=0.5) and alignment.y == pytest.approx(30, abs=0.5)
    assert all(c.passed for c in alignment.checks_x + alignment.checks_y)


@pytest.mark.parametrize("seed", [200, 201, 202])
def test_a_shift_that_cannot_be_fitted_leaves_no_step_behind(seed):
    # A true step of (30, 60) under texture of sd 3 and noise of 25: the candidate step is found
    # but too few bins rise above the noise to fit the rest, so the shift is unknown and so is
    # the step.
    x, y = _power_law_pair(256, 1.0, 3, 25, (30, 60), seed)
    pair = pair_images(from_array(y, white=1.0), from_array(x, white=1.0))
    alignment = align(pair)
    assert alignment.x is None and alignment.y is None
    assert alignment.whole == (0, 0)
    assert alignment.details["whole_pixels_x"] == alignment.details["whole_pixels_y"] == 0
    assert alignment.spectra is not None and alignment.spectra.reference.shape == pair.shape
    r = {
        q.name: q
        for q in compare_module.compare(from_array(y, white=1.0), from_array(x, white=1.0))
    }
    assert r["difference_unrelated"].details["pixels"] == pair.shape[0] * pair.shape[1]


def test_a_ramp_cannot_tell_an_unmeasured_shift_from_an_offset_and_the_blind_spot_says_so():
    # Stripes along y over a ramp across x: the shift along x (6 pixels) cannot be measured, so
    # the picture is not moved along x, and 6 pixels of a ramp of 40 / 256 levels per pixel
    # (0.94 level) end up in the offset. This is the known limit the blind spot names.
    n = 256
    rg = np.random.default_rng(3)
    fy, phase = rg.uniform(0.02, 0.3, 30), rg.uniform(0, 2 * np.pi, 30)
    amp = fy**-0.5
    amp = 12 * amp / np.sqrt((amp**2).sum() / 2)

    def picture(sx, sy):
        rows = np.arange(n)[:, None] - sy
        stripes = (amp * np.cos(2 * np.pi * fy * rows[..., None] + phase)).sum(-1) * np.ones((1, n))
        return 128 + stripes + 40 * ((np.arange(n)[None, :] - sx) / n - 0.5)

    y = picture(6, 2) + 3 * np.random.default_rng(1).standard_normal((n, n))
    r = {
        q.name: q
        for q in compare_module.compare(
            from_array((y / 255).astype(np.float32), white=1.0),
            from_array((picture(0, 0) / 255).astype(np.float32), white=1.0),
        )
    }
    assert r["shift_x"].value is None and r["shift_y"].value == pytest.approx(2, abs=0.05)
    offset = r["offset"]
    assert offset.value is not None
    assert offset.value * 255 == pytest.approx(-6 * 40 / n, abs=3 * offset.spread * 255)
    spots = " ".join(offset.blind_spots)
    assert "a ramp across the picture cannot tell a shift from an offset" in spots
    assert "reliable" not in spots.lower() and "correct" not in spots.lower()
