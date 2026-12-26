"""The table of readings: which can steer a model and which can only judge, and why.

The classification is the owner's, and the maths of each reading was checked against it: a
steering reading must be a smooth function of the test picture's pixels, which is tested here by
its second difference (a smooth function leaves almost nothing there, a count or a search does
not); a judging reading has a stated reason that a test can show for the ones that can be.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from test_compare import noisy, scene

from noise_analyzer import analyze, from_array
from noise_analyzer.cli import main
from noise_analyzer.compare import compare_all
from noise_analyzer.readings import READINGS
from noise_analyzer.report import build_report

STEER = {"difference_rms", "difference_brightness", "difference_detail", "difference_unrelated"}


def test_the_four_sums_of_squares_can_steer_and_every_other_reading_only_judges():
    assert {n for n, r in READINGS.items() if r.use == "steer"} == STEER
    assert {n for n, r in READINGS.items() if r.use == "judge"} == set(READINGS) - STEER
    assert set(READINGS) >= {"difference_mean", "noise_level", "added_noise", "clipped_fraction"}


def test_every_reading_gives_one_plain_sentence_of_reason():
    for name, entry in READINGS.items():
        reason = entry.reason
        assert reason and reason == reason.strip() and "\n" not in reason, name
        assert not reason.endswith(".") and len(reason.split()) >= 6, name
        words = reason.lower()
        assert "reliable" not in words and "correct" not in words, name
    # The three parts of the map say why they steer only together.
    assert "together" in READINGS["difference_detail"].reason


def test_the_report_carries_version_use_and_reason_for_every_reading(tmp_path):
    x = scene((128, 128), seed=3)
    a, b = from_array(noisy(x, 3, 1), transfer="srgb"), from_array(x, transfer="srgb")
    results = [*analyze(a), *compare_all(a, b).results]
    report = build_report(a, results)
    for r in report["results"]:
        entry = READINGS[r["name"]]
        assert (r["version"], r["use"], r["use_reason"]) == (entry.version, entry.use, entry.reason)
    json.dumps(report, allow_nan=False)


def test_the_printed_lines_leave_out_version_use_and_reason(tmp_path, capsys):
    from PIL import Image

    x = scene((128, 128), seed=3)
    for name, values in (("t.png", noisy(x, 3, 1)), ("r.png", x)):
        Image.fromarray(np.clip(np.rint(values * 255), 1, 254).astype(np.uint8)).save(
            tmp_path / name
        )
    assert main([str(tmp_path / "t.png"), "--reference", str(tmp_path / "r.png")]) == 0
    out = capsys.readouterr().out
    assert "difference_rms" in out
    for word in ("version", "steer", "judge", " use"):
        assert word not in out


def test_the_module_text_and_the_plan_say_that_a_score_used_for_training_cannot_judge():
    sentence = "A score used to train a model can no longer judge that model fairly"
    import noise_analyzer.readings as readings

    assert sentence in " ".join((readings.__doc__ or "").split())
    plan = Path(__file__).parent.parent / "docs" / "plan.md"
    assert sentence in " ".join(plan.read_text(encoding="utf-8").split())


# ---------- the maths behind the classification ----------


def _second_difference_is_small(f, y, direction, step):
    """True when f along y + t * direction has a second difference far below its first."""
    low, mid, high = (f(y + t * direction) for t in (-step, 0.0, step))
    first = abs(high - low) / 2
    second = abs(high + low - 2 * mid)
    return first > 0 and second < 0.01 * first


def _readings(y, x):
    a, b = from_array(y, transfer="srgb"), from_array(x, transfer="srgb")
    return {r.name: r.value for r in compare_all(a, b).results}


@pytest.mark.parametrize("name", sorted(STEER))
def test_a_steering_reading_is_smooth_in_the_pixels_of_the_test_picture(name):
    # Move the test picture a little toward its reference and a little away: for a smooth
    # sum of squares the second difference is a hundredth of the first or less (for the plain
    # rms squared it is exactly the step itself, 0.2%). The root is smooth away from 0.
    x = scene((128, 128), seed=3)
    y = noisy(0.9 * x + 0.01, 4, 2)
    direction = y - (0.9 * x + 0.01)  # the noise: moving along it scales the difference
    assert _second_difference_is_small(lambda v: _readings(v, x)[name] ** 2, y, -direction, 0.002)


def test_a_count_has_no_slope_a_blank_picture_scores_best_and_a_wrong_picture_can_have_mean_0():
    x = scene((128, 128), seed=3)
    y = np.clip(noisy(x, 3, 1) + 0.6, 0, 1)  # many pixels at the upper limit
    a = from_array(y, transfer="srgb")
    clipped = analyze(a)[1].value
    nudged = analyze(from_array(np.clip(y + 1e-9, 0, 1), transfer="srgb"))[1].value
    assert clipped and nudged == clipped  # a tiny change of every pixel moves the count by nothing
    blank = analyze(from_array(np.full((128, 128), 0.5), transfer="srgb"))[0]
    noisy_level = analyze(from_array(noisy(x, 3, 1), transfer="srgb"))[0]
    assert (blank.value or 0.0) <= noisy_level.value
    wrong = scene((128, 128), seed=9)
    wrong = wrong - wrong.mean() + x.mean()  # nothing like x, yet the same mean
    mean = {
        r.name: r.value
        for r in compare_all(
            from_array(wrong, transfer="srgb"), from_array(x, transfer="srgb")
        ).results
    }
    assert abs(mean["difference_mean"]) < 1e-9 and mean["difference_rms"] > 0.05


def test_the_version_numbers_are_whole_numbers_from_one():
    assert all(isinstance(r.version, int) and r.version >= 1 for r in READINGS.values())


def test_a_median_does_not_feel_a_few_wild_pixels_but_a_sum_of_squares_does():
    x = scene((128, 128), seed=3)
    y = noisy(x, 4, 2)
    spiked = y.copy()
    spiked.flat[np.random.default_rng(1).choice(y.size, y.size // 100, replace=False)] += 0.3
    level = [analyze(from_array(v, transfer="srgb"))[0].value for v in (y, spiked)]
    rms = [_readings(v, x)["difference_rms"] for v in (y, spiked)]
    # 1% of the pixels touch about 4% of the 2 x 2 blocks, so the median moves a little (4.9%).
    assert abs(level[1] / level[0] - 1) < 0.06
    assert rms[1] / rms[0] > 1.5


# ---- a reading with no value has a failed check that says why -------------------------------

# Having no value is itself the finding: the curve never falls through one half.
NO_VALUE_IS_THE_FINDING = {"detail_kept_half"}


def _bare_pictures():
    rng = np.random.default_rng(1)
    yield "1 x 40", np.linspace(0, 255, 40)[None, :].astype(np.uint8)
    yield "1 x 1", np.full((1, 1), 7, np.uint8)
    yield "flat", np.full((64, 64), 100, np.uint8)
    yield "all at white", np.full((64, 64), 255, np.uint8)
    yield "all at black", np.zeros((64, 64), np.uint8)
    yield "all invalid", np.full((64, 64), np.nan)
    yield "noise", rng.integers(0, 255, (64, 64)).astype(np.uint8)


@pytest.mark.parametrize(("name", "pixels"), list(_bare_pictures()), ids=lambda v: str(v)[:12])
def test_a_reading_without_a_value_has_a_failed_check_except_where_no_value_is_the_finding(
    name, pixels
):
    from noise_analyzer import from_array
    from noise_analyzer.compare import compare_all
    from noise_analyzer.report import analyze_all

    def make():
        return from_array(pixels, transfer="linear", white=255.0)

    results = [*analyze_all(make()).results, *compare_all(make(), make()).results]
    assert results
    for r in results:
        if r.value is None and r.name not in NO_VALUE_IS_THE_FINDING:
            assert any(not c.passed for c in r.checks), (name, r.name)


def test_the_command_does_not_say_all_checks_passed_for_a_reading_with_no_value(tmp_path, capsys):
    from noise_analyzer.cli import main

    np.save(tmp_path / "t.npy", np.linspace(0, 255, 40)[None, :])
    assert main([str(tmp_path / "t.npy"), "--transfer", "linear", "--white", "255"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for name in ("noise_unevenness", "noise_gain", "read_noise"):
        line = next(s for s in lines if s.strip().startswith(f"{name}:"))
        assert "no reading" in line and "all checks passed" not in line
        assert "[not measured: " in line and "may be wrong" not in line
