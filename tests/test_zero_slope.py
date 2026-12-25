"""The median of a mixture of variances in a bin of the noise curve: a row that is mostly at the
floor once made the Newton step leave the positive axis and divide by a slope of 0, so
noise_gain and read_noise became nan and the report could not be written."""

import json
import math
import warnings
from statistics import NormalDist

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import brightness as brightness_module
from noise_analyzer import from_array
from noise_analyzer.brightness import brightness_readings, fit_line, median_ratio, read_curve
from noise_analyzer.cli import main
from noise_analyzer.localmap import analyze_local

Z75 = NormalDist().inv_cdf(0.75)


def weave(n):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    t = 2 * math.pi
    return (
        128
        + 22 * np.cos(t * (x / 4 + y / 5))
        + 16 * np.cos(t * (x / 3.2 - y / 6.4))
        + 12 * np.cos(t * (y / 3.6))
    )


def weave_picture(sigma, seed):
    y = weave(200) + sigma * np.random.default_rng(seed).standard_normal((200, 200))
    return np.clip(np.rint(y), 0, 255)


def mixture_median(variances):
    """The median of |Z| over blocks of these variances, by bisection of mean erf = 1/2."""
    low, high = 0.0, 10 * math.sqrt(max(variances))
    for _ in range(200):
        mid = (low + high) / 2
        value = np.mean([math.erf(mid / math.sqrt(2 * f)) for f in variances]) - 0.5
        low, high = (mid, high) if value < 0 else (low, mid)
    return (low + high) / 2


def test_a_row_of_mostly_floor_variances_gives_the_root_and_not_nan():
    # the row that broke it: 52 of 64 blocks at the floor of 1e-6 and the rest up to 0.09, so the
    # root of the mixture lies far under the start and Newton's first step left the positive axis
    rng = np.random.default_rng(1)
    row = np.concatenate([np.full(52, 1e-6), rng.uniform(0.001, 0.0936, 12)])
    ratio = median_ratio(row[None, :])[0]
    assert 0 < ratio < 1
    root = mixture_median(list(row))
    assert (root / Z75) ** 2 / row.mean() == pytest.approx(ratio, rel=1e-9)
    # every row of a bin matrix is worked out, one that settles and one that did not
    rows = np.vstack([row, np.linspace(1, 4, 64), np.linspace(1e-6, 100, 64)])
    got = median_ratio(rows)
    for r, f in zip(got, rows, strict=True):
        assert (mixture_median(list(f)) / Z75) ** 2 / f.mean() == pytest.approx(r, rel=1e-9)


def test_an_ordinary_row_reads_as_it_did():
    # a row of unequal variances, as a bin of an ordinary picture has: the fixed number of
    # Newton steps and the bracketed ones reach the same root within 1e-9
    f = np.linspace(2.0, 5.0, 64)[None, :]
    assert (mixture_median(list(f[0])) / Z75) ** 2 / f.mean() == pytest.approx(
        median_ratio(f)[0], rel=1e-9
    )
    assert median_ratio(np.full((1, 8), 3.0))[0] == 1.0


def test_a_line_that_cannot_be_fitted_is_none_and_not_nan():
    x = np.linspace(10, 200, 20)
    v = 0.5 * x + 2
    n = np.full(20, 5000.0)
    assert fit_line(x, v, n) is not None
    bad = v.copy()
    bad[3] = np.nan
    assert fit_line(x, bad, n) is None


def test_a_fit_that_gives_none_gives_no_value_and_a_failed_check_that_says_why(monkeypatch):
    image = from_array(weave_picture(5, 3), transfer="linear", white=255.0)
    local = analyze_local(image)
    curve = read_curve(image, local)
    monkeypatch.setattr(brightness_module, "fit_line", lambda *a, **k: None)
    gain, read = brightness_readings(curve, image)
    assert gain.value is None and read.value is None
    failed = [c for c in gain.checks if not c.passed]
    assert failed[-1].name == "line_fitted" and "singular or not finite" in failed[-1].note


@pytest.mark.parametrize("sigma", [1, 2, 5, 10])
def test_the_pages_weave_gives_a_finite_value_or_none_never_nan_and_no_warning(sigma):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in range(25):
            image = from_array(weave_picture(sigma, seed), transfer="linear", white=255.0)
            curve = read_curve(image, analyze_local(image))
            for result in brightness_readings(curve, image):
                assert result.value is None or math.isfinite(result.value), (sigma, seed)
                assert result.spread is None or math.isfinite(result.spread), (sigma, seed)
                if result.value is None:
                    assert any(not c.passed for c in result.checks), (sigma, seed)


def test_the_command_writes_the_report_for_the_weave_that_ended_it_before(tmp_path, capsys):
    Image.fromarray(weave_picture(5, 3).astype(np.uint8)).save(tmp_path / "weave.png")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        status = main(
            [str(tmp_path / "weave.png"), "--transfer", "linear", "--out", str(tmp_path / "w.json")]
        )
    assert status == 0
    report = json.loads((tmp_path / "w.json").read_text())
    names = {r["name"]: r for r in report["results"]}
    for key in ("noise_gain", "read_noise"):
        assert names[key]["value"] is None or math.isfinite(names[key]["value"])
