"""The pictures are said to lie on each other: `aligned=True` and `--aligned`.

The shift is still measured and reported. Every reading after it is made at a shift of exactly 0,
so very smooth pictures and parallel bands give their stray pixels and patterns against the
reference too. The check `lined_up_as_said` is the safety net: it fails when the measured shift
says otherwise. Every expected value is planted: the strays, the wave, the gain, the noise and
the shifts are put into the pictures, and none is read back from the code.
"""

import json
import math

import numpy as np
import pytest
from test_bands import across_of, field
from test_compare import noisy, scene, smooth_wallpaper

from noise_analyzer import analyze_pairs, from_array
from noise_analyzer.checks import CHECKS
from noise_analyzer.cli import aligned_line, main
from noise_analyzer.compare import (
    LINED_UP_SCATTERS,
    LINED_UP_SHIFT,
    Alignment,
    _lined_up_check,
    align,
    compare,
    compare_all,
    comparison_block,
    map_block,
    pair_images,
)
from noise_analyzer.result import Check

SHAPE = (256, 256)
NOISE = 2.0
NAME = "lined_up_as_said"
# The readings that come after the shift, and so carry the check.
AFTER_THE_SHIFT = (
    "gain",
    "offset",
    "added_noise",
    "detail_kept_half",
    "unrelated_noise",
    "difference_brightness",
    "difference_detail",
    "difference_unrelated",
    "stray_pixels_added",
    "periodic_peaks_added",
)
PERIOD, ANGLE = 11.0, 20.0


def scenes():
    """The three kinds of picture: bands at 30 degrees, a very smooth picture, an ordinary scene."""
    return {
        "bands": field(30, (0, 0), 1, SHAPE),
        "smooth": smooth_wallpaper(0, SHAPE) / 255,
        "ordinary": scene(SHAPE, seed=1),
    }


def images(y, x):
    return from_array(y, transfer="srgb"), from_array(x, transfer="srgb")


def read(y, x, aligned):
    return {r.name: r for r in compare(*images(y, x), aligned=aligned)}


def failed(result):
    return {c.name for c in result.checks if not c.passed}


def named(result, name):
    return [c for c in result.checks if c.name == name]


def wave(amplitude_levels):
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    f = 1.0 / PERIOD
    phase = (
        2 * np.pi * f * (math.cos(math.radians(ANGLE)) * xx + math.sin(math.radians(ANGLE)) * yy)
    )
    return amplitude_levels / 255 * np.cos(phase + 0.4)


def wrong_pixels(count=40, levels=40.0):
    """The places of `count` pixels, clear of the border, and the amount added to them."""
    rng = np.random.default_rng(1)
    cells = rng.choice((SHAPE[0] - 40) * (SHAPE[1] - 40), count, replace=False)
    width = SHAPE[1] - 40
    return {(int(c) // width + 20, int(c) % width + 20) for c in cells}, levels / 255


# ---------- the point of the option: readings that need a shift of 0 ----------


@pytest.mark.parametrize("kind", ["bands", "smooth", "ordinary"])
def test_lined_up_pictures_give_their_strays_their_waves_gain_and_noise(kind):
    x = scenes()[kind]
    base = noisy(x, NOISE, 9)
    places, amount = wrong_pixels()
    rows, cols = zip(*places, strict=True)
    with_strays = base.copy()
    with_strays[list(rows), list(cols)] += amount
    both = compare_all(*images(with_strays, x), aligned=True)
    strays = both.difference_map.strays
    seen = set(zip(strays.ys.tolist(), strays.xs.tolist(), strict=True))
    assert places <= seen and len(seen) <= len(places) + 2
    result = next(r for r in both.results if r.name == "stray_pixels_added")
    assert result.value is not None and named(result, NAME)[0].passed
    assert result.checks_passed

    waved = compare_all(*images(base + wave(2.0), x), aligned=True)
    patterns = waved.difference_map.waves.patterns
    assert len(patterns) >= 1
    assert 1 / patterns[0].period == pytest.approx(1 / PERIOD, rel=0.03)
    assert patterns[0].direction == pytest.approx(ANGLE, abs=2.0)

    r = read(1.1 * x + noisy(np.zeros(SHAPE), NOISE, 9), x, True)
    assert abs(r["gain"].value - 1.1) <= 4 * r["gain"].spread
    assert r["added_noise"].value == pytest.approx(NOISE / 255, rel=0.05)
    for name, reading in r.items():
        for check in named(reading, NAME):
            assert check.passed, (name, check.note)


@pytest.mark.parametrize("kind", ["bands", "smooth"])
def test_without_the_option_bands_and_a_very_smooth_picture_give_none_of_them(kind):
    x = scenes()[kind]
    places, amount = wrong_pixels()
    rows, cols = zip(*places, strict=True)
    y = noisy(x, NOISE, 9) + wave(2.0)
    y[list(rows), list(cols)] += amount
    r = read(y, x, False)
    for name in ("stray_pixels_added", "periodic_peaks_added"):
        assert not r[name].checks_passed, name
    if kind == "smooth":
        assert r["gain"].value is None
    assert r["shift_x"].value is None and r["shift_y"].value is None


# ---------- the safety net ----------


def moved_pair(shift):
    """(y, x): the ordinary scene moved by `shift` (x, y), exactly, with noise of NOISE levels."""
    return noisy(scene(SHAPE, seed=1, shift=shift), NOISE, 9), scene(SHAPE, seed=1)


@pytest.mark.parametrize("shift", [(2.0, 0.0), (0.3, 0.0), (0.0, -0.3)])
def test_a_scene_that_was_moved_fails_the_check_on_every_reading_after_the_shift(shift):
    y, x = moved_pair(shift)
    r = read(y, x, True)
    largest = max(abs(v) for v in shift)
    for name in AFTER_THE_SHIFT:
        (check,) = named(r[name], NAME)
        assert not check.passed, name
        assert check.value == pytest.approx(largest, abs=0.02)
        assert NAME in r[name].may_be_wrong, name
        assert "measured shift says they do not" in check.note
    for name in ("shift_x", "shift_y", "difference_mean", "difference_rms"):
        assert not named(r[name], NAME), name


def test_a_shift_just_under_the_limit_passes_and_one_just_over_fails():
    just_under = read(*moved_pair((LINED_UP_SHIFT * 0.4, 0.0)), True)
    just_over = read(*moved_pair((LINED_UP_SHIFT * 2.0, 0.0)), True)
    for name in AFTER_THE_SHIFT:
        assert named(just_under[name], NAME)[0].passed, name
        assert not named(just_over[name], NAME)[0].passed, name


def test_bands_that_moved_across_fail_and_bands_that_moved_along_themselves_pass():
    x = field(30, (0, 0), 1, SHAPE)
    unit = across_of(30)
    across = noisy(field(30, unit, 1, SHAPE), NOISE, 9)
    r = read(across, x, True)
    assert r["shift_x"].value is None and r["shift_x"].details["shift_across"] == pytest.approx(
        1.0, abs=0.02
    )
    for name in AFTER_THE_SHIFT:
        (check,) = named(r[name], NAME)
        assert not check.passed and check.value == pytest.approx(1.0, abs=0.02), name
        assert NAME in r[name].may_be_wrong
    # along the bands: a step of 5 pixels that the pictures cannot see
    along = noisy(field(30, (-5 * unit[1], 5 * unit[0]), 1, SHAPE), NOISE, 9)
    r = read(along, x, True)
    for name in AFTER_THE_SHIFT:
        (check,) = named(r[name], NAME)
        assert check.passed, name
        assert check.value == pytest.approx(0.0, abs=0.02)
        assert "changes nothing" in check.note and "across the parallel bands" in check.note


def test_two_unrelated_pictures_fail_the_check():
    r = read(noisy(scene(SHAPE, seed=7), NOISE, 9), scene(SHAPE, seed=1), True)
    for name in AFTER_THE_SHIFT:
        (check,) = named(r[name], NAME)
        assert not check.passed, name
        assert "does not follow the reference" in check.note
        assert NAME in r[name].may_be_wrong


def test_a_picture_too_smooth_to_measure_passes_and_says_that_it_could_not_be_checked():
    x = scenes()["smooth"]
    r = read(noisy(x, NOISE, 9), x, True)
    assert r["shift_x"].value is None
    for name in AFTER_THE_SHIFT:
        (check,) = named(r[name], NAME)
        assert check.passed and check.value is None, name
        assert check.note.startswith("the pictures were said to lie on each other; could not")
        assert "could not be checked here" in check.note


# The rule itself, on alignments made by hand: the limit is 0.05 pixel plus 3 of the scatter.
def by_hand(x=None, y=None, sx=None, sy=None, details=None, plane=()):
    return Alignment(
        x, y, sx, sy, (0, 0), 0, None, (), (), None, details or {}, tuple(plane), None, None
    )


@pytest.mark.parametrize(
    "alignment, passes",
    [
        (by_hand(0.04, -0.04, 0.0, 0.0), True),
        (by_hand(0.06, 0.0, 0.0, 0.0), False),
        (by_hand(0.0, -0.06, 0.0, 0.0), False),
        # the scatter widens the limit: 0.05 + 3 x 0.1 = 0.35
        (by_hand(0.3, 0.0, 0.1, 0.1), True),
        (by_hand(0.4, 0.0, 0.1, 0.1), False),
        # a shift that was measured on one axis only is judged on that axis
        (by_hand(0.0, None, 0.01, None), True),
        (by_hand(None, 0.5, None, 0.01), False),
        # parallel bands: only the movement across is judged, with its own scatter
        (by_hand(details={"shift_across": 0.2, "shift_across_spread": 0.1}), True),
        (by_hand(details={"shift_across": 0.4, "shift_across_spread": 0.1}), False),
        (by_hand(details={"shift_across": -0.4, "shift_across_spread": 0.1}), False),
    ],
)
def test_the_limit_is_a_twentieth_of_a_pixel_and_three_scatters(alignment, passes):
    assert LINED_UP_SHIFT == 0.05 and LINED_UP_SCATTERS == 3.0
    check = _lined_up_check(alignment)
    assert check.name == NAME and check.passed is passes


def test_the_value_is_the_largest_measured_size_and_none_when_nothing_was_measured():
    assert _lined_up_check(by_hand(0.01, -0.03, 0.0, 0.0)).value == pytest.approx(0.03)
    assert _lined_up_check(
        by_hand(details={"shift_across": -0.4, "shift_across_spread": 0.0})
    ).value == pytest.approx(0.4)
    nothing = _lined_up_check(by_hand())
    assert nothing.passed and nothing.value is None and "could not be checked here" in nothing.note


def test_pictures_that_do_not_correlate_fail_even_with_no_shift_measured():
    low = Check("pictures_correlate", False, "x", 0.1)
    unread = Check("pictures_correlate", False, "x", None)
    fine = Check("pictures_correlate", True, "x", 0.9)
    assert not _lined_up_check(by_hand(plane=[low])).passed
    assert not _lined_up_check(by_hand(0.0, 0.0, 0.0, 0.0, plane=[low])).passed
    assert _lined_up_check(by_hand(plane=[unread])).passed
    assert _lined_up_check(by_hand(0.0, 0.0, 0.0, 0.0, plane=[fine])).passed


def test_the_check_is_in_the_table_as_wrong_with_a_plain_sentence():
    info = CHECKS[NAME]
    assert info.kind == "wrong" and "lie on each other" in info.plain


# ---------- what the readers see ----------


def test_the_readers_use_a_shift_of_exactly_zero_on_the_uncropped_pictures_and_shift_x_stays():
    y, x = moved_pair((2.0, 0.0))
    pair = pair_images(*images(y, x))
    lined = align(pair, aligned=True)
    assert (lined.x, lined.y, lined.read_x, lined.read_y) == (0.0, 0.0, 0.0, 0.0)
    assert lined.whole == (0, 0) and lined.across_step is None
    assert lined.spectra.shape == pair.shape
    assert lined.measured.x == pytest.approx(2.0, abs=0.02) and lined.measured.whole == (0, 2)
    plain = {r.name: r for r in compare(*images(y, x))}
    aligned = read(y, x, True)
    for name in ("shift_x", "shift_y"):
        assert aligned[name].to_dict() == plain[name].to_dict()
    assert aligned["shift_x"].value == pytest.approx(2.0, abs=0.02)


def test_the_plane_checks_of_the_measured_shift_are_not_carried_into_the_readings():
    y, x = moved_pair((0.3, 0.0))
    plain = {r.name: r for r in compare(*images(y, x))}
    assert {"plane_fits", "pictures_correlate"} <= {c.name for c in plain["gain"].checks}
    aligned = read(y, x, True)
    for name in AFTER_THE_SHIFT:
        assert not {"plane_fits", "pictures_correlate"} & {c.name for c in aligned[name].checks}


def test_the_checks_that_ask_for_a_known_shift_pass_with_a_note_that_it_was_said():
    x = scenes()["smooth"]
    r = read(noisy(x, NOISE, 9), x, True)
    for name, check in (
        ("gain", "shift_known"),
        ("detail_kept_half", "shift_known"),
        ("unrelated_noise", "shift_known"),
        ("difference_unrelated", "shift_measured"),
        ("stray_pixels_added", "shift_measured"),
    ):
        got = named(r[name], check)
        if got:
            assert got[0].passed and "said to lie on each other" in got[0].note, (name, check)
    assert named(r["gain"], "shift_known") and named(r["difference_unrelated"], "shift_measured")


def test_nothing_is_resampled_or_cropped_with_the_option():
    x = scenes()["ordinary"]
    both = compare_all(*images(noisy(x, NOISE, 9), x), aligned=True)
    block = map_block(both.difference_map, both.pair)
    result = next(r for r in both.results if r.name == "difference_unrelated")
    assert result.details["resampling_margin_pixels"] == 0
    assert result.details["resampling"].endswith("no axis")
    assert block["tile_rows"][0] == 0 and block["tile_columns"][0] == 0
    assert result.details["pixels"] == x.size


# ---------- without the option nothing moves ----------


def test_leaving_the_option_out_and_saying_false_give_equal_reports():
    for kind in ("bands", "smooth", "ordinary"):
        x = scenes()[kind]
        y = noisy(x, NOISE, 9)
        left_out = compare_all(*images(y, x))
        said_false = compare_all(*images(y, x), aligned=False)
        assert json.dumps([r.to_dict() for r in left_out.results], sort_keys=True) == json.dumps(
            [r.to_dict() for r in said_false.results], sort_keys=True
        )
        block = comparison_block(images(y, x)[1], left_out.results)
        assert block == comparison_block(images(y, x)[1], said_false.results, aligned=False)
        assert "aligned_by_the_user" not in block and left_out.measured is None
        assert not any(NAME == c.name for r in left_out.results for c in r.checks)


# ---------- the command and the report ----------


def files(tmp_path, y, x):
    np.save(tmp_path / "t.npy", np.clip(np.rint(y * 255), 0, 255).astype(np.uint8))
    np.save(tmp_path / "r.npy", np.clip(np.rint(x * 255), 0, 255).astype(np.uint8))
    return str(tmp_path / "t.npy"), str(tmp_path / "r.npy")


def test_the_option_needs_a_reference(tmp_path, capsys):
    test, _ = files(tmp_path, *moved_pair((0.0, 0.0)))
    with pytest.raises(SystemExit) as stop:
        main([test, "--aligned"])
    assert stop.value.code == 2
    assert "--aligned needs --reference" in capsys.readouterr().err


def test_the_command_says_the_pictures_were_taken_as_lined_up_and_the_report_says_so(
    tmp_path, capsys
):
    test, reference = files(tmp_path, *moved_pair((0.0, 0.0)))
    out = tmp_path / "report.json"
    assert main([test, "--reference", reference, "--aligned", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    (line,) = [ln for ln in text.splitlines() if "taken as lying on each other" in ln]
    assert "as you said" in line and "measured shift is x" in line and "y" in line
    assert text.index("compared with") < text.index(line) < text.index("shift_x")
    report = json.loads(out.read_text())
    assert report["comparison"]["aligned_by_the_user"] is True
    names = [r["name"] for r in report["comparison"]["results"]]
    assert NAME in [
        c["name"] for c in report["comparison"]["results"][names.index("gain")]["checks"]
    ]
    # without the option there is no line and no entry
    assert main([test, "--reference", reference, "--out", str(out)]) == 0
    assert "lying on each other" not in capsys.readouterr().out
    assert "aligned_by_the_user" not in json.loads(out.read_text())["comparison"]


def test_the_command_names_the_check_when_the_pictures_are_not_lined_up(tmp_path, capsys):
    test, reference = files(tmp_path, *moved_pair((2.0, 0.0)))
    assert main([test, "--reference", reference, "--aligned"]) == 0
    text = capsys.readouterr().out
    assert "the measured shift is x 2" in text
    assert (
        "the pictures were said to lie on each other, but the measured shift says they do not"
        in text
    )
    assert "gain: the pictures were said to lie on each other" in text


def test_the_pairs_of_a_call_are_read_as_the_single_calls_read_them():
    pairs = []
    for kind in ("bands", "smooth", "ordinary"):
        x = scenes()[kind]
        pairs.append((noisy(x, NOISE, 9), x))
    pairs.append((noisy(scenes()["ordinary"], NOISE, 9), None))
    got = list(analyze_pairs(pairs, transfer="srgb", aligned=True))
    assert [g.error for g in got] == [None] * 4
    for index, (test, reference) in enumerate(pairs[:3]):
        image, other = images(test, reference)
        single = compare_all(image, other, aligned=True)
        block = comparison_block(
            other,
            single.results,
            single.curve,
            map_block(single.difference_map, single.pair),
            True,
        )
        report = got[index].report["comparison"]
        assert report["aligned_by_the_user"] is True
        assert report["results"] == block["results"]
        assert report["difference_map"] == block["difference_map"]
        assert report["detail_curve"] == block["detail_curve"]
    assert "comparison" not in got[3].report
    plain = next(analyze_pairs(pairs[:1], transfer="srgb"))
    assert "aligned_by_the_user" not in plain.report["comparison"]


# ---------- the reference's own rounding ----------

ROUNDING = "reference_finer_than_its_steps"


def smooth_levels(spread, seed=0):
    """A very smooth picture in levels of 255: a sum of swells with a spectrum falling as
    1 / f^4, `spread` levels of standard deviation around 110.3."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(SHAPE[0])[:, None], np.fft.fftfreq(SHAPE[1])[None])
    f[0, 0] = 1
    swell = np.fft.ifft2(np.fft.fft2(rng.standard_normal(SHAPE)) * f**-4.0).real
    return 110.3 + spread * (swell - swell.mean()) / swell.std()


def rounding_pair(levels, gain, as_floats):
    """(y, x): x is the scene in 8 bits, or as exact floats; y is gain x plus noise as floats."""
    y = (gain * levels + NOISE * np.random.default_rng(5).standard_normal(SHAPE)) / 255
    x = levels / 255 if as_floats else np.rint(levels).astype(np.uint8)
    return y, x


def two(result):
    return {c.name: c for c in result.checks}[ROUNDING]


# 0.02: the rounding's power over the reference's, in the band the gain is read from, pulls the
# gain by about that share. Planted, the share was 0.34, 0.11, 0.014 and 0.0013 for a spread of
# 0.5, 1, 3 and 10 levels, which read gains of 0.667, 0.927, 0.999 and 1.001 for a planted 1; a
# gain that is off by more than two of its scatters (0.03 to 0.05 here) is where the check must
# fail, and 0.02 lies between 0.11 and 0.014.
@pytest.mark.parametrize("gain", [1.0, 1.1])
@pytest.mark.parametrize("spread", [0.2, 0.5, 1.0])
def test_a_reference_flatter_than_a_level_or_so_is_not_trusted_for_the_gain(spread, gain):
    y, x = rounding_pair(smooth_levels(spread), gain, as_floats=False)
    for aligned in (False, True):
        r = read(y, x, aligned)
        for name in ("gain", "offset"):
            check = two(r[name])
            assert not check.passed and check.value > 0.02, (aligned, name)
            assert ROUNDING in r[name].may_be_wrong
    if spread >= 0.5:
        r = read(y, x, True)
        assert r["gain"].value < gain - 2 * r["gain"].spread


@pytest.mark.parametrize("gain", [1.0, 1.1])
@pytest.mark.parametrize("spread", [0.2, 0.5, 1.0])
def test_the_same_smooth_pictures_as_floats_pass_and_read_the_gain_right(spread, gain):
    y, x = rounding_pair(smooth_levels(spread), gain, as_floats=True)
    r = read(y, x, True)
    for name in ("gain", "offset"):
        check = two(r[name])
        assert check.passed and check.value is None and "no stored step" in check.note
    if spread >= 0.5:
        assert abs(r["gain"].value - gain) <= 4 * r["gain"].spread


@pytest.mark.parametrize("gain", [1.0, 1.1])
def test_a_smooth_picture_of_ten_levels_and_an_ordinary_scene_pass_in_8_bits(gain):
    for levels in (smooth_levels(10.0), 255 * scene(SHAPE, seed=1)):
        y, x = rounding_pair(levels, gain, as_floats=False)
        for aligned in (False, True):
            r = read(y, x, aligned)
            for name in ("gain", "offset"):
                assert two(r[name]).passed and two(r[name]).value < 0.02, (aligned, name)
        r = read(y, x, True)
        assert abs(r["gain"].value - gain) <= 4 * r["gain"].spread


def test_the_check_of_the_rounding_is_in_the_table_as_wrong():
    assert CHECKS[ROUNDING].kind == "wrong" and "rounding" in CHECKS[ROUNDING].plain


def test_the_line_says_in_words_that_the_word_could_not_be_checked_when_no_shift_was_measured():
    line = aligned_line(by_hand())
    assert line.endswith("no shift could be measured, so your word could not be checked")
    assert "measured shift is x 0.5, y -0.25 pixels" in aligned_line(by_hand(0.5, -0.25))
