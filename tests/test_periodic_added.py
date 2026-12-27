"""Repeating patterns that the test picture added to its reference: `periodic_peaks_added`.

The reading searches the aligned difference y - g x_s - b, where the scene of the reference is
mostly gone, with both searches of `periodic`. Expected values come from the planted stripe: its
period, direction and amplitude.
"""

import json
import math

import numpy as np
import pytest

from noise_analyzer import from_array
from noise_analyzer.cli import main
from noise_analyzer.compare import ACROSS_ONLY, compare_all, map_block
from noise_analyzer.periodic import Waves
from noise_analyzer.readings import READINGS

PERIOD, ANGLE = 17.0, 30.0
NAME = "periodic_peaks_added"


def detail_scene(shape=(192, 256), seed=3, discs=70):
    """A reference with a lot of detail: hard-edged discs and fine texture, in 8-bit steps."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pixels = np.full(shape, 128.0) + 5 * g.standard_normal(shape)
    for _ in range(discs):
        cx, cy, r = g.uniform(0, shape[1]), g.uniform(0, shape[0]), g.uniform(3, 14)
        pixels[np.hypot(xx - cx, yy - cy) < r] += g.choice([-1, 1]) * g.uniform(0.4, 1) * 70.0
    return pixels


def stripe(shape, amplitude, period=PERIOD, angle=ANGLE):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    f = 1.0 / period
    phase = (
        2
        * np.pi
        * (f * math.cos(math.radians(angle)) * xx + f * math.sin(math.radians(angle)) * yy)
    )
    return amplitude * np.cos(phase + 0.4)


def eight_bit(values):
    return np.clip(np.rint(values), 1, 254).astype(np.uint8)


def pair(amplitude, seed=3, noise=2.0, shape=(192, 256)):
    """(test, reference): the test is the reference with noise and a stripe added."""
    scene = detail_scene(shape, seed)
    rg = np.random.default_rng(seed + 100)
    test = scene + noise * rg.standard_normal(shape) + stripe(shape, amplitude)
    return eight_bit(test), eight_bit(scene)


def compared(amplitude, **kw):
    test, reference = pair(amplitude, **kw)
    return compare_all(from_array(test, transfer="srgb"), from_array(reference, transfer="srgb"))


def reading(both):
    return next(r for r in both.results if r.name == NAME)


def check(result, name):
    return next(c for c in result.checks if c.name == name)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_a_stripe_the_test_picture_added_is_found_in_the_aligned_difference_over_much_detail(seed):
    both = compared(3.0, seed=seed)
    result = reading(both)
    found = both.difference_map.waves
    assert isinstance(found, Waves)
    assert result.value == found.count >= 1 and result.unit == "patterns"
    first = found.patterns[0]
    assert first.period == pytest.approx(PERIOD, rel=0.03)
    assert first.direction == pytest.approx(ANGLE, abs=2.0)
    # the amplitude is in fractions of full scale: 3 levels of 255
    assert first.amplitude * 255 == pytest.approx(3.0, abs=0.8)


def test_the_same_picture_without_a_stripe_has_no_added_pattern():
    both = compared(0.0)
    assert reading(both).value == 0 and both.difference_map.waves.count == 0


def test_the_reading_has_the_present_checks_the_scene_gone_check_and_the_periodic_ones():
    result = reading(compared(3.0))
    names = [c.name for c in result.checks]
    for wanted in (
        "shift_measured",
        "gain_known",
        "fine_detail_kept",
        "floor_exists",
        "bins_follow_the_noise_law",
        "no_strong_peak_turned_away",
    ):
        assert wanted in names, wanted
    part = next(r for r in compared(3.0).results if r.name == "difference_unrelated")
    assert names[: len(part.checks)] == [c.name for c in part.checks]
    assert result.version == 1 and result.use == "judge" and READINGS[NAME].version == 1


def test_lost_fine_detail_passes_the_scene_gone_check_when_no_pattern_is_found():
    scene = detail_scene()
    fy = np.fft.fftfreq(scene.shape[0])[:, None]
    fx = np.fft.rfftfreq(scene.shape[1])[None]
    soft = np.fft.irfft2(
        np.fft.rfft2(scene) * np.exp(-2 * (np.pi * 1.2) ** 2 * (fx**2 + fy**2)), s=scene.shape
    )
    g = np.random.default_rng(9)
    test = eight_bit(soft + 2.0 * g.standard_normal(scene.shape))
    both = compare_all(
        from_array(test, transfer="srgb"), from_array(eight_bit(scene), transfer="srgb")
    )
    # The check is milder than the one on stray_pixels_added: with no pattern found, the lost
    # detail added none, and the check says so (its failing cases are in test_periodic_reference).
    assert reading(both).value == 0
    detail = check(reading(both), "fine_detail_kept")
    assert detail.passed and "no pattern was found" in detail.note
    assert "fine_detail_kept" in " ".join(reading(both).blind_spots)


def test_when_the_shift_is_not_known_there_is_no_value_and_the_reason_is_said():
    g = np.random.default_rng(1)
    a = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    b = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    both = compare_all(from_array(a, transfer="srgb"), from_array(b, transfer="srgb"))
    if both.difference_map is None:
        pytest.skip("no map for these pictures")
    result = reading(both)
    assert not check(result, "shift_measured").passed
    assert result.value is None
    assert "shift" in str(result.details["reason"])
    assert both.difference_map.waves is None


def banded_pair(texture, period, shift=(3, 5), noise=2.0, bands=60.0):
    """Parallel bands of 43 pixels (30 degrees) with a fine texture of `period` across 120 degrees,
    the test picture moved by `shift` and noisy, the reference clean."""
    yy, xx = np.mgrid[:256, :320].astype(float)
    g = np.random.default_rng(5)

    def picture(dx, dy, sigma):
        x, y = xx - dx, yy - dy
        t, u = math.radians(30), math.radians(120)
        stripes = bands * np.sin(2 * np.pi * (x * math.cos(t) + y * math.sin(t)) / 43.0)
        weave = texture * np.sin(2 * np.pi * (x * math.cos(u) + y * math.sin(u)) / period)
        return 120 + stripes + weave + sigma * g.normal(size=x.shape)

    reference = picture(0, 0, 0.0)
    test = picture(*shift, noise)
    return eight_bit(test), eight_bit(reference)


def test_bands_with_only_the_movement_across_them_known_give_no_added_pattern_and_no_added_stray():
    # Only the movement across the bands is read, so the reference is moved by the shortest shift
    # that has it and the fine texture it has stays where it was: it would be listed as added
    test, reference = banded_pair(6.0, 3.0)
    both = compare_all(from_array(test, transfer="srgb"), from_array(reference, transfer="srgb"))
    by_name = {r.name: r for r in both.results}
    assert by_name["shift_x"].value is None and by_name["shift_x"].details["shift_across"]
    for name in (NAME, "stray_pixels_added"):
        result = by_name[name]
        assert result.value is None, name
        assert not check(result, "shift_measured").passed
        assert result.details["reason"] == ACROSS_ONLY
    assert both.difference_map is None or both.difference_map.waves is None


def test_the_same_bands_with_both_shifts_read_are_searched_as_before():
    test, reference = banded_pair(5.0, 6.1, noise=0.8)
    both = compare_all(from_array(test, transfer="srgb"), from_array(reference, transfer="srgb"))
    by_name = {r.name: r for r in both.results}
    assert by_name["shift_x"].value == pytest.approx(3.0, abs=0.05)
    assert by_name["shift_y"].value == pytest.approx(5.0, abs=0.05)
    assert check(by_name[NAME], "shift_measured").passed
    assert check(by_name["stray_pixels_added"], "shift_measured").passed


def test_the_report_has_the_block_the_reading_and_the_version(tmp_path):
    test, reference = pair(3.0)
    t, r = tmp_path / "t.npy", tmp_path / "r.npy"
    np.save(t, test)
    np.save(r, reference)
    out = tmp_path / "out.json"
    assert main([str(t), "--reference", str(r), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    block = report["comparison"]["difference_map"][NAME]
    names = [e["name"] for e in report["comparison"]["results"]]
    entry = report["comparison"]["results"][names.index(NAME)]
    assert entry["value"] == block["patterns_found"] >= 1 and entry["version"] == 1
    assert block["unit"] == "fraction of full scale" and block["in_8bit_factor"] == 255
    found = block["patterns"][0]
    assert found["period_pixels"] == pytest.approx(PERIOD, rel=0.03)
    assert "second_pass" in block


def test_the_line_names_the_added_patterns(tmp_path, capsys):
    test, reference = pair(3.0)
    t, r = tmp_path / "t.npy", tmp_path / "r.npy"
    np.save(t, test)
    np.save(r, reference)
    assert main([str(t), "--reference", str(r)]) == 0
    lines = capsys.readouterr().out.splitlines()
    line = next(x for x in lines if x.startswith("repeating patterns added"))
    assert "found by the second pass" in line or "period 1" in line
    assert "at 30" in line or "at 29" in line or "at 31" in line


def test_the_pairs_interface_carries_the_added_patterns_too():
    from noise_analyzer.pairs import analyze_pairs

    test, reference = pair(3.0)
    report = next(iter(analyze_pairs([(test, reference)]))).report
    assert report["comparison"]["difference_map"][NAME]["patterns_found"] >= 1


def test_the_map_block_says_nothing_added_when_there_was_no_search():
    both = compared(3.0)
    from dataclasses import replace

    block = map_block(replace(both.difference_map, waves=None), both.pair)
    assert block[NAME] is None


def test_identical_pictures_agree_to_rounding_and_have_no_added_pattern_and_say_why():
    scene = eight_bit(detail_scene())
    both = compare_all(from_array(scene, transfer="srgb"), from_array(scene, transfer="srgb"))
    result = reading(both)
    assert result.value == 0.0 and result.checks_passed
    assert "agree to rounding" in str(result.details["reason"])
    assert both.difference_map.waves.count == 0


def test_a_hole_in_the_test_picture_is_left_out_of_the_search_and_the_stripe_still_found():
    scene = detail_scene()
    rg = np.random.default_rng(104)
    test = scene + 2.0 * rg.standard_normal(scene.shape) + stripe(scene.shape, 3.0)
    test[60:100, 80:140] = np.nan
    both = compare_all(
        from_array(np.clip(test, 1, 254), transfer="srgb", white=255.0),
        from_array(np.clip(scene, 1, 254), transfer="srgb", white=255.0),
    )
    found = both.difference_map.waves
    assert found.holes == pytest.approx(40 * 60 / (192 * 256), abs=0.02)
    assert found.count >= 1 and found.patterns[0].period == pytest.approx(PERIOD, rel=0.03)


def test_the_block_note_and_the_blind_spots_say_what_the_reading_is_and_is_not():
    both = compared(3.0)
    block = map_block(both.difference_map, both.pair)[NAME]
    assert block["note"].startswith("patterns of the aligned difference")
    spots = " ".join(reading(both).blind_spots)
    for words in (
        "fine_detail_kept",
        "opposite sign",
        "both pictures share",
        "fraction of a pixel",
    ):
        assert words in spots
    assert "aligned difference" in str(reading(both).details["rule"])


def tiled(shape=(192, 256), size=24, seed=2):
    """Tiles of random shade with grout lines: a scene that repeats, in 8-bit steps."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    shade = g.uniform(-30, 30, size=(shape[0] // size + 2, shape[1] // size + 2))
    scene = 128 + shade[yy // size, xx // size] + 3 * np.sin(xx / 5.0) * np.cos(yy / 6.0)
    return np.where((yy % size < 2) | (xx % size < 2), scene - 55, scene)


def test_a_difference_under_one_stored_step_is_the_scenes_rounding_and_has_no_value_and_a_reason():
    scene = tiled()
    test = eight_bit(scene + 0.4 * np.random.default_rng(7).standard_normal(scene.shape))
    both = compare_all(
        from_array(test, transfer="srgb"), from_array(eight_bit(scene), transfer="srgb")
    )
    result = reading(both)
    assert result.value is None and "under one stored step" in str(result.details["reason"])
    assert both.difference_map is not None and both.difference_map.waves.count == 0


def test_a_stripe_of_several_steps_over_a_quiet_picture_is_still_searched_and_found():
    scene = tiled()
    rg = np.random.default_rng(8)
    test = eight_bit(scene + 0.4 * rg.standard_normal(scene.shape) + stripe(scene.shape, 6.0))
    both = compare_all(
        from_array(test, transfer="srgb"), from_array(eight_bit(scene), transfer="srgb")
    )
    result = reading(both)
    assert result.value is not None and result.value >= 1
    assert both.difference_map.waves.patterns[0].period == pytest.approx(PERIOD, rel=0.03)


def test_the_line_of_an_unmeasured_reading_says_why(tmp_path, capsys):
    scene = tiled()
    test = eight_bit(scene + 0.4 * np.random.default_rng(7).standard_normal(scene.shape))
    t, r = tmp_path / "t.npy", tmp_path / "r.npy"
    np.save(t, test)
    np.save(r, eight_bit(scene))
    assert main([str(t), "--reference", str(r)]) == 0
    line = next(
        x for x in capsys.readouterr().out.splitlines() if x.startswith("repeating patterns added")
    )
    assert "not measured" in line and "under one stored step" in line
