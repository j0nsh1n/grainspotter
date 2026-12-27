"""A test picture that lost detail (enlarged, say) against its true picture.

Two additions read such a pair: `stray_pixels_not_in_reference` (the strays of the test picture
that the reference does not explain) and, for each pattern of `periodic_peaks_added`, whether the
reference has it too (`reference_has_it`). Expected values come from the formulas of
`stray_reference.py` and `periodic_reference.py` worked by hand, or from what is planted.
"""

import functools
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from test_aligned import scenes
from test_periodic_added import banded_pair, eight_bit

from noise_analyzer import from_array
from noise_analyzer.cli import _reference_has_words, main
from noise_analyzer.compare import ACROSS_ONLY, compare_all, map_block
from noise_analyzer.pairs import analyze_pairs
from noise_analyzer.periodic import Pattern, Waves
from noise_analyzer.periodic_added import ADDED_WAVES_NAME
from noise_analyzer.periodic_reference import (
    HAS_IT_SHARE,
    PatternInReference,
    milder_fine_detail,
)
from noise_analyzer.readings import READINGS
from noise_analyzer.result import Check, Result
from noise_analyzer.stray import RESIDUAL_SPREAD, find_strays
from noise_analyzer.stray_reference import (
    NO_SHIFT,
    NOT_IN_REFERENCE_NAME,
    not_in_reference,
)

WHITE = 255.0
ADDED = "stray_pixels_added"
FINE = "fine_detail_kept"
BAR = 5 * RESIDUAL_SPREAD * 1.0  # file units: k x 0.9715 x sigma of 1


# ---------- by hand: the two rules on arrays whose answer follows from the formula ----------


def hand(test_dots=(), ref_dots=(), gain=1.0, size=(40, 40), plateau=None, usable=None, at=(0, 0)):
    """The two rules on a flat test picture (100) and a flat reference (100) with dots.

    `test_dots` and `ref_dots` map a place to the height added. The offset leaves a flat
    difference of 0 for any gain. `plateau` raises a 7 x 7 square of the reference by 80 round
    that place. `at` is where the compared area starts in the test picture."""
    y = np.full(size, 100.0)
    x = np.full(size, 100.0)
    for place, height in dict(test_dots).items():
        y[place] += height
    for place, height in dict(ref_dots).items():
        x[place] += height
    if plateau is not None:
        r, c = plateau
        x[r - 3 : r + 4, c - 3 : c + 4] = 180.0
    alone = find_strays(y, np.zeros(size, bool), 1.0)
    alone = replace(alone, ys=alone.ys + at[0], xs=alone.xs + at[1])
    offset = 100 * (1 - gain) / WHITE
    difference = y / WHITE - gain * x / WHITE - offset
    ok = np.ones(size, bool) if usable is None else usable
    found = not_in_reference(alone, x / WHITE, difference, ok, gain, WHITE, at[0], at[1])
    return found, alone


def places(found):
    return {(int(y), int(x)) for y, x in zip(found.kept.ys, found.kept.xs, strict=True)}


P = (20, 20)


def test_a_dot_of_40_in_a_flat_test_picture_and_a_flat_reference_is_found():
    found, alone = hand({P: 40})
    # r_y = 40, nothing stands out in the reference (e = 0), d = 40: 40 - 0 > 4.86 and 40 > 4.86.
    assert alone.flagged == 1 and places(found) == {P}
    assert found.alone == 1 and found.reference_too == 0 and found.difference_does_not == 0
    assert found.not_tested == 0
    assert found.stands_out[0] == pytest.approx(0.0)


def test_the_same_dot_in_both_pictures_is_the_references_and_is_left_out():
    found, _ = hand({P: 40}, {P: 40})
    # e = g x 40 = 40: 40 - 40 = 0 is under the bar, so the reference stands out there too.
    assert places(found) == set() and found.reference_too == 1 and found.difference_does_not == 0


def test_a_dot_of_80_over_a_reference_dot_of_40_keeps_what_the_reference_does_not_explain():
    found, _ = hand({P: 80}, {P: 40})
    # 80 - 40 = 40 > 4.86 and d = 80 - 40 = 40 > 4.86.
    assert places(found) == {P}
    assert found.stands_out[0] == pytest.approx(40.0)


def test_a_reference_dot_on_the_other_side_does_not_explain_a_bright_one():
    found, _ = hand({P: 40}, {P: -40})
    # s r_x = -40, which is under 0, so e = 0; d = 40 - (-40) = 80 to the same side as the dot.
    assert places(found) == {P} and found.reference_too == 0
    assert found.stands_out[0] == pytest.approx(0.0)


def test_a_difference_that_does_not_stand_out_to_the_same_side_leaves_the_pixel_out():
    # The reference has a plateau of 180 under the dot (140): e = 0 (a plateau is not a residual
    # inside it) but d = 140 - 180 = -40, the opposite side, so the second rule fails.
    found, alone = hand({P: 40}, plateau=P)
    assert alone.flagged == 1
    assert places(found) == set() and found.difference_does_not == 1 and found.reference_too == 0


def test_a_reference_dot_in_the_3_by_3_places_explains_a_pixel_and_one_two_away_does_not():
    diagonal, _ = hand({P: 40}, {(21, 21): 40})
    assert places(diagonal) == set() and diagonal.reference_too == 1
    beside, _ = hand({P: 40}, {(20, 21): 40})
    assert places(beside) == set() and beside.reference_too == 1
    two_away, _ = hand({P: 40}, {(22, 20): 40})
    # The residual of the reference at (22, 20) is 40 but is not one of the 9 places round P;
    # the residual at (21, 20) is 0, as one outlier does not move its window's median.
    assert places(two_away) == {P} and two_away.reference_too == 0


def test_a_gain_of_one_half_takes_half_of_the_reference_dot_off():
    # g = 0.5 and a dot of 80 in the reference: e = 0.5 x 80 = 40, and 40 - 40 = 0: left out.
    explained, _ = hand({P: 40}, {P: 80}, gain=0.5)
    assert places(explained) == set() and explained.reference_too == 1
    # A dot of 40: e = 20; 40 - 20 = 20 > 4.86 and d = 40 - 0.5 x 40 = 20 > 4.86: kept.
    partly, _ = hand({P: 40}, {P: 40}, gain=0.5)
    assert places(partly) == {P}
    assert partly.stands_out[0] == pytest.approx(20.0)
    # A dot of 8: e = 4; 36 > 4.86.
    little, _ = hand({P: 40}, {P: 8}, gain=0.5)
    assert places(little) == {P} and little.stands_out[0] == pytest.approx(4.0)


def test_the_bar_is_k_times_the_residual_spread_times_sigma():
    # A test dot of 40 over a reference dot of 35.5 leaves 4.5 < 4.8575; over one of 34.5, 5.5 > it.
    under, _ = hand({P: 40}, {P: 35.5})
    over, _ = hand({P: 40}, {P: 34.5})
    assert BAR == pytest.approx(4.8575, abs=1e-4)
    assert places(under) == set() and places(over) == {P}


def test_strays_that_cannot_be_tested_are_counted_and_the_parts_add_up():
    size = (60, 60)
    dots = {(10, 10): 40, (30, 30): 40, (45, 45): 40, (50, 20): 40}
    ok = np.ones(size, bool)
    ok[47, 47] = False  # two from (45, 45): inside its 5 x 5 places
    # (10, 10) and (50, 20) are tested and kept, (30, 30) is the reference's too and (45, 45) has
    # an unusable pixel in its 5 x 5 places.
    found, alone = hand(dots, {(30, 30): 40}, size=size, usable=ok)
    assert alone.flagged == 4
    assert found.unusable == 1 and found.outside == 0 and found.reference_too == 1
    assert places(found) == {(10, 10), (50, 20)}
    assert (
        found.alone
        == len(places(found)) + found.reference_too + found.difference_does_not + found.not_tested
    )
    # A dot at row 1 of the compared area is within 2 of its edge: its 5 x 5 places are not all
    # there, so it is not tested. The area starts at (9, 4) of the test picture, whose places are
    # listed.
    edge, _ = hand({(1, 20): 40, (30, 30): 40}, size=size, at=(9, 4))
    assert edge.outside == 1 and edge.alone == 2 and places(edge) == {(39, 34)}


# ---------- made pictures, enlarged 2 times ----------

Resampling = Image.Resampling


def scene_discs(shape, seed):
    """Hard-edged discs of both signs on a faintly noisy grey."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pixels = np.full(shape, 128.0) + 3 * g.standard_normal(shape)
    for _ in range(90):
        cx, cy, r = g.uniform(0, shape[1]), g.uniform(0, shape[0]), g.uniform(4, 22)
        pixels[np.hypot(xx - cx, yy - cy) < r] += g.choice([-1, 1]) * g.uniform(0.3, 1) * 70
    return pixels


def scene_blocks(shape, seed):
    """Axis-aligned blocks of both signs: long straight edges and corners."""
    g = np.random.default_rng(seed)
    height, width = shape
    pixels = np.full(shape, 128.0) + 2 * g.standard_normal(shape)
    for _ in range(60):
        r0, c0 = int(g.integers(0, height - 8)), int(g.integers(0, width - 8))
        rows, cols = int(g.integers(5, 50)), int(g.integers(5, 50))
        pixels[r0 : r0 + rows, c0 : c0 + cols] += g.choice([-1, 1]) * g.uniform(0.3, 1) * 70
    return pixels


def flat_places(picture, count, seed, reach=3, limit=20.0):
    """`count` places, 7 apart each way and clear of the border, whose 7 x 7 window varies by at
    most `limit` levels: a stray there is not on an edge."""
    height, width = picture.shape
    window = sliding_window_view(picture, (2 * reach + 1, 2 * reach + 1))
    span = window.max(axis=(2, 3)) - window.min(axis=(2, 3))
    ok = np.argwhere(span <= limit) + reach
    ok = ok[(ok[:, 0] >= 8) & (ok[:, 0] < height - 8) & (ok[:, 1] >= 8) & (ok[:, 1] < width - 8)]
    taken = np.zeros(picture.shape, bool)
    chosen = []
    for i in np.random.default_rng(seed + 5).permutation(len(ok)):
        r, c = ok[i]
        if taken[r - 3 : r + 4, c - 3 : c + 4].any():
            continue
        taken[r, c] = True
        chosen.append((int(r), int(c)))
        if len(chosen) == count:
            break
    return chosen


def enlarged(true, resampling, seed, planted=40, levels=40.0):
    """(test, reference, planted places): the reference is the true picture; the test is that
    picture halved by averaging and enlarged again, with `planted` pixels moved by `levels`."""
    reference = np.clip(np.rint(true), 1, 254)
    height, width = reference.shape
    small = Image.fromarray(reference.astype(np.float32)).resize(
        (width // 2, height // 2), Resampling.BOX
    )
    up = np.asarray(small.resize((width, height), resampling)).astype(float)
    spots = flat_places(up, planted, seed)
    test = up.copy()
    for r, c in spots:
        test[r, c] += levels if up[r, c] < 127 else -levels
    return (
        np.clip(np.rint(test), 0, 255).astype(np.uint8),
        reference.astype(np.uint8),
        set(spots),
    )


def read(test, reference, **kw):
    return compare_all(
        from_array(test, transfer="srgb"), from_array(reference, transfer="srgb"), **kw
    )


def by_name(both):
    return {r.name: r for r in both.results}


def kept_places(both):
    found = both.difference_map.not_in_reference
    return {(int(y), int(x)) for y, x in zip(found.kept.ys, found.kept.xs, strict=True)}


def in_the_compared_area(both, spots):
    """The places of `spots` that are tested: at least 2 pixels inside the compared area, which
    the kernel's margin trims from the picture when the shift is a fraction of a pixel (the
    area is symmetric here, as no whole pixel step is taken)."""
    shape = both.pair.shape
    row0, column0 = both.difference_map.row0, both.difference_map.column0
    return {
        (r, c)
        for r, c in spots
        if row0 + 2 <= r < shape[0] - row0 - 2 and column0 + 2 <= c < shape[1] - column0 - 2
    }


def added_places(both):
    found = both.difference_map.strays_in_picture()
    return {(int(y), int(x)) for y, x in zip(found.ys, found.xs, strict=True)}


SHAPE = (240, 320)


@pytest.mark.parametrize("make", [scene_discs, scene_blocks], ids=["discs", "blocks"])
@pytest.mark.parametrize(
    "resampling", [Resampling.BICUBIC, Resampling.NEAREST], ids=["bicubic", "nearest"]
)
@pytest.mark.parametrize("seed", [3, 4])
def test_planted_pixels_of_an_enlarged_picture_are_nearly_all_found_with_few_false_ones(
    make, resampling, seed
):
    test, reference, planted = enlarged(make(SHAPE, seed), resampling, seed)
    assert len(planted) == 40
    both = read(test, reference, aligned=True)
    found, added = kept_places(both), added_places(both)
    false_new, false_added = len(found - planted), len(added - planted)
    assert len(found & planted) >= 38
    assert false_new <= 30
    # The page's test on the difference calls every softened edge a stray: at least 20 times as many
    # false pixels as the reading that asks the reference.
    assert false_added >= 1000 and false_added >= 20 * false_new
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value == pytest.approx(len(found) / result.details["pixels_tested"])
    assert not next(c for c in by_name(both)[ADDED].checks if c.name == FINE).passed


def test_the_reading_splits_the_strays_found_alone_and_names_its_checks_and_rule():
    test, reference, _ = enlarged(scene_discs(SHAPE, 3), Resampling.BICUBIC, 3)
    both = read(test, reference, aligned=True)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    d = result.details
    assert result.unit == "fraction" and result.version == 1 and result.use == "judge"
    assert d["found_in_the_test_picture_alone"] == (
        d["flagged"]
        + d["left_out_the_reference_stands_out_too"]
        + d["left_out_the_difference_does_not_stand_out"]
        + d["not_tested"]
    )
    assert d["flagged"] == d["bright"] + d["dark"]
    assert d["left_out_the_reference_stands_out_too"] > 100
    assert (
        d["not_tested"]
        == d["not_tested_outside_the_compared_area"] + d["not_tested_beside_an_unusable_pixel"]
    )
    names = [c.name for c in result.checks]
    # The checks that make the difference valid come first, as under the three parts of it.
    part = by_name(both)["difference_unrelated"]
    assert names[: len(part.checks)] == [c.name for c in part.checks]
    assert names[-4:] == [
        "more_than_noise_alone",
        "share_under_breakdown",
        "strays_would_show",
        "residuals_follow_a_bell_curve",
    ]
    assert FINE not in names and "strays_outnumber_other_marks" not in names
    assert "stray_pixels_added" in " ".join(result.blind_spots)
    spots = " ".join(result.blind_spots)
    for words in ("own texture", "overshoot", "same side"):
        assert words in spots
    assert "taken off" in str(d["rule"]) and "same side" in str(d["rule"])
    assert READINGS[NOT_IN_REFERENCE_NAME].version == 1


def test_fine_detail_kept_of_the_added_pixels_stays_failed_and_says_which_reading_to_read():
    test, reference, _ = enlarged(scene_discs(SHAPE, 3), Resampling.BICUBIC, 3)
    both = read(test, reference, aligned=True)
    check = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
    assert not check.passed and check.note.endswith(
        f"read {NOT_IN_REFERENCE_NAME} for the strays the test picture has"
    )
    # The new reading itself carries no such check.
    assert FINE not in [c.name for c in by_name(both)[NOT_IN_REFERENCE_NAME].checks]


def test_a_picture_that_kept_its_detail_has_the_old_text_on_the_check_and_none_in_the_reading():
    scene = scene_discs(SHAPE, 3)
    g = np.random.default_rng(1)
    both = read(eight_bit(scene + 2 * g.standard_normal(SHAPE)), eight_bit(scene))
    check = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
    assert check.passed and NOT_IN_REFERENCE_NAME not in check.note


def test_the_block_lists_the_kept_pixels_in_the_test_pictures_places_beside_the_added_ones():
    test, reference, planted = enlarged(scene_blocks(SHAPE, 3), Resampling.NEAREST, 3)
    both = read(test, reference, aligned=True)
    block = map_block(both.difference_map, both.pair)
    entry = block[NOT_IN_REFERENCE_NAME]
    assert ADDED in block and entry["unit"] == "file units" and entry["in_8bit_factor"] == 1
    listed = {(p["y"], p["x"]) for p in entry["pixels"]}
    assert listed == kept_places(both) and planted <= listed
    first = entry["pixels"][0]
    assert {"reference_stands_out", "reference_stands_out_in_8bit_levels", "sigma_used"} <= set(
        first
    )
    assert (
        entry["found_in_the_test_picture_alone"]
        == by_name(both)[NOT_IN_REFERENCE_NAME].details["found_in_the_test_picture_alone"]
    )
    json.dumps(block, allow_nan=False)


def test_when_the_shift_is_not_known_there_is_no_value_and_the_reason_is_said():
    g = np.random.default_rng(1)
    a = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    b = eight_bit(128 + 30 * g.standard_normal((160, 200)))
    both = read(a, b)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is None and result.details["reason"] == NO_SHIFT
    assert "shift" in NO_SHIFT and not result.checks_passed
    assert both.difference_map is None or both.difference_map.not_in_reference is None
    if both.difference_map is not None:
        assert map_block(both.difference_map, both.pair)[NOT_IN_REFERENCE_NAME] is None


def test_with_only_the_movement_across_bands_known_there_is_no_value_and_the_reason_is_said():
    test, reference = banded_pair(6.0, 3.0)
    both = read(test, reference)
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is None and result.details["reason"] == ACROSS_ONLY
    assert not next(c for c in result.checks if c.name == "shift_measured").passed


def fourier_shift(a, rows, columns):
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fx * columns + fy * rows))).real


@pytest.mark.parametrize("shift", [(3.0, -5.0), (0.4, 0.3)], ids=["whole pixels", "a fraction"])
def test_in_a_shifted_pair_the_places_listed_are_the_test_pictures(shift):
    # A smooth scene with texture, moved by `shift` (rows, columns), a stray of 40 levels in the
    # test picture at a place chosen there.
    f = np.hypot(np.fft.fftfreq(200)[:, None], np.fft.fftfreq(260)[None])
    f[0, 0] = 1
    noise = np.random.default_rng(11).standard_normal((200, 260))
    a = np.fft.ifft2(np.fft.fft2(noise) / f**1.6).real
    reference = 128 + 25 * (a - a.mean()) / a.std()
    moved = fourier_shift(reference, *shift)
    spots = {(60, 90), (100, 150), (140, 70)}
    test = moved + 0.8 * np.random.default_rng(12).standard_normal(moved.shape)
    for r, c in spots:
        test[r, c] += 40
    both = read(eight_bit(test), eight_bit(reference))
    result = by_name(both)[NOT_IN_REFERENCE_NAME]
    assert result.value is not None
    assert abs(by_name(both)["shift_y"].value) == pytest.approx(abs(shift[0]), abs=0.1)
    assert spots <= kept_places(both) and len(kept_places(both)) <= len(spots) + 2
    entry = map_block(both.difference_map, both.pair)[NOT_IN_REFERENCE_NAME]
    assert spots <= {(p["y"], p["x"]) for p in entry["pixels"]}
    assert both.difference_map.row0 > 0 or both.difference_map.column0 > 0 or shift == (0.0, 0.0)


# ---------- with and without --aligned ----------


def test_a_very_smooth_picture_gives_the_reading_only_with_the_option_aligned():
    x = scenes()["smooth"]
    y = x + np.random.default_rng(9).normal(0, 1.5 / 255, x.shape)
    y[40, 50] += 40 / 255
    y[80, 100] -= 40 / 255
    plain = read(y, x)
    said = read(y, x, aligned=True)
    assert by_name(plain)[NOT_IN_REFERENCE_NAME].value is None
    result = by_name(said)[NOT_IN_REFERENCE_NAME]
    assert result.value is not None
    assert {(40, 50), (80, 100)} <= kept_places(said)
    assert all(c.passed for c in result.checks if c.name in ("shift_measured", "lined_up_as_said"))


def test_the_enlarged_pair_is_read_the_same_with_and_without_the_option_when_the_shift_is_zero():
    test, reference, planted = enlarged(scene_blocks(SHAPE, 4), Resampling.NEAREST, 4)
    said = read(test, reference, aligned=True)
    assert planted <= kept_places(said)
    plain = read(test, reference)
    tested = in_the_compared_area(plain, planted)
    assert tested <= kept_places(plain) and len(tested) >= 20
    # The planted pixels in the margin that a measured fraction of a pixel cuts are not tested,
    # and the details count them.
    outside = by_name(plain)[NOT_IN_REFERENCE_NAME].details["not_tested_outside_the_compared_area"]
    assert outside >= len(planted - tested)


# ---------- the command and analyze_pairs read the pair the same ----------


def fail_if_searched(monkeypatch):
    def searched(*_args, **_kw):
        raise AssertionError("the strays of the test picture were searched a second time")

    monkeypatch.setattr("noise_analyzer.compare.strays_of", searched)


@pytest.mark.parametrize("aligned", [False, True])
def test_the_command_and_analyze_pairs_give_the_same_reading_and_search_the_strays_once(
    tmp_path, monkeypatch, capsys, aligned
):
    test, reference, planted = enlarged(scene_discs(SHAPE, 5), Resampling.BICUBIC, 5)
    t, r, out = tmp_path / "t.npy", tmp_path / "r.npy", tmp_path / "out.json"
    np.save(t, test)
    np.save(r, reference)
    fail_if_searched(monkeypatch)
    argv = [str(t), "--reference", str(r), "--out", str(out)] + (["--aligned"] if aligned else [])
    assert main(argv) == 0
    printed = capsys.readouterr().out
    line = next(x for x in printed.splitlines() if x.startswith("stray pixels the reference"))
    assert "found in the test picture alone" in line and "because the reference stands out" in line
    from_command = json.loads(out.read_text())["comparison"]
    from_pairs = next(iter(analyze_pairs([(test, reference)], aligned=aligned))).report
    assert from_pairs is not None
    for key in (NOT_IN_REFERENCE_NAME, ADDED_WAVES_NAME):
        assert (
            from_command["difference_map"][key] == from_pairs["comparison"]["difference_map"][key]
        )
    names = [e["name"] for e in from_command["results"]]
    for name in (NOT_IN_REFERENCE_NAME, ADDED_WAVES_NAME):
        left = from_command["results"][names.index(name)]
        right = from_pairs["comparison"]["results"][names.index(name)]
        assert left["value"] == right["value"] and left["details"] == right["details"]
    entry = from_command["results"][names.index(NOT_IN_REFERENCE_NAME)]
    assert entry["version"] == 1 and entry["value"] is not None
    block = from_command["difference_map"][NOT_IN_REFERENCE_NAME]
    listed = {(p["y"], p["x"]) for p in block["pixels"]}
    if aligned:
        assert planted <= listed
    else:
        assert len(planted & listed) >= 20 and len(listed - planted) <= 30
    assert ("aligned_by_the_user" in from_command) is aligned


def test_compare_all_without_the_strays_searches_them_once_and_gives_the_same_readings(
    monkeypatch,
):
    from noise_analyzer import stray_reference
    from noise_analyzer.report import analyze_all

    test, reference, _ = enlarged(scene_blocks(SHAPE, 3), Resampling.BICUBIC, 3)
    image, other = from_array(test, transfer="srgb"), from_array(reference, transfer="srgb")
    calls = []
    real = stray_reference.strays_of
    monkeypatch.setattr(
        "noise_analyzer.compare.strays_of", lambda picture: calls.append(1) or real(picture)
    )
    alone = read(test, reference, aligned=True)
    assert calls == [1]
    given = compare_all(image, other, aligned=True, strays=analyze_all(image).stray)
    assert calls == [1]
    for left, right in zip(alone.results, given.results, strict=True):
        assert left.to_dict() == right.to_dict()


# ---------- patterns: does the reference have them too ----------


def stripe(shape, amplitude, period, angle, box=None):
    """A stripe of an amplitude in levels, in all the picture or in `box` (rows, columns)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    f = 1.0 / period
    phase = (
        2
        * np.pi
        * (f * math.cos(math.radians(angle)) * xx + f * math.sin(math.radians(angle)) * yy)
    )
    wave = amplitude * np.cos(phase + 0.4)
    if box is not None:
        (r0, r1), (c0, c1) = box
        mask = np.zeros(shape)
        mask[r0:r1, c0:c1] = 1.0
        wave *= mask
    return wave


STRIPE_SHAPE = (256, 320)
STRIPE_SCENE = scene_discs(STRIPE_SHAPE, 3)
NOTHING = np.zeros(STRIPE_SHAPE)
PART = ((64, 128), (64, 128))


def striped(in_test, in_reference):
    """An enlarged picture and its reference, with a stripe added to each (levels, 0 for none)."""
    reference = np.clip(np.rint(STRIPE_SCENE), 1, 254)
    height, width = reference.shape
    small = Image.fromarray(reference.astype(np.float32)).resize(
        (width // 2, height // 2), Resampling.BOX
    )
    up = np.asarray(small.resize((width, height), Resampling.BICUBIC)).astype(float)
    test = np.clip(np.rint(up + in_test), 0, 255).astype(np.uint8)
    return read(
        test, np.clip(np.rint(reference + in_reference), 0, 255).astype(np.uint8), aligned=True
    )


def pattern_entries(both):
    return map_block(both.difference_map, both.pair)[ADDED_WAVES_NAME]["patterns"]


def one_pattern(both):
    entries = pattern_entries(both)
    assert len(entries) == 1
    return entries[0]


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_planted_on_an_enlarged_picture_is_not_the_references(box):
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0, box), NOTHING)
    pattern = one_pattern(both)
    assert pattern["period_pixels"] == pytest.approx(9.0, rel=0.03)
    assert pattern["scope"] == ("whole picture" if box is None else "part of the picture")
    assert pattern["reference_has_it"] is False
    assert pattern["amplitude_in_the_test_picture"] * 255 == pytest.approx(
        pattern["amplitude_in_the_test_picture_in_8bit_levels"]
    )
    # The stripe is 6 levels in the whole picture or in its part; the scene's own leakage at its
    # frequency, in the reference too, is under a level.
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(6.0, abs=1.0)
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] < 1.5


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_both_pictures_have_and_the_test_picture_halved_is_the_references(box):
    both = striped(
        stripe(STRIPE_SHAPE, 4.0, 9.0, 30.0, box), stripe(STRIPE_SHAPE, 8.0, 9.0, 30.0, box)
    )
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is True
    assert pattern["amplitude_in_the_test_picture_in_8bit_levels"] == pytest.approx(4.0, abs=1.0)
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] == pytest.approx(8.0, abs=1.0)
    # The reference's amplitude over the test picture's is 2, at least HAS_IT_SHARE.
    assert (
        pattern["amplitude_in_the_reference"]
        >= HAS_IT_SHARE * pattern["amplitude_in_the_test_picture"]
    )


@pytest.mark.parametrize("box", [None, PART], ids=["whole picture", "a part"])
def test_a_stripe_the_reference_has_at_a_third_of_the_test_pictures_is_added(box):
    both = striped(
        stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0, box), stripe(STRIPE_SHAPE, 2.0, 9.0, 30.0, box)
    )
    pattern = one_pattern(both)
    assert pattern["reference_has_it"] is False
    assert pattern["amplitude_in_the_reference_in_8bit_levels"] == pytest.approx(2.0, abs=1.0)


def test_the_details_count_the_patterns_the_reference_has_and_the_ones_only_the_test_has():
    both = striped(
        stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0) + stripe(STRIPE_SHAPE, 6.0, 13.0, 70.0),
        stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0),
    )
    result = by_name(both)[ADDED_WAVES_NAME]
    d = result.details
    assert result.value == 2 and d["patterns"] == 2
    assert d["patterns_the_reference_has_too"] == 1 and d["patterns_only_in_the_test_picture"] == 1
    assert d["patterns_not_measured_against_the_reference"] == 0
    by_period = {round(p["period_pixels"]): p["reference_has_it"] for p in pattern_entries(both)}
    assert by_period == {9: True, 13: False}
    assert _reference_has_words(result) == ", 1 of them the reference has too"


def test_the_words_on_the_printed_line_say_how_many_of_the_patterns_the_reference_has():
    def reading(value, has, listed):
        details = {"patterns_the_reference_has_too": has, "listed": listed}
        return Result(ADDED_WAVES_NAME, value, "patterns", None, (), details)

    assert _reference_has_words(reading(3.0, 2, 3)) == ", 2 of them the reference has too"
    assert _reference_has_words(reading(3.0, 0, 3)) == ", none of them the reference has too"
    assert _reference_has_words(reading(60.0, 2, 50)) == (
        ", 2 of them the reference has too (of the 50 listed)"
    )
    assert _reference_has_words(reading(0.0, 0, 0)) == ""
    assert _reference_has_words(Result("stray_pixels", 3.0, "fraction")) == ""
    assert _reference_has_words(Result(ADDED_WAVES_NAME, None, "patterns")) == ""


def test_the_command_prints_the_patterns_with_how_many_the_reference_has_too(tmp_path, capsys):
    test = eight_bit(
        STRIPE_SCENE + stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0) + stripe(STRIPE_SHAPE, 6.0, 13.0, 70.0)
    )
    reference = eight_bit(STRIPE_SCENE + stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0))
    t, r = tmp_path / "t.npy", tmp_path / "r.npy"
    np.save(t, test)
    np.save(r, reference)
    assert main([str(t), "--reference", str(r), "--aligned"]) == 0
    lines = capsys.readouterr().out.splitlines()
    line = next(x for x in lines if x.startswith("repeating patterns added by the test picture"))
    assert "2 found, 1 of them the reference has too;" in line
    result_line = next(x for x in lines if x.startswith(f"  {ADDED_WAVES_NAME}:"))
    assert "2 patterns, 1 of them the reference has too" in result_line


def test_a_pattern_is_the_references_when_its_amplitude_is_at_least_half_the_test_pictures():
    assert PatternInReference(2.0, 1.0).has_it is True
    assert PatternInReference(2.0, 0.99).has_it is False
    assert PatternInReference(0.0, 0.0).has_it is True
    assert PatternInReference(None, 1.0).has_it is None
    assert PatternInReference(1.0, None).has_it is None


def failed_base():
    return Check(FINE, False, "2 of 9 rings read are off", 1.5)


@functools.cache
def real_waves():
    """The patterns of an enlarged picture with one stripe added, for the unit tests."""
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    return both.difference_map.waves


def fake_waves(count, listed, reason=None):
    waves = real_waves()
    assert isinstance(waves, Waves) and isinstance(waves.patterns[0], Pattern)
    return replace(waves, count=count, patterns=waves.patterns[:1] * listed, reason=reason)


def test_fine_detail_kept_of_the_patterns_passes_and_fails_as_written():
    base = failed_base()
    has, only, unknown = (
        PatternInReference(2.0, 1.2),
        PatternInReference(2.0, 0.3),
        PatternInReference(None, None),
    )
    # A check that passed stays as it is, and so does one with no search made.
    good = Check(FINE, True, "all rings read", 0.0)
    assert milder_fine_detail(good, fake_waves(1, 1), (has,)) is good
    assert milder_fine_detail(base, None, ()) is base
    assert milder_fine_detail(base, fake_waves(0, 0, reason="no floor"), ()) is base
    # No pattern was found: passes and says so.
    none = milder_fine_detail(base, fake_waves(0, 0), ())
    assert none.passed and "no pattern was found" in none.note and none.value == 1.5
    # Every pattern is listed and none has reference_has_it true or null: passes.
    added = milder_fine_detail(base, fake_waves(2, 2), (only, only))
    assert added.passed and "all 2 patterns are listed" in added.note
    # One of them the reference's: fails, and says how many of how many.
    own = milder_fine_detail(base, fake_waves(2, 2), (only, has))
    assert not own.passed and "1 of 2 listed patterns are the reference's own" in own.note
    # One that could not be measured counts against: fails, and says so.
    blind = milder_fine_detail(base, fake_waves(2, 2), (only, unknown))
    assert not blind.passed and "1 could not be measured" in blind.note
    # A pattern that is not listed cannot be told: fails even when the listed ones are added.
    capped = milder_fine_detail(base, fake_waves(60, 50), (only,) * 50)
    assert not capped.passed and "only 50 of the 60 found are listed" in capped.note


def test_the_check_on_the_patterns_follows_the_rule_on_real_pictures():
    # Added only: passes. The reference's own, halved in the test picture: fails.
    added = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    own = striped(stripe(STRIPE_SHAPE, 3.0, 9.0, 30.0), stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0))
    for both, passes in ((added, True), (own, False)):
        check = next(c for c in by_name(both)[ADDED_WAVES_NAME].checks if c.name == FINE)
        assert check.passed is passes
        # The added pixels' own check is not made milder.
        pixels = next(c for c in by_name(both)[ADDED].checks if c.name == FINE)
        assert not pixels.passed


def test_the_report_carries_the_new_fields_beside_the_old_ones(tmp_path):
    both = striped(stripe(STRIPE_SHAPE, 6.0, 9.0, 30.0), NOTHING)
    block = map_block(both.difference_map, both.pair)[ADDED_WAVES_NAME]
    assert block["patterns_found"] == 1 and "reference_has_it_rule" in block
    entry = block["patterns"][0]
    assert {"amplitude", "period_pixels", "quarters"} <= set(entry)
    assert entry["amplitude_in_the_test_picture"] is not None
    json.dumps(block, allow_nan=False)
    d = by_name(both)[ADDED_WAVES_NAME].details
    assert d["patterns"] == block["patterns_found"] and d["reference_has_it_share"] == HAS_IT_SHARE
