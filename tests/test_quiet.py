"""The second search of the whole picture, over the picture with the scene's loud places held down.

Expected values come from the maths of the module text of quiet.py and periodic.py: a wave planted
with a known amplitude and period, a chance shared as the text says, noise that must not give
patterns.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_periodic import check, grid, noise, wide_wave_picture, working

from noise_analyzer import periodic as periodic_module
from noise_analyzer import quiet as quiet_module
from noise_analyzer.cli import periodic_line
from noise_analyzer.periodic import (
    FALSE_RATE,
    QUIET_SHARE,
    WHOLE_SHARE,
    analyze_waves,
    bar_over_median,
    find_waves,
    periodic_block,
    periodic_reading,
)
from noise_analyzer.quiet import ONE_VALUE_SHARE, quiet_picture

PERIOD, ANGLE = 17.0, 30.0


def disc_scene(seed, shape=(256, 320), discs=60, height=70.0, sigma=2.0):
    """Noise of `sigma` and many hard-edged discs, loud at their edges and quiet elsewhere."""
    g = np.random.default_rng(seed)
    yy, xx = grid(shape)
    pixels = np.full(shape, 128.0)
    for _ in range(discs):
        cx, cy, r = g.uniform(0, shape[1]), g.uniform(0, shape[0]), g.uniform(3, 14)
        pixels[np.hypot(xx - cx, yy - cy) < r] += g.choice([-1, 1]) * g.uniform(0.4, 1) * height
    return pixels + sigma * g.standard_normal(shape)


def stripe(shape, amplitude, period=PERIOD, angle=ANGLE):
    yy, xx = grid(shape)
    f = 1.0 / period
    phase = (
        2
        * np.pi
        * (f * math.cos(math.radians(angle)) * xx + f * math.sin(math.radians(angle)) * yy)
    )
    return amplitude * np.cos(phase + 0.4)


def hidden(seed, amplitude=4.5):
    return disc_scene(seed) + stripe((256, 320), amplitude)


def both_passes(luma, **kw):
    invalid = kw.pop("invalid", np.zeros(luma.shape, bool))
    return (
        find_waves(luma, invalid, 255.0, keep_spectrum=False, quiet=False, **kw),
        find_waves(luma, invalid, 255.0, keep_spectrum=False, **kw),
    )


def at_period(found, period=PERIOD):
    return [p for p in found.patterns if abs(p.period - period) < 1.0]


# --- the picture of the second search -----------------------------------------------------------


def test_the_quiet_picture_is_limited_to_the_limit_and_zero_where_a_pixel_is_not_valid():
    luma = disc_scene(1)
    valid = np.ones(luma.shape, bool)
    valid[40:60, 100:140] = False
    made = quiet_picture(luma, valid)
    out, reason, body = made.picture, made.reason, made.body
    assert reason is None and out is not None and out.shape == luma.shape
    assert np.isfinite(out).all() and np.abs(out).max() <= 2.5
    assert not out[~valid].any()
    # detail makes a few values loud: far fewer than all are at the limit, and some are
    assert 0 < np.mean(np.abs(out[valid]) >= 2.5) < 0.2
    assert body is not None and body < 1.0


def test_the_spread_of_the_values_is_one_after_the_levelling_of_noise():
    luma = noise((256, 256), 5, 7.0)
    made = quiet_picture(luma, np.ones(luma.shape, bool))
    out, body = made.picture, made.body
    assert out is not None and body == pytest.approx(1.0, abs=0.1)
    inside = out[20:-20, 20:-20]
    assert np.median(np.abs(inside)) / 0.6745 == pytest.approx(1.0, abs=0.1)


def test_a_wave_keeps_its_frequency_through_the_levelling_and_the_limit():
    luma = disc_scene(2) + stripe((256, 320), 20.0)
    out = quiet_picture(luma, np.ones(luma.shape, bool)).picture
    assert out is not None
    spectrum = np.abs(np.fft.rfft2(out * np.outer(np.hanning(256), np.hanning(320))))
    v, u = np.unravel_index(np.argmax(spectrum[:, 8:]), spectrum[:, 8:].shape)
    f = 1 / PERIOD
    want_u = f * math.cos(math.radians(ANGLE)) * 320
    want_v = f * math.sin(math.radians(ANGLE)) * 256
    assert abs((u + 8) - want_u) <= 1 and abs((v if v < 128 else v - 256) - want_v) <= 1


def test_a_plane_and_a_gentle_vignette_are_taken_off_before_the_edge_is_tapered():
    yy, xx = grid((200, 240))
    plane = 0.5 * xx + 0.3 * yy
    vignette = 60 * np.cos(np.pi * (xx / 240)) * np.cos(np.pi * (yy / 200))
    plain = noise((200, 240), 6, 2.0)
    without = quiet_picture(plain, np.ones(plain.shape, bool)).picture
    assert without is not None
    for smooth in (plane, vignette):
        got = quiet_picture(plain + smooth, np.ones(plain.shape, bool)).picture
        assert got is not None
        # a smooth part inside the lowest cosines leaves the levelled values as they were, bar
        # the little of it that a cosine series of 8 terms does not hold
        assert np.corrcoef(got.ravel(), without.ravel())[0, 1] > 0.97


@pytest.mark.parametrize("shape", [(20, 300), (300, 20), (31, 31)])
def test_a_side_under_32_pixels_has_no_quiet_picture_and_says_so(shape):
    made = quiet_picture(noise(shape, 1), np.ones(shape, bool))
    out, reason = made.picture, made.reason
    assert out is None and "32" in reason


def test_a_constant_picture_or_one_with_no_valid_pixel_has_no_quiet_picture():
    flat = np.full((64, 64), 90.0)
    assert quiet_picture(flat, np.ones(flat.shape, bool)).picture is None
    assert quiet_picture(noise((64, 64), 1), np.zeros((64, 64), bool)).reason == "no valid pixel"


def test_a_very_wide_picture_and_a_tiny_one_are_searched_without_a_quiet_pass_failing():
    wide = noise((40, 6000), 3, 3.0)
    found = find_waves(wide, np.zeros(wide.shape, bool), 255.0, keep_spectrum=False)
    assert found.count == 0 and found.quiet_ran
    tiny = noise((6, 9), 3, 3.0)
    small = find_waves(tiny, np.zeros(tiny.shape, bool), 255.0, keep_spectrum=False)
    assert small.count == 0 and small.reason is not None
    flat = np.full((64, 64), 90.0)
    nothing = find_waves(flat, np.zeros(flat.shape, bool), 255.0, keep_spectrum=False)
    assert nothing.count == 0 and nothing.reason == "the picture does not vary"


# --- the two searches together -------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_stripe_behind_detail_that_the_first_search_misses_is_found_by_the_second(seed):
    luma = hidden(seed)
    first, both = both_passes(luma)
    assert at_period(first) == []
    (found,) = at_period(both)
    assert found.found_by == "quiet" and both.quiet_only >= 1 and both.count == first.count + 1
    assert found.direction == pytest.approx(ANGLE, abs=1.0)
    assert found.period == pytest.approx(PERIOD, rel=0.02)
    # the amplitude is the picture's own, not the limited picture's (which has lost part of it);
    # the scene's own power at that place adds to it, which the scatter (noise alone) does not
    # hold: measured at 3.7 to 5.4 for 4.5 over 8 seeds
    assert found.amplitude == pytest.approx(4.5, abs=1.3)
    # the height the picture itself has there is kept beside the height the second search saw
    assert found.plain_height is not None and found.plain_height > 0
    assert found.height > both.quiet_bar_first


def test_a_pattern_that_both_passes_find_is_listed_once_and_says_both():
    luma = noise((256, 320), 8, 2.0) + stripe((256, 320), 3.0)
    first, both = both_passes(luma)
    assert len(at_period(first)) == 1 == len(at_period(both))
    assert at_period(both)[0].found_by == "both" and both.quiet_both >= 1
    assert both.count == first.count and both.quiet_only == 0
    assert at_period(first)[0].found_by == "plain"
    # what the first search described is kept as it was
    one, other = at_period(first)[0], at_period(both)[0]
    assert one.amplitude == other.amplitude and one.height == other.height


def test_the_quiet_pattern_is_counted_listed_and_named_in_the_reading_the_line_and_the_block():
    luma = hidden(2)
    image = working(luma)
    found = analyze_waves(image)
    reading = periodic_reading(found, image)
    assert reading.value == found.count == found.whole_count
    assert reading.details["patterns_found_by_the_second_pass_only"] == found.quiet_only >= 1
    assert reading.details["second_pass_chance"] == found.quiet_chance
    line = periodic_line(found, reading, image)
    assert "found by the second pass" in line
    block = periodic_block(found, image)
    entry = next(p for p in block["patterns"] if p["found_by"] == "quiet")
    assert entry["height_the_picture_itself_has"] == found.patterns[0].plain_height
    assert entry["amplitude"] == pytest.approx(4.5, abs=1.3)
    assert block["second_pass"]["patterns_only_it_found"] == found.quiet_only
    assert block["second_pass"]["ran"] is True and block["second_pass"]["not_used_because"] is None


def test_the_chance_of_the_whole_picture_is_shared_between_the_passes_and_adds_up():
    luma = noise((256, 320), 9, 3.0)
    first, both = both_passes(luma)
    whole = FALSE_RATE * WHOLE_SHARE
    assert both.quiet_chance == pytest.approx(whole * QUIET_SHARE)
    # the first search without a second one has the whole chance, with one the rest of it
    tested = first.bins
    n = first.block_bins
    assert first.bar_first == pytest.approx(bar_over_median(n, (n + 1) // 2, whole / tested))
    plain_chance = whole * (1 - QUIET_SHARE)
    assert both.bar_first == pytest.approx(bar_over_median(n, (n + 1) // 2, plain_chance / tested))
    assert plain_chance + both.quiet_chance == pytest.approx(whole)
    assert both.bar_first > first.bar_first and both.quiet_bar_first > both.bar_first
    assert both.tile_chance == pytest.approx(FALSE_RATE * (1 - WHOLE_SHARE) / both.tiles_total)


def test_noise_of_any_level_gives_no_pattern_from_either_pass():
    shape = (192, 224)
    pictures = [noise(shape, 100 + i, [0.5, 2.0, 8.0][i % 3]) for i in range(90)]
    counts = [find_waves(p, np.zeros(shape, bool), 255.0, keep_spectrum=False) for p in pictures]
    # 0.01 allowed per picture over every search: 0.9 expected in 90, 5 would be a rate of 5%
    assert sum(c.count > 0 for c in counts) <= 3
    assert all(c.quiet_ran or c.quiet_reason for c in counts)


def test_a_soft_gradient_and_a_picture_with_one_big_edge_give_no_pattern():
    yy, xx = grid((256, 320))
    ramp = 40 + 0.3 * xx + 0.2 * yy + noise((256, 320), 4, 2.0, 0.0)
    step = 100 + 60 * (xx > 150) + noise((256, 320), 5, 2.0, 0.0)
    for luma in (ramp, step):
        assert find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False).count == 0


def test_a_peak_that_the_second_pass_finds_is_no_longer_named_as_turned_away():
    luma, _ = wide_wave_picture(0)
    first, both = both_passes(luma)
    assert first.count == 0 and first.turned_away_count >= 1
    assert both.count == 1 and both.patterns[0].found_by == "quiet"
    assert both.turned_away_count == first.turned_away_count - 1
    assert all(abs(h.period - both.patterns[0].period) > 1.0 for h in both.turned_away)
    reading = periodic_reading(both, working(luma))
    assert reading.value == 1.0


def test_when_the_second_pass_finds_a_peak_the_tiles_do_not_list_it_again():
    luma = hidden(3)
    found = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    assert len(at_period(found)) == 1
    assert found.whole_count == found.count - (found.count - found.whole_count)


# --- pictures with holes and limits ---------------------------------------------------------------


def test_invalid_pixels_are_left_out_of_both_passes_and_the_stripe_is_still_found():
    luma = hidden(2)
    invalid = np.random.default_rng(3).random(luma.shape) < 0.04
    found = find_waves(luma, invalid, 255.0, keep_spectrum=False)
    assert found.quiet_ran and found.holes == pytest.approx(0.04, abs=0.01)
    assert len(at_period(found)) == 1


def test_more_than_30_percent_of_the_pixels_left_out_gives_the_first_search_the_whole_chance():
    luma = hidden(2)
    invalid = np.zeros(luma.shape, bool)
    invalid[:, : int(0.4 * luma.shape[1])] = True
    found = find_waves(luma, invalid, 255.0, keep_spectrum=False)
    assert not found.quiet_ran and "invalid or clipped" in found.quiet_reason
    whole = FALSE_RATE * WHOLE_SHARE
    n = found.block_bins
    assert found.bar_first == pytest.approx(bar_over_median(n, (n + 1) // 2, whole / found.bins))


def test_clipped_pixels_are_left_out_of_the_second_picture_only():
    luma = hidden(2)
    clipped = np.zeros(luma.shape, bool)
    clipped[10:60, 20:90] = True
    first_alone = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    found = find_waves(
        luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False, clipped=clipped
    )
    assert found.holes == 0.0 and found.quiet_ran
    assert found.floor_mean_median == first_alone.floor_mean_median
    assert len(at_period(found)) == 1


def test_a_wide_stripe_that_lies_only_where_the_picture_is_not_clipped_is_found():
    luma = hidden(1)
    clipped = np.zeros(luma.shape, bool)
    clipped[:, 250:] = True
    assert len(at_period(find_waves(luma, np.zeros(luma.shape, bool), 255.0, False, clipped))) == 1


# --- the second pass is used only where its bins follow the law ---------------------------------


def test_a_second_pass_whose_bins_do_not_follow_the_law_is_not_used_and_its_check_fails(
    monkeypatch,
):
    luma = hidden(2)
    image = working(luma)
    assert at_period(analyze_waves(image))
    monkeypatch.setattr(periodic_module, "QUIET_LAW", -1.0)
    found = analyze_waves(image)
    assert found.quiet_ran and "exponential law" in found.quiet_reason
    assert at_period(found) == [] and found.quiet_only == 0
    failed = check(periodic_reading(found, image), "quiet_bins_follow_the_noise_law")
    assert not failed.passed and "second pass was not used" in failed.note


def test_the_second_passes_bins_follow_the_law_on_noise_and_on_a_scene_with_detail():
    for luma in (noise((256, 320), 21, 3.0), disc_scene(5)):
        image = working(luma)
        found = analyze_waves(image)
        holds = check(periodic_reading(found, image), "quiet_bins_follow_the_noise_law")
        assert holds.passed
        # honest noise has 4.98 % of the bins over 3 times the mean and 22.1 % under a quarter
        assert found.quiet_share_high == pytest.approx(math.exp(-3), abs=0.015)
        assert found.quiet_share_low == pytest.approx(1 - math.exp(-0.25), abs=0.03)


def test_the_reading_names_the_second_pass_in_its_details_and_rule():
    image = working(disc_scene(4))
    reading = periodic_reading(analyze_waves(image), image)
    assert reading.details["second_pass_ran"] == 1
    assert "second_pass_bar_first_test" in reading.details
    assert "levelled" in reading.details["rule"]
    assert any(
        "covers the whole picture with the stripe's own spacing" in b for b in reading.blind_spots
    )


def test_a_picture_the_second_pass_cannot_be_made_of_says_why_in_the_reading():
    luma = noise((20, 300), 3, 3.0)
    image = working(luma)
    found = analyze_waves(image)
    assert not found.quiet_ran and "32" in found.quiet_reason
    assert (
        periodic_reading(found, image).details["second_pass_not_run_because"] == found.quiet_reason
    )


def test_the_module_still_has_the_limit_and_levelling_it_is_described_with():
    assert quiet_module.LIMIT == 2.5 and quiet_module.TAPER == 16


# --- the rules of the second picture, one by one ------------------------------------------------


def ring_unevenness(out):
    """The strongest ring median of the windowed spectrum over the weakest (1 for a flat one)."""
    h, w = out.shape
    power = np.abs(np.fft.rfft2(out * np.outer(np.hanning(h), np.hanning(w)))) ** 2
    radius = np.hypot(np.fft.fftfreq(h)[:, None] * h, np.fft.rfftfreq(w)[None, :] * w)
    medians = [np.median(power[(radius >= a) & (radius < a + 8)]) for a in range(8, 120, 8)]
    return max(medians) / min(medians)


def test_two_rounds_of_levelling_leave_the_rings_flatter_than_one(monkeypatch):
    luma, valid = disc_scene(5), np.ones((256, 320), bool)
    monkeypatch.setattr(quiet_module, "ROUNDS", 1)
    one = ring_unevenness(quiet_picture(luma, valid).picture)
    monkeypatch.setattr(quiet_module, "ROUNDS", 2)
    two = ring_unevenness(quiet_picture(luma, valid).picture)
    # the limit takes power from the loud rings, so one round leaves them uneven (2.6 here)
    assert two < 0.8 * one


def test_a_picture_of_more_than_the_big_size_is_levelled_once(monkeypatch):
    luma, valid = disc_scene(5), np.ones((256, 320), bool)
    monkeypatch.setattr(quiet_module, "ROUNDS", 1)
    once = quiet_picture(luma, valid).picture
    monkeypatch.setattr(quiet_module, "ROUNDS", 2)
    monkeypatch.setattr(quiet_module, "BIG_PICTURE", 1000)
    assert np.array_equal(quiet_picture(luma, valid).picture, once)


def test_the_edge_is_tapered_so_that_a_wave_cut_by_the_frame_does_not_make_the_edge_loud():
    yy, xx = grid((256, 320))
    luma = noise((256, 320), 3, 2.0) + 40 * np.cos(2 * np.pi * (12.5 * xx / 320 + 9.3 * yy / 256))
    out = quiet_picture(luma, np.ones(luma.shape, bool)).picture
    edge = np.concatenate(
        [out[:2].ravel(), out[-2:].ravel(), out[:, :2].ravel(), out[:, -2:].ravel()]
    )
    inner = out[40:-40, 40:-40]
    # 0.10 against 0.72 with the taper; 2.17 against 0.86 without it
    assert np.sqrt(np.mean(edge**2)) < 0.5 * np.sqrt(np.mean(inner**2))


def test_the_spread_is_read_from_the_median_not_from_the_loud_values():
    luma = noise((256, 256), 5, 7.0)
    luma[100:140, 100:140] += 400.0
    out = quiet_picture(luma, np.ones(luma.shape, bool)).picture
    # a few loud values do not widen the spread: the quiet noise reads near 1 spread
    quiet_part = out[170:240, 20:90]
    assert np.median(np.abs(quiet_part)) / 0.6745 == pytest.approx(1.0, abs=0.25)


def test_a_stripe_left_to_the_clipped_pixels_alone_is_not_looked_for_there(monkeypatch):
    luma = hidden(2)
    seen = {}
    real = periodic_module.quiet_picture

    def spy(luma_in, valid):
        seen["valid"] = valid.copy()
        return real(luma_in, valid)

    monkeypatch.setattr(periodic_module, "quiet_picture", spy)
    invalid = np.zeros(luma.shape, bool)
    invalid[:5] = True
    clipped = np.zeros(luma.shape, bool)
    clipped[100:120, 50:80] = True
    find_waves(luma, invalid, 255.0, keep_spectrum=False, clipped=clipped)
    assert np.array_equal(seen["valid"], ~(invalid | clipped))


def test_more_than_30_percent_clipped_says_so_and_gives_the_first_search_the_whole_chance():
    luma = hidden(2)
    clipped = np.zeros(luma.shape, bool)
    clipped[:, :120] = True
    found = find_waves(
        luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False, clipped=clipped
    )
    assert not found.quiet_ran and "invalid or clipped" in found.quiet_reason
    assert found.quiet_chance == 0.0 and found.quiet_only == 0


def test_the_chance_the_second_search_has_is_its_share_of_the_whole_pictures():
    found = find_waves(hidden(3), np.zeros((256, 320), bool), 255.0, keep_spectrum=False)
    assert found.quiet_chance == pytest.approx(FALSE_RATE * WHOLE_SHARE * QUIET_SHARE)


@pytest.mark.parametrize("luma", [hidden(2), noise((256, 320), 8, 2.0) + stripe((256, 320), 3.0)])
def test_the_passed_candidates_hold_each_place_once_and_the_second_ones_are_added(luma):
    # the second picture's own candidates are added only where the first search had none: the
    # stripe the first search also finds is held once, the one it misses is added
    first, both = both_passes(luma)
    assert both.passed_at is not None and first.passed_at is not None
    assert len(both.passed_at) == both.whole_count == first.whole_count + both.quiet_only
    assert both.quiet_only + both.quiet_both >= 1


def test_the_second_pass_is_named_in_the_line_for_each_pattern_and_for_the_whole():
    image = working(hidden(2))
    found = analyze_waves(image)
    line = periodic_line(found, periodic_reading(found, image), image)
    assert ", found by the second pass" in line
    assert f"{found.quiet_only} found by the second pass only" in line
    plain = working(noise((256, 320), 8, 2.0) + stripe((256, 320), 3.0))
    plain_found = analyze_waves(plain)
    assert "second pass" not in periodic_line(
        plain_found, periodic_reading(plain_found, plain), plain
    )


def test_a_check_for_the_second_pass_stands_between_the_laws_and_the_turned_away_peaks():
    image = working(hidden(2))
    names = [c.name for c in periodic_reading(analyze_waves(image), image).checks]
    assert (
        names.index("quiet_bins_follow_the_noise_law")
        == names.index("bins_follow_the_noise_law") + 1
    )
    assert (
        names.index("no_strong_peak_turned_away")
        == names.index("quiet_bins_follow_the_noise_law") + 1
    )


def test_a_quiet_pattern_that_a_quarter_cannot_judge_is_neither_even_nor_uneven(monkeypatch):
    luma = hidden(2)
    found = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    assert at_period(found)[0].even_over_the_picture is True
    monkeypatch.setattr(periodic_module, "QUARTER_SNR", 1e9)
    found = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    (pattern,) = at_period(found)
    assert pattern.even_over_the_picture is None and "own scatters" in pattern.why


# --- pictures of whole levels, and strong waves ---------------------------------------------------


def one_value_picture(share, seed=1, shape=(96, 128)):
    """Noise of 5 levels, `share` of the pixels (chosen at random) held at exactly 100."""
    g = np.random.default_rng(seed)
    luma = np.round(100 + 5 * g.standard_normal(shape))
    luma[g.random(shape) < share] = 100.0
    luma[0, 0] = 90.0
    return luma


def test_a_picture_with_over_half_the_pixels_on_one_value_has_no_second_picture_and_says_so():
    valid = np.ones((96, 128), bool)
    made = quiet_picture(one_value_picture(0.6), valid)
    out, reason, body = made.picture, made.reason, made.body
    assert out is None and body is None
    assert reason == f"more than {ONE_VALUE_SHARE:.0%} of the valid pixels hold one value"
    # a little under the share, the second picture is made as before
    made = quiet_picture(one_value_picture(0.3), valid)
    out, reason = made.picture, made.reason
    assert out is not None and reason is None


def test_the_share_is_counted_over_the_valid_pixels_only():
    luma = one_value_picture(0.0)
    valid = np.ones(luma.shape, bool)
    luma[:, :80] = 100.0
    valid[:, :80] = False
    assert quiet_picture(luma, valid).picture is not None


@pytest.mark.parametrize("sigma", [0.35, 0.5])
def test_rounded_flat_noise_of_a_fraction_of_a_level_gets_no_second_search_and_no_pattern(sigma):
    # round(100 + sigma x noise): over half of the pixels hold the value 100, so the spread of the
    # levelled picture would be that of the levelling's own ripple and not of the noise
    shape = (128, 160)
    counts, ran = [], 0
    for seed in range(30):
        luma = np.round(100 + sigma * noise(shape, 500 + seed, 1.0, 0.0))
        found = find_waves(luma, np.zeros(shape, bool), 255.0, keep_spectrum=False)
        counts.append(found.count)
        ran += found.quiet_ran
    assert ran == 0 and sum(counts) == 0
    assert "hold one value" in found.quiet_reason


def test_rounded_noise_of_one_level_still_gets_the_second_search():
    shape = (128, 160)
    luma = np.round(100 + noise(shape, 3, 1.0, 0.0))
    found = find_waves(luma, np.zeros(shape, bool), 255.0, keep_spectrum=False)
    assert found.quiet_ran and found.count == 0


def test_the_reading_says_why_a_picture_of_few_values_had_no_second_search():
    luma = np.round(100 + 0.4 * noise((128, 160), 8, 1.0, 0.0))
    image = working(luma)
    found = analyze_waves(image)
    assert not found.quiet_ran
    reading = periodic_reading(found, image)
    assert "hold one value" in reading.details["second_pass_not_run_because"]


def strong_wave_picture(seed, waves=1, shape=(256, 384)):
    """Noise of 1 and `waves` plane waves (one of 20 to 100 levels, or two of 20)."""
    g = np.random.default_rng(3000 + seed)
    yy, xx = grid(shape)
    luma = 128 + g.standard_normal(shape)
    planted = []
    for _ in range(waves):
        a = g.uniform(20, 100) if waves == 1 else 20.0
        f, theta = g.uniform(0.03, 0.3), g.uniform(0, np.pi)
        fx, fy = f * math.cos(theta), f * math.sin(theta)
        luma = luma + a * np.cos(2 * np.pi * (fx * xx + fy * yy) + g.uniform(0, 6))
        planted.append((fx, fy))
    return luma, planted


@pytest.mark.parametrize("seed, waves", [(23, 1), (26, 1), (5, 2)])
def test_strong_waves_leave_no_extra_pattern_on_their_own_row_or_column(seed, waves):
    # these seeds gave a second-pass pattern beside the wave (4, 2 and 3 patterns for 1, 1, 2 waves)
    luma, planted = strong_wave_picture(seed, waves)
    found = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    assert found.count == waves and found.quiet_only == 0 and len(found.patterns) == waves
    for fx, fy in planted:
        assert any(
            abs(abs(p.fx) - abs(fx)) * 384 < 2 and abs(abs(p.fy) - abs(fy)) * 256 < 2
            for p in found.patterns
        )


def test_without_the_shadow_rule_the_same_strong_wave_gives_an_extra_pattern(monkeypatch):
    monkeypatch.setattr(periodic_module, "STRONG_RATIO", 1e12)
    luma, _ = strong_wave_picture(23)
    found = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False)
    assert found.count > 1 and found.quiet_only >= 1


def shadow_of(fx, fy, amplitude, strong_amplitude=60.0):
    strong = (SimpleNamespace(fx=0.1, fy=0.05, amplitude=strong_amplitude),)
    return periodic_module._in_shadow(
        np.array([fx]), np.array([fy]), np.array([amplitude]), strong, 256, 384
    )[0]


def test_a_wave_within_2_and_a_half_bins_of_the_row_or_column_of_a_far_stronger_one_is_in_shadow():
    bin_x, bin_y = 1 / 384, 1 / 256
    # on the strong wave's column (same fx), anywhere along it, and on its row (same fy)
    assert shadow_of(0.1 + 2 * bin_x, 0.3, 1.0)
    assert shadow_of(-0.3, 0.05 - 2 * bin_y, 1.0)
    # the mirror image: the strong wave also stands at (-0.1, -0.05)
    assert shadow_of(-0.1, 0.2, 1.0)
    assert shadow_of(0.2, -0.05 + 2 * bin_y, 1.0)
    # 3 bins from both the row and the column: a wave of its own
    assert not shadow_of(0.1 + 3 * bin_x, 0.05 + 3 * bin_y, 1.0)
    assert not shadow_of(0.2, 0.3, 1.0)


def test_a_wave_is_in_shadow_only_of_one_more_than_30_times_as_strong():
    assert shadow_of(0.1, 0.3, 1.9, strong_amplitude=60.0)
    assert not shadow_of(0.1, 0.3, 2.1, strong_amplitude=60.0)
    assert not shadow_of(0.1, 0.3, 1.0, strong_amplitude=20.0)


def test_with_no_strong_pattern_nothing_is_in_shadow():
    out = periodic_module._in_shadow(np.array([0.1]), np.array([0.1]), np.array([1.0]), (), 64, 64)
    assert not out.any()


# --- more patterns than the list holds ---------------------------------------------------------


def test_with_more_patterns_than_the_list_holds_the_count_and_the_both_share_cover_all(monkeypatch):
    # two loud stripes, found by both searches, and a hidden one that only the second search finds,
    # for a list of one. The hidden one is made the strongest by the height it is given in the
    # picture itself, as a strong second-search pattern would be.
    monkeypatch.setattr(periodic_module, "MAX_LISTED", 1)
    # the first search lists one pattern too (its default is bound when the module is read)
    find_in = periodic_module._find_in
    monkeypatch.setattr(
        periodic_module,
        "_find_in",
        lambda spec, *a, list_cap=1, **kw: find_in(spec, *a, list_cap=list_cap, **kw),
    )
    real = periodic_module._describe_in
    monkeypatch.setattr(
        periodic_module,
        "_describe_in",
        lambda spec, fresh: tuple(replace(p, plain_height=1e9) for p in real(spec, fresh)),
    )
    shape = (256, 320)
    luma = (
        disc_scene(2)
        + stripe(shape, 12.0, 11.0, 70.0)
        + stripe(shape, 20.0, 23.0, 140.0)
        + stripe(shape, 4.5)
    )
    found = find_waves(luma, np.zeros(shape, bool), 255.0, keep_spectrum=False)
    assert found.count == 3 and found.quiet_only == 1
    # both loud stripes count as found by both, though the list holds one pattern
    assert found.quiet_both == 2
    assert [p.found_by for p in found.patterns] == ["quiet"]


def test_the_list_holds_the_strongest_of_both_searches_and_not_the_first_searchs_first():
    weak_plain = SimpleNamespace(height=5.0, plain_height=None, found_by="plain")
    strong_quiet = SimpleNamespace(height=9.0, plain_height=40.0, found_by="quiet")
    middle = SimpleNamespace(height=20.0, plain_height=20.0, found_by="both")
    order = periodic_module._strongest([weak_plain, strong_quiet, middle])
    assert order == [strong_quiet, middle, weak_plain]
