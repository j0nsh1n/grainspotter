"""The weakest wave found 19 times in 20: the height a wave over the whole picture needs.

Expected values come from the maths of wavelimit.py and periodic.py, not from its output: the power
a bin must have to pass the search is the one the search itself demands (a bin set just over and
just under it passes and does not); the height of a cosine that reaches a power follows from the
window's sum and its response off the bin's centre; white noise has a floor whose mean is S2 sigma^2
and a first bar that is the least a wave must beat; and a wave planted at the stated height is
found about 19 times in 20, at half of it far less often.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_periodic import grid, noise, wave
from test_quiet import disc_scene

from noise_analyzer import periodic as periodic_module
from noise_analyzer.cli import waves_line
from noise_analyzer.periodic import (
    BLIND_SPOTS,
    FALSE_RATE,
    LIMIT_BANDS,
    MIN_RADIUS,
    WHOLE_SHARE,
    BandLimit,
    Waves,
    _find_in,
    _hann_kernel,
    _line_chance,
    _line_needs,
    _line_verdict,
    _origins,
    _ring_bar,
    _ring_test,
    _spectrum,
    bar_over_median,
    find_waves,
    limit_entries,
    periodic_reading,
    waves_block,
)
from noise_analyzer.periodic_added import added_waves, added_waves_block
from noise_analyzer.quiet import quiet_picture
from noise_analyzer.wavelimit import (
    MIN_PLACES,
    PLACES,
    Searched,
    _places,
    height_for,
    limit_words,
    power_needed,
    wave_limits,
)


def whole(luma, **kw):
    return find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False, **kw)


def hann_sums(shape):
    """S1 and S2 of the two-dimensional Hann window of `shape`."""
    wy, wx = np.hanning(shape[0]), np.hanning(shape[1])
    return float(wy.sum() * wx.sum()), float((wy**2).sum() * (wx**2).sum())


def heights(found):
    return [b.height for b in found.limits]


# --- the scenes the waves are planted in ---


def marks(shape, seed):
    """Text-like marks: short dark bars on a light ground, with a little noise."""
    g = np.random.default_rng(seed)
    pixels = np.full(shape, 200.0)
    for _ in range(int(shape[0] * shape[1] / 90)):
        y, x = g.integers(0, shape[0] - 12), g.integers(0, shape[1] - 8)
        h, w = g.integers(2, 12), g.integers(1, 6)
        pixels[y : y + h, x : x + w] = g.uniform(30, 90)
    return pixels + 2.0 * g.standard_normal(shape)


def soft(shape, seed):
    """Soft coloured noise: white noise filtered to fall as 1 / f, with a little white on top."""
    g = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    coloured = np.fft.ifft2(np.fft.fft2(g.standard_normal(shape)) / (f + 0.02)).real
    return 128 + 14 * coloured / coloured.std() + 1.5 * g.standard_normal(shape)


SCENES = {
    "white noise": lambda seed: noise((192, 256), seed, 4.0),
    "marks": lambda seed: marks((192, 256), seed),
    "soft noise": lambda seed: soft((192, 256), seed),
    "detail on a calm ground": lambda seed: disc_scene(seed, shape=(192, 256), discs=40),
}


def planted_places(shape, band, count, seed):
    """`count` waves (period, angle in degrees, phase) of a band that the search looks at: at
    least MIN_RADIUS cycles across the picture along their direction."""
    g = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        period = math.exp(g.uniform(math.log(max(band[0], 2.05)), math.log(band[1])))
        angle = g.uniform(-90, 90)
        fx, fy = math.cos(math.radians(angle)) / period, math.sin(math.radians(angle)) / period
        if math.hypot(fx * shape[1], fy * shape[0]) >= MIN_RADIUS and fx < 0.5 and abs(fy) < 0.5:
            out.append((period, angle, g.uniform(0, 2 * math.pi)))
    return out


def is_found(found, shape, period, angle):
    fx, fy = math.cos(math.radians(angle)) / period, math.sin(math.radians(angle)) / period
    return any(
        p.scope == "whole picture"
        and math.hypot((p.fx - fx) * shape[1], (p.fy - fy) * shape[0]) < 1.5
        for p in found.patterns
    )


# --- white noise: the floor and the first bar alone decide ---


def first_bar_height(found, shape, sigma):
    """The height of a cosine that only just passes the first bar over the floor of white noise
    (the floor's median is ln 2 times its mean S2 sigma^2), on the centre of a bin of a window
    that has S1 as its sum: A = 2 sqrt(power) / S1."""
    s1, s2 = hann_sums(shape)
    bar = bar_over_median(
        found.block_bins, (found.block_bins + 1) // 2, FALSE_RATE * WHOLE_SHARE / found.bins
    )
    return 2 * sigma * math.sqrt(bar * math.log(2) * s2) / s1


@pytest.mark.parametrize("seed", [3, 4])
def test_the_limit_for_white_noise_stands_between_the_first_bar_alone_and_1_8_times_it(seed):
    shape, sigma = (256, 256), 3.0
    found = whole(noise(shape, seed, sigma), quiet=False)
    bare = first_bar_height(found, shape, sigma)
    for band in found.limits:
        assert band.height is not None and band.places >= MIN_PLACES
        # the angle to the noise of its bin takes more than the bare bar and the offset from the
        # bin's centre costs more, but the first bar is nearly all there is to pass
        assert bare <= band.height <= 1.8 * bare


def test_the_limit_for_white_noise_doubles_when_the_spread_doubles():
    z = np.random.default_rng(5).standard_normal((256, 256))
    one = whole(128 + 3.0 * z, quiet=False)
    two = whole(128 + 6.0 * z, quiet=False)
    for a, b in zip(heights(one), heights(two), strict=True):
        assert b == pytest.approx(2 * a, rel=0.03)


def test_the_limit_for_white_noise_falls_as_one_over_the_root_of_the_pixels():
    small = whole(noise((256, 256), 6, 3.0), quiet=False)
    large = whole(noise((512, 512), 7, 3.0), quiet=False)
    # four times the pixels, half the height
    for a, b in zip(heights(small), heights(large), strict=True):
        assert a / b == pytest.approx(2.0, rel=0.1)


# --- the power a bin must have is what the search demands ---


def noise_search(seed=11, shape=(256, 256), sigma=3.0):
    luma = noise(shape, seed, sigma)
    spec = _spectrum(luma, np.zeros(shape, bool))
    rate = FALSE_RATE * WHOLE_SHARE
    found = _find_in(spec, False, rate, False)
    return spec, found, rate


def drawn_bins(spec, count=14, seed=0):
    """Bins (v, u) of the draw over the four bands, not on a column that is its own mirror."""
    g = np.random.default_rng(seed)
    v, u = [], []
    for low, high in LIMIT_BANDS:
        at_v, at_u = _places(g, spec.rows, spec.cols, low, high)
        v.extend(np.rint(at_v).astype(int)[:count])
        u.extend(np.rint(at_u).astype(int)[:count])
    v, u = np.array(v), np.array(u)
    keep = (u > 0) & (2 * u < spec.cols)
    return v[keep], u[keep]


def passed(found, spec, v, u):
    at = found.passed_at
    return bool(
        np.any(
            (np.abs(at[:, 0] - u / spec.cols) < 1e-9) & (np.abs(at[:, 1] - v / spec.rows) < 1e-9)
        )
    )


def test_a_bin_just_over_the_power_needed_passes_the_search_and_just_under_does_not():
    spec, found, rate = noise_search()
    assert found.candidates == 0  # the chance then does not move with the bin that is set
    search = Searched(spec, found, rate)
    v, u = drawn_bins(spec)
    need = power_needed(search, v, u)
    assert np.isfinite(need).all() and (need > 0).all()
    for i in range(0, v.size, 3):
        for factor, wanted in ((1.01, True), (0.99, False)):
            power = spec.power.copy()
            power[v[i] % spec.rows, u[i]] = need[i] * factor
            result = _find_in(replace(spec, power=power), False, rate, False)
            assert passed(result, spec, v[i], u[i]) is wanted, (i, factor)


def with_power(spec, bins):
    """The spectrum with the power of the given bins (v, u, power) set."""
    power = spec.power.copy()
    for v, u, value in bins:
        power[v % spec.rows, u] = value
    return replace(spec, power=power)


def inside_bins(spec, count=12):
    """Drawn bins well inside the half plane, whose line to the centre is far from a diagonal
    (a diagonal line passes the corners of the ring test's square)."""
    v, u = drawn_bins(spec, count)
    keep = (u >= 6) & (u <= spec.cols // 2 - 6) & (np.abs(np.abs(v) - u) > 0.4 * u)
    return v[keep], u[keep]


def assert_tight(spec, rate, v, u, need, shape_of=lambda s: s):
    """A bin set to the power needed (a hair over, a hair under) passes the search (does not)."""
    for factor, wanted in ((1.01, True), (0.99, False)):
        trial = with_power(shape_of(spec), [(v, u, need * factor)])
        assert passed(_find_in(trial, False, rate, False), spec, v, u) is wanted


def test_a_strong_bin_beside_a_bin_is_what_the_bin_must_beat_to_be_the_strongest_there():
    spec, found, rate = noise_search(seed=13)
    v, u = inside_bins(spec)
    assert v.size >= 6
    nearby = [(1, 0), (0, -2), (-2, 2), (2, 1), (-1, -1), (0, 1)]
    for i in range(v.size):
        dv, du = nearby[i % len(nearby)]
        base = power_needed(Searched(spec, found, rate), v[i : i + 1], u[i : i + 1])[0]
        loud = with_power(spec, [(v[i] + dv, u[i] + du, 3 * base)])
        seen = _find_in(loud, False, rate, False)
        need = power_needed(Searched(loud, seen, rate), v[i : i + 1], u[i : i + 1])[0]
        assert need == pytest.approx(3 * base, rel=1e-12)
        assert_tight(loud, rate, v[i], u[i], need)


def test_a_ring_of_loud_bins_3_away_is_what_the_ring_test_demands_over_them():
    spec, found, rate = noise_search(seed=14)
    chance = _line_chance(rate, found.merged, found.candidates)
    v, u = inside_bins(spec)
    assert v.size >= 6
    for i in range(v.size):
        # four corners just under the first bar: no candidate of their own, but the 6th smallest of
        # the 8 bins round the bin is one of them
        loud = [
            (
                v[i] + a,
                u[i] + b,
                0.9 * found.bar_first * spec.floor_median[(v[i] + a) % spec.rows, u[i] + b],
            )
            for a in (-3, 3)
            for b in (-3, 3)
        ]
        ringed = with_power(spec, loud)
        need = power_needed(Searched(ringed, found, rate), v[i : i + 1], u[i : i + 1])[0]
        ring = (
            _ring_bar(chance)
            * _ring_test(ringed.power, v[i : i + 1], u[i : i + 1], spec.rows, spec.cols)[0]
        )
        assert need == pytest.approx(ring, rel=1e-12)
        assert_tight(ringed, rate, v[i], u[i], need)


@pytest.mark.parametrize("trend", [True, False])
def test_the_line_rule_the_search_uses_and_the_powers_it_demands_are_the_same_rule(trend):
    spec, found, rate = noise_search(seed=12)
    v, u = drawn_bins(spec, 20)
    floor = spec.floor_median[np.mod(v, spec.rows), u]
    chance = _line_chance(rate, found.merged, found.candidates)
    for origin in _origins(spec.rows, spec.cols):
        need = _line_needs(spec.power, v, u, floor, spec.rows, spec.cols, origin, chance, trend)
        demanded = np.maximum(
            np.minimum(need.by_bins, need.by_pairs),
            np.minimum(need.high_by_bins, need.high_by_pairs),
        )
        keep = np.isfinite(demanded) & (demanded > 0)
        assert keep.sum() > 10
        for factor, wanted in ((1.001, True), (0.999, False)):
            ok, _ = _line_verdict(
                spec.power, v[keep], u[keep], demanded[keep] * factor, floor[keep],
                spec.rows, spec.cols, origin, chance, trend,
            )  # fmt: skip
            assert ok.all() == wanted and ok.any() == wanted


def test_the_chance_of_the_line_and_ring_tests_is_shared_over_the_candidates():
    assert _line_chance(0.005, 10, 40) == 0.005 / 10
    # a hump or a streak lifts many bins over the bar: a ninth of the candidates then
    assert _line_chance(0.005, 3, 90) == 0.005 / 10
    assert _line_chance(0.005, 0, 0) == 0.005


# --- the height of a cosine that reaches a power ---


def stub(power, s1):
    return Searched(SimpleNamespace(power=power, s1=s1, rows=power.shape[0]), None, 0.0)


@pytest.mark.parametrize(
    ("phase", "wanted"),
    [
        (0.0, lambda a, need: 2 * (math.sqrt(need) - a)),
        (math.pi, lambda a, need: 2 * (math.sqrt(need) + a)),
        (math.pi / 2, lambda a, need: 2 * math.sqrt(need - a * a)),
    ],
)
def test_the_height_that_reaches_a_power_follows_from_the_sum_of_the_bin_and_the_wave(
    phase, wanted
):
    a, need, s1 = 3.0, 100.0, 40.0
    search = stub(np.full((8, 5), a * a), s1)
    got = height_for(
        search,
        np.array([need]),
        np.array([2]),
        np.array([1]),
        np.zeros(1),
        np.zeros(1),
        np.array([phase]),
    )
    assert got[0] == pytest.approx(wanted(a, need) / s1)


def test_a_wave_at_the_height_given_reaches_the_power_in_the_spectrum_of_a_window():
    shape, (v0, u0) = (128, 160), (10.3, 20.4)
    wy, wx = np.hanning(shape[0]), np.hanning(shape[1])
    window = wy[:, None] * wx[None, :]
    yy, xx = grid(shape)
    need = 5000.0
    search = stub(np.zeros((shape[0], shape[1] // 2 + 1)), float(window.sum()))
    off_v, off_u = np.array([v0 - 10]), np.array([u0 - 20])
    height = height_for(
        search, np.array([need]), np.array([10]), np.array([20]), off_v, off_u, np.array([0.0])
    )[0]
    cosine = height * np.cos(2 * np.pi * (v0 * yy / shape[0] + u0 * xx / shape[1]) + 0.9)
    power = np.abs(np.fft.rfft2(window * cosine)) ** 2
    assert power[10, 20] == pytest.approx(need, rel=0.01)
    # the window's response off the centre of a bin: 1 at the centre, 0.85 half a bin off
    assert _hann_kernel(np.array([0.0, 0.5])) == pytest.approx([1.0, 0.8488], abs=1e-3)


# --- the second search ---


def test_the_gain_and_the_share_kept_turn_a_height_in_the_picture_into_its_height_in_the_second():
    shape, amplitude = (256, 256), 0.4
    luma = noise(shape, 21, 5.0) + wave(shape, 9.0, 20.0, amplitude)
    made = quiet_picture(luma, np.ones(shape, bool))
    assert made.picture is not None and made.gain is not None
    fx, fy = math.cos(math.radians(20.0)) / 9.0, math.sin(math.radians(20.0)) / 9.0
    yy, xx = grid(shape)
    # the wave's own size in the second picture, from the projection on a cosine and a sine
    # (the edge is tapered to nothing over 16 pixels, so the inner part is measured)
    inner = (slice(24, -24), slice(24, -24))
    phase = 2 * np.pi * (fx * xx + fy * yy)
    c, s = np.cos(phase)[inner], np.sin(phase)[inner]
    values = made.picture[inner]
    size = 2 * math.hypot((values * c).sum(), (values * s).sum()) / values.size
    v, u = round(fy * shape[0]), round(fx * shape[1])
    expected = amplitude * made.gain[v % shape[0], u] * made.kept
    assert size == pytest.approx(expected, rel=0.12)
    # a limit at 2.5 spreads keeps nearly all the values of noise
    assert made.kept == pytest.approx(0.988, abs=0.01)


def test_the_second_search_lowers_the_limit_where_the_scene_hides_a_wave_the_first_cannot_see():
    luma = disc_scene(4, shape=(192, 256), discs=40)
    both = whole(luma)
    first_only = whole(luma, quiet=False)
    assert both.quiet_ran and both.quiet_reason is None
    for a, b in zip(heights(both), heights(first_only), strict=True):
        assert a <= b * (1 + 1e-12)
    assert any(a < 0.8 * b for a, b in zip(heights(both), heights(first_only), strict=True))
    # the limit with the second search left out is the first search's own
    assert first_only.quiet_reason == "not asked for"
    search = Searched(
        _spectrum(luma, np.zeros(luma.shape, bool)), first_only, FALSE_RATE * WHOLE_SHARE
    )
    assert heights(first_only) == [b.height for b in wave_limits(search)]


def test_a_second_search_that_is_not_used_leaves_the_first_search_alone(monkeypatch):
    luma = disc_scene(4, shape=(192, 256), discs=40)
    monkeypatch.setattr(periodic_module, "_quiet_law_holds", lambda waves: False)
    off = whole(luma)
    assert off.quiet_ran and off.quiet_reason is not None
    # the first search kept the chance that the second one was to share, and stands alone
    rate = FALSE_RATE * WHOLE_SHARE * (1 - periodic_module.QUIET_SHARE)
    search = Searched(_spectrum(luma, np.zeros(luma.shape, bool)), off, rate)
    assert heights(off) == [b.height for b in wave_limits(search)]


# --- planted waves ---


def test_a_wave_planted_at_the_stated_height_is_found_and_at_half_of_it_mostly_is_not():
    found_at = {1.0: 0, 0.5: 0}
    total = 0
    for name, make in SCENES.items():
        luma = make(31)
        limits = whole(luma).limits
        for k, band in enumerate(LIMIT_BANDS):
            assert limits[k].height is not None, (name, band)
            for period, angle, phase in planted_places(luma.shape, band, 6, 100 + k):
                total += 1
                for share in found_at:
                    picture = luma + wave(
                        luma.shape, period, angle, share * limits[k].height, phase
                    )
                    found_at[share] += is_found(whole(picture), luma.shape, period, angle)
    assert total == 96
    assert found_at[1.0] >= 0.85 * total, found_at
    assert found_at[0.5] <= 0.60 * total, found_at


# --- the numbers: the same twice, and the nulls with their reasons ---


def test_the_limits_are_the_same_on_two_runs():
    luma = SCENES["marks"](5)
    assert whole(luma).limits == whole(luma).limits


def test_the_bands_are_the_four_the_report_names_and_a_big_picture_has_all_the_places():
    found = whole(noise((256, 256), 8, 3.0))
    assert [(b.period_from, b.period_to) for b in found.limits] == [
        (2, 5),
        (5, 10),
        (10, 20),
        (20, 40),
    ]
    assert all(b.places > 0.9 * PLACES and b.reason is None for b in found.limits)


def test_a_small_picture_has_no_height_for_the_periods_it_cannot_hold_and_says_why():
    # 64 x 64: a wave needs 6 cycles across, so a period over 64 / 6 = 10.7 pixels (along an axis;
    # less along a diagonal) is not searched: the band of 20 to 40 has no place at all and the
    # band of 10 to 20 under a tenth of them (ln(10.7 / 10) / ln 2 of the periods)
    found = whole(noise((64, 64), 9, 3.0))
    by_band = {(b.period_from, b.period_to): b for b in found.limits}
    assert by_band[(2, 5)].height is not None and by_band[(5, 10)].height is not None
    for key in ((10, 20), (20, 40)):
        band = by_band[key]
        assert band.height is None and band.places < MIN_PLACES
        assert "cycles across the picture" in band.reason and str(MIN_PLACES) in band.reason
    assert by_band[(20, 40)].places == 0


def test_a_picture_with_no_floor_has_no_height_in_the_block_and_the_reading_and_says_why():
    flat = np.full((64, 64), 90.0)
    found = whole(flat)
    assert found.reason == "the picture does not vary" and found.limits == ()
    entries = waves_block(found, 1.0, "file units")["weakest_wave_found_19_of_20"]
    assert [(e["period_from"], e["period_to"]) for e in entries] == [
        (2, 5),
        (5, 10),
        (10, 20),
        (20, 40),
    ]
    for e in entries:
        assert e["height"] is None and e["height_in_8bit_levels"] is None and e["places"] == 0
        assert e["reason"] == "the picture does not vary"


def test_a_picture_with_the_second_search_off_still_gets_the_limit_of_the_first():
    found = whole(noise((192, 256), 10, 4.0), quiet=False)
    assert found.quiet_reason == "not asked for" and not found.quiet_ran
    assert all(h is not None for h in heights(found))


# --- the report, the reading and the printed line ---


def test_the_block_and_the_reading_give_each_band_in_file_units_and_in_levels():
    found = whole(noise((256, 256), 13, 3.0))
    block = waves_block(found, 0.5, "file units")
    entries = block["weakest_wave_found_19_of_20"]
    assert len(entries) == 4
    for e, band in zip(entries, found.limits, strict=True):
        assert set(e) == {
            "period_from",
            "period_to",
            "height",
            "height_in_8bit_levels",
            "places",
            "reason",
        }
        assert e["height"] == band.height and e["height_in_8bit_levels"] == pytest.approx(
            0.5 * band.height
        )
        assert e["places"] == band.places and e["reason"] is None
    # levels mean nothing when there is no factor
    assert all(e["height_in_8bit_levels"] is None for e in limit_entries(found, None))
    reading = periodic_reading(
        found, SimpleNamespace(white_assumed=False, above_white=False, white=255.0)
    )
    assert reading.details["weakest_wave_found_19_of_20"] == limit_entries(found, 1.0)


def test_the_difference_of_a_pair_carries_the_limit_too():
    difference = noise((192, 256), 14, 4.0, level=0.0) / 255
    found = added_waves(difference, np.ones(difference.shape, bool), None)
    entries = added_waves_block(found, 255.0)["weakest_wave_found_19_of_20"]
    assert len(entries) == 4 and all(e["height"] is not None for e in entries)
    assert entries[0]["height_in_8bit_levels"] == pytest.approx(255.0 * entries[0]["height"])


def test_the_line_says_in_plain_words_how_faint_a_wave_is_found_19_times_in_20():
    limits = (
        BandLimit(2, 5, 0.4, 300), BandLimit(5, 10, 0.8, 300),
        BandLimit(10, 20, 1.8, 300), BandLimit(20, 40, 4.5, 300),
    )  # fmt: skip
    assert limit_words(limits, 1.0) == (
        "a wave over the whole picture is found 19 times in 20 from 0.4 levels "
        "(period 2 to 5 pixels), 0.8 (5 to 10), 1.8 (10 to 20), 4.5 (20 to 40)"
    )
    # in file units the heights are scaled by what the caller gives, and no unit named without one
    assert "from 0.2 (period 2 to 5 pixels), 0.4 (5 to 10)" in limit_words(limits, 0.5).replace(
        " levels", ""
    )
    assert " levels" not in limit_words(limits, None)
    assert limit_words((), 1.0) == ""


def test_the_line_names_a_band_without_a_height_and_its_reason():
    limits = (BandLimit(2, 5, 0.4, 300), BandLimit(20, 40, None, 0, "too few places"))
    words = limit_words(limits, 1.0)
    assert "from 0.4 levels (period 2 to 5 pixels)" in words
    assert "for period 20 to 40 pixels no height is stated (too few places)" in words
    assert limit_words((BandLimit(2, 5, None, 0, "none"),), 1.0).startswith("no height is stated")


def test_the_printed_line_of_a_picture_ends_its_findings_with_the_limit():
    found = whole(noise((256, 256), 15, 3.0))
    result = periodic_reading(
        found, SimpleNamespace(white_assumed=False, above_white=False, white=255.0)
    )
    line = waves_line("repeating patterns", found, result, 1.0)
    assert "a wave over the whole picture is found 19 times in 20 from " in line
    assert line.index("none stands out") < line.index("found 19 times in 20")


def test_the_blind_spots_say_what_the_limit_does_not_cover():
    mine = [s for s in BLIND_SPOTS if "weakest_wave_found_19_of_20" in s]
    assert len(mine) == 1
    assert "part of the picture" in mine[0] and "n-th row" in mine[0] and "this picture" in mine[0]


# --- the search itself is as it was ---

# What the search of main (a267657, before the limit) gave on five made pictures, as (the count, the
# merged candidates, the candidates over the first bar, the first bar, the line bar, then each
# pattern's period, amplitude and height over the floor): the limit takes nothing from the search.
MAIN = {
    "noise": (0, 0, 0, 23.95935755396509, None, ()),
    "wave": (
        1, 1, 13, 24.21949486571255, 24.821660355471288,
        ((8.998387974914909, 4.0457405496517564, 11276.195515219892),),
    ),
    "detail": (
        1, 16, 189, 24.88166494745448, 49.85735737916305,
        ((16.98378738000746, 5.4413755489583995, 70.58114252414015),),
    ),
    "marks": (
        1, 71, 354, 23.93568510451799, 69.91372843526979,
        ((6.996885194613783, 18.04286479408396, 432.7849303925279),),
    ),
    "soft": (
        1, 14, 71, 23.93568510451799, 44.42687377252138,
        ((25.38084600731311, 9.173564168364075, 1089.397169708413),),
    ),
}  # fmt: skip


def made_pictures():
    shape = (192, 256)
    return {
        "noise": noise((200, 240), 3, 4.0),
        "wave": noise((256, 256), 4, 3.0) + wave((256, 256), 9.0, 30.0, 4.0),
        "detail": disc_scene(2) + wave((256, 320), 17.0, 30.0, 4.5, 0.4),
        "marks": marks(shape, 6) + wave(shape, 7.0, -40.0, 20.0),
        "soft": soft(shape, 7) + wave(shape, 25.0, 60.0, 8.0),
    }


def digest(found: Waves):
    return (
        found.count, found.merged, found.candidates, found.bar_first, found.bar_second,
        tuple((p.period, p.amplitude, p.height) for p in found.patterns),
    )  # fmt: skip


@pytest.mark.parametrize("name", sorted(MAIN))
def test_the_search_gives_what_main_gave_before_the_limit(name):
    got = digest(whole(made_pictures()[name]))
    want = MAIN[name]
    assert got[:3] == want[:3]
    assert got[3] == pytest.approx(want[3], rel=1e-9)
    assert (got[4] is None) == (want[4] is None) and (
        got[4] is None or got[4] == pytest.approx(want[4], rel=1e-9)
    )
    # The fit of a pattern sums over the pixels in as many threads as there are, which moves the
    # seventh digit; with one thread the values are main's to the last bit.
    assert [x for p in got[5] for x in p] == pytest.approx(
        [x for p in want[5] for x in p], rel=1e-6
    )


# --- a height that does not fit the picture's range ---


def test_a_band_whose_height_is_over_half_the_full_range_gets_no_height_and_the_reason():
    luma = disc_scene(4, shape=(192, 256), discs=40)
    search = Searched(
        _spectrum(luma, np.zeros(luma.shape, bool)),
        whole(luma, quiet=False),
        FALSE_RATE * WHOLE_SHARE,
    )
    free = wave_limits(search)
    assert [b.height is not None for b in free] == [True] * 4
    # the stated height of the last band is 50.93; the first three are lower
    capped = wave_limits(search, None, 100.0)
    assert [b.height for b in capped[:3]] == [b.height for b in free[:3]]
    last = capped[3]
    assert last.height is None and last.places == free[3].places
    assert "half the full range (50 in file units)" in last.reason
    assert "no wave that fits into the picture's range would be found 19 times in 20" in last.reason
    # just over half of the range the height stands; none means no cap
    assert wave_limits(search, None, 2 * free[3].height + 0.01)[3].height == free[3].height
    assert wave_limits(search, None, 2 * free[3].height - 0.01)[3].height is None
    assert [b.height for b in wave_limits(search, None, None)] == [b.height for b in free]


def test_find_waves_passes_the_full_range_to_the_limits():
    luma = disc_scene(4, shape=(192, 256), discs=40)
    wide = find_waves(luma, np.zeros(luma.shape, bool), 255.0, keep_spectrum=False, quiet=False)
    narrow = find_waves(luma, np.zeros(luma.shape, bool), 100.0, keep_spectrum=False, quiet=False)
    assert heights(narrow)[:3] == heights(wide)[:3]
    assert heights(wide)[3] is not None and heights(narrow)[3] is None
