"""The difference map (build step 2b, second half).

Every expected value comes from the algebra of the split, written in diffmap.py, and from
what each planted change must do to it: a patch of brightness adds its height to d and nothing
to t or u; contrast halved about the mean halves t; noise of sd s leaves s^2 in u^2, gives d a
scatter s / sqrt(n) and t a scatter s / sqrt(Sxx), and gives the detail part rank s^2 (the three
bands of the reference are three directions in a tile). A picture made from the reference's own
bands with a known slope for one band must read that slope, and a plain blur, which is a loss
of detail and nothing else, must leave almost nothing as unrelated.
"""

import contextlib
import json
import math
import re
import stat
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_compare import failed, noisy, scene

from noise_analyzer import diffmap, from_array
from noise_analyzer.cli import main, where_line
from noise_analyzer.compare import compare_all, comparison_block, map_block
from noise_analyzer.diffmap import (
    KERNEL_ERROR,
    TILE,
    kernel_error,
    kernel_reach_clear,
    reference_bands,
    resample,
    split_tiles,
    tile_edges,
    top_tiles,
)
from noise_analyzer.report import build_report, write_report

LEVEL = 1 / 255


def texture(shape, seed=0, sd=0.1):
    """Independent noise of sd `sd` around 0.5: contrast in every tile."""
    return 0.5 + sd * np.random.default_rng(seed).standard_normal(shape)


def band_limited(shape, shift=(0.0, 0.0), seed=1, n=60, fmax=0.3):
    """Random waves below `fmax` cycles per pixel, exact at any real shift (x, y)."""
    rg = np.random.default_rng(seed)
    angle = rg.uniform(0, 2 * np.pi, n)
    radius = np.sqrt(rg.uniform(0.01**2, fmax**2, n))
    fx, fy = radius * np.cos(angle), radius * np.sin(angle)
    phase = rg.uniform(0, 2 * np.pi, n)
    amp = radius**-0.5
    amp = amp / np.sqrt((amp**2).sum() / 2)
    rows = np.arange(shape[0])[:, None, None] - shift[1]
    cols = np.arange(shape[1])[None, :, None] - shift[0]
    return 0.5 + 0.12 * (amp * np.cos(2 * np.pi * (fx * cols + fy * rows) + phase)).sum(axis=2)


def one_over_f(shape, seed, sd=30 * LEVEL):
    """A scene with a 1/f spectrum, of standard deviation `sd` around 0.5."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None])
    f[0, 0] = 1
    noise = np.random.default_rng(seed).standard_normal(shape)
    a = np.fft.ifft2(np.fft.fft2(noise) / f).real
    return 0.5 + sd * (a - a.mean()) / a.std()


def gaussian_blur(a, sigma):
    f = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None])
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (np.pi * sigma * f) ** 2)).real


def tile(split, i, j):
    return slice(split.rows[i], split.rows[i + 1]), slice(split.columns[j], split.columns[j + 1])


# ---------- the tiles ----------


@pytest.mark.parametrize("n", [1, 5, 31, 32, 47, 48, 49, 64, 77, 100, 1000, 2160, 3840])
def test_the_tiles_cover_every_pixel_and_are_about_32_wide(n):
    edges = tile_edges(n)
    assert edges[0] == 0 and edges[-1] == n and (np.diff(edges) > 0).all()
    sizes = np.diff(edges)
    if n < 1.5 * TILE:
        assert len(sizes) == 1
    else:
        assert sizes.min() >= 21 and sizes.max() <= 48


# ---------- the identity ----------


@pytest.mark.parametrize("gain, offset", [(1.0, 0.0), (0.8, 0.03), (-0.6, 0.2)])
@pytest.mark.parametrize("shape", [(100, 77), (64, 64), (37, 200)])
def test_the_three_parts_add_up_to_the_aligned_difference_in_every_tile_and_overall(
    shape, gain, offset
):
    rg = np.random.default_rng(3)
    x = texture(shape, 1)
    y = 0.7 * x + 0.1 * rg.standard_normal(shape) + 0.05
    usable = rg.random(shape) > 0.1
    usable[: tile_edges(shape[0])[1], : tile_edges(shape[1])[1]] = False  # an empty tile
    split = split_tiles(x, y, usable, gain, offset)
    parts = split.brightness_ss + split.detail_ss + split.unrelated_ss
    truth = diffmap._tile_sums(
        np.where(usable, (y - gain * x - offset) ** 2, 0.0), split.rows, split.columns
    )
    assert np.allclose(parts, truth, rtol=1e-10, atol=1e-12)
    assert split.total_ss == pytest.approx(
        float(((y - gain * x - offset)[usable] ** 2).sum()), rel=1e-10
    )
    assert split.total_pixels == int(usable.sum())
    assert (split.pixels == 0).any()


def test_a_slope_that_could_not_be_read_puts_all_of_the_difference_in_the_unrelated_part():
    # Where the reference has no contrast (a tile of 0.5 exactly) t cannot be read: t = g.
    shape = (64, 96)
    x = texture(shape, 2)
    x[:32, :32] = 0.5
    y = x + 0.05 * np.random.default_rng(1).standard_normal(shape) + 0.02
    split = split_tiles(x, y, np.ones(shape, bool), 1.0, 0.0)
    assert not split.readable[0, 0] and split.readable[1, 1]
    assert split.detail_ss[0, 0] == 0
    block = (slice(0, 32), slice(0, 32))
    # r = yh - g xh over the tile, and u^2 divides by n - 1.
    r = (y[block] - y[block].mean()) - (x[block] - x[block].mean())
    assert split.unrelated_ss[0, 0] == pytest.approx(float((r**2).sum()), rel=1e-10)
    assert split.unrelated[0, 0] == pytest.approx(
        math.sqrt((r**2).sum() / (32 * 32 - 1)), rel=1e-10
    )
    assert split.slope[0, 0] == 1.0 and math.isnan(split.slope_over_gain()[0, 0])
    assert split.unreadable_tiles == 1


def test_tiles_with_one_or_two_pixels_and_none_are_handled():
    shape = (64, 64)
    x, y = texture(shape, 1), texture(shape, 2)
    usable = np.zeros(shape, bool)
    usable[0, 0] = True  # one pixel in tile (0, 0)
    usable[40, 40:42] = True  # two in tile (1, 1)
    split = split_tiles(x, y, usable, 1.0, 0.0)
    assert split.pixels[0, 0] == 1 and split.pixels[1, 1] == 2 and split.pixels[0, 1] == 0
    assert not split.readable.any()
    assert math.isnan(split.unrelated[0, 0]) and not math.isnan(split.unrelated[1, 1])
    assert math.isnan(split.brightness[0, 1]) and split.brightness_ss[0, 1] == 0
    assert split.total_ss == pytest.approx(float(((y - x)[usable] ** 2).sum()), rel=1e-10)


# ---------- planted changes ----------


def test_a_patch_10_levels_brighter_in_one_tile_gives_d_10_there_and_0_elsewhere():
    shape = (256, 256)
    x = texture(shape, 4)
    y = x.copy()
    rows, cols = tile(split_tiles(x, y, np.ones(shape, bool)), 3, 5)
    y[rows, cols] += 10 * LEVEL
    split = split_tiles(x, y, np.ones(shape, bool), 1.0, 0.0)
    assert split.brightness[3, 5] == pytest.approx(10 * LEVEL, rel=1e-10)
    others = np.delete(split.brightness.ravel(), 3 * split.brightness.shape[1] + 5)
    assert np.abs(others).max() < 1e-12
    # A brightness patch has no slope and no unrelated part.
    assert np.nanmax(np.abs(split.slope_over_gain() - 1)) < 1e-9 and split.unrelated.max() < 1e-7


def test_a_tile_with_its_contrast_halved_about_its_mean_gives_t_over_g_one_half():
    shape = (256, 256)
    x = texture(shape, 5)
    for gain in (1.0, 0.8):
        y = gain * x + 0.01
        rows, cols = tile(split_tiles(x, y, np.ones(shape, bool)), 2, 2)
        mean_x, mean_y = x[rows, cols].mean(), y[rows, cols].mean()
        y[rows, cols] = mean_y + 0.5 * gain * (x[rows, cols] - mean_x)
        split = split_tiles(x, y, np.ones(shape, bool), gain, 0.01)
        ratio = split.slope_over_gain()
        assert ratio[2, 2] == pytest.approx(0.5, abs=1e-9)
        assert split.brightness[2, 2] == pytest.approx(0, abs=1e-12)
        rest = np.delete(ratio.ravel(), 2 * ratio.shape[1] + 2)
        assert np.abs(rest - 1).max() < 1e-9
        # The detail part there is (t - g)^2 Sxx = (g / 2)^2 Sxx and nothing is unrelated.
        assert split.detail_ss[2, 2] == pytest.approx((gain / 2) ** 2 * split.sxx[2, 2], rel=1e-9)
        # The bands are blurred in single precision, so rounding alone leaves about 1e-9.
        assert split.unrelated[2, 2] < 1e-7


def test_noise_of_8_levels_in_one_quarter_gives_u_8_there_and_nothing_elsewhere():
    shape = (256, 256)
    x = texture(shape, 6)
    noise = 8 * LEVEL * np.random.default_rng(7).standard_normal(shape)
    y = x.copy()
    y[:128, :128] += noise[:128, :128]
    split = split_tiles(x, y, np.ones(shape, bool), 1.0, 0.0)
    inside = split.unrelated[:4, :4]
    # Each tile's u has a relative scatter of 1 / sqrt(2 (n - 2)); 16 tiles average it down.
    scatter = 1 / math.sqrt(2 * (32 * 32 - 2)) / math.sqrt(16)
    assert inside.mean() == pytest.approx(8 * LEVEL, abs=3 * scatter * 8 * LEVEL)
    assert split.unrelated[4:, :].max() < 1e-7 and split.unrelated[:4, 4:].max() < 1e-7


def test_pooled_d_and_t_scatter_as_sigma_over_root_n_and_sigma_over_root_sxx():
    sigma = 5 * LEVEL
    zd, zt, detail = [], [], []
    for seed in range(400):
        rg = np.random.default_rng(seed)
        x = texture((64, 64), 1000 + seed)
        y = x + sigma * rg.standard_normal(x.shape)
        s = split_tiles(x, y, np.ones(x.shape, bool), 1.0, 0.0)
        zd += list((s.brightness * np.sqrt(s.pixels) / sigma).ravel())
        zt += list(((s.slope - 1) * np.sqrt(s.sxx) / sigma).ravel())
        detail += list((s.detail_ss / sigma**2).ravel())
    # 1600 draws: the sd of a sample sd is 1 / sqrt(2 * 1600).
    err = 3 / math.sqrt(2 * 1600)
    assert abs(np.std(zd) - 1) < err and abs(np.std(zt) - 1) < err
    assert abs(np.mean(zd)) < 3 / math.sqrt(1600) and abs(np.mean(zt)) < 3 / math.sqrt(1600)
    # Noise alone gives the detail part rank sigma^2 in every tile: chi-square with the 3
    # degrees of freedom of the three bands, whose mean is 3 and whose variance is 6.
    assert abs(np.mean(detail) - 3) < 3 * math.sqrt(6 / 1600)


# ---------- the stated scatter of the readings ----------


def test_the_stated_scatter_of_each_reading_matches_what_noise_alone_does():
    sigma = 4 * LEVEL
    values = {p: [] for p in diffmap.PARTS}
    stated = {p: [] for p in diffmap.PARTS}
    for seed in range(150):
        x = texture((256, 256), 500 + seed)
        y = x + sigma * np.random.default_rng(seed).standard_normal(x.shape)
        s = split_tiles(x, y, np.ones(x.shape, bool), 1.0, 0.0)
        for p in diffmap.PARTS:
            values[p].append(math.sqrt(s.mean_square(p)))
            stated[p].append(s.spread(p))
    for p in diffmap.PARTS:
        ratio = float(np.mean(stated[p]) / np.std(values[p]))
        assert 0.75 < ratio < 1.25, (p, ratio)


# ---------- the resampling ----------


@pytest.mark.parametrize("shift", [(0.5, 0.0), (0.0, -0.25), (-0.4, 0.3), (0.1, 0.45)])
def test_the_resampling_leaves_only_the_stated_kernel_error_on_band_limited_waves(shift):
    shape = (200, 240)
    x = band_limited(shape)
    y = band_limited(shape, shift=shift)
    moved, (mr, mc) = resample(x, shift[1], shift[0])
    truth = y[mr : shape[0] - mr, mc : shape[1] - mc]
    assert moved.shape == truth.shape
    error = float(np.sqrt(np.mean((moved - truth) ** 2)))
    assert error <= KERNEL_ERROR * float(truth.std())


def test_the_stated_kernel_error_holds_for_every_fraction_and_not_much_better():
    worst = max(kernel_error(f) for f in np.linspace(-0.5, 0.5, 21))
    assert worst <= KERNEL_ERROR
    assert worst >= KERNEL_ERROR / 2  # the figure is not loose


def test_a_constant_stays_constant_and_the_sign_of_the_shift_is_the_documented_one():
    flat = np.full((60, 60), 0.37)
    moved, _ = resample(flat, 0.3, -0.2)
    assert np.abs(moved - 0.37).max() < 1e-12
    ramp = np.tile(np.arange(60.0), (60, 1))
    moved, (mr, mc) = resample(ramp, 0.0, 0.5)
    # out[p] = a[p - 0.5]: a ramp reads half a step lower.
    # The kernel delays the lowest frequencies by 0.498 of a pixel, not 0.5, so a ramp is 0.002 off.
    assert np.abs(moved - (ramp[:, mc : 60 - mc] - 0.5)).max() < 3e-3


def test_no_resampling_for_a_fraction_of_nothing():
    a = np.random.default_rng(0).random((50, 50))
    for fraction in (0.0, diffmap.NO_FRACTION / 2, -diffmap.NO_FRACTION):
        out, margins = resample(a, fraction, fraction)
        assert out is a and margins == (0, 0)
    out, margins = resample(a, 0.0, 0.2)
    assert margins == (0, diffmap.KERNEL_HALF) and out.shape == (50, 50 - 2 * diffmap.KERNEL_HALF)


def test_a_picture_too_small_for_the_kernel_gives_nothing():
    out, _ = resample(np.ones((20, 20)), 0.3, 0.3)
    assert out.size == 0


def test_pixels_within_the_kernels_reach_of_a_hole_are_dropped_only_along_the_moved_axis():
    usable = np.ones((60, 80), bool)
    usable[30, 40] = False
    columns = kernel_reach_clear(usable, 0.0, 0.3)
    assert not columns[30, 40 - diffmap.KERNEL_HALF : 40 + diffmap.KERNEL_HALF + 1].any()
    assert columns[30, 40 - diffmap.KERNEL_HALF - 1] and columns[30, 40 + diffmap.KERNEL_HALF + 1]
    assert columns[29, 40] and columns[31, 40]
    rows = kernel_reach_clear(usable, 0.3, 0.0)
    assert not rows[30 - diffmap.KERNEL_HALF : 30 + diffmap.KERNEL_HALF + 1, 40].any()
    assert rows[30, 41]
    assert kernel_reach_clear(usable, 0.0, 0.0).sum() == usable.sum()


# ---------- the top tiles ----------


def test_the_top_tiles_are_the_ones_with_a_difference_in_order_and_name_their_part():
    shape = (256, 256)
    x = texture(shape, 8)
    y = x.copy()
    y[:32, :32] += 30 * LEVEL  # brightness
    y[96:128, 96:128] += 0.3 * (np.random.default_rng(1).standard_normal((32, 32)))  # unrelated
    y[192:224, 32:64] = 0.5 + 0.2 * (x[192:224, 32:64] - 0.5)  # lost detail (t = 0.2)
    split = split_tiles(x, y, np.ones(shape, bool))
    found = top_tiles(split)
    # Three tiles differ; every other tile is a copy, which holds nothing (not even rounding).
    assert len(found) == 3
    shares = [t["share"] for t in found]
    assert shares == sorted(shares, reverse=True) and sum(shares) <= 1 + 1e-12
    by_corner = {(t["x"], t["y"]): t for t in found}
    assert by_corner[(96, 96)]["largest"] == "unrelated"
    assert by_corner[(0, 0)]["largest"] == "brightness"
    assert by_corner[(32, 192)]["largest"] == "detail"
    assert by_corner[(96, 96)]["width"] == 32 and by_corner[(96, 96)]["height"] == 32
    total = split.total_ss
    assert by_corner[(0, 0)]["share"] == pytest.approx(
        float(split.brightness_ss[0, 0] + split.detail_ss[0, 0] + split.unrelated_ss[0, 0]) / total
    )


def test_a_map_with_no_difference_has_no_top_tiles():
    x = texture((64, 64), 1)
    assert top_tiles(split_tiles(x, x.copy(), np.ones(x.shape, bool))) == []


# ---------- flat and tiny pictures ----------


def test_a_flat_reference_reads_no_slope_anywhere_and_counts_everything_as_unrelated():
    x = np.full((96, 96), 0.5)
    y = 0.5 + 0.05 * np.random.default_rng(1).standard_normal(x.shape) + 0.01
    split = split_tiles(x, y, np.ones(x.shape, bool), 1.0, 0.0)
    assert not split.readable.any() and split.detail_ss.sum() == 0
    assert np.isnan(split.slope_over_gain()).all()
    assert split.unreadable_tiles == split.tiles == 9
    assert split.total_ss == pytest.approx(float(((y - x) ** 2).sum()), rel=1e-10)
    assert split.mean_square("detail") == 0


@pytest.mark.parametrize("shape", [(20, 20), (7, 40), (47, 47), (100, 77)])
def test_pictures_smaller_than_a_tile_or_not_a_multiple_of_32_are_split_whole(shape):
    x, y = texture(shape, 1), texture(shape, 2)
    split = split_tiles(x, y, np.ones(shape, bool))
    assert split.total_pixels == shape[0] * shape[1]
    assert split.rows[-1] == shape[0] and split.columns[-1] == shape[1]
    assert split.total_ss == pytest.approx(float(((y - x) ** 2).sum()), rel=1e-10)
    if max(shape) < 48 and min(shape) < 48:
        assert split.pixels.shape[0] == 1


# ---------- from two pictures ----------


def compared(y, x, **kw):
    kw.setdefault("transfer", "srgb")
    found = compare_all(from_array(y, **kw), from_array(x, **kw))
    return found, {r.name: r for r in found.results}


def test_the_readings_are_the_roots_of_parts_whose_squares_add_up_to_the_aligned_difference():
    x = scene((256, 256), seed=5)
    y = noisy(scene((256, 256), seed=5, shift=(3, -2)), 4, 1)
    found, r = compared(y, x)
    b, d, u = (r[f"difference_{p}"] for p in diffmap.PARTS)
    total = b.details["total_mean_square"]
    assert b.value**2 + d.value**2 + u.value**2 == pytest.approx(total, rel=1e-10)
    shares = [
        b.details["brightness_share"],
        b.details["detail_share"],
        b.details["unrelated_share"],
    ]
    assert sum(shares) == pytest.approx(1, abs=1e-12)
    assert shares[2] > 0.9  # noise only: nearly all unrelated
    # y = x + 4 levels of noise, so the aligned difference has an rms of 4 levels.
    assert b.details["aligned_difference_rms"] / LEVEL == pytest.approx(4, abs=0.1)
    assert u.value / LEVEL == pytest.approx(4, abs=0.1)
    for result in (b, d, u):
        assert result.unit == "fraction of full scale"
        assert result.details["in_8bit_levels"] == pytest.approx(result.value * 255)
        assert result.blind_spots and result.spread is not None


def test_noise_alone_gives_brightness_and_detail_parts_of_sigma_over_the_tile_root():
    x = scene((256, 256), seed=5)
    y = noisy(x, 6, 2)
    _, r = compared(y, x)
    # Per tile n d^2 is sigma^2 on average and the detail part is rank sigma^2, with rank 3:
    # part^2 = (rank) sigma^2 tiles / pixels.
    tiles = r["difference_brightness"].details["tiles"]
    pixels = r["difference_brightness"].details["pixels"]
    expected = 6 * LEVEL * math.sqrt(tiles / pixels)
    assert r["difference_brightness"].value == pytest.approx(expected, rel=0.35)
    assert r["difference_detail"].details["tiles_fitted_with_3_directions"] == tiles
    assert r["difference_detail"].value == pytest.approx(math.sqrt(3) * expected, rel=0.35)


@pytest.mark.parametrize("shift", [(3.5, -2.25), (0.3, 0.0), (-1.7, 5.4)])
def test_a_shift_with_nothing_else_leaves_only_the_stated_kernel_error(shift):
    x = band_limited((256, 256))
    y = band_limited((256, 256), shift=shift)
    found, r = compared(y, x)
    assert found.difference_map is not None
    rms = r["difference_unrelated"].details["aligned_difference_rms"]
    assert r["shift_x"].value == pytest.approx(shift[0], abs=1e-3)
    assert rms <= KERNEL_ERROR * float(x.std())
    assert r["difference_unrelated"].details["resampling_error"] == KERNEL_ERROR


def test_a_whole_pixel_shift_is_not_resampled():
    x = band_limited((200, 200))
    y = band_limited((200, 200), shift=(3, -2))
    found, r = compared(y, x)
    details = r["difference_unrelated"].details
    assert details["resampling_error"] is None and "no axis" in str(details["resampling"])
    assert details["aligned_difference_rms"] <= 1e-6


def test_a_brighter_patch_is_among_the_five_tiles_and_called_brightness():
    x = scene((256, 256), seed=7)
    y = x.copy()
    y[100:140, 60:100] += 20 * LEVEL
    found, _ = compared(y, x)
    tiles = found.difference_map.top()
    inside = [
        t
        for t in tiles
        if 60 <= t["x"] + t["width"] // 2 < 100 and 100 <= t["y"] + t["height"] // 2 < 140
    ]
    assert inside and inside[0]["largest"] == "brightness"
    assert tiles[0] in inside


def test_a_moved_object_is_among_the_five_tiles_and_called_unrelated():
    x = scene((256, 256), seed=7)
    y = x.copy()
    y[40:80, 150:190] = x[170:210, 30:70]
    found, r = compared(y, x)
    tiles = found.difference_map.top()
    near = [
        t
        for t in tiles
        if 150 <= t["x"] + t["width"] // 2 < 190 and 40 <= t["y"] + t["height"] // 2 < 80
    ]
    # Nothing of the reference is in the new object: the object itself is unrelated, and that is
    # the biggest part of every tile there (the lost detail is the second); brightness is not
    # what changed.
    assert near and all(t["largest"] == "unrelated" for t in near)
    assert (
        0
        < r["difference_unrelated"].details["detail_share"]
        < r["difference_unrelated"].details["unrelated_share"]
    )
    assert r["difference_unrelated"].details["brightness_share"] < 0.05
    assert near[0]["share"] > 0.15


def test_a_flat_reference_makes_the_map_but_not_the_slope():
    x = np.full((128, 128), 0.5)
    y = noisy(x, 6, 3)
    found, r = compared(y, x)
    d = r["difference_detail"]
    assert d.value == 0 and d.details["unreadable_tiles"] == d.details["tiles"]
    assert "t = g" in str(d.details["slope_note"])
    block = map_block(found.difference_map, found.pair)
    assert all(v is None for row in block["t_over_g"] for v in row)


def test_with_no_gain_the_map_uses_1_and_0_and_says_so():
    x = scene((128, 128), seed=1)
    y = scene((128, 128), seed=2)  # nothing to do with x
    found, r = compared(y, x)
    if r["gain"].value is None:
        assert r["difference_unrelated"].details["gain_used"] == 1.0
        assert r["difference_unrelated"].details["offset_used"] == 0.0
        assert "gain_known" in failed(r["difference_unrelated"])
    else:  # the pictures happened to give a gain: it is used
        assert r["difference_unrelated"].details["gain_used"] == r["gain"].value


def test_the_map_block_is_plain_json_with_the_tiles_and_the_three_grids():
    x = scene((256, 256), seed=7)
    y = noisy(x, 3, 4)
    found, _ = compared(y, x)
    block = map_block(found.difference_map, found.pair)
    json.dumps(block, allow_nan=False)
    rows, columns = block["tile_rows"], block["tile_columns"]
    assert len(block["d"]) == len(rows) - 1 and len(block["d"][0]) == len(columns) - 1
    assert len(block["t_over_g"]) == len(block["u"]) == len(rows) - 1
    assert block["tile_size"] == 32 and len(block["top_tiles"]) <= 5
    assert set(block["top_tiles"][0]) == {"x", "y", "width", "height", "share", "largest"}
    assert sum(block["shares"].values()) == pytest.approx(1)
    comparison = comparison_block(found.pair.reference, found.results, found.curve, block)
    assert comparison["difference_map"] is block


# ---------- the command ----------


def _files(tmp_path, noise=3, shape=(128, 192)):
    x = scene(shape, seed=11)
    Image.fromarray(np.clip(np.rint(x * 255), 1, 254).astype(np.uint8)).save(tmp_path / "ref.png")
    y = x.copy()
    y[40:72, 64:96] += 25 * LEVEL
    y = noisy(y, noise, 5)
    Image.fromarray(np.clip(np.rint(y * 255), 1, 254).astype(np.uint8)).save(tmp_path / "test.png")
    return tmp_path / "test.png", tmp_path / "ref.png"


def test_the_command_prints_one_line_on_where_the_difference_is_and_writes_the_map(
    tmp_path, capsys
):
    test, ref = _files(tmp_path)
    assert main([str(test), "--reference", str(ref), "--map", str(tmp_path / "map.png")]) == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("difference map:")]
    assert len(lines) == 1 and "biggest tiles hold" in lines[0] and " x " in lines[0]
    with Image.open(tmp_path / "map.png") as im:
        width, height = im.size
        assert im.mode == "RGB"
    assert height > 128 and width > 4 * 192
    assert "map written" in out


def test_the_map_has_the_test_picture_in_grey_and_three_panels_of_the_same_size(tmp_path):
    test, ref = _files(tmp_path)
    main([str(test), "--reference", str(ref), "--map", str(tmp_path / "map.png")])
    with Image.open(tmp_path / "map.png") as im:
        pic = np.asarray(im)
    panels, header = _panels(pic, 192, 128)
    assert header > 20
    grey = panels[0]
    assert (grey[:, :, 0] == grey[:, :, 1]).all() and (grey[:, :, 1] == grey[:, :, 2]).all()
    # In the brightness panel the patch's tile is orange (red above blue) and a quiet tile is pale.
    brightness = panels[1]
    patch = brightness[56, 80]
    assert patch[0] > patch[2] + 60
    corner = brightness[64, 150]
    assert abs(corner[0] - corner[2]) < 40
    # The margin the comparison does not cover is plain grey 170.
    assert tuple(brightness[0, 0]) == (170, 170, 170)


def test_unreadable_tiles_are_hatched_with_two_greys_in_the_detail_panel(tmp_path):
    shape = (96, 128)
    x = scene(shape, seed=2)
    x[:, :48] = 0.5  # no contrast on the left
    Image.fromarray(np.clip(np.rint(x * 255), 1, 254).astype(np.uint8)).save(tmp_path / "ref.png")
    y = noisy(x, 3, 1)
    Image.fromarray(np.clip(np.rint(y * 255), 1, 254).astype(np.uint8)).save(tmp_path / "test.png")
    main(
        [
            str(tmp_path / "test.png"),
            "--reference",
            str(tmp_path / "ref.png"),
            "--map",
            str(tmp_path / "map.png"),
        ]
    )
    with Image.open(tmp_path / "map.png") as im:
        pic = np.asarray(im).astype(int)
    detail = _panels(pic, 128, 96)[0][2]
    left = detail[10:80, 5:40].reshape(-1, 3)
    colours = {tuple(c) for c in left}
    assert diffmap_colours() <= colours


def diffmap_colours():
    from noise_analyzer import mapimage

    return {
        tuple(int(v) for v in mapimage.HATCH_GROUND),
        tuple(int(v) for v in mapimage.HATCH_LINE),
    }


def test_the_map_needs_a_reference_and_never_overwrites_an_input(tmp_path, capsys):
    test, ref = _files(tmp_path)
    inputs = (test.read_bytes(), ref.read_bytes())
    for argv in (
        [str(test), "--map", str(tmp_path / "m.png")],
        [str(test), "--reference", str(ref), "--map", str(test)],
        [str(test), "--reference", str(ref), "--map", str(ref)],
        [str(test), "--reference", str(ref), "--map", str(tmp_path / "m.jpg")],
        [str(test), "--reference", str(ref), "--map", str(tmp_path / "gone" / "m.png")],
        [str(test), "--reference", str(ref), "--map", str(tmp_path)],
        [
            str(test),
            "--reference",
            str(ref),
            "--map",
            str(tmp_path / "x.png"),
            "--out",
            str(tmp_path / "x.png"),
        ],
    ):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2, argv
    assert not (tmp_path / "m.png").exists() and not (tmp_path / "x.png").exists()
    assert test.read_bytes() == inputs[0] and ref.read_bytes() == inputs[1]


def test_the_report_carries_the_map_when_a_reference_is_given(tmp_path):
    test, ref = _files(tmp_path)
    main([str(test), "--reference", str(ref), "--out", str(tmp_path / "r.json")])
    report = json.loads((tmp_path / "r.json").read_text())
    block = report["comparison"]["difference_map"]
    assert block["top_tiles"] and {"d", "t_over_g", "u"} <= set(block)
    names = [r["name"] for r in report["comparison"]["results"]]
    assert names[-3:] == ["difference_brightness", "difference_detail", "difference_unrelated"]


def test_no_reading_or_check_of_the_map_calls_itself_reliable_or_correct():
    x = scene((256, 256), seed=7)
    found, r = compared(noisy(x, 4, 1), x)
    for name in ("difference_brightness", "difference_detail", "difference_unrelated"):
        words = " ".join(
            (*r[name].blind_spots, *(c.note for c in r[name].checks), str(r[name].details))
        )
        assert "reliable" not in words.lower() and "correct" not in words.lower(), name
    spots = " ".join(r["difference_unrelated"].blind_spots)
    for phrase in ("three bands", "moved", "rank sigma^2"):
        assert phrase in spots, phrase


def test_a_report_with_a_map_writes_valid_json(tmp_path):
    x = scene((128, 128), seed=3)
    found, _ = compared(noisy(x, 3, 1), x)
    block = comparison_block(
        found.pair.reference,
        found.results,
        found.curve,
        map_block(found.difference_map, found.pair),
    )
    write_report(tmp_path / "r.json", build_report(found.pair.test, found.results[:0], block))
    assert json.loads((tmp_path / "r.json").read_text())["comparison"]["difference_map"]["d"]


# ---------- more cases the breaks asked for ----------


def test_a_tile_whose_slope_is_known_only_to_a_wide_scatter_is_not_read():
    # Contrast of 0.001 under noise of 0.05: the slope's scatter is 0.05 / (0.001 sqrt(n)),
    # which is 1.5 over 1024 pixels, far above a tenth of g.
    shape = (64, 64)
    x = texture(shape, 3)
    x[:32, :32] = 0.5 + 0.001 * np.random.default_rng(4).standard_normal((32, 32))
    y = x + 0.05 * np.random.default_rng(5).standard_normal(shape)
    split = split_tiles(x, y, np.ones(shape, bool))
    assert not split.readable[0, 0] and split.readable.sum() == 3
    assert split.detail_ss[0, 0] == 0 and math.isnan(split.slope_over_gain()[0, 0])


def test_a_flat_tile_in_a_copy_is_not_read_either():
    x = texture((64, 64), 3)
    x[:32, :32] = 0.5
    split = split_tiles(x, x.copy(), np.ones(x.shape, bool))
    assert not split.readable[0, 0] and split.readable[1, 1]
    assert split.total_ss == pytest.approx(0, abs=1e-20)


def test_the_stated_scatter_holds_with_real_differences_in_half_of_the_tiles():
    sigma = 4 * LEVEL
    x = texture((128, 128), 700)  # one scene: only the noise changes from draw to draw
    values = {p: [] for p in diffmap.PARTS}
    stated = {p: [] for p in diffmap.PARTS}
    for seed in range(150):
        y = x + sigma * np.random.default_rng(seed).standard_normal(x.shape)
        y[:64] += 6 * sigma  # brightness
        y[64:, :64] = 0.5 + 0.6 * (y[64:, :64] - 0.5)  # contrast lost
        s = split_tiles(x, y, np.ones(x.shape, bool))
        for p in diffmap.PARTS:
            values[p].append(math.sqrt(s.mean_square(p)))
            stated[p].append(s.spread(p))
    for p in diffmap.PARTS:
        ratio = float(np.mean(stated[p]) / np.std(values[p]))
        assert 0.75 < ratio < 1.25, (p, ratio)


def test_the_measured_gain_and_offset_are_used_and_t_over_g_is_about_one():
    x = scene((256, 256), seed=3)
    y = noisy(0.8 * x + 0.05, 3, 6)
    found, r = compared(y, x)
    u = r["difference_unrelated"]
    assert u.details["gain_used"] == pytest.approx(0.8, abs=0.005)
    assert u.details["offset_used"] == pytest.approx(0.05, abs=0.002)
    assert u.details["aligned_difference_rms"] / LEVEL == pytest.approx(3, abs=0.15)
    block = map_block(found.difference_map, found.pair)
    ratios = [v for row in block["t_over_g"] for v in row if v is not None]
    assert abs(np.median(ratios) - 1) < 0.01


def test_the_tile_grid_in_the_block_lies_where_the_pictures_were_compared():
    x = band_limited((200, 240))
    y = band_limited((200, 240), shift=(3.5, -2.25))
    found, r = compared(y, x)
    block = map_block(found.difference_map, found.pair)
    k = diffmap.KERNEL_HALF
    # The whole step (rows -2, columns 4) cuts 4 columns from the left of y and 2 rows from the
    # bottom of it, and the kernel 12 more on every side.
    assert block["tile_columns"][0] == 4 + k and block["tile_columns"][-1] <= 240 - k
    assert block["tile_rows"][0] == k and block["tile_rows"][-1] <= 200 - 2 - k
    assert block["gain_used"] == pytest.approx(1, abs=1e-6)


def test_the_one_line_names_the_place_and_the_kind_of_the_biggest_difference():
    x = texture((128, 192), 3)
    y = x.copy()
    y[32:64, 64:96] += 25 * LEVEL
    split = split_tiles(x, y, np.ones(x.shape, bool))
    line = where_line(diffmap.DifferenceMap(split, 0, 0, (False, False), True), 255.0)
    assert line.startswith("difference map: mostly brightness (100%")
    assert "x 64 to 96, y 32 to 64 (100%, mostly brightness)" in line
    shifted = diffmap.DifferenceMap(split, 7, 12, (True, True), True)
    assert "x 76 to 108, y 39 to 71" in where_line(shifted, 255.0)
    same = split_tiles(x, x.copy(), np.ones(x.shape, bool))
    assert "do not differ" in where_line(
        diffmap.DifferenceMap(same, 0, 0, (False, False), True), 255.0
    )


def test_the_command_prints_the_biggest_tile_on_the_patch(tmp_path, capsys):
    test, ref = _files(tmp_path, noise=2)
    main([str(test), "--reference", str(ref)])
    line = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("difference map:")
    )
    # The patch is rows 40 to 72 and columns 64 to 96; the biggest tile lies on it.
    x0, x1, y0, y1 = (
        int(v) for v in re.search(r"x (\d+) to (\d+), y (\d+) to (\d+)", line).groups()
    )
    assert x0 < 96 and x1 > 64 and y0 < 72 and y1 > 40


def test_the_grid_panel_colours_are_the_documented_ones(tmp_path):
    from noise_analyzer import mapimage

    test, ref = _files(tmp_path)
    main([str(test), "--reference", str(ref), "--map", str(tmp_path / "map.png")])
    with Image.open(tmp_path / "map.png") as im:
        pic = np.asarray(im).astype(int)
    panels, header = _panels(pic, 192, 128)
    # Detail kept is about 1 almost everywhere: nearly white, not blue or orange.
    inside = panels[2][20:100, 30:160].reshape(-1, 3)
    assert np.median(inside, axis=0).min() > 215
    # The unrelated panel runs to its darkest purple at the biggest u, and is one hue.
    purple = {tuple(int(v) for v in c) for c in panels[3].reshape(-1, 3)}
    assert tuple(int(v) for v in np.rint(mapimage.DARK)) in purple
    assert (panels[3][20:100, 30:160, 2] >= panels[3][20:100, 30:160, 1]).all()
    # The brightness panel's patch is the orange end, a negative one would be blue.
    assert panels[1][56, 80][0] > panels[1][56, 80][2]


def test_a_linear_picture_is_shown_encoded_and_an_srgb_one_as_stored():
    from noise_analyzer.mapimage import grey_picture

    values = np.array([[0.0, 0.5, 1.0]])
    assert grey_picture(values, 1.0, "srgb").tolist() == [[0, 128, 255]]
    assert grey_picture(values, 1.0, "linear").tolist() == [[0, 188, 255]]
    assert grey_picture(values * 255, 255.0, "srgb").tolist() == [[0, 128, 255]]


def _with_hole(values, block):
    """`values` as an RGBA picture with the rows and columns of `block` fully transparent."""
    alpha = np.ones(values.shape)
    alpha[block] = 0.0
    return np.dstack([values, values, values, alpha])


def test_holes_are_left_out_of_the_map_and_the_kernel_reach_around_a_reference_hole_too():
    x = band_limited((256, 256))
    y = band_limited((256, 256), shift=(0.3, 0.0))
    hole = (slice(100, 120), slice(100, 140))
    k = diffmap.KERNEL_HALF
    for hole_in in ("test", "reference"):
        a = from_array(_with_hole(y, hole) if hole_in == "test" else y, transfer="srgb")
        b = from_array(_with_hole(x, hole) if hole_in == "reference" else x, transfer="srgb")
        u = {q.name: q for q in compare_all(a, b).results}["difference_unrelated"]
        axes = str(u.details["resampling"])
        # The kernel cuts k pixels from each side of an axis it moves along, and reaches k
        # pixels around a hole of the reference along that axis.
        rows, columns = ("rows" in axes), ("columns" in axes)
        kept = (256 - 2 * k * rows) * (256 - 2 * k * columns)
        reach = hole_in == "reference"
        removed = (20 + 2 * k * rows * reach) * (40 + 2 * k * columns * reach)
        assert columns and u.details["pixels"] == kept - removed, (hole_in, axes)
        assert "few_holes" in {c.name for c in u.checks}


def test_a_shift_that_cannot_be_measured_fails_the_shift_check():
    x = scene((256, 256), seed=3, only_x=True, n=40)
    y = noisy(scene((256, 256), seed=3, only_x=True, n=40, shift=(5, 0)), 3, 3)
    _, r = compared(y, x)
    assert "shift_measured" in failed(r["difference_unrelated"])
    _, ok = compared(noisy(scene((256, 256), seed=3), 3, 1), scene((256, 256), seed=3))
    assert "shift_measured" not in failed(ok["difference_unrelated"])


def _left_out(result):
    return next(c for c in result.checks if c.name == "few_pixels_left_out")


def test_the_kernels_margin_is_a_known_crop_and_the_whole_step_still_counts_as_left_out():
    # A fraction of 0.3 along the columns cuts 12 columns from each side of 96: a known crop,
    # stated in the details and not counted. A whole step of 12 columns takes 12.5% of the picture.
    x = band_limited((96, 96))
    _, r = compared(band_limited((96, 96), shift=(0.3, 0.0)), x)
    u = r["difference_unrelated"]
    assert _left_out(u).passed and _left_out(u).value == pytest.approx(0, abs=1e-12)
    assert u.details["resampling_margin_pixels"] == 2 * diffmap.KERNEL_HALF * 96
    assert u.details["pixels"] == 96 * (96 - 2 * diffmap.KERNEL_HALF)
    _, r = compared(band_limited((96, 96), shift=(12.3, 0.0)), x)
    step = r["difference_unrelated"]
    assert not _left_out(step).passed
    assert _left_out(step).value == pytest.approx(12 / 96, abs=1e-12)


def test_holes_inside_the_area_the_kernel_fills_are_counted_and_its_margin_is_not():
    x = band_limited((256, 256))
    y = band_limited((256, 256), shift=(0.3, 0.0))
    hole = (slice(100, 120), slice(100, 140))
    k = diffmap.KERNEL_HALF
    a = from_array(_with_hole(y, hole), transfer="srgb")
    in_test = {q.name: q for q in compare_all(a, from_array(x, transfer="srgb")).results}
    assert _left_out(in_test["difference_unrelated"]).value == pytest.approx(
        20 * 40 / 256**2, abs=1e-12
    )
    b = from_array(_with_hole(x, hole), transfer="srgb")
    in_reference = {q.name: q for q in compare_all(from_array(y, transfer="srgb"), b).results}
    # The kernel reaches k pixels around a hole of the reference along each axis it moves.
    reference = in_reference["difference_unrelated"]
    axes = str(reference.details["resampling"])
    reach = ("rows" in axes, "columns" in axes)
    assert reach[1]
    assert _left_out(reference).value == pytest.approx(
        (20 + 2 * k * reach[0]) * (40 + 2 * k * reach[1]) / 256**2, abs=1e-12
    )


def test_a_fraction_under_the_limit_is_not_resampled_and_the_difference_is_still_small():
    x = band_limited((200, 200))
    y = band_limited((200, 200), shift=(3 + diffmap.NO_FRACTION / 2, 0.0))
    found, r = compared(y, x)
    u = r["difference_unrelated"]
    assert u.details["resampling_error"] is None
    # Not moving the picture by 5e-5 of a pixel leaves 2 pi 0.3 5e-5 of its detail.
    assert u.details["aligned_difference_rms"] <= KERNEL_ERROR * float(x.std())


def test_unreadable_tiles_do_not_count_in_the_scatter_of_the_detail_part():
    sigma = 4 * LEVEL
    x = np.full((128, 128), 0.5)
    x[:64, :64] = texture((64, 64), 1)  # one readable quarter, three flat ones
    values, stated = [], []
    for seed in range(300):
        y = x + sigma * np.random.default_rng(seed).standard_normal(x.shape)
        s = split_tiles(x, y, np.ones(x.shape, bool))
        values.append(math.sqrt(s.mean_square("detail")))
        stated.append(s.spread("detail"))
    assert 0.7 < float(np.mean(stated) / np.std(values)) < 1.3


def test_the_map_picture_paints_negative_blue_and_positive_orange_in_both_diverging_panels():
    from noise_analyzer.mapimage import render_map

    shape = (64, 64)
    x = texture(shape, 2)
    y = x.copy()
    y[:32, :32] -= 30 * LEVEL  # darker
    y[32:, 32:] += 30 * LEVEL  # brighter
    y[:32, 32:] = 0.5 + 0.3 * (y[:32, 32:] - 0.5)  # detail lost: t / g = 0.3
    y[32:, :32] = 0.5 + 1.7 * (y[32:, :32] - 0.5)  # detail gained: t / g = 1.7
    split = split_tiles(x, y, np.ones(shape, bool))
    found = diffmap.DifferenceMap(split, 0, 0, (False, False), True)
    image = np.asarray(render_map(np.full(shape, 100, np.uint8), found, 255.0)).astype(int)
    panels, header = _panels(image, 64, 64)
    panel = panels.__getitem__
    dark, bright = panel(1)[16, 16], panel(1)[48, 48]
    assert dark[2] > dark[0] + 40 and bright[0] > bright[2] + 40
    lost, gained = panel(2)[16, 48], panel(2)[48, 16]
    assert lost[2] > lost[0] + 40 and gained[0] > gained[2] + 40
    # The scale's range is written in the header of each panel, so the header is not blank.
    pitch = _pitch(image.shape[1], 64)
    assert (image[:header, pitch : 2 * pitch] < 128).any()


def test_a_folder_that_ends_in_png_is_not_a_map_file(tmp_path):
    test, ref = _files(tmp_path)
    folder = tmp_path / "dir.png"
    folder.mkdir()
    with pytest.raises(SystemExit) as stop:
        main([str(test), "--reference", str(ref), "--map", str(folder)])
    assert stop.value.code == 2


# ---------- three bands ----------


def test_the_three_bands_add_up_to_the_reference_and_know_nothing_of_holes_or_edges():
    x = texture((100, 90), 3)
    usable = np.random.default_rng(2).random(x.shape) > 0.2
    bands = reference_bands(x, usable)
    assert bands.shape == (3, *x.shape)
    assert np.abs(bands.sum(axis=0) - np.where(usable, x, 0.0)).max() < 1e-14
    assert (bands[:, ~usable] == 0).all()
    # Whatever lies under the holes changes nothing.
    garbage = np.where(usable, x, 1e3)
    assert np.array_equal(reference_bands(garbage, usable), bands)
    # A flat picture has no fine or middle band, at the picture's edge and by a hole alike.
    flat = reference_bands(np.full((60, 70), 0.37), usable[:60, :70])
    assert np.abs(flat[:2]).max() < 1e-6
    assert np.abs(flat[2][usable[:60, :70]] - 0.37).max() < 1e-6
    edges_only = reference_bands(np.full((60, 70), 0.37), np.ones((60, 70), bool))
    assert np.abs(edges_only[:2]).max() < 1e-6 and np.abs(edges_only[2] - 0.37).max() < 1e-6


def test_the_bands_are_gaussian_blurs_of_07_and_14_pixels():
    # A single bright pixel comes out as the blur's own shape, normalised to sum to 1: the
    # coarse band is G_1.4 and the coarse plus the middle band is G_0.7.
    x = np.zeros((41, 41))
    x[20, 20] = 1.0
    bands = reference_bands(x, np.ones(x.shape, bool))
    coarse, finer = bands[2], bands[1] + bands[2]
    for k in (1, 2, 3):
        assert coarse[20, 20 + k] / coarse[20, 20] == pytest.approx(
            math.exp(-(k**2) / (2 * 1.4**2)), abs=1e-5
        )
        assert coarse[20 + k, 20] / coarse[20, 20] == pytest.approx(
            math.exp(-(k**2) / (2 * 1.4**2)), abs=1e-5
        )
    for k in (1, 2):
        assert finer[20, 20 + k] / finer[20, 20] == pytest.approx(
            math.exp(-(k**2) / (2 * 0.7**2)), abs=1e-5
        )
    assert coarse.sum() == pytest.approx(1, abs=1e-5) and finer.sum() == pytest.approx(1, abs=1e-5)
    assert np.abs(bands.sum(axis=0) - x).max() < 1e-14


@pytest.mark.parametrize("band", [0, 1, 2])
@pytest.mark.parametrize("holes", [False, True])
def test_a_picture_made_with_a_known_slope_on_one_band_reads_that_slope_in_every_tile(band, holes):
    shape = (128, 160)
    gain, slope = 0.8, 0.3
    x = texture(shape, 3)
    usable = np.ones(shape, bool)
    if holes:
        usable[40:60, 50:90] = False
    bands = reference_bands(x, usable)
    y = gain * x + (slope - gain) * bands[band]
    split = split_tiles(x, y, usable, gain, 0.0)
    expected = np.full(3, gain)
    expected[band] = slope
    for k in range(3):
        # The bands are made in single precision (about 1e-7 of the picture's scale).
        assert np.nanmax(np.abs(split.band_slope[k] - expected[k])) < 1e-6, k
    assert (split.rank == 3).all() and not np.isnan(split.band_slope).any()
    # Nothing is unrelated: the slopes of the three bands explain all of it.
    assert split.unrelated.max() < 1e-6
    assert split.part_ss("unrelated") < 1e-9 * split.total_ss
    assert split.total_ss == pytest.approx(float(((y - gain * x)[usable] ** 2).sum()), rel=1e-9)


@pytest.mark.parametrize("sigma, share", [(0.6, 0.002), (1.0, 0.002), (2.0, 0.008)])
def test_a_plain_blur_is_lost_detail_and_leaves_little_unrelated(sigma, share):
    x = one_over_f((256, 256), 1)
    y = gaussian_blur(x, sigma)
    split = split_tiles(x, y, np.ones(x.shape, bool))
    unrelated = split.part_ss("unrelated") / split.total_ss
    assert unrelated < 0.05  # one slope per tile left more than half of it unrelated
    assert unrelated == pytest.approx(share, abs=0.003)  # the figures in the blind spot
    assert split.part_ss("detail") > 0.9 * split.total_ss


def test_noise_alone_gives_rank_sigma_squared_in_the_detail_part_over_many_draws():
    sigma = 5 * LEVEL
    x = 0.3 + 0.2 * np.tile(np.arange(160) / 160, (160, 1))  # a ramp holds one direction only
    detail, variance = [], []
    for seed in range(200):
        y = x + sigma * np.random.default_rng(seed).standard_normal(x.shape)
        s = split_tiles(x, y, np.ones(x.shape, bool))
        inner = (slice(1, -1), slice(1, -1))  # away from the picture's edge, where a blur bends
        assert (s.rank[inner] == 1).all()
        assert np.isnan(s.band_slope[(slice(None), *inner)]).all()  # one direction: no band's own
        detail += list((s.detail_ss[inner] / sigma**2).ravel())
        variance += list((s.variance[inner] / sigma**2).ravel())
    # chi-square with 1 degree of freedom: mean 1, variance 2, over 1800 tiles.
    assert abs(np.mean(detail) - 1) < 3 * math.sqrt(2 / len(detail))
    # u^2 divides by n - 1 - rank, so it stays sigma^2 whatever the rank.
    assert abs(np.mean(variance) - 1) < 3 * math.sqrt(2 / (1024 - 2)) / math.sqrt(len(variance))


def test_a_band_slope_with_a_scatter_above_the_limit_is_null_and_the_others_are_kept():
    # Waves of at most 0.03 cycles per pixel with 0.0005 of fine grain on top: the fine band is
    # only that grain, so its slope is known to 0.02 / (0.0005 sqrt(1024)) = 1.2, far above 0.1 g.
    shape = (128, 128)
    x = band_limited(shape, fmax=0.03) + 0.0005 * np.random.default_rng(3).standard_normal(shape)
    y = x + 5 * LEVEL * np.random.default_rng(4).standard_normal(shape)
    split = split_tiles(x, y, np.ones(shape, bool))
    assert split.readable.all()
    assert np.isnan(split.band_slope[0]).all()
    assert np.isfinite(split.band_slope[2]).all()
    ratio = split.bands_over_gain()
    assert np.isnan(ratio[0]).all() and abs(np.median(ratio[2]) - 1) < 0.05


def test_the_map_block_carries_the_three_band_slopes_and_the_band_sizes():
    x = scene((256, 256), seed=7)
    found, _ = compared(noisy(x, 3, 4), x)
    block = map_block(found.difference_map, found.pair)
    json.dumps(block, allow_nan=False)
    assert block["band_sigmas"] == [0.7, 1.4]
    assert set(block["band_t_over_g"]) == {"fine", "middle", "coarse"}
    grids = block["band_t_over_g"]
    assert all(len(grid) == len(block["d"]) for grid in grids.values())
    assert any(v is not None for row in grids["coarse"] for v in row)


# ---------- the map picture ----------


def _texts(monkeypatch):
    drawn = []
    original = ImageDraw.ImageDraw.text

    def text(self, xy, string, *args, **kwargs):
        drawn.append(string)
        return original(self, xy, string, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    return drawn


def _pitch(image_width, width):
    """Where one column starts after the one before it: a column is the panel's width, or wider
    when the titles need more, and the gap is half the font size."""
    gap = max(int(min(max(width / 38, 13), 36)) // 2, 6)
    return (image_width - 3 * gap) // 4 + gap


def _panels(image, width, height):
    pitch = _pitch(image.shape[1], width)
    header = image.shape[0] - height
    return [image[header:, k * pitch : k * pitch + width].astype(int) for k in range(4)], header


def test_a_firefly_tile_does_not_set_the_scale_and_the_scale_says_what_it_is(monkeypatch):
    from noise_analyzer.mapimage import HIGH, render_map

    shape = (320, 320)  # 100 tiles
    x = texture(shape, 2)
    y = x + 3 * LEVEL
    y[96:128, 128:160] += 197 * LEVEL
    split = split_tiles(x, y, np.ones(shape, bool))
    drawn = _texts(monkeypatch)
    image = np.asarray(
        render_map(
            np.full(shape, 100, np.uint8),
            diffmap.DifferenceMap(split, 0, 0, (False,) * 2, True),
            255.0,
        )
    )
    panels, _ = _panels(image, 320, 320)
    ordinary, firefly = panels[1][16, 16], panels[1][112, 144]
    # The 98th percentile of 100 tiles is the ordinary 3 levels: they take the full end colour,
    # and the one tile beyond the scale takes the same end colour, not a paler one.
    assert tuple(ordinary) == tuple(int(v) for v in np.rint(HIGH))
    assert tuple(firefly) == tuple(ordinary)
    text = " ".join(drawn)
    assert "98th percentile" in text and "largest: 200" in text and "-3 to 3 levels" in text


def test_a_wide_picture_is_drawn_no_wider_than_1600_pixels_a_panel_with_sharp_tile_edges():
    from noise_analyzer.mapimage import MAX_PANEL_WIDTH, render_map

    shape = (64, 3200)
    x = texture(shape, 3)
    y = x.copy()
    y[:32, 1600:1632] += 30 * LEVEL  # tile (0, 50)
    split = split_tiles(x, y, np.ones(shape, bool))
    found = diffmap.DifferenceMap(split, 0, 0, (False,) * 2, True)
    image = np.asarray(render_map(np.full(shape, 100, np.uint8), found, 255.0))
    panels, header = _panels(image, MAX_PANEL_WIDTH, 32)
    assert MAX_PANEL_WIDTH == 1600 and panels[0].shape == (32, 1600, 3)
    row = panels[1][8]
    colours = {tuple(c) for c in row}
    assert len(colours) == 2  # the end colour and white, nothing between them: sharp
    orange = np.flatnonzero(row[:, 0] != row[0, 0])
    assert orange.min() == 800 and orange.max() == 815
    # A picture that is not wider than 1600 is drawn at its size.
    small = np.asarray(render_map(np.full((64, 64), 100, np.uint8), found_small(), 255.0))
    assert _panels(small, 64, 64)[0][0].shape == (64, 64, 3)


def found_small():
    x = texture((64, 64), 3)
    return diffmap.DifferenceMap(
        split_tiles(x, x + 3 * LEVEL, np.ones((64, 64), bool)), 0, 0, (False,) * 2, True
    )


def test_the_third_panel_shows_the_finest_band_and_says_so(monkeypatch):
    from noise_analyzer.mapimage import render_map

    shape = (96, 96)
    x = texture(shape, 4)
    usable = np.ones(shape, bool)
    bands = reference_bands(x, usable)
    y = x.copy()
    y[:32, :32] -= 0.6 * bands[0][:32, :32]  # a loss in the finest band only: t1 / g = 0.4
    y[64:, 64:] -= 0.6 * bands[2][64:, 64:]  # a loss in the coarsest band only
    split = split_tiles(x, y, usable)
    drawn = _texts(monkeypatch)
    image = np.asarray(
        render_map(
            np.full(shape, 100, np.uint8),
            diffmap.DifferenceMap(split, 0, 0, (False,) * 2, True),
            255.0,
        )
    )
    panels, _ = _panels(image, 96, 96)
    fine_loss, coarse_loss = panels[2][16, 16], panels[2][80, 80]
    assert fine_loss[2] > fine_loss[0] + 40  # blue: lost
    assert coarse_loss.min() > 215  # not in this panel
    assert any(text.startswith("fine detail kept") for text in drawn)


def _shares(y, x):
    found, r = compared(y, x)
    d = r["difference_unrelated"].details
    return d["brightness_share"], d["detail_share"], d["unrelated_share"]


@pytest.mark.parametrize("size, expected", [(128, (0.25, 0.39, 0.37)), (64, (0.27, 0.27, 0.47))])
def test_a_moved_object_is_lost_detail_and_unrelated_in_about_equal_measure(size, expected):
    # The figures in the blind spot: a 1/f scene of 512 x 768 with an object copied from
    # elsewhere over it.
    x = one_over_f((512, 768), 1)
    y = x.copy()
    y[100 : 100 + size, 300 : 300 + size] = x[300 : 300 + size, 100 : 100 + size]
    shares = _shares(y, x)
    assert shares == pytest.approx(expected, abs=0.04)


def test_a_picture_halved_and_enlarged_again_leaves_about_five_percent_unrelated():
    x = one_over_f((512, 768), 1).astype(np.float32)
    half = Image.fromarray(x).resize((384, 256), Image.Resampling.BICUBIC)
    y = np.asarray(half.resize((768, 512), Image.Resampling.BICUBIC)).astype(np.float64)
    brightness, detail, unrelated = _shares(y, x.astype(np.float64))
    assert unrelated == pytest.approx(0.05, abs=0.02) and detail > 0.9 - brightness


def test_the_stated_scatter_of_the_unrelated_part_uses_the_degrees_of_freedom_left_by_the_fit():
    # One tile of 12 x 12 pixels: n - 1 - rank = 140 degrees of freedom, not 142.
    x, y = texture((12, 12), 1), texture((12, 12), 2)
    s = split_tiles(x, y, np.ones((12, 12), bool))
    assert s.rank[0, 0] == 3 and s.readable[0, 0]
    value = s.mean_square("unrelated")
    expected = math.sqrt(2 * s.variance[0, 0] ** 2 * 140) / 144 / (2 * math.sqrt(value))
    assert s.spread("unrelated") == pytest.approx(expected, rel=1e-12)


def test_a_real_difference_far_below_the_contrast_is_not_taken_for_rounding():
    x = texture((96, 96), 1)
    y = x + 1e-4 * np.random.default_rng(2).standard_normal(x.shape)
    s = split_tiles(x, y, np.ones(x.shape, bool))
    assert np.sqrt(s.mean_square("unrelated")) == pytest.approx(1e-4, rel=0.05)


def test_the_band_slopes_over_the_gain_are_divided_by_a_gain_that_is_not_one():
    x = texture((64, 64), 5)
    usable = np.ones(x.shape, bool)
    y = 0.5 * x + (0.1 - 0.5) * reference_bands(x, usable)[0]
    s = split_tiles(x, y, usable, 0.5, 0.0)
    assert np.allclose(s.bands_over_gain()[0], 0.2, atol=1e-5)
    assert np.allclose(s.bands_over_gain()[1:], 1.0, atol=1e-5)


# ---------- identical pictures ----------


def test_identical_pictures_hold_no_difference_even_when_the_fitted_gain_is_off_by_rounding():
    x = scene((192, 192), seed=2)  # float values: the fitted gain comes out as 1 + 9e-16
    found, r = compared(x, x.copy())
    assert r["gain"].value != 1.0 and abs(r["gain"].value - 1) < 1e-12
    split = found.difference_map.split
    assert split.total_ss == 0 and split.part_ss("unrelated") == 0
    assert split.part_ss("brightness") == 0 and split.part_ss("detail") == 0
    assert found.difference_map.top() == []
    assert "do not differ" in where_line(found.difference_map, 255.0)
    for name in ("difference_brightness", "difference_detail", "difference_unrelated"):
        assert r[name].value == 0
    assert r["difference_unrelated"].details["total_mean_square"] == 0
    assert r["difference_unrelated"].details["unrelated_share"] is None


def test_the_command_says_that_identical_pictures_do_not_differ(tmp_path, capsys):
    x = scene((192, 192), seed=2)
    np.save(tmp_path / "a.npy", x)
    np.save(tmp_path / "b.npy", x.copy())
    out = tmp_path / "r.json"
    assert (
        main([str(tmp_path / "a.npy"), "--reference", str(tmp_path / "b.npy"), "--out", str(out)])
        == 0
    )
    text = capsys.readouterr().out
    assert "the aligned pictures do not differ" in text and "mostly" not in text
    block = json.loads(out.read_text())["comparison"]["difference_map"]
    assert block["total_mean_square"] == 0 and block["top_tiles"] == []


def test_a_brightness_part_that_is_rounding_is_zero_and_a_real_one_is_kept():
    x = texture((64, 64), 1)
    usable = np.ones(x.shape, bool)
    off = split_tiles(x, x + 1e-5, usable)  # 1e-5 of full scale: small but real
    assert off.part_ss("brightness") > 0
    rounding = split_tiles(x, x * (1 + 1e-15) + 1e-17, usable)
    assert rounding.part_ss("brightness") == 0 and rounding.total_ss == 0


@contextlib.contextmanager
def _read_only(path):
    path.write_bytes(b"old")
    path.chmod(stat.S_IREAD)
    try:
        yield path
    finally:
        path.chmod(stat.S_IWRITE | stat.S_IREAD)


def test_a_map_that_cannot_be_written_is_said_in_words_and_the_report_is_still_written(
    tmp_path, capsys
):
    test, ref = _files(tmp_path)
    report = tmp_path / "r.json"
    with _read_only(tmp_path / "map.png") as held:
        status = main(
            [str(test), "--reference", str(ref), "--map", str(held), "--out", str(report)]
        )
        assert held.read_bytes() == b"old"
    assert status == 1
    seen = capsys.readouterr()
    assert "--map: the map was not written" in seen.err and "Traceback" not in seen.err
    assert "map written" not in seen.out and "report written" in seen.out
    assert json.loads(report.read_text())["comparison"]["difference_map"]["top_tiles"]


def test_a_report_that_cannot_be_written_is_said_in_words_and_the_map_is_still_written(
    tmp_path, capsys
):
    test, ref = _files(tmp_path)
    with _read_only(tmp_path / "r.json") as held:
        status = main(
            [
                str(test),
                "--reference",
                str(ref),
                "--map",
                str(tmp_path / "map.png"),
                "--out",
                str(held),
            ]
        )
        assert held.read_bytes() == b"old"
    assert status == 1
    seen = capsys.readouterr()
    assert "--out: the report was not written" in seen.err and "Traceback" not in seen.err
    assert "map written" in seen.out and "report written" not in seen.out
    with Image.open(tmp_path / "map.png") as im:
        assert im.size[0] > 4 * 192


@pytest.mark.skipif(sys.platform != "win32", reason="the \\\\?\\ spelling is a Windows one")
def test_a_second_spelling_of_the_map_file_is_not_overwritten_by_the_report(tmp_path, capsys):
    test, ref = _files(tmp_path)
    map_path = tmp_path / "map.png"
    spelled = "\\\\?\\" + str(map_path.resolve())
    status = main([str(test), "--reference", str(ref), "--map", str(map_path), "--out", spelled])
    assert status == 1
    assert "--out: not written, it is the same file as the map" in capsys.readouterr().err
    with Image.open(map_path) as im:
        assert im.size[0] > 4 * 192


def _detail_map(monkeypatch, loss_a, loss_b):
    """The fine detail panel of a picture whose tile (0, 0) and tile (2, 2) have the finest band
    changed by `loss_a` and `loss_b` of itself (0.6 is a loss of 60%, -2 is three times as much)."""
    from noise_analyzer.mapimage import render_map

    shape = (96, 96)
    x = texture(shape, 4)
    usable = np.ones(shape, bool)
    band = reference_bands(x, usable)[0]
    y = x.copy()
    y[:32, :32] -= loss_a * band[:32, :32]
    y[64:, 64:] -= loss_b * band[64:, 64:]
    drawn = _texts(monkeypatch)
    image = np.asarray(
        render_map(
            np.full(shape, 100, np.uint8),
            diffmap.DifferenceMap(split_tiles(x, y, usable), 0, 0, (False,) * 2, True),
            255.0,
        )
    )
    return _panels(image, 96, 96)[0][2], " ".join(drawn)


def test_the_fine_detail_scale_is_fixed_from_0_to_2_with_white_at_1_on_every_map(monkeypatch):
    from noise_analyzer.mapimage import CENTRE, HIGH, LOW

    first, text_first = _detail_map(monkeypatch, 0.6, 0.0)
    second, text_second = _detail_map(monkeypatch, 0.6, 1.0)
    # The same loss reads the same colour whatever else is in the picture.
    assert np.abs(first[16, 16] - second[16, 16]).max() <= 2
    # A loss of 60% is 0.4 of the way up from nothing kept: 0.6 of the way to blue from white.
    expected = CENTRE + (LOW - CENTRE) * 0.6
    assert np.abs(first[16, 16] - expected).max() <= 12
    # Nothing kept is the blue end, and untouched tiles stay white.
    assert np.abs(second[80, 80] - LOW).max() <= 12
    assert first[48, 48].min() >= 240 and first[80, 80].min() >= 240
    assert (
        "0 (nothing kept) to 2, white is 1" in text_first and "0 (nothing kept) to 2" in text_second
    )

    beyond, text_beyond = _detail_map(monkeypatch, 0.6, -2.0)  # three times the finest band
    assert tuple(beyond[80, 80]) == tuple(int(v) for v in np.rint(HIGH))
    smallest, largest = (
        float(v) for v in re.search(r"smallest: (\S+), largest: (\S+)", text_beyond).groups()
    )
    assert 0.2 < smallest < 0.7 and 2.5 < largest < 3.5


def test_the_other_titles_write_the_largest_value_after_a_colon(monkeypatch):
    _, text = _detail_map(monkeypatch, 0.6, 0.0)
    assert len(re.findall(r"largest: \S+", text)) == 3
    assert "largest distance" not in text and not re.search(r"largest \d", text)


@pytest.mark.parametrize("width", [48, 96, 192, 399, 2400])
@pytest.mark.parametrize("long_name", [True, False])
def test_no_title_runs_into_the_next_column_however_narrow_the_picture(
    monkeypatch, width, long_name
):
    from noise_analyzer.mapimage import render_map

    shape = (64, width)
    x = texture(shape, 4)
    y = x.copy()
    y[:32, :32] += 3 * LEVEL
    found = diffmap.DifferenceMap(split_tiles(x, y, np.ones(shape, bool)), 0, 0, (False,) * 2, True)
    drawn = []
    original = ImageDraw.ImageDraw.text

    def text(self, xy, string, *args, font=None, **kwargs):
        drawn.append((xy[0], string, self.textlength(string, font=font)))
        return original(self, xy, string, *args, font=font, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    # With a long file name the first column is wide enough for any title; without one the
    # panels' own lines must set the width.
    name = "a_very_long_file_name_of_a_picture_" * 3 + ".png" if long_name else ""
    image = np.asarray(render_map(np.full(shape, 100, np.uint8), found, 255.0, name))
    shown = min(width, 1600)
    pitch = _pitch(image.shape[1], shown)
    assert len(drawn) >= 11
    for left, string, length in drawn:
        column = int(left) // pitch
        end = image.shape[1] if column == 3 else (column + 1) * pitch
        assert left + length <= end, (width, string, left + length, end)


def test_the_curvature_of_the_detail_part_in_the_gain_is_what_the_second_difference_gives():
    shape = (192, 192)
    x = scene(shape, seed=3)
    y = noisy(x, 4, 8)
    usable = np.ones(shape, bool)
    e = 0.01
    up, mid, down = (split_tiles(x, y, usable, 1.0 + k) for k in (e, 0.0, -e))
    # D(g + e) = D(g) - 2 e S + e^2 K, so the second difference over e^2 is the curvature K.
    second = (up.part_ss("detail") + down.part_ss("detail") - 2 * mid.part_ss("detail")) / (
        2 * e**2
    )
    assert mid.curvature is not None and mid.curvature.sum() > 0
    assert second == pytest.approx(float(mid.curvature.sum()), rel=1e-6)
    # With all three directions held it is the tile's variance of x.
    held = mid.rank == 3
    assert held.all() and np.allclose(mid.curvature, mid.sxx, rtol=1e-6)


def test_the_gains_scatter_adds_its_two_terms_to_the_variance_of_the_detail_part():
    shape = (192, 192)
    x = scene(shape, seed=3)
    y = noisy(x, 4, 8)
    usable = np.ones(shape, bool)
    plain = split_tiles(x, y, usable)
    sg = 0.003
    with_gain = split_tiles(x, y, usable, gain_spread=sg)
    assert plain.spread("detail") is not None and with_gain.spread("detail") is not None
    scale = 2 * math.sqrt(plain.mean_square("detail")) * plain.total_pixels
    added = (with_gain.spread("detail") * scale) ** 2 - (plain.spread("detail") * scale) ** 2
    bend = float(plain.curvature.sum())
    first = 4 * sg**2 * float((np.nan_to_num(plain.variance) * plain.curvature).sum())
    assert added == pytest.approx(first + 2 * bend**2 * sg**4, rel=1e-6)
    # The other two parts do not take the gain's scatter.
    for part in ("brightness", "unrelated"):
        assert with_gain.spread(part) == plain.spread(part)
    # A gain that is not scattered adds nothing.
    assert split_tiles(x, y, usable, gain_spread=0.0).spread("detail") == plain.spread("detail")


def test_the_stated_scatter_of_the_detail_part_matches_the_real_one_through_the_whole_path():
    shape = (256, 256)
    x = scene(shape, seed=5)
    reference = from_array(x, transfer="srgb")
    values, stated = [], []
    for k in range(100):
        test = from_array(noisy(x, 4, 90000 + k), transfer="srgb")
        detail = {r.name: r for r in compare_all(test, reference).results}["difference_detail"]
        assert detail.value is not None and detail.spread is not None
        values.append(detail.value)
        stated.append(detail.spread)
    ratio = float(np.mean(stated)) / float(np.std(values, ddof=1))
    # Without the gain's scatter the same run reads 0.5 (measured in 200 draws: 0.48).
    assert 0.75 <= ratio <= 1.25, ratio


def test_a_tile_that_is_only_rounding_has_no_curvature():
    shape = (96, 96)
    x = scene(shape, seed=3)
    y = x.copy()
    y[:32, :32] = noisy(x, 4, 5)[:32, :32]  # one tile with a difference, the rest a copy
    split = split_tiles(x, y, np.ones(shape, bool))
    assert split.curvature is not None
    assert (split.curvature > 0).tolist() == (split.detail_ss > 0).tolist()
    assert split.curvature[0, 0] > 0 and np.count_nonzero(split.curvature) == 1


def _patch_tiles(found):
    s = found.split
    r0, r1 = (s.rows[:-1] + found.row0)[:, None], (s.rows[1:] + found.row0)[:, None]
    c0, c1 = (s.columns[:-1] + found.column0)[None, :], (s.columns[1:] + found.column0)[None, :]
    inside = (r0 >= 170) & (r1 <= 370) & (c0 >= 380) & (c1 <= 580)
    outside = (r1 <= 170) | (r0 >= 370) | (c1 <= 380) | (c0 >= 580)
    return inside, outside


def _shares_of(found):
    s = found.split
    return {p: 100 * s.part_ss(p) / s.total_ss for p in diffmap.PARTS}


def _spots(results):
    parts = ("difference_brightness", "difference_detail", "difference_unrelated")
    return {" ".join(r.blind_spots) for r in results if r.name in parts}


def test_the_blind_spot_on_a_bright_patch_carries_the_numbers_that_a_run_gives():
    x = one_over_f((540, 960), 2)
    y = x.copy()
    y[170:370, 380:580] += 20 * LEVEL
    found = compare_all(from_array(y, transfer="srgb"), from_array(x, transfer="srgb"))
    s = found.difference_map.split
    inside, outside = _patch_tiles(found.difference_map)
    d = s.brightness * 255
    (text,) = _spots(found.results)
    assert 0.9 < s.gain < 1.0 and s.offset > 0
    assert d[outside].max() < 0 < d[inside].min() and d[inside].mean() < 20
    for phrase in (
        "a large bright patch pulls the one gain and offset of the whole picture",
        "a patch of +20 levels over 200 by 200 pixels of a 960 by 540 picture",
        f"a gain of {s.gain:.3f} and an offset of +{s.offset * 255:.1f} levels",
        f"so the {outside.sum()} tiles it did not touch read dark",
        f"{d[outside].mean():.1f} levels on average, from {d[outside].min():.1f} to "
        f"{d[outside].max():.1f}",
        f"the {inside.sum()} tiles inside it +{d[inside].mean():.1f} and not +20",
        f"and {_shares_of(found.difference_map)['brightness']:.0f}% of the squared difference",
    ):
        assert phrase in text, phrase


def test_the_blind_spot_on_noise_in_the_reference_carries_the_numbers_that_a_run_gives():
    x = one_over_f((540, 960), 2)
    clean = from_array(x, transfer="srgb")
    said = {}
    for levels in (4, 8):
        noise = levels * LEVEL * np.random.default_rng(3).standard_normal(x.shape)
        in_reference = compare_all(clean, from_array(x + noise, transfer="srgb"))
        in_test = compare_all(from_array(x + noise, transfer="srgb"), clean)
        said[levels] = (
            _shares_of(in_reference.difference_map),
            _shares_of(in_test.difference_map),
            in_reference,
        )
    (text,) = _spots(said[4][2].results)
    four, eight = said[4][0], said[8][0]
    assert four["detail"] > 3 * said[4][1]["detail"] and eight["detail"] > four["detail"]
    for phrase in (
        f"noise of 4 levels read {four['detail']:.0f}% detail and {four['unrelated']:.0f}% "
        "unrelated",
        f"noise of 8 levels {eight['detail']:.0f}% detail",
        f"the detail part at {said[4][1]['detail']:.1f}%",
    ):
        assert phrase in text, phrase


def test_the_blind_spot_on_colour_carries_the_numbers_that_a_run_gives(capsys):
    x = one_over_f((540, 960), 2)
    rgb = np.clip(np.stack([x, 0.9 * x + 0.05, one_over_f((540, 960), 7)], 2), 0.05, 0.95)
    weights = np.array([0.7152, -0.2126, 0.0])  # perpendicular to the luma weights
    assert float(weights @ np.array([0.2126, 0.7152, 0.0722])) == pytest.approx(0, abs=1e-15)
    moved = rgb + 30 * LEVEL * weights
    found = compare_all(from_array(moved, transfer="srgb"), from_array(rgb, transfer="srgb"))
    per_channel = float(np.sqrt(np.mean((moved - rgb) ** 2))) * 255
    (text,) = _spots(found.results)
    assert abs(per_channel - 12.9) < 0.05 and "(12.9 levels rms per channel)" in text
    assert found.difference_map is not None
    total = found.difference_map.split.total_ss
    assert total / found.difference_map.split.total_pixels < 1e-12
    for r in found.results:
        if r.name in ("difference_brightness", "difference_detail", "difference_unrelated"):
            assert f"{r.value * 255:.4f}" == "0.0000"
    assert "gave 0.0000 in all three parts" in text
    assert "do not differ" in where_line(found.difference_map, 255.0)
    assert "weights 0.2126, 0.7152 and 0.0722" in text


def test_a_tile_that_follows_the_reference_closely_at_a_steeper_slope_is_read_and_called_detail():
    # t = 6 g with no noise: the slope's scatter is 0 once the slope itself is taken out. Counting
    # the slope as scatter would give 6 / sqrt(1022) = 0.19, above a tenth of g, and drop the tile.
    shape = (64, 64)
    x = texture(shape, 9)
    y = x.copy()
    block = (slice(0, 32), slice(0, 32))
    y[block] = x[block].mean() + 6 * (x[block] - x[block].mean())
    split = split_tiles(x, y, np.ones(shape, bool), 1.0, 0.0)
    assert split.readable[0, 0] and split.readable.sum() == 4
    assert split.slope_over_gain()[0, 0] == pytest.approx(6.0, rel=1e-9)
    assert split.unrelated[0, 0] < 1e-7


def test_more_than_five_different_tiles_give_the_five_with_most_and_no_more():
    shape = (256, 256)
    x = texture(shape, 8)
    y = x.copy()
    for k in range(7):
        row, column = divmod(k, 4)
        y[row * 64 : row * 64 + 32, column * 64 : column * 64 + 32] += (k + 1) * 5 * LEVEL
    found = top_tiles(split_tiles(x, y, np.ones(shape, bool)))
    assert len(found) == 5
    assert [(t["x"], t["y"]) for t in found] == [
        (64 * c, 64 * r) for r, c in ((1, 2), (1, 1), (1, 0), (0, 3), (0, 2))
    ]


def test_the_blind_spot_about_a_blur_names_the_number_of_slopes_the_tile_fits():
    from noise_analyzer.compare import MAP_BLIND_SPOTS

    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    bands = reference_bands(texture((64, 64), 1), np.ones((64, 64), bool)).shape[0]
    split = split_tiles(texture((64, 64), 1), texture((64, 64), 2), np.ones((64, 64), bool))
    assert int(split.rank.max()) == bands
    assert f"each tile fits {words[bands]} slopes" in " ".join(MAP_BLIND_SPOTS)
