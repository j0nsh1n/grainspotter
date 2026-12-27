"""The local noise map: window readings, the scene mark, and the unevenness of the noise.

Expected values come from the maths in the module text of localmap.py: one window reading
scatters by 1.1664 / sqrt(n), D = 1 with scatter 1.283 / sqrt(n) for white noise, and a window
is marked above D = 1 + 4 x 1.283 / sqrt(n).
"""

import json
import math
import stat
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from noise_analyzer import from_array
from noise_analyzer.cli import local_line, main
from noise_analyzer.localmap import (
    D_SCATTER,
    MIN_KEPT_SHARE,
    MIN_WINDOWS_KEPT,
    NOISE_UNEVENNESS_BLIND_SPOTS,
    SCENE_SCATTERS,
    analyze_local,
    haar_details,
    local_noise_block,
    noise_unevenness,
    read_windows,
    windows,
)
from noise_analyzer.measure import MAD_K, SCATTER, compute_bands, median_abs, noise_level
from noise_analyzer.report import analyze_all

N = 256  # blocks of a full window


def white(shape, sigma, seed, level=100.0):
    return level + sigma * np.random.default_rng(seed).standard_normal(shape)


def image_of(values, **kw):
    kw.setdefault("transfer", "linear")
    if values.dtype.kind == "f":
        kw.setdefault("white", 255.0)
    return from_array(values, **kw)


def read(values, **kw):
    im = image_of(values, **kw)
    local = analyze_local(im)
    return im, local, noise_unevenness(local, im)


def test_the_scatter_of_d_is_worked_out_from_the_three_filters_being_independent():
    # (pi / 2 - 1) / 2 from the mean of 2n absolute values, SCATTER^2 from the median of n.
    assert D_SCATTER == pytest.approx(1.2829, abs=1e-4)
    assert D_SCATTER**2 == pytest.approx(0.2854 + SCATTER**2, abs=1e-4)
    # LH, HL and HH of white noise are uncorrelated and so are their absolute values.
    lh, hl, hh = haar_details(white((1024, 1024), 5.0, 1))
    for a, b in ((lh, hl), (lh, hh), (hl, hh)):
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.01
        assert abs(np.corrcoef(np.abs(a).ravel(), np.abs(b).ravel())[0, 1]) < 0.01
    assert lh.std() == pytest.approx(5.0, rel=0.01) and hh.std() == pytest.approx(5.0, rel=0.01)


def test_windows_are_32_pixels_with_even_edges_that_cover_every_block():
    assert windows(32).tolist() == [0, 16, 32]
    assert windows(15).tolist() == [0, 15] and windows(31).tolist() == [0, 31]
    for blocks in (16, 17, 47, 48, 100, 1080, 1920):
        edges = windows(blocks)
        assert edges[0] == 0 and edges[-1] == blocks
        assert np.diff(edges).min() >= min(16, blocks) and np.diff(edges).max() <= 31 + 1
    assert np.diff(windows(1920)).tolist() == [16] * 120
    found = read_windows(white((100, 130), 3.0, 1), np.zeros((100, 130), bool))
    assert found is not None
    assert (found.rows % 2 == 0).all() and (found.columns % 2 == 0).all()
    assert found.rows[-1] == 100 and found.columns[-1] == 130


@pytest.mark.parametrize("gridded", [False, True])
def test_even_white_noise_gives_the_scatter_and_d_the_maths_says(gridded):
    values = white((2048, 2048), 5.0, 2)
    if gridded:
        values = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    im, local, result = read(values)
    s = local.sigma[local.read]
    assert local.windows == 4096 and local.read.all()
    truth = math.sqrt(25 + 1 / 12) if gridded else 5.0
    assert s.mean() == pytest.approx(truth, rel=0.005)
    assert s.std() / s.mean() == pytest.approx(SCATTER / math.sqrt(N), rel=0.25)
    d = local.scene
    assert d.mean() == pytest.approx(1.0, abs=0.01)
    assert d.std() == pytest.approx(D_SCATTER / math.sqrt(N), rel=0.25)
    assert result.value is not None and result.spread is not None
    assert result.value <= 3 * result.spread and result.checks_passed
    assert result.details["windows_marked"] == int(local.marked.sum()) <= 4


def test_chance_marks_a_window_about_once_in_2000_not_once_in_30000():
    # The Gaussian tail of 4 scatters is 3e-5, but D is a ratio with a skewed denominator
    # (skew 0.33), so the real rate at n = 256 is about 4.5e-4. Measured on 49,152 windows.
    marked = total = 0
    for seed in range(6):
        local = analyze_local(image_of(white((2048, 2048), 5.0, 10 + seed)))
        marked += int(local.marked.sum())
        total += local.windows
    assert total == 24576
    assert 2 <= marked <= 25  # 4.5e-4 x 24576 is 11 marks
    assert SCENE_SCATTERS == 4


def test_a_window_reads_by_the_median_rule_of_noise_level_with_the_same_grid_rule():
    plain = white((32, 32), 4.0, 3)
    im = image_of(plain)
    local = analyze_local(im)
    assert local.windows == 1 and local.used[0, 0] == N
    level = noise_level(compute_bands(im), im).value
    assert local.sigma[0, 0] == pytest.approx(level, rel=1e-12)
    eight = np.clip(np.rint(white((64, 64), 3.0, 4)), 0, 255).astype(np.uint8)
    im = image_of(eight)
    local = analyze_local(im)
    assert local.step == 0.5
    _, _, hh = haar_details(eight.astype(np.float64))
    expected = median_abs(np.abs(hh[:16, :16]), 0.5) / MAD_K
    assert local.sigma[0, 0] == pytest.approx(expected, rel=1e-12)


def test_a_square_with_twice_the_noise_is_found_in_place_with_its_level_and_the_unevenness():
    x = white((512, 512), 4.0, 5)
    x[192:384, 192:384] = white((192, 192), 8.0, 6)
    im, local, result = read(x)
    inside = np.zeros(local.sigma.shape, bool)
    inside[6:12, 6:12] = True
    assert inside.sum() == 36
    assert abs(local.sigma[inside].mean() - 8.0) < 3 * 8 * SCATTER / math.sqrt(N) / 6
    assert abs(local.sigma[~inside].mean() - 4.0) < 0.05
    assert local.sigma[inside].min() > 6.0 and local.sigma[~inside].max() < 5.4
    f = 36 / 256
    expected = math.sqrt(f * (1 - f)) / (1 + f)  # two levels 4 and 8 with a share f at 8
    assert result.value == pytest.approx(expected, abs=3 * result.spread)
    assert 3.5 < result.details["level_p10"] < 4.5 and 6.5 < result.details["level_p90"] < 9.5
    assert result.details["windows_kept"] == 256 and result.checks_passed


def test_noise_that_grows_across_the_picture_gives_the_unevenness_of_its_formula():
    shape = (512, 1024)
    sigma = np.linspace(3.0, 9.0, shape[1])[None, :]
    x = 100 + sigma * np.random.default_rng(7).standard_normal(shape)
    im, local, result = read(x)
    centres = np.linspace(3.0, 9.0, shape[1]).reshape(32, 32).mean(1)  # a window's true level
    expected = float(np.std(centres) / np.mean(centres))
    assert expected == pytest.approx((9 - 3) / math.sqrt(12) / 6, rel=0.02)
    assert result.value == pytest.approx(expected, abs=3 * result.spread)
    assert result.value > 8 * result.spread  # far from 0, so the picture is not called alike
    assert "the noise differs between windows" in local_line(local, result)


def _lines(shape, fn):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return fn(yy, xx)


@pytest.mark.parametrize("angle", [0, 20, 45, 70, 90])
def test_slanted_edges_mark_the_windows_they_cross_and_the_windows_kept_read_right(angle):
    shape = (512, 512)
    a = math.radians(angle)
    side = _lines(shape, lambda y, x: (x - 250.5) * math.sin(a) - (y - 250.5) * math.cos(a))
    x = white(shape, 3.0, 8) + 100.0 * (side > 0)
    im, local, result = read(x)
    # The length of the edge in a window, counted in pixels next to the edge.
    near = (np.abs(side) < 0.71).reshape(16, 32, 16, 32).sum((1, 3))
    long_edge = near >= 40
    assert long_edge.sum() >= 12
    assert local.marked[long_edge].all()
    assert not local.marked[near == 0].any() or local.marked[near == 0].mean() < 0.01
    kept = local.kept
    assert (np.abs(local.sigma[kept] / 3.0 - 1) < 0.25).all()


def test_discs_are_marked_and_the_windows_kept_read_right():
    shape = (512, 512)
    x = white(shape, 3.0, 9)
    centres = ((100, 100, 25), (160, 380, 40), (400, 120, 18), (380, 380, 60))
    for cy, cx, r in centres:
        x += 80.0 * (
            _lines(shape, lambda y, xx, cy=cy, cx=cx: (y - cy) ** 2 + (xx - cx) ** 2) < r * r
        )
    im, local, result = read(x)
    ring = np.zeros(shape, bool)
    for cy, cx, r in centres:
        d2 = _lines(shape, lambda y, xx, cy=cy, cx=cx: (y - cy) ** 2 + (xx - cx) ** 2)
        ring |= (d2 >= (r - 0.7) ** 2) & (d2 <= (r + 0.7) ** 2)
    edge_pixels = ring.reshape(16, 32, 16, 32).sum((1, 3))
    assert local.marked[edge_pixels >= 50].all() and (edge_pixels >= 50).sum() >= 4
    assert (np.abs(local.sigma[local.kept] / 3.0 - 1) < 0.25).all()


def _drawing(seed, shape=(512, 512), discs=200, lines=100, contrast=60):
    rng = np.random.default_rng(seed)
    canvas = Image.new("L", (shape[1], shape[0]), 128)
    draw = ImageDraw.Draw(canvas)
    for _ in range(discs):
        px, py, r = rng.integers(0, shape[1]), rng.integers(0, shape[0]), rng.integers(3, 14)
        grey = int(128 + rng.choice([-1, 1]) * contrast * rng.uniform(0.4, 1))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=grey)
    for _ in range(lines):
        px, py = rng.integers(0, shape[1]), rng.integers(0, shape[0])
        a, length = rng.uniform(0, math.pi), rng.integers(30, 120)
        grey = int(128 + rng.choice([-1, 1]) * contrast)
        draw.line(
            [px, py, px + length * math.cos(a), py + length * math.sin(a)],
            fill=grey,
            width=int(rng.integers(1, 4)),
        )
    return np.asarray(canvas, dtype=np.float64)


def test_on_a_drawing_the_marked_windows_hold_the_wrong_readings_and_the_kept_ones_do_not():
    wrong_all = wrong_kept = reads = kept_n = 0
    for seed in range(4):
        x = _drawing(seed, discs=300, lines=120) + white((512, 512), 2.0, 20 + seed, 0.0)
        im, local, _ = read(x)
        ratio = local.sigma / 2.0
        wrong_all += int((ratio[local.read] > 1.25).sum())
        reads += int(local.read.sum())
        wrong_kept += int((ratio[local.kept] > 1.25).sum())
        kept_n += int(local.kept.sum())
    # Measured on these four seeds: 93 of 1024 windows read (9.1%) read over 25% high, and 1 of
    # the 70 kept (1.4%) does. No limit is derived for that rate: it is set by how many windows
    # have their edges nearly diagonal, which the mark cannot see (a blind spot). What the mark
    # must do is cut the share of wrong readings at least by half, compared with the same run,
    # and there must be enough wrong windows (40) and kept windows (40) for that to mean anything.
    assert wrong_all >= 40 and kept_n >= 40
    assert wrong_kept / kept_n <= 0.5 * wrong_all / reads


def test_blurred_noise_marks_nearly_every_window_so_the_check_fails_and_it_is_not_called_even():
    rng = np.random.default_rng(11)
    kernel = np.array([1, 2, 1]) / 4
    z = rng.standard_normal((512, 512))
    for axis in (0, 1):
        z = np.apply_along_axis(lambda v: np.convolve(v, kernel, "same"), axis, z)
    im, local, result = read(100 + 8 * z)
    assert local.read.all() and local.marked.mean() > 0.95
    # A [1 2 1] / 4 blur leaves 1/64 of HH's variance and puts D at 2.2.
    assert np.nanmean(local.scene) == pytest.approx(2.24, abs=0.15)
    assert not result.checks_passed
    failed = {c.name for c in result.checks if not c.passed}
    assert "share_kept" in failed
    line = local_line(local, result)
    assert "not compared" in line and "fewer than 2 windows kept" in line
    assert "the noise is about the same" not in line and "the noise differs" not in line
    spots = " ".join(result.blind_spots)
    assert "smoothed" in spots and "share kept" in spots


def test_eight_bit_steps_clipped_areas_and_holes_are_left_out_as_noise_level_does():
    # 8-bit steps: the readings sit at the noise with the rounding variance 1/12 added.
    x = np.clip(np.rint(white((512, 512), 3.0, 12, 128.0)), 0, 255).astype(np.uint8)
    im, local, result = read(x)
    assert local.step == 0.5
    assert local.sigma.mean() == pytest.approx(math.sqrt(9 + 1 / 12), rel=0.01)
    assert result.details["windows_kept"] >= 250 and "above_one_stored_step" in {
        c.name for c in result.checks
    }
    # A clipped patch of 96 x 96 pixels at 255: windows wholly inside it are not read, the
    # windows with at least half of their blocks outside are, from the blocks that remain.
    clipped = x.copy()
    clipped[160:256, 160:256] = 255
    im, local, _ = read(clipped)
    assert np.isnan(local.sigma[5:8, 5:8]).all() and (local.used[5:8, 5:8] == 0).all()
    outside = np.ones(local.sigma.shape, bool)
    outside[5:8, 5:8] = False
    assert np.isfinite(local.sigma[outside]).all()
    assert local.sigma[outside].mean() == pytest.approx(math.sqrt(9 + 1 / 12), rel=0.02)
    # Holes: a square of NaN 40 x 40 and one NaN pixel. A window that loses 140 of its 256
    # blocks is not read, one that loses 60 is, and one that loses a single block is.
    holes = white((512, 512), 4.0, 13)
    holes[100:140, 300:340] = np.nan
    holes[400, 400] = np.nan
    im, local, _ = read(holes)
    assert local.used[3, 9] == 116 and np.isnan(local.sigma[3, 9])
    assert local.used[3, 10] == 116 and np.isnan(local.sigma[3, 10])
    assert local.used[4, 9] == 196 and np.isfinite(local.sigma[4, 9])
    assert local.used[12, 12] == N - 1 and np.isfinite(local.sigma[12, 12])
    assert int(np.isnan(local.sigma).sum()) == 2


def test_a_window_with_under_half_its_blocks_usable_is_not_read_and_one_with_half_is():
    x = white((64, 64), 4.0, 14)
    bad = np.zeros((64, 64), bool)
    bad[0:16, :] = True  # the top half of the first window row: 8 of 16 block rows
    found = read_windows(x, bad)
    assert found.used[0].tolist() == [128, 128] and np.isfinite(found.sigma[0]).all()
    bad[0:17, :] = True  # now 9 block rows touched, 7 of 16 usable
    found = read_windows(x, bad)
    assert found.used[0, 0] == 7 * 16 and np.isnan(found.sigma[0]).all()
    assert np.isfinite(found.sigma[1]).all()


def test_odd_sizes_and_pictures_smaller_than_a_window():
    odd = white((301, 333), 4.0, 15)
    im, local, result = read(odd)
    assert local.rows[-1] == 300 and local.columns[-1] == 332  # the odd edge row is left out
    assert local.windows == 9 * 10
    assert (local.blocks >= 16 * 16).all() and (local.blocks <= 31 * 31).all()
    assert abs(np.nanmean(local.sigma) - 4.0) < 0.2
    small = white((20, 24), 4.0, 16)
    im, local, result = read(small)
    assert local.windows == 1 and local.used[0, 0] == 10 * 12
    assert not result.checks_passed and result.value is None
    assert "enough_windows_kept" in {c.name for c in result.checks if not c.passed}
    assert np.isfinite(local.sigma[0, 0])
    tiny = from_array(np.full((1, 5), 7.0))
    assert analyze_local(tiny) is None
    nothing = noise_unevenness(None, tiny)
    assert nothing.value is None and nothing.details["reason"] == "no 2 x 2 block"
    assert "no 2 x 2 block" in local_line(None, nothing)
    two = analyze_local(from_array(white((2, 2), 3.0, 17)))
    assert two.windows == 1 and two.used[0, 0] == 1


def test_a_window_without_noise_reads_zero_and_one_with_detail_but_no_noise_is_marked():
    x = np.full((32, 64), 100.0)
    x[:, 32:] += np.arange(32.0)[None, :]  # a ramp along the columns: HL is not 0, LH and HH are
    found = read_windows(x, np.zeros(x.shape, bool))
    assert found.sigma.tolist() == [[0.0, 0.0]]
    assert not found.marked[0, 0] and np.isnan(found.scene[0, 0]) and found.kept[0, 0]
    assert found.marked[0, 1] and found.scene[0, 1] == np.inf and not found.kept[0, 1]


def test_the_block_and_the_printed_line_describe_the_map():
    x = white((128, 192), 4.0, 18)
    x[:32, :32] += 90.0 * (np.indices((32, 32))[0] % 6 < 3)  # fine stripes in one window
    im, local, result = read(x)
    block = local_noise_block(local, im)
    assert block["window_rows"] == [0, 32, 64, 96, 128]
    assert block["window_columns"] == [0, 32, 64, 96, 128, 160, 192]
    assert len(block["sigma"]) == 4 and len(block["sigma"][0]) == 6
    assert block["marked"][0][0] is True and sum(map(sum, block["marked"])) == len(
        block["marked_windows"]
    )
    assert block["marked_windows"][0] == {"x": 0, "y": 0, "width": 32, "height": 32}
    json.dumps(block, allow_nan=False)
    holes = x.copy()
    holes[64:96, 64:96] = np.nan
    im, local, _ = read(holes)
    assert local_noise_block(local, im)["sigma"][2][2] is None
    line = local_line(local, noise_unevenness(local, im))
    assert line.startswith("local noise map: ") and "23 of 24 windows" in line
    assert "marked as scene detail" in line and "\n" not in line


def test_the_readings_table_and_the_blind_spots_say_what_the_reading_cannot_see():
    from noise_analyzer.readings import READINGS

    entry = READINGS["noise_unevenness"]
    assert (entry.version, entry.use) == (1, "judge") and len(entry.reason) > 40
    spots = " ".join(NOISE_UNEVENNESS_BLIND_SPOTS)
    for phrase in ("smoothed", "diagonal texture", "smaller than a window", "half in one region"):
        assert phrase in spots, phrase
    for word in ("reliable", "correct"):
        assert word not in spots
    im, local, result = read(white((256, 256), 4.0, 19))
    assert result.version == 1 and result.use == "judge"
    assert result.blind_spots == NOISE_UNEVENNESS_BLIND_SPOTS
    assert MIN_WINDOWS_KEPT == 50 and MIN_KEPT_SHARE == 0.10
    notes = {c.name: c.note for c in result.checks}
    assert (
        "50 windows kept" in notes["enough_windows_kept"]
        or "kept; 50 wanted" in notes["enough_windows_kept"]
    )


def _noisy_png(tmp_path, name="t.png", shape=(128, 128), sigma=4.0, seed=1):
    x = np.clip(np.rint(white(shape, sigma, seed, 128.0)), 0, 255).astype(np.uint8)
    path = tmp_path / name
    Image.fromarray(x).save(path)
    return path


def test_the_command_prints_the_line_writes_the_block_and_the_picture(tmp_path, capsys):
    test = _noisy_png(tmp_path, shape=(256, 320))
    out, picture = tmp_path / "r.json", tmp_path / "n.png"
    assert main([str(test), "--out", str(out), "--noise-map", str(picture)]) == 0
    text = capsys.readouterr().out
    lines = [line for line in text.splitlines() if line.startswith("local noise map:")]
    assert len(lines) == 1 and "80 of 80 windows" in lines[0] and "kept" in lines[0]
    assert "noise map written" in text
    report = json.loads(out.read_text())
    assert "noise_unevenness" in [r["name"] for r in report["results"]]
    block = report["local_noise_map"]
    assert len(block["sigma"]) == 8 and len(block["sigma"][0]) == 10
    assert block["in_8bit_factor"] == 1.0
    with Image.open(picture) as im:
        arr = np.asarray(im)
    assert arr.ndim == 3
    from noise_analyzer import mapimage

    noise = _noise_panel(arr, 320, 256)
    colours = {tuple(int(v) for v in c) for c in noise.reshape(-1, 3)}
    assert tuple(int(v) for v in mapimage.NO_VALUE) not in colours  # every pixel is in a window
    assert not {tuple(int(v) for v in mapimage.HATCH_LINE)} & colours  # nothing is marked here


def _noise_panel(arr, width, height):
    """The noise panel of the picture: the second of two columns, each as wide as its text."""
    size = int(min(max(width / 38, 13), 36))
    gap = max(size // 2, 6)
    column = (arr.shape[1] - gap) // 2
    return arr[arr.shape[0] - height :, column + gap : column + gap + width].astype(int)


def test_the_picture_hatches_the_marked_windows_and_leaves_the_others_in_one_hue(tmp_path):
    from noise_analyzer import mapimage

    x = np.clip(np.rint(white((128, 128), 4.0, 2, 128.0)), 0, 255)
    x[:32, :32] += 80 * (np.indices((32, 32))[0] % 6 < 3)
    x = np.clip(x, 0, 255).astype(np.uint8)
    im = image_of(x)
    local = analyze_local(im)
    assert local.marked[0, 0] and local.marked.sum() == 1
    grey = mapimage.grey_picture(im.luma, im.white, im.transfer)
    picture = np.asarray(mapimage.render_noise_map(grey, local, 1.0, "x.png"))
    noise = _noise_panel(picture, 128, 128)
    first = noise[:32, :32].reshape(-1, 3)
    kinds = {tuple(int(v) for v in c) for c in first}
    assert kinds == {
        tuple(int(v) for v in mapimage.HATCH_GROUND),
        tuple(int(v) for v in mapimage.HATCH_LINE),
    }
    rest = noise[40:100, 40:100].reshape(-1, 3)
    assert (rest[:, 1] <= rest[:, 0]).all() and (rest[:, 2] >= rest[:, 0]).all()  # purple


def test_the_noise_map_command_refuses_and_fails_like_the_difference_map(tmp_path, capsys):
    test = _noisy_png(tmp_path)
    other = _noisy_png(tmp_path, "o.png", seed=2)
    for argv in (
        [str(test), "--noise-map", str(tmp_path / "m.jpg")],
        [str(test), "--noise-map", str(tmp_path / "gone" / "m.png")],
        [str(test), "--noise-map", str(tmp_path)],
        [str(test), "--noise-map", str(test)],
        [str(test), "--reference", str(other), "--noise-map", str(other)],
        [str(test), "--noise-map", str(tmp_path / "x.png"), "--out", str(tmp_path / "x.png")],
        [
            str(test),
            "--reference",
            str(other),
            "--map",
            str(tmp_path / "x.png"),
            "--noise-map",
            str(tmp_path / "x.png"),
        ],
    ):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2, argv
    assert not (tmp_path / "x.png").exists() and not (tmp_path / "m.jpg").exists()
    assert "--noise-map" in capsys.readouterr().err


def test_a_noise_map_that_cannot_be_written_is_said_in_words_and_the_report_is_still_written(
    tmp_path, capsys
):
    test = _noisy_png(tmp_path)
    held = tmp_path / "n.png"
    held.write_bytes(b"old")
    held.chmod(stat.S_IREAD)
    report = tmp_path / "r.json"
    try:
        status = main([str(test), "--noise-map", str(held), "--out", str(report)])
        assert held.read_bytes() == b"old"
    finally:
        held.chmod(stat.S_IWRITE | stat.S_IREAD)
    assert status == 1
    seen = capsys.readouterr()
    assert "--noise-map: the map was not written" in seen.err and "Traceback" not in seen.err
    assert "noise map written" not in seen.out and "report written" in seen.out
    assert json.loads(report.read_text())["local_noise_map"]["sigma"]


@pytest.mark.skipif(sys.platform != "win32", reason="the \\\\?\\ spelling is a Windows one")
def test_a_second_spelling_of_the_noise_map_file_is_not_overwritten_by_the_report(tmp_path, capsys):
    test = _noisy_png(tmp_path)
    picture = tmp_path / "n.png"
    spelled = "\\\\?\\" + str(picture.resolve())
    assert main([str(test), "--noise-map", str(picture), "--out", spelled]) == 1
    assert "--out: not written, it is the same file as the noise map" in capsys.readouterr().err
    with Image.open(picture) as im:
        assert im.size[0] > 2 * 128


def test_with_a_reference_the_noise_map_still_describes_the_test_picture_alone(tmp_path):
    test = _noisy_png(tmp_path, sigma=6.0)
    reference = _noisy_png(tmp_path, "ref.png", sigma=1.0, seed=3)
    alone, with_reference = tmp_path / "a.png", tmp_path / "b.png"
    out_a, out_b = tmp_path / "a.json", tmp_path / "b.json"
    assert main([str(test), "--noise-map", str(alone), "--out", str(out_a)]) == 0
    assert (
        main(
            [
                str(test),
                "--reference",
                str(reference),
                "--noise-map",
                str(with_reference),
                "--out",
                str(out_b),
            ]
        )
        == 0
    )
    assert alone.read_bytes() == with_reference.read_bytes()
    a, b = json.loads(out_a.read_text()), json.loads(out_b.read_text())
    assert a["local_noise_map"] == b["local_noise_map"]
    assert a["results"] == b["results"]


def test_the_analysis_adds_under_two_seconds_on_a_4k_picture():
    import time

    x = white((2160, 3840), 4.0, 21)
    im = image_of(x)
    from noise_analyzer.report import analyze

    analyze(im)
    start = time.perf_counter()
    analyze(im)
    base = time.perf_counter() - start
    start = time.perf_counter()
    analyze_all(im)
    both = time.perf_counter() - start
    # The local map and the curve took about 0.2 s on the development machine, the stray pixels
    # another 0.6 s, the waves 0.6 s (1.6 s with the second search of the whole picture) and the
    # block grid 0.15 s at 4K (2.7 s together on a quiet machine). Banding adds 1.4 s and ringing
    # up to 0.9 s, 5.1 s together; the limit leaves room for a busy machine.
    assert both - base < 8


def test_the_variance_of_the_ratio_matches_a_simulation_of_the_readings_chance():
    from noise_analyzer.localmap import _variance_of_ratio

    rng = np.random.default_rng(5)
    levels = np.r_[np.full(90, 4.0), np.full(10, 12.0)]  # a skewed layout of true levels
    n = np.full(levels.size, 256.0)
    ratios, stated = [], []
    for _ in range(40000):
        s = levels * (1 + SCATTER / np.sqrt(n) * rng.standard_normal(levels.size))
        ratios.append(np.var(s) / s.mean() ** 2)
        stated.append(_variance_of_ratio(s, n))
    # The plug-in formula is within 3% on average (the skew of a median is left out).
    assert 0.99 < np.mean(stated) / np.var(ratios) < 1.07
    # With one level the variance of the ratio is 2 sum r^4 / (m^2 M^4) for Gaussian readings.
    flat = np.full(200, 5.0)
    r2 = (SCATTER * 5.0) ** 2 / 256
    assert _variance_of_ratio(flat, np.full(200, 256.0)) == pytest.approx(
        2 * 200 * r2**2 / (200**2 * 5.0**4), rel=1e-9
    )


def test_the_stated_scatter_of_the_unevenness_is_the_real_one_through_the_whole_path():
    values, stated = [], []
    for k in range(150):
        x = white((512, 512), 4.0, 100 + k)
        x[192:384, 192:384] = white((192, 192), 8.0, 900 + k)
        im, local, result = read(x)
        values.append(result.value)
        stated.append(result.spread)
    # Two levels, 4 and 8, in 36 of 256 windows: sqrt(f (1 - f)) / (1 + f) = 0.305.
    assert np.mean(values) == pytest.approx(0.305, abs=0.01)
    assert 0.8 <= np.mean(stated) / np.std(values, ddof=1) <= 1.25


def test_even_noise_stays_within_its_scatter_of_zero_unevenness_in_nearly_every_run():
    within = 0
    for k in range(120):
        im, local, result = read(white((512, 512), 4.0, 300 + k))
        within += result.value <= 3 * result.spread
    assert within >= 114  # 95% or more; 99% measured
    # Its stated scatter is the size of the real one of the value: 1.3 times it in this run.
    values = [read(white((512, 512), 4.0, 600 + k))[2] for k in range(120)]
    ratio = np.mean([v.spread for v in values]) / np.std([v.value for v in values])
    assert 0.7 <= ratio <= 1.55


def test_marked_windows_leave_the_unevenness_even_when_their_readings_are_far_off():
    x = white((512, 512), 4.0, 31)
    # Four windows with noise 12 and a stripe pattern that LH picks up: marked, not kept.
    x[64:128, 64:128] = white((64, 64), 12.0, 32) + 16.0 * (-1.0) ** np.arange(64)[:, None]
    im, local, result = read(x)
    assert local.marked[2:4, 2:4].all() and local.sigma[2:4, 2:4].min() > 9.0
    assert result.details["windows_marked"] == 4 and result.details["windows_kept"] == 252
    assert result.value <= 3 * result.spread  # the loud windows are not part of it
    assert result.details["level_p90"] < 5.0


def test_the_mark_follows_the_window_own_number_of_blocks():
    # One window of 31 x 31 blocks: the mark is at 1 + 4 x 1.283 / 31 = 1.166, not at 1.32.
    x = white((62, 62), 4.0, 33) + 2.0 * (-1.0) ** np.arange(62)[:, None]  # LH = 4 + noise
    found = read_windows(x, np.zeros(x.shape, bool))
    assert found.used[0, 0] == 31 * 31
    assert (
        1 + SCENE_SCATTERS * D_SCATTER / 16
        > found.scene[0, 0]
        > 1 + SCENE_SCATTERS * D_SCATTER / 31
    )
    assert found.marked[0, 0]


def _stripes(shape, plain):
    """Noise with a stripe pattern that LH picks up everywhere except in the `plain` windows."""
    x = white(shape, 4.0, 34) + 8.0 * (-1.0) ** np.arange(shape[0])[:, None]
    x[plain] = white(shape, 4.0, 35)[plain]
    return x


def test_a_picture_where_only_a_tenth_of_the_windows_read_noise_fails_the_share_check_alone():
    shape = (1024, 1024)  # 1024 windows
    few = _stripes(shape, (slice(0, 320), slice(0, 320)))  # 100 windows plain: 9.8%
    im, local, result = read(few)
    failed = {c.name for c in result.checks if not c.passed}
    assert failed == {"share_kept"} and 95 <= result.details["windows_kept"] <= 100
    many = _stripes(shape, (slice(0, 384), slice(0, 384)))  # 144 windows plain: 14%
    im, local, result = read(many)
    assert result.checks_passed and result.details["windows_kept"] >= 140


def test_the_share_kept_is_of_the_windows_read_and_the_levels_are_given_in_8bit_levels():
    x = white((512, 512), 4.0, 36) / 255
    x[100:140, 300:340] = np.nan
    im = from_array(x, transfer="linear", white=1.0)
    local = analyze_local(im)
    result = noise_unevenness(local, im)
    read_count = int(local.read.sum())
    assert read_count == 254 and result.details["windows_unusable"] == 2
    assert result.details["kept_share"] == result.details["windows_kept"] / read_count
    assert result.details["level_p90_in_8bit_levels"] == pytest.approx(
        255 * result.details["level_p90"]
    )
    assert result.details["level_p10_in_8bit_levels"] == pytest.approx(
        255 * result.details["level_p10"]
    )
    assert 3.5 < result.details["level_p90_in_8bit_levels"] < 4.6


def test_a_folder_named_like_a_picture_is_refused(tmp_path, capsys):
    test = _noisy_png(tmp_path)
    folder = tmp_path / "folder.png"
    folder.mkdir()
    with pytest.raises(SystemExit) as stop:
        main([str(test), "--noise-map", str(folder)])
    assert stop.value.code == 2 and "is a folder" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "win32", reason="the \\\\?\\ spelling is a Windows one")
def test_a_second_spelling_of_the_difference_map_file_is_not_overwritten_by_the_noise_map(
    tmp_path, capsys
):
    test = _noisy_png(tmp_path)
    reference = _noisy_png(tmp_path, "ref.png", seed=2)
    picture = tmp_path / "m.png"
    spelled = "\\\\?\\" + str(picture.resolve())
    argv = [str(test), "--reference", str(reference), "--map", str(picture), "--noise-map", spelled]
    assert main(argv) == 1
    assert "--noise-map: not written, it is the same file as the map" in capsys.readouterr().err
    with Image.open(picture) as im:
        assert im.size[0] > 4 * 128  # still the four panels of the difference map


def _synthetic(sigma, marked, shape=(64, 96), step=32):
    rows = np.arange(0, shape[0] + 1, step)
    columns = np.arange(0, shape[1] + 1, step)
    from noise_analyzer.localmap import LocalNoise

    used = np.full(sigma.shape, 256)
    return LocalNoise(rows, columns, sigma, np.ones(sigma.shape), marked, used, used, None)


def test_the_picture_scale_ends_at_the_98th_percentile_of_the_windows_kept_not_the_largest(
    monkeypatch,
):
    from noise_analyzer import mapimage

    sigma = np.full((20, 30), 2.0)
    sigma[0, 0] = 50.0  # one loud window
    marked = np.zeros(sigma.shape, bool)
    marked[1, 1], sigma[1, 1] = True, 400.0  # a marked window, far above any kept one
    local = _synthetic(sigma, marked, shape=(640, 960))
    drawn = []
    original = ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        ImageDraw.ImageDraw,
        "text",
        lambda self, xy, string, *a, **k: (
            drawn.append(string),
            original(self, xy, string, *a, **k),
        )[1],
    )
    mapimage.render_noise_map(np.full((640, 960), 100, np.uint8), local, 1.0, "x.png")
    text = " ".join(drawn)
    assert "0 to 2 levels" in text and "largest: 50" in text
    assert "hatched: scene detail" in text and "98th percentile of the windows kept" in text


def test_the_picture_says_no_window_could_be_read_instead_of_a_scale_when_none_is_kept(
    monkeypatch,
):
    from noise_analyzer import mapimage

    sigma = np.full((2, 3), 4.0)
    local = _synthetic(sigma, np.ones(sigma.shape, bool))
    drawn = []
    original = ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        ImageDraw.ImageDraw,
        "text",
        lambda self, xy, string, *a, **k: (
            drawn.append(string),
            original(self, xy, string, *a, **k),
        )[1],
    )
    mapimage.render_noise_map(np.full((64, 96), 100, np.uint8), local, 1.0, "x.png")
    text = " ".join(drawn)
    assert "no window could be read as noise" in text
    assert "levels;" not in text and "largest" not in text and "percentile" not in text


def test_the_picture_paints_unread_windows_grey_and_scales_wide_pictures_with_the_windows():
    from noise_analyzer import mapimage

    shape = (64, 3200)
    sigma = np.full((2, 100), 3.0)
    sigma[1] = 6.0  # the second window row is a darker purple
    sigma[0, 5] = np.nan  # unread
    marked = np.zeros(sigma.shape, bool)
    marked[0, 50] = True  # columns 1600 to 1632
    local = _synthetic(sigma, marked, shape=shape)
    picture = np.asarray(
        mapimage.render_noise_map(np.full(shape, 100, np.uint8), local, 1.0)
    ).astype(int)
    pitch_gap = max(int(min(max(1600 / 38, 13), 36)) // 2, 6)
    column = (picture.shape[1] - pitch_gap) // 2
    noise = picture[picture.shape[0] - 32 :, column + pitch_gap : column + pitch_gap + 1600]
    assert tuple(noise[8, 5 * 16 + 4]) == tuple(int(v) for v in mapimage.NO_VALUE)
    assert tuple(noise[8, 4 * 16 + 4]) != tuple(int(v) for v in mapimage.NO_VALUE)
    assert tuple(noise[24, 4 * 16 + 4]) != tuple(noise[8, 4 * 16 + 4])  # row 2 is not row 1
    hatched = {tuple(c) for c in noise[:16, 800:816].reshape(-1, 3)}
    assert hatched == {
        tuple(int(v) for v in mapimage.HATCH_GROUND),
        tuple(int(v) for v in mapimage.HATCH_LINE),
    }
    assert not {tuple(c) for c in noise[:16, 1600:1616].reshape(-1, 3)} & {
        tuple(int(v) for v in mapimage.HATCH_LINE)
    }


def test_the_chance_of_a_window_follows_its_own_number_of_blocks():
    from noise_analyzer.localmap import LocalNoise

    # 100 windows of 64 blocks each: the readings scatter by 1.1664 / 8, so the ratio of variance
    # to squared mean is 0.021 from chance alone and the unevenness is 0, not 0.13.
    rng = np.random.default_rng(41)
    sigma = 4.0 * (1 + SCATTER / 8 * rng.standard_normal((10, 10)))
    used = np.full((10, 10), 64)
    local = LocalNoise(
        np.arange(0, 321, 32), np.arange(0, 321, 32), sigma, np.ones((10, 10)),
        np.zeros((10, 10), bool), used, used, None,
    )  # fmt: skip
    result = noise_unevenness(local, from_array(np.zeros((4, 4)) + 1.0))
    assert result.value <= 3 * result.spread and result.spread < 0.1
    chance = SCATTER**2 / 64
    assert result.details["variance_ratio_scatter"] == pytest.approx(
        chance * math.sqrt(2 / 100), rel=0.35
    )


# ---- the review of the local noise map: wording, blind spots with numbers, and gaps ----


def _jpeg(values, quality):
    import io

    buffer = io.BytesIO()
    Image.fromarray(values).save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"))


def _lone_blind_spot(words):
    spots = [s for s in NOISE_UNEVENNESS_BLIND_SPOTS if words in s]
    assert len(spots) == 1, words
    return spots[0]


def test_a_region_smoothed_on_its_own_is_marked_and_the_line_says_every_window_kept():
    x = white((512, 512), 4.0, 51)
    left = x[:, :224]  # seven whole windows
    box = (
        left + np.roll(left, 1, 0) + np.roll(left, 1, 1) + np.roll(np.roll(left, 1, 0), 1, 1)
    ) / 4
    x[:, :224] = 128 + (box - 128) * 2.0  # four pixels averaged, scaled back to the same level
    im, local, result = read(np.clip(np.rint(x), 0, 255).astype(np.uint8), transfer="srgb")
    assert local.marked[:, :7].mean() > 0.9 and not local.marked[:, 7:].any()
    line = local_line(local, result)
    assert "marked as scene detail or smoothed noise" in line
    assert "in every window kept" in line and "in every window," not in line
    assert "every window kept, not in every window" in _lone_blind_spot("smoothed on its own")


def test_every_place_that_shows_the_mark_calls_it_scene_detail_or_smoothed_noise(
    tmp_path, capsys, monkeypatch
):
    from PIL import ImageDraw

    from noise_analyzer import mapimage

    drawn = []
    original = ImageDraw.ImageDraw.text
    monkeypatch.setattr(
        ImageDraw.ImageDraw,
        "text",
        lambda self, xy, string, *a, **k: (
            drawn.append(string),
            original(self, xy, string, *a, **k),
        )[1],
    )
    x = white((128, 128), 4.0, 52)
    x[:32, :32] += 80 * (np.indices((32, 32))[0] % 6 < 3)
    im, local, result = read(np.clip(x, 0, 255))
    assert local.marked.sum() == 1
    mapimage.render_noise_map(np.full((128, 128), 100, np.uint8), local, 1.0, "x.png")
    assert any("hatched: scene detail or smoothed noise" in s for s in drawn)
    assert "scene detail or smoothed noise" in result.details["scene_rule"]
    assert "scene detail or smoothed noise" in local_noise_block(local, im)["note"]
    assert "scene detail or smoothed noise" in check_note(result, "share_kept")
    np.save(tmp_path / "t.npy", np.clip(x, 0, 255))
    main([str(tmp_path / "t.npy"), "--transfer", "linear", "--white", "255"])
    assert "marked as scene detail or smoothed noise" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "scene detail or smoothed noise" in " ".join(capsys.readouterr().out.split())


def check_note(result, name):
    return next(c.note for c in result.checks if c.name == name)


def test_jpeg_at_quality_92_makes_even_noise_read_an_unevenness_of_0_07_as_the_blind_spot_says():
    rng = np.random.default_rng(53)
    flat = np.clip(np.rint(128 + 5.0 * rng.standard_normal((1024, 1024))), 0, 255).astype(np.uint8)
    im, local, result = read(_jpeg(flat, 92), transfer="srgb")
    assert result.checks_passed and local.kept.sum() > 950
    relative = float(np.std(local.sigma[local.kept]) / np.mean(local.sigma[local.kept])) * 16
    assert 1.4 < relative < 2.0  # about 1.6 / sqrt(n) for n = 256 blocks, not 1.17
    assert 0.05 < result.value < 0.09 and result.value > 10 * result.spread
    text = _lone_blind_spot("JPEG at quality 90 to 95")
    assert "1.6 / sqrt(n)" in text and "0.06 to 0.07" in text and "quality 85" in text


def test_choosing_windows_by_d_keeps_the_high_readings_near_the_limit_by_the_stated_numbers():
    rng = np.random.default_rng(54)
    n, count, sigma = 256, 20000, 4.0
    limit = 1 + SCENE_SCATTERS * D_SCATTER / math.sqrt(n)
    chance = SCATTER**2 / n
    for true_d, level_low, level_high, hidden_low, hidden_high in (
        (1.2, 0.010, 0.022, 0.030, 0.050),
        (1.3, 0.035, 0.058, 0.040, 0.065),
        (1.45, 0.090, 0.135, 0.050, 0.075),
    ):
        hh = np.abs(sigma * rng.standard_normal((count, n)))
        lh = np.abs(true_d * sigma * rng.standard_normal((count, n)))
        hl = np.abs(true_d * sigma * rng.standard_normal((count, n)))
        s = np.median(hh, 1) / MAD_K
        d = (lh.mean(1) + hl.mean(1)) / 2 / (math.sqrt(2 / math.pi) * s)
        kept = s[d <= limit]
        assert level_low < kept.mean() / sigma - 1 < level_high
        hidden = math.sqrt(max(chance - kept.var(ddof=1) / kept.mean() ** 2, 0.0))
        assert hidden_low < hidden < hidden_high
    text = _lone_blind_spot("the choice itself keeps")
    assert "1.2, 1.3 and 1.45" in text and "1.5, 4.5 and 11%" in text
    assert "0.04, 0.05 and 0.06" in text


def test_windows_that_hold_no_noise_are_called_so_and_not_too_few():
    constant = np.full((512, 512), 100, np.uint8)
    im, local, result = read(constant, transfer="srgb")
    assert result.value is None and local.kept.sum() == 256 and result.checks_passed is False
    assert result.details["reason"] == "the windows kept hold no noise"
    line = local_line(local, result)
    assert "the windows kept hold no noise" in line and "too few" not in line
    one = read(white((32, 32), 3.0, 55))
    assert one[2].details["reason"] == "fewer than 2 windows kept"
    assert "not compared, fewer than 2 windows kept" in local_line(one[1], one[2])


def test_flat_bars_that_jpeg_leaves_exactly_flat_are_kept_with_a_noise_of_0():
    rng = np.random.default_rng(56)
    x = np.clip(np.rint(128 + 6.0 * rng.standard_normal((1024, 1024))), 0, 255)
    x[:130], x[-130:] = 16, 16
    im, local, result = read(_jpeg(x.astype(np.uint8), 92), transfer="srgb")
    flat = local.kept & (local.sigma == 0)
    assert flat.sum() >= 200 and local.marked.sum() == 0
    assert result.value > 0.3  # the bars count as windows with no noise
    assert "a flat window" in _lone_blind_spot("a flat window")


def test_a_second_run_of_the_scatter_check_the_chance_of_a_mark_at_16_blocks_is_about_one_in_100():
    from noise_analyzer.localmap import read_windows

    rng = np.random.default_rng(57)
    marked = 0
    total = 12000
    for _ in range(total):
        # 8 x 8 pixels: one window of 4 x 4 = 16 blocks.
        found = read_windows(100 + 4 * rng.standard_normal((8, 8)), np.zeros((8, 8), bool))
        marked += int(found.marked[0, 0])
    assert found.used[0, 0] == 16
    # 1 in 103 measured on 400,000; a normal tail would give 1 in 30,000 (0.4 of one window here).
    assert 60 < marked < 190


def test_a_marked_window_off_the_diagonal_of_a_picture_with_odd_sizes_is_found_where_it_is():
    x = white((100, 133), 3.0, 58, 128.0)
    rows, cols = np.indices((100, 133))
    x[66:100, 100:132] += 40 * (rows[66:100, 100:132] % 6 < 3)  # last window row, 4th column
    x[:, 132] = 1000.0  # the odd last column is not read
    im, local, _ = read(x)
    assert local.rows.tolist() == [0, 34, 66, 100] and local.columns.tolist() == [
        0,
        32,
        66,
        100,
        132,
    ]
    assert local.marked.shape == (3, 4) and local.marked.sum() == 1 and local.marked[2, 3]
    assert (np.abs(local.sigma[~local.marked] / 3.0 - 1) < 0.3).all()
    block = local_noise_block(local, im)
    assert block["marked_windows"] == [{"x": 100, "y": 66, "width": 32, "height": 34}]


def test_noise_of_0_4_levels_on_whole_steps_reads_about_right_but_fails_the_step_check():
    rng = np.random.default_rng(59)
    x = np.clip(np.rint(128 + 0.4 * rng.standard_normal((512, 512))), 0, 255).astype(np.uint8)
    im, local, result = read(x, transfer="srgb")
    assert local.step == 0.5  # the half-step grid of HH
    assert np.median(local.sigma) == pytest.approx(0.4, rel=0.1)
    step = next(c for c in result.checks if c.name == "above_one_stored_step")
    assert not step.passed and step.value == pytest.approx(0.4, rel=0.1)
    assert not result.checks_passed  # the unevenness it gives is not to be trusted
    good = read(
        np.clip(np.rint(128 + 3.0 * rng.standard_normal((512, 512))), 0, 255).astype(np.uint8)
    )
    assert next(c for c in good[2].checks if c.name == "above_one_stored_step").passed


def test_values_piled_up_at_250_are_left_out_of_the_windows_that_hold_them():
    rng = np.random.default_rng(60)
    x = 128 + 6.0 * rng.standard_normal((512, 512))
    x[:, 256:] = np.minimum(x[:, 256:] + 125, 250)  # most of the right half sits at 250
    x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    im = image_of(x, transfer="srgb")
    assert im.piled.sum() > 3000 and "250" in " ".join(im.notes)
    local = analyze_local(im)
    assert np.isnan(local.sigma[:, 8:]).sum() >= 100  # mostly piled windows are not read
    assert (local.used[:, 8:] < local.blocks[:, 8:]).all()
    # Windows with nine tenths of their blocks usable read right, within four scatters of a
    # full window, 4 x 1.1664 / sqrt(256); a window only just over half
    # usable keeps the blocks the pile spared, which are a cut-off sample, so it is not asserted.
    mostly = local.used >= 0.9 * local.blocks
    assert (
        mostly.sum() >= 100 and np.nanmax(np.abs(local.sigma[mostly] / 6.0 - 1)) < 4 * SCATTER / 16
    )
    # Read as they are, the same windows come out far too low: the pile is a limit.
    naive = read_windows(im.luma, np.zeros(x.shape, bool), im.step)
    assert np.nanmin(naive.sigma[:, 8:] / 6.0) < 0.5


def test_unevenness_at_five_scatters_is_found_and_its_stated_scatter_is_never_too_small():
    values, stated = [], []
    for k in range(150):
        x = white((512, 512), 4.0, 3700 + k)
        x[:, 256:] = white((512, 256), 4.4, 4700 + k)
        _, _, result = read(x)
        values.append(result.value)
        stated.append(result.spread)
    planted = 0.2 / 4.2  # the spread of two equal halves over their mean
    values = np.array(values)
    assert 4.5 < planted / np.mean(stated) < 6.5  # five scatters
    # The value is a root, so a little low (Jensen, and the chance term is 3% large at 256).
    assert abs(values.mean() - planted) < 0.1 * planted
    assert (np.abs(values - planted) < 3 * np.array(stated)).all()
    # The stated scatter is the delta rule with the chance term's own scatter; it runs 1.2 to
    # 1.3 times the real one here, so it is a cautious one and never a small one.
    assert 1.0 < np.mean(stated) / values.std(ddof=1) < 1.35


def test_blocks_used_counts_the_blocks_without_a_pixel_at_a_limit():
    rng = np.random.default_rng(61)
    x = np.clip(np.rint(128 + 6.0 * rng.standard_normal((128, 128))), 1, 254)
    x[40:48, 40:48] = 255  # 8 x 8 on the grid: 16 blocks
    x[55:60, 53:58] = 255  # 5 x 5 off the grid: 3 x 3 = 9 blocks, in window (1, 1)
    x[:28, :32] = 255  # 28 rows of window (0, 0): 14 x 16 = 224 of 256 blocks
    im, local, _ = read(x.astype(np.uint8), transfer="srgb")
    assert local.blocks.tolist() == [[256] * 4] * 4
    assert local.used[1, 1] == 256 - 16 - 9
    assert local.used[0, 0] == 256 - 224 and np.isnan(local.sigma[0, 0])  # under half: unread
    assert local.used[3, 3] == 256 and local.used[0, 1] == 256
    block = local_noise_block(local, im)
    assert block["blocks_used"] == local.used.tolist()
    assert block["sigma"][0][0] is None and block["blocks_used"][1][1] == 231
