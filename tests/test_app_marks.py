"""Marks tested for truth: faults planted at known places must carry the marks.

The pictures are made here: stripes whose edges are cut at 0.25 cycles per pixel (the ripples of
an ideal low-pass step), single pixels set far from their neighbours, and steps of 2 levels between
flat bands. The expected places come from how the pictures are built.
"""

import numpy as np
import pytest

from noise_analyzer import analyze_pairs, from_array
from noise_analyzer.app.words import view_of

SHAPE = (384, 512)
EDGE_START, SPACING, CUT = 61.3, 160.0, 0.25
_X = np.arange(0, 1400, 0.001)
_SI = np.concatenate(
    ([0.0], np.cumsum((np.sinc(_X / np.pi)[1:] + np.sinc(_X / np.pi)[:-1]) / 2) * 0.001)
)


def lowpass_step(d):
    """A step cut above CUT cycles per pixel, at distance d from its middle."""
    return 0.5 + np.sign(d) * np.interp(np.abs(2 * np.pi * CUT * d), _X, _SI) / np.pi


def planted(values):
    return from_array(np.clip(np.rint(values), 0, 255).astype(np.uint8), transfer="srgb")


def view_of_picture(image):
    (pair,) = analyze_pairs([(image, None)])
    assert pair.report is not None
    view = view_of(pair.report, "display.bmp", None)
    return {r["id"]: r for r in view["groups"][0]["rows"]}, pair.report


def stripes():
    """Vertical edges at 61.3, 221.3 and 381.3 (between columns 61 and 62, ...), up then down."""
    xx = np.arange(SHAPE[1], dtype=float)[None, :] * np.ones((SHAPE[0], 1))
    out, k, offset = np.full(SHAPE, 80.0), 0, EDGE_START
    while offset < SHAPE[1] + SPACING:
        out += (-1) ** k * 60.0 * lowpass_step(xx - offset)
        offset += SPACING
        k += 1
    return out + 0.6 * np.random.default_rng(1).standard_normal(SHAPE)


def test_every_ringing_square_holds_an_edge_that_was_planted():
    rows, _ = view_of_picture(planted(stripes()))
    ringing = rows["ringing"]
    assert ringing["word"] == "Found"
    edges = [61.3, 221.3, 381.3]
    squares = ringing["marks"]["items"]
    assert squares
    for s in squares:
        assert s["x"] % 64 == 0 and s["y"] % 64 == 0 and (s["w"], s["h"]) == (64, 64)
        assert any(s["x"] <= e < s["x"] + s["w"] for e in edges), s
    assert {s["x"] for s in squares} == {0, 192, 320}


def noisy_flat(seed=2):
    return 100 + np.random.default_rng(seed).normal(0, 3, (200, 300))


def test_a_ring_lies_on_each_planted_stray_pixel_and_on_nothing_else():
    values = noisy_flat()
    planted_at = {(50, 20, True): 90.0, (200, 150, False): -90.0, (7, 190, True): 80.0}
    for (x, y, _), height in planted_at.items():
        values[y, x] += height
    rows, _ = view_of_picture(planted(values))
    strays = rows["strays"]
    assert strays["word"] == "Listed"
    got = {(m["x"], m["y"], m["round"]) for m in strays["marks"]["items"]}
    assert got == {(x + 0.5, y + 0.5, bright) for (x, y, bright) in planted_at}


def bands(columns=(100, 200, 300, 400), step=2):
    out = np.full((96, 500), 100.0)
    for c in columns:
        out[:, c:] += step
    return out + np.random.default_rng(3).normal(0, 0.15, out.shape)


def test_a_line_lies_on_each_planted_band_border_and_runs_along_it():
    columns = (100, 200, 300, 400)
    rows, _ = view_of_picture(planted(bands(columns)))
    banding = rows["banding"]
    assert banding["word"] == "Found"
    lines = banding["marks"]["items"]
    assert lines
    for line in lines:
        # a border between columns c - 1 and c lies on x = c; the line is vertical along it
        assert line["x1"] == pytest.approx(line["x2"])
        assert min(abs(line["x1"] - c) for c in columns) <= 0.5
        assert abs(line["y1"] - line["y2"]) in (16, 32, 64)
    assert {round(line["x1"]) for line in lines} == set(columns)
