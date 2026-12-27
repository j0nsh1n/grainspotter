"""Runs the measurements on one image and writes the report."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from noise_analyzer.banding import Banding, analyze_banding, banding_reading
from noise_analyzer.blockgrid import BlockGrid, analyze_grid, grid_reading
from noise_analyzer.brightness import NoiseCurve, brightness_readings, read_curve
from noise_analyzer.checks import KINDS_EXPLAINED
from noise_analyzer.image import PIXEL_HASH_COVERS, WorkingImage, pixel_sha256
from noise_analyzer.localmap import LocalNoise, analyze_local, noise_unevenness
from noise_analyzer.measure import clipped_fraction, compute_bands, noise_level, whiteness_ratio
from noise_analyzer.patches import (
    Patches,
    analyze_patches,
    patches_reading,
    with_second_opinion,
)
from noise_analyzer.periodic import Waves, analyze_waves, periodic_reading
from noise_analyzer.result import Check, Result
from noise_analyzer.ringing import Ringing, analyze_ringing, ringing_reading
from noise_analyzer.stray import StrayPixels, analyze_strays, stray_reading

SCHEMA = "noise-analyzer.report/1"
# Above this share of pinned pixels the noise level is not trusted.
MAX_CLIPPED = 0.01
# How far the whiteness ratio may sit from 1, before its own scatter is added.
# It covers the ratio's own error on whole-number pixels, measured at up to
# 0.009. Mild smoothing moves the ratio about 1.4 times as far as it lowers the
# noise level, so 0.03 stands for a level about 2% low.
WHITE_MARGIN = 0.03
# Beyond this scatter the ratio says too little and the comparison is not made.
# At the limit, 160 pixels a side, smoothing that lowers the noise level by a
# tenth is still caught four times in five (measured).
MAX_RATIO_SPREAD = 1 / 30


def cross_checks(image: WorkingImage, clipped: Result, white: Result) -> tuple[Check, ...]:
    """Checks on the noise level that need another reading or the whole image."""
    share = float(np.mean(image.at_low | image.at_high | image.piled))
    checks = [
        Check(
            "little_clipping",
            share <= MAX_CLIPPED,
            "pixels at a limit lost part of their noise, and so did pixels just short of it",
            share,
        )
    ]
    if white.value is None or white.spread is None:
        usable = image.luma[~(image.invalid | image.at_low | image.at_high | image.piled)]
        constant = usable.size > 0 and float(usable.max()) == float(usable.min())
        note = "no reading at the next scale to compare with; only a constant image passes"
        checks.append(Check("noise_is_white", constant, note))
        return tuple(checks)
    room = WHITE_MARGIN + 3 * white.spread
    if abs(white.value - 1) > room:
        note = f"whiteness ratio should lie within {room:.2f} of 1"
        checks.append(Check("noise_is_white", False, note, white.value))
    else:
        blunt = white.spread / white.value > MAX_RATIO_SPREAD
        note = (
            "too few blocks to tell white noise from smoothed noise"
            if blunt
            else f"whiteness ratio lies within {room:.2f} of 1"
        )
        checks.append(Check("noise_is_white", not blunt, note, white.value))
    return tuple(checks)


def analyze(image: WorkingImage) -> list[Result]:
    """All step-1 readings.

    The noise level also carries the checks that depend on the other two,
    because a level read at the finest scale understates noise that is clipped
    or not white.
    """
    bands = compute_bands(image)
    level = noise_level(bands, image)
    clipped = clipped_fraction(image)
    white = whiteness_ratio(bands)
    level = replace(level, checks=level.checks + cross_checks(image, clipped, white))
    return [level, clipped, white]


class Analysis(NamedTuple):
    """Every reading of one picture, with the local noise map, the curve, the stray pixels, the
    repeating waves, the band borders and the edges behind some."""

    results: list[Result]
    local: LocalNoise | None
    curve: NoiseCurve | None
    stray: StrayPixels
    waves: Waves
    grid: BlockGrid
    patches: Patches
    banding: Banding
    ringing: Ringing


def analyze_all(image: WorkingImage) -> Analysis:
    """The step-1 readings, the noise unevenness, the noise gain, the read noise, the stray
    pixels, the repeating patterns, the block grid, the banding and the ripples beside edges.

    The local noise map and the noise curve behind three of them, the pixels flagged, the
    patterns found, the block grid, the band borders and the edges come with them. The command and
    `analyze_pairs` use this one, so their reports agree. The map and the curve are None only for
    a picture that is not even one 2 x 2 block.
    """
    local = analyze_local(image)
    curve = read_curve(image, local)
    gain, read = brightness_readings(curve, image)
    step_one = analyze(image)
    found = analyze_strays(image, step_one[0], local)
    waves = analyze_waves(image)
    grid = analyze_grid(image)
    found_patches = analyze_patches(image)
    bands = analyze_banding(image)
    edges = analyze_ringing(image)
    second = patches_reading(found_patches, image)
    step_one = [with_second_opinion(step_one[0], second), second, *step_one[1:]]
    results = [
        *step_one,
        noise_unevenness(local, image),
        gain,
        read,
        stray_reading(found, image),
        periodic_reading(waves, image),
        grid_reading(grid, image),
        banding_reading(bands, ~image.invalid),
        ringing_reading(edges, image),
    ]
    return Analysis(results, local, curve, found, waves, grid, found_patches, bands, edges)


def build_report(
    image: WorkingImage,
    results: list[Result],
    comparison: dict[str, Any] | None = None,
    local_noise_map: dict[str, Any] | None = None,
    noise_vs_brightness: dict[str, Any] | None = None,
    stray_pixels: dict[str, Any] | None = None,
    repeating_patterns: dict[str, Any] | None = None,
    block_grid: dict[str, Any] | None = None,
    noise_second_opinion: dict[str, Any] | None = None,
    banding: dict[str, Any] | None = None,
    ringing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The report. A `comparison` block is added only when a reference was given, a
    `local_noise_map` block only when the local noise map of the picture is passed, a
    `noise_vs_brightness` block only when its curve is, a `stray_pixels` block only when the
    flagged pixels are, a `repeating_patterns` block only when the patterns are and a
    `block_grid` block only when the grid is, a `noise_second_opinion` block only when it is, a
    `banding` block only when it is and a `ringing` block only when the edges are."""
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "source": image.source,
        "image": {
            "width": image.width,
            "height": image.height,
            "channels": image.channels,
            "bit_depth": image.bit_depth,
            "white": image.white,
            "white_assumed": image.white_assumed,
            "above_white": image.above_white,
            "step": image.step,
            "transfer": image.transfer,
            "transfer_assumed": image.transfer_assumed,
            "notes": list(image.notes),
            "sha256_file": image.file_sha256,
            "sha256_pixels": pixel_sha256(image),
            "sha256_pixels_covers": PIXEL_HASH_COVERS,
        },
        "checks_explained": KINDS_EXPLAINED,
        "results": [r.to_dict() for r in results],
    }
    if comparison is not None:
        report["comparison"] = comparison
    if local_noise_map is not None:
        report["local_noise_map"] = local_noise_map
    if noise_vs_brightness is not None:
        report["noise_vs_brightness"] = noise_vs_brightness
    if stray_pixels is not None:
        report["stray_pixels"] = stray_pixels
    if repeating_patterns is not None:
        report["repeating_patterns"] = repeating_patterns
    if block_grid is not None:
        report["block_grid"] = block_grid
    if noise_second_opinion is not None:
        report["noise_second_opinion"] = noise_second_opinion
    if banding is not None:
        report["banding"] = banding
    if ringing is not None:
        report["ringing"] = ringing
    return report


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")
