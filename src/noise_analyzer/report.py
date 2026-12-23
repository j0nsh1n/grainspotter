"""Runs the measurements on one image and writes the report."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.measure import clipped_fraction, compute_bands, noise_level, whiteness_ratio
from noise_analyzer.result import Check, Result

SCHEMA = "noise-analyzer.report/1"
# Above this share of pinned pixels the noise level is not trusted.
MAX_CLIPPED = 0.01
# How far the whiteness ratio may sit from 1, before its own scatter is added.
WHITE_MARGIN = 0.15


def _cross_checks(image: WorkingImage, clipped: Result, white: Result) -> tuple[Check, ...]:
    """Checks on the noise level that need another reading or the whole image."""
    share = clipped.value or 0.0
    checks = [
        Check(
            "little_clipping",
            share <= MAX_CLIPPED,
            "pinned pixels lost part of their noise, and so did pixels just short of the limit",
            share,
        )
    ]
    if white.value is None or white.spread is None:
        checks.append(
            Check("noise_is_white", True, "no noise at the next scale, so nothing to compare")
        )
    else:
        room = WHITE_MARGIN + 3 * white.spread
        checks.append(
            Check(
                "noise_is_white",
                abs(white.value - 1) <= room,
                f"whiteness ratio should lie within {room:.2f} of 1",
                white.value,
            )
        )
    if image.white_assumed:
        usable = image.luma[~image.invalid]
        typical = float(np.median(usable)) if usable.size else 0.0
        checks.append(
            Check(
                "values_fit_assumed_scale",
                typical <= image.white,
                f"full scale was assumed to be {image.white:g}; say so with white=... if it is not",
                typical,
            )
        )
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
    level = replace(level, checks=level.checks + _cross_checks(image, clipped, white))
    return [level, clipped, white]


def build_report(image: WorkingImage, results: list[Result]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "source": image.source,
        "image": {
            "width": image.width,
            "height": image.height,
            "channels": image.channels,
            "bit_depth": image.bit_depth,
            "white": image.white,
            "white_assumed": image.white_assumed,
            "step": image.step,
            "transfer": image.transfer,
            "transfer_assumed": image.transfer_assumed,
            "notes": list(image.notes),
        },
        "results": [r.to_dict() for r in results],
    }


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")
