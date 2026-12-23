"""Runs the measurements on one image and writes the report."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from noise_analyzer.image import WorkingImage
from noise_analyzer.measure import (
    WHITE_RANGE,
    clipped_fraction,
    compute_bands,
    noise_level,
    whiteness_ratio,
)
from noise_analyzer.result import Check, Result

SCHEMA = "noise-analyzer.report/1"


def analyze(image: WorkingImage) -> list[Result]:
    """All step-1 readings. The noise level also carries the whiteness check,

    because a noise level read at the finest scale understates noise that is
    not white.
    """
    bands = compute_bands(image)
    level = noise_level(bands, image)
    white = whiteness_ratio(bands)
    lo, hi = WHITE_RANGE
    is_white = white.value is not None and lo <= white.value <= hi
    level = replace(
        level,
        checks=level.checks
        + (
            Check(
                "noise_is_white",
                is_white,
                f"whiteness ratio should lie between {lo} and {hi}",
                white.value,
            ),
        ),
    )
    return [level, clipped_fraction(image), white]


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
            "transfer": image.transfer,
            "transfer_assumed": image.transfer_assumed,
        },
        "results": [r.to_dict() for r in results],
    }


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")
