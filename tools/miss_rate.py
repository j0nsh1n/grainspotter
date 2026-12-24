"""Measures how often the analyzer's noise level is wrong on pictures with known truth.

    uv run python tools/miss_rate.py PACK [--out FILE.json]

PACK is a gtbench dataset folder (`manifest.json`, schema gtbench.manifest/1)
whose stills carry planted Gaussian noise. For every still the degraded picture
is analyzed and the noise level compared with the planted one.

A reading counts as off when it differs from the truth by more than 5%. The
numbers that matter, per decision 5 of docs/plan.md:

- miss: every check passed and the reading is off. This is the rate to keep low.
- lost: a check failed although the reading is within 5%.
- caught: a check failed and the reading is off.

The truth for the brightness reading follows from the planted noise. Noise of
strength s that is independent in the three channels gives s * 0.7496 in
brightness, where 0.7496 is the root of the summed squared weights. Rounding to
8 bits first adds 1/12 of a squared level to each channel's variance.
"""

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from noise_analyzer import analyze, from_array
from noise_analyzer.image import LUMA_WEIGHTS

OFF = 0.05
LUMA_GAIN = math.sqrt(sum(w * w for w in LUMA_WEIGHTS))


@dataclass(frozen=True)
class Row:
    still: str
    truth: float
    reading: float | None
    error: float | None
    checks_passed: bool
    failed: tuple[str, ...]

    @property
    def verdict(self) -> str:
        off = self.error is None or abs(self.error) > OFF
        if self.checks_passed:
            return "miss" if off else "right"
        return "caught" if off else "lost"


def planted_sigma(still: dict) -> tuple[float, bool]:
    """The planted noise strength as a fraction of full scale, and whether 8-bit rounding followed.

    The noise step records `truth.sigma_8bit`, the strength on the 0 to 255
    scale. A step whose operator has `bits` of 8 rounded the picture afterwards.
    """
    sigma, rounded = None, False
    for step in still["steps"]:
        truth = step.get("truth") or {}
        if "sigma_8bit" in truth:
            sigma = float(truth["sigma_8bit"]) / 255
        if (step.get("op") or {}).get("bits") == 8:
            rounded = True
    if sigma is None:
        raise ValueError(f"still {still['id']}: no step records truth.sigma_8bit")
    return sigma, rounded


def expected_reading(sigma: float, rounded: bool, channels: int) -> float:
    """What the brightness noise level should read, in the units of the stored picture."""
    per_channel = math.sqrt(sigma**2 + (1 / 255) ** 2 / 12) if rounded else sigma
    return per_channel * (LUMA_GAIN if channels >= 3 else 1.0)


def measure(pack: Path) -> list[Row]:
    manifest = json.loads((pack / "manifest.json").read_text())
    if manifest.get("schema") != "gtbench.manifest/1":
        raise ValueError(f"{pack}: not a gtbench.manifest/1 dataset")
    rows = []
    for still in manifest["stills"]:
        entry = still["degraded"]
        data = np.load(pack / entry["path"], allow_pickle=False)
        image = from_array(data, transfer=entry.get("transfer"), source=still["id"])
        level = next(r for r in analyze(image) if r.name == "noise_level")
        sigma, rounded = planted_sigma(still)
        truth = expected_reading(sigma, rounded, image.channels)
        error = None if level.value is None else level.value / truth - 1
        failed = tuple(c.name for c in level.checks if not c.passed)
        rows.append(Row(still["id"], truth, level.value, error, level.checks_passed, failed))
    return rows


def summary(rows: list[Row]) -> dict[str, int]:
    counts = {"right": 0, "miss": 0, "lost": 0, "caught": 0}
    for row in rows:
        counts[row.verdict] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pack", type=Path, help="a gtbench dataset folder")
    parser.add_argument("--out", type=Path, help="write every row and the totals to this JSON file")
    args = parser.parse_args(argv)
    rows = measure(args.pack)
    for row in rows:
        reading = "no reading" if row.error is None else f"{row.error:+7.1%}"
        failed = ", ".join(row.failed)
        print(f"{row.verdict:<7}{row.still:<28}{reading:>10}  {failed}")
    counts = summary(rows)
    passed = counts["right"] + counts["miss"]
    rate = counts["miss"] / passed if passed else float("nan")
    print(f"{len(rows)} stills: {counts}")
    print(
        f"missed among readings with all checks passed: {counts['miss']} of {passed} ({rate:.1%})"
    )
    if args.out:
        body = {"off_by_more_than": OFF, "totals": counts, "rows": [asdict(r) for r in rows]}
        args.out.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
