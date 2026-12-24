"""Measures how often the analyzer's noise level is wrong on pictures with known truth.

    uv run python tools/miss_rate.py PACK [--out FILE.json]

PACK is a gtbench dataset folder (`manifest.json`, schema gtbench.manifest/1)
whose stills carry planted Gaussian noise, added as the last change to the
picture apart from a clip and a rounding step. For every still the degraded
picture is analyzed and the noise level compared with the planted one.

A reading counts as off when it differs from the truth by more than 5%. The
numbers that matter, per decision 5 of docs/plan.md:

- miss: every check passed and the reading is off. This is the rate to keep low.
- lost: a check failed although the reading is within 5%.
- caught: a check failed and the reading is off.

The truth for the brightness reading follows from the planted noise. Noise of
strength s that is independent in the three channels gives s * 0.7496 in
brightness, where 0.7496 is the root of the summed squared weights. A rounding
step first adds its own spread to each channel, the step over the root of 12.
A clip step changes the picture's noise without changing the planted number, so
each row also shows the share of samples the clip changed.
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
    clipped: float

    @property
    def verdict(self) -> str:
        off = self.error is None or abs(self.error) > OFF
        if self.checks_passed:
            return "miss" if off else "right"
        return "caught" if off else "lost"


def planted(still: dict) -> tuple[float, float, float]:
    """The planted noise strength, the spread rounding added, and the share of samples clipped.

    All three come from the `truth` of the still's steps, as the gtbench
    specification defines them. The noise step records `sigma_8bit`, the
    strength on the 0 to 255 scale. A quantize step records
    `uniform_error_sigma`, its step over the root of 12, on the 0 to 1 scale.
    A clip step records `clipped_fraction`.
    """
    truths = [step.get("truth") or {} for step in still["steps"]]

    def recorded(key: str) -> list[float]:
        return [float(truth[key]) for truth in truths if key in truth]

    noise = recorded("sigma_8bit")
    if len(noise) != 1:
        raise ValueError(f"still {still['id']}: {len(noise)} noise steps, expected 1")
    rounding = math.sqrt(sum(s * s for s in recorded("uniform_error_sigma")))
    return noise[0] / 255, rounding, max(recorded("clipped_fraction"), default=0.0)


def expected_reading(sigma: float, rounding: float, channels: int) -> float:
    """What the brightness noise level should read, in the units of the stored picture."""
    return math.hypot(sigma, rounding) * (LUMA_GAIN if channels >= 3 else 1.0)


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
        sigma, rounding, clipped = planted(still)
        truth = expected_reading(sigma, rounding, image.channels)
        error = None if level.value is None else level.value / truth - 1
        failed = tuple(c.name for c in level.checks if not c.passed)
        row = Row(still["id"], truth, level.value, error, level.checks_passed, failed, clipped)
        rows.append(row)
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
        print(f"{row.verdict:<7}{row.still:<28}{reading:>10}  clipped {row.clipped:6.2%}  {failed}")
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
