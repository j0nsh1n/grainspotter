"""Reports for many pictures held in memory, one pair at a time.

`analyze_pairs` takes any iterable of (test, reference) pairs, each side an array or a loaded
`WorkingImage`, the reference possibly None, and yields one `PairReport` per pair, in order. It
reads and writes no files, starts no process or thread, and holds only the pair it is working
on: the next pair is taken from the iterable when the previous report has been handed over. The
report is the one the command writes with `--out` (the same functions build it), so the values
equal those of the single calls exactly; only the `source` of an array is a label with the
pair's number. A pair that cannot be read gives a `PairReport` with the error text and the rest
go on.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from noise_analyzer.banding import banding_block
from noise_analyzer.blockgrid import grid_block
from noise_analyzer.brightness import noise_curve_block
from noise_analyzer.compare import compare_all, comparison_block, map_block
from noise_analyzer.image import Transfer, WorkingImage, from_array
from noise_analyzer.localmap import local_noise_block
from noise_analyzer.patches import patches_block
from noise_analyzer.periodic import periodic_block
from noise_analyzer.report import analyze_all, build_report
from noise_analyzer.ringing import ringing_block
from noise_analyzer.stray import stray_block

Picture = np.ndarray | WorkingImage


@dataclass(frozen=True)
class PairReport:
    """The report of pair number `index`, or the text of the error that stopped it."""

    index: int
    report: dict[str, Any] | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "report": self.report, "error": self.error}


def _working(item: Picture, label: str, transfer: Transfer | None, white: float | None):
    if isinstance(item, WorkingImage):
        return item
    return from_array(item, transfer=transfer, white=white, source=label)


def _report(
    index: int,
    pair: tuple[Picture, Picture | None],
    transfer: Transfer | None,
    white: float | None,
    aligned: bool,
) -> dict[str, Any]:
    test, reference = pair
    image = _working(test, f"pair {index} test", transfer, white)
    results, local, curve, strays, waves, grid, eigen, bands, edges = analyze_all(image)
    local_block = None if local is None else local_noise_block(local, image)
    curve_block = noise_curve_block(curve, image)
    stray = stray_block(strays, image)
    repeating = periodic_block(waves, image)
    block_grid = grid_block(grid, image)
    banding = banding_block(bands)
    second = patches_block(
        eigen,
        next(r for r in results if r.name == "noise_level"),
        next(r for r in results if r.name == "noise_level_second_opinion"),
        image,
    )
    if reference is None:
        return build_report(
            image,
            results,
            None,
            local_block,
            curve_block,
            stray,
            repeating,
            block_grid,
            second,
            banding,
            ringing_block(edges),
        )
    other = _working(reference, f"pair {index} reference", transfer, white)
    compared = compare_all(image, other, aligned=aligned, strays=strays, bands=bands, ringing=edges)
    found = compared.difference_map
    block = comparison_block(
        other,
        compared.results,
        compared.curve,
        None if found is None else map_block(found, compared.pair),
        aligned,
    )
    return build_report(
        image,
        results,
        block,
        local_block,
        curve_block,
        stray,
        repeating,
        block_grid,
        second,
        banding,
        ringing_block(edges),
    )


def analyze_pairs(
    pairs: Iterable[tuple[Picture, Picture | None]],
    *,
    transfer: Transfer | None = None,
    white: float | None = None,
    aligned: bool = False,
) -> Iterator[PairReport]:
    """One `PairReport` for each (test, reference or None) pair, in order.

    `transfer` and `white` apply to the arrays, as `--transfer` and `--white` do to files; a
    `WorkingImage` keeps its own. A pair that is not two pictures, a picture that is not an
    array of pixels, or two pictures that differ in size or transfer give an error entry.
    `aligned` says that the test pictures lie on their references, as `--aligned` does; it holds
    for every pair of the call and means nothing for a pair with no reference.
    """
    for index, pair in enumerate(pairs):
        try:
            yield PairReport(index, _report(index, pair, transfer, white, aligned))
        except (ValueError, TypeError) as exc:
            yield PairReport(index, None, f"{type(exc).__name__}: {exc}")
