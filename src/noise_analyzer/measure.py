"""The step-1 measurements: noise level, clipped fraction, whiteness ratio.

The math is derived in docs/math-walkthrough.html, sections 2 and 8.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from noise_analyzer.image import LUMA_WEIGHTS, WorkingImage
from noise_analyzer.result import Check, Result

# The median of |Z| for Z ~ N(0, 1): the point where the normal CDF reaches 3/4.
MAD_K = 0.6744897501960817
# Standard deviation of the median rule from n pure-noise values is SCATTER * sigma / sqrt(n).
SCATTER = 1.1664
# Below this many blocks one reading scatters by more than 3.6%.
MIN_BLOCKS = 1024
MIN_BLOCKS_NEXT_SCALE = 256
MAX_EXCLUDED = 0.10
# Above this share of values equal to the median, the ordinary median moves in jumps.
MAX_TIED = 0.02
# A value counts as sitting on a grid when it is within this share of a cell from it.
_ON_GRID = 0.15
# The grid-aware median keeps one counter per cell, so a grid this fine is not used.
_MAX_CELLS = 1_000_000


def haar_level(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One orthonormal Haar level on non-overlapping 2x2 blocks [a b; c d].

    Returns (ll, hh) with ll = (a+b+c+d)/2 and hh = (a-b-c+d)/2. An odd last
    row or column is left out.
    """
    h2, w2 = img.shape[0] // 2, img.shape[1] // 2
    x = img[: 2 * h2, : 2 * w2].astype(np.float64)
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return (a + b + c + d) / 2, (a - b - c + d) / 2


def _block_any(mask: np.ndarray) -> np.ndarray:
    h2, w2 = mask.shape[0] // 2, mask.shape[1] // 2
    m = mask[: 2 * h2, : 2 * w2]
    return m[0::2, 0::2] | m[0::2, 1::2] | m[1::2, 0::2] | m[1::2, 1::2]


def median_abs(values: np.ndarray, step: float | None = None) -> float:
    """Median of non-negative values, corrected for a known grid spacing.

    With `step` None this is the ordinary median. Whole-number pixels put HH on
    a grid, thousands of blocks then share the median value, and the ordinary
    median can only move by whole steps. Given the grid's `step`, each value
    k*step stands for everything that rounded to it, the cell from k-1/2 to
    k+1/2 steps, or from 0 to 1/2 for zero. Inside the median's cell the count
    is taken as evenly spread. The zero cell is the exception, because that
    assumption is poor when the cell holds most of the values. There the share
    p0 of values in the cell gives sigma from P(|Z| < step/2) = p0 for a
    Gaussian.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    n = v.size
    if n == 0:
        return math.nan
    if step is None or float(v.max()) > _MAX_CELLS * step:
        return float(np.median(v))
    cells = np.floor(v / step + 0.5).astype(np.int64)
    counts = np.bincount(cells)
    cum = np.cumsum(counts)
    k = int(np.searchsorted(cum, n / 2, side="left"))
    if k == 0:
        p0 = counts[0] / n
        if p0 >= 1:
            return 0.0
        return MAD_K * (step / 2) / NormalDist().inv_cdf((1 + p0) / 2)
    return float((k - 0.5) * step + (n / 2 - cum[k - 1]) / counts[k] * step)


def _on_grid(values: np.ndarray, cell: float) -> bool:
    """Whether at least half the values sit on a grid of this cell size.

    Brightness of a colour image with independent channels is a weighted sum
    and leaves the grid its channels sit on. Brightness of a grey picture
    stored as colour stays on it.
    """
    if values.size == 0:
        return False
    off = values / cell
    return bool(np.mean(np.abs(off - np.rint(off)) < _ON_GRID) >= 0.5)


def _tied_share(values: np.ndarray) -> float:
    """Share of values equal to either of the two middle values."""
    n = values.size
    middle = np.partition(values, [(n - 1) // 2, n // 2])[[(n - 1) // 2, n // 2]]
    return float(np.mean((values == middle[0]) | (values == middle[1])))


@dataclass(frozen=True)
class Bands:
    """|HH| at the finest scale and the next one, computed once per image.

    Blocks that touch a pinned or invalid pixel are left out of both. Each
    band carries its cell size when the finest band sits on its grid: half the
    spacing of the stored values at the finest scale, a quarter at the next.
    """

    fine: np.ndarray
    coarse: np.ndarray
    fine_step: float | None
    coarse_step: float | None
    fine_blocks: int
    invalid_pixels: int


def compute_bands(image: WorkingImage) -> Bands:
    bad = image.at_low | image.at_high | image.invalid
    ll, hh = haar_level(image.luma)
    bad1 = _block_any(bad)
    _, hh2 = haar_level(ll)
    bad2 = _block_any(bad1)
    fine, coarse = np.abs(hh[~bad1]), np.abs(hh2[~bad2])
    gridded = image.step is not None and _on_grid(fine, image.step / 2)
    return Bands(
        fine=fine,
        coarse=coarse,
        fine_step=image.step / 2 if gridded else None,
        coarse_step=image.step / 4 if gridded else None,
        fine_blocks=int(hh.size),
        invalid_pixels=int(np.count_nonzero(image.invalid)),
    )


def noise_level(bands: Bands, image: WorkingImage) -> Result:
    """Sigma of the noise by the median rule, in the file's own units."""
    n = int(bands.fine.size)
    excluded = bands.fine_blocks - n
    share = excluded / bands.fine_blocks if bands.fine_blocks else 1.0
    checks = (
        Check("enough_blocks", n >= MIN_BLOCKS, f"{n} usable 2x2 blocks; {MIN_BLOCKS} wanted", n),
        Check(
            "few_blocks_excluded",
            share <= MAX_EXCLUDED,
            f"{excluded} blocks touch a pinned, non-finite or transparent pixel",
            share,
        ),
    )
    details: dict[str, float | int | str] = {
        "blocks_used": n,
        "blocks_excluded": excluded,
        "pixels_left_out": bands.invalid_pixels,
    }
    if n == 0:
        return Result("noise_level", None, "file units", None, checks, details)
    sigma = median_abs(bands.fine, bands.fine_step) / MAD_K
    if not (image.white_assumed and image.above_white):
        details["in_8bit_levels"] = sigma / image.white * 255
        if sigma > 0:
            details["psnr_db"] = 20 * math.log10(image.white / sigma)
    if bands.fine_step is None and sigma > 0:
        tied = _tied_share(bands.fine)
        checks += (
            Check(
                "median_not_tied",
                tied <= MAX_TIED,
                "many blocks share the median value, so the reading moves in jumps",
                tied,
            ),
        )
    if image.step is not None:
        # Brightness mixes three channels by weight, which shrinks independent
        # channel noise. Brightness that sits on the half-step grid means the
        # channels move as one, and then nothing shrinks.
        mixes = image.channels >= 3 and bands.fine_step is None
        one_step = image.step * (math.sqrt(sum(w * w for w in LUMA_WEIGHTS)) if mixes else 1.0)
        # Rounding each stored value to its grid adds variance step^2 / 12, and
        # the reading includes it.
        details["rounding_floor"] = one_step / math.sqrt(12)
        checks += (
            Check(
                "above_one_stored_step",
                sigma >= one_step,
                "a reading under one step of the stored values is not accurate",
                sigma / one_step,
            ),
        )
    spread = SCATTER * sigma / math.sqrt(n)
    return Result("noise_level", sigma, "file units", spread, checks, details)


def clipped_fraction(image: WorkingImage) -> Result:
    """Share of pixels with a channel pinned at a limit. An exact count."""
    low = int(np.count_nonzero(image.at_low))
    high = int(np.count_nonzero(image.at_high))
    either = int(np.count_nonzero(image.at_low | image.at_high))
    return Result(
        "clipped_fraction",
        either / image.luma.size,
        "fraction",
        None,
        (),
        {"at_low": low, "at_high": high},
    )


def whiteness_ratio(bands: Bands) -> Result:
    """Median-rule reading at the finest scale over the reading one scale up.

    White noise gives 1. Smoothed or enlarged noise gives less, and then the
    finest-scale noise level understates what is visible.
    """
    n1, n2 = int(bands.fine.size), int(bands.coarse.size)
    fine = median_abs(bands.fine, bands.fine_step) / MAD_K if n1 else math.nan
    coarse = median_abs(bands.coarse, bands.coarse_step) / MAD_K if n2 else math.nan
    has_noise = n2 > 0 and coarse > 0
    checks = (
        Check(
            "enough_blocks_next_scale",
            n2 >= MIN_BLOCKS_NEXT_SCALE,
            f"{n2} usable blocks at the next scale; {MIN_BLOCKS_NEXT_SCALE} wanted",
            n2,
        ),
        Check(
            "next_scale_has_noise", has_noise, "a ratio needs a non-zero reading at the next scale"
        ),
    )
    if not has_noise or n1 == 0:
        return Result("whiteness_ratio", None, "ratio", None, checks, {})
    ratio = fine / coarse
    spread = ratio * SCATTER * math.sqrt(1 / n1 + 1 / n2)
    return Result("whiteness_ratio", ratio, "ratio", spread, checks, {"fine": fine, "next": coarse})
