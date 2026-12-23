"""The step-1 measurements: noise level, clipped fraction, whiteness ratio.

The math is derived in docs/math-walkthrough.html, sections 2 and 8.
"""

import math
from dataclasses import dataclass

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.result import Check, Result

# The median of |Z| for Z ~ N(0, 1): the point where the normal CDF reaches 3/4.
MAD_K = 0.6744897501960817
# Standard deviation of the median rule from n pure-noise values is SCATTER * sigma / sqrt(n).
SCATTER = 1.1664
# Below this many blocks one reading scatters by more than 3.6%.
MIN_BLOCKS = 1024
MIN_BLOCKS_NEXT_SCALE = 256
MAX_EXCLUDED = 0.10
MAX_CLIPPED = 0.01
WHITE_RANGE = (0.85, 1.15)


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


def median_abs(values: np.ndarray) -> float:
    """Median of non-negative values that interpolates inside a run of ties.

    Integer pixels put HH on a lattice of half levels, so thousands of blocks
    share the median value and the plain median can only move in steps of half
    a level. Each distinct value v stands for everything that rounded to it:
    the interval halfway to its neighbours, or [0, halfway up) for 0. The
    result is the point in the median's interval where half the count is
    reached. With no ties this is the ordinary median.
    """
    v = np.sort(np.asarray(values, dtype=np.float64), axis=None)
    n = v.size
    if n == 0:
        return math.nan
    x = v[(n - 1) // 2]
    below = int(np.searchsorted(v, x, side="left"))
    upto = int(np.searchsorted(v, x, side="right"))
    if upto - below < 2:
        return float(np.median(v))
    has_down, has_up = below > 0, upto < n
    if not has_down and not has_up:
        return float(x)
    up = float(v[upto] - x) / 2 if has_up else 0.0
    down = float(x - v[below - 1]) / 2 if has_down else (0.0 if x == 0 else up)
    if not has_up:
        up = down
    return float(x - down + (n / 2 - below) / (upto - below) * (down + up))


@dataclass(frozen=True)
class Bands:
    """|HH| at the finest scale and the next one, computed once per image.

    Blocks that touch a pinned or invalid pixel are left out of both.
    """

    fine: np.ndarray
    coarse: np.ndarray
    fine_blocks: int
    invalid_pixels: int


def compute_bands(image: WorkingImage) -> Bands:
    bad = image.at_low | image.at_high | image.invalid
    ll, hh = haar_level(image.luma)
    bad1 = _block_any(bad)
    _, hh2 = haar_level(ll)
    bad2 = _block_any(bad1)
    return Bands(
        fine=np.abs(hh[~bad1]),
        coarse=np.abs(hh2[~bad2]),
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
            f"{excluded} blocks touch a pinned or invalid pixel; noise beside them is cut off too",
            share,
        ),
        Check(
            "finite_values",
            bands.invalid_pixels == 0,
            f"{bands.invalid_pixels} pixels held NaN or infinity and were left out",
            bands.invalid_pixels,
        ),
    )
    if n == 0:
        return Result("noise_level", None, "file units", None, checks, {"blocks_used": 0})
    sigma = median_abs(bands.fine) / MAD_K
    details: dict[str, float | int | str] = {
        "blocks_used": n,
        "blocks_excluded": excluded,
        "in_8bit_levels": sigma / image.white * 255,
    }
    if sigma > 0:
        details["psnr_db"] = 20 * math.log10(image.white / sigma)
    if image.bit_depth is not None:
        # Rounding to whole levels adds variance 1/12; the reading includes it.
        details["rounding_floor"] = 1 / math.sqrt(12)
    return Result(
        "noise_level", sigma, "file units", SCATTER * sigma / math.sqrt(n), checks, details
    )


def clipped_fraction(image: WorkingImage) -> Result:
    """Share of pixels with a channel pinned at 0 or at full scale."""
    low = int(np.count_nonzero(image.at_low))
    high = int(np.count_nonzero(image.at_high))
    either = int(np.count_nonzero(image.at_low | image.at_high))
    fraction = either / image.luma.size
    check = Check(
        "little_clipping",
        fraction <= MAX_CLIPPED,
        "pinned pixels have lost part of their noise, and so have their near neighbours",
        fraction,
    )
    return Result(
        "clipped_fraction", fraction, "fraction", None, (check,), {"at_low": low, "at_high": high}
    )


def whiteness_ratio(bands: Bands) -> Result:
    """Median-rule reading at the finest scale over the reading one scale up.

    White noise gives 1. Smoothed or enlarged noise gives less, and then the
    finest-scale noise level understates what is visible.
    """
    n1, n2 = int(bands.fine.size), int(bands.coarse.size)
    fine = median_abs(bands.fine) / MAD_K if n1 else math.nan
    coarse = median_abs(bands.coarse) / MAD_K if n2 else math.nan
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
