"""Stray pixels of one picture: pixels that do not fit among their eight neighbours.

The math is in section 5 of docs/math-walkthrough.html. The functions take arrays, no files.
The picture is never changed and no cleaned copy is made: the pixels are counted and listed.

The residual of a pixel is r = y - m, m the median of the 3 x 3 window around it, the pixel
included. In a flat area with Gaussian noise of standard deviation s the residual has a spread of
0.9715 s, and it is flagged when |r| > k x 0.9715 sigma, with k = 5. The residual is not a
Gaussian: a flag on the high side needs the pixel to lie above the median of the nine, which
is the fifth smallest of the other eight, m8, with mean 0.1525 s and variance 0.187 s^2 and
independent of the pixel. Treating m8 as Gaussian, r = y - m8 has mean -0.1525 s and spread
sqrt(1.187) s = 1.0896 s, and honest noise is flagged with probability

    2 (1 - Phi((0.9715 k + 0.1525) / 1.0896)),   4.3e-6 at k = 5,

where the factor 2 is the mirror case. The page's simulation of 40 million windows gave 4.2e-6.

The sigma of a pixel is the largest of three numbers: the noise level of the whole picture, the
noise reading of the 32 x 32 window of the local noise map the pixel lies in (a window marked as
scene detail too, so a busy window raises its own bar), and half a stored step of the picture,
below which a noise-free picture would have every rounding step flagged. With one number for the
picture, noise that is twice as strong in one half would have every honest pixel of that half
flagged.

Which pixels are tested: those with a full 3 x 3 window of valid values. The first and last row
and column have no such window and are not tested; a pixel with an invalid pixel (not a number,
transparent) in its window is not tested either, as the invalid pixel's stored 0 is no value.
Pinned and piled-up pixels are tested and used: a stuck white pixel in a mid grey area is the
very thing looked for, and a window of pinned values has no residual to flag.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.localmap import LocalNoise
from noise_analyzer.measure import SCATTER
from noise_analyzer.result import Check, Result

# The spread of the residual in units of sigma, in a flat area with Gaussian noise.
RESIDUAL_SPREAD = 0.9715
# The mean and the spread of m8, the median of nine without the pixel itself, in units of sigma.
OTHER_MEAN, OTHER_SPREAD = 0.1525, math.sqrt(1 + 0.187)
# A pixel is flagged when its residual is more than this many residual spreads.
K = 5.0
# Above this share of pixels flagged the method breaks down: the page puts it at 8%.
MAX_SHARE = 0.08
# Pixels listed in the report, strongest first; the full count stands beside them.
MAX_LISTED = 1000
# The bell curve check looks at the share of pixels beyond this many residual spreads.
BELL_K = 2.0
# How far the share beyond BELL_K may differ from the formula's, as a share of it, before chance
# is added: the formula treats m8 as a Gaussian.
BELL_SLACK = 0.25
# Pixels of a chunk of rows that the median network works on at a time.
_CHUNK_ROWS = 256
# The 19 compare-and-swap pairs that put the median of nine into place 4.
_NETWORK = (
    (1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8), (0, 3),
    (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2),
)  # fmt: skip
_NORMAL = NormalDist()

STRAY_BLIND_SPOTS = (
    "a star, a glint, a corner of the scene, a one pixel line and small text have fewer than "
    "four similar neighbours and look the same as a stuck pixel: one picture cannot tell them "
    "apart, so the count is an upper bound on stuck pixels",
    "a blob of two pixels is flagged when both stand out, but a blob of five or more agrees with "
    "itself and is missed, as are impulses smeared by resizing or demosaicing",
    "a pixel stuck at white in an area that is already white, or at black in a black area, "
    "changed nothing and is not flagged",
    "smoothed noise has a smaller residual than the noise level of the picture says, so the "
    "threshold sits too high and weak strays are missed; the bell curve check sees only a large "
    "difference",
    "noise that is stronger in a part of the picture raises the bar of that part to the reading "
    "of its window, which a stray inside the window can raise a little; noise that is weaker in "
    "a part keeps the bar of the whole picture, so a stray under about 4.9 times the picture's "
    "noise level is missed there",
    "the first and last row and column and the pixels beside an invalid pixel are not tested",
    "a picture on a coarse grid of stored steps has a residual on the same grid, and the chance "
    "number is the one for a smooth density",
)


def _median_of_nine(planes: list[np.ndarray]) -> np.ndarray:
    """The median of nine equal-shaped arrays, element by element, by a sorting network.

    The network of 19 compare-and-swap steps does it with `np.minimum` and `np.maximum` and is
    several times faster than a sort of each window of nine.
    """
    p = list(planes)
    for i, j in _NETWORK:
        low = np.minimum(p[i], p[j])
        p[j] = np.maximum(p[i], p[j])
        p[i] = low
    return p[4]


def residuals(luma: np.ndarray) -> np.ndarray:
    """r = y - median of the 3 x 3 window, for every pixel with a full window.

    The result has two rows and two columns fewer than `luma`; its [i, j] belongs to the pixel
    [i + 1, j + 1]. An array under 3 x 3 gives an empty one.
    """
    height, width = luma.shape
    if height < 3 or width < 3:
        return np.empty((max(height - 2, 0), max(width - 2, 0)))
    out = np.empty((height - 2, width - 2))
    for top in range(0, height - 2, _CHUNK_ROWS):
        bottom = min(top + _CHUNK_ROWS, height - 2)
        part = luma[top : bottom + 2]
        planes = [
            part[dy : dy + bottom - top, dx : dx + width - 2] for dy in range(3) for dx in range(3)
        ]
        out[top:bottom] = part[1:-1, 1:-1] - _median_of_nine(planes)
    return out


def chance_rate(k: float = K) -> float:
    """The share of honest pixels with |r| > k x 0.9715 sigma, the formula of the module text."""
    return 2 * (1 - _NORMAL.cdf((RESIDUAL_SPREAD * k + OTHER_MEAN) / OTHER_SPREAD))


def _window_of(edges: np.ndarray, size: int) -> np.ndarray:
    """For each pixel along one axis, the index of its window.

    Only the interior pixels are looked up; the last window ends at the last pixel with a full
    block, which is at or after the last pixel tested.
    """
    return np.searchsorted(edges, np.arange(size), side="right") - 1


def _per_window(mask: np.ndarray, iy: np.ndarray, ix: np.ndarray, shape: tuple[int, int]):
    """How many pixels of `mask` (interior pixels) lie in each window: the sums by block."""
    rows = np.flatnonzero(np.concatenate(([True], iy[1:] != iy[:-1])))
    columns = np.flatnonzero(np.concatenate(([True], ix[1:] != ix[:-1])))
    sums = np.add.reduceat(np.add.reduceat(mask, rows, axis=0, dtype=np.int64), columns, axis=1)
    out = np.zeros(shape, dtype=np.int64)
    out[np.ix_(iy[rows], ix[columns])] = sums
    return out


def _on_grid_edge(t: np.ndarray, cell: float | None) -> np.ndarray:
    """The threshold a residual on a grid of `cell` behaves as, for the chance numbers.

    A residual on a grid takes whole numbers of cells, so |r| > t holds from the next cell above
    t, and that share is what a smooth density gives beyond the middle between the cells below
    and above: (floor(t / cell) + 1/2) cells. Without a grid the threshold is itself.
    """
    if cell is None:
        return t
    return (np.floor(t / cell * (1 + 1e-12)) + 0.5) * cell


def _tail(z: np.ndarray) -> np.ndarray:
    """`chance_rate` for an array of k, 0 where k is infinite."""
    x = (RESIDUAL_SPREAD * z + OTHER_MEAN) / OTHER_SPREAD
    return np.frompyfunc(lambda v: math.erfc(v / math.sqrt(2)), 1, 1)(x).astype(np.float64)


# Nodes and weights of a Gauss quadrature for a standard normal weight, 15 points.
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(15)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def _window_chance(
    sigma: np.ndarray,
    scatter: np.ndarray,
    whole: float,
    k: float,
    cell: float | None,
) -> np.ndarray:
    """The share of honest pixels flagged, window by window, with the reading's own scatter.

    In a window whose true sigma is `sigma` the bar is k x 0.9715 x max(`whole`, s), where s is
    the window's reading, sigma (1 + e) with e normal with standard deviation `scatter`
    (SCATTER / sqrt(blocks)). A reading that falls short of sigma lowers the bar, and the
    chance falls with the bar very fast (a bar 7% too low makes it 3.4 times what it should
    be), so averaging over e puts the chance above the formula where the bar is the reading
    and below it where the picture's level is. Pass `whole` 0 for a bar that is the reading
    alone. A sigma of 0 has no honest pixels to flag.
    """
    live = sigma > 0
    base = np.where(live, sigma, 1.0)
    total = np.zeros(sigma.shape)
    for node, weight in zip(_NODES, _WEIGHTS, strict=True):
        bar = k * RESIDUAL_SPREAD * np.maximum(whole, sigma * (1 + scatter * node))
        total += weight * _tail(_on_grid_edge(bar, cell) / base / RESIDUAL_SPREAD)
    return np.where(live, total, 0.0)


@dataclass(frozen=True)
class StrayPixels:
    """The pixels flagged in one picture, with what the reading and its checks need.

    `ys` and `xs` are the flagged pixels' places in the picture, `residual` their r in file units
    (positive: brighter than its neighbours) and `sigma` the sigma used at each. `tested` is the
    number of pixels with a full window of valid values. `expected_at_bar` is what honest noise
    gives when each window's reading is its true sigma, with the reading's own scatter, and the
    bar is the one used (which the picture's noise level and half a step can raise, and a grid of
    stored steps lowers or raises). `bell_tested` is the number of pixels in windows the local
    noise map kept and `bell_beyond` how many of them lie beyond BELL_K spreads of their
    window's reading.
    """

    height: int
    width: int
    k: float
    ys: np.ndarray
    xs: np.ndarray
    residual: np.ndarray
    sigma: np.ndarray
    tested: int
    left_out_border: int
    left_out_invalid: int
    touching: int
    floor: float
    picture_sigma: float | None
    expected_at_bar: float
    bell_tested: int
    bell_beyond: int

    @property
    def flagged(self) -> int:
        return int(self.ys.size)

    @property
    def bright(self) -> int:
        return int(np.count_nonzero(self.residual > 0))

    @property
    def dark(self) -> int:
        return int(np.count_nonzero(self.residual < 0))

    @property
    def heights(self) -> np.ndarray:
        """|r| / sigma of each flagged pixel."""
        return np.abs(self.residual) / self.sigma

    @property
    def expected(self) -> float:
        """The flags honest noise alone would give among the pixels tested: 4.3e-6 of each."""
        return self.tested * chance_rate(self.k)


def find_strays(
    luma: np.ndarray,
    invalid: np.ndarray,
    picture_sigma: float | None,
    local: LocalNoise | None = None,
    step: float | None = None,
    white: float = 1.0,
    k: float = K,
    cell: float | None = None,
) -> StrayPixels:
    """Flags the pixels of `luma` whose |residual| passes k x 0.9715 sigma, as the module text says.

    `invalid` marks pixels that hold no value; `picture_sigma` is the noise level of the whole
    picture (None when none could be read, then 0); `local` the local noise map; `step` the
    spacing of the stored values, half of which is the least sigma, or None, when a millionth of
    `white` is; `cell` the grid the residuals lie on (the stored step, when the values sit on it)
    or None, which only changes the chance numbers.
    """
    height, width = luma.shape
    floor = 0.5 * step if step is not None else 1e-6 * white
    whole = max(picture_sigma or 0.0, floor)
    interior = max(height - 2, 0) * max(width - 2, 0)
    border = height * width - interior
    empty = np.empty(0, dtype=np.int64)
    if interior == 0:
        return StrayPixels(
            height, width, k, empty, empty, np.empty(0), np.empty(0), 0, border, 0, 0, floor,
            picture_sigma, 0.0, 0, 0,
        )  # fmt: skip
    r = residuals(luma)
    near_invalid = np.zeros((height - 2, width - 2), dtype=bool)
    if invalid.any():
        for dy in range(3):
            for dx in range(3):
                near_invalid |= invalid[dy : dy + height - 2, dx : dx + width - 2]
    ok = ~near_invalid
    tested = int(np.count_nonzero(ok))
    if local is None:
        sigma: np.ndarray | float = whole
        shape = (1, 1)
        iy = np.zeros(height - 2, dtype=np.int64)
        ix = np.zeros(width - 2, dtype=np.int64)
        window_sigma = np.zeros(shape)
        reading = np.array([[picture_sigma or 0.0]])
        scatter = np.zeros(shape)
        kept_windows = np.zeros(shape, dtype=bool)
    else:
        shape = local.sigma.shape
        iy = _window_of(local.rows, height)[1:-1]
        ix = _window_of(local.columns, width)[1:-1]
        window_sigma = np.nan_to_num(local.sigma, nan=0.0)
        sigma = np.maximum(whole, window_sigma[iy[:, None], ix[None, :]])
        # The sigma that honest noise has in a window: its reading, or the picture's if unread.
        reading = np.where(local.read, window_sigma, picture_sigma or 0.0)
        scatter = np.where(local.read, SCATTER / np.sqrt(np.maximum(local.used, 1)), 0.0)
        kept_windows = local.kept
    flagged = ok & (np.abs(r) > k * RESIDUAL_SPREAD * sigma)
    ys, xs = np.nonzero(flagged)
    used = np.broadcast_to(sigma, r.shape)[ys, xs]

    counts = _per_window(ok, iy, ix, shape)
    expected_at_bar = float((counts * _window_chance(reading, scatter, whole, k, cell)).sum())
    bell_tested = bell_beyond = 0
    if local is not None:
        judged_windows = kept_windows & (reading > 0)
        count_kept = np.where(judged_windows, counts, 0)
        bell_tested = int(count_kept.sum())
        edge = BELL_K * RESIDUAL_SPREAD * reading
        judged = judged_windows[iy[:, None], ix[None, :]] & ok
        bell_beyond = int(np.count_nonzero(judged & (np.abs(r) > edge[iy[:, None], ix[None, :]])))

    mark = np.zeros((height, width), dtype=bool)
    mark[ys + 1, xs + 1] = True
    neighbours = np.zeros((height, width), dtype=np.int64)
    for dy in range(3):
        for dx in range(3):
            if dy != 1 or dx != 1:
                neighbours[1:-1, 1:-1] += mark[dy : dy + height - 2, dx : dx + width - 2]
    touching = int(np.count_nonzero(mark & (neighbours > 0)))
    return StrayPixels(
        height, width, k, ys + 1, xs + 1, r[ys, xs], np.asarray(used, dtype=np.float64),
        tested, border, int(np.count_nonzero(near_invalid)), touching, floor, picture_sigma,
        expected_at_bar, bell_tested, bell_beyond,
    )  # fmt: skip


def analyze_strays(
    image: WorkingImage, noise_level: Result | None, local: LocalNoise | None
) -> StrayPixels:
    """The stray pixels of a working image, with the picture's noise level and local noise map."""
    level = None if noise_level is None else noise_level.value
    gridded = local is not None and local.step is not None
    return find_strays(
        image.luma, image.invalid, level, local, image.step, image.white, K,
        image.step if gridded else None,
    )  # fmt: skip


def _in_levels(image: WorkingImage) -> float | None:
    return None if (image.white_assumed and image.above_white) else 255 / image.white


def stray_reading(found: StrayPixels, image: WorkingImage) -> Result:
    """The reading `stray_pixels`: the share of pixels tested that are flagged.

    Its scatter is that of the count, whose standard deviation is the root of the larger of the
    count and the count honest noise alone would give, over the pixels tested. A count of 0 is a
    reading of 0 and passes: no stray was found, which is the finding.
    """
    tested, flagged = found.tested, found.flagged
    # The larger of the page's number and the one for the bar used (a grid of stored steps can
    # put the second above the first), so that a picture of honest noise is not called strayed.
    expected = max(found.expected, found.expected_at_bar)
    factor = _in_levels(image)
    details: dict[str, float | int | str | None] = {
        "pixels_tested": tested,
        "flagged": flagged,
        "bright": found.bright,
        "dark": found.dark,
        "expected_from_noise_alone": found.expected,
        "expected_at_the_bar_used": found.expected_at_bar,
        "chance_rate_per_pixel": chance_rate(found.k),
        "touching_another_flagged_pixel": found.touching,
        "k": found.k,
        "threshold_in_sigmas": found.k * RESIDUAL_SPREAD,
        "border_pixels_not_tested": found.left_out_border,
        "pixels_beside_invalid_not_tested": found.left_out_invalid,
        "picture_noise_level": found.picture_sigma,
        "sigma_floor": found.floor,
        "sigma_floor_in_8bit_levels": None if factor is None else found.floor * factor,
        "rule": (
            "a pixel is flagged when |y - median of its 3 x 3 window| exceeds "
            f"{found.k:g} x {RESIDUAL_SPREAD} x sigma, sigma the largest of the picture's noise "
            "level, the reading of its 32 x 32 window and half a stored step"
        ),
    }
    checks = [
        Check(
            "has_3x3_window",
            tested > 0,
            "a pixel is tested only with a full 3 x 3 window of valid values around it; "
            f"{tested} pixels were",
            tested,
        ),
        Check(
            "noise_level_read",
            found.picture_sigma is not None,
            "the picture's noise level sets the bar; without one only half a stored step does",
        ),
    ]
    if tested == 0:
        details["reason"] = "no pixel has a full 3 x 3 window of valid values"
        return Result(
            "stray_pixels", None, "fraction", None, tuple(checks), details, STRAY_BLIND_SPOTS
        )
    share = flagged / tested
    spread = math.sqrt(max(flagged, expected)) / tested
    beyond = expected + 3 * math.sqrt(expected)
    checks.append(
        Check(
            "more_than_noise_alone",
            flagged == 0 or flagged > beyond,
            "no pixel is flagged"
            if flagged == 0
            else f"{flagged} flagged, honest noise alone gives about {expected:.2g} "
            f"(and up to {beyond:.2g} by chance); "
            + (
                "more than that, so some are strays"
                if flagged > beyond
                else "that many may all be honest pixels"
            ),
            flagged,
        )
    )
    checks.append(
        Check(
            "share_under_breakdown",
            share <= MAX_SHARE,
            f"{share:.2%} flagged; above {MAX_SHARE:.0%} the noise level rises with the strays "
            "and the method breaks down",
            share,
        )
    )
    checks.append(_bell_check(found, share))
    return Result(
        "stray_pixels", share, "fraction", spread, tuple(checks), details, STRAY_BLIND_SPOTS
    )


def _bell_check(found: StrayPixels, stray_share: float) -> Check:
    """Whether the residuals beyond BELL_K spreads are as many as the formula says honest noise
    gives, among the pixels of the windows the local noise map kept.

    The share is that of |r| above BELL_K x 0.9715 times the window's own reading, which is
    5.4% at BELL_K = 2, which a grid of stored steps and the readings' scatter move by a few
    percent, well inside the slack. The strays
    add to it at most as many as there are flagged, and the formula's own slack and the chance
    scatter of the share are allowed on both sides. A share too high says the residuals have
    heavier tails than a Gaussian or the window readings are low; too low, that the noise is
    smoothed or clipped.
    """
    name = "residuals_follow_a_bell_curve"
    if found.bell_tested == 0:
        return Check(
            name,
            False,
            "no window of the local noise map was kept, so there is no honest noise to set "
            "the residuals against",
        )
    n = found.bell_tested
    wanted = chance_rate(BELL_K)
    seen = found.bell_beyond / n
    chance = 3 * math.sqrt(wanted * (1 - wanted) / n)
    low, high = wanted * (1 - BELL_SLACK) - chance, wanted * (1 + BELL_SLACK) + chance + stray_share
    return Check(
        name,
        low <= seen <= high,
        f"{seen:.2%} of the {n} pixels in kept windows lie beyond {BELL_K:g} spreads; "
        f"{wanted:.2%} is what Gaussian noise gives, allowed from {low:.2%} to {high:.2%}",
        seen / wanted,
    )


def stray_block(found: StrayPixels, image: WorkingImage) -> dict[str, Any]:
    """The `stray_pixels` entry of the report: the strongest flagged pixels, `MAX_LISTED` at most.

    Each has its place (x, y), the residual in file units and, when levels mean something, in
    8-bit levels, the sigma used there and its height, |r| over that sigma. The full count of
    flagged pixels is beside the list.
    """
    factor = _in_levels(image)
    order = np.lexsort((found.xs, found.ys, -found.heights))[:MAX_LISTED]
    return {
        "k": found.k,
        "residual_spread": RESIDUAL_SPREAD,
        "threshold_in_sigmas": found.k * RESIDUAL_SPREAD,
        "unit": "file units",
        "in_8bit_factor": factor,
        "pixels_tested": found.tested,
        "flagged": found.flagged,
        "bright": found.bright,
        "dark": found.dark,
        "listed": int(order.size),
        "list_cap": MAX_LISTED,
        "pixels": [
            {
                "x": int(found.xs[i]),
                "y": int(found.ys[i]),
                "side": "bright" if found.residual[i] > 0 else "dark",
                "residual": float(found.residual[i]),
                "residual_in_8bit_levels": None
                if factor is None
                else float(found.residual[i] * factor),
                "sigma_used": float(found.sigma[i]),
                "height_in_sigmas": float(found.heights[i]),
            }
            for i in order
        ],
        "note": "the picture is never changed; a stray pixel here is a pixel that does not fit "
        "among its neighbours, which a star, a glint or a corner of the scene does too",
    }
