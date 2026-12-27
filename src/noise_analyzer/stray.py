"""Stray pixels of one picture: pixels that do not fit among their eight neighbours, alone.

The math is in section 5 of docs/math-walkthrough.html. The functions take arrays, no files.
The picture is never changed and no cleaned copy is made: the pixels are counted and listed.

The residual of a pixel is r = y - m, m the median of the 3 x 3 window around it, the pixel
included. In a flat area with Gaussian noise of standard deviation s the residual has a spread of
0.9715 s, and a pixel passes the page's test when |r| > k x 0.9715 sigma, with k = 5. The
residual is not a Gaussian: passing on the high side needs the pixel to lie above the median of
the nine, which is the fifth smallest of the other eight, m8, with mean 0.1525 s and variance
0.187 s^2 and independent of the pixel. Treating m8 as Gaussian, r = y - m8 has mean -0.1525 s and
spread sqrt(1.187) s = 1.0896 s, and honest noise passes the test with probability

    2 (1 - Phi((0.9715 k + 0.1525) / 1.0896)),   4.3e-6 at k = 5,

where the factor 2 is the mirror case. The page's simulation of 40 million windows gave 4.2e-6.
Honest noise passing the test is the chance number; a flag needs more, as follows.

The sigma of a pixel is the largest of three numbers: the noise level of the whole picture, the
noise reading of the 32 x 32 window of the local noise map the pixel lies in (a window marked as
scene detail too, so a busy window raises its own bar), and half a stored step of the picture,
below which a noise-free picture would have every rounding step flagged. With one number for the
picture, noise that is twice as strong in one half would have every honest pixel of that half
flagged.

The page's test alone passes mortar, grass and text of a detailed scene (on one render 23,543 of
25,021 pixels that pass are scene), because a corner or a line has neighbours that agree with it.
A stray pixel has to be isolated as well. Take v, the pixel on its own side (the sign of r taken
out, so that a dark pixel is turned round), its eight neighbours put in order on that side, t the
most extreme, s the second and m the median of the window. A pixel that passes the page's test is
stray when

    single:  v - t > 3 sigma  and  v - s > 2 (s - m)
    pair:    v - s > 3 sigma  and  v - s > 2 (s - m), and its most extreme neighbour passes
             the page's test and the same pair condition, on the same side.

The second condition keeps a pixel off a slope or a step: there the second neighbour is already
part of the way up, so s - m is large against v - s. A pair is two touching strays, each the
other's most extreme neighbour; without the pair part a stuck pair is missed and 1% planted
impulses are found at 96.2%, under the plan's 97%. Pixels that pass the page's test and are
neither single nor in a pair are not counted, marked or listed: their number is in the details
and in a check, which fails when they outnumber the strays and chance.

With white noise the page's test passes 4.19 per million pixels (4.2 on the page), and the new
rule 2.79 per million, a share of 0.665 (ISOLATED_SHARE). That is the integral over v of
2 phi(v) P(A and the isolation | v), with P found from 400,000 draws of the eight neighbours at
each of 601 values of v from 3 to 9, the pair part being at chance squared, about 1e-11, and
left out. A grid of stored steps and a window's own sigma move the number as they move the
page's, so the share multiplies the page's chance at the bar used.

Where a stray cannot show. A stray pixel on its own side stands above the window's median m by
at least h = max(k 0.9715 sigma, (t - m) + 3 sigma, 3 (s - m)): the page's test, the gap to the
nearest neighbour t and the lean towards the second one s, which is v - s > 2 (s - m). Put the
stray in place of the pixel and m is the fifth smallest of its eight neighbours on the bright
side (the pixel is above all of them, so it is the top of the nine and the median is the fifth
of the others) and the fourth on the dark side. Beside a stray a second one is found as its
pair, whose gap is to the second neighbour: where the most extreme neighbour is itself near on
that side, s takes the place of t in the gap term, h = max(k 0.9715 sigma, (s - m) + 3 sigma,
3 (s - m)), and the pixel is counted blind only if that h is over the height asked too.
Every pixel is taken as it is, y, with the side of a wrong value: BLIND_LEVELS levels of 255
(scaled with the file's full scale; no share when that is unknown) added to it, or taken from
it, would stand y + BLIND_LEVELS - m over the median of its window (m as above, the raised pixel
being in it), and it is hidden when that is under h. The pixel's own noise is in y - m, so no
bell curve and no assumption about the noise of a real wrong pixel is needed, and the share
moves smoothly with the noise. h is worked out with the noise the tool read and is not changed.
The share of such (pixel, side) pairs is the blind share, and the check strays_would_show
fails above BLIND_MAX. A pixel
within BLIND_LEVELS of a limit of the range cannot be that many too bright (or too dark), so
that side of it is left out of the count and the details say how many were. On a difference
with no isolation asked h is the page's bar alone, and it has no limits of its own. With more
than BLIND_SAMPLE pixels tested it is read on evenly spread rows, no seed, enough for about that
many pixels; the details say how many it rests on.

Which pixels are tested: those with a full 3 x 3 window of valid values. The first and last row
and column have no such window and are not tested; a pixel with an invalid pixel (not a number,
transparent) in its window is not tested either, as the invalid pixel's stored 0 is no value.
Pinned and piled-up pixels are tested and used: a stuck white pixel in a mid grey area is the
very thing looked for, and a window of pinned values has no residual to flag.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage, from_array
from noise_analyzer.localmap import LocalNoise, analyze_local
from noise_analyzer.measure import SCATTER, compute_bands, noise_level
from noise_analyzer.result import Check, Result

# The spread of the residual in units of sigma, in a flat area with Gaussian noise.
RESIDUAL_SPREAD = 0.9715
# The mean and the spread of m8, the median of nine without the pixel itself, in units of sigma.
OTHER_MEAN, OTHER_SPREAD = 0.1525, math.sqrt(1 + 0.187)
# A pixel is flagged when its residual is more than this many residual spreads.
K = 5.0
# Above this share of pixels flagged the method breaks down: the page puts it at 8%.
MAX_SHARE = 0.08
# How far, in sigmas, a stray pixel stands above its nearest neighbour on its side (the second
# nearest for a pair), and how many times its distance from the second nearest neighbour must
# exceed the distance of that neighbour from the window's median.
GAP = 3.0
LEAN = 2.0
# The share of the pixels that pass the page's test in honest noise that are isolated as well,
# measured at k = 5 (the module text).
ISOLATED_SHARE = 0.665
# A stray of this many levels of 255 that would be missed marks a pixel and side as blind, and the
# check strays_would_show fails when more than this share of them are.
BLIND_LEVELS = 40.0
BLIND_MAX = 0.05
# With more pixels tested than this the blind share rests on evenly spread rows, enough of them
# for about this many pixels, no seed: the share is a mean over pixels and a 4K picture's would
# take over a second.
BLIND_SAMPLE = 1_000_000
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
# A sorting network of 19 steps for eight values (Knuth), used for the eight neighbours.
_SORT8 = (
    (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3),
    (4, 5), (6, 7), (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6),
)  # fmt: skip
_NORMAL = NormalDist()
# The eight neighbours as offsets into a 3 x 3 window.
_AROUND = tuple((dy, dx) for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1))

STRAY_BLIND_SPOTS = (
    "a star, a glint or a lone dot of the scene stands alone like a stuck pixel: one picture "
    "cannot tell them apart, so the count is an upper bound on stuck pixels; corners, one pixel "
    "lines and small text mostly have a neighbour that agrees and are not counted, but only the "
    "isolation test says so, and the number of pixels it dropped is in the details",
    "a blob of two pixels is counted when both stand out and lean the same way, but isolation "
    "loses three or more touching pixels, which agree with each other, and a stray pixel beside "
    "an edge or beside any neighbour within 3 sigma of it; impulses smeared by resizing or "
    "demosaicing are lost the same way",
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
    "in fine texture a stray pixel cannot be told from the scene: where a pixel, with its own "
    f"noise, would still stand less than the rule asks over its window's median after "
    f"{BLIND_LEVELS:g} levels (of 255) are added to it or taken from it, a stray of that many "
    "levels is missed, and a picture with none flagged there is not clear of them; the share of "
    "such (pixel, side) pairs is in the details and the check "
    f"strays_would_show fails above {BLIND_MAX:.0%}, which says where a stray cannot show and "
    "not that there is one; how high a pixel has to stand is worked out with the noise the "
    "tool read, which fine texture raises, but it is held against levels and not against that "
    "noise; a pixel within that many levels of a limit cannot be that much too bright or too "
    "dark, and that side is not counted; with 40 strays in a picture the share found is "
    "within 3 points of the share stated on average, which is as near as 40 draws allow",
    "a picture on a coarse grid of stored steps has a residual on the same grid, and the chance "
    "number is the one for a smooth density",
    "the check strays_outnumber_other_marks compares counts only: a scene with corners, thin "
    "lines, text or blobs of three or more pixels and a few real strays among them shows the "
    "check and the strays together, and the strays are not told apart from the rest",
    "the expected number of strays uses the share 0.665 of the pixels past the page's test that "
    "are isolated, measured for smooth noise; on coarse stored steps the share is lower (0.41 "
    "was seen), so the number expected is too high and real strays can be called honest there",
    "a flat 8-bit picture with a few spikes reads its stored step from the spikes and finds "
    "none, so its floor is a millionth of full scale and the bar rests on the noise level alone",
    "three pixels in a row with rising values can all be flagged as a chain, since the partner "
    "of a pixel need not name the pixel as its own most extreme neighbour",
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


def _sorted_around(planes: list[np.ndarray]) -> list[np.ndarray]:
    """Eight equal-shaped arrays put in order, element by element, the least first."""
    p = list(planes)
    for i, j in _SORT8:
        low = np.minimum(p[i], p[j])
        p[j] = np.maximum(p[i], p[j])
        p[i] = low
    return p


def blind_rows(ok: np.ndarray) -> np.ndarray | None:
    """The rows (of `ok`) the blind share rests on: None for all of them when no more than
    BLIND_SAMPLE pixels are tested, else evenly spread rows, at the middle of equal bands, enough
    for about BLIND_SAMPLE tested pixels."""
    rows = ok.shape[0]
    tested = int(np.count_nonzero(ok))
    if tested <= BLIND_SAMPLE or rows == 0:
        return None
    wanted = max(1, math.ceil(BLIND_SAMPLE / (tested / rows)))
    return ((np.arange(wanted) + 0.5) * rows / wanted).astype(np.int64)


def _partner_is_near(
    luma: np.ndarray,
    wide: np.ndarray,
    ok: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    side: float,
) -> np.ndarray:
    """For the pixels at (`ys`, `xs`) (places in `ok`), whether their most extreme neighbour on
    `side` (1 bright, -1 dark) is itself near on that side: it passes the page's test and
    stands more than GAP sigma above its own second neighbour, leaning as the rule asks (the
    `near` of `_isolated`, worked out from the picture as it is). A neighbour outside the pixels
    tested is not near."""
    height, width = ok.shape
    offsets = np.array(_AROUND)
    around = np.stack([luma[ys + dy, xs + dx] for dy, dx in _AROUND], axis=1) * side
    top = offsets[np.argmax(around, axis=1)]
    py, px = ys + top[:, 0] - 1, xs + top[:, 1] - 1
    inside = (py >= 0) & (py < height) & (px >= 0) & (px < width)
    py, px = np.where(inside, py, 0), np.where(inside, px, 0)
    grid = np.arange(3)
    window = (
        (
            luma[
                (py[:, None, None] + grid[None, :, None]), (px[:, None, None] + grid[None, None, :])
            ]
            * side
        )
        .reshape(-1, 9)
        .astype(np.float64)
    )
    v = window[:, 4]
    ring = np.sort(np.delete(window, 4, axis=1), axis=1)
    sigma = wide[py, px]
    residual = v - np.median(window, axis=1)
    gap = v - ring[:, 6]
    near = (residual > K * RESIDUAL_SPREAD * sigma) & (gap > GAP * sigma)
    return inside & ok[py, px] & near & (gap > LEAN * (residual - gap))


def blind_sides(
    luma: np.ndarray,
    ok: np.ndarray,
    sigma: np.ndarray | float,
    k: float = K,
    rows: np.ndarray | None = None,
    counted: np.ndarray | None = None,
    *,
    reach: float,
    limits: tuple[float, float] | None = None,
    isolate: bool = True,
    also_hidden: Callable[[np.ndarray, float, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[int, int]:
    """How many (pixel, side) pairs among the pixels tested would stay unflagged if `reach` were
    added to the pixel as it is (bright side) or taken from it (dark side), as the module text
    says, and how many pairs were left out.

    `reach` is the change asked about, in the units of `luma`: the changed pixel stands
    `luma + reach - m` over the window's median, and the pair is blind when h is over that.
    `ok` marks the pixels with a
    full window of valid values (two rows and columns fewer than `luma`, as `residuals` gives)
    and `sigma` the sigma at each (or one for all). On the bright side the eight neighbours
    sorted up are n1 .. n8 and m = n5, s = n7, t = n8; on the dark side m = n4, s = n2, t = n1,
    with the distances taken the other way. Where the most extreme neighbour is itself near on
    that side, the pixel can be one of a pair, whose gap is to s and not to t: v - s > GAP
    sigma, so h = max(k 0.9715 sigma, (s - m) + GAP sigma, (1 + LEAN) (s - m)); the pair stray
    is blind only if that h is over the height too. With `isolate` False h is the page's bar
    alone. `rows` are the rows of `ok` to look at (all when None), as `blind_rows` gives them,
    and `counted` the pixels to count (those of `ok` when None); a pixel not in `ok` is no one's
    partner. `limits` are the least and greatest value of the range: a side of a pixel that a
    stray of `reach` would carry past one is left out of the count, and the second number
    returned is how many sides were. `also_hidden(rows, side, need, bar)` marks further pixels of
    those rows that count as blind on that side whatever their neighbours are: `need` is how far
    the changed pixel stands over its window's median there and `bar` the page's bar.
    """
    height, width = luma.shape
    if height < 3 or width < 3:
        return 0, 0
    wide = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (height - 2, width - 2))
    page = k * RESIDUAL_SPREAD
    total = left_out = 0
    counting = ok if counted is None else counted
    chosen = np.arange(height - 2) if rows is None else rows
    for start in range(0, chosen.size, _CHUNK_ROWS):
        here = chosen[start : start + _CHUNK_ROWS]
        n = [luma[here + dy, dx : dx + width - 2].astype(np.float64) for dy, dx in _AROUND]
        n = _sorted_around(n)
        centre = luma[here + 1, 1 : width - 1].astype(np.float64)
        sig = wide[here]
        valid = counting[here]
        if isolate:
            bright = np.maximum.reduce(
                [page * sig, n[7] - n[4] + GAP * sig, (1 + LEAN) * (n[6] - n[4])]
            )
            dark = np.maximum.reduce(
                [page * sig, n[3] - n[0] + GAP * sig, (1 + LEAN) * (n[3] - n[1])]
            )
        else:
            bright = dark = page * sig
        # A stray of `reach` on the pixel as it is stands `need` over the window's median.
        for single, side, near, far, past, need in (
            (
                valid & (bright >= centre + reach - n[4]),
                1.0,
                n[4],
                n[6],
                None if limits is None else centre + reach > limits[1],
                centre + reach - n[4],
            ),
            (
                valid & (dark >= n[3] - centre + reach),
                -1.0,
                n[3],
                n[1],
                None if limits is None else centre - reach < limits[0],
                n[3] - centre + reach,
            ),
        ):
            if past is not None:
                left_out += int(np.count_nonzero(valid & past))
                single = single & ~past
            if also_hidden is not None:
                more = valid & also_hidden(here, side, need, page * sig)
                if past is not None:
                    more &= ~past
                total += int(np.count_nonzero(more))
                single = single & ~more
            rr, cc = np.nonzero(single)
            if rr.size == 0:
                continue
            if not isolate:
                total += int(rr.size)
                continue
            partner = _partner_is_near(luma, wide, ok, here[rr], cc, side)
            lean = np.abs(far[rr, cc] - near[rr, cc])
            sg = sig[rr, cc]
            pair_h = np.maximum.reduce([page * sg, lean + GAP * sg, (1 + LEAN) * lean])
            total += int(np.count_nonzero(~partner | (pair_h >= need[rr, cc])))
    return total, left_out


def chance_rate(k: float = K) -> float:
    """The share of honest pixels with |r| > k x 0.9715 sigma, the formula of the module text."""
    return 2 * (1 - _NORMAL.cdf((RESIDUAL_SPREAD * k + OTHER_MEAN) / OTHER_SPREAD))


def _isolated(
    luma: np.ndarray, r: np.ndarray, ys: np.ndarray, xs: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """For the pixels that pass the page's test, which of them are single or one of a pair.

    `ys` and `xs` are their places in `r` (the place in `luma` is one row and column more) and
    `sigma` the sigma at each. Each pixel is put on its own side, so that a dark one is turned
    round, and its eight neighbours are put in order on that side: t is the most extreme, s the
    second. The gaps are v - t and v - s, and s - m, with m the window's median, is |r| - (v - s).
    A pixel is single when v - t > GAP sigma, and near (single, or what a pair needs of one) when
    v - s > GAP sigma; both need v - s > LEAN (s - m). A near pixel that is not single is one of
    a pair when its most extreme neighbour is near too, on the same side. A neighbour that was
    not tested, or lies in the first or last row or column, is not near.
    """
    height, width = r.shape
    side = np.where(r[ys, xs] > 0, 1.0, -1.0)
    around = np.stack([luma[ys + dy, xs + dx] for dy, dx in _AROUND], axis=1).astype(np.float64)
    around *= side[:, None]
    v = luma[ys + 1, xs + 1].astype(np.float64) * side
    ordered = np.sort(around, axis=1)
    gap_t, gap_s = v - ordered[:, -1], v - ordered[:, -2]
    bar = GAP * sigma
    leans = gap_s > LEAN * (np.abs(r[ys, xs]) - gap_s)
    near = leans & (gap_s > bar)
    single = near & (gap_t > bar)
    near_map = np.zeros(r.shape, dtype=bool)
    near_map[ys[near], xs[near]] = True
    top = np.argmax(around, axis=1)
    ny = ys + np.array([dy - 1 for dy, _ in _AROUND])[top]
    nx = xs + np.array([dx - 1 for _, dx in _AROUND])[top]
    inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
    ny, nx = np.where(inside, ny, 0), np.where(inside, nx, 0)
    partner = inside & near_map[ny, nx] & (np.sign(r[ny, nx]) == side)
    return single | (near & partner)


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
class SigmaMap:
    """The sigma the search used at every pixel with a full window: one value for each window of the
    local noise map (`grid`), and for each row and column of the residuals the window it is in."""

    grid: np.ndarray
    rows: np.ndarray
    columns: np.ndarray

    def full(self) -> np.ndarray:
        return self.grid[self.rows[:, None], self.columns[None, :]]


@dataclass(frozen=True)
class StrayPixels:
    """The pixels flagged in one picture, with what the reading and its checks need.

    `ys` and `xs` are the flagged pixels' places in the picture, `residual` their r in file units
    (positive: brighter than its neighbours) and `sigma` the sigma used at each. `tested` is the
    number of pixels with a full window of valid values. `page_only` is how many more pass the
    page's test without being isolated: they are not flagged and have no place here. `isolated`
    says whether the isolation test was made. `expected_at_bar` is what honest noise gives of the
    flagged ones when each window's reading is its true sigma, with the reading's own scatter, and
    the bar is the one used (which the picture's noise level and half a step can raise, and a
    grid of stored steps lowers or raises); `page_expected_at_bar` is the same for the page's test
    alone. `bell_tested` is the number of pixels in windows the local noise map kept and
    `bell_beyond` how many of them lie beyond BELL_K spreads of their window's reading.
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
    page_only: int = 0
    isolated: bool = True
    page_expected_at_bar: float = 0.0
    blind: int | None = None
    blind_pixels: int | None = None
    blind_left_out: int = 0
    blind_reason: str | None = None
    sigma_map: SigmaMap | None = None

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
    def isolated_share(self) -> float:
        """The share of honest pixels past the page's test that the isolation test keeps."""
        return ISOLATED_SHARE if self.isolated else 1.0

    @property
    def blind_share(self) -> float | None:
        """The share of (pixel, side) pairs where a stray of BLIND_LEVELS levels would be missed,
        among those it can be placed on (a side within that many levels of a limit is left out),
        or None when it was not worked out (the full scale is unknown, or nothing tested)."""
        if self.blind is None or self.tested == 0:
            return None
        looked = self.tested if self.blind_pixels is None else self.blind_pixels
        sides = 2 * looked - self.blind_left_out
        return self.blind / sides if sides > 0 else None

    @property
    def page_flagged(self) -> int:
        """The pixels that pass the page's test: those flagged and those only passing it."""
        return self.flagged + self.page_only

    @property
    def expected_page(self) -> float:
        """What honest noise alone would give past the page's test among the pixels tested."""
        return self.tested * chance_rate(self.k)

    @property
    def expected(self) -> float:
        """The flags honest noise alone would give among the pixels tested: 2.83e-6 of each."""
        return self.expected_page * self.isolated_share


def find_strays(
    luma: np.ndarray,
    invalid: np.ndarray,
    picture_sigma: float | None,
    local: LocalNoise | None = None,
    step: float | None = None,
    white: float = 1.0,
    k: float = K,
    cell: float | None = None,
    isolate: bool = True,
    scale_known: bool = True,
    limits: bool = True,
) -> StrayPixels:
    """Flags the pixels of `luma` that pass the page's test and are isolated, as the module says.

    The page's test is |residual| > k x 0.9715 sigma. With `isolate` False every pixel that
    passes it is flagged, as on a difference picture, where the scene is mostly gone.

    `invalid` marks pixels that hold no value; `picture_sigma` is the noise level of the whole
    picture (None when none could be read, then 0); `local` the local noise map; `step` the
    spacing of the stored values, half of which is the least sigma, or None, when a millionth of
    `white` is; `cell` the grid the residuals lie on (the stored step, when the values sit on it)
    or None, which only changes the chance numbers. `scale_known` says that `white` is the full
    scale of the file, so that BLIND_LEVELS of 255 mean something; `limits` that the range
    0 to `white` holds the values (a difference has none of its own).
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
            picture_sigma, 0.0, 0, 0, 0, isolate, 0.0,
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
    page = ok & (np.abs(r) > k * RESIDUAL_SPREAD * sigma)
    ys, xs = np.nonzero(page)
    used = np.broadcast_to(sigma, r.shape)[ys, xs]
    page_only = 0
    if isolate:
        kept = _isolated(luma, r, ys, xs, used)
        page_only = int(kept.size - np.count_nonzero(kept))
        ys, xs, used = ys[kept], xs[kept], used[kept]

    counts = _per_window(ok, iy, ix, shape)
    page_expected = float((counts * _window_chance(reading, scatter, whole, k, cell)).sum())
    expected_at_bar = page_expected * (ISOLATED_SHARE if isolate else 1.0)
    bell_tested = bell_beyond = 0
    if local is not None:
        judged_windows = kept_windows & (reading > 0)
        count_kept = np.where(judged_windows, counts, 0)
        bell_tested = int(count_kept.sum())
        edge = BELL_K * RESIDUAL_SPREAD * reading
        judged = judged_windows[iy[:, None], ix[None, :]] & ok
        bell_beyond = int(np.count_nonzero(judged & (np.abs(r) > edge[iy[:, None], ix[None, :]])))

    blind = blind_pixels = None
    blind_left_out = 0
    blind_reason = None
    if not scale_known:
        blind_reason = (
            f"the full scale of the file is unknown, so {BLIND_LEVELS:g} levels of 255 mean "
            "nothing here"
        )
    else:
        chosen = blind_rows(ok)
        blind, blind_left_out = blind_sides(
            luma,
            ok,
            sigma,
            k,
            chosen,
            reach=BLIND_LEVELS * white / 255,
            limits=(0.0, white) if limits else None,
            isolate=isolate,
        )
        blind_pixels = tested if chosen is None else int(np.count_nonzero(ok[chosen]))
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
        expected_at_bar, bell_tested, bell_beyond, page_only, isolate, page_expected, blind,
        blind_pixels, blind_left_out, blind_reason,
        SigmaMap(np.atleast_2d(np.maximum(whole, window_sigma)), iy, ix),
    )  # fmt: skip


def analyze_strays(
    image: WorkingImage,
    noise_level: Result | None,
    local: LocalNoise | None,
    isolate: bool = True,
    limits: bool = True,
    scale_known: bool | None = None,
) -> StrayPixels:
    """The stray pixels of a working image, with the picture's noise level and local noise map.

    `scale_known` says whether the full scale of the file is known (from the image when None).
    """
    level = None if noise_level is None else noise_level.value
    gridded = local is not None and local.step is not None
    return find_strays(
        image.luma, image.invalid, level, local, image.step, image.white, K,
        image.step if gridded else None, isolate,
        _in_levels(image) is not None if scale_known is None else scale_known, limits,
    )  # fmt: skip


def added_strays(
    difference: np.ndarray,
    usable: np.ndarray,
    step: float | None = None,
    scale_known: bool = True,
) -> StrayPixels:
    """The page's test, with no isolation, on the aligned difference y - g x_s - b.

    The scene is mostly gone from the difference, so no company check is asked of a pixel that
    stands out of it (detail that the test picture lost is still in it: see `fine_detail_check`).
    `usable` marks the pixels that hold a difference. The difference is held in a working
    image (moved up by one half so that it lies between 0 and 1 where it is small) and goes
    through the readings of a picture: the noise level of the whole difference, the local noise
    map and the bar of each window, so sigma comes from the difference in the same way.
    `step` is the stored step of the difference on the scale of full scale 1: that of the
    pictures, which a float difference does not show (None when neither picture has one).
    `scale_known` is False when the pictures' full scale is unknown, and the blind share then has
    no value.
    """
    image = from_array(
        np.where(usable, difference + 0.5, np.nan),
        transfer="linear",
        white=1.0,
        source="difference",
    )
    image = replace(image, step=step)
    level = noise_level(compute_bands(image), image)
    return analyze_strays(
        image, level, analyze_local(image), isolate=False, limits=False, scale_known=scale_known
    )


def _in_levels(image: WorkingImage) -> float | None:
    return None if (image.white_assumed and image.above_white) else 255 / image.white


def _outnumbered(found: StrayPixels) -> Check:
    """Whether the pixels that pass only the page's test are more than strays and chance.

    They fail it when they outnumber the flagged pixels and exceed the number honest noise gives
    past the page's test by three of its roots. Then marks that are not isolated are the main
    thing the page's test finds: corners, thin lines, text, or strays in blobs of three or more
    pixels, and the pixels flagged may be some of the same.
    """
    chance = max(found.expected_page, found.page_expected_at_bar)
    beyond = chance + 3 * math.sqrt(chance)
    only, flagged = found.page_only, found.flagged
    many = only > flagged and only > beyond
    return Check(
        "strays_outnumber_other_marks",
        not many,
        f"{only} pixels pass only the page's test and {flagged} are stray; it fails when they "
        f"outnumber the stray ones and are more than {beyond:.3g} (honest noise gives about "
        f"{chance:.2g} past the page's test, and three roots of that by chance), which says the "
        "scene holds corners, thin lines, text or blobs of three or more pixels, and the pixels "
        "flagged may be some of the same",
        only,
    )


def _count_checks(found: StrayPixels, expected: float) -> list[Check]:
    """The checks on the count: more than noise alone, strays outnumbering the rest, breakdown."""
    flagged, share = found.flagged, found.flagged / found.tested
    beyond = expected + 3 * math.sqrt(expected)
    checks = [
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
    ]
    if found.isolated:
        checks.append(_outnumbered(found))
    checks.append(
        Check(
            "share_under_breakdown",
            share <= MAX_SHARE,
            f"{share:.2%} flagged; above {MAX_SHARE:.0%} the noise level rises with the strays "
            "and the method breaks down",
            share,
        )
    )
    return checks


def _reading(
    name: str,
    found: StrayPixels,
    factor: float | None,
    first: tuple[Check, ...],
    rule: str,
    blind_spots: tuple[str, ...],
    more: dict[str, float | int | str | None] | None = None,
) -> Result:
    """The reading `name`: the share of pixels tested that are flagged, with its details.

    Its scatter is that of the count, whose standard deviation is the root of the larger of the
    count and the count honest noise alone would give, over the pixels tested. A count of 0 is a
    reading of 0 and passes: no stray was found, which is the finding.
    """
    tested, flagged = found.tested, found.flagged
    # The larger of the page's number and the one for the bar used (a grid of stored steps can
    # put the second above the first), so that a picture of honest noise is not called strayed.
    expected = max(found.expected, found.expected_at_bar)
    details: dict[str, float | int | str | None] = {
        "pixels_tested": tested,
        "flagged": flagged,
        "bright": found.bright,
        "dark": found.dark,
        "expected_from_noise_alone": found.expected,
        "expected_at_the_bar_used": found.expected_at_bar,
        "chance_rate_per_pixel": chance_rate(found.k) * found.isolated_share,
        "touching_another_flagged_pixel": found.touching,
        "k": found.k,
        "threshold_in_sigmas": found.k * RESIDUAL_SPREAD,
        "border_pixels_not_tested": found.left_out_border,
        "pixels_beside_invalid_not_tested": found.left_out_invalid,
        "picture_noise_level": found.picture_sigma,
        "sigma_floor": found.floor,
        "sigma_floor_in_8bit_levels": None if factor is None else found.floor * factor,
        "rule": rule,
        **(more or {}),
    }
    if found.blind_share is not None:
        details |= {
            "blind_share_at_40_levels": found.blind_share,
            "blind_stray_height_in_levels": BLIND_LEVELS,
            "blind_pixel_sides": found.blind,
            "blind_sides_near_a_limit_not_counted": found.blind_left_out,
            "blind_pixels_looked_at": found.blind_pixels,
            "blind_rows_sampled": found.blind_pixels != found.tested,
        }
    elif found.blind_reason is not None:
        details["blind_share_at_40_levels"] = None
        details["blind_share_reason"] = found.blind_reason
    if found.isolated:
        details |= {
            "pixels_passing_only_the_page_test": found.page_only,
            "expected_past_the_page_test_from_noise_alone": found.expected_page,
            "isolation_share_of_honest_pixels": ISOLATED_SHARE,
            "isolation_gap_in_sigmas": GAP,
            "isolation_lean": LEAN,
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
        return Result(name, None, "fraction", None, (*first, *checks), details, blind_spots)
    share = flagged / tested
    spread = math.sqrt(max(flagged, expected)) / tested
    checks += _count_checks(found, expected)
    return Result(name, share, "fraction", spread, (*first, *checks), details, blind_spots)


_RULE = (
    "a pixel is flagged when |y - median of its 3 x 3 window| exceeds {k:g} x {spread} x sigma, "
    "sigma the largest of the picture's noise level, the reading of its 32 x 32 window and half "
    "a stored step, and it is single (more than 3 sigma above its nearest neighbour on its own "
    "side) or one of a pair, both also more than twice as far from its second nearest neighbour "
    "as that neighbour is from the window's median"
)


def stray_reading(found: StrayPixels, image: WorkingImage) -> Result:
    """The reading `stray_pixels`: the share of pixels tested that are flagged and isolated."""
    result = _reading(
        "stray_pixels",
        found,
        _in_levels(image),
        (),
        _RULE.format(k=found.k, spread=RESIDUAL_SPREAD),
        STRAY_BLIND_SPOTS,
    )
    if found.tested == 0:
        return result
    extra = [_bell_check(found, found.flagged / found.tested)]
    if found.blind_share is not None:
        extra.append(_blind_check(found))
    return replace(result, checks=(*result.checks, *extra))


ADDED_BLIND_SPOTS = (
    "a shift the alignment did not take out, a part of the picture that moved or an object that "
    "was redrawn leaves edges in the difference, and a pixel on such an edge stands out of its "
    "neighbours as an added stray does",
    "noise in the reference is in the difference: a spike of the reference shows as a hole in "
    "the test picture, or, when the pictures are shifted by a fraction of a pixel, as a cluster "
    "of rings round the place and not one hole, and a noisy reference raises the bar of the "
    "whole difference and hides weak strays",
    "clipping hides spikes: a pixel at a limit holds the limit and not the scene, so a stray "
    "that clips, or lies where the picture is already black or white, shows less than it is or "
    "not at all in the difference",
    "no isolation is asked here, since the scene is mostly gone, but detail that the test "
    "picture lost (a blur, sharpening or denoising) is in the difference and is flagged as "
    "added; the check fine_detail_kept looks for such a loss in the detail curve and sees only "
    "a large one. A blob of five or more pixels that differs from the reference agrees with "
    "itself and is not flagged, and two touching pixels are both counted",
    "the gain and offset of the fit are those of the whole picture, so a region that differs in "
    "brightness over a large area shows only at its edges",
    "the first and last row and column of the part both pictures share, the margin of the "
    "resampling kernel and the pixels beside a pixel with no value are not tested",
)


# A ring of the detail curve has lost detail when T over the gain is off from 1 by more than this
# and by more than FINE_SCATTERS of its scatters.
FINE_OFF = 0.1
FINE_SCATTERS = 3.0


def fine_detail_check(curve: list[dict[str, Any]] | None, then_read: str | None = None) -> Check:
    """Whether the test picture kept the detail of the reference, from the detail curve.

    It fails when a ring that was read has T over the gain off from 1 by more than FINE_OFF and
    by more than FINE_SCATTERS of the ring's scatter: a blur, sharpening or denoising leaves
    what it took out, or put in, in the difference, where the page's test reads it as added
    pixels. With no ring read the check cannot be made and fails, and says so. `then_read` names
    the reading to turn to, which the note of a failure ends with.
    """
    name = "fine_detail_kept"
    rows = [r for r in curve or [] if r.get("transfer_over_gain") is not None]
    turn = "" if then_read is None else f"; read {then_read} for the strays the test picture has"
    if not rows:
        return Check(
            name,
            False,
            "no ring of the detail curve could be read, so a loss or a gain of detail in the test "
            "picture, which the difference holds as added pixels, could not be checked" + turn,
        )
    off = []
    for r in rows:
        distance = abs(float(r["transfer_over_gain"]) - 1)
        if distance > FINE_OFF and distance > FINE_SCATTERS * float(r.get("spread") or 0.0):
            off.append((distance, float(r["f"])))
    worst = max((d for d, _ in off), default=None)
    return Check(
        name,
        not off,
        f"{len(off)} of {len(rows)} rings read have T over the gain off from 1 by more than "
        f"{FINE_OFF:g} and by more than {FINE_SCATTERS:g} of their scatters"
        + (f", the worst by {worst:.2f}: the test picture lost or gained detail" if off else "")
        + (turn if off else ""),
        worst,
    )


def added_reading(
    found: StrayPixels, checks: tuple[Check, ...], factor: float | None, margin: int = 0
) -> Result:
    """The reading `stray_pixels_added`: the share of pixels of the aligned difference y - g x_s - b
    that the page's test flags, with the checks that make the difference valid first.

    `margin` is the number of pixels the resampling kernel cannot fill, left out of the test.
    """
    rule = (
        f"a pixel of the aligned difference y - g x_s - b is flagged when |d - median of its "
        f"3 x 3 window| exceeds {found.k:g} x {RESIDUAL_SPREAD} x sigma, sigma the largest of the "
        "difference's own noise level, the reading of its 32 x 32 window and half a stored step; "
        "no isolation is asked, since the scene is mostly gone"
    )
    more: dict[str, float | int | str | None] = {"resampling_margin_pixels_not_tested": margin}
    result = _reading("stray_pixels_added", found, factor, checks, rule, ADDED_BLIND_SPOTS, more)
    if found.tested == 0 or found.blind_share is None:
        return result
    return replace(result, checks=(*result.checks, _blind_check(found)))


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


def _blind_check(
    found: StrayPixels,
    where: str = "this picture",
    why: str = (
        f"the pixel as it is, with {BLIND_LEVELS:g} levels added or taken away, would stand less "
        "over (under) its window's median than the rule asks"
    ),
) -> Check:
    """Whether a stray pixel of BLIND_LEVELS levels would show: it fails when more than
    BLIND_MAX of the (pixel, side) pairs need a stray to stand higher than that to be flagged.
    The note says that this is a share of `where`, and `why` a stray is hidden there."""
    share = found.blind_share
    assert share is not None
    near = found.blind_left_out
    left = (
        ""
        if near == 0
        else (
            f" {near} (pixel, side) pairs within {BLIND_LEVELS:g} levels of a limit, where a "
            "stray that size cannot be placed, are not counted."
        )
    )
    return Check(
        "strays_would_show",
        share <= BLIND_MAX,
        f"a pixel {BLIND_LEVELS:g} levels too bright or too dark (levels of 255) would be hidden "
        f"in {share:.2%} of {where}: at that share of (pixel, side) pairs {why}."
        f"{left} {BLIND_MAX:.0%} is allowed. It says "
        "where a stray cannot show, not that one is there",
        share,
    )


def _listed(found: StrayPixels, factor: float | None, row0: int, column0: int) -> dict[str, Any]:
    """The strongest flagged pixels, `MAX_LISTED` at most, with the counts that go beside them.

    Each has its place (x, y) in the picture, `column0` and `row0` more than in the array that
    was tested, the residual in file units and, when levels mean something, in 8-bit levels, the
    sigma used there and its height, |r| over that sigma.
    """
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
                "x": int(found.xs[i]) + column0,
                "y": int(found.ys[i]) + row0,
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
    }


def stray_block(found: StrayPixels, image: WorkingImage) -> dict[str, Any]:
    """The `stray_pixels` entry of the report: the strongest flagged pixels, `MAX_LISTED` at most.

    The full count of flagged pixels is beside the list, and the number of pixels that passed
    only the page's test, which are neither flagged nor listed.
    """
    return {
        **_listed(found, _in_levels(image), 0, 0),
        "pixels_passing_only_the_page_test": found.page_only,
        "blind_share_at_40_levels": found.blind_share,
        "blind_stray_height_in_levels": BLIND_LEVELS,
        "blind_sides_near_a_limit_not_counted": found.blind_left_out,
        "blind_share_reason": found.blind_reason,
        "isolation": _RULE.format(k=found.k, spread=RESIDUAL_SPREAD),
        "note": "the picture is never changed; a stray pixel here is a pixel that does not fit "
        "among its neighbours and has no neighbour that agrees with it, which a star, a glint or "
        "a lone dot of the scene does too",
    }


def added_block(
    found: StrayPixels, factor: float | None, row0: int, column0: int
) -> dict[str, Any]:
    """The `stray_pixels_added` entry of the difference map: the pixels of the aligned
    difference that stand out, in the places of the test picture (`row0` and `column0` are those
    of the difference's first pixel)."""
    return {
        **_listed(found, factor, row0, column0),
        "unit": "fraction of full scale",
        "blind_share_at_40_levels": found.blind_share,
        "blind_stray_height_in_levels": BLIND_LEVELS,
        "blind_share_reason": found.blind_reason,
        "note": "pixels of the aligned difference y - g x_s - b that do not fit among their "
        "neighbours, with no isolation asked, since the scene is mostly gone; an edge the "
        "alignment left, a moved object, detail the test picture lost and the noise of the "
        "reference stand out too",
    }
