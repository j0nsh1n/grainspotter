"""Repeating waves of one picture: the patterns that stand out of its spectrum.

The mean is taken off, a Hann window laid over the picture and one Fourier transform taken. For
white noise of spread sigma every bin's power |Y|^2 is exponential with mean S2 x sigma^2 (S2 the
sum of the squared window), so the chance that one bin passes t times that mean is exp(-t). A
bar that lets 0.01 false patterns through per picture is therefore t = ln(bins / 0.01), as the
page's section 6 says. What this module adds is a floor that follows the picture's own noise:
that mean is not the same at every distance and direction from the centre.

The floor is the median of the bins in blocks of the spectrum, joined by an interpolation of the
log of the block medians. Only every third bin in each direction is used, because a Hann window
makes bins that are 1 or 2 apart agree with each other and bins 3 or more apart independent, and
the chance of passing a bar set by a median of n independent exponentials is exact: the m-th
smallest of n is a sum of independent exponentials, so P(X > c x X_(m)) is a product of m
fractions. The bar for the first test is solved from that product with the picture's own number of
bins, so a floor that is itself noisy does not raise the false rate.

Every bin that passes becomes a candidate. A candidate must be at least as strong as every bin of
the whole spectrum within two bins, those under the first radius included, because the foot of a
soft edge's streak climbs towards the centre and is not a peak; the neighbours of a candidate
within two bins are merged into the strongest, and each one left must pass three more tests
against the bins round it. The rest of the false rate is shared over the tests: the candidates
that are left and, where a hump or a streak lifts many bins over the first bar, a ninth of all the
candidates, since bins 3 apart are independent and a tilted floor leaves few local maxima that
were picked for being higher than their neighbours.

One test compares a candidate with the median of the bins before and behind it on the line to the
centre of the spectrum, spaced 3 apart, and to each of the 8 copies of the centre that sampling
puts a picture's width and height away: a straight edge in the scene leaves a streak along such a
line, and a bin on the streak is high against the floor but not against its neighbours on the
streak. A streak cut by a tile or the frame has lobes with nulls between them, so when two
neighbours that are not next to the highest one are well over the floor, the candidate must also
stand over the highest neighbour. A scene's power falls steeply with the distance from the
centre, so for a wave of many pixels the bins nearer in along the line are far over it and
the median of them calls it a streak; such a candidate also passes when it stands over the trend
of the line, the geometric mean of the two bins the same number of steps before it and behind it,
for which a power of the distance gives a value at or just above the one between them. The bar
for the median of at least 3 such means is exact for exponential bins too (computed by integral,
the module's `bar_over_pair_median`), is held to a tenth of the chance of the other test, and is
used only for the whole picture, not the tiles, and for periods of 8 pixels or more. The other
test compares it with the 8 bins 3 away on a square round it, so that a broad hump of the scene,
which a wave is not, does not pass. All have the same exact product and are held to the rest of
0.01 over all candidates together.

A pattern that covers only part of the frame spreads over several bins and may not pass these
tests in the whole picture's spectrum, so the picture is also cut into tiles, each searched on
its own with the rest of the false rate shared over the tiles, and the patterns of neighbouring
tiles that lie close in frequency are joined and listed as patterns of part of the picture.

For each pattern left the module gives the period in pixels, the direction of the change, the
amplitude in picture units with the window and the loss of a pattern that falls between bins
taken out, the height over the floor, and which other patterns are its multiples. It then
measures the pattern again in each of the four quarters of the picture and says whether the
amplitude and the phase hold there, to tell a pattern of the whole frame from one of a part of the
scene. Where the quarters cannot judge a pattern (a mirror image or another pattern too near, or
fewer than 3 cycles across a quarter) it is neither even nor not even: `even_over_the_picture`
is None and `why` says why. Nothing here calls a pattern a fault.

A real picture's spectrum is its own mirror image: a wave at f has a twin at -f, and the transform
keeps half of them. For almost every wave that changes nothing, as the twin is far off. But a
wave at half a cycle per pixel in a direction (a checkerboard, or lines on every second column or
row) is its own twin, and one within a few bins of it overlaps its twin. There the single peak is
not half the wave's amplitude, its phase can only be 0 or pi, and the position found from the
neighbouring bins is wrong. For these the module fits a real wave to the windowed picture
directly (a cosine and a sine term at the frequency, solved together, so the twin is part of the
fit), puts a wave that sits on such a bin exactly there, and for one a little off it searches the
frequency for the best fit. A wave exactly at half a cycle per pixel is seen only at its samples,
so what is reported is the amplitude of the sampled pattern, A |cos(phase)|.
"""

import math
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.quiet import QuietPicture, quiet_picture
from noise_analyzer.result import Check, Detail, Result

# False patterns allowed per picture of white noise.
FALSE_RATE = 0.01
# Patterns slower than this many cycles across the picture are left to the scene.
MIN_RADIUS = 6.0
# Bins closer than this in each direction agree with each other under a Hann window.
SPACING = 3
# How many independent bins one block of the floor aims at.
BLOCK_BINS = 300
# The fewest independent bins a picture needs for a floor.
MIN_INDEPENDENT = 100
# On each side of a candidate, how many bins the second test compares it with.
SIDE_STEPS = 4
# The fewest neighbours that give the second test its median.
MIN_NEIGHBOURS = 4
# A streak of a straight edge cut by a tile or the frame has lobes and nulls along it, and a
# candidate on a lobe has nulls for most of its neighbours, so that the median says it stands out.
# When two neighbours that are not next to the highest one are over this many times the floor (a
# wave on the line, even a stronger one beside the candidate, lifts the neighbours either side of
# it and no others; a streak lifts them all) the candidate must also pass the bar over the
# highest neighbour, whatever the median says.
STREAK_HIGH = 6.0
# A scene's power falls as a power of the distance from the centre, steeply, so the bins nearer in
# along a line to the centre are far above the bins behind a candidate and the median of all of
# them says a candidate is not above its line. A candidate may instead pass on the trend of its
# line, the geometric mean of the bins the same number of steps before it and behind it (see
# `_pair_test`), which needs at least this many such pairs, ...
MIN_PAIRS = 3
# ... lies at a period of at least this many pixels (above that the spectrum is the picture's
# own noise and flat, and the median of the bins is the trend already; the false patterns of
# lines and edges at periods of 2 to 4 pixels were the same with and without it), ...
TREND_PERIOD = 8.0
# ... and stands over the trend by a bar that allows this share of the chance the other line test
# allows, so that the two together allow at most 1 + this share times the chance of one.
PAIR_SHARE = 0.1
# A merge of neighbouring bins reaches this far in each direction.
MERGE = 2
# The listing stops here; the count beside it does not.
MAX_LISTED = 50
# The share of FALSE_RATE spent on the whole picture; the tiles share the rest.
WHOLE_SHARE = 0.5
# The tiles a pattern of part of the frame is looked for in are this many pixels on a side, or
# twice that and so on until there are no more than MAX_TILES of them, and need at least 2 x 2.
TILE = 64
MAX_TILES = 160
# Patterns in different tiles are one when they lie within this many bins of the tile's size.
TILE_LINK = 1.5
# Share of invalid pixels above which the floor is no longer trusted.
MAX_HOLES = 0.10
# Slack on the share of bins over 3 and under 0.25 of the floor's mean, on top of 3 scatters.
LAW_SLACK = 0.2
# A quarter holds the pattern when its amplitude is within this share of the middle one of the
# four, plus 3 of its own scatters, and its phase within this many radians of the others', plus 3
# of its own.
HOLD_AMPLITUDE = 0.25
HOLD_PHASE = 0.35
# A quarter finds its own frequency from values this many bins of the quarter either side, and
# the frequency may differ from the whole picture's by this many.
QUARTER_STEP = 0.5
HOLD_FREQUENCY = 0.35
# A wave this near its mirror image (bins of the whole picture, in both directions) but not on a
# bin that is its own mirror image is blurred into it in a quarter, which cannot measure it.
QUARTER_BLUR_BINS = 2.0
# A quarter needs this many cycles of the pattern across it to say anything.
MIN_QUARTER_CYCLES = 3.0
# Along an axis a pattern closer than this many bins to no change has no period worth giving.
NO_PERIOD_BINS = 0.25
# A pattern is "along an axis" when its direction is within this many degrees of 0 or 90.
AXIS_TOLERANCE = 1.0
# How far from an integer multiple a pattern may sit, in bins, and still be called one.
MULTIPLE_TOLERANCE = 0.75
# A wave whose mirror image lies within this many bins, in both directions, overlaps it.
MIRROR_BINS = 5.0
# In the fit of a real wave, a direction whose weight is under this share of the window sum is
# left undetermined (a wave exactly at half a cycle per pixel has no sine term to fit).
FIT_TOLERANCE = 1e-3
# A wave that the fit finds within this many bins of a frequency that is its own mirror image
# is on it.
SNAP_BINS = 0.1
# The first step of a quarter's search for the frequency of a wave that overlaps its mirror image.
QUARTER_NEAR_STEP = 0.125
# Halvings of the step in the search for the frequency of a wave that overlaps its mirror image.
SEARCH_STEPS = 5
# The search first tries every point this many steps either way in both directions and goes on
# from the best: near half a cycle per pixel the fit has a valley at the frequency that is its own
# mirror image and a start across it would climb the wrong side.
SCAN_STEPS = 3
# Two patterns nearer than this to each other (bins of the whole picture) are less than 2.5 bins
# of a quarter apart, where a quarter's window cannot tell them apart: it sees the beat of the two.
CROWD_BINS = 5.0

# The second pass (the picture with the scene's loud places held down, see `quiet`) spends this
# share of the chance that the whole picture is given, the first pass the rest: a false pattern
# of the whole picture is one of either pass, so the two chances add up to what the whole picture
# is given (WHOLE_SHARE of FALSE_RATE), whatever the two share.
QUIET_SHARE = 0.3
# A pattern of the second pass is the first pass's when it lies within this many bins of the
# whole picture of a candidate that passed there.
QUIET_MATCH = 2.5
# A second-pass pattern on the row or column of the spectrum of a pattern more than this many
# times as strong is left out (see `_in_shadow`).
STRONG_RATIO = 30.0
# The second pass is used only when its bins follow the exponential law its bars are made for, as
# `bins_follow_the_noise_law` tests it for the first: the same slack on the shares over 3 and
# under a quarter of the floor's mean (LAW_SLACK, and 3 scatters).
QUIET_LAW = 1.0
# A quarter shows that a second-pass pattern runs evenly only when its amplitude is this many
# times its own scatter: the scene's power at the pattern's place is as strong as the pattern, and
# a quarter whose amplitude is within the scatter would hold for any wave.
QUARTER_SNR = 3.0
# The second pass is left out when more than this share of the pixels is invalid or clipped
# (a limit holds the limit and not the scene, so a stripe is not in it).
MAX_QUIET_HOLES = 0.3
PLAIN = "plain"
QUIET = "quiet"
BOTH = "both"

# The two scopes a pattern of the tiles can have.
PART = "part of the picture"
MANY = "many tiles, not confirmed as one wave of the picture"

BLIND_SPOTS = (
    "a pattern slower than 6 cycles across the picture (the longest period found is a sixth "
    "of the width along x, or of the height along y, and a sixth of a tile's 64 pixels, 10.7, "
    "for a part of the frame), which is left to the scene; the second pass takes the gentlest "
    "gradients of the picture out first (the lowest 8 cosines across each side), so a pattern "
    "of fewer cycles than that is found by the first pass alone",
    "a pattern that lies along a straight edge's streak, a line through the centre of the "
    "spectrum, where the second test cannot tell it from the edge",
    "two patterns less than 3 bins apart, which merge into one",
    "a pattern that covers part of the frame, which spreads over several bins and may stay "
    "under the bar though it is clear to the eye",
    "a wave that is weaker than the scene's own power at its place in the spectrum, as a wave of "
    "the size of the noise is over fine texture, clouds or small marks at 10 to 40 pixels: no bar "
    "tells it from the scene, and the count then lacks it; the second pass finds it only when the "
    "scene is loud in a few places and quiet in the rest, as detail on a calm ground is",
    "texture that covers the whole picture with the stripe's own spacing (grass, cloth, tiles, "
    "fine print over all of the frame): the second pass has no quiet place to see the stripe in, "
    "and it levels the picture by the texture's own power, so a stripe at the texture's own "
    "strength is left out of the count",
    "a scene that repeats (fences, bricks, fabric, blinds, halftone): it is listed as a pattern "
    "and is marked as not even over the picture when it does not hold in all four quarters; "
    "one that does hold is marked even, and so can be tiles, rows of text or fabric seen "
    "square on as well as a machine pattern; one whose quarters cannot judge it (a mirror "
    "image or another pattern too near, too few cycles) is marked neither way",
    "a pattern of two or three frequencies that the picture's size puts closer than 3 bins",
    "a wave at exactly half a cycle per pixel (a checkerboard, lines on every second column or "
    "row), which is seen only at its samples: its amplitude is that of the samples, the wave's "
    "amplitude times |cos(phase)|, and one whose samples are all zero is not there to be found",
    "the weakest wave found 19 times in 20 (weakest_wave_found_19_of_20) holds for a wave of the "
    "same size over the whole picture. A wave in a part of the picture and lines on every n-th "
    "row are not covered. It describes the scene as it is in this picture, with its own detail at "
    "each period, and says nothing about other pictures",
)

WEAKEST_NOTE = (
    "weakest_wave_found_19_of_20 gives, for each band of periods, the height (amplitude) that a "
    "wave over the whole picture needs to be found 19 times in 20. It is read at places drawn over "
    "the band, against every test of the search at this picture's own floor and bars, and against "
    "the second search when it was used. The blind spots say what it does not cover"
)


@cache
def tail_of_median(n: int, m: int, c: float) -> float:
    """P(X > c x X_(m)) for X and n others, all independent exponentials, X_(m) the m-th smallest.

    X_(m) is a sum of m independent exponentials with means 1/n, 1/(n-1), ..., 1/(n-m+1), so
    E exp(-c X_(m)) is the product of the m fractions (n-i+1) / (n-i+1+c).
    """
    return math.exp(sum(math.log((n - i) / (n - i + c)) for i in range(m)))


def bar_over_median(n: int, m: int, chance: float) -> float:
    """The c at which X passes c times the m-th smallest of n others with probability `chance`."""
    low, high = 0.0, 1.0
    while tail_of_median(n, m, high) > chance and high < 1e12:
        high *= 2
    for _ in range(60):
        mid = (low + high) / 2
        if tail_of_median(n, m, mid) > chance:
            low = mid
        else:
            high = mid
    return high


@cache
def _mean_of_two() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A grid of g with the chance that the geometric mean of two independent exponentials is
    under g, over g, and its density at g.

    With E1 exponential the chance that E1 x E2 is over g^2 is the mean of exp(-g^2 / E1), and the
    others follow from it by the same integral; it is taken over the log of E1 on a fine grid
    with the trapezoid rule, which converges fast for a function that falls off at both ends as
    this one does. g is on a grid of equal steps of its log, for the same reason (the moments
    and a simulation of 4 million draws agree with it to within 1e-6 of the total).
    """
    s = np.linspace(-45.0, 6.0, 1500)
    t = np.exp(s)
    weight = np.exp(s - t) * (s[1] - s[0])
    g = np.exp(np.linspace(math.log(1e-9), math.log(60.0), 1500))
    ratio = (g[:, None] ** 2) / t[None, :]
    under = (weight[None, :] * -np.expm1(-ratio)).sum(axis=1)
    over = (weight[None, :] * np.exp(-ratio)).sum(axis=1)
    density = (weight[None, :] * (2 * g[:, None] / t[None, :]) * np.exp(-ratio)).sum(axis=1)
    return g, under, over, density


@cache
def tail_of_pair_median(n: int, m: int, c: float) -> float:
    """P(X > c x M) for X an exponential and M the m-th smallest of n independent geometric
    means of two exponentials each (all independent), which is the mean of exp(-c M).

    The m-th smallest of n draws with distribution function F and density f has the density
    n! / ((m - 1)! (n - m)!) F^(m-1) (1 - F)^(n-m) f, and the chance is that density integrated
    against exp(-c g).
    """
    g, under, over, density = _mean_of_two()
    weight = math.comb(n, m) * m * under ** (m - 1) * over ** (n - m) * density
    return float(np.trapezoid(np.exp(-c * g) * weight * g, np.log(g)))


@cache
def bar_over_pair_median(n: int, m: int, chance: float) -> float:
    """The c at which X passes c times the m-th smallest of n geometric means of pairs with
    probability `chance`."""
    low, high = 0.0, 1.0
    while tail_of_pair_median(n, m, high) > chance and high < 1e12:
        high *= 2
    for _ in range(50):
        mid = (low + high) / 2
        if tail_of_pair_median(n, m, mid) > chance:
            low = mid
        else:
            high = mid
    return high


def _bars_for(bars: dict[int, float], counts: np.ndarray) -> np.ndarray:
    """The bar for each candidate's count of neighbours, infinity where there is none."""
    return np.array([bars.get(int(k), math.inf) for k in counts])


def _canon(v: np.ndarray, u: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """The bin that holds the same power as signed (v, u), with u in 0..cols // 2.

    v comes back signed, in -(rows // 2)..(rows - 1) // 2; in the columns where a bin is its own
    mirror (u = 0, and u = cols / 2 for an even width) it comes back non-negative.
    """
    u = np.mod(u, cols)
    flip = u > cols // 2
    v = np.where(flip, -v, v)
    u = np.where(flip, cols - u, u)
    v = np.mod(v + rows // 2, rows) - rows // 2
    own = (u == 0) | (2 * u == cols)
    v = np.where(own & (v < 0), np.minimum(-v, rows // 2), v)
    return v, u


@dataclass(frozen=True)
class Quarter:
    """One quarter of the picture measured at a pattern's frequency."""

    name: str
    amplitude: float | None
    spread: float | None
    phase: float | None
    holds: bool
    note: str


@dataclass(frozen=True)
class Pattern:
    """One pattern of the picture; every amplitude is in file units."""

    rank: int
    fx: float
    fy: float
    period: float
    period_x: float | None
    period_y: float | None
    direction: float
    along_axis: str | None
    amplitude: float
    amplitude_spread: float
    height: float
    neighbour_height: float
    multiple_of: int | None
    multiple_order: int | None
    multiples: tuple[int, ...]
    quarters: tuple[Quarter, ...]
    # True when it holds in all four quarters, False when it fails in one, None when the
    # quarters could not judge it (see `why`)
    even_over_the_picture: bool | None
    why: str
    scope: str = "whole picture"
    tiles: int = 0
    region: tuple[int, int, int, int] | None = None
    period_low: float | None = None
    period_high: float | None = None
    # Which pass found it: "plain" (the spectrum of the picture), "quiet" (the spectrum of the
    # picture with the scene's loud places held down) or "both"; and, for a quiet one, the height
    # over the floor that the picture itself has at its place (the first search left it out: under
    # its bar, or, where it is over it, by the line test, as a straight edge's streak).
    found_by: str = PLAIN
    plain_height: float | None = None


@dataclass(frozen=True)
class Hump:
    """A local maximum over the first bar that was not counted as a pattern, and why."""

    period: float
    direction: float
    height: float
    reason: str
    # where it lies, in cycles per pixel, so that a tile pattern near it can be told
    fx: float = 0.0
    fy: float = 0.0


# The bands of period (pixels) that the weakest wave found is stated for (see `wavelimit`).
LIMIT_BANDS = ((2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 40.0))


@dataclass(frozen=True)
class BandLimit:
    """The height (amplitude, in file units) that a wave over the whole picture needs for 19 of
    20 such waves to be found, for periods from `period_from` to `period_to`, from `places` places
    of the spectrum; None, with the reason, when it cannot be stated."""

    period_from: float
    period_to: float
    height: float | None
    places: int
    reason: str | None = None


@dataclass(frozen=True)
class Waves:
    """The patterns of one picture and what the floor under them was."""

    height: int
    width: int
    patterns: tuple[Pattern, ...]
    count: int
    bins: int
    independent_bins: int
    block_count: int
    block_bins: int
    bar_first: float
    bar_second: float | None
    candidates: int
    merged: int
    holes: float
    share_high: float | None
    share_high_wanted: float
    share_low: float | None
    share_low_wanted: float
    shares_n: int
    floor_mean_median: float | None
    log_spectrum: np.ndarray | None = field(default=None, repr=False)
    humps: tuple[Hump, ...] = ()
    reason: str | None = None
    whole_count: int = 0
    tile_size: int = 0
    tiles_total: int = 0
    tile_chance: float = 0.0
    # The frequencies (cycles per pixel, fx then fy) of every candidate of the whole picture that
    # passed both tests, and of every one that did not with whether it was left out as a streak.
    passed_at: np.ndarray | None = field(default=None, repr=False)
    rejected_at: np.ndarray | None = field(default=None, repr=False)
    rejected_streak: np.ndarray | None = field(default=None, repr=False)
    # The narrow peaks (they passed the ring test) that the line test alone left out, how many,
    # and the strongest MAX_TURNED_AWAY of them.
    turned_away_count: int = 0
    turned_away: tuple[Hump, ...] = ()
    # The second pass: whether it was searched, why not (or why it was not used), the patterns
    # that only it found and that both found, the chance it was given, its first bar, the shares
    # of its bins over 3 and under a quarter of the floor's mean with their number (the law of
    # its bins), and how much of a normal field its values were (see `quiet.quiet_picture`).
    quiet_ran: bool = False
    quiet_reason: str | None = None
    quiet_only: int = 0
    quiet_both: int = 0
    quiet_chance: float = 0.0
    quiet_bar_first: float | None = None
    quiet_share_high: float | None = None
    quiet_share_low: float | None = None
    quiet_shares_n: int = 0
    quiet_body: float | None = None
    # How faint a wave over the whole picture may be and still be found 19 times in 20 in each
    # of the LIMIT_BANDS (empty when the picture has no floor); see `wavelimit`.
    limits: tuple[BandLimit, ...] = ()


def _empty(height: int, width: int, reason: str, holes: float = 0.0, bins: int = 0) -> Waves:
    return Waves(
        height, width, (), 0, bins, 0, 0, 0, math.nan, None, 0, 0, holes, None, 0, None, 0, 0, None,
        None, (), reason,
    )  # fmt: skip


def unsearched(height: int, width: int, reason: str) -> Waves:
    """No pattern, and the reason a picture was not searched."""
    return _empty(height, width, reason)


def _hann(n: int) -> np.ndarray:
    return np.hanning(n) if n > 2 else np.ones(n)


def _floor_blocks(
    power: np.ndarray, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Medians of the spectrum in blocks, from every third bin each way.

    Returns the medians (gy x gx), the signed v and the u of each block's centre, the least
    number of bins in a block and the number of independent bins. Rows are taken in order of
    the signed frequency so that a block is a patch of frequencies, not of indices.
    """
    half_cols = cols // 2 + 1
    signed = np.arange(-(rows // 2), rows - rows // 2)
    sub_v = signed[::SPACING]
    sub = power[np.mod(sub_v, rows)][:, ::SPACING]
    sub_u = np.arange(0, half_cols, SPACING)
    total = sub.size
    wanted = max(1, min(128, total // BLOCK_BINS))
    aspect = max(rows / max(cols / 2, 1), 1e-3)
    gy = int(min(sub.shape[0], max(1, round(math.sqrt(wanted * aspect)))))
    gx = int(min(sub.shape[1], max(1, wanted // gy)))
    edges_y = np.linspace(0, sub.shape[0], gy + 1).astype(int)
    edges_x = np.linspace(0, sub.shape[1], gx + 1).astype(int)
    medians = np.empty((gy, gx))
    centre_v = np.empty(gy)
    centre_u = np.empty(gx)
    least = total
    for i in range(gy):
        centre_v[i] = sub_v[edges_y[i] : edges_y[i + 1]].mean()
        for j in range(gx):
            block = sub[edges_y[i] : edges_y[i + 1], edges_x[j] : edges_x[j + 1]]
            medians[i, j] = np.median(block)
            least = min(least, block.size)
    for j in range(gx):
        centre_u[j] = sub_u[edges_x[j] : edges_x[j + 1]].mean()
    return medians, centre_v, centre_u, least, total, gy * gx


def _interp_matrix(positions: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Weights that give the linear interpolation, held flat beyond the first and last centre."""
    matrix = np.zeros((positions.size, centres.size))
    if centres.size == 1:
        matrix[:, 0] = 1.0
        return matrix
    at = np.clip(positions, centres[0], centres[-1])
    right = np.clip(np.searchsorted(centres, at, side="right"), 1, centres.size - 1)
    left = right - 1
    span = centres[right] - centres[left]
    weight = np.where(span > 0, (at - centres[left]) / np.where(span > 0, span, 1.0), 0.0)
    idx = np.arange(positions.size)
    matrix[idx, left] = 1.0 - weight
    matrix[idx, right] += weight
    return matrix


def _floor_median(
    medians: np.ndarray, centre_v: np.ndarray, centre_u: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """The median-based floor at every bin of the half plane, from the log of the medians."""
    signed = np.where(np.arange(rows) < rows - rows // 2, np.arange(rows), np.arange(rows) - rows)
    wv = _interp_matrix(signed.astype(float), centre_v)
    wu = _interp_matrix(np.arange(cols // 2 + 1, dtype=float), centre_u)
    positive = medians[medians > 0]
    tiny = (positive.min() if positive.size else 1.0) * 1e-3
    logs = np.log(np.maximum(medians, tiny))
    return np.exp(wv @ logs @ wu.T)


def _gather(power: np.ndarray, v: np.ndarray, u: np.ndarray, rows: int, cols: int) -> np.ndarray:
    cv, cu = _canon(v, u, rows, cols)
    return power[np.mod(cv, rows), cu]


MAX_HUMPS = 10
# The peaks of the line test's rejections that the reading's note names.
MAX_TURNED_AWAY = 3


def _humps(
    v: np.ndarray,
    u: np.ndarray,
    power: np.ndarray,
    floor_median: np.ndarray,
    on_line: np.ndarray,
    narrow: np.ndarray,
    passed: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[Hump, ...]:
    """The strongest local maxima over the first bar that stayed out of the count, MAX_HUMPS at
    most: a hump of the scene's structure, a streak of a straight edge, or a pattern that covers
    only part of the frame and so spreads over several bins (a brick floor in perspective)."""
    left = np.nonzero(~passed)[0]
    if left.size == 0:
        return ()
    height = power[left] / (floor_median[np.mod(v[left], rows), u[left]] / math.log(2))
    chosen = left[np.argsort(-height, kind="stable")[:MAX_HUMPS]]
    out = []
    for i in chosen:
        fx, fy = u[i] / cols, v[i] / rows
        radius = math.hypot(fx, fy)
        why = (
            "as high as the bins along a line to the centre of the spectrum or a copy of it: "
            "the streak of a straight edge, or the scene's own structure"
            if not on_line[i]
            else "broader than one wave: the bins 3 away on each side are nearly as high"
        )
        if not on_line[i] and not narrow[i]:
            why = "broader than one wave and as high as the bins along a line to the centre"
        h = float(power[i] / (floor_median[int(v[i]) % rows, int(u[i])] / math.log(2)))
        out.append(Hump(1 / radius, _direction(float(fx), float(fy)), h, why))
    return tuple(out)


def _turned_away(
    v: np.ndarray,
    u: np.ndarray,
    peak: np.ndarray,
    floor_median: np.ndarray,
    away: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[Hump, ...]:
    """The candidates in the mask `away`, the strongest first: narrow peaks that the line test
    alone left out (`find_waves` keeps the strongest MAX_TURNED_AWAY of those that the tiles do
    not list). A real stripe over a scene with strong edges is one of them, and so
    is the streak of such an edge."""
    chosen = np.nonzero(away)[0]
    height = peak[chosen] / (floor_median[np.mod(v[chosen], rows), u[chosen]] / math.log(2))
    out = []
    for k in np.argsort(-height, kind="stable"):
        i = chosen[k]
        fx, fy = u[i] / cols, v[i] / rows
        reason = "narrow like a wave, left out by the line test alone"
        out.append(
            Hump(
                1 / math.hypot(fx, fy), _direction(float(fx), float(fy)), float(height[k]), reason,
                float(fx), float(fy),
            )
        )  # fmt: skip
    return tuple(out)


def _local_maxima(
    v: np.ndarray, u: np.ndarray, strength: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """A mask of the candidates that no stronger candidate lies within MERGE bins of."""
    half = cols // 2 + 1
    key = np.mod(v, rows).astype(np.int64) * half + u
    order = np.argsort(key)
    sorted_key = key[order]
    sorted_strength = strength[order]
    beaten = np.zeros(v.size, dtype=bool)
    for dv in range(-MERGE, MERGE + 1):
        for du in range(-MERGE, MERGE + 1):
            if dv == 0 and du == 0:
                continue
            nv, nu = _canon(v + dv, u + du, rows, cols)
            nkey = np.mod(nv, rows).astype(np.int64) * half + nu
            pos = np.minimum(np.searchsorted(sorted_key, nkey), v.size - 1)
            found = sorted_key[pos] == nkey
            stronger = sorted_strength[pos]
            beaten |= found & ((stronger > strength) | ((stronger == strength) & (nkey < key)))
    return ~beaten


def _above_neighbours(
    power: np.ndarray, v: np.ndarray, u: np.ndarray, strength: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """A mask of the candidates that no bin of the whole spectrum within MERGE bins is stronger
    than, bins under MIN_RADIUS from the centre included: the foot of a soft edge's streak, or of
    a hump of coloured noise, climbs towards the centre and a candidate on it is not a peak."""
    ok = np.ones(v.size, dtype=bool)
    for dv in range(-MERGE, MERGE + 1):
        for du in range(-MERGE, MERGE + 1):
            if dv or du:
                ok &= _gather(power, v + dv, u + du, rows, cols) <= strength
    return ok


def _crowded(fx: np.ndarray, fy: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Which of the patterns has another within CROWD_BINS bins of the whole picture, a wave and
    the mirror image of another counting as the same place."""
    gap = _alias_gap(fx[:, None], fy[:, None], fx[None, :], fy[None, :], rows, cols)
    np.fill_diagonal(gap, np.inf)
    return np.any(gap < CROWD_BINS, axis=1)


def _line_values(
    power: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    rows: int,
    cols: int,
    origin: tuple[int, int],
) -> np.ndarray:
    """For each candidate the power of the bins along the line to `origin`, SPACING apart, the
    SIDE_STEPS before it and the SIDE_STEPS behind it, in that order from far to near and near to
    far, with infinity where the bin is left out.

    The origin is the centre of the spectrum or one of the 8 copies of it that sampling puts a
    picture's width and height away: the streak of a straight edge runs through the centre, and
    through each copy, so a streak that is folded back by sampling lies on a line through a copy.
    A bin is left out when it lies within SPACING of a centre or copy, where the mean is gone, or
    of the candidate itself (the mirror image of a bin on the line can land beside it), or is the
    same bin as an earlier neighbour.
    """
    dv = origin[0] - v
    du = origin[1] - u
    major = np.maximum(np.maximum(np.abs(dv), np.abs(du)), 1)
    step_v = SPACING * dv / major
    step_u = SPACING * du / major
    own_v, own_u = _canon(v, u, rows, cols)
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    values: list[np.ndarray] = []
    for k in [*range(-SIDE_STEPS, 0), *range(1, SIDE_STEPS + 1)]:
        nv = np.rint(v + k * step_v).astype(np.int64)
        nu = np.rint(u + k * step_u).astype(np.int64)
        cv, cu = _canon(nv, nu, rows, cols)
        left_out = np.maximum(np.abs(cv), cu) < SPACING
        left_out |= (np.abs(cv - own_v) < SPACING) & (np.abs(cu - own_u) < SPACING)
        for earlier_v, earlier_u in seen:
            left_out |= (cv == earlier_v) & (cu == earlier_u)
        seen.append((cv, cu))
        values.append(np.where(left_out, np.inf, power[np.mod(cv, rows), cu]))
    return np.stack(values, axis=1)


def _highest(present: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The highest of the values and the second highest of those not next to it (a step either
    side), with -1 for a value that is not there."""
    top = np.argmax(present, axis=1)
    beside = np.abs(steps[None, :] - steps[top][:, None]) <= 1
    apart = np.sort(np.where(beside, -1.0, present), axis=1)[:, -2]
    return present[np.arange(present.shape[0]), top], apart


def _line_test(
    power: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    rows: int,
    cols: int,
    origin: tuple[int, int],
    raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each candidate the median power of the bins along the line to `origin` (see
    `_line_values`, whose result may be given as `raw` when the caller has it already), the
    highest of them, the second highest of those not next to the highest (a step either side of
    it), and how many bins that was out of."""
    if raw is None:
        raw = _line_values(power, v, u, rows, cols, origin)
    stack = np.sort(raw, axis=1)
    counts = np.sum(np.isfinite(stack), axis=1)
    middle = np.maximum((counts + 1) // 2 - 1, 0)
    reference = stack[np.arange(v.size), middle]
    steps = np.array([*range(-SIDE_STEPS, 0), *range(1, SIDE_STEPS + 1)])
    present = np.where(np.isfinite(raw), raw, -1.0)
    high, apart = _highest(present, steps)
    return reference, high, apart, counts


def _pair_test(
    power: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    rows: int,
    cols: int,
    origin: tuple[int, int],
    raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same as `_line_test` on the trend of the line instead of on its bins: the bins d steps
    before the candidate and d steps behind it make a pair, and the pair's value is the geometric
    mean of the two. For a power of the distance, which is how a scene's or an edge's power falls
    along a line to the centre, that mean lies at or just above the value between them, so the
    median of the pairs is the trend at the candidate, where the median of the bins is the
    trend at a bin a few steps nearer in. Returns the median pair, the highest pair, the second
    highest of those not next to it, and how many pairs there were (those with both bins)."""
    if raw is None:
        raw = _line_values(power, v, u, rows, cols, origin)
    near = raw[:, SIDE_STEPS:]
    far = raw[:, SIDE_STEPS - 1 :: -1]
    both = np.isfinite(near) & np.isfinite(far)
    mean = np.where(both, np.sqrt(np.where(both, near, 1.0) * np.where(both, far, 1.0)), np.inf)
    counts = np.sum(both, axis=1)
    middle = np.maximum((counts + 1) // 2 - 1, 0)
    reference = np.sort(mean, axis=1)[np.arange(v.size), middle]
    high, apart = _highest(np.where(both, mean, -1.0), np.arange(1, SIDE_STEPS + 1))
    return reference, high, apart, counts


@dataclass(frozen=True)
class LineBars:
    """The bars of the line test for one chance, by the number of neighbours (pairs) there were."""

    bins: dict[int, float]
    bins_high: dict[int, float]
    pairs: dict[int, float]
    pairs_high: dict[int, float]


@cache
def _line_bars(chance: float) -> LineBars:
    pair_chance = chance * PAIR_SHARE
    return LineBars(
        {n: bar_over_median(n, (n + 1) // 2, chance) for n in range(MIN_NEIGHBOURS, 9)},
        {n: bar_over_median(n, n, chance) for n in range(MIN_NEIGHBOURS, 9)},
        {n: bar_over_pair_median(n, (n + 1) // 2, pair_chance) for n in range(MIN_PAIRS, 5)},
        {n: bar_over_pair_median(n, n, pair_chance) for n in range(MIN_PAIRS, 5)},
    )


@dataclass(frozen=True)
class LineNeeds:
    """The power a bin must have to pass each of the four line tests at its place, for one origin.

    `by_bins` and `by_pairs` are the bars above the median of the bins and of the pairs; the
    `high` ones are the bars above the highest, which count only where two of the bins that are
    not next to the highest are over STREAK_HIGH times the floor (they are -infinity where they do
    not count, so any power passes). A route that is not open (no pairs, a period under
    TREND_PERIOD, `trend` off) needs infinity. `ref` and `pair_ref` are the medians that the
    bars stand on.
    """

    by_bins: np.ndarray
    high_by_bins: np.ndarray
    by_pairs: np.ndarray
    high_by_pairs: np.ndarray
    ref: np.ndarray
    pair_ref: np.ndarray


def _line_needs(
    power: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    floor: np.ndarray,
    rows: int,
    cols: int,
    origin: tuple[int, int],
    chance: float,
    trend: bool = True,
) -> LineNeeds:
    """The powers that bins (v, u) over a floor median `floor` must pass to stand out of the line
    to `origin` (see `_line_verdict`, which holds the rule, and `wavelimit`, which asks it the
    other way round: how strong must a wave be)."""
    bars = _line_bars(chance)
    raw = _line_values(power, v, u, rows, cols, origin)
    ref, high, apart, n = _line_test(power, v, u, rows, cols, origin, raw)
    by_bins = _bars_for(bars.bins, n) * ref
    high_by_bins = np.where(
        apart > STREAK_HIGH * floor, _bars_for(bars.bins_high, n) * high, -np.inf
    )
    if not trend:
        shut = np.full(v.size, np.inf)
        return LineNeeds(by_bins, high_by_bins, shut, shut, ref, ref)
    pref, phigh, papart, pairs = _pair_test(power, v, u, rows, cols, origin, raw)
    slow = np.hypot(u / cols, v / rows) * TREND_PERIOD <= 1.0
    paired = (pairs >= MIN_PAIRS) & slow
    by_pairs = np.where(paired, _bars_for(bars.pairs, pairs) * pref, np.inf)
    high_by_pairs = np.where(
        paired,
        np.where(papart > STREAK_HIGH * floor, _bars_for(bars.pairs_high, pairs) * phigh, -np.inf),
        np.inf,
    )
    return LineNeeds(by_bins, high_by_bins, by_pairs, high_by_pairs, ref, pref)


def _line_verdict(
    power: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    peak: np.ndarray,
    floor: np.ndarray,
    rows: int,
    cols: int,
    origin: tuple[int, int],
    chance: float,
    trend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Which candidates (bins (v, u) with power `peak` over a floor median `floor`) stand out of
    the line to `origin`, and the reference each was measured against.

    A candidate stands out when it is over the bar above the median of the bins along the line
    and, if two of those that are not next to the highest are over STREAK_HIGH times the floor,
    over the bar above the highest. It also stands out when the same two hold for the pairs of
    `_pair_test` at the bars of PAIR_SHARE of the chance, if it has MIN_PAIRS of them, lies
    at a period of TREND_PERIOD or more and `trend` allows it.
    """
    need = _line_needs(power, v, u, floor, rows, cols, origin, chance, trend)
    by_bins = peak > need.by_bins
    high_by_bins = peak > need.high_by_bins
    if not trend:
        return by_bins & high_by_bins, need.ref
    by_pairs = peak > need.by_pairs
    high_by_pairs = peak > need.high_by_pairs
    ok = (by_bins | by_pairs) & (high_by_bins | high_by_pairs)
    return ok, np.where(by_bins | ~by_pairs, need.ref, need.pair_ref)


RING = ((3, 3), (3, 0), (3, -3), (0, 3), (0, -3), (-3, 3), (-3, 0), (-3, -3))
RING_RANK = 6


def _line_chance(false_rate: float, merged: int, candidates: int) -> float:
    """The chance each candidate's line and ring tests are given: the false rate shared over the
    merged candidates or, where a hump or a streak lifts many bins over the first bar, over a
    ninth of all the candidates, since bins 3 apart are independent."""
    return false_rate / max(merged, -(-candidates // SPACING**2), 1)


def _ring_bar(chance: float) -> float:
    """The bar of the ring test at `chance`."""
    return bar_over_median(len(RING), RING_RANK, chance)


def _ring_test(power: np.ndarray, v: np.ndarray, u: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """For each candidate the RING_RANK-th smallest power of the 8 bins 3 away on a square round
    it. They are 3 apart from each other and from the candidate, so independent of it, and a
    wave's own lobe has died out by then while a broad hump of the scene has not."""
    values = []
    for dv, du in RING:
        cv, cu = _canon(v + dv, u + du, rows, cols)
        near_centre = np.maximum(np.abs(cv), cu) < SPACING
        values.append(np.where(near_centre, np.inf, power[np.mod(cv, rows), cu]))
    return np.sort(np.stack(values, axis=1), axis=1)[:, RING_RANK - 1]


def _origins(rows: int, cols: int) -> list[tuple[int, int]]:
    """The centre of the spectrum and its 8 copies at one picture size away."""
    return [(a * rows, b * cols) for a in (0, -1, 1) for b in (0, -1, 1)]


def _hann_kernel(delta: np.ndarray) -> np.ndarray:
    """The Hann window's response to a wave `delta` bins from the centre of a bin, as a share
    of its response on the bin: sinc(delta) / (1 - delta^2)."""
    d = np.asarray(delta, dtype=float)
    return np.abs(np.sinc(d) / (1.0 - d * d))


def _offset(side_up: np.ndarray, centre: np.ndarray, side_down: np.ndarray) -> np.ndarray:
    """Where between bins a Hann-windowed wave lies, from the amplitudes of the bin and its two
    neighbours: delta = (2a - 1) / (a + 1), a the larger neighbour over the bin, signed towards
    that neighbour. Exact for a lone wave without noise."""
    up = side_up >= side_down
    ratio = np.where(up, side_up, side_down) / np.maximum(centre, 1e-300)
    ratio = np.clip(ratio, 0.0, 1.0)
    delta = (2 * ratio - 1) / (ratio + 1)
    return np.where(up, delta, -delta)


def _signed(v: np.ndarray, rows: int) -> np.ndarray:
    return np.where(v > (rows - 1) // 2, v - rows, v)


@dataclass(frozen=True)
class _Spectrum:
    """The windowed spectrum of one picture and the floor under it, which a search of the whole
    picture and the description of a pattern both need."""

    rows: int
    cols: int
    holes: float
    bins: int
    data: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    s1: float
    s2: float
    power: np.ndarray = field(repr=False)
    floor_median: np.ndarray = field(repr=False)
    least: int
    independent: int
    blocks: int


def _spectrum(luma: np.ndarray, invalid: np.ndarray) -> _Spectrum | Waves:
    """The spectrum and floor of a picture, `luma` in file units with `invalid` marking pixels to
    leave out; or the `Waves` that says why there is no floor.

    A picture of constant brightness, with fewer than MIN_INDEPENDENT independent bins, or one
    with more than MAX_HOLES of its pixels invalid, gets no floor and so no patterns.
    """
    rows, cols = luma.shape
    holes = float(np.mean(invalid)) if invalid.size else 0.0
    bins = rows * (cols // 2 + 1)
    if rows < 8 or cols < 8:
        return _empty(rows, cols, "fewer than 8 pixels across", holes, bins)
    valid = ~invalid & np.isfinite(luma)
    wy, wx = _hann(rows), _hann(cols)
    weight = (wy[:, None] * wx[None, :]) * valid
    s1 = float(weight.sum())
    if s1 <= 0:
        return _empty(rows, cols, "no valid pixel", holes, bins)
    s2 = float((weight * weight).sum())
    data = np.where(valid, luma, 0.0)
    mean = float((weight * data).sum() / s1)
    spectrum = np.fft.rfft2(weight * (data - mean))
    power = spectrum.real**2 + spectrum.imag**2
    if not np.any(power > 0):
        return _empty(rows, cols, "the picture does not vary", holes, bins)

    medians, centre_v, centre_u, least, independent, blocks = _floor_blocks(power, rows, cols)
    if independent < MIN_INDEPENDENT or least < 8:
        return _empty(rows, cols, "too few bins for a floor", holes, bins)
    if not np.any(medians > 0):
        return _empty(rows, cols, "the picture does not vary", holes, bins)
    floor_median = _floor_median(medians, centre_v, centre_u, rows, cols)
    return _Spectrum(
        rows, cols, holes, bins, data, valid, s1, s2, power, floor_median, least, independent,
        blocks,
    )  # fmt: skip


def _find_whole(
    luma: np.ndarray,
    invalid: np.ndarray,
    white: float,
    keep_spectrum: bool = True,
    false_rate: float = FALSE_RATE,
    quarters: bool = True,
    trend: bool = True,
) -> Waves:
    """The patterns that run across the whole of a picture, `luma` in file units with `invalid`
    marking pixels to leave out. `false_rate` is the chance of a false pattern in a picture of
    white noise, `quarters` says whether each pattern is measured again in the four quarters and
    `trend` whether the line test may also judge a candidate against the trend of its line.
    """
    spec = _spectrum(luma, invalid)
    if isinstance(spec, Waves):
        return spec
    return _find_in(spec, keep_spectrum, false_rate, quarters, trend)


def _find_in(
    spec: _Spectrum,
    keep_spectrum: bool = True,
    false_rate: float = FALSE_RATE,
    quarters: bool = True,
    trend: bool = True,
    list_cap: int = MAX_LISTED,
) -> Waves:
    """The patterns of a spectrum (see `_find_whole`); `list_cap` is how many are described."""
    rows, cols, holes = spec.rows, spec.cols, spec.holes
    data, valid, s1, s2 = spec.data, spec.valid, spec.s1, spec.s2
    power, floor_median = spec.power, spec.floor_median
    least, independent, blocks = spec.least, spec.independent, spec.blocks
    half = cols // 2 + 1
    v_all = _signed(np.arange(rows), rows)
    radius2 = v_all[:, None] ** 2 + np.arange(half)[None, :] ** 2
    inside = radius2 >= MIN_RADIUS**2
    # The mirror halves of the columns that are their own mirror hold the same bins twice.
    own = np.zeros(half, dtype=bool)
    own[0] = True
    if cols % 2 == 0:
        own[-1] = True
    # (With an even height the row at -rows / 2 has no twin: it is its own mirror image.)
    inside &= ~(own[None, :] & (v_all[:, None] < 0) & (v_all[:, None] >= -((rows - 1) // 2)))
    tested = int(inside.sum())

    n_block = least
    bar_first = bar_over_median(n_block, (n_block + 1) // 2, false_rate / max(tested, 1))
    over = (power > bar_first * floor_median) & inside
    cv_i, cu_i = np.nonzero(over)
    candidates = int(cv_i.size)
    cv = v_all[cv_i]
    cu = cu_i.astype(np.int64)
    cp = power[cv_i, cu_i]

    shares = _law_shares(power, floor_median, inside)
    log_spectrum = None
    if keep_spectrum:
        log_spectrum = np.log10(np.maximum(power, 1e-300)).astype(np.float32)
    floor_typical = float(np.median(floor_median[inside]) / math.log(2))

    patterns: tuple[Pattern, ...] = ()
    humps: tuple[Hump, ...] = ()
    merged = 0
    count = 0
    bar_second = None
    passed_at = rejected_at = np.zeros((0, 2))
    rejected_streak = np.zeros(0, dtype=bool)
    turned_count = 0
    turned: tuple[Hump, ...] = ()
    if candidates:
        keep = _local_maxima(cv, cu, cp, rows, cols)
        keep &= _above_neighbours(power, cv, cu, cp, rows, cols)
        cv, cu, cp = cv[keep], cu[keep], cp[keep]
        merged = int(cv.size)
        chance = _line_chance(false_rate, merged, candidates)
        bar_second = _line_bars(chance).bins[8]
        here = floor_median[np.mod(cv, rows), cu]
        on_line = np.ones(cv.size, dtype=bool)
        reference = np.full(cv.size, np.inf)
        for origin in _origins(rows, cols):
            ok, ref = _line_verdict(power, cv, cu, cp, here, rows, cols, origin, chance, trend)
            on_line &= ok
            worse = cp / np.maximum(ref, 1e-300) < cp / np.maximum(reference, 1e-300)
            reference = np.where(worse | ~np.isfinite(reference), ref, reference)
        bar_ring = _ring_bar(chance)
        narrow = cp > bar_ring * _ring_test(power, cv, cu, rows, cols)
        passed = on_line & narrow
        humps = _humps(cv, cu, cp, floor_median, on_line, narrow, passed, rows, cols)
        away = narrow & ~on_line
        turned_count = int(away.sum())
        turned = _turned_away(cv, cu, cp, floor_median, away, rows, cols)
        rejected_at = np.stack([cu[~passed] / cols, cv[~passed] / rows], axis=1)
        rejected_streak = ~on_line[~passed]
        cv, cu, cp = cv[passed], cu[passed], cp[passed]
        reference = reference[passed]
        count = int(cv.size)
        passed_at = np.stack([cu / cols, cv / rows], axis=1)
        if count:
            order = np.argsort(-(cp / floor_median[np.mod(cv, rows), cu]), kind="stable")
            crowded = _crowded(*_between_bins(power, cv, cu, rows, cols)[:2], rows, cols)
            crowded = crowded[order[:list_cap]]
            order = order[:list_cap]
            patterns = _describe(
                power, floor_median, cv[order], cu[order], reference[order], data, valid,
                s1, s2, rows, cols, quarters, crowded,
            )  # fmt: skip
    return Waves(
        rows, cols, patterns, count, tested, independent, blocks, least, bar_first, bar_second,
        candidates, merged, holes, shares[0], shares[1], shares[2], shares[3], shares[4],
        floor_typical, log_spectrum, humps, None,
        passed_at=passed_at, rejected_at=rejected_at, rejected_streak=rejected_streak,
        turned_away_count=turned_count, turned_away=turned,
    )  # fmt: skip


def _law_shares(
    power: np.ndarray, floor_median: np.ndarray, inside: np.ndarray
) -> tuple[float | None, float, float | None, float, int]:
    """Among the independent bins, the share over 3 and the share under 0.25 of the floor's mean,
    and the shares an exponential law gives, e^-3 and 1 - e^-0.25."""
    ratio = power[::SPACING, ::SPACING] / (floor_median[::SPACING, ::SPACING] / math.log(2))
    chosen = inside[::SPACING, ::SPACING]
    if not np.any(chosen):
        return None, math.exp(-3), None, 1 - math.exp(-0.25), 0
    r = ratio[chosen]
    return (
        float(np.mean(r > 3)),
        math.exp(-3),
        float(np.mean(r < 0.25)),
        1 - math.exp(-0.25),
        int(r.size),
    )


QUARTER_NAMES = ("top left", "top right", "bottom left", "bottom right")


def _phasors(
    block: np.ndarray,
    weight: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
) -> np.ndarray:
    """The windowed sum of `block` against a wave at each (fx, fy), the origin at the centre of
    the picture, as complex numbers."""
    k = fx.size
    ex = np.exp(-2j * np.pi * xs[:, None] * fx[None, :])
    ey = np.exp(-2j * np.pi * ys[:, None] * fy[None, :])
    t = (weight * block) @ np.concatenate([ex.real, ex.imag], axis=1)
    return np.sum(ey * (t[:, :k] + 1j * t[:, k:]), axis=0)


MIRROR_NOTE = "too near half a cycle per pixel for a quarter to tell the wave from its mirror image"
CROWD_NOTE = (
    f"another pattern lies within {CROWD_BINS:g} bins of it, which a quarter cannot tell apart "
    "from it"
)


def _unmeasured(note: str) -> tuple[Quarter, ...]:
    return tuple(Quarter(name, None, None, None, False, note) for name in QUARTER_NAMES)


def _quarters(
    data: np.ndarray,
    valid: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    noise_density: np.ndarray,
    exact: np.ndarray | None = None,
    crowded: np.ndarray | None = None,
) -> list[tuple[Quarter, ...]]:
    """Each pattern measured again in the four quarters of the picture.

    A quarter's complex amplitude is the Hann-weighted sum of its pixels against the wave at the
    pattern's frequency, with the origin at the centre of the picture, so that a wave that runs
    across the whole frame has the same phase in all four. The quarter also looks for its own
    frequency, half a bin of the quarter either side, and takes its amplitude there, so that a
    frequency the whole picture got slightly wrong does not lower it. `noise_density` is the
    power the floor gives per unit of squared window, so that each quarter's own scatter is known.
    A pattern near its own mirror image (and one `exact`ly on a bin that is its own mirror image,
    which keeps its frequency) is measured by the fit of a real wave instead.
    """
    rows, cols = data.shape
    k = fx.size
    on_bin = np.zeros(k, dtype=bool) if exact is None else exact
    gap_u, gap_v = _mirror_gap(fx, fy, rows, cols)
    blurred = (gap_u <= QUARTER_BLUR_BINS) & (gap_v <= QUARTER_BLUR_BINS) & ~on_bin
    near = _near_mirror(fx, fy, rows, cols, 2 * MIRROR_BINS)
    row_cut, col_cut = rows // 2, cols // 2
    spans = (
        (slice(0, row_cut), slice(0, col_cut)),
        (slice(0, row_cut), slice(col_cut, cols)),
        (slice(row_cut, rows), slice(0, col_cut)),
        (slice(row_cut, rows), slice(col_cut, cols)),
    )
    xs = np.arange(cols) - (cols - 1) / 2
    ys = np.arange(rows) - (rows - 1) / 2
    # per quarter and pattern: amplitude at the quarter's own frequency, its scatter, the phase
    # at the picture's frequency, and the frequency offsets in bins of the quarter
    measured: list[list[tuple[float, float, float, float, float] | None]] = [[] for _ in range(k)]
    for ry, rx in spans:
        block = data[ry][:, rx]
        ok = valid[ry][:, rx]
        n_y, n_x = block.shape
        w = (_hann(n_y)[:, None] * _hann(n_x)[None, :]) * ok
        s1 = float(w.sum())
        s2 = float((w * w).sum())
        if s1 <= 0:
            for j in range(k):
                measured[j].append(None)
            continue
        z = np.where(ok, block, 0.0)
        z = z - float((w * z).sum() / s1)
        sep = (_hann(n_y), _hann(n_x)) if bool(ok.all()) else None
        qx, qy = xs[rx], ys[ry]
        c0 = _phasors(z, w, qx, qy, fx, fy)
        step = QUARTER_STEP
        cxm = np.abs(_phasors(z, w, qx, qy, fx - step / n_x, fy))
        cxp = np.abs(_phasors(z, w, qx, qy, fx + step / n_x, fy))
        cym = np.abs(_phasors(z, w, qx, qy, fx, fy - step / n_y))
        cyp = np.abs(_phasors(z, w, qx, qy, fx, fy + step / n_y))
        b = np.abs(c0)
        dx = _parabola(cxm, b, cxp) * step
        dy = _parabola(cym, b, cyp) * step
        best = np.abs(_phasors(z, w, qx, qy, fx + dx / n_x, fy + dy / n_y))
        amp = 2 * best / s1
        spread = np.sqrt(2 * noise_density * s2) / s1
        clean = np.sqrt(np.maximum(amp**2 - 2 * spread**2, 0.0))
        phase = np.angle(c0)
        if near.any():
            idx = np.nonzero(near)[0]
            gx, gy = fx[idx], fy[idx]
            sx, sy = gx.copy(), gy.copy()
            free = ~on_bin[idx]
            if free.any():
                # small steps: a quarter's two tops are closer together than half a bin
                sx[free], sy[free] = _search(
                    z, w, sep, qx, qy, gx[free], gy[free], n_x, n_y, s1, QUARTER_NEAR_STEP
                )
            got, scatter, trace, _ = _fit_wave(
                z, w, sep, qx, qy, sx, sy, s1, s2, noise_density[idx]
            )
            # the phase is taken at the whole picture's frequency, as for any other pattern
            turn = _fit_wave(z, w, sep, qx, qy, gx, gy, s1, s2, noise_density[idx])[3]
            clean, spread, phase = clean.copy(), spread.copy(), phase.copy()
            dx, dy = dx.copy(), dy.copy()
            clean[idx] = np.sqrt(np.maximum(got**2 - trace, 0.0))
            spread[idx], phase[idx] = scatter, turn
            dx[idx], dy[idx] = (sx - gx) * n_x, (sy - gy) * n_y
        cycles = n_x * np.abs(fx) + n_y * np.abs(fy)
        for j in range(k):
            if cycles[j] < MIN_QUARTER_CYCLES:
                measured[j].append(None)
                continue
            measured[j].append(
                (float(clean[j]), float(spread[j]), float(phase[j]), float(dx[j]), float(dy[j]))
            )
    out: list[tuple[Quarter, ...]] = []
    for j in range(k):
        got = measured[j]
        if any(g is None for g in got):
            out.append(_unmeasured("fewer than 3 cycles of the pattern across the quarter"))
            continue
        if blurred[j]:
            out.append(_unmeasured(MIRROR_NOTE))
            continue
        if crowded is not None and crowded[j]:
            out.append(_unmeasured(CROWD_NOTE))
            continue
        rows_j = [g for g in got if g is not None]
        reference = float(np.median([g[0] for g in rows_j]))
        phasors = np.array([g[0] * np.exp(1j * g[2]) for g in rows_j])
        mean_phase = float(np.angle(phasors.sum())) if np.any(np.abs(phasors) > 0) else 0.0
        quarters = []
        for name, (clean, spread, phase, dx, dy) in zip(QUARTER_NAMES, rows_j, strict=True):
            amp_ok = abs(clean - reference) <= HOLD_AMPLITUDE * reference + 3 * spread
            off = max(abs(dx), abs(dy))
            room = HOLD_FREQUENCY + 2 * spread / max(clean, spread, 1e-300)
            freq_ok = off <= room
            turn = (phase - mean_phase + math.pi) % (2 * math.pi) - math.pi
            slack = HOLD_PHASE + min(3 * spread / max(clean, spread, 1e-300), math.pi)
            phase_ok = abs(turn) <= slack
            if not amp_ok:
                note = (
                    f"amplitude {clean:.3g} here against {reference:.3g} as the middle one of "
                    "the four quarters"
                )
            elif not freq_ok:
                note = (
                    f"its frequency here is {off:.2f} bins of the quarter from the whole "
                    "picture's, more than a wave that is the same everywhere allows"
                )
            elif not phase_ok:
                note = f"phase differs from the other quarters by {abs(turn):.2f} rad"
            else:
                note = "amplitude, frequency and phase hold"
            quarters.append(
                Quarter(name, clean, spread, phase, amp_ok and freq_ok and phase_ok, note)
            )
        out.append(tuple(quarters))
    return out


def _wrap(f: np.ndarray) -> np.ndarray:
    """A frequency brought to -1/2 < f <= 1/2: sampling cannot tell f from f + 1."""
    return f - np.ceil(f - 0.5)


def _fold(fx: np.ndarray, fy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frequency of a wave in its one standard form: both parts within half a cycle per
    pixel, the wave and its mirror image taken as one with fx > 0 (or fx = 0 and fy >= 0), and at
    exactly half a cycle across, where the wave and its mirror image are the same samples,
    fy >= 0."""
    fx, fy = _wrap(np.asarray(fx, dtype=float)), _wrap(np.asarray(fy, dtype=float))
    flip = (fx < 0) | ((fx == 0) & (fy < 0))
    fx, fy = np.where(flip, -fx, fx), np.where(flip, -fy, fy)
    fx, fy = np.where(fx < -0.5 + 1e-12, 0.5, fx), np.where(fy < -0.5 + 1e-12, 0.5, fy)
    fy = np.where(np.abs(fx - 0.5) < 1e-9, np.abs(fy), fy)
    return fx + 0.0, fy + 0.0


def _mirror_gap(
    fx: np.ndarray, fy: np.ndarray, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bins between a wave and its mirror image (-f) along each axis, folded by the sampling."""
    gu, gv = 2 * fx * cols, 2 * fy * rows
    gu, gv = gu - cols * np.round(gu / cols), gv - rows * np.round(gv / rows)
    return np.abs(gu), np.abs(gv)


def _near_mirror(
    fx: np.ndarray, fy: np.ndarray, rows: int, cols: int, bins: float = MIRROR_BINS
) -> np.ndarray:
    gu, gv = _mirror_gap(fx, fy, rows, cols)
    return (gu <= bins) & (gv <= bins)


Separable = tuple[np.ndarray, np.ndarray] | None


def _window_phasors(
    weight: np.ndarray, sep: Separable, xs: np.ndarray, ys: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, power: int,
) -> np.ndarray:  # fmt: skip
    """The windowed sum of the window's own `power` against a wave at each (fx, fy). A window
    that is a product of a column part and a row part (no pixel left out) gives it from two
    short sums."""
    if sep is None:
        return _phasors(np.ones_like(weight), weight**power, xs, ys, fx, fy)
    wy, wx = sep
    ex = (wx**power)[:, None] * np.exp(-2j * np.pi * xs[:, None] * fx[None, :])
    ey = (wy**power)[:, None] * np.exp(-2j * np.pi * ys[:, None] * fy[None, :])
    return ex.sum(axis=0) * ey.sum(axis=0)


def _normal_equations(
    z: np.ndarray, weight: np.ndarray, sep: Separable, xs: np.ndarray, ys: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, s1: float,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The windowed least squares of z on cos and sin of a wave at each (fx, fy): the 2 x 2
    matrix M and the right side r. The wave's mirror image is in M, so that a wave that overlaps
    it is fitted as one real wave."""
    p = _phasors(z, weight, xs, ys, fx, fy)
    q = _window_phasors(weight, sep, xs, ys, 2 * fx, 2 * fy, 1)
    m = np.empty((fx.size, 2, 2))
    m[:, 0, 0] = (s1 + q.real) / 2
    m[:, 1, 1] = (s1 - q.real) / 2
    m[:, 0, 1] = m[:, 1, 0] = -q.imag / 2
    return m, np.stack([p.real, -p.imag], axis=1)


def _solve(m: np.ndarray, r: np.ndarray, s1: float) -> tuple[np.ndarray, np.ndarray]:
    """The fit (a, b) of a cos + b sin from M and r, and the pseudo-inverse of M: a direction
    that the window cannot tell from the other is dropped, not divided by nearly zero."""
    values, vectors = np.linalg.eigh(m)
    keep = values > FIT_TOLERANCE * s1
    inverse = np.where(keep, 1.0 / np.where(keep, values, 1.0), 0.0)
    pinv = (vectors * inverse[:, None, :]) @ vectors.transpose(0, 2, 1)
    return np.einsum("kij,kj->ki", pinv, r), pinv


def _fit_wave(
    z: np.ndarray, weight: np.ndarray, sep: Separable, xs: np.ndarray, ys: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, s1: float, s2: float, noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """A real wave fitted at each (fx, fy): its amplitude, the scatter of the amplitude from
    noise of variance `noise` per pixel, the noise's share in the squared amplitude (the trace of
    the covariance) and the phase (the angle of a - i b)."""
    m, r = _normal_equations(z, weight, sep, xs, ys, fx, fy, s1)
    coef, pinv = _solve(m, r, s1)
    q2 = _window_phasors(weight, sep, xs, ys, 2 * fx, 2 * fy, 2)
    n = np.empty_like(m)
    n[:, 0, 0] = (s2 + q2.real) / 2
    n[:, 1, 1] = (s2 - q2.real) / 2
    n[:, 0, 1] = n[:, 1, 0] = -q2.imag / 2
    cov = noise[:, None, None] * (pinv @ n @ pinv.transpose(0, 2, 1))
    amplitude = np.hypot(coef[:, 0], coef[:, 1])
    direction = np.where(
        amplitude[:, None] > 0, coef / np.maximum(amplitude, 1e-300)[:, None], [[1.0, 0.0]]
    )
    scatter = np.sqrt(np.maximum(np.einsum("ki,kij,kj->k", direction, cov, direction), 0.0))
    trace = np.trace(cov, axis1=1, axis2=2)
    return amplitude, scatter, trace, np.arctan2(-coef[:, 1], coef[:, 0])


def _search(
    z: np.ndarray, weight: np.ndarray, sep: Separable, xs: np.ndarray, ys: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, n_x: int, n_y: int, s1: float, step: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The frequency near (fx, fy) at which a real wave explains the most of the windowed picture:
    the best of the points up to SCAN_STEPS steps of `step` of a bin (of n_x, n_y bins) either
    way, then parabolas through values `step` either side, the step halving SEARCH_STEPS times."""
    k = fx.size
    reach = np.arange(-SCAN_STEPS, SCAN_STEPS + 1) * step
    ox, oy = np.meshgrid(reach, reach)
    ox, oy = ox.ravel()[:, None], oy.ravel()[:, None]
    m, r = _normal_equations(
        z, weight, sep, xs, ys,
        (fx[None, :] + ox / n_x).ravel(), (fy[None, :] + oy / n_y).ravel(), s1,
    )  # fmt: skip
    coef, _ = _solve(m, r, s1)
    best = np.argmax(np.sum(coef * r, axis=1).reshape(ox.size, k), axis=0)
    fx, fy = fx + ox[best, 0] / n_x, fy + oy[best, 0] / n_y
    for _ in range(SEARCH_STEPS):
        sx, sy = step / n_x, step / n_y
        gx = np.concatenate([fx, fx - sx, fx + sx, fx, fx])
        gy = np.concatenate([fy, fy, fy, fy - sy, fy + sy])
        m, r = _normal_equations(z, weight, sep, xs, ys, gx, gy, s1)
        coef, _ = _solve(m, r, s1)
        mid, left, right, down, up = np.sum(coef * r, axis=1).reshape(5, k)
        fx = fx + _parabola(left, mid, right) * sx
        fy = fy + _parabola(down, mid, up) * sy
        step /= 2
    return fx, fy


def _parabola(left: np.ndarray, centre: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Where the top of a parabola through three equally spaced values lies, in steps from the
    middle one, held within one step either way."""
    bend = left - 2 * centre + right
    shift = np.where(bend < 0, 0.5 * (left - right) / np.where(bend < 0, bend, -1.0), 0.0)
    return np.clip(shift, -1.0, 1.0)


def _direction(fx: float, fy: float) -> float:
    """The angle in degrees between the way the brightness changes and the horizontal axis, in
    (-90, 90], y pointing down."""
    angle = math.degrees(math.atan2(fy, fx))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle + 0.0


def _between_bins(
    power: np.ndarray, v: np.ndarray, u: np.ndarray, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The frequencies (fx, fy, cycles per pixel) of the waves whose peak bins are (v, u), from
    the amplitudes of each bin and its neighbours (see _offset), and the two offsets in bins."""
    amp = np.sqrt(power)
    at_v = _gather(amp, v, u, rows, cols)
    delta_v = _offset(_gather(amp, v + 1, u, rows, cols), at_v, _gather(amp, v - 1, u, rows, cols))
    delta_u = _offset(_gather(amp, v, u + 1, rows, cols), at_v, _gather(amp, v, u - 1, rows, cols))
    return (u + delta_u) / cols, (v + delta_v) / rows, delta_u, delta_v


def _multiples(
    fx: np.ndarray, fy: np.ndarray, rows: int, cols: int
) -> tuple[list[int | None], list[int | None]]:
    """For each pattern the number (position + 1) of the slowest one that it is a multiple of, if
    any, and the order of the multiple."""
    k = fx.size
    radius = np.hypot(fx, fy)
    multiple_of: list[int | None] = [None] * k
    order_of: list[int | None] = [None] * k
    for j in range(k):
        best: tuple[float, int, int] | None = None
        for i in range(k):
            if i == j or radius[i] >= radius[j]:
                continue
            for m in range(2, 9):
                for sign in (1, -1):
                    gap = math.hypot(
                        (fx[j] - sign * m * fx[i]) * cols, (fy[j] - sign * m * fy[i]) * rows
                    )
                    if gap <= MULTIPLE_TOLERANCE + 0.1 * m and (
                        best is None or radius[i] < best[0]
                    ):
                        best = (float(radius[i]), i, m)
        if best is not None:
            multiple_of[j], order_of[j] = best[1] + 1, best[2]
    return multiple_of, order_of


def _linked(patterns: list[Pattern], rows: int, cols: int) -> list[Pattern]:
    """The patterns, ranked by their place in the list, with each one's multiples found again
    among them all."""
    ranked = [replace(p, rank=i + 1) for i, p in enumerate(patterns)]
    fx = np.array([p.fx for p in ranked])
    fy = np.array([p.fy for p in ranked])
    multiple_of, order_of = _multiples(fx, fy, rows, cols)
    return [
        replace(
            p,
            multiple_of=multiple_of[j],
            multiple_order=order_of[j],
            multiples=tuple(i + 1 for i in range(len(ranked)) if multiple_of[i] == j + 1),
        )
        for j, p in enumerate(ranked)
    ]


def _describe(
    power: np.ndarray,
    floor_median: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    reference: np.ndarray,
    data: np.ndarray,
    valid: np.ndarray,
    s1: float,
    s2: float,
    rows: int,
    cols: int,
    with_quarters: bool = True,
    crowded: np.ndarray | None = None,
) -> tuple[Pattern, ...]:
    """The listed patterns, strongest first, from the bins that passed both tests."""
    fx, fy, delta_u, delta_v = _between_bins(power, v, u, rows, cols)
    floor_here = floor_median[np.mod(v, rows), u] / math.log(2)
    peak = power[np.mod(v, rows), u]
    loss = _hann_kernel(delta_u) * _hann_kernel(delta_v)
    amplitude = 2 * np.sqrt(peak) / (s1 * loss)
    spread = np.sqrt(2 * floor_here) / s1
    exact = np.zeros(v.size, dtype=bool)
    near = _near_mirror(fx, fy, rows, cols)
    if near.any():
        fx, fy, amplitude, spread, exact = _refit_near(
            near, data, valid, v, u, fx, fy, amplitude, spread, floor_here, s1, s2
        )
    quarters = (
        _quarters(data, valid, fx, fy, floor_here / s2, exact, crowded)
        if with_quarters
        else [()] * v.size
    )

    k = v.size
    radius = np.hypot(fx, fy)
    multiple_of, order_of = _multiples(fx, fy, rows, cols)
    patterns = []
    for j in range(k):
        direction = _direction(float(fx[j]), float(fy[j]))
        axis = None
        if abs(direction) <= AXIS_TOLERANCE:
            axis = "x"
        elif abs(abs(direction) - 90) <= AXIS_TOLERANCE:
            axis = "y"
        scene, why = _verdict(quarters[j], axis) if with_quarters else (False, "")
        patterns.append(
            Pattern(
                j + 1, float(fx[j]), float(fy[j]), 1 / float(radius[j]),
                None if abs(fx[j]) * cols < NO_PERIOD_BINS else 1 / abs(float(fx[j])),
                None if abs(fy[j]) * rows < NO_PERIOD_BINS else 1 / abs(float(fy[j])),
                direction, axis, float(amplitude[j]), float(spread[j]),
                float(peak[j] / floor_here[j]),
                float(peak[j] / (reference[j] / math.log(2))),
                multiple_of[j], order_of[j],
                tuple(i + 1 for i in range(k) if multiple_of[i] == j + 1),
                quarters[j], scene, why,
            )
        )  # fmt: skip
    return tuple(patterns)


def _refit_near(
    near: np.ndarray, data: np.ndarray, valid: np.ndarray, v: np.ndarray, u: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, amplitude: np.ndarray, spread: np.ndarray,
    floor_here: np.ndarray, s1: float, s2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The frequency, amplitude and scatter of the patterns that overlap their own mirror image,
    from a fit of one real wave to the windowed picture (see the module text). The frequency is
    searched near the bin; one that comes out within SNAP_BINS of a bin that is its own mirror
    image is put exactly on it. Also returns which patterns sit exactly on such a bin."""
    rows, cols = data.shape
    idx = np.nonzero(near)[0]
    on_bin = (np.mod(2 * v[idx], rows) == 0) & (np.mod(2 * u[idx], cols) == 0)
    gx, gy = u[idx] / cols, v[idx] / rows
    wy, wx = _hann(rows), _hann(cols)
    weight = (wy[:, None] * wx[None, :]) * valid
    sep = (wy, wx) if bool(valid.all()) else None
    z = data - float((weight * data).sum() / s1)
    xs, ys = np.arange(cols) - (cols - 1) / 2, np.arange(rows) - (rows - 1) / 2
    # The fit is the same either side of a point that is its own mirror image, with a valley on
    # it when the wave is a quarter bin off, so the search of a wave on such a bin starts a
    # quarter bin off it with small steps, where the others start on their bin with half-bin ones.
    for chosen, shift, step in ((on_bin, 0.25, 0.125), (~on_bin, 0.0, 0.5)):
        if chosen.any():
            gx[chosen], gy[chosen] = _search(
                z, weight, sep, xs, ys, gx[chosen] + shift / cols, gy[chosen] + shift / rows,
                cols, rows, s1, step,
            )  # fmt: skip
    # A wave that the fit cannot tell from one at 0 or half a cycle per pixel, which is its own
    # mirror image, is at it: on a bin where one lies, or between bins for an odd size.
    own_x, own_y = np.round(2 * gx) / 2, np.round(2 * gy) / 2
    snap = (np.abs(gx - own_x) * cols <= SNAP_BINS) & (np.abs(gy - own_y) * rows <= SNAP_BINS)
    gx, gy = np.where(snap, own_x, gx), np.where(snap, own_y, gy)
    got, scatter, _, _ = _fit_wave(z, weight, sep, xs, ys, gx, gy, s1, s2, floor_here[idx] / s2)
    fx, fy, amplitude, spread = fx.copy(), fy.copy(), amplitude.copy(), spread.copy()
    fx[idx], fy[idx] = _fold(gx, gy)
    amplitude[idx], spread[idx] = got, scatter
    exact = np.zeros(fx.size, dtype=bool)
    exact[idx] = snap
    return fx, fy, amplitude, spread, exact


def _fit_in(
    spec: _Spectrum, fx: np.ndarray, fy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One real wave fitted to the windowed picture at each (fx, fy): its amplitude, the scatter
    of that from the noise floor alone, the floor's mean there and the height the picture itself
    has over it."""
    rows, cols = spec.rows, spec.cols
    v, u = _canon(
        np.rint(fy * rows).astype(np.int64), np.rint(fx * cols).astype(np.int64), rows, cols
    )
    floor_here = spec.floor_median[np.mod(v, rows), u] / math.log(2)
    plain = spec.power[np.mod(v, rows), u] / floor_here
    wy, wx = _hann(rows), _hann(cols)
    weight = (wy[:, None] * wx[None, :]) * spec.valid
    sep = (wy, wx) if bool(spec.valid.all()) else None
    z = spec.data - float((weight * spec.data).sum() / spec.s1)
    xs, ys = np.arange(cols) - (cols - 1) / 2, np.arange(rows) - (rows - 1) / 2
    amplitude, spread, _, _ = _fit_wave(
        z, weight, sep, xs, ys, fx, fy, spec.s1, spec.s2, floor_here / spec.s2
    )
    return amplitude, spread, floor_here, plain


def _describe_in(spec: _Spectrum, found: tuple[Pattern, ...]) -> tuple[Pattern, ...]:
    """The patterns that the second pass found, measured in the picture itself: the frequency is
    the second pass's, but the amplitude is the fit of one real wave to the windowed picture at
    that frequency, its scatter and the four quarters come from the picture's own floor, and its
    height is what the picture itself has there (the first pass left it out, under its bar or by
    the line test).

    The scatter is that of the noise floor alone: the scene's own power at that place adds to the
    amplitude and is not in it (a planted 4.5 was measured from 3.7 to 5.4 with a scatter of 0.2).

    The levelled and limited picture has the pattern's frequency and not its amplitude: the limit
    takes some of a wave's power in the places where the scene is loud, and the levelling scales
    each ring by its own median. Whether the pattern runs evenly is said only where a quarter
    shows it: where the scene is as strong as the wave a quarter's amplitude is within its own
    scatter and holds for any wave, which is no evidence (QUARTER_SNR)."""
    fx = np.array([p.fx for p in found])
    fy = np.array([p.fy for p in found])
    rows, cols = spec.rows, spec.cols
    amplitude, spread, floor_here, plain = _fit_in(spec, fx, fy)
    own = (np.abs(2 * fx - np.round(2 * fx)) < 1e-9) & (np.abs(2 * fy - np.round(2 * fy)) < 1e-9)
    quarters = _quarters(
        spec.data, spec.valid, fx, fy, floor_here / spec.s2, own, _crowded(fx, fy, rows, cols)
    )
    out = []
    for j, p in enumerate(found):
        even, why = _verdict(quarters[j], p.along_axis)
        weak = [
            q
            for q in quarters[j]
            if q.amplitude is not None and q.amplitude < QUARTER_SNR * (q.spread or 0.0)
        ]
        if even and weak:
            even, why = (
                None,
                (
                    f"in the {', '.join(q.name for q in weak)} quarter "
                    f"the amplitude is under {QUARTER_SNR:g} of its own scatters, as the scene's "
                    "power at this place is as strong as the pattern, so the quarters cannot "
                    "show whether it runs evenly"
                ),
            )
        out.append(
            replace(
                p,
                amplitude=float(amplitude[j]),
                amplitude_spread=float(spread[j]),
                quarters=quarters[j],
                even_over_the_picture=even,
                why=f"found by the second pass, which holds the scene's loud places down; {why}",
                found_by=QUIET,
                plain_height=float(plain[j]),
            )
        )
    return tuple(out)


def _verdict(quarters: tuple[Quarter, ...], axis: str | None) -> tuple[bool | None, str]:
    """Whether a pattern runs evenly over the whole picture, and why; None when the quarters
    cannot judge it, as that is no evidence that it does not."""
    if any(q.amplitude is None for q in quarters):
        return None, (
            f"its quarters cannot show it running across the whole frame: {quarters[0].note}"
        )
    failed = [q for q in quarters if not q.holds]
    if failed:
        names = ", ".join(q.name for q in failed)
        amplitudes = ", ".join(f"{q.amplitude:.3g}" for q in quarters)
        return False, (
            f"it does not hold in the {names} quarter{'s' if len(failed) > 1 else ''} "
            f"({failed[0].note}; amplitudes in the four quarters {amplitudes}), as a pattern of "
            "part of the scene does"
        )
    where = {"x": " along the horizontal axis", "y": " along the vertical axis"}.get(axis or "", "")
    return True, (
        f"same amplitude and phase in all four quarters{where}: it runs evenly over the whole "
        "picture, as a machine pattern does, and so do tiles, rows of text and fabric seen "
        "square on"
    )


def _in_levels(image: WorkingImage) -> float | None:
    return None if (image.white_assumed and image.above_white) else 255 / image.white


def analyze_waves(image: WorkingImage) -> Waves:
    """The patterns of a working image."""
    return find_waves(image.luma, image.invalid, image.white, clipped=image.at_low | image.at_high)


def _law_room(wanted: float, n: int, slack: float) -> float:
    return wanted * slack + 3 * math.sqrt(wanted * (1 - wanted) / n)


def _law_text(high: float, low: float, wanted_high: float, wanted_low: float, n: int) -> str:
    return (
        f"{high:.1%} of the {n} independent bins lie over 3 times the floor's mean; "
        f"{low:.1%} lie under a quarter of it; honest noise gives {wanted_high:.1%} and "
        f"{wanted_low:.1%}"
    )


def _quiet_law_holds(waves: Waves) -> bool:
    """Whether the second pass's bins follow the law its bars are made for."""
    if waves.quiet_share_high is None or waves.quiet_share_low is None or not waves.quiet_shares_n:
        return False
    n = waves.quiet_shares_n
    wanted_high, wanted_low = math.exp(-3), 1 - math.exp(-0.25)
    return abs(waves.quiet_share_high - wanted_high) <= _law_room(
        wanted_high, n, QUIET_LAW
    ) and abs(waves.quiet_share_low - wanted_low) <= _law_room(wanted_low, n, QUIET_LAW)


def _quiet_law_check(waves: Waves) -> Check | None:
    """The second pass's counterpart of `bins_follow_the_noise_law`, when that pass was searched.
    When it fails the second pass is not used: its bars are for exponential bins."""
    if not waves.quiet_ran or waves.quiet_share_high is None or waves.quiet_share_low is None:
        return None
    holds = _quiet_law_holds(waves)
    n = waves.quiet_shares_n
    return Check(
        "quiet_bins_follow_the_noise_law",
        holds,
        _law_text(
            waves.quiet_share_high, waves.quiet_share_low, math.exp(-3), 1 - math.exp(-0.25), n
        )
        + (
            f", allowed {QUIET_LAW:.0%} either way and 3 scatters, for the picture with the "
            "scene's loud places held down"
            if holds
            else f", allowed {QUIET_LAW:.0%} either way and 3 scatters: the bins of the picture "
            "with the scene's loud places held down do not follow the law the bars are made "
            "for here, so the second pass was not used and a pattern behind detail may be missed"
        ),
        waves.quiet_share_high,
    )


def _law_check(waves: Waves) -> Check:
    name = "bins_follow_the_noise_law"
    if waves.share_high is None or waves.share_low is None or waves.shares_n == 0:
        return Check(name, False, "no bin outside the slowest patterns to compare with the floor")
    n = waves.shares_n
    parts = []
    ok = True
    for label, seen, wanted in (
        ("over 3 times", waves.share_high, waves.share_high_wanted),
        ("under a quarter of", waves.share_low, waves.share_low_wanted),
    ):
        room = _law_room(wanted, n, LAW_SLACK)
        parts.append(f"{seen:.1%} of the {n} independent bins lie {label} the floor's mean")
        ok = ok and abs(seen - wanted) <= room
    return Check(
        name,
        ok,
        "; ".join(parts)
        + f"; honest noise gives {waves.share_high_wanted:.1%} and {waves.share_low_wanted:.1%}"
        f", allowed {LAW_SLACK:.0%} either way and 3 scatters. Beyond that the floor is "
        "not a noise floor here, the scene's own structure shows through it, and the count "
        "may take scene for pattern or miss a pattern",
        waves.share_high,
    )


def _turned_away_check(waves: Waves) -> Check:
    name = "no_strong_peak_turned_away"
    n = waves.turned_away_count
    if n == 0:
        return Check(
            name,
            True,
            "no narrow peak over the first bar was left out by the line test alone (this covers "
            "the search over the whole picture; a peak that the tiles or the second pass list as "
            "a pattern is not named here)",
            0.0,
        )
    named = "; ".join(
        f"period {h.period:.3g} px at {h.direction:.1f} degrees, {h.height:.3g} times the floor"
        for h in waves.turned_away
    )
    more = (
        f" (the strongest {len(waves.turned_away)} are named)" if n > len(waves.turned_away) else ""
    )
    return Check(
        name,
        False,
        f"{n} narrow peak{'s' if n > 1 else ''} over the first bar {'were' if n > 1 else 'was'} "
        f"left out by the line test alone{more}: {named}. The line test turns away the streak of "
        "a straight edge, and it turns away a real stripe that lies where such a streak is "
        "stronger, so a real stripe may be among them and the count may lack it. This covers "
        "the search over the whole picture: a peak that the tiles or the second pass list as "
        "a pattern is not named here",
        float(n),
    )


def periodic_reading(waves: Waves, image: WorkingImage) -> Result:
    """The reading `periodic_peaks`: how many patterns stand out of the picture's spectrum."""
    return waves_reading("periodic_peaks", waves, _in_levels(image))


def waves_reading(
    name: str,
    waves: Waves,
    factor: float | None,
    before: tuple[Check, ...] = (),
    blind_spots: tuple[str, ...] = BLIND_SPOTS,
) -> Result:
    """The reading `name` of the patterns `waves` found, `factor` turning its units into 8-bit
    levels (None when levels mean nothing) and `before` the checks that come first.

    The count is of patterns after neighbouring bins are merged, all of them, not only those
    listed. Its scatter from chance alone is that of a count whose mean is at most FALSE_RATE per
    picture of white noise, the square root of that. A picture with none has a value of 0 and
    passes: nothing stood out, which is the finding.
    """
    details: dict[str, Detail] = {
        "patterns": waves.count,
        "whole_picture_patterns": waves.whole_count,
        "part_of_picture_patterns": waves.count - waves.whole_count,
        "tile_size": waves.tile_size or None,
        "tiles": waves.tiles_total or None,
        "listed": len(waves.patterns),
        "list_cap": MAX_LISTED,
        "bins_tested": waves.bins,
        "independent_bins": waves.independent_bins,
        "floor_blocks": waves.block_count,
        "bins_in_the_smallest_block": waves.block_bins,
        "bar_first_test_over_floor_median": None
        if math.isnan(waves.bar_first)
        else waves.bar_first,
        "bar_line_test_over_neighbour_median": waves.bar_second,
        "false_patterns_allowed_per_picture": FALSE_RATE,
        "candidates_over_the_first_bar": waves.candidates,
        "candidates_after_merging": waves.merged,
        "invalid_share": waves.holes,
        "floor_mean_typical": waves.floor_mean_median,
        "in_8bit_factor": factor,
        "rule": (
            "a bin is a candidate when its power passes the median of its block of the spectrum "
            "by the bar that holds 0.01 false patterns per picture; neighbours within 2 bins "
            "merge; each candidate must also stand over the median of the bins along the lines "
            "to the centre and its copies, or, at a period of 8 pixels or more, over the trend "
            "of the line (the geometric mean of the bins the same number of steps before and "
            "behind it) at a bar that allows a tenth of the false rate of the first route, "
            "and over those 3 bins round it. The picture is searched a second time with the "
            "scene's loud places held down: the plane and the gentlest gradients taken out, each "
            "ring of the spectrum levelled by the root of its median power, and the values "
            "limited to 2.5 spreads, so that a stripe behind detail stands out; a pattern "
            "either search finds counts, once, and the 0.005 of the false rate that the whole "
            "picture is given is shared between the two searches"
        ),
        "second_pass_ran": int(waves.quiet_ran),
        "second_pass_not_run_because": None if waves.quiet_ran else waves.quiet_reason,
        "second_pass_not_used_because": waves.quiet_reason if waves.quiet_ran else None,
        "patterns_found_by_the_second_pass_only": waves.quiet_only,
        "patterns_found_by_both_passes": waves.quiet_both,
        "second_pass_chance": waves.quiet_chance if waves.quiet_ran else None,
        "second_pass_bar_first_test": waves.quiet_bar_first if waves.quiet_ran else None,
        "weakest_wave_found_19_of_20": limit_entries(waves, factor),
    }
    holes_ok = Check(
        "few_pixels_missing",
        waves.holes <= MAX_HOLES,
        f"{waves.holes:.1%} of the pixels are invalid and set to the mean; the gaps spread "
        f"every pattern's power over many bins; above {MAX_HOLES:.0%} the floor is not trusted",
        waves.holes,
    )
    if waves.reason is not None:
        details["reason"] = waves.reason
        missing = Check("floor_exists", False, f"no floor of the spectrum: {waves.reason}")
        checks = (*before, missing, holes_ok)
        return Result(name, None, "patterns", None, checks, details, blind_spots)
    checks = (
        *before,
        Check(
            "floor_exists",
            True,
            f"{waves.independent_bins} independent bins in {waves.block_count} blocks of at "
            f"least {waves.block_bins}; the bar over the floor's median is {waves.bar_first:.1f}",
            waves.independent_bins,
        ),
        holes_ok,
        _law_check(waves),
        _turned_away_check(waves),
    )
    if (second_law := _quiet_law_check(waves)) is not None:
        checks = (*checks[:-1], second_law, checks[-1])
    return Result(
        name, float(waves.count), "patterns", math.sqrt(FALSE_RATE), checks, details, blind_spots
    )


def limit_entries(waves: Waves, factor: float | None) -> list[dict[str, float | int | str | None]]:
    """The weakest wave found 19 times in 20, band by band, as the report gives it: the periods,
    the height in file units and, when levels mean something, in 8-bit levels (`factor`), the
    places it stands on and the reason when no height is stated. A picture with no floor has none
    stated, for the reason it has no floor."""
    limits = waves.limits or tuple(
        BandLimit(low, high, None, 0, waves.reason or "the picture was not searched")
        for low, high in LIMIT_BANDS
    )
    return [
        {
            "period_from": band.period_from,
            "period_to": band.period_to,
            "height": band.height,
            "height_in_8bit_levels": None
            if band.height is None or factor is None
            else band.height * factor,
            "places": band.places,
            "reason": band.reason,
        }
        for band in limits
    ]


def periodic_block(waves: Waves, image: WorkingImage) -> dict[str, Any]:
    """The `periodic_peaks` entry of the report (see `waves_block`)."""
    return waves_block(waves, _in_levels(image), "file units")


def waves_block(waves: Waves, factor: float | None, unit: str) -> dict[str, Any]:
    """The entry of the report for the patterns of `waves`: the strongest patterns, MAX_LISTED at
    most, with the full count beside the list. `unit` names what the amplitudes are in, `factor`
    turns it into 8-bit levels.

    Each has its frequency (cycles per pixel), period in pixels, direction in degrees from the
    horizontal axis (the way the brightness changes, y pointing down, from -90 to 90), the
    amplitude in file units and, when levels mean something, in 8-bit levels (a wave of
    amplitude A gives A, window and off-bin loss taken out), its scatter, its height over the
    floor (power over the floor's mean), the patterns that are its multiples, a measurement in
    each quarter of the picture, and whether it runs evenly over the whole picture with the reason.
    """

    def levels(value: float) -> float | None:
        return None if factor is None else value * factor

    patterns = []
    for p in waves.patterns:
        patterns.append(
            {
                "rank": p.rank,
                "scope": p.scope,
                "tiles_with_it": p.tiles if p.scope != "whole picture" else None,
                "region": None
                if p.region is None
                else dict(zip(("x0", "y0", "x1", "y1"), p.region, strict=True)),
                "period_pixels_lowest": p.period_low,
                "period_pixels_highest": p.period_high,
                "period_pixels": p.period,
                "period_x_pixels": p.period_x,
                "period_y_pixels": p.period_y,
                "frequency_x": p.fx,
                "frequency_y": p.fy,
                "direction_degrees": p.direction,
                "along_axis": p.along_axis,
                "amplitude": p.amplitude,
                "amplitude_in_8bit_levels": levels(p.amplitude),
                "amplitude_spread": p.amplitude_spread,
                "height_over_floor": p.height,
                "height_over_neighbours": p.neighbour_height,
                "found_by": p.found_by,
                "height_the_picture_itself_has": p.plain_height,
                "multiple_of": p.multiple_of,
                "multiple_order": p.multiple_order,
                "multiples": list(p.multiples),
                "even_over_the_picture": p.even_over_the_picture,
                "why": p.why,
                "quarters": [
                    {
                        "quarter": q.name,
                        "amplitude": q.amplitude,
                        "amplitude_spread": q.spread,
                        "phase_radians": q.phase,
                        "holds": q.holds,
                        "note": q.note,
                    }
                    for q in p.quarters
                ],
            }
        )
    return {
        "patterns_found": waves.count,
        "whole_picture_patterns": waves.whole_count,
        "part_of_picture_patterns": waves.count - waves.whole_count,
        "tile_size": waves.tile_size or None,
        "tiles": waves.tiles_total or None,
        "listed": len(waves.patterns),
        "list_cap": MAX_LISTED,
        "false_patterns_allowed_per_picture": FALSE_RATE,
        "bins_tested": waves.bins,
        "min_cycles_across_picture": MIN_RADIUS,
        "unit": unit,
        "in_8bit_factor": factor,
        "reason": waves.reason,
        "patterns": patterns,
        "broad_humps": [
            {
                "period_pixels": h.period,
                "direction_degrees": h.direction,
                "height_over_floor": h.height,
                "why_not_a_pattern": h.reason,
            }
            for h in waves.humps
        ],
        "broad_humps_cap": MAX_HUMPS,
        "second_pass": {
            "ran": waves.quiet_ran,
            "not_run_because": None if waves.quiet_ran else waves.quiet_reason,
            "not_used_because": waves.quiet_reason if waves.quiet_ran else None,
            "patterns_only_it_found": waves.quiet_only,
            "patterns_both_found": waves.quiet_both,
            "chance": waves.quiet_chance if waves.quiet_ran else None,
            "bar_first_test_over_floor_median": waves.quiet_bar_first,
        },
        "weakest_wave_found_19_of_20": limit_entries(waves, factor),
        "weakest_wave_note": WEAKEST_NOTE,
        "narrow_peaks_turned_away": waves.turned_away_count,
        "narrow_peaks_turned_away_strongest": [
            {
                "period_pixels": h.period,
                "direction_degrees": h.direction,
                "height_over_floor": h.height,
            }
            for h in waves.turned_away
        ],
        "note": "a pattern here is a regular repeat in the picture; it may be part of the scene "
        "(a fence, bricks, fabric, blinds, a halftone) or put there by a machine, and nothing "
        "here calls it a fault. found_by says which search found a pattern: the picture's "
        "spectrum, the second search (the picture with the scene's loud places held down, whose "
        "pattern's amplitude and quarters are measured in the picture itself, with the height "
        "the picture has at its place in height_the_picture_itself_has; the first search left "
        "it out under its bar or by the line test), or both; "
        "the scene's own power at a second-search pattern's place adds to its amplitude, which "
        "amplitude_spread (the noise floor's) does not hold. "
        "even_over_the_picture says that it holds in all four quarters "
        "with the same amplitude and phase: a machine pattern does, and so do tiles, rows of "
        "text and fabric seen square on, so it does not say where the pattern came from; it is "
        "null where the quarters could not judge the pattern, and why says so. "
        "Broad humps are the strongest bins over the first bar that were left out of the "
        "count because they are broader than one wave or lie on a streak; a "
        "pattern that covers only part of the frame, such as a brick floor in perspective, "
        "shows up there",
    }


def _tile_grid(rows: int, cols: int) -> tuple[int, int, int] | None:
    """The tile size and the number of tiles down and across, or None for a picture under 2 x 2
    tiles."""
    size = TILE
    while (rows // size) * (cols // size) > MAX_TILES:
        size *= 2
    gy, gx = rows // size, cols // size
    return None if gy < 2 or gx < 2 else (size, gy, gx)


def _alias_gap(fx1: Any, fy1: Any, fx2: Any, fy2: Any, rows: int = 1, cols: int = 1) -> Any:
    """How far apart two frequencies are, a wave and its mirror image and a frequency and the one
    that sampling cannot tell from it counting as one. In cycles per pixel, or in bins of a
    picture `rows` high and `cols` wide when those are given."""
    dx, dy = _wrap(fx1 - fx2) * cols, _wrap(fy1 - fy2) * rows
    mx, my = _wrap(fx1 + fx2) * cols, _wrap(fy1 + fy2) * rows
    return np.minimum(np.hypot(dx, dy), np.hypot(mx, my))


def _link(fx: np.ndarray, fy: np.ndarray, size: int) -> np.ndarray:
    """Which tile patterns are neighbours in frequency, within TILE_LINK bins of a tile, a wave
    and its mirror image counting as one."""
    return _alias_gap(fx[:, None], fy[:, None], fx[None, :], fy[None, :]) * size <= TILE_LINK


def _clusters(adjacent: np.ndarray) -> list[list[int]]:
    """The connected groups of a symmetric adjacency matrix."""
    seen = np.zeros(adjacent.shape[0], dtype=bool)
    groups = []
    for start in range(adjacent.shape[0]):
        if seen[start]:
            continue
        stack, group = [start], []
        seen[start] = True
        while stack:
            i = stack.pop()
            group.append(i)
            for j in np.nonzero(adjacent[i] & ~seen)[0]:
                seen[j] = True
                stack.append(int(j))
        groups.append(group)
    return groups


def _part_patterns(
    luma: np.ndarray,
    invalid: np.ndarray,
    white: float,
    whole: Waves,
) -> tuple[tuple[Pattern, ...], int, int, float]:
    """The patterns of parts of the frame: the picture is cut into tiles, each is searched on its
    own at a bar that holds the rest of the false rate over all tiles together, and tile patterns
    that lie close in frequency join into one. A group within reach of any candidate that passed
    in the whole picture, listed or not, is that pattern again and is left out. One that is
    found in no more than half of the tiles is a pattern of part of the picture; one in more
    tiles is called what it is, a pattern of many tiles that the whole picture did not confirm
    as one wave, and says what the whole picture's test made of a candidate at its frequency.
    Returns the patterns, the tile size, the number of tiles and the chance of a false pattern
    allowed in each."""
    rows, cols = luma.shape
    grid = _tile_grid(rows, cols)
    if grid is None:
        return (), 0, 0, 0.0
    size, gy, gx = grid
    top, left = (rows - gy * size) // 2, (cols - gx * size) // 2
    rate = FALSE_RATE * (1 - WHOLE_SHARE) / (gy * gx)
    found: list[tuple[Pattern, int, int]] = []
    for i in range(gy):
        for j in range(gx):
            y0, x0 = top + i * size, left + j * size
            tile = _find_whole(
                luma[y0 : y0 + size, x0 : x0 + size],
                invalid[y0 : y0 + size, x0 : x0 + size],
                white,
                keep_spectrum=False,
                false_rate=rate,
                quarters=False,
                trend=False,
            )
            found.extend((p, y0, x0) for p in tile.patterns)
    if not found:
        return (), size, gy * gx, rate
    fx = np.array([p.fx for p, _, _ in found])
    fy = np.array([p.fy for p, _, _ in found])
    groups = _clusters(_link(fx, fy, size))
    out = []
    for group in groups:
        members = [found[k] for k in group]
        best, _, _ = max(members, key=lambda m: m[0].height)
        if _near_any(best, whole.passed_at, size):
            continue
        left_out = _left_out(best, whole, size)
        spots = {(y0, x0) for _, y0, x0 in members}
        periods = [m[0].period for m in members]
        region = (
            min(x0 for _, x0 in spots),
            min(y0 for y0, _ in spots),
            max(x0 for _, x0 in spots) + size,
            max(y0 for y0, _ in spots) + size,
        )
        out.append(
            Pattern(
                0, best.fx, best.fy, best.period, best.period_x, best.period_y, best.direction,
                best.along_axis, float(np.median([m[0].amplitude for m in members])),
                float(np.median([m[0].amplitude_spread for m in members])), best.height,
                best.neighbour_height, None, None, (), (), False,
                _part_why(len(spots), gy * gx, size, region, left_out),
                PART if 2 * len(spots) <= gy * gx else MANY,
                len(spots), region, min(periods), max(periods),
            )
        )  # fmt: skip
    out.sort(key=lambda p: (-p.height, -p.tiles))
    return tuple(out), size, gy * gx, rate


def _near_any(tile_pattern: Pattern, at: np.ndarray | None, size: int) -> bool:
    """Whether a frequency list (fx, fy per row) has one within TILE_LINK bins of a tile."""
    if at is None or at.size == 0:
        return False
    gap = _alias_gap(tile_pattern.fx, tile_pattern.fy, at[:, 0], at[:, 1])
    return bool(np.any(gap * size <= TILE_LINK))


def _not_listed_by_the_tiles(
    humps: tuple[Hump, ...], part: tuple[Pattern, ...], size: int
) -> tuple[Hump, ...]:
    """The narrow peaks turned away by the line test of the whole picture that no tile pattern
    lies near (within TILE_LINK bins of a tile): one that the tiles list is found, not turned
    away, and naming it as left out would be false."""
    return tuple(
        h
        for h in humps
        if not any(_alias_gap(h.fx, h.fy, p.fx, p.fy) * size <= TILE_LINK for p in part)
    )


def _left_out(tile_pattern: Pattern, whole: Waves, size: int) -> str | None:
    """What the whole picture's tests made of a candidate at the tile pattern's frequency, or
    None when it had none."""
    at = whole.rejected_at
    if at is None or at.size == 0 or whole.rejected_streak is None:
        return None
    gap = _alias_gap(tile_pattern.fx, tile_pattern.fy, at[:, 0], at[:, 1])
    near = gap * size <= TILE_LINK
    if not np.any(near):
        return None
    if bool(np.any(whole.rejected_streak[near])):
        return "a streak of a straight edge or the scene's own structure"
    return "broader than one wave"


def _part_why(
    tiles: int, total: int, size: int, region: tuple[int, int, int, int], left_out: str | None
) -> str:
    x0, y0, x1, y1 = region
    where = (
        f"in {tiles} of the {total} tiles of {size} x {size} pixels, inside x {x0} to {x1} and "
        f"y {y0} to {y1}"
    )
    if 2 * tiles <= total:
        said = "so it covers part of the frame, as a pattern of the scene does"
    else:
        said = "so it is not confirmed as one wave of the whole picture and may be the scene's"
    own = f"; the whole picture's test left a candidate there out as {left_out}" if left_out else ""
    return f"seen {where}, and not as a wave of the whole picture, {said}{own}"


def _near_candidate(
    fx: np.ndarray, fy: np.ndarray, at: np.ndarray | None, rows: int, cols: int
) -> np.ndarray:
    """Which of the frequencies (fx, fy) lie within QUIET_MATCH bins of the whole picture of a
    frequency in `at` (fx, fy per row)."""
    if at is None or at.size == 0 or fx.size == 0:
        return np.zeros(fx.size, dtype=bool)
    gap = _alias_gap(fx[:, None], fy[:, None], at[None, :, 0], at[None, :, 1], rows, cols)
    return np.asarray(np.any(gap <= QUIET_MATCH, axis=1))


def _in_shadow(
    fx: np.ndarray,
    fy: np.ndarray,
    amplitude: np.ndarray,
    strong: tuple[Pattern, ...],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Which of the waves (fx, fy) of `amplitude` lie on the row or column of the spectrum (within
    QUIET_MATCH bins in x or in y, the wave's mirror image too) of a pattern of `strong` that is
    more than STRONG_RATIO times as strong: the second picture holds a strong wave through a
    limit and a levelling, and what that leaves along its row and column (16 of 208 pictures with
    one wave of 60 levels at noise 1) is not a pattern."""
    if not strong or fx.size == 0:
        return np.zeros(fx.size, dtype=bool)
    sx = np.array([p.fx for p in strong])
    sy = np.array([p.fy for p in strong])
    power = np.array([p.amplitude for p in strong])
    shadow = np.zeros((fx.size, len(strong)), dtype=bool)
    for sign in (1, -1):
        dx = np.abs(_wrap(fx[:, None] - sign * sx[None, :])) * cols
        dy = np.abs(_wrap(fy[:, None] - sign * sy[None, :])) * rows
        shadow |= (dx <= QUIET_MATCH) | (dy <= QUIET_MATCH)
    shadow &= power[None, :] > STRONG_RATIO * amplitude[:, None]
    return np.asarray(shadow.any(axis=1))


def _with_quiet(
    whole: Waves, spec: _Spectrum, picture: np.ndarray, left_out: np.ndarray, rate: float
) -> tuple[Waves, tuple[_Spectrum, Waves] | None]:
    """`whole` with the patterns of the second pass: the spectrum of `picture` (the scene's loud
    places held down) searched like the first, at the chance `rate`; and, when the second pass
    was used, its spectrum and what it found (None when it was not, for the limit of the weakest
    wave found, which stands on the searches that counted).

    A pattern counts when either pass finds it, and is listed once with the pass that found it
    (both, when the second pass has a candidate within QUIET_MATCH bins of it). The second pass
    is used only when its bins follow the exponential law (see `quiet` and `QUIET_LAW`); a
    pattern it finds is measured in the picture itself (`_describe_in`), is left out when it lies
    on the row or column of one that is much stronger (`_in_shadow`), and is no longer named
    among the narrow peaks that the line test turned away. The count is over all patterns of
    both passes, and the list holds the MAX_LISTED strongest of them.
    """
    second = _spectrum(picture, left_out)
    if isinstance(second, Waves):
        return replace(whole, quiet_reason=second.reason), None
    found = _find_in(
        second,
        keep_spectrum=False,
        false_rate=rate,
        quarters=False,
        list_cap=MAX_LISTED + min(whole.count, 3 * MAX_LISTED),
    )
    shares = replace(
        whole,
        quiet_ran=True,
        quiet_chance=rate,
        quiet_bar_first=found.bar_first,
        quiet_share_high=found.share_high,
        quiet_share_low=found.share_low,
        quiet_shares_n=found.shares_n,
    )
    if not _quiet_law_holds(shares):
        return replace(
            shares,
            quiet_reason="its bins do not follow the exponential law its bars are made for",
        ), None
    rows, cols = spec.rows, spec.cols
    at = found.passed_at if found.passed_at is not None else np.zeros((0, 2))
    first_at = whole.passed_at if whole.passed_at is not None else np.zeros((0, 2))
    new_at = ~_near_candidate(at[:, 0], at[:, 1], first_at, rows, cols)
    if new_at.any():
        own = _fit_in(spec, at[new_at, 0], at[new_at, 1])[0]
        new_at[new_at] = ~_in_shadow(at[new_at, 0], at[new_at, 1], own, whole.patterns, rows, cols)
    fresh = tuple(
        p
        for p in found.patterns
        if not _near_candidate(np.array([p.fx]), np.array([p.fy]), first_at, rows, cols)[0]
    )
    described = _describe_in(spec, fresh) if fresh else ()
    described = tuple(
        p
        for p, hidden in zip(
            described,
            _in_shadow(
                np.array([p.fx for p in described]),
                np.array([p.fy for p in described]),
                np.array([p.amplitude for p in described]),
                whole.patterns,
                rows,
                cols,
            ),
            strict=True,
        )
        if not hidden
    )
    first_fx = np.array([p.fx for p in whole.patterns])
    first_fy = np.array([p.fy for p in whole.patterns])
    seen_by_both = _near_candidate(first_fx, first_fy, at, rows, cols)
    listed = [
        replace(p, found_by=BOTH) if both else p
        for p, both in zip(whole.patterns, seen_by_both, strict=True)
    ]
    if described:
        listed = _linked(_strongest([*listed, *described])[:MAX_LISTED], rows, cols)
    kept_away = tuple(
        h
        for h in whole.turned_away
        if not _near_candidate(np.array([h.fx]), np.array([h.fy]), at, rows, cols)[0]
    )
    only = int(new_at.sum())
    counted = replace(
        shares,
        patterns=tuple(listed[:MAX_LISTED]),
        count=whole.count + only,
        passed_at=np.concatenate([first_at, at[new_at]]),
        turned_away=kept_away,
        turned_away_count=len(kept_away),
        quiet_only=only,
        quiet_both=int(_near_candidate(first_at[:, 0], first_at[:, 1], at, rows, cols).sum()),
    )
    return counted, (second, found)


def _strongest(patterns: list[Pattern]) -> list[Pattern]:
    """The patterns, the strongest first, by the height each has in the picture itself."""
    return sorted(
        patterns,
        key=lambda p: -(p.height if p.plain_height is None else p.plain_height),
    )


def find_waves(
    luma: np.ndarray,
    invalid: np.ndarray,
    white: float,
    keep_spectrum: bool = True,
    clipped: np.ndarray | None = None,
    quiet: bool = True,
) -> Waves:
    """The patterns of a picture: those that run across all of it, and those of parts of the
    frame found tile by tile, `luma` in file units with `invalid` marking pixels to leave out.

    The whole picture is searched twice: as it is, and, when `quiet` is True, with the scene's
    loud places held down (`quiet.quiet_picture`; `clipped` pixels are left out of that second
    picture, as a limit holds the limit and not the scene). A false pattern of the whole picture
    is one of either search, so the chance WHOLE_SHARE of FALSE_RATE gives the whole picture is
    shared between them, QUIET_SHARE to the second and the rest to the first; the two chances add
    up (the chance of either is at most their sum), which is what the picture is promised. The tiles
    share the rest of FALSE_RATE as before. A picture that the second search cannot be made of (a
    side under 32 pixels, no variation, mostly one value, more than MAX_QUIET_HOLES of its pixels
    invalid or clipped) gives the first search the whole chance, and says why.

    A picture of constant brightness, or with too few independent bins, gets no floor and so no
    patterns.
    """
    whole_rate = FALSE_RATE * WHOLE_SHARE
    left_out = invalid if clipped is None else invalid | clipped
    made = QuietPicture(None)
    picture, reason, body = None, None, None
    if quiet:
        if left_out.size and float(np.mean(left_out)) > MAX_QUIET_HOLES:
            reason = f"more than {MAX_QUIET_HOLES:.0%} of the pixels are invalid or clipped"
        else:
            made = quiet_picture(luma, ~left_out & np.isfinite(luma))
            picture, reason, body = made.picture, made.reason, made.body
    else:
        reason = "not asked for"
    plain_rate = whole_rate * (1 - QUIET_SHARE) if picture is not None else whole_rate
    spec = _spectrum(luma, invalid)
    if isinstance(spec, Waves):
        return spec
    whole = replace(
        _find_in(spec, keep_spectrum, plain_rate, quarters=True),
        quiet_reason=reason,
        quiet_body=body,
    )
    second = None
    if picture is not None:
        whole, second = _with_quiet(whole, spec, picture, left_out, whole_rate * QUIET_SHARE)
    # wavelimit uses the functions of this module, so it can only be loaded once this one is
    from noise_analyzer.wavelimit import Searched, wave_limits

    limits = wave_limits(
        Searched(spec, whole, plain_rate),
        None
        if second is None
        else Searched(*second, whole_rate * QUIET_SHARE, made.gain, made.kept),
        white,
    )
    whole = replace(whole, limits=limits)
    # the second spectrum and the gain are as large as the picture: not kept through the tiles
    del second, made
    part, size, total, chance = _part_patterns(luma, invalid, white, whole)
    away = _not_listed_by_the_tiles(whole.turned_away, part, size)
    whole = replace(whole, turned_away=away[:MAX_TURNED_AWAY], turned_away_count=len(away))
    listed = list(whole.patterns) + list(part)
    ranked = tuple(replace(p, rank=i + 1) for i, p in enumerate(listed[:MAX_LISTED]))
    return replace(
        whole,
        patterns=ranked,
        count=whole.count + len(part),
        whole_count=whole.count,
        tile_size=size,
        tiles_total=total,
        tile_chance=chance,
    )
