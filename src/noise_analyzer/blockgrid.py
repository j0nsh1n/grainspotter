"""The block grid of one picture: a jump at every 8th column and row, as a JPEG leaves.

JPEG cuts a picture into tiles 8 pixels on a side and codes each on its own, so the brightness
jumps a little more across a tile border than inside a tile. For every column border j (between
column j and column j + 1) the jump is d = |y(j + 1) - y(j)| averaged down the rows; the same is
done for row borders. For a period p from 2 to 32 the borders fall into p groups by j mod p, the
mean jump of each group B_k is taken, and the strength of a grid is

    B_max / median(the other groups) - 1

A tile border falls between columns 7 and 8, 15 and 16, and so on, so for an uncropped JPEG the
tallest group is k = 7 and for one cropped by c columns from the left it is k = (7 - c) mod 8, so
c = (p - 1 - k) mod p columns were cut from the left; rows are the same with the top. Jumps above
JUMP_LEVELS gray levels of 255 are left out: they are the picture's real edges and would drown
the grid.

Which group is tallest, and whether it is by more than chance, is judged on ranks, not on the
jumps: a picture's real edges give a border a jump many times the rest, and a rank is bounded.
Under chance alone the mean rank of a group of n of the J borders is that of a draw without
replacement, so its spread is known without guessing the shape of the jumps. The excess of the
tallest group's mean rank over the median of the others has the variance of one group's mean
rank plus that of a median of the rest, and the bar is the normal point that leaves FALSE_RATE
over every (period, offset) tried, which is the sum of the periods, in both directions, plus
BAR_MARGIN scatters because neighbouring borders are alike. The strength is still the page's
(the tallest group's mean jump over the median of the others, less 1), with a scatter from the
borders' own within the groups (the grid itself is not part of it). A picture with flat tile
insides (a ramp saved as JPEG, any pixel doubling) has a median jump of 0: the strength is then
taken against the floor, FLOOR_LEVELS, and is only a lower bound, and a grid needs its tallest
group over the rest by more than the floor, so a noise free ramp has none.

A multiple of a true period shows the same grid in fewer, taller groups and must not win over
the period: of the periods that pass the bar the longest wins, unless it does not stand over the
groups that share its place in a shorter period that divides it (see `_is_not_a_repeat`), or
it stands over every divisor that passed with a higher z of its own (8 beats 4 and 2 when the
grid is of 8 and the half of it is only a part of the same borders). When one direction has a
grid, the other is looked at again for the same period alone, against the bar for its offsets.

A JPEG's grid can hide under a longer period that wins (a lattice in the scene, rows of text,
tiles). So after a period P that is not 8 has won, the borders of every group of P that stands over
its bar are taken out and period 8 is read alone among the rest, against the bar for its 8
offsets in two directions, FALSE_RATE spread over them, BAR_MARGIN on top. Found, both are
reported: the 8 is the JPEG's grid and the reading's value is its strength; P is kept as the
repetition of the scene or of an enlargement. Only a period of 8 is ever called a JPEG tile.
The 8 is not claimed when a longer multiple of 8 stands in the rest as a grid of its own, nor when
another even period left in the rest reads taller than the 8: such a period shares a factor with 8,
so its leftover falls unevenly on the 8 groups and reads as a grid of 8 that is not there (an
enlarged JPEG's 12 did this in most pictures). An odd period falls evenly and cannot.

A scene that repeats every 16, 24 or 32 px also reads as a grid of 8, since its repeat falls
unevenly on the 8 places, and no JPEG is in it. So an 8 is accepted, as the period found and as
the one hidden under another, only when for each such Q the lowest group on its place stands over
the groups of the other places by more than the Q groups differ among themselves (see
`_refusing_repeat` and REPEAT_BARS); when the other period is a multiple of 8 nothing is taken
out and the 8 is read from the full scan. An 8 that stood over its bar and is refused is said
(`BlockGrid.refused`), never dropped in silence. A scene that repeats in one direction usually
does in the other, so when one direction refuses its 8 an 8 that the borders alone found in the
other direction is refused too (with the direction that refused named), unless the comb has it
(see `_beside_a_refusal`).

The borders are not the only way to a JPEG's grid. At quality 85 to 98 the steps across a tile
border drown in text and detail, and the DCT comb that the rounding leaves in each tile (see
`dctcomb`) finds the grid, with its place in each direction it can tell. On 60 made pictures
at each of quality 98, 95, 90 and 85 the borders alone had the right place in both directions
in 5, 27, 57 and 75 of 100, and the two together in 97, 97, 95 and 98 (the comb alone, as it was
before its margins and distinct tiles, 93, 93, 93 and 92). A grid of 8 is found when either
finds it, and the block says which (`found_by`: "borders", "comb" or "both", for each direction
and for the grid). The comb settles an 8 that the borders refused for the scene's repeat of 16,
24 or 32 px, and takes a direction where the borders show nothing or another period (kept as
the repetition), each direction by itself: a direction in which the comb's centre does not
stand clear of the other places in its line is left to the borders (see `dctcomb`). When both
find a grid of 8 at different places the
comb's place is given if its margin is large (MARGIN_CHECK), the disagreement is named in the
note, the details and the block, and the check `borders_and_comb_agree_on_the_place` fails; a
comb with a smaller margin leaves the borders' place, and says so with both places, and the same
check fails: the choice is never silent. An 8 that the borders alone found while the comb could
read the picture and found no grid is not called a JPEG grid: the picture repeats every 8 pixels,
but the rounding a JPEG leaves is not in it, so the repeat may be the scene's own cells or a JPEG
that was blurred or resized afterwards (`BlockGrid.no_rounding`). The comb needs the 8-bit values as
stored; a picture of any other kind has none, and the reading then is the borders' alone with
the reason in `jpeg_comb_reason`.

After a picture has been enlarged the grid has the period of the enlargement (a whole factor
only; 1.5 gives 12), after a resize to another factor it is smeared and not found, and a picture
that was never cut into tiles has none. This module works on arrays only.
"""

import math
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any, NamedTuple

import numpy as np

from noise_analyzer.dctcomb import FALSE_RATE as DCT_COMB_FALSE_RATE
from noise_analyzer.dctcomb import MARGIN_CHECK, CombGrid, find_comb
from noise_analyzer.image import WorkingImage
from noise_analyzer.result import Check, Result

# False grids allowed per picture with no grid in it, over every period and offset tried.
FALSE_RATE = 0.01
# JPEG codes a picture in tiles of this many pixels on a side.
JPEG_TILE = 8
MIN_PERIOD, MAX_PERIOD = 2, 32
# Jumps above this many levels of 255 are the picture's own edges and are left out.
JUMP_LEVELS = 30.0
# A group of borders needs at least this many for its mean to say anything.
MIN_GROUP = 8
# The borders of a picture next to each other are alike, which a draw without replacement does
# not know, so the bar is raised by this many scatters.
BAR_MARGIN = 0.3
# Above this share of jumps left out for being edges the mean is no longer of the quiet picture.
MAX_CUT = 0.5
# The strength is never taken against less than this many levels of 255.
FLOOR_LEVELS = 0.01
# A scene that repeats every Q px (Q 16, 24 or 32) falls unevenly on the 8 places of a JPEG grid,
# and the scatter between single borders is the wrong yardstick for that. For each Q the lowest
# group on a place of 8 must stand over the median of the groups on the other places by c times
# the scatter of the Q groups round the mean of their own place. c is the point that leaves 1 in
# 1600 of the draws of Q equal normal groups (FALSE_RATE over 8 places and 2 directions): 3.28,
# 1.77 and 1.22, from 300,000 draws each; five repeats of the run gave 3.17 to 3.27, 1.75 to 1.80
# and 1.22 to 1.26, so the figures are within the noise of a quantile that far out.
REPEAT_BARS = {16: 3.28, 24: 1.77, 32: 1.22}
# A repetition of Q px says nothing about the 8 when its scatter is under this many times the
# scatter that the border ranks alone give a group.
REPEAT_SAYS_AT = 1.5

# What is said of an 8 that the borders found and the comb, which could read the picture, did not.
NO_ROUNDING_NOTE = (
    "this picture repeats every 8 pixels, but the rounding a JPEG leaves was not found, so it may "
    "be the scene's own cells (sprites, a font, an interface), or a JPEG that was blurred or "
    "resized afterwards, or one so strongly compressed or so smooth that nearly all of its values "
    "were rounded to 0; this does not say that the picture was never a JPEG"
)

BLIND_SPOTS = (
    "a picture that was resized by another factor than a whole number, whose grid is smeared "
    "over several periods",
    "an enlarged picture, which shows the enlargement's own grid (period 2 for pixels doubled, "
    "period 3 for a bilinear 1.5 times) when that is stronger than the codec's, so the codec's "
    "tile size may not be the period reported",
    "interface screenshots and pixel art laid out on 8 pixel cells, which have a real grid "
    "that is not a codec's",
    "a grid lost at high quality, where the tile borders jump no more than the noise does",
    "a video codec, whose blocks are not on a fixed grid of 8",
    "very low quality on smooth sky, where the steps across a border exceed the cut-off and "
    "are left out",
    "a picture saved twice with different crops, whose two grids lie on top of each other",
    "a grid of 8 that is weak next to a strong grid of another period that is not a multiple of "
    "8: it is read only among the borders left after the strong one is taken out, which are "
    "fewer, so a weak one is missed",
    "a grid of 8 behind a repetition of 16, 24 or 32 px in the scene: such a repetition can make "
    "a grid of 8 by itself, so an 8 is refused unless its groups stand over the repetition's "
    "scatter, and one behind a repetition of 16 px is often refused (the report says so), and so "
    "is a weak 8 in the other direction, which the same repetition can make; the DCT comb "
    "settles it when the picture is an 8-bit JPEG that was not changed since",
    "a JPEG that was resized, blurred, sharpened or edited after it was saved: the comb of its "
    "rounding is filled in, so only the borders can find the grid, if any is left",
    "a picture saved as JPEG twice: the comb shows the grid of the save with the stronger comb, "
    "often the coarser (lower quality) one, not the last (quality 75 then 95 shows the first), "
    "and the borders show the stronger of the two",
    "two pictures side by side with different grids: the comb reads the grid of one of them, in "
    "both directions or in one, and no place that is neither's; the other half is not read",
    "a JPEG with too little detail (a smooth ramp or sky, a flat graphic) for the comb to read; "
    "it is then unknown, with its reason, which is not the same as no grid",
    "a JPEG at a quality so low that its steps are mostly over 24, where the comb is weak and "
    "the borders do the work",
)


class PeriodStat(NamedTuple):
    """One period read in one direction: its tallest group, how far that stands over the groups
    that share its period (z, on ranks), its mean jump less the median of the others' (`gap`, in
    file units), the strength with its scatter, the median of the others' means that the strength
    is taken against, and the mean jump of every group."""

    period: int
    offset: int
    z: float
    gap: float
    strength: float
    spread: float
    reference: float
    means: np.ndarray


class Refusal(NamedTuple):
    """A period of 8 that stood over its bar and was refused because the scene repeats every
    `repeat` px: its z and the bar it had to stand over."""

    repeat: int
    z: float
    bar: float


class RefusedEight(NamedTuple):
    """A refusal as it is reported: in which direction, by which repetition, with the 8's z. An
    8 that the borders found alone in one direction while the other (`beside`) refused its own
    for the repetition is refused as well: the same repetition can make it."""

    direction: str
    repeat: int
    z: float
    beside: str | None = None


@dataclass(frozen=True)
class AxisGrid:
    """The search along one direction: the columns' borders, or the rows'."""

    name: str
    borders: int
    used: int
    left_out: int
    cut_share: float | None
    periods: int
    tried: int
    bar: float | None
    period: int | None
    offset: int | None
    cut: int | None
    strength: float | None
    spread: float | None
    z: float | None
    significant: bool
    groups: tuple[float, ...]
    runner_up: str | None
    reason: str | None = None
    typical: float | None = None
    # the mean jump of the tallest group of the period found (or of the best period when none
    # stood out) and whether the strength was taken against the floor, not the groups' median
    tallest: float | None = None
    lower_bound: bool = False
    per_period: tuple[PeriodStat, ...] = ()
    from_the_other: bool = False
    # Period 8 read alone among the borders left when the groups of the period found (a period
    # that is not 8) that stand over the bar were taken out, when it stood over the bar for its
    # 8 offsets, and how many borders that took out.
    eight: PeriodStat | None = None
    eight_bar: float | None = None
    taken_out: int = 0
    # The 8 that this direction would have shown (found, or read among the borders left) when the
    # repetition of Q px refused it, and the repetition that refuses the 8 at the place where the
    # full scan has it, which the other direction needs to know.
    eight_refusal: Refusal | None = None
    full_refusal: int | None = None
    # Who found the grid of 8 here: "borders", "comb" or "both" (at the same place), and, when the
    # two put it at different places, what each said (the cut is then the comb's).
    found_by: str | None = None
    disagreement: str | None = None
    # Why a grid of 8 has no strength (the comb found it where the borders show no excess); the
    # strength is then None, since 0 means that there is no grid.
    strength_reason: str | None = None
    # What the borders said when the comb found another place with a margin under MARGIN_CHECK
    # and the borders' place was kept (both places are in the text).
    kept_place: str | None = None


@dataclass(frozen=True)
class OtherGrid:
    """A period that is not 8, found beside a grid of 8."""

    period: int
    direction: str
    strength: float
    spread: float
    cut_left: int | None
    cut_top: int | None
    lower_bound: bool


@dataclass(frozen=True)
class BlockGrid:
    """The block grid of a picture, from both directions."""

    height: int
    width: int
    columns: AxisGrid
    rows: AxisGrid
    period: int | None
    direction: str | None
    strength: float | None
    spread: float | None
    cut_left: int | None
    cut_top: int | None
    note: str
    # One decision for the reading, the report and the line: nothing was measured because no
    # group of any period had a mean jump over the floor; a strength taken against the floor is
    # only a lower bound; and which periods were tried.
    quiet: bool = False
    lower_bound: bool = False
    tried: str = ""
    tile_tried: bool = False
    # A period that is not 8 found beside the grid of 8, which then holds the reading's value:
    # the scene's own repetition, or an enlargement's. The same numbers as the main ones.
    other: OtherGrid | None = None
    # Whether the grid of 8 was found only after the borders of the other period were taken out.
    eight_after_removal: bool = False
    # The 8s that stood out and were refused for a repetition of 16, 24 or 32 px.
    refused: tuple[RefusedEight, ...] = ()
    # Every period found beside the grid of 8, the strongest first (`other` is the first): a
    # direction can show a period that the other does not.
    others: tuple[OtherGrid, ...] = ()
    # The tile grid as the DCT comb reads it, whether or not it found one (see `dctcomb`), who
    # found the grid of 8 ("borders", "comb", "both"; None without one), and the places on which
    # borders and comb disagree.
    comb: CombGrid | None = None
    found_by: str | None = None
    conflicts: tuple[str, ...] = ()
    # Why the grid has no strength although it was found (see AxisGrid), or None.
    strength_reason: str | None = None
    # The places where the comb's weaker place was left out and the borders' kept (see AxisGrid).
    kept: tuple[str, ...] = ()
    # An 8 that only the borders found while the comb could read the picture and found no grid:
    # a repeat every 8 pixels without the rounding a JPEG leaves.
    no_rounding: bool = False


def _tail(z: float) -> float:
    return 1.0 - NormalDist().cdf(z)


def _median_variance(count: int) -> float:
    """The variance of the median of `count` normal values, in units of one value's variance,
    from the large-sample pi / (2 count), and 1 for a single value."""
    return 1.0 if count <= 1 else math.pi / (2 * count)


def _bar_for_eight() -> float:
    """The bar for the 8 offsets of period 8 in two directions, BAR_MARGIN on top, as for a
    search of every period."""
    return NormalDist().inv_cdf(1 - FALSE_RATE / (2 * JPEG_TILE)) + BAR_MARGIN


def _periods(borders: int) -> list[int]:
    top = min(MAX_PERIOD, borders // MIN_GROUP)
    return list(range(MIN_PERIOD, top + 1))


def _mid_ranks(values: np.ndarray) -> np.ndarray:
    """The ranks 1..n of `values`, tied values sharing the middle of the ranks they span."""
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    return (start + (counts + 1) / 2.0)[inverse]


def _group_stats(
    total: np.ndarray, count: np.ndarray, series: np.ndarray, ok: np.ndarray, p: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """For period p: the mean jump of each group of borders (pixel weighted), the mean rank of
    the per-border mean jumps in each group among all borders, the number of borders in each,
    and the variance of one border's rank. None when a group has too few borders to say
    anything.

    Ranks stand in for the jumps when groups are compared. A picture's real edges give a border
    a jump many times the rest, and a few such borders in one group move its mean as far as a
    grid would; a rank is bounded, and under chance alone the mean rank of a group of n of the J
    borders is exactly that of a draw without replacement, so that its spread is known without
    guessing the shape of the jumps: variance(rank) / n x (1 - n / J)."""
    index = np.arange(total.size) % p
    sums = np.bincount(index, weights=total, minlength=p)
    counts = np.bincount(index, weights=count, minlength=p)
    members = np.bincount(index[ok], minlength=p)
    if np.any(members < MIN_GROUP) or np.any(counts <= 0):
        return None
    means = sums / counts
    ranks = _mid_ranks(series[ok])
    which = index[ok]
    rank_means = np.bincount(which, weights=ranks, minlength=p) / members
    return means, rank_means, members, float(np.var(ranks))


def _spread_of_mean_rank(variance: float, n: float, borders: int) -> float:
    return variance / n * (1.0 - n / borders)


def _is_not_a_repeat(
    p: int,
    lifts: dict[int, tuple[int, float, np.ndarray, np.ndarray, float]],
    borders: int,
    bar: float,
) -> bool:
    """Whether the tallest group of period p stands over the groups that share its place in
    every shorter period d that divides p, by the bar.

    A multiple of a true period has two or more tall groups that are the same group of the true
    period, and so no more than their mates in it; a true period stands over its mates. The
    mates of group k in period d are the groups k + i d, i = 1 .. p / d - 1."""
    k, _, rank_means, members, variance = lifts[p]
    for d in range(2, p):
        if p % d != 0:
            continue
        mates = [(k + i * d) % p for i in range(1, p // d)]
        excess = float(rank_means[k] - np.median(rank_means[mates]))
        n_mate = float(np.median(members[mates]))
        var = _spread_of_mean_rank(variance, float(members[k]), borders) + _median_variance(
            len(mates)
        ) * _spread_of_mean_rank(variance, n_mate, borders)
        z = math.inf if var <= 0 < excess else (0.0 if var <= 0 else excess / math.sqrt(var))
        if z < bar:
            return False
    return True


def _refusing_repeat(
    lifts: dict[int, tuple[int, float, np.ndarray, np.ndarray, float]],
    place: int,
    borders: int,
    known: int | None = None,
) -> int | None:
    """The first repetition of 16, 24 or 32 px that refuses a grid of 8 whose tallest place is
    `place`, or None when none does. `known` is a repetition that stood over its own bar as the
    period of the direction; it is asked without the "says nothing" gate, because a repeat that
    lies on one place alone leaves the other places as even as noise (the gate looks at those)
    while it is plainly there.

    A scene that repeats every Q px puts its Q groups on the 8 places unevenly (Q / 8 of them on
    each), so the 8 reads as a grid when the groups on one place happen to be the tall ones. For
    each Q: s is the scatter of the groups round the mean of their own place, over the 7 other
    places, with 7 x (Q / 8 - 1) degrees of freedom. When s is under REPEAT_SAYS_AT times the
    scatter that the border ranks alone give a group, Q says nothing. Otherwise the lowest group
    on `place` must stand over the median of the groups on the other places by c x max(s, that
    scatter), c from REPEAT_BARS. A JPEG's grid raises all the groups of its place, so it passes;
    a repeat raises some of them."""
    for q, c in REPEAT_BARS.items():
        if q not in lifts:
            continue
        _, _, means, members, variance = lifts[q]
        on = np.arange(q) % JPEG_TILE == place
        table = means.reshape(q // JPEG_TILE, JPEG_TILE)
        off = np.delete(table - table.mean(axis=0), place, axis=1)
        scatter = math.sqrt(float(np.sum(off**2)) / (7 * (q // JPEG_TILE - 1)))
        ranks = math.sqrt(_spread_of_mean_rank(variance, float(np.median(members)), borders))
        if scatter < REPEAT_SAYS_AT * ranks and q != known:
            continue
        if float(means[on].min()) - float(np.median(means[~on])) < c * max(scatter, ranks):
            return q
    return None


def _within_scatter(series: np.ndarray, ok: np.ndarray, p: int, k: int) -> tuple[float, float]:
    """The scatter of the per-border mean jumps round their own group's mean, of the tallest
    group k and, pooled, of the others: what a group's mean jump varies by, with the grid itself
    out of it. The tallest group's own scatter is larger when the grid's strength varies from
    border to border (a tile's offset), which the others do not have."""
    index = (np.arange(series.size) % p)[ok]
    values = series[ok]
    sums = np.bincount(index, weights=values, minlength=p)
    counts = np.bincount(index, minlength=p)
    resid = values - (sums / np.maximum(counts, 1))[index]
    own = index == k
    tall = math.sqrt(float(np.sum(resid[own] ** 2)) / max(int(own.sum()) - 1, 1))
    rest = math.sqrt(float(np.sum(resid[~own] ** 2)) / max(int((~own).sum()) - (p - 1), 1))
    return tall, rest


def _strength_spread(
    scatter: tuple[float, float], tallest: float, reference: float, n_tall: float,
    n_other: float, others: int,
) -> float:  # fmt: skip
    """The scatter of tallest / reference - 1 by the delta method: the tallest group's mean has
    its own scatter over sqrt(n_tall); the median of the `others` groups' means pi / (2 others)
    times the variance of one group's mean."""
    own, rest = scatter
    var_tall = own**2 / n_tall
    var_ref = _median_variance(others) * rest**2 / n_other
    return math.sqrt(var_tall + (tallest / reference) ** 2 * var_ref) / reference


def _period_stat(
    total: np.ndarray,
    count: np.ndarray,
    series: np.ndarray,
    ok: np.ndarray,
    p: int,
    floor: float,
    valid_borders: int,
) -> tuple[PeriodStat, tuple[int, float, np.ndarray, np.ndarray, float]] | None:
    """Period `p` read over the borders marked in `ok`: its tallest group and how far it stands
    over the others (see `_group_stats`), or None when a group has too few borders."""
    stats = _group_stats(total, count, series, ok, p)
    if stats is None:
        return None
    means, rank_means, members, variance = stats
    k = int(np.argmax(rank_means))
    others = np.delete(rank_means, k)
    excess = float(rank_means[k] - np.median(others))
    n_other = float(np.median(np.delete(members, k)))
    var = _spread_of_mean_rank(variance, float(members[k]), valid_borders) + _median_variance(
        others.size
    ) * _spread_of_mean_rank(variance, n_other, valid_borders)
    z = math.inf if var <= 0 < excess else (0.0 if var <= 0 else excess / math.sqrt(var))
    median_rest = float(np.median(np.delete(means, k)))
    reference = max(median_rest, floor)
    strength = float(means[k]) / reference - 1
    spread = _strength_spread(
        _within_scatter(series, ok, p, k), float(means[k]), reference,
        float(members[k]), n_other, p - 1,
    )  # fmt: skip
    stat = PeriodStat(p, k, z, float(means[k]) - median_rest, strength, spread, reference, means)
    return stat, (k, z, rank_means, members, variance)


def _groups_over_the_bar(
    lift: tuple[int, float, np.ndarray, np.ndarray, float], valid_borders: int, bar: float
) -> list[int]:
    """The groups of a period that each stand over the median of the others by the bar, the
    tallest among them: the borders that the period's grid (or the scene's repetition) lies on."""
    tallest, _, rank_means, members, variance = lift
    chosen = {tallest}
    for g in range(rank_means.size):
        rest = np.delete(rank_means, g)
        n_other = float(np.median(np.delete(members, g)))
        var = _spread_of_mean_rank(variance, float(members[g]), valid_borders) + _median_variance(
            rest.size
        ) * _spread_of_mean_rank(variance, n_other, valid_borders)
        excess = float(rank_means[g] - np.median(rest))
        z = math.inf if var <= 0 < excess else (0.0 if var <= 0 else excess / math.sqrt(var))
        if z >= bar:
            chosen.add(g)
    return sorted(chosen)


def _eight_beside(
    total: np.ndarray,
    count: np.ndarray,
    series: np.ndarray,
    ok: np.ndarray,
    lift: tuple[int, float, np.ndarray, np.ndarray, float],
    p: int,
    bar: float,
    floor: float,
    periods: list[int],
) -> tuple[PeriodStat | None, float, int]:
    """Period 8 read alone among the borders that are left when the groups of period `p` that
    stand over `bar` are taken out, which is where a JPEG's tile borders hide when a longer
    period (rows of text, tiles of the scene, a pattern in the texture) wins over them. Returns
    the stat (whether or not it stands over the bar), the bar for its 8 offsets in both
    directions (BAR_MARGIN on top, as for a search of every period), and how many borders were
    taken out."""
    valid = int(ok.sum())
    groups = _groups_over_the_bar(lift, valid, bar)
    rest = ok & ~np.isin(np.arange(ok.size) % p, groups)
    bar_eight = _bar_for_eight()
    n_rest = int(rest.sum())
    in_rest = np.where(rest, total, 0.0), np.where(rest, count, 0.0)
    read = _period_stat(*in_rest, series, rest, JPEG_TILE, floor, n_rest)
    taken = valid - n_rest
    if read is None:
        return None, bar_eight, taken
    # Another even period that is left (a grid of 16 on the borders of 8, 12 of an enlarged JPEG,
    # 6) has groups that fall unevenly on the 8 groups, since the two share a factor, and can read
    # as a grid of 8 that is not there. A real 8 stands over every such period, as the 4 and 2 it
    # holds are only parts of it and a real 16 is taller than the 8 on its borders; an odd period
    # falls evenly on the 8 groups and cannot do this.
    for q in periods:
        if q % 2 == 0 and q != JPEG_TILE:
            got = _period_stat(*in_rest, series, rest, q, floor, n_rest)
            if got is not None and got[0].z > read[0].z:
                return None, bar_eight, taken
    return read[0], bar_eight, taken


def scan_axis(
    name: str,
    total: np.ndarray,
    count: np.ndarray,
    left_out: int,
    pairs: int,
    white: float,
) -> AxisGrid:
    """The grid along one direction, from the sum of the jumps kept at each border (`total`) and
    how many were kept there (`count`); `left_out` jumps were cut for being edges, of `pairs`
    valid pairs of neighbours.

    The strength is the page's: the mean jump of the tallest group over the median of the means
    of the others, less 1, the median taken to be at least the floor. Which group is tallest, and
    whether it is by more than chance, is judged on the mean ranks of the groups (see
    `_group_stats`): the excess of the tallest over the median of the others has the variance of
    one group's mean rank plus that of a median of m others, pi / (2 m) times a group's; the bar
    is the normal point that leaves FALSE_RATE over every (period, offset) tried. A grid also
    needs its tallest group's mean jump to stand over the median of the others by more than the
    floor, which a ramp saved with no noise at all does not."""
    borders = total.size
    used = int(count.sum())
    cut = None if pairs == 0 else left_out / pairs
    periods = _periods(borders)
    empty = AxisGrid(
        name, borders, used, left_out, cut, len(periods), 0, None, None, None, None, None, None,
        None, False, (), None,
    )  # fmt: skip
    if not periods:
        return _with_reason(
            empty, f"{borders} borders is too few for any period to have {MIN_GROUP} each"
        )
    ok = count > 0
    series = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=ok)
    tried = sum(periods)
    bar = NormalDist().inv_cdf(1 - FALSE_RATE / (2 * tried)) + BAR_MARGIN
    floor = FLOOR_LEVELS / 255 * white
    valid_borders = int(ok.sum())
    found: list[PeriodStat] = []
    lifts: dict[int, tuple[int, float, np.ndarray, np.ndarray, float]] = {}
    for p in periods:
        read = _period_stat(total, count, series, ok, p, floor, valid_borders)
        if read is None:
            continue
        found.append(read[0])
        lifts[p] = read[1]
    if not found:
        return _with_reason(empty, "no period has enough borders with jumps kept in every group")
    # A multiple of a true period must not lose to it for being called a repeat when it passed
    # the bar with a higher z than every divisor that passed.
    passing = [f for f in found if f.z >= bar and f.gap >= floor]
    real = [
        f
        for f in passing
        if _is_not_a_repeat(f.period, lifts, valid_borders, bar)
        or all(f.z > g.z for g in passing if g.period < f.period and f.period % g.period == 0)
    ]
    # An 8 that the scene's own repetition of 16, 24 or 32 px can explain is no JPEG grid.
    full_refusal = None
    refusal = None
    if JPEG_TILE in lifts:
        full_refusal = _refusing_repeat(lifts, lifts[JPEG_TILE][0], valid_borders)
        at_eight = next(f for f in found if f.period == JPEG_TILE)
        if full_refusal is not None and any(f.period == JPEG_TILE for f in real):
            real = [f for f in real if f.period != JPEG_TILE]
            refusal = Refusal(full_refusal, at_eight.z, bar)
    # The longest real period: a shorter one that it contains is a part of its pattern.
    chosen = max(real, key=lambda f: f.period) if real else max(found, key=lambda f: f.z)
    others = sorted((f for f in found if f.period != chosen.period), key=lambda f: -f.z)
    runner = (
        None
        if not others
        else f"period {others[0].period} offset {others[0].offset} z {others[0].z:.3g}"
    )
    p = chosen.period
    eight, bar_eight, taken = None, None, 0
    if real and p != JPEG_TILE and JPEG_TILE in lifts and JPEG_TILE % p != 0:
        if p % JPEG_TILE == 0:
            # the groups of the longer period fall on the 8's own groups, so nothing can be taken
            # out that is not the 8's: it is read from the full scan
            eight = next(f for f in found if f.period == JPEG_TILE)
            bar_eight = _bar_for_eight()
        else:
            eight, bar_eight, taken = _eight_beside(
                total, count, series, ok, lifts[p], p, bar, floor, periods
            )
        repeat = (
            None if eight is None else _refusing_repeat(lifts, eight.offset, valid_borders, known=p)
        )
        if eight is not None and bar_eight is not None and repeat is not None:
            if eight.z >= bar_eight - BAR_MARGIN and eight.gap >= floor:
                refusal = Refusal(repeat, eight.z, bar_eight)
            eight = None
    return AxisGrid(
        name, borders, used, left_out, cut, len(periods), tried, bar, p, chosen.offset,
        (p - 1 - chosen.offset) % p, chosen.strength, chosen.spread, chosen.z, bool(real),
        tuple(float(v) for v in chosen.means), runner, None, float(np.median(series[ok])),
        float(chosen.means[chosen.offset]), chosen.reference <= floor, tuple(found), False,
        eight, bar_eight, taken, refusal, full_refusal,
    )  # fmt: skip


def _with_reason(axis: AxisGrid, reason: str) -> AxisGrid:
    return AxisGrid(
        axis.name, axis.borders, axis.used, axis.left_out, axis.cut_share, axis.periods,
        axis.tried, axis.bar, axis.period, axis.offset, axis.cut, axis.strength, axis.spread,
        axis.z, axis.significant, axis.groups, axis.runner_up, reason, axis.typical,
    )  # fmt: skip


def find_grid(
    luma: np.ndarray, invalid: np.ndarray, white: float, comb: CombGrid | None = None
) -> BlockGrid:
    """The block grid of a picture: `luma` in file units, `invalid` marking pixels to leave out,
    `white` the file's full scale (the cut-off is JUMP_LEVELS of 255 of it), `comb` the grid that
    the DCT comb gave, when it was read (see `_comb_axis`)."""
    rows, cols = luma.shape
    usable = ~invalid & np.isfinite(luma)
    cutoff = JUMP_LEVELS / 255 * white
    results = {}
    for name, axis in (("columns", 1), ("rows", 0)):
        results[name] = _axis(luma, usable, axis, cutoff, white, name)
    floor = FLOOR_LEVELS / 255 * white
    return _combine(rows, cols, results["columns"], results["rows"], floor, comb)


def _axis(
    luma: np.ndarray, usable: np.ndarray, axis: int, cutoff: float, white: float, name: str
) -> AxisGrid:
    if axis == 1:
        a, b = luma[:, 1:], luma[:, :-1]
        ok = usable[:, 1:] & usable[:, :-1]
    else:
        a, b = luma[1:, :], luma[:-1, :]
        ok = usable[1:, :] & usable[:-1, :]
    if ok.size == 0:
        borders = 0
        return scan_axis(name, np.zeros(borders), np.zeros(borders), 0, 0, white)
    d = np.abs(np.where(ok, a, 0.0) - np.where(ok, b, 0.0))
    kept = ok & (d <= cutoff)
    reduce_over = 0 if axis == 1 else 1
    total = np.where(kept, d, 0.0).sum(axis=reduce_over)
    count = kept.sum(axis=reduce_over).astype(float)
    return scan_axis(name, total, count, int(ok.sum() - kept.sum()), int(ok.sum()), white)


def _in_the_other_direction(axis: AxisGrid, period: int, floor: float) -> AxisGrid:
    """`axis` read at `period` alone, when the other direction has a grid of that period.

    The picture was cut into tiles in both directions, so a period that stood out in one is only
    `period` offsets to try in the other, and the bar is the one for those, not for every period
    tried (and without BAR_MARGIN, which allows for the many periods; a false pass here needs a
    false grid in the first direction too). An axis that already has a grid, or has nothing at
    that period, is left as it was."""
    stat = next((s for s in axis.per_period if s.period == period), None)
    if axis.significant or stat is None:
        return axis
    if period == JPEG_TILE and axis.full_refusal is not None:
        return axis
    bar = NormalDist().inv_cdf(1 - FALSE_RATE / (2 * period))
    if stat.z < bar or stat.gap < floor:
        return axis
    return replace(
        axis, bar=bar, period=period, offset=stat.offset, cut=(period - 1 - stat.offset) % period,
        strength=stat.strength, spread=stat.spread, z=stat.z, significant=True,
        groups=tuple(float(v) for v in stat.means), tallest=float(stat.means[stat.offset]),
        lower_bound=stat.reference <= floor, from_the_other=True,
    )  # fmt: skip


def _tried(columns: AxisGrid, rows_axis: AxisGrid) -> tuple[str, bool]:
    """Which periods were tried, in words, and whether the tile of a JPEG was among them."""
    spans = {
        a.name: (MIN_PERIOD, MIN_PERIOD + a.periods - 1) for a in (columns, rows_axis) if a.periods
    }
    if not spans:
        return "no period", False
    if len(set(spans.values())) == 1:
        low, high = next(iter(spans.values()))
        text = f"periods {low} to {high}"
    else:
        text = " and ".join(f"{lo} to {hi} in the {name}" for name, (lo, hi) in spans.items())
        text = f"periods {text}"
    return text, any(high >= JPEG_TILE for _, high in spans.values())


def _jpeg_view(axis: AxisGrid, floor: float, loose: bool) -> AxisGrid | None:
    """`axis` as it reads at period 8 when that was found among the borders left after those of
    its own period were taken out (`eight`): the grid of a JPEG that lay under another grid. It
    stands over the bar for its 8 offsets in both directions; `loose` drops BAR_MARGIN from it,
    for the direction beside one that already shows a grid of 8 (as `_in_the_other_direction`
    does, since a false pass needs a false 8 in the first direction as well). None when it does
    not stand over the bar."""
    stat = axis.eight
    if stat is None or axis.eight_bar is None:
        return None
    bar = axis.eight_bar - (BAR_MARGIN if loose else 0.0)
    if stat.z < bar or stat.gap < floor:
        return None
    return replace(
        axis, bar=bar, period=JPEG_TILE, offset=stat.offset,
        cut=(JPEG_TILE - 1 - stat.offset) % JPEG_TILE, strength=stat.strength,
        spread=stat.spread, z=stat.z, significant=True, groups=tuple(float(v) for v in stat.means),
        tallest=float(stat.means[stat.offset]), lower_bound=stat.reference <= floor,
        from_the_other=loose, eight=None,
    )  # fmt: skip


def _comb_axis(
    axis: AxisGrid, cut: int | None, comb: CombGrid, floor: float, margin: float
) -> AxisGrid:
    """`axis` with the grid of 8 that the comb found, whose first tile border is `cut` columns
    (or rows) cut from the picture's start, and which stood `margin` spreads over the other
    places in its line. A direction the comb did not know (`cut` None) is left as it was.

    A direction whose borders already show a grid of 8 keeps it when the comb has it at the same
    place: it was found by both. At another place the two disagree. The comb's place is then the
    one given when its margin is over MARGIN_CHECK, since the borders' limit allows a false grid
    in 1 picture in 100 and a wrong place on top of that; but the choice is not silent: the
    disagreement is kept (`disagreement`, with both cuts), the reading's note says so and a check
    fails. A comb whose margin is not that large does not overturn the borders: their place stays,
    and `kept_place` says what both put, so that the check fails there too.
    Any other direction takes the comb's 8, also when the borders showed another period or
    refused an 8 for the scene's repetition: the comb is the tile's own rounding, and a repeated
    tile, which can fake it, is counted out (see `dctcomb`). Its strength is the borders' own at
    the comb's place (a ratio over 0), with the spread of the 8's tallest group, since the comb
    does not measure jumps; where the borders show no excess at that place the strength is None
    with its reason, not 0, which would say that there is no grid. z and bar are the comb's."""
    if cut is None:
        return axis
    said = None
    if axis.significant and axis.period == JPEG_TILE:
        if axis.cut == cut:
            return replace(axis, found_by="both")
        if margin < MARGIN_CHECK:
            return replace(
                axis,
                kept_place=(
                    f"in the {axis.name} the borders put a cut of {axis.cut} and the comb one of "
                    f"{cut} (margin {margin:.3g}, under the {MARGIN_CHECK:g} that overturns the "
                    "borders)"
                ),
            )
        said = f"in the {axis.name} the borders put a cut of {axis.cut} and the comb one of {cut}"
    offset = (JPEG_TILE - 1 - cut) % JPEG_TILE
    stat = next((s for s in axis.per_period if s.period == JPEG_TILE), None)
    strength, spread, groups, tallest, lower = None, None, (), None, False
    why = f"the borders of the {axis.name} were not read at period 8"
    if stat is not None:
        reference = max(float(np.median(np.delete(stat.means, offset))), floor)
        excess = float(stat.means[offset]) / reference - 1
        groups, tallest = tuple(float(v) for v in stat.means), float(stat.means[offset])
        lower = reference <= floor
        if excess > 0:
            strength, spread, why = excess, stat.spread, None
        else:
            why = f"the borders of the {axis.name} show no jump excess at the comb's place"
    return replace(
        axis, bar=comb.bar, period=JPEG_TILE, offset=offset, cut=cut, strength=strength,
        spread=spread, z=comb.z, significant=True, groups=groups, tallest=tallest,
        lower_bound=lower, from_the_other=False, eight=None, found_by="comb", disagreement=said,
        strength_reason=why,
    )  # fmt: skip


def _refusals(
    originals: tuple[AxisGrid, AxisGrid], finals: tuple[AxisGrid, AxisGrid], floor: float
) -> tuple[RefusedEight, ...]:
    """The 8s that stood over their bar and were refused for the scene's repetition of 16, 24 or
    32 px, as the reading says them: nothing is refused without a word. The bar is the loose one
    (no BAR_MARGIN) beside a direction that shows a grid of 8, as it is when an 8 is accepted."""
    beside = any(f.period == JPEG_TILE for f in finals)
    said: list[RefusedEight] = []
    for a, f in zip(originals, finals, strict=True):
        if f.period == JPEG_TILE and f.significant:
            continue
        r = a.eight_refusal
        if r is not None and r.z >= r.bar - (BAR_MARGIN if beside else 0.0):
            said.append(RefusedEight(a.name, r.repeat, r.z))
            continue
        stat = next((s for s in a.per_period if s.period == JPEG_TILE), None)
        if beside and a.full_refusal is not None and not a.significant and stat is not None:
            bar = _bar_for_eight() - BAR_MARGIN
            if stat.z >= bar and stat.gap >= floor:
                said.append(RefusedEight(a.name, a.full_refusal, stat.z))
    return tuple(said)


def _beside_a_refusal(
    originals: tuple[AxisGrid, AxisGrid],
    finals: tuple[AxisGrid, AxisGrid],
    refused: tuple[RefusedEight, ...],
) -> tuple[tuple[AxisGrid, AxisGrid], tuple[RefusedEight, ...]]:
    """The directions as they stand once an 8 that the borders alone found beside a direction
    that refused its 8 for a repetition is refused too.

    A scene that repeats in one direction usually does in the other, and the repeat can make an
    8 there as well; only the comb, which a repeat cannot fake, can tell. A direction that the
    comb found (or confirmed) keeps its 8. A refused direction goes back to the period it showed
    before the 8 was read under it, or to no grid."""
    if not refused:
        return finals, refused
    out = []
    said = list(refused)
    for original, final in zip(originals, finals, strict=True):
        refusing = next((r for r in refused if r.direction != final.name), None)
        borders_alone = final.significant and final.period == JPEG_TILE and final.found_by is None
        if refusing is None or not borders_alone:
            out.append(final)
            continue
        shown = original.significant and original.period != JPEG_TILE
        out.append(original if shown else replace(final, significant=False))
        said.append(RefusedEight(final.name, refusing.repeat, final.z or 0.0, refusing.direction))
    return (out[0], out[1]), tuple(said)


def _refusal_note(refused: tuple[RefusedEight, ...]) -> str:
    return "; ".join(
        f"period 8 stands out too (z {r.z:.3g} in the {r.direction}), but the repetition of "
        f"{r.repeat} px can do that, so a JPEG grid cannot be told from it"
        if r.beside is None
        else f"period 8 stands out in the {r.direction} (z {r.z:.3g}) with the borders alone, but "
        f"the {r.beside} refused its 8 for a repetition of {r.repeat} px, which can make this one "
        "as well, so only the comb could tell it from a JPEG grid"
        for r in refused
    )


def _best_z(axes: list[AxisGrid], period: int | None) -> float:
    return max((a.z or 0.0) for a in axes if a.period == period)


def _summary(
    axes: list[AxisGrid],
) -> tuple[float | None, float | None, int | None, int | None, str]:
    """The strength with its spread (None when no axis has one), the cut from the left and from
    the top, and the direction of the axes that show one period."""
    strengths = [a.strength for a in axes if a.strength is not None]
    spreads = [a.spread for a in axes if a.spread is not None]
    left = next((a.cut for a in axes if a.name == "columns"), None)
    top = next((a.cut for a in axes if a.name == "rows"), None)
    direction = "both" if len(axes) == 2 else axes[0].name
    return (
        float(np.mean(strengths)) if strengths else None,
        math.sqrt(sum(s * s for s in spreads)) / len(spreads) if spreads else None,
        left, top, direction,
    )  # fmt: skip


def _combine(
    rows: int,
    cols: int,
    columns: AxisGrid,
    rows_axis: AxisGrid,
    floor: float,
    comb: CombGrid | None = None,
) -> BlockGrid:
    tested = [a for a in (columns, rows_axis) if a.tried > 0]
    quiet = not tested or all(a.tallest is None or a.tallest < floor for a in tested)
    tried, tile_tried = _tried(columns, rows_axis)
    # An axis whose grid is of a period that is not 8 may hold a grid of 8 under it (see
    # `_eight_beside`): it then reads as 8, and the period it showed is kept as the other.
    originals = (columns, rows_axis)
    views = [_jpeg_view(a, floor, False) if a.significant else None for a in originals]
    if any(a.period == JPEG_TILE for a in originals) or any(v is not None for v in views):
        # a grid of 8 is in one direction: the other, which shows a longer period, is asked for
        # 8 among the borders left, against the bar for its offsets
        views = [
            v if v is not None or a.period == JPEG_TILE or not a.significant
            else _jpeg_view(a, floor, True)
            for a, v in zip(originals, views, strict=True)
        ]  # fmt: skip
    hidden = [v is not None for v in views]
    columns, rows_axis = (v or a for a, v in zip(originals, views, strict=True))
    if comb is not None and comb.found:
        # the comb gives the grid in both directions and settles an 8 that the borders refused
        columns = _comb_axis(columns, comb.cut_left, comb, floor, comb.col_margin)
        rows_axis = _comb_axis(rows_axis, comb.cut_top, comb, floor, comb.row_margin)
        hidden = [
            h and a.found_by != "comb" for h, a in zip(hidden, (columns, rows_axis), strict=True)
        ]
    sig = [a for a in (columns, rows_axis) if a.significant and a.period is not None]
    if len(sig) == 1:
        # one direction has a grid: the other is asked for the same period alone
        columns, rows_axis = (
            _in_the_other_direction(a, sig[0].period or 0, floor) for a in (columns, rows_axis)
        )
        sig = [a for a in (columns, rows_axis) if a.significant and a.period is not None]
    refused = _refusals(originals, (columns, rows_axis), floor)
    (columns, rows_axis), refused = _beside_a_refusal(originals, (columns, rows_axis), refused)
    hidden = [
        h and a is not o for h, a, o in zip(hidden, (columns, rows_axis), originals, strict=True)
    ]
    sig = [a for a in (columns, rows_axis) if a.significant and a.period is not None]
    if not sig:
        return BlockGrid(
            rows, cols, columns, rows_axis, None, None, 0.0, None, None, None,
            _refusal_note(refused), quiet, False, tried, tile_tried, refused=refused, comb=comb,
        )  # fmt: skip
    # A grid of 8 leads over any other period, since only 8 is a JPEG's tile.
    lead = max(sig, key=lambda a: (a.period == JPEG_TILE, a.z if a.z is not None else 0.0))
    assert lead.period is not None
    same = [a for a in sig if a.period == lead.period]
    value, spread, left, top, direction = _summary(same)
    note = ""
    other = None
    others: list[OtherGrid] = []
    if lead.period == JPEG_TILE:
        # the period each axis showed before a grid of 8 was found under it, or on its own
        shown = [
            o for o, v in zip(originals, (columns, rows_axis), strict=True)
            if o.significant and o.period not in (None, JPEG_TILE) and v.period == JPEG_TILE
        ] + [a for a in sig if a.period not in (None, JPEG_TILE)]  # fmt: skip
        if shown:
            for period in sorted({a.period for a in shown}, key=lambda q: -_best_z(shown, q)):
                kept = [a for a in shown if a.period == period]
                o_value, o_spread, o_left, o_top, o_direction = _summary(kept)
                # periods other than 8 come from the borders alone, which always measure one
                assert o_value is not None and o_spread is not None
                others.append(OtherGrid(
                    period or 0, o_direction, o_value, o_spread, o_left, o_top,
                    any(a.lower_bound for a in kept),
                ))  # fmt: skip
            other = others[0]
            where = [
                f"period {o.period} in the "
                f"{'columns and rows' if o.direction == 'both' else o.direction}"
                for o in others
            ]
            note = (
                (
                    f"a repetition of period {other.period} lies beside it, in the "
                    f"{'columns and rows' if other.direction == 'both' else other.direction}"
                    if len(others) == 1
                    else f"repetitions lie beside it: {', '.join(where)}"
                )
                + ": the scene's own or an enlargement's, not a JPEG tile"
                + (
                    "; the 8 was found only after that period's borders were taken out"
                    if any(
                        h
                        for a, h in zip((columns, rows_axis), hidden, strict=True)
                        if a is lead or a in same
                    )
                    else ""
                )
            )
    elif len(sig) == 2 and len(same) == 1:
        other_axis = next(a for a in sig if a is not lead)
        note = f"the {other_axis.name} show a grid of period {other_axis.period} instead"
    conflicts = tuple(a.disagreement for a in same if a.disagreement)
    if conflicts:
        note = "; ".join(
            t
            for t in (
                note,
                "the borders and the comb put the grid at different places ("
                + "; ".join(conflicts)
                + "), and the comb's place is the one given",
            )
            if t
        )
    kept = tuple(a.kept_place for a in same if a.kept_place)
    if kept:
        note = "; ".join(
            t
            for t in (
                note,
                "the borders and the comb put the grid at different places ("
                + "; ".join(kept)
                + "), and the borders' place is kept",
            )
            if t
        )
    why = "; ".join(dict.fromkeys(a.strength_reason for a in same if a.strength_reason))
    if value is not None or lead.period != JPEG_TILE:
        why = ""
    sources = {a.found_by or "borders" for a in same}
    found_by = None if lead.period != JPEG_TILE else sources.pop() if len(sources) == 1 else "both"
    no_rounding = found_by == "borders" and comb is not None and comb.known and not comb.found
    if no_rounding:
        note = "; ".join(t for t in (note, NO_ROUNDING_NOTE) if t)
    note = "; ".join(t for t in (note, _refusal_note(refused)) if t)
    return BlockGrid(
        rows, cols, columns, rows_axis, lead.period, direction, value, spread, left, top, note,
        quiet, any(a.lower_bound for a in same), tried, tile_tried, other,
        any(h for a, h in zip((columns, rows_axis), hidden, strict=True) if a in same), refused,
        tuple(others), comb, found_by, conflicts, why or None, kept, no_rounding,
    )  # fmt: skip


def analyze_grid(image: WorkingImage) -> BlockGrid:
    """The block grid of a working image: the borders' search joined with the DCT comb, which
    needs the stored 8-bit values (and is unknown for any other picture)."""
    comb = find_comb(image.stored, image.invalid)
    return find_grid(image.luma, image.invalid, image.white, comb)


def _in_levels(image: WorkingImage) -> float:
    return 255 / image.white


def starts_at(cut: int | None, period: int | None) -> int | None:
    """The column (or row) at which a tile starts, from the number cut from the left (or top):
    a picture cut by c columns has its first tile border after column period - c - 1 (mod
    period), so a tile starts at period - c. Only this is known of the cut: it could be c plus
    any multiple of the period."""
    return None if cut is None or period is None else (period - cut) % period


def grid_reading(grid: BlockGrid, image: WorkingImage) -> Result:
    """The reading `block_grid`: how much taller the jump across the tile borders is than the
    jump inside a tile, as a ratio less 1, at the period found; 0 when no period stands out.

    A picture whose jumps cannot be compared (no direction has a period with enough borders, or
    the tallest group of every period has a mean jump under FLOOR_LEVELS of 255) has no value and
    a failed check that says why. A picture whose tile insides are flat (a ramp saved as JPEG, a
    pixel-doubled enlargement) is measured: the strength is then taken against the floor and is
    a lower bound, which the details and the line say.
    """
    axes = (grid.columns, grid.rows)
    tested = [a for a in axes if a.tried > 0]
    typical = [a.typical for a in tested if a.typical is not None]
    quiet = grid.quiet
    details: dict[str, float | int | str | None] = {
        "period": grid.period,
        "direction": grid.direction,
        "strength": grid.strength if tested and not quiet else None,
        "strength_reason": grid.strength_reason,
        "cut_from_the_left": grid.cut_left,
        "cut_from_the_top": grid.cut_top,
        "grid_starts_at_column": starts_at(grid.cut_left, grid.period),
        "grid_starts_at_row": starts_at(grid.cut_top, grid.period),
        "strength_is_a_lower_bound": grid.lower_bound if grid.period is not None else None,
        "periods_tried": grid.tried,
        "jpeg_tile_size_was_tried": grid.tile_tried,
        "false_grids_allowed_per_picture": FALSE_RATE,
        "jump_cutoff_in_8bit_levels": JUMP_LEVELS,
        "in_8bit_factor": _in_levels(image),
        "note": grid.note or None,
        "other_period": None if grid.other is None else grid.other.period,
        "other_direction": None if grid.other is None else grid.other.direction,
        "other_strength": None if grid.other is None else grid.other.strength,
        "other_periods": "; ".join(
            f"{o.period} in the {'columns and rows' if o.direction == 'both' else o.direction}"
            for o in grid.others
        )
        or None,
        "eight_found_after_removing_another_period": int(grid.eight_after_removal),
        "jpeg_grid_found_by": grid.found_by,
        "jpeg_comb_found": _comb_found(grid),
        "jpeg_comb_z": None if grid.comb is None else grid.comb.z,
        "jpeg_comb_bar": None if grid.comb is None else grid.comb.bar,
        "jpeg_comb_tiles": None if grid.comb is None else grid.comb.tiles,
        "jpeg_comb_reason": None if grid.comb is None else grid.comb.reason,
        "jpeg_comb_distinct_tiles": None if grid.comb is None else grid.comb.distinct,
        "jpeg_grid_places_disagree": "; ".join((*grid.conflicts, *grid.kept)) or None,
        "jpeg_grid_place_kept_from_the_borders": "; ".join(grid.kept) or None,
        "eight_without_the_jpeg_rounding": grid.no_rounding if grid.period == JPEG_TILE else None,
        "eight_refused_for_a_repetition": "; ".join(
            f"{r.repeat} px in the {r.direction} (z {r.z:.3g})"
            + (f", beside the {r.beside}'s refusal" if r.beside else "")
            for r in grid.refused
        )
        or None,
        "rule": (
            "for each period from 2 to 32 the column borders (and the row borders) fall into "
            "groups by position; the tallest group's mean jump over the median of the others, "
            "less 1, is the strength; it counts when its rank excess passes the bar that holds "
            "0.01 false grids per picture over every period and offset tried; when a period "
            "other than 8 wins, the borders of its groups over the bar are taken out and 8 is "
            "read alone among the rest against the bar for its 8 offsets"
        ),
    }
    for a in axes:
        details[f"{a.name}_borders"] = a.borders
        details[f"{a.name}_periods_tried"] = a.periods
        details[f"{a.name}_period"] = a.period
        details[f"{a.name}_offset"] = a.offset
        details[f"{a.name}_z"] = a.z
        details[f"{a.name}_bar"] = a.bar
        details[f"{a.name}_significant"] = int(a.significant)
        details[f"{a.name}_strength"] = a.strength
        details[f"{a.name}_jumps_left_out_share"] = a.cut_share
        details[f"{a.name}_runner_up"] = a.runner_up
        details[f"{a.name}_reason"] = a.reason
    shares = [a.cut_share for a in tested if a.cut_share is not None]
    worst = max(shares) if shares else None
    said = []
    if grid.conflicts:
        said.append(
            "the comb's place is given where it is over the margin that overturns the borders: "
            + "; ".join(grid.conflicts)
        )
    if grid.kept:
        said.append(
            "the borders' place is kept where the comb's margin is smaller: " + "; ".join(grid.kept)
        )
    agree = Check(
        "borders_and_comb_agree_on_the_place",
        not said,
        "the borders and the comb put the grid at different places; " + "; ".join(said)
        if said
        else "the borders and the comb do not disagree on where the grid of 8 starts",
        float(len(grid.conflicts) + len(grid.kept)),
    )
    checks = (
        Check(
            "borders_enough_for_a_period",
            bool(tested),
            "; ".join(f"{a.name}: {a.periods} periods have {MIN_GROUP} borders each" for a in axes)
            if tested
            else "; ".join(f"{a.name}: {a.reason}" for a in axes),
            float(max((a.periods for a in axes), default=0)),
        ),
        Check(
            "few_jumps_left_out",
            worst is not None and worst <= MAX_CUT,
            "no jumps to compare"
            if worst is None
            else f"at most {worst:.1%} of the jumps are over {JUMP_LEVELS:.0f} of 255 and left "
            f"out as the picture's own edges; above {MAX_CUT:.0%} the mean is no longer of the "
            "quiet picture",
            worst,
        ),
        Check(
            "jumps_are_above_the_floor",
            bool(tested) and not quiet,
            "no direction was tested"
            if not tested
            else f"the tallest group's mean jump is under {FLOOR_LEVELS} of 255 in every period; a "
            "ratio of jumps says nothing"
            if quiet
            else f"the typical jump between neighbours is {max(typical) * _in_levels(image):.3g} "
            "of 255"
            + (
                "; the strength is taken against the floor, so it is a lower bound"
                if grid.lower_bound
                else ""
            ),
            max(typical) * _in_levels(image) if typical else None,
        ),
        agree,
    )
    if not tested or quiet:
        return Result("block_grid", None, "ratio", None, checks, details, BLIND_SPOTS)
    spread = grid.spread if grid.period is not None else None
    return Result("block_grid", grid.strength, "ratio", spread, checks, details, BLIND_SPOTS)


def _comb_found(grid: BlockGrid) -> bool | None:
    """Whether the comb found a grid; None when it could not be read (see its reason)."""
    return grid.comb.found if grid.comb is not None and grid.comb.known else None


def _comb_block(grid: BlockGrid) -> dict[str, Any] | None:
    comb = grid.comb
    if comb is None:
        return None
    return {
        "found": _comb_found(grid),
        "z": comb.z,
        "bar": comb.bar,
        "false_grids_allowed_per_picture": DCT_COMB_FALSE_RATE,
        "tiles_read": comb.tiles,
        "cut_from_the_left": comb.cut_left,
        "cut_from_the_top": comb.cut_top,
        "column_margin": comb.col_margin,
        "row_margin": comb.row_margin,
        "distinct_tiles": comb.distinct,
        "reason": comb.reason,
    }


def _jpeg_grid_block(grid: BlockGrid) -> dict[str, Any] | None:
    if grid.period != JPEG_TILE or grid.no_rounding:
        return None
    return {
        "found_by": grid.found_by,
        "places_disagree": [*grid.conflicts, *grid.kept] or None,
        "period": JPEG_TILE,
        "direction": grid.direction,
        "strength": grid.strength,
        "strength_spread": grid.spread,
        "cut_from_the_left": grid.cut_left,
        "cut_from_the_top": grid.cut_top,
        "found_after_removing_another_period": grid.eight_after_removal,
    }


def _other_block(other: OtherGrid) -> dict[str, Any]:
    return {
        "period": other.period,
        "direction": other.direction,
        "strength": other.strength,
        "strength_spread": other.spread,
        "cut_from_the_left": other.cut_left,
        "cut_from_the_top": other.cut_top,
        "grid_starts_at_column": starts_at(other.cut_left, other.period),
        "grid_starts_at_row": starts_at(other.cut_top, other.period),
        "strength_is_a_lower_bound": other.lower_bound,
        "meaning": "the scene's own repetition, or an enlargement's; not a JPEG tile",
    }


def _reading_holds(grid: BlockGrid) -> str | None:
    """What the reading's value is of, said so that it is true when the two directions show
    different periods: "the only period found" only when no other period is named."""
    if grid.period is None:
        return None
    if grid.others:
        many = "other periods" if len(grid.others) > 1 else "another period"
        what = "a repeat of 8" if grid.no_rounding else "the grid of 8, the JPEG's"
        return f"{what}, found beside {many}"
    shown = {a.period: a.name for a in (grid.columns, grid.rows) if a.significant}
    shown.pop(grid.period, None)
    if shown:
        named = " and ".join(f"period {q} in the {name}" for q, name in shown.items())
        return f"the period of the direction that stands out more; {named} is named in the note"
    return "the only period found"


def grid_block(grid: BlockGrid, image: WorkingImage) -> dict[str, Any]:
    """The `block_grid` entry of the report: whether a grid was found, its period, strength,
    the columns and rows cut from the left and top, and the search in each direction."""

    def axis(a: AxisGrid) -> dict[str, Any]:
        return {
            "borders": a.borders,
            "periods_tried": a.periods,
            "period": a.period,
            "offset": a.offset,
            "cut": a.cut,
            "strength": a.strength,
            "strength_spread": a.spread,
            "z": a.z,
            "bar": a.bar,
            "significant": a.significant,
            "period_taken_from_the_other_direction": a.from_the_other,
            "group_mean_jumps": list(a.groups),
            "jumps_left_out_share": a.cut_share,
            "runner_up": a.runner_up,
            "borders_taken_out_to_read_the_8": a.taken_out,
            "found_by": a.found_by if a.period == JPEG_TILE and a.significant else None,
            "places_disagree": a.disagreement or a.kept_place,
            "reason": a.reason,
        }

    found = grid.period is not None
    return {
        "found": found,
        "period": grid.period,
        "direction": grid.direction,
        "strength": grid.strength,
        "strength_spread": grid.spread,
        "cut_from_the_left": grid.cut_left,
        "cut_from_the_top": grid.cut_top,
        "cut_is_known_only_modulo_the_period": True,
        "grid_starts_at_column": starts_at(grid.cut_left, grid.period),
        "grid_starts_at_row": starts_at(grid.cut_top, grid.period),
        "jpeg_tile_size": found and grid.period == JPEG_TILE and not grid.no_rounding,
        "eight_without_the_jpeg_rounding": grid.no_rounding if grid.period == JPEG_TILE else None,
        "reading_holds": _reading_holds(grid),
        "jpeg_grid": _jpeg_grid_block(grid),
        "dct_comb": _comb_block(grid),
        "eight_refused": [
            {
                "direction": r.direction,
                "repetition_period": r.repeat,
                "z": r.z,
                "refused_because_of_the": r.beside,
            }
            for r in grid.refused
        ]
        or None,
        "repetition": None if grid.other is None else _other_block(grid.other),
        "repetitions": [_other_block(o) for o in grid.others] or None,
        "measured": not grid.quiet,
        "strength_is_a_lower_bound": grid.lower_bound if found else None,
        "periods_tried": grid.tried,
        "jpeg_tile_size_was_tried": grid.tile_tried,
        "note": grid.note or None,
        "columns": axis(grid.columns),
        "rows": axis(grid.rows),
        "meaning": (
            "a period of 8 is the tile size of a JPEG, unless the comb could read the picture and "
            "found no rounding in it (`eight_without_the_jpeg_rounding`), when it is a repeat of "
            "8 that may be the scene's own; any other period is the tile size "
            "of an enlarged JPEG (12 for 1.5 times), a different codec, a grid in the scene, or "
            "the enlargement itself (a picture enlarged without JPEG has a grid of its own); "
            "when a grid of 8 and another period are both found the reading holds the 8, which "
            "is the only one called a JPEG tile, and the other is listed as the repetition"
        ),
    }
