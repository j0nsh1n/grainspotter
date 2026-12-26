"""How faint a wave may be and still be found: the height at which 19 of 20 are.

The search of `periodic` misses waves that are too faint, and until now did not say how faint is
too faint. This module answers for one picture, for each band of periods (2 to 5, 5 to 10, 10 to
20 and 20 to 40 pixels): the height that a cosine over the whole picture needs for 19 of 20 such
waves to be found. Nothing here searches again; it reads the spectra, floors, bars and counts that
the search already made, and it adds no check that can fail: it is a stated limit.

The derivation, step by step.

1. Where a wave lies. A wave of one frequency falls on one bin of the spectrum, a little off its
   centre. For each band, PLACES frequencies are drawn: the period log-uniform in the band (each
   doubling of the period counts the same), the direction uniform, keeping only those the search
   looks at (at least MIN_RADIUS bins from the centre and under half a cycle per pixel). The draw
   uses a fixed seed, so a picture always gives the same numbers.

2. What a bin must reach. The search lets a bin through when it passes every test: the first bar
   over the floor; the line test, against the bins along each of the 9 lines to the centre and its
   copies (the rule is `periodic._line_needs`, the same function the search asks the other way
   round); the ring test; and being the strongest bin within MERGE bins. The bars are those of the
   chance the search itself used on this picture, so the power a bin needs is read off the very
   numbers the search compared with. Passing all of them means passing the largest of the powers
   each demands.

3. What height that takes. A wave of height A (a cosine of amplitude A) adds to its bin a number
   of size A S1 / 2 times the window's response at the wave's offset from the bin centre (S1 the
   sum of the window; the offsets are the drawn place less the bin's centre, in each direction).
   The bin already holds what the noise and the scene put there, a number of size a, and the wave
   comes with any phase: with c the cosine of the angle between the two, the power of the sum is
   a^2 + 2 a w c + w^2 for a wave of size w. Setting it to the power needed gives
   w = -a c + sqrt(a^2 c^2 - a^2 + need), and A = 2 w / (S1 x window response in v x in u). The
   noise can help a wave over the bar or hold it back, which is why a phase is drawn too.

4. The second search. The second pass (`quiet`) searches the picture with the scene's loud places
   held down. The same is done there at its own bars and floor, and the height found is divided by
   what that pass does to a wave (`quiet.QuietPicture.gain` x `kept`) to be a height in the
   picture itself. A wave is found if either search finds it, so the smaller of the two heights
   counts. When the second pass did not run or was not used, only the first counts.

5. The statement. For each band, the 0.95 quantile of the heights over its places: a wave of
   that height is over the bar at 95 of 100 places. (It is the higher of the two neighbouring
   values, so that a place where no height can pass is never skipped.) A band with fewer than
   MIN_PLACES places in the searched part of the spectrum (a small picture, or a period that makes
   few cycles across it) gets no number and says so.

Tried out on 192 waves planted in four kinds of pictures (white noise, text-like marks, soft
coloured noise, detail on a calm ground): 91% were found at the stated height, 100% at 1.4 times
it, 55% at 0.7 times and 25% at half of it (`tests/test_wavelimit.py` plants the first and last).

What the limit is not. It is for a wave of the same size over the whole picture; a wave in a part
of the picture, and lines on every n-th row, are not covered. It speaks of the scene as it is in
this picture, at the places drawn, and says nothing of other pictures.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from noise_analyzer.periodic import (
    LIMIT_BANDS,
    MERGE,
    MIN_RADIUS,
    BandLimit,
    Waves,
    _gather,
    _hann_kernel,
    _line_chance,
    _line_needs,
    _origins,
    _ring_bar,
    _ring_test,
    _Spectrum,
)

# Places drawn in each band, and the fewest of them that must lie in the searched part of the
# spectrum for a number to be stated.
PLACES = 300
MIN_PLACES = 100
# The share of places a wave of the stated height must be over the bar at.
SHARE = 0.95
# The seed of the draw: a constant, so that a picture always gives the same numbers.
SEED = 0
# A period of 2 is half a cycle per pixel, where a wave and its mirror image are one; the draw
# starts a little above it.
SHORTEST_PERIOD = 2.05
# The most cycles per pixel in one direction that the search looks at.
HALF_CYCLE = 0.5


@dataclass(frozen=True)
class Searched:
    """One search of the picture: its spectrum, what it found (the bar and the counts it used),
    the chance it was given and, for the second search, what it did to a wave's height (the gain
    at each bin of the spectrum and the share kept, see `quiet.QuietPicture`)."""

    spec: _Spectrum
    found: Waves
    rate: float
    gain: np.ndarray | None = field(default=None, repr=False)
    kept: float = 1.0


def power_needed(search: Searched, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The power a bin (v, u) must have to pass every test of `search`: the largest of the first
    bar over the floor, what the line test demands at each of the 9 origins, the ring bar over the
    ring test and the strongest bin within MERGE."""
    spec, found = search.spec, search.found
    rows, cols = spec.rows, spec.cols
    floor = spec.floor_median[np.mod(v, rows), u]
    chance = _line_chance(search.rate, found.merged, found.candidates)
    need = found.bar_first * floor
    for origin in _origins(rows, cols):
        line = _line_needs(spec.power, v, u, floor, rows, cols, origin, chance)
        both = np.maximum(
            np.minimum(line.by_bins, line.by_pairs),
            np.minimum(line.high_by_bins, line.high_by_pairs),
        )
        need = np.maximum(need, both)
    need = np.maximum(need, _ring_bar(chance) * _ring_test(spec.power, v, u, rows, cols))
    for dv in range(-MERGE, MERGE + 1):
        for du in range(-MERGE, MERGE + 1):
            if dv or du:
                need = np.maximum(need, _gather(spec.power, v + dv, u + du, rows, cols))
    return np.where(np.isnan(need), np.inf, need)


def height_for(
    search: Searched,
    need: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    off_v: np.ndarray,
    off_u: np.ndarray,
    phase: np.ndarray,
) -> np.ndarray:
    """The height of a cosine whose peak, added to what the bin (v, u) holds already with the
    angle `phase` between the two, reaches the power `need`; the wave lies `off_v` and `off_u`
    bins from the bin's centre."""
    spec = search.spec
    a = np.sqrt(spec.power[np.mod(v, spec.rows), u])
    c = np.cos(phase)
    w = -a * c + np.sqrt(np.maximum(a * a * c * c - a * a + need, 0.0))
    return 2 * np.maximum(w, 0.0) / spec.s1 / (_hann_kernel(off_v) * _hann_kernel(off_u))


def _places(
    rng: np.random.Generator, rows: int, cols: int, low: float, high: float
) -> tuple[np.ndarray, np.ndarray]:
    """PLACES frequencies (v, u in bins, fractional) of the band, the ones the search looks at."""
    period = np.exp(rng.uniform(math.log(max(low, SHORTEST_PERIOD)), math.log(high), PLACES))
    direction = rng.uniform(-math.pi / 2, math.pi / 2, PLACES)
    fx, fy = np.cos(direction) / period, np.sin(direction) / period
    keep = (np.abs(fy) < HALF_CYCLE) & (fx < HALF_CYCLE)
    keep &= np.hypot(fx * cols, fy * rows) >= MIN_RADIUS
    return fy[keep] * rows, fx[keep] * cols


def wave_limits(
    first: Searched, second: Searched | None = None, white: float | None = None
) -> tuple[BandLimit, ...]:
    """The height of a wave over the whole picture that 19 of 20 are found at, for each of
    LIMIT_BANDS (periods in pixels), in file units, from the first search and, when the second
    pass was used, the second (`second`, whose heights are turned back to the picture's).

    `white` is the picture's full range in file units. A cosine of a height over half of it does
    not fit into the range (it goes below 0 or above the full scale), so a band whose stated
    height would be over that gets no height; None leaves the heights as they are."""
    rows, cols = first.spec.rows, first.spec.cols
    rng = np.random.default_rng(SEED)
    out = []
    for low, high in LIMIT_BANDS:
        at_v, at_u = _places(rng, rows, cols, low, high)
        v, u = np.rint(at_v).astype(np.int64), np.rint(at_u).astype(np.int64)
        phase_first = rng.uniform(0, 2 * math.pi, u.size)
        phase_second = rng.uniform(0, 2 * math.pi, u.size)
        if u.size < MIN_PLACES:
            out.append(
                BandLimit(
                    low,
                    high,
                    None,
                    int(u.size),
                    f"only {u.size} of {PLACES} places drawn for this band lie in the part of "
                    f"the spectrum that is searched (a wave needs at least {MIN_RADIUS:g} cycles "
                    f"across the picture) and {MIN_PLACES} are needed",
                )
            )
            continue
        off_v, off_u = at_v - v, at_u - u
        heights = height_for(first, power_needed(first, v, u), v, u, off_v, off_u, phase_first)
        if second is not None and second.gain is not None:
            again = height_for(
                second, power_needed(second, v, u), v, u, off_v, off_u, phase_second
            ) / (second.gain[np.mod(v, rows), u] * second.kept)
            heights = np.minimum(heights, again)
        heights = np.where(np.isnan(heights), np.inf, heights)
        stated = float(np.quantile(heights, SHARE, method="higher"))
        if math.isfinite(stated) and white is not None and stated > white / 2:
            out.append(
                BandLimit(
                    low,
                    high,
                    None,
                    int(u.size),
                    f"a wave found 19 times in 20 here would need a height over half the full "
                    f"range ({white / 2:g} in file units), and no wave that fits into the "
                    "picture's range would be found 19 times in 20",
                )
            )
        elif math.isfinite(stated):
            out.append(BandLimit(low, high, stated, int(u.size)))
        else:
            out.append(
                BandLimit(
                    low,
                    high,
                    None,
                    int(u.size),
                    "more than 1 place in 20 of this band cannot pass the tests at any height",
                )
            )
    return tuple(out)


def limit_words(limits: tuple[BandLimit, ...], scale: float | None) -> str:
    """The limits in plain words for the printed line, `scale` turning file units into 8-bit
    levels (None: the units are left as they are), or an empty text where there are none."""
    if not limits:
        return ""
    unit = "" if scale is None else " levels"
    factor = scale or 1.0
    stated = [(b, b.height * factor) for b in limits if b.height is not None]
    unstated = [b for b in limits if b.height is None]
    if not stated:
        return f"no height is stated for the weakest wave found ({unstated[0].reason})"
    parts = []
    for i, (b, height) in enumerate(stated):
        if i == 0:
            parts.append(f"{height:.2g}{unit} (period {b.period_from:g} to {b.period_to:g} pixels)")
        else:
            parts.append(f"{height:.2g} ({b.period_from:g} to {b.period_to:g})")
    text = "a wave over the whole picture is found 19 times in 20 from " + ", ".join(parts)
    for b in unstated:
        text += (
            f"; for period {b.period_from:g} to {b.period_to:g} pixels no height is stated "
            f"({b.reason})"
        )
    return text
