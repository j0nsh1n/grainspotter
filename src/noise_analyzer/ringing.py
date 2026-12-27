"""Ripples beside strong, straight edges (`ringing`).

Sharpening, a steep low-pass filter or a sinc-like enlarging leaves ripples beside an edge: the
brightness goes past the level of its side and comes back. One edge is too noisy to show them, so
they are read from the average edge of the picture.

Edge places. The gradient of the picture (a 3 x 3 Sobel stencil, in 8-bit levels per pixel) is
searched for local maxima along the gradient's own direction; the strongest of each 8 x 8 cell
with at least MIN_GRADIENT is a place, at most CAP of them (evenly picked when there are more).
A line through the ridge of the gradient over 2 HALF + 1 pixels along the edge gives its place and
direction; the direction is corrected by `theta - arctan(slope)`, the line being the ridge's
position across the edge against its position along it. A place is left out when its ridge
scatters from the line by over MAX_WOBBLE pixel (a bent edge), when the gradient on the way is
under MIN_STEADY of the middle's (a fading edge), or when the two halves of the edge cross the
middle of the step more than MAX_HALVES_APART pixel apart.

Profile. The mean brightness in 1 pixel bins of the distance d to the line, REACH pixels to each
side, over the 2 HALF + 1 pixels along it: M(d). The middle h is half the sum of the medians of
the two far sides; the edge is where M crosses h. The edge height a is the median of M beyond +13
less the median beyond -13, at least MIN_HEIGHT levels.

Each side on its own. Take off the straight line through the bins 12 to 21 and divide by a; sign
the result s * (M - line) / a with s = +1 for the bright side and -1 for the dark one, so that
"past its own flat level, away from the other side" is positive: u(t), t = 0 .. 21 the bin. A side
is left out when the line's slope is over 1% of a per pixel, when its far part is not quiet (the
root mean square of u over bins 12 to 21 beyond hypot(MAX_FAR, 1.5 x its scatter)), when its near
bins vary along the edge (the median of their scatter over bins 3 to 11 beyond twice the far
scatter plus 0.4%), when an invalid pixel is in the profile, or when over 10% of the pixels of
its bins 0 to 11 are pinned or piled at a limit (a clipped white page cannot show an overshoot).

The picture. The median of u of each block of BLOCK x BLOCK pixels and side; at least NEED blocks.
Over blocks, per bin, the mean of the values with the lowest and highest 20% left out, and its
scatter from the winsorised values: s_w / ((1 - 2 c / G) sqrt(G)), G the blocks and c = int(0.2 G).
In bins 1 to 11 a bin stands out when |mean| > max(K x scatter, LEAST). Runs of one sign are
swings. Leading negative swings are the foot of a blurred edge and do not count. No swing:
nothing. One swing: a HALO (unsharp masking, bicubic enlarging). Two or more: the brightness goes
past the level and back, RINGING. Its strength R is the root mean square of the mean profile from
the first swing to bin 11, less the scatter's square, a fraction of the edge height. The smallest
ripple that would show is the largest bar of bins 1 to 11, the bins of the edge's foot left out.

Physics the tests use: a step cut at f_c becomes 1/2 + Si(2 pi f_c t) / pi, with peaks of +8.9%,
-4.9%, +3.3% of a at t = 1/(2 f_c), 2/(2 f_c), ...; unsharp masking gives one swing, a blur none.
"""

import math
from dataclasses import dataclass

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.result import Check, Result

NAME = "ringing"
UNIT = "fraction of the edge height"

REACH = 22
HALF = 16
BINS = 2 * REACH
MIN_GRADIENT = 2.5
MIN_HEIGHT = 20.0
CELL = 8
CAP = 1500
MAX_WOBBLE = 0.35
MIN_STEADY = 0.4
MAX_SHIFT = 2.5
MAX_CENTRE = 1.5
MAX_HALVES_APART = 0.5
MAX_FAR = 0.02
MAX_SLOPE = 0.01
BLOCK = 64
NEED = 8
TRIM = 0.2
K = 4.0
LEAST = 0.003
NEAR_BINS = 12
MAX_PINNED = 0.1
WOULD_SHOW = 0.01
# Bin centres: the distance from the line to each bin of the profile, and of one side's bins.
X = np.arange(BINS) - REACH + 0.5
XS = np.arange(REACH) + 0.5
TREND = (XS >= 12) & (XS < 22)

# Offsets of the pixels that can lie in a profile: |d| < REACH + the shift (at most 4), |l| <= HALF.
_RANGE = 31
_OFFSETS = np.arange(-_RANGE, _RANGE + 1)
_DY, _DX = (v.ravel() for v in np.meshgrid(_OFFSETS, _OFFSETS, indexing="ij"))
# Places handled at a time: 64 x 3969 offsets of 8 bytes stay near 2 MB each array.
_CHUNK = 64
_CANDIDATES = 1_000_000

BORDER = REACH + 2
INVALID, PINNED = 1, 2

BLIND_SPOTS = (
    "text, thin lines, corners, curves and hair are not read: only straight, strong edges are",
    "lines of the scene that run beside many edges look like ripples",
    "edges that differ in sharpness, as in most photos, differ most beside the edge and hide the "
    "ripples there: the check ripples_would_show then fails, and with a reference the difference "
    "is taken edge by edge",
    "a halo with a weak ripple behind it counts as ringing, and the strength then holds the halo "
    "too: deepest_swing_back says how weak the ripple is",
    "ripples in a small part of the picture are averaged away by the mean over all blocks",
    "JPEG's ripples change from block to block and mostly do not show in the mean (tried at "
    "qualities 75 and 40)",
    "edges against a clipped white or black cannot show an overshoot and are left out",
)

RULE = (
    "ripples beside straight edges at least 20 levels high, read from the mean profile of the "
    "median of each 64 x 64 block: a bin stands out when its mean is over max(4 scatters, 0.3%) "
    "of the edge height; the runs of one sign past the edge's own foot are swings; two or more "
    "swings are ringing, one is a halo"
)

NOT_ENOUGH = (
    "fewer than {need} blocks of {block} x {block} pixels hold a straight, strong edge side that "
    "passes the rules, so no average edge can be read"
)


@dataclass(frozen=True)
class Places:
    """The edge places that passed, each with its line and the edge height, in 8-bit levels."""

    rows: np.ndarray
    columns: np.ndarray
    theta: np.ndarray
    shift: np.ndarray
    height: np.ndarray


@dataclass(frozen=True)
class Sides:
    """The usable sides of the places: which place, which side (+1 bright, -1 dark), u(t) and the
    id of the block the side lies in."""

    place: np.ndarray
    sign: np.ndarray
    u: np.ndarray
    block: np.ndarray


@dataclass(frozen=True)
class Profile:
    """The mean edge of the picture (or of the difference) and its swings."""

    swings: int
    strength: float
    over: float
    back: float
    blocks: int
    mean: np.ndarray
    scatter: np.ndarray
    smallest: float


@dataclass(frozen=True)
class Ringing:
    """What the search for edges found: the places and sides, why places were left out, the
    profile (None when too few blocks) and the number of candidate places before the rules."""

    places: Places
    sides: Sides
    left_out: dict[str, int]
    profile: Profile | None
    candidates: int
    levels_known: bool


def gradient(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Sobel gradient (x, then y) of `y`, in units of `y` per pixel, edges replicated."""
    p = np.pad(y, 1, mode="edge")

    def smooth(a: np.ndarray) -> np.ndarray:
        return (a[:-2] + 2 * a[1:-1] + a[2:]) / 4

    gx = smooth(p[:, 2:] - p[:, :-2]) / 2
    gy = smooth((p[2:] - p[:-2]).T).T / 2
    return gx, gy


def find_places(
    magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray, low: float = MIN_GRADIENT
) -> tuple[np.ndarray, np.ndarray]:
    """The pixels that are local maxima of the gradient along its own direction (at least `low`),
    the strongest of each CELL x CELL cell, away from the border; cell by cell, row by row."""
    height, width = magnitude.shape
    cells_h, cells_w = height // CELL, width // CELL
    flat = np.flatnonzero(magnitude >= low)
    rows, columns, strengths = [], [], []
    for start in range(0, flat.size, _CANDIDATES):
        part = flat[start : start + _CANDIDATES]
        i, j = np.divmod(part, width)
        inside = (i >= BORDER) & (i < height - BORDER) & (j >= BORDER) & (j < width - BORDER)
        inside &= (i < cells_h * CELL) & (j < cells_w * CELL)
        part, i, j = part[inside], i[inside], j[inside]
        angle = np.arctan2(gy.ravel()[part], gx.ravel()[part])
        step_j, step_i = np.rint(np.cos(angle)).astype(int), np.rint(np.sin(angle)).astype(int)
        here = magnitude[i, j]
        up = magnitude[np.clip(i + step_i, 0, height - 1), np.clip(j + step_j, 0, width - 1)]
        down = magnitude[np.clip(i - step_i, 0, height - 1), np.clip(j - step_j, 0, width - 1)]
        peak = (here >= up) & (here > down)
        rows.append(i[peak])
        columns.append(j[peak])
        strengths.append(here[peak])
    if not rows:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    i, j, s = np.concatenate(rows), np.concatenate(columns), np.concatenate(strengths)
    cell = (i // CELL) * cells_w + j // CELL
    within = (i % CELL) * CELL + j % CELL
    order = np.lexsort((within, -s, cell))
    first = np.ones(order.size, dtype=bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    chosen = order[first]
    return i[chosen], j[chosen]


def _cut(why: dict[str, int], reason: str, bad: np.ndarray, *arrays: np.ndarray):
    """Drops the entries where `bad`, counting them under `reason`."""
    count = int(np.count_nonzero(bad))
    if count:
        why[reason] = why.get(reason, 0) + count
    return tuple(a[~bad] for a in arrays)


def _ridge(m: np.ndarray, r: np.ndarray, c: np.ndarray, theta: np.ndarray):
    """A weighted straight line through the gradient's ridge along each edge: whether the
    window is not usable, the corrected angle, the line's place across the edge, the scatter of
    the ridge from the line and the weakest cross section's share of the median one."""
    cs, sn = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    along = np.arange(-HALF, HALF + 1)[None, :, None]
    across = np.arange(-3, 4)[None, None, :]
    rr, cc = r[:, None, None], c[:, None, None]
    x = np.rint(cc + along * -sn + across * cs).astype(int)
    y = np.rint(rr + along * cs + across * sn).astype(int)
    height, width = m.shape
    outside = ((x < 0) | (y < 0) | (x >= width) | (y >= height)).any(axis=(1, 2))
    x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    weight = m[y, x] ** 2
    total = weight.sum(2)
    unusable = outside | (total.min(1) <= 0)
    with np.errstate(all="ignore"):
        position = (weight * ((x - cc) * cs + (y - rr) * sn)).sum(2) / total
        a = along[0, :, 0]
        slope = (position * a).sum(1) / (a**2).sum()
        centre = position.mean(1)
        wobble = (position - (slope[:, None] * a + centre[:, None])).std(1)
        steady = np.sqrt(total.min(1) / np.median(total, axis=1))
    return unusable, theta - np.arctan(slope), centre, wobble, steady


@dataclass(frozen=True)
class Bins:
    """The profile of each place in 1 pixel bins of the distance to its line: mean, scatter of the
    mean, the means of the two halves along the edge, the pixels per bin, the pinned pixels per
    bin and the invalid pixels of the whole profile."""

    mean: np.ndarray
    error: np.ndarray
    first: np.ndarray
    second: np.ndarray
    count: np.ndarray
    pinned: np.ndarray
    invalid: np.ndarray

    def take(self, keep: np.ndarray) -> "Bins":
        return Bins(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))


def profile_bins(
    y: np.ndarray,
    flags: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    theta: np.ndarray,
    shift: np.ndarray,
) -> Bins:
    """The mean of `y` in 1 pixel bins of the distance to the line through (r, c) at angle theta,
    moved by `shift`, REACH pixels to each side and within HALF pixels along the line, for each
    place. `flags` holds INVALID and PINNED bits of each pixel. Pixels outside `y` are dropped."""
    places = r.size
    cs, sn = np.cos(theta)[:, None], np.sin(theta)[:, None]
    d = _DX * cs + _DY * sn - shift[:, None]
    lengthwise = -_DX * sn + _DY * cs
    rr, cc = r[:, None] + _DY, c[:, None] + _DX
    ok = (np.abs(d) < REACH) & (np.abs(lengthwise) <= HALF)
    ok &= (rr >= 0) & (cc >= 0) & (rr < y.shape[0]) & (cc < y.shape[1])
    place, _ = np.nonzero(ok)
    d, lengthwise, rr, cc = d[ok], lengthwise[ok], rr[ok], cc[ok]
    v = y[rr, cc]
    f = flags[rr, cc]
    key = place * BINS + np.floor(d + REACH).astype(int)
    size = places * BINS

    def count(k: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(k, w, size).reshape(places, BINS)

    n = count(key)
    wide = np.maximum(n, 1)
    mean = count(key, v) / wide
    square = count(key, v * v) / wide
    below = lengthwise < 0
    nb = count(key[below])
    first = count(key[below], v[below]) / np.maximum(nb, 1)
    second = count(key[~below], v[~below]) / np.maximum(n - nb, 1)
    pinned = count(key[(f & PINNED) > 0])
    invalid = np.bincount(place[(f & INVALID) > 0], minlength=places)
    error = np.sqrt(np.maximum(square - mean * mean, 0) / wide)
    return Bins(mean, error, first, second, n, pinned, invalid)


def crossing(profile: np.ndarray) -> np.ndarray:
    """Where each profile (a row) goes through the middle between its two far sides, nearest the
    centre of the step; NaN where it does not."""
    middle = (np.median(profile[:, X < -6], axis=1) + np.median(profile[:, X > 6], axis=1)) / 2
    places = np.arange(REACH - 4, REACH + 3)
    low, high = profile[:, places], profile[:, places + 1]
    through = (low <= middle[:, None]) & (middle[:, None] < high)
    score = np.where(through, np.abs(places - (REACH - 1)), 99)
    best = score.argmin(axis=1)
    i = places[best]
    rows = np.arange(profile.shape[0])
    with np.errstate(all="ignore"):
        z = X[i] + (middle - profile[rows, i]) / (profile[rows, i + 1] - profile[rows, i])
    return np.where(through.any(axis=1), z, np.nan)


def toward(q: np.ndarray, sign: int) -> np.ndarray:
    """The bins of one side of each profile, nearest the line first."""
    return q[:, REACH:] if sign > 0 else q[:, :REACH][:, ::-1]


_XT = XS[TREND]
_XC = _XT - _XT.mean()


def detrended(p: np.ndarray, height: np.ndarray, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """u(t) of the sides `p` (rows of bins, nearest first): the straight line through bins 12 to 21
    taken off, divided by the edge height and signed so that past the level is positive; and the
    slope of that line, in levels per pixel."""
    far = p[:, TREND]
    slope = ((far - far.mean(1, keepdims=True)) * _XC).sum(1) / (_XC**2).sum()
    line = far.mean(1, keepdims=True) - slope[:, None] * _XT.mean() + slope[:, None] * XS
    return sign * (p - line) / height[:, None], slope


class _Places:
    """The places of one chunk with what is known of each; `drop` takes out the ones a rule
    leaves out and counts them under its reason."""

    def __init__(self, why: dict[str, int], **fields: np.ndarray):
        self.why = why
        self.f: dict[str, np.ndarray | Bins] = dict(fields)

    def __getattr__(self, name: str):
        return self.f[name]

    def drop(self, reason: str, bad: np.ndarray) -> None:
        count = int(np.count_nonzero(bad))
        if count:
            self.why[reason] = self.why.get(reason, 0) + count
        keep = ~bad
        self.f = {k: (v.take(keep) if isinstance(v, Bins) else v[keep]) for k, v in self.f.items()}


def _sides(
    bins: Bins, height: np.ndarray, why: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two sides of each place through the side rules: the place's index, the sign and u."""
    places, signs, us = [], [], []
    for sign in (-1, 1):
        index = np.arange(height.size)
        p, e = toward(bins.mean, sign), toward(bins.error, sign)
        near = toward(bins.pinned, sign)[:, :NEAR_BINS].sum(1)
        seen = toward(bins.count, sign)[:, :NEAR_BINS].sum(1)
        index, p, e, a = _cut(why, "pinned or piled", near > MAX_PINNED * seen, index, p, e, height)
        u, slope = detrended(p, a, sign)
        se = e / a[:, None]
        far = np.sqrt((u[:, TREND] ** 2).mean(1))
        quiet = np.sqrt((se[:, TREND] ** 2).mean(1))
        index, u, se, far, quiet = _cut(
            why, "slope", np.abs(slope) > MAX_SLOPE * a, index, u, se, far, quiet
        )
        index, u, se, quiet = _cut(
            why, "busy far", far > np.hypot(MAX_FAR, 1.5 * quiet), index, u, se, quiet
        )
        index, u = _cut(
            why,
            "busy near",
            np.median(se[:, 3:NEAR_BINS], axis=1) > 2 * quiet + 0.004,
            index,
            u,
        )
        places.append(index)
        signs.append(np.full(index.size, sign))
        us.append(u)
    return np.concatenate(places), np.concatenate(signs), np.concatenate(us)


def _read_chunk(y, flags, gx, gy, m, r, c, why):
    """Edge places of one chunk through the place rules, then their sides through the side rules:
    the places kept (rows, columns, angle, shift, height) and the sides (place index, sign, u)."""
    around = np.array([-1, 0, 1])
    theta = np.arctan2(
        gy[r[:, None] + around, c[:, None]].mean(1), gx[r[:, None], c[:, None] + around].mean(1)
    )
    s = _Places(why, r=r, c=c)
    unusable, theta, shift, wobble, steady = _ridge(m, r, c, theta)
    s.f.update(theta=theta, shift=shift, wobble=wobble, steady=steady)
    s.drop("border", unusable)
    bent = (s.wobble > MAX_WOBBLE) | (s.steady < MIN_STEADY) | (np.abs(s.shift) > MAX_SHIFT)
    s.drop("not straight", bent)

    def read() -> None:
        s.f["bins"] = profile_bins(y, flags, s.r, s.c, s.theta, s.shift)
        s.drop("border", s.bins.count.min(1) < HALF)
        s.drop("invalid pixel", s.bins.invalid > 0)

    read()
    z = crossing(s.bins.mean)
    s.f["z"] = z
    s.drop("not straight", np.isnan(z) | (np.abs(z) > MAX_CENTRE))
    s.f["shift"] = s.shift + s.z
    read()
    za, zb = crossing(s.bins.first), crossing(s.bins.second)
    s.drop("not straight", np.isnan(za) | np.isnan(zb) | (np.abs(za - zb) > MAX_HALVES_APART))
    mean = s.bins.mean
    s.f["height"] = np.median(mean[:, X > 13], axis=1) - np.median(mean[:, X < -13], axis=1)
    s.drop("weak", s.height < MIN_HEIGHT)
    return (s.r, s.c, s.theta, s.shift, s.height), _sides(s.bins, s.height, why)


def read_places(y: np.ndarray, flags: np.ndarray, why: dict[str, int]) -> tuple[Places, Sides, int]:
    """Every edge place of the picture `y` (8-bit levels) through the rules: the places that have
    a side left, those sides, and how many places were found before the rules. `why` counts what
    was left out by reason."""
    gx, gy = gradient(y)
    m = np.hypot(gx, gy)
    rows, columns = find_places(m, gx, gy)
    found = int(rows.size)
    if found > CAP:
        pick = np.linspace(0, found - 1, CAP).astype(int)
        rows, columns = rows[pick], columns[pick]
    kept: list[tuple[np.ndarray, ...]] = []
    sides: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    offset = 0
    with np.errstate(all="ignore"):
        for start in range(0, rows.size, _CHUNK):
            r, c = rows[start : start + _CHUNK], columns[start : start + _CHUNK]
            here, (index, sign, u) = _read_chunk(y, flags, gx, gy, m, r, c, why)
            kept.append(here)
            sides.append((index + offset, sign, u))
            offset += here[0].size
    if not kept:
        empty = np.zeros(0)
        return (
            Places(*(empty.astype(int),) * 2, empty, empty, empty),
            Sides(empty.astype(int), empty.astype(int), np.zeros((0, REACH)), empty.astype(int)),
            found,
        )
    r, c, theta, shift, height = (np.concatenate(part) for part in zip(*kept, strict=True))
    place = np.concatenate([s[0] for s in sides])
    sign = np.concatenate([s[1] for s in sides])
    u = np.concatenate([s[2] for s in sides])
    used, place = np.unique(place, return_inverse=True)
    block = ((r[used][place] // BLOCK) * 65536 + c[used][place] // BLOCK) * 2 + (sign > 0)
    places = Places(r[used], c[used], theta[used], shift[used], height[used])
    return places, Sides(place.ravel(), sign, u, block), found


def read_profile(u: np.ndarray, block: np.ndarray) -> Profile | None:
    """The mean edge of the picture from the sides' u: the median of each block and side, the mean
    over the blocks with the lowest and highest TRIM left out, its scatter from the winsorised
    values, and the swings. None with fewer than NEED blocks."""
    if u.shape[0] == 0:
        return None
    order = np.argsort(block, kind="stable")
    sorted_blocks = block[order]
    starts = np.flatnonzero(np.r_[True, sorted_blocks[1:] != sorted_blocks[:-1]])
    count = starts.size
    if count < NEED:
        return None
    medians = np.array([np.median(part, axis=0) for part in np.split(u[order], starts[1:])])
    ranked = np.sort(medians, axis=0)
    cut = int(TRIM * count)
    kept = ranked[cut : count - cut]
    mean = kept.mean(0)
    wins = np.clip(ranked, kept[0], kept[-1])
    scatter = wins.std(0, ddof=1) / (1 - 2 * cut / count) / math.sqrt(count)
    limit = np.maximum(K * scatter, LEAST)
    big = np.where(np.abs(mean) > limit, np.sign(mean), 0)[1:NEAR_BINS]
    swings: list[list[int]] = []
    for i, sign in enumerate(big):
        if sign and (not swings or swings[-1][1] != sign):
            swings.append([i + 1, int(sign)])
    while swings and swings[0][1] < 0:
        swings.pop(0)
    start = swings[0][0] if swings else 2
    tail = mean[start:NEAR_BINS]
    past_foot = 1
    while past_foot < NEAR_BINS - 1 and big[past_foot - 1] < 0:
        past_foot += 1
    strength = (
        math.sqrt(max(0.0, float((tail**2 - scatter[start:NEAR_BINS] ** 2).mean())))
        if swings
        else 0.0
    )
    over = float(tail.max()) if swings else 0.0
    back = max([0.0] + [-float(mean[j]) for s in swings[1:2] for j in range(s[0], NEAR_BINS)])
    return Profile(
        len(swings),
        strength,
        over,
        back,
        count,
        mean,
        scatter,
        float(limit[past_foot:NEAR_BINS].max()),
    )


def value_of(profile: Profile) -> float:
    """R when the mean edge has two swings or more (ripples), else 0."""
    return profile.strength if profile.swings >= 2 else 0.0


def halo_of(profile: Profile) -> float:
    """R when the mean edge has exactly one swing (a halo), else 0."""
    return profile.strength if profile.swings == 1 else 0.0


def flags_of(image: WorkingImage) -> np.ndarray:
    """INVALID and PINNED bits of each pixel of the picture."""
    pinned = image.at_low | image.at_high | image.piled
    return image.invalid.astype(np.uint8) * INVALID | pinned.astype(np.uint8) * PINNED


def analyze_ringing(image: WorkingImage) -> Ringing:
    """The ripples beside the straight edges of one picture."""
    y = image.luma.astype(np.float64) * (255.0 / image.white)
    why: dict[str, int] = {}
    places, sides, found = read_places(y, flags_of(image), why)
    profile = read_profile(sides.u, sides.block)
    return Ringing(
        places, sides, why, profile, found, not (image.white_assumed and image.above_white)
    )


def profile_details(profile: Profile | None) -> dict[str, float | int]:
    """What the readings say of a profile: swings, strength of a halo, the highest point past the
    level, the deepest swing back, blocks and the smallest ripple that would be seen."""
    if profile is None:
        return {}
    return {
        "swings": profile.swings,
        "halo_strength": halo_of(profile),
        "highest_point_past_the_level": profile.over,
        "deepest_swing_back": profile.back,
        "blocks": profile.blocks,
        "smallest_ripple_seen": profile.smallest,
    }


def left_out_list(why: dict[str, int]) -> list[dict[str, float | int | str | None]]:
    """The places (or sides, for the side rules) left out, by reason."""
    return [{"reason": k, "count": v} for k, v in sorted(why.items())]


def profile_list(profile: Profile) -> list[dict[str, float | int | str | None]]:
    """The mean profile as a list: distance from the edge's line, height and scatter."""
    return [
        {
            "distance": float(XS[t]),
            "height": float(profile.mean[t]),
            "scatter": float(profile.scatter[t]),
        }
        for t in range(REACH)
    ]


def edge_checks(profile: Profile | None) -> tuple[Check, ...]:
    """`enough_straight_edges`, and `ripples_would_show` when there is a mean edge."""
    enough = Check(
        "enough_straight_edges",
        profile is not None,
        f"at least {NEED} blocks of {BLOCK} x {BLOCK} pixels hold a straight, strong edge side",
        None if profile is None else float(profile.blocks),
    )
    if profile is None:
        return (enough,)
    return (
        enough,
        Check(
            "ripples_would_show",
            profile.swings >= 2 or profile.smallest <= WOULD_SHOW,
            "ripples were found, or one of "
            f"{WOULD_SHOW:.0%} of the edge height would stand out of the scatter of the mean edge "
            "at every distance from the edge's foot to 11 pixels",
            profile.smallest,
        ),
    )


def ringing_reading(found: Ringing, image: WorkingImage) -> Result:
    """The reading `ringing`: the strength of the ripples beside straight edges, a fraction of the
    edge height; 0 for a halo or none; no value when too few blocks hold a usable edge."""
    profile = found.profile
    heights = found.places.height
    details: dict[str, float | int | str | None | list] = {
        "places_found": found.candidates,
        "places_read": int(found.places.rows.size),
        "edge_sides_used": int(found.sides.u.shape[0]),
        "left_out": left_out_list(found.left_out),
        "edge_height_median_in_8bit_levels": float(np.median(heights))
        if heights.size and found.levels_known
        else None,
        "rule": RULE,
    }
    checks = edge_checks(profile)
    if profile is None:
        details["reason"] = NOT_ENOUGH.format(need=NEED, block=BLOCK)
        return Result(NAME, None, UNIT, None, checks, details, BLIND_SPOTS)
    details.update(profile_details(profile))
    return Result(NAME, value_of(profile), UNIT, None, checks, details, BLIND_SPOTS)


def ringing_block(found: Ringing) -> dict:
    """The `ringing` entry of the report: the mean profile of the usable edge sides."""
    profile = found.profile
    return {
        "unit": UNIT,
        "profile": None if profile is None else profile_list(profile),
        "swings": None if profile is None else profile.swings,
        "edge_sides_used": int(found.sides.u.shape[0]),
        "blocks": None if profile is None else profile.blocks,
        "rule": RULE,
        "note": "the mean of the median of each block of 64 x 64 pixels and side, for each bin of "
        "1 pixel at the distance given from the edge, as a fraction of the edge height; positive "
        "is past the side's own flat level, away from the other side",
    }
