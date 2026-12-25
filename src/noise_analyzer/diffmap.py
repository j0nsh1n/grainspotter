"""The difference map: where the difference between two aligned pictures is, and of what kind.

The input is the test picture y and the reference x brought to y's place, x_s, with the gain g
and offset b of the model y = g x_s + b + n. The pictures are cut into tiles of about 32 x 32
pixels, with edges placed so that every pixel lies in one tile. In a tile with n usable
pixels, with xh = x_s - mean(x_s), yh = y - mean(y) and Sxx = sum xh^2:

    d = mean(y) - g mean(x_s) - b     the brightness part; scatter sigma / sqrt(n)
    t = sum(xh yh) / Sxx              the local slope of the detail; scatter sigma / sqrt(Sxx)
    r = yh - t xh                     the part that is not in the reference
    u^2 = sum r^2 / (n - 2)

r is orthogonal to xh and to 1, so exactly, in every tile,

    sum (y - g x_s - b)^2 = n d^2 + (t - g)^2 Sxx + sum r^2

and over all tiles the three parts add up to the mean square of the whole aligned difference.
Where t cannot be read (its scatter u / sqrt(Sxx) above a tenth of g, or Sxx nothing), t = g is
used: the detail part is 0, all the difference there counts as unrelated, and u^2 divides by
n - 1. The identity holds either way.

The functions take arrays only; compare.py builds the arrays from the pictures.
"""

import math
from dataclasses import dataclass

import numpy as np

# Tiles are this many pixels on a side, give or take what it takes to cover the picture.
TILE = 32
# t is read in a tile when its scatter is at most this share of g.
MAX_SLOPE_SPREAD = 0.1
# A tile whose reference varies by less than this (full scale 1) has no detail to fit.
FLAT_SD = 1e-6
# The resampling kernel reaches this many pixels each side of the centre.
KERNEL_HALF = 12
# Kaiser window shape of the kernel.
KAISER_BETA = 8.0
# The kernel is judged on detail up to this frequency, in cycles per pixel.
BAND = 0.4
# The kernel's amplitude error for any fraction of a pixel within half a pixel, up to BAND,
# measured on a picture of random sinusoids in test_diffmap.py.
KERNEL_ERROR = 4e-4

# A fraction of a pixel this small is taken as 0: not moving the picture leaves less than the
# kernel's own error (2 pi 0.4 times 1e-4 is 2.5e-4 of the amplitude of the finest detail kept).
NO_FRACTION = 1e-4

PARTS = ("brightness", "detail", "unrelated")


def tile_edges(n: int, size: int = TILE) -> np.ndarray:
    """Edges of tiles covering 0..n, each about `size` wide; one tile when n is under 1.5 sizes."""
    count = max(1, int(n / size + 0.5))
    return np.rint(np.linspace(0, n, count + 1)).astype(np.int64)


def kernel(fraction: float, half: int = KERNEL_HALF, beta: float = KAISER_BETA) -> np.ndarray:
    """Weights w[m] for m = -half..half so that sum w[m] x[p + m] is x at p - fraction.

    A Kaiser windowed sinc, scaled to sum to 1 so that a constant stays constant. For
    |fraction| up to half a pixel it holds amplitudes below `BAND` to within KERNEL_ERROR.
    """
    m = np.arange(-half, half + 1)
    t = -fraction - m
    reach = half + 1.0
    window = np.i0(beta * np.sqrt(np.clip(1 - (t / reach) ** 2, 0, None))) / np.i0(beta)
    w = np.sinc(t) * window
    return w / w.sum()


def kernel_error(fraction: float, band: float = BAND) -> float:
    """The largest amplitude error of the kernel for waves up to `band` cycles per pixel.

    A wave exp(2 pi i f p) comes out of the kernel as H(f) exp(2 pi i f p); the ideal H is
    exp(-2 pi i f fraction), and the error is |H - ideal| (an amplitude relative to the wave's).
    """
    f = np.linspace(0, band, 401)
    m = np.arange(-KERNEL_HALF, KERNEL_HALF + 1)
    response = (kernel(fraction)[None, :] * np.exp(2j * np.pi * f[:, None] * m[None, :])).sum(1)
    return float(np.abs(response - np.exp(-2j * np.pi * f * fraction)).max())


def _fast_length(n: int) -> int:
    """The smallest length from n up of the form 2^a 3^b 5^c, which the FFT does quickly."""
    best = 2 * n
    a = 1
    while a < best:
        b = a
        while b < best:
            c = b
            while c < best:
                if c >= n:
                    best = c
                c *= 5
            b *= 3
        a *= 2
    return best


def _response(fraction: float, length: int, half_spectrum: bool) -> np.ndarray:
    freqs = np.fft.rfftfreq(length) if half_spectrum else np.fft.fftfreq(length)
    m = np.arange(-KERNEL_HALF, KERNEL_HALF + 1)
    return (kernel(fraction)[None, :] * np.exp(2j * np.pi * freqs[:, None] * m[None, :])).sum(1)


def moves(fraction: float) -> bool:
    """Whether a fraction of a pixel is large enough to be worth resampling for."""
    return abs(fraction) > NO_FRACTION


def resample(
    a: np.ndarray, fraction_rows: float, fraction_columns: float
) -> tuple[np.ndarray, tuple[int, int]]:
    """`a` seen from a point `fraction` of a pixel behind: out[p] = a[p - fraction].

    Along an axis whose fraction is 0 (or at most NO_FRACTION) nothing is done and nothing is
    dropped. Along
    the other, the kernel needs KERNEL_HALF pixels each side, so that many are cut from both
    ends. Returns the picture and the margins cut (rows, columns).
    """
    fraction_rows = fraction_rows if moves(fraction_rows) else 0.0
    fraction_columns = fraction_columns if moves(fraction_columns) else 0.0
    margins = (
        KERNEL_HALF if fraction_rows != 0 else 0,
        KERNEL_HALF if fraction_columns != 0 else 0,
    )
    rows, columns = a.shape
    if margins == (0, 0):
        return a, margins
    if rows <= 2 * margins[0] or columns <= 2 * margins[1]:
        return a[:0, :0], margins
    shape = (_fast_length(rows), _fast_length(columns))
    spectrum = np.fft.rfft2(a, s=shape)
    if fraction_rows != 0:
        spectrum *= _response(fraction_rows, shape[0], False)[:, None]
    if fraction_columns != 0:
        spectrum *= _response(fraction_columns, shape[1], True)[None, :]
    out = np.fft.irfft2(spectrum, s=shape)[:rows, :columns]
    return out[margins[0] : rows - margins[0], margins[1] : columns - margins[1]], margins


def _any_in_reach(bad: np.ndarray, reach: int, axis: int) -> np.ndarray:
    """True where a True of `bad` lies within `reach` pixels along `axis`."""
    padded = np.pad(bad, [(reach, reach) if k == axis else (0, 0) for k in range(2)])
    count = np.cumsum(padded, axis=axis, dtype=np.int32)
    size = bad.shape[axis]
    upper = np.take(count, np.arange(2 * reach, 2 * reach + size), axis=axis)
    lower = np.take(count, np.arange(0, size), axis=axis) - np.take(
        padded, np.arange(0, size), axis=axis
    )
    return (upper - lower) > 0


def kernel_reach_clear(
    usable: np.ndarray, fraction_rows: float, fraction_columns: float
) -> np.ndarray:
    """Pixels with a value everywhere within the kernel's reach along the resampled axes."""
    bad = ~usable
    for axis, fraction in ((0, fraction_rows), (1, fraction_columns)):
        if moves(fraction) and bad.any():
            bad = _any_in_reach(bad, KERNEL_HALF, axis)
    return ~bad


def _tile_sums(a: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    return np.add.reduceat(np.add.reduceat(a, rows[:-1], axis=0), columns[:-1], axis=1)


@dataclass(frozen=True)
class TileSplit:
    """The three parts of the aligned difference in every tile.

    The grids are (tile rows, tile columns); `rows` and `columns` are the tile edges in the
    arrays the split was made from. A value is NaN where the tile has too few pixels for it.
    `slope` is t, or g where the tile could not read it (`readable` False). The `*_ss` grids are
    the three sums of squares of the identity, so their sum over all tiles is
    sum (y - g x_s - b)^2.
    """

    rows: np.ndarray
    columns: np.ndarray
    gain: float
    offset: float
    pixels: np.ndarray
    brightness: np.ndarray
    slope: np.ndarray
    unrelated: np.ndarray
    readable: np.ndarray
    brightness_ss: np.ndarray
    detail_ss: np.ndarray
    unrelated_ss: np.ndarray
    sxx: np.ndarray
    variance: np.ndarray

    @property
    def total_pixels(self) -> int:
        return int(self.pixels.sum())

    def part_ss(self, part: str) -> float:
        return float(
            {
                "brightness": self.brightness_ss,
                "detail": self.detail_ss,
                "unrelated": self.unrelated_ss,
            }[part].sum()
        )

    @property
    def total_ss(self) -> float:
        return sum(self.part_ss(p) for p in PARTS)

    def mean_square(self, part: str) -> float:
        n = self.total_pixels
        return self.part_ss(part) / n if n else 0.0

    @property
    def unreadable_tiles(self) -> int:
        return int(np.count_nonzero((self.pixels > 0) & ~self.readable))

    @property
    def tiles(self) -> int:
        return int(np.count_nonzero(self.pixels > 0))

    def slope_over_gain(self) -> np.ndarray:
        """t / g in the tiles that read it, NaN elsewhere (also where g is nothing)."""
        if abs(self.gain) < 1e-9:
            return np.full(self.slope.shape, np.nan)
        return np.where(self.readable, self.slope / self.gain, np.nan)

    def spread(self, part: str) -> float | None:
        """The scatter, from chance alone, of the root mean square of one part.

        Each tile's sum of squares is sigma^2 times a chi-square, with the tile's own u^2
        standing for sigma^2. n d^2 and (t - g)^2 Sxx are chi-square with 1 degree of freedom
        and a shift of lambda, which has the variance sigma^4 (2 + 4 lambda); lambda is
        estimated as the part's excess over 1, which is 0 on average for noise alone, so it
        is not cut at 0. The sum of r^2 has n - 2 degrees of freedom (n - 1 where t = g). The
        variances add over tiles and the delta rule turns the mean square's scatter into
        the root's.
        """
        n_total = self.total_pixels
        value = self.mean_square(part)
        if n_total == 0:
            return None
        if value == 0:
            return 0.0
        s2 = np.nan_to_num(self.variance)
        if part == "unrelated":
            dof = np.where(self.readable, self.pixels - 2, self.pixels - 1)
            var = 2 * s2**2 * np.maximum(dof, 0)
        else:
            q = self.brightness_ss if part == "brightness" else self.detail_ss
            lam = np.divide(q, s2, out=np.zeros_like(q), where=s2 > 0) - 1
            counted = self.readable if part == "detail" else self.pixels > 0
            var = np.where(counted, s2**2 * (2 + 4 * lam), 0.0)
        return float(math.sqrt(max(float(var.sum()), 0.0)) / n_total / (2 * math.sqrt(value)))


def split_tiles(
    x_s: np.ndarray,
    y: np.ndarray,
    usable: np.ndarray,
    gain: float = 1.0,
    offset: float = 0.0,
    size: int = TILE,
) -> TileSplit:
    """Cuts the pictures into tiles and splits the difference into its three parts in each."""
    rows, columns = tile_edges(y.shape[0], size), tile_edges(y.shape[1], size)
    m = usable.astype(np.float64)
    keep = usable
    cx = float(x_s[keep].mean()) if keep.any() else 0.0
    cy = float(y[keep].mean()) if keep.any() else 0.0
    xc, yc = np.where(keep, x_s - cx, 0.0), np.where(keep, y - cy, 0.0)
    n = _tile_sums(m, rows, columns)
    sx, sy = _tile_sums(xc, rows, columns), _tile_sums(yc, rows, columns)
    sxx = _tile_sums(xc * xc, rows, columns)
    sxy = _tile_sums(xc * yc, rows, columns)
    syy = _tile_sums(yc * yc, rows, columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        has = n > 0
        mean_x, mean_y = sx / n, sy / n
        d = (mean_y + cy) - gain * (mean_x + cx) - offset
        cxx, cxy, cyy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
        slope = cxy / cxx
        free = cyy - cxy * cxy / cxx
        taken = cyy - 2 * gain * cxy + gain * gain * cxx
        var_read = np.maximum(free, 0) / (n - 2)
        spread = np.sqrt(var_read) / np.sqrt(cxx)
        readable = (
            (n >= 3)
            & (cxx > n * FLAT_SD**2)
            & (abs(gain) >= 1e-9)
            & (spread <= MAX_SLOPE_SPREAD * abs(gain))
        )
        used = np.where(readable, slope, gain)
        unrelated_ss = np.where(readable, np.maximum(free, 0), np.maximum(taken, 0))
        detail_ss = np.where(readable, (slope - gain) ** 2 * cxx, 0.0)
        variance = unrelated_ss / np.where(readable, n - 2, n - 1)
        u = np.where(n >= 2, np.sqrt(variance), np.nan)
        brightness_ss = np.where(has, n * d * d, 0.0)
    nothing = ~has
    return TileSplit(
        rows,
        columns,
        gain,
        offset,
        n.astype(np.int64),
        np.where(nothing, np.nan, d),
        np.where(nothing, np.nan, used),
        u,
        readable & has,
        brightness_ss,
        np.where(nothing, 0.0, detail_ss),
        np.where(nothing, 0.0, unrelated_ss),
        np.where(nothing, 0.0, cxx),
        np.where(n >= 2, variance, np.nan),
    )


def top_tiles(split: TileSplit, count: int = 5) -> list[dict[str, float | int | str]]:
    """The tiles that hold most of the squared difference, in the arrays' coordinates.

    `share` is the tile's part of the total sum of squares and `largest` names the part of the
    three that is biggest in that tile.
    """
    total = split.total_ss
    stack = np.stack([split.brightness_ss, split.detail_ss, split.unrelated_ss])
    per_tile = stack.sum(axis=0)
    order = np.argsort(-per_tile, axis=None, kind="stable")[:count]
    found = []
    for flat in order:
        i, j = divmod(int(flat), per_tile.shape[1])
        if per_tile[i, j] <= 0:
            break
        found.append(
            {
                "x": int(split.columns[j]),
                "y": int(split.rows[i]),
                "width": int(split.columns[j + 1] - split.columns[j]),
                "height": int(split.rows[i + 1] - split.rows[i]),
                "share": float(per_tile[i, j] / total),
                "largest": PARTS[int(np.argmax(stack[:, i, j]))],
            }
        )
    return found


@dataclass(frozen=True)
class DifferenceMap:
    """A split into tiles, and where its arrays sit in the test picture.

    `row0` and `column0` are the test-picture coordinates of the arrays' top-left pixel;
    `resampled` says along which axes x was moved by a fraction of a pixel.
    """

    split: TileSplit
    row0: int
    column0: int
    resampled: tuple[bool, bool]
    gain_known: bool

    def tiles_in_picture(self, tile: dict[str, float | int | str]) -> dict[str, float | int | str]:
        return {**tile, "x": int(tile["x"]) + self.column0, "y": int(tile["y"]) + self.row0}

    def top(self, count: int = 5) -> list[dict[str, float | int | str]]:
        """The `count` tiles that hold most of the squared difference, in test-picture pixels."""
        return [self.tiles_in_picture(tile) for tile in top_tiles(self.split, count)]


def grid_list(grid: np.ndarray) -> list[list[float | None]]:
    """A grid as nested lists, with None where it holds NaN."""
    return [[None if not math.isfinite(v) else float(v) for v in row] for row in grid]
