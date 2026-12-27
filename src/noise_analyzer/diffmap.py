"""The difference map: where the difference between two aligned pictures is, and of what kind.

The input is the test picture y and the reference x brought to y's place, x_s, with the gain g
and offset b of the model y = g x_s + b + n. The pictures are cut into tiles of about 32 x 32
pixels, with edges placed so that every pixel lies in one tile. In a tile with n usable pixels
the reference is split into three bands of fineness, with G_s a Gaussian blur of s pixels
(weighted over the usable pixels, so a hole or the picture's edge adds nothing):

    b1 = x_s - G_0.7 x_s    b2 = G_0.7 x_s - G_1.4 x_s    b3 = G_1.4 x_s    (b1 + b2 + b3 = x_s)

Take the tile mean off x_s, y and each band (the results are xh, yh and bh_j) and fit
yh = t1 bh1 + t2 bh2 + t3 bh3 by least squares. The slopes t_j say how much of each band the
test picture kept, so a blur, which takes more from the fine bands, is read as lost detail and
not as something unrelated. With d = mean(y) - g mean(x_s) - b and r the fit's residual,

    y - g x_s - b = d + sum_j (t_j - g) bh_j + r

r is orthogonal to 1 and to every band, so exactly, in every tile,

    sum (y - g x_s - b)^2 = n d^2 + sum (sum_j (t_j - g) bh_j)^2 + sum r^2

(brightness, detail, unrelated) and over all tiles the three parts add up to the mean square of
the whole aligned difference. A direction the tile does not hold (an eigenvalue of the 3 x 3
matrix of band products at nothing) is left out of the fit, so the fit has `rank` directions
(at most 3) and u^2 = sum r^2 / (n - 1 - rank). Noise alone gives the detail part rank sigma^2
per tile on average.

The tile's overall slope t = sum(xh yh) / Sxx, one slope for the whole of x_s, decides whether
the tile can be read: where its scatter u / sqrt(Sxx) is above a tenth of g, or Sxx is nothing,
or the fit has no degree of freedom left, nothing is read, t_j = g is used, the detail part is
0, all the difference there counts as unrelated, and u^2 divides by n - 1. The identity holds
either way. A band's own slope t_j is given only where all three directions were fitted and its
scatter, u times the root of the matching diagonal entry of the inverse of the 3 x 3 matrix, is
at most a tenth of g.

The functions take arrays only; compare.py builds the arrays from the pictures.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from noise_analyzer.banding_reference import BandingAdded
from noise_analyzer.periodic import Waves
from noise_analyzer.periodic_reference import PatternInReference
from noise_analyzer.ringing_added import AddedRinging
from noise_analyzer.stray import StrayPixels
from noise_analyzer.stray_reference import NotInReference

# Tiles are this many pixels on a side, give or take what it takes to cover the picture.
TILE = 32
# t is read in a tile when its scatter is at most this share of g.
MAX_SLOPE_SPREAD = 0.1
# A tile whose reference varies by less than this (full scale 1) has no detail to fit.
FLAT_SD = 1e-6
# The blurs that cut the reference into three bands, in pixels (a Gaussian's standard deviation).
BAND_SIGMAS = (0.7, 1.4)
BAND_NAMES = ("fine", "middle", "coarse")
# A tile whose squared difference is under this share of its own variance is rounding, not
# difference (float64 sums of squares keep about 16 digits); the same share of its uncentred sum
# of y^2 for the brightness part. Such a tile holds 0 in every part, so identical pictures that
# a fitted gain of 1 - 1e-15 leaves apart still report no difference.
ROUNDING = 1e-13
# A direction of the three bands whose eigenvalue is below this share of the largest is not held.
RANK_TOL = 1e-9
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


def _gaussian_taps(sigma: float) -> np.ndarray:
    """Unnormalised Gaussian weights for offsets 0..4 sigma (the centre is 1)."""
    reach = math.ceil(4 * sigma)
    return np.exp(-0.5 * (np.arange(reach + 1) / sigma) ** 2)


# Pixels of the blurred picture made by one matrix product, along the blurred axis.
BLUR_CHUNK = 256


def _blur_axis(a: np.ndarray, taps: np.ndarray, axis: int) -> np.ndarray:
    """`a` weighted by `taps` (symmetric about the centre) along one axis, zero outside it.

    Blocks of BLUR_CHUNK pixels along the axis are each one product with a banded matrix, which
    the matrix library does much faster than a loop over the taps.
    """
    size, reach = a.shape[axis], len(taps) - 1
    out = np.empty_like(a)
    for start in range(0, size, BLUR_CHUNK):
        stop = min(start + BLUR_CHUNK, size)
        lo, hi = max(start - reach, 0), min(stop + reach, size)
        gap = np.abs(np.arange(start, stop)[:, None] - np.arange(lo, hi)[None, :])
        band = np.where(gap <= reach, taps[np.minimum(gap, reach)], 0.0).astype(a.dtype)
        if axis == 0:
            out[start:stop] = band @ a[lo:hi]
        else:
            out[:, start:stop] = a[:, lo:hi] @ band.T
    return out


def reference_bands(x: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """The reference in three bands (3, H, W): fine, middle and coarse, which add up to x.

    Each blur is weighted over the usable pixels (the blurred x times the mask over the blurred
    mask), so the picture's edge and the holes are not read as dark. Unusable pixels hold 0. The
    blurs are made in single precision, which is plenty for a regressor. Whatever the blur does,
    b1 + b2 + b3 = x at every usable pixel, because the three are made by taking one blur off
    the next; the split's identity needs nothing more.
    """
    masked = np.where(usable, x, 0.0)
    flat = masked.astype(np.float32)
    whole = bool(usable.all())
    mask = None if whole else usable.astype(np.float32)
    blurred = []
    for sigma in BAND_SIGMAS:
        taps = _gaussian_taps(sigma)
        smooth = _blur_axis(_blur_axis(flat, taps, 0), taps, 1)
        if mask is None:
            # The blurred mask is a product of one factor along each axis: no 2D pass for it.
            r = _blur_axis(np.ones(x.shape[0], np.float32), taps, 0)
            c = _blur_axis(np.ones(x.shape[1], np.float32), taps, 0)
            smooth *= (1 / r)[:, None]
            smooth *= (1 / c)[None, :]
        else:
            share = _blur_axis(_blur_axis(mask, taps, 0), taps, 1)
            smooth = np.divide(smooth, share, out=np.zeros_like(smooth), where=share > 0)
        blurred.append(smooth)
    fine = np.where(usable, masked - blurred[0], 0.0)
    middle = np.where(usable, blurred[0].astype(np.float64) - blurred[1], 0.0)
    coarse = np.where(usable, blurred[1], 0.0)
    return np.stack([fine, middle, coarse])


_PAIRS = [(j, k) for j in range(3) for k in range(j, 3)]


def _strip_sums(
    m: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    bands: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
) -> np.ndarray:
    """The tile sums of everything the fit needs, (18, tile rows, tile columns).

    In order: the pixel count, y, y^2, x, x^2, x y (x being the whole reference), then each
    band, each band times y, and each pair of bands. They are made one row of tiles at a time,
    so that the products stay in the processor's cache.
    """
    out = np.empty((18, len(rows) - 1, len(columns) - 1))
    tallest = int(np.diff(rows).max())
    work = np.empty((18, tallest, yc.shape[1]))
    for i in range(len(rows) - 1):
        sl = slice(rows[i], rows[i + 1])
        h = int(rows[i + 1] - rows[i])
        x, y, b, w = xc[sl], yc[sl], bands[:, sl], work[:, :h]
        w[0] = m[sl]
        w[1] = y
        np.multiply(y, y, out=w[2])
        w[3] = x
        np.multiply(x, x, out=w[4])
        np.multiply(x, y, out=w[5])
        w[6:9] = b
        for j in range(3):
            np.multiply(b[j], y, out=w[9 + j])
        for q, (j, k) in enumerate(_PAIRS):
            np.multiply(b[j], b[k], out=w[12 + q])
        out[:, i] = np.add.reduceat(w.sum(axis=1), columns[:-1], axis=1)
    return out


@dataclass(frozen=True)
class TileSplit:
    """The three parts of the aligned difference in every tile.

    The grids are (tile rows, tile columns); `rows` and `columns` are the tile edges in the
    arrays the split was made from. A value is NaN where the tile has too few pixels for it.
    `slope` is the overall slope t, or g where the tile could not be read (`readable` False).
    `rank` is the number of band directions fitted (0 where the tile was not read) and
    `band_slope` the three band slopes (3, tile rows, tile columns), NaN where one is not given.
    `curvature` is, in each fitted tile, how much its detail sum of squares bends when the gain
    moves (0 elsewhere), and `gain_spread` the scatter of the gain the split used; `spread` needs
    both to state the scatter the gain's own error gives the detail part.
    The `*_ss` grids are the three sums of squares of the identity, so their sum over all tiles
    is sum (y - g x_s - b)^2.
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
    rank: np.ndarray
    band_slope: np.ndarray
    curvature: np.ndarray | None = None
    gain_spread: float = 0.0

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

    def bands_over_gain(self) -> np.ndarray:
        """t_j / g, fine to coarse, as (3, tile rows, tile columns); NaN where not given."""
        if abs(self.gain) < 1e-9:
            return np.full(self.band_slope.shape, np.nan)
        return self.band_slope / self.gain

    def spread(self, part: str) -> float | None:
        """The scatter, from chance alone, of the root mean square of one part.

        Each tile's sum of squares is sigma^2 times a chi-square, with the tile's own u^2
        standing for sigma^2. The brightness part is chi-square with 1 degree of freedom and
        the detail part with `rank`, each with a shift of lambda, which has the variance
        sigma^4 (2 k + 4 lambda) for k degrees; lambda is estimated as the part's excess over
        k, which is 0 on average for noise alone, so it is not cut at 0. The sum of r^2 has
        n - 1 - rank degrees of freedom. The variances add over tiles and the delta rule
        turns the mean square's scatter into the root's.

        The gain is one number for every tile, so an error e in it moves the detail parts
        together and the sum D over tiles carries it. D(g + e) = D(g) - 2 e S + e^2 K exactly,
        where K is the sum over fitted tiles of the curvature (the tile's variance of x when all
        three directions are held) and S the sum of the fitted detail part times x, which
        chance alone gives a variance of sum(u^2 curvature). With sigma_g the gain's scatter
        and e not correlated with the tiles' chance, the variance of D grows by
        4 sigma_g^2 sum(u^2 curvature) + 2 K^2 sigma_g^4. Its mean grows by K sigma_g^2, which
        the excess lambda above already holds.
        """
        n_total = self.total_pixels
        value = self.mean_square(part)
        if n_total == 0:
            return None
        if value == 0:
            return 0.0
        s2 = np.nan_to_num(self.variance)
        if part == "unrelated":
            dof = self.pixels - 1 - self.rank
            var = 2 * s2**2 * np.maximum(dof, 0)
        else:
            q = self.brightness_ss if part == "brightness" else self.detail_ss
            k = self.rank if part == "detail" else 1
            lam = np.divide(q, s2, out=np.zeros_like(q), where=s2 > 0) - k
            counted = self.readable if part == "detail" else self.pixels > 0
            var = np.where(counted, s2**2 * (2 * k + 4 * lam), 0.0)
        shared = 0.0
        if part == "detail" and self.curvature is not None:
            g2 = self.gain_spread**2
            bend = float(self.curvature.sum())
            shared = 4 * g2 * float((s2 * self.curvature).sum()) + 2 * bend**2 * g2**2
        return float(
            math.sqrt(max(float(var.sum()) + shared, 0.0)) / n_total / (2 * math.sqrt(value))
        )


def split_tiles(
    x_s: np.ndarray,
    y: np.ndarray,
    usable: np.ndarray,
    gain: float = 1.0,
    offset: float = 0.0,
    size: int = TILE,
    gain_spread: float = 0.0,
) -> TileSplit:
    """Cuts the pictures into tiles and splits the difference into its three parts in each."""
    rows, columns = tile_edges(y.shape[0], size), tile_edges(y.shape[1], size)
    m = usable.astype(np.float64)
    keep = usable
    cx = float(x_s[keep].mean()) if keep.any() else 0.0
    cy = float(y[keep].mean()) if keep.any() else 0.0
    xc, yc = np.where(keep, x_s - cx, 0.0), np.where(keep, y - cy, 0.0)
    bands = reference_bands(xc, usable) if keep.any() else np.zeros((3, *y.shape))
    sums = _strip_sums(m, xc, yc, bands, rows, columns)
    n, sy, syy, sx, sxx_whole, sxy_whole = sums[:6]
    sb = np.moveaxis(sums[6:9], 0, -1)
    cross = np.moveaxis(sums[9:12], 0, -1)
    products = np.zeros((*n.shape, 3, 3))
    for (j, k), grid in zip(_PAIRS, sums[12:], strict=True):
        products[..., j, k] = products[..., k, j] = grid
    del bands
    with np.errstate(divide="ignore", invalid="ignore"):
        has = n > 0
        mean_x = sx / n
        mean_y = sy / n
        d = (mean_y + cy) - gain * (mean_x + cx) - offset
        c_band = products - sb[..., :, None] * sb[..., None, :] / n[..., None, None]
        c_cross = cross - sb * (sy / n)[..., None]
        cxx, cxy = sxx_whole - sx * sx / n, sxy_whole - sx * sy / n
        cyy = syy - sy * sy / n
        slope = cxy / cxx
        free = cyy - cxy * cxy / cxx
        taken = cyy - 2 * gain * cxy + gain * gain * cxx
        spread = np.sqrt(np.maximum(free, 0) / (n - 2)) / np.sqrt(cxx)
        overall = (
            (n >= 3)
            & (cxx > n * FLAT_SD**2)
            & (abs(gain) >= 1e-9)
            & (spread <= MAX_SLOPE_SPREAD * abs(gain))
        )
        # The fit, on the tiles whose overall slope can be read; the rest get a harmless matrix.
        safe = np.where(overall[..., None, None], c_band, np.eye(3))
        weights, vectors = np.linalg.eigh(safe)
        floor = np.maximum(RANK_TOL * weights[..., -1], n * FLAT_SD**2)
        held = weights > floor[..., None]
        rank = held.sum(-1)
        readable = overall & (rank >= 1) & (n - 1 - rank >= 1)
        # What is left of a copy is rounding, which the fit would read as detail: a tile whose
        # difference is below this share of its own variance is counted as no difference.
        rounding = taken <= ROUNDING * (cyy + gain * gain * cxx)
        fitted = readable & ~rounding
        a = c_cross - gain * c_band.sum(-1)
        a = np.where(readable[..., None], a, 0.0)
        along = np.einsum("...ji,...j->...i", vectors, a)
        inverse = np.where(held, 1 / np.where(held, weights, 1.0), 0.0)
        detail = (along**2 * inverse).sum(-1)
        step = np.einsum("...ji,...i->...j", vectors, along * inverse)
        covariance = np.einsum("...ji,...i->...j", vectors**2, inverse)
        used_rank = np.where(readable, rank, 0)
        detail_ss = np.where(fitted, detail, 0.0)
        # How much the detail sum of squares of a tile bends when the gain moves: b' C+ b, with
        # b the covariance of x with each band, at most the tile's variance of x.
        along_x = np.einsum("...ji,...j->...i", vectors, c_band.sum(-1))
        curvature = np.where(fitted, (along_x**2 * inverse).sum(-1), 0.0)
        unrelated_ss = np.where(
            rounding,
            0.0,
            np.where(fitted, np.maximum(taken - detail_ss, 0), np.maximum(taken, 0)),
        )
        variance = unrelated_ss / (n - 1 - used_rank)
        u = np.where(n >= 2, np.sqrt(variance), np.nan)
        # A brightness part that is rounding, a share of the tile's own uncentred sum of y^2,
        # is no difference either (a gain of 1 - 1e-15 leaves 1e-16 of the level).
        level_ss = n * d * d
        uncentred = syy + 2 * cy * sy + n * cy * cy
        brightness_ss = np.where(has & (level_ss > ROUNDING * uncentred), level_ss, 0.0)
        band_scatter = np.sqrt(variance[..., None] * covariance)
        given = (
            readable[..., None]
            & (used_rank == 3)[..., None]
            & (band_scatter <= MAX_SLOPE_SPREAD * abs(gain))
        )
        band_slope = np.where(given & has[..., None], gain + step, np.nan)
    nothing = ~has
    return TileSplit(
        rows,
        columns,
        gain,
        offset,
        n.astype(np.int64),
        np.where(nothing, np.nan, d),
        np.where(nothing, np.nan, np.where(readable, slope, gain)),
        u,
        readable & has,
        brightness_ss,
        np.where(nothing, 0.0, detail_ss),
        np.where(nothing, 0.0, unrelated_ss),
        np.where(nothing, 0.0, cxx),
        np.where(n >= 2, variance, np.nan),
        np.where(nothing, 0, used_rank).astype(np.int64),
        np.moveaxis(band_slope, -1, 0),
        np.where(nothing, 0.0, curvature),
        gain_spread,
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
    strays: StrayPixels | None = None
    waves: Waves | None = None
    # How strong each listed pattern of `waves` is in the test picture and in the reference.
    in_reference: tuple[PatternInReference, ...] | None = None
    # The strays of the test picture alone that the reference does not explain.
    not_in_reference: NotInReference | None = None
    # The band borders of the test picture alone that the reference lacks.
    banding_added: BandingAdded | None = None
    # The ripples of the test picture's straight edges that the reference does not have.
    ringing: AddedRinging | None = None

    def tiles_in_picture(self, tile: dict[str, float | int | str]) -> dict[str, float | int | str]:
        return {**tile, "x": int(tile["x"]) + self.column0, "y": int(tile["y"]) + self.row0}

    def strays_in_picture(self) -> StrayPixels | None:
        """The pixels that stand out of the aligned difference, in test-picture places."""
        if self.strays is None:
            return None
        return replace(self.strays, ys=self.strays.ys + self.row0, xs=self.strays.xs + self.column0)

    def top(self, count: int = 5) -> list[dict[str, float | int | str]]:
        """The `count` tiles that hold most of the squared difference, in test-picture pixels."""
        return [self.tiles_in_picture(tile) for tile in top_tiles(self.split, count)]


def grid_list(grid: np.ndarray) -> list[list[float | None]]:
    """A grid as nested lists, with None where it holds NaN."""
    return [[None if not math.isfinite(v) else float(v) for v in row] for row in grid]
