"""Noise against brightness of one picture: the curve, and the line var = a x + b through it.

The maths is section 4 of docs/math-walkthrough.html. A 2 x 2 block gives a brightness, its
mean (a + b + c + d) / 4, and an HH value whose variance is the mean of its four pixels'
variances, as each weight squares to 1/4. Sorting the blocks of the windows the local map keeps
by brightness and reading the median rule in each bin therefore gives one noise level per
brightness. A bin of n blocks reads to SCATTER / sqrt(n) of itself, so its variance to twice
that. The least n is MIN_BIN_BLOCKS = 1024, the count `noise_level` also asks for, where one
reading scatters by 3.6% and its variance by 7.2%.

Poisson noise with gain a and read noise variance b has variance a x + b. Brightness is the
measured one, not the true one. With no read noise that does not tilt the line: given the sum S
of four Poisson counts, the variance of HH is a S / 4 + b, exactly linear in the measured mean
S / 4 (a multinomial split of S), so no regression dilution enters. That holds only without
read noise: with it the measured mean is the Poisson mean plus noise, and the blocks of the
dimmest and brightest bins are then not as bright or as dim as measured, as the paragraph on
the sort by measured brightness below says.

Fitting the line: the weight of a bin is 1 / Var(v_i), v_i being the bin's squared reading and
Var(v_i) = (2 SCATTER v_i / sqrt(n_i))^2, which is proportional to the square of the variance
the bin should have. Taking v_i from the measurement itself pulls the line down, because a bin
that read low gets more weight and one that read high gets less. So the weights come from the
fitted variance a x_i + b, with the fit repeated until it stops changing. The scatters of a and b
are the roots of the diagonal of (X' W X)^-1, X holding the columns x and 1. Chi square of the
fit is the sum of (v_i - a x_i - b)^2 / Var(v_i) with the fitted variances, on bins - 2 degrees
of freedom.

Inside a bin the brightness is not one value, so the variance is not either: it runs from a x1 + b
to a x2 + b. A mixture of normal values with different variances has heavier tails than one
normal value of the mean variance, and its median reads lower than the root of that mean. The
bins at the dark and bright ends are the widest ones, so they read low and tilt the line (a gain
2.0 read 2.034 and a read noise variance 36 read 17 with 8 bins). The fit therefore does not take
a bin's reading as it is: from the line it is fitted to, it works out what the median rule would
read in that bin. With the brightnesses x_j of the bin's blocks (PROFILE_POINTS equal-count
quantiles of them are kept), the variances f_j = a x_j + b, and z the point where the standard
normal has 3/4 of its mass below it, the median m of |HH| solves the mean over j of
erf(m / sqrt(2 f_j)) = 1/2, and the bin reads m^2 / z^2, against the mean of the f_j that
a reading of one normal value would give. Their ratio r is 1 for a bin of one brightness. The
bin's variance enters the fit as v / r, so the line is the one the bins read from. The bins are
not left out: the dark ones are what fixes the intercept. Since r depends on a and b, the fit is
repeated until it stops changing, together with the weights. The scatters of a and b are those
of the fit for r held at its final value; r varies little with a and b, so that is a small
under-count, which the test of the stated scatter on a planted scene would show.

The blocks are also sorted by their measured brightness M, which is the brightness x the
variance follows plus read noise of variance b / 4 (the mean of four pixels each with variance
b). The blocks of the dimmest bin are therefore on average a little brighter than M says, as the
darkest measured blocks are partly blocks that read dark: at a sharp edge of the brightnesses,
such as the start of a ramp, a bin of 1 / 64 of the blocks read 3.6% high. With p the density of
M, the mean of x over the blocks of a bin is the mean of M plus (b / 4) times the mean of
p'(M) / p(M) (Tweedie's formula for a normal error), and that mean is (p(upper edge) - p(lower
edge)) / (the share of blocks in the bin), the density at an edge being the blocks per unit
brightness between the medians of the two bins around it, and 0 beyond the first and last bin.
The line is fitted at that brightness. On the test ramp (hard ends at 20 and 220, 64 bins) the
dimmest bin read 1.9% +- 0.3% high of the line at its mean brightness over 600 draws, and 0.2% +-
0.3% with the shift.

A picture that does not have its brightness made from one channel has no such line: the noise
of the mix of three channels with weights w_c is w_c^2 (a x_c + b) summed, which is
a (sum w_c^2 x_c) + b (sum w_c^2), a straight line in brightness sum w_c x_c only for a grey
picture, where it is 0.5619 a Y + 0.5619 b. The loader has only the brightness, so for a colour
picture no value is given.
"""

import math
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any

import numpy as np

from noise_analyzer.image import LUMA_WEIGHTS, WorkingImage
from noise_analyzer.localmap import LocalNoise
from noise_analyzer.measure import MAD_K, SCATTER, _block_any, median_abs
from noise_analyzer.result import Check, Result

# Fewest blocks in a bin: one bin then reads to 3.6%, as `noise_level` asks of its blocks.
MIN_BIN_BLOCKS = 1024
MAX_BINS = 64
# Newton steps for the median of a mixture; from the root of the mean variance the error shrinks
# from at most a few percent to under 1e-15 in 4, so 5 leave nothing.
MEDIAN_STEPS = 5
# Steps of bisection that may follow them, for a row Newton's steps do not settle.
MEDIAN_BISECTIONS = 60
# Rows of variances that differ by less than this share of their mean are taken as equal.
SPREAD_FLOOR = 1e-3
# Brightnesses of a bin kept for working out how low its median reads, as equal-count quantiles.
PROFILE_POINTS = 64
# Dof of the fit is bins - 2, and it needs a few for the chi square to mean something.
MIN_FIT_BINS = 5
# A bin whose brightness lies within this many noise levels of 0 or of white is cut off.
LIMIT_SCATTERS = 3.0
# Freeing the intercept may raise the scatter of the slope at most this many times.
MAX_SLOPE_INFLATION = 3.0
# The largest gap between neighbouring bins, as a share of the whole range of brightness.
MAX_GAP_SHARE = 0.5
# One chance in a hundred that a good fit fails its chi square.
FALSE_ALARM = 0.01
# A trend counts when the weighted slope stands this many scatters from 0.
TREND_SCATTERS = 3.0
# Variances are scaled to at most 1 inside the fit; none counts as less than this.
_FLOOR = 1e-6
LUMA_SQUARES = sum(w * w for w in LUMA_WEIGHTS)

NOISE_GAIN_BLIND_SPOTS = (
    "the line is the model of Poisson noise and read noise: any variance that grows in step with "
    "brightness lands in the gain, whether or not it comes from counting photons",
    "values declared linear that a tone curve has bent are not known to be bent, and a gentle bend "
    "is absorbed in a and b without failing the chi square",
    "noise that a denoiser or demosaicing has smoothed, or has correlated between pixels, lowers "
    "every bin and changes both numbers",
    "texture at only some brightnesses that the scene mark does not catch makes a bump in the "
    "curve",
    "clipping that later processing has smoothed over is not seen near the limits",
    "the kept windows are the plain areas, so the brightness range is the range of those areas",
    "a bin is read by the median rule on the supposition that the noise inside it is normal with "
    "the variance of the line at each block's brightness; the lowering of the median of a wide "
    "bin is worked out from that supposition, and a block whose noise is not normal is not "
    "known to be treated rightly",
    "the blocks are sorted by a brightness that carries the read noise, which the fit corrects "
    "from the density of the brightnesses between the bins, estimated from the bins themselves; "
    "on the test ramp of 64 bins the gain still reads 0.17% +- 0.08% high (squaring a reading adds "
    "1.1664^2 / n = 0.13% of itself) and the intercept 0.06 +- 0.03 high of 9, over 600 draws",
)
READ_NOISE_BLIND_SPOTS = NOISE_GAIN_BLIND_SPOTS + (
    "a raw file whose black level was not taken off reads a wrong read noise with every check "
    "passed: the line is variance = gain x (value - black level) + read noise squared, so its "
    "intercept is read noise squared minus gain times the black level (12-bit values with black "
    "level 64, gain 1 and read noise 12 read 9.1); when the intercept is below 0 this is the "
    "likeliest reason",
    "the intercept is an extrapolation to brightness 0 from the dimmest bin read, so a small "
    "mistake in the slope or a bend near black moves it a long way",
)


@dataclass(frozen=True)
class Bin:
    """One brightness bin: the mean brightness of its blocks and the noise read from them."""

    brightness: float
    sigma: float
    blocks: int
    left_out: str | None = None
    profile: tuple[float, ...] = ()
    log_density_slope: float = 0.0

    @property
    def scatter(self) -> float:
        """The relative scatter of the reading, SCATTER / sqrt(blocks)."""
        return SCATTER / math.sqrt(self.blocks)


@dataclass(frozen=True)
class NoiseCurve:
    """The bins in order of brightness, and what is known about how they were made.

    `step` is the half-step grid the median rule used, None when it did not use one.
    """

    bins: tuple[Bin, ...]
    blocks: int
    step: float | None

    @property
    def used(self) -> tuple[Bin, ...]:
        return tuple(b for b in self.bins if b.left_out is None)

    @property
    def smallest(self) -> int | None:
        return min((b.blocks for b in self.bins), default=None)


@dataclass(frozen=True)
class LineFit:
    """var = slope x + intercept, with the covariance of the two and the fit's chi square."""

    slope: float
    intercept: float
    var_slope: float
    var_intercept: float
    cov: float
    chi_square: float
    dof: int
    iterations: int
    settled: bool
    correction: float = 0.0

    @property
    def correlation(self) -> float:
        return self.cov / math.sqrt(self.var_slope * self.var_intercept)

    @property
    def inflation(self) -> float:
        """How many times freeing the intercept raises the scatter of the slope."""
        return 1 / math.sqrt(max(1 - self.correlation**2, 1e-300))


@dataclass(frozen=True)
class Trend:
    """Whether the bins' noise levels differ more than chance, and which way they lean."""

    verdict: str
    chi_square: float | None = None
    dof: int | None = None
    limit: float | None = None
    slope: float | None = None
    slope_scatter: float | None = None


def chi_square_limit(dof: int, false_alarm: float = FALSE_ALARM) -> float:
    """The value a chi square with `dof` degrees of freedom passes with chance `false_alarm`.

    Wilson and Hilferty: (X / k)^(1/3) is close to normal with mean 1 - 2 / (9k) and variance
    2 / (9k). Within 1% of the tabulated values from 1 degree of freedom up.
    """
    z = NormalDist().inv_cdf(1 - false_alarm)
    k = float(dof)
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def _hh_and_mean(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h2, w2 = luma.shape[0] // 2, luma.shape[1] // 2
    x = luma[: 2 * h2, : 2 * w2]
    a, b, c, d = (
        x[0::2, 0::2].astype(np.float64),
        x[0::2, 1::2].astype(np.float64),
        x[1::2, 0::2].astype(np.float64),
        x[1::2, 1::2].astype(np.float64),
    )
    return np.abs(a - b - c + d) / 2, (a + b + c + d) / 4


def _edges(brightness: np.ndarray, bins: int) -> np.ndarray:
    """Bin boundaries, as brightness values, at equal counts except that ties stay together.

    A block whose brightness equals a boundary goes to the bin above, so a tie is never split.
    """
    positions = (np.arange(1, bins) * brightness.size) // bins
    return np.unique(np.partition(brightness, positions)[positions])


def assign_bins(brightness: np.ndarray, count: int) -> np.ndarray:
    """The bin number of every block: `count` bins of equal size, ties together, none too small.

    The edges come from `_edges`. A bin under MIN_BIN_BLOCKS, which ties can make, joins the
    smaller of its neighbours, and the numbers run from 0 up without gaps.
    """
    edges = _edges(brightness, count) if count > 1 else np.empty(0)
    which = np.searchsorted(edges, brightness, side="right")
    loads = [int(s) for s in np.bincount(which, minlength=len(edges) + 1)]
    groups = [(i, i) for i in range(len(loads))]
    while len(groups) > 1 and min(loads) < MIN_BIN_BLOCKS:
        i = int(np.argmin(loads))
        j = i - 1 if i == len(loads) - 1 or (i > 0 and loads[i - 1] <= loads[i + 1]) else i + 1
        lo, hi = min(i, j), max(i, j)
        groups[lo] = (groups[lo][0], groups[hi][1])
        loads[lo] += loads[hi]
        del groups[hi], loads[hi]
    label = np.zeros(len(edges) + 1, dtype=np.int64)
    for k, (first, last) in enumerate(groups):
        label[first : last + 1] = k
    return label[which]


def bin_key(brightness: np.ndarray, cell: float | None) -> np.ndarray:
    """What the blocks are sorted by: the brightness, or on whole steps the sum in steps // 2.

    `cell` is the grid of HH, half the pixel step. A block's sum of four pixels is 4 x its
    brightness, a whole number of steps, and its |HH| in cells has the parity of that number.
    Sorting on sum // 2 keeps the sums 2k and 2k + 1 in one bin (ties are never cut), so that a
    bin holds both parities and `median_abs(balance_parity=True)` can weigh them equally. Cut on
    the sum itself, a bin of one or two sums holds one parity and fills every second cell.
    """
    if cell is None:
        return brightness
    return np.floor(np.rint(brightness * 2 / cell) / 2)


def read_curve(image: WorkingImage, local: LocalNoise | None) -> NoiseCurve | None:
    """Noise against brightness over the blocks of the windows the local map keeps.

    A block counts when its window is kept (read, not marked as scene detail or smoothed noise)
    and none of its pixels is at a limit, piled up or invalid. The blocks are sorted by mean
    brightness into min(64, blocks / 1024) bins of equal count, ties kept together, and a bin
    under 1024 blocks is joined to its neighbour. The median rule reads each bin, grid-aware
    when the local map's was. None when there is no local map. A curve without bins when under
    1024 blocks are kept.
    """
    if local is None:
        return None
    hh, mean = _hh_and_mean(image.luma)
    bad = image.at_low | image.at_high | image.piled | image.invalid
    keep = np.repeat(
        np.repeat(local.kept, np.diff(local.rows // 2), 0), np.diff(local.columns // 2), 1
    )
    h, w = keep.shape
    selected = keep & ~_block_any(bad)[:h, :w]
    values, brightness = hh[:h, :w][selected], mean[:h, :w][selected]
    total = int(values.size)
    if total < MIN_BIN_BLOCKS:
        return NoiseCurve((), total, local.step)
    count = min(MAX_BINS, total // MIN_BIN_BLOCKS)
    which = assign_bins(bin_key(brightness, local.step), count)
    bins: list[Bin] = []
    medians: list[float] = []
    order = np.argsort(which, kind="stable")
    cuts = np.cumsum(np.bincount(which))
    for k, stop in enumerate(cuts):
        part = order[(cuts[k - 1] if k else 0) : stop]
        v, x = values[part], brightness[part]
        sigma = (
            median_abs(v, local.step, balance_parity=True)
            if local.step is not None
            else float(np.median(v))
        ) / MAD_K
        shape = _profile(x)
        bins.append(Bin(float(x.mean()), float(sigma), int(v.size), None, shape))
        medians.append(float(np.median(shape)))
    slopes = _log_density_slopes(bins, medians)
    bins = [replace(b, log_density_slope=s) for b, s in zip(bins, slopes, strict=True)]
    return NoiseCurve(_leave_out(tuple(bins), image, local.step), total, local.step)


def _profile(x: np.ndarray) -> tuple[float, ...]:
    """The brightnesses of a bin as PROFILE_POINTS equal-count quantiles, with the mean of `x`.

    The quantiles are taken at the middles of equal shares of the blocks and then moved by the
    same amount so that their mean is the bin's own mean, which the line is fitted at.
    """
    q = np.quantile(x, (np.arange(PROFILE_POINTS) + 0.5) / PROFILE_POINTS)
    return tuple(float(v) for v in q + (x.mean() - q.mean()))


def _log_density_slopes(bins: list[Bin], medians: list[float]) -> list[float]:
    """For each bin the mean over its blocks of d/dx log p(x), p being the density of brightness.

    By the identity of integration, the mean over a bin of p'(x) / p(x) is (p(upper edge) -
    p(lower edge)) / (the share of blocks in the bin). The density at the edge between two bins
    is the blocks per unit brightness between the two medians, half of each bin's blocks over the
    distance between the medians; outside the first and last bin it is 0. An edge whose two
    medians are equal has no density, and counts as the same as the edge before it.
    """
    count = len(bins)
    density = [0.0] * (count + 1)
    for k in range(1, count):
        gap = medians[k] - medians[k - 1]
        density[k] = (bins[k - 1].blocks + bins[k].blocks) / 2 / gap if gap > 0 else float("nan")
    out = []
    for k in range(count):
        low, high = density[k], density[k + 1]
        out.append(0.0 if math.isnan(low) or math.isnan(high) else (high - low) / bins[k].blocks)
    return out


def _leave_out(bins: tuple[Bin, ...], image: WorkingImage, cell: float | None) -> tuple[Bin, ...]:
    """Marks the bins whose noise a limit or the stored steps spoil, with the reason in words."""
    mixes = image.channels >= 3 and cell is None
    one = None if image.step is None else image.step * (math.sqrt(LUMA_SQUARES) if mixes else 1.0)
    # Float data that goes below 0 has no black limit to be near, as nothing is cut off there.
    black_limit = not bool(image.luma.min() < 0)
    out = []
    for b in bins:
        reason = None
        if black_limit and b.brightness - LIMIT_SCATTERS * b.sigma < 0:
            reason = "within three noise levels of black, where noise is cut off"
        elif b.brightness + LIMIT_SCATTERS * b.sigma > image.white:
            reason = "within three noise levels of white, where noise is cut off"
        elif one is not None and b.sigma < one:
            reason = "noise under one step of the stored values"
        out.append(replace(b, left_out=reason))
    return tuple(out)


def trend(curve: NoiseCurve) -> Trend:
    """Chi square of the bins' noise levels against one constant, and the sign of the slope.

    Under a constant level c the bin's level has scatter SCATTER c / sqrt(n), so the best
    constant weights by n: c = sum(n s) / sum(n), and chi square = sum(n (s - c)^2) /
    (SCATTER c)^2 on bins - 1 degrees of freedom. It is compared with its own limit.

    The slope of s on brightness, weighted by n, is looked at first. Its scatter is SCATTER c /
    sqrt(sum(n (x - mean)^2)), and its square over that scatter squared is the part of the chi
    square that a straight lean takes (sum(n (x - mean) s)^2 / sum(n (x - mean)^2) is the
    explained sum of squares of the weighted line). The verdict is "rises" or "falls" when the
    slope stands TREND_SCATTERS or more from 0 and that part is at least half the chi square,
    so that the lean is most of what moves the bins. Otherwise it is "level" when the chi square
    passes its limit, else "varies". A chi square that passes does not make a slope of 5
    scatters level: with 63 degrees of freedom, a limit of 92 hides a lean of 8 scatters
    (chi square 64), and a hump with a lean of 9 scatters that holds a quarter of the chi
    square is not a lean.
    """
    used = curve.used
    if len(used) < 2:
        return Trend("none")
    n = np.array([b.blocks for b in used], dtype=np.float64)
    s = np.array([b.sigma for b in used])
    x = np.array([b.brightness for b in used])
    c = float(np.sum(n * s) / np.sum(n))
    if c <= 0:
        return Trend("none")
    chi2 = float(np.sum(n * (s - c) ** 2) / (SCATTER * c) ** 2)
    dof = len(used) - 1
    limit = chi_square_limit(dof)
    xbar = float(np.sum(n * x) / np.sum(n))
    sxx = float(np.sum(n * (x - xbar) ** 2))
    if sxx <= 0:
        return Trend("level" if chi2 <= limit else "varies", chi2, dof, limit)
    slope = float(np.sum(n * (x - xbar) * s) / sxx)
    scatter = SCATTER * c / math.sqrt(sxx)
    lean = (slope / scatter) ** 2 if scatter > 0 else 0.0
    if abs(slope) >= TREND_SCATTERS * scatter > 0 and lean >= chi2 / 2:
        verdict = "rises" if slope > 0 else "falls"
    elif chi2 <= limit:
        verdict = "level"
    else:
        verdict = "varies"
    return Trend(verdict, chi2, dof, limit, slope, scatter)


_Z75 = NormalDist().inv_cdf(0.75)
_ERF = np.frompyfunc(math.erf, 1, 1)


def median_ratio(variance: np.ndarray) -> np.ndarray:
    """How the median rule reads a bin of blocks with these variances, against their mean.

    `variance` holds one row per bin and one column per block. The median m of |HH| of the mixture
    solves mean(erf(m / sqrt(2 f))) = 1/2 over the f in a row, by Newton steps from the root of
    the mean variance (the function is concave and rising for m > 0, so the steps settle). The
    result is (m / z)^2 divided by mean(f), z being the point with 3/4 of the normal below it:
    1 for equal variances, lower for a mixture.
    """
    f = np.maximum(variance, _FLOOR)
    mean_f = f.mean(axis=1)
    ratio = np.ones(len(f))
    # Where the variances of a row differ by under 1 / 1000 of their mean the ratio is within
    # 1e-7 of 1 (it is 1 - O(spread^2)), so only the rows that spread more are worked out.
    wide = (f.max(axis=1) - f.min(axis=1)) > SPREAD_FLOOR * mean_f
    if not wide.any():
        return ratio
    f, mean_f = f[wide], mean_f[wide]
    sigma = np.sqrt(f)
    m = _Z75 * np.sqrt(mean_f)
    # The root of a row whose variances differ by orders of magnitude (most blocks at the floor
    # and a few wide ones) lies far under the start, where the function is flat: a Newton step
    # from there leaves the positive axis, and further out the slope underflows to 0 and the
    # step is infinite (the page's weave gave a row of 81% blocks at the floor). The root is
    # kept inside a bracket that the sign of the function narrows (it rises, and is below 0 at
    # m = 0), and a step that leaves the bracket or has no slope is replaced by its middle.
    low, high = np.zeros_like(m), 10 * sigma.max(axis=1)
    for _ in range(MEDIAN_STEPS + MEDIAN_BISECTIONS):
        u = m[:, None] / (sigma * math.sqrt(2))
        value = np.asarray(_ERF(u), dtype=np.float64).mean(axis=1) - 0.5
        slope = (math.sqrt(2 / math.pi) / sigma * np.exp(-(u**2))).mean(axis=1)
        low = np.where(value < 0, m, low)
        high = np.where(value > 0, m, high)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = m - value / slope
        inside = np.isfinite(step) & (step > low) & (step < high)
        m = np.where(inside, step, (low + high) / 2)
        if np.all(np.abs(value) < 1e-13):
            break
    ratio[wide] = (m / _Z75) ** 2 / mean_f
    return ratio


def fit_line(
    x: np.ndarray,
    v: np.ndarray,
    n: np.ndarray,
    measured_weights: bool = False,
    profile: np.ndarray | None = None,
    log_slope: np.ndarray | None = None,
) -> LineFit | None:
    """The weighted straight line v = slope x + intercept through bins of variance `v`.

    The weights are 1 / (2 SCATTER f / sqrt(n))^2 with f the fitted variance of the bin,
    started from the measured one and repeated until slope and intercept change by under 1e-12
    of themselves (at most 200 times). `measured_weights` keeps f at the measured variance:
    that pulls the line down and is here only so that its bias can be shown. A fitted variance
    of 0 or below in any bin ends the repeat with `settled` False. None when fewer than 2 bins.

    `profile` holds the brightnesses of the blocks of each bin, one row per bin. With it the
    fitted line is compared with what the median rule would read in each bin (`median_ratio`),
    and the bin's variance enters as v / r. `correction` is then the largest 1 / r - 1.

    `log_slope` holds, for each bin, the mean of d/dx log p(x) over its blocks. The blocks are
    sorted by their measured brightness, which carries read noise of variance b / 4 on top of the
    brightness the variance follows, so the brightness of the bin's blocks before that noise is
    x + (b / 4) log_slope (Tweedie's formula), not x. It matters only at a sharp edge of the
    brightnesses, where the dimmest bin holds blocks that read dimmer than they are. The b in it
    is that of a first fit without the shift: letting the shift follow b round by round makes a
    picture whose brightness lies within the read noise of one value a fit with no fixed point,
    and a shift wrong by 1% of itself changes nothing that matters.
    """
    if len(x) < 2:
        return None
    if log_slope is not None and not measured_weights:
        first = fit_line(x, v, n, profile=profile)
        if first is None:
            return None
        x = x + max(first.intercept, 0.0) / 4 * log_slope
    xs, vs = float(np.max(np.abs(x))) or 1.0, float(np.max(np.abs(v))) or 1.0
    xn, vn = x / xs, v / vs
    design = np.column_stack([xn, np.ones_like(xn)])
    wide = None if profile is None or measured_weights else profile / xs
    ratio = np.ones_like(vn)
    variance = vn.copy()
    params = np.zeros(2)
    settled, rounds = False, 0
    while rounds < 200:
        rounds += 1
        weight = n / (2 * SCATTER * np.maximum(variance, _FLOOR)) ** 2
        normal = design.T @ (design * weight[:, None])
        try:
            params_new = np.linalg.solve(normal, design.T @ (weight * vn / ratio))
        except np.linalg.LinAlgError:
            return None
        converged = np.allclose(params_new, params, rtol=1e-12, atol=1e-15)
        params = params_new
        if measured_weights:
            settled = True
            break
        variance = design @ params
        if np.any(variance <= 0):
            settled = False
            break
        if wide is not None:
            ratio = median_ratio(params[0] * wide + params[1])
        if converged:
            settled = True
            break
    fitted = design @ params
    use = vn if measured_weights else fitted
    sd = 2 * SCATTER * np.maximum(use, _FLOOR) / np.sqrt(n)
    weight = 1 / sd**2
    try:
        covariance = np.linalg.inv(design.T @ (design * weight[:, None]))
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))):
        return None
    # A variance of the slope or of the intercept at 0 or below means the weights were not those of
    # a fit (the fitted variance reached 0 in a bin); no scatter can be read from it.
    if covariance[0, 0] <= 0 or covariance[1, 1] <= 0:
        return None
    chi2 = float(np.sum(((vn / ratio - fitted) / sd) ** 2))
    slope, intercept = float(params[0] * vs / xs), float(params[1] * vs)
    return LineFit(
        slope,
        intercept,
        float(covariance[0, 0] * (vs / xs) ** 2),
        float(covariance[1, 1] * vs**2),
        float(covariance[0, 1] * vs**2 / xs),
        chi2,
        len(x) - 2,
        rounds,
        settled,
        float(np.max(1 / ratio - 1)),
    )


def _in_levels(image: WorkingImage) -> float | None:
    """File units to levels of 255, None when full scale is not known to mean anything."""
    return None if (image.white_assumed and image.above_white) else 255 / image.white


def _not_linear_reason(image: WorkingImage) -> str | None:
    if image.transfer != "linear":
        return (
            f"the values are tone curved ({image.transfer}); the variance of a tone-curved value "
            "follows f'(x)^2 (a x + b), not a straight line, so no gain is read; the curve is given"
        )
    if image.transfer_assumed:
        return (
            "the values are only assumed to be linear (float data); say so with --transfer "
            "linear to get a gain; the curve is given"
        )
    if image.channels >= 3:
        return (
            "the brightness is made from three channels, each with its own photon noise: its "
            "variance is a sum(w^2 x_c) + b sum(w^2), a straight line in brightness only for a "
            "grey picture, and the loader keeps only the brightness; the curve is given"
        )
    return None


def brightness_readings(curve: NoiseCurve | None, image: WorkingImage) -> tuple[Result, Result]:
    """`noise_gain` and `read_noise`: the slope a and the root of the intercept b of var = a x + b.

    Only for values known to be linear and made from one channel. With b the fitted intercept
    and sb its scatter: b below -sb gives no read noise, b within sb of 0 gives 0 with scatter
    sqrt(sb), and a larger b gives sqrt(b) with scatter sb / (2 sqrt(b)).
    """
    gain = Result("noise_gain", None, "file units", None, (), {}, NOISE_GAIN_BLIND_SPOTS)
    read = Result("read_noise", None, "file units", None, (), {}, READ_NOISE_BLIND_SPOTS)

    def none(reason: str, checks: tuple[Check, ...] = ()) -> tuple[Result, Result]:
        details = {"reason": reason}
        return (
            Result(gain.name, None, gain.unit, None, checks, details, gain.blind_spots),
            Result(read.name, None, read.unit, None, checks, details, read.blind_spots),
        )

    if curve is None:
        return none(
            "no 2 x 2 block", (Check("has_2x2_block", False, "the picture holds no 2 x 2 block"),)
        )
    why = _not_linear_reason(image)
    linear = Check("linear_data", why is None, why or "the loader knows the values are linear")
    if why is not None:
        return none(why, (linear,))
    used = curve.used
    bins_ok = len(used) >= MIN_FIT_BINS
    cut = len(curve.bins) - len(used)
    enough = Check(
        "enough_bins",
        bins_ok,
        f"{len(used)} bins used ({cut} of {len(curve.bins)} left out near a limit or under one "
        f"step), {MIN_FIT_BINS} wanted, so that the chi square has a few degrees of freedom",
        len(used),
    )
    if not bins_ok:
        return none(f"{len(used)} bins, {MIN_FIT_BINS} wanted", (linear, enough))
    x = np.array([b.brightness for b in used])
    s = np.array([b.sigma for b in used])
    n = np.array([b.blocks for b in used], dtype=np.float64)
    profiles = np.array([b.profile for b in used]) if all(b.profile for b in used) else None
    slopes = np.array([b.log_density_slope for b in used])
    fit = fit_line(x, s**2, n, profile=profiles, log_slope=slopes)
    if fit is None:
        failed_fit = Check(
            "line_fitted",
            False,
            "the weighted line could not be solved: the fit was singular or not finite",
        )
        return none("the line could not be fitted", (linear, enough, failed_fit))
    spread = x.max() - x.min()
    gap = float(np.max(np.diff(x)) / spread) if spread > 0 else 1.0
    limit = chi_square_limit(fit.dof)
    checks = (
        linear,
        enough,
        Check(
            "brightness_range",
            fit.inflation <= MAX_SLOPE_INFLATION,
            f"freeing the intercept raises the scatter of the slope {fit.inflation:.2g} times "
            f"(at most {MAX_SLOPE_INFLATION:g}), from the covariance of the fit",
            fit.inflation,
        ),
        Check(
            "brightness_spread_evenly",
            gap <= MAX_GAP_SHARE,
            f"the largest gap between bins is {gap:.0%} of the range (at most "
            f"{MAX_GAP_SHARE:.0%}); with two tones any line fits and nothing tests that it is "
            "straight",
            gap,
        ),
        Check(
            "line_fits",
            fit.chi_square <= limit,
            f"chi square {fit.chi_square:.3g} on {fit.dof} degrees of freedom, limit {limit:.3g} "
            f"(one chance in {1 / FALSE_ALARM:.0f} for a good fit)",
            fit.chi_square / fit.dof,
        ),
        Check(
            "weights_settle",
            fit.settled,
            f"the fitted variance stayed above 0 and the fit settled in {fit.iterations} rounds",
            fit.iterations,
        ),
    )
    # One condition for both readings: levels of 255 are given only for a full scale that was
    # stated, as an assumed one makes no scale to measure them against.
    factor = _in_levels(image)
    levels = None if image.white_assumed else factor
    sa, sb = math.sqrt(fit.var_slope), math.sqrt(fit.var_intercept)
    common: dict[str, float | int | str | None] = {
        "slope": fit.slope,
        "slope_scatter": sa,
        "intercept": fit.intercept,
        "intercept_scatter": sb,
        "correlation": fit.correlation,
        "chi_square": fit.chi_square,
        "degrees_of_freedom": fit.dof,
        "chi_square_limit": limit,
        "bins_used": len(used),
        "bins_left_out": cut,
        "brightness_lowest": float(x.min()),
        "brightness_highest": float(x.max()),
        "rounds": fit.iterations,
        "largest_within_bin_correction": fit.correction,
    }
    gain_details = dict(common)
    gain_details["meaning"] = (
        "the variance of the noise grows by this many squared file units for each file unit of "
        "brightness. If the noise counts photons, one file unit is 1 / a photons and a is the "
        "file units per photon; nothing is claimed beyond that"
    )
    if levels is not None:
        in_levels = fit.slope * levels
        gain_details["in_8bit_levels_per_count"] = in_levels
        gain_details["counts_per_8bit_level"] = 1 / in_levels if in_levels > 0 else None
        gain_details["counts_at_full_scale"] = image.white / fit.slope if fit.slope > 0 else None
    else:
        gain_details["in_8bit_levels_per_count"] = None
        gain_details["note_units"] = "full scale was assumed, so there is no scale in levels"
    gain = Result(
        "noise_gain", fit.slope, "file units", sa, checks, gain_details, NOISE_GAIN_BLIND_SPOTS
    )
    b = fit.intercept
    read_details = dict(common)
    value: float | None
    read_checks = checks
    if b < -sb:
        value, spread = None, None
        read_checks = (
            *checks,
            Check(
                "intercept_not_below_zero",
                False,
                "the intercept is below 0 by more than its scatter, which no read noise gives",
            ),
        )
        read_details["reason"] = (
            "the intercept is below 0 by more than its scatter, which no read noise gives; the "
            "likeliest reason is a black level that was not taken off the values, as the intercept "
            "is read noise squared minus gain times the black level"
        )
    elif b <= sb:
        value, spread = 0.0, math.sqrt(sb)
        read_details["note"] = (
            "the intercept is within its scatter of 0: 0 is given and the scatter is the root of "
            "the intercept's scatter, an upper bound for the read noise"
        )
    else:
        value, spread = math.sqrt(b), sb / (2 * math.sqrt(b))
    if value is not None:
        if levels is not None:
            read_details["in_8bit_levels"] = value * levels
        else:
            read_details["in_8bit_levels"] = None
            read_details["note_units"] = "full scale was assumed, so there is no scale in levels"
    read = Result(
        "read_noise",
        value,
        "file units",
        spread,
        read_checks,
        read_details,
        READ_NOISE_BLIND_SPOTS,
    )
    return gain, read


def noise_curve_block(curve: NoiseCurve | None, image: WorkingImage) -> dict[str, Any] | None:
    """The `noise_vs_brightness` entry of the report: the bins, the trend, how they were made."""
    if curve is None:
        return None
    factor = _in_levels(image)
    t = trend(curve)
    return {
        "unit": "file units",
        "in_8bit_factor": factor,
        "blocks_considered": curve.blocks,
        "bins": [
            {
                "brightness": b.brightness,
                "sigma": b.sigma,
                "relative_scatter": b.scatter,
                "blocks": b.blocks,
                "left_out": b.left_out,
            }
            for b in curve.bins
        ],
        "smallest_bin_blocks": curve.smallest,
        "smallest_bin_reason": (
            f"a bin holds at least {MIN_BIN_BLOCKS} blocks, where one reading scatters by "
            f"{SCATTER / math.sqrt(MIN_BIN_BLOCKS):.1%} and its variance by "
            f"{2 * SCATTER / math.sqrt(MIN_BIN_BLOCKS):.1%}, as in noise_level"
        ),
        "trend": {
            "verdict": t.verdict,
            "chi_square_against_constant": t.chi_square,
            "degrees_of_freedom": t.dof,
            "chi_square_limit": t.limit,
            "slope": t.slope,
            "slope_scatter": t.slope_scatter,
        },
        "note": (
            "blocks of the windows the local map keeps, sorted by mean brightness; a bin left out "
            "of the trend and the line says why; sigma is the median-rule reading of the bin"
        ),
    }
