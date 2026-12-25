"""Noise against brightness of one picture: the curve, and the line var = a x + b through it.

The maths is section 4 of docs/math-walkthrough.html. A 2 x 2 block gives a brightness, its
mean (a + b + c + d) / 4, and an HH value whose variance is the mean of its four pixels'
variances, as each weight squares to 1/4. Sorting the blocks of the windows the local map keeps
by brightness and reading the median rule in each bin therefore gives one noise level per
brightness. A bin of n blocks reads to SCATTER / sqrt(n) of itself, so its variance to twice
that. The least n is MIN_BIN_BLOCKS = 1024, the count `noise_level` also asks for, where one
reading scatters by 3.6% and its variance by 7.2%.

Poisson noise with gain a and read noise variance b has variance a x + b. Brightness is the
measured one, not the true one. That does not tilt the line: given the sum S of four Poisson
counts, the variance of HH is a S / 4 + b, exactly linear in the measured mean S / 4 (a
multinomial split of S), so no regression dilution enters.

Fitting the line: the weight of a bin is 1 / Var(v_i), v_i being the bin's squared reading and
Var(v_i) = (2 SCATTER v_i / sqrt(n_i))^2, which is proportional to the square of the variance
the bin should have. Taking v_i from the measurement itself pulls the line down, because a bin
that read low gets more weight and one that read high gets less. So the weights come from the
fitted variance a x_i + b, with the fit repeated until it stops changing. The scatters of a and b
are the roots of the diagonal of (X' W X)^-1, X holding the columns x and 1. Chi square of the
fit is the sum of (v_i - a x_i - b)^2 / Var(v_i) with the fitted variances, on bins - 2 degrees
of freedom.

A picture that does not have its brightness made from one channel has no such line: the noise
of the mix of three channels with weights w_c is w_c^2 (a x_c + b) summed, which is
a (sum w_c^2 x_c) + b (sum w_c^2), a straight line in brightness sum w_c x_c only for a grey
picture, where it is 0.5619 a Y + 0.5619 b. The loader has only the brightness, so for a colour
picture no value is given.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from noise_analyzer.image import LUMA_WEIGHTS, WorkingImage
from noise_analyzer.localmap import LocalNoise
from noise_analyzer.measure import MAD_K, SCATTER, _block_any, median_abs
from noise_analyzer.result import Check, Result

# Fewest blocks in a bin: one bin then reads to 3.6%, as `noise_level` asks of its blocks.
MIN_BIN_BLOCKS = 1024
MAX_BINS = 16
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
)
READ_NOISE_BLIND_SPOTS = NOISE_GAIN_BLIND_SPOTS + (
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


def read_curve(image: WorkingImage, local: LocalNoise | None) -> NoiseCurve | None:
    """Noise against brightness over the blocks of the windows the local map keeps.

    A block counts when its window is kept (read, not marked as scene detail or smoothed noise)
    and none of its pixels is at a limit, piled up or invalid. The blocks are sorted by mean
    brightness into min(16, blocks / 1024) bins of equal count, ties kept together, and a bin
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
    which = assign_bins(brightness, count)
    bins: list[Bin] = []
    for k in range(int(which.max()) + 1):
        mask = which == k
        v = values[mask]
        sigma = (
            median_abs(v, local.step) if local.step is not None else float(np.median(v))
        ) / MAD_K
        bins.append(Bin(float(brightness[mask].mean()), float(sigma), int(v.size)))
    return NoiseCurve(_leave_out(tuple(bins), image, local.step), total, local.step)


def _leave_out(bins: tuple[Bin, ...], image: WorkingImage, cell: float | None) -> tuple[Bin, ...]:
    """Marks the bins whose noise a limit or the stored steps spoil, with the reason in words."""
    mixes = image.channels >= 3 and cell is None
    one = None if image.step is None else image.step * (math.sqrt(LUMA_SQUARES) if mixes else 1.0)
    out = []
    for b in bins:
        reason = None
        if b.brightness - LIMIT_SCATTERS * b.sigma < 0:
            reason = "within three noise levels of black, where noise is cut off"
        elif b.brightness + LIMIT_SCATTERS * b.sigma > image.white:
            reason = "within three noise levels of white, where noise is cut off"
        elif one is not None and b.sigma < one:
            reason = "noise under one step of the stored values"
        out.append(Bin(b.brightness, b.sigma, b.blocks, reason))
    return tuple(out)


def trend(curve: NoiseCurve) -> Trend:
    """Chi square of the bins' noise levels against one constant, and the sign of the slope.

    Under a constant level c the bin's level has scatter SCATTER c / sqrt(n), so the best
    constant weights by n: c = sum(n s) / sum(n), and chi square = sum(n (s - c)^2) /
    (SCATTER c)^2 on bins - 1 degrees of freedom. It is compared with its own limit. When it
    passes the verdict is "level". When it fails, the slope of s on brightness, weighted by n, is
    compared with its scatter SCATTER c / sqrt(sum(n (x - mean)^2)): at TREND_SCATTERS or more
    the verdict is "rises" or "falls", otherwise "varies".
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
    if chi2 <= limit:
        verdict = "level"
    elif abs(slope) >= TREND_SCATTERS * scatter:
        verdict = "rises" if slope > 0 else "falls"
    else:
        verdict = "varies"
    return Trend(verdict, chi2, dof, limit, slope, scatter)


def fit_line(
    x: np.ndarray, v: np.ndarray, n: np.ndarray, measured_weights: bool = False
) -> LineFit | None:
    """The weighted straight line v = slope x + intercept through bins of variance `v`.

    The weights are 1 / (2 SCATTER f / sqrt(n))^2 with f the fitted variance of the bin,
    started from the measured one and repeated until slope and intercept change by under 1e-12
    of themselves (at most 200 times). `measured_weights` keeps f at the measured variance:
    that pulls the line down and is here only so that its bias can be shown. A fitted variance
    of 0 or below in any bin ends the repeat with `settled` False. None when fewer than 2 bins.
    """
    if len(x) < 2:
        return None
    xs, vs = float(np.max(np.abs(x))) or 1.0, float(np.max(np.abs(v))) or 1.0
    xn, vn = x / xs, v / vs
    design = np.column_stack([xn, np.ones_like(xn)])
    variance = vn.copy()
    params = np.zeros(2)
    settled, rounds = False, 0
    while rounds < 200:
        rounds += 1
        weight = n / (2 * SCATTER * np.maximum(variance, _FLOOR)) ** 2
        normal = design.T @ (design * weight[:, None])
        try:
            params_new = np.linalg.solve(normal, design.T @ (weight * vn))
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
        if converged:
            settled = True
            break
    fitted = design @ params
    use = vn if measured_weights else fitted
    sd = 2 * SCATTER * np.maximum(use, _FLOOR) / np.sqrt(n)
    weight = 1 / sd**2
    covariance = np.linalg.inv(design.T @ (design * weight[:, None]))
    chi2 = float(np.sum(((vn - fitted) / sd) ** 2))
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
        return none("no 2 x 2 block")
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
    fit = fit_line(x, s**2, n)
    if fit is None:
        return none("the line could not be fitted", (linear, enough))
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
    factor = _in_levels(image)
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
    }
    gain_details = dict(common)
    gain_details["meaning"] = (
        "the variance of the noise grows by this many squared file units for each file unit of "
        "brightness. If the noise counts photons, one file unit is 1 / a photons and a is the "
        "file units per photon; nothing is claimed beyond that"
    )
    if factor is not None and not image.white_assumed:
        in_levels = fit.slope * factor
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
    if b < -sb:
        value, spread = None, None
        read_details["reason"] = (
            "the intercept is below 0 by more than its scatter, which no read noise gives"
        )
    elif b <= sb:
        value, spread = 0.0, math.sqrt(sb)
        read_details["note"] = (
            "the intercept is within its scatter of 0: 0 is given and the scatter is the root of "
            "the intercept's scatter, an upper bound for the read noise"
        )
    else:
        value, spread = math.sqrt(b), sb / (2 * math.sqrt(b))
    if value is not None and factor is not None:
        read_details["in_8bit_levels"] = value * factor
    read = Result(
        "read_noise", value, "file units", spread, checks, read_details, READ_NOISE_BLIND_SPOTS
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
