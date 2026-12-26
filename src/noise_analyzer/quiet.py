"""The picture with its scene held down: where a stripe hides behind detail, and how it is shown.

A stripe is equally strong everywhere in a picture; the scene's detail is loud in some places and
quiet in others. The search of `periodic` compares each bin of the spectrum with the median of the
bins round it, and where the scene is as strong as the stripe at the stripe's frequency that
median is the scene, not noise, and the stripe stays under the bar. This module makes the second
picture that `periodic` searches again:

1. The mean, the plane and the gentlest gradients (the lowest SMOOTH_ORDER cosines across each
   side) are taken out and the edge tapered over TAPER pixels, or the jump at the edge of the
   picture and the lobes of a gradient give false peaks.
2. The spectrum is levelled: each ring of frequencies (RING_BINS bins of the shorter side wide) is
   divided by the root of its median power, the rings joined by an interpolation of the log of
   the medians. A scene's spectrum falls with the distance from the centre, the stripe's does not.
3. Back in the picture, every value is limited to LIMIT spreads (the spread is the median of the
   absolute values over 0.6745). Detail that is loud in one place is a few large values; the limit
   takes their power away and a stripe, which is small everywhere, loses almost none.

Why the bins of this picture still follow the law the bars of `periodic` are made for. Those bars
need the bins of a floor block to be independent exponentials, which is what the Fourier
coefficient of a field of weakly dependent values is: a sum over thousands of pixels of values
that are each bounded (after the limit they are, by LIMIT spreads, so the Lindeberg condition of
the central limit theorem holds without further words) is a complex normal number and its power
is exponential. The limit is a pointwise map, so it keeps the values bounded and independent of
each other as far as they were, and it moves power from the loud places into the whole spectrum
(by Bussgang's result a clipped normal field is its own attenuated copy plus an uncorrelated
distortion, spread over the frequencies) and not into single bins. The levelling makes the
floor flat from ring to ring, which the floor of `periodic` follows in any case. This is a
claim about bins and not a proof about every picture, so `periodic` tests it on each picture: the
share of the second picture's bins over 3 and under a quarter of the floor's mean is compared
with the exponential law's, as it is for the first, and when it does not hold the second pass is
not used (see `periodic.QUIET_LAW`). A wave keeps its place: a cosine through the limit is a
cosine of the same frequency with a smaller amplitude, and the amplitude is taken from the picture
itself (see `periodic._describe_in`).

What a wave becomes on the way. A wave of height A, a cosine of that amplitude, is at its own bin
of the levelled spectrum multiplied by exp(-level / 2) (the levelling), and the picture is then
divided by the spread; the limit leaves it a share `kept` of its size (the share of the values that
the limit did not reach, to a first order: a wave is small beside the limit). So its height in the
returned picture is A x gain x kept, gain being, at each frequency, the product over the rounds of
exp(-level / 2) / spread, kept the product of the rounds' shares. `wavelimit` divides by that to
turn what the second search needs into a height in the picture itself.

Blind spot: a texture that covers the whole picture with the stripe's own spacing leaves no quiet
place, and its power at that frequency is in every ring median and every pixel's limit.
"""

import math
from dataclasses import dataclass, field

import numpy as np

# The edge of the picture is brought to zero over this many pixels, with a sine squared.
TAPER = 16
# Every value is limited to this many spreads of the levelled picture.
LIMIT = 2.5
# A ring of frequencies is this many bins of the shorter side wide.
RING_BINS = 2
# The least of the shorter side that this works on: below it a ring holds too few bins.
MIN_SIDE = 32
# How many times the picture is levelled and limited: a second time takes the power that the first
# left in the loud places, a third gains nothing more (on 96 scenes of text, grass, cloth, tiles,
# shapes and clouds with a stripe planted, the misses went 41, 33, 33).
ROUNDS = 2
# A smooth gradient or vignette is a huge line of the spectrum that no ring median sees, and the
# sidelobes of the window it leaks through reach out as lobes with nulls between them, which the
# search takes for waves (on 27 pictures with such a gradient 11 gave a false pattern). So the
# part of the picture that a cosine basis of this many half cycles across each side holds is taken
# out with the plane. (Holding the levelled bins of the slow part down instead put a step in the
# spectrum, and the lobes beside the step passed the tests on all of 40 such pictures.)
SMOOTH_ORDER = 8
# A picture of more pixels than this is levelled once: each round costs about 0.5 s at 4K, and the
# second search with it must not add more than a second there.
BIG_PICTURE = 4_000_000
# The spread is read from about this many values.
SPREAD_VALUES = 250_000
# When more than this share of the valid pixels hold one value (a flat picture stored in whole
# levels, noise under about 0.7 level) the median of the absolute values is that value's distance
# from the mean and the spread measures only the ripple that the levelling leaves, not the noise:
# 17 of 200 such pictures at noise 0.5 gave a false pattern. No second picture is made of them.
ONE_VALUE_SHARE = 0.5
# 0.6745 is the median of the absolute value of a standard normal.
MAD_TO_SPREAD = 0.6745


def _taper(n: int) -> np.ndarray:
    """A window that rises from 0 to 1 over TAPER pixels at each end and is 1 between."""
    t = np.clip(np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / TAPER, 0.0, 1.0)
    return np.sin(np.pi / 2 * t) ** 2


def _cosines(n: int) -> np.ndarray:
    """The first SMOOTH_ORDER columns of the cosine basis of n points, orthonormal."""
    k = np.arange(min(SMOOTH_ORDER, n))
    basis = np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * k[None, :] / n)
    return (basis / np.linalg.norm(basis, axis=0)).astype(np.float32)


def _smooth_part(data: np.ndarray) -> np.ndarray:
    """What the lowest cosines of the picture hold (the mean, the plane and the smooth gradients
    and vignettes), by projection: the basis is orthonormal on the pixels."""
    rows, cols = _cosines(data.shape[0]), _cosines(data.shape[1])
    return rows @ (rows.T @ data @ cols) @ cols.T


def _ring_medians(power: np.ndarray, order: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The median of `power` in each ring (NaN where a ring is empty): `order` sorts the bins by
    ring and `sizes` counts them, both the same for every round."""
    ordered = power.ravel()[order]
    ends = np.cumsum(sizes)
    medians = np.full(sizes.size, np.nan)
    for k in range(sizes.size):
        if sizes[k]:
            medians[k] = np.median(ordered[ends[k] - sizes[k] : ends[k]])
    return medians


@dataclass(frozen=True)
class QuietPicture:
    """What `quiet_picture` makes: the picture, or why there is none.

    `body` is the spread over the root mean square of the first levelled values: 1 for a normal
    field and less when detail makes a few values loud, which is the picture this pass is for.
    `gain` (a number per bin of the picture's `rfft2`) and `kept` are what a wave of height A in
    the input has become in the picture: A x gain x kept (see the module text)."""

    picture: np.ndarray | None
    reason: str | None = None
    body: float | None = None
    gain: np.ndarray | None = field(default=None, repr=False)
    kept: float = 1.0


def quiet_picture(luma: np.ndarray, valid: np.ndarray) -> QuietPicture:
    """The picture `luma` (pixels where `valid` is False are left out) with the plane taken off,
    its spectrum levelled and its values limited ROUNDS times (once above BIG_PICTURE pixels), in
    units of its own spread, with 0 where a pixel is not valid, with what it did to a wave.

    The picture is None, and the reason says why, for a picture that this cannot be done to: a
    side under MIN_SIDE, no valid pixel, more than ONE_VALUE_SHARE of the valid pixels on one
    value, or no variation.
    """
    h, w = luma.shape
    if min(h, w) < MIN_SIDE:
        return QuietPicture(None, f"a side under {MIN_SIDE} pixels")
    if not valid.any():
        return QuietPicture(None, "no valid pixel")
    seen = luma[valid]
    sample = seen[:: max(1, int(math.sqrt(seen.size / SPREAD_VALUES)) ** 2)]
    if np.unique(sample, return_counts=True)[1].max() > ONE_VALUE_SHARE * sample.size:
        return QuietPicture(
            None, f"more than {ONE_VALUE_SHARE:.0%} of the valid pixels hold one value"
        )
    mean = float(seen.mean())
    data = np.where(valid, luma, mean).astype(np.float32) - np.float32(mean)
    data -= _smooth_part(data)
    window = (_taper(h)[:, None] * _taper(w)[None, :]).astype(np.float32)
    data = (data - float((data * window).sum() / window.sum())) * window
    inner = valid[TAPER:-TAPER, TAPER:-TAPER]
    if not inner.any():
        inner = valid
        edge = (slice(None), slice(None))
    else:
        edge = (slice(TAPER, -TAPER), slice(TAPER, -TAPER))
    # the spread is the median of every few values: enough for a number of this kind
    stride = max(1, int(math.sqrt(inner.size / SPREAD_VALUES)))
    n = min(h, w)
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]) * (n / RING_BINS)
    rings = n // RING_BINS + 1
    ring = np.minimum(radius.astype(np.int16), rings - 1)
    order = np.argsort(ring.ravel(), kind="stable")
    sizes = np.bincount(ring.ravel(), minlength=rings)
    out, body = data, 0.0
    gain = np.ones(radius.shape, dtype=np.float32)
    kept = 1.0
    for turn in range(ROUNDS if h * w <= BIG_PICTURE else 1):
        spectrum = np.fft.rfft2(out if turn == 0 else out * window)
        power = spectrum.real**2 + spectrum.imag**2
        medians = _ring_medians(power, order, sizes)
        seen = np.nonzero(np.isfinite(medians) & (medians > 0))[0]
        if seen.size == 0:
            return QuietPicture(None, "the picture does not vary")
        tiny = medians[seen].max() * 1e-12
        # a ring's median stands at the middle of the ring: ring k spans radius k to k + 1
        level = np.interp(radius - 0.5, seen, np.log(np.maximum(medians[seen], tiny)))
        scale = np.exp(-level / 2)
        spectrum *= scale.astype(np.float32)
        levelled = np.fft.irfft2(spectrum, s=(h, w))
        values = levelled[edge][::stride, ::stride][inner[::stride, ::stride]]
        spread = float(np.median(np.abs(values)) / MAD_TO_SPREAD)
        rms = float(np.sqrt(np.mean(values * values)))
        if spread <= 0 or rms <= 0:
            return QuietPicture(None, "the picture does not vary")
        body = body or spread / rms
        out = np.clip(levelled / spread, -LIMIT, LIMIT)
        gain *= (scale / spread).astype(np.float32)
        kept *= float(np.mean(np.abs(values) < LIMIT * spread))
    out[~valid] = 0.0
    return QuietPicture(out, None, body, gain, kept)
