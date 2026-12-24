"""Comparison of a test picture y with a clean reference x of the same size (build step 2a).

Both pictures are put on a scale where 0 is black and 1 is full scale. The model
is y(p) = gain * x(p - shift) + offset + n(p). The math is derived in the
reference-comparison section of docs/math-walkthrough.html.
"""

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from noise_analyzer.image import WorkingImage
from noise_analyzer.measure import (
    MAD_K,
    MAX_EXCLUDED,
    clipped_fraction,
    compute_bands,
    haar_level,
    median_abs,
    noise_level,
    whiteness_ratio,
)
from noise_analyzer.report import cross_checks
from noise_analyzer.result import Check, Result

# Fewer usable pixels than this and a fit has too little to stand on.
MIN_PIXELS = 64
# The shift needs a crop of at least this many pixels on each side. At 16 the
# low-frequency band below still holds about twenty independent bins.
MIN_SIDE = 16
# The plane is fitted below this radius, in cycles per pixel. After the whole
# pixel part is taken out the rest is under one pixel, and 2 pi * 0.25 * 1 is a
# quarter turn, far from the half turn where phase wraps. Past it, resampled
# pictures are damped and aliased and the phase stops following a plane.
BAND = 0.25
# A bin takes part only when noise moves its phase by at most this many radians
# (one standard deviation). Past it the phase is nearly uniform and the straight
# line model does not hold for that bin.
PHASE_NOISE_MAX = 0.3
# The Hann window leaks each bin into the bins next to it, so power that is not
# scene detail sits at most one bin from where detail is. Along an axis whose
# detail is leakage only, the weighted root mean square bin index is 1 at most.
# Detail along an axis must reach past that for a shift along it to be measured.
MIN_REACH = 2.0
# A shift scatter above a quarter pixel cannot tell a half-pixel shift from none.
MAX_SHIFT_SPREAD = 0.25
# After the whole pixel part, the rest must lie within this. A larger rest means
# the whole pixel part was probably taken wrong.
MAX_FRACTION = 0.75
# The residual of the plane fit, in units of the phase noise that bin should have.
MAX_PLANE_MISFIT = 2.0
# A gain scatter above this says nothing, as the reference has too little contrast.
MAX_GAIN_SPREAD = 0.1
# A shift lowers the fitted gain by this share at most before `aligned` fails.
MAX_GAIN_BIAS = 0.01
# Scene texture left in the remainder by the measured shift may add this share of
# the reading. At 0.2 it lifts the reading by 2% (variances add).
MAX_LEAK_SHARE = 0.2
# The model noise cannot be zero or the phase variance of every bin would be.
SIGMA_FLOOR = 1e-6
# Bins whose power is below this share of the strongest are rounding noise.
POWER_FLOOR = 1e-9

DIFFERENCE_BLIND_SPOTS = (
    "the scatter treats pixels as independent; scene detail that differs between the "
    "pictures is correlated across pixels, and the true scatter is larger",
    "pixels at a limit stay in this reading, so a limit that cut one picture shows as a difference",
    "rotation, scaling and local movement are not modelled",
)
SHIFT_BLIND_SPOTS = (
    "one shift for the whole picture; rotation, scaling and local movement are not modelled",
    "a picture whose content was resampled or warped can pass with a shift that is "
    "a blend of different local shifts",
    "the scatter assumes the pictures differ by noise only; unrelated detail is not seen",
    "content that repeats with a short period can give a whole pixel part off by one period",
)
GAIN_BLIND_SPOTS = (
    "noise in the reference itself lowers the gain: the fitted slope is its true value "
    "times the reference's share of variance that is scene",
    "a tone curve between the pictures is fitted by one straight line",
    "rotation, scaling and local movement are not modelled and widen the residual",
    "a shift under the limit still lowers the gain a little",
)
OFFSET_BLIND_SPOTS = (
    "the offset is where the line meets a black reference, so it carries the gain's error "
    "multiplied by the reference's mean brightness",
    "a tone curve between the pictures is fitted by one straight line",
    "rotation, scaling and local movement are not modelled and widen the residual",
    "pixels at a limit are left out of the fit",
)
NOISE_BLIND_SPOTS = (
    "rotation, scaling and local movement are not modelled; an edge that sits in a "
    "different place in the two pictures is counted as noise",
    "noise in the reference itself is counted: the variances of the two pictures add",
    "smoothing of the test picture leaves scene edges in the remainder and hides the "
    "noise it removed",
    "a shift under the limit still leaves a little scene texture in the remainder",
    "a tone curve between the pictures, or a gain the check cannot tell from 1, leaves "
    "scene texture in the remainder",
    "noise whose strength varies with brightness or across the picture is blended into one number",
    "rounding of the test picture adds 1/12 of a squared level to the reading",
)


@dataclass(frozen=True)
class Pair:
    """Two pictures of one size on the scale where 0 is black and 1 is full scale."""

    test: WorkingImage
    reference: WorkingImage
    y: np.ndarray
    x: np.ndarray
    usable: np.ndarray
    fit: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.test.height, self.test.width


def pair_images(test: WorkingImage, reference: WorkingImage) -> Pair:
    """Checks the pictures can be compared and puts them on one scale.

    A pixel is usable when both pictures hold a value there. It is fit-worthy
    when no picture has it at a limit or on a level where values pile up, since
    noise there has been cut off.
    """
    if (test.width, test.height) != (reference.width, reference.height):
        raise ValueError(
            f"the reference is {reference.width} x {reference.height} but the test picture "
            f"is {test.width} x {test.height}; the two must have the same size"
        )
    if test.transfer != reference.transfer:
        raise ValueError(
            f"the test picture is {test.transfer} and the reference is {reference.transfer}; "
            "state --transfer to say how both files relate to light"
        )
    usable = ~(test.invalid | reference.invalid)
    limited = (
        test.at_low
        | test.at_high
        | test.piled
        | reference.at_low
        | reference.at_high
        | reference.piled
    )
    return Pair(
        test,
        reference,
        test.luma.astype(np.float64) / test.white,
        reference.luma.astype(np.float64) / reference.white,
        usable,
        usable & ~limited,
    )


def _few_left_out(kept: np.ndarray, why: str) -> Check:
    share = 1 - float(np.count_nonzero(kept)) / kept.size
    return Check("few_pixels_left_out", share <= MAX_EXCLUDED, why, share)


def _enough_pixels(n: int) -> Check:
    return Check("enough_pixels", n >= MIN_PIXELS, f"{n} usable pixels; {MIN_PIXELS} wanted", n)


FIT_LEFT_OUT = "pixels with no value, or at a limit, in either picture are left out of the fit"


def _in_8bit_levels(pair: Pair, value: float) -> float | None:
    unsure = any(i.white_assumed and i.above_white for i in (pair.test, pair.reference))
    return None if unsure else value * 255


def difference_readings(pair: Pair) -> tuple[Result, Result]:
    """Mean and root mean square of d = y - x over every usable pixel.

    Both are plain readings: pixels at a limit stay in. With n independent
    pixels, the mean of d scatters by sd(d) / sqrt(n). The mean square scatters
    by sd(d^2) / sqrt(n), and the root of it by that over 2 rms (delta rule).
    """
    d = (pair.y - pair.x)[pair.usable]
    n = int(d.size)
    names = ("difference_mean", "difference_rms")
    unit = "fraction of full scale"
    checks = (
        _enough_pixels(n),
        _few_left_out(pair.usable, "pixels with no value in either picture are left out"),
    )
    if n == 0:
        empty = [
            Result(name, None, unit, None, checks, {}, DIFFERENCE_BLIND_SPOTS) for name in names
        ]
        return empty[0], empty[1]
    mean = float(d.mean())
    rms = math.sqrt(float(np.mean(d * d)))
    mean_spread = float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else None
    if rms == 0:
        rms_spread: float | None = 0.0
    elif n > 1:
        rms_spread = float((d * d).std(ddof=1)) / (2 * rms * math.sqrt(n))
    else:
        rms_spread = None
    psnr = -20 * math.log10(rms) if rms > 0 else None
    mean_result = Result(
        "difference_mean",
        mean,
        unit,
        mean_spread,
        checks,
        {"in_8bit_levels": _in_8bit_levels(pair, mean), "pixels": n},
        DIFFERENCE_BLIND_SPOTS,
    )
    rms_result = Result(
        "difference_rms",
        rms,
        unit,
        rms_spread,
        checks,
        {"in_8bit_levels": _in_8bit_levels(pair, rms), "psnr_db": psnr, "pixels": n},
        DIFFERENCE_BLIND_SPOTS,
    )
    return mean_result, rms_result


# ---------- shift ----------


def _hann(n: int) -> np.ndarray:
    return np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2


@dataclass(frozen=True)
class Spectra:
    """Half-plane spectra of a windowed pair, with what is needed to read them.

    `energy` is the sum of squared window values E. `bandwidth` is
    N sum(w^4) / E^2, which is 3.78 for a full two-dimensional Hann window.
    Noise passes through the window once, and the signal's slope passes through
    it once more, so a shift estimated from N bins as if they were independent
    scatters 3.78 times too little in variance. The ratio is that of the window's
    fourth power sum to the square of its second.
    """

    power: np.ndarray
    cross: np.ndarray
    fx: np.ndarray
    fy: np.ndarray
    multiplicity: np.ndarray
    pixels: int
    energy: float
    bandwidth: float
    shape: tuple[int, int]


def _windowed(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Values minus their window-weighted mean, times the window.

    Taking the mean out under the window leaves the zero-frequency bin at zero.
    """
    mean = float((weight * values).sum() / weight.sum()) if weight.sum() > 0 else 0.0
    return (values - mean) * weight


def _spectra(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Spectra:
    """Cross-spectrum S = Y conj(X) of two crops; pixels outside `mask` carry no weight."""
    h, w = x.shape
    window = np.outer(_hann(h), _hann(w)) * mask
    fx_, fy_ = np.fft.rfft2(_windowed(x, window)), np.fft.rfft2(_windowed(y, window))
    multiplicity = np.full(w // 2 + 1, 2.0)
    multiplicity[0] = 1.0
    if w % 2 == 0:
        multiplicity[-1] = 1.0
    return Spectra(
        np.abs(fx_) ** 2,
        fy_ * np.conj(fx_),
        np.broadcast_to(np.fft.rfftfreq(w)[None, :], fx_.shape),
        np.broadcast_to(np.fft.fftfreq(h)[:, None], fx_.shape),
        np.broadcast_to(multiplicity[None, :], fx_.shape),
        h * w,
        float((window**2).sum()),
        h * w * float((window**4).sum()) / float((window**2).sum()) ** 2,
        (h, w),
    )


def _whole_pixel_part(spectra: Spectra, shape: tuple[int, int]) -> tuple[int, int] | None:
    """Peak of the inverse transform of S / |S|: whole pixel shift as (rows, columns)."""
    mag = np.abs(spectra.cross)
    top = float(mag.max())
    if top == 0:
        return None
    unit = np.where(mag > POWER_FLOOR * top, spectra.cross / np.where(mag > 0, mag, 1), 0)
    surface = np.fft.irfft2(unit, s=shape)
    iy, ix = (int(i) for i in np.unravel_index(int(np.argmax(surface)), surface.shape))
    return (iy - shape[0] if iy > shape[0] // 2 else iy), (
        ix - shape[1] if ix > shape[1] // 2 else ix
    )


def _crop(a: np.ndarray, whole: tuple[int, int], moved: bool) -> np.ndarray:
    """The part of `a` both pictures show, when y's content sits `whole` pixels from x's.

    y[i] shows what x showed at i - whole, so y keeps rows from max(whole, 0)
    and x keeps rows up to the end minus max(whole, 0).
    """
    rows, cols = (whole[0], whole[1]) if moved else (-whole[0], -whole[1])
    return a[max(rows, 0) : a.shape[0] + min(rows, 0), max(cols, 0) : a.shape[1] + min(cols, 0)]


def block_sigma(values: np.ndarray, bad: np.ndarray) -> float | None:
    """The median rule on the HH of `values`, ignoring blocks that touch a `bad` pixel."""
    _, hh = haar_level(values)
    near, _ = haar_level(bad.astype(np.float64))
    fine = np.abs(hh[near == 0])
    return median_abs(fine) / MAD_K if fine.size else None


@dataclass(frozen=True)
class Alignment:
    """What the cross-spectrum says about where y sits against x."""

    x: float | None
    y: float | None
    spread_x: float | None
    spread_y: float | None
    whole: tuple[int, int]
    bins: int
    misfit: float | None
    checks_x: tuple[Check, ...]
    checks_y: tuple[Check, ...]
    spectra: Spectra | None
    details: dict[str, float | int | str | None]
    flat: bool = False

    def predict(self) -> tuple[float, float] | None:
        """Relative gain loss and HH scene leak (in full-scale units) the shift causes.

        With power P at frequency f, a shift s turns the regression slope of y on
        x into its autocorrelation at s: loss = 1 - sum(P cos(2 pi f.s)) / sum(P).
        The remainder y - x then holds x(p) - x(p - s), whose HH has the variance
        sum(P |1 - e^(-2 pi i f.s)|^2 |h|^2) / (N E), with |h|^2 = 4 sin^2(pi fx)
        sin^2(pi fy) for the HH filter and E the window's energy.

        A shift that could not be measured is unknown, not zero. Bins that vary
        along that axis then get the worst case, 1 - cos <= 2 and
        |1 - e^(i theta)|^2 <= 4. Bins that do not vary along it do not care.
        A flat reference has nothing to leak, and gives (0, 0).
        """
        if self.flat:
            return 0.0, 0.0
        if self.spectra is None:
            return None
        sp = self.spectra
        weight = sp.power * sp.multiplicity
        total = float(weight.sum())
        if total == 0:
            return 0.0, 0.0
        theta = 2 * np.pi * (sp.fx * (self.x or 0.0) + sp.fy * (self.y or 0.0))
        unknown = ((self.x is None) & (sp.fx != 0)) | ((self.y is None) & (sp.fy != 0))
        loss = float((weight * np.where(unknown, 2.0, 1 - np.cos(theta))).sum() / total)
        h2 = 4 * np.sin(np.pi * sp.fx) ** 2 * np.sin(np.pi * sp.fy) ** 2
        leak = float((weight * np.where(unknown, 4.0, 2 * (1 - np.cos(theta))) * h2).sum())
        return loss, math.sqrt(max(leak, 0.0) / (sp.pixels * sp.energy))


def _fit_plane(
    spectra: Spectra, sigma: float
) -> tuple[np.ndarray, np.ndarray, float, int, tuple[float, float]] | None:
    """Weighted least squares of phase = -2 pi (fx dx + fy dy) over the low band.

    Returns the shift, its covariance, the misfit, the bin count and the reach
    along each axis; None when too few bins qualify. A bin's phase variance is
    sigma^2 E / (2 |X|^2) for noise of level sigma in y, so the weights are the
    inverse of that. The misfit is sqrt(sum(r^2 / var) / (m - 2)), 1 when the
    straight line explains the phases as well as the noise says. The reach along
    an axis is the weighted root mean square bin index there.
    """
    radius = np.hypot(spectra.fx, spectra.fy)
    inside = (radius > 0) & (radius <= BAND) & ((spectra.fx > 0) | (spectra.fy > 0))
    power = spectra.power
    inside &= power > POWER_FLOOR * float(power.max())
    var = np.full(power.shape, np.inf)
    np.divide(sigma**2 * spectra.energy, 2 * power, out=var, where=power > 0)
    inside &= var <= PHASE_NOISE_MAX**2
    m = int(np.count_nonzero(inside))
    if m < 3:
        return None
    a = -2 * np.pi * np.stack([spectra.fx[inside], spectra.fy[inside]], axis=1)
    s = spectra.cross[inside]
    w = 1 / var[inside]
    shift = np.zeros(2)
    for _ in range(3):
        r = np.angle(s * np.exp(-1j * (a @ shift)))
        root = np.sqrt(w)
        step, *_ = np.linalg.lstsq(a * root[:, None], r * root, rcond=1e-8)
        shift = shift + step
    r = np.angle(s * np.exp(-1j * (a @ shift)))
    info = (a * w[:, None]).T @ a
    ridge = 1e-12 * float(np.trace(info))
    cov = np.linalg.inv(info + ridge * np.eye(2)) if ridge > 0 else np.full((2, 2), np.inf)
    misfit = math.sqrt(float((w * r * r).sum()) / (m - 2)) if m > 2 else math.inf
    index = (
        spectra.fx[inside] * spectra.shape[1],
        spectra.fy[inside] * spectra.shape[0],
    )
    reach = tuple(math.sqrt(float((w * k * k).sum() / w.sum())) for k in index)
    return shift, cov, misfit, m, (reach[0], reach[1])


def align(pair: Pair) -> Alignment:
    """Whole pixel part from the whitened cross-spectrum, then a plane fit for the rest."""
    h, w = pair.shape
    base_checks: tuple[Check, ...] = ()
    empty = Alignment(None, None, None, None, (0, 0), 0, None, (), (), None, {})
    n = int(np.count_nonzero(pair.fit))
    pixel_check = Check(
        "enough_pixels",
        min(h, w) >= MIN_SIDE and n >= MIN_PIXELS,
        f"{n} usable pixels in a {w} x {h} picture; {MIN_PIXELS} and {MIN_SIDE} a side wanted",
        n,
    )
    base_checks = (pixel_check, _few_left_out(pair.fit, FIT_LEFT_OUT))
    if not pixel_check.passed:
        return replace(empty, checks_x=base_checks, checks_y=base_checks)
    first = _spectra(pair.x, pair.y, pair.fit)
    flat_reference = float(pair.x[pair.fit].std()) <= SIGMA_FLOOR
    whole = None
    if not flat_reference and float(pair.y[pair.fit].std()) > SIGMA_FLOOR:
        whole = _whole_pixel_part(first, (h, w))
    if whole is None:
        flat = Check("has_structure", False, "a picture with no detail has no measurable shift")
        return replace(
            empty,
            checks_x=base_checks + (flat,),
            checks_y=base_checks + (flat,),
            spectra=first,
            flat=flat_reference,
        )
    xc, yc, mc = (
        _crop(pair.x, whole, False),
        _crop(pair.y, whole, True),
        _crop(pair.fit, whole, True),
    )
    mc = mc & _crop(pair.fit, whole, False)
    if min(xc.shape) < MIN_SIDE or int(np.count_nonzero(mc)) < MIN_PIXELS:
        short = Check(
            "enough_pixels", False, f"after the whole pixel shift {whole} too little is shared"
        )
        return replace(
            empty, whole=whole, checks_x=base_checks + (short,), checks_y=base_checks + (short,)
        )
    spectra = first if whole == (0, 0) else _spectra(xc, yc, mc)
    sigma = block_sigma(yc - xc, ~mc)
    sigma = SIGMA_FLOOR if sigma is None else max(sigma, SIGMA_FLOOR)
    fit = _fit_plane(spectra, sigma)
    details: dict[str, float | int | str | None] = {
        "whole_pixels_x": whole[1],
        "whole_pixels_y": whole[0],
        "band": BAND,
    }
    if fit is None:
        none = Check("has_structure", False, "too few bins rise above the noise to fit a shift")
        return replace(
            empty,
            whole=whole,
            spectra=spectra,
            checks_x=base_checks + (none,),
            checks_y=base_checks + (none,),
            details=details,
        )
    shift, cov, misfit, bins, reach = fit
    # The misfit rescales the model's noise to what the phases show, so noise taken too
    # high, by scene detail the shift leaves in HH, does not carry into the spread.
    spreads = [misfit * math.sqrt(spectra.bandwidth * float(cov[i, i])) for i in range(2)]
    fractions = (float(shift[0]), float(shift[1]))
    details.update(
        {
            "bins": bins,
            "misfit": misfit,
            "noise_assumed": sigma,
            "reach_x": reach[0],
            "reach_y": reach[1],
        }
    )
    plane = Check(
        "plane_fits",
        misfit <= MAX_PLANE_MISFIT,
        "the phases should lie on one plane to within the noise; rotation, scaling "
        "or local movement bend it",
        misfit,
    )
    out: list[tuple[float | None, float | None, tuple[Check, ...]]] = []
    for axis in range(2):
        name = "xy"[axis]
        measurable = (
            math.isfinite(spreads[axis])
            and spreads[axis] <= MAX_SHIFT_SPREAD
            and reach[axis] >= MIN_REACH
        )
        structure = Check(
            "has_structure",
            measurable,
            f"the shift along {name} needs detail that varies along {name}, over at least "
            f"{MIN_REACH:g} bins, and a scatter under {MAX_SHIFT_SPREAD} pixel",
            spreads[axis] if math.isfinite(spreads[axis]) else None,
        )
        rest = Check(
            "whole_pixel_step_found",
            abs(fractions[axis]) <= MAX_FRACTION,
            f"the part left after the whole pixel step should lie within {MAX_FRACTION}",
            abs(fractions[axis]),
        )
        total = (fractions[0] + whole[1]) if axis == 0 else (fractions[1] + whole[0])
        out.append(
            (
                total if measurable else None,
                spreads[axis] if measurable else None,
                base_checks + (structure, rest, plane),
            )
        )
    return Alignment(
        out[0][0],
        out[1][0],
        out[0][1],
        out[1][1],
        whole,
        bins,
        misfit,
        out[0][2],
        out[1][2],
        spectra,
        details,
    )


def shift_readings(alignment: Alignment) -> tuple[Result, Result]:
    results = []
    for value, spread, checks, name in (
        (alignment.x, alignment.spread_x, alignment.checks_x, "shift_x"),
        (alignment.y, alignment.spread_y, alignment.checks_y, "shift_y"),
    ):
        results.append(
            Result(name, value, "pixels", spread, checks, alignment.details, SHIFT_BLIND_SPOTS)
        )
    return results[0], results[1]


# ---------- gain, offset and the noise left over ----------


def _aligned_check(alignment: Alignment) -> Check:
    note = (
        f"the measured shift lowers the fitted gain by at most {MAX_GAIN_BIAS:.0%}; "
        "a shift that could not be measured counts as unknown"
    )
    predicted = alignment.predict()
    if predicted is None:
        return Check("aligned", False, "the shift could not be measured; " + note)
    return Check("aligned", predicted[0] <= MAX_GAIN_BIAS, note, predicted[0])


def gain_offset(pair: Pair, alignment: Alignment) -> tuple[Result, Result]:
    """Least-squares line y = gain * x + offset over the pixels fit for it.

    Noise in y does not bias the slope, because it is uncorrelated with x. The
    slope scatters by s / (sd(x) sqrt(n)), s being the residual spread about the
    line, and the intercept by s sqrt(1/n + mean(x)^2 / (n var(x))).
    """
    x, y = pair.x[pair.fit], pair.y[pair.fit]
    n = int(x.size)
    checks = [_enough_pixels(n), _few_left_out(pair.fit, FIT_LEFT_OUT)]
    gain_unit, offset_unit = "ratio", "fraction of full scale"
    details: dict[str, float | int | str | None] = {"pixels": n}

    def nothing(extra: Check | None = None) -> tuple[Result, Result]:
        both = tuple(checks + ([extra] if extra else []) + [_aligned_check(alignment)])
        return (
            Result("gain", None, gain_unit, None, both, details, GAIN_BLIND_SPOTS),
            Result("offset", None, offset_unit, None, both, details, OFFSET_BLIND_SPOTS),
        )

    note = "a reference with almost no contrast does not fix the gain"
    if n < 3:
        return nothing(Check("reference_has_contrast", False, note))
    mean_x, mean_y = float(x.mean()), float(y.mean())
    sxx = float(((x - mean_x) ** 2).sum())
    sd_x = math.sqrt(sxx / n)
    if sd_x <= SIGMA_FLOOR:
        return nothing(Check("reference_has_contrast", False, note, sd_x))
    gain = float(((x - mean_x) * (y - mean_y)).sum()) / sxx
    offset = mean_y - gain * mean_x
    residual = y - gain * x - offset
    residual_sd = math.sqrt(float((residual**2).sum()) / (n - 2))
    gain_spread = residual_sd / math.sqrt(sxx)
    contrast = Check(
        "reference_has_contrast",
        gain_spread <= MAX_GAIN_SPREAD,
        f"the gain's scatter must be under {MAX_GAIN_SPREAD}; {note}",
        gain_spread,
    )
    if not contrast.passed:
        return nothing(contrast)
    offset_spread = residual_sd * math.sqrt(1 / n + mean_x**2 / sxx)
    details.update({"residual_sd": residual_sd, "reference_sd": sd_x})
    checks += [contrast, _aligned_check(alignment)]
    return (
        Result("gain", gain, gain_unit, gain_spread, tuple(checks), details, GAIN_BLIND_SPOTS),
        Result(
            "offset", offset, offset_unit, offset_spread, tuple(checks), details, OFFSET_BLIND_SPOTS
        ),
    )


def _common_step(pair: Pair) -> float | None:
    """Spacing of d = y - x on the full-scale scale, when both pictures sit on a grid.

    The difference of two grids stays on the finer one when the coarser spacing
    is a whole multiple of it, which holds for 8-bit against 16-bit.
    """
    steps = [i.step / i.white for i in (pair.test, pair.reference) if i.step is not None]
    if len(steps) < 2:
        return None
    fine, coarse = min(steps), max(steps)
    ratio = coarse / fine
    return fine if abs(ratio - round(ratio)) <= 1e-3 * ratio else None


def added_noise(pair: Pair, gain: Result, alignment: Alignment) -> Result:
    """The median rule on the HH of what is left of y once the reference is taken out.

    Scene texture is in both pictures and cancels. When the gain agrees with 1
    within three of its spreads the remainder is d = y - x itself: the offset
    cancels in HH, and d stays on the grid of whole levels when both files do.
    Otherwise it is y - gain * x. The step-1 checks run on the remainder.
    """
    use_difference = (
        gain.value is None or gain.spread is None or abs(gain.value - 1) <= 3 * gain.spread
    )
    factor = 1.0 if use_difference or gain.value is None else gain.value
    values = np.where(pair.usable, pair.y - factor * pair.x, 0.0)
    remainder = replace(
        pair.test,
        luma=values.astype(np.float32),
        white=1.0,
        white_assumed=False,
        above_white=False,
        bit_depth=None,
        step=_common_step(pair) if use_difference else None,
        transfer_assumed=False,
        at_low=np.zeros_like(pair.usable),
        at_high=np.zeros_like(pair.usable),
        piled=pair.usable & ~pair.fit,
        invalid=~pair.usable,
        notes=(),
    )
    bands = compute_bands(remainder)
    level = noise_level(bands, remainder)
    checks = level.checks + cross_checks(
        remainder, clipped_fraction(remainder), whiteness_ratio(bands)
    )
    predicted = alignment.predict()
    allowed = max(MAX_LEAK_SHARE * (level.value or 0.0), SIGMA_FLOOR)
    leak_note = (
        f"scene texture left by the measured shift must stay under {MAX_LEAK_SHARE:.0%} "
        "of the reading; a shift that could not be measured counts as unknown"
    )
    if predicted is None:
        checks += (
            Check("texture_cancels", False, "the shift could not be measured; " + leak_note),
        )
    else:
        checks += (Check("texture_cancels", predicted[1] <= allowed, leak_note, predicted[1]),)
    details = dict(level.details)
    details["remainder"] = "difference" if use_difference else "y minus gain times x"
    details["gain_used"] = factor
    for label, image in (("test", pair.test), ("reference", pair.reference)):
        details[f"{label}_rounding_floor"] = (
            None if image.step is None else image.step / image.white / math.sqrt(12)
        )
    return replace(
        level,
        name="added_noise",
        unit="fraction of full scale",
        checks=checks,
        details=details,
        blind_spots=NOISE_BLIND_SPOTS,
    )


def compare(test: WorkingImage, reference: WorkingImage) -> list[Result]:
    """All step 2a readings of `test` against `reference`.

    Raises ValueError when the pictures differ in size or in transfer.
    """
    pair = pair_images(test, reference)
    mean, rms = difference_readings(pair)
    alignment = align(pair)
    shift_x, shift_y = shift_readings(alignment)
    gain, offset = gain_offset(pair, alignment)
    return [mean, rms, shift_x, shift_y, gain, offset, added_noise(pair, gain, alignment)]


def comparison_block(reference: WorkingImage, results: list[Result]) -> dict[str, Any]:
    """The `comparison` entry of the report: the reference's description and the readings."""
    return {
        "reference": {
            "source": reference.source,
            "width": reference.width,
            "height": reference.height,
            "channels": reference.channels,
            "bit_depth": reference.bit_depth,
            "white": reference.white,
            "transfer": reference.transfer,
            "transfer_assumed": reference.transfer_assumed,
            "notes": list(reference.notes),
        },
        "results": [r.to_dict() for r in results],
    }
