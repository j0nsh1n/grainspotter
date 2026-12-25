"""Detail kept per scale, and the energy that is not in the reference (build step 2b).

The input is the aligned cross-spectrum of 2a: Z, the test picture's spectrum with the
shift taken out of the phase, and X, the reference's spectrum seen through the window
moved by the fraction of a pixel. In a ring of frequency f the test picture is modelled
as Z = T X + N, with one real transfer T for the ring and N what is not in the reference.

    T = Re sum(Z conj X) / sum |X|^2
    U = 2 sum |Z - T X|^2 / (E (2 m - b))

m is the number of independent bins of the ring, E the energy of the window over the
pixels that carry noise, and b the window's bandwidth. A bin of white noise of sd s has
E|N|^2 = s^2 E, so U is s^2 in every ring. The fit of T takes out the part of the noise
that lies along X, which is b of the 2 m real degrees of freedom under the window (3.78
for a full Hann window), not one.

The functions here take arrays only; compare.py builds the arrays from the pictures
and turns the rows into readings.
"""

import math
from dataclasses import dataclass

import numpy as np

# Rings of equal width in f, in cycles per pixel, from 0 to the corner of the spectrum.
RING_WIDTH = 0.025
# A ring with fewer independent bins than this is not read at all.
MIN_RING_BINS = 8
# T over the gain is read in a ring when its stated scatter is at most this. A ring of weak
# reference power still gives T well when it holds many bins, and a fixed power ratio
# dropped such rings (2x bicubic with 10 levels of noise lost the rings beyond 0.137).
MAX_TRANSFER_SPREAD = 0.1
# A ring joins the plateau of U when it lies within this many combined scatters of it.
PLATEAU_SCATTERS = 4.0
# A ring takes part in the plateau when its variance rests on at least this many independent
# degrees of freedom, the real ones divided by the window's bandwidth. With fewer, a
# chi-square tail is heavy and a ring strays by chance.
MIN_PLATEAU_DOF = 40.0
# A curve that stays at or above one half says that no scale lost more than half only when it
# was read up to about here, the finest detail a picture holds (0.5 is the Nyquist frequency).
FINEST_READ = 0.45
# Variances below this, an sd of one millionth of full scale, are rounding of the arithmetic.
VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class Ring:
    """One ring of the half plane. `transfer` is None where the reference has too little power.

    `index` counts the rings from the lowest, so a ring left out for too few bins shows
    as a gap. `power` is the reference's mean power per bin, in the units of U times E.
    """

    index: int
    f: float
    bins: int
    transfer: float | None
    transfer_spread: float | None
    variance: float
    dof: float
    power: float


def independent_bins(fx: np.ndarray, fy: np.ndarray, columns: int) -> np.ndarray:
    """Bins of an rfft2 that are not the conjugate of another bin: the upper half plane.

    The column fx = 0 keeps fy > 0, and for an even width the column at the Nyquist
    frequency keeps fy > 0 too, since there fy and -fy are conjugates of each other.
    """
    keep = (fx > 0) | ((fx == 0) & (fy > 0))
    if columns % 2 == 0:
        keep &= ~((fx == 0.5) & (fy <= 0))
    return keep


def ring_table(
    z: np.ndarray,
    x: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    columns: int,
    energy: float,
    bandwidth: float,
    gain: float = 1.0,
) -> list[Ring]:
    """The rings that hold at least MIN_RING_BINS independent bins, lowest f first.

    `energy` and `bandwidth` are those of the pixels that carry noise (E and N sum(w^4) / E^2
    over them), since a pixel at a limit carries none. `gain` scales the limit on the
    scatter of T, which is stated over the gain.
    """
    count = int(math.ceil(math.hypot(0.5, 0.5) / RING_WIDTH))
    radius = np.hypot(fx, fy)
    keep = independent_bins(fx, fy, columns)
    # Ring k holds radius in (k W, (k + 1) W]; the last edge lies beyond the corner.
    which = np.ceil(radius[keep] / RING_WIDTH).astype(np.intp) - 1
    inside = (which >= 0) & (which < count)
    which = which[inside]
    r = radius[keep][inside]
    zk = z[keep][inside]
    xk = x[keep][inside]
    power = xk.real**2 + xk.imag**2
    bins = np.bincount(which, minlength=count)
    total = np.bincount(which, weights=power, minlength=count)
    cross = np.bincount(which, weights=(zk * np.conj(xk)).real, minlength=count)
    with np.errstate(divide="ignore", invalid="ignore"):
        transfer = np.where(total > 0, cross / total, 0.0)
    left = zk - transfer[which] * xk
    residual = np.bincount(which, weights=left.real**2 + left.imag**2, minlength=count)
    weighted = np.bincount(which, weights=power * r, minlength=count)
    plain = np.bincount(which, weights=r, minlength=count)
    rings = []
    for k in range(count):
        m = int(bins[k])
        if m < MIN_RING_BINS:
            continue
        # T is the power weighted mean of the transfer over the ring, so it belongs at the
        # power weighted mean radius, which lies below the plain mean where the detail falls.
        centre = float(weighted[k] / total[k]) if total[k] > 0 else float(plain[k] / m)
        # The fit of T takes out what the noise leaves in the one direction of X, which is
        # `bandwidth` real degrees of freedom under the window, not one.
        dof = 2 * m - bandwidth
        if dof < 2:
            continue
        variance = 2 * float(residual[k]) / (energy * dof)
        spread = (
            math.sqrt(bandwidth * variance * energy / (2 * float(total[k])))
            if total[k] > 0
            else None
        )
        readable = spread is not None and spread <= MAX_TRANSFER_SPREAD * abs(gain)
        spread = spread if readable else None
        rings.append(
            Ring(
                k,
                centre,
                m,
                float(transfer[k]) if readable else None,
                spread,
                variance,
                dof,
                float(total[k]) / m,
            )
        )
    return rings


def variance_scatter(variance: float, dof: float, bandwidth: float) -> float:
    """Standard deviation of a variance read from `dof` real degrees of freedom.

    The bins of a windowed picture are correlated; bandwidth = N sum(w^4) / E^2 counts
    how many of them make one independent bin, as for the shift and the gain.
    """
    return variance * math.sqrt(2 * bandwidth / dof)


def plateau_rings(rings: list[Ring], bandwidth: float) -> list[Ring]:
    """The rings that rest on enough independent degrees of freedom to be tested."""
    return [r for r in rings if r.dof / bandwidth >= MIN_PLATEAU_DOF]


def noise_plateau(rings: list[Ring], bandwidth: float) -> tuple[float, float, list[Ring]] | None:
    """The variance U that the highest rings agree on, its scatter, and the rings that agree.

    Looks at the rings that rest on enough degrees of freedom (plateau_rings). Starts at
    the highest and takes the next lower one while it lies within PLATEAU_SCATTERS combined
    scatters of the pooled value, on either side. White noise gives every ring the same U.
    Detail of the reference that is aliased, or noise that was smoothed, gives lower rings
    another value, and the plateau stops there. None when no ring qualifies.
    """
    tested = plateau_rings(rings, bandwidth)
    if not tested:
        return None
    chosen = [tested[-1]]
    pooled = tested[-1].variance
    dof = tested[-1].dof
    for ring in reversed(tested[:-1]):
        own = variance_scatter(ring.variance, ring.dof, bandwidth)
        shared = variance_scatter(pooled, dof, bandwidth)
        gap = abs(ring.variance - pooled)
        if gap > PLATEAU_SCATTERS * math.hypot(own, shared) + VARIANCE_FLOOR:
            break
        pooled = (pooled * dof + ring.variance * ring.dof) / (dof + ring.dof)
        dof += ring.dof
        chosen.append(ring)
    return pooled, variance_scatter(pooled, dof, bandwidth), chosen[::-1]


def _crossing(f: tuple[float, float], t: tuple[float, float]) -> float:
    """Where the straight line through the points (f, t) crosses 0.5."""
    return f[0] + (t[0] - 0.5) / (t[0] - t[1]) * (f[1] - f[0])


def half_point(
    rows: list[tuple[int, float, float | None, float | None]], scale_error: float = 0.0
) -> tuple[float | None, float | None, str | None]:
    """Where T falls through one half: (f, scatter, None), or (None, None, the reason).

    Each row is (ring index, f, T over the gain, its scatter), the last two None where the
    ring cannot be read. The point is read on the straight line between the first ring that
    is below one half and the ring right before it. A parabola through a third ring was
    tried: on a Gaussian blur it read no closer to the true point than the line does.

    The scatters of the two rings are independent. `scale_error` is the relative error of
    the gain, which moves every T over the gain by the same factor, so it enters apart.
    """
    previous: tuple[int, float, float, float] | None = None
    for index, f, value, spread in rows:
        if value is None or spread is None:
            continue
        if value >= 0.5:
            previous = (index, f, value, spread)
            continue
        if previous is None:
            return None, None, "the curve is already below one half in its first readable ring"
        if previous[0] != index - 1:
            gap = f"{previous[1]:.3f} and {f:.3f}"
            return None, None, f"the curve cannot be read between {gap} cycles per pixel"
        fs, ts, ss = (previous[1], f), (previous[2], value), (previous[3], spread)
        point = _crossing(fs, ts)
        total = 0.0
        for j in range(2):
            bumped = (ts[0] + 1e-6 * (j == 0), ts[1] + 1e-6 * (j == 1))
            total += ((_crossing(fs, bumped) - point) / 1e-6 * ss[j]) ** 2
        scaled = _crossing(fs, (ts[0] * (1 + scale_error), ts[1] * (1 + scale_error)))
        return point, math.hypot(math.sqrt(total), scaled - point), None
    if previous is None:
        return None, None, "no ring could be read"
    top = f"{previous[1]:.3f}"
    if previous[1] < FINEST_READ:
        reason = f"at least half is kept up to {top} cycles per pixel; "
        unknown = "finer detail could not be read, so what happened to it is not known"
        return None, None, reason + unknown
    reason = f"the curve stays at or above one half up to {top} cycles per pixel, "
    return None, None, reason + "the highest ring that could be read"
