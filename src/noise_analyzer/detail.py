"""Detail kept per scale, and the energy that is not in the reference (build step 2b).

The input is the aligned cross-spectrum of 2a: Z, the test picture's spectrum with the
shift taken out of the phase, and X, the reference's spectrum seen through the window
moved by the fraction of a pixel. In a ring of frequency f the test picture is modelled
as Z = T X + N, with one real transfer T for the ring and N what is not in the reference.

    T = Re sum(Z conj X) / sum |X|^2
    U = 2 sum |Z - T X|^2 / (E (2 m - 1))

m is the number of independent bins of the ring and E the window's energy. A bin of
white noise of sd s has E|N|^2 = s^2 E, so U is s^2 in every ring. One real degree
of freedom of the 2 m is spent on T.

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
# T is read in a ring where the reference's mean power per bin is at least this many
# times U E: its scatter is then at most sqrt(bandwidth / (2 m SNR)).
RING_POWER_SNR = 4.0
# A ring joins the plateau of U when it lies within this many combined scatters of it.
PLATEAU_SCATTERS = 4.0
# A ring takes part in the plateau when its variance rests on at least this many independent
# degrees of freedom, the real ones divided by the window's bandwidth. With fewer, a
# chi-square tail is heavy and a ring strays by chance.
MIN_PLATEAU_DOF = 40.0
# Variances below this, an sd of one millionth of full scale, are rounding of the arithmetic.
VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class Ring:
    """One ring of the half plane. `transfer` is None where the reference has too little power.

    `index` counts the rings from the lowest, so a ring left out for too few bins shows
    as a gap.
    """

    index: int
    f: float
    bins: int
    transfer: float | None
    transfer_spread: float | None
    variance: float
    dof: int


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
) -> list[Ring]:
    """The rings that hold at least MIN_RING_BINS independent bins, lowest f first."""
    count = int(math.ceil(math.hypot(0.5, 0.5) / RING_WIDTH))
    radius = np.hypot(fx, fy)
    keep = independent_bins(fx, fy, columns)
    # Ring k holds radius in (k W, (k + 1) W]; the corners beyond the last edge are left out.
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
        dof = 2 * m - 1
        variance = 2 * float(residual[k]) / (energy * dof)
        mean_power = float(total[k]) / m
        readable = total[k] > 0 and mean_power >= RING_POWER_SNR * variance * energy
        spread = (
            math.sqrt(bandwidth * variance * energy / (2 * float(total[k]))) if readable else None
        )
        rings.append(
            Ring(k, centre, m, float(transfer[k]) if readable else None, spread, variance, dof)
        )
    return rings


def variance_scatter(variance: float, dof: int, bandwidth: float) -> float:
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


def _crossing(f: list[float], t: list[float], low: int, high: int) -> float:
    """Where the curve through the points (f, t) crosses 0.5 between points `low` and `high`.

    A parabola through three consecutive points when they are given, else a straight line
    between the two. The curve of a blur bends, and a straight line between rings lies
    above a convex curve and reads the crossing too high.
    """
    if len(f) == 3:
        a, b, c = np.polyfit(f, t, 2)
        roots = [r.real for r in np.roots([a, b, c - 0.5]) if abs(r.imag) < 1e-12]
        inside = [r for r in roots if f[low] - 1e-12 <= r <= f[high] + 1e-12]
        if inside:
            return float(inside[0])
    step, drop = f[high] - f[low], t[low] - t[high]
    return f[low] + (t[low] - 0.5) / drop * step


def half_point(
    rows: list[tuple[int, float, float | None, float | None]], scale_error: float = 0.0
) -> tuple[float | None, float | None, str | None]:
    """Where T falls through one half: (f, scatter, None), or (None, None, the reason).

    Each row is (ring index, f, T over the gain, its scatter), the last two None where the
    ring cannot be read. The point is read from the first ring that is below one half and
    the ring right before it, on a parabola through them and the ring before that (or the
    one after, when that is not there), and on a straight line when neither is.

    The scatters of the rings are independent. `scale_error` is the relative error of the
    gain, which moves every T over the gain by the same factor, so it enters apart.
    """
    readable = {i: (f, v, s) for i, f, v, s in rows if v is not None and s is not None}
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
        chain = [index - 2, index - 1, index]
        if chain[0] not in readable:
            chain = [index - 1, index, index + 1]
        if not all(k in readable for k in chain):
            chain = [index - 1, index]
        fs = [readable[k][0] for k in chain]
        ts = [readable[k][1] for k in chain]
        ss = [readable[k][2] for k in chain]
        low, high = chain.index(index - 1), chain.index(index)
        point = _crossing(fs, ts, low, high)
        total = 0.0
        for j in range(len(chain)):
            bumped = list(ts)
            bumped[j] += 1e-6
            total += ((_crossing(fs, bumped, low, high) - point) / 1e-6 * ss[j]) ** 2
        scaled = _crossing(fs, [v * (1 + scale_error) for v in ts], low, high)
        return point, math.hypot(math.sqrt(total), scaled - point), None
    if previous is None:
        return None, None, "no ring could be read"
    top = f"{previous[1]:.3f}"
    reason = f"the curve stays at or above one half up to {top} cycles per pixel, "
    return None, None, reason + "the highest ring that could be read"
