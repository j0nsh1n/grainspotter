"""The local noise map of one picture: the noise level in every window, without a reference.

The math is in section 8 of docs/math-walkthrough.html. The functions take arrays, no files.

A window is 32 x 32 pixels, 16 x 16 blocks of 2 x 2, so n = 256 blocks, with its edges on even
pixels so that no block is cut. In each window the median rule of `noise_level` is applied to
the |HH| of the blocks that touch no pinned, piled-up or invalid pixel, with the same grid
correction for stored steps. One reading scatters by SCATTER / sqrt(n), relative, n being the
blocks used. A window with under half its blocks usable is not read.

A window on scene detail reads high. Noise alone puts the same energy into the three detail
filters of a block, LH = (a + b - c - d) / 2, HL = (a - b + c - d) / 2 and
HH = (a - b - c + d) / 2: for white noise of standard deviation s the four Haar coefficients are an
orthonormal turn of four independent N(0, s^2) values, so LH, HL and HH are independent N(0, s^2).
An edge or a texture puts more into LH and HL (horizontal and vertical detail) than into HH
(diagonal), which is where the noise reading comes from. So a window is marked "scene" when

    D = (mean |LH| + mean |HL|) / 2 / (sqrt(2 / pi) sigma_W)

stands above 1, the value for white noise, by more than chance. The mean of |N(0, s^2)| is
s sqrt(2 / pi) and its variance s^2 (1 - 2 / pi), so the mean of 2n such values over
s sqrt(2 / pi) has relative variance (pi / 2 - 1) / (2n). The denominator sigma_W is made from HH
alone, which is independent of LH and HL, with relative variance SCATTER^2 / n. The two add:
(pi / 2 - 1) / 2 + SCATTER^2 = 0.2854 + 1.3605 = 1.6459, a scatter of 1.283 / sqrt(n) for D.
A window is marked when D exceeds 1 + 4 x 1.283 / sqrt(n): four scatters. If D were normal
chance alone would reach that for 1 window in 30,000. D is a ratio with a skewed denominator
(skew 0.33), so chance reaches it more often, measured on 400,000 windows of white noise: about
1 in 2,300 at n = 256 (a full window), 1 in 500 at n = 64 and 1 in 100 at n = 16 (a picture of
8 x 8 pixels).
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from noise_analyzer.image import LUMA_WEIGHTS, WorkingImage
from noise_analyzer.measure import MAD_K, SCATTER, _block_any, _on_grid, median_abs
from noise_analyzer.result import Check, Result

# A window is this many blocks (of 2 x 2 pixels) on a side: 32 pixels.
WINDOW_BLOCKS = 16
# A window with fewer than this share of its blocks usable is not read.
MIN_USABLE_SHARE = 0.5
# The relative scatter of D for white noise is D_SCATTER / sqrt(n): see the module text.
D_SCATTER = math.sqrt((math.pi / 2 - 1) / 2 + SCATTER**2)
# A window is marked as scene when D is this many scatters above 1.
SCENE_SCATTERS = 4.0
# Windows kept below which the variance of the readings is too uncertain to say how much the
# noise itself differs: the variance ratio scatters by sqrt(2 / (m - 1)), 20% for m = 50, so an
# unevenness of 0.1 (variance 0.01 against 0.005 from the readings' own scatter) is seen
# at three scatters.
MIN_WINDOWS_KEPT = 50
# Share of the windows read that must be kept. Under it the picture is mostly scene detail or
# smoothed noise and the windows left describe a small part of it.
MIN_KEPT_SHARE = 0.10

NOISE_UNEVENNESS_BLIND_SPOTS = (
    "noise that was smoothed raises D in every window, so few windows are kept and the check "
    "on the share kept fails; a smoothing too light to do that passes and lowers every reading "
    "by the same share, which unevenness does not see. Near the limit the choice itself keeps "
    "the windows that read high, as D has the reading in its denominator: at a true D of 1.2, "
    "1.3 and 1.45 the level of the windows kept reads about 1.5, 4.5 and 11% above that of the "
    "noise, and an unevenness of up to 0.04, 0.05 and 0.06 is hidden, as the readings kept "
    "scatter less than chance",
    "a region smoothed on its own, a denoised patch or a blurred area, is marked like scene "
    "detail and left out, so the windows kept can be the same in noise while a part of the "
    "picture has none of it: the line says the same in every window kept, not in every window",
    "JPEG at quality 90 to 95 quantises HH, so the readings of even noise of 3 to 5 levels "
    "scatter by about 1.6 / sqrt(n) (2.4 at quality 90) and not 1.17 / sqrt(n): the chance term "
    "is too small and even noise reads an unevenness of 0.06 to 0.07 +- 0.004; at quality 85 "
    "nearly every window is marked",
    "a flat window, such as the bar of a letterbox that JPEG has left exactly flat, reads a "
    "noise of 0 and is kept, as nothing in it is marked: it counts as a window with no noise "
    "and raises the unevenness",
    "fine diagonal texture puts as much into HH as into LH and HL, is not marked and reads as "
    "noise",
    "a region smaller than a window cannot be told from chance, and a window half in one "
    "region and half in another reads between the two",
    "a window on a smooth gradient or a soft edge is not marked when its detail sits in the "
    "diagonal as much as in the horizontal and vertical, and a mark means only that detail "
    "stands out, not that the window has noise",
    "noise whose strength varies with brightness shows as unevenness wherever the brightness "
    "differs between windows, which is the noise of the picture and not a defect of it",
)


def windows(blocks: int) -> np.ndarray:
    """Edges, in blocks, of windows of 16 to 31 blocks that cover 0..blocks; one when fewer."""
    count = max(1, blocks // WINDOW_BLOCKS)
    return np.rint(np.linspace(0, blocks, count + 1)).astype(np.int64)


def haar_details(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LH, HL and HH of one Haar level on non-overlapping 2 x 2 blocks, an odd edge left out."""
    h2, w2 = img.shape[0] // 2, img.shape[1] // 2
    x = img[: 2 * h2, : 2 * w2].astype(np.float64)
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2


@dataclass(frozen=True)
class LocalNoise:
    """The reading of every window.

    The grids are (window rows, window columns); `rows` and `columns` are the window edges in
    pixels. `sigma` is the median-rule reading, NaN in a window that was not read. `scene` is D,
    NaN where not read. `used` and `blocks` count the usable and all blocks of a window.
    """

    rows: np.ndarray
    columns: np.ndarray
    sigma: np.ndarray
    scene: np.ndarray
    marked: np.ndarray
    used: np.ndarray
    blocks: np.ndarray
    step: float | None

    @property
    def read(self) -> np.ndarray:
        return np.isfinite(self.sigma)

    @property
    def kept(self) -> np.ndarray:
        return self.read & ~self.marked

    @property
    def windows(self) -> int:
        return int(self.sigma.size)


def read_windows(luma: np.ndarray, bad: np.ndarray, step: float | None = None) -> LocalNoise | None:
    """The noise reading and the scene mark of every window of `luma`.

    `bad` marks pixels that must not be used (pinned, piled up, invalid); a block that touches
    one is left out. `step` is the spacing of the stored values, or None, as in `noise_level`:
    when it is given and the finest band sits on its half-step grid, the median is the
    grid-aware one. None is returned when the picture is not even one block.
    """
    lh, hl, hh = haar_details(luma)
    if hh.size == 0:
        return None
    usable = ~_block_any(bad)
    abs_hh, abs_lh, abs_hl = np.abs(hh), np.abs(lh), np.abs(hl)
    cell = None
    if step is not None and _on_grid(abs_hh[usable], step / 2):
        cell = step / 2

    block_rows, block_columns = hh.shape
    er, ec = windows(block_rows), windows(block_columns)
    rmax, cmax = int(np.diff(er).max()), int(np.diff(ec).max())
    ir = np.minimum(er[:-1, None] + np.arange(rmax), block_rows - 1)
    ic = np.minimum(ec[:-1, None] + np.arange(cmax), block_columns - 1)
    inside = ((er[:-1, None] + np.arange(rmax)) < er[1:, None])[:, None, :, None] & (
        (ec[:-1, None] + np.arange(cmax)) < ec[1:, None]
    )[None, :, None, :]
    shape = (len(er) - 1, len(ec) - 1)

    def gather(a: np.ndarray) -> np.ndarray:
        return a[ir[:, None, :, None], ic[None, :, None, :]].reshape(shape[0] * shape[1], -1)

    in_window = np.broadcast_to(inside, (*shape, rmax, cmax)).reshape(shape[0] * shape[1], -1)
    use = gather(usable) & in_window
    total = in_window.sum(1)
    used = use.sum(1)
    read = used >= MIN_USABLE_SHARE * total
    sorted_hh = np.sort(np.where(use, gather(abs_hh), np.inf), axis=1)
    every = np.arange(sorted_hh.shape[0])
    middle = (sorted_hh[every, np.maximum(used - 1, 0) // 2] + sorted_hh[every, used // 2]) / 2
    if cell is not None:
        for w in np.flatnonzero(read):
            middle[w] = median_abs(sorted_hh[w, : used[w]], cell)
    sigma = np.where(read, middle / MAD_K, np.nan)
    horizontal = np.where(use, gather(abs_lh), 0.0).sum(1) / np.maximum(used, 1)
    vertical = np.where(use, gather(abs_hl), 0.0).sum(1) / np.maximum(used, 1)
    detail = (horizontal + vertical) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        scene = np.where(sigma > 0, detail / (math.sqrt(2 / math.pi) * sigma), np.nan)
    # No noise at all with some horizontal or vertical detail is scene by any measure.
    scene = np.where(read & (sigma == 0) & (detail > 0), np.inf, scene)
    limit = 1 + SCENE_SCATTERS * D_SCATTER / np.sqrt(np.maximum(used, 1))
    marked = read & (scene > limit)
    return LocalNoise(
        rows=2 * er,
        columns=2 * ec,
        sigma=sigma.reshape(shape),
        scene=scene.reshape(shape),
        marked=marked.reshape(shape),
        used=used.reshape(shape),
        blocks=total.reshape(shape),
        step=cell,
    )


def analyze_local(image: WorkingImage) -> LocalNoise | None:
    """The local noise map of a working image, with the rules `noise_level` uses for its pixels."""
    bad = image.at_low | image.at_high | image.piled | image.invalid
    return read_windows(image.luma, bad, image.step)


def _variance_of_ratio(s: np.ndarray, n: np.ndarray) -> float:
    """The variance, from chance alone, of V = var(s) / mean(s)^2 over the windows kept.

    The windows are taken as they are, their true levels fixed; what varies is each reading
    s_w = level_w + e_w, with e_w of standard deviation r_w = SCATTER s_w / sqrt(n_w). With
    z_w = s_w - mean(s), the sample variance S2 = sum (z_w + e_w)^2 / m has variance
    sum (4 z_w^2 r_w^2 + 2 r_w^4) / m^2 and the mean M = mean(s) has variance sum r_w^2 / m^2,
    and they covary by 2 sum z_w r_w^2 / m^2. The delta rule on V = S2 / M^2 adds
    Var(S2) / M^4 + 4 V^2 Var(M) / M^2 - 4 V Cov(S2, M) / M^3. The z_w^2 are the observed ones
    less r_w^2, which is what chance puts into them, and not below 0, so that windows of one
    level give the exact 2 sum r_w^4 / (m^2 M^4).
    """
    m = s.size
    mean = float(s.mean())
    z = s - mean
    r2 = (SCATTER * s) ** 2 / n
    true_z2 = np.maximum(z**2 - r2, 0.0)
    ratio = float(np.var(s)) / mean**2
    var_s2 = float(np.sum(4 * true_z2 * r2 + 2 * r2**2)) / m**2
    var_mean = float(np.sum(r2)) / m**2
    cov = 2 * float(np.sum(z * r2)) / m**2
    var = var_s2 / mean**4 + 4 * ratio**2 * var_mean / mean**2 - 4 * ratio * cov / mean**3
    return max(var, 0.0)


def noise_unevenness(local: LocalNoise | None, image: WorkingImage) -> Result:
    """How much the noise itself differs over the windows kept, as a relative spread.

    With s_w the readings of the windows kept, the variance of s over mean(s)^2 is the real
    unevenness squared plus that of the readings, SCATTER^2 / n_w for a window of n_w blocks:
    unevenness = sqrt(max(0, var(s) / mean(s)^2 - mean(SCATTER^2 / n_w))). Its scatter is that of
    the ratio from chance alone with the windows' own levels fixed (`_variance_of_ratio`),
    divided by twice the unevenness by the delta rule; where the unevenness is within one
    scatter of the ratio of 0 it is divided by twice the root of that scatter instead, half
    its root (the standard deviation of the root of the positive part of a normal value with
    that scatter is 0.56 times its root).
    """
    unit = "fraction"
    if local is None:
        return Result(
            "noise_unevenness", None, unit, None,
            (Check("has_2x2_block", False, "the picture holds no 2 x 2 block"),),
            {"reason": "no 2 x 2 block"}, NOISE_UNEVENNESS_BLIND_SPOTS,
        )  # fmt: skip
    kept, read = local.kept, local.read
    n_read, n_marked = int(read.sum()), int((local.marked & read).sum())
    n_kept = int(kept.sum())
    n_unusable = local.windows - n_read
    share = n_kept / n_read if n_read else 0.0
    s = local.sigma[kept]
    n_w = local.used[kept].astype(np.float64)
    details: dict[str, float | int | str | None] = {
        "windows": local.windows,
        "windows_read": n_read,
        "windows_marked": n_marked,
        "windows_unusable": n_unusable,
        "windows_kept": n_kept,
        "kept_share": share,
        "window_pixels": 2 * WINDOW_BLOCKS,
        "scene_rule": (
            "a window is marked as scene detail or smoothed noise when "
            "D = (mean|LH| + mean|HL|) / 2 / (sqrt(2/pi) sigma_W) "
            f"exceeds 1 + {SCENE_SCATTERS:g} x {D_SCATTER:.3f} / sqrt(n)"
        ),
    }
    checks = [
        Check(
            "enough_windows_kept",
            n_kept >= MIN_WINDOWS_KEPT,
            f"{n_kept} windows kept; {MIN_WINDOWS_KEPT} wanted, because with fewer the ratio of "
            "variance to squared mean scatters by more than 20%",
            n_kept,
        ),
        Check(
            "share_kept",
            share >= MIN_KEPT_SHARE,
            f"{n_kept} of {n_read} windows read are kept, the rest are marked as scene detail or "
            f"smoothed noise ({MIN_KEPT_SHARE:.0%} wanted); smoothed noise marks nearly every "
            "window",
            share,
        ),
    ]
    if n_kept < 2 or float(s.mean()) <= 0:
        details["reason"] = (
            "the windows kept hold no noise" if n_kept >= 2 else "fewer than 2 windows kept"
        )
        return Result(
            "noise_unevenness", None, unit, None, tuple(checks), details,
            NOISE_UNEVENNESS_BLIND_SPOTS,
        )  # fmt: skip
    mean = float(s.mean())
    ratio = float(s.var(ddof=1)) / mean**2
    chance = float(np.mean(SCATTER**2 / n_w))
    excess = ratio - chance
    value = math.sqrt(max(0.0, excess))
    sd_ratio = math.sqrt(_variance_of_ratio(s, n_w))
    spread = sd_ratio / (2 * math.sqrt(max(excess, sd_ratio))) if sd_ratio > 0 else 0.0
    low, high = (float(v) for v in np.percentile(s, [10, 90]))
    factor = None if (image.white_assumed and image.above_white) else 255 / image.white
    details.update(
        {
            "level_mean": mean,
            "level_p10": low,
            "level_p90": high,
            "level_p10_in_8bit_levels": None if factor is None else low * factor,
            "level_p90_in_8bit_levels": None if factor is None else high * factor,
            "variance_ratio": ratio,
            "variance_ratio_from_chance": chance,
            "variance_ratio_scatter": sd_ratio,
        }
    )
    if image.step is not None:
        # As in noise_level: brightness mixes three channels by weight, which shrinks independent
        # channel noise, unless the brightness sits on the half-step grid.
        mixes = image.channels >= 3 and local.step is None
        one = image.step * (math.sqrt(sum(w * w for w in LUMA_WEIGHTS)) if mixes else 1.0)
        checks.append(
            Check(
                "above_one_stored_step",
                float(np.median(s)) >= one,
                "a window reading under one step of the stored values is not accurate",
                float(np.median(s)) / one,
            )
        )
    return Result(
        "noise_unevenness",
        value,
        unit,
        spread,
        tuple(checks),
        details,
        NOISE_UNEVENNESS_BLIND_SPOTS,
    )


def local_noise_block(local: LocalNoise, image: WorkingImage) -> dict[str, Any]:
    """The `local_noise_map` entry of the report."""
    factor = None if (image.white_assumed and image.above_white) else 255 / image.white
    grid = [
        [None if not math.isfinite(v) else float(v) for v in row] for row in local.sigma.tolist()
    ]
    detail = [
        [None if not math.isfinite(v) else float(v) for v in row] for row in local.scene.tolist()
    ]
    return {
        "window_pixels": 2 * WINDOW_BLOCKS,
        "unit": "file units",
        "in_8bit_factor": factor,
        "window_rows": [int(v) for v in local.rows],
        "window_columns": [int(v) for v in local.columns],
        "sigma": grid,
        "scene_detail": detail,
        "marked": [[bool(v) for v in row] for row in local.marked.tolist()],
        "blocks_used": local.used.tolist(),
        "marked_windows": [
            {
                "x": int(local.columns[j]),
                "y": int(local.rows[i]),
                "width": int(local.columns[j + 1] - local.columns[j]),
                "height": int(local.rows[i + 1] - local.rows[i]),
            }
            for i, j in zip(*np.nonzero(local.marked), strict=True)
        ],
        "note": "sigma is null where under half the blocks of a window were usable; a marked "
        "window (scene detail or smoothed noise) had more horizontal and vertical detail than "
        "white noise gives, so its sigma is mostly picture or not that of the noise",
    }
