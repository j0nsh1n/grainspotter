"""Draws the difference map as one picture: the test picture and the three grids beside it.

Four panels of the test picture's size stand side by side, each under a title and the range of
its scale. The colours are a blue to orange diverging scale (which people with the usual kinds
of colour blindness can tell apart) around 0 for the brightness part d and around 1 for the
slope over the gain t / g, and one hue, purple, for the unrelated part u. A tile whose slope
could not be read is hatched; a tile with no value, and the margin the comparison does not
cover, is plain grey.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from noise_analyzer.diffmap import DifferenceMap

# Blue, white and orange: the ends and the centre of the diverging scale.
LOW = np.array([33, 102, 172], dtype=np.float64)
CENTRE = np.array([247, 247, 247], dtype=np.float64)
HIGH = np.array([230, 97, 1], dtype=np.float64)
# The one hue scale, from nearly white to a dark purple.
LIGHT = np.array([242, 240, 247], dtype=np.float64)
DARK = np.array([84, 39, 143], dtype=np.float64)
NO_VALUE = np.array([170, 170, 170], dtype=np.uint8)
HATCH_GROUND = np.array([232, 232, 232], dtype=np.uint8)
HATCH_LINE = np.array([110, 110, 110], dtype=np.uint8)
# A diagonal line every this many pixels, this thick.
HATCH_PERIOD, HATCH_WIDTH = 8, 2
# Least half-widths of the scales, so that a map with almost nothing in it does not look loud.
MIN_BRIGHTNESS_LEVELS, MIN_SLOPE, MIN_UNRELATED_LEVELS = 0.5, 0.1, 0.5


def _diverging(position: np.ndarray) -> np.ndarray:
    """Colours for positions in [-1, 1]: blue at -1, white at 0, orange at 1."""
    p = np.clip(position, -1, 1)[..., None]
    return np.where(p < 0, CENTRE + (LOW - CENTRE) * -p, CENTRE + (HIGH - CENTRE) * p)


def _sequential(position: np.ndarray) -> np.ndarray:
    p = np.clip(position, 0, 1)[..., None]
    return LIGHT + (DARK - LIGHT) * p


def _expand(grid_colours: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    row_of = np.repeat(np.arange(len(rows) - 1), np.diff(rows))
    column_of = np.repeat(np.arange(len(columns) - 1), np.diff(columns))
    return grid_colours[row_of][:, column_of]


def _panel(
    shape: tuple[int, int],
    found: DifferenceMap,
    colours: np.ndarray,
    hatched: np.ndarray,
    empty: np.ndarray,
) -> np.ndarray:
    """A panel of `shape`: tile colours in the area the map covers, grey around it."""
    s = found.split
    panel = np.broadcast_to(NO_VALUE, (*shape, 3)).copy()
    grid = np.rint(colours).astype(np.uint8)
    grid[empty] = NO_VALUE
    area = _expand(grid, s.rows, s.columns)
    hatch = _expand(hatched & ~empty, s.rows, s.columns)
    yy, xx = np.mgrid[: area.shape[0], : area.shape[1]]
    line = (yy + xx + found.row0 + found.column0) % HATCH_PERIOD < HATCH_WIDTH
    area[hatch & ~line] = HATCH_GROUND
    area[hatch & line] = HATCH_LINE
    panel[
        found.row0 : found.row0 + area.shape[0], found.column0 : found.column0 + area.shape[1]
    ] = area
    return panel


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _number(value: float, factor: float | None, digits: int = 3) -> str:
    return f"{value * (factor or 1):.{digits}g}"


def render_map(
    test_grey: np.ndarray, found: DifferenceMap, factor: float | None, name: str = ""
) -> Image.Image:
    """The picture: `test_grey` (uint8, H x W) and the three grids, each H x W, in a row.

    `factor` turns the grids' units (fractions of full scale) into 8-bit levels, 255, or is
    None when levels mean nothing, which leaves them as fractions of full scale.
    """
    s = found.split
    height, width = test_grey.shape
    level = factor is not None
    unit = "levels" if level else "of full scale"
    scale = factor or 1.0

    d = s.brightness
    half_d = max(float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0.0, 0.0)
    half_d = max(half_d, MIN_BRIGHTNESS_LEVELS / 255 if level else 1e-3)
    ratio = s.slope_over_gain()
    half_t = max(float(np.nanmax(np.abs(ratio - 1))) if np.isfinite(ratio).any() else 0.0, 0.0)
    half_t = max(half_t, MIN_SLOPE)
    u = s.unrelated
    top_u = max(float(np.nanmax(u)) if np.isfinite(u).any() else 0.0, 0.0)
    top_u = max(top_u, MIN_UNRELATED_LEVELS / 255 if level else 1e-3)

    empty = s.pixels == 0
    never = np.zeros_like(empty)
    panels = [
        (
            f"brightness d, {unit}" if level else "brightness d",
            f"{_number(-half_d, scale)} to {_number(half_d, scale)} {unit}, white is 0",
            _panel(
                (height, width),
                found,
                _diverging(np.nan_to_num(d) / half_d),
                never,
                empty | ~np.isfinite(d),
            ),
            lambda p: _diverging(p),
        ),
        (
            "detail kept, slope over gain t / g",
            f"{1 - half_t:.3g} to {1 + half_t:.3g}, white is 1; hatched: could not be read",
            _panel(
                (height, width),
                found,
                _diverging(np.nan_to_num(ratio - 1) / half_t),
                ~np.isfinite(ratio),
                empty,
            ),
            lambda p: _diverging(p),
        ),
        (
            f"unrelated part u, {unit}" if level else "unrelated part u",
            f"0 to {_number(top_u, scale)} {unit}",
            _panel(
                (height, width),
                found,
                _sequential(np.nan_to_num(u) / top_u),
                never,
                empty | ~np.isfinite(u),
            ),
            lambda p: _sequential((p + 1) / 2),
        ),
    ]
    size = int(min(max(width / 38, 13), 36))
    font = _font(size)
    gap = max(size // 2, 6)
    header = int(size * 3.6)
    bar = max(size // 2, 6)
    total_w = 4 * width + 3 * gap
    canvas = Image.new("RGB", (total_w, header + height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    grey = np.repeat(test_grey[:, :, None], 3, axis=2)
    canvas.paste(Image.fromarray(grey, "RGB"), (0, header))
    draw.text((2, 2), f"test picture{(' ' + name) if name else ''}", fill=(0, 0, 0), font=font)
    draw.text((2, 2 + int(size * 1.2)), "grey, as stored", fill=(60, 60, 60), font=font)
    for k, (title, scale_text, panel, ramp) in enumerate(panels, start=1):
        left = k * (width + gap)
        canvas.paste(Image.fromarray(panel, "RGB"), (left, header))
        draw.text((left + 2, 2), title, fill=(0, 0, 0), font=font)
        draw.text((left + 2, 2 + int(size * 1.2)), scale_text, fill=(60, 60, 60), font=font)
        strip = np.rint(ramp(np.linspace(-1, 1, max(width, 2)))).astype(np.uint8)
        strip = np.repeat(strip[None, :, :], bar, axis=0)
        canvas.paste(Image.fromarray(strip, "RGB"), (left, header - bar - 2))
    return canvas


def grey_picture(luma: np.ndarray, white: float, transfer: str) -> np.ndarray:
    """The test picture as 8-bit grey for the map: stored values for sRGB, encoded for linear."""
    v = np.clip(luma.astype(np.float64) / white, 0.0, 1.0)
    if transfer == "linear":
        v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return np.rint(v * 255).astype(np.uint8)
