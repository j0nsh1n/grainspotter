"""Draws the difference map as one picture: the test picture and the three grids beside it.

Four panels of the test picture's size stand side by side, each under a title and the range of
its scale. The colours are a blue to orange diverging scale (which people with the usual kinds
of colour blindness can tell apart) around 0 for the brightness part d and around 1 for the
finest band's slope over the gain t1 / g ("fine detail kept", where an upscaler or a denoiser
loses detail first), and one hue, purple, for the unrelated part u. The brightness and unrelated
scales end at the 98th percentile of the readable tiles; tiles beyond it take the end colour, and
the largest value is written beside the range. The fine detail scale is the same on every map,
0 (nothing kept) to 2 with white at 1, so two maps can be compared; a value outside it takes the
end colour, and the smallest and largest value read are written beside the range. A tile whose
slope could not be read is hatched; a tile with no value, and the margin the comparison does not
cover, is plain grey. A picture wider than 1600 pixels is drawn smaller, with each tile one flat
colour and sharp edges.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from noise_analyzer.diffmap import DifferenceMap
from noise_analyzer.localmap import LocalNoise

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
# A panel's scale ends at this percentile of the readable tiles, not at the largest value.
SCALE_PERCENTILE = 98
# No panel is wider than this many pixels; a wider picture is drawn smaller.
MAX_PANEL_WIDTH = 1600
# Least half-widths of the scales, so that a map with almost nothing in it does not look loud.
MIN_BRIGHTNESS_LEVELS, MIN_UNRELATED_LEVELS = 0.5, 0.5
# The fine detail scale, fixed: nothing kept, to twice what the gain says, with white at 1.
DETAIL_LOW, DETAIL_HIGH = 0.0, 2.0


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
    edges: tuple[np.ndarray, np.ndarray],
    colours: np.ndarray,
    hatched: np.ndarray,
    empty: np.ndarray,
) -> np.ndarray:
    """A panel of `shape`: tile colours between the tile `edges` (in the panel's pixels), grey
    around them.

    The edges are the tiles' own edges scaled to the panel and rounded, so a tile stays one
    flat colour with a sharp edge however far the picture is scaled down.
    """
    rows, columns = edges
    panel = np.broadcast_to(NO_VALUE, (*shape, 3)).copy()
    grid = np.rint(colours).astype(np.uint8)
    grid[empty] = NO_VALUE
    area = _expand(grid, rows, columns)
    hatch = _expand(hatched & ~empty, rows, columns)
    yy, xx = np.mgrid[: area.shape[0], : area.shape[1]]
    line = (yy + xx + rows[0] + columns[0]) % HATCH_PERIOD < HATCH_WIDTH
    area[hatch & ~line] = HATCH_GROUND
    area[hatch & line] = HATCH_LINE
    panel[rows[0] : rows[0] + area.shape[0], columns[0] : columns[0] + area.shape[1]] = area
    return panel


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _number(value: float, factor: float | None, digits: int = 3) -> str:
    return f"{value * (factor or 1):.{digits}g}"


def _top(values: np.ndarray, floor: float) -> tuple[float, float]:
    """The 98th percentile of |values| over the finite ones (at least `floor`), and the largest.

    The scale of a panel ends at the percentile, so a few tiles with a huge value do not turn
    the rest pale; the tiles beyond it take the end colour.
    """
    seen = np.abs(values[np.isfinite(values)])
    if seen.size == 0:
        return floor, 0.0
    return max(float(np.percentile(seen, SCALE_PERCENTILE)), floor), float(seen.max())


def render_map(
    test_grey: np.ndarray, found: DifferenceMap, factor: float | None, name: str = ""
) -> Image.Image:
    """The picture: `test_grey` (uint8, H x W) and the three grids, each H x W, in a row.

    `factor` turns the grids' units (fractions of full scale) into 8-bit levels, 255, or is
    None when levels mean nothing, which leaves them as fractions of full scale. A picture wider
    than MAX_PANEL_WIDTH is drawn smaller, tile by tile.
    """
    s = found.split
    height, width = test_grey.shape
    level = factor is not None
    unit = "levels" if level else "of full scale"
    scale = factor or 1.0
    shrink = min(1.0, MAX_PANEL_WIDTH / width)
    out_h, out_w = max(round(height * shrink), 1), max(round(width * shrink), 1)
    edges = (
        np.clip(np.rint((found.row0 + s.rows) * shrink), 0, out_h).astype(np.int64),
        np.clip(np.rint((found.column0 + s.columns) * shrink), 0, out_w).astype(np.int64),
    )

    d = s.brightness
    half_d, largest_d = _top(d, MIN_BRIGHTNESS_LEVELS / 255 if level else 1e-3)
    ratio = s.bands_over_gain()[0]
    read = ratio[np.isfinite(ratio)]
    half_t = (DETAIL_HIGH - DETAIL_LOW) / 2
    detail_range = (
        "no tile could be read"
        if read.size == 0
        else f"smallest: {read.min():.3g}, largest: {read.max():.3g}"
    )
    u = s.unrelated
    top_u, largest_u = _top(u, MIN_UNRELATED_LEVELS / 255 if level else 1e-3)
    note = f"{SCALE_PERCENTILE}th percentile of the tiles; "

    empty = s.pixels == 0
    never = np.zeros_like(empty)
    shape = (out_h, out_w)
    panels = [
        (
            f"brightness d, {unit}" if level else "brightness d",
            f"{_number(-half_d, scale)} to {_number(half_d, scale)} {unit}, white is 0",
            note + f"largest: {_number(largest_d, scale)}",
            _panel(
                shape,
                edges,
                _diverging(np.nan_to_num(d) / half_d),
                never,
                empty | ~np.isfinite(d),
            ),
            lambda p: _diverging(p),
        ),
        (
            "fine detail kept, slope over gain t1 / g",
            f"{DETAIL_LOW:g} (nothing kept) to {DETAIL_HIGH:g}, white is 1; hatched: not read",
            f"same scale on every map; {detail_range}",
            _panel(
                shape,
                edges,
                _diverging(np.nan_to_num(ratio - 1) / half_t),
                ~np.isfinite(ratio),
                empty,
            ),
            lambda p: _diverging(p),
        ),
        (
            f"unrelated part u, {unit}" if level else "unrelated part u",
            f"0 to {_number(top_u, scale)} {unit}",
            note + f"largest: {_number(largest_u, scale)}",
            _panel(
                shape,
                edges,
                _sequential(np.nan_to_num(u) / top_u),
                never,
                empty | ~np.isfinite(u),
            ),
            lambda p: _sequential((p + 1) / 2),
        ),
    ]
    return _assemble(test_grey, panels, name, shrink, (out_h, out_w))


def _assemble(
    test_grey: np.ndarray,
    panels: list,
    name: str,
    shrink: float,
    shape: tuple[int, int],
) -> Image.Image:
    """The canvas: the grey test picture and the panels in a row, each under its three lines of
    text and above its colour bar."""
    out_h, out_w = shape
    height, width = test_grey.shape
    size = int(min(max(out_w / 38, 13), 36))
    font = _font(size)
    gap = max(size // 2, 6)
    bar = max(size // 2, 6)
    lines = int(size * 3.6) + 2
    header = lines + bar + 4
    step = int(size * 1.2)
    shown = f"shown at {shrink:.0%} of its width" if shrink < 1 else ""
    first = [f"test picture{(' ' + name) if name else ''}", "grey, as stored", shown]
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    longest = max(
        measure.textlength(text, font=font)
        for text in first + [line for panel in panels for line in panel[:3]]
    )
    # A column is as wide as its longest line of text, so a narrow picture does not make titles
    # run into the next one; the panel and its colour bar keep the picture's width.
    column = max(out_w, int(np.ceil(longest)) + 4)
    total_w = (len(panels) + 1) * column + len(panels) * gap
    canvas = Image.new("RGB", (total_w, header + out_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    grey = Image.fromarray(np.repeat(test_grey[:, :, None], 3, axis=2), "RGB")
    if (out_w, out_h) != (width, height):
        grey = grey.resize((out_w, out_h), Image.Resampling.BOX)
    canvas.paste(grey, (0, header))
    draw.text((2, 2), first[0], fill=(0, 0, 0), font=font)
    draw.text((2, 2 + step), first[1], fill=(60, 60, 60), font=font)
    if shown:
        draw.text((2, 2 + 2 * step), shown, fill=(60, 60, 60), font=font)
    for k, (title, scale_text, percentile_text, panel, ramp) in enumerate(panels, start=1):
        left = k * (column + gap)
        canvas.paste(Image.fromarray(panel, "RGB"), (left, header))
        draw.text((left + 2, 2), title, fill=(0, 0, 0), font=font)
        draw.text((left + 2, 2 + step), scale_text, fill=(60, 60, 60), font=font)
        draw.text((left + 2, 2 + 2 * step), percentile_text, fill=(60, 60, 60), font=font)
        strip = np.rint(ramp(np.linspace(-1, 1, max(out_w, 2)))).astype(np.uint8)
        strip = np.repeat(strip[None, :, :], bar, axis=0)
        canvas.paste(Image.fromarray(strip, "RGB"), (left, header - bar - 2))
    return canvas


def render_noise_map(
    test_grey: np.ndarray, local: LocalNoise, factor: float | None, name: str = ""
) -> Image.Image:
    """The picture of the local noise map: `test_grey` and the noise level of every window.

    The level is in one hue from 0 to its 98th percentile over the windows kept; a window marked
    as scene detail or smoothed noise is hatched, as it holds picture and not only noise; a
    window that could not be read, and the part of the picture outside the windows, is plain
    grey. `factor` turns file units into 8-bit levels, or is None when levels mean nothing.
    """
    height, width = test_grey.shape
    shrink = min(1.0, MAX_PANEL_WIDTH / width)
    out_h, out_w = max(round(height * shrink), 1), max(round(width * shrink), 1)
    edges = (
        np.clip(np.rint(local.rows * shrink), 0, out_h).astype(np.int64),
        np.clip(np.rint(local.columns * shrink), 0, out_w).astype(np.int64),
    )
    level = factor is not None
    scale = factor or 1.0
    kept = local.sigma[local.kept]
    floor = MIN_UNRELATED_LEVELS / scale if level else 1e-6
    top, largest = _top(kept, floor)
    unit = "levels" if level else "file units"
    if kept.size:
        second = f"0 to {_number(top, scale)} {unit}; hatched: scene detail or smoothed noise"
        third = (
            f"{SCALE_PERCENTILE}th percentile of the windows kept; "
            f"largest: {_number(largest, scale)}"
        )
    else:
        second = "no window could be read as noise; hatched: scene detail or smoothed noise"
        third = "there is no scale, as no window was kept"
    shown = [
        (
            f"noise level per window, {unit}",
            second,
            third,
            _panel(
                (out_h, out_w),
                edges,
                _sequential(np.nan_to_num(local.sigma) / top),
                local.marked,
                ~local.read,
            ),
            lambda p: _sequential((p + 1) / 2),
        )
    ]
    return _assemble(test_grey, shown, name, shrink, (out_h, out_w))


def grey_picture(luma: np.ndarray, white: float, transfer: str) -> np.ndarray:
    """The test picture as 8-bit grey for the map: stored values for sRGB, encoded for linear."""
    v = np.clip(luma.astype(np.float64) / white, 0.0, 1.0)
    if transfer == "linear":
        v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return np.rint(v * 255).astype(np.uint8)
