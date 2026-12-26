"""Draws the spectrum of one picture with its listed patterns ringed and numbered.

The grey is the log of the power of the Hann-windowed Fourier transform, the centre of the
spectrum (no change across the picture) in the middle of the image and the horizontal and
vertical frequencies out to the edge, which is half a cycle per pixel. A pattern has a peak on
each side of the centre, so each listed pattern is ringed twice: the ring on the side of the
number has the rank beside it, the mirror ring has none. A round orange ring is a pattern that
runs evenly over the picture, with the same amplitude and phase in all four quarters (a machine
pattern does, and so do tiles, rows of text and fabric seen square on); a square blue one does
not. A purple diamond is a pattern whose quarters could not judge it (a mirror image or another
pattern too near, too few cycles), so it is not said to be even or not. The three differ in shape
as well as in colour so that nobody has to tell the colours apart.

A picture under MIN_WIDTH pixels wide is drawn larger by a whole number, up to MAX_ZOOM, so that
each bin stays a flat square, and one wider than MAX_PANEL_WIDTH is shrunk by taking the largest
power of each block, so that a narrow peak is not averaged away.
"""

import numpy as np
from PIL import Image, ImageDraw

from noise_analyzer.mapimage import HIGH, LOW, MAX_PANEL_WIDTH, _font
from noise_analyzer.periodic import MAX_LISTED, Waves

MIN_WIDTH = 480
MAX_ZOOM = 8
# The share of bins that is left black and the share that is left white.
LOW_PERCENTILE, HIGH_PERCENTILE = 2.0, 99.95
MIN_HALF, LINE = 6, 2
WHITE = (255, 255, 255)
# the ring of a pattern whose evenness was not measured
UNKNOWN = (128, 64, 160)


def _full_plane(log_power: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """The whole spectrum, centre in the middle, from the half plane that was kept."""
    v = np.arange(rows) - rows // 2
    u = np.arange(cols) - cols // 2
    column = np.abs(u)
    row = np.where(u[None, :] < 0, np.mod(-v, rows)[:, None], np.mod(v, rows)[:, None])
    return log_power[row, column[None, :]]


def _shrink(grey: np.ndarray, factor: int) -> np.ndarray:
    """The largest value of each factor x factor block."""
    h, w = grey.shape
    h2, w2 = -(-h // factor) * factor, -(-w // factor) * factor
    padded = np.pad(grey, ((0, h2 - h), (0, w2 - w)), mode="edge")
    return padded.reshape(h2 // factor, factor, w2 // factor, factor).max(axis=(1, 3))


def legend_lines(waves: Waves, name: str = "") -> list[str]:
    """The text above the spectrum: what is ringed and what each ring means, with the counts."""
    shown = len(waves.patterns)
    even = sum(p.even_over_the_picture is True for p in waves.patterns)
    unknown = sum(p.even_over_the_picture is None for p in waves.patterns)
    return [
        f"spectrum: {waves.count} patterns found, {shown} ringed"
        + (f" (the list stops at {MAX_LISTED})" if waves.count > shown else ""),
        f"round orange ring: runs evenly over the whole picture ({even}), as a machine pattern "
        "does, and so do tiles, rows of text and fabric seen square on; "
        f"square blue ring: not even over the picture ({shown - even - unknown}); "
        f"purple diamond: evenness not measured ({unknown}), the quarters could not judge it; "
        "the same ring on the far side is the mirror",
        "grey is the log of the power, the centre is no change across the picture and the "
        "edge half a cycle per pixel",
        f"the picture is not changed{(' (' + name + ')') if name else ''}",
    ]


def _colour(even: bool | None) -> tuple[int, ...]:
    if even is None:
        return UNKNOWN
    return tuple(int(c) for c in (HIGH if even else LOW))


def _ring(
    draw: ImageDraw.ImageDraw,
    box: list[float],
    even: bool | None,
    outline: tuple[int, ...],
    width: int,
) -> None:
    """A round ring for a pattern that is even over the picture, a square one for one that is
    not, a diamond for one whose evenness was not measured."""
    if even is None:
        left, top, right, bottom = box
        x, y = (left + right) / 2, (top + bottom) / 2
        points = [(x, top), (right, y), (x, bottom), (left, y)]
        draw.line([*points, points[0]], fill=outline, width=width, joint="curve")
    elif even:
        draw.ellipse(box, outline=outline, width=width)
    else:
        draw.rectangle(box, outline=outline, width=width)


def render_spectrum(waves: Waves, name: str = "") -> Image.Image:
    """The picture; `waves` must have kept its spectrum (a picture with no floor has none)."""
    if waves.log_spectrum is None:
        raise ValueError("the spectrum was not kept")
    rows, cols = waves.height, waves.width
    full = _full_plane(waves.log_spectrum, rows, cols)
    lo, hi = np.percentile(full, [LOW_PERCENTILE, HIGH_PERCENTILE])
    scaled = np.clip((full - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    grey = np.rint(scaled * 255).astype(np.uint8)

    zoom = min(MAX_ZOOM, max(1, -(-MIN_WIDTH // cols)))
    shrink = 1.0
    if zoom == 1 and cols > MAX_PANEL_WIDTH:
        factor = -(-cols // MAX_PANEL_WIDTH)
        grey = _shrink(grey, factor)
        shrink = 1.0 / factor
    elif zoom > 1:
        grey = np.repeat(np.repeat(grey, zoom, axis=0), zoom, axis=1)
        shrink = float(zoom)
    out_h, out_w = grey.shape
    canvas_grey = Image.fromarray(np.repeat(grey[:, :, None], 3, axis=2), "RGB")

    draw = ImageDraw.Draw(canvas_grey)
    half = max(MIN_HALF, int(zoom * 1.5) + 2)
    size = int(min(max(out_w / 38, 13), 36))
    font = _font(size)
    centre_x, centre_y = cols // 2, rows // 2
    for p in waves.patterns:
        colour = _colour(p.even_over_the_picture)
        for sign, label in ((1, True), (-1, False)):
            cx = (centre_x + sign * p.fx * cols + 0.5) * shrink
            cy = (centre_y + sign * p.fy * rows + 0.5) * shrink
            box = [cx - half, cy - half, cx + half, cy + half]
            _ring(draw, box, p.even_over_the_picture, WHITE, LINE + 2)
            _ring(draw, box, p.even_over_the_picture, colour, LINE)
            if label:
                at = (cx + half + 3, cy - half - size * 0.6)
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    draw.text((at[0] + dx, at[1] + dy), str(p.rank), fill=WHITE, font=font)
                draw.text(at, str(p.rank), fill=(0, 0, 0), font=font)

    lines = legend_lines(waves, name)
    step = int(size * 1.2)
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    longest = max(measure.textlength(text, font=font) for text in lines)
    total_w = max(out_w, int(np.ceil(longest)) + 4)
    header = step * len(lines) + 4
    canvas = Image.new("RGB", (total_w, header + out_h), WHITE)
    canvas.paste(canvas_grey, (0, header))
    text = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        text.text((2, 2 + i * step), line, fill=(0, 0, 0) if i == 0 else (60, 60, 60), font=font)
    return canvas
