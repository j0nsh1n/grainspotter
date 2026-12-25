"""Draws the noise against brightness of one picture: points with bars, and the fitted line.

Brightness runs across and the noise level up, both in levels of 255 (or in file units when
levels mean nothing). Each bin is a dot at its mean brightness with a bar of one scatter of its
reading, SCATTER / sqrt(blocks) of itself. A bin left out of the trend and the line is a hollow
grey dot. The fitted line, when there is one, is drawn as the noise it gives, sqrt(a x + b),
over the brightness the bins used cover.
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from noise_analyzer.brightness import NoiseCurve
from noise_analyzer.image import WorkingImage
from noise_analyzer.mapimage import DARK, HIGH, NO_VALUE, _font
from noise_analyzer.result import Result

WIDTH, HEIGHT = 960, 640
LEFT, RIGHT, BOTTOM = 96, 28, 76
INK, GREY, GRID = (0, 0, 0), (60, 60, 60), (225, 225, 225)
DOT = 5


def _ticks(top: float) -> list[float]:
    """Round tick values from 0 up to `top`, about five of them."""
    if top <= 0:
        return [0.0]
    raw = top / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    return [k * step for k in range(int(top / step + 1e-9) + 1)]


def _x_ticks(low: float, high: float) -> list[float]:
    """Round tick values from `low` to `high`; from 0 these are `_ticks`."""
    if low >= 0:
        return _ticks(high)
    raw = (high - low) / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


def _round_up(top: float) -> float:
    ticks = _ticks(top)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else top
    return ticks[-1] + step if ticks[-1] < top else ticks[-1]


def _x_values(curve: NoiseCurve, scale: float) -> np.ndarray:
    bins = curve.bins
    return np.array([b.brightness * scale for b in bins]) if bins else np.array([scale])


def _x_range(curve: NoiseCurve, scale: float) -> tuple[float, float]:
    """The ends of the brightness axis: 0 and 5% above the highest dot, rounded up to a tick.

    When a bin lies below 0 (float data can) the axis starts at the lowest bin instead: 5% of the
    span below it, rounded down to a tick, and ends 5% of the span above the highest, rounded up.
    """
    xs = _x_values(curve, scale)
    low, high = float(xs.min()), float(xs.max())
    if low >= 0:
        return 0.0, _round_up(max(high * 1.05, 1e-9))
    span = max(high - low, 1e-9)
    raw = span * 1.1 / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    return (
        math.floor((low - 0.05 * span) / step + 1e-9) * step,
        math.ceil((high + 0.05 * span) / step - 1e-9) * step,
    )


def axis_start(curve: NoiseCurve, scale: float) -> float:
    """The brightness at the left of the picture: 0, or the tick below the lowest bin."""
    return _x_range(curve, scale)[0]


def axis_tops(curve: NoiseCurve, scale: float) -> tuple[float, float]:
    """The ends of the two axes, in the picture's unit: 5% and 10% above the highest dot and bar,
    rounded up to a tick."""
    bins = curve.bins
    ups = np.array([b.sigma * (1 + b.scatter) * scale for b in bins]) if bins else np.array([1.0])
    return _x_range(curve, scale)[1], _round_up(max(float(ups.max()) * 1.1, 1e-9))


def _wrap(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, width: int) -> list[str]:
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and measure.textlength(trial, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = trial
        # A word wider than the picture, such as a long file name, is cut where it meets the edge.
        while measure.textlength(line, font=font) > width and len(line) > 1:
            cut = len(line) - 1
            while cut > 1 and measure.textlength(line[:cut], font=font) > width:
                cut -= 1
            lines.append(line[:cut])
            line = line[cut:]
    return [*lines, line] if line else lines


def render_noise_curve(
    curve: NoiseCurve, image: WorkingImage, gain: Result, name: str = ""
) -> Image.Image:
    """The picture of `curve`, with the line of `gain` (the `noise_gain` result) when it has one."""
    factor = None if (image.white_assumed and image.above_white) else 255 / image.white
    scale = factor or 1.0
    unit = "levels of 255" if factor is not None else "file units"
    font = _font(15)
    step = 19
    line = None
    if gain.value is not None:
        line = (float(gain.details["slope"] or 0), float(gain.details["intercept"] or 0))  # type: ignore[arg-type]
    failed = [c.name for c in gain.checks if not c.passed]
    title = _wrap(f"noise against brightness{(', ' + name) if name else ''}", font, WIDTH - 8)
    lines = [
        *title,
        f"brightness across, noise up, both in {unit}; a bar is one scatter of the reading",
    ]
    if line is not None:
        a, b = line[0] * scale, line[1] * scale * scale
        text = f"line: noise squared = {a:.3g} x brightness + {b:.3g}, drawn over the bins used" + (
            f"; a check failed ({', '.join(failed)})" if failed else "; all checks passed"
        )
    else:
        text = f"no line: {gain.details.get('reason') or 'no fit was made'}"
    lines += _wrap(text, font, WIDTH - 8)
    if any(b.left_out for b in curve.bins):
        lines.append(
            "hollow grey dot: left out, within three noise levels of a limit or under one step"
        )
    top = 4 + step * len(lines) + 10
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, text in enumerate(lines):
        draw.text((4, 4 + k * step), text, fill=INK if k < len(title) else GREY, font=font)

    px0, px1, py0, py1 = LEFT, WIDTH - RIGHT, top, HEIGHT - BOTTOM
    bins = curve.bins
    xmax, ymax = axis_tops(curve, scale)
    xmin = axis_start(curve, scale)

    def at(x: float, y: float) -> tuple[float, float]:
        return px0 + (px1 - px0) * (x - xmin) / (xmax - xmin), py1 - (py1 - py0) * y / ymax

    for t in _x_ticks(xmin, xmax):
        x, _ = at(t, 0)
        draw.line([(x, py0), (x, py1)], fill=GRID)
        draw.text((x, py1 + 6), f"{t:g}", fill=INK, font=font, anchor="ma")
    for t in _ticks(ymax):
        _, y = at(0, t)
        draw.line([(px0, y), (px1, y)], fill=GRID)
        draw.text((px0 - 8, y), f"{t:g}", fill=INK, font=font, anchor="rm")
    draw.rectangle([px0, py0, px1, py1], outline=INK)
    draw.text(((px0 + px1) / 2, py1 + 32), f"brightness, {unit}", fill=INK, font=font, anchor="ma")
    label = Image.new("RGBA", (260, 24), (255, 255, 255, 0))
    ImageDraw.Draw(label).text((130, 2), f"noise level, {unit}", fill=INK, font=font, anchor="ma")
    canvas.paste(
        label.rotate(90, expand=True),
        (10, int((py0 + py1) / 2 - 130)),
        label.rotate(90, expand=True),
    )

    used = curve.used
    if line is not None and used:
        a, b = line
        lo, hi = used[0].brightness, used[-1].brightness
        grid = np.linspace(lo, hi, 120)
        sigma = np.sqrt(np.maximum(a * grid + b, 0.0)) * scale
        points = [at(float(x * scale), float(s)) for x, s in zip(grid, sigma, strict=True)]
        draw.line(points, fill=tuple(int(v) for v in HIGH), width=3)
    if not bins:
        draw.text(
            ((px0 + px1) / 2, (py0 + py1) / 2),
            "no bin: too few blocks in the windows kept",
            fill=GREY,
            font=font,
            anchor="mm",
        )
    for b in bins:
        colour = tuple(int(v) for v in (DARK if b.left_out is None else NO_VALUE))
        x, y = at(b.brightness * scale, b.sigma * scale)
        _, y_top = at(0, b.sigma * (1 + b.scatter) * scale)
        _, y_bottom = at(0, b.sigma * (1 - b.scatter) * scale)
        draw.line([(x, y_top), (x, y_bottom)], fill=colour, width=2)
        for edge in (y_top, y_bottom):
            draw.line([(x - 4, edge), (x + 4, edge)], fill=colour, width=2)
        box = [x - DOT, y - DOT, x + DOT, y + DOT]
        if b.left_out is None:
            draw.ellipse(box, fill=colour)
        else:
            draw.ellipse(box, fill=(255, 255, 255), outline=colour, width=2)
    return canvas
