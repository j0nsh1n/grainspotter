"""Draws the stray pixels of one picture: the picture in grey with a ring round each pixel flagged.

With a reference the pixels drawn are those added in the aligned difference, and the title says
so.

A pixel brighter than its neighbours gets a round orange ring and one darker a square blue one, so
that the two can be told apart by colour and by shape (the orange and the blue are those of the
difference map, which people with the usual kinds of colour blindness can tell apart). Each ring
has a white edge, so it shows on any grey. The picture itself is not changed: the rings lie
round the pixels and the grey pixels are drawn as stored.

A picture under MIN_WIDTH pixels wide is drawn larger, by a whole number so that each pixel stays a
flat square, and one wider than MAX_PANEL_WIDTH smaller, as the other maps are. With more than
MAX_RINGS pixels flagged the rings would hide the picture: they are not drawn, each flagged pixel
is marked by one small square of its colour alone, and the title says so.
"""

import numpy as np
from PIL import Image, ImageDraw

from noise_analyzer.mapimage import HIGH, LOW, MAX_PANEL_WIDTH, _font
from noise_analyzer.stray import StrayPixels

# A picture narrower than this is enlarged by a whole number, up to MAX_ZOOM, so that a ring fits.
MIN_WIDTH = 480
MAX_ZOOM = 8
# More flagged pixels than this are marked without rings.
MAX_RINGS = 2000
# The half-width of a ring in output pixels is at least this, and its line this thick.
MIN_HALF, LINE = 5, 2
# The side of the square that marks a pixel when there are too many to ring.
DOT = 3
WHITE = (255, 255, 255)


def _colour(bright: bool) -> tuple[int, int, int]:
    r, g, b = (int(v) for v in (HIGH if bright else LOW))
    return r, g, b


def render_stray_map(
    test_grey: np.ndarray, found: StrayPixels, name: str = "", added: bool = False
) -> Image.Image:
    """The picture: `test_grey` (uint8, H x W) with a ring or a mark on every flagged pixel.

    `added` says the pixels are those of the aligned difference to a reference, whose places are
    in the picture's own.
    """
    height, width = test_grey.shape
    zoom = min(MAX_ZOOM, max(1, -(-MIN_WIDTH // width)))
    shrink = min(1.0, MAX_PANEL_WIDTH / width) if zoom == 1 else float(zoom)
    out_h, out_w = max(round(height * shrink), 1), max(round(width * shrink), 1)
    grey = Image.fromarray(np.repeat(test_grey[:, :, None], 3, axis=2), "RGB")
    method = Image.Resampling.NEAREST if zoom > 1 else Image.Resampling.BOX
    if (out_w, out_h) != (width, height):
        grey = grey.resize((out_w, out_h), method)

    rung = found.flagged <= MAX_RINGS
    half = max(MIN_HALF, int(zoom * 1.5) + 2)
    draw = ImageDraw.Draw(grey)
    for x, y, s in zip(found.xs, found.ys, found.residual, strict=True):
        colour = _colour(bool(s > 0))
        cx, cy = (float(x) + 0.5) * shrink, (float(y) + 0.5) * shrink
        if not rung:
            box = [cx - DOT / 2, cy - DOT / 2, cx + DOT / 2, cy + DOT / 2]
            draw.rectangle(box, fill=colour)
            continue
        box = [cx - half, cy - half, cx + half, cy + half]
        shape = draw.ellipse if s > 0 else draw.rectangle
        shape(box, outline=WHITE, width=LINE + 2)
        shape(box, outline=colour, width=LINE)

    size = int(min(max(out_w / 38, 13), 36))
    font = _font(size)
    step = int(size * 1.2)
    plural = "pixel" if found.flagged == 1 else "pixels"
    what = "stray pixels added to the reference" if added else "stray pixels"
    left = (
        f"; {found.page_only} more pass only the page's test and are not marked"
        if found.page_only and not added
        else ""
    )
    lines = [
        f"{what}: {found.flagged} {plural} flagged, {found.bright} bright (round, orange), "
        f"{found.dark} dark (square, blue)",
        f"{found.tested} pixels tested; honest noise alone flags about {found.expected:.2g}{left}",
        "each flagged pixel has a ring round it"
        if rung
        else f"over {MAX_RINGS} flagged: no rings, each pixel is marked by colour alone",
        f"the picture is not changed{(' (' + name + ')') if name else ''}",
    ]
    measure = ImageDraw.Draw(Image.new("L", (1, 1)))
    longest = max(measure.textlength(text, font=font) for text in lines)
    # The canvas is as wide as the longest line, so a narrow picture does not cut the title off.
    total_w = max(out_w, int(np.ceil(longest)) + 4)
    header = step * len(lines) + 4
    canvas = Image.new("RGB", (total_w, header + out_h), WHITE)
    canvas.paste(grey, (0, header))
    text = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        text.text((2, 2 + i * step), line, fill=(0, 0, 0) if i == 0 else (60, 60, 60), font=font)
    return canvas
