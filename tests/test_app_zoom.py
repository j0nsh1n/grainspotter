"""The zoom arithmetic of the page (page/zoom.js), run with Node, and the static page rules.

Expected values come from hand arithmetic. The zoom tests are skipped with their reason when
Node is not installed; the page rules (words, contrast, no web, no pywebview in the library) need
no Node.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import noise_analyzer.app as app

PAGE = Path(app.__file__).parent / "page"
NODE = shutil.which("node") or r"C:\Program Files\nodejs\node.exe"
needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="Node is not installed")
SCRIPT = """
const Z = require(process.argv[1]);
const out = JSON.parse(process.argv[2]).map(([fn, ...args]) => Z[fn](...args));
process.stdout.write(JSON.stringify(out));
"""


def zoom_js(*calls):
    done = subprocess.run(
        [NODE, "-e", SCRIPT, str(PAGE / "zoom.js"), json.dumps(calls)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


@needs_node
def test_the_wheel_at_400_300_from_zoom_1_to_2_keeps_the_point_under_the_cursor():
    # The picture point under (400, 300) is (400, 300) at origin (0, 0). After the zoom it must
    # still be there: 400 * 2 + ox = 400, so the origin is (-400, -300).
    (view,) = zoom_js(["zoomAt", {"z": 1, "ox": 0, "oy": 0}, 2, 400, 300])
    assert view == {"z": 2, "ox": -400, "oy": -300}


@needs_node
def test_fit_of_3840_x_2160_in_1280_x_720_is_a_third_and_100_percent_is_one():
    fit, hundred = zoom_js(
        ["fit", {"w": 3840, "h": 2160}, {"w": 1280, "h": 720}],
        ["hundred", {"w": 3840, "h": 2160}, {"w": 1280, "h": 720}],
    )
    assert fit["z"] == pytest.approx(1 / 3) and fit["ox"] == pytest.approx(0)
    # 100%: one picture pixel on one device pixel, the picture centred: (1280 - 3840) / 2
    assert hundred == {"z": 1, "ox": -1280, "oy": -720}


@needs_node
def test_the_zoom_stops_at_10_percent_and_at_1600_percent():
    start = {"z": 1, "ox": 0, "oy": 0}
    far_in, far_out = zoom_js(["zoomAt", start, 1e6, 10, 10], ["zoomAt", start, 1e-6, 10, 10])
    assert far_in["z"] == 16 and far_out["z"] == pytest.approx(0.1)
    (wheel_in, wheel_out) = zoom_js(
        ["wheelZoom", {"z": 15.9, "ox": 0, "oy": 0}, -5000, 0, 0],
        ["wheelZoom", {"z": 0.11, "ox": 0, "oy": 0}, 5000, 0, 0],
    )
    assert wheel_in["z"] == 16 and wheel_out["z"] == pytest.approx(0.1)


@needs_node
def test_a_picture_wider_than_ten_windows_fits_and_can_only_be_zoomed_in_from_there():
    # 20000 pixels in a window of 1000: 1/20, below the 10% that the wheel stops at.
    (fit,) = zoom_js(["fit", {"w": 20000, "h": 4000}, {"w": 1000, "h": 800}])
    assert fit == {"z": 0.05, "ox": 0, "oy": 300}
    out, closer = zoom_js(["zoomAt", fit, 0.01, 0, 0], ["zoomAt", fit, 0.06, 0, 0])
    assert out["z"] == 0.05 and closer["z"] == 0.06


@needs_node
def test_fit_never_goes_past_1600_percent_and_a_one_pixel_picture_does_not_divide_by_zero():
    tiny, one = zoom_js(
        ["fit", {"w": 2, "h": 2}, {"w": 4000, "h": 3000}],
        ["fit", {"w": 1, "h": 1}, {"w": 900, "h": 600}],
    )
    assert tiny["z"] == 16 and one["z"] == 16
    assert one["ox"] == pytest.approx((900 - 16) / 2)


@needs_node
def test_a_drag_moves_the_origin_by_exactly_that_and_keeps_the_zoom():
    (moved,) = zoom_js(["pan", {"z": 3, "ox": 5, "oy": 7}, 30, -10])
    assert moved == {"z": 3, "ox": 35, "oy": -3}


@needs_node
def test_a_stray_pixel_at_10_20_at_zoom_4_has_its_ring_centre_at_42_82():
    # The ring sits on the middle of the pixel, (10.5, 20.5); 10.5 x 4 = 42 and 20.5 x 4 = 82.
    (ring,) = zoom_js(["toScreen", {"z": 4, "ox": 0, "oy": 0}, 10.5, 20.5])
    assert ring == {"x": 42, "y": 82}


@needs_node
@pytest.mark.parametrize("z", [0.1, 0.33, 1, 1.5, 4, 16])
@pytest.mark.parametrize("ratio", [1, 1.25, 1.5])
def test_a_mark_lands_on_the_middle_of_its_pixel_as_drawn_at_every_zoom(z, ratio):
    # The pixel (x, y) is drawn from the visible source rectangle; the middle of its drawn cell is
    # dx + (x + 0.5 - sx) z, and the mark is at toScreen(x + 0.5, y + 0.5). They must be equal,
    # in device pixels, so far inside the half monitor pixel the brief asks for.
    img, size = {"w": 3840, "h": 2160}, {"w": round(1000 * ratio), "h": round(700 * ratio)}
    view = {"z": z, "ox": -137.3 * ratio, "oy": -91.9 * ratio}
    for x, y in [(1200, 800), (1250, 830), (3000, 2000)]:
        (rect,) = zoom_js(["visible", view, img, size])
        (mark,) = zoom_js(["toScreen", view, x + 0.5, y + 0.5])
        if not (
            rect
            and rect["sx"] <= x < rect["sx"] + rect["sw"]
            and rect["sy"] <= y < rect["sy"] + rect["sh"]
        ):
            continue
        drawn_x = rect["dx"] + (x + 0.5 - rect["sx"]) * rect["dw"] / rect["sw"]
        drawn_y = rect["dy"] + (y + 0.5 - rect["sy"]) * rect["dh"] / rect["sh"]
        assert drawn_x == pytest.approx(mark["x"], abs=1e-6)
        assert drawn_y == pytest.approx(mark["y"], abs=1e-6)


@needs_node
def test_only_the_visible_part_is_drawn_in_whole_picture_pixels():
    # 1600%: a view of 1000 x 800 device pixels holds 62.5 x 50 picture pixels; from 100.25 to
    # 162.75 it needs the whole pixels 100 to 162, 63 of them, and 50 rows. Not the whole picture.
    view = {"z": 16, "ox": -16 * 100.25, "oy": -16 * 40}
    (rect,) = zoom_js(["visible", view, {"w": 3840, "h": 2160}, {"w": 1000, "h": 800}])
    assert (rect["sx"], rect["sy"], rect["sw"], rect["sh"]) == (100, 40, 63, 50)
    assert rect["dx"] == pytest.approx(-4) and rect["dw"] == 63 * 16


@needs_node
def test_a_view_wholly_off_the_picture_draws_nothing():
    (rect,) = zoom_js(
        ["visible", {"z": 1, "ox": 5000, "oy": 0}, {"w": 100, "h": 100}, {"w": 800, "h": 600}]
    )
    assert rect is None


# ---------- rules for the page itself ----------


def page_text():
    return {p.name: p.read_text(encoding="utf-8") for p in PAGE.iterdir() if p.is_file()}


def test_the_page_never_says_the_banned_words_and_asks_nothing_of_the_web():
    banned = re.compile(r"\b(clean|fault|defect|no problem)\b|\bOK\b", re.IGNORECASE)
    for name, text in page_text().items():
        assert not [m.group(0) for m in banned.finditer(text) if m.group(0) != "ok"], name
        assert not re.search(r"https?://|//cdn|@import|url\(", text), name
        assert '<script src="http' not in text


def luminance(hex_colour):
    values = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def theme_colours():
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    before, after = css.split("@media (prefers-color-scheme: dark)")
    light = dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6});", before))
    dark = light | dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6});", after.split("* {")[0]))
    return {"light": light, "dark": dark}


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_text_colour_has_a_contrast_of_at_least_4_5_to_1_on_its_background(theme):
    c = theme_colours()[theme]
    pairs = [("text", "bg"), ("muted", "bg"), ("text", "selected"), ("muted", "selected")]
    pairs += [
        (word, back)
        for word in ("found", "unsure", "none", "missing")
        for back in ("bg", "selected")
    ]
    pairs += [("text", "button"), ("muted", "button"), ("text", "stage")]
    for front, back in pairs:
        assert contrast(c[front], c[back]) >= 4.5, (theme, front, back)


def test_no_text_is_smaller_than_14_pixels():
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    sizes = [int(n) for n in re.findall(r"font-size:\s*(\d+)px", css)]
    sizes += [int(n) for n in re.findall(r"font:[^;]*?(\d+)px", css)]
    assert sizes and min(sizes) >= 14


def test_importing_the_library_does_not_import_pywebview():
    code = "import sys, noise_analyzer, noise_analyzer.app.words; print('webview' in sys.modules)"
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr
