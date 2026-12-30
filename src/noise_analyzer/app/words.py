"""From a report to the rows the window shows, in plain words, with no window code.

The page gets rows ready to show: a title, one word, a value text, the failed checks in the
library's plain sentences, one sentence and the marks. It computes no reading and decides no word.
The word of each row follows one table:

- Found: ringing, banding or a JPEG grid has a reading above 0.
- Listed: at least one stray pixel or pattern is in the report.
- Unsure: nothing found, but a check failed (of either kind).
- No check failed: nothing found and no check failed.
- Not measured: the report gives no value; the reason is printed.
- Value: noise and clipping when they have a value.

Marks are in picture pixels, the top left corner of the top left pixel being (0, 0).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from noise_analyzer.checks import plain_of

FOUND, LISTED, UNSURE = "Found", "Listed", "Unsure"
NO_CHECK_FAILED, NOT_MEASURED, VALUE = "No check failed", "Not measured", "Value"
# The tone names a colour in the style sheet; the sign says it without colour.
TONES = {
    FOUND: ("found", "\u00d7"),
    LISTED: ("listed", ""),
    UNSURE: ("unsure", "?"),
    NO_CHECK_FAILED: ("none", "\u2713"),
    NOT_MEASURED: ("missing", "\u2013"),
    VALUE: ("value", ""),
}
TRUE_PICTURE_GROUP = "Against the true picture"
EDGES_LABEL = "Edges that were measured"
DISPLAY_COPY_NOTE = (
    "The picture shown is a grey copy made from the brightness that was measured. "
    "The file itself is not changed."
)
SQUARE = 64

Report = dict[str, Any]


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _number(result: dict[str, Any]) -> str:
    return f"{result['value']:.4g} {result['unit']}"


def reason_of(result: dict[str, Any]) -> str:
    """Why a reading has no value: its own reason, else the sentences of the checks that failed."""
    reason = (result.get("details") or {}).get("reason")
    if reason:
        return str(reason)
    failed = [plain_of(c["name"]) for c in result.get("checks", []) if not c["passed"]]
    return "; ".join(failed) or "no reason given"


def failed_checks(result: dict[str, Any]) -> list[dict[str, str]]:
    """The failed checks as plain sentences, "wrong" ones first, each with its kind."""
    failed = [c for c in result.get("checks", []) if not c["passed"]]
    ordered = [c for kind in ("wrong", "hide") for c in failed if c["kind"] == kind]
    return [{"kind": c["kind"], "text": plain_of(c["name"])} for c in ordered]


def plain_error(text: str) -> str:
    """The text of an error of the library as a sentence about the pictures of the window."""
    text = text.split("; state --transfer")[0]
    for kind in ("ValueError", "TypeError"):
        text = text.removeprefix(f"{kind}: ")
    text = text.replace("the reference", "the true picture").replace(
        "the test picture", "the picture"
    )
    return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class Row:
    """What one row needs: which reading it is of, how it is worded and what it marks.

    `kind` is "found" (a reading above 0 is a finding), "listed" (places or patterns in a list)
    or "value" (a number). `listed` counts the entries of the list behind a "listed" row.
    """

    id: str
    title: str
    name: str
    kind: str
    listed: Callable[[Report], int] = lambda report: 0
    value: Callable[[Report, dict[str, Any], int], str] = lambda report, result, n: ""
    sentence: Callable[[Report, dict[str, Any], int], str] = lambda report, result, n: ""
    marks: Callable[[Report, int], dict[str, Any] | None] = lambda report, n: None


def _word(kind: str, result: dict[str, Any] | None, listed: int) -> str:
    if result is None or result["value"] is None:
        return NOT_MEASURED
    if kind == "value":
        return VALUE
    if kind == "found" and result["value"] > 0:
        return FOUND
    if kind == "listed" and listed > 0:
        return LISTED
    return UNSURE if failed_checks(result) else NO_CHECK_FAILED


def _row(spec: Row, report: Report, results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = results.get(spec.name)
    n = spec.listed(report)
    word = _word(spec.kind, result, n)
    tone, sign = TONES[word]
    row: dict[str, Any] = {
        "id": spec.id,
        "title": spec.title,
        "word": word,
        "tone": tone,
        "sign": sign,
        "value": "",
        "warnings": [],
        "sentence": "",
        "marks": None,
    }
    if result is None or result["value"] is None:
        reason = reason_of(result) if result is not None else "the report has no such reading"
        hide = [
            w
            for w in failed_checks(result or {})
            if w["kind"] == "hide" and w["text"] not in reason
        ]
        row.update(value=reason, sentence=f"This was not measured: {reason}.", warnings=hide)
        return row
    row.update(
        value=spec.value(report, result, n),
        sentence=spec.sentence(report, result, n),
        warnings=failed_checks(result),
        marks=spec.marks(report, n),
    )
    return row


def _stray_total(block: dict[str, Any]) -> tuple[int, int]:
    """How many pixels were flagged and how many of them the list holds."""
    shown = len(block.get("pixels", []))
    return max(int(block.get("flagged", shown)), shown), shown


def _counted(total: int, shown: int) -> str:
    return f"{total} listed" if shown == total else f"first {shown} of {total}"


OWN_STRAY = (
    "Each mark sits on a pixel that does not fit among its neighbours.",
    "Round: brighter than the pixels round it. Square: darker.",
)
ADDED_STRAY = (
    "Each mark sits on a pixel that differs from the true picture more than the pixels round it. "
    "The cause can also be a spot in the true picture.",
    "Round: too bright against the true picture. Square: too dark.",
)


def _ring_marks(block: dict[str, Any], legend: str) -> dict[str, Any] | None:
    pixels = block.get("pixels", [])
    if not pixels:
        return None
    total, shown = _stray_total(block)
    return {
        "kind": "pixels",
        "items": [
            {"x": p["x"] + 0.5, "y": p["y"] + 0.5, "round": p["side"] == "bright"} for p in pixels
        ],
        "note": None if shown == total else f"First {shown} of {total}",
        "legend": legend,
    }


def _stray_sentence(block: dict[str, Any], meaning: tuple[str, str]) -> str:
    total, shown = _stray_total(block)
    head = " ".join(meaning)
    if shown == total:
        return f"{total} listed. {head}"
    return f"The first {shown} of {total} are listed. {head}"


def _squares(report: Report, report_block: dict[str, Any]) -> list[dict[str, Any]]:
    width, height = report["image"]["width"], report["image"]["height"]
    return [
        {
            "x": s["x"],
            "y": s["y"],
            "w": min(SQUARE, width - s["x"]),
            "h": min(SQUARE, height - s["y"]),
        }
        for s in report_block.get("squares", [])
    ]


def _ringing_marks(report: Report, n: int) -> dict[str, Any] | None:
    items = _squares(report, report.get("ringing") or {})
    return {"kind": "squares", "label": EDGES_LABEL, "items": items} if items else None


def _ringing_sentence(report: Report, result: dict[str, Any], n: int) -> str:
    if not (report.get("ringing") or {}).get("squares"):
        return "No edge was read, so none is marked."
    if result["value"] > 0:
        share = _percent(result["value"])
        seen = f"On average, ripples of {share} of the edge height run beside them."
    else:
        seen = "On average, no ripple was seen beside them."
    return f"These edges were measured. {seen} One square alone may not ring."


def _lines(block: dict[str, Any], keep: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    """A short line along each listed border, centred on the middle of its window. The report gives
    the direction across the border, in degrees from the columns axis towards the rows."""
    lines = []
    for b in block.get("borders", []):
        if not keep(b):
            continue
        across = math.radians(b["direction_degrees"])
        along_x, along_y = -math.sin(across), math.cos(across)
        half = b["window_pixels"] / 2
        x, y = b["column"], b["row"]
        lines.append(
            {
                "x1": x - along_x * half,
                "y1": y - along_y * half,
                "x2": x + along_x * half,
                "y2": y + along_y * half,
            }
        )
    return lines


def _band_note(block: dict[str, Any], drawn: int) -> str | None:
    marked, listed = block.get("borders_marked", 0), block.get("borders_listed", 0)
    if listed >= marked:
        return None
    if drawn == listed:
        return f"{listed} of {marked} places shown, spread evenly"
    return f"{drawn} shown. The report lists only {listed} of all {marked} places with a step."


def _banding_marks(block: dict[str, Any], keep: Callable[[dict[str, Any]], bool]):
    lines = _lines(block, keep)
    if not lines:
        return None
    return {"kind": "lines", "items": lines, "note": _band_note(block, len(lines))}


def _noise_marks(report: Report, n: int) -> dict[str, Any] | None:
    local = report.get("local_noise_map")
    if not local:
        return None
    rows, columns = local["window_rows"], local["window_columns"]
    sigmas = [
        s
        for i, row in enumerate(local["sigma"])
        for j, s in enumerate(row)
        if s is not None and not local["marked"][i][j]
    ]
    top = max(sigmas, default=0.0)
    cells = []
    for i, row in enumerate(local["sigma"]):
        for j, sigma in enumerate(row):
            hatched = local["marked"][i][j]
            if sigma is None and not hatched:
                continue
            level = None if hatched or sigma is None or top <= 0 else round(sigma / top, 3)
            cells.append(
                {
                    "x": columns[j],
                    "y": rows[i],
                    "w": columns[j + 1] - columns[j],
                    "h": rows[i + 1] - rows[i],
                    "level": level,
                    "hatched": hatched,
                }
            )
    return {
        "kind": "map",
        "items": cells,
        "legend": [
            "Stronger blue is noisier.",
            "Hatched: scene detail or smoothed noise, not read as noise.",
            "Empty: too few blocks to read.",
        ],
    }


def _grid_value(report: Report, result: dict[str, Any], n: int) -> str:
    if result["value"] <= 0:
        return "no grid seen"
    period = (report.get("block_grid") or {}).get("period")
    where = f"a grid of {period} pixels, " if period else "a grid, "
    return f"{where}strength {result['value']:.4g}"


def _grid_sentence(report: Report, result: dict[str, Any], n: int) -> str:
    block = report.get("block_grid") or {}
    if result["value"] <= 0:
        return "No block grid was seen. Nothing is marked on the picture."
    if block.get("jpeg_tile_size"):
        return (
            "A grid of 8 pixels was seen, the size of a JPEG tile. It runs over the picture, "
            "so no place is marked."
        )
    if block.get("eight_without_the_jpeg_rounding"):
        return (
            "A grid of 8 pixels was seen, the size of a JPEG tile, but not the rounding that JPEG "
            "leaves. It may come from a JPEG that was changed later, or from the scene itself. "
            "No place is marked."
        )
    return (
        f"A repeating grid of {block.get('period')} pixels was seen. It is not the size of a "
        "JPEG tile: it may come from an enlarged picture, another codec or the scene itself. "
        "No place is marked."
    )


def _pattern_count(block: dict[str, Any]) -> tuple[int, int]:
    shown = len(block.get("patterns", []))
    return max(int(block.get("patterns_found", shown)), shown), shown


def _patterns_value(block: Callable[[Report], dict[str, Any]]):
    def text(report: Report, result: dict[str, Any], n: int) -> str:
        total, shown = _pattern_count(block(report))
        return "none listed" if not total else _counted(total, shown)

    return text


def _patterns_sentence(block: Callable[[Report], dict[str, Any]]):
    def text(report: Report, result: dict[str, Any], n: int) -> str:
        patterns = block(report).get("patterns", [])
        if not patterns:
            return "No repeating pattern is listed. Nothing is marked on the picture."
        first = patterns[0]
        return (
            f"{len(patterns)} repeating pattern{'s' if len(patterns) != 1 else ''} listed. "
            f"The strongest has a period of {first['period_pixels']:.4g} pixels at "
            f"{first['direction_degrees']:.1f} degrees. A pattern runs over the picture, "
            "so no place is marked."
        )

    return text


def _comparison(report: Report) -> dict[str, Any]:
    return report.get("comparison") or {}


def _map_block(report: Report, key: str) -> dict[str, Any]:
    return (_comparison(report).get("difference_map") or {}).get(key) or {}


def _noise_value(report: Report, result: dict[str, Any], n: int) -> str:
    if report["image"].get("bit_depth") == 8:
        return f"{result['value']:.4g} levels of 255"
    return _number(result)


def _simple_value(report: Report, result: dict[str, Any], n: int) -> str:
    return _number(result)


def _added_ringing_value(report: Report, result: dict[str, Any], n: int) -> str:
    details = result.get("details") or {}
    if result["value"] > 0:
        return f"{_percent(result['value'])} of the edge height"
    if details.get("reference_rings_more"):
        return "none added, the true picture rings more"
    if details.get("whose_ripples_unknown"):
        return "ripples differ, not known whose"
    return "no ripples seen"


def _added_ringing_sentence(report: Report, result: dict[str, Any], n: int) -> str:
    details = result.get("details") or {}
    where = "The edges that were measured are not marked."
    if result["value"] > 0:
        return f"The picture has ripples beside its edges that the true picture lacks. {where}"
    if details.get("reference_rings_more"):
        share = _percent(details["difference_strength"])
        return (
            "The true picture has stronger ripples beside its edges than the picture. They differ "
            f"by {share} of the edge height. {where}"
        )
    if details.get("whose_ripples_unknown"):
        share = _percent(details["difference_strength"])
        return (
            f"The two pictures differ by ripples of {share} of the edge height, and neither alone "
            f"shows whose they are. {where}"
        )
    return f"No added ripples were seen beside the edges that were measured. {where}"


def _stray_row(
    id_: str,
    title: str,
    name: str,
    block: Callable[[Report], dict[str, Any]],
    meaning: tuple[str, str] = OWN_STRAY,
) -> Row:
    return Row(
        id_,
        title,
        name,
        "listed",
        listed=lambda r: len(block(r).get("pixels", [])),
        value=lambda r, res, n: _counted(*_stray_total(block(r))) if n else "none listed",
        sentence=lambda r, res, n: (
            _stray_sentence(block(r), meaning) if n else "No pixel is listed."
        ),
        marks=lambda r, n: _ring_marks(block(r), meaning[1]),
    )


FIRST_GROUP = (
    Row(
        "ringing",
        "Ringing",
        "ringing",
        "found",
        value=lambda r, res, n: (
            f"{_percent(res['value'])} of the edge height"
            if res["value"] > 0
            else "no ripples seen"
        ),
        sentence=_ringing_sentence,
        marks=_ringing_marks,
    ),
    _stray_row("strays", "Stray pixels", "stray_pixels", lambda r: r.get("stray_pixels") or {}),
    Row(
        "banding",
        "Banding",
        "banding",
        "found",
        value=lambda r, res, n: (
            f"{res['value']:.0%} of the picture lies beside a step"
            if res["value"] > 0
            else "no steps seen"
        ),
        sentence=lambda r, res, n: (
            "Each short line marks a place where a step between two flat areas was found."
            if (r.get("banding") or {}).get("borders")
            else "No place is listed. Nothing is marked on the picture."
        ),
        marks=lambda r, n: _banding_marks(r.get("banding") or {}, lambda b: True),
    ),
    Row(
        "jpeg",
        "JPEG blocks",
        "block_grid",
        "found",
        value=_grid_value,
        sentence=_grid_sentence,
    ),
    Row(
        "patterns",
        "Patterns",
        "periodic_peaks",
        "listed",
        listed=lambda r: len((r.get("repeating_patterns") or {}).get("patterns", [])),
        value=_patterns_value(lambda r: r.get("repeating_patterns") or {}),
        sentence=_patterns_sentence(lambda r: r.get("repeating_patterns") or {}),
    ),
    Row(
        "noise",
        "Noise",
        "noise_level",
        "value",
        value=_noise_value,
        sentence=lambda r, res, n: (
            "The map shows the noise level of each window of 32 x 32 pixels."
            if r.get("local_noise_map")
            else "No map of the noise was made."
        ),
        marks=_noise_marks,
    ),
    Row(
        "clipping",
        "Clipping",
        "clipped_fraction",
        "value",
        value=lambda r, res, n: f"{100 * res['value']:.4g}% of the pixels",
        sentence=lambda r, res, n: "The share of pixels at the darkest or the brightest value.",
    ),
)

SECOND_GROUP = (
    Row(
        "added_ringing",
        "Added ringing",
        "ringing_added",
        "found",
        value=_added_ringing_value,
        sentence=_added_ringing_sentence,
    ),
    _stray_row(
        "added_strays",
        "Added stray pixels",
        "stray_pixels_added",
        lambda r: _map_block(r, "stray_pixels_added"),
        ADDED_STRAY,
    ),
    _stray_row(
        "unexplained_strays",
        "Stray pixels the true picture does not explain",
        "stray_pixels_not_in_reference",
        lambda r: _map_block(r, "stray_pixels_not_in_reference"),
    ),
    Row(
        "added_banding",
        "Added banding",
        "banding_added",
        "found",
        value=lambda r, res, n: (
            f"{res['value']:.0%} of the picture lies beside a step the true picture lacks"
            if res["value"] > 0
            else "no steps seen"
        ),
        sentence=lambda r, res, n: (
            "Each short line marks a step that the true picture lacks."
            if _banding_marks(_map_block(r, "banding_added"), _lacks)
            else "No place is listed. Nothing is marked on the picture."
        ),
        marks=lambda r, n: _banding_marks(_map_block(r, "banding_added"), _lacks),
    ),
    Row(
        "added_patterns",
        "Added patterns",
        "periodic_peaks_added",
        "listed",
        listed=lambda r: len(_map_block(r, "periodic_peaks_added").get("patterns", [])),
        value=_patterns_value(lambda r: _map_block(r, "periodic_peaks_added")),
        sentence=_patterns_sentence(lambda r: _map_block(r, "periodic_peaks_added")),
    ),
    Row("detail", "Detail kept", "detail_kept_half", "value", value=_simple_value),
    Row("added_noise", "Added noise", "added_noise", "value", value=_simple_value),
    Row(
        "difference_brightness",
        "Brightness part of the difference",
        "difference_brightness",
        "value",
        value=_simple_value,
    ),
    Row(
        "difference_detail",
        "Detail part of the difference",
        "difference_detail",
        "value",
        value=_simple_value,
    ),
    Row(
        "difference_unrelated",
        "Unrelated part of the difference",
        "difference_unrelated",
        "value",
        value=_simple_value,
    ),
)


def _lacks(border: dict[str, Any]) -> bool:
    return border.get("reference_has_it") is False


def view_of(report: Report, display: str, display_note: str | None) -> dict[str, Any]:
    """The whole view of one report: the picture to show and the rows in their groups."""
    results = {r["name"]: r for r in report.get("results", [])}
    first = [_row(spec, report, results) for spec in FIRST_GROUP]
    groups: list[dict[str, Any]] = [{"title": None, "rows": first}]
    if report.get("comparison"):
        compared = {r["name"]: r for r in report["comparison"].get("results", [])}
        rows = [_row(spec, report, compared) for spec in SECOND_GROUP if spec.name in compared]
        groups.append({"title": TRUE_PICTURE_GROUP, "rows": rows})
    image = report["image"]
    return {
        "width": image["width"],
        "height": image["height"],
        "name": Path(report.get("source", "")).name,
        "display": display,
        "display_note": display_note,
        "notes": list(image.get("notes", [])),
        "groups": groups,
    }
