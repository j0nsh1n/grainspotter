"""The words and marks of the window, from reports built by hand (never by the tool).

Each expected word comes from the table in `noise_analyzer/app/words.py`; each mark position from
hand arithmetic. The text of every row must avoid the words the app never says.
"""

import itertools
import re

import pytest

from noise_analyzer.app import words
from noise_analyzer.app.words import view_of
from noise_analyzer.checks import CHECKS

WRONG = "enough_blocks"
HIDE = "bands_would_show"
ROWS = ["ringing", "strays", "banding", "jpeg", "patterns", "noise", "clipping"]
NAMES = {
    "ringing": "ringing",
    "strays": "stray_pixels",
    "banding": "banding",
    "jpeg": "block_grid",
    "patterns": "periodic_peaks",
    "noise": "noise_level",
    "clipping": "clipped_fraction",
}
BANNED = re.compile(r"\b(clean|fault|defect|no problem)\b|\bOK\b", re.IGNORECASE)


def check(name, passed=True):
    kind = CHECKS[name].kind
    return {"name": name, "kind": kind, "passed": passed, "value": None, "note": ""}


def result(name, value, failed=(), unit="fraction", reason=None):
    checks = [check(n, passed=False) for n in failed] or [check(WRONG)]
    details = {} if reason is None else {"reason": reason}
    return {"name": name, "value": value, "unit": unit, "checks": checks, "details": details}


def report(values=None, failed=None, listed=True, width=640, height=480):
    """A report whose seven readings have `values` (a row id to a number or None) and whose
    failed checks are `failed` (a row id to check names); `listed` puts one pixel and one pattern
    in the lists."""
    values = {"ringing": 0.0, "strays": 0.0, "banding": 0.0, "jpeg": 0.0, "patterns": 0.0} | (
        values or {"noise": 3.0, "clipping": 0.0}
    )
    values = {"noise": 3.0, "clipping": 0.0} | values
    failed = failed or {}
    results = [
        result(
            NAMES[i], values[i], failed.get(i, ()), reason=None if values[i] is not None else "no"
        )
        for i in ROWS
    ]
    pixels = [{"x": 10, "y": 20, "side": "bright"}] if listed else []
    patterns = [{"period_pixels": 8.0, "direction_degrees": 0.0}] if listed else []
    return {
        "image": {"width": width, "height": height, "notes": []},
        "source": "a.png",
        "results": results,
        "stray_pixels": {"flagged": len(pixels), "pixels": pixels},
        "repeating_patterns": {"patterns_found": len(patterns), "patterns": patterns},
        "banding": {"borders": [], "borders_marked": 0, "borders_listed": 0},
        "ringing": {"squares": []},
        "block_grid": {"period": None},
    }


def rows_of(rep):
    view = view_of(rep, "display.bmp", None)
    return {r["id"]: r for g in view["groups"] for r in g["rows"]}


@pytest.mark.parametrize("row", ["ringing", "banding", "jpeg"])
def test_a_reading_above_zero_is_found_with_its_failed_checks_printed(row):
    rep = report({row: 0.02}, {row: [WRONG, HIDE]})
    found = rows_of(rep)[row]
    assert found["word"] == "Found"
    assert [w["kind"] for w in found["warnings"]] == ["wrong", "hide"]
    assert found["warnings"][0]["text"] == CHECKS[WRONG].plain


@pytest.mark.parametrize("row", ["strays", "patterns"])
def test_a_listed_pixel_or_pattern_is_listed(row):
    rep = report({row: 0.001}, {row: [WRONG]}, listed=True)
    got = rows_of(rep)[row]
    assert got["word"] == "Listed"
    assert [w["text"] for w in got["warnings"]] == [CHECKS[WRONG].plain]


@pytest.mark.parametrize("row", ROWS[:5])
@pytest.mark.parametrize("name", [WRONG, HIDE])
def test_nothing_found_and_a_failed_check_of_either_kind_is_unsure(row, name):
    rep = report({}, {row: [name]}, listed=False)
    assert rows_of(rep)[row]["word"] == "Unsure"


@pytest.mark.parametrize("row", ROWS[:5])
def test_nothing_found_and_no_failed_check_is_no_check_failed(row):
    got = rows_of(report(listed=False))[row]
    assert got["word"] == "No check failed" and got["warnings"] == []


@pytest.mark.parametrize("row", ROWS)
def test_no_value_is_not_measured_and_the_reason_is_printed(row):
    rep = report({row: None}, {row: [HIDE]}, listed=False)
    got = rows_of(rep)[row]
    assert got["word"] == "Not measured"
    assert got["value"] == "no"
    assert [w["kind"] for w in got["warnings"]] == ["hide"]
    assert got["marks"] is None


def test_the_reason_of_a_missing_value_may_be_the_sentences_of_its_failed_checks():
    rep = report({"noise": None}, listed=False)
    rep["results"][5]["details"] = {}
    rep["results"][5]["checks"] = [check(WRONG, passed=False), check("one_bell_curve", False)]
    expected = f"{CHECKS[WRONG].plain}; {CHECKS['one_bell_curve'].plain}"
    assert rows_of(rep)["noise"]["value"] == expected


def test_a_failed_check_that_is_the_reason_is_not_printed_a_second_time():
    rep = report({"jpeg": None}, {"jpeg": [HIDE]}, listed=False)
    reading = next(r for r in rep["results"] if r["value"] is None)
    reading["details"] = {"reason": None}
    got = rows_of(rep)["jpeg"]
    assert got["value"] == CHECKS[HIDE].plain and got["warnings"] == []


@pytest.mark.parametrize("row", ["noise", "clipping"])
def test_noise_and_clipping_are_values_with_failed_checks_under_them(row):
    got = rows_of(report({}, {row: [WRONG]}))[row]
    assert got["word"] == "Value"
    assert len(got["warnings"]) == 1


def test_numbers_are_printed_the_way_the_command_prints_them():
    rep = report({"ringing": 0.0301234, "banding": 0.123456, "noise": 3.0154})
    got = rows_of(rep)
    assert got["ringing"]["value"] == "3.0% of the edge height"
    assert got["banding"]["value"] == "12% of the picture lies beside a step"
    rep["results"][5]["unit"] = "file units"
    rep["results"][5]["value"] = 3.0
    assert rows_of(rep)["noise"]["value"] == "3 file units"
    rep["results"][5]["value"] = 4.001234
    assert rows_of(rep)["noise"]["value"] == "4.001 file units"
    rep["image"]["bit_depth"] = 8
    assert rows_of(rep)["noise"]["value"] == "4.001 levels of 255"
    rep["results"][6]["value"] = 0.0123456
    assert rows_of(rep)["clipping"]["value"] == "1.235% of the pixels"


def test_every_row_comes_in_the_order_of_the_list():
    assert list(rows_of(report())) == ROWS


def test_a_failed_check_is_said_in_the_library_plain_words_only():
    got = rows_of(report({}, {"banding": [HIDE]}, listed=False))["banding"]
    assert got["warnings"] == [{"kind": "hide", "text": CHECKS[HIDE].plain}]


def test_the_app_never_says_the_banned_words():
    texts = []
    for flags in itertools.product([0.0, 0.5, None], repeat=3):
        rep = report(
            dict(zip(["ringing", "banding", "jpeg"], flags, strict=True)),
            {"ringing": [WRONG, HIDE], "banding": list(CHECKS)[::7], "strays": [HIDE]},
            listed=bool(flags[0]),
        )
        for row in rows_of(rep).values():
            texts += [row["title"], row["word"], row["value"], row["sentence"]]
            texts += [w["text"] for w in row["warnings"]]
    texts += [c.plain for c in CHECKS.values()]
    texts += [words.DISPLAY_COPY_NOTE, words.EDGES_LABEL, words.TRUE_PICTURE_GROUP]
    assert len(texts) > 300
    assert [t for t in texts if BANNED.search(t)] == []


# ---------- marks ----------


def test_a_stray_pixel_at_10_20_has_its_ring_round_the_middle_of_the_pixel():
    rep = report({"strays": 0.001})
    rep["stray_pixels"]["pixels"] = [
        {"x": 10, "y": 20, "side": "bright"},
        {"x": 0, "y": 5, "side": "dark"},
    ]
    marks = rows_of(rep)["strays"]["marks"]
    assert marks["items"] == [
        {"x": 10.5, "y": 20.5, "round": True},
        {"x": 0.5, "y": 5.5, "round": False},
    ]
    assert marks["note"] is None


def test_a_ringing_square_at_320_64_is_a_64_square_and_is_cut_at_the_border():
    rep = report(width=650, height=130)
    rep["ringing"]["squares"] = [
        {"x": 320, "y": 64, "edge_sides": 3},
        {"x": 640, "y": 128, "edge_sides": 1},
    ]
    marks = rows_of(rep)["ringing"]["marks"]
    assert marks["label"] == "Edges that were measured"
    assert marks["items"] == [
        {"x": 320, "y": 64, "w": 64, "h": 64},
        {"x": 640, "y": 128, "w": 10, "h": 2},
    ]


def test_the_ringing_sentence_never_says_that_one_square_rings():
    rep = report({"ringing": 0.03})
    rep["ringing"]["squares"] = [{"x": 0, "y": 0, "edge_sides": 2}]
    sentence = rows_of(rep)["ringing"]["sentence"]
    assert sentence.startswith("These edges were measured.")
    assert "3.0% of the edge height" in sentence and "One square alone may not ring" in sentence


def test_a_list_of_1500_strays_cut_at_1000_says_first_1000_of_1500():
    rep = report({"strays": 0.001})
    rep["stray_pixels"] = {
        "flagged": 1500,
        "pixels": [{"x": i, "y": 0, "side": "dark"} for i in range(1000)],
    }
    got = rows_of(rep)["strays"]
    assert got["value"] == "first 1000 of 1500"
    assert got["marks"]["note"] == "First 1000 of 1500"
    assert len(got["marks"]["items"]) == 1000


def test_a_list_of_1500_borders_cut_at_1000_says_how_many_places_are_shown():
    rep = report({"banding": 0.1})
    border = {"row": 32, "column": 100, "direction_degrees": 0.0, "window_pixels": 32}
    rep["banding"] = {"borders": [border] * 1000, "borders_marked": 1500, "borders_listed": 1000}
    marks = rows_of(rep)["banding"]["marks"]
    assert marks["note"] == "1000 of 1500 places shown, spread evenly"
    assert len(marks["items"]) == 1000


def test_an_empty_banding_list_has_no_marks_and_says_so():
    got = rows_of(report({"banding": 0.1}))["banding"]
    assert got["marks"] is None
    assert "No place is listed" in got["sentence"]


@pytest.mark.parametrize(
    ("angle", "line"),
    [
        (0.0, (100, 48, 100, 80)),
        (90.0, (116, 64, 84, 64)),
        (180.0, (100, 80, 100, 48)),
    ],
)
def test_a_band_line_lies_along_the_border_not_across_it(angle, line):
    # The report gives the direction across the border. Centre (100, 64), window of 32 pixels,
    # so the line runs 16 pixels either way along the border (a quarter turn from the direction).
    rep = report({"banding": 0.1})
    border = {"row": 64, "column": 100, "direction_degrees": angle, "window_pixels": 32}
    rep["banding"] = {"borders": [border], "borders_marked": 1, "borders_listed": 1}
    item = rows_of(rep)["banding"]["marks"]["items"][0]
    got = (item["x1"], item["y1"], item["x2"], item["y2"])
    assert got == pytest.approx(line, abs=1e-9)


def test_the_noise_map_hatches_marked_windows_and_leaves_unread_ones_empty():
    rep = report()
    rep["local_noise_map"] = {
        "window_rows": [0, 32, 50],
        "window_columns": [0, 32, 64],
        "sigma": [[2.0, 4.0], [None, 1.0]],
        "marked": [[False, False], [False, True]],
    }
    cells = rows_of(rep)["noise"]["marks"]["items"]
    assert cells == [
        {"x": 0, "y": 0, "w": 32, "h": 32, "level": 0.5, "hatched": False},
        {"x": 32, "y": 0, "w": 32, "h": 32, "level": 1.0, "hatched": False},
        {"x": 32, "y": 32, "w": 32, "h": 18, "level": None, "hatched": True},
    ]


@pytest.mark.parametrize("row", ["jpeg", "patterns"])
def test_a_jpeg_grid_or_a_pattern_has_a_sentence_and_no_mark(row):
    rep = report({"jpeg": 0.4, "patterns": 1.0})
    rep["block_grid"] = {"period": 8, "jpeg_tile_size": True}
    got = rows_of(rep)[row]
    assert got["marks"] is None and got["sentence"]


def test_a_grid_of_8_without_the_jpeg_rounding_is_not_called_the_wrong_size():
    rep = report({"jpeg": 0.4})
    rep["block_grid"] = {
        "period": 8,
        "jpeg_tile_size": False,
        "eight_without_the_jpeg_rounding": True,
    }
    sentence = rows_of(rep)["jpeg"]["sentence"]
    assert "the size of a JPEG tile, but not the rounding" in sentence
    rep["block_grid"] = {"period": 12, "jpeg_tile_size": False}
    row = rows_of(rep)["jpeg"]
    assert "12 pixels was seen. It is not the size" in row["sentence"]
    assert row["title"] == "Block grid", "the grid need not come from a JPEG"


def compared_row(name, value, details, row, blocks=None, failed=()):
    rep = report()
    reading = result(name, value, failed)
    reading["details"] = details
    rep["comparison"] = {"results": [reading], "difference_map": blocks or {}}
    group = view_of(rep, "d.bmp", None)["groups"][1]
    return {r["id"]: r for r in group["rows"]}[row]


@pytest.mark.parametrize(
    ("value", "details", "said", "sentence"),
    [
        (0.03, {}, "3.0% of the edge height", "that the true picture lacks"),
        (0.0, {}, "no ripples seen", "No added ripples were seen"),
        (
            0.0,
            {"reference_rings_more": True, "difference_strength": 0.021},
            "none added, the true picture rings more",
            "The true picture has stronger ripples beside its edges than the picture. They differ "
            "by 2.1%",
        ),
        (
            0.0,
            {"whose_ripples_unknown": True, "difference_strength": 0.021},
            "ripples differ, not known whose",
            "neither alone shows whose they are",
        ),
    ],
)
def test_added_ringing_says_whose_ripples_they_are(value, details, said, sentence):
    got = compared_row("ringing_added", value, details, "added_ringing")
    assert got["value"] == said and sentence in got["sentence"]
    assert ("the picture has ripples" in got["sentence"].lower()) == (value > 0)


def test_an_added_stray_is_explained_by_the_true_picture_and_each_row_has_its_own_pixels():
    blocks = {
        "stray_pixels_added": {"pixels": [{"x": 1, "y": 2, "side": "bright"}]},
        "stray_pixels_not_in_reference": {"pixels": [{"x": 7, "y": 8, "side": "dark"}]},
    }
    added = compared_row("stray_pixels_added", 0.1, {}, "added_strays", blocks)
    kept = compared_row("stray_pixels_not_in_reference", 0.1, {}, "unexplained_strays", blocks)
    assert added["marks"]["items"] == [{"x": 1.5, "y": 2.5, "round": True}]
    assert kept["marks"]["items"] == [{"x": 7.5, "y": 8.5, "round": False}]
    # The list of added pixels is of the difference, so it says nothing about the neighbours.
    assert added["marks"]["legend"] == (
        "Round: too bright against the true picture. Square: too dark."
    )
    assert "neighbours" not in added["sentence"] and "neighbours" in kept["sentence"]
    assert kept["marks"]["legend"] in kept["sentence"]


def test_a_second_group_holds_the_true_picture_readings_under_the_same_words():
    rep = report()
    rep["comparison"] = {
        "results": [
            result("ringing_added", 0.02),
            result("added_noise", 0.01, unit="fraction of full scale"),
            result("banding_added", 0.0, [HIDE]),
        ],
        "difference_map": {},
    }
    view = view_of(rep, "display.bmp", None)
    assert [g["title"] for g in view["groups"]] == [None, "Against the true picture"]
    second = {r["id"]: r for r in view["groups"][1]["rows"]}
    assert second["added_ringing"]["word"] == "Found"
    assert second["added_noise"]["word"] == "Value"
    assert second["added_banding"]["word"] == "Unsure"
    assert "detail" not in second


def test_added_bands_are_marked_only_where_the_true_picture_lacks_them():
    rep = report()
    border = {"row": 64, "column": 100, "direction_degrees": 0.0, "window_pixels": 32}
    rep["comparison"] = {
        "results": [result("banding_added", 0.1)],
        "difference_map": {
            "banding_added": {
                "borders": [
                    border | {"reference_has_it": True},
                    border | {"column": 200, "reference_has_it": False},
                    border | {"column": 300, "reference_has_it": None},
                ],
                "borders_marked": 3,
                "borders_listed": 3,
            }
        },
    }
    row = {r["id"]: r for r in view_of(rep, "d.png", None)["groups"][1]["rows"]}["added_banding"]
    assert [i["x1"] for i in row["marks"]["items"]] == [200]
    block = rep["comparison"]["difference_map"]["banding_added"]
    block.update(borders_marked=1500, borders_listed=1000)
    row = {r["id"]: r for r in view_of(rep, "d.png", None)["groups"][1]["rows"]}["added_banding"]
    assert row["marks"]["note"] == (
        "1 shown. The report lists only 1000 of all 1500 places with a step."
    )


@pytest.mark.parametrize(
    "text",
    [
        "ValueError: the reference is 4 x 4 but the test picture is 5 x 5; the two",
        "the test picture is srgb and the reference is linear; state --transfer to say",
    ],
)
def test_an_error_of_the_library_is_said_about_the_picture_and_the_true_picture(text):
    got = words.plain_error(text)
    assert "reference" not in got and "test picture" not in got and "--transfer" not in got
    assert got[0].isupper() and "true picture" in got
