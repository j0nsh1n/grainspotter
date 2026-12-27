"""The table of checks: each check is of one of two kinds, and the words follow the kind.

"wrong": the number may be wrong. "hide": the number is right as far as it goes, but something
could be hiding where the picture does not let a fault show. `checks_passed` and everything it
decides speak of the first kind alone; `could_hide` lists the second.
"""

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from noise_analyzer import from_array
from noise_analyzer.checks import (
    CHECKS,
    KINDS_EXPLAINED,
    CheckInfo,
    failed_of,
    failed_words,
    kind_of,
    plain_of,
    verdict_words,
)
from noise_analyzer.cli import _print_results, local_line, main, periodic_line, summary_lines
from noise_analyzer.localmap import analyze_local, noise_unevenness
from noise_analyzer.patches import with_second_opinion
from noise_analyzer.periodic import analyze_waves, periodic_reading
from noise_analyzer.result import Check, Result

SRC = Path(__file__).resolve().parent.parent / "src" / "noise_analyzer"
HIDE = {
    "strays_would_show",
    "no_strong_peak_turned_away",
    "few_jumps_left_out",
    "jumps_are_above_the_floor",
    "borders_enough_for_a_period",
    "quiet_bins_follow_the_noise_law",
    "bands_would_show",
    "reference_shows_its_steps",
    "ripples_would_show",
    "ripples_have_an_owner",
}


def names_in_the_source() -> set[str]:
    """Every name given to `Check`: a string in the call, or the string a file assigns to
    `name` where the call is given the variable `name`."""
    found: set[str] = set()
    for path in SRC.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        assigned = {
            n.value.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
            and any(isinstance(t, ast.Name) and t.id == "name" for t in n.targets)
        }
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Check"
                and node.args
            ):
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
            elif isinstance(first, ast.Name) and first.id == "name":
                found |= assigned
    return found


def test_every_check_the_source_makes_is_in_the_table_and_the_table_holds_no_other():
    made = names_in_the_source()
    assert len(made) > 50
    assert made - set(CHECKS) == set()
    assert set(CHECKS) - made == set()


def test_the_table_says_the_second_kind_checks_and_the_rest_are_the_first_kind():
    assert {n for n, c in CHECKS.items() if c.kind == "hide"} == HIDE
    assert {n for n, c in CHECKS.items() if c.kind == "wrong"} == set(CHECKS) - HIDE


def test_every_check_has_a_plain_sentence_and_every_second_kind_check_a_reason():
    for name, info in CHECKS.items():
        sentence = info.plain
        assert sentence == sentence.strip() and "\n" not in sentence, name
        assert not sentence.endswith(".") and len(sentence.split()) >= 4, name
        assert "\u2013" not in sentence and "\u2014" not in sentence, name
        if info.kind == "hide":
            assert len(info.reason.split()) >= 10, name
        else:
            assert info.reason == "", name


def test_a_name_that_is_not_in_the_table_reads_as_the_first_kind_with_its_own_name():
    assert kind_of("no_such_check") == "wrong"
    assert plain_of("no_such_check") == "no_such_check"


def make(*failed: str, value: float | None = 1.0, name: str = "stray_pixels") -> Result:
    """A reading whose checks are one passed check of each kind and the named ones failed."""
    checks = [
        Check("enough_blocks", True, "ok"),
        Check("strays_would_show", True, "ok"),
        *(Check(n, False, "no") for n in failed),
    ]
    return Result(name, value, "levels", 0.1, tuple(checks))


def test_a_reading_failing_only_a_second_kind_check_passes_and_says_what_could_hide():
    r = make("few_jumps_left_out")
    assert r.checks_passed is True
    assert r.could_hide == ("few_jumps_left_out",)
    assert r.may_be_wrong == ()
    assert [c.passed for c in r.checks if c.name == "few_jumps_left_out"] == [False]
    words = failed_words(r.checks)
    assert words.startswith("could hide something: ") and "(few_jumps_left_out)" in words
    assert "may be wrong" not in words
    assert r.to_dict()["could_hide"] == ["few_jumps_left_out"]
    assert r.to_dict()["checks_passed"] is True


def test_a_reading_failing_only_a_first_kind_check_does_not_pass_and_hides_nothing():
    r = make("noise_is_white")
    assert r.checks_passed is False
    assert r.may_be_wrong == ("noise_is_white",)
    assert r.could_hide == ()
    words = failed_words(r.checks)
    assert words.startswith("may be wrong: ") and "(noise_is_white)" in words
    assert "could hide" not in words
    assert r.to_dict()["could_hide"] == []
    assert r.to_dict()["checks_passed"] is False


def test_a_reading_failing_both_kinds_says_both_and_does_not_pass():
    r = make("few_jumps_left_out", "noise_is_white", "strays_would_show")
    assert r.checks_passed is False
    assert r.may_be_wrong == ("noise_is_white",)
    assert r.could_hide == ("few_jumps_left_out", "strays_would_show")
    words = failed_words(r.checks)
    assert words.index("may be wrong: ") < words.index("could hide something: ")
    assert words.count("could hide something: ") == 1
    assert "(few_jumps_left_out); " in words and "(strays_would_show)" in words


def test_a_reading_with_no_failed_check_says_all_checks_passed_and_with_no_value_never_passes():
    r = make()
    assert verdict_words(r.checks) == "all checks passed" and failed_words(r.checks) == ""
    assert r.checks_passed and r.could_hide == ()
    assert make(value=None).checks_passed is False
    assert failed_of(r.checks, "hide") == ()


def test_the_printed_line_of_each_reading_reads_the_kinds(capsys):
    _print_results(
        [
            make("few_jumps_left_out", name="a"),
            make("noise_is_white", name="b"),
            make("noise_is_white", "few_jumps_left_out", name="c"),
            make(name="d"),
        ]
    )
    a, b, c, d = capsys.readouterr().out.splitlines()
    assert "[could hide something: " in a and "may be wrong" not in a
    assert "[may be wrong: " in b and "could hide" not in b
    assert "may be wrong: " in c and "; could hide something: " in c
    assert d.endswith("[all checks passed]")
    assert "failed" not in a + b + c + d


def test_the_end_of_the_output_lists_the_numbers_that_may_be_wrong_and_where_something_hides():
    lines = summary_lines(
        [
            make("few_jumps_left_out", name="block_grid"),
            make("noise_is_white", name="noise_level"),
            make(name="gain"),
        ]
    )
    assert lines[0] == "numbers that may be wrong:"
    assert lines[1].startswith("  noise_level: ") and "(noise_is_white)" in lines[1]
    assert lines[2] == "places where something could be hiding:"
    assert lines[3].startswith("  block_grid: ") and "(few_jumps_left_out)" in lines[3]
    assert len(lines) == 4
    only_hide = summary_lines([make("strays_would_show", name="x")])
    assert only_hide[0] == "places where something could be hiding:" and len(only_hide) == 2
    only_wrong = summary_lines([make("noise_is_white", name="x")])
    assert only_wrong[0] == "numbers that may be wrong:" and len(only_wrong) == 2
    assert summary_lines([make(name="x")]) == [
        "every number was measured, none may be wrong and nothing is known to be hiding"
    ]
    assert summary_lines([]) == [
        "every number was measured, none may be wrong and nothing is known to be hiding"
    ]


def gone(name: str, reason: str | None, *failed: str, passed: bool = False) -> Result:
    """A reading with no value, with a reason in its details or only the failed checks."""
    checks = tuple(Check(n, False, "no") for n in failed) or (Check("enough_blocks", passed, "x"),)
    return Result(name, None, "levels", None, checks, {"reason": reason} if reason else {})


def test_a_reading_with_no_value_is_not_measured_and_never_may_be_wrong(capsys):
    r = gone("x", "no 2 x 2 block", "noise_is_white")
    assert r.checks_passed is False and r.may_be_wrong == ("noise_is_white",)
    _print_results([r])
    line = capsys.readouterr().out.strip()
    assert line == "x: no reading [not measured: no 2 x 2 block]"
    assert "may be wrong" not in line
    assert summary_lines([r]) == ["not measured:", "  x: no 2 x 2 block"]
    assert r.to_dict()["value"] is None and r.to_dict()["checks_passed"] is False
    assert r.to_dict()["checks"][0]["passed"] is False


def test_a_reading_with_no_value_and_all_checks_passed_is_listed_with_its_reason(capsys):
    r = gone("detail_kept_half", "the curve stays above one half", passed=True)
    _print_results([r])
    line = capsys.readouterr().out
    assert "[not measured: the curve stays above one half]" in line
    assert "all checks passed" not in line
    assert summary_lines([r]) == [
        "not measured:",
        "  detail_kept_half: the curve stays above one half",
    ]


def test_without_a_reason_the_not_measured_line_gives_the_sentences_of_the_failed_checks(capsys):
    r = gone("g", None, "jumps_are_above_the_floor")
    _print_results([r])
    assert "not measured: the jumps between pixels are too small" in capsys.readouterr().out
    assert summary_lines([gone("g", None, passed=True)]) == [
        "not measured:",
        "  g: no reason given",
    ]


def test_readings_with_the_same_reason_share_one_line_in_the_not_measured_list():
    lines = summary_lines(
        [
            gone("noise_gain", "the values are tone curved (srgb); the variance follows f'(x)^2"),
            gone("read_noise", "the values are tone curved (srgb); no gain is read"),
            gone("noise_unevenness", "no 2 x 2 block"),
            make("noise_is_white", name="noise_level"),
        ]
    )
    assert lines == [
        "numbers that may be wrong:",
        "  noise_level: " + plain_of("noise_is_white") + " (noise_is_white)",
        "not measured:",
        "  noise_gain, read_noise: the values are tone curved (srgb)",
        "  noise_unevenness: no 2 x 2 block",
    ]


def test_the_three_lists_come_in_one_order_and_a_missing_reading_can_still_hide_something():
    lines = summary_lines(
        [
            gone("a", "no block", "few_jumps_left_out"),
            make("strays_would_show", name="b"),
            make("noise_is_white", name="c"),
        ]
    )
    heads = [line for line in lines if not line.startswith("  ")]
    assert heads == [
        "numbers that may be wrong:",
        "places where something could be hiding:",
        "not measured:",
    ]
    assert any(line.startswith("  a: ") and "few_jumps_left_out" in line for line in lines)


def test_the_pattern_line_reads_a_second_kind_failure_and_a_first_kind_one():
    rng = np.random.default_rng(3)
    image = from_array(rng.standard_normal((200, 200)) * 3 + 100)
    waves = analyze_waves(image)
    base = periodic_reading(waves, image)
    hide = replace(base, checks=(*base.checks, Check("no_strong_peak_turned_away", False, "x")))
    wrong = replace(base, checks=(*base.checks, Check("bins_follow_the_noise_law", False, "x")))
    assert hide.checks_passed == base.checks_passed
    line = periodic_line(waves, hide, image)
    assert "could hide something: " in line and "may be wrong" not in line
    line = periodic_line(waves, wrong, image)
    assert "may be wrong: " in line and "could hide" not in line
    both = replace(hide, checks=hide.checks + wrong.checks[-1:])
    line = periodic_line(waves, both, image)
    assert "may be wrong: " in line and "could hide something: " in line


def test_the_second_noise_reading_is_held_against_the_median_rule_unless_a_first_kind_check_failed(
    monkeypatch,
):
    level = Result("noise_level", 10.0, "levels", 0.1, ())
    ok = Check("tail_is_white", True, "ok")
    for kind, held in (("hide", True), ("wrong", False)):
        monkeypatch.setitem(CHECKS, "tail_is_white", CheckInfo(kind, "a sentence of four words"))
        second = Result(
            "noise_level_second_opinion", 20.0, "levels", 0.1, (replace(ok, passed=False),)
        )
        out = with_second_opinion(level, second)
        assert out.details["agreement_compared"] is held, kind
        agrees = next(c for c in out.checks if c.name == "agrees_with_second_opinion")
        assert agrees.passed is (not held), kind


def test_the_report_explains_both_kinds_and_every_reading_has_could_hide(tmp_path, capsys):
    rng = np.random.default_rng(4)
    path = tmp_path / "a.npy"
    np.save(path, rng.standard_normal((160, 160)) * 3 + 100)
    out = tmp_path / "r.json"
    assert main([str(path), "--white", "255", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["checks_explained"] == KINDS_EXPLAINED
    assert "could_hide" in KINDS_EXPLAINED and "checks_passed" in KINDS_EXPLAINED
    assert "no value was not measured" in KINDS_EXPLAINED
    assert report["results"]
    for r in report["results"]:
        assert isinstance(r["could_hide"], list), r["name"]
        assert all(CHECKS[n].kind == "hide" for n in r["could_hide"]), r["name"]
        assert all(c["kind"] == CHECKS[c["name"]].kind for c in r["checks"]), r["name"]
        wrong = [c for c in r["checks"] if not c["passed"] and c["kind"] == "wrong"]
        assert r["checks_passed"] is (r["value"] is not None and not wrong), r["name"]
    assert "failed" not in capsys.readouterr().out


def test_the_command_ends_with_the_lists_and_names_every_reading_it_could_not_measure(
    tmp_path, capsys
):
    np.save(tmp_path / "t.npy", np.linspace(0, 255, 40)[None, :])
    assert main([str(tmp_path / "t.npy"), "--transfer", "linear", "--white", "255"]) == 0
    lines = capsys.readouterr().out.splitlines()
    start = lines.index("not measured:")
    assert lines[start:][0] == "not measured:" and not any(
        s and not s.startswith("  ") for s in lines[start + 1 :]
    )
    missing = {s.split(":")[0].strip() for s in lines[start + 1 :]}
    printed = {s.split(":")[0].strip() for s in lines[:start] if "[not measured: " in s}
    assert {"noise_unevenness", "noise_gain", "read_noise"} <= printed
    assert all(any(n in m for m in missing) for n in printed)
    # A number that is not there is not listed as one that may be wrong.
    assert "numbers that may be wrong:" not in lines


def test_the_end_lists_the_readings_of_the_comparison_too(tmp_path, capsys):
    rng = np.random.default_rng(21)
    texture = np.kron(np.random.default_rng(2).standard_normal((256, 256)), np.ones((2, 2)))
    soft = Image.fromarray((texture * 25 + 128).clip(0, 255).astype(np.uint8))
    ramp = np.linspace(0, 2, 512)[None, :]
    clean = (np.asarray(soft.filter(ImageFilter.GaussianBlur(0.8))) + ramp).round().astype(np.uint8)
    noisy = (clean + rng.standard_normal(clean.shape) * 5).clip(0, 255).round().astype(np.uint8)
    # A patch of other content that the reference does not have breaks the comparison's checks.
    patch = noisy[100:260, 100:260].astype(float) * 0.5 + 60 + rng.standard_normal((160, 160)) * 20
    noisy[100:260, 100:260] = patch.clip(0, 255).astype(np.uint8)
    Image.fromarray(clean).save(tmp_path / "clean.png")
    Image.fromarray(noisy).save(tmp_path / "noisy.png")
    assert main([str(tmp_path / "noisy.png"), "--reference", str(tmp_path / "clean.png")]) == 0
    out = capsys.readouterr().out.splitlines()
    start = out.index("numbers that may be wrong:")
    listed = {line.split(":")[0].strip() for line in out[start + 1 :] if line.startswith("  ")}
    compared = out.index(next(s for s in out if s.startswith("compared with")))
    printed = {
        line.split(":")[0].strip()
        for line in out[compared:start]
        if line.startswith("  ") and "[may be wrong: " in line
    }
    assert printed and printed <= listed


def test_the_noise_map_line_compares_windows_unless_a_first_kind_check_failed():
    image = from_array(100 + np.random.default_rng(8).standard_normal((256, 256)) * 3, white=255)
    local = analyze_local(image)
    reading = noise_unevenness(local, image)
    assert reading.checks_passed and "not compared" not in local_line(local, reading)
    hide = replace(reading, checks=(*reading.checks, Check("few_jumps_left_out", False, "x")))
    line = local_line(local, hide)
    assert "not compared" not in line and "could hide something: " in line
    wrong = replace(reading, checks=(*reading.checks, Check("share_kept", False, "x")))
    line = local_line(local, wrong)
    assert "not compared, may be wrong: " in line
