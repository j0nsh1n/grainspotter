"""The three pictures the command can write, and the report beside them, when a write fails.

A picture counts as written only once it is saved. A name that was never written, because the
save failed or because the picture was too small, cannot be the same file as anything.
"""

import os

import numpy as np
import pytest
from PIL import Image

from noise_analyzer.cli import main


def _pair(tmp_path, size=128):
    rng = np.random.default_rng(1)
    clean = np.broadcast_to(np.linspace(40, 200, size)[None, :], (size, size))
    np.save(tmp_path / "t.npy", clean + rng.normal(0, 4.0, clean.shape))
    np.save(tmp_path / "r.npy", clean.copy())
    return str(tmp_path / "t.npy"), str(tmp_path / "r.npy")


COMMON = ["--transfer", "linear", "--white", "255"]
# flag, with a reference or not
PICTURES = (("--map", True), ("--noise-map", False), ("--noise-curve", False))


def _fail_saves(monkeypatch, name):
    real = Image.Image.save

    def save(self, fp, *args, **kwargs):
        if os.fspath(fp).endswith(name):
            raise OSError("disk full")
        return real(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)


@pytest.mark.parametrize(("flag", "needs_reference"), PICTURES)
def test_a_picture_whose_save_failed_does_not_crash_the_report_when_out_exists(
    tmp_path, capsys, monkeypatch, flag, needs_reference
):
    test, reference = _pair(tmp_path)
    out = tmp_path / "r.json"
    out.write_text("old")
    _fail_saves(monkeypatch, "p.png")
    argv = [test, *COMMON, flag, str(tmp_path / "p.png"), "--out", str(out)]
    if needs_reference:
        argv += ["--reference", reference]
    status = main(argv)
    err = capsys.readouterr().err
    assert status == 1 and "was not written: disk full" in err
    assert out.read_text().startswith("{")  # the report was written all the same


def test_a_failed_map_does_not_crash_the_two_pictures_after_it_when_they_exist(
    tmp_path, capsys, monkeypatch
):
    test, reference = _pair(tmp_path)
    noise, curve = tmp_path / "n.png", tmp_path / "c.png"
    noise.write_bytes(b"old")
    curve.write_bytes(b"old")
    _fail_saves(monkeypatch, "m.png")
    argv = [test, *COMMON, "--reference", reference, "--map", str(tmp_path / "m.png")]
    status = main([*argv, "--noise-map", str(noise), "--noise-curve", str(curve)])
    assert status == 1 and "--map: the map was not written" in capsys.readouterr().err
    assert noise.read_bytes()[:4] == b"\x89PNG" and curve.read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize(("flag", "needs_reference"), PICTURES[1:])
def test_a_picture_too_small_to_draw_does_not_crash_the_report_when_out_exists(
    tmp_path, capsys, flag, needs_reference
):
    np.save(tmp_path / "t.npy", np.full((1, 1), 100.0))
    out = tmp_path / "r.json"
    out.write_text("old")
    status = main(
        [str(tmp_path / "t.npy"), *COMMON, flag, str(tmp_path / "p.png"), "--out", str(out)]
    )
    assert status == 1 and "no 2 x 2 block" in capsys.readouterr().err
    assert out.read_text().startswith("{")


@pytest.mark.parametrize("second", ["--noise-map", "--noise-curve"])
def test_a_second_name_of_the_map_keeps_the_report_and_sets_the_status(tmp_path, capsys, second):
    test, reference = _pair(tmp_path)
    first, again = tmp_path / "m.png", tmp_path / "again.png"
    assert main([test, *COMMON, "--reference", reference, "--map", str(first)]) == 0
    os.link(first, again)  # two names, one file: only the file test sees it
    capsys.readouterr()
    out = tmp_path / "r.json"
    argv = [test, *COMMON, "--reference", reference, "--map", str(first), second, str(again)]
    status = main([*argv, "--out", str(out)])
    err = capsys.readouterr().err
    assert status == 1 and f"{second}: not written, it is the same file as the map" in err
    assert out.read_text().startswith("{")  # the report is not dropped


def test_a_second_name_of_the_noise_map_keeps_the_report_and_the_curve_is_refused(tmp_path, capsys):
    test, _ = _pair(tmp_path)
    first, again = tmp_path / "n.png", tmp_path / "again.png"
    assert main([test, *COMMON, "--noise-map", str(first)]) == 0
    os.link(first, again)
    capsys.readouterr()
    out = tmp_path / "r.json"
    argv = [test, *COMMON, "--noise-map", str(first), "--noise-curve", str(again)]
    status = main([*argv, "--out", str(out)])
    err = capsys.readouterr().err
    assert status == 1 and "--noise-curve: not written, it is the same file as the noise map" in err
    assert out.read_text().startswith("{")


def test_the_report_is_refused_over_a_second_name_of_a_picture_that_was_written(tmp_path, capsys):
    test, _ = _pair(tmp_path)
    first, again = tmp_path / "c.png", tmp_path / "again.json"
    assert main([test, *COMMON, "--noise-curve", str(first)]) == 0
    os.link(first, again)
    capsys.readouterr()
    status = main([test, *COMMON, "--noise-curve", str(first), "--out", str(again)])
    assert status == 1
    assert "--out: not written, it is the same file as the noise curve" in capsys.readouterr().err
    assert again.read_bytes()[:4] == b"\x89PNG"


# Every picture before every later output: one helper makes the same decision for all of them.
ORDER = (("--map", "map"), ("--noise-map", "noise map"), ("--noise-curve", "noise curve"))
PAIRS = [
    (first, later) for k, first in enumerate(ORDER) for later in (*ORDER[k + 1 :], ("--out", None))
]


NAMES = {"--map": "m.png", "--noise-map": "n.png", "--noise-curve": "c.png"}


def _base(tmp_path):
    test, reference = _pair(tmp_path)
    return [test, *COMMON, "--reference", reference]


@pytest.mark.parametrize(("first", "later"), PAIRS, ids=[f"{a[0]}-{b[0]}" for a, b in PAIRS])
def test_a_picture_that_failed_to_save_does_not_stop_any_later_output_that_exists(
    tmp_path, capsys, monkeypatch, first, later
):
    argv = _base(tmp_path)
    for flag, _ in ORDER:
        argv += [flag, str(tmp_path / NAMES[flag])]
    out = tmp_path / "r.json"
    existing = out if later[0] == "--out" else tmp_path / NAMES[later[0]]
    existing.write_bytes(b"old")
    _fail_saves(monkeypatch, NAMES[first[0]])
    status = main([*argv, "--out", str(out)])
    err = capsys.readouterr().err
    assert status == 1 and f"{first[0]}: the " in err and "was not written: disk full" in err
    assert existing.read_bytes()[:1] in (b"\x89", b"{")  # written over, not left as it was
    assert out.read_text().startswith("{")


@pytest.mark.parametrize(("first", "later"), PAIRS, ids=[f"{a[0]}-{b[0]}" for a, b in PAIRS])
def test_a_second_name_of_an_earlier_picture_is_refused_for_every_later_output(
    tmp_path, capsys, first, later
):
    base = _base(tmp_path)
    written, again = tmp_path / NAMES[first[0]], tmp_path / "again.png"
    assert main([*base, first[0], str(written)]) == 0
    os.link(written, again)  # two names, one file
    capsys.readouterr()
    status = main([*base, first[0], str(written), later[0], str(again)])
    err = capsys.readouterr().err
    assert status == 1 and f"{later[0]}: not written, it is the same file as the {first[1]}" in err
    assert again.read_bytes()[:4] == b"\x89PNG"
