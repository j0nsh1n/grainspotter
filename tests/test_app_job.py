"""What a worker writes for one picture: the display copy, the report, the view, the errors.

The job runs in this process (the process around it is tested in test_app_session.py). The
display copy must show the pixels that were measured, so a mark lands where its finding is.
"""

import json

import numpy as np
import pytest
from PIL import Image

from noise_analyzer.app import job
from noise_analyzer.app.words import DISPLAY_COPY_NOTE


def run(tmp_path, picture, reference=None, aligned=False):
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    events = []
    job.run(
        {
            "picture": str(picture),
            "reference": None if reference is None else str(reference),
            "aligned": aligned,
            "folder": str(folder),
        },
        events.append,
    )
    return folder, events


def noisy(shape=(96, 128), level=100.0, sigma=3.0, seed=5):
    return level + np.random.default_rng(seed).normal(0, sigma, shape)


def with_dot(values, x=50, y=20, height=90.0):
    out = values.copy()
    out[y, x] += height
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def view_and_report(folder):
    view = json.loads((folder / "view.json").read_text(encoding="utf-8"))
    return view, json.loads((folder / "report.json").read_text(encoding="utf-8"))


def stray_marks(view):
    row = next(r for g in view["groups"] for r in g["rows"] if r["id"] == "strays")
    return row["marks"]["items"]


def test_a_rotated_photo_is_shown_as_it_was_measured_so_the_mark_sits_on_the_dot(tmp_path):
    # EXIF orientation 6 says "turn it": the library ignores it, a browser would not. The display
    # copy is written from the measured pixels, so it is not turned, and the dot is at (50, 20).
    exif = Image.Exif()
    exif[0x0112] = 6
    picture = tmp_path / "rotated.png"
    Image.fromarray(with_dot(noisy())).save(picture, exif=exif)
    folder, events = run(tmp_path, picture)
    view, report = view_and_report(folder)
    shown = np.asarray(Image.open(folder / "display.bmp"))
    assert shown.shape == (96, 128) and (view["width"], view["height"]) == (128, 96)
    assert events[0]["event"] == "picture" and (events[0]["width"], events[0]["height"]) == (
        128,
        96,
    )
    assert events[-1] == {"event": "done"}
    assert shown[20, 50] > 170 and shown[50, 20] < 130
    assert {"x": 50.5, "y": 20.5, "round": True} in stray_marks(view)
    assert "EXIF orientation 6 was not applied" in view["notes"]
    assert view["display_note"] is None


def test_a_16_bit_picture_is_shown_as_a_grey_copy_and_says_so(tmp_path):
    # 51400 / 65535 x 255 = 200.0 and 0 stays 0: the copy is the measured brightness in 8 bits.
    data = np.zeros((48, 64), np.uint16)
    data[:, 32:] = 51400
    picture = tmp_path / "deep.png"
    Image.fromarray(data).save(picture)
    folder, events = run(tmp_path, picture)
    view, _ = view_and_report(folder)
    shown = np.asarray(Image.open(folder / "display.bmp"))
    assert shown[10, 5] == 0 and shown[10, 60] == 200
    assert events[0]["note"] == DISPLAY_COPY_NOTE == view["display_note"]


def test_a_float_npy_picture_is_shown_as_a_grey_copy_encoded_for_linear_light(tmp_path):
    data = np.zeros((48, 64), np.float32)
    data[:, 32:] = 1.0
    data[:, :8] = 0.5
    np.save(tmp_path / "light.npy", data)
    folder, events = run(tmp_path, tmp_path / "light.npy")
    shown = np.asarray(Image.open(folder / "display.bmp"))
    # 1.055 x 0.5^(1/2.4) - 0.055 = 0.7354, times 255 = 187.5
    assert shown[10, 40] == 255 and shown[10, 20] == 0 and shown[10, 3] in (187, 188)
    assert events[0]["note"] == DISPLAY_COPY_NOTE


def test_a_picture_with_transparency_is_shown_with_its_colours_and_the_note_of_the_library(
    tmp_path,
):
    rgba = np.dstack([with_dot(noisy())] * 3 + [np.full((96, 128), 255, np.uint8)])
    rgba[:10, :10, 3] = 0
    Image.fromarray(rgba, "RGBA").save(tmp_path / "alpha.png")
    folder, _ = run(tmp_path, tmp_path / "alpha.png")
    view, _ = view_and_report(folder)
    shown = np.asarray(Image.open(folder / "display.bmp"))
    assert shown.shape == (96, 128, 3) and shown[20, 50, 0] > 170
    assert any("alpha channel dropped; 100 fully transparent" in n for n in view["notes"])


def test_a_picture_with_a_non_english_path_with_spaces_is_measured(tmp_path):
    folder_name = tmp_path / "\u00dcbung \u5199\u771f"
    folder_name.mkdir()
    picture = folder_name / "\u30c6\u30b9\u30c8 1.png"
    Image.fromarray(with_dot(noisy())).save(picture)
    folder, events = run(tmp_path, picture)
    view, report = view_and_report(folder)
    assert events[-1] == {"event": "done"}
    assert view["name"] == "\u30c6\u30b9\u30c8 1.png" and report["source"] == str(picture)


@pytest.mark.parametrize(
    ("array", "words"),
    [
        (np.zeros((4, 4, 4, 4), np.float32), "expected (H, W) or (H, W, C)"),
        (np.zeros((4, 4, 5), np.float32), "C from 1 to 4"),
        (np.zeros((0, 4), np.float32), "image has no pixels"),
    ],
)
def test_an_array_of_a_wrong_shape_gives_a_plain_message_and_no_report(tmp_path, array, words):
    np.save(tmp_path / "bad.npy", array)
    folder, events = run(tmp_path, tmp_path / "bad.npy")
    assert [e["event"] for e in events] == ["error"]
    assert events[0]["text"].startswith("The picture could not be read: ")
    assert words in events[0]["text"]
    assert not (folder / "report.json").exists()


def test_an_array_with_nan_and_infinity_is_measured_with_those_pixels_left_out(tmp_path):
    data = noisy().astype(np.float32) / 255
    data[3, 3], data[4, 4] = np.nan, np.inf
    np.save(tmp_path / "holes.npy", data)
    folder, events = run(tmp_path, tmp_path / "holes.npy")
    assert events[-1] == {"event": "done"}
    assert json.loads((folder / "report.json").read_text(encoding="utf-8"))["image"]["width"] == 128


def test_a_file_that_is_no_picture_gives_a_plain_message(tmp_path):
    (tmp_path / "text.png").write_text("not a picture")
    _, events = run(tmp_path, tmp_path / "text.png")
    assert events == [{"event": "error", "text": events[0]["text"]}]
    assert events[0]["text"].startswith("The picture could not be read: ")


def test_a_missing_true_picture_leaves_the_picture_up_and_gives_a_plain_message(tmp_path):
    Image.fromarray(with_dot(noisy())).save(tmp_path / "a.png")
    folder, events = run(tmp_path, tmp_path / "a.png", tmp_path / "gone.png")
    assert [e["event"] for e in events] == ["picture", "error"]
    assert events[1]["text"].startswith("The true picture could not be read: ")
    assert not (folder / "view.json").exists()
