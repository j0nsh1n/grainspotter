"""What a worker does with one job: load, show, measure, write the report and the view.

This module imports numpy and the library, so only the worker process imports it. A job is a dict:
`picture` and `reference` (a path or None) and `aligned`, as for the command, and `folder`, the
run folder that everything is written into. `send` takes the messages of `worker`.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from noise_analyzer import WorkingImage, analyze_pairs, load_image, write_report
from noise_analyzer.app.words import DISPLAY_COPY_NOTE, plain_error, view_of
from noise_analyzer.app.worker import DISPLAY_FILE, REPORT_FILE, VIEW_FILE
from noise_analyzer.mapimage import grey_picture

READ_ERRORS = (OSError, ValueError, EOFError, Image.DecompressionBombError)


def write_display(image: WorkingImage, path: Path) -> str | None:
    """Writes the picture as the window shows it, from the pixels that were measured: the stored
    values of an 8-bit picture, else grey from the measured brightness (and the note that says
    so). A BMP: it is not compressed, so it is written in a few hundredths of a second and
    shown at once (a 3840 x 2160 PNG took 0.3 s to write at its fastest setting)."""
    if image.stored is not None:
        shown, note = image.stored, None
    else:
        shown, note = grey_picture(image.luma, image.white, image.transfer), DISPLAY_COPY_NOTE
    Image.fromarray(shown).save(path, format="BMP")
    return note


class ReadError(Exception):
    """A picture that could not be read, with the sentence to show."""


def _load(path: str, what: str) -> WorkingImage:
    try:
        return load_image(path)
    except READ_ERRORS as exc:
        raise ReadError(f"{what} could not be read: {exc}") from exc


def run(job: dict[str, Any], send: Callable[[dict[str, Any]], None]) -> None:
    folder = Path(job["folder"])
    try:
        image = _load(job["picture"], "The picture")
        note = write_display(image, folder / DISPLAY_FILE)
        send(
            {
                "event": "picture",
                "file": DISPLAY_FILE,
                "width": image.width,
                "height": image.height,
                "note": note,
            }
        )
        reference = (
            None if job["reference"] is None else _load(job["reference"], "The true picture")
        )
        (pair,) = analyze_pairs([(image, reference)], aligned=job["aligned"])
        if pair.report is None:
            send({"event": "error", "text": plain_error(pair.error or "no report was made")})
            return
        write_report(folder / REPORT_FILE, pair.report)
        view = view_of(pair.report, DISPLAY_FILE, note)
        (folder / VIEW_FILE).write_text(json.dumps(view), encoding="utf-8")
        send({"event": "done"})
    except ReadError as exc:
        send({"event": "error", "text": str(exc)})
    except MemoryError:
        send({"event": "error", "text": "There was not enough memory to measure this picture."})
