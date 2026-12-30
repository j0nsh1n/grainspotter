"""The window: pywebview around the page, with the small API the page calls.

The page is served from the session folder by pywebview's own local server, next to the run
folders, so the picture and the view are plain files. Nothing is fetched from the web.
"""

import argparse
import json
import multiprocessing
import shutil
from pathlib import Path
from typing import Any

from noise_analyzer.app.session import Session
from noise_analyzer.app.worker import Pool

PAGE = Path(__file__).parent / "page"
PICTURES = (
    "Pictures (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.webp;*.gif;*.ppm;*.pgm;*.npy)",
    "All files (*.*)",
)


class Api:
    """What the page may call. It holds no public attribute but these methods."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._window: Any = None

    def bind(self, window: Any) -> None:
        self._window = window

    def state(self) -> dict[str, Any]:
        return self._session.snapshot()

    def painted(self, run: int) -> None:
        self._session.painted(run)

    def open_picture(self) -> None:
        if path := self._ask_open():
            self._session.open(path)

    def add_true_picture(self) -> None:
        if path := self._ask_open():
            self._session.add_true_picture(path)

    def set_aligned(self, aligned: bool) -> None:
        self._session.set_aligned(bool(aligned))

    def cancel(self) -> None:
        self._session.cancel()

    def save_report(self) -> dict[str, str]:
        """Asks for a name (the dialog asks before a name that exists is replaced), then copies."""
        import webview

        chosen = self._window.create_file_dialog(
            webview.FileDialog.SAVE, save_filename="report.json", file_types=("JSON (*.json)",)
        )
        path = _first(chosen)
        if path is None:
            return {"status": "cancelled", "message": ""}
        return self._session.save_report(path, overwrite=True)

    def _ask_open(self) -> str | None:
        import webview

        return _first(self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=PICTURES))


def _first(chosen: Any) -> str | None:
    if not chosen:
        return None
    return str(chosen if isinstance(chosen, str) else chosen[0])


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        prog="grainspotter-app", description="The Grainspotter window."
    )
    parser.add_argument("picture", nargs="?", help="a picture to open")
    args = parser.parse_args(argv)

    import webview
    from webview.dom import DOMEventHandler

    pool = Pool()
    session = Session(pool)
    shutil.copytree(PAGE, session.root, dirs_exist_ok=True)
    api = Api(session)
    window: Any = webview.create_window(
        "Grainspotter",
        str(session.root / "index.html"),
        js_api=api,
        width=1280,
        height=800,
        min_size=(900, 600),
    )
    api.bind(window)
    loaded = False

    def push(snapshot: dict[str, Any]) -> None:
        if loaded:
            window.evaluate_js(f"grainspotter.update({json.dumps(snapshot)})")

    session.notify = push

    def on_drop(event: dict[str, Any]) -> None:
        files = event["dataTransfer"].get("files", [])
        if files and files[0].get("pywebviewFullPath"):
            session.open(files[0]["pywebviewFullPath"])

    def on_loaded() -> None:
        nonlocal loaded
        if loaded:
            return
        loaded = True
        window.dom.document.events.dragover += DOMEventHandler(lambda event: None, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        if args.picture:
            session.open(args.picture)

    window.events.loaded += on_loaded
    pool.warm()
    try:
        webview.start(http_server=True)
    finally:
        session.close()
    return 0
