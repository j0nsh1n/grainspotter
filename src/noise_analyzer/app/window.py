"""The window: pywebview around the page, with the small API the page calls.

The page is served from the session folder by pywebview's own local server, next to the run
folders, so the picture and the view are plain files. Nothing is fetched from the web.
"""

import argparse
import json
import multiprocessing
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

from noise_analyzer.app.session import Session
from noise_analyzer.app.worker import Pool

PAGE = Path(__file__).parent / "page"
PICTURES = (
    "Pictures (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.webp;*.gif;*.ppm;*.pgm;*.npy)",
    "All files (*.*)",
)
REPORTS = ("JSON (*.json)",)
NO_PYWEBVIEW = "The window needs pywebview. Install Grainspotter with its extra `app`."
NO_PATH = "Windows gave no file for what was dropped. Use Open picture."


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

        path = _ask_file(self._window, webview.FileDialog.SAVE, REPORTS, "report.json")
        if path is None:
            return {"status": "cancelled", "message": ""}
        return self._session.save_report(path, overwrite=True)

    def _ask_open(self) -> str | None:
        import webview

        return _ask_file(self._window, webview.FileDialog.OPEN, PICTURES)


class DroppedPaths(list[tuple[str, str]]):
    """The names and paths of the last drop, percent-encoded.

    pywebview adds them here as they are and decodes percent signs when it takes them out, so the
    file `a%20b.png` would be lost or taken for `a b.png`. It also keeps what an earlier drop left.
    """

    def __iadd__(self, files: Any) -> "DroppedPaths":
        self[:] = [(quote(name), quote(path)) for name, path in files]
        return self


def _tell(text: str) -> None:
    """Says why no window opens; a program without a console has no stderr."""
    if sys.stderr is not None:
        print(text, file=sys.stderr)
    elif sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Grainspotter", 0)


def _ask_file(window: Any, kind: Any, types: tuple[str, ...], name: str = "") -> str | None:
    if sys.platform != "win32":
        return _first(window.create_file_dialog(kind, save_filename=name, file_types=types))
    from webview.platforms.winforms import WinForms

    dialog = _windows_dialog(kind, types, name)
    chosen = dialog.ShowDialog(window.native) == WinForms.DialogResult.OK
    return str(dialog.FileName) if chosen else None


def _windows_dialog(kind: Any, types: tuple[str, ...], name: str) -> Any:
    """The older style of the Windows file dialog, which pywebview has no setting for.

    On one PC the newer style never appeared, for this program and for a bare test script. The
    older one opened there in 0.4 s.
    """
    import webview
    from webview.platforms.winforms import WinForms

    save = kind == webview.FileDialog.SAVE
    dialog = WinForms.SaveFileDialog() if save else WinForms.OpenFileDialog()
    dialog.AutoUpgradeEnabled = False
    dialog.Filter = "|".join(f"{text}|{text[text.index('(') + 1 : -1]}" for text in types)
    dialog.InitialDirectory = str(Path.home())
    dialog.RestoreDirectory = True
    dialog.FileName = name
    return dialog


def _first(chosen: Any) -> str | None:
    if not chosen:
        return None
    return str(chosen if isinstance(chosen, str) else chosen[0])


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        prog="grainspotter-app", description="The Grainspotter window."
    )
    parser.add_argument("picture", nargs="*", help="a picture to open; only the first is opened")
    args = parser.parse_args(argv)

    try:
        import webview
    except ImportError:
        _tell(NO_PYWEBVIEW)
        return 1
    from webview.dom import DOMEventHandler, _dnd_state

    _dnd_state["paths"] = DroppedPaths()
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
            name = session.snapshot()["name"]
            window.set_title(f"{name} - Grainspotter" if name else "Grainspotter")
            window.evaluate_js(f"grainspotter.update({json.dumps(snapshot)})")

    session.notify = push

    def on_drop(event: dict[str, Any]) -> None:
        files = event["dataTransfer"].get("files", [])
        if not files:
            return
        if path := files[0].get("pywebviewFullPath"):
            session.open(path)
        else:
            window.evaluate_js(f"grainspotter.say({json.dumps(NO_PATH)})")

    def on_loaded() -> None:
        nonlocal loaded
        if loaded:
            return
        loaded = True
        window.dom.document.events.dragover += DOMEventHandler(lambda event: None, True, True)
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        if args.picture:
            session.open(args.picture[0])

    window.events.loaded += on_loaded
    pool.warm()
    try:
        webview.start(http_server=True)
    finally:
        session.close()
    return 0
