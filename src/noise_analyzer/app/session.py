"""What the window holds: the picture, the true picture, the state of the run and its files.

The page is only a view of `snapshot()`. Each picture starts a run with a number; a worker answers
for one run, and an answer of an older run is dropped. The only folder written to is the session
folder in the system temp folder (one folder per run); the picture and the true picture are only
read.
"""

import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from noise_analyzer.app.worker import REPORT_FILE, VIEW_FILE, Handle, Pool

EMPTY, READING, DONE, STOPPED, ERROR = "empty", "reading", "done", "stopped", "error"
EMPTY_TEXT = "Drop a picture here, or press Open picture."
CRASHED_TEXT = "The measuring stopped before it finished. No readings are shown."
CANCELLED_TEXT = "Measuring was cancelled. No readings are shown."
RUNS = "runs"


class Session:
    def __init__(
        self,
        pool: Pool,
        notify: Callable[[dict[str, Any]], None] = lambda snapshot: None,
        root: Path | None = None,
    ):
        self.root = Path(tempfile.mkdtemp(prefix="grainspotter-")) if root is None else root
        self._pool = pool
        self.notify = notify
        self._lock = threading.RLock()
        self._run = 0
        self._step = 0
        self._handle: Handle | None = None
        self._state = EMPTY
        self._message = EMPTY_TEXT
        self._picture: Path | None = None
        self._reference: Path | None = None
        self._aligned = False
        self._shown: dict[str, Any] | None = None
        self._view = False
        self._opened_at = 0.0
        self.first_paint_seconds: float | None = None

    def folder(self, run: int) -> Path:
        return self.root / RUNS / str(run)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict[str, Any]:
        """Snapshots are sent from several threads and may overtake each other, so each has a
        higher `step` than the one before and the page drops one that comes late."""
        self._step += 1
        return {
            "step": self._step,
            "run": self._run,
            "state": self._state,
            "message": self._message,
            "name": None if self._picture is None else self._picture.name,
            "reference_name": None if self._reference is None else self._reference.name,
            "aligned": self._aligned,
            "picture": self._shown,
            "view": f"{RUNS}/{self._run}/{VIEW_FILE}" if self._view else None,
        }

    def open(self, picture: str | Path) -> None:
        """A new picture: the true picture of the old one is dropped."""
        self._start(Path(picture), None)

    def add_true_picture(self, reference: str | Path) -> None:
        with self._lock:
            picture = self._picture
        if picture is not None:
            self._start(picture, Path(reference))

    def set_aligned(self, aligned: bool) -> None:
        """Says that the two pictures lie on each other; it measures again when there is a pair."""
        with self._lock:
            self._aligned = aligned
            picture, reference = self._picture, self._reference
        if picture is not None and reference is not None:
            self._start(picture, reference)

    def cancel(self) -> None:
        with self._lock:
            if self._state != READING:
                return
            self._stop(STOPPED, CANCELLED_TEXT)
            snapshot = self._snapshot()
        self.notify(snapshot)

    def painted(self, run: int) -> None:
        """The page says that the picture of `run` is on the screen."""
        with self._lock:
            if run == self._run and self.first_paint_seconds is None:
                self.first_paint_seconds = time.perf_counter() - self._opened_at

    def report_path(self) -> Path | None:
        with self._lock:
            return self.folder(self._run) / REPORT_FILE if self._state == DONE else None

    def save_report(self, destination: str | Path, overwrite: bool = False) -> dict[str, str]:
        """Copies the bytes of `report.json` to `destination`. It never overwrites the picture or
        the true picture, and asks first (`status` "exists") for a name that is taken."""
        source = self.report_path()
        if source is None:
            return {"status": "error", "message": "There is no report to save."}
        target = Path(destination)
        for kept in (self._picture, self._reference):
            if kept is not None and _same_file(target, kept):
                return {"status": "refused", "message": f"{kept.name} is a picture; it was kept."}
        if target.exists() and not overwrite:
            return {"status": "exists", "message": f"{target.name} exists already."}
        try:
            shutil.copyfile(source, target)
        except OSError as exc:
            return {"status": "error", "message": f"The report was not saved: {exc.strerror}"}
        return {"status": "saved", "message": f"Saved {target.name}."}

    def close(self) -> None:
        with self._lock:
            self._run += 1
            self._drop_handle()
        self._pool.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def _start(self, picture: Path, reference: Path | None) -> None:
        with self._lock:
            self._drop_handle()
            self._run += 1
            run = self._run
            folder = self.folder(run)
            folder.mkdir(parents=True)
            shutil.rmtree(self.folder(run - 2), ignore_errors=True)
            self._opened_at, self.first_paint_seconds = time.perf_counter(), None
            self._picture, self._reference = picture, reference
            self._state, self._message = READING, "Measuring..."
            self._shown, self._view = None, False
            handle = self._handle = self._pool.take()
            job = {
                "picture": str(picture),
                "reference": None if reference is None else str(reference),
                "aligned": self._aligned,
                "folder": str(folder),
            }
            try:
                handle.send(job)
            except OSError:
                self._stop(STOPPED, CRASHED_TEXT)
            snapshot = self._snapshot()
        if snapshot["state"] == READING:
            threading.Thread(target=self._listen, args=(run, handle), daemon=True).start()
        self.notify(snapshot)
        self._pool.warm()

    def _drop_handle(self) -> None:
        if self._handle is not None:
            self._handle.kill()
            self._handle = None

    def _stop(self, state: str, message: str) -> None:
        self._drop_handle()
        self._state, self._message = state, message
        self._shown, self._view = None, False

    def _listen(self, run: int, handle: Handle) -> None:
        try:
            while self._apply(run, handle.recv()):
                pass
        except (EOFError, OSError):
            with self._lock:
                crashed = run == self._run and self._state == READING
                if crashed:
                    self._stop(STOPPED, CRASHED_TEXT)
                snapshot = self._snapshot()
            if crashed:
                self.notify(snapshot)
        finally:
            handle.close()

    def _apply(self, run: int, event: dict[str, Any]) -> bool:
        """Takes one message of a worker; False when it was the last one or the run is old."""
        with self._lock:
            if run != self._run:
                return False
            kind = event["event"]
            if kind == "picture":
                self._shown = {
                    "url": f"{RUNS}/{run}/{event['file']}",
                    "width": event["width"],
                    "height": event["height"],
                    "note": event["note"],
                }
            elif kind == "done":
                self._state, self._message, self._view = DONE, "", True
            elif kind == "error":
                self._state, self._message = ERROR, event["text"]
            snapshot = self._snapshot()
        self.notify(snapshot)
        return kind == "picture"


def _same_file(target: Path, kept: Path) -> bool:
    if target.exists() and kept.exists():
        return os.path.samefile(target, kept)
    return target.resolve() == kept.resolve()
