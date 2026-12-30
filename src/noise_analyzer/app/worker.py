"""One process per picture, so that a crash or a cancel cannot take the window down.

A worker is started with `multiprocessing` (spawn), which also works in a packed .exe that calls
`freeze_support`. One worker waits warm, with numpy and the library already imported, so that the
picture shows fast; once it has been given a job the next one is started. It runs below normal
priority, ends by itself when the window process dies, and is cancelled by killing it.

The child sends dicts over its pipe: `picture` (the display copy is written and its size is
known), `done` (report and view are written) or `error` (a plain sentence). A closed pipe means
the process is gone.
"""

import multiprocessing
import os
import sys
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection, wait
from typing import Any, Protocol

DISPLAY_FILE = "display.bmp"
REPORT_FILE = "report.json"
VIEW_FILE = "view.json"
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
PARENT_CHECK_SECONDS = 1.0


class Handle(Protocol):
    """What the window process holds of a worker; tests use a fake with the same shape."""

    @property
    def pid(self) -> int | None: ...
    def send(self, job: dict[str, Any]) -> None: ...
    def recv(self) -> dict[str, Any]: ...
    def kill(self) -> None: ...
    def close(self) -> None: ...


class ProcessHandle:
    def __init__(self, process: Any, connection: Any) -> None:
        self._process = process
        self._connection = connection

    @property
    def pid(self) -> int | None:
        return self._process.pid

    def send(self, job: dict[str, Any]) -> None:
        self._connection.send(job)

    def recv(self) -> dict[str, Any]:
        """The next message; EOFError or OSError when the process is gone.

        The process is watched as well as the pipe: a process killed while it starts leaves a
        copy of its end of the pipe open here, so the pipe alone would never say it is gone.
        """
        while not self._connection.poll():
            wait([self._connection, self._process.sentinel])
            if not (self._connection.poll() or self._process.is_alive()):
                raise EOFError
        return self._connection.recv()

    def kill(self) -> None:
        self._process.kill()

    def close(self) -> None:
        self._connection.close()
        self._process.join(timeout=5)


def start_worker(target: Callable[[Connection], None] | None = None) -> ProcessHandle:
    """Starts one worker process; `target` is for tests, the real one is `serve`."""
    context = multiprocessing.get_context("spawn")
    mine, theirs = context.Pipe()
    process = context.Process(target=target or serve, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    return ProcessHandle(process, mine)


class Pool:
    """Keeps one worker warm: `take` hands it out and the next one starts at once."""

    def __init__(self, spawn: Callable[[], Handle] = start_worker) -> None:
        self._spawn = spawn
        self._warm: Handle | None = None
        self._lock = threading.Lock()

    def warm(self) -> None:
        with self._lock:
            if self._warm is None:
                self._warm = self._spawn()

    def take(self) -> Handle:
        with self._lock:
            handle, self._warm = self._warm or self._spawn(), None
        return handle

    def close(self) -> None:
        with self._lock:
            handle, self._warm = self._warm, None
        if handle is not None:
            handle.kill()
            handle.close()


def _lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(5)


def _end_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        while parent.is_alive():
            parent.join(PARENT_CHECK_SECONDS)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def serve(connection: Connection) -> None:
    """The worker: waits for one job, runs it and ends."""
    _lower_priority()
    _end_with_parent()
    from noise_analyzer.app import job as jobs

    try:
        job = connection.recv()
    except EOFError:
        return
    jobs.run(job, connection.send)
