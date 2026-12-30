"""The window's session: runs, states, a killed or cancelled worker, files, the saved report.

Fake workers speak the worker protocol from threads, so the cases that need timing run in
milliseconds. A few tests start real worker processes (spawn) on small pictures.
"""

import hashlib
import json
import os
import queue
import signal
import stat
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from PIL import Image

from noise_analyzer import analyze_pairs, load_image
from noise_analyzer.app.session import CANCELLED_TEXT, CRASHED_TEXT, Session
from noise_analyzer.app.worker import BELOW_NORMAL_PRIORITY_CLASS, Pool, start_worker
from noise_analyzer.cli import main


class FakeHandle:
    """Answers a job with the (delay, event) pairs of `script`. `heed_kill` False makes it go on
    answering after it was killed, as a late answer of an old run would."""

    def __init__(self, script, heed_kill=True):
        self._script, self._heed_kill = script, heed_kill
        self._events = queue.Queue()
        self.killed = False
        self.pid = None

    def send(self, job):
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        for delay, event in self._script:
            time.sleep(delay)
            if self.killed and self._heed_kill:
                return
            self._events.put(event)

    def recv(self):
        event = self._events.get()
        if event is None:
            raise EOFError
        return event

    def kill(self):
        self.killed = True
        if self._heed_kill:
            self._events.put(None)

    def close(self):
        pass


def answer(delay=0.0, width=4, height=3):
    return [
        (
            delay,
            {
                "event": "picture",
                "file": "display.bmp",
                "width": width,
                "height": height,
                "note": None,
            },
        ),  # fmt: skip
        (delay, {"event": "done"}),
    ]


def session_of(tmp_path, *handles):
    handles = list(handles)
    states = []
    session = Session(
        Pool(lambda: handles.pop(0)), notify=lambda snapshot: states.append(snapshot), root=tmp_path
    )
    return session, states


def wait_for(session, state, timeout=10.0):
    end = time.monotonic() + timeout
    while session.snapshot()["state"] != state:
        assert time.monotonic() < end, f"state is {session.snapshot()['state']}, not {state}"
        time.sleep(0.01)
    return session.snapshot()


def test_a_worker_that_never_answers_leaves_the_picture_up_and_the_run_reading(tmp_path):
    never = FakeHandle([(0.0, answer()[0][1])] + [(60.0, {"event": "done"})])
    session, _ = session_of(tmp_path, never, FakeHandle([]))
    session.open("a.png")
    end = time.monotonic() + 5
    while session.snapshot()["picture"] is None:
        assert time.monotonic() < end
        time.sleep(0.01)
    time.sleep(0.2)
    shown = session.snapshot()
    assert shown["state"] == "reading" and shown["message"] == "Measuring..."
    assert shown["picture"]["url"] == "runs/1/display.bmp" and shown["view"] is None
    session.close()


def _never_answers(connection):
    connection.recv()
    time.sleep(60)


def test_a_worker_killed_from_outside_says_stopped_and_shows_no_readings(tmp_path):
    session = Session(Pool(lambda: start_worker(_never_answers)), root=tmp_path)
    session.open("a.png")
    handle = session._handle
    assert handle is not None and handle.pid is not None
    os.kill(handle.pid, signal.SIGTERM)
    stopped = wait_for(session, "stopped")
    assert stopped["message"] == CRASHED_TEXT
    assert stopped["picture"] is None and stopped["view"] is None
    session.close()


def test_a_cancelled_run_says_so_and_shows_no_readings(tmp_path):
    slow = FakeHandle(answer(delay=30.0))
    session, states = session_of(tmp_path, slow, FakeHandle([]))
    session.open("a.png")
    session.cancel()
    now = session.snapshot()
    assert slow.killed
    assert (now["state"], now["message"]) == ("stopped", CANCELLED_TEXT)
    assert now["picture"] is None and now["view"] is None
    assert states[-1]["state"] == "stopped"
    session.close()


def shown_then_silent():
    return FakeHandle([(0.0, answer()[0][1]), (60.0, {"event": "done"})])


def until_shown(session):
    end = time.monotonic() + 5
    while session.snapshot()["picture"] is None:
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.mark.parametrize("how", ["cancel", "crash"])
def test_a_run_that_stops_after_its_picture_came_holds_no_picture_and_no_readings(tmp_path, how):
    session, _ = session_of(tmp_path, shown_then_silent(), FakeHandle([]))
    session.open("a.png")
    until_shown(session)
    if how == "cancel":
        session.cancel()
    else:
        session._handle.kill()
    now = wait_for(session, "stopped")
    assert now["picture"] is None and now["view"] is None
    session.close()


def test_each_snapshot_has_a_higher_step_than_the_one_before(tmp_path):
    session, states = session_of(tmp_path, FakeHandle(answer()), FakeHandle([]))
    session.open("a.png")
    wait_for(session, "done")
    steps = {s["state"] if s["picture"] is None else s["state"] + "+": s["step"] for s in states}
    assert steps["reading"] < steps["reading+"] < steps["done+"] < session.snapshot()["step"]
    session.close()


def test_a_new_picture_drops_the_true_picture_and_the_tick_measures_a_pair_again(tmp_path):
    session, _ = session_of(tmp_path, *[FakeHandle(answer()) for _ in range(6)])
    session.open("a.png")
    session.set_aligned(True)
    assert session.snapshot()["run"] == 1, "one picture alone is not measured again"
    session.add_true_picture("t.png")
    session.set_aligned(False)
    now = session.snapshot()
    assert (now["run"], now["reference_name"], now["aligned"]) == (3, "t.png", False)
    session.open("b.png")
    assert session.snapshot()["reference_name"] is None
    session.close()


def test_the_answer_of_an_old_run_is_dropped_when_a_second_picture_comes(tmp_path):
    # Run 1 is answered after 0.6 s and does not heed the kill; run 2 after 0.1 s.
    first = FakeHandle(answer(0.3, width=9, height=9), heed_kill=False)
    second = FakeHandle(answer(0.05, width=4, height=3))
    session, states = session_of(tmp_path, first, second, FakeHandle([]))
    session.open("a.png")
    session.open("b.png")
    wait_for(session, "done")
    time.sleep(0.8)
    now = session.snapshot()
    assert first.killed
    assert now["run"] == 2 and now["name"] == "b.png"
    assert now["picture"] == {"url": "runs/2/display.bmp", "width": 4, "height": 3, "note": None}
    assert now["view"] == "runs/2/view.json"
    assert all(s["picture"] is None or s["picture"]["width"] != 9 for s in states)
    session.close()


def test_a_second_picture_clears_the_old_readings_at_once(tmp_path):
    session, _ = session_of(
        tmp_path, FakeHandle(answer()), FakeHandle(answer(30.0)), FakeHandle([])
    )
    session.open("a.png")
    wait_for(session, "done")
    session.open("b.png")
    now = session.snapshot()
    assert now["state"] == "reading" and now["picture"] is None and now["view"] is None
    session.close()


def test_the_session_folder_is_removed_on_close(tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    session = Session(Pool(lambda: FakeHandle([])), root=root)
    session.open("a.png")
    assert (root / "runs" / "1").is_dir()
    session.close()
    assert not root.exists()


def test_the_warm_worker_is_started_again_when_a_picture_takes_it(tmp_path):
    started = []

    def spawn():
        started.append(FakeHandle(answer()))
        return started[-1]

    session = Session(Pool(spawn), root=tmp_path)
    session.open("a.png")
    assert len(started) == 2
    session.open("b.png")
    assert len(started) == 3
    session.close()


# ---------- real workers on small pictures ----------


def ramp(shape=(160, 200), seed=3):
    x = np.linspace(40, 200, shape[1])[None, :] * np.ones((shape[0], 1))
    noise = np.random.default_rng(seed).normal(0, 4, shape)
    return np.clip(np.rint(x + noise), 0, 255).astype(np.uint8)


def listing(folder):
    return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in folder.iterdir())


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("made")
    picture, true = folder / "picture.png", folder / "true.png"
    Image.fromarray(ramp()).save(picture)
    Image.fromarray(ramp(seed=4)).save(true)
    Image.fromarray(ramp((80, 100))).save(folder / "small.png")
    return folder


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def real_session(tmp_path):
    return Session(Pool(start_worker), root=tmp_path / "s")


def test_a_run_never_writes_to_the_folder_of_the_picture_also_when_it_is_read_only(made, tmp_path):
    picture = made / "picture.png"
    picture.chmod(stat.S_IREAD)
    before = (digest(picture), listing(made))
    session = real_session(tmp_path)
    try:
        session.open(picture)
        wait_for(session, "done", 120)
        session.add_true_picture(made / "true.png")
        done = wait_for(session, "done", 120)
        assert done["reference_name"] == "true.png"
    finally:
        session.close()
        picture.chmod(stat.S_IWRITE | stat.S_IREAD)
    assert (digest(picture), listing(made)) == before


def test_the_saved_report_equals_what_the_command_writes_with_out(made, tmp_path):
    session = real_session(tmp_path)
    try:
        session.open(made / "picture.png")
        wait_for(session, "done", 120)
        saved = tmp_path / "saved.json"
        assert session.save_report(saved)["status"] == "saved"
    finally:
        session.close()
    written = tmp_path / "out.json"
    main([str(made / "picture.png"), "--out", str(written)])
    assert saved.read_bytes() == written.read_bytes()


def test_a_report_is_saved_to_a_name_with_spaces_and_non_english_letters(made, tmp_path):
    session = real_session(tmp_path)
    try:
        session.open(made / "small.png")
        wait_for(session, "done", 120)
        target = tmp_path / "\u00dcbung \u5199\u771f report.json"
        assert session.save_report(target)["status"] == "saved"
        assert json.loads(target.read_text(encoding="utf-8"))["schema"]
        again = session.save_report(target)
        assert again["status"] == "exists" and target.read_bytes()
        assert session.save_report(target, overwrite=True)["status"] == "saved"
    finally:
        session.close()


def test_saving_refuses_to_overwrite_the_picture_or_the_true_picture(made, tmp_path):
    session = real_session(tmp_path)
    try:
        session.open(made / "picture.png")
        wait_for(session, "done", 120)
        before = digest(made / "picture.png")
        refused = session.save_report(made / "picture.png", overwrite=True)
        assert refused["status"] == "refused" and digest(made / "picture.png") == before
        session.add_true_picture(made / "true.png")
        wait_for(session, "done", 120)
        true_before = digest(made / "true.png")
        assert session.save_report(made / "true.png", overwrite=True)["status"] == "refused"
        assert digest(made / "true.png") == true_before
    finally:
        session.close()


def test_there_is_no_report_to_save_before_a_run_is_done(tmp_path):
    session, _ = session_of(tmp_path)
    assert session.save_report(tmp_path / "x.json")["status"] == "error"
    session.close()


def test_a_true_picture_of_the_same_size_gives_the_comparison_of_analyze_pairs(made, tmp_path):
    session = real_session(tmp_path)
    try:
        session.open(made / "picture.png")
        wait_for(session, "done", 120)
        session.set_aligned(True)
        session.add_true_picture(made / "true.png")
        done = wait_for(session, "done", 120)
        report = json.loads(session.report_path().read_text(encoding="utf-8"))
        view = json.loads((session.folder(done["run"]) / "view.json").read_text(encoding="utf-8"))
    finally:
        session.close()
    pair = next(
        analyze_pairs(
            [(load_image(made / "picture.png"), load_image(made / "true.png"))], aligned=True
        )
    )
    assert report["comparison"] == json.loads(json.dumps(pair.report["comparison"]))
    assert [g["title"] for g in view["groups"]] == [None, "Against the true picture"]


def test_a_true_picture_of_another_size_gives_a_plain_message_and_no_readings(made, tmp_path):
    session = real_session(tmp_path)
    try:
        session.open(made / "picture.png")
        wait_for(session, "done", 120)
        session.add_true_picture(made / "small.png")
        failed = wait_for(session, "error", 120)
    finally:
        session.close()
    assert failed["view"] is None
    assert failed["message"].startswith("The true picture is 100 x 80 but the picture is 200 x 160")
    assert "reference" not in failed["message"]


# With a folder it sends a job of 12 megapixels and prints once the measuring has begun.
PARENT = """
import sys, time
from pathlib import Path
from noise_analyzer.app.worker import start_worker
if __name__ == "__main__":
    handle = start_worker()
    if sys.argv[1] != "waiting":
        folder = Path(sys.argv[1])
        handle.send({"picture": str(folder / "big.npy"), "reference": None, "aligned": False,
                     "folder": str(folder)})
        handle.recv()
    print(handle.pid, flush=True)
    time.sleep(60)
"""


def running(pid):
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
    ).stdout
    return str(pid) in out


@pytest.mark.skipif(sys.platform != "win32", reason="the process check uses tasklist")
@pytest.mark.parametrize("busy", [False, True])
def test_a_worker_ends_by_itself_when_the_window_process_dies(tmp_path, busy):
    if busy:
        np.save(tmp_path / "big.npy", np.random.default_rng(1).random((3000, 4000), np.float32))
    parent = subprocess.Popen(
        [sys.executable, "-I", "-c", PARENT, str(tmp_path) if busy else "waiting"],
        stdout=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
    )
    try:
        assert parent.stdout is not None
        pid = int(parent.stdout.readline())
        assert running(pid)
    finally:
        parent.kill()
        parent.wait()
    end = time.monotonic() + 15
    while running(pid) and time.monotonic() < end:
        time.sleep(0.25)
    assert not running(pid)
    assert not (tmp_path / "report.json").exists(), "it ended before it was done"


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows for the priority")
def test_a_worker_runs_below_normal_priority(tmp_path):
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetPriorityClass.argtypes = kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    worker = start_worker()
    worker.send({"picture": "none.png", "reference": None, "aligned": False, "folder": "."})
    process = kernel.OpenProcess(0x1000, False, worker.pid)
    worker.recv()
    priority = kernel.GetPriorityClass(process)
    kernel.CloseHandle(process)
    worker.kill()
    worker.close()
    assert priority == BELOW_NORMAL_PRIORITY_CLASS


def test_the_first_paint_of_the_picture_of_the_current_run_is_timed_once(tmp_path):
    session, _ = session_of(tmp_path, FakeHandle(answer()), FakeHandle(answer()), FakeHandle([]))
    session.open("a.png")
    session.open("b.png")
    session.painted(1)
    assert session.first_paint_seconds is None
    session.painted(2)
    first = session.first_paint_seconds
    assert first is not None and first > 0
    session.painted(2)
    assert session.first_paint_seconds == first
    session.close()
