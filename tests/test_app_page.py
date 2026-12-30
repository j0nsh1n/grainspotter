"""The page's own logic (page/app.js), run with Node against a page made of plain objects, and the
way a dropped file reaches the session. Nothing is drawn: drawing is checked by eye in the window.
"""

import json
import subprocess
import sys
import time
import types

import pytest
from test_app_zoom import NODE, PAGE, needs_node

HARNESS = """
const fs = require("fs"), vm = require("vm");
const elements = {};
const context2d = new Proxy({}, { get: () => () => ({}), set: () => true });
function element() {
  return { textContent: "", hidden: false, dataset: {}, classList: { add() {}, remove() {} },
    children: [], addEventListener() {}, setAttribute() {}, getContext: () => context2d,
    append(...c) { this.children.push(...c); }, replaceChildren(...c) { this.children = c; },
    querySelectorAll() { return this.children.filter((c) => c.className === "row"); },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }) };
}
const document = { documentElement: {}, addEventListener() {}, createElement: element,
  getElementById: (id) => (elements[id] ||= element()) };
const window = { addEventListener() {}, matchMedia: () => ({ addEventListener() {} }) };
const files = {}, waiting = {};
const fetched = async (url) => {
  if (waiting[url]) await new Promise((r) => (waiting[url] = r));
  return { blob: async () => url, json: async () => files[url] };
};
const sandbox = { window, document, console: { error() {} }, fetch: fetched,
  Zoom: require(process.argv[1] + "/zoom.js"),
  requestAnimationFrame: () => 1, getComputedStyle: () => ({ getPropertyValue: () => "" }),
  ResizeObserver: class { observe() {} },
  createImageBitmap: async (url) => {
    if (url.includes("broken")) throw new Error("cannot decode");
    return { width: 4, height: 3, close() {} };
  } };
vm.runInNewContext(fs.readFileSync(process.argv[1] + "/app.js", "utf8"), sandbox);
const page = window.grainspotter;
const get = document.getElementById;
const seen = () => ({ status: get("status-text").textContent, cancel: !get("cancel").hidden,
  overlay: get("overlay-text").textContent, notes: get("notes").textContent,
  rows: get("list").children.length });
const settle = () => new Promise((r) => setTimeout(r, 5));
(async () => {
  const out = [];
  for (const [what, value] of JSON.parse(process.argv[2])) {
    if (what === "hold") waiting[value] = true;
    else if (what === "release") waiting[value]();
    else if (what === "file") files[value[0]] = value[1];
    else page[what](value);
    await settle();
    out.push(seen());
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def page(*steps):
    done = subprocess.run(
        [NODE, "-e", HARNESS, str(PAGE), json.dumps(steps)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def snapshot(step, state, run=1, url=None, note=None, view=None):
    picture = url and {"url": url, "width": 4, "height": 3, "note": note}
    message = {"reading": "Measuring...", "stopped": "It was cancelled."}.get(state, "")
    return ("update", {
        "step": step, "run": run, "state": state, "message": message, "name": "a.png",
        "reference_name": None, "aligned": False, "picture": picture, "view": view,
    })  # fmt: skip


VIEW = {"notes": [], "groups": [{"title": None, "rows": [
    {"id": "noise", "title": "Noise", "word": "Value", "sign": "", "tone": "plain", "value": "4",
     "warnings": [], "sentence": "", "marks": None}]}]}  # fmt: skip


@needs_node
def test_a_snapshot_that_comes_late_does_not_put_the_page_back_to_measuring():
    *_, last = page(
        snapshot(1, "reading"), snapshot(3, "stopped"), snapshot(2, "reading", url="1.bmp")
    )
    assert last["status"] == "It was cancelled." and not last["cancel"]


@needs_node
def test_the_picture_of_an_old_run_is_not_shown_when_it_comes_late():
    *_, last = page(
        ("hold", "1.bmp"), snapshot(1, "reading", url="1.bmp", note="grey"),
        snapshot(2, "reading", run=2), ("release", "1.bmp"),
    )  # fmt: skip
    assert last["overlay"] == "Opening the picture..." and last["notes"] == ""


@needs_node
def test_a_picture_that_cannot_be_drawn_says_so_and_still_gets_its_readings():
    *_, last = page(
        ("file", ["v.json", VIEW]), snapshot(1, "reading", url="broken.bmp"),
        snapshot(2, "done", url="broken.bmp", view="v.json"),
    )  # fmt: skip
    assert last["overlay"] == "The window cannot draw this picture. It is still measured."
    assert last["rows"] == 1


@needs_node
def test_the_note_of_the_grey_copy_stays_as_long_as_the_copy_is_shown():
    shown, stopped, new = page(
        snapshot(1, "reading", url="1.bmp", note="Shown in grey."), snapshot(2, "stopped"),
        snapshot(3, "reading", run=2),
    )  # fmt: skip
    assert shown["notes"] == stopped["notes"] == "Shown in grey." and stopped["overlay"] == ""
    assert new["notes"] == ""


@needs_node
def test_a_message_is_shown_until_the_next_picture():
    _, said, new = page(
        snapshot(1, "stopped"), ("say", "Saved r.json."), snapshot(2, "reading", run=2)
    )
    assert said["status"] == "Saved r.json." and new["status"] == "Measuring..."


@pytest.mark.parametrize(
    "path",
    [
        r"C:\p\plain.png",
        r"C:\p\a%20b.png",
        r"C:\my%20pics\x.png",
        r"C:\p\50% #1 'q' & <b>.png",
        "C:\\p\\\u65e5\u672c \u00e9.png",
    ],
)
def test_a_dropped_file_keeps_its_exact_path_through_pywebview(monkeypatch, path):
    util = pytest.importorskip("webview.util")
    dom = pytest.importorskip("webview.dom")
    from noise_analyzer.app.window import DroppedPaths

    monkeypatch.setitem(dom._dnd_state, "paths", DroppedPaths())
    got = []
    target = types.SimpleNamespace(_event_handlers={"drop": [lambda e: got.append(e)]})
    window = types.SimpleNamespace(dom=types.SimpleNamespace(_elements={"stage": target}))

    def drop(name, where):
        dom._dnd_state["paths"] += where
        files = [{"name": name}]
        event = {"type": "drop", "dataTransfer": {"files": files}}
        util.js_bridge_call(
            window, "pywebviewEventHandler", {"event": event, "nodeId": "stage"}, "1"
        )
        end = time.monotonic() + 5
        while not got and time.monotonic() < end:
            time.sleep(0.005)
        return got.pop()["dataTransfer"]["files"][0].get("pywebviewFullPath")

    name = path.rsplit("\\", 1)[1]
    assert drop(name, [(name, path)]) == path
    # What an earlier drop left behind is not taken for a file of the same name.
    drop("other.png", [(name, "C:\\old\\" + name)])
    assert drop(name, [(name, path)]) == path


@pytest.mark.skipif(sys.platform != "win32", reason="the dialogs are Windows ones")
def test_the_file_dialogs_are_the_older_style_and_saving_asks_before_it_replaces():
    webview = pytest.importorskip("webview")
    from noise_analyzer.app.window import PICTURES, REPORTS, _windows_dialog

    ask_open = _windows_dialog(webview.FileDialog.OPEN, PICTURES, "")
    save = _windows_dialog(webview.FileDialog.SAVE, REPORTS, "report.json")

    assert not ask_open.AutoUpgradeEnabled and not save.AutoUpgradeEnabled
    assert "|*.png;*.jpg;" in ask_open.Filter and ask_open.Filter.endswith("|All files (*.*)|*.*")
    assert ask_open.CheckFileExists
    assert save.Filter == "JSON (*.json)|*.json"
    assert save.FileName == "report.json" and save.OverwritePrompt
