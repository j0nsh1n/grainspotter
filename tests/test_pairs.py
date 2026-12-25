"""Many pictures in memory: one report per pair, in order, no files, one pair at a time."""

import json
import sys
import threading
import tracemalloc

import numpy as np
from PIL import Image
from test_compare import noisy, scene

from noise_analyzer import PairReport, analyze_pairs, from_array
from noise_analyzer.cli import main
from noise_analyzer.localmap import local_noise_block
from noise_analyzer.report import analyze_all


def _pair(seed, shape=(128, 128), sigma=3):
    x = scene(shape, seed=seed)
    return (
        np.clip(np.rint(noisy(x, sigma, seed) * 255), 1, 254).astype(np.uint8),
        np.clip(np.rint(x * 255), 1, 254).astype(np.uint8),
    )


def _strip(report):
    """The report without what names its inputs: labels of arrays and files differ."""
    out = json.loads(json.dumps(report))
    for block in (out["image"], out.get("comparison", {}).get("reference", {})):
        for key in ("source", "sha256_file"):
            block.pop(key, None)
    out.pop("source", None)
    return out


def test_the_reports_come_in_order_and_equal_the_ones_the_command_writes(tmp_path):
    pairs = [_pair(1), _pair(2, sigma=6), (_pair(3)[0], None)]
    got = list(analyze_pairs(pairs))
    assert [g.index for g in got] == [0, 1, 2] and all(g.error is None for g in got)
    for k, (test, reference) in enumerate(pairs):
        Image.fromarray(test).save(tmp_path / "t.png")
        argv = [str(tmp_path / "t.png"), "--out", str(tmp_path / "r.json")]
        if reference is not None:
            Image.fromarray(reference).save(tmp_path / "r.png")
            argv += ["--reference", str(tmp_path / "r.png")]
        assert main(argv) == 0
        single = json.loads((tmp_path / "r.json").read_text())
        assert _strip(got[k].report) == _strip(single), k
    assert "comparison" not in got[2].report and "comparison" in got[0].report
    assert got[0].report["comparison"]["difference_map"] is not None


def test_the_values_equal_those_of_the_single_calls_exactly_for_arrays_and_loaded_pictures():
    from noise_analyzer import build_report
    from noise_analyzer.compare import compare_all, comparison_block, map_block

    test, reference = _pair(4)
    image, other = from_array(test, source="pair 0 test"), from_array(reference, source="x")
    compared = compare_all(image, other)
    block = comparison_block(
        other,
        compared.results,
        compared.curve,
        map_block(compared.difference_map, compared.pair),
    )
    results, local, *_ = analyze_all(image)
    single = build_report(image, results, block, local_noise_block(local, image))
    for pair in ((test, reference), (image, other)):
        (got,) = analyze_pairs([pair])
        assert got.report["results"] == single["results"]
        assert got.report["local_noise_map"] == single["local_noise_map"]
        assert got.report["comparison"]["results"] == single["comparison"]["results"]
        assert got.report["comparison"]["difference_map"] == single["comparison"]["difference_map"]
        assert got.report["comparison"]["detail_curve"] == single["comparison"]["detail_curve"]


def test_transfer_and_white_apply_to_arrays_as_the_options_do_to_files():
    from noise_analyzer import build_report

    data = np.random.default_rng(2).integers(0, 4096, (96, 96)).astype(np.uint16)
    (a,) = analyze_pairs([(data, None)], white=4095.0, transfer="linear")
    image = from_array(data, white=4095.0, transfer="linear")
    assert a.report["image"]["white"] == 4095.0 and a.report["image"]["transfer"] == "linear"
    assert a.report["results"] == build_report(image, analyze_all(image)[0])["results"]
    (default,) = analyze_pairs([(data, None)])
    assert default.report["image"]["white"] == 65535.0


def test_a_pair_that_cannot_be_read_gives_an_error_entry_and_the_rest_go_on():
    good = _pair(5)
    other_size = _pair(6, shape=(96, 96))
    pairs = [
        good,
        (good[0], other_size[1]),  # sizes differ
        ("not a picture", good[1]),
        (good[0], np.zeros((3, 3, 7))),  # channels out of range
        (None, None),
        good[0],  # not a pair
        5,  # not even iterable
        (np.array([[1, 2], [3]], dtype=object), None),
        _pair(7),
    ]
    got = list(analyze_pairs(pairs))
    assert [g.index for g in got] == list(range(9))
    assert [g.error is None for g in got] == [True] + [False] * 7 + [True]
    assert "same size" in (got[1].error or "")
    assert all(g.report is None for g in got[1:8])
    assert all(isinstance(g.error, str) and g.error for g in got[1:8])
    # The good ones are untouched by the bad ones around them.
    assert got[0].report["results"] == next(iter(analyze_pairs([good]))).report["results"]
    assert got[8].report["results"] == next(iter(analyze_pairs([_pair(7)]))).report["results"]
    json.dumps([g.to_dict() for g in got], allow_nan=False)


def test_an_empty_iterable_gives_nothing_and_a_pair_report_is_plain_data():
    assert list(analyze_pairs([])) == []
    assert isinstance(next(iter(analyze_pairs([_pair(1)]))), PairReport)


def test_the_next_pair_is_taken_only_when_the_last_report_has_been_handed_over():
    taken = []

    def source():
        for k in range(4):
            taken.append(k)
            yield _pair(k + 1)

    seen = []
    for got in analyze_pairs(source()):
        seen.append((got.index, len(taken)))
    assert seen == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_memory_holds_one_pair_not_all_of_them():
    x = scene((256, 256), seed=1)
    y = noisy(x, 3, 1)

    def peak(count):
        tracemalloc.start()
        try:
            for got in analyze_pairs((y.copy(), x.copy()) for _ in range(count)):
                assert got.error is None
                del got
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak(1)  # first calls import and cache things
    one, many = peak(1), peak(8)
    # Seven more pairs add 0.02 MiB here; holding them all would add 7 MiB (1 MiB a pair).
    assert many - one < 0.5 * (x.nbytes + y.nbytes), (one, many)


def test_no_file_is_opened_no_process_or_thread_is_started(monkeypatch):
    events = []
    recording = []

    def hook(event, args):
        if recording and (
            event in {"open", "subprocess.Popen", "os.system", "os.fork", "os.posix_spawn"}
            or event.startswith(("os.exec", "os.spawn", "shutil.", "os.remove", "os.mkdir"))
        ):
            events.append((event, args[:1]))

    list(analyze_pairs([_pair(1)]))  # imports and caches happen here
    sys.addaudithook(hook)
    threads = threading.active_count()
    started = []
    original = threading.Thread.start
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda self, *a, **k: started.append(self) or original(self, *a, **k),
    )
    recording.append(True)
    try:
        got = list(analyze_pairs([_pair(2), (_pair(3)[0], None), ("bad", None)]))
    finally:
        recording.clear()
    assert [g.error is None for g in got] == [True, True, False]
    assert events == [] and started == [] and threading.active_count() == threads
