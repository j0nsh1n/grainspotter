"""The miss-rate tool: its arithmetic and its verdicts, on a small pack made here."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "miss_rate.py"
spec = importlib.util.spec_from_file_location("miss_rate", TOOL)
miss_rate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(miss_rate)

LUMA_GAIN = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)


def still(pack, name, picture, sigma_8bit, bits=None):
    """One still in the layout of gtbench.manifest/1, with the fields the tool reads."""
    folder = pack / "stills" / name
    folder.mkdir(parents=True)
    np.save(folder / "degraded.npy", picture.astype(np.float32))
    steps = [
        {"index": 0, "op": {"name": "to_srgb"}, "truth": {}},
        {"index": 1, "op": {"sigma": sigma_8bit / 255}, "truth": {"sigma_8bit": sigma_8bit}},
    ]
    if bits:
        steps.append({"index": 2, "op": {"bits": bits}, "truth": {}})
    entry = {"path": f"stills/{name}/degraded.npy", "transfer": "srgb"}
    return {"id": name, "degraded": entry, "steps": steps}


def test_the_expected_reading_follows_from_the_planted_noise():
    # Independent channel noise shrinks by the root of the summed squared
    # brightness weights, 0.7496. Rounding to 8 bits first adds 1/12 of a
    # squared level to each channel.
    assert miss_rate.expected_reading(5 / 255, False, 3) == pytest.approx(5 * LUMA_GAIN / 255)
    with_rounding = math.sqrt(25 + 1 / 12) * LUMA_GAIN / 255
    assert miss_rate.expected_reading(5 / 255, True, 3) == pytest.approx(with_rounding)
    assert miss_rate.expected_reading(5 / 255, True, 1) == pytest.approx(
        math.sqrt(25 + 1 / 12) / 255
    )


def test_each_still_gets_the_right_verdict(tmp_path, capsys):
    rng = np.random.default_rng(1)
    shape = (256, 256, 3)
    plain = 0.5 + 5 / 255 * rng.standard_normal(shape)
    rounded = np.rint((0.5 + 5 / 255 * rng.standard_normal(shape)) * 255) / 255
    flat_part = 0.5 + 5 / 255 * rng.standard_normal(shape)
    flat_part[:, :64] = 0.5
    stills = [
        still(tmp_path, "plain", plain, 5),
        still(tmp_path, "rounded", rounded, 5, bits=8),
        # The manifest claims twice the noise that is there. Every check
        # passes and the reading is 50% off, which is a miss.
        still(tmp_path, "mislabelled", plain, 10),
        # A quarter of the picture is flat, so the reading is low and a check fails.
        still(tmp_path, "flat-part", flat_part, 5),
    ]
    manifest = {"schema": "gtbench.manifest/1", "stills": stills}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rows = {row.still: row for row in miss_rate.measure(tmp_path)}
    assert [rows[name].verdict for name in ("plain", "rounded", "mislabelled", "flat-part")] == [
        "right",
        "right",
        "miss",
        "caught",
    ]
    assert rows["mislabelled"].error == pytest.approx(-0.5, abs=0.03)
    assert "one_bell_curve" in rows["flat-part"].failed
    out = tmp_path / "rates.json"
    assert miss_rate.main([str(tmp_path), "--out", str(out)]) == 0
    assert "1 of 3" in capsys.readouterr().out
    assert json.loads(out.read_text())["totals"] == {"right": 2, "miss": 1, "lost": 0, "caught": 1}


def test_a_folder_that_is_not_a_pack_is_refused(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": "something else"}))
    with pytest.raises(ValueError, match="gtbench.manifest/1"):
        miss_rate.measure(tmp_path)
