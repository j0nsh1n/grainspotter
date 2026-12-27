"""A pin on the value of every reading, kept beside its version.

THE STORED VALUES ARE A PIN, NOT A PROOF OF CORRECTNESS. They are what this code gave on a few
fixed pictures on the day the pin was made. The test only says that a reading has not moved
since, or that its version was raised when it did. Whether a reading is right is shown by the
other tests, which plant known values.

When a value moves by more than rounding and the version in readings.py stayed, this test
fails: raise the version, then write the pins again with `python tests/test_pins.py --write`
in the same commit. A raised version with old pins fails too, so the two cannot drift apart.

Tolerance: a value may differ by 1e-9 + 1e-6 times its size. Across 1, 2 and 8 threads for the
matrix library the readings on these pictures agree to 5.9e-8 of their size at worst (the
detail part of the noisy copy, a small difference of large sums). The only step whose order of
summing depends on the thread count is the single precision blur of the difference map; the
FFTs and sums everywhere else are float64 in a fixed order. The tolerance is 17 times the
worst move seen. A change of method, a constant or a rule moves values far more than 1e-6 of
their size.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from noise_analyzer import from_array
from noise_analyzer.compare import compare_all
from noise_analyzer.readings import READINGS
from noise_analyzer.report import analyze_all

PIN_FILE = Path(__file__).parent / "pins" / "readings.json"
ABSOLUTE, RELATIVE = 1e-9, 1e-6


def _scene(seed: int, shape=(128, 128)) -> np.ndarray:
    """Brightness near 0.5 with a 1/f spectrum, from a seed: fixed pictures to measure."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None])
    f[0, 0] = 1
    noise = np.random.default_rng(seed).standard_normal(shape)
    a = np.fft.ifft2(np.fft.fft2(noise) / f).real
    return 0.5 + 0.12 * (a - a.mean()) / a.std()


def _fourier_shift(a: np.ndarray, rows: float, columns: float) -> np.ndarray:
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fx * columns + fy * rows))).real


def _rectangles(seed: int, shape=(384, 512)) -> np.ndarray:
    """Straight-edged rectangles on grey, in both directions: edges for the ringing reading."""
    g = np.random.default_rng(seed)
    scene = np.full(shape, 0.4)
    for _ in range(14):
        top, left = g.integers(0, shape[0] - 40), g.integers(0, shape[1] - 40)
        scene[top : top + g.integers(60, 160), left : left + g.integers(60, 220)] += g.choice(
            [-1, 1]
        ) * g.uniform(0.15, 0.25)
    return scene


def _eight_bit(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values * 255), 1, 254).astype(np.uint8)


def pictures() -> dict[str, dict[str, np.ndarray]]:
    """Four (test, reference) pairs: a noisy copy, a blurred and moved copy, unrelated scenes, and
    rectangles cut at 0.2 cycles a pixel against the same blurred.

    A fourth picture has no reference: linear counts (gain 0.5, read noise 3) on a ramp, the one
    picture that gives a gain. Against a ramp the comparison's detail part is a difference of
    large sums that moves by 2e-5 of itself with the thread count, so it is not pinned."""
    x = _scene(11)
    rg = np.random.default_rng(12)
    blurred = _fourier_shift(x, -0.6, 1.3)
    f = np.hypot(np.fft.fftfreq(128)[:, None], np.fft.fftfreq(128)[None])
    blurred = np.fft.ifft2(np.fft.fft2(blurred) * np.exp(-2 * (np.pi * 0.8 * f) ** 2)).real
    f2 = np.hypot(np.fft.fftfreq(384)[:, None], np.fft.fftfreq(512)[None])
    boxes = _rectangles(15)
    cut = np.fft.ifft2(np.fft.fft2(boxes) * (f2 < 0.2)).real
    soft = np.fft.ifft2(np.fft.fft2(boxes) * np.exp(-2 * (np.pi * 1.2 * f2) ** 2)).real
    ramp = np.broadcast_to(np.linspace(20, 220, 256)[None, :], (256, 256))
    counts = np.random.default_rng(14)
    return {
        "noisy_copy": {
            "test": _eight_bit(x + 4 / 255 * rg.standard_normal(x.shape)),
            "reference": _eight_bit(x),
        },
        "blurred_and_moved": {
            "test": _eight_bit(0.9 * blurred + 0.02 + 2 / 255 * rg.standard_normal(x.shape)),
            "reference": _eight_bit(x),
        },
        "unrelated": {"test": _eight_bit(_scene(13)), "reference": _eight_bit(x)},
        "cut_edges": {
            "test": _eight_bit(cut + 0.8 / 255 * rg.standard_normal(cut.shape)),
            "reference": _eight_bit(soft + 0.8 / 255 * rg.standard_normal(soft.shape)),
        },
        "poisson_linear": {
            "test": 0.5 * counts.poisson(ramp / 0.5) + counts.normal(0, 3.0, ramp.shape),
        },
    }


def picture_hashes(pics) -> dict[str, str]:
    return {
        f"{pair}/{role}": hashlib.sha256(
            f"{a.dtype.str}{a.shape}".encode() + a.tobytes()
        ).hexdigest()
        for pair, both in pics.items()
        for role, a in both.items()
    }


def current() -> dict:
    """Every reading on every picture: its version and its value."""
    pics = pictures()
    readings: dict[str, dict] = {}
    for pair, both in pics.items():
        linear = both["test"].dtype.kind == "f" and pair == "poisson_linear"
        kind = {"transfer": "linear", "white": 255.0} if linear else {"transfer": "srgb"}
        test = from_array(both["test"], **kind)
        compared = []
        if "reference" in both:
            compared = compare_all(test, from_array(both["reference"], **kind)).results
        for r in [*analyze_all(test)[0], *compared]:
            readings[f"{pair}/{r.name}"] = {"version": r.version, "value": r.value}
    return {"pictures": picture_hashes(pics), "readings": readings}


def problems(pinned: dict, now: dict) -> list[str]:
    """What differs between the pin and the present, in words; empty when they agree."""
    found = []
    if pinned["pictures"] != now["pictures"]:
        found.append(
            "the fixed pictures themselves changed (the random generator?), so the pin says "
            "nothing: write the pins again"
        )
    for key in sorted(set(pinned["readings"]) | set(now["readings"])):
        if key not in pinned["readings"] or key not in now["readings"]:
            found.append(f"{key}: a reading was added or removed; write the pins again")
            continue
        old, new = pinned["readings"][key], now["readings"][key]
        if old["version"] != new["version"]:
            found.append(
                f"{key}: version {old['version']} is pinned, now {new['version']}: "
                "write the pins again"
            )
        if (old["value"] is None) != (new["value"] is None):
            moved = True
        elif old["value"] is None:
            moved = False
        else:
            moved = abs(new["value"] - old["value"]) > ABSOLUTE + RELATIVE * abs(old["value"])
        if moved and old["version"] == new["version"]:
            found.append(
                f"{key}: the value moved from {old['value']} to {new['value']} and the version "
                "stayed; raise it in readings.py, then write the pins again"
            )
    return found


def test_every_reading_keeps_its_pinned_value_unless_its_version_was_raised():
    pinned = json.loads(PIN_FILE.read_text())
    assert problems(pinned, current()) == []


def test_every_reading_the_analyzer_gives_has_a_version_in_the_table():
    now = current()["readings"]
    names = {key.split("/", 1)[1] for key in now}
    assert names == set(READINGS)
    assert all(
        isinstance(entry["version"], int) and entry["version"] >= 1 for entry in now.values()
    )


def _pin(value, version=1, key="pair/gain"):
    return {"pictures": {"a": "1"}, "readings": {key: {"version": version, "value": value}}}


def test_the_guard_flags_a_value_that_moved_with_the_same_version_and_nothing_else():
    base = _pin(2.0)
    assert problems(base, _pin(2.0)) == []
    assert problems(base, _pin(2.0 + 1e-8)) == []  # rounding
    assert problems(base, _pin(2.0 * (1 + 1e-5)))  # more than rounding
    assert problems(base, _pin(None))
    assert problems(_pin(None), _pin(None)) == []
    assert problems(_pin(0.0), _pin(1e-10)) == []
    assert problems(_pin(0.0), _pin(1e-7))
    # A raised version with a moved value still asks for the pins to be written again.
    assert "write the pins again" in " ".join(problems(base, _pin(3.0, version=2)))
    other = {"pictures": {"a": "2"}, "readings": base["readings"]}
    assert "pictures themselves" in " ".join(problems(base, other))


def test_a_reading_carries_the_version_of_its_own_name_in_the_table(monkeypatch):
    from noise_analyzer import Result
    from noise_analyzer.readings import Reading

    monkeypatch.setitem(READINGS, "gain", Reading(7, "judge", "a test entry only"))
    assert Result("gain", 1.0, "ratio").version == 7
    assert Result("gain", 1.0, "ratio").to_dict()["version"] == 7
    assert Result("offset", 0.0, "levels").version == 2
    assert Result("not_in_the_table", 0.0, "levels").version is None


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_pins.py --write")
    PIN_FILE.parent.mkdir(exist_ok=True)
    PIN_FILE.write_bytes((json.dumps(current(), indent=2, sort_keys=True) + "\n").encode())
    print(f"pins written to {PIN_FILE}")
