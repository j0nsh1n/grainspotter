"""SHA-256 of each input: of the file's bytes, and of the pixels as the analyzer used them."""

import hashlib
import json
import struct

import numpy as np
from PIL import Image
from test_png16 import picture
from test_png16 import write as write_png16

from noise_analyzer import from_array, load_image
from noise_analyzer.cli import main
from noise_analyzer.compare import compare_all, comparison_block
from noise_analyzer.image import PIXEL_HASH_COVERS, pixel_sha256, sha256_file
from noise_analyzer.report import build_report

# The standard's test vectors (FIPS 180-4): the empty message and "abc".
EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_the_byte_hash_matches_the_standards_vectors(tmp_path):
    for content, expected in ((b"", EMPTY), (b"abc", ABC)):
        path = tmp_path / "v.bin"
        path.write_bytes(content)
        assert sha256_file(path) == expected
    big = tmp_path / "big.bin"
    big.write_bytes(bytes(range(256)) * 40_000)  # more than one read of the file
    assert sha256_file(big) == hashlib.sha256(bytes(range(256)) * 40_000).hexdigest()


def _eight_bit(seed=1, shape=(6, 5)):
    return np.random.default_rng(seed).integers(0, 256, shape).astype(np.uint8)


def test_the_pixel_hash_is_what_the_description_says_and_nothing_else():
    data = np.array([[10, 20, 30], [40, 255, 0]], dtype=np.uint8)
    image = from_array(data)
    expected = hashlib.sha256(
        b"noise-analyzer.pixels/1\0"
        + struct.pack("<QQ", 2, 3)
        + np.array([[10, 20, 30], [40, 255, 0]], dtype="<f4").tobytes()
        + bytes(6)  # no pixel is invalid
        + struct.pack("<d", 255.0)
    ).hexdigest()
    assert pixel_sha256(image) == expected
    assert "little-endian" in PIXEL_HASH_COVERS and "float32" in PIXEL_HASH_COVERS


def test_the_pixel_hash_sees_the_values_the_shape_the_invalid_mask_and_the_full_scale():
    data = _eight_bit()
    base = pixel_sha256(from_array(data))
    changed = data.copy()
    changed[2, 3] ^= 1
    assert pixel_sha256(from_array(changed)) != base
    assert pixel_sha256(from_array(data.reshape(5, 6))) != base  # the same bytes, another shape
    assert pixel_sha256(from_array(data, white=300.0)) != base
    rgba = np.dstack([np.repeat(data[:, :, None], 3, axis=2), np.full(data.shape, 255, np.uint8)])
    clear = rgba.copy()
    clear[1, 1, 3] = 0  # one fully transparent pixel is invalid
    assert pixel_sha256(from_array(clear)) != pixel_sha256(from_array(rgba))


def test_the_same_picture_saved_as_png_and_npy_has_one_pixel_hash_and_two_file_hashes(tmp_path):
    data = _eight_bit(2, (16, 24))
    Image.fromarray(data).save(tmp_path / "a.png")
    np.save(tmp_path / "a.npy", data)
    a, b = load_image(tmp_path / "a.png"), load_image(tmp_path / "a.npy")
    assert pixel_sha256(a) == pixel_sha256(b) == pixel_sha256(from_array(data))
    assert a.file_sha256 == hashlib.sha256((tmp_path / "a.png").read_bytes()).hexdigest()
    assert b.file_sha256 == hashlib.sha256((tmp_path / "a.npy").read_bytes()).hexdigest()
    assert a.file_sha256 != b.file_sha256
    assert from_array(data).file_sha256 is None


def test_a_16_bit_png_read_by_our_reader_and_a_big_endian_npy_give_one_pixel_hash(tmp_path):
    pixels = picture(9, 11, 3, 4)
    write_png16(tmp_path / "w.png", pixels)
    np.save(tmp_path / "w.npy", pixels)
    np.save(tmp_path / "w_be.npy", pixels.astype(">u2"))
    hashes = {pixel_sha256(load_image(tmp_path / n)) for n in ("w.png", "w.npy", "w_be.npy")}
    assert len(hashes) == 1


def test_the_report_names_the_input_and_the_reference_by_both_hashes(tmp_path):
    x = _eight_bit(3, (64, 64))
    Image.fromarray(x).save(tmp_path / "x.png")
    np.save(tmp_path / "y.npy", np.clip(x.astype(int) + 1, 0, 255).astype(np.uint8))
    a, b = load_image(tmp_path / "y.npy"), load_image(tmp_path / "x.png")
    report = build_report(a, [], comparison_block(b, compare_all(a, b).results))
    for block, image in ((report["image"], a), (report["comparison"]["reference"], b)):
        assert block["sha256_file"] == image.file_sha256
        assert block["sha256_pixels"] == pixel_sha256(image)
        assert block["sha256_pixels_covers"] == PIXEL_HASH_COVERS
    assert report["image"]["sha256_pixels"] != report["comparison"]["reference"]["sha256_pixels"]
    array_report = build_report(from_array(x), [])
    assert array_report["image"]["sha256_file"] is None
    assert array_report["image"]["sha256_pixels"] == pixel_sha256(from_array(x))


def test_the_command_writes_the_hashes_to_the_report(tmp_path):
    x = _eight_bit(5, (64, 64))
    Image.fromarray(x).save(tmp_path / "x.png")
    out = tmp_path / "r.json"
    assert main([str(tmp_path / "x.png"), "--out", str(out)]) == 0
    block = json.loads(out.read_text())["image"]
    assert block["sha256_file"] == hashlib.sha256((tmp_path / "x.png").read_bytes()).hexdigest()
    assert block["sha256_pixels"] == pixel_sha256(from_array(x))
