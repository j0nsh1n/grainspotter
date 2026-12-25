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
    data = np.array([[[10, 20, 30], [40, 255, 0]]], dtype=np.uint8)  # 1 row, 2 pixels, 3 colours
    image = from_array(data)
    expected = hashlib.sha256(
        b"noise-analyzer.pixels/2\0"
        + struct.pack("<QQQ", 1, 2, 3)
        + b"u1\0srgb\0"
        + struct.pack("<d", 255.0)
        + bytes(2)  # no pixel is invalid
        + bytes([10, 20, 30, 40, 255, 0])
    ).hexdigest()
    assert pixel_sha256(image) == expected
    wide = np.array([[1000, 2000], [3000, 4000]], dtype=np.uint16)
    expected = hashlib.sha256(
        b"noise-analyzer.pixels/2\0"
        + struct.pack("<QQQ", 2, 2, 1)
        + b"u2\0srgb\0"
        + struct.pack("<d", 65535.0)
        + bytes(4)
        + wide.astype("<u2").tobytes()
    ).hexdigest()
    assert pixel_sha256(from_array(wide)) == expected
    for word in ("little-endian", "before colour is reduced", "sample type", "transfer"):
        assert word in PIXEL_HASH_COVERS, word


def _colours(seed=7, shape=(24, 30)):
    return np.random.default_rng(seed).integers(20, 200, (*shape, 3)).astype(np.uint8)


def test_two_colour_pictures_of_equal_brightness_have_different_pixel_hashes():
    from noise_analyzer.image import LUMA_WEIGHTS

    rgb = _colours().astype(np.float64) / 255
    weights = np.array(LUMA_WEIGHTS)
    other = rgb + 0.1 * np.array([0.7152, -0.2126, 0.0])  # perpendicular to the weights
    assert np.abs((other - rgb) @ weights).max() < 1e-15
    a, b = from_array(rgb), from_array(other)
    assert np.abs(a.luma - b.luma).max() < 1e-6  # the brightness is the same
    assert np.abs(rgb - other).max() > 0.07  # the colours are not
    assert a.pixels_sha256 != b.pixels_sha256
    # The same colours again, in the same order, hash alike.
    assert from_array(rgb.copy()).pixels_sha256 == a.pixels_sha256


def test_one_changed_colour_sample_changes_the_pixel_hash():
    data = _colours()
    base = pixel_sha256(from_array(data))
    for index in ((0, 0, 0), (5, 7, 1), (23, 29, 2)):
        changed = data.copy()
        changed[index] ^= 1
        assert pixel_sha256(from_array(changed)) != base, index
    swapped = data[:, :, ::-1].copy()
    assert pixel_sha256(from_array(swapped)) != base  # channels in another order


def test_the_same_samples_under_another_colour_space_or_full_scale_hash_differently():
    data = _colours()
    srgb = pixel_sha256(from_array(data, transfer="srgb"))
    assert pixel_sha256(from_array(data, transfer="linear")) != srgb
    assert pixel_sha256(from_array(data, transfer=None)) == srgb  # 8-bit files are taken as sRGB
    assert pixel_sha256(from_array(data, white=300.0)) != srgb
    floats = np.random.default_rng(1).random((6, 6, 3)).astype(np.float32)
    assert pixel_sha256(from_array(floats)) == pixel_sha256(from_array(floats, transfer="linear"))
    assert pixel_sha256(from_array(floats, transfer="srgb")) != pixel_sha256(from_array(floats))
    # The same numbers in another sample type are another picture.
    assert pixel_sha256(from_array(floats.astype(np.float64))) != pixel_sha256(from_array(floats))


def test_alpha_counts_only_as_the_analyzer_uses_it_and_colour_files_agree_across_formats(
    tmp_path,
):
    rgb = _colours(3, (16, 20))
    opaque = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    half = opaque.copy()
    half[:, :, 3] = 200  # the analyzer only asks whether alpha is 0
    clear = opaque.copy()
    clear[2, 2, 3] = 0
    assert pixel_sha256(from_array(opaque)) == pixel_sha256(from_array(half))
    assert pixel_sha256(from_array(clear)) != pixel_sha256(from_array(opaque))
    assert pixel_sha256(from_array(opaque)) == pixel_sha256(from_array(rgb))
    Image.fromarray(rgb).save(tmp_path / "c.png")
    np.save(tmp_path / "c.npy", rgb)
    wide = np.random.default_rng(4).integers(0, 65536, (9, 11, 3)).astype(np.uint16)
    write_png16(tmp_path / "w.png", wide)
    np.save(tmp_path / "w.npy", wide)
    np.save(tmp_path / "w_be.npy", wide.astype(">u2"))
    assert pixel_sha256(load_image(tmp_path / "c.png")) == pixel_sha256(
        load_image(tmp_path / "c.npy")
    )
    assert pixel_sha256(load_image(tmp_path / "c.npy")) == pixel_sha256(from_array(rgb))
    wides = {pixel_sha256(load_image(tmp_path / n)) for n in ("w.png", "w.npy", "w_be.npy")}
    assert len(wides) == 1


def test_the_pixel_hash_is_taken_while_loading_without_a_second_copy_of_the_array():
    import tracemalloc

    from noise_analyzer.image import _HASH_BLOCK, _hash_pixels

    data = np.random.default_rng(2).integers(0, 65536, (2400, 1000, 3)).astype(">u2")  # 14 MB
    invalid = np.zeros(data.shape[:2], bool)
    tracemalloc.start()
    digest = _hash_pixels(data, invalid, "u2", "srgb", 65535.0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # The big-endian samples are turned a block of rows at a time, not all at once.
    assert peak < 1.5 * _HASH_BLOCK and peak < data.nbytes / 3
    assert digest == _hash_pixels(data.astype("<u2"), invalid, "u2", "srgb", 65535.0)
    image = from_array(data.astype("<u2"))
    assert image.pixels_sha256 and not any(
        isinstance(v, np.ndarray) and v.ndim == 3 for v in vars(image).values()
    )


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


def test_the_hash_does_not_depend_on_how_many_rows_go_in_at_a_time_and_sees_every_row(
    monkeypatch,
):
    from noise_analyzer import image as image_module

    data = _colours(9, (40, 17))
    whole = pixel_sha256(from_array(data))
    monkeypatch.setattr(image_module, "_HASH_BLOCK", 3 * 17 * 5)  # five rows at a time
    assert pixel_sha256(from_array(data)) == whole
    monkeypatch.setattr(image_module, "_HASH_BLOCK", 1)  # one row at a time
    assert pixel_sha256(from_array(data)) == whole
    for row in (0, 4, 5, 39):
        changed = data.copy()
        changed[row, 16, 2] ^= 1
        assert pixel_sha256(from_array(changed)) != whole, row
