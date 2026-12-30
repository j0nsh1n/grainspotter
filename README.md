<img src="assets/icon.svg" width="64" height="64" alt="">

# Grainspotter

A command, a window and a Python library that measure noise and artifacts in a picture. Every reading comes with the
checks it passed or failed, so you can see when a number may be wrong.

It is meant for renders, upscaler output, photos and scientific images. It only reads pictures. It never changes one,
and it needs no network and no GPU.

## What it measures

From one picture:

- Noise level, by two methods that check each other.
- How the noise differs over the picture, and how it changes with brightness. For linear data it also gives gain and
  read noise.
- Pixels cut off at black or white, and whether neighbouring pixels share their noise.
- Stray pixels, which do not fit among their neighbours.
- Repeating stripes and waves, and the block grid that JPEG leaves.
- Banding, the visible steps in smooth areas.
- Ringing, the ripples and halos beside strong edges.

With a clean picture of the same size as a reference, it also reads:

- Shift, gain and offset between the two.
- Noise that was added, and fine detail that was lost.
- Stray pixels, patterns, banding and ringing that the reference does not have.

## Install

You need Python 3.12 or newer. With [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/j0nsh1n/grainspotter
cd grainspotter
uv sync
uv run grainspotter picture.png
```

Without uv, run `pip install .` in the cloned folder. The command is then `grainspotter`. NumPy and Pillow are the only
packages the command needs. The window also needs pywebview.

## Use it from the command line

```sh
grainspotter picture.png
grainspotter picture.png --out report.json --noise-map noise.png
grainspotter upscaled.png --reference original.png --aligned --map difference.png
```

`--aligned` says that the two pictures already lie on each other, as two renders at the same resolution do. Leave it out
when one may be shifted against the other. `grainspotter --help` lists every option, with the other pictures it can
write.

This is the start of the output for a made-up grey ramp with noise of 4 levels:

```text
noisy.png: 640 x 480, 8-bit, srgb (assumed)
  noise_level: 4.001 file units (scatter 0.017) [all checks passed]
  noise_level_second_opinion: 4.011 file units (scatter 0.0074) [all checks passed]
  clipped_fraction: 0 fraction [all checks passed]
  whiteness_ratio: 0.9948 ratio (scatter 0.0094) [all checks passed]
```

The brackets say one of four things:

- `all checks passed`: no check failed.
- `may be wrong`: a check failed that the number depends on.
- `could hide something`: the number stands, but a fault could be in the picture without showing.
- `not measured`: the picture gives no basis for the reading. The reason follows.

It reads the picture files that Pillow can open and NumPy `.npy` arrays. Integer files are taken as sRGB and float arrays
as linear. `--transfer` and `--white` change that.

## Use it in a window

On Windows 11 you can download the zip file from the [releases page](https://github.com/j0nsh1n/grainspotter/releases),
extract it and start `Grainspotter.exe`. It needs no Python. The program is not signed, so Windows may warn you the first
time you start it.

With Python, use these commands:

```sh
uv sync --extra app
uv run grainspotter-app
```

Drop a picture on the window or press Open picture. The readings appear beside it. Click a reading to read what it
means. For ringing, stray pixels, banding and noise it also marks the places on the picture. Add true picture opens a
reference to compare with. Save report writes the same file as `--out`. The mouse wheel zooms in to single pixels.

To make a folder with `Grainspotter.exe` that runs without Python, use this command. The result is in
`dist/Grainspotter`. Keep the files in that folder together. `THIRD-PARTY-LICENSES.txt` holds the licenses of the other
software in it.

```sh
uv run --extra app --group pack pyinstaller tools/grainspotter.spec
```

The window has only been tried on Windows 11.

## Use it from Python

The package is imported as `noise_analyzer`.

```python
from noise_analyzer import analyze, analyze_pairs, load_image

for result in analyze(load_image("noisy.png")):
    print(result.name, result.value, result.unit, result.checks_passed)

pairs = [(load_image("noisy.png"), load_image("clean.png"))]
for pair in analyze_pairs(pairs, aligned=True):
    if pair.error:
        print(pair.error)
    else:
        for reading in pair.report["comparison"]["results"]:
            print(reading["name"], reading["value"])
```

`analyze` gives the noise level, clipping and whiteness. `analyze_pairs` gives the full report, the same one that `--out`
writes. The second picture of a pair may be `None`. `from_array` turns a NumPy array into a picture for both.

## Limits

- "All checks passed" does not mean the picture has no faults, or that the number is certain. The report lists what each
  reading cannot see under `blind_spots`.
- Ringing is read only beside long, straight, strong edges. In a test on photos, about half of the cut-outs had too few
  of them and gave no reading.
- Ringing in photos is often missed. With ripples made by removing the waves finer than 3, 4 or 6 pixels, it was found in
  12 of 32, 18 of 33 and 21 of 33 photo cut-outs. The ringing of Lanczos resizing was not found in any of 35.
- With a reference, weak ripples can be missed while no check fails. The ones seen so far stayed under 0.7% of the
  height of the edge.
- Banding with steps of 1 level can be missed under grain, sometimes without a warning.
- In film grain and clouds the second noise reading is wrong without a warning in about one of three.
- Colour is not analyzed. The tool works on brightness.
- OpenEXR and camera raw files are not read. Of an animated file only the first frame is read. Transparency is ignored,
  and so is the rotation stored in a photo's EXIF data.
- A 3840 x 2160 picture takes about 6 seconds and a pair about 12 on the computer it was built on.
- This is version 0.1.0. Names and the report format may still change.

## The maths

[docs/math-walkthrough.html](docs/math-walkthrough.html) explains each formula step by step, with what it assumes and how
it fails. GitHub shows only the source of the page, so download it and open it in a browser. The page needs no network.

## Tests

```sh
uv run pytest
uv run ruff check
uv run ty check src
```

The tests make their own pictures with known faults planted in them, so there are no test picture files.

## How it was made

AI coding agents wrote the code, the tests and most of the documentation. The commits name three models: Claude Sonnet
5.5, Claude Opus 5.6 and Claude Fable 5.2. Jonathan Shin directed them and chose what the tool should measure, what its
warnings mean and what to build next.

The expected values in the tests come from the maths or from faults planted at a known size. Other agents reviewed the
changes. The repository has no record of a review by an outside expert, so check a reading yourself before you rely on
it.

## License

[MIT](LICENSE). That includes the Blender renders in the maths page, which were made for this project.
