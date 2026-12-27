# context.md: image-noise-analyzer

## Current State
- `main` (`7b5b45c`) holds the first wave, the mended faults, `--aligned`, the stated weakest wave, the
  fixes for enlarged pictures, ringing and banding. Branch `feat/ringing-photos` finds ringing in photos by its
  shape and mends `banding_added` under separate grain; it waits for the owner's word to go into `main`.
- One picture: noise level with a second reading beside it, clipping, whiteness, local noise map,
  noise against brightness, stray pixels, repeating patterns, block grid, banding, ringing.
- Two pictures: shift, gain, offset, added noise, detail per scale, difference map, added stray pixels, stray
  pixels the reference does not explain, added patterns and whether the reference has them too, added banding,
  added ringing.
- Nothing is pushed; there is no remote. No work is half done.

## Repo Landmarks
- `docs/plan.md`: owner's decisions, build order, pass marks, what each step taught.
- `docs/math-walkthrough.html`: the maths of every reading, step by step, for a careful beginner.
- `src/noise_analyzer/readings.py`: one table of every reading with its version and its use.
- `src/noise_analyzer/checks.py`: one table of every check with its kind ("wrong" or "hide") and its plain sentence.
- `tools/break_checks.py`: deliberate breaks; each has to turn a test red (`--share I/N` splits the run).
- `tools/miss_rate.py`: miss rate on a pack with known truth; run once on a pack of 56 stills (2026-12-25).
  The miss rates of all checks and the known limits are in `docs/plan.md`, "Build order".
- `tests/test_pins.py`: stored values; a value that moves needs a new version.
- `scratch/` (not in git): renders with known truth, lead and review scripts, run sheets, `HANDOFF.md`.

## Domain Model
- A reading has a value, a scatter, checks, blind spots, a version and a use (steer or judge).
- "No check failed" does not mean "right". What the checks cannot see is written in the blind spots.
- A failed check is of one of two kinds (the table is `checks.py`): "wrong" (the number may be wrong;
  `checks_passed` false) or "hide" (the number is right as far as it goes, but a fault could hide where the
  picture does not show it; `checks_passed` stays true, the names are in `could_hide`).
- With a reference x, a test picture is y(p) = g x(p - s) + b + n.

## Non-Obvious Decisions
- No single quality score: a score hides which assumption broke.
- No more hardening against exotic pictures. Limits are written down and the miss rate gets measured.
- The median rule stays the main noise number. The second way only warns, and only when it passes its own
  checks (owner's decision); when it fails one, the check passes and says the two were not compared.
- The tool is judged by its silent misses: a miss with a warning is accepted, one without is counted.
- The line-up asks the same of the direction the pictures say least about as of each axis. Slanted parallel
  bands give no shift_x or shift_y, only the movement across; the readings after it use the shortest shift,
  unless moving the shift 3 and 6 pixels along the bands makes the fit worse by a score of 20 (a texture or
  a second set is there): then both shifts are given.
- The blind share of the stray reading is asked at 40 levels of 255 added to a pixel as it is (a person's
  measure), not at 10 times the noise, so it can be tested against planted strays; a side within 40 levels of a limit is left out.
- Repeating patterns and stray pixels are listed, never called faults, and no picture is changed.
- Only numpy and Pillow at run time. 16-bit colour PNG is decoded here, because Pillow cuts it to 8 bits.
- Nothing from a closed upscaler enters the code, the tests or the tuning.

## Session Handoff
- Date: 2026-12-27
- Branch: `feat/ringing-photos`.
- Done: the known faults (JPEG comb, bands, stripes behind detail, hidden share at 40 levels, two kinds of
  warnings), then `--aligned` and the stated weakest wave, then the two fixes for enlarged pictures, then ringing
  and banding, then ringing in photos, each with tests, one review, its maths on the page and a measurement.
- Next: the owner decides on merging `feat/ringing-photos` into `main`. Then one note to the RDNA 4 lead, then the
  viewer app, whose plan starts with questions to the owner.
