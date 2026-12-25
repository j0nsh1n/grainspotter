# context.md: image-noise-analyzer

## Current State
- Branch `feat/second-opinion` holds everything so far. `main` holds only the first commit (README).
- One picture: noise level with a second reading beside it, clipping, whiteness, local noise map,
  noise against brightness, stray pixels, repeating patterns, block grid.
- Two pictures: shift, gain, offset, added noise, detail per scale, difference map, added stray pixels.
- Nothing is pushed; there is no remote. No work is half done.

## Repo Landmarks
- `docs/plan.md`: owner's decisions, build order, pass marks, what each step taught.
- `docs/math-walkthrough.html`: the maths of every reading, step by step, for a careful beginner.
- `src/noise_analyzer/readings.py`: one table of every reading with its version and its use.
- `tools/break_checks.py`: deliberate breaks; each has to turn a test red (`--share I/N` splits the run).
- `tools/miss_rate.py`: miss rate on a pack with known truth; run once on a pack of 56 stills (2026-12-25).
- `tests/test_pins.py`: stored values; a value that moves needs a new version.
- `scratch/` (not in git): renders with known truth, lead and review scripts, run sheets, `HANDOFF.md`.

## Domain Model
- A reading has a value, a scatter, checks, blind spots, a version and a use (steer or judge).
- "No check failed" does not mean "right". What the checks cannot see is written in the blind spots.
- With a reference x, a test picture is y(p) = g x(p - s) + b + n.

## Non-Obvious Decisions
- No single quality score: a score hides which assumption broke.
- No more hardening against exotic pictures. Limits are written down and the miss rate gets measured.
- The median rule stays the main noise number. The second way only warns.
- Repeating patterns and stray pixels are listed, never called faults, and no picture is changed.
- Only numpy and Pillow at run time. 16-bit colour PNG is decoded here, because Pillow cuts it to 8 bits.
- Nothing from a closed upscaler enters the code, the tests or the tuning.

## Session Handoff
- Date: 2026-12-25
- Branch: `feat/second-opinion`, stacked on the earlier branches; tag `comparison-v1` marks the comparison part
- Done: the first wave of `docs/plan.md` (steps 1 to 7), each with tests, one review and its maths on the page.
- Next: the owner decides on merging into `main`, on the second noise reading's check on detailed
  pictures, and on what comes after (second wave, viewer app, or Rust for the slow parts).
- The second full run of the break list has not been made: 653 of 659 were red in the last one, and every
  entry added since was run by itself.
