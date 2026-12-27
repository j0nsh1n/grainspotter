# roadmap.md: image-noise-analyzer

The build order with its pass marks, and what each step taught, is in
`docs/plan.md`. This file holds the phases only.

"Complete when" is checked locally: tests, lint and types pass, and the feature
was run on real pictures.

## Phase 1: one picture, first readings
- Tasks: loader, noise level, clipping, whiteness, report, command.
- Complete when: planted noise is read within 5%, and every reading names its checks and blind spots.
- Status: [x] 2026-12-23

## Phase 2: comparison with a clean reference
- Tasks: shift, gain, offset, added noise, detail kept per scale, noise told apart from lost detail,
  difference map, 16-bit colour PNG.
- Complete when: Blender renders with known noise and a known shift are read right, or the limit is written down.
- Status: [x] 2026-12-24

## Phase 3: scores for testing and training
- Tasks: version and use on every score, hashes of the inputs, one call for many pictures.
- Complete when: values cannot move without their version moving.
- Status: [x] 2026-12-24

## Phase 4: one picture, the rest of the first wave
- Tasks: local noise map, noise against brightness, stray pixels, repeating patterns, second noise reading.
- Complete when: each has tests, one review, its maths on the page and a run on the renders.
- Status: [x] 2026-12-25

## Phase 5: miss rate on pictures with known truth
- Tasks: run `tools/miss_rate.py` on the gtbench pack; set a target.
- Complete when: the measured miss rate is in `docs/plan.md`.
- Status: [x] 2026-12-25, 56 stills at `comparison-v1`: see `docs/plan.md`. No target set by the owner yet.

## Phase 6: miss rate of every check, and the weak ones mended
- Tasks: measure strays, stripes, JPEG grid, second noise reading and line-up on new pictures; mend; measure again.
- Complete when: both measurements are in `docs/plan.md` and misses without a warning are at most 5%.
- Status: [x] 2026-12-25: 10 of 12 marks met on our own set; open ones and known limits are in the plan.

## Phase 7: the known faults
- Tasks: JPEG at high quality and behind detail, parallel bands, stripes behind scene detail, the hidden share in
  brightness levels, two kinds of warnings; measure again on new pictures.
- Complete when: the marks of the third measurement are met or the limit is written down.
- Status: [x] 2026-12-26: 18 of 19 marks met; silent misses of faint waves are 7.0% (mark 5%), see the plan.

## Phase 7b: already lined up, and the stated weakest wave
- Tasks: `--aligned` with a check of the user's word; the height a wave needs to be found 19 times in 20.
- Complete when: each has tests, one review, its maths on the page and a measurement on new pictures.
- Status: [x] 2026-12-26: 9 of 10 marks met, see the plan.

## Phase 7c: enlarged pictures against the true one
- Tasks: stray pixels that the reference does not explain; for each added pattern, whether the reference has it too.
- Complete when: each has tests, one review, its maths on the page and a measurement on new pictures.
- Status: [x] 2026-12-26: 19 of 20 marks met, see the plan.

## Phase 8: ringing and banding
- Tasks: a check for each, the method gone through with the owner first (`docs/research/compression-artifacts.md`).
- Complete when: each has tests, one review, its maths on the page and a measured miss rate.
- Status: [x] 2026-12-27: ringing met all its marks; banding missed 4 of 11 marks for bands found and 2 others,
  see the plan.

## Phase 9: better ringing on photos
- Tasks: find the shape a sharp cut leaves, whatever the edges' own blur; tell by its sign whose the ripples are;
  stop `banding_added` from counting bands that both pictures have when each has its own grain.
- Complete when: tests, one review, the maths on the page and a measurement on photos never used before.
- Status: [x] 2026-12-27: 8 of 10 marks met; cuts at 3 and 6 pixels were each found in one cut-out too few, see the plan.

## Phase 10: a viewer app
- The owner's choice for what comes next. Language, layout and scope are to be settled with the owner first.

## Backlog (unscheduled)
- The known limits listed in `docs/plan.md`.
- Second wave: noise spectrum, resampling traces, jagged edges.
- Rust for the slow parts. GPU at some point; nothing starts until the owner asks.
- EXR files (needs a new dependency). Gain for colour raw data (needs the channels kept).
- A black level given by the user for raw files.
