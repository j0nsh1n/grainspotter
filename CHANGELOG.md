# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-29

### Added
- The report's `ringing` block lists the squares of 64 x 64 pixels that hold the edges read (`squares`).
- The name Grainspotter. The command is `grainspotter`. The old command `noise-analyzer` still works, and the Python import stays `noise_analyzer`.
- The Grainspotter window, `grainspotter-app` (install the extra `app`): one picture with the readings beside it, their marks, zoom, a saved report and an optional true picture. For Windows it also comes as a folder that needs no Python.
- MIT license, and a README with install, usage and limits.
- Readings of one picture: noise level, clipping, whiteness, local noise map (`--noise-map`), noise
  against brightness with gain and read noise for linear data (`--noise-curve`).
- Stray pixels: single wrong pixels counted, listed and ringed (`--stray-map`), with a reference also
  counted on the difference. No picture is changed.
- Repeating patterns: stripes and waves with period, direction and strength, and the block grid that
  JPEG leaves, also behind another repetition. Each stripe says whether it is even over the picture.
- JPEG grid by the DCT comb: the block grid also finds a JPEG's tiles from the rounding of the coefficients, with the crop in both directions, and says whether the borders, the comb or both found it. The comb judges the column and the row each by itself, leaves out pictures of a few repeated tiles, and is the only way past a repeat of 16, 24 or 32 pixels in the scene. A grid it finds where the borders show no excess has no strength (none, with the reason), not 0. `block_grid` is now version 4.
- Banding (`banding`): the share of the picture within 16 pixels of a step of 0.1 to 6 levels between
  flat bands. The search tests a step against a plane in windows of 16, 32 and 64 pixels. A step is kept
  only when a second one of the same sign, height and direction lies 8 to 256 pixels across the band.
  The check `band_windows_valid` says whether enough windows are usable, and `bands_would_show` whether
  a step of 1 level would show over the grain. With a reference, `banding_added` counts the borders
  whose place in the moved reference lacks at least half the step, by more than 1.5 standard errors of the
  reference's own step. Borders in between are not decided: `borders_not_decided` counts them, and the check
  `reference_shows_its_steps` fails when over 1% of the picture lies only beside them. A border is also not
  decided when its step is under 3 standard errors of the reference's: the reference is then too grainy to tell.
  The report lists the
  borders (at most 1000, evenly spread) with `reference_has_it`.
- Ringing beside straight edges (`ringing`): the strong, straight edges of the picture are averaged into
  one edge profile, and the brightness past the flat level of each side is read as swings. One swing is
  a halo (unsharp masking, bicubic enlarging). Two or more are ringing. So is the shape that a sharp cut of
  the fine waves leaves, once all that blur and halos can copy is taken off it: it also shows in photos,
  whose edges differ in sharpness. A shape that motion blur, defocus or a coarser cut explains better does not count. The details `sharp_cut_...` give the wavelength of the cut in pixels and
  its share of a full cut. The strength is a share of the edge height. The check `enough_straight_edges` fails when too few blocks hold a usable edge, and
  `ripples_would_show` when the average edge is too noisy to show a ripple of 1% of the edge. With a
  reference, `ringing_added` reads the same edges in the reference moved to the test picture's place. It
  counts what is left only when it is the test picture's: by the sign of the sharp cut's shape, or else
  because the test picture rings more than the reference does. When the ripples are the reference's, the value is 0 and `reference_rings_more` is true. When the two pictures differ by
  ripples and neither alone shows them, the value is 0, the printed line names the ripples and the
  check `ripples_have_an_owner` fails. A halo that only the test picture has
  is named in the printed line.
- `analyze_all` gives `banding` and `ringing` as its last two fields, `compare_all` takes them as the
  optional arguments `bands` and `ringing`, and the report has a block for each.
- Stripes behind scene detail: a second search that holds the loud places of the scene down. With a reference
  the new reading `periodic_peaks_added` searches what the test picture has and the reference has not.
- Stray pixels the reference does not explain (`stray_pixels_not_in_reference`): a test picture that
  lost detail, an enlarged one for example, no longer counts every softened edge as an added stray
  pixel. A stray pixel of the test picture alone is kept when, with what the reference stands out by in
  the 3 x 3 places round it taken off, its residual still passes the bar, and the aligned difference,
  less the median of nine pixels of it in the rows and columns -7, 0 and +9 from the pixel's (the local
  change of brightness), passes the bar to the same side. The steps are unequal so that wrong pixels that
  come at a fixed spacing do not hide each other. The share is of the pixels tested here, those whose 5 x 5 places lie in the
  compared area and hold a value. The check `strays_would_show` counts a (pixel, side) pair as blind
  also where one of the two rules would leave a stray of 40 levels out. The left-out ones, the places
  that could not be tested and the blind spots are listed, and the report lists the kept pixels beside
  `stray_pixels_added`. `compare_all` takes the test picture's stray pixels as the optional argument
  `strays`, so the command line and `analyze_pairs` do not search twice. No existing value changes.
- Each pattern of `periodic_peaks_added` says whether the reference has it too: the wave strength at its
  frequency in the test picture and in the moved reference, in file units and 8-bit levels, and
  `reference_has_it`. A wave stands out when it is over 4 times the median strength at 24 places 3 and
  6 bins round its frequency, and at 8 places 3 to 6 bins away on the line through zero, where a
  straight edge of the scene has all its strength. The value is true when the wave stands out in the
  reference, is at least half as strong as in the test picture and at most half of the difference is out
  of step with it, false when it stands out in the
  difference only and the reference and its surroundings have under half of what the difference has,
  and null in every other case, with `why_not_known`: the reference has a wave there under half as
  strong (the test picture made it stronger or put another on top), the difference is out of step with
  the reference's wave (the test picture moved it or put another on top), the scene is as strong there as
  the pattern, or it could not be measured. The details list
  `patterns_the_reference_has_too`, `patterns_only_in_the_test_picture` and
  `patterns_that_cannot_be_told`, and the printed line says how many the reference has too and, when
  any, how many cannot be told. When fine detail was lost, `fine_detail_kept` on `periodic_peaks_added`
  now passes if no pattern was found or every pattern is listed and false for all of them; a pattern
  that cannot be told keeps it failed. Values and counts do not change.
- A second noise reading from patch eigenvalues, with a check on the noise level when the two disagree and
  the second reading passed all of its own checks.
- Comparison with a clean reference (`--reference`): shift, gain, offset, added noise, detail kept per
  scale, noise that is not in the reference, and a map of where the pictures differ (`--map`).
- `--aligned` (and `aligned=True` on `align`, `compare`, `compare_with_curve`, `compare_all` and
  `analyze_pairs`): says that the test picture and its reference already lie on each other, as renders at
  the same resolution and upscaler outputs do. The shift is still measured and reported, but every reading
  after it uses a shift of exactly 0, so very smooth pictures and parallel bands give their stray pixels,
  patterns, gain and noise against the reference. The new check `lined_up_as_said` fails on those readings
  when the measured shift says otherwise, and the report's comparison says `aligned_by_the_user`. It also
  fails when the pictures drift apart by more than half a pixel at the edge (the measured strain times half
  the longer side), which a zoom of 0.4% or a turn of 0.25 degrees about the centre does with a mean shift
  of 0; this is asked only where a shift can be measured along both axes. A low correlation of the pictures' fine detail does not fail it when the broad brightness of the
  two still agrees (correlation 0.9 or more below 0.25 cycles per pixel), as with two roundings of a very
  smooth picture; the note then says that the fine detail could not be compared. The command's line prints
  a shift as `x -0.001 (scatter 0.0012)` and says why the check failed, or that no shift could be measured,
  and the rule of `periodic_peaks_added` and the note of `texture_cancels` say that the shift was taken as 0
  because the user said so.
- The check `reference_finer_than_its_steps` on `gain` and `offset`: a reference stored in whole levels whose
  brightness varies by about a level or less has its own rounding counted as contrast, which pulled the gain
  down (0.667 and 0.927 where 1 was planted) with no check failing. It fails when the rounding holds over 2%
  of the reference's power in the band the gain is read from; for a colour reference the rounding is counted
  at the weight of the luma (0.562 of a grey one's). It is a warning, not a verdict: it fires up to a spread
  of about two levels, and also on dark, textured references whose gain is right, because it cannot tell
  where the rounding error lies. No value or version moves.
- A band of the stripe limit whose stated height would be over half the full range (127.5 of 255 in 8-bit
  levels) gets no height and a reason: a wave of that height does not fit into the picture, so none that
  fits would be found 19 times in 20.
- 16-bit colour PNG files.
- A version and a use (steer training, or only judge) on every reading, SHA-256 of every input, and
  `analyze_pairs` for many pictures in memory.
- `docs/math-walkthrough.html`, the maths of every reading step by step.
- Warnings where a reading cannot see: the share of the picture where a wrong pixel would not show, strong
  peaks turned away as the streak of an edge, small marks that fool the second noise reading.
- How faint a stripe can be and still be found: for each picture, the height a wave over the whole picture
  needs for 19 of 20 such waves to be found, for periods of 2 to 5, 5 to 10, 10 to 20 and 20 to 40 pixels.
  It is in the report (`weakest_wave_found_19_of_20`, also for `periodic_peaks_added`) and at the end of the
  printed line. It is a stated limit, not a check; a wave in a part of the picture and lines on every n-th
  row are not covered.

### Changed
- A failed check now means one of two things, and the report and the printed lines say which. "May be
  wrong": something the reading assumes does not hold, so the number may be wrong; `checks_passed` is false.
  "Could hide something": the number is right as far as it goes, but the picture has places or strengths
  where a fault would not show (`strays_would_show`, `no_strong_peak_turned_away`, `few_jumps_left_out`,
  `jumps_are_above_the_floor`, `borders_enough_for_a_period`);
  `checks_passed` stays true and the names are in the new `could_hide` of every reading. Each check's kind
  and short sentence are in `src/noise_analyzer/checks.py`, each check also carries its `kind` in the
  report, and `checks_explained` says it in words. The printed line of a reading names the failed checks
  with a plain sentence under "may be wrong" and "could hide something", and the command ends with the
  numbers that may be wrong and where something could be hiding, and the readings that were not measured
  (no value) with their reason, or one line that there are none. A reading with no value says "not measured"
  on its line and is never listed as a number that may be wrong; its checks and `checks_passed` stay in
  the report as they were. No value moves and no version changes.
- The two noise readings are compared only when the second one passes all of its own checks. When it fails
  one, `agrees_with_second_opinion` passes and its text says that nothing was compared and which check
  failed. Over 670 test readings the alarm fell from 211 of 393 wrong readings and 21 of 277 right ones to
  4 and 0, and no wrong reading lost its only warning. No value moves.
- Where a wrong pixel would not show is now asked for a pixel 40 levels too bright or too dark (levels of
  255, scaled with the file's full scale), not 10 times the noise. A side within 40 levels of a limit of
  the range is left out of the count and the report says how many. With an unknown full scale there is no
  share. The share takes every pixel as it is (its own noise included) and asks whether it would be
  flagged with 40 added or taken away. The same share and check stand on the comparison with a
  reference. On 400 pictures with 40 strays made by adding 40 to a pixel, the share found was 0.3 points
  under the share stated (grain 0.0, noise 6 0.1); with a reference, on 60 pictures, 0.2 points over.
  No value moves.

### Fixed
- Pictures made of parallel bands that are neither upright nor level were lined up tens of pixels off along
  the bands with no failed check. They now give no shift_x or shift_y, fail `fixed_in_both_directions`, and
  give the movement across the bands (`shift_across`, `direction_across_degrees`); gain, added noise and
  the difference map use the shortest shift that has it.
- Very smooth pictures are not taken for parallel bands: where the pictures cannot be asked, a weakest direction
  that reaches over 1.15 bins (twice the leak of the window) keeps both shifts.
- Bands that carry a faint fine texture, or a second set of bands, keep both shifts. Before the shift is
  called unknown the pictures are asked: moved 3 and 6 pixels along the bands either way, they must fit
  worse by a score of 20 or more in the rings off the bands' own line where the reference stands over the
  noise; both shifts are then given, with a scatter along the bands (`spread_pinned_along_weak`). Of 133
  pictures with detail in both directions, none that was right before the bands rule is now unknown; on
  200 band pictures (all angles, noise 0 to 8) there was no wrong shift without a failed check.
- Very smooth pictures with single wrong pixels were lined up tens of pixels off. A shift is now taken only
  when the two pictures agree there.
- Scenes that repeat every 16, 24 or 32 pixels were called a JPEG grid.
- The report could not be written for some linear pictures (gain of zero).
