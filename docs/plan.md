# Analyzer plan

Status: the owner made the decisions below on 2026-12-23 and asked for the
functions to work before anything else. The build order further down is
being followed from step 1. The rest is the lead's proposal and can change.

## Decisions (owner, 2026-12-23)

1. Language: Python first, Rust later for slow parts.
2. Images: as many kinds as possible, as well as possible. No single kind
   comes first, so the loader and every detector handle 8-bit, 16-bit and
   float data, tone-curved and linear, from the start. Comparison with a
   reference was in the second wave until decision 6 below moved it up.
3. Interface: working functions first. An app would be nice later. So a
   library and a command now, and a viewer app after the first wave.
4. Ground truth: the `gtbench` datasets, once that project adds the truth
   fields it lacks. Until its data exists, each test plants its known value
   in a small array it makes itself.
   - Access. `gtbench` lives on a branch of the rdna4-fp8 repository, which
     its lead has closed to anyone designing an upscaler or denoiser until an
     audit is out. Whether this project counts is not settled. This project
     has not opened that repository and will not until the owner or that
     lead says it may.
     Later the same day the gtbench thread passed on the path of an audited
     export of its documents (spec, design, maths page and roadmap, no code):
     `/home/jonathans/Projects/rdna4-fp8/build/clean-export-gtbench-2026-12-23.tar.gz`,
     sha256 `0cc957d88fa6bdf3180c460b7694a11115649a5205984a535a033944c9db234c`.
     The rdna4-fp8 lead, who set the closure, then confirmed this directly:
     the export is cleared for this project, and the owner told that lead
     the analyzer is "somewhat separate since you will be able to use it
     too". An unopened copy with a matching hash is in
     `scratch/gtbench-export/`. Its contents have not been read yet. Work
     from that copy and never from the repository: a thread that opens the
     repository counts as exposed under the upscaler project's draft rules.
   - Coverage, as reported by the gtbench thread on 2026-12-23. Of the seven
     truth fields the first wave needs, two exist (linear or sRGB tag, crop
     offsets after JPEG), three exist in part (correlated-noise filter taps,
     the replaced value of each impulse, the share of pixels at each limit),
     and two do not (a scene class per picture, a periodic-pattern operator).
     All seven are recorded there as proposals; none is built.

## Later decisions (owner, 2026-12-23, after three reviews of step 1)

5. What a passed check means. Three review rounds each found pictures that
   gave a wrong noise level with every check passed. The owner chose this:
   the report says "all checks passed" and never "reliable"; the noise
   level lists what its checks cannot see, and later readings get their own
   lists; plain bugs get fixed; and the real miss
   rate is measured on pictures with known truth. Reviews of this code look
   for bugs, not for any input that can fool it.
6. Reference pictures. The owner compares against renders at native
   resolution, so a clean reference of the same size is often at hand.
   Comparison with a reference moves up to build step 2. It avoids most of
   the blind spots of the single-picture methods.
7. Rule files. `AGENTS.md` and `spec.md` are created from the kit's
   templates, and the owner reads them before they are committed.

## Later decisions (owner, 2026-12-24, relayed by his assistant)

8. Where the work happens. The project moves to the owner's Windows PC.
   The copy on the Linux PC stays until the Windows copy has passed a
   checksum comparison.
9. GPU. The analyzer is to become GPU-accelerated at some point. No GPU
   work starts until the owner asks. The lead's note, which is not a
   decision: the measurements are whole-array NumPy operations today, the
   form a GPU array library takes over most directly. No library is chosen.

## Shape of the program

```
load file -> working image -> detectors -> report -> pictures
```

- **Working image.** Brightness as 32-bit floats on the file's own scale,
  plus what the detectors need to know about it: bit depth, whether values
  are proportional to light, and a mask of pixels pinned at either limit.
  Colour channels come later; brightness first.
- **Detector.** A function from a working image to one result. Detectors do
  not call each other. Shared intermediate data, such as the HH values that
  four detectors read, is computed once and passed in.
- **Result.** Every detector returns the same shape, so the report, the
  pictures and the tests each have one thing to read:

| Field | Meaning |
|---|---|
| `name` | Which measurement, from the list below |
| `value`, `unit` | The reading, in gray levels or as a plain ratio |
| `spread` | Expected scatter of the reading, from the math |
| `checks` | Whether each assumption held: clipped fraction, whiteness ratio, one bell curve, share of windows with scene detail, agreement with a second method |
| `checks_passed` | True when there is a reading and no check of the kind "number may be wrong" failed. Not a promise that the reading is right |
| `could_hide` | The failed checks of the kind "something could be hiding": the number is right as far as it goes, but the picture has places or strengths where a fault would not show |
| `blind_spots` | What the checks cannot see, in plain sentences |
| `map` | Optional grid of local readings, with its window size |
| `findings` | Optional list of located things: a frequency and its height, a grid period and offset, flagged pixel positions |

## What comes out per image

A `report.json` with one result per measurement, and one file per map
(`.npy` for exact values, `.png` for viewing). Whole-image readings and
per-region grids are both present. Measurement names, first wave:

`noise_level`, `noise_level_second_opinion`, `noise_vs_brightness`
(curve, and gain and read noise when the data is linear), `impulse_density`,
`periodic_peaks`, `block_grid`, `local_noise_map`, `whiteness_ratio`.

Built in step 2a: `difference_mean`, `difference_rms`, `shift_x`, `shift_y`, `gain`,
`offset`, `added_noise` (they replace the planned `reference_residual`). Built in step 2b,
first half: `detail_curve`, `detail_kept_half`, `unrelated_noise`. Open in 2b: the map. Second wave: `noise_spectrum`, `resampling_trace`,
`jagged_edges`, `quantization_step`. Built 2026-12-27: `banding`, `banding_added`, `ringing`,
`ringing_added`.

A reading never stands alone. If a check fails, the report names the check.
If none fails, the report says so and lists what the checks cannot see. No
single quality score is planned: a score hides which assumption broke.

## Build order

Each step ends with a test that plants a known value and requires the
reading to match within a tolerance taken from the math, a deliberate break
that turns the test red, and a picture.

| Step | Adds | Pass mark |
|---|---|---|
| 1 (built 2026-12-23) | Loading, working image, result shape, report writer. Median rule, clipping mask, whiteness ratio. | Sigma within 5% on smooth scenes for sigma from 1 to 25; on whole-number pixels the target is sigma with the rounding variance 1/12 added. Ratio within 8% of 1 on white noise and of 2/7 after a 3 by 3 blur. |
| 2a (built 2026-12-24) | Comparison with a clean reference of the same size: mean and rms of the difference, the shift in x and in y, the gain read at the coarse end of the cross-spectrum (below 0.1 cycles per pixel, with the curvature c of the transfer in its details) and the offset (windowed means, y under the window and the reference under the window moved by the fractional shift, so a slope does not leak in), and the noise left over once the reference is taken out (`added_noise`). Pixels at a limit stay in the shift and the transfer, since they hold the clipped scene; `limits_match` fails gain and offset when more than 1% of the pixels are at a limit in one picture only. Shift, gain and offset all fail `plane_fits` (the shift read in each half of the picture, at most 0.003 pixel per pixel apart) and `pictures_correlate` (at least 0.4); the window factor of the shift comes from the reference's gradient. Levels and PSNR are withheld when the full scale is unknown Command `noise-analyzer TEST --reference REF`; the report gets one `comparison` block | Planted offset, gain and noise (1, 5 and 10 levels on a strongly textured scene, grey float, 8-bit and colour) come back within three scatters while the one-picture rule reads far too high. Planted shifts, whole and fractional, both signs, both axes, to 0.02 pixel without noise and within three stated spreads with noise. A picture that lost its fine detail (2x box down, bilinear up) reads gain 1 within 0.5%, aligned or half a pixel off, where a pixel regression read 0.66. The stated spreads against the scatter over 200 seeds: 0.78 to 1.10 for shifts, 0.75 to 1.15 for gain and offset (1.09 to 1.24 for a central subject, where the gain keeps the window factor 3.78), 0.95 to 1.07 for the noise left over; on a very textured scene with 1 level of noise the shift spread is five times the scatter |
| 2b, first half (built 2026-12-24) | Detail kept per scale and the energy that is not in the reference, from the aligned spectra of 2a in rings of 0.025 cycles per pixel (the shift out of the phase, the reference through the moved window). Per ring the transfer T = Re sum(Z conj X) / sum \|X\|^2, shown divided by the gain, and the unrelated energy U = 2 sum \|Z - T X\|^2 / (E (2m - b)), a variance per pixel (white noise of sd s leaves s^2 in every ring; E is the window's energy over the pixels that carry noise, not at a limit in the test picture, and b its bandwidth, 3.78 for a full Hann window, which the fit of T costs in degrees of freedom), each with its spread; T is read in a ring when its scatter over the gain is at most 0.1. `detail_curve` (list of rows, nulls allowed), `detail_kept_half` (where T over the gain first falls through one half, on the line between the two rings that bracket it, with its wavelength; None with a reason when it never does, or the curve cannot be read there; a curve that stays at or above one half counts as known only when it was read up to 0.45 cycles per pixel, else the reason says finer detail could not be read), `unrelated_noise` (the level that the highest rings agree on, from the plateau of rings that rest on 40 independent degrees of freedom; the check `unrelated_is_white` fails when a tested ring disagrees; `all_rings_sd` gives the energy over every ring for smoothed noise; with the shift unknown only the rings where the reference holds under 2% of U E are read, where the shift does not enter). The check `few_holes` fails the curve, the half point and `unrelated_noise` when more than 0.2% of the window weight lies within 2 pixels of a pixel with no value. Next to `added_noise`, which is unchanged, the check `agrees_with_unrelated_noise` fails when the two differ by more than 3 scatters plus 10% of the larger, and names three reasons (lost fine detail, noise uneven over the picture, outliers); the details say which is larger, and with no unrelated reading the check is left out and the details say so | A 2x upscale with no noise reads added_noise 4.1 and 7.9 levels (two textured 8-bit scenes) against unrelated 0.29 and 0.30 (the rounding floor 0.289), and fails the check; with 5 levels of noise added_noise 6.5 against 5.0. Planted noise of 1, 5 and 15 levels on textured, smooth and colour scenes, float and 8-bit, 200 draws each: unrelated within 0.2% of the truth (the 8-bit reading includes 2/12 of rounding, +3.7% at 1 level), the stated spread against the scatter 0.94 to 1.11, the agreement check failed once in 6000 draws (value 2.4 of its allowance), `unrelated_is_white` failed in 0 to 3 of 200 draws, and in all 200 on a scene with no texture at 1 level, where rounding shares the reference's structure. Gaussian blurs of 0.8 to 3 pixels: the half point within +0.0004 to +0.008 of exp(-2 (pi s f)^2) = 1/2 (truth 0.234 to 0.0625); with noise the stated spread against the scatter is 0.9 to 1.1 at 8 levels and 2 to 3 times too large at 2 levels for blurs over 1.5 pixels, where the gain's bias, not scatter, is what the spread states; ring z-scores have sd 0.92 to 1.10. The [1 2 1]/4 blur, sharpening, a fractional shift (T over the gain 1 within 0.002), gain 0.5, a scene of a few waves, small and unrelated pictures, and noise through a heavy blur (the energy over all rings equal to the one expected) are planted too. Second round: a ring is read when its T is known to 0.1, which brings 2x bicubic with 10 levels of noise from "stays above one half up to 0.137" to a half point of 0.233 (0.229 true), with T unbiased in the added rings (mean z 0.0 over 12 draws, sd 1.0); plain noise over gradients and soft blobs reads 5.00 within 0.3% where it had no value; black half and a white disc of noise 8 read 8.005 and 8.008 (5.66 and 6.20 before), stated spread against scatter 1.00 and 1.04; holes pull the excess variance by about 90 squared levels per unit of the weighted share, which sets the limit 0.2%. 70 deliberate breaks of the new and changed rules, all caught. 4K picture time 5.1 to 5.6 s (base 5.5 s on the same machine) |
| 2b, third round (built 2026-12-24) | A whole pixel step is judged against no shift on the same pixels of y: its residual over the residual of (0, 0) there, (0, 0) scoring 1, and it is a candidate only when (R0 / R - 1) times the number of independent spectral bins of the reference reaches 20 (chi-square with 2 degrees of freedom, about 5e-5 for one candidate); a step along an axis whose shift ends up unknown is set to 0 there before the rings are read. 16-bit RGB and RGBA PNG files are read with zlib and numpy (all five filters undone along anti-diagonals), with checks of the signature, chunk checksums, header sizes and the inflated size, instead of being refused. Two blind spots added (window weight of uneven noise, aliased or enlarged pictures and the shift's stated scatter) | Gradient 0.2 to 0.8 with noise of 16 times its level: unrelated_noise read 5.71 and 5.98 (window weighted truth 8.11), now 8.10 and 8.11, with the chosen step (0, 0) instead of (53, -374). Two unrelated smooth scenes keep no step in 20 pairs. A 3840 x 2160 16-bit RGB PNG reads in 0.3 s (no filter) to 1.2 s (mixed filters); the 11 renders of OpenImageIO are equal to their .npy files; 55 tests read hand-made files for each filter, both colour types and the errors |
| 2b, second half (built 2026-12-24) | The difference map: the aligned difference y - g x_s - b (x moved by the measured fraction of a pixel with a 25 tap Kaiser windowed sinc that drops the 12 pixel margin it cannot fill, none at all for a fraction of at most 1e-4 or an unknown shift) cut into tiles of about 32 x 32 pixels with edges covering every pixel. In a tile with n pixels: d = mean(y) - g mean(x_s) - b (scatter sigma / sqrt(n)), t = sum(xh yh) / Sxx (scatter sigma / sqrt(Sxx)), r = yh - t xh with u^2 = sum r^2 / (n - 2); exactly sum (y - g x_s - b)^2 = n d^2 + (t - g)^2 Sxx + sum r^2, so the three readings `difference_brightness`, `difference_detail`, `difference_unrelated` (roots of the parts' mean squares) square to the mean square of the aligned difference (given in the details with the three shares). Where t is read with a scatter above a tenth of g, or Sxx is nothing, t = g (detail part 0, all of it unrelated, n - 1 in u^2), and the output says so. The comparison block gets `difference_map` (tile edges in test picture pixels, grids d, t/g with nulls, u, the five tiles with most of the squared difference with their largest part); the command prints one line naming where most of it is and `--map FILE.png` (only with `--reference`, never over an input) writes the test picture in grey with the three grids beside it, blue and orange around 0 and around 1, one purple hue for u, unreadable tiles hatched | Identity to 1e-10 in every tile on random pictures with holes, with and without a gain; a patch of 10 levels gives d = 10 (to 1e-10) in its tile and 0 elsewhere; contrast halved gives t / g = 0.5 (to 1e-9) for gains 1 and 0.8; noise of 8 levels in one quarter gives u = 7.97 there (scatter 0.04) and 0 elsewhere; over 400 draws d and t scatter as sigma / sqrt(n) and sigma / sqrt(Sxx) (sd of the standardised values 1.010 and 1.005, 1600 tiles), the detail part of noise alone is 1.01 sigma^2 per tile; the stated scatter of each reading against the empirical one 0.96, 0.89 and 0.97 (noise alone) and within 0.75 to 1.25 with real differences in half of the tiles; the kernel leaves at most 3.6e-4 of the amplitude of waves up to 0.4 cycles per pixel (0.0065 levels on a picture of sd 30.6 against a stated bound of 0.012) for shifts (3.5, -2.25), (0.3, 0) and (-1.7, 5.4); a moved object and a brighter patch are named among the five tiles. 60 deliberate breaks of the new rules (58 new, 2 old ones rewritten), all caught. 4K pair: 0.4 s more with a whole pixel shift (5.3 to 5.8 s) and 0.8 s more with a fraction of a pixel (4.1 to 4.9 s), measured on one machine against the previous commit |
| 2b, third part (built 2026-12-24) | The difference map fits three slopes per tile, one for each of three bands of the reference (b1 = x_s - G_0.7 x_s, b2 = G_0.7 x_s - G_1.4 x_s, b3 = G_1.4 x_s, Gaussian blurs weighted over the usable pixels), because a blur takes more from fine detail than from coarse and one slope read more than half of a plain blur as unrelated. The detail part is sum (sum_j (t_j - g) bh_j)^2, the unrelated part sum r^2 with u^2 = sum r^2 / (n - 1 - rank), and the identity stays exact; a direction the tile does not hold is left out (rank), a tile whose overall slope cannot be read still counts as unrelated, noise alone gives the detail part rank sigma^2 per tile. The block gets the three band slopes over g (null where their scatter is above a tenth of g). `few_pixels_left_out` no longer counts the margin the kernel cannot fill (stated in the details). The picture's third panel is the finest band, "fine detail kept"; each scale ends at the 98th percentile of the readable tiles with the largest value in the title; panels are at most 1600 pixels wide, tile edges sharp | Bands add up to the reference to 1e-14 and are Gaussians of 0.7 and 1.4 pixels (delta image); a picture made as g x + (t1 - g) b1 reads t1 in every tile (to 1e-6) for each band, with and without holes; a Gaussian blur of 1 pixel on a 1/f scene leaves 0.2% of the squared difference as unrelated (before: 54%), 0.6 pixels 0.2%, 2 pixels 0.8%; noise alone gives the detail part 3.02 sigma^2 per tile (rank 3) and 1.0 on a ramp (rank 1); a moved object of 128 pixels gives 39% detail, 37% unrelated; 4K pair about 0.3 to 0.4 s more. 35 deliberate breaks (6 of them replace old ones), all caught |

| 3 (built 2026-12-25) | Local noise map and its overlay picture | Window scatter within a quarter of 1.17 / sqrt(n) |
| 4 (built 2026-12-25) | Noise against brightness | Gain within four spreads of the planted value |
| 5 (built 2026-12-25) | Impulses | 97% found at 1% density, about 4 false flags per million flat pixels at threshold 5 |
| 6 (built 2026-12-25) | Fourier peaks with a floor that follows direction; grid search over period and offset | A stripe at one tenth of sigma found in a megapixel image; no peaks on straight-edged scenes |
| 7 (built 2026-12-25) | Patch eigenvalues as a second opinion | Within 6% on a regular texture where the median rule reads double |

Every reading has a version (a whole number that goes up when the same picture could give another value) and a use, "steer" or "judge", with one sentence of reason, in one table in `src/noise_analyzer/readings.py`; all three are in the JSON, none on the printed lines. `tests/test_pins.py` stores every reading's value on three fixed pairs and fails when one moves while its version stayed. Only the four sums of squares (`difference_rms` and the three parts of the difference map) can steer a model, and the three parts only together; the rest are medians, counts, searches or crossing points. A score used to train a model can no longer judge that model fairly: keep other pictures, and other readings, apart for judging. The package has no training code.

The report names each input by two SHA-256 hashes, `sha256_file` (the file's bytes; null for an array) and `sha256_pixels` (the brightness array as the analyzer used it, with its shape, invalid mask and full scale; the report says exactly what is hashed), so the same picture saved as PNG or .npy is recognised. `analyze_pairs` (`pairs.py`) takes an iterable of (test, reference or None) arrays or loaded pictures and yields one report per pair, in order, with no files, no processes or threads of its own and one pair in memory at a time; the values equal those of the single calls exactly, and a pair that cannot be read gives an entry with its error text. On the development machine it does about 27 pairs a second at 256 x 256 and 1.2 at 1024 x 1024, with the same speed for 1 and 8 math threads.

Step 1 also has a deliberate-break runner, `tools/break_checks.py`; step 2a added its own breaks to it. 

The miss rate (decision 5) was measured once, on 2026-12-25, at the tag
`comparison-v1`, on 56 stills with known noise from another project, with the
rules written down, and amended once, before any reading was seen. A miss is a reading that is
wrong while no check failed.

| Reading | Right | Missed | Upper bound of the miss rate (95%) |
|---|---|---|---|
| `noise_level`, one picture | 27, and 12 more were right but failed a check | 0 of 27 passed; the 17 wrong ones all failed a check | 10.5% |
| `unrelated_noise`, with the clean original | 39 passed, worst error of all 56 is 1.5% | 0 of 39 | 7.4% |
| `added_noise`, with the clean original | 37 passed | 0 of 37 | 7.8% |

Noise was reported in 56 of 56 noisy pairs and in 0 of 56 clean ones. Small
numbers of pictures keep the bounds wide: 0 misses in 27 still allows one in
ten. The readings of steps 3 to 7 were not part of this run.

Steps 5 to 7 and the line-up were measured on 2026-12-25, first at `4d2f689`
(3 of 11 marks met) and, after the weak checks were mended, at `e1b3e3f` (tag
`run/second-measurement`) with new pictures. The rules and marks were written
before the fixes. Set A is this project's, 134 pictures; set B was made and
measured by a separate agent, 40 pictures. "Silent" means wrong or missed with
no failed check.

| Question | Mark | Before, set A | After, set A | After, set B |
|---|---|---|---|---|
| Stray pixels at 10 times the noise or more, one picture: silent misses | 5% | 1.4% | 1.4% | |
| The same with a clean reference: found | 97% | 16,160 of 16,160 | 16,160 of 16,160 | 14,836 of 14,836 |
| The share of blind places it states against the share missed | 5 points | not stated | 5.9 points, not met | |
| Waves at the noise or more: found | 90% | 86.6% | 90.6% | 85.4%, not met |
| Fainter waves, from 0.1 of the noise: silent misses | 5% | 16.6% | 4.96% | 2.1% (its own rule) |
| JPEG with a tile border raised by half a level: period 8 found | 95% | 82.4% | 87.6%, not met | 98.6% |
| The same: crop right in both directions | none set | 61.6% | 64.0% | 81.7% (87.3% before) |
| Period 8 where there is no JPEG | 1% | 1 of 134 | 1 of 134 | 0 of 80 |
| Second noise reading off by more than 5%: silent, of those that passed | 5% | 26.2% | 4.3% | 5.5% |
| Line-up off by more than 1 pixel | 1% | 0 of 798 | 0 of 798 | 4 of 240, silent |

What this says: the readings now tell much more often when they cannot see;
they do not see much more. Finding nothing is no proof that nothing is there.

Measured a third time on 2026-12-26: `c8b34e5` (JPEG comb, search behind scene detail, bands, blind share at
40 levels, two kinds of checks) beside `main` (`e9d0758`) on 242 new pictures, 240 pairs of bands and 242
pictures that repeat and were never a JPEG. Rules and marks were written first. A separate agent measured both
on 32 pictures of its own (last column). 18 of 19 marks met; `main` met 9 of the 17 that apply to it.

| What | main | c8b34e5 | other set, main and c8b34e5 |
|---|---|---|---|
| Stray pixels, 10 times the noise or more: silent misses | 1.4% | 1.0% | |
| Share stated for 40 levels against the share found, mean gap | 17.7 points | 4.1 points | 11.4 and 1.3 points |
| Stray pixels with a reference: found | 100% | 98.1% (four smooth pictures without a shift) | 100% and 96.6% (one picture) |
| Waves at the noise or more: found | 92.9% | 95.3% | stripes of 2 levels: 79.7% and 83.3% |
| Waves from 0.1 of the noise: silent misses (mark 5%) | 6.8% | 7.0%, not met | 1.3% and 1.3% |
| Waves with a reference, half the noise or more, count given: found | no such reading | 612 of 612 | 156 of 156 |
| JPEG with a border raised by half a level: found | 86.3% | 99.9% | 68.8% and 85.7% (quality 75 and lower) |
| Crop of the JPEGs found right in both directions | 73.3% | 99.6% | |
| Repeating picture called a JPEG | 8.3% | 0.4% | 20 and 0 of 24 |
| Parallel bands: a shift given and wrong | 25.8% | 0.4% | 48 and 0 of 48 |
| Right noise level warned of by the second reading | 8.6% | 0% | |

After it, two things were mended: a very smooth picture whose weakest direction reaches over 1.15 bins keeps its
shift when the pictures cannot be asked (10 of 151 new pictures got one, all right to 0.03 pixel, none lost), and
the note on an 8 without the rounding says that it may still be a JPEG.

Two additions of 2026-12-26 (owner's yes): `--aligned` for pictures that lie on each other, and the height a wave
needs to be found 19 times in 20. Measured at `4fbe5e9` on 242 new pictures and 120 pairs of bands, rules written
first, 9 of 10 marks met:

| What | Result |
|---|---|
| Waves at the stated height: found (promised 95%) | 1,830 of 1,936 = 94.5% |
| at 1.4 times it, at half of it | 99.4%, 33% |
| Waves missed with no failed check although over the stated height | 0 of 1,272 |
| Stray pixels of 40 levels with `--aligned`, noise 4 or less | 10,880 of 10,880 |
| Added waves of half the noise or more with `--aligned` | 355 of 362; the other 7 give no count (difference under one stored step) |
| False warning on pictures that lie on each other | 0 of 362 |
| Warning on moved pairs whose shift can be measured (mark 99%) | 84 of 85, not met: bands moved along themselves, 0.049 pixel across |

An independent review found that a zoom or a turn about the centre has a mean shift of 0; the check now also asks for
the drift at the edge. It also brought to light that a reference that varies by less than about two levels gives a low
gain (its own rounding counts as contrast); a check says so.

Two fixes of 2026-12-26 for enlarged pictures compared with the true one (owner's yes): the reading
`stray_pixels_not_in_reference`, and for each pattern of `periodic_peaks_added` whether the reference has it too.

The stray rules. The search of the test picture alone finds strays by the residual r (a pixel less the median of the
3 x 3 pixels round it). One that it finds, to the side s, is kept when both hold:
1. |r_y| less the largest s g r_x of the 3 x 3 places in the reference (never less than 0) is over the bar: the true
   picture's own thin lines and corners do not account for it.
2. s (d - median of d at the nine places in the rows and columns -7, 0 and +9 from it) is over the bar, d being the
   aligned difference: the difference stands out there too, over the local change of brightness. The difference by itself lost 149 of 540 strays where a
   shadow had changed the brightness; the 3 x 3 median let edges back in (2,527 false on 45 pictures, against 784 for
   nine places 8 apart, which found 516 of the 540). Equal steps of 8 lost strays that come every 8 or 4 pixels (16 of
   2,200 kept). No spacing over 1 divides both 7 and 9, so at most four of the nine fall on such a grid (2,196 kept).

The pattern rule. A wave stands out when its amplitude is over 4 times its surroundings. Those are the larger of two
medians: of 24 places 3 and 6 bins round its frequency, and of 8 places 3 to 6 bins away on the line through zero, where
a straight edge of the scene has all its strength. The reference has the pattern when it stands out there and is at least
half as strong as in the test picture, and at most half of the difference is at right angles to its wave (over 30 degrees
out of step: the test picture moved the wave or put another on top). It was added when it stands out in the difference and not in the reference, and
the reference and its surroundings are both under half of the difference. Else it cannot be told, and `why_not_known`
says why.

An independent review of the first version found five faults, all mended: a weak stripe on a cloudy sky was called the
reference's own, the hidden share did not count what the two rules leave out, strays in changed light were lost, the
share was taken of the wrong count, and fabric sharpened more than twice was called added. A try of the command then
showed a sixth: stripes along a straight edge (14 of 48 weak ones called the reference's own on made scenes of boxes).
With the line through zero and the difference in the rule, 0 of 144 added stripes and 0 of 432 of the reference's own
were called wrong there. The re-check of that found two more: strays at a fixed spacing (above), and a stripe put on top
of a fence or bricks called the reference's own. With the step in the rule that went from 10 to 1 in 320 made pairs. It
costs answers: 8% of 3,681 patterns that are the reference's own can now not be told, most where an enlarging by 1.5
folded fine lines onto others.

Measured at `7af2934` on 242 new pictures, rules written first, 19 of 20 marks met. The marks for the hard kinds
(text, thin strokes, tiles, letters) were changed on development pictures before any new picture was run: the reading
does not have to find 95% there, it has to say how much it hides. The mark for the reference's own patterns went from 95%
to 75% called so, with at most 2% called added.

| Tested on new pictures | Mark | Result |
| --- | --- | --- |
| E1 stray pixels found, enlarged, plain kinds | 95% | 98.7% (5,249 of 5,320) |
| the same, text, strokes, tiles, letters | none | 65.5% (2,515 of 3,840) |
| E2 false ones, against the difference | 1 for 500 | 3,430 against 8,499,561 |
| E2 clean pictures with none | 60% | 65.1% (149 of 229) |
| E3 stated blind share is right, all five groups | 15 points | at most 4.1 points off |
| E3 missed with no failed check | 2% | 6 of 9,680 |
| E4 added wave found | 95% | 228 of 229 |
| E5 added wave called the reference's / cannot tell | 2% / 10% | 0 and 1 of 228 |
| E6 the reference's own called so / called added | 75% / 2% | 889 and 0 of 928 |
| E7 an own pattern with no failed check | 2% | 0 of 217 |
| S1 stray pixels found, only noisier (noise 4 or less), plain kinds | 95% | NOT MET: 92.8% (4,085 of 4,400) |
| S2 false ones there, new and old | no more | 6 and 259 |
| S3, P added wave called the reference's (only noisier; one quarter) | 2%, 5% | 0 of 234, 0 of 238 |
| A1 added level or upright stripe called the reference's | 2% | 3 of 221 |
| A2 the reference's own of that kind called added | 2% | 0 of 162 |
| G1 stray pixels at a fixed spacing, plain kinds | 95% | 98.5% (777,654 of 789,192) |

S1 was missed because of one kind: grain one pixel wide in the scene itself (490 of 720 found). There a stray of 40 levels
is often no stronger than the reference's own grain; every such picture failed `strays_would_show`. Where no detail was
lost, `stray_pixels_added` found all 7,280, so that is the reading to use there. In 13 of 242 enlarged pairs, 12 of them
smooth, the shift could not be measured and there was no reading. In 3 pictures of such grain, enlarged 1.5 times by
repeating pixels, the new reading had more false ones than the difference (487, 352, 252 against 76, 138, 60).

Limits of the two fixes:
- In text, thin strokes, tiles and letters a stray of 40 levels is often no stronger than what the true picture has
  there. The reading then says so (`strays_would_show`, with the share it cannot see).
- `residuals_follow_a_bell_curve` fails on nearly every enlarged picture, because enlarging leaves flat areas flat and
  edges soft, so the stray reading seldom passes every check there.
- A pattern the test picture made more than twice stronger cannot be told from one it put on top of the reference's.
  Where the reference's own is hidden in its scene, it is then called added (6 of 144 at 2.5 times).
- A stripe put on top of the reference's own wave within 30 degrees of its step is called the reference's.

Known limits, for the next round:
- `--aligned`: a noise-free sky gradient whose brightness was changed can fail the check although it lies right (16 of
  40). On pictures under about 200 pixels a side a zoom of 0.4% is not seen. A shift too weak to be measured is not
  seen either; it did not change the readings.
- `stray_pixels_added` still counts every softened edge of an enlarged picture (484,619 on 17 pictures), because it
  answers another question: what differs. `stray_pixels_not_in_reference` is the one to read there.
- A JPEG that is smooth or strongly compressed keeps hardly any value that was not rounded to 0, so there is no
  comb to see. The borders still show the 8, but it is not called a JPEG: 34 of 240 at quality 40, 135 of 239 at
  quality 20; in the other set 15 of 124 at 75 and 53 of 113 at 30. Flat cells of 8 pixels look the same.
- Waves of 0.1 to 0.35 of the noise in textured scenes can be missed with no failed check (6.6% of the waves from
  0.1 of the noise); the reading now states the height from which waves are found. Waves in a part of the picture and
  lines on every n-th row are not covered by that number.
- Stripes and strays with a reference need the shift. On parallel bands, and on the smoothest pictures, there is
  none, unless the user says with `--aligned` that the two pictures lie on each other.
- The rule for scenes that repeat every 16, 24 or 32 pixels also refuses the
  second direction of a JPEG whose first direction shows the 8. The comb
  settles it where there is one to see.
- A picture of parallel bands cannot be lined up along the bands, unless a texture or a second set
  of bands in it is seen over the noise (a texture of 3.7 levels under noise of 8 is; one of 1 level
  is not, and with noise under 1.2 levels nothing is asked of the texture).
  Bands that are
  neither upright nor level (more than 0.5 degree off) now give no shift_x and
  shift_y, a failed check `fixed_in_both_directions`, and the movement across
  the bands in the details; bands within 0.5 degree of an axis are read by the
  checks of the axes, where the other axis moves by about 0.009 pixel for each
  pixel of the unknown shift along the bands.
- Waves of more than 10 pixels at the noise or more are found less often than
  finer ones: 83% in set A and 75% in set B, against 98% and 96%.
- The blind share is asked at 40 levels of 255 on every pixel as it is. Over 400 pictures with 40
  strays each (40 added to a pixel), the share found is 0.3 points under the share stated on average;
  picture by picture the gap is 2.9 points (grain 4.0, noise 6 5.1), which is the spread that 40
  draws leave (2.9, 4.0 and 5.2 from chance alone). With a reference, on 60 pictures: 0.2 points over
  and 1.8 in size.
- `no_strong_peak_turned_away` and `strays_would_show` also fail on pictures
  without a fault: they say that something could be hidden, not that it is.
- In film grain and clouds the second noise reading is wrong without a warning
  in about one of three.

The math for steps 1, 2a and 3 to 7 is in `docs/math-walkthrough.html`; step 2a
is its section 9. The second wave is
specified in `docs/research/` and starts with the noise spectrum, because it
decides whether first-wave readings can be trusted on processed images.

## Ringing and banding, measured on new pictures (2026-12-27)

The owner chose: ringing beside strong, straight edges only, and banding that also works in light grain. The marks
were written before the pictures were made. 20 made scenes for each cell, seeds from 52000.

| Mark | Goal | Result |
|---|---|---|
| B1 borders found, no grain, steps of 1 / 2 / 4 levels | 85 / 95 / 90% | 94.5 / 96.8 / 91.1% |
| B2 the same, grain 0.5 | 65 / 95 / 90% | 82.2 / 96.0 / 90.9% |
| B3 the same, grain 1 | 40 / 95 / 90% | 57.8 / **91.8** / **89.9**%, two missed |
| B4 grain 2, steps of 2 / 4 levels | 85 / 90% | **78.6** / **82.9**%, both missed |
| B5 a reading above 0 without bands | at most 1 in 50 | **4 of 80**, missed; at most 0.8% of the picture, faint edges of the scene |
| B6 `bands_would_show` fails at grain 2 or more | 95% | 99 of 100 |
| B6 it passes at grain up to 0.5 | 95% | **105 of 140**, missed; the warning is given too often |
| B7 smooth reference called the owner / same bands called own | at most 1% / 90% | 0.01% / 99.97% |
| R1 clean, blurred, bilinear called ringing | at most 1 in 50 | 0 of 160 |
| R2 halo read as one swing / as ringing | 90% / at most 5% | 120 of 120 / 0 |
| R3 low-pass at 1/4 and 1/6 found | 90% | 80 of 80 |
| R4 same ringing / clean reference / ringing reference only | at most 5% / 85% / at most 2% | 0 / 80 of 80 / 0 |
| Speed at 3840 x 2160, each | 4 s, 1.5 GB | banding 1.4 s, ringing up to 0.9 s, 0.02 GB; one picture takes 5.3 to 6.2 s (2.9 to 3.8 before), a pair 12.2 s (10.1) |

Photos had no mark. Of 20 photos never used before, 15 hold enough straight edges. With the fine waves removed, ripples
were named in 22 of 59 readings of one picture and counted in 21 of 55 with the reference; 69 of the other 71 carry a
warning, and in the last two (one photo) any ripple is under 1% of the edge. The first run of this measurement showed
12 pairs without a warning. In 10 of them the difference had ripples of up to 9% of the edge, and neither picture's own mean edge
showed whose they were. The check `ripples_have_an_owner` was added for that and measured on the same photos, so its
share of warnings is not an independent number. Which picture has the ripples might be told from the detail
each one kept per scale; that is not built.

## Better ringing on photos, and shared bands under grain (2026-12-27)

The marks were written before the pictures were opened by the tool: 12 photographs and 14 drawn or rendered
wallpapers, 3 cut-outs of each photo and 2 of each other picture, grain 0 and 2. Shares are of the cut-outs with
a value (32 to 37 of 72 for photos, 49 to 52 of 56 for the others). "Before" is `7b5b45c` on the same pictures.

The review found six faults after the first measurement, and all were fixed. The numbers are from a second run of
the same pictures with the fixed code. No limit was changed to suit them. The look-alikes cost finds at 6 px: the
first run had 22 of 33 photo cut-outs, the second 21, one short of the mark.

| Mark | Goal | Photos | Drawn and rendered |
|---|---|---|---|
| U1 no cut, called ringing (untouched, blur, halos, soft enlarging, JPEG 75) | at most 2% | 0 of 362 | 2 of 555 |
| U2 cut at 4 px found from one picture | 50% | 55% (before 21%) | 80% (42%) |
| U2 cut at 6 px | 65% | **64%**, missed (33%) | 76% (63%) |
| U2 cut at 3 px | 40% | **38%**, missed (6%) | 63% (13%) |
| U3 cut at 4 px / 6 px, added against the untouched picture | 60 / 65% | 70 / 67% (21 / 33%) | 78 / 82% (40 / 63%) |
| U3 cut at 4 px / 6 px in the reference only, named as its own | 60% | 73 / 73% | 74 / 80% |
| U3 the wrong owner | at most 1% | 0 | 0 |
| U4 the same cut in both, blur or halo against the untouched: added | at most 2% | 0 | 0 |
| U5 same bands, own grain (0 to 2), steps of 1, 2, 4 levels: `banding_added` over 1% | at most 1 in 50 | 0 of 240 made scenes | |
| U6 smooth grainy reference: `banding_added` of what `banding` finds, lowest cell | 95% | 95% | |

All 142 cuts missed from one picture failed `ripples_would_show`. Against the untouched picture (photos, cuts at 3, 4,
5 and 6 px, grain 0, 1 and 2) 40 of 70 misses failed no check. Their mean curves stay under 0.7% of the edge, below the
1% the check stands for; they come from 2 soft photos. At grain 1, which the marks did not cover, one 3 px cut missed
from one picture failed no check either. The RDNA 4 lead found both kinds on scenes of their own. Lanczos 3 is missed in photos (0 of 35), with the
warning each time: its cut fades out, and the shapes of fading cuts gave false alarms and wrong owners when tried on
the development pictures.

## Cases the loader and detectors must handle

- Bit depth: 8-bit, 16-bit, float. Float values above 1 in HDR files.
- Values pinned at a limit, and images that are constant (sigma is 0, so
  nothing may divide by it).
- Tone-curved versus linear data. The file rarely says; the report states
  which was assumed.
- Colour: three channels with different noise, and chroma stored at half
  size in most JPEGs, which puts its grid at 16 pixels.
- Alpha, including colour already multiplied by alpha.
- Sizes: under 64 pixels (too few blocks), odd widths, sizes that are not
  multiples of 8, and very large images (work in tiles, sample patches).
- Rotation stored as a tag, which moves the grid origin.
- Images resized or cropped after compression.
- Animated and multi-page files: first frame only, and say so.
- Not-a-number and infinite values in float files.

## Not building yet

A viewer with layers, video and frame-to-frame noise, raw decoding, graphics
card acceleration, learned detectors, fixed-pattern noise that needs several
frames.
