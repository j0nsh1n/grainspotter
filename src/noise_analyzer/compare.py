"""Comparison of a test picture y with a clean reference x of the same size (build step 2a).

Both pictures are put on a scale where 0 is black and 1 is full scale. The model
is y(p) = gain * x(p - shift) + offset + n(p). The math is derived in the
reference-comparison section of docs/math-walkthrough.html.
"""

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from noise_analyzer import diffmap
from noise_analyzer.banding import Banding, analyze_banding
from noise_analyzer.banding_reference import (
    BANDING_ADDED_BLIND_SPOTS,
    BANDING_ADDED_NAME,
    BANDING_NO_SHIFT,
    BandingAdded,
    banding_added,
    banding_added_block,
    banding_added_reading,
)
from noise_analyzer.detail import (
    FINEST_READ,
    MIN_PLATEAU_DOF,
    RING_WIDTH,
    Ring,
    half_point,
    noise_plateau,
    plateau_rings,
    ring_table,
)
from noise_analyzer.image import LUMA_WEIGHTS, PIXEL_HASH_COVERS, WorkingImage, pixel_sha256
from noise_analyzer.measure import (
    MAD_K,
    MAX_EXCLUDED,
    clipped_fraction,
    compute_bands,
    haar_level,
    median_abs,
    noise_level,
    whiteness_ratio,
)
from noise_analyzer.periodic_added import (
    ADDED_WAVES_BLIND_SPOTS,
    ADDED_WAVES_NAME,
    added_waves,
    added_waves_block,
    added_waves_reading,
)
from noise_analyzer.periodic_reference import (
    PatternInReference,
    milder_fine_detail,
    patterns_in_reference,
)
from noise_analyzer.report import cross_checks
from noise_analyzer.result import Check, Result
from noise_analyzer.ringing import Ringing, analyze_ringing
from noise_analyzer.ringing_added import (
    ADDED_RINGING_BLIND_SPOTS,
    ADDED_RINGING_NAME,
    ADDED_RINGING_NO_SHIFT,
    AddedRinging,
    ringing_added,
    ringing_added_block,
    ringing_added_reading,
)
from noise_analyzer.stray import (
    ADDED_BLIND_SPOTS,
    StrayPixels,
    added_block,
    added_reading,
    added_strays,
    fine_detail_check,
)
from noise_analyzer.stray_reference import (
    NO_SHIFT,
    NOT_IN_REFERENCE_BLIND_SPOTS,
    NOT_IN_REFERENCE_NAME,
    NotInReference,
    not_in_reference,
    not_in_reference_block,
    not_in_reference_reading,
    strays_of,
)

# Fewer usable pixels than this and a fit has too little to stand on.
MIN_PIXELS = 64
# The shift needs a crop of at least this many pixels on each side. At 16 the band
# below holds 24 bins, but the window makes them share noise: 24 / 3.78 is about 6
# independent ones, few for a plane of three numbers.
MIN_SIDE = 16
# The plane is fitted below this radius, in cycles per pixel. After the whole
# pixel part is taken out the rest is under one pixel, and 2 pi * 0.25 * 1 is a
# quarter turn, far from the half turn where phase wraps. Past it, resampled
# pictures are damped and aliased and the phase stops following a plane.
BAND = 0.25
# A bin takes part only when noise moves its phase by at most this many radians
# (one standard deviation). Past it the phase is nearly uniform and the straight
# line model does not hold for that bin.
PHASE_NOISE_MAX = 0.3
# The Hann window leaks each bin into the bins next to it, so power that is not
# scene detail sits at most one bin from where detail is. Along an axis whose
# detail is leakage only, the weighted root mean square bin index is 1 at most.
# Detail along an axis must reach past that for a shift along it to be measured.
MIN_REACH = 2.0
# The least reach, in bins, of the direction the pictures say least about. Parallel bands put
# no detail there; what is left is the window's own leak. Its transform is 1/2 at a bin and 1/4
# at the two beside it, so 1/4, 1/16 and 1/16 in power, and the root mean square distance is
# sqrt((1/16 + 1/16) / (3/8)) = 1 / sqrt(3) = 0.577 bin. At twice that, three quarters of the
# mean square come from the scene. A very smooth picture lies between this and MIN_REACH. It
# decides only where the pictures cannot be asked (see _pinned_scores).
MIN_WEAK_REACH = 2.0 / math.sqrt(3.0)
# The whole pixel part is moved and the plane fitted again at most this many times.
MAX_REFITS = 3
# The plane is fitted again this many times with the reference's window moved by the
# fraction found so far. Each round cuts what is left of the pull towards 0 about tenfold:
# a planted 0.5 on a very smooth scene (blur 24) reads 0.464, then 0.497, then 0.500.
WINDOW_ROUNDS = 2
# A mask of missing pixels does not move with the scene, and its edge pulls a fractional
# shift towards 0 by about this many times the share of missing pixels times the fraction
# (measured on a shift of 0.5: scattered pixels 1.3, 1 to 8%; a block or a disc 0.5 to
# 0.75, 1 to 40%). The scatter carries the larger as an upper bound.
HOLE_PULL = 1.3
# The rings read the picture around pixels with no value wrongly. The excess variance of
# unrelated_noise follows the window weighted share of pixels within HOLE_REACH of one,
# about 90 squared levels for each unit of that share, for scattered pixels and for discs
# alike, on a textured scene behind a blur of one pixel. At the limit that is 0.18.
HOLE_REACH = 2
MAX_HOLE_SHARE = 0.002
# Windows moved by fractions this close are taken as the same window (about 1e-9 of its slope).
SAME_FRACTION = 1e-6
# A shift scatter above a quarter pixel cannot tell a half-pixel shift from none.
MAX_SHIFT_SPREAD = 0.25
# Pictures said to lie on each other (aligned=True) may show a measured shift of this many
# pixels, plus LINED_UP_SCATTERS of its own scatters, before the check lined_up_as_said fails.
# A wave of f cycles per pixel moved by s leaves 2 sin(pi f s) of its height in the difference;
# at s = 0.05 that is 3% for a period of 10 pixels and 8% for one of 4.
LINED_UP_SHIFT = 0.05
LINED_UP_SCATTERS = 3.0
# A zoom or a turn about the centre has a mean shift of 0 and shows only as a strain. The
# pictures may be this many pixels apart at the edge, the strain times half the longer side.
# Upscales by 2x to 4x (bilinear, bicubic, Lanczos, noise 0 and 2, two kinds of scene) read at
# most 0.08 at 1920 x 1080 and 0.30 at 512 x 384, and 0.68 at 192 x 144 (6 of 288, the 4x ones of
# a scene of discs and boxes); a zoom of 0.4% and a turn of 0.25 degree read 1.0 at 512 x 384.
# Known limit: a sky gradient with no noise at all whose brightness was changed (gain 0.95)
# read a false strain and failed in 16 of 40; its enlarged copies did in none of 40.
LINED_UP_EDGE = 0.5
# A low correlation of the rings does not count when the correlation of all the bins below BAND,
# each weighted by its power, is this or more: the broad brightness then follows.
LINED_UP_BROAD = 0.9
# The direction in which the pictures say least about the shift counts as an axis when it
# lies within this many degrees of one; the checks of the two axes then say what is wanted.
# Upright and level bands lean 0.0 to 0.1 degree in the planted pictures; a lean of this
# size moves a reading on the other axis by 0.09 pixel for every 10 pixels of the step along
# the bands.
AXIS_LEAN = 0.5
MOVES = (3.0, 6.0)
PIN_SNR = 1.5
PIN_MIN_NOISE = 1.2 / 255
ZONE = 3.0
MIN_PIN_SCORE = 20.0
PINNED_NOTE = (
    "the scatter along the weak direction is the move of 3 pixels over the root of how much "
    "worse the pictures fit when moved (the score); that is the scatter if the score were the "
    "number of scatters off the move is, squared, which needs a misfit that is all noise and "
    "quadratic in the move. What the reference does not explain also stays in the misfit and "
    "lowers the score, so the scatter is over-stated and on the safe side: on planted pictures "
    "0.047 to 0.061 pixel was stated where 0.013 to 0.017 was real"
)
# After the whole pixel part, the rest must lie within this. A larger rest means
# the whole pixel part was probably taken wrong.
MAX_FRACTION = 0.75
# The shift read in the left and right (and top and bottom) halves of the picture may
# differ by this many pixels per pixel of distance between the halves' centres, after
# 2 scatters of the difference are taken off. Passing sets (aligned 2x to 4x upscales by
# bilinear, bicubic and Lanczos, median and bilateral denoised, JPEG 50 to 95, pure
# shifts, smooth scenes, noise to 30 levels): 0.0007 and under on 528 pixel pictures of
# 3 scenes, 0.0021 at worst on 264 pixel pictures of a scene that is all fine detail
# (4x Lanczos). Failing sets (0.3 to 1 degree of rotation, 1 to 2% zoom): 0.0040 and over.
MAX_STRAIN = 0.003
# The test picture's detail must follow the reference's: below BAND, in four rings of
# equal width, the cosine of the cross-spectrum against the two powers, averaged over
# the rings where the reference stands above the noise. Averaging by ring keeps a shared
# slope, which dominates the lowest bins of two unrelated pictures, from standing for
# agreement. Measured: 0.60 and over on the passing sets above (the lowest is a 4x
# upscale of a scene that is all fine detail); 0.05 to 0.27 on five unrelated pairs and
# 0.57 on a sixth that shared a strong slope, which the strain and the structure check
# caught instead. The limit lies in that 0.27 to 0.60 gap, nearer the middle.
MIN_CORRELATION = 0.4
# When no ring reaches RING_SNR the correlation has no value, and a candidate then passes on
# its misfit instead: the phases scatter about the plane as the noise says when it is near 1.
# Measured on 120 pairs of 5 to 12 waves of amplitude 2.5 to 6 under noise 10 or 20 (320 x 320,
# 46 to 136 bins): 0.63 to 1.23 at the true step (median 0.95), and 2.44 and over at the 349
# wrong steps with no correlation (median 13). The misfit is the square root of a chi squared
# over m - 2 bins, with a scatter of 1 / sqrt(2 (m - 2)), 0.105 at 46 bins; three scatters
# above 1 is 1.32, and 1.5 lies over the highest true value and under the lowest wrong one.
MAX_MISFIT_UNREAD = 1.5
# A ring of bins takes part in that correlation when the reference's mean power there is
# at least this many times the noise power in a bin.
RING_SNR = 4.0
# The gain is read below this radius, in cycles per pixel. It is the coarse end, where
# a blur that keeps the mean is T(f) = g (1 + c f^2) to second order. The band holds
# 0.0157 N bins of an N pixel picture. On a 2x box down and bilinear up of a fine scene
# (scene blur 1) the two term fit reads 0.9997, 0.9973, 0.9889 and 0.9528 for bands
# 0.05, 0.1, 0.15 and 0.25 (lead's measurement), so the f^2 form fails fast past 0.1.
# Under 0.1 the scatter grows, 0.0002 at 0.05 against 0.0003 at 0.1, and the bins grow few.
GAIN_BAND = 0.1
# A scatter taken from m - 2 residual degrees of freedom is itself uncertain by
# 1 / sqrt(2 dof), 25% at 8. The bins of one picture share noise through the window,
# so m bins count as m / 3.78 degrees of freedom.
MIN_GAIN_DOF = 8
# Bins left out for want of a known shift may hold this share of the band's power.
MAX_UNKNOWN_SHARE = 0.05
# Pixels at a limit in one picture and not in the other carry noise that was cut off at
# the limit, which lifts the mean there. Past this share of the usable pixels, gain and
# offset fail. A background at the limit in both pictures does not count.
MAX_LIMIT_MISMATCH = 0.01
# A gain scatter above this says nothing, as the reference has too little contrast.
MAX_GAIN_SPREAD = 0.1
# The reference's rounding to its stored steps pulls the gain towards P / (P + R), P the
# reference's power in the band below BAND and R the rounding's, so a share R / P of 0.02 is a
# pull of about 2%. On very smooth 8 bit pictures the rounding error follows the contour lines,
# so nearly all of its power lies in the band the gain is read from: shares of 0.34, 0.11, 0.014
# and 0.0013 for a spread of 0.5, 1, 3 and 10 levels read a gain of 0.667, 0.927, 0.999 and
# 1.001 where 1 was planted (a size of the pull, not a bound: the error is not white and it
# correlates with the scene). It was at most 0.015 on eleven pictures that read right.
MAX_ROUNDING_SHARE = 0.02
# Scene texture left in the remainder by the measured shift may add this share of
# the reading. At 0.2 it lifts the reading by 2% (variances add).
MAX_LEAK_SHARE = 0.2
# The model noise cannot be zero or the phase variance of every bin would be.
SIGMA_FLOOR = 1e-6
# Bins whose power is below this share of the strongest are rounding noise.
POWER_FLOOR = 1e-9
# The whole pixel part is chosen among this many highest peaks of each of the two
# correlation surfaces, with a clearance around each peak taken.
PEAK_CANDIDATES = 4
PEAK_CLEARANCE = 2
# Candidates are judged on about this many pixel pairs.
CANDIDATE_PIXELS = 1_000_000
# added_noise and unrelated_noise may differ by this share of the larger one, over what
# their scatters explain, before the first check fails. Measured on planted noise.
NOISE_AGREEMENT = 0.10
# ... and by this many of their combined scatters.
NOISE_AGREEMENT_SCATTERS = 3.0
# With the shift unknown, a ring is read for the unrelated energy when the reference's mean
# power per bin in it is under this share of what is not in the reference there: the phase
# that the shift would take out then cannot move more than that share into the energy.
QUIET_POWER = 0.02

DIFFERENCE_BLIND_SPOTS = (
    "the scatter treats pixels as independent; scene detail that differs between the "
    "pictures is correlated across pixels, and the true scatter is larger",
    "pixels at a limit stay in this reading, so a limit that cut one picture shows as a difference",
    "rotation, scaling and local movement are not modelled",
)
SHIFT_BLIND_SPOTS = (
    "one shift for the whole picture; rotation, scaling and local movement are not modelled",
    "a picture whose content was resampled or warped can pass with a shift that is "
    "a blend of different local shifts",
    "the scatter assumes the pictures differ by noise only; unrelated detail is not seen",
    "parallel bands that are neither upright nor level (the scene varies in one direction only) "
    "fix the shift across them and nothing along them: shift_x and shift_y have no value, "
    "fixed_in_both_directions fails, and the details give the movement across (shift_across) "
    "and its direction, to within 0.06 pixel in 54 planted pictures (0.011 on average, noise of 1 "
    "to 8 levels); the readings that follow use the shortest shift with that movement, which is "
    "right when the bands run the whole picture",
    "bands within 0.5 degree of upright or level are read by the checks of the two axes: the axis "
    "along them has no value, and the other is moved by about 0.009 pixel for every pixel of "
    "shift along the bands, which is unknown",
    "a second direction counts only when it is strong enough: the weakest direction of the "
    "weights the fit uses must reach 2 bins, or 1.15 when the pictures cannot be asked (see "
    "below), so a second set of bands is taken as none when it is weak or wide against the first "
    "(beside a wave of 4 periods over the picture, one of half its height across it counted from "
    "2.5 periods on and not at 2), and the picture is then read as bands, unless the pictures "
    "pin the shift along the bands: moved 3 pixels along them either way the fit is worse by a "
    "score of 20 or more (the worse fit over the fit found, less 1, times the independent bins) "
    "in the rings that lie off the bands' own line and where the reference stands 1.5 times over "
    "the noise. Then both shifts are given, with a scatter along the bands of 3 pixels over the "
    "root of the score. A texture of 3.7 levels under a noise of 8 scored 540 to 1,040 and one of "
    "2.5 levels 19 to 46 (too coarse a scatter, 0.55 pixel, for either axis); no plain bands "
    "scored over 5 in 130 pictures. A texture too faint for that, or any picture with noise "
    "under 1.2 levels (the aliased copies of sharp bands stand over such noise and look like "
    "texture), leaves the shift unknown",
    "content that repeats with a short period can give a whole pixel part off by one period: "
    "the candidates are tried in the order of what each leaves of y after a gain and offset, the "
    "first whose pictures correlate by MIN_CORRELATION is the step, and no check reports how "
    "clearly it beat the next (1.1 to 1.3 times on smooth or noisy scenes, 1.0 on unrelated "
    "pictures, which the planarity checks fail instead)",
    "on a very smooth picture with grain or stray pixels the candidate that leaves least can be "
    "60 to 235 pixels off, winning by under 0.01%: at such a step the correlation was -0.00 to "
    "0.11, at no shift 0.53 to 1.0 and at true steps 0.99, so a candidate under "
    "MIN_CORRELATION is passed over (one whose correlation has no value passes when its misfit "
    "is under MAX_MISFIT_UNREAD), and when none passes the step is (0, 0) with no refit; a true "
    "step between pictures that correlate under it (JPEG at low quality, heavy noise or a strong "
    "blur) is passed over too, and the step is then (0, 0), which pictures_correlate marks",
    "pixels with no value (transparency) have a mask that does not move with the scene; it "
    "pulls a fractional shift towards 0 by up to 1.3 times the share of missing pixels times "
    "the fraction, which the scatter carries as an upper bound",
    "the scatter assumes the noise is independent from pixel to pixel; noise that is "
    "correlated, as after resampling or compression, is larger than stated",
    "on an enlarged or aliased picture the stated scatter is too small, because aliased detail "
    "follows the scene and is not random, so it does not average out: a clean half size copy "
    "enlarged with bicubic and no shift read -0.04 pixel with a stated scatter of 0.003",
)
GAIN_BLIND_SPOTS = (
    "noise in the reference itself lowers the gain: the fitted slope is its true value "
    "times the reference's share of variance that is scene",
    "a tone curve between the pictures is read as the one straight-line gain that fits the "
    "coarse bins",
    "rotation, scaling and local movement are not modelled and widen the residual",
    "the gain is read below 0.1 cycles per pixel; the quadratic form T = g (1 + c f^2) "
    "leaves an error, estimated from the fit and added to the scatter, and left in the gain",
    "a change of the picture that is not a smooth transfer, such as sharpening with "
    "ringing, is read at the coarse end only",
    "noise cut off at black or white biases the gain towards 0 and the offset up; pixels "
    "at a limit are kept, and the check allows 1% of them in one picture only. Measured "
    "with noise of 2 to 8 levels, the gain read 0.0001 to 0.0010 low and the offset 0.01 to "
    "0.1 level high at 0.4 to 0.9% of such pixels, and 0.0006 to 0.007 low and 0.04 to 0.5 "
    "level high at 3 to 5%",
    "the window factor of 3.78 holds for detail spread evenly; a subject in the middle of "
    "a plain ground, which concentrates the low frequencies, scattered the gain by 1.07 to "
    "1.14 times the stated spread in a measurement",
)
OFFSET_BLIND_SPOTS = (
    "the offset is where the line meets a black reference, so it carries the gain's error "
    "multiplied by the reference's mean brightness",
    "a tone curve between the pictures is fitted by one straight line",
    "rotation, scaling and local movement are not modelled and widen the residual",
    "noise cut off at black or white lifts the offset: pixels at a limit are kept, and the "
    "check allows 1% of them in one picture only; at 0.4 to 0.9% the offset read 0.01 to 0.1 "
    "level high, at 3 to 5% 0.04 to 0.5 level high (noise of 2 to 8 levels)",
    "the offset is read as the windowed means: pictures that differ in a way the window "
    "weights unevenly, such as a vignette, move it more than the stated scatter",
    "when the shift along an axis could not be measured the picture is not moved along it, and "
    "a ramp across the picture cannot tell a shift from an offset: the offset takes up the "
    "ramp's slope times the shift, which the stated scatter, that allows half a pixel, does "
    "not cover (stripes along y over a ramp of 40 levels across 256 pixels, a true shift of 6 "
    "pixels along x and a true offset of 0 read an offset of about -0.9 level, with a stated "
    "scatter of 0.3 and every check passed)",
)
NOISE_BLIND_SPOTS = (
    "rotation, scaling and local movement are not modelled; an edge that sits in a "
    "different place in the two pictures is counted as noise",
    "noise in the reference itself is counted: the variances of the two pictures add",
    "smoothing of the test picture leaves scene edges in the remainder and hides the "
    "noise it removed",
    "a shift under the limit still leaves a little scene texture in the remainder",
    "a tone curve between the pictures, or a gain the check cannot tell from 1, leaves "
    "scene texture in the remainder",
    "noise whose strength varies with brightness or across the picture is blended into one number",
    "rounding of the test picture adds 1/12 of a squared level to the reading",
    "fine texture that the test picture lost is counted as noise, and the reading can pass "
    "every check on its own: a 2x Lanczos upscale with no noise at all read 4.0 levels. The "
    "check agrees_with_unrelated_noise compares it with the energy that is not in the "
    "reference, which lost detail does not enter",
)
DETAIL_BLIND_SPOTS = (
    "one transfer for each ring: detail that is lost in one direction and kept in another "
    "is averaged over the ring",
    "noise in the reference lowers the curve, as it lowers the gain, at the frequencies where "
    "the reference's detail is weak",
    "detail the test picture gained that is not in the reference, such as invented texture, "
    "is counted as unrelated energy, not as transfer",
    "rotation, scaling and local movement are not modelled and widen the unrelated energy",
    "the point where the curve falls through one half is read on a straight line between two "
    "rings of width 0.025 cycles per pixel; the gain it is divided by is read below 0.1 "
    "cycles per pixel, and a blur that is strong there (half point under about 0.07) biases "
    "the gain low and the half point high, by about 2 stated scatters at 0.0625",
    "a ring is read when the scatter of its T over the gain is at most 0.1; a curve that "
    "stays at or above one half counts as known only when it was read up to 0.45 cycles per "
    "pixel, and says nothing about finer detail when it ends before",
    "with the shift unknown no transfer is read at all",
    "pixels with no value do not move or blur with the scene; the check few_holes fails when "
    "more than 0.2% of the window weight lies within 2 pixels of one, and below that the "
    "reading is still pulled by the holes (about 90 squared levels of excess variance per "
    "unit of that share, on a textured scene behind a blur of one pixel)",
)
UNRELATED_BLIND_SPOTS = (
    "the reading is the level the highest rings agree on; noise that was smoothed, or that "
    "sits at low frequency, is not seen where the highest rings hold none of it",
    "copies of the reference's fine detail that are aliased into a ring count as unrelated "
    "energy there: a 2x upscale shows it at middle frequencies, and the check "
    "unrelated_is_white fails when the rings disagree",
    "rotation, scaling and local movement are not modelled and add to the energy",
    "the transfer is one number per ring, so detail of the reference that a strong blur changes "
    "quickly inside one ring is left in the energy there; with noise of one level behind a blur "
    "of one pixel this alone makes the rings disagree",
    "noise in the reference, and its rounding, is counted only in the rings where the "
    "reference has detail, since only there is it part of what the transfer is fitted to; "
    "rounding of the test picture adds 1/12 of a squared level in every ring",
    "noise of about one level or less on a smooth picture of whole levels shares its rounding "
    "with the reference, and the rings can disagree for that reason alone",
    "the all_rings_sd detail is the energy over every ring, for noise that was smoothed; it "
    "also holds aliased detail and anything else that is not in the reference",
    "noise that varies over the picture is read as one number weighted by the window, which "
    "weighs the centre most: noise of 4 levels at the centre and 16 at the edge reads 7.24 "
    "against an rms of 10.8, and 12 at the centre and 4 at the edge reads 9.98 against 7.8; "
    "in a render at 16 samples the plain rms was 5.31 levels, the window weighted one 8.29 "
    "and the reading 9.69",
    "pixels at a limit in the test picture carry no noise and are left out of the energy of "
    "the window; noise that a limit cuts short near it is not adjusted for",
    "with the shift unknown only the rings where the reference holds under 2% of the "
    "energy that is not in it are read; a reference with detail in every ring gives no reading",
    "pixels with no value do not move or blur with the scene; the check few_holes fails when "
    "more than 0.2% of the window weight lies within 2 pixels of one, and below that the "
    "reading is still pulled up by the holes (about 90 squared levels of excess variance per "
    "unit of that share, on a textured scene behind a blur of one pixel)",
)


@dataclass(frozen=True)
class Pair:
    """Two pictures of one size on the scale where 0 is black and 1 is full scale."""

    test: WorkingImage
    reference: WorkingImage
    y: np.ndarray
    x: np.ndarray
    usable: np.ndarray
    fit: np.ndarray
    mismatch: float
    # Usable pixels that are not at a limit in the test picture: the ones that carry its noise.
    noisy: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.test.height, self.test.width


def check_comparable(test: WorkingImage, reference: WorkingImage) -> None:
    """Raises ValueError when the pictures differ in size or in transfer."""
    if (test.width, test.height) != (reference.width, reference.height):
        raise ValueError(
            f"the reference is {reference.width} x {reference.height} but the test picture "
            f"is {test.width} x {test.height}; the two must have the same size"
        )
    if test.transfer != reference.transfer:
        raise ValueError(
            f"the test picture is {test.transfer} and the reference is {reference.transfer}; "
            "state --transfer to say how both files relate to light"
        )


def pair_images(test: WorkingImage, reference: WorkingImage) -> Pair:
    """Checks the pictures can be compared and puts them on one scale.

    A pixel is usable when both pictures hold a value there. It is fit-worthy
    when no picture has it at a limit or on a level where values pile up, since
    noise there has been cut off. Only the noise reading leaves those pixels out:
    a pixel at a limit holds clip(scene), which moves with the scene, so the shift,
    the gain and the offset keep it. `mismatch` is the share of usable pixels that
    sit at a limit in one picture and not in the other.
    """
    check_comparable(test, reference)
    usable = ~(test.invalid | reference.invalid)
    limited_test = test.at_low | test.at_high | test.piled
    limited_reference = reference.at_low | reference.at_high | reference.piled
    count = int(np.count_nonzero(usable))
    differ = int(np.count_nonzero(usable & (limited_test ^ limited_reference)))
    return Pair(
        test,
        reference,
        test.luma.astype(np.float64) / test.white,
        reference.luma.astype(np.float64) / reference.white,
        usable,
        usable & ~(limited_test | limited_reference),
        differ / count if count else 0.0,
        usable & ~limited_test,
    )


def _few_left_out(kept: np.ndarray, why: str) -> Check:
    share = 1 - float(np.count_nonzero(kept)) / kept.size
    return Check("few_pixels_left_out", share <= MAX_EXCLUDED, why, share)


def _enough_pixels(n: int) -> Check:
    return Check("enough_pixels", n >= MIN_PIXELS, f"{n} usable pixels; {MIN_PIXELS} wanted", n)


FIT_LEFT_OUT = "pixels with no value in either picture are left out of the fit"


def _scale_unknown(pair: Pair) -> bool:
    """True when a picture holds values above an assumed full scale, so levels mean nothing."""
    return any(i.white_assumed and i.above_white for i in (pair.test, pair.reference))


def _in_8bit_levels(pair: Pair, value: float) -> float | None:
    return None if _scale_unknown(pair) else value * 255


def difference_readings(pair: Pair) -> tuple[Result, Result]:
    """Mean and root mean square of d = y - x over every usable pixel.

    Both are plain readings: pixels at a limit stay in. With n independent
    pixels, the mean of d scatters by sd(d) / sqrt(n). The mean square scatters
    by sd(d^2) / sqrt(n), and the root of it by that over 2 rms (delta rule).
    """
    d = (pair.y - pair.x)[pair.usable]
    n = int(d.size)
    names = ("difference_mean", "difference_rms")
    unit = "fraction of full scale"
    checks = (
        _enough_pixels(n),
        _few_left_out(pair.usable, "pixels with no value in either picture are left out"),
    )
    if n == 0:
        empty = [
            Result(name, None, unit, None, checks, {}, DIFFERENCE_BLIND_SPOTS) for name in names
        ]
        return empty[0], empty[1]
    mean = float(d.mean())
    rms = math.sqrt(float(np.mean(d * d)))
    mean_spread = float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else None
    if rms == 0:
        rms_spread: float | None = 0.0
    elif n > 1:
        rms_spread = float((d * d).std(ddof=1)) / (2 * rms * math.sqrt(n))
    else:
        rms_spread = None
    psnr = -20 * math.log10(rms) if rms > 0 and not _scale_unknown(pair) else None
    mean_result = Result(
        "difference_mean",
        mean,
        unit,
        mean_spread,
        checks,
        {"in_8bit_levels": _in_8bit_levels(pair, mean), "pixels": n},
        DIFFERENCE_BLIND_SPOTS,
    )
    rms_result = Result(
        "difference_rms",
        rms,
        unit,
        rms_spread,
        checks,
        {"in_8bit_levels": _in_8bit_levels(pair, rms), "psnr_db": psnr, "pixels": n},
        DIFFERENCE_BLIND_SPOTS,
    )
    return mean_result, rms_result


# ---------- shift ----------


def _hann(n: int, offset: float = 0.0) -> np.ndarray:
    return np.sin(np.pi * (np.arange(n) + offset + 0.5) / n) ** 2


@dataclass(frozen=True)
class Spectra:
    """Half-plane spectra of a windowed pair, with what is needed to read them.

    `energy` is the sum of squared window values E. `bandwidth` is
    N sum(w^4) / E^2, which is 3.78 for a full two-dimensional Hann window.
    Noise passes through the window once, and the signal's slope passes through
    it once more, so a shift estimated from N bins as if they were independent
    scatters 3.78 times too little in variance. The ratio is that of the window's
    fourth power sum to the square of its second.
    """

    power: np.ndarray
    cross: np.ndarray
    fx: np.ndarray
    fy: np.ndarray
    multiplicity: np.ndarray
    pixels: int
    energy: float
    bandwidth: float
    shape: tuple[int, int]
    test: np.ndarray
    reference: np.ndarray
    mask: np.ndarray
    test_values: np.ndarray
    # The last moved spectrum, keyed by the fractions of a pixel that moved the window.
    moved_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, compare=False, repr=False
    )


def _windowed(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Values minus their window-weighted mean, times the window.

    Taking the mean out under the window leaves the zero-frequency bin at zero.
    """
    mean = float((weight * values).sum() / weight.sum()) if weight.sum() > 0 else 0.0
    return (values - mean) * weight


def _spectra(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Spectra:
    """Cross-spectrum S = Y conj(X) of two crops; pixels outside `mask` carry no weight."""
    h, w = x.shape
    window = np.outer(_hann(h), _hann(w)) * mask
    fx_, fy_ = np.fft.rfft2(_windowed(x, window)), np.fft.rfft2(_windowed(y, window))
    multiplicity = np.full(w // 2 + 1, 2.0)
    multiplicity[0] = 1.0
    if w % 2 == 0:
        multiplicity[-1] = 1.0
    return Spectra(
        np.abs(fx_) ** 2,
        fy_ * np.conj(fx_),
        np.broadcast_to(np.fft.rfftfreq(w)[None, :], fx_.shape),
        np.broadcast_to(np.fft.fftfreq(h)[:, None], fx_.shape),
        np.broadcast_to(multiplicity[None, :], fx_.shape),
        h * w,
        float((window**2).sum()),
        h * w * float((window**4).sum()) / float((window**2).sum()) ** 2,
        (h, w),
        fy_,
        x,
        mask,
        y,
    )


def _moved_spectrum(
    sp: Spectra, fraction_x: float, fraction_y: float
) -> tuple[np.ndarray, np.ndarray]:
    """The window moved by the fraction of a pixel, and the spectrum of x seen through it.

    y(p) = x(p - r) seen through the window W(p) is x seen through W(q + r), moved by
    r. The same window on both would leave a bias of the order of r times the window's
    slope, which is large at the coarse end of a small picture. The Hann part moves
    exactly. The mask of missing pixels is not moved: a moved mask would have to be
    interpolated, and the ringing of a sharp one costs more than it gives.
    """
    # The rounds of the window fit end on fractions that differ by a few parts in 1e9; the
    # window of the last one is the same to far more digits than the fractions are known.
    for (kept_x, kept_y), cached in sp.moved_cache.items():
        if abs(kept_x - fraction_x) <= SAME_FRACTION and abs(kept_y - fraction_y) <= SAME_FRACTION:
            return cached
    key = (fraction_x, fraction_y)
    rows, columns = sp.shape
    moved = np.outer(_hann(rows, fraction_y), _hann(columns, fraction_x)) * sp.mask
    found = moved, np.fft.rfft2(_windowed(sp.reference, moved))
    sp.moved_cache.clear()
    sp.moved_cache[key] = found
    return found


def _moved_reference(
    sp: Spectra, fraction_x: float, fraction_y: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The moved window, the reference's power through it and the cross-spectrum S = Y conj(X)."""
    moved, shifted = _moved_spectrum(sp, fraction_x, fraction_y)
    return moved, np.abs(shifted) ** 2, sp.test * np.conj(shifted)


def _peaks(surface: np.ndarray, count: int) -> list[tuple[int, int]]:
    """The `count` highest peaks of a correlation surface as (rows, columns) shifts.

    The surface is spoiled around each peak taken, so the next one is a different one.
    """
    rows, columns = surface.shape
    found = []
    for _ in range(count):
        iy, ix = (int(i) for i in np.unravel_index(int(np.argmax(surface)), surface.shape))
        found.append(
            (iy - rows if iy > rows // 2 else iy, ix - columns if ix > columns // 2 else ix)
        )
        for dy in range(-PEAK_CLEARANCE, PEAK_CLEARANCE + 1):
            for dx in range(-PEAK_CLEARANCE, PEAK_CLEARANCE + 1):
                surface[(iy + dy) % rows, (ix + dx) % columns] = -np.inf
    return found


def _step_candidates(
    spectra: Spectra, shape: tuple[int, int]
) -> list[tuple[float, tuple[int, int]]]:
    """Candidate whole pixel shifts as (rows, columns), each with its score, the least first.

    The candidates are the highest peaks of the inverse transform of S / |S|, the highest
    peaks of that of S itself, and (0, 0). The whitened surface gives every bin the same
    say, which suits a scene of many frequencies, but a scene of a few strong waves has
    most of its bins at noise, and noise then picks the peak. The plain surface gives the
    strong bins their weight. Neither is right every time, so each candidate is judged
    by what is left of y once it is fitted by a gain and an offset times x.

    The score is the standard deviation of that residual over the pixels that both pictures
    show and that have a value, divided by the residual that the same pixels of y leave when
    fitted by x with no shift. So (0, 0) scores 1, and a candidate that is no better than
    no shift cannot win by its crop alone: on a gradient with noise that grows along x every
    step fits equally well, and the step whose crop drops the noisy side used to win (5.84
    against 8.46 levels, with the shift unknown). A candidate other than (0, 0) is kept
    only when it leaves less than no shift does on those pixels. No margin is asked for: a
    threshold that is chi-square under no gain at all (R0 / R - 1 times the independent bins
    of the reference) refused true steps of 30 and 60 pixels on scenes with most of their
    contrast in a few low bins, where the true step's gain over no shift is small in R0 / R.

    The residual, not the standard deviation of y - x, because a gain other than 1 changes
    which candidate wins on the plain difference: its variance is (g^2 + 1 - 2 g r) times
    that of x, which for g = 0.5 on a scene with a slope differs by 1% between candidates
    and follows the width of the shared crop (the wrong step (0, -28) read 14.87 levels
    against 15.31 for the true (-2, 8)). The residual is sigma_y sqrt(1 - r^2) for every
    gain above 0 and does not depend on the offset, so the least is where r is greatest.
    """
    mag = np.abs(spectra.cross)
    top = float(mag.max())
    if top == 0:
        return []
    unit = np.where(mag > POWER_FLOOR * top, spectra.cross / np.where(mag > 0, mag, 1), 0)
    candidates = {(0, 0)}
    for z in (unit, spectra.cross):
        candidates.update(_peaks(np.fft.irfft2(z, s=shape), PEAK_CANDIDATES))
    # Every stride-th pixel pair is enough to rank the candidates and keeps a 4K picture fast.
    stride = max(1, math.isqrt(spectra.pixels // CANDIDATE_PIXELS))
    found = []
    for whole in sorted(candidates):
        xc = _crop(spectra.reference, whole, False)
        yc = _crop(spectra.test_values, whole, True)
        mc = _crop(spectra.mask, whole, True) & _crop(spectra.mask, whole, False)
        if min(xc.shape) < MIN_SIDE or int(np.count_nonzero(mc)) < MIN_PIXELS:
            continue
        keep = mc[::stride, ::stride]
        a, b = xc[::stride, ::stride][keep], yc[::stride, ::stride][keep]
        # The same pixels of y against the reference where it stands, with no shift.
        a0 = _crop(spectra.reference, whole, True)[::stride, ::stride][keep]
        var_x = float(a.var())
        if var_x <= 0:
            continue
        left = max(float(b.var()) - float(((a - a.mean()) * (b - b.mean())).mean()) ** 2 / var_x, 0)
        if whole == (0, 0):
            found.append((1.0, whole))
            continue
        var_0 = float(a0.var())
        left_0 = (
            max(float(b.var()) - float(((a0 - a0.mean()) * (b - b.mean())).mean()) ** 2 / var_0, 0)
            if var_0 > 0
            else float(b.var())
        )
        if left_0 <= 0 or left >= left_0:
            continue
        found.append((math.sqrt(left / left_0), whole))
    return sorted(found)


def _whole_pixel_parts(spectra: Spectra, shape: tuple[int, int]) -> list[tuple[int, int]]:
    """The candidate whole pixel shifts as (rows, columns), the one that leaves the least
    difference first; empty when there is none."""
    return [whole for _, whole in _step_candidates(spectra, shape)]


def _crop(a: np.ndarray, whole: tuple[int, int], moved: bool) -> np.ndarray:
    """The part of `a` both pictures show, when y's content sits `whole` pixels from x's.

    y[i] shows what x showed at i - whole, so y keeps rows from max(whole, 0)
    and x keeps rows up to the end minus max(whole, 0).
    """
    rows, cols = (whole[0], whole[1]) if moved else (-whole[0], -whole[1])
    return a[max(rows, 0) : a.shape[0] + min(rows, 0), max(cols, 0) : a.shape[1] + min(cols, 0)]


def block_sigma(values: np.ndarray, bad: np.ndarray) -> float | None:
    """The median rule on the HH of `values`, ignoring blocks that touch a `bad` pixel."""
    _, hh = haar_level(values)
    near, _ = haar_level(bad.astype(np.float64))
    fine = np.abs(hh[near == 0])
    return median_abs(fine) / MAD_K if fine.size else None


@dataclass(frozen=True)
class Alignment:
    """What the cross-spectrum says about where y sits against x."""

    x: float | None
    y: float | None
    spread_x: float | None
    spread_y: float | None
    whole: tuple[int, int]
    bins: int
    misfit: float | None
    checks_x: tuple[Check, ...]
    checks_y: tuple[Check, ...]
    spectra: Spectra | None
    details: dict[str, float | int | str | None]
    plane: tuple[Check, ...] = ()
    # The shortest shift (x, y) that has the movement across the bands that was read, when
    # only that part is known (parallel bands, a shift along them changes nothing). The
    # readers of the pictures use it where x and y are None; the shift readings do not.
    across_step: tuple[float, float] | None = None
    # Set by `align(aligned=True)`: what was measured, while the rest of this alignment is the
    # shift (0, 0) that the user said the pictures have, which the readers use. `shift_readings`
    # still reports the measured one.
    measured: "Alignment | None" = None

    @property
    def said(self) -> bool:
        """True when the user said the pictures lie on each other."""
        return self.measured is not None

    @property
    def read_x(self) -> float | None:
        """The shift along x that the pictures are read with: x, else the shortest one."""
        if self.x is None and self.across_step is not None:
            return self.across_step[0]
        return self.x

    @property
    def read_y(self) -> float | None:
        if self.y is None and self.across_step is not None:
            return self.across_step[1]
        return self.y

    def leak(self) -> float | None:
        """Standard deviation, in full-scale units, of the HH values the shift leaves in y - x.

        The remainder holds x(p) - x(p - s) for a shift s. With power P at frequency
        f its HH has the variance sum(P |1 - e^(-2 pi i f.s)|^2 |h|^2) / (N E), where
        |h|^2 = 4 sin^2(pi fx) sin^2(pi fy) is the HH filter's response and E the
        window's energy.

        A shift that could not be measured is unknown, not zero. Bins that vary
        along that axis then get the worst case, |1 - e^(i theta)|^2 <= 4. Bins that
        do not vary along it do not care. A flat reference has no power, so nothing leaks.
        """
        if self.spectra is None:
            return None
        sp = self.spectra
        theta = 2 * np.pi * (sp.fx * (self.read_x or 0.0) + sp.fy * (self.read_y or 0.0))
        unknown = ((self.read_x is None) & (sp.fx != 0)) | ((self.read_y is None) & (sp.fy != 0))
        h2 = 4 * np.sin(np.pi * sp.fx) ** 2 * np.sin(np.pi * sp.fy) ** 2
        weight = sp.power * sp.multiplicity
        leak = float((weight * np.where(unknown, 4.0, 2 * (1 - np.cos(theta))) * h2).sum())
        return math.sqrt(max(leak, 0.0) / (sp.pixels * sp.energy))


def _axis_bandwidth(sp: Spectra, axis: int) -> float:
    """The window factor for a shift along `axis`, from where the reference has detail."""
    return _direction_bandwidth(sp, (1.0, 0.0) if axis == 1 else (0.0, 1.0))


def _direction_bandwidth(sp: Spectra, direction: tuple[float, float]) -> float:
    """The window factor for a shift along `direction` (x, y; a unit vector).

    A shift is read from the detail the window lets through, so noise at a pixel
    counts by (w g)^2 with g the reference's slope along the axis: the scatter is
    sum(w^4 g^2) / sum(w^2 g^2)^2 in pixels^2 per unit noise, against E / (N sum(w^2 g^2))
    for independent bins. Their ratio N sum(w^4 g^2) / (E sum(w^2 g^2)) is 3.78 where
    detail is spread evenly and larger for a subject in the middle of a plain ground.
    The slope is taken from the reference smoothed over 3 pixels, as the plane is
    fitted below 0.25 cycles per pixel. Along a slanted direction g is the slope along it,
    the sum of the slopes along the axes by the two components of the direction.
    """
    x = sp.reference.astype(np.float32)
    if min(x.shape) < 3:
        return sp.bandwidth
    for ax in (0, 1):
        pad = np.pad(x, [(1, 1) if a == ax else (0, 0) for a in (0, 1)], mode="edge")
        n = x.shape[ax]
        x = (
            np.take(pad, range(0, n), ax)
            + np.take(pad, range(1, n + 1), ax)
            + np.take(pad, range(2, n + 2), ax)
        ) / 3
    g2 = (direction[0] * np.gradient(x, axis=1) + direction[1] * np.gradient(x, axis=0)) ** 2
    rows, columns = sp.shape
    w2 = (np.outer(_hann(rows), _hann(columns)) * sp.mask) ** 2
    denominator = float((w2 * g2).sum())
    if denominator <= 0 or sp.energy <= 0:
        return sp.bandwidth
    return float(sp.pixels * (w2 * w2 * g2).sum() / (sp.energy * denominator))


def _part_shift(sp: Spectra, rows: slice, columns: slice, sigma: float):
    """Plane fit on one part of the crop: its shift and the scatter of that, or None."""
    part = _spectra(
        sp.reference[rows, columns], sp.test_values[rows, columns], sp.mask[rows, columns]
    )
    if min(part.shape) < MIN_SIDE or int(np.count_nonzero(part.mask)) < MIN_PIXELS:
        return None
    fit = _fit_plane(part, sigma)
    if fit is None:
        return None
    scatter = np.sqrt(np.maximum(np.diag(fit[1]), 0.0) * part.bandwidth)
    return fit[0], scatter


def shift_strain(sp: Spectra, sigma: float) -> float | None:
    """How much the shift changes across the picture, in pixels per pixel of distance.

    The crop is cut into four quarters and the plane fitted to each. Left against
    right gives the change of both shifts along x, top against bottom along y; the
    centres of the two sides are half the width (height) apart. Each change has twice
    its scatter taken off, so noise does not make a strain. The largest of the changes
    is returned.

    A quarter whose plane could not be fitted (a black bar, a flat sky, too little detail
    for its own shift) does not vote. When all four quarters are read the two quarters of
    each side are averaged. When one is missing, only the pairs that lie side by side or
    one above the other and have both quarters read are compared, each quarter on its own.
    None when no such pair exists.
    """
    rows, columns = sp.shape
    r, c = rows // 2, columns // 2
    quarter = {
        (i, j): _part_shift(sp, slice(*a), slice(*b), sigma)
        for i, a in enumerate(((0, r), (r, rows)))
        for j, b in enumerate(((0, c), (c, columns)))
    }
    complete = all(q is not None for q in quarter.values())
    found: list[float] = []
    for axis, distance in ((1, columns / 2), (0, rows / 2)):
        # The quarters at the near and far side of this axis, in rows or columns of the grid.
        lines = [[(k, side) if axis == 1 else (side, k) for side in (0, 1)] for k in (0, 1)]
        if complete:
            sides = []
            for side in (0, 1):
                parts = [quarter[line[side]] for line in lines]
                sides.append(
                    (
                        (parts[0][0] + parts[1][0]) / 2,
                        np.sqrt(parts[0][1] ** 2 + parts[1][1] ** 2) / 2,
                    )
                )
            votes = [(sides[0], sides[1])]
        else:
            votes = [
                (quarter[near], quarter[far])
                for near, far in lines
                if quarter[near] is not None and quarter[far] is not None
            ]
        for (first, first_scatter), (second, second_scatter) in votes:
            change = np.abs(second - first)
            noise = 2 * np.hypot(first_scatter, second_scatter)
            for value, limit in zip(change, noise, strict=True):
                found.append(
                    float(max(0.0, value - limit)) / distance if np.isfinite(limit) else 0.0
                )
    return max(found) if found else None


def _correlation(sp: Spectra, fraction_x: float, fraction_y: float, sigma: float) -> float | None:
    """Cosine between the test and reference spectra, with the shift taken out.

    Taken in four rings of equal width below BAND and averaged. A ring counts when the
    reference's mean power in it is at least RING_SNR times that of the noise, sigma^2 E
    a bin; None when no ring counts.
    """
    radius = np.hypot(sp.fx, sp.fy)
    half = (radius > 0) & ((sp.fx > 0) | (sp.fy > 0))
    turn = np.exp(2j * np.pi * (sp.fx * fraction_x + sp.fy * fraction_y))
    aligned = (sp.cross * turn).real
    rings = []
    for k in range(4):
        ring = half & (radius > k * BAND / 4) & (radius <= (k + 1) * BAND / 4)
        if not np.any(ring) or float(sp.power[ring].mean()) < RING_SNR * sigma**2 * sp.energy:
            continue
        scale = math.sqrt(float(sp.power[ring].sum()) * float((np.abs(sp.test[ring]) ** 2).sum()))
        rings.append(float(aligned[ring].sum()) / scale if scale > 0 else 0.0)
    return sum(rings) / len(rings) if rings else None


_Fit = tuple[np.ndarray, np.ndarray, float, int, tuple[float, float], np.ndarray]


def _fit_plane(spectra: Spectra, sigma: float) -> _Fit | None:
    """Weighted least squares of phase = -2 pi (fx dx + fy dy) over the low band.

    Returns the shift, its covariance, the misfit, the bin count and the reach
    along each axis and the second moments of the frequencies the fit rests on (2 x 2, in
    cycles per pixel squared, weighted as the fit weighs them); None when too few bins
    qualify. A bin's phase variance is sigma^2 E / (2 |X|^2) for noise of level sigma in y,
    so the weights are the inverse of that. The misfit is sqrt(sum(r^2 / var) / (m - 2)), 1 when the
    straight line explains the phases as well as the noise says. The reach along
    an axis is the weighted root mean square bin index there.
    """
    radius = np.hypot(spectra.fx, spectra.fy)
    inside = (radius > 0) & (radius <= BAND) & ((spectra.fx > 0) | (spectra.fy > 0))
    power = spectra.power
    inside &= power > POWER_FLOOR * float(power.max())
    var = np.full(power.shape, np.inf)
    np.divide(sigma**2 * spectra.energy, 2 * power, out=var, where=power > 0)
    inside &= var <= PHASE_NOISE_MAX**2
    m = int(np.count_nonzero(inside))
    if m < 3:
        return None
    a = -2 * np.pi * np.stack([spectra.fx[inside], spectra.fy[inside]], axis=1)
    s = spectra.cross[inside]
    w = 1 / var[inside]
    shift = np.zeros(2)
    for _ in range(3):
        r = np.angle(s * np.exp(-1j * (a @ shift)))
        root = np.sqrt(w)
        step, *_ = np.linalg.lstsq(a * root[:, None], r * root, rcond=1e-8)
        shift = shift + step
    r = np.angle(s * np.exp(-1j * (a @ shift)))
    info = (a * w[:, None]).T @ a
    ridge = 1e-12 * float(np.trace(info))
    cov = np.linalg.inv(info + ridge * np.eye(2)) if ridge > 0 else np.full((2, 2), np.inf)
    misfit = math.sqrt(float((w * r * r).sum()) / (m - 2)) if m > 2 else math.inf
    index = (
        spectra.fx[inside] * spectra.shape[1],
        spectra.fy[inside] * spectra.shape[0],
    )
    reach = tuple(math.sqrt(float((w * k * k).sum() / w.sum())) for k in index)
    f = np.stack([spectra.fx[inside], spectra.fy[inside]], axis=1)
    moments = (f * w[:, None]).T @ f / float(w.sum())
    return shift, cov, misfit, m, (reach[0], reach[1]), moments


@dataclass(frozen=True)
class _Attempt:
    """One plane fit on the overlap that a given whole pixel part leaves."""

    whole: tuple[int, int]
    spectra: Spectra
    sigma: float
    fit: _Fit | None


def _attempt(pair: Pair, whole: tuple[int, int], first: Spectra) -> _Attempt | None:
    """Crops both pictures to what they share after `whole`, and fits the rest.

    None when too little is shared.
    """
    xc, yc, mc = (
        _crop(pair.x, whole, False),
        _crop(pair.y, whole, True),
        _crop(pair.usable, whole, True) & _crop(pair.usable, whole, False),
    )
    if min(xc.shape) < MIN_SIDE or int(np.count_nonzero(mc)) < MIN_PIXELS:
        return None
    spectra = first if whole == (0, 0) else _spectra(xc, yc, mc)
    # Blocks where a picture sits at a limit in either carry no noise of the kind measured
    # (black bars at 0 in both pictures give HH of exactly 0), and enough of them would pull
    # the median down to nothing.
    kept = _crop(pair.fit, whole, True) & _crop(pair.fit, whole, False)
    sigma = block_sigma(yc - xc, ~kept)
    sigma = SIGMA_FLOOR if sigma is None else max(sigma, SIGMA_FLOOR)
    return _Attempt(whole, spectra, sigma, _fit_plane(spectra, sigma))


@dataclass(frozen=True)
class _Settled:
    """A whole pixel part with its plane fit settled, and how well the pictures then correlate."""

    whole: tuple[int, int]
    spectra: Spectra
    sigma: float
    fit: _Fit | None
    refits: int
    correlation: float | None


def _settle(
    pair: Pair, whole: tuple[int, int], first: Spectra, refit: bool = True
) -> _Settled | None:
    """Fits the rest after `whole`, moves the whole pixel part by what the fit leaves over
    (up to MAX_REFITS times, none when `refit` is False), moves the reference's window with
    the scene (WINDOW_ROUNDS), and reads the correlation of the two spectra at the shift
    found. None when too little is shared after `whole`."""
    attempt = _attempt(pair, whole, first)
    if attempt is None:
        return None
    # On a smooth scene few bins carry the peak and it can land a pixel off. The plane
    # fit then finds a rest of about a pixel; moving the whole pixel part by that rest
    # and fitting again puts the rest back under half a pixel.
    refits = 0
    while refit and attempt.fit is not None and refits < MAX_REFITS:
        step = (round(float(attempt.fit[0][1])), round(float(attempt.fit[0][0])))
        if step == (0, 0):
            break
        again = _attempt(pair, (attempt.whole[0] + step[0], attempt.whole[1] + step[1]), first)
        if again is None or again.fit is None:
            break
        attempt, refits = again, refits + 1
    whole, spectra, sigma, fit = attempt.whole, attempt.spectra, attempt.sigma, attempt.fit
    # The same window on both pictures is itself detail that does not move, and pulls the
    # fraction towards 0. The reference's window has to move with the scene.
    for _ in range(WINDOW_ROUNDS):
        if fit is None or float(np.abs(fit[0]).max()) > MAX_FRACTION:
            break
        _, power, cross = _moved_reference(spectra, float(fit[0][0]), float(fit[0][1]))
        again_fit = _fit_plane(replace(spectra, power=power, cross=cross), sigma)
        if again_fit is None:
            break
        fit = again_fit
    correlation = (
        None if fit is None else _correlation(spectra, float(fit[0][0]), float(fit[0][1]), sigma)
    )
    return _Settled(whole, spectra, sigma, fit, refits, correlation)


def _first_that_correlates(
    pair: Pair, steps: list[tuple[int, int]], first: Spectra
) -> tuple[_Settled | None, int]:
    """The first candidate, in their order, whose pictures correlate by MIN_CORRELATION once
    its fit is settled (or whose misfit is under MAX_MISFIT_UNREAD when no correlation can be
    read); when none does, no shift (0, 0), fitted without a refit. The second value is how many
    candidates were fitted. The first normally passes, so nothing more is fitted then."""
    tried = 0
    for whole in steps:
        found = _settle(pair, whole, first)
        tried += 1
        if found is not None and found.fit is not None:
            if found.correlation is None:
                if found.fit[2] < MAX_MISFIT_UNREAD:
                    return found, tried
            elif found.correlation >= MIN_CORRELATION:
                return found, tried
    return _settle(pair, (0, 0), first, refit=False), tried + ((0, 0) not in steps)


@dataclass(frozen=True)
class _Direction:
    """How well the pictures read the shift along one direction (a unit vector x, y)."""

    vector: tuple[float, float]
    reach: float
    spread: float

    @property
    def measurable(self) -> bool:
        return (
            math.isfinite(self.spread)
            and self.spread <= MAX_SHIFT_SPREAD
            and (self.reach >= MIN_REACH)
        )


def _along(
    direction: np.ndarray,
    moments: np.ndarray,
    cov: np.ndarray,
    misfit: float,
    spectra: Spectra,
    fractions: tuple[float, float],
) -> _Direction:
    """The reach and the scatter of the shift along `direction`, as the axes have them.

    The reach is the root mean square of the frequencies along it, in bins: a bin is the
    inverse of the picture's size along the direction, 1 / sqrt((ux / columns)^2 + (uy / rows)^2)
    cycles per pixel apart, which for an axis is the reach in bins as before. The scatter is the
    axes' formula with the covariance along the direction and the window factor of that
    direction.
    """
    rows, columns = spectra.shape
    unit = (float(direction[0]), float(direction[1]))
    extent = math.hypot(unit[0] / columns, unit[1] / rows)
    reach = math.sqrt(max(float(direction @ moments @ direction), 0.0)) / extent
    holes = 1.0 - float(spectra.mask.mean())
    fraction = fractions[0] * unit[0] + fractions[1] * unit[1]
    spread = math.hypot(
        misfit
        * math.sqrt(
            _direction_bandwidth(spectra, unit) * max(float(direction @ cov @ direction), 0.0)
        ),
        HOLE_PULL * holes * abs(fraction),
    )
    return _Direction(unit, reach, spread)


def _pinned_scores(
    spectra: Spectra, sigma: float, fractions: tuple[float, float], vector: tuple[float, float]
) -> list[float]:
    """How much worse the pictures fit when the shift is moved along `vector`, by each of
    MOVES pixels both ways, than at `fractions`: (R_moved / R_found - 1) x the independent bins.

    R is what is left of y, once a gain is fitted, in the bins that lie more than ZONE bins
    of `vector` away from the line through the origin across `vector` (the bins of bands that
    run along `vector` lie on that line, and a move along them leaves their phase as it is),
    in the rings below BAND where the reference stands RING_SNR times over the noise there.
    The reference's window moves with the shift.
    """
    if sigma < PIN_MIN_NOISE:
        return []
    rows, columns = spectra.shape
    radius = np.hypot(spectra.fx, spectra.fy)
    half = (radius > 0) & ((spectra.fx > 0) | (spectra.fy > 0)) & (radius <= BAND)
    extent = math.hypot(vector[0] / columns, vector[1] / rows)
    away = np.abs(spectra.fx * vector[0] + spectra.fy * vector[1]) > ZONE * extent
    noise = sigma**2 * spectra.energy
    _, power0, _ = _moved_reference(spectra, *fractions)
    bins = np.zeros_like(half)
    for k in range(4):
        ring = half & away & (radius > k * BAND / 4) & (radius <= (k + 1) * BAND / 4)
        if np.any(ring) and float(power0[ring].mean()) >= PIN_SNR * noise:
            bins |= ring
    count = int(np.count_nonzero(bins))
    if count == 0:
        return []
    own = float((np.abs(spectra.test[bins]) ** 2).sum())

    def left(fx: float, fy: float) -> float:
        _, power, cross = _moved_reference(spectra, fx, fy)
        turn = np.exp(2j * np.pi * (spectra.fx * fx + spectra.fy * fy))
        along = float((cross * turn).real[bins].sum())
        reference = float(power[bins].sum())
        return own - along**2 / reference if reference > 0 else own

    found = left(*fractions)
    if found <= 0:
        return []
    independent = count / spectra.bandwidth
    return [
        (left(fractions[0] + sign * d * vector[0], fractions[1] + sign * d * vector[1]) / found - 1)
        * independent
        for d in MOVES
        for sign in (-1.0, 1.0)
    ]


def _cropped_spectra(pair: Pair, whole: tuple[int, int], first: Spectra) -> Spectra:
    """The spectra of the pictures cropped to what they share after `whole`."""
    if whole == (0, 0):
        return first
    return _spectra(
        _crop(pair.x, whole, False),
        _crop(pair.y, whole, True),
        _crop(pair.usable, whole, True) & _crop(pair.usable, whole, False),
    )


def _across_part(
    strong: _Direction, total: tuple[float, float], details: dict
) -> tuple[float, float]:
    """The shortest shift that has the movement across the bands that `total` has.

    The direction across points towards +x (towards +y when it is along y). The movement, its
    direction in degrees from the x axis towards the y axis and its scatter go into `details`.
    """
    vector = strong.vector
    sign = 1.0 if vector[0] > 0 or (vector[0] == 0 and vector[1] > 0) else -1.0
    unit = (sign * vector[0], sign * vector[1])
    across = total[0] * unit[0] + total[1] * unit[1]
    details["shift_across"] = across
    details["shift_across_spread"] = strong.spread
    details["direction_across_degrees"] = math.degrees(math.atan2(unit[1], unit[0]))
    return across * unit[0], across * unit[1]


def _measure(pair: Pair) -> Alignment:
    """Whole pixel part from the whitened cross-spectrum, then a plane fit for the rest.

    The candidate steps are taken in the order of what they leave of y, and the first whose
    pictures correlate by MIN_CORRELATION after its fit is the step; when none does, the step
    is (0, 0), not refitted, and the checks fail as they do for pictures that do not match."""
    h, w = pair.shape
    base_checks: tuple[Check, ...] = ()
    empty = Alignment(None, None, None, None, (0, 0), 0, None, (), (), None, {})
    n = int(np.count_nonzero(pair.usable))
    pixel_check = Check(
        "enough_pixels",
        min(h, w) >= MIN_SIDE and n >= MIN_PIXELS,
        f"{n} usable pixels in a {w} x {h} picture; {MIN_PIXELS} and {MIN_SIDE} a side wanted",
        n,
    )
    base_checks = (pixel_check, _few_left_out(pair.usable, FIT_LEFT_OUT))
    if not pixel_check.passed:
        return replace(empty, checks_x=base_checks, checks_y=base_checks)
    first = _spectra(pair.x, pair.y, pair.usable)
    flat_reference = float(pair.x[pair.usable].std()) <= SIGMA_FLOOR
    steps: list[tuple[int, int]] = []
    if not flat_reference and float(pair.y[pair.usable].std()) > SIGMA_FLOOR:
        steps = _whole_pixel_parts(first, (h, w))
    if not steps:
        flat = Check("has_structure", False, "a picture with no detail has no measurable shift")
        return replace(
            empty,
            checks_x=base_checks + (flat,),
            checks_y=base_checks + (flat,),
            spectra=first,
        )
    settled, tried = _first_that_correlates(pair, steps, first)
    if settled is None:
        short = Check(
            "enough_pixels", False, "after the whole pixel shift (0, 0) too little is shared"
        )
        # No shift is read, so no step is known either: nothing that crops after this may use it.
        return replace(empty, checks_x=base_checks + (short,), checks_y=base_checks + (short,))
    whole, spectra, sigma, fit = settled.whole, settled.spectra, settled.sigma, settled.fit
    refits = settled.refits
    details: dict[str, float | int | str | None] = {
        "whole_pixels_x": whole[1],
        "whole_pixels_y": whole[0],
        "band": BAND,
        "refits": refits,
        "steps_fitted": tried,
    }
    if fit is None:
        none = Check("has_structure", False, "too few bins rise above the noise to fit a shift")
        return replace(
            empty,
            spectra=first,
            checks_x=base_checks + (none,),
            checks_y=base_checks + (none,),
            details=details,
        )
    shift, cov, misfit, bins, reach, moments = fit
    # The misfit rescales the model's noise to what the phases show, so noise taken too
    # high, by scene detail the shift leaves in HH, does not carry into the spread.
    fractions = (float(shift[0]), float(shift[1]))
    holes = 1.0 - float(spectra.mask.mean())
    bandwidths = [_axis_bandwidth(spectra, 1), _axis_bandwidth(spectra, 0)]
    spreads = [
        math.hypot(
            misfit * math.sqrt(bandwidths[i] * float(cov[i, i])),
            HOLE_PULL * holes * abs(fractions[i]),
        )
        for i in range(2)
    ]
    strain = shift_strain(spectra, sigma)
    correlation = settled.correlation
    details.update(
        {
            "bins": bins,
            "misfit": misfit,
            "noise_assumed": sigma,
            "reach_x": reach[0],
            "reach_y": reach[1],
            "strain": strain,
            "correlation": correlation,
            "window_factor_x": bandwidths[0],
            "window_factor_y": bandwidths[1],
        }
    )
    plane = (
        Check(
            "plane_fits",
            strain is not None and strain <= MAX_STRAIN,
            "the shift read in the left and right halves, and in the top and bottom halves, "
            f"of the picture may differ by at most {MAX_STRAIN} pixel per pixel of distance "
            "between their centres; none could be read when the value is empty",
            strain,
        ),
        Check(
            "pictures_correlate",
            correlation is not None and correlation >= MIN_CORRELATION,
            f"the test picture's detail below {BAND} cycles per pixel should follow the "
            f"reference's with a correlation of at least {MIN_CORRELATION}, in the rings where the "
            "reference stands above the noise; none could be read when the value is empty",
            correlation,
        ),
    )
    # The pictures say least about the shift along one direction, the weaker eigenvector of the
    # second moments of the frequencies. Parallel bands that are neither upright nor level leave
    # it between the axes: each axis then looks measured (the bands' frequencies reach along
    # both), but a shift along the bands changes nothing, so only the movement across is known.
    _, vectors = np.linalg.eigh(moments)
    weak = _along(vectors[:, 0], moments, cov, misfit, spectra, fractions)
    strong = _along(vectors[:, 1], moments, cov, misfit, spectra, fractions)
    lean = math.degrees(math.atan2(min(map(abs, weak.vector)), max(map(abs, weak.vector))))
    details["direction_weakest_degrees"] = math.degrees(math.atan2(weak.vector[1], weak.vector[0]))
    details["reach_weakest"] = weak.reach
    details["spread_weakest"] = weak.spread if math.isfinite(weak.spread) else None
    only_across = (
        weak.reach < MIN_REACH
        and strong.measurable
        and lean > AXIS_LEAN
        and all(check.passed for check in plane)
    )
    if only_across:
        scores = _pinned_scores(spectra, sigma, fractions, (-strong.vector[1], strong.vector[0]))
        details["pinned_score_least"] = min(scores) if scores else None
        if scores and min(scores) >= MIN_PIN_SCORE:
            # The pictures themselves pin the shift along the weak direction: moved off by 3
            # pixels they fit worse by MIN_PIN_SCORE or more. The scatter along it is the move
            # over the root of the score. That is the scatter only if the score were the number
            # of scatters off the move is, squared, which needs a fit that is all noise and a
            # misfit that is quadratic in the move. Here the misfit left also holds what the
            # reference does not explain, which lowers the score, so the scatter is over-stated:
            # 0.047 to 0.061 pixel stated where 0.013 to 0.017 was real, on planted pictures.
            along = MOVES[0] / math.sqrt(min(scores[:2]))
            details["spread_pinned_along_weak"] = along
            details["spread_pinned_note"] = PINNED_NOTE
            for i in range(2):
                spreads[i] = max(spreads[i], abs(weak.vector[i]) * along)
            only_across = False
        elif not scores and weak.reach >= MIN_WEAK_REACH:
            # The pictures could not be asked, but the scene itself reaches along the weak
            # direction: a very smooth picture, not bands. Each axis is judged by its own checks.
            only_across = False
    out: list[tuple[float | None, float | None, tuple[Check, ...]]] = []
    for axis in range(2):
        name = "xy"[axis]
        measurable = (
            math.isfinite(spreads[axis])
            and spreads[axis] <= MAX_SHIFT_SPREAD
            and reach[axis] >= MIN_REACH
        )
        structure = Check(
            "has_structure",
            measurable,
            f"the shift along {name} needs detail that varies along {name}, over at least "
            f"{MIN_REACH:g} bins, and a scatter under {MAX_SHIFT_SPREAD} pixel",
            spreads[axis] if math.isfinite(spreads[axis]) else None,
        )
        rest = Check(
            "whole_pixel_step_found",
            abs(fractions[axis]) <= MAX_FRACTION,
            f"the part left after the whole pixel step should lie within {MAX_FRACTION}",
            abs(fractions[axis]),
        )
        total = (fractions[0] + whole[1]) if axis == 0 else (fractions[1] + whole[0])
        out.append(
            (
                total if measurable else None,
                spreads[axis] if measurable else None,
                base_checks + (structure, rest, *plane),
            )
        )
    if only_across:
        step = _across_part(strong, (fractions[0] + whole[1], fractions[1] + whole[0]), details)
        moved = _attempt(pair, (round(step[1]), round(step[0])), first)
        # With too little shared after the shortest step no step is known to the readers.
        whole, spectra = (0, 0), first
        if moved is not None:
            whole, spectra = moved.whole, moved.spectra
        details["whole_pixels_x"], details["whole_pixels_y"] = whole[1], whole[0]
        fixed = Check(
            "fixed_in_both_directions",
            False,
            "the pictures show detail that varies in one direction only (parallel bands that "
            "are neither upright nor level), so the shift along the bands cannot be read: "
            "shift_x and shift_y need it. Only the movement across the bands is known, "
            "shift_across pixels in the direction direction_across_degrees (from the x axis "
            "towards the y axis), and the readings of the pictures after this use the shortest "
            "shift that has it",
            weak.reach,
        )
        return Alignment(
            None,
            None,
            None,
            None,
            whole,
            bins,
            misfit,
            (*out[0][2], fixed),
            (*out[1][2], fixed),
            spectra,
            details,
            plane,
            step if moved is not None else None,
        )
    # A step along an axis whose shift is unknown is not known either: whatever crops the
    # pictures after this reads them with no step on that axis. Any step there was a pick
    # among steps that fit equally well, and the crop it made could drop one side of the picture.
    final = (whole[0] if out[1][0] is not None else 0, whole[1] if out[0][0] is not None else 0)
    if final != whole:
        whole = final
        details["whole_pixels_x"], details["whole_pixels_y"] = whole[1], whole[0]
        spectra = _cropped_spectra(pair, whole, first)
    return Alignment(
        out[0][0],
        out[1][0],
        out[0][1],
        out[1][1],
        whole,
        bins,
        misfit,
        out[0][2],
        out[1][2],
        spectra,
        details,
        plane,
    )


LINED_UP_HEAD = "the pictures were said to lie on each other"
LINED_UP_FAILED = f"{LINED_UP_HEAD}, but the measured shift says they do not: "
BROAD_AGREES = "the broad brightness of the two agrees"


def _broad_agreement(sp: Spectra) -> float | None:
    """The correlation of the two pictures over all bins below BAND at no shift, each bin
    weighted by its power: sum Re(S) / sqrt(sum |X|^2 x sum |Y|^2), both half planes.

    The rings' correlation compares the pictures' fine detail, which two roundings of a very
    smooth picture differ in; this one is led by the broad brightness that carries the power.
    """
    radius = np.hypot(sp.fx, sp.fy)
    band = (radius > 0) & (radius <= BAND)
    weight = sp.multiplicity[band]
    together = float((sp.cross.real[band] * weight).sum())
    alone = float((sp.power[band] * weight).sum()) * float(
        ((np.abs(sp.test[band]) ** 2) * weight).sum()
    )
    return together / math.sqrt(alone) if alone > 0 else None


def _lined_up_check(
    measured: Alignment, shape: tuple[int, int] | None = None, spectra: Spectra | None = None
) -> Check:
    """Whether the measured shift agrees with the user's word that the pictures lie on each other.

    It fails when a shift could be measured and is off 0 by more than LINED_UP_SHIFT plus
    LINED_UP_SCATTERS of its own scatters (for parallel bands, the movement across them); when
    the strain of the shift times half the longer side of the picture `shape`, how far apart the
    pictures are at the edge (a zoom or a turn about the centre has a mean shift of 0), is over
    LINED_UP_EDGE, where the rings correlate and both shifts are read (else the strain is
    scatter); or when the pictures'
    detail does not follow each other, unless the broad brightness still does (`_broad_agreement`
    of the `spectra` at no shift is LINED_UP_BROAD or more), as two roundings of a very smooth
    picture do not. It passes, and says so, when no shift could be measured. The value is the
    largest measured size of the shift, with the drift at the edge when that is over the limit,
    or None.
    """
    cases: list[tuple[str, float, float]] = []
    for name, value, spread in (
        ("x", measured.x, measured.spread_x),
        ("y", measured.y, measured.spread_y),
    ):
        if value is not None:
            cases.append((f"along {name}", abs(value), spread or 0.0))
    across = measured.details.get("shift_across")
    if isinstance(across, float):
        spread = measured.details.get("shift_across_spread")
        cases.append(
            ("across the bands", abs(across), spread if isinstance(spread, float) else 0.0)
        )
    correlation = next((c for c in measured.plane if c.name == "pictures_correlate"), None)
    unread = correlation is not None and correlation.value is not None
    # A shift or a strain is read from the same phases as the correlation: where the rings do not
    # correlate (very smooth pictures, two roundings) they are fits to scatter, and the verdict
    # rests on the correlation and the broad brightness alone.
    followed = unread and correlation is not None and correlation.passed
    ring_failed = unread and not followed
    off = [
        f"{what} {size:.3g} pixels, more than {LINED_UP_SHIFT:g} plus {LINED_UP_SCATTERS:g} of "
        f"its scatters ({spread:.2g})"
        for what, size, spread in cases
        if size > LINED_UP_SHIFT + LINED_UP_SCATTERS * spread and not ring_failed
    ]
    sizes_seen = [size for _, size, _ in cases]
    strain = next((c.value for c in measured.plane if c.name == "plane_fits"), None)
    # The strain compares the shifts of the four quarters. Where the whole picture is too smooth
    # for a shift along both axes its quarters are more so, and what they read is the rounding.
    whole_read = measured.x is not None and measured.y is not None
    if strain is not None and shape is not None and followed and whole_read:
        edge = strain * max(shape) / 2
        if edge > LINED_UP_EDGE:
            sizes_seen.append(edge)
            off.append(
                f"the pictures drift apart by {edge:.2g} pixels at the edge, more than "
                f"{LINED_UP_EDGE:g} (a zoom or a turn: the shift changes by {strain:.2g} pixel "
                "per pixel of distance)"
            )
    excused = ""
    if correlation is not None and correlation.value is not None and not correlation.passed:
        broad = None if spectra is None else _broad_agreement(spectra)
        if broad is not None and broad >= LINED_UP_BROAD:
            excused = (
                f"; the correlation of the rings is {correlation.value:.2g}, but {BROAD_AGREES} "
                f"(correlation {broad:.2g} below {BAND:g} cycles per pixel) and their fine detail "
                "could not be compared"
            )
        else:
            more = "" if broad is None else f", of the broad brightness {broad:.2g}"
            off.append(
                "the test picture's detail does not follow the reference's (correlation "
                f"{correlation.value:.2g}{more})"
            )
    largest = max(sizes_seen, default=None)
    if off:
        return Check("lined_up_as_said", False, LINED_UP_FAILED + "; ".join(off), largest)
    if not cases:
        return Check(
            "lined_up_as_said",
            True,
            f"{LINED_UP_HEAD}; could not be checked here: no shift could be measured, so nothing "
            f"in the pictures speaks against it{excused}",
            largest,
        )
    sizes = ", ".join(f"{what} {size:.3g}" for what, size, _ in cases)
    up_to = max(LINED_UP_SHIFT + LINED_UP_SCATTERS * spread for _, _, spread in cases)
    rest = ""
    if across is not None:
        rest = (
            "; only the movement across the parallel bands can be known, since a shift along "
            "them changes nothing in the pictures"
        )
    elif len(cases) < 2:
        rest = "; the shift along the other axis could not be measured"
    return Check(
        "lined_up_as_said",
        True,
        f"{LINED_UP_HEAD}; the measured shift ({sizes} pixels) is within the limit of "
        f"{up_to:.2g} pixel ({LINED_UP_SHIFT:g} plus {LINED_UP_SCATTERS:g} of its scatters): a "
        f"shift up to that size could not be told from 0{rest}{excused}",
        largest,
    )


def _lined_up(pair: Pair, measured: Alignment) -> Alignment:
    """The alignment the readers use when the pictures are said to lie on each other.

    The shift is exactly (0, 0): no whole step, no fraction, so nothing is resampled or cropped
    and the scatter of the shift adds nothing. Its spectra are those of the uncropped pictures;
    the measured ones may be those of a crop. The plane checks judge the measured shift, so
    `lined_up_as_said` takes their place.
    """
    spectra = measured.spectra if measured.whole == (0, 0) else None
    shared = int(np.count_nonzero(pair.usable))
    if spectra is None and min(pair.shape) >= MIN_SIDE and shared >= MIN_PIXELS:
        spectra = _spectra(pair.x, pair.y, pair.usable)
    return Alignment(
        0.0,
        0.0,
        0.0,
        0.0,
        (0, 0),
        measured.bins,
        measured.misfit,
        measured.checks_x,
        measured.checks_y,
        spectra,
        measured.details,
        (_lined_up_check(measured, pair.shape, spectra),),
        None,
        measured,
    )


def align(pair: Pair, *, aligned: bool = False) -> Alignment:
    """The shift of y against x, measured; with `aligned` the one the readers use is 0.

    `aligned` says the user knows the pictures lie on each other. The shift is measured as
    always (`shift_readings` reports it), and every reading after it is made at (0, 0).
    """
    measured = _measure(pair)
    return _lined_up(pair, measured) if aligned else measured


LINED_UP_SAID = "the pictures were said to lie on each other, so the shift is taken as 0 and known"


def shift_readings(alignment: Alignment) -> tuple[Result, Result]:
    if alignment.measured is not None:
        alignment = alignment.measured
    results = []
    for value, spread, checks, name in (
        (alignment.x, alignment.spread_x, alignment.checks_x, "shift_x"),
        (alignment.y, alignment.spread_y, alignment.checks_y, "shift_y"),
    ):
        results.append(
            Result(name, value, "pixels", spread, checks, alignment.details, SHIFT_BLIND_SPOTS)
        )
    return results[0], results[1]


# ---------- gain, offset and the noise left over ----------


@dataclass(frozen=True)
class Transfer:
    """The gain read at the coarse end of the transfer function, and what it rests on.

    `gain` is None when too few bins qualify. `curvature` is c in T(f) = g (1 + c f^2),
    in pixels squared. `spread` is the fit's, with the model error added in quadrature.
    `unknown_share` is the share of the band's power that had to be left out because
    the shift along an axis it varies along is not known. `test_mean` is the mean of
    y under the window, `reference_mean` that of x under the window moved by the
    fraction of a pixel, and `window_share` is sqrt(sum w^2) / sum w, with which
    independent noise of sd s moves a windowed mean by s * window_share.
    """

    gain: float | None
    curvature: float | None
    spread: float | None
    model_error: float | None
    bins: int
    dof: float
    unknown_share: float
    test_mean: float | None = None
    reference_mean: float | None = None
    window_share: float | None = None


def fit_transfer(alignment: Alignment) -> Transfer:
    """Reads the gain from the cross-spectrum below GAIN_BAND, with the shift taken out.

    A picture y = T * x(p - s) + n has Y = T(f) e^(-2 pi i f.s) X + N, so
    Re(S e^(+2 pi i f.s)) / sqrt(P) = T(f) sqrt(P) + noise, with S = Y conj(X) and
    P = |X|^2. The noise of every bin has the same variance, E sigma^2 / 2. A blur
    that keeps the mean has T(f) = g (1 + c f^2) to second order, so a least squares
    fit on sqrt(P) and sqrt(P) f^2 gives g from the coarse end only. Detail that the
    test picture lost does not pull it, as it pulls a pixel regression, which
    averages T over every frequency.
    """
    sp = alignment.spectra
    none = Transfer(None, None, None, None, 0, 0.0, 0.0)
    if sp is None:
        return none
    fraction_x = 0.0 if alignment.read_x is None else alignment.read_x - alignment.whole[1]
    fraction_y = 0.0 if alignment.read_y is None else alignment.read_y - alignment.whole[0]
    power, cross = sp.power, sp.cross
    rows, columns = sp.shape
    window = np.outer(_hann(rows), _hann(columns)) * sp.mask
    weight_sum = float(window.sum())
    test_mean = float((window * sp.test_values).sum()) / weight_sum if weight_sum > 0 else None
    reference_mean = float((window * sp.reference).sum()) / weight_sum if weight_sum > 0 else None
    window_share = math.sqrt(sp.energy) / weight_sum if weight_sum > 0 else None
    if fraction_x != 0 or fraction_y != 0:
        moved, power, cross = _moved_reference(sp, fraction_x, fraction_y)
        if weight_sum > 0:
            reference_mean = float((moved * sp.reference).sum()) / weight_sum
    means = (test_mean, reference_mean, window_share)
    radius = np.hypot(sp.fx, sp.fy)
    band = (radius > 0) & (radius <= GAIN_BAND) & ((sp.fx > 0) | (sp.fy > 0))
    band &= power > POWER_FLOOR * float(power.max())
    usable = band.copy()
    # Along an axis whose shift is not known only the fraction of a pixel is open, for
    # the whole pixel step is found from the peak. Bins within one step of 1/N on that
    # axis, which Hann leakage fills even for stripes, carry a phase error of at most
    # 2 pi (1/2) / N from it, under 0.03 rad for 100 pixels. Bins further out are left out.
    if alignment.read_x is None:
        usable &= np.abs(sp.fx) <= 1.01 / columns
    if alignment.read_y is None:
        usable &= np.abs(sp.fy) <= 1.01 / rows
    total = float(power[band].sum())
    left_out = 0.0 if total == 0 else float(power[band & ~usable].sum()) / total
    m = int(np.count_nonzero(usable))
    dof = (m - 2) / sp.bandwidth
    if m < 3 or dof < MIN_GAIN_DOF:
        return replace(none, bins=m, dof=max(dof, 0.0), unknown_share=left_out)
    turn = np.exp(2j * np.pi * (sp.fx[usable] * fraction_x + sp.fy[usable] * fraction_y))
    root = np.sqrt(power[usable])
    q = radius[usable] ** 2 / GAIN_BAND**2
    y = (cross[usable] * turn).real / root
    design = np.stack([root, root * q], axis=1)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    try:
        inverse = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return replace(none, bins=m, dof=dof, unknown_share=left_out)
    spread = math.sqrt(float(resid @ resid) / (m - 2) * sp.bandwidth * float(inverse[0, 0]))
    gain = float(coef[0])
    if gain == 0:
        return replace(none, bins=m, dof=dof, unknown_share=left_out)
    # The next term of a blur is c^2 f^4 / 2. Fitted on the two terms it lands partly
    # in g, by the first row of the least squares map of that column on the design.
    lands, *_ = np.linalg.lstsq(design, root * q**2, rcond=None)
    model_error = abs(float(lands[0]) * float(coef[1]) ** 2 / (2 * gain))
    return Transfer(
        gain,
        float(coef[1]) / gain / GAIN_BAND**2,
        math.hypot(spread, model_error),
        model_error,
        m,
        dof,
        left_out,
        *means,
    )


CURVATURE_NOTE = (
    "c in T(f) = gain * (1 + c f^2) with f in cycles per pixel; negative means fine "
    "detail is weaker in the test picture, positive that it is stronger"
)


def _unknown_fraction_error(alignment: Alignment) -> float:
    """Scatter, in full scale, that an unmeasured fraction of a pixel adds to the offset.

    Along an axis whose shift could not be measured the picture is not moved at all, and the
    whole pixel step along it is set to 0 as well, so the shift there is open to any size, not
    to half a pixel. This takes half a pixel either way, a uniform spread of sd 1/sqrt(12),
    which is what a step found by the peak would leave; it understates a shift of more pixels.
    The reference's mean slope along that axis turns the shift into brightness, which the
    offset then takes up (OFFSET_BLIND_SPOTS has a case where it is off by 0.9 level).
    """
    sp = alignment.spectra
    if sp is None or (alignment.read_x is not None and alignment.read_y is not None):
        return 0.0
    window = np.outer(_hann(sp.shape[0]), _hann(sp.shape[1])) * sp.mask
    weight_sum = float(window.sum())
    if weight_sum <= 0 or min(sp.shape) < 2:
        return 0.0
    total = 0.0
    for axis, known in ((1, alignment.read_x), (0, alignment.read_y)):
        if known is None:
            slope = float((window * np.gradient(sp.reference, axis=axis)).sum()) / weight_sum
            total += (slope / math.sqrt(12)) ** 2
    return math.sqrt(total)


def _limits_check(pair: Pair) -> Check:
    return Check(
        "limits_match",
        pair.mismatch <= MAX_LIMIT_MISMATCH,
        "pixels that sit at a limit in one picture and not in the other carry cut noise; "
        f"they may be at most {MAX_LIMIT_MISMATCH:.1%} of the usable pixels",
        pair.mismatch,
    )


def _near_holes(usable: np.ndarray) -> float:
    """The window weighted share of pixels with a value within HOLE_REACH of one with none.

    A hole does not move or blur with the scene, so around it the test picture and the
    moved reference differ, and what they differ by is spread over every ring. The weight
    is the Hann window's squared value, so holes at the border, which the window all but
    ignores, count little.
    """
    holes = ~usable
    if not holes.any():
        return 0.0
    reached = holes
    for axis in (0, 1):
        spread = reached.copy()
        for step in range(1, HOLE_REACH + 1):
            for sign in (1, -1):
                moved = np.roll(reached, sign * step, axis)
                edge = [slice(None), slice(None)]
                edge[axis] = slice(0, step) if sign == 1 else slice(-step, None)
                moved[tuple(edge)] = False
                spread |= moved
        reached = spread
    rows, columns = usable.shape
    wy, wx = _hann(rows) ** 2, _hann(columns) ** 2
    near = float(wy @ (reached & usable).astype(np.float32) @ wx)
    total = float(wy @ usable.astype(np.float32) @ wx)
    return near / total if total > 0 else 0.0


def _holes_check(pair: Pair) -> Check:
    near = _near_holes(pair.usable)
    return Check(
        "few_holes",
        near <= MAX_HOLE_SHARE,
        "pixels with no value do not move or blur with the scene, so the rings read the "
        f"picture around them wrongly; at most {MAX_HOLE_SHARE:.1%} of the window weight may "
        f"lie within {HOLE_REACH} pixels of one. The value is that share",
        near,
    )


def _rounding_check(pair: Pair, sp: Spectra) -> Check:
    """Whether the reference's own rounding to its stored steps could pull the gain.

    The rounding of a picture whose brightness varies by under a few levels is smooth and
    lies in the same band as the scene, and the test picture does not have it. Its power over
    all bins is that of white noise of one step, pixels * step^2 / 12 * E (times the sum of the
    squared luma weights, 0.562, for a picture of three channels, each rounded by itself), and the
    share is that over the reference's power in the band below BAND, both half planes; it sizes
    the pull.

    It is a warning, not a verdict. It cannot tell where the rounding error lies: it fires up to a
    spread of about two levels, and also on dark, textured references whose gain is right, where
    the error is spread over many bands and pulls little.
    """
    name = "reference_finer_than_its_steps"
    note = (
        "the reference's rounding to its stored steps, taken as pixels x step^2 / 12 x the "
        f"window's energy, may be at most {MAX_ROUNDING_SHARE:.0%} of its power below {BAND} "
        "cycles per pixel, or it counts as contrast of the reference that the test picture "
        "does not have and the gain reads low"
    )
    step = _credible_step(pair.reference)
    if step is None:
        return Check(name, True, note + "; the reference has no stored step, so nothing to count")
    radius = np.hypot(sp.fx, sp.fy)
    band = (radius > 0) & (radius <= BAND)
    power = float((sp.power * sp.multiplicity)[band].sum())
    if power <= 0:
        return Check(name, True, note + "; the reference has no power in the band")
    # The three channels are rounded each by itself, so the brightness (their weighted sum) holds
    # the sum of the squared weights of one step's variance.
    mixed = sum(w * w for w in LUMA_WEIGHTS) if pair.reference.channels == 3 else 1.0
    rounding = sp.pixels * mixed * (step / pair.reference.white) ** 2 / 12 * sp.energy
    share = rounding / power
    return Check(name, share <= MAX_ROUNDING_SHARE, note, share)


def gain_offset(pair: Pair, alignment: Alignment) -> tuple[Result, Result]:
    """Gain from the coarse end of the cross-spectrum, offset from windowed means.

    y(p) = g x(p - s) + o gives, under the window w, mean_w(y) = g mean_w'(x) + o, where
    w' is the window moved by the fraction of a pixel and both pictures are cropped to
    what they share. So o = mean_w(y) - g mean_w'(x). Independent noise of sd s moves
    a windowed mean by s sqrt(sum w^2) / sum w; the gain's scatter enters scaled by
    mean_w'(x).
    """
    x = pair.x[pair.usable]
    n = int(x.size)
    transfer = fit_transfer(alignment)
    checks = [_enough_pixels(n), _few_left_out(pair.usable, FIT_LEFT_OUT)]
    gain_unit, offset_unit = "ratio", "fraction of full scale"
    details: dict[str, float | int | str | None] = {
        "pixels": n,
        "bins": transfer.bins,
        "band": GAIN_BAND,
    }
    checks.extend(alignment.plane)
    checks.append(_limits_check(pair))
    if alignment.spectra is not None:
        checks.append(_rounding_check(pair, alignment.spectra))
        checks.append(
            Check(
                "enough_bins",
                transfer.gain is not None or transfer.dof >= MIN_GAIN_DOF,
                f"{transfer.dof:.1f} independent bins below {GAIN_BAND} cycles per pixel; "
                f"{MIN_GAIN_DOF} wanted",
                transfer.dof,
            )
        )
        checks.append(
            Check(
                "shift_known",
                transfer.unknown_share <= MAX_UNKNOWN_SHARE,
                LINED_UP_SAID
                if alignment.said
                else "bins that vary along an axis whose shift could not be measured are left out; "
                f"they may hold at most {MAX_UNKNOWN_SHARE:.0%} of the band's power",
                transfer.unknown_share,
            )
        )

    def nothing(contrast: Check) -> tuple[Result, Result]:
        both = tuple(checks + [contrast])
        return (
            Result("gain", None, gain_unit, None, both, details, GAIN_BLIND_SPOTS),
            Result("offset", None, offset_unit, None, both, details, OFFSET_BLIND_SPOTS),
        )

    note = "a reference with almost no contrast at low frequency does not fix the gain"
    sd_x = float(x.std()) if n else 0.0
    sp = alignment.spectra
    if (
        sd_x <= SIGMA_FLOOR
        or transfer.gain is None
        or transfer.spread is None
        or sp is None
        or transfer.test_mean is None
        or transfer.reference_mean is None
        or transfer.window_share is None
    ):
        return nothing(Check("reference_has_contrast", sd_x > SIGMA_FLOOR, note, sd_x))
    contrast = Check(
        "reference_has_contrast",
        transfer.spread <= MAX_GAIN_SPREAD,
        f"the gain's scatter must be under {MAX_GAIN_SPREAD}; {note}",
        transfer.spread,
    )
    if not contrast.passed:
        return nothing(contrast)
    gain = transfer.gain
    offset = transfer.test_mean - gain * transfer.reference_mean
    noise = block_sigma(sp.test_values - gain * sp.reference, ~sp.mask)
    offset_spread = math.sqrt(
        (transfer.reference_mean * transfer.spread) ** 2
        + ((noise or 0.0) * transfer.window_share) ** 2
        + _unknown_fraction_error(alignment) ** 2
    )
    details.update(
        {
            "curvature_c": transfer.curvature,
            "curvature_note": CURVATURE_NOTE,
            "model_error": transfer.model_error,
            "reference_sd": sd_x,
        }
    )
    checks.append(contrast)
    return (
        Result("gain", gain, gain_unit, transfer.spread, tuple(checks), details, GAIN_BLIND_SPOTS),
        Result(
            "offset", offset, offset_unit, offset_spread, tuple(checks), details, OFFSET_BLIND_SPOTS
        ),
    )


def _common_step(pair: Pair) -> float | None:
    """Spacing of d = y - x on the full-scale scale, when both pictures sit on a grid.

    The difference of two grids stays on the finer one when the coarser spacing
    is a whole multiple of it, which holds for 8-bit against 16-bit.
    """
    steps = [i.step / i.white for i in (pair.test, pair.reference) if i.step is not None]
    if len(steps) < 2:
        return None
    fine, coarse = min(steps), max(steps)
    ratio = coarse / fine
    return fine if abs(ratio - round(ratio)) <= 1e-3 * ratio else None


def added_noise(pair: Pair, gain: Result, alignment: Alignment) -> Result:
    """The median rule on the HH of what is left of y once the reference is taken out.

    Scene texture is in both pictures and cancels. When the gain agrees with 1
    within three of its spreads (or the spread floor) the remainder is d = y - x
    itself: the offset cancels in HH, and d stays on the grid of whole levels when
    both files do.
    Otherwise it is y - gain * x. The step-1 checks run on the remainder.
    """
    use_difference = (
        gain.value is None
        or gain.spread is None
        or abs(gain.value - 1) <= max(3 * gain.spread, SIGMA_FLOOR)
    )
    factor = 1.0 if use_difference or gain.value is None else gain.value
    values = np.where(pair.usable, pair.y - factor * pair.x, 0.0)
    remainder = replace(
        pair.test,
        luma=values.astype(np.float32),
        white=1.0,
        white_assumed=False,
        above_white=False,
        bit_depth=None,
        step=_common_step(pair) if use_difference else None,
        transfer_assumed=False,
        at_low=np.zeros_like(pair.usable),
        at_high=np.zeros_like(pair.usable),
        piled=pair.usable & ~pair.fit,
        invalid=~pair.usable,
        notes=(),
    )
    bands = compute_bands(remainder)
    level = noise_level(bands, remainder)
    checks = level.checks + cross_checks(
        remainder, clipped_fraction(remainder), whiteness_ratio(bands)
    )
    if not np.any(values[pair.usable]):
        # Identical pictures: a remainder of exactly 0 is the reading 0, not noise that
        # fell under the grid.
        checks = tuple(
            Check(c.name, True, "the remainder is exactly 0 everywhere", c.value)
            if c.name == "above_one_stored_step"
            else c
            for c in checks
        )
    if alignment.said:
        # Only the check of the user's word: the plane checks belong to the measured shift.
        checks += alignment.plane
    predicted = alignment.leak()
    allowed = max(MAX_LEAK_SHARE * (level.value or 0.0), SIGMA_FLOOR)
    shift_words = (
        "the shift (taken as 0 because the user said the pictures lie on each other)"
        if alignment.said
        else "the measured shift"
    )
    leak_note = (
        f"scene texture left by {shift_words} must stay under {MAX_LEAK_SHARE:.0%} "
        "of the reading; a shift that could not be measured counts as unknown"
    )
    if predicted is None:
        checks += (
            Check("texture_cancels", False, "the shift could not be measured; " + leak_note),
        )
    else:
        checks += (Check("texture_cancels", predicted <= allowed, leak_note, predicted),)
    details = dict(level.details)
    if _scale_unknown(pair):
        # Levels and PSNR need a full scale; the remainder was put on a scale of 1.
        details.pop("in_8bit_levels", None)
        details.pop("psnr_db", None)
    details["remainder"] = "difference" if use_difference else "y minus gain times x"
    details["gain_used"] = factor
    for label, image in (("test", pair.test), ("reference", pair.reference)):
        details[f"{label}_rounding_floor"] = (
            None if image.step is None else image.step / image.white / math.sqrt(12)
        )
    return replace(
        level,
        name="added_noise",
        unit="fraction of full scale",
        checks=checks,
        details=details,
        blind_spots=NOISE_BLIND_SPOTS,
    )


# ---------- detail kept per scale and the energy that is not in the reference ----------


@dataclass(frozen=True)
class _DetailRings:
    """The rings, the energy and bandwidth of the window over the pixels that carry noise,
    and whether the shift was known and taken out of the phase."""

    rings: list[Ring]
    energy: float
    bandwidth: float
    shift_read: bool


def _noise_window(pair: Pair, alignment: Alignment) -> tuple[float, float]:
    """E and the bandwidth of the window over the pixels that carry noise in the test picture.

    A pixel at a limit holds no noise, so it adds nothing to the energy of noise in a bin:
    E is the sum of squared window values over the others, not over all.
    """
    sp = alignment.spectra
    assert sp is not None
    free = _crop(pair.noisy, alignment.whole, True)
    if free.shape != sp.shape or bool(np.all(free | ~sp.mask)):
        return sp.energy, sp.bandwidth
    rows, columns = sp.shape
    w2 = (np.outer(_hann(rows), _hann(columns)) * sp.mask * free) ** 2
    energy = float(w2.sum())
    if energy <= 0:
        return 0.0, sp.bandwidth
    return energy, sp.pixels * float((w2 * w2).sum()) / energy**2


def _detail_rings(pair: Pair, alignment: Alignment, scale: float) -> _DetailRings | None:
    """The rings of the aligned spectra, or None when there are no spectra.

    With the shift unknown on an axis the phase is left as it is, and only the rings where
    the reference holds almost no power are kept (QUIET_POWER): the shift does not enter
    them, and they carry no transfer.
    """
    sp = alignment.spectra
    if sp is None:
        return None
    flat = float(sp.reference[sp.mask].std()) <= SIGMA_FLOOR
    shift_read = (alignment.read_x is not None and alignment.read_y is not None) or flat
    energy, bandwidth = _noise_window(pair, alignment)
    if energy <= 0:
        return _DetailRings([], 0.0, bandwidth, shift_read)
    # A reference with no detail needs no shift: nothing of it is taken out of the phase.
    fraction_x = 0.0 if alignment.read_x is None else alignment.read_x - alignment.whole[1]
    fraction_y = 0.0 if alignment.read_y is None else alignment.read_y - alignment.whole[0]
    _, shifted = _moved_spectrum(sp, fraction_x, fraction_y)
    # The phase is separable, so two short exponentials and an outer product do the work
    # of one over the whole plane.
    turn = np.exp(2j * np.pi * sp.fy[:, :1] * fraction_y) * np.exp(
        2j * np.pi * sp.fx[:1, :] * fraction_x
    )
    rings = ring_table(sp.test * turn, shifted, sp.fx, sp.fy, sp.shape[1], energy, bandwidth, scale)
    if not shift_read:
        rings = [
            replace(r, transfer=None, transfer_spread=None)
            for r in rings
            if r.power <= QUIET_POWER * r.variance * energy
        ]
    return _DetailRings(rings, energy, bandwidth, shift_read)


def detail_readings(
    pair: Pair, alignment: Alignment, gain: Result
) -> tuple[Result, Result, list[dict[str, Any]]]:
    """`detail_kept_half`, `unrelated_noise` and the rows of the detail curve.

    Each ring holds T, the transfer, and U, the variance per pixel of what is not in the
    reference (see detail.py). The curve is T over the gain; the half point is where it
    first falls through 0.5; the unrelated noise is the level of U that the highest
    rings agree on.
    """
    n = int(np.count_nonzero(pair.usable))
    checks: list[Check] = [_enough_pixels(n), _few_left_out(pair.usable, FIT_LEFT_OUT)]
    checks.extend(alignment.plane)
    checks.append(_limits_check(pair))
    checks.append(_holes_check(pair))
    sp = alignment.spectra
    g, g_spread = gain.value, gain.spread
    found = _detail_rings(pair, alignment, abs(g) if g else 1.0)
    rings = None if found is None else found.rings
    shift_read = found is not None and found.shift_read
    shift_check = Check(
        "shift_known",
        shift_read,
        LINED_UP_SAID
        if alignment.said
        else "the rings need the shift along both axes, to take it out of the phase",
    )
    half_base = [*checks, shift_check]
    if shift_read or found is None:
        noise_base = half_base
    else:
        noise_base = [
            *checks,
            Check(
                "shift_not_needed",
                True,
                "the shift is unknown, so only the rings where the reference holds almost no "
                f"power are read (under {QUIET_POWER:.0%} of the energy that is not in it); "
                "the shift does not enter them. The value is how many rings that is",
                len(found.rings),
            ),
        ]
    unit = "fraction of full scale"
    if found is None or rings is None or sp is None:
        return (
            Result(
                "detail_kept_half",
                None,
                "cycles per pixel",
                None,
                tuple(half_base),
                {},
                DETAIL_BLIND_SPOTS,
            ),
            Result(
                "unrelated_noise", None, unit, None, tuple(half_base), {}, UNRELATED_BLIND_SPOTS
            ),
            [],
        )
    # The gain's relative error moves every T over the gain together; the rings' own
    # scatters are independent, and half_point keeps the two apart.
    scale_error = abs((g_spread or 0.0) / g) if g else 0.0
    rows: list[tuple[int, float, float | None, float | None]] = []
    curve: list[dict[str, Any]] = []
    for ring in rings:
        over: float | None = None
        noise_part: float | None = None
        total: float | None = None
        if ring.transfer is not None and ring.transfer_spread is not None and g:
            over = ring.transfer / g
            noise_part = ring.transfer_spread / abs(g)
            total = math.hypot(noise_part, abs(over) * scale_error)
        rows.append((ring.index, ring.f, over, noise_part))
        curve.append(
            {
                "f": ring.f,
                "transfer_over_gain": over,
                "spread": total,
                "unrelated": math.sqrt(ring.variance),
                "unrelated_8bit_levels": _in_8bit_levels(pair, math.sqrt(ring.variance)),
                "bins": ring.bins,
            }
        )
    point, point_spread, reason = half_point(rows, scale_error)
    if g is None:
        point, point_spread, reason = None, None, "the gain could not be read"
    elif not shift_read:
        point, point_spread, reason = None, None, "the shift is unknown, so T could not be read"
    half_details: dict[str, float | int | str | None] = {
        "ring_width": RING_WIDTH,
        "wavelength_pixels": None if point is None else 1 / point,
        "reason": reason,
        "rings_read": sum(1 for r in rows if r[2] is not None),
    }
    # A curve that stays at or above one half in every ring that was read is a finding, that
    # no scale lost more than half its detail, and not a fault of the reading; but only when
    # it was read up to the finest detail. A curve that ends earlier says nothing of what
    # lies beyond it.
    read = [row for row in rows if row[2] is not None]
    never_below = (
        bool(read)
        and min(row[2] for row in read if row[2] is not None) >= 0.5
        and max(row[1] for row in read) >= FINEST_READ
    )
    half_checks = (
        *half_base,
        Check(
            "half_point_known",
            point is not None or never_below,
            reason or "the curve fell through one half between two rings that could be read",
            point,
        ),
    )
    kept = Result(
        "detail_kept_half",
        point,
        "cycles per pixel",
        point_spread,
        half_checks,
        half_details,
        DETAIL_BLIND_SPOTS,
    )
    plateau = noise_plateau(rings, found.bandwidth)
    if plateau is None:
        short = Check(
            "enough_rings",
            False,
            f"a ring of width {RING_WIDTH} cycles per pixel needs {MIN_PLATEAU_DOF:g} independent "
            "degrees of freedom to be tested, and none has",
        )
        none = Result(
            "unrelated_noise", None, unit, None, (*noise_base, short), {}, UNRELATED_BLIND_SPOTS
        )
        return kept, none, curve
    pooled, pooled_scatter, chosen = plateau
    level = math.sqrt(max(pooled, 0.0))
    tested = plateau_rings(rings, found.bandwidth)
    outside = 1 - len(chosen) / len(tested)
    noise_checks = (
        *noise_base,
        Check(
            "unrelated_is_white",
            not outside,
            "white noise leaves the same energy in every ring; rings that disagree with the "
            "highest ones hold something else, such as aliased detail or smoothed noise. "
            "The value is the share of tested rings below the first one that disagrees",
            outside,
        ),
    )
    total_bins = sum(r.bins for r in rings)
    all_rings = sum(r.bins * r.variance for r in rings) / total_bins
    noise_details: dict[str, float | int | str | None] = {
        "rings_tested": len(tested),
        "rings_agreeing": len(chosen),
        "agreeing_from_f": chosen[0].f,
        "all_rings_sd": math.sqrt(max(all_rings, 0.0)),
        "in_8bit_levels": _in_8bit_levels(pair, level),
    }
    unrelated = Result(
        "unrelated_noise",
        level,
        unit,
        pooled_scatter / (2 * level) if level > 0 else None,
        noise_checks,
        noise_details,
        UNRELATED_BLIND_SPOTS,
    )
    return kept, unrelated, curve


def _agrees_with(noise: Result, unrelated: Result) -> Check | None:
    """Whether added_noise and unrelated_noise agree within their scatters and a margin.

    None when either has no value: with no second reading there is nothing to compare.
    """
    if noise.value is None or unrelated.value is None:
        return None
    note = (
        "the noise left over once the reference is taken out should equal the energy that "
        "is not in the reference, within their scatters and "
        f"{NOISE_AGREEMENT:.0%} of the larger. Three reasons it does not: lost fine detail "
        "(counted by added_noise, not by unrelated_noise); noise that is uneven over the "
        "picture (added_noise is a median, so it reads the typical level, and "
        "unrelated_noise a mean square, so it reads the larger spots); outliers, which the "
        "median ignores and the mean square counts. The value is the difference in units of "
        "what is allowed"
    )
    scatter = math.hypot(noise.spread or 0.0, unrelated.spread or 0.0)
    allowed = (
        NOISE_AGREEMENT_SCATTERS * scatter
        + NOISE_AGREEMENT * max(noise.value, unrelated.value)
        + SIGMA_FLOOR
    )
    difference = noise.value - unrelated.value
    return Check(
        "agrees_with_unrelated_noise", abs(difference) <= allowed, note, difference / allowed
    )


def _with_agreement(noise: Result, unrelated: Result) -> Result:
    """`noise` with the agreement check and a detail that says which reading is larger.

    Without a value from unrelated_noise there is no check, and the details say so.
    """
    check = _agrees_with(noise, unrelated)
    if check is None or noise.value is None or unrelated.value is None:
        why = "not checked: unrelated_noise has no value, so there is nothing to compare with"
        return replace(noise, details={**noise.details, "agrees_with_unrelated_noise": why})
    larger = "added_noise" if noise.value > unrelated.value else "unrelated_noise"
    if noise.value == unrelated.value:
        larger = "equal"
    return replace(
        noise,
        checks=noise.checks + (check,),
        details={**noise.details, "larger_of_added_and_unrelated": larger},
    )


# ---------- the difference map ----------

MAP_BLIND_SPOTS = (
    "a blur takes more from fine detail than from coarse detail, so each tile fits three slopes, "
    "one for each of three bands of the reference, and a blur is read as lost detail; a loss "
    "that still changes inside one band leaves a little in the unrelated part (a Gaussian blur "
    "of 1 pixel on a scene with a 1/f spectrum left 0.2% of the squared difference there and "
    "one of 2 pixels left 0.8%; a picture halved and enlarged again left 5%, which is detail "
    "folded in by the resizing and not a loss)",
    "an object that moved, or a part of the picture that was redrawn, shares nothing with the "
    "reference at the same place: what the test picture shows there counts as unrelated and the "
    "reference's detail there as lost, in about equal measure (an object of 128 by 128 pixels "
    "gave 39% detail, 37% unrelated and 25% brightness of the squared difference, one of 64 by "
    "64 pixels 27%, 47% and 27%)",
    "noise alone gives each tile's detail part about rank sigma^2 on average, where rank is the "
    "number of band directions the tile holds, 3 for a tile with texture in all three bands, "
    "so with many tiles a share of the detail part is noise",
    "the tile is the unit: a difference smaller than a tile is averaged over it, and one that "
    "straddles two tiles is split between them",
    "one shift, gain and offset are used for the whole picture; a shift that changes across "
    "it (rotation, scaling, lens distortion) leaves detail in the unrelated part near the edges",
    "the fraction of a pixel is taken out with a windowed sinc that holds waves up to 0.4 "
    "cycles per pixel to 4e-4 of their amplitude; finer detail is attenuated and shows as lost",
    "pixels at a limit stay in, so a limit that cut one picture shows as a difference "
    "in brightness or detail",
    "a large bright patch pulls the one gain and offset of the whole picture: a patch of +20 "
    "levels over 200 by 200 pixels of a 960 by 540 picture gave a gain of 0.963 and an offset "
    "of +10.0 levels, so the 408 tiles it did not touch read dark (brightness part -5.3 levels "
    "on average, from -7.1 to -3.3), the 30 tiles inside it +14.5 and not +20, and 91% of the "
    "squared difference counted as brightness",
    "noise in the reference counts as lost detail, because the test picture does not have it: "
    "a clean picture against a reference with noise of 4 levels read 10% detail and 90% "
    "unrelated, and against noise of 8 levels 29% detail, while the same noise in the test "
    "picture left the detail part at 0.3%",
    "the map compares brightness only, the weighted sum of the colour channels (weights 0.2126, "
    "0.7152 and 0.0722) of the stored values, so a change of colour at equal brightness hardly "
    "shows, or does not show at all: a shift of up to 30 levels in the channels (12.9 levels "
    "rms per channel) that keeps the weighted sum gave 0.0000 in all three parts",
)


def _aligned_map_inputs(
    pair: Pair, alignment: Alignment
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int], tuple[bool, bool], int] | None:
    """x brought to y's place, the mask of pixels both have and the margin the kernel cuts.

    The pictures are cropped to what they share. The last item is the number of pixels of that
    crop that the resampling kernel cannot fill (its margin), which is a known crop and not
    missing data.
    """
    whole = alignment.whole
    fraction_rows = 0.0 if alignment.read_y is None else alignment.read_y - whole[0]
    fraction_columns = 0.0 if alignment.read_x is None else alignment.read_x - whole[1]
    y = _crop(pair.y, whole, True)
    x = _crop(pair.x, whole, False)
    test_ok = ~_crop(pair.test.invalid, whole, True)
    reference_ok = ~_crop(pair.reference.invalid, whole, False)
    x_s, (margin_rows, margin_columns) = diffmap.resample(x, fraction_rows, fraction_columns)
    if x_s.size == 0:
        return None
    rows, columns = y.shape
    inside = (
        slice(margin_rows, rows - margin_rows),
        slice(margin_columns, columns - margin_columns),
    )
    clear = diffmap.kernel_reach_clear(reference_ok, fraction_rows, fraction_columns)[inside]
    usable = test_ok[inside] & clear
    origin = (max(whole[0], 0) + margin_rows, max(whole[1], 0) + margin_columns)
    return (
        x_s,
        y[inside],
        usable,
        origin,
        (diffmap.moves(fraction_rows), diffmap.moves(fraction_columns)),
        rows * columns - (rows - 2 * margin_rows) * (columns - 2 * margin_columns),
    )


def _reference_limited(
    pair: Pair, alignment: Alignment, shape: tuple[int, int], origin: tuple[int, int]
) -> np.ndarray:
    """The pixels of the reference at a limit or on a pile-up, in the places of x_s (the shape of
    the aligned map arrays, whose first pixel is the test picture's `origin`)."""
    reference = pair.reference
    cut = _crop(reference.at_low | reference.at_high | reference.piled, alignment.whole, False)
    first = (origin[0] - max(alignment.whole[0], 0), origin[1] - max(alignment.whole[1], 0))
    return cut[first[0] : first[0] + shape[0], first[1] : first[1] + shape[1]]


def _credible_step(image: WorkingImage) -> float | None:
    """The stored step of a picture, in file units, or what a whole-number picture falls back to
    (1) when the step was read from fewer than four distinct values, as a flat picture with a
    few spikes gives: two values lie on any grid."""
    if image.step is None or image.bit_depth is None or image.step <= 1.0:
        return image.step
    sample = image.luma[~image.invalid][:1_000_000]
    return image.step if np.unique(sample).size >= 4 else 1.0


def _difference_step(pair: Pair, g: float) -> float | None:
    """The stored step of y - g x_s - b on the scale of full scale 1: the larger of the two
    pictures' steps (the reference's times |g|), None when neither picture has one."""
    steps = []
    test, reference = _credible_step(pair.test), _credible_step(pair.reference)
    if test is not None:
        steps.append(test / pair.test.white)
    if reference is not None:
        steps.append(abs(g) * reference / pair.reference.white)
    return max(steps, default=None)


ACROSS_ONLY = (
    "only the movement across parallel bands is known, not the shift along them, so the "
    "reference was moved by the shortest shift that has it and its fine texture stays in the "
    "difference as if the test picture had added it"
)


def difference_map(
    pair: Pair,
    alignment: Alignment,
    gain: Result,
    offset: Result,
    curve: list[dict[str, Any]] | None = None,
    strays: StrayPixels | None = None,
    bands: Banding | None = None,
    ringing: Ringing | None = None,
) -> tuple[list[Result], diffmap.DifferenceMap | None]:
    """Splits the aligned difference y - g x_s - b into brightness, detail and unrelated parts.

    x_s is the reference brought to y's place by the measured shift; g and b are the measured
    gain and offset, or 1 and 0 when the gain is unknown, as added_noise does. The three
    readings are the roots of the parts' mean squares, whose squares add up to the mean square
    of the aligned difference (diffmap.py has the identity). `strays` are the stray pixels of the
    test picture read alone, which the reading `stray_pixels_not_in_reference` starts from; they
    are searched here only when not given, and so are the band borders `bands` and the edges
    `ringing`, which `banding_added` and `ringing_added` start from.
    """
    names = tuple(f"difference_{part}" for part in diffmap.PARTS)
    unit = "fraction of full scale"
    gain_known = gain.value is not None and offset.value is not None
    g = float(gain.value) if gain_known and gain.value is not None else 1.0
    b = float(offset.value) if gain_known and offset.value is not None else 0.0
    flat = float(pair.x[pair.usable].std()) <= SIGMA_FLOOR if pair.usable.any() else True
    # Only the shift that was read counts: where only the movement across parallel bands is
    # known, the reference is moved by the shortest shift that has it (read_x, read_y), and what
    # lies along the bands stays in the difference as the reference's own texture.
    shift_read = (alignment.x is not None and alignment.y is not None) or flat
    across_only = alignment.across_step is not None and not shift_read
    inputs = _aligned_map_inputs(pair, alignment)
    n = 0
    split = None
    added = None
    patterns = None
    in_reference: tuple[PatternInReference, ...] | None = None
    missing: NotInReference | None = None
    alone: StrayPixels | None = None
    banded: BandingAdded | None = None
    alone_bands: Banding | None = None
    edges: AddedRinging | None = None
    origin = (0, 0)
    resampled = (False, False)
    margin = 0
    if inputs is not None:
        x_s, y, usable, origin, resampled, margin = inputs
        n = int(np.count_nonzero(usable))
        if n:
            split = diffmap.split_tiles(
                x_s, y, usable, g, b, gain_spread=(gain.spread or 0.0) if gain_known else 0.0
            )
            difference = y - g * x_s - b
            step = _difference_step(pair, g)
            if not across_only:
                added = added_strays(difference, usable, step, not _scale_unknown(pair))
            if shift_read:
                patterns = added_waves(difference, usable, step)
                in_reference = patterns_in_reference(patterns, y, g * x_s, usable)
                alone = strays if strays is not None else strays_of(pair.test)
                missing = not_in_reference(
                    alone, x_s, difference, usable, g, pair.test, origin[0], origin[1]
                )
                limited = _reference_limited(pair, alignment, x_s.shape, origin)
                alone_bands = bands if bands is not None else analyze_banding(pair.test)
                banded = banding_added(
                    alone_bands,
                    x_s,
                    usable,
                    limited,
                    g,
                    origin[0],
                    origin[1],
                )
                edges = ringing_added(
                    ringing if ringing is not None else analyze_ringing(pair.test),
                    x_s,
                    usable,
                    limited,
                    g,
                    origin[0],
                    origin[1],
                )
    # The kernel's margin is a known crop, stated in the details; only the pixels inside the area
    # it can fill count as left out, together with the part the whole pixel step takes.
    left_out = 1 - (n + margin) / pair.test.luma.size if inputs is not None else 1.0
    checks = (
        _enough_pixels(n),
        Check(
            "few_pixels_left_out",
            left_out <= MAX_EXCLUDED,
            "pixels with no value in either picture, the pixels within the kernel's reach of a "
            "hole of the reference and the part the whole pixel step takes from one picture are "
            "left out; the margin the resampling kernel cannot fill is a known crop, not counted",
            left_out,
        ),
        *alignment.plane,
        Check(
            "shift_measured",
            shift_read,
            LINED_UP_SAID
            if alignment.said
            else "the map moves the reference by the measured shift along both axes; an axis "
            "whose shift could not be measured is not moved, so the shift stays in the difference",
        ),
        _limits_check(pair),
        _holes_check(pair),
        Check(
            "gain_known",
            gain_known,
            "the gain and offset of the fit are used; when the gain could not be measured "
            "1 and 0 are used instead",
        ),
    )
    if split is None:
        empty = {"reason": "too few pixels"}
        return [
            Result("stray_pixels_added", None, "fraction", None, checks, empty, ADDED_BLIND_SPOTS),
            Result(
                NOT_IN_REFERENCE_NAME,
                None,
                "fraction",
                None,
                checks,
                empty,
                NOT_IN_REFERENCE_BLIND_SPOTS,
            ),
            Result(
                ADDED_WAVES_NAME, None, "patterns", None, checks, empty, ADDED_WAVES_BLIND_SPOTS
            ),
            Result(
                BANDING_ADDED_NAME,
                None,
                "fraction",
                None,
                checks,
                empty,
                BANDING_ADDED_BLIND_SPOTS,
            ),
            Result(
                ADDED_RINGING_NAME,
                None,
                "fraction of the edge height",
                None,
                checks,
                empty,
                ADDED_RINGING_BLIND_SPOTS,
            ),
            *(Result(name, None, unit, None, checks, empty, MAP_BLIND_SPOTS) for name in names),
        ], None
    total_ss = split.total_ss
    total_ms = total_ss / n
    shares = {p: (split.part_ss(p) / total_ss if total_ss > 0 else None) for p in diffmap.PARTS}
    unreadable = split.unreadable_tiles
    details: dict[str, float | int | str | None] = {
        "pixels": n,
        "total_mean_square": total_ms,
        "aligned_difference_rms": math.sqrt(total_ms),
        "aligned_difference_rms_in_8bit_levels": _in_8bit_levels(pair, math.sqrt(total_ms)),
        "brightness_share": shares["brightness"],
        "detail_share": shares["detail"],
        "unrelated_share": shares["unrelated"],
        "tiles": split.tiles,
        "unreadable_tiles": unreadable,
        "slope_note": (
            f"in {unreadable} of {split.tiles} tiles the slope t could not be read (its scatter "
            f"is above {diffmap.MAX_SLOPE_SPREAD:g} of the gain, or the reference has no "
            "contrast there, or too few pixels are left for the fit); there t = g, the detail "
            "part is 0, all the difference counts as unrelated and u^2 divides by n - 1"
        ),
        "bands": "the reference is split into three bands by Gaussian blurs of "
        f"{diffmap.BAND_SIGMAS[0]:g} and {diffmap.BAND_SIGMAS[1]:g} pixels (fine, middle, "
        "coarse); each tile fits one slope to each, and the detail part is what those slopes "
        "take away from the gain's copy",
        **{
            f"tiles_fitted_with_{k}_directions": int(
                np.count_nonzero((split.pixels > 0) & (split.rank == k))
            )
            for k in range(4)
        },
        "resampling_margin_pixels": margin,
        "gain_used": g,
        "offset_used": b,
        "resampling": "windowed sinc, "
        f"{2 * diffmap.KERNEL_HALF + 1} taps, along "
        + (
            " and ".join(
                axis for axis, moved in zip(("rows", "columns"), resampled, strict=True) if moved
            )
            or "no axis"
        ),
        "resampling_error": diffmap.KERNEL_ERROR if any(resampled) else None,
    }
    results = []
    for part, name in zip(diffmap.PARTS, names, strict=True):
        value = math.sqrt(split.mean_square(part))
        results.append(
            Result(
                name,
                value,
                unit,
                split.spread(part),
                checks,
                {**details, "in_8bit_levels": _in_8bit_levels(pair, value)},
                MAP_BLIND_SPOTS,
            )
        )
    fine = fine_detail_check(curve)
    scene_gone = (*checks, fine_detail_check(curve, NOT_IN_REFERENCE_NAME))
    waves_gone = (*checks, milder_fine_detail(fine, patterns, in_reference or ()))
    factor = None if _scale_unknown(pair) else 255.0
    files_factor = None if _scale_unknown(pair) else 255.0 / pair.test.white
    results.insert(
        0,
        added_reading(added, scene_gone, factor, margin)
        if added is not None
        else Result(
            "stray_pixels_added",
            None,
            "fraction",
            None,
            scene_gone,
            {"reason": ACROSS_ONLY},
            ADDED_BLIND_SPOTS,
        ),
    )
    results.insert(
        1,
        not_in_reference_reading(
            missing,
            alone,
            checks,
            files_factor,
            ACROSS_ONLY if across_only else NO_SHIFT,
        ),
    )
    results.insert(
        2,
        added_waves_reading(
            patterns,
            waves_gone,
            factor,
            None
            if shift_read
            else ACROSS_ONLY
            if across_only
            else "the shift could not be read along both axes, so the reference was not moved "
            "to the test picture's place and its scene stays in the difference",
            alignment.said,
            in_reference,
        ),
    )
    results.insert(
        3,
        banding_added_reading(
            banded,
            alone_bands,
            checks,
            ~pair.test.invalid,
            ACROSS_ONLY if across_only else BANDING_NO_SHIFT,
        ),
    )
    results.insert(
        4,
        ringing_added_reading(
            edges, checks, ACROSS_ONLY if across_only else ADDED_RINGING_NO_SHIFT
        ),
    )
    return results, diffmap.DifferenceMap(
        split,
        origin[0],
        origin[1],
        resampled,
        gain_known,
        added,
        patterns,
        in_reference,
        missing,
        banded,
        edges,
    )


def map_block(found: diffmap.DifferenceMap, pair: Pair) -> dict[str, Any]:
    """The `difference_map` entry of the comparison block."""
    s = found.split
    total = s.total_ss
    return {
        "tile_size": diffmap.TILE,
        "unit": "fraction of full scale",
        "in_8bit_factor": None if _scale_unknown(pair) else 255,
        "tile_rows": [int(v) + found.row0 for v in s.rows],
        "tile_columns": [int(v) + found.column0 for v in s.columns],
        "gain_used": s.gain,
        "offset_used": s.offset,
        "d": diffmap.grid_list(s.brightness),
        "t_over_g": diffmap.grid_list(s.slope_over_gain()),
        "u": diffmap.grid_list(s.unrelated),
        "band_sigmas": list(diffmap.BAND_SIGMAS),
        "band_t_over_g": {
            name: diffmap.grid_list(grid)
            for name, grid in zip(diffmap.BAND_NAMES, s.bands_over_gain(), strict=True)
        },
        "pixels": s.pixels.tolist(),
        "total_mean_square": total / s.total_pixels if s.total_pixels else None,
        "shares": {p: (s.part_ss(p) / total if total > 0 else None) for p in diffmap.PARTS},
        "unreadable_tiles": s.unreadable_tiles,
        "note": "t / g is null where the slope could not be read; there t = g, the detail part "
        "is 0 and all of the difference counts as unrelated. A band's t / g is null where its "
        "scatter, from the inverse of the 3 x 3 matrix of band products, is above "
        f"{diffmap.MAX_SLOPE_SPREAD:g} of the gain, or fewer than three directions were fitted",
        "top_tiles": found.top(),
        "stray_pixels_added": None
        if found.strays is None
        else added_block(
            found.strays, None if _scale_unknown(pair) else 255.0, found.row0, found.column0
        ),
        NOT_IN_REFERENCE_NAME: None
        if found.not_in_reference is None
        else not_in_reference_block(
            found.not_in_reference,
            None if _scale_unknown(pair) else 255.0 / pair.test.white,
        ),
        BANDING_ADDED_NAME: None
        if found.banding_added is None
        else banding_added_block(found.banding_added),
        ADDED_WAVES_NAME: None
        if found.waves is None
        else added_waves_block(
            found.waves, None if _scale_unknown(pair) else 255.0, found.in_reference
        ),
        ADDED_RINGING_NAME: None if found.ringing is None else ringing_added_block(found.ringing),
    }


@dataclass(frozen=True)
class Comparison:
    """Everything a comparison gives: the readings, the rows of the detail curve and the map."""

    results: list[Result]
    curve: list[dict[str, Any]]
    difference_map: diffmap.DifferenceMap | None
    pair: Pair
    # What was measured, and the check of the user's word, when the pictures were said to lie on
    # each other (aligned=True).
    measured: Alignment | None = None
    lined_up: Check | None = None

    @property
    def levels_factor(self) -> float | None:
        """What turns a fraction of full scale into 8-bit levels, None when levels mean nothing."""
        return None if _scale_unknown(self.pair) else 255.0


def compare_all(
    test: WorkingImage,
    reference: WorkingImage,
    *,
    aligned: bool = False,
    strays: StrayPixels | None = None,
    bands: Banding | None = None,
    ringing: Ringing | None = None,
) -> Comparison:
    """All readings of `test` against `reference`, the detail curve and the difference map.

    `aligned` says the pictures lie on each other (see `align`). `strays` are the stray pixels of
    `test` read alone (`report.analyze_all` gives them): pass them to spare a second search, which
    is made only when they are not given. `bands` are its band borders and `ringing` its edges, on
    the same terms.
    Raises ValueError when the pictures differ in size or in transfer.
    """
    pair = pair_images(test, reference)
    mean, rms = difference_readings(pair)
    alignment = align(pair, aligned=aligned)
    shift_x, shift_y = shift_readings(alignment)
    gain, offset = gain_offset(pair, alignment)
    noise = added_noise(pair, gain, alignment)
    kept, unrelated, curve = detail_readings(pair, alignment, gain)
    noise = _with_agreement(noise, unrelated)
    parts, found = difference_map(pair, alignment, gain, offset, curve, strays, bands, ringing)
    results = [mean, rms, shift_x, shift_y, gain, offset, noise, kept, unrelated, *parts]
    return Comparison(
        results,
        curve,
        found,
        pair,
        alignment.measured,
        alignment.plane[0] if alignment.said else None,
    )


def compare_with_curve(
    test: WorkingImage, reference: WorkingImage, *, aligned: bool = False
) -> tuple[list[Result], list[dict[str, Any]]]:
    """All readings of `test` against `reference`, and the rows of the detail curve.

    Raises ValueError when the pictures differ in size or in transfer.
    """
    found = compare_all(test, reference, aligned=aligned)
    return found.results, found.curve


def compare(test: WorkingImage, reference: WorkingImage, *, aligned: bool = False) -> list[Result]:
    """All readings of `test` against `reference`.

    Raises ValueError when the pictures differ in size or in transfer.
    """
    return compare_all(test, reference, aligned=aligned).results


def comparison_block(
    reference: WorkingImage,
    results: list[Result],
    curve: list[dict[str, Any]] | None = None,
    difference_map: dict[str, Any] | None = None,
    aligned: bool = False,
) -> dict[str, Any]:
    """The `comparison` entry of the report: the reference's description and the readings.

    `detail_curve` is a list of rows, one for each ring of frequency, with nulls where a
    value could not be read. `difference_map` is the map of `map_block`, when there is one.
    `aligned_by_the_user` is there when the pictures were said to lie on each other.
    """
    block = {
        "reference": {
            "source": reference.source,
            "width": reference.width,
            "height": reference.height,
            "channels": reference.channels,
            "bit_depth": reference.bit_depth,
            "white": reference.white,
            "transfer": reference.transfer,
            "transfer_assumed": reference.transfer_assumed,
            "notes": list(reference.notes),
            "sha256_file": reference.file_sha256,
            "sha256_pixels": pixel_sha256(reference),
            "sha256_pixels_covers": PIXEL_HASH_COVERS,
        },
        "results": [r.to_dict() for r in results],
        "detail_curve": curve if curve is not None else [],
    }
    if difference_map is not None:
        block["difference_map"] = difference_map
    if aligned:
        block["aligned_by_the_user"] = True
    return block
