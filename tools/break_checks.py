"""Breaks one rule of the analyzer at a time and expects the tests to turn red.

A test that stays green while its rule is broken proves nothing. Run this after
changing a rule or its test:

    uv run python tools/break_checks.py

To share the list between copies of the project that run side by side, give each
`--share I/N`: it runs every Nth break from the Ith. `BREAK_LAUNCHER` replaces the
`uv run` that starts pytest, for a copy that has no environment of its own.

Each entry is a label and the text edits that break the rule. The source files
are restored after every run, also when a run is interrupted. Do not edit
`src/` or run the tests in the same tree while this is running.
"""

import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "noise_analyzer"
M, IM, R, C = "measure.py", "image.py", "report.py", "cli.py"
CMP = "compare.py"
DET = "detail.py"
PNG = "png16.py"
DM = "diffmap.py"
MI = "mapimage.py"
RS, RD = "result.py", "readings.py"
PR = "pairs.py"
LOAD_ERRORS = "\n    except (OSError, ValueError, EOFError, Image.DecompressionBombError) as exc:\n"
SAME_FILE = "    if out is not None and out.exists() and out.samefile(args.image):\n"
PLAIN = "    if step is None:\n        return float(np.median(v))\n"
NO_SCALE = (
    "        if white is None:\n"
    '            raise ValueError(f"{arr.dtype} data has no obvious full scale; state it as white")\n'
)
ZERO_CELL = (
    "    if k == 0:\n        p0 = counts[0] / n\n        if p0 >= 1:\n            return 0.0\n"
    "        return MAD_K * (step / 2) / NormalDist().inv_cdf((1 + p0) / 2)\n"
)
TIED_SCATTER = (
    "variance = share * (1 - share) + pull**2 / 4 - 2 * pull * (min(share, 0.5) - share / 2)"
)
TO_EDGE = (
    "        if step is not None:\n            t = (max(0, round(t / step - 0.5)) + 0.5) * step\n"
)
BREAKS = [
    # the median
    ("plain median, grid ignored", [(M, PLAIN, "    if True:\n        return float(np.median(v))\n")]),
    ("one wild value switches the grid off", [(M, PLAIN, "    if step is None or float(v.max()) > _MAX_CELLS * step:\n        return float(np.median(v))\n")]),
    ("zero cell uses the even spread too", [(M, ZERO_CELL, "    if k == 0:\n        return float(n / 2 / counts[0] * step / 2)\n")]),
    ("cells rounded to even at their edges", [(M, "np.floor(v / step + 0.5)", "np.rint(v / step)")]),
    ("grid used only when nearly all values sit on it", [(M, " < _ON_GRID) >= 0.5)", " < _ON_GRID) >= 0.999)")]),
    ("next scale given the finest scale's cell", [(M, "coarse_step=image.step / 4 if gridded else None", "coarse_step=image.step / 2 if gridded else None")]),
    ("next scale's grid ignored", [(M, "coarse_step=image.step / 4 if gridded else None", "coarse_step=None")]),
    ("next scale not masked", [(M, "fine, coarse = np.abs(hh[~bad1]), np.abs(hh2[~bad2])", "fine, coarse = np.abs(hh[~bad1]), np.abs(hh2).ravel()")]),
    # checks on the noise level
    ("no check under one stored step", [(M, "                sigma >= one_step,\n", "                True,\n")]),
    ("no check for ties at the median", [(M, "                tied <= MAX_TIED,\n", "                True,\n")]),
    ("bell-curve check dropped", [(M, "                worst <= 1,\n", "                True,\n")]),
    ("bell curve compared at the 90% point only", [(M, "CURVE_POINTS = (0.25, 0.9)\n", "CURVE_POINTS = (0.9,)\n")]),
    ("bell curve compared at the 25% point only", [(M, "CURVE_POINTS = (0.25, 0.9)\n", "CURVE_POINTS = (0.25,)\n")]),
    ("wide allowance for the share gap", [(M, "MAX_SHARE_GAP = 0.01\n", "MAX_SHARE_GAP = 0.05\n")]),
    ("share scatter ignores its tie to sigma", [(M, TIED_SCATTER, "variance = share * (1 - share)")]),
    ("thresholds left inside grid cells", [(M, TO_EDGE, "")]),
    ("median's cell not compared", [(M, "            gaps.append((got / want - 1, MAX_CELL_GAP + 3 * chance))\n", "            pass\n")]),
    ("a cell with no predicted share divides by zero", [(M, "        if want > 0:\n", "        if True:\n")]),
    ("wide allowance for the median's cell", [(M, "MAX_CELL_GAP = 0.2\n", "MAX_CELL_GAP = 2.0\n")]),
    ("colour gain applied to locked channels", [(M, "mixes = image.channels >= 3 and bands.fine_step is None", "mixes = image.channels >= 3")]),
    ("8-bit levels given for a scale that does not fit", [(M, "    if not (image.white_assumed and image.above_white):\n", "    if True:\n")]),
    ("blind spots left off the reading", [(M, '"noise_level", sigma, "file units", spread, checks, details, NOISE_LEVEL_BLIND_SPOTS', '"noise_level", sigma, "file units", spread, checks, details')]),
    # spacing of stored values
    ("spacing taken from the data type", [(IM, "    if levels.size < 2 or levels.size > flat.size // 4:\n", "    if True:\n")]),
    ("smallest gap, not the commonest", [(IM, "    most = int(np.argmax(ends - starts))\n", "    most = 0\n")]),
    ("spacing not refined over a widening range", [(IM, "        if near.all():\n            break\n        reach *= 4\n", "        break\n")]),
    ("grid needs exact values (half floats fail)", [(IM, "_ON_GRID = 0.1\n", "_ON_GRID = 0.001\n")]),
    # limits
    ("no limit inferred from a pile-up", [(IM, "        ceiling = _piled_limit(levels, counts, highest=True)\n", "        ceiling = None\n")]),
    ("no lower limit inferred", [(IM, "        floor = _piled_limit(levels, counts, highest=False)\n", "        floor = None\n")]),
    ("channels pooled before looking for a limit", [(IM, "np.unique(picked[:, channel], return_counts=True)", "np.unique(picked.ravel(), return_counts=True)")]),
    ("last level always taken for a limit", [(IM, "    allowed = near * near / far\n", "    allowed = 0.0\n")]),
    ("pile-up rule leaves no room for chance", [(IM, "    chance = 3 * allowed * math.sqrt(4 / near + 1 / far) + 3 * math.sqrt(allowed)\n", "    chance = 0.0\n")]),
    ("pile-up needs three times what the tail allows", [(IM, "_PILE_MARGIN = 1.25\n", "_PILE_MARGIN = 3.0\n")]),
    ("pile-up called on a handful of pixels", [(IM, "_PILE_UP = 0.001\n", "_PILE_UP = 0.0\n")]),
    ("piled-up pixels measured", [(M, "bad = image.at_low | image.at_high | image.piled | image.invalid", "bad = image.at_low | image.at_high | image.invalid")]),
    ("piled-up pixels counted as clipped", [(M, "either = int(np.count_nonzero(image.at_low | image.at_high))", "either = int(np.count_nonzero(image.at_low | image.at_high | image.piled))")]),
    ("piled-up pixels left out of the clipping check", [(R, "share = float(np.mean(image.at_low | image.at_high | image.piled))", "share = float(np.mean(image.at_low | image.at_high))")]),
    ("16-bit scale taken as certain", [(IM, "bit_depth not in (1, 8)", "bit_depth not in (1, 8, 16)")]),
    # loading
    ("deep files let through", [(IM, "        if im.mode in _EIGHT_BIT_MODES | _TO_RGB_MODES and bits > 8:\n", "        if False:\n")]),
    ("deep ink files let through", [(IM, "_EIGHT_BIT_MODES | _TO_RGB_MODES and bits > 8", "_EIGHT_BIT_MODES and bits > 8")]),
    ("deep TIFF not recognised", [(IM, '    if im.format == "TIFF":\n', '    if im.format == "none":\n')]),
    ("deep PNM not recognised", [(IM, '    if im.format == "PPM":\n        return 16', '    if im.format == "none":\n        return 16')]),
    ("deep text PNM not recognised", [(IM, '(b"P2", b"P3", b"P5", b"P6")', '(b"P5", b"P6")')]),
    ("float map header read as a largest value", [(IM, '    return int(fields[3]) if fields[0] in (b"P2", b"P3", b"P5", b"P6") else None\n', "    return int(fields[3])\n")]),
    ("long header comments cut off", [(IM, "            line = f.readline()\n", "            line = f.readline(512)\n")]),
    ("deep SGI not recognised", [(IM, '    if im.format == "SGI":\n', '    if im.format == "none":\n')]),
    ("rescaled file read without a note", [(IM, '            notes.append(f"the reader rescaled values from a maximum of {maxval}")\n', "            pass\n")]),
    ("colour key ignored, colour", [(IM, '        elif key is not None and im.mode == "RGB":\n', "        elif False:\n")]),
    ("colour key ignored, grey", [(IM, "        if isinstance(key, int) and data.ndim == 2:\n", "        if False:\n")]),
    ("colour key ignored, one bit", [(IM, "            if data.dtype == bool:\n", "            if False:\n")]),
    ("low-depth key not stretched", [(IM, '            elif im.format == "PNG" and bits < 8:\n', "            elif False:\n")]),
    ("32-bit integer file read without a note", [(IM, '            notes.append("32-bit integer picture read as 16-bit")\n', "")]),
    ("CMYK read as colour plus alpha", [(IM, "        elif im.mode in _TO_RGB_MODES:\n", '        elif im.mode == "CMYK":\n            pass\n        elif im.mode in _TO_RGB_MODES:\n'),
                                        (IM, '_DIRECT_MODES | {"I"}', '_DIRECT_MODES | {"I", "CMYK"}')]),
    ("palette indices read", [(IM, '            im = im.convert("RGB" if key is None else "RGBA")\n', "            pass\n"),
                              (IM, '_DIRECT_MODES | {"I"}', '_DIRECT_MODES | {"I", "P"}')]),
    ("transparent pixels measured", [(IM, "        invalid |= clear\n", "")]),
    ("float32 overflow kept", [(IM, "    invalid |= overflowed\n    luma[overflowed] = 0.0\n", "")]),
    ("white not validated", [(IM, "    if white is not None and not (math.isfinite(white) and white > 0):\n", "    if False:\n")]),
    ("wide integers get a guessed scale", [(IM, NO_SCALE, "        if white is None:\n            white = 65535.0\n")]),
    ("negative integers accepted", [(IM, "        if int(arr.min()) < 0:\n", "        if False:\n")]),
    ("inexact whole numbers accepted", [(IM, "        if int(arr.max()) > _EXACT_FLOAT32:\n", "        if False:\n")]),
    ("no frame note", [(IM, "        if frames > 1:\n", "        if False:\n")]),
    ("no orientation note", [(IM, "        if orientation not in (None, 1):\n", "        if False:\n")]),
    # cross-checks
    ("wide whiteness margin", [(R, "WHITE_MARGIN = 0.03\n", "WHITE_MARGIN = 0.15\n")]),
    ("whiteness margin without the ratio's scatter", [(R, "    room = WHITE_MARGIN + 3 * white.spread\n", "    room = WHITE_MARGIN\n")]),
    ("small pictures vouch for white noise", [(R, "        blunt = white.spread / white.value > MAX_RATIO_SPREAD\n", "        blunt = False\n")]),
    ("a missing ratio passes", [(R, 'checks.append(Check("noise_is_white", constant, note))', 'checks.append(Check("noise_is_white", True, note))')]),
    ("a missing ratio fails even a constant picture", [(R, 'checks.append(Check("noise_is_white", constant, note))', 'checks.append(Check("noise_is_white", False, note))')]),
    ("pinned pixels stop a constant picture passing", [(R, "usable = image.luma[~(image.invalid | image.at_low | image.at_high | image.piled)]", "usable = image.luma[~image.invalid]")]),
    ("clipping check dropped", [(R, "            share <= MAX_CLIPPED,\n", "            True,\n")]),
    # the command
    ("report can overwrite the picture", [(C, SAME_FILE, "    if False:\n")]),
    ("overwrite guard compares names only", [(C, SAME_FILE, "    if out is not None and out.resolve() == Path(args.image).resolve():\n")]),
    ("refusals become tracebacks", [(C, LOAD_ERRORS, "\n    except KeyError as exc:\n")]),
    ("empty array file not caught", [(C, LOAD_ERRORS, "\n    except (OSError, ValueError) as exc:\n")]),
    ("missing report folder found only after the work", [(C, "    if out is not None and not out.parent.is_dir():\n", "    if False:\n")]),
    ("report path that is a folder found only after the work", [(C, "    if out is not None and out.is_dir():\n", "    if False:\n")]),
    ("verdict worded as a promise", [(C, '"all checks passed"', '"reliable"')]),
    ("whole-number input labelled float", [(C, 'f"full scale {image.white:g}"', '"float"')]),
    # the reference comparison: pairing
    ("size mismatch let through", [(CMP, "    if (test.width, test.height) != (reference.width, reference.height):\n", "    if False:\n")]),
    ("transfer mismatch let through", [(CMP, "    if test.transfer != reference.transfer:\n", "    if False:\n")]),
    ("reference's missing pixels measured", [(CMP, "usable = ~(test.invalid | reference.invalid)", "usable = ~test.invalid")]),
    ("pixels at a limit in the reference left out of the shift", [(CMP, "    usable = ~(test.invalid | reference.invalid)\n", "    usable = ~(test.invalid | reference.invalid | reference.at_low | reference.at_high)\n")]),
    ("pixels at a limit left out of the transfer", [(CMP, "    first = _spectra(pair.x, pair.y, pair.usable)\n", "    first = _spectra(pair.x, pair.y, pair.fit)\n")]),
    ("too many left-out pixels pass", [(CMP, "share <= MAX_EXCLUDED, why, share)", "True, why, share)")]),
    # the reference comparison: the difference
    ("PSNR of identical pictures not null", [(CMP, "psnr = -20 * math.log10(rms) if rms > 0 and not _scale_unknown(pair) else None", "psnr = -20 * math.log10(max(rms, 1e-300))")]),
    ("rms spread without the factor 2", [(CMP, "/ (2 * rms * math.sqrt(n))", "/ (rms * math.sqrt(n))")]),
    ("mean spread divides by n", [(CMP, "float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else None", "float(d.std(ddof=1)) / n if n > 1 else None")]),
    ("pinned pixels left out of the difference", [(CMP, "d = (pair.y - pair.x)[pair.usable]", "d = (pair.y - pair.x)[pair.fit]")]),
    ("8-bit levels given for an unknown scale", [(CMP, "    return None if _scale_unknown(pair) else value * 255", "    return value * 255")]),
    # the reference comparison: the shift
    ("no window on the shift", [(CMP, "    return np.sin(np.pi * (np.arange(n) + offset + 0.5) / n) ** 2\n", "    return np.ones(n)\n")]),
    ("mean not taken out before the window", [(CMP, "    return (values - mean) * weight\n", "    return values * weight\n")]),
    ("shift sign flipped", [(CMP, "a = -2 * np.pi * np.stack(", "a = 2 * np.pi * np.stack(")]),
    ("whole pixel part not removed", [(CMP, "whole = _whole_pixel_part(first, (h, w))", "whole = (0, 0)")]),
    ("overlap cropped the wrong way round", [(CMP, "        _crop(pair.x, whole, False),\n        _crop(pair.y, whole, True),\n", "        _crop(pair.x, whole, True),\n        _crop(pair.y, whole, False),\n")]),
    ("plane fitted over the whole band", [(CMP, "BAND = 0.25\n", "BAND = 0.49\n")]),
    ("noisy bins kept in the plane fit", [(CMP, "    inside &= var <= PHASE_NOISE_MAX**2\n", "")]),
    ("window leakage taken for detail", [(CMP, "            and reach[axis] >= MIN_REACH\n", "")]),
    ("shift spread ignores the window", [(CMP, "misfit * math.sqrt(bandwidths[i] * float(cov[i, i]))", "misfit * math.sqrt(float(cov[i, i]))")]),
    ("shift spread floored at the model's", [(CMP, "misfit * math.sqrt(bandwidths[i]", "max(misfit, 1.0) * math.sqrt(bandwidths[i]")]),
    ("any shift scatter taken as measurable", [(CMP, "            and spreads[axis] <= MAX_SHIFT_SPREAD\n", "")]),
    ("whole pixel step not checked", [(CMP, "            abs(fractions[axis]) <= MAX_FRACTION,\n", "            True,\n")]),
    ("small pictures given a shift", [(CMP, "        min(h, w) >= MIN_SIDE and n >= MIN_PIXELS,\n", "        True,\n")]),
    # the reference comparison: gain, offset and what a shift does to them
    ("unknown shift taken as zero", [(CMP, "        unknown = ((self.x is None) & (sp.fx != 0)) | ((self.y is None) & (sp.fy != 0))\n", "        unknown = np.zeros(sp.fx.shape, dtype=bool)\n")]),
    ("gain read from one term, so the blur pulls it", [(CMP, "    gain = float(coef[0])\n", "    gain = float(design[:, 0] @ y / (design[:, 0] @ design[:, 0]))\n")]),
    ("gain read from a wide band", [(CMP, "GAIN_BAND = 0.1\n", "GAIN_BAND = 0.3\n")]),
    ("shift not taken out of the cross-spectrum phase", [(CMP, "    turn = np.exp(2j * np.pi * (sp.fx[usable] * fraction_x + sp.fy[usable] * fraction_y))\n", "    turn = 1.0\n")]),
    ("shift taken out the wrong way round", [(CMP, "    turn = np.exp(2j * np.pi * (sp.fx[usable] * fraction_x", "    turn = np.exp(-2j * np.pi * (sp.fx[usable] * fraction_x")]),
    ("shift read through one window that does not move", [(CMP, "WINDOW_ROUNDS = 2\n", "WINDOW_ROUNDS = 0\n")]),
    ("reference read through the unmoved window", [(CMP, "    if fraction_x != 0 or fraction_y != 0:\n", "    if False:\n")]),
    ("model error left out of the gain's spread", [(CMP, "        math.hypot(spread, model_error),\n", "        spread,\n")]),
    ("gain spread ignores the window", [(CMP, "* sp.bandwidth * float(inverse[0, 0]))", "* float(inverse[0, 0]))")]),
    ("bins along an unknown axis not left out", [(CMP, "        usable &= np.abs(sp.fx) <= 1.01 / columns\n", "        pass\n")]),
    ("unknown shift share never fails", [(CMP, "                transfer.unknown_share <= MAX_UNKNOWN_SHARE,\n", "                True,\n")]),
    ("bin count never fails", [(CMP, "                transfer.gain is not None or transfer.dof >= MIN_GAIN_DOF,\n", "                True,\n")]),
    ("gain read from too few bins", [(CMP, "    if m < 3 or dof < MIN_GAIN_DOF:\n", "    if m < 3:\n")]),
    ("no contrast check", [(CMP, "        transfer.spread <= MAX_GAIN_SPREAD,\n", "        True,\n")]),
    ("offset spread without the gain's", [(CMP, "        (transfer.reference_mean * transfer.spread) ** 2\n", "        0.0\n")]),
    ("offset from the plain means of the pictures", [(CMP, "    offset = transfer.test_mean - gain * transfer.reference_mean\n", "    offset = float(pair.y[pair.usable].mean() - gain * pair.x[pair.usable].mean())\n")]),
    ("offset taken as if the gain were 1", [(CMP, "    offset = transfer.test_mean - gain * transfer.reference_mean\n", "    offset = transfer.test_mean - transfer.reference_mean\n")]),
    ("offset reference mean under the unmoved window", [(CMP, "            reference_mean = float((moved * sp.reference).sum()) / weight_sum\n", "            pass\n")]),
    ("offset spread without the pixel term", [(CMP, "        + ((noise or 0.0) * transfer.window_share) ** 2\n", "")]),
    ("offset spread without the unknown fraction", [(CMP, "        + _unknown_fraction_error(alignment) ** 2\n", "")]),
    ("limits check never fails", [(CMP, "        pair.mismatch <= MAX_LIMIT_MISMATCH,\n", "        True,\n")]),
    ("wide allowance for limits that differ", [(CMP, "MAX_LIMIT_MISMATCH = 0.01\n", "MAX_LIMIT_MISMATCH = 0.2\n")]),
    ("limits that differ counted from the test picture only", [(CMP, "usable & (limited_test ^ limited_reference)", "usable & limited_test")]),
    ("limits that match counted as different", [(CMP, "usable & (limited_test ^ limited_reference)", "usable & (limited_test | limited_reference)")]),
    ("missing pixels pull left out of the shift spread", [(CMP, "            HOLE_PULL * holes * abs(fractions[i]),\n", "            0.0,\n")]),
    ("plane checks left out of gain and offset", [(CMP, "    checks.extend(alignment.plane)\n    checks.append(_limits_check(pair))\n    if alignment.spectra is not None:\n", "    checks.append(_limits_check(pair))\n    if alignment.spectra is not None:\n")]),
    ("plane checks left out of the detail readings", [(CMP, "    checks.extend(alignment.plane)\n    checks.append(_limits_check(pair))\n    checks.append(_holes_check(pair))\n", "    checks.append(_limits_check(pair))\n    checks.append(_holes_check(pair))\n")]),
    ("limits check left out of the detail readings", [(CMP, "    checks.append(_limits_check(pair))\n    checks.append(_holes_check(pair))\n", "    checks.append(_holes_check(pair))\n")]),
    ("plane fits never fails", [(CMP, "strain is not None and strain <= MAX_STRAIN,", "True,")]),
    ("plane fits allows a wide strain", [(CMP, "MAX_STRAIN = 0.003\n", "MAX_STRAIN = 0.05\n")]),
    ("plane fits allows no strain at all", [(CMP, "MAX_STRAIN = 0.003\n", "MAX_STRAIN = 0.0003\n")]),
    ("strain without taking the scatter off", [(CMP, "float(max(0.0, value - limit)) / distance if np.isfinite(limit) else 0.0", "float(value) / distance")]),
    ("pictures that do not correlate pass", [(CMP, "correlation is not None and correlation >= MIN_CORRELATION,", "True,")]),
    ("a low correlation allowed", [(CMP, "MIN_CORRELATION = 0.4\n", "MIN_CORRELATION = -1.0\n")]),
    ("rings below the noise counted in the correlation", [(CMP, "        if not np.any(ring) or float(sp.power[ring].mean()) < RING_SNR * sigma**2 * sp.energy:\n", "        if not np.any(ring):\n")]),
    ("correlation taken without the shift", [(CMP, "    aligned = (sp.cross * turn).real\n", "    aligned = sp.cross.real\n")]),
    ("window factor fixed at the uniform scene's", [(CMP, "    bandwidths = [_axis_bandwidth(spectra, 1), _axis_bandwidth(spectra, 0)]\n", "    bandwidths = [spectra.bandwidth, spectra.bandwidth]\n")]),
    ("levels and PSNR kept for an unknown scale in the noise", [(CMP, "    if _scale_unknown(pair):\n        # Levels", "    if False:\n        # Levels")]),
    ("a remainder of zero fails its check", [(CMP, "    if not np.any(values[pair.usable]):\n", "    if False:\n")]),
    ("whole pixel step from the whitened peaks only", [(CMP, "    for z in (unit, spectra.cross):\n", "    for z in (unit,):\n")]),
    ("whole pixel step from the plain peaks only", [(CMP, "    for z in (unit, spectra.cross):\n", "    for z in (spectra.cross,):\n")]),
    ("whole pixel step never tries no shift", [(CMP, "    candidates = {(0, 0)}\n", "    candidates = set()\n")]),
    ("whole pixel step judged on y - x, not on the residual after a gain", [(CMP, "        found.append((math.sqrt(left / left_0), whole))\n", "        found.append((float((b - a).std()), whole))\n")]),
    ("whole pixel step candidates one pixel apart", [(CMP, "PEAK_CLEARANCE = 2\n", "PEAK_CLEARANCE = 0\n")]),
    ("whole pixel step with a tiny shared crop kept", [(CMP, "        if min(xc.shape) < MIN_SIDE or int(np.count_nonzero(mc)) < MIN_PIXELS:\n            continue\n", "")]),
    ("whole pixel step judged on a few pixels", [(CMP, "CANDIDATE_PIXELS = 1_000_000\n", "CANDIDATE_PIXELS = 100\n")]),
    ("noise level taken over the pixels at a limit too", [(CMP, "    kept = _crop(pair.fit, whole, True) & _crop(pair.fit, whole, False)\n", "    kept = mc\n")]),
    ("quarters that cannot be read stop the strain", [(CMP, "                if quarter[near] is not None and quarter[far] is not None\n", "                if all(q is not None for q in quarter.values())\n")]),
    ("crop mask taken from the test picture only", [(CMP, "\n        _crop(pair.usable, whole, True) & _crop(pair.usable, whole, False),\n", "\n        _crop(pair.usable, whole, True),\n")]),
    ("bins with fx = 0 dropped from the plane fit", [(CMP, "    inside = (radius > 0) & (radius <= BAND) & ((spectra.fx > 0) | (spectra.fy > 0))\n", "    inside = (radius > 0) & (radius <= BAND) & (spectra.fx > 0)\n")]),
    ("both signs of fy at fx = 0 kept in the gain", [(CMP, "    band = (radius > 0) & (radius <= GAIN_BAND) & ((sp.fx > 0) | (sp.fy > 0))\n", "    band = (radius > 0) & (radius <= GAIN_BAND)\n")]),
    ("step of a grid that is not a multiple used", [(CMP, "    return fine if abs(ratio - round(ratio)) <= 1e-3 * ratio else None\n", "    return fine\n")]),
    ("whole pixel part never refitted", [(CMP, "    while attempt.fit is not None and refits < MAX_REFITS:\n", "    while False:\n")]),
    ("refit moves the wrong axes", [(CMP, "        step = (round(float(attempt.fit[0][1])), round(float(attempt.fit[0][0])))\n", "        step = (round(float(attempt.fit[0][0])), round(float(attempt.fit[0][1])))\n")]),
    ("refit without a limit", [(CMP, "MAX_REFITS = 3\n", "MAX_REFITS = 30\n")]),
    ("texture check never fails", [(CMP, "predicted <= allowed", "True")]),
    ("remainder always the difference", [(CMP, "abs(gain.value - 1) <= max(3 * gain.spread, SIGMA_FLOOR)", "True")]),
    ("remainder always gain-corrected", [(CMP, "abs(gain.value - 1) <= max(3 * gain.spread, SIGMA_FLOOR)", "False")]),
    ("remainder gain-corrected for a gain the floor says is 1", [(CMP, "abs(gain.value - 1) <= max(3 * gain.spread, SIGMA_FLOOR)", "abs(gain.value - 1) <= 3 * gain.spread")]),
    ("leak without the HH filter", [(CMP, "        h2 = 4 * np.sin(np.pi * sp.fx) ** 2 * np.sin(np.pi * sp.fy) ** 2\n", "        h2 = 1.0\n")]),
    # the reference comparison: the noise left over
    ("wide texture allowance", [(CMP, "MAX_LEAK_SHARE = 0.2\n", "MAX_LEAK_SHARE = 50.0\n")]),
    ("pinned pixels kept in the remainder", [(CMP, "piled=pair.usable & ~pair.fit,", "piled=np.zeros_like(pair.usable),")]),
    ("noise level checks dropped from the remainder", [(CMP, "    checks = level.checks + cross_checks(", "    checks = cross_checks(")]),
    ("blind spots left off the added noise", [(CMP, "blind_spots=NOISE_BLIND_SPOTS,\n", "blind_spots=(),\n")]),
    # the reference comparison: the command and the report
    ("reference that cannot be read becomes a traceback", [(C, "        except (OSError, ValueError, EOFError, Image.DecompressionBombError) as exc:\n", "        except KeyError as exc:\n")]),
    ("reference that does not match becomes a traceback", [(C, "            compared = compare_all(image, reference)\n        except ValueError as exc:\n", "            compared = compare_all(image, reference)\n        except KeyError as exc:\n")]),
    ("report can overwrite the reference", [(C, "        if out.samefile(args.reference):\n", "        if False:\n")]),
    ("flags not applied to the reference", [(C, "load_image(args.reference, transfer=args.transfer, white=args.white)", "load_image(args.reference)")]),
    ("comparison block written without a reference", [(R, '    if comparison is not None:\n        report["comparison"] = comparison\n', '    report["comparison"] = comparison\n')]),
    ("help does not say both files", [(C, '16 bits. "\n        "With --reference it applies to both files",', '16 bits",')]),
    # detail kept per scale and the energy that is not in the reference: the ring statistics
    ("transfer read from the size of the cross term, not its real part", [(DET, "weights=(zk * np.conj(xk)).real", "weights=np.abs(zk * np.conj(xk))")]),
    ("ring variance without the factor of two", [(DET, "variance = 2 * float(residual[k]) / (energy * dof)", "variance = float(residual[k]) / (energy * dof)")]),
    ("ring placed at its plain mean radius", [(DET, "centre = float(weighted[k] / total[k]) if total[k] > 0 else float(plain[k] / m)", "centre = float(plain[k] / m)")]),
    ("rings of one bin kept", [(DET, "MIN_RING_BINS = 8\n", "MIN_RING_BINS = 1\n")]),
    ("bins at the Nyquist column counted twice", [(DET, "        keep &= ~((fx == 0.5) & (fy <= 0))\n", "        pass\n")]),
    ("bins of the fx = 0 column counted twice", [(DET, "    keep = (fx > 0) | ((fx == 0) & (fy > 0))\n", "    keep = fx >= 0\n")]),
    ("variance scatter without the bandwidth", [(DET, "return variance * math.sqrt(2 * bandwidth / dof)", "return variance * math.sqrt(2 / dof)")]),
    # the plateau of the unrelated energy
    ("plateau tests one side only", [(DET, "gap = abs(ring.variance - pooled)", "gap = ring.variance - pooled")]),
    ("plateau never stops", [(DET, "        if gap > PLATEAU_SCATTERS * math.hypot(own, shared) + VARIANCE_FLOOR:\n            break\n", "        if False:\n            break\n")]),
    ("plateau stops at once", [(DET, "PLATEAU_SCATTERS = 4.0\n", "PLATEAU_SCATTERS = 0.0\n")]),
    ("plateau tests rings of few degrees of freedom", [(DET, "MIN_PLATEAU_DOF = 40.0\n", "MIN_PLATEAU_DOF = 0.0\n")]),
    ("plateau has no floor for rounding of the arithmetic", [(DET, "VARIANCE_FLOOR = 1e-12\n", "VARIANCE_FLOOR = 0.0\n")]),
    ("plateau pools rings without their weights", [(DET, "pooled = (pooled * dof + ring.variance * ring.dof) / (dof + ring.dof)", "pooled = (pooled + ring.variance) / 2")]),
    # the half point
    ("half point line crosses the wrong level", [(DET, "    return f[0] + (t[0] - 0.5) / (t[0] - t[1]) * (f[1] - f[0])\n", "    return f[0] + (t[0] - 0.4) / (t[0] - t[1]) * (f[1] - f[0])\n")]),
    ("gap between rings not noticed", [(DET, "        if previous[0] != index - 1:\n", "        if False:\n")]),
    ("curve already below one half not noticed", [(DET, "        if previous is None:\n            return None, None, \"the curve is already", "        if False:\n            return None, None, \"the curve is already")]),
    ("half point crossing read upwards", [(DET, "        if value >= 0.5:\n", "        if value <= 0.5:\n")]),
    ("half point spread ignores the gain's error", [(DET, "return point, math.hypot(math.sqrt(total), scaled - point), None", "return point, math.sqrt(total), None")]),
    ("half point spread from one ring", [(DET, "        for j in range(2):\n", "        for j in range(1):\n")]),
    # the readings built from the rings
    ("agreement check never fails", [(CMP, '"agrees_with_unrelated_noise", abs(difference) <= allowed, note, difference / allowed', '"agrees_with_unrelated_noise", True, note, difference / allowed')]),
    ("wide margin on the agreement check", [(CMP, "NOISE_AGREEMENT = 0.10\n", "NOISE_AGREEMENT = 5.0\n")]),
    ("agreement check ignores the scatters", [(CMP, "NOISE_AGREEMENT_SCATTERS = 3.0\n", "NOISE_AGREEMENT_SCATTERS = 0.0\n")]),
    ("unrelated energy not tested for being the same in every ring", [(CMP, '            "unrelated_is_white",\n            not outside,\n', '            "unrelated_is_white",\n            True,\n')]),
    ("curve not divided by the gain", [(CMP, "            over = ring.transfer / g\n", "            over = ring.transfer\n")]),
    ("curve spread leaves out the gain's error", [(CMP, "total = math.hypot(noise_part, abs(over) * scale_error)", "total = noise_part")]),
    ("all rings energy taken as a plain mean over rings", [(CMP, "all_rings = sum(r.bins * r.variance for r in rings) / total_bins", "all_rings = sum(r.variance for r in rings) / len(rings)")]),
    ("unrelated noise given no 8-bit levels", [(CMP, '"in_8bit_levels": _in_8bit_levels(pair, level),', '"in_8bit_levels": None,')]),
    ("unrelated spread left as a variance spread", [(CMP, "pooled_scatter / (2 * level) if level > 0 else None", "pooled_scatter if level > 0 else None")]),
    ("wavelength of the half point not the inverse", [(CMP, '"wavelength_pixels": None if point is None else 1 / point,', '"wavelength_pixels": None if point is None else point,')]),
    ("shift left in the phase of the rings", [(CMP, "sp.test * turn, shifted", "sp.test, shifted")]),
    ("rings turned the wrong way", [(CMP, "    turn = np.exp(2j * np.pi * sp.fy[:, :1] * fraction_y)", "    turn = np.exp(-2j * np.pi * sp.fy[:, :1] * fraction_y)")]),
    ("rings read through the unmoved window", [(CMP, "    _, shifted = _moved_spectrum(sp, fraction_x, fraction_y)\n", "    _, shifted = _moved_spectrum(sp, 0.0, 0.0)\n")]),
    ("blind spots left off the unrelated noise", [(CMP, "        noise_details,\n        UNRELATED_BLIND_SPOTS,\n", "        noise_details,\n        (),\n")]),
    ("blind spots left off the half point", [(CMP, "        half_details,\n        DETAIL_BLIND_SPOTS,\n", "        half_details,\n        (),\n")]),
    ("a curve that never falls through one half called a failure", [(CMP, "            point is not None or never_below,\n", "            point is not None,\n")]),
    ("command does not say why there is no reading", [(C, "        if r.value is None and r.details.get(\"reason\"):\n", "        if False:\n")]),
    # the second round: reach of the curve, unknown shift, pinned areas, holes
    ("degrees of freedom keep one for T, not the bandwidth", [(DET, "        dof = 2 * m - bandwidth\n", "        dof = 2 * m - 1\n")]),
    ("limit on T's scatter ignores the gain", [(DET, "spread <= MAX_TRANSFER_SPREAD * abs(gain)", "spread <= MAX_TRANSFER_SPREAD")]),
    ("rings read whatever their scatter", [(DET, "MAX_TRANSFER_SPREAD = 0.1\n", "MAX_TRANSFER_SPREAD = 9.0\n")]),
    ("rings read only when nearly noise free", [(DET, "MAX_TRANSFER_SPREAD = 0.1\n", "MAX_TRANSFER_SPREAD = 0.002\n")]),
    ("a curve that ends early counts as read to the finest detail", [(DET, "FINEST_READ = 0.45\n", "FINEST_READ = 0.0\n")]),
    ("plateau rings counted without the bandwidth", [(DET, "return [r for r in rings if r.dof / bandwidth >= MIN_PLATEAU_DOF]", "return [r for r in rings if r.dof >= MIN_PLATEAU_DOF]")]),
    ("a curve that stays above one half called known whatever it reached", [(CMP, "        and max(row[1] for row in read) >= FINEST_READ\n", "        and True\n")]),
    ("a curve that cannot be read at one half called a finding", [(CMP, "        and min(row[2] for row in read if row[2] is not None) >= 0.5\n", "        and True\n")]),
    ("unknown shift gives no reason for the missing half point", [(CMP, "    elif not shift_read:\n", "    elif False:\n")]),
    ("agreement allowance takes the tenth of the added noise only", [(CMP, "        + NOISE_AGREEMENT * max(noise.value, unrelated.value)\n", "        + NOISE_AGREEMENT * noise.value\n")]),
    ("agreement check kept when there is nothing to compare", [(CMP, "    if noise.value is None or unrelated.value is None:\n        return None\n", "    if noise.value is None or unrelated.value is None:\n        return Check('agrees_with_unrelated_noise', True, 'nothing to compare')\n")]),
    ("agreement details name the wrong reading as larger", [(CMP, 'larger = "added_noise" if noise.value > unrelated.value else "unrelated_noise"', 'larger = "added_noise" if noise.value < unrelated.value else "unrelated_noise"')]),
    ("agreement note leaves out outliers", [(CMP, '"unrelated_noise a mean square, so it reads the larger spots); outliers, which the "', '"unrelated_noise a mean square, so it reads the larger spots); which the "')]),
    ("shift unknown keeps every ring, not the quiet ones", [(CMP, "            if r.power <= QUIET_POWER * r.variance * energy\n", "            if True\n")]),
    ("shift unknown reads no ring", [(CMP, "QUIET_POWER = 0.02\n", "QUIET_POWER = 0.0\n")]),
    ("shift unknown still shows a transfer", [(CMP, "            replace(r, transfer=None, transfer_spread=None)\n", "            r\n")]),
    ("flat reference with no shift not allowed", [(CMP, "    shift_read = (alignment.x is not None and alignment.y is not None) or flat\n    energy, bandwidth", "    shift_read = alignment.x is not None and alignment.y is not None\n    energy, bandwidth")]),
    ("noise energy taken over every pixel", [(CMP, "    energy, bandwidth = _noise_window(pair, alignment)\n", "    energy, bandwidth = sp.energy, sp.bandwidth\n")]),
    ("noise bandwidth taken over every pixel", [(CMP, "    return energy, sp.pixels * float((w2 * w2).sum()) / energy**2\n", "    return energy, sp.bandwidth\n")]),
    ("noise energy counts the pixels at a limit in the reference", [(CMP, "        usable & ~limited_test,\n    )", "        usable & ~(limited_test | limited_reference),\n    )")]),
    ("holes check never fails", [(CMP, "        near <= MAX_HOLE_SHARE,\n", "        True,\n")]),
    ("holes allowed up to half the window", [(CMP, "MAX_HOLE_SHARE = 0.002\n", "MAX_HOLE_SHARE = 0.5\n")]),
    ("holes counted with no reach", [(CMP, "HOLE_REACH = 2\n", "HOLE_REACH = 0\n")]),
    ("holes counted with no window weight", [(CMP, "    near = float(wy @ (reached & usable).astype(np.float32) @ wx)\n    total = float(wy @ usable.astype(np.float32) @ wx)\n", "    near = float((reached & usable).sum())\n    total = float(usable.sum())\n")]),
    ("holes check left out of the detail readings", [(CMP, "    checks.append(_holes_check(pair))\n    sp = alignment.spectra\n    g, g_spread", "    sp = alignment.spectra\n    g, g_spread")]),
    ("moved windows never shared", [(CMP, "SAME_FRACTION = 1e-6\n", "SAME_FRACTION = -1.0\n")]),
    ("moved windows shared whatever the fraction", [(CMP, "SAME_FRACTION = 1e-6\n", "SAME_FRACTION = 1.0\n")]),
    ("steps judged without the no shift comparison", [(CMP, "        if left_0 <= 0 or left >= left_0:\n", "        if False:\n")]),
    ("step score is the residual, not the ratio to no shift", [(CMP, "        found.append((math.sqrt(left / left_0), whole))\n", "        found.append((math.sqrt(left), whole))\n")]),
    ("no shift scores zero", [(CMP, "            found.append((1.0, whole))\n", "            found.append((0.0, whole))\n")]),
    ("unknown axis keeps its whole step", [(CMP, "    final = (whole[0] if out[1][0] is not None else 0, whole[1] if out[0][0] is not None else 0)\n", "    final = whole\n")]),
    ("unknown axis step zeroed on the wrong axis", [(CMP, "    final = (whole[0] if out[1][0] is not None else 0, whole[1] if out[0][0] is not None else 0)\n", "    final = (whole[0] if out[0][0] is not None else 0, whole[1] if out[1][0] is not None else 0)\n")]),
    ('png signature not checked', [(PNG, '    if data[:8] != SIGNATURE:\n', '    if False:\n')]),
    ('png chunk checksums not checked', [(PNG, '        if zlib.crc32(tag + body) != crc:\n', '        if False:\n')]),
    ('png checksum over the data only', [(PNG, 'zlib.crc32(tag + body) != crc', 'zlib.crc32(body) != crc')]),
    ('png chunk running past the file not refused', [(PNG, '        if length > 2**31 - 1 or end + 4 > len(data):\n', '        if False:\n')]),
    ('png size limit not applied', [(PNG, '    if expected > MAX_INFLATED:\n', '    if False:\n')]),
    ('png size limit too small', [(PNG, 'MAX_INFLATED = 2**30\n', 'MAX_INFLATED = 2**20\n')]),
    ('png size limit too large', [(PNG, 'MAX_INFLATED = 2**30\n', 'MAX_INFLATED = 2**40\n')]),
    ('png inflated without a cap', [(PNG, 'stream.decompress(deflated, expected + 1)', 'stream.decompress(deflated)')]),
    ('png bytes after the stream allowed', [(PNG, ' or stream.unconsumed_tail or stream.unused_data:\n', ':\n')]),
    ('png stream with no end allowed', [(PNG, '    if len(raw) < expected or not stream.eof:\n', '    if len(raw) < expected:\n')]),
    ('png short data allowed', [(PNG, '    if len(raw) < expected or not stream.eof:\n', '    if False:\n')]),
    ('png filter type 5 allowed', [(PNG, '    if present - {0, 1, 2, 3, 4}:\n', '    if False:\n')]),
    ('png interlace allowed', [(PNG, '    if interlace != 0:\n', '    if False:\n')]),
    ('png other depths allowed', [(PNG, '    if depth != 16 or colour not in _CHANNELS:\n', '    if False:\n')]),
    ('png zero size allowed', [(PNG, '    if not (0 < width < 2**31 and 0 < height < 2**31):\n', '    if False:\n')]),
    ('png only the first IDAT used', [(PNG, 'deflated = b"".join(body for tag, body in chunks if tag == b"IDAT")', 'deflated = next(body for tag, body in chunks if tag == b"IDAT")')]),
    ('png pixels read little endian', [(PNG, '.view(">u2")', '.view("<u2")')]),
    ('png sub filter reads the row above', [(PNG, 'guess = np.where(kind == 1, left, guess)', 'guess = np.where(kind == 1, up, guess)')]),
    ('png up filter reads the left', [(PNG, 'guess = np.where(kind == 2, up, guess)', 'guess = np.where(kind == 2, left, guess)')]),
    ('png average rounds up', [(PNG, 'mean = (left.astype(np.uint16) + up) >> 1', 'mean = (left.astype(np.uint16) + up + 1) >> 1')]),
    ('png average wraps at 8 bits', [(PNG, 'mean = (left.astype(np.uint16) + up) >> 1', 'mean = (left + up) >> 1')]),
    ('png average of left and corner', [(PNG, 'mean = (left.astype(np.uint16) + up) >> 1', 'mean = (left.astype(np.uint16) + corner) >> 1')]),
    ('png paeth ties go to the corner before up', [(PNG, 'np.where(near_b <= near_c, up, corner)', 'np.where(near_b < near_c, up, corner)')]),
    ('png paeth left ignores the corner distance', [(PNG, 'take_a = (near_a <= near_b) & (near_a <= near_c)', 'take_a = near_a <= near_b')]),
    ('png paeth distances wrap at 8 bits', [(PNG, 'a, b, c = left.astype(np.int16), up.astype(np.int16), corner.astype(np.int16)', 'a, b, c = left, up, corner')]),
    ('png upper left read one pixel too far left', [(PNG, 'corner = as_strided(padded[here - row_step - bpp :], *diag)', 'corner = as_strided(padded[here - row_step :], *diag)')]),
    ('png filters undone only for none and sub rows', [(PNG, '        if 4 in present:\n', '        if False:\n')]),
    ('png animated file not noticed', [(PNG, '        if tag == b"acTL" and len(body) >= 4:\n', '        if False:\n')]),
    ('png transparency chunk of the wrong size allowed', [(PNG, '            if len(body) != 6:\n', '            if False:\n')]),
    ('png 16-bit grey sent to the colour reader', [(PNG, 'head[25] in _CHANNELS', 'True')]),
    ('png colour reader not used', [(IM, '    if is_colour_16(head):\n', '    if False:\n')]),
    ('png transparent colour makes the others clear', [(IM, 'np.where(clear, 0, 65535)', 'np.where(clear, 65535, 0)')]),
    ('png transparent colour needs one channel only', [(IM, 'clear = np.all(data == np.array(png.key, dtype=np.uint16), axis=2)', 'clear = np.any(data == np.array(png.key, dtype=np.uint16), axis=2)')]),
    ('png animated note left out', [(IM, '    if png.frames > 1:\n', '    if False:\n')]),
    ('png exif rotation not named', [(IM, '    if orientation not in (None, 1):\n        notes.append(f"EXIF orientation {orientation} was not applied")\n    data = png.pixels', '    data = png.pixels')]),
    ('png exif block that cannot be read stops the load', [(IM, '    except (SyntaxError, ValueError, OSError, KeyError, struct.error):\n        return None\n', '    except KeyError:\n        return None\n')]),
    ('shift blind spot about aliased pictures left out', [(CMP, '"on an enlarged or aliased picture the stated scatter is too small, because aliased detail "', '"on a picture the stated scatter is too small, because aliased detail "')]),
    ('unrelated blind spot about the window weight left out', [(CMP, '5.31 levels, the window weighted one 8.29 ', '5.3 levels, the window weighted one 8.3 ')]),
    ('map tiles stop one pixel short', [(DM, 'np.linspace(0, n, count + 1)', 'np.linspace(0, n - 1, count + 1)')]),
    ('map tiles half the size', [(DM, 'TILE = 32\n', 'TILE = 16\n')]),
    ('map tiles twice the size', [(DM, 'TILE = 32\n', 'TILE = 64\n')]),
    ('map brightness part leaves out the gain', [(DM, 'd = (mean_y + cy) - gain * (mean_x + cx) - offset', 'd = (mean_y + cy) - (mean_x + cx) - offset')]),
    ('map brightness part leaves out the offset', [(DM, 'd = (mean_y + cy) - gain * (mean_x + cx) - offset', 'd = (mean_y + cy) - gain * (mean_x + cx)')]),
    ('map brightness part not times the pixels', [(DM, 'level_ss = n * d * d', 'level_ss = d * d')]),
    ('map slope over the variance of y', [(DM, 'slope = cxy / cxx\n', 'slope = cxy / cyy\n')]),
    ('map unrelated part keeps what the slope explains', [(DM, 'free = cyy - cxy * cxy / cxx\n', 'free = cyy\n')]),
    ('map slope read whatever its scatter', [(DM, '            & (spread <= MAX_SLOPE_SPREAD * abs(gain))\n', '            & (spread >= 0)\n')]),
    ('map slope scatter allowed up to 10 gains', [(DM, 'MAX_SLOPE_SPREAD = 0.1\n', 'MAX_SLOPE_SPREAD = 10.0\n')]),
    ('map slope read in a flat tile', [(DM, '            & (cxx > n * FLAT_SD**2)\n', '            & (cxx > 0)\n')]),
    ('map top tiles smallest first', [(DM, 'np.argsort(-per_tile, axis=None', 'np.argsort(per_tile, axis=None')]),
    ('map top tiles four', [(DM, 'def top_tiles(split: TileSplit, count: int = 5)', 'def top_tiles(split: TileSplit, count: int = 4)')]),
    ('map top tile x and y swapped', [(DM, '"x": int(split.columns[j]),\n                "y": int(split.rows[i]),', '"x": int(split.rows[i]),\n                "y": int(split.columns[j]),')]),
    ('map top tile names the smallest part', [(DM, 'PARTS[int(np.argmax(stack[:, i, j]))]', 'PARTS[int(np.argmin(stack[:, i, j]))]')]),
    ('map top tiles not moved to picture coordinates', [(DM, '{**tile, "x": int(tile["x"]) + self.column0, "y": int(tile["y"]) + self.row0}', 'tile')]),
    ('map kernel not scaled to sum 1', [(DM, '    return w / w.sum()\n', '    return w\n')]),
    ('map kernel looks the wrong way', [(DM, '    t = -fraction - m\n', '    t = fraction - m\n')]),
    ('map kernel short', [(DM, 'KERNEL_HALF = 12\n', 'KERNEL_HALF = 3\n')]),
    ('map kernel window too gentle', [(DM, 'KAISER_BETA = 8.0\n', 'KAISER_BETA = 3.0\n')]),
    ('map stated kernel error too small', [(DM, 'KERNEL_ERROR = 4e-4\n', 'KERNEL_ERROR = 1e-5\n')]),
    ('map every fraction resampled', [(DM, 'NO_FRACTION = 1e-4\n', 'NO_FRACTION = 0.0\n')]),
    ('map fractions under a tenth not resampled', [(DM, 'NO_FRACTION = 1e-4\n', 'NO_FRACTION = 0.1\n')]),
    ('map margin of the kernel not cut', [(DM, '    return out[margins[0] : rows - margins[0], margins[1] : columns - margins[1]], margins\n', '    return out, margins\n')]),
    ('map response turned the wrong way', [(DM, 'np.exp(2j * np.pi * freqs[:, None] * m[None, :])', 'np.exp(-2j * np.pi * freqs[:, None] * m[None, :])')]),
    ('map holes never reach into the kernel', [(DM, '        if moves(fraction) and bad.any():\n', '        if False:\n')]),
    ('map holes reach one pixel short', [(DM, 'bad = _any_in_reach(bad, KERNEL_HALF, axis)', 'bad = _any_in_reach(bad, KERNEL_HALF - 1, axis)')]),
    ('map scatter of the unrelated part without the 2', [(DM, 'var = 2 * s2**2 * np.maximum(dof, 0)', 'var = s2**2 * np.maximum(dof, 0)')]),
    ('map scatter counts unreadable tiles in the detail part', [(DM, 'counted = self.readable if part == "detail" else self.pixels > 0', 'counted = self.pixels > 0')]),
    ('map fraction along x is the whole shift', [(CMP, 'fraction_columns = 0.0 if alignment.x is None else alignment.x - whole[1]', 'fraction_columns = 0.0 if alignment.x is None else alignment.x')]),
    ('map fraction along y is the whole shift', [(CMP, 'fraction_rows = 0.0 if alignment.y is None else alignment.y - whole[0]', 'fraction_rows = 0.0 if alignment.y is None else alignment.y')]),
    ('map fractions swapped between the axes', [(CMP, 'fraction_rows = 0.0 if alignment.y is None else alignment.y - whole[0]', 'fraction_rows = 0.0 if alignment.x is None else alignment.x - whole[1]')]),
    ('map gain taken as 1', [(CMP, 'g = float(gain.value) if gain_known and gain.value is not None else 1.0', 'g = 1.0')]),
    ('map offset taken as 0', [(CMP, 'b = float(offset.value) if gain_known and offset.value is not None else 0.0', 'b = 0.0')]),
    ('map origin leaves out the kernel margin', [(CMP, 'origin = (max(whole[0], 0) + margin_rows, max(whole[1], 0) + margin_columns)', 'origin = (max(whole[0], 0), max(whole[1], 0))')]),
    ('map holes of the test picture not left out', [(CMP, 'usable = test_ok[inside] & clear', 'usable = clear')]),
    ('map holes of the reference not left out', [(CMP, 'usable = test_ok[inside] & clear', 'usable = test_ok[inside]')]),
    ('map block gives the slope, not the slope over the gain', [(CMP, '"t_over_g": diffmap.grid_list(s.slope_over_gain()),', '"t_over_g": diffmap.grid_list(s.slope),')]),
    ('map block tile rows not moved to picture coordinates', [(CMP, '"tile_rows": [int(v) + found.row0 for v in s.rows],', '"tile_rows": [int(v) for v in s.rows],')]),
    ('map shift check always passes', [(CMP, '            shift_read,\n            "the map moves the reference', '            True,\n            "the map moves the reference')]),
    ('map needs no reference', [(C, '    if map_path is not None and args.reference is None:\n', '    if False:\n')]),
    ('map may overwrite an input', [(C, '        if map_path.exists() and any(map_path.samefile(i) for i in inputs):\n', '        if False:\n')]),
    ('map file name not checked', [(C, '        if map_path.suffix.lower() != ".png":\n', '        if False:\n')]),
    ('map may name a folder', [(C, '        if map_path.is_dir():\n', '        if False:\n')]),
    ('map may overwrite the report', [(C, '        if out is not None and map_path.resolve() == out.resolve():\n', '        if False:\n')]),
    ('map line names the smallest part', [(C, '    kind = max(shares, key=lambda p: shares[p])\n', '    kind = min(shares, key=lambda p: shares[p])\n')]),
    ('map picture orange and blue swapped', [(MI, 'LOW = np.array([33, 102, 172], dtype=np.float64)\n', 'LOW = np.array([230, 97, 1], dtype=np.float64)\n')]),
    ('map picture hatch left out', [(MI, '    area[hatch & ~line] = HATCH_GROUND\n    area[hatch & line] = HATCH_LINE\n', '    pass\n')]),
    ('map picture detail scale around 0', [(MI, '_diverging(np.nan_to_num(ratio - 1) / half_t)', '_diverging(np.nan_to_num(ratio) / half_t)')]),
    ('map picture unrelated scale not scaled', [(MI, '_sequential(np.nan_to_num(u) / top_u)', '_sequential(np.nan_to_num(u) / (top_u * 4))')]),
    ('map picture margin not grey', [(MI, 'NO_VALUE = np.array([170, 170, 170], dtype=np.uint8)\n', 'NO_VALUE = np.array([255, 255, 255], dtype=np.uint8)\n')]),
    ('map picture linear values shown as stored', [(MI, '    if transfer == "linear":\n', '    if False:\n')]),
    ("a step must leave under half of what no shift leaves", [(CMP, "        if left_0 <= 0 or left >= left_0:\n", "        if left_0 <= 0 or 2 * left >= left_0:\n")]),
    ("a step must beat no shift by a chance margin", [(CMP, "        if left_0 <= 0 or left >= left_0:\n", "        if left_0 <= 0 or (left_0 / left - 1) * 50 < 20:\n")]),
    ("a step that leaves more than no shift is kept", [(CMP, "        if left_0 <= 0 or left >= left_0:\n", "        if left_0 <= 0:\n")]),
    ("a shift that cannot be fitted keeps the step", [(CMP, '        details["whole_pixels_x"] = details["whole_pixels_y"] = 0\n        return replace(\n            empty,\n            spectra=first,', '        return replace(\n            empty,\n            whole=whole,\n            spectra=spectra,')]),
    ("a shift that cannot be fitted keeps its step in the details", [(CMP, '        details["whole_pixels_x"] = details["whole_pixels_y"] = 0\n', "")]),
    ("offset blind spot about a ramp left out", [(CMP, '"a ramp across the picture cannot tell a shift from an offset: the offset takes up the "', '"a picture cannot tell a shift from an offset: the offset takes up the "')]),
    ("png long thin files not limited", [(PNG, "    if width + height > MAX_SIDE_SUM:\n", "    if False:\n")]),
    ("png long thin limit counts only the width", [(PNG, "    if width + height > MAX_SIDE_SUM:\n", "    if width > MAX_SIDE_SUM:\n")]),
    ("png long thin limit a tenth too small", [(PNG, "MAX_SIDE_SUM = 200_000\n", "MAX_SIDE_SUM = 20_000\n")]),
    ("png long thin limit too large", [(PNG, "MAX_SIDE_SUM = 200_000\n", "MAX_SIDE_SUM = 400_000\n")]),
    ("png a damaged stream is not a value error", [(PNG, "    except zlib.error as err:\n", "    except KeyError as err:\n")]),
    ("png transparency chunk size not checked", [(PNG, "            if len(body) != 6:\n", "            if False:\n")]),
    ('map detail part not divided by the band products', [(DM, 'detail = (along**2 * inverse).sum(-1)', 'detail = (along**2).sum(-1)')]),
    ('map detail part against 1, not the gain', [(DM, 'a = c_cross - gain * c_band.sum(-1)', 'a = c_cross - c_band.sum(-1)')]),
    ('map unreadable tile keeps its slope in the unrelated part', [(DM, 'np.maximum(taken - detail_ss, 0), np.maximum(taken, 0))', 'np.maximum(taken - detail_ss, 0), np.maximum(free, 0))')]),
    ('map unreadable tile divides by n - 2', [(DM, 'variance = unrelated_ss / (n - 1 - used_rank)', 'variance = unrelated_ss / (n - 2)')]),
    ('map taken leaves out the gain', [(DM, 'taken = cyy - 2 * gain * cxy + gain * gain * cxx', 'taken = cyy - 2 * cxy + cxx')]),
    ('map scatter of brightness and detail ignores the shift', [(DM, 'var = np.where(counted, s2**2 * (2 * k + 4 * lam), 0.0)', 'var = np.where(counted, s2**2 * 2 * k, 0.0)')]),
    ('map scatter of the detail part counts one direction', [(DM, 'k = self.rank if part == "detail" else 1', 'k = 1')]),
    ('map scatter of the unrelated part ignores the rank', [(DM, 'dof = self.pixels - 1 - self.rank', 'dof = self.pixels - 2')]),
    ('map bands blurs one pixel wider', [(DM, 'BAND_SIGMAS = (0.7, 1.4)\n', 'BAND_SIGMAS = (1.0, 1.4)\n')]),
    ('map bands coarse blur 2 pixels', [(DM, 'BAND_SIGMAS = (0.7, 1.4)\n', 'BAND_SIGMAS = (0.7, 2.0)\n')]),
    ("map bands not weighted over the picture's edge", [(DM, '            smooth *= (1 / r)[:, None]\n', '            pass\n')]),
    ('map bands not weighted over the holes', [(DM, '            smooth = np.divide(smooth, share, out=np.zeros_like(smooth), where=share > 0)\n', '            pass\n')]),
    ('map bands do not add up to the reference', [(DM, '    coarse = np.where(usable, blurred[1], 0.0)\n', '    coarse = np.where(usable, blurred[1] * 0.9, 0.0)\n')]),
    ('map rank never drops a direction', [(DM, 'held = weights > floor[..., None]', 'held = weights > -1.0')]),
    ('map band slope given whatever its scatter', [(DM, '            & (band_scatter <= MAX_SLOPE_SPREAD * abs(gain))\n', '            & (band_scatter >= 0)\n')]),
    ('map band slope given with fewer than three directions', [(DM, '            & (used_rank == 3)[..., None]\n', '            & (used_rank >= 0)[..., None]\n')]),
    ('map band scatter ignores the matrix', [(DM, 'band_scatter = np.sqrt(variance[..., None] * covariance)', 'band_scatter = np.sqrt(variance[..., None] * covariance * 0.0)')]),
    ('map band slope steps the wrong way', [(DM, 'gain + step, np.nan)', 'gain - step, np.nan)')]),
    ('map band slope not over the gain', [(DM, '        return self.band_slope / self.gain\n', '        return self.band_slope\n')]),
    ('map rounding rule takes real differences for rounding', [(DM, 'ROUNDING = 1e-13\n', 'ROUNDING = 1e-3\n')]),
    ('map a copy leaves rounding behind', [(DM, 'ROUNDING = 1e-13\n', 'ROUNDING = 0.0\n')]),
    ('map left-out share not checked', [(CMP, '            left_out <= MAX_EXCLUDED,\n            "pixels with no value in either picture, the pixels within', '            True,\n            "pixels with no value in either picture, the pixels within')]),
    ('map left-out share counts the kernel margin', [(CMP, 'left_out = 1 - (n + margin) / pair.test.luma.size', 'left_out = 1 - n / pair.test.luma.size')]),
    ('map left-out share counts the kernel margin twice', [(CMP, 'left_out = 1 - (n + margin) / pair.test.luma.size', 'left_out = 1 - (n + 2 * margin) / pair.test.luma.size')]),
    ('map kernel margin counts one side', [(CMP, 'rows * columns - (rows - 2 * margin_rows) * (columns - 2 * margin_columns),', 'rows * columns - (rows - margin_rows) * (columns - margin_columns),')]),
    ('map kernel margin not in the details', [(CMP, '"resampling_margin_pixels": margin,', '"resampling_margin_pixels": 0,')]),
    ('map block leaves out the band slopes', [(CMP, '"band_t_over_g": {', '"band_slopes_left_out": {')]),
    ('map blind spot about noise says sigma^2 only', [(CMP, 'about rank sigma^2 on average', 'about sigma^2 on average')]),
    ('map blind spot about the blur left as it was', [(CMP, 'so each tile fits three slopes, ', 'so each tile fits one slope, ')]),
    ('map picture third panel is the coarse band', [(MI, 'ratio = s.bands_over_gain()[0]', 'ratio = s.bands_over_gain()[2]')]),
    ('map picture scale ends at the largest', [(MI, 'SCALE_PERCENTILE = 98\n', 'SCALE_PERCENTILE = 100\n')]),
    ('map picture scale text leaves out the largest', [(MI, 'note + f"largest: {_number(largest_d, scale)}",', 'note,')]),
    ('map picture panels as wide as the picture', [(MI, 'MAX_PANEL_WIDTH = 1600\n', 'MAX_PANEL_WIDTH = 3200\n')]),
    ('map picture tiles not scaled with the picture', [(MI, 'np.rint((found.column0 + s.columns) * shrink)', 'np.rint((found.column0 + s.columns))')]),
    ('map picture third panel not called fine detail', [(MI, '"fine detail kept, slope over gain t1 / g",', '"detail kept, slope over gain t1 / g",')]),
    ("readings: version left out of the report", [(RS, '            "version": self.version,\n', "")]),
    ("readings: version looked up under another name", [(RS, 'not in it)."""\n        entry = READINGS.get(self.name)', 'not in it)."""\n        entry = READINGS.get("gain")')]),
    ("readings: a version raised without new pins", [(RD, '    "clipped_fraction": Reading(1, "judge"', '    "clipped_fraction": Reading(2, "judge"')]),
    ("readings: difference_rms moves by 1e-4 of its size", [(CMP, "    rms = math.sqrt(float(np.mean(d * d)))\n", "    rms = math.sqrt(float(np.mean(d * d))) * 1.0001\n")]),
    ("readings: noise_level moves by 1e-4 of its size", [(M, '"noise_level", sigma, "file units"', '"noise_level", sigma * 1.0001, "file units"')]),
    ("readings: gain moves by 1e-4 of its size", [(CMP, 'Result("gain", gain, gain_unit,', 'Result("gain", gain * 1.0001, gain_unit,')]),
    ("readings: difference_unrelated moves by 1e-4 of its size", [(CMP, "        value = math.sqrt(split.mean_square(part))\n", "        value = math.sqrt(split.mean_square(part)) * (1.0001 if part == 'unrelated' else 1)\n")]),
    ("readings: noise_level may steer", [(RD, '        1, "judge", f"a median of block values', '        1, "steer", f"a median of block values')]),
    ("readings: difference_mean may steer", [(RD, '        1, "judge", "it is smooth, but a wrong picture', '        1, "steer", "it is smooth, but a wrong picture')]),
    ("readings: difference_rms only judges", [(RD, '        1,\n        "steer",\n        "a smooth sum of squares of the pixel differences', '        1,\n        "judge",\n        "a smooth sum of squares of the pixel differences')]),
    ("readings: difference_unrelated only judges", [(RD, '"difference_unrelated": Reading(2, "steer", _PART)', '"difference_unrelated": Reading(2, "judge", _PART)')]),
    ("readings: use left out of the report", [(RS, '            "use": self.use,\n', "")]),
    ("readings: reason left out of the report", [(RS, '            "use_reason": self.use_reason,\n', "")]),
    ("readings: use taken from the reason", [(RS, "        return None if entry is None else entry.use\n", "        return None if entry is None else entry.reason\n")]),
    ("readings: the module text loses the training sentence", [(RD, "can no longer judge", "can still judge")]),
    ("hash: pixel hash tag not raised", [(IM, 'PIXEL_HASH_TAG = b"noise-analyzer.pixels/2\\0"', 'PIXEL_HASH_TAG = b"noise-analyzer.pixels/1\\0"')]),
    ("hash: file hash of the path", [(IM, 'return hashlib.file_digest(f, "sha256").hexdigest()', "return hashlib.sha256(str(path).encode()).hexdigest()")]),
    ("hash: file hash not kept by load_image", [(IM, "    return replace(image, file_sha256=sha256_file(path))\n", "    return image\n")]),
    ("hash: report leaves out the file hash", [(R, '"sha256_file": image.file_sha256,', '"sha256_file": None,')]),
    ("hash: report leaves out the pixel hash", [(R, '"sha256_pixels": pixel_sha256(image),', '"sha256_pixels": None,')]),
    ("hash: report leaves out what the hash covers", [(R, '"sha256_pixels_covers": PIXEL_HASH_COVERS,', '"sha256_pixels_covers": None,')]),
    ("hash: reference hash left out of the comparison block", [(CMP, '"sha256_pixels": pixel_sha256(reference),', '"sha256_pixels": None,')]),
    ("pairs: reports in reverse order", [(PR, "    for index, pair in enumerate(pairs):\n", "    for index, pair in enumerate(reversed(list(pairs))):\n")]),
    ("pairs: every pair taken before the first report", [(PR, "    for index, pair in enumerate(pairs):\n", "    for index, pair in enumerate(list(pairs)):\n")]),
    ("pairs: numbering starts at 1", [(PR, "    for index, pair in enumerate(pairs):\n", "    for index, pair in enumerate(pairs, 1):\n")]),
    ("pairs: an error stops the rest", [(PR, "        except (ValueError, TypeError) as exc:\n", "        except KeyError as exc:\n")]),
    ("pairs: a type error stops the rest", [(PR, "        except (ValueError, TypeError) as exc:\n", "        except ValueError as exc:\n")]),
    ("pairs: the error text is empty", [(PR, 'f"{type(exc).__name__}: {exc}"', '""')]),
    ("pairs: the reference is ignored", [(PR, "    if reference is None:\n", "    if True:\n")]),
    ("pairs: the map is left out of the block", [(PR, "        None if found is None else map_block(found, compared.pair),\n", "        None,\n")]),
    ("pairs: transfer ignored", [(PR, "from_array(item, transfer=transfer, white=white, source=label)", "from_array(item, transfer=None, white=white, source=label)")]),
    ("pairs: white ignored", [(PR, "from_array(item, transfer=transfer, white=white, source=label)", "from_array(item, transfer=transfer, white=None, source=label)")]),
    ("pairs: a loaded picture is rebuilt", [(PR, "    if isinstance(item, WorkingImage):\n", "    if False:\n")]),
    ("pairs: a file is opened", [(PR, "    for index, pair in enumerate(pairs):\n        try:\n", "    for index, pair in enumerate(pairs):\n        open(__file__).close()\n        try:\n")]),
    ("pairs: a thread is started", [(PR, "    for index, pair in enumerate(pairs):\n        try:\n", "    for index, pair in enumerate(pairs):\n        __import__('threading').Thread(target=int).start()\n        try:\n")]),
    ("pairs: every pair kept", [(PR, "    for index, pair in enumerate(pairs):\n        try:\n", "    for index, pair in enumerate(pairs):\n        globals().setdefault('_kept', []).append(pair)\n        try:\n")]),
    ("rounding: a rounding tile keeps its unrelated part", [(DM, "        unrelated_ss = np.where(\n            rounding,\n            0.0,\n", "        unrelated_ss = np.where(\n            False,\n            0.0,\n")]),
    ("rounding: a rounding brightness part is kept", [(DM, "brightness_ss = np.where(has & (level_ss > ROUNDING * uncentred), level_ss, 0.0)", "brightness_ss = np.where(has, level_ss, 0.0)")]),
    ("rounding: a rounding tile is fitted as detail", [(DM, "        fitted = readable & ~rounding\n", "        fitted = readable\n")]),
    ("cli: a failed map write is not caught", [(C, "            except OSError as exc:\n                print(f\"--map:", "            except KeyError as exc:\n                print(f\"--map:")]),
    ("cli: a failed report write is not caught", [(C, "        except OSError as exc:\n            print(f\"--out:", "        except KeyError as exc:\n            print(f\"--out:")]),
    ("cli: a failed map write exits 0", [(C, "                print(f\"--map: the map was not written: {exc}\", file=sys.stderr)\n                status = 1", "                print(f\"--map: the map was not written: {exc}\", file=sys.stderr)")]),
    ("cli: a failed report write exits 0", [(C, "            print(f\"--out: the report was not written: {exc}\", file=sys.stderr)\n            status = 1", "            print(f\"--out: the report was not written: {exc}\", file=sys.stderr)")]),
    ("cli: the report overwrites a map spelled another way", [(C, "if map_path is not None and out.exists() and out.samefile(map_path):", "if False:")]),
    ("cli: a failed map write stops the report", [(C, "                status = 1\n            else:\n                print(f\"map written", "                return 1\n            else:\n                print(f\"map written")]),
    ("map picture fine detail scale follows the data", [(MI, "    half_t = (DETAIL_HIGH - DETAIL_LOW) / 2\n", "    half_t = max(float(np.nanmax(np.abs(ratio - 1))), 0.1)\n")]),
    ("map picture fine detail scale ends at 3", [(MI, "DETAIL_LOW, DETAIL_HIGH = 0.0, 2.0", "DETAIL_LOW, DETAIL_HIGH = 0.0, 3.0")]),
    ("map picture fine detail scale starts at minus 1", [(MI, "DETAIL_LOW, DETAIL_HIGH = 0.0, 2.0", "DETAIL_LOW, DETAIL_HIGH = -1.0, 2.0")]),
    ("map picture fine detail smallest left out", [(MI, 'f"smallest: {read.min():.3g}, largest: {read.max():.3g}"', 'f"largest: {read.max():.3g}"')]),
    ("map picture fine detail largest is the smallest", [(MI, "largest: {read.max():.3g}", "largest: {read.min():.3g}")]),
    ("map picture fine detail range not on the title", [(MI, 'f"same scale on every map; {detail_range}",', '"same scale on every map",')]),
    ("map picture largest without the colon", [(MI, 'note + f"largest: {_number(largest_u, scale)}"', 'note + f"largest {_number(largest_u, scale)}"')]),
    ("map picture columns as wide as the picture", [(MI, "    column = max(out_w, int(np.ceil(longest)) + 4)\n", "    column = out_w\n")]),
    ("map picture column ignores the panel titles", [(MI, "for text in first + [line for panel in panels for line in panel[:3]]", "for text in first")]),
    ("map picture column ignores the file name", [(MI, "for text in first + [line", "for text in first[1:] + [line")]),
    ("map picture column ignores the scale lines", [(MI, "for line in panel[:3]]", "for line in panel[:1]]")]),
    ("map picture columns too narrow by a third", [(MI, "    column = max(out_w, int(np.ceil(longest)) + 4)\n", "    column = max(out_w, int(np.ceil(longest * 0.66)))\n")]),
    ("gain scatter: first term left out", [(DM, "shared = 4 * g2 * float((s2 * self.curvature).sum()) + 2 * bend**2 * g2**2", "shared = 2 * bend**2 * g2**2")]),
    ("gain scatter: second term left out", [(DM, "shared = 4 * g2 * float((s2 * self.curvature).sum()) + 2 * bend**2 * g2**2", "shared = 4 * g2 * float((s2 * self.curvature).sum())")]),
    ("gain scatter: second term not squared twice", [(DM, "2 * bend**2 * g2**2", "2 * bend**2 * g2")]),
    ("gain scatter: left out of the detail spread", [(DM, "        if part == \"detail\" and self.curvature is not None:\n", "        if False:\n")]),
    ("gain scatter: put on the unrelated part too", [(DM, "        if part == \"detail\" and self.curvature is not None:\n", "        if part != \"brightness\" and self.curvature is not None:\n")]),
    ("gain scatter: not passed from the fit", [(CMP, "gain_spread=(gain.spread or 0.0) if gain_known else 0.0", "gain_spread=0.0")]),
    ("gain scatter: curvature is the tile's own detail", [(DM, "curvature = np.where(fitted, (along_x**2 * inverse).sum(-1), 0.0)", "curvature = np.where(fitted, detail, 0.0)")]),
    ("gain scatter: curvature taken from a tile that is not fitted", [(DM, "curvature = np.where(fitted, (along_x**2 * inverse).sum(-1), 0.0)", "curvature = np.where(readable, (along_x**2 * inverse).sum(-1), 0.0)")]),
    ("gain scatter: curvature doubled", [(DM, "curvature = np.where(fitted, (along_x**2 * inverse).sum(-1), 0.0)", "curvature = np.where(fitted, 2 * (along_x**2 * inverse).sum(-1), 0.0)")]),
    ("blind spot: bright patch numbers moved", [(CMP, "on average, from -7.1 to -3.3)", "on average, from -7.0 to -3.3)")]),
    ("blind spot: bright patch left out", [(CMP, '    "a large bright patch pulls the one gain and offset of the whole picture: a patch of +20 "\n', '    "a patch pulls the one gain and offset of the whole picture: a patch of +20 "\n')]),
    ("blind spot: noise in the reference number moved", [(CMP, "against noise of 8 levels 29% detail", "against noise of 8 levels 40% detail")]),
    ("blind spot: noise in the test picture number moved", [(CMP, "left the detail part at 0.3%", "left the detail part at 3%")]),
    ("blind spot: colour weights moved", [(CMP, "(weights 0.2126, \"\n    \"0.7152 and 0.0722)", "(weights 0.3333, \"\n    \"0.3333 and 0.3333)")]),
    ("blind spot: colour shift size moved", [(CMP, "(12.9 levels \"\n    \"rms per channel)", "(20.0 levels \"\n    \"rms per channel)")]),
    ("pixel hash: only the first channel", [(IM, "h.update(np.ascontiguousarray(colour[start : start + rows], dtype=little).data)", "h.update(np.ascontiguousarray(colour[start : start + rows, :, :1], dtype=little).data)")]),
    ("pixel hash: samples in the file's byte order", [(IM, "h.update(np.ascontiguousarray(colour[start : start + rows], dtype=little).data)", "h.update(np.ascontiguousarray(colour[start : start + rows]).data)")]),
    ("pixel hash: only the first block of rows", [(IM, "    for start in range(0, colour.shape[0], rows):\n", "    for start in range(0, min(colour.shape[0], rows), rows):\n")]),
    ("pixel hash: the shape left out", [(IM, 'h.update(struct.pack("<QQQ", *colour.shape))', 'h.update(struct.pack("<Q", colour.size))')]),
    ("pixel hash: the channel count left out", [(IM, 'h.update(struct.pack("<QQQ", *colour.shape))', 'h.update(struct.pack("<QQQ", *colour.shape[:2], 3))')]),
    ("pixel hash: the sample type left out", [(IM, 'h.update(kind.encode() + b"\\0" + transfer.encode() + b"\\0")', 'h.update(b"\\0" + transfer.encode() + b"\\0")')]),
    ("pixel hash: the colour space left out", [(IM, 'h.update(kind.encode() + b"\\0" + transfer.encode() + b"\\0")', 'h.update(kind.encode() + b"\\0")')]),
    ("pixel hash: the full scale left out", [(IM, 'h.update(struct.pack("<d", full))\n    h.update(np.ascontiguousarray(invalid', 'h.update(np.ascontiguousarray(invalid')]),
    ("pixel hash: the mask left out", [(IM, "    h.update(np.ascontiguousarray(invalid, dtype=bool).view(np.uint8).data)\n", "")]),
    ("pixel hash: the colour space assumed is always sRGB", [(IM, 'taken = transfer if transfer is not None else ("linear" if kind == "f" else "srgb")', 'taken = "srgb"')]),
    ("pixel hash: alpha values hashed", [(IM, "digest = _hash_pixels(colour, invalid, sample_type, taken, full)", "digest = _hash_pixels(arr, invalid, sample_type, taken, full)")]),
    ("pixel hash: taken from the brightness", [(IM, "digest = _hash_pixels(colour, invalid, sample_type, taken, full)", "digest = _hash_pixels(luma[:, :, None], invalid, sample_type, taken, full)")]),
    ("pixel hash: taken before the mask is final", [(IM, "digest = _hash_pixels(colour, invalid, sample_type, taken, full)", "digest = _hash_pixels(colour, np.zeros_like(invalid), sample_type, taken, full)")]),
]  # fmt: skip


def run_break(label: str, edits: list[tuple[str, str, str]]) -> bool:
    """Applies one break, runs the tests, restores. True when the tests turned red."""
    originals = {name: (SRC / name).read_text() for name, _, _ in edits}
    texts = dict(originals)
    for name, old, new in edits:
        if texts[name].count(old) != 1:
            print(
                f"SETUP ERROR  {label}: found {texts[name].count(old)} times in {name}: {old[:50]!r}"
            )
            return False
        texts[name] = texts[name].replace(old, new)
    try:
        for name, text in texts.items():
            (SRC / name).write_text(text, newline="\n")
        launcher = os.environ.get("BREAK_LAUNCHER", "uv run").split()
        command = [*launcher, "pytest", "-q", "--no-header", "-p", "no:cacheprovider"]
        command += os.environ.get("BREAK_TESTS", "").split()
        run = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    finally:
        for name, text in originals.items():
            (SRC / name).write_text(text, newline="\n")
    lines = run.stdout.strip().splitlines()
    failed = re.findall(r"^(?:FAILED|ERROR) tests/\S+?::(\S+)", run.stdout, flags=re.M)
    names = sorted({f.split("[")[0] for f in failed})
    red = run.returncode != 0
    print(
        f"{'red  ' if red else 'GREEN (no test guards this)'} {label}: {lines[-1] if lines else '?'}"
    )
    for name in names[:3]:
        print(f"         {name}")
    if len(names) > 3:
        print(f"         and {len(names) - 3} more")
    return red


def main() -> int:
    """All breaks, or with `--share I/N` every Nth one from I, for runs in separate trees."""
    chosen = BREAKS
    if len(sys.argv) == 3 and sys.argv[1] == "--share":
        index, count = (int(part) for part in sys.argv[2].split("/"))
        chosen = BREAKS[index::count]
    missed = [label for label, edits in chosen if not run_break(label, edits)]
    print(f"{len(chosen)} breaks, {len(missed)} not caught")
    for label in missed:
        print(f"  not caught: {label}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
