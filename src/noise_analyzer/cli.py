"""Command line: analyze one image, print the readings, optionally write the report."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from noise_analyzer.banding import banding_block
from noise_analyzer.banding_reference import BANDING_ADDED_NAME
from noise_analyzer.blockgrid import JPEG_TILE, BlockGrid, grid_block, starts_at
from noise_analyzer.brightness import TREND_SCATTERS, NoiseCurve, noise_curve_block, trend
from noise_analyzer.checks import failed_words, kind_of, plain_of, verdict_words
from noise_analyzer.compare import (
    BROAD_AGREES,
    LINED_UP_FAILED,
    Alignment,
    check_comparable,
    compare_all,
    comparison_block,
    map_block,
)
from noise_analyzer.curveimage import render_noise_curve
from noise_analyzer.diffmap import DifferenceMap
from noise_analyzer.image import WorkingImage, load_image
from noise_analyzer.localmap import LocalNoise, local_noise_block
from noise_analyzer.mapimage import grey_picture, render_map, render_noise_map
from noise_analyzer.patches import DIM, Patches, patches_block
from noise_analyzer.periodic import QUIET, Waves, periodic_block
from noise_analyzer.periodic_added import ADDED_WAVES_NAME
from noise_analyzer.report import analyze_all, build_report, write_report
from noise_analyzer.result import Check, Result
from noise_analyzer.ringing import ringing_block
from noise_analyzer.ringing_added import ADDED_RINGING_NAME
from noise_analyzer.spectrumimage import render_spectrum
from noise_analyzer.stray import StrayPixels, stray_block
from noise_analyzer.stray_reference import NOT_IN_REFERENCE_NAME
from noise_analyzer.strayimage import render_stray_map
from noise_analyzer.wavelimit import limit_words


def _describe(image: WorkingImage) -> str:
    assumed = " (assumed)" if image.transfer_assumed else ""
    depth = f"{image.bit_depth}-bit" if image.bit_depth else f"full scale {image.white:g}"
    lines = [f"{image.source}: {image.width} x {image.height}, {depth}, {image.transfer}{assumed}"]
    lines += [f"  note: {note}" for note in image.notes]
    return "\n".join(lines)


def not_measured_reason(result: Result) -> str:
    """Why a reading has no value: its own reason, else the sentences of the checks that failed."""
    reason = result.details.get("reason")
    if reason:
        return str(reason)
    failed = [plain_of(c.name) for c in result.checks if not c.passed]
    return "; ".join(failed) or "no reason given"


def _print_results(results: list[Result]) -> None:
    for r in results:
        if r.value is not None:
            spread = "" if r.spread is None else f" (scatter {r.spread:.2g})"
            has = _reference_has_words(r)
            print(f"  {r.name}: {r.value:.4g} {r.unit}{has}{spread} [{verdict_words(r.checks)}]")
            continue
        # A number that is not there cannot be wrong; only what could hide is still worth saying.
        hide = failed_words(c for c in r.checks if kind_of(c.name) == "hide")
        more = f"; {hide}" if hide else ""
        print(f"  {r.name}: no reading [not measured: {not_measured_reason(r)}{more}]")


def _reference_has_words(result: Result) -> str:
    """For the patterns the test picture added: ", 2 of them also in the reference" (the count of
    the ones listed), in plain words; empty for any other reading or where it was not measured."""
    if result.name != ADDED_WAVES_NAME or result.value is None or result.value == 0:
        return ""
    has = result.details.get("patterns_the_reference_has_too")
    unknown = result.details.get("patterns_that_cannot_be_told")
    if has is None:
        return ""
    listed = result.details.get("listed")
    which = "" if listed == result.value else f" (of the {listed} listed)"
    told = f", {'none' if has == 0 else has} of them also in the reference{which}"
    return f"{told}, {unknown} cannot be told" if unknown else told


def _with_checks(head: str, result: Result) -> str:
    """`head`, then what the failed checks of the reading say, in the two kinds, when any failed."""
    words = failed_words(result.checks)
    return f"{head}; {words}" if words else head


def summary_lines(results: list[Result]) -> list[str]:
    """The end of the command's output for the whole picture: which numbers may be wrong (readings
    with a value only), where something could be hiding, and which readings were not measured and
    why (one line for the readings that share a reason); or one line that there is none."""
    wrong = [
        f"  {r.name}: {plain_of(n)} ({n})"
        for r in results
        if r.value is not None
        for n in r.may_be_wrong
    ]
    hide = [f"  {r.name}: {plain_of(n)} ({n})" for r in results for n in r.could_hide]
    by_reason: dict[str, list[str]] = {}
    for r in results:
        if r.value is None:
            # The first clause only: the full reason is on the reading's own line.
            by_reason.setdefault(not_measured_reason(r).split(";")[0].strip(), []).append(r.name)
    missing = [f"  {', '.join(names)}: {reason}" for reason, names in by_reason.items()]
    if not (wrong or hide or missing):
        return ["every number was measured, none may be wrong and nothing is known to be hiding"]
    lines = []
    if wrong:
        lines += ["numbers that may be wrong:", *wrong]
    if hide:
        lines += ["places where something could be hiding:", *hide]
    if missing:
        lines += ["not measured:", *missing]
    return lines


def second_opinion_line(found: Patches, level: Result, second: Result) -> str:
    """One line for the two ways to measure the noise together: the median rule, which stays the
    main number, the eigenvalues of 5 x 5 patches, and whether they agree."""
    if level.value is None:
        return "noise two ways: no median reading, so nothing to compare"
    if second.value is None:
        why = not_measured_reason(second)
        return f"noise two ways: median rule {level.value:.4g}; patches give no reading, {why}"
    head = (
        f"noise two ways: median rule {level.value:.4g} (scatter {level.spread or 0.0:.2g}), "
        f"patches {second.value:.4g} (scatter {second.spread or 0.0:.2g}), "
        f"{found.kept} of {DIM} eigenvalues kept"
    )
    words = failed_words(second.checks)
    weak = f"; patches: {words}" if words else ""
    agrees = next((c for c in level.checks if c.name == "agrees_with_second_opinion"), None)
    if agrees is None:
        return head + weak
    if level.details.get("agreement_compared") is False:
        return (
            f"{head}, not compared: the patches reading failed a check, so it is not held "
            f"against the median rule{weak}"
        )
    if agrees.passed:
        return f"{head}, they agree{weak}"
    larger = level.details.get("larger_of_median_and_patches")
    cause = level.details.get("likely_reason_they_differ", "")
    return (
        f"{head}, they disagree: the {larger} reading is larger ({cause}); the median rule stays "
        f"the main number and noise_level carries a failed check{weak}"
    )


def local_line(local: LocalNoise | None, result: Result) -> str:
    """One line on the local noise map: how many windows, how much the noise differs, its level."""
    if local is None:
        return "local noise map: the picture holds no 2 x 2 block"
    d = result.details
    head = (
        f"local noise map: {d['windows_read']} of {d['windows']} windows of "
        f"{d['window_pixels']} x {d['window_pixels']} pixels read, {d['windows_marked']} marked "
        f"as scene detail or smoothed noise, {d['windows_kept']} kept"
    )
    if result.value is None:
        return f"{head}; not compared, {not_measured_reason(result)}"
    in_levels = d["level_p10_in_8bit_levels"] is not None
    low, high = (
        (d["level_p10_in_8bit_levels"], d["level_p90_in_8bit_levels"])
        if in_levels
        else (d["level_p10"], d["level_p90"])
    )
    level = (
        f"{low:.3g} to {high:.3g}{' levels' if in_levels else ''} at the 10th to 90th percentile"
    )
    if result.may_be_wrong:
        return (
            f"{head}; not compared, {failed_words(result.checks)}; "
            f"unevenness {result.value:.2f}, level {level}"
        )
    spread = result.spread or 0.0
    differs = f"{result.value:.0%} (scatter {spread:.0%})"
    if result.value <= 3 * spread:
        same = f"about the same in every window kept, differing by {differs}"
        return _with_checks(f"{head}; the noise is {same}, level {level}", result)
    return _with_checks(
        f"{head}; the noise differs between windows by {differs}, level {level}", result
    )


def curve_line(curve: NoiseCurve | None, image: WorkingImage) -> str:
    """One line on the noise against brightness: rises, falls or stays level, in words."""
    if curve is None:
        return "noise against brightness: the picture holds no 2 x 2 block"
    if not curve.bins:
        return (
            f"noise against brightness: {curve.blocks} blocks kept, under the 1024 a bin needs; "
            "no curve"
        )
    t = trend(curve)
    factor = None if (image.white_assumed and image.above_white) else 255 / image.white
    unit = " levels" if factor is not None else " file units"
    scale = factor or 1.0
    used = curve.used
    head = (
        f"noise against brightness: {len(curve.bins)} bin{'s' if len(curve.bins) != 1 else ''} "
        f"of {curve.smallest} blocks or more, {len(used)} used"
    )
    if t.verdict == "none":
        return f"{head}; too few bins to compare"
    lo, hi = used[0], used[-1]
    span = f"from {lo.brightness * scale:.3g} to {hi.brightness * scale:.3g}{unit}"
    levels = f"{lo.sigma * scale:.3g} to {hi.sigma * scale:.3g}{unit}"
    test = f"chi square {t.chi_square:.3g} against a constant, limit {t.limit:.3g}"
    words = {
        "level": f"the noise stays level with brightness, {levels} ({test})",
        "rises": f"the noise rises with brightness, {levels} ({test})",
        "falls": f"the noise falls with brightness, {levels} ({test})",
        "varies": "the noise changes with brightness without a steady rise or fall "
        f"({test}; the slope is under {TREND_SCATTERS:g} scatters or holds under half of the "
        "chi square)",
    }
    return f"{head} {span}; {words[t.verdict]}"


def stray_line(found: StrayPixels, result: Result) -> str:
    """One line on the stray pixels: the count flagged, bright and dark, and what chance gives."""
    if result.value is None:
        return "stray pixels: no pixel has a full 3 x 3 window of valid values"
    head = (
        f"stray pixels: {found.flagged} of {found.tested} pixels tested flagged "
        f"({found.bright} bright, {found.dark} dark), honest noise alone gives about "
        f"{found.expected:.2g}; {found.touching} touch another flagged pixel; {found.page_only} "
        "more pass only the page's test and are not counted"
    )
    return _with_checks(head, result)


LISTED_IN_LINE = 3


def periodic_line(waves: Waves, result: Result, image: WorkingImage) -> str:
    """One line on the repeating patterns: how many, and the strongest few with their period,
    direction, amplitude, height over the floor and whether they run evenly over the picture."""
    scale = None if (image.white_assumed and image.above_white) else 255 / image.white
    return waves_line("repeating patterns", waves, result, scale)


def added_periodic_line(waves: Waves | None, result: Result, factor: float | None) -> str:
    """The same line for the patterns the test picture added to its reference, with how many of
    them are also in the reference."""
    if waves is None or result.value is None:
        why = result.details.get("reason")
        return f"repeating patterns added by the test picture: not measured ({why})"
    return waves_line(
        "repeating patterns added by the test picture",
        waves,
        result,
        factor,
        _reference_has_words(result),
    )


def not_in_reference_line(result: Result) -> str:
    """One line on the stray pixels of the test picture that the reference does not explain: how
    many, and how the strays found in the test picture alone split."""
    if result.value is None:
        return (
            "stray pixels the reference does not explain: not measured "
            f"({not_measured_reason(result)})"
        )
    d = result.details
    head = (
        f"stray pixels the reference does not explain: {d['flagged']} of {d['pixels_tested']} "
        f"pixels tested ({d['bright']} bright, {d['dark']} dark); of "
        f"{d['found_in_the_test_picture_alone']} found in the test picture alone, "
        f"{d['left_out_the_reference_stands_out_too']} are left out because the reference stands "
        f"out there too, {d['left_out_the_difference_does_not_stand_out']} because the difference "
        "does not stand out of the places 7 to 9 pixels away, and "
        f"{d['not_tested']} could not be tested"
    )
    return _with_checks(head, result)


def banding_line(result: Result) -> str:
    """One line on the steps between flat bands: the share of the picture beside a band border and
    the typical step."""
    if result.value is None:
        return f"banding: not measured ({not_measured_reason(result)})"
    d = result.details
    typical = d["median_step_in_8bit_levels"]
    if not d["places_marked"]:
        head = "banding: no step between flat bands found"
    else:
        step = ""
        if isinstance(typical, float):
            step = (
                f" (typical step {typical:.1f} {'level' if round(typical, 1) == 1.0 else 'levels'})"
            )
        head = (
            f"banding: {result.value:.0%} of the picture lies beside a step between flat "
            f"bands{step}"
        )
    return _with_checks(head, result)


def banding_added_line(result: Result) -> str:
    """One line on the band borders of the test picture that the reference does not have, and how
    many of the test picture's borders the reference has too."""
    if result.value is None:
        return f"banding the reference does not have: not measured ({not_measured_reason(result)})"
    d = result.details
    head = (
        f"banding the reference does not have: {result.value:.0%} of the picture lies beside a "
        f"step the reference lacks; of {d['borders_tested']} borders of the test picture tested, "
        f"{d['borders_the_reference_has']} are in the reference too, "
        f"{d['borders_the_reference_lacks']} are not, {d['borders_not_decided']} could be either "
        f"and {d['not_tested']} could not be tested"
    )
    return _with_checks(head, result)


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _number(result: Result, key: str) -> float:
    """A detail as a number; 0 when it is none."""
    value = result.details.get(key)
    return float(value) if isinstance(value, int | float) else 0.0


def _share(result: Result, key: str) -> str:
    """A detail that is a share of the edge height, as a percentage."""
    return _percent(_number(result, key))


def _swings(result: Result) -> str:
    """How many swings, how far the brightness goes past the level and back, and from how much; or,
    when two swings do not stand out, the cut whose shape was found."""
    if _number(result, "swings") < 2:
        return (
            "the shape left by cutting off all waves finer than "
            f"{_number(result, 'sharp_cut_period_in_pixels'):.1f} pixels, "
            f"{result.details['edge_sides_used']} edge sides"
        )
    return (
        f"{result.details['swings']} swings, up to "
        f"{_share(result, 'highest_point_past_the_level')} past the level and "
        f"{_share(result, 'deepest_swing_back')} back, {result.details['edge_sides_used']} edge "
        "sides"
    )


def ringing_line(result: Result) -> str:
    """One line on the ripples beside straight edges: their strength as a share of the edge
    height, or a halo, or none, and how much it was read from; or why it was not measured."""
    if result.value is None:
        return f"ringing: not measured ({not_measured_reason(result)})"
    d = result.details
    swings, sides = d["swings"], d["edge_sides_used"]
    if result.value > 0:
        head = (
            f"ringing: ripples of {_percent(result.value)} of the edge height beside straight "
            f"edges ({_swings(result)})"
        )
    elif swings == 1:
        head = f"ringing: none; a sharpening halo of {_share(result, 'halo_strength')} (1 swing)"
    else:
        head = (
            "ringing: none; no ripple of "
            f"{_share(result, 'smallest_ripple_seen')} of the edge height or more beside "
            f"{sides} edge sides"
        )
    return _with_checks(head, result)


def added_ringing_line(result: Result) -> str:
    """One line on the ripples that the test picture has and its reference lacks."""
    if result.value is None:
        return f"ringing the reference does not have: not measured ({not_measured_reason(result)})"
    d = result.details
    own = _share(result, "reference_strength")
    halo = _number(result, "test_halo_strength")
    if result.value > 0:
        head = (
            f"ringing the reference does not have: ripples of {_percent(result.value)} of the "
            f"edge height ({_swings(result)}); the reference's own are {own}"
        )
    elif d["reference_rings_more"] and d["sharp_cut_found"]:
        head = (
            "ringing the reference does not have: none; the two pictures differ by ripples of "
            f"{_share(result, 'difference_strength')} of the edge height, and their sign says that "
            f"they are the reference's (read alone, the reference shows {own} and the test picture "
            f"{_share(result, 'test_strength')})"
        )
    elif d["reference_rings_more"]:
        head = (
            "ringing the reference does not have: none; the reference rings more than the test "
            f"picture does, by ripples of {_share(result, 'difference_strength')} of the edge "
            f"height (the reference's own {own}, the test picture's "
            f"{_share(result, 'test_strength')})"
        )
    elif d["whose_ripples_unknown"]:
        head = (
            "ringing the reference does not have: none counted; the two pictures differ by ripples "
            f"of {_share(result, 'difference_strength')} of the edge height ({_swings(result)}), "
            "and neither alone shows whose they are"
        )
    elif d["swings"] and halo > _number(result, "reference_halo_strength"):
        head = (
            f"ringing the reference does not have: none; a sharpening halo of {_percent(halo)} "
            "(the reference's own "
            f"{_share(result, 'reference_halo_strength')})"
        )
    else:
        head = (
            "ringing the reference does not have: none "
            f"(beside {d['edge_sides_used']} edge sides, ripples of "
            f"{_share(result, 'smallest_ripple_seen')} would show)"
        )
    return _with_checks(head, result)


def waves_line(
    label: str, waves: Waves, result: Result, scale: float | None, found_words: str = ""
) -> str:
    if result.value is None:
        return f"{label}: no floor to measure them against ({waves.reason})"
    unit = "" if scale is None else " levels"
    if waves.count == 0:
        head = (
            f"{label}: none stands out of the floor (bar {waves.bar_first:.1f} over its "
            "median, 0.01 false patterns allowed per picture)"
        )
    else:
        shown = []
        for p in waves.patterns[:LISTED_IN_LINE]:
            amplitude = p.amplitude * (scale or 1)
            where = (
                "evenness not measured"
                if p.even_over_the_picture is None
                else "even over the picture"
                if p.even_over_the_picture
                else "not even over the picture"
            )
            by = ", found by the second pass" if p.found_by == QUIET else ""
            shown.append(
                f"{p.rank}) period {p.period:.4g} px at {p.direction:.1f} degrees, amplitude "
                f"{amplitude:.3g}{unit}, {p.height:.3g} times the floor, {where}{by}"
            )
        more = waves.count - len(shown)
        tail = f"; and {more} more in the report" if more > 0 else ""
        if waves.quiet_only:
            tail += (
                f"; {waves.quiet_only} found by the second pass only "
                "(the scene's loud places held down)"
            )
        head = f"{label}: {waves.count} found{found_words}; " + "; ".join(shown) + tail
    if words := limit_words(waves.limits, scale):
        head += f"; {words}"
    return _with_checks(head, result)


def grid_line(grid: BlockGrid, result: Result) -> str:
    """One line on the block grid: its period, strength and where it starts, or why there is
    none. Only the cut modulo the period is known, so a cut is spoken of for a period of 8
    alone, the tile of a JPEG, and says it may be more by a whole number of tiles."""
    if result.value is None and grid.period is None:
        return f"block grid: not measured ({not_measured_reason(result)})"
    if grid.period is None:
        eight = "" if grid.tile_tried else "; 8, the size of a JPEG tile, was not among them"
        head = (
            f"block grid: none found ({grid.tried} tried, none stands over the bar that allows "
            f"0.01 false grids per picture{eight})"
        )
    else:
        where = f"{grid.direction}" if grid.direction == "both" else f"the {grid.direction} only"
        starts = []
        if grid.cut_left is not None:
            starts.append(f"column {starts_at(grid.cut_left, grid.period)}")
        if grid.cut_top is not None:
            starts.append(f"row {starts_at(grid.cut_top, grid.period)}")
        spread = "" if grid.spread is None else f" +- {grid.spread:.2g}"
        low = " at least" if grid.lower_bound else ""
        strength = (
            f"no strength ({grid.strength_reason})"
            if grid.strength is None
            else f"strength{low} {grid.strength:.3g}{spread}"
        )
        head = f"block grid: period {grid.period}"
        if grid.period == JPEG_TILE:
            tile = "" if grid.no_rounding else " (the size of a JPEG tile)"
            cuts = []
            if grid.cut_left is not None:
                cuts.append(f"{grid.cut_left} columns from the left")
            if grid.cut_top is not None:
                cuts.append(f"{grid.cut_top} rows from the top")
            head += f"{tile} in {where}, {strength}, the grid starts at {' and '.join(starts)}"
            if not grid.no_rounding:
                head += f": a cut of {' and '.join(cuts)}, or that and a multiple of {JPEG_TILE}"
            if grid.found_by:
                head += f"; found by the {grid.found_by.replace('both', 'borders and the comb')}"
        else:
            head += (
                f" in {where} (an enlarged JPEG, another codec, a grid in the scene, or the "
                f"enlargement itself), {strength}, the grid starts at {' and '.join(starts)}"
            )
    if grid.note:
        head += f"; {grid.note}"
    return _with_checks(head, result)


def _same_file_as(path: Path, written: list[tuple[str, Path]]) -> str | None:
    """The name of a picture written earlier that `path` is another name for, or None.

    Only pictures that were saved are looked at: a name never written, because its save failed
    or its picture was too small, is no file, and comparing files with it would raise.
    """
    for name, other in written:
        if path.exists() and path.samefile(other):
            return name
    return None


def _write_picture(
    flag: str,
    label: str,
    noun: str,
    path: Path,
    written: list[tuple[str, Path]],
    make: Callable[[], Image.Image] | None,
    nothing: str,
) -> int:
    """Saves one picture the command can write; 0 when it was, 1 when it was not.

    This is the one place that decides, for every picture, whether the name may be written: it
    may not when it is another name for a picture written earlier (`_same_file_as`), when there
    is nothing to draw (`make` is None, `nothing` says why), or when the save fails. A picture
    that was written is added to `written`, so that the pictures after it and the report are
    compared with it.
    """
    same = _same_file_as(path, written)
    if same is not None:
        print(f"{flag}: not written, it is the same file as the {same}", file=sys.stderr)
        return 1
    if make is None:
        print(f"{flag}: {nothing}", file=sys.stderr)
        return 1
    try:
        make().save(path, format="PNG")
    except OSError as exc:
        print(f"{flag}: the {noun} was not written: {exc}", file=sys.stderr)
        return 1
    print(f"{label} written to {path}")
    written.append((label, path))
    return 0


def _shown(value: float) -> str:
    """A shift to three decimals, with no sign on a zero (-0.0004 is 0.000)."""
    return f"{round(value, 3) + 0.0:.3f}"


def aligned_line(measured: Alignment, check: Check) -> str:
    """One line that says the pictures were taken as lying on each other, the shift that was
    measured where there is one with its scatter, and, when the check lined_up_as_said failed or
    only passed for want of a measurement, why."""
    head = "the pictures are taken as lying on each other, as you said"
    across = measured.details.get("shift_across")
    spread = measured.details.get("shift_across_spread")
    if across is not None:
        scatter = "" if spread is None else f" (scatter {spread:.2g})"
        shift = f"the measured shift across the bands is {_shown(float(across))} pixels{scatter}"
    else:
        known = [
            f"{axis} {_shown(value)}" + ("" if scatter is None else f" (scatter {scatter:.2g})")
            for axis, value, scatter in (
                ("x", measured.x, measured.spread_x),
                ("y", measured.y, measured.spread_y),
            )
            if value is not None
        ]
        shift = f"the measured shift is {', '.join(known)} pixels" if known else ""
    if not check.passed:
        why = check.note.removeprefix(LINED_UP_FAILED)
        return (
            f"{head}; {shift or 'no shift could be measured'}; "
            f"but the check lined_up_as_said failed: {why}"
        )
    if not shift:
        shift = "no shift could be measured, so your word could not be checked"
    if BROAD_AGREES in check.note:
        shift += (
            "; the broad brightness of the two agrees and their fine detail could not be compared"
        )
    return f"{head}; {shift}"


def where_line(found: DifferenceMap, factor: float | None) -> str:
    """One line that says where most of the difference is, and of what kind."""
    s = found.split
    total = s.total_ss
    if total <= 0:
        return "difference map: the aligned pictures do not differ"
    shares = {p: s.part_ss(p) / total for p in ("brightness", "detail", "unrelated")}
    kind = max(shares, key=lambda p: shares[p])
    tiles = found.top()
    first = tiles[0]
    held = sum(float(t["share"]) for t in tiles)
    return (
        f"difference map: mostly {kind} ({shares[kind]:.0%} of the squared difference); "
        f"the {len(tiles)} biggest tiles hold {held:.0%}, the biggest at x {first['x']} to "
        f"{int(first['x']) + int(first['width'])}, y {first['y']} to "
        f"{int(first['y']) + int(first['height'])} ({float(first['share']):.0%}, mostly "
        f"{first['largest']})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="noise-analyzer",
        description="Measure noise in an image and say which checks each reading passed.",
    )
    parser.add_argument(
        "image", help="a picture file, or a .npy array of shape (H, W) or (H, W, C)"
    )
    parser.add_argument(
        "--reference",
        help="a clean picture of the same size to compare with; it is read the same way "
        "as the test picture, and --transfer and --white apply to both files. A test picture "
        "that lost detail (an enlarged one) is read on stray_pixels_not_in_reference, the "
        "strays of its own that the reference does not explain, and each added pattern says "
        "whether the reference has it too (reference_has_it)",
    )
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="with --reference, say that the test picture and the reference already lie on each "
        "other (renders at the same resolution and upscaler outputs do). The shift is still "
        "measured and reported, but every reading after it uses a shift of exactly 0, so very "
        "smooth pictures and parallel bands give their stray pixels and patterns against the "
        "reference too. The check lined_up_as_said fails when the measured shift says otherwise",
    )
    parser.add_argument("--out", help="write the full report to this JSON file")
    parser.add_argument(
        "--map",
        help="with --reference, write the difference map to this PNG file: the test picture "
        "in grey and, beside it, the brightness, detail and unrelated parts of the difference, "
        "tile by tile",
    )
    parser.add_argument(
        "--noise-map",
        help="write the local noise map of the test picture to this PNG file: the picture in "
        "grey and, beside it, the noise level of every 32 x 32 window in one hue, windows "
        "marked as scene detail or smoothed noise hatched. It describes the test picture alone, "
        "also with --reference",
    )
    parser.add_argument(
        "--noise-curve",
        help="write the noise against brightness of the test picture to this PNG file: one "
        "point for each brightness bin with a bar of its scatter, and the fitted line when "
        "there is one. It describes the test picture alone, also with --reference",
    )
    parser.add_argument(
        "--stray-map",
        help="write the stray pixels to this PNG file: the picture in grey with a ring round each "
        "pixel that does not fit among its neighbours, round and orange for a bright one, square "
        "and blue for a dark one. The picture is never changed. Without --reference the pixels "
        "are those of the test picture; with it they are the pixels added in its difference to "
        "the reference, and the title says so",
    )
    parser.add_argument(
        "--spectrum",
        help="write the spectrum of the test picture to this PNG file: the log of the power in "
        "grey with the centre in the middle, each listed repeating pattern ringed and numbered, "
        "a round ring for one that runs evenly over the whole picture (the same in all four "
        "quarters: a machine pattern does, and so do tiles, rows of text and fabric seen square "
        "on) and a square one for one that does not. It describes the test picture alone, also "
        "with --reference",
    )
    parser.add_argument(
        "--transfer",
        choices=["linear", "srgb"],
        help="how values relate to light; assumed sRGB for integer files, linear for float. "
        "With --reference it applies to both files",
    )
    parser.add_argument(
        "--white",
        type=float,
        help="value of full scale, for example 4095 for 12-bit data stored in 16 bits. "
        "With --reference it applies to both files",
    )
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else None
    map_path = Path(args.map) if args.map else None
    noise_path = Path(args.noise_map) if args.noise_map else None
    curve_path = Path(args.noise_curve) if args.noise_curve else None
    stray_path = Path(args.stray_map) if args.stray_map else None
    spectrum_path = Path(args.spectrum) if args.spectrum else None
    if map_path is not None and args.reference is None:
        parser.error("--map needs --reference: the map is the difference between two pictures")
    if args.aligned and args.reference is None:
        parser.error("--aligned needs --reference: it says the test picture lies on the reference")

    try:
        image = load_image(args.image, transfer=args.transfer, white=args.white)
    except (OSError, ValueError, EOFError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    reference = None
    if args.reference is not None:
        try:
            reference = load_image(args.reference, transfer=args.transfer, white=args.white)
        except (OSError, ValueError, EOFError, Image.DecompressionBombError) as exc:
            parser.error(f"--reference: {exc}")
    if out is not None and not out.parent.is_dir():
        parser.error(f"--out: the folder {out.parent} does not exist")
    if out is not None and out.is_dir():
        parser.error(f"--out: {out} is a folder")
    if out is not None and out.exists() and out.samefile(args.image):
        parser.error("--out would overwrite the input image")
    if out is not None and args.reference is not None and out.exists():
        if out.samefile(args.reference):
            parser.error("--out would overwrite the reference image")
    if map_path is not None:
        if map_path.suffix.lower() != ".png":
            parser.error("--map: the file name must end in .png")
        if not map_path.parent.is_dir():
            parser.error(f"--map: the folder {map_path.parent} does not exist")
        if map_path.is_dir():
            parser.error(f"--map: {map_path} is a folder")
        inputs = [args.image] + ([args.reference] if args.reference is not None else [])
        if map_path.exists() and any(map_path.samefile(i) for i in inputs):
            parser.error("--map would overwrite one of the input pictures")
        if out is not None and map_path.resolve() == out.resolve():
            parser.error("--map and --out name the same file")
    earlier = [("--map", map_path)]
    for flag, path in (
        ("--noise-map", noise_path),
        ("--noise-curve", curve_path),
        ("--stray-map", stray_path),
        ("--spectrum", spectrum_path),
    ):
        if path is None:
            continue
        if path.suffix.lower() != ".png":
            parser.error(f"{flag}: the file name must end in .png")
        if not path.parent.is_dir():
            parser.error(f"{flag}: the folder {path.parent} does not exist")
        if path.is_dir():
            parser.error(f"{flag}: {path} is a folder")
        inputs = [args.image] + ([args.reference] if args.reference is not None else [])
        if path.exists() and any(path.samefile(i) for i in inputs):
            parser.error(f"{flag} would overwrite one of the input pictures")
        if out is not None and path.resolve() == out.resolve():
            parser.error(f"{flag} and --out name the same file")
        for other_flag, other in earlier:
            if other is not None and path.resolve() == other.resolve():
                parser.error(f"{flag} and {other_flag} name the same file")
        earlier.append((flag, path))
    comparison, curve, found = None, [], None
    if reference is not None:
        try:
            check_comparable(image, reference)
        except ValueError as exc:
            parser.error(f"--reference: {exc}")
    results, local, bright, strays, waves, grid, patch_eigen, bands, edges = analyze_all(image)
    if reference is not None:
        try:
            compared = compare_all(
                image,
                reference,
                aligned=args.aligned,
                strays=strays,
                bands=bands,
                ringing=edges,
            )
        except ValueError as exc:
            parser.error(f"--reference: {exc}")
        comparison, curve, found = compared.results, compared.curve, compared.difference_map
    unevenness = next(r for r in results if r.name == "noise_unevenness")
    print(_describe(image))
    _print_results(results)
    print(
        second_opinion_line(
            patch_eigen,
            next(r for r in results if r.name == "noise_level"),
            next(r for r in results if r.name == "noise_level_second_opinion"),
        )
    )
    print(local_line(local, unevenness))
    print(curve_line(bright, image))
    print(stray_line(strays, next(r for r in results if r.name == "stray_pixels")))
    print(periodic_line(waves, next(r for r in results if r.name == "periodic_peaks"), image))
    print(grid_line(grid, next(r for r in results if r.name == "block_grid")))
    print(banding_line(next(r for r in results if r.name == "banding")))
    print(ringing_line(next(r for r in results if r.name == "ringing")))
    if reference is not None and comparison is not None:
        print(f"compared with {_describe(reference)}")
        if compared.measured is not None and compared.lined_up is not None:
            print(aligned_line(compared.measured, compared.lined_up))
        _print_results(comparison)
        factor = compared.levels_factor
        if found is not None:
            print(where_line(found, factor))
            added = next(r for r in comparison if r.name == ADDED_WAVES_NAME)
            print(added_periodic_line(found.waves, added, factor))
            missing = next(r for r in comparison if r.name == NOT_IN_REFERENCE_NAME)
            print(not_in_reference_line(missing))
            print(banding_added_line(next(r for r in comparison if r.name == BANDING_ADDED_NAME)))
            print(added_ringing_line(next(r for r in comparison if r.name == ADDED_RINGING_NAME)))
        else:
            print("difference map: too few pixels shared to make one")
    status = 0
    written: list[tuple[str, Path]] = []
    if map_path is not None and reference is not None:
        status |= _write_picture(
            "--map",
            "map",
            "map",
            map_path,
            written,
            None
            if found is None
            else lambda: render_map(
                grey_picture(image.luma, image.white, image.transfer),
                found,
                factor,
                Path(args.image).name,
            ),
            "no map was written; the pictures share too few pixels",
        )
    if noise_path is not None:
        status |= _write_picture(
            "--noise-map",
            "noise map",
            "map",
            noise_path,
            written,
            None
            if local is None
            else lambda: render_noise_map(
                grey_picture(image.luma, image.white, image.transfer),
                local,
                None if (image.white_assumed and image.above_white) else 255 / image.white,
                Path(args.image).name,
            ),
            "no map was written; the picture has no 2 x 2 block",
        )
    if curve_path is not None:
        gain = next(r for r in results if r.name == "noise_gain")
        status |= _write_picture(
            "--noise-curve",
            "noise curve",
            "picture",
            curve_path,
            written,
            None
            if bright is None
            else lambda: render_noise_curve(bright, image, gain, Path(args.image).name),
            "no picture was written; the picture has no 2 x 2 block",
        )
    if stray_path is not None:
        drawn = (
            strays if reference is None else (None if found is None else found.strays_in_picture())
        )
        status |= _write_picture(
            "--stray-map",
            "stray map",
            "map",
            stray_path,
            written,
            None
            if drawn is None or drawn.tested == 0
            else lambda: render_stray_map(
                grey_picture(image.luma, image.white, image.transfer),
                drawn,
                Path(args.image).name,
                reference is not None,
            ),
            "no map was written; no pixel has a full 3 x 3 window of valid values"
            if reference is None
            else "no map was written; the pictures share too few pixels",
        )
    if spectrum_path is not None:
        status |= _write_picture(
            "--spectrum",
            "spectrum",
            "picture",
            spectrum_path,
            written,
            None
            if waves.log_spectrum is None
            else lambda: render_spectrum(waves, Path(args.image).name),
            f"no picture was written; the picture has no floor of the spectrum ({waves.reason})",
        )
    if out is not None:
        # A picture's path can only be compared by file once the picture exists, which catches
        # a second spelling of the same name that the check before the work cannot see.
        same = _same_file_as(out, written)
        if same is not None:
            print(f"--out: not written, it is the same file as the {same}", file=sys.stderr)
            return 1
        block = (
            None
            if reference is None or comparison is None
            else comparison_block(
                reference,
                comparison,
                curve,
                None if found is None else map_block(found, compared.pair),
                args.aligned,
            )
        )
        local_block = None if local is None else local_noise_block(local, image)
        try:
            write_report(
                out,
                build_report(
                    image,
                    results,
                    block,
                    local_block,
                    noise_curve_block(bright, image),
                    stray_block(strays, image),
                    periodic_block(waves, image),
                    grid_block(grid, image),
                    patches_block(
                        patch_eigen,
                        next(r for r in results if r.name == "noise_level"),
                        next(r for r in results if r.name == "noise_level_second_opinion"),
                        image,
                    ),
                    banding_block(bands),
                    ringing_block(edges),
                ),
            )
        except OSError as exc:
            print(f"--out: the report was not written: {exc}", file=sys.stderr)
            status = 1
        else:
            print(f"report written to {out}")
    print("\n".join(summary_lines(results + (comparison or []))))
    return status


if __name__ == "__main__":
    sys.exit(main())
