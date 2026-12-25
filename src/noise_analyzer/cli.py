"""Command line: analyze one image, print the readings, optionally write the report."""

import argparse
import sys
from pathlib import Path

from PIL import Image

from noise_analyzer.compare import compare_all, comparison_block, map_block
from noise_analyzer.diffmap import DifferenceMap
from noise_analyzer.image import WorkingImage, load_image
from noise_analyzer.localmap import LocalNoise, local_noise_block
from noise_analyzer.mapimage import grey_picture, render_map, render_noise_map
from noise_analyzer.report import analyze_all, build_report, write_report
from noise_analyzer.result import Result


def _describe(image: WorkingImage) -> str:
    assumed = " (assumed)" if image.transfer_assumed else ""
    depth = f"{image.bit_depth}-bit" if image.bit_depth else f"full scale {image.white:g}"
    lines = [f"{image.source}: {image.width} x {image.height}, {depth}, {image.transfer}{assumed}"]
    lines += [f"  note: {note}" for note in image.notes]
    return "\n".join(lines)


def _print_results(results: list[Result]) -> None:
    for r in results:
        value = "no reading" if r.value is None else f"{r.value:.4g} {r.unit}"
        if r.value is None and r.details.get("reason"):
            value += f", {r.details['reason']}"
        spread = "" if r.spread is None else f" (scatter {r.spread:.2g})"
        failed = [c.name for c in r.checks if not c.passed]
        verdict = "failed: " + ", ".join(failed) if failed else "all checks passed"
        print(f"  {r.name}: {value}{spread} [{verdict}]")


def local_line(local: LocalNoise | None, result: Result) -> str:
    """One line on the local noise map: how many windows, how much the noise differs, its level."""
    if local is None:
        return "local noise map: the picture holds no 2 x 2 block"
    d = result.details
    head = (
        f"local noise map: {d['windows_read']} of {d['windows']} windows of "
        f"{d['window_pixels']} x {d['window_pixels']} pixels read, {d['windows_marked']} marked "
        f"as scene detail, {d['windows_kept']} kept"
    )
    failed = [c.name for c in result.checks if not c.passed]
    if result.value is None:
        why = f"a check failed ({', '.join(failed)})" if failed else "too few windows"
        return f"{head}; not compared, {why}"
    in_levels = d["level_p10_in_8bit_levels"] is not None
    low, high = (
        (d["level_p10_in_8bit_levels"], d["level_p90_in_8bit_levels"])
        if in_levels
        else (d["level_p10"], d["level_p90"])
    )
    level = (
        f"{low:.3g} to {high:.3g}{' levels' if in_levels else ''} at the 10th to 90th percentile"
    )
    if failed:
        return (
            f"{head}; not compared, a check failed ({', '.join(failed)}); "
            f"unevenness {result.value:.2f}, level {level}"
        )
    spread = result.spread or 0.0
    differs = f"{result.value:.0%} (scatter {spread:.0%})"
    if result.value <= 3 * spread:
        same = f"about the same in every window, differing by {differs}"
        return f"{head}; the noise is {same}, level {level}"
    return f"{head}; the noise differs between windows by {differs}, level {level}"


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
        "as the test picture, and --transfer and --white apply to both files",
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
        "marked as scene detail hatched. It describes the test picture alone, also with "
        "--reference",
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
    if map_path is not None and args.reference is None:
        parser.error("--map needs --reference: the map is the difference between two pictures")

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
    if noise_path is not None:
        if noise_path.suffix.lower() != ".png":
            parser.error("--noise-map: the file name must end in .png")
        if not noise_path.parent.is_dir():
            parser.error(f"--noise-map: the folder {noise_path.parent} does not exist")
        if noise_path.is_dir():
            parser.error(f"--noise-map: {noise_path} is a folder")
        inputs = [args.image] + ([args.reference] if args.reference is not None else [])
        if noise_path.exists() and any(noise_path.samefile(i) for i in inputs):
            parser.error("--noise-map would overwrite one of the input pictures")
        if out is not None and noise_path.resolve() == out.resolve():
            parser.error("--noise-map and --out name the same file")
        if map_path is not None and noise_path.resolve() == map_path.resolve():
            parser.error("--noise-map and --map name the same file")
    comparison, curve, found = None, [], None
    if reference is not None:
        try:
            compared = compare_all(image, reference)
        except ValueError as exc:
            parser.error(f"--reference: {exc}")
        comparison, curve, found = compared.results, compared.curve, compared.difference_map
    results, local = analyze_all(image)
    unevenness = results[-1]
    print(_describe(image))
    _print_results(results)
    print(local_line(local, unevenness))
    if reference is not None and comparison is not None:
        print(f"compared with {_describe(reference)}")
        _print_results(comparison)
        factor = compared.levels_factor
        if found is not None:
            print(where_line(found, factor))
        else:
            print("difference map: too few pixels shared to make one")
    status = 0
    if map_path is not None and reference is not None:
        if found is None:
            print("--map: no map was written; the pictures share too few pixels", file=sys.stderr)
            status = 1
        else:
            grey = grey_picture(image.luma, image.white, image.transfer)
            picture = render_map(grey, found, factor, Path(args.image).name)
            try:
                picture.save(map_path, format="PNG")
            except OSError as exc:
                print(f"--map: the map was not written: {exc}", file=sys.stderr)
                status = 1
            else:
                print(f"map written to {map_path}")
    if noise_path is not None:
        if map_path is not None and noise_path.exists() and noise_path.samefile(map_path):
            print("--noise-map: not written, it is the same file as the map", file=sys.stderr)
            return 1
        if local is None:
            print(
                "--noise-map: no map was written; the picture has no 2 x 2 block", file=sys.stderr
            )
            status = 1
        else:
            grey = grey_picture(image.luma, image.white, image.transfer)
            factor_local = (
                None if (image.white_assumed and image.above_white) else 255 / image.white
            )
            picture = render_noise_map(grey, local, factor_local, Path(args.image).name)
            try:
                picture.save(noise_path, format="PNG")
            except OSError as exc:
                print(f"--noise-map: the map was not written: {exc}", file=sys.stderr)
                status = 1
            else:
                print(f"noise map written to {noise_path}")
    if out is not None:
        # A picture's path can only be compared by file once the picture exists, which catches
        # a second spelling of the same name that the check before the work cannot see.
        for flag, written in (("map", map_path), ("noise map", noise_path)):
            if written is not None and out.exists() and out.samefile(written):
                print(f"--out: not written, it is the same file as the {flag}", file=sys.stderr)
                return 1
        block = (
            None
            if reference is None or comparison is None
            else comparison_block(
                reference,
                comparison,
                curve,
                None if found is None else map_block(found, compared.pair),
            )
        )
        local_block = None if local is None else local_noise_block(local, image)
        try:
            write_report(out, build_report(image, results, block, local_block))
        except OSError as exc:
            print(f"--out: the report was not written: {exc}", file=sys.stderr)
            status = 1
        else:
            print(f"report written to {out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
