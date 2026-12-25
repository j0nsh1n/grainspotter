"""Command line: analyze one image, print the readings, optionally write the report."""

import argparse
import sys
from pathlib import Path

from PIL import Image

from noise_analyzer.compare import compare_all, comparison_block, map_block
from noise_analyzer.diffmap import DifferenceMap
from noise_analyzer.image import WorkingImage, load_image
from noise_analyzer.mapimage import grey_picture, render_map
from noise_analyzer.report import analyze, build_report, write_report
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
    comparison, curve, found = None, [], None
    if reference is not None:
        try:
            compared = compare_all(image, reference)
        except ValueError as exc:
            parser.error(f"--reference: {exc}")
        comparison, curve, found = compared.results, compared.curve, compared.difference_map
    results = analyze(image)
    print(_describe(image))
    _print_results(results)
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
    if out is not None:
        # The map's own path can only be compared by file once the map exists, which catches
        # a second spelling of the same name that the check before the work cannot see.
        if map_path is not None and out.exists() and out.samefile(map_path):
            print("--out: not written, it is the same file as the map", file=sys.stderr)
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
        try:
            write_report(out, build_report(image, results, block))
        except OSError as exc:
            print(f"--out: the report was not written: {exc}", file=sys.stderr)
            status = 1
        else:
            print(f"report written to {out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
