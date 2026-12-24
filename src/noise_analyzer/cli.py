"""Command line: analyze one image, print the readings, optionally write the report."""

import argparse
import sys
from pathlib import Path

from PIL import Image

from noise_analyzer.image import load_image
from noise_analyzer.report import analyze, build_report, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="noise-analyzer",
        description="Measure noise in an image and say which checks each reading passed.",
    )
    parser.add_argument(
        "image", help="a picture file, or a .npy array of shape (H, W) or (H, W, C)"
    )
    parser.add_argument("--out", help="write the full report to this JSON file")
    parser.add_argument(
        "--transfer",
        choices=["linear", "srgb"],
        help="how values relate to light; assumed sRGB for integer files, linear for float",
    )
    parser.add_argument(
        "--white",
        type=float,
        help="value of full scale, for example 4095 for 12-bit data stored in 16 bits",
    )
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else None

    try:
        image = load_image(args.image, transfer=args.transfer, white=args.white)
    except (OSError, ValueError, EOFError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    if out is not None and not out.parent.is_dir():
        parser.error(f"--out: the folder {out.parent} does not exist")
    if out is not None and out.is_dir():
        parser.error(f"--out: {out} is a folder")
    if out is not None and out.exists() and out.samefile(args.image):
        parser.error("--out would overwrite the input image")
    results = analyze(image)
    assumed = " (assumed)" if image.transfer_assumed else ""
    depth = f"{image.bit_depth}-bit" if image.bit_depth else f"full scale {image.white:g}"
    print(f"{image.source}: {image.width} x {image.height}, {depth}, {image.transfer}{assumed}")
    for note in image.notes:
        print(f"  note: {note}")
    for r in results:
        value = "no reading" if r.value is None else f"{r.value:.4g} {r.unit}"
        spread = "" if r.spread is None else f" (scatter {r.spread:.2g})"
        failed = [c.name for c in r.checks if not c.passed]
        verdict = "failed: " + ", ".join(failed) if failed else "all checks passed"
        print(f"  {r.name}: {value}{spread} [{verdict}]")
    if out is not None:
        write_report(out, build_report(image, results))
        print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
