"""Command line: generate sample images and templates, inspect one image.

Exit codes of `inspect`: 0 PASS, 1 FAIL, 2 unusable input or output (unreadable image, unknown product,
bad spec, unwritable --annotate path).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from qcinspect import synthetic
from qcinspect.specs import SpecError, load_products
from qcinspect.vision.pipeline import inspect

EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def _read_image(path: Path) -> np.ndarray | None:
    # Decoding a byte buffer also handles paths with non-ASCII characters on Windows.
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _generate_samples(args: argparse.Namespace) -> int:
    written = synthetic.write_samples(args.out)
    print(f"wrote {len(written)} sample images to {args.out}")
    return EXIT_PASS


def _write_templates(args: argparse.Namespace) -> int:
    written = synthetic.write_templates(args.products_dir)
    print(f"wrote {len(written)} templates to {Path(args.products_dir) / 'templates'}")
    return EXIT_PASS


def _inspect(args: argparse.Namespace) -> int:
    try:
        specs = load_products(args.products_dir)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.product not in specs:
        known = ", ".join(sorted(specs))
        print(f"error: unknown product {args.product!r}; known: {known}", file=sys.stderr)
        return EXIT_USAGE
    image = _read_image(Path(args.image))
    if image is None:
        print(f"error: cannot read an image from {args.image}", file=sys.stderr)
        return EXIT_USAGE

    result, png = inspect(image, specs[args.product], annotate=args.annotate is not None)
    if png is not None:
        try:
            Path(args.annotate).write_bytes(png)
        except OSError as exc:
            print(
                f"error: cannot write the annotated image to {args.annotate}: {exc.strerror or exc}",
                file=sys.stderr,
            )
            return EXIT_USAGE
    print(json.dumps(result.to_dict(), indent=2))
    return EXIT_PASS if result.result == "PASS" else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qcinspect", description="Visual quality inspection")
    commands = parser.add_subparsers(dest="command", required=True)

    samples = commands.add_parser("generate-samples", help="write synthetic sample images")
    samples.add_argument("--out", default="samples", help="output directory (default: samples)")
    samples.set_defaults(run=_generate_samples)

    templates = commands.add_parser("write-templates", help="write the hole templates of every product")
    templates.add_argument(
        "--products-dir", default="products", help="products directory (default: products)"
    )
    templates.set_defaults(run=_write_templates)

    check = commands.add_parser("inspect", help="inspect one image and print the result as JSON")
    check.add_argument("image", help="image file (PNG, JPEG, BMP)")
    check.add_argument("--product", required=True, help="product id, as in the product spec")
    check.add_argument("--products-dir", default="products", help="products directory (default: products)")
    check.add_argument("--annotate", metavar="OUT.png", help="also write the annotated image here")
    check.set_defaults(run=_inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse exits with 2 on bad usage; return the code instead
        return int(exc.code or 0)
    return args.run(args)
