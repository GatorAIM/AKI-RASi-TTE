"""Shared command-line arguments for stand-alone figure scripts."""

import argparse
from pathlib import Path


def paths(description, *, requires_input=False):
    """Collect paths before loading a plotting backend or opening any files."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--fonts",
        type=Path,
        required=True,
        help="Directory of Times New Roman TTF files",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination directory for figures"
    )
    if requires_input:
        parser.add_argument(
            "--input",
            type=Path,
            required=True,
            help="Aggregate file in the format described in README.md",
        )
    args = parser.parse_args()
    if not args.fonts.is_dir():
        parser.error("--fonts must be a directory")
    if requires_input and not args.input.is_file():
        parser.error("--input must be a file")
    args.output.mkdir(parents=True, exist_ok=True)
    if requires_input:
        return args.fonts, args.output, args.input
    return args.fonts, args.output
