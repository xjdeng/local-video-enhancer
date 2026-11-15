from __future__ import annotations

import argparse
import io
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

from PIL import Image

from .cli import HelpOnErrorParser
from .image_metadata import CLEANERS, FORMATS, image_format, validate_image
from .media import MediaError


def discover(root, recursive):
    def raise_walk_error(error):
        raise error

    for folder, dirs, files in os.walk(root, onerror=raise_walk_error):
        dirs[:] = sorted(name for name in dirs if not name.startswith(("output_", ".")))
        for name in sorted(files):
            path = Path(folder) / name
            if path.suffix.lower() in FORMATS:
                yield path
        if not recursive:
            break


def source_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_source(path, original_stat):
    if path.is_symlink() or source_identity(path.stat()) != source_identity(original_stat):
        raise MediaError("Source changed during processing")


def existing_output(path, cleaned):
    if path.is_symlink():
        raise MediaError(f"Output conflict: {path}")
    try:
        if path.read_bytes() == cleaned:
            return True
    except FileNotFoundError:
        return False
    raise MediaError(f"Output conflict: {path}")


def validate_cleaned(image_input, cleaned, format_name):
    if CLEANERS[format_name](cleaned) != cleaned:
        raise MediaError("Output failed the metadata policy")
    validate_image(image_input, format_name)


def process(path, destination, *, overwrite, dry_run):
    if path.is_symlink() or not path.is_file():
        raise MediaError("Input must be a regular image file")
    format_name = image_format(path)
    original_stat = path.stat()
    original = path.read_bytes()
    cleaned = CLEANERS[format_name](original)
    validate_image(io.BytesIO(original), format_name)
    check_source(path, original_stat)
    if original == cleaned:
        return "clean"
    if not overwrite and existing_output(destination, cleaned):
        return "up to date"
    if dry_run:
        validate_cleaned(io.BytesIO(cleaned), cleaned, format_name)
        check_source(path, original_stat)
        return f"would write {destination}"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".image-metadata-", dir=destination.parent) as work:
        staged = Path(work) / destination.name
        staged.write_bytes(cleaned)
        staged_bytes = staged.read_bytes()
        if staged_bytes != cleaned:
            raise MediaError("Staged output differs from the planned image")
        validate_cleaned(staged, staged_bytes, format_name)
        check_source(path, original_stat)
        if overwrite:
            os.replace(staged, destination)
        else:
            try:
                if os.name == "nt":
                    os.rename(staged, destination)
                else:
                    os.link(staged, destination)
            except FileExistsError:
                if existing_output(destination, cleaned):
                    return "up to date"
                raise
    return f"wrote {destination}"


def main(argv=None):
    parser = HelpOnErrorParser(
        prog="enhancer image-metadata",
        description="Remove embedded metadata from JPEG, PNG, and WebP while preserving appearance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Image file or directory")
    parser.add_argument("--recursive", action="store_true", help="Include subdirectories")
    parser.add_argument("--dry-run", action="store_true", help="Show decisions without writing files")
    parser.add_argument("--overwrite", action="store_true", help="Replace originals after successful validation")
    parser.add_argument("--output-parent", type=Path, help="Parent of the output_images folder")
    args = parser.parse_args(argv)
    if args.overwrite and args.output_parent is not None:
        parser.error("--output-parent cannot be combined with --overwrite")
    if not args.input.exists():
        parser.error(f"Input file or directory does not exist: {args.input}")

    path = args.input.absolute()
    is_directory = path.is_dir()
    base = path if is_directory else path.parent
    output = (args.output_parent or base).absolute() / "output_images"
    failures = processed = skipped = planned = 0
    try:
        files = discover(path, args.recursive) if is_directory else [path]
        for source in files:
            destination = source if args.overwrite else output / source.relative_to(base)
            try:
                status = process(source, destination, overwrite=args.overwrite, dry_run=args.dry_run)
                print(f"{source}: {status}", flush=True)
                if status in ("clean", "up to date"):
                    skipped += 1
                elif args.dry_run:
                    planned += 1
                else:
                    processed += 1
            except (MediaError, OSError, ValueError, SyntaxError, TypeError, IndexError,
                    struct.error, zlib.error, Image.DecompressionBombError, Warning) as exc:
                failures += 1
                print(f"ERROR {source}: {exc}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("Interrupted; staged changes were discarded.", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Finished: {processed} processed, {planned} planned, {skipped} skipped, {failures} failed.")
    return 1 if failures else 0
