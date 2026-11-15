from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

from .media import MediaError, inspect, plan
from .pipeline import discover, output_directory, process


class HelpOnErrorParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_help(sys.stderr)
        self.exit(2, f"\nerror: {message}\n")


def fps_value(value):
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as e:
        raise argparse.ArgumentTypeError("FPS must be a number or fraction, such as 30 or 30000/1001") from e


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "image-metadata":
        try:
            from .image_cli import main as image_main
        except ModuleNotFoundError as exc:
            if exc.name != "PIL":
                raise
            print("Image metadata cleanup requires Pillow. Install the image extra or use the project environment.",
                  file=sys.stderr)
            return 1

        return image_main(argv[1:])
    p = HelpOnErrorParser(
        prog="enhancer", description="Local NVIDIA VSR HIGH + RIFE 4.25 + metadata cleanup",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='For image metadata cleanup, run enhancer image-metadata --help.')
    p.add_argument("input", type=Path, help="Input video file or directory; quote paths containing spaces")
    p.add_argument("--recursive", action="store_true", help="Include subdirectories, excluding previous output folders")
    p.add_argument("--dry-run", action="store_true", help="Show required operations without processing files")
    p.add_argument("--overwrite", action="store_true", help="Replace originals only after successful validation")
    p.add_argument("--output-parent", type=Path, help="Parent of a new timestamped output folder")
    p.add_argument("--target-short", type=int, default=1080, help="Target shorter dimension in pixels; positive even integer")
    p.add_argument("--target-fps", type=fps_value, default=Fraction(30), help="Interpolation target FPS; existing rates are never reduced")
    p.add_argument("--order", choices=["rife-vsr", "vsr-rife"], default="rife-vsr", help="Order when both AI operations are needed")
    p.add_argument("--worker-python", type=Path, default=Path(sys.executable), help="Python interpreter containing the AI dependencies")
    p.add_argument("--scene-threshold", type=float, default=0.15, help="Scene-cut sensitivity threshold in (0, 1]")
    args = p.parse_args(argv)
    if args.target_short < 2 or args.target_short % 2: p.error("--target-short must be a positive even integer")
    if args.target_fps <= 0: p.error("--target-fps must be positive")
    if not 0 < args.scene_threshold <= 1: p.error("--scene-threshold must be in (0, 1]")
    if args.overwrite and args.output_parent: p.error("--output-parent cannot be combined with --overwrite")
    if not args.input.exists(): p.error(f"Input file or directory does not exist: {args.input}")
    output = None
    failures = completed = skipped = 0
    used_names = set()
    try:
        files = discover(args.input.resolve(), args.recursive)
        if not files: print("No video inputs found.")
        for path in files:
            try:
                source = inspect(path)
                wanted = plan(source, args.target_short, args.target_fps)
                print(f"{path.name}: {source.width}x{source.height} {float(source.fps):.3f} FPS; "
                      f"VSR={'yes' if wanted.upscale else 'skip'}, RIFE={'yes' if wanted.interpolate else 'skip'}, "
                      f"metadata={'clean' if wanted.cleanup else 'skip'} -> {wanted.width}x{wanted.height} {float(wanted.fps):.3f} FPS", flush=True)
                if not wanted.needed:
                    skipped += 1
                    continue
                if args.dry_run: continue
                if args.overwrite: destination = path
                else:
                    if output is None:
                        parent = args.output_parent or (args.input if args.input.is_dir() else args.input.parent)
                        parent.mkdir(parents=True, exist_ok=True)
                        output = output_directory(parent.resolve())
                    name = path.stem + ".mp4"
                    n = 2
                    while name.lower() in used_names or (output / name).exists():
                        name = f"{path.stem}_{n}.mp4"; n += 1
                    used_names.add(name.lower())
                    destination = output / name
                process(source, wanted, destination, overwrite=args.overwrite, order=args.order,
                        worker_python=args.worker_python, scene_threshold=args.scene_threshold)
                completed += 1
            except (MediaError, OSError) as e:
                failures += 1
                print(f"ERROR {path.name}: {e}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("Interrupted; unvalidated originals were preserved.", file=sys.stderr)
        return 130
    except (MediaError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Finished: {completed} processed, {skipped} skipped, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__": sys.exit(main())
