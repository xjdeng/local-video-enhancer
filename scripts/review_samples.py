"""Compare three user-selected clips; media and reports stay outside Git."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source low-FPS clip")
    parser.add_argument("rife_vsr", type=Path, help="RIFE then VSR output")
    parser.add_argument("vsr_rife", type=Path, help="VSR then RIFE output")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--times", type=float, nargs="+", default=[0.533333, 1.033333, 2.1])
    args = parser.parse_args()
    files = [("Source", args.source), ("RIFE -> VSR", args.rife_vsr), ("VSR -> RIFE", args.vsr_rife)]
    sheet = Image.new("RGB", (3 * 324, len(args.times) * 596), "#202020")
    draw = ImageDraw.Draw(sheet)
    results, thumbs = {}, []
    for col, (title, path) in enumerate(files):
        frames = []
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                frames.append((float(frame.time), frame.to_image().resize((320, 555))))
        if len(frames) < 3: parser.error(f"At least three frames are required: {path}")
        values = np.stack([np.asarray(img.resize((80, 139)), dtype=np.float32) / 255 for _, img in frames])
        delta = np.abs(np.diff(values, axis=0)).mean(axis=(1, 2, 3))
        acceleration = np.abs(np.diff(values, n=2, axis=0)).mean(axis=(1, 2, 3))
        results[title] = {"frames": len(frames), "mean_adjacent_frame_rgb_difference": float(delta.mean()),
                          "p95_adjacent_frame_rgb_difference": float(np.percentile(delta, 95)),
                          "mean_temporal_second_difference": float(acceleration.mean())}
        thumbs.append(values)
        for row, t in enumerate(args.times):
            stamp, img = min(frames, key=lambda f: abs(f[0] - t))
            x, y = col * 324, row * 596
            draw.text((x + 3, y + 5), title, fill="white")
            draw.text((x + 3, y + 23), f"PTS {stamp:.4f}s", fill="white")
            sheet.paste(img, (x + 2, y + 39))
    if thumbs[1].shape == thumbs[2].shape:
        results["between_orders_mean_rgb_difference"] = float(np.abs(thumbs[1] - thumbs[2]).mean())
    results["caveat"] = "Descriptive thumbnail statistics only; no optical-flow compensation or quality ground truth. Native low-FPS footage and playback review are still needed."
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output_dir / "quality_review.jpg", quality=94)
    (args.output_dir / "quality_review.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__": main()
