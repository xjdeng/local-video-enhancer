from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from .media import MediaError, clean_args, ffmpeg, inspect, run, validate


def output_directory(parent):
    base = parent / datetime.now().strftime("output_%Y%m%d_%H%M%S")
    candidate = base
    number = 1
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = base.with_name(f"{base.name}_{number}")
            number += 1


def discover(path, recursive=False):
    suffixes = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"}
    if path.is_file(): return [path]
    if not path.is_dir(): raise MediaError(f"Input does not exist: {path}")
    found = []
    for folder, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(("output_", ".enhance-")) and not d.startswith("."))
        for name in sorted(files):
            item = Path(folder) / name
            if item.suffix.lower() in suffixes: found.append(item)
        if not recursive: break
    return found


def inference(source, output, wanted, order, worker_python, scene_threshold):
    cmd = [str(worker_python), "-m", "enhancer.worker", str(source.path), str(output),
           "--width", str(wanted.width), "--height", str(wanted.height),
           "--fps", str(wanted.fps), "--duration", str(source.duration),
           "--video-index", str(source.video["index"]),
           "--order", order, "--scene-threshold", str(scene_threshold)]
    if wanted.upscale: cmd.append("--vsr")
    if wanted.interpolate: cmd.append("--rife")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace",
                          cwd=Path(__file__).resolve().parents[1]) as proc:
        tail = []
        try:
            for line in proc.stdout:
                print("  " + line.rstrip(), flush=True)
                tail = (tail + [line])[-15:]
            code = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if code: raise MediaError("AI worker failed: " + "".join(tail)[-3000:])


def mux(source, destination, video=None):
    cmd = [ffmpeg(), "-y", "-v", "error"]
    if video:
        # Worker video starts at zero. Keep original A/V offset and packet timing.
        offset = float(source.video.get("start_time", 0))
        cmd += ["-copyts", "-itsoffset", str(offset), "-i", str(video), "-i", str(source.path),
                "-map", "0:v:0"]
        if source.audio: cmd += ["-map", f"1:{source.audio['index']}"]
        cmd += ["-c:v", "copy"]
    else:
        cmd += ["-copyts", "-i", str(source.path), "-map", f"0:{source.video['index']}"]
        if source.audio: cmd += ["-map", f"0:{source.audio['index']}"]
        cmd += ["-c:v", "copy"]
    if source.audio:
        codec = source.audio.get("codec_name")
        # Preserve MP4-compatible codecs; explicitly announce necessary AAC conversion.
        if codec in {"aac", "mp3", "ac3", "eac3", "alac"}: cmd += ["-c:a", "copy"]
        else:
            print(f"  Audio {codec} is converted to AAC for MP4 compatibility", flush=True)
            cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += clean_args() + ["-avoid_negative_ts", "disabled", str(destination)]
    run(cmd)


def process(source, wanted, destination, *, overwrite=False, order="rife-vsr",
            worker_python=sys.executable, scene_threshold=0.15):
    if not wanted.needed: return None
    if overwrite and source.path.suffix.lower() not in {".mp4", ".m4v", ".mov"}:
        raise MediaError("Overwrite requires an MP4/M4V/MOV original; use default mode for other containers")
    if wanted.upscale or wanted.interpolate:
        if source.rotation:
            raise MediaError("AI processing of display-matrix rotated video is not supported in POC v1; original preserved")
        if source.video.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
            raise MediaError("HDR AI processing is not supported; original preserved")
        if source.fps <= 0 or source.duration <= 0: raise MediaError("Unknown video timing; original preserved")
    start = time.perf_counter()
    original_stat = source.path.stat()
    # Same destination filesystem, and cleanup on exceptions/KeyboardInterrupt.
    with tempfile.TemporaryDirectory(prefix=".enhance-", dir=destination.parent) as work:
        work = Path(work)
        staged = work / "validated.mp4"
        video = None
        if wanted.upscale or wanted.interpolate:
            video = work / "inference.mp4"
            inference(source, video, wanted, order, worker_python, scene_threshold)
        mux(source, staged, video)
        validate(source, staged, wanted)
        if overwrite:
            current_stat = source.path.stat()
            if (current_stat.st_size, current_stat.st_mtime_ns) != (original_stat.st_size, original_stat.st_mtime_ns):
                raise MediaError("Source changed during processing; refusing replacement")
            os.replace(staged, destination)
        else:
            # Windows rename refuses to overwrite an existing destination.
            # Hardlink gives atomic no-clobber publication on other platforms too.
            os.link(staged, destination)
    elapsed = time.perf_counter() - start
    print(f"DONE {destination} ({elapsed:.2f}s, validated)", flush=True)
    return elapsed
