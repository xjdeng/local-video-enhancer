from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class MediaError(RuntimeError):
    pass


def run(args, **kwargs):
    try:
        p = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", **kwargs)
    except FileNotFoundError as e:
        raise MediaError(f"Missing executable: {args[0]}") from e
    if p.returncode:
        raise MediaError(f"{args[0]} failed ({p.returncode}): {p.stderr[-3500:]}")
    return p.stdout


def ffmpeg():
    return os.environ.get("VIDEO_ENHANCER_FFMPEG", "ffmpeg")


def ffprobe():
    return os.environ.get("VIDEO_ENHANCER_FFPROBE", "ffprobe")


def fraction(value, default=Fraction(0)):
    try:
        return Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return default


@dataclass
class Media:
    path: Path
    data: dict
    video: dict
    audio: dict | None

    @property
    def width(self): return int(self.video["width"])
    @property
    def height(self): return int(self.video["height"])
    @property
    def fps(self): return fraction(self.video.get("avg_frame_rate")) or fraction(self.video.get("r_frame_rate"))
    @property
    def duration(self): return float(self.video.get("duration", self.data["format"].get("duration", 0)))
    @property
    def sar(self): return fraction(self.video.get("sample_aspect_ratio"), Fraction(1)) or Fraction(1)
    @property
    def rotation(self):
        return next((int(s.get("rotation", 0)) % 360 for s in self.video.get("side_data_list", [])
                     if "rotation" in s), 0)


def inspect(path):
    data = json.loads(run([ffprobe(), "-v", "error", "-show_streams", "-show_format", "-show_chapters", "-of", "json", path]))
    videos = [s for s in data.get("streams", []) if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise MediaError(f"No primary video: {path}")
    audios = [s for s in data["streams"] if s.get("codec_type") == "audio"]
    return Media(Path(path), data, videos[0], audios[0] if audios else None)


# Strict allowlist, including VALUES, makes output muxer fields deterministic.
# Arbitrary source encoders/handlers/languages are not accepted as technical tags.
FORMAT_ALLOWED = {"major_brand": {"isom"}, "minor_version": {"512"},
                  "compatible_brands": {"isomiso2avc1mp41", "isomiso2mp41", "isomiso2av01mp41", "isomav01iso2mp41", "isomiso2vp09mp41"}}
STREAM_ALLOWED = {"language": {"und"}, "handler_name": {"VideoHandler", "SoundHandler"},
                  "vendor_id": {"[0][0][0][0]"}}


def metadata_reasons(media):
    reasons = []
    fmt = media.data["format"]
    for k, v in fmt.get("tags", {}).items():
        if str(v) not in FORMAT_ALLOWED.get(k.lower(), set()): reasons.append(f"format:{k}")
    selected = {media.video["index"]}
    if media.audio: selected.add(media.audio["index"])
    for stream in media.data["streams"]:
        if stream["index"] not in selected:
            reasons.append(f"auxiliary stream:{stream['index']}")
        for k, v in stream.get("tags", {}).items():
            if str(v) not in STREAM_ALLOWED.get(k.lower(), set()): reasons.append(f"stream:{k}")
    if media.data.get("chapters"): reasons.append("chapters")
    return reasons


def clean_args():
    return ["-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
            "-metadata", "encoder=", "-metadata:s:v:0", "encoder=",
            "-metadata:s:v:0", "handler_name=VideoHandler",
            "-metadata:s:a:0", "handler_name=SoundHandler", "-fflags", "+bitexact",
            "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-movflags", "+faststart"]


@dataclass
class Plan:
    upscale: bool
    interpolate: bool
    cleanup: bool
    width: int
    height: int
    fps: Fraction
    reasons: list[str]

    @property
    def needed(self): return self.upscale or self.interpolate or self.cleanup


def plan(media, target_short=1080, target_fps=Fraction(30)):
    up = min(media.width, media.height) < target_short
    interp = 0 < media.fps < Fraction(47, 2) and media.fps < target_fps
    scale = Fraction(target_short, min(media.width, media.height)) if up else Fraction(1)
    # Round to even pixels for NVENC 4:2:0. Worker sets SAR to preserve exact DAR.
    w, h = ((int(round(n * scale / 2)) * 2) for n in (media.width, media.height)) if up else (media.width, media.height)
    reasons = metadata_reasons(media)
    return Plan(up, interp, bool(reasons), w, h, target_fps if interp else media.fps, reasons)


def validate(source, output, wanted):
    out = inspect(output)
    if (out.width, out.height) != (wanted.width, wanted.height):
        raise MediaError("Output dimensions differ from plan")
    if (wanted.upscale or wanted.interpolate) and out.video.get("codec_name") != "h264":
        raise MediaError("AI output is not H.264")
    if wanted.interpolate and abs(float(out.fps - wanted.fps)) > 0.02:
        raise MediaError("Output FPS differs from plan")
    if not wanted.interpolate:
        # Container avg_frame_rate can be misleading on VFR/edit-list inputs.
        # Preserve the actual presentation schedule, not a guessed CFR grid.
        def timestamps(path):
            payload = json.loads(run([ffprobe(), "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "frame=pts_time", "-of", "json", path]))
            values = [float(f["pts_time"]) for f in payload["frames"] if "pts_time" in f]
            return [v - values[0] for v in values] if values else []
        old, new = timestamps(source.path), timestamps(output)
        if not old or len(old) != len(new) or any(abs(a-b) > 0.0001 for a,b in zip(old,new)):
            raise MediaError("Source frame presentation timing changed")
    tolerance = max(0.1, 1.1 / float(wanted.fps))
    if abs(out.duration - source.duration) > tolerance:
        raise MediaError(f"Video duration changed: {source.duration} -> {out.duration}")
    if out.rotation != source.rotation:
        raise MediaError("Display rotation changed")
    old_dar = Fraction(source.width, source.height) * source.sar
    new_dar = Fraction(out.width, out.height) * out.sar
    if abs(float(new_dar / old_dar) - 1) > 0.001:
        raise MediaError("Display aspect ratio changed")
    if bool(out.audio) != bool(source.audio):
        raise MediaError("Audio presence changed")
    if source.audio:
        for field in ("duration", "start_time"):
            old = float(source.audio.get(field, 0)) - (float(source.video.get("start_time", 0)) if field == "start_time" else 0)
            new = float(out.audio.get(field, 0)) - (float(out.video.get("start_time", 0)) if field == "start_time" else 0)
            if abs(new - old) > tolerance:
                raise MediaError(f"Audio {field} changed relative to video")
        for field in ("channels", "sample_rate"):
            if out.audio.get(field) != source.audio.get(field): raise MediaError(f"Audio {field} changed")
    if metadata_reasons(out):
        raise MediaError(f"Metadata policy failed: {metadata_reasons(out)}")
    run([ffmpeg(), "-v", "error", "-xerror", "-i", output, "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"])
    return out
