"""Streaming inference worker. No encoded intermediates, no AI fallback."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path


class VSR:
    def __init__(self, width, height, out_width, out_height):
        import nvvfx
        self.sr = nvvfx.VideoSuperRes(quality=nvvfx.effects.QualityLevel.HIGH, device=0)
        self.sr.input_width, self.sr.input_height = width, height
        self.sr.output_width, self.sr.output_height = out_width, out_height
        self.sr.load()
        if not self.sr.is_loaded:
            raise RuntimeError("NVIDIA VSR did not load")
        print(json.dumps({"engine": "NVIDIA VideoSuperRes", "quality": "HIGH", "loaded": True}), flush=True)

    def __call__(self, x):
        import torch
        result = self.sr.run(x.contiguous(), stream_ptr=torch.cuda.current_stream().cuda_stream)
        # Own the result before SDK reuses its output buffer.
        return torch.from_dlpack(result.image).clone()


class RIFE:
    def __init__(self, weights_path):
        import torch
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise RuntimeError(f"Missing RIFE weights: {weights_path}; run setup.ps1 -RifeWeights PATH")
        from ._rife.ifnet import IFNet
        self.net = IFNet().eval().cuda()
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        weights = {k.removeprefix("module."): v for k, v in weights.items()}
        # Practical-RIFE's checkpoint also stores training-only teacher/time heads.
        weights = {k: v for k, v in weights.items() if not k.startswith(("teacher.", "caltime."))}
        # Strict loading prevents accidental inference with random/missing weights.
        self.net.load_state_dict(weights, strict=True)
        print(json.dumps({"engine": "Practical-RIFE", "model": "4.25", "loaded": True, "arbitrary_timestep": True}), flush=True)

    def __call__(self, a, b, t):
        import torch
        from torch.nn import functional as F
        h, w = a.shape[1:]
        pad = (0, (-w) % 64, 0, (-h) % 64)
        x = F.pad(torch.cat((a, b), 0).unsqueeze(0), pad, mode="replicate")
        _, _, merged = self.net(x, t, [16, 8, 4, 2, 1])
        return merged[-1][0, :, :h, :w]


def scene_cut(a, b, threshold):
    from torch.nn import functional as F
    # Normalized RGB difference at thumbnail scale. Conservative and deterministic.
    aa = F.adaptive_avg_pool2d(a.unsqueeze(0), (32, 32))
    bb = F.adaptive_avg_pool2d(b.unsqueeze(0), (32, 32))
    return (aa - bb).abs().mean().item() >= threshold


def process(args):
    import av
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU or resize fallback is implemented")
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    fps = Fraction(args.fps)
    with contextlib.ExitStack() as stack:
        source = stack.enter_context(av.open(args.input))
        stream = source.streams[args.video_index]
        stream.thread_type = "AUTO"
        width, height = stream.width, stream.height
        sr = VSR(width, height, args.width, args.height) if args.vsr else None
        rife = RIFE(args.rife_weights) if args.rife else None
        output = stack.enter_context(av.open(args.output, "w", format="mp4"))
        encoded = output.add_stream("h264_nvenc", rate=fps)
        encoded.width, encoded.height = args.width, args.height
        encoded.pix_fmt = "yuv420p"
        encoded.options = {"preset": "p5", "rc": "vbr", "cq": "18", "b": "0", "bf": "0"}
        encoded.time_base = Fraction(1, 90000)
        encoded.codec_context.time_base = Fraction(1, 90000)
        # Explicit RGB -> YUV matrix and SDR signal tags avoid a 601/709 shift.
        matrix = "ITU709" if stream.codec_context.colorspace == 1 else "ITU601"
        encoded.codec_context.colorspace = 1 if matrix == "ITU709" else 6
        encoded.codec_context.color_primaries = stream.codec_context.color_primaries
        encoded.codec_context.color_trc = stream.codec_context.color_trc
        encoded.codec_context.color_range = 1
        # Preserve display aspect ratio exactly, including anamorphic inputs.
        old_sar = stream.sample_aspect_ratio or Fraction(1)
        encoded.codec_context.sample_aspect_ratio = Fraction(width, height) * old_sar * Fraction(args.height, args.width)
        encoded.codec_context.open()  # Fail immediately if NVENC is unavailable.

        frames_in = frames_out = calls = cuts = 0
        first_pts = None
        last_progress = time.monotonic()
        durations = {}

        def decoded():
            nonlocal frames_in, first_pts
            for frame in source.decode(stream):
                if frame.pts is None:
                    raise RuntimeError("Source frame has no presentation timestamp")
                timestamp = frame.pts * frame.time_base
                if first_pts is None: first_pts = timestamp
                timestamp -= first_pts
                tensor = torch.from_numpy(frame.to_ndarray(format="rgb24")).to("cuda")
                tensor = tensor.permute(2, 0, 1).float().div_(255).contiguous()
                frames_in += 1
                if sr and args.order == "vsr-rife": tensor = sr(tensor)
                yield timestamp, tensor, frame.duration * frame.time_base if frame.duration else Fraction(1, 1) / fps

        def mux_packet(packet):
            duration = durations.pop(packet.pts * packet.time_base, None)
            if duration is not None: packet.duration = max(1, round(duration / packet.time_base))
            output.mux(packet)

        def emit(timestamp, tensor, duration=None):
            nonlocal frames_out, last_progress
            if sr and args.order == "rife-vsr": tensor = sr(tensor)
            array = tensor.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace=matrix,
                                   src_color_range="JPEG", dst_color_range="MPEG")
            frame.pts = round(timestamp * 90000)
            frame.time_base = Fraction(1, 90000)
            duration = duration or Fraction(1, 1) / fps
            frame.duration = max(1, round(duration * 90000))
            durations[Fraction(frame.pts, 90000)] = duration
            for packet in encoded.encode(frame): mux_packet(packet)
            frames_out += 1
            if time.monotonic() - last_progress >= 2:
                print(json.dumps({"progress_frames": frames_out, "position_seconds": round(float(timestamp), 3)}), flush=True)
                last_progress = time.monotonic()

        iterator = iter(decoded())
        if not rife:
            for timestamp, tensor, duration in iterator: emit(timestamp, tensor, duration)
        else:
            try: t0, a, _ = next(iterator)
            except StopIteration: raise RuntimeError("No decoded frames")
            n = 0
            for t1, b, _ in iterator:
                if t1 <= t0: raise RuntimeError("Non-increasing source presentation timestamps")
                cut = scene_cut(a, b, args.scene_threshold)
                cuts += int(cut)
                while Fraction(n, 1) / fps < t1:
                    t = Fraction(n, 1) / fps
                    ratio = float((t - t0) / (t1 - t0))
                    if ratio <= 1e-7 or cut:
                        tensor = a
                    else:
                        tensor = rife(a, b, ratio)
                        calls += 1
                    emit(t, tensor)
                    n += 1
                t0, a = t1, b
            # Hold final source frame for its declared presentation interval.
            while Fraction(n, 1) / fps < Fraction(args.duration):
                emit(Fraction(n, 1) / fps, a)
                n += 1
        for packet in encoded.encode(None): mux_packet(packet)
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(json.dumps({"done": True, "frames_in": frames_in, "frames_out": frames_out,
                      "rife_inferences": calls, "scene_cuts": cuts,
                      "seconds": round(elapsed, 3), "processed_fps": round(frames_out / elapsed, 3),
                      "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
                      "order": args.order, "encoder": "h264_nvenc"}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input"); p.add_argument("output")
    p.add_argument("--width", type=int, required=True); p.add_argument("--height", type=int, required=True)
    p.add_argument("--fps", required=True); p.add_argument("--duration", required=True)
    p.add_argument("--video-index", type=int, default=0)
    p.add_argument("--vsr", action="store_true"); p.add_argument("--rife", action="store_true")
    p.add_argument("--order", choices=["rife-vsr", "vsr-rife"], default="rife-vsr")
    p.add_argument("--scene-threshold", type=float, default=0.15)
    p.add_argument("--rife-weights", default=os.environ.get("VIDEO_ENHANCER_RIFE_WEIGHTS") or str(
        Path(__file__).resolve().parents[1] / "vendor/practical-rife/train_log/flownet.pkl"))
    args = p.parse_args()
    try: process(args)
    except Exception as e:
        print(f"Inference failed: {type(e).__name__}: {e}. No substitute engine was used.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__": sys.exit(main())
