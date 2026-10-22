"""Opt-in real-engine tests: set RUN_GPU_TESTS=1. Original samples are never used."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from enhancer.cli import main
from enhancer.media import MediaError, ffmpeg, inspect, plan, run
from enhancer.pipeline import process


@unittest.skipUnless(os.environ.get("RUN_GPU_TESTS") == "1", "set RUN_GPU_TESTS=1 for actual inference")
class LiveGPU(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def make(self,name,size,rate,audio=False,extra=None):
        dest=self.root/name
        cmd=[ffmpeg(),"-v","error","-y","-f","lavfi","-i",f"testsrc2=size={size}:rate={rate}:duration=0.5"]
        if audio: cmd += ["-f","lavfi","-i","sine=duration=0.5","-c:a","aac"]
        cmd += ["-c:v","libx264","-preset","ultrafast"] + (extra or []) + [str(dest)]
        run(cmd); return dest

    def test_480p_16fps_both_and_overwrite_noop(self):
        file=self.make("both.mp4","640x480",16,True)
        m=inspect(file); process(m,plan(m),file,overwrite=True)
        after=inspect(file)
        self.assertEqual((after.width,after.height,float(after.fps)),(1440,1080,30))
        self.assertFalse(plan(after).needed)
        stat=file.stat()
        with patch("enhancer.cli.process",side_effect=AssertionError("second AI transformation")):
            with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(main([str(file),"--overwrite"]),0)
        self.assertEqual(stat.st_mtime_ns,file.stat().st_mtime_ns)

    def test_portrait_720p_30fps_vsr_only_no_audio(self):
        file=self.make("portrait.mp4","720x1280",30)
        m=inspect(file); out=self.root/"output.mp4"; process(m,plan(m),out)
        after=inspect(out); self.assertEqual((after.width,after.height,float(after.fps)),(1080,1920,30))
        self.assertIsNone(after.audio)

    def test_1080p_16fps_rife_only(self):
        file=self.make("rife.mp4","1920x1080",16)
        m=inspect(file); p=plan(m); self.assertFalse(p.upscale); self.assertTrue(p.interpolate)
        out=self.root/"output.mp4"; process(m,p,out)
        after=inspect(out); self.assertEqual((after.width,after.height,float(after.fps)),(1920,1080,30))

    def test_vfr_vsr_preserves_frame_schedule(self):
        file=self.make("vfr.mp4","640x480",30,extra=["-vf","select='not(mod(n,3)) + not(mod(n,5))'","-fps_mode","vfr"])
        m=inspect(file); p=plan(m); p.interpolate=False; p.fps=m.fps
        process(m,p,self.root/"output.mp4")  # validation compares every PTS

    def test_vfr_interpolation_and_nonstandard_aspect(self):
        file=self.make("vfr-both.mp4","854x480",30,True,extra=["-vf","select='not(mod(n,3)) + not(mod(n,5))'","-fps_mode","vfr"])
        m=inspect(file); p=plan(m)
        self.assertTrue(p.interpolate)
        process(m,p,self.root/"output.mp4")

    def test_scene_cut_no_synthesized_blend(self):
        file=self.root/"cut.mp4"
        run([ffmpeg(),"-v","error","-y","-f","lavfi","-i","color=c=red:size=1920x1080:rate=16:duration=0.25",
             "-f","lavfi","-i","color=c=blue:size=1920x1080:rate=16:duration=0.25",
             "-filter_complex","[0:v][1:v]concat=n=2:v=1:a=0","-c:v","libx264",str(file)])
        out=self.root/"output.mp4"; m=inspect(file); process(m,plan(m),out)
        import av
        with av.open(str(out)) as container:
            for frame in container.decode(video=0):
                means=frame.to_ndarray(format="rgb24").mean(axis=(0,1))
                self.assertTrue(means[0]>220 or means[2]>220, f"Blended cut frame: {means}")


if __name__ == "__main__": unittest.main()
