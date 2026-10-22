import contextlib
import io
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from enhancer.cli import main
from enhancer.media import Media, MediaError, inspect, metadata_reasons, plan, run, ffmpeg
from enhancer.pipeline import discover, output_directory, process


def media(width=1920, height=1080, fps="30/1", tags=None, audio=False):
    v = {"index": 0, "codec_type": "video", "width": width, "height": height,
         "avg_frame_rate": fps, "duration": "1", "tags": {}}
    a = {"index": 1, "codec_type": "audio", "tags": {}} if audio else None
    d = {"format": {"duration": "1", "tags": tags or {}}, "streams": [v] + ([a] if a else []), "chapters": []}
    return Media(Path("fake.mp4"), d, v, a)


class Decisions(unittest.TestCase):
    def test_independent_operations_matrix(self):
        for w, h, fps, up, interp in [(640,480,"16",True,True), (1280,720,"30",True,False),
                                     (1920,1080,"16",False,True), (1920,1080,"30",False,False),
                                     (3840,2160,"60",False,False), (720,1280,"25",True,False)]:
            for dirty in [False, True]:
                with self.subTest(w=w, h=h, fps=fps, dirty=dirty):
                    p = plan(media(w,h,fps, {"comment":"source"} if dirty else {}))
                    self.assertEqual((p.upscale,p.interpolate,p.cleanup), (up,interp,dirty))

    def test_threshold_and_no_fps_reduction(self):
        for fps in ["24000/1001","24","25","30000/1001","30","60","120"]:
            self.assertFalse(plan(media(fps=fps)).interpolate)
        self.assertTrue(plan(media(fps="23")).interpolate)
        self.assertFalse(plan(media(fps="16"),target_fps=Fraction(12)).interpolate)

    def test_dimensions(self):
        for source, expected in [((1280,720),(1920,1080)),((720,1280),(1080,1920)),
                                 ((640,480),(1440,1080)),((480,832),(1080,1872))]:
            p=plan(media(*source)); self.assertEqual((p.width,p.height),expected)

    def test_unknown_source_tags_are_removed(self):
        m=media(tags={"encoder":"Lavf60.3.100","creation_time":"2026-01-01","title":"private"})
        m.video["tags"]={"handler_name":"Source Camera","vendor_id":"ACME"}
        self.assertEqual(len(metadata_reasons(m)),5)

    def test_auxiliary_and_chapters(self):
        m=media(); m.data["streams"].append({"index":2,"codec_type":"subtitle"}); m.data["chapters"]=[{}]
        self.assertEqual(metadata_reasons(m),["auxiliary stream:2","chapters"])

    def test_directory_discovery_excludes_previous_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/"a.mp4").touch()
            for name in ["output_20261015_090000",".enhance-temp","nested"]:
                (root/name).mkdir(); (root/name/"b.mp4").touch()
            self.assertEqual(len(discover(root,True)),2)

    def test_timestamp_collision_safe(self):
        with tempfile.TemporaryDirectory() as td:
            a=output_directory(Path(td)); b=output_directory(Path(td)); self.assertNotEqual(a,b)


class FFmpegIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.source=self.root/"dirty.mp4"
        run([ffmpeg(),"-v","error","-y","-f","lavfi","-i","color=size=1920x1080:rate=30:duration=0.4",
             "-f","lavfi","-i","sine=frequency=440:duration=0.4","-c:v","libx264","-preset","ultrafast",
             "-c:a","aac","-metadata","title=Private title","-metadata","comment=Original source",
             "-metadata","creation_time=2020-01-01T00:00:00Z",str(self.source)])
    def tearDown(self): self.tmp.cleanup()

    def test_metadata_remux_preserves_packets_and_second_overwrite_noop(self):
        before=inspect(self.source); p=plan(before)
        self.assertEqual((p.upscale,p.interpolate,p.cleanup),(False,False,True))
        packets=lambda: run(["ffprobe","-v","error","-select_streams","v:0","-show_packets",
                             "-show_entries","packet=pts_time,duration_time,size","-of","csv=p=0",str(self.source)])
        old_packets=packets()
        process(before,p,self.source,overwrite=True)
        after=inspect(self.source)
        self.assertFalse(plan(after).needed)
        self.assertEqual(old_packets,packets())
        stat=self.source.stat()
        with patch("enhancer.pipeline.os.replace",side_effect=AssertionError("second replacement")):
            with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(main([str(self.source),"--overwrite"]),0)
        self.assertEqual(stat.st_mtime_ns,self.source.stat().st_mtime_ns)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_validation_failure_preserves_original_and_cleans_temp(self):
        old=self.source.read_bytes()
        with patch("enhancer.pipeline.validate",side_effect=MediaError("invalid")):
            with self.assertRaises(MediaError): process(inspect(self.source),plan(inspect(self.source)),self.source,overwrite=True)
        self.assertEqual(self.source.read_bytes(),old)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_interruption_preserves_original(self):
        old=self.source.read_bytes()
        with patch("enhancer.pipeline.mux",side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): process(inspect(self.source),plan(inspect(self.source)),self.source,overwrite=True)
        self.assertEqual(self.source.read_bytes(),old)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_missing_worker_preserves_original(self):
        old=self.source.read_bytes(); p=plan(inspect(self.source)); p.upscale=True
        with self.assertRaises(OSError): process(inspect(self.source),p,self.source,overwrite=True,worker_python=self.root/"missing.exe")
        self.assertEqual(self.source.read_bytes(),old)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_out_of_memory_preserves_original(self):
        old=self.source.read_bytes(); p=plan(inspect(self.source)); p.upscale=True
        with patch("enhancer.pipeline.inference",side_effect=MediaError("CUDA out of memory")):
            with self.assertRaises(MediaError): process(inspect(self.source),p,self.source,overwrite=True)
        self.assertEqual(self.source.read_bytes(),old)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_60fps_metadata_cleanup_keeps_60fps_then_skips(self):
        dest=self.root/"60.mp4"
        run([ffmpeg(),"-v","error","-y","-f","lavfi","-i","color=size=1920x1080:rate=60:duration=0.25",
             "-c:v","libx264","-preset","ultrafast",str(dest)])
        m=inspect(dest); p=plan(m)
        self.assertFalse(p.upscale); self.assertFalse(p.interpolate)
        process(m,p,dest,overwrite=True)
        self.assertEqual(inspect(dest).fps,Fraction(60))
        self.assertFalse(plan(inspect(dest)).needed)

    def test_av1_metadata_only_keeps_codec_and_is_idempotent(self):
        dest=self.root/"av1.mp4"
        run([ffmpeg(),"-v","error","-y","-f","lavfi","-i","color=size=64x64:rate=30:duration=0.1",
             "-c:v","libaom-av1","-cpu-used","8","-threads","1",str(dest)])
        m=inspect(dest); p=plan(m,target_short=64)
        process(m,p,dest,overwrite=True)
        after=inspect(dest)
        self.assertEqual(after.video["codec_name"],"av1")
        self.assertFalse(plan(after,target_short=64).needed)

    def test_default_repeated_runs_and_dry_run(self):
        old=self.source.stat()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.source),"--dry-run"]),0)
            self.assertEqual(len(list(self.root.iterdir())),1)
            self.assertEqual(main([str(self.source)]),0)
            self.assertEqual(main([str(self.source)]),0)
        self.assertEqual(len(list(self.root.glob("output_*"))),2)
        self.assertEqual(old.st_mtime_ns,self.source.stat().st_mtime_ns)


if __name__ == "__main__": unittest.main()
