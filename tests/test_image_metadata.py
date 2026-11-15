import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageCms, PngImagePlugin

from enhancer.cli import main
from enhancer.image_metadata import CLEANERS, PNG_SIGNATURE, jpeg_segment, png_chunk, riff_chunks
from enhancer.media import MediaError


XMP = b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:tiff="http://ns.adobe.com/tiff/1.0/"><rdf:Description tiff:Orientation="6">private XMP</rdf:Description></rdf:RDF>'


def fixture(fmt, **options):
    image = Image.new("RGB" if fmt == "JPEG" else "RGBA", (12, 8), (200, 20, 30))
    image.putpixel((2, 1), (0, 30, 240) if fmt == "JPEG" else (0, 30, 240, 60))
    stream = io.BytesIO()
    image.save(stream, format=fmt, **options)
    return stream.getvalue()


def frames(data):
    with Image.open(io.BytesIO(data)) as image:
        result = []
        for index in range(getattr(image, "n_frames", 1)):
            image.seek(index)
            image.load()
            result.append((image.tobytes(), image.info.get("duration")))
        return image.size, image.info.get("loop"), result


class ImageMetadata(unittest.TestCase):
    def test_progressive_jpeg_copies_codestream_and_removes_private_tags(self):
        raw = fixture("JPEG", progressive=True)
        exif = Image.Exif()
        exif[0x0112] = 6
        exif[0x010F] = "Private camera"
        exif[0x8825] = {1: "N", 2: (1, 2, 3)}
        exif[0x8769] = {0xA001: 0xFFFF, 0xA005: {1: "R03"}}
        dirty = raw[:2] + jpeg_segment(0xE1, exif.tobytes()) + jpeg_segment(0xED, b"private IPTC")
        dirty += jpeg_segment(0xFE, b"private comment") + raw[2:]
        # A comment can also occur after a scan.
        dirty = dirty[:-2] + jpeg_segment(0xFE, b"private last comment") + dirty[-2:]
        clean = CLEANERS["JPEG"](dirty)
        with Image.open(io.BytesIO(clean)) as image:
            metadata = image.getexif()
            self.assertEqual(set(metadata), {0x0112, 0x8769})
            self.assertEqual(metadata[0x0112], 6)
            self.assertEqual(metadata.get_ifd(0x8769)[0xA001], 0xFFFF)
            self.assertEqual(metadata.get_ifd(0xA005)[1], "R03")
        # Removing the one generated APP1 marker restores the original bytes.
        start = clean.index(b"\xff\xe1")
        end = start + 2 + int.from_bytes(clean[start + 2:start + 4], "big")
        self.assertEqual(clean[:start] + clean[end:], raw)
        self.assertEqual(CLEANERS["JPEG"](clean), clean)

    def test_png_exif_from_xmp_and_preserved_png_fields(self):
        text = PngImagePlugin.PngInfo()
        text.add_itxt("XML:com.adobe.xmp", XMP.decode(), zip=True)
        text.add_text("comment", "private PNG comment")
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        dirty = fixture("PNG", pnginfo=text, icc_profile=profile, dpi=(100, 100))
        clean = CLEANERS["PNG"](dirty)
        offset = len(PNG_SIGNATURE) + 25
        size = int.from_bytes(clean[offset:offset + 4], "big")
        self.assertEqual(clean[offset + 4:offset + 8], b"eXIf")
        self.assertEqual(clean[:offset] + clean[offset + 12 + size:], fixture("PNG", icc_profile=profile, dpi=(100, 100)))
        with Image.open(io.BytesIO(clean)) as image:
            self.assertEqual(image.info["icc_profile"], profile)
            self.assertEqual(image.getexif()[0x0112], 6)
        self.assertEqual(frames(dirty), frames(clean))
        self.assertEqual(CLEANERS["PNG"](clean), clean)

    def test_jpeg_jfif_thumbnail_removed_and_icc_preserved(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        raw = fixture("JPEG", icc_profile=profile)
        offset = 2
        end = offset + 2 + int.from_bytes(raw[offset + 2:offset + 4], "big")
        jfif = raw[offset + 4:end]
        dirty = raw[:offset] + jpeg_segment(0xE0, jfif[:12] + b"\1\1rgb") + raw[end:]
        self.assertEqual(CLEANERS["JPEG"](dirty), raw)

    def test_animation_and_transparency(self):
        for fmt in ("PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                options = dict(save_all=True, append_images=[Image.new("RGBA", (12, 8), (0, 100, 50, 95))],
                               duration=[31, 52], loop=2)
                if fmt == "PNG":
                    text = PngImagePlugin.PngInfo()
                    text.add_text("author", "private author")
                    dirty = fixture(fmt, pnginfo=text, **options)
                else:
                    options["lossless"] = True
                    dirty = fixture(fmt, xmp=XMP, **options)
                clean = CLEANERS[fmt](dirty)
                self.assertEqual(frames(dirty), frames(clean))
                self.assertEqual(len(frames(clean)[2]), 2)
                self.assertNotIn(b"private", clean)
                self.assertEqual(CLEANERS[fmt](clean), clean)
                if fmt == "WEBP":
                    rendered_chunks = {b"ANIM", b"ANMF"}
                    self.assertEqual([raw for kind, _, raw in riff_chunks(dirty, 12) if kind in rendered_chunks],
                                     [raw for kind, _, raw in riff_chunks(clean, 12) if kind in rendered_chunks])
                    with Image.open(io.BytesIO(clean)) as image:
                        self.assertEqual(image.getexif()[0x0112], 6)
                else:
                    self.assertEqual(clean, fixture(fmt, **options))


class ImageCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "mixed images"
        self.base.mkdir()
        self.raw = fixture("PNG")
        self.path = self.base / "dirty.PNG"
        self.set_dirty(b"original")
        self.output = self.base / "output_images" / self.path.name

    def set_dirty(self, text):
        self.path.write_bytes(self.raw[:-12] + png_chunk(b"tEXt", b"Comment\0" + text) + self.raw[-12:])

    def run_cli(self, path=None, *args, expect=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            actual = main(["image-metadata", str(path or self.base), *args])
        self.assertEqual(actual, expect, stdout.getvalue() + stderr.getvalue())
        return stdout.getvalue(), stderr.getvalue()

    def test_copy_skip_conflict_and_dry_run(self):
        self.assertIn("would write", self.run_cli(None, "--dry-run")[0])
        self.assertFalse(self.output.parent.exists())
        original = self.path.read_bytes()
        self.run_cli(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.output.read_bytes(), self.raw)
        stamp = self.output.stat().st_mtime_ns
        self.assertIn("up to date", self.run_cli()[0])
        self.set_dirty(b"changed only metadata")
        self.assertIn("up to date", self.run_cli()[0])
        self.assertEqual(self.output.stat().st_mtime_ns, stamp)
        self.output.write_bytes(b"other file")
        for args in [(), ("--dry-run",)]:
            self.assertIn("Output conflict", self.run_cli(None, *args, expect=1)[1])
        self.assertEqual(self.output.read_bytes(), b"other file")

    def test_overwrite_validation_failure_and_idempotence(self):
        original = self.path.read_bytes()
        with patch("enhancer.image_cli.validate_cleaned", side_effect=MediaError("injected")):
            self.run_cli(self.path, "--overwrite", expect=1)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.base.iterdir()), [self.path])
        self.run_cli(self.path, "--overwrite")
        stamp = self.path.stat().st_mtime_ns
        with patch("enhancer.image_cli.os.replace", side_effect=AssertionError("second replacement")):
            self.assertIn("clean", self.run_cli(self.path, "--overwrite")[0])
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual(self.path.stat().st_mtime_ns, stamp)
        self.assertFalse(self.output.parent.exists())

    def test_recursive_discovery_errors_and_output_parent(self):
        for name in ("nested", "output_images", ".image-metadata-temp"):
            folder = self.base / name
            folder.mkdir()
            (folder / self.path.name).write_bytes(self.path.read_bytes())
        (self.base / "bad.jpg").write_bytes(fixture("JPEG") + b"secondary media")
        (self.base / "wrong.webp").write_bytes(self.raw)
        (self.base / "notes.txt").write_text("ignore")
        parent = self.root / "another location"
        output, errors = self.run_cli(None, "--recursive", "--output-parent", str(parent), expect=1)
        self.assertIn("2 processed", output)
        self.assertIn("2 failed", output)
        self.assertIn("appended payload", errors)
        self.assertIn("Expected a WebP", errors)
        self.assertTrue((parent / "output_images" / "nested" / self.path.name).exists())
        self.assertFalse((parent / "output_images" / "output_images").exists())

    def test_concurrent_source_edit_is_preserved(self):
        def edit_source(*args):
            self.set_dirty(b"concurrent source edit")

        with patch("enhancer.image_cli.validate_cleaned", side_effect=edit_source):
            _, errors = self.run_cli(self.path, "--overwrite", expect=1)
        self.assertIn("Source changed", errors)
        self.assertIn(b"concurrent source edit", self.path.read_bytes())
        self.assertEqual(list(self.base.iterdir()), [self.path])
