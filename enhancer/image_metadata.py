from __future__ import annotations

import struct
import warnings
import zlib
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

from .media import MediaError


FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXIF_PREFIX = b"Exif\0\0"
XMP_PREFIX = b"http://ns.adobe.com/xap/1.0/\0"
TIFF_ORIENTATION = "{http://ns.adobe.com/tiff/1.0/}Orientation"
WEBP_EXIF = 0x08
WEBP_XMP = 0x04


def require(condition, message):
    if not condition:
        raise MediaError(message)


class RenderingMetadata:
    def __init__(self):
        self.exif = None
        self.xmp_orientation = None

    def read_exif(self, payload):
        require(self.exif is None, "Multiple EXIF blocks")
        tiff = payload.removeprefix(EXIF_PREFIX)
        require(tiff[:4] in (b"II*\0", b"MM\0*") and len(tiff) >= 8, "Invalid EXIF header")
        self.exif = Image.Exif()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.exif.load(tiff)
            if 0xA005 in self.exif.get_ifd(0x8769):
                self.exif.get_ifd(0xA005)

    def read_xmp(self, payload):
        try:
            root = ElementTree.fromstring(payload.rstrip(b"\0"))
        except ElementTree.ParseError:
            return
        for node in root.iter():
            value = node.get(TIFF_ORIENTATION)
            if node.tag == TIFF_ORIENTATION:
                value = node.text
            if value and value.strip() in "1 2 3 4 5 6 7 8".split():
                orientation = int(value)
                require(self.xmp_orientation in (None, orientation), "Conflicting XMP orientations")
                self.xmp_orientation = orientation

    def clean_exif(self):
        clean = Image.Exif()
        clean.endian = "<"
        source = self.exif if self.exif is not None else Image.Exif()
        orientation = source.get(0x0112, self.xmp_orientation)
        if type(orientation) is int and 2 <= orientation <= 8:
            clean[0x0112] = orientation
        color = {}
        source_color = source.get_ifd(0x8769)
        color_space = source_color.get(0xA001)
        if type(color_space) is int and color_space in (1, 2, 0xFFFF):
            color[0xA001] = color_space
        gamma = source_color.get(0xA500)
        if getattr(gamma, "numerator", 0) > 0 and getattr(gamma, "denominator", 0) > 0:
            color[0xA500] = gamma
        if 0xA005 in source_color:
            index = source.get_ifd(0xA005).get(1)
            if index in ("R98", "R03"):
                color[0xA005] = {1: index}
        if color:
            clean[0x8769] = color
        return clean.tobytes().removeprefix(EXIF_PREFIX) if clean else b""


def jpeg_segment(marker, payload):
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def jpeg_scan_end(data, offset):
    while True:
        start = data.find(b"\xff", offset)
        require(start != -1, "Unterminated JPEG scan")
        offset = start + 1
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        require(offset < len(data), "Truncated JPEG scan")
        marker = data[offset]
        if marker and not 0xD0 <= marker <= 0xD7:
            return start
        offset += 1


def clean_jpeg(data):
    require(data.startswith(b"\xff\xd8"), "Expected a JPEG image")
    metadata = RenderingMetadata()
    parts = [data[:2]]
    exif_position = 1
    offset = 2
    scans = 0
    while True:
        start = offset
        require(offset < len(data) and data[offset] == 0xFF, "Invalid JPEG marker")
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        require(offset < len(data), "Truncated JPEG marker")
        marker = data[offset]
        offset += 1
        if marker == 0xD9:
            require(scans and offset == len(data), "JPEG has no scan or has an appended payload")
            parts.append(data[start:offset])
            break
        require(marker in (0xC0, 0xC1, 0xC2, 0xC4, 0xDA, 0xDB, 0xDD, 0xFE)
                or 0xE0 <= marker <= 0xEF, f"Unsupported JPEG marker 0x{marker:02X}")
        require(offset + 2 <= len(data), "Truncated JPEG segment length")
        size = int.from_bytes(data[offset:offset + 2], "big")
        end = offset + size
        require(size >= 2 and end <= len(data), "Invalid JPEG segment length")
        payload = data[offset + 2:end]
        offset = end

        if marker == 0xE2 and payload.startswith(b"MPF\0"):
            raise MediaError("Multi-picture JPEG is unsupported")
        if marker == 0xE1 and payload.startswith(EXIF_PREFIX):
            metadata.read_exif(payload)
        elif marker == 0xE1 and payload.startswith(XMP_PREFIX):
            metadata.read_xmp(payload[len(XMP_PREFIX):])
        elif marker == 0xE0 and payload.startswith(b"JFIF\0"):
            require(len(payload) >= 14 and len(payload) == 14 + 3 * payload[12] * payload[13],
                    "Invalid JFIF segment")
            if payload[12:] != b"\0\0":
                parts.append(jpeg_segment(marker, payload[:12] + b"\0\0"))
            else:
                parts.append(data[start:end])
            if len(parts) == 2:
                exif_position = 2
        elif marker == 0xE2 and payload.startswith(b"ICC_PROFILE\0"):
            require(len(payload) > 14 and 0 < payload[12] <= payload[13], "Invalid JPEG ICC segment")
            parts.append(data[start:end])
        elif marker == 0xEE and payload.startswith(b"Adobe"):
            require(len(payload) == 12 and payload[-1] <= 2, "Invalid Adobe JPEG color marker")
            parts.append(data[start:end])
        elif marker < 0xE0:
            if marker == 0xDA:
                scans += 1
                offset = jpeg_scan_end(data, end)
            parts.append(data[start:offset])

    exif = metadata.clean_exif()
    if exif:
        parts.insert(exif_position, jpeg_segment(0xE1, EXIF_PREFIX + exif))
    return b"".join(parts)


PNG_CRITICAL = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}
PNG_RENDERING = {
    b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT", b"bKGD", b"pHYs",
    b"cICP", b"mDCV", b"cLLI", b"acTL", b"fcTL", b"fdAT",
}


def png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def png_xmp(kind, payload):
    key, sep, tail = payload.partition(b"\0")
    if not sep or key != b"XML:com.adobe.xmp":
        return b""
    if kind == b"tEXt":
        return tail
    if kind == b"zTXt":
        require(tail[:1] == b"\0", "Invalid PNG text compression")
        compressed = tail[1:]
    else:
        require(len(tail) >= 2 and tail[:2] in (b"\0\0", b"\1\0"), "Invalid PNG international text")
        _, sep, remaining = tail[2:].partition(b"\0")
        require(sep, "Invalid PNG language field")
        _, sep, remaining = remaining.partition(b"\0")
        require(sep, "Invalid PNG translated keyword")
        if tail[0] == 0:
            return remaining
        compressed = remaining
    decoder = zlib.decompressobj()
    text = decoder.decompress(compressed, 1024 * 1024 + 1)
    require(len(text) <= 1024 * 1024 and decoder.eof and not decoder.unused_data,
            "Invalid or oversized compressed PNG XMP")
    return text


def clean_png(data):
    require(data.startswith(PNG_SIGNATURE), "Expected a PNG image")
    metadata = RenderingMetadata()
    parts = [PNG_SIGNATURE]
    offset = len(PNG_SIGNATURE)
    saw_header = saw_image = saw_end = False
    while offset < len(data):
        require(offset + 12 <= len(data), "Truncated PNG chunk")
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + size
        require(size <= 0x7FFFFFFF and end <= len(data), "Invalid PNG chunk length")
        require(kind.isalpha() and kind[2:3].isupper(), "Invalid PNG chunk type")
        payload = data[offset + 8:end - 4]
        require(zlib.crc32(data[offset + 4:end - 4]) == struct.unpack_from(">I", data, end - 4)[0],
                "Invalid PNG chunk checksum")
        if not saw_header or kind == b"IHDR":
            require(not saw_header and kind == b"IHDR" and size == 13, "Invalid PNG header order or size")
            saw_header = True
        if kind == b"IDAT":
            saw_image = True
        if kind in PNG_CRITICAL or kind in PNG_RENDERING:
            parts.append(data[offset:end])
        elif kind == b"eXIf":
            metadata.read_exif(payload)
        elif kind in (b"tEXt", b"zTXt", b"iTXt"):
            xmp = png_xmp(kind, payload)
            if xmp:
                metadata.read_xmp(xmp)
        else:
            require(kind[:1].islower(), "Unknown critical PNG chunk")
        if kind == b"IEND":
            require(not size and end == len(data), "Invalid PNG end or appended payload")
            saw_end = True
        offset = end
    require(saw_image and saw_end, "PNG has no image data or end marker")
    exif = metadata.clean_exif()
    if exif:
        parts.insert(2, png_chunk(b"eXIf", exif))
    return b"".join(parts)


def riff_chunks(data, offset=0):
    while offset < len(data):
        require(offset + 8 <= len(data), "Truncated WebP chunk")
        kind, size = struct.unpack_from("<4sI", data, offset)
        stop = offset + 8 + size
        end = stop + (size & 1)
        require(end <= len(data), "Invalid WebP chunk length")
        require(size % 2 == 0 or data[stop] == 0, "Invalid WebP chunk padding")
        yield kind, data[offset + 8:stop], data[offset:end]
        offset = end


def riff_chunk(kind, payload):
    return struct.pack("<4sI", kind, len(payload)) + payload + (b"\0" if len(payload) & 1 else b"")


def clean_webp_frame(payload):
    require(len(payload) >= 16, "Truncated WebP frame header")
    parts = [payload[:16]]
    images = []
    for kind, _, raw in riff_chunks(payload, 16):
        if kind in (b"ALPH", b"VP8 ", b"VP8L"):
            parts.append(raw)
            images.append(kind)
    require(images in ([b"VP8 "], [b"VP8L"], [b"ALPH", b"VP8 "]), "Invalid WebP frame contents")
    return b"".join(parts)


def clean_webp(data):
    require(len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP", "Expected a WebP image")
    require(struct.unpack_from("<I", data, 4)[0] == len(data) - 8, "Invalid WebP size or appended payload")
    metadata = RenderingMetadata()
    parts = []
    header = None
    image_types = []
    for index, (kind, payload, raw) in enumerate(riff_chunks(data, 12)):
        if kind == b"VP8X":
            require(index == 0 and len(payload) == 10, "Invalid WebP extended header")
            header = payload
        elif kind == b"EXIF":
            metadata.read_exif(payload)
        elif kind == b"XMP ":
            metadata.read_xmp(payload)
        elif kind == b"ANMF":
            parts.append(riff_chunk(kind, clean_webp_frame(payload)))
            image_types.append(kind)
        elif kind in (b"ICCP", b"ANIM", b"ALPH", b"VP8 ", b"VP8L"):
            parts.append(raw)
            image_types.append(kind)

    if b"ANMF" in image_types:
        first_frame = image_types.index(b"ANMF")
        require(header and image_types[:first_frame] in ([b"ANIM"], [b"ICCP", b"ANIM"])
                and all(kind == b"ANMF" for kind in image_types[first_frame:]), "Invalid animated WebP layout")
    else:
        still = image_types[1:] if image_types[:1] == [b"ICCP"] else image_types
        require(still in ([b"VP8 "], [b"VP8L"], [b"ALPH", b"VP8 "]), "Invalid still WebP layout")
        require(header or image_types == [b"VP8 "] or image_types == [b"VP8L"], "Missing WebP extended header")

    exif = metadata.clean_exif()
    if exif:
        require(header, "Missing WebP extended header for rendering metadata")
        parts.append(riff_chunk(b"EXIF", exif))
    if header:
        flags = header[0] & ~(WEBP_EXIF | WEBP_XMP)
        if exif:
            flags |= WEBP_EXIF
        parts.insert(0, riff_chunk(b"VP8X", bytes([flags]) + header[1:]))
    body = b"WEBP" + b"".join(parts)
    return b"RIFF" + struct.pack("<I", len(body)) + body


CLEANERS = {"JPEG": clean_jpeg, "PNG": clean_png, "WEBP": clean_webp}


def validate_image(image_input, expected_format):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(image_input, formats=[expected_format]) as image:
            for frame in range(getattr(image, "n_frames", 1)):
                image.seek(frame)
                image.load()


def image_format(path: Path):
    try:
        return FORMATS[path.suffix.lower()]
    except KeyError as exc:
        raise MediaError("Expected a .jpg, .jpeg, .png, or .webp image") from exc
