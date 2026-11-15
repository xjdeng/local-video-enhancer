# Local Video Enhancer

A Windows command-line tool for local batch video enhancement with **NVIDIA RTX Video Super Resolution HIGH**, **RIFE 4.25 frame interpolation**, and **FFmpeg metadata cleanup**.

The operations are independent: inspect each input, apply only the necessary changes, and skip files that already comply. Processing runs locally. Final AI video encoding uses H.264 NVENC; there is no substitute AI engine or conventional-resize fallback.

## Requirements

- Windows 11, an NVIDIA RTX GPU and a compatible driver. Tested on an RTX 4060 Laptop with 8 GB VRAM and driver 576.52.
- Python **3.12** for the tested GPU environment.
- FFmpeg and FFprobe on PATH, including H.264 NVENC and MP4 support. Tests also require libx264 and libaom-av1. FFmpeg 6.0 was used for original validation.
- A trusted **Practical-RIFE 4.25 `flownet.pkl` checkpoint**, supplied separately. GPU runtimes and model weights are not bundled.

The small RIFE inference source modules are included with their upstream MIT notice. Obtain matching weights through the [upstream model instructions](https://github.com/hzwer/Practical-RIFE#installation). Setup does not silently substitute another model version.

## Install

Clone this repository, open PowerShell in its directory, and run:

```powershell
.\setup.ps1 -BasePython python -RifeWeights "C:\models\rife-v4.25\flownet.pkl"
```

`-BasePython` can be an absolute path to a Python 3.12 executable. Setup creates this project's `.venv`, installs pinned GPU/media packages, copies your checkpoint into the ignored `vendor` directory, installs the CLI, and runs the fast tests. It does not change the base interpreter's packages or install a driver/CUDA toolkit. Downloads use several GB. Matching weights load strictly on first RIFE inference, where incompatible checkpoints produce a clear error.

Tested stack: PyTorch 2.7.1+cu128, NVIDIA VFX 0.2.0.0, PyAV 19.0.1, NumPy 2.5.4 and Pillow 12.3.0. `requirements-tested.txt` records the original environment; setup.ps1 selects the necessary package indexes. A clean installation on another GPU/driver remains to be validated.

## Run

```powershell
# Inspect only; no processing or output folder creation.
.\scripts\enhancer.cmd "C:\clips" --dry-run

# Process a batch, preserving originals.
.\scripts\enhancer.cmd "C:\clips" --output-parent "C:\processed videos"

# Single file, custom targets, or recursive discovery.
.\scripts\enhancer.cmd "C:\clips\video.mp4" --target-short 1080 --target-fps 30
.\scripts\enhancer.cmd "C:\clips" --recursive

# Replace an original only after successful validation.
.\scripts\enhancer.cmd "C:\clips\video.mp4" --overwrite
```

Use `enhancer.cmd` with no arguments or `--help` for all parameters and defaults. Invalid parameters show full help and return exit code 2. Relative paths remain relative to the caller's directory. Python entry points: `.\.venv\Scripts\python.exe -m enhancer` and `.\.venv\Scripts\video-enhance.exe`.

For a global `enhancer` command, add this checkout's `scripts` directory to PATH. If copying the launcher elsewhere, set `ENHANCER_HOME` to this checkout first. The repository launcher contains no machine-specific project path.

| Option | Default / behavior |
|---|---|
| `input` | Input video file or directory; required |
| `--dry-run` | Report decisions without processing |
| `--recursive` | Include subdirectories, excluding previous output folders |
| `--overwrite` | Validate temporary output, then atomically replace the original |
| `--output-parent PATH` | Parent of a new timestamped output folder; default is the input's parent/directory |
| `--target-short N` | 1080 pixels; positive even integer |
| `--target-fps N` | 30; accepts fractions such as `30000/1001` |
| `--order` | `rife-vsr`; alternative `vsr-rife` |
| `--scene-threshold N` | 0.15; normalized threshold in (0, 1] |
| `--worker-python PATH` | Current Python executable |

Environment variables: `VIDEO_ENHANCER_FFMPEG`, `VIDEO_ENHANCER_FFPROBE`, and `VIDEO_ENHANCER_RIFE_WEIGHTS` override executable/checkpoint locations. `ENHANCER_HOME` is used only by the batch launcher. No packages or models download during processing.

## Processing rules

### Image metadata cleanup

```powershell
.\scripts\enhancer.cmd image-metadata "C:\images" --recursive --dry-run
.\scripts\enhancer.cmd image-metadata "C:\images" --recursive
.\scripts\enhancer.cmd image-metadata "C:\images\photo.jpg" --overwrite
```

The command accepts JPEG, PNG (including APNG), and WebP (including animated WebP).
Default mode writes dirty images to `output_images` beside the input file or inside the input directory.
It keeps filenames and relative subdirectories. Use `--output-parent PATH` to place `output_images` elsewhere.
Clean inputs and identical existing copies are skipped. A different file at the destination is reported
as a conflict and preserved. `--overwrite` replaces the original after successful validation.
Dry runs report decisions without writing anything. Use `image-metadata --help` for all options.

This command uses Pillow for validation and runs without FFmpeg, GPU inference, or model weights.
Pillow is included in project setup. For an image-only install, run `python -m pip install ".[image]"`
in a Python 3.10+ environment and invoke `python -m enhancer image-metadata`.

The cleanup keeps encoded image data intact. It removes embedded descriptions, GPS, timestamps,
camera details, thumbnails, comments, IPTC, and XMP. It retains ICC profiles, EXIF orientation and
supported color space, gamma, and interoperability values, plus the format's native color,
transparency, pixel density/aspect, and animation data where present.
Standard XMP-only orientation is carried into EXIF. JPEG multi-picture files and files with
appended payloads, such as motion photos, report an error. Cleanup applies to embedded image
metadata. ICC profiles can carry their own descriptive fields.

### Video enhancement

- **VSR:** upscale when the shorter encoded dimension is below target. Preserve display aspect ratio and orientation; never downscale. NVENC uses even-pixel dimensions, with technical sample-aspect-ratio correction where needed. Examples: 1280x720 to 1920x1080, 720x1280 to 1080x1920, and 640x480 to 1440x1080.
- **RIFE:** interpolate only when average FPS is below 23.5 and below target. Preserve existing 23.976/24, 25, 29.97/30, 60 and higher rates. Evaluate fractional timesteps directly, without a 32 FPS intermediate. Scene cuts hold the preceding frame until the cut.
- **Metadata:** clean tags, chapters and auxiliary streams independently. Metadata-only work copies video and MP4-compatible audio packets without re-encoding.
- **Skip:** when no operation is needed, skip the entire file in both default and overwrite modes.

Both AI stages share GPU tensors without lossy encoded intermediates. Default **RIFE then VSR** was faster and used less memory in the measured comparison; see [BENCHMARKS.md](BENCHMARKS.md).

## Outputs and validation

Default mode preserves originals and creates `output_YYYYMMDD_HHMMSS` only when needed. Numeric suffixes handle same-second folder collisions and duplicate basenames. Each run may create a new folder. Recursive discovery excludes prior `output_*` folders. There is no processing-history database, manifest, input hash or persistent cache.

Overwrite stages temporary files on the same filesystem. Validation checks dimensions, H.264 on AI outputs, interpolated FPS, source/output frame presentation timestamps when interpolation is skipped, display aspect ratio/rotation, duration, audio presence/channels/sample rate, A/V offsets and durations, metadata, and a complete FFmpeg decode. Header timing checks allow at least 100 ms or approximately one frame; CFR duration can round up by less than one output frame. Source size/modification time is checked before replacement to detect concurrent edits.

Only successful validation permits atomic replacement. Errors and Ctrl+C terminate the worker and clean temporary files. A forced kill or power loss can leave an ignored `.enhance-*` directory; incomplete output is never written over the original. A successful overwrite makes subsequent runs no-ops based on current file properties.

## Metadata policy

Retain the primary video and first audio stream. Remove source format/stream tags, chapters, subtitles, attachments and auxiliary streams. Allowed output tags and values:

| Scope | Allowed fields and values |
|---|---|
| Format | `major_brand=isom`, `minor_version=512` |
| Format | `compatible_brands`: `isomiso2avc1mp41`, `isomiso2mp41`, `isomiso2av01mp41`, `isomav01iso2mp41`, `isomiso2vp09mp41` |
| Stream | `language=und`, `handler_name=VideoHandler` or `SoundHandler`, `vendor_id=[0][0][0][0]` |

Other tags, including encoder names, titles, comments, authors, timestamps, devices and locations, trigger cleanup. FFmpeg bitexact muxing suppresses its encoder tag. Codec headers, timing, colors, orientation and aspect ratio are technical playback fields. This does not remove invisible imagery watermarks or forensic fingerprints; stream-copy cleanup does not scrub arbitrary data inside compressed elementary streams.

## Tests and measurements

```powershell
# Fast tests; synthetic fixtures, no GPU inference.
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Include actual GPU inference, scene cuts, VFR and overwrite/no-op checks.
$env:RUN_GPU_TESTS = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:RUN_GPU_TESTS

# Local report; output must not already exist.
.\.venv\Scripts\python.exe scripts\benchmark.py "C:\clips\video.mp4" .\artifacts\measurement.mp4

# Optional visual review of your own comparison clips.
.\.venv\Scripts\python.exe scripts\review_samples.py source.mp4 rife-vsr.mp4 vsr-rife.mp4
```

Benchmark reports and review images stay local and ignored by Git. [BENCHMARKS.md](BENCHMARKS.md) retains numerical measurements without source media or identifying paths.

## Limitations

- AI paths reject HDR and nonzero display-matrix rotation. Use progressive SDR inputs; unusual gamut/interlaced footage is unverified.
- Decoding uses PyAV and final RGB frames return to the CPU for NVENC input. This is not an all-GPU NVDEC/NVENC pipeline. Startup/validation dominates short clips.
- Default mode reads MP4, MOV, MKV, AVI, WebM, M4V and TS, and writes MP4. Overwrite supports MP4/M4V/MOV originals only.
- AAC, MP3, AC3, EAC3 and ALAC is copied; other audio is explicitly converted to AAC at 192 kbps. Only the first audio track is retained.
- Scene-cut detection can miss similar-color cuts or treat flashes as cuts. Occlusions, fine detail and rapid motion can cause interpolation artifacts. The limited benchmark does not establish a universal quality winner.
- Actual memory exhaustion and hard-kill recovery were not induced; injected failures cover ordinary error paths. Native low-FPS footage, long A/V offsets and varied content need broader playback review.

## Repository contents and licensing

Git contains source, tests, setup scripts and neutral benchmark summaries. Sample media, generated outputs, model checkpoints, environments, binary runtimes, logs and archives are ignored. Keep them out of commits even for a private repository.

See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream provenance and terms. No open-source license has been selected for project-authored code. Bundled RIFE modules retain their MIT license. NVIDIA runtimes and separately supplied weights retain their own terms; this repository does not redistribute them.
