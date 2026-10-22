# RTX 4060 Laptop benchmarks - 2026-10-15

Historical measurements on Windows 11 Home 10.0.26200, RTX 4060 Laptop 8 GB, driver 576.52, PyTorch 2.7.1+cu128, NVIDIA VFX 0.2.0.0, FP32 RIFE 4.25, VSR HIGH and H.264 NVENC p5/CQ18. These are single-run results, not controlled performance guarantees. Input media, generated samples and identifying paths are excluded from Git.

| Clip / pipeline | Frames out | Worker time / FPS | End-to-end time / FPS | Sampled total GPU peak |
|---|---:|---:|---:|---:|
| 480x832@25 to 1080x1872@25, VSR only, 11.88 s | 297 | 16.267 s / 18.258 | 25.974 s / 11.435 | 839 MiB |
| Three-second 25 FPS excerpt, VSR only | 75 | 7.540 s / 9.947 | 15.609 s / 4.805 | 738 MiB |
| Three-second 16 FPS derivative, RIFE then VSR, output 1080x1872@30 | 90 | 14.193 s / 6.341 | 19.900 s / 4.523 | 1218 MiB |
| Same derivative, VSR then RIFE | 90 | 32.052 s / 2.808 | 38.047 s / 2.366 | 2784 MiB |
| Synthetic 1080p@16, RIFE only, 0.5 s | 15 | 5.352 s / 2.803 | 10.770 s / 1.393 | Not sampled |

Worker time includes model load, inference, pixel conversion/transfer and video encoding. End-to-end includes process startup, FFprobe, audio/metadata remuxing, timing checks and complete decode validation. Startup overhead dominates short clips; longer clips amortize it.

Memory is total-device usage sampled with nvidia-smi approximately every 250 ms plus query overhead, including other processes. It is approximate. First samples for the order comparison were 230 and 316 MiB. PyTorch allocator peaks were 377.6 and 1747.9 MiB; these exclude independent NVIDIA VFX allocations. VSR-only PyTorch peak was 76.6 MiB.

Default selected: **RIFE then VSR**, 1.91x faster end to end and 56% lower sampled total GPU peak on this comparison. Both orders use uncompressed intermediate tensors and one final lossy encoding.

## Quality observations and limits

Sampled frames showed no obvious gross geometry or color changes. Static review cannot establish absence of flicker or subtle interpolation artifacts in playback. Thumbnail RGB difference between the order outputs averaged 0.001586 on a 0-1 scale. Adjacent-frame differences averaged 0.002670 and 0.002529; temporal second differences were 0.003397 and 0.002975. These statistics are not optical-flow-compensated and can favor blur. They do not establish a visual-quality winner.

Interpolation used a 16 FPS derivative of 25 FPS footage. This demonstrates operation, not native-low-FPS quality. Broader motion and scene-cut examples are needed.

## Original verification

All 21 tests passed in 52.680 seconds on 2026-10-15: 15 fast tests and six actual GPU tests. Coverage includes both engines together, independent engines, landscape/portrait dimensions, audio/no audio, metadata packet copy, AV1 retention, 60 FPS retention, scene cuts, VFR timing/interpolation, nonstandard aspect ratio, default output collisions, real overwrite followed by no-op, missing worker, injected OOM, validation failure and interruption safety.

These historical timings precede repository packaging. Current validation results should be obtained by running the tests in README.md. The GPU test suite generates synthetic footage; no sample media is required or distributed.

## Repository packaging validation - 2026-10-22

After making setup/launchers portable and packaging the MIT inference modules, all 21 tests passed again in 49.676 seconds, including the six real GPU tests. A Python wheel built successfully and included the RIFE source/license while excluding media, weights and runtime binaries. A fresh-machine installation has not yet been tested.
