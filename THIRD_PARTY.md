# Third-party components and provenance

This repository distributes project source plus two small Practical-RIFE inference modules with their MIT notice. It does not distribute model weights, NVIDIA binaries, CUDA runtimes, media or Python environments.

| Component | Version / provenance | Terms / packaging |
|---|---|---|
| NVIDIA VFX SDK | nvidia-vfx 0.2.0.0, installed from NVIDIA's index | Proprietary NVIDIA runtime and model terms shipped in the wheel. Installed separately; not included in Git. |
| PyTorch | 2.7.1+cu128 | BSD-style; CUDA/cuDNN components have separate terms. Installed separately. |
| Practical-RIFE inference | RIFE 4.25 model-bundle architecture, validated against its matching checkpoint | MIT. Source is in enhancer/_rife; upstream notice is enhancer/_rife/LICENSE. |
| RIFE checkpoint | Matching 4.25 flownet.pkl, supplied by the installer | Not included. Obtain a trusted matching checkpoint and comply with its applicable terms. |
| PyAV | 19.0.1 | BSD; bundled FFmpeg components have separate terms. Installed separately. |
| NumPy / Pillow | 2.5.4 / 12.3.0 | BSD / HPND. Installed separately. |
| FFmpeg / FFprobe | Original validation used 6.0 | License depends on build options; the tested build enabled GPL/version3. Executables are not included. |

## RIFE source

The bundled files originated from a locally validated Practical-RIFE 4.25 model bundle: train_log/IFNet_HDv3.py and model/warplayer.py. The corresponding upstream checkout baseline was commit 17d8c7a1005b37f4c97bfee04e316aaec7fdc536; model-bundle files are not asserted to be tracked at that commit. Changes are a package-relative warp import, whitespace cleanup and preservation of the upstream MIT notice. No model architecture or weights were changed. Training-only teacher/time checkpoint keys are excluded, while every inference key loads strictly.

Upstream project: https://github.com/hzwer/Practical-RIFE

## Investigated wrappers

- fast-rtxvsr, MIT, commit d2c916c63ac447b97c123e62275b88d39e58b7da: https://github.com/glarsson/fast-rtxvsr
- vs-rife, MIT, commit 3488617283db7c428a83ba4a19382285da698b6a: https://github.com/HolyWu/vs-rife

These wrappers were inspected but are not runtime dependencies and their repositories are not bundled. The pipeline directly calls NVIDIA VideoSuperRes and the packaged RIFE inference modules, controlling timestamps, NVENC encoding, audio and metadata itself.

No open-source license has been selected for project-authored code. Bundled third-party notices apply to their respective files; they do not change the terms of the independently installed NVIDIA runtime or separately supplied weights.
