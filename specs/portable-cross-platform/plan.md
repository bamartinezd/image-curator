# Plan: Cross-platform local image curation

## Design principles

- Preserve the local modular-monolith architecture: Typer CLI, existing
  pipeline stages, configuration module, and SQLite persistence.
- Keep processing local and preserve the source-folder read-only contract.
- Make only portability and directly required dependency/configuration
  changes; do not replace models or redesign the database.
- Treat the requirements in `spec.md` as the acceptance source of truth.

## Architecture and data

No new runtime layer or service is introduced. Existing CLI commands continue
to call the same pipeline and database code.

- **Configuration:** `config.toml` is discovered in the current working
  directory by default. Relative path values resolve from the config file's
  parent directory. Reject Windows drive/UNC paths on non-Windows systems with
  an actionable error.
- **Portable defaults:** add `config.example.toml`; keep user-specific
  `config.toml` and the local photo directory out of version control. Setup
  instructions must copy the example only when no local config exists.
- **Persistence:** preserve the SQLite schema and resume semantics. No
  migration is planned.
- **Source/output boundary:** verify source bytes remain unchanged with
  non-overlapping source/output paths. Source/output overlap validation stays
  out of scope, as recorded in `spec.md`.
- **Model assets:** add a small core helper for the static face-detector
  artifact. Pin the official MediaPipe-linked
  `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range` artifact at
  revision `6bc74b6a14695b84caafcfb763b14ee633f02f60`, file
  `blaze_face_full_range.tflite`, SHA-256
  `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b`.
  Download over HTTPS and verify the digest using the existing
  `core.hashing.sha256` helper, then atomically place the verified file in the
  user's model cache. Use
  `%LOCALAPPDATA%/image-curator/models` on Windows and
  `$XDG_CACHE_HOME/image-curator/models` on Linux, falling back to
  `~/.cache/image-curator/models`. Do not put model files in the repository,
  source-photo directory, or generated output folders. No photo data is sent
  to the model host.

## Runtime and dependency strategy

- Support CPython 3.14 (`>=3.14,<3.15`) while the current ML stack remains
  incompatible with 3.15.
- Use the standard-library `tomllib` available on the supported Python
  baseline, and remove the obsolete `tomli` fallback plus unused PyExifTool and
  ExifRead dependencies after confirming no project code imports them.
- Keep NumPy within the compatible major range (`>=2.3,<3`).
- Constrain Torch to `>=2.2,<2.13` and torchvision to `>=0.17,<0.28` so the
  existing `setuptools<70` compatibility requirement for CLIP-IQA can remain.
  Newer Torch releases require setuptools 77 or later, which conflicts with
  that requirement. Do not remove the cap by changing models or scoring.
- Use the MediaPipe Tasks API (`mp.tasks.vision.FaceDetector`) because the
  Python 3.14-compatible MediaPipe 0.10.35 wheel no longer exports
  `mp.solutions`. Use the official full-range TFLite detector to preserve the
  current model-selection intent, `0.5` minimum detection confidence, and the
  `(face_count, maximum_face_area_ratio)` contract consumed by ranking.
- Pin the model URL to the revision above and record its SHA-256 in code.
  Download to a temporary file, validate the digest, then atomically move it
  into the platform cache. Reuse a valid cached model without network access;
  reject a corrupt cache and report an actionable error if a first-use
  download or digest check fails. Resolve/validate the model before processing
  rows so setup failures cannot be mistaken for photos with no faces.
- Keep model acquisition on the standard library and reuse the existing
  chunked SHA-256 helper; do not add a runtime dependency for downloading.
- Use CPU as the deterministic CI fallback; CUDA remains an optional runtime
  path requiring separate hardware validation.
- If dependency resolution fails on a target platform, stop and request a
  decision rather than replacing a model or silently changing behavior.

## Cross-platform verification

Add GitHub Actions jobs as a development-time regression check, not as a
runtime dependency or a photo-processing service. The jobs use synthetic test
inputs on GitHub-hosted runners; they must not access or upload a user's photo
library, local config, generated reports, or output folders.

The jobs cover:

1. Core dependency installation, full pytest suite, and `curator --help` on
   Ubuntu 24.04 and a Windows runner.
2. Optional ML dependency installation and CPU smoke tests on both runner
   types, including device fallback and MediaPipe Tasks face detection on a
   synthetic image. The test validates the real pinned model download/cache
   path; unit tests exercise digest rejection and cache reuse without network.

The hosted Windows runner is automation evidence, not proof of Windows 11.
CI runners need not have NVIDIA hardware. On each physical Windows 11 and
Ubuntu 24.04 host, record the GPU preflight according to `AGENTS.md`. If an
NVIDIA GPU is detected, verify PyTorch CUDA availability and a real model
inference before claiming CUDA support for that platform. A host without
NVIDIA hardware is validated as CPU-only. The Linux `nvidia-smi` output already
provided is from Ubuntu 26 and is supplemental; it is not evidence for Ubuntu
24.04 or for PyTorch inference.

## Documentation

Document the supported Python baseline, Windows and Linux environment setup,
portable config workflow, first-use face-model download/cache behavior, and CPU
fallback in the README. Include `nvidia-smi` and PyTorch CUDA availability
commands; explain that driver-reported CUDA capability alone does not prove
model inference works. Keep the cross-platform TODO open until the platform
acceptance checks are complete. Mark the config-relative-path TODO complete
once its focused tests pass.

The other README TODOs are backlog items, not requirements of this feature.
When one is selected, create its own `specs/<feature-name>/` SDD artifacts.

## Implementation sequence

`tasks.md` breaks this design into small, independently verifiable changes.
Before implementation commits begin, update and manually commit it to include
the dependency audit and the per-host GPU preflight. The task sequence must
cover:

1. Dependency/platform compatibility constraints.
2. Config discovery, path resolution, and portable example configuration.
3. Focused config and source-read-only tests.
4. MediaPipe Tasks migration and verified face-model cache.
5. Core and ML smoke CI jobs, including actual model-backed face detection.
6. Setup documentation and final acceptance review.

Implementation changes already exist in the uncommitted worktree from before
the SDD artifacts. They are not approved implementation work merely because
they exist. After the updated `tasks.md` is committed, map each file change to
a task, run that task's checks, and ask the user to commit completed work
manually.

## Known limitations and risks

- Local core validation used Python 3.14 on Linux; the full ML stack and model
  runtime were not installed in the local validation environment.
- GitHub Actions core jobs passed on Ubuntu 24.04 and `windows-latest` for
  commit `a3016ab`. Both ML jobs installed MediaPipe 0.10.35, Torch, and the
  optional stack, and passed the import/CPU-fallback check. Their face-detection
  smoke test failed because 0.10.35 does not expose the legacy
  `mp.solutions` API. The Tasks migration, pinned model download, and model
  inference remain unimplemented and unverified.
- The hosted Windows result is not an actual Windows 11 runtime check.
- The current host's `nvidia-smi` reports an RTX A1000 Laptop GPU with 4 GiB
  VRAM, driver 595.99.02, and CUDA driver capability 13.2. PyTorch CUDA and
  model inference have not been verified; the host runs Ubuntu 26, not 24.04.
- ML dependencies are large; use CI for ML CPU validation unless a local
  runtime installation is explicitly requested. The model-backed CI smoke will
  require a one-time network download of the pinned detector artifact.
