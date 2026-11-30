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
- Keep MediaPipe below version 1 to retain the existing
  `solutions.face_detection` API.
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
   types, including device fallback and the existing MediaPipe API.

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
portable config workflow, and CPU fallback in the README. Include `nvidia-smi`
and PyTorch CUDA availability commands; explain that driver-reported CUDA
capability alone does not prove model inference works. Keep the
cross-platform TODO open until the platform acceptance checks are complete.
Mark the config-relative-path TODO complete once its focused tests pass.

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
4. Core and ML smoke CI jobs.
5. Setup documentation and final acceptance review.

Implementation changes already exist in the uncommitted worktree from before
the SDD artifacts. They are not approved implementation work merely because
they exist. After the updated `tasks.md` is committed, map each file change to
a task, run that task's checks, and ask the user to commit completed work
manually.

## Known limitations and risks

- Local core validation so far used Python 3.14 on Linux. Dependency resolution
  was checked with a dry run; the full ML stack and model runtime were not
  installed locally.
- Windows CI and an actual Windows 11 runtime have not yet been verified.
- The current host's `nvidia-smi` reports an RTX A1000 Laptop GPU with 4 GiB
  VRAM, driver 595.99.02, and CUDA driver capability 13.2. PyTorch CUDA and
  model inference have not been verified; the host runs Ubuntu 26, not 24.04.
- ML dependencies are large; rely on CI for the ML CPU smoke unless a local
  runtime installation is explicitly requested.
