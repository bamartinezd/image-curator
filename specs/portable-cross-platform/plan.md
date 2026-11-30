# Plan: Cross-platform local image curation

## Status

Draft for user review. Approve and manually commit this plan before creating
`tasks.md` in this feature directory.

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
Record a separate Windows 11 run for the spec's OS acceptance criterion.
Likewise, record CUDA inference only after running on supported NVIDIA
hardware.

## Documentation

Document the supported Python baseline, Windows and Linux environment setup,
portable config workflow, CPU fallback, and CUDA driver expectations in the
README. Keep the cross-platform TODO open until the platform acceptance checks
are complete. Mark the config-relative-path TODO complete once its focused
tests pass.

The other README TODOs are backlog items, not requirements of this feature.
When one is selected, create its own `specs/<feature-name>/` SDD artifacts.

## Implementation sequence

The subsequent `tasks.md` will break this design into small, independently
verifiable changes. It must include:

1. Dependency/platform compatibility constraints.
2. Config discovery, path resolution, and portable example configuration.
3. Focused config and source-read-only tests.
4. Core and ML smoke CI jobs.
5. Setup documentation and final acceptance review.

Before tasks are approved, reconcile this sequence with the existing
uncommitted worktree changes. Those changes were made before the SDD artifacts
and are not considered approved implementation work merely because they exist.
After `tasks.md` is committed, map each file change to a task, run that task's
checks, and ask the user to commit completed work manually.

## Known limitations and risks

- Local validation so far used Python 3.14 on Linux. Dependency resolution was
  checked with a dry run; the full ML stack and model runtime were not installed
  locally.
- Windows CI and an actual Windows 11 runtime have not yet been verified.
- CUDA inference has not been verified on hardware as part of this work.
- ML dependencies are large; rely on CI for the ML CPU smoke unless a local
  runtime installation is explicitly requested.
