# Specification: Cross-platform local image curation

## Goal

Run the existing image-curation CLI and pipeline locally on Windows 11 and
Ubuntu 24.04, using the same processing behavior and project data contract on
both systems. The application must not depend on a cloud service or on the
developer's machine.

## Users and operating context

- A user supplies a local folder of photos and runs the CLI on their own
  computer.
- Processing, model inference, SQLite state, reports, and selected-photo
  copies remain local.
- An NVIDIA GPU with a compatible driver is recommended. CPU execution remains
  supported when CUDA is unavailable.
- CUDA validation is per physical host: Windows 11 and Ubuntu 24.04 are
  checked separately. A host without NVIDIA hardware remains supported in
  CPU-only mode; CI runners need not have a GPU.
- Python 3.14 is the supported baseline for the current ML dependency set.
  Python 3.15 is out of scope until the existing Torch and CLIP-IQA dependency
  constraints can be resolved without replacing models or changing behavior.

## Inputs

1. A local TOML configuration file. If no explicit config path is supplied,
   load `config.toml` from the current working directory.
2. The configured source-photo directory, containing supported image formats.
3. Optional local hardware capabilities: CUDA-capable NVIDIA GPU or CPU.

Relative paths in the configuration are resolved from the directory containing
that configuration file. Native absolute paths are accepted. A Windows drive
or UNC path supplied on a non-Windows system must fail with an actionable
configuration error rather than being interpreted as a path on that system.

## Outputs

- SQLite processing state at the configured database path.
- Reports and generated thumbnails at the configured reports path.
- Selected-photo copies at the configured output path.
- CLI status, progress, and errors through the existing CLI interface.

For this feature's read-only acceptance test, source and output paths must be
separate. Detecting or rejecting overlapping source/output paths is a separate
configuration-validation concern and is not included here.

## Behavioral requirements

1. The existing CLI commands and pipeline stages continue to operate locally
   on both target operating systems.
2. With source and output paths configured separately, the pipeline must not
   modify, move, or delete source files.
3. The existing NIMA, MUSIQ, CLIP-IQA, and face-detection behavior is
   preserved. This feature does not replace models or alter scoring rules.
4. CUDA is used when requested and available; automatic device selection falls
   back to CPU when CUDA is unavailable.
5. Local config files are not overwritten by setup instructions. A portable
   `config.example.toml` is provided for users to copy and customize.
6. Existing SQLite schema and resume behavior are preserved.
7. The README documents the optional GPU preflight (`nvidia-smi` and a
   PyTorch CUDA availability check), explains CPU fallback, and clarifies that
   `nvidia-smi` alone does not prove model inference works on CUDA.

## Edge cases and errors

- Missing default or explicitly supplied config: fail with a clear
  `FileNotFoundError` naming the expected path.
- Empty or invalid configured paths: fail with a clear validation error.
- Windows absolute paths on Linux: fail with a clear message explaining that a
  native or config-relative path is required.
- No CUDA device: CPU fallback remains available; this is not an error.
- `nvidia-smi` is missing or reports no NVIDIA GPU: record the host as
  CPU-only; do not claim CUDA validation for that host.
- A local `config.toml` already exists: setup instructions must preserve it.

## Acceptance criteria

1. On Python 3.14, the core package installs and `python -m pytest -q` passes
   on Ubuntu 24.04 and Windows 11.
2. `curator --help` exits successfully on both operating systems.
3. Tests verify default config discovery from the current working directory
   and relative-path resolution from the config file's directory.
4. On non-Windows systems, a Windows drive path is rejected with a clear
   `ValueError`; on Windows, native absolute paths remain usable.
5. A source-file checksum is unchanged after an indexing/processing smoke test
   configured with a separate output directory.
6. With ML dependencies installed, CPU smoke tests import the existing ML
   stack, exercise the current MediaPipe face-detection API, and verify
   automatic CPU fallback when CUDA is unavailable.
7. CI runs core tests and ML CPU smoke tests on Ubuntu and a Windows runner.
   A hosted Windows runner does not by itself satisfy the Windows 11
   acceptance criterion; a Windows 11 runtime check must be recorded
   separately.
8. The README provides the GPU preflight commands and explains that a reported
   CUDA driver capability is not proof that the installed PyTorch build can
   execute CUDA inference.
9. For each physical OS on which CUDA support is claimed, record the GPU
   preflight and verify PyTorch CUDA availability plus a real model inference,
   following `AGENTS.md` and the README. If no GPU is present, record CPU-only
   validation instead. Passing `nvidia-smi` alone or CPU tests is not evidence
   of CUDA inference.

## Out of scope

- Desktop, Android, web, or server interfaces.
- Cloud processing, remote model hosting, or user accounts.
- Replacing ML models or changing model scores and ranking behavior.
- Database schema redesign, new pipeline stages, and new image categories.
- Source/output overlap validation.
- The other TODOs currently listed in `README.md`. Each remains backlog and
  must receive its own feature-scoped SDD artifacts when selected.
