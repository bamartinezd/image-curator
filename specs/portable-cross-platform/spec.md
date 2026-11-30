# Specification: Cross-platform local image curation

## Goal

Run the existing image-curation CLI and pipeline locally on Windows 11 and
Ubuntu 26.04, using the same processing behavior and project data contract on
both systems. Photo processing must not depend on a cloud service or on the
developer's machine. The sole network exception is a one-time retrieval of the
pinned face-detector model when it is not already cached; no photo data is sent
to that host.

## Users and operating context

- A user supplies a local folder of photos and runs the CLI on their own
  computer.
- Processing, model inference, SQLite state, reports, and selected-photo
  copies remain local.
- An NVIDIA GPU with a compatible driver is recommended. CPU execution remains
  supported when CUDA is unavailable.
- CUDA validation is per physical host: Windows 11 and Ubuntu 26.04 are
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
4. The official MediaPipe full-range face-detector model
   `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range`, revision
   `6bc74b6a14695b84caafcfb763b14ee633f02f60`. On first use, the application
   downloads `blaze_face_full_range.tflite` over HTTPS, verifies SHA-256
   `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b`, and
   stores it in the user's local model cache. A valid cached copy is reused
   without a network request.

Relative paths in the configuration are resolved from the directory containing
that configuration file. Native absolute paths are accepted. A Windows drive
or UNC path supplied on a non-Windows system must fail with an actionable
configuration error rather than being interpreted as a path on that system.

## Outputs

- SQLite processing state at the configured database path.
- Reports and generated thumbnails at the configured reports path.
- Selected-photo copies at the configured output path.
- The verified face-detector model in the user's local model cache, outside
  the repository and photo source directory.
- CLI status, progress, and errors through the existing CLI interface.

For this feature's read-only acceptance test, source and output paths must be
separate. Detecting or rejecting overlapping source/output paths is a separate
configuration-validation concern and is not included here.

## Behavioral requirements

1. The existing CLI commands and pipeline stages continue to operate locally
   on both target operating systems.
2. With source and output paths configured separately, the pipeline must not
   modify, move, or delete source files.
3. The existing NIMA, MUSIQ, and CLIP-IQA models and scoring rules are
   preserved. Face detection migrates from the removed MediaPipe Solutions API
   to MediaPipe Tasks on Python 3.14, using the official full-range detector
   and preserving the existing confidence threshold, face count, and maximum
   face-area outputs used by ranking.
4. CUDA is used when requested and available; automatic device selection falls
   back to CPU when CUDA is unavailable.
5. Local config files are not overwritten by setup instructions. A portable
   `config.example.toml` is provided for users to copy and customize.
6. Existing SQLite schema and resume behavior are preserved.
7. The README documents the optional GPU preflight (`nvidia-smi` and a
   PyTorch CUDA availability check), explains CPU fallback, and clarifies that
   `nvidia-smi` alone does not prove model inference works on CUDA.
8. Face-model acquisition is local and reproducible: use the versioned URL
   `https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/6bc74b6a14695b84caafcfb763b14ee633f02f60/blaze_face_full_range.tflite`
   and pinned SHA-256
   `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b`.
   Validate the file before use and cache it in the platform's user cache
   directory. A cache miss requires network access and reports an actionable
   error if download or verification fails; subsequent runs can use the valid
   cache offline. Source photos are never sent to the model host.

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
- The face-model cache is absent and the model host is unreachable: report a
  clear error explaining that the first face-detection run needs network
  access; do not silently mark photos as having no faces.
- The cached face model has an invalid SHA-256 digest: reject it and report a
  clear error rather than running inference with an unverified asset.
- The face model is already cached and valid: face detection must work without
  network access.

## Acceptance criteria

1. On Python 3.14, the core package installs and `python -m pytest -q` passes
   on Ubuntu 26.04 and Windows 11.
2. `curator --help` exits successfully on both operating systems.
3. Tests verify default config discovery from the current working directory
   and relative-path resolution from the config file's directory.
4. On non-Windows systems, a Windows drive path is rejected with a clear
   `ValueError`; on Windows, native absolute paths remain usable.
5. A source-file checksum is unchanged after an indexing/processing smoke test
   configured with a separate output directory.
6. With ML dependencies installed, CPU smoke tests import the ML stack,
   exercise MediaPipe Tasks face detection on a synthetic image using the
   verified full-range model, and verify automatic CPU fallback when CUDA is
   unavailable.
7. CI runs core tests and ML CPU smoke tests on an Ubuntu 26.04 runner and a
   Windows runner.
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
10. Tests verify the face-model SHA-256 check, cache reuse, and actionable
    failure when the model cannot be downloaded or does not match the pinned
    digest.

## Out of scope

- Desktop, Android, web, or server interfaces.
- Cloud processing, remote inference, or user accounts. Retrieval of the
  pinned static face-detector model is permitted as specified above.
- Replacing NIMA, MUSIQ, or CLIP-IQA models, or changing scoring and ranking
  rules. The face-detector API migration and its equivalent full-range model
  are in scope because Python 3.14 MediaPipe no longer exposes the legacy
  Solutions API.
- Database schema redesign, new pipeline stages, and new image categories.
- Source/output overlap validation.
- The other TODOs currently listed in `README.md`. Each remains backlog and
  must receive its own feature-scoped SDD artifacts when selected.
