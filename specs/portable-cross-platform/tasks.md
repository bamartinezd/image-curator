# Tasks: Cross-platform local image curation

## Worktree note

Implementation began before these SDD artifacts existed. Subsequent changes
follow the task gates, and the user makes all commits manually. A commit alone
does not complete a task; completion requires its acceptance evidence below.
Keep unrelated pending README work out of other task commits.

## Task order

### T1 — Updating Python and package dependency constraints

**Requirements:** Spec 1, 6; Plan runtime strategy.

**Files:** `pyproject.toml` and directly related dependency/import code.

**Work**

- Set the supported Python range to 3.14.
- Use standard-library `tomllib`; remove the obsolete `tomli` fallback.
- Remove PyExifTool and ExifRead after confirming they are unused by project
  code and tests.
- Bound Torch and torchvision to versions compatible with the existing
  `setuptools<70` CLIP-IQA constraint.
- Keep the existing model stack and MediaPipe API constraints.
- Set Ruff's Python target to match.

**Acceptance**

- Project metadata accepts Python 3.14 and rejects unsupported Python 3.15.
- No project code or tests import or invoke PyExifTool/ExifRead; setup docs do
  not require an external ExifTool binary.
- `python -m pip install --dry-run -e ".[dev,ml]"` resolves on Python 3.14
  Linux without changing models.
- Report the resolved versions; do not describe dry-run resolution as a
  runtime test.

**Status:** Complete; user commit `18d6122`.

**Evidence:** A Python 3.14 Linux dry run resolved Torch 2.12.1, torchvision
0.27.1, and setuptools 69.5.1. This is dependency-resolution evidence, not a
runtime inference test.

### T2 — Making configuration paths portable

**Requirements:** Spec 1, 3, 4, 5; Plan configuration design.

**Files:** `src/image_curator/core/config.py`,
`.gitignore`, `tests/test_config_paths.py`, `tests/test_smoke.py`; new
`config.example.toml`.

**Work**

- Discover the default config from the current working directory.
- Resolve relative configured paths from the config file's directory.
- Reject Windows drive/UNC paths on non-Windows systems with an actionable
  error.
- Provide portable relative-path defaults and ignore local config/photo data.
- Add focused tests for default config discovery, config-relative paths,
  Windows drive/UNC rejection on Linux, and native absolute paths on Windows.

**Acceptance**

- A copied example config loads when invoked outside the repository.
- Relative paths resolve from the config file directory.
- Windows paths fail clearly on non-Windows systems; native absolute paths
  remain usable on Windows.
- Focused config tests pass on Python 3.14 where the relevant OS behavior can
  be exercised.

**Status:** Complete; user commit `5664b6d`.

**Evidence:** Linux config tests passed; the Windows-native absolute-path case
was skipped locally and later passed as part of the Windows CI core job.

### T3 — Restoring the core test suite baseline

**Requirements:** Spec 1, 3, 6; Plan cross-platform verification.

**Files:** `tests/test_filter_logic.py`.

**Work**

- Correct the undersized-portrait test fixture so its aspect ratio matches a
  configured bucket and exercises the intended minimum-size behavior.
- Run the complete core suite after T2's configuration tests are included.

**Acceptance**

- The complete core suite passes on Python 3.14; optional ML-only tests may
  skip when the ML extra is not installed.
- No local user config or photo data is required by the tests.

**Status:** Complete; user commit `15cef30`.

**Evidence:** Full core suite passed with 116 tests and 2 expected skips at
completion of T3.

### T4 — Verifying source-folder immutability

**Requirements:** Spec 2, 5; Plan source/output boundary.

**Files:** Add a focused test in the existing test suite.

**Work**

- Use a small synthetic source image and a separate temporary output area.
- Record the source file's bytes or checksum, run the chosen indexing/
  processing smoke path, and verify the source is unchanged.

**Acceptance**

- The test fails if the pipeline modifies, moves, or deletes the source file.
- Database and generated files remain outside the source directory.

**Status:** Complete; user commit `ed0b3c9`.

**Evidence:** The synthetic-image indexing test verified one SQLite row and an
unchanged source SHA-256; the focused test and Ruff passed.

### T5 — Automating cross-platform core and ML smoke checks

**Requirements:** Spec 1, 2, 6, 7; Plan cross-platform verification.

**Files:** `.github/workflows/tests.yml`,
`tests/test_ml_smoke.py`.

**Work**

- Run core installation, pytest, and `curator --help` on an Ubuntu 26.04 runner
  and a Windows runner.
- Install optional ML dependencies in separate jobs and verify imports, CPU
  fallback, and the existing MediaPipe API.
- Use synthetic test inputs only; CI must not access personal photo folders or
  local configuration.

**Acceptance**

- Workflow YAML is valid; core jobs pass on both OS runners and ML smoke jobs
  pass after the MediaPipe Tasks migration in T5a.
- Hosted Windows results are recorded as Windows-runner evidence, not as a
  Windows 11 runtime test.

**Status:** Complete; user commits `a3016ab` and `c4822ed`.

**Evidence:** GitHub Actions run
`46373139682` passed all four Ubuntu 26.04 and `windows-latest` core and ML
jobs after the runner change. The earlier run `46368738387` used Ubuntu 24.04
and is historical only. The hosted Windows result is runner evidence, not a
physical Windows 11 runtime check.

### T5a — Migrating face detection to MediaPipe Tasks

**Requirements:** Spec 3, 6, 8, 10; Plan model assets and runtime strategy.

**Files:** `.github/workflows/tests.yml`,
`src/image_curator/pipeline/stage5_rank.py`; add a small model-asset helper
under `src/image_curator/core/`; add focused helper tests; update
`tests/test_ml_smoke.py`. Change `pyproject.toml` only if dependency metadata
must be narrowed to the verified Tasks API.

**Work**

- Use the pinned full-range TFLite artifact
  `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range`, revision
  `6bc74b6a14695b84caafcfb763b14ee633f02f60`, file
  `blaze_face_full_range.tflite`, URL
  `https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/6bc74b6a14695b84caafcfb763b14ee633f02f60/blaze_face_full_range.tflite`,
  SHA-256
  `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b`.
- Download with the standard library only when the model is absent; validate
  the digest before atomically placing it in the platform-specific user cache.
- Reuse a valid cache offline and fail clearly on download or digest errors.
  Ensure model setup errors are not converted into “no faces” results.
- Use MediaPipe Tasks image mode with the existing 0.5 minimum confidence and
  preserve the face-count and maximum-face-area-ratio contract.
- Install the Linux native runtime libraries `libegl1` and `libgles2` in the
  ML CI job because MediaPipe Tasks loads `libEGL.so.1` and `libGLESv2.so.2`.
- Keep unit tests network-independent by substituting model bytes; keep the
  CI smoke test synthetic and exercise the real model/cache path on both OS
  runners.

**Acceptance**

- A verified full-range model works through MediaPipe Tasks on Python 3.14 on
  the Ubuntu 26.04 runner and the Windows runner; the synthetic blank-image
  smoke reports no faces.
- Unit tests cover digest verification, corrupted cache rejection, valid cache
  reuse without a network request, platform cache paths, and explicit failure
  on download errors.
- A model setup failure aborts face-ranking setup with an actionable error
  instead of marking every photo as face-free.
- The Ubuntu ML smoke job has the native libraries required to load MediaPipe
  Tasks' C bindings.
- No photo bytes leave the machine, and no model artifact is committed to the
  repository or written under the source/output directories.

**Dependencies:** T1, T2, T3, T4, and the CI foundation in T5.

**Status:** Complete; user commits `5683c7b`, `f153baa`, and `c4822ed`.

**Evidence:** GitHub Actions run `46373139682` passed the real MediaPipe Tasks
synthetic-image smoke on Ubuntu 26.04 and `windows-latest` after the runner
change. The Ubuntu job installed `libegl1` and `libgles2` before loading the
native Tasks bindings. The earlier run `46368738387` used Ubuntu 24.04 and is
historical only. Local Python 3.14 validation on Ubuntu 26.04.1 passed 127 tests
with one Windows-only skip; a later core-only run on the same host passed 126
tests with two skips.

### T6 — Documenting setup and support boundaries

**Requirements:** Spec 1, 5, 7, 8; Plan documentation.

**Files:** `README.md` (already modified locally; commit only after T5 and T5a
pass).

**Work**

- Document Python 3.14 setup for Windows and Linux, naming Ubuntu 26.04 as the
  supported Linux target.
- Explain the portable config-copy procedure and CPU fallback.
- Include `nvidia-smi` and PyTorch CUDA availability commands. Explain that
  `nvidia-smi` reports GPU/driver visibility, not proof of PyTorch model
  inference; keep CUDA optional and CPU supported.
- Explain the one-time verified face-model download, local cache, and offline
  reuse after a valid cache exists.
- Keep the overall cross-platform TODO open until platform acceptance checks
  are complete; mark config-relative path handling complete once its tests
  pass.

**Acceptance**

- Instructions do not overwrite an existing `config.toml`.
- Explain that platform-specific absolute paths in an existing config may need
  editing when moving that config between Windows and Linux.
- The GPU preflight instructions are useful on Windows and Linux and do not
  present CUDA as required for CPU-only hosts.
- Python, OS, and hardware claims match verified evidence.

**Status:** Complete; user commit `c89e8fb`.

**Evidence:** README documents Python 3.14 setup, config copying without
overwriting an existing config, cross-OS absolute-path edits, CPU fallback,
GPU preflight limitations, and the verified face-model cache and offline
reuse behavior. CI evidence is recorded under T5 and T5a.

### T7 — Running physical OS acceptance checks

**Requirements:** Spec 1, 2, 3, 4, 9.

**Files:** No planned code changes; record the result in the task/PR review.

**Work**

- On physical Windows 11 and Ubuntu 26.04 hosts with Python 3.14, run
  `nvidia-smi` and record whether a GPU is detected.
- Run the core tests and CLI smoke check on each physical host; verify native
  config paths on Windows 11. Ubuntu 26.04 CI is additional automation
  evidence, not a substitute for the physical host record.
- If a physical host has no GPU or `nvidia-smi` is unavailable, record it as
  CPU-only; this does not block CPU support.

**Acceptance**

- Record OS build, Python version, `nvidia-smi` output or absence, commands,
  and results separately per physical OS.
- Do not infer physical Windows 11 acceptance from hosted Windows CI.

### T8 — Verifying optional CUDA inference

**Requirements:** Spec 6, 9; Plan runtime strategy and per-host preflight.

**Files:** No planned code changes unless the test exposes a defect.

**Work**

- On each physical target host where `nvidia-smi` detects an NVIDIA GPU,
  install the compatible ML stack and verify `torch.cuda.is_available()` plus
  one existing-model inference using a synthetic image and a small batch.
- Keep downloaded model weights and all outputs in their configured local
  locations; do not use personal photos.
- The current Ubuntu 26.04.1 host is an Ubuntu target host; its `nvidia-smi`
  preflight is valid Linux evidence, but CUDA support still requires
  `torch.cuda.is_available()` and a real model inference. It does not replace a
  separate physical Windows 11 check; record each host independently.

**Acceptance**

- Record OS, GPU, driver, Python, Torch/CUDA versions, peak VRAM if available,
  and result.
- Keep CPU support independent of this check. Do not claim GPU validation
  without a successful hardware run.

**Status:** Complete for Ubuntu 26.04.1 and Windows 11.

**Available hardware evidence:** On Ubuntu 26.04.1 with Python 3.14.4,
`nvidia-smi` reports an NVIDIA RTX A1000 Laptop GPU with 4 GiB VRAM, driver
595.99.02, and CUDA driver capability 13.2. Torch 2.12.1+cu130 (CUDA build 13.0,
torchvision 0.27.1+cu130, cuDNN 92000) reported
`torch.cuda.is_available() == True`. A real NIMA inference with pyiqa 0.1.17 on a
synthetic 2×3×224×224 batch returned scores `[4.126, 4.045]` in 0.167 s with
247.7 MiB peak VRAM. Weights are cached under `.opencode-envs/torch-home`
outside the repository; no personal photos were used.

On physical Windows 11 Pro build 26300 with Python 3.14.10, `nvidia-smi`
reports an NVIDIA RTX A1000 Laptop GPU with 4 GiB VRAM and driver 610.60.
Torch 2.12.1+cu130 (CUDA 13.0), torchvision 0.27.1+cu130, and pyiqa 0.1.17
reported `torch.cuda.is_available() == True`. NIMA inference on a synthetic
1×3×224×224 tensor returned score `4.067` with 231.3 MiB peak VRAM. The model
weight is cached outside the repository; no personal photos were used.

## Physical acceptance record

Record T7 and T8 per physical host here. CI runners are automation evidence
only; they do not complete a physical OS check.

### Windows 11

- OS build (`systeminfo`): Windows 11 Pro, build 26300; Dell Precision 5570,
  x64, verified 2026-11-30
- Python (`py -3.14 --version`): 3.14.10; the previous Python 3.12 runtime
  was uninstalled on 2026-11-30
- `nvidia-smi`: NVIDIA RTX A1000 Laptop GPU, 4 GiB VRAM, driver 610.60,
  CUDA UMD 13.3
- Core suite (`python -m pytest -q`) on Python 3.14.10: 126 passed, 2 skipped
  (Windows-inapplicable path cases); `curator --help` and Ruff passed.
- Native absolute-path config test (`python -m pytest -q tests/test_config_paths.py`):
  2 passed, 2 Windows-inapplicable cases skipped, on Python 3.14.10
- CUDA `torch.cuda.is_available()` and real model inference on a synthetic
  tensor: passed on Python 3.14.10 with Torch 2.12.1+cu130; see T8 evidence.

**T7 status:** Complete. Physical Windows 11 core acceptance checks passed on
Python 3.14.10; CUDA inference is tracked separately under T8.

### Ubuntu 26.04.1

- OS build (`lsb_release -a`): Ubuntu 26.04.1 LTS (resolute), verified 2026-11-30
- Python (`python3 --version`): 3.14.4
- `nvidia-smi`: NVIDIA RTX A1000 Laptop GPU, 4 GiB VRAM, driver 595.99.02,
  CUDA 13.2
- Core suite (`python -m pytest -q`) and `curator --help`: 126 passed, 2 skipped;
  CLI help OK, 2026-11-30
- Windows-native path test: not applicable on this Linux host
- CUDA: verified 2026-11-30. Torch 2.12.1+cu130 reported
  `cuda.is_available() == True`; a real NIMA inference on a synthetic
  2×3×224×224 batch succeeded (247.7 MiB peak VRAM). This completes Ubuntu T8
  evidence; Windows 11 evidence is recorded above.

Preflight on each host with an NVIDIA GPU:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

T7 and T8 are complete for the recorded target hosts. Physical host evidence
is separate from CI evidence; CUDA is claimed only for hosts with a successful
hardware inference recorded above.

## Dependencies

- T2 depends on T1.
- T3 depends on T2.
- T4 depends on T2.
- T5 depends on T1, T2, T3, and T4.
- T5a depends on T1, T2, T3, T4, and T5.
- T6 depends on T1, T2, T5, and T5a so documentation reflects the verified
  support matrix and model-cache behavior.
- T7 depends on T1, T2, T3, and T4.
- T8 depends on T1 and T7.

## Existing validation snapshot

The Linux Python 3.14 core suite passed with 117 tests and 2 expected skips
after T4; the skips were the Windows-native-path test and the optional ML
smoke in the local environment without the ML extra. The focused T4 test,
targeted Ruff checks, and `curator --help` passed. These local results do not
complete T5, T5a, T7, or T8.
