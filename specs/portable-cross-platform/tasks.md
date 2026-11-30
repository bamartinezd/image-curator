# Tasks: Cross-platform local image curation

## Status

Draft for user review. Approve and manually commit this file before treating
any implementation task below as authorized. The user makes each
implementation commit manually.

## Worktree note

Implementation changes were made before these SDD artifacts and are currently
uncommitted on the feature branch. The file lists below identify where they
appear; their presence does not mean a task is complete. After approval and
commit of this file, review each task's diff and checks, stage only that task's
files, and commit one completed task at a time.

## Task order

### T1 — Constraining the Python and ML dependency matrix

**Requirements:** Spec 1, 6; Plan runtime strategy.

**Files currently changed:** `pyproject.toml`.

**Work**

- Set the supported Python range to 3.14.
- Bound Torch and torchvision to versions compatible with the existing
  `setuptools<70` CLIP-IQA constraint.
- Keep the existing model stack and MediaPipe API constraints.
- Set Ruff's Python target to match.

**Acceptance**

- Project metadata accepts Python 3.14 and rejects unsupported Python 3.15.
- `python -m pip install --dry-run -e ".[dev,ml]"` resolves on Python 3.14
  Linux without changing models.
- Report the resolved versions; do not describe dry-run resolution as a
  runtime test.

**Current evidence:** A Python 3.14 Linux dry run resolved Torch 2.12.1,
torchvision 0.27.1, and setuptools 69.5.1. This task remains unreviewed and
uncommitted.

### T2 — Making configuration paths portable

**Requirements:** Spec 1, 3, 4, 5; Plan configuration design.

**Files currently changed:** `src/image_curator/core/config.py`,
`.gitignore`; new `config.example.toml`.

**Work**

- Discover the default config from the current working directory.
- Resolve relative configured paths from the config file's directory.
- Reject Windows drive/UNC paths on non-Windows systems with an actionable
  error.
- Provide portable relative-path defaults and ignore local config/photo data.

**Acceptance**

- A copied example config loads when invoked outside the repository.
- Relative paths resolve from the config file directory.
- Windows paths fail clearly on non-Windows systems; native absolute paths
  remain usable on Windows.
- Setup never overwrites an existing local config.

### T3 — Adding configuration and core regression tests

**Requirements:** Spec 3, 4; Plan cross-platform verification.

**Files currently changed:** `tests/test_config_paths.py`,
`tests/test_smoke.py`, `tests/test_filter_logic.py`.

**Work**

- Test current-directory config discovery and config-relative paths.
- Test clear rejection of Windows paths on non-Windows and native path
  acceptance on Windows.
- Keep the portable example config covered by a smoke test.
- Correct the undersized-portrait test fixture so its aspect ratio matches a
  configured bucket and exercises the intended minimum-size behavior.

**Acceptance**

- Focused config tests pass on Linux and Windows.
- The full core suite passes on Python 3.14.
- No local user config or photo data is required by the tests.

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

### T5 — Automating cross-platform core and ML smoke checks

**Requirements:** Spec 1, 2, 6, 7; Plan cross-platform verification.

**Files currently new:** `.github/workflows/tests.yml`,
`tests/test_ml_smoke.py`.

**Work**

- Run core installation, pytest, and `curator --help` on Ubuntu 24.04 and a
  Windows runner.
- Install optional ML dependencies in separate jobs and verify imports, CPU
  fallback, and the existing MediaPipe API.
- Use synthetic test inputs only; CI must not access personal photo folders or
  local configuration.

**Acceptance**

- Workflow YAML is valid and both OS jobs complete successfully.
- Hosted Windows results are recorded as Windows-runner evidence, not as a
  Windows 11 runtime test.

### T6 — Documenting setup and support boundaries

**Requirements:** Spec 1, 5, 7, 8; Plan documentation.

**Files currently changed:** `README.md`.

**Work**

- Document Python 3.14 setup for Windows and Linux.
- Explain the portable config-copy procedure, CPU fallback, and NVIDIA driver
  expectations.
- Keep the overall cross-platform TODO open until platform acceptance checks
  are complete; mark config-relative path handling complete once its tests
  pass.

**Acceptance**

- Instructions do not overwrite an existing `config.toml`.
- Python, OS, and hardware claims match verified evidence.

### T7 — Running the Windows 11 acceptance check

**Requirements:** Spec 1, 2, 3, 4, 7.

**Files:** No planned code changes; record the result in the task/PR review.

**Work**

- On a real Windows 11 environment with Python 3.14, install the core
  dependencies, run the core tests and CLI smoke check, and verify native
  config paths.

**Acceptance**

- Record OS build, Python version, commands, and results.
- If unavailable, leave this acceptance criterion and the cross-platform TODO
  explicitly open; do not infer it from hosted Windows CI.

### T8 — Verifying optional CUDA inference

**Requirements:** Spec 8; Plan runtime strategy.

**Files:** No planned code changes unless the test exposes a defect.

**Work**

- On the current Linux host, install the compatible ML stack and verify
  `torch.cuda.is_available()` plus one existing-model inference using a
  synthetic image and a small batch.
- Keep downloaded model weights and all outputs in their configured local
  locations; do not use personal photos.
- Treat this run as supplemental hardware evidence: the host is Ubuntu 26, not
  the Ubuntu 24.04 acceptance environment.

**Acceptance**

- Record OS, GPU, driver, Python, Torch/CUDA versions, peak VRAM if available,
  and result.
- Keep CPU support independent of this check. Do not claim GPU validation
  without a successful hardware run.

**Available hardware evidence:** `nvidia-smi` reports an NVIDIA RTX A1000
Laptop GPU with 4 GiB VRAM, driver 595.99.02, and CUDA driver capability 13.2.
PyTorch CUDA availability and model inference remain unverified.

## Dependencies

- T1 and T2 are independent.
- T3 depends on T2.
- T4 depends on T2.
- T5 depends on T1, T3, and T4.
- T6 depends on T1, T2, and T5 so documentation reflects the final support
  matrix and workflow.
- T7 depends on T1, T2, T3, and T4.
- T8 depends on T1.

## Existing validation snapshot

Before these tasks were approved, the Linux Python 3.14 worktree had 115
passing tests, one skipped MediaPipe smoke test, passing Ruff checks on
affected Python files, a successful CLI help smoke test, and a successful
dependency dry run. These results are preliminary evidence only; they do not
complete T5, T7, or T8.
