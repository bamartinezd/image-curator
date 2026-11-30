# image-curator

Local photo-curation pipeline. Takes a folder of thousands of personal photos and surfaces top candidates for:

- **Instagram-ready vertical photos** (4:5, 9:16, 1:1)
- **4K horizontal wallpapers** (16:9, ≥ 3840×2160)

It combines hard filters (resolution, aspect ratio, format), exact/perceptual deduplication and ML aesthetic scoring (NIMA, MUSIQ, CLIP-IQA). Everything runs locally — no cloud APIs or keys.

## Safety contract

The source folder is read-only: the pipeline never deletes, moves or modifies files there. Indexing opens files only for reading; output uses `copy2` exclusively. The database, reports and selected copies go to separate folders configured in `config.toml`.

## Repo structure

```
image-curator/
├── config.example.toml
├── pyproject.toml
├── src/image_curator/{core,pipeline,cli.py}
├── tests/
├── data/                  # SQLite DB (gitignored)
└── reports/               # HTML report + thumbnails (gitignored)
```

## Setup

Prerequisites:

- Python 3.14 (the current ML dependency set is not yet compatible with Python
  3.15 while preserving the CLIP-IQA model)
- Ubuntu 26.04 LTS on Linux, or Windows 11.
- An NVIDIA GPU is optional; inference falls back to CPU when CUDA is unavailable.

Install Python 3.14 first, then create a virtual environment. Python 3.15
support is deferred until the ML dependency constraints are compatible.

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[ml]"
```

Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[ml]"
```

CUDA is optional. The `auto` device setting uses CUDA when available and
otherwise falls back to CPU. CUDA requires an NVIDIA GPU, a compatible driver,
and a PyTorch build with CUDA support; the CUDA toolkit usually does not need
to be installed separately. On Windows PowerShell or Linux, check GPU/driver
visibility and whether the installed PyTorch runtime can access CUDA:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

`nvidia-smi` reports GPU and driver visibility, not whether PyTorch can use
CUDA. Likewise, `torch.cuda.is_available()` is a runtime preflight, not proof
that a model can perform inference; verify an actual model run before claiming
CUDA support. A CPU-only machine remains supported.

## Usage

If you do not already have a local config, copy `config.example.toml` to
`config.toml`, then set the paths for your photo library. Keep `config.toml`
local; it is ignored by Git. Relative paths resolve from the directory
containing that file.

If you move an existing config between Windows and Linux, edit any
platform-specific absolute paths for the new host; relative paths remain
portable when the directory layout is preserved.

Linux:

```bash
[ -f config.toml ] || cp config.example.toml config.toml
```

Windows PowerShell:

```powershell
if (-not (Test-Path config.toml)) { Copy-Item config.example.toml config.toml }
```

For example:

```toml
[paths]
source = "photos"
output = "output"
database = "data/curator.db"
reports = "reports"
```

### Face-detector model

The first `curator rank` run that needs face detection downloads the pinned
MediaPipe full-range model over HTTPS, verifies its SHA-256, and stores it in
the user cache:

- Windows: `%LOCALAPPDATA%\image-curator\models`
- Linux: `$XDG_CACHE_HOME/image-curator/models`, or `~/.cache/image-curator/models`
  when `XDG_CACHE_HOME` is unset.

The first download requires network access. A valid cached model is reused on
later runs, including offline runs; a corrupt model is rejected. The model
stays outside the repository, photo source, and output folders. Photo files
are processed locally and are never sent to the model host.

Run the full pipeline (index → filter → dedup → score → rank → output; resume-safe via SQLite):

```bash
curator run-all --top 50
```

Or run stages individually:

```bash
curator index
curator filter
curator dedup
curator score --device cuda   # the slow one
curator rank
curator output --top 50
```

## TODO

Features still to bring over from `deep-bulk-image-filtering/` and `project-images-by-bolt/`:

- [ ] Bulk export of **all** qualifying files into categorized folders. `stage6`
      currently copies only the top N per bucket; add an `--all` mode with
      `orientation/ratio/yyyyMM` and `Resolución/Relación/Orientación` layouts.
- [ ] Video processing: `.avi/.mov/.mp4` via MediaInfo, min 1920×1080, folder by
      month/orientation/aspect (`VideoProcessor.cs`).
- [ ] Lightweight quality heuristics from `QualityAnalyzer.cs`: Laplacian
      sharpness, exposure, contrast, composition. Wire up the unused
      `score_sharpness` column and `nima_technical` weight, or remove them.
- [ ] Desktop UI for local processing with folder pickers, preview, progress,
      Start/Stop and cancellation.
- [ ] Extra aspect-ratio buckets: 3:4, 4:3 and 3:2. Current buckets are 4:5,
      9:16, 1:1, 16:9 and 21:9.
- [ ] EXIF-date (`yyyyMM`) and named resolution (HD / Full HD / 2K / 4K) folder
      organization.
- [ ] Graceful Ctrl+C cancellation and a textual run log.

### Reliability and data correctness

- [ ] Track face-detection completion separately from face results so photos
      with no faces are not needlessly reprocessed on every `curator rank`.
- [ ] Reconcile the SQLite index with the source folder and handle files that
      have been deleted or moved since the last indexing run.
- [ ] Invalidate downstream stage results when an upstream stage changes its
      inputs or decisions.
- [ ] Make perceptual duplicate records point directly to the surviving
      representative instead of forming duplicate chains.
- [x] Resolve relative paths in a supplied config file relative to that file's
      directory.
- [ ] Validate configuration ranges and required values at load time, including
      ranking limits, batch size, dedup thresholds, bucket definitions and
      source/output path overlap.
- [ ] Remove stale thumbnails when selections change, and avoid exposing CLI
      commands that are still stubs.

### Local application architecture and distribution

- [ ] Separate pipeline use cases from CLI presentation so CLI and desktop
      interfaces can invoke the same local engine.
- [ ] Report progress, errors and cancellation through an interface-independent
      mechanism rather than printing directly from pipeline stages.
- [ ] Complete Windows/Linux platform acceptance: run the documented checks on
      physical Windows 11 and Ubuntu 26.04 hosts, and verify CUDA inference on
      hosts where CUDA support is claimed. Setup docs, portable config, and
      Ubuntu 26.04/Windows-runner CI are in place; hosted Windows CI is not
      evidence of a physical Windows 11 run.
- [ ] Document model-weight downloads and storage, and assess packaging and
      installation of the optional ML dependencies for end users.

Already covered: aspect-ratio/resolution filtering in `stage2_filter.py`,
SHA-256 + pHash dedup, EXIF extraction and HEIC/HEIF/DNG indexing.

## License

MIT.
