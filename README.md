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
├── config.toml
├── pyproject.toml
├── src/image_curator/{core,pipeline,cli.py}
├── tests/
├── data/                  # SQLite DB (gitignored)
└── reports/               # HTML report + thumbnails (gitignored)
```

## Setup

Prerequisites:

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended; CPU fallback works but is ~5× slower)
- ExifTool on PATH ([download](https://exiftool.org/)); on Windows rename `exiftool(-k).exe` to `exiftool.exe` and add its folder to PATH

```bash
pip install uv
uv venv
.venv\Scripts\activate          # Windows
uv pip install -e .             # core dependencies
uv pip install -e ".[ml]"       # torch + pyiqa + mediapipe
```

Verify CUDA (optional):

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Usage

Edit `config.toml` to point at your source folder:

```toml
[paths]
source = "/path/to/photos"
output = "/path/to/curated"
database = "data/curator.db"
```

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
- [ ] Resolve relative paths in a supplied config file relative to that file's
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
- [ ] Define supported operating systems, GPU/driver requirements, CPU fallback
      behavior and minimum memory/VRAM for local inference.
- [ ] Document model-weight downloads and storage, and assess packaging and
      installation of the optional ML dependencies for end users.

Already covered: aspect-ratio/resolution filtering in `stage2_filter.py`,
SHA-256 + pHash dedup, EXIF extraction and HEIC/HEIF/DNG indexing.

## License

MIT.
