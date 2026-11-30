"""Stage 1 — Indexing.

Walks the source folder, opens each image (read-only), extracts:
  - file metadata: size, mtime
  - dimensions: width, height, aspect ratio, orientation
  - format: jpeg / heic / png / ...
  - EXIF: camera, lens, ISO, aperture, shutter, focal length, datetime, GPS
  - hashes: SHA-256, pHash, dHash

Persists everything to the `photos` table in batches.

Idempotent / resume-safe: re-running on an unchanged folder is a no-op.
A file is re-indexed only when its (path, size_bytes, mtime) tuple changes.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from image_curator.core import db as db_mod
from image_curator.core import exif as exif_mod
from image_curator.core import hashing
from image_curator.core import io as io_mod

if TYPE_CHECKING:
    from image_curator.core.config import Config

# Commit to SQLite every BATCH_SIZE rows. 200 keeps memory low and makes
# resume granular without thrashing the disk.
BATCH_SIZE = 200


def run(cfg: "Config", *, force: bool = False) -> None:
    """Index every image under cfg.paths.source.

    With `force=True`, re-extracts every file even if it was already indexed.
    """
    # Heavy imports done lazily so the module is testable without UI/PIL deps.
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    # Register HEIC opener with PIL if pillow-heif is installed. Optional —
    # everything still works for JPEG/PNG/TIFF without it.
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass

    console = Console()

    if not cfg.paths.source.exists():
        raise FileNotFoundError(f"Source folder does not exist: {cfg.paths.source}")

    console.print(f"[bold]Stage 1 — Indexing[/bold] from [cyan]{cfg.paths.source}[/cyan]")

    # Phase A: enumerate files (cheap, no opening).
    console.print("  Enumerating image files...")
    files = list(io_mod.walk_images(cfg.paths.source, cfg.paths.extensions))
    console.print(f"  Found [bold]{len(files)}[/bold] candidate files")

    if not files:
        console.print("[yellow]Nothing to index.[/yellow]")
        return

    # Phase B: load existing index for resume logic.
    conn = db_mod.connect(cfg.paths.database)
    existing = _load_existing_fingerprints(conn) if not force else {}

    # Decide which files actually need work.
    todo: list[Path] = []
    skipped = 0
    for f in files:
        st = f.stat()
        key = str(f)
        prev = existing.get(key)
        if prev and prev == (st.st_size, st.st_mtime):
            skipped += 1
        else:
            todo.append(f)

    console.print(
        f"  [green]{skipped}[/green] already indexed (skipping), "
        f"[yellow]{len(todo)}[/yellow] to process"
    )

    if not todo:
        conn.close()
        return

    # Phase C: process files with progress bar, batched commits.
    batch: list[dict] = []
    indexed_count = 0
    error_count = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("indexing", total=len(todo))

        for path in todo:
            try:
                row = _extract_row(path)
                batch.append(row)
                indexed_count += 1
            except Exception as e:
                error_count += 1
                progress.console.print(f"  [red]ERR[/red] {path}: {e}")

            if len(batch) >= BATCH_SIZE:
                _flush(conn, batch)
                batch.clear()

            progress.advance(task)

        if batch:
            _flush(conn, batch)

    conn.close()

    console.print(
        f"[green]Indexed[/green] {indexed_count} files, "
        f"[red]{error_count}[/red] errors, [dim]{skipped} skipped[/dim]"
    )


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #

def _load_existing_fingerprints(conn) -> dict[str, tuple[int, float]]:
    """Map path → (size_bytes, mtime) for all already-indexed rows."""
    rows = conn.execute(
        "SELECT path, size_bytes, mtime FROM photos WHERE indexed_at IS NOT NULL"
    ).fetchall()
    return {r["path"]: (r["size_bytes"], r["mtime"]) for r in rows}


def _extract_row(path: Path) -> dict:
    """Open the image once, extract everything we need, return a row dict."""
    from PIL import Image  # local — only needed when actually indexing

    st = path.stat()

    # SHA-256 streams the file (no PIL involved).
    sha = hashing.sha256(path)

    # Open once, reuse for dimensions + EXIF + perceptual hashes.
    with Image.open(path) as img:
        # Force loading metadata before computing hashes (some lazy formats).
        img.load() if hasattr(img, "load") else None

        # Use EXIF Orientation-aware dimensions so portrait shots stored as
        # landscape pixels (DSLR convention) get classified correctly.
        width, height = exif_mod.displayable_dimensions(img)
        fmt = (img.format or path.suffix.lstrip(".")).lower()

        # Convert to RGB for hashing if needed (P, RGBA, CMYK, etc.).
        # imagehash internally converts but we control it for clarity.
        if img.mode not in ("RGB", "L"):
            hash_img = img.convert("RGB")
        else:
            hash_img = img

        ph = hashing.phash(hash_img)
        dh = hashing.dhash(hash_img)

        # EXIF on the same open handle (avoids re-decoding).
        meta = exif_mod.extract(img)

    aspect = width / height if height else None
    if aspect is None:
        orientation = None
    elif aspect > 1.05:
        orientation = "landscape"
    elif aspect < 0.95:
        orientation = "portrait"
    else:
        orientation = "square"

    return {
        "path": str(path),
        "filename": path.name,
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
        "width": width,
        "height": height,
        "aspect_ratio": aspect,
        "orientation": orientation,
        "format": fmt,
        **meta,
        "sha256": sha,
        "phash": ph,
        "dhash": dh,
        "indexed_at": datetime.now().isoformat(timespec="seconds"),
    }


_UPSERT_SQL = """
INSERT INTO photos (
    path, filename, size_bytes, mtime,
    width, height, aspect_ratio, orientation, format,
    camera_make, camera_model, lens, iso, aperture, shutter_speed,
    focal_length, date_taken, gps_lat, gps_lon,
    sha256, phash, dhash,
    indexed_at
) VALUES (
    :path, :filename, :size_bytes, :mtime,
    :width, :height, :aspect_ratio, :orientation, :format,
    :camera_make, :camera_model, :lens, :iso, :aperture, :shutter_speed,
    :focal_length, :date_taken, :gps_lat, :gps_lon,
    :sha256, :phash, :dhash,
    :indexed_at
)
ON CONFLICT(path) DO UPDATE SET
    size_bytes    = excluded.size_bytes,
    mtime         = excluded.mtime,
    width         = excluded.width,
    height        = excluded.height,
    aspect_ratio  = excluded.aspect_ratio,
    orientation   = excluded.orientation,
    format        = excluded.format,
    camera_make   = excluded.camera_make,
    camera_model  = excluded.camera_model,
    lens          = excluded.lens,
    iso           = excluded.iso,
    aperture      = excluded.aperture,
    shutter_speed = excluded.shutter_speed,
    focal_length  = excluded.focal_length,
    date_taken    = excluded.date_taken,
    gps_lat       = excluded.gps_lat,
    gps_lon       = excluded.gps_lon,
    sha256        = excluded.sha256,
    phash         = excluded.phash,
    dhash         = excluded.dhash,
    indexed_at    = excluded.indexed_at,
    -- Re-indexing means downstream stages must re-run for this row.
    bucket          = NULL,
    bucket_reasons  = NULL,
    dedup_status    = NULL,
    burst_id        = NULL,
    is_burst_winner = 0,
    score_nima_aesthetic = NULL,
    score_nima_technical = NULL,
    score_musiq          = NULL,
    score_clipiqa        = NULL,
    score_sharpness      = NULL,
    score_composite      = NULL,
    has_faces       = 0,
    num_faces       = 0,
    max_face_area   = NULL,
    rank_in_bucket  = NULL,
    selected        = 0,
    output_path     = NULL,
    filtered_at     = NULL,
    deduped_at      = NULL,
    scored_at       = NULL,
    ranked_at       = NULL
"""


def _flush(conn, batch: list[dict]) -> None:
    """Commit a batch of rows in a single transaction."""
    with db_mod.transaction(conn):
        conn.executemany(_UPSERT_SQL, batch)
