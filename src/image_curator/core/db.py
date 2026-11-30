"""SQLite schema and helpers for the curator pipeline.

The database holds the entire mutable state of a curation run. Every stage
reads what it needs and writes back its outputs to the same `photos` row,
so progress is resumable across stages and even across crashes.

Use `connect(path)` to obtain a Connection with the schema applied. The
schema is idempotent — applying it to an existing DB is safe.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,

    -- Identity
    path          TEXT    NOT NULL UNIQUE,
    filename      TEXT    NOT NULL,
    size_bytes    INTEGER NOT NULL,
    mtime         REAL    NOT NULL,

    -- Stage 1: dimensions & format
    width         INTEGER,
    height        INTEGER,
    aspect_ratio  REAL,            -- width / height
    orientation   TEXT,            -- 'landscape' | 'portrait' | 'square'
    format        TEXT,            -- 'jpeg' | 'heic' | ...

    -- Stage 1: EXIF
    camera_make    TEXT,
    camera_model   TEXT,
    lens           TEXT,
    iso            INTEGER,
    aperture       REAL,
    shutter_speed  REAL,
    focal_length   REAL,
    date_taken     TEXT,           -- ISO 8601
    gps_lat        REAL,
    gps_lon        REAL,

    -- Stage 1: hashing
    sha256        TEXT,
    phash         TEXT,             -- 64-bit perceptual hash, hex
    dhash         TEXT,             -- 64-bit difference hash, hex

    -- Stage 2: filter
    bucket          TEXT,           -- 'instagram' | 'wallpaper' | 'reject' | NULL
    bucket_reasons  TEXT,           -- JSON array of strings explaining the decision

    -- Stage 3: dedup
    -- 'unique' | 'exact_dup_of:<id>' | 'perceptual_dup_of:<id>' | 'burst_member_of:<id>'
    dedup_status    TEXT,
    burst_id        INTEGER,        -- groups photos in the same burst
    is_burst_winner INTEGER DEFAULT 0,

    -- Stage 4: scoring
    score_nima_aesthetic REAL,
    score_nima_technical REAL,
    score_musiq          REAL,
    score_clipiqa        REAL,
    score_sharpness      REAL,      -- Laplacian variance, normalized
    score_composite      REAL,      -- final weighted aggregate

    -- Stage 5: ranking
    has_faces       INTEGER DEFAULT 0,
    num_faces       INTEGER DEFAULT 0,
    max_face_area   REAL,           -- largest face bbox area / image area
    rank_in_bucket  INTEGER,

    -- Stage 6: output
    selected     INTEGER DEFAULT 0,
    output_path  TEXT,

    -- Bookkeeping
    indexed_at  TEXT,
    filtered_at TEXT,
    deduped_at  TEXT,
    scored_at   TEXT,
    ranked_at   TEXT
);

CREATE INDEX IF NOT EXISTS idx_photos_bucket    ON photos(bucket);
CREATE INDEX IF NOT EXISTS idx_photos_sha256    ON photos(sha256);
CREATE INDEX IF NOT EXISTS idx_photos_phash     ON photos(phash);
CREATE INDEX IF NOT EXISTS idx_photos_score     ON photos(score_composite DESC);
CREATE INDEX IF NOT EXISTS idx_photos_dedup     ON photos(dedup_status);
CREATE INDEX IF NOT EXISTS idx_photos_burst     ON photos(burst_id);
CREATE INDEX IF NOT EXISTS idx_photos_selected  ON photos(selected, bucket, rank_in_bucket);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the database, applying the schema if needed.

    The connection is configured with:
      - Row factory: sqlite3.Row (column-name access)
      - Foreign keys: ON
      - Journal mode: WAL (better concurrent read/write)
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('version', ?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run a block in an explicit transaction, committing on success."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def count_photos(conn: sqlite3.Connection, *, where: str | None = None) -> int:
    """Count rows in `photos`, optionally with a WHERE fragment (no leading WHERE)."""
    sql = "SELECT COUNT(*) FROM photos"
    if where:
        sql += f" WHERE {where}"
    return conn.execute(sql).fetchone()[0]


def stage_progress(conn: sqlite3.Connection) -> dict[str, int]:
    """Return how many rows have completed each stage. Useful for resume logic."""
    return {
        "indexed":  count_photos(conn, where="indexed_at IS NOT NULL"),
        "filtered": count_photos(conn, where="filtered_at IS NOT NULL"),
        "deduped":  count_photos(conn, where="deduped_at IS NOT NULL"),
        "scored":   count_photos(conn, where="scored_at IS NOT NULL"),
        "ranked":   count_photos(conn, where="ranked_at IS NOT NULL"),
        "selected": count_photos(conn, where="selected = 1"),
        "total":    count_photos(conn),
    }
