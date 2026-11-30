"""Smoke tests for Phase 0: package imports and DB schema apply cleanly."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def test_package_imports():
    import image_curator
    assert image_curator.__version__


def test_db_schema_applies(tmp_path: Path):
    from image_curator.core import db
    conn = db.connect(tmp_path / "test.db")
    try:
        # Table must exist with the expected columns.
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(photos)")}
        for required in (
            "id", "path", "sha256", "phash", "bucket", "dedup_status",
            "score_composite", "rank_in_bucket", "selected",
        ):
            assert required in cols, f"missing column: {required}"

        # Stage progress on empty DB.
        progress = db.stage_progress(conn)
        assert progress["total"] == 0
        assert progress["indexed"] == 0
    finally:
        conn.close()


def test_config_loads():
    """Config file in repo root parses without error."""
    from image_curator.core import config as cfg_mod
    cfg = cfg_mod.load()
    assert "instagram" in cfg.buckets
    assert "wallpaper" in cfg.buckets
    assert cfg.ranking.top_n > 0
    # Weights must sum to 1.0 (already validated on load, just double-check).
    w = cfg.scoring.weights
    total = w.nima_aesthetic + w.musiq + w.clipiqa + w.nima_technical
    assert abs(total - 1.0) < 1e-6
