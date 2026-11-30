from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from image_curator.core import db
from image_curator.pipeline import stage1_index


def test_indexing_does_not_modify_source_photo(tmp_path: Path):
    source = tmp_path / "photos"
    output = tmp_path / "output"
    reports = tmp_path / "reports"
    source.mkdir()

    photo = source / "sample.png"
    Image.new("RGB", (32, 24), "blue").save(photo)
    original_digest = hashlib.sha256(photo.read_bytes()).digest()

    cfg = SimpleNamespace(
        paths=SimpleNamespace(
            source=source,
            output=output,
            database=tmp_path / "data" / "curator.db",
            reports=reports,
            extensions=(".png",),
        )
    )
    stage1_index.run(cfg)

    conn = db.connect(cfg.paths.database)
    try:
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == 1
    finally:
        conn.close()

    assert hashlib.sha256(photo.read_bytes()).digest() == original_digest
