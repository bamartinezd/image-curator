"""Perceptual / burst deduplication — port of legacy `dedup-bursts.js`.

Groups near-duplicate photos using pHash + EXIF timestamp clustering. Within
each group, keeps the largest file and moves the rest to a sibling folder.

Implementation in Phase 2.
"""

from __future__ import annotations

from pathlib import Path


def run(source_dir: Path) -> dict:
    """Stub — implemented in Phase 2."""
    raise NotImplementedError("tools.dedup_perceptual.run — Phase 2")
