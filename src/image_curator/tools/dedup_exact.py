"""Exact deduplication in-place — port of legacy `dedup-in-place.js`.

Scans a flat folder of images, hashes each with SHA-256, and partitions into
two sibling folders:
  - <folder>/Base/        unique files
  - <folder>/Duplicates/  byte-identical copies

Behaviorally identical to the original Node.js version. Implementation in Phase 2.
"""

from __future__ import annotations

from pathlib import Path


def run(source_dir: Path) -> dict:
    """Stub — implemented in Phase 2."""
    raise NotImplementedError("tools.dedup_exact.run — Phase 2")
