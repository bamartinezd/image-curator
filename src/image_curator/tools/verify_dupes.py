"""Safety check before deleting a Duplicates/ folder — port of `verify-duplicates.js`.

Confirms that every file in Duplicates/ has a byte-identical twin (matching
SHA-256) in Base/. Exits 0 if safe to delete, 1 if any orphan exists.

Implementation in Phase 2.
"""

from __future__ import annotations

from pathlib import Path


def run(base_dir: Path, duplicates_dir: Path) -> int:
    """Returns exit code (0 = safe to delete, 1 = orphans found, 2 = error).
    Stub — implemented in Phase 2."""
    raise NotImplementedError("tools.verify_dupes.run — Phase 2")
