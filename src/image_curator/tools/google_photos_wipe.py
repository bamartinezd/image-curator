"""Google Photos library wiper — port of legacy `delete-photos.js`.

Uses Playwright (Python) to drive a logged-in Chrome session and delete every
photo/video, then empty the trash. Equivalent behavior to the original
Node.js version.

DESTRUCTIVE: requires explicit `--confirm` flag and a final user prompt.

Implementation in Phase 5 (last priority — current local pipeline doesn't
depend on it).
"""

from __future__ import annotations


def run(profile: str = "Default", batch_pause_ms: int = 300, confirm: bool = False) -> None:
    """Stub — implemented in Phase 5."""
    raise NotImplementedError("tools.google_photos_wipe.run — Phase 5")
