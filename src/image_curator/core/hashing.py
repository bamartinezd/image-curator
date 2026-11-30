"""SHA-256 and perceptual hashing.

Functions:
  - sha256(path):       byte-identical fingerprint, used by exact dedup.
  - phash(image):       64-bit DCT-based perceptual hash, used by near-duplicate dedup.
  - dhash(image):       64-bit difference hash; complements phash (different failure modes).
  - hamming(a, b):      Hamming distance between two equal-length hex hash strings.
  - hex_to_int(h):      Parse a 16-char hex hash to a 64-bit int (for vectorized comparisons).

SHA-256 digests are 64-character lowercase hex strings. Perceptual hashes are
16-character lowercase hex strings to keep DB rows small and enable fast XOR +
popcount on numpy uint64 arrays.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

# Read in 1 MiB blocks — large enough to amortize syscall overhead, small
# enough to keep memory bounded when scanning thousands of files.
_SHA256_CHUNK = 1024 * 1024


def sha256(path: Path) -> str:
    """Hex-encoded SHA-256 of the file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_SHA256_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def phash(image_or_path: Union["PILImage", Path, str]) -> str:
    """Hex-encoded 64-bit perceptual hash (DCT-based).

    Accepts either an open PIL Image (preferred — avoids re-decoding) or a path.
    Robust to: resizing, recompression, minor color/contrast changes.
    Sensitive to: cropping, rotation, large geometric changes.
    """
    import imagehash  # local import — keeps module importable without ML deps

    img = _ensure_image(image_or_path)
    return str(imagehash.phash(img, hash_size=8))


def dhash(image_or_path: Union["PILImage", Path, str]) -> str:
    """Hex-encoded 64-bit difference hash.

    Faster than phash, slightly less robust to recompression but better at
    detecting cropping. Running both gives a more reliable similarity signal.
    """
    import imagehash

    img = _ensure_image(image_or_path)
    return str(imagehash.dhash(img, hash_size=8))


def _ensure_image(image_or_path) -> "PILImage":
    from PIL import Image

    if hasattr(image_or_path, "size") and hasattr(image_or_path, "mode"):
        return image_or_path  # already a PIL Image
    return Image.open(Path(image_or_path))


def hamming(a: str, b: str) -> int:
    """Hamming distance (popcount of XOR) between two equal-length hex hashes."""
    if len(a) != len(b):
        raise ValueError(f"Hash length mismatch: {len(a)} vs {len(b)}")
    x = int(a, 16) ^ int(b, 16)
    # Python's int.bit_count() is available since 3.10 and beats bin().count('1').
    return x.bit_count()


def hex_to_uint64(h: str) -> int:
    """Parse a 16-char hex hash to a Python int suitable for numpy uint64 packing."""
    if len(h) != 16:
        raise ValueError(f"Expected 16-char hex hash, got {len(h)}: {h!r}")
    return int(h, 16)
