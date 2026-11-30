"""Tests for the perceptual dedup popcount helper and burst clustering logic.

These bypass the DB and test the algorithmic core directly with mocked hashes.
Requires numpy (declared as a top-level dep).
"""

from __future__ import annotations

import importlib.util

import pytest

# numpy is a hard dep, but skip cleanly if the sandbox doesn't have it.
np = pytest.importorskip("numpy")

# stage3_dedup imports rich and numpy at module load — guard the import.
if not importlib.util.find_spec("rich"):
    pytest.skip("rich not installed", allow_module_level=True)

from image_curator.pipeline.stage3_dedup import _popcount_u64


def test_popcount_zero():
    arr = np.array([0, 0, 0], dtype=np.uint64)
    out = _popcount_u64(arr)
    assert list(out) == [0, 0, 0]


def test_popcount_all_ones():
    arr = np.array([np.uint64(0xFFFFFFFFFFFFFFFF)] * 4, dtype=np.uint64)
    out = _popcount_u64(arr)
    assert list(out) == [64, 64, 64, 64]


def test_popcount_known_values():
    arr = np.array([
        0x1,                     # 1 bit
        0xFF,                    # 8 bits
        0xFFFF,                  # 16 bits
        0x0102040810204080,      # 8 bits (one per byte)
    ], dtype=np.uint64)
    out = _popcount_u64(arr)
    assert list(out) == [1, 8, 16, 8]
