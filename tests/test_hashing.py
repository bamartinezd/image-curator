"""Tests for core/hashing.py — only the stdlib parts (sha256, hamming).

The PIL-dependent perceptual hash functions are tested locally once deps
are installed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from image_curator.core import hashing


def test_sha256_matches_stdlib(tmp_path: Path):
    payload = b"the quick brown fox" * 1000
    f = tmp_path / "x.bin"
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert hashing.sha256(f) == expected


def test_sha256_handles_large_streamed_file(tmp_path: Path):
    # Larger than the 1 MiB chunk size to exercise streaming.
    payload = b"abc" * 700_000  # ~2 MB
    f = tmp_path / "big.bin"
    f.write_bytes(payload)
    assert hashing.sha256(f) == hashlib.sha256(payload).hexdigest()


def test_hamming_zero_for_equal():
    assert hashing.hamming("abcd0123", "abcd0123") == 0


def test_hamming_counts_set_bits():
    # 0xFF vs 0x00 → 8 bits differ
    assert hashing.hamming("ff", "00") == 8
    # 0xF0 vs 0x0F → 8 bits differ
    assert hashing.hamming("f0", "0f") == 8
    # 0x01 vs 0x00 → 1 bit
    assert hashing.hamming("01", "00") == 1
    # Full 64-bit
    assert hashing.hamming("ffffffffffffffff", "0000000000000000") == 64


def test_hamming_rejects_length_mismatch():
    with pytest.raises(ValueError):
        hashing.hamming("ff", "ffff")


def test_hex_to_uint64():
    assert hashing.hex_to_uint64("0000000000000000") == 0
    assert hashing.hex_to_uint64("ffffffffffffffff") == 2**64 - 1
    with pytest.raises(ValueError):
        hashing.hex_to_uint64("short")
