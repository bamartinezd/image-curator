"""Tests for core/io.py — pure stdlib, runs without third-party deps."""

from __future__ import annotations

from pathlib import Path

from image_curator.core import io as io_mod


def test_walk_images_finds_matching_extensions(tmp_path: Path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.heic").write_bytes(b"x")

    found = sorted(p.name for p in io_mod.walk_images(tmp_path, (".jpg", ".png", ".heic")))
    assert found == ["a.jpg", "b.PNG", "d.heic"]


def test_walk_images_skips_hidden(tmp_path: Path):
    (tmp_path / "visible.jpg").write_bytes(b"x")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.jpg").write_bytes(b"x")
    (tmp_path / ".dotfile.jpg").write_bytes(b"x")

    found = [p.name for p in io_mod.walk_images(tmp_path, (".jpg",))]
    assert found == ["visible.jpg"]


def test_walk_images_raises_on_missing_root(tmp_path: Path):
    import pytest
    with pytest.raises(FileNotFoundError):
        list(io_mod.walk_images(tmp_path / "nope", (".jpg",)))


def test_safe_copy_no_collision(tmp_path: Path):
    src = tmp_path / "src.jpg"
    src.write_bytes(b"hello")
    dst = tmp_path / "out"

    result = io_mod.safe_copy(src, dst)
    assert result == dst / "src.jpg"
    assert result.read_bytes() == b"hello"


def test_safe_copy_collisions_get_suffixed(tmp_path: Path):
    src = tmp_path / "src.jpg"
    src.write_bytes(b"v1")
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "src.jpg").write_bytes(b"existing")
    (dst / "src_1.jpg").write_bytes(b"existing-1")

    result = io_mod.safe_copy(src, dst)
    assert result.name == "src_2.jpg"
    assert result.read_bytes() == b"v1"
    # Existing files untouched.
    assert (dst / "src.jpg").read_bytes() == b"existing"
    assert (dst / "src_1.jpg").read_bytes() == b"existing-1"


def test_safe_copy_renames_with_new_name(tmp_path: Path):
    src = tmp_path / "src.jpg"
    src.write_bytes(b"v1")
    dst = tmp_path / "out"

    result = io_mod.safe_copy(src, dst, new_name="renamed.jpg")
    assert result.name == "renamed.jpg"
    assert result.read_bytes() == b"v1"
