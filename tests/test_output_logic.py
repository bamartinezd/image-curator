"""Tests for the pure output helpers - no PIL, no DB, no rich."""

from __future__ import annotations

import pytest

from image_curator.pipeline.stage6_output import (
    THUMBNAIL_LONG_SIDE,
    _clean_bucket_dir,
    _paths_overlap,
    format_exif_summary,
    format_output_filename,
    safe_html,
    select_top_per_bucket,
)


# format_output_filename ------------------------------------------------------

def test_format_output_filename_zero_padded():
    assert format_output_filename(1, "DSC_1234.jpg") == "001_DSC_1234.jpg"


def test_format_output_filename_handles_three_digits():
    assert format_output_filename(123, "x.jpg") == "123_x.jpg"


def test_format_output_filename_preserves_extension():
    assert format_output_filename(7, "vacation.HEIC") == "007_vacation.HEIC"


def test_format_output_filename_rejects_none_rank():
    with pytest.raises(ValueError):
        format_output_filename(None, "x.jpg")


# select_top_per_bucket -------------------------------------------------------

def test_select_top_per_bucket_groups_by_bucket():
    rows = [
        {"id": 1, "bucket": "wallpaper", "rank_in_bucket": 1},
        {"id": 2, "bucket": "instagram", "rank_in_bucket": 1},
        {"id": 3, "bucket": "wallpaper", "rank_in_bucket": 2},
    ]
    out = select_top_per_bucket(rows, top_n=50)
    assert sorted(out.keys()) == ["instagram", "wallpaper"]
    assert [r["id"] for r in out["wallpaper"]] == [1, 3]
    assert [r["id"] for r in out["instagram"]] == [2]


def test_select_top_per_bucket_respects_top_n():
    rows = [
        {"id": i, "bucket": "wallpaper", "rank_in_bucket": i}
        for i in range(1, 101)
    ]
    out = select_top_per_bucket(rows, top_n=50)
    assert len(out["wallpaper"]) == 50
    assert out["wallpaper"][0]["rank_in_bucket"] == 1
    assert out["wallpaper"][-1]["rank_in_bucket"] == 50


def test_select_top_per_bucket_skips_null_rank():
    rows = [
        {"id": 1, "bucket": "wallpaper", "rank_in_bucket": None},
        {"id": 2, "bucket": "wallpaper", "rank_in_bucket": 1},
    ]
    out = select_top_per_bucket(rows, top_n=10)
    assert [r["id"] for r in out["wallpaper"]] == [2]


def test_select_top_per_bucket_sorts_by_rank():
    rows = [
        {"id": 1, "bucket": "instagram", "rank_in_bucket": 3},
        {"id": 2, "bucket": "instagram", "rank_in_bucket": 1},
        {"id": 3, "bucket": "instagram", "rank_in_bucket": 2},
    ]
    out = select_top_per_bucket(rows, top_n=10)
    assert [r["id"] for r in out["instagram"]] == [2, 3, 1]


def test_select_top_per_bucket_empty():
    assert select_top_per_bucket([], 10) == {}


# safe_html -------------------------------------------------------------------

def test_safe_html_escapes_brackets():
    assert safe_html("<script>") == "&lt;script&gt;"


def test_safe_html_escapes_quotes():
    out = safe_html('"hello"')
    assert "&quot;" in out


def test_safe_html_handles_none():
    assert safe_html(None) == ""


def test_safe_html_handles_int():
    assert safe_html(42) == "42"


def test_safe_html_handles_pathlike_with_special_chars():
    # Filenames with apostrophes, ampersands, etc. must not break HTML.
    out = safe_html("O'Brien & Co.jpg")
    assert "&" in out and "<" not in out


# format_exif_summary ---------------------------------------------------------

def test_format_exif_summary_full():
    row = {
        "camera_make": "Canon", "camera_model": "EOS R5", "lens": "RF 50mm",
        "focal_length": 50.0, "aperture": 1.8, "shutter_speed": 0.001,
        "iso": 400, "date_taken": "2024-01-15T12:30:45",
    }
    out = format_exif_summary(row)
    assert "Canon" in out and "EOS R5" in out
    assert "50mm" in out
    assert "f/1.8" in out
    assert "1/1000s" in out
    assert "ISO 400" in out
    assert "2024-01-15" in out


def test_format_exif_summary_no_data():
    assert format_exif_summary({}) == "no EXIF"


def test_format_exif_summary_partial():
    row = {"camera_make": "Sony", "iso": 100}
    out = format_exif_summary(row)
    assert "Sony" in out
    assert "ISO 100" in out


def test_format_exif_summary_long_shutter():
    # Shutter speeds >= 1s use "Xs" format
    row = {"shutter_speed": 2.0}
    out = format_exif_summary(row)
    assert "2.0s" in out or "2s" in out


# _paths_overlap --------------------------------------------------------------

def test_paths_overlap_disjoint(tmp_path):
    a = tmp_path / "a"; a.mkdir()
    b = tmp_path / "b"; b.mkdir()
    assert _paths_overlap(a, b) is False


def test_paths_overlap_a_under_b(tmp_path):
    parent = tmp_path / "parent"; parent.mkdir()
    child = parent / "child"; child.mkdir()
    assert _paths_overlap(child, parent) is True


def test_paths_overlap_b_under_a(tmp_path):
    parent = tmp_path / "parent"; parent.mkdir()
    child = parent / "child"; child.mkdir()
    assert _paths_overlap(parent, child) is True


def test_paths_overlap_same_path(tmp_path):
    d = tmp_path / "d"; d.mkdir()
    assert _paths_overlap(d, d) is True


# _clean_bucket_dir -----------------------------------------------------------

def test_clean_bucket_dir_removes_image_files(tmp_path):
    bucket = tmp_path / "out"; bucket.mkdir()
    (bucket / "001_foo.jpg").write_bytes(b"x")
    (bucket / "002_bar.PNG").write_bytes(b"x")
    (bucket / "003_baz.heic").write_bytes(b"x")
    source = tmp_path / "src"; source.mkdir()
    removed = _clean_bucket_dir(bucket, source, [".jpg", ".png", ".heic"])
    assert removed == 3
    assert list(bucket.iterdir()) == []


def test_clean_bucket_dir_preserves_non_image_files(tmp_path):
    bucket = tmp_path / "out"; bucket.mkdir()
    (bucket / "001_foo.jpg").write_bytes(b"x")
    (bucket / "README.md").write_text("keep me")
    (bucket / "notes.txt").write_text("keep me too")
    source = tmp_path / "src"; source.mkdir()
    removed = _clean_bucket_dir(bucket, source, [".jpg"])
    assert removed == 1
    assert (bucket / "README.md").exists()
    assert (bucket / "notes.txt").exists()
    assert not (bucket / "001_foo.jpg").exists()


def test_clean_bucket_dir_skips_subdirectories(tmp_path):
    bucket = tmp_path / "out"; bucket.mkdir()
    (bucket / "001_foo.jpg").write_bytes(b"x")
    sub = bucket / "subdir"; sub.mkdir()
    (sub / "nested.jpg").write_bytes(b"x")
    source = tmp_path / "src"; source.mkdir()
    removed = _clean_bucket_dir(bucket, source, [".jpg"])
    assert removed == 1
    assert sub.exists()
    assert (sub / "nested.jpg").exists()


def test_clean_bucket_dir_missing_dir_is_noop(tmp_path):
    bucket = tmp_path / "does_not_exist"
    source = tmp_path / "src"; source.mkdir()
    assert _clean_bucket_dir(bucket, source, [".jpg"]) == 0


def test_clean_bucket_dir_refuses_inside_source(tmp_path):
    # Misconfiguration: output bucket is nested inside the source tree.
    source = tmp_path / "src"; source.mkdir()
    bucket = source / "instagram"; bucket.mkdir()
    (bucket / "001_foo.jpg").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="Refusing to clean"):
        _clean_bucket_dir(bucket, source, [".jpg"])
    # File must still exist — guardrail tripped before any unlink.
    assert (bucket / "001_foo.jpg").exists()


def test_clean_bucket_dir_refuses_when_source_inside(tmp_path):
    # Misconfiguration: source tree was placed inside the output directory.
    bucket = tmp_path / "out"; bucket.mkdir()
    source = bucket / "Base"; source.mkdir()
    with pytest.raises(RuntimeError, match="Refusing to clean"):
        _clean_bucket_dir(bucket, source, [".jpg"])


def test_clean_bucket_dir_refuses_same_path(tmp_path):
    d = tmp_path / "d"; d.mkdir()
    with pytest.raises(RuntimeError, match="Refusing to clean"):
        _clean_bucket_dir(d, d, [".jpg"])


def test_clean_bucket_dir_handles_extensions_without_leading_dot(tmp_path):
    # Defensive: cfg.paths.extensions normally has leading dots, but the
    # helper should tolerate the bare form too.
    bucket = tmp_path / "out"; bucket.mkdir()
    (bucket / "001_foo.jpg").write_bytes(b"x")
    source = tmp_path / "src"; source.mkdir()
    assert _clean_bucket_dir(bucket, source, ["jpg"]) == 1


# Constants -------------------------------------------------------------------

def test_thumbnail_size_constant():
    assert THUMBNAIL_LONG_SIDE == 400
