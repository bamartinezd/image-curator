"""Tests for the pure decide_bucket function — no DB, no PIL, no rich."""

from __future__ import annotations

from dataclasses import dataclass

from image_curator.pipeline.stage2_filter import decide_bucket, matches_aspect


@dataclass
class FakeBucket:
    target_aspect_ratios: list
    aspect_ratio_tolerance: float
    min_short_side: int = 0
    min_long_side: int = 0
    orientation: str = ""


# Defaults that mirror the real config.toml so tests reflect production thresholds.
IG = FakeBucket(
    target_aspect_ratios=[0.80, 0.5625, 1.00],
    aspect_ratio_tolerance=0.05,
    min_short_side=1080,
)
WP = FakeBucket(
    target_aspect_ratios=[1.7778, 2.3333],
    aspect_ratio_tolerance=0.05,
    min_short_side=2160,
    min_long_side=3840,
)


def test_matches_aspect_within_tolerance():
    assert matches_aspect(1.78, [1.7778], 0.05) == 1.7778
    assert matches_aspect(1.74, [1.7778], 0.05) == 1.7778  # boundary
    assert matches_aspect(1.50, [1.7778], 0.05) is None
    assert matches_aspect(None, [1.7778], 0.05) is None


def test_matches_aspect_picks_first_match_in_order():
    # When aspect is between two targets within tolerance of both,
    # the first one in the list wins. Caller controls priority by ordering.
    targets = [1.0, 0.95]
    assert matches_aspect(0.97, targets, 0.05) == 1.0


def test_4k_landscape_16x9_goes_to_wallpaper():
    bucket, reasons = decide_bucket(
        width=3840, height=2160, aspect_ratio=3840/2160,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "wallpaper"
    assert any("aspect_ratio" in r for r in reasons)


def test_8k_landscape_16x9_goes_to_wallpaper():
    bucket, _ = decide_bucket(
        width=7680, height=4320, aspect_ratio=7680/4320,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "wallpaper"


def test_4k_landscape_below_min_short_side_rejects():
    # 5120x1440 (32:9 ultrawide) — long side ok, short side too small for wallpaper.
    bucket, reasons = decide_bucket(
        width=5120, height=1440, aspect_ratio=5120/1440,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"


def test_portrait_1080x1350_goes_to_instagram_4x5():
    # 4:5 = 0.80
    bucket, _ = decide_bucket(
        width=1080, height=1350, aspect_ratio=1080/1350,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "instagram"


def test_portrait_1080x1920_goes_to_instagram_9x16():
    bucket, _ = decide_bucket(
        width=1080, height=1920, aspect_ratio=1080/1920,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "instagram"


def test_square_1080x1080_goes_to_instagram_1x1():
    bucket, _ = decide_bucket(
        width=1080, height=1080, aspect_ratio=1.0,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "instagram"


def test_undersized_portrait_rejects():
    bucket, reasons = decide_bucket(
        width=600, height=800, aspect_ratio=600/800,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"
    assert any("short_side=600" in r for r in reasons)


def test_landscape_below_4k_rejects():
    # 1920x1080 — 16:9 but below 4K threshold.
    bucket, _ = decide_bucket(
        width=1920, height=1080, aspect_ratio=1920/1080,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"


def test_weird_aspect_ratio_3x1_rejects():
    bucket, _ = decide_bucket(
        width=6000, height=2000, aspect_ratio=3.0,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"


def test_missing_dimensions_rejects():
    bucket, reasons = decide_bucket(
        width=None, height=None, aspect_ratio=None,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"
    assert "missing_or_invalid_dimensions" in reasons


def test_zero_dimensions_rejects():
    bucket, _ = decide_bucket(
        width=0, height=1080, aspect_ratio=None,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "reject"


def test_ultrawide_21x9_goes_to_wallpaper_when_oversized():
    # 5120x2160 — 21:9 ish, both dimensions meet wallpaper minimums.
    bucket, _ = decide_bucket(
        width=5120, height=2160, aspect_ratio=5120/2160,
        instagram=IG, wallpaper=WP,
    )
    assert bucket == "wallpaper"


def test_only_one_bucket_configured():
    # If wallpaper bucket is missing, IG-fitting photos still work.
    bucket, _ = decide_bucket(
        width=1080, height=1350, aspect_ratio=0.80,
        instagram=IG, wallpaper=None,
    )
    assert bucket == "instagram"


def test_no_buckets_configured_always_rejects():
    bucket, reasons = decide_bucket(
        width=3840, height=2160, aspect_ratio=1.7778,
        instagram=None, wallpaper=None,
    )
    assert bucket == "reject"
    assert reasons == ["no_bucket_matched"]
