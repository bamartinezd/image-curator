"""Tests for the pure ranking helpers - no DB, no mediapipe."""

from __future__ import annotations

from image_curator.pipeline.stage5_rank import (
    INSTAGRAM_FACE_BOOST_CAP,
    adjusted_score,
    assign_ranks,
    resolve_bursts,
)


# --------------------------------------------------------------------------- #
# adjusted_score                                                              #
# --------------------------------------------------------------------------- #

def _adj(composite, bucket, num_faces=0, max_face_area=None,
         wp_max=0.05, ig_boost=0.10):
    return adjusted_score(
        composite=composite, bucket=bucket,
        num_faces=num_faces, max_face_area=max_face_area,
        wallpaper_max_face_area_ratio=wp_max,
        instagram_face_score_boost=ig_boost,
    )


def test_adjusted_none_composite_returns_none():
    assert _adj(None, "wallpaper") is None
    assert _adj(None, "instagram") is None


def test_wallpaper_no_face_passes_through():
    assert _adj(0.75, "wallpaper", num_faces=0, max_face_area=None) == 0.75


def test_wallpaper_small_face_under_threshold_passes():
    # max_face_area = 0.03, threshold = 0.05 -> ok
    assert _adj(0.75, "wallpaper", num_faces=1, max_face_area=0.03) == 0.75


def test_wallpaper_face_at_threshold_passes():
    # Exactly at threshold (uses > not >=)
    assert _adj(0.75, "wallpaper", num_faces=1, max_face_area=0.05) == 0.75


def test_wallpaper_large_face_excluded():
    # 30% of frame is a face -> not a good wallpaper
    assert _adj(0.95, "wallpaper", num_faces=1, max_face_area=0.30) is None


def test_instagram_no_face_passes_through():
    assert _adj(0.60, "instagram", num_faces=0) == 0.60


def test_instagram_one_face_gets_boost():
    # 0.60 + 0.10 = 0.70
    assert abs(_adj(0.60, "instagram", num_faces=1, ig_boost=0.10) - 0.70) < 1e-9


def test_instagram_two_faces_get_double_boost():
    # 0.50 + 0.20 = 0.70
    assert abs(_adj(0.50, "instagram", num_faces=2, ig_boost=0.10) - 0.70) < 1e-9


def test_instagram_boost_capped():
    # 5 faces * 0.10 = 0.50, but cap is 0.20 -> 0.30 + 0.20 = 0.50
    assert abs(_adj(0.30, "instagram", num_faces=5, ig_boost=0.10) - 0.50) < 1e-9


def test_instagram_boost_clamped_to_one():
    # 0.95 + 0.20 boost would exceed 1.0 -> clamp
    assert _adj(0.95, "instagram", num_faces=3, ig_boost=0.10) == 1.0


def test_instagram_face_in_wallpaper_face_area_doesnt_matter():
    # Instagram doesn't care about face area, only count
    assert _adj(0.5, "instagram", num_faces=1, max_face_area=0.50) > 0.5


def test_unknown_bucket_passes_through():
    # Defensive: unknown bucket name still returns composite unchanged
    assert _adj(0.5, "weird_bucket") == 0.5


def test_instagram_boost_cap_is_what_we_expect():
    # Sanity check that the constant is reasonable
    assert INSTAGRAM_FACE_BOOST_CAP == 0.20


# --------------------------------------------------------------------------- #
# resolve_bursts                                                              #
# --------------------------------------------------------------------------- #

def test_resolve_bursts_singleton_wins():
    rows = [{"id": 1, "burst_id": None, "adjusted": 0.8}]
    out = dict(resolve_bursts(rows))
    assert out == {1: 1}


def test_resolve_bursts_singleton_with_none_score_still_winner():
    # Excluded singletons still get is_burst_winner=1; the rank phase will
    # exclude them via the adjusted=None filter.
    rows = [{"id": 1, "burst_id": None, "adjusted": None}]
    out = dict(resolve_bursts(rows))
    assert out == {1: 1}


def test_resolve_bursts_picks_highest_in_burst():
    rows = [
        {"id": 1, "burst_id": 7, "adjusted": 0.5},
        {"id": 2, "burst_id": 7, "adjusted": 0.9},
        {"id": 3, "burst_id": 7, "adjusted": 0.7},
    ]
    out = dict(resolve_bursts(rows))
    assert out == {1: 0, 2: 1, 3: 0}


def test_resolve_bursts_all_excluded_means_no_winner():
    # If every burst member has adjusted=None (e.g. all wallpapers with faces),
    # nobody wins.
    rows = [
        {"id": 1, "burst_id": 7, "adjusted": None},
        {"id": 2, "burst_id": 7, "adjusted": None},
    ]
    out = dict(resolve_bursts(rows))
    assert out == {1: 0, 2: 0}


def test_resolve_bursts_mixed_singletons_and_bursts():
    rows = [
        {"id": 1, "burst_id": None, "adjusted": 0.5},   # singleton
        {"id": 2, "burst_id": 5,    "adjusted": 0.6},
        {"id": 3, "burst_id": 5,    "adjusted": 0.9},   # winner of burst 5
        {"id": 4, "burst_id": 6,    "adjusted": None},  # excluded
        {"id": 5, "burst_id": 6,    "adjusted": 0.4},   # winner of burst 6
    ]
    out = dict(resolve_bursts(rows))
    assert out == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1}


def test_resolve_bursts_empty_input():
    assert resolve_bursts([]) == []


# --------------------------------------------------------------------------- #
# assign_ranks                                                                #
# --------------------------------------------------------------------------- #

def test_assign_ranks_sorts_descending():
    rows = [
        {"id": 1, "bucket": "wallpaper", "adjusted": 0.5, "is_burst_winner": 1},
        {"id": 2, "bucket": "wallpaper", "adjusted": 0.9, "is_burst_winner": 1},
        {"id": 3, "bucket": "wallpaper", "adjusted": 0.7, "is_burst_winner": 1},
    ]
    out = dict(assign_ranks(rows))
    # Highest score -> rank 1
    assert out == {2: 1, 3: 2, 1: 3}


def test_assign_ranks_separate_per_bucket():
    rows = [
        {"id": 1, "bucket": "wallpaper", "adjusted": 0.9, "is_burst_winner": 1},
        {"id": 2, "bucket": "wallpaper", "adjusted": 0.5, "is_burst_winner": 1},
        {"id": 3, "bucket": "instagram", "adjusted": 0.8, "is_burst_winner": 1},
        {"id": 4, "bucket": "instagram", "adjusted": 0.6, "is_burst_winner": 1},
    ]
    out = dict(assign_ranks(rows))
    # Each bucket gets ranks starting at 1.
    assert out[1] == 1 and out[2] == 2  # wallpaper
    assert out[3] == 1 and out[4] == 2  # instagram


def test_assign_ranks_excludes_burst_losers():
    rows = [
        {"id": 1, "bucket": "instagram", "adjusted": 0.9, "is_burst_winner": 0},  # loser
        {"id": 2, "bucket": "instagram", "adjusted": 0.5, "is_burst_winner": 1},
    ]
    out = dict(assign_ranks(rows))
    assert out == {1: None, 2: 1}


def test_assign_ranks_excludes_none_adjusted():
    rows = [
        {"id": 1, "bucket": "wallpaper", "adjusted": None, "is_burst_winner": 1},
        {"id": 2, "bucket": "wallpaper", "adjusted": 0.5,  "is_burst_winner": 1},
    ]
    out = dict(assign_ranks(rows))
    assert out == {1: None, 2: 1}


def test_assign_ranks_empty_input():
    assert assign_ranks([]) == []


def test_assign_ranks_full_pipeline_scenario():
    # 4 wallpapers + 3 instagrams, with mixed exclusions.
    rows = [
        # wallpaper bucket
        {"id": 1, "bucket": "wallpaper", "adjusted": 0.95, "is_burst_winner": 1},
        {"id": 2, "bucket": "wallpaper", "adjusted": None, "is_burst_winner": 1},  # excluded by face
        {"id": 3, "bucket": "wallpaper", "adjusted": 0.80, "is_burst_winner": 0},  # burst loser
        {"id": 4, "bucket": "wallpaper", "adjusted": 0.85, "is_burst_winner": 1},
        # instagram bucket
        {"id": 5, "bucket": "instagram", "adjusted": 0.70, "is_burst_winner": 1},
        {"id": 6, "bucket": "instagram", "adjusted": 0.90, "is_burst_winner": 1},
        {"id": 7, "bucket": "instagram", "adjusted": 0.60, "is_burst_winner": 1},
    ]
    out = dict(assign_ranks(rows))
    # Wallpaper: id=1 (0.95) rank 1, id=4 (0.85) rank 2; id=2,3 excluded.
    assert out[1] == 1 and out[4] == 2
    assert out[2] is None and out[3] is None
    # Instagram: id=6 (0.90) rank 1, id=5 (0.70) rank 2, id=7 (0.60) rank 3.
    assert out[6] == 1 and out[5] == 2 and out[7] == 3
