"""Tests for the pure scoring helpers - no torch, no pyiqa, no GPU."""

from __future__ import annotations

from image_curator.pipeline.stage4_score import (
    MODEL_RANGES,
    MODEL_TO_COLUMN,
    MODEL_TO_WEIGHT_FIELD,
    compute_composite,
    normalize_score,
    select_device,
)


# --------------------------------------------------------------------------- #
# normalize_score                                                             #
# --------------------------------------------------------------------------- #

def test_normalize_nima_lower_bound():
    assert normalize_score(1.0, "nima") == 0.0


def test_normalize_nima_upper_bound():
    assert normalize_score(10.0, "nima") == 1.0


def test_normalize_nima_midpoint():
    # NIMA range 1..10, midpoint 5.5 -> 0.5
    assert abs(normalize_score(5.5, "nima") - 0.5) < 1e-9


def test_normalize_nima_typical_good_score():
    # 7.5 on NIMA scale -> (7.5 - 1) / 9 ~= 0.722
    assert abs(normalize_score(7.5, "nima") - (6.5 / 9.0)) < 1e-9


def test_normalize_musiq():
    assert normalize_score(0.0, "musiq") == 0.0
    assert normalize_score(50.0, "musiq") == 0.5
    assert normalize_score(100.0, "musiq") == 1.0


def test_normalize_clipiqa_passthrough():
    assert normalize_score(0.0, "clipiqa") == 0.0
    assert normalize_score(0.42, "clipiqa") == 0.42
    assert normalize_score(1.0, "clipiqa") == 1.0


def test_normalize_clamps_above_range():
    # NIMA emits 10.5 (drift) -> clamp to 1.0
    assert normalize_score(10.5, "nima") == 1.0


def test_normalize_clamps_below_range():
    assert normalize_score(0.5, "nima") == 0.0
    assert normalize_score(-5.0, "musiq") == 0.0


def test_normalize_none_input():
    assert normalize_score(None, "nima") is None


def test_normalize_unknown_model_falls_back_to_unit_range():
    # Unknown models are normalized as if they emit 0..1 already
    assert normalize_score(0.5, "mystery_model") == 0.5
    assert normalize_score(2.0, "mystery_model") == 1.0


# --------------------------------------------------------------------------- #
# compute_composite                                                           #
# --------------------------------------------------------------------------- #

WEIGHTS_DEFAULT = {
    "nima":    0.35,
    "musiq":   0.30,
    "clipiqa": 0.25,
}


def test_composite_all_perfect():
    scores = {"nima": 10.0, "musiq": 100.0, "clipiqa": 1.0}
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - 1.0) < 1e-9


def test_composite_all_zero():
    scores = {"nima": 1.0, "musiq": 0.0, "clipiqa": 0.0}
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - 0.0) < 1e-9


def test_composite_no_scores_returns_zero():
    scores = {"nima": None, "musiq": None, "clipiqa": None}
    assert compute_composite(scores, WEIGHTS_DEFAULT) == 0.0


def test_composite_renormalizes_when_one_model_missing():
    # Only NIMA scored, perfect.
    # Should be 1.0 because the available weight (0.35) gets renormalized to 1.0.
    scores = {"nima": 10.0, "musiq": None, "clipiqa": None}
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - 1.0) < 1e-9


def test_composite_renormalizes_when_two_models_missing():
    # MUSIQ alone, mid score.
    scores = {"nima": None, "musiq": 50.0, "clipiqa": None}
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - 0.5) < 1e-9


def test_composite_partial_scores_weighted_correctly():
    # NIMA perfect (1.0 normalized), MUSIQ perfect (1.0), CLIP-IQA missing.
    # Available weights: NIMA 0.35 + MUSIQ 0.30 = 0.65.
    # Both at 1.0 -> composite = (0.35*1 + 0.30*1) / 0.65 = 1.0
    scores = {"nima": 10.0, "musiq": 100.0, "clipiqa": None}
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - 1.0) < 1e-9


def test_composite_mixed_scores():
    # NIMA 0.5, MUSIQ 0.0, CLIP-IQA 1.0
    # = (0.35*0.5 + 0.30*0.0 + 0.25*1.0) / (0.35+0.30+0.25)
    # = (0.175 + 0 + 0.25) / 0.90
    # = 0.425 / 0.90 = 0.4722...
    scores = {"nima": 5.5, "musiq": 0.0, "clipiqa": 1.0}
    expected = (0.35 * 0.5 + 0.0 + 0.25 * 1.0) / 0.90
    assert abs(compute_composite(scores, WEIGHTS_DEFAULT) - expected) < 1e-9


def test_composite_zero_weight_model_skipped():
    # If a weight is 0, that score doesn't influence composite.
    scores = {"nima": 10.0, "musiq": 0.0}
    weights = {"nima": 0.0, "musiq": 1.0}
    assert compute_composite(scores, weights) == 0.0


def test_composite_returns_in_unit_interval():
    # Property: composite always in [0, 1] for any valid inputs
    cases = [
        {"nima": 1.0, "musiq": 0.0, "clipiqa": 0.0},
        {"nima": 10.0, "musiq": 100.0, "clipiqa": 1.0},
        {"nima": 5.0, "musiq": 50.0, "clipiqa": 0.5},
        {"nima": None, "musiq": 75.0, "clipiqa": None},
    ]
    for s in cases:
        c = compute_composite(s, WEIGHTS_DEFAULT)
        assert 0.0 <= c <= 1.0, f"composite={c} out of range for {s}"


# --------------------------------------------------------------------------- #
# select_device                                                               #
# --------------------------------------------------------------------------- #

def test_select_device_explicit_cpu():
    assert select_device("cpu") == "cpu"


def test_select_device_explicit_cuda():
    assert select_device("cuda") == "cuda"


def test_select_device_auto_without_torch_returns_cpu():
    # In environments without torch, 'auto' falls back to cpu.
    # This behavior is asserted only when torch is genuinely missing.
    import sys
    if "torch" in sys.modules:
        return  # not the path we're testing
    assert select_device("auto") == "cpu"
    assert select_device(None) == "cpu"
    assert select_device("") == "cpu"


# --------------------------------------------------------------------------- #
# Constants sanity                                                            #
# --------------------------------------------------------------------------- #

def test_model_constants_consistent():
    # Every model in MODEL_TO_COLUMN should have a range and a weight field.
    for model in MODEL_TO_COLUMN:
        assert model in MODEL_RANGES, f"missing range for {model}"
        assert model in MODEL_TO_WEIGHT_FIELD, f"missing weight field for {model}"
