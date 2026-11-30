"""Configuration loader.

Reads `config.toml` from the current working directory by default. Validates that paths exist
and that scoring weights are sensible. Returns a typed `Config` object so
the rest of the code never has to deal with raw dicts.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

DEFAULT_CONFIG_NAME = "config.toml"


@dataclass(frozen=True)
class BucketConfig:
    orientation: str
    target_aspect_ratios: list[float]
    aspect_ratio_tolerance: float
    min_short_side: int = 0
    min_long_side: int = 0


@dataclass(frozen=True)
class DedupConfig:
    phash_max_distance: int
    burst_max_seconds: int


@dataclass(frozen=True)
class ScoringWeights:
    nima_aesthetic: float
    musiq: float
    clipiqa: float
    nima_technical: float

    def validate(self) -> None:
        total = self.nima_aesthetic + self.musiq + self.clipiqa + self.nima_technical
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"scoring.weights must sum to 1.0 (got {total:.6f}). "
                "Adjust your config.toml."
            )


@dataclass(frozen=True)
class ScoringConfig:
    models: list[str]
    weights: ScoringWeights
    device: str
    batch_size: int


@dataclass(frozen=True)
class RankingConfig:
    top_n: int
    wallpaper_max_face_area_ratio: float
    instagram_face_score_boost: float


@dataclass(frozen=True)
class Paths:
    source: Path
    output: Path
    database: Path
    reports: Path
    extensions: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    paths: Paths
    buckets: dict[str, BucketConfig]
    dedup: DedupConfig
    scoring: ScoringConfig
    ranking: RankingConfig
    raw: dict[str, Any] = field(default_factory=dict)


def _resolve_path(value: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Configured paths must be non-empty strings.")

    p = Path(value).expanduser()
    windows_path = PureWindowsPath(value)
    if os.name != "nt" and windows_path.drive:
        raise ValueError(
            f"Windows path {value!r} cannot be used on this platform; "
            "configure a native path or a path relative to the config file."
        )
    return (p if p.is_absolute() else base / p).resolve()


def load(config_path: str | Path | None = None) -> Config:
    """Load and validate config. Pass `config_path` to override the default."""
    cfg_path = Path(config_path) if config_path else Path.cwd() / DEFAULT_CONFIG_NAME
    cfg_path = cfg_path.expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "rb") as f:
        data = tomllib.load(f)

    config_dir = cfg_path.parent
    paths_section = data["paths"]
    paths = Paths(
        source=_resolve_path(paths_section["source"], config_dir),
        output=_resolve_path(paths_section["output"], config_dir),
        database=_resolve_path(paths_section["database"], config_dir),
        reports=_resolve_path(paths_section["reports"], config_dir),
        extensions=tuple(e.lower() for e in paths_section["extensions"]),
    )

    buckets = {
        name: BucketConfig(
            orientation=spec["orientation"],
            target_aspect_ratios=list(spec["target_aspect_ratios"]),
            aspect_ratio_tolerance=float(spec["aspect_ratio_tolerance"]),
            min_short_side=int(spec.get("min_short_side", 0)),
            min_long_side=int(spec.get("min_long_side", 0)),
        )
        for name, spec in data.get("buckets", {}).items()
    }

    dedup_section = data["dedup"]
    dedup = DedupConfig(
        phash_max_distance=int(dedup_section["phash_max_distance"]),
        burst_max_seconds=int(dedup_section["burst_max_seconds"]),
    )

    scoring_section = data["scoring"]
    weights = ScoringWeights(**scoring_section["weights"])
    weights.validate()
    scoring = ScoringConfig(
        models=list(scoring_section["models"]),
        weights=weights,
        device=scoring_section.get("device", "auto"),
        batch_size=int(scoring_section.get("batch_size", 4)),
    )

    ranking_section = data.get("ranking", {})
    ranking = RankingConfig(
        top_n=int(ranking_section.get("top_n", 50)),
        wallpaper_max_face_area_ratio=float(
            ranking_section.get("wallpaper", {}).get("max_face_area_ratio", 0.05)
        ),
        instagram_face_score_boost=float(
            ranking_section.get("instagram", {}).get("face_score_boost", 0.10)
        ),
    )

    return Config(
        paths=paths,
        buckets=buckets,
        dedup=dedup,
        scoring=scoring,
        ranking=ranking,
        raw=data,
    )
